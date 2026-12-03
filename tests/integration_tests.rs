use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::stream;
use llm_guard_proxy::budget::{BudgetTracker, Database, PricingEngine, TokenCounter};
use llm_guard_proxy::cache::embedder::build_embedder;
use llm_guard_proxy::cache::CacheManager;
use llm_guard_proxy::config::{
    BudgetConfig, CacheConfig, GuardConfig, KeyBudgetLimit, ProviderConfig, RoutingConfig,
    ServerConfig,
};
use llm_guard_proxy::metrics::Metrics;
use llm_guard_proxy::proxy::handler::{build_router, AppState};
use llm_guard_proxy::proxy::router::ProviderRouter;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;
use tokio::net::TcpListener;
use tower::ServiceExt;

#[derive(Clone)]
struct MockUpstreamState {
    hits: Arc<AtomicUsize>,
    mode: MockMode,
}

#[derive(Clone, Copy)]
enum MockMode {
    OkJson,
    Return500,
    Return429,
    SleepThenOk(Duration),
    StreamSse,
    ToolCallJson,
    ToolCallStreamSse,
}

async fn mock_chat_handler(
    axum::extract::State(state): axum::extract::State<MockUpstreamState>,
    Json(payload): Json<Value>,
) -> Response {
    state.hits.fetch_add(1, Ordering::SeqCst);
    let model = payload
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("gpt-4o-mini")
        .to_string();

    match state.mode {
        MockMode::Return500 => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": {"message": "upstream 500"}})),
        )
            .into_response(),
        MockMode::Return429 => (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error": {"message": "upstream rate limit"}})),
        )
            .into_response(),
        MockMode::SleepThenOk(delay) => {
            tokio::time::sleep(delay).await;
            (
                StatusCode::OK,
                Json(json!({
                    "id": "chatcmpl-slow",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "Slow response"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
                })),
            )
                .into_response()
        }
        MockMode::OkJson => (
            StatusCode::OK,
            Json(json!({
                "id": "chatcmpl-mock-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Paris is the capital of France."},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}
            })),
        )
            .into_response(),
        MockMode::StreamSse => {
            let chunks = vec![
                Ok::<Bytes, std::convert::Infallible>(Bytes::from(
                    "data: {\"id\":\"chatcmpl-stream-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Streamed \"},\"finish_reason\":null}]}\n\n",
                )),
                Ok(Bytes::from(
                    "data: {\"id\":\"chatcmpl-stream-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Paris answer.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":15,\"completion_tokens\":4,\"total_tokens\":19}}\n\n",
                )),
                Ok(Bytes::from("data: [DONE]\n\n")),
            ];
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(Body::from_stream(stream::iter(chunks)))
                .unwrap()
        }
        MockMode::ToolCallJson => {
            assert!(
                payload
                    .get("tools")
                    .and_then(|t| t.as_array())
                    .is_some_and(|a| !a.is_empty()),
                "upstream expected tools array to be forwarded verbatim"
            );
            (
                StatusCode::OK,
                Json(json!({
                    "id": "chatcmpl-tool-1",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_weather_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": "{\"city\":\"Istanbul\"}"
                                }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37}
                })),
            )
                .into_response()
        }
        MockMode::ToolCallStreamSse => {
            let chunks = vec![
                Ok::<Bytes, std::convert::Infallible>(Bytes::from(
                    "data: {\"id\":\"chatcmpl-tool-stream\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_w1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]},\"finish_reason\":null}]}\n\n",
                )),
                Ok(Bytes::from(
                    "data: {\"id\":\"chatcmpl-tool-stream\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Ankara\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                )),
                Ok(Bytes::from("data: [DONE]\n\n")),
            ];
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(Body::from_stream(stream::iter(chunks)))
                .unwrap()
        }
    }
}

async fn spawn_mock_server(mode: MockMode) -> (String, Arc<AtomicUsize>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let state = MockUpstreamState {
        hits: Arc::clone(&hits),
        mode,
    };
    let app = Router::new()
        .route("/v1/chat/completions", post(mock_chat_handler))
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}/v1"), hits)
}

struct TestProxy {
    router: Router,
    budget: Arc<BudgetTracker>,
    _tmp: TempDir,
}

fn build_test_proxy(
    providers: Vec<ProviderConfig>,
    budget: BudgetConfig,
    routing: RoutingConfig,
) -> TestProxy {
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("guard.db");
    let db = Database::open(&db_path).unwrap();

    let cache_cfg = CacheConfig {
        enabled: true,
        exact_enabled: true,
        semantic_enabled: true,
        similarity_threshold: 0.90,
        max_temperature: 0.2,
        cache_when_temperature_omitted: true,
        ttl_seconds: 3600,
        max_entries: 1000,
        embedder: "hash".to_string(),
        cache_dir: tmp.path().join("cache").to_string_lossy().to_string(),
        cache_tool_calls: false,
    };
    let embedder = build_embedder(&cache_cfg).unwrap();
    let cache = Arc::new(CacheManager::new(cache_cfg.clone(), db.clone(), embedder).unwrap());
    let metrics = Arc::new(Metrics::new().unwrap());
    let budget_tracker = Arc::new(BudgetTracker::new(budget.clone(), db));
    let provider_router = Arc::new(
        ProviderRouter::new(providers.clone(), routing.clone(), Arc::clone(&metrics)).unwrap(),
    );

    let config = GuardConfig {
        server: ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            storage_path: db_path.to_string_lossy().to_string(),
            ..Default::default()
        },
        cache: cache_cfg,
        budget,
        routing,
        providers,
        pricing: HashMap::new(),
    };

    let state = Arc::new(AppState {
        config,
        cache,
        budget: Arc::clone(&budget_tracker),
        router: provider_router,
        tokenizer: TokenCounter::new(),
        pricing: PricingEngine::new(HashMap::new()),
        metrics,
    });

    TestProxy {
        router: build_router(state),
        budget: budget_tracker,
        _tmp: tmp,
    }
}

fn default_provider(name: &str, base_url: String, priority: u32) -> ProviderConfig {
    ProviderConfig {
        name: name.to_string(),
        base_url,
        api_key: Some("test-key".to_string()),
        api_key_env: None,
        priority,
        models: vec!["*".to_string()],
        model_rewrite: None,
        input_cost_per_1m_usd: Some(1.0),
        output_cost_per_1m_usd: Some(2.0),
        extra_headers: HashMap::new(),
    }
}

async fn send_chat(
    router: &Router,
    body: Value,
    extra_headers: &[(&str, &str)],
) -> (StatusCode, axum::http::HeaderMap, Bytes) {
    let mut builder = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json");
    for (k, v) in extra_headers {
        builder = builder.header(*k, *v);
    }
    let req = builder
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();
    let resp = router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, headers, bytes)
}

#[tokio::test]
async fn test_exact_cache_hit() {
    let (url, hits) = spawn_mock_server(MockMode::OkJson).await;
    let proxy = build_test_proxy(
        vec![default_provider("primary", url, 1)],
        BudgetConfig::default(),
        RoutingConfig::default(),
    );

    let payload = json!({
        "model": "gpt-4o-mini",
        "temperature": 0.1,
        "messages": [{"role": "user", "content": "What is the capital of France?"}]
    });

    let (s1, h1, _) = send_chat(&proxy.router, payload.clone(), &[]).await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(h1.get("x-guard-cache").unwrap(), "MISS");
    assert_eq!(h1.get("x-guard-provider").unwrap(), "primary");

    let (s2, h2, b2) = send_chat(&proxy.router, payload, &[]).await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(h2.get("x-guard-cache").unwrap(), "HIT");
    assert_eq!(h2.get("x-guard-cache-type").unwrap(), "exact");
    assert_eq!(h2.get("x-guard-cost-usd").unwrap(), "0.000000");
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    let json_body: Value = serde_json::from_slice(&b2).unwrap();
    assert_eq!(
        json_body["choices"][0]["message"]["content"],
        "Paris is the capital of France."
    );
}

#[tokio::test]
async fn test_semantic_cache_hit_and_temperature_gate() {
    let (url, hits) = spawn_mock_server(MockMode::OkJson).await;
    let proxy = build_test_proxy(
        vec![default_provider("primary", url, 1)],
        BudgetConfig::default(),
        RoutingConfig::default(),
    );

    let p1 = json!({
        "model": "gpt-4o-mini",
        "temperature": 0.1,
        "messages": [{"role": "user", "content": "What is the capital of France?"}]
    });
    let (s1, h1, _) = send_chat(&proxy.router, p1, &[]).await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(h1.get("x-guard-cache").unwrap(), "MISS");

    let p2 = json!({
        "model": "gpt-4o-mini",
        "temperature": 0.1,
        "messages": [{"role": "user", "content": "What is the capital of France?!"}]
    });
    let (s2, h2, _) = send_chat(&proxy.router, p2, &[]).await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(h2.get("x-guard-cache").unwrap(), "HIT");
    assert_eq!(h2.get("x-guard-cache-type").unwrap(), "semantic");
    assert!(h2.get("x-guard-cache-similarity").is_some());
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    let p3 = json!({
        "model": "gpt-4o-mini",
        "temperature": 0.8,
        "messages": [{"role": "user", "content": "What is the capital of France?!"}]
    });
    let (s3, h3, _) = send_chat(&proxy.router, p3, &[]).await;
    assert_eq!(s3, StatusCode::OK);
    assert_eq!(h3.get("x-guard-cache").unwrap(), "MISS");
    assert_eq!(hits.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn test_budget_guard_rejects_after_limit() {
    let (url, hits) = spawn_mock_server(MockMode::OkJson).await;
    let mut keys = HashMap::new();
    keys.insert(
        "proj-tight".to_string(),
        KeyBudgetLimit {
            daily_limit_usd: Some(0.0005),
            monthly_limit_usd: Some(1.0),
        },
    );
    let budget = BudgetConfig {
        enabled: true,
        default_daily_limit_usd: 10.0,
        default_monthly_limit_usd: 100.0,
        keys,
    };

    let mut provider = default_provider("primary", url, 1);
    provider.input_cost_per_1m_usd = Some(50.0);
    provider.output_cost_per_1m_usd = Some(50.0);

    let proxy = build_test_proxy(vec![provider], budget, RoutingConfig::default());

    let p1 = json!({
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "First request"}]
    });
    let (s1, _, _) = send_chat(&proxy.router, p1, &[("x-guard-project", "proj-tight")]).await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    let p2 = json!({
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Second request should fail budget"}]
    });
    let (s2, _, b2) = send_chat(&proxy.router, p2, &[("x-guard-project", "proj-tight")]).await;
    assert_eq!(s2, StatusCode::TOO_MANY_REQUESTS);
    let err_json: Value = serde_json::from_slice(&b2).unwrap();
    assert_eq!(err_json["error"]["code"], "budget_exceeded");
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn test_fallback_on_500_and_circuit_breaker() {
    let (primary_url, primary_hits) = spawn_mock_server(MockMode::Return500).await;
    let (secondary_url, secondary_hits) = spawn_mock_server(MockMode::OkJson).await;

    let routing = RoutingConfig {
        ttft_timeout_ms: 2000,
        request_timeout_ms: 5000,
        circuit_breaker_failure_threshold: 2,
        circuit_breaker_cooldown_seconds: 60,
    };
    let proxy = build_test_proxy(
        vec![
            default_provider("primary", primary_url, 1),
            default_provider("secondary", secondary_url, 2),
        ],
        BudgetConfig::default(),
        routing,
    );

    for i in 1..=3 {
        let payload = json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": format!("Unique prompt {i}")}]
        });
        let (status, headers, _) = send_chat(
            &proxy.router,
            payload,
            &[("x-guard-cache-control", "no-cache")],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers.get("x-guard-provider").unwrap(), "secondary");
        assert_eq!(headers.get("x-guard-fallback").unwrap(), "true");
    }

    assert_eq!(primary_hits.load(Ordering::SeqCst), 2);
    assert_eq!(secondary_hits.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn test_fallback_on_429() {
    let (primary_url, primary_hits) = spawn_mock_server(MockMode::Return429).await;
    let (secondary_url, secondary_hits) = spawn_mock_server(MockMode::OkJson).await;

    let proxy = build_test_proxy(
        vec![
            default_provider("primary", primary_url, 1),
            default_provider("secondary", secondary_url, 2),
        ],
        BudgetConfig::default(),
        RoutingConfig::default(),
    );

    let payload = json!({
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Rate limit fallback test"}]
    });
    let (status, headers, _) = send_chat(&proxy.router, payload, &[]).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers.get("x-guard-provider").unwrap(), "secondary");
    assert_eq!(headers.get("x-guard-fallback").unwrap(), "true");
    assert_eq!(primary_hits.load(Ordering::SeqCst), 1);
    assert_eq!(secondary_hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn test_fallback_on_ttft_timeout() {
    let (slow_url, slow_hits) =
        spawn_mock_server(MockMode::SleepThenOk(Duration::from_secs(2))).await;
    let (fast_url, fast_hits) = spawn_mock_server(MockMode::OkJson).await;

    let routing = RoutingConfig {
        ttft_timeout_ms: 250,
        request_timeout_ms: 5000,
        circuit_breaker_failure_threshold: 3,
        circuit_breaker_cooldown_seconds: 30,
    };
    let proxy = build_test_proxy(
        vec![
            default_provider("slow-primary", slow_url, 1),
            default_provider("fast-secondary", fast_url, 2),
        ],
        BudgetConfig::default(),
        routing,
    );

    let started = std::time::Instant::now();
    let payload = json!({
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "TTFT timeout fallback test"}]
    });
    let (status, headers, _) = send_chat(&proxy.router, payload, &[]).await;
    let elapsed = started.elapsed();

    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers.get("x-guard-provider").unwrap(), "fast-secondary");
    assert_eq!(headers.get("x-guard-fallback").unwrap(), "true");
    assert!(
        elapsed < Duration::from_millis(1000),
        "Fallback took too long: {elapsed:?}"
    );
    assert_eq!(slow_hits.load(Ordering::SeqCst), 1);
    assert_eq!(fast_hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn test_streaming_tee_populates_cache_and_ledger() {
    let (url, hits) = spawn_mock_server(MockMode::StreamSse).await;
    let proxy = build_test_proxy(
        vec![default_provider("stream-provider", url, 1)],
        BudgetConfig::default(),
        RoutingConfig::default(),
    );

    let stream_payload = json!({
        "model": "gpt-4o-mini",
        "stream": true,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Stream Paris info"}]
    });
    let (s1, h1, b1) = send_chat(&proxy.router, stream_payload.clone(), &[]).await;
    assert_eq!(s1, StatusCode::OK);
    assert_eq!(h1.get("x-guard-cache").unwrap(), "MISS");
    assert_eq!(h1.get("x-guard-provider").unwrap(), "stream-provider");
    let sse_text = String::from_utf8(b1.to_vec()).unwrap();
    assert!(sse_text.contains("Streamed "));
    assert!(sse_text.contains("Paris answer."));
    assert!(sse_text.contains("data: [DONE]"));

    tokio::time::sleep(Duration::from_millis(100)).await;

    let non_stream_payload = json!({
        "model": "gpt-4o-mini",
        "stream": false,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Stream Paris info"}]
    });
    let (s2, h2, b2) = send_chat(&proxy.router, non_stream_payload, &[]).await;
    assert_eq!(s2, StatusCode::OK);
    assert_eq!(h2.get("x-guard-cache").unwrap(), "HIT");
    let resp_json: Value = serde_json::from_slice(&b2).unwrap();
    assert_eq!(
        resp_json["choices"][0]["message"]["content"],
        "Streamed Paris answer."
    );

    let (s3, h3, b3) = send_chat(&proxy.router, stream_payload, &[]).await;
    assert_eq!(s3, StatusCode::OK);
    assert_eq!(h3.get("x-guard-cache").unwrap(), "HIT");
    let cached_sse = String::from_utf8(b3.to_vec()).unwrap();
    assert!(cached_sse.contains("Streamed Paris answer."));
    assert!(cached_sse.contains("data: [DONE]"));

    assert_eq!(hits.load(Ordering::SeqCst), 1);

    let (day, month) = BudgetTracker::current_day_month();
    let stats = proxy.budget.get_global_stats(&day, &month).unwrap();
    assert_eq!(stats.total_requests, 3);
    assert_eq!(stats.cache_hits, 2);
    assert_eq!(stats.total_prompt_tokens, 15);
    assert_eq!(stats.total_completion_tokens, 4);
    assert!(stats.total_cost_usd > 0.0);
}

#[tokio::test]
async fn test_observability_endpoints() {
    let (url, _) = spawn_mock_server(MockMode::OkJson).await;
    let proxy = build_test_proxy(
        vec![default_provider("primary", url, 1)],
        BudgetConfig::default(),
        RoutingConfig::default(),
    );

    let payload = json!({
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello metrics"}]
    });
    let (_, h1, _) = send_chat(&proxy.router, payload.clone(), &[]).await;
    assert!(h1.get("x-guard-budget-remaining-daily-usd").is_some());
    let _ = send_chat(&proxy.router, payload.clone(), &[]).await;
    let _ = send_chat(
        &proxy.router,
        payload,
        &[("x-guard-cache-control", "no-cache")],
    )
    .await;

    for uri in [
        "/health",
        "/v1/models",
        "/stats",
        "/v1/guard/stats",
        "/metrics",
    ] {
        let req = Request::builder()
            .method("GET")
            .uri(uri)
            .body(Body::empty())
            .unwrap();
        let resp = proxy.router.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "endpoint {uri} failed");
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        if uri == "/metrics" {
            assert!(text.contains("llm_guard_requests_total"));
            assert!(text.contains("llm_guard_cache_hits_total"));
            assert!(text.contains("llm_guard_cache_bypasses_total"));
            assert!(text.contains("llm_guard_tokens_total"));
        } else if uri == "/health" {
            assert!(text.contains("\"status\":\"ok\""));
        } else if uri == "/stats" || uri == "/v1/guard/stats" {
            assert!(text.contains("\"cache_hits\":1"));
        }
    }
}

#[tokio::test]
async fn test_tool_calling_bypasses_cache_non_streaming() {
    let (url, hits) = spawn_mock_server(MockMode::ToolCallJson).await;
    let proxy = build_test_proxy(
        vec![default_provider("tool-provider", url, 1)],
        BudgetConfig::default(),
        RoutingConfig::default(),
    );

    let payload = json!({
        "model": "gpt-4o-mini",
        "temperature": 0.0,
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }],
        "messages": [{"role": "user", "content": "What is the weather in Istanbul?"}]
    });

    for _ in 0..2 {
        let (status, headers, body) = send_chat(&proxy.router, payload.clone(), &[]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers.get("x-guard-cache").unwrap(), "BYPASS");
        assert_eq!(
            headers.get("x-guard-cache-bypass-reason").unwrap(),
            "tool_calls"
        );
        assert!(headers.get("x-guard-budget-remaining-daily-usd").is_some());

        let resp_json: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(resp_json["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            resp_json["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );
    }

    assert_eq!(hits.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn test_tool_calling_streaming_passthrough_and_no_cache() {
    let (url, hits) = spawn_mock_server(MockMode::ToolCallStreamSse).await;
    let proxy = build_test_proxy(
        vec![default_provider("tool-stream", url, 1)],
        BudgetConfig::default(),
        RoutingConfig::default(),
    );

    let payload = json!({
        "model": "gpt-4o-mini",
        "stream": true,
        "temperature": 0.0,
        "tools": [{
            "type": "function",
            "function": {"name": "get_weather"}
        }],
        "messages": [{"role": "user", "content": "Weather in Ankara?"}]
    });

    let (status, headers, body) = send_chat(&proxy.router, payload, &[]).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers.get("x-guard-cache").unwrap(), "BYPASS");
    assert_eq!(
        headers.get("x-guard-cache-bypass-reason").unwrap(),
        "tool_calls"
    );

    let sse = String::from_utf8(body.to_vec()).unwrap();
    assert!(sse.contains("get_weather"));
    assert!(sse.contains("Ankara"));
    assert!(sse.contains("data: [DONE]"));

    tokio::time::sleep(Duration::from_millis(100)).await;

    let req = Request::builder()
        .method("GET")
        .uri("/health")
        .body(Body::empty())
        .unwrap();
    let health_resp = proxy.router.clone().oneshot(req).await.unwrap();
    let health_body = axum::body::to_bytes(health_resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let health_json: Value = serde_json::from_slice(&health_body).unwrap();
    assert_eq!(health_json["cache_entries"], 0);

    let (day, month) = BudgetTracker::current_day_month();
    let stats = proxy.budget.get_global_stats(&day, &month).unwrap();
    assert_eq!(stats.total_requests, 1);
    assert_eq!(stats.cache_hits, 0);
    assert!(stats.total_completion_tokens > 0);
    assert!(stats.total_cost_usd > 0.0);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn test_rejects_oversized_request_body() {
    let (url, hits) = spawn_mock_server(MockMode::OkJson).await;
    let tmp = TempDir::new().unwrap();
    let db_path = tmp.path().join("guard.db");
    let db = Database::open(&db_path).unwrap();
    let cache_cfg = CacheConfig {
        embedder: "hash".to_string(),
        ..Default::default()
    };
    let cache = Arc::new(CacheManager::new(cache_cfg.clone(), db.clone(), None).unwrap());
    let metrics = Arc::new(Metrics::new().unwrap());
    let providers = vec![default_provider("primary", url, 1)];
    let router = Arc::new(
        ProviderRouter::new(
            providers.clone(),
            RoutingConfig::default(),
            Arc::clone(&metrics),
        )
        .unwrap(),
    );
    let config = GuardConfig {
        server: ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            storage_path: db_path.to_string_lossy().to_string(),
            max_body_bytes: 256,
        },
        cache: cache_cfg,
        budget: BudgetConfig::default(),
        routing: RoutingConfig::default(),
        providers,
        pricing: HashMap::new(),
    };
    let app = build_router(Arc::new(AppState {
        config,
        cache,
        budget: Arc::new(BudgetTracker::new(BudgetConfig::default(), db)),
        router,
        tokenizer: TokenCounter::new(),
        pricing: PricingEngine::new(HashMap::new()),
        metrics,
    }));

    let huge_prompt = "a".repeat(1024);
    let (status, _, _) = send_chat(
        &app,
        json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": huge_prompt}]
        }),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(hits.load(Ordering::SeqCst), 0);
}
