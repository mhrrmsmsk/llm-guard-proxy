use crate::budget::{
    BudgetExceededError, BudgetStatus, BudgetTracker, LedgerEntry, PricingEngine, TokenCounter,
};
use crate::cache::{CacheManager, CacheStoreInput};
use crate::config::GuardConfig;
use crate::metrics::{handle_metrics, handle_stats, Metrics};
use crate::proxy::router::{ProviderHealth, ProviderResponse, ProviderRouter, RouterError};
use crate::proxy::stream::{spawn_streaming_tee, sse_from_cached_response};
use crate::proxy::{
    exact_cache_key, extract_last_user_message, semantic_scope_key, ChatCompletionRequest,
    ChatCompletionResponse, OpenAiErrorResponse,
};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::response::Builder as ResponseBuilder;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use chrono::Utc;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tower_http::cors::CorsLayer;
use tracing::{error, info, warn};

pub struct AppState {
    pub config: GuardConfig,
    pub cache: Arc<CacheManager>,
    pub budget: Arc<BudgetTracker>,
    pub router: Arc<ProviderRouter>,
    pub tokenizer: TokenCounter,
    pub pricing: PricingEngine,
    pub metrics: Arc<Metrics>,
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let max_body_bytes = state.config.server.max_body_bytes;
    Router::new()
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/models", get(handle_models))
        .route("/metrics", get(handle_metrics))
        .route("/stats", get(handle_stats))
        .route("/v1/guard/stats", get(handle_stats))
        .route("/health", get(handle_health))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn handle_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let req_start = Instant::now();

    let req: ChatCompletionRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(err) => {
            return OpenAiErrorResponse::into_response_with_status(
                StatusCode::BAD_REQUEST,
                format!("Invalid ChatCompletionRequest: {err}"),
                "invalid_request_error",
                Some("invalid_request"),
            );
        }
    };

    let is_stream = req.stream.unwrap_or(false);
    let tenant = state.budget.extract_tenant(&headers);

    // Stage 1: Budget Guard
    let budget_status = match state.budget.check_budget(&tenant).await {
        Ok(status) => status,
        Err(err) => {
            if let Some(exceeded) = err.downcast_ref::<BudgetExceededError>() {
                state
                    .metrics
                    .budget_rejections_total
                    .with_label_values(&[&exceeded.tenant, exceeded.window])
                    .inc();
                state
                    .metrics
                    .requests_total
                    .with_label_values(&["429", "bypass", "guard", &req.model])
                    .inc();
                warn!(
                    tenant = %exceeded.tenant,
                    window = exceeded.window,
                    spent_usd = exceeded.spent_usd,
                    limit_usd = exceeded.limit_usd,
                    "Request rejected by budget guard"
                );
                return OpenAiErrorResponse::into_response_with_status(
                    StatusCode::TOO_MANY_REQUESTS,
                    exceeded.to_string(),
                    "insufficient_quota",
                    Some("budget_exceeded"),
                );
            }
            error!("Budget check failed unexpectedly: {err}");
            return OpenAiErrorResponse::into_response_with_status(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal budget check failure",
                "server_error",
                None,
            );
        }
    };

    let no_cache_header = headers
        .get("x-guard-cache-control")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("no-cache"));

    let bypass_reason: Option<&'static str> = if no_cache_header {
        Some("no_cache")
    } else if !state.config.cache.cache_tool_calls && req.has_tools() {
        Some("tool_calls")
    } else if req.n.unwrap_or(1) > 1 {
        Some("multi_choice")
    } else {
        None
    };

    let exact_key = if bypass_reason.is_none() {
        Some(exact_cache_key(&req))
    } else {
        None
    };
    let scope_key = if bypass_reason.is_none() {
        Some(semantic_scope_key(&req))
    } else {
        None
    };
    let last_user_msg = if bypass_reason.is_none() {
        extract_last_user_message(&req.messages)
    } else {
        None
    };

    // Stage 2 & 3: Exact & Semantic Cache Check
    let mut precomputed_embedding: Option<Vec<f32>> = None;
    if let (Some(ek), Some(sk)) = (exact_key.as_deref(), scope_key.as_deref()) {
        if let Some(hit) = state.cache.lookup_exact(ek).await {
            let latency_ms = req_start.elapsed().as_millis() as u64;
            record_cache_hit_observability(&state, &tenant, &req.model, "exact", latency_ms).await;
            return build_cache_hit_response(
                &hit.response_json,
                is_stream,
                "exact",
                None,
                latency_ms,
                state.config.budget.enabled.then_some(&budget_status),
            );
        }

        if let Some(ref user_text) = last_user_msg {
            let (sem_hit, computed_vec) = state
                .cache
                .lookup_semantic(sk, user_text, req.temperature)
                .await;
            precomputed_embedding = computed_vec;
            if let Some(hit) = sem_hit {
                let latency_ms = req_start.elapsed().as_millis() as u64;
                record_cache_hit_observability(&state, &tenant, &req.model, "semantic", latency_ms)
                    .await;
                return build_cache_hit_response(
                    &hit.response_json,
                    is_stream,
                    "semantic",
                    hit.similarity,
                    latency_ms,
                    state.config.budget.enabled.then_some(&budget_status),
                );
            }
        }
    }

    if let Some(reason) = bypass_reason {
        state
            .metrics
            .cache_bypasses_total
            .with_label_values(&[reason])
            .inc();
    } else {
        state.metrics.cache_misses_total.inc();
    }

    // Stage 4: Smart Routing & Circuit Breaker (Fallback)
    let est_prompt_tokens = state.tokenizer.count_messages(&req.model, &req.messages);
    let cache_label = if bypass_reason.is_some() {
        "bypass"
    } else {
        "miss"
    };
    let ledger_cache_status = if bypass_reason.is_some() {
        "BYPASS"
    } else {
        "MISS"
    };

    let upstream = match state.router.send_with_fallback(&req, &body).await {
        Ok(resp) => resp,
        Err(RouterError::NoMatchingProvider(model)) => {
            state
                .metrics
                .requests_total
                .with_label_values(&["400", cache_label, "none", &model])
                .inc();
            return OpenAiErrorResponse::into_response_with_status(
                StatusCode::BAD_REQUEST,
                format!("No configured provider supports model '{model}'"),
                "invalid_request_error",
                Some("model_not_found"),
            );
        }
        Err(RouterError::AllProvidersFailed { model, last_error }) => {
            state
                .metrics
                .requests_total
                .with_label_values(&["502", cache_label, "none", &model])
                .inc();
            error!(model = %model, error = %last_error, "All upstream providers failed");
            return OpenAiErrorResponse::into_response_with_status(
                StatusCode::BAD_GATEWAY,
                format!("All upstream providers failed: {last_error}"),
                "api_error",
                Some("upstream_unavailable"),
            );
        }
    };

    match upstream {
        ProviderResponse::UpstreamClientError {
            provider,
            status,
            body_bytes,
            ttft_ms,
            fallback_used,
            fallback_from,
        } => {
            let latency_ms = req_start.elapsed().as_millis() as u64;
            state
                .metrics
                .requests_total
                .with_label_values(&[
                    &status.as_u16().to_string(),
                    cache_label,
                    &provider.name,
                    &req.model,
                ])
                .inc();
            info!(
                status = status.as_u16(),
                cache = ledger_cache_status,
                bypass_reason = ?bypass_reason,
                provider = %provider.name,
                model = %req.model,
                latency_ms,
                ttft_ms,
                fallback_used,
                fallback_from = ?fallback_from,
                "Proxy upstream 4xx passthrough"
            );

            let mut builder = Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, "application/json")
                .header("X-Guard-Provider", &provider.name)
                .header("X-Guard-Latency-Ms", latency_ms.to_string())
                .header("X-Guard-TTFT-Ms", ttft_ms.to_string());
            builder = apply_cache_status_headers(builder, bypass_reason);
            if fallback_used {
                builder = builder.header("X-Guard-Fallback", "true");
            }
            if state.config.budget.enabled {
                builder = apply_budget_header(builder, &budget_status, 0.0);
            }
            builder
                .body(Body::from(body_bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }

        ProviderResponse::NonStreaming {
            provider,
            status,
            body_bytes,
            ttft_ms,
            fallback_used,
            fallback_from,
        } => {
            let latency_ms = req_start.elapsed().as_millis() as u64;
            let parsed = serde_json::from_slice::<ChatCompletionResponse>(&body_bytes).ok();

            let (prompt_tokens, completion_tokens) = if let Some(ref resp) = parsed {
                if let Some(usage) = resp.usage {
                    (usage.prompt_tokens, usage.completion_tokens)
                } else {
                    let comp_text = resp
                        .choices
                        .first()
                        .map(|c| c.message.text_content())
                        .unwrap_or_default();
                    (
                        est_prompt_tokens,
                        state.tokenizer.count_text(&req.model, &comp_text),
                    )
                }
            } else {
                (est_prompt_tokens, 0)
            };

            let cost_usd = state.pricing.calculate_cost_usd(
                &req.model,
                Some(&provider),
                prompt_tokens,
                completion_tokens,
            );

            record_upstream_observability(
                &state,
                UpstreamRecordParams {
                    tenant: &tenant,
                    provider: &provider.name,
                    model: &req.model,
                    status_code: status.as_u16(),
                    cache_label,
                    ledger_cache_status,
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                    latency_ms,
                    ttft_ms,
                    record_ttft: true,
                    fallback_used,
                },
            )
            .await;

            let response_has_tools = parsed
                .as_ref()
                .is_some_and(ChatCompletionResponse::has_tool_calls);
            let allow_store = bypass_reason.is_none()
                && status.is_success()
                && parsed.is_some()
                && (state.config.cache.cache_tool_calls || !response_has_tools);

            if allow_store {
                if let (Some(ek), Some(sk)) = (exact_key, scope_key) {
                    if let Ok(resp_json) = String::from_utf8(body_bytes.to_vec()) {
                        if let Err(err) = state
                            .cache
                            .store(CacheStoreInput {
                                exact_key: ek,
                                scope_key: sk,
                                model: req.model.clone(),
                                last_user_message: last_user_msg,
                                response_json: resp_json,
                                temperature: req.temperature,
                                precomputed_embedding,
                            })
                            .await
                        {
                            warn!("Failed to store response in cache: {err}");
                        } else {
                            state
                                .metrics
                                .cache_entries
                                .set(state.cache.entry_count().await as i64);
                        }
                    }
                }
            }

            info!(
                status = status.as_u16(),
                cache = ledger_cache_status,
                bypass_reason = ?bypass_reason,
                provider = %provider.name,
                model = %req.model,
                prompt_tokens,
                completion_tokens,
                cost_usd = format!("{cost_usd:.6}"),
                latency_ms,
                ttft_ms,
                fallback_used,
                fallback_from = ?fallback_from,
                "Request completed"
            );

            let mut builder = Response::builder()
                .status(status)
                .header(header::CONTENT_TYPE, "application/json")
                .header("X-Guard-Provider", &provider.name)
                .header("X-Guard-Cost-USD", format!("{cost_usd:.6}"))
                .header("X-Guard-Latency-Ms", latency_ms.to_string())
                .header("X-Guard-TTFT-Ms", ttft_ms.to_string());
            builder = apply_cache_status_headers(builder, bypass_reason);
            if fallback_used {
                builder = builder.header("X-Guard-Fallback", "true");
            }
            if state.config.budget.enabled {
                builder = apply_budget_header(builder, &budget_status, cost_usd);
            }
            builder
                .body(Body::from(body_bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }

        // Stage 5 & 6: Streaming Tee + Background Cache & Ledger
        ProviderResponse::Streaming {
            provider,
            first_chunk,
            rest_stream,
            ttft_ms,
            fallback_used,
            fallback_from,
        } => {
            let est_input_cost =
                state
                    .pricing
                    .calculate_cost_usd(&req.model, Some(&provider), est_prompt_tokens, 0);
            state
                .metrics
                .ttft_seconds
                .with_label_values(&[&provider.name])
                .observe(ttft_ms as f64 / 1000.0);

            let state_bg = Arc::clone(&state);
            let tenant_bg = tenant.clone();
            let model_bg = req.model.clone();
            let temperature = req.temperature;
            let provider_bg = provider.clone();
            let chunk_idle_timeout = Duration::from_millis(state.config.routing.request_timeout_ms);

            let body = spawn_streaming_tee(
                first_chunk,
                rest_stream,
                req.model.clone(),
                chunk_idle_timeout,
                move |acc_res| async move {
                    let latency_ms = req_start.elapsed().as_millis() as u64;
                    let (prompt_tokens, completion_tokens) = if let Some(u) = acc_res.usage {
                        (u.prompt_tokens, u.completion_tokens)
                    } else {
                        let text_tokens = state_bg
                            .tokenizer
                            .count_text(&model_bg, &acc_res.assistant_text);
                        let tool_tokens = state_bg
                            .tokenizer
                            .count_text(&model_bg, &acc_res.tool_call_text);
                        (est_prompt_tokens, text_tokens + tool_tokens)
                    };

                    let cost_usd = state_bg.pricing.calculate_cost_usd(
                        &model_bg,
                        Some(&provider_bg),
                        prompt_tokens,
                        completion_tokens,
                    );

                    record_upstream_observability(
                        &state_bg,
                        UpstreamRecordParams {
                            tenant: &tenant_bg,
                            provider: &provider_bg.name,
                            model: &model_bg,
                            status_code: 200,
                            cache_label,
                            ledger_cache_status,
                            prompt_tokens,
                            completion_tokens,
                            cost_usd,
                            latency_ms,
                            ttft_ms,
                            record_ttft: false,
                            fallback_used,
                        },
                    )
                    .await;

                    let allow_store = bypass_reason.is_none()
                        && acc_res.completed_cleanly
                        && !acc_res.has_tool_calls;

                    if allow_store {
                        if let (Some(ek), Some(sk), Some(resp)) =
                            (exact_key, scope_key, acc_res.response)
                        {
                            if let Ok(resp_json) = serde_json::to_string(&resp) {
                                if let Err(err) = state_bg
                                    .cache
                                    .store(CacheStoreInput {
                                        exact_key: ek,
                                        scope_key: sk,
                                        model: model_bg.clone(),
                                        last_user_message: last_user_msg,
                                        response_json: resp_json,
                                        temperature,
                                        precomputed_embedding,
                                    })
                                    .await
                                {
                                    warn!("Failed to store streamed response in cache: {err}");
                                } else {
                                    state_bg
                                        .metrics
                                        .cache_entries
                                        .set(state_bg.cache.entry_count().await as i64);
                                }
                            }
                        }
                    }

                    info!(
                        status = 200,
                        stream = true,
                        cache = ledger_cache_status,
                        bypass_reason = ?bypass_reason,
                        has_tool_calls = acc_res.has_tool_calls,
                        provider = %provider_bg.name,
                        model = %model_bg,
                        prompt_tokens,
                        completion_tokens,
                        cost_usd = format!("{cost_usd:.6}"),
                        latency_ms,
                        ttft_ms,
                        fallback_used,
                        fallback_from = ?fallback_from,
                        "Stream completed"
                    );
                },
            );

            let mut builder = Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                .header(header::CACHE_CONTROL, "no-cache")
                .header("X-Guard-Provider", &provider.name)
                .header("X-Guard-Est-Input-Cost-USD", format!("{est_input_cost:.6}"))
                .header("X-Guard-TTFT-Ms", ttft_ms.to_string());
            builder = apply_cache_status_headers(builder, bypass_reason);
            if fallback_used {
                builder = builder.header("X-Guard-Fallback", "true");
            }
            if state.config.budget.enabled {
                builder = apply_budget_header(builder, &budget_status, est_input_cost);
            }
            builder
                .body(body)
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
    }
}

fn apply_cache_status_headers(
    mut builder: ResponseBuilder,
    bypass_reason: Option<&'static str>,
) -> ResponseBuilder {
    if let Some(reason) = bypass_reason {
        builder = builder
            .header("X-Guard-Cache", "BYPASS")
            .header("X-Guard-Cache-Bypass-Reason", reason);
    } else {
        builder = builder.header("X-Guard-Cache", "MISS");
    }
    builder
}

fn apply_budget_header(
    builder: ResponseBuilder,
    budget_status: &BudgetStatus,
    request_cost: f64,
) -> ResponseBuilder {
    let remaining =
        (budget_status.daily_limit_usd - budget_status.daily_spent_usd - request_cost).max(0.0);
    builder.header(
        "X-Guard-Budget-Remaining-Daily-USD",
        format!("{remaining:.6}"),
    )
}

fn build_cache_hit_response(
    resp_json: &str,
    is_stream: bool,
    cache_type: &str,
    similarity: Option<f32>,
    latency_ms: u64,
    budget_status: Option<&BudgetStatus>,
) -> Response {
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header("X-Guard-Cache", "HIT")
        .header("X-Guard-Cache-Type", cache_type)
        .header("X-Guard-Provider", "cache")
        .header("X-Guard-Cost-USD", "0.000000")
        .header("X-Guard-Latency-Ms", latency_ms.to_string());

    if let Some(sim) = similarity {
        builder = builder.header("X-Guard-Cache-Similarity", format!("{sim:.4}"));
    }
    if let Some(status) = budget_status {
        builder = apply_budget_header(builder, status, 0.0);
    }

    if is_stream {
        builder
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(sse_from_cached_response(resp_json))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
    } else {
        builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(resp_json.to_string()))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
    }
}

async fn record_cache_hit_observability(
    state: &Arc<AppState>,
    tenant: &str,
    model: &str,
    cache_type: &str,
    latency_ms: u64,
) {
    let cache_label = if cache_type == "exact" {
        "hit_exact"
    } else {
        "hit_semantic"
    };
    let ledger_status = if cache_type == "exact" {
        "HIT_EXACT"
    } else {
        "HIT_SEMANTIC"
    };

    state
        .metrics
        .cache_hits_total
        .with_label_values(&[cache_type])
        .inc();
    state
        .metrics
        .requests_total
        .with_label_values(&["200", cache_label, "cache", model])
        .inc();
    state
        .metrics
        .request_duration_seconds
        .with_label_values(&[cache_label, "cache"])
        .observe(latency_ms as f64 / 1000.0);

    let (day, month) = BudgetTracker::current_day_month();
    if let Err(err) = state
        .budget
        .record_ledger(LedgerEntry {
            timestamp: Utc::now().timestamp(),
            day,
            month,
            tenant: tenant.to_string(),
            provider: "cache".to_string(),
            model: model.to_string(),
            prompt_tokens: 0,
            completion_tokens: 0,
            cost_usd: 0.0,
            cache_status: ledger_status.to_string(),
            latency_ms,
            ttft_ms: None,
            fallback_used: false,
        })
        .await
    {
        warn!("Failed to record cache hit ledger entry: {err}");
    }

    info!(
        status = 200,
        cache = ledger_status,
        provider = "cache",
        model = %model,
        cost_usd = "0.000000",
        latency_ms,
        "Cache hit"
    );
}

struct UpstreamRecordParams<'a> {
    tenant: &'a str,
    provider: &'a str,
    model: &'a str,
    status_code: u16,
    cache_label: &'a str,
    ledger_cache_status: &'a str,
    prompt_tokens: u32,
    completion_tokens: u32,
    cost_usd: f64,
    latency_ms: u64,
    ttft_ms: u64,
    record_ttft: bool,
    fallback_used: bool,
}

async fn record_upstream_observability(state: &Arc<AppState>, params: UpstreamRecordParams<'_>) {
    let status_str = params.status_code.to_string();
    state
        .metrics
        .requests_total
        .with_label_values(&[
            &status_str,
            params.cache_label,
            params.provider,
            params.model,
        ])
        .inc();
    state
        .metrics
        .request_duration_seconds
        .with_label_values(&[params.cache_label, params.provider])
        .observe(params.latency_ms as f64 / 1000.0);
    if params.record_ttft {
        state
            .metrics
            .ttft_seconds
            .with_label_values(&[params.provider])
            .observe(params.ttft_ms as f64 / 1000.0);
    }
    state
        .metrics
        .tokens_total
        .with_label_values(&["prompt", params.provider, params.model])
        .inc_by(params.prompt_tokens as u64);
    state
        .metrics
        .tokens_total
        .with_label_values(&["completion", params.provider, params.model])
        .inc_by(params.completion_tokens as u64);
    if params.cost_usd > 0.0 {
        state
            .metrics
            .cost_usd_total
            .with_label_values(&[params.tenant, params.provider, params.model])
            .inc_by(params.cost_usd);
    }

    let (day, month) = BudgetTracker::current_day_month();
    if let Err(err) = state
        .budget
        .record_ledger(LedgerEntry {
            timestamp: Utc::now().timestamp(),
            day,
            month,
            tenant: params.tenant.to_string(),
            provider: params.provider.to_string(),
            model: params.model.to_string(),
            prompt_tokens: params.prompt_tokens,
            completion_tokens: params.completion_tokens,
            cost_usd: params.cost_usd,
            cache_status: params.ledger_cache_status.to_string(),
            latency_ms: params.latency_ms,
            ttft_ms: Some(params.ttft_ms),
            fallback_used: params.fallback_used,
        })
        .await
    {
        warn!("Failed to record upstream ledger entry: {err}");
    }
}

async fn handle_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mut model_ids = BTreeSet::new();
    for p in state.router.providers() {
        for m in &p.models {
            if m != "*" {
                model_ids.insert(m.clone());
            }
        }
        if let Some(ref rewrite) = p.model_rewrite {
            model_ids.insert(rewrite.clone());
        }
    }
    if model_ids.is_empty() {
        model_ids.insert("gpt-4o-mini".to_string());
    }

    let data: Vec<Value> = model_ids
        .into_iter()
        .map(|id| {
            json!({
                "id": id,
                "object": "model",
                "created": 0,
                "owned_by": "llm-guard-proxy"
            })
        })
        .collect();

    Json(json!({
        "object": "list",
        "data": data
    }))
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
    embedder: &'static str,
    cache_entries: usize,
    providers: Vec<ProviderHealth>,
}

async fn handle_health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let cache_entries = state.cache.entry_count().await;
    let providers = state.router.provider_statuses().await;
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        embedder: state.cache.embedder_name(),
        cache_entries,
        providers,
    })
}
