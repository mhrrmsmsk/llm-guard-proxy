use crate::budget::{BudgetTracker, StatsSnapshot};
use crate::proxy::handler::AppState;
use crate::proxy::router::ProviderHealth;
use crate::proxy::OpenAiErrorResponse;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use prometheus::{
    CounterVec, Encoder, HistogramOpts, HistogramVec, IntCounter, IntCounterVec, IntGauge,
    IntGaugeVec, Opts, Registry, TextEncoder,
};
use serde::Serialize;
use std::sync::Arc;

pub struct Metrics {
    registry: Registry,
    pub requests_total: IntCounterVec,
    pub cache_hits_total: IntCounterVec,
    pub cache_misses_total: IntCounter,
    pub cache_bypasses_total: IntCounterVec,
    pub fallbacks_total: IntCounterVec,
    pub budget_rejections_total: IntCounterVec,
    pub cost_usd_total: CounterVec,
    pub tokens_total: IntCounterVec,
    pub request_duration_seconds: HistogramVec,
    pub ttft_seconds: HistogramVec,
    pub cache_entries: IntGauge,
    pub circuit_breaker_open: IntGaugeVec,
}

impl Metrics {
    pub fn new() -> anyhow::Result<Self> {
        let registry = Registry::new();

        let requests_total = IntCounterVec::new(
            Opts::new("llm_guard_requests_total", "Total proxy requests handled"),
            &["status", "cache", "provider", "model"],
        )?;
        let cache_hits_total = IntCounterVec::new(
            Opts::new("llm_guard_cache_hits_total", "Total cache hits"),
            &["cache_type"],
        )?;
        let cache_misses_total = IntCounter::new(
            "llm_guard_cache_misses_total",
            "Total cache misses forwarded upstream",
        )?;
        let cache_bypasses_total = IntCounterVec::new(
            Opts::new(
                "llm_guard_cache_bypasses_total",
                "Total requests bypassing cache by reason",
            ),
            &["reason"],
        )?;
        let fallbacks_total = IntCounterVec::new(
            Opts::new(
                "llm_guard_fallbacks_total",
                "Total provider fallback transitions",
            ),
            &["from_provider", "to_provider", "reason"],
        )?;
        let budget_rejections_total = IntCounterVec::new(
            Opts::new(
                "llm_guard_budget_rejections_total",
                "Total requests rejected by budget guard",
            ),
            &["tenant", "window"],
        )?;
        let cost_usd_total = CounterVec::new(
            Opts::new("llm_guard_cost_usd_total", "Total recorded USD cost"),
            &["tenant", "provider", "model"],
        )?;
        let tokens_total = IntCounterVec::new(
            Opts::new("llm_guard_tokens_total", "Total tokens processed"),
            &["direction", "provider", "model"],
        )?;
        let request_duration_seconds = HistogramVec::new(
            HistogramOpts::new(
                "llm_guard_request_duration_seconds",
                "End-to-end request duration in seconds",
            )
            .buckets(vec![
                0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
            ]),
            &["cache", "provider"],
        )?;
        let ttft_seconds = HistogramVec::new(
            HistogramOpts::new(
                "llm_guard_ttft_seconds",
                "Upstream time-to-first-token/byte in seconds",
            )
            .buckets(vec![
                0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0,
            ]),
            &["provider"],
        )?;
        let cache_entries = IntGauge::new(
            "llm_guard_cache_entries",
            "Current active entries stored in cache",
        )?;
        let circuit_breaker_open = IntGaugeVec::new(
            Opts::new(
                "llm_guard_circuit_breaker_open",
                "1 when provider circuit breaker is open, 0 otherwise",
            ),
            &["provider"],
        )?;

        registry.register(Box::new(requests_total.clone()))?;
        registry.register(Box::new(cache_hits_total.clone()))?;
        registry.register(Box::new(cache_misses_total.clone()))?;
        registry.register(Box::new(cache_bypasses_total.clone()))?;
        registry.register(Box::new(fallbacks_total.clone()))?;
        registry.register(Box::new(budget_rejections_total.clone()))?;
        registry.register(Box::new(cost_usd_total.clone()))?;
        registry.register(Box::new(tokens_total.clone()))?;
        registry.register(Box::new(request_duration_seconds.clone()))?;
        registry.register(Box::new(ttft_seconds.clone()))?;
        registry.register(Box::new(cache_entries.clone()))?;
        registry.register(Box::new(circuit_breaker_open.clone()))?;

        Ok(Self {
            registry,
            requests_total,
            cache_hits_total,
            cache_misses_total,
            cache_bypasses_total,
            fallbacks_total,
            budget_rejections_total,
            cost_usd_total,
            tokens_total,
            request_duration_seconds,
            ttft_seconds,
            cache_entries,
            circuit_breaker_open,
        })
    }

    pub fn render_text(&self) -> String {
        let encoder = TextEncoder::new();
        let metric_families = self.registry.gather();
        let mut buffer = Vec::new();
        if encoder.encode(&metric_families, &mut buffer).is_ok() {
            String::from_utf8_lossy(&buffer).into_owned()
        } else {
            String::new()
        }
    }
}

pub async fn handle_metrics(State(state): State<Arc<AppState>>) -> Response {
    let text = state.metrics.render_text();
    Response::builder()
        .status(StatusCode::OK)
        .header(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
        )
        .body(Body::from(text))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

#[derive(Serialize)]
struct GuardStatsResponse {
    cache_entries: usize,
    embedder: &'static str,
    providers: Vec<ProviderHealth>,
    ledger: StatsSnapshot,
}

pub async fn handle_stats(State(state): State<Arc<AppState>>) -> Response {
    let (day, month) = BudgetTracker::current_day_month();
    let budget = Arc::clone(&state.budget);
    let ledger =
        match tokio::task::spawn_blocking(move || budget.get_global_stats(&day, &month)).await {
            Ok(Ok(snap)) => snap,
            Ok(Err(err)) => {
                return OpenAiErrorResponse::into_response_with_status(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Failed to query stats: {err}"),
                    "server_error",
                    None,
                );
            }
            Err(err) => {
                return OpenAiErrorResponse::into_response_with_status(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Stats query task failed: {err}"),
                    "server_error",
                    None,
                );
            }
        };

    let resp = GuardStatsResponse {
        cache_entries: state.cache.entry_count().await,
        embedder: state.cache.embedder_name(),
        providers: state.router.provider_statuses().await,
        ledger,
    };
    Json(resp).into_response()
}
