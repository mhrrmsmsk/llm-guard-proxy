use crate::config::{ProviderConfig, RoutingConfig};
use crate::metrics::Metrics;
use crate::proxy::ChatCompletionRequest;
use axum::http::StatusCode;
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use serde::Serialize;
use serde_json::Value;
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tokio::time::Instant;
use tracing::{info, warn};

pub type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BreakerPhase {
    Closed { consecutive_failures: u32 },
    Open { opened_at: Instant },
    HalfOpen,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProviderHealth {
    pub name: String,
    pub priority: u32,
    pub circuit_state: String,
}

pub enum ProviderResponse {
    NonStreaming {
        provider: ProviderConfig,
        status: StatusCode,
        body_bytes: Bytes,
        ttft_ms: u64,
        fallback_used: bool,
        fallback_from: Option<String>,
    },
    Streaming {
        provider: ProviderConfig,
        first_chunk: Bytes,
        rest_stream: ByteStream,
        ttft_ms: u64,
        fallback_used: bool,
        fallback_from: Option<String>,
    },
    /// Upstream returned a 4xx client error (other than 429); forward directly without tripping breaker.
    UpstreamClientError {
        provider: ProviderConfig,
        status: StatusCode,
        body_bytes: Bytes,
        ttft_ms: u64,
        fallback_used: bool,
        fallback_from: Option<String>,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum RouterError {
    #[error("No configured provider supports model '{0}'")]
    NoMatchingProvider(String),
    #[error("All providers failed for model '{model}': {last_error}")]
    AllProvidersFailed { model: String, last_error: String },
}

pub struct ProviderRouter {
    client: reqwest::Client,
    providers: Vec<ProviderConfig>,
    routing: RoutingConfig,
    breakers: Arc<RwLock<HashMap<String, BreakerPhase>>>,
    metrics: Arc<Metrics>,
}

impl ProviderRouter {
    pub fn new(
        mut providers: Vec<ProviderConfig>,
        routing: RoutingConfig,
        metrics: Arc<Metrics>,
    ) -> anyhow::Result<Self> {
        providers.sort_by_key(|p| p.priority);

        let client = reqwest::Client::builder()
            .pool_max_idle_per_host(32)
            .tcp_keepalive(Duration::from_secs(30))
            .connect_timeout(Duration::from_millis(routing.ttft_timeout_ms))
            .build()?;

        let mut breakers = HashMap::new();
        for p in &providers {
            breakers.insert(
                p.name.clone(),
                BreakerPhase::Closed {
                    consecutive_failures: 0,
                },
            );
            metrics
                .circuit_breaker_open
                .with_label_values(&[&p.name])
                .set(0);
        }

        Ok(Self {
            client,
            providers,
            routing,
            breakers: Arc::new(RwLock::new(breakers)),
            metrics,
        })
    }

    pub fn providers(&self) -> &[ProviderConfig] {
        &self.providers
    }

    pub async fn provider_statuses(&self) -> Vec<ProviderHealth> {
        let cooldown = Duration::from_secs(self.routing.circuit_breaker_cooldown_seconds);
        let guard = self.breakers.read().await;
        self.providers
            .iter()
            .map(|p| {
                let state = match guard.get(&p.name) {
                    Some(BreakerPhase::Open { opened_at }) if opened_at.elapsed() < cooldown => {
                        "open"
                    }
                    Some(BreakerPhase::Open { .. }) | Some(BreakerPhase::HalfOpen) => "half_open",
                    _ => "closed",
                };
                ProviderHealth {
                    name: p.name.clone(),
                    priority: p.priority,
                    circuit_state: state.to_string(),
                }
            })
            .collect()
    }

    async fn select_candidates(&self, model: &str) -> (Vec<ProviderConfig>, Option<String>) {
        let matching: Vec<ProviderConfig> = self
            .providers
            .iter()
            .filter(|p| p.supports_model(model))
            .cloned()
            .collect();

        if matching.is_empty() {
            return (Vec::new(), None);
        }

        let cooldown = Duration::from_secs(self.routing.circuit_breaker_cooldown_seconds);
        let mut available = Vec::new();
        let mut open_probed: Vec<(Instant, ProviderConfig)> = Vec::new();
        let mut skipped_open_name: Option<String> = None;

        {
            let mut guard = self.breakers.write().await;
            for p in matching {
                let phase = guard.get(&p.name).copied().unwrap_or(BreakerPhase::Closed {
                    consecutive_failures: 0,
                });
                match phase {
                    BreakerPhase::Open { opened_at } => {
                        if opened_at.elapsed() >= cooldown {
                            guard.insert(p.name.clone(), BreakerPhase::HalfOpen);
                            self.metrics
                                .circuit_breaker_open
                                .with_label_values(&[&p.name])
                                .set(0);
                            available.push(p);
                        } else {
                            if skipped_open_name.is_none() {
                                skipped_open_name = Some(p.name.clone());
                            }
                            open_probed.push((opened_at, p));
                        }
                    }
                    BreakerPhase::Closed { .. } | BreakerPhase::HalfOpen => {
                        available.push(p);
                    }
                }
            }
        }

        if available.is_empty() {
            open_probed.sort_by_key(|(opened_at, _)| *opened_at);
            (open_probed.into_iter().map(|(_, p)| p).collect(), None)
        } else {
            (available, skipped_open_name)
        }
    }

    async fn record_success(&self, provider_name: &str) {
        let mut guard = self.breakers.write().await;
        let prev = guard.insert(
            provider_name.to_string(),
            BreakerPhase::Closed {
                consecutive_failures: 0,
            },
        );
        self.metrics
            .circuit_breaker_open
            .with_label_values(&[provider_name])
            .set(0);
        if matches!(
            prev,
            Some(BreakerPhase::HalfOpen | BreakerPhase::Open { .. })
        ) {
            info!(provider = %provider_name, "Circuit breaker closed after recovery");
        }
    }

    async fn record_failure(&self, provider_name: &str) {
        let threshold = self.routing.circuit_breaker_failure_threshold;
        let mut guard = self.breakers.write().await;
        let current = guard
            .get(provider_name)
            .copied()
            .unwrap_or(BreakerPhase::Closed {
                consecutive_failures: 0,
            });
        let next = match current {
            BreakerPhase::HalfOpen => BreakerPhase::Open {
                opened_at: Instant::now(),
            },
            BreakerPhase::Closed {
                consecutive_failures,
            } => {
                let next_count = consecutive_failures + 1;
                if next_count >= threshold {
                    warn!(
                        provider = %provider_name,
                        failures = next_count,
                        cooldown_secs = self.routing.circuit_breaker_cooldown_seconds,
                        "Opening circuit breaker"
                    );
                    BreakerPhase::Open {
                        opened_at: Instant::now(),
                    }
                } else {
                    BreakerPhase::Closed {
                        consecutive_failures: next_count,
                    }
                }
            }
            BreakerPhase::Open { .. } => BreakerPhase::Open {
                opened_at: Instant::now(),
            },
        };
        let is_open = matches!(next, BreakerPhase::Open { .. });
        guard.insert(provider_name.to_string(), next);
        self.metrics
            .circuit_breaker_open
            .with_label_values(&[provider_name])
            .set(if is_open { 1 } else { 0 });
    }

    pub async fn send_with_fallback(
        &self,
        req: &ChatCompletionRequest,
        raw_body: &Bytes,
    ) -> Result<ProviderResponse, RouterError> {
        let (candidates, skipped_open) = self.select_candidates(&req.model).await;
        if candidates.is_empty() {
            return Err(RouterError::NoMatchingProvider(req.model.clone()));
        }

        let is_stream = req.stream.unwrap_or(false);
        let ttft_timeout = Duration::from_millis(self.routing.ttft_timeout_ms);
        let req_timeout = Duration::from_millis(self.routing.request_timeout_ms);

        let mut last_error = String::new();
        let bypassed_open_circuit = skipped_open.is_some();
        let mut failed_provider: Option<(String, &'static str)> =
            skipped_open.map(|name| (name, "circuit_open"));

        for (idx, provider) in candidates.iter().enumerate() {
            let fallback_used = idx > 0 || bypassed_open_circuit;
            if let Some((ref from_provider, reason)) = failed_provider {
                self.metrics
                    .fallbacks_total
                    .with_label_values(&[from_provider, &provider.name, reason])
                    .inc();
            }

            let url = provider.chat_completions_url();
            let mut builder = if let Some(ref rewrite) = provider.model_rewrite {
                let mut payload: Value = serde_json::from_slice(raw_body)
                    .unwrap_or_else(|_| serde_json::to_value(req).unwrap_or(Value::Null));
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("model".to_string(), Value::String(rewrite.clone()));
                }
                self.client.post(&url).json(&payload)
            } else {
                // Zero-copy lossless forwarding preserves exact JSON schemas (tools, etc.)
                self.client
                    .post(&url)
                    .header(reqwest::header::CONTENT_TYPE, "application/json")
                    .body(raw_body.clone())
            };
            if let Some(api_key) = provider.resolved_api_key() {
                builder = builder.bearer_auth(api_key);
            }
            for (k, v) in &provider.extra_headers {
                builder = builder.header(k, v);
            }

            let start = Instant::now();
            let ttft_deadline = start + ttft_timeout;

            let resp = match tokio::time::timeout_at(ttft_deadline, builder.send()).await {
                Ok(Ok(r)) => r,
                Ok(Err(err)) => {
                    let msg = format!("provider '{}' network error: {err}", provider.name);
                    warn!("{msg}");
                    self.record_failure(&provider.name).await;
                    last_error = msg;
                    failed_provider = Some((provider.name.clone(), "network_error"));
                    continue;
                }
                Err(_) => {
                    let msg = format!(
                        "provider '{}' TTFT timeout ({}ms) before response headers",
                        provider.name, self.routing.ttft_timeout_ms
                    );
                    warn!("{msg}");
                    self.record_failure(&provider.name).await;
                    last_error = msg;
                    failed_provider = Some((provider.name.clone(), "ttft_timeout"));
                    continue;
                }
            };

            let status =
                StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);

            if status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
                let reason = if status == StatusCode::TOO_MANY_REQUESTS {
                    "rate_limit_429"
                } else {
                    "server_5xx"
                };
                let body_preview = tokio::time::timeout(Duration::from_millis(500), resp.text())
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .unwrap_or_default();
                let msg = format!(
                    "provider '{}' returned HTTP {}: {}",
                    provider.name,
                    status.as_u16(),
                    body_preview.chars().take(200).collect::<String>()
                );
                warn!("{msg}");
                self.record_failure(&provider.name).await;
                last_error = msg;
                failed_provider = Some((provider.name.clone(), reason));
                continue;
            }

            if !status.is_success() {
                let ttft_ms = start.elapsed().as_millis() as u64;
                let body_bytes = tokio::time::timeout(req_timeout, resp.bytes())
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .unwrap_or_default();
                return Ok(ProviderResponse::UpstreamClientError {
                    provider: provider.clone(),
                    status,
                    body_bytes,
                    ttft_ms,
                    fallback_used,
                    fallback_from: failed_provider.map(|(p, _)| p),
                });
            }

            if is_stream {
                let mut stream: ByteStream = Box::pin(resp.bytes_stream());
                let first_chunk = loop {
                    match tokio::time::timeout_at(ttft_deadline, stream.next()).await {
                        Ok(Some(Ok(chunk))) if !chunk.is_empty() => break Some(chunk),
                        Ok(Some(Ok(_empty))) => continue,
                        Ok(Some(Err(err))) => {
                            let msg = format!(
                                "provider '{}' stream error before first chunk: {err}",
                                provider.name
                            );
                            warn!("{msg}");
                            last_error = msg;
                            failed_provider = Some((provider.name.clone(), "stream_error"));
                            break None;
                        }
                        Ok(None) => {
                            let msg = format!(
                                "provider '{}' closed stream before sending any bytes",
                                provider.name
                            );
                            warn!("{msg}");
                            last_error = msg;
                            failed_provider = Some((provider.name.clone(), "empty_stream"));
                            break None;
                        }
                        Err(_) => {
                            let msg = format!(
                                "provider '{}' TTFT timeout ({}ms) waiting for first stream chunk",
                                provider.name, self.routing.ttft_timeout_ms
                            );
                            warn!("{msg}");
                            last_error = msg;
                            failed_provider = Some((provider.name.clone(), "ttft_timeout"));
                            break None;
                        }
                    }
                };

                let Some(first_chunk) = first_chunk else {
                    self.record_failure(&provider.name).await;
                    continue;
                };

                let ttft_ms = start.elapsed().as_millis() as u64;
                self.record_success(&provider.name).await;
                return Ok(ProviderResponse::Streaming {
                    provider: provider.clone(),
                    first_chunk,
                    rest_stream: stream,
                    ttft_ms,
                    fallback_used,
                    fallback_from: failed_provider.map(|(p, _)| p),
                });
            } else {
                let ttft_ms = start.elapsed().as_millis() as u64;
                let body_bytes = match tokio::time::timeout(req_timeout, resp.bytes()).await {
                    Ok(Ok(bytes)) => bytes,
                    Ok(Err(err)) => {
                        let msg = format!("provider '{}' body read error: {err}", provider.name);
                        warn!("{msg}");
                        self.record_failure(&provider.name).await;
                        last_error = msg;
                        failed_provider = Some((provider.name.clone(), "body_read_error"));
                        continue;
                    }
                    Err(_) => {
                        let msg = format!(
                            "provider '{}' request timeout ({}ms)",
                            provider.name, self.routing.request_timeout_ms
                        );
                        warn!("{msg}");
                        self.record_failure(&provider.name).await;
                        last_error = msg;
                        failed_provider = Some((provider.name.clone(), "request_timeout"));
                        continue;
                    }
                };

                self.record_success(&provider.name).await;
                return Ok(ProviderResponse::NonStreaming {
                    provider: provider.clone(),
                    status,
                    body_bytes,
                    ttft_ms,
                    fallback_used,
                    fallback_from: failed_provider.map(|(p, _)| p),
                });
            }
        }

        Err(RouterError::AllProvidersFailed {
            model: req.model.clone(),
            last_error,
        })
    }
}
