# Changelog

All notable changes to `llm-guard-proxy` are documented in this file.

## [0.1.0] - 2026-12-03

### Added
- Single-binary OpenAI-compatible AI gateway built with `axum`, `tokio`, `reqwest` (`rustls`), and `rusqlite` (`bundled`, WAL mode).
- Exact SHA-256 cache and local CPU ONNX semantic cache (`fastembed` `AllMiniLML6V2Q`) with scoped in-memory cosine index, 8-lane unrolled dot product, and background TTL cleaner.
- `HashEmbedder` (`embedder = "hash"`) and `--no-default-features` build option for zero-download environments.
- Per-tenant daily/monthly USD budget guard (`X-Guard-Project`, `X-API-Key`, `Authorization: Bearer`) backed by SQLite `cost_ledger` and `tiktoken-rs` token/cost estimation.
- Priority provider routing with TTFT timeout failover (`429`, `5xx`, network error, timeout) and `Closed`/`Open`/`HalfOpen` circuit breaker.
- Zero-delay SSE streaming tee (`stream: true`) with background response reconstruction and chunk idle timeout.
- Tool-calling safety (`cache_tool_calls = false` default, `X-Guard-Cache: BYPASS`, zero-copy lossless raw `Bytes` upstream forwarding).
- Prometheus `/metrics`, `/stats` (`/v1/guard/stats`), `/health`, `/v1/models`, `k6` benchmark (`benches/load_test.js`), distroless `Dockerfile`, and GitHub Actions CI & multi-platform release workflows.
