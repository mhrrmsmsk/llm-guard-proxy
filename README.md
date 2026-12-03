# llm-guard-proxy

[![CI](https://github.com/mhrrmsmsk/llm-guard-proxy/actions/workflows/ci.yml/badge.svg)](https://github.com/mhrrmsmsk/llm-guard-proxy/actions/workflows/ci.yml)
[![Release](https://github.com/mhrrmsmsk/llm-guard-proxy/actions/workflows/release.yml/badge.svg)](https://github.com/mhrrmsmsk/llm-guard-proxy/actions/workflows/release.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)
[![Docker](https://img.shields.io/badge/docker-distroless%20nonroot-2496ED.svg)](./Dockerfile)

**A single-binary, zero-external-database OpenAI-compatible AI gateway written in Rust (`axum` + `tokio`).**

`llm-guard-proxy` sits between your applications and your LLM providers (local vLLM/Ollama, OpenAI, Groq, OpenRouter, DeepSeek, etc.) to eliminate duplicate prompt spend, prevent runaway API bills, and survive provider rate-limits or slow first-token latencies — with **no Redis, no Postgres, and no heavy Python runtime**.

---

## Why `llm-guard-proxy`?

| Capability | How `llm-guard-proxy` Solves It |
| :--- | :--- |
| **Zero External DB** | Embedded SQLite (`rusqlite` bundled, WAL mode) + in-memory scoped vector index |
| **Local Semantic Cache** | CPU ONNX embeddings (`fastembed` `AllMiniLML6V2Q`, pure `rustls`) + 8-lane SIMD-friendly cosine scan |
| **Exact Cache** | SHA-256 over model, system prompt, messages, and sampling params — `<1 ms` hit latency |
| **Per-Key USD Budget Guard** | Enforces daily/monthly USD caps per `X-Guard-Project`, `X-API-Key`, or `Bearer` token before upstream calls |
| **TTFT + Circuit Breaker** | Priority routing with automatic failover on `429`, `5xx`, network error, or TTFT timeout |
| **Zero-Delay Streaming Tee** | Forwards `stream: true` SSE chunks immediately while buffering in background to populate cache & ledger |
| **Tool-Calling Safe** | Automatically bypasses cache (`cache_tool_calls = false`) & forwards raw JSON losslessly for `tools` / `tool_calls` |
| **Distroless Ready** | Pure `rustls` binary (no `libssl`/`libcrypto` runtime deps) packaged on `gcr.io/distroless/cc-debian12:nonroot` |

---

## Architecture & Request Lifecycle

Every `POST /v1/chat/completions` request flows through a 6-stage pipeline:

```mermaid
flowchart LR
    Client["App / SDK / Agent"] --> B["1. Budget Guard\n(429 if limit reached)"]
    B --> E{"2. Exact Cache\n(SHA-256)"}
    E -->|HIT| R1["Return <1ms ($0)"]
    E -->|MISS| S{"3. Semantic Cache\n(ONNX + Cosine >= 0.92)"}
    S -->|HIT| R1
    S -->|MISS / BYPASS| P["4. Priority Router\n+ Circuit Breaker\n(TTFT Timeout / 429 / 5xx)"]
    P --> U1["Primary (e.g. local vLLM/Ollama)"]
    P -->|Fallback| U2["Secondary (e.g. OpenAI Cloud)"]
    U1 --> T["5. SSE Streaming Tee\n(Zero-delay passthrough)"]
    U2 --> T
    T --> Client
    T -.->|Async on completion| L["6. SQLite Cost Ledger\n+ Cache Index\n+ Prometheus /metrics"]
```

---

## 30-Second Quickstart

### Option 1: Install via Cargo

```bash
cargo install llm-guard-proxy
```

### Option 2: Build from Source

```bash
git clone https://github.com/mhrrmsmsk/llm-guard-proxy.git
cd llm-guard-proxy
cargo build --release
./target/release/llm-guard-proxy --help
```

### Option 3: Run with Distroless Docker

```bash
docker build -t llm-guard-proxy .
docker run --rm -p 8080:8080 \
  -e OPENAI_API_KEY="sk-..." \
  -v $(pwd)/guard.toml:/etc/llm-guard-proxy/guard.toml:ro \
  -v guard-data:/data \
  llm-guard-proxy
```

### Initialize, Validate & Start

```bash
# 1. Generate starter guard.toml
llm-guard-proxy init --output guard.toml

# 2. Validate config without starting server
llm-guard-proxy --config guard.toml --validate

# 3. Export provider keys and start gateway
export OPENAI_API_KEY="sk-..."
llm-guard-proxy --config guard.toml
```

> **Note:** When `embedder = "fastembed"` (the default), the quantized `AllMiniLML6V2Q` ONNX model is downloaded once on first startup into `cache_dir` (`./.fastembed_cache`). Use `embedder = "hash"` for zero-download lexical vectors, or `embedder = "disabled"` for exact-cache-only mode.

---

## Drop-In Integration Recipes

No SDK migration required — just point your OpenAI-compatible client's `base_url` to `http://127.0.0.1:8080/v1`.

### 1. Environment Variables (Zero Code Changes)

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="team-alpha"   # Mapped to [budget.keys."team-alpha"]
```

### 2. Python (`openai` SDK)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="team-alpha",
    default_headers={"X-Guard-Project": "team-alpha"},
)

# Non-streaming (eligible for exact + semantic cache at temperature <= 0.2)
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    temperature=0.1,
    messages=[{"role": "user", "content": "Explain Rust ownership in one sentence."}],
)
print(resp.choices[0].message.content)

# Streaming (SSE chunks stream immediately; response is cached in background on [DONE])
stream = client.chat.completions.create(
    model="gpt-4o-mini",
    temperature=0.1,
    stream=True,
    messages=[{"role": "user", "content": "Give me 3 tips for SQLite WAL mode."}],
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### 3. LangChain (`langchain-openai`)

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4o-mini",
    base_url="http://127.0.0.1:8080/v1",
    api_key="team-alpha",
    temperature=0.1,
    max_retries=0,       # Let llm-guard-proxy handle retries & fallback cleanly
    stream_usage=True,   # Emit final usage block in SSE streams for exact ledger accounting
)
```

### 4. TypeScript / Node.js (`openai` SDK)

```ts
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:8080/v1",
  apiKey: "team-alpha",
  defaultHeaders: { "X-Guard-Project": "team-alpha" },
});

const completion = await client.chat.completions.create({
  model: "gpt-4o-mini",
  temperature: 0.1,
  messages: [{ role: "user", content: "What is the capital of France?" }],
});
console.log(completion.choices[0].message.content);
```

### 5. `curl` (Testing Cache Hits & Bypass)

```bash
# First call -> X-Guard-Cache: MISS
curl -i http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Guard-Project: team-alpha" \
  -d '{
    "model": "gpt-4o-mini",
    "temperature": 0.1,
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'

# Paraphrased call at low temperature -> X-Guard-Cache: HIT (semantic)
curl -i http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Guard-Project: team-alpha" \
  -d '{
    "model": "gpt-4o-mini",
    "temperature": 0.1,
    "messages": [{"role": "user", "content": "What is the capital of France?!"}]
  }'

# Force bypass cache for a single call -> X-Guard-Cache: BYPASS
curl -i http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Guard-Cache-Control: no-cache" \
  -d '{
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
```

### 6. Docker Compose (Sidecar / Shared Gateway)

```yaml
services:
  llm-guard:
    build: .
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    volumes:
      - ./guard.toml:/etc/llm-guard-proxy/guard.toml:ro
      - guard-data:/data
    ports:
      - "8080:8080"

  backend:
    image: your-app:latest
    environment:
      - OPENAI_BASE_URL=http://llm-guard:8080/v1
    depends_on:
      - llm-guard

volumes:
  guard-data:
```

### 7. Kubernetes Deployment Snippet

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-guard-proxy
spec:
  replicas: 1
  selector:
    matchLabels:
      app: llm-guard-proxy
  template:
    metadata:
      labels:
        app: llm-guard-proxy
      annotations:
        prometheus.io/scrape: "true"
        prometheus.io/port: "8080"
        prometheus.io/path: "/metrics"
    spec:
      containers:
        - name: llm-guard-proxy
          image: ghcr.io/mhrrmsmsk/llm-guard-proxy:latest
          ports:
            - containerPort: 8080
          env:
            - name: OPENAI_API_KEY
              valueFrom:
                secretKeyRef:
                  name: llm-secrets
                  key: openai-api-key
          livenessProbe:
            httpGet:
              path: /health
              port: 8080
          readinessProbe:
            httpGet:
              path: /health
              port: 8080
          volumeMounts:
            - name: config
              mountPath: /etc/llm-guard-proxy/guard.toml
              subPath: guard.toml
              readOnly: true
            - name: data
              mountPath: /data
      volumes:
        - name: config
          configMap:
            name: llm-guard-config
        - name: data
          persistentVolumeClaim:
            claimName: llm-guard-pvc
```

---

## Tool-Calling Safety & Caching Rules

Agentic workflows frequently rely on `tools`, `functions`, `tool_choice`, and streamed `delta.tool_calls`. Caching stale tool invocations or mutating complex JSON schemas can break agents. `llm-guard-proxy` prevents this by default:

1. **`cache_tool_calls = false` (default):** Requests declaring `tools`, `functions`, active `tool_choice`, or `tool` / `function` role history automatically skip both cache lookup and cache storage (`X-Guard-Cache: BYPASS`, `X-Guard-Cache-Bypass-Reason: tool_calls`).
2. **Response Defense-in-Depth:** Even if a request didn't declare `tools`, any non-streaming or streamed response emitting `tool_calls` or `function_call` is never written to the cache.
3. **Zero-Copy Lossless Forwarding:** When `model_rewrite` is unset, the proxy forwards the raw request `Bytes` verbatim to upstream without JSON re-serialization, preserving arbitrary provider extensions and nested tool schemas.
4. **Accurate Token Accounting:** If an upstream omits `usage` on a streamed tool-call response, `tiktoken-rs` counts both `delta.content` and streamed function names/arguments.

---

## Configuration (`guard.toml`)

See [guard.example.toml](./guard.example.toml) for a complete, ready-to-run configuration:

```toml
[server]
host = "127.0.0.1"
port = 8080
storage_path = "./guard.db"

[cache]
enabled = true
exact_enabled = true
semantic_enabled = true
cache_tool_calls = false
similarity_threshold = 0.92
max_temperature = 0.2
cache_when_temperature_omitted = true
ttl_seconds = 3600
max_entries = 50000
embedder = "fastembed"          # "fastembed" | "hash" | "disabled"
cache_dir = "./.fastembed_cache"

[budget]
enabled = true
default_daily_limit_usd = 10.0
default_monthly_limit_usd = 100.0

[budget.keys."team-alpha"]
daily_limit_usd = 25.0
monthly_limit_usd = 300.0

[routing]
ttft_timeout_ms = 3000
request_timeout_ms = 60000
circuit_breaker_failure_threshold = 3
circuit_breaker_cooldown_seconds = 30

[[providers]]
name = "local-vllm"
base_url = "http://127.0.0.1:8000/v1"
priority = 1
models = ["*"]
input_cost_per_1m_usd = 0.0
output_cost_per_1m_usd = 0.0

[[providers]]
name = "openai-fallback"
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"
priority = 2
models = ["*"]
model_rewrite = "gpt-4o-mini"

[pricing."gpt-4o-mini"]
input_per_1m_usd = 0.15
output_per_1m_usd = 0.60
```

**Tenant Identity Precedence (for Budgets):**
1. `X-Guard-Project` header
2. `X-API-Key` header (matched against `[budget.keys]`, or hashed if unconfigured)
3. `Authorization: Bearer <token>` (matched against `[budget.keys]`, or hashed if unconfigured so raw secrets are never stored in SQLite)
4. `"default"`

---

## Response Headers

Every `/v1/chat/completions` response includes diagnostic headers:

| Header | Values / Format | Description |
| :--- | :--- | :--- |
| `X-Guard-Cache` | `HIT` \| `MISS` \| `BYPASS` | Cache decision for this request |
| `X-Guard-Cache-Type` | `exact` \| `semantic` | Present on cache hits |
| `X-Guard-Cache-Similarity` | `0.9512` | Cosine similarity score on semantic hits |
| `X-Guard-Cache-Bypass-Reason` | `no_cache` \| `tool_calls` \| `multi_choice` | Present when cache is bypassed |
| `X-Guard-Provider` | `<provider_name>` \| `cache` | Serving upstream provider or `cache` |
| `X-Guard-Cost-USD` | `0.000000` | Exact USD cost (`X-Guard-Est-Input-Cost-USD` on streams) |
| `X-Guard-Budget-Remaining-Daily-USD` | `9.998500` | Remaining daily budget for the tenant (when budget enabled) |
| `X-Guard-Latency-Ms` | `1` | Total proxy latency in milliseconds |
| `X-Guard-TTFT-Ms` | `142` | Upstream time-to-first-token/byte in milliseconds |
| `X-Guard-Fallback` | `true` | Present when failover to a backup provider occurred |

---

## Observability & Benchmarking

### Endpoints

- `GET /health` — Service status, version, embedder mode, active cache count, and per-provider circuit breaker state (`closed`, `open`, `half_open`).
- `GET /stats` (alias `GET /v1/guard/stats`) — JSON summary of total requests, exact/semantic hits, fallback count, token totals, and daily/monthly/total USD spend.
- `GET /metrics` — Prometheus exposition format:
  - `llm_guard_requests_total{status,cache,provider,model}`
  - `llm_guard_cache_hits_total{cache_type}`
  - `llm_guard_cache_misses_total`
  - `llm_guard_cache_bypasses_total{reason}`
  - `llm_guard_fallbacks_total{from_provider,to_provider,reason}`
  - `llm_guard_budget_rejections_total{tenant,window}`
  - `llm_guard_cost_usd_total{tenant,provider,model}`
  - `llm_guard_tokens_total{direction,provider,model}`
  - `llm_guard_request_duration_seconds{cache,provider}`
  - `llm_guard_ttft_seconds{provider}`
  - `llm_guard_cache_entries`
  - `llm_guard_circuit_breaker_open{provider}`
- `GET /v1/models` — OpenAI-compatible list of configured models.

### Load Testing & Live Benchmark Results

Measured end-to-end against live Groq (`openai/gpt-oss-20b`, 15-request workload: 5 unique + 5 exact repeats + 5 paraphrases) using `fastembed` (`AllMiniLML6V2Q` CPU ONNX, `similarity_threshold = 0.92`):

| Metric | Direct Groq (No Proxy) | With `llm-guard-proxy` | Delta |
| :--- | ---: | ---: | :--- |
| **p50 Latency** | `819.67 ms` | `3.98 ms` | **205.95x faster** |
| **Average Latency** | `780.18 ms` | `209.39 ms` | **3.73x faster** |
| **Total Time (15 reqs)** | `11,704.05 ms` | `3,142.00 ms` | **-73.15%** |
| **Upstream Calls** | `15` | `5` | **-66.67%** |
| **Total Tokens / Cost** | `2,751` (`$0.000763`) | `910` (`$0.000252`) | **-66.96% saved** |
| **Cache Accuracy** | — | Exact `5/5`, Semantic `5/5` (`0.935–0.986`), False Positives `0/2` | — |

See full measurements (including Streaming SSE replay at `0.57 ms`, `429 budget_exceeded` in `0.85 ms`, Tool-Calling `BYPASS`, and Circuit Breaker failover) in [benches/RESULTS.md](./benches/RESULTS.md).

Run the live A/B benchmark or the `k6` concurrency test yourself:

```bash
# Live OpenAI-compatible A/B benchmark (Python stdlib only)
GROQ_API_KEY="gsk_..." python3 benches/benchmark_live.py

# k6 concurrent cache OFF vs cache ON benchmark
k6 run benches/load_test.js
```

---

## Project Structure

```text
llm-guard-proxy/
├── src/
│   ├── main.rs               # CLI arguments & Axum server startup + TTL cleaner
│   ├── lib.rs                # Public library exports
│   ├── config.rs             # guard.toml parsing & strict validation
│   ├── proxy/
│   │   ├── mod.rs            # OpenAI schemas, tool detection & cache key canonicalization
│   │   ├── handler.rs        # /v1/chat/completions, /v1/models & /health endpoints
│   │   ├── router.rs         # Priority routing, TTFT timeout & Circuit Breaker
│   │   └── stream.rs         # SSE Streaming Tee (client passthrough + background cache)
│   ├── cache/
│   │   ├── mod.rs            # CacheManager (Exact + Semantic + async SQLite persistence)
│   │   ├── embedder.rs       # fastembed ONNX wrapper, HashEmbedder & 8-lane cosine
│   │   └── vector_index.rs   # Scoped in-memory VectorIndex + background TTL cleaner
│   ├── budget/
│   │   ├── mod.rs            # Shared WAL-mode SQLite Database handle
│   │   ├── tracker.rs        # Cost ledger & daily/monthly USD budget guard
│   │   └── pricing.rs        # tiktoken-rs counter & per-model USD pricing engine
│   └── metrics.rs            # /metrics (Prometheus) & /stats (JSON)
├── benches/
│   ├── benchmark_live.py     # Live OpenAI-compatible A/B benchmark (stdlib only)
│   ├── load_test.js          # k6 load benchmark (cache OFF vs cache ON)
│   └── RESULTS.md            # Measured Groq A/B benchmark results
├── tests/
│   └── integration_tests.rs  # End-to-end tests with mock upstreams
├── .github/workflows/
│   ├── ci.yml                # Format, Clippy, Test & feature-gated checks
│   └── release.yml           # Cross-platform binary builds (Linux/macOS/Windows)
├── Dockerfile                # Multi-stage distroless non-root runtime image
├── guard.example.toml        # Starter configuration template
├── CHANGELOG.md
├── CONTRIBUTING.md
└── LICENSE
```

---

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](./CONTRIBUTING.md) before opening a pull request.

## License

Licensed under the [Apache License, Version 2.0](./LICENSE).
