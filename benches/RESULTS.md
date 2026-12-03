# Live Benchmark Results (Groq API A/B Comparison)

Measured end-to-end on **2026-12-03** using [benches/benchmark_live.py](./benchmark_live.py) against the live Groq OpenAI-compatible API (`https://api.groq.com/openai/v1`).

## Test Environment

- **CPU / OS:** 13th Gen Intel Core i7-13620H (16 threads), Ubuntu 26.04.1 LTS
- **Proxy Binary:** `./target/release/llm-guard-proxy` v0.1.0 (`36 MB`, pure `rustls`)
- **Upstream Model:** `openai/gpt-oss-20b` (`$0.17 / 1M` input tokens, `$0.36 / 1M` output tokens)
- **Cache Config:** `embedder = "fastembed"` (`AllMiniLML6V2Q` CPU ONNX), `similarity_threshold = 0.92`, `max_temperature = 0.2`, `cache_tool_calls = false`
- **Workload:** 15 sequential requests (`temperature = 0.1`, `max_tokens = 128`) consisting of **5 unique prompts** + **5 exact repeats** + **5 natural paraphrases**, followed by **2 unrelated prompts** (false-positive check), plus Streaming SSE, Budget Guard, Tool-Calling, and Fallback checks.

---

## 1. Direct Groq vs `llm-guard-proxy` (15-Request A/B)

| Metric | Without Proxy (Direct Groq) | With `llm-guard-proxy` | Measured Delta |
| :--- | ---: | ---: | :--- |
| **Total wall-clock time** | `11,704.05 ms` | `3,142.00 ms` | **3.73x faster (`-73.15%`)** |
| **Min latency** | `392.92 ms` | `0.88 ms` | **446.5x faster** |
| **p50 (median) latency** | `819.67 ms` | `3.98 ms` | **205.95x faster** |
| **Average latency** | `780.18 ms` | `209.39 ms` | **3.73x faster** |
| **p95 latency** | `1,016.43 ms` | `749.57 ms` | **-26.25%** |
| **Upstream API calls** | `15` | `5` | **-66.67%** (10 calls saved) |
| **Billed prompt tokens** | `1,198` | `399` | **-66.69%** |
| **Billed completion tokens** | `1,553` | `511` | **-67.10%** |
| **Total billed tokens** | `2,751` | `910` | **-66.92%** |
| **Total USD cost** | `$0.000763` | `$0.000252` | **-66.96% saved** |

---

## 2. Latency by Cache Outcome (Real ONNX Embeddings)

| Outcome | Count | Min | p50 | Avg | p95 | Max | Upstream Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cold Cache MISS** | 5 | `405.20 ms` | `615.33 ms` | `622.90 ms` | `907.44 ms` | `970.59 ms` | Billed normally |
| **Exact Cache HIT** | 5 | `0.88 ms` | `1.03 ms` | `1.82 ms` | `3.94 ms` | `4.48 ms` | `$0.000000` |
| **Semantic Cache HIT** | 5 | `1.45 ms` | `2.73 ms` | `3.44 ms` | `6.36 ms` | `6.96 ms` | `$0.000000` |

### Semantic Paraphrase Similarity Scores (`AllMiniLML6V2Q`, threshold `>= 0.92`)

| Original Prompt (`MISS`) | Paraphrased Prompt (`HIT`) | Cosine Similarity | Proxy Latency | Client Latency |
| :--- | :--- | ---: | ---: | ---: |
| `"What is the capital of France?"` | `"What is France's capital city?"` | **`0.9354`** | `5.0 ms` | `6.96 ms` |
| `"Explain Rust ownership in one sentence."` | `"Explain ownership in Rust in one sentence."` | **`0.9662`** | `1.0 ms` | `2.07 ms` |
| `"Why does SQLite WAL mode improve concurrency?"` | `"Why does WAL mode in SQLite improve concurrency?"` | **`0.9860`** | `1.0 ms` | `2.73 ms` |
| `"What is the HTTP status code for Too Many Requests?"` | `"Which HTTP status code means Too Many Requests?"` | **`0.9700`** | `1.0 ms` | `1.45 ms` |
| `"What does TTFT stand for in LLM serving?"` | `"In LLM serving, what does TTFT stand for?"` | **`0.9800`** | `3.0 ms` | `3.98 ms` |

- **False-Positive Check (`0 / 2`):** `"List three prime numbers greater than 10."` (`MISS`, `485.67 ms`) and `"What planet is known as the Red Planet?"` (`MISS`, `209.83 ms`) both bypassed semantic hits cleanly.

---

## 3. Streaming, Budget Guard, Tool-Calling & Fallback Checks

| Feature Scenario | Measured Result |
| :--- | :--- |
| **Streaming SSE Tee (`stream: true`)** | Cold MISS: `200 OK`, `X-Guard-TTFT-Ms: 132`, total `512.53 ms`, `[DONE]` received. Identical replay: `200 OK`, `X-Guard-Cache: HIT` (`exact`), total **`0.57 ms`** (**899x faster**), `[DONE]` received. |
| **Budget Guard (`daily_limit_usd = $0.000001`)** | Call 1: `200 OK` (`$0.000036`, `459.80 ms`). Call 2: blocked pre-upstream with **`HTTP 429`** (`budget_exceeded`) in **`0.85 ms`** (`llm_guard_budget_rejections_total = 1`). |
| **Tool-Calling Safety (`tools: [get_weather]`)** | Both identical calls returned `200 OK` (`finish_reason = "tool_calls"` on Call 1) with `X-Guard-Cache: BYPASS` and `X-Guard-Cache-Bypass-Reason: tool_calls` (`llm_guard_cache_bypasses_total{reason="tool_calls"} = 2`). |
| **Dead Primary -> Groq Fallback & Circuit Breaker** | `dead-primary` (`127.0.0.1:19999`) failed over automatically to `groq-fallback` on Call 1 (`200 OK`, `X-Guard-Fallback: true`, `467.87 ms`) and Call 2 (`200 OK`, `X-Guard-Fallback: true`, `595.90 ms`), opening `dead-primary`'s circuit breaker (`"circuit_state": "open"` in `/health`). Call 3 skipped `dead-primary` immediately (`128.21 ms` total; hit Groq's 30 RPM free-tier limit after the preceding burst). |

---

## Reproduce Locally

```bash
cargo build --release
GROQ_API_KEY="gsk_..." python3 benches/benchmark_live.py
```

*(Override `UPSTREAM_BASE_URL`, `BENCH_MODEL`, `INPUT_COST_PER_1M`, `OUTPUT_COST_PER_1M`, or `PRE_PROXY_COOLDOWN_S` via environment variables to benchmark any OpenAI-compatible provider.)*
