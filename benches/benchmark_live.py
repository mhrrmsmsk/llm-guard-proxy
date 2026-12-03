#!/usr/bin/env python3
"""
Reproducible live A/B benchmark for llm-guard-proxy (direct upstream vs proxy).

Usage:
    GROQ_API_KEY="gsk_..." python3 benches/benchmark_live.py

Optional environment variables:
    UPSTREAM_BASE_URL  (default: https://api.groq.com/openai/v1)
    BENCH_MODEL        (default: openai/gpt-oss-20b)
    PROXY_BIN          (default: ./target/release/llm-guard-proxy)
    INPUT_COST_PER_1M  (default: 0.17)
    OUTPUT_COST_PER_1M (default: 0.36)
    PRE_PROXY_COOLDOWN_S (default: 25 - avoids 30 RPM free-tier limit between phases)
    OUTPUT_JSON        (optional path to write raw JSON results)
"""

import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_PROMPTS = [
    ("U1", "What is the capital of France?"),
    ("U2", "Explain Rust ownership in one sentence."),
    ("U3", "Why does SQLite WAL mode improve concurrency?"),
    ("U4", "What is the HTTP status code for Too Many Requests?"),
    ("U5", "What does TTFT stand for in LLM serving?"),
]

PARAPHRASE_PROMPTS = [
    ("P1", "What is France's capital city?"),
    ("P2", "Explain ownership in Rust in one sentence."),
    ("P3", "Why does WAL mode in SQLite improve concurrency?"),
    ("P4", "Which HTTP status code means Too Many Requests?"),
    ("P5", "In LLM serving, what does TTFT stand for?"),
]

UNRELATED_PROMPTS = [
    ("N1", "List three prime numbers greater than 10."),
    ("N2", "What planet is known as the Red Planet?"),
]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def summarize_latencies(values_ms: list[float]) -> dict:
    return {
        "count": len(values_ms),
        "min_ms": round(min(values_ms), 2) if values_ms else 0.0,
        "p50_ms": round(statistics.median(values_ms), 2) if values_ms else 0.0,
        "avg_ms": round(statistics.mean(values_ms), 2) if values_ms else 0.0,
        "p95_ms": round(percentile(values_ms, 95), 2) if values_ms else 0.0,
        "max_ms": round(max(values_ms), 2) if values_ms else 0.0,
    }


def http_json(
    url: str,
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 45.0,
) -> tuple[int, dict[str, str], dict | str, float]:
    req_headers = {"User-Agent": "llm-guard-proxy-bench/0.1"}
    if headers:
        req_headers.update(headers)
    data = None
    method = "GET"
    if payload is not None:
        method = "POST"
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                body = raw
            return resp.status, resp_headers, body, elapsed_ms
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        resp_headers = {k.lower(): v for k, v in err.headers.items()}
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = raw
        return err.code, resp_headers, body, elapsed_ms


def http_sse(
    url: str,
    payload: dict,
    headers: dict[str, str] | None = None,
    timeout: float = 45.0,
) -> tuple[int, dict[str, str], str, float]:
    req_headers = {
        "Content-Type": "application/json",
        "User-Agent": "llm-guard-proxy-bench/0.1",
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=req_headers, method="POST"
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, resp_headers, raw, elapsed_ms


def wait_for_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 60.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Proxy exited early with code {proc.returncode}")
        try:
            status, _, body, _ = http_json(f"{base_url}/health", timeout=2.0)
            if status == 200 and isinstance(body, dict) and body.get("status") == "ok":
                return body
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"Proxy at {base_url} did not become healthy within {timeout_s}s")


def calc_cost_usd(
    prompt_tokens: int, completion_tokens: int, in_rate: float, out_rate: float
) -> float:
    return (prompt_tokens / 1_000_000.0) * in_rate + (
        completion_tokens / 1_000_000.0
    ) * out_rate


def build_workload() -> list[tuple[str, str, str]]:
    items: list[tuple[str, str, str]] = []
    for tag, prompt in BASE_PROMPTS:
        items.append((tag, "unique", prompt))
    for i, (_, prompt) in enumerate(BASE_PROMPTS, start=1):
        items.append((f"E{i}", "exact_repeat", prompt))
    for tag, prompt in PARAPHRASE_PROMPTS:
        items.append((tag, "paraphrase", prompt))
    return items


def run_direct_ab(
    upstream_base: str,
    api_key: str,
    model: str,
    in_rate: float,
    out_rate: float,
    workload: list[tuple[str, str, str]],
) -> dict:
    url = f"{upstream_base.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}

    rows = []
    t_start = time.perf_counter()
    for tag, kind, prompt in workload:
        payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 128,
            "messages": [{"role": "user", "content": prompt}],
        }
        for attempt in range(3):
            status, _, body, elapsed_ms = http_json(url, payload, headers)
            if status == 429 and attempt < 2:
                time.sleep(2.0)
                continue
            break
        if status != 200 or not isinstance(body, dict):
            raise RuntimeError(f"Direct upstream failed ({tag}): HTTP {status} {body}")
        usage = body.get("usage") or {}
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        cost = calc_cost_usd(pt, ct, in_rate, out_rate)
        rows.append(
            {
                "tag": tag,
                "kind": kind,
                "prompt": prompt,
                "status": status,
                "latency_ms": round(elapsed_ms, 2),
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "cost_usd": cost,
            }
        )
    total_wall_ms = (time.perf_counter() - t_start) * 1000.0
    latencies = [r["latency_ms"] for r in rows]
    total_pt = sum(r["prompt_tokens"] for r in rows)
    total_ct = sum(r["completion_tokens"] for r in rows)
    total_cost = sum(r["cost_usd"] for r in rows)
    return {
        "total_wall_ms": round(total_wall_ms, 2),
        "upstream_calls": len(rows),
        "prompt_tokens": total_pt,
        "completion_tokens": total_ct,
        "total_tokens": total_pt + total_ct,
        "total_cost_usd": round(total_cost, 8),
        "latency": summarize_latencies(latencies),
        "requests": rows,
    }


def run_proxy_ab(
    proxy_base: str,
    model: str,
    in_rate: float,
    out_rate: float,
    workload: list[tuple[str, str, str]],
) -> dict:
    url = f"{proxy_base}/v1/chat/completions"
    headers = {"X-Guard-Project": "bench-main"}

    rows = []
    t_start = time.perf_counter()
    for tag, kind, prompt in workload:
        payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 128,
            "messages": [{"role": "user", "content": prompt}],
        }
        status, resp_h, body, elapsed_ms = http_json(url, payload, headers)
        if status != 200 or not isinstance(body, dict):
            raise RuntimeError(f"Proxy request failed ({tag}): HTTP {status} {body}")
        cache_status = resp_h.get("x-guard-cache", "UNKNOWN")
        cache_type = resp_h.get("x-guard-cache-type")
        sim = resp_h.get("x-guard-cache-similarity")
        proxy_latency = float(resp_h.get("x-guard-latency-ms", "0"))
        cost_usd = float(resp_h.get("x-guard-cost-usd", "0"))
        provider = resp_h.get("x-guard-provider", "")
        usage = body.get("usage") or {}
        pt = int(usage.get("prompt_tokens", 0)) if cache_status == "MISS" else 0
        ct = int(usage.get("completion_tokens", 0)) if cache_status == "MISS" else 0

        rows.append(
            {
                "tag": tag,
                "kind": kind,
                "prompt": prompt,
                "status": status,
                "cache": cache_status,
                "cache_type": cache_type,
                "similarity": float(sim) if sim is not None else None,
                "provider": provider,
                "proxy_latency_ms": proxy_latency,
                "client_latency_ms": round(elapsed_ms, 2),
                "billed_prompt_tokens": pt,
                "billed_completion_tokens": ct,
                "cost_usd": cost_usd,
            }
        )
    total_wall_ms = (time.perf_counter() - t_start) * 1000.0

    # Unrelated prompts must NOT trigger false-positive semantic hits
    false_positive_checks = []
    for tag, prompt in UNRELATED_PROMPTS:
        payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": prompt}],
        }
        status, resp_h, _, elapsed_ms = http_json(url, payload, headers)
        false_positive_checks.append(
            {
                "tag": tag,
                "prompt": prompt,
                "status": status,
                "cache": resp_h.get("x-guard-cache"),
                "client_latency_ms": round(elapsed_ms, 2),
            }
        )

    latencies = [r["client_latency_ms"] for r in rows]
    exact_lats = [r["client_latency_ms"] for r in rows if r["cache_type"] == "exact"]
    sem_lats = [r["client_latency_ms"] for r in rows if r["cache_type"] == "semantic"]
    miss_lats = [r["client_latency_ms"] for r in rows if r["cache"] == "MISS"]
    upstream_calls = sum(1 for r in rows if r["cache"] == "MISS")
    billed_pt = sum(r["billed_prompt_tokens"] for r in rows)
    billed_ct = sum(r["billed_completion_tokens"] for r in rows)
    total_cost = sum(r["cost_usd"] for r in rows)
    if total_cost == 0.0 and (billed_pt + billed_ct) > 0:
        total_cost = calc_cost_usd(billed_pt, billed_ct, in_rate, out_rate)

    return {
        "total_wall_ms": round(total_wall_ms, 2),
        "upstream_calls": upstream_calls,
        "exact_hits": len(exact_lats),
        "semantic_hits": len(sem_lats),
        "misses": len(miss_lats),
        "billed_prompt_tokens": billed_pt,
        "billed_completion_tokens": billed_ct,
        "billed_total_tokens": billed_pt + billed_ct,
        "total_cost_usd": round(total_cost, 8),
        "latency": summarize_latencies(latencies),
        "latency_by_outcome": {
            "miss": summarize_latencies(miss_lats),
            "exact_hit": summarize_latencies(exact_lats),
            "semantic_hit": summarize_latencies(sem_lats),
        },
        "false_positive_checks": false_positive_checks,
        "requests": rows,
    }


def main() -> int:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        print("ERROR: GROQ_API_KEY environment variable is required.", file=sys.stderr)
        return 1

    upstream_base = os.environ.get("UPSTREAM_BASE_URL", "https://api.groq.com/openai/v1")
    model = os.environ.get("BENCH_MODEL", "openai/gpt-oss-20b")
    proxy_bin = os.environ.get("PROXY_BIN", "./target/release/llm-guard-proxy")
    in_rate = float(os.environ.get("INPUT_COST_PER_1M", "0.17"))
    out_rate = float(os.environ.get("OUTPUT_COST_PER_1M", "0.36"))
    cooldown_s = float(os.environ.get("PRE_PROXY_COOLDOWN_S", "25"))
    output_json = os.environ.get("OUTPUT_JSON")

    if not Path(proxy_bin).exists():
        print(f"ERROR: Proxy binary not found at {proxy_bin}. Run cargo build --release first.", file=sys.stderr)
        return 1

    workload = build_workload()
    print(f"[1/6] Running Direct Upstream A/B baseline ({model}, {len(workload)} requests)...")
    direct_res = run_direct_ab(upstream_base, api_key, model, in_rate, out_rate, workload)
    if cooldown_s > 0:
        print(f"      Waiting {cooldown_s:.0f}s for upstream RPM window reset before proxy phase...")
        time.sleep(cooldown_s)

    with tempfile.TemporaryDirectory(prefix="llm_guard_bench_") as tmpdir:
        tmp = Path(tmpdir)
        db_main = tmp / "guard_main.db"
        cfg_main = tmp / "guard_main.toml"
        fastembed_cache = Path("./.fastembed_cache")
        fastembed_cache.mkdir(parents=True, exist_ok=True)

        cfg_main.write_text(
            f"""[server]
host = "127.0.0.1"
port = 18080
storage_path = "{db_main}"

[cache]
enabled = true
exact_enabled = true
semantic_enabled = true
cache_tool_calls = false
similarity_threshold = 0.92
max_temperature = 0.2
cache_when_temperature_omitted = true
ttl_seconds = 3600
max_entries = 10000
embedder = "fastembed"
cache_dir = "{fastembed_cache.resolve()}"

[budget]
enabled = true
default_daily_limit_usd = 5.0
default_monthly_limit_usd = 50.0

[budget.keys."bench-capped"]
daily_limit_usd = 0.000001
monthly_limit_usd = 1.0

[routing]
ttft_timeout_ms = 5000
request_timeout_ms = 30000
circuit_breaker_failure_threshold = 2
circuit_breaker_cooldown_seconds = 30

[[providers]]
name = "groq-live"
base_url = "{upstream_base}"
api_key_env = "GROQ_API_KEY"
priority = 1
models = ["*"]
input_cost_per_1m_usd = {in_rate}
output_cost_per_1m_usd = {out_rate}
""",
            encoding="utf-8",
        )

        proc_env = os.environ.copy()
        proc_env["RUST_LOG"] = "warn"
        main_log = open(tmp / "main_proxy.log", "w", encoding="utf-8")
        proc_main = subprocess.Popen(
            [proxy_bin, "--config", str(cfg_main)],
            env=proc_env,
            stdout=main_log,
            stderr=subprocess.STDOUT,
        )

        try:
            proxy_base = "http://127.0.0.1:18080"
            health = wait_for_health(proxy_base, proc_main, timeout_s=90.0)
            print(f"[2/6] Proxy healthy (embedder={health.get('embedder')}). Running Proxy A/B ({len(workload)} requests)...")
            proxy_res = run_proxy_ab(proxy_base, model, in_rate, out_rate, workload)

            # Scenario 3: Streaming SSE Tee
            print("[3/6] Testing Streaming SSE Tee (cold MISS -> cached SSE HIT)...")
            stream_payload = {
                "model": model,
                "stream": True,
                "temperature": 0.1,
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "Give 2 short benefits of Rust."}],
            }
            s1, h1, sse1, t_s1 = http_sse(
                f"{proxy_base}/v1/chat/completions",
                stream_payload,
                {"X-Guard-Project": "bench-stream"},
            )
            time.sleep(0.25)
            s2, h2, sse2, t_s2 = http_sse(
                f"{proxy_base}/v1/chat/completions",
                stream_payload,
                {"X-Guard-Project": "bench-stream"},
            )
            streaming_res = {
                "cold_status": s1,
                "cold_cache": h1.get("x-guard-cache"),
                "cold_ttft_ms": int(h1.get("x-guard-ttft-ms", "0")),
                "cold_total_ms": round(t_s1, 2),
                "cold_has_done": "[DONE]" in sse1,
                "cached_status": s2,
                "cached_cache": h2.get("x-guard-cache"),
                "cached_cache_type": h2.get("x-guard-cache-type"),
                "cached_total_ms": round(t_s2, 2),
                "cached_has_done": "[DONE]" in sse2,
            }

            # Scenario 5: Budget Guard Cutoff
            print("[4/6] Testing Budget Guard cutoff (429 budget_exceeded)...")
            b1_s, b1_h, _, b1_ms = http_json(
                f"{proxy_base}/v1/chat/completions",
                {
                    "model": model,
                    "temperature": 0.1,
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "Say hello in one word."}],
                },
                {"X-Guard-Project": "bench-capped"},
            )
            b2_s, _, b2_body, b2_ms = http_json(
                f"{proxy_base}/v1/chat/completions",
                {
                    "model": model,
                    "temperature": 0.1,
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "Second call over budget."}],
                },
                {"X-Guard-Project": "bench-capped"},
            )
            budget_res = {
                "first_status": b1_s,
                "first_cost_usd": b1_h.get("x-guard-cost-usd"),
                "first_latency_ms": round(b1_ms, 2),
                "second_status": b2_s,
                "second_error_code": (
                    b2_body.get("error", {}).get("code") if isinstance(b2_body, dict) else None
                ),
                "second_latency_ms": round(b2_ms, 2),
            }

            # Scenario 6: Tool-Calling Safety
            print("[5/6] Testing Tool-Calling safety (cache BYPASS)...")
            tool_payload = {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 128,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather for a city",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        },
                    }
                ],
                "messages": [
                    {"role": "user", "content": "What is the weather in Istanbul right now?"}
                ],
            }
            t1_s, t1_h, t1_b, t1_ms = http_json(
                f"{proxy_base}/v1/chat/completions",
                tool_payload,
                {"X-Guard-Project": "bench-tools"},
            )
            t2_s, t2_h, _, t2_ms = http_json(
                f"{proxy_base}/v1/chat/completions",
                tool_payload,
                {"X-Guard-Project": "bench-tools"},
            )
            finish_reason = None
            if isinstance(t1_b, dict) and t1_b.get("choices"):
                finish_reason = t1_b["choices"][0].get("finish_reason")
            tool_res = {
                "call1_status": t1_s,
                "call1_cache": t1_h.get("x-guard-cache"),
                "call1_bypass_reason": t1_h.get("x-guard-cache-bypass-reason"),
                "call1_finish_reason": finish_reason,
                "call1_latency_ms": round(t1_ms, 2),
                "call2_status": t2_s,
                "call2_cache": t2_h.get("x-guard-cache"),
                "call2_bypass_reason": t2_h.get("x-guard-cache-bypass-reason"),
                "call2_latency_ms": round(t2_ms, 2),
            }

            _, _, stats_snap, _ = http_json(f"{proxy_base}/stats")
            _, _, metrics_raw, _ = http_json(f"{proxy_base}/metrics")
        finally:
            proc_main.terminate()
            try:
                proc_main.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc_main.kill()
            main_log.close()

        # Scenario 4: Fallback & Circuit Breaker
        print("[6/6] Testing Dead Primary -> Groq Fallback & Circuit Breaker...")
        db_fb = tmp / "guard_fb.db"
        cfg_fb = tmp / "guard_fb.toml"
        cfg_fb.write_text(
            f"""[server]
host = "127.0.0.1"
port = 18081
storage_path = "{db_fb}"

[cache]
enabled = false
embedder = "disabled"

[budget]
enabled = false

[routing]
ttft_timeout_ms = 2000
request_timeout_ms = 30000
circuit_breaker_failure_threshold = 2
circuit_breaker_cooldown_seconds = 60

[[providers]]
name = "dead-primary"
base_url = "http://127.0.0.1:19999/v1"
priority = 1
models = ["*"]

[[providers]]
name = "groq-fallback"
base_url = "{upstream_base}"
api_key_env = "GROQ_API_KEY"
priority = 2
models = ["*"]
""",
            encoding="utf-8",
        )
        fb_log = open(tmp / "fb_proxy.log", "w", encoding="utf-8")
        proc_fb = subprocess.Popen(
            [proxy_bin, "--config", str(cfg_fb)],
            env=proc_env,
            stdout=fb_log,
            stderr=subprocess.STDOUT,
        )
        try:
            fb_base = "http://127.0.0.1:18081"
            wait_for_health(fb_base, proc_fb, timeout_s=30.0)
            fb_calls = []
            for i in range(1, 4):
                s, h, _, ms = http_json(
                    f"{fb_base}/v1/chat/completions",
                    {
                        "model": model,
                        "temperature": 0.1,
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": f"Fallback probe #{i}"}],
                    },
                    {"X-Guard-Cache-Control": "no-cache"},
                )
                fb_calls.append(
                    {
                        "call": i,
                        "status": s,
                        "provider": h.get("x-guard-provider"),
                        "fallback": h.get("x-guard-fallback"),
                        "latency_ms": round(ms, 2),
                    }
                )
            _, _, fb_health, _ = http_json(f"{fb_base}/health")
            fallback_res = {
                "calls": fb_calls,
                "provider_health": fb_health.get("providers") if isinstance(fb_health, dict) else None,
            }
        finally:
            proc_fb.terminate()
            try:
                proc_fb.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc_fb.kill()
            fb_log.close()

    # Compute comparison deltas
    p50_speedup = (
        direct_res["latency"]["p50_ms"] / proxy_res["latency"]["p50_ms"]
        if proxy_res["latency"]["p50_ms"] > 0
        else 0.0
    )
    avg_speedup = (
        direct_res["latency"]["avg_ms"] / proxy_res["latency"]["avg_ms"]
        if proxy_res["latency"]["avg_ms"] > 0
        else 0.0
    )
    cost_saved_pct = (
        (1.0 - (proxy_res["total_cost_usd"] / direct_res["total_cost_usd"])) * 100.0
        if direct_res["total_cost_usd"] > 0
        else 0.0
    )
    token_saved_pct = (
        (1.0 - (proxy_res["billed_total_tokens"] / direct_res["total_tokens"])) * 100.0
        if direct_res["total_tokens"] > 0
        else 0.0
    )

    report = {
        "model": model,
        "upstream_base": upstream_base,
        "rates_per_1m_usd": {"input": in_rate, "output": out_rate},
        "direct": direct_res,
        "proxy": proxy_res,
        "comparison": {
            "p50_speedup_x": round(p50_speedup, 2),
            "avg_speedup_x": round(avg_speedup, 2),
            "upstream_calls_reduced_pct": round(
                (1.0 - (proxy_res["upstream_calls"] / direct_res["upstream_calls"])) * 100.0, 2
            ),
            "tokens_saved_pct": round(token_saved_pct, 2),
            "cost_saved_pct": round(cost_saved_pct, 2),
        },
        "streaming": streaming_res,
        "budget_guard": budget_res,
        "tool_calling": tool_res,
        "fallback": fallback_res,
        "stats_snapshot": stats_snap,
        "metrics_sample": [
            line
            for line in str(metrics_raw).splitlines()
            if line.startswith("llm_guard_") and not line.startswith("#")
        ][:30],
    }

    if output_json:
        Path(output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ LIVE BENCHMARK SUMMARY ================")
    print(f"Model: {model} | Workload: 15 requests (5 unique + 5 exact + 5 paraphrases)")
    print(
        f"Direct Groq -> total: {direct_res['total_wall_ms']} ms | p50: {direct_res['latency']['p50_ms']} ms | "
        f"avg: {direct_res['latency']['avg_ms']} ms | p95: {direct_res['latency']['p95_ms']} ms | "
        f"calls: {direct_res['upstream_calls']} | tokens: {direct_res['total_tokens']} | cost: ${direct_res['total_cost_usd']:.6f}"
    )
    print(
        f"With Proxy  -> total: {proxy_res['total_wall_ms']} ms | p50: {proxy_res['latency']['p50_ms']} ms | "
        f"avg: {proxy_res['latency']['avg_ms']} ms | p95: {proxy_res['latency']['p95_ms']} ms | "
        f"calls: {proxy_res['upstream_calls']} | tokens: {proxy_res['billed_total_tokens']} | cost: ${proxy_res['total_cost_usd']:.6f}"
    )
    print(
        f"Savings     -> p50 speedup: {report['comparison']['p50_speedup_x']}x | "
        f"avg speedup: {report['comparison']['avg_speedup_x']}x | "
        f"upstream reduced: {report['comparison']['upstream_calls_reduced_pct']}% | "
        f"cost saved: {report['comparison']['cost_saved_pct']}%"
    )
    print(
        f"Cache Hits  -> Exact: {proxy_res['exact_hits']}/5 | Semantic: {proxy_res['semantic_hits']}/5 | "
        f"Unrelated false-positives: {sum(1 for x in proxy_res['false_positive_checks'] if x['cache'] == 'HIT')}/2"
    )
    print("========================================================\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
