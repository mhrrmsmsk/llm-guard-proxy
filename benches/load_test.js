import http from 'k6/http';
import { check } from 'k6';
import { Rate, Trend } from 'k6/metrics';

const PROXY_URL = __ENV.PROXY_URL || 'http://127.0.0.1:8080';
const MODEL = __ENV.MODEL || 'gpt-4o-mini';
const API_KEY = __ENV.API_KEY || 'k6-bench';

const latencyCacheOff = new Trend('latency_cache_off', true);
const latencyCacheOn = new Trend('latency_cache_on', true);
const cacheHitRate = new Rate('cache_hit_rate');

const PROMPTS = [
  'Explain Rust ownership rules in two concise sentences.',
  'Explain Rust ownership rules in two concise sentences!',
  'What is the difference between tokio::spawn and spawn_blocking?',
  'What is the difference between tokio::spawn and tokio::task::spawn_blocking?',
  'Summarize why SQLite WAL mode helps concurrent reads.',
];

export const options = {
  scenarios: {
    cache_off: {
      executor: 'constant-vus',
      vus: 10,
      duration: '15s',
      exec: 'runCacheOff',
      startTime: '0s',
    },
    cache_on: {
      executor: 'constant-vus',
      vus: 10,
      duration: '15s',
      exec: 'runCacheOn',
      startTime: '16s',
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.01'],
    cache_hit_rate: ['rate>0.5'],
  },
};

function sendCompletion(prompt, extraHeaders) {
  const payload = JSON.stringify({
    model: MODEL,
    temperature: 0.1,
    messages: [{ role: 'user', content: prompt }],
  });

  const headers = Object.assign(
    {
      'Content-Type': 'application/json',
      'X-Guard-Project': API_KEY,
    },
    extraHeaders || {}
  );

  return http.post(`${PROXY_URL}/v1/chat/completions`, payload, { headers });
}

export function runCacheOff() {
  const prompt = PROMPTS[__ITER % PROMPTS.length];
  const res = sendCompletion(prompt, { 'X-Guard-Cache-Control': 'no-cache' });

  check(res, {
    'cache_off status 200': (r) => r.status === 200,
    'cache_off is MISS': (r) => r.headers['X-Guard-Cache'] === 'MISS',
  });
  latencyCacheOff.add(res.timings.duration);
}

export function runCacheOn() {
  const prompt = PROMPTS[__ITER % PROMPTS.length];
  const res = sendCompletion(prompt, {});

  check(res, {
    'cache_on status 200': (r) => r.status === 200,
  });
  latencyCacheOn.add(res.timings.duration);
  cacheHitRate.add(res.headers['X-Guard-Cache'] === 'HIT');
}

export function handleSummary(data) {
  const off = data.metrics.latency_cache_off ? data.metrics.latency_cache_off.values : {};
  const on = data.metrics.latency_cache_on ? data.metrics.latency_cache_on.values : {};
  const hit = data.metrics.cache_hit_rate ? data.metrics.cache_hit_rate.values.rate : 0;

  const summary = [
    '\n=== llm-guard-proxy k6 Benchmark Summary ===',
    `Cache OFF -> p50: ${(off.med || 0).toFixed(2)} ms | p95: ${(off['p(95)'] || 0).toFixed(2)} ms | avg: ${(off.avg || 0).toFixed(2)} ms`,
    `Cache ON  -> p50: ${(on.med || 0).toFixed(2)} ms | p95: ${(on['p(95)'] || 0).toFixed(2)} ms | avg: ${(on.avg || 0).toFixed(2)} ms`,
    `Cache Hit Rate: ${(hit * 100).toFixed(2)}%`,
    '=============================================\n',
  ].join('\n');

  return {
    stdout: summary,
  };
}
