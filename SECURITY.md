# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Security Design & Best Practices

- **No Plaintext Secrets Required in Config:** Prefer `api_key_env = "OPENAI_API_KEY"` (or `${ENV_VAR}` interpolation) in `guard.toml` rather than hardcoding provider keys.
- **Tenant Secret Hashing:** Unconfigured `Authorization: Bearer` and `X-API-Key` values are hashed with SHA-256 (`bearer:<prefix>`) before being written to SQLite `cost_ledger` or Prometheus labels.
- **Tool-Calling Isolation:** `cache_tool_calls = false` is enabled by default so requests or responses with `tools` / `tool_calls` never leak across tenant or session boundaries via cache.
- **Request Size Bounds:** `server.max_body_bytes` defaults to `8 MiB` (`8388608`) to protect against oversized payload memory exhaustion.
- **Hardened Runtime Container:** The official `Dockerfile` builds a pure-`rustls` binary (zero OpenSSL dynamic runtime dependencies) running as `nonroot` (`UID 65532`) on `gcr.io/distroless/cc-debian12:nonroot`.
- **Network Binding:** Defaults to `127.0.0.1:8080`. Deploy behind a private network, VPC, or authenticated reverse proxy before binding `0.0.0.0`.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.
Report security issues privately via GitHub Security Advisories (`Security -> Advisories -> Report a vulnerability`) or by contacting the maintainer listed in `Cargo.toml` / git history.
