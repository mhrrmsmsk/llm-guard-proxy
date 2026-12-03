# Contributing to `llm-guard-proxy`

Thank you for your interest in contributing!

## Local Development Setup

1. Install [Rust](https://rustup.rs/) (stable toolchain).
2. Clone the repository:
   ```bash
   git clone https://github.com/mhrrmsmsk/llm-guard-proxy.git
   cd llm-guard-proxy
   ```
3. Run the verification suite before opening a pull request:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --all-targets -- -D warnings
   cargo test
   cargo build --no-default-features
   ```

## Guidelines

- Keep `llm-guard-proxy` zero-external-database: avoid introducing mandatory external services (Redis, Postgres, etc.) for core functionality.
- Ensure all new features include deterministic unit or integration tests using `HashEmbedder` and local mock upstreams (no live network dependencies in tests).
- Preserve existing safety defaults (such as `cache_tool_calls = false` and secret hashing for unconfigured Bearer tokens).
- Keep PRs focused, with clear commit messages and updated `README.md` / `guard.example.toml` documentation when adding configuration options.
