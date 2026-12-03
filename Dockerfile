# syntax=docker/dockerfile:1

FROM rust:1-bookworm AS builder
WORKDIR /app

# Copy manifests and create stub targets to cache dependency compilation
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src && \
    echo "pub fn _stub() {}" > src/lib.rs && \
    echo "fn main() {}" > src/main.rs && \
    cargo build --release --locked || true

# Build actual application
COPY src ./src
COPY LICENSE README.md guard.example.toml ./
RUN touch src/lib.rs src/main.rs && \
    cargo build --release --locked && \
    mkdir -p /data && \
    chown 65532:65532 /data

FROM gcr.io/distroless/cc-debian12:nonroot AS runtime
WORKDIR /data

COPY --from=builder --chown=65532:65532 /data /data
COPY --from=builder /app/target/release/llm-guard-proxy /usr/local/bin/llm-guard-proxy
COPY guard.example.toml /etc/llm-guard-proxy/guard.toml

EXPOSE 8080

ENTRYPOINT ["/usr/local/bin/llm-guard-proxy"]
CMD ["--config", "/etc/llm-guard-proxy/guard.toml", "--host", "0.0.0.0", "--port", "8080"]
