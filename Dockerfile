FROM rust:1.86-bookworm AS builder

WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release --locked --bins --features demo

FROM debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --no-log-init --create-home --uid 10001 appuser

COPY --from=builder /app/target/release/speculative-inference-proxy /usr/local/bin/
COPY --from=builder /app/target/release/spec-proxy-bench /usr/local/bin/
COPY --from=builder /app/target/release/mock-upstream /usr/local/bin/

USER appuser
EXPOSE 3000
ENTRYPOINT ["/usr/local/bin/speculative-inference-proxy"]
