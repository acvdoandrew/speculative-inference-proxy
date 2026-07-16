# Speculative Inference Proxy

[![CI](https://github.com/acvdoandrew/speculative-inference-proxy/actions/workflows/ci.yml/badge.svg)](https://github.com/acvdoandrew/speculative-inference-proxy/actions/workflows/ci.yml)
![Rust 1.86+](https://img.shields.io/badge/rust-1.86%2B-orange.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An observable Rust gateway for comparing baseline and speculative LLM deployments through one OpenAI-compatible endpoint.

The MVP routes identical requests to two vLLM servers, streams SSE without buffering, measures time to the first generated-output SSE delta, and exports the evidence needed to decide whether speculation helps a specific workload.

> Status: functional MVP with a committed real-vLLM experiment and a separately labeled synthetic integration demo.

## Verified artifacts

- [Synthetic end-to-end demonstration](#five-minute-synthetic-demo)
- [Real-model benchmark report](results/speculation-autopsy-01/report.md)
- [Raw benchmark samples](results/speculation-autopsy-01/raw-samples.jsonl)
- [Hardware and runtime manifest](results/speculation-autopsy-01/manifest.json)
- [Engine telemetry extract](results/speculation-autopsy-01/engine-telemetry.txt)
- [Architecture decision record](docs/decisions/0001-engine-owned-speculation.md)

In the pinned `Qwen/Qwen3-0.6B` concurrency-one run, ngram speculation reduced paired median total latency by 88.9 ms (bootstrap 95% interval: -101.7 to -72.4 ms), while the first-output effect was inconclusive at -0.024 ms (-0.184 to +0.165 ms). This is a scoped result from two co-resident services on one RTX 4070, not a universal speedup claim.

![Paired total-latency difference by prompt category](results/speculation-autopsy-01/crossover.svg)

## Why this boundary is honest

Lossless speculative decoding needs token IDs, logits, KV caches, and batched target-model verification. A normal OpenAI/SSE interface does not expose enough information to implement that algorithm correctly in an HTTP proxy.

vLLM therefore owns draft proposal and target verification. This service owns controlled routing, transport, measurement, and comparison. That avoids relabeling a race between two text streams as speculative decoding. The rationale is recorded in [ADR 0001](docs/decisions/0001-engine-owned-speculation.md).

## Architecture

```mermaid
flowchart LR
    C[OpenAI-compatible client] --> P[Rust proxy]
    P -->|default or x-speculation-mode: speculative| S[vLLM target + speculation]
    P -->|x-speculation-mode: baseline| B[vLLM target baseline]
    P -.->|OpenMetrics| M[Prometheus]
    S --> G1[GPU / accelerator]
    B --> G2[GPU / accelerator]
```

Both upstreams serve the same target model and API. The intended treatment variable is the speculative configuration on the second server.

## What is implemented

- Transparent method, query, header, and streaming-body forwarding for `/v1` and `/v1/*`.
- Explicit per-request routing with `x-speculation-mode: baseline|speculative`.
- Backpressure-aware SSE passthrough; response bodies are observed but not rewritten.
- Separate response-header, TTFB, first generated-output delta, and full-request latency histograms.
- Generated-output recognition for Chat Completions, Completions, Responses API text deltas, reasoning, refusals, and tool-call output.
- OpenMetrics endpoint with bounded route/status/error labels.
- Explicit clean-versus-upstream-error stream-termination counters after response headers.
- Liveness plus upstream-aware readiness with degraded-state reporting.
- OpenAI-shaped proxy errors and 502/504 upstream failure mapping.
- Seeded benchmark client with warm-up, corpus scheduling, failure-preserving JSONL records, and backward-compatible single-prompt output.
- Standard-library Python orchestration and analysis with paired bootstrap intervals and SVG charts.
- GPU-free Docker Compose demo and a non-root production image.
- Integration coverage for routing, header hygiene, failures, readiness, metrics, and delayed SSE streaming.

## Five-minute synthetic demo

The demo uses two deterministic mock upstreams with injected delays. It proves that the package, routing, stream observer, and benchmark work together; it does not measure model inference.

```bash
docker compose up --build -d
docker compose exec -T proxy spec-proxy-bench --requests 10 --warmup 2
docker compose down
```

Expected output has this shape (values vary slightly by machine):

```text
mode              n    ok  fail    headers p50 first delta p50 first delta p95
baseline         10    10     0          0.x ms        18x.x ms        18x.x ms
speculative      10    10     0          0.x ms         7x.x ms         7x.x ms

successful paired rounds: 10
ratio of marginal first-delta medians: ~2.5x
marginal median first-delta reduction: ~60%
```

Those ratios are created by the fixture's 180 ms and 70 ms first-output delays. They are a measurement-pipeline assertion, not a speculative-decoding result.

You can also inspect the stream and metrics directly:

```bash
curl -N http://127.0.0.1:3000/v1/chat/completions \
  -H 'content-type: application/json' \
  -H 'x-speculation-mode: baseline' \
  -d '{"model":"demo-model","messages":[{"role":"user","content":"Hello"}],"stream":true}'

curl -s http://127.0.0.1:3000/metrics
```

## Run against vLLM

Start two otherwise equivalent target-model servers. The exact speculative configuration depends on the selected method and model; consult the [current vLLM speculative-decoding guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/).

Baseline:

```bash
vllm serve <target-model> --host 0.0.0.0 --port 8000
```

Draft-model speculation example:

```bash
vllm serve <target-model> --host 0.0.0.0 --port 8001 \
  --speculative-config '{"method":"draft_model","model":"<draft-model>","num_speculative_tokens":5}'
```

Start the proxy:

```bash
export SPEC_PROXY_BASELINE_URL=http://127.0.0.1:8000
export SPEC_PROXY_SPECULATIVE_URL=http://127.0.0.1:8001
export SPEC_PROXY_DEFAULT_MODE=speculative
cargo run --release --bin speculative-inference-proxy
```

Clients can keep their normal OpenAI-compatible request shape. Omit the routing header for the configured default, or force a comparison arm:

```bash
curl -N http://127.0.0.1:3000/v1/chat/completions \
  -H "authorization: Bearer $VLLM_API_KEY" \
  -H 'content-type: application/json' \
  -H 'x-speculation-mode: baseline' \
  -d '{"model":"<target-model>","messages":[{"role":"user","content":"Explain speculative decoding."}],"stream":true}'
```

The proxy consumes `x-speculation-mode`; it is not forwarded upstream. The response echoes the selected mode in the same header.

## Benchmark client

The Rust client owns request timing and SSE interpretation. It runs warm-ups, uses a seeded corpus and treatment schedule, preserves failures, and records response-header, TTFB, first generated-output delta, total latency, usage, and output-character observations.

```bash
BENCH_API_KEY="$VLLM_API_KEY" cargo run --release --bin spec-proxy-bench -- \
  --url http://127.0.0.1:3000 \
  --model <target-model> \
  --requests 50 \
  --warmup 5 \
  --max-tokens 128
```

For a reproducible corpus run, build the release binary and use the Python wrapper, which validates the full corpus before delegating every measurement to Rust:

```bash
cargo build --locked --release --bin spec-proxy-bench
python3 experiments/run_corpus.py \
  --prompts experiments/prompts.jsonl \
  --bench target/release/spec-proxy-bench \
  --url http://127.0.0.1:3000 \
  --model <target-model> \
  --requests 3 \
  --warmup 10 \
  --seed 42 \
  --run-id my-run \
  --output results/my-run/raw-samples.jsonl
```

Pass `--json` to the Rust client for a machine-readable aggregate or `--jsonl <path>` for raw observations. See [the benchmarking protocol](docs/benchmarking.md) and [experiment tooling](experiments/README.md) before publishing results.

## Configuration

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `SPEC_PROXY_SPECULATIVE_URL` | yes | — | Base URL for the speculation-enabled upstream. |
| `SPEC_PROXY_BASELINE_URL` | no | — | Base URL for the baseline upstream. Required when baseline is the default. |
| `SPEC_PROXY_DEFAULT_MODE` | no | `speculative` | Route used when the control header is absent. |
| `SPEC_PROXY_BIND_ADDR` | no | `0.0.0.0:3000` | Proxy listen address. |
| `SPEC_PROXY_CONNECT_TIMEOUT_MS` | no | `2000` | Upstream TCP/TLS connection timeout. |
| `SPEC_PROXY_REQUEST_TIMEOUT_SECS` | no | `300` | Total upstream request and stream timeout. |
| `SPEC_PROXY_HEALTH_TIMEOUT_MS` | no | `1000` | Timeout for each readiness probe. |
| `RUST_LOG` | no | `info` | Standard tracing filter, for example `speculative_inference_proxy=debug`. |

Upstream URLs must be absolute HTTP(S) URLs. A path prefix is supported and is preserved when forwarding API and health requests.

## Operational endpoints

| Endpoint | Semantics |
| --- | --- |
| `GET /health/live` | `200` while the process can serve HTTP; does not contact upstreams. |
| `GET /health/ready` | Probes `<upstream-base>/health` concurrently. Returns `503` only when the default route is down; an unavailable optional comparison route reports `degraded` with `200`. |
| `GET /metrics` | OpenMetrics text exposition for Prometheus-compatible scrapers. |

Key series are:

- `spec_proxy_requests_total`
- `spec_proxy_responses_total`
- `spec_proxy_in_flight_requests`
- `spec_proxy_upstream_errors_total`
- `spec_proxy_time_to_headers_seconds`
- `spec_proxy_time_to_first_byte_seconds`
- `spec_proxy_time_to_first_output_delta_seconds`
- `spec_proxy_request_duration_seconds`
- `spec_proxy_stream_terminations_total{mode,reason="complete|upstream_error"}`

First-output latency is recorded only for uncompressed `text/event-stream` responses containing a recognized OpenAI-compatible generated-output delta. It is not literal tokenizer-token TTFT. TTFB and request duration still cover other response types.

## Development

Rust 1.86 or newer is required by the locked dependency graph.

```bash
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-targets --all-features
cargo build --locked --release --bins --features demo
python3 -m unittest discover -s experiments -p 'test_*.py' -v
```

CI runs the quality gates on current stable Rust and separately checks all targets on the declared 1.86 MSRV.

## Security and limitations

- The proxy forwards client authorization headers; it does not terminate authentication, TLS, quotas, or rate limits. Put it behind the appropriate edge controls before exposing it publicly.
- `/metrics` and health endpoints are unauthenticated. Bind or firewall them accordingly.
- Hop-by-hop headers, `Host`, connection-nominated headers, and the routing control header are stripped before forwarding.
- There are no automatic retries or cross-mode failovers. That is deliberate: silently changing experiment arms would corrupt comparisons and retries can duplicate non-idempotent inference work.
- One baseline and one speculative upstream are supported. There is no load balancer or model-to-cluster routing table yet.
- The proxy cannot observe speculative acceptance rate or verify output-distribution equivalence through the OpenAI API; use engine telemetry and validation for those claims.
- The included sequential benchmark does not establish output quality, cost, energy, saturation throughput, queueing behavior, or production capacity. The committed report states its statistical and hardware limits explicitly.

## License

[MIT](LICENSE)
