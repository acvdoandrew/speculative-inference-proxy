# Benchmarking protocol

The included benchmark answers one narrow question: under the current deployment and low request concurrency, how do client-observed streaming latencies differ between the baseline and speculative routes?

It does not prove a universal speedup. Speculative decoding performance depends on the target and draft models, acceptance rate, sequence length, batch size, hardware, serving load, and engine version.

## Control the experiment

Keep these variables identical between the two vLLM instances:

- target model, revision, tokenizer, quantization, tensor parallelism, and maximum context;
- GPU model and count, driver, CUDA stack, vLLM version, and container image;
- prompt set, chat template, sampling parameters, seed policy, and output-token limit;
- request concurrency and arrival pattern.

The only intended treatment variable is the speculative configuration. Record the full `vllm serve` commands alongside every result.

## Recommended run

1. Confirm both routes are healthy with `GET /health/ready`.
2. Use a representative prompt set rather than a single prompt for publishable results.
3. Warm both engines until model loading, graph capture, and allocator setup are out of the sample window.
4. Start with concurrency one. Speculative decoding primarily targets memory-bound, low-to-medium-QPS decoding; separately test the production concurrency range.
5. Interleave baseline and speculative requests to reduce time-order bias. The included client reverses their order every round.
6. Collect at least 30 measured requests per mode for a smoke comparison and more for a stable tail estimate.
7. Repeat the run and report dispersion, not only the best result.

Example:

```bash
BENCH_API_KEY="$VLLM_API_KEY" cargo run --release --bin spec-proxy-bench -- \
  --url http://127.0.0.1:3000 \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --requests 100 \
  --warmup 10 \
  --max-tokens 128 \
  --json > benchmark.json
```

## Interpret the fields

- `time_to_headers_ms`: request start to upstream HTTP response headers.
- `time_to_first_byte_ms`: request start to the first non-empty response body chunk.
- `time_to_first_token_ms`: request start to the first non-empty generated text, reasoning, refusal, or tool-call delta in an OpenAI-compatible SSE event.
- `total_ms`: request start until the SSE response completes.

TTFB and TTFT are intentionally separate. OpenAI chat streams commonly emit a role-only metadata event before generated content.

## Report checklist

A defensible result includes:

- median and p95 TTFT for both routes;
- median end-to-end latency and output-token count;
- throughput at the tested concurrency;
- hardware and software versions;
- target/draft model identifiers and speculative configuration;
- request count, warm-up count, prompt set, and sampling parameters;
- errors, timeouts, and excluded samples;
- upstream acceptance-rate or efficiency metrics when the engine exposes them.

The Compose demo intentionally injects fixed delays. Its output validates routing and measurement only and must not be presented as model performance.
