# Benchmarking protocol

The benchmark answers one narrow question: under a recorded deployment and concurrency, how do client-observed streaming latencies differ between explicit baseline and speculative routes?

It does not prove a universal speedup. Speculative decoding depends on the proposal method, target and draft models, acceptance rate, sequence length, batch size, hardware, serving load, and engine version. The committed [real-vLLM report](../results/speculation-autopsy-01/report.md) is an example of the complete evidence package.

## Measurement boundary

The Rust client is the only request timer and SSE parser. Python validates inputs, starts the Rust process, validates its records, and analyzes them; Python never sits in the dataplane.

- `time_to_headers_ms`: request start to upstream HTTP response headers.
- `time_to_first_byte_ms`: request start to the first non-empty response-body chunk.
- `time_to_first_output_delta_ms`: request start to the first non-empty generated text, reasoning, refusal, or tool-call delta in a recognized OpenAI-compatible SSE event.
- `total_ms`: request start until the response stream completes or fails.

The first-output metric is not literal tokenizer-token TTFT. A role-only or metadata event can arrive before generated content, which is why it remains distinct from TTFB.

Every measured attempt becomes one schema-versioned JSONL record. Failures retain available partial timing and an explicit status such as `request_error`, `http_error`, `stream_error`, `empty_body`, or `no_output_delta`; one failed request does not erase the run. Fatal corpus, argument, or filesystem errors remain process failures.

## Control the experiment

Keep these variables identical between arms:

- target model and exact revision, tokenizer, chat template, dtype, quantization, tensor parallelism, and context limit;
- GPU model and count, driver, CUDA stack, vLLM version, and immutable container image;
- prompt corpus, sampling parameters, seed, and per-prompt output-token limit;
- warm-up policy, request concurrency, and arrival behavior.

The intended treatment variable is the speculative configuration. Record exact launch commands, immutable revisions, hardware assignment, and any shared-resource interference in the manifest. If identical GPUs are available, reverse the baseline/speculative hardware assignment in a second run; otherwise state the missing crossover as a limitation.

## Reproducible corpus workflow

Build both release binaries:

```bash
cargo build --locked --release --bins
```

Run a validated prompt corpus. `BENCH_API_KEY`, when needed, is inherited by the Rust subprocess and is never written into an argument list or raw record.

```bash
BENCH_API_KEY="$VLLM_API_KEY" python3 experiments/run_corpus.py \
  --prompts experiments/prompts.jsonl \
  --bench target/release/spec-proxy-bench \
  --url http://127.0.0.1:3000 \
  --model <target-model> \
  --requests 3 \
  --warmup 10 \
  --max-tokens 128 \
  --seed 42 \
  --run-id <run-id> \
  --output results/<run-id>/raw-samples.jsonl
```

Then capture `manifest.json` from the actual environment and generate the report and supported charts:

```bash
python3 experiments/analyze.py \
  --input results/<run-id>/raw-samples.jsonl \
  --manifest results/<run-id>/manifest.json \
  --output-dir results/<run-id> \
  --bootstrap-iterations 10000 \
  --seed 42
```

The runner validates the complete corpus before launching a request. The Rust scheduler records the seed, schedule version, sequence, prompt ID, round, and within-pair order, so the treatment ordering is reproducible.

## Statistical interpretation

p50 and p95 use nearest-rank percentiles. Publish the marginal summaries for each arm, then use complete adjacent baseline/speculative pairs for the comparison:

- paired difference is `speculative − baseline`; negative values favor speculation;
- paired ratio is `baseline / speculative`; values above one favor speculation;
- bootstrap intervals resample complete pairs with replacement using a recorded analysis seed.

Do not call the ratio of two marginal medians a paired speedup. Report first-output and total-latency paired distributions separately: speculation can leave prefill/first-output timing unchanged while changing decode time.

When the final SSE usage event supplies `completion_tokens`, output-length and end-to-end output-rate summaries are valid. When usage is absent, keep the field `null` and omit those analyses. Output-character count is only a proxy; neither length agreement nor deterministic sampling alone is an output-distribution equivalence test.

## Evidence checklist

A defensible result includes:

- raw success and failure records plus excluded-pair counts;
- first-output and total-latency marginal and paired statistics;
- bootstrap intervals and results by prompt category;
- engine-reported usage coverage and output-length slices when available;
- target/draft identifiers, exact revisions, speculative configuration, and sampling controls;
- GPU/runtime facts, immutable image digest, warm-up policy, concurrency, and hardware assignment;
- vLLM acceptance and accepted-draft-token counters when available;
- exact commands, limitations, and an explicit helped/hurt/workload-dependent/inconclusive conclusion.

The Docker Compose demo intentionally injects fixed delays. Its output validates routing and measurement only and must never be presented as inference acceleration.
