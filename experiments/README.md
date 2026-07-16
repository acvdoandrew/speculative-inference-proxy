# Experiment workflow

This directory contains the reproducible workload and offline analysis layer. The Rust benchmark remains the only component that sends requests, parses SSE events, and timestamps response milestones. Python validates inputs, invokes that binary, and analyzes its schema-versioned records.

## Metric boundary

The primary latency metric is time from client request start to the first non-empty generated-output SSE delta recognized in an OpenAI-compatible stream. “TTFT” may be used as shorthand for this proxy-observable value, but it is not a literal tokenizer-token timestamp. Time to response headers, time to first non-empty body byte, and total request latency are separate fields.

## Prompt corpus

[`prompts.jsonl`](prompts.jsonl) contains 36 original prompts across short, code, reasoning, long-form, and structured-output categories. IDs, categories, and prompts must be non-empty; IDs must be unique. The optional positive `max_tokens` field gives the corpus multiple requested output-length targets. Unknown fields are ignored for forward compatibility.

Both the Python wrapper and Rust benchmark validate the complete file before sending a request.

## Run a corpus

Build the measurement engine first:

```bash
cargo build --locked --release --bin spec-proxy-bench
```

With the baseline and speculative routes available through the proxy:

```bash
python3 experiments/run_corpus.py \
  --prompts experiments/prompts.jsonl \
  --bench target/release/spec-proxy-bench \
  --url http://127.0.0.1:3000 \
  --model <exact-target-model> \
  --requests 30 \
  --warmup 10 \
  --max-tokens 128 \
  --seed 42 \
  --run-id speculation-autopsy-01 \
  --output results/speculation-autopsy-01/raw-samples.jsonl
```

`--requests` is the number of paired baseline/speculative rounds per prompt. The benchmark shuffles prompt-round work with a versioned deterministic schedule and seeds which mode runs first inside each adjacent pair. Every raw record contains the seed, global sequence, per-prompt round, and within-pair order.

`BENCH_API_KEY` is inherited by the child process and never placed in command arguments, raw records, or progress output:

```bash
BENCH_API_KEY="$VLLM_API_KEY" python3 experiments/run_corpus.py \
  --model <exact-target-model>
```

Each measured request is retained. `success`, `request_error`, `http_error`, `stream_error`, `empty_body`, and `no_output_delta` outcomes do not abort the remaining schedule. Process-level validation, launch, or file errors still return nonzero. Output publication uses same-directory atomic replacement.

When the engine emits a final usage event, `completion_tokens` is recorded. Otherwise it remains `null`. `output_chars` is explicitly a generated-text character-count proxy and is never labeled as a tokenizer-token count.

## Analyze raw evidence

After capturing a complete, factual `manifest.json` for the environment:

```bash
python3 experiments/analyze.py \
  --input results/speculation-autopsy-01/raw-samples.jsonl \
  --manifest results/speculation-autopsy-01/manifest.json \
  --output-dir results/speculation-autopsy-01 \
  --bootstrap-iterations 10000 \
  --seed 42
```

The analyzer reports:

- success and failure counts by route;
- first-output and total-latency p50/p95;
- paired baseline/speculative differences and ratios;
- bootstrap 95% intervals over complete pairs;
- category and engine-reported output-length groups;
- client-observed completion tokens per total request second when usage is available;
- a Markdown report and only the SVG charts supported by the captured fields.

Negative paired differences mean the speculative route was faster. Ratios use `baseline / speculative`, so values above 1 favor the speculative route. A ratio of marginal medians, when shown by the Rust ad hoc summary, is named as such and is not presented as a paired statistic.

The scripts use only the Python standard library.

## Synthetic validation

The Docker Compose mock services are deterministic delay fixtures. They are useful for checking routing, ordering, raw-record publication, and analysis generation, but they are not model inference and cannot support an acceleration claim. Keep synthetic outputs outside the real-result directory or label their manifest `evidence_kind` accordingly.

## Tests

```bash
python3 -m unittest discover -s experiments -p 'test_*.py' -v
```
