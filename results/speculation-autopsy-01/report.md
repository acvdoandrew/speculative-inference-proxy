# SPECULATION_AUTOPSY_01

Where speculative decoding helped, where it lost, and what the HTTP boundary can actually prove

## 1. Executive result

**Conclusion: helped.** The speculative route reduced paired median total latency by 88.9 ms; bootstrap 95% interval [-101.7, -72.4] ms. The paired first-output median was -0.024 ms with a bootstrap 95% interval of [-0.184, +0.165] ms.

Evidence classification from the manifest: `real_vllm`. The analysis retained 216 raw request records and formed 108 complete successful pairs; 0 pairs were excluded from paired latency statistics because one or both requests failed or lacked the metric.

The goal was not to manufacture the largest speedup screenshot. It was to identify the workload envelope in which speculative decoding earned its additional compute.

## 2. Hypothesis

At low concurrency, an engine-owned speculative configuration may reduce client-observed time to the first generated-output SSE delta and total latency for workloads with sufficient draft acceptance. Drafting, verification, model mismatch, short outputs, and serving overhead can instead make it neutral or slower.

## 3. Architecture and responsibility boundary

vLLM owns proposal, target-model verification, KV-cache operations, and acceptance. The Rust service selects an explicit baseline or speculative upstream, forwards bytes with backpressure, and records HTTP/SSE-boundary observations. Python validates the corpus, invokes the Rust measurement engine, and analyzes its raw records; it is not in the dataplane and contains no second SSE parser.

## 4. What the first design got wrong

An HTTP proxy cannot correctly perform token-level speculative decoding from OpenAI-compatible SSE text. That boundary exposes neither token IDs nor logits, probability distributions, KV-cache state, or batched verification primitives. Racing complete text streams would be a different algorithm and would not preserve the target distribution by construction. The corrected design keeps speculation inside the inference engine and treats the proxy as the controlled experiment and observability boundary.

## 5. Hardware and software manifest

The complete machine-readable manifest is in [manifest.json](manifest.json).

| Fact | Captured value |
| --- | --- |
| target_model | Qwen/Qwen3-0.6B |
| target_model_revision | c1899de289a04d12100db370d81485cdf75e47ca |
| tokenizer_revision | c1899de289a04d12100db370d81485cdf75e47ca |
| chat_template | default template from the pinned tokenizer revision |
| draft_model | not used |
| draft_model_revision | not used |
| vllm_version | 0.25.0 |
| container_image | vllm/vllm-openai@sha256:fc56161ee42a011aeee78b65d0a81b6683c7d04402fd40503d14d4d6c98f07cb |
| gpu | NVIDIA GeForce RTX 4070 |
| gpu_count | 1 |
| driver | 610.43.03 |
| cuda | `{"container_image": "13.0.2", "host_umd": "13.3", "pytorch_runtime": "13.0"}` |
| dtype | float16 |
| quantization | not used |
| max_model_len | 2048 |

## 6. Experimental controls

| Control | Value |
| --- | --- |
| sampling | `{"fallback_max_tokens": 128, "include_usage": true, "per_prompt_max_tokens": [32, 48, 64, 128, 160, 192, 224, 256], "seed": 42, "stream": true, "temperature": 0}` |
| speculative_config | `{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 5, "prompt_lookup_min": 2}` |
| warmup_requests | `{"paired_rounds": 10, "per_mode": 10, "total_requests": 20}` |
| measured_requests_per_prompt | 3 |
| request_concurrency | 1 |
| seed | 42 |
| hardware_assignment | Baseline and speculative vLLM servers were co-resident on the same single RTX 4070. Each adjacent pair used a seeded treatment order; the run did not isolate the services from shared-GPU contention. |

Raw ordering metadata records the seeded corpus schedule and whether baseline or speculative ran first inside every adjacent pair.

## 7. Prompt corpus and workload shape

The run covered 36 unique prompts across 5 categories. Requested maximum output-token targets present in raw records: 32, 48, 64, 128, 160, 192, 224, 256.

| Category | Raw requests |
| --- | ---: |
| code | 48 |
| long | 36 |
| reasoning | 48 |
| short | 48 |
| structured | 36 |

## 8. Measurements and statistical method

The primary streaming-boundary metric is **time from request start to the first non-empty generated-output SSE delta**. It is not token-level TTFT: the proxy never sees tokenizer tokens. TTFB is tracked separately because metadata-only events can arrive first. Total client-observed latency captures the decode-time effect that first-output latency cannot.

p50 and p95 use nearest-rank percentiles. For both first-output and total latency, paired differences are `speculative − baseline`, so negative values favor speculation. Paired ratios are `baseline / speculative`, so values above 1 favor speculation. Bootstrap intervals resample complete pairs with replacement and use the recorded analysis seed.

| Mode | Samples | Success | Failure | First output p50 | First output p95 | Total p50 | Total p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 108 | 108 | 0 | 42.5 ms | 43.7 ms | 780.3 ms | 1245.7 ms |
| speculative | 108 | 108 | 0 | 42.4 ms | 43.4 ms | 678.4 ms | 1122.1 ms |

Complete pairs: **108**. First-output wins/losses: **56/52**; total-latency wins/losses: **107/1** (ties are not counted as either).

First output — paired median difference: **-0.024 ms**; median ratio: **1.0005x**. Bootstrap 95% intervals: **[-0.184, +0.165] ms** and **[0.9953, 1.0037]x**.

Total latency — paired median difference: **-88.9 ms**; median ratio: **1.13x**. Bootstrap 95% intervals: **[-101.7, -72.4] ms** and **[1.11, 1.15]x** (10000 resamples, analysis seed 42).

Reported completion-token counts matched in **108/108** comparable pairs. Generated-output character counts matched in **92/108** comparable pairs. These length proxies are not an output-equivalence or distribution-equivalence test.

| Category | Pairs | Baseline first-output p50 | Speculative first-output p50 | Paired first-output median difference | Paired total median difference | Paired total median ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 24 | 42.7 ms | 42.6 ms | -0.014 ms | -89.5 ms | 1.13x |
| long | 18 | 42.5 ms | 42.1 ms | -0.184 ms | -132.0 ms | 1.11x |
| reasoning | 24 | 42.5 ms | 42.4 ms | -0.190 ms | -114.9 ms | 1.15x |
| short | 24 | 42.2 ms | 42.4 ms | 0.039 ms | -32.2 ms | 1.15x |
| structured | 18 | 42.3 ms | 42.6 ms | 0.204 ms | -88.5 ms | 1.13x |

Engine-reported completion lengths support the following descriptive groups. Output rate means reported completion tokens divided by total client-observed request seconds; it is not isolated decoder throughput.

| Completion tokens | Mode | n | First output p50 | Total p50 | End-to-end output tokens/s p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1–32 | baseline | 6 | 42.1 ms | 155.9 ms | 205.03 |
| 1–32 | speculative | 6 | 42.2 ms | 111.7 ms | 266.71 |
| 33–64 | baseline | 18 | 42.3 ms | 242.6 ms | 203.28 |
| 33–64 | speculative | 18 | 42.4 ms | 223.4 ms | 225.21 |
| 65–128 | baseline | 18 | 42.6 ms | 621.5 ms | 205.82 |
| 65–128 | speculative | 18 | 42.3 ms | 524.5 ms | 239.24 |
| 129+ | baseline | 66 | 42.5 ms | 931.6 ms | 204.97 |
| 129+ | speculative | 66 | 42.5 ms | 801.8 ms | 231.53 |

![First generated-output delta distribution](ttft-distribution.svg)

![Workload crossover](crossover.svg)

![Latency by output length](latency-by-output-length.svg)

## 9. Where speculation helped

- `code`: paired total-latency median -89.5 ms; first-output median -0.014 ms
- `long`: paired total-latency median -132.0 ms; first-output median -0.184 ms
- `reasoning`: paired total-latency median -114.9 ms; first-output median -0.190 ms
- `short`: paired total-latency median -32.2 ms; first-output median +0.039 ms
- `structured`: paired total-latency median -88.5 ms; first-output median +0.204 ms

Across individual complete pairs, total latency improved in 107 and regressed in 1; ties are omitted. These are descriptive workload slices, not universal model claims.

## 10. Where speculation lost

No category had a positive paired median in the captured data.

## 11. Errors and excluded samples

Failed observations remain in `raw-samples.jsonl`; they are counted here and excluded only from metrics that require a successful value or complete pair.

| Mode | Status | Count |
| --- | --- | ---: |
| both | none observed | 0 |

Excluded pairs: **0**.

## 12. Engine telemetry

The verbatim counter extract is in [engine-telemetry.txt](engine-telemetry.txt).

Coverage: 10 warmup plus 108 measured requests per arm; post-run counters cover 118 requests per arm and are not measured-only.

| Arm | Requests | Prompt tokens | Generation tokens | Engine e2e sum | Engine e2e mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 118 | 4266 | 17600 | 85.941 s | 0.728 s |
| speculative | 118 | 4266 | 17600 | 76.576 s | 0.649 s |

The speculative engine created **9022** draft tokens across **2257** drafts and accepted **2815** draft tokens. The derived accepted-draft-token ratio was **31.20%**. Accepted tokens by draft position: `[1131, 721, 539, 424]`.

## 13. Limitations

- Both arms were co-resident on one GPU, so shared-resource interference can affect paired latency.
- No second-GPU or hardware-role crossover was available.
- The corpus used three measured repeats per prompt at concurrency one; it does not establish saturation throughput, queueing behavior, or p99 latency.
- All 118 engine-observed requests per arm ended at the configured maximum length, so stop-sequence behavior was not exercised.
- The speculative arm used ngram prompt lookup on one small model and one speculative-token setting; results do not generalize to draft-model speculation.
- Engine counters combine 10 warmup and 108 measured requests per arm and therefore cannot attribute acceptance to measured requests alone.
- Completion-token and output-character counts are length proxies, not an output-distribution equivalence test.
- No power, energy, or continuous GPU-utilization trace was captured, and unrelated desktop processes also occupied the GPU.
- The measurements are client-observed and cannot establish token acceptance, output-distribution equivalence, GPU energy, or isolated engine decode time.
- Concurrency-one results do not establish saturation throughput, queueing behavior, p99 latency, or production capacity.
- Bootstrap intervals describe sampling uncertainty in the captured pairs; they do not remove hardware, thermal, model, or deployment confounding.
- Engine usage coverage was 216/216 successful requests.

## 14. Reproduction commands

### baseline server

```bash
docker run -d --name spec-autopsy-baseline --runtime nvidia --gpus all --ipc=host -p 127.0.0.1:8000:8000 -v /home/senku/.cache/huggingface:/root/.cache/huggingface -e VLLM_USE_V2_MODEL_RUNNER=0 vllm/vllm-openai@sha256:fc56161ee42a011aeee78b65d0a81b6683c7d04402fd40503d14d4d6c98f07cb Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --tokenizer-revision c1899de289a04d12100db370d81485cdf75e47ca --served-model-name Qwen/Qwen3-0.6B --dtype float16 --max-model-len 2048 --gpu-memory-utilization 0.35 --enforce-eager --no-async-scheduling --generation-config vllm --seed 42
```

### speculative server

```bash
docker run -d --name spec-autopsy-speculative --runtime nvidia --gpus all --ipc=host -p 127.0.0.1:8001:8000 -v /home/senku/.cache/huggingface:/root/.cache/huggingface -e VLLM_USE_V2_MODEL_RUNNER=0 vllm/vllm-openai@sha256:fc56161ee42a011aeee78b65d0a81b6683c7d04402fd40503d14d4d6c98f07cb Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --tokenizer-revision c1899de289a04d12100db370d81485cdf75e47ca --served-model-name Qwen/Qwen3-0.6B --dtype float16 --max-model-len 2048 --gpu-memory-utilization 0.35 --enforce-eager --no-async-scheduling --generation-config vllm --seed 42 --speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}'
```

### proxy

```bash
env SPEC_PROXY_BIND_ADDR=127.0.0.1:3001 SPEC_PROXY_BASELINE_URL=http://127.0.0.1:8000 SPEC_PROXY_SPECULATIVE_URL=http://127.0.0.1:8001 SPEC_PROXY_DEFAULT_MODE=speculative RUST_LOG=speculative_inference_proxy=info target/release/speculative-inference-proxy
```

### benchmark

```bash
python3 experiments/run_corpus.py --prompts experiments/prompts.jsonl --bench target/release/spec-proxy-bench --url http://127.0.0.1:3001 --model Qwen/Qwen3-0.6B --requests 3 --warmup 10 --max-tokens 128 --seed 42 --run-id speculation-autopsy-01 --output results/speculation-autopsy-01/raw-samples.jsonl
```

### analysis

```bash
python3 experiments/analyze.py --input results/speculation-autopsy-01/raw-samples.jsonl --manifest results/speculation-autopsy-01/manifest.json --output-dir results/speculation-autopsy-01 --bootstrap-iterations 10000 --seed 42
```


## 15. Follow-up questions

- Does the direction persist across a second run and a hardware-role crossover?
- Which prompt or output features correlate with draft acceptance and verification efficiency?
- How do latency and cost change across speculative-token counts and draft models?
- What changes at realistic concurrency under a separately designed open-loop workload?
- Do output-equivalence checks reveal any serving-configuration mismatch between arms?
