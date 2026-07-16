# ADR 0001: Keep speculative decoding inside the inference engine

- Status: accepted
- Date: 2026-07-16

## Context

The project's first concept placed draft generation, target verification, and rejection handling in an HTTP proxy. A standard OpenAI-compatible streaming response does not expose the complete draft and target distributions, tokenizer state, or batched forward-pass interface required to reproduce lossless speculative sampling. Racing text fragments from two SSE responses would be hedging, not speculative decoding, and could change model output.

vLLM already implements speculative methods inside the engine, where token IDs, logits, KV caches, and the target model are available. Its server exposes the resulting model through the same OpenAI-compatible API whether speculation is enabled or disabled.

## Decision

The Rust service is the experiment and deployment gateway:

1. Run one target-model vLLM instance without speculation as the baseline.
2. Run an otherwise equivalent vLLM instance with `--speculative-config`.
3. Route identical requests explicitly between them.
4. Preserve the response stream byte-for-byte while observing transport latency and time to the first non-empty generated-output SSE delta.
5. Export low-cardinality metrics and provide a benchmark client that interleaves both modes.

The inference engine owns token proposal, verification, acceptance, and repair.

## Consequences

- The proxy can make an apples-to-apples deployment comparison without pretending to implement model internals.
- Any speculative method supported by vLLM can sit behind the speculative route.
- Losslessness remains the engine's responsibility and must be validated against the chosen vLLM version and sampling configuration.
- The proxy cannot report draft acceptance rate unless the upstream exports it separately.
- Baseline and speculative instances must be configured consistently by the operator.

## References

- [vLLM speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/)
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
