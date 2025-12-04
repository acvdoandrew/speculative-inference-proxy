# Speculative Inference Proxy 🚀 🦀

> **Status:** 🚧 Active Development
> **Stack:** Rust (Axum), Python (vLLM), Tokio

A high-throughput inference gateway designed to accelerate LLM serving by optimizing **Time-To-First-Token (TTFT)**.

## ⚡ The Architecture
Implements **Speculative Decoding** logic at the infrastructure layer:
1.  **Draft Model:** A lightweight model (e.g., Llama-1B) generates a stream of candidate tokens.
2.  **Oracle Model:** A production model (e.g., Llama-70B) validates the candidates in parallel batches.
3.  **Rust Middleware:** Orchestrates the race condition, managing TCP streams and rejection logic to deliver 2-3x inference speedups.

## 🛠 Tech Stack
*   **Proxy:** Rust (`axum`, `reqwest`, `tokio`) for non-blocking I/O.
*   **Backend:** Python (`vLLM`) for model serving.
*   **Protocol:** Server-Sent Events (SSE) for real-time token streaming.

## 🎯 Goals
*   Benchmark Rust vs. Python middleware latency.
*   Implement "Token Repair" logic for rejected candidates.
*   Visualize TPS (Tokens Per Second) lift in real-time.
