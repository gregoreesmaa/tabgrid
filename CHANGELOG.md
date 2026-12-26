# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-26

### Added

- **Protocol (`@tabgrid/protocol`):** Shared TypeScript protocol types, strict request/payload validators, capability requirements, and `scoreWorkerFit` scheduling matcher.
- **Coordinator (`@tabgrid/coordinator`):**
  - Zero-native-dependency Node.js 24 server using built-in `node:sqlite` in WAL mode with `BEGIN IMMEDIATE` lease transactions, token verification, retries, per-task timeouts, and background expiration reaping.
  - HTTP REST API, Server-Sent Events (SSE) live broker, static asset server with HTTP `Range` and `ETag` support, optional `--auth-token` bearer auth, dual HTTP + native HTTPS (`--tls-cert`, `--tls-key`, `--https-port`), and lifecycle routes (`GET /api/version`, `DELETE /api/jobs/:id`, `POST /api/jobs/prune`, `POST /api/workers/reload`, `DELETE /api/workers/:id`, `POST /api/workers/prune`).
  - AI-first `--json` CLI (`serve`, `join`/`subscribe`, `nodes`, `telemetry`, `errors`, `metrics`, `history`, `reload`, `enqueue`, `train`, `jobs`, `status`, `wait`, `results`, `cancel`, `delete`, `prune`) and zero-clone terminal join endpoints (`/join.sh`, `/join.ps1`, `/join.mjs`) with exit-`75` self-update, crash auto-recovery, and Cloudflare Access service-token headers (`CF_ACCESS_CLIENT_ID`, `CF_ACCESS_CLIENT_SECRET`).
  - Headless Node.js CLI worker (`tabgrid join`) with `workerVersion` reporting, native NVIDIA CUDA (`nvidia-smi`), Apple Silicon (`metal`/`mps`/unified memory), and Python ML (`pytorch`/`mlx`) probing, opt-in trusted `command` executor (`CommandExecutor` + `CommandProvenance`, `--allow-trusted-commands`, `--allow-cmd`), `--gpu-concurrency` / `gpuConcurrency` lane mutual exclusion, and `allowGpu` task claim filtering.
- **Browser Volunteer Engine (`@tabgrid/engine`):**
  - Built-in pluggable executors for `webgpu-compute`, `wasm-kernel`, `js-module` (including ONNX/WebGPU browser workloads), and `builtin-demo` (`prime-sieve`, `matmul`, `mandelbrot-tile`).
  - OPFS SHA-256 verified asset cache with automatic in-memory fallback, hardware/WebGPU/WebNN probing, startup CPU/GPU GFLOPS micro-benchmarks, Screen Wake Lock support, and disconnect-cease with exponential-backoff auto-resubscribe.
- **Progressive-Disclosure WebUI (`@tabgrid/ui`):**
  - Built with SolidJS, Vite 8, and Tailwind CSS v4 featuring a serene **Subscribe to Tasks** centerpiece, collapsible **Device Hardware**, **Join via Terminal**, and **Activity Log** drawers, live fleet/jobs/history/metrics views, and `Cmd+K` / `Ctrl+K` command palette.
  - Zero-navigation soft reload triggered by coordinator reload broadcasts without dropping browser tab state.
- **Checkpointing, Telemetry & Diagnostics:**
  - Lease-authenticated, monotonic task checkpointing (`ctx.saveCheckpoint` -> `POST /api/tasks/:id/checkpoint`) so reaped or interrupted tasks resume from `ctx.checkpoint`.
  - Continuous worker telemetry streaming (RTT, CPU load, heap MB, active/max lanes, throughput, battery, and goal ETA) plus unified client diagnostics (`POST /api/diagnostics`, `tabgrid errors`).
- **Container & Examples:** Multi-stage `Dockerfile` (`node:24-alpine`), `docker-compose.yml`, and decoupled `examples/omr-batch` workload reference.

[Unreleased]: https://github.com/gregoreesmaa/tabgrid/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/gregoreesmaa/tabgrid/releases/tag/v0.1.0
