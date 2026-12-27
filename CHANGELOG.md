# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-27

### Added

- **Zero-Ceremony `tabgrid run` & Dry-Run `tabgrid plan` CLI (`@tabgrid/coordinator`):**
  - Added `tabgrid run <entrypoint>` supporting `.py`, `.mjs`/`.js`, `.onnx`, and `.wasm` entrypoints with automatic local CAS asset hashing/upload, `--shards auto|N` sizing, `--profile`, `--asset`, `--env`, `--cwd`, `--tag`/`--tags`, `--owner`, `--dry-run-plan`, and `--wait`.
  - Added `tabgrid plan <file|->` to run the coordinator's fleet makespan simulation before submitting a job.
- **Workload Profiles & Multi-Backend `TaskVariant[]` Materialization (`@tabgrid/protocol`, `@tabgrid/coordinator`):**
  - Added `WorkloadProfile` (`auto`, `cpu-light`, `cpu-heavy`, `gpu-infer`, `gpu-train`, `onnx-web`, `wasm-cpu`, `python-ml`) and `expandWorkloadProfile` with automatic `minAssetBudgetMb` derivation.
  - Added `TaskVariant[]` (`TaskSpec.variants` / `JobSpec.defaultVariants`), `SchedulingHints`, and `selectBestTaskVariant` scoring with `speedMultiplier` weighting, plus immutable `base_executor` / `base_entrypoint` / `base_payload_json` / `base_assets_json` columns in SQLite so retries and lease expirations safely re-evaluate variants for subsequent workers.
- **HEFT/Min-Min Auto-Scheduler, Straggler-Hold Guard, & EWMA Learning (`@tabgrid/protocol`, `@tabgrid/coordinator`):**
  - Added `worker_throughput_stats` table and per-`(worker_id, executor, profile)` EWMA duration/failure tracking (`EWMA_ALPHA = 0.25`) updated on task completion/failure and bounded to 128 entries per worker.
  - Added `shouldHoldForFasterWorker` straggler-hold protection with bounded starvation guards (`maxHoldCapMs = 60_000`, `maxHoldFractionOfEta = 0.5`) and `simulateJobMakespan` (`O(W * C)` task-class-memoized Pass A FIFO vs Pass B HEFT/Min-Min planner).
  - Added `POST /api/scheduler/plan` and `GET /api/scheduler/stats` coordinator HTTP endpoints.
- **Asset Cache Affinity (`@tabgrid/engine`, `@tabgrid/coordinator`, `@tabgrid/protocol`):**
  - Added `capabilities.cachedAssetHashes` reporting from both browser `OpfsAssetCache` and CLI `DiskAssetCache` (up to 64 MRU SHA-256 hex prefixes) and `computeAssetCacheAffinityBonus` (`[0, 120]` score boost).
- **MCP Planner Tool & WebUI Badges (`@tabgrid/mcp`, `@tabgrid/ui`):**
  - Added `tabgrid_plan_job` to `@tabgrid/mcp` backed by `POST /api/scheduler/plan`.
  - Added `job-profile-badge`, `task-variant-badge` (`variant: <id>`), and `worker-cache-badge` (`<N> cached`) pills across `JobsPanel` and `FleetPanel`.

## [0.2.0] - 2026-12-27

### Added

- **Generic Job DAGs (`dependsOn`):**
  - Added `JobSpec.dependsOn` and `JobRecord.dependsOn` with cycle/self-reference and unknown-upstream validation in `@tabgrid/protocol` and `GridStore`.
  - Downstream jobs remain blocked from task claiming until all upstream jobs reach `completed`, and automatically cascade-cancel if any upstream dependency fails or is cancelled.
- **Content-Addressed Asset Store (CAS) & Binary Task Artifacts:**
  - Added streaming `POST /api/assets` (atomic `.tmp` write + SHA-256 deduplication, `256 MiB` default cap) and immutable `GET`/`HEAD /api/assets/cas/:sha256` with `ETag` and `X-TabGrid-Sha256`.
  - Added binary task output artifact routes (`POST /api/tasks/:id/artifacts`, `GET /api/tasks/:id/artifacts`, and `GET`/`HEAD /api/tasks/:id/artifacts/:name`, `128 MiB` default cap) backed by traversal-safe naming and active-content sandboxing.
- **AI-First CLI & Headless Worker Upgrades:**
  - Added `tabgrid fleet [--json]`, `tabgrid workers prune [--older-than <dur>]`, `tabgrid logs <jobId|taskId> [--task] [--tail]`, `tabgrid status --logs`, `tabgrid reload [--when-idle] [--hard]`, and `--owner <agentId>` on `enqueue` / `train`.
  - Added persistent per-name CLI worker IDs (`~/.tabgrid/worker-id-<safeName>.json`) with opt-out via `--ephemeral-id` (`TABGRID_EPHEMERAL_ID=1`).
  - Added `TABGRID_RESULT_DIR` injection for `command` tasks, automatically ingesting `result.json` into `structuredResult`.
  - Added `python-ml` environment auto-discovery (`TABGRID_PYTHON`, `~/.tabgrid-venv`, `python3`, `python`), probing `torch` (CUDA/MPS), `mlx`, and `onnxruntime`, populating `capabilities.python`, and propagating `TABGRID_PYTHON` into command tasks.
- **Browser Runtime Resilience (`@tabgrid/engine`):**
  - Added `DedicatedWorker` execution bridge (`executionContext: "main-thread" | "dedicated-worker" | "auto"`) with host RPC (`fetchAsset`, `saveCheckpoint`, `ort.*`) and worker-local ORT session caching.
  - Added bounded LRU `OnnxSessionCache` (`maxSessions = 2` default) with in-flight deduplication and lease-safe release, plus FIFO `GpuExclusiveLock` (`requirements.gpuExclusive` / `payload.gpuExclusive`).
  - Added automatic WebGPU failure quarantine (`applyWebgpuQuarantine` on `adapter-null` or repeated `device.lost` within 60s) and unplugged low-battery auto-pause/auto-resume (`DEFAULT_LOW_BATTERY_PAUSE_PCT = 20`).
- **Model Context Protocol Server (`@tabgrid/mcp`):**
  - Added zero-dependency JSON-RPC 2.0 stdio MCP server (`tabgrid-mcp`) exposing `tabgrid_fleet_status`, `tabgrid_submit_job`, `tabgrid_job_status`, `tabgrid_job_results`, `tabgrid_worker_telemetry`, `tabgrid_cancel_task`, `tabgrid_drain_worker`, and `tabgrid_reload_workers`.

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

[Unreleased]: https://github.com/gregoreesmaa/tabgrid/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/gregoreesmaa/tabgrid/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/gregoreesmaa/tabgrid/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/gregoreesmaa/tabgrid/releases/tag/v0.1.0
