# TabGrid Architecture

TabGrid is organized as five domain-agnostic workspace packages:

- `@tabgrid/protocol` – Shared TypeScript types, strict validators, and capability matching/scoring.
- `@tabgrid/coordinator` – Node 24 HTTP/HTTPS/SSE coordinator, SQLite WAL lease engine, CAS/artifact host, headless Node worker, and `tabgrid` CLI.
- `@tabgrid/engine` – Browser/worker runtime: hardware probe, GFLOPS micro-benchmarks, OPFS asset cache, Wake Lock wrapper, `GpuExclusiveLock`, `OnnxSessionCache`, `DedicatedWorker` bridge, telemetry, executors, and `VolunteerNode` scheduler.
- `@tabgrid/mcp` – Lightweight Model Context Protocol (MCP) JSON-RPC 2.0 stdio server (`tabgrid-mcp`) wrapping the coordinator REST API.
- `@tabgrid/ui` – Progressive-disclosure SolidJS WebUI built with Vite 8 (Rolldown + Oxc + Lightning CSS) and Tailwind CSS v4 (`@tailwindcss/vite`, Oxide engine).

No application-specific logic belongs inside `packages/`. External domains plug in through `executor: "js-module"`, `wasm-kernel`, `webgpu-compute`, `onnx-runtime`, or opt-in `command` payloads and generic assets.

---

## 1. Protocol & Validation (`@tabgrid/protocol`)

All coordinator endpoints validate inputs through pure validator functions returning `ValidationResult<T>`:

- `validateJobSpec` – Validates job metadata, `owner`, `dependsOn` (non-empty upstream job IDs, bounded length `MAX_JOB_DEPENDS_ON`, self-reference rejection), `defaultRequirements`, `defaultAssets`, `defaultScheduling`, `defaultVariants`, and each `TaskSpec` (`executor`, `payload`, optional `entrypoint`, `assets`, `requirements` including `requireCommand`, `requireNativeGpu`, `gpuExclusive`, `allowSoftwareWebGpu`, and `minAssetBudgetMb`, `scheduling`, `variants`, `priority`, `maxAttempts`, `timeoutMs`).
- `validateCapabilities` – Validates a worker's `DeviceCapabilities` snapshot (`webgpu`, `shaderF16`, `maxBufferSize`, `wasmSimd`, `cores`, `memoryGb`, `opfs`, `wakeLock`, `platform`, `gpuVendor`, `gpuRenderer`, optional `npu`, `npuBackend`, `diskQuotaBytes`, `diskAvailableBytes`, `cpuGflops`, `gpuGflops`, `nativeGpuBackends`, `mlFrameworks`, `unifiedMemoryMb`, `commandExec`, `workerVersion`, `maxAssetBytes`, `python`, `cachedAssetHashes`, `tags`).
- `validateTaskSubmission` / `validateTaskFailure` / `validateProgressUpdate` – Validates lease-authenticated worker reports.
- `validateRunnerTelemetry` / `validateTaskGoalTelemetry` / `validateCheckpointSubmission` – Validates periodic runner performance samples, structured goal-completion progress, and monotonic task checkpoint payloads.
- `validateWorkerReloadRequest` – Validates optional target `workerId` and `reason` for remote client reload requests.

When a job is created, `defaultAssets` are merged with per-task `assets` (per-task overrides matching `id`), and `defaultRequirements` are merged with per-task `requirements` (with tag lists deduplicated case-insensitively).

---

## 2. Capability Matching, `scoreWorkerFit`, & GPU Lane Mutual Exclusion

Matching happens in two phases inside `packages/protocol/src/matcher.ts`:

1. **Hard eligibility (`matchesRequirements` + `scoreCoordinatorWorkerFit`)** – Rejects a worker (`score = -1`) if any requirement fails:
   - Boolean flags: `webgpu`, `shaderF16`, `wasmSimd`, `npu`, plus coordinator-level `requireCommand` (requires `caps.commandExec === true`) and `requireNativeGpu` (requires non-empty `caps.nativeGpuBackends`)
   - Numeric floors: `minCores`, `minMemoryGb`, `minBufferBytes`, `minDiskBytes` (against `diskAvailableBytes`), `minCpuGflops`, `minGpuGflops`
   - Case-insensitive trimmed tag membership (`tags`)
2. **Fit scoring (`scoreWorkerFit` + `scoreCoordinatorWorkerFit`)** – Assigns a higher-is-better score starting at `100`:
   - General headroom: `min(cores, 64) * 2` + `min(memoryGb, 128) * 1.5`
   - WASM SIMD: `+25` if requested, else `+8`
   - GPU-requiring tasks (`webgpu`, `shaderF16`, `minBufferBytes > 0`, or `minGpuGflops > 0`): `+60` for `webgpu`, `+40` (`+15` unrequested) for `shaderF16`, up to `+40` logarithmic bonus based on `maxBufferSize` in MiB, and up to `+40` logarithmic bonus for `gpuGflops`
   - Non-GPU tasks: mild scarcity penalty (`-10` for `webgpu`, `-5` for `shaderF16`) so scarce GPU tabs stay available for GPU jobs
   - Reliability & native capability bonuses: `+6` for OPFS, `+4` for Wake Lock, `+10` per required tag, `+25` for `requireCommand` match, and `+25` for `requireNativeGpu` match

### Auto-Scheduling: `WorkloadProfile`, Multi-Backend `TaskVariant`, Cache Affinity, & Straggler-Hold

Beyond static `scoreWorkerFit`, `@tabgrid/protocol` (`matcher.ts` and `scheduler_heuristics.ts`) and `GridStore` implement adaptive heterogeneous fleet scheduling:

- **`WorkloadProfile` Expansion (`expandWorkloadProfile`):** Expands 8 high-level profiles (`auto`, `cpu-light`, `cpu-heavy`, `gpu-infer`, `gpu-train`, `onnx-web`, `wasm-cpu`, `python-ml`) into default `TaskRequirements`, `preferredExecutors`, `ComputeClassWeights`, and `preferNative`/`preferGpu` flags, plus automatic `minAssetBudgetMb` derivation from `assets[].sizeBytes` without overriding explicit caller requirements.
- **Multi-Backend `TaskVariant[]` & Immutable `base_*` Retry Safety:** Tasks (or `JobSpec.defaultVariants`) can supply multiple execution `variants` (e.g., `webgpu-compute`, `onnx-runtime`, `wasm-kernel`, or `command` implementations with per-variant `speedMultiplier`, `assets`, `requirements`, and `scheduling` hints). During `claimTask`, `selectBestTaskVariant` scores all eligible variants for the claiming worker and materializes the winning variant onto `tasks` (`executor`, `entrypoint`, `payload_json`, `assets_json`, `selected_variant_id`). Original task fields are preserved immutably in `base_executor`, `base_entrypoint`, `base_payload_json`, and `base_assets_json`; on retryable failure, lease expiration, or manual retry, `GridStore` restores `tasks` from `base_*` and clears `selected_variant_id` so subsequent workers re-evaluate all variants cleanly.
- **`cachedAssetHashes` Affinity (`computeAssetCacheAffinityBonus`):** Browser workers (`OpfsAssetCache.listCachedAssetHashes`) and CLI workers (`DiskAssetCache` + OPFS fallback) advertise up to `64` MRU SHA-256 hex prefixes (`8`–`64` chars) via `capabilities.cachedAssetHashes` on registration and heartbeats. When `preferCachedAssets !== false`, matching declared `asset.sha256` entries award a bounded `[0, 120]` score bonus (scaled by `cacheAffinityWeight`), steering tasks toward warm caches.
- **EWMA Throughput Learning (`worker_throughput_stats`):** `GridStore` records per-`(worker_id, executor, profile)` exponential weighted moving averages (`ewma_duration_ms`, `sample_count`, `fail_ewma` with `EWMA_ALPHA = 0.25`, keyed by `ewmaStatsKey` / `taskProfileKey`, bounded to `128` rows per worker) on task completion and failure, exposed via `GET /api/scheduler/stats`.
- **HEFT/Min-Min Straggler-Hold Guard & Makespan Planner (`scheduler_heuristics.ts`):**
  - During `claimTask`, `shouldHoldForFasterWorker` compares the claiming worker's ETA (`estimateTaskDurationMs`, backed by `worker_throughput_stats` EWMA or hardware/GFLOPS heuristics) against faster active peers' parallel queue-drain time (`solveParallelDrainTimeMs`). If `myEtaMs > fastDrainTimeMs * 1.2` (`DEFAULT_STRAGGLER_FACTOR`), the coordinator withholds the task unless `heldSinceMs` reaches the starvation guard (`min(60_000 ms, myEtaMs * 0.5)`), faster workers are busy beyond `maxHoldMs`, `allowStragglerHold === false`, or the job has active downstream DAG dependents.
  - `simulateJobMakespan` runs an `O(W * C)` task-class-memoized discrete-event simulation comparing Pass A (greedy FIFO) against Pass B (HEFT/Min-Min with straggler holding and starvation guard), backing `POST /api/scheduler/plan`, `tabgrid plan`, `tabgrid run --dry-run-plan`, and `tabgrid_plan_job`.

### Claim Scheduling & `allowGpu` / `gpuConcurrency`

During `POST /api/workers/:id/claim`, the coordinator scans pending tasks ordered by `priority DESC, created_at ASC, seq ASC`, evaluates eligible tasks in the highest matching priority tier, and leases the task with the best `scoreCoordinatorWorkerFit` score.

To prevent GPU memory contention on multi-lane workers (for example, `--concurrency 4 --gpu-concurrency 1`), `VolunteerNode` tracks active GPU lanes separately from total concurrency lanes:

- When active GPU tasks reach `gpuConcurrency` (or `gpuConcurrency === 0`), the worker passes `allowGpu: false` in the `POST /api/workers/:id/claim` body.
- The coordinator's `claimTask` checks `isCoordinatorGpuTask` (combining `isGpuTask` from `@tabgrid/protocol` with coordinator native-GPU checks) and skips GPU tasks when `allowGpu: false` – specifically tasks with `executor === 'webgpu-compute'`, `requirements.webgpu === true`, `requirements.shaderF16 === true`, `requirements.requireNativeGpu === true`, or any GPU tag (`cuda`, `local-gpu`, `nvidia`, `gpu`, `mps`, `mlx`, `metal`, `rocm`, `directml`, `vulkan`) – leasing only non-GPU tasks to the remaining lanes.

---

## 3. SQLite WAL Storage & Lease State Machine

`packages/coordinator/src/db.ts` uses Node 24's built-in `node:sqlite` (`DatabaseSync`) with:

- `PRAGMA journal_mode = WAL;`
- `PRAGMA foreign_keys = ON;`
- `PRAGMA busy_timeout = 5000;`

Normalized tables store durable state: `jobs` (including `owner`, `depends_on_json`, `default_scheduling_json`, and `default_variants_json`), `workers` (including latest `telemetry_json` and `goal_json`), `tasks` (including `base_executor`, `base_entrypoint`, `base_payload_json`, `base_assets_json`, `scheduling_json`, `variants_json`, `selected_variant_id`, `checkpoint_json`, `goal_json`, and `resumed_from_checkpoint`), `task_executions`, `worker_telemetry` (indexed by `(worker_id, sampled_at DESC)`), `worker_throughput_stats` (keyed by `(worker_id, executor, profile)`), and `diagnostic_events` (indexed by `timestamp DESC` and `(category, timestamp DESC)`). `initSchema` also applies idempotent migrations to include `'command'` in legacy `executor` `CHECK` constraints without data loss.

Every mutation in `GridStore` runs inside an explicit `BEGIN IMMEDIATE` / `COMMIT` transaction (with rollback on error). Server-Sent Events are emitted **only after** the transaction commits.

### Generic Job DAGs (`dependsOn`)

Jobs can declare upstream dependencies via `JobSpec.dependsOn`:

- **Creation & Validation:** `GridStore.createJobWithEvents` rejects unknown upstream job IDs and self-references (`ValidationError`). If any declared upstream job is already `failed` or `cancelled`, the new job is created directly in `cancelled` status with all tasks cancelled.
- **Claim Gating:** `claimTask` checks `isJobDependenciesSatisfied(depends_on_json)` before leasing any task – tasks belonging to a job with incomplete upstream dependencies stay `pending` until every upstream job reaches `completed`.
- **Cascade Cancellation:** When an upstream job transitions to `failed` or `cancelled` (via failure, cancel, or force-delete), `cascadeCancelDependents` traverses downstream dependents via BFS, cancels their `pending` and `leased` tasks (`Upstream dependency <id> <status>`), releases active workers, and emits `task.cancelled` / `job.updated` SSE events.

### Constant Runner Telemetry

Workers report live telemetry on heartbeats (`RTT`, `CPU%`, JS/Node heap usage, active/max lanes, rolling `tasksPerMin`, `avgTaskMs`, `p95TaskMs`, `connectionState`, and optional battery status) alongside structured goal-completion progress (`unitsDone`, `unitsTotal`, `unitLabel`, `unitsPerSec`, `etaMs`, `stage`, `message`).

- Coordinator persists time-series samples into `worker_telemetry` and mirrors the latest snapshot onto `workers` / `tasks`.
- Broadcasts committed `worker.telemetry` events over SSE.
- Queryable via `GET /api/workers/:id/telemetry` (optional `since` and `limit`) and `tabgrid telemetry <workerId>`.

### Task Checkpointing

Long-running executors persist resumable progress via `ctx.saveCheckpoint(state, opts?)` and restore it on subsequent attempts via `ctx.checkpoint`:

- `POST /api/tasks/:id/checkpoint` validates `(task.status === 'leased', task.workerId, task.leaseToken)` and enforces a strictly monotonic `seq` number (HTTP `409` on stale `seq`, invalid lease, or non-leased task).
- Commits atomically into `tasks.checkpoint_json`, renews the lease expiration, and emits `task.checkpointed` over SSE.
- Checkpoints are **preserved across dropped, offline, or reaped runners**; the next worker claiming the requeued task receives `task.checkpoint` with `resumedFromCheckpoint: true`.

### Disconnect-Cease & Auto-Resubscribe

`VolunteerNode` schedulers track `WorkerStatus` including `'reconnecting'` (`connectionState: 'connected' | 'reconnecting' | 'disconnected'`):

- On network loss (`maxMissedHeartbeats` consecutive failures, claim network error, or browser `window` `offline` event), the node immediately transitions to `'reconnecting'` and aborts every active lane via `AbortController` (`reason = 'connection-lost'`) **without** calling `failTask`, allowing the coordinator to reap the lease cleanly while keeping the latest checkpoint intact.
- Reconnect probes `GET /api/health` using exponential backoff (`reconnectBaseMs` to `reconnectMaxMs`, default `1_000 ms` to `15_000 ms`), waking immediately on browser `window` `online`.
- Once healthy, the node re-registers with its previous worker ID, restarts SSE/heartbeats, and passes `preferredTaskId` on its first `claimTask` request to resume the interrupted task if still pending.

### Lifecycle Maintenance: `DELETE`, `prune`, & `GET /api/version`

- **`DELETE /api/jobs/:id[?force=1]`** – Removes a terminal job (`completed`, `failed`, or `cancelled`) and its tasks atomically (returns `409` for active jobs unless `?force=1` or `?force=true` is passed to cancel active tasks and delete the job).
- **`POST /api/jobs/prune`** – Deletes terminal jobs (`completed`, `failed`, or `cancelled`), optionally filtered by `olderThanMs` and `statuses`, returning `{ ok, deletedCount, deletedJobIds }`.
- **`DELETE /api/workers/:id[?force=1]`** – Deletes an `offline` worker permanently (`{ ok: true, workerId }`), returning `404` if unknown or `409` if still `online`/`busy` unless `?force=1` (`?force=true`) is passed to release leased tasks and delete atomically.
- **`POST /api/workers/prune`** – Deletes `offline` workers matching `{ olderThanMs?: number }` (`lastHeartbeatAt <= now - olderThanMs`, defaulting to `0` when omitted), returning `{ ok: true, deletedCount, deletedWorkerIds }`.
- **`GET /api/version`** – Lightweight endpoint returning `{ version, buildVersion, protocolVersion, nodeVersion }` for health monitors, deployment checks, and automation.

### CLI Exit-`75` Self-Update & Crash Auto-Recovery

Terminal workers (`node_worker.ts`) report a code-hash `workerVersion` (`cli-<8hex>`) and track the coordinator's `buildVersion` across SSE `snapshot` frames and `GET /api/version` probes on reconnect:

- When a `worker.reload` SSE event targets the worker (or all workers) or a coordinator `buildVersion` mismatch is detected, the CLI worker drains active tasks and exits with code `75` (`TABGRID_RESTART_EXIT_CODE`).
- The `/join.sh` and `/join.ps1` wrapper scripts catch exit `75`, immediately re-fetch a cache-busted `/join.mjs?t=<ts>`, and restart after `1 s`.
- On unexpected non-`0` / non-`75` crashes (excluding `130`/`143` in `/join.sh`), the wrapper sleeps with exponential backoff (`2 s` doubling up to `30 s`) and re-fetches `/join.mjs` to auto-recover.

### Unified Client Diagnostics & Errors

Browser UI, engine, executor, and CLI clients forward structured error/diagnostic reports to `POST /api/diagnostics`, and coordinator HTTP `5xx` responses record `source: "coordinator"` events automatically. Operators and AI agents inspect recent diagnostics via `GET /api/diagnostics` or `tabgrid errors`.

### Task State Machine

```text
                      claimTask()
   +----------+  (attempts < max_attempts)  +----------+
   | pending  | --------------------------> |  leased  |
   +----------+                             +----+-----+
     ^      |                                 |  |  |
     |      | cancelJob()         completeTask() |  | failTask() (non-retryable
     |      v                                 v  |  |  or attempts >= max_attempts)
     |  +-----------+               +-----------+ |  v
     |  | cancelled |               | completed | | +--------+
     |  +-----------+               +-----------+ | | failed |
     |                                            | +--------+
     +--------------------------------------------+
         reapExpired() / worker offline /
         retryable failTask() (attempts < max_attempts)
```

### Lease & Heartbeat Defaults

- Default lease duration: `min(60_000 ms, task.timeoutMs)`
- Suggested heartbeat interval: clamped to `[50 ms, 15_000 ms]` at roughly `leaseDurationMs / 3`
- Worker offline threshold: `90_000 ms` since last heartbeat
- Stale offline worker auto-prune retention (`staleOfflineWorkerRetentionMs`): `24h` (`86_400_000 ms`) by default – periodic reaping automatically deletes `offline` workers whose last heartbeat is older than this window
- Background reaper interval: `5_000 ms` (configurable via `--reaper-interval-ms` or `TABGRID_REAPER_INTERVAL_MS`)
- Completion, checkpoint, and failure calls verify `(task.status === 'leased', task.workerId, task.leaseToken)`, returning HTTP `409` on stale or mismatched leases.

Job status is recomputed atomically from its task counts: `pending`, `running`, `completed`, `failed`, or `cancelled`.

---

## 4. SSE Live Updates

`SseBroker` (`packages/coordinator/src/sse.ts`) serves `GET /api/events` as `text/event-stream`:

1. Immediately writes an initial `event: snapshot` frame containing the full sanitized `ClusterSnapshot` (`stats`, `workers`, `jobs`, `recentTasks`, `buildVersion`, optional `httpsUrl`).
2. Broadcasts committed lifecycle events: `worker.registered`, `worker.updated`, `worker.offline`, `worker.telemetry`, `worker.reload`, `job.created`, `job.updated`, `task.leased`, `task.progress`, `task.checkpointed`, `task.completed`, `task.failed`, `task.requeued`, `task.cancelled`.
3. Sends `: ping` keepalive comments every `15 s` by default and enforces backpressure (`maxClients = 256`, `maxBufferedBytes = 2 MiB`).

See [docs/protocol.md](docs/protocol.md) for exact event payloads and wire framing.

---

## 5. OPFS Cache, Content-Addressed Asset Store, & Binary Task Artifacts

### Browser OPFS Asset Cache

`OpfsAssetCache` (`packages/engine/src/opfs_cache.ts`) backs `ctx.fetchAsset(assetOrId)`:

- Resolves the cache key from `asset.cacheKey || asset.id || asset.url`.
- Maps logical keys to collision-resistant OPFS filenames using sanitization plus a deterministic two-lane FNV-1a hex suffix.
- On cache hit, returns a cloned `ArrayBuffer`; if `asset.sha256` is specified, verifies the digest via `crypto.subtle.digest('SHA-256', ...)` and evicts/re-fetches if corrupted.
- On cache miss, streams the HTTP response with progress callbacks, validates `sha256` when supplied (aborting storage on mismatch), and persists the bytes to OPFS.
- Automatically falls back to an in-memory `Map` when OPFS is unavailable (Node CLI workers, restricted private browsing contexts, or quota errors).

### Content-Addressed Asset Store (CAS) & Cloud Data Plane

`storeContentAddressedAsset`, `CasAssetIndex`, and the chunked upload helpers (`packages/coordinator/src/assets.ts`) plus `AssetTokenService` (`packages/coordinator/src/asset_tokens.ts`) turn the coordinator into a high-throughput cloud data plane:

- **Single-Stream Upload (`POST /api/assets`):** Streams binary uploads through a SHA-256 hasher into `<assetsDir>/cas/.tmp-<uuid>` (default `256 MiB` cap), atomically renames to `<assetsDir>/cas/<sha256>`, and deduplicates hits (`201` / `200`).
- **Chunked Multipart Upload (`/api/assets/upload/init`, `PUT /api/assets/upload/:uploadId/:partNumber`, `POST .../complete`, `DELETE ...`):** Keeps individual HTTP bodies `<= 32 MiB` (safely under Cloudflare's `100 MiB` proxy limit), validates optional `X-Part-Sha256`, and assembles contiguous parts in O(1) RAM before atomic promotion to CAS.
- **Zero-Copy Local Registration (`POST /api/assets/register-local`):** Strict loopback-only endpoint recording immutable external file references (`local-ref`) in `<assetsDir>/cas-index.json` (serialized atomic writes) without copying multi-GB shards into `assets/cas/`. Pruning (`POST /api/assets/prune` and 60 s throttled reaper GC) removes expired index entries, expired CAS blobs, and abandoned uploads while never unlinking external user files.
- **Zero-CDN-Cache Headers:** All `/api/assets/*`, `/assets/*`, and `/api/tasks/:id/artifacts/:name` responses unconditionally send `Cache-Control: no-store, no-cache, must-revalidate, private, max-age=0`, `CDN-Cache-Control: no-store`, `Cloudflare-CDN-Cache-Control: no-store`, and `X-Robots-Tag: noindex, noai, noimageai`.
- **Scoped Per-Job HMAC Capability Tokens & `TGE1` Envelope Encryption:** `POST /api/assets/tokens` (strict loopback-only, rejecting proxied headers and `tgcap_v1.` tokens) mints short-lived `tgcap_v1.<base64url(json)>.<base64url(hmac)>` tokens granting read access only to declared `readSha256s` / `readPaths` and scoped multipart upload (`jobId`-locked). `AssetTokenService` persists the HMAC signing secret in a local ACL-protected file (`<dbDir>/secrets/asset_hmac.key`, supporting `[current, previous]` rotation checked in full without early exit) so in-flight cloud jobs survive coordinator restarts, while keeping `TGE1` AES-256-GCM envelope keys strictly ephemeral in RAM (never written to disk or SQLite).
- **SQLite CAS Spill & Incremental Auto-Vacuum (`db.ts`, `store.ts`):** Payloads `<= 32 KiB` remain inline in SQLite; any `task.result` or `checkpoint.state` `> 32 KiB` spills atomically into content-deduplicated `<assetsDir>/cas/<sha256>.json` with a compact `{ "__casRef": "<sha256>", "sizeBytes": N }` pointer hydrated transparently on reads (`getSnapshot()` skips disk reads). Fresh databases enable `PRAGMA auto_vacuum = INCREMENTAL` before WAL creation (`page_count === 0`), and the throttled reaper maintenance hook runs 14-day terminal job retention plus `PRAGMA incremental_vacuum(2000)` when idle.

### Binary Task Artifact Store

`storeTaskArtifact` and `listTaskArtifacts` (`packages/coordinator/src/assets.ts`) back per-task binary outputs (`artifactsDir`, defaulting to `<assetsDir>/artifacts`):

- `POST /api/tasks/:id/artifacts` streams uploads (up to `maxArtifactUploadBytes`, default `128 MiB`) to `<artifactsDir>/<safeTaskId>/<safeName>` after validating filenames with `sanitizeArtifactName` (rejecting path separators, `..`, null bytes, control characters, and reserved `.tmp-` prefixes).
- `GET /api/tasks/:id/artifacts` enumerates persisted task artifacts (`{ taskId, artifacts: [{ name, bytes, url }] }`).
- `GET|HEAD /api/tasks/:id/artifacts/:name` serves artifact bytes via `serveStaticFile` with `Cache-Control: no-cache` and `sandboxActiveContent: true`.

---

## 6. Executor Contracts

All executors implement `TaskExecutor` (`kind` and `execute(ctx: ExecutorContext)`):

```ts
interface ExecutorContext {
  task: TaskRecord;
  capabilities: DeviceCapabilities;
  fetchAsset: (assetOrId: AssetRef | string) => Promise<ArrayBuffer>;
  reportProgress: (progress: number, message?: string) => void;
  signal: AbortSignal;
  checkpoint?: TaskCheckpoint;
  saveCheckpoint?: (state: unknown, opts?: SaveCheckpointOptions) => Promise<void>;
  reportGoal?: (goal: ReportGoalInput) => void;
}
```

- **`js-module`** – Dynamically imports `task.entrypoint` and invokes `mod.run(payload, ctx)` or `mod.default(payload, ctx)`. `validateModuleUrl` restricts entrypoints to `http:`, `https:`, `blob:`, or relative URLs (rejecting control characters, protocol-relative `//` URLs, and disabling `data:` URLs unless explicitly opted in). Supports `payload.executionContext` (`'main-thread'`, `'dedicated-worker'`, or `'auto'`, which switches to a `DedicatedWorker` when `webgpu`, `gpuExclusive`, `npu`, `useDedicatedWorker`, or ONNX flags are present).
- **`wasm-kernel`** – Fetches the `.wasm` asset (`task.entrypoint` or `'wasm'`), instantiates it with `WebAssembly.instantiate`, and calls `payload.fn` (default `'run'`). Supports direct numeric calls and a WASI-free linear-memory JSON bridge (`memory`, `alloc`, `dealloc`).
- **`webgpu-compute`** – Compiles WGSL shaders, checks `getCompilationInfo()`, binds `@binding(0)` Float32 input and `@binding(1)` Float32 output storage buffers, dispatches `ceil(outputLength / workgroupSize)` workgroups, reads back results, and destroys temporary buffers cleanly.
- **`onnx-runtime`** – Runs ONNX models fetched via `modelAssetKey` or `modelUrl` using `onnxruntime-node` on terminal workers (supporting `coreml`, `cuda`, `tensorrt`, `directml`, and `cpu` execution providers) or WebGPU/WASM runtimes in browser modules, backed by `OnnxSessionCache`.
- **`command`** – Opt-in native CLI executor (`CommandExecutor`, enabled via `--allow-trusted-commands` / `TABGRID_ALLOW_TRUSTED_COMMANDS=1`) that spawns `CommandTaskPayload` processes with `shell: false`, enforces optional `allowedCommandPrefixes` (`--allow-cmd`) and blocked env overrides (`LD_PRELOAD`, `DYLD_INSERT_LIBRARIES`, `NODE_OPTIONS`), injects `TABGRID_PYTHON`, `TABGRID_ASSETS_DIR`, and `TABGRID_RESULT_DIR` (reading optional `$TABGRID_RESULT_DIR/result.json` into `structuredResult`), parses training progress/metrics into `reportProgress` / `reportGoal`, escalates `SIGTERM` to `SIGKILL`, hashes `verifyOutputs` files, and returns structured `CommandProvenance`.
- **`builtin-demo`** – Ships three deterministic workloads (`prime-sieve`, `matmul`, `mandelbrot-tile`) for fleet smoke testing.

Every task runs inside `runTaskWithTimeout`, guaranteeing worker lane release on timeout or abort even if an executor ignores `ctx.signal`.

### `DedicatedWorker` Bridge, Warm `OnnxSessionCache`, & `GpuExclusiveLock`

- **`DedicatedWorker` Isolation (`packages/engine/src/executors/worker_bridge.ts`):** When `JsModuleExecutor` launches a task in `dedicated-worker` or `auto` mode, `WorkerHostBridge` generates a self-contained ES module bootstrap worker (via `Blob` URL) that isolates JS/WASM/WebGPU execution off the main UI thread. Worker code accesses `ctx.fetchAsset`, `ctx.saveCheckpoint`, and host-backed `ctx.ort` (`ort.createSession`, `ort.run`, `ort.release`) over `postMessage` RPC, or uses a worker-local ORT LRU session cache when `ortUrl` is loaded directly in the worker. Falls back cleanly to main-thread execution when `globalThis.Worker` is unavailable.
- **Warm `OnnxSessionCache` (`packages/engine/src/executors/onnx.ts`):** Bounded LRU cache (`maxSessions = 2` default) keyed by `${normalizedModelSha256 || modelUrl}|${executionProviders.join(',')}`. Deduplicates concurrent `InferenceSession.create` loads via in-flight waiter tracking and defers `session.release()` on evicted sessions until active inference leases finish, avoiding repeated WebGPU shader compilation across shards.
- **`GpuExclusiveLock` (`packages/engine/src/gpu_lock.ts`):** Lightweight async FIFO mutex owned by `VolunteerNode`. Serializes startup GPU micro-benchmarks and any task declaring `requirements.gpuExclusive === true` or `payload.gpuExclusive === true` so concurrent worker lanes cannot oversubscribe WebGPU/MPS/CUDA memory.

### Safari / Browser WebGPU Failure Quarantine & Low-Battery Auto-Pause

- **WebGPU Quarantine (`packages/engine/src/scheduler.ts` & `capabilities.ts`):** `VolunteerNode.handleWebGpuTaskFailure` classifies runtime WebGPU failures via `classifyWebGpuFailure`. An `adapter-null` failure (`navigator.gpu.requestAdapter() returned null`) or `WEBGPU_DEVICE_LOST_THRESHOLD` unexpected `device.lost` events within a `60 s` window (`WEBGPU_DEVICE_LOST_WINDOW_MS`) immediately invokes `applyWebgpuQuarantine` (setting `webgpu: false`, `shaderF16: false`, `maxBufferSize: 0`, `gpuGflops: 0`) and sends an immediate capability heartbeat so poisoned Safari/browser tabs stop receiving WebGPU tasks while remaining available for CPU/WASM/JS work.
- **Low-Battery Auto-Pause (`packages/engine/src/scheduler.ts`):** `VolunteerNode` monitors host/browser battery readings (`navigator.getBattery()` or custom `getBattery` hook) against `pauseOnLowBatteryPct` (default `DEFAULT_LOW_BATTERY_PAUSE_PCT = 20%`). When running unplugged below threshold, the node transitions to `'paused'`, halts new task claims, releases Screen Wake Lock, and automatically resumes claiming once plugged in or charged back above threshold.

---

## 7. Security Model

TabGrid is designed for **trusted LAN / private-network compute grids** (home labs, offices, WireGuard, Tailscale). Understand each security boundary before deployment:

- **Optional Shared-Secret Authentication (`--auth-token` / `TABGRID_AUTH_TOKEN` / `TABGRID_TOKEN`):**
  - By default, the coordinator runs without authentication for frictionless trusted-LAN use. **Do not expose an unauthenticated coordinator directly to the public internet.**
  - Supplying `--auth-token <secret>` (or `TABGRID_AUTH_TOKEN` / `TABGRID_TOKEN`) enforces constant-time `Authorization: Bearer <secret>` verification on protected REST, SSE, and worker endpoints by hashing both the provided and expected tokens with **SHA-256** before `crypto.timingSafeEqual` (preventing token-length timing leaks), returning HTTP `401 Unauthorized` when missing or invalid. Always transmit bearer tokens over TLS.
- **Node CLI Full-Host-Privilege `js-module` & `command` Boundaries:**
  - In **browser tabs**, dynamically imported `js-module` entrypoints run inside the browser's page-origin sandbox (with access to origin storage, OPFS, WebGPU, and permitted network requests).
  - In **headless Node.js CLI workers (`tabgrid join`)**, dynamically imported `js-module` entrypoints and `command` processes execute directly on the host with **full host OS user privileges** (filesystem, environment variables, child processes, and network).
  - Remote `http:` / `https:` `js-module` execution on Node CLI workers is disabled by default and requires explicit opt-in via `--allow-remote-js-modules`.
  - Native `'command'` execution (`CommandExecutor`) is disabled by default (`commandExec: false`) and requires explicit opt-in via `--allow-trusted-commands`, with optional executable basename filtering via `--allow-cmd` (`allowedCommandPrefixes`) and blocked dangerous env overrides (`LD_PRELOAD`, `DYLD_INSERT_LIBRARIES`, `NODE_OPTIONS`). Treat every enqueued job payload, entrypoint URL, command payload, and static asset as trusted executable code.
  - CLI workers, `/join.sh`, and `/join.ps1` optionally read `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` to attach Cloudflare Access service-token headers on same-origin requests.
- **Safe CORS Default & Cross-Origin Isolation:**
  - CORS defaults to **same-origin** (no wildcard `Access-Control-Allow-Origin: *` emitted unless explicitly configured via `--cors-origin <origin>` or `TABGRID_CORS_ORIGIN`).
  - Cross-origin isolation (`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`) is opt-in via `--coop-coep` (or `TABGRID_COOP_COEP=1`) when `SharedArrayBuffer` is needed for multi-threaded WASM runtimes.
- **Reverse-Proxy Trust (`--trust-proxy`):**
  - `X-Forwarded-Proto` is ignored by default to prevent header spoofing on direct connections. Enable `--trust-proxy` (or `TABGRID_TRUST_PROXY=1`) only when the coordinator sits behind a trusted TLS-terminating reverse proxy.
- **Static Asset Sandboxing, Security Headers, & Traversal Protection:**
  - `/assets/*` and UI static serving resolve canonical paths and reject null bytes, backslashes, and `..` traversal (`400` / `403`), and apply active-content sandboxing headers (`Content-Security-Policy`, `X-Content-Type-Options: nosniff`) to user assets.
  - All `/api/*` routes (including `/api/events` SSE) and `/join.*` bootstrap routes (`/join.mjs`, `/join.sh`, `/join.ps1`) globally set `X-Frame-Options: DENY` and `X-Content-Type-Options: nosniff` (and UI HTML responses enforce `X-Frame-Options: DENY` and `Content-Security-Policy: frame-ancestors 'none'`).
- **Dual HTTP + Native HTTPS:**
  - Pass `--tls-cert <path> --tls-key <path>` (plus optional `--https-port`, default `8443`) to serve native TLS via `node:https` alongside HTTP. Remote LAN browsers require HTTPS to unlock **WebGPU**, **OPFS**, **Screen Wake Lock**, **WebNN**, and **`crypto.subtle`** SHA-256 verification.
- **Lease & Token Integrity:**
  - Public snapshots, task listings, and SSE events strip internal `leaseToken` / `activeLeaseToken` secrets. Workers cannot submit results, checkpoints, or failures for another worker's task without presenting the matching random `leaseToken` (`lse_<uuid>`).

See [SECURITY.md](SECURITY.md) for vulnerability reporting and [docs/deployment.md](docs/deployment.md) for hardened deployment guides.

---

## 8. WebUI & Frontend Stack (`@tabgrid/ui`)

The browser UI is built on a fast, zero-runtime-overhead toolchain:

- **SolidJS (`^1.9.7`)** – Fine-grained reactive UI without a virtual DOM (`vite-plugin-solid`).
- **Vite 8 (`^8.4.6`)** – Bundling, transforms, and CSS minification powered by **Rolldown**, **Oxc**, and **Lightning CSS** (`packages/ui/dist`, `assetsDir: '_ui'`).
- **Tailwind CSS v4 (`^4.3.5`)** – CSS-first `@theme` tokens (Obsidian dark defaults with `[data-theme="light"]` override via `@custom-variant light`) compiled via `@tailwindcss/vite` and the **Oxide** engine.
- **Vitest 5 (`^5.1.2`)** – Workspace test runner with `@vitest/coverage-v8` coverage reporting; UI tests run under `jsdom` with `@solidjs/testing-library`.

### Progressive-Disclosure Resource Provider Layout

- **Subscribe centerpiece (`VolunteerHero`)** – Displays a centered status ring/pill, a single primary **Subscribe to Tasks** action (`Pause` / `Drain & Stop` / `Resume` / `Force Stop` by lifecycle state), and a 1-line hardware or active-throughput summary.
- **Direct LAN HTTPS upgrade link** – On non-localhost plain HTTP origins (`window.isSecureContext === false`), renders a direct clickable `https://<host>:8443` link to unlock secure-context APIs in one tap.
- **Collapsed-by-default drawers (`<details>`)** – Settings & Live Telemetry (concurrency lanes `1`–`8`, Wake Lock toggle, capability tags, device name, throughput sparkline), **Device Hardware** (`HardwareGrid` with 6 resource cards and `Re-benchmark`), **Join via Terminal** (`TerminalJoinCard`), and **Activity Log** (`ActivityFeed`).
- **Per-resource browser+OS "How to enable" guidance (`enable_guidance.ts`)** – Tailored instructions per browser family (`safari`, `chrome`, `edge`, `firefox`) and OS (`macOS`, `iOS`, `Linux`, `Windows`).
- **Secondary views & keyboard navigation** – Dedicated tabs for **Fleet**, **Jobs**, and **History & Metrics** (`1`–`4` shortcuts), plus a `⌘K` / `Ctrl+K` command palette, responsive mobile bottom tab bar, and auto-scheduler badges (`worker-cache-badge` `<N> cached` on `FleetPanel`, plus `job-profile-badge` and `task-variant-badge` `variant: <id>` on `JobsPanel`).

---

## 9. ToS-Safe Host-Side Cloud Provider Bridge (`packages/coordinator/src/cloud/`)

To utilize cloud GPUs (Google Colab, Kaggle, Modal) **without** placing persistent `tabgrid join` worker daemons inside Colab or Kaggle VMs, the coordinator ships a host-side bridge architecture:

- **Local Bridge Worker (`CloudBridge`):** Runs locally on the operator machine against `http://127.0.0.1:8765`, registers a deterministic virtual worker ID (`--worker-id`, default `wrk_cloud_<provider>_<gpu>`) with `cloudBridge: true`, `cloudProvider`, and `bf16` capabilities, maintains standing idle heartbeats with `404` auto re-registration, forwards `Authorization: Bearer` tokens, and reads `CF_ACCESS_CLIENT_ID` / `CF_ACCESS_CLIENT_SECRET` only from host env/config (never stored in SQLite or git).
- **Explicit Opt-In Gating (`@tabgrid/protocol`):** `matchesRequirements` rejects `cloudBridge: true` (or `cloud-bridge` / `cloud-gpu` tagged) workers for every routine LAN job unless `requirements.allowCloudBurst === true` or an explicit cloud provider tag is set (`allowCloudBurst: false` always overrides tags).
- **Batch Coalescing & Calendar Freeze Guardrail (`freeze.ts`):** Coalesces up to `--coalesce-batch N` shards sharing a `jobId` into a single one-shot VM invocation. `DEFAULT_COLAB_FREEZE_UNTIL = '2027-01-01T00:00:00+02:00'` blocks live Colab allocations before Jan 1, 2027 by default (configurable via `--freeze-provider` / `--until` and `TABGRID_CLOUD_FREEZE`).
- **Official CLI Adapters:**
  - **`ColabAdapter`:** Checks `colab usage` slot caps, provisions `colab new` (omitting `--high-mem` on `L4`, auto-retrying without on shape errors), uploads `tabgrid_cloud_runner.py` + `0600` creds JSON, streams `colab exec --timeout 0` requiring explicit `[tabgrid-cloud-runner] EXIT_RC=0`, and always runs `colab stop` in `finally:` (with 1 retry).
  - **`KaggleAdapter`:** Advertises `2x T4` (`bf16: false`, `fp16-only`, `20 GiB` working cap), generates private `kernel-metadata.json` with `title === slug`, maps `"Maximum batch GPU session count"` to retryable `CloudSlotBusyError`, polls status while renewing leases, and falls back to `kaggle kernels output` if logs are empty.
  - **`ModalAdapter`:** Generates an ephemeral `@app.function(gpu=..., timeout=...)` script, streams `modal run`, and exits immediately on batch drain (`$0` idle).
- **Pure Python 3 Stdlib Runner (`tabgrid_cloud_runner.py`, `< 50 KB`):** Zero Node.js dependency (optional `cryptography` only for `TGE1` `aes256gcm`), unlinks creds immediately after read into memory, scrubs secrets from logs, performs parallel HTTP `Range` downloads (`4`–`8` workers) + chunked multipart uploads (`<= 32 MiB` parts), and enforces fail-closed `/proc/mounts` `tmpfs`/`ramfs` `/dev/shm` verification (with `free >= max(64 MiB, 1.25 * sizeBytes)` and `atexit`/`SIGTERM`/`SIGINT` wipe hooks) whenever `AssetRef.ephemeralRamOnly` is `true`.

---

## 10. MCP Stdio Server (`@tabgrid/mcp`)

`@tabgrid/mcp` (`packages/mcp`) provides a zero-dependency JSON-RPC 2.0 Model Context Protocol server (`tabgrid-mcp` binary, `MCP_PROTOCOL_VERSION = '2024-11-05'`) so AI coding assistants can inspect and control a TabGrid cluster over stdio:

- **`attachStdioTransport` (`packages/mcp/src/bin.ts`):** Reads newline-delimited JSON-RPC frames from `stdin` and writes responses strictly to `stdout` (diagnostic logs go to `stderr`).
- **`TabGridMcpServer` (`packages/mcp/src/server.ts`):** Validates arguments strictly and dispatches 9 tools (`tabgrid_fleet_status`, `tabgrid_submit_job`, `tabgrid_job_status`, `tabgrid_job_results`, `tabgrid_worker_telemetry`, `tabgrid_cancel_task`, `tabgrid_drain_worker`, `tabgrid_reload_workers`, `tabgrid_plan_job`).
- **`TabGridHttpClient` (`packages/mcp/src/client.ts`):** Translates MCP tool calls to coordinator REST endpoints (`/api/workers`, `/api/jobs`, `/api/scheduler/plan`, `/api/workers/:id/telemetry/live`, `/api/tasks/:id/cancel`, `/api/workers/:id/drain`, `/api/workers/reload`) using `TABGRID_URL`, `TABGRID_TOKEN`/`TABGRID_AUTH_TOKEN`, and optional Cloudflare Access credentials.
