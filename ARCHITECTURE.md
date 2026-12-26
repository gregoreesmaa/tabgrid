# TabGrid Architecture

TabGrid is organized as four domain-agnostic workspace packages:

- `@tabgrid/protocol` – Shared TypeScript types, strict validators, and capability matching/scoring.
- `@tabgrid/coordinator` – Node 24 HTTP/HTTPS/SSE coordinator, SQLite WAL lease engine, static asset host, headless Node worker, and `tabgrid` CLI.
- `@tabgrid/engine` – Browser/worker runtime: hardware probe, GFLOPS micro-benchmarks, OPFS asset cache, Wake Lock wrapper, telemetry, executors, and `VolunteerNode` scheduler.
- `@tabgrid/ui` – Progressive-disclosure SolidJS WebUI built with Vite 8 (Rolldown + Oxc + Lightning CSS) and Tailwind CSS v4 (`@tailwindcss/vite`, Oxide engine).

No application-specific logic belongs inside `packages/`. External domains plug in through `executor: "js-module"`, `wasm-kernel`, `webgpu-compute`, or `onnx-runtime` payloads and generic assets.

---

## 1. Protocol & Validation (`@tabgrid/protocol`)

All coordinator endpoints validate inputs through pure validator functions returning `ValidationResult<T>`:

- `validateJobSpec` – Validates job metadata, `defaultRequirements`, `defaultAssets`, and each `TaskSpec` (`executor`, `payload`, optional `entrypoint`, `assets`, `requirements`, `priority`, `maxAttempts`, `timeoutMs`).
- `validateCapabilities` – Validates a worker's `DeviceCapabilities` snapshot (`webgpu`, `shaderF16`, `maxBufferSize`, `wasmSimd`, `cores`, `memoryGb`, `opfs`, `wakeLock`, `platform`, `gpuVendor`, `gpuRenderer`, optional `npu`, `npuBackend`, `diskQuotaBytes`, `diskAvailableBytes`, `cpuGflops`, `gpuGflops`, `tags`).
- `validateTaskSubmission` / `validateTaskFailure` / `validateProgressUpdate` – Validates lease-authenticated worker reports.
- `validateRunnerTelemetry` / `validateTaskGoalTelemetry` / `validateCheckpointSubmission` – Validates periodic runner performance samples, structured goal-completion progress, and monotonic task checkpoint payloads.
- `validateWorkerReloadRequest` – Validates optional target `workerId` and `reason` for remote client reload requests.

When a job is created, `defaultAssets` are merged with per-task `assets` (per-task overrides matching `id`), and `defaultRequirements` are merged with per-task `requirements` (with tag lists deduplicated case-insensitively).

---

## 2. Capability Matching, `scoreWorkerFit`, & GPU Lane Mutual Exclusion

Matching happens in two phases inside `packages/protocol/src/matcher.ts`:

1. **Hard eligibility (`matchesRequirements`)** – Rejects a worker (`score = -1`) if any requirement fails:
   - Boolean flags: `webgpu`, `shaderF16`, `wasmSimd`, `npu`
   - Numeric floors: `minCores`, `minMemoryGb`, `minBufferBytes`, `minDiskBytes` (against `diskAvailableBytes`), `minCpuGflops`, `minGpuGflops`
   - Case-insensitive trimmed tag membership (`tags`)
2. **Fit scoring (`scoreWorkerFit`)** – Assigns a higher-is-better score starting at `100`:
   - General headroom: `min(cores, 64) * 2` + `min(memoryGb, 128) * 1.5`
   - WASM SIMD: `+25` if requested, else `+8`
   - GPU-requiring tasks (`webgpu`, `shaderF16`, or `minBufferBytes > 0`): `+60` for `webgpu`, `+40` (`+15` unrequested) for `shaderF16`, and up to `+40` logarithmic bonus based on `maxBufferSize` in MiB
   - Non-GPU tasks: mild scarcity penalty (`-10` for `webgpu`, `-5` for `shaderF16`) so scarce GPU tabs stay available for GPU jobs
   - Reliability bonuses: `+6` for OPFS, `+4` for Wake Lock, `+10` per required tag

### Claim Scheduling & `allowGpu` / `gpuConcurrency`

During `POST /api/workers/:id/claim`, the coordinator scans pending tasks ordered by `priority DESC, created_at ASC, rowid ASC`, evaluates eligible tasks in the highest matching priority tier, and leases the task with the best `scoreWorkerFit` score.

To prevent GPU memory contention on multi-lane workers (for example, `--concurrency 4 --gpu-concurrency 1`), `VolunteerNode` tracks active GPU lanes separately from total concurrency lanes:

- When active GPU tasks reach `gpuConcurrency` (or `gpuConcurrency === 0`), the worker passes `allowGpu: false` in the `POST /api/workers/:id/claim` body.
- The coordinator's `claimTask` skips GPU-requiring tasks (`webgpu-compute`, `onnx-runtime`, or tasks requiring `webgpu`, `shaderF16`, `minBufferBytes`, `minGpuGflops`, or `npu`) and only leases CPU-only tasks to the remaining lanes.

---

## 3. SQLite WAL Storage & Lease State Machine

`packages/coordinator/src/db.ts` uses Node 24's built-in `node:sqlite` (`DatabaseSync`) with:

- `PRAGMA journal_mode = WAL;`
- `PRAGMA foreign_keys = ON;`
- `PRAGMA busy_timeout = 5000;`

Normalized tables store durable state: `jobs`, `workers` (including latest `telemetry_json` and `goal_json`), `tasks` (including `checkpoint_json`, `goal_json`, and `resumed_from_checkpoint`), `task_executions`, `worker_telemetry` (indexed by `(worker_id, sampled_at DESC)`), and `diagnostics`.

Every mutation in `GridStore` runs inside an explicit `BEGIN IMMEDIATE` / `COMMIT` transaction (with rollback on error). Server-Sent Events are emitted **only after** the transaction commits.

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

## 5. OPFS Asset Caching

`OpfsAssetCache` (`packages/engine/src/opfs_cache.ts`) backs `ctx.fetchAsset(assetOrId)`:

- Resolves the cache key from `asset.cacheKey || asset.id || asset.url`.
- Maps logical keys to collision-resistant OPFS filenames using sanitization plus a deterministic two-lane FNV-1a hex suffix.
- On cache hit, returns a cloned `ArrayBuffer`; if `asset.sha256` is specified, verifies the digest via `crypto.subtle.digest('SHA-256', ...)` and evicts/re-fetches if corrupted.
- On cache miss, streams the HTTP response with progress callbacks, validates `sha256` when supplied (aborting storage on mismatch), and persists the bytes to OPFS.
- Automatically falls back to an in-memory `Map` when OPFS is unavailable (Node CLI workers, restricted private browsing contexts, or quota errors).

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

- **`js-module`** – Dynamically imports `task.entrypoint` and invokes `mod.run(payload, ctx)` or `mod.default(payload, ctx)`. `validateModuleUrl` restricts entrypoints to `http:`, `https:`, `blob:`, or relative URLs (rejecting control characters, protocol-relative `//` URLs, and disabling `data:` URLs unless explicitly opted in).
- **`wasm-kernel`** – Fetches the `.wasm` asset (`task.entrypoint` or `'wasm'`), instantiates it with `WebAssembly.instantiate`, and calls `payload.fn` (default `'run'`). Supports direct numeric calls and a WASI-free linear-memory JSON bridge (`memory`, `alloc`, `dealloc`).
- **`webgpu-compute`** – Compiles WGSL shaders, checks `getCompilationInfo()`, binds `@binding(0)` Float32 input and `@binding(1)` Float32 output storage buffers, dispatches `ceil(outputLength / workgroupSize)` workgroups, reads back results, and destroys temporary buffers cleanly.
- **`onnx-runtime`** – Runs ONNX models fetched via `modelAssetKey` or `modelUrl` using `onnxruntime-node` on terminal workers (supporting `coreml`, `cuda`, `tensorrt`, `directml`, and `cpu` execution providers) or WebGPU/WASM runtimes in browser modules.
- **`builtin-demo`** – Ships three deterministic workloads (`prime-sieve`, `matmul`, `mandelbrot-tile`) for fleet smoke testing.

Every task runs inside `runTaskWithTimeout`, guaranteeing worker lane release on timeout or abort even if an executor ignores `ctx.signal`.

---

## 7. Security Model

TabGrid is designed for **trusted LAN / private-network compute grids** (home labs, offices, WireGuard, Tailscale). Understand each security boundary before deployment:

- **Optional Shared-Secret Authentication (`--auth-token` / `TABGRID_AUTH_TOKEN` / `TABGRID_TOKEN`):**
  - By default, the coordinator runs without authentication for frictionless trusted-LAN use. **Do not expose an unauthenticated coordinator directly to the public internet.**
  - Supplying `--auth-token <secret>` (or `TABGRID_AUTH_TOKEN` / `TABGRID_TOKEN`) enforces constant-time `Authorization: Bearer <secret>` verification on protected REST, SSE, and worker endpoints by hashing both the provided and expected tokens with **SHA-256** before `crypto.timingSafeEqual` (preventing token-length timing leaks), returning HTTP `401 Unauthorized` when missing or invalid. Always transmit bearer tokens over TLS.
- **Node CLI Full-Host-Privilege `js-module` Boundary:**
  - In **browser tabs**, dynamically imported `js-module` entrypoints run inside the browser's page-origin sandbox (with access to origin storage, OPFS, WebGPU, and permitted network requests).
  - In **headless Node.js CLI workers (`tabgrid join`)**, dynamically imported `js-module` entrypoints execute directly inside the Node.js process with **full host OS user privileges** (filesystem, environment variables, child processes, and network).
  - Remote `http:` / `https:` `js-module` execution on Node CLI workers is disabled by default and requires explicit opt-in via `--allow-remote-js-modules`. Treat every enqueued job payload, entrypoint URL, and static asset as trusted executable code.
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
- **Secondary views & keyboard navigation** – Dedicated tabs for **Fleet**, **Jobs**, and **History & Metrics** (`1`–`4` shortcuts), plus a `⌘K` / `Ctrl+K` command palette and responsive mobile bottom tab bar.
