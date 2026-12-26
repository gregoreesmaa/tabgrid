# TabGrid Architecture

TabGrid is organized as four domain-agnostic workspace packages:

- `@tabgrid/protocol` – Types, validators, and capability matching/scoring.
- `@tabgrid/coordinator` – Node 24 HTTP/SSE coordinator, SQLite WAL lease engine, static asset host, and CLI.
- `@tabgrid/engine` – Browser-side hardware probe, OPFS asset cache, Wake Lock wrapper, telemetry, executors, and `VolunteerNode` scheduler.
- `@tabgrid/ui` – SolidJS WebUI for subscribing devices, inspecting the fleet, and managing jobs.

No application-specific logic belongs inside `packages/`. External domains plug in through `executor: "js-module"`, `wasm-kernel`, or `webgpu-compute` payloads and generic assets.

---

## 1. Protocol & Validation (`@tabgrid/protocol`)

All coordinator endpoints validate inputs through pure validator functions returning `ValidationResult<T>`:

- `validateJobSpec` – Validates job metadata, `defaultRequirements`, `defaultAssets`, and each `TaskSpec` (`executor`, `payload`, optional `entrypoint`, `assets`, `requirements`, `priority`, `maxAttempts`, `timeoutMs`).
- `validateCapabilities` – Validates a worker's `DeviceCapabilities` snapshot (`webgpu`, `shaderF16`, `maxBufferSize`, `wasmSimd`, `cores`, `memoryGb`, `opfs`, `wakeLock`, `platform`, `gpuVendor`, `gpuRenderer`, optional `npu`, `npuBackend`, `diskQuotaBytes`, `diskAvailableBytes`, `cpuGflops`, `gpuGflops`, `tags`).
- `validateTaskSubmission` / `validateTaskFailure` / `validateProgressUpdate` – Validates lease-authenticated worker reports.

When a job is created, `defaultAssets` are merged with per-task `assets` (per-task overrides matching `id`), and `defaultRequirements` are merged with per-task `requirements` (with tag lists deduplicated case-insensitively).

---

## 2. Capability Matching & `scoreWorkerFit`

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

During `claimTask`, the coordinator scans pending tasks ordered by `priority DESC, created_at ASC, rowid ASC`, evaluates eligible tasks in the highest matching priority tier, and leases the task with the best `scoreWorkerFit` score.

---

## 3. SQLite WAL Storage & Lease State Machine

`packages/coordinator/src/db.ts` uses Node 24's built-in `node:sqlite` (`DatabaseSync`) with:

- `PRAGMA journal_mode = WAL;`
- `PRAGMA foreign_keys = ON;`
- `PRAGMA busy_timeout = 5000;`

Three normalized tables store all durable state: `jobs`, `workers`, and `tasks` (with indexes covering status/priority scheduling, job ordering, worker heartbeat expiry, and lease expiration).

Every mutation in `GridStore` runs inside an explicit `BEGIN IMMEDIATE` / `COMMIT` transaction (with rollback on error). Server-Sent Events are emitted **only after** the transaction commits.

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
- Suggested heartbeat interval: clamped to `[500 ms, 15_000 ms]` at roughly `leaseDurationMs / 3`
- Worker offline threshold: `45_000 ms` since last heartbeat
- Background reaper interval: `5_000 ms` (configurable via `--reaper-interval-ms`)
- Completion and failure calls verify `(task.status === 'leased', task.workerId, task.leaseToken)`, returning HTTP `409` on stale or mismatched leases.

Job status is recomputed atomically from its task counts: `pending`, `running`, `completed`, `failed`, or `cancelled`.

---

## 4. SSE Live Updates

`SseBroker` (`packages/coordinator/src/sse.ts`) serves `GET /api/events` as `text/event-stream`:

1. Immediately writes an initial `event: snapshot` frame containing the full `ClusterSnapshot` (`stats`, `workers`, `jobs`, `recentTasks`).
2. Broadcasts committed lifecycle events: `worker.registered`, `worker.updated`, `worker.offline`, `job.created`, `job.updated`, `task.leased`, `task.progress`, `task.completed`, `task.failed`, `task.requeued`, `task.cancelled`.
3. Sends `: ping` keepalive comments every `15 s` by default to prevent idle proxy disconnects.

Browser workers subscribe to SSE so newly queued or requeued tasks wake idle tabs immediately, while maintaining a bounded polling backoff (`500 ms` to `3_000 ms`) as a fallback.

---

## 5. OPFS Asset Caching

`OpfsAssetCache` (`packages/engine/src/opfs_cache.ts`) backs `ctx.fetchAsset(assetOrId)`:

- Resolves the cache key from `asset.cacheKey || asset.id || asset.url`.
- Maps logical keys to collision-resistant OPFS filenames using sanitization plus a deterministic two-lane FNV-1a hex suffix.
- On cache hit, returns a cloned `ArrayBuffer`; if `asset.sha256` is specified, verifies the digest via `crypto.subtle.digest('SHA-256', ...)` and evicts/re-fetches if corrupted.
- On cache miss, streams the HTTP response with progress callbacks, validates `sha256` when supplied (aborting storage on mismatch), and persists the bytes to OPFS.
- Automatically falls back to an in-memory `Map` when OPFS is unavailable (Node tests, restricted private browsing contexts, or quota errors).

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
}
```

### `js-module`
Dynamically imports `task.entrypoint` and invokes `mod.run(payload, ctx)` or `mod.default(payload, ctx)`. `validateModuleUrl` restricts entrypoints to `http:`, `https:`, `blob:`, or relative URLs (rejecting control characters, protocol-relative `//` URLs, and disabling `data:` URLs unless explicitly opted in).

### `wasm-kernel`
Fetches the `.wasm` asset (`task.entrypoint` or `'wasm'`), instantiates it with `WebAssembly.instantiate`, and calls `payload.fn` (default `'run'`). Supports:
- Direct numeric (`number`/`bigint`) argument calls.
- A WASI-free linear-memory JSON bridge when the module exports `memory`, `alloc`, and `dealloc` (returning packed `(ptr << 32) | len` `bigint`, `ptr` + `get_result_len()`/`result_len()`, or `ptr` + `payload.outLen`).

### `webgpu-compute`
Accepts `{ wgsl, entryPoint?, input, outputLength?, workgroupSize? }`, checks shader compilation errors via `getCompilationInfo()` when available, binds `@binding(0)` as Float32 input storage and `@binding(1)` as Float32 output storage, dispatches `ceil(outputLength / workgroupSize)` workgroups, reads back the result buffer, and destroys temporary buffers cleanly.

### `builtin-demo`
Ships three deterministic workloads for testing:
- `prime-sieve` – Segmented Sieve of Eratosthenes returning `{ count, checksum, primesSample }`.
- `matmul` – Dense Float32 matrix multiplication (WebGPU when requested and available, otherwise CPU fallback).
- `mandelbrot-tile` – Tile renderer returning `{ tileX, tileY, width, height, checksum, histogram, previewRgbaBase64 }`.

Every task executes inside `runTaskWithTimeout`, guaranteeing worker lane release on timeout or abort even if an executor ignores `ctx.signal`.

---

## 7. Security Model

TabGrid is designed for **trusted LAN / private-network compute grids** (home labs, offices, VPNs, Tailscale meshes):

- **No built-in authentication**: Anyone able to reach the coordinator port can inspect workers, enqueue jobs, cancel jobs, or fetch `/assets/*`. Do not expose the coordinator directly to the public internet without placing it behind a reverse proxy with authentication and TLS.
- **Trust boundary for `js-module`**: Browsers execute ES modules loaded from `task.entrypoint` with the page's origin privileges. Only enqueue jobs from trusted operators and serve entrypoints from trusted origins.
- **Cross-origin headers**: CORS defaults to `*` (override with `--cors-origin`). Cross-origin isolation (`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`) is opt-in via `--coop-coep` when `SharedArrayBuffer` is needed for multi-threaded WASM runtimes.
- **Static asset serving**: Path resolution guards against directory traversal outside `--assets` / `--ui`, returning `403` or `400` on invalid paths.
- **Lease integrity**: Workers cannot submit results or failures for another worker's task without presenting the matching random `leaseToken` (`lse_<uuid>`).
