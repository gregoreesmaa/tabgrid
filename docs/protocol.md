# TabGrid Wire Protocol (REST & SSE)

This document specifies the HTTP REST API and Server-Sent Events (SSE) wire protocol implemented by `@tabgrid/coordinator` and `@tabgrid/protocol`.

## 1. Conventions & Authentication

- **Base URL:** `http://<host>:8765` (or `https://<host>:8443` when TLS is enabled).
- **Content-Type:** JSON request and response bodies use `application/json; charset=utf-8`. Maximum JSON request body size defaults to `16 MiB` (`413 Payload Too Large` when exceeded).
- **Authentication (Optional):** When the coordinator is started with `--auth-token <secret>` (or `TABGRID_AUTH_TOKEN` / `TABGRID_TOKEN`), protected `/api/*` endpoints require:

```http
Authorization: Bearer <secret>
```

For browser `EventSource` clients on `GET /api/events`, the token may alternatively be supplied via the `?token=<secret>` query parameter. Token verification hashes both the provided and expected secrets with **SHA-256** before `crypto.timingSafeEqual` so the expected token length is not leaked via timing. Missing or mismatched bearer tokens return `401 Unauthorized` with `{ "error": "Unauthorized" }`. Liveness probes (`GET /api/health`, `GET /api/version`) remain accessible for container and reverse-proxy health checks.

When connecting through Cloudflare Access, CLI workers and `/join.*` wrappers also forward `CF-Access-Client-Id` and `CF-Access-Client-Secret` headers from `CF_ACCESS_CLIENT_ID` / `CF_ACCESS_CLIENT_SECRET`.

- **Security Headers:** All `/api/*` routes (including `/api/events` SSE) and `/join.*` endpoints (`/join.mjs`, `/join.sh`, `/join.ps1`) set `X-Frame-Options: DENY` and `X-Content-Type-Options: nosniff`.

- **Lease Security:** Public responses (`GET /api/snapshot`, `GET /api/workers`, `GET /api/jobs/:id`, and SSE events) strip internal `leaseToken` and `activeLeaseToken` fields. Only `POST /api/workers/:id/claim` returns a `leaseToken` to the claiming worker.
- **Error Envelope:** All `4xx` / `5xx` JSON responses return:

```json
{ "error": "Human-readable description of the error" }
```

### Standard HTTP Status Codes

| Code | Meaning | Typical Cause |
| --- | --- | --- |
| `200` | OK | Successful read, update, lease claim, cancel, reload, or prune |
| `201` | Created | Job created (`POST /api/jobs`) or diagnostic recorded (`POST /api/diagnostics`) |
| `204` | No Content | CORS preflight (`OPTIONS`) or no eligible pending task available (`POST /api/workers/:id/claim`) |
| `400` | Bad Request | Malformed JSON, failed schema validation, invalid query parameter, or malformed URL path |
| `401` | Unauthorized | Missing or invalid `Authorization: Bearer <token>` when `--auth-token` is enabled |
| `403` | Forbidden | Path traversal or forbidden static asset/UI path |
| `404` | Not Found | Unknown API route, job ID, task ID, worker ID, or static asset |
| `405` | Method Not Allowed | Unsupported HTTP method on `/api/*`, `/assets/*`, or UI routes |
| `409` | Conflict | Invalid/expired `leaseToken`, stale checkpoint `seq`, non-leased task state, or attempting to `DELETE` an active job/online worker |
| `413` | Payload Too Large | Request body exceeds `maxBodyBytes` (default `16 MiB`) |
| `500` | Internal Server Error | Unexpected server failure (automatically logged to `diagnostics`) |
| `503` | Service Unavailable | SSE client capacity exceeded (`maxClients`, default `256`) or unbuilt `/join.mjs` bundle |

---

## 2. System, Metrics, & Admin Endpoints

### `GET /api/health`
Liveness and build probe.

- **Response `200`:**
```json
{
  "ok": true,
  "buildVersion": "0.1.0-a1b2c3d4e5f60718",
  "uptimeMs": 42150,
  "now": 1766754000000,
  "httpsUrl": "https://coordinator.local:8443"
}
```
(`httpsUrl` is included only when native TLS is active.)

### `GET /api/version`
Returns coordinator package and runtime version metadata.

- **Response `200`:**
```json
{
  "version": "0.1.0",
  "buildVersion": "0.1.0-a1b2c3d4e5f60718",
  "protocolVersion": "0.1.0",
  "nodeVersion": "v24.0.0"
}
```

### `GET /api/snapshot`
Returns a full sanitized `ClusterSnapshot` (`timestamp`, `buildVersion`, optional `httpsUrl`, `stats`, `workers`, `jobs`, `recentTasks`). Large task payloads/results/checkpoints (> 4 KiB) are omitted from `recentTasks` to keep snapshots lightweight.

- **Response `200`:** `ClusterSnapshot`

### `GET /api/metrics`
Returns historical cluster execution metrics, per-device leaderboard, executor breakdown, timeline buckets, recent execution ledger, and UI/worker boot-failure summary.

- **Query parameters (all optional):**
  - `since` (epoch ms), `until` (epoch ms)
  - `workerId` (string), `jobId` (string)
  - `bucketMs` (number > 0), `limit` (integer >= 0)
- **Response `200`:** `MetricsSnapshot` (`generatedAt`, `since?`, `until?`, `summary`, `devices`, `executors`, `timeline`, `recent`, `bootFailures?: { count, lastFailureAt?, lastBuildVersion? }`). `bootFailures` aggregates `diagnostic_events` with `category = 'boot_failure'` within the requested `[since, until]` window.

### `POST /api/diagnostics`
Record a structured diagnostic or error event from a browser UI, engine, executor, or CLI runner.

- **Request body:**
```json
{
  "source": "ui",
  "level": "error",
  "category": "worker_error",
  "message": "WebGPU device lost",
  "stack": "Error: ...",
  "workerId": "wrk_1c9e...",
  "taskId": "tsk_4f2c...",
  "jobId": "job_9a7b...",
  "context": { "adapter": "apple-m3" },
  "timestamp": 1766754000000
}
```
  - `source`: `"ui" | "cli" | "engine" | "executor" | "coordinator"`
  - `level`: `"info" | "warn" | "error"`
- **Response `201`:** `{ "ok": true, "event": DiagnosticEventRecord }`
- **Errors:** `400` on validation failure.

### `GET /api/diagnostics`
List recorded diagnostic events ordered newest first.

- **Query parameters (all optional):** `source`, `level`, `category`, `workerId`, `since` (epoch ms), `limit` (integer >= 0).
- **Response `200`:** `{ "events": DiagnosticEventRecord[] }`

---

## 3. Worker Endpoints

### `GET /api/workers`
List all registered workers (sanitized).

- **Response `200`:** `{ "workers": WorkerRecord[] }`

### `POST /api/workers/register`
Register a new worker or re-register an existing worker ID with its `DeviceCapabilities`.

- **Request body:**
```json
{
  "id": "wrk_optional_existing_id",
  "name": "studio-laptop",
  "userAgent": "Mozilla/5.0 ...",
  "capabilities": {
    "webgpu": true,
    "shaderF16": true,
    "maxBufferSize": 2147483648,
    "wasmSimd": true,
    "cores": 14,
    "memoryGb": 32,
    "opfs": true,
    "wakeLock": true,
    "platform": "macos",
    "gpuVendor": "apple",
    "gpuRenderer": "apple-m3-max",
    "npu": false,
    "diskQuotaBytes": 53687091200,
    "diskAvailableBytes": 48318382080,
    "cpuGflops": 18.4,
    "gpuGflops": 3120.5,
    "nativeGpuBackends": ["metal", "mps", "mlx"],
    "mlFrameworks": ["pytorch", "pytorch-mps", "mlx"],
    "unifiedMemoryMb": 32768,
    "commandExec": false,
    "workerVersion": "cli-a1b2c3d4",
    "tags": ["gpu-eval"]
  }
}
```
  - Optional native/runtime `DeviceCapabilities` fields:
    - `nativeGpuBackends?: ("cuda" | "metal" | "mps" | "mlx" | "rocm" | "directml")[]`
    - `mlFrameworks?: ("pytorch" | "pytorch-cuda" | "pytorch-mps" | "mlx" | "onnxruntime")[]`
    - `unifiedMemoryMb?: number` (non-negative finite integer/number in MiB)
    - `commandExec?: boolean` (`true` only when CLI worker opts in via `--allow-trusted-commands`)
    - `workerVersion?: string` (`<= 64` chars, e.g. `"cli-a1b2c3d4"`)
- **Response `200`:** `WorkerRecord` (sanitized). Emits SSE `worker.registered`.
- **Errors:** `400` on invalid capabilities.

### `POST /api/workers/:id/heartbeat`
Renew worker liveness, optionally renew an active task lease, update capabilities, and stream runner/goal telemetry.

- **Request body (all fields optional):**
```json
{
  "leaseToken": "lse_...",
  "progress": 0.45,
  "progressMessage": "Processed 45/100 shards",
  "capabilities": { "...": "optional updated DeviceCapabilities" },
  "telemetry": {
    "sampledAt": 1766754005000,
    "cpuLoadPct": 42.5,
    "heapUsedMb": 128,
    "heapTotalMb": 256,
    "activeLanes": 1,
    "maxLanes": 2,
    "tasksPerMin": 6.4,
    "avgTaskMs": 820,
    "p95TaskMs": 1450,
    "networkRttMs": 3.2,
    "connectionState": "connected",
    "batteryLevel": 0.92,
    "batteryCharging": true
  },
  "goal": {
    "progress": 0.45,
    "unitsDone": 45,
    "unitsTotal": 100,
    "unitLabel": "shards",
    "unitsPerSec": 12.5,
    "etaMs": 4400,
    "stage": "compute"
  }
}
```
- **Response `200`:** `{ "ok": true, "worker": WorkerRecord, "leaseExpiresAt"?: number }`
- **Errors:** `400` on validation error, `404` if worker not found.
- **SSE emitted:** `worker.updated`, plus `task.progress` (when progress updated) and `worker.telemetry` (when telemetry provided).

### `POST /api/workers/:id/claim`
Attempt to lease the highest-priority, best-fitting eligible pending task for this worker.

- **Request body (all fields optional):**
```json
{
  "allowConcurrent": true,
  "allowGpu": true,
  "preferredTaskId": "tsk_optional_resume_target"
}
```
  - Set `allowGpu: false` when the worker's GPU lanes (`--gpu-concurrency`) are saturated so only CPU tasks are leased.
- **Response `200` (task leased):**
```json
{
  "lease": {
    "task": { "id": "tsk_...", "jobId": "job_...", "executor": "js-module", "payload": {} },
    "leaseToken": "lse_8f4c...",
    "leaseExpiresAt": 1766754065000,
    "heartbeatIntervalMs": 15000
  }
}
```
- **Response `204`:** No eligible pending task available.
- **Errors:** `404` if worker not found.
- **SSE emitted:** `task.leased`, `worker.updated`, `job.updated`.

### `POST /api/workers/:id/offline`
Mark a worker offline cleanly and requeue any tasks still leased to it.

- **Response `200`:** `{ "ok": true, "workerId": "wrk_...", "worker": WorkerRecord }`
- **Errors:** `404` if worker not found.
- **SSE emitted:** `worker.offline`, plus `task.requeued` and `job.updated` for any released leases.

### `GET /api/workers/:id/telemetry`
Fetch persisted time-series runner telemetry samples for a worker.

- **Query parameters:** `since` (epoch ms), `limit` (integer >= 0).
- **Response `200`:** `{ "workerId": "wrk_...", "samples": WorkerTelemetryRecord[] }`
- **Errors:** `400` invalid query, `404` worker not found.

### `POST /api/workers/reload`
Broadcast a remote reload signal to one worker or all connected browser clients.

- **Request body (all fields optional):**
```json
{ "workerId": "wrk_optional_target", "reason": "New WebUI build deployed" }
```
- **Response `200`:**
```json
{
  "ok": true,
  "workerId": "wrk_optional_target",
  "reason": "New WebUI build deployed",
  "buildVersion": "0.1.0-a1b2c3d4e5f60718",
  "deliveredAt": 1766754000000
}
```
- **SSE emitted:** `worker.reload`.

### `DELETE /api/workers/:id`
Permanently delete a worker record. Active (`online` or `busy`) workers return `409` unless `?force=1` (or `?force=true`) is passed to release any leased tasks and delete the worker atomically.

- **Query parameters (optional):**
  - `force=1` or `force=true` – Release any leased tasks and emit `worker.offline` before deleting an active worker.
- **Response `200`:** `{ "ok": true, "workerId": "wrk_..." }`
- **Errors:** `404` if worker not found, `409` if worker is not `offline` and `force` is not enabled.
- **SSE emitted (when `force` deletes an active worker or releases leases):** `worker.offline`, plus `task.requeued` / `task.failed` and `job.updated` for any affected tasks/jobs.

### `POST /api/workers/prune`
Delete `offline` workers from the database, optionally filtered by heartbeat age. (The background reaper also automatically prunes `offline` workers older than `staleOfflineWorkerRetentionMs`, defaulting to `24h`.)

- **Request body (all fields optional):**
```json
{
  "olderThanMs": 86400000
}
```
  - `olderThanMs`: non-negative finite number of milliseconds; prunes `offline` workers whose `lastHeartbeatAt <= now - olderThanMs`. Omit (defaults to `0`) to prune all currently `offline` workers.
- **Response `200`:**
```json
{
  "ok": true,
  "deletedCount": 3,
  "deletedWorkerIds": ["wrk_..."]
}
```
- **Errors:** `400` on non-object body or invalid `olderThanMs`.

---

## 4. Task Lease Endpoints

All task mutation endpoints require the active `workerId` and `leaseToken` issued by `POST /api/workers/:id/claim`.

### `POST /api/tasks/:id/checkpoint`
Persist a resumable checkpoint and renew the task lease. `seq` must be strictly greater than any previously saved checkpoint sequence for this task.

- **Request body:**
```json
{
  "workerId": "wrk_...",
  "leaseToken": "lse_...",
  "seq": 1,
  "progress": 0.5,
  "state": { "step": 10, "accumulator": 1229 },
  "unitsDone": 10,
  "unitsTotal": 20,
  "stage": "sieve",
  "message": "Saved step 10"
}
```
- **Response `200`:** `{ "ok": true, "task": TaskRecord, "checkpoint": TaskCheckpoint, "leaseExpiresAt": number }`
- **Errors:** `400` validation error, `404` task not found, `409` invalid lease, non-leased state, or stale `seq`.
- **SSE emitted:** `task.checkpointed` (and `worker.updated` if status changed).

### `POST /api/tasks/:id/complete`
Submit a completed task result.

- **Request body:**
```json
{
  "taskId": "tsk_...",
  "workerId": "wrk_...",
  "leaseToken": "lse_...",
  "result": { "insideCircle": 196349, "samples": 250000 },
  "durationMs": 412
}
```
- **Response `200`:** `{ "ok": true, "task": TaskRecord, "job": JobRecord }`
- **Errors:** `400` validation/ID mismatch, `404` task not found, `409` invalid lease or state.
- **SSE emitted:** `task.completed`, `worker.updated`, `job.updated`.

### `POST /api/tasks/:id/fail`
Report a task execution error. If `retryable !== false` and `attempts < maxAttempts`, the task is automatically requeued to `pending` (preserving its latest checkpoint).

- **Request body:**
```json
{
  "taskId": "tsk_...",
  "workerId": "wrk_...",
  "leaseToken": "lse_...",
  "error": "Out of GPU memory",
  "retryable": true,
  "durationMs": 125
}
```
- **Response `200`:** `{ "ok": true, "task": TaskRecord, "job": JobRecord, "requeued": boolean }`
- **Errors:** `400` validation/ID mismatch, `404` task not found, `409` invalid lease or state.
- **SSE emitted:** `task.failed`, `task.requeued` (if requeued), `worker.updated`, `job.updated`.

---

## 5. Job Endpoints

### `GET /api/jobs`
List all jobs ordered newest first.

- **Response `200`:** `{ "jobs": JobRecord[] }`

### `POST /api/jobs`
Create a new job and enqueue all of its tasks atomically.

- **Request body (`JobSpec`):**
```json
{
  "name": "monte-carlo-pi",
  "priority": 10,
  "defaultRequirements": { "wasmSimd": true },
  "defaultAssets": [
    { "id": "worker", "url": "/assets/examples/js-module-hello/worker.mjs" }
  ],
  "tasks": [
    {
      "key": "shard-0",
      "executor": "js-module",
      "entrypoint": "/assets/examples/js-module-hello/worker.mjs",
      "payload": { "samples": 250000, "seed": 1001 },
      "maxAttempts": 3,
      "timeoutMs": 60000
    }
  ]
}
```
- **Response `201`:** `{ "job": JobRecord, "tasks": TaskRecord[] }`
- **Errors:** `400` on invalid `JobSpec`.
- **SSE emitted:** `job.created`.

#### `ExecutorKind`, `TaskRequirements`, & `command` Executor Schemas

- **`ExecutorKind`:** `"js-module" | "wasm-kernel" | "webgpu-compute" | "onnx-runtime" | "builtin-demo" | "command"`
- **`TaskRequirements`:** `webgpu?`, `shaderF16?`, `wasmSimd?`, `npu?`, `requireCommand?: boolean`, `requireNativeGpu?: boolean`, `minCores?`, `minMemoryGb?`, `minBufferBytes?`, `minDiskBytes?`, `minCpuGflops?`, `minGpuGflops?`, `tags?`
- **`CommandTaskPayload` (`executor: "command"`):**
```json
{
  "command": "python",
  "args": ["train.py", "--epochs", "10"],
  "cwd": "/workspace/run1",
  "env": { "WANDB_MODE": "offline" },
  "timeoutMs": 3600000,
  "metricPattern": "loss=(?<loss>[0-9.]+)",
  "verifyOutputs": ["checkpoints/final.pt"],
  "requestedBackend": "cuda"
}
```
- **`CommandExecutionResult` / `CommandProvenance`:** Returned in `task.result` for completed `command` tasks (`{ exitCode, stdoutTail, stderrTail, durationMs, lastMetrics, provenance }`), where `provenance` contains:
  `command`, `args`, `cwd`, `hostname`, `platform`, `arch`, `exitCode`, `signal`, `timedOut`, `aborted`, `durationMs`, `stdoutSha256`, `stderrSha256`, `gpuBackends`, `gpuRenderer`, `requestedBackend`, `gitCommit`, `gitDirty`, and `outputFileHashes` (`Array<{ path, resolvedPath, sha256, sizeBytes }>`).

### `GET /api/jobs/:id`
Inspect a single job and all of its tasks.

- **Response `200`:** `{ "job": JobRecord, "tasks": TaskRecord[] }`
- **Errors:** `404` if job not found.

### `GET /api/jobs/:id/results`
Fetch results for all terminal (`completed`, `failed`, `cancelled`) tasks in a job.

- **Query parameters:**
  - `format=ndjson` or `format=jsonl` – Stream `application/x-ndjson; charset=utf-8` (one JSON object per line) instead of a JSON wrapper.
- **Response `200` (default JSON):**
```json
{
  "jobId": "job_...",
  "status": "completed",
  "results": [
    {
      "taskId": "tsk_...",
      "key": "shard-0",
      "status": "completed",
      "executor": "js-module",
      "workerId": "wrk_...",
      "durationMs": 412,
      "result": { "insideCircle": 196349, "samples": 250000 },
      "finishedAt": 1766754020000
    }
  ]
}
```
- **Errors:** `404` if job not found.

### `POST /api/jobs/:id/cancel`
Cancel all `pending` and `leased` tasks in a job.

- **Response `200`:** `{ "ok": true, "job": JobRecord }`
- **Errors:** `404` if job not found.
- **SSE emitted:** `task.cancelled` (for each cancelled task), `job.updated`, and `worker.updated` (for affected workers).

### `DELETE /api/jobs/:id`
Permanently delete a job and its tasks. Active (`pending` or `running`) jobs return `409` unless `?force=1` (or `?force=true`) is passed to cancel active tasks and delete the job atomically.

- **Query parameters (optional):**
  - `force=1` or `force=true` – Cancel active tasks and release any leased workers before deleting the job.
- **Response `200`:** `{ "ok": true, "jobId": "job_...", "job": JobRecord }`
- **Errors:** `404` if job not found, `409` if job is still `pending` or `running` and `force` is not enabled.
- **SSE emitted (when `force` cancels active tasks):** `task.cancelled` and `worker.updated` (for affected workers).

### `POST /api/jobs/prune`
Delete terminal jobs (`completed`, `failed`, or `cancelled`) from the database, optionally filtered by age and terminal status.

- **Request body (all fields optional):**
```json
{
  "olderThanMs": 604800000,
  "statuses": ["completed", "failed", "cancelled"]
}
```
  - `olderThanMs`: non-negative finite number of milliseconds; prunes matching terminal jobs whose `COALESCE(finished_at, updated_at) <= now - olderThanMs`. Omit to match all ages.
  - `statuses`: non-empty array of terminal statuses (`"completed"`, `"failed"`, `"cancelled"`). Defaults to all three.
- **Response `200`:**
```json
{
  "ok": true,
  "deletedCount": 12,
  "deletedJobIds": ["job_..."]
}
```
- **Errors:** `400` on non-object body, invalid `olderThanMs`, or empty/non-terminal `statuses`.

---

## 6. Static Assets & Zero-Clone Join Endpoints

| Method & Path | Content-Type | Description |
| --- | --- | --- |
| `GET / HEAD /assets/*` | Auto-detected | Serves files from `--assets` with `ETag`, `Accept-Ranges` / HTTP `Range`, and active-content sandboxing. Returns `405` on other methods, `403` on traversal. |
| `GET / HEAD /join.mjs` | `text/javascript; charset=utf-8` | Self-contained Node worker ESM bundle with `globalThis.__TABGRID_DEFAULT_URL__` injected from the request origin. |
| `GET / HEAD /join.sh` | `text/x-shellscript; charset=utf-8` | POSIX shell bootstrapper that downloads `/join.mjs` to a temp directory and runs it with `node`. |
| `GET / HEAD /join.ps1` | `text/plain; charset=utf-8` | PowerShell bootstrapper for Windows hosts. |

---

## 7. Server-Sent Events (`GET /api/events`)

Connect via `EventSource` or streaming HTTP client to receive real-time cluster updates.

- **Response Headers:**
  - `Content-Type: text/event-stream; charset=utf-8`
  - `Cache-Control: no-cache, no-transform`
  - `Connection: keep-alive`
  - `X-Accel-Buffering: no`
- **Framing:** Every event is emitted as:

```text
event: <GridEvent.type>
data: {"type":"<GridEvent.type>","timestamp":1766754000000,"data":{...}}

```

- **Keepalive:** `: ping\n\n` comments are written every `15 s` by default.
- **Limits:** Up to `256` concurrent SSE clients (`503` when full); slow clients exceeding `2 MiB` of buffered output are disconnected cleanly.

### SSE Event Types

| Event `type` | `data` Payload Summary |
| --- | --- |
| `snapshot` | Initial full `ClusterSnapshot` sent immediately on connect |
| `worker.registered` | Sanitized `WorkerRecord` |
| `worker.updated` | Sanitized `WorkerRecord` (status, counts, capabilities, latest telemetry) |
| `worker.offline` | `{ workerId }` |
| `worker.telemetry` | `{ workerId, telemetry, goal?, activeTaskId? }` |
| `worker.reload` | `{ workerId?, reason?, buildVersion? }` |
| `job.created` | `JobRecord` |
| `job.updated` | `JobRecord` (recomputed task counts and status) |
| `task.leased` | `{ taskId, jobId, workerId, leaseExpiresAt }` |
| `task.progress` | `{ taskId, jobId, workerId, progress, message? }` |
| `task.checkpointed` | `{ taskId, jobId, workerId, seq, progress, unitsDone?, unitsTotal?, stage? }` |
| `task.completed` | `{ taskId, jobId, workerId, durationMs? }` |
| `task.failed` | `{ taskId, jobId, workerId?, error, requeued }` |
| `task.requeued` | `{ taskId, jobId, reason }` |
| `task.cancelled` | `{ taskId, jobId }` |
| `heartbeat` | `{ ok: true }` |
