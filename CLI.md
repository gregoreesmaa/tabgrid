# TabGrid CLI Reference

The `tabgrid` CLI (`packages/coordinator/dist/cli.js`) is designed for both human
operators and autonomous AI agents. Pass `--json` to any command to receive
single-document structured JSON on stdout.

## Global Options

| Flag | Default | Description |
| --- | --- | --- |
| `--url <url>` | `TABGRID_URL` or `http://127.0.0.1:8765` | Coordinator base URL |
| `--json` | `false` | Emit structured JSON output |
| `-h`, `--help` | `false` | Show help (or JSON command list with `--json`) |

Exit code is `0` on success and `1` on errors, timeouts, or non-`completed`
terminal job statuses in `wait`.

---

## Commands

### `serve`

Start the HTTP/HTTPS/SSE coordinator server, SQLite WAL database, static asset
host, and built WebUI.

Flags: `--port` (`8765`), `--host` (`0.0.0.0`), `--db` (`./tabgrid.db`),
`--assets` (`./assets`), `--ui` (`./packages/ui/dist`), `--coop-coep`,
`--cors-origin` (`*`), `--reaper-interval-ms`, `--tls-cert <path>`,
`--tls-key <path>`, `--https-port` (`8443`).

Supply `--tls-cert` and `--tls-key` together (or env vars `TABGRID_TLS_CERT`,
`TABGRID_TLS_KEY`, `TABGRID_HTTPS_PORT`) to run native HTTPS alongside HTTP.
Remote LAN browsers require a secure context (`https://`) to enable **WebGPU**,
**OPFS**, **Screen Wake Lock**, **WebNN**, and **`crypto.subtle`** (SHA-256
asset verification).

```bash
tabgrid serve --host 0.0.0.0 --port 8765 --assets ./assets --db ./tabgrid.db --json

# Dual HTTP + native HTTPS for remote LAN browsers
tabgrid serve --host 0.0.0.0 --port 8765 \
  --tls-cert ./certs/lan.crt --tls-key ./certs/lan.key --https-port 8443 \
  --assets ./assets --db ./tabgrid.db --json
```

Example output (startup line):

```json
{"ok":true,"url":"http://127.0.0.1:8765","httpsUrl":"https://127.0.0.1:8443","host":"0.0.0.0","port":8765,"httpsPort":8443,"db":"/path/to/tabgrid.db","assetsDir":"/path/to/assets","uiDistDir":"/path/to/packages/ui/dist"}
```

---

### Zero-Clone Terminal Join (No Repo Required)

Any machine with Node.js (`>= 20`) can join a running coordinator with a single command – no `git clone` or `npm install` required:

```sh
# Linux / macOS
curl -fsSL http://<host>:8765/join.sh | sh

# Pass worker flags through to join.mjs
curl -fsSL http://<host>:8765/join.sh | sh -s -- --name linux-box --concurrency 2 --tag cpu
```

```powershell
# Windows PowerShell
irm http://<host>:8765/join.ps1 | iex
```

The coordinator also serves the self-contained single-file ESM bundle directly at `GET /join.mjs` with `globalThis.__TABGRID_DEFAULT_URL__` pre-populated from the request origin (`x-forwarded-proto` + `Host`).

---

### `join` (alias: `subscribe`)

Subscribe the current terminal machine (desktop tower, Mac, Linux SSH host,
handheld, or CI runner) as a headless worker node without opening a browser.
Probes native OS resources (`os.cpus()`, `os.totalmem()`, `fs.statfsSync()`,
WASM SIMD, and an optional CPU GFLOPS micro-benchmark) and honestly reports
`webgpu=false`, `npu=false`, `opfs=false`, and `wakeLock=false`.

Flags: `--url <url>`, `--name <host>`, `--concurrency <N>` (default `1`),
`--tag <t>` (repeatable or comma-separated; `node-cli` and CPU arch are added
automatically), `--no-benchmark`, `--json` (streams NDJSON lifecycle and task
events).

Send `SIGINT` (`Ctrl+C`) or `SIGTERM` to drain active tasks and mark the worker
offline cleanly.

```bash
tabgrid join --url http://coordinator.local:8765 --name linux-tower --concurrency 2 --tag linux,cpu
tabgrid subscribe --url http://coordinator.local:8765 --name steam-deck --no-benchmark --json
```

Example NDJSON output with `--json`:

```json
{"event":"subscribed","timestamp":1766754000000,"url":"http://coordinator.local:8765","worker":{"id":"wrk_91ab...","name":"linux-tower","status":"online"},"concurrency":2,"capabilities":{"webgpu":false,"shaderF16":false,"maxBufferSize":0,"wasmSimd":true,"cores":16,"memoryGb":32,"opfs":false,"wakeLock":false,"platform":"linux","gpuVendor":"","gpuRenderer":"","npu":false,"diskQuotaBytes":500000000000,"diskAvailableBytes":320000000000,"cpuGflops":24.8,"gpuGflops":0,"tags":["node-cli","x64","linux","cpu"]}}
{"event":"activity","timestamp":1766754002100,"level":"success","message":"Completed task \"task-0\" in 18ms","taskId":"tsk_4f2c...","jobId":"job_9a7b...","durationMs":18}
{"event":"draining","timestamp":1766754010000,"reason":"SIGINT","workerId":"wrk_91ab..."}
{"event":"stopped","timestamp":1766754010020,"workerId":"wrk_91ab..."}
```

---

### `nodes`

List all registered/connected worker nodes, their reported capabilities, and
latest live telemetry (`RTT`, `RATE` in tasks/min with active/max lanes, and
current `GOAL` completion/stage). Workers in transit after a network drop show
status `reconnecting`.

```bash
tabgrid nodes --json
```

Example output:

```json
{
  "workers": [
    {
      "id": "wrk_1c9e...",
      "name": "studio-laptop",
      "status": "online",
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
        "tags": ["gpu-eval"]
      },
      "completedTasks": 12,
      "failedTasks": 0,
      "lastHeartbeatAt": 1766754000000,
      "connectedAt": 1766753000000
    }
  ]
}
```

---

### `telemetry <workerId>`

Query `GET /api/workers/:id/telemetry` and print recent runner performance
samples (`Timestamp`, `Conn`, `Lanes`, `CPU%`, `Heap MB`, `Tasks/min`,
`Avg ms`, `P95 ms`, `RTT ms`, `Battery`, and goal progress/units/stage/`eta`).

Flags: `--since <30m|1h|24h|7d|ISO|<epochMs>>`, `--limit <N>` (default `50`),
`--json`.

```bash
tabgrid telemetry wrk_1c9e... --since 1h --limit 50
tabgrid telemetry wrk_1c9e... --json
```

---

### `errors`

Query `GET /api/diagnostics` to inspect unified client diagnostic and error
reports captured automatically from subscribed browser UI tabs and CLI runners.

```bash
tabgrid errors
tabgrid errors --json
```

---

### `metrics`

Query `GET /api/metrics` and print a cluster summary header plus a per-device
historical leaderboard table (`Device`, `Completed`, `Failed`, `Share %`,
`Avg ms`, `P95 ms`, `Total Compute`, `Tasks/min`).

Flags: `--since <30m|1h|24h|7d|ISO|<epochMs>>`, `--worker <id>`, `--job <id>`,
`--limit <N>` (default `20`), `--json`.

```bash
tabgrid metrics --since 24h
tabgrid metrics --since 7d --worker wrk_1c9e... --limit 20 --json
```

---

### `history`

Query `GET /api/metrics` and print a chronological task execution ledger
(`Timestamp`, `Device`, `Executor`, `Task`, `Status`, `Duration ms`).

Flags: `--limit <N>` (default `50`), `--worker <id>`, `--job <id>`,
`--since <30m|1h|24h|7d|ISO|<epochMs>>`, `--json`.

```bash
tabgrid history --limit 50 --since 24h
tabgrid history --worker wrk_1c9e... --job job_9a7b... --json
```

---

### `enqueue`

Submit either a full `JobSpec` JSON file (`<file.json>`), stdin (`-`), or a
quick single-task job via flags.

Quick-enqueue flags:
- `--name <str>` (required when no file is given)
- `--executor <js-module|wasm-kernel|webgpu-compute|builtin-demo>` (required)
- `--entrypoint <url>`
- `--payload <json>` (defaults to `{}`)
- `--require-webgpu`, `--require-f16`, `--require-wasm-simd`, `--require-npu`
- `--min-cores <N>`, `--min-ram <N>`, `--min-buffer-bytes <N>`, `--min-disk-bytes <N>`
- `--min-cpu-gflops <N>`, `--min-gpu-gflops <N>`
- `--tag <t>` (repeatable or comma-separated)
- `--priority <N>`, `--max-attempts <N>`, `--timeout-ms <N>`

From a file or stdin:

```bash
tabgrid enqueue job.json --json
cat job.json | tabgrid enqueue - --json
```

Quick single-task enqueue:

```bash
tabgrid enqueue \
  --name "matmul-smoke" \
  --executor builtin-demo \
  --payload '{"demo":"matmul","size":256,"useWebGpu":true}' \
  --require-webgpu \
  --min-gpu-gflops 100 \
  --tag gpu-eval \
  --json
```

Example output:

```json
{
  "job": {
    "id": "job_9a7b...",
    "name": "matmul-smoke",
    "status": "pending",
    "priority": 0,
    "totalTasks": 1,
    "pendingTasks": 1,
    "leasedTasks": 0,
    "completedTasks": 0,
    "failedTasks": 0,
    "cancelledTasks": 0,
    "createdAt": 1766754010000,
    "updatedAt": 1766754010000
  },
  "tasks": [
    {
      "id": "tsk_4f2c...",
      "jobId": "job_9a7b...",
      "key": "task-0",
      "executor": "builtin-demo",
      "status": "pending",
      "attempts": 0,
      "maxAttempts": 3,
      "timeoutMs": 300000,
      "progress": 0
    }
  ]
}
```

---

### `jobs`

List all jobs ordered from newest to oldest.

```bash
tabgrid jobs --json
```

Example output:

```json
{
  "jobs": [
    {
      "id": "job_9a7b...",
      "name": "matmul-smoke",
      "status": "running",
      "totalTasks": 1,
      "pendingTasks": 0,
      "leasedTasks": 1,
      "completedTasks": 0,
      "failedTasks": 0,
      "cancelledTasks": 0
    }
  ]
}
```

---

### `status <jobId>`

Inspect a single job and all of its tasks (status, worker assignment, progress,
checkpoint sequence/units/stage/`(resumed)` marker, goal ETA, attempts, timing,
and errors).

```bash
tabgrid status job_9a7b... --json
```

---

### `wait <jobId>`

Block until the job reaches a terminal status (`completed`, `failed`, or
`cancelled`), or until `--timeout` seconds elapse.

Flags: `--timeout <seconds>` (`300`), `--poll <ms>` (`1000`).

```bash
tabgrid wait job_9a7b... --timeout 600 --poll 1000 --json
```

Returns exit code `0` if `status === "completed"`, or `1` if failed, cancelled,
or timed out (`{"timedOut": true, ...}`).

---

### `results <jobId>`

Fetch completed, failed, and cancelled task results. Pass `--out <file.jsonl>`
to stream newline-delimited JSON directly to disk.

```bash
tabgrid results job_9a7b... --json
tabgrid results job_9a7b... --out results.jsonl --json
```

Example output with `--out`:

```json
{"ok":true,"jobId":"job_9a7b...","status":"completed","count":1,"out":"/path/to/results.jsonl"}
```

---

### `cancel <jobId>`

Cancel all `pending` and `leased` tasks in a job and emit `task.cancelled`
events over SSE so subscribed browsers abort active work.

```bash
tabgrid cancel job_9a7b... --json
```

Example output:

```json
{
  "ok": true,
  "job": {
    "id": "job_9a7b...",
    "status": "cancelled",
    "cancelledTasks": 1
  }
}
```

---

## Sample AI Agent Workflow

```bash
set -euo pipefail
export TABGRID_URL="http://coordinator.local:8765"

# 1. Confirm at least one WebGPU node is online before submitting GPU work
GPU_COUNT=$(tabgrid nodes --json | node -e "
  const { workers } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
  console.log(workers.filter(w => w.status !== 'offline' && w.capabilities.webgpu).length);
")
test "$GPU_COUNT" -ge 1

# 2. Generate a JobSpec from an external manifest and pipe straight into enqueue
JOB_ID=$(node examples/omr-batch/generate_omr_job.mjs \
  --manifest pages.jsonl \
  --name "agent-batch-01" \
  --assets-base-url "$TABGRID_URL/assets" \
  --require-webgpu \
  | tabgrid enqueue - --json \
  | node -e "console.log(JSON.parse(require('fs').readFileSync(0,'utf8')).job.id);")

# 3. Wait for completion and save JSONL outputs for downstream grading
tabgrid wait "$JOB_ID" --timeout 1800 --json
tabgrid results "$JOB_ID" --out agent-batch-01.jsonl --json
```
