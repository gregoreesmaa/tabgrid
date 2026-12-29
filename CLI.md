# TabGrid CLI Reference

The `tabgrid` CLI (`packages/coordinator/dist/cli.js`, or `npm run tabgrid -- <command>`) is designed for both human operators and autonomous AI agents. Pass `--json` to any command to emit structured JSON (or NDJSON event streams for `join --json`) on stdout.

## Global Options

| Flag | Env Var | Default | Description |
| --- | --- | --- | --- |
| `--url <url>` | `TABGRID_URL` | `http://127.0.0.1:8765` | Coordinator base URL |
| `--auth-token <secret>` | `TABGRID_AUTH_TOKEN` or `TABGRID_TOKEN` | – | Bearer token sent as `Authorization: Bearer <secret>` (or enforced by `serve`) |
| `--insecure` | `TABGRID_INSECURE=1` | `false` | Disable TLS certificate verification for self-signed LAN certificates |
| `--json` | – | `false` | Emit structured JSON output on stdout |
| `-v`, `--version` | – | `false` | Print the TabGrid CLI version and exit |
| `-h`, `--help` | – | `false` | Show help text (or JSON command list with `--json`) |

Exit code is `0` on success and `1` on errors, timeouts, or non-`completed` terminal job statuses in `wait` / `enqueue --wait` (`train --wait` forwards the remote command's exit code on completion, or `1` if failed/timed out). For `join` / `subscribe`, exit code `75` (`TABGRID_RESTART_EXIT_CODE`) signals the `/join.sh` / `/join.ps1` supervisor wrapper to fetch the latest bundle and restart cleanly.

When connecting through Cloudflare Access, CLI workers (`join`, `/join.sh`, `/join.ps1`, and CLI diagnostics) automatically read `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` from the environment and attach `CF-Access-Client-Id` / `CF-Access-Client-Secret` headers to same-origin coordinator requests.

---

## Commands

### `serve`

Start the HTTP/HTTPS/SSE coordinator server, SQLite WAL database, static asset host, and built SolidJS WebUI.

| Flag | Env Var | Default | Description |
| --- | --- | --- | --- |
| `--host <addr>` | `TABGRID_HOST` | `0.0.0.0` | Network interface to bind |
| `--port <port>` | `TABGRID_PORT` | `8765` | HTTP/SSE listen port (`0`–`65535`) |
| `--db <path>` | `TABGRID_DB` | `./tabgrid.db` | SQLite WAL database file path |
| `--assets <dir>` | `TABGRID_ASSETS` | `./assets` | Static assets directory served at `/assets/*` |
| `--ui <dir>` | `TABGRID_UI` | `./packages/ui/dist` | Built WebUI static directory |
| `--auth-token <secret>` | `TABGRID_AUTH_TOKEN` / `TABGRID_TOKEN` | – | Require SHA-256 constant-time `Authorization: Bearer <secret>` on protected API & worker routes |
| `--cors-origin <origin>` | `TABGRID_CORS_ORIGIN` | Same-origin (no wildcard) | Explicit `Access-Control-Allow-Origin` header value (e.g. `https://app.local` or `*`) |
| `--trust-proxy` | `TABGRID_TRUST_PROXY=1` | `false` | Trust `X-Forwarded-Proto` when behind a TLS-terminating reverse proxy |
| `--coop-coep` | `TABGRID_COOP_COEP=1` | `false` | Send `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` for `SharedArrayBuffer` |
| `--reaper-interval-ms <ms>` | `TABGRID_REAPER_INTERVAL_MS` | `5000` | Background lease/worker expiration reaper and stale-offline worker pruning (`24h` default retention) interval in milliseconds (`>= 0`) |
| `--tls-cert <path>` | `TABGRID_TLS_CERT` | – | Path to PEM TLS certificate (must be paired with `--tls-key`) |
| `--tls-key <path>` | `TABGRID_TLS_KEY` | – | Path to PEM TLS private key (must be paired with `--tls-cert`) |
| `--https-port <port>` | `TABGRID_HTTPS_PORT` | `8443` | Native HTTPS port when TLS cert/key are provided |
| `--asset-token-secret-file <path>` | `TABGRID_ASSET_TOKEN_SECRET_FILE` | `<dbDir>/secrets/asset_hmac.key` | Persistent HMAC secret file (`[current, previous]` rotation) for `tgcap_v1.` tokens; `TGE1` AES keys remain RAM-only |
| `--completed-job-retention-days <N>` | `TABGRID_COMPLETED_JOB_RETENTION_DAYS` | `14` (`0` for `:memory:`) | Auto-prune terminal (`completed`/`cancelled`/`failed`) jobs older than `N` days (`0` disables) |

Supply `--tls-cert` and `--tls-key` together to serve native HTTPS alongside HTTP. Remote LAN browsers require a secure context (`https://`) to enable **WebGPU**, **OPFS**, **Screen Wake Lock**, **WebNN**, and **`crypto.subtle`** SHA-256 verification.

```bash
# Standard local/LAN coordinator
tabgrid serve --host 0.0.0.0 --port 8765 --assets ./assets --db ./tabgrid.db --json

# Authenticated dual HTTP + native HTTPS coordinator
tabgrid serve --host 0.0.0.0 --port 8765 \
  --auth-token "$(openssl rand -hex 32)" \
  --tls-cert ./certs/lan.pem --tls-key ./certs/lan-key.pem --https-port 8443 \
  --assets ./assets --db ./tabgrid.db --json
```

Example startup JSON output:

```json
{
  "ok": true,
  "url": "http://127.0.0.1:8765",
  "httpsUrl": "https://127.0.0.1:8443",
  "host": "0.0.0.0",
  "port": 8765,
  "httpsPort": 8443,
  "db": "/path/to/tabgrid.db",
  "assetsDir": "/path/to/assets",
  "uiDistDir": "/path/to/packages/ui/dist"
}
```

---

### Zero-Clone Terminal Join (No Repo Required)

Any machine with Node.js (`>= 20`) can join a running coordinator in one command without cloning the repository or installing npm packages:

```sh
# Linux / macOS
curl -fsSL http://<host>:8765/join.sh | sh

# Pass worker flags through to join.mjs
curl -fsSL http://<host>:8765/join.sh | sh -s -- --name linux-box --concurrency 4 --gpu-concurrency 1 --tag cpu
```

```powershell
# Windows PowerShell
irm http://<host>:8765/join.ps1 | iex
```

The coordinator also serves the self-contained single-file ESM bundle directly at `GET /join.mjs` with `globalThis.__TABGRID_DEFAULT_URL__` pre-populated from the request origin (`Host` and, when `--trust-proxy` is enabled, `X-Forwarded-Proto`). For local/private HTTPS origins, `/join.sh` and `/join.ps1` automatically pass `--insecure` for self-signed LAN certificates. Both wrappers run a supervisor loop that:
- Automatically re-fetches `/join.mjs?t=<timestamp>` and restarts after `1s` whenever the worker drains and exits with code **`75`** (`TABGRID_RESTART_EXIT_CODE`, triggered by `tabgrid reload` / `worker.reload` or a coordinator `buildVersion` change).
- Automatically recovers from unexpected worker crashes (non-`0` / non-`75` exits, excluding `130`/`143` in `/join.sh`) using exponential backoff (`2s` -> `4s` -> ... capped at `30s`) and re-fetches the latest `/join.mjs`.
- Forwards `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` as `CF-Access-Client-Id` / `CF-Access-Client-Secret` headers when fetching `/join.mjs` and connecting to the coordinator.

All `/api/*` and `/join.*` responses include `X-Frame-Options: DENY` and `X-Content-Type-Options: nosniff`.

---

### `join` (alias: `subscribe`)

Subscribe the current terminal machine (desktop, laptop, Linux server, or CI runner) as a headless worker node.

| Flag | Default | Description |
| --- | --- | --- |
| `--url <url>` | `TABGRID_URL` or `http://127.0.0.1:8765` | Coordinator URL |
| `--auth-token <secret>` | `TABGRID_AUTH_TOKEN` / `TABGRID_TOKEN` | Bearer token for authenticated coordinators |
| `--name <host>` | `os.hostname()` | Display name for this worker |
| `--concurrency <N>` | `1` | Total concurrent task lanes (`>= 1`) |
| `--gpu-concurrency <N>` | Auto (`1` if GPU present) | Maximum concurrent GPU tasks (`>= 0`; `0` disables claiming GPU tasks; enforces GPU lane mutual exclusion via `allowGpu: false` when saturated) |
| `--ephemeral-id` | `false` (or `TABGRID_EPHEMERAL_ID=1`) | Generate a fresh random worker ID instead of persisting/reusing `~/.tabgrid/worker-id-<safeName>.json` |
| `--allow-remote-js-modules` | `false` | Opt-in to allow executing remote `http:` / `https:` `js-module` entrypoints in this Node process (see security note below) |
| `--allow-trusted-commands` | `false` (or `TABGRID_ALLOW_TRUSTED_COMMANDS=1`) | Opt-in to execute trusted native `command` tasks (`CommandExecutor`, sets `commandExec: true` and adds `trusted-cmd` tag) |
| `--allow-cmd <csv>` | – | Repeatable or comma-separated executable basename allowlist for `command` tasks (standalone `/join.mjs` also accepts `--allowed-command-prefixes` / `TABGRID_ALLOWED_COMMAND_PREFIXES`) |
| `--tag <t>` | – | Custom capability tag (repeatable or comma-separated) |
| `--no-benchmark` | `false` | Skip startup CPU/GPU GFLOPS micro-benchmarks |
| `--insecure` | `false` | Skip TLS certificate validation for self-signed LAN certs |
| `--json` | `false` | Stream NDJSON lifecycle, activity, telemetry, and shutdown events |

**Automatic Hardware, Native GPU, & Python ML Detection:**
- Probes native OS CPU cores (`os.cpus()`), RAM (`os.totalmem()`), disk space (`fs.statfsSync()`), WASM SIMD, host battery status (Linux sysfs / macOS `pmset`), worker code hash (`workerVersion` as `cli-<8hex>`), persistent worker ID (`~/.tabgrid/worker-id-<safeName>.json`, unless `--ephemeral-id` is set), and optional CPU/GPU GFLOPS micro-benchmarks.
- Automatically runs `nvidia-smi` (2 s timeout, silent fallback if absent) to detect local NVIDIA GPUs, populating `gpuVendor: "nvidia"`, `gpuRenderer: "<GPU Name>"`, `nativeGpuBackends: ["cuda"]`, and capability tags `nvidia`, `cuda`, and `vram-<N>gb`.
- On macOS, probes Apple Silicon via `sysctl` (`machdep.cpu.brand_string`, `hw.memsize`, with `system_profiler SPDisplaysDataType` fallback), populating `gpuVendor: "apple"`, `gpuRenderer`, `unifiedMemoryMb`, `nativeGpuBackends` (`metal`, `mps`), and tags `apple-silicon`, `metal`, `mps`.
- Auto-discovers Python ML environments (`detectPythonMlEnvironment`) in strict priority order: `TABGRID_PYTHON`, `~/.tabgrid-venv/bin/python` (or `~/.tabgrid-venv/Scripts/python.exe` on Windows), `python3`, and `python`. Probes `torch` (including `cuda` and `mps`), `mlx`, and `onnxruntime`, populating `capabilities.python` (`path`, `version`, `packages`), `mlFrameworks`, and forwarding `TABGRID_PYTHON` into `command` tasks; when `mlx` is found, also adds `mlx` to `nativeGpuBackends` and `tags`.
- Optionally loads native `webgpu` (Dawn) and `onnxruntime-node` (`coreml`, `cuda`, `tensorrt`, `directml`, `cpu`, adding `onnxruntime` to `mlFrameworks`) if installed in the environment.
- Automatically appends `node-cli` and CPU architecture (e.g., `x64`, `arm64`) tags.

> **Security Note:** On Node CLI workers, `js-module` executors run with **full host OS user privileges**. Remote `js-module` URLs are blocked by default unless you explicitly pass `--allow-remote-js-modules` on a trusted coordinator.

Send `SIGINT` (`Ctrl+C`) or `SIGTERM` to drain in-flight tasks and mark the worker offline cleanly.

```bash
tabgrid join --url http://coordinator.local:8765 --name gpu-box --concurrency 4 --gpu-concurrency 1 --tag linux,workstation
tabgrid subscribe --url https://coordinator.local:8443 --insecure --no-benchmark --json
```

Example NDJSON output (`--json`):

```json
{"event":"subscribed","timestamp":1766754000000,"url":"http://coordinator.local:8765","worker":{"id":"wrk_91ab...","name":"gpu-box","status":"online"},"concurrency":4,"gpuConcurrency":1,"capabilities":{"webgpu":false,"shaderF16":false,"maxBufferSize":0,"wasmSimd":true,"cores":16,"memoryGb":64,"opfs":false,"wakeLock":false,"platform":"linux","gpuVendor":"nvidia","gpuRenderer":"NVIDIA GeForce RTX 4080","npu":false,"diskQuotaBytes":1000000000000,"diskAvailableBytes":640000000000,"cpuGflops":28.4,"gpuGflops":0,"tags":["node-cli","x64","nvidia","cuda","vram-16gb","linux","workstation"]}}
{"event":"activity","timestamp":1766754002100,"level":"success","message":"Completed task \"task-0\" in 18ms","taskId":"tsk_4f2c...","jobId":"job_9a7b...","durationMs":18}
{"event":"draining","timestamp":1766754010000,"reason":"SIGINT","workerId":"wrk_91ab..."}
{"event":"stopped","timestamp":1766754010020,"workerId":"wrk_91ab..."}
```

---

### `enqueue`

Submit a `JobSpec` JSON file (`<file.json>`), read a `JobSpec` from stdin (`-`), or submit a quick single-task job via CLI flags.

Quick-enqueue flags:
- `--name <str>` (required when no file is provided)
- `--executor <js-module|wasm-kernel|webgpu-compute|onnx-runtime|builtin-demo>` (required)
- `--entrypoint <url>`
- `--payload <json>` (JSON object, defaults to `{}`)
- `--require-webgpu`, `--require-f16`, `--require-wasm-simd`, `--require-npu`
- `--min-cores <N>`, `--min-ram <N>`, `--min-buffer-bytes <N>`, `--min-disk-bytes <N>`
- `--min-cpu-gflops <N>`, `--min-gpu-gflops <N>`
- `--tag <t>` (repeatable or comma-separated)
- `--owner <agentId>` (attach job ownership metadata `owner` / `metadata.owner`)
- `--priority <N>`, `--max-attempts <N>`, `--timeout-ms <N>`
- `--wait` (block until job reaches terminal status), `--timeout <sec>` (`300`), `--poll <ms>` (`1000`)

```bash
# From file or stdin
tabgrid enqueue examples/js-module-hello/job.json --json
cat job.json | tabgrid enqueue - --wait --timeout 600 --json

# Quick single-task enqueue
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

### `train`

Enqueue a trusted native OS command or ML training job (`executor: "command"` with `requireCommand: true`) onto opt-in `--allow-trusted-commands` CLI workers.

| Flag | Default | Description |
| --- | --- | --- |
| `--cmd "<program>"` | *(required)* | Program to execute; split into `command` + `args` using shell-like quote/escape rules when `--args` is omitted |
| `--args "<arg1> ..."` | – | Explicit argument string (keeps `--cmd` intact as the executable path, useful for paths with spaces) |
| `--cwd <dir>` | Worker CWD | Working directory on the executing worker |
| `--tags <csv>` / `--tag <t>` | – | Required worker tags (repeatable or comma-separated, e.g. `--tags cuda,mlx`) |
| `--gpu` | `false` | Set `requirements.requireNativeGpu: true` to target workers with detected native GPU backends |
| `--timeout <sec>` | `300` (for `--wait`) | Command and task timeout in seconds (`timeoutMs = round(sec * 1000)`, task timeout capped at `86400s`), plus `--wait` deadline |
| `--name <name>` | `train:<basename>` | Custom job display name |
| `--owner <agentId>` | – | Attach job ownership metadata (`owner` / `metadata.owner`) |
| `--wait` | `false` | Block until terminal status, print `lastMetrics` / `stdoutTail` / `stderrTail`, and exit with the remote command's exit code |
| `--poll <ms>` | `1000` | Poll interval in milliseconds when `--wait` is set (`>= 10`) |
| `--json` | `false` | Emit structured JSON output |

```bash
tabgrid train \
  --cmd python \
  --args "train.py --epochs 10 --batch-size 64" \
  --cwd /srv/models/run1 \
  --tags cuda \
  --gpu \
  --owner agent-trainer \
  --timeout 3600 \
  --name "resnet-finetune" \
  --wait \
  --json
```

**Structured Result Output (`TABGRID_RESULT_DIR`):** Every `command` / `train` execution receives a unique temporary directory in `TABGRID_RESULT_DIR`. If the child process writes valid JSON to `$TABGRID_RESULT_DIR/result.json` (regular non-symlink file), the worker reads it before cleanup and attaches it as `structuredResult` on the task result.

---

### `run <entrypoint>`

Zero-ceremony one-command execution for `.py`, `.mjs`/`.js`, `.onnx`, and `.wasm` entrypoints. Automatically detects the executor from the file extension, resolves a `WorkloadProfile`, hashes and uploads local entrypoints and `--asset` files to `/api/assets` CAS (skipping uploads during `--dry-run-plan`), expands `--shards`, and submits (or plans) the job.

| Flag | Default | Description |
| --- | --- | --- |
| `--profile <name>` | `auto` | Workload profile preset (see [Workload Profiles](#workload-profiles)) |
| `--shards <auto\|N>` | `1` for `.py`; `auto` for others | Fixed shard count (`1`–`10000`) or `auto` (`clamp(eligibleWorkers * 2, 1, 64)`) |
| `--asset <spec>` | – | Repeatable asset: `<localPath>`, `<id>=<localPath>`, or `<id>=<http(s)://url>` |
| `--name <str>` | `run:<basename>` | Custom job display name |
| `--cwd <dir>` | Worker CWD | Working directory on executing worker (`.py` / `command` tasks) |
| `--env <KEY=VAL>` | – | Repeatable environment variable injected into task payloads |
| `--tag <t>` / `--tags <csv>` | – | Required worker capability tags (repeatable or comma-separated) |
| `--owner <agentId>` | – | Attach job ownership metadata (`owner` / `metadata.owner`) |
| `--priority <N>` | `0` | Job and task scheduling priority |
| `--max-attempts <N>` | `3` | Maximum execution attempts per shard (`1`–`100`) |
| `--timeout <sec>` | `300` (for `--wait`) | Per-task timeout (`<= 86400s`) and `--wait` deadline in seconds |
| `--poll <ms>` | `1000` | Poll interval in milliseconds when `--wait` is set (`>= 10`) |
| `--wait` | `false` | Block until terminal status and print task results/errors |
| `--dry-run-plan` | `false` | Preview the fleet makespan plan via `POST /api/scheduler/plan` without uploading assets or creating a job |
| `--json` | `false` | Emit structured JSON output |
| `-- <script-args...>` | – | Pass trailing arguments through to the entrypoint (`args`) |

**Extension & Shard Mapping:**
- `.py` -> `command` (`python <script>`, default profile `python-ml`, injects `TABGRID_SHARD_INDEX` and `TABGRID_SHARD_COUNT` into `env`)
- `.mjs` / `.js` -> `js-module` (default profile `cpu-light`, or `wasm-cpu` when a `.wasm` asset is attached)
- `.onnx` -> `onnx-runtime` (entrypoint uploaded as CAS asset id `model`, default profile `onnx-web`)
- `.wasm` -> `wasm-kernel` (entrypoint uploaded as CAS asset id `kernel-wasm`, default profile `wasm-cpu`)

```bash
# Run a 4-shard Python job and wait for completion
tabgrid run ./train_eval.py --profile python-ml --shards 4 --asset weights=./model.safetensors --wait -- --epochs 5

# Auto-shard a browser/edge ONNX inference script and preview the makespan plan first
tabgrid run ./model.onnx --profile gpu-infer --shards auto --dry-run-plan
tabgrid run ./infer.mjs --profile auto --shards auto --asset model=./model.onnx --wait --json
```

#### Workload Profiles

| Profile | Default Requirements | Preferred Executors | Intended Use |
| --- | --- | --- | --- |
| `auto` | `{}` | `webgpu-compute`, `onnx-runtime`, `wasm-kernel`, `js-module`, `command`, `builtin-demo` | Balanced default when no specific hardware bias is needed |
| `cpu-light` | `{}` | `js-module`, `wasm-kernel`, `builtin-demo`, `command` | Lightweight parallel tasks favoring browser CPUs & WASM SIMD |
| `cpu-heavy` | `minCores: 4`, `minMemoryGb: 4` | `command`, `wasm-kernel`, `js-module`, `builtin-demo` | Compute-bound CPU workloads preferring native CLI nodes |
| `gpu-infer` | `webgpu: true` (omitted if `requireNativeGpu: true`) | `webgpu-compute`, `onnx-runtime`, `command`, `js-module` | GPU/NPU inference across WebGPU tabs and native GPUs |
| `gpu-train` | `requireNativeGpu: true`, `minCores: 4`, `minMemoryGb: 8` | `command`, `onnx-runtime`, `webgpu-compute` | Heavy training workloads pinned to native CUDA/MPS/MLX nodes |
| `onnx-web` | `webgpu: true`, `wasmSimd: true` | `onnx-runtime`, `js-module`, `webgpu-compute`, `wasm-kernel` | Cross-device ONNX Runtime inference on WebGPU/NPU/WASM |
| `wasm-cpu` | `wasmSimd: true`, `minCores: 2` | `wasm-kernel`, `js-module`, `builtin-demo` | Portable SIMD-accelerated WebAssembly CPU kernels |
| `python-ml` | `requireCommand: true`, `minMemoryGb: 4` | `command`, `onnx-runtime` | Python ML scripts targeting `--allow-trusted-commands` workers |

When assets include `sizeBytes`, `expandWorkloadProfile` also derives a default `minAssetBudgetMb` floor unless explicitly overridden.

---

### `cloud-bridge`

Run a ToS-safe host-side cloud batch bridge locally against the coordinator. Zero persistent worker daemons are placed inside Colab, Kaggle, or Modal VMs: each batch provisions a single one-shot official CLI execution (`colab`, `kaggle`, or `modal`), runs `tabgrid_cloud_runner.py` (pure Python 3 stdlib + optional `cryptography`), and tears down immediately on drain.

| Flag | Env Var | Default | Description |
| --- | --- | --- | --- |
| `--provider <name>` | – | *(required)* | Cloud provider: `colab`, `kaggle`, or `modal` |
| `--gpu <variant>` | – | Provider default | Target accelerator (`H100`, `A100`, `A10G`, `L4`, `T4`) |
| `--high-mem` | – | `false` | Request Colab high-RAM shape (omitted on `L4`; auto-retries without on shape errors) |
| `--worker-id <id>` | – | `wrk_cloud_<provider>_<gpu>` | Deterministic virtual worker ID across standing bridge restarts |
| `--name <workerName>` | – | Auto | Display name for the virtual cloud bridge worker |
| `--coalesce-batch <N>` | – | `4` | Max same-job shards coalesced into one VM boot (`1`–`64`) |
| `--public-url <url>` | – | `--url` | External coordinator URL (e.g. `https://tabgrid.eesmaa.eu`) used by cloud VMs while control traffic stays local |
| `--cli-bin <path>` | `TABGRID_COLAB_BIN` | Auto-resolved | Explicit path to `colab`, `kaggle`, or `modal` CLI binary |
| `--kaggle-user <user>` | `KAGGLE_USERNAME` | – | Kaggle username for `<user>/<slug>` kernel IDs |
| `--max-slots <N>` | – | `1` | Max concurrent active Colab assignments (`1`–`16`) |
| `--freeze-provider <name>` | `TABGRID_CLOUD_FREEZE` | `colab` through `2027-01-01T00:00:00+02:00` | Freeze provider allocations until `--until <ISO8601>` |
| `--until <ISO8601>` | `TABGRID_CLOUD_FREEZE` | `2027-01-01T00:00:00+02:00` | Expiration timestamp for `--freeze-provider` |
| `--encrypt-assets` | – | `false` | Force per-job `TGE1` AES-256-GCM envelope encryption for all batch assets |
| `--timeout <sec>` | – | Provider default | Batch execution timeout in seconds |
| `--poll <ms>` | – | Provider default | Claim/status poll interval in milliseconds (`>= 10`) |
| `--tag <t>` / `--tags <csv>` | – | – | Extra capability tags on the virtual bridge worker |
| `--once` | – | `false` | Run a single claim/batch cycle and exit |
| `--json` | – | `false` | Emit structured JSON output |

```bash
# Start a Modal L4 host-side bridge pointing cloud VMs at the Cloudflare tunnel
tabgrid cloud-bridge --provider modal --gpu L4 --coalesce-batch 4 \
  --url http://127.0.0.1:8765 --public-url https://tabgrid.eesmaa.eu

# Opt a job into cloud bursting (routine LAN jobs never spill to cloud workers)
tabgrid run ./train.py --profile python-ml --allow-cloud-burst --tag modal-l4 --shards 4 --wait
```

> **Mandatory December 2026 Colab Freeze:** `colab` allocations are blocked by default until `2027-01-01T00:00:00+02:00` (`DEFAULT_COLAB_FREEZE_UNTIL`) to prevent accidental CU burn.

---

### `assets`

Manage zero-copy local asset registration and TTL/GC pruning (strict loopback-only endpoints; proxied Cloudflare headers are rejected with `403`).

```bash
# Register an existing local immutable shard without copying into assets/cas/
tabgrid assets register-local D:\tmp\shard_0000.tar --ttl 24h --verify-sha256 --json

# Dry-run or execute asset/upload garbage collection (never deletes external local-ref files)
tabgrid assets prune --expired-only --dry-run --json
tabgrid assets prune --older-than 7d --json
```

---

### `plan <file|->`

Run a dry-run HEFT/Min-Min makespan simulation (`POST /api/scheduler/plan`) for a `JobSpec` JSON file (or `-` from stdin) against the live fleet and EWMA throughput statistics, without creating a job.

```bash
tabgrid plan examples/js-module-hello/job.json
cat job.json | tabgrid plan - --json
```

Reports `predictedMakespanMs`, `fifoMakespanMs`, `speedupRatio`, `scheduledTaskCount`, `computeTimeMs`, per-worker task start/end assignments, any simulated `stragglerHolds`, and `unschedulableTaskKeys` (exiting with code `1` if any task is unschedulable).

---

### `jobs`

List all jobs ordered from newest to oldest.

```bash
tabgrid jobs
tabgrid jobs --json
```

---

### `status <jobId>`

Inspect a single job and all of its tasks (status, worker assignment, progress, checkpoint sequence/units/stage/`(resumed)` marker, goal ETA, attempts, timing, and errors). Pass `--logs` to pull live or stored task logs alongside task status.

```bash
tabgrid status job_9a7b...
tabgrid status job_9a7b... --logs --json
```

---

### `logs <jobId|taskId>`

Fetch live (via on-demand coordinator telemetry pull for leased tasks) or stored stdout/stderr tails, structured `logs`, `metrics`, `goal`, and worker `vitals` for a task or job.

Flags:
- `--task <taskId|key>` (filter to a specific task when `<id>` is a job ID)
- `--tail <lines>` (retain only the last `N` lines of stdout/stderr/logs)
- `--json`

```bash
tabgrid logs job_9a7b... --tail 50
tabgrid logs job_9a7b... --task task-0 --json
tabgrid logs tsk_4f2c... --json
```

---

### `wait <jobId>`

Block until the job reaches a terminal status (`completed`, `failed`, or `cancelled`), or until `--timeout` seconds elapse.

Flags: `--timeout <seconds>` (`300`), `--poll <ms>` (`1000`, must be `>= 10`).

```bash
tabgrid wait job_9a7b... --timeout 600 --poll 1000 --json
```

Returns exit code `0` if `status === "completed"`, or `1` if `failed`, `cancelled`, or timed out (`{"timedOut": true, ...}`).

---

### `results <jobId>`

Fetch completed, failed, and cancelled task results. Pass `--out <file.jsonl>` to write newline-delimited JSON directly to disk.

```bash
tabgrid results job_9a7b... --json
tabgrid results job_9a7b... --out results.jsonl --json
```

Example output with `--out`:

```json
{"ok":true,"jobId":"job_9a7b...","status":"completed","count":8,"out":"/path/to/results.jsonl"}
```

---

### `cancel <jobId>`

Cancel all `pending` and `leased` tasks in a job and broadcast `task.cancelled` events over SSE so active workers abort cleanly.

```bash
tabgrid cancel job_9a7b... --json
```

---

### `delete <jobId>`

Permanently delete a job and its associated tasks from the SQLite database (`DELETE /api/jobs/:id[?force=1]`). By default, active (`pending` or `running`) jobs return HTTP `409` unless `--force` is passed (which cancels active tasks and deletes the job atomically).

Flags:
- `--force` (cancel an active job before deleting it)

```bash
tabgrid delete job_9a7b... --json
tabgrid delete job_9a7b... --force --json
```

---

### `prune`

Prune historical terminal (`completed`, `failed`, or `cancelled`) jobs older than a retention window from the coordinator database (`POST /api/jobs/prune`).

Flags:
- `--older-than <duration>` (e.g., `30m`, `24h`, `7d`, `30d`, epoch ms, or ISO date; defaults to `24h`)

```bash
tabgrid prune --json
tabgrid prune --older-than 7d --json
```

---

### `nodes`

List all registered/connected worker nodes, worker versions (`VERSION` column from `capabilities.workerVersion`), reported capabilities, live telemetry (`RTT`, `RATE` in tasks/min with active/max lanes), and current `GOAL` progress/stage.

```bash
tabgrid nodes
tabgrid nodes --json
```

Stale `offline` workers are automatically pruned by the coordinator reaper after `24h` (`staleOfflineWorkerRetentionMs`), or can be deleted/pruned immediately via `tabgrid workers prune` or the REST API (`DELETE /api/workers/:id[?force=1]` and `POST /api/workers/prune` – see [docs/protocol.md](docs/protocol.md)).

---

### `fleet`

Print a 1-call cluster summary combining online workers (including CPU/GPU GFLOPS, capabilities, and tags), aggregate fleet GFLOPS, active jobs (with `owner`), and current queue depth (`pendingTasks` / `leasedTasks`).

```bash
tabgrid fleet
tabgrid fleet --json
```

---

### `workers prune`

Prune `offline` worker records from the coordinator database (`POST /api/workers/prune`).

Flags:
- `--older-than <duration>` (e.g., `30m`, `24h`, `7d`, epoch ms, or ISO date; omit to prune all offline workers)
- `--json`

```bash
tabgrid workers prune --json
tabgrid workers prune --older-than 24h --json
```

---

### `telemetry <workerId>`

Query `GET /api/workers/:id/telemetry` and print recent runner performance samples (`Timestamp`, `Conn`, `Lanes`, `CPU%`, `Heap MB`, `Tasks/min`, `Avg ms`, `P95 ms`, `RTT ms`, `Battery`, and `Goal`).

Flags: `--since <30m|1h|24h|7d|ISO|<epochMs>>`, `--limit <N>` (`50`), `--json`.

```bash
tabgrid telemetry wrk_1c9e... --since 1h --limit 50
tabgrid telemetry wrk_1c9e... --json
```

---

### `metrics`

Query `GET /api/metrics` and print a cluster summary header plus a per-device historical leaderboard (`Device`, `Completed`, `Failed`, `Share %`, `Avg ms`, `P95 ms`, `Total Compute`, `Tasks/min`).

Flags: `--since <30m|1h|24h|7d|ISO|<epochMs>>`, `--worker <id>`, `--job <id>`, `--limit <N>` (`20`), `--json`.

```bash
tabgrid metrics --since 24h
tabgrid metrics --since 7d --worker wrk_1c9e... --limit 20 --json
```

---

### `history`

Query `GET /api/metrics` and print a chronological task execution ledger (`Timestamp`, `Device`, `Executor`, `Task`, `Status`, `Duration ms`).

Flags: `--limit <N>` (`50`), `--worker <id>`, `--job <id>`, `--since <30m|1h|24h|7d|ISO|<epochMs>>`, `--json`.

```bash
tabgrid history --limit 50 --since 24h
tabgrid history --worker wrk_1c9e... --job job_9a7b... --json
```

---

### `errors` (alias: `diagnostics`)

Query `GET /api/diagnostics` to inspect unified diagnostic and error events captured from browser UI tabs, engines, executors, CLI runners, and coordinator 5xx responses.

Flags:
- `--source <ui|cli|engine|executor|coordinator>`
- `--level <info|warn|error>`
- `--worker <workerId>`
- `--since <30m|1h|24h|7d|ISO|<epochMs>>`
- `--limit <N>` (`50`, max `500`)
- `--json`

```bash
tabgrid errors --level error --since 24h
tabgrid diagnostics --source ui --limit 25 --json
```

---

### `reload`

Broadcast a `worker.reload` SSE event (`POST /api/workers/reload`) to instruct connected browser tabs and CLI workers to reload cleanly (for example, after deploying an updated UI bundle). Accepts an optional positional `<workerId|all>` or `--worker <workerId>`.

Flags:
- `--worker <workerId>` (target a single worker; omit or pass `all` to reload all connected clients)
- `--when-idle` (defer reload until in-flight tasks finish)
- `--hard` (set `mode: "hard"` for forced reload)
- `--reason "<text>"` (optional human-readable reason)
- `--json`

```bash
tabgrid reload --reason "Updated WebUI bundle" --json
tabgrid reload --when-idle --hard --reason "Kernel upgrade" --json
tabgrid reload --worker wrk_1c9e... --reason "Refresh stale tab" --json
```

---

### `--version` (`-v`)

Print the TabGrid package version (`tabgrid <version>`, or `{"name":"@tabgrid/coordinator","version":"..."}` with `--json`) and exit `0`.

```bash
tabgrid --version
tabgrid --version --json
```

---

## Content-Addressed Assets (CAS) & Binary Task Artifacts

When `--assets` is configured on `tabgrid serve`, the coordinator exposes HTTP endpoints for uploading reusable inputs and downloading binary task outputs without embedding large payloads in JSON:

- **Content-Addressed Asset Store (`POST /api/assets`, `GET|HEAD /api/assets/cas/:sha256`):**
  Stream raw bytes up to `256 MiB` (default). The coordinator computes the SHA-256 digest atomically, deduplicates identical payloads (`201 Created` on new upload, `200 OK` with `deduplicated: true` on hit), and serves content at `/api/assets/cas/<sha256>` with `ETag: "<sha256>"`, `X-TabGrid-Sha256`, and Zero-CDN-Cache headers (`Cache-Control: no-store, no-cache, must-revalidate, private, max-age=0`, `CDN-Cache-Control: no-store`, `Cloudflare-CDN-Cache-Control: no-store`, `X-Robots-Tag: noindex, noai, noimageai`) so edge CDNs never cache private model weights or datasets.

- **Chunked Multipart CAS Uploads (`<= 32 MiB` parts, Cloudflare-safe):**
  - `POST /api/assets/upload/init` -> `{ uploadId, maxPartBytes, expiresAt }` (body: `{ partSizeBytes?, totalSizeBytes?, expectedSha256?, ttlMs?, filename?, jobId? }`)
  - `PUT /api/assets/upload/:uploadId/:partNumber` -> `{ uploadId, partNumber, bytes, sha256 }` (optional `X-Part-Sha256` verification)
  - `POST /api/assets/upload/:uploadId/complete` -> `{ sha256, bytes, url, deduplicated, partCount, expiresAt? }` (streaming O(1) RAM assembly)
  - `DELETE /api/assets/upload/:uploadId` -> cleans up staged parts

- **Scoped Per-Job HMAC Capability Tokens & Local Asset Control (strict loopback-only):**
  - `POST /api/assets/tokens` -> mints short-lived `tgcap_v1.<payload>.<hmac>` tokens scoped strictly to declared `readSha256s`, `readPaths`, and `allowUpload` (with optional ephemeral in-memory AES-256-GCM key for `X-TabGrid-Envelope: aes256gcm` downloads)
  - `POST /api/assets/register-local` -> registers an existing absolute path in `cas-index.json` with zero file copy
  - `POST /api/assets/prune` -> prunes expired/old CAS blobs, expired `local-ref` entries (never unlinking external files), and abandoned upload staging dirs

- **Cloud Opt-In Flag (`--allow-cloud-burst`):**
  Supported on `enqueue`, `train`, and `run` to set `requirements.allowCloudBurst = true`. Routine LAN jobs without `allowCloudBurst: true` or an explicit provider tag (`colab`, `kaggle`, `modal`, `cloud-gpu`, etc.) are never dispatched to `cloudBridge: true` workers.

```bash
# Upload an ONNX model or WASM asset to CAS
curl -fsS -X POST "http://127.0.0.1:8765/api/assets?filename=model.onnx" \
  --data-binary @./model.onnx
# -> {"sha256":"...","bytes":...,"url":"/api/assets/cas/...","deduplicated":false,"filename":"model.onnx"}
```

- **Binary Task Artifacts (`POST|GET /api/tasks/:id/artifacts`, `GET|HEAD /api/tasks/:id/artifacts/:name`):**
  Upload and retrieve per-task binary outputs (up to `128 MiB` default) stored under `<artifactsDir>/<safeTaskId>/<safeName>` (defaulting to `<assetsDir>/artifacts`):

```bash
# Upload a task artifact (name via ?name= or X-Artifact-Name header)
curl -fsS -X POST "http://127.0.0.1:8765/api/tasks/tsk_4f2c.../artifacts?name=output.bin" \
  --data-binary @./output.bin

# List and download artifacts for a task
curl -fsS "http://127.0.0.1:8765/api/tasks/tsk_4f2c.../artifacts"
curl -fsS -o output.bin "http://127.0.0.1:8765/api/tasks/tsk_4f2c.../artifacts/output.bin"
```

---

## MCP Stdio Server (`@tabgrid/mcp`)

The `@tabgrid/mcp` package (`packages/mcp/dist/bin.js`, bin `tabgrid-mcp`) provides a zero-dependency **Model Context Protocol (JSON-RPC 2.0 over stdio)** server for AI coding agents and desktop clients. Stdout is strictly reserved for JSON-RPC frames; startup logs go to stderr.

### Configuration

`tabgrid-mcp` connects to the coordinator REST API using environment variables:

- `TABGRID_URL` (default `http://127.0.0.1:8765`)
- `TABGRID_TOKEN` or `TABGRID_AUTH_TOKEN` (optional Bearer token)
- `TABGRID_CF_ACCESS_CLIENT_ID` / `CF_ACCESS_CLIENT_ID` and `TABGRID_CF_ACCESS_CLIENT_SECRET` / `CF_ACCESS_CLIENT_SECRET` (optional Cloudflare Access service token)

```bash
# Build workspaces and start the MCP stdio server
npm run build
node packages/mcp/dist/bin.js
```

### Exposed MCP Tools

| Tool | Description |
| --- | --- |
| `tabgrid_fleet_status` | List workers, capabilities, GPU GFLOPS, and active/max lanes (optional `includeOffline`, `status` filters) |
| `tabgrid_submit_job` | Submit a `JobSpec` (`name`, `tasks`, optional `owner`, `dependsOn`, `defaultRequirements`, `defaultAssets`, `priority`) |
| `tabgrid_job_status` | Inspect job state, task states, progress, checkpoints, and errors (`jobId`) |
| `tabgrid_job_results` | Fetch terminal task results and optional bounded `stdoutTail`/`stderrTail` (`jobId`, `tailLines`) |
| `tabgrid_worker_telemetry` | Pull live telemetry (`live=true` default) or historical samples (`live=false`) for `workerId` |
| `tabgrid_cancel_task` | Cancel a pending or leased task (`taskId`) |
| `tabgrid_drain_worker` | Set a worker to `draining` and optionally trigger `reload` / `whenIdle` (`soft` or `hard`) |
| `tabgrid_reload_workers` | Broadcast `POST /api/workers/reload` with optional `workerId`, `whenIdle`, `hard`, `mode`, and `reason` |
| `tabgrid_plan_job` | Dry-run fleet makespan planner (`POST /api/scheduler/plan`) returning predicted vs FIFO makespan, speedup, assignments, and unschedulable keys |

---

## Sample AI Agent Workflow

```bash
set -euo pipefail
export TABGRID_URL="https://coordinator.local:8443"
export TABGRID_AUTH_TOKEN="your-shared-secret"

# 1. Confirm at least one online worker is available
ONLINE_COUNT=$(tabgrid nodes --json | node -e "
  const { workers } = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
  console.log(workers.filter(w => w.status === 'online' || w.status === 'busy').length);
")
test "$ONLINE_COUNT" -ge 1

# 2. Enqueue a multi-shard JobSpec and capture its job ID
JOB_ID=$(tabgrid enqueue examples/js-module-hello/job.json --json \
  | node -e "console.log(JSON.parse(require('node:fs').readFileSync(0,'utf8')).job.id);")

# 3. Wait for completion and save results as NDJSON
tabgrid wait "$JOB_ID" --timeout 600 --json
tabgrid results "$JOB_ID" --out results.jsonl --json

# 4. Inspect diagnostics if any task failed, then clean up old completed jobs
tabgrid errors --level error --since 1h --json
tabgrid prune --older-than 7d --json
```
