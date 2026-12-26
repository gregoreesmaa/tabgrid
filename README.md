# TabGrid

A lightweight, domain-agnostic distributed compute grid that turns any browser
tab (laptops, desktops, tablets, phones, handhelds) into a volunteer WebGPU /
WebAssembly / JavaScript worker node, coordinated by a zero-native-dependency
Node 24 server with SQLite WAL persistence and an AI-first `--json` CLI.

```text
                        +----------------------------------+
                        |      TabGrid Coordinator         |
  AI Agent / Scripts    |  Node 24 + built-in node:sqlite  |
  (tabgrid --json) ---->|  HTTP REST + SSE + Static Assets |
                        +--------+----------------+--------+
                                 |                |
                   SSE + HTTP    |                |  HTTP + Range/ETag
               (leases/events)   |                |  (/assets/*)
            +--------------------+                +--------------------+
            |                    |                |                    |
   +--------v--------+  +--------v--------+  +----v------------+  +----v------------+
   |  Browser Tab A  |  |  Browser Tab B  |  |  Browser Tab C  |  |  Browser Tab D  |
   |  WebGPU (FP16)  |  |   WASM SIMD     |  |  WebGPU / NPU   |  |    JS Module    |
   |  OPFS Cache     |  |  OPFS Cache     |  |  OPFS Cache     |  |   OPFS Cache    |
   +-----------------+  +-----------------+  +-----------------+  +-----------------+
```

## Key Features

- **1-Click Resource Provider WebUI** – Open the coordinator URL in any browser and click **Subscribe**. The page automatically probes GPU (`WebGPU`, `shader-f16`, max buffer size, vendor/renderer), CPU cores, RAM, OPFS disk quota/availability, WebNN NPU presence, Wake Lock support, and runs startup CPU/GPU micro-benchmarks in GFLOPS. Includes live fleet, active jobs, demo launcher, and activity feed views.
- **AI-First `--json` CLI** – Every `tabgrid` command (`serve`, `join`/`subscribe`, `nodes`, `metrics`, `history`, `enqueue`, `jobs`, `status`, `wait`, `results`, `cancel`) emits clean, machine-parseable JSON (or NDJSON event streams for `join --json`) for direct automation by AI agents and shell pipelines.
- **Zero-Clone Terminal Join (`/join.sh`, `/join.ps1`, `/join.mjs`)** – Any machine with Node.js >= 20 can join the grid in one command without cloning the repository or installing packages: `curl -fsSL http://<host>:8765/join.sh | sh` (Linux/macOS) or `irm http://<host>:8765/join.ps1 | iex` (Windows PowerShell).
- **Headless Terminal Workers (`tabgrid join`)** – Subscribe Linux SSH servers, desktops, Macs, or handhelds directly from a terminal with `tabgrid join` (alias `tabgrid subscribe`). Reports native OS CPU cores, RAM, disk space, WASM SIMD, and CPU GFLOPS, drains active tasks cleanly on `Ctrl+C` / `SIGTERM`, and tracks historical throughput via `tabgrid metrics` and `tabgrid history`.
- **Pluggable Executors** – Run arbitrary workloads through four built-in executors:
  - `js-module` – Dynamically loads an ES module entrypoint and runs `run(payload, ctx)` or `default(payload, ctx)`.
  - `wasm-kernel` – Instantiates a WebAssembly kernel fetched via `ctx.fetchAsset`, supporting both direct numeric exports and a WASI-free linear-memory JSON bridge.
  - `webgpu-compute` – Compiles and dispatches WGSL compute shaders with Float32 input/output storage buffers.
  - `builtin-demo` – Built-in verifiable workloads (`prime-sieve`, `matmul`, `mandelbrot-tile`) for smoke-testing any fleet immediately.
- **OPFS SHA-256 Asset Cache** – Large models, WASM binaries, and datasets are fetched once per browser via `ctx.fetchAsset`, verified with Web Crypto SHA-256 digests when provided, and persisted in the Origin Private File System (with an automatic in-memory fallback when OPFS is unavailable).
- **Lease & Heartbeat Fault Tolerance** – SQLite `WAL` transactions (`BEGIN IMMEDIATE`) manage task leases, token verification, progress heartbeats, retries (`maxAttempts`), per-task timeouts, and background expiration reaping so closed or crashed tabs automatically return work to the queue.
- **Zero Native Dependencies on Node 24** – The coordinator relies exclusively on Node 24 built-ins (`node:http`, `node:sqlite`, `node:crypto`, `node:fs`) and `@tabgrid/protocol`.

## 60-Second Quickstart

Requires **Node.js >= 24.0.0**.

```bash
# 1. Install and build all workspace packages
npm install
npm run build

# 2. Start the coordinator (serves REST API, SSE, assets, and the built WebUI)
node packages/coordinator/dist/cli.js serve --host 0.0.0.0 --port 8765 --assets ./assets
```

3. **Subscribe a browser tab or terminal machine**:
   - Browser: open `http://localhost:8765/` (or `http://<your-host>:8765/` from another LAN device) and click **Subscribe**.
   - Terminal (zero-clone, no repo needed, requires Node.js >= 20):

```sh
# Linux / macOS
curl -fsSL http://<host>:8765/join.sh | sh
```

```powershell
# Windows PowerShell
irm http://<host>:8765/join.ps1 | iex
```

   - Terminal (from a cloned repo):

```bash
node packages/coordinator/dist/cli.js join --url http://localhost:8765 --name my-host --concurrency 2 --tag cpu
```

4. **Inspect connected nodes, metrics, and history**:

```bash
node packages/coordinator/dist/cli.js nodes --json
node packages/coordinator/dist/cli.js metrics --since 24h
node packages/coordinator/dist/cli.js history --limit 25
```

5. **Enqueue a built-in demo task and wait for its result**:

```bash
JOB_ID=$(node packages/coordinator/dist/cli.js enqueue \
  --name "smoke-prime-sieve" \
  --executor builtin-demo \
  --payload '{"demo":"prime-sieve","start":2,"end":100000}' \
  --json | node -e "const d = JSON.parse(require('fs').readFileSync(0,'utf8')); console.log(d.job.id);")

node packages/coordinator/dist/cli.js wait "$JOB_ID" --json
node packages/coordinator/dist/cli.js results "$JOB_ID" --json
```

## Docker / Self-Hosting

Run the coordinator in a single lightweight Alpine container with persistent SQLite and asset storage mounted under `./data`:

```bash
docker compose up -d
curl http://localhost:8765/api/health
```

Environment variables supported by the container (and CLI defaults):

| Variable | Default | Description |
| --- | --- | --- |
| `TABGRID_HOST` | `0.0.0.0` | Interface to bind |
| `TABGRID_PORT` | `8765` | HTTP/SSE port |
| `TABGRID_DB` | `/data/tabgrid.db` | SQLite WAL database path |
| `TABGRID_ASSETS` | `/data/assets` | Static assets directory served at `/assets/*` |
| `TABGRID_UI` | `/app/packages/ui/dist` | Built SolidJS WebUI bundle directory |
| `TABGRID_URL` | `http://127.0.0.1:8765` | Default coordinator URL for CLI client commands |

## Repository Layout

| Path | Description |
| --- | --- |
| `packages/protocol` | Shared TypeScript types, strict payload validators, and `scoreWorkerFit` matcher (`@tabgrid/protocol`). |
| `packages/coordinator` | SQLite WAL store, HTTP REST API, SSE broker, static asset server, and `tabgrid` CLI (`@tabgrid/coordinator`). |
| `packages/engine` | Browser runtime: hardware probe, GFLOPS micro-benchmarks, OPFS cache, Wake Lock, telemetry, executors, and `VolunteerNode` scheduler (`@tabgrid/engine`). |
| `packages/ui` | SolidJS resource provider dashboard and job console (`@tabgrid/ui`). |
| `examples/omr-batch` | Decoupled external workload example demonstrating `executor: "js-module"`, OPFS model caching, manifest generation, and boundary isolation tests. |

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) – Protocol, capability scoring, SQLite WAL lease state machine, SSE updates, OPFS caching, executor contracts, and security model.
- [CLI.md](CLI.md) – Complete `tabgrid` CLI reference with copy-paste `--json` examples and an AI agent workflow.
- [examples/omr-batch/README.md](examples/omr-batch/README.md) – Running decoupled batch inference across LAN browsers using `executor: "js-module"`.

## Development

```bash
npm run typecheck
npm test
npm run test:coverage
```

## License

MIT License. See [LICENSE](LICENSE).
