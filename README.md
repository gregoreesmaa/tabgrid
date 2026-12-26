# TabGrid

[![CI](https://github.com/gregoreesmaa/tabgrid/actions/workflows/ci.yml/badge.svg)](https://github.com/gregoreesmaa/tabgrid/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Node.js >= 24](https://img.shields.io/badge/node-%3E%3D24.0.0-339933.svg)](https://nodejs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6.svg)](https://www.typescriptlang.org/)

Turn idle browsers (phones, tablets, laptops) and terminals (Linux, macOS, Windows, Raspberry Pi, Docker, NVIDIA CUDA) into a self-hosted distributed compute fleet – zero cloud lock-in, single SQLite coordinator. TabGrid dispatches WebGPU, WebAssembly, ONNX Runtime, and JavaScript workloads over HTTP/HTTPS + SSE with an AI-first `--json` CLI.

## Highlights

- **Any Device Joins in Seconds:** Open a browser tab (WebGPU, WASM SIMD, ONNX Runtime, JS) or paste a 1-line `/join.sh` / `/join.ps1` CLI command – no repo clone needed.
- **Native GPU & Multi-Capability CLI Nodes:** Single CLI worker advertises both CPU threads and CUDA/ONNX GPU (`--concurrency` + `--gpu-concurrency`) with capability-aware scheduling.
- **Resilient by Default:** Monotonic task checkpointing (`ctx.saveCheckpoint` / `ctx.checkpoint`), lease heartbeats, disconnect cease-and-resubscribe, and stale-task requeue on SQLite WAL.
- **OPFS SHA-256 Asset Cache:** Large WASM kernels, models, and datasets download once per browser, verify SHA-256 digests, and persist locally in OPFS.
- **Live Fleet UI & Telemetry:** Real-time SSE dashboard with 1-click **Run Demo Job**, smooth task feed, battery/CPU/heap/RTT/GFLOPS telemetry, and server-triggered zero-navigation soft reload.
- **Secure & Self-Hostable:** Same-origin CORS by default, optional `--auth-token` (`TABGRID_AUTH_TOKEN`), browser-origin JS sandbox (explicit `--allow-remote-js-modules` on CLI), or drop behind a reverse proxy.
- **Clean Protocol & TypeScript SDK:** Zero-dependency HTTP + SSE API, structured `--json` / NDJSON CLI, runnable [`examples/`](examples/README.md), and Docker Compose stack.

## 60-Second Quick Start

Requires **Node.js >= 24** for the coordinator (standalone terminal workers via `/join.sh` or `/join.ps1` work on Node.js >= 20), or **Docker**.

### 1. Start the Coordinator

```bash
# From source (builds protocol, engine, coordinator, and WebUI)
npm install && npm run build
npm run tabgrid -- serve --host 0.0.0.0 --port 8765 --assets ./assets

# Or with Docker Compose (persistent SQLite + assets volume)
docker compose up -d
```

### 2. Join Browsers or Terminals

Open `http://localhost:8765` in any browser tab and click **Subscribe to Tasks** / **Run Demo Job**.
On a phone on the same Wi-Fi, open `http://<lan-ip>:8765` and tap **Subscribe to Tasks** / **Run Demo Job**, or join headless terminals without cloning the repo:

```bash
# Linux / macOS / Raspberry Pi
curl -fsSL http://localhost:8765/join.sh | sh

# Windows PowerShell
irm http://localhost:8765/join.ps1 | iex
```

> **Remote LAN browsers:** Browsers require HTTPS (`--tls-cert` + `--tls-key` or a TLS reverse proxy) on non-localhost origins to unlock WebGPU, OPFS, and Screen Wake Lock. See [docs/deployment.md](docs/deployment.md).

## Supported Executors

- `js-module` – ES module workers for arbitrary TypeScript/JavaScript fan-out and checkpointed loops.
- `wasm-kernel` – Portable WebAssembly kernels with SHA-256 verified OPFS asset caching.
- `webgpu-compute` – WGSL compute shaders dispatched to GPU-capable browser tabs and nodes.
- `onnx-runtime` – ML inference across browser runtimes and native CUDA/CPU CLI nodes.
- `command` – Opt-in trusted native CLI training and command execution (`--allow-trusted-commands`, `tabgrid train`).
- `builtin-demo` – Zero-setup prime-sieve, Mandelbrot, and MatMul smoke benchmarks.

## Security at a Glance

TabGrid is built for **trusted LANs and private VPNs** – do not expose an unauthenticated coordinator to the public internet. Enable `--auth-token` (`TABGRID_AUTH_TOKEN`) with TLS for untrusted networks, and treat `js-module` jobs on CLI workers as trusted code since Node workers run outside the browser sandbox. See [SECURITY.md](SECURITY.md) for the full threat model.

## Workspace Packages

- `@tabgrid/protocol` (`packages/protocol`) – Shared TypeScript types, strict validators, and capability matcher.
- `@tabgrid/coordinator` (`packages/coordinator`) – Node 24 HTTP/HTTPS/SSE server, SQLite WAL store, and `tabgrid` CLI.
- `@tabgrid/engine` (`packages/engine`) – Worker runtime, hardware probe, GFLOPS benchmark, OPFS cache, and executors.
- `@tabgrid/ui` (`packages/ui`) – SolidJS + Vite + Tailwind CSS v4 live dashboard.

## Learn More

| Doc | What's Inside |
| --- | --- |
| [CLI.md](CLI.md) | Full `tabgrid` CLI flags, environment variables, and `--json` automation recipes |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Protocol design, capability scoring, SQLite WAL leases, SSE, OPFS cache, and executors |
| [docs/protocol.md](docs/protocol.md) | HTTP REST API & Server-Sent Events (SSE) wire-protocol specification |
| [docs/deployment.md](docs/deployment.md) | Docker Compose, LAN HTTPS (`mkcert`), reverse proxies, `systemd`, and Windows setup |
| [examples/README.md](examples/README.md) | Runnable `js-module`, `wasm-kernel`, `webgpu-compute`, and checkpoint-resume examples |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Workspace layout, dev scripts, coding standards, and pull request workflow |
| [SECURITY.md](SECURITY.md) | Trust boundaries, sandboxing guarantees, and vulnerability disclosure |
| [LICENSE](LICENSE) | MIT License |

## Development

```bash
npm run typecheck
npm test
npm run test:coverage
```

MIT License – see [LICENSE](LICENSE).
