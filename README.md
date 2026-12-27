# TabGrid

[![CI](https://github.com/gregoreesmaa/tabgrid/actions/workflows/ci.yml/badge.svg)](https://github.com/gregoreesmaa/tabgrid/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Node.js >= 24](https://img.shields.io/badge/node-%3E%3D24.0.0-339933.svg)](https://nodejs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.8-3178C6.svg)](https://www.typescriptlang.org/)

Turn idle browsers (phones, tablets, laptops) and terminals (Linux, macOS, Windows, Raspberry Pi, Docker, NVIDIA CUDA, Apple Silicon) into a self-hosted distributed compute fleet – zero cloud lock-in, single SQLite coordinator. TabGrid dispatches WebGPU, WebAssembly, ONNX Runtime, JavaScript, and trusted native commands over HTTP/HTTPS + SSE with an AI-first `--json` CLI and MCP stdio server.

## Highlights

- **Zero-Ceremony `tabgrid run` & Makespan Planning:** Run `.py`, `.mjs`/`.js`, `.onnx`, or `.wasm` entrypoints in one command (`tabgrid run script.py --profile auto --shards auto --wait`), auto-upload assets to CAS, and preview schedules with `tabgrid plan`.
- **HEFT/Min-Min Auto-Scheduling & Cache Affinity:** Multi-backend `TaskVariant[]` selection, 8 `WorkloadProfile` presets, EWMA throughput learning (`worker_throughput_stats`), straggler-hold guard, and OPFS/CLI `cachedAssetHashes` affinity.
- **Any Device Joins in Seconds:** Open a browser tab (WebGPU, WASM SIMD, ONNX Runtime, JS) or paste a 1-line `/join.sh` / `/join.ps1` CLI command – no repo clone needed.
- **Native GPU & Python ML Nodes:** CLI workers auto-detect NVIDIA CUDA, Apple Silicon (`metal`/`mps`/`mlx`), and Python ML environments (`TABGRID_PYTHON` / `~/.tabgrid-venv` / system Python), with `--gpu-concurrency` lane isolation.
- **Job DAGs, Checkpointing & Artifacts:** Chain multi-stage pipelines via `dependsOn` with cascade cancellation, resume interrupted tasks via `ctx.saveCheckpoint`, deduplicate uploads in `/api/assets` CAS, and collect outputs via task artifacts or `TABGRID_RESULT_DIR/result.json`.
- **Resilient Browser Runtime:** `DedicatedWorker` isolation, warm LRU `OnnxSessionCache`, FIFO `GpuExclusiveLock`, OPFS SHA-256 asset cache, automatic Safari WebGPU quarantine, and unplugged low-battery pause.
- **Live Fleet UI & AI Tooling:** Real-time SSE dashboard, 1-call `tabgrid fleet --json`, live `tabgrid logs`, idle/hard remote reloads, and `@tabgrid/mcp` (`tabgrid-mcp`) JSON-RPC 2.0 stdio server for AI agents.
- **Secure & Self-Hostable:** Same-origin CORS by default, SHA-256 constant-time `--auth-token`, dual HTTP + native TLS, and Cloudflare Access service-token support.

## 60-Second Quick Start

Requires **Node.js >= 24** for the coordinator (standalone `/join.sh` / `/join.ps1` workers support Node.js >= 20), or **Docker**.

### 1. Start the Coordinator

```bash
npm install && npm run build
npm run tabgrid -- serve --host 0.0.0.0 --port 8765 --assets ./assets

# Or with Docker Compose (persistent SQLite + assets volume)
docker compose up -d
```

### 2. Join Browsers or Terminals

Open `http://localhost:8765` (or `http://<lan-ip>:8765` on same Wi-Fi) and click **Subscribe to Tasks** / **Run Demo Job**, or join headless terminals without cloning:

```bash
# Linux / macOS / Raspberry Pi
curl -fsSL http://localhost:8765/join.sh | sh

# Windows PowerShell
irm http://localhost:8765/join.ps1 | iex
```

> **Remote LAN browsers:** Browsers require HTTPS (`--tls-cert` + `--tls-key` or a TLS reverse proxy) on non-localhost origins to unlock WebGPU, OPFS, and Screen Wake Lock. See [docs/deployment.md](docs/deployment.md).

## Supported Executors

- `js-module` – ES module workers (`main-thread`, `dedicated-worker`, or `auto` isolation) with checkpointing and RPC asset/ORT access.
- `wasm-kernel` – Portable WebAssembly kernels with SHA-256 verified OPFS asset caching.
- `webgpu-compute` – WGSL compute shaders with automatic device-lost quarantine.
- `onnx-runtime` – Warm-cached ONNX inference across browser WebGPU/WASM and native CUDA/CoreML/CPU nodes.
- `command` – Opt-in trusted native CLI training/command execution (`--allow-trusted-commands`, `tabgrid train`).
- `builtin-demo` – Zero-setup prime-sieve, Mandelbrot, and MatMul smoke benchmarks.

## Workspace Packages

- `@tabgrid/protocol` (`packages/protocol`) – Shared TypeScript types, strict validators, and capability matcher.
- `@tabgrid/coordinator` (`packages/coordinator`) – Node 24 HTTP/HTTPS/SSE server, SQLite WAL store, CAS/artifact host, CLI worker, and `tabgrid` CLI.
- `@tabgrid/engine` (`packages/engine`) – Browser/worker scheduler, hardware probe, OPFS cache, `GpuExclusiveLock`, `OnnxSessionCache`, and executors.
- `@tabgrid/mcp` (`packages/mcp`) – Zero-dependency MCP stdio server (`tabgrid-mcp`) exposing fleet, job, log, and reload tools.
- `@tabgrid/ui` (`packages/ui`) – SolidJS + Vite + Tailwind CSS v4 live dashboard.

## Learn More

| Doc | What's Inside |
| --- | --- |
| [CLI.md](CLI.md) | `tabgrid run` / `plan`, workload profiles, CAS/artifacts, `TABGRID_RESULT_DIR`, and `@tabgrid/mcp` |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Auto-scheduler (`TaskVariant`, EWMA, HEFT/Min-Min, cache affinity), DAGs, CAS, runtime & security |
| [docs/protocol.md](docs/protocol.md) | HTTP REST API & Server-Sent Events (SSE) wire-protocol specification |
| [docs/deployment.md](docs/deployment.md) | Docker Compose, LAN HTTPS (`mkcert`), reverse proxies, `systemd`, and Windows setup |
| [examples/README.md](examples/README.md) | Runnable `js-module`, `wasm-kernel`, `webgpu-compute`, and checkpoint-resume examples |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Workspace layout, dev scripts, coding standards, and pull request workflow |
| [SECURITY.md](SECURITY.md) | Trust boundaries, sandboxing guarantees, and vulnerability disclosure |

## Development

```bash
npm run typecheck
npm test
npm run test:coverage
```

MIT License – see [LICENSE](LICENSE).
