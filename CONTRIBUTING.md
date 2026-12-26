# Contributing to TabGrid

Thank you for your interest in contributing to TabGrid!

## Prerequisites

- **Node.js >= 24.0.0** (required for built-in `node:sqlite` and native ES module features).
- **npm** (bundled with Node.js 24; uses npm workspaces with `package-lock.json`).
- Optional: **Docker** if you want to verify the multi-stage container build (`docker build --target runtime -t tabgrid:ci .`).

## Workspace Layout

TabGrid is organized as an npm workspaces monorepo:

| Path | Package | Responsibility |
| --- | --- | --- |
| `packages/protocol` | `@tabgrid/protocol` | Shared TypeScript types, strict payload validators, and `scoreWorkerFit` capability matcher. |
| `packages/coordinator` | `@tabgrid/coordinator` | Zero-native-dependency Node 24 server (SQLite WAL store, HTTP REST API, SSE broker, static asset server) and `tabgrid` CLI. |
| `packages/engine` | `@tabgrid/engine` | Volunteer worker runtime: hardware probe, GFLOPS micro-benchmarks, OPFS cache, Wake Lock, telemetry, executors, and scheduler. |
| `packages/ui` | `@tabgrid/ui` | Progressive-disclosure Resource Provider WebUI built with SolidJS, Vite 8, and Tailwind CSS v4. |
| `examples/` | – | Decoupled workload examples (e.g., `examples/omr-batch`) demonstrating external `js-module` integration. |

## Development Workflow

```bash
# 1. Install dependencies from lockfile
npm ci

# 2. Build all workspace packages in dependency order
npm run build

# 3. Typecheck all workspaces
npm run typecheck

# 4. Run the full test suite (Vitest 5)
npm test
```

Additional useful scripts:

```bash
npm run test:watch     # Run Vitest in watch mode
npm run test:coverage  # Generate coverage reports
npm run dev:coordinator
npm run dev:ui
```

## Core Architecture Rule: Domain-Agnostic Boundary

All packages under `packages/*` (`@tabgrid/protocol`, `@tabgrid/coordinator`, `@tabgrid/engine`, `@tabgrid/ui`) **must remain strictly domain-agnostic**.

- Do not add domain-specific model loaders, file formats, or business logic to core packages.
- Keep domain-specific workloads isolated in external modules or commands loaded via `js-module`, `wasm-kernel`, `webgpu-compute`, `onnx-runtime`, or `command` executors, or contribute them as self-contained examples under `examples/`.

## Pull Request Guidelines

1. **Keep PRs focused:** One logical change per pull request makes review and rollback straightforward.
2. **Test your changes:** Add or update Vitest unit/integration tests covering new behavior or bug fixes, and verify `npm run build && npm run typecheck && npm test` pass locally.
3. **Zero personal or LAN leaks:** Never commit private IP addresses, personal hostnames, auth tokens, local file paths, or machine-specific configs.
4. **Update documentation:** Keep `README.md`, `CLI.md`, `ARCHITECTURE.md`, and `CHANGELOG.md` in sync when changing CLI flags, API endpoints, protocol types, or deployment behavior.
5. **Respect the Code of Conduct:** Participation in this project is governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
