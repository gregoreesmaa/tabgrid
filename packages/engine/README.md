# @tabgrid/engine

Browser worker runtime, capability probing, OPFS asset caching, and task executors for [TabGrid](https://github.com/gregoreesmaa/tabgrid).

## Overview

- **Capability Probing**: Detects WebGPU, WASM SIMD, CPU/GPU throughput, and runtime telemetry (`probeCapabilities`).
- **OPFS Cache**: Content-addressed asset caching and integrity verification (`opfs_cache.ts`).
- **Executors**: `JsModuleExecutor`, `WasmKernelExecutor`, `WebGpuComputeExecutor`, and `BuiltinDemoExecutor` behind `ExecutorRegistry`.
- **Worker Host**: Cooperative scheduling, checkpointing, wake-lock management, and SSE/HTTP client loop (`worker_host.ts`, `client.ts`).

## Usage

```ts
import { createDefaultRegistry, probeCapabilities, WasmKernelExecutor } from '@tabgrid/engine';
```

## License

MIT – see [`LICENSE`](./LICENSE).
