# TabGrid Examples

Self-contained, runnable examples demonstrating TabGrid's executors, hardware
capability routing, WebAssembly portability, and resumable checkpointing.

## Index

| Example | Executor | Requirements | Assets to Stage | 1-Line Enqueue Command |
| --- | --- | --- | --- | --- |
| [`js-module-hello`](./js-module-hello/README.md) | `js-module` | Any browser or Node CLI | `worker.mjs` | `node packages/coordinator/dist/cli.js enqueue examples/js-module-hello/job.json --json` |
| [`webgpu-vector-add`](./webgpu-vector-add/README.md) | `webgpu-compute` | Browser with `webgpu: true` | None (inline WGSL) | `node packages/coordinator/dist/cli.js enqueue examples/webgpu-vector-add/job.json --json` |
| [`wasm-kernel-math`](./wasm-kernel-math/README.md) | `wasm-kernel` | Any browser or Node CLI | `kernel.wasm` | `node packages/coordinator/dist/cli.js enqueue examples/wasm-kernel-math/job.json --json` |
| [`checkpoint-resume`](./checkpoint-resume/README.md) | `js-module` | Any browser or Node CLI | `worker.mjs` | `node packages/coordinator/dist/cli.js enqueue examples/checkpoint-resume/job.json --json` |
| [`omr-batch`](./omr-batch/README.md) *(advanced external-runtime reference)* | `js-module` | WebGPU or WASM SIMD + external ONNX runtime | External runtime + models + pages | `node examples/omr-batch/generate_omr_job.mjs --help` |

## 2-Minute Quickstart

1. **Build TabGrid** (from the repo root):
   ```bash
   npm install && npm run build
   ```
2. **Stage the self-contained example assets** (skip if only running `webgpu-vector-add`):
   - **POSIX (Linux / macOS / Git Bash):**
     ```bash
     mkdir -p assets/examples/js-module-hello assets/examples/wasm-kernel-math assets/examples/checkpoint-resume
     cp examples/js-module-hello/worker.mjs assets/examples/js-module-hello/
     cp examples/wasm-kernel-math/kernel.wasm assets/examples/wasm-kernel-math/
     cp examples/checkpoint-resume/worker.mjs assets/examples/checkpoint-resume/
     ```
   - **Windows PowerShell:**
     ```powershell
     New-Item -ItemType Directory -Force assets/examples/js-module-hello, assets/examples/wasm-kernel-math, assets/examples/checkpoint-resume | Out-Null
     Copy-Item examples/js-module-hello/worker.mjs assets/examples/js-module-hello/
     Copy-Item examples/wasm-kernel-math/kernel.wasm assets/examples/wasm-kernel-math/
     Copy-Item examples/checkpoint-resume/worker.mjs assets/examples/checkpoint-resume/
     ```
3. **Start the coordinator**:
   ```bash
   node packages/coordinator/dist/cli.js serve --assets ./assets --db ./tabgrid.db
   ```
4. **Subscribe a worker** – open `http://127.0.0.1:8765/` in a browser and click **Subscribe to Tasks** (required for `webgpu-vector-add`), or join a headless terminal worker:
   ```bash
   node packages/coordinator/dist/cli.js join --url http://127.0.0.1:8765 --name local-cli
   ```
5. **Enqueue any example** using the 1-line command from the table above, then collect results with `wait <JOB_ID>` and `results <JOB_ID>`.
