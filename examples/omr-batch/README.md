# Decoupled OMR Batch Example (`examples/omr-batch`)

This directory shows how an external workload (here, optical music recognition
batch evaluation or archival pseudo-labeling) runs across LAN browser tabs on
TabGrid **without placing any domain code inside `packages/`**.

Core TabGrid only sees:

- A generic `executor: "js-module"` entrypoint URL (`omr_task_module.js`)
- Generic `defaultAssets` / `assets` cached once per browser in OPFS
- Generic hardware `requirements` (`webgpu`, `shaderF16`, `wasmSimd`, `minGpuGflops`, `minDiskBytes`, `tags`)
- Opaque JSON `payload` and opaque JSON task results

## Files

| File | Purpose |
| --- | --- |
| `omr_task_module.ts` | Generic `js-module` adapter exporting `run(payload, ctx)` and `createOmrTaskRunner()`. Supports both single-page (`payload.pageId`) and multi-page (`payload.pages[]`) execution with OPFS-cached `ctx.fetchAsset(...)`, goal telemetry (`ctx.reportGoal`), and resumable per-page checkpointing (`ctx.checkpoint` / `ctx.saveCheckpoint`). |
| `generate_omr_job.mjs` | Zero-dependency Node 24 CLI that turns a JSON or JSONL page manifest into a valid TabGrid `JobSpec`. |
| `omr-eval-job.example.json` | Example WebGPU INT4 (`86 MB`) evaluation job spec using placeholder `http://coordinator.local:8765/assets/...` URLs. |
| `rism-pseudo-job.example.json` | Example WASM SIMD INT8 (`141 MB`) pseudo-labeling job spec for heterogeneous devices. |
| `omr_adapter.test.ts` | Vitest suite validating the example specs, manifest generator, adapter execution, and strict boundary isolation (zero domain terms under `packages/`). |

## Step-by-Step Guide

### 1. Stage your external runtime and assets

Place your compiled adapter module, runtime bundle, model weights, and page
images inside the coordinator's `--assets` directory (for example `./assets`):

```text
assets/
  omr/
    omr_task_module.js          # compiled from omr_task_module.ts
    v2_runtime.js               # your external OMR runtime ES module
    ocr_bundle.js               # optional OCR helper
    serializer.wasm             # optional WASM serializer
    models/
      omr-model-webgpu-int4.onnx   # ~86 MB, cached once in OPFS per device
      omr-model-wasm-int8.onnx     # ~141 MB, cached once in OPFS per device
    pages/
      eval/
        page-0001.png
```

Compile `omr_task_module.ts` to ES module JavaScript using `tsc` (or your own
bundler) before serving it to browsers:

```bash
npx tsc examples/omr-batch/omr_task_module.ts \
  --target ES2022 --module ESNext --moduleResolution bundler \
  --outDir ./assets/omr
```

### 2. Start the TabGrid coordinator

```bash
node packages/coordinator/dist/cli.js serve \
  --host 0.0.0.0 \
  --port 8765 \
  --assets ./assets \
  --db ./tabgrid.db
```

### 3. Subscribe LAN devices

Open `http://<coordinator-hostname>:8765/` on each participating browser and
click **Subscribe**:

- **MacBook / desktop GPU**: advertises WebGPU, `shader-f16`, and measured GPU GFLOPS; ideal for `omr-eval-job.example.json` with tag `gpu-eval`.
- **iPad / iPhone**: Safari WebGPU or WASM SIMD fallback; OPFS caches the model bundle once so subsequent pages decode without re-downloading.
- **Steam Deck / Linux laptop**: runs WebGPU or multi-core WASM SIMD lanes for high-throughput pseudo-labeling batches.

Verify your live fleet from the terminal:

```bash
node packages/coordinator/dist/cli.js nodes --url http://coordinator.local:8765 --json
```

### 4. Generate a `JobSpec` from a page manifest

Prepare a JSONL manifest (`pages.jsonl`):

```jsonl
{"pageId":"page-0001","image":"omr/pages/eval/page-0001.png"}
{"pageId":"page-0002","image":"omr/pages/eval/page-0002.png"}
{"pageId":"page-0003","image":"omr/pages/eval/page-0003.png"}
```

Convert it to a TabGrid `JobSpec`:

```bash
node examples/omr-batch/generate_omr_job.mjs \
  --manifest pages.jsonl \
  --name "eval-batch-01" \
  --assets-base-url "http://coordinator.local:8765/assets" \
  --require-webgpu \
  --min-gpu-gflops 500 \
  --tag gpu-eval \
  --out eval-batch-01.json
```

For heterogeneous WASM SIMD pseudo-labeling (omit `--require-webgpu`):

```bash
node examples/omr-batch/generate_omr_job.mjs \
  --manifest rism-folios.jsonl \
  --name "rism-pseudo-01" \
  --assets-base-url "http://coordinator.local:8765/assets" \
  --require-wasm-simd \
  --min-cores 4 \
  --out rism-pseudo-01.json
```

### 5. Enqueue, wait, and export JSONL results

```bash
JOB_ID=$(node packages/coordinator/dist/cli.js enqueue eval-batch-01.json \
  --url http://coordinator.local:8765 --json | node -e "const d = JSON.parse(require('fs').readFileSync(0,'utf8')); console.log(d.job.id);")

node packages/coordinator/dist/cli.js wait "$JOB_ID" \
  --url http://coordinator.local:8765 --timeout 1800 --json

node packages/coordinator/dist/cli.js results "$JOB_ID" \
  --url http://coordinator.local:8765 --out eval-results.jsonl --json
```

## Runtime Module Contract

The external module pointed to by `payload.runtimeUrl` must export a
`decodePage(request)` function (named or on `default`):

```ts
export async function decodePage(request) {
  // request: { pageId, imageBytes, modelBytes, backend, decodeFlags, ocrUrl?, wasmUrl?, signal, onProgress? }
  return {
    bekern: '**kern\n=1\n4c\n==\n*-\n',
    musicxml: undefined, // optional
    uncertainty: { meanNll: 0.04 }, // optional
    backend: request.backend,
  };
}
```

## Tests

```bash
npx vitest run examples/omr-batch/omr_adapter.test.ts
```
