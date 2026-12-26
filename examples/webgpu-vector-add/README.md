# `webgpu-vector-add` (WebGPU WGSL Compute Shader)

Runs an inline WGSL compute shader on WebGPU-capable browser nodes using
TabGrid's built-in `webgpu-compute` executor. No asset staging is required: the
shader source and input buffers live directly inside `job.json`.

## How Buffer Packing Works

TabGrid's `webgpu-compute` executor binds two `f32` storage buffers:
- `@group(0) @binding(0) var<storage, read> input : array<f32>;`
- `@group(0) @binding(1) var<storage, read_write> output : array<f32>;`

To add two equal-length vectors `A` and `B` of length `N`, `job.json` packs
`[...A, ...B]` into `payload.input` (length `2 * N`) and sets
`payload.outputLength = N`. Each GPU thread `idx < N` computes:

```wgsl
output[idx] = input[idx] + input[idx + n];
```

`defaultRequirements: { "webgpu": true }` ensures the coordinator routes these
tasks exclusively to devices that advertise a working WebGPU adapter.

## Run on TabGrid

### 1. Start the coordinator

```bash
node packages/coordinator/dist/cli.js serve --assets ./assets --db ./tabgrid.db
```

### 2. Subscribe a WebGPU browser tab

Open `http://127.0.0.1:8765/` in Chrome, Edge, or Safari (with WebGPU enabled)
and click **Subscribe**. Confirm `webgpu: true` appears in:

```bash
node packages/coordinator/dist/cli.js nodes --json
```

> **Note for remote LAN browsers:** Browsers only expose `navigator.gpu` in a
> secure context (`http://127.0.0.1` / `http://localhost` or `https://`). For
> remote LAN tablets or laptops, start the coordinator with `--tls-cert` and
> `--tls-key` (see `CLI.md`).

### 3. Enqueue, wait, and inspect results

```bash
node packages/coordinator/dist/cli.js enqueue examples/webgpu-vector-add/job.json --json
# Copy the returned job.id (e.g. job_...) into wait and results:
node packages/coordinator/dist/cli.js wait <JOB_ID> --json
node packages/coordinator/dist/cli.js results <JOB_ID> --json
```

## Expected Output

1. **`vec-add-integers`** (`[1..8] + [10..80]`):
   ```json
   {
     "output": [11, 22, 33, 44, 55, 66, 77, 88],
     "dispatchCount": 1
   }
   ```
2. **`vec-add-fractions`** (`[0.5, 1.5, 2.5, 3.5, -1, -2, 0.25, 0.75] + [0.5, 0.5, 0.5, 0.5, 1, 2, 0.75, 0.25]`):
   ```json
   {
     "output": [1, 2, 3, 4, 0, 0, 1, 1],
     "dispatchCount": 1
   }
   ```

Each task result also includes `gpuTimeMs` measuring the GPU compute dispatch
and readback duration.
