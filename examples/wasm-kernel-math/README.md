# `wasm-kernel-math` (WebAssembly Kernel Example)

Runs a tiny, zero-dependency WebAssembly binary (`kernel.wasm`, 115 bytes) via
TabGrid's `wasm-kernel` executor. Because WebAssembly is deterministic and
portable, every task returns bit-identical integer results across browser tabs
(desktop, mobile, tablet) and headless Node.js CLI workers (`tabgrid join`).

## Files

| File | Description |
| --- | --- |
| `add_squares.wat` | Human-readable WebAssembly Text (WAT) reference source for `kernel.wasm`. |
| `build_wasm.mjs` | Zero-dependency Node.js script that emits raw valid WebAssembly bytes to `kernel.wasm` and verifies all exports. |
| `kernel.wasm` | Prebuilt 115-byte WebAssembly binary exporting `add_squares(a, b)` and `sum_of_squares(n)`. |
| `job.json` | Ready-to-enqueue 5-task `JobSpec` with SHA-256 verified `defaultAssets`. |

## Quick Local Verification (No Coordinator Needed)

Confirm `kernel.wasm` instantiates cleanly and returns exact mathematical sums in Node.js:

```bash
node -e "import('node:fs').then(async fs => { const { instance } = await WebAssembly.instantiate(fs.readFileSync('examples/wasm-kernel-math/kernel.wasm')); const { add_squares, sum_of_squares } = instance.exports; console.log({ add_squares_3_4: add_squares(3, 4), sum_of_squares_100: sum_of_squares(100), sum_of_squares_1000: sum_of_squares(1000) }); })"
```

Expected output:

```js
{ add_squares_3_4: 25, sum_of_squares_100: 338350, sum_of_squares_1000: 333833500 }
```

To rebuild `kernel.wasm` from scratch:

```bash
node examples/wasm-kernel-math/build_wasm.mjs
```

## Run on TabGrid

### 1. Stage `kernel.wasm` into the coordinator assets directory

```bash
mkdir -p assets/examples/wasm-kernel-math
cp examples/wasm-kernel-math/kernel.wasm assets/examples/wasm-kernel-math/kernel.wasm
```

On Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force assets/examples/wasm-kernel-math | Out-Null
Copy-Item examples/wasm-kernel-math/kernel.wasm assets/examples/wasm-kernel-math/kernel.wasm
```

### 2. Start the coordinator and join at least one worker

```bash
# Terminal 1: start coordinator
node packages/coordinator/dist/cli.js serve --assets ./assets --db ./tabgrid.db

# Terminal 2: join a headless CLI worker (or open http://127.0.0.1:8765/ and click Subscribe)
node packages/coordinator/dist/cli.js join --url http://127.0.0.1:8765 --name local-cli
```

### 3. Enqueue, wait, and inspect results

```bash
node packages/coordinator/dist/cli.js enqueue examples/wasm-kernel-math/job.json --json
# Copy the returned job.id (e.g. job_...) into wait and results:
node packages/coordinator/dist/cli.js wait <JOB_ID> --json
node packages/coordinator/dist/cli.js results <JOB_ID> --json
```

## Expected Results

| Task Key | Function & Args | Expected `result.result` |
| --- | --- | --- |
| `add-squares-3-4` | `add_squares(3, 4)` | `25` |
| `add-squares-12-5` | `add_squares(12, 5)` | `169` |
| `sum-of-squares-10` | `sum_of_squares(10)` | `385` |
| `sum-of-squares-100` | `sum_of_squares(100)` | `338350` |
| `sum-of-squares-1000` | `sum_of_squares(1000)` | `333833500` |
