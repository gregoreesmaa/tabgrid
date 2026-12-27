# Auto-Scheduled Heterogeneous Experiment

Run one experiment seamlessly across **Python CLI**, **Desktop WebGPU**, **iOS Safari**, and **Linux WASM-SIMD** workers without manual tag pinning or hand-tuned node routing.

Both `worker_cpu.py` and `worker_browser.mjs` execute the exact same deterministic 32-bit Mulberry32 Monte Carlo Pi shard math so every device produces bit-identical shard counts.

## Files

| File | Purpose |
| --- | --- |
| `worker_cpu.py` | Self-contained Python worker reading `TABGRID_SHARD_INDEX` / `TABGRID_SHARD_COUNT` and writing `$TABGRID_RESULT_DIR/result.json` |
| `worker_browser.mjs` | Self-contained `js-module` worker for Desktop WebGPU, iOS Safari, and Linux WASM-SIMD (`ctx.reportProgress` + `yieldToPaint`) |
| `multi_backend_job.json` | `JobSpec` using `defaultScheduling: { profile: "auto", allowStragglerHold: true }` and 3 `defaultVariants` |
| `README.md` | Quickstart for 1-command `tabgrid run` and multi-backend `tabgrid plan` / `tabgrid enqueue` |

---

## Option 1: Zero-Ceremony 1-Command Run (`tabgrid run`)

`tabgrid run` automatically hashes and uploads the entrypoint to CAS, expands `--profile`, scales `--shards auto` to your live fleet, and previews or waits for completion.

### Preview the HEFT/Min-Min plan (zero DB writes)

```bash
# Python CLI fleet preview
node packages/coordinator/dist/cli.js run examples/auto-scheduled-experiment/worker_cpu.py \
  --shards 8 \
  --profile python-ml \
  --dry-run-plan

# Browser / JS fleet preview (auto shard count)
node packages/coordinator/dist/cli.js run examples/auto-scheduled-experiment/worker_browser.mjs \
  --shards auto \
  --profile auto \
  --dry-run-plan
```

### Execute and wait for results in 1 command

```bash
# Run Python shards across trusted CLI workers and wait
node packages/coordinator/dist/cli.js run examples/auto-scheduled-experiment/worker_cpu.py \
  --shards 8 \
  --profile python-ml \
  --wait

# Or run browser/WASM/WebGPU shards across connected tabs and wait
node packages/coordinator/dist/cli.js run examples/auto-scheduled-experiment/worker_browser.mjs \
  --shards auto \
  --profile auto \
  --wait
```

---

## Option 2: Heterogeneous Multi-Backend Fleet (`multi_backend_job.json`)

Use `defaultVariants` when you want **every** connected device class to contribute simultaneously to the same 8-shard job:

1. **Stage `worker_browser.mjs` under `./assets`** (and start the coordinator if not already running):
   ```bash
   mkdir -p assets/examples/auto-scheduled-experiment
   cp examples/auto-scheduled-experiment/worker_browser.mjs assets/examples/auto-scheduled-experiment/
   node packages/coordinator/dist/cli.js serve --assets ./assets --db ./tabgrid.db
   ```
   *(PowerShell: `New-Item -ItemType Directory -Force assets/examples/auto-scheduled-experiment | Out-Null; Copy-Item examples/auto-scheduled-experiment/worker_browser.mjs assets/examples/auto-scheduled-experiment/`)*

2. **Connect any mix of workers** (no manual capability flags needed):
   - **Python CLI:** `node packages/coordinator/dist/cli.js join --url http://127.0.0.1:8765 --allow-trusted-commands`
   - **Desktop WebGPU / iOS Safari / Linux WASM-SIMD:** open `http://<host>:8765/` (or `https://<host>:8443/` for remote WebGPU) and click **Subscribe to Tasks**.

3. **Dry-run the schedule, then enqueue and wait:**
   ```bash
   node packages/coordinator/dist/cli.js plan examples/auto-scheduled-experiment/multi_backend_job.json
   node packages/coordinator/dist/cli.js enqueue examples/auto-scheduled-experiment/multi_backend_job.json --wait
   ```

### How `defaultVariants` Routes Every Device Automatically

| Variant ID | Executor | Profile | `speedMultiplier` | Eligible Fleet Members |
| --- | --- | --- | --- | --- |
| `python-ml` | `command` | `python-ml` | `2.0` | Trusted Python CLI workers (`--allow-trusted-commands`) |
| `browser-webgpu` | `js-module` | `gpu-infer` | `1.5` | Desktop WebGPU / WebGPU-capable Safari tabs |
| `browser-wasm` | `js-module` | `wasm-cpu` | `0.6` | iOS Safari, Linux WASM-SIMD browsers, and non-command CLI workers |

---

## How HEFT/Min-Min Prevents Stragglers Without Pinning

You do not need `--tag` pinning or manual worker queues to avoid slow-device tail latency:

1. **Per-variant capability matching & scoring:** When a worker polls for work, the coordinator filters `defaultVariants` to variants the worker can legally run, expands each variant's `scheduling.profile`, and picks the highest-scoring variant for that worker's hardware (`python-ml`, `gpu-infer`, or `wasm-cpu`).
2. **HEFT/Min-Min ETA & `speedMultiplier` + EWMA learning:** The scheduler estimates each worker's finish time (`myEtaMs`) from live hardware benchmarks (`cpuGflops` / `gpuGflops`), asset cache affinity, `speedMultiplier`, and learned per-worker/executor EWMA durations from previous runs.
3. **Automatic Straggler Hold (`allowStragglerHold: true`):** When only a few tail shards remain and a fast worker (e.g., Python CLI or Desktop WebGPU) will drain those shards sooner than a slower worker (e.g., an older mobile browser or software fallback) can finish one shard, the slow worker holds off claiming tail work. Faster nodes absorb the remaining shards and total makespan stays tight without starving slower devices early in the job.
