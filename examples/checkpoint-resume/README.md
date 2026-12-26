# `checkpoint-resume` (Resumable Checkpointing & Seamless Failover)

Demonstrates TabGrid's durable task checkpointing on a long-running `js-module`
workload that counts primes in deterministic chunks:

- Restores prior state from `ctx.checkpoint?.state` when a task is re-leased
- Persists progress every `checkpointEvery` steps via `await ctx.saveCheckpoint(state, opts)`
- Handles lease cancellation or worker shutdown cleanly via `ctx.signal.aborted`
- Resumes mid-computation on a surviving browser tab or CLI worker without losing completed chunks

## Files

| File | Description |
| --- | --- |
| `worker.mjs` | Resumable ES module counting primes across `totalSteps` chunks of `chunkSize` integers. |
| `job.json` | 2-task `JobSpec` (`range-0`: `[2, 10002)`, `range-1`: `[10002, 20002)`) with `maxAttempts: 5` and checkpoints every 5 steps. |

## Run on TabGrid

### 1. Stage `worker.mjs` into the coordinator assets directory

```bash
mkdir -p assets/examples/checkpoint-resume
cp examples/checkpoint-resume/worker.mjs assets/examples/checkpoint-resume/worker.mjs
```

On Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force assets/examples/checkpoint-resume | Out-Null
Copy-Item examples/checkpoint-resume/worker.mjs assets/examples/checkpoint-resume/worker.mjs
```

### 2. Start the coordinator and join two workers

```bash
# Terminal 1: start coordinator
node packages/coordinator/dist/cli.js serve --assets ./assets --db ./tabgrid.db

# Terminal 2: Worker A
node packages/coordinator/dist/cli.js join --url http://127.0.0.1:8765 --name worker-a

# Terminal 3: Worker B (or open http://127.0.0.1:8765/ in a browser tab and click Subscribe)
node packages/coordinator/dist/cli.js join --url http://127.0.0.1:8765 --name worker-b
```

### 3. Enqueue the job and test live worker failover

```bash
node packages/coordinator/dist/cli.js enqueue examples/checkpoint-resume/job.json --json
```

While tasks are running (~5 seconds per task at `stepDelayMs: 250`):
1. Watch the dashboard (`http://127.0.0.1:8765/`) or terminal logs until a task passes step 5 or 10 (checkpoint saved).
2. Kill **Worker A** (`Ctrl+C` or close its browser tab).
3. The coordinator detects the dropped lease, re-queues the task with its latest saved `ctx.checkpoint`, and leases it to **Worker B**.
4. **Worker B** restores `{ step, primesFound, checksum }` from `ctx.checkpoint.state` and finishes only the remaining steps!

### 4. Inspect final results

```bash
node packages/coordinator/dist/cli.js wait <JOB_ID> --json
node packages/coordinator/dist/cli.js results <JOB_ID> --json
```

## Expected Deterministic Counts

Regardless of how many times a task is interrupted and resumed across devices,
the mathematical output is always identical:

| Task Key | Range | `primesFound` | Notes |
| --- | --- | --- | --- |
| `range-0` | `[2, 10002)` | `1229` | `resumedFromStep > 0` if failed over mid-run |
| `range-1` | `[10002, 20002)` | `1033` | `resumedFromStep > 0` if failed over mid-run |
