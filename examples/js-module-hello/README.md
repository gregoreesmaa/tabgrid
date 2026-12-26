# `js-module-hello` (Deterministic Monte Carlo Pi)

A zero-dependency `js-module` example that fans out 8 independent shards
(2,000,000 total deterministic Monte Carlo darts) across any combination of
browser tabs and Node.js CLI workers (`tabgrid join`).

Demonstrates:
- Standard ES module entrypoint `export async function run(payload, ctx)`
- Live progress updates via `ctx.reportProgress(progress, message)`
- Structured goal telemetry via `ctx.reportGoal({ unitsDone, unitsTotal, unitLabel, ... })`
- Cooperative cancellation via `ctx.signal.aborted`

## Files

| File | Description |
| --- | --- |
| `worker.mjs` | Self-contained ES module implementing Mulberry32 Monte Carlo Pi sampling. |
| `job.json` | Ready-to-enqueue 8-shard `JobSpec` (`shard-0` through `shard-7`). |

## Run on TabGrid

### 1. Stage `worker.mjs` into the coordinator assets directory

```bash
mkdir -p assets/examples/js-module-hello
cp examples/js-module-hello/worker.mjs assets/examples/js-module-hello/worker.mjs
```

On Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force assets/examples/js-module-hello | Out-Null
Copy-Item examples/js-module-hello/worker.mjs assets/examples/js-module-hello/worker.mjs
```

### 2. Start the coordinator and join one or more workers

```bash
# Terminal 1: start coordinator
node packages/coordinator/dist/cli.js serve --assets ./assets --db ./tabgrid.db

# Terminal 2: join a headless CLI worker (or open http://127.0.0.1:8765/ and click Subscribe)
node packages/coordinator/dist/cli.js join --url http://127.0.0.1:8765 --name local-cli --concurrency 2
```

### 3. Enqueue, wait, and aggregate the 8 shards

```bash
node packages/coordinator/dist/cli.js enqueue examples/js-module-hello/job.json --json
# Copy the returned job.id (e.g. job_...) into wait and results:
node packages/coordinator/dist/cli.js wait <JOB_ID> --json
node packages/coordinator/dist/cli.js results <JOB_ID> --json
```

Combine all 8 shards into a single Pi estimate directly from stdout:

```bash
node packages/coordinator/dist/cli.js results <JOB_ID> --json | node -e "
  const data = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
  let hits = 0, total = 0;
  for (const r of data.results) {
    hits += r.result.insideCircle;
    total += r.result.samples;
  }
  console.log({ shards: data.results.length, totalDarts: total, piEstimate: (4 * hits) / total });
"
```

Because each shard uses a fixed deterministic seed (`1001..1008`), every run
produces the exact same per-shard `insideCircle` count and combined Pi estimate
(~`3.141`) regardless of which device runs each shard.
