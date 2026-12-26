/**
 * Self-contained TabGrid js-module worker: deterministic Monte Carlo Pi estimation.
 * Runs identically in browser tabs and headless Node.js CLI workers.
 */

function createAbortError(message = 'Task aborted') {
  if (typeof DOMException === 'function') {
    return new DOMException(message, 'AbortError');
  }
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}

function checkAborted(signal) {
  if (signal?.aborted) {
    throw signal.reason instanceof Error ? signal.reason : createAbortError();
  }
}

/** Fast, deterministic 32-bit PRNG (Mulberry32). */
function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function yieldTick() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * TabGrid js-module entrypoint.
 * @param {Record<string, unknown>} payload
 * @param {import('@tabgrid/engine').ExecutorContext} ctx
 */
export async function run(payload, ctx) {
  checkAborted(ctx.signal);

  const shard = Number.isInteger(payload?.shard) ? payload.shard : 0;
  const seed = Number.isInteger(payload?.seed) ? payload.seed : shard + 1;
  const samples =
    typeof payload?.samples === 'number' && payload.samples > 0
      ? Math.floor(payload.samples)
      : 250_000;
  const batchSize =
    typeof payload?.batchSize === 'number' && payload.batchSize > 0
      ? Math.floor(payload.batchSize)
      : 25_000;

  const rand = mulberry32(seed);
  const startedAt = Date.now();
  let insideCircle = 0;
  let done = 0;

  ctx.reportProgress(0, `Shard ${shard}: starting ${samples} Monte Carlo darts`);
  ctx.reportGoal?.({
    unitsDone: 0,
    unitsTotal: samples,
    unitLabel: 'darts',
    progress: 0,
    stage: 'sampling',
    message: `Shard ${shard} initialized (seed=${seed})`,
  });

  while (done < samples) {
    checkAborted(ctx.signal);
    const limit = Math.min(samples, done + batchSize);
    for (let i = done; i < limit; i += 1) {
      const x = rand();
      const y = rand();
      if (x * x + y * y <= 1.0) {
        insideCircle += 1;
      }
    }
    done = limit;

    const progress = done / samples;
    const estimate = (4 * insideCircle) / done;
    ctx.reportProgress(
      progress,
      `Shard ${shard}: ${done}/${samples} darts (pi ~ ${estimate.toFixed(5)})`,
    );
    ctx.reportGoal?.({
      unitsDone: done,
      unitsTotal: samples,
      unitLabel: 'darts',
      progress,
      stage: 'sampling',
      message: `pi ~ ${estimate.toFixed(5)}`,
    });

    if (done < samples) {
      await yieldTick();
    }
  }

  const piEstimate = (4 * insideCircle) / samples;
  return {
    shard,
    seed,
    samples,
    insideCircle,
    piEstimate,
    durationMs: Date.now() - startedAt,
  };
}
