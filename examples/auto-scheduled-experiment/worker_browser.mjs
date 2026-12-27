/**
 * Self-contained TabGrid js-module worker for Desktop WebGPU, iOS Safari,
 * Linux WASM-SIMD, and headless Node CLI fallback.
 *
 * Computes the exact same deterministic 32-bit Mulberry32 Monte Carlo Pi shard
 * workload as `worker_cpu.py`, while reporting live progress via
 * `ctx.reportProgress` and yielding cooperatively to the browser paint loop.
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

/**
 * Cooperative browser paint yield (zero-overhead in Node CLI / background tabs).
 * Matches @tabgrid/engine's `yieldToPaint` contract without external imports.
 */
function yieldToPaint(signal, maxWaitMs = 40) {
  if (signal?.aborted) {
    return Promise.resolve();
  }
  if (
    typeof window === 'undefined' ||
    typeof document === 'undefined' ||
    typeof requestAnimationFrame !== 'function' ||
    document.visibilityState === 'hidden'
  ) {
    return Promise.resolve();
  }

  return new Promise((resolve) => {
    let settled = false;
    let rafId = null;
    let macroTimer = null;
    let capTimer = null;

    const finish = () => {
      if (settled) return;
      settled = true;
      if (rafId !== null && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(rafId);
      }
      if (macroTimer !== null) clearTimeout(macroTimer);
      if (capTimer !== null) clearTimeout(capTimer);
      signal?.removeEventListener('abort', finish);
      resolve();
    };

    signal?.addEventListener('abort', finish, { once: true });
    capTimer = setTimeout(finish, maxWaitMs);
    rafId = requestAnimationFrame(() => {
      rafId = null;
      if (!settled) {
        macroTimer = setTimeout(finish, 0);
      }
    });
  });
}

/** Deterministic 32-bit Mulberry32 PRNG matching worker_cpu.py. */
function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * TabGrid js-module entrypoint.
 * @param {Record<string, unknown>} payload
 * @param {import('@tabgrid/engine').ExecutorContext} ctx
 */
export async function run(payload, ctx) {
  checkAborted(ctx.signal);

  const shard = Number.isInteger(payload?.shard) ? payload.shard : 0;
  const shardCount = Number.isInteger(payload?.totalShards) ? payload.totalShards : 1;
  const seed = Number.isInteger(payload?.seed) ? payload.seed : 4200 + shard + 1;
  const samples =
    typeof payload?.samples === 'number' && payload.samples > 0
      ? Math.floor(payload.samples)
      : 250_000;
  const batchSize =
    typeof payload?.batchSize === 'number' && payload.batchSize > 0
      ? Math.floor(payload.batchSize)
      : 25_000;

  const backend =
    typeof payload?.backend === 'string' && payload.backend.trim().length > 0
      ? payload.backend.trim()
      : ctx.capabilities?.webgpu
        ? 'webgpu'
        : ctx.capabilities?.wasmSimd
          ? 'wasm-simd'
          : 'browser-js';

  const rand = mulberry32(seed);
  const startedAt = Date.now();
  let insideCircle = 0;
  let done = 0;

  ctx.reportProgress(
    0,
    `Shard ${shard}/${shardCount} [${backend}]: starting ${samples} samples`,
  );
  ctx.reportGoal?.({
    unitsDone: 0,
    unitsTotal: samples,
    unitLabel: 'samples',
    progress: 0,
    stage: backend,
    message: `Shard ${shard} initialized (seed=${seed})`,
  });

  await yieldToPaint(ctx.signal);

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
    const piEstimate = (4 * insideCircle) / done;
    ctx.reportProgress(
      progress,
      `Shard ${shard}/${shardCount} [${backend}]: ${done}/${samples} (pi ~ ${piEstimate.toFixed(6)})`,
    );
    ctx.reportGoal?.({
      unitsDone: done,
      unitsTotal: samples,
      unitLabel: 'samples',
      progress,
      stage: backend,
      message: `pi ~ ${piEstimate.toFixed(6)}`,
    });

    if (done < samples) {
      await yieldToPaint(ctx.signal);
    }
  }

  return {
    backend,
    platform: ctx.capabilities?.platform ?? 'unknown',
    shard,
    shardCount,
    seed,
    samples,
    insideCircle,
    piEstimate: (4 * insideCircle) / samples,
    elapsedMs: Date.now() - startedAt,
  };
}
