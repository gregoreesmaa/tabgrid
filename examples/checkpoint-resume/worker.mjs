/**
 * Self-contained TabGrid js-module worker demonstrating resumable checkpoints
 * (`ctx.checkpoint?.state`, `ctx.saveCheckpoint(...)`) and clean abort handling
 * (`ctx.signal.aborted`).
 *
 * Counts prime numbers in deterministic chunks across `totalSteps` iterations,
 * persisting a checkpoint every `checkpointEvery` steps so a disconnected worker's
 * progress resumes seamlessly on another device.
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

function sleepAbortable(ms, signal) {
  if (ms <= 0) {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason instanceof Error ? signal.reason : createAbortError());
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason instanceof Error ? signal.reason : createAbortError());
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function isPrime(n) {
  if (n < 2) return false;
  if (n === 2) return true;
  if (n % 2 === 0) return false;
  const limit = Math.floor(Math.sqrt(n));
  for (let d = 3; d <= limit; d += 2) {
    if (n % d === 0) return false;
  }
  return true;
}

/**
 * TabGrid js-module entrypoint.
 * @param {Record<string, unknown>} payload
 * @param {import('@tabgrid/engine').ExecutorContext} ctx
 */
export async function run(payload, ctx) {
  checkAborted(ctx.signal);

  const shard = Number.isInteger(payload?.shard) ? payload.shard : 0;
  const startNumber =
    Number.isInteger(payload?.startNumber) && payload.startNumber >= 2
      ? payload.startNumber
      : 2;
  const totalSteps =
    Number.isInteger(payload?.totalSteps) && payload.totalSteps > 0
      ? payload.totalSteps
      : 20;
  const chunkSize =
    Number.isInteger(payload?.chunkSize) && payload.chunkSize > 0
      ? payload.chunkSize
      : 500;
  const checkpointEvery =
    Number.isInteger(payload?.checkpointEvery) && payload.checkpointEvery > 0
      ? payload.checkpointEvery
      : 5;
  const stepDelayMs =
    typeof payload?.stepDelayMs === 'number' && payload.stepDelayMs >= 0
      ? payload.stepDelayMs
      : 250;

  // Restore saved state if this task was re-leased after a disconnect or failure.
  const prior =
    ctx.checkpoint &&
    typeof ctx.checkpoint.state === 'object' &&
    ctx.checkpoint.state !== null
      ? ctx.checkpoint.state
      : null;

  let step = Number.isInteger(prior?.step) ? prior.step : 0;
  let primesFound = Number.isInteger(prior?.primesFound) ? prior.primesFound : 0;
  let checksum = Number.isInteger(prior?.checksum) ? prior.checksum >>> 0 : 0;
  const resumedFromStep = step;
  const resumedCount = Number.isInteger(prior?.resumedCount)
    ? prior.resumedCount + 1
    : prior
      ? 1
      : 0;
  let checkpointsSaved = 0;

  const startMessage =
    resumedFromStep > 0
      ? `Shard ${shard}: resumed from checkpoint at step ${resumedFromStep}/${totalSteps} (${primesFound} primes so far)`
      : `Shard ${shard}: starting fresh (${totalSteps} steps x ${chunkSize} integers)`;

  ctx.reportProgress(step / totalSteps, startMessage);
  ctx.reportGoal?.({
    unitsDone: step,
    unitsTotal: totalSteps,
    unitLabel: 'steps',
    progress: step / totalSteps,
    stage: resumedFromStep > 0 ? 'resumed' : 'starting',
    message: startMessage,
  });

  while (step < totalSteps) {
    checkAborted(ctx.signal);

    const rangeStart = startNumber + step * chunkSize;
    const rangeEnd = rangeStart + chunkSize;
    for (let n = rangeStart; n < rangeEnd; n += 1) {
      if (isPrime(n)) {
        primesFound += 1;
        checksum = (Math.imul(checksum, 31) + n) >>> 0;
      }
    }

    step += 1;
    const progress = step / totalSteps;
    const msg = `Shard ${shard}: step ${step}/${totalSteps} (${primesFound} primes)`;
    ctx.reportProgress(progress, msg);
    ctx.reportGoal?.({
      unitsDone: step,
      unitsTotal: totalSteps,
      unitLabel: 'steps',
      progress,
      stage: 'computing',
      message: msg,
    });

    const shouldCheckpoint = step % checkpointEvery === 0 && step < totalSteps;
    if (shouldCheckpoint && typeof ctx.saveCheckpoint === 'function') {
      await ctx.saveCheckpoint(
        {
          step,
          primesFound,
          checksum,
          resumedCount,
        },
        {
          progress,
          unitsDone: step,
          unitsTotal: totalSteps,
          stage: 'checkpoint',
          message: `Saved checkpoint at step ${step}/${totalSteps}`,
        },
      );
      checkpointsSaved += 1;
    }

    if (step < totalSteps && stepDelayMs > 0) {
      await sleepAbortable(stepDelayMs, ctx.signal);
    }
  }

  return {
    shard,
    startNumber,
    endNumberExclusive: startNumber + totalSteps * chunkSize,
    totalSteps,
    chunkSize,
    primesFound,
    checksum,
    resumedFromStep,
    resumedCount,
    checkpointsSaved,
  };
}
