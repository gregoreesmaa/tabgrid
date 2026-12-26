import type { TaskRecord } from '@tabgrid/protocol';
import type { ExecutorContext } from './executors/index.js';

export type RunnableExecutor =
  | ((ctx: ExecutorContext) => Promise<unknown>)
  | { execute(ctx: ExecutorContext): Promise<unknown> };

export class TaskTimeoutError extends Error {
  readonly taskId: string;
  readonly timeoutMs: number;

  constructor(taskId: string, timeoutMs: number) {
    super(`Task "${taskId}" timed out after ${timeoutMs}ms`);
    this.name = 'TaskTimeoutError';
    this.taskId = taskId;
    this.timeoutMs = timeoutMs;
  }
}

export class TaskAbortedError extends Error {
  readonly taskId: string;
  readonly reason?: unknown;

  constructor(taskId: string, reason?: unknown) {
    super(`Task "${taskId}" was aborted`);
    this.name = 'TaskAbortedError';
    this.taskId = taskId;
    this.reason = reason;
  }
}

/**
 * Executes a task under an AbortController timeout guard.
 * Guarantees the worker lane is released on timeout or caller abort even if
 * the underlying executor does not cooperatively exit.
 */
export async function runTaskWithTimeout(
  executor: RunnableExecutor,
  task: TaskRecord,
  ctx: ExecutorContext,
  timeoutMs: number
): Promise<unknown> {
  if (ctx.signal.aborted) {
    throw new TaskAbortedError(task.id, ctx.signal.reason);
  }

  const controller = new AbortController();
  const mergedCtx: ExecutorContext = {
    ...ctx,
    task,
    signal: controller.signal
  };

  let timer: ReturnType<typeof setTimeout> | undefined;
  let onParentAbort: (() => void) | undefined;

  const racePromises: Promise<unknown>[] = [];

  if (Number.isFinite(timeoutMs) && timeoutMs > 0) {
    const clampedTimeoutMs = Math.min(timeoutMs, 0x7fffffff);
    racePromises.push(
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => {
          const timeoutError = new TaskTimeoutError(task.id, timeoutMs);
          // Reject before aborting so synchronous abort listeners inside the
          // executor cannot settle Promise.race ahead of TaskTimeoutError.
          reject(timeoutError);
          controller.abort(timeoutError);
        }, clampedTimeoutMs);
      })
    );
  }

  racePromises.push(
    new Promise<never>((_, reject) => {
      onParentAbort = () => {
        const abortError = new TaskAbortedError(task.id, ctx.signal.reason);
        reject(abortError);
        controller.abort(abortError);
      };
      ctx.signal.addEventListener('abort', onParentAbort, { once: true });
    })
  );

  let execPromise: Promise<unknown>;
  try {
    execPromise = Promise.resolve(
      typeof executor === 'function'
        ? executor(mergedCtx)
        : executor.execute(mergedCtx)
    );
  } catch (err) {
    execPromise = Promise.reject(err);
  }

  // Prevent unhandled rejection if a timeout or parent abort wins the race
  // and the executor rejects asynchronously afterward.
  execPromise.catch(() => {});
  racePromises.push(execPromise);

  try {
    return await Promise.race(racePromises);
  } finally {
    if (timer !== undefined) {
      clearTimeout(timer);
      timer = undefined;
    }
    if (onParentAbort) {
      ctx.signal.removeEventListener('abort', onParentAbort);
      onParentAbort = undefined;
    }
  }
}
