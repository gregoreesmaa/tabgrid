import { createAbortError } from './executors/types.js';

interface Waiter {
  resolve: (release: () => void) => void;
  reject: (err: unknown) => void;
  cleanup: () => void;
}

/**
 * Lightweight async FIFO mutex for serializing GPU-exclusive tasks on a worker
 * so concurrent lanes cannot oversubscribe WebGPU/MPS/CUDA memory.
 */
export class GpuExclusiveLock {
  private locked = false;
  private readonly waiters: Waiter[] = [];

  get isLocked(): boolean {
    return this.locked;
  }

  get pendingCount(): number {
    return this.waiters.length;
  }

  /**
   * Acquires exclusive lock ownership in strict FIFO order and returns an
   * idempotent release callback. Rejects immediately if `signal` is aborted
   * before ownership is granted.
   */
  acquire(signal?: AbortSignal): Promise<() => void> {
    if (signal?.aborted) {
      return Promise.reject(toAbortError(signal.reason));
    }

    if (!this.locked) {
      this.locked = true;
      return Promise.resolve(this.createReleaser());
    }

    return new Promise<() => void>((resolve, reject) => {
      const waiter: Waiter = {
        resolve,
        reject,
        cleanup: () => {},
      };

      if (signal) {
        const onAbort = (): void => {
          const idx = this.waiters.indexOf(waiter);
          if (idx !== -1) {
            this.waiters.splice(idx, 1);
          }
          waiter.cleanup();
          reject(toAbortError(signal.reason));
        };
        signal.addEventListener('abort', onAbort, { once: true });
        waiter.cleanup = () => {
          signal.removeEventListener('abort', onAbort);
        };
      }

      this.waiters.push(waiter);
    });
  }

  /**
   * Runs `fn` under exclusive lock ownership and guarantees release in `finally`
   * even when `fn` throws or `signal` aborts.
   */
  async runExclusive<T>(fn: () => Promise<T> | T, signal?: AbortSignal): Promise<T> {
    const release = await this.acquire(signal);
    try {
      return await fn();
    } finally {
      release();
    }
  }

  private createReleaser(): () => void {
    let released = false;
    return () => {
      if (released) {
        return;
      }
      released = true;
      this.dispatchNext();
    };
  }

  private dispatchNext(): void {
    const next = this.waiters.shift();
    if (!next) {
      this.locked = false;
      return;
    }
    next.cleanup();
    next.resolve(this.createReleaser());
  }
}

function toAbortError(reason: unknown): Error {
  if (reason instanceof Error) {
    return reason;
  }
  return createAbortError(
    typeof reason === 'string' && reason.length > 0
      ? reason
      : 'GPU exclusive lock wait aborted',
  );
}
