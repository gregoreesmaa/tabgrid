const DEFAULT_MAX_PAINT_WAIT_MS = 40;

interface PaintGlobal {
  window?: unknown;
  document?: { visibilityState?: string };
  requestAnimationFrame?: (cb: (time: number) => void) => number;
  cancelAnimationFrame?: (id: number) => void;
}

/**
 * Returns true when running in a browser-like environment with a paint loop.
 * Returns false in Node CLI workers and headless Node test runners.
 */
export function isBrowserPaintEnvironment(): boolean {
  const g = globalThis as PaintGlobal;
  return (
    typeof g.window !== 'undefined' &&
    typeof g.document !== 'undefined' &&
    typeof g.requestAnimationFrame === 'function'
  );
}

/**
 * Yields to the browser's rendering pipeline so newly mounted UI transitions
 * (such as entering task rows) can paint frame 1 before heavy synchronous
 * executor setup (fetchAsset, DecompressionStream, JSON.parse, WASM/WebGPU)
 * begins on the main thread.
 *
 * Zero-overhead in Node CLI / Node tests or hidden background tabs.
 * Capped at `maxWaitMs` (default 40ms) so throttled animation frames never stall work.
 */
export function yieldToPaint(
  signal?: AbortSignal,
  maxWaitMs = DEFAULT_MAX_PAINT_WAIT_MS
): Promise<void> {
  if (signal?.aborted || !isBrowserPaintEnvironment()) {
    return Promise.resolve();
  }

  const g = globalThis as PaintGlobal;
  if (g.document?.visibilityState === 'hidden') {
    return Promise.resolve();
  }

  const raf = g.requestAnimationFrame;
  if (typeof raf !== 'function') {
    return Promise.resolve();
  }

  const capMs = Number.isFinite(maxWaitMs) && maxWaitMs >= 0 ? maxWaitMs : DEFAULT_MAX_PAINT_WAIT_MS;

  return new Promise<void>((resolve) => {
    let settled = false;
    let rafId: number | null = null;
    let macroTimer: ReturnType<typeof setTimeout> | null = null;
    let capTimer: ReturnType<typeof setTimeout> | null = null;

    const cleanup = (): void => {
      if (rafId !== null) {
        if (typeof g.cancelAnimationFrame === 'function') {
          g.cancelAnimationFrame(rafId);
        }
        rafId = null;
      }
      if (macroTimer !== null) {
        clearTimeout(macroTimer);
        macroTimer = null;
      }
      if (capTimer !== null) {
        clearTimeout(capTimer);
        capTimer = null;
      }
      if (signal) {
        signal.removeEventListener('abort', finish);
      }
    };

    const finish = (): void => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      resolve();
    };

    if (signal) {
      signal.addEventListener('abort', finish, { once: true });
    }

    capTimer = setTimeout(finish, capMs);

    try {
      rafId = raf(() => {
        rafId = null;
        if (settled) {
          return;
        }
        // Yield one macrotask after rAF so layout/paint/composite complete first.
        macroTimer = setTimeout(finish, 0);
      });
    } catch {
      finish();
    }
  });
}
