import { afterEach, describe, expect, it, vi } from 'vitest';
import type { DeviceCapabilities, TaskRecord } from '@tabgrid/protocol';
import {
  BuiltinDemoExecutor,
  type ExecutorContext,
} from '../src/executors/index.js';
import { WakeLockManager } from '../src/wake_lock.js';

function makeCapabilities(): DeviceCapabilities {
  return {
    webgpu: false,
    shaderF16: false,
    maxBufferSize: 0,
    wasmSimd: true,
    cores: 4,
    memoryGb: 8,
    opfs: false,
    wakeLock: false,
    platform: 'linux',
    gpuVendor: 'unknown',
    gpuRenderer: 'unknown',
    tags: [],
  };
}

function makeDemoTask(payload: Record<string, unknown>): TaskRecord {
  const now = Date.now();
  return {
    id: 'task-demo-hardening',
    jobId: 'job-demo-hardening',
    key: 'demo-1',
    executor: 'builtin-demo',
    payload,
    assets: [],
    status: 'leased',
    priority: 0,
    attempts: 1,
    maxAttempts: 1,
    timeoutMs: 30_000,
    progress: 0,
    createdAt: now,
    updatedAt: now,
  };
}

function makeContext(
  payload: Record<string, unknown>,
  signal?: AbortSignal,
): ExecutorContext {
  return {
    task: makeDemoTask(payload),
    capabilities: makeCapabilities(),
    fetchAsset: async () => new ArrayBuffer(0),
    reportProgress: () => {},
    signal: signal ?? new AbortController().signal,
  };
}

describe('WakeLockManager late sentinel leak prevention', () => {
  const originalNavigatorDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  const origDocument = (globalThis as { document?: unknown }).document;
  const origWindow = (globalThis as { window?: unknown }).window;

  function setMockNavigator(value: unknown): void {
    Object.defineProperty(globalThis, 'navigator', {
      value,
      configurable: true,
      writable: true,
    });
  }

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    const g = globalThis as { document?: unknown; window?: unknown };
    if (originalNavigatorDescriptor) {
      Object.defineProperty(globalThis, 'navigator', originalNavigatorDescriptor);
    } else {
      delete (globalThis as Record<string, unknown>).navigator;
    }
    if (origDocument === undefined) delete g.document;
    else g.document = origDocument;
    if (origWindow === undefined) delete g.window;
    else g.window = origWindow;
  });

  it('releases a late-resolving native WakeLockSentinel after acquire timeout', async () => {
    vi.useFakeTimers();

    let resolveWakeLock!: (sentinel: {
      released: boolean;
      release: () => Promise<void>;
      addEventListener: () => void;
      removeEventListener: () => void;
    }) => void;

    const requestMock = vi.fn(
      () =>
        new Promise<{
          released: boolean;
          release: () => Promise<void>;
          addEventListener: () => void;
          removeEventListener: () => void;
        }>((resolve) => {
          resolveWakeLock = resolve;
        }),
    );

    const g = globalThis as {
      document?: unknown;
      window?: unknown;
    };
    setMockNavigator({ wakeLock: { request: requestMock } });
    delete g.document;
    delete g.window;

    const manager = new WakeLockManager();
    const enablePromise = manager.enable();

    // Advance past LAYER_REQUEST_TIMEOUT_MS (1500ms) so withTimeout rejects.
    await vi.advanceTimersByTimeAsync(1_500);
    const active = await enablePromise;
    expect(active).toBe(false);
    expect(manager.isActive()).toBe(false);

    // Now the browser resolves the timed-out wakeLock.request promise.
    const lateRelease = vi.fn(async () => {});
    resolveWakeLock({
      released: false,
      release: lateRelease,
      addEventListener: () => {},
      removeEventListener: () => {},
    });

    // Flush microtasks so the late handler runs.
    await Promise.resolve();
    await Promise.resolve();

    expect(lateRelease).toHaveBeenCalledTimes(1);
    await manager.disable();
  });

  it('retains a timely native WakeLockSentinel and releases it only on disable', async () => {
    vi.useFakeTimers();

    const releaseSpy = vi.fn(async () => {});
    const sentinel = {
      released: false,
      release: releaseSpy,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    };

    const g = globalThis as {
      document?: unknown;
      window?: unknown;
    };
    setMockNavigator({ wakeLock: { request: vi.fn(async () => sentinel) } });
    delete g.document;
    delete g.window;

    const manager = new WakeLockManager();
    const active = await manager.enable();
    expect(active).toBe(true);
    expect(releaseSpy).not.toHaveBeenCalled();

    await manager.disable();
    expect(releaseSpy).toHaveBeenCalledTimes(1);
  });
});

describe('BuiltinDemoExecutor bounds, event-loop yields, and abort responsiveness', () => {
  const origWindow = (globalThis as { window?: unknown }).window;
  const origDocument = (globalThis as { document?: unknown }).document;
  const origRaf = (globalThis as { requestAnimationFrame?: unknown }).requestAnimationFrame;
  const origCancelRaf = (globalThis as { cancelAnimationFrame?: unknown }).cancelAnimationFrame;

  afterEach(() => {
    vi.restoreAllMocks();
    const g = globalThis as {
      window?: unknown;
      document?: unknown;
      requestAnimationFrame?: unknown;
      cancelAnimationFrame?: unknown;
    };
    if (origWindow === undefined) delete g.window;
    else g.window = origWindow;
    if (origDocument === undefined) delete g.document;
    else g.document = origDocument;
    if (origRaf === undefined) delete g.requestAnimationFrame;
    else g.requestAnimationFrame = origRaf;
    if (origCancelRaf === undefined) delete g.cancelAnimationFrame;
    else g.cancelAnimationFrame = origCancelRaf;
  });

  it('enforces safe upper bounds for matmul size (1024) and mandelbrot maxIter (20000)', async () => {
    const exec = new BuiltinDemoExecutor();

    await expect(
      exec.execute(makeContext({ demo: 'matmul', size: 1025 })),
    ).rejects.toThrow(/exceeds maximum \(1024\)/);

    await expect(
      exec.execute(makeContext({ demo: 'mandelbrot-tile', width: 8, height: 8, maxIter: 20_001 })),
    ).rejects.toThrow(/exceeds maximum \(20000\)/);
  });

  it('yields periodically in matmul and mandelbrot-tile so timers and aborts are never starved', async () => {
    const exec = new BuiltinDemoExecutor();

    // Verify browser paint yields are invoked across row blocks in matmul & mandelbrot.
    let rafCount = 0;
    const g = globalThis as {
      window?: unknown;
      document?: unknown;
      requestAnimationFrame?: (cb: (t: number) => void) => number;
      cancelAnimationFrame?: (id: number) => void;
    };
    g.window = {};
    g.document = { visibilityState: 'visible' };
    g.requestAnimationFrame = vi.fn((cb: (t: number) => void) => {
      rafCount += 1;
      setTimeout(() => cb(16), 0);
      return rafCount;
    });
    g.cancelAnimationFrame = vi.fn();

    await exec.execute(makeContext({ demo: 'matmul', size: 33, seed: 1 }));
    expect(rafCount).toBeGreaterThanOrEqual(2);

    const prevRafCount = rafCount;
    await exec.execute(
      makeContext({
        demo: 'mandelbrot-tile',
        width: 16,
        height: 33,
        maxIter: 32,
      }),
    );
    expect(rafCount - prevRafCount).toBeGreaterThanOrEqual(2);

    // Verify mid-flight abort via setTimeout fires during CPU-heavy Node loops.
    delete g.window;
    delete g.document;
    delete g.requestAnimationFrame;
    delete g.cancelAnimationFrame;

    const acMatmul = new AbortController();
    setTimeout(() => acMatmul.abort(new Error('matmul timer abort')), 15);
    await expect(
      exec.execute(makeContext({ demo: 'matmul', size: 512, seed: 42 }, acMatmul.signal)),
    ).rejects.toThrow(/matmul timer abort/);

    const acMandel = new AbortController();
    setTimeout(() => acMandel.abort(new Error('mandelbrot timer abort')), 15);
    await expect(
      exec.execute(
        makeContext(
          {
            demo: 'mandelbrot-tile',
            width: 512,
            height: 512,
            maxIter: 2_000,
            xMin: -0.75,
            xMax: -0.74,
            yMin: 0.1,
            yMax: 0.11,
          },
          acMandel.signal,
        ),
      ),
    ).rejects.toThrow(/mandelbrot timer abort/);
  });
});
