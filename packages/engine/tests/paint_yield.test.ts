import type { DeviceCapabilities, LeaseGrant, TaskRecord, WorkerRecord } from '@tabgrid/protocol';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { GridClient } from '../src/client.js';
import { ExecutorRegistry, JsModuleExecutor, type ExecutorContext } from '../src/executors/index.js';
import { isBrowserPaintEnvironment, yieldToPaint } from '../src/paint_yield.js';
import { VolunteerNode } from '../src/scheduler.js';

interface MutablePaintGlobal {
  window?: unknown;
  document?: { visibilityState?: string };
  requestAnimationFrame?: (cb: (time: number) => void) => number;
  cancelAnimationFrame?: (id: number) => void;
}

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
    platform: 'ios',
    gpuVendor: 'apple',
    gpuRenderer: 'apple-gpu',
    cpuGflops: 20,
    gpuGflops: 0,
    tags: ['auto']
  };
}

function makeWorker(): WorkerRecord {
  return {
    id: 'w-browser',
    name: 'iPhone',
    status: 'online',
    capabilities: makeCapabilities(),
    completedTasks: 0,
    failedTasks: 0,
    lastHeartbeatAt: 1_000,
    connectedAt: 1_000
  };
}

function makeTask(overrides: Partial<TaskRecord> = {}): TaskRecord {
  return {
    id: overrides.id ?? 't-paint-1',
    jobId: overrides.jobId ?? 'j-1',
    key: overrides.key ?? 'shard-0',
    executor: overrides.executor ?? 'builtin-demo',
    payload: overrides.payload ?? {},
    assets: overrides.assets ?? [],
    status: overrides.status ?? 'leased',
    priority: overrides.priority ?? 0,
    attempts: overrides.attempts ?? 1,
    maxAttempts: overrides.maxAttempts ?? 3,
    timeoutMs: overrides.timeoutMs ?? 5_000,
    progress: overrides.progress ?? 0,
    createdAt: 1_000,
    updatedAt: 1_000,
    ...(overrides.entrypoint !== undefined ? { entrypoint: overrides.entrypoint } : {})
  };
}

describe('yieldToPaint and task-arrival paint yielding', () => {
  const g = globalThis as MutablePaintGlobal;
  const origWindow = g.window;
  const origDocument = g.document;
  const origRaf = g.requestAnimationFrame;
  const origCancelRaf = g.cancelAnimationFrame;

  afterEach(() => {
    if (origWindow === undefined) delete g.window;
    else g.window = origWindow;
    if (origDocument === undefined) delete g.document;
    else g.document = origDocument;
    if (origRaf === undefined) delete g.requestAnimationFrame;
    else g.requestAnimationFrame = origRaf;
    if (origCancelRaf === undefined) delete g.cancelAnimationFrame;
    else g.cancelAnimationFrame = origCancelRaf;
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('resolves immediately with 0ms overhead in Node CLI environments', async () => {
    delete g.window;
    delete g.document;
    delete g.requestAnimationFrame;

    expect(isBrowserPaintEnvironment()).toBe(false);

    vi.useFakeTimers();
    let done = false;
    const p = yieldToPaint().then(() => {
      done = true;
    });
    await p;
    expect(done).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('yields to requestAnimationFrame + macrotask in visible browser environments', async () => {
    vi.useFakeTimers();
    const rafCallbacks = new Map<number, (time: number) => void>();
    let nextRafId = 1;

    g.window = {};
    g.document = { visibilityState: 'visible' };
    g.requestAnimationFrame = vi.fn((cb: (time: number) => void) => {
      const id = nextRafId++;
      rafCallbacks.set(id, cb);
      return id;
    });
    g.cancelAnimationFrame = vi.fn((id: number) => {
      rafCallbacks.delete(id);
    });

    expect(isBrowserPaintEnvironment()).toBe(true);

    let resolved = false;
    const promise = yieldToPaint(undefined, 40).then(() => {
      resolved = true;
    });

    await Promise.resolve();
    expect(resolved).toBe(false);
    expect(g.requestAnimationFrame).toHaveBeenCalledTimes(1);

    // Firing rAF schedules a 0ms macrotask so layout/paint finish before resuming JS
    const cb = rafCallbacks.get(1)!;
    rafCallbacks.clear();
    cb(16);
    await Promise.resolve();
    expect(resolved).toBe(false);

    vi.advanceTimersByTime(0);
    await promise;
    expect(resolved).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('caps wait at maxWaitMs when requestAnimationFrame is throttled and cancels orphaned rAF', async () => {
    vi.useFakeTimers();
    g.window = {};
    g.document = { visibilityState: 'visible' };
    g.requestAnimationFrame = vi.fn(() => 42);
    g.cancelAnimationFrame = vi.fn();

    let resolved = false;
    const promise = yieldToPaint(undefined, 40).then(() => {
      resolved = true;
    });

    vi.advanceTimersByTime(39);
    await Promise.resolve();
    expect(resolved).toBe(false);

    vi.advanceTimersByTime(1);
    await promise;
    expect(resolved).toBe(true);
    expect(g.cancelAnimationFrame).toHaveBeenCalledWith(42);
  });

  it('resolves immediately in hidden background tabs without scheduling rAF', async () => {
    vi.useFakeTimers();
    g.window = {};
    g.document = { visibilityState: 'hidden' };
    g.requestAnimationFrame = vi.fn(() => 1);
    g.cancelAnimationFrame = vi.fn();

    let resolved = false;
    await yieldToPaint().then(() => {
      resolved = true;
    });
    expect(resolved).toBe(true);
    expect(g.requestAnimationFrame).not.toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);
  });

  it('aborts cleanly mid-wait and releases rAF + timers', async () => {
    vi.useFakeTimers();
    g.window = {};
    g.document = { visibilityState: 'visible' };
    g.requestAnimationFrame = vi.fn(() => 7);
    g.cancelAnimationFrame = vi.fn();

    const ac = new AbortController();
    let resolved = false;
    const promise = yieldToPaint(ac.signal, 40).then(() => {
      resolved = true;
    });

    ac.abort('cancelled');
    await promise;
    expect(resolved).toBe(true);
    expect(g.cancelAnimationFrame).toHaveBeenCalledWith(7);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('VolunteerNode yields to browser paint after emitting claimed state before starting executor', async () => {
    vi.useFakeTimers();
    const rafQueue: Array<(time: number) => void> = [];
    g.window = {};
    g.document = { visibilityState: 'visible' };
    g.requestAnimationFrame = vi.fn((cb: (time: number) => void) => {
      rafQueue.push(cb);
      return rafQueue.length;
    });
    g.cancelAnimationFrame = vi.fn();

    const task = makeTask({ id: 't-browser-1', key: 'tile-0' });
    const lease: LeaseGrant = {
      task,
      leaseToken: 'tok-1',
      leaseExpiresAt: 60_000,
      heartbeatIntervalMs: 15_000
    };
    const claimQueue: Array<LeaseGrant | null> = [lease, null];
    const events: string[] = [];

    const registry = new ExecutorRegistry();
    registry.register({
      kind: 'builtin-demo',
      execute: vi.fn(async () => {
        events.push('executor.start');
        return { ok: true };
      })
    });

    const mockClient = {
      getBaseUrl: () => 'http://127.0.0.1:8765',
      register: vi.fn(async () => makeWorker()),
      heartbeat: vi.fn(async () => ({ worker: makeWorker(), leaseExpiresAt: 90_000, rttMs: 5 })),
      setOffline: vi.fn(async () => {}),
      claimTask: vi.fn(async () => claimQueue.shift() ?? null),
      completeTask: vi.fn(async () => makeTask({ status: 'completed' })),
      failTask: vi.fn(async () => makeTask({ status: 'failed' })),
      saveCheckpoint: vi.fn(),
      pingHealth: vi.fn(async () => ({ ok: true, rttMs: 5 })),
      subscribeEvents: vi.fn(() => () => {}),
      getOfflineUrl: vi.fn(() => 'http://127.0.0.1:8765/api/workers/w-browser/offline'),
      releaseLeaseTracking: vi.fn()
    } as unknown as GridClient;

    const node = new VolunteerNode({
      client: mockClient,
      registry,
      probeFn: async () => makeCapabilities(),
      useWakeLock: false,
      externalEvents: true
    });

    node.onStateChange((_state, snap) => {
      if (snap.activeTasks.some((t) => t.id === 't-browser-1') && !events.includes('ui.claimed')) {
        events.push('ui.claimed');
      }
    });

    await node.subscribe();
    for (let i = 0; i < 6; i += 1) {
      await Promise.resolve();
    }

    // State emitted so UI can mount the entering row, but executor has NOT started before frame 1 paints
    expect(events).toEqual(['ui.claimed']);
    expect(rafQueue.length).toBeGreaterThanOrEqual(1);

    // Browser paints frame 1
    const cb = rafQueue.shift()!;
    cb(16);
    vi.advanceTimersByTime(0);
    for (let i = 0; i < 10; i += 1) {
      await Promise.resolve();
    }

    expect(events).toEqual(['ui.claimed', 'executor.start']);
    expect(mockClient.completeTask).toHaveBeenCalledTimes(1);

    await node.stopNow();
  });

  it('JsModuleExecutor yields to paint before executing entryFn in browser environments', async () => {
    vi.useFakeTimers();
    const rafQueue: Array<(time: number) => void> = [];
    g.window = {};
    g.document = { visibilityState: 'visible' };
    g.requestAnimationFrame = vi.fn((cb: (time: number) => void) => {
      rafQueue.push(cb);
      return rafQueue.length;
    });
    g.cancelAnimationFrame = vi.fn();

    const order: string[] = [];
    const executor = new JsModuleExecutor({
      loader: async () => ({
        run: () => {
          order.push('entryFn');
          return { done: true };
        }
      })
    });

    const ctx: ExecutorContext = {
      task: makeTask({
        id: 't-js-1',
        executor: 'js-module',
        entrypoint: 'https://example.test/task.js'
      }),
      capabilities: makeCapabilities(),
      fetchAsset: async () => new ArrayBuffer(0),
      reportProgress: (p) => {
        order.push(`progress:${p}`);
      },
      reportGoal: () => {},
      saveCheckpoint: async () => {},
      signal: new AbortController().signal
    };

    const execPromise = executor.execute(ctx);
    for (let i = 0; i < 6; i += 1) {
      await Promise.resolve();
    }

    // Progress 0.35 reported, waiting for paint frame before entryFn runs
    expect(order).toEqual(['progress:0.1', 'progress:0.35']);
    expect(rafQueue.length).toBe(1);

    rafQueue.shift()!(16);
    vi.advanceTimersByTime(0);
    const result = await execPromise;
    expect(result).toEqual({ done: true });
    expect(order).toEqual(['progress:0.1', 'progress:0.35', 'entryFn', 'progress:1']);
  });
});
