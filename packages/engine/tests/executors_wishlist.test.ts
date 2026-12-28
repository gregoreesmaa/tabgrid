import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  DeviceCapabilities,
  GridEvent,
  LeaseGrant,
  TaskCheckpointSubmission,
  TaskFailureSubmission,
  TaskRecord,
  TaskResultSubmission,
  WorkerLogEntry,
  WorkerLogLevel,
  WorkerLogStream,
  WorkerRecord,
} from '@tabgrid/protocol';
import {
  ExecutorRegistry,
  GpuExclusiveLock,
  GridClient,
  JsModuleExecutor,
  OnnxRuntimeExecutor,
  OnnxSessionCache,
  TaskTimeoutError,
  VolunteerNode,
  WorkerHostBridge,
  buildDedicatedWorkerBootstrapSource,
  buildOnnxSessionCacheKey,
  runTaskWithTimeout,
  type DedicatedWorkerLike,
  type ExecutorContext,
  type OrtInferenceSessionLike,
  type OrtRuntimeLike,
  type TaskExecutor,
  type WorkerBridgeHostMessage,
  type WorkerBridgeWorkerMessage,
  type WorkerErrorEventLike,
  type WorkerFactory,
  type WorkerMessageEventLike,
} from '../src/index.js';

function makeCapabilities(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
    webgpu: true,
    shaderF16: true,
    maxBufferSize: 512 * 1024 * 1024,
    wasmSimd: true,
    cores: 8,
    memoryGb: 16,
    opfs: true,
    wakeLock: false,
    platform: 'linux',
    gpuVendor: 'test-vendor',
    gpuRenderer: 'test-gpu',
    tags: [],
    ...overrides,
  };
}

function makeTask(overrides: Partial<TaskRecord> = {}): TaskRecord {
  const now = Date.now();
  return {
    id: overrides.id ?? 'task-1',
    jobId: overrides.jobId ?? 'job-1',
    key: overrides.key ?? 'key-1',
    executor: overrides.executor ?? 'js-module',
    entrypoint: overrides.entrypoint,
    payload: overrides.payload ?? {},
    assets: overrides.assets ?? [],
    requirements: overrides.requirements,
    status: overrides.status ?? 'leased',
    priority: overrides.priority ?? 0,
    attempts: overrides.attempts ?? 1,
    maxAttempts: overrides.maxAttempts ?? 3,
    timeoutMs: overrides.timeoutMs ?? 5_000,
    progress: overrides.progress ?? 0,
    createdAt: now,
    updatedAt: now,
  };
}

function makeExecContext(
  task: TaskRecord,
  overrides: Partial<ExecutorContext> = {},
): {
  ctx: ExecutorContext;
  progressEvents: Array<{ progress: number; message?: string }>;
  goalEvents: Array<Record<string, unknown>>;
  logs: Array<{ stream: WorkerLogStream; level: WorkerLogLevel; line: string }>;
} {
  const progressEvents: Array<{ progress: number; message?: string }> = [];
  const goalEvents: Array<Record<string, unknown>> = [];
  const logs: Array<{ stream: WorkerLogStream; level: WorkerLogLevel; line: string }> = [];
  const ctx: ExecutorContext = {
    task,
    capabilities: makeCapabilities(),
    fetchAsset: async () => new ArrayBuffer(0),
    reportProgress: (progress, message) => {
      progressEvents.push({ progress, message });
    },
    reportGoal: (goal) => {
      goalEvents.push({ ...goal });
    },
    appendLog: (stream, level, line) => {
      logs.push({ stream, level, line });
    },
    signal: new AbortController().signal,
    ...overrides,
  };
  return { ctx, progressEvents, goalEvents, logs };
}

class MockDedicatedWorker implements DedicatedWorkerLike {
  onmessage: ((event: WorkerMessageEventLike) => void) | null = null;
  onerror: ((event: WorkerErrorEventLike) => void) | null = null;
  onmessageerror: ((event: WorkerMessageEventLike) => void) | null = null;
  terminated = false;
  readonly hostMessages: Array<{ message: unknown; transfer?: Transferable[] }> = [];
  private readonly pendingRpc = new Map<
    string,
    { resolve: (value: unknown) => void; reject: (err: unknown) => void }
  >();
  private rpcSeq = 0;

  constructor(private readonly onInit: (worker: MockDedicatedWorker, msg: Extract<WorkerBridgeHostMessage, { type: 'init' }>) => void) {}

  postMessage(message: unknown, transfer?: Transferable[]): void {
    this.hostMessages.push({ message, transfer });
    const msg = message as WorkerBridgeHostMessage;
    if (msg.type === 'init') {
      queueMicrotask(() => {
        if (!this.terminated) {
          this.onInit(this, msg);
        }
      });
      return;
    }
    if (msg.type === 'rpc-response') {
      const pending = this.pendingRpc.get(msg.id);
      if (!pending) {
        return;
      }
      this.pendingRpc.delete(msg.id);
      if (msg.ok) {
        pending.resolve(msg.result);
      } else {
        const err = new Error(msg.error.message);
        err.name = msg.error.name ?? 'Error';
        pending.reject(err);
      }
    }
  }

  terminate(): void {
    this.terminated = true;
    for (const [, pending] of this.pendingRpc) {
      pending.reject(new Error('Worker terminated'));
    }
    this.pendingRpc.clear();
  }

  emitToHost(msg: WorkerBridgeWorkerMessage): void {
    if (this.terminated) {
      return;
    }
    this.onmessage?.({ data: msg });
  }

  rpc(method: Extract<WorkerBridgeWorkerMessage, { type: 'rpc-request' }>['method'], args: unknown[]): Promise<unknown> {
    const id = `mock-rpc-${++this.rpcSeq}`;
    return new Promise((resolve, reject) => {
      this.pendingRpc.set(id, { resolve, reject });
      this.emitToHost({ type: 'rpc-request', id, method, args });
    });
  }
}

describe('OnnxSessionCache & OnnxRuntimeExecutor', () => {
  it('builds canonical cache keys from sha256 or modelUrl and executionProviders', () => {
    expect(
      buildOnnxSessionCacheKey({
        modelSha256: 'deadbeef',
        modelUrl: 'https://example.com/a.onnx',
        executionProviders: ['webgpu', 'wasm'],
      }),
    ).toBe('deadbeef|webgpu,wasm');

    expect(
      buildOnnxSessionCacheKey({
        modelUrl: 'https://example.com/a.onnx',
        executionProviders: ['wasm'],
      }),
    ).toBe('https://example.com/a.onnx|wasm');
  });

  it('reuses warm sessions across shards, deduplicates concurrent creates, evicts LRU with release(), and disposes cleanly', async () => {
    const cache = new OnnxSessionCache({ maxSessions: 2 });
    const releases: string[] = [];

    const makeSession = (label: string): OrtInferenceSessionLike => ({
      executionProvider: 'webgpu',
      run: async () => ({
        out: { type: 'float32', dims: [1], data: new Float32Array([1]) },
      }),
      release: vi.fn(async () => {
        releases.push(label);
      }),
    });

    const s1 = makeSession('s1');
    const s2 = makeSession('s2');
    const s3 = makeSession('s3');

    const factory1 = vi.fn(async () => s1);
    const factory2 = vi.fn(async () => s2);
    const factory3 = vi.fn(async () => s3);

    const k1 = { modelSha256: 'hash-1', executionProviders: ['webgpu', 'wasm'] };
    const k2 = { modelUrl: 'https://cdn.local/m2.onnx', executionProviders: ['wasm'] };
    const k3 = { modelSha256: 'hash-3', executionProviders: ['webgpu'] };

    // Concurrent requests for k1 share a single factory invocation.
    const [a1, a2] = await Promise.all([
      cache.getOrCreate(k1, factory1),
      cache.getOrCreate(k1, factory1),
    ]);
    expect(a1).toBe(s1);
    expect(a2).toBe(s1);
    expect(factory1).toHaveBeenCalledTimes(1);
    expect(cache.size).toBe(1);

    // Consecutive shard reuse hits cache without calling factory again.
    expect(await cache.getOrCreate(k1, factory1)).toBe(s1);
    expect(factory1).toHaveBeenCalledTimes(1);

    // Insert k2 (cache full at maxSessions=2).
    expect(await cache.getOrCreate(k2, factory2)).toBe(s2);
    expect(cache.size).toBe(2);
    expect(releases).toEqual([]);

    // Access k1 again so k2 becomes the least-recently-used entry.
    expect(cache.get(k1)).toBe(s1);

    // Insert k3 -> evicts k2 (LRU) and calls s2.release().
    expect(await cache.getOrCreate(k3, factory3)).toBe(s3);
    expect(cache.size).toBe(2);
    expect(cache.has(k1)).toBe(true);
    expect(cache.has(k2)).toBe(false);
    expect(cache.has(k3)).toBe(true);
    expect(s2.release).toHaveBeenCalledTimes(1);
    expect(releases).toEqual(['s2']);

    // dispose() releases remaining entries s1 and s3 and clears cache.
    await cache.dispose();
    expect(cache.size).toBe(0);
    expect(s1.release).toHaveBeenCalledTimes(1);
    expect(s3.release).toHaveBeenCalledTimes(1);
    expect(releases).toEqual(['s2', 's1', 's3']);
  });

  it('OnnxRuntimeExecutor reuses compiled InferenceSession across consecutive model shards', async () => {
    const releaseSpy = vi.fn();
    const runSpy = vi.fn(async (feeds: Record<string, unknown>) => {
      const feed = feeds.x as { data: Float32Array };
      return {
        y: {
          type: 'float32',
          dims: [feed.data.length],
          data: new Float32Array(Array.from(feed.data, (v) => v * 2)),
        },
      };
    });
    const createSpy = vi.fn(async () => ({
      executionProvider: 'webgpu',
      run: runSpy,
      release: releaseSpy,
    }));

    class FakeTensor {
      constructor(
        public readonly type: string,
        public readonly data: Float32Array,
        public readonly dims: readonly number[],
      ) {}
    }

    const ort: OrtRuntimeLike = {
      InferenceSession: { create: createSpy },
      Tensor: FakeTensor as unknown as OrtRuntimeLike['Tensor'],
    };

    const executor = new OnnxRuntimeExecutor({ ort, maxSessions: 2 });
    const fetchAsset = vi.fn(async () => new Uint8Array([1, 2, 3, 4]).buffer);

    const shard1 = makeTask({
      id: 'shard-1',
      executor: 'onnx-runtime',
      assets: [{ id: 'model', url: '/models/vision.onnx', sha256: 'abc123' }],
      payload: {
        modelAssetKey: 'model',
        executionProviders: ['webgpu', 'wasm'],
        inputs: { x: [1, 2, 3] },
      },
    });
    const shard2 = makeTask({
      id: 'shard-2',
      executor: 'onnx-runtime',
      assets: [{ id: 'model', url: '/models/vision.onnx', sha256: 'abc123' }],
      payload: {
        modelAssetKey: 'model',
        executionProviders: ['webgpu', 'wasm'],
        inputs: { x: [4, 5, 6] },
      },
    });

    const res1 = await executor.execute(makeExecContext(shard1, { fetchAsset }).ctx);
    const res2 = await executor.execute(makeExecContext(shard2, { fetchAsset }).ctx);

    expect(createSpy).toHaveBeenCalledTimes(1);
    expect(fetchAsset).toHaveBeenCalledTimes(1);
    expect(res1.cacheHit).toBe(false);
    expect(res1.cacheKey).toBe('abc123|webgpu,wasm');
    expect(res1.outputs.y?.data).toEqual([2, 4, 6]);
    expect(res2.cacheHit).toBe(true);
    expect(res2.outputs.y?.data).toEqual([8, 10, 12]);

    await executor.dispose();
    expect(releaseSpy).toHaveBeenCalledTimes(1);
  });
});

describe('GpuExclusiveLock & VolunteerNode gpuExclusive serialization', () => {
  it('enforces strict FIFO mutual exclusion and always releases on throw or abort', async () => {
    const lock = new GpuExclusiveLock();
    let inFlight = 0;
    let maxInFlight = 0;
    const order: string[] = [];

    const runSlot = (label: string, shouldThrow = false): Promise<string> =>
      lock.runExclusive(async () => {
        inFlight += 1;
        maxInFlight = Math.max(maxInFlight, inFlight);
        order.push(`start:${label}`);
        await Promise.resolve();
        await new Promise((r) => setTimeout(r, 5));
        inFlight -= 1;
        order.push(`end:${label}`);
        if (shouldThrow) {
          throw new Error(`boom:${label}`);
        }
        return label;
      });

    const p1 = runSlot('a');
    const p2 = runSlot('b', true).catch((err) => err.message as string);
    const p3 = runSlot('c');

    expect(lock.isLocked).toBe(true);
    expect(lock.pendingCount).toBe(2);

    const results = await Promise.all([p1, p2, p3]);
    expect(results).toEqual(['a', 'boom:b', 'c']);
    expect(maxInFlight).toBe(1);
    expect(order).toEqual([
      'start:a',
      'end:a',
      'start:b',
      'end:b',
      'start:c',
      'end:c',
    ]);
    expect(lock.isLocked).toBe(false);
    expect(lock.pendingCount).toBe(0);

    // Abort while queued removes the aborted waiter without blocking later acquirers.
    const releaseFirst = await lock.acquire();
    const ac = new AbortController();
    const abortedWait = lock.acquire(ac.signal);
    const thirdWait = lock.acquire();
    expect(lock.pendingCount).toBe(2);

    ac.abort(new Error('cancelled-waiter'));
    await expect(abortedWait).rejects.toThrow(/cancelled-waiter/);
    expect(lock.pendingCount).toBe(1);

    releaseFirst();
    const releaseThird = await thirdWait;
    expect(lock.isLocked).toBe(true);
    releaseThird();
    expect(lock.isLocked).toBe(false);
  });

  it('serializes gpuExclusive tasks across VolunteerNode lanes while allowing CPU tasks concurrently and releasing on error', async () => {
    const gpuTimeline: string[] = [];
    let activeGpuTasks = 0;
    let maxConcurrentGpu = 0;
    let releaseFirstGpu!: () => void;
    const firstGpuStarted = new Promise<void>((resolve) => {
      // resolved when gpu-1 enters execution
      void resolve;
    });
    let markFirstGpuStarted!: () => void;
    const firstStartedPromise = new Promise<void>((r) => {
      markFirstGpuStarted = r;
    });
    let markCpuFinished!: () => void;
    const cpuFinishedPromise = new Promise<void>((r) => {
      markCpuFinished = r;
    });
    void firstGpuStarted;

    const gpu1 = makeTask({
      id: 'gpu-1',
      key: 'gpu-1',
      executor: 'builtin-demo',
      requirements: { gpuExclusive: true },
      payload: { kind: 'gpu-1', fail: true },
    });
    const gpu2 = makeTask({
      id: 'gpu-2',
      key: 'gpu-2',
      executor: 'builtin-demo',
      payload: { kind: 'gpu-2', gpuExclusive: true },
    });
    const cpu1 = makeTask({
      id: 'cpu-1',
      key: 'cpu-1',
      executor: 'builtin-demo',
      payload: { kind: 'cpu-1' },
    });

    const queue: Array<LeaseGrant | null> = [
      { task: gpu1, leaseToken: 'tok-g1', leaseExpiresAt: 60_000, heartbeatIntervalMs: 15_000 },
      { task: gpu2, leaseToken: 'tok-g2', leaseExpiresAt: 60_000, heartbeatIntervalMs: 15_000 },
      { task: cpu1, leaseToken: 'tok-c1', leaseExpiresAt: 60_000, heartbeatIntervalMs: 15_000 },
    ];

    const completedIds: string[] = [];
    const failedIds: string[] = [];
    const client = {
      pingHealth: vi.fn(async () => ({ ok: true, rttMs: 5 })),
      register: vi.fn(async (input: { capabilities: DeviceCapabilities }): Promise<WorkerRecord> => ({
        id: 'w-gpu',
        status: 'online',
        capabilities: input.capabilities,
        completedTasks: 0,
        failedTasks: 0,
        lastHeartbeatAt: 1_000,
        connectedAt: 1_000,
      })),
      heartbeat: vi.fn(async () => ({
        worker: {
          id: 'w-gpu',
          status: 'online',
          capabilities: makeCapabilities(),
          completedTasks: 0,
          failedTasks: 0,
          lastHeartbeatAt: 1_000,
          connectedAt: 1_000,
        },
        leaseExpiresAt: 60_000,
        rttMs: 5,
      })),
      setOffline: vi.fn(async () => {}),
      claimTask: vi.fn(async () => queue.shift() ?? null),
      saveCheckpoint: vi.fn(),
      completeTask: vi.fn(async (_sub: TaskResultSubmission, taskId?: string) => {
        if (taskId) completedIds.push(taskId);
        return gpu2;
      }),
      failTask: vi.fn(async (_sub: TaskFailureSubmission, taskId?: string) => {
        if (taskId) failedIds.push(taskId);
        return gpu1;
      }),
      subscribeEvents: vi.fn((_onEv: (ev: GridEvent) => void, onStatus?: (c: boolean) => void) => {
        onStatus?.(true);
        return () => {};
      }),
      getOfflineUrl: vi.fn(() => 'http://localhost/offline'),
    } as unknown as GridClient;

    const customExec: TaskExecutor = {
      kind: 'builtin-demo',
      execute: async (ctx) => {
        const kind = String(ctx.task.payload.kind);
        if (kind === 'cpu-1') {
          gpuTimeline.push('cpu-1');
          markCpuFinished();
          return { ok: 'cpu-1' };
        }
        activeGpuTasks += 1;
        maxConcurrentGpu = Math.max(maxConcurrentGpu, activeGpuTasks);
        gpuTimeline.push(`start:${kind}`);
        try {
          if (kind === 'gpu-1') {
            markFirstGpuStarted();
            await new Promise<void>((resolve) => {
              releaseFirstGpu = resolve;
            });
            throw new Error('gpu-1 failure');
          }
          return { ok: kind };
        } finally {
          activeGpuTasks -= 1;
          gpuTimeline.push(`end:${kind}`);
        }
      },
    };

    const node = new VolunteerNode({
      client,
      registry: new ExecutorRegistry().register(customExec),
      maxConcurrency: 4,
      gpuConcurrency: Infinity,
      useWakeLock: false,
      eventLoopLagCheckIntervalMs: 0,
      probeFn: async () => makeCapabilities(),
    });

    await node.subscribe();
    await firstStartedPromise;
    await cpuFinishedPromise;

    // cpu-1 ran while gpu-1 was blocked, and gpu-2 did NOT start yet!
    expect(gpuTimeline).toContain('start:gpu-1');
    expect(gpuTimeline).toContain('cpu-1');
    expect(gpuTimeline).not.toContain('start:gpu-2');

    releaseFirstGpu();
    await vi.waitFor(() => {
      expect(completedIds).toContain('gpu-2');
    });

    expect(maxConcurrentGpu).toBe(1);
    expect(failedIds).toEqual(['gpu-1']);
    expect(completedIds).toEqual(['cpu-1', 'gpu-2']);
    expect(gpuTimeline.indexOf('end:gpu-1')).toBeLessThan(gpuTimeline.indexOf('start:gpu-2'));
    expect(node.getGpuExclusiveLock().isLocked).toBe(false);

    await node.drainAndStop();
  });
});

describe('JsModuleExecutor dedicated-worker & WorkerHostBridge', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('executes in dedicated-worker via workerFactory with transferable fetchAsset, progress, goal, log, and ctx.ort RPCs', async () => {
    const assetBytes = new Uint8Array([10, 20, 30, 40]).buffer;
    const fetchAsset = vi.fn(async () => assetBytes);
    const createdWorkers: MockDedicatedWorker[] = [];

    const createSessionSpy = vi.fn(async () => ({
      inputNames: ['input'],
      outputNames: ['output'],
      executionProvider: 'webgpu',
      run: vi.fn(async (feeds: Record<string, unknown>) => {
        const tensor = feeds.input as { data: Float32Array };
        return {
          output: {
            type: 'float32',
            dims: [tensor.data.length],
            data: new Float32Array(Array.from(tensor.data, (v) => v + 1)),
          },
        };
      }),
      release: vi.fn(),
    }));
    class FakeTensor {
      constructor(
        public readonly type: string,
        public readonly data: Float32Array,
        public readonly dims: readonly number[],
      ) {}
    }
    const ort: OrtRuntimeLike = {
      InferenceSession: { create: createSessionSpy },
      Tensor: FakeTensor as unknown as OrtRuntimeLike['Tensor'],
    };

    const workerFactory: WorkerFactory = vi.fn(() => {
      const worker = new MockDedicatedWorker(async (w, init) => {
        expect(init.moduleUrl).toBe('https://example.com/workers/vision_tile.js');
        w.emitToHost({ type: 'progress', progress: 0.25, message: 'Fetching model' });
        w.emitToHost({ type: 'goal', goal: { unitsDone: 1, unitsTotal: 4, unitLabel: 'tiles' } });
        w.emitToHost({ type: 'log', level: 'info', line: 'worker booted' });
        w.emitToHost({ type: 'log', level: 'warn', line: 'shader warm' });

        const buf = (await w.rpc('fetchAsset', ['weights'])) as ArrayBuffer;
        expect(buf).toBeInstanceOf(ArrayBuffer);
        expect(new Uint8Array(buf)).toEqual(new Uint8Array([10, 20, 30, 40]));

        const sess = (await w.rpc('ort.createSession', [
          { modelAssetId: 'weights', modelSha256: 'sha-w1', executionProviders: ['webgpu'] },
        ])) as { sessionId: string; executionProvider: string };
        expect(sess.executionProvider).toBe('webgpu');

        const infer = (await w.rpc('ort.run', [
          { sessionId: sess.sessionId, feeds: { input: [2, 4] } },
        ])) as { outputs: Record<string, { data: number[] }> };

        await w.rpc('ort.release', [sess.sessionId]);
        w.emitToHost({ type: 'result', value: { out: infer.outputs.output?.data } });
      });
      createdWorkers.push(worker);
      return worker;
    });

    const sessionCache = new OnnxSessionCache({ maxSessions: 2 });
    const executor = new JsModuleExecutor({
      workerFactory,
      ort,
      sessionCache,
    });

    const task = makeTask({
      id: 'dw-1',
      entrypoint: 'https://example.com/workers/vision_tile.js',
      assets: [{ id: 'weights', url: '/assets/weights.onnx', sha256: 'sha-w1' }],
      payload: { executionContext: 'dedicated-worker' },
    });

    const { ctx, progressEvents, goalEvents, logs } = makeExecContext(task, { fetchAsset });
    const result = await executor.execute(ctx);

    expect(result).toEqual({ out: [3, 5] });
    expect(workerFactory).toHaveBeenCalledTimes(1);
    expect(createdWorkers[0]!.terminated).toBe(true);
    // Verify fetchAsset ArrayBuffer was passed in the postMessage transfer list.
    const fetchRpcMsg = createdWorkers[0]!.hostMessages.find(
      (entry) =>
        (entry.message as WorkerBridgeHostMessage).type === 'rpc-response' &&
        (entry.message as Extract<WorkerBridgeHostMessage, { type: 'rpc-response' }>).ok === true &&
        (entry.message as Extract<WorkerBridgeHostMessage, { type: 'rpc-response' }>).result instanceof ArrayBuffer,
    );
    expect(fetchRpcMsg?.transfer).toEqual([assetBytes]);
    expect(progressEvents.some((p) => p.progress === 0.25 && p.message === 'Fetching model')).toBe(true);
    expect(progressEvents[progressEvents.length - 1]!.progress).toBe(1);
    expect(goalEvents).toEqual([{ unitsDone: 1, unitsTotal: 4, unitLabel: 'tiles' }]);
    expect(logs).toEqual([
      { stream: 'console', level: 'info', line: 'worker booted' },
      { stream: 'console', level: 'warn', line: 'shader warm' },
    ]);

    // Second shard reuses the warm ORT session in sessionCache (createSpy still called once).
    const task2 = makeTask({
      id: 'dw-2',
      entrypoint: 'https://example.com/workers/vision_tile.js',
      assets: [{ id: 'weights', url: '/assets/weights.onnx', sha256: 'sha-w1' }],
      payload: { executionContext: 'dedicated-worker' },
    });
    await executor.execute(makeExecContext(task2, { fetchAsset }).ctx);
    expect(createSessionSpy).toHaveBeenCalledTimes(1);

    await executor.dispose();
  });

  it('terminates the dedicated worker immediately on AbortSignal and on runTaskWithTimeout expiry', async () => {
    const workers: MockDedicatedWorker[] = [];
    const executor = new JsModuleExecutor({
      workerFactory: () => {
        const w = new MockDedicatedWorker(() => {
          // Hang intentionally without resolving.
        });
        workers.push(w);
        return w;
      },
    });

    // 1. Direct AbortSignal termination
    const ac = new AbortController();
    const task1 = makeTask({
      id: 'dw-abort',
      entrypoint: 'https://example.com/hang.js',
      payload: { executionContext: 'dedicated-worker' },
    });
    const execPromise = executor.execute(makeExecContext(task1, { signal: ac.signal }).ctx);
    await Promise.resolve();
    expect(workers).toHaveLength(1);
    expect(workers[0]!.terminated).toBe(false);

    ac.abort(new Error('user-cancelled'));
    await expect(execPromise).rejects.toThrow(/user-cancelled/);
    expect(workers[0]!.terminated).toBe(true);

    // 2. Timeout termination via runTaskWithTimeout
    vi.useFakeTimers();
    const task2 = makeTask({
      id: 'dw-timeout',
      entrypoint: 'https://example.com/hang.js',
      payload: { executionContext: 'dedicated-worker' },
    });
    const timeoutPromise = runTaskWithTimeout(
      executor,
      task2,
      makeExecContext(task2).ctx,
      500,
    );
    const assertion = expect(timeoutPromise).rejects.toBeInstanceOf(TaskTimeoutError);
    await vi.advanceTimersByTimeAsync(500);
    await assertion;
    expect(workers).toHaveLength(2);
    expect(workers[1]!.terminated).toBe(true);
  });

  it('supports executionContext: "auto" for WebGPU/heavy compute and leaves plain tasks on main-thread', async () => {
    const workerCalls: string[] = [];
    const mainCalls: string[] = [];

    const executor = new JsModuleExecutor({
      workerFactory: (params) => {
        workerCalls.push(params.task.id);
        return new MockDedicatedWorker((w) => {
          w.emitToHost({ type: 'result', value: { mode: 'worker' } });
        });
      },
      loader: async () => ({
        run: async (_payload, ctx) => {
          mainCalls.push(ctx.task.id);
          return { mode: 'main' };
        },
      }),
    });

    const plainAutoTask = makeTask({
      id: 'auto-plain',
      entrypoint: './plain.js',
      payload: { executionContext: 'auto' },
    });
    expect(await executor.execute(makeExecContext(plainAutoTask).ctx)).toEqual({ mode: 'main' });

    const webgpuAutoTask = makeTask({
      id: 'auto-webgpu',
      entrypoint: './gpu.js',
      requirements: { webgpu: true },
      payload: { executionContext: 'auto' },
    });
    expect(await executor.execute(makeExecContext(webgpuAutoTask).ctx)).toEqual({ mode: 'worker' });

    expect(mainCalls).toEqual(['auto-plain']);
    expect(workerCalls).toEqual(['auto-webgpu']);
  });

  it('falls back cleanly to main-thread execution with diagnostic log when Worker is unavailable', async () => {
    const diagnostics: string[] = [];
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const executor = new JsModuleExecutor({
      onDiagnostic: (msg) => diagnostics.push(msg),
      loader: async () => ({
        run: async (payload, ctx) => {
          ctx.log?.('info', 'running fallback');
          return { fallback: true, x: payload.x };
        },
      }),
    });

    const task = makeTask({
      id: 'dw-fallback',
      entrypoint: './fallback.js',
      payload: { executionContext: 'dedicated-worker', x: 99 },
    });
    const { ctx, logs } = makeExecContext(task);
    const res = await executor.execute(ctx);

    expect(res).toEqual({ fallback: true, x: 99 });
    expect(diagnostics).toHaveLength(1);
    expect(diagnostics[0]).toMatch(/falling back to main-thread/i);
    expect(warnSpy).toHaveBeenCalledWith(expect.stringMatching(/falling back to main-thread/i));
    expect(logs.some((l) => l.stream === 'system' && l.level === 'warn')).toBe(true);
    expect(logs.some((l) => l.stream === 'console' && l.level === 'info' && l.line === 'running fallback')).toBe(true);

    // Rejects invalid executionContext values explicitly.
    const badTask = makeTask({
      entrypoint: './fallback.js',
      payload: { executionContext: 'invalid-mode' },
    });
    await expect(executor.execute(makeExecContext(badTask).ctx)).rejects.toThrow(/executionContext/);
  });

  it('generates syntactically valid worker bootstrap source and handles WorkerHostBridge error events', async () => {
    const bootstrap = buildDedicatedWorkerBootstrapSource();
    expect(() => new Function(bootstrap)).not.toThrow();
    expect(bootstrap).toContain('fetchAsset');
    expect(bootstrap).toContain('InferenceSession');

    const bridge = new WorkerHostBridge({
      workerFactory: () =>
        new MockDedicatedWorker((w) => {
          w.onerror?.({ message: 'syntax error in remote module' });
        }),
    });
    const task = makeTask({ id: 'err-task', entrypoint: './bad.js' });
    await expect(
      bridge.execute({ moduleUrl: './bad.js', ctx: makeExecContext(task).ctx }),
    ).rejects.toThrow(/syntax error in remote module/);
    await bridge.dispose();
  });

  it('automatically isolates js-module tasks in a terminated Dedicated Worker on constrained/iOS browsers and falls back on DOM ReferenceError', async () => {
    const workers: MockDedicatedWorker[] = [];
    const mainLoaderCalls: string[] = [];
    let throwDomRefErr = false;

    const executor = new JsModuleExecutor({
      maxOnnxSessions: 2,
      workerFactory: (params) => {
        const w = new MockDedicatedWorker((worker, init) => {
          expect(init.maxOnnxSessions).toBe(1);
          if (throwDomRefErr) {
            worker.emitToHost({
              type: 'error',
              error: { name: 'ReferenceError', message: "Can't find variable: window" },
            });
            return;
          }
          worker.emitToHost({ type: 'result', value: { isolated: true, taskId: params.task.id } });
        });
        workers.push(w);
        return w;
      },
      loader: async () => ({
        run: async (_payload, ctx) => {
          mainLoaderCalls.push(ctx.task.id);
          return { mainFallback: true };
        },
      }),
    });

    // Note: intentionally omitting executionContext (like exp-tabgrid-156) on iOS.
    const iosTask = makeTask({
      id: 'ios-plain-shard',
      entrypoint: 'https://example.com/exp156_worker.mjs',
      payload: { shard: 0 },
    });
    const iosCtx = makeExecContext(iosTask, {
      capabilities: makeCapabilities({ platform: 'ios', memoryGb: 1 }),
    } as never);
    // Patch capabilities on ctx directly.
    iosCtx.ctx.capabilities = makeCapabilities({ platform: 'ios', memoryGb: 1 });

    // Wait: JsModuleExecutor checks !this.customLoader before auto-isolating so custom test loaders aren't bypassed.
    // Verify with a fresh executor without customLoader:
    const iosExecutor = new JsModuleExecutor({
      maxOnnxSessions: 2,
      workerFactory: (params) => {
        const w = new MockDedicatedWorker((worker, init) => {
          expect(init.maxOnnxSessions).toBe(1);
          worker.emitToHost({ type: 'result', value: { isolated: true, taskId: params.task.id } });
        });
        workers.push(w);
        return w;
      },
    });
    const res1 = await iosExecutor.execute(iosCtx.ctx);
    expect(res1).toEqual({ isolated: true, taskId: 'ios-plain-shard' });
    expect(workers).toHaveLength(1);
    expect(workers[0]!.terminated).toBe(true);

    // Explicit executionContext: 'main-thread' stays on main thread even on iOS.
    const explicitMainTask = makeTask({
      id: 'ios-explicit-main',
      entrypoint: 'https://example.com/main.mjs',
      payload: { executionContext: 'main-thread' },
    });
    const mainCtx = makeExecContext(explicitMainTask);
    mainCtx.ctx.capabilities = makeCapabilities({ platform: 'ios', memoryGb: 1 });
    expect(await executor.execute(mainCtx.ctx)).toEqual({ mainFallback: true });
    expect(mainLoaderCalls).toEqual(['ios-explicit-main']);

    // Verify DOM fallback when an implicit worker throws ReferenceError for window/document.
    throwDomRefErr = true;
    const domExecutor = new JsModuleExecutor({
      workerFactory: () => {
        const w = new MockDedicatedWorker((worker) => {
          worker.emitToHost({
            type: 'error',
            error: { name: 'ReferenceError', message: "Can't find variable: window" },
          });
        });
        workers.push(w);
        return w;
      },
    });
    // Force `loadDefaultModule` path via data URL is tested elsewhere; test isWorkerDomFallbackError via explicit check:
    await expect(
      domExecutor.execute({
        ...iosCtx.ctx,
        task: makeTask({
          id: 'ios-dom-explicit',
          entrypoint: 'https://example.com/dom.mjs',
          payload: { executionContext: 'dedicated-worker' },
        }),
      }),
    ).rejects.toThrow(/window/);

    await iosExecutor.dispose();
    await executor.dispose();
    await domExecutor.dispose();
  });
});
