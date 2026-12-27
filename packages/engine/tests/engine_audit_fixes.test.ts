import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  AssetRef,
  DeviceCapabilities,
  GridEvent,
  LeaseGrant,
  TaskFailureSubmission,
  TaskRecord,
  TaskResultSubmission,
  WorkerRecord,
} from '@tabgrid/protocol';
import {
  ExecutorRegistry,
  GridClient,
  IosMemoryBudgetError,
  JsModuleExecutor,
  OnnxRuntimeExecutor,
  OnnxSessionCache,
  OpfsAssetCache,
  VolunteerNode,
  WebGpuComputeExecutor,
  WorkerHostBridge,
  buildOnnxSessionCacheKey,
  buildOrtFeeds,
  classifyWebGpuFailure,
  getCachedBrowserBattery,
  resetBrowserBatteryCache,
  sampleBrowserBattery,
  type DedicatedWorkerLike,
  type ExecutorContext,
  type GpuAdapterLike,
  type GpuDeviceLike,
  type GpuLike,
  type OrtInferenceSessionLike,
  type OrtRuntimeLike,
  type TaskExecutor,
  type WorkerBridgeHostMessage,
  type WorkerBridgeWorkerMessage,
  type WorkerErrorEventLike,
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
): ExecutorContext {
  return {
    task,
    capabilities: makeCapabilities(),
    fetchAsset: async () => new ArrayBuffer(0),
    reportProgress: () => {},
    signal: new AbortController().signal,
    ...overrides,
  };
}

function makeLease(task: TaskRecord, leaseToken = `tok-${task.id}`): LeaseGrant {
  return {
    task,
    leaseToken,
    leaseExpiresAt: Date.now() + 60_000,
    heartbeatIntervalMs: 15_000,
  };
}

function makeMockClient(claimQueue: Array<LeaseGrant | null> = []) {
  const listeners = new Set<(ev: GridEvent) => void>();
  const completeTask = vi.fn(
    async (_sub: TaskResultSubmission, taskId?: string) =>
      makeTask({ id: taskId ?? 'done' }),
  );
  const failTask = vi.fn(
    async (_sub: TaskFailureSubmission, taskId?: string) =>
      makeTask({ id: taskId ?? 'fail' }),
  );
  const heartbeat = vi.fn(async () => ({
    worker: {
      id: 'w-1',
      status: 'online' as const,
      capabilities: makeCapabilities(),
      completedTasks: 0,
      failedTasks: 0,
      lastHeartbeatAt: Date.now(),
      connectedAt: Date.now(),
    },
    leaseExpiresAt: Date.now() + 60_000,
    rttMs: 5,
  }));
  const releaseLeaseTracking = vi.fn();

  const claimTask = vi.fn(async () => (claimQueue.length > 0 ? claimQueue.shift()! : null));

  const client = {
    pingHealth: vi.fn(async () => ({ ok: true, rttMs: 5 })),
    register: vi.fn(async (input: { capabilities: DeviceCapabilities }): Promise<WorkerRecord> => ({
      id: 'w-1',
      status: 'online',
      capabilities: input.capabilities,
      completedTasks: 0,
      failedTasks: 0,
      lastHeartbeatAt: Date.now(),
      connectedAt: Date.now(),
    })),
    heartbeat,
    setOffline: vi.fn(async () => {}),
    claimTask,
    saveCheckpoint: vi.fn(),
    completeTask,
    failTask,
    releaseLeaseTracking,
    subscribeEvents: vi.fn((onEv: (ev: GridEvent) => void, onStatus?: (c: boolean) => void) => {
      listeners.add(onEv);
      onStatus?.(true);
      return () => {
        listeners.delete(onEv);
      };
    }),
    getOfflineUrl: vi.fn(() => 'http://localhost/offline'),
  } as unknown as GridClient;

  return {
    client,
    claimTask,
    completeTask,
    failTask,
    heartbeat,
    releaseLeaseTracking,
    emitEvent(ev: GridEvent) {
      for (const fn of listeners) {
        fn(ev);
      }
    },
  };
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

  constructor(
    private readonly onInit: (
      worker: MockDedicatedWorker,
      msg: Extract<WorkerBridgeHostMessage, { type: 'init' }>,
    ) => void,
  ) {}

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
      if (!pending) return;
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
    for (const [, p] of this.pendingRpc) {
      p.reject(new Error('Worker terminated'));
    }
    this.pendingRpc.clear();
  }

  emitToHost(msg: WorkerBridgeWorkerMessage): void {
    if (!this.terminated) {
      this.onmessage?.({ data: msg });
    }
  }

  rpc(
    method: Extract<WorkerBridgeWorkerMessage, { type: 'rpc-request' }>['method'],
    args: unknown[],
  ): Promise<unknown> {
    const id = `rpc-${++this.rpcSeq}`;
    return new Promise((resolve, reject) => {
      this.pendingRpc.set(id, { resolve, reject });
      this.emitToHost({ type: 'rpc-request', id, method, args });
    });
  }
}

async function flushMicrotasks(rounds = 15): Promise<void> {
  for (let i = 0; i < rounds; i += 1) {
    await Promise.resolve();
  }
}

describe('Engine Audit Fixes (P1 #1-#6 and P2 #1-#7)', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    resetBrowserBatteryCache();
  });

  it('P1 #1: validates and resolves options.ortUrl and payload.ortUrl before sending Dedicated Worker init', async () => {
    const workerFactory = vi.fn((_params) => {
      return new MockDedicatedWorker((w, init) => {
        w.emitToHost({ type: 'result', value: { ortUrl: init.ortUrl } });
      });
    });

    const restrictedExec = new JsModuleExecutor({
      baseUrl: 'https://app.example.com/root/',
      sameOriginOnly: true,
      workerFactory,
    });

    // Rejects cross-origin payload.ortUrl
    await expect(
      restrictedExec.execute(
        makeExecContext(
          makeTask({
            entrypoint: '/tasks/worker.js',
            payload: {
              executionContext: 'dedicated-worker',
              ortUrl: 'https://evil.example.com/ort.mjs',
            },
          }),
        ),
      ),
    ).rejects.toThrow(/sameOriginOnly/);
    expect(workerFactory).not.toHaveBeenCalled();

    // Rejects dangerous schemes and traversal in payload.ortUrl
    for (const badOrtUrl of [
      'javascript:alert(1)',
      'file:///etc/passwd',
      '//evil.example.com/ort.mjs',
      '../secret/ort.mjs',
      'data:text/javascript,export default {}',
      '',
      123,
    ]) {
      await expect(
        restrictedExec.execute(
          makeExecContext(
            makeTask({
              entrypoint: '/tasks/worker.js',
              payload: {
                executionContext: 'dedicated-worker',
                ortUrl: badOrtUrl,
              },
            }),
          ),
        ),
      ).rejects.toThrow();
    }
    expect(workerFactory).not.toHaveBeenCalled();

    // Rejects invalid options.ortUrl on WorkerHostBridge directly
    const badBridge = new WorkerHostBridge({
      baseUrl: 'https://app.example.com',
      allowedOrigins: ['https://cdn.example.com'],
      ortUrl: 'https://untrusted.example.com/ort.mjs',
      workerFactory,
    });
    await expect(
      badBridge.execute({
        moduleUrl: 'https://cdn.example.com/mod.js',
        ctx: makeExecContext(makeTask()),
      }),
    ).rejects.toThrow(/not in allowed origins/);
    expect(workerFactory).not.toHaveBeenCalled();

    // Resolves valid relative payload.ortUrl against baseUrl and passes resolved URL in init
    const res = await restrictedExec.execute(
      makeExecContext(
        makeTask({
          entrypoint: '/tasks/worker.js',
          payload: {
            executionContext: 'dedicated-worker',
            ortUrl: './vendor/ort.min.mjs',
          },
        }),
      ),
    );
    expect(res).toEqual({ ortUrl: 'https://app.example.com/root/vendor/ort.min.mjs' });
    expect(workerFactory).toHaveBeenCalledTimes(1);

    // Permits data: JS URL only when allowDataUrls: true
    const dataExec = new JsModuleExecutor({
      allowDataUrls: true,
      workerFactory,
    });
    const dataRes = await dataExec.execute(
      makeExecContext(
        makeTask({
          entrypoint: 'https://app.example.com/mod.js',
          payload: {
            executionContext: 'dedicated-worker',
            ortUrl: 'data:text/javascript,export const x = 1;',
          },
        }),
      ),
    );
    expect(dataRes).toEqual({ ortUrl: 'data:text/javascript,export const x = 1;' });
  });

  it('P1 #2: resume() while lowBatteryPaused stays paused (clearing pausedIntent) and recovers on charger plug-in', async () => {
    let batteryReading = { batteryLevel: 0.1, batteryCharging: false };
    const t1 = makeTask({ id: 't-bat-resume', key: 'bat-resume', executor: 'builtin-demo' });
    const claimQueue: Array<LeaseGrant | null> = [makeLease(t1, 'tok-bat'), null];
    const mock = makeMockClient(claimQueue);

    const node = new VolunteerNode({
      client: mock.client,
      useWakeLock: false,
      eventLoopLagCheckIntervalMs: 0,
      pauseOnLowBatteryPct: 20,
      getBattery: async () => batteryReading,
      probeFn: async () => makeCapabilities({ platform: 'ios' }),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async (ctx) => ({ ok: ctx.task.id }),
      }),
    });

    await node.subscribe();
    expect(node.getState()).toBe('paused');
    expect(node.isLowBatteryPaused()).toBe(true);

    // Manual pause sets pausedIntent=true, then resume() while still low battery must clear
    // pausedIntent without wedging node in 'running'.
    node.pause();
    await node.resume();
    expect(node.getState()).toBe('paused');
    expect(node.isLowBatteryPaused()).toBe(true);
    expect(mock.claimTask).not.toHaveBeenCalled();

    // Plugging charger in clears lowBatteryPaused and resumes automatically (since pausedIntent was cleared).
    batteryReading = { batteryLevel: 0.15, batteryCharging: true };
    await (node as unknown as { sendHeartbeat: () => Promise<void> }).sendHeartbeat();
    await flushMicrotasks(25);

    expect(node.isLowBatteryPaused()).toBe(false);
    expect(node.getState()).toBe('running');
    expect(mock.completeTask).toHaveBeenCalledTimes(1);

    // Also verify handleBatterySample() recovery calls schedulePump(0) if lowBatteryPaused clears while state === 'running'.
    const t2 = makeTask({ id: 't-bat-running', key: 'bat-running', executor: 'builtin-demo' });
    claimQueue.push(makeLease(t2, 'tok-bat-2'), null);
    (node as unknown as { lowBatteryPaused: boolean }).lowBatteryPaused = true;
    (
      node as unknown as {
        handleBatterySample: (r: { batteryLevel: number; batteryCharging: boolean }) => void;
      }
    ).handleBatterySample({ batteryLevel: 0.9, batteryCharging: true });
    await flushMicrotasks(25);
    expect(node.isLowBatteryPaused()).toBe(false);
    expect(mock.completeTask).toHaveBeenCalledTimes(2);

    await node.stopNow();
  });

  it('P1 #3: handles TaskAbortedError inside executeLane catch block during disconnect grace without unhandled rejection', async () => {
    vi.useFakeTimers();
    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown) => {
      unhandled.push(reason);
    };
    process.on('unhandledRejection', onUnhandled);

    try {
      const cmdTask = makeTask({
        id: 'cmd-grace-fail',
        key: 'cmd-grace-fail',
        executor: 'command',
        payload: { cmd: 'echo' },
      });
      const mock = makeMockClient([makeLease(cmdTask, 'tok-cmd'), null]);
      mock.heartbeat.mockRejectedValue(new Error('network down'));

      let rejectCmd!: (err: Error) => void;
      const node = new VolunteerNode({
        client: mock.client,
        useWakeLock: false,
        eventLoopLagCheckIntervalMs: 0,
        busyHeartbeatMs: 50,
        maxMissedHeartbeats: 1,
        reconnectBaseMs: 60_000,
        commandReconnectGraceMs: 200,
        probeFn: async () => makeCapabilities(),
        registry: new ExecutorRegistry().register({
          kind: 'command',
          execute: () =>
            new Promise((_resolve, reject) => {
              rejectCmd = reject;
            }),
        }),
      });

      await node.subscribe();
      await flushMicrotasks();

      // Trigger heartbeat failure -> enters reconnecting while keeping command task alive in grace window.
      await vi.advanceTimersByTimeAsync(60);
      await flushMicrotasks();
      expect(node.getState()).toBe('reconnecting');

      // Command task fails while reconnecting -> enters catch block and awaits waitForReconnectIfReconnecting.
      rejectCmd(new Error('non-zero exit code'));
      await flushMicrotasks();

      // Grace window expires -> aborts lane -> catch block must catch TaskAbortedError cleanly.
      await vi.advanceTimersByTimeAsync(220);
      await flushMicrotasks(25);

      expect(unhandled).toEqual([]);
      expect(mock.failTask).not.toHaveBeenCalled();
      expect(mock.releaseLeaseTracking).toHaveBeenCalledWith('tok-cmd');

      await node.stopNow();
    } finally {
      process.off('unhandledRejection', onUnhandled);
    }
  });

  it('P1 #4: OnnxSessionCache defers evicted release until active leases finish, checks disposeGeneration after await, isolates caller aborts, and supports int64/uint64 + maxSessions=0', async () => {
    // 1. Active lease refcount defers release on LRU eviction until run() finishes.
    const cache = new OnnxSessionCache({ maxSessions: 1 });
    const released: string[] = [];
    const s1: OrtInferenceSessionLike = {
      executionProvider: 'webgpu',
      run: async () => ({ y: { type: 'float32', dims: [1], data: new Float32Array([1]) } }),
      release: async () => {
        released.push('s1');
      },
    };
    const s2: OrtInferenceSessionLike = {
      executionProvider: 'webgpu',
      run: async () => ({ y: { type: 'float32', dims: [1], data: new Float32Array([2]) } }),
      release: async () => {
        released.push('s2');
      },
    };

    const lease1 = await cache.acquire('k1', async () => s1);
    const lease2 = await cache.acquire('k2', async () => s2);
    // s1 was evicted when k2 entered, but lease1 is still active so s1 must NOT be released yet.
    expect(cache.has('k1')).toBe(false);
    expect(released).toEqual([]);

    await lease1.release();
    expect(released).toEqual(['s1']);
    await lease2.release();
    await cache.dispose();
    expect(released).toEqual(['s1', 's2']);

    // 2. dispose() while set() is awaiting eviction release must NOT insert newly created session.
    const raceCache = new OnnxSessionCache({ maxSessions: 1 });
    let resolveEvictRelease!: () => void;
    const oldSess: OrtInferenceSessionLike = {
      run: async () => ({}),
      release: () =>
        new Promise<void>((resolve) => {
          resolveEvictRelease = resolve;
        }),
    };
    const newSessRelease = vi.fn();
    const newSess: OrtInferenceSessionLike = {
      run: async () => ({}),
      release: newSessRelease,
    };
    await raceCache.set('old', oldSess);
    const setPromise = raceCache.set('new', newSess);
    await flushMicrotasks();
    const disposePromise = raceCache.dispose();
    resolveEvictRelease();
    await Promise.all([setPromise, disposePromise]);

    expect(raceCache.size).toBe(0);
    expect(raceCache.has('new')).toBe(false);
    expect(newSessRelease).toHaveBeenCalledTimes(1);

    // 3. Caller 1 aborting does NOT poison Caller 2 sharing the same inFlight cacheKey.
    const sharedCreateSpy = vi.fn(async () => ({
      executionProvider: 'wasm',
      run: async () => ({
        out: { type: 'float32', dims: [1], data: new Float32Array([42]) },
      }),
      release: vi.fn(),
    }));
    const executor = new OnnxRuntimeExecutor({
      ort: { InferenceSession: { create: sharedCreateSpy } },
      maxSessions: 2,
    });

    const ac1 = new AbortController();
    const ac2 = new AbortController();
    const task1 = makeTask({
      id: 'c1',
      executor: 'onnx-runtime',
      assets: [{ id: 'm', url: '/m.onnx', sha256: 'SHA256:AABB' }],
      payload: { modelAssetKey: 'm', inputs: { x: [1] } },
    });
    const task2 = makeTask({
      id: 'c2',
      executor: 'onnx-runtime',
      assets: [{ id: 'm', url: '/m.onnx', sha256: 'aabb' }],
      payload: { modelAssetKey: 'm', inputs: { x: [1] } },
    });

    let resolveFetch2!: (buf: ArrayBuffer) => void;
    const p1 = executor.execute(
      makeExecContext(task1, {
        signal: ac1.signal,
        fetchAsset: () =>
          new Promise<ArrayBuffer>((_resolve, reject) => {
            ac1.signal.addEventListener('abort', () => reject(new Error('caller1 aborted')), {
              once: true,
            });
          }),
      }),
    );
    const p2 = executor.execute(
      makeExecContext(task2, {
        signal: ac2.signal,
        fetchAsset: () =>
          new Promise<ArrayBuffer>((resolve) => {
            resolveFetch2 = resolve;
          }),
      }),
    );

    ac1.abort(new Error('caller1 aborted'));
    await expect(p1).rejects.toThrow(/caller1 aborted/);
    resolveFetch2(new Uint8Array([1, 2, 3]).buffer);
    const r2 = await p2;
    expect(r2.outputs.out?.data).toEqual([42]);
    expect(sharedCreateSpy).toHaveBeenCalledTimes(1);
    await executor.dispose();

    // 4. maxSessions <= 0 releases uncached session after run().
    const uncachedRelease = vi.fn();
    const uncachedExec = new OnnxRuntimeExecutor({
      maxSessions: 0,
      ort: {
        InferenceSession: {
          create: async () => ({
            executionProvider: 'wasm',
            run: async () => ({
              out: { type: 'float32', dims: [1], data: new Float32Array([7]) },
            }),
            release: uncachedRelease,
          }),
        },
      },
    });
    const res0 = await uncachedExec.execute(
      makeExecContext(
        makeTask({
          id: 'uncached',
          executor: 'onnx-runtime',
          assets: [{ id: 'm', url: '/m.onnx', sha256: 'ccdd' }],
          payload: { modelAssetKey: 'm', inputs: { x: [1] } },
        }),
        { fetchAsset: async () => new Uint8Array([1]).buffer },
      ),
    );
    expect(res0.cacheHit).toBe(false);
    expect(res0.outputs.out?.data).toEqual([7]);
    expect(uncachedRelease).toHaveBeenCalledTimes(1);

    // 5. sha256 normalization + int64/uint64 + unsupported dtype rejection.
    expect(
      buildOnnxSessionCacheKey({
        modelSha256: 'SHA256:DeAdBeEf ',
        executionProviders: [' webgpu ', ''],
      }),
    ).toBe('deadbeef|webgpu');

    const feeds = buildOrtFeeds(
      { InferenceSession: { create: async () => ({ run: async () => ({}) }) } },
      {
        ids: { type: 'int64', data: [1, -2, '3'], dims: [3] },
        uids: { type: 'uint64', data: [4, 5n], dims: [2] },
      },
    );
    expect((feeds.ids as { data: BigInt64Array }).data).toBeInstanceOf(BigInt64Array);
    expect((feeds.uids as { data: BigUint64Array }).data).toBeInstanceOf(BigUint64Array);
    expect(() =>
      buildOrtFeeds(
        { InferenceSession: { create: async () => ({ run: async () => ({}) }) } },
        { bad: { type: 'bfloat16', data: [1, 2], dims: [2] } },
      ),
    ).toThrow(/Unsupported onnx-runtime input tensor dtype "bfloat16"/);
  });

  it('P1 #5: OpfsAssetCache serializes readFromCache, deleteFromCache, and evictAll under withOpfsLock and guards stale reads', async () => {
    const store = new Map<string, Uint8Array>();
    let pauseReadArrayBuffer: (() => void) | null = null;
    let firstReadPaused = false;

    const mockDir = {
      kind: 'directory' as const,
      async getDirectoryHandle() {
        return mockDir;
      },
      async getFileHandle(name: string, opts?: { create?: boolean }) {
        if (!store.has(name) && !opts?.create) {
          throw new Error(`NotFoundError: ${name}`);
        }
        return {
          kind: 'file' as const,
          async getFile() {
            const bytes = store.get(name) ?? new Uint8Array(0);
            return {
              size: bytes.byteLength,
              lastModified: Date.now(),
              async arrayBuffer() {
                if (!firstReadPaused) {
                  firstReadPaused = true;
                  await new Promise<void>((resolve) => {
                    pauseReadArrayBuffer = resolve;
                  });
                }
                const current = store.get(name);
                if (!current) {
                  throw new Error('File removed');
                }
                return current.slice().buffer;
              },
            };
          },
          async createWritable() {
            const chunks: Uint8Array[] = [];
            return {
              async write(data: ArrayBuffer | Uint8Array) {
                chunks.push(data instanceof Uint8Array ? data.slice() : new Uint8Array(data));
              },
              async close() {
                const total = chunks.reduce((acc, c) => acc + c.byteLength, 0);
                const merged = new Uint8Array(total);
                let off = 0;
                for (const c of chunks) {
                  merged.set(c, off);
                  off += c.byteLength;
                }
                store.set(name, merged);
              },
              async abort() {},
            };
          },
        };
      },
      async removeEntry(name: string) {
        store.delete(name);
      },
      async *entries() {
        for (const [name] of store.entries()) {
          yield [name, await mockDir.getFileHandle(name)] as [string, never];
        }
      },
    };

    vi.stubGlobal('navigator', {
      storage: {
        getDirectory: async () => mockDir,
      },
    });

    const asset: AssetRef = { id: 'a1', url: 'https://cdn.example.com/a1.bin' };
    let fetchCount = 0;
    const cache = new OpfsAssetCache({
      fetchImpl: async () => {
        fetchCount += 1;
        return new Response(new Uint8Array([9, 8, 7, 6]), { status: 200 });
      },
    });

    // Populate OPFS first.
    await cache.getOrFetch(asset);
    expect(fetchCount).toBe(1);
    expect((await cache.getStats()).entries).toBe(1);

    // Start a read (which pauses inside arrayBuffer() under lock) and concurrently invoke evictAll().
    const readPromise = cache.getOrFetch(asset);
    await vi.waitFor(() => {
      expect(pauseReadArrayBuffer).not.toBeNull();
    });
    const evictPromise = cache.evictAll();
    pauseReadArrayBuffer!();

    await Promise.all([readPromise, evictPromise]);
    // Because evictAll serialized behind readFromCache under withOpfsLock,
    // readFromCache did not re-fetch and the evicted entry MUST NOT linger in OPFS stats.
    expect(fetchCount).toBe(1);
    const statsAfter = await cache.getStats();
    expect(statsAfter.entries).toBe(0);
    expect(statsAfter.totalBytes).toBe(0);
    expect(await cache.has('a1')).toBe(false);
  });

  it('P1 #6: OnnxRuntimeExecutor and WorkerHostBridge route modelUrl through ctx.fetchAsset and enforce iOS maxAssetBytes', async () => {
    const fetchAssetSpy = vi.fn(async (ref: AssetRef | string) => {
      expect(ref).toEqual({
        id: 'https://cdn.example.com/model.onnx',
        url: 'https://cdn.example.com/model.onnx',
        sha256: 'deadbeef',
      });
      return new Uint8Array([1, 2, 3]).buffer;
    });

    const ort: OrtRuntimeLike = {
      InferenceSession: {
        create: vi.fn(async () => ({
          executionProvider: 'wasm',
          run: async () => ({
            y: { type: 'float32', dims: [1], data: new Float32Array([9]) },
          }),
        })),
      },
    };

    const exec = new OnnxRuntimeExecutor({ ort });
    const res = await exec.execute(
      makeExecContext(
        makeTask({
          id: 'onnx-url',
          executor: 'onnx-runtime',
          payload: {
            modelUrl: 'https://cdn.example.com/model.onnx',
            modelSha256: 'deadbeef',
            inputs: { x: [1] },
          },
        }),
        { fetchAsset: fetchAssetSpy },
      ),
    );
    expect(fetchAssetSpy).toHaveBeenCalledTimes(1);
    expect(res.outputs.y?.data).toEqual([9]);

    // WorkerHostBridge ort.createSession also routes modelUrl through ctx.fetchAsset
    const bridgeFetchSpy = vi.fn(async (ref: AssetRef | string) => {
      expect(ref).toEqual({
        id: 'https://cdn.example.com/bridge-model.onnx',
        url: 'https://cdn.example.com/bridge-model.onnx',
      });
      return new Uint8Array([4, 5, 6]).buffer;
    });
    const bridge = new WorkerHostBridge({
      ort,
      workerFactory: () =>
        new MockDedicatedWorker(async (w) => {
          const sess = (await w.rpc('ort.createSession', [
            { modelUrl: 'https://cdn.example.com/bridge-model.onnx', executionProviders: [' wasm ', ''] },
          ])) as { sessionId: string; executionProvider: string };
          expect(sess.executionProvider).toBe('wasm');
          await w.rpc('ort.release', [sess.sessionId]);
          w.emitToHost({ type: 'result', value: 'ok' });
        }),
    });
    await expect(
      bridge.execute({
        moduleUrl: 'https://cdn.example.com/worker.js',
        ctx: makeExecContext(makeTask(), { fetchAsset: bridgeFetchSpy }),
      }),
    ).resolves.toBe('ok');
    expect(bridgeFetchSpy).toHaveBeenCalledTimes(1);

    // End-to-end VolunteerNode on iOS (32 MB cap) rejects 40 MB modelUrl via ctx.fetchAsset
    const hugeBytes = new Uint8Array(40 * 1024 * 1024);
    const iosCache = new OpfsAssetCache({
      fetchImpl: async () => new Response(hugeBytes, { status: 200 }),
    });
    const onnxTask = makeTask({
      id: 'ios-huge-onnx',
      key: 'ios-huge-onnx',
      executor: 'onnx-runtime',
      payload: {
        modelUrl: 'https://cdn.example.com/huge.onnx',
        inputs: { x: [1] },
      },
    });
    const mock = makeMockClient([makeLease(onnxTask, 'tok-ios'), null]);
    const iosNode = new VolunteerNode({
      client: mock.client,
      cache: iosCache,
      useWakeLock: false,
      eventLoopLagCheckIntervalMs: 0,
      probeFn: async () => makeCapabilities({ platform: 'ios' }),
      registry: new ExecutorRegistry().register(new OnnxRuntimeExecutor({ ort })),
    });
    await iosNode.subscribe();
    await vi.waitFor(() => {
      expect(mock.failTask).toHaveBeenCalledWith(
        expect.objectContaining({
          error: expect.stringContaining('IOS_MEMORY_BUDGET_EXCEEDED'),
          retryable: true,
        }),
        'ios-huge-onnx',
      );
    });
    await iosNode.stopNow();
  });

  it('P2 #3: classifyWebGpuFailure and WebGpuComputeExecutor guard cyclic err.cause and require GPU context for reason="unknown"', async () => {
    const cyclicErr: { message: string; cause?: unknown } = { message: 'ordinary error' };
    cyclicErr.cause = cyclicErr;
    expect(classifyWebGpuFailure(cyclicErr)).toBeNull();
    expect(classifyWebGpuFailure({ reason: 'unknown', message: 'HTTP 500' })).toBeNull();
    expect(classifyWebGpuFailure({ reason: 'unknown', message: 'WebGPU device lost' })).toBe(
      'device-lost',
    );

    const requestDeviceSpy = vi.fn(async (): Promise<GpuDeviceLike> => ({
      queue: {
        writeBuffer: () => {},
        submit: () => {
          throw Object.assign(new Error('HTTP 500'), { reason: 'unknown' });
        },
      },
      createShaderModule: () => ({}),
      createBuffer: () => ({ destroy: () => {} }),
      createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
      createBindGroup: () => ({}),
      createCommandEncoder: () => ({
        beginComputePass: () => ({
          setPipeline: () => {},
          setBindGroup: () => {},
          dispatchWorkgroups: () => {},
          end: () => {},
        }),
        copyBufferToBuffer: () => {},
        finish: () => ({}),
      }),
      destroy: () => {},
    }));
    const gpuExec = new WebGpuComputeExecutor({
      gpu: {
        requestAdapter: async (): Promise<GpuAdapterLike> => ({ requestDevice: requestDeviceSpy }),
      } as GpuLike,
    });
    await expect(
      gpuExec.execute(
        makeExecContext(
          makeTask({
            executor: 'webgpu-compute',
            payload: { wgsl: '@compute @workgroup_size(1) fn main() {}', input: [1] },
          }),
        ),
      ),
    ).rejects.toThrow(/HTTP 500/);
    expect(requestDeviceSpy).toHaveBeenCalledTimes(1);
  });

  it('P2 #5: resetBrowserBatteryCache invalidates in-flight navigator.getBattery() promises via epoch', async () => {
    let resolveBattery!: (mgr: { level: number; charging: boolean }) => void;
    vi.stubGlobal('navigator', {
      getBattery: () =>
        new Promise((resolve) => {
          resolveBattery = resolve;
        }),
    });
    const batPromise = sampleBrowserBattery();
    await Promise.resolve();
    resetBrowserBatteryCache();
    resolveBattery({ level: 0.25, charging: false });
    await expect(batPromise).resolves.toBeNull();
    expect(getCachedBrowserBattery()).toBeNull();
  });

  it('P2 #1 & P2 #6: aborting a queued gpuExclusive task is treated as abort and refreshCapabilities(true) serializes via gpuExclusiveLock', async () => {
    let releaseGpu1!: () => void;
    const gpu1 = makeTask({
      id: 'gpu-hold',
      key: 'gpu-hold',
      executor: 'webgpu-compute',
      requirements: { gpuExclusive: true },
    });
    const gpu2 = makeTask({
      id: 'gpu-queued',
      key: 'gpu-queued',
      executor: 'webgpu-compute',
      requirements: { gpuExclusive: true },
    });
    const mock = makeMockClient([makeLease(gpu1, 'tok-1'), makeLease(gpu2, 'tok-2'), null]);
    const probeSpy = vi.fn(async () => makeCapabilities({ webgpu: true }));
    let gpu1Started!: () => void;
    const gpu1StartedPromise = new Promise<void>((r) => {
      gpu1Started = r;
    });

    const node = new VolunteerNode({
      client: mock.client,
      maxConcurrency: 2,
      useWakeLock: false,
      eventLoopLagCheckIntervalMs: 0,
      runBenchmarkOnProbe: false,
      probeFn: probeSpy,
      registry: new ExecutorRegistry().register({
        kind: 'webgpu-compute',
        execute: async (ctx) => {
          if (ctx.task.id === 'gpu-hold') {
            gpu1Started();
            await new Promise<void>((resolve) => {
              releaseGpu1 = resolve;
            });
          }
          return { ok: true };
        },
      }),
    });

    await node.subscribe();
    await gpu1StartedPromise;
    await flushMicrotasks();

    // While gpu-hold holds gpuExclusiveLock, refreshCapabilities(true) must wait for lock.
    probeSpy.mockClear();
    const refreshPromise = node.refreshCapabilities(true);
    await flushMicrotasks();
    expect(probeSpy).not.toHaveBeenCalled();

    // Cancel gpu-queued while it is waiting on gpuExclusiveLock.
    mock.emitEvent({
      type: 'task.cancelled',
      timestamp: Date.now(),
      data: { taskId: 'gpu-queued' },
    });
    await flushMicrotasks();
    expect(node.isWebgpuQuarantined()).toBe(false);

    releaseGpu1();
    await refreshPromise;
    expect(probeSpy).toHaveBeenCalledTimes(1);
    await node.stopNow();

    // Also verify stopNow() aborting a task queued on gpuExclusiveLock sets isAbort=true (warn log, no WebGPU quarantine).
    let releaseHold2!: () => void;
    const holdTask2 = makeTask({
      id: 'gpu-hold-2',
      key: 'gpu-hold-2',
      executor: 'webgpu-compute',
      requirements: { gpuExclusive: true },
    });
    const queuedTask2 = makeTask({
      id: 'gpu-queued-2',
      key: 'gpu-queued-2',
      executor: 'webgpu-compute',
      requirements: { gpuExclusive: true },
    });
    const mockAbort = makeMockClient([
      makeLease(holdTask2, 'tok-h2'),
      makeLease(queuedTask2, 'tok-q2'),
      null,
    ]);
    let hold2Started!: () => void;
    const hold2StartedPromise = new Promise<void>((r) => {
      hold2Started = r;
    });
    const abortNode = new VolunteerNode({
      client: mockAbort.client,
      maxConcurrency: 2,
      useWakeLock: false,
      eventLoopLagCheckIntervalMs: 0,
      runBenchmarkOnProbe: false,
      probeFn: async () => makeCapabilities({ webgpu: true }),
      registry: new ExecutorRegistry().register({
        kind: 'webgpu-compute',
        execute: async (ctx) => {
          if (ctx.task.id === 'gpu-hold-2') {
            hold2Started();
            await new Promise<void>((resolve) => {
              releaseHold2 = resolve;
            });
          }
          return { ok: true };
        },
      }),
    });
    await abortNode.subscribe();
    await hold2StartedPromise;
    await flushMicrotasks();
    const stopPromise = abortNode.stopNow();
    releaseHold2();
    await stopPromise;
    expect(abortNode.isWebgpuQuarantined()).toBe(false);
    expect(
      abortNode
        .getActivity()
        .some((a) => a.taskId === 'gpu-queued-2' && a.level === 'warn' && a.message.includes('aborted')),
    ).toBe(true);
  });

  it('P2 #2 & P2 #4: getBattery is not overridden by cachedBrowserBattery in sendHeartbeat, onHardReload errors are caught, and performHardReload bounds drain timeout', async () => {
    const customBatNode = new VolunteerNode({
      client: makeMockClient([]).client,
      useWakeLock: false,
      eventLoopLagCheckIntervalMs: 0,
      pauseOnLowBatteryPct: 20,
      getBattery: async () => ({ batteryLevel: 0.1, batteryCharging: false }),
      probeFn: async () => makeCapabilities({ platform: 'ios' }),
    });
    await customBatNode.subscribe();
    expect(customBatNode.isLowBatteryPaused()).toBe(true);
    await (customBatNode as unknown as { sendHeartbeat: () => Promise<void> }).sendHeartbeat();
    expect(customBatNode.isLowBatteryPaused()).toBe(true);
    await customBatNode.stopNow();

    const reloadSpy = vi.fn();
    vi.stubGlobal('window', {
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      location: { reload: reloadSpy },
    });
    const hardMock = makeMockClient([]);
    const hardErrNode = new VolunteerNode({
      client: hardMock.client,
      useWakeLock: false,
      eventLoopLagCheckIntervalMs: 0,
      probeFn: async () => makeCapabilities(),
      onHardReload: async () => {
        throw new Error('handler boom');
      },
    });
    await hardErrNode.subscribe();
    hardMock.emitEvent({
      type: 'worker.reload',
      timestamp: Date.now(),
      data: { mode: 'hard' } as never,
    });
    await flushMicrotasks();
    await hardErrNode.stopNow();

    vi.useFakeTimers();
    const hangNode = new VolunteerNode({
      client: makeMockClient([]).client,
      useWakeLock: false,
      eventLoopLagCheckIntervalMs: 0,
      probeFn: async () => makeCapabilities(),
    });
    vi.spyOn(hangNode, 'drainAndStop').mockReturnValue(new Promise<void>(() => {}));
    const reloadPromise = (
      hangNode as unknown as { performHardReload: (ms?: number) => Promise<void> }
    ).performHardReload(500);
    await vi.advanceTimersByTimeAsync(500);
    await reloadPromise;
    expect(reloadSpy).toHaveBeenCalledTimes(1);
  });
});
