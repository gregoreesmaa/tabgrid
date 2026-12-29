import type {
  DeviceCapabilities,
  GridEvent,
  LeaseGrant,
  RunnerPerformanceTelemetry,
  TaskCheckpoint,
  TaskCheckpointSubmission,
  TaskFailureSubmission,
  TaskGoalTelemetry,
  TaskRecord,
  TaskResultSubmission,
  WorkerRecord
} from '@tabgrid/protocol';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  GridClient,
  GridClientError,
  SSE_EVENT_TYPES,
  type ClaimTaskOptions,
  type HeartbeatBody,
  type HeartbeatResponse,
  type HealthPingResponse,
  type SaveCheckpointResponse
} from '../src/client.js';
import { ExecutorRegistry, type ExecutorContext, type TaskExecutor } from '../src/executors/index.js';
import { OpfsAssetCache } from '../src/opfs_cache.js';
import {
  BROWSER_MEMORY_BUDGET_ERROR_CODE,
  IOS_MEMORY_BUDGET_ERROR_CODE,
  VolunteerNode,
  type VolunteerState
} from '../src/scheduler.js';
import {
  TelemetryTracker,
  resetBrowserBatteryCache
} from '../src/telemetry.js';
import {
  runTaskWithTimeout,
  TaskAbortedError,
  TaskTimeoutError
} from '../src/worker_host.js';

function makeCapabilities(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
    webgpu: true,
    shaderF16: true,
    maxBufferSize: 512 * 1024 * 1024,
    wasmSimd: true,
    cores: 8,
    memoryGb: 16,
    opfs: true,
    wakeLock: true,
    platform: 'linux',
    gpuVendor: 'test-vendor',
    gpuRenderer: 'test-gpu',
    cpuGflops: 42,
    gpuGflops: 1200,
    tags: ['auto'],
    ...overrides
  };
}

function makeWorker(id = 'w-1', capabilities = makeCapabilities()): WorkerRecord {
  return {
    id,
    name: 'tab-1',
    status: 'online',
    capabilities,
    completedTasks: 0,
    failedTasks: 0,
    lastHeartbeatAt: 1_000,
    connectedAt: 1_000
  };
}

function makeTask(overrides: Partial<TaskRecord> = {}): TaskRecord {
  return {
    id: overrides.id ?? 't-1',
    jobId: overrides.jobId ?? 'j-1',
    key: overrides.key ?? 'shard-0',
    executor: overrides.executor ?? 'builtin-demo',
    payload: overrides.payload ?? { value: 1 },
    assets: overrides.assets ?? [],
    requirements: overrides.requirements,
    status: overrides.status ?? 'leased',
    priority: overrides.priority ?? 0,
    attempts: overrides.attempts ?? 1,
    maxAttempts: overrides.maxAttempts ?? 3,
    timeoutMs: overrides.timeoutMs ?? 5_000,
    progress: overrides.progress ?? 0,
    createdAt: 1_000,
    updatedAt: 1_000
  };
}

function makeLease(task: TaskRecord, leaseToken = `tok-${task.id}`): LeaseGrant {
  return {
    task,
    leaseToken,
    leaseExpiresAt: 60_000,
    heartbeatIntervalMs: 15_000
  };
}

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (err: unknown) => void;
}

function createDeferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (err: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function flushMicrotasks(count = 10): Promise<void> {
  for (let i = 0; i < count; i += 1) {
    await Promise.resolve();
  }
}

interface MockClientHandle {
  client: GridClient;
  pingHealth: ReturnType<typeof vi.fn>;
  register: ReturnType<typeof vi.fn>;
  heartbeat: ReturnType<typeof vi.fn>;
  setOffline: ReturnType<typeof vi.fn>;
  claimTask: ReturnType<typeof vi.fn>;
  saveCheckpoint: ReturnType<typeof vi.fn>;
  completeTask: ReturnType<typeof vi.fn>;
  failTask: ReturnType<typeof vi.fn>;
  subscribeEvents: ReturnType<typeof vi.fn>;
  unsubscribeSse: ReturnType<typeof vi.fn>;
  emitEvent: (ev: GridEvent) => void;
  emitSseStatus: (connected: boolean) => void;
  getOfflineUrl: ReturnType<typeof vi.fn>;
}

function createMockClient(
  claimQueue: Array<LeaseGrant | null | (() => Promise<LeaseGrant | null>)> = []
): MockClientHandle {
  let worker = makeWorker();
  let sseListener: ((ev: GridEvent) => void) | null = null;
  let sseStatusListener: ((connected: boolean) => void) | null = null;
  const unsubscribeSse = vi.fn();

  const pingHealth = vi.fn(async (): Promise<HealthPingResponse> => {
    return { ok: true, rttMs: 12 };
  });

  const register = vi.fn(async (input: { id?: string; name?: string; capabilities: DeviceCapabilities }) => {
    worker = {
      ...makeWorker(input.id ?? 'w-1', input.capabilities),
      name: input.name
    };
    return worker;
  });

  const heartbeat = vi.fn(
    async (_workerId: string, body?: HeartbeatBody): Promise<HeartbeatResponse> => {
      if (body?.capabilities) {
        worker = { ...worker, capabilities: body.capabilities };
      }
      return { worker, leaseExpiresAt: 90_000, rttMs: 15 };
    }
  );

  const setOffline = vi.fn(async (_workerId: string) => {});

  const claimTask = vi.fn(
    async (_workerId: string, _opts?: ClaimTaskOptions): Promise<LeaseGrant | null> => {
      const next = claimQueue.shift();
      if (typeof next === 'function') {
        return next();
      }
      return next ?? null;
    }
  );

  const saveCheckpoint = vi.fn(
    async (taskId: string, sub: TaskCheckpointSubmission): Promise<SaveCheckpointResponse> => {
      const checkpoint: TaskCheckpoint = {
        taskId,
        jobId: 'j-1',
        seq: sub.seq,
        progress: sub.progress,
        state: sub.state,
        ...(sub.unitsDone !== undefined ? { unitsDone: sub.unitsDone } : {}),
        ...(sub.unitsTotal !== undefined ? { unitsTotal: sub.unitsTotal } : {}),
        ...(sub.stage !== undefined ? { stage: sub.stage } : {}),
        ...(sub.message !== undefined ? { message: sub.message } : {}),
        savedAt: Date.now(),
        workerId: sub.workerId
      };
      return {
        task: makeTask({ id: taskId, progress: sub.progress, checkpoint }),
        checkpoint,
        leaseExpiresAt: 120_000
      };
    }
  );

  const completeTask = vi.fn(async (sub: TaskResultSubmission): Promise<TaskRecord> => {
    return makeTask({ status: 'completed', result: sub.result, durationMs: sub.durationMs });
  });

  const failTask = vi.fn(async (sub: TaskFailureSubmission): Promise<TaskRecord> => {
    return makeTask({ status: 'failed', error: sub.error, durationMs: sub.durationMs });
  });

  const subscribeEvents = vi.fn(
    (onEvent: (ev: GridEvent) => void, onStatus?: (connected: boolean) => void) => {
      sseListener = onEvent;
      sseStatusListener = onStatus ?? null;
      onStatus?.(true);
      return unsubscribeSse;
    }
  );

  const getOfflineUrl = vi.fn(
    (workerId: string) => `http://localhost:8765/api/workers/${encodeURIComponent(workerId)}/offline`
  );

  const client = {
    pingHealth,
    register,
    heartbeat,
    setOffline,
    claimTask,
    saveCheckpoint,
    completeTask,
    failTask,
    subscribeEvents,
    getOfflineUrl
  } as unknown as GridClient;

  return {
    client,
    pingHealth,
    register,
    heartbeat,
    setOffline,
    claimTask,
    saveCheckpoint,
    completeTask,
    failTask,
    subscribeEvents,
    unsubscribeSse,
    getOfflineUrl,
    emitEvent: (ev: GridEvent) => {
      sseListener?.(ev);
    },
    emitSseStatus: (connected: boolean) => {
      sseStatusListener?.(connected);
    }
  };
}

class FakeEventSource {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSED = 2;
  static instances: FakeEventSource[] = [];

  readonly url: string;
  readyState = FakeEventSource.CONNECTING;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  closed = false;
  private readonly listeners = new Map<string, Array<(ev: Event) => void>>();

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  addEventListener(type: string, listener: (ev: Event) => void): void {
    const list = this.listeners.get(type) ?? [];
    list.push(listener);
    this.listeners.set(type, list);
  }

  close(): void {
    this.closed = true;
    this.readyState = FakeEventSource.CLOSED;
  }

  triggerOpen(): void {
    this.readyState = FakeEventSource.OPEN;
    this.onopen?.(new Event('open'));
  }

  triggerMessage(data: unknown): void {
    this.onmessage?.({ data: JSON.stringify(data) } as MessageEvent);
  }

  triggerNamed(type: string, data: unknown): void {
    const list = this.listeners.get(type) ?? [];
    const ev = { data: JSON.stringify(data) } as MessageEvent;
    for (const fn of list) {
      fn(ev);
    }
  }

  triggerError(readyState = FakeEventSource.CLOSED): void {
    this.readyState = readyState;
    this.onerror?.(new Event('error'));
  }
}

describe('GridClient', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    FakeEventSource.instances = [];
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('aligns HTTP payloads and unwraps coordinator responses end-to-end', async () => {
    const worker = makeWorker('w-9');
    const task = makeTask({ id: 'task-42', key: 'k-42' });
    const lease = makeLease(task, 'lease-xyz');
    const requests: Array<{ url: string; method: string; body: unknown }> = [];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      const body = init?.body ? JSON.parse(String(init.body)) : undefined;
      requests.push({ url, method, body });

      if (url.endsWith('/api/workers/register')) {
        return new Response(JSON.stringify(worker), { status: 200 });
      }
      if (url.endsWith('/api/workers/w-9/heartbeat')) {
        return new Response(JSON.stringify({ ok: true, worker, leaseExpiresAt: 12345 }), {
          status: 200
        });
      }
      if (url.endsWith('/api/workers/w-9/claim')) {
        return requests.filter((r) => r.url.endsWith('/claim')).length === 1
          ? new Response(JSON.stringify({ lease }), { status: 200 })
          : new Response(null, { status: 204 });
      }
      if (url.endsWith('/api/tasks/task-42/complete')) {
        return new Response(
          JSON.stringify({ ok: true, task: { ...task, status: 'completed' } }),
          { status: 200 }
        );
      }
      if (url.endsWith('/api/workers/w-9/offline')) {
        return new Response(JSON.stringify({ ok: true, workerId: 'w-9' }), { status: 200 });
      }
      if (url.endsWith('/api/jobs/j-1/cancel')) {
        return new Response(JSON.stringify({ ok: true, job: { id: 'j-1', status: 'cancelled' } }), {
          status: 200
        });
      }
      return new Response(JSON.stringify({ error: 'Not found' }), { status: 404 });
    });

    const client = new GridClient('http://localhost:8765/', {
      fetchImpl: fetchMock as unknown as typeof fetch
    });

    const registered = await client.register({
      id: 'w-9',
      name: 'desktop',
      capabilities: makeCapabilities()
    });
    expect(registered.id).toBe('w-9');

    const hb = await client.heartbeat('w-9', {
      leaseToken: 'lease-xyz',
      progress: 0.4,
      progressMessage: 'running'
    });
    expect(hb.worker.id).toBe('w-9');
    expect(hb.leaseExpiresAt).toBe(12345);
    expect(requests[1]?.body).toEqual({
      leaseToken: 'lease-xyz',
      progress: {
        workerId: 'w-9',
        leaseToken: 'lease-xyz',
        progress: 0.4,
        message: 'running'
      }
    });

    const firstLease = await client.claimTask('w-9');
    expect(firstLease?.leaseToken).toBe('lease-xyz');
    expect(await client.claimTask('w-9')).toBeNull();

    const completed = await client.completeTask({
      workerId: 'w-9',
      leaseToken: 'lease-xyz',
      result: { ok: true },
      durationMs: 120
    });
    expect(completed.status).toBe('completed');
    expect(requests[4]?.url).toBe('http://localhost:8765/api/tasks/task-42/complete');

    const cancelled = await client.cancelJob('j-1');
    expect(cancelled.status).toBe('cancelled');

    await client.setOffline('w-9');

    await expect(client.getSnapshot()).rejects.toBeInstanceOf(GridClientError);
  });

  it('handles SSE named/unnamed events, removes dead task.queued, and reconnects with jitter', () => {
    const randomSpy = vi.spyOn(Math, 'random').mockReturnValue(0.5); // 0.5 + 0.5 * 0.5 = 0.75 => 150ms
    try {
      const client = new GridClient('http://localhost:8765', {
        eventSourceImpl: FakeEventSource as unknown as typeof EventSource,
        sseReconnectBaseMs: 200,
        sseReconnectMaxMs: 1_000
      });

      const received: string[] = [];
      const statuses: boolean[] = [];

      const unsub = client.subscribeEvents(
        (ev) => received.push(ev.type),
        (connected) => statuses.push(connected)
      );

      expect(FakeEventSource.instances).toHaveLength(1);
      const first = FakeEventSource.instances[0]!;
      first.triggerOpen();
      first.triggerMessage({ type: 'job.created', timestamp: 1, data: {} });
      first.triggerNamed('task.requeued', { type: 'task.requeued', timestamp: 2, data: {} });
      first.triggerNamed('task.queued', { type: 'task.queued', timestamp: 3, data: {} });

      expect(statuses).toEqual([true]);
      expect(received).toEqual(['job.created', 'task.requeued']);

      first.triggerError(FakeEventSource.CLOSED);
      expect(first.closed).toBe(true);
      expect(statuses).toEqual([true, false]);

      vi.advanceTimersByTime(149);
      expect(FakeEventSource.instances).toHaveLength(1);

      vi.advanceTimersByTime(1);
      expect(FakeEventSource.instances).toHaveLength(2);
      const second = FakeEventSource.instances[1]!;
      second.triggerOpen();
      expect(statuses).toEqual([true, false, true]);

      unsub();
      expect(second.closed).toBe(true);
    } finally {
      randomSpy.mockRestore();
    }
  });

  it('normalizes undefined result to null, forwards leaseToken without progress, cleans leaseTaskIds on 4xx, and times out pingHealth', async () => {
    const requests: Array<{ url: string; body: unknown; signal?: AbortSignal | null }> = [];
    const task = makeTask({ id: 't-norm' });
    const worker = makeWorker('w-norm');

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const body = init?.body ? JSON.parse(String(init.body)) : undefined;
      requests.push({ url, body, signal: init?.signal });

      if (url.endsWith('/api/workers/w-norm/claim')) {
        return new Response(JSON.stringify({ lease: makeLease(task, 'tok-norm') }), { status: 200 });
      }
      if (url.endsWith('/api/workers/w-norm/heartbeat')) {
        return new Response(JSON.stringify({ ok: true, worker }), { status: 200 });
      }
      if (url.endsWith('/api/tasks/t-norm/complete')) {
        return new Response(JSON.stringify({ ok: true, task }), { status: 200 });
      }
      if (url.endsWith('/api/tasks/t-4xx/complete')) {
        return new Response(JSON.stringify({ error: 'Conflict' }), { status: 409 });
      }
      if (url.endsWith('/api/tasks/complete')) {
        return new Response(JSON.stringify({ ok: true, task }), { status: 200 });
      }
      if (url.endsWith('/api/health')) {
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      return new Response('err', { status: 500 });
    });

    const client = new GridClient('http://localhost:8765', {
      fetchImpl: fetchMock as unknown as typeof fetch
    });

    await client.pingHealth(1234);
    expect(requests[0]?.signal).toBeInstanceOf(AbortSignal);

    await client.claimTask('w-norm');
    await client.heartbeat('w-norm', { leaseToken: 'tok-norm' });
    expect(requests[2]?.body).toEqual({ leaseToken: 'tok-norm' });

    await client.completeTask({
      workerId: 'w-norm',
      leaseToken: 'tok-norm',
      result: undefined
    });
    expect(requests[3]?.url).toBe('http://localhost:8765/api/tasks/t-norm/complete');
    expect(requests[3]?.body).toEqual({
      workerId: 'w-norm',
      leaseToken: 'tok-norm',
      result: null
    });

    // 4xx cleans up leaseTaskIds so subsequent call without taskId fails cleanly instead of posting to /api/tasks/complete.
    const t4 = makeTask({ id: 't-4xx' });
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ lease: makeLease(t4, 'tok-4xx') }), { status: 200 })
    );
    await client.claimTask('w-norm');
    await expect(
      client.completeTask({ workerId: 'w-norm', leaseToken: 'tok-4xx', result: 1 })
    ).rejects.toBeInstanceOf(GridClientError);
    await expect(
      client.completeTask({ workerId: 'w-norm', leaseToken: 'tok-4xx', result: 1 })
    ).rejects.toThrow(/without taskId/i);

    // Explicit releaseLeaseTracking clears mapping and failTask also rejects without taskId.
    const tRel = makeTask({ id: 't-rel' });
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ lease: makeLease(tRel, 'tok-rel') }), { status: 200 })
    );
    await client.claimTask('w-norm');
    client.releaseLeaseTracking('tok-rel');
    await expect(
      client.completeTask({ workerId: 'w-norm', leaseToken: 'tok-rel', result: 1 })
    ).rejects.toThrow(/without taskId/i);
    await expect(
      client.failTask({ workerId: 'w-norm', leaseToken: 'tok-rel', error: 'boom' })
    ).rejects.toThrow(/without taskId/i);

    // progressMessage is forwarded even when progress is omitted.
    await client.heartbeat('w-norm', {
      leaseToken: 'tok-msg-only',
      progressMessage: 'warming up'
    });
    expect(requests[requests.length - 1]?.body).toEqual({
      leaseToken: 'tok-msg-only',
      progressMessage: 'warming up'
    });
  });
});

describe('runTaskWithTimeout', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('aborts hung tasks when timeout expires and rejects with TaskTimeoutError', async () => {
    const task = makeTask({ id: 'hung-task' });
    const ac = new AbortController();
    let seenAbort = false;

    const ctx: ExecutorContext = {
      task,
      capabilities: makeCapabilities(),
      fetchAsset: async () => new ArrayBuffer(0),
      reportProgress: () => {},
      signal: ac.signal
    };

    const promise = runTaskWithTimeout(
      {
        execute: (execCtx) =>
          new Promise((_resolve, reject) => {
            execCtx.signal.addEventListener('abort', () => {
              seenAbort = true;
              reject(new Error('late abort rejection'));
            });
          })
      },
      task,
      ctx,
      1_000
    );

    const expectation = expect(promise).rejects.toBeInstanceOf(TaskTimeoutError);
    await vi.advanceTimersByTimeAsync(1_000);
    await expectation;
    expect(seenAbort).toBe(true);
  });

  it('rejects immediately on caller abort even if executor ignores signal', async () => {
    const task = makeTask({ id: 'stuck-task' });
    const ac = new AbortController();

    const ctx: ExecutorContext = {
      task,
      capabilities: makeCapabilities(),
      fetchAsset: async () => new ArrayBuffer(0),
      reportProgress: () => {},
      signal: ac.signal
    };

    const promise = runTaskWithTimeout(
      { execute: () => new Promise(() => {}) },
      task,
      ctx,
      30_000
    );

    ac.abort(new Error('stop'));
    await expect(promise).rejects.toBeInstanceOf(TaskAbortedError);
  });

  it('caps setTimeout delay at 0x7fffffff for huge timeout values', async () => {
    const setTimeoutSpy = vi.spyOn(globalThis, 'setTimeout');
    const task = makeTask({ id: 'long-task' });
    const ac = new AbortController();
    const ctx: ExecutorContext = {
      task,
      capabilities: makeCapabilities(),
      fetchAsset: async () => new ArrayBuffer(0),
      reportProgress: () => {},
      signal: ac.signal
    };

    try {
      const result = await runTaskWithTimeout(
        { execute: async () => 'ok' },
        task,
        ctx,
        10_000_000_000
      );
      expect(result).toBe('ok');
      expect(setTimeoutSpy).toHaveBeenCalledWith(expect.any(Function), 0x7fffffff);
    } finally {
      setTimeoutSpy.mockRestore();
    }
  });
});

describe('VolunteerNode', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(10_000);
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('runs subscribe -> claim -> progress heartbeat -> complete', async () => {
    const taskDeferred = createDeferred<{ answer: number }>();
    const task = makeTask({ id: 't-1', key: 'compute-1', timeoutMs: 30_000 });
    const mock = createMockClient([makeLease(task, 'tok-1'), null]);

    const registry = new ExecutorRegistry();
    let capturedCtx: ExecutorContext | null = null;
    const executor: TaskExecutor = {
      kind: 'builtin-demo',
      execute: async (ctx) => {
        capturedCtx = ctx;
        ctx.reportProgress(0.55, 'halfway');
        return taskDeferred.promise;
      }
    };
    registry.register(executor);

    const wakeLock = {
      active: false,
      enable: vi.fn(async function (this: { active: boolean }) {
        this.active = true;
        return true;
      }),
      disable: vi.fn(async function (this: { active: boolean }) {
        this.active = false;
      }),
      isActive: function () {
        return this.active;
      }
    };

    const telemetry = new TelemetryTracker({ now: () => Date.now() });
    const states: VolunteerState[] = [];

    const node = new VolunteerNode({
      client: mock.client,
      registry,
      wakeLock: wakeLock as unknown as never,
      telemetry,
      workerName: 'browser-1',
      tags: ['lab'],
      heartbeatIntervalMs: 15_000,
      pollMinBackoffMs: 500,
      pollMaxBackoffMs: 3_000,
      probeFn: async () => makeCapabilities({ tags: ['auto'] }),
      now: () => Date.now()
    });
    node.onStateChange((state) => states.push(state));

    const worker = await node.subscribe();
    expect(worker.id).toBe('w-1');
    expect(wakeLock.enable).toHaveBeenCalledTimes(1);
    expect(mock.register).toHaveBeenCalledWith(
      expect.objectContaining({
        name: 'browser-1',
        capabilities: expect.objectContaining({ tags: ['auto', 'lab'] })
      })
    );

    await flushMicrotasks();
    expect(capturedCtx).not.toBeNull();
    expect(node.getActiveTasks()).toHaveLength(1);
    expect(mock.completeTask).not.toHaveBeenCalled();

    // Advance 15s to trigger lease-renewing progress heartbeat.
    await vi.advanceTimersByTimeAsync(15_000);
    expect(mock.heartbeat).toHaveBeenCalledWith(
      'w-1',
      expect.objectContaining({
        leaseToken: 'tok-1',
        progress: 0.55,
        progressMessage: 'halfway'
      })
    );

    // Complete the in-flight task after another 2s.
    vi.setSystemTime(27_000);
    taskDeferred.resolve({ answer: 42 });
    await flushMicrotasks();

    expect(mock.completeTask).toHaveBeenCalledWith(
      {
        workerId: 'w-1',
        leaseToken: 'tok-1',
        result: { answer: 42 },
        durationMs: 17_000
      },
      't-1'
    );
    expect(telemetry.getSnapshot().completed).toBe(1);
    expect(states).toContain('subscribing');
    expect(states).toContain('running');
    expect(node.getActivity().some((a) => a.level === 'success')).toBe(true);

    await node.drainAndStop();
    expect(node.getState()).toBe('idle');
    expect(mock.setOffline).toHaveBeenCalledWith('w-1');
    expect(mock.unsubscribeSse).toHaveBeenCalledTimes(1);
    expect(wakeLock.disable).toHaveBeenCalledTimes(1);
  });

  it('backs off from 500ms to 3000ms when idle and wakes immediately on SSE job.created / task.queued', async () => {
    const mock = createMockClient([]);
    const registry = new ExecutorRegistry().register({
      kind: 'builtin-demo',
      execute: async () => ({ done: true })
    });

    const node = new VolunteerNode({
      client: mock.client,
      registry,
      pollMinBackoffMs: 500,
      pollMaxBackoffMs: 3_000,
      probeFn: async () => makeCapabilities(),
      useWakeLock: false
    });

    await node.subscribe();
    await flushMicrotasks();
    // Initial claim attempt returned null -> scheduled at 500ms.
    expect(mock.claimTask).toHaveBeenCalledTimes(1);

    await vi.advanceTimersByTimeAsync(499);
    expect(mock.claimTask).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    await flushMicrotasks();
    // 2nd attempt -> next delay 1000ms.
    expect(mock.claimTask).toHaveBeenCalledTimes(2);

    await vi.advanceTimersByTimeAsync(999);
    expect(mock.claimTask).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(1);
    await flushMicrotasks();
    // 3rd attempt -> next delay 2000ms.
    expect(mock.claimTask).toHaveBeenCalledTimes(3);

    await vi.advanceTimersByTimeAsync(2_000);
    await flushMicrotasks();
    // 4th attempt -> next delay capped at 3000ms.
    expect(mock.claimTask).toHaveBeenCalledTimes(4);

    await vi.advanceTimersByTimeAsync(2_999);
    expect(mock.claimTask).toHaveBeenCalledTimes(4);
    await vi.advanceTimersByTimeAsync(1);
    await flushMicrotasks();
    expect(mock.claimTask).toHaveBeenCalledTimes(5);

    // SSE job.created wakes immediately without waiting for 3000ms timer.
    mock.emitEvent({
      type: 'job.created',
      timestamp: Date.now(),
      data: { id: 'j-9' } as never
    });
    await flushMicrotasks();
    expect(mock.claimTask).toHaveBeenCalledTimes(6);

    // SSE task.requeued wakes immediately; dead task.queued event is ignored.
    mock.emitEvent({
      type: 'task.queued',
      timestamp: Date.now(),
      data: {}
    } as unknown as GridEvent);
    await flushMicrotasks();
    expect(mock.claimTask).toHaveBeenCalledTimes(6);

    mock.emitEvent({
      type: 'task.requeued',
      timestamp: Date.now(),
      data: { taskId: 't-rq', jobId: 'j-9', reason: 'retry' }
    });
    await flushMicrotasks();
    expect(mock.claimTask).toHaveBeenCalledTimes(7);

    await node.stopNow();
  });

  it('aborts hung tasks on timeout, reports failure, and releases the lane for the next task', async () => {
    const task1 = makeTask({ id: 't-timeout', key: 'slow', timeoutMs: 2_000 });
    const task2 = makeTask({ id: 't-ok', key: 'fast', timeoutMs: 5_000 });
    const mock = createMockClient([makeLease(task1), makeLease(task2), null]);

    const registry = new ExecutorRegistry().register({
      kind: 'builtin-demo',
      execute: async (ctx) => {
        if (ctx.task.id === 't-timeout') {
          return new Promise(() => {});
        }
        return { recovered: true };
      }
    });

    const node = new VolunteerNode({
      client: mock.client,
      registry,
      useWakeLock: false,
      probeFn: async () => makeCapabilities(),
      now: () => Date.now()
    });

    await node.subscribe();
    await flushMicrotasks();
    expect(node.getActiveTasks().map((t) => t.id)).toEqual(['t-timeout']);

    await vi.advanceTimersByTimeAsync(2_000);
    await flushMicrotasks();

    expect(mock.failTask).toHaveBeenCalledWith(
      expect.objectContaining({
        workerId: 'w-1',
        leaseToken: 'tok-t-timeout',
        retryable: true,
        error: expect.stringContaining('timed out')
      }),
      't-timeout'
    );
    expect(mock.completeTask).toHaveBeenCalledWith(
      expect.objectContaining({
        workerId: 'w-1',
        leaseToken: 'tok-t-ok',
        result: { recovered: true }
      }),
      't-ok'
    );

    await node.drainAndStop();
  });

  it('supports drainAndStop finishing the in-flight task before going idle', async () => {
    const deferred = createDeferred<string>();
    const task1 = makeTask({ id: 't-drain', key: 'drain-me', timeoutMs: 30_000 });
    const task2 = makeTask({ id: 't-later', key: 'should-not-run', timeoutMs: 30_000 });
    const mock = createMockClient([makeLease(task1), makeLease(task2)]);

    const registry = new ExecutorRegistry().register({
      kind: 'builtin-demo',
      execute: async () => deferred.promise
    });

    const node = new VolunteerNode({
      client: mock.client,
      registry,
      useWakeLock: false,
      probeFn: async () => makeCapabilities()
    });

    await node.subscribe();
    await flushMicrotasks();
    expect(mock.claimTask).toHaveBeenCalledTimes(1);

    const drainPromise = node.drainAndStop();
    expect(node.getState()).toBe('draining');
    expect(mock.setOffline).not.toHaveBeenCalled();

    deferred.resolve('finished');
    await drainPromise;

    expect(node.getState()).toBe('idle');
    expect(mock.completeTask).toHaveBeenCalledTimes(1);
    expect(mock.claimTask).toHaveBeenCalledTimes(1);
    expect(mock.setOffline).toHaveBeenCalledWith('w-1');
  });

  it('reports executor failures cleanly and supports multi-lane concurrency', async () => {
    const taskA = makeTask({ id: 't-a', key: 'gpu-a', executor: 'webgpu-compute' });
    const taskB = makeTask({ id: 't-b', key: 'cpu-b', executor: 'builtin-demo' });
    const gateA = createDeferred<string>();
    const mock = createMockClient([makeLease(taskA), makeLease(taskB), null]);

    const registry = new ExecutorRegistry()
      .register({
        kind: 'webgpu-compute',
        execute: async () => gateA.promise
      })
      .register({
        kind: 'builtin-demo',
        execute: async () => {
          const err = new Error('bad payload') as Error & { retryable?: boolean };
          err.retryable = false;
          throw err;
        }
      });

    const node = new VolunteerNode({
      client: mock.client,
      registry,
      maxConcurrency: 2,
      useWakeLock: false,
      probeFn: async () => makeCapabilities()
    });

    await node.subscribe();
    await flushMicrotasks();

    // Task B fails non-retryably while Task A is still running.
    expect(mock.failTask).toHaveBeenCalledWith(
      expect.objectContaining({
        workerId: 'w-1',
        leaseToken: 'tok-t-b',
        error: 'bad payload',
        retryable: false
      }),
      't-b'
    );
    expect(node.getSnapshot().gpuActiveCount).toBe(1);
    expect(node.getSnapshot().cpuActiveCount).toBe(0);

    gateA.resolve('gpu-ok');
    await flushMicrotasks();
    expect(mock.completeTask).toHaveBeenCalledWith(
      expect.objectContaining({
        workerId: 'w-1',
        leaseToken: 'tok-t-a',
        result: 'gpu-ok'
      }),
      't-a'
    );

    await node.stopNow();
  });

  it('supports pause/resume, dynamic concurrency/tags, refreshCapabilities, and stopNow', async () => {
    const gate = createDeferred<string>();
    const task = makeTask({ id: 't-stop', timeoutMs: 30_000 });
    const mock = createMockClient([makeLease(task)]);

    let probeCount = 0;
    const node = new VolunteerNode({
      client: mock.client,
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async () => gate.promise
      }),
      useWakeLock: false,
      probeFn: async (opts) => {
        probeCount += 1;
        return makeCapabilities({
          cpuGflops: opts?.runBenchmark ? 99 : 42,
          tags: ['auto']
        });
      }
    });

    await node.subscribe();
    await flushMicrotasks();

    node.pause();
    expect(node.getState()).toBe('paused');

    node.setTags([' gpu-rig ', 'LAB', 'lab']);
    expect(node.getTags()).toEqual(['gpu-rig', 'LAB']);

    const refreshed = await node.refreshCapabilities(true);
    expect(refreshed.cpuGflops).toBe(99);
    expect(refreshed.tags).toEqual(['gpu-rig', 'LAB']);
    expect(probeCount).toBe(2);

    node.setMaxConcurrency(3);
    expect(node.getMaxConcurrency()).toBe(3);

    await node.resume();
    expect(node.getState()).toBe('running');

    await node.stopNow();
    expect(node.getState()).toBe('idle');
    expect(mock.failTask).toHaveBeenCalledWith(
      expect.objectContaining({
        leaseToken: 'tok-t-stop',
        retryable: true
      }),
      't-stop'
    );
    expect(mock.setOffline).toHaveBeenCalledWith('w-1');
  });

  it('sends navigator.sendBeacon offline notification on beforeunload', async () => {
    const sendBeacon = vi.fn(() => true);
    const listeners = new Map<string, () => void>();
    const fakeWindow = {
      addEventListener: vi.fn((type: string, fn: () => void) => {
        listeners.set(type, fn);
      }),
      removeEventListener: vi.fn((type: string) => {
        listeners.delete(type);
      })
    };

    vi.stubGlobal('window', fakeWindow);
    vi.stubGlobal('navigator', { sendBeacon });

    try {
      const mock = createMockClient([]);
      const node = new VolunteerNode({
        client: mock.client,
        registry: new ExecutorRegistry(),
        useWakeLock: false,
        probeFn: async () => makeCapabilities()
      });

      await node.subscribe();
      expect(listeners.has('beforeunload')).toBe(true);

      listeners.get('beforeunload')!();
      expect(sendBeacon).toHaveBeenCalledWith(
        'http://localhost:8765/api/workers/w-1/offline',
        ''
      );

      await node.stopNow();
      expect(listeners.has('beforeunload')).toBe(false);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('sends performance telemetry, RTT, and goal progress on busy heartbeats every 5s', async () => {
    const deferred = createDeferred<string>();
    const task = makeTask({ id: 't-telem', key: 'telem-task', timeoutMs: 60_000 });
    const mock = createMockClient([makeLease(task, 'tok-telem'), null]);

    let nextRtt = 24;
    mock.heartbeat.mockImplementation(async () => {
      const rttMs = nextRtt;
      nextRtt = 42;
      return { worker: makeWorker('w-1'), leaseExpiresAt: 120_000, rttMs };
    });

    const registry = new ExecutorRegistry().register({
      kind: 'builtin-demo',
      execute: async (ctx) => {
        ctx.reportGoal?.({
          unitsDone: 25,
          unitsTotal: 100,
          unitLabel: 'chunks',
          stage: 'computing',
          message: 'quarter done'
        });
        return deferred.promise;
      }
    });

    const node = new VolunteerNode({
      client: mock.client,
      registry,
      useWakeLock: false,
      heartbeatIntervalMs: 15_000,
      busyHeartbeatMs: 5_000,
      probeFn: async () => makeCapabilities(),
      now: () => Date.now()
    });

    await node.subscribe();
    await flushMicrotasks();

    // Advance 5s to fire the first busy heartbeat (not 15s idle interval).
    await vi.advanceTimersByTimeAsync(5_000);
    expect(mock.heartbeat).toHaveBeenCalledTimes(1);
    const firstBody = mock.heartbeat.mock.calls[0]?.[1] as HeartbeatBody;
    expect(firstBody.telemetry).toMatchObject({
      activeLanes: 1,
      maxLanes: 1,
      connectionState: 'connected'
    });
    expect(firstBody.goal).toMatchObject({
      progress: 0.25,
      unitsDone: 25,
      unitsTotal: 100,
      unitLabel: 'chunks',
      stage: 'computing',
      message: 'quarter done'
    });

    // Second busy heartbeat 5s later must carry the RTT recorded from the first heartbeat.
    await vi.advanceTimersByTimeAsync(5_000);
    expect(mock.heartbeat).toHaveBeenCalledTimes(2);
    const secondBody = mock.heartbeat.mock.calls[1]?.[1] as HeartbeatBody;
    expect(secondBody.telemetry?.networkRttMs).toBe(24);
    expect(node.getSnapshot().connectionState).toBe('connected');
    expect(node.getSnapshot().lastTaskId).toBe('t-telem');
    expect(node.getSnapshot().lastTelemetry?.networkRttMs).toBe(24);
    expect(node.getSnapshot().lastGoal?.unitsDone).toBe(25);

    deferred.resolve('done');
    await flushMicrotasks();
    await node.drainAndStop();
  });

  it('wires ctx.checkpoint and ctx.saveCheckpoint with monotonic seq starting from checkpoint.seq + 1', async () => {
    const existingCheckpoint: TaskCheckpoint = {
      taskId: 't-cp',
      jobId: 'j-1',
      seq: 3,
      progress: 0.3,
      state: { cursor: 30 },
      unitsDone: 30,
      unitsTotal: 100,
      stage: 'phase-1',
      message: 'resumed at 30',
      savedAt: 5_000,
      workerId: 'w-old'
    };
    const task = makeTask({
      id: 't-cp',
      key: 'checkpointed',
      timeoutMs: 30_000
    });
    task.checkpoint = existingCheckpoint;
    const mock = createMockClient([makeLease(task, 'tok-cp'), null]);

    let seenCheckpoint: TaskCheckpoint | undefined;
    const registry = new ExecutorRegistry().register({
      kind: 'builtin-demo',
      execute: async (ctx) => {
        seenCheckpoint = ctx.checkpoint;
        await ctx.saveCheckpoint?.(
          { cursor: 60 },
          { unitsDone: 60, unitsTotal: 100, stage: 'phase-2', message: 'at 60' }
        );
        await ctx.saveCheckpoint?.(
          { cursor: 90 },
          { progress: 0.9, unitsDone: 90, unitsTotal: 100, stage: 'phase-3', message: 'at 90' }
        );
        return { finishedCursor: 100 };
      }
    });

    const node = new VolunteerNode({
      client: mock.client,
      registry,
      useWakeLock: false,
      probeFn: async () => makeCapabilities(),
      now: () => Date.now()
    });

    await node.subscribe();
    await flushMicrotasks();

    expect(seenCheckpoint).toEqual(existingCheckpoint);
    expect(mock.saveCheckpoint).toHaveBeenCalledTimes(2);
    expect(mock.saveCheckpoint).toHaveBeenNthCalledWith(1, 't-cp', {
      workerId: 'w-1',
      leaseToken: 'tok-cp',
      seq: 4,
      progress: 0.6,
      state: { cursor: 60 },
      unitsDone: 60,
      unitsTotal: 100,
      stage: 'phase-2',
      message: 'at 60'
    });
    expect(mock.saveCheckpoint).toHaveBeenNthCalledWith(2, 't-cp', {
      workerId: 'w-1',
      leaseToken: 'tok-cp',
      seq: 5,
      progress: 0.9,
      state: { cursor: 90 },
      unitsDone: 90,
      unitsTotal: 100,
      stage: 'phase-3',
      message: 'at 90'
    });
    expect(node.getSnapshot().lastGoal).toMatchObject({
      progress: 0.9,
      unitsDone: 90,
      unitsTotal: 100,
      stage: 'phase-3',
      message: 'at 90'
    });
    expect(mock.completeTask).toHaveBeenCalledWith(
      expect.objectContaining({
        workerId: 'w-1',
        leaseToken: 'tok-cp',
        result: { finishedCursor: 100 }
      }),
      't-cp'
    );

    await node.drainAndStop();
  });

  it('ceases in-flight work immediately on disconnect, reconnects with backoff, and resumes with preferredTaskId', async () => {
    const randomSpy = vi.spyOn(Math, 'random').mockReturnValue(1);
    try {
      const firstAttemptStarted = createDeferred<AbortSignal>();
    const resumedDone = createDeferred<string>();
    const task = makeTask({ id: 't-resume', key: 'resume-me', timeoutMs: 60_000 });
    const resumedTask = makeTask({ id: 't-resume', key: 'resume-me', timeoutMs: 60_000 });
    resumedTask.checkpoint = {
      taskId: 't-resume',
      jobId: 'j-1',
      seq: 2,
      progress: 0.4,
      state: { step: 2 },
      savedAt: 11_000,
      workerId: 'w-1'
    };

    const mock = createMockClient([
      makeLease(task, 'tok-1'),
      makeLease(resumedTask, 'tok-2'),
      null
    ]);

    let attemptCount = 0;
    let firstSignal: AbortSignal | undefined;
    let resumedCheckpoint: TaskCheckpoint | undefined;

    const registry = new ExecutorRegistry().register({
      kind: 'builtin-demo',
      execute: async (ctx) => {
        attemptCount += 1;
        if (attemptCount === 1) {
          firstSignal = ctx.signal;
          firstAttemptStarted.resolve(ctx.signal);
          return new Promise(() => {});
        }
        resumedCheckpoint = ctx.checkpoint;
        return resumedDone.promise;
      }
    });

    mock.heartbeat.mockRejectedValue(new TypeError('Failed to fetch'));
    mock.pingHealth
      .mockResolvedValueOnce({ ok: false, rttMs: 0 })
      .mockResolvedValueOnce({ ok: true, rttMs: 18 });

    const node = new VolunteerNode({
      client: mock.client,
      registry,
      useWakeLock: false,
      busyHeartbeatMs: 1_000,
      maxMissedHeartbeats: 2,
      reconnectBaseMs: 500,
      reconnectMaxMs: 2_000,
      probeFn: async () => makeCapabilities(),
      now: () => Date.now()
    });

    await node.subscribe();
    await flushMicrotasks();
    await firstAttemptStarted.promise;
    expect(mock.register).toHaveBeenCalledTimes(1);
    expect(firstSignal?.aborted).toBe(false);

    // 1st failed heartbeat: still running (1 < maxMissedHeartbeats=2).
    await vi.advanceTimersByTimeAsync(1_000);
    await flushMicrotasks();
    expect(node.getState()).toBe('running');
    expect(firstSignal?.aborted).toBe(false);

    // 2nd failed heartbeat: immediately abort in-flight work and enter reconnecting.
    await vi.advanceTimersByTimeAsync(1_000);
    await flushMicrotasks();
    expect(firstSignal?.aborted).toBe(true);
    expect(firstSignal?.reason).toBeInstanceOf(TaskAbortedError);
    expect((firstSignal?.reason as TaskAbortedError).reason).toBe('connection-lost');
    expect(node.getState()).toBe('reconnecting');
    expect(node.getSnapshot().connectionState).toBe('reconnecting');
    expect(mock.failTask).not.toHaveBeenCalled();
    expect(node.getSnapshot().telemetry.failed).toBe(0);
    expect(node.getActivity().some((a) => a.message.includes('Connection lost'))).toBe(true);

    // 1st reconnect attempt after 500ms fails health check -> backs off to 1000ms.
    await vi.advanceTimersByTimeAsync(500);
    await flushMicrotasks();
    expect(mock.pingHealth).toHaveBeenCalledTimes(1);
    expect(node.getState()).toBe('reconnecting');
    expect(node.getSnapshot().reconnectAttempts).toBe(1);

    await vi.advanceTimersByTimeAsync(999);
    expect(mock.pingHealth).toHaveBeenCalledTimes(1);

    // 2nd reconnect attempt after 1000ms succeeds -> re-registers and claims with preferredTaskId.
    mock.heartbeat.mockResolvedValue({
      worker: makeWorker('w-1'),
      leaseExpiresAt: 120_000,
      rttMs: 14
    });
    await vi.advanceTimersByTimeAsync(1);
    await flushMicrotasks();

    expect(mock.pingHealth).toHaveBeenCalledTimes(2);
    expect(mock.register).toHaveBeenCalledTimes(2);
    expect(mock.subscribeEvents).toHaveBeenCalledTimes(2);
    expect(node.getState()).toBe('running');
    expect(node.getSnapshot().connectionState).toBe('connected');
    expect(node.getSnapshot().reconnectAttempts).toBe(0);
    expect(mock.claimTask).toHaveBeenNthCalledWith(2, 'w-1', {
      preferredTaskId: 't-resume'
    });
    expect(resumedCheckpoint).toEqual(resumedTask.checkpoint);

    // Next busy heartbeat carries RTT recorded from successful pingHealth.
    await vi.advanceTimersByTimeAsync(1_000);
    const hbBody = mock.heartbeat.mock.calls[mock.heartbeat.mock.calls.length - 1]?.[1] as HeartbeatBody;
    expect(hbBody.telemetry?.networkRttMs).toBe(18);

    resumedDone.resolve('resumed-ok');
    await flushMicrotasks();
    // Subsequent claim after clearing preferredTaskId omits opts.
    expect(mock.claimTask).toHaveBeenNthCalledWith(3, 'w-1');

    await node.drainAndStop();
    } finally {
      randomSpy.mockRestore();
    }
  });

  it('prevents drainAndStop zombie resurrection during subscribe and prevents deadlock on disconnect while draining', async () => {
    // 1. drainAndStop() called while register() is in flight prevents zombie running state.
    const regDeferred = createDeferred<WorkerRecord>();
    const mock1 = createMockClient([]);
    mock1.register.mockReturnValueOnce(regDeferred.promise);

    const node1 = new VolunteerNode({
      client: mock1.client,
      registry: new ExecutorRegistry(),
      useWakeLock: false,
      probeFn: async () => makeCapabilities()
    });

    const subPromise = node1.subscribe();
    await flushMicrotasks();
    await node1.drainAndStop();
    expect(node1.getState()).toBe('idle');

    regDeferred.resolve(makeWorker('w-zombie'));
    await subPromise;
    expect(node1.getState()).toBe('idle');
    expect(node1.getWorker()).toBeNull();
    expect(mock1.setOffline).toHaveBeenCalledWith('w-zombie');

    // 2. Disconnecting while draining aborts active lanes and resolves drainPromise without calling setOffline or failTask.
    const listeners = new Map<string, () => void>();
    const fakeWindow = {
      addEventListener: vi.fn((type: string, fn: () => void) => {
        listeners.set(type, fn);
      }),
      removeEventListener: vi.fn((type: string) => {
        listeners.delete(type);
      })
    };
    vi.stubGlobal('window', fakeWindow);
    try {
      const task = makeTask({ id: 't-drain-off', timeoutMs: 60_000 });
      const mock2 = createMockClient([makeLease(task), null]);
      let laneSignal: AbortSignal | undefined;

      const node2 = new VolunteerNode({
        client: mock2.client,
        registry: new ExecutorRegistry().register({
          kind: 'builtin-demo',
          execute: async (ctx) => {
            laneSignal = ctx.signal;
            return new Promise(() => {});
          }
        }),
        useWakeLock: false,
        probeFn: async () => makeCapabilities()
      });

      await node2.subscribe();
      await flushMicrotasks();

      const drainPromise = node2.drainAndStop();
      expect(node2.getState()).toBe('draining');

      listeners.get('offline')!();
      await drainPromise;
      expect(node2.getState()).toBe('idle');
      expect(laneSignal?.aborted).toBe(true);
      expect(mock2.failTask).not.toHaveBeenCalled();
      expect(mock2.setOffline).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('supports externalEvents, dynamic config mutators, paused reconnect intent, cancel suppression, and completeTask failure handling', async () => {
    const task = makeTask({
      id: 't-ext',
      assets: [{ id: 'a-1', url: 'https://example.com/a.bin' }],
      timeoutMs: 30_000
    });
    const mock = createMockClient([null, makeLease(task, 'tok-ext'), null]);
    const cache = {
      getOrFetch: vi.fn(async (_asset: unknown, opts?: { signal?: AbortSignal }) => {
        expect(opts?.signal).toBeInstanceOf(AbortSignal);
        return new Uint8Array([1, 2, 3, 4]).buffer;
      })
    };
    const wakeLock = {
      active: false,
      enable: vi.fn(async function (this: { active: boolean }) {
        this.active = true;
        return true;
      }),
      disable: vi.fn(async function (this: { active: boolean }) {
        this.active = false;
      }),
      isActive: function () {
        return this.active;
      }
    };
    const listeners = new Map<string, () => void>();
    vi.stubGlobal('window', {
      addEventListener: vi.fn((type: string, fn: () => void) => listeners.set(type, fn)),
      removeEventListener: vi.fn((type: string) => listeners.delete(type))
    });

    try {
      const node = new VolunteerNode({
        client: mock.client,
        cache: cache as unknown as never,
        wakeLock: wakeLock as unknown as never,
        useWakeLock: false,
        externalEvents: true,
        workerName: 'old-name',
        maxMissedHeartbeats: 1,
        probeFn: async () => makeCapabilities(),
        registry: new ExecutorRegistry().register({
          kind: 'builtin-demo',
          execute: async (ctx) => {
            await ctx.fetchAsset('a-1');
            return new Promise(() => {});
          }
        })
      });

      await node.subscribe();
      await flushMicrotasks();
      expect(mock.subscribeEvents).not.toHaveBeenCalled();

      node.setWorkerName('new-name');
      expect(node.getWorker()?.name).toBe('new-name');

      node.setUseWakeLock(true);
      await flushMicrotasks();
      expect(wakeLock.enable).toHaveBeenCalledTimes(1);

      // Push external job.created to wake claim loop.
      node.handleExternalEvent({
        type: 'job.created',
        timestamp: Date.now(),
        data: {} as never
      });
      await flushMicrotasks();
      expect(node.getSnapshot().telemetry.bytesFetched).toBe(4);
      expect(node.getActiveTasks()).toHaveLength(1);

      // Cancel via external event must skip failTask and telemetry.failed.
      node.handleExternalEvent({
        type: 'task.cancelled',
        timestamp: Date.now(),
        data: { taskId: 't-ext', jobId: 'j-1' }
      });
      await flushMicrotasks();
      expect(mock.failTask).not.toHaveBeenCalled();
      expect(node.getSnapshot().telemetry.failed).toBe(0);

      // Pause, go offline, reconnect -> stays paused!
      node.pause();
      listeners.get('offline')!();
      expect(node.getState()).toBe('reconnecting');
      listeners.get('online')!();
      await flushMicrotasks();
      expect(node.getState()).toBe('paused');
      expect(mock.register).toHaveBeenLastCalledWith(
        expect.objectContaining({ name: 'new-name' })
      );

      // Resume triggers running; completeTask network failure does NOT record completion.
      mock.claimTask.mockResolvedValueOnce(makeLease(makeTask({ id: 't-cf' }), 'tok-cf'));
      mock.completeTask.mockRejectedValueOnce(new TypeError('network down'));
      const node2 = new VolunteerNode({
        client: mock.client,
        useWakeLock: false,
        externalEvents: true,
        maxMissedHeartbeats: 1,
        probeFn: async () => makeCapabilities(),
        registry: new ExecutorRegistry().register({
          kind: 'builtin-demo',
          execute: async () => 'done'
        })
      });
      await node2.subscribe();
      await flushMicrotasks();
      expect(node2.getSnapshot().telemetry.completed).toBe(0);
      expect(node2.getState()).toBe('reconnecting');

      await node.stopNow();
      await node2.stopNow();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('guards in-flight heartbeat and ignores stale out-of-order saveCheckpoint responses', async () => {
    const hbDeferred = createDeferred<HeartbeatResponse>();
    const cp1Deferred = createDeferred<SaveCheckpointResponse>();
    const task = makeTask({ id: 't-seq', timeoutMs: 30_000 });
    const mock = createMockClient([makeLease(task, 'tok-seq'), null]);
    mock.heartbeat.mockReturnValueOnce(hbDeferred.promise);
    mock.saveCheckpoint
      .mockImplementationOnce(() => cp1Deferred.promise)
      .mockImplementationOnce(async (taskId: string, sub: TaskCheckpointSubmission) => ({
        task: makeTask({ id: taskId, progress: sub.progress }),
        checkpoint: {
          taskId,
          jobId: 'j-1',
          seq: 5,
          progress: 0.8,
          state: { s: 5 },
          savedAt: 20_000,
          workerId: 'w-1'
        }
      }));

    let seenCheckpointSeq: number | undefined;
    const node = new VolunteerNode({
      client: mock.client,
      useWakeLock: false,
      busyHeartbeatMs: 500,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async (ctx) => {
          const p1 = ctx.saveCheckpoint?.({ s: 1 }, { progress: 0.2, unitsDone: 2, unitsTotal: 10 });
          const p2 = ctx.saveCheckpoint?.({ s: 5 }, { progress: 0.8, unitsDone: 8, unitsTotal: 10 });
          await p2;
          cp1Deferred.resolve({
            task: makeTask({ id: 't-seq', progress: 0.2 }),
            checkpoint: {
              taskId: 't-seq',
              jobId: 'j-1',
              seq: 1,
              progress: 0.2,
              state: { s: 1 },
              savedAt: 10_000,
              workerId: 'w-1'
            }
          });
          await p1;
          seenCheckpointSeq = ctx.task.checkpoint?.seq;
          return 'ok';
        }
      })
    });

    await node.subscribe();
    await flushMicrotasks();
    expect(seenCheckpointSeq).toBe(5);
    expect(node.getSnapshot().lastGoal?.progress).toBe(0.8);

    // Stop node while heartbeat is in flight -> resolving heartbeat must not restore worker.
    const node2 = new VolunteerNode({
      client: mock.client,
      useWakeLock: false,
      heartbeatIntervalMs: 100,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry()
    });
    await node2.subscribe();
    await vi.advanceTimersByTimeAsync(100);
    await node2.stopNow();
    expect(node2.getWorker()).toBeNull();
    hbDeferred.resolve({ worker: makeWorker('stale-w'), rttMs: 5 });
    await flushMicrotasks();
    expect(node2.getWorker()).toBeNull();

    await node.drainAndStop();
  });

  it('reacts immediately to browser offline/online window events', async () => {
    const listeners = new Map<string, () => void>();
    const fakeWindow = {
      addEventListener: vi.fn((type: string, fn: () => void) => {
        listeners.set(type, fn);
      }),
      removeEventListener: vi.fn((type: string) => {
        listeners.delete(type);
      })
    };
    vi.stubGlobal('window', fakeWindow);

    try {
      const task = makeTask({ id: 't-net', timeoutMs: 60_000 });
      const mock = createMockClient([makeLease(task), null]);
      let signal: AbortSignal | undefined;

      const node = new VolunteerNode({
        client: mock.client,
        registry: new ExecutorRegistry().register({
          kind: 'builtin-demo',
          execute: async (ctx) => {
            signal = ctx.signal;
            return new Promise(() => {});
          }
        }),
        useWakeLock: false,
        reconnectBaseMs: 10_000,
        probeFn: async () => makeCapabilities()
      });

      await node.subscribe();
      await flushMicrotasks();
      expect(listeners.has('offline')).toBe(true);
      expect(listeners.has('online')).toBe(true);

      // Browser goes offline -> immediate abort & reconnecting state.
      listeners.get('offline')!();
      expect(signal?.aborted).toBe(true);
      expect(node.getState()).toBe('reconnecting');
      expect(mock.failTask).not.toHaveBeenCalled();

      // Browser comes back online -> retries pingHealth immediately without waiting 10s.
      listeners.get('online')!();
      await flushMicrotasks();
      expect(mock.pingHealth).toHaveBeenCalledTimes(1);
      expect(mock.register).toHaveBeenCalledTimes(2);
      expect(node.getState()).toBe('running');
      expect(mock.claimTask).toHaveBeenNthCalledWith(2, 'w-1', {
        preferredTaskId: 't-net'
      });

      await node.stopNow();
      expect(listeners.has('offline')).toBe(false);
      expect(listeners.has('online')).toBe(false);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('aborts lane.abortController on timeout so timed-out executors cancel ctx calls', async () => {
    const task = makeTask({ id: 't-to-abort', key: 'slow', timeoutMs: 500 });
    const mock = createMockClient([makeLease(task, 'tok-to-abort'), null]);
    const cache = {
      getOrFetch: vi.fn(async (_asset: unknown, opts?: { signal?: AbortSignal }) => {
        return opts?.signal?.aborted ?? false;
      })
    };
    let savedAfterTimeout = false;
    let fetchSawAbort = false;
    let laneAbortReason: unknown;

    const node = new VolunteerNode({
      client: mock.client,
      cache: cache as unknown as never,
      useWakeLock: false,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async (ctx) => {
          return new Promise(() => {
            setTimeout(() => {
              // Simulate an uncooperative executor still touching outer ctx after timeout.
              ctx.reportProgress(0.99, 'late');
              ctx.reportGoal?.({ progress: 0.99, message: 'late-goal' });
              void ctx.saveCheckpoint?.({ late: true });
              void ctx.fetchAsset({ id: 'a', url: 'https://example.com/a.bin' }).then((v) => {
                fetchSawAbort = Boolean(v);
              });
              savedAfterTimeout = ctx.task.progress === 0.99;
              laneAbortReason = ctx.signal.reason;
            }, 600);
          });
        }
      })
    });

    await node.subscribe();
    await flushMicrotasks();

    await vi.advanceTimersByTimeAsync(500);
    await flushMicrotasks();
    expect(mock.failTask).toHaveBeenCalledTimes(1);

    await vi.advanceTimersByTimeAsync(150);
    await flushMicrotasks();
    expect(savedAfterTimeout).toBe(false);
    expect(mock.saveCheckpoint).not.toHaveBeenCalled();
    expect(fetchSawAbort).toBe(true);
    expect(laneAbortReason).toBeInstanceOf(TaskTimeoutError);

    await node.stopNow();
  });

  it('guards performSubscribe with subscribeEpoch across wakeLock and respects pausedIntent', async () => {
    const wlDeferred = createDeferred<boolean>();
    const mock1 = createMockClient([]);
    const wakeLock1 = {
      active: false,
      enable: vi.fn(() => wlDeferred.promise),
      disable: vi.fn(async () => {}),
      isActive: () => false
    };

    const node1 = new VolunteerNode({
      client: mock1.client,
      wakeLock: wakeLock1 as unknown as never,
      useWakeLock: true,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry()
    });

    const subP = node1.subscribe();
    await flushMicrotasks();
    await node1.drainAndStop();
    expect(node1.getState()).toBe('idle');

    wlDeferred.resolve(true);
    await subP;
    expect(node1.getState()).toBe('idle');
    expect(node1.getWorker()).toBeNull();
    expect(mock1.setOffline).toHaveBeenCalledWith('w-1');
    expect(wakeLock1.disable).toHaveBeenCalled();

    // Respect pausedIntent set during performSubscribe.
    const regDeferred = createDeferred<WorkerRecord>();
    const mock2 = createMockClient([]);
    mock2.register.mockReturnValueOnce(regDeferred.promise);
    const node2 = new VolunteerNode({
      client: mock2.client,
      useWakeLock: false,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry()
    });

    const subP2 = node2.subscribe();
    await flushMicrotasks();
    node2.pause();
    expect(node2.getState()).toBe('paused');

    regDeferred.resolve(makeWorker('w-paused'));
    await subP2;
    await flushMicrotasks();
    expect(node2.getState()).toBe('paused');
    expect(mock2.claimTask).not.toHaveBeenCalled();

    await node2.stopNow();
  });

  it('single-flights finalizeShutdown, sets disconnected on drainingDisconnect, and awaits lane exit', async () => {
    const completeDeferred = createDeferred<TaskRecord>();
    const task = makeTask({ id: 't-dd', timeoutMs: 60_000 });
    const mock = createMockClient([makeLease(task, 'tok-dd'), null]);
    mock.completeTask.mockReturnValueOnce(completeDeferred.promise);
    const releaseLeaseTracking = vi.fn();
    (mock.client as unknown as { releaseLeaseTracking: typeof releaseLeaseTracking }).releaseLeaseTracking =
      releaseLeaseTracking;

    const listeners = new Map<string, () => void>();
    vi.stubGlobal('window', {
      addEventListener: vi.fn((type: string, fn: () => void) => listeners.set(type, fn)),
      removeEventListener: vi.fn((type: string) => listeners.delete(type))
    });

    try {
      const node = new VolunteerNode({
        client: mock.client,
        useWakeLock: false,
        probeFn: async () => makeCapabilities(),
        registry: new ExecutorRegistry().register({
          kind: 'builtin-demo',
          execute: async () => 'computed'
        })
      });

      await node.subscribe();
      await flushMicrotasks();

      let drainResolved = false;
      const drainP = node.drainAndStop().then(() => {
        drainResolved = true;
      });
      listeners.get('offline')!();
      expect(node.getSnapshot().connectionState).toBe('disconnected');

      // Concurrent stopNow joins single-flight shutdown and waits for lane.done (completeTask) to settle.
      const stopP = node.stopNow();
      await flushMicrotasks();
      expect(drainResolved).toBe(false);

      completeDeferred.resolve(makeTask({ id: 't-dd', status: 'completed' }));
      await Promise.all([drainP, stopP]);
      expect(drainResolved).toBe(true);
      expect(node.getState()).toBe('idle');
      expect(node.getSnapshot().connectionState).toBe('disconnected');
      expect(mock.setOffline).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('uses claimLoopSeq guard and releases lease tracking when reconnecting mid-claim', async () => {
    const claimDeferred = createDeferred<LeaseGrant | null>();
    const mock = createMockClient([() => claimDeferred.promise, null]);
    const releaseLeaseTracking = vi.fn();
    (mock.client as unknown as { releaseLeaseTracking: typeof releaseLeaseTracking }).releaseLeaseTracking =
      releaseLeaseTracking;

    const listeners = new Map<string, () => void>();
    vi.stubGlobal('window', {
      addEventListener: vi.fn((type: string, fn: () => void) => listeners.set(type, fn)),
      removeEventListener: vi.fn((type: string) => listeners.delete(type))
    });

    try {
      const node = new VolunteerNode({
        client: mock.client,
        useWakeLock: false,
        reconnectBaseMs: 10_000,
        probeFn: async () => makeCapabilities(),
        registry: new ExecutorRegistry().register({
          kind: 'builtin-demo',
          execute: async () => 'ok'
        })
      });

      await node.subscribe();
      await flushMicrotasks();

      listeners.get('offline')!();
      expect(node.getState()).toBe('reconnecting');

      // Resolving stale in-flight claim while reconnecting records preferredResumeTaskId & releases tracking.
      const lateTask = makeTask({ id: 't-mid-claim' });
      claimDeferred.resolve(makeLease(lateTask, 'tok-mid-claim'));
      await flushMicrotasks();
      expect(releaseLeaseTracking).toHaveBeenCalledWith('tok-mid-claim');

      // Calling setTags while reconnecting must NOT send a heartbeat.
      mock.heartbeat.mockClear();
      node.setTags(['tag-offline']);
      await flushMicrotasks();
      expect(mock.heartbeat).not.toHaveBeenCalled();

      await node.stopNow();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('skips removed lanes and aborts lanes when heartbeat omits leaseExpiresAt', async () => {
    const t1 = makeTask({ id: 't-h1', key: 'h1', timeoutMs: 30_000 });
    const t2 = makeTask({ id: 't-h2', key: 'h2', timeoutMs: 30_000 });
    const d1 = createDeferred<string>();
    const d2 = createDeferred<string>();
    let sig1: AbortSignal | undefined;
    let sig2: AbortSignal | undefined;

    const mock = createMockClient([makeLease(t1, 'tok-h1'), makeLease(t2, 'tok-h2'), null]);
    const releaseLeaseTracking = vi.fn();
    (mock.client as unknown as { releaseLeaseTracking: typeof releaseLeaseTracking }).releaseLeaseTracking =
      releaseLeaseTracking;

    mock.heartbeat.mockImplementationOnce(async () => {
      // Complete lane 2 while lane 1's heartbeat is in flight.
      d2.resolve('fast-done');
      await flushMicrotasks();
      // Server omits leaseExpiresAt for lane 1 -> lease no longer recognized.
      return { worker: makeWorker('w-1'), rttMs: 10 };
    });

    const node = new VolunteerNode({
      client: mock.client,
      maxConcurrency: 2,
      useWakeLock: false,
      busyHeartbeatMs: 500,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async (ctx) => {
          if (ctx.task.id === 't-h1') {
            sig1 = ctx.signal;
            return d1.promise;
          }
          sig2 = ctx.signal;
          return d2.promise;
        }
      })
    });

    await node.subscribe();
    await flushMicrotasks();

    await vi.advanceTimersByTimeAsync(500);
    await flushMicrotasks();

    // Only lane 1 received a heartbeat; lane 2 exited before the loop reached it.
    expect(mock.heartbeat).toHaveBeenCalledTimes(1);
    expect(mock.heartbeat).toHaveBeenCalledWith(
      'w-1',
      expect.objectContaining({ leaseToken: 'tok-h1' })
    );
    expect(sig1?.aborted).toBe(true);
    expect(sig2?.aborted).toBe(false);
    expect(mock.completeTask).toHaveBeenCalledWith(
      expect.objectContaining({ leaseToken: 'tok-h2', result: 'fast-done' }),
      't-h2'
    );
    expect(releaseLeaseTracking).toHaveBeenCalledWith('tok-h1');
    expect(mock.failTask).not.toHaveBeenCalled();

    d1.resolve('ignored');
    await flushMicrotasks();
    await node.stopNow();
  });

  it('handles worker.reload SSE events only for broadcast or matching workerId', async () => {
    const mock = createMockClient([]);
    const onReloadRequest = vi.fn();

    const node = new VolunteerNode({
      client: mock.client,
      registry: new ExecutorRegistry(),
      useWakeLock: false,
      onReloadRequest,
      probeFn: async () => makeCapabilities()
    });

    await node.subscribe();
    await flushMicrotasks();

    // Non-matching workerId is ignored.
    mock.emitEvent({
      type: 'worker.reload',
      timestamp: Date.now(),
      data: { workerId: 'w-other', reason: 'update', buildVersion: '2.0.0' }
    });
    expect(onReloadRequest).not.toHaveBeenCalled();

    // Matching workerId triggers callback and activity log.
    mock.emitEvent({
      type: 'worker.reload',
      timestamp: Date.now(),
      data: { workerId: 'w-1', reason: 'hotfix', buildVersion: '2.0.1' }
    });
    expect(onReloadRequest).toHaveBeenCalledTimes(1);
    expect(onReloadRequest).toHaveBeenCalledWith({
      workerId: 'w-1',
      reason: 'hotfix',
      buildVersion: '2.0.1'
    });
    expect(
      node.getActivity().some((a) => a.message.includes('Reload requested') && a.message.includes('hotfix'))
    ).toBe(true);

    // Broadcast (no workerId) triggers callback.
    mock.emitEvent({
      type: 'worker.reload',
      timestamp: Date.now(),
      data: { reason: 'rollout' }
    });
    expect(onReloadRequest).toHaveBeenCalledTimes(2);
    expect(onReloadRequest).toHaveBeenLastCalledWith({ reason: 'rollout' });

    await node.stopNow();
  });

  it('queues follow-up reconnect when resume() is called during in-flight reconnect and re-acquires wakeLock', async () => {
    const ping1 = createDeferred<HealthPingResponse>();
    const mock = createMockClient([]);
    const wakeLock = {
      active: false,
      enable: vi.fn(async function (this: { active: boolean }) {
        this.active = true;
        return true;
      }),
      disable: vi.fn(async function (this: { active: boolean }) {
        this.active = false;
      }),
      isActive: function () {
        return this.active;
      }
    };

    mock.pingHealth
      .mockReturnValueOnce(ping1.promise)
      .mockResolvedValueOnce({ ok: true, rttMs: 11 });

    const listeners = new Map<string, () => void>();
    vi.stubGlobal('window', {
      addEventListener: vi.fn((type: string, fn: () => void) => listeners.set(type, fn)),
      removeEventListener: vi.fn((type: string) => listeners.delete(type))
    });

    try {
      const node = new VolunteerNode({
        client: mock.client,
        wakeLock: wakeLock as unknown as never,
        useWakeLock: true,
        reconnectBaseMs: 60_000,
        reconnectMaxMs: 60_000,
        registry: new ExecutorRegistry(),
        probeFn: async () => makeCapabilities()
      });

      await node.subscribe();
      expect(wakeLock.enable).toHaveBeenCalledTimes(1);

      listeners.get('offline')!();
      expect(node.getState()).toBe('reconnecting');

      // Start first reconnect attempt (blocked on ping1).
      listeners.get('online')!();
      await flushMicrotasks();
      expect(mock.pingHealth).toHaveBeenCalledTimes(1);

      // Call resume() while reconnect is in flight.
      await node.resume();
      expect(mock.pingHealth).toHaveBeenCalledTimes(1);

      // First attempt fails -> queued follow-up runs immediately instead of waiting 60s.
      ping1.resolve({ ok: false, rttMs: 0 });
      await flushMicrotasks();

      expect(mock.pingHealth).toHaveBeenCalledTimes(2);
      expect(mock.register).toHaveBeenCalledTimes(2);
      expect(node.getState()).toBe('running');
      expect(wakeLock.enable).toHaveBeenCalledTimes(2);

      // Going offline and calling stopNow() must NOT send POST /offline.
      mock.setOffline.mockClear();
      listeners.get('offline')!();
      expect(node.getState()).toBe('reconnecting');
      await node.stopNow();
      expect(mock.setOffline).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('releases lease tracking on 5xx/network errors, stale claim loop, and accounts for checkpoint network failures', async () => {
    const task1 = makeTask({ id: 't-5xx', timeoutMs: 10_000 });
    const mock = createMockClient([makeLease(task1, 'tok-5xx'), null]);
    const releaseLeaseTracking = vi.fn();
    (mock.client as unknown as { releaseLeaseTracking: typeof releaseLeaseTracking }).releaseLeaseTracking =
      releaseLeaseTracking;

    mock.completeTask.mockRejectedValueOnce(new GridClientError('Server error', 500));

    const node = new VolunteerNode({
      client: mock.client,
      useWakeLock: false,
      maxMissedHeartbeats: 2,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async () => 'done'
      })
    });

    await node.subscribe();
    await flushMicrotasks();
    expect(releaseLeaseTracking).toHaveBeenCalledWith('tok-5xx');
    expect(node.getState()).toBe('running');

    // Checkpoint 4xx does NOT trigger network failure accounting; 5xx DOES.
    const taskCp = makeTask({ id: 't-cp-err', timeoutMs: 10_000 });
    mock.claimTask.mockResolvedValueOnce(makeLease(taskCp, 'tok-cp-err'));
    mock.saveCheckpoint
      .mockRejectedValueOnce(new GridClientError('Conflict', 409))
      .mockRejectedValueOnce(new GridClientError('Bad gateway', 502));

    const cpNode = new VolunteerNode({
      client: mock.client,
      useWakeLock: false,
      maxMissedHeartbeats: 1,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async (ctx) => {
          await expect(ctx.saveCheckpoint?.({ step: 1 })).rejects.toThrow('Conflict');
          expect(cpNode.getState()).toBe('running');
          await expect(ctx.saveCheckpoint?.({ step: 2 })).rejects.toThrow('Bad gateway');
          return 'should-not-finish';
        }
      })
    });
    await cpNode.subscribe();
    await flushMicrotasks();
    expect(cpNode.getState()).toBe('reconnecting');
    expect(releaseLeaseTracking).toHaveBeenCalledWith('tok-cp-err');

    // Stale claim resolving while paused calls safeFailTask AND releaseLeaseTracking.
    const staleClaimDeferred = createDeferred<LeaseGrant | null>();
    const mockStale = createMockClient([() => staleClaimDeferred.promise, null]);
    const releaseStale = vi.fn();
    (mockStale.client as unknown as { releaseLeaseTracking: typeof releaseStale }).releaseLeaseTracking =
      releaseStale;
    mockStale.failTask.mockRejectedValueOnce(new GridClientError('Oops', 503));

    const staleNode = new VolunteerNode({
      client: mockStale.client,
      useWakeLock: false,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry()
    });
    await staleNode.subscribe();
    await flushMicrotasks();
    staleNode.pause();
    staleClaimDeferred.resolve(makeLease(makeTask({ id: 't-stale' }), 'tok-stale'));
    await flushMicrotasks();
    expect(mockStale.failTask).toHaveBeenCalledWith(
      expect.objectContaining({ leaseToken: 'tok-stale', retryable: true }),
      't-stale'
    );
    expect(releaseStale).toHaveBeenCalledWith('tok-stale');

    await node.stopNow();
    await cpNode.stopNow();
    await staleNode.stopNow();
  });

  it('calls wakeLock.enable() synchronously in subscribe(), exposes wakeLock state, and forwards onWakeLockChange', async () => {
    const probeDeferred = createDeferred<DeviceCapabilities>();
    const onWakeLockChange = vi.fn();
    let listener: ((s: { active: boolean; needsGesture: boolean }) => void) | null = null;
    const wakeLock = {
      active: false,
      needsGesture: false,
      enable: vi.fn(async function (this: { active: boolean; needsGesture: boolean }) {
        this.active = false;
        this.needsGesture = true;
        listener?.({ active: false, needsGesture: true });
        return false;
      }),
      disable: vi.fn(async function (this: { active: boolean; needsGesture: boolean }) {
        this.active = false;
        this.needsGesture = false;
        listener?.({ active: false, needsGesture: false });
      }),
      isActive: function () {
        return this.active;
      },
      getState: function () {
        return { active: this.active, needsGesture: this.needsGesture };
      },
      onStateChange: (cb: (s: { active: boolean; needsGesture: boolean }) => void) => {
        listener = cb;
        return () => {
          listener = null;
        };
      }
    };

    const mock = createMockClient([]);
    const node = new VolunteerNode({
      client: mock.client,
      wakeLock: wakeLock as unknown as never,
      useWakeLock: true,
      onWakeLockChange,
      probeFn: () => probeDeferred.promise,
      registry: new ExecutorRegistry()
    });

    const subP = node.subscribe();
    // MUST have fired synchronously before probeDeferred resolved.
    expect(wakeLock.enable).toHaveBeenCalledTimes(1);
    expect(node.getWakeLockState()).toEqual({ active: false, needsGesture: true });
    expect(onWakeLockChange).toHaveBeenCalledWith({ active: false, needsGesture: true });

    probeDeferred.resolve(makeCapabilities());
    await subP;
    expect(node.getState()).toBe('running');

    await node.stopNow();
    expect(node.getWakeLockState()).toEqual({ active: false, needsGesture: false });
  });

  it('calls wakeLock.enable({ fromGesture: true }) synchronously in resume() before getBattery resolves and disables on low battery', async () => {
    const resumeBatteryDeferred = createDeferred<{
      batteryLevel: number;
      batteryCharging: boolean;
    }>();
    const getBatteryFn = vi.fn(async () => ({
      batteryLevel: 0.9,
      batteryCharging: true
    }));

    const wakeLock = {
      active: false,
      enable: vi.fn(async function (this: { active: boolean }) {
        this.active = true;
        return true;
      }),
      disable: vi.fn(async function (this: { active: boolean }) {
        this.active = false;
      }),
      isActive: function () {
        return this.active;
      }
    };

    const mock = createMockClient([]);
    const node = new VolunteerNode({
      client: mock.client,
      wakeLock: wakeLock as unknown as never,
      useWakeLock: true,
      getBattery: getBatteryFn,
      probeFn: async () => makeCapabilities({ platform: 'ios' }),
      registry: new ExecutorRegistry()
    });

    await node.subscribe();
    expect(wakeLock.enable).toHaveBeenCalledTimes(1);

    node.pause();
    expect(node.getState()).toBe('paused');
    wakeLock.enable.mockClear();
    wakeLock.disable.mockClear();

    const callsBeforeResume = getBatteryFn.mock.calls.length;
    getBatteryFn.mockReturnValueOnce(resumeBatteryDeferred.promise);
    const resumePromise = node.resume();
    // MUST fire synchronously BEFORE getBattery() resolves to keep Safari user gesture.
    expect(wakeLock.enable).toHaveBeenCalledTimes(1);
    expect(wakeLock.enable).toHaveBeenCalledWith({ fromGesture: true });

    resumeBatteryDeferred.resolve({
      batteryLevel: 0.05,
      batteryCharging: false
    });
    await resumePromise;
    expect(getBatteryFn).toHaveBeenCalledTimes(callsBeforeResume + 1);
    expect(node.getState()).toBe('paused');
    expect(wakeLock.disable).toHaveBeenCalledTimes(1);

    await node.stopNow();
  });

  it('keeps pause() a no-op during draining, rejects subscribe() during draining, and guards reconnecting subscribe()', async () => {
    const taskDeferred = createDeferred<string>();
    const task = makeTask({ id: 't-drain-guard', key: 'drain-guard', timeoutMs: 30_000 });
    const mock = createMockClient([makeLease(task, 'tok-dg'), null]);

    const node = new VolunteerNode({
      client: mock.client,
      useWakeLock: false,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: () => taskDeferred.promise
      })
    });

    await node.subscribe();
    await flushMicrotasks();
    expect(node.getActiveTasks()).toHaveLength(1);

    const drainP = node.drainAndStop();
    expect(node.getState()).toBe('draining');

    // pause() must be a no-op while draining.
    node.pause();
    expect(node.getState()).toBe('draining');

    // subscribe() must refuse cleanly while draining without deadlocking.
    await expect(node.subscribe()).rejects.toThrow(/draining/i);
    expect(node.getState()).toBe('draining');

    taskDeferred.resolve('done');
    await drainP;
    expect(node.getState()).toBe('idle');
    expect(mock.setOffline).toHaveBeenCalledWith('w-1');

    // subscribe() while reconnecting cancels reconnect and prevents stale attemptReconnect()
    // from calling setOffline() on the newly live worker sharing the same workerId.
    const regDeferred = createDeferred<WorkerRecord>();
    const mockReconn = createMockClient([]);
    const listeners = new Map<string, () => void>();
    vi.stubGlobal('window', {
      addEventListener: vi.fn((type: string, fn: () => void) => listeners.set(type, fn)),
      removeEventListener: vi.fn((type: string) => listeners.delete(type))
    });

    try {
      const node2 = new VolunteerNode({
        client: mockReconn.client,
        useWakeLock: false,
        workerId: 'w-shared',
        reconnectBaseMs: 60_000,
        reconnectMaxMs: 60_000,
        probeFn: async () => makeCapabilities(),
        registry: new ExecutorRegistry()
      });

      await node2.subscribe();
      expect(node2.getWorker()?.id).toBe('w-shared');

      listeners.get('offline')!();
      expect(node2.getState()).toBe('reconnecting');

      // Start reconnect registration and stall it.
      mockReconn.register.mockReturnValueOnce(regDeferred.promise);
      listeners.get('online')!();
      await flushMicrotasks();
      expect(mockReconn.register).toHaveBeenCalledTimes(2);

      // Fresh subscribe() supersedes the in-flight reconnect with same workerId.
      mockReconn.register.mockResolvedValueOnce(makeWorker('w-shared'));
      mockReconn.setOffline.mockClear();
      await node2.subscribe();
      expect(node2.getState()).toBe('running');
      expect(node2.getWorker()?.id).toBe('w-shared');

      // Stale reconnect register resolves; MUST NOT call setOffline('w-shared')!
      regDeferred.resolve(makeWorker('w-shared'));
      await flushMicrotasks();
      expect(mockReconn.setOffline).not.toHaveBeenCalled();

      await node2.stopNow();
      expect(mockReconn.setOffline).toHaveBeenCalledWith('w-shared');
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('transitions to running when pause() then resume() are called during subscribing', async () => {
    const regDeferred = createDeferred<WorkerRecord>();
    const mock = createMockClient([]);
    mock.register.mockReturnValueOnce(regDeferred.promise);

    const node = new VolunteerNode({
      client: mock.client,
      useWakeLock: false,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry()
    });

    const subP = node.subscribe();
    await flushMicrotasks();
    expect(node.getState()).toBe('subscribing');

    node.pause();
    expect(node.getState()).toBe('paused');

    const resumeP = node.resume();
    regDeferred.resolve(makeWorker('w-sub-resumed'));
    await Promise.all([subP, resumeP]);
    await flushMicrotasks();

    expect(node.getState()).toBe('running');
    expect(node.getWorker()?.id).toBe('w-sub-resumed');
    expect(mock.claimTask).toHaveBeenCalled();

    await node.stopNow();
  });

  it('isolates per-lane heartbeat errors so a 4xx on lane 0 does not starve lane 1', async () => {
    const t1 = makeTask({ id: 't-iso-1', key: 'iso-1', timeoutMs: 30_000 });
    const t2 = makeTask({ id: 't-iso-2', key: 'iso-2', timeoutMs: 30_000 });
    const d1 = createDeferred<string>();
    const d2 = createDeferred<string>();

    const mock = createMockClient([makeLease(t1, 'tok-iso-1'), makeLease(t2, 'tok-iso-2'), null]);
    const hbTokens: string[] = [];
    mock.heartbeat.mockImplementation(async (_workerId: string, body?: HeartbeatBody) => {
      if (body?.leaseToken) {
        hbTokens.push(body.leaseToken);
      }
      if (body?.leaseToken === 'tok-iso-1') {
        throw new GridClientError('Conflict on lane 0', 409);
      }
      return { worker: makeWorker('w-1'), leaseExpiresAt: 99_999, rttMs: 12 };
    });

    const node = new VolunteerNode({
      client: mock.client,
      maxConcurrency: 2,
      useWakeLock: false,
      busyHeartbeatMs: 500,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async (ctx) => (ctx.task.id === 't-iso-1' ? d1.promise : d2.promise)
      })
    });

    await node.subscribe();
    await flushMicrotasks();
    expect(node.getActiveTasks()).toHaveLength(2);

    await vi.advanceTimersByTimeAsync(500);
    await flushMicrotasks();

    expect(hbTokens).toEqual(['tok-iso-1', 'tok-iso-2']);
    expect(node.getState()).toBe('running');

    d1.resolve('r1');
    d2.resolve('r2');
    await flushMicrotasks();
    await node.stopNow();
  });

  it('does not delete a re-claimed activeLanes entry when an unwinding lane finishes', async () => {
    const failDeferred = createDeferred<TaskRecord>();
    const lane2Deferred = createDeferred<string>();
    const task1 = makeTask({ id: 't-reclaim', key: 'reclaim', timeoutMs: 30_000 });
    const task2 = makeTask({ id: 't-reclaim', key: 'reclaim', timeoutMs: 30_000 });
    const mock = createMockClient([
      makeLease(task1, 'tok-old'),
      null,
      makeLease(task2, 'tok-new'),
      null
    ]);

    let execCall = 0;
    const listeners = new Map<string, () => void>();
    vi.stubGlobal('window', {
      addEventListener: vi.fn((type: string, fn: () => void) => listeners.set(type, fn)),
      removeEventListener: vi.fn((type: string) => listeners.delete(type))
    });

    try {
      mock.failTask.mockReturnValueOnce(failDeferred.promise);

      const node = new VolunteerNode({
        client: mock.client,
        maxConcurrency: 2,
        useWakeLock: false,
        reconnectBaseMs: 60_000,
        reconnectMaxMs: 60_000,
        probeFn: async () => makeCapabilities(),
        registry: new ExecutorRegistry().register({
          kind: 'builtin-demo',
          execute: async () => {
            execCall += 1;
            if (execCall === 1) {
              throw new Error('lane-1 boom');
            }
            return lane2Deferred.promise;
          }
        })
      });

      await node.subscribe();
      await flushMicrotasks();
      expect(mock.failTask).toHaveBeenCalledTimes(1);
      expect(node.getActiveTasks()).toHaveLength(1);

      // Disconnect and reconnect while lane 1 is still unwinding inside safeFailTask.
      listeners.get('offline')!();
      expect(node.getState()).toBe('reconnecting');

      listeners.get('online')!();
      await flushMicrotasks();
      expect(node.getState()).toBe('running');
      expect(execCall).toBe(2);
      expect(node.getActiveTasks()).toHaveLength(1);

      // Now let lane 1's finally block run; it MUST NOT delete lane 2 from activeLanes.
      failDeferred.resolve(makeTask({ id: 't-reclaim', status: 'failed' }));
      await flushMicrotasks();
      expect(node.getActiveTasks()).toHaveLength(1);
      expect(node.getActiveTasks()[0]?.id).toBe('t-reclaim');

      lane2Deferred.resolve('reclaimed-ok');
      await flushMicrotasks();
      expect(mock.completeTask).toHaveBeenCalledWith(
        expect.objectContaining({ leaseToken: 'tok-new', result: 'reclaimed-ok' }),
        't-reclaim'
      );
      expect(node.getActiveTasks()).toHaveLength(0);

      await node.stopNow();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('skips aborted lanes in sendHeartbeat() and stops remaining heartbeats on drainingDisconnect', async () => {
    const t1 = makeTask({ id: 't-hb-1', key: 'hb-1', timeoutMs: 30_000 });
    const t2 = makeTask({ id: 't-hb-2', key: 'hb-2', timeoutMs: 30_000 });
    const d1 = createDeferred<string>();
    const fail2Deferred = createDeferred<TaskRecord>();
    const hb1Deferred = createDeferred<HeartbeatResponse>();

    const mock = createMockClient([makeLease(t1, 'tok-hb-1'), makeLease(t2, 'tok-hb-2'), null]);
    mock.failTask.mockReturnValueOnce(fail2Deferred.promise);

    const hbTokens: string[] = [];
    mock.heartbeat.mockImplementation(async (_workerId: string, body?: HeartbeatBody) => {
      if (body?.leaseToken) {
        hbTokens.push(body.leaseToken);
      }
      if (body?.leaseToken === 'tok-hb-1') {
        return hb1Deferred.promise;
      }
      return { worker: makeWorker('w-1'), leaseExpiresAt: 99_999, rttMs: 10 };
    });

    const node = new VolunteerNode({
      client: mock.client,
      maxConcurrency: 2,
      useWakeLock: false,
      busyHeartbeatMs: 500,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async (ctx) => {
          if (ctx.task.id === 't-hb-2') {
            throw new Error('lane-2 waiting in failTask');
          }
          return d1.promise;
        }
      })
    });

    await node.subscribe();
    await flushMicrotasks();
    expect(node.getActiveTasks()).toHaveLength(2);
    expect(mock.failTask).toHaveBeenCalledTimes(1);

    // Trigger heartbeat: lane 1 starts awaiting hb1Deferred.
    await vi.advanceTimersByTimeAsync(500);
    expect(hbTokens).toEqual(['tok-hb-1']);

    // Cancel lane 2 while it is still present in activeLanes (awaiting fail2Deferred).
    mock.emitEvent({
      type: 'task.cancelled',
      timestamp: Date.now(),
      data: { taskId: 't-hb-2', jobId: 'j-1' }
    });
    expect(node.getActiveTasks()).toHaveLength(2);

    // Finish lane 1's heartbeat; loop must skip aborted lane 2.
    hb1Deferred.resolve({ worker: makeWorker('w-1'), leaseExpiresAt: 99_999, rttMs: 10 });
    await flushMicrotasks();
    expect(hbTokens).toEqual(['tok-hb-1']);

    fail2Deferred.resolve(makeTask({ id: 't-hb-2', status: 'failed' }));
    d1.resolve('done');
    await flushMicrotasks();
    await node.stopNow();

    // Part 2: drainingDisconnect stops sendHeartbeat() from heartbeating remaining lanes.
    const td1 = makeTask({ id: 't-dd-1', key: 'dd-1', timeoutMs: 30_000 });
    const td2 = makeTask({ id: 't-dd-2', key: 'dd-2', timeoutMs: 30_000 });
    const mockDd = createMockClient([makeLease(td1, 'tok-dd-1'), makeLease(td2, 'tok-dd-2'), null]);
    const ddTokens: string[] = [];
    mockDd.heartbeat.mockImplementation(async (_workerId: string, body?: HeartbeatBody) => {
      if (body?.leaseToken) {
        ddTokens.push(body.leaseToken);
      }
      throw new GridClientError('coordinator down', 503);
    });

    const ddNode = new VolunteerNode({
      client: mockDd.client,
      maxConcurrency: 2,
      maxMissedHeartbeats: 1,
      useWakeLock: false,
      busyHeartbeatMs: 500,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: () => new Promise(() => {})
      })
    });

    await ddNode.subscribe();
    await flushMicrotasks();
    expect(ddNode.getActiveTasks()).toHaveLength(2);

    const drainP = ddNode.drainAndStop();
    expect(ddNode.getState()).toBe('draining');

    await vi.advanceTimersByTimeAsync(500);
    await drainP;

    expect(ddTokens).toEqual(['tok-dd-1']);
    expect(ddNode.getState()).toBe('idle');
  });

  it('calls safeSetOffline for superseded register() when superseding subscribe() failed into error', async () => {
    const reg1Deferred = createDeferred<WorkerRecord>();
    const mock = createMockClient([]);
    mock.register
      .mockReturnValueOnce(reg1Deferred.promise)
      .mockRejectedValueOnce(new GridClientError('register failed', 500));

    const node = new VolunteerNode({
      client: mock.client,
      workerId: 'w-err',
      useWakeLock: false,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry()
    });

    const sub1 = node.subscribe();
    await flushMicrotasks();
    expect(node.getState()).toBe('subscribing');

    // Stop and restart cleanly so sub2 supersedes sub1 with stopRequested === false.
    await node.stopNow();
    expect(node.getState()).toBe('idle');

    await expect(node.subscribe()).rejects.toThrow(/register failed/i);
    expect(node.getState()).toBe('error');

    // Stale sub1 register resolves while state is 'error'; must NOT skip setOffline('w-err').
    reg1Deferred.resolve(makeWorker('w-err'));
    await sub1;
    await flushMicrotasks();
    expect(mock.setOffline).toHaveBeenCalledWith('w-err');
  });

  it('resolves subscribe() immediately into running even if wakeLock.enable() never settles', async () => {
    const mock = createMockClient([]);
    const wakeLock = {
      enable: vi.fn(() => new Promise<boolean>(() => {})),
      disable: vi.fn(async () => {}),
      isActive: () => false
    };

    const node = new VolunteerNode({
      client: mock.client,
      wakeLock: wakeLock as unknown as never,
      useWakeLock: true,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry()
    });

    const subPromise = node.subscribe();
    // Must still start wakeLock.enable() synchronously to preserve user gesture.
    expect(wakeLock.enable).toHaveBeenCalledTimes(1);

    const worker = await subPromise;
    await flushMicrotasks();
    expect(worker.id).toBe('w-1');
    expect(node.getState()).toBe('running');
    expect(mock.claimTask).toHaveBeenCalled();

    await node.stopNow();
    expect(wakeLock.disable).toHaveBeenCalledTimes(1);
  });
});

describe('GridClient new resilience endpoints', () => {
  it('supports pingHealth, claimTask opts, heartbeat telemetry/goal + RTT, and saveCheckpoint', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(1_000);
    const worker = makeWorker('w-2');
    const task = makeTask({ id: 't-9' });
    const checkpoint: TaskCheckpoint = {
      taskId: 't-9',
      jobId: 'j-1',
      seq: 2,
      progress: 0.5,
      state: { idx: 5 },
      savedAt: 1_050,
      workerId: 'w-2'
    };
    const seen: Array<{ url: string; method: string; body: unknown }> = [];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = init?.method ?? 'GET';
      const body = init?.body ? JSON.parse(String(init.body)) : undefined;
      seen.push({ url, method, body });

      if (url.endsWith('/api/health')) {
        vi.setSystemTime(1_025);
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (url.endsWith('/api/workers/w-2/claim')) {
        return new Response(JSON.stringify({ lease: makeLease(task, 'tok-9') }), { status: 200 });
      }
      if (url.endsWith('/api/workers/w-2/heartbeat')) {
        vi.setSystemTime(1_045);
        return new Response(JSON.stringify({ ok: true, worker, leaseExpiresAt: 50_000 }), {
          status: 200
        });
      }
      if (url.endsWith('/api/tasks/t-9/checkpoint')) {
        return new Response(
          JSON.stringify({ ok: true, task, checkpoint, leaseExpiresAt: 60_000 }),
          { status: 200 }
        );
      }
      return new Response('not found', { status: 404 });
    });

    const client = new GridClient('http://localhost:8765', {
      fetchImpl: fetchMock as unknown as typeof fetch
    });

    const health = await client.pingHealth();
    expect(health).toEqual({ ok: true, rttMs: 25 });

    await client.claimTask('w-2', { allowConcurrent: true, preferredTaskId: 't-prev' });
    expect(seen[1]?.body).toEqual({ allowConcurrent: true, preferredTaskId: 't-prev' });

    const telemetry: RunnerPerformanceTelemetry = {
      sampledAt: 1_025,
      activeLanes: 1,
      maxLanes: 2,
      tasksPerMin: 12,
      avgTaskMs: 120,
      networkRttMs: 25,
      connectionState: 'connected'
    };
    const goal: TaskGoalTelemetry = {
      progress: 0.5,
      unitsDone: 5,
      unitsTotal: 10,
      unitLabel: 'batches'
    };
    const hb = await client.heartbeat('w-2', {
      leaseToken: 'tok-9',
      progress: 0.5,
      telemetry,
      goal
    });
    expect(hb.rttMs).toBe(20);
    expect(seen[2]?.body).toMatchObject({ telemetry, goal });

    const cpRes = await client.saveCheckpoint('t-9', {
      workerId: 'w-2',
      leaseToken: 'tok-9',
      seq: 2,
      progress: 0.5,
      state: { idx: 5 }
    });
    expect(cpRes.checkpoint).toEqual(checkpoint);
    expect(cpRes.leaseExpiresAt).toBe(60_000);
    expect(seen[3]?.url).toBe('http://localhost:8765/api/tasks/t-9/checkpoint');

    // Non-ok and network-error pingHealth return ok: false and cancel body on non-2xx.
    const bodyCancel = vi.fn().mockResolvedValue(undefined);
    fetchMock.mockResolvedValueOnce({
      ok: false,
      status: 503,
      body: { cancel: bodyCancel }
    } as unknown as Response);
    expect((await client.pingHealth()).ok).toBe(false);
    expect(bodyCancel).toHaveBeenCalledTimes(1);
    fetchMock.mockRejectedValueOnce(new TypeError('offline'));
    expect((await client.pingHealth()).ok).toBe(false);

    vi.useRealTimers();
  });

  it('includes worker.reload in SSE_EVENT_TYPES, subscribes to it, and calls POST /api/workers/reload', async () => {
    expect(SSE_EVENT_TYPES).toContain('worker.reload');

    const listeners = new Map<string, (ev: Event) => void>();
    class MockEventSource {
      static CLOSED = 2;
      readyState = 1;
      onopen: (() => void) | null = null;
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: (() => void) | null = null;
      constructor(public url: string) {}
      addEventListener(type: string, cb: (ev: Event) => void) {
        listeners.set(type, cb);
      }
      close() {
        this.readyState = 2;
      }
    }

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      expect(String(input)).toBe('http://localhost:8765/api/workers/reload');
      expect(init?.method).toBe('POST');
      const body = init?.body ? JSON.parse(String(init.body)) : {};
      return new Response(
        JSON.stringify({
          ok: true,
          ...(body.workerId ? { workerId: body.workerId } : {}),
          ...(body.reason ? { reason: body.reason } : {}),
          buildVersion: '0.1.0-abc123',
          deliveredAt: 123_456
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    });

    const client = new GridClient('http://localhost:8765', {
      fetchImpl: fetchMock as unknown as typeof fetch,
      eventSourceImpl: MockEventSource as unknown as typeof EventSource
    });

    const received: GridEvent[] = [];
    const unsub = client.subscribeEvents((ev) => received.push(ev));
    expect(listeners.has('worker.reload')).toBe(true);

    listeners.get('worker.reload')?.({
      data: JSON.stringify({
        type: 'worker.reload',
        timestamp: 123_456,
        data: { workerId: 'w-9', reason: 'deploy', buildVersion: '0.1.0-abc123' }
      })
    } as MessageEvent);

    expect(received).toHaveLength(1);
    expect(received[0]).toEqual({
      type: 'worker.reload',
      timestamp: 123_456,
      data: { workerId: 'w-9', reason: 'deploy', buildVersion: '0.1.0-abc123' }
    });
    unsub();

    const reloadRes = await client.triggerReload({ workerId: 'w-9', reason: 'deploy' });
    expect(reloadRes).toEqual({
      ok: true,
      workerId: 'w-9',
      reason: 'deploy',
      buildVersion: '0.1.0-abc123',
      deliveredAt: 123_456
    });

    const broadcastRes = await client.triggerReload();
    expect(broadcastRes.ok).toBe(true);
    expect(JSON.parse(String(fetchMock.mock.calls[1]?.[1]?.body))).toEqual({});
  });

  it('serializes GPU tasks when gpuConcurrency is 1 while running CPU tasks concurrently', async () => {
    const gpu1 = makeTask({
      id: 't-gpu-1',
      key: 'gpu-1',
      executor: 'js-module',
      requirements: { tags: ['cuda', 'local-gpu'] }
    });
    const gpu2 = makeTask({
      id: 't-gpu-2',
      key: 'gpu-2',
      executor: 'js-module',
      requirements: { tags: ['vulkan'] }
    });
    const cpu1 = makeTask({
      id: 't-cpu-1',
      key: 'cpu-1',
      executor: 'js-module',
      requirements: { tags: ['cpu-pool'] }
    });

    const queue: TaskRecord[] = [gpu1, gpu2, cpu1];
    const deferredById = new Map<string, ReturnType<typeof createDeferred<string>>>([
      ['t-gpu-1', createDeferred<string>()],
      ['t-gpu-2', createDeferred<string>()],
      ['t-cpu-1', createDeferred<string>()]
    ]);
    const started: string[] = [];

    const mock = createMockClient([]);
    mock.claimTask.mockImplementation(async (_workerId, opts) => {
      const allowGpu = opts?.allowGpu !== false;
      const idx = queue.findIndex((t) => {
        const isGpu =
          t.executor === 'webgpu-compute' ||
          t.requirements?.webgpu === true ||
          (t.requirements?.tags ?? []).some((tag) =>
            ['cuda', 'local-gpu', 'vulkan', 'rocm', 'directml', 'nvidia', 'gpu'].includes(tag.toLowerCase())
          );
        return allowGpu || !isGpu;
      });
      if (idx === -1) {
        return null;
      }
      const [task] = queue.splice(idx, 1);
      return makeLease(task!, `tok-${task!.id}`);
    });

    const node = new VolunteerNode({
      client: mock.client,
      maxConcurrency: 3,
      gpuConcurrency: 1,
      useWakeLock: false,
      probeFn: async () => makeCapabilities({ tags: ['cuda', 'local-gpu', 'vulkan', 'cpu-pool'] }),
      registry: new ExecutorRegistry().register({
        kind: 'js-module',
        execute: async (ctx) => {
          started.push(ctx.task.id);
          return deferredById.get(ctx.task.id)!.promise;
        }
      })
    });

    await node.subscribe();
    await flushMicrotasks();

    // gpu1 and cpu1 should be running concurrently, while gpu2 remains queued!
    expect(started).toEqual(['t-gpu-1', 't-cpu-1']);
    expect(node.getSnapshot().gpuActiveCount).toBe(1);
    expect(node.getSnapshot().cpuActiveCount).toBe(1);
    expect(queue.map((t) => t.id)).toEqual(['t-gpu-2']);
    expect(mock.claimTask).toHaveBeenCalledWith(
      'w-1',
      expect.objectContaining({ allowConcurrent: true, allowGpu: false })
    );

    // Completing gpu1 frees the GPU lane and immediately pulls gpu2!
    deferredById.get('t-gpu-1')!.resolve('gpu1-done');
    await flushMicrotasks();

    expect(started).toEqual(['t-gpu-1', 't-cpu-1', 't-gpu-2']);
    expect(node.getSnapshot().gpuActiveCount).toBe(1);
    expect(node.getSnapshot().cpuActiveCount).toBe(1);

    deferredById.get('t-cpu-1')!.resolve('cpu1-done');
    deferredById.get('t-gpu-2')!.resolve('gpu2-done');
    await flushMicrotasks();

    expect(node.getActiveTasks()).toHaveLength(0);
    await node.stopNow();
  });
});

describe('iOS/iPadOS Safari Anti-Crash Memory & Asset Guard', () => {
  const originalNavigatorDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');

  afterEach(() => {
    if (originalNavigatorDescriptor) {
      Object.defineProperty(globalThis, 'navigator', originalNavigatorDescriptor);
    } else {
      delete (globalThis as Record<string, unknown>).navigator;
    }
  });

  it('rejects a 75 MB Content-Length asset in fetchAsset with IOS_MEMORY_BUDGET_EXCEEDED BEFORE reading body into memory', async () => {
    Object.defineProperty(globalThis, 'navigator', {
      value: {},
      configurable: true,
      writable: true
    });

    const SEVENTY_FIVE_MB = 75 * 1024 * 1024;
    const THIRTY_TWO_MB = 32 * 1024 * 1024;
    const bodyCancel = vi.fn().mockResolvedValue(undefined);
    const getReaderSpy = vi.fn();
    const arrayBufferSpy = vi.fn();

    const fetchMock = vi.fn(async () => {
      return {
        ok: true,
        status: 200,
        headers: new Headers({ 'content-length': String(SEVENTY_FIVE_MB) }),
        body: {
          cancel: bodyCancel,
          getReader: getReaderSpy
        },
        arrayBuffer: arrayBufferSpy
      } as unknown as Response;
    });

    const cache = new OpfsAssetCache({ fetchImpl: fetchMock as unknown as typeof fetch });
    const task = makeTask({
      id: 't-onnx-75mb',
      key: 'onnx-75mb',
      assets: [{ id: 'mono-onnx', url: 'https://example.com/model_75mb.onnx' }]
    });
    const mock = createMockClient([makeLease(task, 'tok-75mb'), null]);

    let gpuInitCalled = false;
    const node = new VolunteerNode({
      client: mock.client,
      cache,
      useWakeLock: false,
      probeFn: async () =>
        makeCapabilities({
          platform: 'ios',
          memoryGb: 1.0,
          maxAssetBytes: THIRTY_TWO_MB,
          tags: ['ios']
        }),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async (ctx) => {
          await ctx.fetchAsset('mono-onnx');
          gpuInitCalled = true;
          return { ok: true };
        }
      })
    });

    await node.subscribe();
    await flushMicrotasks(20);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(bodyCancel).toHaveBeenCalledTimes(1);
    expect(getReaderSpy).not.toHaveBeenCalled();
    expect(arrayBufferSpy).not.toHaveBeenCalled();
    expect(gpuInitCalled).toBe(false);

    expect(mock.completeTask).not.toHaveBeenCalled();
    expect(mock.failTask).toHaveBeenCalledWith(
      expect.objectContaining({
        workerId: 'w-1',
        leaseToken: 'tok-75mb',
        retryable: true,
        error: expect.stringContaining(IOS_MEMORY_BUDGET_ERROR_CODE)
      }),
      't-onnx-75mb'
    );

    await node.stopNow();
  });

  it('rejects declared oversized task assets in pre-flight before running executor', async () => {
    const THIRTY_TWO_MB = 32 * 1024 * 1024;
    const SEVENTY_FIVE_MB = 75 * 1024 * 1024;
    const cacheGetOrFetch = vi.fn();
    const executorSpy = vi.fn();

    const task = makeTask({
      id: 't-preflight-75mb',
      assets: [
        {
          id: 'mono-onnx',
          url: 'https://example.com/model_75mb.onnx',
          sizeBytes: SEVENTY_FIVE_MB
        }
      ]
    });
    const mock = createMockClient([makeLease(task, 'tok-pre'), null]);

    const node = new VolunteerNode({
      client: mock.client,
      cache: { getOrFetch: cacheGetOrFetch } as unknown as OpfsAssetCache,
      useWakeLock: false,
      probeFn: async () =>
        makeCapabilities({
          platform: 'ios',
          memoryGb: 0.75,
          maxAssetBytes: THIRTY_TWO_MB,
          tags: ['ios']
        }),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: executorSpy
      })
    });

    await node.subscribe();
    await flushMicrotasks(20);

    expect(executorSpy).not.toHaveBeenCalled();
    expect(cacheGetOrFetch).not.toHaveBeenCalled();
    expect(mock.failTask).toHaveBeenCalledWith(
      expect.objectContaining({
        retryable: true,
        error: expect.stringContaining(IOS_MEMORY_BUDGET_ERROR_CODE)
      }),
      't-preflight-75mb'
    );

    await node.stopNow();
  });

  it('enforces cumulative per-task asset budget (> 2 * maxAssetBytes = 64 MB on iOS) without crashing', async () => {
    Object.defineProperty(globalThis, 'navigator', {
      value: {},
      configurable: true,
      writable: true
    });

    // Use a scaled-down 1000-byte per-asset cap (2000-byte cumulative task cap)
    // to verify exact 2x cumulative tracking and zero-copy cancellation on the 3rd 800-byte asset.
    const PER_ASSET_CAP = 1000;
    const bodyCancel = vi.fn().mockResolvedValue(undefined);
    const getReaderSpy = vi.fn();

    const taskFailCum = makeTask({
      id: 't-cum-fail',
      assets: [
        { id: 'a1', url: 'https://example.com/a1.bin' },
        { id: 'a2', url: 'https://example.com/a2.bin' },
        { id: 'a3', url: 'https://example.com/a3.bin' }
      ]
    });

    // A second task with 2 x 800 = 1600 bytes must succeed (budget resets per task).
    const taskOk = makeTask({
      id: 't-cum-ok',
      assets: [
        { id: 'b1', url: 'https://example.com/b1.bin' },
        { id: 'b2', url: 'https://example.com/b2.bin' }
      ]
    });

    const fetchMockSeq = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/a3.bin')) {
        return {
          ok: true,
          status: 200,
          headers: new Headers({ 'content-length': '800' }),
          body: { cancel: bodyCancel, getReader: getReaderSpy }
        } as unknown as Response;
      }
      return new Response(new Uint8Array(800), {
        status: 200,
        headers: { 'content-length': '800' }
      });
    });

    const seqCache = new OpfsAssetCache({ fetchImpl: fetchMockSeq as unknown as typeof fetch });
    const mock = createMockClient([
      makeLease(taskFailCum, 'tok-cum-fail'),
      makeLease(taskOk, 'tok-cum-ok'),
      null
    ]);

    const fetchedIds: string[] = [];
    const node = new VolunteerNode({
      client: mock.client,
      cache: seqCache,
      useWakeLock: false,
      probeFn: async () =>
        makeCapabilities({
          platform: 'ios',
          memoryGb: 1.0,
          maxAssetBytes: PER_ASSET_CAP,
          tags: ['ios']
        }),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async (ctx) => {
          for (const asset of ctx.task.assets) {
            await ctx.fetchAsset(asset.id);
            fetchedIds.push(`${ctx.task.id}:${asset.id}`);
          }
          return { count: ctx.task.assets.length };
        }
      })
    });

    await node.subscribe();
    await vi.waitFor(() => {
      expect(mock.failTask).toHaveBeenCalledTimes(1);
      expect(mock.completeTask).toHaveBeenCalledTimes(1);
    });

    expect(fetchedIds).toEqual([
      't-cum-fail:a1',
      't-cum-fail:a2',
      't-cum-ok:b1',
      't-cum-ok:b2'
    ]);
    expect(bodyCancel).toHaveBeenCalledTimes(1);
    expect(getReaderSpy).not.toHaveBeenCalled();

    expect(mock.failTask).toHaveBeenCalledWith(
      expect.objectContaining({
        retryable: true,
        error: expect.stringContaining(IOS_MEMORY_BUDGET_ERROR_CODE)
      }),
      't-cum-fail'
    );
    expect(mock.completeTask).toHaveBeenCalledWith(
      expect.objectContaining({
        leaseToken: 'tok-cum-ok',
        result: { count: 2 }
      }),
      't-cum-ok'
    );

    await node.stopNow();
  });

  it('protects constrained Linux / Steam Deck (gpuGflops < 100) with 48 MB asset cap, default maxLanes = 1, and BROWSER_MEMORY_BUDGET_EXCEEDED', async () => {
    Object.defineProperty(globalThis, 'navigator', {
      value: {},
      configurable: true,
      writable: true
    });

    const SEVENTY_FIVE_MB = 75 * 1024 * 1024;
    const bodyCancel = vi.fn().mockResolvedValue(undefined);
    const getReaderSpy = vi.fn();

    const fetchMock = vi.fn(async () => {
      return {
        ok: true,
        status: 200,
        headers: new Headers({ 'content-length': String(SEVENTY_FIVE_MB) }),
        body: { cancel: bodyCancel, getReader: getReaderSpy }
      } as unknown as Response;
    });

    const cache = new OpfsAssetCache({ fetchImpl: fetchMock as unknown as typeof fetch });
    const task = makeTask({
      id: 't-deck-75mb',
      assets: [{ id: 'mono-onnx', url: 'https://example.com/model_75mb.onnx' }]
    });
    const mock = createMockClient([makeLease(task, 'tok-deck-75mb'), null]);

    const node = new VolunteerNode({
      client: mock.client,
      cache,
      useWakeLock: false,
      probeFn: async () =>
        makeCapabilities({
          platform: 'linux',
          memoryGb: 8,
          gpuRenderer: 'AMD Custom GPU 0405 (vangogh)',
          gpuGflops: 9.7,
          maxAssetBytes: undefined,
          tags: []
        }),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async (ctx) => {
          await ctx.fetchAsset('mono-onnx');
          return { ok: true };
        }
      })
    });

    await node.subscribe();
    await vi.waitFor(() => {
      expect(mock.failTask).toHaveBeenCalledTimes(1);
    });

    expect(node.getMaxConcurrency()).toBe(1);
    expect(node.getSnapshot().telemetry.activeLanes).toBe(0);
    const liveSnap = await node.buildLiveTelemetrySnapshot();
    expect(liveSnap?.vitals.maxLanes).toBe(1);
    expect(node.getSnapshot().lastTelemetry?.maxLanes).toBe(1);
    expect(bodyCancel).toHaveBeenCalledTimes(1);
    expect(getReaderSpy).not.toHaveBeenCalled();
    expect(mock.failTask).toHaveBeenCalledWith(
      expect.objectContaining({
        retryable: true,
        error: expect.stringContaining(BROWSER_MEMORY_BUDGET_ERROR_CODE)
      }),
      't-deck-75mb'
    );

    await node.stopNow();
  });

  it('triggers event-loop freeze backpressure on lag > 1500ms, logs to telemetry ring buffer, and resumes once lag < 250ms', async () => {
    vi.useFakeTimers();
    try {
      let fakeLagClockMs = 0;
      const t1 = makeTask({ id: 't-before-lag' });
      const t2 = makeTask({ id: 't-after-recover' });
      const claimQueue: Array<LeaseGrant | null> = [makeLease(t1, 'tok-1'), null];
      const mock = createMockClient(claimQueue);

      const node = new VolunteerNode({
        client: mock.client,
        useWakeLock: false,
        pollMinBackoffMs: 500,
        pollMaxBackoffMs: 2000,
        eventLoopLagCheckIntervalMs: 250,
        eventLoopLagTripMs: 1500,
        eventLoopLagRecoverMs: 250,
        lagNow: () => fakeLagClockMs,
        probeFn: async () => makeCapabilities(),
        registry: new ExecutorRegistry().register({
          kind: 'builtin-demo',
          execute: async (ctx) => ({ id: ctx.task.id })
        })
      });

      await node.subscribe();
      await flushMicrotasks(20);
      expect(mock.completeTask).toHaveBeenCalledTimes(1);
      expect(node.isFreezeBackpressureActive()).toBe(false);

      // Clear claim call count and inject an 1800ms main-thread lag spike.
      mock.claimTask.mockClear();
      fakeLagClockMs += 250 + 1800; // expected 250, actual 2050 => lag 1800ms > 1500ms
      await vi.advanceTimersByTimeAsync(250);

      expect(node.isFreezeBackpressureActive()).toBe(true);
      expect(node.getSnapshot().freezeBackpressureActive).toBe(true);
      expect(
        node
          .getLogBufferEntries()
          .some(
            (e) =>
              e.stream === 'system' &&
              e.level === 'warn' &&
              e.line.includes('freeze-protection backpressure')
          )
      ).toBe(true);

      // Enqueue t2 and fire SSE job.created while frozen: node refuses to claim new tasks.
      claimQueue.push(makeLease(t2, 'tok-2'), null);
      mock.emitEvent({
        type: 'job.created',
        timestamp: Date.now(),
        data: { id: 'j-wake' } as never
      });
      await flushMicrotasks(10);
      expect(mock.claimTask).not.toHaveBeenCalled();

      // Next tick has moderate lag (400ms >= 250ms recover threshold): remains in backpressure.
      fakeLagClockMs += 250 + 400;
      await vi.advanceTimersByTimeAsync(250);
      expect(node.isFreezeBackpressureActive()).toBe(true);
      expect(mock.claimTask).not.toHaveBeenCalled();

      // Lag settles (< 250ms): clears backpressure, logs recovery, and immediately resumes claiming t2.
      fakeLagClockMs += 250 + 50;
      await vi.advanceTimersByTimeAsync(250);
      await flushMicrotasks(20);

      expect(node.isFreezeBackpressureActive()).toBe(false);
      expect(mock.claimTask).toHaveBeenCalled();
      expect(mock.completeTask).toHaveBeenCalledTimes(2);
      expect(
        node
          .getLogBufferEntries()
          .some(
            (e) =>
              e.stream === 'system' &&
              e.level === 'info' &&
              e.line.includes('resuming task claims')
          )
      ).toBe(true);

      await node.stopNow();
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('Resilience: command reconnect grace, low-battery auto-pause, WebGPU quarantine, and hard reload', () => {
  const originalNavigatorDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');

  afterEach(() => {
    resetBrowserBatteryCache();
    if (originalNavigatorDescriptor) {
      Object.defineProperty(globalThis, 'navigator', originalNavigatorDescriptor);
    } else {
      delete (globalThis as Record<string, unknown>).navigator;
    }
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('keeps active command lanes alive within commandReconnectGraceMs on brief disconnect and submits result after reconnect', async () => {
    vi.useFakeTimers();
    const randomSpy = vi.spyOn(Math, 'random').mockReturnValue(0.5);
    try {
      const cmdTask = makeTask({
        id: 't-cmd-1',
        key: 'train-iter',
        executor: 'command',
        timeoutMs: 300_000
      });
      const cmdDeferred = createDeferred<unknown>();
      let cmdSignal: AbortSignal | undefined;

      const mock = createMockClient([makeLease(cmdTask, 'tok-cmd-1'), null]);
      mock.heartbeat
        .mockResolvedValueOnce({ worker: makeWorker('w-1'), leaseExpiresAt: 120_000, rttMs: 10 })
        .mockRejectedValueOnce(new TypeError('coordinator restarting'))
        .mockRejectedValueOnce(new TypeError('coordinator restarting'))
        .mockResolvedValue({ worker: makeWorker('w-1'), leaseExpiresAt: 180_000, rttMs: 12 });

      mock.pingHealth
        .mockResolvedValueOnce({ ok: false, rttMs: 0 })
        .mockResolvedValueOnce({ ok: true, rttMs: 12 });

      const node = new VolunteerNode({
        client: mock.client,
        useWakeLock: false,
        busyHeartbeatMs: 1_000,
        maxMissedHeartbeats: 2,
        reconnectBaseMs: 500,
        reconnectMaxMs: 2_000,
        commandReconnectGraceMs: 120_000,
        probeFn: async () => makeCapabilities({ commandExec: true }),
        registry: new ExecutorRegistry().register({
          kind: 'command',
          execute: async (ctx) => {
            cmdSignal = ctx.signal;
            return cmdDeferred.promise;
          }
        })
      });

      await node.subscribe();
      await flushMicrotasks();
      expect(node.getActiveTasks().map((t) => t.id)).toEqual(['t-cmd-1']);

      // 1st heartbeat succeeds, 2nd & 3rd fail -> enters reconnecting, but command lane is NOT aborted!
      await vi.advanceTimersByTimeAsync(3_000);
      await flushMicrotasks();

      expect(node.getState()).toBe('reconnecting');
      expect(cmdSignal?.aborted).toBe(false);
      expect(node.getActiveTasks().map((t) => t.id)).toEqual(['t-cmd-1']);
      expect(mock.failTask).not.toHaveBeenCalled();

      // Command even finishes while reconnecting: waits cleanly for reconnect before reporting completeTask!
      cmdDeferred.resolve({ exitCode: 0, stdout: 'epoch-1-ok' });
      await flushMicrotasks();
      expect(mock.completeTask).not.toHaveBeenCalled();

      // 1st reconnect fails at 500ms, 2nd succeeds at 1000ms -> submits buffered completion!
      await vi.advanceTimersByTimeAsync(500);
      await flushMicrotasks();
      expect(node.getState()).toBe('reconnecting');

      await vi.advanceTimersByTimeAsync(1_000);
      await flushMicrotasks(20);

      expect(node.getState()).toBe('running');
      expect(cmdSignal?.aborted).toBe(false);
      expect(mock.completeTask).toHaveBeenCalledWith(
        expect.objectContaining({
          workerId: 'w-1',
          leaseToken: 'tok-cmd-1',
          result: { exitCode: 0, stdout: 'epoch-1-ok' }
        }),
        't-cmd-1'
      );

      await node.stopNow();
    } finally {
      randomSpy.mockRestore();
    }
  });

  it('aborts surviving command lanes if disconnect exceeds commandReconnectGraceMs', async () => {
    vi.useFakeTimers();
    const randomSpy = vi.spyOn(Math, 'random').mockReturnValue(0.5);
    try {
      const cmdTask = makeTask({
        id: 't-cmd-expire',
        key: 'train-long',
        executor: 'command',
        timeoutMs: 300_000
      });
      let cmdSignal: AbortSignal | undefined;

      const mock = createMockClient([makeLease(cmdTask, 'tok-cmd-exp'), null]);
      mock.heartbeat.mockRejectedValue(new TypeError('network down'));
      mock.pingHealth.mockResolvedValue({ ok: false, rttMs: 0 });

      const node = new VolunteerNode({
        client: mock.client,
        useWakeLock: false,
        busyHeartbeatMs: 500,
        maxMissedHeartbeats: 1,
        reconnectBaseMs: 2_000,
        reconnectMaxMs: 2_000,
        commandReconnectGraceMs: 5_000,
        probeFn: async () => makeCapabilities({ commandExec: true }),
        registry: new ExecutorRegistry().register({
          kind: 'command',
          execute: async (ctx) => {
            cmdSignal = ctx.signal;
            return new Promise(() => {});
          }
        })
      });

      await node.subscribe();
      await flushMicrotasks();

      await vi.advanceTimersByTimeAsync(500);
      await flushMicrotasks();
      expect(node.getState()).toBe('reconnecting');
      expect(cmdSignal?.aborted).toBe(false);

      // Still alive at 4,999ms into grace period.
      await vi.advanceTimersByTimeAsync(4_999);
      expect(cmdSignal?.aborted).toBe(false);

      // Grace expires at 5,000ms -> aborted cleanly without failTask.
      await vi.advanceTimersByTimeAsync(1);
      await flushMicrotasks();
      expect(cmdSignal?.aborted).toBe(true);
      expect(mock.failTask).not.toHaveBeenCalled();

      await node.stopNow();
    } finally {
      randomSpy.mockRestore();
    }
  });

  it('auto-pauses unplugged mobile/browser workers below 20% battery and resumes automatically when plugged in', async () => {
    resetBrowserBatteryCache();
    const listeners = new Map<string, Set<() => void>>();
    const batteryManager = {
      level: 0.45,
      charging: false,
      addEventListener(type: string, fn: () => void) {
        let set = listeners.get(type);
        if (!set) {
          set = new Set();
          listeners.set(type, set);
        }
        set.add(fn);
      },
      removeEventListener(type: string, fn: () => void) {
        listeners.get(type)?.delete(fn);
      },
      dispatch(type: string) {
        for (const fn of [...(listeners.get(type) ?? [])]) {
          fn();
        }
      }
    };

    Object.defineProperty(globalThis, 'navigator', {
      value: { getBattery: vi.fn().mockResolvedValue(batteryManager) },
      configurable: true,
      writable: true
    });

    const t1 = makeTask({ id: 't-bat-1', key: 'bat-1' });
    const t2 = makeTask({ id: 't-bat-2', key: 'bat-2' });
    const claimQueue: Array<LeaseGrant | null> = [makeLease(t1, 'tok-bat-1'), null];
    const mock = createMockClient(claimQueue);

    const node = new VolunteerNode({
      client: mock.client,
      useWakeLock: false,
      probeFn: async () => makeCapabilities({ platform: 'ios' }),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async (ctx) => ({ id: ctx.task.id })
      })
    });

    await node.subscribe();
    await flushMicrotasks(20);
    expect(node.getState()).toBe('running');
    expect(node.isLowBatteryPaused()).toBe(false);
    expect(mock.completeTask).toHaveBeenCalledTimes(1);

    // Unplugged battery drops to 18% (< 20% default) -> auto-pauses and refuses new task claims.
    mock.claimTask.mockClear();
    batteryManager.level = 0.18;
    batteryManager.charging = false;
    batteryManager.dispatch('levelchange');
    await flushMicrotasks();

    expect(node.getState()).toBe('paused');
    expect(node.isLowBatteryPaused()).toBe(true);
    expect(node.getSnapshot().lowBatteryPaused).toBe(true);

    claimQueue.push(makeLease(t2, 'tok-bat-2'), null);
    mock.emitEvent({
      type: 'job.created',
      timestamp: Date.now(),
      data: { id: 'j-bat' } as never
    });
    await flushMicrotasks(20);
    expect(mock.claimTask).not.toHaveBeenCalled();

    // Plug in charger -> automatically resumes and claims t2!
    batteryManager.charging = true;
    batteryManager.dispatch('chargingchange');
    await flushMicrotasks(20);

    expect(node.isLowBatteryPaused()).toBe(false);
    expect(node.getState()).toBe('running');
    expect(mock.claimTask).toHaveBeenCalled();
    expect(mock.completeTask).toHaveBeenCalledTimes(2);

    // Manual pause while low-battery paused prevents auto-resume when plugged in.
    batteryManager.charging = false;
    batteryManager.level = 0.12;
    batteryManager.dispatch('levelchange');
    await flushMicrotasks();
    expect(node.isLowBatteryPaused()).toBe(true);
    node.pause();
    batteryManager.charging = true;
    batteryManager.dispatch('chargingchange');
    await flushMicrotasks();
    expect(node.isLowBatteryPaused()).toBe(false);
    expect(node.getState()).toBe('paused');

    await node.stopNow();
  });

  it('quarantines WebGPU (webgpu=false + webgpu_quarantined log) on requestAdapter null or >= 2 device.lost errors in 60s', async () => {
    // 1. Immediate quarantine when navigator.gpu.requestAdapter() returns null.
    const tNull = makeTask({
      id: 't-gpu-null',
      key: 'gpu-null',
      executor: 'webgpu-compute',
      requirements: { webgpu: true }
    });
    const mock1 = createMockClient([makeLease(tNull, 'tok-null'), null]);
    const node1 = new VolunteerNode({
      client: mock1.client,
      useWakeLock: false,
      probeFn: async () => makeCapabilities({ webgpu: true, shaderF16: true, gpuGflops: 900 }),
      registry: new ExecutorRegistry().register({
        kind: 'webgpu-compute',
        execute: async () => {
          throw new Error('WebGPU is unavailable: failed to acquire a compatible GPU adapter.');
        }
      })
    });

    await node1.subscribe();
    await flushMicrotasks(20);

    expect(node1.isWebgpuQuarantined()).toBe(true);
    expect(node1.getSnapshot().webgpuQuarantined).toBe(true);
    expect(node1.getCapabilities()?.webgpu).toBe(false);
    expect(node1.getCapabilities()?.shaderF16).toBe(false);
    expect(
      node1
        .getLogBufferEntries()
        .some((e) => e.level === 'error' && e.line.includes('webgpu_quarantined'))
    ).toBe(true);
    expect(mock1.heartbeat).toHaveBeenCalledWith(
      'w-1',
      expect.objectContaining({
        capabilities: expect.objectContaining({ webgpu: false })
      })
    );
    await node1.stopNow();

    // 2. Repeated unexpected device.lost (>= 2 in 60s) triggers quarantine; single or >60s-apart does not.
    vi.useFakeTimers();
    vi.setSystemTime(1_000_000);
    const tLost1 = makeTask({ id: 't-lost-1', executor: 'webgpu-compute' });
    const tLost2 = makeTask({ id: 't-lost-2', executor: 'webgpu-compute' });
    const tLost3 = makeTask({ id: 't-lost-3', executor: 'webgpu-compute' });
    const claimQueue: Array<LeaseGrant | null> = [makeLease(tLost1, 'tok-l1'), null];
    const mock2 = createMockClient(claimQueue);

    const node2 = new VolunteerNode({
      client: mock2.client,
      useWakeLock: false,
      probeFn: async () => makeCapabilities({ webgpu: true, shaderF16: true, gpuGflops: 800 }),
      registry: new ExecutorRegistry().register({
        kind: 'webgpu-compute',
        execute: async () => {
          throw new Error('GPUDevice was lost');
        }
      })
    });

    await node2.subscribe();
    await flushMicrotasks(20);
    expect(node2.isWebgpuQuarantined()).toBe(false);
    expect(node2.getCapabilities()?.webgpu).toBe(true);

    // Advance 70s (> 60s window): 2nd device.lost alone stays unquarantined because 1st aged out.
    vi.advanceTimersByTime(70_000);
    claimQueue.push(makeLease(tLost2, 'tok-l2'), null);
    mock2.emitEvent({ type: 'job.created', timestamp: Date.now(), data: {} as never });
    await flushMicrotasks(20);
    expect(node2.isWebgpuQuarantined()).toBe(false);

    // Advance 10s (within 60s window): 3rd device.lost triggers quarantine!
    vi.advanceTimersByTime(10_000);
    claimQueue.push(makeLease(tLost3, 'tok-l3'), null);
    mock2.emitEvent({ type: 'job.created', timestamp: Date.now(), data: {} as never });
    await flushMicrotasks(20);

    expect(node2.isWebgpuQuarantined()).toBe(true);
    expect(node2.getCapabilities()?.webgpu).toBe(false);
    expect(
      node2
        .getLogBufferEntries()
        .some((e) => e.level === 'error' && e.line.includes('webgpu_quarantined'))
    ).toBe(true);

    await node2.stopNow();
  });

  it('forwards mode: "hard" on worker.reload and triggers hard reload escape hatch when requested', async () => {
    const reloadSpy = vi.fn();
    vi.stubGlobal('window', {
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      location: { reload: reloadSpy }
    });

    const mock1 = createMockClient([]);
    const onReloadRequest = vi.fn();
    const nodeWithHandler = new VolunteerNode({
      client: mock1.client,
      useWakeLock: false,
      onReloadRequest,
      probeFn: async () => makeCapabilities()
    });
    await nodeWithHandler.subscribe();
    mock1.emitEvent({
      type: 'worker.reload',
      timestamp: Date.now(),
      data: { workerId: 'w-1', reason: 'gpu-poisoned', mode: 'hard' } as never
    });
    expect(onReloadRequest).toHaveBeenCalledWith({
      workerId: 'w-1',
      reason: 'gpu-poisoned',
      mode: 'hard'
    });
    expect(reloadSpy).not.toHaveBeenCalled();
    await nodeWithHandler.stopNow();

    // Without onReloadRequest/onHardReload, mode: 'hard' drains and invokes window.location.reload().
    const mock2 = createMockClient([]);
    const nodeStandalone = new VolunteerNode({
      client: mock2.client,
      useWakeLock: false,
      probeFn: async () => makeCapabilities()
    });
    await nodeStandalone.subscribe();
    mock2.emitEvent({
      type: 'worker.reload',
      timestamp: Date.now(),
      data: { reason: 'force-hard', mode: 'hard' } as never
    });
    await flushMicrotasks(20);
    expect(nodeStandalone.getState()).toBe('idle');
    expect(reloadSpy).toHaveBeenCalledTimes(1);
  });

  it('caps in-memory OpfsAssetCache to 16 MB on iOS and clears memory cache between tasks when OPFS is enabled', async () => {
    const cache = new OpfsAssetCache();
    // Simulate a cached in-memory entry before iOS budget cap applies.
    const bigBuf = new Uint8Array(1024).buffer;
    (cache as unknown as { setMemory: (k: string, b: ArrayBuffer) => void }).setMemory('k1', bigBuf);
    expect((await cache.getStats()).totalBytes).toBe(1024);

    cache.setMaxMemoryBytes(512);
    expect(cache.getMaxMemoryBytes()).toBe(512);
    expect((await cache.getStats()).totalBytes).toBe(0);

    (cache as unknown as { setMemory: (k: string, b: ArrayBuffer) => void }).setMemory(
      'k2',
      new Uint8Array(256).buffer
    );
    expect((await cache.getStats()).totalBytes).toBe(256);
    cache.clearMemoryCache();
    expect((await cache.getStats()).totalBytes).toBe(0);

    // Verify VolunteerNode sets 16 MB cap on iOS when creating its internal cache.
    const mock = createMockClient([]);
    const iosNode = new VolunteerNode({
      client: mock.client,
      useWakeLock: false,
      probeFn: async () =>
        makeCapabilities({
          platform: 'ios',
          memoryGb: 1,
          opfs: true,
          maxAssetBytes: 32 * 1024 * 1024
        })
    });
    await iosNode.subscribe();
    const internalCache = (iosNode as unknown as { cache: OpfsAssetCache }).cache;
    expect(internalCache.getMaxMemoryBytes()).toBe(16 * 1024 * 1024);
    await iosNode.stopNow();
  });

  it('aborts stalled GridClient.claimTask requests after timeoutMs instead of hanging forever', async () => {
    const fetchMock = vi.fn((_input: RequestInfo | URL, init?: RequestInit) => {
      return new Promise<Response>((_resolve, reject) => {
        const signal = init?.signal;
        if (!signal) {
          return;
        }
        const onAbort = () => {
          reject(signal.reason ?? new Error('Aborted'));
        };
        if (signal.aborted) {
          onAbort();
          return;
        }
        signal.addEventListener('abort', onAbort, { once: true });
      });
    });

    const client = new GridClient('http://127.0.0.1:8765', {
      fetchImpl: fetchMock as unknown as typeof fetch
    });

    const claimPromise = client.claimTask('w-timeout', { timeoutMs: 25 });
    const assertion = expect(claimPromise).rejects.toThrow(/timed out after 25ms/i);
    if (vi.isFakeTimers()) {
      await vi.advanceTimersByTimeAsync(30);
    }
    await assertion;
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0]?.[1]?.signal?.aborted).toBe(true);
  });

  it('immediately re-pumps when a GPU lane finishes while an overlapping allowGpu=false claim is still in flight', async () => {
    const gpu1 = makeTask({
      id: 't-repump-gpu-1',
      key: 'gpu-1',
      executor: 'webgpu-compute',
      requirements: { webgpu: true, gpuExclusive: true }
    });
    const gpu2 = makeTask({
      id: 't-repump-gpu-2',
      key: 'gpu-2',
      executor: 'webgpu-compute',
      requirements: { webgpu: true, gpuExclusive: true }
    });

    const gpu1Done = createDeferred<string>();
    const overlappingClaim = createDeferred<LeaseGrant | null>();
    const started: string[] = [];
    let claimCount = 0;

    const mock = createMockClient([]);
    mock.claimTask.mockImplementation(async (_workerId, opts) => {
      claimCount += 1;
      if (claimCount === 1) {
        return makeLease(gpu1, 'tok-gpu-1');
      }
      if (claimCount === 2) {
        expect(opts?.allowGpu).toBe(false);
        return overlappingClaim.promise;
      }
      if (claimCount === 3) {
        expect(opts?.allowGpu).not.toBe(false);
        return makeLease(gpu2, 'tok-gpu-2');
      }
      return null;
    });

    const node = new VolunteerNode({
      client: mock.client,
      maxConcurrency: 2,
      gpuConcurrency: 1,
      pollMinBackoffMs: 60_000,
      pollMaxBackoffMs: 60_000,
      useWakeLock: false,
      probeFn: async () => makeCapabilities({ webgpu: true, shaderF16: true }),
      registry: new ExecutorRegistry().register({
        kind: 'webgpu-compute',
        execute: async (ctx) => {
          started.push(ctx.task.id);
          if (ctx.task.id === 't-repump-gpu-1') {
            return gpu1Done.promise;
          }
          return 'ok-2';
        }
      })
    });

    await node.subscribe();
    await flushMicrotasks(20);
    expect(started).toEqual(['t-repump-gpu-1']);
    expect(claimCount).toBe(2);

    // Finish gpu1 WHILE the overlapping allowGpu=false claim is still in flight.
    gpu1Done.resolve('ok-1');
    await flushMicrotasks(20);

    // Now resolve the overlapping claim with null; pumpPending must re-pump immediately
    // (NOT wait for the 60s poll backoff!).
    overlappingClaim.resolve(null);
    await flushMicrotasks(30);

    expect(claimCount).toBeGreaterThanOrEqual(3);
    expect(started).toEqual(['t-repump-gpu-1', 't-repump-gpu-2']);
    await node.stopNow();
  });
});
