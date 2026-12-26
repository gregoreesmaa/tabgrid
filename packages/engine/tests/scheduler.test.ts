import type {
  DeviceCapabilities,
  GridEvent,
  LeaseGrant,
  TaskFailureSubmission,
  TaskRecord,
  TaskResultSubmission,
  WorkerRecord
} from '@tabgrid/protocol';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  GridClient,
  GridClientError,
  type HeartbeatBody,
  type HeartbeatResponse
} from '../src/client.js';
import { ExecutorRegistry, type ExecutorContext, type TaskExecutor } from '../src/executors/index.js';
import { VolunteerNode, type VolunteerState } from '../src/scheduler.js';
import { TelemetryTracker } from '../src/telemetry.js';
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
  register: ReturnType<typeof vi.fn>;
  heartbeat: ReturnType<typeof vi.fn>;
  setOffline: ReturnType<typeof vi.fn>;
  claimTask: ReturnType<typeof vi.fn>;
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
      return { worker, leaseExpiresAt: 90_000 };
    }
  );

  const setOffline = vi.fn(async (_workerId: string) => {});

  const claimTask = vi.fn(async (_workerId: string): Promise<LeaseGrant | null> => {
    const next = claimQueue.shift();
    if (typeof next === 'function') {
      return next();
    }
    return next ?? null;
  });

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
    register,
    heartbeat,
    setOffline,
    claimTask,
    completeTask,
    failTask,
    subscribeEvents,
    getOfflineUrl
  } as unknown as GridClient;

  return {
    client,
    register,
    heartbeat,
    setOffline,
    claimTask,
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

  it('handles SSE named/unnamed events and automatically reconnects after CLOSED', () => {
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
    first.triggerNamed('task.queued', { type: 'task.queued', timestamp: 2, data: {} });

    expect(statuses).toEqual([true]);
    expect(received).toEqual(['job.created', 'task.queued']);

    first.triggerError(FakeEventSource.CLOSED);
    expect(first.closed).toBe(true);
    expect(statuses).toEqual([true, false]);

    vi.advanceTimersByTime(199);
    expect(FakeEventSource.instances).toHaveLength(1);

    vi.advanceTimersByTime(1);
    expect(FakeEventSource.instances).toHaveLength(2);
    const second = FakeEventSource.instances[1]!;
    second.triggerOpen();
    expect(statuses).toEqual([true, false, true]);

    unsub();
    expect(second.closed).toBe(true);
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

    expect(mock.completeTask).toHaveBeenCalledWith({
      workerId: 'w-1',
      leaseToken: 'tok-1',
      result: { answer: 42 },
      durationMs: 17_000
    });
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

    // SSE task.queued also wakes immediately.
    mock.emitEvent({
      type: 'task.queued',
      timestamp: Date.now(),
      data: {}
    } as unknown as GridEvent);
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
      })
    );
    expect(mock.completeTask).toHaveBeenCalledWith(
      expect.objectContaining({
        workerId: 'w-1',
        leaseToken: 'tok-t-ok',
        result: { recovered: true }
      })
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
      })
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
      })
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
      })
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
        expect.anything()
      );

      await node.stopNow();
      expect(listeners.has('beforeunload')).toBe(false);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
