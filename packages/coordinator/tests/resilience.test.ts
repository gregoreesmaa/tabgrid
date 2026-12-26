import { afterEach, describe, expect, it } from 'vitest';
import {
  GridClient,
  VolunteerNode,
  createDefaultRegistry,
  type ExecutorRegistry,
  type TaskExecutor
} from '@tabgrid/engine';
import type {
  DeviceCapabilities,
  JobRecord,
  TaskRecord,
  WorkerTelemetryRecord
} from '@tabgrid/protocol';
import { runCli } from '../src/cli.js';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore, type DiagnosticEventRecord } from '../src/store.js';

const WORKER_CAPS: DeviceCapabilities = {
  webgpu: false,
  shaderF16: false,
  maxBufferSize: 0,
  wasmSimd: true,
  cores: 8,
  memoryGb: 16,
  opfs: true,
  wakeLock: false,
  platform: 'linux',
  gpuVendor: '',
  gpuRenderer: '',
  npu: false,
  diskQuotaBytes: 4e9,
  diskAvailableBytes: 2e9,
  cpuGflops: 42.5,
  gpuGflops: 0,
  tags: ['cpu', 'resilience-test']
};

interface TestHarness {
  store: GridStore;
  server: CoordinatorServer;
  url: string;
  nodes: VolunteerNode[];
  addNode(node: VolunteerNode): VolunteerNode;
  cleanup(): Promise<void>;
}

const activeHarnesses: TestHarness[] = [];

async function createHarness(opts: {
  defaultLeaseMs?: number;
  workerOfflineMs?: number;
  reaperIntervalMs?: number;
} = {}): Promise<TestHarness> {
  const store = new GridStore(':memory:', {
    defaultLeaseMs: opts.defaultLeaseMs ?? 30_000,
    workerOfflineMs: opts.workerOfflineMs ?? 45_000
  });
  const server = createCoordinatorServer({
    store,
    reaperIntervalMs: opts.reaperIntervalMs ?? 0
  });
  const url = await server.start(0, '127.0.0.1');
  const nodes: VolunteerNode[] = [];

  const harness: TestHarness = {
    store,
    server,
    url,
    nodes,
    addNode(node: VolunteerNode) {
      nodes.push(node);
      return node;
    },
    async cleanup() {
      for (const node of nodes.splice(0)) {
        try {
          await node.stopNow();
        } catch {
          // Ignore teardown errors during test cleanup.
        }
      }
      await server.stop();
      store.close();
    }
  };

  activeHarnesses.push(harness);
  return harness;
}

function makeVolunteer(
  url: string,
  opts: {
    workerId: string;
    workerName: string;
    capabilities?: DeviceCapabilities;
    client?: GridClient;
    registry?: ExecutorRegistry;
    maxConcurrency?: number;
    heartbeatIntervalMs?: number;
    busyHeartbeatMs?: number;
    maxMissedHeartbeats?: number;
    reconnectBaseMs?: number;
    reconnectMaxMs?: number;
    pollMinBackoffMs?: number;
    pollMaxBackoffMs?: number;
  }
): VolunteerNode {
  const caps = opts.capabilities ?? WORKER_CAPS;
  return new VolunteerNode({
    client: opts.client ?? new GridClient(url),
    registry: opts.registry ?? createDefaultRegistry(),
    workerId: opts.workerId,
    workerName: opts.workerName,
    maxConcurrency: opts.maxConcurrency ?? 1,
    useWakeLock: false,
    runBenchmarkOnProbe: false,
    heartbeatIntervalMs: opts.heartbeatIntervalMs ?? 15_000,
    busyHeartbeatMs: opts.busyHeartbeatMs ?? 5_000,
    maxMissedHeartbeats: opts.maxMissedHeartbeats,
    reconnectBaseMs: opts.reconnectBaseMs,
    reconnectMaxMs: opts.reconnectMaxMs,
    pollMinBackoffMs: opts.pollMinBackoffMs ?? 20,
    pollMaxBackoffMs: opts.pollMaxBackoffMs ?? 60,
    probeFn: async () => ({
      ...caps,
      tags: [...caps.tags]
    })
  });
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitFor(
  predicate: () => boolean | Promise<boolean>,
  timeoutMs = 5_000,
  intervalMs = 20,
  label = 'condition'
): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (true) {
    if (await predicate()) {
      return;
    }
    if (Date.now() >= deadline) {
      throw new Error(`Timed out after ${timeoutMs}ms waiting for ${label}`);
    }
    await sleep(intervalMs);
  }
}

async function getJobDetail(
  url: string,
  jobId: string
): Promise<{ job: JobRecord; tasks: TaskRecord[] }> {
  const res = await fetch(`${url}/api/jobs/${encodeURIComponent(jobId)}`);
  expect(res.ok).toBe(true);
  return (await res.json()) as { job: JobRecord; tasks: TaskRecord[] };
}

async function waitForJobTerminal(
  url: string,
  jobId: string,
  timeoutMs = 10_000
): Promise<{ job: JobRecord; tasks: TaskRecord[] }> {
  let latest = await getJobDetail(url, jobId);
  await waitFor(
    async () => {
      latest = await getJobDetail(url, jobId);
      return (
        latest.job.status === 'completed' ||
        latest.job.status === 'failed' ||
        latest.job.status === 'cancelled'
      );
    },
    timeoutMs,
    25,
    `job ${jobId} to reach terminal state (last status: ${latest.job.status})`
  );
  return latest;
}

async function invokeCli(args: string[]): Promise<{
  code: number;
  stdout: string[];
  stderr: string[];
}> {
  const stdout: string[] = [];
  const stderr: string[] = [];
  const code = await runCli(args, {
    stdout: (line) => stdout.push(line),
    stderr: (line) => stderr.push(line),
    readStdin: async () => ''
  });
  return { code, stdout, stderr };
}

interface OutageController {
  fetchImpl: typeof fetch;
  setOffline(offline: boolean): void;
  getClaimBodies(): Array<Record<string, unknown>>;
}

function createOutageFetch(): OutageController {
  let offline = false;
  const claimBodies: Array<Record<string, unknown>> = [];

  const fetchImpl: typeof fetch = async (input, init) => {
    const rawUrl =
      typeof input === 'string'
        ? input
        : input instanceof URL
          ? input.toString()
          : input.url;

    if (offline) {
      throw new TypeError(`Simulated network outage for ${rawUrl}`);
    }

    if (rawUrl.endsWith('/claim') && typeof init?.body === 'string') {
      try {
        claimBodies.push(JSON.parse(init.body) as Record<string, unknown>);
      } catch {
        // Ignore unparseable claim body in test spy.
      }
    }

    return globalThis.fetch(input, init);
  };

  return {
    fetchImpl,
    setOffline(next: boolean) {
      offline = next;
    },
    getClaimBodies() {
      return [...claimBodies];
    }
  };
}

afterEach(async () => {
  while (activeHarnesses.length > 0) {
    const harness = activeHarnesses.pop()!;
    await harness.cleanup();
  }
});

describe('Resilience, Checkpointing & Disconnect-Resume E2E', () => {
  it('streams constant performance & goal telemetry via API and CLI', async () => {
    const harness = await createHarness();
    const admin = new GridClient(harness.url);
    const workerId = 'telemetry-worker';

    const registry = createDefaultRegistry();
    const chunkedExecutor: TaskExecutor = {
      kind: 'js-module',
      async execute(ctx) {
        const totalChunks = 4;
        for (let i = 1; i <= totalChunks; i += 1) {
          ctx.reportGoal?.({
            unitsDone: i,
            unitsTotal: totalChunks,
            unitLabel: 'chunks',
            stage: 'processing',
            progress: i / totalChunks,
            message: `Chunk ${i}/${totalChunks}`
          });

          if (i === 2) {
            // Wait until the busy heartbeat delivers at least one sample containing
            // both goal progress and measured networkRttMs (recorded after sample 1).
            await waitFor(
              () =>
                harness.store
                  .getWorkerTelemetry(workerId)
                  .some(
                    (sample) =>
                      sample.goal !== undefined &&
                      typeof sample.telemetry.networkRttMs === 'number' &&
                      sample.telemetry.activeLanes >= 1
                  ),
              5_000,
              25,
              'busy telemetry sample with networkRttMs and goal'
            );
          }
        }
        return { processedChunks: totalChunks };
      }
    };
    registry.register(chunkedExecutor);

    const job = await admin.createJob({
      name: 'telemetry-job',
      tasks: [
        {
          key: 'chunked-telemetry-task',
          executor: 'js-module',
          payload: { chunks: 4 }
        }
      ]
    });

    const node = harness.addNode(
      makeVolunteer(harness.url, {
        workerId,
        workerName: 'Telemetry Node',
        registry,
        busyHeartbeatMs: 60,
        heartbeatIntervalMs: 1_000
      })
    );
    await node.subscribe();

    const finished = await waitForJobTerminal(harness.url, job.job.id);
    expect(finished.job.status).toBe('completed');
    expect(finished.tasks[0]!.result).toEqual({ processedChunks: 4 });

    const apiRes = await fetch(
      `${harness.url}/api/workers/${encodeURIComponent(workerId)}/telemetry`
    );
    expect(apiRes.status).toBe(200);
    const apiBody = (await apiRes.json()) as {
      workerId: string;
      samples: WorkerTelemetryRecord[];
    };

    expect(apiBody.workerId).toBe(workerId);
    expect(apiBody.samples.length).toBeGreaterThanOrEqual(1);

    const richSample = apiBody.samples.find(
      (s) =>
        s.goal !== undefined &&
        typeof s.telemetry.networkRttMs === 'number' &&
        s.telemetry.activeLanes >= 1
    );
    expect(richSample).toBeDefined();
    expect(richSample!.telemetry.networkRttMs).toBeGreaterThanOrEqual(0);
    expect(richSample!.telemetry.activeLanes).toBe(1);
    expect(richSample!.telemetry.tasksPerMin).toBeGreaterThanOrEqual(0);
    expect(typeof richSample!.telemetry.tasksPerMin).toBe('number');
    expect(richSample!.goal!.unitLabel).toBe('chunks');
    expect(richSample!.goal!.unitsTotal).toBe(4);
    expect(richSample!.goal!.stage).toBe('processing');

    const cliResult = await invokeCli([
      'telemetry',
      workerId,
      '--url',
      harness.url,
      '--json'
    ]);
    expect(cliResult.code).toBe(0);
    expect(cliResult.stderr).toEqual([]);
    const cliBody = JSON.parse(cliResult.stdout.join('\n')) as {
      workerId: string;
      samples: WorkerTelemetryRecord[];
    };
    expect(cliBody).toEqual(apiBody);
  });

  it('preserves mid-task prime-sieve checkpoints across a dropped runner and completes identically on Worker B', async () => {
    const defaultLeaseMs = 150;
    const harness = await createHarness({
      defaultLeaseMs,
      workerOfflineMs: 10_000,
      reaperIntervalMs: 0
    });

    const registry = createDefaultRegistry();
    const builtinExecutor = registry.get('builtin-demo')!;

    // Compute uninterrupted baseline using the exact same prime-sieve executor.
    const baseline = (await builtinExecutor.execute({
      task: {
        id: 'baseline-task',
        jobId: 'baseline-job',
        key: 'baseline',
        executor: 'builtin-demo',
        payload: { demo: 'prime-sieve', start: 2, end: 20_000, chunkSize: 5_000 },
        assets: [],
        status: 'leased',
        priority: 0,
        attempts: 1,
        maxAttempts: 3,
        timeoutMs: 30_000,
        progress: 0,
        createdAt: Date.now(),
        updatedAt: Date.now()
      },
      capabilities: WORKER_CAPS,
      fetchAsset: async () => new ArrayBuffer(0),
      reportProgress: () => {},
      signal: new AbortController().signal
    })) as { count: number; checksum: string; primesSample: number[] };

    expect(baseline.count).toBe(2262);
    expect(baseline.checksum).toMatch(/^[0-9a-f]{8}$/);

    const clientA = new GridClient(harness.url);
    const workerA = await clientA.register({
      id: 'worker-a-drop',
      name: 'Dropping Worker A',
      capabilities: WORKER_CAPS
    });

    const created = await clientA.createJob({
      name: 'prime-checkpoint-handoff',
      tasks: [
        {
          key: 'prime-20k',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 20_000, chunkSize: 5_000 },
          maxAttempts: 3
        }
      ]
    });

    const leaseA = await clientA.claimTask(workerA.id);
    expect(leaseA).not.toBeNull();
    expect(leaseA!.task.attempts).toBe(1);

    // Worker A runs the real prime-sieve executor, persists checkpoints seq=1 and seq=2,
    // then drops abruptly without completing or failing the task.
    const dropController = new AbortController();
    const savedSeqs: number[] = [];
    await expect(
      builtinExecutor.execute({
        task: leaseA!.task,
        capabilities: WORKER_CAPS,
        fetchAsset: async () => new ArrayBuffer(0),
        reportProgress: () => {},
        signal: dropController.signal,
        saveCheckpoint: async (state, opts) => {
          const seq = savedSeqs.length + 1;
          savedSeqs.push(seq);
          await clientA.saveCheckpoint(leaseA!.task.id, {
            workerId: workerA.id,
            leaseToken: leaseA!.leaseToken,
            seq,
            progress: opts?.progress ?? 0,
            state,
            ...(opts?.unitsDone !== undefined ? { unitsDone: opts.unitsDone } : {}),
            ...(opts?.unitsTotal !== undefined ? { unitsTotal: opts.unitsTotal } : {}),
            ...(opts?.stage !== undefined ? { stage: opts.stage } : {}),
            ...(opts?.message !== undefined ? { message: opts.message } : {})
          });
          if (seq === 2) {
            dropController.abort(new Error('Simulated tab drop after checkpoint seq=2'));
          }
        }
      })
    ).rejects.toThrow();

    expect(savedSeqs).toEqual([1, 2]);

    // Wait for Worker A's lease to expire and reap it.
    await sleep(defaultLeaseMs + 60);
    const reaped = harness.store.reapExpired();
    expect(reaped.expiredTasks).toContain(leaseA!.task.id);

    const afterReap = harness.store.getTask(leaseA!.task.id)!;
    expect(afterReap.status).toBe('pending');
    expect(afterReap.checkpoint).toBeDefined();
    expect(afterReap.checkpoint!.seq).toBeGreaterThanOrEqual(2);
    expect((afterReap.checkpoint!.state as { nextStart: number }).nextStart).toBe(10_002);

    // Worker B (real VolunteerNode) claims and resumes from checkpoint seq=2.
    const workerB = harness.addNode(
      makeVolunteer(harness.url, {
        workerId: 'worker-b-resume',
        workerName: 'Resuming Worker B',
        capabilities: WORKER_CAPS
      })
    );
    await workerB.subscribe();

    const finished = await waitForJobTerminal(harness.url, created.job.id);
    expect(finished.job.status).toBe('completed');

    const taskDone = finished.tasks[0]!;
    expect(taskDone.status).toBe('completed');
    expect(taskDone.workerId).toBe('worker-b-resume');
    expect(taskDone.attempts).toBe(2);
    expect(taskDone.resumedFromCheckpoint).toBe(true);

    const resumedResult = taskDone.result as {
      count: number;
      checksum: string;
      primesSample: number[];
    };
    expect(resumedResult.count).toBe(2262);
    expect(resumedResult.checksum).toBe(baseline.checksum);
    expect(resumedResult.primesSample).toEqual(baseline.primesSample);
  });

  it('aborts on disconnect, auto-resubscribes, and reclaims preferredTaskId with checkpoint intact', async () => {
    const defaultLeaseMs = 350;
    const harness = await createHarness({
      defaultLeaseMs,
      workerOfflineMs: 10_000,
      reaperIntervalMs: 0
    });
    const admin = new GridClient(harness.url);
    const outage = createOutageFetch();

    let firstSignal: AbortSignal | undefined;
    let attemptCount = 0;
    let seenCheckpointSeq: number | undefined;
    let markCheckpointSaved: (() => void) | undefined;
    const checkpointSaved = new Promise<void>((resolve) => {
      markCheckpointSaved = resolve;
    });
    let markFirstAborted: (() => void) | undefined;
    const firstAborted = new Promise<void>((resolve) => {
      markFirstAborted = resolve;
    });

    const registry = createDefaultRegistry();
    const resumableExecutor: TaskExecutor = {
      kind: 'js-module',
      async execute(ctx) {
        attemptCount += 1;
        if (attemptCount === 1) {
          firstSignal = ctx.signal;
          await ctx.saveCheckpoint?.(
            { step: 1, partial: 'saved-before-outage' },
            {
              progress: 0.5,
              unitsDone: 1,
              unitsTotal: 2,
              stage: 'phase-1',
              message: 'Checkpoint saved before disconnect'
            }
          );
          markCheckpointSaved?.();

          return new Promise<never>((_resolve, reject) => {
            const onAbort = (): void => {
              markFirstAborted?.();
              const err = new Error('aborted');
              err.name = 'AbortError';
              reject(err);
            };
            if (ctx.signal.aborted) {
              onAbort();
              return;
            }
            ctx.signal.addEventListener('abort', onAbort, { once: true });
          });
        }

        seenCheckpointSeq = ctx.checkpoint?.seq;
        return {
          done: true,
          resumedFromSeq: ctx.checkpoint?.seq,
          partial: (ctx.checkpoint?.state as { partial?: string } | undefined)?.partial
        };
      }
    };
    registry.register(resumableExecutor);

    const created = await admin.createJob({
      name: 'disconnect-resume-same-task',
      tasks: [
        {
          key: 'preferred-task',
          executor: 'js-module',
          payload: { id: 'preferred-task' },
          priority: 0,
          maxAttempts: 3
        }
      ]
    });
    const taskId = created.tasks[0]!.id;

    const nodeA = harness.addNode(
      makeVolunteer(harness.url, {
        workerId: 'worker-a-reconnect',
        workerName: 'Reconnect Worker A',
        client: new GridClient(harness.url, { fetchImpl: outage.fetchImpl }),
        registry,
        busyHeartbeatMs: 50,
        heartbeatIntervalMs: 1_000,
        maxMissedHeartbeats: 1,
        reconnectBaseMs: 50,
        reconnectMaxMs: 100
      })
    );
    await nodeA.subscribe();

    await checkpointSaved;
    // Trigger network outage so the next busy heartbeat fails immediately.
    outage.setOffline(true);

    await firstAborted;
    expect(firstSignal?.aborted).toBe(true);
    await waitFor(
      () => nodeA.getState() === 'reconnecting',
      2_000,
      15,
      'Worker A to enter reconnecting state'
    );

    // Ensure Worker A did not permanently fail the task.
    const duringOutage = harness.store.getTask(taskId)!;
    expect(duringOutage.status).toBe('leased');
    expect(duringOutage.status).not.toBe('failed');

    // Enqueue a higher-priority decoy task while offline to prove preferredTaskId wins.
    const decoyJob = await admin.createJob({
      name: 'decoy-high-priority',
      priority: 10,
      tasks: [
        {
          key: 'decoy-task',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 50 },
          priority: 10
        }
      ]
    });

    // Wait past lease expiry and reap so the task becomes pending with checkpoint intact.
    await sleep(defaultLeaseMs + 80);
    const reaped = harness.store.reapExpired();
    expect(reaped.expiredTasks).toContain(taskId);

    const afterReap = harness.store.getTask(taskId)!;
    expect(afterReap.status).toBe('pending');
    expect(afterReap.checkpoint?.seq).toBe(1);

    // Restore network: Worker A should auto-resubscribe, request preferredTaskId,
    // reclaim it with its checkpoint intact, and finish it.
    outage.setOffline(false);

    const finished = await waitForJobTerminal(harness.url, created.job.id);
    expect(finished.job.status).toBe('completed');

    const taskDone = finished.tasks[0]!;
    expect(taskDone.workerId).toBe('worker-a-reconnect');
    expect(taskDone.resumedFromCheckpoint).toBe(true);
    expect(seenCheckpointSeq).toBe(1);
    expect(taskDone.result).toEqual({
      done: true,
      resumedFromSeq: 1,
      partial: 'saved-before-outage'
    });

    const claimBodies = outage.getClaimBodies();
    expect(claimBodies.some((body) => body.preferredTaskId === taskId)).toBe(true);

    // Clean up by letting decoy job finish before harness teardown.
    await waitForJobTerminal(harness.url, decoyJob.job.id);
  });

  it('gracefully falls back from a completed preferredTaskId taken by Worker B and finishes task-2', async () => {
    const defaultLeaseMs = 350;
    const harness = await createHarness({
      defaultLeaseMs,
      workerOfflineMs: 10_000,
      reaperIntervalMs: 0
    });
    const admin = new GridClient(harness.url);
    const outage = createOutageFetch();

    let firstSignal: AbortSignal | undefined;
    let markStarted: (() => void) | undefined;
    const task1Started = new Promise<void>((resolve) => {
      markStarted = resolve;
    });
    let markAborted: (() => void) | undefined;
    const task1Aborted = new Promise<void>((resolve) => {
      markAborted = resolve;
    });

    const registryA = createDefaultRegistry();
    registryA.register({
      kind: 'js-module',
      async execute(ctx) {
        const payload = ctx.task.payload as { name: string };
        if (payload.name === 'task-1') {
          firstSignal = ctx.signal;
          markStarted?.();
          return new Promise<never>((_resolve, reject) => {
            const onAbort = (): void => {
              markAborted?.();
              const err = new Error('aborted');
              err.name = 'AbortError';
              reject(err);
            };
            if (ctx.signal.aborted) {
              onAbort();
              return;
            }
            ctx.signal.addEventListener('abort', onAbort, { once: true });
          });
        }
        return { handledBy: 'worker-a', name: payload.name };
      }
    });

    const registryB = createDefaultRegistry();
    registryB.register({
      kind: 'js-module',
      async execute(ctx) {
        const payload = ctx.task.payload as { name: string };
        return { handledBy: 'worker-b', name: payload.name };
      }
    });

    const job1 = await admin.createJob({
      name: 'stolen-task-job',
      tasks: [
        {
          key: 'task-1',
          executor: 'js-module',
          payload: { name: 'task-1' },
          maxAttempts: 3
        }
      ]
    });
    const task1Id = job1.tasks[0]!.id;

    const nodeA = harness.addNode(
      makeVolunteer(harness.url, {
        workerId: 'worker-a-fallback',
        workerName: 'Fallback Worker A',
        client: new GridClient(harness.url, { fetchImpl: outage.fetchImpl }),
        registry: registryA,
        busyHeartbeatMs: 50,
        heartbeatIntervalMs: 1_000,
        maxMissedHeartbeats: 1,
        reconnectBaseMs: 50,
        reconnectMaxMs: 100
      })
    );
    await nodeA.subscribe();

    await task1Started;
    outage.setOffline(true);

    await task1Aborted;
    expect(firstSignal?.aborted).toBe(true);
    await waitFor(
      () => nodeA.getState() === 'reconnecting',
      2_000,
      15,
      'Worker A to enter reconnecting state'
    );

    // Expire and reap task-1 while Worker A is disconnected.
    await sleep(defaultLeaseMs + 80);
    const reaped = harness.store.reapExpired();
    expect(reaped.expiredTasks).toContain(task1Id);

    // Worker B claims and completes task-1 while Worker A is still offline.
    const nodeB = harness.addNode(
      makeVolunteer(harness.url, {
        workerId: 'worker-b-taker',
        workerName: 'Worker B Taker',
        registry: registryB
      })
    );
    await nodeB.subscribe();

    const job1Done = await waitForJobTerminal(harness.url, job1.job.id);
    expect(job1Done.job.status).toBe('completed');
    expect(job1Done.tasks[0]!.workerId).toBe('worker-b-taker');
    expect(job1Done.tasks[0]!.result).toEqual({ handledBy: 'worker-b', name: 'task-1' });

    // Take Worker B offline so Worker A definitely picks up task-2 after reconnecting.
    await nodeB.drainAndStop();

    const job2 = await admin.createJob({
      name: 'fallback-task-job',
      tasks: [
        {
          key: 'task-2',
          executor: 'js-module',
          payload: { name: 'task-2' }
        }
      ]
    });

    // Restore Worker A's network -> it attempts preferredTaskId (task-1), gracefully
    // falls back since task-1 is completed, and claims & completes task-2.
    outage.setOffline(false);

    const job2Done = await waitForJobTerminal(harness.url, job2.job.id);
    expect(job2Done.job.status).toBe('completed');
    expect(job2Done.tasks[0]!.workerId).toBe('worker-a-fallback');
    expect(job2Done.tasks[0]!.result).toEqual({ handledBy: 'worker-a', name: 'task-2' });

    const claimBodies = outage.getClaimBodies();
    expect(claimBodies.some((body) => body.preferredTaskId === task1Id)).toBe(true);
  });

  it('ingests and filters unified ui, cli, and engine diagnostics across API and CLI', async () => {
    const harness = await createHarness();

    const eventsToPost = [
      {
        source: 'ui',
        level: 'error',
        category: 'render_crash',
        message: 'Panel failed to render telemetry chart',
        workerId: 'wrk-ui-1',
        context: { component: 'ObservabilityPanel' }
      },
      {
        source: 'ui',
        level: 'warn',
        category: 'sse_gap',
        message: 'SSE event stream reconnected',
        workerId: 'wrk-ui-1'
      },
      {
        source: 'cli',
        level: 'error',
        category: 'enqueue_failed',
        message: 'Invalid job specification payload'
      },
      {
        source: 'engine',
        level: 'info',
        category: 'worker_online',
        message: 'Worker subscribed successfully',
        workerId: 'wrk-eng-1'
      }
    ];

    for (const payload of eventsToPost) {
      const res = await fetch(`${harness.url}/api/diagnostics`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      expect(res.status).toBe(201);
      const created = (await res.json()) as { ok: boolean; event: DiagnosticEventRecord };
      expect(created.ok).toBe(true);
      expect(created.event.source).toBe(payload.source);
      expect(created.event.level).toBe(payload.level);
    }

    const filteredRes = await fetch(
      `${harness.url}/api/diagnostics?source=ui&level=error`
    );
    expect(filteredRes.status).toBe(200);
    const filteredBody = (await filteredRes.json()) as { events: DiagnosticEventRecord[] };
    expect(filteredBody.events).toHaveLength(1);
    expect(filteredBody.events[0]!.source).toBe('ui');
    expect(filteredBody.events[0]!.level).toBe('error');
    expect(filteredBody.events[0]!.category).toBe('render_crash');
    expect(filteredBody.events[0]!.message).toBe('Panel failed to render telemetry chart');
    expect(filteredBody.events[0]!.context).toEqual({ component: 'ObservabilityPanel' });

    const cliUiAll = await invokeCli([
      'errors',
      '--source',
      'ui',
      '--url',
      harness.url,
      '--json'
    ]);
    expect(cliUiAll.code).toBe(0);
    expect(cliUiAll.stderr).toEqual([]);
    const cliUiAllBody = JSON.parse(cliUiAll.stdout.join('\n')) as {
      events: DiagnosticEventRecord[];
    };
    expect(cliUiAllBody.events).toHaveLength(2);
    expect(cliUiAllBody.events.every((ev) => ev.source === 'ui')).toBe(true);

    const cliUiErrors = await invokeCli([
      'errors',
      '--source',
      'ui',
      '--level',
      'error',
      '--url',
      harness.url,
      '--json'
    ]);
    expect(cliUiErrors.code).toBe(0);
    expect(cliUiErrors.stderr).toEqual([]);
    const cliUiErrorsBody = JSON.parse(cliUiErrors.stdout.join('\n')) as {
      events: DiagnosticEventRecord[];
    };
    expect(cliUiErrorsBody.events).toEqual(filteredBody.events);
  });
});
