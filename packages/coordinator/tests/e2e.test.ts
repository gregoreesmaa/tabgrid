import { afterEach, describe, expect, it } from 'vitest';
import {
  GridClient,
  GridClientError,
  VolunteerNode,
  createDefaultRegistry,
  type ExecutorRegistry,
  type TaskExecutor
} from '@tabgrid/engine';
import {
  matchesRequirements,
  type DeviceCapabilities,
  type JobRecord,
  type TaskRecord
} from '@tabgrid/protocol';
import { formatNodesTable, runCli } from '../src/cli.js';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';

const M4_PRO_CAPS: DeviceCapabilities = {
  webgpu: true,
  shaderF16: true,
  maxBufferSize: 4 * 1024 * 1024 * 1024,
  wasmSimd: true,
  cores: 14,
  memoryGb: 48,
  opfs: true,
  wakeLock: true,
  platform: 'macos',
  gpuVendor: 'apple',
  gpuRenderer: 'm4-pro',
  npu: true,
  npuBackend: 'webnn-npu',
  diskQuotaBytes: 50e9,
  diskAvailableBytes: 20e9,
  cpuGflops: 120.5,
  gpuGflops: 8500,
  tags: ['gpu', 'npu', 'arm64']
};

const CPU_ONLY_CAPS: DeviceCapabilities = {
  webgpu: false,
  shaderF16: false,
  maxBufferSize: 0,
  wasmSimd: true,
  cores: 4,
  memoryGb: 8,
  opfs: true,
  wakeLock: false,
  platform: 'linux',
  gpuVendor: '',
  gpuRenderer: '',
  npu: false,
  diskQuotaBytes: 4e9,
  diskAvailableBytes: 2e9,
  cpuGflops: 18.2,
  gpuGflops: 0,
  tags: ['cpu']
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
    capabilities: DeviceCapabilities;
    registry?: ExecutorRegistry;
    maxConcurrency?: number;
    heartbeatIntervalMs?: number;
    pollMinBackoffMs?: number;
    pollMaxBackoffMs?: number;
  }
): VolunteerNode {
  return new VolunteerNode({
    client: new GridClient(url),
    registry: opts.registry ?? createDefaultRegistry(),
    workerId: opts.workerId,
    workerName: opts.workerName,
    maxConcurrency: opts.maxConcurrency ?? 1,
    useWakeLock: false,
    runBenchmarkOnProbe: false,
    heartbeatIntervalMs: opts.heartbeatIntervalMs ?? 15_000,
    pollMinBackoffMs: opts.pollMinBackoffMs ?? 20,
    pollMaxBackoffMs: opts.pollMaxBackoffMs ?? 80,
    probeFn: async () => ({
      ...opts.capabilities,
      tags: [...opts.capabilities.tags]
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

function decodeBase64Length(b64: string): number {
  return Buffer.from(b64, 'base64').byteLength;
}

afterEach(async () => {
  while (activeHarnesses.length > 0) {
    const harness = activeHarnesses.pop()!;
    await harness.cleanup();
  }
});

describe('TabGrid coordinator end-to-end integration & fault tolerance', () => {
  it('routes mixed capability tasks strictly to matching workers with verified outputs', async () => {
    const harness = await createHarness();
    const admin = new GridClient(harness.url);

    // First verify restricted tasks cannot be claimed by the CPU-only worker.
    const cpuProbeClient = new GridClient(harness.url);
    const gpuProbeWorker = await admin.register({
      id: 'wrk-m4-pro-probe',
      name: 'M4 Pro',
      capabilities: M4_PRO_CAPS
    });
    const cpuProbeWorker = await cpuProbeClient.register({
      id: 'wrk-cpu-probe',
      name: 'CPU Only',
      capabilities: CPU_ONLY_CAPS
    });

    const restrictedJob = await admin.createJob({
      name: 'restricted-check',
      tasks: [
        {
          key: 'req-webgpu',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 50 },
          requirements: { webgpu: true }
        },
        {
          key: 'req-npu',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 100 },
          requirements: { npu: true }
        },
        {
          key: 'req-gflops',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 200 },
          requirements: { minGpuGflops: 5000 }
        }
      ]
    });

    const deniedClaim = await cpuProbeClient.claimTask(cpuProbeWorker.id);
    expect(deniedClaim).toBeNull();

    // Also add CPU-only tasks to a separate mixed job while both VolunteerNodes run.
    const mixedJob = await admin.createJob({
      name: 'mixed-routing',
      tasks: [
        {
          key: 'gpu-1',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 100 },
          requirements: { webgpu: true, shaderF16: true }
        },
        {
          key: 'npu-1',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 150 },
          requirements: { npu: true }
        },
        {
          key: 'gflops-1',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 200 },
          requirements: { minGpuGflops: 5000 }
        },
        {
          key: 'cpu-1',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 50 }
        },
        {
          key: 'cpu-2',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 30 }
        }
      ]
    });

    // Mark probe registrations offline before starting live VolunteerNodes.
    await admin.setOffline(gpuProbeWorker.id);
    await cpuProbeClient.setOffline(cpuProbeWorker.id);

    const capsByWorkerId = new Map<string, DeviceCapabilities>([
      ['m4-pro-worker', M4_PRO_CAPS],
      ['cpu-only-worker', CPU_ONLY_CAPS]
    ]);

    const gpuNode = harness.addNode(
      makeVolunteer(harness.url, {
        workerId: 'm4-pro-worker',
        workerName: 'M4 Pro Node',
        capabilities: M4_PRO_CAPS
      })
    );
    const cpuNode = harness.addNode(
      makeVolunteer(harness.url, {
        workerId: 'cpu-only-worker',
        workerName: 'CPU Node',
        capabilities: CPU_ONLY_CAPS
      })
    );

    await Promise.all([gpuNode.subscribe(), cpuNode.subscribe()]);

    const [restrictedDone, mixedDone] = await Promise.all([
      waitForJobTerminal(harness.url, restrictedJob.job.id),
      waitForJobTerminal(harness.url, mixedJob.job.id)
    ]);

    expect(restrictedDone.job.status).toBe('completed');
    expect(mixedDone.job.status).toBe('completed');

    const expectedCounts: Record<string, number> = {
      'req-webgpu': 15,
      'req-npu': 25,
      'req-gflops': 46,
      'gpu-1': 25,
      'npu-1': 35,
      'gflops-1': 46,
      'cpu-1': 15,
      'cpu-2': 10
    };

    for (const task of [...restrictedDone.tasks, ...mixedDone.tasks]) {
      expect(task.status).toBe('completed');
      expect(task.workerId).toBeDefined();

      const workerCaps = capsByWorkerId.get(task.workerId!);
      expect(workerCaps).toBeDefined();
      expect(matchesRequirements(workerCaps!, task.requirements).ok).toBe(true);

      const res = task.result as { count: number; checksum: string; primesSample: number[] };
      expect(res.count).toBe(expectedCounts[task.key]);
      expect(res.checksum).toMatch(/^[0-9a-f]{8}$/);
      expect(res.primesSample[0]).toBe(2);
    }

    // Explicitly verify every restricted task ran only on m4-pro-worker.
    for (const key of ['req-webgpu', 'req-npu', 'req-gflops']) {
      const task = restrictedDone.tasks.find((t) => t.key === key)!;
      expect(task.workerId).toBe('m4-pro-worker');
    }
    for (const key of ['gpu-1', 'npu-1', 'gflops-1']) {
      const task = mixedDone.tasks.find((t) => t.key === key)!;
      expect(task.workerId).toBe('m4-pro-worker');
    }
  });

  it('executes builtin-demo mandelbrot-tile, prime-sieve, and matmul jobs and serves JSON + NDJSON results', async () => {
    const harness = await createHarness();
    const admin = new GridClient(harness.url);

    const node = harness.addNode(
      makeVolunteer(harness.url, {
        workerId: 'demo-worker',
        workerName: 'Demo Runner',
        capabilities: M4_PRO_CAPS,
        maxConcurrency: 1
      })
    );
    await node.subscribe();

    const mandelbrotJob = await admin.createJob({
      name: 'mandelbrot-2x2',
      tasks: [0, 1].flatMap((tileY) =>
        [0, 1].map((tileX) => ({
          key: `tile-${tileX}-${tileY}`,
          executor: 'builtin-demo' as const,
          payload: {
            demo: 'mandelbrot-tile',
            width: 16,
            height: 16,
            tileX,
            tileY,
            tilesX: 2,
            tilesY: 2,
            maxIter: 32
          }
        }))
      )
    });

    const primeJob = await admin.createJob({
      name: 'prime-sieve-1000',
      tasks: [
        {
          key: 'sieve-1',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 1000 }
        }
      ]
    });

    const matmulJob = await admin.createJob({
      name: 'matmul-16',
      tasks: [
        {
          key: 'matmul-1',
          executor: 'builtin-demo',
          payload: { demo: 'matmul', size: 16, seed: 42 }
        }
      ]
    });

    const [mandelDone, primeDone, matmulDone] = await Promise.all([
      waitForJobTerminal(harness.url, mandelbrotJob.job.id),
      waitForJobTerminal(harness.url, primeJob.job.id),
      waitForJobTerminal(harness.url, matmulJob.job.id)
    ]);

    expect(mandelDone.job.status).toBe('completed');
    expect(primeDone.job.status).toBe('completed');
    expect(matmulDone.job.status).toBe('completed');

    // Verify Mandelbrot results in both JSON and NDJSON formats.
    const mandelJsonRes = await fetch(
      `${harness.url}/api/jobs/${encodeURIComponent(mandelbrotJob.job.id)}/results`
    );
    expect(mandelJsonRes.status).toBe(200);
    const mandelJson = (await mandelJsonRes.json()) as {
      jobId: string;
      status: string;
      results: Array<{
        taskId: string;
        key: string;
        status: string;
        result: {
          width: number;
          height: number;
          checksum: string;
          histogram: number[];
          previewRgbaBase64: string;
        };
      }>;
    };
    expect(mandelJson.jobId).toBe(mandelbrotJob.job.id);
    expect(mandelJson.status).toBe('completed');
    expect(mandelJson.results).toHaveLength(4);

    for (const row of mandelJson.results) {
      expect(row.status).toBe('completed');
      expect(row.result.checksum).toMatch(/^[0-9a-f]{8}$/);
      expect(row.result.previewRgbaBase64.length).toBeGreaterThan(0);
      expect(decodeBase64Length(row.result.previewRgbaBase64)).toBe(16 * 16 * 4);
      const pixelSum = row.result.histogram.reduce((acc, n) => acc + n, 0);
      expect(pixelSum).toBe(16 * 16);
    }

    const mandelNdjsonRes = await fetch(
      `${harness.url}/api/jobs/${encodeURIComponent(mandelbrotJob.job.id)}/results?format=ndjson`
    );
    expect(mandelNdjsonRes.status).toBe(200);
    expect(mandelNdjsonRes.headers.get('content-type')).toContain('application/x-ndjson');
    const ndjsonText = (await mandelNdjsonRes.text()).trim();
    const ndjsonRows = ndjsonText.split('\n').map((line) => JSON.parse(line) as { taskId: string });
    expect(ndjsonRows).toHaveLength(4);
    expect(ndjsonRows.map((r) => r.taskId).sort()).toEqual(
      mandelJson.results.map((r) => r.taskId).sort()
    );

    // Verify prime-sieve results.
    const primeJson = (await (
      await fetch(`${harness.url}/api/jobs/${encodeURIComponent(primeJob.job.id)}/results`)
    ).json()) as {
      status: string;
      results: Array<{ result: { count: number; checksum: string; primesSample: number[] } }>;
    };
    expect(primeJson.status).toBe('completed');
    expect(primeJson.results[0]!.result.count).toBe(168);
    expect(primeJson.results[0]!.result.checksum).toMatch(/^[0-9a-f]{8}$/);
    expect(primeJson.results[0]!.result.primesSample.slice(0, 5)).toEqual([2, 3, 5, 7, 11]);

    // Verify matmul results.
    const matmulJson = (await (
      await fetch(`${harness.url}/api/jobs/${encodeURIComponent(matmulJob.job.id)}/results`)
    ).json()) as {
      status: string;
      results: Array<{
        result: { size: number; checksum: string; gflops: number; backend: string };
      }>;
    };
    expect(matmulJson.status).toBe('completed');
    expect(matmulJson.results[0]!.result.size).toBe(16);
    expect(matmulJson.results[0]!.result.checksum).toMatch(/^[0-9a-f]{8}$/);
    expect(matmulJson.results[0]!.result.gflops).toBeGreaterThan(0);
    expect(matmulJson.results[0]!.result.backend).toBe('cpu');
  });

  it('requeues an expired lease after worker silence so another worker completes it on attempt 2', async () => {
    const defaultLeaseMs = 120;
    const harness = await createHarness({
      defaultLeaseMs,
      workerOfflineMs: 10_000,
      reaperIntervalMs: 0
    });

    const clientA = new GridClient(harness.url);
    const clientB = new GridClient(harness.url);

    const workerA = await clientA.register({
      id: 'worker-a-silent',
      name: 'Silent Tab',
      capabilities: CPU_ONLY_CAPS
    });

    const created = await clientA.createJob({
      name: 'lease-recovery-job',
      tasks: [
        {
          key: 'prime-task',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 100 },
          maxAttempts: 2
        }
      ]
    });

    // Worker A claims the task and then stops responding completely.
    const leaseA = await clientA.claimTask(workerA.id);
    expect(leaseA).not.toBeNull();
    expect(leaseA!.task.attempts).toBe(1);

    // While Worker A's lease is live, Worker B cannot claim it.
    await clientB.register({
      id: 'worker-b-rescue',
      name: 'Rescue Tab',
      capabilities: CPU_ONLY_CAPS
    });
    expect(await clientB.claimTask('worker-b-rescue')).toBeNull();

    // Wait past defaultLeaseMs and trigger reapExpired().
    await sleep(defaultLeaseMs + 60);
    const reaped = harness.store.reapExpired();
    expect(reaped.expiredTasks).toContain(leaseA!.task.id);

    const afterReap = await getJobDetail(harness.url, created.job.id);
    expect(afterReap.tasks[0]!.status).toBe('pending');
    expect(afterReap.tasks[0]!.attempts).toBe(1);
    expect(afterReap.tasks[0]!.workerId).toBeUndefined();

    // Worker A's stale lease token is rejected with 409 Conflict.
    await expect(
      clientA.completeTask(
        {
          workerId: workerA.id,
          leaseToken: leaseA!.leaseToken,
          result: { count: 999 }
        },
        leaseA!.task.id
      )
    ).rejects.toMatchObject({
      name: 'GridClientError',
      status: 409
    } satisfies Partial<GridClientError>);

    // Worker B connects via real VolunteerNode and finishes the requeued task.
    const rescueNode = harness.addNode(
      makeVolunteer(harness.url, {
        workerId: 'worker-b-rescue',
        workerName: 'Rescue Tab',
        capabilities: CPU_ONLY_CAPS
      })
    );
    await rescueNode.subscribe();

    const finished = await waitForJobTerminal(harness.url, created.job.id);
    expect(finished.job.status).toBe('completed');
    expect(finished.tasks[0]!.status).toBe('completed');
    expect(finished.tasks[0]!.attempts).toBe(2);
    expect(finished.tasks[0]!.workerId).toBe('worker-b-rescue');
    expect((finished.tasks[0]!.result as { count: number }).count).toBe(25);
  });

  it('requeues retryable failures and immediately fails non-retryable failures', async () => {
    const harness = await createHarness();
    const client = new GridClient(harness.url);

    const worker = await client.register({
      id: 'fault-worker',
      name: 'Fault Worker',
      capabilities: CPU_ONLY_CAPS
    });

    // Retryable failure with maxAttempts: 2 -> requeued -> succeeds on attempt 2.
    const retryJob = await client.createJob({
      name: 'retryable-job',
      tasks: [
        {
          key: 'flaky-task',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 50 },
          maxAttempts: 2
        }
      ]
    });

    const lease1 = await client.claimTask(worker.id);
    expect(lease1).not.toBeNull();
    expect(lease1!.task.attempts).toBe(1);

    const failedRetryable = await client.failTask({
      workerId: worker.id,
      leaseToken: lease1!.leaseToken,
      error: 'transient timeout',
      retryable: true,
      durationMs: 12
    });
    expect(failedRetryable.status).toBe('pending');
    expect(failedRetryable.attempts).toBe(1);
    expect(failedRetryable.error).toBe('transient timeout');

    const lease2 = await client.claimTask(worker.id);
    expect(lease2).not.toBeNull();
    expect(lease2!.task.id).toBe(lease1!.task.id);
    expect(lease2!.task.attempts).toBe(2);

    await client.completeTask({
      workerId: worker.id,
      leaseToken: lease2!.leaseToken,
      result: { count: 15, ok: true },
      durationMs: 8
    });

    const retryDone = await getJobDetail(harness.url, retryJob.job.id);
    expect(retryDone.job.status).toBe('completed');
    expect(retryDone.tasks[0]!.status).toBe('completed');
    expect(retryDone.tasks[0]!.attempts).toBe(2);
    expect(retryDone.tasks[0]!.result).toEqual({ count: 15, ok: true });

    // Permanent failure via explicit failTask(retryable: false).
    const permJob = await client.createJob({
      name: 'permanent-failure-job',
      tasks: [
        {
          key: 'bad-task',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 50 },
          maxAttempts: 3
        }
      ]
    });

    const permLease = await client.claimTask(worker.id);
    expect(permLease).not.toBeNull();

    const failedPerm = await client.failTask({
      workerId: worker.id,
      leaseToken: permLease!.leaseToken,
      error: 'invalid kernel input',
      retryable: false
    });
    expect(failedPerm.status).toBe('failed');
    expect(failedPerm.attempts).toBe(1);
    expect(failedPerm.error).toBe('invalid kernel input');

    const permDone = await getJobDetail(harness.url, permJob.job.id);
    expect(permDone.job.status).toBe('failed');
    expect(permDone.job.failedTasks).toBe(1);
    expect(permDone.job.pendingTasks).toBe(0);

    // Permanent failure emitted from a VolunteerNode executor with retryable: false.
    const fatalRegistry = createDefaultRegistry();
    const fatalExecutor: TaskExecutor = {
      kind: 'js-module',
      async execute() {
        const err = new Error('unrecoverable payload error') as Error & { retryable: boolean };
        err.retryable = false;
        throw err;
      }
    };
    fatalRegistry.register(fatalExecutor);

    const fatalJob = await client.createJob({
      name: 'volunteer-permanent-failure',
      tasks: [
        {
          key: 'fatal-task',
          executor: 'js-module',
          payload: {},
          maxAttempts: 3
        }
      ]
    });

    const fatalNode = harness.addNode(
      makeVolunteer(harness.url, {
        workerId: 'fatal-node',
        workerName: 'Fatal Node',
        capabilities: CPU_ONLY_CAPS,
        registry: fatalRegistry
      })
    );
    await fatalNode.subscribe();

    const fatalDone = await waitForJobTerminal(harness.url, fatalJob.job.id);
    expect(fatalDone.job.status).toBe('failed');
    expect(fatalDone.tasks[0]!.status).toBe('failed');
    expect(fatalDone.tasks[0]!.attempts).toBe(1);
    expect(fatalDone.tasks[0]!.error).toContain('unrecoverable payload error');
  });

  it('drains in-flight work cleanly on drainAndStop and cancels pending jobs', async () => {
    const harness = await createHarness();
    const client = new GridClient(harness.url);

    let markStarted: (() => void) | undefined;
    const taskStarted = new Promise<void>((resolve) => {
      markStarted = resolve;
    });
    let releaseTask: ((value: unknown) => void) | undefined;
    const gate = new Promise<unknown>((resolve) => {
      releaseTask = resolve;
    });
    let seenAborted = false;
    let executions = 0;

    const slowRegistry = createDefaultRegistry();
    slowRegistry.register({
      kind: 'js-module',
      async execute(ctx) {
        executions += 1;
        markStarted?.();
        ctx.signal.addEventListener('abort', () => {
          seenAborted = true;
        });
        return gate;
      }
    });

    const job = await client.createJob({
      name: 'drain-and-cancel-job',
      tasks: [
        { key: 'task-1', executor: 'js-module', payload: { index: 1 } },
        { key: 'task-2', executor: 'js-module', payload: { index: 2 } }
      ]
    });

    const node = harness.addNode(
      makeVolunteer(harness.url, {
        workerId: 'drain-worker',
        workerName: 'Drain Worker',
        capabilities: CPU_ONLY_CAPS,
        registry: slowRegistry,
        maxConcurrency: 1
      })
    );
    await node.subscribe();

    await taskStarted;
    expect(executions).toBe(1);

    // Initiate graceful drain while task-1 is actively running.
    const drainPromise = node.drainAndStop();
    expect(node.getState()).toBe('draining');
    expect(seenAborted).toBe(false);

    // Finish task-1 and wait for drain to complete.
    releaseTask!({ completed: true, index: 1 });
    await drainPromise;

    expect(node.getState()).toBe('idle');
    expect(seenAborted).toBe(false);
    expect(executions).toBe(1);

    const afterDrain = await getJobDetail(harness.url, job.job.id);
    const task1 = afterDrain.tasks.find((t) => t.key === 'task-1')!;
    const task2 = afterDrain.tasks.find((t) => t.key === 'task-2')!;
    expect(task1.status).toBe('completed');
    expect(task1.result).toEqual({ completed: true, index: 1 });
    expect(task2.status).toBe('pending');
    expect(afterDrain.job.status).toBe('running');

    const offlineWorker = harness.store.getWorker('drain-worker');
    expect(offlineWorker?.status).toBe('offline');

    // Cancel the remaining pending task via POST /api/jobs/:id/cancel.
    const cancelRes = await fetch(
      `${harness.url}/api/jobs/${encodeURIComponent(job.job.id)}/cancel`,
      { method: 'POST' }
    );
    expect(cancelRes.status).toBe(200);
    const cancelBody = (await cancelRes.json()) as { ok: boolean; job: JobRecord };
    expect(cancelBody.ok).toBe(true);
    expect(cancelBody.job.status).toBe('cancelled');
    expect(cancelBody.job.cancelledTasks).toBe(1);
    expect(cancelBody.job.completedTasks).toBe(1);
    expect(cancelBody.job.pendingTasks).toBe(0);

    const afterCancel = await getJobDetail(harness.url, job.job.id);
    expect(afterCancel.tasks.find((t) => t.key === 'task-1')!.status).toBe('completed');
    expect(afterCancel.tasks.find((t) => t.key === 'task-2')!.status).toBe('cancelled');

    // Verify a fresh worker cannot claim cancelled tasks.
    const probe = await client.register({
      id: 'post-cancel-worker',
      name: 'Post Cancel',
      capabilities: CPU_ONLY_CAPS
    });
    expect(await client.claimTask(probe.id)).toBeNull();
  });

  it('runs the AI-first CLI end-to-end with --json output against a live VolunteerNode', async () => {
    const harness = await createHarness();
    const node = harness.addNode(
      makeVolunteer(harness.url, {
        workerId: 'cli-m4-pro',
        workerName: 'CLI M4 Pro',
        capabilities: M4_PRO_CAPS
      })
    );
    await node.subscribe();

    // 1. tabgrid nodes --json
    const nodesRes = await invokeCli(['nodes', '--url', harness.url, '--json']);
    expect(nodesRes.code).toBe(0);
    expect(nodesRes.stderr).toEqual([]);
    const nodesPayload = JSON.parse(nodesRes.stdout.join('\n')) as {
      workers: Array<{
        id: string;
        name?: string;
        status: string;
        capabilities: DeviceCapabilities;
      }>;
    };
    const reported = nodesPayload.workers.find((w) => w.id === 'cli-m4-pro');
    expect(reported).toBeDefined();
    expect(reported!.name).toBe('CLI M4 Pro');
    expect(reported!.capabilities.gpuVendor).toBe('apple');
    expect(reported!.capabilities.gpuRenderer).toBe('m4-pro');
    expect(reported!.capabilities.shaderF16).toBe(true);
    expect(reported!.capabilities.cores).toBe(14);
    expect(reported!.capabilities.memoryGb).toBe(48);
    expect(reported!.capabilities.diskQuotaBytes).toBe(50e9);
    expect(reported!.capabilities.diskAvailableBytes).toBe(20e9);
    expect(reported!.capabilities.npu).toBe(true);
    expect(reported!.capabilities.npuBackend).toBe('webnn-npu');
    expect(reported!.capabilities.cpuGflops).toBe(120.5);
    expect(reported!.capabilities.gpuGflops).toBe(8500);

    // Also verify human-readable table includes all hardware columns accurately.
    const table = formatNodesTable(nodesPayload.workers as Parameters<typeof formatNodesTable>[0]);
    for (const col of ['GPU', 'CORES', 'RAM', 'DISK', 'NPU', 'CPU/GPU GFLOPS']) {
      expect(table).toContain(col);
    }
    expect(table).toContain('apple/m4-pro (f16)');
    expect(table).toContain('14');
    expect(table).toContain('48GB');
    expect(table).toContain('webnn-npu');
    expect(table).toContain('120.5/8500.0');

    // 2. tabgrid enqueue --json
    const enqueueRes = await invokeCli([
      'enqueue',
      '--url',
      harness.url,
      '--name',
      'cli-test',
      '--executor',
      'builtin-demo',
      '--payload',
      '{"demo":"prime-sieve","start":2,"end":100}',
      '--json'
    ]);
    expect(enqueueRes.code).toBe(0);
    const enqueuePayload = JSON.parse(enqueueRes.stdout.join('\n')) as {
      job: JobRecord;
      tasks: TaskRecord[];
    };
    const jobId = enqueuePayload.job.id;
    expect(typeof jobId).toBe('string');
    expect(jobId.length).toBeGreaterThan(0);

    // 3. tabgrid wait <jobId> --timeout 10 --poll 100 --json
    const waitRes = await invokeCli([
      'wait',
      jobId,
      '--url',
      harness.url,
      '--timeout',
      '10',
      '--poll',
      '100',
      '--json'
    ]);
    expect(waitRes.code).toBe(0);
    const waitPayload = JSON.parse(waitRes.stdout.join('\n')) as {
      job: JobRecord;
      tasks: TaskRecord[];
    };
    expect(waitPayload.job.status).toBe('completed');
    expect(waitPayload.job.completedTasks).toBe(1);

    // 4. tabgrid results <jobId> --json
    const resultsRes = await invokeCli([
      'results',
      jobId,
      '--url',
      harness.url,
      '--json'
    ]);
    expect(resultsRes.code).toBe(0);
    const resultsPayload = JSON.parse(resultsRes.stdout.join('\n')) as {
      jobId: string;
      status: string;
      results: Array<{
        status: string;
        result: { count: number; checksum: string; primesSample: number[] };
      }>;
    };
    expect(resultsPayload.jobId).toBe(jobId);
    expect(resultsPayload.status).toBe('completed');
    expect(resultsPayload.results).toHaveLength(1);
    expect(resultsPayload.results[0]!.status).toBe('completed');
    expect(resultsPayload.results[0]!.result.count).toBe(25);
  });
});
