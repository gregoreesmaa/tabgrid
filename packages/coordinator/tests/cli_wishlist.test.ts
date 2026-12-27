import { afterEach, describe, expect, it, vi } from 'vitest';
import type {
  ClusterSnapshot,
  DeviceCapabilities,
  JobRecord,
  JobSpec,
  TaskRecord
} from '@tabgrid/protocol';

const mockRunTerminalWorker = vi.fn();

vi.mock('../src/node_worker.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/node_worker.js')>();
  return {
    ...actual,
    runTerminalWorker: (...args: unknown[]) => mockRunTerminalWorker(...args)
  };
});

import {
  buildFleetSummary,
  buildJobSpecFromFlags,
  buildTrainJobSpec,
  fetchJson,
  HttpStatusError,
  isTransientPollError,
  parseCliArgs,
  pollJobUntilTerminal,
  runCli,
  type CliIo
} from '../src/cli.js';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';

interface TestHarness {
  store: GridStore;
  server: CoordinatorServer;
  url: string;
  cleanup(): Promise<void>;
}

const activeHarnesses: TestHarness[] = [];

async function createHarness(): Promise<TestHarness> {
  const store = new GridStore(':memory:');
  const server = createCoordinatorServer({
    store,
    reaperIntervalMs: 0
  });
  const url = await server.start(0, '127.0.0.1');
  const harness: TestHarness = {
    store,
    server,
    url,
    async cleanup() {
      await server.stop();
      store.close();
    }
  };
  activeHarnesses.push(harness);
  return harness;
}

function createCapturedIo(
  overrides: Partial<CliIo> = {}
): { io: CliIo; stdout: string[]; stderr: string[] } {
  const stdout: string[] = [];
  const stderr: string[] = [];
  const io: CliIo = {
    stdout: (line) => stdout.push(line),
    stderr: (line) => stderr.push(line),
    readStdin: async () => '',
    env: {},
    ...overrides
  };
  return { io, stdout, stderr };
}

function makeCapabilities(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
    webgpu: true,
    shaderF16: true,
    maxBufferSize: 256 * 1024 * 1024,
    wasmSimd: true,
    cores: 8,
    memoryGb: 16,
    opfs: true,
    wakeLock: true,
    platform: 'macos',
    gpuVendor: 'Apple',
    gpuRenderer: 'Apple M3 Pro',
    cpuGflops: 120.5,
    gpuGflops: 4800.25,
    nativeGpuBackends: ['mlx', 'metal'],
    commandExec: true,
    tags: ['mlx', 'mac'],
    ...overrides
  };
}

function makeJob(id: string, status: JobRecord['status'] = 'running'): JobRecord {
  const now = Date.now();
  return {
    id,
    name: `job-${id}`,
    status,
    priority: 0,
    totalTasks: 1,
    pendingTasks: status === 'pending' ? 1 : 0,
    leasedTasks: status === 'running' ? 1 : 0,
    completedTasks: status === 'completed' ? 1 : 0,
    failedTasks: status === 'failed' ? 1 : 0,
    cancelledTasks: status === 'cancelled' ? 1 : 0,
    createdAt: now,
    updatedAt: now
  };
}

function makeTask(jobId: string, status: TaskRecord['status'] = 'leased'): TaskRecord {
  const now = Date.now();
  return {
    id: `task-${jobId}`,
    jobId,
    key: 'task-0',
    executor: 'command',
    payload: { command: 'python', args: ['train.py'] },
    assets: [],
    status,
    priority: 0,
    attempts: 1,
    maxAttempts: 3,
    timeoutMs: 300_000,
    progress: status === 'completed' ? 1 : 0.5,
    createdAt: now,
    updatedAt: now
  };
}

afterEach(async () => {
  vi.useRealTimers();
  mockRunTerminalWorker.mockReset();
  while (activeHarnesses.length > 0) {
    await activeHarnesses.pop()!.cleanup();
  }
});

describe('TW-4: pollJobUntilTerminal transient retry & exponential backoff', () => {
  it('recovers from consecutive 502/503/504 and network errors with 2s -> 4s -> 8s -> 15s backoff', async () => {
    const sleepCalls: number[] = [];
    let attempt = 0;

    const flakyFetch: typeof fetch = async () => {
      attempt += 1;
      if (attempt === 1) {
        return new Response(JSON.stringify({ error: 'Bad Gateway' }), { status: 502 });
      }
      if (attempt === 2) {
        return new Response(JSON.stringify({ error: 'Service Unavailable' }), { status: 503 });
      }
      if (attempt === 3) {
        const err = new TypeError('fetch failed', {
          cause: Object.assign(new Error('socket hang up'), { code: 'ECONNRESET' })
        });
        throw err;
      }
      if (attempt === 4) {
        const err = new Error('connect timeout');
        (err as NodeJS.ErrnoException).code = 'ETIMEDOUT';
        throw err;
      }
      if (attempt === 5) {
        return new Response(JSON.stringify({ error: 'Gateway Timeout' }), { status: 504 });
      }
      if (attempt === 6) {
        return new Response(
          JSON.stringify({ job: makeJob('job-blip', 'running'), tasks: [makeTask('job-blip', 'leased')] }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (attempt === 7) {
        // Counter must have reset after attempt 6 succeeded, so backoff starts at 2000ms again!
        return new Response(JSON.stringify({ error: 'Brief restart' }), { status: 503 });
      }
      return new Response(
        JSON.stringify({
          job: makeJob('job-blip', 'completed'),
          tasks: [makeTask('job-blip', 'completed')]
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    };

    const result = await pollJobUntilTerminal(
      flakyFetch,
      'http://127.0.0.1:8765',
      'job-blip',
      300,
      250,
      undefined,
      {
        sleepFn: async (ms) => {
          sleepCalls.push(ms);
        }
      }
    );

    expect(result.timedOut).toBe(false);
    expect(result.data.job.status).toBe('completed');
    expect(attempt).toBe(8);
    expect(sleepCalls).toEqual([2000, 4000, 8000, 15000, 15000, 250, 2000]);
  });

  it('aborts after exceeding max consecutive transient failures and fails immediately on non-transient 404', async () => {
    const sleepCalls: number[] = [];
    let calls503 = 0;

    const always503: typeof fetch = async () => {
      calls503 += 1;
      return new Response(JSON.stringify({ error: 'still down' }), { status: 503 });
    };

    await expect(
      pollJobUntilTerminal(always503, 'http://127.0.0.1:8765', 'job-dead', 3600, 100, undefined, {
        sleepFn: async (ms) => {
          sleepCalls.push(ms);
        }
      })
    ).rejects.toThrow('still down');

    expect(calls503).toBe(13);
    expect(sleepCalls).toEqual([
      2000, 4000, 8000, 15000, 15000, 15000, 15000, 15000, 15000, 15000, 15000, 15000
    ]);

    let calls404 = 0;
    const sleep404: number[] = [];
    const notFoundFetch: typeof fetch = async () => {
      calls404 += 1;
      return new Response(JSON.stringify({ error: 'Job not found' }), { status: 404 });
    };

    await expect(
      pollJobUntilTerminal(notFoundFetch, 'http://127.0.0.1:8765', 'missing', 60, 100, undefined, {
        sleepFn: async (ms) => {
          sleep404.push(ms);
        }
      })
    ).rejects.toThrow('Job not found');
    expect(calls404).toBe(1);
    expect(sleep404).toEqual([]);
  });

  it('recovers from transient 503 inside runCli wait using fake timers', async () => {
    vi.useFakeTimers();
    let count = 0;
    const fetchMock: typeof fetch = async () => {
      count += 1;
      if (count <= 2) {
        return new Response('Service Unavailable', { status: 503 });
      }
      return new Response(
        JSON.stringify({
          job: makeJob('job-cli-wait', 'completed'),
          tasks: [makeTask('job-cli-wait', 'completed')]
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    };

    const { io, stdout, stderr } = createCapturedIo({ fetchFn: fetchMock });
    const runPromise = runCli(
      ['wait', 'job-cli-wait', '--url', 'http://127.0.0.1:8765', '--timeout', '60', '--json'],
      io
    );

    await vi.advanceTimersByTimeAsync(2000);
    await vi.advanceTimersByTimeAsync(4000);
    const code = await runPromise;

    expect(code).toBe(0);
    expect(stderr).toEqual([]);
    const parsed = JSON.parse(stdout[0]!) as { job: JobRecord };
    expect(parsed.job.status).toBe('completed');
    expect(count).toBe(3);
  });
});

describe('TW-4: Cloudflare Access service-token header injection', () => {
  it('attaches CF-Access-Client-Id and CF-Access-Client-Secret from env and CLI flags in fetchJson and runCli', async () => {
    const seenHeaders: Array<Record<string, string>> = [];
    const spyingFetch: typeof fetch = async (_input, init) => {
      const h = new Headers(init?.headers);
      seenHeaders.push({
        id: h.get('cf-access-client-id') ?? '',
        secret: h.get('cf-access-client-secret') ?? '',
        auth: h.get('authorization') ?? ''
      });
      return new Response(JSON.stringify({ workers: [] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    };

    // 1. Direct fetchJson with explicit credentials
    await fetchJson(
      spyingFetch,
      'http://127.0.0.1:8765/api/workers',
      undefined,
      'tok-1',
      { clientId: 'direct-id', clientSecret: 'direct-secret' }
    );
    expect(seenHeaders[0]).toEqual({
      id: 'direct-id',
      secret: 'direct-secret',
      auth: 'Bearer tok-1'
    });

    // 2. Via runCli reading CF_ACCESS_CLIENT_ID / CF_ACCESS_CLIENT_SECRET from env
    {
      const { io, stderr } = createCapturedIo({
        fetchFn: spyingFetch,
        env: {
          CF_ACCESS_CLIENT_ID: 'env-client-id',
          CF_ACCESS_CLIENT_SECRET: 'env-client-secret'
        }
      });
      const code = await runCli(['nodes', '--url', 'https://grid.example.com', '--json'], io);
      expect(code).toBe(0);
      expect(stderr).toEqual([]);
      expect(seenHeaders[1]).toEqual({
        id: 'env-client-id',
        secret: 'env-client-secret',
        auth: ''
      });
    }

    // 3. CLI flags override env
    {
      const { io, stderr } = createCapturedIo({
        fetchFn: spyingFetch,
        env: {
          CF_ACCESS_CLIENT_ID: 'env-client-id',
          CF_ACCESS_CLIENT_SECRET: 'env-client-secret'
        }
      });
      const code = await runCli(
        [
          'nodes',
          '--url',
          'https://grid.example.com',
          '--cf-access-client-id',
          'flag-client-id',
          '--cf-access-client-secret',
          'flag-client-secret',
          '--json'
        ],
        io
      );
      expect(code).toBe(0);
      expect(stderr).toEqual([]);
      expect(seenHeaders[2]).toEqual({
        id: 'flag-client-id',
        secret: 'flag-client-secret',
        auth: ''
      });
    }

    // 4. Forwarded to runTerminalWorker on join
    mockRunTerminalWorker.mockResolvedValueOnce(undefined);
    {
      const { io, stderr } = createCapturedIo({
        env: {
          CF_ACCESS_CLIENT_ID: 'join-env-id',
          CF_ACCESS_CLIENT_SECRET: 'join-env-secret'
        }
      });
      const code = await runCli(['join', '--url', 'https://grid.example.com'], io);
      expect(code).toBe(0);
      expect(stderr).toEqual([]);
      expect(mockRunTerminalWorker).toHaveBeenCalledWith(
        expect.objectContaining({
          cfAccessClientId: 'join-env-id',
          cfAccessClientSecret: 'join-env-secret'
        })
      );
    }
  });
});

describe('TW-4: fleet, workers prune, reload flags, and --owner', () => {
  it('fleet --json returns online workers, CPU/GPU GFLOPS, capabilities, active jobs with owner, and queue depth', async () => {
    const harness = await createHarness();

    harness.store.registerWorker({
      id: 'wrk-mac',
      name: 'mac-studio',
      capabilities: makeCapabilities({ cpuGflops: 150.25, gpuGflops: 5200.5, cores: 12 })
    });
    harness.store.registerWorker({
      id: 'wrk-linux',
      name: 'linux-4080s',
      capabilities: makeCapabilities({
        platform: 'linux',
        gpuVendor: 'NVIDIA',
        gpuRenderer: 'RTX 4080 SUPER',
        cpuGflops: 210.75,
        gpuGflops: 12000.0,
        nativeGpuBackends: ['cuda'],
        tags: ['cuda']
      })
    });
    harness.store.registerWorker({
      id: 'wrk-dead',
      name: 'offline-box',
      capabilities: makeCapabilities({ cpuGflops: 999, gpuGflops: 999 })
    });
    harness.store.setWorkerOffline('wrk-dead');

    // Enqueue a job with --owner TW-4 and lease it, plus a completed job that should not be in activeJobs
    const enqueueCap = createCapturedIo();
    const enqueueCode = await runCli(
      [
        'enqueue',
        '--name',
        'vision-eval-batch',
        '--executor',
        'builtin-demo',
        '--owner',
        'TW-4',
        '--url',
        harness.url,
        '--json'
      ],
      enqueueCap.io
    );
    expect(enqueueCode).toBe(0);
    const created = JSON.parse(enqueueCap.stdout[0]!) as { job: JobRecord; tasks: TaskRecord[] };
    expect(created.job.metadata?.owner).toBe('TW-4');

    const completedJob = harness.store.createJob({
      name: 'already-finished',
      metadata: { owner: 'TW-0' },
      tasks: [{ executor: 'builtin-demo', payload: { demo: 'prime-sieve' } }]
    });
    const grant = harness.store.claimTask('wrk-mac');
    expect(grant).toBeDefined();
    // Complete whichever task was claimed and ensure we have 1 active + 1 completed
    if (grant!.task.jobId === completedJob.job.id) {
      harness.store.completeTask({
        taskId: grant!.task.id,
        workerId: 'wrk-mac',
        leaseToken: grant!.leaseToken,
        result: { ok: true }
      });
    } else {
      const secondGrant = harness.store.claimTask('wrk-linux');
      expect(secondGrant).toBeDefined();
      harness.store.completeTask({
        taskId: secondGrant!.task.id,
        workerId: 'wrk-linux',
        leaseToken: secondGrant!.leaseToken,
        result: { ok: true }
      });
    }

    const fleetJsonCap = createCapturedIo();
    const fleetJsonCode = await runCli(['fleet', '--url', harness.url, '--json'], fleetJsonCap.io);
    expect(fleetJsonCode).toBe(0);
    expect(fleetJsonCap.stderr).toEqual([]);

    const fleet = JSON.parse(fleetJsonCap.stdout[0]!) as ReturnType<typeof buildFleetSummary>;
    expect(fleet.onlineWorkers.map((w) => w.id).sort()).toEqual(['wrk-linux', 'wrk-mac']);
    expect(fleet.cpuGflops).toBe(361);
    expect(fleet.gpuGflops).toBe(17200.5);
    expect(fleet.onlineWorkers[0]!.capabilities).toBeDefined();
    expect(fleet.activeJobs).toHaveLength(1);
    expect(fleet.activeJobs[0]).toMatchObject({
      jobId: created.job.id,
      name: 'vision-eval-batch',
      owner: 'TW-4'
    });
    expect(['pending', 'running']).toContain(fleet.activeJobs[0]!.status);
    expect(fleet.queueDepth.activeJobs).toBe(1);
    expect(fleet.queueDepth.total).toBe(1);

    // Human-readable output also succeeds cleanly
    const fleetTextCap = createCapturedIo();
    const fleetTextCode = await runCli(['fleet', '--url', harness.url], fleetTextCap.io);
    expect(fleetTextCode).toBe(0);
    const report = fleetTextCap.stdout.join('\n');
    expect(report).toContain('Fleet: 2 online');
    expect(report).toContain('vision-eval-batch');
    expect(report).toContain('TW-4');
  });

  it('buildFleetSummary handles direct job.owner field if present on snapshot', () => {
    const now = Date.now();
    const snap = {
      timestamp: now,
      stats: {
        onlineWorkers: 1,
        busyWorkers: 0,
        totalJobs: 1,
        activeJobs: 1,
        pendingTasks: 1,
        leasedTasks: 0,
        completedTasks: 0,
        failedTasks: 0,
        cancelledTasks: 0
      },
      workers: [
        {
          id: 'w1',
          status: 'online' as const,
          capabilities: makeCapabilities({ cpuGflops: 50, gpuGflops: 100 }),
          completedTasks: 0,
          failedTasks: 0,
          lastHeartbeatAt: now,
          connectedAt: now
        }
      ],
      jobs: [
        {
          ...makeJob('j1', 'pending'),
          owner: 'agent-direct'
        } as JobRecord
      ],
      recentTasks: []
    } satisfies ClusterSnapshot;

    const summary = buildFleetSummary(snap);
    expect(summary.activeJobs[0]?.owner).toBe('agent-direct');
  });

  it('workers prune removes offline workers via POST /api/workers/prune while keeping online workers', async () => {
    const harness = await createHarness();
    harness.store.registerWorker({
      id: 'wrk-alive',
      name: 'alive',
      capabilities: makeCapabilities()
    });
    harness.store.registerWorker({
      id: 'wrk-stale-1',
      name: 'stale-1',
      capabilities: makeCapabilities()
    });
    harness.store.setWorkerOffline('wrk-stale-1');

    const { io, stdout, stderr } = createCapturedIo();
    const code = await runCli(['workers', 'prune', '--url', harness.url, '--json'], io);
    expect(code).toBe(0);
    expect(stderr).toEqual([]);
    const parsed = JSON.parse(stdout[0]!) as {
      ok: boolean;
      deletedCount: number;
      deletedWorkerIds: string[];
    };
    expect(parsed).toEqual({
      ok: true,
      deletedCount: 1,
      deletedWorkerIds: ['wrk-stale-1']
    });
    expect(harness.store.getWorker('wrk-alive')).not.toBeNull();
    expect(harness.store.getWorker('wrk-stale-1')).toBeNull();

    // Invalid subcommand fails cleanly
    const badCap = createCapturedIo();
    const badCode = await runCli(['workers', 'bogus'], badCap.io);
    expect(badCode).toBe(1);
    expect(badCap.stderr[0]).toContain('prune');
  });

  it('reload <workerId|all> [--when-idle] [--hard] sends whenIdle and mode in POST /api/workers/reload body', async () => {
    const requests: Array<{ url: string; body: Record<string, unknown> }> = [];
    const mockFetch: typeof fetch = async (input, init) => {
      requests.push({
        url: String(input),
        body: JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
      });
      const body = requests[requests.length - 1]!.body;
      return new Response(
        JSON.stringify({
          ok: true,
          ...(body.workerId ? { workerId: body.workerId } : {}),
          ...(body.reason ? { reason: body.reason } : {}),
          ...(body.whenIdle !== undefined ? { whenIdle: body.whenIdle } : {}),
          ...(body.mode !== undefined ? { mode: body.mode } : {}),
          buildVersion: 'v-test',
          deliveredAt: 123456
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    };

    // 1. Specific worker with --when-idle and --hard
    {
      const { io, stdout, stderr } = createCapturedIo({ fetchFn: mockFetch });
      const code = await runCli(
        ['reload', 'wrk-42', '--when-idle', '--hard', '--reason', 'upgrade', '--url', 'http://127.0.0.1:8765'],
        io
      );
      expect(code).toBe(0);
      expect(stderr).toEqual([]);
      expect(requests[0]).toEqual({
        url: 'http://127.0.0.1:8765/api/workers/reload',
        body: {
          workerId: 'wrk-42',
          reason: 'upgrade',
          whenIdle: true,
          mode: 'hard'
        }
      });
      expect(stdout[0]).toContain('worker wrk-42');
      expect(stdout[0]).toContain('when-idle');
      expect(stdout[0]).toContain('hard');
    }

    // 2. "all" omits workerId and still forwards --when-idle
    {
      const { io, stderr } = createCapturedIo({ fetchFn: mockFetch });
      const code = await runCli(
        ['reload', 'all', '--when-idle', '--url', 'http://127.0.0.1:8765', '--json'],
        io
      );
      expect(code).toBe(0);
      expect(stderr).toEqual([]);
      expect(requests[1]).toEqual({
        url: 'http://127.0.0.1:8765/api/workers/reload',
        body: {
          whenIdle: true
        }
      });
    }

    // 3. Rejects conflicting positional and --worker flag
    {
      const { io, stderr } = createCapturedIo({ fetchFn: mockFetch });
      const code = await runCli(['reload', 'wrk-1', '--worker', 'wrk-2'], io);
      expect(code).toBe(1);
      expect(stderr[0]).toContain('not both');
    }
  });

  it('attaches owner and metadata.owner via --owner on enqueue (flags and stdin) and train', async () => {
    const enqueueFlags = parseCliArgs([
      'enqueue',
      '--name',
      'owned-enqueue',
      '--executor',
      'builtin-demo',
      '--owner',
      'agent-alpha'
    ]);
    const enqueueSpec = buildJobSpecFromFlags(enqueueFlags.flags) as JobSpec & {
      owner?: string;
    };
    expect(enqueueSpec.owner).toBe('agent-alpha');
    expect(enqueueSpec.metadata?.owner).toBe('agent-alpha');

    const trainFlags = parseCliArgs([
      'train',
      '--cmd',
      'python train.py',
      '--owner',
      'agent-beta'
    ]);
    const trainSpec = buildTrainJobSpec(trainFlags.flags).spec as JobSpec & {
      owner?: string;
    };
    expect(trainSpec.owner).toBe('agent-beta');
    expect(trainSpec.metadata?.owner).toBe('agent-beta');

    // Stdin enqueue + train against a real coordinator
    const postedBodies: Array<Record<string, unknown>> = [];
    const spyingFetch: typeof fetch = async (input, init) => {
      if (String(input).endsWith('/api/jobs') && init?.method === 'POST') {
        postedBodies.push(JSON.parse(String(init.body)) as Record<string, unknown>);
      }
      return fetch(input, init);
    };
    const harness = await createHarness();

    const stdinCap = createCapturedIo({
      fetchFn: spyingFetch,
      readStdin: async () =>
        JSON.stringify({
          name: 'stdin-owned',
          tasks: [{ executor: 'builtin-demo', payload: { demo: 'prime-sieve' } }]
        })
    });
    const stdinCode = await runCli(
      ['enqueue', '-', '--owner', 'agent-stdin', '--url', harness.url, '--json'],
      stdinCap.io
    );
    expect(stdinCode).toBe(0);
    expect(postedBodies[0]?.owner).toBe('agent-stdin');
    expect((postedBodies[0]?.metadata as Record<string, unknown>)?.owner).toBe('agent-stdin');

    const trainCap = createCapturedIo({ fetchFn: spyingFetch });
    const trainCode = await runCli(
      ['train', '--cmd', 'python run.py', '--owner', 'agent-train', '--url', harness.url, '--json'],
      trainCap.io
    );
    expect(trainCode).toBe(0);
    expect(postedBodies[1]?.owner).toBe('agent-train');
    expect((postedBodies[1]?.metadata as Record<string, unknown>)?.owner).toBe('agent-train');

    // Empty --owner is rejected
    const badOwnerCap = createCapturedIo();
    const badOwnerCode = await runCli(
      ['train', '--cmd', 'python run.py', '--owner', '   '],
      badOwnerCap.io
    );
    expect(badOwnerCode).toBe(1);
    expect(badOwnerCap.stderr[0]).toContain('--owner');
  });
});

describe('TW-24: --ephemeral-id flag and HttpStatusError polling/logs hardening', () => {
  it('parses --ephemeral-id and forwards ephemeralId to runTerminalWorker on join and subscribe', async () => {
    const parsed = parseCliArgs(['join', '--ephemeral-id']);
    expect(parsed.flags['ephemeral-id']).toBe(true);

    mockRunTerminalWorker.mockResolvedValueOnce(0);
    {
      const { io, stderr } = createCapturedIo();
      const code = await runCli(['join', '--ephemeral-id', '--url', 'http://127.0.0.1:8765'], io);
      expect(code).toBe(0);
      expect(stderr).toEqual([]);
      expect(mockRunTerminalWorker).toHaveBeenCalledWith(
        expect.objectContaining({ ephemeralId: true })
      );
    }

    mockRunTerminalWorker.mockResolvedValueOnce(0);
    {
      const { io, stderr } = createCapturedIo();
      const code = await runCli(['subscribe', '--ephemeral-id', '--url', 'http://127.0.0.1:8765'], io);
      expect(code).toBe(0);
      expect(stderr).toEqual([]);
      expect(mockRunTerminalWorker).toHaveBeenCalledWith(
        expect.objectContaining({ ephemeralId: true })
      );
    }

    mockRunTerminalWorker.mockResolvedValueOnce(0);
    {
      const { io, stderr } = createCapturedIo();
      const code = await runCli(['join', '--url', 'http://127.0.0.1:8765'], io);
      expect(code).toBe(0);
      expect(stderr).toEqual([]);
      expect(mockRunTerminalWorker).toHaveBeenCalledWith(
        expect.objectContaining({ ephemeralId: false })
      );
    }
  });

  it('isTransientPollError rejects 400 and 404 HttpStatusError even when body/message mentions "network error"', async () => {
    expect(isTransientPollError(new HttpStatusError(400, 'network error in request payload'))).toBe(false);
    expect(isTransientPollError(new HttpStatusError(404, 'socket hang up or network error'))).toBe(false);
    expect(isTransientPollError(new HttpStatusError(502, 'Bad Gateway'))).toBe(true);
    expect(isTransientPollError(new HttpStatusError(503, 'Service Unavailable'))).toBe(true);
    expect(isTransientPollError(new HttpStatusError(504, 'Gateway Timeout'))).toBe(true);

    let calls400 = 0;
    const sleepCalls: number[] = [];
    const fetch400: typeof fetch = async () => {
      calls400 += 1;
      return new Response(JSON.stringify({ error: 'network error: malformed job id' }), {
        status: 400
      });
    };

    await expect(
      pollJobUntilTerminal(fetch400, 'http://127.0.0.1:8765', 'bad-id', 60, 100, undefined, {
        sleepFn: async (ms) => {
          sleepCalls.push(ms);
        }
      })
    ).rejects.toThrow('network error: malformed job id');
    expect(calls400).toBe(1);
    expect(sleepCalls).toEqual([]);
  });

  it('logs falls back to job lookup on 404 regardless of error text and fails immediately on 500 even with "not found"', async () => {
    const mockFetch404: typeof fetch = async (input) => {
      const url = String(input);
      if (url.endsWith('/api/tasks/job-abc/logs/live')) {
        return new Response(JSON.stringify({ error: 'unknown identifier' }), { status: 404 });
      }
      if (url.endsWith('/api/jobs/job-abc')) {
        return new Response(
          JSON.stringify({
            job: makeJob('job-abc', 'completed'),
            tasks: [makeTask('job-abc', 'completed')]
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.endsWith('/api/tasks/task-job-abc/logs/live')) {
        return new Response(
          JSON.stringify({
            taskId: 'task-job-abc',
            key: 'task-0',
            status: 'completed',
            live: false,
            logs: [],
            stdoutTail: 'hello-from-job-fallback'
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      return new Response('unexpected', { status: 500 });
    };

    const okCap = createCapturedIo({ fetchFn: mockFetch404 });
    const okCode = await runCli(['logs', 'job-abc', '--url', 'http://127.0.0.1:8765', '--json'], okCap.io);
    expect(okCode).toBe(0);
    expect(okCap.stderr).toEqual([]);
    expect(okCap.stdout[0]).toContain('hello-from-job-fallback');

    let calls500 = 0;
    const mockFetch500: typeof fetch = async () => {
      calls500 += 1;
      return new Response(JSON.stringify({ error: 'upstream database not found' }), {
        status: 500
      });
    };
    const errCap = createCapturedIo({ fetchFn: mockFetch500 });
    const errCode = await runCli(['logs', 'job-xyz', '--url', 'http://127.0.0.1:8765'], errCap.io);
    expect(errCode).toBe(1);
    expect(calls500).toBe(1);
    expect(errCap.stderr[0]).toContain('upstream database not found');
  });
});
