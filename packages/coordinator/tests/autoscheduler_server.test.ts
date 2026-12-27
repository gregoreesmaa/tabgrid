import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { DeviceCapabilities, WorkerRecord } from '@tabgrid/protocol';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';

const FAST_WEBGPU_CAPS: DeviceCapabilities = {
  webgpu: true,
  shaderF16: true,
  maxBufferSize: 512 * 1024 * 1024,
  wasmSimd: true,
  cores: 8,
  memoryGb: 16,
  opfs: true,
  wakeLock: true,
  platform: 'windows',
  gpuVendor: 'nvidia',
  gpuRenderer: 'rtx-4080',
  cpuGflops: 45,
  gpuGflops: 1200,
  commandExec: false,
  tags: ['browser', 'webgpu', 'fast']
};

const SWIFTSHADER_WEBGPU_CAPS: DeviceCapabilities = {
  webgpu: true,
  shaderF16: false,
  maxBufferSize: 128 * 1024 * 1024,
  wasmSimd: true,
  cores: 2,
  memoryGb: 4,
  opfs: true,
  wakeLock: false,
  platform: 'linux',
  gpuVendor: 'google',
  gpuRenderer: 'ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)))',
  cpuGflops: 4,
  gpuGflops: 2,
  commandExec: false,
  tags: ['browser', 'swiftshader']
};

const PYTHON_CLI_CAPS: DeviceCapabilities = {
  webgpu: false,
  shaderF16: false,
  maxBufferSize: 0,
  wasmSimd: true,
  cores: 16,
  memoryGb: 32,
  opfs: false,
  wakeLock: false,
  platform: 'linux',
  gpuVendor: 'nvidia',
  gpuRenderer: 'rtx-4090',
  cpuGflops: 90,
  gpuGflops: 1400,
  nativeGpuBackends: ['cuda'],
  mlFrameworks: ['pytorch-cuda'],
  commandExec: true,
  python: {
    path: '/usr/bin/python3',
    version: '3.11.8',
    packages: {
      torch: '2.4.0',
      numpy: '1.26.4'
    }
  },
  tags: ['cli', 'python', 'cuda']
};

async function registerWorkerViaHttp(
  baseUrl: string,
  id: string,
  name: string,
  capabilities: DeviceCapabilities
): Promise<WorkerRecord> {
  const res = await fetch(`${baseUrl}/api/workers/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id, name, capabilities })
  });
  expect(res.status).toBe(200);
  return (await res.json()) as WorkerRecord;
}

describe('Coordinator Auto-Scheduler HTTP APIs', () => {
  let store: GridStore;
  let coord: CoordinatorServer;
  let baseUrl: string;

  beforeEach(async () => {
    store = new GridStore(':memory:');
    coord = createCoordinatorServer({
      store,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    baseUrl = await coord.start(0, '127.0.0.1');
  });

  afterEach(async () => {
    await coord.stop();
    store.close();
  });

  it('POST /api/scheduler/plan predicts makespan speedup & straggler holds without mutating DB', async () => {
    await registerWorkerViaHttp(baseUrl, 'w-fast-gpu', 'Fast WebGPU', FAST_WEBGPU_CAPS);
    await registerWorkerViaHttp(baseUrl, 'w-swiftshader', 'Slow SwiftShader', SWIFTSHADER_WEBGPU_CAPS);
    await registerWorkerViaHttp(baseUrl, 'w-python-cli', 'Python CLI', PYTHON_CLI_CAPS);

    const jobSpec = {
      name: 'hetero-webgpu-plan',
      tasks: [0, 1, 2, 3].map((idx) => ({
        key: `tile-${idx}`,
        executor: 'webgpu-compute',
        entrypoint: '/assets/tile.wgsl',
        payload: { tile: idx, estimatedGflop: 200 },
        requirements: {
          webgpu: true,
          allowSoftwareWebGpu: true
        }
      }))
    };

    const planRes = await fetch(`${baseUrl}/api/scheduler/plan`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job: jobSpec })
    });
    expect(planRes.status).toBe(200);
    const body = (await planRes.json()) as {
      ok: boolean;
      plan: {
        predictedMakespanMs: number;
        fifoMakespanMs: number;
        speedupRatio: number;
        scheduledTaskCount: number;
        unschedulableTaskKeys: string[];
        workerAssignments: Array<{
          taskKey: string;
          workerId: string;
          startMs: number;
          endMs: number;
          durationMs: number;
        }>;
        stragglerHolds: Array<{
          taskKey: string;
          workerId: string;
          reason: string;
        }>;
      };
    };

    expect(body.ok).toBe(true);
    expect(body.plan.speedupRatio).toBeGreaterThanOrEqual(1.5);
    expect(body.plan.predictedMakespanMs).toBeLessThan(body.plan.fifoMakespanMs);
    expect(body.plan.scheduledTaskCount).toBe(4);
    expect(body.plan.unschedulableTaskKeys).toEqual([]);
    expect(body.plan.workerAssignments).toHaveLength(4);
    expect(body.plan.workerAssignments.every((a) => a.workerId === 'w-fast-gpu')).toBe(true);
    expect(body.plan.stragglerHolds.length).toBeGreaterThanOrEqual(1);
    expect(body.plan.stragglerHolds.some((h) => h.workerId === 'w-swiftshader')).toBe(true);

    // Bare JobSpec body (without `{ job: ... }` wrapper) also works.
    const bareRes = await fetch(`${baseUrl}/api/scheduler/plan`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(jobSpec)
    });
    expect(bareRes.status).toBe(200);
    const bareBody = (await bareRes.json()) as {
      ok: boolean;
      plan: { speedupRatio: number; workerAssignments: unknown[] };
    };
    expect(bareBody.ok).toBe(true);
    expect(bareBody.plan.speedupRatio).toBe(body.plan.speedupRatio);
    expect(bareBody.plan.workerAssignments).toHaveLength(4);

    // Zero DB mutation: GET /api/jobs remains empty.
    const jobsRes = await fetch(`${baseUrl}/api/jobs`);
    expect(jobsRes.status).toBe(200);
    expect((await jobsRes.json()) as { jobs: unknown[] }).toEqual({ jobs: [] });
    expect(store.listJobs()).toHaveLength(0);
  });

  it('returns 400 on invalid JobSpec and 405 with Allow headers for disallowed methods', async () => {
    const badWrapped = await fetch(`${baseUrl}/api/scheduler/plan`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job: { name: '', tasks: [] } })
    });
    expect(badWrapped.status).toBe(400);
    const badWrappedJson = (await badWrapped.json()) as { error: string };
    expect(badWrappedJson.error).toBeTruthy();

    const badBare = await fetch(`${baseUrl}/api/scheduler/plan`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'empty-tasks', tasks: [] })
    });
    expect(badBare.status).toBe(400);

    const badNullJob = await fetch(`${baseUrl}/api/scheduler/plan`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job: null })
    });
    expect(badNullJob.status).toBe(400);

    const getPlan = await fetch(`${baseUrl}/api/scheduler/plan`, { method: 'GET' });
    expect(getPlan.status).toBe(405);
    expect(getPlan.headers.get('allow')).toBe('POST');

    const postStats = await fetch(`${baseUrl}/api/scheduler/stats`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    expect(postStats.status).toBe(405);
    expect(postStats.headers.get('allow')).toBe('GET');
  });

  it('GET /api/scheduler/stats returns learned EWMA stats and activeWorkerCount', async () => {
    const fast = await registerWorkerViaHttp(baseUrl, 'w-stats-1', 'Stats Fast', FAST_WEBGPU_CAPS);
    const py = await registerWorkerViaHttp(baseUrl, 'w-stats-2', 'Stats Py', PYTHON_CLI_CAPS);
    await fetch(`${baseUrl}/api/workers/${py.id}/offline`, { method: 'POST' });

    const initialRes = await fetch(`${baseUrl}/api/scheduler/stats`);
    expect(initialRes.status).toBe(200);
    const initialBody = (await initialRes.json()) as {
      ok: boolean;
      stats: unknown[];
      activeWorkerCount: number;
    };
    expect(initialBody.ok).toBe(true);
    expect(initialBody.stats).toEqual([]);
    expect(initialBody.activeWorkerCount).toBe(1);

    // Enqueue 3 tasks, complete 2 with explicit durationMs, and fail 1.
    const createRes = await fetch(`${baseUrl}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'ewma-job',
        tasks: [0, 1, 2].map((i) => ({
          key: `t-${i}`,
          executor: 'webgpu-compute',
          entrypoint: '/assets/infer.wgsl',
          payload: { profile: 'model-v2', idx: i },
          maxAttempts: 1
        }))
      })
    });
    expect(createRes.status).toBe(201);

    for (const durationMs of [120, 200]) {
      const claimRes = await fetch(`${baseUrl}/api/workers/${fast.id}/claim`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({})
      });
      expect(claimRes.status).toBe(200);
      const { lease } = (await claimRes.json()) as {
        lease: { task: { id: string }; leaseToken: string };
      };
      const completeRes = await fetch(`${baseUrl}/api/tasks/${lease.task.id}/complete`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          workerId: fast.id,
          leaseToken: lease.leaseToken,
          result: { ok: true },
          durationMs
        })
      });
      expect(completeRes.status).toBe(200);
    }

    const failClaimRes = await fetch(`${baseUrl}/api/workers/${fast.id}/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    expect(failClaimRes.status).toBe(200);
    const { lease: failLease } = (await failClaimRes.json()) as {
      lease: { task: { id: string }; leaseToken: string };
    };
    const failRes = await fetch(`${baseUrl}/api/tasks/${failLease.task.id}/fail`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: fast.id,
        leaseToken: failLease.leaseToken,
        error: 'synthetic failure',
        retryable: false
      })
    });
    expect(failRes.status).toBe(200);

    const statsRes = await fetch(`${baseUrl}/api/scheduler/stats`);
    expect(statsRes.status).toBe(200);
    const statsBody = (await statsRes.json()) as {
      ok: boolean;
      activeWorkerCount: number;
      stats: Array<{
        workerId: string;
        executor: string;
        profile: string;
        ewmaDurationMs: number;
        sampleCount: number;
        failEwma: number;
        updatedAt: number;
      }>;
    };
    expect(statsBody.ok).toBe(true);
    expect(statsBody.activeWorkerCount).toBe(1);
    expect(statsBody.stats).toHaveLength(1);
    expect(statsBody.stats[0]!.workerId).toBe(fast.id);
    expect(statsBody.stats[0]!.executor).toBe('webgpu-compute');
    expect(statsBody.stats[0]!.profile).toBe('model-v2');
    expect(statsBody.stats[0]!.sampleCount).toBe(2);
    expect(statsBody.stats[0]!.ewmaDurationMs).toBeGreaterThan(120);
    expect(statsBody.stats[0]!.ewmaDurationMs).toBeLessThanOrEqual(200);
    expect(statsBody.stats[0]!.failEwma).toBeGreaterThan(0);

    // Optional workerId query filter excludes unrelated workers.
    const filteredEmpty = await fetch(`${baseUrl}/api/scheduler/stats?workerId=missing-worker`);
    expect(filteredEmpty.status).toBe(200);
    expect((await filteredEmpty.json()) as { stats: unknown[] }).toMatchObject({ stats: [] });
  });

  it('POST /api/workers/:id/heartbeat validates and persists top-level cachedAssetHashes', async () => {
    const worker = await registerWorkerViaHttp(
      baseUrl,
      'w-cache',
      'Cache Node',
      FAST_WEBGPU_CAPS
    );

    const hb1 = await fetch(`${baseUrl}/api/workers/${worker.id}/heartbeat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        cachedAssetHashes: ['AABBCCDD11223344', '0123456789abcdef']
      })
    });
    expect(hb1.status).toBe(200);
    const hb1Body = (await hb1.json()) as { ok: boolean; worker: WorkerRecord };
    expect(hb1Body.ok).toBe(true);
    expect(hb1Body.worker.capabilities.cachedAssetHashes).toEqual([
      'aabbccdd11223344',
      '0123456789abcdef'
    ]);

    const hb2 = await fetch(`${baseUrl}/api/workers/${worker.id}/heartbeat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        cachedAssetHashes: ['deadbeefcafebabe']
      })
    });
    expect(hb2.status).toBe(200);
    const hb2Body = (await hb2.json()) as { ok: boolean; worker: WorkerRecord };
    expect(hb2Body.worker.capabilities.cachedAssetHashes).toEqual([
      'deadbeefcafebabe'
    ]);

    const workersRes = await fetch(`${baseUrl}/api/workers`);
    expect(workersRes.status).toBe(200);
    const workersBody = (await workersRes.json()) as { workers: WorkerRecord[] };
    expect(workersBody.workers[0]!.capabilities.cachedAssetHashes).toEqual([
      'deadbeefcafebabe'
    ]);

    // Sending heartbeat without cachedAssetHashes preserves existing hashes.
    const hbPreserve = await fetch(`${baseUrl}/api/workers/${worker.id}/heartbeat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    expect(hbPreserve.status).toBe(200);
    const hbPreserveBody = (await hbPreserve.json()) as { ok: boolean; worker: WorkerRecord };
    expect(hbPreserveBody.worker.capabilities.cachedAssetHashes).toEqual([
      'deadbeefcafebabe'
    ]);

    // Sending cachedAssetHashes: [] authoritatively clears evicted hashes.
    const hbClear = await fetch(`${baseUrl}/api/workers/${worker.id}/heartbeat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        cachedAssetHashes: []
      })
    });
    expect(hbClear.status).toBe(200);
    const hbClearBody = (await hbClear.json()) as { ok: boolean; worker: WorkerRecord };
    expect(hbClearBody.worker.capabilities.cachedAssetHashes).toEqual([]);

    const badHex = await fetch(`${baseUrl}/api/workers/${worker.id}/heartbeat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        cachedAssetHashes: ['not-hex!']
      })
    });
    expect(badHex.status).toBe(400);

    const badShort = await fetch(`${baseUrl}/api/workers/${worker.id}/heartbeat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        cachedAssetHashes: ['abcd']
      })
    });
    expect(badShort.status).toBe(400);

    const badNonArray = await fetch(`${baseUrl}/api/workers/${worker.id}/heartbeat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        cachedAssetHashes: 'aabbccdd'
      })
    });
    expect(badNonArray.status).toBe(400);
  });

  it('POST /api/jobs with multi-backend defaultVariants materializes selectedVariantId per worker on claim', async () => {
    const pyWorker = await registerWorkerViaHttp(
      baseUrl,
      'w-var-python',
      'Python CLI Node',
      PYTHON_CLI_CAPS
    );
    const gpuWorker = await registerWorkerViaHttp(
      baseUrl,
      'w-var-webgpu',
      'WebGPU Browser Node',
      FAST_WEBGPU_CAPS
    );

    const createRes = await fetch(`${baseUrl}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'multi-backend-variants',
        defaultVariants: [
          {
            id: 'python-cuda',
            label: 'Python CUDA CLI',
            executor: 'command',
            payload: { command: 'python3', args: ['run_shard.py'] },
            requirements: { requireCommand: true, requireNativeGpu: true },
            speedMultiplier: 1.2
          },
          {
            id: 'webgpu-shader',
            label: 'WebGPU Browser Compute',
            executor: 'webgpu-compute',
            entrypoint: '/assets/shard.wgsl',
            payload: { workgroupSize: 64 },
            requirements: { webgpu: true },
            speedMultiplier: 1.0
          }
        ],
        tasks: [
          { key: 'shard-0', executor: 'webgpu-compute', payload: { shard: 0 } },
          { key: 'shard-1', executor: 'webgpu-compute', payload: { shard: 1 } }
        ]
      })
    });
    expect(createRes.status).toBe(201);

    const pyClaimRes = await fetch(`${baseUrl}/api/workers/${pyWorker.id}/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    expect(pyClaimRes.status).toBe(200);
    const { lease: pyLease } = (await pyClaimRes.json()) as {
      lease: {
        task: {
          id: string;
          executor: string;
          selectedVariantId?: string;
          payload: Record<string, unknown>;
        };
      };
    };
    expect(pyLease.task.selectedVariantId).toBe('python-cuda');
    expect(pyLease.task.executor).toBe('command');
    expect(pyLease.task.payload.command).toBe('python3');
    expect(pyLease.task.payload.args).toEqual(['run_shard.py']);

    const gpuClaimRes = await fetch(`${baseUrl}/api/workers/${gpuWorker.id}/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    expect(gpuClaimRes.status).toBe(200);
    const { lease: gpuLease } = (await gpuClaimRes.json()) as {
      lease: {
        task: {
          id: string;
          executor: string;
          entrypoint?: string;
          selectedVariantId?: string;
          payload: Record<string, unknown>;
        };
      };
    };
    expect(gpuLease.task.selectedVariantId).toBe('webgpu-shader');
    expect(gpuLease.task.executor).toBe('webgpu-compute');
    expect(gpuLease.task.entrypoint).toBe('/assets/shard.wgsl');
    expect(gpuLease.task.payload.workgroupSize).toBe(64);
  });

  it('includes selectedVariantId in task.leased SSE events when a variant is selected', async () => {
    const pyWorker = await registerWorkerViaHttp(
      baseUrl,
      'w-sse-py',
      'SSE Python CLI',
      PYTHON_CLI_CAPS
    );

    const createRes = await fetch(`${baseUrl}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'sse-variant-job',
        defaultVariants: [
          {
            id: 'python-cuda',
            executor: 'command',
            payload: { command: 'python3', args: ['run.py'] },
            requirements: { requireCommand: true, requireNativeGpu: true }
          }
        ],
        tasks: [{ key: 't-sse-0', executor: 'webgpu-compute', payload: { idx: 0 } }]
      })
    });
    expect(createRes.status).toBe(201);

    const ac = new AbortController();
    const sseRes = await fetch(`${baseUrl}/api/events`, { signal: ac.signal });
    const reader = sseRes.body!.getReader();
    const decoder = new TextDecoder();
    await reader.read(); // Consume initial snapshot event.

    const claimRes = await fetch(`${baseUrl}/api/workers/${pyWorker.id}/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    expect(claimRes.status).toBe(200);

    let sseBuf = '';
    while (!sseBuf.includes('event: job.updated')) {
      const chunk = await reader.read();
      if (chunk.done) {
        break;
      }
      sseBuf += decoder.decode(chunk.value);
    }
    ac.abort();

    expect(sseBuf).toContain('event: task.leased');
    const leasedMatch = sseBuf.match(/event: task\.leased\ndata: ([^\n]+)/);
    expect(leasedMatch).not.toBeNull();
    const leasedEvent = JSON.parse(leasedMatch![1]!) as {
      type: string;
      data: { taskId: string; selectedVariantId?: string };
    };
    expect(leasedEvent.data.selectedVariantId).toBe('python-cuda');
  });
});
