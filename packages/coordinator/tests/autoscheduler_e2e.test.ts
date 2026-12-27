import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type {
  DeviceCapabilities,
  JobRecord,
  JobSpec,
  MakespanPlanResult,
  TaskRecord,
  WorkerRecord
} from '@tabgrid/protocol';
import { TabGridHttpClient, TabGridMcpServer, type JsonRpcResponse } from '../../mcp/src/index.js';
import {
  createCoordinatorServer,
  GridStore,
  type CoordinatorServer
} from '../src/index.js';

interface EphemeralCoordinatorHandle {
  store: GridStore;
  server: CoordinatorServer;
  url: string;
  assetsDir: string;
  stop(): Promise<void>;
}

const activeHandles: EphemeralCoordinatorHandle[] = [];

async function startCoordinatorServer(opts: {
  dbPath: string;
  port: number;
  assetsDir: string;
}): Promise<EphemeralCoordinatorHandle> {
  const store = new GridStore(opts.dbPath, { startupGraceMs: 0 });
  const server = createCoordinatorServer({
    store,
    assetsDir: opts.assetsDir,
    reaperIntervalMs: 0,
    sseKeepaliveMs: 0
  });
  const url = await server.start(opts.port, '127.0.0.1');
  const handle: EphemeralCoordinatorHandle = {
    store,
    server,
    url,
    assetsDir: opts.assetsDir,
    async stop() {
      await server.stop();
      store.close();
      await rm(opts.assetsDir, { recursive: true, force: true });
    }
  };
  activeHandles.push(handle);
  return handle;
}

async function createEphemeralCoordinator(): Promise<EphemeralCoordinatorHandle> {
  const tempDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-autoscheduler-e2e-'));
  await mkdir(tempDir, { recursive: true });
  return startCoordinatorServer({
    dbPath: ':memory:',
    port: 0,
    assetsDir: tempDir
  });
}

const FAST_DESKTOP_WEBGPU_CAPS: DeviceCapabilities = {
  webgpu: true,
  shaderF16: true,
  maxBufferSize: 1024 * 1024 * 1024,
  wasmSimd: true,
  cores: 8,
  memoryGb: 8,
  opfs: true,
  wakeLock: true,
  platform: 'windows',
  gpuVendor: 'nvidia',
  gpuRenderer: 'NVIDIA RTX 4070',
  cpuGflops: 65,
  gpuGflops: 1460,
  commandExec: false,
  tags: ['browser', 'webgpu', 'desktop']
};

const SLOW_SWIFTSHADER_CAPS: DeviceCapabilities = {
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
  gpuGflops: 1.52,
  commandExec: false,
  tags: ['browser', 'swiftshader']
};

const PYTHON_MPS_CLI_CAPS: DeviceCapabilities = {
  webgpu: false,
  shaderF16: false,
  maxBufferSize: 0,
  wasmSimd: true,
  cores: 12,
  memoryGb: 32,
  opfs: false,
  wakeLock: false,
  platform: 'macos',
  gpuVendor: 'apple',
  gpuRenderer: 'Apple M3 Pro',
  cpuGflops: 110,
  gpuGflops: 3400,
  nativeGpuBackends: ['mps'],
  mlFrameworks: ['pytorch-mps'],
  commandExec: true,
  python: {
    path: '/usr/bin/python3',
    version: '3.12.2',
    packages: {
      torch: '2.5.0',
      numpy: '2.1.0'
    }
  },
  tags: ['python', 'cli', 'mps']
};

async function registerWorker(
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

async function uploadBinaryAsset(
  baseUrl: string,
  filename: string,
  bytes: Buffer
): Promise<{
  sha256: string;
  bytes: number;
  url: string;
  deduplicated: boolean;
}> {
  const res = await fetch(
    `${baseUrl}/api/assets?filename=${encodeURIComponent(filename)}`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: bytes
    }
  );
  expect(res.status).toBe(201);
  return (await res.json()) as {
    sha256: string;
    bytes: number;
    url: string;
    deduplicated: boolean;
  };
}

async function registerHeterogeneousFleetWithCachedAsset(baseUrl: string): Promise<{
  fastWebGpu: WorkerRecord;
  swiftShader: WorkerRecord;
  pythonCli: WorkerRecord;
  asset: { sha256: string; bytes: number; url: string; deduplicated: boolean };
  payloadBytes: Buffer;
}> {
  const fastWebGpu = await registerWorker(
    baseUrl,
    'w-fast-webgpu',
    'Desktop WebGPU 4070',
    FAST_DESKTOP_WEBGPU_CAPS
  );
  const swiftShader = await registerWorker(
    baseUrl,
    'w-swiftshader',
    'Software SwiftShader Tab',
    SLOW_SWIFTSHADER_CAPS
  );
  const pythonCli = await registerWorker(
    baseUrl,
    'w-python-mps',
    'MacBook Python MPS CLI',
    PYTHON_MPS_CLI_CAPS
  );

  const payloadBytes = Buffer.from('tabgrid-model-weights-v2-binary-payload-0123456789abcdef', 'utf8');
  const asset = await uploadBinaryAsset(baseUrl, 'weights.bin', payloadBytes);
  const expectedSha = createHash('sha256').update(payloadBytes).digest('hex');
  expect(asset.sha256).toBe(expectedSha);
  expect(asset.url).toBe(`/api/assets/cas/${expectedSha}`);

  const hbRes = await fetch(`${baseUrl}/api/workers/${fastWebGpu.id}/heartbeat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      cachedAssetHashes: [asset.sha256]
    })
  });
  expect(hbRes.status).toBe(200);
  const hbBody = (await hbRes.json()) as { ok: boolean; worker: WorkerRecord };
  expect(hbBody.ok).toBe(true);
  expect(hbBody.worker.capabilities.cachedAssetHashes).toEqual([asset.sha256]);

  return { fastWebGpu, swiftShader, pythonCli, asset, payloadBytes };
}

function parseMcpToolPayload<T>(res: JsonRpcResponse | null): T {
  expect(res).not.toBeNull();
  expect(res?.error).toBeUndefined();
  const result = res?.result as {
    content: Array<{ type: string; text: string }>;
    isError?: boolean;
  };
  expect(result.isError).toBeUndefined();
  expect(result.content[0]?.type).toBe('text');
  return JSON.parse(result.content[0]!.text) as T;
}

function buildMultiShardGpuInferJob(asset: {
  sha256: string;
  bytes: number;
  url: string;
}): JobSpec {
  return {
    name: 'northstar-gpu-infer-sweep',
    defaultScheduling: {
      profile: 'gpu-infer'
    },
    defaultAssets: [
      {
        id: 'model-weights',
        url: asset.url,
        sha256: asset.sha256,
        sizeBytes: asset.bytes
      }
    ],
    tasks: Array.from({ length: 6 }, (_, idx) => ({
      key: `shard-${idx}`,
      executor: 'webgpu-compute',
      entrypoint: '/assets/infer.wgsl',
      payload: {
        shard: idx,
        estimatedGflop: 200
      },
      requirements: {
        webgpu: true,
        allowSoftwareWebGpu: true
      }
    }))
  };
}

function buildMultiBackendVariantsJob(asset: {
  sha256: string;
  bytes: number;
  url: string;
}): JobSpec {
  return {
    name: 'hybrid-python-webgpu-infer',
    defaultAssets: [
      {
        id: 'shared-weights',
        url: asset.url,
        sha256: asset.sha256,
        sizeBytes: asset.bytes
      }
    ],
    defaultVariants: [
      {
        id: 'python-ml',
        label: 'Native Python MPS CLI',
        executor: 'command',
        entrypoint: 'scripts/infer.py',
        payload: {
          command: 'python3',
          args: ['scripts/infer.py'],
          estimatedGflop: 200
        },
        requirements: {
          requireCommand: true,
          tags: ['python']
        },
        speedMultiplier: 2.0
      },
      {
        id: 'gpu-infer',
        label: 'Browser WebGPU JS Module',
        executor: 'js-module',
        entrypoint: '/assets/infer_webgpu.js',
        payload: {
          backend: 'webgpu',
          estimatedGflop: 200
        },
        requirements: {
          webgpu: true,
          allowSoftwareWebGpu: true
        },
        speedMultiplier: 1.0
      }
    ],
    tasks: [
      { key: 'task-0', executor: 'js-module', payload: { item: 0 } },
      { key: 'task-1', executor: 'js-module', payload: { item: 1 } }
    ]
  };
}

afterEach(async () => {
  while (activeHandles.length > 0) {
    const handle = activeHandles.pop()!;
    await handle.stop();
  }
});

describe('TabGrid Auto-Scheduler cross-package E2E integration', () => {
  it('registers a heterogeneous 3-worker fleet, uploads a CAS binary asset, and persists cache-affinity heartbeats', async () => {
    const coord = await createEphemeralCoordinator();
    const { fastWebGpu, swiftShader, pythonCli, asset, payloadBytes } =
      await registerHeterogeneousFleetWithCachedAsset(coord.url);

    // Verify CAS asset bytes can be downloaded cleanly over HTTP.
    const assetRes = await fetch(`${coord.url}${asset.url}`);
    expect(assetRes.status).toBe(200);
    const downloaded = Buffer.from(await assetRes.arrayBuffer());
    expect(downloaded).toEqual(payloadBytes);

    // Verify all 3 diverse workers and cachedAssetHashes persist via GET /api/workers.
    const workersRes = await fetch(`${coord.url}/api/workers`);
    expect(workersRes.status).toBe(200);
    const { workers } = (await workersRes.json()) as { workers: WorkerRecord[] };
    expect(workers).toHaveLength(3);

    const byId = new Map(workers.map((w) => [w.id, w]));
    expect(byId.get(fastWebGpu.id)?.capabilities.gpuGflops).toBe(1460);
    expect(byId.get(fastWebGpu.id)?.capabilities.shaderF16).toBe(true);
    expect(byId.get(fastWebGpu.id)?.capabilities.memoryGb).toBe(8);
    expect(byId.get(fastWebGpu.id)?.capabilities.cachedAssetHashes).toEqual([asset.sha256]);

    expect(byId.get(swiftShader.id)?.capabilities.gpuGflops).toBe(1.52);
    expect(byId.get(swiftShader.id)?.capabilities.gpuRenderer).toContain('SwiftShader');

    expect(byId.get(pythonCli.id)?.capabilities.commandExec).toBe(true);
    expect(byId.get(pythonCli.id)?.capabilities.tags).toEqual(['python', 'cli', 'mps']);
    expect(byId.get(pythonCli.id)?.capabilities.gpuGflops).toBe(3400);
    expect(byId.get(pythonCli.id)?.capabilities.nativeGpuBackends).toEqual(['mps']);
  });

  it('plans multi-shard gpu-infer makespan via HTTP POST /api/scheduler/plan and MCP tabgrid_plan_job with zero DB mutation', async () => {
    const coord = await createEphemeralCoordinator();
    const { asset } = await registerHeterogeneousFleetWithCachedAsset(coord.url);
    const jobSpec = buildMultiShardGpuInferJob(asset);

    // 1) Direct HTTP dry-run planner.
    const httpPlanRes = await fetch(`${coord.url}/api/scheduler/plan`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job: jobSpec })
    });
    expect(httpPlanRes.status).toBe(200);
    const httpBody = (await httpPlanRes.json()) as {
      ok: boolean;
      plan: MakespanPlanResult;
    };
    expect(httpBody.ok).toBe(true);
    expect(httpBody.plan.predictedMakespanMs).toBeLessThan(httpBody.plan.fifoMakespanMs);
    expect(httpBody.plan.speedupRatio).toBeGreaterThanOrEqual(1.5);
    expect(httpBody.plan.scheduledTaskCount).toBe(6);
    expect(httpBody.plan.unschedulableTaskKeys).toEqual([]);
    expect(httpBody.plan.workerAssignments).toHaveLength(6);
    expect(
      httpBody.plan.workerAssignments.every((a) => a.workerId === 'w-fast-webgpu')
    ).toBe(true);
    expect(
      httpBody.plan.stragglerHolds.some((h) => h.workerId === 'w-swiftshader')
    ).toBe(true);

    // 2) MCP tabgrid_plan_job against the live HTTP coordinator.
    const mcp = new TabGridMcpServer({
      client: new TabGridHttpClient({ baseUrl: coord.url })
    });
    const mcpRes = await mcp.handleMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: {
        name: 'tabgrid_plan_job',
        arguments: {
          name: jobSpec.name,
          profile: 'gpu-infer',
          defaultAssets: jobSpec.defaultAssets,
          tasks: jobSpec.tasks
        }
      }
    });
    const mcpBody = parseMcpToolPayload<{
      ok: boolean;
      plan: MakespanPlanResult;
    }>(mcpRes);
    expect(mcpBody.ok).toBe(true);
    expect(mcpBody.plan.predictedMakespanMs).toBeLessThan(mcpBody.plan.fifoMakespanMs);
    expect(mcpBody.plan.speedupRatio).toBeGreaterThanOrEqual(1.5);
    expect(mcpBody.plan.scheduledTaskCount).toBe(6);
    expect(mcpBody.plan.unschedulableTaskKeys).toEqual([]);
    expect(mcpBody.plan.predictedMakespanMs).toBeCloseTo(
      httpBody.plan.predictedMakespanMs,
      3
    );

    // 3) Zero DB mutation check via GET /api/jobs.
    const jobsRes = await fetch(`${coord.url}/api/jobs`);
    expect(jobsRes.status).toBe(200);
    expect((await jobsRes.json()) as { jobs: JobRecord[] }).toEqual({ jobs: [] });
  });

  it('executes multi-backend defaultVariants with straggler hold and persists learned EWMA stats', async () => {
    const coord = await createEphemeralCoordinator();
    const { fastWebGpu, swiftShader, pythonCli, asset } =
      await registerHeterogeneousFleetWithCachedAsset(coord.url);

    const createRes = await fetch(`${coord.url}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildMultiBackendVariantsJob(asset))
    });
    expect(createRes.status).toBe(201);
    const { job } = (await createRes.json()) as { job: JobRecord; tasks: TaskRecord[] };

    // 1) Python CLI worker claims Task 1 -> selects 'python-ml' ('command').
    const pyClaimRes = await fetch(`${coord.url}/api/workers/${pythonCli.id}/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    expect(pyClaimRes.status).toBe(200);
    const { lease: pyLease } = (await pyClaimRes.json()) as {
      lease: { task: TaskRecord; leaseToken: string };
    };
    expect(pyLease.task.selectedVariantId).toBe('python-ml');
    expect(pyLease.task.executor).toBe('command');
    expect(pyLease.task.payload.command).toBe('python3');

    // 2) Slow SwiftShader worker tries to claim Task 2 while fast desktop WebGPU is available -> HELD (204).
    const slowClaimRes = await fetch(`${coord.url}/api/workers/${swiftShader.id}/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    expect(slowClaimRes.status).toBe(204);

    // 3) Fast desktop WebGPU browser worker claims Task 2 -> selects 'gpu-infer' ('js-module').
    const gpuClaimRes = await fetch(`${coord.url}/api/workers/${fastWebGpu.id}/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    expect(gpuClaimRes.status).toBe(200);
    const { lease: gpuLease } = (await gpuClaimRes.json()) as {
      lease: { task: TaskRecord; leaseToken: string };
    };
    expect(gpuLease.task.selectedVariantId).toBe('gpu-infer');
    expect(gpuLease.task.executor).toBe('js-module');
    expect(gpuLease.task.entrypoint).toBe('/assets/infer_webgpu.js');

    // 4) Complete both tasks with explicit durationMs.
    const pyCompleteRes = await fetch(
      `${coord.url}/api/tasks/${encodeURIComponent(pyLease.task.id)}/complete`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          workerId: pythonCli.id,
          leaseToken: pyLease.leaseToken,
          result: { backend: 'mps', ok: true },
          durationMs: 340
        })
      }
    );
    expect(pyCompleteRes.status).toBe(200);

    const gpuCompleteRes = await fetch(
      `${coord.url}/api/tasks/${encodeURIComponent(gpuLease.task.id)}/complete`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          workerId: fastWebGpu.id,
          leaseToken: gpuLease.leaseToken,
          result: { backend: 'webgpu', ok: true },
          durationMs: 610
        })
      }
    );
    expect(gpuCompleteRes.status).toBe(200);

    const jobDetailRes = await fetch(`${coord.url}/api/jobs/${encodeURIComponent(job.id)}`);
    expect(jobDetailRes.status).toBe(200);
    const jobDetail = (await jobDetailRes.json()) as { job: JobRecord; tasks: TaskRecord[] };
    expect(jobDetail.job.status).toBe('completed');
    expect(jobDetail.job.completedTasks).toBe(2);

    // 5) Verify learned EWMA stats for both workers via GET /api/scheduler/stats.
    const statsRes = await fetch(`${coord.url}/api/scheduler/stats`);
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
    expect(statsBody.activeWorkerCount).toBe(3);

    const pyStat = statsBody.stats.find((s) => s.workerId === pythonCli.id);
    const gpuStat = statsBody.stats.find((s) => s.workerId === fastWebGpu.id);
    expect(pyStat).toBeDefined();
    expect(pyStat!.executor).toBe('command');
    expect(pyStat!.sampleCount).toBeGreaterThanOrEqual(1);
    expect(pyStat!.ewmaDurationMs).toBeGreaterThan(0);
    expect(pyStat!.ewmaDurationMs).toBe(340);

    expect(gpuStat).toBeDefined();
    expect(gpuStat!.executor).toBe('js-module');
    expect(gpuStat!.sampleCount).toBeGreaterThanOrEqual(1);
    expect(gpuStat!.ewmaDurationMs).toBeGreaterThan(0);
    expect(gpuStat!.ewmaDurationMs).toBe(610);
  });
});
