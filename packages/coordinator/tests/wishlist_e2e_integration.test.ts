import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { GridClient, createDefaultRegistry } from '@tabgrid/engine';
import {
  isSoftwareGpuRenderer,
  matchesRequirements,
  validateJobSpec,
  type DeviceCapabilities,
  type JobRecord,
  type TaskRecord,
  type WorkerRecord
} from '@tabgrid/protocol';
import { TabGridHttpClient, TabGridMcpServer } from '../../mcp/src/index.js';
import {
  buildDemoJobSpec,
  deduplicateFleetWorkers,
  formatBytes,
  formatGpuLabel
} from '../../ui/src/utils/format.js';
import { createCoordinatorServer, type CoordinatorServer } from '../src/index.js';
import { GridStore } from '../src/index.js';

interface EphemeralServerHandle {
  store: GridStore;
  server: CoordinatorServer;
  url: string;
  assetsDir: string;
  tempDir: string;
  stop(): Promise<void>;
}

const activeHandles: EphemeralServerHandle[] = [];

async function startCoordinatorServer(opts: {
  dbPath: string;
  port: number;
  assetsDir: string;
  tempDir: string;
}): Promise<EphemeralServerHandle> {
  const store = new GridStore(opts.dbPath, { startupGraceMs: 0 });
  const server = createCoordinatorServer({
    store,
    assetsDir: opts.assetsDir,
    reaperIntervalMs: 0,
    sseKeepaliveMs: 0
  });
  const url = await server.start(opts.port, '127.0.0.1');
  const handle: EphemeralServerHandle = {
    store,
    server,
    url,
    assetsDir: opts.assetsDir,
    tempDir: opts.tempDir,
    async stop() {
      await server.stop();
      store.close();
      await rm(opts.tempDir, { recursive: true, force: true });
    }
  };
  activeHandles.push(handle);
  return handle;
}

async function createEphemeralEnvironment() {
  const tempDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-wishlist-e2e-'));
  const assetsDir = path.join(tempDir, 'assets');
  await mkdir(assetsDir, { recursive: true });
  const coord = await startCoordinatorServer({
    dbPath: ':memory:',
    port: 0,
    assetsDir,
    tempDir
  });
  const client = new GridClient(coord.url);
  const mcp = new TabGridMcpServer({
    client: new TabGridHttpClient({ baseUrl: coord.url })
  });
  return { coord, client, mcp };
}

function makeCaps(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
    webgpu: false,
    shaderF16: false,
    maxBufferSize: 0,
    wasmSimd: true,
    cores: 8,
    memoryGb: 16,
    opfs: true,
    wakeLock: true,
    platform: 'linux',
    gpuVendor: 'amd',
    gpuRenderer: '',
    cpuGflops: 64,
    gpuGflops: 0,
    tags: ['cpu'],
    ...overrides
  };
}

function parseMcpToolPayload(res: Awaited<ReturnType<TabGridMcpServer['handleMessage']>>) {
  expect(res).not.toBeNull();
  expect(res?.error).toBeUndefined();
  const result = res!.result as {
    content: Array<{ type: string; text: string }>;
    isError?: boolean;
  };
  expect(result.content[0]?.type).toBe('text');
  return {
    isError: result.isError === true,
    data: JSON.parse(result.content[0]!.text) as Record<string, unknown>
  };
}

function sha256Hex(buf: Buffer): string {
  return createHash('sha256').update(buf).digest('hex');
}

afterEach(async () => {
  while (activeHandles.length > 0) {
    const handle = activeHandles.pop()!;
    await handle.stop();
  }
});

describe('TabGrid Wishlist Cross-Package E2E Integration', () => {
  it('completes CAS asset upload -> DAG job (A -> B) -> % artifact download -> MCP & UI verification', async () => {
    const { coord, client, mcp } = await createEphemeralEnvironment();

    // 1) Upload binary asset via POST /api/assets and verify deduplication on repeat upload.
    const assetBytes = Buffer.from([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0xde, 0xad, 0xbe, 0xef
    ]);
    const expectedSha = sha256Hex(assetBytes);

    const upload1 = await fetch(`${coord.url}/api/assets?filename=kernel.wasm`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: assetBytes
    });
    expect(upload1.status).toBe(201);
    const upload1Json = (await upload1.json()) as {
      sha256: string;
      bytes: number;
      url: string;
      deduplicated: boolean;
      filename?: string;
    };
    expect(upload1Json).toEqual({
      sha256: expectedSha,
      bytes: assetBytes.length,
      url: `/api/assets/cas/${expectedSha}`,
      deduplicated: false,
      filename: 'kernel.wasm'
    });

    const upload2 = await fetch(`${coord.url}/api/assets`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: assetBytes
    });
    expect(upload2.status).toBe(200);
    const upload2Json = (await upload2.json()) as {
      sha256: string;
      bytes: number;
      url: string;
      deduplicated: boolean;
    };
    expect(upload2Json).toEqual({
      sha256: expectedSha,
      bytes: assetBytes.length,
      url: `/api/assets/cas/${expectedSha}`,
      deduplicated: true
    });

    const casGet = await fetch(`${coord.url}${upload1Json.url}`);
    expect(casGet.status).toBe(200);
    expect(casGet.headers.get('etag')).toBe(`"${expectedSha}"`);
    expect(casGet.headers.get('x-tabgrid-sha256')).toBe(expectedSha);
    expect(Buffer.from(await casGet.arrayBuffer())).toEqual(assetBytes);

    // 2) Create Job A and Job B (dependsOn: [Job A.id], owner: 'e2e-agent') via TabGridMcpServer.
    const submitARes = await mcp.handleMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'tools/call',
      params: {
        name: 'tabgrid_submit_job',
        arguments: {
          name: 'e2e-upstream-a',
          owner: 'e2e-agent',
          tasks: [
            {
              key: 'step-a',
              executor: 'builtin-demo',
              payload: { demo: 'prime-sieve', start: 2, end: 50 },
              assets: [
                {
                  id: 'kernel-wasm',
                  url: upload1Json.url,
                  sha256: expectedSha,
                  sizeBytes: assetBytes.length
                }
              ]
            }
          ]
        }
      }
    });
    const parsedA = parseMcpToolPayload(submitARes);
    expect(parsedA.isError).toBe(false);
    const jobA = parsedA.data.job as JobRecord;
    const tasksA = parsedA.data.tasks as TaskRecord[];
    expect(jobA.owner).toBe('e2e-agent');
    expect(tasksA).toHaveLength(1);

    const uiDemoSpec = buildDemoJobSpec('mandelbrot', 1);
    const submitBRes = await mcp.handleMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: {
        name: 'tabgrid_submit_job',
        arguments: {
          name: 'e2e-downstream-b',
          owner: 'e2e-agent',
          priority: 999,
          dependsOn: [jobA.id],
          tasks: [
            {
              key: 'step-b',
              executor: uiDemoSpec.tasks[0]!.executor,
              payload: uiDemoSpec.tasks[0]!.payload
            }
          ]
        }
      }
    });
    const parsedB = parseMcpToolPayload(submitBRes);
    expect(parsedB.isError).toBe(false);
    const jobB = parsedB.data.job as JobRecord;
    const tasksB = parsedB.data.tasks as TaskRecord[];
    expect(jobB.owner).toBe('e2e-agent');
    expect(jobB.dependsOn).toEqual([jobA.id]);
    expect(tasksB).toHaveLength(1);

    // 3) Register worker via @tabgrid/engine GridClient and verify Job B cannot be claimed while Job A is pending.
    const worker = await client.register({
      id: 'wrk-e2e-1',
      name: 'E2E Runner',
      capabilities: makeCaps({
        webgpu: true,
        gpuVendor: 'apple',
        gpuRenderer: 'Apple M4 Pro',
        gpuGflops: 8500
      })
    });

    // Even if preferredTaskId targets Job B's task, coordinator must refuse Job B and return Job A's task.
    const leaseA = await client.claimTask(worker.id, { preferredTaskId: tasksB[0]!.id });
    expect(leaseA).not.toBeNull();
    expect(leaseA!.task.id).toBe(tasksA[0]!.id);
    expect(leaseA!.task.jobId).toBe(jobA.id);

    // While Job A is leased, Job B still cannot be claimed even with allowConcurrent: true.
    expect(await client.claimTask(worker.id, { allowConcurrent: true })).toBeNull();

    // Execute Job A's task with @tabgrid/engine default registry and verify CAS asset fetch.
    const registry = createDefaultRegistry();
    const executorA = registry.get(leaseA!.task.executor);
    const resultA = await executorA.execute({
      task: leaseA!.task,
      capabilities: worker.capabilities,
      fetchAsset: async (assetOrId) => {
        const ref = typeof assetOrId === 'string' ? leaseA!.task.assets[0]! : assetOrId;
        const assetRes = await fetch(`${coord.url}${ref.url}`);
        expect(assetRes.status).toBe(200);
        return assetRes.arrayBuffer();
      },
      reportProgress: () => {},
      signal: new AbortController().signal
    });
    expect((resultA as { count: number }).count).toBe(15);

    const completedA = await client.completeTask(
      {
        workerId: worker.id,
        leaseToken: leaseA!.leaseToken,
        result: resultA
      },
      leaseA!.task.id
    );
    expect(completedA.status).toBe('completed');

    // 4) Upload binary artifact named loss_100%.json and download via %25 URL encoding.
    const artifactPayload = Buffer.from(
      JSON.stringify({ accuracy: '100%', primes: 15 }),
      'utf8'
    );
    const artifactUp = await fetch(
      `${coord.url}/api/tasks/${encodeURIComponent(tasksA[0]!.id)}/artifacts?name=${encodeURIComponent('loss_100%.json')}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: artifactPayload
      }
    );
    expect(artifactUp.status).toBe(201);
    const artifactUpJson = (await artifactUp.json()) as {
      taskId: string;
      name: string;
      bytes: number;
      sha256: string;
      url: string;
    };
    expect(artifactUpJson.name).toBe('loss_100%.json');
    expect(artifactUpJson.url).toBe(
      `/api/tasks/${encodeURIComponent(tasksA[0]!.id)}/artifacts/loss_100%25.json`
    );

    const artifactDl = await fetch(
      `${coord.url}/api/tasks/${encodeURIComponent(tasksA[0]!.id)}/artifacts/loss_100%25.json`
    );
    expect(artifactDl.status).toBe(200);
    expect(Buffer.from(await artifactDl.arrayBuffer())).toEqual(artifactPayload);

    // 5) Immediately claim & complete Job B now that Job A finished.
    const leaseB = await client.claimTask(worker.id);
    expect(leaseB).not.toBeNull();
    expect(leaseB!.task.id).toBe(tasksB[0]!.id);
    expect(leaseB!.task.jobId).toBe(jobB.id);

    const executorB = registry.get(leaseB!.task.executor);
    const resultB = await executorB.execute({
      task: leaseB!.task,
      capabilities: worker.capabilities,
      fetchAsset: async () => new ArrayBuffer(0),
      reportProgress: () => {},
      signal: new AbortController().signal
    });
    const completedB = await client.completeTask(
      {
        workerId: worker.id,
        leaseToken: leaseB!.leaseToken,
        result: resultB
      },
      leaseB!.task.id
    );
    expect(completedB.status).toBe('completed');

    // 6) Verify via MCP tools and @tabgrid/ui helpers against live server responses.
    const mcpStatusB = parseMcpToolPayload(
      await mcp.handleMessage({
        jsonrpc: '2.0',
        id: 3,
        method: 'tools/call',
        params: { name: 'tabgrid_job_status', arguments: { jobId: jobB.id } }
      })
    );
    expect(mcpStatusB.isError).toBe(false);
    expect((mcpStatusB.data.job as JobRecord).status).toBe('completed');
    expect((mcpStatusB.data.job as JobRecord).owner).toBe('e2e-agent');

    const mcpResultsA = parseMcpToolPayload(
      await mcp.handleMessage({
        jsonrpc: '2.0',
        id: 4,
        method: 'tools/call',
        params: { name: 'tabgrid_job_results', arguments: { jobId: jobA.id } }
      })
    );
    expect(mcpResultsA.isError).toBe(false);
    expect(mcpResultsA.data.status).toBe('completed');

    const workersListRes = (await (await fetch(`${coord.url}/api/workers`)).json()) as {
      workers: WorkerRecord[];
    };
    const uiWorkers = deduplicateFleetWorkers(workersListRes.workers);
    expect(uiWorkers).toHaveLength(1);
    expect(formatGpuLabel(uiWorkers[0]!.capabilities)).toBe('Apple M4 Pro');
    expect(formatBytes(assetBytes.length)).toBe('12 B');
  });

  it('supports task retry from terminal failed state and worker drain lifecycle via MCP', async () => {
    const { coord, client, mcp } = await createEphemeralEnvironment();

    const worker = await client.register({
      id: 'wrk-lifecycle-1',
      name: 'Lifecycle Worker',
      capabilities: makeCaps()
    });

    // 1) Fail a task with maxAttempts=1 so it reaches terminal 'failed'.
    const created = await client.createJob({
      name: 'retry-lifecycle-job',
      tasks: [
        {
          key: 'retryable-unit',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 30 },
          maxAttempts: 1
        }
      ]
    });
    const taskId = created.tasks[0]!.id;

    const firstLease = await client.claimTask(worker.id);
    expect(firstLease).not.toBeNull();
    const failedTask = await client.failTask(
      {
        workerId: worker.id,
        leaseToken: firstLease!.leaseToken,
        error: 'simulated crash',
        retryable: true
      },
      taskId
    );
    expect(failedTask.status).toBe('failed');

    const jobAfterFail = await fetch(`${coord.url}/api/jobs/${encodeURIComponent(created.job.id)}`);
    expect(((await jobAfterFail.json()) as { job: JobRecord }).job.status).toBe('failed');

    // 2) Call POST /api/tasks/:id/retry -> returns to 'pending' -> claim & complete.
    const retryRes = await fetch(`${coord.url}/api/tasks/${encodeURIComponent(taskId)}/retry`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}'
    });
    expect(retryRes.status).toBe(200);
    const retryJson = (await retryRes.json()) as {
      ok: boolean;
      task: TaskRecord;
      job: JobRecord;
    };
    expect(retryJson.ok).toBe(true);
    expect(retryJson.task.status).toBe('pending');
    expect(retryJson.job.status).toBe('pending');

    const secondLease = await client.claimTask(worker.id);
    expect(secondLease).not.toBeNull();
    expect(secondLease!.task.id).toBe(taskId);
    expect(secondLease!.task.attempts).toBe(2);

    const doneTask = await client.completeTask(
      {
        workerId: worker.id,
        leaseToken: secondLease!.leaseToken,
        result: { count: 10 }
      },
      taskId
    );
    expect(doneTask.status).toBe('completed');

    // 3) Drain an online worker via TabGridMcpServer and verify it cannot claim new tasks.
    await client.createJob({
      name: 'blocked-while-draining',
      tasks: [{ key: 'pending-1', executor: 'builtin-demo', payload: {} }]
    });

    const drainOnline = parseMcpToolPayload(
      await mcp.handleMessage({
        jsonrpc: '2.0',
        id: 10,
        method: 'tools/call',
        params: {
          name: 'tabgrid_drain_worker',
          arguments: { workerId: worker.id, reason: 'rolling upgrade' }
        }
      })
    );
    expect(drainOnline.isError).toBe(false);
    expect((drainOnline.data.worker as WorkerRecord).status).toBe('draining');

    expect(await client.claimTask(worker.id)).toBeNull();

    // 4) Draining an offline worker returns 409 Conflict (via HTTP and via MCP).
    await client.setOffline(worker.id);
    const offlineDrainHttp = await fetch(
      `${coord.url}/api/workers/${encodeURIComponent(worker.id)}/drain`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{}'
      }
    );
    expect(offlineDrainHttp.status).toBe(409);

    const offlineDrainMcp = parseMcpToolPayload(
      await mcp.handleMessage({
        jsonrpc: '2.0',
        id: 11,
        method: 'tools/call',
        params: {
          name: 'tabgrid_drain_worker',
          arguments: { workerId: worker.id }
        }
      })
    );
    expect(offlineDrainMcp.isError).toBe(true);
    expect(offlineDrainMcp.data.status).toBe(409);
  });

  it('rejects SwiftShader for hardware WebGPU tasks, infers iOS caps from UA, and rejects unknown requirement keys', async () => {
    const { coord, client } = await createEphemeralEnvironment();

    // 1) SwiftShader worker registration and hardware vs software WebGPU gating.
    const swiftShaderRenderer = 'ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device))';
    expect(isSoftwareGpuRenderer(swiftShaderRenderer)).toBe(true);

    const swWorker = await client.register({
      id: 'wrk-swiftshader',
      name: 'Headless SwiftShader',
      capabilities: makeCaps({
        webgpu: true,
        shaderF16: false,
        gpuVendor: 'google',
        gpuRenderer: swiftShaderRenderer,
        tags: ['browser']
      })
    });
    expect(swWorker.capabilities.maxAssetBytes).toBe(48 * 1024 * 1024);

    const hwGpuJob = await client.createJob({
      name: 'hardware-webgpu-only',
      tasks: [
        {
          key: 'hw-webgpu-task',
          executor: 'webgpu-compute',
          payload: { op: 'vector-add' },
          requirements: { webgpu: true }
        }
      ]
    });

    expect(
      matchesRequirements(swWorker.capabilities, hwGpuJob.tasks[0]!.requirements).ok
    ).toBe(false);
    expect(await client.claimTask(swWorker.id)).toBeNull();

    const swAllowedJob = await client.createJob({
      name: 'software-webgpu-allowed',
      tasks: [
        {
          key: 'sw-webgpu-task',
          executor: 'webgpu-compute',
          payload: { op: 'vector-add' },
          requirements: { webgpu: true, allowSoftwareWebGpu: true }
        }
      ]
    });

    const swLease = await client.claimTask(swWorker.id);
    expect(swLease).not.toBeNull();
    expect(swLease!.task.id).toBe(swAllowedJob.tasks[0]!.id);
    await client.completeTask(
      {
        workerId: swWorker.id,
        leaseToken: swLease!.leaseToken,
        result: { ok: true }
      },
      swLease!.task.id
    );

    // 2) Register iPhone UA worker without maxAssetBytes and verify server cap inference.
    const iphoneRes = await fetch(`${coord.url}/api/workers/register`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'User-Agent':
          'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15'
      },
      body: JSON.stringify({
        id: 'wrk-iphone-1',
        name: 'iPhone Safari',
        capabilities: {
          webgpu: true,
          shaderF16: true,
          maxBufferSize: 256 * 1024 * 1024,
          wasmSimd: true,
          cores: 6,
          memoryGb: 8,
          opfs: true,
          wakeLock: false,
          platform: 'ios',
          gpuVendor: 'apple',
          gpuRenderer: 'Apple GPU',
          tags: ['safari']
        }
      })
    });
    expect(iphoneRes.status).toBe(200);
    const iphoneWorker = (await iphoneRes.json()) as WorkerRecord;
    expect(iphoneWorker.capabilities.maxAssetBytes).toBe(32 * 1024 * 1024);
    expect(iphoneWorker.capabilities.memoryGb).toBeLessThanOrEqual(0.75);
    expect(iphoneWorker.capabilities.tags).toContain('ios');
    expect(formatBytes(iphoneWorker.capabilities.maxAssetBytes)).toBe('32.0 MiB');

    // 3) POST /api/jobs rejects unknown requirement key minCpuCores with 400 Bad Request.
    const badSpecPayload = {
      name: 'invalid-req-key-job',
      tasks: [
        {
          key: 'bad-req',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 20 },
          requirements: { minCpuCores: 4 }
        }
      ]
    };
    expect(validateJobSpec(badSpecPayload).ok).toBe(false);

    const badJobRes = await fetch(`${coord.url}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(badSpecPayload)
    });
    expect(badJobRes.status).toBe(400);
    const badJobJson = (await badJobRes.json()) as { error: string };
    expect(badJobJson.error).toContain('minCpuCores');
  });
});
