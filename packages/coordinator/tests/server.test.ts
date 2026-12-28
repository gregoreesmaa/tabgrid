import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { mkdir, mkdtemp, rm, symlink, writeFile, readFile } from 'node:fs/promises';
import type { ServerResponse } from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  TABGRID_RESTART_EXIT_CODE,
  type ClusterSnapshot,
  type DeviceCapabilities,
  type WorkerRecord
} from '@tabgrid/protocol';
import { getMimeType, resolveSafeAssetPath } from '../src/assets.js';
import {
  buildJobSpecFromFlags,
  formatJobsTable,
  formatNodesTable,
  formatTelemetryTable,
  parseCliArgs,
  runCli
} from '../src/cli.js';
import { createCoordinatorServer, isLocalHttpsOrigin, type CoordinatorServer } from '../src/server.js';
import { SseBroker } from '../src/sse.js';
import { GridStore } from '../src/store.js';

const SAMPLE_CAPS: DeviceCapabilities = {
  webgpu: true,
  shaderF16: true,
  maxBufferSize: 1024 * 1024 * 512,
  wasmSimd: true,
  cores: 8,
  memoryGb: 16,
  opfs: true,
  wakeLock: true,
  platform: 'windows',
  gpuVendor: 'nvidia',
  gpuRenderer: 'rtx-4080',
  npu: true,
  npuBackend: 'webnn-npu',
  diskQuotaBytes: 10 * 1024 * 1024 * 1024,
  diskAvailableBytes: 8 * 1024 * 1024 * 1024,
  cpuGflops: 42.5,
  gpuGflops: 1200.0,
  tags: ['gpu', 'fast']
};

function makeEmptySnapshot(): ClusterSnapshot {
  return {
    timestamp: 1000,
    stats: {
      onlineWorkers: 0,
      busyWorkers: 0,
      totalJobs: 0,
      activeJobs: 0,
      pendingTasks: 0,
      leasedTasks: 0,
      completedTasks: 0,
      failedTasks: 0,
      cancelledTasks: 0
    },
    workers: [],
    jobs: [],
    recentTasks: []
  };
}

class MockSseResponse extends EventEmitter {
  statusCode = 0;
  headers: Record<string, string> = {};
  chunks: string[] = [];
  writableEnded = false;
  destroyed = false;
  throwOnWrite = false;

  setHeader(name: string, value: string): void {
    this.headers[name.toLowerCase()] = value;
  }

  flushHeaders(): void {
    // no-op
  }

  write(chunk: string): boolean {
    if (this.throwOnWrite) {
      throw new Error('broken pipe');
    }
    this.chunks.push(chunk);
    return true;
  }

  end(): void {
    this.writableEnded = true;
    this.emit('finish');
  }

  destroy(): void {
    this.destroyed = true;
    this.emit('close');
  }
}

describe('SseBroker', () => {
  it('sends initial snapshot, broadcasts events, pings, and cleans up disconnects', () => {
    const broker = new SseBroker({ keepaliveIntervalMs: 0 });
    const res1 = new MockSseResponse();
    const res2 = new MockSseResponse();

    broker.addClient(res1 as unknown as ServerResponse, makeEmptySnapshot());
    broker.addClient(res2 as unknown as ServerResponse, makeEmptySnapshot());

    expect(broker.clientCount).toBe(2);
    expect(res1.statusCode).toBe(200);
    expect(res1.headers['content-type']).toContain('text/event-stream');
    expect(res1.chunks[0]).toContain('event: snapshot\n');

    broker.broadcast({
      type: 'heartbeat',
      timestamp: 2000,
      data: { ok: true }
    });
    expect(res1.chunks[1]).toContain('event: heartbeat\n');
    expect(res2.chunks[1]).toContain('event: heartbeat\n');

    broker.sendPing();
    expect(res1.chunks[2]).toBe(': ping\n\n');

    res1.emit('close');
    expect(broker.clientCount).toBe(1);

    res2.throwOnWrite = true;
    broker.sendPing();
    expect(broker.clientCount).toBe(0);

    broker.close();
  });

  it('rejects new clients after close', () => {
    const broker = new SseBroker({ keepaliveIntervalMs: 0 });
    broker.close();

    const res = new MockSseResponse();
    expect(broker.addClient(res as unknown as ServerResponse, makeEmptySnapshot())).toBe(false);
    expect(res.statusCode).toBe(503);
    expect(broker.clientCount).toBe(0);
  });

  it('enforces maxClients cap and disconnects stalled clients exceeding maxBufferedBytes', () => {
    const broker = new SseBroker({
      keepaliveIntervalMs: 0,
      maxClients: 1,
      maxBufferedBytes: 512
    });
    const res1 = new MockSseResponse() as MockSseResponse & { writableLength: number };
    const res2 = new MockSseResponse();
    res1.writableLength = 0;

    expect(broker.addClient(res1 as unknown as ServerResponse, makeEmptySnapshot())).toBe(true);
    expect(broker.clientCount).toBe(1);
    expect(broker.addClient(res2 as unknown as ServerResponse, makeEmptySnapshot())).toBe(false);
    expect(broker.clientCount).toBe(1);

    // Simulate a stalled client whose buffered bytes plus next frame exceed maxBufferedBytes.
    res1.writableLength = 600;
    broker.broadcast({
      type: 'heartbeat',
      timestamp: 3000,
      data: { ok: true }
    });
    expect(res1.destroyed).toBe(true);
    expect(broker.clientCount).toBe(0);

    broker.close();
  });
});

describe('assets helper', () => {
  let tmpDir: string;

  beforeEach(async () => {
    tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-assets-'));
    await writeFile(path.join(tmpDir, 'hello.txt'), '0123456789abcdef', 'utf8');
  });

  afterEach(async () => {
    await rm(tmpDir, { recursive: true, force: true });
  });

  it('maps expected MIME types', () => {
    expect(getMimeType('a.wasm')).toBe('application/wasm');
    expect(getMimeType('model.onnx')).toBe('application/octet-stream');
    expect(getMimeType('app.js')).toContain('javascript');
    expect(getMimeType('app.mjs')).toContain('javascript');
    expect(getMimeType('data.json')).toContain('application/json');
    expect(getMimeType('img.png')).toBe('image/png');
    expect(getMimeType('img.jpg')).toBe('image/jpeg');
    expect(getMimeType('index.html')).toContain('text/html');
    expect(getMimeType('style.css')).toContain('text/css');
    expect(getMimeType('icon.svg')).toBe('image/svg+xml');
    expect(getMimeType('unknown.xyz')).toBe('application/octet-stream');
  });

  it('blocks path traversal and malformed URLs', async () => {
    const traversal = await resolveSafeAssetPath(tmpDir, '../secret.txt');
    expect(traversal).toEqual({ ok: false, status: 'forbidden' });

    const encodedTraversal = await resolveSafeAssetPath(tmpDir, '%2e%2e/secret.txt');
    expect(encodedTraversal).toEqual({ ok: false, status: 'forbidden' });

    const backslash = await resolveSafeAssetPath(tmpDir, '..\\secret.txt');
    expect(backslash).toEqual({ ok: false, status: 'forbidden' });

    const nullByte = await resolveSafeAssetPath(tmpDir, 'hello.txt%00.png');
    expect(nullByte).toEqual({ ok: false, status: 'forbidden' });

    const badEncoding = await resolveSafeAssetPath(tmpDir, '%E0%A4%A');
    expect(badEncoding).toEqual({ ok: false, status: 'bad_request' });

    const valid = await resolveSafeAssetPath(tmpDir, '/hello.txt');
    expect(valid.ok).toBe(true);
  });

  it('blocks symlink escapes outside rootDir', async () => {
    const outsideDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-outside-'));
    try {
      const outsideFile = path.join(outsideDir, 'outside.txt');
      await writeFile(outsideFile, 'secret', 'utf8');
      const linkPath = path.join(tmpDir, 'escape-link.txt');
      try {
        await symlink(outsideFile, linkPath);
      } catch {
        // Skip on environments where creating symlinks requires elevated privileges.
        return;
      }
      const result = await resolveSafeAssetPath(tmpDir, '/escape-link.txt');
      expect(result).toEqual({ ok: false, status: 'forbidden' });
    } finally {
      await rm(outsideDir, { recursive: true, force: true });
    }
  });
});

describe('CLI parsers and formatters', () => {
  it('parses flags, repeatable tags, boolean flags, and positionals', () => {
    const parsed = parseCliArgs([
      'enqueue',
      '--name=bench',
      '--executor',
      'webgpu-compute',
      '--require-webgpu',
      '--tag',
      'gpu,fp16',
      '--tag',
      'lab',
      '--min-cores',
      '4',
      '--json'
    ]);
    expect(parsed.command).toBe('enqueue');
    expect(parsed.flags.name).toBe('bench');
    expect(parsed.flags.executor).toBe('webgpu-compute');
    expect(parsed.flags['require-webgpu']).toBe(true);
    expect(parsed.flags.tag).toEqual(['gpu', 'fp16', 'lab']);
    expect(parsed.flags['min-cores']).toBe('4');
    expect(parsed.flags.json).toBe(true);
  });

  it('throws on missing flag value', () => {
    expect(() => parseCliArgs(['status', '--url'])).toThrow(/Missing value/);
  });

  it('builds a validated JobSpec from quick-enqueue flags', () => {
    const parsed = parseCliArgs([
      'enqueue',
      '--name',
      'matmul',
      '--executor',
      'webgpu-compute',
      '--entrypoint',
      '/assets/kernel.js',
      '--payload',
      '{"size":256}',
      '--require-webgpu',
      '--require-f16',
      '--require-npu',
      '--min-cores',
      '4',
      '--min-ram',
      '8',
      '--min-gpu-gflops',
      '500',
      '--tag',
      'fast'
    ]);
    const spec = buildJobSpecFromFlags(parsed.flags);
    expect(spec.name).toBe('matmul');
    expect(spec.tasks).toHaveLength(1);
    expect(spec.tasks[0].executor).toBe('webgpu-compute');
    expect(spec.tasks[0].requirements).toEqual({
      webgpu: true,
      shaderF16: true,
      npu: true,
      minCores: 4,
      minMemoryGb: 8,
      minGpuGflops: 500,
      tags: ['fast']
    });
  });

  it('formats node and job tables with rich capability columns', () => {
    const worker: WorkerRecord = {
      id: 'w-1',
      name: 'Desktop',
      status: 'online',
      capabilities: SAMPLE_CAPS,
      completedTasks: 7,
      failedTasks: 1,
      lastHeartbeatAt: 1000,
      connectedAt: 500
    };
    const table = formatNodesTable([worker]);
    expect(table).toContain('ID');
    expect(table).toContain('NAME');
    expect(table).toContain('GPU');
    expect(table).toContain('DISK');
    expect(table).toContain('NPU');
    expect(table).toContain('CPU/GPU GFLOPS');
    expect(table).toContain('nvidia/rtx-4080 (f16)');
    expect(table).toContain('webnn-npu');
    expect(table).toContain('42.5/1200.0');
    expect(table).toContain('7/1');
    expect(table).toContain('gpu,fast');

    expect(formatNodesTable([])).toContain('No worker nodes');
    expect(formatJobsTable([])).toContain('No jobs found');

    const withTelemetry: WorkerRecord = {
      ...worker,
      telemetry: {
        sampledAt: 1000,
        activeLanes: 2,
        maxLanes: 4,
        tasksPerMin: 12.5,
        avgTaskMs: 80,
        p95TaskMs: 140,
        networkRttMs: 18,
        cpuLoadPct: 45.2,
        heapUsedMb: 120,
        heapTotalMb: 256,
        connectionState: 'connected',
        batteryLevel: 0.85,
        batteryCharging: true
      },
      goal: {
        progress: 0.6,
        unitsDone: 6,
        unitsTotal: 10,
        unitLabel: 'shards',
        stage: 'reduce',
        etaMs: 5000
      }
    };
    const liveTable = formatNodesTable([withTelemetry]);
    expect(liveTable).toContain('RTT');
    expect(liveTable).toContain('18ms');
    expect(liveTable).toContain('12.5/m (2/4)');
    expect(liveTable).toContain('60% 6/10 shards reduce');

    const telTable = formatTelemetryTable('w-1', [
      {
        id: 1,
        workerId: 'w-1',
        sampledAt: 1000,
        telemetry: withTelemetry.telemetry!,
        goal: withTelemetry.goal
      }
    ]);
    expect(telTable).toContain('Telemetry for w-1');
    expect(telTable).toContain('45.2%');
    expect(telTable).toContain('120/256');
    expect(telTable).toContain('85%+');
    expect(telTable).toContain('60% 6/10 shards reduce');
    expect(formatTelemetryTable('w-1', [])).toContain('No telemetry samples');
  });
});

describe('Coordinator HTTP/SSE server & CLI integration', () => {
  let tmpDir: string;
  let assetsDir: string;
  let uiDir: string;
  let store: GridStore;
  let coord: CoordinatorServer;
  let baseUrl: string;

  beforeEach(async () => {
    tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-srv-'));
    assetsDir = path.join(tmpDir, 'assets');
    uiDir = path.join(tmpDir, 'ui');
    await (await import('node:fs/promises')).mkdir(assetsDir, { recursive: true });
    await (await import('node:fs/promises')).mkdir(uiDir, { recursive: true });
    await writeFile(path.join(assetsDir, 'blob.bin'), 'ABCDEFGHIJ', 'utf8');
    await writeFile(path.join(uiDir, 'index.html'), '<html><body>TabGrid UI</body></html>', 'utf8');
    await writeFile(path.join(uiDir, 'app.js'), 'console.log("ok");', 'utf8');

    store = new GridStore(':memory:');
    coord = createCoordinatorServer({
      store,
      assetsDir,
      uiDistDir: uiDir,
      crossOriginIsolation: true,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    baseUrl = await coord.start(0, '127.0.0.1');
  });

  afterEach(async () => {
    await coord.stop();
    store.close();
    await rm(tmpDir, { recursive: true, force: true });
  });

  it('serves health, safe default CORS preflight, explicit CORS opt-in, and COOP/COEP headers', async () => {
    const preflight = await fetch(`${baseUrl}/api/jobs`, { method: 'OPTIONS' });
    expect(preflight.status).toBe(204);
    expect(preflight.headers.get('access-control-allow-origin')).toBeNull();
    expect(preflight.headers.get('cross-origin-opener-policy')).toBe('same-origin');
    expect(preflight.headers.get('cross-origin-embedder-policy')).toBe('require-corp');

    const corsCoord = createCoordinatorServer({
      store,
      corsOrigin: '*',
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    const corsUrl = await corsCoord.start(0, '127.0.0.1');
    try {
      const explicitPreflight = await fetch(`${corsUrl}/api/jobs`, { method: 'OPTIONS' });
      expect(explicitPreflight.status).toBe(204);
      expect(explicitPreflight.headers.get('access-control-allow-origin')).toBe('*');
    } finally {
      await corsCoord.stop();
    }

    const health = await fetch(`${baseUrl}/api/health`);
    expect(health.status).toBe(200);
    const body = (await health.json()) as { ok: boolean; uptimeMs: number; now: number };
    expect(body.ok).toBe(true);
    expect(typeof body.uptimeMs).toBe('number');
    expect(typeof body.now).toBe('number');
  });

  it('streams initial snapshot and live events over SSE', async () => {
    const ac = new AbortController();
    const res = await fetch(`${baseUrl}/api/events`, { signal: ac.signal });
    expect(res.status).toBe(200);
    expect(res.headers.get('content-type')).toContain('text/event-stream');

    const reader = res.body!.getReader();
    const decoder = new TextDecoder();

    const first = await reader.read();
    const firstText = decoder.decode(first.value);
    expect(firstText).toContain('event: snapshot');

    // Trigger a live event.
    await fetch(`${baseUrl}/api/workers/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'SSE Tab', capabilities: SAMPLE_CAPS })
    });

    const second = await reader.read();
    const secondText = decoder.decode(second.value);
    expect(secondText).toContain('event: worker.registered');
    expect(secondText).toContain('SSE Tab');

    ac.abort();
  });

  it('handles full worker/job/task REST lifecycle and NDJSON results', async () => {
    // Register worker.
    const regRes = await fetch(`${baseUrl}/api/workers/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'GPU Node', capabilities: SAMPLE_CAPS })
    });
    expect(regRes.status).toBe(200);
    const worker = (await regRes.json()) as WorkerRecord;
    expect(worker.id).toBeTruthy();

    // Claim with empty queue -> 204.
    const emptyClaim = await fetch(`${baseUrl}/api/workers/${worker.id}/claim`, {
      method: 'POST'
    });
    expect(emptyClaim.status).toBe(204);

    // Enqueue invalid job -> 400.
    const badJob = await fetch(`${baseUrl}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: '', tasks: [] })
    });
    expect(badJob.status).toBe(400);

    // Enqueue valid job -> 201.
    const createRes = await fetch(`${baseUrl}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'demo-job',
        tasks: [
          { executor: 'builtin-demo', payload: { x: 2 }, maxAttempts: 2 },
          { executor: 'builtin-demo', payload: { x: 3 }, maxAttempts: 1 }
        ]
      })
    });
    expect(createRes.status).toBe(201);
    const created = (await createRes.json()) as { job: { id: string }; tasks: Array<{ id: string }> };

    // Claim and complete first task.
    const claim1 = await fetch(`${baseUrl}/api/workers/${worker.id}/claim`, {
      method: 'POST'
    });
    expect(claim1.status).toBe(200);
    const { lease: lease1 } = (await claim1.json()) as {
      lease: { task: { id: string }; leaseToken: string; leaseExpiresAt: number };
    };

    const hbRes = await fetch(`${baseUrl}/api/workers/${worker.id}/heartbeat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        progress: { leaseToken: lease1.leaseToken, progress: 0.5, message: 'halfway' }
      })
    });
    expect(hbRes.status).toBe(200);
    const hbBody = (await hbRes.json()) as {
      ok: boolean;
      worker: WorkerRecord;
      leaseExpiresAt?: number;
    };
    expect(hbBody.ok).toBe(true);
    expect(typeof hbBody.leaseExpiresAt).toBe('number');
    expect(hbBody.leaseExpiresAt!).toBeGreaterThanOrEqual(lease1.leaseExpiresAt);

    // Heartbeat without a leaseToken omits leaseExpiresAt.
    const hbNoLeaseRes = await fetch(`${baseUrl}/api/workers/${worker.id}/heartbeat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    expect(hbNoLeaseRes.status).toBe(200);
    const hbNoLeaseBody = (await hbNoLeaseRes.json()) as Record<string, unknown>;
    expect(hbNoLeaseBody.ok).toBe(true);
    expect('leaseExpiresAt' in hbNoLeaseBody).toBe(false);

    const completeRes = await fetch(`${baseUrl}/api/tasks/${lease1.task.id}/complete`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: worker.id,
        leaseToken: lease1.leaseToken,
        result: { sum: 42 },
        durationMs: 12
      })
    });
    expect(completeRes.status).toBe(200);

    // Claim and fail second task (non-retryable).
    const claim2 = await fetch(`${baseUrl}/api/workers/${worker.id}/claim`, {
      method: 'POST'
    });
    expect(claim2.status).toBe(200);
    const { lease: lease2 } = (await claim2.json()) as {
      lease: { task: { id: string }; leaseToken: string };
    };

    const failRes = await fetch(`${baseUrl}/api/tasks/${lease2.task.id}/fail`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: worker.id,
        leaseToken: lease2.leaseToken,
        error: 'boom',
        retryable: false
      })
    });
    expect(failRes.status).toBe(200);

    // Results JSON + NDJSON.
    const resultsRes = await fetch(`${baseUrl}/api/jobs/${created.job.id}/results`);
    expect(resultsRes.status).toBe(200);
    const resultsJson = (await resultsRes.json()) as {
      jobId: string;
      status: string;
      results: Array<{ status: string }>;
    };
    expect(resultsJson.results).toHaveLength(2);

    const ndjsonRes = await fetch(
      `${baseUrl}/api/jobs/${created.job.id}/results?format=ndjson`
    );
    expect(ndjsonRes.status).toBe(200);
    expect(ndjsonRes.headers.get('content-type')).toContain('application/x-ndjson');
    const lines = (await ndjsonRes.text()).trim().split('\n');
    expect(lines).toHaveLength(2);

    // Offline worker.
    const offRes = await fetch(`${baseUrl}/api/workers/${worker.id}/offline`, {
      method: 'POST'
    });
    expect(offRes.status).toBe(200);
  });

  it('serves static assets with Range, ETag 304, traversal protection, and UI SPA fallback', async () => {
    const full = await fetch(`${baseUrl}/assets/blob.bin`);
    expect(full.status).toBe(200);
    expect(await full.text()).toBe('ABCDEFGHIJ');
    const etag = full.headers.get('etag');
    expect(etag).toBeTruthy();

    const notModified = await fetch(`${baseUrl}/assets/blob.bin`, {
      headers: { 'If-None-Match': etag! }
    });
    expect(notModified.status).toBe(304);

    const range = await fetch(`${baseUrl}/assets/blob.bin`, {
      headers: { Range: 'bytes=2-5' }
    });
    expect(range.status).toBe(206);
    expect(range.headers.get('content-range')).toBe('bytes 2-5/10');
    expect(await range.text()).toBe('CDEF');

    const badRange = await fetch(`${baseUrl}/assets/blob.bin`, {
      headers: { Range: 'bytes=50-60' }
    });
    expect(badRange.status).toBe(416);

    const traversalStatus = await new Promise<number>((resolve, reject) => {
      const parsedBase = new URL(baseUrl);
      import('node:http')
        .then(({ default: http }) => {
          const req = http.get(
            {
              hostname: parsedBase.hostname,
              port: Number(parsedBase.port),
              path: '/assets/%2e%2e/ui/index.html'
            },
            (res) => {
              res.resume();
              res.on('end', () => resolve(res.statusCode ?? 0));
            }
          );
          req.on('error', reject);
        })
        .catch(reject);
    });
    expect(traversalStatus).toBe(403);

    const spa = await fetch(`${baseUrl}/nodes/details`);
    expect(spa.status).toBe(200);
    expect(await spa.text()).toContain('TabGrid UI');

    const js = await fetch(`${baseUrl}/app.js`);
    expect(js.status).toBe(200);
    expect(js.headers.get('content-type')).toContain('javascript');
  });

  it('runs AI-first CLI commands end-to-end with --json', async () => {
    const run = async (args: string[], stdinText = '') => {
      const out: string[] = [];
      const err: string[] = [];
      const code = await runCli(['--url', baseUrl, ...args], {
        stdout: (line) => out.push(line),
        stderr: (line) => err.push(line),
        readStdin: async () => stdinText
      });
      return { code, out: out.join('\n'), err: err.join('\n') };
    };

    // Enqueue via quick flags.
    const enq = await run([
      'enqueue',
      '--name',
      'cli-job',
      '--executor',
      'builtin-demo',
      '--payload',
      '{"n":5}',
      '--json'
    ]);
    expect(enq.code).toBe(0);
    const created = JSON.parse(enq.out) as { job: { id: string }; tasks: Array<{ id: string }> };

    // Enqueue via stdin.
    const enqStdin = await run(
      ['enqueue', '-', '--json'],
      JSON.stringify({
        name: 'stdin-job',
        tasks: [{ executor: 'js-module', payload: { a: 1 } }]
      })
    );
    expect(enqStdin.code).toBe(0);

    // List jobs.
    const jobs = await run(['jobs', '--json']);
    expect(jobs.code).toBe(0);
    expect((JSON.parse(jobs.out) as { jobs: unknown[] }).jobs).toHaveLength(2);

    // Register worker via store & list nodes.
    const w = store.registerWorker({ name: 'CLI Node', capabilities: SAMPLE_CAPS });
    const nodes = await run(['nodes', '--json']);
    expect(nodes.code).toBe(0);
    expect((JSON.parse(nodes.out) as { workers: WorkerRecord[] }).workers[0].id).toBe(w.id);

    // Claim & complete cli-job task, then wait + results --out.
    const lease = store.claimTask(w.id);
    expect(lease).toBeTruthy();
    store.completeTask({
      workerId: w.id,
      leaseToken: lease!.leaseToken,
      result: { ok: true }
    });

    const waitRes = await run(['wait', created.job.id, '--timeout', '5', '--poll', '50', '--json']);
    expect(waitRes.code).toBe(0);
    expect((JSON.parse(waitRes.out) as { job: { status: string } }).job.status).toBe('completed');

    const outFile = path.join(tmpDir, 'out.jsonl');
    const resultsRes = await run(['results', created.job.id, '--out', outFile, '--json']);
    expect(resultsRes.code).toBe(0);
    const fileText = (await readFile(outFile, 'utf8')).trim();
    expect(JSON.parse(fileText).result).toEqual({ ok: true });

    // Cancel the second job and confirm wait exits 1.
    const stdinJob = JSON.parse(enqStdin.out) as { job: { id: string } };
    const cancelRes = await run(['cancel', stdinJob.job.id, '--json']);
    expect(cancelRes.code).toBe(0);
    const waitCancelled = await run(['wait', stdinJob.job.id, '--timeout', '2', '--poll', '50', '--json']);
    expect(waitCancelled.code).toBe(1);
  });

  it('blocks on tabgrid enqueue <job.json> --wait --json until completion', async () => {
    const jobFile = path.join(tmpDir, 'wait-job.json');
    await writeFile(
      jobFile,
      JSON.stringify({
        name: 'enqueue-wait-job',
        tasks: [{ executor: 'builtin-demo', payload: { n: 9 } }]
      }),
      'utf8'
    );

    const parsed = parseCliArgs(['enqueue', jobFile, '--url', baseUrl, '--wait', '--json']);
    expect(parsed.flags.wait).toBe(true);
    expect(parsed.flags.json).toBe(true);

    const out: string[] = [];
    const err: string[] = [];
    let resolved = false;
    const waitPromise = runCli(
      ['enqueue', jobFile, '--url', baseUrl, '--wait', '--poll', '25', '--timeout', '5', '--json'],
      {
        stdout: (line) => out.push(line),
        stderr: (line) => err.push(line),
        readStdin: async () => ''
      }
    ).then((code) => {
      resolved = true;
      return code;
    });

    // Wait until the job is created and confirm enqueue --wait has not resolved early.
    const deadline = Date.now() + 2_000;
    let jobId: string | undefined;
    while (!jobId && Date.now() < deadline) {
      const jobs = store.listJobs();
      jobId = jobs[0]?.id;
      if (!jobId) {
        await new Promise((r) => setTimeout(r, 10));
      }
    }
    expect(jobId).toBeTruthy();
    await new Promise((r) => setTimeout(r, 80));
    expect(resolved).toBe(false);

    // Complete the task on a registered worker.
    const w = store.registerWorker({ name: 'Wait Worker', capabilities: SAMPLE_CAPS });
    const lease = store.claimTask(w.id);
    expect(lease).toBeTruthy();
    store.completeTask({
      workerId: w.id,
      leaseToken: lease!.leaseToken,
      result: { done: 9 }
    });

    const exitCode = await waitPromise;
    expect(exitCode).toBe(0);
    expect(err).toEqual([]);
    expect(out).toHaveLength(1);
    const finalJson = JSON.parse(out[0]!) as {
      job: { id: string; status: string; completedTasks: number };
      tasks: Array<{ result: unknown }>;
    };
    expect(finalJson.job.id).toBe(jobId);
    expect(finalJson.job.status).toBe('completed');
    expect(finalJson.job.completedTasks).toBe(1);
    expect(finalJson.tasks[0]?.result).toEqual({ done: 9 });
  });

  it('serves zero-clone join endpoints (/join.mjs, /join.sh, /join.ps1) and executes standalone outside the repo', async () => {
    const shRes = await fetch(`${baseUrl}/join.sh`);
    expect(shRes.status).toBe(200);
    expect(shRes.headers.get('content-type')).toContain('text/x-shellscript');
    expect(shRes.headers.get('cache-control')).toBe('no-store, no-cache, must-revalidate');
    expect(shRes.headers.get('pragma')).toBe('no-cache');
    expect(shRes.headers.get('vary')).toBe('Host, X-Forwarded-Proto');
    const shText = await shRes.text();
    expect(shText).toContain(`curl -fsSL "${baseUrl}/join.mjs" -o "$TMP"`);
    expect(shText).toContain(`node "$TMP" --url "${baseUrl}" "$@"`);
    expect(shText).not.toContain(`exec node "$TMP"`);

    const psRes = await fetch(`${baseUrl}/join.ps1`);
    expect(psRes.status).toBe(200);
    expect(psRes.headers.get('content-type')).toContain('text/plain');
    expect(psRes.headers.get('cache-control')).toBe('no-store, no-cache, must-revalidate');
    expect(psRes.headers.get('pragma')).toBe('no-cache');
    expect(psRes.headers.get('vary')).toBe('Host, X-Forwarded-Proto');
    const psText = await psRes.text();
    expect(psText).toContain(`Invoke-RestMethod "${baseUrl}/join.mjs" -OutFile $tmp`);
    expect(psText).toContain(`& node $tmp --url "${baseUrl}" @authArgs @args`);

    const mjsRes = await fetch(`${baseUrl}/join.mjs`);
    expect(mjsRes.status).toBe(200);
    expect(mjsRes.headers.get('content-type')).toContain('text/javascript');
    expect(mjsRes.headers.get('cache-control')).toBe('no-store, no-cache, must-revalidate');
    expect(mjsRes.headers.get('pragma')).toBe('no-cache');
    expect(mjsRes.headers.get('vary')).toBe('Host, X-Forwarded-Proto');
    const mjsText = await mjsRes.text();
    expect(mjsText).toContain(
      `globalThis.__TABGRID_DEFAULT_URL__ = ${JSON.stringify(baseUrl)};`
    );

    const standaloneFile = path.join(os.tmpdir(), `tabgrid-join-test-${process.pid}-${Date.now()}.mjs`);
    try {
      await writeFile(standaloneFile, mjsText, 'utf8');
      const result = spawnSync(process.execPath, [standaloneFile, '--help'], {
        cwd: os.tmpdir(),
        encoding: 'utf8'
      });
      expect(result.status).toBe(0);
      expect(result.stdout).toContain('TabGrid Standalone Terminal Worker');
      expect(result.stdout).toContain(baseUrl);
    } finally {
      await rm(standaloneFile, { force: true });
    }
  });

  it('ignores x-forwarded-proto by default and honors it only when trustProxy is true', async () => {
    const httpGet = async (
      targetUrl: string,
      reqPath: string,
      headers: Record<string, string>
    ): Promise<{ status: number; body: string }> => {
      const parsedBase = new URL(targetUrl);
      const { default: http } = await import('node:http');
      return new Promise((resolve, reject) => {
        const req = http.get(
          {
            hostname: parsedBase.hostname,
            port: Number(parsedBase.port),
            path: reqPath,
            headers
          },
          (res) => {
            const chunks: Buffer[] = [];
            res.on('data', (chunk) => chunks.push(Buffer.from(chunk)));
            res.on('end', () =>
              resolve({
                status: res.statusCode ?? 0,
                body: Buffer.concat(chunks).toString('utf8')
              })
            );
          }
        );
        req.on('error', reject);
      });
    };

    const untrusted = await httpGet(baseUrl, '/join.sh', {
      'x-forwarded-proto': 'https',
      host: 'grid.example.com'
    });
    expect(untrusted.status).toBe(200);
    expect(untrusted.body).toContain('http://grid.example.com/join.mjs');
    expect(untrusted.body).toContain('--url "http://grid.example.com"');

    const trustedCoord = createCoordinatorServer({
      store,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0,
      trustProxy: true
    });
    const trustedUrl = await trustedCoord.start(0, '127.0.0.1');
    try {
      const trusted = await httpGet(trustedUrl, '/join.sh', {
        'x-forwarded-proto': 'https',
        host: 'grid.example.com'
      });
      expect(trusted.status).toBe(200);
      expect(trusted.body).toContain('https://grid.example.com/join.mjs');
      expect(trusted.body).toContain('--url "https://grid.example.com"');
    } finally {
      await trustedCoord.stop();
    }
  });

  it('supports task checkpoints, worker telemetry, preferredTaskId claims, and telemetry CLI', async () => {
    const regRes = await fetch(`${baseUrl}/api/workers/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'Telemetry Node', capabilities: SAMPLE_CAPS })
    });
    expect(regRes.status).toBe(200);
    const worker = (await regRes.json()) as WorkerRecord;

    const createRes = await fetch(`${baseUrl}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'ckpt-job',
        tasks: [
          { key: 'task-a', executor: 'builtin-demo', payload: { idx: 0 } },
          { key: 'task-b', executor: 'builtin-demo', payload: { idx: 1 } }
        ]
      })
    });
    expect(createRes.status).toBe(201);
    const created = (await createRes.json()) as {
      job: { id: string };
      tasks: Array<{ id: string; key: string }>;
    };
    const taskB = created.tasks.find((t) => t.key === 'task-b')!;

    // Claim task-b explicitly via preferredTaskId.
    const claimRes = await fetch(`${baseUrl}/api/workers/${worker.id}/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ preferredTaskId: taskB.id })
    });
    expect(claimRes.status).toBe(200);
    const { lease } = (await claimRes.json()) as {
      lease: { task: { id: string; key: string }; leaseToken: string; leaseExpiresAt: number };
    };
    expect(lease.task.id).toBe(taskB.id);

    // Subscribe to SSE to capture checkpoint + telemetry events.
    const ac = new AbortController();
    const sseRes = await fetch(`${baseUrl}/api/events`, { signal: ac.signal });
    const reader = sseRes.body!.getReader();
    const decoder = new TextDecoder();
    await reader.read(); // initial snapshot

    // Submit checkpoint seq 1 -> 200.
    const ckpt1 = await fetch(`${baseUrl}/api/tasks/${taskB.id}/checkpoint`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: worker.id,
        leaseToken: lease.leaseToken,
        seq: 1,
        progress: 0.4,
        state: { cursor: 40 },
        unitsDone: 4,
        unitsTotal: 10,
        stage: 'map'
      })
    });
    expect(ckpt1.status).toBe(200);
    const ckpt1Body = (await ckpt1.json()) as {
      ok: boolean;
      task: { id: string; progress: number; checkpoint?: { seq: number } };
      checkpoint: { seq: number; progress: number; state: { cursor: number } };
      leaseExpiresAt: number;
    };
    expect(ckpt1Body.ok).toBe(true);
    expect(ckpt1Body.checkpoint.seq).toBe(1);
    expect(ckpt1Body.checkpoint.state).toEqual({ cursor: 40 });
    expect(typeof ckpt1Body.leaseExpiresAt).toBe('number');

    const ckptEventText = decoder.decode((await reader.read()).value);
    expect(ckptEventText).toContain('event: task.checkpointed');
    expect(ckptEventText).toContain('"seq":1');

    // Stale seq (<= 1) -> 409.
    const staleCkpt = await fetch(`${baseUrl}/api/tasks/${taskB.id}/checkpoint`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: worker.id,
        leaseToken: lease.leaseToken,
        seq: 1,
        progress: 0.5,
        state: { cursor: 50 }
      })
    });
    expect(staleCkpt.status).toBe(409);

    // Invalid lease token -> 409.
    const badLeaseCkpt = await fetch(`${baseUrl}/api/tasks/${taskB.id}/checkpoint`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: worker.id,
        leaseToken: 'wrong-token',
        seq: 2,
        progress: 0.5,
        state: { cursor: 50 }
      })
    });
    expect(badLeaseCkpt.status).toBe(409);

    // Heartbeat with telemetry + goal -> 200 + worker.telemetry SSE event.
    const sampledAt = Date.now();
    const hbRes = await fetch(`${baseUrl}/api/workers/${worker.id}/heartbeat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        leaseToken: lease.leaseToken,
        telemetry: {
          sampledAt,
          activeLanes: 1,
          maxLanes: 4,
          tasksPerMin: 6.5,
          avgTaskMs: 250,
          p95TaskMs: 400,
          networkRttMs: 12,
          connectionState: 'connected'
        },
        goal: {
          progress: 0.4,
          unitsDone: 4,
          unitsTotal: 10,
          unitLabel: 'blocks',
          stage: 'map',
          etaMs: 12000
        }
      })
    });
    expect(hbRes.status).toBe(200);
    const telEventText = decoder.decode((await reader.read()).value);
    expect(telEventText).toContain('event: worker.telemetry');
    expect(telEventText).toContain('"networkRttMs":12');
    ac.abort();

    // GET /api/workers/:id/telemetry
    const telRes = await fetch(
      `${baseUrl}/api/workers/${worker.id}/telemetry?since=${sampledAt - 1000}&limit=10`
    );
    expect(telRes.status).toBe(200);
    const telJson = (await telRes.json()) as {
      workerId: string;
      samples: Array<{ telemetry: { networkRttMs?: number }; goal?: { stage?: string } }>;
    };
    expect(telJson.workerId).toBe(worker.id);
    expect(telJson.samples.length).toBeGreaterThanOrEqual(1);
    expect(telJson.samples[0].telemetry.networkRttMs).toBe(12);
    expect(telJson.samples[0].goal?.stage).toBe('map');

    // Unknown worker telemetry -> 404.
    const missingTel = await fetch(`${baseUrl}/api/workers/does-not-exist/telemetry`);
    expect(missingTel.status).toBe(404);

    // tabgrid telemetry --json CLI command.
    const out: string[] = [];
    const err: string[] = [];
    const telCode = await runCli(
      ['--url', baseUrl, 'telemetry', worker.id, '--since', '1h', '--limit', '20', '--json'],
      {
        stdout: (line) => out.push(line),
        stderr: (line) => err.push(line),
        readStdin: async () => ''
      }
    );
    expect(telCode).toBe(0);
    const cliTel = JSON.parse(out.join('\n')) as {
      workerId: string;
      samples: Array<{ telemetry: { tasksPerMin: number } }>;
    };
    expect(cliTel.workerId).toBe(worker.id);
    expect(cliTel.samples.length).toBeGreaterThanOrEqual(1);
    expect(cliTel.samples[0].telemetry.tasksPerMin).toBe(6.5);

    // tabgrid status shows ckpt #1 in human-readable mode.
    const statusOut: string[] = [];
    const statusCode = await runCli(['--url', baseUrl, 'status', created.job.id], {
      stdout: (line) => statusOut.push(line),
      stderr: () => undefined,
      readStdin: async () => ''
    });
    expect(statusCode).toBe(0);
    expect(statusOut.join('\n')).toContain('ckpt #1');
  });

  it('rejects incomplete TLS config on start', async () => {
    const tlsCoord = createCoordinatorServer({
      store,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0,
      tls: { cert: 'dummy-cert-only' }
    });
    await expect(tlsCoord.start(0, '127.0.0.1')).rejects.toThrow(/both cert\/certPath and key\/keyPath/i);

    const errLines: string[] = [];
    const code = await runCli(['serve', '--tls-cert', 'only-cert.pem'], {
      stdout: () => undefined,
      stderr: (line) => errLines.push(line),
      readStdin: async () => ''
    });
    expect(code).toBe(1);
    expect(errLines.join('\n')).toContain('--tls-cert and --tls-key must be provided together');
  });

  it('serves dual HTTP and HTTPS with https origin in /join.sh over TLS', async () => {
    const keyPath = path.join(tmpDir, 'key.pem');
    const certPath = path.join(tmpDir, 'cert.pem');
    const gen = spawnSync(
      'openssl',
      [
        'req',
        '-x509',
        '-newkey',
        'rsa:2048',
        '-nodes',
        '-keyout',
        keyPath,
        '-out',
        certPath,
        '-days',
        '1',
        '-subj',
        '/CN=127.0.0.1'
      ],
      { encoding: 'utf8' }
    );
    if (gen.status !== 0) {
      // Skip if openssl is unavailable in the test environment.
      return;
    }

    const dualCoord = createCoordinatorServer({
      store,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0,
      tls: { certPath, keyPath, httpsPort: 0 }
    });

    try {
      const httpUrl = await dualCoord.start(0, '127.0.0.1');
      const httpsUrl = dualCoord.httpsUrl;
      expect(httpUrl).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);
      expect(httpsUrl).toMatch(/^https:\/\/127\.0\.0\.1:\d+$/);
      expect(dualCoord.httpsServer).toBeDefined();

      // HTTP endpoint works and exposes httpsUrl.
      const httpHealth = await fetch(`${httpUrl}/api/health`);
      expect(httpHealth.status).toBe(200);
      const httpHealthBody = (await httpHealth.json()) as { httpsUrl?: string };
      expect(httpHealthBody.httpsUrl).toBe(httpsUrl);

      const httpSnap = await fetch(`${httpUrl}/api/snapshot`);
      expect(httpSnap.status).toBe(200);
      const httpSnapBody = (await httpSnap.json()) as { httpsUrl?: string };
      expect(httpSnapBody.httpsUrl).toBe(httpsUrl);

      // HTTPS endpoint works, reports httpsUrl, and never downgrades to http:// via X-Forwarded-Proto.
      const parsedHttps = new URL(httpsUrl!);
      const { status, body } = await new Promise<{ status: number; body: string }>(
        (resolve, reject) => {
          import('node:https')
            .then(({ default: https }) => {
              const req = https.get(
                {
                  hostname: parsedHttps.hostname,
                  port: Number(parsedHttps.port),
                  path: '/join.sh',
                  rejectUnauthorized: false,
                  headers: { 'x-forwarded-proto': 'http' }
                },
                (res) => {
                  const chunks: Buffer[] = [];
                  res.on('data', (chunk) => chunks.push(Buffer.from(chunk)));
                  res.on('end', () =>
                    resolve({
                      status: res.statusCode ?? 0,
                      body: Buffer.concat(chunks).toString('utf8')
                    })
                  );
                }
              );
              req.on('error', reject);
            })
            .catch(reject);
        }
      );
      expect(status).toBe(200);
      expect(body).toContain(`curl -kfsSL "${httpsUrl}/join.mjs" -o "$TMP"`);
      expect(body).toContain(`NODE_TLS_REJECT_UNAUTHORIZED=0 node "$TMP" --url "${httpsUrl}" --insecure "$@"`);
    } finally {
      await dualCoord.stop();
      expect(dualCoord.httpsServer).toBeUndefined();
      expect(dualCoord.httpsUrl).toBeUndefined();
    }
  });

  it('redacts leaseToken and activeLeaseToken from all public endpoints and SSE while returning leaseToken on claim', async () => {
    const regRes = await fetch(`${baseUrl}/api/workers/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'Secret Check', capabilities: SAMPLE_CAPS })
    });
    const worker = (await regRes.json()) as WorkerRecord;

    const jobRes = await fetch(`${baseUrl}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: 'job-secret-check',
        name: 'secret-check',
        tasks: [{ id: 'tsk-secret-1', executor: 'builtin-demo', payload: { x: 1 } }]
      })
    });
    expect(jobRes.status).toBe(201);

    const ac = new AbortController();
    const sseRes = await fetch(`${baseUrl}/api/events`, { signal: ac.signal });
    const reader = sseRes.body!.getReader();
    const decoder = new TextDecoder();
    const initialSse = decoder.decode((await reader.read()).value);
    expect(initialSse).not.toContain('activeLeaseToken');
    expect(initialSse).not.toContain('leaseToken');

    const claimRes = await fetch(`${baseUrl}/api/workers/${worker.id}/claim`, {
      method: 'POST'
    });
    expect(claimRes.status).toBe(200);
    const claimBody = (await claimRes.json()) as {
      lease: { task: Record<string, unknown>; leaseToken: string };
    };
    const secret = claimBody.lease.leaseToken;
    expect(secret).toMatch(/^lse_/);
    expect('leaseToken' in claimBody.lease.task).toBe(false);

    // Next SSE events (task.leased / worker.updated / job.updated) must not leak secret.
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
    expect(sseBuf).toContain('event: worker.updated');
    expect(sseBuf).toContain('event: job.updated');
    expect(sseBuf).not.toContain(secret);
    expect(sseBuf).not.toContain('activeLeaseToken');
    expect(sseBuf).not.toContain('leaseToken');

    const [snapText, workersText, jobDetailText] = await Promise.all([
      (await fetch(`${baseUrl}/api/snapshot`)).text(),
      (await fetch(`${baseUrl}/api/workers`)).text(),
      (await fetch(`${baseUrl}/api/jobs/job-secret-check`)).text()
    ]);

    for (const bodyText of [snapText, workersText, jobDetailText]) {
      expect(bodyText).not.toContain(secret);
      expect(bodyText).not.toContain('activeLeaseToken');
      expect(bodyText).not.toContain('leaseToken');
    }

    // Also confirm SSE snapshot sent to a late subscriber redacts the active lease token.
    const ac2 = new AbortController();
    const sseRes2 = await fetch(`${baseUrl}/api/events`, { signal: ac2.signal });
    const reader2 = sseRes2.body!.getReader();
    const lateSnap = decoder.decode((await reader2.read()).value);
    ac2.abort();
    expect(lateSnap).not.toContain(secret);
    expect(lateSnap).not.toContain('activeLeaseToken');
    expect(lateSnap).not.toContain('leaseToken');
  });

  it('returns 409 on expired lease before reaper, 400 on malformed URL, 409 on duplicate job ID, 404 on missing .js asset, and 503 when SSE is full', async () => {
    const shortStore = new GridStore(':memory:', { defaultLeaseMs: 60 });
    const shortCoord = createCoordinatorServer({
      store: shortStore,
      assetsDir,
      uiDistDir: uiDir,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0,
      sseMaxClients: 1,
      maxBodyBytes: 160
    });
    const shortUrl = await shortCoord.start(0, '127.0.0.1');
    try {
      // Malformed request URL -> 400 (raw TCP because fetch normalizes URLs).
      const net = await import('node:net');
      const parsedShort = new URL(shortUrl);
      const rawStatus = await new Promise<string>((resolve, reject) => {
        const sock = net.createConnection(Number(parsedShort.port), parsedShort.hostname, () => {
          sock.write('GET http://[invalid HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n');
        });
        let data = '';
        sock.on('data', (chunk) => {
          data += chunk.toString('utf8');
        });
        sock.on('end', () => resolve(data.split('\r\n')[0] ?? ''));
        sock.on('error', reject);
      });
      expect(rawStatus).toContain('400');

      // Duplicate job ID -> 409.
      const dupPayload = {
        id: 'dup',
        name: 'first',
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      };
      const dup1 = await fetch(`${shortUrl}/api/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(dupPayload)
      });
      expect(dup1.status).toBe(201);
      const dup2 = await fetch(`${shortUrl}/api/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...dupPayload, name: 'second' })
      });
      expect(dup2.status).toBe(409);

      // Oversized body -> 413 with Connection: close.
      const big = await fetch(`${shortUrl}/api/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: 'x'.repeat(200), tasks: [] })
      });
      expect(big.status).toBe(413);
      expect(big.headers.get('connection')?.toLowerCase()).toBe('close');

      // Missing .js / .wasm under UI returns 404 (not SPA index.html).
      const missingJs = await fetch(`${shortUrl}/missing.js`);
      expect(missingJs.status).toBe(404);
      const missingWasm = await fetch(`${shortUrl}/pkg/kernel.wasm`);
      expect(missingWasm.status).toBe(404);

      // Security headers on /assets/*.html and /assets/*.svg vs UI index.html.
      await writeFile(path.join(assetsDir, 'untrusted.svg'), '<svg></svg>', 'utf8');
      const svgRes = await fetch(`${shortUrl}/assets/untrusted.svg`);
      expect(svgRes.status).toBe(200);
      expect(svgRes.headers.get('x-content-type-options')).toBe('nosniff');
      expect(svgRes.headers.get('content-security-policy')).toBe("default-src 'none'; sandbox");

      const uiRes = await fetch(`${shortUrl}/`);
      expect(uiRes.status).toBe(200);
      expect(uiRes.headers.get('x-content-type-options')).toBe('nosniff');
      expect(uiRes.headers.get('x-frame-options')).toBe('DENY');
      expect(uiRes.headers.get('content-security-policy')).toBe("frame-ancestors 'none'");

      // SSE cap -> 503 for second concurrent client.
      const ac1 = new AbortController();
      const sse1 = await fetch(`${shortUrl}/api/events`, { signal: ac1.signal });
      expect(sse1.status).toBe(200);
      const sse2 = await fetch(`${shortUrl}/api/events`);
      expect(sse2.status).toBe(503);
      ac1.abort();

      // Diagnostic field length caps -> 400.
      const tooLongCat = await fetch(`${baseUrl}/api/diagnostics`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source: 'ui',
          level: 'error',
          category: 'c'.repeat(129),
          message: 'ok'
        })
      });
      expect(tooLongCat.status).toBe(400);

      const tooLongCtx = await fetch(`${baseUrl}/api/diagnostics`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source: 'ui',
          level: 'error',
          category: 'ctx',
          message: 'ok',
          context: { blob: 'x'.repeat(16385) }
        })
      });
      expect(tooLongCtx.status).toBe(400);

      // Expired lease rejected before reaper runs (checkpoint, complete, fail -> 409)
      // and heartbeat without valid renewed lease emits no task.progress SSE event.
      const w = shortStore.registerWorker({ id: 'w-exp', capabilities: SAMPLE_CAPS });
      const { tasks } = shortStore.createJob({
        name: 'exp-before-reap',
        tasks: [{ id: 't-exp', executor: 'builtin-demo', payload: {} }]
      });
      const lease = shortStore.claimTask(w.id)!;
      await new Promise((resolve) => setTimeout(resolve, 90));

      const lateComplete = await fetch(`${shortUrl}/api/tasks/${tasks[0]!.id}/complete`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ workerId: w.id, leaseToken: lease.leaseToken, result: 1 })
      });
      expect(lateComplete.status).toBe(409);

      const lateFail = await fetch(`${shortUrl}/api/tasks/${tasks[0]!.id}/fail`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ workerId: w.id, leaseToken: lease.leaseToken, error: 'late' })
      });
      expect(lateFail.status).toBe(409);

      const lateCkpt = await fetch(`${shortUrl}/api/tasks/${tasks[0]!.id}/checkpoint`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          workerId: w.id,
          leaseToken: lease.leaseToken,
          seq: 1,
          progress: 0.5,
          state: {}
        })
      });
      expect(lateCkpt.status).toBe(409);

      const hbAc = new AbortController();
      const hbSse = await fetch(`${shortUrl}/api/events`, { signal: hbAc.signal });
      const hbReader = hbSse.body!.getReader();
      const hbDecoder = new TextDecoder();
      await hbReader.read(); // initial snapshot

      const hbRes = await fetch(`${shortUrl}/api/workers/${w.id}/heartbeat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          leaseToken: lease.leaseToken,
          progress: 0.8,
          progressMessage: 'stale'
        })
      });
      expect(hbRes.status).toBe(200);
      const hbJson = (await hbRes.json()) as { leaseExpiresAt?: number };
      expect(hbJson.leaseExpiresAt).toBeUndefined();
      expect(shortStore.getTask(tasks[0]!.id)?.progress).toBe(0);

      let hbSseText = '';
      while (!hbSseText.includes('event: worker.updated')) {
        const chunk = await hbReader.read();
        if (chunk.done) {
          break;
        }
        hbSseText += hbDecoder.decode(chunk.value);
      }
      hbAc.abort();
      expect(hbSseText).not.toContain('event: task.progress');

      // Also verify CLI emits --json on parse errors and rejects poll < 10.
      const outLines: string[] = [];
      const parseCode = await runCli(['status', '--json', '--url'], {
        stdout: (l) => outLines.push(l),
        stderr: () => undefined,
        readStdin: async () => ''
      });
      expect(parseCode).toBe(1);
      expect(JSON.parse(outLines[0]!).ok).toBe(false);

      const pollCode = await runCli(['wait', 'j1', '--poll', '5'], {
        stdout: () => undefined,
        stderr: () => undefined,
        readStdin: async () => ''
      });
      expect(pollCode).toBe(1);
    } finally {
      await shortCoord.stop();
      shortStore.close();
    }
  });

  it('Round 2 regressions: per-request httpsUrl + SSE, corrupt PEM cleanup, HEAD /join.*, progress workerId spoof, upfront 413, SSE cap before snapshot, post-commit SSE events, --trust-proxy, streamFile 500 headers, and join_standalone --json', async () => {
    const httpMod = await import('node:http');
    const netMod = await import('node:net');

    // 1) Corrupt PEM closes HTTP server and clears url / httpsUrl.
    const badTlsCoord = createCoordinatorServer({
      store,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0,
      tls: { cert: 'NOT_A_PEM', key: 'NOT_A_KEY', httpsPort: 0 }
    });
    await expect(badTlsCoord.start(0, '127.0.0.1')).rejects.toThrow();
    expect(badTlsCoord.url).toBe('');
    expect(badTlsCoord.httpsUrl).toBeUndefined();
    expect(badTlsCoord.httpsServer).toBeUndefined();

    // 2) Per-request requestHttpsUrl(req) on /api/health, /api/snapshot, and SSE initial snapshot.
    const keyPath = path.join(tmpDir, 'r2-key.pem');
    const certPath = path.join(tmpDir, 'r2-cert.pem');
    const gen = spawnSync(
      'openssl',
      [
        'req',
        '-x509',
        '-newkey',
        'rsa:2048',
        '-nodes',
        '-keyout',
        keyPath,
        '-out',
        certPath,
        '-days',
        '1',
        '-subj',
        '/CN=127.0.0.1'
      ],
      { encoding: 'utf8' }
    );
    if (gen.status === 0) {
      const tlsCoord = createCoordinatorServer({
        store,
        reaperIntervalMs: 0,
        sseKeepaliveMs: 0,
        tls: { certPath, keyPath, httpsPort: 0 }
      });
      try {
        const httpUrl = await tlsCoord.start(0, '127.0.0.1');
        const boundHttpsPort = new URL(tlsCoord.httpsUrl!).port;
        const parsedHttp = new URL(httpUrl);

        const rawGet = (reqPath: string, hostHeader?: string) =>
          new Promise<{ status: number; body: string }>((resolve, reject) => {
            const headers: Record<string, string> = {};
            if (hostHeader !== undefined) {
              headers.Host = hostHeader;
            }
            const req = httpMod.request(
              {
                hostname: parsedHttp.hostname,
                port: Number(parsedHttp.port),
                path: reqPath,
                method: 'GET',
                headers
              },
              (res) => {
                const chunks: Buffer[] = [];
                res.on('data', (c) => chunks.push(Buffer.from(c)));
                res.on('end', () =>
                  resolve({ status: res.statusCode ?? 0, body: Buffer.concat(chunks).toString('utf8') })
                );
              }
            );
            req.on('error', reject);
            req.end();
          });

        const lanHealth = JSON.parse((await rawGet('/api/health', 'lan-box.local:8765')).body) as {
          httpsUrl?: string;
        };
        expect(lanHealth.httpsUrl).toBe(`https://lan-box.local:${boundHttpsPort}`);

        const v6Snap = JSON.parse((await rawGet('/api/snapshot', '[::1]:8765')).body) as {
          httpsUrl?: string;
        };
        expect(v6Snap.httpsUrl).toBe(`https://[::1]:${boundHttpsPort}`);

        const badHostHealth = JSON.parse((await rawGet('/api/health', 'bad host/evil')).body) as {
          httpsUrl?: string;
        };
        expect(badHostHealth.httpsUrl).toBe(tlsCoord.httpsUrl);

        const sseFirst = await new Promise<string>((resolve, reject) => {
          const req = httpMod.request(
            {
              hostname: parsedHttp.hostname,
              port: Number(parsedHttp.port),
              path: '/api/events',
              method: 'GET',
              headers: { Host: 'sse-host.local:9999' }
            },
            (res) => {
              res.once('data', (chunk) => {
                const text = chunk.toString('utf8');
                req.destroy();
                resolve(text);
              });
            }
          );
          req.on('error', () => undefined);
          req.end();
        });
        expect(sseFirst).toContain(`"httpsUrl":"https://sse-host.local:${boundHttpsPort}"`);
      } finally {
        await tlsCoord.stop();
      }
    }

    // 3) HEAD on /join.{mjs,sh,ps1} returns 200 with Content-Length and empty body.
    for (const joinPath of ['/join.mjs', '/join.sh', '/join.ps1']) {
      const headRes = await fetch(`${baseUrl}${joinPath}`, { method: 'HEAD' });
      expect(headRes.status).toBe(200);
      expect(Number(headRes.headers.get('content-length'))).toBeGreaterThan(0);
      expect(await headRes.text()).toBe('');
    }

    // 4) body.progress.workerId cannot override URL workerId.
    const wA = store.registerWorker({ id: 'w-spoof-a', capabilities: SAMPLE_CAPS });
    const wB = store.registerWorker({ id: 'w-spoof-b', capabilities: SAMPLE_CAPS });
    store.createJob({
      id: 'j-spoof',
      name: 'spoof',
      tasks: [{ id: 't-spoof', executor: 'builtin-demo', payload: {} }]
    });
    const lSpoof = store.claimTask(wA.id, { preferredTaskId: 't-spoof' })!;
    const spoofHb = await fetch(`${baseUrl}/api/workers/${wB.id}/heartbeat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        progress: { workerId: wA.id, leaseToken: lSpoof.leaseToken, progress: 0.9 }
      })
    });
    expect(spoofHb.status).toBe(200);
    expect(store.getTask('t-spoof')?.progress).toBe(0);

    // 5) Upfront oversized Content-Length returns 413 without streaming body.
    const parsedBase = new URL(baseUrl);
    const status413 = await new Promise<string>((resolve, reject) => {
      const sock = netMod.createConnection(Number(parsedBase.port), parsedBase.hostname, () => {
        sock.write(
          `POST /api/jobs HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: ${32 * 1024 * 1024}\r\nConnection: close\r\n\r\n`
        );
      });
      let data = '';
      sock.on('data', (chunk) => {
        data += chunk.toString('utf8');
      });
      sock.on('end', () => resolve(data.split('\r\n')[0] ?? ''));
      sock.on('error', reject);
    });
    expect(status413).toContain('413');

    // 6) GET /api/events checks SSE cap BEFORE calling store.getSnapshot().
    let snapshotCalls = 0;
    const capStore = new GridStore(':memory:');
    const origSnap = capStore.getSnapshot.bind(capStore);
    capStore.getSnapshot = () => {
      snapshotCalls += 1;
      return origSnap();
    };
    const capCoord = createCoordinatorServer({
      store: capStore,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0,
      sseMaxClients: 1
    });
    const capUrl = await capCoord.start(0, '127.0.0.1');
    try {
      const ac1 = new AbortController();
      const s1 = await fetch(`${capUrl}/api/events`, { signal: ac1.signal });
      expect(s1.status).toBe(200);
      expect(snapshotCalls).toBe(1);
      const s2 = await fetch(`${capUrl}/api/events`);
      expect(s2.status).toBe(503);
      expect(snapshotCalls).toBe(1);
      ac1.abort();
    } finally {
      await capCoord.stop();
      capStore.close();
    }

    // 7) Post-commit SSE events on offline, cancel (no dupes on terminal + worker.updated), and reaper (worker.updated).
    const evStore = new GridStore(':memory:', { defaultLeaseMs: 40, workerOfflineMs: 60_000 });
    const evCoord = createCoordinatorServer({
      store: evStore,
      reaperIntervalMs: 50,
      sseKeepaliveMs: 0
    });
    const evUrl = await evCoord.start(0, '127.0.0.1');
    try {
      const evAc = new AbortController();
      const evRes = await fetch(`${evUrl}/api/events`, { signal: evAc.signal });
      const evReader = evRes.body!.getReader();
      const evDec = new TextDecoder();
      let evBuf = '';
      const pumpUntil = async (token: string): Promise<void> => {
        const deadline = Date.now() + 2_000;
        while (!evBuf.includes(token)) {
          if (Date.now() > deadline) {
            throw new Error(`Timed out waiting for SSE "${token}". Got:\n${evBuf}`);
          }
          const next = await evReader.read();
          if (next.done) {
            break;
          }
          evBuf += evDec.decode(next.value);
        }
      };

      await pumpUntil('event: snapshot');
      evBuf = '';

      // Offline requeues task and emits task.requeued, job.updated, worker.offline.
      const wOff = evStore.registerWorker({ id: 'w-ev-off', capabilities: SAMPLE_CAPS });
      evStore.createJob({
        id: 'j-ev-off',
        name: 'ev-off',
        tasks: [{ id: 't-ev-off', executor: 'builtin-demo', payload: {}, maxAttempts: 2 }]
      });
      evStore.claimTask(wOff.id, { preferredTaskId: 't-ev-off' });
      const offRes = await fetch(`${evUrl}/api/workers/${wOff.id}/offline`, { method: 'POST' });
      expect(offRes.status).toBe(200);
      await pumpUntil('event: worker.offline');
      expect(evBuf).toContain('event: task.requeued');
      expect(evBuf).toContain('event: job.updated');

      // Cancel releases worker and emits worker.updated + job.updated; repeat cancel emits nothing.
      evBuf = '';
      const wCan = evStore.registerWorker({ id: 'w-ev-can', capabilities: SAMPLE_CAPS });
      evStore.createJob({
        id: 'j-ev-can',
        name: 'ev-can',
        tasks: [{ id: 't-ev-can', executor: 'builtin-demo', payload: {} }]
      });
      evStore.claimTask(wCan.id, { preferredTaskId: 't-ev-can' });
      const can1 = await fetch(`${evUrl}/api/jobs/j-ev-can/cancel`, { method: 'POST' });
      expect(can1.status).toBe(200);
      await pumpUntil('event: job.updated');
      expect(evBuf).toContain('event: task.cancelled');
      expect(evBuf).toContain('event: worker.updated');

      evBuf = '';
      const can2 = await fetch(`${evUrl}/api/jobs/j-ev-can/cancel`, { method: 'POST' });
      expect(can2.status).toBe(200);
      // Trigger a heartbeat event marker and verify no duplicate cancel events preceded it.
      evStore.heartbeatWorker(wCan.id);
      await fetch(`${evUrl}/api/workers/${wCan.id}/heartbeat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{}'
      });
      await pumpUntil('event: worker.updated');
      expect(evBuf).not.toContain('event: task.cancelled');
      expect(evBuf).not.toContain('event: job.updated');

      // Reaper releases expired task and emits worker.updated.
      evBuf = '';
      evStore.createJob({
        id: 'j-ev-reap',
        name: 'ev-reap',
        tasks: [{ id: 't-ev-reap', executor: 'builtin-demo', payload: {}, maxAttempts: 2 }]
      });
      evStore.claimTask(wCan.id, { preferredTaskId: 't-ev-reap' });
      await pumpUntil('event: worker.updated');
      expect(evBuf).toContain('event: task.requeued');

      evAc.abort();
    } finally {
      await evCoord.stop();
      evStore.close();
    }

    // 8) cli.ts parses --trust-proxy cleanly.
    const parsedProxy = parseCliArgs(['serve', '--trust-proxy']);
    expect(parsedProxy.flags['trust-proxy']).toBe(true);
    const parsedProxyFalse = parseCliArgs(['serve', '--trust-proxy=false']);
    expect(parsedProxyFalse.flags['trust-proxy']).toBe(false);

    // 9) assets.ts streamFile error path clears stale headers and sends Content-Length: 21.
    const streamMod = await import('node:stream');
    const { vi } = await import('vitest');
    vi.resetModules();
    vi.doMock('node:fs', async () => {
      const actual = await vi.importActual<typeof import('node:fs')>('node:fs');
      return {
        ...actual,
        createReadStream: () => {
          const broken = new streamMod.PassThrough();
          process.nextTick(() => broken.destroy(new Error('disk read failure')));
          return broken as unknown as ReturnType<typeof actual.createReadStream>;
        }
      };
    });
    try {
      const { serveStaticFile: mockedServeStaticFile } = await import('../src/assets.js');
      const mockErrHeaders = new Map<string, string>();
      const errRes = new EventEmitter() as unknown as ServerResponse & {
        statusCode: number;
        headersSent: boolean;
        writableEnded: boolean;
        destroyed: boolean;
        body: string;
      };
      errRes.statusCode = 0;
      errRes.headersSent = false;
      errRes.writableEnded = false;
      errRes.destroyed = false;
      errRes.body = '';
      errRes.setHeader = ((name: string, value: string | number) => {
        mockErrHeaders.set(name.toLowerCase(), String(value));
        return errRes;
      }) as ServerResponse['setHeader'];
      errRes.removeHeader = ((name: string) => {
        mockErrHeaders.delete(name.toLowerCase());
      }) as ServerResponse['removeHeader'];
      errRes.end = ((chunk?: unknown) => {
        if (chunk !== undefined) {
          errRes.body += String(chunk);
        }
        errRes.writableEnded = true;
        return errRes;
      }) as ServerResponse['end'];
      errRes.write = (() => true) as ServerResponse['write'];
      await mockedServeStaticFile(
        { method: 'GET', headers: { range: 'bytes=0-3' } } as import('node:http').IncomingMessage,
        errRes,
        assetsDir,
        '/blob.bin'
      );
      expect(errRes.statusCode).toBe(500);
      expect(errRes.body).toBe('Internal Server Error');
      expect(mockErrHeaders.get('content-length')).toBe('21');
      expect(mockErrHeaders.has('content-range')).toBe(false);
      expect(mockErrHeaders.has('etag')).toBe(false);
      expect(mockErrHeaders.has('last-modified')).toBe(false);
      expect(mockErrHeaders.has('accept-ranges')).toBe(false);
    } finally {
      vi.doUnmock('node:fs');
      vi.resetModules();
    }

    // 10) join_standalone --json emits JSON errors on parse errors and deduplicates fatal diagnostic.
    const mjsText = await (await fetch(`${baseUrl}/join.mjs`)).text();
    const standaloneFile = path.join(os.tmpdir(), `tabgrid-join-r2-${process.pid}-${Date.now()}.mjs`);
    try {
      await writeFile(standaloneFile, mjsText, 'utf8');
      const badFlag = spawnSync(process.execPath, [standaloneFile, '--json', '--bogus-flag'], {
        cwd: os.tmpdir(),
        encoding: 'utf8'
      });
      expect(badFlag.status).toBe(1);
      const parsedErr = JSON.parse(badFlag.stdout.trim()) as { ok: boolean; error: string };
      expect(parsedErr.ok).toBe(false);
      expect(parsedErr.error).toContain('Unknown flag');
    } finally {
      await rm(standaloneFile, { force: true });
    }

    // Confirm fatal diagnostic deduplication with reportFatalDiagnostic: false.
    const diagCategories: string[] = [];
    const fakeCoord = httpMod.createServer((req, res) => {
      if (req.url === '/api/diagnostics') {
        const chunks: Buffer[] = [];
        req.on('data', (c) => chunks.push(Buffer.from(c)));
        req.on('end', () => {
          try {
            const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
              category?: string;
            };
            diagCategories.push(parsed.category ?? 'unknown');
          } catch {
            diagCategories.push('unparseable');
          }
          res.statusCode = 201;
          res.end('{}');
        });
        return;
      }
      res.statusCode = 500;
      res.setHeader('Content-Type', 'application/json');
      res.end('{"error":"boom"}');
    });
    await new Promise<void>((resolve) => fakeCoord.listen(0, '127.0.0.1', () => resolve()));
    const fakePort = (fakeCoord.address() as import('node:net').AddressInfo).port;
    const fakeUrl = `http://127.0.0.1:${fakePort}`;
    try {
      const mjsFailText = await (await fetch(`${baseUrl}/join.mjs`)).text();
      const standaloneFailFile = path.join(os.tmpdir(), `tabgrid-join-diag-${process.pid}-${Date.now()}.mjs`);
      try {
        await writeFile(standaloneFailFile, mjsFailText, 'utf8');
        const { execFile } = await import('node:child_process');
        const { promisify } = await import('node:util');
        const execFileAsync = promisify(execFile);
        const failOutcome = await execFileAsync(
          process.execPath,
          [standaloneFailFile, '--url', fakeUrl, '--no-benchmark', '--json'],
          { cwd: os.tmpdir(), encoding: 'utf8' }
        ).catch((e: { code?: number; stdout?: string; stderr?: string }) => e);
        expect(failOutcome.code).toBe(1);
        const outLines = (failOutcome.stdout ?? '')
          .trim()
          .split(/\r?\n/)
          .filter((l) => l.length > 0)
          .map((l) => JSON.parse(l) as { ok?: boolean; error?: string; event?: string });
        const errJson = outLines[outLines.length - 1]!;
        expect(errJson.ok).toBe(false);
        expect((errJson.error ?? '').length).toBeGreaterThan(0);
        expect(diagCategories.filter((c) => c === 'uncaught_exception')).toHaveLength(1);
      } finally {
        await rm(standaloneFailFile, { force: true });
      }
    } finally {
      await new Promise<void>((resolve) => fakeCoord.close(() => resolve()));
    }
  });

  it('supports dynamic buildVersion, cache-busting headers, remote reload endpoint/CLI, and node_worker reload logging', async () => {
    await mkdir(path.join(uiDir, '_ui'), { recursive: true });
    await writeFile(path.join(uiDir, '_ui', 'app.abc123.js'), 'console.log(1);', 'utf8');
    await writeFile(path.join(uiDir, 'robots.txt'), 'User-agent: *', 'utf8');

    const indexPath = path.join(uiDir, 'index.html');
    const htmlV1 = '<!doctype html><html><body>v1</body></html>';
    await writeFile(indexPath, htmlV1, 'utf8');
    const expectedV1 = `0.1.0-${createHash('sha256').update(htmlV1).digest('hex').slice(0, 16)}`;

    // 1) buildVersion appears on /api/health, /api/snapshot, and initial SSE snapshot.
    const healthV1Res = await fetch(`${baseUrl}/api/health`);
    expect(healthV1Res.status).toBe(200);
    expect(healthV1Res.headers.get('cache-control')).toBe('no-store, no-cache, must-revalidate');
    expect(healthV1Res.headers.get('pragma')).toBe('no-cache');
    const healthV1 = (await healthV1Res.json()) as { buildVersion?: string };
    expect(healthV1.buildVersion).toBe(expectedV1);

    const snapV1Res = await fetch(`${baseUrl}/api/snapshot`);
    expect(snapV1Res.status).toBe(200);
    const snapV1 = (await snapV1Res.json()) as ClusterSnapshot;
    expect(snapV1.buildVersion).toBe(expectedV1);

    // 2) Exact cache-busting headers across index.html, SPA fallback, /_ui/*, non-hashed UI, /api/events, and /join.*.
    const rootRes = await fetch(`${baseUrl}/`);
    expect(rootRes.status).toBe(200);
    expect(rootRes.headers.get('cache-control')).toBe(
      'no-store, no-cache, must-revalidate, max-age=0'
    );
    expect(rootRes.headers.get('pragma')).toBe('no-cache');
    expect(rootRes.headers.get('expires')).toBe('0');
    expect(rootRes.headers.get('etag')).toBeNull();
    expect(rootRes.headers.get('last-modified')).toBeNull();

    const spaRes = await fetch(`${baseUrl}/some/client/route`, {
      headers: { 'If-None-Match': '*' }
    });
    expect(spaRes.status).toBe(200);
    expect(spaRes.headers.get('cache-control')).toBe(
      'no-store, no-cache, must-revalidate, max-age=0'
    );
    expect(spaRes.headers.get('pragma')).toBe('no-cache');
    expect(spaRes.headers.get('expires')).toBe('0');
    expect(spaRes.headers.get('etag')).toBeNull();
    expect(spaRes.headers.get('last-modified')).toBeNull();

    const hashedRes = await fetch(`${baseUrl}/_ui/app.abc123.js`);
    expect(hashedRes.status).toBe(200);
    expect(hashedRes.headers.get('cache-control')).toBe('public, max-age=31536000, immutable');

    const unhashedUiRes = await fetch(`${baseUrl}/robots.txt`);
    expect(unhashedUiRes.status).toBe(200);
    expect(unhashedUiRes.headers.get('cache-control')).toBe('no-cache, must-revalidate');

    // 3) Dynamic buildVersion updates immediately when index.html changes on disk (no restart).
    const htmlV2 = '<!doctype html><html><body>v2-updated-build</body></html>';
    await writeFile(indexPath, htmlV2, 'utf8');
    const expectedV2 = `0.1.0-${createHash('sha256').update(htmlV2).digest('hex').slice(0, 16)}`;
    expect(expectedV2).not.toBe(expectedV1);

    const healthV2 = (await (await fetch(`${baseUrl}/api/health`)).json()) as {
      buildVersion?: string;
    };
    expect(healthV2.buildVersion).toBe(expectedV2);

    // 4) SSE initial snapshot carries updated buildVersion and no-cache, no-transform header.
    const sseAc = new AbortController();
    const sseRes = await fetch(`${baseUrl}/api/events`, { signal: sseAc.signal });
    expect(sseRes.status).toBe(200);
    expect(sseRes.headers.get('cache-control')).toBe('no-cache, no-transform');
    const reader = sseRes.body!.getReader();
    const decoder = new TextDecoder();
    let sseBuf = '';
    const waitForToken = async (token: string): Promise<void> => {
      const deadline = Date.now() + 2_000;
      while (!sseBuf.includes(token)) {
        if (Date.now() > deadline) {
          throw new Error(`Timed out waiting for "${token}" in SSE buffer:\n${sseBuf}`);
        }
        const next = await reader.read();
        if (next.done) break;
        sseBuf += decoder.decode(next.value, { stream: true });
      }
    };

    try {
      await waitForToken('event: snapshot');
      const snapLine = sseBuf.split(/\r?\n/).find((l) => l.startsWith('data: '));
      expect(snapLine).toBeTruthy();
      const snapEv = JSON.parse(snapLine!.slice(6)) as {
        type: string;
        data: ClusterSnapshot;
      };
      expect(snapEv.type).toBe('snapshot');
      expect(snapEv.data.buildVersion).toBe(expectedV2);

      // 5) POST /api/workers/reload validation 400s.
      const badWorkerId = await fetch(`${baseUrl}/api/workers/reload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ workerId: '   ' })
      });
      expect(badWorkerId.status).toBe(400);

      const longWorkerId = await fetch(`${baseUrl}/api/workers/reload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ workerId: 'x'.repeat(129) })
      });
      expect(longWorkerId.status).toBe(400);

      const longReason = await fetch(`${baseUrl}/api/workers/reload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason: 'r'.repeat(501) })
      });
      expect(longReason.status).toBe(400);

      // 6) POST /api/workers/reload with empty body broadcasts to all.
      sseBuf = '';
      const reloadAllRes = await fetch(`${baseUrl}/api/workers/reload`, {
        method: 'POST'
      });
      expect(reloadAllRes.status).toBe(200);
      const reloadAll = (await reloadAllRes.json()) as {
        ok: boolean;
        workerId?: string;
        reason?: string;
        buildVersion: string;
        deliveredAt: number;
      };
      expect(reloadAll.ok).toBe(true);
      expect(reloadAll.workerId).toBeUndefined();
      expect(reloadAll.buildVersion).toBe(expectedV2);
      expect(typeof reloadAll.deliveredAt).toBe('number');

      await waitForToken('event: worker.reload');
      expect(sseBuf).toContain(expectedV2);

      // 7) Targeted POST /api/workers/reload broadcasts workerId + reason.
      sseBuf = '';
      const reloadOneRes = await fetch(`${baseUrl}/api/workers/reload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ workerId: '  wrk-target  ', reason: '  hotfix  ' })
      });
      expect(reloadOneRes.status).toBe(200);
      const reloadOne = (await reloadOneRes.json()) as {
        ok: boolean;
        workerId?: string;
        reason?: string;
        buildVersion: string;
      };
      expect(reloadOne.workerId).toBe('wrk-target');
      expect(reloadOne.reason).toBe('hotfix');
      expect(reloadOne.buildVersion).toBe(expectedV2);

      await waitForToken('wrk-target');
      expect(sseBuf).toContain('hotfix');

      // 8) CLI `tabgrid reload --json` and help text.
      const out: string[] = [];
      const err: string[] = [];
      const helpCode = await runCli(['--help'], {
        stdout: (l) => out.push(l),
        stderr: (l) => err.push(l),
        readStdin: async () => ''
      });
      expect(helpCode).toBe(0);
      expect(out.join('\n')).toContain('reload');

      out.length = 0;
      sseBuf = '';
      const cliCode = await runCli(
        ['reload', '--url', baseUrl, '--worker', 'wrk-cli', '--reason', 'cli roll', '--json'],
        {
          stdout: (l) => out.push(l),
          stderr: (l) => err.push(l),
          readStdin: async () => ''
        }
      );
      expect(cliCode).toBe(0);
      const cliJson = JSON.parse(out[0]!) as {
        ok: boolean;
        workerId?: string;
        reason?: string;
        buildVersion: string;
      };
      expect(cliJson.ok).toBe(true);
      expect(cliJson.workerId).toBe('wrk-cli');
      expect(cliJson.reason).toBe('cli roll');
      expect(cliJson.buildVersion).toBe(expectedV2);
      await waitForToken('wrk-cli');
    } finally {
      sseAc.abort();
    }

    // Wait for step 8's aborted SSE client to detach so broker.clientCount reflects step 9 only.
    const waitDetach = Date.now() + 2_000;
    while (coord.broker.clientCount > 0 && Date.now() < waitDetach) {
      await new Promise((r) => setTimeout(r, 10));
    }

    // 9) node_worker logs matching worker.reload SSE events and drains cleanly with exit code 75.
    const { runTerminalWorker } = await import('../src/node_worker.js');
    const worker1Lines: string[] = [];
    const worker1Ac = new AbortController();
    const worker1Task = runTerminalWorker({
      url: baseUrl,
      workerId: 'term-reload-1',
      name: 'reload-box',
      runBenchmark: false,
      signal: worker1Ac.signal,
      heartbeatIntervalMs: 100,
      stdout: (l) => worker1Lines.push(l)
    });

    try {
      const waitBroker = Date.now() + 2_000;
      while (
        (!worker1Lines.some((l) => l.includes('TabGrid Terminal Worker Subscribed')) ||
          coord.broker.clientCount < 1) &&
        Date.now() < waitBroker
      ) {
        await new Promise((r) => setTimeout(r, 15));
      }
      expect(coord.broker.clientCount).toBeGreaterThanOrEqual(1);

      await fetch(`${baseUrl}/api/workers/reload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ workerId: 'other-worker', reason: 'skip me' })
      });
      await fetch(`${baseUrl}/api/workers/reload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ workerId: 'term-reload-1', reason: 'upgrade now' })
      });

      const worker1Exit = await worker1Task;
      expect(worker1Exit).toBe(TABGRID_RESTART_EXIT_CODE);
      expect(worker1Lines.some((l) => l.includes('skip me'))).toBe(false);
      expect(
        worker1Lines.some((l) => l.includes('upgrade now') && l.includes(expectedV2))
      ).toBe(true);
    } finally {
      worker1Ac.abort();
      await worker1Task.catch(() => 0);
    }

    const worker2Lines: string[] = [];
    const worker2Ac = new AbortController();
    const worker2Task = runTerminalWorker({
      url: baseUrl,
      workerId: 'term-reload-2',
      name: 'reload-box-2',
      runBenchmark: false,
      signal: worker2Ac.signal,
      heartbeatIntervalMs: 100,
      stdout: (l) => worker2Lines.push(l)
    });

    try {
      const waitBroker2 = Date.now() + 2_000;
      while (
        (!worker2Lines.some((l) => l.includes('TabGrid Terminal Worker Subscribed')) ||
          coord.broker.clientCount < 1) &&
        Date.now() < waitBroker2
      ) {
        await new Promise((r) => setTimeout(r, 15));
      }
      expect(coord.broker.clientCount).toBeGreaterThanOrEqual(1);

      await fetch(`${baseUrl}/api/workers/reload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason: 'all reload' })
      });

      const worker2Exit = await worker2Task;
      expect(worker2Exit).toBe(TABGRID_RESTART_EXIT_CODE);
      expect(
        worker2Lines.some((l) => l.includes('all reload') && l.includes(expectedV2))
      ).toBe(true);
    } finally {
      worker2Ac.abort();
      await worker2Task.catch(() => 0);
    }

    // 10) Fallback buildVersion when uiDistDir/index.html is missing.
    const noUiStore = new GridStore(':memory:');
    const noUiCoord = createCoordinatorServer({
      store: noUiStore,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    const noUiUrl = await noUiCoord.start(0, '127.0.0.1');
    try {
      const fbHealth = (await (await fetch(`${noUiUrl}/api/health`)).json()) as {
        buildVersion?: string;
      };
      expect(fbHealth.buildVersion).toMatch(/^0\.1\.0-nobuild-\d+$/);
    } finally {
      await noUiCoord.stop();
      noUiStore.close();
    }
  });

  it('Round 3: hardens static cache-control, 416/500 headers, taskId mismatch, Host validation, start/stop concurrency, SSE bounds, and CLI flags', async () => {
    await mkdir(path.join(uiDir, '_ui'), { recursive: true });
    await writeFile(path.join(uiDir, '_ui', 'bundle.abc.js'), 'export const v = 1;', 'utf8');
    await writeFile(path.join(uiDir, 'favicon.ico'), 'ico', 'utf8');

    const rawGet = async (
      reqPath: string,
      headers: Record<string, string> = {}
    ): Promise<{ status: number; headers: Record<string, string | string[] | undefined>; body: string }> => {
      const parsedBase = new URL(baseUrl);
      const { default: http } = await import('node:http');
      return new Promise((resolve, reject) => {
        const req = http.get(
          {
            hostname: parsedBase.hostname,
            port: Number(parsedBase.port),
            path: reqPath,
            headers
          },
          (res) => {
            const chunks: Buffer[] = [];
            res.on('data', (chunk) => chunks.push(Buffer.from(chunk)));
            res.on('end', () =>
              resolve({
                status: res.statusCode ?? 0,
                headers: res.headers,
                body: Buffer.concat(chunks).toString('utf8')
              })
            );
          }
        );
        req.on('error', reject);
      });
    };

    // 1) Reject dot-dot traversal segments BEFORE normalizing in static UI handler.
    const bypassIndex = await rawGet('/_ui/%2e%2e/index.html');
    expect(bypassIndex.status).toBe(403);

    const bypassFav = await rawGet('/_ui/../favicon.ico');
    expect(bypassFav.status).toBe(403);

    const rootTraversal = await rawGet('/%2e%2e/secret');
    expect(rootTraversal.status).toBe(403);

    const encodedIndex = await rawGet('/%69ndex.html');
    expect(encodedIndex.status).toBe(200);
    expect(String(encodedIndex.headers['cache-control'])).toContain('no-store');

    const encodedHashed = await rawGet('/%5fui/bundle.abc.js');
    expect(encodedHashed.status).toBe(200);
    expect(String(encodedHashed.headers['cache-control'])).toContain('immutable');

    const badUri = await rawGet('/_ui/%E0%A4%A');
    expect(badUri.status).toBe(400);

    // 2) 416 on immutable hashed asset must return Cache-Control: no-store and no ETag/immutable leak.
    const range416 = await rawGet('/_ui/bundle.abc.js', { Range: 'bytes=999-1000' });
    expect(range416.status).toBe(416);
    expect(range416.headers['cache-control']).toBe('no-store');
    expect(range416.headers['etag']).toBeUndefined();

    // 3) Host validation in requestOrigin() falls back safely on malformed authorities.
    const badHostSh = await rawGet('/join.sh', { Host: ':::' });
    expect(badHostSh.status).toBe(200);
    expect(badHostSh.headers['x-content-type-options']).toBe('nosniff');
    expect(badHostSh.body).toContain(`curl -fsSL "${baseUrl}/join.mjs"`);
    expect(badHostSh.body).not.toContain('exec node');

    const badHost2 = await rawGet('/join.sh', { Host: 'a:b:c' });
    expect(badHost2.status).toBe(200);
    expect(badHost2.body).toContain(`curl -fsSL "${baseUrl}/join.mjs"`);

    const validLanHost = await rawGet('/join.sh', { Host: 'grid.example.local:8765' });
    expect(validLanHost.status).toBe(200);
    expect(validLanHost.body).toContain('http://grid.example.local:8765/join.mjs');

    // 4) Task complete/fail body taskId mismatch returns 400.
    const w = store.registerWorker({ id: 'w-r3', capabilities: SAMPLE_CAPS });
    const { tasks } = store.createJob({
      name: 'Mismatch Job',
      tasks: [{ id: 't-r3', executor: 'builtin-demo', payload: {} }]
    });
    const lease = store.claimTask(w.id, { preferredTaskId: tasks[0]!.id })!;

    const mismatchComplete = await fetch(`${baseUrl}/api/tasks/${lease.task.id}/complete`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        taskId: 'other-task-id',
        workerId: w.id,
        leaseToken: lease.leaseToken,
        result: { ok: true }
      })
    });
    expect(mismatchComplete.status).toBe(400);

    const mismatchFail = await fetch(`${baseUrl}/api/tasks/${lease.task.id}/fail`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        taskId: 'other-task-id',
        workerId: w.id,
        leaseToken: lease.leaseToken,
        error: 'oops'
      })
    });
    expect(mismatchFail.status).toBe(400);

    // Public routes must strip activeLeaseToken / leaseToken.
    const workersJson = (await (await fetch(`${baseUrl}/api/workers`)).json()) as {
      workers: Array<Record<string, unknown>>;
    };
    expect(workersJson.workers.some((wk) => 'activeLeaseToken' in wk)).toBe(false);

    const snapJson = (await (await fetch(`${baseUrl}/api/snapshot`)).json()) as {
      workers: Array<Record<string, unknown>>;
      recentTasks: Array<Record<string, unknown>>;
    };
    expect(snapJson.workers.some((wk) => 'activeLeaseToken' in wk)).toBe(false);
    expect(snapJson.recentTasks.some((t) => 'leaseToken' in t)).toBe(false);

    const jobJson = (await (await fetch(`${baseUrl}/api/jobs/${lease.task.jobId}`)).json()) as {
      tasks: Array<Record<string, unknown>>;
    };
    expect(jobJson.tasks.some((t) => 'leaseToken' in t)).toBe(false);

    // 5) Double-start guard.
    await expect(coord.start(0, '127.0.0.1')).rejects.toThrow(/already running/i);

    // 6) SseBroker pre-write buffer overflow check and addClient() false on failed initial write.
    const tightBroker = new SseBroker({ keepaliveIntervalMs: 0, maxBufferedBytes: 64 });
    const failingRes = new MockSseResponse();
    failingRes.throwOnWrite = true;
    expect(tightBroker.addClient(failingRes as unknown as ServerResponse, makeEmptySnapshot())).toBe(false);
    expect(tightBroker.clientCount).toBe(0);

    const preCheckRes = new MockSseResponse() as MockSseResponse & { writableLength: number };
    preCheckRes.writableLength = 0;
    const hugeBroker = new SseBroker({ keepaliveIntervalMs: 0, maxBufferedBytes: 100 });
    expect(hugeBroker.addClient(preCheckRes as unknown as ServerResponse, makeEmptySnapshot())).toBe(false);
    expect(preCheckRes.chunks).toHaveLength(0);
    expect(preCheckRes.destroyed).toBe(true);
    tightBroker.close();
    hugeBroker.close();

    // 7) CLI rejects invalid boolean values and documents --cors-origin / --reaper-interval-ms.
    expect(() => parseCliArgs(['nodes', '--json=maybe'])).toThrow(/valid boolean/i);
    const helpLines: string[] = [];
    await runCli(['--help'], {
      stdout: (l) => helpLines.push(l),
      stderr: () => undefined,
      readStdin: async () => ''
    });
    const helpText = helpLines.join('\n');
    expect(helpText).toContain('--cors-origin');
    expect(helpText).toContain('--reaper-interval-ms');
    expect(helpText).toContain('--insecure');
  });

  it('detects local HTTPS origins and emits self-signed bypass only for local HTTPS in /join.sh and /join.ps1', async () => {
    for (const local of [
      'https://localhost:8443',
      'https://sub.localhost:8443',
      'https://127.0.0.1:8443',
      'https://127.0.0.2:8443',
      'https://169.254.1.1:8443',
      'https://[::1]:8443',
      'https://[fe80::1]:8443',
      'https://[febf::1]:8443',
      'https://[fc00::1]:8443',
      'https://[fd12:3456::1]:8443',
      'https://[::ffff:127.0.0.1]:8443',
      'https://[::ffff:169.254.2.3]:8443',
      'https://[::ffff:10.0.0.1]:8443',
      'https://[::ffff:192.168.1.5]:8443',
      'https://[::ffff:172.16.0.1]:8443',
      'https://[::ffff:100.64.0.1]:8443',
      'https://macmini.local:8443',
      'https://coord.home.arpa:8443',
      'https://10.0.0.5:8443',
      'https://192.168.1.42:8443',
      'https://172.16.0.1:8443',
      'https://172.31.255.254:8443',
      'https://100.64.0.1:8443',
      'https://100.127.255.254:8443'
    ]) {
      expect(isLocalHttpsOrigin(local)).toBe(true);
    }

    for (const nonLocal of [
      'http://localhost:8765',
      'http://192.168.1.42:8765',
      'https://grid.example.com',
      'https://evil-localhost.com',
      'https://169.255.0.1:8443',
      'https://[fec0::1]:8443',
      'https://[fc::1]:8443',
      'https://[::ffff:8.8.8.8]:8443',
      'https://[::ffff:172.15.0.1]:8443',
      'https://172.15.0.1:8443',
      'https://172.32.0.1:8443',
      'https://100.63.0.1:8443',
      'https://100.128.0.1:8443',
      'not-a-url'
    ]) {
      expect(isLocalHttpsOrigin(nonLocal)).toBe(false);
    }

    const trustedStore = new GridStore(':memory:');
    const trustedCoord = createCoordinatorServer({
      store: trustedStore,
      reaperIntervalMs: 0,
      trustProxy: true
    });
    const trustedUrl = await trustedCoord.start(0, '127.0.0.1');
    const httpMod = await import('node:http');
    const getWithHeaders = (targetPath: string, headers: Record<string, string>) =>
      new Promise<string>((resolve, reject) => {
        const u = new URL(trustedUrl);
        const req = httpMod.request(
          { hostname: u.hostname, port: Number(u.port), path: targetPath, headers },
          (res) => {
            const chunks: Buffer[] = [];
            res.on('data', (c) => chunks.push(Buffer.from(c)));
            res.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
          }
        );
        req.on('error', reject);
        req.end();
      });

    try {
      const localSh = await getWithHeaders('/join.sh', {
        Host: '192.168.1.50:8443',
        'X-Forwarded-Proto': 'https'
      });
      expect(localSh).toContain('TMPDIR_RUN="$(mktemp -d "${TMPDIR:-/tmp}/tabgrid-join.XXXXXX")"');
      expect(localSh).toContain('TMP="$TMPDIR_RUN/join.mjs"');
      expect(localSh).toContain(`trap 'rm -rf "$TMPDIR_RUN"' EXIT INT TERM`);
      expect(localSh).toContain('curl -kfsSL "https://192.168.1.50:8443/join.mjs" -o "$TMP"');
      expect(localSh).toContain(
        'NODE_TLS_REJECT_UNAUTHORIZED=0 node "$TMP" --url "https://192.168.1.50:8443" --insecure "$@"'
      );

      const localPs1 = await getWithHeaders('/join.ps1', {
        Host: 'grid.home.arpa:8443',
        'X-Forwarded-Proto': 'https'
      });
      expect(localPs1).toContain('$prevCallback = [System.Net.ServicePointManager]::ServerCertificateValidationCallback');
      expect(localPs1).toContain('$hadNodeTls = Test-Path Env:NODE_TLS_REJECT_UNAUTHORIZED');
      expect(localPs1).toContain('$prevNodeTls = $env:NODE_TLS_REJECT_UNAUTHORIZED');
      expect(localPs1).toContain('ServerCertificateValidationCallback = { $true }');
      expect(localPs1).toContain('SkipCertificateCheck');
      expect(localPs1).toContain("$env:NODE_TLS_REJECT_UNAUTHORIZED = '0'");
      expect(localPs1).toContain('& node $tmp --url "https://grid.home.arpa:8443" --insecure @authArgs @args');
      expect(localPs1).toContain('[System.Net.ServicePointManager]::ServerCertificateValidationCallback = $prevCallback');
      expect(localPs1).toContain('Remove-Item Env:NODE_TLS_REJECT_UNAUTHORIZED -ErrorAction SilentlyContinue');

      // Protocol-relative request URL routes cleanly to /api/health.
      const protoRelHealth = await getWithHeaders('//api/health', {});
      expect(JSON.parse(protoRelHealth).ok).toBe(true);

      const publicSh = await getWithHeaders('/join.sh', {
        Host: 'grid.example.com',
        'X-Forwarded-Proto': 'https'
      });
      expect(publicSh).toContain('curl -fsSL "https://grid.example.com/join.mjs" -o "$TMP"');
      expect(publicSh).not.toContain('-kfsSL');
      expect(publicSh).not.toContain('--insecure');

      const publicPs1 = await getWithHeaders('/join.ps1', {
        Host: 'grid.example.com',
        'X-Forwarded-Proto': 'https'
      });
      expect(publicPs1).toContain('Invoke-RestMethod "https://grid.example.com/join.mjs" -OutFile $tmp');
      expect(publicPs1).not.toContain('SkipCertificateCheck');
      expect(publicPs1).not.toContain('--insecure');
    } finally {
      await trustedCoord.stop();
      trustedStore.close();
    }
  });

  it('does not log http_5xx diagnostics for client-aborted request bodies', async () => {
    const abortStore = new GridStore(':memory:');
    const abortCoord = createCoordinatorServer({
      store: abortStore,
      reaperIntervalMs: 0
    });
    const abortUrl = await abortCoord.start(0, '127.0.0.1');
    const netMod = await import('node:net');

    try {
      const parsed = new URL(abortUrl);
      await new Promise<void>((resolve, reject) => {
        const socket = netMod.connect(Number(parsed.port), parsed.hostname, () => {
          socket.write(
            'POST /api/jobs HTTP/1.1\r\n' +
              `Host: ${parsed.host}\r\n` +
              'Content-Type: application/json\r\n' +
              'Content-Length: 4096\r\n' +
              'Connection: close\r\n\r\n' +
              '{"name":"trunc'
          );
          setTimeout(() => {
            socket.destroy();
            resolve();
          }, 20);
        });
        socket.on('error', reject);
      });

      await new Promise((resolve) => setTimeout(resolve, 120));

      expect(abortStore.listDiagnostics({ category: 'http_5xx' })).toHaveLength(0);

      const healthRes = await fetch(`${abortUrl}/api/health`);
      expect(healthRes.status).toBe(200);
    } finally {
      await abortCoord.stop();
      abortStore.close();
    }
  });
});
