import { spawnSync } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { mkdtemp, rm, symlink, writeFile, readFile } from 'node:fs/promises';
import type { ServerResponse } from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { ClusterSnapshot, DeviceCapabilities, WorkerRecord } from '@tabgrid/protocol';
import { getMimeType, resolveSafeAssetPath } from '../src/assets.js';
import {
  buildJobSpecFromFlags,
  formatJobsTable,
  formatNodesTable,
  parseCliArgs,
  runCli
} from '../src/cli.js';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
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
    broker.addClient(res as unknown as ServerResponse, makeEmptySnapshot());
    expect(res.statusCode).toBe(503);
    expect(broker.clientCount).toBe(0);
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

  it('serves health, CORS preflight, and COOP/COEP headers', async () => {
    const preflight = await fetch(`${baseUrl}/api/jobs`, { method: 'OPTIONS' });
    expect(preflight.status).toBe(204);
    expect(preflight.headers.get('access-control-allow-origin')).toBe('*');
    expect(preflight.headers.get('cross-origin-opener-policy')).toBe('same-origin');
    expect(preflight.headers.get('cross-origin-embedder-policy')).toBe('require-corp');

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

  it('serves zero-clone join endpoints (/join.mjs, /join.sh, /join.ps1) and executes standalone outside the repo', async () => {
    const shRes = await fetch(`${baseUrl}/join.sh`);
    expect(shRes.status).toBe(200);
    expect(shRes.headers.get('content-type')).toContain('text/x-shellscript');
    expect(shRes.headers.get('cache-control')).toBe('no-cache');
    const shText = await shRes.text();
    expect(shText).toContain(`curl -fsSL "${baseUrl}/join.mjs" -o "$TMP"`);
    expect(shText).toContain(`exec node "$TMP" --url "${baseUrl}" "$@"`);

    const psRes = await fetch(`${baseUrl}/join.ps1`);
    expect(psRes.status).toBe(200);
    expect(psRes.headers.get('content-type')).toContain('text/plain');
    expect(psRes.headers.get('cache-control')).toBe('no-cache');
    const psText = await psRes.text();
    expect(psText).toContain(`Invoke-RestMethod "${baseUrl}/join.mjs" -OutFile $tmp`);
    expect(psText).toContain(`& node $tmp --url "${baseUrl}" @args`);

    const mjsRes = await fetch(`${baseUrl}/join.mjs`);
    expect(mjsRes.status).toBe(200);
    expect(mjsRes.headers.get('content-type')).toContain('text/javascript');
    expect(mjsRes.headers.get('cache-control')).toBe('no-cache');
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

  it('honors x-forwarded-proto and host headers for join script origin', async () => {
    const parsedBase = new URL(baseUrl);
    const { status, body } = await new Promise<{ status: number; body: string }>((resolve, reject) => {
      import('node:http')
        .then(({ default: http }) => {
          const req = http.get(
            {
              hostname: parsedBase.hostname,
              port: Number(parsedBase.port),
              path: '/join.sh',
              headers: {
                'x-forwarded-proto': 'https',
                host: 'grid.example.com'
              }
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
    });
    expect(status).toBe(200);
    expect(body).toContain('https://grid.example.com/join.mjs');
    expect(body).toContain('--url "https://grid.example.com"');
  });
});
