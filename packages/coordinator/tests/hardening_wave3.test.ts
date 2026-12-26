import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { DeviceCapabilities } from '@tabgrid/protocol';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';

const SAMPLE_CAPS: DeviceCapabilities = {
  webgpu: true,
  shaderF16: false,
  maxBufferSize: 256 * 1024 * 1024,
  wasmSimd: true,
  cores: 4,
  memoryGb: 8,
  opfs: true,
  wakeLock: false,
  platform: 'linux',
  gpuVendor: 'amd',
  gpuRenderer: 'rx-7800',
  tags: ['cpu']
};

describe('Coordinator Wave 3 hardening', () => {
  let tmpDir: string;
  let assetsDir: string;
  let uiDir: string;
  let store: GridStore;
  let coord: CoordinatorServer;
  let baseUrl: string;
  const activeServers: CoordinatorServer[] = [];
  const activeStores: GridStore[] = [];

  beforeEach(async () => {
    tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-w3-'));
    assetsDir = path.join(tmpDir, 'assets');
    uiDir = path.join(tmpDir, 'ui');
    await (await import('node:fs/promises')).mkdir(assetsDir, { recursive: true });
    await (await import('node:fs/promises')).mkdir(uiDir, { recursive: true });
    await writeFile(path.join(assetsDir, 'sample.txt'), 'hello', 'utf8');
    await writeFile(path.join(uiDir, 'index.html'), '<html><body>TabGrid</body></html>', 'utf8');
    await writeFile(path.join(uiDir, 'about.html'), '<html><body>About</body></html>', 'utf8');

    store = new GridStore(':memory:');
    coord = createCoordinatorServer({
      store,
      assetsDir,
      uiDistDir: uiDir,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    baseUrl = await coord.start(0, '127.0.0.1');
  });

  afterEach(async () => {
    while (activeServers.length > 0) {
      await activeServers.pop()!.stop();
    }
    while (activeStores.length > 0) {
      activeStores.pop()!.close();
    }
    await coord.stop();
    store.close();
    await rm(tmpDir, { recursive: true, force: true });
  });

  it('enforces --auth-token on protected /api/* routes while keeping public routes accessible', async () => {
    const authStore = new GridStore(':memory:');
    const token = 'super-secret-wave3-token';
    const authCoord = createCoordinatorServer({
      store: authStore,
      assetsDir,
      uiDistDir: uiDir,
      authToken: token,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    activeStores.push(authStore);
    activeServers.push(authCoord);
    const authUrl = await authCoord.start(0, '127.0.0.1');

    // Public routes remain accessible without a token.
    const healthRes = await fetch(`${authUrl}/api/health`);
    expect(healthRes.status).toBe(200);

    const versionRes = await fetch(`${authUrl}/api/version`);
    expect(versionRes.status).toBe(200);

    const uiRes = await fetch(`${authUrl}/`);
    expect(uiRes.status).toBe(200);

    const assetRes = await fetch(`${authUrl}/assets/sample.txt`);
    expect(assetRes.status).toBe(200);

    const shRes = await fetch(`${authUrl}/join.sh`);
    expect(shRes.status).toBe(200);

    const psRes = await fetch(`${authUrl}/join.ps1`);
    expect(psRes.status).toBe(200);

    // Protected routes reject missing, malformed, and wrong tokens with 401.
    for (const [method, route] of [
      ['GET', '/api/jobs'],
      ['POST', '/api/jobs'],
      ['GET', '/api/workers'],
      ['GET', '/api/events'],
      ['GET', '/api/snapshot'],
      ['POST', '/api/jobs/prune']
    ] as const) {
      const noAuth = await fetch(`${authUrl}${route}`, { method });
      expect(noAuth.status).toBe(401);
      expect(noAuth.headers.get('www-authenticate')).toBe('Bearer');

      const wrongAuth = await fetch(`${authUrl}${route}`, {
        method,
        headers: { Authorization: 'Bearer wrong-token' }
      });
      expect(wrongAuth.status).toBe(401);

      const differentLenAuth = await fetch(`${authUrl}${route}`, {
        method,
        headers: { Authorization: 'Bearer x' }
      });
      expect(differentLenAuth.status).toBe(401);

      const nonBearerAuth = await fetch(`${authUrl}${route}`, {
        method,
        headers: { Authorization: `Basic ${token}` }
      });
      expect(nonBearerAuth.status).toBe(401);
    }

    // Query ?token= must NOT authenticate non-SSE routes.
    const queryJobs = await fetch(`${authUrl}/api/jobs?token=${encodeURIComponent(token)}`);
    expect(queryJobs.status).toBe(401);

    const queryWorkers = await fetch(`${authUrl}/api/workers?token=${encodeURIComponent(token)}`);
    expect(queryWorkers.status).toBe(401);

    // Wrong SSE ?token= is rejected.
    const badSseQuery = await fetch(`${authUrl}/api/events?token=nope`);
    expect(badSseQuery.status).toBe(401);

    // Valid Authorization: Bearer token succeeds on protected routes.
    const okJobs = await fetch(`${authUrl}/api/jobs`, {
      headers: { Authorization: `Bearer ${token}` }
    });
    expect(okJobs.status).toBe(200);

    const okWorkers = await fetch(`${authUrl}/api/workers`, {
      headers: { Authorization: `Bearer ${token}` }
    });
    expect(okWorkers.status).toBe(200);

    // Valid Authorization: Bearer token succeeds on /api/events.
    const acBearer = new AbortController();
    const sseBearer = await fetch(`${authUrl}/api/events`, {
      headers: { Authorization: `Bearer ${token}` },
      signal: acBearer.signal
    });
    expect(sseBearer.status).toBe(200);
    acBearer.abort();

    // Valid SSE ?token= succeeds on /api/events and streams initial snapshot.
    const acQuery = new AbortController();
    const sseQuery = await fetch(`${authUrl}/api/events?token=${encodeURIComponent(token)}`, {
      signal: acQuery.signal
    });
    expect(sseQuery.status).toBe(200);
    const reader = sseQuery.body!.getReader();
    const firstChunk = new TextDecoder().decode((await reader.read()).value);
    expect(firstChunk).toContain('event: snapshot');
    acQuery.abort();
  });

  it('defaults to same-origin (no ACAO) and honors explicit corsOrigin allowlist', async () => {
    const defaultHealth = await fetch(`${baseUrl}/api/health`);
    expect(defaultHealth.status).toBe(200);
    expect(defaultHealth.headers.get('access-control-allow-origin')).toBeNull();
    expect(defaultHealth.headers.get('access-control-allow-methods')).toBeNull();

    const defaultPreflight = await fetch(`${baseUrl}/api/jobs`, { method: 'OPTIONS' });
    expect(defaultPreflight.status).toBe(204);
    expect(defaultPreflight.headers.get('access-control-allow-origin')).toBeNull();

    const customStore = new GridStore(':memory:');
    const customCoord = createCoordinatorServer({
      store: customStore,
      corsOrigin: 'https://tabgrid.example.com',
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    activeStores.push(customStore);
    activeServers.push(customCoord);
    const customUrl = await customCoord.start(0, '127.0.0.1');

    const customHealth = await fetch(`${customUrl}/api/health`);
    expect(customHealth.status).toBe(200);
    expect(customHealth.headers.get('access-control-allow-origin')).toBe(
      'https://tabgrid.example.com'
    );
    expect(customHealth.headers.get('access-control-allow-methods')).toContain('DELETE');
    expect(customHealth.headers.get('access-control-allow-headers')).toContain('Authorization');
  });

  it('sets X-Frame-Options: DENY and frame-ancestors CSP on UI HTML responses', async () => {
    for (const uiPath of ['/', '/about.html', '/dashboard/jobs']) {
      const res = await fetch(`${baseUrl}${uiPath}`);
      expect(res.status).toBe(200);
      expect(res.headers.get('x-frame-options')).toBe('DENY');
      expect(res.headers.get('content-security-policy')).toBe("frame-ancestors 'none'");
    }
  });

  it('serves GET /api/version with coordinator, build, protocol, and node versions', async () => {
    const res = await fetch(`${baseUrl}/api/version`);
    expect(res.status).toBe(200);
    expect(res.headers.get('content-type')).toContain('application/json');
    const body = (await res.json()) as {
      version: string;
      buildVersion: string;
      protocolVersion: string;
      nodeVersion: string;
    };
    expect(typeof body.version).toBe('string');
    expect(body.version.length).toBeGreaterThan(0);
    expect(body.buildVersion.startsWith(body.version)).toBe(true);
    expect(typeof body.protocolVersion).toBe('string');
    expect(body.protocolVersion.length).toBeGreaterThan(0);
    expect(body.nodeVersion).toBe(process.version);
  });

  it('handles DELETE /api/jobs/:id and POST /api/jobs/prune lifecycle cleanly', async () => {
    // 404 on unknown job ID.
    const missingDel = await fetch(`${baseUrl}/api/jobs/does-not-exist`, {
      method: 'DELETE'
    });
    expect(missingDel.status).toBe(404);
    const missingBody = (await missingDel.json()) as { error: string };
    expect(missingBody.error).toContain('not found');

    // Create an active job, a completed job, a failed job, and a cancelled job.
    const active = store.createJob({
      id: 'job-active',
      name: 'active',
      tasks: [{ executor: 'builtin-demo', payload: {} }]
    });
    const completed = store.createJob({
      id: 'job-done',
      name: 'done',
      tasks: [{ executor: 'builtin-demo', payload: {} }]
    });
    const failed = store.createJob({
      id: 'job-fail',
      name: 'fail',
      tasks: [{ executor: 'builtin-demo', payload: {}, maxAttempts: 1 }]
    });
    const cancelled = store.createJob({
      id: 'job-cancel',
      name: 'cancel',
      tasks: [{ executor: 'builtin-demo', payload: {} }]
    });
    const toDeleteIndividually = store.createJob({
      id: 'job-del-one',
      name: 'del-one',
      tasks: [{ executor: 'builtin-demo', payload: {} }]
    });

    const worker = store.registerWorker({ id: 'w-life', capabilities: SAMPLE_CAPS });

    const leaseDone = store.claimTask(worker.id, {
      preferredTaskId: completed.tasks[0]!.id
    })!;
    store.completeTask({
      workerId: worker.id,
      leaseToken: leaseDone.leaseToken,
      result: { ok: true }
    });

    const leaseFail = store.claimTask(worker.id, {
      preferredTaskId: failed.tasks[0]!.id
    })!;
    store.failTask({
      workerId: worker.id,
      leaseToken: leaseFail.leaseToken,
      error: 'boom',
      retryable: false
    });

    store.cancelJob(cancelled.job.id);

    const leaseDel = store.claimTask(worker.id, {
      preferredTaskId: toDeleteIndividually.tasks[0]!.id
    })!;
    store.completeTask({
      workerId: worker.id,
      leaseToken: leaseDel.leaseToken,
      result: { ok: true }
    });

    // Deleting an active job without ?force=1 returns 409 Conflict.
    const conflictDel = await fetch(`${baseUrl}/api/jobs/${active.job.id}`, {
      method: 'DELETE'
    });
    expect(conflictDel.status).toBe(409);

    // Deleting a completed job returns 200 and removes it.
    const okDel = await fetch(`${baseUrl}/api/jobs/${toDeleteIndividually.job.id}`, {
      method: 'DELETE'
    });
    expect(okDel.status).toBe(200);
    const okDelBody = (await okDel.json()) as { ok: boolean; jobId: string };
    expect(okDelBody.ok).toBe(true);
    expect(okDelBody.jobId).toBe(toDeleteIndividually.job.id);

    const afterDelGet = await fetch(`${baseUrl}/api/jobs/${toDeleteIndividually.job.id}`);
    expect(afterDelGet.status).toBe(404);

    // Validation errors on POST /api/jobs/prune return 400.
    const badStatuses = await fetch(`${baseUrl}/api/jobs/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ statuses: ['running'] })
    });
    expect(badStatuses.status).toBe(400);

    const emptyStatuses = await fetch(`${baseUrl}/api/jobs/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ statuses: [] })
    });
    expect(emptyStatuses.status).toBe(400);

    const badOlderThan = await fetch(`${baseUrl}/api/jobs/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ olderThanMs: -5 })
    });
    expect(badOlderThan.status).toBe(400);

    // Prune only failed jobs first.
    const pruneFailed = await fetch(`${baseUrl}/api/jobs/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ statuses: ['failed'] })
    });
    expect(pruneFailed.status).toBe(200);
    const pruneFailedBody = (await pruneFailed.json()) as {
      ok: boolean;
      deletedCount: number;
      deletedJobIds: string[];
    };
    expect(pruneFailedBody.ok).toBe(true);
    expect(pruneFailedBody.deletedCount).toBe(1);
    expect(pruneFailedBody.deletedJobIds).toEqual([failed.job.id]);

    expect(store.getJob(active.job.id)).toBeDefined();

    // Pruning with a large olderThanMs preserves freshly completed/cancelled jobs.
    const pruneOld = await fetch(`${baseUrl}/api/jobs/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ olderThanMs: 60_000 })
    });
    expect(pruneOld.status).toBe(200);
    const pruneOldBody = (await pruneOld.json()) as {
      ok: boolean;
      deletedCount: number;
      deletedJobIds: string[];
    };
    expect(pruneOldBody.deletedCount).toBe(0);
    expect(pruneOldBody.deletedJobIds).toEqual([]);

    // Prune remaining terminal jobs cleanly while preserving active job.
    const pruneRest = await fetch(`${baseUrl}/api/jobs/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    expect(pruneRest.status).toBe(200);
    const pruneRestBody = (await pruneRest.json()) as {
      ok: boolean;
      deletedCount: number;
      deletedJobIds: string[];
    };
    expect(pruneRestBody.ok).toBe(true);
    expect(pruneRestBody.deletedCount).toBe(2);
    expect(new Set(pruneRestBody.deletedJobIds)).toEqual(
      new Set([completed.job.id, cancelled.job.id])
    );

    expect(store.getJob(active.job.id)).not.toBeNull();

    // Force-deleting the remaining active leased job cancels & deletes it cleanly.
    store.claimTask(worker.id, { preferredTaskId: active.tasks[0]!.id });
    const forceDel = await fetch(`${baseUrl}/api/jobs/${active.job.id}?force=1`, {
      method: 'DELETE'
    });
    expect(forceDel.status).toBe(200);
    expect(store.getJob(active.job.id)).toBeNull();
    expect(store.getWorker(worker.id)?.status).toBe('online');
  });

  it('returns 405 Method Not Allowed with Allow header on wrong HTTP methods', async () => {
    const cases: Array<[string, string, string]> = [
      ['POST', '/api/health', 'GET'],
      ['DELETE', '/api/version', 'GET'],
      ['PUT', '/api/jobs', 'GET, POST'],
      ['GET', '/api/jobs/prune', 'POST'],
      ['DELETE', '/api/jobs/prune', 'POST'],
      ['PATCH', '/api/jobs/some-job', 'GET, DELETE'],
      ['GET', '/api/workers/register', 'POST'],
      ['POST', '/api/workers', 'GET'],
      ['POST', '/', 'GET, HEAD']
    ];

    for (const [method, route, expectedAllow] of cases) {
      const res = await fetch(`${baseUrl}${route}`, { method });
      expect(res.status).toBe(405);
      expect(res.headers.get('allow')).toBe(expectedAllow);
      const body = (await res.json()) as { error: string };
      expect(body.error).toBe('Method Not Allowed');
    }
  });

  it('returns clean 400 on malformed JSON bodies and generic 500 without leaking internals', async () => {
    for (const route of [
      '/api/jobs',
      '/api/workers/register',
      '/api/diagnostics',
      '/api/jobs/prune'
    ]) {
      const res = await fetch(`${baseUrl}${route}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{"broken": '
      });
      expect(res.status).toBe(400);
      const errBody = (await res.json()) as { error: string };
      expect(errBody.error).toBe('Invalid JSON request body');
    }

    // Server remains healthy after malformed JSON requests.
    const healthAfter400 = await fetch(`${baseUrl}/api/health`);
    expect(healthAfter400.status).toBe(200);

    // Unexpected internal error returns generic 500 without message or stack leak.
    const origListJobs = store.listJobs.bind(store);
    store.listJobs = () => {
      throw new Error('SENSITIVE_INTERNAL_DB_FAILURE_STACK');
    };
    try {
      const err500 = await fetch(`${baseUrl}/api/jobs`);
      expect(err500.status).toBe(500);
      const text500 = await err500.text();
      expect(JSON.parse(text500)).toEqual({ error: 'Internal Server Error' });
      expect(text500).not.toContain('SENSITIVE_INTERNAL_DB_FAILURE_STACK');
      expect(text500).not.toContain('at ');
    } finally {
      store.listJobs = origListJobs;
    }
  });

  it('serves hardened /join.ps1 and /join.sh without hardcoded personal LAN hostnames', async () => {
    const psRes = await fetch(`${baseUrl}/join.ps1`);
    expect(psRes.status).toBe(200);
    const psText = await psRes.text();
    expect(psText).toContain(
      '[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12'
    );
    expect(psText).toContain('[Guid]::NewGuid().ToString("N")');
    expect(psText).toContain('[System.IO.Path]::GetTempPath()');
    expect(psText).toContain('Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpDir');
    expect(psText).toContain('TABGRID_AUTH_TOKEN');

    const shRes = await fetch(`${baseUrl}/join.sh`);
    expect(shRes.status).toBe(200);
    const shText = await shRes.text();
    expect(shText).toContain('TMPDIR_RUN="$(mktemp -d "${TMPDIR:-/tmp}/tabgrid-join.XXXXXX")"');
    expect(shText).toContain(`trap 'rm -rf "$TMPDIR_RUN"' EXIT INT TERM`);
    expect(shText).toContain('TABGRID_AUTH_TOKEN');

    for (const script of [psText, shText]) {
      expect(script).not.toMatch(/192\.168\./);
      expect(script).not.toMatch(/10\.0\./);
      expect(script).not.toMatch(/\.local\b/i);
      expect(script).not.toMatch(/telkutaga/i);
      expect(script).not.toMatch(/eesmaa/i);
    }
  });
});
