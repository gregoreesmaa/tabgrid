import { mkdtemp, mkdir, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DeviceCapabilities } from '@tabgrid/protocol';
import {
  createCoordinatorServer,
  timingSafeTokenMatches,
  type CoordinatorServer
} from '../src/server.js';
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

describe('Coordinator Wave 5 polish', () => {
  let tmpDir: string;
  let assetsDir: string;
  let uiDir: string;
  let store: GridStore;
  let coord: CoordinatorServer;
  let baseUrl: string;
  const activeServers: CoordinatorServer[] = [];
  const activeStores: GridStore[] = [];

  beforeEach(async () => {
    tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-w5-'));
    assetsDir = path.join(tmpDir, 'assets');
    uiDir = path.join(tmpDir, 'ui');
    await mkdir(assetsDir, { recursive: true });
    await mkdir(uiDir, { recursive: true });
    await writeFile(path.join(assetsDir, 'sample.txt'), 'hello-w5', 'utf8');
    await writeFile(path.join(uiDir, 'index.html'), '<html><body>TabGrid</body></html>', 'utf8');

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
    vi.useRealTimers();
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

  it('handles DELETE /api/workers/:id across 404, 409, offline 200, and ?force=1 200', async () => {
    // 1) Unknown worker -> 404.
    const missingRes = await fetch(`${baseUrl}/api/workers/does-not-exist`, {
      method: 'DELETE'
    });
    expect(missingRes.status).toBe(404);
    expect(missingRes.headers.get('x-frame-options')).toBe('DENY');
    expect(missingRes.headers.get('x-content-type-options')).toBe('nosniff');

    // 2) Online worker without ?force=1 -> 409 Conflict.
    store.registerWorker({ id: 'wrk-online', name: 'online-node', capabilities: SAMPLE_CAPS });
    const conflictOnline = await fetch(`${baseUrl}/api/workers/wrk-online`, {
      method: 'DELETE'
    });
    expect(conflictOnline.status).toBe(409);
    expect(store.getWorker('wrk-online')).not.toBeNull();

    // 3) Offline worker without force -> 200 and deleted from SQLite.
    store.setWorkerOffline('wrk-online');
    const offlineDel = await fetch(`${baseUrl}/api/workers/wrk-online`, {
      method: 'DELETE'
    });
    expect(offlineDel.status).toBe(200);
    expect(await offlineDel.json()).toEqual({ ok: true, workerId: 'wrk-online' });
    expect(store.getWorker('wrk-online')).toBeNull();
    expect(store.listWorkers()).toHaveLength(0);

    // 4) Busy worker without force -> 409; with ?force=1 -> 200 and releases leased task.
    store.registerWorker({ id: 'wrk-busy', name: 'busy-node', capabilities: SAMPLE_CAPS });
    const { job, tasks } = store.createJob({
      id: 'job-w5-force',
      name: 'force-release',
      tasks: [{ id: 'tsk-w5-1', executor: 'builtin-demo', payload: {}, maxAttempts: 3 }]
    });
    const lease = store.claimTask('wrk-busy', { preferredTaskId: tasks[0]!.id });
    expect(lease).not.toBeNull();
    expect(store.getWorker('wrk-busy')?.status).toBe('busy');

    const conflictBusy = await fetch(`${baseUrl}/api/workers/wrk-busy`, {
      method: 'DELETE'
    });
    expect(conflictBusy.status).toBe(409);
    expect(store.getTask(tasks[0]!.id)?.status).toBe('leased');

    const forceDel = await fetch(`${baseUrl}/api/workers/wrk-busy?force=1`, {
      method: 'DELETE'
    });
    expect(forceDel.status).toBe(200);
    expect(await forceDel.json()).toEqual({ ok: true, workerId: 'wrk-busy' });
    expect(store.getWorker('wrk-busy')).toBeNull();

    // Leased task is requeued and workerId cleared, job stays pending.
    const releasedTask = store.getTask(tasks[0]!.id)!;
    expect(releasedTask.status).toBe('pending');
    expect(releasedTask.workerId).toBeUndefined();
    expect(releasedTask.leaseToken).toBeUndefined();
    expect(store.getJob(job.id)?.status).toBe('pending');

    // 5) Wrong HTTP method on /api/workers/:id returns 405 Allow: DELETE.
    const wrongMethod = await fetch(`${baseUrl}/api/workers/wrk-any`, { method: 'GET' });
    expect(wrongMethod.status).toBe(405);
    expect(wrongMethod.headers.get('allow')).toBe('DELETE');
  });

  it('handles POST /api/workers/prune, preserves online workers, and respects olderThanMs', async () => {
    vi.useFakeTimers();
    const t0 = 1_700_000_000_000;
    vi.setSystemTime(t0);

    // Validation errors -> 400.
    const badNegative = await fetch(`${baseUrl}/api/workers/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ olderThanMs: -1 })
    });
    expect(badNegative.status).toBe(400);

    const badArray = await fetch(`${baseUrl}/api/workers/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify([])
    });
    expect(badArray.status).toBe(400);

    // Wrong HTTP method -> 405 Allow: POST.
    const badGet = await fetch(`${baseUrl}/api/workers/prune`, { method: 'GET' });
    expect(badGet.status).toBe(405);
    expect(badGet.headers.get('allow')).toBe('POST');

    // Register 3 workers at t0, advance 10s, register a 4th and keep 1 online.
    store.registerWorker({ id: 'wrk-old-off-1', capabilities: SAMPLE_CAPS });
    store.registerWorker({ id: 'wrk-old-off-2', capabilities: SAMPLE_CAPS });
    store.setWorkerOffline('wrk-old-off-1');
    store.setWorkerOffline('wrk-old-off-2');

    vi.setSystemTime(t0 + 10_000);
    store.registerWorker({ id: 'wrk-new-off', capabilities: SAMPLE_CAPS });
    store.setWorkerOffline('wrk-new-off');
    store.registerWorker({ id: 'wrk-stay-on', capabilities: SAMPLE_CAPS });

    // At t0 + 15_000, olderThanMs = 10_000 prunes only the two t0 offline workers.
    vi.setSystemTime(t0 + 15_000);
    const pruneOlder = await fetch(`${baseUrl}/api/workers/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ olderThanMs: 10_000 })
    });
    expect(pruneOlder.status).toBe(200);
    expect(pruneOlder.headers.get('x-frame-options')).toBe('DENY');
    expect(pruneOlder.headers.get('x-content-type-options')).toBe('nosniff');
    const pruneOlderBody = (await pruneOlder.json()) as {
      ok: boolean;
      deletedCount: number;
      deletedWorkerIds: string[];
    };
    expect(pruneOlderBody.ok).toBe(true);
    expect(pruneOlderBody.deletedCount).toBe(2);
    expect(new Set(pruneOlderBody.deletedWorkerIds)).toEqual(
      new Set(['wrk-old-off-1', 'wrk-old-off-2'])
    );
    expect(store.getWorker('wrk-new-off')).not.toBeNull();
    expect(store.getWorker('wrk-stay-on')).not.toBeNull();

    // Default prune (empty body -> olderThanMs = 0) removes remaining offline worker and preserves online worker.
    const pruneAll = await fetch(`${baseUrl}/api/workers/prune`, {
      method: 'POST'
    });
    expect(pruneAll.status).toBe(200);
    const pruneAllBody = (await pruneAll.json()) as {
      ok: boolean;
      deletedCount: number;
      deletedWorkerIds: string[];
    };
    expect(pruneAllBody.ok).toBe(true);
    expect(pruneAllBody.deletedCount).toBe(1);
    expect(pruneAllBody.deletedWorkerIds).toEqual(['wrk-new-off']);
    expect(store.getWorker('wrk-new-off')).toBeNull();
    expect(store.getWorker('wrk-stay-on')?.status).toBe('online');
  });

  it('auto-prunes stale offline workers in reaper using staleOfflineWorkerRetentionMs (default 24h)', async () => {
    vi.useFakeTimers();
    const t0 = 1_700_000_000_000;
    vi.setSystemTime(t0);

    // 1) Custom retention window.
    const customStore = new GridStore(':memory:', {
      workerOfflineMs: 1_000,
      staleOfflineWorkerRetentionMs: 5_000
    });
    activeStores.push(customStore);

    customStore.registerWorker({ id: 'wrk-retired', capabilities: SAMPLE_CAPS });
    customStore.registerWorker({ id: 'wrk-active', capabilities: SAMPLE_CAPS });

    // Advance past workerOfflineMs (1_500ms) -> wrk-retired goes offline, not pruned yet (< 5_000ms).
    vi.setSystemTime(t0 + 1_500);
    customStore.heartbeatWorker('wrk-active');
    const firstReap = customStore.reapExpired();
    expect(firstReap.offlineWorkers).toEqual(['wrk-retired']);
    expect(firstReap.prunedWorkers).toEqual([]);
    expect(customStore.getWorker('wrk-retired')?.status).toBe('offline');

    // Advance to t0 + 5_000 -> wrk-retired exceeds staleOfflineWorkerRetentionMs and is auto-pruned.
    vi.setSystemTime(t0 + 5_000);
    customStore.heartbeatWorker('wrk-active');
    const secondReap = customStore.reapExpired();
    expect(secondReap.prunedWorkers).toEqual(['wrk-retired']);
    expect(customStore.getWorker('wrk-retired')).toBeNull();
    expect(customStore.getWorker('wrk-active')?.status).toBe('online');

    // 2) Default 24h retention keeps offline workers < 24h and prunes >= 24h.
    const defaultStore = new GridStore(':memory:');
    activeStores.push(defaultStore);
    defaultStore.registerWorker({ id: 'wrk-24h', capabilities: SAMPLE_CAPS });
    defaultStore.setWorkerOffline('wrk-24h');

    vi.setSystemTime(t0 + 23 * 60 * 60 * 1000 + 59 * 60 * 1000);
    expect(defaultStore.reapExpired().prunedWorkers).toEqual([]);
    expect(defaultStore.getWorker('wrk-24h')).not.toBeNull();

    vi.setSystemTime(t0 + 24 * 60 * 60 * 1000 + 5_000);
    expect(defaultStore.reapExpired().prunedWorkers).toEqual(['wrk-24h']);
    expect(defaultStore.getWorker('wrk-24h')).toBeNull();
  });

  it('enforces auth on worker delete/prune and matches tokens via SHA-256 constant-time digest', async () => {
    // Unit checks on timingSafeTokenMatches across varying lengths and encodings.
    const expected = 'tabgrid-token-of-32-bytes-length';
    const expectedBuf = Buffer.from(expected, 'utf8');

    expect(timingSafeTokenMatches(expected, expectedBuf)).toBe(true);
    expect(timingSafeTokenMatches(expected, expected)).toBe(true);
    expect(timingSafeTokenMatches(undefined, expectedBuf)).toBe(false);
    expect(timingSafeTokenMatches('', expectedBuf)).toBe(false);
    expect(timingSafeTokenMatches('short', expectedBuf)).toBe(false);
    expect(timingSafeTokenMatches('x'.repeat(1024), expectedBuf)).toBe(false);
    expect(timingSafeTokenMatches('tabgrid-token-of-32-bytes-lengtX', expectedBuf)).toBe(false);
    expect(timingSafeTokenMatches('t\u00e4bgrid', 't\u00e4bgrid')).toBe(true);
    expect(timingSafeTokenMatches('tabgrid', 't\u00e4bgrid')).toBe(false);

    // HTTP checks with authToken enabled.
    const authStore = new GridStore(':memory:');
    const authCoord = createCoordinatorServer({
      store: authStore,
      assetsDir,
      uiDistDir: uiDir,
      authToken: expected,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    activeStores.push(authStore);
    activeServers.push(authCoord);
    const authUrl = await authCoord.start(0, '127.0.0.1');

    authStore.registerWorker({ id: 'wrk-auth-1', capabilities: SAMPLE_CAPS });
    authStore.setWorkerOffline('wrk-auth-1');

    for (const [method, route] of [
      ['DELETE', '/api/workers/wrk-auth-1'],
      ['POST', '/api/workers/prune']
    ] as const) {
      const noToken = await fetch(`${authUrl}${route}`, { method });
      expect(noToken.status).toBe(401);
      expect(noToken.headers.get('www-authenticate')).toBe('Bearer');
      expect(noToken.headers.get('x-frame-options')).toBe('DENY');
      expect(noToken.headers.get('x-content-type-options')).toBe('nosniff');

      const shortToken = await fetch(`${authUrl}${route}`, {
        method,
        headers: { Authorization: 'Bearer a' }
      });
      expect(shortToken.status).toBe(401);

      const longToken = await fetch(`${authUrl}${route}`, {
        method,
        headers: { Authorization: `Bearer ${'z'.repeat(256)}` }
      });
      expect(longToken.status).toBe(401);
    }

    const okDelete = await fetch(`${authUrl}/api/workers/wrk-auth-1`, {
      method: 'DELETE',
      headers: { Authorization: `Bearer ${expected}` }
    });
    expect(okDelete.status).toBe(200);

    const okPrune = await fetch(`${authUrl}/api/workers/prune`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${expected}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({})
    });
    expect(okPrune.status).toBe(200);
  });

  it('includes Allow: GET, HEAD on /assets/* 405 responses and security headers on /api/* and /join.*', async () => {
    // 1) /assets/* 405 includes Allow: GET, HEAD.
    for (const method of ['POST', 'PUT', 'DELETE', 'PATCH']) {
      const resAsset = await fetch(`${baseUrl}/assets/sample.txt`, { method });
      expect(resAsset.status).toBe(405);
      expect(resAsset.headers.get('allow')).toBe('GET, HEAD');

      const resAssetRoot = await fetch(`${baseUrl}/assets`, { method });
      expect(resAssetRoot.status).toBe(405);
      expect(resAssetRoot.headers.get('allow')).toBe('GET, HEAD');
    }

    // 2) Consistent X-Frame-Options: DENY and X-Content-Type-Options: nosniff on /api/* JSON, NDJSON, 204, errors, and /join.*.
    const w = store.registerWorker({ id: 'wrk-hdrs', capabilities: SAMPLE_CAPS });
    const { job, tasks } = store.createJob({
      id: 'job-hdrs',
      name: 'headers-check',
      tasks: [{ id: 'tsk-hdrs', executor: 'builtin-demo', payload: {} }]
    });
    const lease = store.claimTask(w.id, { preferredTaskId: tasks[0]!.id })!;
    store.completeTask({
      workerId: w.id,
      leaseToken: lease.leaseToken,
      result: { done: true }
    });

    const apiChecks: Array<{ path: string; init?: RequestInit; expectedStatus: number }> = [
      { path: '/api/health', expectedStatus: 200 },
      { path: '/api/version', expectedStatus: 200 },
      { path: '/api/snapshot', expectedStatus: 200 },
      { path: '/api/workers', expectedStatus: 200 },
      { path: '/api/jobs', expectedStatus: 200 },
      { path: `/api/jobs/${job.id}/results?format=ndjson`, expectedStatus: 200 },
      {
        path: `/api/workers/${w.id}/claim`,
        init: { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' },
        expectedStatus: 204
      },
      { path: '/api/does-not-exist', expectedStatus: 404 },
      { path: '/api/health', init: { method: 'POST' }, expectedStatus: 405 }
    ];

    for (const check of apiChecks) {
      const res = await fetch(`${baseUrl}${check.path}`, check.init);
      expect(res.status).toBe(check.expectedStatus);
      expect(res.headers.get('x-frame-options')).toBe('DENY');
      expect(res.headers.get('x-content-type-options')).toBe('nosniff');
    }

    // 3) SSE stream keeps SSE headers intact while adding X-Frame-Options and X-Content-Type-Options.
    const ac = new AbortController();
    const sseRes = await fetch(`${baseUrl}/api/events`, { signal: ac.signal });
    try {
      expect(sseRes.status).toBe(200);
      expect(sseRes.headers.get('content-type')).toBe('text/event-stream; charset=utf-8');
      expect(sseRes.headers.get('cache-control')).toBe('no-cache, no-transform');
      expect(sseRes.headers.get('x-accel-buffering')).toBe('no');
      expect(sseRes.headers.get('x-frame-options')).toBe('DENY');
      expect(sseRes.headers.get('x-content-type-options')).toBe('nosniff');
    } finally {
      ac.abort();
    }

    // 4) /join.* endpoints return X-Frame-Options: DENY and X-Content-Type-Options: nosniff without altering COOP/COEP/CSP.
    const isoStore = new GridStore(':memory:');
    const isoCoord = createCoordinatorServer({
      store: isoStore,
      assetsDir,
      uiDistDir: uiDir,
      crossOriginIsolation: true,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    activeStores.push(isoStore);
    activeServers.push(isoCoord);
    const isoUrl = await isoCoord.start(0, '127.0.0.1');

    for (const joinPath of ['/join.sh', '/join.ps1', '/join.mjs']) {
      for (const method of ['GET', 'HEAD']) {
        const res = await fetch(`${isoUrl}${joinPath}`, { method });
        expect([200, 503]).toContain(res.status);
        expect(res.headers.get('x-frame-options')).toBe('DENY');
        expect(res.headers.get('x-content-type-options')).toBe('nosniff');
        expect(res.headers.get('cross-origin-opener-policy')).toBe('same-origin');
        expect(res.headers.get('cross-origin-embedder-policy')).toBe('require-corp');
        expect(res.headers.get('content-security-policy')).toBeNull();
      }
    }
  });
});
