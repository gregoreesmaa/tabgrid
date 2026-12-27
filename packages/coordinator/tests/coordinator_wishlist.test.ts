import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { ClusterSnapshot, DeviceCapabilities, GridEvent } from '@tabgrid/protocol';
import { initSchema } from '../src/db.js';
import { createCoordinatorServer } from '../src/server.js';
import { ConflictError, GridStore } from '../src/store.js';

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
    gpuVendor: '',
    gpuRenderer: '',
    tags: [],
    ...overrides
  };
}

function expectedBundleVersion(): string {
  const candidates = [
    resolve(process.cwd(), 'packages/coordinator/dist/join-bundle.mjs'),
    resolve(process.cwd(), 'dist/join-bundle.mjs')
  ];
  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      const content = readFileSync(candidate, 'utf8');
      const hash = createHash('sha256').update(content).digest('hex').slice(0, 16);
      return `0.1.0-${hash}`;
    }
  }
  return '0.1.0-no-bundle';
}

describe('Coordinator wishlist features', () => {
  const cleanups: Array<() => Promise<void> | void> = [];

  afterEach(async () => {
    vi.useRealTimers();
    while (cleanups.length > 0) {
      const fn = cleanups.pop()!;
      await fn();
    }
  });

  it('splits uiBuildVersion and workerBundleVersion with stable fallbacks across health, snapshot, SSE, and reload', async () => {
    const expectedBundle = expectedBundleVersion();

    // 1) Missing UI dir yields stable '0.1.0-no-ui' fallback (not Date.now()).
    const noUiStore = new GridStore(':memory:', { startupGraceMs: 0 });
    const noUiServer = createCoordinatorServer({
      store: noUiStore,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    cleanups.push(async () => {
      await noUiServer.stop();
      noUiStore.close();
    });

    const noUiUrl = await noUiServer.start(0, '127.0.0.1');
    const health1 = (await (await fetch(`${noUiUrl}/api/health`)).json()) as {
      buildVersion: string;
      uiBuildVersion: string;
      workerBundleVersion: string;
    };
    const health2 = (await (await fetch(`${noUiUrl}/api/health`)).json()) as {
      buildVersion: string;
      uiBuildVersion: string;
      workerBundleVersion: string;
    };
    expect(health1.uiBuildVersion).toBe('0.1.0-no-ui');
    expect(health2.uiBuildVersion).toBe('0.1.0-no-ui');
    expect(health1.workerBundleVersion).toBe(expectedBundle);
    expect(health1.buildVersion).toMatch(/^0\.1\.0-nobuild-\d+$/);

    // 2) With uiDistDir/index.html present, uiBuildVersion tracks index.html hash while workerBundleVersion tracks join-bundle.mjs.
    const uiDir = mkdtempSync(join(tmpdir(), 'tabgrid-wishlist-ui-'));
    cleanups.push(() => rmSync(uiDir, { recursive: true, force: true }));
    const html = '<!doctype html><html><body>wishlist-ui-v1</body></html>';
    writeFileSync(join(uiDir, 'index.html'), html, 'utf8');
    const expectedUi = `0.1.0-${createHash('sha256').update(html).digest('hex').slice(0, 16)}`;

    const store = new GridStore(':memory:', { startupGraceMs: 0 });
    const server = createCoordinatorServer({
      store,
      uiDistDir: uiDir,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    cleanups.push(async () => {
      await server.stop();
      store.close();
    });
    const url = await server.start(0, '127.0.0.1');

    const healthUi = (await (await fetch(`${url}/api/health`)).json()) as {
      buildVersion: string;
      uiBuildVersion: string;
      workerBundleVersion: string;
    };
    expect(healthUi.buildVersion).toBe(expectedUi);
    expect(healthUi.uiBuildVersion).toBe(expectedUi);
    expect(healthUi.workerBundleVersion).toBe(expectedBundle);

    const snap = (await (await fetch(`${url}/api/snapshot`)).json()) as ClusterSnapshot;
    expect(snap.buildVersion).toBe(expectedUi);
    expect(snap.uiBuildVersion).toBe(expectedUi);
    expect(snap.workerBundleVersion).toBe(expectedBundle);

    // Check SSE initial snapshot and worker.reload event payloads.
    const ac = new AbortController();
    cleanups.push(() => ac.abort());
    const sseRes = await fetch(`${url}/api/events`, { signal: ac.signal });
    const reader = sseRes.body!.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    const waitFor = async (token: string): Promise<void> => {
      const deadline = Date.now() + 2_000;
      while (!buf.includes(token)) {
        if (Date.now() > deadline) {
          throw new Error(`Timed out waiting for ${token} in SSE:\n${buf}`);
        }
        const chunk = await reader.read();
        if (chunk.done) break;
        buf += decoder.decode(chunk.value, { stream: true });
      }
    };

    await waitFor('event: snapshot');
    const snapDataLine = buf.split(/\r?\n/).find((l) => l.startsWith('data: '));
    const snapEv = JSON.parse(snapDataLine!.slice(6)) as { data: ClusterSnapshot };
    expect(snapEv.data.uiBuildVersion).toBe(expectedUi);
    expect(snapEv.data.workerBundleVersion).toBe(expectedBundle);

    buf = '';
    const reloadRes = await fetch(`${url}/api/workers/reload`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: 'w-reload-1',
        reason: 'deploy',
        whenIdle: true,
        mode: 'soft'
      })
    });
    expect(reloadRes.status).toBe(200);
    const reloadJson = (await reloadRes.json()) as {
      ok: boolean;
      buildVersion: string;
      uiBuildVersion: string;
      workerBundleVersion: string;
      whenIdle?: boolean;
      mode?: string;
    };
    expect(reloadJson.uiBuildVersion).toBe(expectedUi);
    expect(reloadJson.workerBundleVersion).toBe(expectedBundle);
    expect(reloadJson.whenIdle).toBe(true);
    expect(reloadJson.mode).toBe('soft');

    await waitFor('event: worker.reload');
    const reloadDataLine = buf
      .split(/\r?\n/)
      .find((l) => l.startsWith('data: ') && l.includes('w-reload-1'));
    const reloadEv = JSON.parse(reloadDataLine!.slice(6)) as {
      data: {
        uiBuildVersion?: string;
        workerBundleVersion?: string;
        whenIdle?: boolean;
        mode?: string;
      };
    };
    expect(reloadEv.data.uiBuildVersion).toBe(expectedUi);
    expect(reloadEv.data.workerBundleVersion).toBe(expectedBundle);
    expect(reloadEv.data.whenIdle).toBe(true);
    expect(reloadEv.data.mode).toBe('soft');
  });

  it('enforces 60s default startup lease-grace window in reapExpiredWithEvents and honors startupGraceMs: 0', () => {
    vi.useFakeTimers();
    const t0 = new Date('2026-12-27T10:00:00.000Z').getTime();
    vi.setSystemTime(t0);

    const graceDir = mkdtempSync(join(tmpdir(), 'tabgrid-wishlist-grace-'));
    cleanups.push(() => rmSync(graceDir, { recursive: true, force: true }));
    const graceStore = new GridStore(join(graceDir, 'grace.db'), {
      defaultLeaseMs: 5_000,
      workerOfflineMs: 10_000
    });
    cleanups.push(() => graceStore.close());
    expect(graceStore.startupGraceUntilMs).toBe(t0 + 60_000);

    graceStore.registerWorker({ id: 'w-grace', capabilities: makeCaps() });
    graceStore.createJob({
      id: 'j-grace',
      name: 'Grace Job',
      tasks: [{ id: 't-grace', executor: 'builtin-demo', payload: {}, maxAttempts: 2 }]
    });
    graceStore.claimTask('w-grace');

    // Advance 25s (past 5s lease and 10s offline cutoff, still within 60s startup grace).
    vi.setSystemTime(t0 + 25_000);
    const duringGrace = graceStore.reapExpiredWithEvents();
    expect(duringGrace.expiredTasks).toEqual([]);
    expect(duringGrace.offlineWorkers).toEqual([]);
    expect(graceStore.getTask('t-grace')?.status).toBe('leased');
    expect(graceStore.getWorker('w-grace')?.status).toBe('busy');

    // Advance past 60s startup grace window -> lease expires and stale worker goes offline.
    vi.setSystemTime(t0 + 61_000);
    const afterGrace = graceStore.reapExpiredWithEvents();
    expect(afterGrace.offlineWorkers).toEqual(['w-grace']);
    expect(graceStore.getWorker('w-grace')?.status).toBe('offline');
    expect(graceStore.getTask('t-grace')?.status).toBe('pending');

    // Explicit startupGraceMs: 0 disables the grace delay immediately.
    const noGraceStore = new GridStore(':memory:', {
      defaultLeaseMs: 5_000,
      workerOfflineMs: 20_000,
      startupGraceMs: 0
    });
    cleanups.push(() => noGraceStore.close());
    expect(noGraceStore.startupGraceUntilMs).toBe(t0 + 61_000);
    noGraceStore.registerWorker({ id: 'w-fast', capabilities: makeCaps() });
    noGraceStore.createJob({
      id: 'j-fast',
      name: 'Immediate Reap',
      tasks: [{ id: 't-fast', executor: 'builtin-demo', payload: {}, maxAttempts: 2 }]
    });
    noGraceStore.claimTask('w-fast');
    vi.advanceTimersByTime(6_000);
    const immediateReap = noGraceStore.reapExpiredWithEvents();
    expect(immediateReap.expiredTasks).toEqual(['t-fast']);
    expect(noGraceStore.getTask('t-fast')?.status).toBe('pending');
  });

  it('infers server-side iOS and software WebGPU asset/memory caps when maxAssetBytes is undefined', async () => {
    const store = new GridStore(':memory:', { startupGraceMs: 0 });
    cleanups.push(() => store.close());

    // 1) iPhone User-Agent: 32 MiB cap, memoryGb clamped to 0.75, 'ios' tag added.
    const iphone = store.registerWorker({
      id: 'w-iphone',
      capabilities: makeCaps({ platform: 'ios', memoryGb: 8, tags: ['safari'] }),
      userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15'
    });
    expect(iphone.capabilities.maxAssetBytes).toBe(32 * 1024 * 1024);
    expect(iphone.capabilities.memoryGb).toBe(0.75);
    expect(iphone.capabilities.tags).toEqual(['safari', 'ios']);

    // 2) iPad User-Agent with 0 reported deviceMemory: 32 MiB cap, memoryGb <= 1.0 (1.0), 'ios' tag added.
    const ipad = store.registerWorker({
      id: 'w-ipad',
      capabilities: makeCaps({ platform: 'ios', memoryGb: 0, tags: [] }),
      userAgent: 'Mozilla/5.0 (iPad; CPU OS 18_0 like Mac OS X) AppleWebKit/605.1.15'
    });
    expect(ipad.capabilities.maxAssetBytes).toBe(32 * 1024 * 1024);
    expect(ipad.capabilities.memoryGb).toBe(1.0);
    expect(ipad.capabilities.tags).toContain('ios');

    // 3) Software WebGPU renderers (SwiftShader, llvmpipe, softpipe, lavapipe): 48 MiB cap.
    for (const renderer of [
      'ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device), SwiftShader driver)',
      'llvmpipe (LLVM 15.0.7, 256 bits)',
      'Gallium 0.4 on softpipe',
      'lavapipe'
    ]) {
      const sw = store.registerWorker({
        capabilities: makeCaps({ webgpu: true, gpuRenderer: renderer })
      });
      expect(sw.capabilities.maxAssetBytes).toBe(48 * 1024 * 1024);
    }

    // 4) Explicit maxAssetBytes is respected, while iOS memoryGb clamp and 'ios' tag still apply.
    const explicit = store.registerWorker({
      id: 'w-explicit',
      capabilities: makeCaps({
        webgpu: true,
        gpuRenderer: 'SwiftShader',
        memoryGb: 8,
        maxAssetBytes: 16 * 1024 * 1024
      }),
      userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)'
    });
    expect(explicit.capabilities.maxAssetBytes).toBe(16 * 1024 * 1024);
    expect(explicit.capabilities.memoryGb).toBe(0.75);
    expect(explicit.capabilities.tags).toContain('ios');

    // 4b) Platform 'ios' triggers inference even without an iOS User-Agent, and re-register/heartbeat preserve stored UA.
    const iosPlatform = store.registerWorker({
      id: 'w-ios-platform',
      capabilities: makeCaps({ platform: 'ios', memoryGb: 16, tags: [] })
    });
    expect(iosPlatform.capabilities.maxAssetBytes).toBe(32 * 1024 * 1024);
    expect(iosPlatform.capabilities.memoryGb).toBe(1.0);
    expect(iosPlatform.capabilities.tags).toContain('ios');

    // Re-register w-iphone omitting userAgent -> preserves stored iPhone UA for 0.75 GiB cap.
    const reregistered = store.registerWorker({
      id: 'w-iphone',
      capabilities: makeCaps({ platform: 'ios', memoryGb: 8, maxAssetBytes: 24 * 1024 * 1024 })
    });
    expect(reregistered.capabilities.maxAssetBytes).toBe(24 * 1024 * 1024);
    expect(reregistered.capabilities.memoryGb).toBe(0.75);
    expect(reregistered.capabilities.tags).toContain('ios');

    const hbUpdated = store.heartbeatWorker('w-iphone', {
      capabilities: makeCaps({ platform: 'ios', memoryGb: 8, maxAssetBytes: 20 * 1024 * 1024 })
    });
    expect(hbUpdated?.worker.capabilities.maxAssetBytes).toBe(20 * 1024 * 1024);
    expect(hbUpdated?.worker.capabilities.memoryGb).toBe(0.75);
    expect(hbUpdated?.worker.capabilities.tags).toContain('ios');

    // 5) HTTP POST /api/workers/register uses request User-Agent header when body.userAgent is omitted.
    const server = createCoordinatorServer({ store, reaperIntervalMs: 0, sseKeepaliveMs: 0 });
    cleanups.push(() => server.stop());
    const url = await server.start(0, '127.0.0.1');
    const regRes = await fetch(`${url}/api/workers/register`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'User-Agent': 'Mozilla/5.0 (iPod touch; CPU iPhone OS 15_0 like Mac OS X)'
      },
      body: JSON.stringify({
        id: 'w-ipod-http',
        capabilities: makeCaps({ memoryGb: 4 })
      })
    });
    expect(regRes.status).toBe(200);
    const ipod = (await regRes.json()) as { capabilities: DeviceCapabilities };
    expect(ipod.capabilities.maxAssetBytes).toBe(32 * 1024 * 1024);
    expect(ipod.capabilities.memoryGb).toBe(0.75);
    expect(ipod.capabilities.tags).toContain('ios');
  });

  it('migrates legacy DBs for jobs.owner and workers draining status, persists owner, and serves drain and task cancel endpoints', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'tabgrid-wishlist-db-'));
    cleanups.push(() => rmSync(dir, { recursive: true, force: true }));
    const dbPath = join(dir, 'legacy.db');
    const now = Date.now();

    // Seed a legacy schema without jobs.owner and without 'draining' in workers CHECK constraint.
    const legacy = new DatabaseSync(dbPath);
    legacy.exec(`
      CREATE TABLE jobs (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT,
        metadata_json TEXT,
        status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled')),
        priority REAL NOT NULL DEFAULT 0,
        total_tasks INTEGER NOT NULL,
        pending_tasks INTEGER NOT NULL,
        leased_tasks INTEGER NOT NULL,
        completed_tasks INTEGER NOT NULL,
        failed_tasks INTEGER NOT NULL,
        cancelled_tasks INTEGER NOT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        finished_at INTEGER
      );
      CREATE TABLE workers (
        id TEXT PRIMARY KEY,
        name TEXT,
        status TEXT NOT NULL CHECK (status IN ('online', 'busy', 'reconnecting', 'offline')),
        capabilities_json TEXT NOT NULL,
        active_task_id TEXT,
        active_lease_token TEXT,
        completed_tasks INTEGER NOT NULL DEFAULT 0,
        failed_tasks INTEGER NOT NULL DEFAULT 0,
        last_heartbeat_at INTEGER NOT NULL,
        connected_at INTEGER NOT NULL,
        user_agent TEXT
      );
      CREATE TABLE tasks (
        id TEXT PRIMARY KEY,
        job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
        task_key TEXT NOT NULL,
        seq INTEGER NOT NULL,
        executor TEXT NOT NULL CHECK (executor IN ('js-module', 'wasm-kernel', 'webgpu-compute', 'onnx-runtime', 'builtin-demo', 'command')),
        entrypoint TEXT,
        payload_json TEXT NOT NULL,
        assets_json TEXT NOT NULL,
        requirements_json TEXT,
        status TEXT NOT NULL CHECK (status IN ('pending', 'leased', 'completed', 'failed', 'cancelled')),
        priority REAL NOT NULL DEFAULT 0,
        attempts INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 3,
        timeout_ms INTEGER NOT NULL DEFAULT 300000,
        worker_id TEXT REFERENCES workers(id) ON DELETE SET NULL,
        lease_token TEXT,
        lease_expires_at INTEGER,
        progress REAL NOT NULL DEFAULT 0,
        progress_message TEXT,
        result_json TEXT,
        error TEXT,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        started_at INTEGER,
        finished_at INTEGER,
        duration_ms REAL
      );
    `);
    legacy
      .prepare(
        `INSERT INTO jobs (
           id, name, status, priority, total_tasks, pending_tasks, leased_tasks,
           completed_tasks, failed_tasks, cancelled_tasks, created_at, updated_at
         ) VALUES ('j-old', 'Old Job', 'pending', 0, 1, 1, 0, 0, 0, 0, ?, ?)`
      )
      .run(now, now);
    legacy
      .prepare(
        `INSERT INTO workers (
           id, name, status, capabilities_json, completed_tasks, failed_tasks,
           last_heartbeat_at, connected_at
         ) VALUES ('w-old', 'Old Worker', 'online', ?, 0, 0, ?, ?)`
      )
      .run(JSON.stringify(makeCaps()), now, now);
    legacy
      .prepare(
        `INSERT INTO tasks (
           id, job_id, task_key, seq, executor, payload_json, assets_json,
           status, priority, attempts, max_attempts, timeout_ms, worker_id,
           created_at, updated_at
         ) VALUES ('t-legacy-fk', 'j-old', 'k0', 0, 'builtin-demo', '{}', '[]', 'leased', 0, 1, 3, 300000, 'w-old', ?, ?)`
      )
      .run(now, now);
    legacy.exec(`
      CREATE TABLE worker_audit (worker_id TEXT NOT NULL);
      CREATE TRIGGER trg_workers_insert AFTER INSERT ON workers BEGIN
        INSERT INTO worker_audit (worker_id) VALUES (NEW.id);
      END;
    `);
    legacy.close();

    // Reopen twice to verify idempotency and legacy compatibility.
    const checkDb = new DatabaseSync(dbPath);
    initSchema(checkDb);
    initSchema(checkDb);
    const jobCols = (
      checkDb.prepare('PRAGMA table_info(jobs)').all() as Array<{ name: string }>
    ).map((c) => c.name);
    expect(jobCols).toContain('owner');
    const fkIssues = checkDb.prepare('PRAGMA foreign_key_check').all();
    expect(fkIssues).toEqual([]);
    const triggerRow = checkDb
      .prepare("SELECT name FROM sqlite_master WHERE type = 'trigger' AND name = 'trg_workers_insert'")
      .get() as { name?: string } | undefined;
    expect(triggerRow?.name).toBe('trg_workers_insert');
    checkDb.close();

    const events: GridEvent[] = [];
    const store = new GridStore(dbPath, {
      startupGraceMs: 0,
      onEvent: (ev) => events.push(ev)
    });
    cleanups.push(() => store.close());

    expect(store.getJob('j-old')?.owner).toBeUndefined();
    const drainedOld = store.setWorkerStatus('w-old', 'draining');
    expect(drainedOld?.status).toBe('draining');
    // Draining worker cannot claim new tasks and stays draining on heartbeat.
    store.createJob({
      id: 'j-owned',
      name: 'Owned Job',
      owner: 'gregor-ml',
      tasks: [
        { id: 't-owned-1', executor: 'builtin-demo', payload: { n: 1 } },
        { id: 't-owned-2', executor: 'builtin-demo', payload: { n: 2 } }
      ]
    });
    expect(store.claimTask('w-old')).toBeNull();
    expect(store.heartbeatWorker('w-old')?.worker.status).toBe('draining');

    // Reopen from disk to confirm owner and draining persisted.
    store.close();
    const reopened = new GridStore(dbPath, { startupGraceMs: 0 });
    cleanups.push(() => reopened.close());
    expect(reopened.getJob('j-owned')?.owner).toBe('gregor-ml');
    expect(reopened.getWorker('w-old')?.status).toBe('draining');

    // HTTP endpoints: POST /api/workers/:id/drain and POST /api/tasks/:id/cancel.
    const server = createCoordinatorServer({
      store: reopened,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    cleanups.push(() => server.stop());
    const url = await server.start(0, '127.0.0.1');

    const wActive = reopened.registerWorker({
      id: 'w-active',
      capabilities: makeCaps()
    });
    const lease = reopened.claimTask(wActive.id, { preferredTaskId: 't-owned-1' })!;
    expect(lease.task.id).toBe('t-owned-1');

    const ac = new AbortController();
    cleanups.push(() => ac.abort());
    const sseRes = await fetch(`${url}/api/events`, { signal: ac.signal });
    const reader = sseRes.body!.getReader();
    const decoder = new TextDecoder();
    let sseBuf = '';
    const waitFor = async (token: string): Promise<void> => {
      const deadline = Date.now() + 2_000;
      while (!sseBuf.includes(token)) {
        if (Date.now() > deadline) {
          throw new Error(`Timed out waiting for ${token} in SSE:\n${sseBuf}`);
        }
        const chunk = await reader.read();
        if (chunk.done) break;
        sseBuf += decoder.decode(chunk.value, { stream: true });
      }
    };
    await waitFor('event: snapshot');
    sseBuf = '';

    // Drain active worker with whenIdle: true -> sets status 'draining' and emits worker.reload with whenIdle: true.
    const drainRes = await fetch(`${url}/api/workers/w-active/drain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ whenIdle: true, reason: 'maintenance' })
    });
    expect(drainRes.status).toBe(200);
    const drainJson = (await drainRes.json()) as {
      ok: boolean;
      worker: { status: string };
      reloadTriggered?: boolean;
      whenIdle?: boolean;
    };
    expect(drainJson.ok).toBe(true);
    expect(drainJson.worker.status).toBe('draining');
    expect(drainJson.reloadTriggered).toBe(true);
    expect(drainJson.whenIdle).toBe(true);
    await waitFor('event: worker.reload');
    expect(sseBuf).toContain('"whenIdle":true');
    expect(sseBuf).toContain('"workerId":"w-active"');

    // 404 on draining unknown worker.
    const missingDrain = await fetch(`${url}/api/workers/does-not-exist/drain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}'
    });
    expect(missingDrain.status).toBe(404);

    // Cancel a leased task -> cancels task, releases worker (preserving 'draining'), emits task.cancelled SSE.
    sseBuf = '';
    const cancelLeasedRes = await fetch(`${url}/api/tasks/t-owned-1/cancel`, {
      method: 'POST'
    });
    expect(cancelLeasedRes.status).toBe(200);
    const cancelLeasedJson = (await cancelLeasedRes.json()) as {
      ok: boolean;
      task: { id: string; status: string };
      job: { status: string; cancelledTasks: number; owner?: string };
    };
    expect(cancelLeasedJson.ok).toBe(true);
    expect(cancelLeasedJson.task.status).toBe('cancelled');
    expect(cancelLeasedJson.job.cancelledTasks).toBe(1);
    expect(cancelLeasedJson.job.owner).toBe('gregor-ml');
    expect(reopened.getWorker('w-active')?.status).toBe('draining');
    expect(reopened.getWorker('w-active')?.activeTaskId).toBeUndefined();
    await waitFor('event: task.cancelled');
    expect(sseBuf).toContain('"taskId":"t-owned-1"');

    // Cancel remaining pending task -> job transitions to 'cancelled'.
    const cancelPendingRes = await fetch(`${url}/api/tasks/t-owned-2/cancel`, {
      method: 'POST'
    });
    expect(cancelPendingRes.status).toBe(200);
    const cancelPendingJson = (await cancelPendingRes.json()) as {
      job: { status: string; cancelledTasks: number };
    };
    expect(cancelPendingJson.job.status).toBe('cancelled');
    expect(cancelPendingJson.job.cancelledTasks).toBe(2);

    // 404 on unknown task cancel.
    const cancelMissing = await fetch(`${url}/api/tasks/no-such-task/cancel`, {
      method: 'POST'
    });
    expect(cancelMissing.status).toBe(404);

    // 409 on cancelling a completed task.
    const wRunner = reopened.registerWorker({ id: 'w-runner', capabilities: makeCaps() });
    reopened.createJob({
      id: 'j-done',
      name: 'Done Job',
      tasks: [{ id: 't-done', executor: 'builtin-demo', payload: {} }]
    });
    const doneLease = reopened.claimTask(wRunner.id, { preferredTaskId: 't-done' })!;
    reopened.completeTask({ workerId: wRunner.id, leaseToken: doneLease.leaseToken, result: 42 });
    const cancelDone = await fetch(`${url}/api/tasks/t-done/cancel`, {
      method: 'POST'
    });
    expect(cancelDone.status).toBe(409);

    // Check POST /api/jobs persists owner via HTTP too.
    const httpJobRes = await fetch(`${url}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'HTTP Owned Job',
        owner: 'tabgrid-cli',
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      })
    });
    expect(httpJobRes.status).toBe(201);
    const httpJobJson = (await httpJobRes.json()) as { job: { owner?: string } };
    expect(httpJobJson.job.owner).toBe('tabgrid-cli');
  }, 15_000);

  it('preserves draining worker status across cancelJob, deleteJob(force), reapExpired, and saveCheckpoint, and rejects draining offline workers', async () => {
    vi.useFakeTimers();
    const t0 = new Date('2026-12-27T14:00:00.000Z').getTime();
    vi.setSystemTime(t0);

    const store = new GridStore(':memory:', {
      defaultLeaseMs: 5_000,
      workerOfflineMs: 60_000,
      startupGraceMs: 0
    });
    const server = createCoordinatorServer({
      store,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    cleanups.push(async () => {
      await server.stop();
      store.close();
    });
    const url = await server.start(0, '127.0.0.1');

    // 1) saveCheckpoint preserves 'draining'
    store.registerWorker({ id: 'w-drain-ckpt', capabilities: makeCaps() });
    store.createJob({
      id: 'j-drain-ckpt',
      name: 'Drain Ckpt',
      tasks: [{ id: 't-drain-ckpt', executor: 'builtin-demo', payload: {} }]
    });
    const ckptLease = store.claimTask('w-drain-ckpt')!;
    store.setWorkerStatus('w-drain-ckpt', 'draining');
    const saved = store.saveCheckpoint('t-drain-ckpt', {
      workerId: 'w-drain-ckpt',
      leaseToken: ckptLease.leaseToken,
      seq: 1,
      progress: 0.5,
      state: { step: 1 }
    });
    expect(saved).not.toBeNull();
    expect(store.getWorker('w-drain-ckpt')?.status).toBe('draining');

    // 2) cancelJob preserves 'draining'
    store.cancelJob('j-drain-ckpt');
    expect(store.getWorker('w-drain-ckpt')?.status).toBe('draining');
    expect(store.getWorker('w-drain-ckpt')?.activeTaskId).toBeUndefined();

    // 3) deleteJob({ force: true }) preserves 'draining'
    store.registerWorker({ id: 'w-drain-del', capabilities: makeCaps() });
    store.createJob({
      id: 'j-drain-del',
      name: 'Drain Del',
      tasks: [{ id: 't-drain-del', executor: 'builtin-demo', payload: {} }]
    });
    store.claimTask('w-drain-del', { preferredTaskId: 't-drain-del' });
    store.setWorkerStatus('w-drain-del', 'draining');
    store.deleteJob('j-drain-del', { force: true });
    expect(store.getWorker('w-drain-del')?.status).toBe('draining');
    expect(store.getWorker('w-drain-del')?.activeTaskId).toBeUndefined();

    // 4) reapExpiredWithEvents preserves 'draining' when lease expires before offline timeout
    store.registerWorker({ id: 'w-drain-reap', capabilities: makeCaps() });
    store.createJob({
      id: 'j-drain-reap',
      name: 'Drain Reap',
      tasks: [{ id: 't-drain-reap', executor: 'builtin-demo', payload: {}, maxAttempts: 2 }]
    });
    store.claimTask('w-drain-reap', { preferredTaskId: 't-drain-reap' });
    store.setWorkerStatus('w-drain-reap', 'draining');
    vi.setSystemTime(t0 + 10_000); // > 5s lease, < 60s offline cutoff
    const reaped = store.reapExpiredWithEvents();
    expect(reaped.expiredTasks).toEqual(['t-drain-reap']);
    expect(reaped.offlineWorkers).toEqual([]);
    expect(store.getWorker('w-drain-reap')?.status).toBe('draining');
    expect(store.getWorker('w-drain-reap')?.activeTaskId).toBeUndefined();

    // 5) Draining an offline worker returns 409 Conflict (store + HTTP)
    store.registerWorker({ id: 'w-off', capabilities: makeCaps() });
    store.setWorkerOffline('w-off');
    expect(() => store.setWorkerStatus('w-off', 'draining')).toThrow(ConflictError);
    const drainOffRes = await fetch(`${url}/api/workers/w-off/drain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}'
    });
    expect(drainOffRes.status).toBe(409);
    expect(store.getWorker('w-off')?.status).toBe('offline');

    // 6) Drain with whenIdle: true and reload: false does not trigger reload
    store.registerWorker({ id: 'w-no-reload', capabilities: makeCaps() });
    const noReloadRes = await fetch(`${url}/api/workers/w-no-reload/drain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ whenIdle: true, reload: false })
    });
    expect(noReloadRes.status).toBe(200);
    const noReloadJson = (await noReloadRes.json()) as {
      ok: boolean;
      worker: { status: string };
      reloadTriggered?: boolean;
    };
    expect(noReloadJson.worker.status).toBe('draining');
    expect(noReloadJson.reloadTriggered).toBeUndefined();

    // 7) POST /api/workers/:id/claim rejects non-object JSON bodies with 400
    for (const badBody of ['[]', '"hello"', '123']) {
      const badClaim = await fetch(`${url}/api/workers/w-no-reload/claim`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: badBody
      });
      expect(badClaim.status).toBe(400);
    }
  });

  it('supports POST /api/tasks/:id/retry for failed and cancelled tasks with DAG and 404/405/409 guards', async () => {
    const store = new GridStore(':memory:', { startupGraceMs: 0 });
    const server = createCoordinatorServer({
      store,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    cleanups.push(async () => {
      await server.stop();
      store.close();
    });
    const url = await server.start(0, '127.0.0.1');

    store.registerWorker({ id: 'w-retry', capabilities: makeCaps() });
    store.createJob({
      id: 'j-retry',
      name: 'Retry Job',
      tasks: [
        { id: 't-fail', executor: 'builtin-demo', payload: {}, maxAttempts: 1 },
        { id: 't-cancel', executor: 'builtin-demo', payload: {} },
        { id: 't-pending', executor: 'builtin-demo', payload: {} },
        { id: 't-done', executor: 'builtin-demo', payload: {} }
      ]
    });

    // Complete t-done and fail t-fail (exhausting maxAttempts=1)
    const doneLease = store.claimTask('w-retry', { preferredTaskId: 't-done' })!;
    store.completeTask({ workerId: 'w-retry', leaseToken: doneLease.leaseToken, result: 'ok' });

    const failLease = store.claimTask('w-retry', { preferredTaskId: 't-fail' })!;
    store.failTask({
      workerId: 'w-retry',
      leaseToken: failLease.leaseToken,
      error: 'oom',
      retryable: true
    });
    expect(store.getTask('t-fail')?.status).toBe('failed');
    expect(store.getTask('t-fail')?.attempts).toBe(1);

    // Cancel t-cancel
    store.cancelTask('t-cancel');
    expect(store.getTask('t-cancel')?.status).toBe('cancelled');

    // Open SSE stream to confirm task.requeued + job.updated
    const ac = new AbortController();
    cleanups.push(() => ac.abort());
    const sseRes = await fetch(`${url}/api/events`, { signal: ac.signal });
    const reader = sseRes.body!.getReader();
    const decoder = new TextDecoder();
    let sseBuf = '';
    const waitFor = async (token: string): Promise<void> => {
      const deadline = Date.now() + 2_000;
      while (!sseBuf.includes(token)) {
        if (Date.now() > deadline) {
          throw new Error(`Timed out waiting for ${token} in SSE:\n${sseBuf}`);
        }
        const chunk = await reader.read();
        if (chunk.done) break;
        sseBuf += decoder.decode(chunk.value, { stream: true });
      }
    };
    await waitFor('event: snapshot');
    sseBuf = '';

    // Retry failed task via HTTP -> bumps maxAttempts=2, clears error/workerId/finishedAt, emits SSE
    const retryFailRes = await fetch(`${url}/api/tasks/t-fail/retry`, { method: 'POST' });
    expect(retryFailRes.status).toBe(200);
    const retryFailJson = (await retryFailRes.json()) as {
      task: {
        id: string;
        status: string;
        attempts: number;
        maxAttempts: number;
        workerId?: string;
        error?: string;
        finishedAt?: number;
      };
      job: { status: string; failedTasks: number; pendingTasks: number };
    };
    expect(retryFailJson.task.status).toBe('pending');
    expect(retryFailJson.task.attempts).toBe(1);
    expect(retryFailJson.task.maxAttempts).toBe(2);
    expect(retryFailJson.task.workerId).toBeUndefined();
    expect(retryFailJson.task.error).toBeUndefined();
    expect(retryFailJson.task.finishedAt).toBeUndefined();
    expect(retryFailJson.job.status).toBe('running');
    expect(retryFailJson.job.failedTasks).toBe(0);
    await waitFor('event: task.requeued');
    await waitFor('event: job.updated');

    // Retry cancelled task via HTTP
    const retryCancelRes = await fetch(`${url}/api/tasks/t-cancel/retry`, { method: 'POST' });
    expect(retryCancelRes.status).toBe(200);
    const retryCancelJson = (await retryCancelRes.json()) as {
      task: { status: string };
      job: { cancelledTasks: number; pendingTasks: number };
    };
    expect(retryCancelJson.task.status).toBe('pending');
    expect(retryCancelJson.job.cancelledTasks).toBe(0);

    // Can now claim and complete the retried failed task
    const reclaimed = store.claimTask('w-retry', { preferredTaskId: 't-fail' })!;
    expect(reclaimed.task.attempts).toBe(2);
    store.completeTask({ workerId: 'w-retry', leaseToken: reclaimed.leaseToken, result: 'fixed' });
    expect(store.getTask('t-fail')?.status).toBe('completed');

    // 409 on pending, leased, completed
    expect((await fetch(`${url}/api/tasks/t-pending/retry`, { method: 'POST' })).status).toBe(409);
    const leased = store.claimTask('w-retry', { preferredTaskId: 't-cancel' })!;
    expect(leased.task.id).toBe('t-cancel');
    expect((await fetch(`${url}/api/tasks/t-cancel/retry`, { method: 'POST' })).status).toBe(409);
    expect((await fetch(`${url}/api/tasks/t-done/retry`, { method: 'POST' })).status).toBe(409);

    // 404 on unknown task
    expect((await fetch(`${url}/api/tasks/no-such-task/retry`, { method: 'POST' })).status).toBe(404);

    // 405 + Allow: POST on wrong method
    const getRetryRes = await fetch(`${url}/api/tasks/t-fail/retry`, { method: 'GET' });
    expect(getRetryRes.status).toBe(405);
    expect(getRetryRes.headers.get('allow')).toBe('POST');

    // 409 when upstream DAG dependency failed
    store.createJob({
      id: 'j-http-up',
      name: 'HTTP Up',
      tasks: [{ id: 't-http-up', executor: 'builtin-demo', payload: {}, maxAttempts: 1 }]
    });
    store.createJob({
      id: 'j-http-down',
      name: 'HTTP Down',
      dependsOn: ['j-http-up'],
      tasks: [{ id: 't-http-down', executor: 'builtin-demo', payload: {} }]
    });
    store.completeTask({ workerId: 'w-retry', leaseToken: leased.leaseToken, result: 'ok' });
    const upLease = store.claimTask('w-retry', { preferredTaskId: 't-http-up' })!;
    store.failTask({
      workerId: 'w-retry',
      leaseToken: upLease.leaseToken,
      error: 'up fail',
      retryable: false
    });
    const downRetryRes = await fetch(`${url}/api/tasks/t-http-down/retry`, { method: 'POST' });
    expect(downRetryRes.status).toBe(409);
  });
});
