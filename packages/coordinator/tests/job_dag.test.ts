import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  validateJobSpec,
  type DeviceCapabilities,
  type GridEvent
} from '@tabgrid/protocol';
import { initSchema } from '../src/db.js';
import { createCoordinatorServer } from '../src/server.js';
import { ConflictError, GridStore, ValidationError } from '../src/store.js';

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

describe('Generic Job DAGs (dependsOn) and startupGraceMs defaults', () => {
  const cleanups: Array<() => Promise<void> | void> = [];

  afterEach(async () => {
    vi.useRealTimers();
    while (cleanups.length > 0) {
      const fn = cleanups.pop()!;
      await fn();
    }
  });

  it('defaults startupGraceMs to 0 on :memory: and 60_000 on real on-disk DBs, while honoring explicit overrides', () => {
    vi.useFakeTimers();
    const t0 = new Date('2026-12-27T12:00:00.000Z').getTime();
    vi.setSystemTime(t0);

    const memDefault = new GridStore(':memory:');
    cleanups.push(() => memDefault.close());
    expect(memDefault.startupGraceUntilMs).toBe(t0);

    const memExplicit = new GridStore(':memory:', { startupGraceMs: 15_000 });
    cleanups.push(() => memExplicit.close());
    expect(memExplicit.startupGraceUntilMs).toBe(t0 + 15_000);

    const dir = mkdtempSync(join(tmpdir(), 'tabgrid-grace-default-'));
    cleanups.push(() => rmSync(dir, { recursive: true, force: true }));

    const fileDefault = new GridStore(join(dir, 'default.db'));
    cleanups.push(() => fileDefault.close());
    expect(fileDefault.startupGraceUntilMs).toBe(t0 + 60_000);

    const fileZero = new GridStore(join(dir, 'zero.db'), { startupGraceMs: 0 });
    cleanups.push(() => fileZero.close());
    expect(fileZero.startupGraceUntilMs).toBe(t0);
  });

  it('blocks downstream Job B until upstream Job A completes, then emits job.updated and claims B', () => {
    const events: GridEvent[] = [];
    const store = new GridStore(':memory:', {
      onEvent: (ev) => events.push(ev)
    });
    cleanups.push(() => store.close());

    store.registerWorker({ id: 'w1', capabilities: makeCaps() });

    const { job: jobA } = store.createJob({
      id: 'job-a',
      name: 'Upstream A',
      priority: 1,
      tasks: [{ id: 'task-a1', executor: 'builtin-demo', payload: { step: 'a' } }]
    });
    const { job: jobB } = store.createJob({
      id: 'job-b',
      name: 'Downstream B',
      priority: 100, // Higher priority than A, yet must still wait for A!
      dependsOn: ['job-a', 'job-a'],
      tasks: [{ id: 'task-b1', executor: 'builtin-demo', payload: { step: 'b' } }]
    });

    expect(jobA.dependsOn).toBeUndefined();
    expect(jobB.dependsOn).toEqual(['job-a']);

    // Preferred task targeting blocked Job B must not bypass dependency gate;
    // claimTask falls back to the unblocked upstream task-a1 instead of higher-priority task-b1.
    const leaseA = store.claimTask('w1', { preferredTaskId: 'task-b1' });
    expect(leaseA?.task.id).toBe('task-a1');

    // Even with allowConcurrent while A is running, B cannot be claimed.
    expect(store.claimTask('w1', { allowConcurrent: true })).toBeNull();

    events.length = 0;
    const completedA = store.completeTask({
      workerId: 'w1',
      leaseToken: leaseA!.leaseToken,
      result: { ok: true }
    });
    expect(completedA?.status).toBe('completed');
    expect(store.getJob('job-a')?.status).toBe('completed');

    // Unblocking emits job.updated for Job B after Job A completes.
    const jobUpdatedIds = events
      .filter((e): e is Extract<GridEvent, { type: 'job.updated' }> => e.type === 'job.updated')
      .map((e) => e.data.id);
    expect(jobUpdatedIds).toEqual(['job-a', 'job-b']);

    const leaseB = store.claimTask('w1');
    expect(leaseB?.task.id).toBe('task-b1');
    store.completeTask({
      workerId: 'w1',
      leaseToken: leaseB!.leaseToken,
      result: { ok: true }
    });
    expect(store.getJob('job-b')?.status).toBe('completed');
  });

  it('executes diamond DAG (A -> B, C -> D) in strict dependency order', () => {
    const events: GridEvent[] = [];
    const store = new GridStore(':memory:', {
      onEvent: (ev) => events.push(ev)
    });
    cleanups.push(() => store.close());

    store.registerWorker({ id: 'w1', capabilities: makeCaps() });
    store.registerWorker({ id: 'w2', capabilities: makeCaps() });

    store.createJob({
      id: 'dag-a',
      name: 'Stage A',
      tasks: [{ id: 't-a', executor: 'builtin-demo', payload: {} }]
    });
    store.createJob({
      id: 'dag-b',
      name: 'Stage B',
      dependsOn: ['dag-a'],
      tasks: [{ id: 't-b', executor: 'builtin-demo', payload: {} }]
    });
    store.createJob({
      id: 'dag-c',
      name: 'Stage C',
      dependsOn: ['dag-a'],
      tasks: [{ id: 't-c', executor: 'builtin-demo', payload: {} }]
    });
    store.createJob({
      id: 'dag-d',
      name: 'Stage D',
      dependsOn: ['dag-b', 'dag-c'],
      tasks: [{ id: 't-d', executor: 'builtin-demo', payload: {} }]
    });

    // Only A is claimable initially.
    const lA = store.claimTask('w1')!;
    expect(lA.task.id).toBe('t-a');
    expect(store.claimTask('w2')).toBeNull();

    events.length = 0;
    store.completeTask({ workerId: 'w1', leaseToken: lA.leaseToken, result: 'a' });

    // B and C become ready; D is still blocked.
    const unblockedAfterA = events
      .filter((e): e is Extract<GridEvent, { type: 'job.updated' }> => e.type === 'job.updated')
      .map((e) => e.data.id);
    expect(unblockedAfterA).toContain('dag-b');
    expect(unblockedAfterA).toContain('dag-c');
    expect(unblockedAfterA).not.toContain('dag-d');

    const lB = store.claimTask('w1')!;
    const lC = store.claimTask('w2')!;
    expect([lB.task.id, lC.task.id].sort()).toEqual(['t-b', 't-c']);

    // Completing B alone must NOT unblock D.
    events.length = 0;
    store.completeTask({ workerId: 'w1', leaseToken: lB.leaseToken, result: 'b' });
    expect(store.claimTask('w1')).toBeNull();
    expect(
      events.some((e) => e.type === 'job.updated' && e.data.id === 'dag-d')
    ).toBe(false);

    // Completing C unblocks D.
    events.length = 0;
    store.completeTask({ workerId: 'w2', leaseToken: lC.leaseToken, result: 'c' });
    expect(
      events.some((e) => e.type === 'job.updated' && e.data.id === 'dag-d')
    ).toBe(true);

    const lD = store.claimTask('w1')!;
    expect(lD.task.id).toBe('t-d');
    store.completeTask({ workerId: 'w1', leaseToken: lD.leaseToken, result: 'd' });
    expect(store.getJob('dag-d')?.status).toBe('completed');
  });

  it('cascade-cancels downstream jobs and pending tasks when an upstream job fails or is cancelled', () => {
    const events: GridEvent[] = [];
    const store = new GridStore(':memory:', {
      onEvent: (ev) => events.push(ev)
    });
    cleanups.push(() => store.close());

    store.registerWorker({ id: 'w1', capabilities: makeCaps() });

    // Chain: root -> mid -> leaf
    store.createJob({
      id: 'root-fail',
      name: 'Root Fail',
      tasks: [{ id: 't-root', executor: 'builtin-demo', payload: {}, maxAttempts: 1 }]
    });
    store.createJob({
      id: 'mid-job',
      name: 'Mid Job',
      dependsOn: ['root-fail'],
      tasks: [{ id: 't-mid', executor: 'builtin-demo', payload: {} }]
    });
    store.createJob({
      id: 'leaf-job',
      name: 'Leaf Job',
      dependsOn: ['mid-job'],
      tasks: [{ id: 't-leaf', executor: 'builtin-demo', payload: {} }]
    });

    const leaseRoot = store.claimTask('w1')!;
    events.length = 0;
    store.failTask({
      workerId: 'w1',
      leaseToken: leaseRoot.leaseToken,
      error: 'boom',
      retryable: false
    });

    expect(store.getJob('root-fail')?.status).toBe('failed');
    expect(store.getJob('mid-job')?.status).toBe('cancelled');
    expect(store.getJob('mid-job')?.cancelledTasks).toBe(1);
    expect(store.getTask('t-mid')?.status).toBe('cancelled');
    expect(store.getTask('t-mid')?.error).toBe('Upstream dependency root-fail failed');

    expect(store.getJob('leaf-job')?.status).toBe('cancelled');
    expect(store.getTask('t-leaf')?.status).toBe('cancelled');
    expect(store.getTask('t-leaf')?.error).toBe('Upstream dependency mid-job cancelled');

    const cancelledTaskIds = events
      .filter((e): e is Extract<GridEvent, { type: 'task.cancelled' }> => e.type === 'task.cancelled')
      .map((e) => e.data.taskId);
    expect(cancelledTaskIds).toEqual(['t-mid', 't-leaf']);

    // Creating a new job depending on an already failed job immediately marks it cancelled.
    const { job: lateJob, tasks: lateTasks } = store.createJob({
      id: 'late-job',
      name: 'Late Job',
      dependsOn: ['root-fail'],
      tasks: [{ id: 't-late', executor: 'builtin-demo', payload: {} }]
    });
    expect(lateJob.status).toBe('cancelled');
    expect(lateJob.cancelledTasks).toBe(1);
    expect(lateTasks[0]?.status).toBe('cancelled');
    expect(lateTasks[0]?.error).toBe('Upstream dependency root-fail failed');

    // Upstream cancelJob cascades too.
    store.createJob({
      id: 'cancel-up',
      name: 'Cancel Up',
      tasks: [{ id: 't-cu', executor: 'builtin-demo', payload: {} }]
    });
    store.createJob({
      id: 'cancel-down',
      name: 'Cancel Down',
      dependsOn: ['cancel-up'],
      tasks: [{ id: 't-cd', executor: 'builtin-demo', payload: {} }]
    });
    store.cancelJob('cancel-up');
    expect(store.getJob('cancel-up')?.status).toBe('cancelled');
    expect(store.getJob('cancel-down')?.status).toBe('cancelled');
    expect(store.getTask('t-cd')?.status).toBe('cancelled');
    expect(store.getTask('t-cd')?.error).toBe('Upstream dependency cancel-up cancelled');
  });

  it('allows immediate claiming when upstream is already completed or pruned, and cascades on active delete', () => {
    const store = new GridStore(':memory:');
    cleanups.push(() => store.close());

    store.registerWorker({ id: 'w1', capabilities: makeCaps() });
    store.createJob({
      id: 'done-up',
      name: 'Done Up',
      tasks: [{ id: 't-du', executor: 'builtin-demo', payload: {} }]
    });
    const l1 = store.claimTask('w1')!;
    store.completeTask({ workerId: 'w1', leaseToken: l1.leaseToken, result: 1 });

    store.createJob({
      id: 'after-done',
      name: 'After Done',
      dependsOn: ['done-up'],
      tasks: [{ id: 't-ad', executor: 'builtin-demo', payload: {} }]
    });
    // Prune completed upstream job before claiming downstream.
    const pruned = store.pruneJobs({ statuses: ['completed'] });
    expect(pruned.deletedJobIds).toContain('done-up');

    const l2 = store.claimTask('w1');
    expect(l2?.task.id).toBe('t-ad');
    store.completeTask({ workerId: 'w1', leaseToken: l2!.leaseToken, result: 2 });
    expect(store.getJob('after-done')?.status).toBe('completed');

    // Force-deleting an active upstream job cancels pending dependents.
    store.createJob({
      id: 'active-up',
      name: 'Active Up',
      tasks: [{ id: 't-au', executor: 'builtin-demo', payload: {} }]
    });
    store.createJob({
      id: 'active-down',
      name: 'Active Down',
      dependsOn: ['active-up'],
      tasks: [{ id: 't-adown', executor: 'builtin-demo', payload: {} }]
    });
    store.deleteJob('active-up', { force: true });
    expect(store.getJob('active-down')?.status).toBe('cancelled');
    expect(store.getTask('t-adown')?.error).toBe('Upstream dependency active-up cancelled');
  });

  it('validates dependsOn in protocol and store, returns 400 over HTTP, and emits SSE events over HTTP', async () => {
    expect(
      validateJobSpec({
        name: 'Bad type',
        dependsOn: 'job-a',
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);
    expect(
      validateJobSpec({
        name: 'Blank entry',
        dependsOn: ['   '],
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);
    expect(
      validateJobSpec({
        id: 'self-job',
        name: 'Self ref',
        dependsOn: ['self-job'],
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);

    const store = new GridStore(':memory:');
    const server = createCoordinatorServer({
      store,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    cleanups.push(async () => {
      await server.stop();
      store.close();
    });

    expect(() =>
      store.createJob({
        name: 'Missing dep',
        dependsOn: ['no-such-job'],
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      })
    ).toThrow(ValidationError);

    const url = await server.start(0, '127.0.0.1');

    // Unknown dependsOn returns 400 Bad Request via POST /api/jobs.
    const badRes = await fetch(`${url}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'Unknown Dep HTTP',
        dependsOn: ['does-not-exist'],
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      })
    });
    expect(badRes.status).toBe(400);
    const badJson = (await badRes.json()) as { error: string };
    expect(badJson.error).toContain('does-not-exist');

    // Register worker and open SSE stream to verify job.updated & task.cancelled over HTTP.
    await fetch(`${url}/api/workers/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: 'w-http', capabilities: makeCaps() })
    });

    const ac = new AbortController();
    cleanups.push(() => ac.abort());
    const sseRes = await fetch(`${url}/api/events`, { signal: ac.signal });
    const reader = sseRes.body!.getReader();
    const decoder = new TextDecoder();
    let sseBuf = '';
    const waitFor = async (needle: string): Promise<void> => {
      const deadline = Date.now() + 3_000;
      while (!sseBuf.includes(needle)) {
        if (Date.now() > deadline) {
          throw new Error(`Timed out waiting for ${needle} in SSE:\n${sseBuf}`);
        }
        const chunk = await reader.read();
        if (chunk.done) break;
        sseBuf += decoder.decode(chunk.value, { stream: true });
      }
    };
    await waitFor('event: snapshot');
    sseBuf = '';

    // Create Job 1 -> Job 2 over HTTP.
    const r1 = await fetch(`${url}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: 'http-j1',
        name: 'HTTP J1',
        tasks: [{ id: 'http-t1', executor: 'builtin-demo', payload: {}, maxAttempts: 1 }]
      })
    });
    expect(r1.status).toBe(201);

    const r2 = await fetch(`${url}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: 'http-j2',
        name: 'HTTP J2',
        dependsOn: ['http-j1'],
        tasks: [{ id: 'http-t2', executor: 'builtin-demo', payload: {} }]
      })
    });
    expect(r2.status).toBe(201);
    const j2Body = (await r2.json()) as { job: { dependsOn?: string[] } };
    expect(j2Body.job.dependsOn).toEqual(['http-j1']);

    // Worker claims http-t1, completes it -> SSE emits job.updated for http-j2.
    const claim1 = await fetch(`${url}/api/workers/w-http/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}'
    });
    expect(claim1.status).toBe(200);
    const claim1Json = (await claim1.json()) as {
      lease: { task: { id: string } };
    };
    expect(claim1Json.lease.task.id).toBe('http-t1');
    const internalTask1 = store.getTask('http-t1')!;

    sseBuf = '';
    const comp1 = await fetch(`${url}/api/tasks/http-t1/complete`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: 'w-http',
        leaseToken: internalTask1.leaseToken,
        result: { done: true }
      })
    });
    expect(comp1.status).toBe(200);
    await waitFor('"id":"http-j2"');

    // Now worker can claim http-t2.
    const claim2 = await fetch(`${url}/api/workers/w-http/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}'
    });
    expect(claim2.status).toBe(200);
    const claim2Json = (await claim2.json()) as {
      lease: { task: { id: string } };
    };
    expect(claim2Json.lease.task.id).toBe('http-t2');

    // Create Job 3 -> Job 4 over HTTP, fail Job 3 -> SSE emits task.cancelled for Job 4.
    await fetch(`${url}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: 'http-j3',
        name: 'HTTP J3',
        tasks: [{ id: 'http-t3', executor: 'builtin-demo', payload: {}, maxAttempts: 1 }]
      })
    });
    await fetch(`${url}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        id: 'http-j4',
        name: 'HTTP J4',
        dependsOn: ['http-j3'],
        tasks: [{ id: 'http-t4', executor: 'builtin-demo', payload: {} }]
      })
    });

    // Complete http-t2 first so worker can claim http-t3.
    const internalTask2 = store.getTask('http-t2')!;
    await fetch(`${url}/api/tasks/http-t2/complete`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: 'w-http',
        leaseToken: internalTask2.leaseToken,
        result: {}
      })
    });

    await fetch(`${url}/api/workers/w-http/claim`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}'
    });
    const internalTask3 = store.getTask('http-t3')!;
    sseBuf = '';
    const fail3 = await fetch(`${url}/api/tasks/http-t3/fail`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: 'w-http',
        leaseToken: internalTask3.leaseToken,
        error: 'upstream failed',
        retryable: false
      })
    });
    expect(fail3.status).toBe(200);
    await waitFor('"taskId":"http-t4"');

    const j4Get = (await (await fetch(`${url}/api/jobs/http-j4`)).json()) as {
      job: { status: string };
      tasks: Array<{ status: string; error?: string }>;
    };
    expect(j4Get.job.status).toBe('cancelled');
    expect(j4Get.tasks[0]?.status).toBe('cancelled');
    expect(j4Get.tasks[0]?.error).toBe('Upstream dependency http-j3 failed');
  });

  it('idempotently migrates legacy jobs table without depends_on_json and persists dependsOn across reopen', () => {
    const dir = mkdtempSync(join(tmpdir(), 'tabgrid-dag-migrate-'));
    cleanups.push(() => rmSync(dir, { recursive: true, force: true }));
    const dbPath = join(dir, 'legacy-dag.db');
    const now = Date.now();

    const legacy = new DatabaseSync(dbPath);
    legacy.exec(`
      CREATE TABLE jobs (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        owner TEXT,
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
    `);
    legacy
      .prepare(
        `INSERT INTO jobs (
           id, name, status, priority, total_tasks, pending_tasks, leased_tasks,
           completed_tasks, failed_tasks, cancelled_tasks, created_at, updated_at
         ) VALUES ('legacy-up', 'Legacy Up', 'pending', 0, 1, 1, 0, 0, 0, 0, ?, ?)`
      )
      .run(now, now);
    legacy.close();

    const checkDb = new DatabaseSync(dbPath);
    initSchema(checkDb);
    initSchema(checkDb);
    const cols = (
      checkDb.prepare('PRAGMA table_info(jobs)').all() as Array<{ name: string }>
    ).map((c) => c.name);
    expect(cols).toContain('depends_on_json');
    checkDb.close();

    const store = new GridStore(dbPath, { startupGraceMs: 0 });
    cleanups.push(() => store.close());
    store.createJob({
      id: 'dag-persisted',
      name: 'Persisted DAG',
      dependsOn: ['legacy-up'],
      tasks: [{ id: 't-persisted', executor: 'builtin-demo', payload: {} }]
    });
    store.close();

    const reopened = new GridStore(dbPath, { startupGraceMs: 0 });
    cleanups.push(() => reopened.close());
    expect(reopened.getJob('dag-persisted')?.dependsOn).toEqual(['legacy-up']);
  });

  it('keeps 0-task jobs with unsatisfied dependsOn pending until upstream completes and blocks retry while upstream is failed/cancelled', async () => {
    const events: GridEvent[] = [];
    const store = new GridStore(':memory:', {
      startupGraceMs: 0,
      onEvent: (ev) => events.push(ev)
    });
    cleanups.push(() => store.close());

    store.registerWorker({ id: 'w-dag', capabilities: makeCaps() });
    store.createJob({
      id: 'dag-root',
      name: 'Root',
      tasks: [{ id: 't-root', executor: 'builtin-demo', payload: {}, maxAttempts: 1 }]
    });

    // 0-task barrier job depending on pending dag-root must stay pending, not completed.
    const { job: zeroTaskDown } = store.createJob({
      id: 'zero-down',
      name: 'Zero-Task Barrier',
      dependsOn: ['dag-root'],
      tasks: []
    });
    expect(zeroTaskDown.status).toBe('pending');
    expect(zeroTaskDown.finishedAt).toBeUndefined();

    // Also add a downstream job depending on the 0-task barrier.
    store.createJob({
      id: 'after-zero',
      name: 'After Barrier',
      dependsOn: ['zero-down'],
      tasks: [{ id: 't-after-zero', executor: 'builtin-demo', payload: {} }]
    });
    // Cannot claim after-zero while zero-down is pending.
    const rootLease = store.claimTask('w-dag')!;
    expect(rootLease.task.id).toBe('t-root');
    expect(store.claimTask('w-dag', { allowConcurrent: true })).toBeNull();

    // Completing dag-root completes zero-down and unblocks after-zero.
    store.completeTask({ workerId: 'w-dag', leaseToken: rootLease.leaseToken, result: 'ok' });
    expect(store.getJob('zero-down')?.status).toBe('completed');
    const afterLease = store.claimTask('w-dag');
    expect(afterLease?.task.id).toBe('t-after-zero');
    store.completeTask({ workerId: 'w-dag', leaseToken: afterLease!.leaseToken, result: 'ok' });

    // Upstream failure -> downstream cancelled -> retrying downstream throws ConflictError until upstream is retried.
    store.createJob({
      id: 'up-fail',
      name: 'Up Fail',
      tasks: [{ id: 't-up-fail', executor: 'builtin-demo', payload: {}, maxAttempts: 1 }]
    });
    store.createJob({
      id: 'down-blocked',
      name: 'Down Blocked',
      dependsOn: ['up-fail'],
      tasks: [{ id: 't-down-blocked', executor: 'builtin-demo', payload: {} }]
    });
    const failLease = store.claimTask('w-dag')!;
    store.failTask({
      workerId: 'w-dag',
      leaseToken: failLease.leaseToken,
      error: 'root boom',
      retryable: false
    });
    expect(store.getJob('up-fail')?.status).toBe('failed');
    expect(store.getJob('down-blocked')?.status).toBe('cancelled');
    expect(() => store.retryTask('t-down-blocked')).toThrow(ConflictError);

    // Retry upstream first -> now downstream can be retried and waits cleanly for upstream.
    const retriedUp = store.retryTask('t-up-fail');
    expect(retriedUp?.status).toBe('pending');
    expect(retriedUp?.maxAttempts).toBe(2);
    expect(store.getJob('up-fail')?.status).toBe('pending');

    const retriedDown = store.retryTask('t-down-blocked');
    expect(retriedDown?.status).toBe('pending');
    expect(store.getJob('down-blocked')?.status).toBe('pending');

    // Claim must pick t-up-fail first because down-blocked still depends on up-fail.
    const nextLease = store.claimTask('w-dag')!;
    expect(nextLease.task.id).toBe('t-up-fail');
  });
});
