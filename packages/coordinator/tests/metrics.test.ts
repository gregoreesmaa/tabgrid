import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DeviceCapabilities, MetricsSnapshot } from '@tabgrid/protocol';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';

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

describe('GridStore historical metrics', () => {
  let store: GridStore;

  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-12-26T13:00:00.000Z'));
    store = new GridStore(':memory:', {
      defaultLeaseMs: 10_000,
      workerOfflineMs: 60_000
    });
  });

  afterEach(() => {
    store.close();
    vi.useRealTimers();
  });

  it('returns an empty zeroed MetricsSnapshot when no executions exist', () => {
    const snap = store.getMetrics();
    expect(snap.generatedAt).toBe(Date.now());
    expect('since' in snap).toBe(false);
    expect('until' in snap).toBe(false);
    expect(snap.summary).toEqual({
      totalExecutions: 0,
      completed: 0,
      failed: 0,
      expired: 0,
      successRate: 0,
      totalComputeMs: 0,
      avgMs: 0,
      p50Ms: 0,
      p95Ms: 0,
      tasksPerMin: 0
    });
    expect(snap.devices).toEqual([]);
    expect(snap.executors).toEqual([]);
    expect(snap.timeline).toEqual([]);
    expect(snap.recent).toEqual([]);
    expect(snap.bootFailures).toEqual({ count: 0 });
  });

  it('tracks completed, failed, and expired attempts across multiple devices with exact percentiles and shareOfWorkPct', () => {
    const t0 = Date.now();

    const gpu = store.registerWorker({
      id: 'w-gpu',
      name: 'Desktop GPU',
      capabilities: makeCaps({
        webgpu: true,
        platform: 'windows',
        gpuRenderer: 'rtx-4080'
      })
    });
    const cpu = store.registerWorker({
      id: 'w-cpu',
      name: 'Laptop CPU',
      capabilities: makeCaps({
        webgpu: false,
        platform: 'macos',
        gpuRenderer: 'apple-m3'
      })
    });

    const { job: jobA } = store.createJob({
      id: 'job-a',
      name: 'Compute Wave',
      tasks: [
        { id: 't1', key: 'k1', executor: 'webgpu-compute', payload: {}, priority: 10 },
        { id: 't2', key: 'k2', executor: 'webgpu-compute', payload: {}, priority: 9 },
        { id: 't3', key: 'k3', executor: 'webgpu-compute', payload: {}, priority: 8 },
        { id: 't4', key: 'k4', executor: 'wasm-kernel', payload: {}, priority: 7, maxAttempts: 2 }
      ]
    });

    // GPU completes 3 tasks with durations 100, 200, 400 (sum = 700, avg = 700/3, p50 = 200, p95 = 380).
    const g1 = store.claimTask(gpu.id)!;
    expect(g1.task.id).toBe('t1');
    vi.advanceTimersByTime(10_000);
    store.completeTask({ workerId: gpu.id, leaseToken: g1.leaseToken, result: 1, durationMs: 100 });

    const g2 = store.claimTask(gpu.id)!;
    expect(g2.task.id).toBe('t2');
    vi.advanceTimersByTime(10_000);
    store.completeTask({ workerId: gpu.id, leaseToken: g2.leaseToken, result: 2, durationMs: 200 });

    const g3 = store.claimTask(gpu.id)!;
    expect(g3.task.id).toBe('t3');
    vi.advanceTimersByTime(10_000);
    store.completeTask({ workerId: gpu.id, leaseToken: g3.leaseToken, result: 3, durationMs: 400 });

    // CPU fails t4 once (retryable), then completes it on attempt 2 (duration 300).
    const c1 = store.claimTask(cpu.id)!;
    expect(c1.task.id).toBe('t4');
    vi.advanceTimersByTime(5_000);
    store.failTask({
      workerId: cpu.id,
      leaseToken: c1.leaseToken,
      error: 'transient',
      durationMs: 50
    });

    const c2 = store.claimTask(cpu.id)!;
    expect(c2.task.id).toBe('t4');
    vi.advanceTimersByTime(5_000);
    store.completeTask({
      workerId: cpu.id,
      leaseToken: c2.leaseToken,
      result: 4,
      durationMs: 300
    });

    // Create a second job whose lease expires on CPU.
    store.createJob({
      id: 'job-b',
      name: 'Expiry Wave',
      tasks: [{ id: 't5', key: 'k5', executor: 'js-module', payload: {}, maxAttempts: 1 }]
    });
    const c3 = store.claimTask(cpu.id)!;
    expect(c3.task.id).toBe('t5');
    vi.advanceTimersByTime(11_000);
    const reaped = store.reapExpired();
    expect(reaped.expiredTasks).toEqual(['t5']);

    // Also advance to confirm explicit since..until tasksPerMin math (60s window).
    const snap = store.getMetrics({ since: t0, until: t0 + 60_000 });

    // 4 completed + 1 failed + 1 expired = 6 total executions.
    // Completed durations: [100, 200, 300, 400].
    //   p50 = 250, p95 = 300 + (400 - 300) * 0.85 = 385, avg = 250.
    // Total compute across all attempts: 100 + 200 + 400 + 50 + 300 + 11000 = 12050.
    expect(snap.since).toBe(t0);
    expect(snap.until).toBe(t0 + 60_000);
    expect(snap.summary.totalExecutions).toBe(6);
    expect(snap.summary.completed).toBe(4);
    expect(snap.summary.failed).toBe(1);
    expect(snap.summary.expired).toBe(1);
    expect(snap.summary.successRate).toBeCloseTo(4 / 6, 6);
    expect(snap.summary.totalComputeMs).toBe(12_050);
    expect(snap.summary.avgMs).toBe(250);
    expect(snap.summary.p50Ms).toBe(250);
    expect(snap.summary.p95Ms).toBeCloseTo(385, 6);
    expect(snap.summary.tasksPerMin).toBeCloseTo(4, 6);

    // Device ordering: GPU (3 completed) before CPU (1 completed).
    expect(snap.devices).toHaveLength(2);
    const gpuDev = snap.devices[0]!;
    expect(gpuDev.workerId).toBe('w-gpu');
    expect(gpuDev.workerName).toBe('Desktop GPU');
    expect(gpuDev.platform).toBe('windows');
    expect(gpuDev.gpuRenderer).toBe('rtx-4080');
    expect(gpuDev.completed).toBe(3);
    expect(gpuDev.failed).toBe(0);
    expect(gpuDev.expired).toBe(0);
    expect(gpuDev.successRate).toBe(1);
    expect(gpuDev.totalComputeMs).toBe(700);
    expect(gpuDev.avgMs).toBeCloseTo(700 / 3, 6);
    expect(gpuDev.p50Ms).toBe(200);
    expect(gpuDev.p95Ms).toBeCloseTo(380, 6);
    expect(gpuDev.minMs).toBe(100);
    expect(gpuDev.maxMs).toBe(400);
    expect(gpuDev.tasksPerMin).toBeCloseTo(3, 6);
    expect(gpuDev.shareOfWorkPct).toBe(75);
    expect(gpuDev.firstSeenAt).toBe(t0);
    expect(gpuDev.lastActiveAt).toBe(t0 + 30_000);

    const cpuDev = snap.devices[1]!;
    expect(cpuDev.workerId).toBe('w-cpu');
    expect(cpuDev.workerName).toBe('Laptop CPU');
    expect(cpuDev.platform).toBe('macos');
    expect(cpuDev.gpuRenderer).toBe('apple-m3');
    expect(cpuDev.completed).toBe(1);
    expect(cpuDev.failed).toBe(1);
    expect(cpuDev.expired).toBe(1);
    expect(cpuDev.successRate).toBeCloseTo(1 / 3, 6);
    expect(cpuDev.totalComputeMs).toBe(11_350);
    expect(cpuDev.avgMs).toBe(300);
    expect(cpuDev.p50Ms).toBe(300);
    expect(cpuDev.p95Ms).toBe(300);
    expect(cpuDev.minMs).toBe(300);
    expect(cpuDev.maxMs).toBe(300);
    expect(cpuDev.tasksPerMin).toBeCloseTo(1, 6);
    expect(cpuDev.shareOfWorkPct).toBe(25);
    expect(cpuDev.firstSeenAt).toBe(t0 + 30_000);
    expect(cpuDev.lastActiveAt).toBe(t0 + 51_000);

    // Executor breakdown.
    expect(snap.executors).toEqual([
      {
        executor: 'webgpu-compute',
        completed: 3,
        failed: 0,
        expired: 0,
        avgMs: 700 / 3,
        p95Ms: 380,
        totalComputeMs: 700
      },
      {
        executor: 'wasm-kernel',
        completed: 1,
        failed: 1,
        expired: 0,
        avgMs: 300,
        p95Ms: 300,
        totalComputeMs: 350
      },
      {
        executor: 'js-module',
        completed: 0,
        failed: 0,
        expired: 1,
        avgMs: 0,
        p95Ms: 0,
        totalComputeMs: 11_000
      }
    ]);

    // Recent is newest-first.
    expect(snap.recent).toHaveLength(6);
    expect(snap.recent[0]!.taskId).toBe('t5');
    expect(snap.recent[0]!.status).toBe('expired');
    expect(snap.recent[0]!.error).toBe('Lease expired after maximum attempts');
    expect(snap.recent[1]!.taskId).toBe('t4');
    expect(snap.recent[1]!.status).toBe('completed');
    expect(snap.recent[1]!.attempt).toBe(2);
    expect(snap.recent[1]!.error).toBeUndefined();
    expect(snap.recent[2]!.taskId).toBe('t4');
    expect(snap.recent[2]!.status).toBe('failed');
    expect(snap.recent[2]!.attempt).toBe(1);
    expect(snap.recent[2]!.error).toBe('transient');
    expect(snap.recent[5]!.taskId).toBe('t1');

    // Verify job filter matches job-a only.
    const jobASnap = store.getMetrics({ jobId: jobA.id });
    expect(jobASnap.summary.totalExecutions).toBe(5);
    expect(jobASnap.summary.expired).toBe(0);
    expect(jobASnap.recent.every((r) => r.jobId === 'job-a')).toBe(true);
  });

  it('filters by since, until, workerId, jobId, and limit and builds timeline byWorker buckets', () => {
    const bucketStore = new GridStore(':memory:', {
      defaultLeaseMs: 120_000,
      workerOfflineMs: 120_000
    });
    try {
      const base = Date.now();
      const wA = bucketStore.registerWorker({
        id: 'w-a',
        name: 'Node A',
        capabilities: makeCaps({ platform: 'windows' })
      });
      const wB = bucketStore.registerWorker({
        id: 'w-b',
        name: 'Node B',
        capabilities: makeCaps({ platform: 'linux' })
      });

      bucketStore.createJob({
        id: 'j-1',
        name: 'Job 1',
        tasks: [
          { id: 't1', executor: 'builtin-demo', payload: {}, priority: 10 },
          { id: 't2', executor: 'builtin-demo', payload: {}, priority: 9 },
          { id: 't3', executor: 'builtin-demo', payload: {}, priority: 8 }
        ]
      });
      bucketStore.createJob({
        id: 'j-2',
        name: 'Job 2',
        tasks: [{ id: 't4', executor: 'js-module', payload: {}, priority: 1 }]
      });

      // Bucket 1 [base, base + 60_000): wA completes t1 (100ms) and wB completes t2 (200ms).
      const l1 = bucketStore.claimTask(wA.id)!;
      const l2 = bucketStore.claimTask(wB.id)!;
      vi.advanceTimersByTime(10_000);
      bucketStore.completeTask({ workerId: wA.id, leaseToken: l1.leaseToken, result: 'a1', durationMs: 100 });
      vi.advanceTimersByTime(15_000);
      bucketStore.completeTask({ workerId: wB.id, leaseToken: l2.leaseToken, result: 'b1', durationMs: 200 });

      // Bucket 2 [base + 60_000, base + 120_000): wA completes t3 (300ms) and wB completes t4 (500ms).
      const l3 = bucketStore.claimTask(wA.id)!;
      const l4 = bucketStore.claimTask(wB.id)!;
      vi.advanceTimersByTime(45_000); // now = base + 70_000
      bucketStore.completeTask({ workerId: wA.id, leaseToken: l3.leaseToken, result: 'a2', durationMs: 300 });
      vi.advanceTimersByTime(10_000); // now = base + 80_000
      bucketStore.completeTask({ workerId: wB.id, leaseToken: l4.leaseToken, result: 'b2', durationMs: 500 });

      const full = bucketStore.getMetrics({ bucketMs: 60_000, limit: 2 });
      expect(full.recent).toHaveLength(2);
      expect(full.recent.map((r) => r.taskId)).toEqual(['t4', 't3']);
      expect(full.timeline).toHaveLength(2);
      expect(full.timeline[0]).toEqual({
        bucketStart: base,
        bucketEnd: base + 60_000,
        completed: 2,
        failed: 0,
        expired: 0,
        avgDurationMs: 150,
        totalComputeMs: 300,
        byWorker: { 'w-a': 1, 'w-b': 1 }
      });
      expect(full.timeline[1]).toEqual({
        bucketStart: base + 60_000,
        bucketEnd: base + 120_000,
        completed: 2,
        failed: 0,
        expired: 0,
        avgDurationMs: 400,
        totalComputeMs: 800,
        byWorker: { 'w-a': 1, 'w-b': 1 }
      });

      // Time window filter (second bucket only).
      const secondWindow = bucketStore.getMetrics({
        since: base + 60_000,
        until: base + 120_000,
        bucketMs: 60_000
      });
      expect(secondWindow.summary.completed).toBe(2);
      expect(secondWindow.timeline).toHaveLength(1);
      expect(secondWindow.recent.map((r) => r.taskId)).toEqual(['t4', 't3']);

      // Worker filter.
      const onlyA = bucketStore.getMetrics({ workerId: 'w-a' });
      expect(onlyA.summary.totalExecutions).toBe(2);
      expect(onlyA.devices).toHaveLength(1);
      expect(onlyA.devices[0]!.workerId).toBe('w-a');
      expect(onlyA.devices[0]!.shareOfWorkPct).toBe(100);

      // Combined jobId + workerId filter.
      const job2B = bucketStore.getMetrics({ jobId: 'j-2', workerId: 'w-b' });
      expect(job2B.summary.totalExecutions).toBe(1);
      expect(job2B.recent[0]!.taskId).toBe('t4');

      // limit = 0 omits recent rows while keeping summary intact.
      const noRecent = bucketStore.getMetrics({ limit: 0 });
      expect(noRecent.summary.totalExecutions).toBe(4);
      expect(noRecent.recent).toEqual([]);
    } finally {
      bucketStore.close();
    }
  });

  it('persists task_executions across GridStore reopen on a file-backed SQLite database', () => {
    const dir = mkdtempSync(join(tmpdir(), 'tabgrid-metrics-'));
    const dbPath = join(dir, 'history.db');
    let disk1: GridStore | undefined;
    let disk2: GridStore | undefined;
    try {
      disk1 = new GridStore(dbPath, { defaultLeaseMs: 5_000, startupGraceMs: 0 });
      const w = disk1.registerWorker({
        id: 'w-persist',
        name: 'Persist Node',
        capabilities: makeCaps({ platform: 'windows', gpuRenderer: 'intel-arc' })
      });
      disk1.createJob({
        id: 'j-persist',
        name: 'Persist Job',
        tasks: [
          { id: 'tp1', executor: 'wasm-kernel', payload: {}, priority: 2 },
          { id: 'tp2', executor: 'wasm-kernel', payload: {}, priority: 1, maxAttempts: 2 }
        ]
      });
      const g1 = disk1.claimTask(w.id)!;
      vi.advanceTimersByTime(150);
      disk1.completeTask({ workerId: w.id, leaseToken: g1.leaseToken, result: 'ok' });

      const g2 = disk1.claimTask(w.id)!;
      vi.advanceTimersByTime(6_000);
      disk1.reapExpired();
      disk1.close();
      disk1 = undefined;

      // Reopen on disk and confirm historical records survived intact.
      disk2 = new GridStore(dbPath);
      const metrics = disk2.getMetrics();
      expect(metrics.summary.totalExecutions).toBe(2);
      expect(metrics.summary.completed).toBe(1);
      expect(metrics.summary.expired).toBe(1);
      expect(metrics.devices[0]?.workerName).toBe('Persist Node');
      expect(metrics.devices[0]?.platform).toBe('windows');
      expect(metrics.devices[0]?.gpuRenderer).toBe('intel-arc');
      expect(metrics.recent[0]?.taskId).toBe(g2.task.id);
      expect(metrics.recent[0]?.status).toBe('expired');
      expect(metrics.recent[0]?.error).toBe('Lease expired');
      expect(metrics.recent[1]?.taskId).toBe(g1.task.id);
      expect(metrics.recent[1]?.status).toBe('completed');
      expect(metrics.recent[1]?.durationMs).toBe(150);
      disk2.close();
      disk2 = undefined;
    } finally {
      disk1?.close();
      disk2?.close();
      rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
    }
  });
});

describe('GET /api/metrics HTTP endpoint', () => {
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

  it('serves filtered MetricsSnapshot JSON and rejects invalid numeric query params', async () => {
    const w1 = store.registerWorker({
      id: 'w-http-1',
      name: 'HTTP GPU',
      capabilities: makeCaps({ webgpu: true, platform: 'windows', gpuRenderer: 'rtx' })
    });
    const w2 = store.registerWorker({
      id: 'w-http-2',
      name: 'HTTP CPU',
      capabilities: makeCaps({ platform: 'linux' })
    });

    store.createJob({
      id: 'job-http-1',
      name: 'HTTP Job 1',
      tasks: [
        { id: 'th1', executor: 'webgpu-compute', payload: {}, priority: 10 },
        { id: 'th2', executor: 'js-module', payload: {}, priority: 5 }
      ]
    });

    const l1 = store.claimTask(w1.id)!;
    store.completeTask({ workerId: w1.id, leaseToken: l1.leaseToken, result: 1, durationMs: 120 });

    const l2 = store.claimTask(w2.id)!;
    store.failTask({
      workerId: w2.id,
      leaseToken: l2.leaseToken,
      error: 'boom',
      retryable: false,
      durationMs: 40
    });

    const allRes = await fetch(`${baseUrl}/api/metrics`);
    expect(allRes.status).toBe(200);
    const all = (await allRes.json()) as MetricsSnapshot;
    expect(all.summary.totalExecutions).toBe(2);
    expect(all.summary.completed).toBe(1);
    expect(all.summary.failed).toBe(1);
    expect(all.devices).toHaveLength(2);
    expect(all.recent).toHaveLength(2);

    const now = Date.now();
    const filteredRes = await fetch(
      `${baseUrl}/api/metrics?since=${now - 60_000}&until=${now + 60_000}&workerId=w-http-1&jobId=job-http-1&bucketMs=30000&limit=1`
    );
    expect(filteredRes.status).toBe(200);
    const filtered = (await filteredRes.json()) as MetricsSnapshot;
    expect(filtered.summary.totalExecutions).toBe(1);
    expect(filtered.summary.completed).toBe(1);
    expect(filtered.devices[0]?.workerId).toBe('w-http-1');
    expect(filtered.recent).toHaveLength(1);
    expect(filtered.timeline[0]?.bucketEnd - filtered.timeline[0]?.bucketStart).toBe(30_000);

    const badSince = await fetch(`${baseUrl}/api/metrics?since=not-a-number`);
    expect(badSince.status).toBe(400);

    const badBucket = await fetch(`${baseUrl}/api/metrics?bucketMs=0`);
    expect(badBucket.status).toBe(400);

    const badLimit = await fetch(`${baseUrl}/api/metrics?limit=-3`);
    expect(badLimit.status).toBe(400);
  });

  it('ingests boot_failure diagnostics, filters by category, and aggregates bootFailures on GET /api/metrics', async () => {
    const baseTs = Date.now();
    const olderBoot = await fetch(`${baseUrl}/api/diagnostics`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source: 'ui',
        level: 'error',
        category: 'boot_failure',
        message: 'Old UI boot failure',
        timestamp: baseTs - 120_000,
        context: { buildVersion: '0.1.0-1111111111111111' }
      })
    });
    expect(olderBoot.status).toBe(201);

    const recentBoot = await fetch(`${baseUrl}/api/diagnostics`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source: 'ui',
        level: 'error',
        category: 'boot_failure',
        message: 'Recent UI boot failure',
        timestamp: baseTs - 10_000,
        workerId: 'w-boot-1',
        context: { buildVersion: '0.1.0-abcdef0123456789' }
      })
    });
    expect(recentBoot.status).toBe(201);

    const otherDiag = await fetch(`${baseUrl}/api/diagnostics`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source: 'ui',
        level: 'error',
        category: 'render_crash',
        message: 'Unrelated crash',
        timestamp: baseTs - 5_000
      })
    });
    expect(otherDiag.status).toBe(201);

    const diagRes = await fetch(`${baseUrl}/api/diagnostics?category=boot_failure`);
    expect(diagRes.status).toBe(200);
    const diagBody = (await diagRes.json()) as {
      events: Array<{ category: string; message: string; context?: { buildVersion?: string } }>;
    };
    expect(diagBody.events).toHaveLength(2);
    expect(diagBody.events.every((e) => e.category === 'boot_failure')).toBe(true);
    expect(diagBody.events[0]?.message).toBe('Recent UI boot failure');

    const fullMetrics = (await (await fetch(`${baseUrl}/api/metrics`)).json()) as MetricsSnapshot;
    expect(fullMetrics.bootFailures).toEqual({
      count: 2,
      lastFailureAt: baseTs - 10_000,
      lastBuildVersion: '0.1.0-abcdef0123456789'
    });

    const windowedMetrics = (await (
      await fetch(`${baseUrl}/api/metrics?since=${baseTs - 30_000}`)
    ).json()) as MetricsSnapshot;
    expect(windowedMetrics.bootFailures).toEqual({
      count: 1,
      lastFailureAt: baseTs - 10_000,
      lastBuildVersion: '0.1.0-abcdef0123456789'
    });

    const emptyWindow = (await (
      await fetch(`${baseUrl}/api/metrics?since=${baseTs + 10_000}`)
    ).json()) as MetricsSnapshot;
    expect(emptyWindow.bootFailures).toEqual({ count: 0 });
  });
});
