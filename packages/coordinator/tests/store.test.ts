import { existsSync, mkdtempSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  DeviceCapabilities,
  GridEvent,
  RunnerPerformanceTelemetry,
  TaskGoalTelemetry
} from '@tabgrid/protocol';
import { initSchema, openDatabase } from '../src/db.js';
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

describe('GridStore', () => {
  let events: GridEvent[];
  let store: GridStore;

  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-12-26T13:00:00.000Z'));
    events = [];
    store = new GridStore(':memory:', {
      defaultLeaseMs: 10_000,
      workerOfflineMs: 25_000,
      onEvent: (event) => events.push(event)
    });
  });

  afterEach(() => {
    store.close();
    store.close(); // Idempotent double-close.
    vi.useRealTimers();
  });

  it('persists state across reopen on a file-backed SQLite database', () => {
    const dir = mkdtempSync(join(tmpdir(), 'tabgrid-store-'));
    const dbPath = join(dir, 'nested', 'grid.db');
    try {
      const fileStore = new GridStore(dbPath);
      const worker = fileStore.registerWorker({
        id: 'w-disk',
        name: 'Disk Tab',
        capabilities: makeCaps({ webgpu: true, gpuGflops: 500 })
      });
      const { job } = fileStore.createJob({
        id: 'j-disk',
        name: 'Persistent Job',
        tasks: [{ id: 't-disk', executor: 'builtin-demo', payload: { n: 42 } }]
      });
      fileStore.close();

      const reopened = new GridStore(dbPath);
      expect(reopened.getWorker(worker.id)?.name).toBe('Disk Tab');
      expect(reopened.getJob(job.id)?.name).toBe('Persistent Job');
      expect(reopened.getTask('t-disk')?.payload).toEqual({ n: 42 });
      reopened.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 15_000);

  it('creates jobs with merged default requirements, assets, and priorities', () => {
    const { job, tasks } = store.createJob({
      name: 'Matrix Batch',
      description: 'Tiled compute test',
      metadata: { source: 'unit-test' },
      priority: 5,
      defaultRequirements: { wasmSimd: true, minCores: 4, tags: ['Cluster', 'Fast'] },
      defaultAssets: [
        { id: 'kernel', url: '/assets/kernel.wasm', sha256: 'aaa' },
        { id: 'weights', url: '/assets/weights.bin', sha256: 'bbb' }
      ],
      tasks: [
        {
          key: 'shard-a',
          executor: 'wasm-kernel',
          entrypoint: 'run',
          payload: { shard: 0 },
          requirements: { minCores: 8, tags: ['fast', 'eu-north'] },
          assets: [{ id: 'weights', url: '/assets/weights-v2.bin', sha256: 'ccc' }],
          maxAttempts: 2,
          timeoutMs: 8_000
        },
        {
          executor: 'builtin-demo',
          payload: { shard: 1 },
          priority: 10
        }
      ]
    });

    expect(job.status).toBe('pending');
    expect(job.totalTasks).toBe(2);
    expect(job.pendingTasks).toBe(2);
    expect(job.description).toBe('Tiled compute test');
    expect(job.metadata).toEqual({ source: 'unit-test' });
    expect(events[0]?.type).toBe('job.created');

    expect(tasks).toHaveLength(2);
    expect(tasks[0]?.key).toBe('shard-a');
    expect(tasks[0]?.priority).toBe(5);
    expect(tasks[0]?.maxAttempts).toBe(2);
    expect(tasks[0]?.timeoutMs).toBe(8_000);
    expect(tasks[0]?.requirements).toEqual({
      wasmSimd: true,
      minCores: 8,
      tags: ['fast', 'eu-north', 'Cluster']
    });
    expect(tasks[0]?.assets).toEqual([
      { id: 'kernel', url: '/assets/kernel.wasm', sha256: 'aaa' },
      { id: 'weights', url: '/assets/weights-v2.bin', sha256: 'ccc' }
    ]);

    expect(tasks[1]?.key).toBe('task-1');
    expect(tasks[1]?.priority).toBe(10);
    expect(store.listJobs().map((j) => j.id)).toEqual([job.id]);
    expect(store.listJobTasks(job.id).map((t) => t.id)).toEqual([tasks[0]!.id, tasks[1]!.id]);
    expect(store.getJob('missing')).toBeNull();
    expect(store.getTask('missing')).toBeNull();
  });

  it('routes claimTask by priority and capability matching (WebGPU, CPU-only, NPU, minGpuGflops)', () => {
    const cpuWorker = store.registerWorker({
      id: 'w-cpu',
      capabilities: makeCaps({ webgpu: false, npu: false, cores: 8 })
    });
    const weakGpuWorker = store.registerWorker({
      id: 'w-gpu-weak',
      capabilities: makeCaps({
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 512 * 1024 * 1024,
        gpuGflops: 400
      })
    });
    const strongGpuWorker = store.registerWorker({
      id: 'w-gpu-strong',
      capabilities: makeCaps({
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 2 * 1024 * 1024 * 1024,
        gpuGflops: 2_500
      })
    });
    const npuWorker = store.registerWorker({
      id: 'w-npu',
      capabilities: makeCaps({
        webgpu: false,
        npu: true,
        npuBackend: 'webnn-npu'
      })
    });

    store.createJob({
      name: 'Mixed Capabilities',
      tasks: [
        {
          id: 't-cpu-low',
          executor: 'js-module',
          payload: { kind: 'cpu' },
          priority: 1
        },
        {
          id: 't-gpu-heavy',
          executor: 'webgpu-compute',
          payload: { kind: 'gpu-heavy' },
          requirements: { webgpu: true, minGpuGflops: 1_500 },
          priority: 5
        },
        {
          id: 't-gpu-light',
          executor: 'webgpu-compute',
          payload: { kind: 'gpu-light' },
          requirements: { webgpu: true },
          priority: 5
        },
        {
          id: 't-npu',
          executor: 'js-module',
          payload: { kind: 'npu' },
          requirements: { npu: true },
          priority: 5
        }
      ]
    });

    // CPU worker skips priority-5 GPU/NPU tasks and gets the CPU task.
    const cpuGrant = store.claimTask(cpuWorker.id);
    expect(cpuGrant?.task.id).toBe('t-cpu-low');
    expect(cpuGrant?.leaseToken).toMatch(/^lse_/);
    expect(cpuGrant?.leaseExpiresAt).toBe(Date.now() + 10_000);
    expect(cpuGrant?.heartbeatIntervalMs).toBe(3_333);
    expect(store.getWorker(cpuWorker.id)?.status).toBe('busy');
    expect(events.some((e) => e.type === 'task.leased' && e.data.taskId === 't-cpu-low')).toBe(true);

    // Busy worker cannot claim an overlapping second task.
    expect(store.claimTask(cpuWorker.id)).toBeNull();

    // Weak GPU worker cannot claim minGpuGflops=1500, so it takes t-gpu-light.
    const weakGrant = store.claimTask(weakGpuWorker.id);
    expect(weakGrant?.task.id).toBe('t-gpu-light');

    // Strong GPU worker satisfies minGpuGflops=1500 and claims t-gpu-heavy.
    const strongGrant = store.claimTask(strongGpuWorker.id);
    expect(strongGrant?.task.id).toBe('t-gpu-heavy');

    // NPU worker claims t-npu.
    const npuGrant = store.claimTask(npuWorker.id);
    expect(npuGrant?.task.id).toBe('t-npu');

    // No pending tasks left.
    expect(store.claimTask('nonexistent')).toBeNull();
  });

  it('prefers matching capability-specific tasks over generic tasks at the same priority', () => {
    const gpuWorker = store.registerWorker({
      id: 'w-gpu',
      capabilities: makeCaps({ webgpu: true, shaderF16: true, maxBufferSize: 1024 * 1024 * 1024 })
    });
    store.createJob({
      name: 'Fit Tie-Break',
      tasks: [
        { id: 't-generic', executor: 'js-module', payload: {}, priority: 0 },
        {
          id: 't-gpu',
          executor: 'webgpu-compute',
          payload: {},
          requirements: { webgpu: true },
          priority: 0
        }
      ]
    });

    const grant = store.claimTask(gpuWorker.id);
    expect(grant?.task.id).toBe('t-gpu');
  });

  it('extends leases and updates progress on heartbeatWorker', () => {
    const worker = store.registerWorker({
      id: 'w-hb',
      capabilities: makeCaps(),
      userAgent: 'TabGridTest/1.0'
    });
    store.createJob({
      name: 'Heartbeat Job',
      tasks: [{ id: 't-hb', executor: 'builtin-demo', payload: {} }]
    });

    const grant = store.claimTask(worker.id)!;
    const initialExpiry = grant.leaseExpiresAt;

    vi.advanceTimersByTime(6_000);
    const hb = store.heartbeatWorker(worker.id, {
      leaseToken: grant.leaseToken,
      progress: 0.42,
      progressMessage: 'halfway',
      capabilities: makeCaps({ cores: 16 })
    });

    expect(hb).not.toBeNull();
    expect(hb!.leaseExpiresAt).toBe(initialExpiry + 6_000);
    expect(hb!.worker.status).toBe('busy');
    expect(hb!.worker.capabilities.cores).toBe(16);
    expect(hb!.worker.userAgent).toBe('TabGridTest/1.0');

    const task = store.getTask('t-hb')!;
    expect(task.progress).toBe(0.42);
    expect(task.progressMessage).toBe('halfway');
    expect(task.leaseExpiresAt).toBe(initialExpiry + 6_000);
    expect(
      events.some(
        (e) =>
          e.type === 'task.progress' &&
          e.data.taskId === 't-hb' &&
          e.data.progress === 0.42 &&
          e.data.message === 'halfway'
      )
    ).toBe(true);

    // Heartbeat for unknown worker returns null.
    expect(store.heartbeatWorker('unknown')).toBeNull();

    // Reconnecting an existing busy worker preserves stats and active lease.
    const reRegistered = store.registerWorker({
      id: 'w-hb',
      name: 'Renamed',
      capabilities: makeCaps({ cores: 32 })
    });
    expect(reRegistered.status).toBe('busy');
    expect(reRegistered.activeTaskId).toBe('t-hb');
    expect(reRegistered.name).toBe('Renamed');
  });

  it('completes tasks, validates lease tokens, and marks job completed via job.updated', () => {
    const worker = store.registerWorker({ id: 'w-done', capabilities: makeCaps() });
    const { job } = store.createJob({
      name: 'Complete Flow',
      tasks: [{ id: 't-done', executor: 'builtin-demo', payload: { x: 2 } }]
    });
    const grant = store.claimTask(worker.id)!;

    // Invalid lease token or worker ID is rejected.
    expect(
      store.completeTask({ workerId: worker.id, leaseToken: 'bad', result: { y: 4 } })
    ).toBeNull();
    expect(
      store.completeTask({ workerId: 'other', leaseToken: grant.leaseToken, result: { y: 4 } })
    ).toBeNull();

    vi.advanceTimersByTime(123);
    const done = store.completeTask({
      workerId: worker.id,
      leaseToken: grant.leaseToken,
      result: { y: 4 }
    });

    expect(done).not.toBeNull();
    expect(done!.status).toBe('completed');
    expect(done!.progress).toBe(1);
    expect(done!.result).toEqual({ y: 4 });
    expect(done!.durationMs).toBe(123);
    expect(done!.leaseToken).toBeUndefined();

    const updatedWorker = store.getWorker(worker.id)!;
    expect(updatedWorker.status).toBe('online');
    expect(updatedWorker.completedTasks).toBe(1);
    expect(updatedWorker.activeTaskId).toBeUndefined();

    const updatedJob = store.getJob(job.id)!;
    expect(updatedJob.status).toBe('completed');
    expect(updatedJob.completedTasks).toBe(1);
    expect(updatedJob.pendingTasks).toBe(0);
    expect(updatedJob.leasedTasks).toBe(0);
    expect(updatedJob.finishedAt).toBe(Date.now());

    expect(events.some((e) => e.type === 'task.completed' && e.data.taskId === 't-done')).toBe(
      true
    );
    expect(
      events.some(
        (e) =>
          e.type === 'job.updated' &&
          e.data.id === job.id &&
          e.data.status === 'completed'
      )
    ).toBe(true);
  });

  it('handles retryable vs non-retryable and exhausted failures accurately', () => {
    const worker = store.registerWorker({ id: 'w-fail', capabilities: makeCaps() });
    const { job } = store.createJob({
      name: 'Failure Flow',
      tasks: [
        { id: 't-retry', executor: 'js-module', payload: {}, maxAttempts: 2 },
        { id: 't-fatal', executor: 'js-module', payload: {}, maxAttempts: 3 }
      ]
    });

    // Reject bad lease.
    expect(
      store.failTask({ workerId: worker.id, leaseToken: 'wrong', error: 'nope' })
    ).toBeNull();

    // First attempt of t-retry fails retryably -> requeued to pending.
    const g1 = store.claimTask(worker.id)!;
    expect(g1.task.id).toBe('t-retry');
    const r1 = store.failTask({
      workerId: worker.id,
      leaseToken: g1.leaseToken,
      error: 'transient glitch'
    })!;
    expect(r1.status).toBe('pending');
    expect(r1.attempts).toBe(1);
    expect(r1.error).toBe('transient glitch');
    expect(store.getWorker(worker.id)?.status).toBe('online');
    expect(store.getWorker(worker.id)?.failedTasks).toBe(1);

    // Second attempt fails -> attempts === maxAttempts -> permanently failed.
    const g2 = store.claimTask(worker.id)!;
    expect(g2.task.id).toBe('t-retry');
    const r2 = store.failTask({
      workerId: worker.id,
      leaseToken: g2.leaseToken,
      error: 'second failure',
      durationMs: 50
    })!;
    expect(r2.status).toBe('failed');
    expect(r2.attempts).toBe(2);
    expect(r2.durationMs).toBe(50);

    // Non-retryable failure skips remaining attempts.
    const g3 = store.claimTask(worker.id)!;
    expect(g3.task.id).toBe('t-fatal');
    const r3 = store.failTask({
      workerId: worker.id,
      leaseToken: g3.leaseToken,
      error: 'bad input',
      retryable: false
    })!;
    expect(r3.status).toBe('failed');
    expect(r3.attempts).toBe(1);

    const updatedJob = store.getJob(job.id)!;
    expect(updatedJob.status).toBe('failed');
    expect(updatedJob.failedTasks).toBe(2);
    expect(updatedJob.pendingTasks).toBe(0);
    expect(
      events.some(
        (e) =>
          e.type === 'task.requeued' &&
          e.data.taskId === 't-retry' &&
          e.data.reason === 'transient glitch'
      )
    ).toBe(true);
    expect(
      events.some(
        (e) =>
          e.type === 'task.failed' &&
          e.data.taskId === 't-fatal' &&
          e.data.requeued === false
      )
    ).toBe(true);
  });

  it('reaps expired leases (requeue vs fail) and marks stale workers offline', () => {
    const workerA = store.registerWorker({ id: 'w-a', capabilities: makeCaps() });
    const workerB = store.registerWorker({ id: 'w-b', capabilities: makeCaps() });

    const { job } = store.createJob({
      name: 'Expiry Flow',
      tasks: [
        { id: 't-requeue', executor: 'builtin-demo', payload: {}, maxAttempts: 2 },
        { id: 't-expire-fail', executor: 'builtin-demo', payload: {}, maxAttempts: 1 }
      ]
    });

    const gA = store.claimTask(workerA.id)!;
    const gB = store.claimTask(workerB.id)!;
    expect(gA.task.id).toBe('t-requeue');
    expect(gB.task.id).toBe('t-expire-fail');

    // Advance past lease TTL (10s) but before offline timeout (25s).
    vi.advanceTimersByTime(11_000);
    const firstReap = store.reapExpired();
    expect(firstReap.expiredTasks.sort()).toEqual(['t-expire-fail', 't-requeue']);
    expect(firstReap.offlineWorkers).toEqual([]);

    expect(store.getTask('t-requeue')?.status).toBe('pending');
    expect(store.getTask('t-expire-fail')?.status).toBe('failed');
    expect(store.getWorker(workerA.id)?.status).toBe('online');
    expect(store.getWorker(workerB.id)?.status).toBe('online');
    expect(store.getWorker(workerB.id)?.failedTasks).toBe(1);

    // Late submission using expired lease token is rejected.
    expect(
      store.completeTask({ workerId: workerA.id, leaseToken: gA.leaseToken, result: 1 })
    ).toBeNull();

    // Advance past workerOfflineMs (25s total without heartbeat from workerA/workerB).
    vi.advanceTimersByTime(15_000);
    const secondReap = store.reapExpired();
    expect(secondReap.expiredTasks).toEqual([]);
    expect(secondReap.offlineWorkers.sort()).toEqual(['w-a', 'w-b']);
    expect(store.getWorker(workerA.id)?.status).toBe('offline');
    expect(store.claimTask(workerA.id)).toBeNull();
    expect(store.getJob(job.id)?.status).toBe('running');
  });

  it('requeues leased task when setWorkerOffline is called and cancels active jobs cleanly', () => {
    const worker = store.registerWorker({ id: 'w-off', capabilities: makeCaps() });
    const { job: job1 } = store.createJob({
      name: 'Offline Test',
      tasks: [{ id: 't-off', executor: 'builtin-demo', payload: {} }]
    });

    store.claimTask(worker.id);
    const off = store.setWorkerOffline(worker.id)!;
    expect(off.status).toBe('offline');
    expect(store.getTask('t-off')?.status).toBe('pending');
    expect(store.setWorkerOffline('missing')).toBeNull();

    // Bring worker back online via heartbeat and claim a task from job2, then cancel job2.
    const back = store.heartbeatWorker(worker.id)!;
    expect(back.worker.status).toBe('online');

    const { job: job2 } = store.createJob({
      name: 'Cancel Test',
      tasks: [
        { id: 't-c1', executor: 'builtin-demo', payload: {}, priority: 10 },
        { id: 't-c2', executor: 'builtin-demo', payload: {}, priority: 5 }
      ]
    });
    store.claimTask(worker.id);

    const cancelled = store.cancelJob(job2.id)!;
    expect(cancelled.status).toBe('cancelled');
    expect(cancelled.cancelledTasks).toBe(2);
    expect(cancelled.pendingTasks).toBe(0);
    expect(cancelled.leasedTasks).toBe(0);
    expect(cancelled.finishedAt).toBe(Date.now());
    expect(store.getWorker(worker.id)?.status).toBe('online');
    expect(store.getWorker(worker.id)?.activeTaskId).toBeUndefined();
    expect(store.getTask('t-c1')?.status).toBe('cancelled');
    expect(store.getTask('t-c2')?.status).toBe('cancelled');

    // Cancelling again is idempotent; cancelling unknown job returns null.
    expect(store.cancelJob(job2.id)?.status).toBe('cancelled');
    expect(store.cancelJob('missing')).toBeNull();
    expect(store.getJob(job1.id)?.status).toBe('pending');
  });

  it('builds accurate ClusterSnapshot statistics', () => {
    const w1 = store.registerWorker({ id: 'w-1', capabilities: makeCaps() });
    store.registerWorker({ id: 'w-2', capabilities: makeCaps() });
    const w3 = store.registerWorker({ id: 'w-3', capabilities: makeCaps() });
    store.setWorkerOffline(w3.id);

    const { job: jDone } = store.createJob({
      name: 'Done Job',
      tasks: [{ id: 't-1', executor: 'builtin-demo', payload: {}, priority: 10 }]
    });
    const g1 = store.claimTask(w1.id)!;
    store.completeTask({ workerId: w1.id, leaseToken: g1.leaseToken, result: null });

    store.createJob({
      name: 'Active Job',
      tasks: [
        { id: 't-2', executor: 'builtin-demo', payload: {} },
        { id: 't-3', executor: 'builtin-demo', payload: {} }
      ]
    });
    store.claimTask(w1.id);

    const snapshot = store.getSnapshot();
    expect(snapshot.timestamp).toBe(Date.now());
    expect(snapshot.stats).toEqual({
      onlineWorkers: 1,
      busyWorkers: 1,
      totalJobs: 2,
      activeJobs: 1,
      pendingTasks: 1,
      leasedTasks: 1,
      completedTasks: 1,
      failedTasks: 0,
      cancelledTasks: 0
    });
    expect(snapshot.workers).toHaveLength(3);
    expect(snapshot.jobs).toHaveLength(2);
    expect(snapshot.jobs.find((j) => j.id === jDone.id)?.status).toBe('completed');
    expect(snapshot.recentTasks.map((t) => t.id)).toContain('t-1');
    expect(snapshot.recentTasks.find((t) => t.id === 't-1')?.result).toBeNull();
  });

  it('supports multi-lane concurrent leases without clobbering activeTaskId on heartbeat or completion', () => {
    const worker = store.registerWorker({ id: 'w-multi', capabilities: makeCaps() });
    store.createJob({
      name: 'Multi-Lane Job',
      tasks: [
        { id: 't-m1', executor: 'builtin-demo', payload: {}, priority: 10 },
        { id: 't-m2', executor: 'builtin-demo', payload: {}, priority: 5 }
      ]
    });

    const g1 = store.claimTask(worker.id)!;
    expect(g1.task.id).toBe('t-m1');
    // Default single-lane claim still rejects a busy worker.
    expect(store.claimTask(worker.id)).toBeNull();

    // Concurrent claim grants the second task while preserving activeTaskId on lane 1.
    const g2 = store.claimTask(worker.id, { allowConcurrent: true })!;
    expect(g2.task.id).toBe('t-m2');
    expect(store.getWorker(worker.id)?.activeTaskId).toBe('t-m1');
    expect(store.getWorker(worker.id)?.activeLeaseToken).toBe(g1.leaseToken);

    vi.advanceTimersByTime(4_000);
    const hb2 = store.heartbeatWorker(worker.id, {
      leaseToken: g2.leaseToken,
      progress: 0.75,
      progressMessage: 'lane 2 progressing'
    })!;
    expect(hb2.leaseExpiresAt).toBe(g2.leaseExpiresAt + 4_000);
    expect(hb2.taskId).toBe('t-m2');
    expect(hb2.worker.status).toBe('busy');
    expect(hb2.worker.activeTaskId).toBe('t-m1');
    expect(store.getTask('t-m2')?.leaseExpiresAt).toBe(g2.leaseExpiresAt + 4_000);
    expect(store.getTask('t-m1')?.leaseExpiresAt).toBe(g1.leaseExpiresAt);

    // Stale/unknown leaseToken heartbeat does not wipe the live active lease.
    const hbStale = store.heartbeatWorker(worker.id, { leaseToken: 'lse_stale' })!;
    expect(hbStale.leaseExpiresAt).toBeUndefined();
    expect(hbStale.worker.status).toBe('busy');
    expect(hbStale.worker.activeTaskId).toBe('t-m1');

    // Completing lane 1 keeps the worker busy and promotes lane 2 as active.
    store.completeTask({ workerId: worker.id, leaseToken: g1.leaseToken, result: 1 });
    const afterFirst = store.getWorker(worker.id)!;
    expect(afterFirst.status).toBe('busy');
    expect(afterFirst.activeTaskId).toBe('t-m2');
    expect(afterFirst.activeLeaseToken).toBe(g2.leaseToken);

    // Completing lane 2 returns the worker to online.
    store.completeTask({ workerId: worker.id, leaseToken: g2.leaseToken, result: 2 });
    const afterSecond = store.getWorker(worker.id)!;
    expect(afterSecond.status).toBe('online');
    expect(afterSecond.activeTaskId).toBeUndefined();
  });

  it('saves monotonic checkpoints, validates leases, updates goal/lease, and preserves checkpoints on requeue', () => {
    const worker = store.registerWorker({ id: 'w-ckpt', capabilities: makeCaps() });
    store.createJob({
      name: 'Checkpoint Job',
      tasks: [
        { id: 't-ckpt', executor: 'js-module', payload: { total: 100 }, maxAttempts: 4 },
        { id: 't-no-goal', executor: 'js-module', payload: {}, maxAttempts: 2 }
      ]
    });

    const g1 = store.claimTask(worker.id)!;
    expect(g1.task.id).toBe('t-ckpt');
    expect(g1.task.resumedFromCheckpoint).toBeUndefined();
    expect(g1.task.checkpoint).toBeUndefined();

    // Reject bad worker, token, taskId, or non-finite seq.
    expect(
      store.saveCheckpoint('t-ckpt', {
        workerId: 'wrong-worker',
        leaseToken: g1.leaseToken,
        seq: 1,
        progress: 0.25,
        state: { step: 25 }
      })
    ).toBeNull();
    expect(
      store.saveCheckpoint('t-ckpt', {
        workerId: worker.id,
        leaseToken: 'lse_bad',
        seq: 1,
        progress: 0.25,
        state: { step: 25 }
      })
    ).toBeNull();
    expect(
      store.saveCheckpoint('t-no-goal', {
        workerId: worker.id,
        leaseToken: g1.leaseToken,
        seq: 1,
        progress: 0.25,
        state: { step: 25 }
      })
    ).toBeNull();
    expect(
      store.saveCheckpoint('t-ckpt', {
        workerId: worker.id,
        leaseToken: g1.leaseToken,
        seq: Number.NaN,
        progress: 0.25,
        state: { step: 25 }
      })
    ).toBeNull();

    // Seed richer goal fields via heartbeat first so checkpoint merging can be verified.
    store.heartbeatWorker(worker.id, {
      leaseToken: g1.leaseToken,
      goal: {
        progress: 0.1,
        unitsDone: 10,
        unitsTotal: 100,
        unitLabel: 'shards',
        unitsPerSec: 4,
        etaMs: 22_500,
        stage: 'init'
      }
    });

    vi.advanceTimersByTime(5_000);
    const saved1 = store.saveCheckpoint('t-ckpt', {
      workerId: worker.id,
      leaseToken: g1.leaseToken,
      seq: 1,
      progress: 0.35,
      state: { cursor: 35, acc: [1, 2, 3] },
      unitsDone: 35,
      unitsTotal: 100,
      stage: 'map',
      message: 'saved shard 35'
    })!;

    expect(saved1.checkpoint).toEqual({
      taskId: 't-ckpt',
      jobId: g1.task.jobId,
      seq: 1,
      progress: 0.35,
      state: { cursor: 35, acc: [1, 2, 3] },
      unitsDone: 35,
      unitsTotal: 100,
      stage: 'map',
      message: 'saved shard 35',
      savedAt: Date.now(),
      workerId: worker.id
    });
    expect(saved1.leaseExpiresAt).toBe(g1.leaseExpiresAt + 5_000);
    expect(saved1.task.progress).toBe(0.35);
    expect(saved1.task.progressMessage).toBe('saved shard 35');
    expect(saved1.task.checkpoint).toEqual(saved1.checkpoint);
    expect(saved1.task.goal).toEqual({
      progress: 0.35,
      unitsDone: 35,
      unitsTotal: 100,
      unitLabel: 'shards',
      unitsPerSec: 4,
      etaMs: 22_500,
      stage: 'map',
      message: 'saved shard 35'
    });
    expect(
      events.some(
        (e) =>
          e.type === 'task.checkpointed' &&
          e.data.taskId === 't-ckpt' &&
          e.data.seq === 1 &&
          e.data.progress === 0.35 &&
          e.data.unitsDone === 35 &&
          e.data.unitsTotal === 100 &&
          e.data.stage === 'map'
      )
    ).toBe(true);

    // Reject duplicate and stale sequence numbers.
    expect(
      store.saveCheckpoint('t-ckpt', {
        workerId: worker.id,
        leaseToken: g1.leaseToken,
        seq: 1,
        progress: 0.4,
        state: { cursor: 40 }
      })
    ).toBeNull();
    expect(
      store.saveCheckpoint('t-ckpt', {
        workerId: worker.id,
        leaseToken: g1.leaseToken,
        seq: 0,
        progress: 0.1,
        state: { cursor: 10 }
      })
    ).toBeNull();

    // Monotonic higher seq succeeds; omitted goal fields do not wipe existing goal fields.
    vi.advanceTimersByTime(1_000);
    const saved2 = store.saveCheckpoint('t-ckpt', {
      workerId: worker.id,
      leaseToken: g1.leaseToken,
      seq: 2,
      progress: 0.5,
      state: { cursor: 50 }
    })!;
    expect(saved2.checkpoint.seq).toBe(2);
    expect(saved2.task.progress).toBe(0.5);
    expect(saved2.task.checkpoint?.state).toEqual({ cursor: 50 });
    expect(saved2.task.goal?.unitsDone).toBe(35);

    // 1) failTask (requeue) preserves checkpoint and progress.
    const failedRequeue = store.failTask({
      workerId: worker.id,
      leaseToken: g1.leaseToken,
      error: 'transient failure',
      retryable: true
    })!;
    expect(failedRequeue.status).toBe('pending');
    expect(failedRequeue.progress).toBe(0.5);
    expect(failedRequeue.checkpoint?.seq).toBe(2);
    expect(failedRequeue.checkpoint?.state).toEqual({ cursor: 50 });

    // 2) setWorkerOffline (requeue) preserves checkpoint and progress.
    const g2 = store.claimTask(worker.id, { preferredTaskId: 't-ckpt' })!;
    expect(g2.task.resumedFromCheckpoint).toBe(true);
    expect(g2.task.checkpoint?.seq).toBe(2);
    expect(g2.task.progress).toBe(0.5);
    store.saveCheckpoint('t-ckpt', {
      workerId: worker.id,
      leaseToken: g2.leaseToken,
      seq: 3,
      progress: 0.7,
      state: { cursor: 70 },
      stage: 'reduce'
    });
    store.setWorkerOffline(worker.id);
    const afterOffline = store.getTask('t-ckpt')!;
    expect(afterOffline.status).toBe('pending');
    expect(afterOffline.progress).toBe(0.7);
    expect(afterOffline.checkpoint?.seq).toBe(3);
    expect(afterOffline.checkpoint?.state).toEqual({ cursor: 70 });

    // 3) reapExpired (requeue) preserves checkpoint and progress.
    store.heartbeatWorker(worker.id);
    const g3 = store.claimTask(worker.id, { preferredTaskId: 't-ckpt' })!;
    vi.advanceTimersByTime(11_000);
    const reaped = store.reapExpired();
    expect(reaped.expiredTasks).toEqual(['t-ckpt']);
    const afterExpire = store.getTask('t-ckpt')!;
    expect(afterExpire.status).toBe('pending');
    expect(afterExpire.progress).toBe(0.7);
    expect(afterExpire.checkpoint?.seq).toBe(3);
    expect(afterExpire.checkpoint?.state).toEqual({ cursor: 70 });

    // Late checkpoint with expired lease token is rejected.
    expect(
      store.saveCheckpoint('t-ckpt', {
        workerId: worker.id,
        leaseToken: g3.leaseToken,
        seq: 4,
        progress: 0.8,
        state: { cursor: 80 }
      })
    ).toBeNull();

    // Checkpoint without goal fields on a task with no prior goal leaves goal undefined.
    const gNoGoal = store.claimTask(worker.id, { preferredTaskId: 't-no-goal' })!;
    const noGoalSaved = store.saveCheckpoint('t-no-goal', {
      workerId: worker.id,
      leaseToken: gNoGoal.leaseToken,
      seq: 1,
      progress: 0.2,
      state: { ok: true }
    })!;
    expect(noGoalSaved.task.goal).toBeUndefined();
    expect(noGoalSaved.task.checkpoint?.state).toEqual({ ok: true });
  });

  it('resumes preferredTaskId when pending and compatible, and falls back gracefully otherwise', () => {
    const cpuA = store.registerWorker({
      id: 'w-cpu-a',
      capabilities: makeCaps({ webgpu: false })
    });
    const cpuB = store.registerWorker({
      id: 'w-cpu-b',
      capabilities: makeCaps({ webgpu: false })
    });

    store.createJob({
      name: 'Preferred Resume Job',
      tasks: [
        { id: 't-high', executor: 'js-module', payload: {}, priority: 100 },
        { id: 't-low-ckpt', executor: 'js-module', payload: {}, priority: 1, maxAttempts: 3 },
        {
          id: 't-gpu-only',
          executor: 'webgpu-compute',
          payload: {},
          requirements: { webgpu: true },
          priority: 50
        }
      ]
    });

    // Claim t-low-ckpt first via preferredTaskId (beating higher-priority t-high), save checkpoint, and requeue.
    const initial = store.claimTask(cpuA.id, { preferredTaskId: 't-low-ckpt' })!;
    expect(initial.task.id).toBe('t-low-ckpt');
    expect(initial.task.resumedFromCheckpoint).toBeUndefined();
    store.saveCheckpoint('t-low-ckpt', {
      workerId: cpuA.id,
      leaseToken: initial.leaseToken,
      seq: 1,
      progress: 0.6,
      state: { chunk: 6 }
    });
    store.setWorkerOffline(cpuA.id);
    store.heartbeatWorker(cpuA.id);

    // Preferred pending task with checkpoint is prioritized over t-high and marks resumedFromCheckpoint: true.
    const resumed = store.claimTask(cpuA.id, { preferredTaskId: 't-low-ckpt' })!;
    expect(resumed.task.id).toBe('t-low-ckpt');
    expect(resumed.task.resumedFromCheckpoint).toBe(true);
    expect(resumed.task.progress).toBe(0.6);
    expect(resumed.task.checkpoint?.state).toEqual({ chunk: 6 });

    // While cpuA holds t-low-ckpt, cpuB requesting the same preferredTaskId falls back to t-high.
    const fallbackClaimed = store.claimTask(cpuB.id, { preferredTaskId: 't-low-ckpt' })!;
    expect(fallbackClaimed.task.id).toBe('t-high');
    expect(fallbackClaimed.task.resumedFromCheckpoint).toBeUndefined();

    // Completing t-high and requesting an incompatible GPU preferredTaskId or unknown ID returns null cleanly.
    store.completeTask({ workerId: cpuB.id, leaseToken: fallbackClaimed.leaseToken, result: 'ok' });
    expect(store.claimTask(cpuB.id, { preferredTaskId: 't-gpu-only' })).toBeNull();
    expect(store.claimTask(cpuB.id, { preferredTaskId: 't-missing' })).toBeNull();
  });

  it('records runner telemetry and goal on heartbeat, queries newest-first, and ring-trims to 500 samples per worker', () => {
    const workerA = store.registerWorker({ id: 'w-tel-a', capabilities: makeCaps() });
    const workerB = store.registerWorker({ id: 'w-tel-b', capabilities: makeCaps() });

    store.createJob({
      name: 'Telemetry Job',
      tasks: [{ id: 't-tel', executor: 'builtin-demo', payload: {} }]
    });
    const grant = store.claimTask(workerA.id)!;

    const baseTime = Date.now();
    const sampleTelemetry = (i: number): RunnerPerformanceTelemetry => ({
      sampledAt: baseTime + i * 1_000,
      cpuLoadPct: i % 100,
      heapUsedMb: 120 + (i % 20),
      heapTotalMb: 512,
      activeLanes: 1,
      maxLanes: 2,
      tasksPerMin: 12,
      avgTaskMs: 250,
      p95TaskMs: 400,
      networkRttMs: 18,
      connectionState: 'connected',
      batteryLevel: 0.85,
      batteryCharging: true
    });
    const goal: TaskGoalTelemetry = {
      progress: 0.65,
      unitsDone: 65,
      unitsTotal: 100,
      unitLabel: 'tiles',
      unitsPerSec: 10,
      etaMs: 3_500,
      stage: 'render',
      message: 'tile 65/100'
    };

    // Record telemetry on idle workerB first to ensure per-worker ring trim isolation.
    const bTel = sampleTelemetry(1);
    store.heartbeatWorker(workerB.id, { telemetry: bTel });

    // Record 505 telemetry samples for workerA (with goal attached to the last sample).
    for (let i = 0; i < 504; i++) {
      store.heartbeatWorker(workerA.id, {
        leaseToken: grant.leaseToken,
        telemetry: sampleTelemetry(i)
      });
    }
    const latestTel = sampleTelemetry(504);
    const latestHb = store.heartbeatWorker(workerA.id, {
      leaseToken: grant.leaseToken,
      telemetry: latestTel,
      goal
    })!;

    expect(latestHb.worker.telemetry).toEqual(latestTel);
    expect(latestHb.worker.goal).toEqual(goal);
    expect(store.getWorker(workerA.id)?.telemetry).toEqual(latestTel);
    expect(store.getWorker(workerA.id)?.goal).toEqual(goal);
    expect(store.getTask('t-tel')?.goal).toEqual(goal);

    // Plain keepalive heartbeat without telemetry/goal leaves stored snapshots intact.
    const keepalive = store.heartbeatWorker(workerA.id, { leaseToken: grant.leaseToken })!;
    expect(keepalive.worker.telemetry).toEqual(latestTel);
    expect(keepalive.worker.goal).toEqual(goal);

    expect(
      events.some(
        (e) =>
          e.type === 'worker.telemetry' &&
          e.data.workerId === workerA.id &&
          e.data.activeTaskId === 't-tel' &&
          e.data.goal?.unitsDone === 65
      )
    ).toBe(true);

    // Default limit is 100, newest-first.
    const defaultPage = store.getWorkerTelemetry(workerA.id);
    expect(defaultPage).toHaveLength(100);
    expect(defaultPage[0]?.sampledAt).toBe(baseTime + 504_000);
    expect(defaultPage[0]?.activeTaskId).toBe('t-tel');
    expect(defaultPage[0]?.goal).toEqual(goal);
    expect(defaultPage[99]?.sampledAt).toBe(baseTime + 405_000);

    // Ring-trimmed to exactly 500 samples (samples 5..504 retained).
    const allA = store.getWorkerTelemetry(workerA.id, { limit: 1_000 });
    expect(allA).toHaveLength(500);
    expect(allA[0]?.sampledAt).toBe(baseTime + 504_000);
    expect(allA[499]?.sampledAt).toBe(baseTime + 5_000);

    // since filter and limit: 0.
    const recentSince = store.getWorkerTelemetry(workerA.id, {
      since: baseTime + 502_000,
      limit: 10
    });
    expect(recentSince.map((r) => r.sampledAt)).toEqual([
      baseTime + 504_000,
      baseTime + 503_000,
      baseTime + 502_000
    ]);
    expect(store.getWorkerTelemetry(workerA.id, { limit: 0 })).toEqual([]);

    // workerB telemetry is untouched and has activeTaskId omitted when idle.
    const telB = store.getWorkerTelemetry(workerB.id);
    expect(telB).toHaveLength(1);
    expect(telB[0]?.telemetry).toEqual(bTel);
    expect(telB[0]?.activeTaskId).toBeUndefined();
    expect(telB[0]?.goal).toBeUndefined();
  });

  it('idempotently migrates an existing legacy SQLite database without losing data', () => {
    const dir = mkdtempSync(join(tmpdir(), 'tabgrid-migrate-'));
    const dbPath = join(dir, 'legacy.db');
    try {
      // Create legacy schema lacking checkpoint_json, goal_json, resumed_from_checkpoint,
      // worker telemetry_json/goal_json, and worker_telemetry table.
      const legacy = new DatabaseSync(dbPath);
      const now = Date.now();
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
          status TEXT NOT NULL CHECK (status IN ('online', 'busy', 'offline')),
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
          executor TEXT NOT NULL CHECK (executor IN ('js-module', 'wasm-kernel', 'webgpu-compute', 'builtin-demo')),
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
        CREATE TABLE task_executions (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          task_id TEXT NOT NULL,
          job_id TEXT NOT NULL,
          task_key TEXT NOT NULL,
          executor TEXT NOT NULL CHECK (executor IN ('js-module', 'wasm-kernel', 'webgpu-compute', 'builtin-demo')),
          worker_id TEXT NOT NULL,
          worker_name TEXT NOT NULL,
          platform TEXT NOT NULL,
          gpu_renderer TEXT NOT NULL,
          status TEXT NOT NULL CHECK (status IN ('completed', 'failed', 'expired')),
          attempt INTEGER NOT NULL,
          started_at INTEGER NOT NULL,
          finished_at INTEGER NOT NULL,
          duration_ms REAL NOT NULL,
          error TEXT
        );
      `);
      legacy
        .prepare(
          `INSERT INTO jobs (
             id, name, status, priority, total_tasks, pending_tasks, leased_tasks,
             completed_tasks, failed_tasks, cancelled_tasks, created_at, updated_at
           ) VALUES ('j-leg', 'Legacy Job', 'pending', 0, 1, 1, 0, 0, 0, 0, ?, ?)`
        )
        .run(now, now);
      legacy
        .prepare(
          `INSERT INTO workers (
             id, name, status, capabilities_json, completed_tasks, failed_tasks,
             last_heartbeat_at, connected_at
           ) VALUES ('w-leg', 'Legacy Worker', 'online', ?, 3, 0, ?, ?)`
        )
        .run(JSON.stringify(makeCaps()), now, now);
      legacy
        .prepare(
          `INSERT INTO tasks (
             id, job_id, task_key, seq, executor, payload_json, assets_json,
             status, priority, attempts, max_attempts, timeout_ms, progress,
             created_at, updated_at
           ) VALUES ('t-leg', 'j-leg', 'k-0', 0, 'builtin-demo', '{"v":1}', '[]', 'pending', 0, 0, 3, 60000, 0, ?, ?)`
        )
        .run(now, now);

      // Run initSchema twice on legacy DB to verify idempotency.
      initSchema(legacy);
      initSchema(legacy);

      const taskCols = (
        legacy.prepare('PRAGMA table_info(tasks)').all() as Array<{ name: string }>
      ).map((c) => c.name);
      expect(taskCols).toContain('checkpoint_json');
      expect(taskCols).toContain('goal_json');
      expect(taskCols).toContain('resumed_from_checkpoint');

      const workerCols = (
        legacy.prepare('PRAGMA table_info(workers)').all() as Array<{ name: string }>
      ).map((c) => c.name);
      expect(workerCols).toContain('telemetry_json');
      expect(workerCols).toContain('goal_json');
      legacy.close();

      // Open via GridStore and verify legacy data + new checkpoint/telemetry features work seamlessly.
      const migrated = new GridStore(dbPath, { defaultLeaseMs: 10_000 });
      expect(migrated.getJob('j-leg')?.name).toBe('Legacy Job');
      expect(migrated.getWorker('w-leg')?.completedTasks).toBe(3);
      expect(migrated.getTask('t-leg')?.payload).toEqual({ v: 1 });
      expect(migrated.getTask('t-leg')?.resumedFromCheckpoint).toBeUndefined();

      const grant = migrated.claimTask('w-leg')!;
      expect(grant.task.id).toBe('t-leg');
      migrated.saveCheckpoint('t-leg', {
        workerId: 'w-leg',
        leaseToken: grant.leaseToken,
        seq: 1,
        progress: 0.4,
        state: { step: 4 }
      });
      migrated.heartbeatWorker('w-leg', {
        leaseToken: grant.leaseToken,
        telemetry: {
          sampledAt: now + 1_000,
          activeLanes: 1,
          maxLanes: 1,
          tasksPerMin: 2,
          avgTaskMs: 100,
          connectionState: 'connected'
        }
      });
      migrated.close();

      const reopened = new GridStore(dbPath);
      expect(reopened.getTask('t-leg')?.checkpoint?.state).toEqual({ step: 4 });
      expect(reopened.getWorkerTelemetry('w-leg')).toHaveLength(1);
      reopened.close();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 15_000);

  it('rejects expired leases before reapExpired, preserves offline status in cancelJob, and records failures on secondary lane expiry and offline release', () => {
    const worker = store.registerWorker({ id: 'w-reg', capabilities: makeCaps() });
    const { job: job1 } = store.createJob({
      id: 'j-reg-1',
      name: 'Primary',
      tasks: [{ id: 't-p1', executor: 'builtin-demo', payload: {}, maxAttempts: 1 }]
    });
    const { job: job2 } = store.createJob({
      id: 'j-reg-2',
      name: 'Secondary',
      tasks: [{ id: 't-s2', executor: 'builtin-demo', payload: {}, maxAttempts: 1 }]
    });

    const g1 = store.claimTask(worker.id, { preferredTaskId: 't-p1' })!;
    const g2 = store.claimTask(worker.id, { allowConcurrent: true, preferredTaskId: 't-s2' })!;

    // Keep lane 1 alive while lane 2 expires.
    vi.advanceTimersByTime(6_000);
    store.heartbeatWorker(worker.id, { leaseToken: g1.leaseToken });
    vi.advanceTimersByTime(5_000); // g2 expired at +10_000; g1 expires at +16_000.

    // Expired lease rejected before reaper runs.
    const expiredHb = store.heartbeatWorker(worker.id, {
      leaseToken: g2.leaseToken,
      progress: 0.9
    })!;
    expect(expiredHb.leaseExpiresAt).toBeUndefined();
    expect(expiredHb.taskId).toBeUndefined();
    expect(store.getTask('t-s2')?.progress).toBe(0);
    expect(
      store.saveCheckpoint('t-s2', {
        workerId: worker.id,
        leaseToken: g2.leaseToken,
        seq: 1,
        progress: 0.5,
        state: {}
      })
    ).toBeNull();
    expect(
      store.completeTask({ workerId: worker.id, leaseToken: g2.leaseToken, result: 1 })
    ).toBeNull();
    expect(
      store.failTask({ workerId: worker.id, leaseToken: g2.leaseToken, error: 'late' })
    ).toBeNull();

    // Reaping expired secondary lane increments failed_tasks even though cleared.changes === 0.
    const reaped = store.reapExpired();
    expect(reaped.expiredTasks).toEqual(['t-s2']);
    expect(store.getTask('t-s2')?.status).toBe('failed');
    expect(store.getWorker(worker.id)?.failedTasks).toBe(1);
    expect(store.getJob(job2.id)?.status).toBe('failed');

    // Mark worker offline while holding t-p1 (attempts === max_attempts): records execution + increments failed_tasks.
    store.setWorkerOffline(worker.id);
    expect(store.getTask('t-p1')?.status).toBe('failed');
    expect(store.getWorker(worker.id)?.failedTasks).toBe(2);
    const metrics = store.getMetrics({ workerId: worker.id });
    expect(metrics.summary.expired).toBe(1);
    expect(metrics.summary.failed).toBe(1);
    expect(store.getJob(job1.id)?.status).toBe('failed');

    // cancelJob preserves offline status when releasing a worker's active_lease_token.
    const wOff = store.registerWorker({ id: 'w-stay-off', capabilities: makeCaps() });
    const { job: jobCancel } = store.createJob({
      id: 'j-stay-off',
      name: 'Stay Offline',
      tasks: [{ id: 't-stay-off', executor: 'builtin-demo', payload: {} }]
    });
    store.claimTask(wOff.id, { preferredTaskId: 't-stay-off' });
    // Simulate a reaper-marked offline worker that still holds active_lease_token.
    (store as unknown as { db: DatabaseSync }).db
      .prepare(`UPDATE workers SET status = 'offline' WHERE id = ?`)
      .run(wOff.id);
    store.cancelJob(jobCancel.id);
    expect(store.getWorker(wOff.id)?.status).toBe('offline');
    expect(store.getWorker(wOff.id)?.activeTaskId).toBeUndefined();
  });

  it('Round 2 regressions: offline restoration, default timeouts, expired findAnyLeasedTask, requeue cleanup, null-proto byWorker, id-DESC pruning, and snapshot capping', () => {
    // 1) Default workerOfflineMs >= defaultLeaseMs (90s >= 60s).
    const defaultStore = new GridStore(':memory:');
    try {
      const wDef = defaultStore.registerWorker({ id: 'w-def', capabilities: makeCaps() });
      defaultStore.createJob({
        id: 'j-def',
        name: 'Default Timeout',
        tasks: [{ id: 't-def', executor: 'builtin-demo', payload: {} }]
      });
      defaultStore.claimTask(wDef.id);
      vi.advanceTimersByTime(65_000);
      const reaped = defaultStore.reapExpired();
      expect(reaped.expiredTasks).toEqual(['t-def']);
      expect(reaped.offlineWorkers).toEqual([]);
      expect(defaultStore.getWorker('w-def')?.status).toBe('online');
    } finally {
      defaultStore.close();
    }

    // 2) Offline worker submitting valid saveCheckpoint / completeTask / failTask restores status.
    const wRestore = store.registerWorker({ id: 'w-restore', capabilities: makeCaps() });
    store.createJob({
      id: 'j-restore',
      name: 'Restore Status',
      tasks: [
        { id: 't-r1', executor: 'builtin-demo', payload: {}, priority: 10 },
        { id: 't-r2', executor: 'builtin-demo', payload: {}, priority: 5 }
      ]
    });
    const lr1 = store.claimTask(wRestore.id)!;
    const lr2 = store.claimTask(wRestore.id, { allowConcurrent: true })!;
    const db = (store as unknown as { db: DatabaseSync }).db;
    db.prepare(`UPDATE workers SET status = 'offline' WHERE id = ?`).run(wRestore.id);
    const ckpt = store.saveCheckpoint('t-r1', {
      workerId: wRestore.id,
      leaseToken: lr1.leaseToken,
      seq: 1,
      progress: 0.4,
      state: { ok: true }
    });
    expect(ckpt).not.toBeNull();
    expect(store.getWorker(wRestore.id)?.status).toBe('busy');

    // Reject invalid / MAX_SAFE_INTEGER checkpoint seq directly in GridStore.
    expect(
      store.saveCheckpoint('t-r1', {
        workerId: wRestore.id,
        leaseToken: lr1.leaseToken,
        seq: 0,
        progress: 0.5,
        state: {}
      })
    ).toBeNull();
    expect(
      store.saveCheckpoint('t-r1', {
        workerId: wRestore.id,
        leaseToken: lr1.leaseToken,
        seq: Number.MAX_SAFE_INTEGER,
        progress: 0.5,
        state: {}
      })
    ).toBeNull();

    // Secondary lane completion while marked offline restores busy (primary still live).
    db.prepare(`UPDATE workers SET status = 'offline' WHERE id = ?`).run(wRestore.id);
    expect(
      store.completeTask({ workerId: wRestore.id, leaseToken: lr2.leaseToken, result: 'ok' })
    ).not.toBeNull();
    expect(store.getWorker(wRestore.id)?.status).toBe('busy');

    // Primary lane fail while marked offline restores online (no remaining live leases).
    db.prepare(`UPDATE workers SET status = 'offline' WHERE id = ?`).run(wRestore.id);
    expect(
      store.failTask({
        workerId: wRestore.id,
        leaseToken: lr1.leaseToken,
        error: 'done',
        retryable: false
      })
    ).not.toBeNull();
    expect(store.getWorker(wRestore.id)?.status).toBe('online');

    // 3) findAnyLeasedTask ignores expired leases on registerWorker and claimTask.
    const wExp = store.registerWorker({ id: 'w-exp-find', capabilities: makeCaps() });
    store.createJob({
      id: 'j-exp-find',
      name: 'Expired Lease Find',
      tasks: [{ id: 't-ef1', executor: 'builtin-demo', payload: {} }]
    });
    store.claimTask(wExp.id);
    vi.advanceTimersByTime(11_000);
    const reReg = store.registerWorker({ id: 'w-exp-find', capabilities: makeCaps() });
    expect(reReg.status).toBe('online');
    expect(reReg.activeTaskId).toBeUndefined();
    store.createJob({
      id: 'j-exp-find-2',
      name: 'Fresh Task',
      tasks: [{ id: 't-ef2', executor: 'builtin-demo', payload: {} }]
    });
    expect(store.claimTask(wExp.id)?.task.id).toBe('t-ef2');

    // 4) Requeue clears goal_json (when no checkpoint) & duration_ms, and setWorkerOffline records execution.
    const wReq = store.registerWorker({ id: 'w-req', capabilities: makeCaps() });
    store.createJob({
      id: 'j-req',
      name: 'Requeue Cleanup',
      tasks: [{ id: 't-req', executor: 'builtin-demo', payload: {}, maxAttempts: 3 }]
    });
    const lReq1 = store.claimTask(wReq.id, { preferredTaskId: 't-req' })!;
    store.heartbeatWorker(wReq.id, {
      leaseToken: lReq1.leaseToken,
      goal: { progress: 0.5, stage: 'half' }
    });
    const afterFail = store.failTask({
      workerId: wReq.id,
      leaseToken: lReq1.leaseToken,
      error: 'retry me',
      durationMs: 77
    })!;
    expect(afterFail.status).toBe('pending');
    expect(afterFail.goal).toBeUndefined();
    expect(afterFail.durationMs).toBeUndefined();

    const lReq2 = store.claimTask(wReq.id, { preferredTaskId: 't-req' })!;
    store.heartbeatWorker(wReq.id, {
      leaseToken: lReq2.leaseToken,
      goal: { progress: 0.3, stage: 'retry' }
    });
    store.setWorkerOffline(wReq.id);
    const afterOffline = store.getTask('t-req')!;
    expect(afterOffline.status).toBe('pending');
    expect(afterOffline.goal).toBeUndefined();
    expect(afterOffline.durationMs).toBeUndefined();
    const reqMetrics = store.getMetrics({ workerId: wReq.id });
    expect(reqMetrics.summary.failed).toBe(1);
    expect(reqMetrics.summary.expired).toBe(1);

    // 5) getMetrics uses null-prototype byWorker (safe for workerId = "__proto__" / "toString").
    for (const weirdId of ['__proto__', 'toString']) {
      store.registerWorker({ id: weirdId, capabilities: makeCaps() });
      const { tasks } = store.createJob({
        name: `weird-${weirdId}`,
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      });
      const gl = store.claimTask(weirdId, { preferredTaskId: tasks[0]!.id })!;
      store.completeTask({ workerId: weirdId, leaseToken: gl.leaseToken, result: 'ok', durationMs: 5 });
    }
    const weirdMetrics = store.getMetrics({ bucketMs: 60_000 });
    const latestBucket = weirdMetrics.timeline[weirdMetrics.timeline.length - 1]!;
    expect(Object.getPrototypeOf(latestBucket.byWorker)).toBeNull();
    expect(latestBucket.byWorker['__proto__']).toBe(1);
    expect(latestBucket.byWorker['toString']).toBe(1);

    // 6) Retention pruning orders by id DESC (spoofed future timestamps cannot pin old rows).
    const wPrune = store.registerWorker({ id: 'w-prune', capabilities: makeCaps() });
    store.heartbeatWorker(wPrune.id, {
      telemetry: {
        sampledAt: Number.MAX_SAFE_INTEGER,
        activeLanes: 0,
        maxLanes: 1,
        tasksPerMin: 0,
        avgTaskMs: 0,
        connectionState: 'connected'
      }
    });
    for (let i = 0; i < 500; i++) {
      store.heartbeatWorker(wPrune.id, {
        telemetry: {
          sampledAt: 1_000 + i,
          activeLanes: 0,
          maxLanes: 1,
          tasksPerMin: i,
          avgTaskMs: 0,
          connectionState: 'connected'
        }
      });
    }
    const keptTelemetry = store.getWorkerTelemetry(wPrune.id, { limit: 1_000 });
    expect(keptTelemetry).toHaveLength(500);
    expect(keptTelemetry.some((s) => s.sampledAt === Number.MAX_SAFE_INTEGER)).toBe(false);

    store.recordDiagnostic({
      timestamp: Number.MAX_SAFE_INTEGER,
      source: 'ui',
      level: 'warn',
      category: 'pinned_attempt',
      message: 'should be evicted'
    });
    for (let i = 0; i < 2000; i++) {
      store.recordDiagnostic({
        timestamp: 2_000 + i,
        source: 'engine',
        level: 'info',
        category: 'normal',
        message: `n-${i}`
      });
    }
    expect(store.listDiagnostics({ source: 'ui' })).toHaveLength(0);

    // 7) getSnapshot omits huge result/payload/checkpoint blobs.
    const wBig = store.registerWorker({ id: 'w-big', capabilities: makeCaps() });
    const huge = 'x'.repeat(8_192);
    store.createJob({
      id: 'j-big',
      name: 'Big Blobs',
      tasks: [{ id: 't-big', executor: 'builtin-demo', payload: { blob: huge } }]
    });
    const gBig = store.claimTask(wBig.id, { preferredTaskId: 't-big' })!;
    store.saveCheckpoint('t-big', {
      workerId: wBig.id,
      leaseToken: gBig.leaseToken,
      seq: 1,
      progress: 0.5,
      state: { blob: huge }
    });
    store.completeTask({ workerId: wBig.id, leaseToken: gBig.leaseToken, result: { blob: huge } });
    const snapBig = store.getSnapshot();
    const bigTask = snapBig.recentTasks.find((t) => t.id === 't-big')!;
    expect(bigTask.payload).toEqual({});
    expect(bigTask.checkpoint).toBeUndefined();
    expect(bigTask.result).toBeUndefined();
  });

  it('Round 3: releases offline worker leases, enforces total timeoutMs, fixes small heartbeatIntervalMs, caps tags/snapshot, and caches claimTask fit scoring', () => {
    // 1) heartbeatIntervalMs is strictly < leaseDurationMs even for small timeoutMs.
    const wSmall = store.registerWorker({ id: 'w-small-hb', capabilities: makeCaps() });
    store.createJob({
      id: 'j-small-hb',
      name: 'Small Timeout',
      tasks: [
        { id: 't-small-100', executor: 'builtin-demo', payload: {}, timeoutMs: 100 },
        { id: 't-small-1000', executor: 'builtin-demo', payload: {}, timeoutMs: 1_000 }
      ]
    });
    const g100 = store.claimTask(wSmall.id, { preferredTaskId: 't-small-100' })!;
    expect(g100.heartbeatIntervalMs).toBeGreaterThan(0);
    expect(g100.heartbeatIntervalMs).toBeLessThan(100);
    store.completeTask({ workerId: wSmall.id, leaseToken: g100.leaseToken, result: 1 });

    const g1000 = store.claimTask(wSmall.id, { preferredTaskId: 't-small-1000' })!;
    expect(g1000.heartbeatIntervalMs).toBeGreaterThan(0);
    expect(g1000.heartbeatIntervalMs).toBeLessThan(1_000);
    store.completeTask({ workerId: wSmall.id, leaseToken: g1000.leaseToken, result: 2 });

    // 2) reapExpiredWithEvents enforces total timeoutMs even when heartbeats renew the lease.
    const wTo = store.registerWorker({ id: 'w-total-to', capabilities: makeCaps() });
    store.createJob({
      id: 'j-total-to',
      name: 'Total Timeout',
      tasks: [{ id: 't-total-to', executor: 'builtin-demo', payload: {}, timeoutMs: 5_000, maxAttempts: 2 }]
    });
    const gTo = store.claimTask(wTo.id, { preferredTaskId: 't-total-to' })!;
    vi.advanceTimersByTime(3_000);
    store.heartbeatWorker(wTo.id, { leaseToken: gTo.leaseToken });
    vi.advanceTimersByTime(3_000);
    // Lease was renewed (expires at +8s), yet started_at + timeout_ms (+5s) has passed (+6s).
    const reapedTo = store.reapExpiredWithEvents();
    expect(reapedTo.expiredTasks).toContain('t-total-to');
    expect(store.getTask('t-total-to')?.status).toBe('pending');
    expect(store.getTask('t-total-to')?.error).toBe('Task timeout exceeded');
    expect(store.getWorker(wTo.id)?.status).toBe('online');

    // 3) mergeTags caps merged tags at 64.
    const { tasks: cappedTasks } = store.createJob({
      id: 'j-tag-cap',
      name: 'Tag Cap',
      defaultRequirements: { tags: Array.from({ length: 50 }, (_, i) => `base-${i}`) },
      tasks: [
        {
          id: 't-tag-cap',
          executor: 'builtin-demo',
          payload: {},
          requirements: { tags: Array.from({ length: 30 }, (_, i) => `ovr-${i}`) }
        }
      ]
    });
    expect(cappedTasks[0]!.requirements!.tags).toHaveLength(64);

    // 4) reapExpiredWithEvents releases still-leased tasks when marking a stale worker offline.
    const longLeaseStore = new GridStore(':memory:', {
      defaultLeaseMs: 120_000,
      workerOfflineMs: 10_000
    });
    try {
      const wStale = longLeaseStore.registerWorker({ id: 'w-stale', capabilities: makeCaps() });
      longLeaseStore.createJob({
        id: 'j-stale',
        name: 'Stale Worker Lease',
        tasks: [{ id: 't-stale', executor: 'builtin-demo', payload: {}, maxAttempts: 2, timeoutMs: 120_000 }]
      });
      longLeaseStore.claimTask(wStale.id, { preferredTaskId: 't-stale' });
      vi.advanceTimersByTime(15_000);
      const reapedStale = longLeaseStore.reapExpiredWithEvents();
      expect(reapedStale.offlineWorkers).toEqual(['w-stale']);
      expect(longLeaseStore.getWorker('w-stale')?.status).toBe('offline');
      expect(longLeaseStore.getWorker('w-stale')?.activeTaskId).toBeUndefined();
      expect(longLeaseStore.getWorker('w-stale')?.activeLeaseToken).toBeUndefined();
      expect(longLeaseStore.getTask('t-stale')?.status).toBe('pending');
      expect(longLeaseStore.getTask('t-stale')?.leaseToken).toBeUndefined();
    } finally {
      longLeaseStore.close();
    }

    // 5) idx_worker_telemetry_worker_id index, global retention cap, and UTF-8 BLOB byte check in getSnapshot().
    const dir = mkdtempSync(join(tmpdir(), 'tabgrid-r3-'));
    const dbPath = join(dir, 'r3.db');
    try {
      const db = new DatabaseSync(dbPath);
      initSchema(db);
      const indexes = db
        .prepare(`PRAGMA index_list(worker_telemetry)`)
        .all() as Array<{ name: string }>;
      expect(indexes.some((idx) => idx.name === 'idx_worker_telemetry_worker_id')).toBe(true);

      db.exec('BEGIN');
      const insTel = db.prepare(
        `INSERT INTO worker_telemetry (worker_id, sampled_at, active_task_id, telemetry_json, goal_json)
         VALUES (?, ?, NULL, '{}', NULL)`
      );
      for (let i = 0; i < 25_005; i++) {
        insTel.run(`w-${i % 100}`, 1_000 + i);
      }
      db.exec('COMMIT');
      db.close();

      const retainedStore = new GridStore(dbPath);
      try {
        retainedStore.reapExpiredWithEvents();
        const checkDb = new DatabaseSync(dbPath);
        const countRow = checkDb
          .prepare('SELECT COUNT(*) AS cnt FROM worker_telemetry')
          .get() as { cnt: number };
        expect(countRow.cnt).toBe(25_000);
        checkDb.close();

        // Multi-byte UTF-8 payload (2000 chars * 3 bytes = 6000 bytes > 4096) is omitted from snapshot.
        const wUtf8 = retainedStore.registerWorker({ id: 'w-utf8', capabilities: makeCaps() });
        const multibyte = '\u4e2d'.repeat(2_000);
        retainedStore.createJob({
          id: 'j-utf8',
          name: 'UTF8 Snapshot',
          tasks: [{ id: 't-utf8', executor: 'builtin-demo', payload: { text: multibyte } }]
        });
        const snapUtf8 = retainedStore.getSnapshot();
        expect(snapUtf8.recentTasks.find((t) => t.id === 't-utf8')?.payload).toEqual({});
        expect(wUtf8.id).toBe('w-utf8');
      } finally {
        retainedStore.close();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 15_000);

  it('enforces task timeout_ms on lease reads, verifies sub.taskId, records duration_ms on terminal failures, and prunes diagnostics via OFFSET', () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-12-26T15:00:00.000Z'));
    const store = new GridStore(':memory:', { defaultLeaseMs: 60_000, workerOfflineMs: 5_000 });
    try {
      const w = store.registerWorker({ id: 'w-r4', capabilities: makeCaps() });
      store.createJob({
        id: 'j-r4',
        name: 'Round 4',
        tasks: [
          { id: 't-timeout', executor: 'builtin-demo', payload: {}, maxAttempts: 1, timeoutMs: 2_000 },
          { id: 't-mismatch', executor: 'builtin-demo', payload: {}, maxAttempts: 1, timeoutMs: 30_000 },
          { id: 't-offline', executor: 'builtin-demo', payload: {}, maxAttempts: 1, timeoutMs: 30_000 }
        ]
      });

      const timeoutLease = store.claimTask(w.id, { preferredTaskId: 't-timeout' });
      expect(timeoutLease).not.toBeNull();
      const mismatchLease = store.claimTask(w.id, {
        preferredTaskId: 't-mismatch',
        allowConcurrent: true
      });
      expect(mismatchLease).not.toBeNull();

      // Mismatched sub.taskId must be rejected by both completeTask and failTask.
      expect(
        store.completeTask({
          taskId: 't-other',
          workerId: w.id,
          leaseToken: mismatchLease!.leaseToken,
          result: { ok: true }
        })
      ).toBeNull();
      expect(
        store.failTask({
          taskId: 't-other',
          workerId: w.id,
          leaseToken: mismatchLease!.leaseToken,
          error: 'wrong task id'
        })
      ).toBeNull();

      // Advance past t-timeout's timeoutMs (2s) while lease_expires_at is still in the future.
      vi.advanceTimersByTime(3_000);
      expect(
        store.completeTask({
          taskId: 't-timeout',
          workerId: w.id,
          leaseToken: timeoutLease!.leaseToken,
          result: { late: true }
        })
      ).toBeNull();
      expect(
        store.failTask({
          taskId: 't-timeout',
          workerId: w.id,
          leaseToken: timeoutLease!.leaseToken,
          error: 'late fail'
        })
      ).toBeNull();

      // Reaping t-timeout sets status=failed AND duration_ms >= 3000.
      const reaped = store.reapExpiredWithEvents();
      expect(reaped.expiredTasks).toContain('t-timeout');
      const timedOutTask = store.getTask('t-timeout');
      expect(timedOutTask?.status).toBe('failed');
      expect(timedOutTask?.durationMs).toBeGreaterThanOrEqual(3_000);

      // Releasing leased tasks when worker goes offline sets duration_ms on terminal failure.
      const offlineLease = store.claimTask(w.id, {
        preferredTaskId: 't-offline',
        allowConcurrent: true
      });
      expect(offlineLease).not.toBeNull();
      vi.advanceTimersByTime(6_000);
      const offReaped = store.reapExpiredWithEvents();
      expect(offReaped.offlineWorkers).toEqual([w.id]);
      const offlineTask = store.getTask('t-offline');
      expect(offlineTask?.status).toBe('failed');
      expect(offlineTask?.durationMs).toBeGreaterThanOrEqual(6_000);

      // Matching taskId completes normally when task is still leased and within timeout.
      const w2 = store.registerWorker({ id: 'w-r4-2', capabilities: makeCaps() });
      store.createJob({
        id: 'j-r4-ok',
        name: 'Round 4 OK',
        tasks: [{ id: 't-ok', executor: 'builtin-demo', payload: {}, maxAttempts: 1, timeoutMs: 30_000 }]
      });
      const okLease = store.claimTask(w2.id, { preferredTaskId: 't-ok' });
      expect(
        store.completeTask({
          taskId: 't-ok',
          workerId: w2.id,
          leaseToken: okLease!.leaseToken,
          result: { ok: true }
        })?.status
      ).toBe('completed');

      // Diagnostic pruning via LIMIT 1 OFFSET 2000 keeps exact newest 2000 rows.
      for (let i = 0; i < 2005; i++) {
        store.recordDiagnostic({
          timestamp: 1000 + i,
          source: 'cli',
          level: 'info',
          category: 'prune-check',
          message: `diag-${i}`
        });
      }
      const newest = store.listDiagnostics({ limit: 5 });
      expect(newest[0]?.message).toBe('diag-2004');
      expect(store.listDiagnostics({ since: 0, limit: 500 })).toHaveLength(500);
      expect(store.listDiagnostics({ category: 'prune-check', since: 1000, limit: 500 })[0]?.message).toBe('diag-2004');
      expect(store.listDiagnostics({ category: 'nonexistent' })).toHaveLength(0);
    } finally {
      store.close();
      vi.useRealTimers();
    }
  });

  it('Round 5: caps merged assets at 128, prioritizes override tags, caps heartbeat leaseExpiresAt, syncs goal.progress, and adds diagnostic index', () => {
    vi.useFakeTimers();
    const startMs = Date.parse('2026-12-26T16:00:00.000Z');
    vi.setSystemTime(startMs);
    const store = new GridStore(':memory:', { defaultLeaseMs: 60_000 });
    try {
      // 1) idx_diagnostic_events_cat_time exists.
      const diagIndexes = (store as unknown as { db: DatabaseSync }).db
        .prepare(`PRAGMA index_list(diagnostic_events)`)
        .all() as Array<{ name: string }>;
      expect(diagIndexes.some((idx) => idx.name === 'idx_diagnostic_events_cat_time')).toBe(true);

      // 2) mergeAssets caps combined result at 128 and keeps task-level overrides.
      const defaultAssets = Array.from({ length: 100 }, (_, i) => ({
        id: `base-a-${i}`,
        url: `/assets/base-${i}.bin`
      }));
      const overrideAssets = Array.from({ length: 50 }, (_, i) => ({
        id: `ovr-a-${i}`,
        url: `/assets/ovr-${i}.bin`
      }));
      // 3) mergeTags prioritizes task-level overrides before defaults up to 64.
      const defaultTags = Array.from({ length: 50 }, (_, i) => `base-t-${i}`);
      const overrideTags = Array.from({ length: 30 }, (_, i) => `ovr-t-${i}`);

      const { tasks } = store.createJob({
        id: 'j-r5-bounds',
        name: 'Round 5 Bounds',
        defaultAssets,
        defaultRequirements: { tags: defaultTags },
        tasks: [
          {
            id: 't-r5-bounds',
            executor: 'builtin-demo',
            payload: {},
            assets: overrideAssets,
            requirements: { tags: overrideTags },
            timeoutMs: 10_000
          }
        ]
      });

      const mergedAssets = tasks[0]!.assets;
      expect(mergedAssets).toHaveLength(128);
      for (let i = 0; i < 50; i++) {
        expect(mergedAssets.some((a) => a.id === `ovr-a-${i}`)).toBe(true);
      }

      const mergedTags = tasks[0]!.requirements!.tags!;
      expect(mergedTags).toHaveLength(64);
      expect(mergedTags.slice(0, 30)).toEqual(overrideTags);
      expect(mergedTags.slice(30)).toEqual(defaultTags.slice(0, 34));

      // 4) heartbeatWorker caps leaseExpiresAt at started_at + timeout_ms and syncs goal_json.progress.
      const w = store.registerWorker({
        id: 'w-r5',
        capabilities: makeCaps({ tags: mergedTags })
      });
      const grant = store.claimTask(w.id, { preferredTaskId: 't-r5-bounds' })!;
      const taskDeadline = startMs + 10_000;

      store.heartbeatWorker(w.id, {
        leaseToken: grant.leaseToken,
        goal: { progress: 0.2, unitsDone: 2, unitsTotal: 10, stage: 'run' }
      });

      vi.advanceTimersByTime(6_000);
      const hb = store.heartbeatWorker(w.id, {
        leaseToken: grant.leaseToken,
        progress: 0.75
      })!;
      expect(hb.leaseExpiresAt).toBe(taskDeadline);

      const updatedTask = store.getTask('t-r5-bounds')!;
      expect(updatedTask.leaseExpiresAt).toBe(taskDeadline);
      expect(updatedTask.progress).toBe(0.75);
      expect(updatedTask.goal?.progress).toBe(0.75);
      expect(updatedTask.goal?.unitsDone).toBe(2);
      expect(updatedTask.goal?.unitsTotal).toBe(10);
      expect(updatedTask.goal?.stage).toBe('run');
    } finally {
      store.close();
      vi.useRealTimers();
    }
  });

  it('skips GPU tasks when claimTask is called with allowGpu: false while still claiming CPU tasks', () => {
    const store = new GridStore(':memory:', { defaultLeaseMs: 10_000 });
    try {
      const worker = store.registerWorker({
        id: 'w-hybrid',
        capabilities: makeCaps({
          webgpu: true,
          tags: ['worker-gpu-1', 'cuda', 'local-gpu', 'cpu-pool']
        })
      });

      store.createJob({
        name: 'Hybrid GPU+CPU Job',
        tasks: [
          {
            id: 't-gpu-1',
            executor: 'js-module',
            payload: { kind: 'train' },
            requirements: { tags: ['cuda', 'local-gpu'] },
            priority: 100
          },
          {
            id: 't-gpu-2',
            executor: 'webgpu-compute',
            payload: { kind: 'shader' },
            priority: 90
          },
          {
            id: 't-cpu-1',
            executor: 'js-module',
            payload: { kind: 'audit' },
            requirements: { tags: ['cpu-pool'] },
            priority: 10
          }
        ]
      });

      // First claim with default allowGpu=true picks highest-priority GPU task.
      const g1 = store.claimTask(worker.id)!;
      expect(g1.task.id).toBe('t-gpu-1');

      // Second concurrent claim with allowGpu: false skips t-gpu-2 (and preferredTaskId t-gpu-2) and picks t-cpu-1.
      const g2 = store.claimTask(worker.id, {
        allowConcurrent: true,
        allowGpu: false,
        preferredTaskId: 't-gpu-2'
      })!;
      expect(g2.task.id).toBe('t-cpu-1');

      // Third concurrent claim with allowGpu: false returns null because only t-gpu-2 remains pending.
      const g3 = store.claimTask(worker.id, {
        allowConcurrent: true,
        allowGpu: false
      });
      expect(g3).toBeNull();

      // Once allowGpu is true again, t-gpu-2 can be claimed.
      const g4 = store.claimTask(worker.id, { allowConcurrent: true })!;
      expect(g4.task.id).toBe('t-gpu-2');
    } finally {
      store.close();
    }
  });

  it('uses indexed lookups (no child-table SCAN) for worker deletions and covers all worker_id columns', () => {
    const db = openDatabase(':memory:');
    try {
      const queries = [
        "DELETE FROM workers WHERE status = 'offline' AND last_heartbeat_at <= ?",
        'DELETE FROM workers WHERE id = ?',
        "SELECT * FROM tasks WHERE worker_id = ? AND status = 'leased'",
        'SELECT * FROM diagnostic_events WHERE worker_id = ? ORDER BY id DESC',
        "SELECT * FROM workers WHERE status IN ('online', 'busy', 'draining', 'reconnecting') AND last_heartbeat_at < ?"
      ];

      for (const sql of queries) {
        const plan = db
          .prepare(`EXPLAIN QUERY PLAN ${sql}`)
          .all() as Array<{ detail: string }>;
        expect(plan.length).toBeGreaterThan(0);
        for (const row of plan) {
          expect(row.detail).not.toMatch(/\bSCAN\b/i);
          expect(row.detail).toMatch(/\bSEARCH\b/i);
        }
      }

      // Every table with a worker_id column has an index leading with worker_id.
      const expectedWorkerIndexes: Array<[string, string]> = [
        ['tasks', 'idx_tasks_worker_id'],
        ['tasks', 'idx_tasks_worker_status'],
        ['task_executions', 'idx_task_executions_worker_id'],
        ['worker_telemetry', 'idx_worker_telemetry_worker_id'],
        ['diagnostic_events', 'idx_diagnostic_events_worker_id']
      ];
      for (const [tableName, indexName] of expectedWorkerIndexes) {
        const indexes = db
          .prepare(`PRAGMA index_list(${tableName})`)
          .all() as Array<{ name: string }>;
        expect(indexes.some((idx) => idx.name === indexName)).toBe(true);
      }

      // tasks no longer carries ON DELETE SET NULL FK on worker_id for new schemas.
      const taskFks = db
        .prepare('PRAGMA foreign_key_list(tasks)')
        .all() as Array<{ table: string; from: string }>;
      expect(
        taskFks.some((fk) => fk.table === 'workers' && fk.from === 'worker_id')
      ).toBe(false);
    } finally {
      db.close();
    }
  });

  it('prunes offline workers and deletes workers without rewriting historical tasks on legacy FK databases', () => {
    const dir = mkdtempSync(join(tmpdir(), 'tabgrid-legacy-fk-'));
    const dbPath = join(dir, 'legacy.db');
    try {
      // Simulate an existing DB created with the legacy `REFERENCES workers(id) ON DELETE SET NULL` on tasks.
      const rawDb = new DatabaseSync(dbPath);
      rawDb.exec('PRAGMA journal_mode = WAL;');
      rawDb.exec(`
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
          status TEXT NOT NULL CHECK (status IN ('online', 'busy', 'draining', 'reconnecting', 'offline')),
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
      initSchema(rawDb);

      const now = Date.now();
      rawDb
        .prepare(
          `INSERT INTO jobs (id, name, status, priority, total_tasks, pending_tasks, leased_tasks, completed_tasks, failed_tasks, cancelled_tasks, created_at, updated_at)
           VALUES ('j-legacy', 'Legacy', 'completed', 0, 5000, 0, 0, 5000, 0, 0, ?, ?)`
        )
        .run(now, now);
      rawDb
        .prepare(
          `INSERT INTO workers (id, name, status, capabilities_json, last_heartbeat_at, connected_at)
           VALUES ('w-old-1', 'old1', 'offline', ?, ?, ?),
                  ('w-old-2', 'old2', 'offline', ?, ?, ?)`
        )
        .run(
          JSON.stringify(makeCaps()),
          now - 100_000,
          now - 200_000,
          JSON.stringify(makeCaps()),
          now - 100_000,
          now - 200_000
        );
      rawDb
        .prepare(
          `INSERT INTO worker_throughput_stats (worker_id, executor, profile, ewma_duration_ms, sample_count, fail_ewma, updated_at)
           VALUES ('w-old-1', 'builtin-demo', '', 10, 5, 0, ?),
                  ('w-old-2', 'builtin-demo', '', 12, 3, 0, ?)`
        )
        .run(now, now);

      const insTask = rawDb.prepare(
        `INSERT INTO tasks (id, job_id, task_key, seq, executor, payload_json, assets_json, status, worker_id, created_at, updated_at)
         VALUES (?, 'j-legacy', ?, ?, 'builtin-demo', '{}', '[]', 'completed', ?, ?, ?)`
      );
      rawDb.exec('BEGIN');
      for (let i = 0; i < 5_000; i++) {
        insTask.run(
          `t-leg-${i}`,
          `k-${i}`,
          i,
          i < 4_000 ? 'w-old-1' : 'w-old-2',
          now,
          now
        );
      }
      rawDb.exec('COMMIT');
      rawDb.close();

      const legacyStore = new GridStore(dbPath);
      try {
        // 1) deleteWorker removes w-old-2 and cascades worker_throughput_stats without wiping historical tasks.worker_id.
        expect(legacyStore.deleteWorker('w-old-2')).toBe(true);
        expect(legacyStore.getWorker('w-old-2')).toBeNull();
        expect(legacyStore.listWorkerThroughputStats('w-old-2')).toHaveLength(0);
        expect(legacyStore.getTask('t-leg-4000')?.workerId).toBe('w-old-2');

        // 2) pruneOfflineWorkers removes w-old-1 and cascades worker_throughput_stats without wiping historical tasks.worker_id.
        const pruned = legacyStore.pruneOfflineWorkers({ olderThanMs: 50_000 });
        expect(pruned.deletedWorkerIds).toEqual(['w-old-1']);
        expect(legacyStore.getWorker('w-old-1')).toBeNull();
        expect(legacyStore.listWorkerThroughputStats('w-old-1')).toHaveLength(0);
        expect(legacyStore.getTask('t-leg-0')?.workerId).toBe('w-old-1');

        // 3) PRAGMA foreign_keys remains enabled after legacy worker deletion.
        const checkDb = new DatabaseSync(dbPath);
        try {
          // Verify store didn't break normal operation; also check foreign_keys via another GridStore operation.
          legacyStore.createJob({
            id: 'j-post-prune',
            name: 'Post Prune',
            tasks: [{ id: 't-post', executor: 'builtin-demo', payload: {} }]
          });
          expect(legacyStore.deleteJob('j-post-prune', { force: true }).id).toBe('j-post-prune');
          expect(
            (checkDb.prepare("SELECT COUNT(*) AS cnt FROM tasks WHERE job_id = 'j-post-prune'").get() as { cnt: number }).cnt
          ).toBe(0);
        } finally {
          checkDb.close();
        }
      } finally {
        legacyStore.close();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('sets PRAGMA journal_size_limit and truncates WAL on close', () => {
    const dir = mkdtempSync(join(tmpdir(), 'tabgrid-wal-'));
    const dbPath = join(dir, 'wal.db');
    try {
      const db = openDatabase(dbPath);
      try {
        const limitRow = db.prepare('PRAGMA journal_size_limit').get() as {
          journal_size_limit: number;
        };
        expect(limitRow.journal_size_limit).toBe(67_108_864);
      } finally {
        db.close();
      }

      const walStore = new GridStore(dbPath);
      try {
        walStore.createJob({
          id: 'j-wal-check',
          name: 'WAL truncate test',
          tasks: [{ id: 't-wal-1', executor: 'builtin-demo', payload: {} }]
        });
      } finally {
        walStore.close();
      }

      const walPath = `${dbPath}-wal`;
      if (existsSync(walPath)) {
        expect(statSync(walPath).size).toBe(0);
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('enforces gpuExclusive mutual exclusion atomically in claimTask with allowConcurrent', () => {
    store.registerWorker({
      id: 'w-gpu-ex',
      name: 'Mac GPU Browser',
      capabilities: makeCaps({
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 512 * 1024 * 1024,
        gpuGflops: 1200,
        memoryGb: 32
      })
    });

    store.createJob({
      id: 'j-gpu-ex',
      name: 'Exclusive GPU job',
      tasks: [
        {
          id: 't-gex-1',
          executor: 'js-module',
          entrypoint: '/assets/g.mjs',
          requirements: { webgpu: true, gpuExclusive: true },
          payload: {}
        },
        {
          id: 't-gex-2',
          executor: 'js-module',
          entrypoint: '/assets/g.mjs',
          requirements: { webgpu: true, gpuExclusive: true },
          payload: {}
        },
        {
          id: 't-g-shared',
          executor: 'webgpu-compute',
          requirements: { webgpu: true },
          payload: {}
        }
      ]
    });

    // Claim first gpuExclusive task.
    const l1 = store.claimTask('w-gpu-ex', { allowConcurrent: true });
    expect(l1?.task.id).toBe('t-gex-1');

    // Second gpuExclusive OR non-exclusive GPU task must be blocked while t-gex-1 is leased.
    expect(store.claimTask('w-gpu-ex', { allowConcurrent: true })).toBeNull();
    expect(
      store.claimTask('w-gpu-ex', { allowConcurrent: true, preferredTaskId: 't-gex-2' })
    ).toBeNull();
    expect(
      store.claimTask('w-gpu-ex', { allowConcurrent: true, preferredTaskId: 't-g-shared' })
    ).toBeNull();

    // CPU task can still run concurrently alongside an active gpuExclusive task.
    store.createJob({
      id: 'j-cpu-alongside',
      name: 'CPU alongside GPU',
      tasks: [{ id: 't-cpu-ok', executor: 'builtin-demo', payload: {} }]
    });
    const lCpu = store.claimTask('w-gpu-ex', { allowConcurrent: true });
    expect(lCpu?.task.id).toBe('t-cpu-ok');

    // Completing t-gex-1 unblocks t-gex-2.
    expect(
      store.completeTask({
        workerId: 'w-gpu-ex',
        leaseToken: l1!.leaseToken,
        taskId: l1!.task.id,
        result: { ok: true }
      })
    ).not.toBeNull();
    const l2 = store.claimTask('w-gpu-ex', { allowConcurrent: true });
    expect(l2?.task.id).toBe('t-gex-2');
    expect(
      store.completeTask({
        workerId: 'w-gpu-ex',
        leaseToken: l2!.leaseToken,
        taskId: l2!.task.id,
        result: { ok: true }
      })
    ).not.toBeNull();
    expect(
      store.completeTask({
        workerId: 'w-gpu-ex',
        leaseToken: lCpu!.leaseToken,
        taskId: lCpu!.task.id,
        result: { ok: true }
      })
    ).not.toBeNull();

    // Reverse case: active non-exclusive GPU task blocks claiming a gpuExclusive task,
    // and selects a CPU variant when available.
    const lShared = store.claimTask('w-gpu-ex', { allowConcurrent: true });
    expect(lShared?.task.id).toBe('t-g-shared');

    store.createJob({
      id: 'j-gex-after-shared',
      name: 'Exclusive after shared',
      tasks: [
        {
          id: 't-gex-blocked',
          executor: 'js-module',
          entrypoint: '/assets/g.mjs',
          requirements: { webgpu: true, gpuExclusive: true },
          payload: {}
        }
      ]
    });
    expect(store.claimTask('w-gpu-ex', { allowConcurrent: true })).toBeNull();
    expect(
      store.claimTask('w-gpu-ex', { allowConcurrent: true, preferredTaskId: 't-gex-blocked' })
    ).toBeNull();

    store.createJob({
      id: 'j-variant-fallback',
      name: 'Variant CPU fallback',
      priority: 10,
      tasks: [
        {
          id: 't-var-1',
          executor: 'js-module',
          entrypoint: '/assets/v.mjs',
          payload: {},
          variants: [
            {
              id: 'v-gpu-ex',
              executor: 'js-module',
              entrypoint: '/assets/v_gpu.mjs',
              requirements: { webgpu: true, gpuExclusive: true }
            },
            {
              id: 'v-cpu',
              executor: 'builtin-demo',
              requirements: {}
            }
          ]
        }
      ]
    });
    const lVar = store.claimTask('w-gpu-ex', { allowConcurrent: true });
    expect(lVar?.task.id).toBe('t-var-1');
    expect(lVar?.task.selectedVariantId).toBe('v-cpu');
  });
});
