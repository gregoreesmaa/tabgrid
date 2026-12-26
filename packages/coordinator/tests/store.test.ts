import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DeviceCapabilities, GridEvent } from '@tabgrid/protocol';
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
  });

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
      tags: ['Cluster', 'Fast', 'eu-north']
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
});
