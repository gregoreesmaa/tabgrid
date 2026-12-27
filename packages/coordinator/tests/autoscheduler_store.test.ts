import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  ewmaStatsKey,
  type DeviceCapabilities,
  type GridEvent,
  type JobSpec,
  type SchedulingHints
} from '@tabgrid/protocol';
import { initSchema } from '../src/db.js';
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

describe('GridStore Makespan Auto-Scheduler & EWMA Engine', () => {
  let events: GridEvent[];
  let store: GridStore;
  const cleanups: Array<() => void> = [];

  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-12-27T10:00:00.000Z'));
    events = [];
    store = new GridStore(':memory:', {
      defaultLeaseMs: 60_000,
      workerOfflineMs: 90_000,
      onEvent: (ev) => events.push(ev)
    });
  });

  afterEach(() => {
    while (cleanups.length > 0) {
      cleanups.pop()!();
    }
    store.close();
    vi.useRealTimers();
  });

  it('migrates legacy schema idempotently and persists scheduling, variants, and selectedVariantId across reopen', () => {
    const dir = mkdtempSync(join(tmpdir(), 'tabgrid-autosched-db-'));
    cleanups.push(() => rmSync(dir, { recursive: true, force: true }));
    const dbPath = join(dir, 'legacy.db');

    // Create a pre-autoscheduler legacy database without the new columns/table.
    const rawDb = new DatabaseSync(dbPath);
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
        executor TEXT NOT NULL CHECK (executor IN ('js-module', 'wasm-kernel', 'webgpu-compute', 'onnx-runtime', 'builtin-demo')),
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
    initSchema(rawDb); // Idempotent second call.
    rawDb.close();

    const migratedStore = new GridStore(dbPath);
    migratedStore.registerWorker({
      id: 'w-migrate',
      capabilities: makeCaps({ webgpu: true, gpuGflops: 500 })
    });
    migratedStore.createJob({
      id: 'job-persist',
      name: 'Persisted Variants',
      defaultScheduling: { profile: 'gpu-infer', preferGpu: true },
      defaultVariants: [
        {
          id: 'v-webgpu',
          executor: 'webgpu-compute',
          entrypoint: '/wgsl/run.js',
          payload: { kernel: 'fp16' },
          requirements: { webgpu: true }
        }
      ],
      tasks: [
        {
          id: 't-persist',
          scheduling: { preferCachedAssets: true },
          payload: { shard: 7 }
        }
      ]
    });

    const lease = migratedStore.claimTask('w-migrate')!;
    expect(lease.task.selectedVariantId).toBe('v-webgpu');
    migratedStore.close();

    const reopened = new GridStore(dbPath);
    const job = reopened.getJob('job-persist')!;
    expect(job.defaultScheduling).toEqual({ profile: 'gpu-infer', preferGpu: true });
    expect(job.defaultVariants?.[0]?.id).toBe('v-webgpu');

    const task = reopened.getTask('t-persist')!;
    expect(task.scheduling).toEqual({ preferCachedAssets: true });
    expect(task.selectedVariantId).toBe('v-webgpu');
    expect(task.payload).toEqual({ kernel: 'fp16', shard: 7 });
    expect(task.entrypoint).toBe('/wgsl/run.js');
    reopened.close();
  }, 15_000);

  it('updates worker_throughput_stats EWMA atomically on completeTaskWithEvents and failTaskWithEvents', () => {
    store.registerWorker({
      id: 'w-ewma',
      capabilities: makeCaps({ cores: 8, cpuGflops: 120 })
    });

    store.createJob({
      id: 'job-ewma',
      name: 'EWMA Tracking',
      tasks: [
        {
          id: 't-fail-first',
          executor: 'wasm-kernel',
          entrypoint: 'matvec.wasm',
          payload: { profile: 'matvec-v1' },
          maxAttempts: 2
        },
        {
          id: 't-ok-1',
          executor: 'wasm-kernel',
          entrypoint: 'matvec.wasm',
          payload: { profile: 'matvec-v1' }
        },
        {
          id: 't-ok-2',
          executor: 'wasm-kernel',
          entrypoint: 'matvec.wasm',
          payload: { profile: 'matvec-v1' }
        }
      ]
    });

    // 1) Failure before any completion records fail_ewma = 0.25 with sample_count = 0.
    const l1 = store.claimTask('w-ewma', { preferredTaskId: 't-fail-first' })!;
    store.failTaskWithEvents({
      workerId: 'w-ewma',
      leaseToken: l1.leaseToken,
      error: 'transient',
      retryable: true,
      durationMs: 50
    });

    let rows = store.listWorkerThroughputStats('w-ewma');
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({
      workerId: 'w-ewma',
      executor: 'wasm-kernel',
      profile: 'matvec-v1',
      ewmaDurationMs: 0,
      sampleCount: 0,
      failEwma: 0.25
    });

    // 2) First real completion initializes ewma_duration_ms = 1000, sample_count = 1,
    //    and decays fail_ewma = 0.25 * 0.75 = 0.1875.
    const l2 = store.claimTask('w-ewma', { preferredTaskId: 't-ok-1' })!;
    store.completeTaskWithEvents({
      workerId: 'w-ewma',
      leaseToken: l2.leaseToken,
      result: { ok: true },
      durationMs: 1000
    });

    rows = store.listWorkerThroughputStats('w-ewma');
    expect(rows[0]!.ewmaDurationMs).toBe(1000);
    expect(rows[0]!.sampleCount).toBe(1);
    expect(rows[0]!.failEwma).toBeCloseTo(0.1875, 6);

    // 3) Second completion blends with alpha = 0.25: 1000 * 0.75 + 2000 * 0.25 = 1250.
    const l3 = store.claimTask('w-ewma', { preferredTaskId: 't-ok-2' })!;
    store.completeTaskWithEvents({
      workerId: 'w-ewma',
      leaseToken: l3.leaseToken,
      result: { ok: true },
      durationMs: 2000
    });

    rows = store.listWorkerThroughputStats('w-ewma');
    expect(rows[0]!.ewmaDurationMs).toBeCloseTo(1250, 6);
    expect(rows[0]!.sampleCount).toBe(2);
    expect(rows[0]!.failEwma).toBeCloseTo(0.1875 * 0.75, 6);

    // 4) Second failure updates fail_ewma = prev * 0.75 + 0.25 while preserving ewmaDurationMs & sampleCount.
    const lRetry = store.claimTask('w-ewma', { preferredTaskId: 't-fail-first' })!;
    store.failTaskWithEvents({
      workerId: 'w-ewma',
      leaseToken: lRetry.leaseToken,
      error: 'permanent',
      retryable: false,
      durationMs: 99
    });

    rows = store.listWorkerThroughputStats('w-ewma');
    expect(rows[0]!.ewmaDurationMs).toBeCloseTo(1250, 6);
    expect(rows[0]!.sampleCount).toBe(2);
    expect(rows[0]!.failEwma).toBeCloseTo(0.1875 * 0.75 * 0.75 + 0.25, 6);

    // 5) getEwmaStats() returns EwmaStatsMap keyed for scheduler_heuristics.
    const ewmaMap = store.getEwmaStats() as ReadonlyMap<string, { ewmaMs: number; sampleCount: number }>;
    const key = ewmaStatsKey('w-ewma', 'wasm-kernel', 'matvec-v1');
    expect(ewmaMap.get(key)?.ewmaMs).toBeCloseTo(1250, 6);
    expect(ewmaMap.get(key)?.sampleCount).toBe(2);
  });

  it('materializes heterogeneous TaskVariants across Python CLI and WebGPU browser workers on the same job', () => {
    store.registerWorker({
      id: 'w-python-cli',
      name: 'Workstation 4080S',
      capabilities: makeCaps({
        commandExec: true,
        nativeGpuBackends: ['cuda'],
        mlFrameworks: ['pytorch-cuda'],
        gpuGflops: 35_000,
        cores: 16,
        memoryGb: 64
      })
    });
    store.registerWorker({
      id: 'w-webgpu-tab',
      name: 'MacBook Safari WebGPU',
      capabilities: makeCaps({
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 1024 * 1024 * 1024,
        gpuGflops: 1_800,
        cores: 10,
        memoryGb: 16
      })
    });

    const commonAsset = {
      id: 'config',
      url: '/assets/config.json',
      sha256: '1111111111111111'
    };
    const ptWeights = {
      id: 'ckpt',
      url: '/assets/model.pt',
      sha256: '2222222222222222'
    };
    const onnxWeights = {
      id: 'onnx',
      url: '/assets/model.onnx',
      sha256: '3333333333333333'
    };

    const { tasks } = store.createJob({
      id: 'job-multi-variant',
      name: 'Hybrid Python + WebGPU Batch',
      defaultVariants: [
        {
          id: 'python-ml',
          executor: 'command',
          entrypoint: 'scripts/infer.py',
          payload: { command: 'python3', args: ['scripts/infer.py'], backend: 'cuda' },
          assets: [ptWeights],
          requirements: { requireCommand: true, requireNativeGpu: true },
          scheduling: { profile: 'python-ml' },
          speedMultiplier: 3.0
        },
        {
          id: 'webgpu-js',
          executor: 'js-module',
          entrypoint: '/runners/webgpu_infer.js',
          payload: { backend: 'webgpu', precision: 'fp16' },
          assets: [onnxWeights],
          requirements: { webgpu: true, shaderF16: true },
          scheduling: { profile: 'gpu-infer' },
          speedMultiplier: 1.0
        }
      ],
      tasks: [
        {
          id: 't-item-0',
          assets: [commonAsset],
          payload: { batchIndex: 0, backend: 'unresolved' }
        },
        {
          id: 't-item-1',
          assets: [commonAsset],
          payload: { batchIndex: 1, backend: 'unresolved' }
        }
      ]
    });

    expect(tasks).toHaveLength(2);
    expect(tasks[0]!.selectedVariantId).toBeUndefined();

    // Python CLI worker claims t-item-0 -> materializes 'python-ml' variant.
    events.length = 0;
    const pyLease = store.claimTask('w-python-cli')!;
    expect(pyLease.task.id).toBe('t-item-0');
    expect(pyLease.task.selectedVariantId).toBe('python-ml');
    expect(pyLease.task.executor).toBe('command');
    expect(pyLease.task.entrypoint).toBe('scripts/infer.py');
    expect(pyLease.task.payload).toEqual({
      batchIndex: 0,
      command: 'python3',
      args: ['scripts/infer.py'],
      backend: 'cuda'
    });
    expect(pyLease.task.assets).toEqual([commonAsset, ptWeights]);
    expect(
      events.some(
        (e) =>
          e.type === 'task.leased' &&
          e.data.taskId === 't-item-0' &&
          e.data.selectedVariantId === 'python-ml'
      )
    ).toBe(true);

    // WebGPU browser worker claims t-item-1 on the SAME job -> materializes 'webgpu-js' variant.
    const webLease = store.claimTask('w-webgpu-tab')!;
    expect(webLease.task.id).toBe('t-item-1');
    expect(webLease.task.selectedVariantId).toBe('webgpu-js');
    expect(webLease.task.executor).toBe('js-module');
    expect(webLease.task.entrypoint).toBe('/runners/webgpu_infer.js');
    expect(webLease.task.payload).toEqual({
      batchIndex: 1,
      backend: 'webgpu',
      precision: 'fp16'
    });
    expect(webLease.task.assets).toEqual([commonAsset, onnxWeights]);
  });

  it('holds the last GPU task from a 1.52 GFLOPS straggler when a 1460 GFLOPS fast worker is idle or soon-free, and releases on maxHoldMs or fast offline', () => {
    store.registerWorker({
      id: 'w-slow',
      name: 'Slow SwiftShader Tab',
      capabilities: makeCaps({
        webgpu: true,
        allowSoftwareWebGpu: true,
        gpuGflops: 1.52,
        cores: 2,
        memoryGb: 4
      } as Partial<DeviceCapabilities>)
    });
    store.registerWorker({
      id: 'w-fast',
      name: 'Fast WebGPU Desktop',
      capabilities: makeCaps({
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 2 * 1024 * 1024 * 1024,
        gpuGflops: 1460,
        cores: 16,
        memoryGb: 32
      })
    });

    const schedWithCap = {
      allowStragglerHold: true,
      maxHoldMs: 5_000
    } as unknown as SchedulingHints;

    store.createJob({
      id: 'job-tail',
      name: 'Tail GPU Work',
      tasks: [
        {
          id: 't-gpu-busy',
          executor: 'webgpu-compute',
          payload: { estimatedGflop: 200 },
          requirements: { webgpu: true, allowSoftwareWebGpu: true },
          scheduling: schedWithCap,
          priority: 10
        },
        {
          id: 't-gpu-last',
          executor: 'webgpu-compute',
          payload: { estimatedGflop: 100 },
          requirements: { webgpu: true, allowSoftwareWebGpu: true },
          scheduling: schedWithCap,
          priority: 5
        }
      ]
    });

    // 1) Fast worker claims the first GPU task, becoming busy (soon-free: ~137 ms ETA).
    const fastLease = store.claimTask('w-fast')!;
    expect(fastLease.task.id).toBe('t-gpu-busy');

    // Slow worker tries to steal the last GPU task while fast worker is soon-free -> HELD!
    expect(store.claimTask('w-slow')).toBeNull();

    // Fast worker completes its task and immediately claims t-gpu-last.
    store.completeTaskWithEvents({
      workerId: 'w-fast',
      leaseToken: fastLease.leaseToken,
      result: { ok: true },
      durationMs: 140
    });
    const fastLast = store.claimTask('w-fast')!;
    expect(fastLast.task.id).toBe('t-gpu-last');
    store.completeTaskWithEvents({
      workerId: 'w-fast',
      leaseToken: fastLast.leaseToken,
      result: { ok: true },
      durationMs: 70
    });

    // 2) Starvation guard test: new tail task with fast worker idle -> held initially,
    //    then released once maxHoldMs (5_000 ms) elapses.
    store.createJob({
      id: 'job-starve',
      name: 'Starvation Guard',
      tasks: [
        {
          id: 't-starve',
          executor: 'webgpu-compute',
          payload: { estimatedGflop: 100 },
          requirements: { webgpu: true, allowSoftwareWebGpu: true },
          scheduling: schedWithCap
        }
      ]
    });

    expect(store.claimTask('w-slow')).toBeNull();
    vi.advanceTimersByTime(4_000);
    store.heartbeatWorker('w-fast');
    store.heartbeatWorker('w-slow');
    expect(store.claimTask('w-slow')).toBeNull();

    vi.advanceTimersByTime(1_001); // Total 5_001 ms >= maxHoldMs (5_000 ms)
    store.heartbeatWorker('w-fast');
    store.heartbeatWorker('w-slow');
    const starvedLease = store.claimTask('w-slow')!;
    expect(starvedLease.task.id).toBe('t-starve');
    store.completeTaskWithEvents({
      workerId: 'w-slow',
      leaseToken: starvedLease.leaseToken,
      result: { ok: true },
      durationMs: 65_000
    });

    // 3) Fast worker offline release test: held while fast worker is online,
    //    immediately claimable once fast worker goes offline.
    store.createJob({
      id: 'job-offline-release',
      name: 'Offline Release',
      tasks: [
        {
          id: 't-off-rel',
          executor: 'webgpu-compute',
          payload: { estimatedGflop: 100 },
          requirements: { webgpu: true, allowSoftwareWebGpu: true },
          scheduling: schedWithCap
        }
      ]
    });

    expect(store.claimTask('w-slow')).toBeNull();
    store.setWorkerOffline('w-fast');
    const releasedLease = store.claimTask('w-slow')!;
    expect(releasedLease.task.id).toBe('t-off-rel');
  });

  it('replaces cachedAssetHashes authoritatively on heartbeatWorker, clears on [], preserves on undefined, and breaks ties toward hot SHA-256 asset workers', () => {
    const hashA = 'aaaa1111bbbb2222cccc3333dddd4444';
    const hashB = 'eeee5555ffff66660000777711118888';

    store.registerWorker({
      id: 'w-cache-1',
      capabilities: makeCaps({ cores: 8, cachedAssetHashes: [hashA] })
    });
    store.registerWorker({
      id: 'w-cache-2',
      capabilities: makeCaps({ cores: 8 })
    });

    // Authoritative replacement via top-level cachedAssetHashes (mixed case).
    const hb1 = store.heartbeatWorker('w-cache-1', {
      cachedAssetHashes: [hashB.toUpperCase()]
    })!;
    expect(hb1.worker.capabilities.cachedAssetHashes).toEqual([hashB]);

    // Subsequent heartbeat without cachedAssetHashes preserves existing cached hashes.
    const hb1Again = store.heartbeatWorker('w-cache-1', {
      capabilities: makeCaps({ cores: 8 })
    })!;
    expect(hb1Again.worker.capabilities.cachedAssetHashes).toEqual([hashB]);

    // Authoritative replacement via capabilities.cachedAssetHashes on worker 2, then clear via [].
    const hb2 = store.heartbeatWorker('w-cache-2', {
      capabilities: makeCaps({ cores: 8, cachedAssetHashes: [hashA] })
    })!;
    expect(hb2.worker.capabilities.cachedAssetHashes).toEqual([hashA]);
    const hb2Cleared = store.heartbeatWorker('w-cache-2', {
      cachedAssetHashes: []
    })!;
    expect(hb2Cleared.worker.capabilities.cachedAssetHashes).toEqual([]);

    store.createJob({
      id: 'job-cache',
      name: 'Cache Affinity Tie-Break',
      tasks: [
        {
          id: 't-cold',
          executor: 'wasm-kernel',
          payload: { item: 1 },
          assets: [
            {
              id: 'cold-model',
              url: '/assets/cold.bin',
              sha256: '9999999999999999',
              sizeBytes: 16 * 1024 * 1024
            }
          ]
        },
        {
          id: 't-hot-b',
          executor: 'wasm-kernel',
          payload: { item: 2 },
          assets: [
            {
              id: 'hot-model-b',
              url: '/assets/hot-b.bin',
              sha256: hashB,
              sizeBytes: 16 * 1024 * 1024
            }
          ]
        }
      ]
    });

    // w-cache-1 has hashB cached, so it picks t-hot-b over t-cold at equal priority.
    const grant = store.claimTask('w-cache-1')!;
    expect(grant.task.id).toBe('t-hot-b');
  });

  it('expands WorkloadProfile defaults during claimTask', () => {
    store.registerWorker({
      id: 'w-low-mem',
      capabilities: makeCaps({ webgpu: false, memoryGb: 2 })
    });
    store.registerWorker({
      id: 'w-high-mem',
      capabilities: makeCaps({ webgpu: true, memoryGb: 16 })
    });

    store.createJob({
      id: 'job-profile',
      name: 'Profile Expansion',
      tasks: [
        {
          id: 't-heavy',
          executor: 'js-module',
          payload: {},
          scheduling: { profile: 'cpu-heavy' }
        },
        {
          id: 't-infer',
          executor: 'js-module',
          payload: {},
          scheduling: { profile: 'gpu-infer' }
        }
      ]
    });

    // cpu-heavy expands to minMemoryGb: 4 and gpu-infer expands to webgpu: true,
    // so w-low-mem (webgpu: false, memoryGb: 2) cannot claim either task.
    expect(store.claimTask('w-low-mem')).toBeNull();
    const firstHighLease = store.claimTask('w-high-mem')!;
    store.completeTaskWithEvents({
      workerId: 'w-high-mem',
      leaseToken: firstHighLease.leaseToken,
      result: { ok: true }
    });
    const secondHighLease = store.claimTask('w-high-mem')!;
    expect(new Set([firstHighLease.task.id, secondHighLease.task.id])).toEqual(
      new Set(['t-heavy', 't-infer'])
    );
  });

  it('computes accurate makespan plans via planJobMakespan() over live fleet and EWMA stats', () => {
    store.registerWorker({
      id: 'w-plan-slow',
      capabilities: makeCaps({
        webgpu: true,
        allowSoftwareWebGpu: true,
        gpuGflops: 1.52,
        cores: 2,
        memoryGb: 4
      } as Partial<DeviceCapabilities>)
    });
    store.registerWorker({
      id: 'w-plan-fast',
      capabilities: makeCaps({
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 2 * 1024 * 1024 * 1024,
        gpuGflops: 1460,
        cores: 16,
        memoryGb: 32
      })
    });

    const jobSpec: JobSpec = {
      name: 'Planned GPU Sweep',
      tasks: Array.from({ length: 8 }, (_, idx) => ({
        key: `shard-${idx}`,
        executor: 'webgpu-compute' as const,
        payload: { shard: idx, estimatedGflop: 100 },
        requirements: { webgpu: true, allowSoftwareWebGpu: true }
      }))
    };

    const plan = store.planJobMakespan(jobSpec);
    expect(plan.scheduledTaskCount).toBe(8);
    expect(plan.unschedulableTaskKeys).toEqual([]);
    expect(plan.workerAssignments).toHaveLength(8);
    expect(plan.stragglerHolds.length).toBeGreaterThan(0);
    expect(plan.predictedMakespanMs).toBeGreaterThan(0);
    expect(plan.fifoMakespanMs).toBeGreaterThan(plan.predictedMakespanMs);
    expect(plan.speedupRatio).toBeGreaterThan(1.5);
    // All 8 fast ~68ms GPU tasks should be assigned to w-plan-fast rather than stolen by 65s slow tab.
    expect(
      plan.workerAssignments.every((a) => a.workerId === 'w-plan-fast')
    ).toBe(true);
  });

  it('restores base task fields on every requeue/retry path so multi-variant retry never leaks prior variant payload/assets/entrypoint', () => {
    store.registerWorker({
      id: 'w-py',
      capabilities: makeCaps({
        commandExec: true,
        nativeGpuBackends: ['cuda'],
        mlFrameworks: ['pytorch-cuda'],
        gpuGflops: 35_000,
        cores: 16,
        memoryGb: 64
      })
    });
    store.registerWorker({
      id: 'w-web',
      capabilities: makeCaps({
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 1024 * 1024 * 1024,
        gpuGflops: 1_800,
        cores: 10,
        memoryGb: 16
      })
    });

    const baseAsset = { id: 'shared', url: '/assets/shared.json', sha256: '11111111' };
    const pyAsset = { id: 'pt', url: '/assets/model.pt', sha256: '22222222' };
    const webAsset = { id: 'onnx', url: '/assets/model.onnx', sha256: '33333333' };

    const variants = [
      {
        id: 'variant-python',
        executor: 'command' as const,
        entrypoint: 'scripts/py_only.py',
        payload: { command: 'python3', pyOnlyFlag: true, backend: 'cuda' },
        assets: [pyAsset],
        requirements: { requireCommand: true, requireNativeGpu: true },
        speedMultiplier: 3.0
      },
      {
        id: 'variant-webgpu',
        executor: 'js-module' as const,
        payload: { backend: 'webgpu', precision: 'fp16' },
        assets: [webAsset],
        requirements: { webgpu: true, shaderF16: true },
        speedMultiplier: 1.0
      }
    ];

    // 1) failTaskWithEvents requeue path (with taskSpec.payload and entrypoint omitted).
    store.createJob({
      id: 'job-retry-fail',
      name: 'Retry Variants Fail',
      defaultAssets: [baseAsset],
      defaultVariants: variants,
      tasks: [{ id: 't-fail-requeue', maxAttempts: 3 }]
    });

    const pyLease = store.claimTask('w-py')!;
    expect(pyLease.task.selectedVariantId).toBe('variant-python');
    expect(pyLease.task.executor).toBe('command');
    expect(pyLease.task.entrypoint).toBe('scripts/py_only.py');
    expect(pyLease.task.payload).toEqual({ command: 'python3', pyOnlyFlag: true, backend: 'cuda' });
    expect(pyLease.task.assets).toEqual([baseAsset, pyAsset]);

    // Fail task on Python worker (retryable -> requeued).
    store.failTaskWithEvents({
      workerId: 'w-py',
      leaseToken: pyLease.leaseToken,
      error: 'cuda oom',
      retryable: true
    });

    // Requeued task on DB must be restored to base fields with selectedVariantId cleared.
    const requeuedRow = store.getTask('t-fail-requeue')!;
    expect(requeuedRow.status).toBe('pending');
    expect(requeuedRow.selectedVariantId).toBeUndefined();
    expect(requeuedRow.entrypoint).toBeUndefined();
    expect(requeuedRow.payload).toEqual({});
    expect(requeuedRow.assets).toEqual([baseAsset]);

    // WebGPU browser claims retried task -> clean Variant B with ZERO Variant A leakage!
    const webLease = store.claimTask('w-web')!;
    expect(webLease.task.id).toBe('t-fail-requeue');
    expect(webLease.task.selectedVariantId).toBe('variant-webgpu');
    expect(webLease.task.executor).toBe('js-module');
    expect(webLease.task.entrypoint).toBeUndefined();
    expect(webLease.task.payload).toEqual({ backend: 'webgpu', precision: 'fp16' });
    expect('pyOnlyFlag' in webLease.task.payload).toBe(false);
    expect('command' in webLease.task.payload).toBe(false);
    expect(webLease.task.assets).toEqual([baseAsset, webAsset]);

    // Complete job so next sub-tests claim cleanly.
    store.completeTaskWithEvents({
      workerId: 'w-web',
      leaseToken: webLease.leaseToken,
      result: { ok: true }
    });

    // 2) reapExpiredWithEvents, releaseWorkerLeasedTasks (setWorkerOffline), and manual retryTaskWithEvents.
    store.createJob({
      id: 'job-retry-other-paths',
      name: 'Retry Variants Other Paths',
      defaultAssets: [baseAsset],
      defaultVariants: variants,
      tasks: [{ id: 't-other', payload: { item: 42 }, maxAttempts: 4 }]
    });

    // Path A: reapExpiredWithEvents lease expiry.
    const pyLease2 = store.claimTask('w-py')!;
    expect(pyLease2.task.selectedVariantId).toBe('variant-python');
    vi.advanceTimersByTime(61_000);
    store.heartbeatWorker('w-web');
    const reaped = store.reapExpiredWithEvents();
    expect(reaped.expiredTasks).toContain('t-other');
    const afterReap = store.getTask('t-other')!;
    expect(afterReap.selectedVariantId).toBeUndefined();
    expect(afterReap.entrypoint).toBeUndefined();
    expect(afterReap.payload).toEqual({ item: 42 });
    expect(afterReap.assets).toEqual([baseAsset]);

    // Path B: setWorkerOffline -> releaseWorkerLeasedTasks.
    store.heartbeatWorker('w-py');
    const pyLease3 = store.claimTask('w-py')!;
    expect(pyLease3.task.selectedVariantId).toBe('variant-python');
    store.setWorkerOffline('w-py');
    const afterOffline = store.getTask('t-other')!;
    expect(afterOffline.selectedVariantId).toBeUndefined();
    expect(afterOffline.payload).toEqual({ item: 42 });

    // Path C: terminal failure -> manual retryTaskWithEvents -> WebGPU worker claims cleanly.
    store.registerWorker({
      id: 'w-py',
      capabilities: makeCaps({
        commandExec: true,
        nativeGpuBackends: ['cuda'],
        mlFrameworks: ['pytorch-cuda'],
        gpuGflops: 35_000,
        cores: 16,
        memoryGb: 64
      })
    });
    const pyLease4 = store.claimTask('w-py')!;
    store.failTaskWithEvents({
      workerId: 'w-py',
      leaseToken: pyLease4.leaseToken,
      error: 'fatal python crash',
      retryable: false
    });
    expect(store.getTask('t-other')!.status).toBe('failed');

    store.retryTaskWithEvents('t-other');
    const afterManualRetry = store.getTask('t-other')!;
    expect(afterManualRetry.status).toBe('pending');
    expect(afterManualRetry.selectedVariantId).toBeUndefined();
    expect(afterManualRetry.entrypoint).toBeUndefined();
    expect(afterManualRetry.payload).toEqual({ item: 42 });
    expect(afterManualRetry.assets).toEqual([baseAsset]);

    // Take Python offline so WebGPU claims the manually retried task.
    store.setWorkerOffline('w-py');
    const webLeaseAfterRetry = store.claimTask('w-web')!;
    expect(webLeaseAfterRetry.task.selectedVariantId).toBe('variant-webgpu');
    expect(webLeaseAfterRetry.task.payload).toEqual({ item: 42, backend: 'webgpu', precision: 'fp16' });
    expect('pyOnlyFlag' in webLeaseAfterRetry.task.payload).toBe(false);
    expect(webLeaseAfterRetry.task.assets).toEqual([baseAsset, webAsset]);
  });

  it('never leaks row.payload_json across tasks in resolveCache when task 0 is held and task 1 is claimed', () => {
    store.registerWorker({
      id: 'w-slow-cache',
      capabilities: makeCaps({
        webgpu: true,
        allowSoftwareWebGpu: true,
        gpuGflops: 1.52,
        cores: 2,
        memoryGb: 4
      } as Partial<DeviceCapabilities>)
    });
    store.registerWorker({
      id: 'w-fast-cache',
      capabilities: makeCaps({
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 2 * 1024 * 1024 * 1024,
        gpuGflops: 1460,
        cores: 16,
        memoryGb: 32
      })
    });

    // Both tasks share identical executor, entrypoint, requirements, assets, scheduling, and variants,
    // differing ONLY in payload_json.
    // Task 0 has high estimatedGflop -> held from w-slow-cache;
    // Task 1 has tiny estimatedGflop (< 500ms ETA on w-slow-cache) -> NOT held, claimed by w-slow-cache.
    store.createJob({
      id: 'job-cache-payload',
      name: 'ResolveCache Payload Isolation',
      defaultVariants: [
        {
          id: 'wgsl-v1',
          executor: 'webgpu-compute',
          entrypoint: '/wgsl/shard.js',
          payload: { kernel: 'v1' },
          requirements: { webgpu: true, allowSoftwareWebGpu: true },
          scheduling: { allowStragglerHold: true, maxHoldMs: 5_000 } as SchedulingHints
        }
      ],
      tasks: [
        {
          id: 't-shard-0',
          payload: { shard: 0, estimatedGflop: 200 }
        },
        {
          id: 't-shard-1',
          payload: { shard: 1, estimatedGflop: 0.2 }
        }
      ]
    });

    const slowLease = store.claimTask('w-slow-cache')!;
    expect(slowLease.task.id).toBe('t-shard-1');
    expect(slowLease.task.payload).toEqual({
      shard: 1,
      estimatedGflop: 0.2,
      kernel: 'v1'
    });

    const fastLease = store.claimTask('w-fast-cache')!;
    expect(fastLease.task.id).toBe('t-shard-0');
    expect(fastLease.task.payload).toEqual({
      shard: 0,
      estimatedGflop: 200,
      kernel: 'v1'
    });
  });

  it('stages taskHoldStartMs across transaction rollback, deletes on pruneJobs, and sweeps stale entries in reapExpiredWithEvents', () => {
    store.registerWorker({
      id: 'w-slow-hold',
      capabilities: makeCaps({
        webgpu: true,
        allowSoftwareWebGpu: true,
        gpuGflops: 1.52,
        cores: 2,
        memoryGb: 4
      } as Partial<DeviceCapabilities>)
    });
    store.registerWorker({
      id: 'w-fast-hold',
      capabilities: makeCaps({
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 2 * 1024 * 1024 * 1024,
        gpuGflops: 1460,
        cores: 16,
        memoryGb: 32
      })
    });

    const holdMap = (store as unknown as { taskHoldStartMs: Map<string, number> }).taskHoldStartMs;

    store.createJob({
      id: 'job-hold-cleanup',
      name: 'Hold Map Lifecycle',
      tasks: [
        {
          id: 't-hold-1',
          executor: 'webgpu-compute',
          payload: { estimatedGflop: 100 },
          requirements: { webgpu: true, allowSoftwareWebGpu: true },
          scheduling: { allowStragglerHold: true, maxHoldMs: 5_000 } as SchedulingHints
        }
      ]
    });

    // If runInTransaction throws, taskHoldStartMs must NOT be mutated.
    const origRun = (store as unknown as { runInTransaction: <T>(fn: () => T) => T }).runInTransaction;
    (store as unknown as { runInTransaction: <T>(fn: () => T) => T }).runInTransaction = function <T>(
      fn: () => T
    ): T {
      return origRun.call(this, () => {
        fn();
        throw new Error('simulated rollback');
      });
    };
    expect(() => store.claimTask('w-slow-hold')).toThrow('simulated rollback');
    expect(holdMap.size).toBe(0);
    (store as unknown as { runInTransaction: <T>(fn: () => T) => T }).runInTransaction = origRun;

    // Normal committed hold adds to taskHoldStartMs.
    expect(store.claimTask('w-slow-hold')).toBeNull();
    expect(holdMap.has('t-hold-1')).toBe(true);

    // Non-pending/stale entry swept by reapExpiredWithEvents().
    holdMap.set('non-existent-task', Date.now() - 1_000);
    store.reapExpiredWithEvents();
    expect(holdMap.has('non-existent-task')).toBe(false);
    // Still-pending t-hold-1 stays tracked.
    expect(holdMap.has('t-hold-1')).toBe(true);

    // Cancel and prune job -> pruneJobs deletes pruned task IDs from taskHoldStartMs.
    // First re-insert into holdMap simulating a stale entry that wasn't cleared, then pruneJobs.
    store.cancelJob('job-hold-cleanup');
    holdMap.set('t-hold-1', Date.now());
    const pruned = store.pruneJobs({ statuses: ['cancelled'] });
    expect(pruned.deletedJobIds).toEqual(['job-hold-cleanup']);
    expect(holdMap.has('t-hold-1')).toBe(false);
  });

  it('passes workerOfflineMs as staleHeartbeatMs and caps worker_throughput_stats at 128 rows per worker in reapExpiredWithEvents', () => {
    const customStore = new GridStore(':memory:', {
      defaultLeaseMs: 60_000,
      workerOfflineMs: 10_000
    });
    cleanups.push(() => customStore.close());

    customStore.registerWorker({
      id: 'w-custom-slow',
      capabilities: makeCaps({
        webgpu: true,
        allowSoftwareWebGpu: true,
        gpuGflops: 1.52,
        cores: 2,
        memoryGb: 4
      } as Partial<DeviceCapabilities>)
    });
    customStore.registerWorker({
      id: 'w-custom-fast',
      capabilities: makeCaps({
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 2 * 1024 * 1024 * 1024,
        gpuGflops: 1460,
        cores: 16,
        memoryGb: 32
      })
    });

    // Advance 5_000ms (fast worker still fresh under 10_000ms workerOfflineMs) -> slow is held.
    vi.advanceTimersByTime(5_000);
    customStore.heartbeatWorker('w-custom-slow');
    customStore.createJob({
      id: 'job-stale-hb',
      name: 'Stale Heartbeat Alignment',
      tasks: [
        {
          id: 't-stale-1',
          executor: 'webgpu-compute',
          payload: { estimatedGflop: 100 },
          requirements: { webgpu: true, allowSoftwareWebGpu: true }
        }
      ]
    });
    expect(customStore.claimTask('w-custom-slow')).toBeNull();

    // Advance another 6_000ms (fast heartbeat now 11_000ms old > workerOfflineMs 10_000ms).
    // Even before reapExpired marks fast offline, listSchedulerWorkerViews excludes it AND
    // simulateJobMakespan uses staleHeartbeatMs = workerOfflineMs (10_000ms).
    vi.advanceTimersByTime(6_000);
    customStore.heartbeatWorker('w-custom-slow');
    const plan = customStore.planJobMakespan({
      name: 'Stale Plan',
      tasks: [
        {
          key: 'p0',
          executor: 'webgpu-compute',
          payload: { estimatedGflop: 100 },
          requirements: { webgpu: true, allowSoftwareWebGpu: true }
        }
      ]
    });
    expect(plan.workerAssignments[0]!.workerId).toBe('w-custom-slow');

    // Cap worker_throughput_stats at 128 rows per worker keeping newest updated_at.
    const tasks = Array.from({ length: 135 }, (_, idx) => ({
      id: `t-cap-${idx}`,
      executor: 'wasm-kernel' as const,
      payload: { profile: `prof-${String(idx).padStart(3, '0')}` }
    }));
    customStore.createJob({
      id: 'job-stats-cap',
      name: 'Stats Cap',
      tasks
    });
    for (let idx = 0; idx < 135; idx++) {
      vi.advanceTimersByTime(10);
      const lease = customStore.claimTask('w-custom-slow', {
        preferredTaskId: `t-cap-${idx}`
      })!;
      customStore.completeTaskWithEvents({
        workerId: 'w-custom-slow',
        leaseToken: lease.leaseToken,
        result: { ok: true },
        durationMs: 50 + idx
      });
    }
    expect(customStore.listWorkerThroughputStats('w-custom-slow')).toHaveLength(135);

    customStore.reapExpiredWithEvents();
    const capped = customStore.listWorkerThroughputStats('w-custom-slow');
    expect(capped).toHaveLength(128);
    const profiles = new Set(capped.map((r) => r.profile));
    for (let idx = 0; idx < 7; idx++) {
      expect(profiles.has(`prof-${String(idx).padStart(3, '0')}`)).toBe(false);
    }
    for (let idx = 7; idx < 135; idx++) {
      expect(profiles.has(`prof-${String(idx).padStart(3, '0')}`)).toBe(true);
    }
  });
});
