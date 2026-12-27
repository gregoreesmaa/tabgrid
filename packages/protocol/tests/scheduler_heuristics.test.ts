import { describe, expect, it } from 'vitest';
import {
  estimateTaskDurationMs,
  ewmaStatsKey,
  findSpeculativeBackupCandidate,
  isEligibleOnlineWorker,
  shouldHoldForFasterWorker,
  simulateJobMakespan,
  taskProfileKey,
  workerLaneCapacity,
  type EwmaDurationStat,
  type SchedulerTaskInput,
  type SchedulerWorkerView
} from '../src/scheduler_heuristics.js';

function createRealEightNodeFleet(
  overrides: Partial<Record<string, Partial<SchedulerWorkerView>>> = {}
): SchedulerWorkerView[] {
  const nowMs = 1_700_000_000_000;
  const baseFleet: SchedulerWorkerView[] = [
    {
      id: 'telkutaga',
      name: 'telkutaga (RTX 4080 SUPER)',
      status: 'online',
      lastHeartbeatAt: nowMs,
      maxLanes: 1,
      networkRttMs: 1,
      estBandwidthBps: 500 * 1024 * 1024,
      capabilities: {
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 4 * 1024 * 1024 * 1024,
        wasmSimd: true,
        cores: 16,
        memoryGb: 64,
        opfs: true,
        wakeLock: true,
        platform: 'windows',
        gpuVendor: 'nvidia',
        gpuRenderer: 'NVIDIA GeForce RTX 4080 SUPER',
        cpuGflops: 160,
        gpuGflops: 46_000,
        nativeGpuBackends: ['cuda'],
        mlFrameworks: ['pytorch-cuda', 'onnxruntime'],
        commandExec: true,
        tags: ['desktop', 'cuda', 'gpu', 'cli']
      }
    },
    {
      id: 'Macos-Node-g06v',
      name: 'Macos-Node-g06v (Apple Silicon)',
      status: 'online',
      lastHeartbeatAt: nowMs,
      maxLanes: 1,
      networkRttMs: 4,
      estBandwidthBps: 120 * 1024 * 1024,
      capabilities: {
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 2 * 1024 * 1024 * 1024,
        wasmSimd: true,
        cores: 10,
        memoryGb: 16,
        opfs: true,
        wakeLock: true,
        platform: 'macos',
        gpuVendor: 'apple',
        gpuRenderer: 'Apple M2 Pro',
        cpuGflops: 90,
        gpuGflops: 3_400,
        nativeGpuBackends: ['metal', 'mps', 'mlx'],
        tags: ['macos', 'apple-silicon', 'gpu']
      }
    },
    {
      id: 'Macos-Node-v9lm',
      name: 'Macos-Node-v9lm (Apple Silicon)',
      status: 'online',
      lastHeartbeatAt: nowMs,
      maxLanes: 1,
      networkRttMs: 5,
      estBandwidthBps: 100 * 1024 * 1024,
      capabilities: {
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 1024 * 1024 * 1024,
        wasmSimd: true,
        cores: 8,
        memoryGb: 8,
        opfs: true,
        wakeLock: true,
        platform: 'macos',
        gpuVendor: 'apple',
        gpuRenderer: 'Apple M1',
        cpuGflops: 65,
        gpuGflops: 1_460,
        nativeGpuBackends: ['metal', 'mps'],
        tags: ['macos', 'apple-silicon', 'gpu']
      }
    },
    {
      id: 'Ios-Node-at3m',
      name: 'Ios-Node-at3m (iOS <= 32 MB)',
      status: 'online',
      lastHeartbeatAt: nowMs,
      maxLanes: 1,
      networkRttMs: 12,
      estBandwidthBps: 40 * 1024 * 1024,
      capabilities: {
        webgpu: true,
        shaderF16: true,
        maxBufferSize: 256 * 1024 * 1024,
        wasmSimd: true,
        cores: 6,
        memoryGb: 4,
        opfs: true,
        wakeLock: false,
        platform: 'ios',
        gpuVendor: 'apple',
        gpuRenderer: 'Apple A15 GPU',
        cpuGflops: 28,
        gpuGflops: 268.4,
        maxAssetBytes: 32 * 1024 * 1024,
        tags: ['ios', 'mobile']
      }
    },
    {
      id: 'Linux-Node-c2gl',
      name: 'Linux-Node-c2gl (SwiftShader / 8-core WASM)',
      status: 'online',
      lastHeartbeatAt: nowMs,
      maxLanes: 1,
      networkRttMs: 3,
      estBandwidthBps: 100 * 1024 * 1024,
      capabilities: {
        webgpu: true,
        shaderF16: false,
        maxBufferSize: 256 * 1024 * 1024,
        wasmSimd: true,
        cores: 8,
        memoryGb: 16,
        opfs: true,
        wakeLock: false,
        platform: 'linux',
        gpuVendor: 'google',
        gpuRenderer: 'Google SwiftShader (llvmpipe)',
        cpuGflops: 48,
        gpuGflops: 1.52,
        tags: ['linux', 'wasm']
      }
    },
    {
      id: 'tower-cpu',
      name: 'tower-cpu',
      status: 'online',
      lastHeartbeatAt: nowMs,
      maxLanes: 2,
      networkRttMs: 2,
      estBandwidthBps: 125 * 1024 * 1024,
      capabilities: {
        webgpu: false,
        shaderF16: false,
        maxBufferSize: 0,
        wasmSimd: true,
        cores: 16,
        memoryGb: 32,
        opfs: true,
        wakeLock: false,
        platform: 'linux',
        gpuVendor: '',
        gpuRenderer: '',
        cpuGflops: 88,
        tags: ['cpu-only', 'desktop']
      }
    },
    {
      id: 'ralphs-server-cli',
      name: 'ralphs-server-cli',
      status: 'online',
      lastHeartbeatAt: nowMs,
      maxLanes: 2,
      networkRttMs: 4,
      estBandwidthBps: 125 * 1024 * 1024,
      capabilities: {
        webgpu: false,
        shaderF16: false,
        maxBufferSize: 0,
        wasmSimd: true,
        cores: 8,
        memoryGb: 16,
        opfs: false,
        wakeLock: false,
        platform: 'linux',
        gpuVendor: '',
        gpuRenderer: '',
        cpuGflops: 42,
        commandExec: true,
        tags: ['cli', 'cpu-only']
      }
    },
    {
      id: 'rpi5',
      name: 'rpi5',
      status: 'online',
      lastHeartbeatAt: nowMs,
      maxLanes: 1,
      networkRttMs: 8,
      estBandwidthBps: 50 * 1024 * 1024,
      capabilities: {
        webgpu: false,
        shaderF16: false,
        maxBufferSize: 0,
        wasmSimd: true,
        cores: 4,
        memoryGb: 8,
        opfs: false,
        wakeLock: false,
        platform: 'linux',
        gpuVendor: '',
        gpuRenderer: '',
        cpuGflops: 12,
        tags: ['arm', 'sbc']
      }
    }
  ];

  return baseFleet.map((w) => ({
    ...w,
    ...(overrides[w.id] ?? {})
  }));
}

describe('scheduler_heuristics helpers & eligibility', () => {
  it('builds deterministic EWMA and task profile keys', () => {
    expect(ewmaStatsKey('telkutaga', 'webgpu-compute', 'matmul-f16')).toBe(
      'telkutaga::webgpu-compute::matmul-f16'
    );
    expect(ewmaStatsKey('rpi5', 'wasm-kernel')).toBe('rpi5::wasm-kernel::default');

    expect(
      taskProfileKey({
        executor: 'webgpu-compute',
        entrypoint: 'runKernel',
        payload: { profile: 'custom-prof' }
      })
    ).toBe('custom-prof');
    expect(
      taskProfileKey({
        executor: 'wasm-kernel',
        entrypoint: 'fft.wasm',
        payload: {}
      })
    ).toBe('fft.wasm');
    expect(
      taskProfileKey({
        executor: 'command',
        payload: { command: 'python' }
      })
    ).toBe('cmd:python');
    expect(taskProfileKey({ executor: 'js-module', payload: {} })).toBe('default');
  });

  it('computes workerLaneCapacity with gpuExclusive override', () => {
    const [telkutaga, , , , , towerCpu] = createRealEightNodeFleet({
      telkutaga: { maxLanes: 4 }
    });
    expect(
      workerLaneCapacity(telkutaga!, {
        executor: 'wasm-kernel',
        requirements: {}
      })
    ).toBe(4);
    expect(
      workerLaneCapacity(telkutaga!, {
        executor: 'webgpu-compute',
        requirements: { gpuExclusive: true }
      })
    ).toBe(1);
    expect(
      workerLaneCapacity(towerCpu!, {
        executor: 'js-module'
      })
    ).toBe(2);
  });

  it('checks worker online status, heartbeat freshness, executor, and maxAssetBytes', () => {
    const nowMs = 1_700_000_000_000;
    const fleet = createRealEightNodeFleet();
    const iosNode = fleet.find((w) => w.id === 'Ios-Node-at3m')!;
    const telkutaga = fleet.find((w) => w.id === 'telkutaga')!;
    const towerCpu = fleet.find((w) => w.id === 'tower-cpu')!;

    const bigAssetTask: SchedulerTaskInput = {
      executor: 'webgpu-compute',
      payload: {},
      assets: [
        {
          id: 'weights.bin',
          url: 'https://example.invalid/weights.bin',
          sizeBytes: 40 * 1024 * 1024
        }
      ],
      requirements: { webgpu: true }
    };

    expect(isEligibleOnlineWorker(iosNode, bigAssetTask, nowMs)).toBe(false);
    expect(isEligibleOnlineWorker(telkutaga, bigAssetTask, nowMs)).toBe(true);
    expect(isEligibleOnlineWorker(towerCpu, bigAssetTask, nowMs)).toBe(false);

    const cmdTask: SchedulerTaskInput = {
      executor: 'command',
      payload: { command: 'echo hi' }
    };
    expect(isEligibleOnlineWorker(iosNode, cmdTask, nowMs)).toBe(false);
    expect(isEligibleOnlineWorker(telkutaga, cmdTask, nowMs)).toBe(true);

    expect(
      isEligibleOnlineWorker(
        { ...telkutaga, status: 'offline' },
        bigAssetTask,
        nowMs
      )
    ).toBe(false);
    expect(
      isEligibleOnlineWorker(
        { ...telkutaga, lastHeartbeatAt: nowMs - 120_000 },
        bigAssetTask,
        nowMs
      )
    ).toBe(false);
  });
});

describe('estimateTaskDurationMs cold-start, EWMA blend, and cache affinity', () => {
  it('computes cold-start priors for GPU, CPU/cores*5, software GPU, non-SIMD WASM, speedMultiplier, and RTT', () => {
    const fleet = createRealEightNodeFleet();
    const telkutaga = fleet.find((w) => w.id === 'telkutaga')!;
    const c2gl = fleet.find((w) => w.id === 'Linux-Node-c2gl')!;

    // GPU task: 4600 GFLOP / 46000 GFLOPS * 1000 + 1ms RTT = 101 ms
    const gpuTask: SchedulerTaskInput = {
      executor: 'webgpu-compute',
      payload: { estimatedGflop: 4600 },
      requirements: { webgpu: true }
    };
    expect(estimateTaskDurationMs(telkutaga, gpuTask)).toBeCloseTo(101, 4);

    // speedMultiplier = 2 halves compute portion -> 50 + 1 = 51 ms
    expect(
      estimateTaskDurationMs(telkutaga, {
        ...gpuTask,
        payload: { estimatedGflop: 4600, speedMultiplier: 2 }
      })
    ).toBeCloseTo(51, 4);

    // Unbenchmarked software GPU falls back to 2.0 GFLOPS -> 100 / 2 * 1000 + 3 = 50003 ms
    const unbenchmarkedSoftGpu: SchedulerWorkerView = {
      ...c2gl,
      capabilities: { ...c2gl.capabilities, gpuGflops: undefined }
    };
    expect(
      estimateTaskDurationMs(unbenchmarkedSoftGpu, {
        executor: 'webgpu-compute',
        payload: {},
        requirements: { webgpu: true, allowSoftwareWebGpu: true }
      })
    ).toBeCloseTo(50_003, 4);

    // CPU fallback cores * 5 and wasm-kernel non-SIMD 0.45x penalty
    const nonSimdCpu: SchedulerWorkerView = {
      id: 'legacy-wasm',
      status: 'online',
      networkRttMs: 0,
      capabilities: {
        webgpu: false,
        shaderF16: false,
        maxBufferSize: 0,
        wasmSimd: false,
        cores: 4,
        memoryGb: 4,
        opfs: false,
        wakeLock: false,
        platform: 'android',
        gpuVendor: '',
        gpuRenderer: '',
        tags: []
      }
    };
    // 4 cores * 5 = 20 GFLOPS * 0.45 = 9 GFLOPS; default 100 GFLOP / 9 * 1000 = 11111.11 ms
    expect(
      estimateTaskDurationMs(nonSimdCpu, {
        executor: 'wasm-kernel',
        payload: {}
      })
    ).toBeCloseTo((100 / (20 * 0.45)) * 1000, 3);
  });

  it('adds asset transfer penalty when uncached and zeroes it when cached by sha256/cacheKey/id', () => {
    const [telkutaga] = createRealEightNodeFleet({
      telkutaga: {
        networkRttMs: 10,
        estBandwidthBps: 10_000_000 // 10 MB/s
      }
    });
    const asset = {
      id: 'model-v1',
      url: 'https://example.invalid/model.onnx',
      sha256: 'deadbeef1234',
      cacheKey: 'model-v1',
      sizeBytes: 20_000_000 // 20 MB -> 2000 ms + 10 ms RTT = 2010 ms penalty
    };
    const task: SchedulerTaskInput = {
      executor: 'webgpu-compute',
      payload: { estimatedGflop: 4600 }, // 100 ms compute + 10 ms RTT = 110 ms steady
      assets: [asset],
      requirements: { webgpu: true }
    };

    const uncachedMs = estimateTaskDurationMs(telkutaga!, task);
    expect(uncachedMs).toBeCloseTo(110 + 2010, 4);

    const cachedBySha = {
      ...telkutaga!,
      cachedAssetHashes: new Set(['deadbeef1234'])
    };
    expect(estimateTaskDurationMs(cachedBySha, task)).toBeCloseTo(110, 4);

    const cachedByKey = {
      ...telkutaga!,
      cachedAssetHashes: ['model-v1']
    };
    expect(estimateTaskDurationMs(cachedByKey, task)).toBeCloseTo(110, 4);

    const cachedById = {
      ...telkutaga!,
      cachedAssetHashes: ['model-v1']
    };
    expect(estimateTaskDurationMs(cachedById, task)).toBeCloseTo(110, 4);
  });

  it('blends cold prior with EWMA via alpha = min(0.85, n / (n + 2)) while keeping asset penalty outside EWMA', () => {
    const [telkutaga] = createRealEightNodeFleet({
      telkutaga: {
        networkRttMs: 0,
        estBandwidthBps: 10_000_000
      }
    });
    const task: SchedulerTaskInput = {
      executor: 'webgpu-compute',
      entrypoint: 'bench-op',
      payload: { estimatedGflop: 46_000 }, // prior = 1000 ms
      assets: [
        {
          id: 'weights',
          url: 'https://example.invalid/w.bin',
          sha256: 'abc',
          sizeBytes: 5_000_000 // 500 ms uncached transfer penalty
        }
      ]
    };

    const key = ewmaStatsKey('telkutaga', 'webgpu-compute', 'bench-op');
    const ewma = new Map<string, EwmaDurationStat>([
      [key, { ewmaMs: 200, sampleCount: 6 }]
    ]);
    // alpha = min(0.85, 6 / 8) = 0.75
    // steady = 0.75 * 200 + 0.25 * 1000 = 400 ms
    // total uncached = 400 + 500 = 900 ms
    expect(estimateTaskDurationMs(telkutaga!, task, ewma)).toBeCloseTo(900, 4);

    // Once asset is cached, assetPenaltyMs drops to 0 without polluting steady EWMA
    const cachedWorker = { ...telkutaga!, cachedAssetHashes: new Set(['abc']) };
    expect(estimateTaskDurationMs(cachedWorker, task, ewma)).toBeCloseTo(400, 4);

    // High sampleCount caps alpha at 0.85
    ewma.set(key, { ewmaMs: 200, sampleCount: 1000 });
    expect(estimateTaskDurationMs(cachedWorker, task, ewma)).toBeCloseTo(
      0.85 * 200 + 0.15 * 1000,
      4
    );
  });
});

describe('real 8-node heterogeneous fleet scheduling & makespan simulation', () => {
  it('heuristic beats greedy FIFO by >= 2.0x on a mixed GPU/straggler job', () => {
    const fleet = createRealEightNodeFleet();
    // 24 GPU tasks (1000 GFLOP each) allowing software WebGPU too (realistic fallback case)
    const softAllowedTasks: SchedulerTaskInput[] = Array.from({ length: 24 }, (_, i) => ({
      id: `gpu-soft-${i}`,
      key: `gpu-soft-${i}`,
      executor: 'webgpu-compute',
      payload: { estimatedGflop: 1000 },
      requirements: { webgpu: true, allowSoftwareWebGpu: true }
    }));

    const softResult = simulateJobMakespan(softAllowedTasks, fleet, undefined, {
      nowMs: 1_700_000_000_000
    });
    expect(softResult.unschedulableTaskKeys).toEqual([]);
    expect(softResult.scheduledTaskCount).toBe(24);
    expect(softResult.stragglerHolds.length).toBeGreaterThan(0);
    expect(softResult.speedupRatio).toBeGreaterThanOrEqual(2.0);

    // Even WITHOUT SwiftShader (strict hardware WebGPU only: telkutaga, g06v, v9lm, at3m),
    // Ios-Node-at3m (268.4 GFLOPS) would be a ~3.7s FIFO straggler vs ~0.5s heuristic!
    const hwGpuTasks: SchedulerTaskInput[] = Array.from({ length: 16 }, (_, i) => ({
      id: `gpu-hw-${i}`,
      key: `gpu-hw-${i}`,
      executor: 'webgpu-compute',
      payload: { estimatedGflop: 1000 },
      requirements: { webgpu: true }
    }));
    const hwResult = simulateJobMakespan(hwGpuTasks, fleet, undefined, {
      nowMs: 1_700_000_000_000
    });
    expect(hwResult.unschedulableTaskKeys).toEqual([]);
    expect(hwResult.speedupRatio).toBeGreaterThanOrEqual(2.0);

    // Mixed GPU + WASM job across all 8 nodes
    const mixedTasks: SchedulerTaskInput[] = [
      ...Array.from({ length: 12 }, (_, i) => ({
        id: `mix-gpu-${i}`,
        key: `mix-gpu-${i}`,
        executor: 'webgpu-compute' as const,
        payload: { estimatedGflop: 1000 },
        requirements: { webgpu: true, allowSoftwareWebGpu: true }
      })),
      ...Array.from({ length: 20 }, (_, i) => ({
        id: `mix-wasm-${i}`,
        key: `mix-wasm-${i}`,
        executor: 'wasm-kernel' as const,
        payload: { estimatedGflop: 200 },
        requirements: { wasmSimd: true }
      }))
    ];
    const mixedResult = simulateJobMakespan(mixedTasks, fleet, undefined, {
      nowMs: 1_700_000_000_000
    });
    expect(mixedResult.scheduledTaskCount).toBe(32);
    expect(mixedResult.speedupRatio).toBeGreaterThanOrEqual(2.0);
  });

  it('does NOT stall Macos-Node-g06v when telkutaga is busy in a 1-hour training run', () => {
    const fleet = createRealEightNodeFleet({
      telkutaga: {
        status: 'busy',
        activeLanes: 1,
        maxLanes: 1,
        activeTaskEtaMs: 3_600_000 // 1 hour
      }
    });
    const g06v = fleet.find((w) => w.id === 'Macos-Node-g06v')!;
    const gpuTask: SchedulerTaskInput = {
      executor: 'webgpu-compute',
      payload: { estimatedGflop: 3_400 }, // ~1004 ms on g06v, ~75 ms on telkutaga
      requirements: { webgpu: true }
    };

    const decision = shouldHoldForFasterWorker(g06v, gpuTask, fleet, 1, undefined, {
      nowMs: 1_700_000_000_000
    });
    expect(decision.hold).toBe(false);
    expect(decision.reason).toBe('faster_workers_busy_beyond_max_hold');
    expect(decision.minFastReadyAtMs).toBe(3_600_000);
  });

  it('lets slow workers help during bulk 200-task queues and ONLY holds on tail straggler tasks', () => {
    const fleet = createRealEightNodeFleet();
    const iosNode = fleet.find((w) => w.id === 'Ios-Node-at3m')!;
    const gpuTask: SchedulerTaskInput = {
      executor: 'webgpu-compute',
      payload: { estimatedGflop: 1_000 }, // ~22.7ms telkutaga, ~298ms g06v, ~690ms v9lm, ~3738ms at3m
      requirements: { webgpu: true }
    };

    // Bulk queue (N = 200): fast pool drain time is ~4100 ms, so at3m (3738 ms) is needed!
    const bulkDecision = shouldHoldForFasterWorker(iosNode, gpuTask, fleet, 200, undefined, {
      nowMs: 1_700_000_000_000
    });
    expect(bulkDecision.hold).toBe(false);
    expect(bulkDecision.reason).toBe('worker_needed_for_queue_drain');

    // Tail queue (N = 1): fast pool drain time is ~22.7 ms, so at3m (3738 ms) holds!
    const tailDecision = shouldHoldForFasterWorker(iosNode, gpuTask, fleet, 1, undefined, {
      nowMs: 1_700_000_000_000
    });
    expect(tailDecision.hold).toBe(true);
    expect(tailDecision.reason).toBe('straggler_hold_for_faster_pool');
  });

  it('releases held tasks once the starvation guard maxHoldMs expires', () => {
    const fleet = createRealEightNodeFleet();
    const iosNode = fleet.find((w) => w.id === 'Ios-Node-at3m')!;
    const gpuTask: SchedulerTaskInput = {
      executor: 'webgpu-compute',
      payload: { estimatedGflop: 2_684 }, // ~10_012 ms on at3m -> maxHoldMs ~5_006 ms
      requirements: { webgpu: true }
    };

    const nowMs = 1_700_000_010_000;
    const stillHeld = shouldHoldForFasterWorker(
      iosNode,
      gpuTask,
      fleet,
      1,
      undefined,
      { nowMs },
      nowMs - 2_000
    );
    expect(stillHeld.hold).toBe(true);

    const released = shouldHoldForFasterWorker(
      iosNode,
      gpuTask,
      fleet,
      1,
      undefined,
      { nowMs },
      nowMs - 6_000
    );
    expect(released.hold).toBe(false);
    expect(released.reason).toBe('starvation_guard_released');
  });
});

describe('findSpeculativeBackupCandidate', () => {
  it('fires on a stalled tail task when pendingTaskCount is 0 and ignores non-idempotent commands', () => {
    const nowMs = 1_700_000_030_000;
    const fleet = createRealEightNodeFleet({
      'Ios-Node-at3m': {
        status: 'busy',
        activeLanes: 1
      }
    });

    const gpuTask = {
      id: 'task-tail-1',
      key: 'tail-1',
      executor: 'webgpu-compute' as const,
      payload: { estimatedGflop: 1_000 },
      requirements: { webgpu: true },
      workerId: 'Ios-Node-at3m',
      startedAt: nowMs - 25_000,
      progress: 0
    };

    // Pending tasks > 0 -> must not trigger
    expect(
      findSpeculativeBackupCandidate([gpuTask], fleet, [100, 120, 140], undefined, {
        nowMs,
        pendingTaskCount: 1
      })
    ).toBeNull();

    // Elapsed below max(15_000, 2 * median) -> must not trigger
    expect(
      findSpeculativeBackupCandidate(
        [{ ...gpuTask, startedAt: nowMs - 10_000 }],
        fleet,
        [100, 120, 140],
        undefined,
        { nowMs, pendingTaskCount: 0 }
      )
    ).toBeNull();

    // Stalled past 15s and 2*median -> picks telkutaga as fastest idle backup
    const candidate = findSpeculativeBackupCandidate(
      [gpuTask],
      fleet,
      [100, 120, 140],
      undefined,
      { nowMs, pendingTaskCount: 0 }
    );
    expect(candidate).not.toBeNull();
    expect(candidate!.taskId).toBe('task-tail-1');
    expect(candidate!.originalWorkerId).toBe('Ios-Node-at3m');
    expect(candidate!.backupWorkerId).toBe('telkutaga');
    expect(candidate!.backupEtaMs).toBeLessThan(0.5 * candidate!.estimatedRemainingMs);

    // Non-idempotent command task -> ignored
    const cmdTask = {
      id: 'cmd-1',
      key: 'cmd-1',
      executor: 'command' as const,
      payload: { command: 'train.py' },
      workerId: 'ralphs-server-cli',
      startedAt: nowMs - 60_000,
      progress: 0
    };
    expect(
      findSpeculativeBackupCandidate([cmdTask], fleet, [100], undefined, {
        nowMs,
        pendingTaskCount: 0
      })
    ).toBeNull();

    // Idempotent command task -> eligible for backup
    const idempotentCmd = {
      ...cmdTask,
      payload: { command: 'eval.py', idempotent: true }
    };
    const cmdCandidate = findSpeculativeBackupCandidate(
      [idempotentCmd],
      fleet,
      [100],
      undefined,
      { nowMs, pendingTaskCount: 0 }
    );
    expect(cmdCandidate).not.toBeNull();
    expect(cmdCandidate!.backupWorkerId).toBe('telkutaga');
  });
});

describe('simulateJobMakespan performance & determinism at W=50, T=200', () => {
  it('completes W=50, T=200 simulation in < 50 ms deterministically', () => {
    const nowMs = 1_700_000_000_000;
    const workers: SchedulerWorkerView[] = Array.from({ length: 50 }, (_, i) => {
      const tier = i % 5;
      const gpuGflops =
        tier === 0 ? 40_000 : tier === 1 ? 3_000 : tier === 2 ? 400 : tier === 3 ? 40 : 2;
      return {
        id: `worker-${i}`,
        status: 'online',
        lastHeartbeatAt: nowMs,
        maxLanes: tier === 3 ? 2 : 1,
        networkRttMs: (i % 10) + 1,
        capabilities: {
          webgpu: true,
          shaderF16: tier <= 2,
          maxBufferSize: 512 * 1024 * 1024,
          wasmSimd: true,
          cores: 8,
          memoryGb: 16,
          opfs: true,
          wakeLock: false,
          platform: 'linux',
          gpuVendor: tier === 4 ? 'google' : 'generic',
          gpuRenderer: tier === 4 ? 'SwiftShader' : 'HW GPU',
          cpuGflops: 40,
          gpuGflops,
          tags: []
        }
      };
    });

    const tasks: SchedulerTaskInput[] = Array.from({ length: 200 }, (_, i) => ({
      id: `t-${i}`,
      key: `t-${i}`,
      executor: i % 4 === 0 ? 'wasm-kernel' : 'webgpu-compute',
      payload: {
        profile: `prof-${i % 4}`,
        estimatedGflop: i % 4 === 0 ? 150 : 1_200
      },
      requirements: i % 4 === 0 ? { wasmSimd: true } : { webgpu: true, allowSoftwareWebGpu: true }
    }));

    const r1 = simulateJobMakespan(tasks, workers, undefined, { nowMs });
    const r2 = simulateJobMakespan(tasks, workers, undefined, { nowMs });

    expect(r1.scheduledTaskCount).toBe(200);
    expect(r1.unschedulableTaskKeys).toEqual([]);
    expect(r1.computeTimeMs).toBeLessThan(50);
    expect(r1.speedupRatio).toBeGreaterThanOrEqual(2.0);
    expect(r1.fifoMakespanMs).toBe(r2.fifoMakespanMs);
    expect(r1.predictedMakespanMs).toBe(r2.predictedMakespanMs);
    expect(r1.workerAssignments).toEqual(r2.workerAssignments);
  });

  it('sanitizes NaN/non-finite opts and never enters an infinite loop or produces NaN makespan', () => {
    const nowMs = Date.now();
    const fleet = createRealEightNodeFleet({
      telkutaga: { lastHeartbeatAt: nowMs },
      'Ios-Node-at3m': { lastHeartbeatAt: nowMs, laneReadyAtMs: [Number.NaN, 1e20] }
    });
    const tasks: SchedulerTaskInput[] = Array.from({ length: 8 }, (_, i) => ({
      id: `nan-t-${i}`,
      key: `nan-t-${i}`,
      executor: 'webgpu-compute',
      payload: { estimatedGflop: 1000 },
      requirements: { webgpu: true, allowSoftwareWebGpu: true }
    }));
    const nanOpts = {
      nowMs: Number.NaN,
      staleHeartbeatMs: Number.NaN,
      defaultWorkGflop: Number.NaN,
      defaultGpuGflops: Number.NaN,
      softwareGpuFallbackGflops: Number.NaN,
      nonSimdWasmPenalty: Number.NaN,
      defaultBandwidthBps: Number.NaN,
      defaultNetworkRttMs: Number.NaN,
      defaultBusyEtaMs: Number.NaN,
      stragglerFactor: Number.NaN,
      maxHoldCapMs: Number.NaN,
      maxHoldFractionOfEta: Number.NaN
    };

    const dur = estimateTaskDurationMs(fleet[0]!, tasks[0]!, undefined, nanOpts);
    expect(Number.isFinite(dur)).toBe(true);
    expect(dur).toBeGreaterThanOrEqual(1);

    const hold = shouldHoldForFasterWorker(
      fleet[3]!,
      tasks[0]!,
      fleet,
      2,
      undefined,
      nanOpts
    );
    expect(Number.isFinite(hold.myEtaMs)).toBe(true);
    expect(Number.isFinite(hold.maxHoldMs)).toBe(true);

    const sim = simulateJobMakespan(tasks, fleet, undefined, nanOpts);
    expect(Number.isFinite(sim.fifoMakespanMs)).toBe(true);
    expect(Number.isFinite(sim.predictedMakespanMs)).toBe(true);
    expect(Number.isFinite(sim.speedupRatio)).toBe(true);
    expect(sim.scheduledTaskCount).toBe(8);
  });

  it('matches 16-char uppercase/lowercase SHA-256 prefixes to zero asset transfer penalty', () => {
    const fullSha =
      'a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90';
    const [telkutaga] = createRealEightNodeFleet({
      telkutaga: {
        networkRttMs: 10,
        estBandwidthBps: 10_000_000
      }
    });
    const task: SchedulerTaskInput = {
      executor: 'webgpu-compute',
      payload: { estimatedGflop: 4600 }, // 100 ms compute + 10 ms RTT = 110 ms steady
      assets: [
        {
          id: 'weights-bin',
          url: 'https://example.invalid/weights.bin',
          sha256: fullSha.toUpperCase(),
          sizeBytes: 50_000_000
        }
      ],
      requirements: { webgpu: true }
    };

    const cachedBy16CharView = {
      ...telkutaga!,
      cachedAssetHashes: [fullSha.slice(0, 16).toUpperCase()]
    };
    expect(estimateTaskDurationMs(cachedBy16CharView, task)).toBeCloseTo(110, 4);

    const cachedBy16CharCaps = {
      ...telkutaga!,
      capabilities: {
        ...telkutaga!.capabilities,
        cachedAssetHashes: [fullSha.slice(0, 16)]
      }
    };
    expect(estimateTaskDurationMs(cachedBy16CharCaps, task)).toBeCloseTo(110, 4);
  });

  it('returns hold: false when maxHoldMs <= 0 or pendingTaskCount <= 0 and respects staleHeartbeatMs when nowMs is omitted', () => {
    const nowMs = Date.now();
    const freshFleet = createRealEightNodeFleet({
      telkutaga: { lastHeartbeatAt: nowMs },
      'Ios-Node-at3m': { lastHeartbeatAt: nowMs }
    });
    const iosNode = freshFleet.find((w) => w.id === 'Ios-Node-at3m')!;
    const gpuTask: SchedulerTaskInput = {
      executor: 'webgpu-compute',
      payload: { estimatedGflop: 1_000 },
      requirements: { webgpu: true }
    };

    const zeroCap = shouldHoldForFasterWorker(iosNode, gpuTask, freshFleet, 1, undefined, {
      nowMs,
      maxHoldCapMs: 0
    });
    expect(zeroCap.hold).toBe(false);
    expect(zeroCap.maxHoldMs).toBe(0);

    const zeroFrac = shouldHoldForFasterWorker(iosNode, gpuTask, freshFleet, 1, undefined, {
      nowMs,
      maxHoldFractionOfEta: 0
    });
    expect(zeroFrac.hold).toBe(false);
    expect(zeroFrac.maxHoldMs).toBe(0);

    const noPending = shouldHoldForFasterWorker(iosNode, gpuTask, freshFleet, 0, undefined, {
      nowMs
    });
    expect(noPending.hold).toBe(false);

    // Omitting nowMs must use Date.now(), so stale workers (Nov 2023 heartbeat) are NOT considered fast eligible workers
    const staleFleet = createRealEightNodeFleet();
    const staleIos = staleFleet.find((w) => w.id === 'Ios-Node-at3m')!;
    const staleHoldCheck = shouldHoldForFasterWorker(staleIos, gpuTask, staleFleet, 1);
    expect(staleHoldCheck.hold).toBe(false);
    expect(staleHoldCheck.fasterWorkerIds).toEqual([]);

    const staleSim = simulateJobMakespan(
      [{ id: 't1', key: 't1', ...gpuTask }],
      staleFleet
    );
    expect(staleSim.scheduledTaskCount).toBe(0);
    expect(staleSim.unschedulableTaskKeys).toEqual(['t1']);
  });

  it('fast-paths simulateJobMakespan to Pass A when C * W > 50_000 and bumps holdSkipEpoch on any lane assignment', () => {
    const nowMs = Date.now();
    // 55 workers x 1000 distinct classes => C * W = 55_000 > 50_000
    const workers: SchedulerWorkerView[] = Array.from({ length: 55 }, (_, i) => ({
      id: `w-${i}`,
      status: 'online',
      lastHeartbeatAt: nowMs,
      maxLanes: 1,
      capabilities: {
        webgpu: false,
        shaderF16: false,
        maxBufferSize: 0,
        wasmSimd: true,
        cores: 8,
        memoryGb: 16,
        opfs: true,
        wakeLock: false,
        platform: 'linux',
        gpuVendor: '',
        gpuRenderer: '',
        cpuGflops: 40,
        tags: []
      }
    }));
    const manyClasses: SchedulerTaskInput[] = Array.from({ length: 1000 }, (_, i) => ({
      id: `uniq-${i}`,
      key: `uniq-${i}`,
      executor: 'js-module',
      payload: { profile: `p-${i}`, estimatedGflop: 100 + (i % 10) }
    }));
    const fastPathRes = simulateJobMakespan(manyClasses, workers, undefined, { nowMs });
    expect(fastPathRes.scheduledTaskCount).toBe(1000);
    expect(fastPathRes.workerAssignments).toHaveLength(1000);
    expect(fastPathRes.predictedMakespanMs).toBe(fastPathRes.fifoMakespanMs);
    expect(fastPathRes.speedupRatio).toBe(1);
    expect(fastPathRes.stragglerHolds).toEqual([]);

    // Verify holdSkipEpoch bumps on non-gpuExclusive lane assignments:
    // Fast worker runs a high-priority 5000ms CPU task; slow worker should only hold briefly and not stay stale-skipped
    const twoWorkers: SchedulerWorkerView[] = [
      {
        id: 'fast',
        status: 'online',
        lastHeartbeatAt: nowMs,
        maxLanes: 1,
        capabilities: {
          webgpu: true,
          shaderF16: true,
          maxBufferSize: 1024 * 1024 * 1024,
          wasmSimd: true,
          cores: 16,
          memoryGb: 32,
          opfs: true,
          wakeLock: false,
          platform: 'linux',
          gpuVendor: 'nvidia',
          gpuRenderer: 'RTX',
          cpuGflops: 100,
          gpuGflops: 10_000,
          tags: []
        }
      },
      {
        id: 'slow',
        status: 'online',
        lastHeartbeatAt: nowMs,
        maxLanes: 1,
        capabilities: {
          webgpu: true,
          shaderF16: false,
          maxBufferSize: 256 * 1024 * 1024,
          wasmSimd: true,
          cores: 4,
          memoryGb: 8,
          opfs: true,
          wakeLock: false,
          platform: 'linux',
          gpuVendor: 'generic',
          gpuRenderer: 'SlowGPU',
          cpuGflops: 10,
          gpuGflops: 100,
          tags: []
        }
      }
    ];
    const epochTasks: SchedulerTaskInput[] = [
      {
        id: 'hi-prio',
        key: 'hi-prio',
        priority: 10,
        executor: 'js-module',
        payload: { estimatedGflop: 10_000 } // fast = 100s, slow = 1000s
      },
      {
        id: 'lo-prio',
        key: 'lo-prio',
        priority: 1,
        executor: 'webgpu-compute',
        payload: { estimatedGflop: 1_000 }, // fast = 100ms, slow = 10_000ms
        requirements: { webgpu: true }
      }
    ];
    const epochRes = simulateJobMakespan(epochTasks, twoWorkers, undefined, {
      nowMs,
      maxHoldCapMs: 5_000
    });
    expect(epochRes.scheduledTaskCount).toBe(2);
    expect(epochRes.predictedMakespanMs).toBeLessThanOrEqual(epochRes.fifoMakespanMs);
  });
});
