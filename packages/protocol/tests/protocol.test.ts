import { describe, expect, it } from 'vitest';
import {
  TABGRID_RESTART_EXIT_CODE,
  isGpuTask,
  isSoftwareGpuRenderer,
  matchesRequirements,
  scoreWorkerFit,
  validateCapabilities,
  validateCheckpointSubmission,
  validateJobSpec,
  validateProgressUpdate,
  validateRequirements,
  validateRunnerTelemetry,
  validateTaskFailure,
  validateTaskGoalTelemetry,
  validateTaskSubmission,
  validateTelemetryPullResponse,
  validateWorkerReloadRequest,
  VALID_DIAGNOSTIC_CATEGORIES,
  type BootFailuresSummary,
  type ClusterSnapshot,
  type CommandTaskPayload,
  type DeviceCapabilities,
  type DiagnosticCategory,
  type GridEvent,
  type HealthResponse,
  type JobRecord,
  type JobResultEntry,
  type JobResultsResponse,
  type JobSpec,
  type MetricsSnapshot,
  type TaskCheckpoint,
  type TaskKind,
  type TaskRecord,
  type TaskRequirements,
  type WorkerRecord,
  type WorkerReloadRequest,
  type WorkerReloadResponse,
  type WorkerStatus,
  type WorkerTelemetryRecord
} from '../src/index.js';

const gpuWorker: DeviceCapabilities = {
  webgpu: true,
  shaderF16: true,
  maxBufferSize: 2 * 1024 * 1024 * 1024, // 2 GiB
  wasmSimd: true,
  cores: 16,
  memoryGb: 32,
  opfs: true,
  wakeLock: true,
  platform: 'windows',
  gpuVendor: 'nvidia',
  gpuRenderer: 'RTX 4080 SUPER',
  tags: ['desktop', 'Fast-GPU']
};

const cpuWorker: DeviceCapabilities = {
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
  tags: ['desktop', 'cpu-only']
};

const lowEndWorker: DeviceCapabilities = {
  webgpu: false,
  shaderF16: false,
  maxBufferSize: 0,
  wasmSimd: false,
  cores: 2,
  memoryGb: 2,
  opfs: false,
  wakeLock: false,
  platform: 'android',
  gpuVendor: '',
  gpuRenderer: '',
  tags: ['mobile']
};

describe('matchesRequirements', () => {
  it('matches when no requirements are provided', () => {
    expect(matchesRequirements(lowEndWorker)).toEqual({ ok: true, reasons: [] });
    expect(matchesRequirements(lowEndWorker, {})).toEqual({ ok: true, reasons: [] });
  });

  it('matches a GPU worker against strict GPU and hardware requirements', () => {
    const res = matchesRequirements(gpuWorker, {
      webgpu: true,
      shaderF16: true,
      wasmSimd: true,
      minCores: 8,
      minMemoryGb: 16,
      minBufferBytes: 1024 * 1024 * 1024,
      tags: ['fast-gpu', 'DESKTOP']
    });
    expect(res).toEqual({ ok: true, reasons: [] });
  });

  it('reports every unsatisfied constraint clearly', () => {
    const res = matchesRequirements(lowEndWorker, {
      webgpu: true,
      shaderF16: true,
      wasmSimd: true,
      minCores: 4,
      minMemoryGb: 8,
      minBufferBytes: 256 * 1024 * 1024,
      tags: ['fast-gpu', 'eu-west']
    });

    expect(res.ok).toBe(false);
    expect(res.reasons).toHaveLength(8);
    expect(res.reasons.some((r) => r.includes('WebGPU'))).toBe(true);
    expect(res.reasons.some((r) => r.includes('shader-f16'))).toBe(true);
    expect(res.reasons.some((r) => r.includes('SIMD'))).toBe(true);
    expect(res.reasons.some((r) => r.includes('4 CPU cores'))).toBe(true);
    expect(res.reasons.some((r) => r.includes('8 GiB memory'))).toBe(true);
    expect(res.reasons.some((r) => r.includes('max buffer size'))).toBe(true);
    expect(res.reasons.some((r) => r.includes('fast-gpu'))).toBe(true);
    expect(res.reasons.some((r) => r.includes('eu-west'))).toBe(true);
  });

  it('ignores blank required tags and trims whitespace', () => {
    const res = matchesRequirements(cpuWorker, { tags: ['  CPU-ONLY  ', '   '] });
    expect(res).toEqual({ ok: true, reasons: [] });
  });

  it('allows workers with WebGPU to satisfy webgpu: false (unspecified requirement)', () => {
    expect(matchesRequirements(gpuWorker, { webgpu: false })).toEqual({
      ok: true,
      reasons: []
    });
  });

  it('accepts an optional precomputed workerTagsSet for zero-alloc scans', () => {
    const precomputed = new Set(['fast-gpu', 'desktop']);
    expect(
      matchesRequirements(
        { ...gpuWorker, tags: [] },
        { tags: ['DESKTOP', 'fast-gpu'] },
        precomputed
      )
    ).toEqual({ ok: true, reasons: [] });
    expect(
      matchesRequirements(gpuWorker, { tags: ['desktop'] }, new Set(['other'])).ok
    ).toBe(false);
  });
});

describe('scoreWorkerFit', () => {
  it('returns -1 for incompatible workers', () => {
    expect(scoreWorkerFit(cpuWorker, { webgpu: true })).toBe(-1);
    expect(scoreWorkerFit(lowEndWorker, { minMemoryGb: 4 })).toBe(-1);
    expect(scoreWorkerFit(cpuWorker, { tags: ['missing'] })).toBe(-1);
  });

  it('strongly ranks GPU+f16 workers higher for GPU tasks', () => {
    const gpuOnly: DeviceCapabilities = {
      ...gpuWorker,
      shaderF16: false,
      maxBufferSize: 256 * 1024 * 1024
    };
    const sFull = scoreWorkerFit(gpuWorker, { webgpu: true, shaderF16: true });
    const sBasic = scoreWorkerFit(gpuOnly, { webgpu: true });
    const sFullForBasicGpu = scoreWorkerFit(gpuWorker, { webgpu: true });

    expect(sFull).toBeGreaterThan(sFullForBasicGpu - 1);
    expect(sFullForBasicGpu).toBeGreaterThan(sBasic);
  });

  it('slightly prefers equally sized CPU workers over scarce GPU workers on CPU-only tasks', () => {
    const matchedCpu: DeviceCapabilities = {
      ...gpuWorker,
      webgpu: false,
      shaderF16: false,
      maxBufferSize: 0
    };
    const cpuScore = scoreWorkerFit(matchedCpu, { minCores: 4 });
    const gpuScore = scoreWorkerFit(gpuWorker, { minCores: 4 });

    expect(cpuScore).toBeGreaterThan(gpuScore);
    expect(gpuScore).toBeGreaterThan(0);
  });

  it('rewards cores, memory, SIMD, OPFS, wakeLock, and tag matches', () => {
    const baseScore = scoreWorkerFit(lowEndWorker);
    const midScore = scoreWorkerFit(cpuWorker);
    const taggedScore = scoreWorkerFit(cpuWorker, { tags: ['cpu-only'] });

    expect(midScore).toBeGreaterThan(baseScore);
    expect(taggedScore).toBeGreaterThan(midScore);
  });

  it('treats minGpuGflops as GPU work and applies bounded GPU/CPU/NPU/disk bonuses', () => {
    const fastGpu: DeviceCapabilities = {
      ...gpuWorker,
      gpuGflops: 5000,
      cpuGflops: 300,
      diskAvailableBytes: 20 * 1024 * 1024 * 1024,
      npu: true
    };
    const slowGpu: DeviceCapabilities = {
      ...gpuWorker,
      gpuGflops: 200,
      cpuGflops: 40,
      diskAvailableBytes: 512 * 1024 * 1024,
      npu: false
    };
    const cpuWithGpuGflops: DeviceCapabilities = {
      ...cpuWorker,
      cores: 16,
      memoryGb: 32,
      webgpu: false,
      shaderF16: false,
      gpuGflops: 200
    };

    // GPU worker must score higher than non-GPU worker when minGpuGflops is set.
    expect(scoreWorkerFit(slowGpu, { minGpuGflops: 100 })).toBeGreaterThan(
      scoreWorkerFit(cpuWithGpuGflops, { minGpuGflops: 100 })
    );
    expect(scoreWorkerFit(fastGpu, { minGpuGflops: 100 })).toBeGreaterThan(
      scoreWorkerFit(slowGpu, { minGpuGflops: 100 })
    );
    expect(scoreWorkerFit(fastGpu, { minCpuGflops: 10 })).toBeGreaterThan(
      scoreWorkerFit(slowGpu, { minCpuGflops: 10 })
    );
    expect(scoreWorkerFit(fastGpu, {})).toBeGreaterThan(scoreWorkerFit(slowGpu, {}));
    expect(scoreWorkerFit(fastGpu, { npu: true })).toBeGreaterThan(
      scoreWorkerFit(slowGpu, { npu: false })
    );
    expect(scoreWorkerFit(slowGpu, { npu: true })).toBe(-1);
    expect(scoreWorkerFit(fastGpu, { minDiskBytes: 1024 })).toBeGreaterThan(
      scoreWorkerFit(slowGpu, { minDiskBytes: 1024 })
    );
  });

  it('counts only unique non-empty normalized tags and supports workerTagsSet', () => {
    const single = scoreWorkerFit(cpuWorker, { tags: ['cpu-only'] });
    const duplicated = scoreWorkerFit(cpuWorker, {
      tags: ['cpu-only', ' CPU-ONLY ', 'cpu-only', '   ', '']
    });
    expect(duplicated).toBe(single);

    const withSet = scoreWorkerFit(
      { ...cpuWorker, tags: [] },
      { tags: ['cpu-only'] },
      new Set(['cpu-only'])
    );
    expect(withSet).toBe(single);
  });
});

describe('validateCapabilities', () => {
  it('accepts valid capabilities and trims strings/tags', () => {
    const res = validateCapabilities({
      ...gpuWorker,
      platform: '  windows  ',
      tags: [' gpu ', '', 'lab']
    });
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.value.platform).toBe('windows');
      expect(res.value.tags).toEqual(['gpu', 'lab']);
    }
  });

  it('rejects malformed capabilities payloads', () => {
    expect(validateCapabilities(null).ok).toBe(false);
    expect(validateCapabilities({ ...cpuWorker, webgpu: 'yes' }).ok).toBe(false);
    expect(validateCapabilities({ ...cpuWorker, cores: 0 }).ok).toBe(false);
    expect(validateCapabilities({ ...cpuWorker, memoryGb: -1 }).ok).toBe(false);
    expect(validateCapabilities({ ...cpuWorker, maxBufferSize: Number.NaN }).ok).toBe(false);
    expect(validateCapabilities({ ...cpuWorker, platform: 42 }).ok).toBe(false);
    expect(validateCapabilities({ ...cpuWorker, gpuVendor: null }).ok).toBe(false);
    expect(validateCapabilities({ ...cpuWorker, gpuRenderer: undefined }).ok).toBe(false);
    expect(validateCapabilities({ ...cpuWorker, tags: [123] }).ok).toBe(false);
    expect(validateCapabilities({ ...cpuWorker, tags: 'cpu' }).ok).toBe(false);
    expect(validateCapabilities(new Date()).ok).toBe(false);
    expect(validateCapabilities({ ...cpuWorker, tags: Array(65).fill('t') }).ok).toBe(false);
  });

  it('deduplicates tags case-insensitively and accepts null-prototype objects', () => {
    const res = validateCapabilities({
      ...cpuWorker,
      tags: [' GPU ', 'gpu', 'Lab', 'lab', '']
    });
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.value.tags).toEqual(['GPU', 'Lab']);
    }

    const nullProto = Object.assign(Object.create(null) as Record<string, unknown>, cpuWorker);
    expect(validateCapabilities(nullProto).ok).toBe(true);
  });
});

describe('validateJobSpec', () => {
  const validJob: JobSpec = {
    name: 'Monte Carlo Pi',
    description: 'Estimate pi across browser tabs',
    priority: 10,
    defaultRequirements: { wasmSimd: true, minCores: 2 },
    defaultAssets: [
      { id: 'kernel', url: '/assets/pi.wasm', sha256: 'abc123', sizeBytes: 4096 }
    ],
    metadata: { owner: 'ci' },
    tasks: [
      {
        key: 'shard-0',
        executor: 'builtin-demo',
        payload: { samples: 1_000_000, seed: 42 },
        maxAttempts: 3,
        timeoutMs: 30_000
      }
    ]
  };

  it('accepts a well-formed job spec', () => {
    const res = validateJobSpec(validJob);
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.value.name).toBe('Monte Carlo Pi');
      expect(res.value.tasks).toHaveLength(1);
    }
  });

  it('rejects missing or invalid job fields', () => {
    expect(validateJobSpec('nope').ok).toBe(false);
    expect(validateJobSpec({ ...validJob, name: '   ' }).ok).toBe(false);
    expect(validateJobSpec({ ...validJob, tasks: [] }).ok).toBe(false);
    expect(validateJobSpec({ ...validJob, id: '' }).ok).toBe(false);
    expect(validateJobSpec({ ...validJob, description: 123 }).ok).toBe(false);
    expect(validateJobSpec({ ...validJob, metadata: [] }).ok).toBe(false);
    expect(validateJobSpec({ ...validJob, priority: Infinity }).ok).toBe(false);
    expect(validateJobSpec({ ...validJob, defaultRequirements: 'bad' }).ok).toBe(false);
    expect(
      validateJobSpec({ ...validJob, defaultRequirements: { minCores: -2 } }).ok
    ).toBe(false);
    expect(
      validateJobSpec({ ...validJob, defaultRequirements: { webgpu: 1 } }).ok
    ).toBe(false);
    expect(
      validateJobSpec({ ...validJob, defaultAssets: [{ id: '', url: '/a' }] }).ok
    ).toBe(false);
    expect(
      validateJobSpec({ ...validJob, defaultAssets: [{ id: 'a', url: '' }] }).ok
    ).toBe(false);
    expect(
      validateJobSpec({
        ...validJob,
        defaultAssets: [{ id: 'a', url: '/a', sizeBytes: -5 }]
      }).ok
    ).toBe(false);
  });

  it('rejects invalid task entries', () => {
    const badTask = (task: Record<string, unknown>) =>
      validateJobSpec({ name: 'test', tasks: [task] });

    expect(badTask({ executor: 'unknown', payload: {} }).ok).toBe(false);
    expect(badTask({ executor: 'js-module', payload: [] }).ok).toBe(false);
    expect(badTask({ executor: 'js-module', payload: {}, maxAttempts: 0 }).ok).toBe(false);
    expect(badTask({ executor: 'js-module', payload: {}, maxAttempts: 1.5 }).ok).toBe(false);
    expect(
      badTask({
        executor: 'js-module',
        payload: {},
        maxAttempts: Number.MAX_SAFE_INTEGER + 1
      }).ok
    ).toBe(false);
    expect(badTask({ executor: 'js-module', payload: {}, timeoutMs: 0 }).ok).toBe(false);
    expect(badTask({ executor: 'js-module', payload: {}, priority: NaN }).ok).toBe(false);
    expect(badTask({ executor: 'js-module', payload: {}, entrypoint: '' }).ok).toBe(false);
    expect(badTask({ executor: 'js-module', payload: {}, key: ' ' }).ok).toBe(false);
    expect(badTask({ executor: 'js-module', payload: {}, id: ' ' }).ok).toBe(false);
    expect(badTask({ executor: 'js-module', payload: new Map() }).ok).toBe(false);
  });

  it('rejects duplicate explicit task ids, oversized task lists, and oversized tag arrays', () => {
    expect(
      validateJobSpec({
        name: 'dup-ids',
        tasks: [
          { id: 't-1', executor: 'builtin-demo', payload: {} },
          { id: ' t-1 ', executor: 'builtin-demo', payload: {} }
        ]
      }).ok
    ).toBe(false);

    const manyTasks = Array.from({ length: 10_001 }, () => ({
      executor: 'builtin-demo' as const,
      payload: {}
    }));
    expect(validateJobSpec({ name: 'too-many', tasks: manyTasks }).ok).toBe(false);

    expect(
      validateJobSpec({
        name: 'too-many-tags',
        defaultRequirements: { tags: Array.from({ length: 65 }, (_, i) => `t${i}`) },
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);

    const dedup = validateJobSpec({
      name: 'dedup-tags',
      defaultRequirements: { tags: ['Alpha', ' alpha ', 'BETA'] },
      tasks: [{ executor: 'builtin-demo', payload: {} }]
    });
    expect(dedup.ok).toBe(true);
    if (dedup.ok) {
      expect(dedup.value.defaultRequirements?.tags).toEqual(['Alpha', 'BETA']);
    }
  });
});

describe('validateTaskSubmission, validateTaskFailure, validateProgressUpdate', () => {
  it('validates task result submissions', () => {
    expect(
      validateTaskSubmission({
        workerId: 'w1',
        leaseToken: 'tok-1',
        result: { hits: 7854 },
        durationMs: 120,
        metrics: { samplesPerSec: 8000 }
      }).ok
    ).toBe(true);

    // Explicit null result is allowed as long as the key is present.
    expect(
      validateTaskSubmission({
        workerId: 'w1',
        leaseToken: 'tok-1',
        result: null
      }).ok
    ).toBe(true);

    expect(validateTaskSubmission({ workerId: 'w1', leaseToken: 'tok-1' }).ok).toBe(false);
    expect(
      validateTaskSubmission({ workerId: 'w1', leaseToken: 'tok-1', result: undefined }).ok
    ).toBe(false);
    expect(validateTaskSubmission({ workerId: '', leaseToken: 'tok-1', result: 1 }).ok).toBe(
      false
    );
    expect(
      validateTaskSubmission({
        workerId: 'w1',
        leaseToken: 'tok-1',
        result: 1,
        durationMs: -1
      }).ok
    ).toBe(false);
    expect(
      validateTaskSubmission({
        workerId: 'w1',
        leaseToken: 'tok-1',
        result: 1,
        metrics: { ok: Infinity }
      }).ok
    ).toBe(false);

    for (const forbiddenKey of ['__proto__', 'constructor', 'prototype']) {
      const poisoned = JSON.parse(`{"${forbiddenKey}": 1}`) as Record<string, unknown>;
      expect(
        validateTaskSubmission({
          workerId: 'w1',
          leaseToken: 'tok-1',
          result: 1,
          metrics: poisoned
        }).ok
      ).toBe(false);
    }
  });

  it('validates task failure submissions', () => {
    expect(
      validateTaskFailure({
        workerId: 'w1',
        leaseToken: 'tok-1',
        error: 'WebGPU device lost',
        retryable: true,
        durationMs: 50
      }).ok
    ).toBe(true);

    expect(validateTaskFailure({ workerId: 'w1', leaseToken: 'tok-1', error: '' }).ok).toBe(
      false
    );
    expect(
      validateTaskFailure({
        workerId: 'w1',
        leaseToken: 'tok-1',
        error: 'boom',
        retryable: 'yes'
      }).ok
    ).toBe(false);
  });

  it('validates progress updates within [0, 1]', () => {
    expect(
      validateProgressUpdate({
        workerId: 'w1',
        leaseToken: 'tok-1',
        progress: 0.5,
        message: 'halfway'
      }).ok
    ).toBe(true);

    expect(
      validateProgressUpdate({ workerId: 'w1', leaseToken: 'tok-1', progress: -0.01 }).ok
    ).toBe(false);
    expect(
      validateProgressUpdate({ workerId: 'w1', leaseToken: 'tok-1', progress: 1.01 }).ok
    ).toBe(false);
    expect(
      validateProgressUpdate({
        workerId: 'w1',
        leaseToken: 'tok-1',
        progress: 0.5,
        message: 99
      }).ok
    ).toBe(false);
  });
});

describe('validateCheckpointSubmission', () => {
  it('accepts valid checkpoint submissions and trims ids', () => {
    const res = validateCheckpointSubmission({
      workerId: '  w1  ',
      leaseToken: '  tok-1  ',
      seq: 3,
      progress: 0.75,
      state: { cursor: 1200, hits: 942 },
      unitsDone: 750,
      unitsTotal: 1000,
      stage: 'sampling',
      message: '750/1000 done'
    });
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.value).toEqual({
        workerId: 'w1',
        leaseToken: 'tok-1',
        seq: 3,
        progress: 0.75,
        state: { cursor: 1200, hits: 942 },
        unitsDone: 750,
        unitsTotal: 1000,
        stage: 'sampling',
        message: '750/1000 done'
      });
    }
  });

  it('accepts minimal checkpoint with null/falsy state and boundary progress', () => {
    expect(
      validateCheckpointSubmission({
        workerId: 'w1',
        leaseToken: 'tok-1',
        seq: 1,
        progress: 0,
        state: null
      }).ok
    ).toBe(true);
    expect(
      validateCheckpointSubmission({
        workerId: 'w1',
        leaseToken: 'tok-1',
        seq: 2,
        progress: 1,
        state: 0,
        unitsDone: 0,
        unitsTotal: 0
      }).ok
    ).toBe(true);
  });

  it('rejects malformed checkpoint submissions', () => {
    const base = {
      workerId: 'w1',
      leaseToken: 'tok-1',
      seq: 1,
      progress: 0.5,
      state: { ok: true }
    };
    expect(validateCheckpointSubmission(null).ok).toBe(false);
    expect(validateCheckpointSubmission([]).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, workerId: '   ' }).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, leaseToken: '' }).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, seq: 0 }).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, seq: -1 }).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, seq: 1.5 }).ok).toBe(false);
    expect(
      validateCheckpointSubmission({ ...base, seq: Number.MAX_SAFE_INTEGER }).ok
    ).toBe(false);
    expect(
      validateCheckpointSubmission({ ...base, seq: Number.MAX_SAFE_INTEGER + 1 }).ok
    ).toBe(false);
    expect(validateCheckpointSubmission({ ...base, seq: Number.NaN }).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, progress: -0.1 }).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, progress: 1.1 }).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, progress: Number.POSITIVE_INFINITY }).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, state: undefined }).ok).toBe(false);
    const { state: _removed, ...withoutState } = base;
    void _removed;
    expect(validateCheckpointSubmission(withoutState).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, unitsDone: -1 }).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, unitsDone: Number.NaN }).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, unitsTotal: -5 }).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, stage: 123 }).ok).toBe(false);
    expect(validateCheckpointSubmission({ ...base, message: false }).ok).toBe(false);
  });
});

describe('validateRunnerTelemetry', () => {
  const validTelemetry = {
    sampledAt: 1_700_000_000_000,
    cpuLoadPct: 42.5,
    heapUsedMb: 128.4,
    heapTotalMb: 512,
    activeLanes: 2,
    maxLanes: 4,
    tasksPerMin: 12.5,
    avgTaskMs: 850,
    p95TaskMs: 1400,
    networkRttMs: 24,
    connectionState: 'connected' as const,
    batteryLevel: 0.85,
    batteryCharging: true
  };

  it('accepts full and minimal runner telemetry payloads', () => {
    const full = validateRunnerTelemetry(validTelemetry);
    expect(full.ok).toBe(true);
    if (full.ok) {
      expect(full.value).toEqual(validTelemetry);
    }

    const minimal = validateRunnerTelemetry({
      sampledAt: 0,
      activeLanes: 0,
      maxLanes: 0,
      tasksPerMin: 0,
      avgTaskMs: 0,
      connectionState: 'reconnecting'
    });
    expect(minimal.ok).toBe(true);

    expect(
      validateRunnerTelemetry({
        sampledAt: 100,
        activeLanes: 0,
        maxLanes: 2,
        tasksPerMin: 0,
        avgTaskMs: 0,
        connectionState: 'disconnected',
        cpuLoadPct: 0,
        batteryLevel: 1
      }).ok
    ).toBe(true);
  });

  it('rejects invalid runner telemetry payloads', () => {
    expect(validateRunnerTelemetry(null).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, sampledAt: -1 }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, sampledAt: Number.NaN }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, activeLanes: -1 }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, activeLanes: 1.5 }).ok).toBe(false);
    expect(
      validateRunnerTelemetry({
        ...validTelemetry,
        activeLanes: Number.MAX_SAFE_INTEGER + 1
      }).ok
    ).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, maxLanes: -1 }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, maxLanes: 2.2 }).ok).toBe(false);
    expect(
      validateRunnerTelemetry({
        ...validTelemetry,
        maxLanes: Number.MAX_SAFE_INTEGER + 1
      }).ok
    ).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, tasksPerMin: -0.1 }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, avgTaskMs: -1 }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, connectionState: 'idle' }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, cpuLoadPct: -1 }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, cpuLoadPct: 100.1 }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, heapUsedMb: -1 }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, heapTotalMb: Number.POSITIVE_INFINITY }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, p95TaskMs: -10 }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, networkRttMs: Number.NaN }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, batteryLevel: -0.01 }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, batteryLevel: 1.01 }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, batteryLevel: Number.NaN }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, batteryLevel: Number.POSITIVE_INFINITY }).ok).toBe(false);
    expect(validateRunnerTelemetry({ ...validTelemetry, batteryCharging: 'true' }).ok).toBe(false);
  });

  it('validates batteryLevel boundary values and discharging state cleanly', () => {
    const empty = validateRunnerTelemetry({
      sampledAt: 100,
      activeLanes: 0,
      maxLanes: 2,
      tasksPerMin: 0,
      avgTaskMs: 0,
      connectionState: 'connected',
      batteryLevel: 0,
      batteryCharging: false
    });
    expect(empty.ok).toBe(true);
    if (empty.ok) {
      expect(empty.value.batteryLevel).toBe(0);
      expect(empty.value.batteryCharging).toBe(false);
    }

    const mid = validateRunnerTelemetry({
      sampledAt: 100,
      activeLanes: 1,
      maxLanes: 2,
      tasksPerMin: 4,
      avgTaskMs: 250,
      connectionState: 'connected',
      batteryLevel: 0.84,
      batteryCharging: true
    });
    expect(mid.ok).toBe(true);
    if (mid.ok) {
      expect(mid.value.batteryLevel).toBe(0.84);
      expect(mid.value.batteryCharging).toBe(true);
    }
  });
});

describe('validateTaskGoalTelemetry', () => {
  it('accepts full and minimal goal telemetry payloads', () => {
    const full = validateTaskGoalTelemetry({
      progress: 0.4,
      unitsDone: 400,
      unitsTotal: 1000,
      unitLabel: 'batches',
      unitsPerSec: 25.5,
      etaMs: 23_529,
      stage: 'reduce',
      message: 'Reducing partial buckets'
    });
    expect(full.ok).toBe(true);
    if (full.ok) {
      expect(full.value).toEqual({
        progress: 0.4,
        unitsDone: 400,
        unitsTotal: 1000,
        unitLabel: 'batches',
        unitsPerSec: 25.5,
        etaMs: 23_529,
        stage: 'reduce',
        message: 'Reducing partial buckets'
      });
    }

    expect(validateTaskGoalTelemetry({ progress: 0 }).ok).toBe(true);
    expect(validateTaskGoalTelemetry({ progress: 1, unitsDone: 0, unitsTotal: 0 }).ok).toBe(true);
  });

  it('rejects invalid goal telemetry payloads', () => {
    expect(validateTaskGoalTelemetry('bad').ok).toBe(false);
    expect(validateTaskGoalTelemetry({ progress: -0.01 }).ok).toBe(false);
    expect(validateTaskGoalTelemetry({ progress: 1.01 }).ok).toBe(false);
    expect(validateTaskGoalTelemetry({ progress: Number.NaN }).ok).toBe(false);
    expect(validateTaskGoalTelemetry({ progress: 0.5, unitsDone: -1 }).ok).toBe(false);
    expect(validateTaskGoalTelemetry({ progress: 0.5, unitsTotal: Number.POSITIVE_INFINITY }).ok).toBe(false);
    expect(validateTaskGoalTelemetry({ progress: 0.5, unitsPerSec: -0.5 }).ok).toBe(false);
    expect(validateTaskGoalTelemetry({ progress: 0.5, etaMs: -100 }).ok).toBe(false);
    expect(validateTaskGoalTelemetry({ progress: 0.5, unitLabel: 42 }).ok).toBe(false);
    expect(validateTaskGoalTelemetry({ progress: 0.5, stage: {} }).ok).toBe(false);
    expect(validateTaskGoalTelemetry({ progress: 0.5, message: null }).ok).toBe(false);
  });
});

describe('telemetry and checkpoint protocol types', () => {
  it('supports reconnecting status, extended records, and new GridEvent variants', () => {
    const status: WorkerStatus = 'reconnecting';
    const checkpoint: TaskCheckpoint = {
      taskId: 't1',
      jobId: 'j1',
      seq: 1,
      progress: 0.5,
      state: { idx: 50 },
      unitsDone: 50,
      unitsTotal: 100,
      stage: 'run',
      message: 'half',
      savedAt: 1000,
      workerId: 'w1'
    };
    const telemetry = {
      sampledAt: 1000,
      activeLanes: 1,
      maxLanes: 2,
      tasksPerMin: 5,
      avgTaskMs: 200,
      connectionState: 'connected' as const
    };
    const goal = { progress: 0.5, unitsDone: 50, unitsTotal: 100, stage: 'run' };
    const worker: WorkerRecord = {
      id: 'w1',
      status,
      capabilities: cpuWorker,
      completedTasks: 0,
      failedTasks: 0,
      lastHeartbeatAt: 1000,
      connectedAt: 500,
      telemetry,
      goal
    };
    const task: TaskRecord = {
      id: 't1',
      jobId: 'j1',
      key: 'k1',
      executor: 'js-module',
      payload: {},
      assets: [],
      status: 'leased',
      priority: 0,
      attempts: 1,
      maxAttempts: 3,
      timeoutMs: 10000,
      progress: 0.5,
      checkpoint,
      goal,
      resumedFromCheckpoint: true,
      createdAt: 500,
      updatedAt: 1000
    };
    const record: WorkerTelemetryRecord = {
      id: 1,
      workerId: 'w1',
      sampledAt: 1000,
      telemetry,
      goal,
      activeTaskId: 't1'
    };
    const events: GridEvent[] = [
      {
        type: 'task.checkpointed',
        timestamp: 1000,
        data: {
          taskId: 't1',
          jobId: 'j1',
          workerId: 'w1',
          seq: 1,
          progress: 0.5,
          unitsDone: 50,
          unitsTotal: 100,
          stage: 'run'
        }
      },
      {
        type: 'worker.telemetry',
        timestamp: 1000,
        data: {
          workerId: 'w1',
          telemetry,
          goal,
          activeTaskId: 't1'
        }
      }
    ];

    const snapshot: ClusterSnapshot = {
      timestamp: 1000,
      buildVersion: '0.1.0-0123456789abcdef',
      httpsUrl: 'https://localhost:8766',
      stats: {
        onlineWorkers: 1,
        busyWorkers: 1,
        totalJobs: 1,
        activeJobs: 1,
        pendingTasks: 0,
        leasedTasks: 1,
        completedTasks: 0,
        failedTasks: 0,
        cancelledTasks: 0
      },
      workers: [worker],
      jobs: [],
      recentTasks: [task]
    };
    const resultEntry: JobResultEntry = {
      taskId: 't1',
      key: 'k1',
      status: 'completed',
      executor: 'js-module',
      workerId: 'w1',
      durationMs: 120,
      result: { ok: true },
      finishedAt: 1120
    };
    const jobResults: JobResultsResponse = {
      jobId: 'j1',
      status: 'completed',
      results: [resultEntry]
    };

    expect(worker.status).toBe('reconnecting');
    expect(task.resumedFromCheckpoint).toBe(true);
    expect(record.activeTaskId).toBe('t1');
    expect(events).toHaveLength(2);
    expect(snapshot.httpsUrl).toBe('https://localhost:8766');
    expect(snapshot.buildVersion).toBe('0.1.0-0123456789abcdef');
    expect(jobResults.results[0]?.taskId).toBe('t1');
  });

  it('supports boot_failure DiagnosticCategory, worker.reload events, and reload request validation', () => {
    const category: DiagnosticCategory = 'boot_failure';
    expect(VALID_DIAGNOSTIC_CATEGORIES.has(category)).toBe(true);

    const reloadEvent: GridEvent = {
      type: 'worker.reload',
      timestamp: 2000,
      data: {
        workerId: 'w1',
        reason: 'new ui build',
        buildVersion: '0.1.0-abcdef0123456789'
      }
    };
    const req: WorkerReloadRequest = { workerId: 'w1', reason: 'upgrade' };
    const res: WorkerReloadResponse = {
      ok: true,
      workerId: 'w1',
      reason: 'upgrade',
      buildVersion: '0.1.0-abcdef0123456789',
      deliveredAt: 2000
    };
    const bootFailures: BootFailuresSummary = {
      count: 2,
      lastFailureAt: 1999,
      lastBuildVersion: '0.1.0-deadbeefcafebabe'
    };
    const metrics: Pick<MetricsSnapshot, 'bootFailures'> = { bootFailures };

    expect(reloadEvent.type).toBe('worker.reload');
    expect(req.workerId).toBe('w1');
    expect(res.ok).toBe(true);
    expect(metrics.bootFailures?.count).toBe(2);

    expect(validateWorkerReloadRequest({})).toEqual({ ok: true, value: {} });
    expect(
      validateWorkerReloadRequest({ workerId: '  w-1  ', reason: '  deploy  ' })
    ).toEqual({
      ok: true,
      value: { workerId: 'w-1', reason: 'deploy' }
    });
    expect(validateWorkerReloadRequest({ reason: '   ' })).toEqual({
      ok: true,
      value: {}
    });

    expect(validateWorkerReloadRequest(null).ok).toBe(false);
    expect(validateWorkerReloadRequest([]).ok).toBe(false);
    expect(validateWorkerReloadRequest({ workerId: '' }).ok).toBe(false);
    expect(validateWorkerReloadRequest({ workerId: '   ' }).ok).toBe(false);
    expect(validateWorkerReloadRequest({ workerId: 123 }).ok).toBe(false);
    expect(validateWorkerReloadRequest({ workerId: 'w'.repeat(129) }).ok).toBe(false);
    expect(validateWorkerReloadRequest({ reason: 42 }).ok).toBe(false);
    expect(validateWorkerReloadRequest({ reason: 'r'.repeat(501) }).ok).toBe(false);
  });

  it('caps durationMs at 1 year, restricts asset URLs, caps assets at 128, and validates optional submission taskId', () => {
    const oneYearMs = 31_536_000_000;
    expect(
      validateTaskSubmission({
        taskId: ' tsk-1 ',
        workerId: 'w1',
        leaseToken: 'tok-1',
        result: { ok: true },
        durationMs: oneYearMs
      })
    ).toEqual({
      ok: true,
      value: {
        taskId: 'tsk-1',
        workerId: 'w1',
        leaseToken: 'tok-1',
        result: { ok: true },
        durationMs: oneYearMs
      }
    });
    expect(
      validateTaskSubmission({
        workerId: 'w1',
        leaseToken: 'tok-1',
        result: 1,
        durationMs: oneYearMs + 1
      }).ok
    ).toBe(false);
    expect(
      validateTaskSubmission({
        taskId: '   ',
        workerId: 'w1',
        leaseToken: 'tok-1',
        result: 1
      }).ok
    ).toBe(false);

    expect(
      validateTaskFailure({
        taskId: ' tsk-2 ',
        workerId: 'w1',
        leaseToken: 'tok-1',
        error: 'boom',
        durationMs: oneYearMs
      })
    ).toEqual({
      ok: true,
      value: {
        taskId: 'tsk-2',
        workerId: 'w1',
        leaseToken: 'tok-1',
        error: 'boom',
        durationMs: oneYearMs
      }
    });
    expect(
      validateTaskFailure({
        workerId: 'w1',
        leaseToken: 'tok-1',
        error: 'boom',
        durationMs: oneYearMs + 1
      }).ok
    ).toBe(false);

    // Allowed asset URLs: http:, https:, relative / path.
    for (const goodUrl of [
      'http://example.com/a.bin',
      'https://example.com/b.wasm',
      '/assets/model.onnx'
    ]) {
      expect(
        validateJobSpec({
          name: 'asset-ok',
          defaultAssets: [{ id: 'a', url: goodUrl }],
          tasks: [{ executor: 'builtin-demo', payload: {} }]
        }).ok
      ).toBe(true);
    }

    // Disallowed asset URLs.
    for (const badUrl of [
      'javascript:alert(1)',
      'data:text/plain,hello',
      'file:///etc/passwd',
      '//evil.example/a.bin',
      '/\\evil.com/a.bin',
      'https://example.com/bad\\path.bin',
      'relative/no-leading-slash.bin',
      'https://example.com/bad\nurl'
    ]) {
      expect(
        validateJobSpec({
          name: 'asset-bad',
          defaultAssets: [{ id: 'a', url: badUrl }],
          tasks: [{ executor: 'builtin-demo', payload: {} }]
        }).ok
      ).toBe(false);
    }

    // Native onnx-runtime executor is accepted.
    expect(
      validateJobSpec({
        name: 'ort-job',
        tasks: [{ executor: 'onnx-runtime', payload: { modelAssetKey: 'm', inputs: {} } }]
      }).ok
    ).toBe(true);

    // Asset array cap (<= 128).
    const okAssets = Array.from({ length: 128 }, (_, i) => ({
      id: `a${i}`,
      url: `/assets/${i}.bin`
    }));
    expect(
      validateJobSpec({
        name: 'assets-128',
        defaultAssets: okAssets,
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(true);
    expect(
      validateJobSpec({
        name: 'assets-129',
        defaultAssets: [...okAssets, { id: 'a128', url: '/assets/128.bin' }],
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);

    // Round 5 bounds: maxAttempts <= 100, timeoutMs <= 24h, submission.metrics <= 64 keys.
    expect(
      validateJobSpec({
        name: 'max-attempts-ok',
        tasks: [{ executor: 'builtin-demo', payload: {}, maxAttempts: 100 }]
      }).ok
    ).toBe(true);
    expect(
      validateJobSpec({
        name: 'max-attempts-too-high',
        tasks: [{ executor: 'builtin-demo', payload: {}, maxAttempts: 101 }]
      }).ok
    ).toBe(false);

    const maxTimeoutMs = 86_400_000;
    expect(
      validateJobSpec({
        name: 'timeout-ok',
        tasks: [{ executor: 'builtin-demo', payload: {}, timeoutMs: maxTimeoutMs }]
      }).ok
    ).toBe(true);
    expect(
      validateJobSpec({
        name: 'timeout-too-high',
        tasks: [{ executor: 'builtin-demo', payload: {}, timeoutMs: maxTimeoutMs + 1 }]
      }).ok
    ).toBe(false);

    const okMetrics = Object.fromEntries(
      Array.from({ length: 64 }, (_, i) => [`m${i}`, i])
    );
    expect(
      validateTaskSubmission({
        workerId: 'w1',
        leaseToken: 'tok-1',
        result: { ok: true },
        metrics: okMetrics
      }).ok
    ).toBe(true);
    expect(
      validateTaskSubmission({
        workerId: 'w1',
        leaseToken: 'tok-1',
        result: { ok: true },
        metrics: { ...okMetrics, m64: 64 }
      }).ok
    ).toBe(false);
  });
});

describe('isGpuTask', () => {
  it('identifies webgpu-compute executor, webgpu/shaderF16 requirements, and GPU tags case-insensitively', () => {
    expect(isGpuTask({ executor: 'webgpu-compute' })).toBe(true);
    expect(isGpuTask({ executor: 'js-module', requirements: { webgpu: true } })).toBe(true);
    expect(isGpuTask({ executor: 'js-module', requirements: { shaderF16: true } })).toBe(true);
    expect(isGpuTask({ executor: 'js-module', requirements: { tags: ['CUDA'] } })).toBe(true);
    expect(isGpuTask({ executor: 'js-module', requirements: { tags: ['local-gpu'] } })).toBe(true);
    expect(isGpuTask({ executor: 'js-module', requirements: { tags: ['Nvidia'] } })).toBe(true);
    expect(isGpuTask({ executor: 'js-module', requirements: { tags: ['gpu'] } })).toBe(true);
    expect(isGpuTask({ executor: 'js-module', requirements: { tags: ['ROCm'] } })).toBe(true);
    expect(isGpuTask({ executor: 'js-module', requirements: { tags: ['DirectML'] } })).toBe(true);
    expect(isGpuTask({ executor: 'js-module', requirements: { tags: ['vulkan'] } })).toBe(true);
  });

  it('returns false for CPU-only tasks without GPU executor, flags, or tags', () => {
    expect(isGpuTask({ executor: 'js-module' })).toBe(false);
    expect(isGpuTask({ executor: 'wasm-kernel', requirements: { wasmSimd: true, tags: ['cpu-pool', 'python'] } })).toBe(false);
    expect(isGpuTask({ executor: 'builtin-demo', requirements: { minCores: 4 } })).toBe(false);
  });
});

describe('native ML/CLI protocol extensions and command tasks', () => {
  it('exports TABGRID_RESTART_EXIT_CODE === 75 and TaskKind including command', () => {
    expect(TABGRID_RESTART_EXIT_CODE).toBe(75);
    const kind: TaskKind = 'command';
    expect(kind).toBe('command');
  });

  it('validates DeviceCapabilities native ML and CLI fields while staying backwards compatible', () => {
    const cliCaps: DeviceCapabilities = {
      ...gpuWorker,
      nativeGpuBackends: ['cuda', 'directml', 'cuda'],
      mlFrameworks: ['pytorch', 'pytorch-cuda', 'onnxruntime', 'pytorch'],
      unifiedMemoryMb: 16384,
      commandExec: true
    };
    const res = validateCapabilities(cliCaps);
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.value.nativeGpuBackends).toEqual(['cuda', 'directml']);
      expect(res.value.mlFrameworks).toEqual(['pytorch', 'pytorch-cuda', 'onnxruntime']);
      expect(res.value.unifiedMemoryMb).toBe(16384);
      expect(res.value.commandExec).toBe(true);
    }

    const appleCaps = validateCapabilities({
      ...cpuWorker,
      platform: 'macos',
      nativeGpuBackends: ['metal', 'mps', 'mlx'],
      mlFrameworks: ['pytorch-mps', 'mlx'],
      unifiedMemoryMb: 0,
      commandExec: false
    });
    expect(appleCaps.ok).toBe(true);
    if (appleCaps.ok) {
      expect(appleCaps.value.nativeGpuBackends).toEqual(['metal', 'mps', 'mlx']);
      expect(appleCaps.value.mlFrameworks).toEqual(['pytorch-mps', 'mlx']);
      expect(appleCaps.value.unifiedMemoryMb).toBe(0);
      expect(appleCaps.value.commandExec).toBe(false);
    }

    // Backwards compatibility: omitted optional fields stay undefined.
    const legacyRes = validateCapabilities(cpuWorker);
    expect(legacyRes.ok).toBe(true);
    if (legacyRes.ok) {
      expect(legacyRes.value.nativeGpuBackends).toBeUndefined();
      expect(legacyRes.value.mlFrameworks).toBeUndefined();
      expect(legacyRes.value.unifiedMemoryMb).toBeUndefined();
      expect(legacyRes.value.commandExec).toBeUndefined();
    }

    // Reject malformed native ML/CLI fields.
    expect(
      validateCapabilities({ ...cpuWorker, nativeGpuBackends: 'cuda' }).ok
    ).toBe(false);
    expect(
      validateCapabilities({ ...cpuWorker, nativeGpuBackends: ['vulkan'] }).ok
    ).toBe(false);
    expect(
      validateCapabilities({ ...cpuWorker, nativeGpuBackends: [123] }).ok
    ).toBe(false);
    expect(
      validateCapabilities({ ...cpuWorker, mlFrameworks: 'pytorch' }).ok
    ).toBe(false);
    expect(
      validateCapabilities({ ...cpuWorker, mlFrameworks: ['tensorflow'] }).ok
    ).toBe(false);
    expect(
      validateCapabilities({ ...cpuWorker, unifiedMemoryMb: -1 }).ok
    ).toBe(false);
    expect(
      validateCapabilities({ ...cpuWorker, unifiedMemoryMb: Number.NaN }).ok
    ).toBe(false);
    expect(
      validateCapabilities({ ...cpuWorker, unifiedMemoryMb: '16384' }).ok
    ).toBe(false);
    expect(
      validateCapabilities({ ...cpuWorker, commandExec: 'true' }).ok
    ).toBe(false);
  });

  it('validates requireCommand and requireNativeGpu on TaskRequirements', () => {
    const reqs: TaskRequirements = {
      requireCommand: true,
      requireNativeGpu: true,
      minCores: 8
    };
    const res = validateJobSpec({
      name: 'native-train',
      defaultRequirements: reqs,
      tasks: [
        {
          executor: 'command',
          payload: { command: 'python3', args: ['train.py'] },
          requirements: { requireCommand: true, requireNativeGpu: false }
        }
      ]
    });
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.value.defaultRequirements?.requireCommand).toBe(true);
      expect(res.value.defaultRequirements?.requireNativeGpu).toBe(true);
      expect(res.value.tasks[0]?.requirements?.requireCommand).toBe(true);
      expect(res.value.tasks[0]?.requirements?.requireNativeGpu).toBe(false);
    }

    expect(
      validateJobSpec({
        name: 'bad-req-cmd',
        defaultRequirements: { requireCommand: 'yes' },
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);
    expect(
      validateJobSpec({
        name: 'bad-req-gpu',
        tasks: [
          {
            executor: 'command',
            payload: { command: 'echo' },
            requirements: { requireNativeGpu: 1 }
          }
        ]
      }).ok
    ).toBe(false);
  });

  it('validates command task payloads in validateJobSpec', () => {
    const fullPayload: CommandTaskPayload = {
      command: 'python3',
      args: ['-m', 'torch.distributed.run', '-m', 'train', ''],
      cwd: '/workspace/train',
      env: { CUDA_VISIBLE_DEVICES: '0', OMP_NUM_THREADS: '8' },
      timeoutMs: 3_600_000,
      metricPattern: 'loss=([0-9.]+)'
    };

    const fullJob = validateJobSpec({
      name: 'cmd-full',
      tasks: [
        {
          executor: 'command',
          payload: fullPayload as unknown as Record<string, unknown>,
          requirements: { requireCommand: true, requireNativeGpu: true }
        }
      ]
    });
    expect(fullJob.ok).toBe(true);

    const minimalJob = validateJobSpec({
      name: 'cmd-minimal',
      tasks: [{ executor: 'command', payload: { command: 'nvidia-smi' } }]
    });
    expect(minimalJob.ok).toBe(true);

    // Invalid command payloads.
    const invalidPayloads: Array<Record<string, unknown>> = [
      {},
      { command: '' },
      { command: '   ' },
      { command: 123 },
      { command: null },
      { command: 'python3', args: '-m train' },
      { command: 'python3', args: ['--epochs', 10] },
      { command: 'python3', cwd: '' },
      { command: 'python3', cwd: '   ' },
      { command: 'python3', cwd: 42 },
      { command: 'python3', env: [] },
      { command: 'python3', env: { THREADS: 4 } },
      {
        command: 'python3',
        env: JSON.parse('{"__proto__": "bad"}') as Record<string, unknown>
      },
      { command: 'python3', timeoutMs: 0 },
      { command: 'python3', timeoutMs: -500 },
      { command: 'python3', timeoutMs: Number.NaN },
      { command: 'python3', timeoutMs: Number.POSITIVE_INFINITY },
      { command: 'python3', timeoutMs: '5000' },
      { command: 'python3', metricPattern: '' },
      { command: 'python3', metricPattern: '   ' },
      { command: 'python3', metricPattern: 99 }
    ];

    for (const badPayload of invalidPayloads) {
      expect(
        validateJobSpec({
          name: 'cmd-bad',
          tasks: [{ executor: 'command', payload: badPayload }]
        }).ok
      ).toBe(false);
    }
  });

  it('validates live telemetry pull responses and goal/runner vitals extensions', () => {
    const goalWithMetrics = validateTaskGoalTelemetry({
      progress: 0.42,
      unitsDone: 420,
      unitsTotal: 1000,
      unitLabel: 'steps',
      stage: 'sft_train',
      message: 'step=420/1000 loss=0.312',
      metrics: { loss: 0.312, lr: 0.0001 }
    });
    expect(goalWithMetrics.ok).toBe(true);
    if (goalWithMetrics.ok) {
      expect(goalWithMetrics.value.metrics).toEqual({ loss: 0.312, lr: 0.0001 });
    }

    const pullRes = validateTelemetryPullResponse({
      requestId: 'req-123',
      workerId: '  wrk-cuda-1  ',
      snapshot: {
        workerId: 'wrk-cuda-1',
        sampledAt: 1766754000000,
        activeTaskId: 'task-1',
        vitals: {
          sampledAt: 1766754000000,
          cpuLoadPct: 45.2,
          heapUsedMb: 120,
          heapTotalMb: 256,
          rssMb: 384,
          activeLanes: 1,
          maxLanes: 2,
          tasksPerMin: 1.5,
          avgTaskMs: 1200,
          connectionState: 'connected',
          gpu: {
            backend: 'cuda',
            name: 'NVIDIA GeForce RTX 4080 SUPER',
            gpuUtilPct: 94,
            vramUsedMb: 12288,
            vramTotalMb: 16384
          },
          childProcess: {
            pid: 4242,
            command: 'python',
            rssMb: 2048.5,
            cpuPct: 185.2
          }
        },
        logs: [
          {
            ts: 1766753999000,
            stream: 'stdout',
            level: 'info',
            line: 'TABGRID_METRICS {"step":420,"loss":0.312}',
            taskId: 'task-1'
          }
        ],
        stdoutTail: 'step=420/1000 loss=0.312',
        stderrTail: '',
        metrics: { loss: 0.312, step: 420 },
        goal: {
          progress: 0.42,
          stage: 'sft_train',
          message: 'step=420/1000'
        }
      }
    });
    expect(pullRes.ok).toBe(true);
    if (pullRes.ok) {
      expect(pullRes.value.workerId).toBe('wrk-cuda-1');
      expect(pullRes.value.snapshot.vitals.gpu?.vramUsedMb).toBe(12288);
      expect(pullRes.value.snapshot.vitals.childProcess?.pid).toBe(4242);
      expect(pullRes.value.snapshot.logs).toHaveLength(1);
    }

    expect(
      validateTelemetryPullResponse({
        requestId: '',
        workerId: 'wrk-1',
        snapshot: {}
      }).ok
    ).toBe(false);
    expect(
      validateTelemetryPullResponse({
        requestId: 'req-1',
        workerId: 'wrk-1',
        snapshot: {
          workerId: 'wrk-1',
          sampledAt: 1000,
          vitals: {
            sampledAt: 1000,
            activeLanes: 0,
            maxLanes: 1,
            tasksPerMin: 0,
            avgTaskMs: 0,
            connectionState: 'connected',
            gpu: { backend: 'cuda', gpuUtilPct: 150 }
          },
          logs: []
        }
      }).ok
    ).toBe(false);
  });
});

describe('iOS/iPadOS memory & asset budget matcher protection', () => {
  const ipadWorker: DeviceCapabilities = {
    webgpu: true,
    shaderF16: true,
    maxBufferSize: 1024 * 1024 * 1024,
    wasmSimd: true,
    cores: 8,
    memoryGb: 1.0,
    maxAssetBytes: 32 * 1024 * 1024,
    opfs: true,
    wakeLock: true,
    platform: 'ios',
    gpuVendor: 'apple',
    gpuRenderer: 'Apple GPU',
    gpuGflops: 600,
    tags: ['ios']
  };

  const iphoneWorker: DeviceCapabilities = {
    ...ipadWorker,
    cores: 6,
    memoryGb: 0.75
  };

  const macosNodeV9lm: DeviceCapabilities = {
    webgpu: true,
    shaderF16: true,
    maxBufferSize: 4 * 1024 * 1024 * 1024,
    wasmSimd: true,
    cores: 12,
    memoryGb: 32,
    opfs: true,
    wakeLock: true,
    platform: 'macos',
    gpuVendor: 'apple',
    gpuRenderer: 'Apple M3 Pro',
    gpuGflops: 1150,
    tags: ['macos', 'desktop']
  };

  it('routes minMemoryGb: 4 WebGPU jobs to Macos-Node-v9lm and never to iPad or iPhone', () => {
    const heavyOnnxReq: TaskRequirements = {
      webgpu: true,
      shaderF16: true,
      minMemoryGb: 4,
      minGpuGflops: 50
    };

    const ipadMatch = matchesRequirements(ipadWorker, heavyOnnxReq);
    const iphoneMatch = matchesRequirements(iphoneWorker, heavyOnnxReq);
    const macMatch = matchesRequirements(macosNodeV9lm, heavyOnnxReq);

    expect(ipadMatch.ok).toBe(false);
    expect(ipadMatch.reasons.some((r) => r.includes('4 GiB memory'))).toBe(true);
    expect(iphoneMatch.ok).toBe(false);
    expect(macMatch).toEqual({ ok: true, reasons: [] });

    expect(scoreWorkerFit(ipadWorker, heavyOnnxReq)).toBe(-1);
    expect(scoreWorkerFit(iphoneWorker, heavyOnnxReq)).toBe(-1);
    expect(scoreWorkerFit(macosNodeV9lm, heavyOnnxReq)).toBeGreaterThan(0);

    // Even minMemoryGb: 2 excludes both 1.0 GB iPad and 0.75 GB iPhone.
    expect(scoreWorkerFit(ipadWorker, { minMemoryGb: 2 })).toBe(-1);
    expect(scoreWorkerFit(iphoneWorker, { minMemoryGb: 2 })).toBe(-1);
  });

  it('filters out Steam Deck / low-GFLOPS Linux WebGPU browsers when minGpuGflops: 100 is declared', () => {
    const steamDeckBrowser: DeviceCapabilities = {
      webgpu: true,
      shaderF16: true,
      maxBufferSize: 1024 * 1024 * 1024,
      wasmSimd: true,
      cores: 8,
      memoryGb: 8, // Chrome on Steam Deck reports 8 GiB deviceMemory!
      maxAssetBytes: 48 * 1024 * 1024,
      opfs: true,
      wakeLock: true,
      platform: 'linux',
      gpuVendor: 'amd',
      gpuRenderer: 'AMD Custom GPU 0405 (vangogh)',
      gpuGflops: 9.7,
      tags: []
    };

    // minMemoryGb: 4 alone would pass Chrome's 8 GiB report on Steam Deck,
    // so minGpuGflops: 100 + minMemoryGb: 4 together exclude BOTH iOS and Steam Deck!
    const heavyOnnxReq: TaskRequirements = {
      webgpu: true,
      shaderF16: true,
      minMemoryGb: 4,
      minGpuGflops: 100
    };

    expect(matchesRequirements(steamDeckBrowser, heavyOnnxReq).ok).toBe(false);
    expect(
      matchesRequirements(steamDeckBrowser, heavyOnnxReq).reasons.some((r) =>
        r.includes('100 GFLOPS')
      )
    ).toBe(true);
    expect(scoreWorkerFit(steamDeckBrowser, heavyOnnxReq)).toBe(-1);
    expect(scoreWorkerFit(ipadWorker, heavyOnnxReq)).toBe(-1);
    expect(scoreWorkerFit(macosNodeV9lm, heavyOnnxReq)).toBeGreaterThan(0);
  });

  it('enforces minAssetBudgetMb and declared asset sizeBytes against maxAssetBytes', () => {
    // 75 MB model asset budget excludes iOS (32 MB cap) while permitting unbounded macOS.
    expect(matchesRequirements(ipadWorker, { minAssetBudgetMb: 75 }).ok).toBe(false);
    expect(matchesRequirements(macosNodeV9lm, { minAssetBudgetMb: 75 }).ok).toBe(true);

    // Mobile-sized 25 MB workload fits iPad and iPhone.
    expect(matchesRequirements(ipadWorker, { minAssetBudgetMb: 25 }).ok).toBe(true);
    expect(matchesRequirements(iphoneWorker, { minAssetBudgetMb: 25 }).ok).toBe(true);

    // Optional declared AssetRef sizeBytes check excludes iOS when > 32 MB or > 64 MB cumulative.
    expect(
      matchesRequirements(ipadWorker, undefined, undefined, [
        { id: 'mono-onnx', url: '/assets/model.onnx', sizeBytes: 75 * 1024 * 1024 }
      ]).ok
    ).toBe(false);
    expect(
      matchesRequirements(ipadWorker, undefined, undefined, [
        { id: 'a1', url: '/assets/a1.bin', sizeBytes: 25 * 1024 * 1024 },
        { id: 'a2', url: '/assets/a2.bin', sizeBytes: 25 * 1024 * 1024 },
        { id: 'a3', url: '/assets/a3.bin', sizeBytes: 25 * 1024 * 1024 }
      ]).ok
    ).toBe(false);
    expect(
      matchesRequirements(macosNodeV9lm, undefined, undefined, [
        { id: 'mono-onnx', url: '/assets/model.onnx', sizeBytes: 75 * 1024 * 1024 }
      ]).ok
    ).toBe(true);
  });

  it('validates maxAssetBytes in capabilities and minAssetBudgetMb in job requirements', () => {
    const validCaps = validateCapabilities(ipadWorker);
    expect(validCaps.ok).toBe(true);
    if (validCaps.ok) {
      expect(validCaps.value.maxAssetBytes).toBe(32 * 1024 * 1024);
    }

    expect(validateCapabilities({ ...ipadWorker, maxAssetBytes: -1 }).ok).toBe(false);
    expect(validateCapabilities({ ...ipadWorker, maxAssetBytes: Number.NaN }).ok).toBe(false);

    const validJob = validateJobSpec({
      name: 'onnx-eval',
      defaultRequirements: { minMemoryGb: 4, minAssetBudgetMb: 75 },
      tasks: [{ executor: 'js-module', entrypoint: '/assets/w.mjs', payload: {} }]
    });
    expect(validJob.ok).toBe(true);
    expect(
      validateJobSpec({
        name: 'bad-budget',
        defaultRequirements: { minAssetBudgetMb: -5 },
        tasks: [{ executor: 'js-module', entrypoint: '/assets/w.mjs', payload: {} }]
      }).ok
    ).toBe(false);
  });
});

describe('strict validateRequirements unknown-key rejection & Wishlist extensions', () => {
  it('rejects unknown requirement keys with actionable error listing invalid and canonical keys', () => {
    const directRes = validateRequirements({
      minCpuCores: 4,
      requiresWebGpu: true,
      minRamGb: 8
    });
    expect(directRes.ok).toBe(false);
    if (!directRes.ok) {
      expect(directRes.error).toContain('minCpuCores');
      expect(directRes.error).toContain('requiresWebGpu');
      expect(directRes.error).toContain('minRamGb');
      expect(directRes.error).toContain('minCores');
      expect(directRes.error).toContain('webgpu');
      expect(directRes.error).toContain('minMemoryGb');
      expect(directRes.error).toContain('minGpuGflops');
      expect(directRes.error).toContain('minAssetBudgetMb');
      expect(directRes.error).toContain('shaderF16');
      expect(directRes.error).toContain('allowSoftwareWebGpu');
      expect(directRes.error).toContain('gpuExclusive');
      expect(directRes.error).toContain('tags');
    }

    const defaultReqRes = validateJobSpec({
      name: 'bad-default-req-keys',
      defaultRequirements: { minCpuCores: 8 } as unknown as TaskRequirements,
      tasks: [{ executor: 'builtin-demo', payload: {} }]
    });
    expect(defaultReqRes.ok).toBe(false);
    if (!defaultReqRes.ok) {
      expect(defaultReqRes.error).toContain('job.defaultRequirements');
      expect(defaultReqRes.error).toContain('minCpuCores');
      expect(defaultReqRes.error).toContain('minCores');
    }

    const taskReqRes = validateJobSpec({
      name: 'bad-task-req-keys',
      tasks: [
        {
          executor: 'webgpu-compute',
          payload: {},
          requirements: { requiresWebGpu: true } as unknown as TaskRequirements
        }
      ]
    });
    expect(taskReqRes.ok).toBe(false);
    if (!taskReqRes.ok) {
      expect(taskReqRes.error).toContain('job.tasks[0].requirements');
      expect(taskReqRes.error).toContain('requiresWebGpu');
      expect(taskReqRes.error).toContain('webgpu');
    }

    const validCanonical = validateRequirements({
      webgpu: true,
      shaderF16: true,
      allowSoftwareWebGpu: false,
      gpuExclusive: true,
      minCores: 4,
      minMemoryGb: 8,
      minGpuGflops: 100,
      minAssetBudgetMb: 64,
      tags: ['desktop']
    });
    expect(validCanonical.ok).toBe(true);
    expect(validateRequirements({ allowSoftwareWebGpu: 'yes' }).ok).toBe(false);
    expect(validateRequirements({ gpuExclusive: 1 }).ok).toBe(false);
    expect(isGpuTask({ executor: 'js-module', requirements: { gpuExclusive: true } })).toBe(
      true
    );
  });

  it('supports draining worker status and uiBuildVersion / workerBundleVersion on payloads', () => {
    const status: WorkerStatus = 'draining';
    expect(status).toBe('draining');

    const snapshot: ClusterSnapshot = {
      timestamp: 1000,
      buildVersion: '0.1.0-abc',
      uiBuildVersion: '0.1.0-ui-abc',
      workerBundleVersion: '0.1.0-worker-abc',
      stats: {
        onlineWorkers: 1,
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
    const health: HealthResponse = {
      ok: true,
      buildVersion: '0.1.0-abc',
      uiBuildVersion: '0.1.0-ui-abc',
      workerBundleVersion: '0.1.0-worker-abc',
      uptimeMs: 500,
      now: 1000
    };
    const reloadRes: WorkerReloadResponse = {
      ok: true,
      buildVersion: '0.1.0-abc',
      uiBuildVersion: '0.1.0-ui-abc',
      workerBundleVersion: '0.1.0-worker-abc',
      deliveredAt: 1000
    };
    const reloadEvent: GridEvent = {
      type: 'worker.reload',
      timestamp: 1000,
      data: {
        buildVersion: '0.1.0-abc',
        uiBuildVersion: '0.1.0-ui-abc',
        workerBundleVersion: '0.1.0-worker-abc'
      }
    };

    expect(snapshot.uiBuildVersion).toBe('0.1.0-ui-abc');
    expect(health.workerBundleVersion).toBe('0.1.0-worker-abc');
    expect(reloadRes.uiBuildVersion).toBe('0.1.0-ui-abc');
    expect(reloadEvent.type).toBe('worker.reload');
  });

  it('validates optional owner on JobSpec and supports owner on JobRecord', () => {
    const valid = validateJobSpec({
      name: 'owned-job',
      owner: '  gregor@lan  ',
      tasks: [{ executor: 'builtin-demo', payload: {} }]
    });
    expect(valid.ok).toBe(true);
    if (valid.ok) {
      expect(valid.value.owner).toBe('gregor@lan');
    }

    const record: JobRecord = {
      id: 'job-1',
      name: 'owned-job',
      owner: 'gregor@lan',
      status: 'pending',
      priority: 0,
      totalTasks: 1,
      pendingTasks: 1,
      leasedTasks: 0,
      completedTasks: 0,
      failedTasks: 0,
      cancelledTasks: 0,
      createdAt: 1,
      updatedAt: 1
    };
    expect(record.owner).toBe('gregor@lan');

    expect(
      validateJobSpec({
        name: 'max-len-owner',
        owner: 'a'.repeat(128),
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(true);
    expect(
      validateJobSpec({
        name: 'empty-owner',
        owner: '   ',
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);
    expect(
      validateJobSpec({
        name: 'long-owner',
        owner: 'a'.repeat(129),
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);
    expect(
      validateJobSpec({
        name: 'non-string-owner',
        owner: 42,
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);
  });

  it('validates whenIdle and mode on WorkerReloadRequest', () => {
    const validSoft = validateWorkerReloadRequest({
      workerId: 'w-1',
      reason: 'update bundle',
      whenIdle: true,
      mode: 'soft'
    });
    expect(validSoft).toEqual({
      ok: true,
      value: {
        workerId: 'w-1',
        reason: 'update bundle',
        whenIdle: true,
        mode: 'soft'
      }
    });

    const validHard = validateWorkerReloadRequest({
      whenIdle: false,
      mode: 'hard'
    });
    expect(validHard).toEqual({
      ok: true,
      value: {
        whenIdle: false,
        mode: 'hard'
      }
    });

    expect(validateWorkerReloadRequest({ whenIdle: 'true' }).ok).toBe(false);
    expect(validateWorkerReloadRequest({ mode: 'graceful' }).ok).toBe(false);
    expect(validateWorkerReloadRequest({ mode: 123 }).ok).toBe(false);
  });

  it('validates python capability block and scriptAsset on CommandTaskPayload', () => {
    const capsRes = validateCapabilities({
      ...cpuWorker,
      python: {
        path: '  /usr/bin/python3  ',
        version: '  3.12.2  ',
        packages: {
          torch: '2.5.1',
          onnxruntime: true,
          cupy: false
        }
      }
    });
    expect(capsRes.ok).toBe(true);
    if (capsRes.ok) {
      expect(capsRes.value.python).toEqual({
        path: '/usr/bin/python3',
        version: '3.12.2',
        packages: {
          torch: '2.5.1',
          onnxruntime: true,
          cupy: false
        }
      });
    }

    expect(validateCapabilities({ ...cpuWorker, python: 'python3' }).ok).toBe(false);
    expect(validateCapabilities({ ...cpuWorker, python: { path: '   ' } }).ok).toBe(false);
    expect(
      validateCapabilities({ ...cpuWorker, python: { path: '/usr/bin/python3', version: 312 } }).ok
    ).toBe(false);
    expect(
      validateCapabilities({
        ...cpuWorker,
        python: { path: '/usr/bin/python3', packages: ['torch'] }
      }).ok
    ).toBe(false);
    expect(
      validateCapabilities({
        ...cpuWorker,
        python: { path: '/usr/bin/python3', packages: { torch: 2 } }
      }).ok
    ).toBe(false);
    expect(
      validateCapabilities({
        ...cpuWorker,
        python: {
          path: '/usr/bin/python3',
          packages: JSON.parse('{"__proto__": "bad"}') as Record<string, unknown>
        }
      }).ok
    ).toBe(false);

    const cmdPayload: CommandTaskPayload = {
      command: 'python3',
      scriptAsset: 'train-script'
    };
    expect(
      validateJobSpec({
        name: 'script-asset-job',
        tasks: [
          {
            executor: 'command',
            payload: cmdPayload as unknown as Record<string, unknown>
          }
        ]
      }).ok
    ).toBe(true);
    expect(
      validateJobSpec({
        name: 'bad-script-asset-job',
        tasks: [
          {
            executor: 'command',
            payload: { command: 'python3', scriptAsset: '   ' }
          }
        ]
      }).ok
    ).toBe(false);
  });

  it('rejects software WebGPU renderers unless allowSoftwareWebGpu is true', () => {
    const softwareRenderers = [
      'ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)',
      'llvmpipe (LLVM 15.0.7, 256 bits)',
      'Gallium 0.4 on softpipe',
      'lavapipe',
      'Microsoft Basic Render Driver'
    ];

    for (const renderer of softwareRenderers) {
      const swWorker: DeviceCapabilities = {
        ...gpuWorker,
        gpuRenderer: renderer
      };
      expect(isSoftwareGpuRenderer(renderer)).toBe(true);

      const rejected = matchesRequirements(swWorker, { webgpu: true });
      expect(rejected.ok).toBe(false);
      expect(rejected.reasons.some((r) => r.toLowerCase().includes('software'))).toBe(true);
      expect(scoreWorkerFit(swWorker, { webgpu: true })).toBe(-1);

      const explicitFalse = matchesRequirements(swWorker, {
        webgpu: true,
        allowSoftwareWebGpu: false
      });
      expect(explicitFalse.ok).toBe(false);

      const allowed = matchesRequirements(swWorker, {
        webgpu: true,
        allowSoftwareWebGpu: true
      });
      expect(allowed).toEqual({ ok: true, reasons: [] });
      expect(
        scoreWorkerFit(swWorker, { webgpu: true, allowSoftwareWebGpu: true })
      ).toBeGreaterThan(0);

      // Non-WebGPU tasks are not blocked by software gpuRenderer.
      expect(matchesRequirements(swWorker, { minCores: 4 })).toEqual({
        ok: true,
        reasons: []
      });
    }

    expect(isSoftwareGpuRenderer(gpuWorker.gpuRenderer)).toBe(false);
    expect(matchesRequirements(gpuWorker, { webgpu: true })).toEqual({
      ok: true,
      reasons: []
    });
  });

  it('enforces asset byte budgets in scoreWorkerFit via optional assets parameter', () => {
    const constrainedWorker: DeviceCapabilities = {
      ...gpuWorker,
      maxAssetBytes: 32 * 1024 * 1024
    };
    const unboundedWorker: DeviceCapabilities = {
      ...gpuWorker
    };
    delete unboundedWorker.maxAssetBytes;

    const oversizedAsset = [
      { id: 'model', url: '/assets/model.onnx', sizeBytes: 40 * 1024 * 1024 }
    ];
    const cumulativeOverflowAssets = [
      { id: 'a1', url: '/assets/a1.bin', sizeBytes: 25 * 1024 * 1024 },
      { id: 'a2', url: '/assets/a2.bin', sizeBytes: 25 * 1024 * 1024 },
      { id: 'a3', url: '/assets/a3.bin', sizeBytes: 25 * 1024 * 1024 }
    ];
    const fittingAssets = [
      { id: 'a1', url: '/assets/a1.bin', sizeBytes: 24 * 1024 * 1024 },
      { id: 'a2', url: '/assets/a2.bin', sizeBytes: 24 * 1024 * 1024 }
    ];

    expect(scoreWorkerFit(constrainedWorker, { webgpu: true }, undefined, oversizedAsset)).toBe(-1);
    expect(
      scoreWorkerFit(constrainedWorker, { webgpu: true }, undefined, cumulativeOverflowAssets)
    ).toBe(-1);
    expect(
      scoreWorkerFit(constrainedWorker, { webgpu: true }, undefined, fittingAssets)
    ).toBeGreaterThan(0);
    expect(
      scoreWorkerFit(unboundedWorker, { webgpu: true }, undefined, oversizedAsset)
    ).toBeGreaterThan(0);
  });

  it('validates, trims, deduplicates, and caps dependsOn on JobSpec', () => {
    const valid = validateJobSpec({
      id: 'job-child',
      name: 'dependent-job',
      dependsOn: ['  job-a  ', 'job-b', 'job-a', '  job-c  '],
      tasks: [{ executor: 'builtin-demo', payload: {} }]
    });
    expect(valid.ok).toBe(true);
    if (valid.ok) {
      expect(valid.value.dependsOn).toEqual(['job-a', 'job-b', 'job-c']);
    }

    const maxDeps = Array.from({ length: 1024 }, (_, i) => `dep-${i}`);
    expect(
      validateJobSpec({
        name: 'deps-1024',
        dependsOn: maxDeps,
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(true);

    expect(
      validateJobSpec({
        name: 'deps-1025',
        dependsOn: [...maxDeps, 'dep-1024'],
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);

    expect(
      validateJobSpec({
        name: 'deps-not-array',
        dependsOn: 'job-a',
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);

    expect(
      validateJobSpec({
        name: 'deps-blank',
        dependsOn: ['job-a', '   '],
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);

    expect(
      validateJobSpec({
        id: 'self-job',
        name: 'deps-self',
        dependsOn: [' self-job '],
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);
  });

  it('supports whenIdle and mode on WorkerReloadResponse and worker.reload GridEvent', () => {
    const reloadRes: WorkerReloadResponse = {
      ok: true,
      workerId: 'w-1',
      reason: 'update',
      whenIdle: true,
      mode: 'hard',
      buildVersion: '0.1.0-abc',
      deliveredAt: 1000
    };
    const reloadEvent: GridEvent = {
      type: 'worker.reload',
      timestamp: 1000,
      data: {
        workerId: 'w-1',
        reason: 'update',
        whenIdle: true,
        mode: 'soft',
        buildVersion: '0.1.0-abc'
      }
    };

    expect(reloadRes.whenIdle).toBe(true);
    expect(reloadRes.mode).toBe('hard');
    expect(reloadEvent.type).toBe('worker.reload');
    if (reloadEvent.type === 'worker.reload') {
      expect(reloadEvent.data.whenIdle).toBe(true);
      expect(reloadEvent.data.mode).toBe('soft');
    }
  });
});
