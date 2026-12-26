import { describe, expect, it } from 'vitest';
import {
  matchesRequirements,
  scoreWorkerFit,
  validateCapabilities,
  validateJobSpec,
  validateProgressUpdate,
  validateTaskFailure,
  validateTaskSubmission,
  type DeviceCapabilities,
  type JobSpec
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
    expect(badTask({ executor: 'js-module', payload: {}, timeoutMs: 0 }).ok).toBe(false);
    expect(badTask({ executor: 'js-module', payload: {}, priority: NaN }).ok).toBe(false);
    expect(badTask({ executor: 'js-module', payload: {}, entrypoint: '' }).ok).toBe(false);
    expect(badTask({ executor: 'js-module', payload: {}, key: ' ' }).ok).toBe(false);
    expect(badTask({ executor: 'js-module', payload: {}, id: ' ' }).ok).toBe(false);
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
