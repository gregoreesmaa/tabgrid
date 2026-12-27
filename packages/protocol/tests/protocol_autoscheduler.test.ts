import { describe, expect, it } from 'vitest';
import {
  VALID_WORKLOAD_PROFILES,
  computeAssetCacheAffinityBonus,
  expandWorkloadProfile,
  isGpuTask,
  matchesRequirements,
  selectBestTaskVariant,
  validateCachedAssetHashes,
  validateCapabilities,
  validateJobSpec,
  validateSchedulingHints,
  validateTaskSpec,
  validateTaskVariant,
  validateTaskVariants,
  type AssetRef,
  type DeviceCapabilities,
  type ExecutionRecord,
  type GridEvent,
  type JobRecord,
  type JobResultEntry,
  type SchedulingHints,
  type TaskExecutor,
  type TaskRecord,
  type TaskSpec,
  type TaskVariant,
  type WorkerHeartbeatRequest,
  type WorkloadProfile
} from '../src/index.js';

const cudaCliWorker: DeviceCapabilities = {
  webgpu: false,
  shaderF16: false,
  maxBufferSize: 0,
  wasmSimd: true,
  cores: 24,
  memoryGb: 64,
  opfs: false,
  wakeLock: false,
  platform: 'windows',
  gpuVendor: 'nvidia',
  gpuRenderer: 'NVIDIA GeForce RTX 4080 SUPER',
  gpuGflops: 52_000,
  nativeGpuBackends: ['cuda'],
  mlFrameworks: ['pytorch', 'pytorch-cuda', 'onnxruntime'],
  commandExec: true,
  python: {
    path: 'C:\\Python312\\python.exe',
    version: '3.12.4',
    packages: { torch: '2.5.1+cu124' }
  },
  tags: ['node-cli', 'cuda', 'trusted-cmd']
};

const webgpuBrowserWorker: DeviceCapabilities = {
  webgpu: true,
  shaderF16: true,
  maxBufferSize: 2 * 1024 * 1024 * 1024,
  wasmSimd: true,
  cores: 12,
  memoryGb: 16,
  opfs: true,
  wakeLock: true,
  platform: 'macos',
  gpuVendor: 'apple',
  gpuRenderer: 'Apple M3 Pro',
  gpuGflops: 1150,
  tags: ['browser', 'desktop']
};

const cpuOnlyWasmWorker: DeviceCapabilities = {
  webgpu: false,
  shaderF16: false,
  maxBufferSize: 0,
  wasmSimd: true,
  cores: 8,
  memoryGb: 8,
  opfs: true,
  wakeLock: true,
  platform: 'linux',
  gpuVendor: '',
  gpuRenderer: '',
  tags: ['browser', 'cpu-only']
};

const lowEndMobileWorker: DeviceCapabilities = {
  webgpu: false,
  shaderF16: false,
  maxBufferSize: 0,
  wasmSimd: false,
  cores: 2,
  memoryGb: 1,
  maxAssetBytes: 32 * 1024 * 1024,
  opfs: false,
  wakeLock: false,
  platform: 'ios',
  gpuVendor: '',
  gpuRenderer: '',
  tags: ['mobile']
};

describe('expandWorkloadProfile', () => {
  it('expands all 8 workload profiles cleanly and defaults omitted profile to auto', () => {
    const allProfiles: WorkloadProfile[] = [
      'auto',
      'cpu-light',
      'cpu-heavy',
      'gpu-infer',
      'gpu-train',
      'onnx-web',
      'wasm-cpu',
      'python-ml'
    ];

    for (const profile of allProfiles) {
      expect(VALID_WORKLOAD_PROFILES.has(profile)).toBe(true);
      const expanded = expandWorkloadProfile(profile);
      expect(expanded.profile).toBe(profile);
      expect(expanded.preferredExecutors.length).toBeGreaterThan(0);
      expect(expanded.classWeights).toBeDefined();
    }

    expect(expandWorkloadProfile().profile).toBe('auto');
    expect(expandWorkloadProfile('auto').requirements).toEqual({});
    expect(expandWorkloadProfile('cpu-light').requirements).toEqual({});
    expect(expandWorkloadProfile('cpu-heavy').requirements).toMatchObject({
      minCores: 4,
      minMemoryGb: 4
    });
    expect(expandWorkloadProfile('gpu-infer').requirements).toEqual({
      webgpu: true
    });
    expect(expandWorkloadProfile('gpu-train').requirements).toMatchObject({
      requireNativeGpu: true,
      minCores: 4,
      minMemoryGb: 8
    });
    expect(expandWorkloadProfile('onnx-web').requirements).toEqual({
      webgpu: true,
      wasmSimd: true
    });
    expect(expandWorkloadProfile('wasm-cpu').requirements).toMatchObject({
      wasmSimd: true,
      minCores: 2
    });
    expect(expandWorkloadProfile('python-ml').requirements).toMatchObject({
      requireCommand: true,
      minMemoryGb: 4
    });
  });

  it('never overrides explicit user requirements including false and 0', () => {
    const expandedGpu = expandWorkloadProfile('gpu-infer', undefined, {
      webgpu: false,
      minMemoryGb: 0,
      tags: ['custom']
    });
    expect(expandedGpu.requirements.webgpu).toBe(false);
    expect(expandedGpu.requirements.minMemoryGb).toBe(0);
    expect(expandedGpu.requirements.tags).toEqual(['custom']);

    const expandedTrain = expandWorkloadProfile('gpu-train', undefined, {
      requireNativeGpu: false,
      minCores: 0,
      minMemoryGb: 0
    });
    expect(expandedTrain.requirements.requireNativeGpu).toBe(false);
    expect(expandedTrain.requirements.minCores).toBe(0);
    expect(expandedTrain.requirements.minMemoryGb).toBe(0);

    const expandedOnnx = expandWorkloadProfile('onnx-web', undefined, {
      wasmSimd: false,
      webgpu: false,
      minMemoryGb: 0
    });
    expect(expandedOnnx.requirements.wasmSimd).toBe(false);
    expect(expandedOnnx.requirements.webgpu).toBe(false);
    expect(expandedOnnx.requirements.minMemoryGb).toBe(0);
  });

  it('derives minAssetBudgetMb from assets unless explicitly overridden (including 0)', () => {
    const bigAssets: AssetRef[] = [
      { id: 'weights', url: '/assets/model.onnx', sizeBytes: 75 * 1024 * 1024 }
    ];

    const derived = expandWorkloadProfile('auto', bigAssets);
    expect(derived.requirements.minAssetBudgetMb).toBe(75);
    expect(matchesRequirements(lowEndMobileWorker, derived.requirements).ok).toBe(false);

    const zeroOverride = expandWorkloadProfile('auto', bigAssets, {
      minAssetBudgetMb: 0
    });
    expect(zeroOverride.requirements.minAssetBudgetMb).toBe(0);
  });

  it('allows native GPU workers under gpu-infer when requireNativeGpu is explicit', () => {
    const expanded = expandWorkloadProfile('gpu-infer', undefined, {
      requireNativeGpu: true
    });
    expect(expanded.requirements.requireNativeGpu).toBe(true);
    expect(expanded.requirements.webgpu).toBeUndefined();
    expect(matchesRequirements(cudaCliWorker, expanded.requirements).ok).toBe(true);
  });

  it('matches iOS Safari workers reporting memoryGb: 0 on gpu-infer and onnx-web when assets fit maxAssetBytes', () => {
    const iosSafariWorker: DeviceCapabilities = {
      webgpu: true,
      shaderF16: true,
      maxBufferSize: 256 * 1024 * 1024,
      wasmSimd: true,
      cores: 6,
      memoryGb: 0,
      maxAssetBytes: 32 * 1024 * 1024,
      opfs: true,
      wakeLock: false,
      platform: 'ios',
      gpuVendor: 'apple',
      gpuRenderer: 'Apple GPU',
      tags: ['browser', 'ios']
    };
    const smallAssets: AssetRef[] = [
      { id: 'weights', url: '/assets/small.onnx', sizeBytes: 16 * 1024 * 1024 }
    ];
    const largeAssets: AssetRef[] = [
      { id: 'weights', url: '/assets/large.onnx', sizeBytes: 64 * 1024 * 1024 }
    ];

    const gpuInferSmall = expandWorkloadProfile('gpu-infer', smallAssets);
    expect(gpuInferSmall.requirements.minMemoryGb).toBeUndefined();
    expect(
      matchesRequirements(iosSafariWorker, gpuInferSmall.requirements, undefined, smallAssets).ok
    ).toBe(true);

    const onnxWebSmall = expandWorkloadProfile('onnx-web', smallAssets);
    expect(onnxWebSmall.requirements.minMemoryGb).toBeUndefined();
    expect(
      matchesRequirements(iosSafariWorker, onnxWebSmall.requirements, undefined, smallAssets).ok
    ).toBe(true);

    const gpuInferLarge = expandWorkloadProfile('gpu-infer', largeAssets);
    expect(
      matchesRequirements(iosSafariWorker, gpuInferLarge.requirements, undefined, largeAssets).ok
    ).toBe(false);
  });
});

describe('computeAssetCacheAffinityBonus', () => {
  const modelSha = 'a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90';
  const tokenizerSha = 'ffeeddccbbaa99887766554433221100ffeeddccbbaa99887766554433221100';

  it('returns 0 when hashes or assets are missing or do not match', () => {
    expect(computeAssetCacheAffinityBonus(webgpuBrowserWorker)).toBe(0);
    expect(
      computeAssetCacheAffinityBonus(webgpuBrowserWorker, [
        { id: 'm', url: '/m.onnx', sha256: modelSha }
      ])
    ).toBe(0);
    expect(
      computeAssetCacheAffinityBonus(
        { ...webgpuBrowserWorker, cachedAssetHashes: ['00000000'] },
        [{ id: 'm', url: '/m.onnx', sha256: modelSha }]
      )
    ).toBe(0);
  });

  it('matches 8..64-char hex prefixes case-insensitively and ignores invalid/duplicate prefixes', () => {
    const bonusShort = computeAssetCacheAffinityBonus(
      {
        ...webgpuBrowserWorker,
        cachedAssetHashes: ['A1B2C3D4', 'a1b2c3d4e5f6', 'dead', 'not-hex!']
      },
      [{ id: 'm', url: '/m.onnx', sha256: modelSha }]
    );
    const bonusSingle = computeAssetCacheAffinityBonus(
      { ...webgpuBrowserWorker, cachedAssetHashes: ['a1b2c3d4'] },
      [{ id: 'm', url: '/m.onnx', sha256: modelSha }]
    );
    expect(bonusShort).toBeGreaterThan(0);
    expect(bonusShort).toBe(bonusSingle);
  });

  it('scales with asset size and caps total bonus at 120', () => {
    const smallBonus = computeAssetCacheAffinityBonus(
      { ...webgpuBrowserWorker, cachedAssetHashes: ['a1b2c3d4'] },
      [{ id: 'small', url: '/small.bin', sha256: modelSha, sizeBytes: 1024 }]
    );
    const largeBonus = computeAssetCacheAffinityBonus(
      { ...webgpuBrowserWorker, cachedAssetHashes: ['a1b2c3d4'] },
      [{ id: 'large', url: '/large.onnx', sha256: modelSha, sizeBytes: 256 * 1024 * 1024 }]
    );
    expect(largeBonus).toBeGreaterThan(smallBonus);
    expect(largeBonus).toBeLessThanOrEqual(120);

    const capped = computeAssetCacheAffinityBonus(
      {
        ...webgpuBrowserWorker,
        cachedAssetHashes: [modelSha, tokenizerSha]
      },
      [
        { id: 'a1', url: '/a1.bin', sha256: modelSha, sizeBytes: 512 * 1024 * 1024 },
        { id: 'a2', url: '/a2.bin', sha256: tokenizerSha, sizeBytes: 512 * 1024 * 1024 }
      ]
    );
    expect(capped).toBe(120);
  });
});

describe('selectBestTaskVariant & isGpuTask', () => {
  const multiBackendVariants: TaskVariant[] = [
    {
      id: 'cuda-python',
      executor: 'command',
      payload: { command: 'python', args: ['infer.py'] },
      requirements: { requireCommand: true, requireNativeGpu: true },
      speedMultiplier: 10
    },
    {
      id: 'webgpu',
      executor: 'webgpu-compute',
      payload: { wgsl: '@compute @workgroup_size(64) fn main() {}' },
      requirements: { webgpu: true },
      speedMultiplier: 4
    },
    {
      id: 'wasm-simd',
      executor: 'wasm-kernel',
      entrypoint: '/assets/infer.wasm',
      payload: { fn: 'run' },
      requirements: { wasmSimd: true },
      speedMultiplier: 1
    }
  ];

  it('routes multi-backend tasks across CUDA CLI, WebGPU browser, and WASM-SIMD CPU workers', () => {
    const task: TaskSpec = { variants: multiBackendVariants };

    const cudaPick = selectBestTaskVariant(cudaCliWorker, task);
    expect(cudaPick?.variant.id).toBe('cuda-python');
    expect(cudaPick?.score).toBeGreaterThan(0);

    const webgpuPick = selectBestTaskVariant(webgpuBrowserWorker, task);
    expect(webgpuPick?.variant.id).toBe('webgpu');

    const cpuPick = selectBestTaskVariant(cpuOnlyWasmWorker, task);
    expect(cpuPick?.variant.id).toBe('wasm-simd');

    const mobilePick = selectBestTaskVariant(lowEndMobileWorker, task);
    expect(mobilePick).toBeNull();
  });

  it('prefers variants with cached asset affinity when otherwise tied', () => {
    const shaA = '1111111122222222333333334444444455555555666666667777777788888888';
    const shaB = '99999999aaaaaaaabbbbbbbbccccccccddddddddeeeeeeeeffffffff00000000';
    const workerWithBCached: DeviceCapabilities = {
      ...webgpuBrowserWorker,
      cachedAssetHashes: [shaB.slice(0, 12)]
    };

    const pick = selectBestTaskVariant(workerWithBCached, {
      variants: [
        {
          id: 'model-a',
          executor: 'onnx-runtime',
          payload: { model: 'a' },
          assets: [{ id: 'a', url: '/a.onnx', sha256: shaA, sizeBytes: 40 * 1024 * 1024 }],
          speedMultiplier: 1
        },
        {
          id: 'model-b',
          executor: 'onnx-runtime',
          payload: { model: 'b' },
          assets: [{ id: 'b', url: '/b.onnx', sha256: shaB, sizeBytes: 40 * 1024 * 1024 }],
          speedMultiplier: 1
        }
      ]
    });

    expect(pick?.variant.id).toBe('model-b');
  });

  it('inherits jobDefaultVariants, jobDefaultRequirements, and jobDefaultScheduling', () => {
    const jobDefaults: TaskVariant[] = [
      {
        id: 'gpu',
        executor: 'webgpu-compute',
        payload: {},
        speedMultiplier: 3
      },
      {
        id: 'cpu',
        executor: 'js-module',
        payload: {},
        speedMultiplier: 1
      }
    ];

    const pick = selectBestTaskVariant(
      cpuOnlyWasmWorker,
      { key: 'shard-0' },
      undefined,
      jobDefaults,
      { minCores: 4 },
      { profile: 'cpu-light' }
    );

    expect(pick?.variant.id).toBe('cpu');
    expect(pick?.expandedRequirements.minCores).toBe(4);
  });

  it('respects allowFallback: false with preferredExecutors', () => {
    const pick = selectBestTaskVariant(
      cpuOnlyWasmWorker,
      {
        variants: multiBackendVariants,
        scheduling: {
          preferredExecutors: ['webgpu-compute'],
          allowFallback: false
        }
      }
    );
    expect(pick).toBeNull();
  });

  it('updates isGpuTask for gpu-infer and gpu-train profiles unless explicitly disabled', () => {
    expect(
      isGpuTask({ executor: 'js-module', scheduling: { profile: 'gpu-infer' } })
    ).toBe(true);
    expect(
      isGpuTask({ executor: 'command', scheduling: { profile: 'gpu-train' } })
    ).toBe(true);
    expect(
      isGpuTask({
        executor: 'js-module',
        scheduling: { profile: 'gpu-infer' },
        requirements: { webgpu: false }
      })
    ).toBe(false);
    expect(
      isGpuTask({
        executor: 'command',
        scheduling: { profile: 'gpu-train' },
        requirements: { requireNativeGpu: false }
      })
    ).toBe(false);
    expect(
      isGpuTask({
        executor: 'command',
        scheduling: { profile: 'gpu-train' },
        requirements: { webgpu: false }
      })
    ).toBe(true);
    expect(
      isGpuTask({ executor: 'js-module', scheduling: { profile: 'cpu-heavy' } })
    ).toBe(false);
  });

  it('rejects requireCommand: false on command variants and webgpu: false on webgpu-compute variants', () => {
    const cmdBlocked = selectBestTaskVariant(cpuOnlyWasmWorker, {
      variants: [
        {
          id: 'cmd-override',
          executor: 'command',
          payload: { command: 'python3', args: ['run.py'] },
          requirements: { requireCommand: false }
        }
      ]
    });
    expect(cmdBlocked).toBeNull();

    const cmdAllowedOnNonExec = selectBestTaskVariant(webgpuBrowserWorker, {
      variants: [
        {
          id: 'cmd-override',
          executor: 'command',
          payload: { command: 'echo', args: ['hi'] }
        }
      ],
      requirements: { requireCommand: false }
    });
    expect(cmdAllowedOnNonExec).toBeNull();

    const webgpuBlocked = selectBestTaskVariant(cpuOnlyWasmWorker, {
      variants: [
        {
          id: 'wg-override',
          executor: 'webgpu-compute',
          payload: {},
          requirements: { webgpu: false }
        }
      ]
    });
    expect(webgpuBlocked).toBeNull();
  });

  it('applies profile preferredExecutors and classWeights and guards non-finite cacheAffinityWeight', () => {
    const pick = selectBestTaskVariant(webgpuBrowserWorker, {
      scheduling: { profile: 'gpu-infer' },
      variants: [
        {
          id: 'onnx-secondary',
          executor: 'onnx-runtime',
          payload: {}
        },
        {
          id: 'wg-primary',
          executor: 'webgpu-compute',
          payload: {}
        }
      ]
    });
    expect(pick?.variant.id).toBe('wg-primary');

    // Profile onnx-web prefers onnx-runtime (preferredExecutors[0]) over webgpu-compute
    const onnxWebPick = selectBestTaskVariant(webgpuBrowserWorker, {
      scheduling: { profile: 'onnx-web' },
      variants: [
        { id: 'wg', executor: 'webgpu-compute', payload: {} },
        { id: 'onnx', executor: 'onnx-runtime', payload: {} }
      ]
    });
    expect(onnxWebPick?.variant.id).toBe('onnx');

    // Profile cpu-light prefers js-module (preferredExecutors[0], browserCpu: 1.25) over wasm-kernel
    const cpuLightPick = selectBestTaskVariant(webgpuBrowserWorker, {
      scheduling: { profile: 'cpu-light' },
      variants: [
        { id: 'wasm', executor: 'wasm-kernel', payload: {} },
        { id: 'js', executor: 'js-module', payload: {} }
      ]
    });
    expect(cpuLightPick?.variant.id).toBe('js');

    // Explicit scheduling.classWeights merges over expanded.classWeights
    const overriddenPick = selectBestTaskVariant(webgpuBrowserWorker, {
      scheduling: {
        profile: 'cpu-light',
        classWeights: { wasmSimd: 3.0, browserCpu: 0.1 }
      },
      variants: [
        { id: 'wasm', executor: 'wasm-kernel', payload: {} },
        { id: 'js', executor: 'js-module', payload: {} }
      ]
    });
    expect(overriddenPick?.variant.id).toBe('wasm');

    // Explicit cacheAffinityWeight: Infinity (bypassing validation) must not produce 0 * Infinity = NaN
    const infWeightPick = selectBestTaskVariant(webgpuBrowserWorker, {
      scheduling: { cacheAffinityWeight: Number.POSITIVE_INFINITY },
      variants: [{ id: 'js', executor: 'js-module', payload: {} }]
    });
    expect(infWeightPick).not.toBeNull();
    expect(Number.isFinite(infWeightPick!.score)).toBe(true);
  });
});

describe('auto-scheduler validation & protocol types', () => {
  it('validates, lowercases, deduplicates, and caps cachedAssetHashes at 64 entries', () => {
    const res = validateCachedAssetHashes([
      '  AABBCCDD  ',
      'aabbccdd',
      '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
    ]);
    expect(res).toEqual({
      ok: true,
      value: [
        'aabbccdd',
        '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
      ]
    });

    const max64 = Array.from({ length: 64 }, (_, i) =>
      i.toString(16).padStart(8, '0')
    );
    expect(validateCachedAssetHashes(max64).ok).toBe(true);
    expect(validateCachedAssetHashes([...max64, 'ffffffff']).ok).toBe(false);

    expect(validateCachedAssetHashes('aabbccdd').ok).toBe(false);
    expect(validateCachedAssetHashes([123]).ok).toBe(false);
    expect(validateCachedAssetHashes(['abc123']).ok).toBe(false); // < 8 chars
    expect(validateCachedAssetHashes(['g'.repeat(8)]).ok).toBe(false); // non-hex
    expect(validateCachedAssetHashes(['a'.repeat(65)]).ok).toBe(false); // > 64 chars

    const capsRes = validateCapabilities({
      ...webgpuBrowserWorker,
      cachedAssetHashes: ['  DEADBEEF  ', 'deadbeef']
    });
    expect(capsRes.ok).toBe(true);
    if (capsRes.ok) {
      expect(capsRes.value.cachedAssetHashes).toEqual(['deadbeef']);
    }
    expect(
      validateCapabilities({
        ...webgpuBrowserWorker,
        cachedAssetHashes: ['bad']
      }).ok
    ).toBe(false);
  });

  it('strictly validates SchedulingHints allowlist and field types', () => {
    const valid: SchedulingHints = {
      profile: 'gpu-infer',
      preferNative: true,
      preferGpu: true,
      preferCachedAssets: true,
      cacheAffinityWeight: 1.5,
      classWeights: {
        nativeGpu: 1.5,
        webgpu: 1.2,
        npu: 1.0,
        wasmSimd: 0.6,
        nativeCpu: 0.5,
        browserCpu: 0.3
      },
      preferredTags: ['fast', 'FAST'],
      avoidTags: ['low-power'],
      preferredPlatforms: ['MacOS', 'linux'],
      preferredExecutors: ['webgpu-compute', 'onnx-runtime'],
      allowFallback: true,
      allowStragglerHold: false,
      maxHoldMs: 5_000,
      estimatedDurationMs: 2500,
      estimatedMemoryMb: 1024
    };

    const res = validateSchedulingHints(valid);
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.value.preferredTags).toEqual(['fast']);
      expect(res.value.preferredPlatforms).toEqual(['macos', 'linux']);
      expect(res.value.allowStragglerHold).toBe(false);
      expect(res.value.maxHoldMs).toBe(5_000);
    }

    const unknownRes = validateSchedulingHints({ profile: 'auto', bogusKey: 1 });
    expect(unknownRes.ok).toBe(false);
    if (!unknownRes.ok) {
      expect(unknownRes.error).toContain('bogusKey');
      expect(unknownRes.error).toContain('profile');
    }

    expect(validateSchedulingHints({ profile: 'unknown-profile' }).ok).toBe(false);
    expect(validateSchedulingHints({ cacheAffinityWeight: -1 }).ok).toBe(false);
    expect(validateSchedulingHints({ cacheAffinityWeight: 1001 }).ok).toBe(false);
    expect(validateSchedulingHints({ classWeights: { invalidClass: 1 } }).ok).toBe(false);
    expect(validateSchedulingHints({ classWeights: { webgpu: -0.5 } }).ok).toBe(false);
    expect(validateSchedulingHints({ classWeights: { webgpu: 1001 } }).ok).toBe(false);
    expect(validateSchedulingHints({ preferredExecutors: ['bad-exec'] }).ok).toBe(false);
    expect(validateSchedulingHints({ allowStragglerHold: 'yes' }).ok).toBe(false);
    expect(validateSchedulingHints({ maxHoldMs: -1 }).ok).toBe(false);
    expect(validateSchedulingHints({ maxHoldMs: 3_600_001 }).ok).toBe(false);
    expect(validateSchedulingHints({ maxHoldMs: Number.NaN }).ok).toBe(false);
    expect(validateSchedulingHints({ maxHoldMs: 0 }).ok).toBe(true);
    expect(validateSchedulingHints({ maxHoldMs: 3_600_000 }).ok).toBe(true);
  });

  it('validates TaskVariant unknown keys, upper bounds, and TaskVariants (1..16 unique IDs)', () => {
    expect(
      validateTaskVariant({
        id: '  gpu-fast  ',
        executor: 'webgpu-compute',
        speedMultiplier: 3.5
      }).ok
    ).toBe(true);

    expect(
      validateTaskVariant({
        id: 'unknown-key',
        executor: 'js-module',
        bogusField: 123
      }).ok
    ).toBe(false);

    expect(
      validateTaskVariant({
        id: 'cmd-no-payload',
        executor: 'command'
      }).ok
    ).toBe(false);

    expect(
      validateTaskVariant({
        id: 'bad-mult',
        executor: 'js-module',
        speedMultiplier: 0
      }).ok
    ).toBe(false);

    expect(
      validateTaskVariant({
        id: 'over-mult',
        executor: 'js-module',
        speedMultiplier: 1001
      }).ok
    ).toBe(false);

    expect(validateTaskVariants([]).ok).toBe(false);

    const sixteen = Array.from({ length: 16 }, (_, i) => ({
      id: `v-${i}`,
      executor: 'js-module' as const
    }));
    expect(validateTaskVariants(sixteen).ok).toBe(true);

    expect(
      validateTaskVariants([...sixteen, { id: 'v-16', executor: 'js-module' }]).ok
    ).toBe(false);

    expect(
      validateTaskVariants([
        { id: 'dup', executor: 'js-module' },
        { id: ' dup ', executor: 'wasm-kernel' }
      ]).ok
    ).toBe(false);
  });

  it('synthesizes fallback executor and payload in validateTaskSpec when variants is non-empty', () => {
    const res = validateTaskSpec({
      key: 'shard-0',
      scheduling: { profile: 'gpu-infer' },
      variants: [
        {
          id: 'webgpu',
          executor: 'webgpu-compute',
          payload: { workgroupSize: 64 }
        },
        {
          id: 'wasm',
          executor: 'wasm-kernel'
        }
      ]
    });
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.value.executor).toBe('webgpu-compute');
      expect(res.value.payload).toEqual({ workgroupSize: 64 });
      expect(res.value.variants).toHaveLength(2);
      expect(res.value.scheduling?.profile).toBe('gpu-infer');
    }

    const noPayloadVariant = validateTaskSpec({
      variants: [{ id: 'wasm', executor: 'wasm-kernel' }]
    });
    expect(noPayloadVariant.ok).toBe(true);
    if (noPayloadVariant.ok) {
      expect(noPayloadVariant.value.executor).toBe('wasm-kernel');
      expect(noPayloadVariant.value.payload).toEqual({});
    }

    expect(validateTaskSpec({ key: 'missing-all' }).ok).toBe(false);
    expect(validateTaskSpec({ variants: [] }).ok).toBe(false);
  });

  it('wires defaultScheduling and defaultVariants into validateJobSpec and supports extended types', () => {
    const jobRes = validateJobSpec({
      name: 'auto-scheduled-job',
      defaultScheduling: {
        profile: 'onnx-web',
        preferCachedAssets: true
      },
      defaultVariants: [
        {
          id: 'onnx',
          executor: 'onnx-runtime',
          payload: { ep: 'webgpu' },
          speedMultiplier: 4
        },
        {
          id: 'wasm',
          executor: 'wasm-kernel',
          speedMultiplier: 1
        }
      ],
      tasks: [
        {
          variants: [{ id: 'custom', executor: 'js-module' }]
        }
      ]
    });
    expect(jobRes.ok).toBe(true);
    if (jobRes.ok) {
      expect(jobRes.value.defaultScheduling?.profile).toBe('onnx-web');
      expect(jobRes.value.defaultVariants).toHaveLength(2);
      expect(jobRes.value.tasks[0]?.executor).toBe('js-module');
      expect(jobRes.value.tasks[0]?.payload).toEqual({});
    }

    expect(
      validateJobSpec({
        name: 'bad-default-sched',
        defaultScheduling: { badField: true },
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);

    expect(
      validateJobSpec({
        name: 'bad-default-variants',
        defaultVariants: [],
        tasks: [{ executor: 'builtin-demo', payload: {} }]
      }).ok
    ).toBe(false);

    const inheritedJob = validateJobSpec({
      name: 'inherit-default-variants',
      defaultVariants: [
        { id: 'v1', executor: 'js-module', payload: { mode: 'fast' } }
      ],
      tasks: [
        { key: 'shard-0' },
        { key: 'shard-1', payload: { shard: 1 } }
      ]
    });
    expect(inheritedJob.ok).toBe(true);
    if (inheritedJob.ok) {
      expect(inheritedJob.value.tasks[0]?.executor).toBeUndefined();
      expect(inheritedJob.value.tasks[0]?.payload).toBeUndefined();
      expect(inheritedJob.value.tasks[1]?.payload).toEqual({ shard: 1 });
    }

    expect(
      validateJobSpec({
        name: 'missing-without-default-variants',
        tasks: [{ key: 'shard-0' }]
      }).ok
    ).toBe(false);

    const execKind: TaskExecutor = 'onnx-runtime';
    const taskRecord: TaskRecord = {
      id: 't1',
      jobId: 'j1',
      key: 'k1',
      executor: execKind,
      payload: {},
      assets: [],
      scheduling: { profile: 'onnx-web' },
      variants: [{ id: 'v1', executor: execKind }],
      selectedVariantId: 'v1',
      status: 'leased',
      priority: 0,
      attempts: 1,
      maxAttempts: 3,
      timeoutMs: 30_000,
      progress: 0,
      createdAt: 1,
      updatedAt: 1
    };
    const jobRecord: JobRecord = {
      id: 'j1',
      name: 'job',
      defaultScheduling: { profile: 'auto' },
      defaultVariants: [{ id: 'v1', executor: execKind }],
      status: 'running',
      priority: 0,
      totalTasks: 1,
      pendingTasks: 0,
      leasedTasks: 1,
      completedTasks: 0,
      failedTasks: 0,
      cancelledTasks: 0,
      createdAt: 1,
      updatedAt: 1
    };
    const resultEntry: JobResultEntry = {
      taskId: 't1',
      key: 'k1',
      status: 'completed',
      executor: execKind,
      selectedVariantId: 'v1'
    };
    const executionRecord: ExecutionRecord = {
      id: 1,
      taskId: 't1',
      jobId: 'j1',
      taskKey: 'k1',
      executor: execKind,
      selectedVariantId: 'v1',
      workerId: 'w1',
      workerName: 'worker-1',
      platform: 'macos',
      gpuRenderer: 'Apple M3 Pro',
      status: 'completed',
      attempt: 1,
      startedAt: 1,
      finishedAt: 2,
      durationMs: 1
    };
    const leasedEvent: GridEvent = {
      type: 'task.leased',
      timestamp: 1,
      data: {
        taskId: 't1',
        jobId: 'j1',
        workerId: 'w1',
        leaseExpiresAt: 60_000,
        selectedVariantId: 'v1'
      }
    };
    const hb: WorkerHeartbeatRequest = {
      cachedAssetHashes: ['deadbeef'],
      leaseToken: 'tok',
      progress: 0.5
    };

    expect(taskRecord.selectedVariantId).toBe('v1');
    expect(jobRecord.defaultVariants).toHaveLength(1);
    expect(resultEntry.selectedVariantId).toBe('v1');
    expect(executionRecord.selectedVariantId).toBe('v1');
    expect(leasedEvent.type).toBe('task.leased');
    expect(hb.cachedAssetHashes).toEqual(['deadbeef']);
  });

  it('validates command payload verifyOutputs, requestedBackend, args caps, and timeoutMs upper bound', () => {
    expect(
      validateTaskSpec({
        executor: 'command',
        payload: {
          command: 'python',
          args: ['train.py', '--epochs', '1'],
          verifyOutputs: ['out/metrics.json', 'out/model.onnx'],
          requestedBackend: 'cuda',
          timeoutMs: 86_400_000
        }
      }).ok
    ).toBe(true);

    expect(
      validateTaskSpec({
        executor: 'command',
        payload: { command: 'python', verifyOutputs: 'out/metrics.json' }
      }).ok
    ).toBe(false);
    expect(
      validateTaskSpec({
        executor: 'command',
        payload: { command: 'python', verifyOutputs: [''] }
      }).ok
    ).toBe(false);
    expect(
      validateTaskSpec({
        executor: 'command',
        payload: {
          command: 'python',
          verifyOutputs: Array.from({ length: 65 }, (_, i) => `out-${i}.json`)
        }
      }).ok
    ).toBe(false);
    expect(
      validateTaskSpec({
        executor: 'command',
        payload: { command: 'python', requestedBackend: '   ' }
      }).ok
    ).toBe(false);
    expect(
      validateTaskSpec({
        executor: 'command',
        payload: {
          command: 'python',
          args: Array.from({ length: 513 }, (_, i) => `--a${i}`)
        }
      }).ok
    ).toBe(false);
    expect(
      validateTaskSpec({
        executor: 'command',
        payload: { command: 'python', args: ['x'.repeat(32_769)] }
      }).ok
    ).toBe(false);
    expect(
      validateTaskSpec({
        executor: 'command',
        payload: { command: 'python', timeoutMs: 86_400_001 }
      }).ok
    ).toBe(false);
  });
});
