import type {
  AssetRef,
  ComputeClassWeights,
  DeviceCapabilities,
  ExecutorKind,
  ExpandedWorkloadProfile,
  RequirementMatchResult,
  SchedulingHints,
  TaskRequirements,
  TaskVariant,
  WorkloadProfile
} from './types.js';

const HEX_HASH_PREFIX_RE = /^[0-9a-f]{8,64}$/i;
const MAX_CACHE_AFFINITY_BONUS = 120;

const GPU_REQUIREMENT_TAGS = new Set([
  'cuda',
  'local-gpu',
  'nvidia',
  'gpu',
  'rocm',
  'directml',
  'vulkan',
  'mps',
  'mlx',
  'metal'
]);

const CLOUD_BURST_OPT_IN_TAGS = new Set([
  'cloud',
  'cloud-gpu',
  'cloud-bridge',
  'colab',
  'colab-h100',
  'colab-a100',
  'colab-l4',
  'colab-t4',
  'kaggle',
  'kaggle-t4',
  'kaggle-2xt4',
  'modal',
  'modal-l4',
  'modal-a10g',
  'modal-a100',
  'modal-h100'
]);

const SOFTWARE_GPU_RENDERER_RE =
  /swiftshader|llvmpipe|softpipe|lavapipe|microsoft basic render/i;

/**
 * Returns true when a GPU renderer string identifies a software rasterizer
 * rather than physical GPU hardware.
 */
export function isSoftwareGpuRenderer(gpuRenderer?: string): boolean {
  return typeof gpuRenderer === 'string' && SOFTWARE_GPU_RENDERER_RE.test(gpuRenderer);
}

function normalizeTag(tag: string): string {
  return tag.trim().toLowerCase();
}

/**
 * Returns true when a task targets a GPU executor, declares GPU-specific
 * requirements or tags (case-insensitive), or uses a GPU workload profile
 * (`gpu-infer` / `gpu-train`) unless explicitly disabled in requirements.
 */
export function isGpuTask(task: {
  executor?: ExecutorKind;
  requirements?: TaskRequirements;
  scheduling?: SchedulingHints;
}): boolean {
  if (task.executor === 'webgpu-compute') {
    return true;
  }
  const req = task.requirements;
  if (req) {
    if (
      req.webgpu === true ||
      req.shaderF16 === true ||
      req.requireNativeGpu === true ||
      req.gpuExclusive === true
    ) {
      return true;
    }
    if (req.tags && req.tags.length > 0) {
      for (const tag of req.tags) {
        if (GPU_REQUIREMENT_TAGS.has(normalizeTag(tag))) {
          return true;
        }
      }
    }
  }
  const profile = task.scheduling?.profile;
  if (profile === 'gpu-infer') {
    return req?.webgpu !== false;
  }
  if (profile === 'gpu-train') {
    return req?.requireNativeGpu !== false;
  }
  return false;
}

/**
 * Checks whether a worker's device capabilities satisfy optional task requirements
 * and optional declared task asset sizes (against `caps.maxAssetBytes`).
 * Tag comparisons are trimmed and case-insensitive.
 */
export function matchesRequirements(
  caps: DeviceCapabilities,
  req?: TaskRequirements,
  workerTagsSet?: ReadonlySet<string>,
  assets?: readonly AssetRef[]
): RequirementMatchResult {
  const reasons: string[] = [];

  if (caps.maxAssetBytes !== undefined && assets && assets.length > 0) {
    let declaredTotalBytes = 0;
    const maxTaskAssetBytes = caps.maxAssetBytes * 2;
    for (const asset of assets) {
      if (typeof asset.sizeBytes === 'number' && Number.isFinite(asset.sizeBytes)) {
        if (asset.sizeBytes > caps.maxAssetBytes) {
          reasons.push(
            `Asset "${asset.id}" (${asset.sizeBytes} bytes) exceeds worker maxAssetBytes (${caps.maxAssetBytes} bytes)`
          );
        }
        declaredTotalBytes += asset.sizeBytes;
      }
    }
    if (declaredTotalBytes > maxTaskAssetBytes) {
      reasons.push(
        `Task declared assets (${declaredTotalBytes} bytes) exceed worker cumulative asset budget (${maxTaskAssetBytes} bytes)`
      );
    }
  }

  const workerTags = workerTagsSet ?? new Set(caps.tags.map(normalizeTag));
  const isCloudWorker =
    caps.cloudBridge === true ||
    workerTags.has('cloud-bridge') ||
    workerTags.has('cloud-gpu');

  if (isCloudWorker) {
    if (req?.allowCloudBurst === false) {
      reasons.push(
        'Cloud bridge worker rejected because requirements.allowCloudBurst is false'
      );
    } else {
      const normalizedProvider = caps.cloudProvider
        ? normalizeTag(caps.cloudProvider)
        : '';
      const hasCloudTag = Boolean(
        req?.tags?.some((t) => {
          const n = normalizeTag(t);
          if (n.length === 0) return false;
          return (
            CLOUD_BURST_OPT_IN_TAGS.has(n) ||
            (normalizedProvider.length > 0 && n === normalizedProvider)
          );
        })
      );
      if (req?.allowCloudBurst !== true && !hasCloudTag) {
        reasons.push(
          'Cloud bridge worker requires explicit opt-in (requirements.allowCloudBurst: true or a cloud provider tag)'
        );
      }
    }
  }

  if (!req) {
    return { ok: reasons.length === 0, reasons };
  }

  if (req.webgpu === true) {
    if (!caps.webgpu) {
      reasons.push('Requires WebGPU support');
    } else if (
      req.allowSoftwareWebGpu !== true &&
      isSoftwareGpuRenderer(caps.gpuRenderer)
    ) {
      reasons.push(
        `Requires hardware WebGPU (software renderer "${caps.gpuRenderer}" is rejected unless allowSoftwareWebGpu is true)`
      );
    }
  }
  if (req.shaderF16 === true && !caps.shaderF16) {
    reasons.push('Requires WebGPU shader-f16 support');
  }
  if (req.wasmSimd === true && !caps.wasmSimd) {
    reasons.push('Requires WebAssembly SIMD support');
  }
  if (req.npu === true && !caps.npu) {
    reasons.push('Requires WebNN NPU support');
  }
  if (req.requireCommand === true && caps.commandExec !== true) {
    reasons.push('Requires trusted command execution support');
  }
  if (req.requireNativeGpu === true && (caps.nativeGpuBackends?.length ?? 0) === 0) {
    reasons.push('Requires native GPU backend support');
  }
  if (req.minCores !== undefined && caps.cores < req.minCores) {
    reasons.push(`Requires at least ${req.minCores} CPU cores (has ${caps.cores})`);
  }
  if (req.minMemoryGb !== undefined && caps.memoryGb < req.minMemoryGb) {
    reasons.push(
      `Requires at least ${req.minMemoryGb} GiB memory (has ${caps.memoryGb})`
    );
  }
  if (req.minBufferBytes !== undefined && caps.maxBufferSize < req.minBufferBytes) {
    reasons.push(
      `Requires max buffer size >= ${req.minBufferBytes} bytes (has ${caps.maxBufferSize})`
    );
  }
  if (req.minDiskBytes !== undefined && (caps.diskAvailableBytes ?? 0) < req.minDiskBytes) {
    reasons.push(
      `Requires available disk >= ${req.minDiskBytes} bytes (has ${caps.diskAvailableBytes ?? 0})`
    );
  }
  if (req.minCpuGflops !== undefined && (caps.cpuGflops ?? 0) < req.minCpuGflops) {
    reasons.push(
      `Requires CPU >= ${req.minCpuGflops} GFLOPS (has ${caps.cpuGflops ?? 0})`
    );
  }
  if (req.minGpuGflops !== undefined && (caps.gpuGflops ?? 0) < req.minGpuGflops) {
    reasons.push(
      `Requires GPU >= ${req.minGpuGflops} GFLOPS (has ${caps.gpuGflops ?? 0})`
    );
  }
  if (
    req.minAssetBudgetMb !== undefined &&
    caps.maxAssetBytes !== undefined &&
    caps.maxAssetBytes < req.minAssetBudgetMb * 1024 * 1024
  ) {
    reasons.push(
      `Requires asset budget >= ${req.minAssetBudgetMb} MB (worker maxAssetBytes is ${caps.maxAssetBytes} bytes)`
    );
  }

  if (req.tags && req.tags.length > 0) {
    for (const requiredTag of req.tags) {
      const normalized = normalizeTag(requiredTag);
      if (normalized.length > 0 && !workerTags.has(normalized)) {
        reasons.push(`Missing required tag "${requiredTag}"`);
      }
    }
  }

  return { ok: reasons.length === 0, reasons };
}

/**
 * Scores how well a worker fits a task's requirements and optional declared assets.
 *
 * Returns `-1` when the worker does not satisfy `req` or `assets` byte budgets.
 * Otherwise returns a positive numeric score where higher is better:
 * - Rewards CPU core count, memory, and WebAssembly SIMD headroom.
 * - Strongly rewards WebGPU, shader-f16, buffer headroom, and GPU GFLOPS when requested.
 * - Rewards CPU GFLOPS, NPU support, and available disk space when relevant.
 * - Applies a mild scarcity penalty to GPU-capable workers for tasks that do not
 *   request WebGPU/shader-f16/buffer/GPU-GFLOPS so scarce GPU tabs stay free when CPU tabs suffice.
 * - Adds small bonuses for OPFS caching and Wake Lock stability.
 * - Rewards unique normalized tag alignment.
 */
export function scoreWorkerFit(
  caps: DeviceCapabilities,
  req?: TaskRequirements,
  workerTagsSet?: ReadonlySet<string>,
  assets?: readonly AssetRef[]
): number {
  if (!matchesRequirements(caps, req, workerTagsSet, assets).ok) {
    return -1;
  }

  const needsGpu = Boolean(
    req?.webgpu ||
      req?.shaderF16 ||
      req?.requireNativeGpu ||
      req?.gpuExclusive ||
      (req?.minBufferBytes ?? 0) > 0 ||
      (req?.minGpuGflops ?? 0) > 0
  );
  let score = 100;

  // General compute headroom (capped softly so outliers remain comparable).
  score += Math.min(Math.max(caps.cores, 0), 64) * 2;
  score += Math.min(Math.max(caps.memoryGb, 0), 128) * 1.5;

  if (caps.wasmSimd) {
    score += req?.wasmSimd ? 25 : 8;
  }

  if (needsGpu) {
    if (caps.webgpu) {
      score += 60;
    }
    if (caps.shaderF16) {
      score += req?.shaderF16 ? 40 : 15;
    }
    if (caps.maxBufferSize > 0) {
      // Logarithmic headroom bonus in MiB so 256 MiB vs 2 GiB is meaningfully ranked.
      const mib = caps.maxBufferSize / (1024 * 1024);
      score += Math.min(Math.log2(Math.max(mib, 1)) * 3, 40);
    }
    if ((caps.gpuGflops ?? 0) > 0) {
      score += Math.min(Math.log2((caps.gpuGflops as number) + 1) * 3, 40);
    }
  } else {
    // Prefer non-GPU workers slightly for CPU-only tasks to preserve scarce GPUs.
    if (caps.webgpu) {
      score -= 10;
    }
    if (caps.shaderF16) {
      score -= 5;
    }
  }

  if (((req?.minCpuGflops ?? 0) > 0 || !needsGpu) && (caps.cpuGflops ?? 0) > 0) {
    score += Math.min(Math.log2((caps.cpuGflops as number) + 1) * 3, 30);
  }

  if (req?.npu === true && caps.npu) {
    score += 40;
  }

  if (req?.requireCommand === true && caps.commandExec === true) {
    score += 25;
  }

  if (req?.requireNativeGpu === true && (caps.nativeGpuBackends?.length ?? 0) > 0) {
    score += 25;
  }

  if ((req?.minDiskBytes ?? 0) > 0 && (caps.diskAvailableBytes ?? 0) > 0) {
    const mib = (caps.diskAvailableBytes as number) / (1024 * 1024);
    score += Math.min(Math.log2(mib + 1) * 2, 25);
  }

  // Reliability and asset caching bonuses.
  if (caps.opfs) {
    score += 6;
  }
  if (caps.wakeLock) {
    score += 4;
  }

  // Reward unique non-empty normalized tag alignment.
  if (req?.tags && req.tags.length > 0) {
    const uniqueTags = new Set<string>();
    for (const tag of req.tags) {
      const normalized = normalizeTag(tag);
      if (normalized.length > 0) {
        uniqueTags.add(normalized);
      }
    }
    score += uniqueTags.size * 10;
  }

  return Math.round(score * 100) / 100;
}

interface ProfileExpansionSpec {
  requirements: TaskRequirements;
  preferredExecutors: ExecutorKind[];
  classWeights: ComputeClassWeights;
  preferNative: boolean;
  preferGpu: boolean;
}

const PROFILE_EXPANSIONS: Record<WorkloadProfile, ProfileExpansionSpec> = {
  auto: {
    requirements: {},
    preferredExecutors: [
      'webgpu-compute',
      'onnx-runtime',
      'wasm-kernel',
      'js-module',
      'command',
      'builtin-demo'
    ],
    classWeights: {
      nativeGpu: 1,
      webgpu: 1,
      npu: 1,
      wasmSimd: 1,
      nativeCpu: 1,
      browserCpu: 1
    },
    preferNative: false,
    preferGpu: false
  },
  'cpu-light': {
    requirements: {},
    preferredExecutors: ['js-module', 'wasm-kernel', 'builtin-demo', 'command'],
    classWeights: {
      browserCpu: 1.25,
      wasmSimd: 1.15,
      nativeCpu: 1.0,
      npu: 0.9,
      webgpu: 0.75,
      nativeGpu: 0.6
    },
    preferNative: false,
    preferGpu: false
  },
  'cpu-heavy': {
    requirements: {
      minCores: 4,
      minMemoryGb: 4
    },
    preferredExecutors: ['command', 'wasm-kernel', 'js-module', 'builtin-demo'],
    classWeights: {
      nativeCpu: 1.35,
      wasmSimd: 1.15,
      browserCpu: 0.9,
      npu: 0.85,
      webgpu: 0.8,
      nativeGpu: 0.75
    },
    preferNative: true,
    preferGpu: false
  },
  'gpu-infer': {
    requirements: {
      webgpu: true
    },
    preferredExecutors: ['webgpu-compute', 'onnx-runtime', 'command', 'js-module'],
    classWeights: {
      webgpu: 1.4,
      nativeGpu: 1.45,
      npu: 1.2,
      wasmSimd: 0.7,
      nativeCpu: 0.5,
      browserCpu: 0.4
    },
    preferNative: false,
    preferGpu: true
  },
  'gpu-train': {
    requirements: {
      requireNativeGpu: true,
      minCores: 4,
      minMemoryGb: 8
    },
    preferredExecutors: ['command', 'onnx-runtime', 'webgpu-compute'],
    classWeights: {
      nativeGpu: 1.6,
      webgpu: 0.7,
      npu: 0.5,
      nativeCpu: 0.4,
      wasmSimd: 0.2,
      browserCpu: 0.1
    },
    preferNative: true,
    preferGpu: true
  },
  'onnx-web': {
    requirements: {
      webgpu: true,
      wasmSimd: true
    },
    preferredExecutors: ['onnx-runtime', 'js-module', 'webgpu-compute', 'wasm-kernel'],
    classWeights: {
      webgpu: 1.4,
      npu: 1.25,
      wasmSimd: 1.1,
      nativeGpu: 0.9,
      browserCpu: 0.7,
      nativeCpu: 0.7
    },
    preferNative: false,
    preferGpu: true
  },
  'wasm-cpu': {
    requirements: {
      wasmSimd: true,
      minCores: 2
    },
    preferredExecutors: ['wasm-kernel', 'js-module', 'builtin-demo'],
    classWeights: {
      wasmSimd: 1.35,
      browserCpu: 1.15,
      nativeCpu: 1.1,
      npu: 0.85,
      webgpu: 0.75,
      nativeGpu: 0.6
    },
    preferNative: false,
    preferGpu: false
  },
  'python-ml': {
    requirements: {
      requireCommand: true,
      minMemoryGb: 4
    },
    preferredExecutors: ['command', 'onnx-runtime'],
    classWeights: {
      nativeGpu: 1.5,
      nativeCpu: 1.25,
      webgpu: 0.6,
      npu: 0.6,
      wasmSimd: 0.4,
      browserCpu: 0.2
    },
    preferNative: true,
    preferGpu: true
  }
};

function mergeRequirementLayers(
  base?: TaskRequirements,
  override?: TaskRequirements
): TaskRequirements {
  const out: TaskRequirements = {};
  const layers = [base, override];
  const mergedTags: string[] = [];
  const seenTags = new Set<string>();

  for (const layer of layers) {
    if (!layer) continue;
    if (layer.webgpu !== undefined) out.webgpu = layer.webgpu;
    if (layer.shaderF16 !== undefined) out.shaderF16 = layer.shaderF16;
    if (layer.wasmSimd !== undefined) out.wasmSimd = layer.wasmSimd;
    if (layer.npu !== undefined) out.npu = layer.npu;
    if (layer.requireCommand !== undefined) out.requireCommand = layer.requireCommand;
    if (layer.requireNativeGpu !== undefined) out.requireNativeGpu = layer.requireNativeGpu;
    if (layer.allowCloudBurst !== undefined) out.allowCloudBurst = layer.allowCloudBurst;
    if (layer.allowSoftwareWebGpu !== undefined) {
      out.allowSoftwareWebGpu = layer.allowSoftwareWebGpu;
    }
    if (layer.gpuExclusive !== undefined) out.gpuExclusive = layer.gpuExclusive;
    if (layer.minCores !== undefined) out.minCores = layer.minCores;
    if (layer.minMemoryGb !== undefined) out.minMemoryGb = layer.minMemoryGb;
    if (layer.minBufferBytes !== undefined) out.minBufferBytes = layer.minBufferBytes;
    if (layer.minDiskBytes !== undefined) out.minDiskBytes = layer.minDiskBytes;
    if (layer.minCpuGflops !== undefined) out.minCpuGflops = layer.minCpuGflops;
    if (layer.minGpuGflops !== undefined) out.minGpuGflops = layer.minGpuGflops;
    if (layer.minAssetBudgetMb !== undefined) out.minAssetBudgetMb = layer.minAssetBudgetMb;

    if (layer.tags !== undefined) {
      for (const raw of layer.tags) {
        const trimmed = raw.trim();
        if (trimmed.length === 0) continue;
        const norm = trimmed.toLowerCase();
        if (!seenTags.has(norm)) {
          seenTags.add(norm);
          mergedTags.push(trimmed);
        }
      }
    }
  }

  if (base?.tags !== undefined || override?.tags !== undefined) {
    out.tags = mergedTags;
  }

  return out;
}

/**
 * Expands a high-level `WorkloadProfile` plus optional `assets` and explicit
 * `TaskRequirements` into concrete `TaskRequirements` and routing preferences.
 * Explicit user requirement values (including `false` and `0`) are never overridden.
 */
export function expandWorkloadProfile(
  profile: WorkloadProfile = 'auto',
  assets?: readonly AssetRef[],
  explicitRequirements?: TaskRequirements
): ExpandedWorkloadProfile {
  const resolvedProfile: WorkloadProfile =
    profile in PROFILE_EXPANSIONS ? profile : 'auto';
  const spec = PROFILE_EXPANSIONS[resolvedProfile];

  const profileDefaults: TaskRequirements = { ...spec.requirements };
  // If the caller explicitly requires native GPU under gpu-infer without setting
  // webgpu, do not force browser WebGPU (native CLI workers report webgpu: false).
  if (
    resolvedProfile === 'gpu-infer' &&
    explicitRequirements?.requireNativeGpu === true &&
    explicitRequirements.webgpu === undefined
  ) {
    delete profileDefaults.webgpu;
  }

  if (
    assets &&
    assets.length > 0 &&
    explicitRequirements?.minAssetBudgetMb === undefined
  ) {
    let maxAssetBytes = 0;
    for (const asset of assets) {
      if (
        typeof asset.sizeBytes === 'number' &&
        Number.isFinite(asset.sizeBytes) &&
        asset.sizeBytes > maxAssetBytes
      ) {
        maxAssetBytes = asset.sizeBytes;
      }
    }
    if (maxAssetBytes > 0) {
      const derivedMb = Math.ceil(maxAssetBytes / (1024 * 1024));
      profileDefaults.minAssetBudgetMb = Math.max(
        profileDefaults.minAssetBudgetMb ?? 0,
        derivedMb
      );
    }
  }

  const requirements = mergeRequirementLayers(profileDefaults, explicitRequirements);

  return {
    profile: resolvedProfile,
    requirements,
    preferredExecutors: [...spec.preferredExecutors],
    classWeights: { ...spec.classWeights },
    preferNative: spec.preferNative,
    preferGpu: spec.preferGpu
  };
}

/**
 * Computes a bounded `[0, 120]` asset cache-affinity score bonus by matching
 * `8..64`-char lowercase hex prefixes in `caps.cachedAssetHashes` against
 * `asset.sha256` on declared task assets.
 */
export function computeAssetCacheAffinityBonus(
  caps: DeviceCapabilities,
  assets?: readonly AssetRef[]
): number {
  const rawHashes = caps.cachedAssetHashes;
  if (!rawHashes || rawHashes.length === 0 || !assets || assets.length === 0) {
    return 0;
  }

  const cachedPrefixes: string[] = [];
  const seenPrefixes = new Set<string>();
  for (const raw of rawHashes) {
    if (typeof raw !== 'string') continue;
    const norm = raw.trim().toLowerCase();
    if (!HEX_HASH_PREFIX_RE.test(norm) || seenPrefixes.has(norm)) {
      continue;
    }
    seenPrefixes.add(norm);
    cachedPrefixes.push(norm);
  }
  if (cachedPrefixes.length === 0) {
    return 0;
  }

  let bonus = 0;
  for (const asset of assets) {
    if (typeof asset.sha256 !== 'string') continue;
    const assetSha = asset.sha256.trim().toLowerCase();
    if (!HEX_HASH_PREFIX_RE.test(assetSha)) continue;

    let matched = false;
    for (const prefix of cachedPrefixes) {
      if (assetSha.length >= prefix.length && assetSha.startsWith(prefix)) {
        matched = true;
        break;
      }
    }
    if (!matched) continue;

    const sizeMb =
      typeof asset.sizeBytes === 'number' &&
      Number.isFinite(asset.sizeBytes) &&
      asset.sizeBytes > 0
        ? asset.sizeBytes / (1024 * 1024)
        : 0;
    const perAssetBonus = 30 + Math.min(Math.log2(sizeMb + 1) * 8, 60);
    bonus += perAssetBonus;
    if (bonus >= MAX_CACHE_AFFINITY_BONUS) {
      return MAX_CACHE_AFFINITY_BONUS;
    }
  }

  return Math.round(Math.min(bonus, MAX_CACHE_AFFINITY_BONUS) * 100) / 100;
}

export interface TaskVariantSelectionInput {
  executor?: ExecutorKind;
  entrypoint?: string;
  payload?: Record<string, unknown>;
  assets?: readonly AssetRef[];
  requirements?: TaskRequirements;
  scheduling?: SchedulingHints;
  variants?: readonly TaskVariant[];
}

export interface SelectedTaskVariant {
  variant: TaskVariant;
  expandedRequirements: TaskRequirements;
  assets: AssetRef[];
  score: number;
}

function mergeAssetArrays(
  base?: readonly AssetRef[],
  override?: readonly AssetRef[]
): AssetRef[] {
  const byId = new Map<string, AssetRef>();
  const order: string[] = [];

  for (const list of [base, override]) {
    if (!list) continue;
    for (const asset of list) {
      if (!byId.has(asset.id)) {
        order.push(asset.id);
      }
      byId.set(asset.id, asset);
    }
  }

  return order.map((id) => byId.get(id)!);
}

function mergeSchedulingLayers(
  ...layers: Array<SchedulingHints | undefined>
): SchedulingHints | undefined {
  let hasAny = false;
  const out: SchedulingHints = {};
  let mergedClassWeights: ComputeClassWeights | undefined;

  for (const layer of layers) {
    if (!layer) continue;
    hasAny = true;
    if (layer.profile !== undefined) out.profile = layer.profile;
    if (layer.preferNative !== undefined) out.preferNative = layer.preferNative;
    if (layer.preferGpu !== undefined) out.preferGpu = layer.preferGpu;
    if (layer.preferCachedAssets !== undefined) {
      out.preferCachedAssets = layer.preferCachedAssets;
    }
    if (layer.cacheAffinityWeight !== undefined) {
      out.cacheAffinityWeight = layer.cacheAffinityWeight;
    }
    if (layer.classWeights !== undefined) {
      mergedClassWeights = { ...(mergedClassWeights ?? {}), ...layer.classWeights };
    }
    if (layer.preferredTags !== undefined) out.preferredTags = [...layer.preferredTags];
    if (layer.avoidTags !== undefined) out.avoidTags = [...layer.avoidTags];
    if (layer.preferredPlatforms !== undefined) {
      out.preferredPlatforms = [...layer.preferredPlatforms];
    }
    if (layer.preferredExecutors !== undefined) {
      out.preferredExecutors = [...layer.preferredExecutors];
    }
    if (layer.allowFallback !== undefined) out.allowFallback = layer.allowFallback;
    if (layer.allowStragglerHold !== undefined) {
      out.allowStragglerHold = layer.allowStragglerHold;
    }
    if (layer.maxHoldMs !== undefined) out.maxHoldMs = layer.maxHoldMs;
    if (layer.estimatedDurationMs !== undefined) {
      out.estimatedDurationMs = layer.estimatedDurationMs;
    }
    if (layer.estimatedMemoryMb !== undefined) {
      out.estimatedMemoryMb = layer.estimatedMemoryMb;
    }
  }

  if (mergedClassWeights !== undefined) {
    out.classWeights = mergedClassWeights;
  }

  return hasAny ? out : undefined;
}

function computeSchedulingHintAdjustment(
  caps: DeviceCapabilities,
  variant: TaskVariant,
  scheduling: SchedulingHints | undefined,
  expanded: ExpandedWorkloadProfile,
  workerTags: ReadonlySet<string>
): number {
  let delta = 0;
  const preferNative = scheduling?.preferNative ?? expanded.preferNative;
  const preferGpu = scheduling?.preferGpu ?? expanded.preferGpu;
  const hasNativeGpu = (caps.nativeGpuBackends?.length ?? 0) > 0;
  const hasNativeCli = caps.commandExec === true;

  if (preferNative && (hasNativeCli || hasNativeGpu)) {
    delta += 20;
  }
  if (preferGpu && (caps.webgpu || hasNativeGpu)) {
    delta += 20;
  }

  const preferredExecutors =
    scheduling?.preferredExecutors && scheduling.preferredExecutors.length > 0
      ? scheduling.preferredExecutors
      : expanded.preferredExecutors;
  if (preferredExecutors && preferredExecutors.length > 0) {
    const idx = preferredExecutors.indexOf(variant.executor);
    if (idx !== -1) {
      delta += Math.max(5, 25 - idx * 5);
    }
  }

  if (scheduling?.preferredTags && scheduling.preferredTags.length > 0) {
    const seen = new Set<string>();
    for (const tag of scheduling.preferredTags) {
      const norm = normalizeTag(tag);
      if (norm.length > 0 && !seen.has(norm) && workerTags.has(norm)) {
        seen.add(norm);
        delta += 10;
      }
    }
  }

  if (scheduling?.avoidTags && scheduling.avoidTags.length > 0) {
    const seen = new Set<string>();
    for (const tag of scheduling.avoidTags) {
      const norm = normalizeTag(tag);
      if (norm.length > 0 && !seen.has(norm) && workerTags.has(norm)) {
        seen.add(norm);
        delta -= 25;
      }
    }
  }

  if (scheduling?.preferredPlatforms && scheduling.preferredPlatforms.length > 0) {
    const workerPlatform = caps.platform.trim().toLowerCase();
    for (const p of scheduling.preferredPlatforms) {
      if (p.trim().toLowerCase() === workerPlatform) {
        delta += 15;
        break;
      }
    }
  }

  const classWeights: ComputeClassWeights = {
    ...expanded.classWeights,
    ...scheduling?.classWeights
  };
  let classWeight = 1;
  if (variant.executor === 'command' && hasNativeGpu && classWeights.nativeGpu !== undefined) {
    classWeight = classWeights.nativeGpu;
  } else if (variant.executor === 'webgpu-compute' && classWeights.webgpu !== undefined) {
    classWeight = classWeights.webgpu;
  } else if (variant.executor === 'onnx-runtime') {
    if (caps.npu && classWeights.npu !== undefined) {
      classWeight = classWeights.npu;
    } else if (caps.webgpu && classWeights.webgpu !== undefined) {
      classWeight = classWeights.webgpu;
    } else if (hasNativeGpu && classWeights.nativeGpu !== undefined) {
      classWeight = classWeights.nativeGpu;
    }
  } else if (variant.executor === 'wasm-kernel' && classWeights.wasmSimd !== undefined) {
    classWeight = classWeights.wasmSimd;
  } else if (variant.executor === 'command' && classWeights.nativeCpu !== undefined) {
    classWeight = classWeights.nativeCpu;
  } else if (variant.executor === 'js-module' && classWeights.browserCpu !== undefined) {
    classWeight = classWeights.browserCpu;
  }
  delta += (classWeight - 1) * 30;

  return delta;
}

/**
 * Evaluates all candidate `TaskVariant`s for a task (falling back to
 * `jobDefaultVariants` or the task's own executor) against a worker's
 * capabilities and cached asset hashes, returning the highest-scoring eligible
 * variant weighted by `speedMultiplier` + cache-affinity bonus, or `null` if
 * no variant is eligible.
 */
export function selectBestTaskVariant(
  caps: DeviceCapabilities,
  task: TaskVariantSelectionInput,
  workerTagsSet?: ReadonlySet<string>,
  jobDefaultVariants?: readonly TaskVariant[],
  jobDefaultRequirements?: TaskRequirements,
  jobDefaultScheduling?: SchedulingHints
): SelectedTaskVariant | null {
  const candidates: readonly TaskVariant[] =
    task.variants && task.variants.length > 0
      ? task.variants
      : jobDefaultVariants && jobDefaultVariants.length > 0
        ? jobDefaultVariants
        : task.executor
          ? [
              {
                id: 'default',
                executor: task.executor,
                entrypoint: task.entrypoint,
                payload: task.payload,
                assets: task.assets ? [...task.assets] : undefined,
                requirements: task.requirements,
                scheduling: task.scheduling
              }
            ]
          : [];

  if (candidates.length === 0) {
    return null;
  }

  const workerTags = workerTagsSet ?? new Set(caps.tags.map(normalizeTag));
  const baseRequirements = mergeRequirementLayers(jobDefaultRequirements, task.requirements);
  let best: SelectedTaskVariant | null = null;

  for (const variant of candidates) {
    const mergedScheduling = mergeSchedulingLayers(
      jobDefaultScheduling,
      task.scheduling,
      variant.scheduling
    );

    if (
      mergedScheduling?.allowFallback === false &&
      mergedScheduling.preferredExecutors &&
      mergedScheduling.preferredExecutors.length > 0 &&
      !mergedScheduling.preferredExecutors.includes(variant.executor)
    ) {
      continue;
    }

    const mergedAssets = mergeAssetArrays(task.assets, variant.assets);
    const mergedExplicit = mergeRequirementLayers(baseRequirements, variant.requirements);

    // Always enforce executor-level capability gates: reject if explicitly set to false.
    if (variant.executor === 'command') {
      if (mergedExplicit.requireCommand === false) {
        continue;
      }
      mergedExplicit.requireCommand = true;
    }
    if (variant.executor === 'webgpu-compute') {
      if (mergedExplicit.webgpu === false) {
        continue;
      }
      mergedExplicit.webgpu = true;
    }

    const expanded = expandWorkloadProfile(
      mergedScheduling?.profile ?? 'auto',
      mergedAssets,
      mergedExplicit
    );

    const baseScore = scoreWorkerFit(
      caps,
      expanded.requirements,
      workerTags,
      mergedAssets
    );
    if (baseScore < 0) {
      continue;
    }

    const hintAdjustment = computeSchedulingHintAdjustment(
      caps,
      variant,
      mergedScheduling,
      expanded,
      workerTags
    );

    const speedMultiplier =
      typeof variant.speedMultiplier === 'number' &&
      Number.isFinite(variant.speedMultiplier) &&
      variant.speedMultiplier > 0
        ? variant.speedMultiplier
        : 1;

    const rawCacheWeight = mergedScheduling?.cacheAffinityWeight;
    const cacheAffinityWeight =
      typeof rawCacheWeight === 'number' &&
      Number.isFinite(rawCacheWeight) &&
      rawCacheWeight >= 0
        ? rawCacheWeight
        : 1;

    const cacheBonus =
      mergedScheduling?.preferCachedAssets === false
        ? 0
        : computeAssetCacheAffinityBonus(caps, mergedAssets) *
          cacheAffinityWeight;

    const weightedScore =
      Math.max(0.01, baseScore + hintAdjustment) * speedMultiplier + cacheBonus;
    const finalScore = Math.round(weightedScore * 100) / 100;

    if (best === null || finalScore > best.score) {
      best = {
        variant,
        expandedRequirements: expanded.requirements,
        assets: mergedAssets,
        score: finalScore
      };
    }
  }

  return best;
}
