import type {
  AssetRef,
  DeviceCapabilities,
  ExecutorKind,
  RequirementMatchResult,
  TaskRequirements
} from './types.js';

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
 * Returns true when a task targets a GPU executor or declares GPU-specific
 * requirements or tags (case-insensitive).
 */
export function isGpuTask(task: {
  executor?: ExecutorKind;
  requirements?: TaskRequirements;
}): boolean {
  if (task.executor === 'webgpu-compute') {
    return true;
  }
  const req = task.requirements;
  if (!req) {
    return false;
  }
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
    const workerTags = workerTagsSet ?? new Set(caps.tags.map(normalizeTag));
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
