import type { DeviceCapabilities, JobSpec, WorkerRecord } from '@tabgrid/protocol';

export function formatBytes(bytes?: number): string {
  if (bytes === undefined || !Number.isFinite(bytes) || bytes <= 0) {
    return 'Unknown';
  }
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let value = bytes;
  let unitIndex = 0;
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024;
    unitIndex += 1;
  }
  return `${value >= 100 || unitIndex === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[unitIndex]}`;
}

export function formatGflops(gflops?: number): string {
  if (gflops === undefined || !Number.isFinite(gflops) || gflops <= 0) {
    return 'N/A';
  }
  if (gflops >= 1000) {
    return `${(gflops / 1000).toFixed(2)} TFLOPS`;
  }
  return `${gflops >= 100 ? gflops.toFixed(0) : gflops.toFixed(1)} GFLOPS`;
}

const EMPTY_GPU_RENDERER_VALUES = new Set(['', 'unknown', 'none', 'n/a', 'null', 'undefined']);

/**
 * True when a worker reports a native (non-WebGPU) GPU accelerator such as
 * CUDA, DirectML, ROCm, Metal, or Vulkan via `gpuRenderer`.
 */
export function hasNativeGpu(
  caps?: Pick<DeviceCapabilities, 'webgpu' | 'gpuRenderer'> | null
): boolean {
  if (!caps || caps.webgpu) {
    return false;
  }
  const renderer = caps.gpuRenderer?.trim() ?? '';
  return renderer.length > 0 && !EMPTY_GPU_RENDERER_VALUES.has(renderer.toLowerCase());
}

/**
 * True when a worker has either WebGPU or a native CLI GPU accelerator.
 */
export function hasAnyGpu(
  caps?: Pick<DeviceCapabilities, 'webgpu' | 'gpuRenderer'> | null
): boolean {
  return Boolean(caps?.webgpu || hasNativeGpu(caps));
}

/**
 * Detects a human-readable native GPU backend tag (e.g. 'CUDA', 'DirectML', 'Metal', 'ROCm')
 * when a worker exposes a native GPU without WebGPU.
 */
export function getNativeGpuBackend(
  caps?: Pick<DeviceCapabilities, 'gpuVendor' | 'gpuRenderer' | 'tags'> | null
): string | null {
  if (!caps) {
    return null;
  }
  const lowerTags = new Set((caps.tags ?? []).map((t) => t.trim().toLowerCase()));
  if (lowerTags.has('cuda')) return 'CUDA';
  if (lowerTags.has('rocm')) return 'ROCm';
  if (lowerTags.has('directml') || lowerTags.has('dml')) return 'DirectML';
  if (lowerTags.has('metal')) return 'Metal';
  if (lowerTags.has('vulkan')) return 'Vulkan';
  const vendor = caps.gpuVendor?.trim().toLowerCase() ?? '';
  const renderer = caps.gpuRenderer?.trim().toLowerCase() ?? '';
  if (
    vendor === 'nvidia' ||
    renderer.includes('nvidia') ||
    renderer.includes('geforce') ||
    renderer.includes('rtx') ||
    renderer.includes('gtx')
  ) {
    return 'CUDA';
  }
  return null;
}

/**
 * Formats a concise, human-readable GPU label for Fleet, Radar, HardwareGrid, and Hero views.
 * - WebGPU: `caps.gpuRenderer || caps.gpuVendor || 'WebGPU'`
 * - Native CLI GPU (`webgpu: false`, `gpuRenderer` present): e.g. `NVIDIA GeForce RTX 4080 SUPER`
 *   (or `NVIDIA GeForce RTX 4080 SUPER (CUDA)` when `includeBackend` is true)
 * - Otherwise: `'No GPU'` (or custom fallback).
 */
export function formatGpuLabel(
  caps?: Pick<DeviceCapabilities, 'webgpu' | 'gpuRenderer' | 'gpuVendor' | 'tags'> | null,
  options?: { fallback?: string; includeBackend?: boolean }
): string {
  const fallback = options?.fallback ?? 'No GPU';
  if (!caps) {
    return fallback;
  }
  const renderer = caps.gpuRenderer?.trim() ?? '';
  const vendor = caps.gpuVendor?.trim() ?? '';
  if (caps.webgpu) {
    return renderer || vendor || 'WebGPU';
  }
  if (hasNativeGpu(caps)) {
    const backend = options?.includeBackend ? getNativeGpuBackend(caps) : null;
    if (backend && !renderer.toLowerCase().includes(backend.toLowerCase())) {
      return `${renderer} (${backend})`;
    }
    return renderer;
  }
  return fallback;
}

export function formatDuration(ms?: number): string {
  if (ms === undefined || !Number.isFinite(ms) || ms < 0) {
    return '-';
  }
  if (ms < 1000) {
    return `${Math.round(ms)} ms`;
  }
  if (ms < 60_000) {
    return `${(ms / 1000).toFixed(2)} s`;
  }
  const totalSeconds = Math.round(ms / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}m ${seconds}s`;
}

export function formatPercent(fraction: number): string {
  if (!Number.isFinite(fraction)) {
    return '0%';
  }
  const clamped = Math.max(0, Math.min(1, fraction));
  return `${Math.round(clamped * 100)}%`;
}

export function formatRelativeTime(timestampMs: number, nowMs = Date.now()): string {
  const diffSec = Math.max(0, Math.round((nowMs - timestampMs) / 1000));
  if (diffSec < 5) {
    return 'just now';
  }
  if (diffSec < 60) {
    return `${diffSec}s ago`;
  }
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) {
    return `${diffMin}m ago`;
  }
  const diffHours = Math.floor(diffMin / 60);
  return `${diffHours}h ago`;
}

export function formatTimestamp(timestampMs: number): string {
  const date = new Date(timestampMs);
  return date.toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit'
  });
}

export function parseTagsInput(raw: string): string[] {
  const seen = new Set<string>();
  const tags: string[] = [];
  for (const part of raw.split(',')) {
    const trimmed = part.trim();
    const key = trimmed.toLowerCase();
    if (trimmed.length > 0 && !seen.has(key)) {
      seen.add(key);
      tags.push(trimmed);
    }
  }
  return tags;
}

export function getDefaultDeviceName(caps?: DeviceCapabilities | null): string {
  const platform = caps?.platform ? caps.platform : 'browser';
  const suffix = Math.random().toString(36).slice(2, 6);
  const label = platform.charAt(0).toUpperCase() + platform.slice(1);
  return `${label}-Node-${suffix}`;
}

function workerLastSeenMs(worker: WorkerRecord): number {
  if (typeof worker.lastHeartbeatAt === 'number' && Number.isFinite(worker.lastHeartbeatAt)) {
    return worker.lastHeartbeatAt;
  }
  if (typeof worker.connectedAt === 'number' && Number.isFinite(worker.connectedAt)) {
    return worker.connectedAt;
  }
  return 0;
}

/**
 * Strictly stable, deterministic comparator for Fleet table and FleetRadar:
 * 1. Connected (`online`, `busy`, `reconnecting`, etc.) before `offline`
 *    (so toggling between `online` and `busy` never moves a row).
 * 2. Case-insensitive alphabetical by device name (falling back to worker id).
 * 3. Worker id tie-breaker.
 */
export function compareFleetWorkers(a: WorkerRecord, b: WorkerRecord): number {
  const aOffline = a.status === 'offline' ? 1 : 0;
  const bOffline = b.status === 'offline' ? 1 : 0;
  if (aOffline !== bOffline) {
    return aOffline - bOffline;
  }
  const aName = (a.name?.trim() || a.id).toLowerCase();
  const bName = (b.name?.trim() || b.id).toLowerCase();
  const nameCmp = aName.localeCompare(bName);
  if (nameCmp !== 0) {
    return nameCmp;
  }
  return a.id.localeCompare(b.id);
}

/**
 * Deduplicates Fleet workers by normalized device identity (`name|platform`).
 * - If any worker in a group is non-offline (`online`, `busy`, `reconnecting`),
 *   all non-offline workers are kept and stale offline refreshes are dropped.
 * - Otherwise only the single most-recently-seen offline worker is kept.
 * Returns workers in strictly deterministic order via `compareFleetWorkers`:
 * connected before offline, then case-insensitive name, then worker id.
 */
export function deduplicateFleetWorkers(
  workers: readonly WorkerRecord[]
): WorkerRecord[] {
  const groups = new Map<string, WorkerRecord[]>();

  for (const worker of workers) {
    const nameKey = (worker.name?.trim() || worker.id).toLowerCase();
    const platformKey = worker.capabilities?.platform?.trim().toLowerCase() || 'unknown';
    const identityKey = `${nameKey}|${platformKey}`;
    const existing = groups.get(identityKey);
    if (existing) {
      existing.push(worker);
    } else {
      groups.set(identityKey, [worker]);
    }
  }

  const active: WorkerRecord[] = [];
  const offline: WorkerRecord[] = [];

  for (const group of groups.values()) {
    const nonOffline = group.filter((worker) => worker.status !== 'offline');
    if (nonOffline.length > 0) {
      active.push(...nonOffline);
      continue;
    }

    let latest = group[0]!;
    let latestSeen = workerLastSeenMs(latest);
    for (let i = 1; i < group.length; i += 1) {
      const candidate = group[i]!;
      const candidateSeen = workerLastSeenMs(candidate);
      if (
        candidateSeen > latestSeen ||
        (candidateSeen === latestSeen && candidate.id.localeCompare(latest.id) < 0)
      ) {
        latest = candidate;
        latestSeen = candidateSeen;
      }
    }
    offline.push(latest);
  }

  active.sort(compareFleetWorkers);
  offline.sort(compareFleetWorkers);

  return [...active, ...offline];
}

export function getJobProgress(job: {
  totalTasks: number;
  completedTasks: number;
}): number {
  if (job.totalTasks <= 0) {
    return 0;
  }
  return Math.max(0, Math.min(1, job.completedTasks / job.totalTasks));
}

export type DemoJobKind = 'mandelbrot' | 'matmul';

export function buildDemoJobSpec(kind: DemoJobKind = 'mandelbrot', tileCount = 8): JobSpec {
  const count = Math.max(1, Math.min(64, Math.round(tileCount)));
  if (kind === 'matmul') {
    return {
      name: `MatMul Benchmark (${count} tiles)`,
      description: 'Multi-tile dense Float32 matrix multiplication across connected browser tabs.',
      priority: 10,
      tasks: Array.from({ length: count }, (_, index) => ({
        key: `matmul-${index}`,
        executor: 'builtin-demo' as const,
        payload: {
          demo: 'matmul',
          size: 160,
          seed: 1000 + index,
          useWebGpu: true
        },
        maxAttempts: 2,
        timeoutMs: 60_000
      }))
    };
  }

  let tilesX = Math.max(1, Math.ceil(Math.sqrt(count)));
  let tilesY = Math.max(1, Math.ceil(count / tilesX));
  if (count <= 4) {
    tilesX = count === 4 ? 2 : count;
    tilesY = count === 4 ? 2 : 1;
  } else {
    for (let d = Math.floor(Math.sqrt(count)); d >= 2; d -= 1) {
      if (count % d === 0) {
        tilesY = d;
        tilesX = count / d;
        break;
      }
    }
  }
  const tasks: JobSpec['tasks'] = [];
  for (let tileY = 0; tileY < tilesY && tasks.length < count; tileY += 1) {
    for (let tileX = 0; tileX < tilesX && tasks.length < count; tileX += 1) {
      tasks.push({
        key: `mandelbrot-${tileX}x${tileY}`,
        executor: 'builtin-demo' as const,
        payload: {
          demo: 'mandelbrot-tile',
          width: 96,
          height: 96,
          tileX,
          tileY,
          tilesX,
          tilesY,
          maxIter: 192
        },
        maxAttempts: 2,
        timeoutMs: 60_000
      });
    }
  }

  return {
    name: `Mandelbrot Mosaic (${tasks.length} tiles)`,
    description: 'Distributed Mandelbrot mosaic tiles rendered across connected browser devices.',
    priority: 10,
    tasks
  };
}
