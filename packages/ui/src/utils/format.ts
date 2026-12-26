import type { DeviceCapabilities, JobSpec } from '@tabgrid/protocol';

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
