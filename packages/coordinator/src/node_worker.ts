import fs from 'node:fs';
import os from 'node:os';
import type { DeviceCapabilities } from '@tabgrid/protocol';
import {
  benchmarkCpuGflops,
  createDefaultRegistry,
  GridClient,
  VolunteerNode,
  type ActivityEntry
} from '@tabgrid/engine';

/**
 * Minimal valid WebAssembly module exercising a 128-bit SIMD instruction
 * (`v128.const`). Returns true in `WebAssembly.validate` iff SIMD is supported.
 */
const WASM_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, // \0asm
  0x01, 0x00, 0x00, 0x00, // version 1
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, // type: () -> v128
  0x03, 0x02, 0x01, 0x00, // func 0 -> type 0
  0x0a, 0x16, 0x01, 0x14, 0x00, // code section: 1 body, 20 bytes, 0 locals
  0xfd, 0x0c, // v128.const
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x0b // end
]);

export interface ProbeNodeCapabilitiesOptions {
  tags?: string[];
  runBenchmark?: boolean;
}

export interface TerminalWorkerOptions {
  url: string;
  name?: string;
  concurrency?: number;
  tags?: string[];
  runBenchmark?: boolean;
  json?: boolean;
  signal?: AbortSignal;
  stdout?: (s: string) => void;
  workerId?: string;
  heartbeatIntervalMs?: number;
  pollMinBackoffMs?: number;
  pollMaxBackoffMs?: number;
}

function normalizePlatform(rawPlatform: string): string {
  switch (rawPlatform.toLowerCase()) {
    case 'darwin':
      return 'macos';
    case 'win32':
      return 'windows';
    case 'linux':
      return 'linux';
    case 'freebsd':
      return 'freebsd';
    case 'openbsd':
      return 'openbsd';
    case 'android':
      return 'android';
    default:
      return rawPlatform.toLowerCase() || 'unknown';
  }
}

function normalizeTags(tags: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of tags) {
    const trimmed = raw.trim();
    if (trimmed.length === 0) {
      continue;
    }
    const key = trimmed.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(trimmed);
    }
  }
  return out;
}

function detectWasmSimd(): boolean {
  try {
    const wasm = (
      globalThis as {
        WebAssembly?: { validate?: (bytes: Uint8Array) => boolean };
      }
    ).WebAssembly;
    return typeof wasm?.validate === 'function' && wasm.validate(WASM_SIMD_PROBE);
  } catch {
    return false;
  }
}

function probeDiskBytes(dir: string): { quota: number; available: number } {
  try {
    if (typeof fs.statfsSync !== 'function') {
      return { quota: 0, available: 0 };
    }
    const stat = fs.statfsSync(dir);
    const bsize = Number(stat.bsize);
    const blocks = Number(stat.blocks);
    const bavail = Number(stat.bavail);
    const quota =
      Number.isFinite(bsize) && Number.isFinite(blocks) && bsize > 0 && blocks >= 0
        ? Math.floor(bsize * blocks)
        : 0;
    const available =
      Number.isFinite(bsize) && Number.isFinite(bavail) && bsize > 0 && bavail >= 0
        ? Math.floor(bsize * bavail)
        : 0;
    return { quota, available };
  } catch {
    return { quota: 0, available: 0 };
  }
}

function formatBytesHuman(bytes: number | undefined): string {
  if (!bytes || bytes <= 0) {
    return '-';
  }
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx++;
  }
  return `${value >= 10 || idx === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[idx]}`;
}

function formatTimeStamp(ts: number): string {
  return new Date(ts).toISOString().slice(11, 19);
}

function formatActivityLine(entry: ActivityEntry): string {
  const levelTag =
    entry.level === 'success'
      ? 'OK  '
      : entry.level === 'warn'
        ? 'WARN'
        : entry.level === 'error'
          ? 'ERR '
          : 'INFO';
  return `[${formatTimeStamp(entry.timestamp)}] [${levelTag}] ${entry.message}`;
}

function formatCapabilityBanner(opts: {
  url: string;
  workerId: string;
  workerName: string;
  concurrency: number;
  caps: DeviceCapabilities;
}): string {
  const { url, workerId, workerName, concurrency, caps } = opts;
  const disk = `${formatBytesHuman(caps.diskAvailableBytes)} free / ${formatBytesHuman(caps.diskQuotaBytes)} total`;
  const cpuPerf =
    caps.cpuGflops && caps.cpuGflops > 0
      ? `${caps.cpuGflops.toFixed(2)} GFLOPS`
      : 'skipped';
  const tagsLabel = caps.tags.length > 0 ? caps.tags.join(', ') : '(none)';
  return [
    'TabGrid Terminal Worker Subscribed',
    `  Coordinator : ${url}`,
    `  Worker      : ${workerName} (${workerId})`,
    `  Platform    : ${caps.platform} (${os.arch()})`,
    `  CPU / RAM   : ${caps.cores} core(s) | ${caps.memoryGb} GB RAM | ${cpuPerf}`,
    `  Disk        : ${disk}`,
    `  Features    : wasmSimd=${caps.wasmSimd} webgpu=false npu=false opfs=false wakeLock=false`,
    `  Concurrency : ${concurrency}`,
    `  Tags        : ${tagsLabel}`,
    'Listening for tasks. Press Ctrl+C to drain and stop.'
  ].join('\n');
}

/**
 * Probes real native Node 24 OS resources and reports honest terminal capabilities
 * (no WebGPU, WebNN NPU, OPFS, or Wake Lock).
 */
export function probeNodeCapabilities(
  opts: ProbeNodeCapabilitiesOptions = {}
): DeviceCapabilities {
  const cores = Math.max(1, os.cpus().length);
  const memoryGb = Math.round((os.totalmem() / 1024 ** 3) * 10) / 10;
  const disk = probeDiskBytes(process.cwd());
  const platform = normalizePlatform(os.platform());
  const wasmSimd = detectWasmSimd();
  const cpuGflops = opts.runBenchmark === false ? 0 : benchmarkCpuGflops(80);
  const tags = normalizeTags(['node-cli', os.arch(), ...(opts.tags ?? [])]);

  return {
    webgpu: false,
    shaderF16: false,
    maxBufferSize: 0,
    wasmSimd,
    cores,
    memoryGb,
    opfs: false,
    wakeLock: false,
    platform,
    gpuVendor: '',
    gpuRenderer: '',
    npu: false,
    npuBackend: '',
    diskQuotaBytes: disk.quota,
    diskAvailableBytes: disk.available,
    cpuGflops,
    gpuGflops: 0,
    tags
  };
}

/**
 * Runs a headless terminal resource-provider worker that subscribes to a TabGrid
 * coordinator, executes tasks using `@tabgrid/engine`, streams human-readable or
 * NDJSON logs, and drains gracefully on SIGINT, SIGTERM, or `opts.signal`.
 */
export async function runTerminalWorker(opts: TerminalWorkerOptions): Promise<void> {
  const stdout = opts.stdout ?? ((line: string) => process.stdout.write(line + '\n'));
  const jsonMode = opts.json === true;
  const runBenchmark = opts.runBenchmark !== false;
  const normalizedUrl = opts.url.trim().replace(/\/+$/, '');
  const workerName = opts.name?.trim() || os.hostname();
  const concurrency = Math.max(1, Math.floor(opts.concurrency ?? 1));

  if (opts.signal?.aborted) {
    return;
  }

  const client = new GridClient(normalizedUrl);
  const registry = createDefaultRegistry();

  const emitJson = (payload: Record<string, unknown>): void => {
    stdout(JSON.stringify(payload));
  };

  let subscribedWorkerId: string | undefined;
  let subscribed = false;
  let pendingDrainReason: string | null = null;
  const bufferedActivity: ActivityEntry[] = [];

  const emitActivity = (entry: ActivityEntry): void => {
    if (jsonMode) {
      emitJson({
        event: 'activity',
        timestamp: entry.timestamp,
        level: entry.level,
        message: entry.message,
        ...(entry.taskId !== undefined ? { taskId: entry.taskId } : {}),
        ...(entry.jobId !== undefined ? { jobId: entry.jobId } : {}),
        ...(entry.durationMs !== undefined ? { durationMs: entry.durationMs } : {}),
        ...(entry.error !== undefined ? { error: entry.error } : {})
      });
    } else {
      stdout(formatActivityLine(entry));
    }
  };

  const node = new VolunteerNode({
    client,
    registry,
    workerId: opts.workerId,
    workerName,
    tags: opts.tags,
    maxConcurrency: concurrency,
    useWakeLock: false,
    runBenchmarkOnProbe: runBenchmark,
    heartbeatIntervalMs: opts.heartbeatIntervalMs,
    pollMinBackoffMs: opts.pollMinBackoffMs,
    pollMaxBackoffMs: opts.pollMaxBackoffMs,
    probeFn: async (probeOpts) =>
      probeNodeCapabilities({
        tags: opts.tags,
        runBenchmark: probeOpts?.runBenchmark ?? runBenchmark
      }),
    onActivity: (entry) => {
      if (!subscribed) {
        bufferedActivity.push(entry);
        return;
      }
      emitActivity(entry);
    }
  });

  let stopPromise: Promise<void> | null = null;
  let resolveStopped: (() => void) | null = null;

  const stopped = new Promise<void>((resolve) => {
    resolveStopped = resolve;
  });

  const triggerDrain = (reason: string): void => {
    if (!subscribed) {
      pendingDrainReason = pendingDrainReason ?? reason;
      return;
    }
    if (stopPromise) {
      return;
    }
    if (jsonMode) {
      emitJson({
        event: 'draining',
        timestamp: Date.now(),
        reason,
        ...(subscribedWorkerId ? { workerId: subscribedWorkerId } : {})
      });
    } else {
      stdout(`Received ${reason}; draining active task(s) before exit...`);
    }
    stopPromise = node
      .drainAndStop()
      .catch(() => node.stopNow().catch(() => {}))
      .finally(() => {
        resolveStopped?.();
      });
  };

  const onSigint = (): void => triggerDrain('SIGINT');
  const onSigterm = (): void => triggerDrain('SIGTERM');
  const onAbort = (): void => triggerDrain('abort');

  const detachSignals = (): void => {
    process.removeListener('SIGINT', onSigint);
    process.removeListener('SIGTERM', onSigterm);
    opts.signal?.removeEventListener('abort', onAbort);
  };

  process.once('SIGINT', onSigint);
  process.once('SIGTERM', onSigterm);
  opts.signal?.addEventListener('abort', onAbort, { once: true });

  try {
    const worker = await node.subscribe();
    subscribed = true;
    subscribedWorkerId = worker.id;
    const caps = node.getCapabilities() ?? worker.capabilities;

    if (jsonMode) {
      emitJson({
        event: 'subscribed',
        timestamp: Date.now(),
        url: normalizedUrl,
        worker: {
          id: worker.id,
          name: worker.name ?? workerName,
          status: worker.status
        },
        concurrency,
        capabilities: caps
      });
    } else {
      stdout(
        formatCapabilityBanner({
          url: normalizedUrl,
          workerId: worker.id,
          workerName: worker.name ?? workerName,
          concurrency,
          caps
        })
      );
    }

    for (const entry of bufferedActivity.splice(0)) {
      emitActivity(entry);
    }

    if (pendingDrainReason) {
      triggerDrain(pendingDrainReason);
    } else if (opts.signal?.aborted) {
      triggerDrain('abort');
    }

    await stopped;

    if (jsonMode) {
      emitJson({
        event: 'stopped',
        timestamp: Date.now(),
        workerId: worker.id
      });
    } else {
      stdout(`Worker ${worker.id} stopped cleanly.`);
    }
  } finally {
    if (!subscribed) {
      for (const entry of bufferedActivity.splice(0)) {
        emitActivity(entry);
      }
    }
    detachSignals();
  }
}
