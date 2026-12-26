#!/usr/bin/env node
import { realpathSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  validateJobSpec,
  type ExecutorKind,
  type JobRecord,
  type JobSpec,
  type TaskRecord,
  type TaskRequirements,
  type WorkerRecord,
  type WorkerReloadResponse,
  type WorkerTelemetryRecord
} from '@tabgrid/protocol';
import { runTerminalWorker } from './node_worker.js';
import { createCoordinatorServer } from './server.js';
import { GridStore, type DiagnosticEventRecord } from './store.js';

export interface ParsedCliArgs {
  command: string;
  positionals: string[];
  flags: Record<string, string | boolean | string[]>;
}

const BOOLEAN_FLAGS = new Set([
  'json',
  'help',
  'wait',
  'require-webgpu',
  'require-f16',
  'require-wasm-simd',
  'require-npu',
  'coop-coep',
  'no-benchmark',
  'trust-proxy',
  'insecure'
]);

const REPEATABLE_FLAGS = new Set(['tag']);

/**
 * Parses CLI arguments into command, positional arguments, and flags.
 */
export function parseCliArgs(argv: string[]): ParsedCliArgs {
  const positionals: string[] = [];
  const flags: Record<string, string | boolean | string[]> = {};
  let command = '';

  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--') {
      for (let j = i + 1; j < argv.length; j++) {
        if (!command) {
          command = argv[j];
        } else {
          positionals.push(argv[j]);
        }
      }
      break;
    }

    if (token === '-h') {
      flags.help = true;
      continue;
    }

    if (token.startsWith('--')) {
      const eqIdx = token.indexOf('=');
      let key: string;
      let explicitValue: string | undefined;
      if (eqIdx !== -1) {
        key = token.slice(2, eqIdx);
        explicitValue = token.slice(eqIdx + 1);
      } else {
        key = token.slice(2);
      }

      if (BOOLEAN_FLAGS.has(key) && explicitValue === undefined) {
        flags[key] = true;
        continue;
      }

      let value: string;
      if (explicitValue !== undefined) {
        value = explicitValue;
      } else if (i + 1 < argv.length) {
        value = argv[++i];
      } else {
        throw new Error(`Missing value for flag --${key}`);
      }

      if (BOOLEAN_FLAGS.has(key)) {
        const normalized = value.trim().toLowerCase();
        if (normalized === 'true' || normalized === '1') {
          flags[key] = true;
        } else if (normalized === 'false' || normalized === '0') {
          flags[key] = false;
        } else {
          throw new Error(
            `Flag --${key} must be a valid boolean ("true", "false", "1", or "0") (got "${value}")`
          );
        }
      } else if (REPEATABLE_FLAGS.has(key)) {
        const existing = flags[key];
        const parts = value
          .split(',')
          .map((s) => s.trim())
          .filter((s) => s.length > 0);
        if (Array.isArray(existing)) {
          existing.push(...parts);
        } else {
          flags[key] = parts;
        }
      } else {
        flags[key] = value;
      }
      continue;
    }

    if (!command) {
      command = token;
    } else {
      positionals.push(token);
    }
  }

  return { command, positionals, flags };
}

function getStringFlag(
  flags: ParsedCliArgs['flags'],
  key: string
): string | undefined {
  const val = flags[key];
  return typeof val === 'string' ? val : undefined;
}

function getBoolFlag(flags: ParsedCliArgs['flags'], key: string): boolean {
  return flags[key] === true;
}

function getNumberFlag(
  flags: ParsedCliArgs['flags'],
  key: string
): number | undefined {
  const raw = getStringFlag(flags, key);
  if (raw === undefined) {
    return undefined;
  }
  const num = Number(raw);
  if (!Number.isFinite(num)) {
    throw new Error(`Flag --${key} must be a finite number (got "${raw}")`);
  }
  return num;
}

function getTagsFlag(flags: ParsedCliArgs['flags']): string[] {
  const val = flags.tag;
  if (Array.isArray(val)) {
    return val;
  }
  if (typeof val === 'string') {
    return val
      .split(',')
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
  }
  return [];
}

function formatBytes(bytes: number | undefined): string {
  if (!bytes || bytes <= 0) {
    return '-';
  }
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let idx = 0;
  let value = bytes;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx++;
  }
  return `${value >= 10 || idx === 0 ? value.toFixed(0) : value.toFixed(1)}${units[idx]}`;
}

function formatTable(headers: string[], rows: string[][]): string {
  const widths = headers.map((h, i) => {
    let max = h.length;
    for (const row of rows) {
      const cell = row[i] ?? '';
      if (cell.length > max) {
        max = cell.length;
      }
    }
    return max;
  });

  const renderRow = (cells: string[]): string =>
    cells.map((cell, i) => cell.padEnd(widths[i])).join('  ');

  const sep = widths.map((w) => '-'.repeat(w)).join('  ');
  return [renderRow(headers), sep, ...rows.map(renderRow)].join('\n');
}

/**
 * Formats subscribed worker nodes as a readable terminal table.
 */
export function formatNodesTable(workers: WorkerRecord[]): string {
  if (workers.length === 0) {
    return 'No worker nodes connected.';
  }

  const headers = [
    'ID',
    'NAME',
    'STATUS',
    'GPU',
    'CORES',
    'RAM',
    'DISK',
    'NPU',
    'CPU/GPU GFLOPS',
    'RTT',
    'RATE',
    'GOAL',
    'DONE/FAIL',
    'TAGS'
  ];

  const rows = workers.map((w) => {
    const c = w.capabilities;
    const gpuLabel = c.webgpu
      ? `${c.gpuVendor || 'unknown'}/${c.gpuRenderer || 'unknown'}${c.shaderF16 ? ' (f16)' : ''}`
      : c.gpuRenderer
        ? `${c.gpuVendor || 'unknown'}/${c.gpuRenderer}`
        : 'none';
    const diskLabel =
      c.diskAvailableBytes !== undefined || c.diskQuotaBytes !== undefined
        ? `${formatBytes(c.diskAvailableBytes)}/${formatBytes(c.diskQuotaBytes)}`
        : c.opfs
          ? 'opfs'
          : '-';
    const npuLabel = c.npu ? c.npuBackend || 'yes' : 'no';
    const cpuG = c.cpuGflops !== undefined ? c.cpuGflops.toFixed(1) : '-';
    const gpuG = c.gpuGflops !== undefined ? c.gpuGflops.toFixed(1) : '-';
    const ramLabel = c.memoryGb > 0 ? `${c.memoryGb}GB` : '-';
    const rttLabel =
      w.telemetry?.networkRttMs !== undefined
        ? `${Math.round(w.telemetry.networkRttMs)}ms`
        : '-';
    const rateLabel = w.telemetry
      ? `${w.telemetry.tasksPerMin.toFixed(1)}/m (${w.telemetry.activeLanes}/${w.telemetry.maxLanes})`
      : '-';
    let goalLabel = '-';
    if (w.goal) {
      const pct = `${Math.round(w.goal.progress * 100)}%`;
      const units =
        w.goal.unitsDone !== undefined && w.goal.unitsTotal !== undefined
          ? ` ${w.goal.unitsDone}/${w.goal.unitsTotal}${w.goal.unitLabel ? ` ${w.goal.unitLabel}` : ''}`
          : '';
      const stage = w.goal.stage ? ` ${w.goal.stage}` : '';
      goalLabel = `${pct}${units}${stage}`;
    }
    return [
      w.id,
      w.name ?? '-',
      w.status,
      gpuLabel,
      String(c.cores),
      ramLabel,
      diskLabel,
      npuLabel,
      `${cpuG}/${gpuG}`,
      rttLabel,
      rateLabel,
      goalLabel,
      `${w.completedTasks}/${w.failedTasks}`,
      c.tags.length > 0 ? c.tags.join(',') : '-'
    ];
  });

  return formatTable(headers, rows);
}

/**
 * Formats worker telemetry samples as a readable terminal table.
 */
export function formatTelemetryTable(
  workerId: string,
  samples: WorkerTelemetryRecord[]
): string {
  if (samples.length === 0) {
    return `No telemetry samples recorded for worker ${workerId}.`;
  }

  const headers = [
    'Timestamp',
    'Conn',
    'Lanes',
    'CPU%',
    'Heap MB',
    'Tasks/min',
    'Avg ms',
    'P95 ms',
    'RTT ms',
    'Battery',
    'Goal'
  ];

  const rows = samples.map((s) => {
    const t = s.telemetry;
    const tsLabel = new Date(s.sampledAt).toISOString().replace('T', ' ').slice(0, 19);
    const cpuLabel = t.cpuLoadPct !== undefined ? `${t.cpuLoadPct.toFixed(1)}%` : '-';
    const heapLabel =
      t.heapUsedMb !== undefined
        ? t.heapTotalMb !== undefined
          ? `${t.heapUsedMb.toFixed(0)}/${t.heapTotalMb.toFixed(0)}`
          : t.heapUsedMb.toFixed(0)
        : '-';
    const p95Label = t.p95TaskMs !== undefined ? t.p95TaskMs.toFixed(1) : '-';
    const rttLabel = t.networkRttMs !== undefined ? t.networkRttMs.toFixed(1) : '-';
    const batteryLabel =
      t.batteryLevel !== undefined
        ? `${Math.round(t.batteryLevel * 100)}%${t.batteryCharging ? '+' : ''}`
        : '-';
    let goalLabel = '-';
    if (s.goal) {
      const pct = `${Math.round(s.goal.progress * 100)}%`;
      const units =
        s.goal.unitsDone !== undefined && s.goal.unitsTotal !== undefined
          ? ` ${s.goal.unitsDone}/${s.goal.unitsTotal}${s.goal.unitLabel ? ` ${s.goal.unitLabel}` : ''}`
          : '';
      const stage = s.goal.stage ? ` ${s.goal.stage}` : '';
      const eta = s.goal.etaMs !== undefined ? ` eta=${formatDurationMs(s.goal.etaMs)}` : '';
      goalLabel = `${pct}${units}${stage}${eta}`;
    }
    return [
      tsLabel,
      t.connectionState,
      `${t.activeLanes}/${t.maxLanes}`,
      cpuLabel,
      heapLabel,
      t.tasksPerMin.toFixed(2),
      t.avgTaskMs.toFixed(1),
      p95Label,
      rttLabel,
      batteryLabel,
      goalLabel
    ];
  });

  return `Telemetry for ${workerId} (${samples.length} sample(s))\n${formatTable(headers, rows)}`;
}

export interface MetricsSummary {
  totalExecutions?: number;
  completed?: number;
  completedTasks?: number;
  failed?: number;
  failedTasks?: number;
  expired?: number;
  totalTasks?: number;
  totalComputeMs?: number;
  avgMs?: number;
  avgDurationMs?: number;
  p50Ms?: number;
  p95Ms?: number;
  p95DurationMs?: number;
  tasksPerMin?: number;
  tasksPerMinute?: number;
  activeWorkers?: number;
  totalWorkers?: number;
  since?: number;
  until?: number;
}

export interface DeviceMetricEntry {
  workerId: string;
  workerName?: string;
  name?: string;
  completedTasks?: number;
  completed?: number;
  failedTasks?: number;
  failed?: number;
  expired?: number;
  shareOfWorkPct?: number;
  sharePercent?: number;
  sharePct?: number;
  avgDurationMs?: number;
  avgMs?: number;
  p95DurationMs?: number;
  p95Ms?: number;
  totalComputeMs?: number;
  totalDurationMs?: number;
  tasksPerMinute?: number;
  tasksPerMin?: number;
}

export interface TaskHistoryEntry {
  taskId?: string;
  id?: string | number;
  jobId?: string;
  key?: string;
  taskKey?: string;
  executor?: string;
  workerId?: string;
  workerName?: string;
  status?: string;
  durationMs?: number;
  finishedAt?: number;
  timestamp?: number;
  updatedAt?: number;
}

export interface MetricsPayload {
  summary?: MetricsSummary;
  since?: number;
  until?: number;
  devices?: DeviceMetricEntry[];
  workers?: DeviceMetricEntry[];
  leaderboard?: DeviceMetricEntry[];
  recent?: TaskHistoryEntry[];
  history?: TaskHistoryEntry[];
  tasks?: TaskHistoryEntry[];
}

/**
 * Formats a duration in milliseconds concisely for terminal tables.
 */
export function formatDurationMs(ms: number | undefined): string {
  if (ms === undefined || !Number.isFinite(ms) || ms < 0) {
    return '-';
  }
  if (ms < 1000) {
    return `${Math.round(ms)}ms`;
  }
  const seconds = ms / 1000;
  if (seconds < 60) {
    return `${seconds.toFixed(1)}s`;
  }
  const totalSec = Math.round(seconds);
  const mins = Math.floor(totalSec / 60);
  const remSec = totalSec % 60;
  if (mins < 60) {
    return `${mins}m ${String(remSec).padStart(2, '0')}s`;
  }
  const hours = Math.floor(mins / 60);
  const remMin = mins % 60;
  return `${hours}h ${String(remMin).padStart(2, '0')}m`;
}

/**
 * Parses a `--since` window string into an epoch millisecond timestamp.
 * Supports relative durations (`30m`, `1h`, `24h`, `7d`, `500ms`, `60s`, `2w`),
 * numeric epoch milliseconds, or ISO-8601 date strings.
 */
export function parseDurationSince(val: string, now: number = Date.now()): number {
  const trimmed = val.trim();
  if (trimmed.length === 0) {
    throw new Error('--since value cannot be empty');
  }

  const relMatch = /^(\d+(?:\.\d+)?)(ms|s|m|h|d|w)$/i.exec(trimmed);
  if (relMatch) {
    const amount = Number(relMatch[1]);
    if (!Number.isFinite(amount) || amount < 0) {
      throw new Error(`Invalid duration for --since: "${val}"`);
    }
    const unit = relMatch[2].toLowerCase();
    const mult =
      unit === 'ms'
        ? 1
        : unit === 's'
          ? 1_000
          : unit === 'm'
            ? 60_000
            : unit === 'h'
              ? 3_600_000
              : unit === 'd'
                ? 86_400_000
                : 604_800_000;
    return Math.round(now - amount * mult);
  }

  if (/^\d+$/.test(trimmed)) {
    const epoch = Number(trimmed);
    if (!Number.isFinite(epoch) || epoch < 0) {
      throw new Error(`Invalid epoch timestamp for --since: "${val}"`);
    }
    return Math.round(epoch);
  }

  const parsedDate = Date.parse(trimmed);
  if (Number.isFinite(parsedDate)) {
    return Math.round(parsedDate);
  }

  throw new Error(
    `Invalid --since value "${val}". Use a duration (e.g. 30m, 1h, 24h, 7d), epoch ms, or ISO date.`
  );
}

/**
 * Formats a metrics payload as a summary header plus per-device leaderboard table.
 */
export function formatMetricsReport(payload: MetricsPayload): string {
  const rowsData = payload.devices ?? payload.workers ?? payload.leaderboard ?? [];
  const summary = payload.summary;

  const lines: string[] = [];
  if (summary) {
    const completed = summary.completed ?? summary.completedTasks ?? 0;
    const failed = summary.failed ?? summary.failedTasks ?? 0;
    const totalCompute = formatDurationMs(summary.totalComputeMs);
    const avg = formatDurationMs(summary.avgMs ?? summary.avgDurationMs);
    const p95 = formatDurationMs(summary.p95Ms ?? summary.p95DurationMs);
    const tpmRaw = summary.tasksPerMin ?? summary.tasksPerMinute;
    const tpm =
      tpmRaw !== undefined && Number.isFinite(tpmRaw)
        ? tpmRaw.toFixed(2)
        : '-';
    const windowSince = summary.since ?? payload.since;
    const windowUntil = summary.until ?? payload.until;
    const windowParts: string[] = [];
    if (windowSince !== undefined) {
      windowParts.push(`from ${new Date(windowSince).toISOString()}`);
    }
    if (windowUntil !== undefined) {
      windowParts.push(`to ${new Date(windowUntil).toISOString()}`);
    }
    const windowLabel = windowParts.length > 0 ? ` (${windowParts.join(' ')})` : '';
    lines.push(`Metrics Summary${windowLabel}`);
    lines.push(
      `  Completed: ${completed}  Failed: ${failed}  Avg: ${avg}  P95: ${p95}  Total Compute: ${totalCompute}  Rate: ${tpm} tasks/min`
    );
    lines.push('');
  }

  if (rowsData.length === 0) {
    lines.push('No device metrics recorded.');
    return lines.join('\n');
  }

  const headers = [
    'Device',
    'Completed',
    'Failed',
    'Share %',
    'Avg ms',
    'P95 ms',
    'Total Compute',
    'Tasks/min'
  ];

  const rows = rowsData.map((w) => {
    const deviceName = w.workerName ?? w.name ?? w.workerId;
    const completed = w.completed ?? w.completedTasks ?? 0;
    const failed = w.failed ?? w.failedTasks ?? 0;
    const shareRaw = w.shareOfWorkPct ?? w.sharePercent ?? w.sharePct;
    const shareLabel =
      shareRaw !== undefined && Number.isFinite(shareRaw) ? `${shareRaw.toFixed(1)}%` : '-';
    const avgRaw = w.avgMs ?? w.avgDurationMs;
    const p95Raw = w.p95Ms ?? w.p95DurationMs;
    const avgLabel =
      avgRaw !== undefined && Number.isFinite(avgRaw) ? avgRaw.toFixed(1) : '-';
    const p95Label =
      p95Raw !== undefined && Number.isFinite(p95Raw) ? p95Raw.toFixed(1) : '-';
    const totalComputeLabel = formatDurationMs(w.totalComputeMs ?? w.totalDurationMs);
    const tpmRaw = w.tasksPerMin ?? w.tasksPerMinute;
    const tpmLabel =
      tpmRaw !== undefined && Number.isFinite(tpmRaw) ? tpmRaw.toFixed(2) : '-';
    return [
      deviceName,
      String(completed),
      String(failed),
      shareLabel,
      avgLabel,
      p95Label,
      totalComputeLabel,
      tpmLabel
    ];
  });

  lines.push(formatTable(headers, rows));
  return lines.join('\n');
}

/**
 * Formats chronological task execution history rows as a terminal table.
 */
export function formatHistoryTable(entries: TaskHistoryEntry[]): string {
  if (entries.length === 0) {
    return 'No task history found.';
  }

  const headers = [
    'Timestamp',
    'Device',
    'Executor',
    'Task',
    'Status',
    'Duration ms'
  ];

  const rows = entries.map((e) => {
    const tsRaw = e.finishedAt ?? e.timestamp ?? e.updatedAt;
    const tsLabel =
      tsRaw !== undefined && Number.isFinite(tsRaw)
        ? new Date(tsRaw).toISOString().replace('T', ' ').slice(0, 19)
        : '-';
    const deviceLabel = e.workerName ?? e.workerId ?? '-';
    const executorLabel = e.executor ?? '-';
    const taskLabel = String(e.taskKey ?? e.key ?? e.taskId ?? e.id ?? '-');
    const statusLabel = e.status ?? '-';
    const durLabel =
      e.durationMs !== undefined && Number.isFinite(e.durationMs)
        ? e.durationMs.toFixed(1)
        : '-';
    return [tsLabel, deviceLabel, executorLabel, taskLabel, statusLabel, durLabel];
  });

  return formatTable(headers, rows);
}

/**
 * Formats recorded diagnostic events as a readable terminal table.
 */
export function formatDiagnosticsTable(events: DiagnosticEventRecord[]): string {
  if (events.length === 0) {
    return 'No diagnostic events recorded.';
  }

  const headers = [
    'Timestamp',
    'Level',
    'Source',
    'Category',
    'Worker',
    'Message'
  ];

  const rows = events.map((ev) => {
    const tsLabel = Number.isFinite(ev.timestamp)
      ? new Date(ev.timestamp).toISOString().replace('T', ' ').slice(0, 19)
      : '-';
    const message = ev.message.replace(/\s+/g, ' ').trim();
    return [
      tsLabel,
      ev.level,
      ev.source,
      ev.category,
      ev.workerId ?? '-',
      message
    ];
  });

  return formatTable(headers, rows);
}

/**
 * Formats jobs as a readable terminal table.
 */
export function formatJobsTable(jobs: JobRecord[]): string {
  if (jobs.length === 0) {
    return 'No jobs found.';
  }

  const headers = [
    'ID',
    'NAME',
    'STATUS',
    'TOTAL',
    'PEND',
    'LEASE',
    'DONE',
    'FAIL',
    'CANCEL'
  ];

  const rows = jobs.map((j) => [
    j.id,
    j.name,
    j.status,
    String(j.totalTasks),
    String(j.pendingTasks),
    String(j.leasedTasks),
    String(j.completedTasks),
    String(j.failedTasks),
    String(j.cancelledTasks)
  ]);

  return formatTable(headers, rows);
}

/**
 * Builds a single-task JobSpec from CLI quick-enqueue flags.
 */
export function buildJobSpecFromFlags(flags: ParsedCliArgs['flags']): JobSpec {
  const name = getStringFlag(flags, 'name');
  if (!name) {
    throw new Error('enqueue requires either <file.json | -> or --name');
  }

  const executor = getStringFlag(flags, 'executor') as ExecutorKind | undefined;
  if (!executor) {
    throw new Error('enqueue requires --executor (js-module|wasm-kernel|webgpu-compute|onnx-runtime|builtin-demo)');
  }

  const payloadRaw = getStringFlag(flags, 'payload') ?? '{}';
  let payload: unknown;
  try {
    payload = JSON.parse(payloadRaw);
  } catch {
    throw new Error(`Invalid JSON for --payload: ${payloadRaw}`);
  }
  if (typeof payload !== 'object' || payload === null || Array.isArray(payload)) {
    throw new Error('--payload must be a JSON object');
  }

  const requirements: TaskRequirements = {};
  if (getBoolFlag(flags, 'require-webgpu')) requirements.webgpu = true;
  if (getBoolFlag(flags, 'require-f16')) requirements.shaderF16 = true;
  if (getBoolFlag(flags, 'require-wasm-simd')) requirements.wasmSimd = true;
  if (getBoolFlag(flags, 'require-npu')) requirements.npu = true;

  const minCores = getNumberFlag(flags, 'min-cores');
  if (minCores !== undefined) requirements.minCores = minCores;

  const minRam = getNumberFlag(flags, 'min-ram');
  if (minRam !== undefined) requirements.minMemoryGb = minRam;

  const minBufferBytes = getNumberFlag(flags, 'min-buffer-bytes');
  if (minBufferBytes !== undefined) requirements.minBufferBytes = minBufferBytes;

  const minDiskBytes = getNumberFlag(flags, 'min-disk-bytes');
  if (minDiskBytes !== undefined) requirements.minDiskBytes = minDiskBytes;

  const minCpuGflops = getNumberFlag(flags, 'min-cpu-gflops');
  if (minCpuGflops !== undefined) requirements.minCpuGflops = minCpuGflops;

  const minGpuGflops = getNumberFlag(flags, 'min-gpu-gflops');
  if (minGpuGflops !== undefined) requirements.minGpuGflops = minGpuGflops;

  const tags = getTagsFlag(flags);
  if (tags.length > 0) requirements.tags = tags;

  const priority = getNumberFlag(flags, 'priority');
  const maxAttempts = getNumberFlag(flags, 'max-attempts');
  const timeoutMs = getNumberFlag(flags, 'timeout-ms');
  const entrypoint = getStringFlag(flags, 'entrypoint');

  const spec: JobSpec = {
    name,
    priority,
    tasks: [
      {
        executor,
        entrypoint,
        payload: payload as Record<string, unknown>,
        requirements: Object.keys(requirements).length > 0 ? requirements : undefined,
        priority,
        maxAttempts,
        timeoutMs
      }
    ]
  };

  const validated = validateJobSpec(spec);
  if (!validated.ok) {
    throw new Error(validated.error);
  }
  return validated.value;
}

const HELP_TEXT = `TabGrid AI-First CLI

Usage:
  tabgrid <command> [options]

Global Options:
  --url <url>        Coordinator base URL (env TABGRID_URL, default http://127.0.0.1:8765)
  --insecure         Disable TLS certificate verification (env TABGRID_INSECURE=1)
  --json             Emit structured JSON output
  -h, --help         Show this help text

Commands:
  serve              Start the coordinator HTTP/HTTPS/SSE server
                     [--port 8765] [--host 0.0.0.0] [--db ./tabgrid.db]
                     [--assets ./assets] [--ui ./packages/ui/dist] [--coop-coep]
                     [--cors-origin *] [--reaper-interval-ms 5000]
                     [--trust-proxy] [--tls-cert <path> --tls-key <path>] [--https-port 8443]
  join               Subscribe this terminal machine as a worker node
                     (alias: subscribe)
                     [--url http://127.0.0.1:8765] [--name <host>]
                     [--concurrency 1] [--gpu-concurrency <n>] [--tag <t>]
                     [--no-benchmark] [--insecure] [--json]
  nodes              List connected/registered worker nodes and capabilities
  telemetry <id>     Show recent runner performance & goal telemetry for a worker
                     [--since 1h|24h|7d|<ms>] [--limit 50] [--json]
  metrics            Show historical cluster summary and per-device leaderboard
                     [--since 1h|24h|7d|<ms>] [--worker <id>] [--job <id>]
                     [--limit 20] [--json]
  history            Show chronological task execution history ledger
                     [--limit 50] [--worker <id>] [--job <id>]
                     [--since 24h] [--json]
  errors             Show unified diagnostic and error events
                     (alias: diagnostics)
                     [--source ui|cli|engine|executor|coordinator]
                     [--level info|warn|error] [--worker <id>]
                     [--since 24h] [--limit 50] [--json]
  reload             Broadcast a remote reload event to connected clients
                     [--worker <id>] [--reason "..."] [--json]
  enqueue <file|->   Submit a JobSpec JSON file (or stdin with '-')
                     Or quick single-task flags:
                     --name <str> --executor <js-module|wasm-kernel|webgpu-compute|onnx-runtime|builtin-demo>
                     [--entrypoint <url>] [--payload <json>]
                     [--require-webgpu] [--require-f16] [--require-wasm-simd] [--require-npu]
                     [--min-cores N] [--min-ram N] [--min-buffer-bytes N] [--min-disk-bytes N]
                     [--min-cpu-gflops N] [--min-gpu-gflops N] [--tag <t>]
                     [--wait] [--timeout 300] [--poll 1000]
  jobs               List all jobs
  status <jobId>     Inspect job status and tasks
  wait <jobId>       Wait until job completes, fails, or is cancelled
                     [--timeout 300] [--poll 1000]
  results <jobId>    Fetch task results [--out <file.jsonl>]
  cancel <jobId>     Cancel a job
`;

export interface CliIo {
  stdout(line: string): void;
  stderr(line: string): void;
  readStdin(): Promise<string>;
  fetchFn?: typeof fetch;
  env?: NodeJS.ProcessEnv;
}

function defaultReadStdin(): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    process.stdin.on('data', (chunk) => {
      chunks.push(typeof chunk === 'string' ? Buffer.from(chunk) : chunk);
    });
    process.stdin.on('end', () => {
      resolve(Buffer.concat(chunks).toString('utf8'));
    });
    process.stdin.on('error', reject);
  });
}

function isTerminalJobStatus(status: JobRecord['status']): boolean {
  return status === 'completed' || status === 'failed' || status === 'cancelled';
}

async function fetchJson<T>(
  fetchFn: typeof fetch,
  url: string,
  init?: RequestInit
): Promise<T> {
  const res = await fetchFn(url, init);
  const text = await res.text();
  let parsed: unknown = undefined;
  if (text.length > 0) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = text;
    }
  }
  if (!res.ok) {
    const errMsg =
      typeof parsed === 'object' &&
      parsed !== null &&
      'error' in parsed &&
      typeof (parsed as { error: unknown }).error === 'string'
        ? (parsed as { error: string }).error
        : `HTTP ${res.status} ${res.statusText}`;
    throw new Error(errMsg);
  }
  return parsed as T;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForJobTerminal(
  fetchFn: typeof fetch,
  baseUrl: string,
  jobId: string,
  timeoutSec: number,
  pollMs: number,
  jsonMode: boolean,
  io: CliIo
): Promise<number> {
  const deadline = Date.now() + timeoutSec * 1000;

  while (true) {
    const data = await fetchJson<{ job: JobRecord; tasks: TaskRecord[] }>(
      fetchFn,
      `${baseUrl}/api/jobs/${encodeURIComponent(jobId)}`
    );

    if (isTerminalJobStatus(data.job.status)) {
      if (jsonMode) {
        io.stdout(JSON.stringify(data));
      } else {
        io.stdout(
          `Job ${data.job.id} finished with status "${data.job.status}" (done=${data.job.completedTasks}/${data.job.totalTasks}, failed=${data.job.failedTasks}).`
        );
      }
      return data.job.status === 'completed' ? 0 : 1;
    }

    if (Date.now() >= deadline) {
      if (jsonMode) {
        io.stdout(JSON.stringify({ ...data, timedOut: true }));
      } else {
        io.stderr(
          `Timed out after ${timeoutSec}s waiting for job ${jobId} (status: ${data.job.status}).`
        );
      }
      return 1;
    }

    const remaining = Math.max(0, deadline - Date.now());
    await sleep(Math.min(pollMs, remaining));
  }
}

/**
 * Executes the TabGrid CLI and returns a process exit code.
 */
export async function runCli(
  argv: string[],
  io: CliIo = {
    stdout: (line) => process.stdout.write(line + '\n'),
    stderr: (line) => process.stderr.write(line + '\n'),
    readStdin: defaultReadStdin
  }
): Promise<number> {
  const env = io.env ?? process.env;
  const fetchFn = io.fetchFn ?? fetch;

  const ddIdx = argv.indexOf('--');
  const flagSlice = ddIdx === -1 ? argv : argv.slice(0, ddIdx);
  const rawJsonMode = flagSlice.some(
    (token) => token === '--json' || token === '--json=true' || token === '--json=1'
  );

  let parsed: ParsedCliArgs;
  try {
    parsed = parseCliArgs(argv);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    if (rawJsonMode) {
      io.stdout(JSON.stringify({ ok: false, error: message }));
    } else {
      io.stderr(message);
    }
    return 1;
  }

  const jsonMode = getBoolFlag(parsed.flags, 'json');
  const rawEnvInsecure = env.TABGRID_INSECURE?.trim().toLowerCase();
  const insecure =
    parsed.flags.insecure !== undefined
      ? getBoolFlag(parsed.flags, 'insecure')
      : rawEnvInsecure === '1' || rawEnvInsecure === 'true';
  const baseUrl = (
    getStringFlag(parsed.flags, 'url') ??
    env.TABGRID_URL ??
    'http://127.0.0.1:8765'
  ).replace(/\/+$/, '');

  if (getBoolFlag(parsed.flags, 'help') || !parsed.command || parsed.command === 'help') {
    if (jsonMode) {
      io.stdout(
        JSON.stringify({
        commands: [
          'serve',
          'join',
          'subscribe',
          'nodes',
          'telemetry',
          'metrics',
          'history',
          'errors',
          'diagnostics',
          'reload',
          'enqueue',
          'jobs',
          'status',
          'wait',
          'results',
          'cancel'
        ],
          url: baseUrl
        })
      );
    } else {
      io.stdout(HELP_TEXT.trimEnd());
    }
    return 0;
  }

  if (insecure) {
    process.env.NODE_TLS_REJECT_UNAUTHORIZED = '0';
  }

  try {
    switch (parsed.command) {
      case 'serve': {
        const rawEnvPort = env.TABGRID_PORT?.trim();
        const port =
          getNumberFlag(parsed.flags, 'port') ??
          (rawEnvPort !== undefined && rawEnvPort.length > 0 ? Number(rawEnvPort) : 8765);
        if (!Number.isInteger(port) || port < 0 || port > 65535) {
          throw new Error(
            `Invalid port (${String(port)}). Must be an integer between 0 and 65535.`
          );
        }
        const host = getStringFlag(parsed.flags, 'host') ?? env.TABGRID_HOST ?? '0.0.0.0';
        const dbPath = getStringFlag(parsed.flags, 'db') ?? env.TABGRID_DB ?? './tabgrid.db';
        const assetsDir =
          getStringFlag(parsed.flags, 'assets') ?? env.TABGRID_ASSETS ?? './assets';
        const uiDistDir =
          getStringFlag(parsed.flags, 'ui') ?? env.TABGRID_UI ?? './packages/ui/dist';
        const crossOriginIsolation = getBoolFlag(parsed.flags, 'coop-coep');
        const rawEnvTrustProxy = env.TABGRID_TRUST_PROXY?.trim().toLowerCase();
        const trustProxy =
          parsed.flags['trust-proxy'] !== undefined
            ? getBoolFlag(parsed.flags, 'trust-proxy')
            : rawEnvTrustProxy === 'true' || rawEnvTrustProxy === '1';
        const corsOrigin = getStringFlag(parsed.flags, 'cors-origin') ?? '*';
        const reaperIntervalMs = getNumberFlag(parsed.flags, 'reaper-interval-ms');
        const tlsCert = getStringFlag(parsed.flags, 'tls-cert') ?? env.TABGRID_TLS_CERT;
        const tlsKey = getStringFlag(parsed.flags, 'tls-key') ?? env.TABGRID_TLS_KEY;
        const rawEnvHttpsPort = env.TABGRID_HTTPS_PORT?.trim();
        const httpsPortFlag =
          getNumberFlag(parsed.flags, 'https-port') ??
          (rawEnvHttpsPort !== undefined && rawEnvHttpsPort.length > 0
            ? Number(rawEnvHttpsPort)
            : undefined);

        if ((tlsCert && !tlsKey) || (!tlsCert && tlsKey)) {
          throw new Error('--tls-cert and --tls-key must be provided together');
        }
        if (
          httpsPortFlag !== undefined &&
          (!Number.isInteger(httpsPortFlag) || httpsPortFlag < 0 || httpsPortFlag > 65535)
        ) {
          throw new Error('--https-port must be an integer between 0 and 65535');
        }

        const tls =
          tlsCert && tlsKey
            ? {
                certPath: path.resolve(tlsCert),
                keyPath: path.resolve(tlsKey),
                ...(httpsPortFlag !== undefined ? { httpsPort: httpsPortFlag } : {})
              }
            : undefined;

        const store = new GridStore(dbPath);
        let coord: ReturnType<typeof createCoordinatorServer>;
        let url: string;
        try {
          coord = createCoordinatorServer({
            store,
            assetsDir: path.resolve(assetsDir),
            uiDistDir: path.resolve(uiDistDir),
            corsOrigin,
            crossOriginIsolation,
            trustProxy,
            reaperIntervalMs,
            ...(tls ? { tls } : {})
          });

          url = await coord.start(port, host);
        } catch (err) {
          store.close();
          throw err;
        }
        const httpsUrl = coord.httpsUrl;
        if (jsonMode) {
          io.stdout(
            JSON.stringify({
              ok: true,
              url,
              ...(httpsUrl ? { httpsUrl } : {}),
              host,
              port,
              ...(httpsUrl && httpsPortFlag !== undefined ? { httpsPort: httpsPortFlag } : {}),
              db: path.resolve(dbPath),
              assetsDir: path.resolve(assetsDir),
              uiDistDir: path.resolve(uiDistDir)
            })
          );
        } else if (httpsUrl) {
          io.stdout(
            `TabGrid coordinator listening on ${url} and ${httpsUrl} (db: ${path.resolve(dbPath)})`
          );
        } else {
          io.stdout(`TabGrid coordinator listening on ${url} (db: ${path.resolve(dbPath)})`);
        }

        await new Promise<void>((resolve) => {
          let stopping = false;
          const shutdown = (): void => {
            if (stopping) {
              return;
            }
            stopping = true;
            process.removeListener('SIGINT', shutdown);
            process.removeListener('SIGTERM', shutdown);
            void coord
              .stop()
              .catch(() => {})
              .finally(() => {
                store.close();
                resolve();
              });
          };
          process.on('SIGINT', shutdown);
          process.on('SIGTERM', shutdown);
        });
        return 0;
      }

      case 'join':
      case 'subscribe': {
        const name = getStringFlag(parsed.flags, 'name');
        const concurrency = getNumberFlag(parsed.flags, 'concurrency');
        if (
          concurrency !== undefined &&
          (!Number.isInteger(concurrency) || concurrency < 1)
        ) {
          throw new Error('--concurrency must be an integer >= 1');
        }
        const gpuConcurrency = getNumberFlag(parsed.flags, 'gpu-concurrency');
        if (
          gpuConcurrency !== undefined &&
          (!Number.isInteger(gpuConcurrency) || gpuConcurrency < 0)
        ) {
          throw new Error('--gpu-concurrency must be an integer >= 0');
        }
        const tags = getTagsFlag(parsed.flags);
        const runBenchmark = !getBoolFlag(parsed.flags, 'no-benchmark');
        await runTerminalWorker({
          url: baseUrl,
          name,
          concurrency,
          gpuConcurrency,
          tags: tags.length > 0 ? tags : undefined,
          runBenchmark,
          json: jsonMode,
          stdout: io.stdout
        });
        return 0;
      }

      case 'nodes': {
        const data = await fetchJson<{ workers: WorkerRecord[] }>(
          fetchFn,
          `${baseUrl}/api/workers`
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          io.stdout(formatNodesTable(data.workers));
        }
        return 0;
      }

      case 'telemetry': {
        const workerId = parsed.positionals[0];
        if (!workerId) {
          throw new Error('telemetry requires <workerId>');
        }
        const params = new URLSearchParams();
        const sinceRaw = getStringFlag(parsed.flags, 'since');
        if (sinceRaw !== undefined) {
          params.set('since', String(parseDurationSince(sinceRaw)));
        }
        const limit = getNumberFlag(parsed.flags, 'limit') ?? 50;
        params.set('limit', String(Math.max(1, Math.floor(limit))));

        const query = params.toString();
        const data = await fetchJson<{ workerId: string; samples: WorkerTelemetryRecord[] }>(
          fetchFn,
          `${baseUrl}/api/workers/${encodeURIComponent(workerId)}/telemetry${query ? `?${query}` : ''}`
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          io.stdout(formatTelemetryTable(data.workerId, data.samples));
        }
        return 0;
      }

      case 'metrics': {
        const params = new URLSearchParams();
        const sinceRaw = getStringFlag(parsed.flags, 'since');
        if (sinceRaw !== undefined) {
          params.set('since', String(parseDurationSince(sinceRaw)));
        }
        const workerId = getStringFlag(parsed.flags, 'worker');
        if (workerId !== undefined) {
          params.set('workerId', workerId);
        }
        const jobId = getStringFlag(parsed.flags, 'job');
        if (jobId !== undefined) {
          params.set('jobId', jobId);
        }
        const limit = getNumberFlag(parsed.flags, 'limit') ?? 20;
        params.set('limit', String(Math.max(1, Math.floor(limit))));

        const query = params.toString();
        const data = await fetchJson<MetricsPayload>(
          fetchFn,
          `${baseUrl}/api/metrics${query ? `?${query}` : ''}`
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          io.stdout(formatMetricsReport(data));
        }
        return 0;
      }

      case 'history': {
        const params = new URLSearchParams();
        const sinceRaw = getStringFlag(parsed.flags, 'since');
        if (sinceRaw !== undefined) {
          params.set('since', String(parseDurationSince(sinceRaw)));
        }
        const workerId = getStringFlag(parsed.flags, 'worker');
        if (workerId !== undefined) {
          params.set('workerId', workerId);
        }
        const jobId = getStringFlag(parsed.flags, 'job');
        if (jobId !== undefined) {
          params.set('jobId', jobId);
        }
        const limit = getNumberFlag(parsed.flags, 'limit') ?? 50;
        params.set('limit', String(Math.max(1, Math.floor(limit))));

        const query = params.toString();
        const data = await fetchJson<MetricsPayload>(
          fetchFn,
          `${baseUrl}/api/metrics${query ? `?${query}` : ''}`
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          io.stdout(formatHistoryTable(data.recent ?? data.history ?? data.tasks ?? []));
        }
        return 0;
      }

      case 'errors':
      case 'diagnostics': {
        const params = new URLSearchParams();
        const source = getStringFlag(parsed.flags, 'source');
        if (source !== undefined) {
          params.set('source', source.trim().toLowerCase());
        }
        const level = getStringFlag(parsed.flags, 'level');
        if (level !== undefined) {
          params.set('level', level.trim().toLowerCase());
        }
        const workerId = getStringFlag(parsed.flags, 'worker');
        if (workerId !== undefined) {
          params.set('workerId', workerId);
        }
        const sinceRaw = getStringFlag(parsed.flags, 'since');
        if (sinceRaw !== undefined) {
          params.set('since', String(parseDurationSince(sinceRaw)));
        }
        const limit = getNumberFlag(parsed.flags, 'limit') ?? 50;
        params.set('limit', String(Math.max(0, Math.min(500, Math.floor(limit)))));

        const query = params.toString();
        const data = await fetchJson<{ events: DiagnosticEventRecord[] }>(
          fetchFn,
          `${baseUrl}/api/diagnostics${query ? `?${query}` : ''}`
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          io.stdout(formatDiagnosticsTable(data.events));
        }
        return 0;
      }

      case 'reload': {
        const workerId = getStringFlag(parsed.flags, 'worker');
        const reason = getStringFlag(parsed.flags, 'reason');
        const payload: Record<string, string> = {};
        if (workerId !== undefined) {
          payload.workerId = workerId;
        }
        if (reason !== undefined) {
          payload.reason = reason;
        }
        const data = await fetchJson<WorkerReloadResponse>(
          fetchFn,
          `${baseUrl}/api/workers/reload`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
          }
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          const target = data.workerId ? `worker ${data.workerId}` : 'all connected clients';
          const reasonSuffix = data.reason ? ` (${data.reason})` : '';
          io.stdout(
            `Reload requested for ${target} – buildVersion=${data.buildVersion}${reasonSuffix}.`
          );
        }
        return 0;
      }

      case 'enqueue': {
        const shouldWait = getBoolFlag(parsed.flags, 'wait');
        const timeoutSec = getNumberFlag(parsed.flags, 'timeout') ?? 300;
        const pollMs = getNumberFlag(parsed.flags, 'poll') ?? 1000;
        if (shouldWait && (!Number.isFinite(pollMs) || pollMs < 10)) {
          throw new Error('--poll must be a finite number >= 10');
        }

        const target = parsed.positionals[0];
        let spec: JobSpec;
        if (target) {
          const raw =
            target === '-'
              ? await io.readStdin()
              : await readFile(path.resolve(target), 'utf8');
          let json: unknown;
          try {
            json = JSON.parse(raw);
          } catch {
            throw new Error(`Invalid JSON in ${target === '-' ? 'stdin' : target}`);
          }
          const validated = validateJobSpec(json);
          if (!validated.ok) {
            throw new Error(validated.error);
          }
          spec = validated.value;
        } else {
          spec = buildJobSpecFromFlags(parsed.flags);
        }

        const created = await fetchJson<{ job: JobRecord; tasks: TaskRecord[] }>(
          fetchFn,
          `${baseUrl}/api/jobs`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(spec)
          }
        );

        if (shouldWait) {
          if (!jsonMode) {
            io.stdout(
              `Enqueued job ${created.job.id} (${created.job.name}) with ${created.tasks.length} task(s).`
            );
          }
          return await waitForJobTerminal(
            fetchFn,
            baseUrl,
            created.job.id,
            timeoutSec,
            pollMs,
            jsonMode,
            io
          );
        }

        if (jsonMode) {
          io.stdout(JSON.stringify(created));
        } else {
          io.stdout(
            `Enqueued job ${created.job.id} (${created.job.name}) with ${created.tasks.length} task(s).`
          );
        }
        return 0;
      }

      case 'jobs': {
        const data = await fetchJson<{ jobs: JobRecord[] }>(
          fetchFn,
          `${baseUrl}/api/jobs`
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          io.stdout(formatJobsTable(data.jobs));
        }
        return 0;
      }

      case 'status': {
        const jobId = parsed.positionals[0];
        if (!jobId) {
          throw new Error('status requires <jobId>');
        }
        const data = await fetchJson<{ job: JobRecord; tasks: TaskRecord[] }>(
          fetchFn,
          `${baseUrl}/api/jobs/${encodeURIComponent(jobId)}`
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          const j = data.job;
          io.stdout(
            `${j.id}  ${j.name}  [${j.status}]  total=${j.totalTasks} pending=${j.pendingTasks} leased=${j.leasedTasks} done=${j.completedTasks} failed=${j.failedTasks} cancelled=${j.cancelledTasks}`
          );
          for (const t of data.tasks) {
            if (!t.checkpoint && !t.goal && t.status !== 'leased') {
              continue;
            }
            const parts: string[] = [`  task=${t.key}`, `[${t.status}]`];
            if (t.workerId) {
              parts.push(`worker=${t.workerId}`);
            }
            parts.push(`progress=${Math.round(t.progress * 100)}%`);
            if (t.checkpoint) {
              parts.push(`ckpt #${t.checkpoint.seq}`);
              if (
                t.checkpoint.unitsDone !== undefined &&
                t.checkpoint.unitsTotal !== undefined
              ) {
                parts.push(`units=${t.checkpoint.unitsDone}/${t.checkpoint.unitsTotal}`);
              }
              if (t.checkpoint.stage) {
                parts.push(`stage=${t.checkpoint.stage}`);
              }
            }
            if (t.resumedFromCheckpoint) {
              parts.push('(resumed)');
            }
            if (t.goal?.etaMs !== undefined) {
              parts.push(`eta=${formatDurationMs(t.goal.etaMs)}`);
            }
            io.stdout(parts.join('  '));
          }
        }
        return 0;
      }

      case 'wait': {
        const jobId = parsed.positionals[0];
        if (!jobId) {
          throw new Error('wait requires <jobId>');
        }
        const timeoutSec = getNumberFlag(parsed.flags, 'timeout') ?? 300;
        const pollMs = getNumberFlag(parsed.flags, 'poll') ?? 1000;
        if (!Number.isFinite(pollMs) || pollMs < 10) {
          throw new Error('--poll must be a finite number >= 10');
        }
        return await waitForJobTerminal(
          fetchFn,
          baseUrl,
          jobId,
          timeoutSec,
          pollMs,
          jsonMode,
          io
        );
      }

      case 'results': {
        const jobId = parsed.positionals[0];
        if (!jobId) {
          throw new Error('results requires <jobId>');
        }
        const data = await fetchJson<{
          jobId: string;
          status: JobRecord['status'];
          results: Array<Record<string, unknown>>;
        }>(fetchFn, `${baseUrl}/api/jobs/${encodeURIComponent(jobId)}/results`);

        const outPath = getStringFlag(parsed.flags, 'out');
        if (outPath) {
          const resolvedOut = path.resolve(outPath);
          const ndjson =
            data.results.length > 0
              ? data.results.map((r) => JSON.stringify(r)).join('\n') + '\n'
              : '';
          await writeFile(resolvedOut, ndjson, 'utf8');
          if (jsonMode) {
            io.stdout(
              JSON.stringify({
                ok: true,
                jobId: data.jobId,
                status: data.status,
                count: data.results.length,
                out: resolvedOut
              })
            );
          } else {
            io.stdout(`Wrote ${data.results.length} result(s) for ${data.jobId} to ${resolvedOut}`);
          }
          return 0;
        }

        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          for (const row of data.results) {
            io.stdout(JSON.stringify(row));
          }
        }
        return 0;
      }

      case 'cancel': {
        const jobId = parsed.positionals[0];
        if (!jobId) {
          throw new Error('cancel requires <jobId>');
        }
        const data = await fetchJson<{ ok: true; job: JobRecord }>(
          fetchFn,
          `${baseUrl}/api/jobs/${encodeURIComponent(jobId)}/cancel`,
          { method: 'POST' }
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          io.stdout(`Cancelled job ${data.job.id} (status: ${data.job.status}).`);
        }
        return 0;
      }

      default:
        throw new Error(`Unknown command "${parsed.command}". Run "tabgrid --help".`);
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    if (jsonMode) {
      io.stdout(JSON.stringify({ ok: false, error: message }));
    } else {
      io.stderr(`Error: ${message}`);
    }
    return 1;
  }
}

function isMainModule(): boolean {
  if (typeof process.argv[1] !== 'string') {
    return false;
  }
  try {
    return (
      realpathSync(path.resolve(process.argv[1])) ===
      realpathSync(fileURLToPath(import.meta.url))
    );
  } catch {
    return (
      path.resolve(process.argv[1]) ===
      path.resolve(fileURLToPath(import.meta.url))
    );
  }
}

const isMain = isMainModule();

if (isMain) {
  runCli(process.argv.slice(2)).then(
    (code) => {
      process.exitCode = code;
    },
    (err: unknown) => {
      process.stderr.write(`${err instanceof Error ? err.message : String(err)}\n`);
      process.exitCode = 1;
    }
  );
}
