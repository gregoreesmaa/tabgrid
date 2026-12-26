#!/usr/bin/env node
import { readFileSync, realpathSync } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  TABGRID_RESTART_EXIT_CODE,
  validateJobSpec,
  type ExecutorKind,
  type JobRecord,
  type JobSpec,
  type TaskLiveLogsResponse,
  type TaskRecord,
  type TaskRequirements,
  type WorkerRecord,
  type WorkerReloadResponse,
  type WorkerTelemetryRecord
} from '@tabgrid/protocol';
import {
  runTerminalWorker,
  type TerminalWorkerOptions
} from './node_worker.js';
import {
  createCoordinatorServer,
  type CoordinatorServerOptions
} from './server.js';
import { GridStore, type DiagnosticEventRecord } from './store.js';

export interface ParsedCliArgs {
  command: string;
  positionals: string[];
  flags: Record<string, string | boolean | string[]>;
}

const BOOLEAN_FLAGS = new Set([
  'json',
  'help',
  'version',
  'wait',
  'force',
  'require-webgpu',
  'require-f16',
  'require-wasm-simd',
  'require-npu',
  'coop-coep',
  'no-benchmark',
  'allow-remote-js-modules',
  'allow-trusted-commands',
  'gpu',
  'trust-proxy',
  'insecure',
  'logs'
]);

const GLOBAL_FLAGS = new Set([
  'url',
  'auth-token',
  'insecure',
  'json',
  'help',
  'version'
]);

const COMMAND_ALLOWED_FLAGS: Record<string, ReadonlySet<string>> = {
  serve: new Set([
    'port',
    'host',
    'db',
    'assets',
    'ui',
    'coop-coep',
    'cors-origin',
    'reaper-interval-ms',
    'trust-proxy',
    'tls-cert',
    'tls-key',
    'https-port'
  ]),
  join: new Set([
    'name',
    'concurrency',
    'gpu-concurrency',
    'tag',
    'no-benchmark',
    'allow-remote-js-modules',
    'allow-trusted-commands',
    'allow-cmd',
    'allowed-command-prefixes',
    'allowed-command-prefix'
  ]),
  subscribe: new Set([
    'name',
    'concurrency',
    'gpu-concurrency',
    'tag',
    'no-benchmark',
    'allow-remote-js-modules',
    'allow-trusted-commands',
    'allow-cmd',
    'allowed-command-prefixes',
    'allowed-command-prefix'
  ]),
  nodes: new Set([]),
  telemetry: new Set(['since', 'limit']),
  metrics: new Set(['since', 'worker', 'job', 'limit']),
  history: new Set(['since', 'worker', 'job', 'limit']),
  errors: new Set(['source', 'level', 'worker', 'since', 'limit']),
  diagnostics: new Set(['source', 'level', 'worker', 'since', 'limit']),
  reload: new Set(['worker', 'reason']),
  enqueue: new Set([
    'name',
    'executor',
    'entrypoint',
    'payload',
    'priority',
    'max-attempts',
    'timeout-ms',
    'require-webgpu',
    'require-f16',
    'require-wasm-simd',
    'require-npu',
    'min-cores',
    'min-ram',
    'min-buffer-bytes',
    'min-disk-bytes',
    'min-cpu-gflops',
    'min-gpu-gflops',
    'tag',
    'wait',
    'timeout',
    'poll'
  ]),
  train: new Set([
    'cmd',
    'args',
    'cwd',
    'tags',
    'tag',
    'gpu',
    'timeout',
    'name',
    'wait',
    'poll'
  ]),
  jobs: new Set([]),
  status: new Set(['logs']),
  logs: new Set(['tail', 'task']),
  wait: new Set(['timeout', 'poll']),
  results: new Set(['out']),
  cancel: new Set([]),
  delete: new Set(['force']),
  prune: new Set(['older-than']),
  help: new Set([])
};

/**
 * Validates that every parsed flag is allowed for the given CLI command.
 */
export function validateCommandFlags(
  command: string,
  flags: ParsedCliArgs['flags']
): void {
  const allowed = command ? COMMAND_ALLOWED_FLAGS[command] : undefined;
  if (command && !allowed) {
    return;
  }
  for (const key of Object.keys(flags)) {
    if (GLOBAL_FLAGS.has(key) || allowed?.has(key)) {
      continue;
    }
    if (command) {
      throw new Error(
        `Unknown flag "--${key}" for command "${command}". Run "tabgrid --help" for valid options.`
      );
    }
    throw new Error(`Unknown flag "--${key}". Run "tabgrid --help" for valid options.`);
  }
}

let cachedPackageVersion: string | null = null;

function readPackageVersion(): string {
  if (cachedPackageVersion !== null) {
    return cachedPackageVersion;
  }
  try {
    const pkgPath = path.resolve(
      path.dirname(fileURLToPath(import.meta.url)),
      '..',
      'package.json'
    );
    const raw = readFileSync(pkgPath, 'utf8');
    const parsed = JSON.parse(raw) as { version?: unknown };
    if (typeof parsed.version === 'string' && parsed.version.trim().length > 0) {
      cachedPackageVersion = parsed.version.trim();
      return cachedPackageVersion;
    }
  } catch {
    // Fallback if package.json is unavailable in a custom bundle.
  }
  cachedPackageVersion = '0.0.0';
  return cachedPackageVersion;
}

const REPEATABLE_FLAGS = new Set([
  'tag',
  'tags',
  'allow-cmd',
  'allowed-command-prefixes',
  'allowed-command-prefix'
]);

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

    if (token === '-v') {
      flags.version = true;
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

function getCsvFlag(flags: ParsedCliArgs['flags'], key: string): string[] {
  const val = flags[key];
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

function getTagsFlag(flags: ParsedCliArgs['flags']): string[] {
  return getCsvFlag(flags, 'tag');
}

function mergeUniqueStrings(values: string[]): string[] {
  const result: string[] = [];
  const seen = new Set<string>();
  for (const item of values) {
    const trimmed = item.trim();
    if (!trimmed) {
      continue;
    }
    const key = trimmed.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      result.push(trimmed);
    }
  }
  return result;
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
    'VERSION',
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
      c.workerVersion ?? '-',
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

/**
 * Splits a command-line string into argv tokens, honoring single quotes,
 * double quotes, and backslash escapes while preserving Windows paths.
 */
export function splitCommandLine(input: string): string[] {
  const tokens: string[] = [];
  let current = '';
  let inSingle = false;
  let inDouble = false;
  let hasToken = false;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i]!;
    if (inSingle) {
      if (ch === "'") {
        inSingle = false;
      } else {
        current += ch;
      }
      continue;
    }
    if (inDouble) {
      if (ch === '"') {
        inDouble = false;
      } else if (
        ch === '\\' &&
        i + 1 < input.length &&
        (input[i + 1] === '"' || input[i + 1] === '\\')
      ) {
        current += input[++i]!;
      } else {
        current += ch;
      }
      continue;
    }

    if (/\s/.test(ch)) {
      if (hasToken) {
        tokens.push(current);
        current = '';
        hasToken = false;
      }
      continue;
    }

    hasToken = true;
    if (ch === "'") {
      inSingle = true;
    } else if (ch === '"') {
      inDouble = true;
    } else if (
      ch === '\\' &&
      i + 1 < input.length &&
      /[\s'"\\]/.test(input[i + 1]!)
    ) {
      current += input[++i]!;
    } else {
      current += ch;
    }
  }

  if (inSingle || inDouble) {
    throw new Error('Unterminated quote in command string');
  }
  if (hasToken) {
    tokens.push(current);
  }
  return tokens;
}

/**
 * Builds a single-task `command` JobSpec from `tabgrid train` CLI flags.
 */
export function buildTrainJobSpec(flags: ParsedCliArgs['flags']): {
  spec: JobSpec;
  timeoutSec?: number;
} {
  const cmdRaw = getStringFlag(flags, 'cmd');
  if (cmdRaw === undefined || cmdRaw.trim().length === 0) {
    throw new Error('train requires --cmd "<program>"');
  }

  const argsRaw = getStringFlag(flags, 'args');
  let command: string;
  let args: string[];
  if (argsRaw !== undefined) {
    command = cmdRaw.trim();
    args = splitCommandLine(argsRaw);
  } else {
    const parts = splitCommandLine(cmdRaw);
    if (parts.length === 0 || !parts[0] || parts[0].trim().length === 0) {
      throw new Error('train --cmd must not be empty');
    }
    command = parts[0];
    args = parts.slice(1);
  }

  const cwd = getStringFlag(flags, 'cwd');
  if (cwd !== undefined && cwd.trim().length === 0) {
    throw new Error('--cwd must be a non-empty string');
  }

  const timeoutSec = getNumberFlag(flags, 'timeout');
  if (timeoutSec !== undefined && timeoutSec <= 0) {
    throw new Error('--timeout must be a finite number > 0');
  }
  const timeoutMs =
    timeoutSec !== undefined ? Math.round(timeoutSec * 1000) : undefined;
  if (timeoutMs !== undefined && timeoutMs <= 0) {
    throw new Error('--timeout must be a finite number > 0');
  }

  const requireNativeGpu = getBoolFlag(flags, 'gpu');
  const tags = mergeUniqueStrings([
    ...getCsvFlag(flags, 'tags'),
    ...getCsvFlag(flags, 'tag')
  ]);

  const explicitName = getStringFlag(flags, 'name');
  if (explicitName !== undefined && explicitName.trim().length === 0) {
    throw new Error('--name must be a non-empty string');
  }
  const baseCmd = path.basename(command).trim() || command;
  const name = explicitName?.trim() || `train:${baseCmd}`;

  const payload: Record<string, unknown> = {
    command,
    args
  };
  if (cwd !== undefined) {
    payload.cwd = cwd.trim();
  }
  if (timeoutMs !== undefined) {
    payload.timeoutMs = timeoutMs;
  }

  const requirements: TaskRequirements = {
    requireCommand: true,
    requireNativeGpu
  };
  if (tags.length > 0) {
    requirements.tags = tags;
  }

  const spec: JobSpec = {
    name,
    tasks: [
      {
        executor: 'command',
        payload,
        requirements,
        ...(timeoutMs !== undefined ? { timeoutMs: Math.min(timeoutMs, 86_400_000) } : {})
      }
    ]
  };

  const validated = validateJobSpec(spec);
  if (!validated.ok) {
    throw new Error(validated.error);
  }
  return { spec: validated.value, timeoutSec };
}

const CLI_COMMANDS = [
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
  'train',
  'jobs',
  'status',
  'logs',
  'wait',
  'results',
  'cancel',
  'delete',
  'prune'
] as const;

const HELP_TEXT = `TabGrid AI-First CLI

Usage:
  tabgrid <command> [options]

Global Options:
  --url <url>          Coordinator base URL (env TABGRID_URL, default http://127.0.0.1:8765)
  --auth-token <token> Bearer auth token (env TABGRID_AUTH_TOKEN or TABGRID_TOKEN)
  --insecure           Disable TLS certificate verification (env TABGRID_INSECURE=1)
  --json               Emit structured JSON output
  -v, --version        Show CLI version
  -h, --help           Show this help text

Commands:
  serve              Start the coordinator HTTP/HTTPS/SSE server
                     [--port 8765] [--host 0.0.0.0] [--db ./tabgrid.db]
                     [--assets ./assets] [--ui ./packages/ui/dist]
                     [--auth-token <token>] [--coop-coep]
                     [--cors-origin *] [--reaper-interval-ms 5000]
                     [--trust-proxy] [--tls-cert <path> --tls-key <path>] [--https-port 8443]
  join               Subscribe this terminal machine as a worker node
                     (alias: subscribe)
                     [--url http://127.0.0.1:8765] [--auth-token <token>] [--name <host>]
                     [--concurrency 1] [--gpu-concurrency <n>] [--tag <t>]
                     [--no-benchmark] [--allow-remote-js-modules]
                     [--allow-trusted-commands] [--allow-cmd <csv>] [--allowed-command-prefixes <csv>] [--insecure] [--json]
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
                     [--priority N] [--max-attempts N] [--timeout-ms N]
                     [--require-webgpu] [--require-f16] [--require-wasm-simd] [--require-npu]
                     [--min-cores N] [--min-ram N] [--min-buffer-bytes N] [--min-disk-bytes N]
                     [--min-cpu-gflops N] [--min-gpu-gflops N] [--tag <t>]
                     [--wait] [--timeout 300] [--poll 1000]
  train              Enqueue a trusted native command or training task
                     --cmd "<program>" [--args "<arg1> ..."] [--cwd <dir>]
                     [--tags cuda,mlx] [--gpu] [--timeout <sec>]
                     [--name <name>] [--wait] [--poll 1000] [--json]
  jobs               List all jobs
  status <jobId>     Inspect job status and tasks [--logs]
  logs <id>          Fetch live or completed stdout/stderr/logs for a taskId or jobId
                     [--task <taskId>] [--tail <lines>] [--json]
  wait <jobId>       Wait until job completes, fails, or is cancelled
                     [--timeout 300] [--poll 1000]
  results <jobId>    Fetch task results [--out <file.jsonl>]
  cancel <jobId>     Cancel a job
  delete <jobId>     Delete a job [--force]
  prune              Prune old terminal jobs [--older-than 24h]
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

const TLS_ERROR_CODES = new Set([
  'DEPTH_ZERO_SELF_SIGNED_CERT',
  'SELF_SIGNED_CERT_IN_CHAIN',
  'UNABLE_TO_VERIFY_LEAF_SIGNATURE',
  'CERT_HAS_EXPIRED',
  'ERR_TLS_CERT_ALTNAME_INVALID',
  'UNABLE_TO_GET_ISSUER_CERT',
  'UNABLE_TO_GET_ISSUER_CERT_LOCALLY'
]);

function formatNetworkError(url: string, err: unknown): Error {
  const baseMessage = err instanceof Error ? err.message : String(err);
  const cause =
    err instanceof Error && 'cause' in err
      ? (err.cause as (NodeJS.ErrnoException & { message?: string }) | undefined)
      : undefined;
  const code =
    typeof cause?.code === 'string' && cause.code.length > 0
      ? cause.code
      : typeof (err as NodeJS.ErrnoException | undefined)?.code === 'string'
        ? (err as NodeJS.ErrnoException).code
        : undefined;
  const causeMessage =
    typeof cause?.message === 'string' && cause.message.length > 0
      ? cause.message
      : undefined;

  const details: string[] = [];
  if (code) {
    details.push(code);
  }
  if (causeMessage && causeMessage !== baseMessage && causeMessage !== code) {
    details.push(causeMessage);
  } else if (details.length === 0 && baseMessage) {
    details.push(baseMessage);
  }

  let hint = '';
  const combined = `${code ?? ''} ${causeMessage ?? ''} ${baseMessage}`;
  if (
    (code && TLS_ERROR_CODES.has(code)) ||
    /self[- ]signed|certificate|unable to verify/i.test(combined)
  ) {
    hint =
      ' (hint: pass --insecure or set TABGRID_INSECURE=1 for self-signed HTTPS certificates)';
  } else if (code === 'ECONNREFUSED' || /ECONNREFUSED/i.test(combined)) {
    hint =
      ' (hint: is the coordinator running? Start it with "tabgrid serve" or check --url)';
  }

  const detailText = details.length > 0 ? `: ${details.join(' - ')}` : '';
  return new Error(`Request to ${url} failed${detailText}${hint}`, { cause: err });
}

async function fetchJson<T>(
  fetchFn: typeof fetch,
  url: string,
  init?: RequestInit,
  authToken?: string
): Promise<T> {
  let requestInit = init;
  if (authToken) {
    const headers = new Headers(init?.headers);
    if (!headers.has('authorization')) {
      headers.set('Authorization', `Bearer ${authToken}`);
    }
    requestInit = { ...init, headers };
  }

  let res: Response;
  let text: string;
  try {
    res = await fetchFn(url, requestInit);
    text = await res.text();
  } catch (err) {
    throw formatNetworkError(url, err);
  }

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

async function pollJobUntilTerminal(
  fetchFn: typeof fetch,
  baseUrl: string,
  jobId: string,
  timeoutSec: number,
  pollMs: number,
  authToken?: string
): Promise<{ data: { job: JobRecord; tasks: TaskRecord[] }; timedOut: boolean }> {
  const deadline = Date.now() + timeoutSec * 1000;

  while (true) {
    const data = await fetchJson<{ job: JobRecord; tasks: TaskRecord[] }>(
      fetchFn,
      `${baseUrl}/api/jobs/${encodeURIComponent(jobId)}`,
      undefined,
      authToken
    );

    if (isTerminalJobStatus(data.job.status)) {
      return { data, timedOut: false };
    }

    if (Date.now() >= deadline) {
      return { data, timedOut: true };
    }

    const remaining = Math.max(0, deadline - Date.now());
    await sleep(Math.min(pollMs, remaining));
  }
}

async function waitForJobTerminal(
  fetchFn: typeof fetch,
  baseUrl: string,
  jobId: string,
  timeoutSec: number,
  pollMs: number,
  jsonMode: boolean,
  io: CliIo,
  authToken?: string
): Promise<number> {
  const { data, timedOut } = await pollJobUntilTerminal(
    fetchFn,
    baseUrl,
    jobId,
    timeoutSec,
    pollMs,
    authToken
  );

  if (timedOut) {
    if (jsonMode) {
      io.stdout(JSON.stringify({ ...data, timedOut: true }));
    } else {
      io.stderr(
        `Timed out after ${timeoutSec}s waiting for job ${jobId} (status: ${data.job.status}).`
      );
    }
    return 1;
  }

  if (jsonMode) {
    io.stdout(JSON.stringify(data));
  } else {
    io.stdout(
      `Job ${data.job.id} finished with status "${data.job.status}" (done=${data.job.completedTasks}/${data.job.totalTasks}, failed=${data.job.failedTasks}).`
    );
  }
  return data.job.status === 'completed' ? 0 : 1;
}

async function waitForTrainJob(
  fetchFn: typeof fetch,
  baseUrl: string,
  jobId: string,
  timeoutSec: number,
  pollMs: number,
  jsonMode: boolean,
  io: CliIo,
  authToken?: string
): Promise<number> {
  const { data, timedOut } = await pollJobUntilTerminal(
    fetchFn,
    baseUrl,
    jobId,
    timeoutSec,
    pollMs,
    authToken
  );

  if (timedOut) {
    if (jsonMode) {
      io.stdout(JSON.stringify({ ...data, timedOut: true }));
    } else {
      io.stderr(
        `Timed out after ${timeoutSec}s waiting for job ${jobId} (status: ${data.job.status}).`
      );
    }
    return 1;
  }

  const task = data.tasks[0];
  const resultObj =
    task &&
    typeof task.result === 'object' &&
    task.result !== null &&
    !Array.isArray(task.result)
      ? (task.result as Record<string, unknown>)
      : undefined;
  const remoteExitCode =
    typeof resultObj?.exitCode === 'number' && Number.isFinite(resultObj.exitCode)
      ? Math.trunc(resultObj.exitCode)
      : undefined;
  const lastMetrics = resultObj?.lastMetrics ?? resultObj?.metrics;
  const stdoutTail =
    typeof resultObj?.stdoutTail === 'string' ? resultObj.stdoutTail : undefined;
  const stderrTail =
    typeof resultObj?.stderrTail === 'string' ? resultObj.stderrTail : undefined;

  let exitCode: number;
  if (data.job.status === 'completed') {
    exitCode = remoteExitCode === undefined || remoteExitCode === 0 ? 0 : remoteExitCode;
  } else {
    exitCode = remoteExitCode !== undefined && remoteExitCode !== 0 ? remoteExitCode : 1;
  }

  if (jsonMode) {
    io.stdout(
      JSON.stringify({
        ...data,
        exitCode,
        ...(lastMetrics !== undefined ? { lastMetrics } : {}),
        ...(stdoutTail !== undefined ? { stdoutTail } : {}),
        ...(stderrTail !== undefined ? { stderrTail } : {})
      })
    );
  } else {
    const exitLabel = remoteExitCode !== undefined ? `, exitCode=${remoteExitCode}` : '';
    io.stdout(`Job ${data.job.id} finished with status "${data.job.status}"${exitLabel}.`);
    if (lastMetrics !== undefined) {
      io.stdout(`lastMetrics: ${JSON.stringify(lastMetrics)}`);
    }
    if (stdoutTail !== undefined && stdoutTail.length > 0) {
      io.stdout(`stdoutTail:\n${stdoutTail}`);
    }
    if (stderrTail !== undefined && stderrTail.length > 0) {
      io.stdout(`stderrTail:\n${stderrTail}`);
    }
    if (task?.error) {
      io.stderr(`error: ${task.error}`);
    }
  }

  return exitCode;
}

function formatTaskLogsReport(
  entry: TaskLiveLogsResponse,
  tailLines?: number
): string {
  const lines: string[] = [];
  const modeLabel = entry.live ? 'live' : 'stored';
  const workerPart = entry.workerId ? ` worker=${entry.workerId}` : '';
  lines.push(
    `Task ${entry.taskId} (${entry.key}) [${entry.status}]${workerPart} (${modeLabel})`
  );

  if (entry.goal) {
    const pct = `${Math.round(entry.goal.progress * 100)}%`;
    const units =
      entry.goal.unitsDone !== undefined && entry.goal.unitsTotal !== undefined
        ? ` units=${entry.goal.unitsDone}/${entry.goal.unitsTotal}${entry.goal.unitLabel ? ` ${entry.goal.unitLabel}` : ''}`
        : '';
    const stage = entry.goal.stage ? ` stage=${entry.goal.stage}` : '';
    const msg = entry.goal.message ? ` msg=${entry.goal.message}` : '';
    lines.push(`  goal: ${pct}${units}${stage}${msg}`);
  }
  if (entry.metrics && Object.keys(entry.metrics).length > 0) {
    lines.push(`  metrics: ${JSON.stringify(entry.metrics)}`);
  }
  if (entry.vitals) {
    const v = entry.vitals;
    const vitalsBits: string[] = [`lanes=${v.activeLanes}/${v.maxLanes}`];
    if (v.cpuLoadPct !== undefined) vitalsBits.push(`cpu=${v.cpuLoadPct.toFixed(1)}%`);
    if (v.heapUsedMb !== undefined) vitalsBits.push(`heap=${v.heapUsedMb.toFixed(0)}MB`);
    if (v.rssMb !== undefined) vitalsBits.push(`rss=${v.rssMb.toFixed(0)}MB`);
    if (v.gpu) {
      const gpuParts = [v.gpu.name || v.gpu.backend];
      if (v.gpu.gpuUtilPct !== undefined) gpuParts.push(`${v.gpu.gpuUtilPct}% util`);
      if (v.gpu.vramUsedMb !== undefined && v.gpu.vramTotalMb !== undefined) {
        gpuParts.push(`${v.gpu.vramUsedMb}/${v.gpu.vramTotalMb}MB VRAM`);
      } else if (v.gpu.memoryPressure) {
        gpuParts.push(v.gpu.memoryPressure);
      }
      vitalsBits.push(`gpu=${gpuParts.join(' ')}`);
    }
    if (v.childProcess) {
      const cp = v.childProcess;
      const cpBits = [cp.pid ? `pid ${cp.pid}` : 'child'];
      if (cp.rssMb !== undefined) cpBits.push(`${cp.rssMb}MB`);
      if (cp.cpuPct !== undefined) cpBits.push(`${cp.cpuPct}% CPU`);
      vitalsBits.push(`proc=${cpBits.join(' ')}`);
    }
    lines.push(`  vitals: ${vitalsBits.join(' ')}`);
  }

  const sliceTail = (text: string): string => {
    if (!tailLines || tailLines <= 0) {
      return text;
    }
    const split = text.split(/\r?\n/);
    return split.slice(-tailLines).join('\n');
  };

  if (entry.stdoutTail) {
    lines.push(`  stdoutTail:\n${sliceTail(entry.stdoutTail)}`);
  }
  if (entry.stderrTail) {
    lines.push(`  stderrTail:\n${sliceTail(entry.stderrTail)}`);
  }
  if (!entry.stdoutTail && !entry.stderrTail && entry.logs.length > 0) {
    const shown =
      tailLines && tailLines > 0 ? entry.logs.slice(-tailLines) : entry.logs;
    lines.push('  logs:');
    for (const log of shown) {
      const ts = new Date(log.ts).toISOString().slice(11, 19);
      lines.push(`    [${ts}] [${log.stream}/${log.level}] ${log.line}`);
    }
  }
  if (!entry.stdoutTail && !entry.stderrTail && entry.logs.length === 0) {
    lines.push('  (no output captured yet)');
  }
  return lines.join('\n');
}

async function fetchLiveLogsForJobOrTask(
  fetchFn: typeof fetch,
  baseUrl: string,
  targetId: string,
  opts: { taskIdFilter?: string; authToken?: string }
): Promise<TaskLiveLogsResponse[]> {
  if (!opts.taskIdFilter) {
    try {
      const taskLogs = await fetchJson<TaskLiveLogsResponse>(
        fetchFn,
        `${baseUrl}/api/tasks/${encodeURIComponent(targetId)}/logs/live`,
        undefined,
        opts.authToken
      );
      return [taskLogs];
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (!/not found/i.test(msg)) {
        throw err;
      }
    }
  }

  const jobData = await fetchJson<{ job: JobRecord; tasks: TaskRecord[] }>(
    fetchFn,
    `${baseUrl}/api/jobs/${encodeURIComponent(targetId)}`,
    undefined,
    opts.authToken
  );

  let tasks = jobData.tasks;
  if (opts.taskIdFilter) {
    tasks = tasks.filter(
      (t) => t.id === opts.taskIdFilter || t.key === opts.taskIdFilter
    );
    if (tasks.length === 0) {
      throw new Error(`Task "${opts.taskIdFilter}" not found in job "${targetId}"`);
    }
  } else {
    const leased = tasks.filter((t) => t.status === 'leased');
    if (leased.length > 0) {
      tasks = leased;
    } else if (tasks.length > 1) {
      const withResult = tasks.filter(
        (t) => t.status === 'completed' || t.status === 'failed'
      );
      if (withResult.length > 0) {
        tasks = withResult;
      }
    }
  }

  const results: TaskLiveLogsResponse[] = [];
  for (const t of tasks) {
    const item = await fetchJson<TaskLiveLogsResponse>(
      fetchFn,
      `${baseUrl}/api/tasks/${encodeURIComponent(t.id)}/logs/live`,
      undefined,
      opts.authToken
    );
    results.push(item);
  }
  return results;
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
  const rawAuthToken =
    getStringFlag(parsed.flags, 'auth-token') ??
    env.TABGRID_AUTH_TOKEN ??
    env.TABGRID_TOKEN;
  const authToken =
    rawAuthToken !== undefined && rawAuthToken.trim().length > 0
      ? rawAuthToken.trim()
      : undefined;

  if (getBoolFlag(parsed.flags, 'version')) {
    const version = readPackageVersion();
    if (jsonMode) {
      io.stdout(JSON.stringify({ name: '@tabgrid/coordinator', version }));
    } else {
      io.stdout(`tabgrid ${version}`);
    }
    return 0;
  }

  if (getBoolFlag(parsed.flags, 'help') || parsed.command === 'help') {
    if (jsonMode) {
      io.stdout(
        JSON.stringify({
          commands: CLI_COMMANDS,
          url: baseUrl
        })
      );
    } else {
      io.stdout(HELP_TEXT.trimEnd());
    }
    return 0;
  }

  if (!parsed.command) {
    try {
      validateCommandFlags('', parsed.flags);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      if (jsonMode) {
        io.stdout(JSON.stringify({ ok: false, error: message }));
      } else {
        io.stderr(`Error: ${message}`);
      }
      return 1;
    }
    if (jsonMode) {
      io.stdout(
        JSON.stringify({
          commands: CLI_COMMANDS,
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
    validateCommandFlags(parsed.command, parsed.flags);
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
        const rawEnvCoopCoep = env.TABGRID_COOP_COEP?.trim().toLowerCase();
        const crossOriginIsolation =
          parsed.flags['coop-coep'] !== undefined
            ? getBoolFlag(parsed.flags, 'coop-coep')
            : rawEnvCoopCoep === 'true' || rawEnvCoopCoep === '1';
        const rawEnvTrustProxy = env.TABGRID_TRUST_PROXY?.trim().toLowerCase();
        const trustProxy =
          parsed.flags['trust-proxy'] !== undefined
            ? getBoolFlag(parsed.flags, 'trust-proxy')
            : rawEnvTrustProxy === 'true' || rawEnvTrustProxy === '1';
        const rawEnvCorsOrigin = env.TABGRID_CORS_ORIGIN?.trim();
        const corsOrigin =
          getStringFlag(parsed.flags, 'cors-origin') ??
          (rawEnvCorsOrigin !== undefined && rawEnvCorsOrigin.length > 0
            ? rawEnvCorsOrigin
            : undefined);
        const rawEnvReaperIntervalMs = env.TABGRID_REAPER_INTERVAL_MS?.trim();
        const reaperIntervalMs =
          getNumberFlag(parsed.flags, 'reaper-interval-ms') ??
          (rawEnvReaperIntervalMs !== undefined && rawEnvReaperIntervalMs.length > 0
            ? Number(rawEnvReaperIntervalMs)
            : undefined);
        if (
          reaperIntervalMs !== undefined &&
          (!Number.isFinite(reaperIntervalMs) || reaperIntervalMs < 0)
        ) {
          throw new Error(
            `Invalid reaper interval (${String(reaperIntervalMs)}). Must be a finite number >= 0.`
          );
        }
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
          const serverOpts: CoordinatorServerOptions & { authToken?: string } = {
            store,
            assetsDir: path.resolve(assetsDir),
            uiDistDir: path.resolve(uiDistDir),
            corsOrigin,
            crossOriginIsolation,
            trustProxy,
            reaperIntervalMs,
            ...(authToken ? { authToken } : {}),
            ...(tls ? { tls } : {})
          };
          coord = createCoordinatorServer(serverOpts);

          url = await coord.start(port, host);
        } catch (err) {
          store.close();
          throw err;
        }
        const httpsUrl = coord.httpsUrl;
        const isWildcardBind = host === '0.0.0.0' || host === '::' || host === '[::]';
        const lanIpv4Addresses: string[] = [];
        if (isWildcardBind) {
          const seenIps = new Set<string>();
          for (const entries of Object.values(os.networkInterfaces())) {
            if (!entries) {
              continue;
            }
            for (const entry of entries) {
              if (
                (entry.family === 'IPv4' || (entry.family as unknown) === 4) &&
                !entry.internal &&
                entry.address &&
                !seenIps.has(entry.address)
              ) {
                seenIps.add(entry.address);
                lanIpv4Addresses.push(entry.address);
              }
            }
          }
        }
        const boundHttpPort = new URL(url).port;
        const lanUrls = lanIpv4Addresses.map((ip) => `http://${ip}:${boundHttpPort}`);
        const boundHttpsPort = httpsUrl ? new URL(httpsUrl).port : undefined;
        const lanHttpsUrls =
          boundHttpsPort !== undefined
            ? lanIpv4Addresses.map((ip) => `https://${ip}:${boundHttpsPort}`)
            : [];
        if (jsonMode) {
          io.stdout(
            JSON.stringify({
              ok: true,
              url,
              ...(httpsUrl ? { httpsUrl } : {}),
              ...(lanUrls.length > 0 ? { lanUrls } : {}),
              ...(lanHttpsUrls.length > 0 ? { lanHttpsUrls } : {}),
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
          if (lanUrls.length > 0) {
            io.stdout(`LAN URLs: ${[...lanUrls, ...lanHttpsUrls].join(', ')}`);
          }
        } else {
          io.stdout(`TabGrid coordinator listening on ${url} (db: ${path.resolve(dbPath)})`);
          if (lanUrls.length > 0) {
            io.stdout(`LAN URLs: ${lanUrls.join(', ')}`);
          }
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
        const allowRemoteJsModules = getBoolFlag(parsed.flags, 'allow-remote-js-modules');
        const rawEnvAllowTrusted = env.TABGRID_ALLOW_TRUSTED_COMMANDS?.trim().toLowerCase();
        const hasExplicitAllowTrusted =
          parsed.flags['allow-trusted-commands'] !== undefined ||
          rawEnvAllowTrusted === '1' ||
          rawEnvAllowTrusted === 'true';
        const allowTrustedCommands =
          parsed.flags['allow-trusted-commands'] !== undefined
            ? getBoolFlag(parsed.flags, 'allow-trusted-commands')
            : rawEnvAllowTrusted === '1' || rawEnvAllowTrusted === 'true';
        const rawEnvPrefixes = env.TABGRID_ALLOWED_COMMAND_PREFIXES?.trim();
        const envCommandPrefixes = rawEnvPrefixes
          ? rawEnvPrefixes.split(',').map((s) => s.trim()).filter((s) => s.length > 0)
          : [];
        const hasExplicitCommandPrefixes =
          parsed.flags['allow-cmd'] !== undefined ||
          parsed.flags['allowed-command-prefixes'] !== undefined ||
          parsed.flags['allowed-command-prefix'] !== undefined ||
          Boolean(rawEnvPrefixes);
        const allowedCommandPrefixes = mergeUniqueStrings([
          ...envCommandPrefixes,
          ...getCsvFlag(parsed.flags, 'allowed-command-prefixes'),
          ...getCsvFlag(parsed.flags, 'allowed-command-prefix'),
          ...getCsvFlag(parsed.flags, 'allow-cmd')
        ]);
        const workerOpts: TerminalWorkerOptions & {
          allowTrustedCommands?: boolean;
          allowedCommandPrefixes?: string[];
        } = {
          url: baseUrl,
          authToken,
          name,
          concurrency,
          gpuConcurrency,
          tags: tags.length > 0 ? tags : undefined,
          runBenchmark,
          allowRemoteJsModules,
          ...(hasExplicitAllowTrusted ? { allowTrustedCommands } : {}),
          ...(hasExplicitCommandPrefixes ? { allowedCommandPrefixes } : {}),
          json: jsonMode,
          stdout: io.stdout
        };
        const workerResult: unknown = await runTerminalWorker(workerOpts);
        if (typeof workerResult === 'number') {
          return workerResult;
        }
        if (
          typeof workerResult === 'object' &&
          workerResult !== null &&
          'exitCode' in workerResult &&
          typeof (workerResult as { exitCode?: unknown }).exitCode === 'number'
        ) {
          const exitCode = (workerResult as { exitCode: number }).exitCode;
          if (exitCode === TABGRID_RESTART_EXIT_CODE) {
            return TABGRID_RESTART_EXIT_CODE;
          }
          if (exitCode !== 0 && Number.isInteger(exitCode)) {
            return exitCode;
          }
        }
        return 0;
      }

      case 'nodes': {
        const data = await fetchJson<{ workers: WorkerRecord[] }>(
          fetchFn,
          `${baseUrl}/api/workers`,
          undefined,
          authToken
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
          `${baseUrl}/api/workers/${encodeURIComponent(workerId)}/telemetry${query ? `?${query}` : ''}`,
          undefined,
          authToken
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
          `${baseUrl}/api/metrics${query ? `?${query}` : ''}`,
          undefined,
          authToken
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
          `${baseUrl}/api/metrics${query ? `?${query}` : ''}`,
          undefined,
          authToken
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
          `${baseUrl}/api/diagnostics${query ? `?${query}` : ''}`,
          undefined,
          authToken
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
          },
          authToken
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
        if (
          (shouldWait || parsed.flags.timeout !== undefined) &&
          (!Number.isFinite(timeoutSec) || timeoutSec <= 0)
        ) {
          throw new Error('--timeout must be a finite number > 0');
        }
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
          },
          authToken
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
            io,
            authToken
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

      case 'train': {
        const shouldWait = getBoolFlag(parsed.flags, 'wait');
        const pollMs = getNumberFlag(parsed.flags, 'poll') ?? 1000;
        if (shouldWait && (!Number.isFinite(pollMs) || pollMs < 10)) {
          throw new Error('--poll must be a finite number >= 10');
        }

        const { spec, timeoutSec } = buildTrainJobSpec(parsed.flags);
        const waitTimeoutSec = timeoutSec ?? 300;

        const created = await fetchJson<{ job: JobRecord; tasks: TaskRecord[] }>(
          fetchFn,
          `${baseUrl}/api/jobs`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(spec)
          },
          authToken
        );

        if (shouldWait) {
          if (!jsonMode) {
            io.stdout(
              `Enqueued training job ${created.job.id} (${created.job.name}).`
            );
          }
          return await waitForTrainJob(
            fetchFn,
            baseUrl,
            created.job.id,
            waitTimeoutSec,
            pollMs,
            jsonMode,
            io,
            authToken
          );
        }

        if (jsonMode) {
          io.stdout(JSON.stringify(created));
        } else {
          io.stdout(
            `Enqueued training job ${created.job.id} (${created.job.name}).`
          );
        }
        return 0;
      }

      case 'jobs': {
        const data = await fetchJson<{ jobs: JobRecord[] }>(
          fetchFn,
          `${baseUrl}/api/jobs`,
          undefined,
          authToken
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
        const includeLogs = getBoolFlag(parsed.flags, 'logs');
        const data = await fetchJson<{ job: JobRecord; tasks: TaskRecord[] }>(
          fetchFn,
          `${baseUrl}/api/jobs/${encodeURIComponent(jobId)}`,
          undefined,
          authToken
        );

        const liveLogsByTask: Record<string, TaskLiveLogsResponse> = {};
        if (includeLogs) {
          for (const t of data.tasks) {
            if (t.status === 'leased' || t.status === 'completed' || t.status === 'failed') {
              try {
                const logsRes = await fetchJson<TaskLiveLogsResponse>(
                  fetchFn,
                  `${baseUrl}/api/tasks/${encodeURIComponent(t.id)}/logs/live`,
                  undefined,
                  authToken
                );
                liveLogsByTask[t.id] = logsRes;
              } catch {
                // Keep status resilient if a worker telemetry pull times out.
              }
            }
          }
        }

        if (jsonMode) {
          io.stdout(
            JSON.stringify(
              includeLogs ? { ...data, liveLogs: liveLogsByTask } : data
            )
          );
        } else {
          const j = data.job;
          io.stdout(
            `${j.id}  ${j.name}  [${j.status}]  total=${j.totalTasks} pending=${j.pendingTasks} leased=${j.leasedTasks} done=${j.completedTasks} failed=${j.failedTasks} cancelled=${j.cancelledTasks}`
          );
          for (const t of data.tasks) {
            const taskLog = liveLogsByTask[t.id];
            if (!t.checkpoint && !t.goal && t.status !== 'leased' && !taskLog) {
              continue;
            }
            const parts: string[] = [`  task=${t.key}`, `[${t.status}]`];
            if (t.workerId) {
              parts.push(`worker=${t.workerId}`);
            }
            parts.push(`progress=${Math.round(t.progress * 100)}%`);
            if (t.goal?.stage) {
              parts.push(`stage=${t.goal.stage}`);
            }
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
            if (taskLog) {
              if (taskLog.metrics && Object.keys(taskLog.metrics).length > 0) {
                io.stdout(`    metrics=${JSON.stringify(taskLog.metrics)}`);
              }
              if (taskLog.stdoutTail) {
                io.stdout(`    stdoutTail:\n${taskLog.stdoutTail}`);
              }
              if (taskLog.stderrTail) {
                io.stdout(`    stderrTail:\n${taskLog.stderrTail}`);
              }
              if (!taskLog.stdoutTail && !taskLog.stderrTail && taskLog.logs.length > 0) {
                for (const log of taskLog.logs.slice(-20)) {
                  io.stdout(`    [${log.stream}/${log.level}] ${log.line}`);
                }
              }
            }
          }
        }
        return 0;
      }

      case 'logs': {
        const targetId = parsed.positionals[0];
        if (!targetId) {
          throw new Error('logs requires <jobId|taskId>');
        }
        const taskFilter = getStringFlag(parsed.flags, 'task');
        const tailNum = getNumberFlag(parsed.flags, 'tail');
        if (tailNum !== undefined && (!Number.isInteger(tailNum) || tailNum < 1)) {
          throw new Error('--tail must be a positive integer');
        }

        const entries = await fetchLiveLogsForJobOrTask(fetchFn, baseUrl, targetId, {
          ...(taskFilter !== undefined ? { taskIdFilter: taskFilter } : {}),
          authToken
        });

        if (jsonMode) {
          io.stdout(
            JSON.stringify(
              entries.length === 1 && !taskFilter
                ? entries[0]
                : { id: targetId, tasks: entries }
            )
          );
        } else {
          for (const entry of entries) {
            io.stdout(formatTaskLogsReport(entry, tailNum));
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
        if (!Number.isFinite(timeoutSec) || timeoutSec <= 0) {
          throw new Error('--timeout must be a finite number > 0');
        }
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
          io,
          authToken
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
        }>(
          fetchFn,
          `${baseUrl}/api/jobs/${encodeURIComponent(jobId)}/results`,
          undefined,
          authToken
        );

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
          { method: 'POST' },
          authToken
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          io.stdout(`Cancelled job ${data.job.id} (status: ${data.job.status}).`);
        }
        return 0;
      }

      case 'delete': {
        const jobId = parsed.positionals[0];
        if (!jobId) {
          throw new Error('delete requires <jobId>');
        }
        const force = getBoolFlag(parsed.flags, 'force');
        const data = await fetchJson<{
          ok?: boolean;
          deleted?: boolean;
          jobId?: string;
        }>(
          fetchFn,
          `${baseUrl}/api/jobs/${encodeURIComponent(jobId)}${force ? '?force=1' : ''}`,
          { method: 'DELETE' },
          authToken
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          io.stdout(`Deleted job ${jobId}.`);
        }
        return 0;
      }

      case 'prune': {
        const olderThanRaw = getStringFlag(parsed.flags, 'older-than') ?? '24h';
        const now = Date.now();
        const before = parseDurationSince(olderThanRaw, now);
        const olderThanMs = Math.max(0, now - before);
        const data = await fetchJson<{
          ok?: boolean;
          deletedCount?: number;
          deletedJobIds?: string[];
          deletedJobs?: number;
          prunedJobs?: number;
          deleted?: number;
          pruned?: number;
        }>(
          fetchFn,
          `${baseUrl}/api/jobs/prune`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ olderThanMs })
          },
          authToken
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          const count =
            data.deletedCount ??
            data.deletedJobs ??
            data.prunedJobs ??
            data.deleted ??
            data.pruned ??
            0;
          io.stdout(`Pruned ${count} job(s) older than ${olderThanRaw}.`);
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
