#!/usr/bin/env node
import { createHash } from 'node:crypto';
import { createReadStream, existsSync, readFileSync, realpathSync } from 'node:fs';
import { readFile, stat, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  expandWorkloadProfile,
  isEligibleOnlineWorker,
  TABGRID_RESTART_EXIT_CODE,
  VALID_WORKLOAD_PROFILES,
  validateJobSpec,
  type AssetRef,
  type ClusterSnapshot,
  type ExecutorKind,
  type JobRecord,
  type JobSpec,
  type MakespanPlanResult,
  type TaskLiveLogsResponse,
  type TaskRecord,
  type TaskRequirements,
  type TaskSpec,
  type WorkerRecord,
  type WorkerReloadResponse,
  type WorkerTelemetryRecord,
  type WorkloadProfile
} from '@tabgrid/protocol';
import {
  buildFreezeRules,
  CloudBridge,
  ColabAdapter,
  createFreezeRule,
  KaggleAdapter,
  ModalAdapter,
  type CloudProviderAdapter,
  type CloudProviderName,
  type ProviderFreezeRule
} from './cloud/index.js';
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
  passthroughArgs?: string[];
}

const BOOLEAN_FLAGS = new Set([
  'json',
  'help',
  'version',
  'wait',
  'dry-run-plan',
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
  'logs',
  'when-idle',
  'hard',
  'ephemeral-id',
  'allow-cloud-burst',
  'high-mem',
  'encrypt-assets',
  'dry-run',
  'expired-only',
  'verify-sha256',
  'once'
]);

const GLOBAL_FLAGS = new Set([
  'url',
  'auth-token',
  'cf-access-client-id',
  'cf-access-client-secret',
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
    'https-port',
    'asset-token-secret-file',
    'completed-job-retention-days'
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
    'allowed-command-prefix',
    'ephemeral-id'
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
    'allowed-command-prefix',
    'ephemeral-id'
  ]),
  nodes: new Set([]),
  fleet: new Set([]),
  workers: new Set(['older-than']),
  telemetry: new Set(['since', 'limit']),
  metrics: new Set(['since', 'worker', 'job', 'limit']),
  history: new Set(['since', 'worker', 'job', 'limit']),
  errors: new Set(['source', 'level', 'worker', 'since', 'limit']),
  diagnostics: new Set(['source', 'level', 'worker', 'since', 'limit']),
  reload: new Set(['worker', 'reason', 'when-idle', 'hard']),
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
    'allow-cloud-burst',
    'min-cores',
    'min-ram',
    'min-buffer-bytes',
    'min-disk-bytes',
    'min-cpu-gflops',
    'min-gpu-gflops',
    'tag',
    'owner',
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
    'allow-cloud-burst',
    'timeout',
    'name',
    'owner',
    'wait',
    'poll'
  ]),
  run: new Set([
    'shards',
    'profile',
    'asset',
    'name',
    'cwd',
    'env',
    'tag',
    'tags',
    'owner',
    'priority',
    'max-attempts',
    'timeout',
    'poll',
    'wait',
    'allow-cloud-burst',
    'dry-run-plan'
  ]),
  'cloud-bridge': new Set([
    'provider',
    'gpu',
    'high-mem',
    'name',
    'worker-id',
    'coalesce-batch',
    'public-url',
    'cli-bin',
    'kaggle-user',
    'max-slots',
    'timeout',
    'poll',
    'freeze-provider',
    'until',
    'encrypt-assets',
    'once',
    'tag',
    'tags'
  ]),
  assets: new Set([
    'sha256',
    'size-bytes',
    'ttl',
    'job',
    'label',
    'verify-sha256',
    'expired-only',
    'older-than',
    'dry-run'
  ]),
  plan: new Set([]),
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

const COMMAND_STRING_FLAGS: Record<string, ReadonlySet<string>> = {
  'cloud-bridge': new Set(['gpu'])
};

const APPEND_FLAGS = new Set(['asset', 'env']);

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
      const passthroughArgs: string[] = [];
      for (let j = i + 1; j < argv.length; j++) {
        if (!command) {
          command = argv[j];
        } else {
          positionals.push(argv[j]);
          passthroughArgs.push(argv[j]);
        }
      }
      if (passthroughArgs.length > 0) {
        return { command, positionals, flags, passthroughArgs };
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

      const isBooleanFlag =
        BOOLEAN_FLAGS.has(key) &&
        !(command && COMMAND_STRING_FLAGS[command]?.has(key));

      if (isBooleanFlag && explicitValue === undefined) {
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

      if (isBooleanFlag) {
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
      } else if (APPEND_FLAGS.has(key)) {
        const existing = flags[key];
        if (Array.isArray(existing)) {
          existing.push(value);
        } else {
          flags[key] = [value];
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

function getOwnerFlag(flags: ParsedCliArgs['flags']): string | undefined {
  if (flags.owner === undefined) {
    return undefined;
  }
  const raw = getStringFlag(flags, 'owner');
  const trimmed = raw?.trim();
  if (!trimmed) {
    throw new Error('--owner must be a non-empty string');
  }
  return trimmed;
}

function attachOwnerToJobSpec(spec: JobSpec, owner: string | undefined): JobSpec {
  if (!owner) {
    return spec;
  }
  return {
    ...spec,
    metadata: {
      ...(spec.metadata ?? {}),
      owner
    },
    owner
  } as JobSpec;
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
  if (getBoolFlag(flags, 'allow-cloud-burst')) requirements.allowCloudBurst = true;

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

  const owner = getOwnerFlag(flags);
  const priority = getNumberFlag(flags, 'priority');
  const maxAttempts = getNumberFlag(flags, 'max-attempts');
  const timeoutMs = getNumberFlag(flags, 'timeout-ms');
  const entrypoint = getStringFlag(flags, 'entrypoint');

  const spec: JobSpec = {
    name,
    priority,
    ...(owner ? { metadata: { owner } } : {}),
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
  return attachOwnerToJobSpec(validated.value, owner);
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
  if (getBoolFlag(flags, 'allow-cloud-burst')) {
    requirements.allowCloudBurst = true;
  }
  if (tags.length > 0) {
    requirements.tags = tags;
  }

  const owner = getOwnerFlag(flags);

  const spec: JobSpec = {
    name,
    ...(owner ? { metadata: { owner } } : {}),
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
  return { spec: attachOwnerToJobSpec(validated.value, owner), timeoutSec };
}

const FORBIDDEN_ENV_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function getMultiStringFlag(
  flags: ParsedCliArgs['flags'],
  key: string
): string[] {
  const val = flags[key];
  if (Array.isArray(val)) {
    return val;
  }
  if (typeof val === 'string') {
    return [val];
  }
  return [];
}

function parseRunEnvEntries(rawEntries: string[]): Record<string, string> {
  const env: Record<string, string> = {};
  for (const raw of rawEntries) {
    const eqIdx = raw.indexOf('=');
    if (eqIdx <= 0) {
      throw new Error(`--env must be in KEY=VALUE format (got "${raw}")`);
    }
    const key = raw.slice(0, eqIdx).trim();
    const value = raw.slice(eqIdx + 1);
    if (key.length === 0 || /\s/.test(key)) {
      throw new Error(`Invalid environment variable name "${key}" in --env`);
    }
    if (FORBIDDEN_ENV_KEYS.has(key)) {
      throw new Error(`Forbidden environment variable name "${key}" in --env`);
    }
    env[key] = value;
  }
  return env;
}

type ParsedRunAsset =
  | { kind: 'url'; id: string; url: string; isWasm: boolean }
  | { kind: 'file'; id: string; filePath: string; isWasm: boolean };

function stripUrlQueryAndHash(rawUrl: string): string {
  const qIdx = rawUrl.indexOf('?');
  const hIdx = rawUrl.indexOf('#');
  let end = rawUrl.length;
  if (qIdx !== -1 && qIdx < end) end = qIdx;
  if (hIdx !== -1 && hIdx < end) end = hIdx;
  return rawUrl.slice(0, end);
}

function deriveAssetIdFromUrl(rawUrl: string): string {
  const clean = stripUrlQueryAndHash(rawUrl);
  const base = path.posix.basename(clean);
  return base && base !== '/' && base !== '.' ? base : 'asset';
}

const CONTROL_CHARS_RE = /[\u0000-\u001f\u007f]/;

function validateRunAssetId(id: string, rawSpec: string): string {
  if (
    id.length === 0 ||
    CONTROL_CHARS_RE.test(id) ||
    id.includes('/') ||
    id.includes('\\') ||
    id.includes('..') ||
    id === '.'
  ) {
    throw new Error(
      `Invalid --asset "${rawSpec}": asset id "${id}" must not contain "/", "\\", "..", control characters, or "."`
    );
  }
  return id;
}

function isCoordinatorOrRemoteAssetUrl(
  target: string,
  existsFn: (filePath: string) => boolean
): boolean {
  if (/^https?:\/\//i.test(target)) {
    return true;
  }
  if (!target.startsWith('/')) {
    return false;
  }
  if (existsFn(path.resolve(target))) {
    return false;
  }
  return target.startsWith('/api/') || target.startsWith('/assets/');
}

export function parseRunAssetSpec(
  raw: string,
  existsFn: (filePath: string) => boolean = existsSync
): ParsedRunAsset {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    throw new Error('--asset value must not be empty');
  }
  if (/^https?:\/\//i.test(trimmed) || trimmed.startsWith('/')) {
    if (isCoordinatorOrRemoteAssetUrl(trimmed, existsFn)) {
      const id = validateRunAssetId(deriveAssetIdFromUrl(trimmed), raw);
      const isWasm =
        stripUrlQueryAndHash(trimmed).toLowerCase().endsWith('.wasm') ||
        id.toLowerCase().endsWith('.wasm');
      return { kind: 'url', id, url: trimmed, isWasm };
    }
    const id = validateRunAssetId(path.basename(trimmed) || 'asset', raw);
    return {
      kind: 'file',
      id,
      filePath: trimmed,
      isWasm:
        trimmed.toLowerCase().endsWith('.wasm') || id.toLowerCase().endsWith('.wasm')
    };
  }

  const eqIdx = trimmed.indexOf('=');
  if (eqIdx === 0) {
    throw new Error(`Invalid --asset "${raw}": asset id before "=" must not be empty`);
  }
  if (eqIdx > 0) {
    const id = validateRunAssetId(trimmed.slice(0, eqIdx).trim(), raw);
    const target = trimmed.slice(eqIdx + 1).trim();
    if (!target) {
      throw new Error(`Invalid --asset "${raw}": path or URL after "=" must not be empty`);
    }
    if (isCoordinatorOrRemoteAssetUrl(target, existsFn)) {
      const isWasm =
        stripUrlQueryAndHash(target).toLowerCase().endsWith('.wasm') ||
        id.toLowerCase().endsWith('.wasm');
      return { kind: 'url', id, url: target, isWasm };
    }
    return {
      kind: 'file',
      id,
      filePath: target,
      isWasm:
        target.toLowerCase().endsWith('.wasm') || id.toLowerCase().endsWith('.wasm')
    };
  }

  const id = validateRunAssetId(path.basename(trimmed) || 'asset', raw);
  return {
    kind: 'file',
    id,
    filePath: trimmed,
    isWasm:
      trimmed.toLowerCase().endsWith('.wasm') || id.toLowerCase().endsWith('.wasm')
  };
}

interface LocalFileMeta {
  resolvedPath: string;
  sha256: string;
  sizeBytes: number;
  basename: string;
}

async function inspectLocalFileMeta(
  filePath: string,
  label: string
): Promise<LocalFileMeta> {
  const resolvedPath = path.resolve(filePath);
  let st: Awaited<ReturnType<typeof stat>>;
  try {
    st = await stat(resolvedPath);
  } catch (err) {
    const code = (err as NodeJS.ErrnoException | undefined)?.code;
    if (code === 'ENOENT') {
      throw new Error(`${label} file not found: ${filePath}`);
    }
    throw err;
  }
  if (!st.isFile()) {
    throw new Error(`${label} path is not a regular file: ${filePath}`);
  }
  const sha256 = await new Promise<string>((resolve, reject) => {
    const hash = createHash('sha256');
    const stream = createReadStream(resolvedPath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('error', reject);
    stream.on('end', () => resolve(hash.digest('hex')));
  });
  return {
    resolvedPath,
    sha256,
    sizeBytes: st.size,
    basename: path.basename(resolvedPath)
  };
}

async function uploadCasAssetFile(
  fetchFn: typeof fetch,
  baseUrl: string,
  meta: LocalFileMeta,
  authToken?: string,
  cfAccess?: CloudflareAccessCredentials
): Promise<{ sha256: string; sizeBytes: number; url: string }> {
  const buf = await readFile(meta.resolvedPath);
  const uploaded = await fetchJson<{
    sha256?: string;
    bytes?: number;
    url?: string;
  }>(
    fetchFn,
    `${baseUrl}/api/assets?filename=${encodeURIComponent(meta.basename)}`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength)
    },
    authToken,
    cfAccess
  );
  const sha256 = uploaded.sha256?.trim() || meta.sha256;
  const sizeBytes =
    typeof uploaded.bytes === 'number' && Number.isFinite(uploaded.bytes)
      ? uploaded.bytes
      : meta.sizeBytes;
  const url = uploaded.url?.trim() || `/api/assets/cas/${sha256}`;
  return { sha256, sizeBytes, url };
}

async function requestSchedulerPlan(
  fetchFn: typeof fetch,
  baseUrl: string,
  spec: JobSpec,
  authToken?: string,
  cfAccess?: CloudflareAccessCredentials
): Promise<MakespanPlanResult> {
  let rawPlan: MakespanPlanResult | { ok?: boolean; plan?: MakespanPlanResult };
  try {
    rawPlan = await fetchJson<
      MakespanPlanResult | { ok?: boolean; plan?: MakespanPlanResult }
    >(
      fetchFn,
      `${baseUrl}/api/scheduler/plan`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ job: spec })
      },
      authToken,
      cfAccess
    );
  } catch (err) {
    if (err instanceof HttpStatusError && err.status === 404) {
      throw new HttpStatusError(
        404,
        `Coordinator at ${baseUrl} does not support /api/scheduler/plan (HTTP 404)`
      );
    }
    throw err;
  }
  if (
    typeof rawPlan === 'object' &&
    rawPlan !== null &&
    'plan' in rawPlan &&
    rawPlan.plan
  ) {
    return rawPlan.plan;
  }
  return rawPlan as MakespanPlanResult;
}

/**
 * Formats a `MakespanPlanResult` from `/api/scheduler/plan` into a readable report.
 */
export function formatMakespanPlanReport(plan: MakespanPlanResult): string {
  const lines: string[] = [];
  const speedup = Number.isFinite(plan.speedupRatio)
    ? `${plan.speedupRatio.toFixed(2)}x`
    : '-';
  lines.push(
    `Makespan Plan: predicted=${formatDurationMs(plan.predictedMakespanMs)} (${Math.round(plan.predictedMakespanMs)}ms)  FIFO=${formatDurationMs(plan.fifoMakespanMs)} (${Math.round(plan.fifoMakespanMs)}ms)  speedup=${speedup}  scheduled=${plan.scheduledTaskCount}  compute=${plan.computeTimeMs.toFixed(1)}ms`
  );

  if (plan.workerAssignments.length > 0) {
    lines.push('');
    lines.push(
      formatTable(
        ['WORKER', 'TASK', 'START', 'END', 'DURATION'],
        plan.workerAssignments.map((a) => [
          a.workerId,
          a.taskKey,
          formatDurationMs(a.startMs),
          formatDurationMs(a.endMs),
          formatDurationMs(a.durationMs)
        ])
      )
    );
  } else if (plan.unschedulableTaskKeys.length === 0) {
    lines.push('No tasks scheduled.');
  }

  if (plan.stragglerHolds.length > 0) {
    lines.push('');
    lines.push(
      `Straggler holds (${plan.stragglerHolds.length}): ${plan.stragglerHolds
        .map((h) => `${h.taskKey}@${h.workerId} (${h.reason})`)
        .join(', ')}`
    );
  }

  if (plan.unschedulableTaskKeys.length > 0) {
    lines.push('');
    lines.push(
      `WARNING: ${plan.unschedulableTaskKeys.length} unschedulable task(s): ${plan.unschedulableTaskKeys.join(', ')}`
    );
  }

  return lines.join('\n');
}

const CLI_COMMANDS = [
  'serve',
  'join',
  'subscribe',
  'nodes',
  'fleet',
  'workers',
  'telemetry',
  'metrics',
  'history',
  'errors',
  'diagnostics',
  'reload',
  'enqueue',
  'train',
  'run',
  'cloud-bridge',
  'assets',
  'plan',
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
  --url <url>                      Coordinator base URL (env TABGRID_URL, default http://127.0.0.1:8765)
  --auth-token <token>             Bearer auth token (env TABGRID_AUTH_TOKEN or TABGRID_TOKEN)
  --cf-access-client-id <id>       Cloudflare Access service-token client ID (env CF_ACCESS_CLIENT_ID)
  --cf-access-client-secret <sec>  Cloudflare Access service-token secret (env CF_ACCESS_CLIENT_SECRET)
  --insecure                       Disable TLS certificate verification (env TABGRID_INSECURE=1)
  --json                           Emit structured JSON output
  -v, --version                    Show CLI version
  -h, --help                       Show this help text

Commands:
  serve              Start the coordinator HTTP/HTTPS/SSE server
                     [--port 8765] [--host 0.0.0.0] [--db ./tabgrid.db]
                     [--assets ./assets] [--ui ./packages/ui/dist]
                     [--auth-token <token>] [--asset-token-secret-file <path>]
                     [--completed-job-retention-days 14] [--coop-coep]
                     [--cors-origin *] [--reaper-interval-ms 5000]
                     [--trust-proxy] [--tls-cert <path> --tls-key <path>] [--https-port 8443]
  join               Subscribe this terminal machine as a worker node
                     (alias: subscribe)
                     [--url http://127.0.0.1:8765] [--auth-token <token>] [--name <host>]
                     [--concurrency 1] [--gpu-concurrency <n>] [--tag <t>]
                     [--no-benchmark] [--allow-remote-js-modules]
                     [--allow-trusted-commands] [--allow-cmd <csv>] [--allowed-command-prefixes <csv>] [--ephemeral-id] [--insecure] [--json]
  nodes              List connected/registered worker nodes and capabilities
  fleet              Show 1-call fleet summary (online workers, GFLOPS, capabilities, active jobs, queue depth)
                     [--json]
  workers prune      Prune offline worker records [--older-than <dur>] [--json]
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
  reload [id|all]    Broadcast a remote reload event to connected clients
                     [--worker <id>] [--when-idle] [--hard] [--reason "..."] [--json]
  enqueue <file|->   Submit a JobSpec JSON file (or stdin with '-')
                     Or quick single-task flags:
                     --name <str> --executor <js-module|wasm-kernel|webgpu-compute|onnx-runtime|builtin-demo>
                     [--entrypoint <url>] [--payload <json>]
                     [--priority N] [--max-attempts N] [--timeout-ms N]
                     [--require-webgpu] [--require-f16] [--require-wasm-simd] [--require-npu]
                     [--allow-cloud-burst]
                     [--min-cores N] [--min-ram N] [--min-buffer-bytes N] [--min-disk-bytes N]
                     [--min-cpu-gflops N] [--min-gpu-gflops N] [--tag <t>]
                     [--owner <agentId>] [--wait] [--timeout 300] [--poll 1000]
  train              Enqueue a trusted native command or training task
                     --cmd "<program>" [--args "<arg1> ..."] [--cwd <dir>]
                     [--tags cuda,mlx] [--gpu] [--allow-cloud-burst] [--timeout <sec>]
                     [--name <name>] [--owner <agentId>] [--wait] [--poll 1000] [--json]
  run <entrypoint>   Zero-ceremony 1-command run for .py, .mjs/.js, .onnx, or .wasm
                     [--shards auto|N] [--profile auto|cpu-light|cpu-heavy|gpu-infer|gpu-train|onnx-web|wasm-cpu|python-ml]
                     [--asset <path|id=path|url>] [--name <str>] [--cwd <dir>]
                     [--env KEY=VAL] [--tag <t>] [--tags <csv>] [--owner <agentId>]
                     [--priority N] [--max-attempts N] [--timeout <sec>] [--poll 1000]
                     [--wait] [--allow-cloud-burst] [--dry-run-plan] [--json] [-- <script-args...>]
  cloud-bridge       Run a ToS-safe host-side cloud batch bridge (zero persistent VM daemons)
                     --provider colab|kaggle|modal [--gpu <H100|A100|A10G|L4|T4>] [--high-mem]
                     [--worker-id <id>] [--name <workerName>] [--coalesce-batch <N>] [--public-url <https://...>]
                     [--cli-bin <path>] [--kaggle-user <user>] [--max-slots <N>]
                     [--freeze-provider <name> --until <ISO8601>] [--encrypt-assets]
                     [--timeout <sec>] [--poll <ms>] [--tag <t>] [--once] [--json]
  assets             Manage zero-copy local assets and TTL/GC pruning (loopback-only)
                     register-local <absPath> [--sha256 <hex>] [--size-bytes <N>] [--ttl <dur>]
                                    [--job <jobId>] [--label <str>] [--verify-sha256] [--json]
                     prune [--expired-only] [--older-than <dur>] [--dry-run] [--json]
  plan <file|->      Dry-run fleet makespan planner for a JobSpec JSON (or stdin '-')
                     [--json]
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

export interface CloudflareAccessCredentials {
  clientId?: string;
  clientSecret?: string;
}

function resolveCloudflareAccessCredentials(
  clientId?: string,
  clientSecret?: string,
  env: NodeJS.ProcessEnv = process.env
): CloudflareAccessCredentials {
  const rawId = clientId ?? env.CF_ACCESS_CLIENT_ID;
  const rawSecret = clientSecret ?? env.CF_ACCESS_CLIENT_SECRET;
  const trimmedId = rawId?.trim();
  const trimmedSecret = rawSecret?.trim();
  return {
    ...(trimmedId ? { clientId: trimmedId } : {}),
    ...(trimmedSecret ? { clientSecret: trimmedSecret } : {})
  };
}

export class HttpStatusError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'HttpStatusError';
    this.status = status;
  }
}

const TRANSIENT_HTTP_STATUSES = new Set([502, 503, 504]);
const TRANSIENT_ERROR_CODES = new Set([
  'ECONNRESET',
  'ETIMEDOUT',
  'ECONNREFUSED',
  'EPIPE',
  'EAI_AGAIN',
  'ENETUNREACH',
  'EHOSTUNREACH',
  'UND_ERR_CONNECT_TIMEOUT',
  'UND_ERR_SOCKET',
  'UND_ERR_HEADERS_TIMEOUT'
]);
const POLL_RETRY_BACKOFF_MS = [2000, 4000, 8000, 15000] as const;
const MAX_CONSECUTIVE_POLL_FAILURES = 12;

export function isTransientPollError(err: unknown): boolean {
  if (err instanceof HttpStatusError) {
    return TRANSIENT_HTTP_STATUSES.has(err.status);
  }
  let current: unknown = err;
  for (let depth = 0; depth < 5 && current !== null && current !== undefined; depth++) {
    if (typeof current === 'object') {
      const rec = current as { code?: unknown; message?: unknown; cause?: unknown };
      if (typeof rec.code === 'string' && TRANSIENT_ERROR_CODES.has(rec.code)) {
        return true;
      }
      if (
        typeof rec.message === 'string' &&
        (/\b(ECONNRESET|ETIMEDOUT|ECONNREFUSED|EPIPE|EAI_AGAIN|fetch failed|socket hang up|network\s*error)\b/i.test(
          rec.message
        ) ||
          /\bHTTP\s+(502|503|504)\b/i.test(rec.message))
      ) {
        return true;
      }
      current = rec.cause;
    } else {
      break;
    }
  }
  return false;
}

export interface FleetWorkerSummary {
  id: string;
  name?: string;
  status: WorkerRecord['status'];
  cpuGflops?: number;
  gpuGflops?: number;
  capabilities: WorkerRecord['capabilities'];
  activeTaskId?: string;
  completedTasks: number;
  failedTasks: number;
}

export interface FleetActiveJobSummary {
  jobId: string;
  name: string;
  status: JobRecord['status'];
  owner: string | null;
  totalTasks: number;
  pendingTasks: number;
  leasedTasks: number;
  completedTasks: number;
  failedTasks: number;
}

export interface FleetSummary {
  timestamp: number;
  buildVersion?: string;
  onlineWorkers: FleetWorkerSummary[];
  cpuGflops: number;
  gpuGflops: number;
  activeJobs: FleetActiveJobSummary[];
  queueDepth: {
    pendingTasks: number;
    leasedTasks: number;
    activeJobs: number;
    total: number;
  };
  stats: ClusterSnapshot['stats'];
}

function extractJobOwner(job: JobRecord): string | null {
  const direct = (job as JobRecord & { owner?: unknown }).owner;
  if (typeof direct === 'string' && direct.trim().length > 0) {
    return direct.trim();
  }
  const metaOwner = job.metadata?.owner;
  if (typeof metaOwner === 'string' && metaOwner.trim().length > 0) {
    return metaOwner.trim();
  }
  return null;
}

/**
 * Builds a concise 1-call fleet summary from a `/api/snapshot` payload.
 */
export function buildFleetSummary(snapshot: ClusterSnapshot): FleetSummary {
  const online = snapshot.workers.filter((w) => w.status !== 'offline');
  let cpuSum = 0;
  let gpuSum = 0;

  const onlineWorkers: FleetWorkerSummary[] = online.map((w) => {
    const cpu = w.capabilities.cpuGflops;
    const gpu = w.capabilities.gpuGflops;
    if (typeof cpu === 'number' && Number.isFinite(cpu)) {
      cpuSum += cpu;
    }
    if (typeof gpu === 'number' && Number.isFinite(gpu)) {
      gpuSum += gpu;
    }
    return {
      id: w.id,
      ...(w.name !== undefined ? { name: w.name } : {}),
      status: w.status,
      ...(cpu !== undefined ? { cpuGflops: cpu } : {}),
      ...(gpu !== undefined ? { gpuGflops: gpu } : {}),
      capabilities: w.capabilities,
      ...(w.activeTaskId !== undefined ? { activeTaskId: w.activeTaskId } : {}),
      completedTasks: w.completedTasks,
      failedTasks: w.failedTasks
    };
  });

  const activeJobs: FleetActiveJobSummary[] = snapshot.jobs
    .filter((j) => j.status === 'pending' || j.status === 'running')
    .map((j) => ({
      jobId: j.id,
      name: j.name,
      status: j.status,
      owner: extractJobOwner(j),
      totalTasks: j.totalTasks,
      pendingTasks: j.pendingTasks,
      leasedTasks: j.leasedTasks,
      completedTasks: j.completedTasks,
      failedTasks: j.failedTasks
    }));

  return {
    timestamp: snapshot.timestamp,
    ...(snapshot.buildVersion !== undefined ? { buildVersion: snapshot.buildVersion } : {}),
    onlineWorkers,
    cpuGflops: Math.round(cpuSum * 100) / 100,
    gpuGflops: Math.round(gpuSum * 100) / 100,
    activeJobs,
    queueDepth: {
      pendingTasks: snapshot.stats.pendingTasks,
      leasedTasks: snapshot.stats.leasedTasks,
      activeJobs: snapshot.stats.activeJobs,
      total: snapshot.stats.pendingTasks + snapshot.stats.leasedTasks
    },
    stats: snapshot.stats
  };
}

/**
 * Formats a FleetSummary into a concise terminal report.
 */
export function formatFleetReport(summary: FleetSummary): string {
  const lines: string[] = [];
  const busyCount = summary.onlineWorkers.filter((w) => w.status === 'busy').length;
  lines.push(
    `Fleet: ${summary.onlineWorkers.length} online (${busyCount} busy)  CPU=${summary.cpuGflops.toFixed(1)} GFLOPS  GPU=${summary.gpuGflops.toFixed(1)} GFLOPS  Queue: ${summary.queueDepth.pendingTasks} pending, ${summary.queueDepth.leasedTasks} leased (${summary.queueDepth.activeJobs} active job(s))`
  );

  if (summary.onlineWorkers.length > 0) {
    lines.push('');
    lines.push(
      formatTable(
        ['ID', 'NAME', 'STATUS', 'CPU/GPU GFLOPS', 'CAPS', 'TAGS'],
        summary.onlineWorkers.map((w) => {
          const c = w.capabilities;
          const caps: string[] = [];
          if (c.webgpu) caps.push(c.shaderF16 ? 'webgpu+f16' : 'webgpu');
          if (c.wasmSimd) caps.push('simd');
          if (c.npu) caps.push('npu');
          if (c.commandExec) caps.push('cmd');
          if (c.nativeGpuBackends?.length) caps.push(...c.nativeGpuBackends);
          return [
            w.id,
            w.name ?? '-',
            w.status,
            `${w.cpuGflops !== undefined ? w.cpuGflops.toFixed(1) : '-'}/${w.gpuGflops !== undefined ? w.gpuGflops.toFixed(1) : '-'}`,
            caps.length > 0 ? caps.join(',') : '-',
            c.tags.length > 0 ? c.tags.join(',') : '-'
          ];
        })
      )
    );
  } else {
    lines.push('No online workers.');
  }

  if (summary.activeJobs.length > 0) {
    lines.push('');
    lines.push(
      formatTable(
        ['JOB ID', 'NAME', 'STATUS', 'OWNER', 'DONE/TOTAL', 'PEND/LEASE'],
        summary.activeJobs.map((j) => [
          j.jobId,
          j.name,
          j.status,
          j.owner ?? '-',
          `${j.completedTasks}/${j.totalTasks}`,
          `${j.pendingTasks}/${j.leasedTasks}`
        ])
      )
    );
  } else {
    lines.push('No active jobs.');
  }

  return lines.join('\n');
}

export async function fetchJson<T>(
  fetchFn: typeof fetch,
  url: string,
  init?: RequestInit,
  authToken?: string,
  cfAccess?: CloudflareAccessCredentials
): Promise<T> {
  const resolvedCf =
    cfAccess !== undefined
      ? {
          clientId: cfAccess.clientId?.trim() || undefined,
          clientSecret: cfAccess.clientSecret?.trim() || undefined
        }
      : resolveCloudflareAccessCredentials();

  let requestInit = init;
  if (authToken || resolvedCf.clientId || resolvedCf.clientSecret) {
    const headers = new Headers(init?.headers);
    if (authToken && !headers.has('authorization')) {
      headers.set('Authorization', `Bearer ${authToken}`);
    }
    if (resolvedCf.clientId && !headers.has('cf-access-client-id')) {
      headers.set('CF-Access-Client-Id', resolvedCf.clientId);
    }
    if (resolvedCf.clientSecret && !headers.has('cf-access-client-secret')) {
      headers.set('CF-Access-Client-Secret', resolvedCf.clientSecret);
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
    throw new HttpStatusError(res.status, errMsg);
  }
  return parsed as T;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export interface PollJobOptions {
  cfAccess?: CloudflareAccessCredentials;
  maxTransientFailures?: number;
  backoffScheduleMs?: readonly number[];
  sleepFn?: (ms: number) => Promise<void>;
}

/**
 * Polls `/api/jobs/:id` until the job reaches a terminal state or `timeoutSec` elapses,
 * retrying transient network errors and HTTP 502/503/504 responses with exponential backoff.
 */
export async function pollJobUntilTerminal(
  fetchFn: typeof fetch,
  baseUrl: string,
  jobId: string,
  timeoutSec: number,
  pollMs: number,
  authToken?: string,
  options?: PollJobOptions
): Promise<{ data: { job: JobRecord; tasks: TaskRecord[] }; timedOut: boolean }> {
  const deadline = Date.now() + timeoutSec * 1000;
  const maxFailures = options?.maxTransientFailures ?? MAX_CONSECUTIVE_POLL_FAILURES;
  const schedule = options?.backoffScheduleMs ?? POLL_RETRY_BACKOFF_MS;
  const waitFn = options?.sleepFn ?? sleep;
  let consecutiveFailures = 0;
  let lastData: { job: JobRecord; tasks: TaskRecord[] } | undefined;

  while (true) {
    try {
      const data = await fetchJson<{ job: JobRecord; tasks: TaskRecord[] }>(
        fetchFn,
        `${baseUrl}/api/jobs/${encodeURIComponent(jobId)}`,
        undefined,
        authToken,
        options?.cfAccess
      );
      consecutiveFailures = 0;
      lastData = data;

      if (isTerminalJobStatus(data.job.status)) {
        return { data, timedOut: false };
      }

      if (Date.now() >= deadline) {
        return { data, timedOut: true };
      }

      const remaining = Math.max(0, deadline - Date.now());
      await waitFn(Math.min(pollMs, remaining));
    } catch (err) {
      if (!isTransientPollError(err)) {
        throw err;
      }
      consecutiveFailures += 1;
      if (consecutiveFailures > maxFailures) {
        throw err;
      }
      const remaining = deadline - Date.now();
      if (remaining <= 0) {
        if (lastData !== undefined) {
          return { data: lastData, timedOut: true };
        }
        throw err;
      }
      const backoffIdx = Math.min(consecutiveFailures - 1, Math.max(0, schedule.length - 1));
      const backoffMs = schedule[backoffIdx] ?? 15000;
      await waitFn(Math.min(backoffMs, remaining));
    }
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
  authToken?: string,
  cfAccess?: CloudflareAccessCredentials
): Promise<number> {
  const { data, timedOut } = await pollJobUntilTerminal(
    fetchFn,
    baseUrl,
    jobId,
    timeoutSec,
    pollMs,
    authToken,
    { cfAccess }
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
  authToken?: string,
  cfAccess?: CloudflareAccessCredentials
): Promise<number> {
  const { data, timedOut } = await pollJobUntilTerminal(
    fetchFn,
    baseUrl,
    jobId,
    timeoutSec,
    pollMs,
    authToken,
    { cfAccess }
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
  opts: { taskIdFilter?: string; authToken?: string; cfAccess?: CloudflareAccessCredentials }
): Promise<TaskLiveLogsResponse[]> {
  if (!opts.taskIdFilter) {
    try {
      const taskLogs = await fetchJson<TaskLiveLogsResponse>(
        fetchFn,
        `${baseUrl}/api/tasks/${encodeURIComponent(targetId)}/logs/live`,
        undefined,
        opts.authToken,
        opts.cfAccess
      );
      return [taskLogs];
    } catch (err) {
      if (err instanceof HttpStatusError) {
        if (err.status !== 404) {
          throw err;
        }
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        if (!/not found/i.test(msg)) {
          throw err;
        }
      }
    }
  }

  const jobData = await fetchJson<{ job: JobRecord; tasks: TaskRecord[] }>(
    fetchFn,
    `${baseUrl}/api/jobs/${encodeURIComponent(targetId)}`,
    undefined,
    opts.authToken,
    opts.cfAccess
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
      opts.authToken,
      opts.cfAccess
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
  const cfAccess = resolveCloudflareAccessCredentials(
    getStringFlag(parsed.flags, 'cf-access-client-id'),
    getStringFlag(parsed.flags, 'cf-access-client-secret'),
    env
  );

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

        const rawEnvRetentionDays = env.TABGRID_COMPLETED_JOB_RETENTION_DAYS?.trim();
        const completedJobRetentionDays =
          getNumberFlag(parsed.flags, 'completed-job-retention-days') ??
          (rawEnvRetentionDays !== undefined && rawEnvRetentionDays.length > 0
            ? Number(rawEnvRetentionDays)
            : dbPath === ':memory:'
              ? 0
              : 14);
        if (
          !Number.isFinite(completedJobRetentionDays) ||
          completedJobRetentionDays < 0
        ) {
          throw new Error(
            `Invalid completed job retention days (${String(completedJobRetentionDays)}). Must be a finite number >= 0.`
          );
        }
        const completedJobRetentionMs =
          completedJobRetentionDays > 0
            ? Math.round(completedJobRetentionDays * 86_400_000)
            : 0;

        const store = new GridStore(dbPath, {
          assetsDir: path.resolve(assetsDir),
          completedJobRetentionMs
        });
        let coord: ReturnType<typeof createCoordinatorServer>;
        let url: string;
        try {
          const rawEnvAssetTokenSecret = env.TABGRID_ASSET_TOKEN_SECRET?.trim();
          const rawEnvAssetTokenPreviousSecret =
            env.TABGRID_ASSET_TOKEN_PREVIOUS_SECRET?.trim();
          const rawExplicitAssetTokenSecretFile =
            getStringFlag(parsed.flags, 'asset-token-secret-file')?.trim() ??
            env.TABGRID_ASSET_TOKEN_SECRET_FILE?.trim();
          const assetTokenSecretFile =
            rawExplicitAssetTokenSecretFile && rawExplicitAssetTokenSecretFile.length > 0
              ? path.resolve(rawExplicitAssetTokenSecretFile)
              : !rawEnvAssetTokenSecret && dbPath !== ':memory:'
                ? path.join(path.dirname(path.resolve(dbPath)), 'secrets', 'asset_hmac.key')
                : undefined;
          const serverOpts: CoordinatorServerOptions & { authToken?: string } = {
            store,
            assetsDir: path.resolve(assetsDir),
            uiDistDir: path.resolve(uiDistDir),
            corsOrigin,
            crossOriginIsolation,
            trustProxy,
            reaperIntervalMs,
            ...(authToken ? { authToken } : {}),
            ...(rawEnvAssetTokenSecret ? { assetTokenSecret: rawEnvAssetTokenSecret } : {}),
            ...(rawEnvAssetTokenPreviousSecret
              ? { assetTokenPreviousSecret: rawEnvAssetTokenPreviousSecret }
              : {}),
            ...(assetTokenSecretFile ? { assetTokenSecretFile } : {}),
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
          ...(cfAccess.clientId ? { cfAccessClientId: cfAccess.clientId } : {}),
          ...(cfAccess.clientSecret ? { cfAccessClientSecret: cfAccess.clientSecret } : {}),
          name,
          concurrency,
          gpuConcurrency,
          tags: tags.length > 0 ? tags : undefined,
          runBenchmark,
          allowRemoteJsModules,
          ephemeralId: getBoolFlag(parsed.flags, 'ephemeral-id'),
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
          authToken,
          cfAccess
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          io.stdout(formatNodesTable(data.workers));
        }
        return 0;
      }

      case 'fleet': {
        const snapshot = await fetchJson<ClusterSnapshot>(
          fetchFn,
          `${baseUrl}/api/snapshot`,
          undefined,
          authToken,
          cfAccess
        );
        const summary = buildFleetSummary(snapshot);
        if (jsonMode) {
          io.stdout(JSON.stringify(summary));
        } else {
          io.stdout(formatFleetReport(summary));
        }
        return 0;
      }

      case 'workers': {
        const subcommand = parsed.positionals[0];
        if (subcommand !== 'prune' || parsed.positionals.length > 1) {
          throw new Error('workers requires subcommand "prune" (e.g. tabgrid workers prune)');
        }
        const olderThanRaw = getStringFlag(parsed.flags, 'older-than');
        let bodyPayload: Record<string, number> = {};
        if (olderThanRaw !== undefined) {
          const now = Date.now();
          const before = parseDurationSince(olderThanRaw, now);
          bodyPayload = { olderThanMs: Math.max(0, now - before) };
        }
        const data = await fetchJson<{
          ok: boolean;
          deletedCount: number;
          deletedWorkerIds: string[];
        }>(
          fetchFn,
          `${baseUrl}/api/workers/prune`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(bodyPayload)
          },
          authToken,
          cfAccess
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          const idsSuffix =
            data.deletedWorkerIds.length > 0 ? `: ${data.deletedWorkerIds.join(', ')}` : '';
          io.stdout(`Pruned ${data.deletedCount} offline worker(s)${idsSuffix}.`);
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
          authToken,
          cfAccess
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
          authToken,
          cfAccess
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
          authToken,
          cfAccess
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
          authToken,
          cfAccess
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          io.stdout(formatDiagnosticsTable(data.events));
        }
        return 0;
      }

      case 'reload': {
        const positionalTarget = parsed.positionals[0];
        const flagWorkerId = getStringFlag(parsed.flags, 'worker');
        if (positionalTarget !== undefined && flagWorkerId !== undefined) {
          throw new Error('Specify either <workerId|all> or --worker <id>, not both');
        }
        let workerId: string | undefined;
        if (positionalTarget !== undefined) {
          const trimmedTarget = positionalTarget.trim();
          if (trimmedTarget.length === 0) {
            throw new Error('reload target must not be empty');
          }
          if (trimmedTarget.toLowerCase() !== 'all') {
            workerId = trimmedTarget;
          }
        } else if (flagWorkerId !== undefined) {
          workerId = flagWorkerId;
        }
        const reason = getStringFlag(parsed.flags, 'reason');
        const whenIdle = getBoolFlag(parsed.flags, 'when-idle');
        const hard = getBoolFlag(parsed.flags, 'hard');
        const payload: Record<string, unknown> = {};
        if (workerId !== undefined) {
          payload.workerId = workerId;
        }
        if (reason !== undefined) {
          payload.reason = reason;
        }
        if (whenIdle) {
          payload.whenIdle = true;
        }
        if (hard) {
          payload.mode = 'hard';
        }
        const data = await fetchJson<WorkerReloadResponse>(
          fetchFn,
          `${baseUrl}/api/workers/reload`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
          },
          authToken,
          cfAccess
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(data));
        } else {
          const target = data.workerId ? `worker ${data.workerId}` : 'all connected clients';
          const modifiers: string[] = [];
          if (whenIdle) modifiers.push('when-idle');
          if (hard) modifiers.push('hard');
          const modSuffix = modifiers.length > 0 ? ` [${modifiers.join(', ')}]` : '';
          const reasonSuffix = data.reason ? ` (${data.reason})` : '';
          io.stdout(
            `Reload requested for ${target}${modSuffix} – buildVersion=${data.buildVersion}${reasonSuffix}.`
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
          const owner = getOwnerFlag(parsed.flags);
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
          spec = attachOwnerToJobSpec(validated.value, owner);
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
          authToken,
          cfAccess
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
            authToken,
            cfAccess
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
          authToken,
          cfAccess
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
            authToken,
            cfAccess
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

      case 'run': {
        const passthroughCount = parsed.passthroughArgs?.length ?? 0;
        const preDashCount = parsed.positionals.length - passthroughCount;
        if (preDashCount < 1 || !parsed.positionals[0]?.trim()) {
          throw new Error('run requires <entrypoint>');
        }
        const entrypointPath = parsed.positionals[0].trim();
        const scriptArgs = parsed.positionals.slice(1);

        const ext = path.extname(entrypointPath).toLowerCase();
        let executor: ExecutorKind;
        if (ext === '.py') {
          executor = 'command';
        } else if (ext === '.mjs' || ext === '.js') {
          executor = 'js-module';
        } else if (ext === '.onnx') {
          executor = 'onnx-runtime';
        } else if (ext === '.wasm') {
          executor = 'wasm-kernel';
        } else {
          throw new Error(
            `Unsupported entrypoint extension "${ext || '(none)'}" for "${entrypointPath}". Supported: .py, .mjs, .js, .onnx, .wasm`
          );
        }

        const dryRunPlan = getBoolFlag(parsed.flags, 'dry-run-plan');
        const shouldWait = getBoolFlag(parsed.flags, 'wait');
        const pollMs = getNumberFlag(parsed.flags, 'poll') ?? 1000;
        const timeoutSec = getNumberFlag(parsed.flags, 'timeout');
        if (timeoutSec !== undefined && timeoutSec <= 0) {
          throw new Error('--timeout must be a finite number > 0');
        }
        if (shouldWait && (!Number.isFinite(pollMs) || pollMs < 10)) {
          throw new Error('--poll must be a finite number >= 10');
        }
        const waitTimeoutSec = timeoutSec ?? 300;
        const taskTimeoutMs =
          timeoutSec !== undefined
            ? Math.min(Math.round(timeoutSec * 1000), 86_400_000)
            : undefined;
        if (taskTimeoutMs !== undefined && taskTimeoutMs <= 0) {
          throw new Error('--timeout must be a finite number > 0');
        }

        const explicitName = getStringFlag(parsed.flags, 'name');
        if (explicitName !== undefined && explicitName.trim().length === 0) {
          throw new Error('--name must be a non-empty string');
        }
        const cwd = getStringFlag(parsed.flags, 'cwd');
        if (cwd !== undefined && cwd.trim().length === 0) {
          throw new Error('--cwd must be a non-empty string');
        }
        const owner = getOwnerFlag(parsed.flags);
        const priority = getNumberFlag(parsed.flags, 'priority');
        const maxAttempts = getNumberFlag(parsed.flags, 'max-attempts');
        if (
          maxAttempts !== undefined &&
          (!Number.isSafeInteger(maxAttempts) || maxAttempts < 1 || maxAttempts > 100)
        ) {
          throw new Error('--max-attempts must be an integer between 1 and 100');
        }

        const userEnv = parseRunEnvEntries(getMultiStringFlag(parsed.flags, 'env'));
        const parsedAssets = getMultiStringFlag(parsed.flags, 'asset').map((raw) =>
          parseRunAssetSpec(raw)
        );
        const hasWasmAsset = parsedAssets.some((a) => a.isWasm);

        const rawProfile = (getStringFlag(parsed.flags, 'profile') ?? 'auto').trim();
        if (!VALID_WORKLOAD_PROFILES.has(rawProfile)) {
          throw new Error(
            `Unknown --profile "${rawProfile}". Valid profiles: ${Array.from(VALID_WORKLOAD_PROFILES).join(', ')}`
          );
        }
        let resolvedProfile: WorkloadProfile = rawProfile as WorkloadProfile;
        if (resolvedProfile === 'auto') {
          if (ext === '.py') {
            resolvedProfile = 'python-ml';
          } else if (ext === '.onnx') {
            resolvedProfile = 'onnx-web';
          } else if (ext === '.wasm') {
            resolvedProfile = 'wasm-cpu';
          } else {
            resolvedProfile = hasWasmAsset ? 'wasm-cpu' : 'cpu-light';
          }
        }

        const rawShards = getStringFlag(parsed.flags, 'shards');
        const shardsModeRaw =
          rawShards !== undefined
            ? rawShards.trim()
            : executor === 'command'
              ? '1'
              : 'auto';
        const isAutoShards = shardsModeRaw.toLowerCase() === 'auto';
        let fixedShardCount = 1;
        if (!isAutoShards) {
          const n = Number(shardsModeRaw);
          if (!Number.isSafeInteger(n) || n < 1 || n > 10_000) {
            throw new Error(
              `--shards must be "auto" or an integer between 1 and 10000 (got "${shardsModeRaw}")`
            );
          }
          fixedShardCount = n;
        }

        const tags = mergeUniqueStrings([
          ...getCsvFlag(parsed.flags, 'tags'),
          ...getCsvFlag(parsed.flags, 'tag')
        ]);

        // Stream-hash all local files + verify regular files up front so missing
        // files/directories fail before any network mutation and dry-run skips buffering/uploads.
        const entryMeta = await inspectLocalFileMeta(entrypointPath, 'Entrypoint');
        const localAssetMetas = new Map<ParsedRunAsset, LocalFileMeta>();
        for (const asset of parsedAssets) {
          if (asset.kind === 'file') {
            localAssetMetas.set(
              asset,
              await inspectLocalFileMeta(asset.filePath, 'Asset')
            );
          }
        }

        const reservedEntryAssetId =
          ext === '.py'
            ? entryMeta.basename
            : ext === '.onnx'
              ? 'model'
              : ext === '.wasm'
                ? 'kernel-wasm'
                : undefined;

        const previewDefaultAssets: AssetRef[] = [];
        const previewById = new Map<string, AssetRef>();
        if (reservedEntryAssetId) {
          const previewEntryRef: AssetRef = {
            id: reservedEntryAssetId,
            url: `/api/assets/cas/${entryMeta.sha256}`,
            sha256: entryMeta.sha256,
            sizeBytes: entryMeta.sizeBytes
          };
          previewDefaultAssets.push(previewEntryRef);
          previewById.set(reservedEntryAssetId, previewEntryRef);
        }

        for (const asset of parsedAssets) {
          if (
            (ext === '.onnx' && asset.id === 'model') ||
            (ext === '.wasm' && asset.id === 'kernel-wasm')
          ) {
            throw new Error(
              `Asset id "${asset.id}" is reserved for the ${ext} entrypoint`
            );
          }
          const previewRef: AssetRef =
            asset.kind === 'file'
              ? (() => {
                  const meta = localAssetMetas.get(asset)!;
                  return {
                    id: asset.id,
                    url: `/api/assets/cas/${meta.sha256}`,
                    sha256: meta.sha256,
                    sizeBytes: meta.sizeBytes
                  };
                })()
              : { id: asset.id, url: asset.url };
          const existing = previewById.get(asset.id);
          if (existing) {
            const sameTarget =
              (existing.sha256 && previewRef.sha256 && existing.sha256 === previewRef.sha256) ||
              existing.url === previewRef.url;
            if (!sameTarget) {
              throw new Error(`Duplicate asset id "${asset.id}"`);
            }
            continue;
          }
          previewById.set(asset.id, previewRef);
          previewDefaultAssets.push(previewRef);
        }

        const explicitRequirements: TaskRequirements = {};
        if (tags.length > 0) {
          explicitRequirements.tags = tags;
        }
        if (executor === 'command') {
          explicitRequirements.requireCommand = true;
        }
        if (getBoolFlag(parsed.flags, 'allow-cloud-burst')) {
          explicitRequirements.allowCloudBurst = true;
        }
        const expandedProfile = expandWorkloadProfile(
          resolvedProfile,
          previewDefaultAssets.length > 0 ? previewDefaultAssets : undefined,
          Object.keys(explicitRequirements).length > 0
            ? explicitRequirements
            : undefined
        );

        let shardCount = fixedShardCount;
        if (isAutoShards) {
          const workersRes = await fetchJson<{ workers: WorkerRecord[] }>(
            fetchFn,
            `${baseUrl}/api/workers`,
            undefined,
            authToken,
            cfAccess
          );
          const nowMs = Date.now();
          let eligibleCount = 0;
          for (const w of workersRes.workers) {
            if (
              isEligibleOnlineWorker(
                {
                  id: w.id,
                  name: w.name,
                  status: w.status,
                  capabilities: w.capabilities,
                  lastHeartbeatAt: w.lastHeartbeatAt,
                  telemetry: w.telemetry,
                  goal: w.goal
                },
                {
                  executor,
                  requirements: expandedProfile.requirements,
                  assets: previewDefaultAssets
                },
                nowMs
              )
            ) {
              eligibleCount += 1;
            }
          }
          shardCount = Math.max(1, Math.min(64, eligibleCount * 2));
        }

        // Upload entrypoint + local assets when not in --dry-run-plan mode,
        // deduplicating uploads by both asset.id and SHA-256.
        let entryUrl = `/api/assets/cas/${entryMeta.sha256}`;
        let finalDefaultAssets: AssetRef[] = previewDefaultAssets;
        if (!dryRunPlan) {
          const uploadedBySha256 = new Map<
            string,
            { sha256: string; sizeBytes: number; url: string }
          >();
          const uploadedEntry = await uploadCasAssetFile(
            fetchFn,
            baseUrl,
            entryMeta,
            authToken,
            cfAccess
          );
          uploadedBySha256.set(entryMeta.sha256, uploadedEntry);
          entryUrl = uploadedEntry.url;
          const uploadedMap = new Map<string, AssetRef>();
          finalDefaultAssets = [];

          if (reservedEntryAssetId) {
            const entryRef: AssetRef = {
              id: reservedEntryAssetId,
              url: uploadedEntry.url,
              sha256: uploadedEntry.sha256,
              sizeBytes: uploadedEntry.sizeBytes
            };
            uploadedMap.set(reservedEntryAssetId, entryRef);
            finalDefaultAssets.push(entryRef);
          }

          for (const asset of parsedAssets) {
            if (uploadedMap.has(asset.id)) {
              continue;
            }
            let finalRef: AssetRef;
            if (asset.kind === 'file') {
              const meta = localAssetMetas.get(asset)!;
              let uploaded = uploadedBySha256.get(meta.sha256);
              if (!uploaded) {
                uploaded = await uploadCasAssetFile(
                  fetchFn,
                  baseUrl,
                  meta,
                  authToken,
                  cfAccess
                );
                uploadedBySha256.set(meta.sha256, uploaded);
              }
              finalRef = {
                id: asset.id,
                url: uploaded.url,
                sha256: uploaded.sha256,
                sizeBytes: uploaded.sizeBytes
              };
            } else {
              finalRef = { id: asset.id, url: asset.url };
            }
            uploadedMap.set(asset.id, finalRef);
            finalDefaultAssets.push(finalRef);
          }
        }

        const tasks: TaskSpec[] = [];
        for (let i = 0; i < shardCount; i++) {
          let payload: Record<string, unknown>;
          let taskEntrypoint: string | undefined;

          if (executor === 'command') {
            payload = {
              command: 'python',
              args: [entryMeta.basename, ...scriptArgs],
              scriptAsset: entryMeta.basename,
              ...(cwd !== undefined ? { cwd: cwd.trim() } : {}),
              ...(taskTimeoutMs !== undefined ? { timeoutMs: taskTimeoutMs } : {}),
              env: {
                ...userEnv,
                TABGRID_SHARD_INDEX: String(i),
                TABGRID_SHARD_COUNT: String(shardCount)
              },
              shard: i,
              totalShards: shardCount
            };
          } else if (executor === 'js-module') {
            taskEntrypoint = entryUrl;
            payload = {
              ...(scriptArgs.length > 0 ? { args: scriptArgs } : {}),
              ...(Object.keys(userEnv).length > 0 ? { env: userEnv } : {}),
              shard: i,
              totalShards: shardCount
            };
          } else if (executor === 'onnx-runtime') {
            payload = {
              modelAssetId: 'model',
              modelUrl: entryUrl,
              ...(scriptArgs.length > 0 ? { args: scriptArgs } : {}),
              ...(Object.keys(userEnv).length > 0 ? { env: userEnv } : {}),
              shard: i,
              totalShards: shardCount
            };
          } else {
            taskEntrypoint = 'kernel-wasm';
            payload = {
              ...(scriptArgs.length > 0 ? { args: scriptArgs } : {}),
              ...(Object.keys(userEnv).length > 0 ? { env: userEnv } : {}),
              shard: i,
              totalShards: shardCount
            };
          }

          tasks.push({
            key: `shard-${i}`,
            executor,
            ...(taskEntrypoint !== undefined ? { entrypoint: taskEntrypoint } : {}),
            payload,
            ...(priority !== undefined ? { priority } : {}),
            ...(maxAttempts !== undefined ? { maxAttempts } : {}),
            ...(taskTimeoutMs !== undefined ? { timeoutMs: taskTimeoutMs } : {})
          });
        }

        const jobName = explicitName?.trim() || `run:${entryMeta.basename}`;
        const rawSpec: JobSpec = {
          name: jobName,
          ...(priority !== undefined ? { priority } : {}),
          ...(owner ? { metadata: { owner } } : {}),
          ...(finalDefaultAssets.length > 0
            ? { defaultAssets: finalDefaultAssets }
            : {}),
          ...(Object.keys(expandedProfile.requirements).length > 0
            ? { defaultRequirements: expandedProfile.requirements }
            : {}),
          defaultScheduling: { profile: resolvedProfile },
          tasks
        };

        const validatedSpec = validateJobSpec(rawSpec);
        if (!validatedSpec.ok) {
          throw new Error(validatedSpec.error);
        }
        const spec = attachOwnerToJobSpec(validatedSpec.value, owner);

        if (dryRunPlan) {
          const plan = await requestSchedulerPlan(
            fetchFn,
            baseUrl,
            spec,
            authToken,
            cfAccess
          );
          if (jsonMode) {
            io.stdout(JSON.stringify(plan));
          } else {
            io.stdout(formatMakespanPlanReport(plan));
          }
          return plan.unschedulableTaskKeys.length > 0 ? 1 : 0;
        }

        const created = await fetchJson<{ job: JobRecord; tasks: TaskRecord[] }>(
          fetchFn,
          `${baseUrl}/api/jobs`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(spec)
          },
          authToken,
          cfAccess
        );

        if (shouldWait) {
          if (!jsonMode) {
            io.stdout(
              `Enqueued job ${created.job.id} (${created.job.name}) [${resolvedProfile}] with ${created.tasks.length} task(s).`
            );
          }
          if (executor === 'command' && created.tasks.length === 1) {
            return await waitForTrainJob(
              fetchFn,
              baseUrl,
              created.job.id,
              waitTimeoutSec,
              pollMs,
              jsonMode,
              io,
              authToken,
              cfAccess
            );
          }
          const { data, timedOut } = await pollJobUntilTerminal(
            fetchFn,
            baseUrl,
            created.job.id,
            waitTimeoutSec,
            pollMs,
            authToken,
            { cfAccess }
          );
          if (timedOut) {
            if (jsonMode) {
              io.stdout(JSON.stringify({ ...data, timedOut: true }));
            } else {
              io.stderr(
                `Timed out after ${waitTimeoutSec}s waiting for job ${created.job.id} (status: ${data.job.status}).`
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
            for (const t of data.tasks) {
              if (t.result !== undefined) {
                io.stdout(`  ${t.key} [${t.status}]: ${JSON.stringify(t.result)}`);
              } else if (t.error) {
                io.stderr(`  ${t.key} [${t.status}] error: ${t.error}`);
              }
            }
          }
          return data.job.status === 'completed' ? 0 : 1;
        }

        if (jsonMode) {
          io.stdout(JSON.stringify(created));
        } else {
          io.stdout(
            `Enqueued job ${created.job.id} (${created.job.name}) [${resolvedProfile}] with ${created.tasks.length} task(s).`
          );
        }
        return 0;
      }

      case 'cloud-bridge': {
        const rawProvider = getStringFlag(parsed.flags, 'provider')?.trim().toLowerCase();
        if (
          rawProvider !== 'colab' &&
          rawProvider !== 'kaggle' &&
          rawProvider !== 'modal'
        ) {
          throw new Error(
            'cloud-bridge requires --provider <colab|kaggle|modal>'
          );
        }
        const provider: CloudProviderName = rawProvider;
        const gpu = getStringFlag(parsed.flags, 'gpu')?.trim().toUpperCase();
        const highMem = getBoolFlag(parsed.flags, 'high-mem');
        const workerName = getStringFlag(parsed.flags, 'name')?.trim();
        const explicitWorkerId = getStringFlag(parsed.flags, 'worker-id')?.trim();
        const workerId =
          explicitWorkerId && explicitWorkerId.length > 0
            ? explicitWorkerId
            : `wrk_cloud_${provider}_${(gpu || 'default').toLowerCase().replace(/[^a-z0-9]+/g, '_')}`;
        const coalesceBatch = getNumberFlag(parsed.flags, 'coalesce-batch') ?? 4;
        if (!Number.isInteger(coalesceBatch) || coalesceBatch < 1 || coalesceBatch > 64) {
          throw new Error('--coalesce-batch must be an integer between 1 and 64');
        }
        const publicUrl = getStringFlag(parsed.flags, 'public-url')?.trim();
        const cliBin = getStringFlag(parsed.flags, 'cli-bin')?.trim();
        const kaggleUser =
          getStringFlag(parsed.flags, 'kaggle-user')?.trim() ??
          env.KAGGLE_USERNAME?.trim();
        const maxSlots = getNumberFlag(parsed.flags, 'max-slots');
        if (
          maxSlots !== undefined &&
          (!Number.isInteger(maxSlots) || maxSlots < 1 || maxSlots > 16)
        ) {
          throw new Error('--max-slots must be an integer between 1 and 16');
        }
        const timeoutSec = getNumberFlag(parsed.flags, 'timeout');
        if (timeoutSec !== undefined && timeoutSec <= 0) {
          throw new Error('--timeout must be a finite number > 0');
        }
        const pollMs = getNumberFlag(parsed.flags, 'poll');
        if (pollMs !== undefined && pollMs < 10) {
          throw new Error('--poll must be a finite number >= 10');
        }
        const freezeProviderRaw = getStringFlag(parsed.flags, 'freeze-provider')
          ?.trim()
          .toLowerCase();
        const untilRaw = getStringFlag(parsed.flags, 'until')?.trim();
        if (Boolean(freezeProviderRaw) !== Boolean(untilRaw)) {
          throw new Error(
            '--freeze-provider and --until must be provided together'
          );
        }
        const cliFreezeRules: ProviderFreezeRule[] = [];
        if (freezeProviderRaw && untilRaw) {
          if (
            freezeProviderRaw !== 'colab' &&
            freezeProviderRaw !== 'kaggle' &&
            freezeProviderRaw !== 'modal'
          ) {
            throw new Error(
              `Invalid --freeze-provider "${freezeProviderRaw}". Expected colab, kaggle, or modal.`
            );
          }
          cliFreezeRules.push(createFreezeRule(freezeProviderRaw, untilRaw));
        }
        const freezeRules = buildFreezeRules(
          cliFreezeRules,
          env.TABGRID_CLOUD_FREEZE,
          false
        );
        const encryptAssets = getBoolFlag(parsed.flags, 'encrypt-assets');
        const once = getBoolFlag(parsed.flags, 'once');
        const tags = mergeUniqueStrings([
          ...getCsvFlag(parsed.flags, 'tags'),
          ...getCsvFlag(parsed.flags, 'tag')
        ]);

        let adapter: CloudProviderAdapter;
        if (provider === 'colab') {
          adapter = new ColabAdapter({
            ...(cliBin ? { cliBin } : {}),
            ...(gpu ? { gpu } : {}),
            ...(highMem ? { highMem } : {}),
            ...(maxSlots !== undefined ? { maxSlots } : {}),
            freezeRules,
            ...(tags.length > 0 ? { tags } : {})
          });
        } else if (provider === 'kaggle') {
          adapter = new KaggleAdapter({
            ...(cliBin ? { cliBin } : {}),
            ...(kaggleUser ? { kaggleUser } : {}),
            ...(pollMs !== undefined ? { pollIntervalMs: pollMs } : {}),
            freezeRules,
            ...(tags.length > 0 ? { tags } : {})
          });
        } else {
          adapter = new ModalAdapter({
            ...(cliBin ? { cliBin } : {}),
            ...(gpu ? { gpu } : {}),
            ...(timeoutSec !== undefined ? { timeoutSec: Math.round(timeoutSec) } : {}),
            freezeRules,
            ...(tags.length > 0 ? { tags } : {})
          });
        }

        const bridge = new CloudBridge(
          {
            coordinatorUrl: baseUrl,
            ...(publicUrl ? { publicUrl } : {}),
            provider,
            workerId,
            ...(workerName ? { workerName } : {}),
            ...(authToken ? { authToken } : {}),
            ...(cfAccess.clientId ? { cfAccessClientId: cfAccess.clientId } : {}),
            ...(cfAccess.clientSecret
              ? { cfAccessClientSecret: cfAccess.clientSecret }
              : {}),
            coalesceBatch,
            ...(pollMs !== undefined ? { pollIntervalMs: pollMs } : {}),
            encryptAssets,
            freezeRules,
            fetchFn
          },
          adapter
        );

        if (once) {
          await bridge.registerWorker();
          const outcome = await bridge.runOnce();
          await bridge.stop();
          if (jsonMode) {
            io.stdout(JSON.stringify(outcome));
          } else {
            const detailSuffix =
              outcome.status === 'unavailable' && outcome.availability.reason
                ? ` (${outcome.availability.reason}${
                    outcome.availability.detail
                      ? `: ${outcome.availability.detail}`
                      : ''
                  })`
                : '';
            io.stdout(
              `cloud-bridge (${provider}) runOnce: status=${outcome.status}${detailSuffix}`
            );
          }
          return 0;
        }

        if (jsonMode) {
          io.stdout(
            JSON.stringify({
              event: 'starting',
              provider,
              workerId,
              coordinatorUrl: baseUrl,
              publicUrl: publicUrl ?? baseUrl,
              coalesceBatch,
              encryptAssets
            })
          );
        } else {
          io.stdout(
            `TabGrid cloud-bridge started for provider=${provider} workerId=${workerId} (coalesceBatch=${coalesceBatch}, coordinator=${baseUrl})`
          );
        }
        let stopping = false;
        const shutdown = (): void => {
          if (stopping) {
            return;
          }
          stopping = true;
          void bridge.stop();
        };
        process.on('SIGINT', shutdown);
        process.on('SIGTERM', shutdown);
        try {
          await bridge.start();
        } finally {
          process.removeListener('SIGINT', shutdown);
          process.removeListener('SIGTERM', shutdown);
        }
        return 0;
      }

      case 'assets': {
        const subcommand = parsed.positionals[0];
        if (subcommand === 'register-local') {
          const targetPath = parsed.positionals[1];
          if (!targetPath || parsed.positionals.length > 2) {
            throw new Error(
              'assets register-local requires <absPath> (e.g. tabgrid assets register-local D:\\tmp\\shard.tar)'
            );
          }
          const body: Record<string, unknown> = {
            path: targetPath
          };
          const sha256 = getStringFlag(parsed.flags, 'sha256')?.trim();
          if (sha256) body.sha256 = sha256;
          const sizeBytes = getNumberFlag(parsed.flags, 'size-bytes');
          if (sizeBytes !== undefined) body.sizeBytes = sizeBytes;
          const ttlRaw = getStringFlag(parsed.flags, 'ttl')?.trim();
          if (ttlRaw) {
            const now = Date.now();
            body.ttlMs = Math.max(0, now - parseDurationSince(ttlRaw, now));
          }
          const jobId = getStringFlag(parsed.flags, 'job')?.trim();
          if (jobId) body.jobId = jobId;
          const label = getStringFlag(parsed.flags, 'label')?.trim();
          if (label) body.label = label;
          if (getBoolFlag(parsed.flags, 'verify-sha256')) {
            body.verifySha256 = true;
          }
          const data = await fetchJson<{
            sha256: string;
            bytes: number;
            url: string;
            kind: string;
            expiresAt?: number;
          }>(
            fetchFn,
            `${baseUrl}/api/assets/register-local`,
            {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(body)
            },
            authToken,
            cfAccess
          );
          if (jsonMode) {
            io.stdout(JSON.stringify(data));
          } else {
            io.stdout(
              `Registered local asset ${data.sha256} (${formatBytes(data.bytes)}) -> ${data.url}`
            );
          }
          return 0;
        }
        if (subcommand === 'prune') {
          if (parsed.positionals.length > 1) {
            throw new Error('assets prune takes no positional arguments');
          }
          const body: Record<string, unknown> = {};
          if (getBoolFlag(parsed.flags, 'expired-only')) {
            body.expiredOnly = true;
          }
          const olderThanRaw = getStringFlag(parsed.flags, 'older-than')?.trim();
          if (olderThanRaw) {
            const now = Date.now();
            body.olderThanMs = Math.max(0, now - parseDurationSince(olderThanRaw, now));
          }
          if (getBoolFlag(parsed.flags, 'dry-run')) {
            body.dryRun = true;
          }
          const data = await fetchJson<{
            ok: boolean;
            dryRun: boolean;
            deletedCasCount: number;
            deletedLocalRefCount: number;
            deletedUploadCount: number;
            reclaimedBytes: number;
          }>(
            fetchFn,
            `${baseUrl}/api/assets/prune`,
            {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(body)
            },
            authToken,
            cfAccess
          );
          if (jsonMode) {
            io.stdout(JSON.stringify(data));
          } else {
            io.stdout(
              `${data.dryRun ? '[dry-run] Would prune' : 'Pruned'} ${data.deletedCasCount} CAS blob(s), ${data.deletedLocalRefCount} local ref(s), ${data.deletedUploadCount} upload dir(s) (reclaimed ${formatBytes(data.reclaimedBytes)}).`
            );
          }
          return 0;
        }
        throw new Error(
          'assets requires subcommand "register-local <absPath>" or "prune"'
        );
      }

      case 'plan': {
        const target = parsed.positionals[0];
        if (!target) {
          throw new Error('plan requires <file.json | ->');
        }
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

        const plan = await requestSchedulerPlan(
          fetchFn,
          baseUrl,
          validated.value,
          authToken,
          cfAccess
        );
        if (jsonMode) {
          io.stdout(JSON.stringify(plan));
        } else {
          io.stdout(formatMakespanPlanReport(plan));
        }
        return plan.unschedulableTaskKeys.length > 0 ? 1 : 0;
      }

      case 'jobs': {
        const data = await fetchJson<{ jobs: JobRecord[] }>(
          fetchFn,
          `${baseUrl}/api/jobs`,
          undefined,
          authToken,
          cfAccess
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
          authToken,
          cfAccess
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
                  authToken,
                  cfAccess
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
          authToken,
          cfAccess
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
          authToken,
          cfAccess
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
          authToken,
          cfAccess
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
          authToken,
          cfAccess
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
          authToken,
          cfAccess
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
          authToken,
          cfAccess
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
