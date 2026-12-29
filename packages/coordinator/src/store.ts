import { createHash, randomUUID } from 'node:crypto';
import {
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  unlinkSync,
  writeFileSync
} from 'node:fs';
import { join } from 'node:path';
import type { DatabaseSync } from 'node:sqlite';
import {
  computeAssetCacheAffinityBonus,
  estimateTaskDurationMs,
  ewmaStatsKey,
  expandWorkloadProfile,
  isGpuTask,
  scoreWorkerFit,
  selectBestTaskVariant,
  shouldHoldForFasterWorker,
  simulateJobMakespan,
  taskProfileKey,
  validateCachedAssetHashes,
  type AssetRef,
  type BootFailuresSummary,
  type ClusterSnapshot,
  type ClusterStats,
  type DeviceCapabilities,
  type DeviceMetrics,
  type EwmaDurationStat,
  type EwmaStatsMap,
  type ExecutionRecord,
  type ExecutionStatus,
  type ExecutorKind,
  type ExecutorMetrics,
  type GridEvent,
  type JobRecord,
  type JobSpec,
  type JobStatus,
  type LeaseGrant,
  type MakespanPlanResult,
  type MetricsSnapshot,
  type RunnerPerformanceTelemetry,
  type SchedulerTaskInput,
  type SchedulerWorkerView,
  type SchedulingHints,
  type TaskCheckpoint,
  type TaskCheckpointSubmission,
  type TaskFailureSubmission,
  type TaskGoalTelemetry,
  type TaskRecord,
  type TaskRequirements,
  type TaskResultSubmission,
  type TaskStatus,
  type TaskVariant,
  type TimelineBucket,
  type WorkerRecord,
  type WorkerStatus,
  type WorkerTelemetryRecord
} from '@tabgrid/protocol';
import { openDatabase } from './db.js';

export class NotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'NotFoundError';
  }
}

export class ConflictError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ConflictError';
  }
}

export class ValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ValidationError';
  }
}

export interface DeleteJobOptions {
  force?: boolean;
}

export interface PruneJobsOptions {
  olderThanMs?: number;
  statuses?: JobStatus[];
}

export interface PruneJobsResult {
  deletedCount: number;
  deletedJobIds: string[];
}

export interface CasRefPointer {
  __casRef: string;
  sizeBytes: number;
}

export interface IncrementalVacuumResult {
  ran: boolean;
  autoVacuumMode: number;
  freelistBefore: number;
  freelistAfter: number;
}

export interface DbMaintenanceResult {
  prunedJobs: PruneJobsResult;
  vacuum: IncrementalVacuumResult;
}

export type EnableIncrementalAutoVacuumResult =
  | {
      vacuumed: false;
      reason: 'active_work_in_progress';
      activeJobs: number;
      activeTasks: number;
    }
  | {
      vacuumed: true;
      pageCountBefore: number;
      pageCountAfter: number;
      autoVacuumBefore: number;
      autoVacuumAfter: number;
    };

export const DEFAULT_RESULT_CAS_SPILL_THRESHOLD_BYTES = 32 * 1024;
export const DEFAULT_COMPLETED_JOB_RETENTION_MS = 14 * 24 * 60 * 60 * 1000;

export interface DeleteWorkerOptions {
  force?: boolean;
}

export interface PruneWorkersOptions {
  olderThanMs?: number;
}

export interface PruneWorkersResult {
  deletedCount: number;
  deletedWorkerIds: string[];
}

export interface GridStoreOptions {
  defaultLeaseMs?: number;
  workerOfflineMs?: number;
  staleOfflineWorkerRetentionMs?: number;
  recentTasksLimit?: number;
  startupGraceMs?: number;
  assetsDir?: string;
  resultCasSpillThresholdBytes?: number;
  completedJobRetentionMs?: number;
  onEvent?: (event: GridEvent) => void;
}

export interface MetricsQueryOptions {
  since?: number;
  until?: number;
  workerId?: string;
  jobId?: string;
  bucketMs?: number;
  limit?: number;
}

export interface DiagnosticEventInput {
  timestamp?: number;
  source: string;
  level: string;
  category: string;
  message: string;
  stack?: string;
  workerId?: string;
  taskId?: string;
  jobId?: string;
  context?: Record<string, unknown>;
}

export interface DiagnosticEventRecord {
  id: number;
  timestamp: number;
  source: string;
  level: string;
  category: string;
  message: string;
  stack?: string;
  workerId?: string;
  taskId?: string;
  jobId?: string;
  context?: Record<string, unknown>;
}

export interface DiagnosticsQueryOptions {
  source?: string;
  level?: string;
  category?: string;
  workerId?: string;
  since?: number;
  limit?: number;
}

export interface WorkerThroughputStatRecord {
  workerId: string;
  executor: ExecutorKind;
  profile: string;
  ewmaDurationMs: number;
  sampleCount: number;
  failEwma: number;
  updatedAt: number;
}

type ExtendedSchedulingHints = SchedulingHints & {
  allowStragglerHold?: boolean;
  maxHoldMs?: number;
};

interface JobRow {
  id: string;
  name: string;
  owner: string | null;
  description: string | null;
  metadata_json: string | null;
  status: JobStatus;
  priority: number;
  depends_on_json: string | null;
  default_scheduling_json: string | null;
  default_variants_json: string | null;
  total_tasks: number;
  pending_tasks: number;
  leased_tasks: number;
  completed_tasks: number;
  failed_tasks: number;
  cancelled_tasks: number;
  created_at: number;
  updated_at: number;
  finished_at: number | null;
}

interface WorkerThroughputRow {
  worker_id: string;
  executor: ExecutorKind;
  profile: string;
  ewma_duration_ms: number;
  sample_count: number;
  fail_ewma: number;
  updated_at: number;
}

interface WorkerRow {
  id: string;
  name: string | null;
  status: WorkerStatus;
  capabilities_json: string;
  active_task_id: string | null;
  active_lease_token: string | null;
  completed_tasks: number;
  failed_tasks: number;
  last_heartbeat_at: number;
  connected_at: number;
  user_agent: string | null;
  telemetry_json: string | null;
  goal_json: string | null;
}

interface WorkerTelemetryRow {
  id: number;
  worker_id: string;
  sampled_at: number;
  active_task_id: string | null;
  telemetry_json: string;
  goal_json: string | null;
}

interface TaskRow {
  id: string;
  job_id: string;
  task_key: string;
  seq: number;
  executor: ExecutorKind;
  entrypoint: string | null;
  payload_json: string;
  assets_json: string;
  base_executor: ExecutorKind | null;
  base_entrypoint: string | null;
  base_payload_json: string | null;
  base_assets_json: string | null;
  requirements_json: string | null;
  scheduling_json: string | null;
  variants_json: string | null;
  selected_variant_id: string | null;
  status: TaskStatus;
  priority: number;
  attempts: number;
  max_attempts: number;
  timeout_ms: number;
  worker_id: string | null;
  lease_token: string | null;
  lease_expires_at: number | null;
  progress: number;
  progress_message: string | null;
  checkpoint_json: string | null;
  goal_json: string | null;
  resumed_from_checkpoint: number;
  result_json: string | null;
  error: string | null;
  created_at: number;
  updated_at: number;
  started_at: number | null;
  finished_at: number | null;
  duration_ms: number | null;
}

interface TaskCountsRow {
  pending_tasks: number;
  leased_tasks: number;
  completed_tasks: number;
  failed_tasks: number;
  cancelled_tasks: number;
}

interface ExecutionRow {
  id: number;
  task_id: string;
  job_id: string;
  task_key: string;
  executor: ExecutorKind;
  worker_id: string;
  worker_name: string;
  platform: string;
  gpu_renderer: string;
  status: ExecutionStatus;
  attempt: number;
  started_at: number;
  finished_at: number;
  duration_ms: number;
  error: string | null;
}

interface DiagnosticEventRow {
  id: number;
  timestamp: number;
  source: string;
  level: string;
  category: string;
  message: string;
  stack: string | null;
  worker_id: string | null;
  task_id: string | null;
  job_id: string | null;
  context_json: string | null;
}

const DEFAULT_LEASE_MS = 60_000;
const DEFAULT_WORKER_OFFLINE_MS = 90_000;
const DEFAULT_STALE_OFFLINE_WORKER_RETENTION_MS = 24 * 60 * 60 * 1000;
const DEFAULT_STARTUP_GRACE_MS = 60_000;
const IOS_UA_PATTERN = /iPhone|iPad|iPod/i;
const IPHONE_UA_PATTERN = /iPhone|iPod/i;
const SOFTWARE_WEBGPU_RENDERER_PATTERN = /swiftshader|llvmpipe|softpipe|lavapipe/i;
const IOS_MAX_ASSET_BYTES = 32 * 1024 * 1024;
const SOFTWARE_WEBGPU_MAX_ASSET_BYTES = 48 * 1024 * 1024;
const IOS_IPAD_MEMORY_CAP_GB = 1.0;
const IOS_IPHONE_MEMORY_CAP_GB = 0.75;
const ALLOWED_WORKER_STATUSES: ReadonlySet<WorkerStatus> = new Set<WorkerStatus>([
  'online',
  'busy',
  'draining',
  'reconnecting',
  'offline'
]);
const DEFAULT_TASK_MAX_ATTEMPTS = 3;
const DEFAULT_TASK_TIMEOUT_MS = 300_000;
const DEFAULT_RECENT_TASKS_LIMIT = 100;
const MAX_SNAPSHOT_WORKERS = 500;
const MAX_SNAPSHOT_JOBS = 200;
const MAX_SNAPSHOT_BLOB_BYTES = 4_096;
const MAX_TAGS = 64;
const MAX_ASSETS = 128;
const MAX_CACHED_ASSET_HASHES = 64;
const MAX_WORKER_THROUGHPUT_STATS_PER_WORKER = 128;
const EWMA_ALPHA = 0.25;
const DEFAULT_WORKER_TELEMETRY_LIMIT = 100;
const MAX_WORKER_TELEMETRY_SAMPLES = 500;
const MAX_GLOBAL_WORKER_TELEMETRY_ROWS = 25_000;
const MAX_GLOBAL_TASK_EXECUTION_ROWS = 100_000;
const DEFAULT_METRICS_LIMIT = 50;
const MAX_METRICS_LIMIT = 1_000;
const DEFAULT_DIAGNOSTICS_LIMIT = 50;
const MAX_DIAGNOSTICS_LIMIT = 500;
const MAX_DIAGNOSTIC_EVENTS = 2_000;
const MIN_RATE_WINDOW_MS = 1_000;

function mergeTags(base?: string[], override?: string[]): string[] | undefined {
  if (!base && !override) {
    return undefined;
  }
  const seen = new Set<string>();
  const out: string[] = [];
  for (const list of [override ?? [], base ?? []]) {
    for (const raw of list) {
      if (out.length >= MAX_TAGS) {
        break;
      }
      const trimmed = raw.trim();
      const key = trimmed.toLowerCase();
      if (trimmed.length > 0 && !seen.has(key)) {
        seen.add(key);
        out.push(trimmed);
      }
    }
    if (out.length >= MAX_TAGS) {
      break;
    }
  }
  return out.length > 0 ? out : undefined;
}

function mergeRequirements(
  defaults?: TaskRequirements,
  overrides?: TaskRequirements
): TaskRequirements | undefined {
  if (!defaults && !overrides) {
    return undefined;
  }
  const merged: TaskRequirements = {
    ...(defaults ?? {}),
    ...(overrides ?? {})
  };
  const tags = mergeTags(defaults?.tags, overrides?.tags);
  if (tags !== undefined) {
    merged.tags = tags;
  } else {
    delete merged.tags;
  }
  return Object.keys(merged).length > 0 ? merged : undefined;
}

function mergeAssets(defaults?: AssetRef[], overrides?: AssetRef[]): AssetRef[] {
  const byId = new Map<string, AssetRef>();
  for (const asset of defaults ?? []) {
    byId.set(asset.id, asset);
  }
  for (const asset of overrides ?? []) {
    byId.set(asset.id, asset);
  }
  if (byId.size <= MAX_ASSETS) {
    return Array.from(byId.values());
  }
  const overrideIds = new Set((overrides ?? []).map((a) => a.id));
  const kept: AssetRef[] = [];
  for (const asset of byId.values()) {
    if (overrideIds.has(asset.id)) {
      kept.push(asset);
    }
  }
  for (const asset of byId.values()) {
    if (kept.length >= MAX_ASSETS) {
      break;
    }
    if (!overrideIds.has(asset.id)) {
      kept.push(asset);
    }
  }
  return kept.slice(0, MAX_ASSETS);
}

function inferWorkerCapabilities(
  capabilities: DeviceCapabilities,
  userAgent?: string
): DeviceCapabilities {
  const next: DeviceCapabilities = {
    ...capabilities,
    tags: [...capabilities.tags]
  };
  const ua = userAgent ?? '';
  const isIos =
    IOS_UA_PATTERN.test(ua) || next.platform.trim().toLowerCase() === 'ios';
  if (isIos) {
    if (next.maxAssetBytes === undefined) {
      next.maxAssetBytes = IOS_MAX_ASSET_BYTES;
    }
    const memCap = IPHONE_UA_PATTERN.test(ua)
      ? IOS_IPHONE_MEMORY_CAP_GB
      : IOS_IPAD_MEMORY_CAP_GB;
    next.memoryGb =
      next.memoryGb > 0 ? Math.min(next.memoryGb, memCap) : memCap;
    if (!next.tags.some((t) => t.trim().toLowerCase() === 'ios')) {
      next.tags.push('ios');
    }
  }
  if (
    SOFTWARE_WEBGPU_RENDERER_PATTERN.test(next.gpuRenderer) &&
    next.maxAssetBytes === undefined
  ) {
    next.maxAssetBytes = SOFTWARE_WEBGPU_MAX_ASSET_BYTES;
  }
  return next;
}

function mapJobRow(row: JobRow): JobRecord {
  const record: JobRecord = {
    id: row.id,
    name: row.name,
    status: row.status,
    priority: row.priority,
    totalTasks: row.total_tasks,
    pendingTasks: row.pending_tasks,
    leasedTasks: row.leased_tasks,
    completedTasks: row.completed_tasks,
    failedTasks: row.failed_tasks,
    cancelledTasks: row.cancelled_tasks,
    createdAt: row.created_at,
    updatedAt: row.updated_at
  };
  if (row.owner !== null) {
    record.owner = row.owner;
  }
  if (row.description !== null) {
    record.description = row.description;
  }
  if (row.metadata_json !== null) {
    record.metadata = JSON.parse(row.metadata_json) as Record<string, unknown>;
  }
  if (row.depends_on_json !== null) {
    const deps = JSON.parse(row.depends_on_json) as string[];
    if (Array.isArray(deps) && deps.length > 0) {
      record.dependsOn = deps;
    }
  }
  if (row.default_scheduling_json != null) {
    record.defaultScheduling = JSON.parse(
      row.default_scheduling_json
    ) as SchedulingHints;
  }
  if (row.default_variants_json != null) {
    const variants = JSON.parse(row.default_variants_json) as TaskVariant[];
    if (Array.isArray(variants) && variants.length > 0) {
      record.defaultVariants = variants;
    }
  }
  if (row.finished_at !== null) {
    record.finishedAt = row.finished_at;
  }
  return record;
}

function mergeSchedulingHints(
  defaults?: SchedulingHints,
  overrides?: SchedulingHints
): ExtendedSchedulingHints | undefined {
  if (!defaults && !overrides) {
    return undefined;
  }
  const defExt = defaults as ExtendedSchedulingHints | undefined;
  const ovrExt = overrides as ExtendedSchedulingHints | undefined;
  const merged: ExtendedSchedulingHints = {
    ...(defExt ?? {}),
    ...(ovrExt ?? {})
  };
  if (defExt?.classWeights || ovrExt?.classWeights) {
    merged.classWeights = {
      ...(defExt?.classWeights ?? {}),
      ...(ovrExt?.classWeights ?? {})
    };
  }
  return Object.keys(merged).length > 0 ? merged : undefined;
}

function mergeCachedAssetHashes(
  existing?: readonly string[],
  fromCaps?: readonly string[],
  fromTopLevel?: readonly string[]
): string[] | undefined {
  if (fromCaps === undefined && fromTopLevel === undefined) {
    return existing ? [...existing] : undefined;
  }
  let validatedCaps: string[] | undefined;
  if (fromCaps !== undefined) {
    const res = validateCachedAssetHashes(fromCaps, 'capabilities.cachedAssetHashes');
    if (!res.ok) {
      throw new ValidationError(res.error);
    }
    validatedCaps = res.value;
  }
  let validatedTopLevel: string[] | undefined;
  if (fromTopLevel !== undefined) {
    const res = validateCachedAssetHashes(fromTopLevel, 'cachedAssetHashes');
    if (!res.ok) {
      throw new ValidationError(res.error);
    }
    validatedTopLevel = res.value;
  }

  const authoritative = validatedTopLevel ?? validatedCaps!;
  return authoritative.length > MAX_CACHED_ASSET_HASHES
    ? authoritative.slice(authoritative.length - MAX_CACHED_ASSET_HASHES)
    : [...authoritative];
}

function mapWorkerRow(row: WorkerRow): WorkerRecord {
  const record: WorkerRecord = {
    id: row.id,
    status: row.status,
    capabilities: JSON.parse(row.capabilities_json) as DeviceCapabilities,
    completedTasks: row.completed_tasks,
    failedTasks: row.failed_tasks,
    lastHeartbeatAt: row.last_heartbeat_at,
    connectedAt: row.connected_at
  };
  if (row.name !== null) {
    record.name = row.name;
  }
  if (row.active_task_id !== null) {
    record.activeTaskId = row.active_task_id;
  }
  if (row.active_lease_token !== null) {
    record.activeLeaseToken = row.active_lease_token;
  }
  if (row.user_agent !== null) {
    record.userAgent = row.user_agent;
  }
  if (row.telemetry_json !== null) {
    record.telemetry = JSON.parse(row.telemetry_json) as RunnerPerformanceTelemetry;
  }
  if (row.goal_json !== null) {
    record.goal = JSON.parse(row.goal_json) as TaskGoalTelemetry;
  }
  return record;
}

function mapWorkerTelemetryRow(row: WorkerTelemetryRow): WorkerTelemetryRecord {
  const record: WorkerTelemetryRecord = {
    id: row.id,
    workerId: row.worker_id,
    sampledAt: row.sampled_at,
    telemetry: JSON.parse(row.telemetry_json) as RunnerPerformanceTelemetry
  };
  if (row.goal_json !== null) {
    record.goal = JSON.parse(row.goal_json) as TaskGoalTelemetry;
  }
  if (row.active_task_id !== null) {
    record.activeTaskId = row.active_task_id;
  }
  return record;
}

const CAS_REF_HEX_PATTERN = /^[0-9a-f]{64}$/;

export function isCasRefPointer(val: unknown): val is CasRefPointer {
  if (typeof val !== 'object' || val === null || Array.isArray(val)) {
    return false;
  }
  const proto = Object.getPrototypeOf(val);
  if (proto !== Object.prototype && proto !== null) {
    return false;
  }
  const keys = Object.keys(val);
  if (keys.length !== 2) {
    return false;
  }
  const rec = val as Record<string, unknown>;
  if (!Object.hasOwn(rec, '__casRef') || !Object.hasOwn(rec, 'sizeBytes')) {
    return false;
  }
  return (
    typeof rec.__casRef === 'string' &&
    CAS_REF_HEX_PATTERN.test(rec.__casRef) &&
    typeof rec.sizeBytes === 'number' &&
    Number.isFinite(rec.sizeBytes) &&
    Number.isSafeInteger(rec.sizeBytes) &&
    rec.sizeBytes >= 0
  );
}

function spillJsonToCasSync(
  assetsDir: string | undefined,
  jsonStr: string,
  thresholdBytes: number
): string {
  if (!assetsDir) {
    return jsonStr;
  }
  const sizeBytes = Buffer.byteLength(jsonStr, 'utf8');
  if (sizeBytes <= thresholdBytes) {
    return jsonStr;
  }
  const sha256 = createHash('sha256').update(jsonStr, 'utf8').digest('hex');
  const casDir = join(assetsDir, 'cas');
  const targetPath = join(casDir, `${sha256}.json`);
  if (!existsSync(targetPath)) {
    mkdirSync(casDir, { recursive: true });
    const tmpPath = join(casDir, `.tmp-${randomUUID()}.json`);
    writeFileSync(tmpPath, jsonStr, 'utf8');
    if (existsSync(targetPath)) {
      try {
        unlinkSync(tmpPath);
      } catch {
        // Best-effort tmp cleanup when another writer won the race.
      }
    } else {
      try {
        renameSync(tmpPath, targetPath);
      } catch (err) {
        try {
          unlinkSync(tmpPath);
        } catch {
          // Best-effort tmp cleanup on failed rename.
        }
        if (!existsSync(targetPath)) {
          throw err;
        }
      }
    }
  }
  return JSON.stringify({ __casRef: sha256, sizeBytes });
}

function hydrateCasRefSync(
  assetsDir: string | undefined,
  parsed: unknown
): unknown {
  if (!isCasRefPointer(parsed) || !assetsDir) {
    return parsed;
  }
  const targetPath = join(assetsDir, 'cas', `${parsed.__casRef}.json`);
  try {
    const raw = readFileSync(targetPath, 'utf8');
    return JSON.parse(raw);
  } catch {
    return { ...parsed, missing: true };
  }
}

function mapTaskRow(
  row: TaskRow,
  assetsDir?: string,
  hydrateCas: boolean = true
): TaskRecord {
  const record: TaskRecord = {
    id: row.id,
    jobId: row.job_id,
    key: row.task_key,
    executor: row.executor,
    payload: JSON.parse(row.payload_json) as Record<string, unknown>,
    assets: JSON.parse(row.assets_json) as AssetRef[],
    status: row.status,
    priority: row.priority,
    attempts: row.attempts,
    maxAttempts: row.max_attempts,
    timeoutMs: row.timeout_ms,
    progress: row.progress,
    createdAt: row.created_at,
    updatedAt: row.updated_at
  };
  if (row.entrypoint !== null) {
    record.entrypoint = row.entrypoint;
  }
  if (row.requirements_json !== null) {
    record.requirements = JSON.parse(row.requirements_json) as TaskRequirements;
  }
  if (row.scheduling_json != null) {
    record.scheduling = JSON.parse(row.scheduling_json) as SchedulingHints;
  }
  if (row.variants_json != null) {
    const variants = JSON.parse(row.variants_json) as TaskVariant[];
    if (Array.isArray(variants) && variants.length > 0) {
      record.variants = variants;
    }
  }
  if (row.selected_variant_id != null) {
    record.selectedVariantId = row.selected_variant_id;
  }
  if (row.worker_id !== null) {
    record.workerId = row.worker_id;
  }
  if (row.lease_token !== null) {
    record.leaseToken = row.lease_token;
  }
  if (row.lease_expires_at !== null) {
    record.leaseExpiresAt = row.lease_expires_at;
  }
  if (row.progress_message !== null) {
    record.progressMessage = row.progress_message;
  }
  if (row.checkpoint_json !== null) {
    const parsedCheckpoint = JSON.parse(row.checkpoint_json) as TaskCheckpoint;
    if (hydrateCas && assetsDir) {
      parsedCheckpoint.state = hydrateCasRefSync(
        assetsDir,
        parsedCheckpoint.state
      );
    }
    record.checkpoint = parsedCheckpoint;
  }
  if (row.goal_json !== null) {
    record.goal = JSON.parse(row.goal_json) as TaskGoalTelemetry;
  }
  if (row.resumed_from_checkpoint !== 0) {
    record.resumedFromCheckpoint = true;
  }
  if (row.result_json !== null) {
    const parsedResult = JSON.parse(row.result_json);
    record.result = hydrateCas
      ? hydrateCasRefSync(assetsDir, parsedResult)
      : parsedResult;
  }
  if (row.error !== null) {
    record.error = row.error;
  }
  if (row.started_at !== null) {
    record.startedAt = row.started_at;
  }
  if (row.finished_at !== null) {
    record.finishedAt = row.finished_at;
  }
  if (row.duration_ms !== null) {
    record.durationMs = row.duration_ms;
  }
  return record;
}

function mapExecutionRow(row: ExecutionRow): ExecutionRecord {
  const record: ExecutionRecord = {
    id: row.id,
    taskId: row.task_id,
    jobId: row.job_id,
    taskKey: row.task_key,
    executor: row.executor,
    workerId: row.worker_id,
    workerName: row.worker_name,
    platform: row.platform,
    gpuRenderer: row.gpu_renderer,
    status: row.status,
    attempt: row.attempt,
    startedAt: row.started_at,
    finishedAt: row.finished_at,
    durationMs: row.duration_ms
  };
  if (row.error !== null) {
    record.error = row.error;
  }
  return record;
}

function mapDiagnosticRow(row: DiagnosticEventRow): DiagnosticEventRecord {
  const record: DiagnosticEventRecord = {
    id: row.id,
    timestamp: row.timestamp,
    source: row.source,
    level: row.level,
    category: row.category,
    message: row.message
  };
  if (row.stack !== null) {
    record.stack = row.stack;
  }
  if (row.worker_id !== null) {
    record.workerId = row.worker_id;
  }
  if (row.task_id !== null) {
    record.taskId = row.task_id;
  }
  if (row.job_id !== null) {
    record.jobId = row.job_id;
  }
  if (row.context_json !== null) {
    try {
      const parsed = JSON.parse(row.context_json) as unknown;
      if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
        record.context = parsed as Record<string, unknown>;
      }
    } catch {
      // Ignore malformed stored context JSON.
    }
  }
  return record;
}

function sanitizeDurationMs(value: number | null): number {
  if (value === null || !Number.isFinite(value)) {
    return 0;
  }
  return Math.max(0, value);
}

/**
 * Computes a continuous linear-interpolated percentile (matching NumPy / R-7)
 * over an ascending sorted array of finite numbers.
 */
function percentileSorted(sorted: number[], p: number): number {
  const n = sorted.length;
  if (n === 0) {
    return 0;
  }
  if (n === 1) {
    return sorted[0]!;
  }
  const idx = (n - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) {
    return sorted[lo]!;
  }
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (idx - lo);
}

function summarizeDurations(durations: number[]): {
  avgMs: number;
  p50Ms: number;
  p95Ms: number;
  minMs: number;
  maxMs: number;
} {
  if (durations.length === 0) {
    return { avgMs: 0, p50Ms: 0, p95Ms: 0, minMs: 0, maxMs: 0 };
  }
  const sorted = [...durations].sort((a, b) => a - b);
  let sum = 0;
  for (const d of sorted) {
    sum += d;
  }
  return {
    avgMs: sum / sorted.length,
    p50Ms: percentileSorted(sorted, 0.5),
    p95Ms: percentileSorted(sorted, 0.95),
    minMs: sorted[0]!,
    maxMs: sorted[sorted.length - 1]!
  };
}

function chooseBucketMs(spanMs: number): number {
  if (spanMs <= 2 * 60_000) {
    return 10_000;
  }
  if (spanMs <= 15 * 60_000) {
    return 60_000;
  }
  if (spanMs <= 2 * 60 * 60_000) {
    return 300_000;
  }
  if (spanMs <= 12 * 60 * 60_000) {
    return 1_800_000;
  }
  if (spanMs <= 48 * 60 * 60_000) {
    return 3_600_000;
  }
  return 21_600_000;
}

function extractWorkerSnapshot(
  workerRow: WorkerRow | undefined,
  workerId: string
): { workerName: string; platform: string; gpuRenderer: string } {
  if (!workerRow) {
    return { workerName: workerId, platform: 'unknown', gpuRenderer: '' };
  }
  const workerName =
    workerRow.name !== null && workerRow.name.trim().length > 0
      ? workerRow.name
      : workerId;
  let platform = 'unknown';
  let gpuRenderer = '';
  try {
    const caps = JSON.parse(workerRow.capabilities_json) as Partial<DeviceCapabilities>;
    if (typeof caps.platform === 'string' && caps.platform.length > 0) {
      platform = caps.platform;
    }
    if (typeof caps.gpuRenderer === 'string') {
      gpuRenderer = caps.gpuRenderer;
    }
  } catch {
    // Fallback to default snapshot metadata if capabilities JSON cannot be parsed.
  }
  return { workerName, platform, gpuRenderer };
}

function computeJobStatus(
  counts: TaskCountsRow,
  forceCancelled: boolean
): JobStatus {
  if (forceCancelled) {
    return 'cancelled';
  }
  if (counts.pending_tasks === 0 && counts.leased_tasks === 0) {
    if (counts.failed_tasks > 0) {
      return 'failed';
    }
    if (counts.cancelled_tasks > 0) {
      return 'cancelled';
    }
    return 'completed';
  }
  if (
    counts.leased_tasks > 0 ||
    counts.completed_tasks > 0 ||
    counts.failed_tasks > 0 ||
    counts.cancelled_tasks > 0
  ) {
    return 'running';
  }
  return 'pending';
}

function isTerminalJobStatus(status: JobStatus): boolean {
  return status === 'completed' || status === 'failed' || status === 'cancelled';
}

function clampProgress(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.max(0, Math.min(1, value));
}

function checkpointProgressOrZero(checkpointJson: string | null): number {
  if (checkpointJson === null) {
    return 0;
  }
  try {
    const parsed = JSON.parse(checkpointJson) as Partial<TaskCheckpoint>;
    return typeof parsed.progress === 'number' ? clampProgress(parsed.progress) : 0;
  } catch {
    return 0;
  }
}

function parseAssetsJson(assetsJson: string | null): readonly AssetRef[] | undefined {
  if (!assetsJson || assetsJson === '[]') {
    return undefined;
  }
  try {
    const parsed = JSON.parse(assetsJson) as unknown;
    return Array.isArray(parsed) && parsed.length > 0
      ? (parsed as readonly AssetRef[])
      : undefined;
  } catch {
    return undefined;
  }
}

function heartbeatIntervalFor(leaseDurationMs: number): number {
  const safeLease = Math.max(2, Math.floor(leaseDurationMs));
  const candidate = Math.max(50, Math.min(15_000, Math.floor(safeLease / 3)));
  return Math.min(candidate, Math.max(1, Math.floor(safeLease / 2)));
}

const NATIVE_GPU_TASK_TAGS = new Set([
  'cuda',
  'mps',
  'mlx',
  'metal',
  'rocm',
  'directml'
]);

export function isCoordinatorGpuTask(task: {
  executor?: ExecutorKind;
  requirements?: TaskRequirements;
  scheduling?: SchedulingHints;
}): boolean {
  if (isGpuTask(task)) {
    return true;
  }
  const req = task.requirements;
  if (!req) {
    return false;
  }
  if (req.requireNativeGpu === true) {
    return true;
  }
  if (req.tags && req.tags.length > 0) {
    for (const tag of req.tags) {
      if (NATIVE_GPU_TASK_TAGS.has(tag.trim().toLowerCase())) {
        return true;
      }
    }
  }
  return false;
}

export function scoreCoordinatorWorkerFit(
  caps: DeviceCapabilities,
  req: TaskRequirements | undefined,
  workerTagsSet: ReadonlySet<string>,
  executor?: ExecutorKind,
  assets?: readonly AssetRef[]
): number {
  if ((executor === 'command' || req?.requireCommand === true) && caps.commandExec !== true) {
    return -1;
  }
  if (executor === 'webgpu-compute' && (req?.webgpu === false || !caps.webgpu)) {
    return -1;
  }
  if (
    req?.requireNativeGpu === true &&
    (caps.nativeGpuBackends?.length ?? 0) === 0
  ) {
    return -1;
  }
  const effectiveReq =
    executor === 'webgpu-compute' ? { ...(req ?? {}), webgpu: true } : req;
  const baseScore = scoreWorkerFit(caps, effectiveReq, workerTagsSet, assets);
  if (baseScore < 0) {
    return -1;
  }
  let bonus = 0;
  if (executor === 'command' && req?.requireCommand !== true && caps.commandExec === true) {
    bonus += 25;
  }
  return baseScore + bonus;
}

/**
 * SQLite-backed storage and lease engine for the TabGrid coordinator.
 * All mutations execute inside IMMEDIATE SQLite transactions; events are
 * emitted only after the transaction commits.
 */
export class GridStore {
  private readonly db: DatabaseSync;
  private readonly defaultLeaseMs: number;
  private readonly workerOfflineMs: number;
  private readonly staleOfflineWorkerRetentionMs: number;
  private readonly recentTasksLimit: number;
  private readonly assetsDir?: string;
  private readonly resultCasSpillThresholdBytes: number;
  private readonly completedJobRetentionMs: number;
  readonly startupGraceUntilMs: number;
  private readonly onEvent?: (event: GridEvent) => void;
  private readonly tasksHasWorkerFk: boolean;
  private readonly taskHoldStartMs = new Map<string, number>();
  private closed = false;

  constructor(dbPath: string = ':memory:', opts: GridStoreOptions = {}) {
    this.db = openDatabase(dbPath);
    const fkRows = this.db
      .prepare('PRAGMA foreign_key_list(tasks)')
      .all() as Array<{ table?: string; from?: string }>;
    this.tasksHasWorkerFk = fkRows.some(
      (row) => row.table === 'workers' && row.from === 'worker_id'
    );
    this.defaultLeaseMs = opts.defaultLeaseMs ?? DEFAULT_LEASE_MS;
    this.workerOfflineMs = opts.workerOfflineMs ?? DEFAULT_WORKER_OFFLINE_MS;
    this.staleOfflineWorkerRetentionMs =
      opts.staleOfflineWorkerRetentionMs ?? DEFAULT_STALE_OFFLINE_WORKER_RETENTION_MS;
    this.recentTasksLimit = opts.recentTasksLimit ?? DEFAULT_RECENT_TASKS_LIMIT;
    this.assetsDir =
      opts.assetsDir !== undefined && opts.assetsDir.length > 0
        ? opts.assetsDir
        : undefined;
    this.resultCasSpillThresholdBytes =
      opts.resultCasSpillThresholdBytes !== undefined &&
      Number.isFinite(opts.resultCasSpillThresholdBytes)
        ? Math.max(0, Math.floor(opts.resultCasSpillThresholdBytes))
        : DEFAULT_RESULT_CAS_SPILL_THRESHOLD_BYTES;
    const defaultCompletedJobRetentionMs =
      dbPath === ':memory:' ? 0 : DEFAULT_COMPLETED_JOB_RETENTION_MS;
    this.completedJobRetentionMs =
      opts.completedJobRetentionMs !== undefined &&
      Number.isFinite(opts.completedJobRetentionMs)
        ? Math.max(0, opts.completedJobRetentionMs)
        : defaultCompletedJobRetentionMs;
    const defaultStartupGraceMs =
      dbPath === ':memory:' ? 0 : DEFAULT_STARTUP_GRACE_MS;
    const startupGraceMs =
      opts.startupGraceMs !== undefined && Number.isFinite(opts.startupGraceMs)
        ? Math.max(0, opts.startupGraceMs)
        : defaultStartupGraceMs;
    this.startupGraceUntilMs = Date.now() + startupGraceMs;
    this.onEvent = opts.onEvent;
  }

  close(): void {
    if (this.closed) {
      return;
    }
    this.closed = true;
    try {
      this.db.exec('PRAGMA wal_checkpoint(TRUNCATE);');
    } catch {
      // Best-effort WAL truncation on close.
    }
    this.db.close();
  }

  private runInTransaction<T>(fn: () => T): T {
    this.db.exec('BEGIN IMMEDIATE');
    try {
      const value = fn();
      this.db.exec('COMMIT');
      return value;
    } catch (error) {
      try {
        this.db.exec('ROLLBACK');
      } catch {
        // Ignore rollback failure when SQLite has already aborted the transaction.
      }
      throw error;
    }
  }

  private emitAll(events: GridEvent[]): void {
    if (!this.onEvent) {
      return;
    }
    for (const event of events) {
      this.onEvent(event);
    }
  }

  private readJobRow(jobId: string): JobRow | undefined {
    return this.db
      .prepare('SELECT * FROM jobs WHERE id = ?')
      .get(jobId) as JobRow | undefined;
  }

  private readWorkerRow(workerId: string): WorkerRow | undefined {
    return this.db
      .prepare('SELECT * FROM workers WHERE id = ?')
      .get(workerId) as WorkerRow | undefined;
  }

  private readTaskRow(taskId: string): TaskRow | undefined {
    return this.db
      .prepare('SELECT * FROM tasks WHERE id = ?')
      .get(taskId) as TaskRow | undefined;
  }

  private readLeasedTaskByToken(
    workerId: string,
    leaseToken: string,
    now: number
  ): TaskRow | undefined {
    return this.db
      .prepare(
        `SELECT * FROM tasks
         WHERE worker_id = ?
           AND lease_token = ?
           AND status = 'leased'
           AND (lease_expires_at IS NULL OR lease_expires_at >= ?)
           AND (started_at IS NULL OR timeout_ms IS NULL OR started_at + timeout_ms >= ?)`
      )
      .get(workerId, leaseToken, now, now) as TaskRow | undefined;
  }

  private findAnyLeasedTask(workerId: string, now: number): TaskRow | undefined {
    return this.db
      .prepare(
        `SELECT * FROM tasks
         WHERE worker_id = ?
           AND status = 'leased'
           AND (lease_expires_at IS NULL OR lease_expires_at >= ?)
           AND (started_at IS NULL OR timeout_ms IS NULL OR started_at + timeout_ms >= ?)
         ORDER BY started_at ASC, rowid ASC
         LIMIT 1`
      )
      .get(workerId, now, now) as TaskRow | undefined;
  }

  private leaseDurationFor(timeoutMs: number): number {
    return Math.max(1, Math.min(this.defaultLeaseMs, timeoutMs));
  }

  private recordExecution(params: {
    task: TaskRow;
    workerRow: WorkerRow | undefined;
    workerId: string;
    status: ExecutionStatus;
    startedAt: number;
    finishedAt: number;
    durationMs: number;
    error: string | null;
  }): void {
    const meta = extractWorkerSnapshot(params.workerRow, params.workerId);
    this.db
      .prepare(
        `INSERT INTO task_executions (
           task_id, job_id, task_key, executor, worker_id, worker_name,
           platform, gpu_renderer, status, attempt, started_at, finished_at,
           duration_ms, error
         ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        params.task.id,
        params.task.job_id,
        params.task.task_key,
        params.task.executor,
        params.workerId,
        meta.workerName,
        meta.platform,
        meta.gpuRenderer,
        params.status,
        params.task.attempts,
        params.startedAt,
        params.finishedAt,
        sanitizeDurationMs(params.durationMs),
        params.error
      );
  }

  private recomputeJob(
    jobId: string,
    now: number,
    forceCancelled: boolean = false
  ): JobRecord | null {
    const existing = this.readJobRow(jobId);
    if (!existing) {
      return null;
    }
    const counts = this.db
      .prepare(
        `SELECT
           COALESCE(SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END), 0) AS pending_tasks,
           COALESCE(SUM(CASE WHEN status = 'leased' THEN 1 ELSE 0 END), 0) AS leased_tasks,
           COALESCE(SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END), 0) AS completed_tasks,
           COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_tasks,
           COALESCE(SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END), 0) AS cancelled_tasks
         FROM tasks
         WHERE job_id = ?`
      )
      .get(jobId) as unknown as TaskCountsRow;

    const status =
      !forceCancelled &&
      existing.total_tasks === 0 &&
      !this.isJobDependenciesSatisfied(existing.depends_on_json)
        ? 'pending'
        : computeJobStatus(counts, forceCancelled);
    const finishedAt = isTerminalJobStatus(status)
      ? (existing.finished_at ?? now)
      : null;

    this.db
      .prepare(
        `UPDATE jobs
         SET status = ?,
             pending_tasks = ?,
             leased_tasks = ?,
             completed_tasks = ?,
             failed_tasks = ?,
             cancelled_tasks = ?,
             updated_at = ?,
             finished_at = ?
         WHERE id = ?`
      )
      .run(
        status,
        counts.pending_tasks,
        counts.leased_tasks,
        counts.completed_tasks,
        counts.failed_tasks,
        counts.cancelled_tasks,
        now,
        finishedAt,
        jobId
      );

    const updated = this.readJobRow(jobId);
    return updated ? mapJobRow(updated) : null;
  }

  private isJobDependenciesSatisfied(dependsOnJson: string | null): boolean {
    if (dependsOnJson === null) {
      return true;
    }
    let deps: string[];
    try {
      deps = JSON.parse(dependsOnJson) as string[];
    } catch {
      return true;
    }
    if (!Array.isArray(deps) || deps.length === 0) {
      return true;
    }
    const placeholders = deps.map(() => '?').join(', ');
    const rows = this.db
      .prepare(`SELECT id, status FROM jobs WHERE id IN (${placeholders})`)
      .all(...deps) as unknown as Array<{ id: string; status: JobStatus }>;
    const byId = new Map(rows.map((r) => [r.id, r.status]));
    for (const depId of deps) {
      const status = byId.get(depId);
      // Missing rows only happen if an already-completed upstream job was pruned;
      // active deletions and failed/cancelled upstreams cascade-cancel dependents.
      if (status !== undefined && status !== 'completed') {
        return false;
      }
    }
    return true;
  }

  private cascadeCancelDependents(
    rootJobId: string,
    rootStatus: 'failed' | 'cancelled',
    now: number,
    events: GridEvent[]
  ): void {
    const queue: Array<{ id: string; status: 'failed' | 'cancelled' }> = [
      { id: rootJobId, status: rootStatus }
    ];
    const visited = new Set<string>([rootJobId]);

    while (queue.length > 0) {
      const upstream = queue.shift()!;
      const candidates = this.db
        .prepare(
          `SELECT * FROM jobs
           WHERE status IN ('pending', 'running') AND depends_on_json IS NOT NULL
           ORDER BY created_at ASC, rowid ASC`
        )
        .all() as unknown as JobRow[];

      for (const downRow of candidates) {
        if (visited.has(downRow.id)) {
          continue;
        }
        let deps: string[];
        try {
          deps = JSON.parse(downRow.depends_on_json!) as string[];
        } catch {
          continue;
        }
        if (!Array.isArray(deps) || !deps.includes(upstream.id)) {
          continue;
        }
        visited.add(downRow.id);

        const cancelError = `Upstream dependency ${upstream.id} ${upstream.status}`;
        const cancellable = this.db
          .prepare(
            `SELECT id, job_id, worker_id, lease_token, status
             FROM tasks
             WHERE job_id = ? AND status IN ('pending', 'leased')`
          )
          .all(downRow.id) as unknown as Array<{
            id: string;
            job_id: string;
            worker_id: string | null;
            lease_token: string | null;
            status: TaskStatus;
          }>;

        const releasedWorkers = new Set<string>();
        for (const task of cancellable) {
          if (
            task.status === 'leased' &&
            task.worker_id !== null &&
            task.lease_token !== null
          ) {
            const updated = this.db
              .prepare(
                `UPDATE workers
                 SET status = CASE
                       WHEN status IN ('offline', 'draining') THEN status
                       ELSE 'online'
                     END,
                     active_task_id = NULL,
                     active_lease_token = NULL
                 WHERE id = ? AND active_lease_token = ?`
              )
              .run(task.worker_id, task.lease_token);
            if (Number(updated.changes) > 0) {
              releasedWorkers.add(task.worker_id);
            }
          }
          events.push({
            type: 'task.cancelled',
            timestamp: now,
            data: { taskId: task.id, jobId: task.job_id }
          });
        }

        this.db
          .prepare(
            `UPDATE tasks
             SET status = 'cancelled',
                 worker_id = NULL,
                 lease_token = NULL,
                 lease_expires_at = NULL,
                 error = ?,
                 updated_at = ?,
                 finished_at = ?
             WHERE job_id = ? AND status IN ('pending', 'leased')`
          )
          .run(cancelError, now, now, downRow.id);

        for (const workerId of releasedWorkers) {
          const remaining = this.findAnyLeasedTask(workerId, now);
          if (remaining && remaining.lease_token !== null) {
            this.db
              .prepare(
                `UPDATE workers
                 SET status = CASE
                       WHEN status IN ('offline', 'draining') THEN status
                       ELSE 'busy'
                     END,
                     active_task_id = ?,
                     active_lease_token = ?
                 WHERE id = ?`
              )
              .run(remaining.id, remaining.lease_token, workerId);
          }
          const workerRow = this.readWorkerRow(workerId);
          if (workerRow) {
            events.push({
              type: 'worker.updated',
              timestamp: now,
              data: mapWorkerRow(workerRow)
            });
          }
        }

        const cancelledJob = this.recomputeJob(downRow.id, now, true);
        for (const task of cancellable) {
          this.taskHoldStartMs.delete(task.id);
        }
        if (cancelledJob) {
          events.push({ type: 'job.updated', timestamp: now, data: cancelledJob });
        }
        queue.push({ id: downRow.id, status: 'cancelled' });
      }
    }
  }

  private propagateJobTransition(
    prevStatus: JobStatus,
    updatedJob: JobRecord,
    now: number,
    events: GridEvent[]
  ): void {
    if (prevStatus === updatedJob.status || !isTerminalJobStatus(updatedJob.status)) {
      return;
    }

    if (updatedJob.status === 'completed') {
      const pendingDagRows = this.db
        .prepare(
          `SELECT * FROM jobs
           WHERE status = 'pending' AND depends_on_json IS NOT NULL
           ORDER BY priority DESC, created_at ASC`
        )
        .all() as unknown as JobRow[];

      for (const row of pendingDagRows) {
        let deps: string[];
        try {
          deps = JSON.parse(row.depends_on_json!) as string[];
        } catch {
          continue;
        }
        if (!Array.isArray(deps) || !deps.includes(updatedJob.id)) {
          continue;
        }
        if (this.isJobDependenciesSatisfied(row.depends_on_json)) {
          if (row.total_tasks === 0) {
            this.recomputeJobAndEmit(row.id, now, events);
          } else {
            events.push({
              type: 'job.updated',
              timestamp: now,
              data: mapJobRow(row)
            });
          }
        }
      }
      return;
    }

    if (updatedJob.status === 'failed' || updatedJob.status === 'cancelled') {
      this.cascadeCancelDependents(updatedJob.id, updatedJob.status, now, events);
    }
  }

  private recomputeJobAndEmit(
    jobId: string,
    now: number,
    events: GridEvent[],
    forceCancelled: boolean = false
  ): JobRecord | null {
    const existing = this.readJobRow(jobId);
    if (!existing) {
      return null;
    }
    const prevStatus = existing.status;
    const updatedJob = this.recomputeJob(jobId, now, forceCancelled);
    if (!updatedJob) {
      return null;
    }
    events.push({ type: 'job.updated', timestamp: now, data: updatedJob });
    this.propagateJobTransition(prevStatus, updatedJob, now, events);
    return updatedJob;
  }

  registerWorker(input: {
    id?: string;
    name?: string;
    capabilities: DeviceCapabilities;
    userAgent?: string;
  }): WorkerRecord {
    const now = Date.now();
    const events: GridEvent[] = [];

    const worker = this.runInTransaction(() => {
      const id = input.id?.trim() || `wrk_${randomUUID()}`;
      const existing = this.readWorkerRow(id);
      const rawCapabilities = { ...input.capabilities };
      if (rawCapabilities.cachedAssetHashes !== undefined) {
        const hashRes = validateCachedAssetHashes(
          rawCapabilities.cachedAssetHashes,
          'capabilities.cachedAssetHashes'
        );
        if (!hashRes.ok) {
          throw new ValidationError(hashRes.error);
        }
        rawCapabilities.cachedAssetHashes = hashRes.value;
      }
      const normalizedCapabilities = inferWorkerCapabilities(
        rawCapabilities,
        input.userAgent ?? existing?.user_agent ?? undefined
      );
      const capabilitiesJson = JSON.stringify(normalizedCapabilities);

      if (existing) {
        const primaryLive =
          existing.active_task_id !== null &&
          existing.active_lease_token !== null &&
          this.readLeasedTaskByToken(id, existing.active_lease_token, now)?.id ===
            existing.active_task_id;
        const fallback = primaryLive ? undefined : this.findAnyLeasedTask(id, now);
        const hasActiveLease = primaryLive || Boolean(fallback && fallback.lease_token !== null);
        const status: WorkerStatus = hasActiveLease ? 'busy' : 'online';
        const activeTaskId = primaryLive
          ? existing.active_task_id
          : fallback?.lease_token
            ? fallback.id
            : null;
        const activeLeaseToken = primaryLive
          ? existing.active_lease_token
          : fallback?.lease_token ?? null;

        this.db
          .prepare(
            `UPDATE workers
             SET name = ?,
                 status = ?,
                 capabilities_json = ?,
                 active_task_id = ?,
                 active_lease_token = ?,
                 last_heartbeat_at = ?,
                 user_agent = ?
             WHERE id = ?`
          )
          .run(
            input.name ?? existing.name,
            status,
            capabilitiesJson,
            activeTaskId,
            activeLeaseToken,
            now,
            input.userAgent ?? existing.user_agent,
            id
          );
      } else {
        this.db
          .prepare(
            `INSERT INTO workers (
               id, name, status, capabilities_json, active_task_id, active_lease_token,
               completed_tasks, failed_tasks, last_heartbeat_at, connected_at, user_agent
             ) VALUES (?, ?, 'online', ?, NULL, NULL, 0, 0, ?, ?, ?)`
          )
          .run(
            id,
            input.name ?? null,
            capabilitiesJson,
            now,
            now,
            input.userAgent ?? null
          );
      }

      const row = this.readWorkerRow(id)!;
      const mapped = mapWorkerRow(row);
      events.push({ type: 'worker.registered', timestamp: now, data: mapped });
      return mapped;
    });

    this.emitAll(events);
    return worker;
  }

  heartbeatWorker(
    workerId: string,
    opts: {
      capabilities?: DeviceCapabilities;
      cachedAssetHashes?: string[];
      leaseToken?: string;
      progress?: number;
      progressMessage?: string;
      telemetry?: RunnerPerformanceTelemetry;
      goal?: TaskGoalTelemetry;
    } = {}
  ): { worker: WorkerRecord; leaseExpiresAt?: number; taskId?: string } | null {
    const now = Date.now();
    const events: GridEvent[] = [];

    const result = this.runInTransaction(() => {
      const existing = this.readWorkerRow(workerId);
      if (!existing) {
        return null;
      }

      let leaseExpiresAt: number | undefined;
      let renewedTaskId: string | undefined;
      let activeTaskId = existing.active_task_id;
      let activeLeaseToken = existing.active_lease_token;
      const existingLive =
        existing.active_task_id !== null &&
        existing.active_lease_token !== null &&
        this.readLeasedTaskByToken(workerId, existing.active_lease_token, now)?.id ===
          existing.active_task_id;
      let hasLiveLease = existingLive;
      const goalJson =
        opts.goal !== undefined ? JSON.stringify(opts.goal) : undefined;

      if (opts.leaseToken !== undefined) {
        const leased = this.readLeasedTaskByToken(workerId, opts.leaseToken, now);
        if (leased) {
          hasLiveLease = true;
          renewedTaskId = leased.id;
          if (!existingLive) {
            activeTaskId = leased.id;
            activeLeaseToken = opts.leaseToken;
          }
          const rawLeaseExpiresAt = now + this.leaseDurationFor(leased.timeout_ms);
          leaseExpiresAt =
            leased.started_at !== null && leased.timeout_ms !== null
              ? Math.min(rawLeaseExpiresAt, leased.started_at + leased.timeout_ms)
              : rawLeaseExpiresAt;

          const nextProgress =
            opts.progress !== undefined ? clampProgress(opts.progress) : leased.progress;
          const nextMessage =
            opts.progressMessage !== undefined
              ? opts.progressMessage
              : leased.progress_message;
          let nextTaskGoalJson =
            goalJson !== undefined ? goalJson : leased.goal_json;
          if (opts.progress !== undefined && goalJson === undefined && leased.goal_json !== null) {
            try {
              const parsedGoal = JSON.parse(leased.goal_json) as TaskGoalTelemetry;
              nextTaskGoalJson = JSON.stringify({ ...parsedGoal, progress: nextProgress });
            } catch {
              // Keep existing goal_json if malformed.
            }
          }

          this.db
            .prepare(
              `UPDATE tasks
               SET lease_expires_at = ?,
                   progress = ?,
                   progress_message = ?,
                   goal_json = ?,
                   updated_at = ?
               WHERE id = ?`
            )
            .run(leaseExpiresAt, nextProgress, nextMessage, nextTaskGoalJson, now, leased.id);

          if (opts.progress !== undefined || opts.progressMessage !== undefined) {
            events.push({
              type: 'task.progress',
              timestamp: now,
              data: {
                taskId: leased.id,
                jobId: leased.job_id,
                workerId,
                progress: nextProgress,
                ...(nextMessage !== null ? { message: nextMessage } : {})
              }
            });
          }
        }
      }

      if (!hasLiveLease) {
        const fallback = this.findAnyLeasedTask(workerId, now);
        if (fallback && fallback.lease_token !== null) {
          hasLiveLease = true;
          activeTaskId = fallback.id;
          activeLeaseToken = fallback.lease_token;
        } else {
          activeTaskId = null;
          activeLeaseToken = null;
        }
      }

      const nextStatus: WorkerStatus =
        existing.status === 'draining'
          ? 'draining'
          : hasLiveLease
            ? 'busy'
            : 'online';
      const existingCaps = JSON.parse(
        existing.capabilities_json
      ) as DeviceCapabilities;
      const mergedHashes = mergeCachedAssetHashes(
        existingCaps.cachedAssetHashes,
        opts.capabilities?.cachedAssetHashes,
        opts.cachedAssetHashes
      );
      let nextCapsJson = existing.capabilities_json;
      if (opts.capabilities !== undefined || opts.cachedAssetHashes !== undefined) {
        const baseCaps =
          opts.capabilities !== undefined
            ? inferWorkerCapabilities(
                opts.capabilities,
                existing.user_agent ?? undefined
              )
            : { ...existingCaps, tags: [...existingCaps.tags] };
        if (mergedHashes !== undefined) {
          baseCaps.cachedAssetHashes = mergedHashes;
        }
        nextCapsJson = JSON.stringify(baseCaps);
      }
      const telemetryJson =
        opts.telemetry !== undefined ? JSON.stringify(opts.telemetry) : undefined;
      const nextWorkerTelemetryJson =
        telemetryJson !== undefined ? telemetryJson : existing.telemetry_json;
      const nextWorkerGoalJson =
        goalJson !== undefined ? goalJson : existing.goal_json;

      this.db
        .prepare(
          `UPDATE workers
           SET status = ?,
               capabilities_json = ?,
               active_task_id = ?,
               active_lease_token = ?,
               last_heartbeat_at = ?,
               telemetry_json = ?,
               goal_json = ?
           WHERE id = ?`
        )
        .run(
          nextStatus,
          nextCapsJson,
          activeTaskId,
          activeLeaseToken,
          now,
          nextWorkerTelemetryJson,
          nextWorkerGoalJson,
          workerId
        );

      if (opts.telemetry !== undefined && telemetryJson !== undefined) {
        const sampledAt = Number.isFinite(opts.telemetry.sampledAt)
          ? opts.telemetry.sampledAt
          : now;
        const telemetryTaskId = renewedTaskId ?? activeTaskId;

        this.db
          .prepare(
            `INSERT INTO worker_telemetry (
               worker_id, sampled_at, active_task_id, telemetry_json, goal_json
             ) VALUES (?, ?, ?, ?, ?)`
          )
          .run(workerId, sampledAt, telemetryTaskId, telemetryJson, goalJson ?? null);

        this.db
          .prepare(
            `DELETE FROM worker_telemetry
             WHERE worker_id = ?
               AND id NOT IN (
                 SELECT id FROM worker_telemetry
                 WHERE worker_id = ?
                 ORDER BY id DESC
                 LIMIT ?
               )`
          )
          .run(workerId, workerId, MAX_WORKER_TELEMETRY_SAMPLES);

        events.push({
          type: 'worker.telemetry',
          timestamp: now,
          data: {
            workerId,
            telemetry: opts.telemetry,
            ...(opts.goal !== undefined ? { goal: opts.goal } : {}),
            ...(telemetryTaskId !== null ? { activeTaskId: telemetryTaskId } : {})
          }
        });
      }

      const worker = mapWorkerRow(this.readWorkerRow(workerId)!);
      events.push({ type: 'worker.updated', timestamp: now, data: worker });

      return {
        worker,
        ...(leaseExpiresAt !== undefined ? { leaseExpiresAt } : {}),
        ...(renewedTaskId !== undefined ? { taskId: renewedTaskId } : {})
      };
    });

    this.emitAll(events);
    return result;
  }

  getWorkerTelemetry(
    workerId: string,
    opts: { since?: number; limit?: number } = {}
  ): WorkerTelemetryRecord[] {
    const limit =
      opts.limit !== undefined && Number.isFinite(opts.limit)
        ? Math.min(MAX_WORKER_TELEMETRY_SAMPLES, Math.max(0, Math.floor(opts.limit)))
        : DEFAULT_WORKER_TELEMETRY_LIMIT;
    if (limit === 0) {
      return [];
    }

    const since =
      opts.since !== undefined && Number.isFinite(opts.since)
        ? opts.since
        : undefined;

    const rows =
      since !== undefined
        ? (this.db
            .prepare(
              `SELECT * FROM worker_telemetry
               WHERE worker_id = ? AND sampled_at >= ?
               ORDER BY sampled_at DESC, id DESC
               LIMIT ?`
            )
            .all(workerId, since, limit) as unknown as WorkerTelemetryRow[])
        : (this.db
            .prepare(
              `SELECT * FROM worker_telemetry
               WHERE worker_id = ?
               ORDER BY sampled_at DESC, id DESC
               LIMIT ?`
            )
            .all(workerId, limit) as unknown as WorkerTelemetryRow[]);

    return rows.map(mapWorkerTelemetryRow);
  }

  private releaseWorkerLeasedTasks(
    workerRow: WorkerRow,
    workerId: string,
    now: number,
    requeueReason: string,
    requeueError: string,
    exhaustedError: string,
    events: GridEvent[],
    affectedJobs: Set<string>
  ): number {
    const activeTasks = this.db
      .prepare(
        `SELECT * FROM tasks WHERE worker_id = ? AND status = 'leased'`
      )
      .all(workerId) as unknown as TaskRow[];

    let failedCount = 0;
    for (const task of activeTasks) {
      affectedJobs.add(task.job_id);
      const execDurationMs =
        task.started_at !== null ? Math.max(0, now - task.started_at) : 0;
      if (task.attempts < task.max_attempts) {
        this.recordExecution({
          task,
          workerRow,
          workerId,
          status: 'expired',
          startedAt: task.started_at ?? now,
          finishedAt: now,
          durationMs: execDurationMs,
          error: requeueError
        });
        const requeueProgress = checkpointProgressOrZero(task.checkpoint_json);
        this.db
          .prepare(
            `UPDATE tasks
             SET status = 'pending',
                 executor = COALESCE(base_executor, executor),
                 entrypoint = CASE WHEN base_executor IS NOT NULL THEN base_entrypoint ELSE entrypoint END,
                 payload_json = COALESCE(base_payload_json, payload_json),
                 assets_json = CASE WHEN base_executor IS NOT NULL THEN COALESCE(base_assets_json, assets_json) ELSE assets_json END,
                 selected_variant_id = NULL,
                 worker_id = NULL,
                 lease_token = NULL,
                 lease_expires_at = NULL,
                 progress = ?,
                 progress_message = CASE WHEN checkpoint_json IS NOT NULL THEN progress_message ELSE NULL END,
                 goal_json = CASE WHEN checkpoint_json IS NOT NULL THEN goal_json ELSE NULL END,
                 duration_ms = NULL,
                 error = ?,
                 updated_at = ?,
                 finished_at = NULL
             WHERE id = ?`
          )
          .run(requeueProgress, requeueError, now, task.id);
        events.push({
          type: 'task.requeued',
          timestamp: now,
          data: { taskId: task.id, jobId: task.job_id, reason: requeueReason }
        });
      } else {
        failedCount += 1;
        this.recordExecution({
          task,
          workerRow,
          workerId,
          status: 'failed',
          startedAt: task.started_at ?? now,
          finishedAt: now,
          durationMs: execDurationMs,
          error: exhaustedError
        });
        this.db
          .prepare(
            `UPDATE tasks
             SET status = 'failed',
                 lease_token = NULL,
                 lease_expires_at = NULL,
                 error = ?,
                 updated_at = ?,
                 finished_at = ?,
                 duration_ms = ?
             WHERE id = ?`
          )
          .run(exhaustedError, now, now, execDurationMs, task.id);
        events.push({
          type: 'task.failed',
          timestamp: now,
          data: {
            taskId: task.id,
            jobId: task.job_id,
            workerId,
            error: exhaustedError,
            requeued: false
          }
        });
      }
    }
    return failedCount;
  }

  setWorkerOffline(workerId: string): WorkerRecord | null {
    return this.setWorkerOfflineWithEvents(workerId)?.worker ?? null;
  }

  setWorkerStatus(workerId: string, status: WorkerStatus): WorkerRecord | null {
    return this.setWorkerStatusWithEvents(workerId, status)?.worker ?? null;
  }

  setWorkerStatusWithEvents(
    workerId: string,
    status: WorkerStatus
  ): { worker: WorkerRecord; events: GridEvent[] } | null {
    if (!ALLOWED_WORKER_STATUSES.has(status)) {
      throw new Error(`Invalid worker status: "${String(status)}"`);
    }
    if (status === 'offline') {
      return this.setWorkerOfflineWithEvents(workerId);
    }

    const now = Date.now();
    const events: GridEvent[] = [];

    const worker = this.runInTransaction(() => {
      const existing = this.readWorkerRow(workerId);
      if (!existing) {
        return null;
      }

      if (existing.status === 'offline' && status === 'draining') {
        throw new ConflictError(
          `Worker "${workerId}" is offline and cannot be drained`
        );
      }

      if (existing.status === 'offline' && status === 'online') {
        this.db
          .prepare(
            `UPDATE workers
             SET status = ?, last_heartbeat_at = ?
             WHERE id = ?`
          )
          .run(status, now, workerId);
      } else {
        this.db
          .prepare(
            `UPDATE workers
             SET status = ?
             WHERE id = ?`
          )
          .run(status, workerId);
      }

      const updated = mapWorkerRow(this.readWorkerRow(workerId)!);
      events.push({
        type: 'worker.updated',
        timestamp: now,
        data: updated
      });
      return updated;
    });

    if (!worker) {
      return null;
    }
    this.emitAll(events);
    return { worker, events };
  }

  setWorkerOfflineWithEvents(
    workerId: string
  ): { worker: WorkerRecord; events: GridEvent[] } | null {
    const now = Date.now();
    const events: GridEvent[] = [];

    const worker = this.runInTransaction(() => {
      const existing = this.readWorkerRow(workerId);
      if (!existing) {
        return null;
      }

      const affectedJobs = new Set<string>();
      const failedCount = this.releaseWorkerLeasedTasks(
        existing,
        workerId,
        now,
        'worker_offline',
        'Worker went offline',
        'Worker went offline after maximum attempts',
        events,
        affectedJobs
      );

      this.db
        .prepare(
          `UPDATE workers
           SET status = 'offline',
               active_task_id = NULL,
               active_lease_token = NULL,
               failed_tasks = failed_tasks + ?
           WHERE id = ?`
        )
        .run(failedCount, workerId);

      for (const jobId of affectedJobs) {
        this.recomputeJobAndEmit(jobId, now, events);
      }

      events.push({
        type: 'worker.offline',
        timestamp: now,
        data: { workerId }
      });

      return mapWorkerRow(this.readWorkerRow(workerId)!);
    });

    if (!worker) {
      return null;
    }
    this.emitAll(events);
    return { worker, events };
  }

  listWorkers(): WorkerRecord[] {
    const rows = this.db
      .prepare(
        `SELECT * FROM workers
         ORDER BY
           CASE status WHEN 'busy' THEN 0 WHEN 'online' THEN 1 WHEN 'draining' THEN 2 ELSE 3 END,
           last_heartbeat_at DESC,
           id ASC`
      )
      .all() as unknown as WorkerRow[];
    return rows.map(mapWorkerRow);
  }

  getWorker(workerId: string): WorkerRecord | null {
    const row = this.readWorkerRow(workerId);
    return row ? mapWorkerRow(row) : null;
  }

  private deleteOfflineWorkersOlderThan(cutoff: number): string[] {
    const preflightRows = this.db
      .prepare(
        `SELECT id FROM workers
         WHERE status = 'offline' AND last_heartbeat_at <= ?`
      )
      .all(cutoff) as unknown as Array<{ id: string }>;

    if (preflightRows.length === 0) {
      return [];
    }

    const executeDelete = (): string[] =>
      this.runInTransaction(() => {
        const matchingRows = this.db
          .prepare(
            `SELECT id FROM workers
             WHERE status = 'offline' AND last_heartbeat_at <= ?`
          )
          .all(cutoff) as unknown as Array<{ id: string }>;

        if (matchingRows.length === 0) {
          return [];
        }

        const deletedWorkerIds = matchingRows.map((row) => row.id);

        if (this.tasksHasWorkerFk) {
          // Legacy DBs have `tasks.worker_id REFERENCES workers(id) ON DELETE SET NULL`,
          // which rewrites every historical task row on worker delete (taking minutes and
          // hundreds of MB of WAL on multi-GB DBs). Bypass that FK rewrite while still
          // clearing any orphaned leased rows and cascading worker_throughput_stats.
          const CHUNK_SIZE = 500;
          for (let i = 0; i < deletedWorkerIds.length; i += CHUNK_SIZE) {
            const chunk = deletedWorkerIds.slice(i, i + CHUNK_SIZE);
            const placeholders = chunk.map(() => '?').join(', ');
            this.db
              .prepare(
                `UPDATE tasks
                 SET worker_id = NULL
                 WHERE worker_id IN (${placeholders}) AND status = 'leased'`
              )
              .run(...chunk);
            this.db
              .prepare(
                `DELETE FROM worker_throughput_stats
                 WHERE worker_id IN (${placeholders})`
              )
              .run(...chunk);
          }
        }

        this.db
          .prepare(
            `DELETE FROM workers
             WHERE status = 'offline' AND last_heartbeat_at <= ?`
          )
          .run(cutoff);

        return deletedWorkerIds;
      });

    if (!this.tasksHasWorkerFk) {
      return executeDelete();
    }

    this.db.exec('PRAGMA foreign_keys = OFF;');
    try {
      return executeDelete();
    } finally {
      this.db.exec('PRAGMA foreign_keys = ON;');
    }
  }

  deleteWorker(workerId: string, opts: DeleteWorkerOptions = {}): boolean {
    return this.deleteWorkerWithEvents(workerId, opts).deleted;
  }

  deleteWorkerWithEvents(
    workerId: string,
    opts: DeleteWorkerOptions = {}
  ): { deleted: boolean; events: GridEvent[] } {
    const now = Date.now();
    const events: GridEvent[] = [];

    const executeDeleteWorker = (): boolean =>
      this.runInTransaction(() => {
        const existing = this.readWorkerRow(workerId);
        if (!existing) {
          throw new NotFoundError(`Worker "${workerId}" not found`);
        }

        if (existing.status !== 'offline' && !opts.force) {
          throw new ConflictError(
            `Worker "${workerId}" is ${existing.status}; pass force=true to release leases and delete`
          );
        }

        const affectedJobs = new Set<string>();
        this.releaseWorkerLeasedTasks(
          existing,
          workerId,
          now,
          'worker_deleted',
          'Worker deleted',
          'Worker deleted after maximum attempts',
          events,
          affectedJobs
        );

        if (this.tasksHasWorkerFk) {
          this.db
            .prepare('DELETE FROM worker_throughput_stats WHERE worker_id = ?')
            .run(workerId);
        }

        this.db.prepare('DELETE FROM workers WHERE id = ?').run(workerId);

        for (const jobId of affectedJobs) {
          this.recomputeJobAndEmit(jobId, now, events);
        }

        if (existing.status !== 'offline') {
          events.push({
            type: 'worker.offline',
            timestamp: now,
            data: { workerId }
          });
        }

        return true;
      });

    let deleted: boolean;
    if (this.tasksHasWorkerFk) {
      this.db.exec('PRAGMA foreign_keys = OFF;');
      try {
        deleted = executeDeleteWorker();
      } finally {
        this.db.exec('PRAGMA foreign_keys = ON;');
      }
    } else {
      deleted = executeDeleteWorker();
    }

    this.emitAll(events);
    return { deleted, events };
  }

  pruneOfflineWorkers(opts: PruneWorkersOptions = {}): PruneWorkersResult {
    const now = Date.now();
    const olderThanMs =
      opts.olderThanMs !== undefined && Number.isFinite(opts.olderThanMs)
        ? Math.max(0, opts.olderThanMs)
        : 0;
    const cutoff = now - olderThanMs;

    const deletedWorkerIds = this.deleteOfflineWorkersOlderThan(cutoff);
    return {
      deletedCount: deletedWorkerIds.length,
      deletedWorkerIds
    };
  }

  createJob(spec: JobSpec): { job: JobRecord; tasks: TaskRecord[] } {
    const { job, tasks } = this.createJobWithEvents(spec);
    return { job, tasks };
  }

  createJobWithEvents(spec: JobSpec): {
    job: JobRecord;
    tasks: TaskRecord[];
    events: GridEvent[];
  } {
    const now = Date.now();
    const events: GridEvent[] = [];

    const created = this.runInTransaction(() => {
      const jobId = spec.id?.trim() || `job_${randomUUID()}`;
      const jobPriority = spec.priority ?? 0;
      const totalTasks = spec.tasks.length;

      const normalizedDeps: string[] = [];
      let blockedUpstream: { id: string; status: 'failed' | 'cancelled' } | undefined;
      let hasUnsatisfiedUpstream = false;
      if (spec.dependsOn !== undefined) {
        if (!Array.isArray(spec.dependsOn)) {
          throw new ValidationError('job.dependsOn must be an array of non-empty strings');
        }
        const seenDeps = new Set<string>();
        for (let i = 0; i < spec.dependsOn.length; i++) {
          const rawDep = spec.dependsOn[i];
          if (typeof rawDep !== 'string' || rawDep.trim().length === 0) {
            throw new ValidationError(`job.dependsOn[${i}] must be a non-empty string`);
          }
          const depId = rawDep.trim();
          if (depId === jobId) {
            throw new ValidationError(`Job "${jobId}" cannot depend on itself`);
          }
          if (!seenDeps.has(depId)) {
            seenDeps.add(depId);
            normalizedDeps.push(depId);
          }
        }
        for (const depId of normalizedDeps) {
          const depRow = this.readJobRow(depId);
          if (!depRow) {
            throw new ValidationError(`Unknown upstream dependency job "${depId}"`);
          }
          if (depRow.status !== 'completed') {
            hasUnsatisfiedUpstream = true;
          }
          if (
            !blockedUpstream &&
            (depRow.status === 'failed' || depRow.status === 'cancelled')
          ) {
            blockedUpstream = { id: depRow.id, status: depRow.status };
          }
        }
      }

      const dependsOnJson =
        normalizedDeps.length > 0 ? JSON.stringify(normalizedDeps) : null;
      const defaultSchedulingJson =
        spec.defaultScheduling !== undefined
          ? JSON.stringify(spec.defaultScheduling)
          : null;
      const defaultVariantsJson =
        spec.defaultVariants !== undefined && spec.defaultVariants.length > 0
          ? JSON.stringify(spec.defaultVariants)
          : null;
      const immediatelyCancelled = blockedUpstream !== undefined;
      const initialStatus: JobStatus = immediatelyCancelled
        ? 'cancelled'
        : totalTasks === 0 && !hasUnsatisfiedUpstream
          ? 'completed'
          : 'pending';
      const pendingTasks = immediatelyCancelled ? 0 : totalTasks;
      const cancelledTasks = immediatelyCancelled ? totalTasks : 0;
      const finishedAt =
        immediatelyCancelled || (totalTasks === 0 && !hasUnsatisfiedUpstream)
          ? now
          : null;

      try {
        this.db
          .prepare(
            `INSERT INTO jobs (
               id, name, owner, description, metadata_json, status, priority,
               depends_on_json, default_scheduling_json, default_variants_json,
               total_tasks, pending_tasks, leased_tasks, completed_tasks,
               failed_tasks, cancelled_tasks, created_at, updated_at, finished_at
             ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?, ?, ?, ?)`
          )
          .run(
            jobId,
            spec.name,
            spec.owner?.trim() || null,
            spec.description ?? null,
            spec.metadata !== undefined ? JSON.stringify(spec.metadata) : null,
            initialStatus,
            jobPriority,
            dependsOnJson,
            defaultSchedulingJson,
            defaultVariantsJson,
            totalTasks,
            pendingTasks,
            cancelledTasks,
            now,
            now,
            finishedAt
          );
      } catch (err) {
        if (err instanceof Error && /UNIQUE constraint failed|PRIMARY KEY/i.test(err.message)) {
          throw new ConflictError(`Job "${jobId}" already exists`);
        }
        throw err;
      }

      const taskStatus: TaskStatus = immediatelyCancelled ? 'cancelled' : 'pending';
      const taskError = blockedUpstream
        ? `Upstream dependency ${blockedUpstream.id} ${blockedUpstream.status}`
        : null;
      const taskFinishedAt = immediatelyCancelled ? now : null;

      const insertTask = this.db.prepare(
        `INSERT INTO tasks (
           id, job_id, task_key, seq, executor, entrypoint,
           payload_json, assets_json,
           base_executor, base_entrypoint, base_payload_json, base_assets_json,
           requirements_json, scheduling_json, variants_json, selected_variant_id,
           status, priority, attempts, max_attempts, timeout_ms,
           progress, error, created_at, updated_at, finished_at
         ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, 0, ?, ?, 0, ?, ?, ?, ?)`
      );

      for (let i = 0; i < spec.tasks.length; i++) {
        const taskSpec = spec.tasks[i]!;
        const taskId = taskSpec.id?.trim() || `tsk_${randomUUID()}`;
        const key = taskSpec.key?.trim() || `task-${i}`;
        const assets = mergeAssets(spec.defaultAssets, taskSpec.assets);
        const requirements = mergeRequirements(
          spec.defaultRequirements,
          taskSpec.requirements
        );
        const resolvedExecutor =
          taskSpec.executor ??
          taskSpec.variants?.[0]?.executor ??
          spec.defaultVariants?.[0]?.executor;
        if (!resolvedExecutor) {
          throw new ValidationError(`job.tasks[${i}].executor is required`);
        }
        const resolvedPayload =
          taskSpec.payload ??
          taskSpec.variants?.[0]?.payload ??
          spec.defaultVariants?.[0]?.payload ??
          {};
        const baseEntrypoint = taskSpec.entrypoint ?? null;
        const basePayloadJson = JSON.stringify(taskSpec.payload ?? {});
        const baseAssetsJson = JSON.stringify(assets);
        const schedulingJson =
          taskSpec.scheduling !== undefined
            ? JSON.stringify(taskSpec.scheduling)
            : null;
        const variantsJson =
          taskSpec.variants !== undefined && taskSpec.variants.length > 0
            ? JSON.stringify(taskSpec.variants)
            : null;
        const priority = taskSpec.priority ?? jobPriority;
        const maxAttempts = taskSpec.maxAttempts ?? DEFAULT_TASK_MAX_ATTEMPTS;
        const timeoutMs = taskSpec.timeoutMs ?? DEFAULT_TASK_TIMEOUT_MS;

        try {
          insertTask.run(
            taskId,
            jobId,
            key,
            i,
            resolvedExecutor,
            baseEntrypoint,
            JSON.stringify(resolvedPayload),
            baseAssetsJson,
            resolvedExecutor,
            baseEntrypoint,
            basePayloadJson,
            baseAssetsJson,
            requirements !== undefined ? JSON.stringify(requirements) : null,
            schedulingJson,
            variantsJson,
            taskStatus,
            priority,
            maxAttempts,
            timeoutMs,
            taskError,
            now,
            now,
            taskFinishedAt
          );
        } catch (err) {
          if (err instanceof Error && /UNIQUE constraint failed|PRIMARY KEY/i.test(err.message)) {
            throw new ConflictError(`Task "${taskId}" already exists`);
          }
          throw err;
        }
      }

      const job = mapJobRow(this.readJobRow(jobId)!);
      const taskRows = this.db
        .prepare('SELECT * FROM tasks WHERE job_id = ? ORDER BY seq ASC, rowid ASC')
        .all(jobId) as unknown as TaskRow[];
      const tasks = taskRows.map((row) => mapTaskRow(row, this.assetsDir, true));

      events.push({ type: 'job.created', timestamp: now, data: job });
      if (immediatelyCancelled) {
        for (const t of tasks) {
          events.push({
            type: 'task.cancelled',
            timestamp: now,
            data: { taskId: t.id, jobId: t.jobId }
          });
        }
      }
      return { job, tasks };
    });

    this.emitAll(events);
    return { ...created, events };
  }

  listJobs(): JobRecord[] {
    const rows = this.db
      .prepare('SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC')
      .all() as unknown as JobRow[];
    return rows.map(mapJobRow);
  }

  getJob(jobId: string): JobRecord | null {
    const row = this.readJobRow(jobId);
    return row ? mapJobRow(row) : null;
  }

  listJobTasks(jobId: string): TaskRecord[] {
    const rows = this.db
      .prepare(
        'SELECT * FROM tasks WHERE job_id = ? ORDER BY seq ASC, created_at ASC, rowid ASC'
      )
      .all(jobId) as unknown as TaskRow[];
    return rows.map((row) => mapTaskRow(row, this.assetsDir, true));
  }

  getTask(taskId: string): TaskRecord | null {
    const row = this.readTaskRow(taskId);
    return row ? mapTaskRow(row, this.assetsDir, true) : null;
  }

  retryTask(taskId: string): TaskRecord | null {
    return this.retryTaskWithEvents(taskId)?.task ?? null;
  }

  retryTaskWithEvents(
    taskId: string
  ): { task: TaskRecord; job: JobRecord | null; events: GridEvent[] } | null {
    const now = Date.now();
    const events: GridEvent[] = [];

    const outcome = this.runInTransaction(() => {
      const existing = this.readTaskRow(taskId);
      if (!existing) {
        return null;
      }
      if (existing.status !== 'failed' && existing.status !== 'cancelled') {
        throw new ConflictError(
          `Task "${taskId}" is ${existing.status} and cannot be retried`
        );
      }

      const parentJob = this.readJobRow(existing.job_id);
      if (parentJob && parentJob.depends_on_json !== null) {
        let deps: string[];
        try {
          deps = JSON.parse(parentJob.depends_on_json) as string[];
        } catch {
          deps = [];
        }
        if (Array.isArray(deps) && deps.length > 0) {
          const placeholders = deps.map(() => '?').join(', ');
          const depRows = this.db
            .prepare(`SELECT id, status FROM jobs WHERE id IN (${placeholders})`)
            .all(...deps) as unknown as Array<{ id: string; status: JobStatus }>;
          for (const depRow of depRows) {
            if (depRow.status === 'failed' || depRow.status === 'cancelled') {
              throw new ConflictError(
                `Task "${taskId}" cannot be retried while upstream dependency "${depRow.id}" is ${depRow.status}`
              );
            }
          }
        }
      }

      const nextMaxAttempts =
        existing.attempts >= existing.max_attempts
          ? Math.max(existing.max_attempts, existing.attempts + 1)
          : existing.max_attempts;
      const resumeProgress = checkpointProgressOrZero(existing.checkpoint_json);

      this.db
        .prepare(
          `UPDATE tasks
           SET status = 'pending',
               executor = COALESCE(base_executor, executor),
               entrypoint = CASE WHEN base_executor IS NOT NULL THEN base_entrypoint ELSE entrypoint END,
               payload_json = COALESCE(base_payload_json, payload_json),
               assets_json = CASE WHEN base_executor IS NOT NULL THEN COALESCE(base_assets_json, assets_json) ELSE assets_json END,
               selected_variant_id = NULL,
               worker_id = NULL,
               lease_token = NULL,
               lease_expires_at = NULL,
               max_attempts = ?,
               progress = ?,
               progress_message = CASE WHEN checkpoint_json IS NOT NULL THEN progress_message ELSE NULL END,
               goal_json = CASE WHEN checkpoint_json IS NOT NULL THEN goal_json ELSE NULL END,
               result_json = NULL,
               error = NULL,
               updated_at = ?,
               started_at = NULL,
               finished_at = NULL,
               duration_ms = NULL
           WHERE id = ? AND status IN ('failed', 'cancelled')`
        )
        .run(nextMaxAttempts, resumeProgress, now, taskId);

      events.push({
        type: 'task.requeued',
        timestamp: now,
        data: {
          taskId: existing.id,
          jobId: existing.job_id,
          reason: 'manual_retry'
        }
      });

      const updatedJob = this.recomputeJobAndEmit(existing.job_id, now, events);
      const updatedTask = mapTaskRow(this.readTaskRow(taskId)!, this.assetsDir, true);
      return {
        task: updatedTask,
        job: updatedJob
      };
    });

    if (!outcome) {
      return null;
    }
    this.emitAll(events);
    return { ...outcome, events };
  }

  cancelTask(taskId: string): TaskRecord | null {
    return this.cancelTaskWithEvents(taskId)?.task ?? null;
  }

  cancelTaskWithEvents(
    taskId: string
  ): { task: TaskRecord; job: JobRecord | null; events: GridEvent[] } | null {
    const now = Date.now();
    const events: GridEvent[] = [];

    const outcome = this.runInTransaction(() => {
      const existing = this.readTaskRow(taskId);
      if (!existing) {
        return null;
      }
      if (existing.status === 'cancelled') {
        return {
          task: mapTaskRow(existing, this.assetsDir, true),
          job: this.getJob(existing.job_id)
        };
      }
      if (existing.status === 'completed' || existing.status === 'failed') {
        throw new ConflictError(
          `Task "${taskId}" is already ${existing.status} and cannot be cancelled`
        );
      }

      let releasedWorkerId: string | undefined;
      if (
        existing.status === 'leased' &&
        existing.worker_id !== null &&
        existing.lease_token !== null
      ) {
        const updated = this.db
          .prepare(
            `UPDATE workers
             SET status = CASE
                   WHEN status IN ('offline', 'draining') THEN status
                   ELSE 'online'
                 END,
                 active_task_id = NULL,
                 active_lease_token = NULL
             WHERE id = ? AND active_lease_token = ?`
          )
          .run(existing.worker_id, existing.lease_token);
        if (Number(updated.changes) > 0) {
          releasedWorkerId = existing.worker_id;
        }
      }

      this.db
        .prepare(
          `UPDATE tasks
           SET status = 'cancelled',
               worker_id = NULL,
               lease_token = NULL,
               lease_expires_at = NULL,
               updated_at = ?,
               finished_at = ?
           WHERE id = ? AND status IN ('pending', 'leased')`
        )
        .run(now, now, taskId);

      events.push({
        type: 'task.cancelled',
        timestamp: now,
        data: { taskId: existing.id, jobId: existing.job_id }
      });

      if (releasedWorkerId !== undefined) {
        const remaining = this.findAnyLeasedTask(releasedWorkerId, now);
        if (remaining && remaining.lease_token !== null) {
          this.db
            .prepare(
              `UPDATE workers
               SET status = CASE
                     WHEN status IN ('offline', 'draining') THEN status
                     ELSE 'busy'
                   END,
                   active_task_id = ?,
                   active_lease_token = ?
               WHERE id = ?`
            )
            .run(remaining.id, remaining.lease_token, releasedWorkerId);
        }
        const workerRow = this.readWorkerRow(releasedWorkerId);
        if (workerRow) {
          events.push({
            type: 'worker.updated',
            timestamp: now,
            data: mapWorkerRow(workerRow)
          });
        }
      }

      const updatedJob = this.recomputeJobAndEmit(existing.job_id, now, events);
      this.taskHoldStartMs.delete(taskId);

      const updatedTask = mapTaskRow(this.readTaskRow(taskId)!, this.assetsDir, true);
      return {
        task: updatedTask,
        job: updatedJob
      };
    });

    if (!outcome) {
      return null;
    }
    this.emitAll(events);
    return { ...outcome, events };
  }

  cancelJob(jobId: string): JobRecord | null {
    return this.cancelJobWithEvents(jobId)?.job ?? null;
  }

  cancelJobWithEvents(
    jobId: string
  ): { job: JobRecord; events: GridEvent[] } | null {
    const now = Date.now();
    const events: GridEvent[] = [];

    const job = this.runInTransaction(() => {
      const existing = this.readJobRow(jobId);
      if (!existing) {
        return null;
      }
      if (isTerminalJobStatus(existing.status)) {
        return mapJobRow(existing);
      }

      const cancellable = this.db
        .prepare(
          `SELECT id, job_id, worker_id, lease_token, status
           FROM tasks
           WHERE job_id = ? AND status IN ('pending', 'leased')`
        )
        .all(jobId) as unknown as Array<{
          id: string;
          job_id: string;
          worker_id: string | null;
          lease_token: string | null;
          status: TaskStatus;
        }>;

      const releasedWorkers = new Set<string>();
      for (const task of cancellable) {
        if (task.status === 'leased' && task.worker_id !== null && task.lease_token !== null) {
          const updated = this.db
            .prepare(
              `UPDATE workers
               SET status = CASE
                     WHEN status IN ('offline', 'draining') THEN status
                     ELSE 'online'
                   END,
                   active_task_id = NULL,
                   active_lease_token = NULL
               WHERE id = ? AND active_lease_token = ?`
            )
            .run(task.worker_id, task.lease_token);
          if (Number(updated.changes) > 0) {
            releasedWorkers.add(task.worker_id);
          }
        }
        events.push({
          type: 'task.cancelled',
          timestamp: now,
          data: { taskId: task.id, jobId: task.job_id }
        });
      }

      this.db
        .prepare(
          `UPDATE tasks
           SET status = 'cancelled',
               worker_id = NULL,
               lease_token = NULL,
               lease_expires_at = NULL,
               updated_at = ?,
               finished_at = ?
           WHERE job_id = ? AND status IN ('pending', 'leased')`
        )
        .run(now, now, jobId);

      for (const workerId of releasedWorkers) {
        const remaining = this.findAnyLeasedTask(workerId, now);
        if (remaining && remaining.lease_token !== null) {
          this.db
            .prepare(
              `UPDATE workers
               SET status = CASE
                     WHEN status IN ('offline', 'draining') THEN status
                     ELSE 'busy'
                   END,
                   active_task_id = ?,
                   active_lease_token = ?
               WHERE id = ?`
            )
            .run(remaining.id, remaining.lease_token, workerId);
        }
        const workerRow = this.readWorkerRow(workerId);
        if (workerRow) {
          events.push({
            type: 'worker.updated',
            timestamp: now,
            data: mapWorkerRow(workerRow)
          });
        }
      }

      const updatedJob = this.recomputeJobAndEmit(jobId, now, events, true)!;
      for (const task of cancellable) {
        this.taskHoldStartMs.delete(task.id);
      }
      return updatedJob;
    });

    if (!job) {
      return null;
    }
    this.emitAll(events);
    return { job, events };
  }

  deleteJob(jobId: string, opts: DeleteJobOptions = {}): JobRecord {
    return this.deleteJobWithEvents(jobId, opts).job;
  }

  deleteJobWithEvents(
    jobId: string,
    opts: DeleteJobOptions = {}
  ): { job: JobRecord; events: GridEvent[] } {
    const now = Date.now();
    const events: GridEvent[] = [];

    const job = this.runInTransaction(() => {
      const existing = this.readJobRow(jobId);
      if (!existing) {
        throw new NotFoundError(`Job "${jobId}" not found`);
      }

      const isActive = !isTerminalJobStatus(existing.status);
      if (isActive && !opts.force) {
        throw new ConflictError(
          `Job "${jobId}" is active (${existing.status}); pass force=true to cancel and delete`
        );
      }

      const releasedWorkers = new Set<string>();
      if (isActive) {
        const cancellable = this.db
          .prepare(
            `SELECT id, job_id, worker_id, lease_token, status
             FROM tasks
             WHERE job_id = ? AND status IN ('pending', 'leased')`
          )
          .all(jobId) as unknown as Array<{
            id: string;
            job_id: string;
            worker_id: string | null;
            lease_token: string | null;
            status: TaskStatus;
          }>;

        for (const task of cancellable) {
          if (
            task.status === 'leased' &&
            task.worker_id !== null &&
            task.lease_token !== null
          ) {
            const updated = this.db
              .prepare(
                `UPDATE workers
                 SET status = CASE
                       WHEN status IN ('offline', 'draining') THEN status
                       ELSE 'online'
                     END,
                     active_task_id = NULL,
                     active_lease_token = NULL
                 WHERE id = ? AND active_lease_token = ?`
              )
              .run(task.worker_id, task.lease_token);
            if (Number(updated.changes) > 0) {
              releasedWorkers.add(task.worker_id);
            }
          }
          events.push({
            type: 'task.cancelled',
            timestamp: now,
            data: { taskId: task.id, jobId: task.job_id }
          });
        }
      }

      if (isActive) {
        this.cascadeCancelDependents(existing.id, 'cancelled', now, events);
      }

      const deletedTaskRows = this.db
        .prepare('SELECT id FROM tasks WHERE job_id = ?')
        .all(jobId) as unknown as Array<{ id: string }>;
      for (const dt of deletedTaskRows) {
        this.taskHoldStartMs.delete(dt.id);
      }

      this.db.prepare('DELETE FROM jobs WHERE id = ?').run(jobId);

      for (const workerId of releasedWorkers) {
        const remaining = this.findAnyLeasedTask(workerId, now);
        if (remaining && remaining.lease_token !== null) {
          this.db
            .prepare(
              `UPDATE workers
               SET status = CASE
                     WHEN status IN ('offline', 'draining') THEN status
                     ELSE 'busy'
                   END,
                   active_task_id = ?,
                   active_lease_token = ?
               WHERE id = ?`
            )
            .run(remaining.id, remaining.lease_token, workerId);
        }
        const workerRow = this.readWorkerRow(workerId);
        if (workerRow) {
          events.push({
            type: 'worker.updated',
            timestamp: now,
            data: mapWorkerRow(workerRow)
          });
        }
      }

      return mapJobRow(existing);
    });

    this.emitAll(events);
    return { job, events };
  }

  pruneJobs(opts: PruneJobsOptions = {}): PruneJobsResult {
    const now = Date.now();
    const defaultStatuses: JobStatus[] = ['completed', 'failed', 'cancelled'];
    const rawStatuses =
      opts.statuses !== undefined && opts.statuses.length > 0
        ? opts.statuses
        : defaultStatuses;

    const uniqueStatuses = Array.from(new Set(rawStatuses));
    for (const status of uniqueStatuses) {
      if (!isTerminalJobStatus(status)) {
        throw new ConflictError(
          `Cannot prune active job status "${status}"; only completed, failed, or cancelled jobs may be pruned`
        );
      }
    }

    const olderThanMs =
      opts.olderThanMs !== undefined && Number.isFinite(opts.olderThanMs)
        ? Math.max(0, opts.olderThanMs)
        : undefined;

    const outcome = this.runInTransaction(() => {
      const placeholders = uniqueStatuses.map(() => '?').join(', ');
      const params: Array<string | number> = [...uniqueStatuses];
      let whereSql = `status IN (${placeholders})`;

      if (olderThanMs !== undefined) {
        const cutoff = now - olderThanMs;
        whereSql += ' AND COALESCE(finished_at, updated_at) <= ?';
        params.push(cutoff);
      }

      const matchingRows = this.db
        .prepare(`SELECT id FROM jobs WHERE ${whereSql}`)
        .all(...params) as unknown as Array<{ id: string }>;

      if (matchingRows.length === 0) {
        return { deletedCount: 0, deletedJobIds: [] as string[], prunedTaskIds: [] as string[] };
      }

      const deletedJobIds = matchingRows.map((row) => row.id);
      const prunedTaskRows = this.db
        .prepare(
          `SELECT id FROM tasks WHERE job_id IN (SELECT id FROM jobs WHERE ${whereSql})`
        )
        .all(...params) as unknown as Array<{ id: string }>;
      const prunedTaskIds = prunedTaskRows.map((row) => row.id);

      const res = this.db
        .prepare(`DELETE FROM jobs WHERE ${whereSql}`)
        .run(...params);

      return {
        deletedCount: Number(res.changes),
        deletedJobIds,
        prunedTaskIds
      };
    });

    for (const taskId of outcome.prunedTaskIds) {
      this.taskHoldStartMs.delete(taskId);
    }

    return {
      deletedCount: outcome.deletedCount,
      deletedJobIds: outcome.deletedJobIds
    };
  }

  /**
   * Runs bounded incremental auto-vacuum when the database has incremental
   * auto-vacuum enabled (mode 2), has free pages, and no tasks are leased.
   */
  runIncrementalVacuum(pages: number = 2000): IncrementalVacuumResult {
    const clampedPages =
      Number.isFinite(pages) && pages > 0 ? Math.max(1, Math.floor(pages)) : 2000;
    const autoVacuumRow = this.db
      .prepare('PRAGMA auto_vacuum')
      .get() as { auto_vacuum?: number } | undefined;
    const autoVacuumMode = autoVacuumRow?.auto_vacuum ?? 0;

    const freelistBeforeRow = this.db
      .prepare('PRAGMA freelist_count')
      .get() as { freelist_count?: number } | undefined;
    const freelistBefore = freelistBeforeRow?.freelist_count ?? 0;

    const leasedRow = this.db
      .prepare("SELECT COUNT(*) AS cnt FROM tasks WHERE status = 'leased'")
      .get() as { cnt: number };
    const leasedCount = leasedRow.cnt;

    if (autoVacuumMode === 2 && freelistBefore > 0 && leasedCount === 0) {
      this.db.exec(`PRAGMA incremental_vacuum(${clampedPages});`);
      const freelistAfterRow = this.db
        .prepare('PRAGMA freelist_count')
        .get() as { freelist_count?: number } | undefined;
      const freelistAfter = freelistAfterRow?.freelist_count ?? 0;
      return {
        ran: true,
        autoVacuumMode,
        freelistBefore,
        freelistAfter
      };
    }

    return {
      ran: false,
      autoVacuumMode,
      freelistBefore,
      freelistAfter: freelistBefore
    };
  }

  /**
   * Prunes expired terminal jobs (when retention is positive) and runs
   * bounded incremental auto-vacuum.
   */
  runDbMaintenance(opts?: { vacuumPages?: number }): DbMaintenanceResult {
    const prunedJobs =
      this.completedJobRetentionMs > 0
        ? this.pruneJobs({
            olderThanMs: this.completedJobRetentionMs,
            statuses: ['completed', 'cancelled', 'failed']
          })
        : { deletedCount: 0, deletedJobIds: [] };
    const vacuum = this.runIncrementalVacuum(opts?.vacuumPages ?? 2000);
    return { prunedJobs, vacuum };
  }

  /**
   * Switches the database to incremental auto-vacuum and performs a full
   * VACUUM when there are no pending/running jobs or pending/leased tasks.
   */
  enableIncrementalAutoVacuumAndVacuum(): EnableIncrementalAutoVacuumResult {
    const activeJobsRow = this.db
      .prepare(
        "SELECT COUNT(*) AS cnt FROM jobs WHERE status IN ('pending', 'running')"
      )
      .get() as { cnt: number };
    const activeJobs = activeJobsRow.cnt;

    const activeTasksRow = this.db
      .prepare(
        "SELECT COUNT(*) AS cnt FROM tasks WHERE status IN ('pending', 'leased')"
      )
      .get() as { cnt: number };
    const activeTasks = activeTasksRow.cnt;

    if (activeJobs > 0 || activeTasks > 0) {
      return {
        vacuumed: false,
        reason: 'active_work_in_progress',
        activeJobs,
        activeTasks
      };
    }

    const pageCountBeforeRow = this.db
      .prepare('PRAGMA page_count')
      .get() as { page_count?: number } | undefined;
    const autoVacuumBeforeRow = this.db
      .prepare('PRAGMA auto_vacuum')
      .get() as { auto_vacuum?: number } | undefined;
    const pageCountBefore = pageCountBeforeRow?.page_count ?? 0;
    const autoVacuumBefore = autoVacuumBeforeRow?.auto_vacuum ?? 0;

    this.db.exec('PRAGMA auto_vacuum = INCREMENTAL; VACUUM;');

    const pageCountAfterRow = this.db
      .prepare('PRAGMA page_count')
      .get() as { page_count?: number } | undefined;
    const autoVacuumAfterRow = this.db
      .prepare('PRAGMA auto_vacuum')
      .get() as { auto_vacuum?: number } | undefined;
    const pageCountAfter = pageCountAfterRow?.page_count ?? 0;
    const autoVacuumAfter = autoVacuumAfterRow?.auto_vacuum ?? 0;

    return {
      vacuumed: true,
      pageCountBefore,
      pageCountAfter,
      autoVacuumBefore,
      autoVacuumAfter
    };
  }

  private updateThroughputStatOnComplete(
    workerId: string,
    executor: ExecutorKind,
    profile: string,
    durationMs: number,
    now: number
  ): void {
    const existing = this.db
      .prepare(
        `SELECT ewma_duration_ms, sample_count, fail_ewma
         FROM worker_throughput_stats
         WHERE worker_id = ? AND executor = ? AND profile = ?`
      )
      .get(workerId, executor, profile) as
      | { ewma_duration_ms: number; sample_count: number; fail_ewma: number }
      | undefined;

    if (!existing) {
      this.db
        .prepare(
          `INSERT INTO worker_throughput_stats (
             worker_id, executor, profile, ewma_duration_ms, sample_count, fail_ewma, updated_at
           ) VALUES (?, ?, ?, ?, 1, 0, ?)`
        )
        .run(workerId, executor, profile, durationMs, now);
      return;
    }

    const nextEwma =
      existing.sample_count <= 0
        ? durationMs
        : existing.ewma_duration_ms * (1 - EWMA_ALPHA) + durationMs * EWMA_ALPHA;
    const nextSampleCount = existing.sample_count + 1;
    const nextFailEwma = existing.fail_ewma * (1 - EWMA_ALPHA);

    this.db
      .prepare(
        `UPDATE worker_throughput_stats
         SET ewma_duration_ms = ?,
             sample_count = ?,
             fail_ewma = ?,
             updated_at = ?
         WHERE worker_id = ? AND executor = ? AND profile = ?`
      )
      .run(nextEwma, nextSampleCount, nextFailEwma, now, workerId, executor, profile);
  }

  private updateThroughputStatOnFail(
    workerId: string,
    executor: ExecutorKind,
    profile: string,
    now: number
  ): void {
    const existing = this.db
      .prepare(
        `SELECT ewma_duration_ms, sample_count, fail_ewma
         FROM worker_throughput_stats
         WHERE worker_id = ? AND executor = ? AND profile = ?`
      )
      .get(workerId, executor, profile) as
      | { ewma_duration_ms: number; sample_count: number; fail_ewma: number }
      | undefined;

    if (!existing) {
      this.db
        .prepare(
          `INSERT INTO worker_throughput_stats (
             worker_id, executor, profile, ewma_duration_ms, sample_count, fail_ewma, updated_at
           ) VALUES (?, ?, ?, 0, 0, ?, ?)`
        )
        .run(workerId, executor, profile, EWMA_ALPHA, now);
      return;
    }

    const nextFailEwma = existing.fail_ewma * (1 - EWMA_ALPHA) + EWMA_ALPHA;
    this.db
      .prepare(
        `UPDATE worker_throughput_stats
         SET fail_ewma = ?,
             updated_at = ?
         WHERE worker_id = ? AND executor = ? AND profile = ?`
      )
      .run(nextFailEwma, now, workerId, executor, profile);
  }

  getEwmaStats(): EwmaStatsMap {
    const rows = this.db
      .prepare('SELECT * FROM worker_throughput_stats')
      .all() as unknown as WorkerThroughputRow[];
    const map = new Map<string, EwmaDurationStat>();
    for (const row of rows) {
      map.set(ewmaStatsKey(row.worker_id, row.executor, row.profile), {
        ewmaMs: row.ewma_duration_ms,
        sampleCount: row.sample_count,
        lastUpdatedAt: row.updated_at
      });
    }
    return map;
  }

  listWorkerThroughputStats(workerId?: string): WorkerThroughputStatRecord[] {
    const rows = workerId
      ? (this.db
          .prepare(
            'SELECT * FROM worker_throughput_stats WHERE worker_id = ? ORDER BY executor ASC, profile ASC'
          )
          .all(workerId) as unknown as WorkerThroughputRow[])
      : (this.db
          .prepare(
            'SELECT * FROM worker_throughput_stats ORDER BY worker_id ASC, executor ASC, profile ASC'
          )
          .all() as unknown as WorkerThroughputRow[]);
    return rows.map((row) => ({
      workerId: row.worker_id,
      executor: row.executor,
      profile: row.profile,
      ewmaDurationMs: row.ewma_duration_ms,
      sampleCount: row.sample_count,
      failEwma: row.fail_ewma,
      updatedAt: row.updated_at
    }));
  }

  private buildSchedulerWorkerView(
    row: WorkerRow,
    leasedTasks: ReadonlyArray<{
      id: string;
      executor: ExecutorKind;
      entrypoint: string | null;
      payload_json: string;
      assets_json: string;
      requirements_json: string | null;
      started_at: number | null;
      goal_json: string | null;
    }>,
    ewmaStats: EwmaStatsMap,
    nowMs: number
  ): SchedulerWorkerView {
    const capabilities = JSON.parse(row.capabilities_json) as DeviceCapabilities;
    const tagsSet = new Set(
      capabilities.tags.map((t) => t.trim().toLowerCase()).filter(Boolean)
    );
    const telemetry =
      row.telemetry_json !== null
        ? (JSON.parse(row.telemetry_json) as RunnerPerformanceTelemetry)
        : undefined;
    const goal =
      row.goal_json !== null
        ? (JSON.parse(row.goal_json) as TaskGoalTelemetry)
        : undefined;

    const view: SchedulerWorkerView = {
      id: row.id,
      ...(row.name !== null ? { name: row.name } : {}),
      status: row.status,
      capabilities,
      lastHeartbeatAt: row.last_heartbeat_at,
      ...(capabilities.cachedAssetHashes !== undefined
        ? { cachedAssetHashes: capabilities.cachedAssetHashes }
        : {}),
      ...(telemetry !== undefined ? { telemetry } : {}),
      ...(goal !== undefined ? { goal } : {}),
      ...(telemetry?.networkRttMs !== undefined
        ? { networkRttMs: telemetry.networkRttMs }
        : {}),
      ...(telemetry?.maxLanes !== undefined ? { maxLanes: telemetry.maxLanes } : {}),
      tagsSet
    };

    if (leasedTasks.length > 0) {
      view.activeTaskCount = leasedTasks.length;
      view.activeLanes = telemetry?.activeLanes ?? leasedTasks.length;
      let anyGpuExclusive = false;
      const laneEtas: number[] = [];

      for (const lt of leasedTasks) {
        const req =
          lt.requirements_json !== null
            ? (JSON.parse(lt.requirements_json) as TaskRequirements)
            : undefined;
        if (req?.gpuExclusive === true) {
          anyGpuExclusive = true;
        }
        const taskGoal =
          lt.goal_json !== null
            ? (JSON.parse(lt.goal_json) as TaskGoalTelemetry)
            : undefined;
        if (
          taskGoal?.etaMs !== undefined &&
          Number.isFinite(taskGoal.etaMs) &&
          taskGoal.etaMs >= 0
        ) {
          laneEtas.push(taskGoal.etaMs);
        } else if (
          goal?.etaMs !== undefined &&
          Number.isFinite(goal.etaMs) &&
          goal.etaMs >= 0 &&
          (row.active_task_id === lt.id || leasedTasks.length === 1)
        ) {
          laneEtas.push(goal.etaMs);
        } else if (lt.started_at !== null) {
          const payload = JSON.parse(lt.payload_json) as Record<string, unknown>;
          const assets = parseAssetsJson(lt.assets_json);
          const estTotal = estimateTaskDurationMs(
            view,
            {
              executor: lt.executor,
              ...(lt.entrypoint !== null ? { entrypoint: lt.entrypoint } : {}),
              payload,
              ...(assets !== undefined ? { assets: [...assets] } : {}),
              ...(req !== undefined ? { requirements: req } : {})
            },
            ewmaStats,
            { nowMs }
          );
          const elapsed = Math.max(0, nowMs - lt.started_at);
          laneEtas.push(Math.max(0, estTotal - elapsed));
        } else if (telemetry?.avgTaskMs !== undefined && telemetry.avgTaskMs > 0) {
          laneEtas.push(telemetry.avgTaskMs);
        }
      }

      if (anyGpuExclusive) {
        view.activeTaskIsGpuExclusive = true;
      }
      if (laneEtas.length > 0) {
        laneEtas.sort((a, b) => a - b);
        view.laneReadyAtMs = laneEtas;
        view.activeTaskEtaMs = laneEtas[0]!;
      }
    } else if (row.status === 'busy') {
      view.activeLanes = telemetry?.activeLanes ?? 1;
      if (goal?.etaMs !== undefined && Number.isFinite(goal.etaMs) && goal.etaMs >= 0) {
        view.activeTaskEtaMs = goal.etaMs;
        view.laneReadyAtMs = [goal.etaMs];
      }
    } else {
      view.activeTaskCount = 0;
      view.activeLanes = telemetry?.activeLanes ?? 0;
    }

    return view;
  }

  listSchedulerWorkerViews(nowMs: number = Date.now()): SchedulerWorkerView[] {
    const cutoff = nowMs - this.workerOfflineMs;
    const workerRows = this.db
      .prepare(
        `SELECT * FROM workers
         WHERE status IN ('online', 'busy') AND last_heartbeat_at >= ?
         ORDER BY last_heartbeat_at DESC, id ASC`
      )
      .all(cutoff) as unknown as WorkerRow[];

    if (workerRows.length === 0) {
      return [];
    }

    const leasedRows = this.db
      .prepare(
        `SELECT id, worker_id, executor, entrypoint, payload_json, assets_json,
                requirements_json, started_at, goal_json
         FROM tasks
         WHERE status = 'leased' AND worker_id IS NOT NULL`
      )
      .all() as unknown as Array<{
        id: string;
        worker_id: string;
        executor: ExecutorKind;
        entrypoint: string | null;
        payload_json: string;
        assets_json: string;
        requirements_json: string | null;
        started_at: number | null;
        goal_json: string | null;
      }>;

    const leasedByWorker = new Map<string, typeof leasedRows>();
    for (const lr of leasedRows) {
      let arr = leasedByWorker.get(lr.worker_id);
      if (!arr) {
        arr = [];
        leasedByWorker.set(lr.worker_id, arr);
      }
      arr.push(lr);
    }

    const ewmaStats = leasedRows.length > 0 ? this.getEwmaStats() : new Map();
    return workerRows.map((row) =>
      this.buildSchedulerWorkerView(
        row,
        leasedByWorker.get(row.id) ?? [],
        ewmaStats,
        nowMs
      )
    );
  }

  planJobMakespan(
    jobSpec: JobSpec,
    nowMs: number = Date.now()
  ): MakespanPlanResult {
    const activeViews = this.listSchedulerWorkerViews(nowMs);
    const ewmaStats = this.getEwmaStats();
    const simTasks: SchedulerTaskInput[] = [];

    for (let i = 0; i < jobSpec.tasks.length; i++) {
      const taskSpec = jobSpec.tasks[i]!;
      const key = taskSpec.key?.trim() || `task-${i}`;
      const id = taskSpec.id?.trim() || key;
      const priority = taskSpec.priority ?? jobSpec.priority ?? 0;
      const baseAssets = mergeAssets(jobSpec.defaultAssets, taskSpec.assets);
      const baseReq = mergeRequirements(
        jobSpec.defaultRequirements,
        taskSpec.requirements
      );
      const taskVariants =
        taskSpec.variants && taskSpec.variants.length > 0
          ? taskSpec.variants
          : jobSpec.defaultVariants;

      if (taskVariants && taskVariants.length > 0) {
        let bestVariant: TaskVariant | undefined;
        let bestReqs: TaskRequirements | undefined;
        let bestAssets: AssetRef[] = baseAssets;
        let bestScore = -1;

        for (const view of activeViews) {
          const picked = selectBestTaskVariant(
            view.capabilities,
            {
              ...(taskSpec.executor !== undefined ? { executor: taskSpec.executor } : {}),
              ...(taskSpec.entrypoint !== undefined
                ? { entrypoint: taskSpec.entrypoint }
                : {}),
              ...(taskSpec.payload !== undefined ? { payload: taskSpec.payload } : {}),
              assets: baseAssets,
              ...(baseReq !== undefined ? { requirements: baseReq } : {}),
              ...(taskSpec.scheduling !== undefined
                ? { scheduling: taskSpec.scheduling }
                : {}),
              variants: taskVariants
            },
            view.tagsSet,
            undefined,
            undefined,
            jobSpec.defaultScheduling
          );
          if (picked && picked.score > bestScore) {
            bestScore = picked.score;
            bestVariant = picked.variant;
            bestReqs = picked.expandedRequirements;
            bestAssets = picked.assets;
          }
        }

        const chosen = bestVariant ?? taskVariants[0]!;
        const mergedPayload: Record<string, unknown> = {
          ...(taskSpec.payload ?? {}),
          ...(chosen.payload ?? {})
        };
        if (
          chosen.speedMultiplier !== undefined &&
          mergedPayload.speedMultiplier === undefined
        ) {
          mergedPayload.speedMultiplier = chosen.speedMultiplier;
        }
        const chosenScheduling = mergeSchedulingHints(
          jobSpec.defaultScheduling,
          mergeSchedulingHints(taskSpec.scheduling, chosen.scheduling)
        );
        const finalAssets =
          bestVariant !== undefined
            ? bestAssets
            : mergeAssets(baseAssets, chosen.assets);
        const finalReqs =
          bestReqs ??
          expandWorkloadProfile(
            chosenScheduling?.profile ?? 'auto',
            finalAssets,
            mergeRequirements(baseReq, chosen.requirements)
          ).requirements;
        const resolvedEntrypoint = chosen.entrypoint ?? taskSpec.entrypoint;

        simTasks.push({
          id,
          key,
          executor: chosen.executor,
          ...(resolvedEntrypoint !== undefined
            ? { entrypoint: resolvedEntrypoint }
            : {}),
          payload: mergedPayload,
          assets: finalAssets,
          requirements: finalReqs,
          priority
        });
      } else {
        const mergedScheduling = mergeSchedulingHints(
          jobSpec.defaultScheduling,
          taskSpec.scheduling
        );
        const finalReqs =
          mergedScheduling !== undefined
            ? expandWorkloadProfile(
                mergedScheduling.profile ?? 'auto',
                baseAssets,
                baseReq
              ).requirements
            : baseReq;

        simTasks.push({
          id,
          key,
          executor: taskSpec.executor!,
          ...(taskSpec.entrypoint !== undefined
            ? { entrypoint: taskSpec.entrypoint }
            : {}),
          payload: taskSpec.payload ?? {},
          assets: baseAssets,
          ...(finalReqs !== undefined ? { requirements: finalReqs } : {}),
          priority
        });
      }
    }

    const defaultSchedExt = jobSpec.defaultScheduling as
      | ExtendedSchedulingHints
      | undefined;
    return simulateJobMakespan(simTasks, activeViews, ewmaStats, {
      nowMs,
      staleHeartbeatMs: this.workerOfflineMs,
      ...(defaultSchedExt?.maxHoldMs !== undefined
        ? { maxHoldCapMs: defaultSchedExt.maxHoldMs }
        : {})
    });
  }

  private resolveCandidateMetaForWorker(
    capabilities: DeviceCapabilities,
    workerTagsSet: ReadonlySet<string>,
    taskMeta: {
      executor: ExecutorKind;
      entrypoint: string | null;
      assets_json: string;
      requirements_json: string | null;
      scheduling_json: string | null;
      variants_json: string | null;
      default_scheduling_json: string | null;
      default_variants_json: string | null;
    },
    allowGpu: boolean,
    disallowGpuExclusive = false
  ): {
    score: number;
    executor: ExecutorKind;
    entrypoint: string | null;
    assets: AssetRef[];
    assetsJson: string;
    requirements: TaskRequirements | undefined;
    selectedVariantId: string | null;
    hasVariant: boolean;
    variantPayload: Record<string, unknown> | undefined;
    variantSpeedMultiplier: number | undefined;
    mergedScheduling: ExtendedSchedulingHints | undefined;
    isGpu: boolean;
  } | null {
    const taskRequirements =
      taskMeta.requirements_json !== null
        ? (JSON.parse(taskMeta.requirements_json) as TaskRequirements)
        : undefined;
    const taskAssets = JSON.parse(taskMeta.assets_json) as AssetRef[];
    const taskScheduling =
      taskMeta.scheduling_json != null
        ? (JSON.parse(taskMeta.scheduling_json) as SchedulingHints)
        : undefined;
    const jobDefaultScheduling =
      taskMeta.default_scheduling_json != null
        ? (JSON.parse(taskMeta.default_scheduling_json) as SchedulingHints)
        : undefined;
    const taskVariants =
      taskMeta.variants_json != null
        ? (JSON.parse(taskMeta.variants_json) as TaskVariant[])
        : undefined;
    const jobDefaultVariants =
      taskMeta.default_variants_json != null
        ? (JSON.parse(taskMeta.default_variants_json) as TaskVariant[])
        : undefined;
    const candidateVariants =
      taskVariants && taskVariants.length > 0
        ? taskVariants
        : jobDefaultVariants && jobDefaultVariants.length > 0
          ? jobDefaultVariants
          : undefined;

    if (candidateVariants !== undefined) {
      const eligibleVariants = candidateVariants.filter((v) => {
        if (v.executor === 'command' && capabilities.commandExec !== true) {
          return false;
        }
        if (v.executor === 'webgpu-compute' && !capabilities.webgpu) {
          return false;
        }
        const vReq = mergeRequirements(taskRequirements, v.requirements);
        if (disallowGpuExclusive && vReq?.gpuExclusive === true) {
          return false;
        }
        if (!allowGpu) {
          const vSched = mergeSchedulingHints(
            jobDefaultScheduling,
            mergeSchedulingHints(taskScheduling, v.scheduling)
          );
          if (
            isCoordinatorGpuTask({
              executor: v.executor,
              requirements: vReq,
              scheduling: vSched
            })
          ) {
            return false;
          }
        }
        return true;
      });
      if (eligibleVariants.length === 0) {
        return null;
      }

      const selected = selectBestTaskVariant(
        capabilities,
        {
          executor: taskMeta.executor,
          ...(taskMeta.entrypoint !== null ? { entrypoint: taskMeta.entrypoint } : {}),
          assets: taskAssets,
          ...(taskRequirements !== undefined
            ? { requirements: taskRequirements }
            : {}),
          ...(taskScheduling !== undefined ? { scheduling: taskScheduling } : {}),
          variants: eligibleVariants
        },
        workerTagsSet,
        undefined,
        undefined,
        jobDefaultScheduling
      );
      if (!selected) {
        return null;
      }

      const v = selected.variant;
      const mergedScheduling = mergeSchedulingHints(
        jobDefaultScheduling,
        mergeSchedulingHints(taskScheduling, v.scheduling)
      );
      const isGpu = isCoordinatorGpuTask({
        executor: v.executor,
        requirements: selected.expandedRequirements,
        scheduling: mergedScheduling
      });
      if (!allowGpu && isGpu) {
        return null;
      }
      if (disallowGpuExclusive && selected.expandedRequirements?.gpuExclusive === true) {
        return null;
      }

      const resolvedEntrypoint = v.entrypoint ?? taskMeta.entrypoint ?? null;

      return {
        score: selected.score,
        executor: v.executor,
        entrypoint: resolvedEntrypoint,
        assets: selected.assets,
        assetsJson: JSON.stringify(selected.assets),
        requirements: selected.expandedRequirements,
        selectedVariantId: v.id,
        hasVariant: true,
        variantPayload: v.payload,
        variantSpeedMultiplier: v.speedMultiplier,
        mergedScheduling,
        isGpu
      };
    }

    const mergedScheduling = mergeSchedulingHints(
      jobDefaultScheduling,
      taskScheduling
    );
    if (mergedScheduling !== undefined) {
      if (taskMeta.executor === 'command' && capabilities.commandExec !== true) {
        return null;
      }
      if (taskMeta.executor === 'webgpu-compute' && !capabilities.webgpu) {
        return null;
      }
      const selected = selectBestTaskVariant(
        capabilities,
        {
          executor: taskMeta.executor,
          ...(taskMeta.entrypoint !== null ? { entrypoint: taskMeta.entrypoint } : {}),
          assets: taskAssets,
          ...(taskRequirements !== undefined
            ? { requirements: taskRequirements }
            : {}),
          scheduling: mergedScheduling
        },
        workerTagsSet
      );
      if (!selected) {
        return null;
      }
      const isGpu = isCoordinatorGpuTask({
        executor: taskMeta.executor,
        requirements: selected.expandedRequirements,
        scheduling: mergedScheduling
      });
      if (!allowGpu && isGpu) {
        return null;
      }
      if (disallowGpuExclusive && selected.expandedRequirements?.gpuExclusive === true) {
        return null;
      }
      return {
        score: selected.score,
        executor: taskMeta.executor,
        entrypoint: taskMeta.entrypoint,
        assets: taskAssets,
        assetsJson: taskMeta.assets_json,
        requirements: selected.expandedRequirements,
        selectedVariantId: null,
        hasVariant: false,
        variantPayload: undefined,
        variantSpeedMultiplier: undefined,
        mergedScheduling,
        isGpu
      };
    }

    const isGpu = isCoordinatorGpuTask({
      executor: taskMeta.executor,
      requirements: taskRequirements
    });
    if (!allowGpu && isGpu) {
      return null;
    }
    if (disallowGpuExclusive && taskRequirements?.gpuExclusive === true) {
      return null;
    }
    const baseScore = scoreCoordinatorWorkerFit(
      capabilities,
      taskRequirements,
      workerTagsSet,
      taskMeta.executor,
      taskAssets.length > 0 ? taskAssets : undefined
    );
    if (baseScore < 0) {
      return null;
    }
    const cacheBonus = computeAssetCacheAffinityBonus(capabilities, taskAssets);
    return {
      score: Math.round((baseScore + cacheBonus) * 100) / 100,
      executor: taskMeta.executor,
      entrypoint: taskMeta.entrypoint,
      assets: taskAssets,
      assetsJson: taskMeta.assets_json,
      requirements: taskRequirements,
      selectedVariantId: null,
      hasVariant: false,
      variantPayload: undefined,
      variantSpeedMultiplier: undefined,
      mergedScheduling: undefined,
      isGpu
    };
  }

  private materializeResolvedCandidate(
    meta: NonNullable<ReturnType<GridStore['resolveCandidateMetaForWorker']>>,
    row: {
      id: string;
      task_key: string;
      priority: number;
      payload_json: string;
    }
  ): {
    score: number;
    executor: ExecutorKind;
    entrypoint: string | null;
    payloadJson: string;
    assetsJson: string;
    selectedVariantId: string | null;
    mergedScheduling: ExtendedSchedulingHints | undefined;
    taskView: SchedulerTaskInput;
    isGpu: boolean;
  } {
    const basePayload = JSON.parse(row.payload_json) as Record<string, unknown>;
    const mergedPayload: Record<string, unknown> = meta.hasVariant
      ? { ...basePayload, ...(meta.variantPayload ?? {}) }
      : basePayload;
    const payloadJson = meta.hasVariant
      ? JSON.stringify(mergedPayload)
      : row.payload_json;
    const taskViewPayload =
      meta.hasVariant &&
      meta.variantSpeedMultiplier !== undefined &&
      mergedPayload.speedMultiplier === undefined
        ? { ...mergedPayload, speedMultiplier: meta.variantSpeedMultiplier }
        : mergedPayload;

    return {
      score: meta.score,
      executor: meta.executor,
      entrypoint: meta.entrypoint,
      payloadJson,
      assetsJson: meta.assetsJson,
      selectedVariantId: meta.selectedVariantId,
      mergedScheduling: meta.mergedScheduling,
      taskView: {
        id: row.id,
        key: row.task_key,
        executor: meta.executor,
        ...(meta.entrypoint !== null ? { entrypoint: meta.entrypoint } : {}),
        payload: taskViewPayload,
        assets: meta.assets,
        ...(meta.requirements !== undefined ? { requirements: meta.requirements } : {}),
        priority: row.priority
      },
      isGpu: meta.isGpu
    };
  }

  private resolveCandidateForWorker(
    capabilities: DeviceCapabilities,
    workerTagsSet: ReadonlySet<string>,
    task: {
      id: string;
      task_key: string;
      priority: number;
      executor: ExecutorKind;
      entrypoint: string | null;
      payload_json: string;
      assets_json: string;
      requirements_json: string | null;
      scheduling_json: string | null;
      variants_json: string | null;
      default_scheduling_json: string | null;
      default_variants_json: string | null;
    },
    allowGpu: boolean,
    disallowGpuExclusive = false
  ): ReturnType<GridStore['materializeResolvedCandidate']> | null {
    const meta = this.resolveCandidateMetaForWorker(
      capabilities,
      workerTagsSet,
      task,
      allowGpu,
      disallowGpuExclusive
    );
    if (!meta) {
      return null;
    }
    return this.materializeResolvedCandidate(meta, task);
  }

  claimTask(
    workerId: string,
    opts: { allowConcurrent?: boolean; preferredTaskId?: string; allowGpu?: boolean } = {}
  ): LeaseGrant | null {
    const now = Date.now();
    const events: GridEvent[] = [];
    const allowGpu = opts.allowGpu !== false;
    const stagedHoldStarts = new Map<string, number>();
    let claimedTaskId: string | undefined;

    const grant = this.runInTransaction(() => {
      const workerRow = this.readWorkerRow(workerId);
      if (!workerRow || workerRow.status === 'offline' || workerRow.status === 'draining') {
        return null;
      }

      // Prevent a worker with a live lease from claiming a second overlapping task
      // unless concurrent multi-lane claiming is explicitly enabled.
      const primaryLease =
        workerRow.active_lease_token !== null
          ? this.readLeasedTaskByToken(workerId, workerRow.active_lease_token, now)
          : undefined;
      const existingLease = primaryLease ?? this.findAnyLeasedTask(workerId, now);
      if (existingLease && !opts.allowConcurrent) {
        return null;
      }

      const capabilities = JSON.parse(workerRow.capabilities_json) as DeviceCapabilities;
      const workerTagsSet = new Set(
        capabilities.tags.map((tag) => tag.trim().toLowerCase())
      );

      // Pre-fetch active peer SchedulerWorkerViews and EWMA stats ONCE before scanning pending tasks.
      const activeViews = this.listSchedulerWorkerViews(now);
      const ewmaStats = this.getEwmaStats();
      const claimingView =
        activeViews.find((v) => v.id === workerId) ??
        this.buildSchedulerWorkerView(workerRow, [], ewmaStats, now);

      let claimingHasGpuExclusive = claimingView.activeTaskIsGpuExclusive === true;
      let claimingHasActiveGpu = claimingHasGpuExclusive;
      if (existingLease && opts.allowConcurrent && !claimingHasGpuExclusive) {
        const activeLeases = this.db
          .prepare(
            `SELECT t.executor, t.requirements_json, COALESCE(t.scheduling_json, j.default_scheduling_json) AS scheduling_json
             FROM tasks t
             JOIN jobs j ON j.id = t.job_id
             WHERE t.status = 'leased' AND t.worker_id = ? AND t.lease_expires_at > ?`
          )
          .all(workerId, now) as unknown as Array<{
          executor: ExecutorKind;
          requirements_json: string | null;
          scheduling_json: string | null;
        }>;
        for (const lt of activeLeases) {
          const ltReq =
            lt.requirements_json !== null
              ? (JSON.parse(lt.requirements_json) as TaskRequirements)
              : undefined;
          const ltSched =
            lt.scheduling_json !== null
              ? (JSON.parse(lt.scheduling_json) as SchedulingHints)
              : undefined;
          if (ltReq?.gpuExclusive === true) {
            claimingHasGpuExclusive = true;
            claimingHasActiveGpu = true;
            break;
          }
          if (
            isCoordinatorGpuTask({
              executor: lt.executor,
              requirements: ltReq,
              scheduling: ltSched
            })
          ) {
            claimingHasActiveGpu = true;
          }
        }
      }
      const effectiveAllowGpu = allowGpu && !claimingHasGpuExclusive;
      const disallowGpuExclusive = claimingHasActiveGpu;

      let bestRow: TaskRow | undefined;
      let bestResolved:
        | ReturnType<GridStore['resolveCandidateForWorker']>
        | undefined;

      const preferredId = opts.preferredTaskId?.trim();
      if (preferredId) {
        const preferred = this.readTaskRow(preferredId);
        if (preferred && preferred.status === 'pending') {
          const preferredJob = this.readJobRow(preferred.job_id);
          const unblocked =
            preferredJob !== undefined &&
            this.isJobDependenciesSatisfied(preferredJob.depends_on_json);
          if (unblocked && preferredJob) {
            const baseExecutor = preferred.base_executor ?? preferred.executor;
            const baseEntrypoint =
              preferred.base_executor !== null
                ? preferred.base_entrypoint
                : preferred.entrypoint;
            const basePayloadJson =
              preferred.base_payload_json ?? preferred.payload_json;
            const baseAssetsJson =
              preferred.base_executor !== null && preferred.base_assets_json !== null
                ? preferred.base_assets_json
                : preferred.assets_json;
            const resolved = this.resolveCandidateForWorker(
              capabilities,
              workerTagsSet,
              {
                id: preferred.id,
                task_key: preferred.task_key,
                priority: preferred.priority,
                executor: baseExecutor,
                entrypoint: baseEntrypoint,
                payload_json: basePayloadJson,
                assets_json: baseAssetsJson,
                requirements_json: preferred.requirements_json,
                scheduling_json: preferred.scheduling_json,
                variants_json: preferred.variants_json,
                default_scheduling_json: preferredJob.default_scheduling_json,
                default_variants_json: preferredJob.default_variants_json
              },
              effectiveAllowGpu,
              disallowGpuExclusive
            );
            if (resolved) {
              bestRow = preferred;
              bestResolved = resolved;
            }
          }
        }
      }

      if (!bestRow) {
        const upstreamWithDependents = new Set<string>();
        const activeDepRows = this.db
          .prepare(
            `SELECT depends_on_json FROM jobs
             WHERE status IN ('pending', 'running') AND depends_on_json IS NOT NULL`
          )
          .all() as unknown as Array<{ depends_on_json: string }>;
        for (const dr of activeDepRows) {
          try {
            const deps = JSON.parse(dr.depends_on_json) as unknown;
            if (Array.isArray(deps)) {
              for (const dep of deps) {
                if (typeof dep === 'string') {
                  upstreamWithDependents.add(dep);
                }
              }
            }
          } catch {
            // Ignore malformed depends_on_json.
          }
        }

        const candidateRows = this.db
          .prepare(
            `SELECT t.id, t.job_id, t.task_key, t.priority,
                    COALESCE(t.base_executor, t.executor) AS executor,
                    CASE WHEN t.base_executor IS NOT NULL THEN t.base_entrypoint ELSE t.entrypoint END AS entrypoint,
                    COALESCE(t.base_payload_json, t.payload_json) AS payload_json,
                    CASE WHEN t.base_executor IS NOT NULL THEN COALESCE(t.base_assets_json, t.assets_json) ELSE t.assets_json END AS assets_json,
                    t.requirements_json, t.scheduling_json, t.variants_json,
                    j.depends_on_json, j.default_scheduling_json, j.default_variants_json
             FROM tasks t
             JOIN jobs j ON j.id = t.job_id
             WHERE t.status = 'pending'
             ORDER BY t.priority DESC, t.created_at ASC, t.seq ASC`
          )
          .all() as unknown as Array<{
            id: string;
            job_id: string;
            task_key: string;
            priority: number;
            executor: ExecutorKind;
            entrypoint: string | null;
            payload_json: string;
            assets_json: string;
            requirements_json: string | null;
            scheduling_json: string | null;
            variants_json: string | null;
            depends_on_json: string | null;
            default_scheduling_json: string | null;
            default_variants_json: string | null;
          }>;

        const unblockedJobCache = new Map<string, boolean>();
        const isRowUnblocked = (jobId: string, dependsOnJson: string | null): boolean => {
          if (dependsOnJson === null) {
            return true;
          }
          let unblocked = unblockedJobCache.get(jobId);
          if (unblocked === undefined) {
            unblocked = this.isJobDependenciesSatisfied(dependsOnJson);
            unblockedJobCache.set(jobId, unblocked);
          }
          return unblocked;
        };

        // Pre-compute unblocked pending task counts for accurate queue drain sizing.
        let unblockedGpuPending = 0;
        let unblockedCpuPending = 0;
        for (const r of candidateRows) {
          if (!isRowUnblocked(r.job_id, r.depends_on_json)) {
            continue;
          }
          const req =
            r.requirements_json !== null
              ? (JSON.parse(r.requirements_json) as TaskRequirements)
              : undefined;
          const sched =
            r.scheduling_json != null
              ? (JSON.parse(r.scheduling_json) as SchedulingHints)
              : r.default_scheduling_json != null
                ? (JSON.parse(r.default_scheduling_json) as SchedulingHints)
                : undefined;
          if (isCoordinatorGpuTask({ executor: r.executor, requirements: req, scheduling: sched })) {
            unblockedGpuPending += 1;
          } else {
            unblockedCpuPending += 1;
          }
        }

        let bestCandidateId: string | undefined;
        let bestCandidateResolved:
          | NonNullable<ReturnType<GridStore['resolveCandidateForWorker']>>
          | undefined;
        let bestScore = -1;
        let matchedPriority: number | undefined;
        const resolveCache = new Map<
          string,
          ReturnType<GridStore['resolveCandidateMetaForWorker']>
        >();

        for (const row of candidateRows) {
          if (matchedPriority !== undefined && row.priority < matchedPriority) {
            break;
          }
          if (!isRowUnblocked(row.job_id, row.depends_on_json)) {
            continue;
          }

          const cacheKey = `${row.executor}\0${row.entrypoint ?? ''}\0${row.requirements_json ?? ''}\0${row.assets_json ?? ''}\0${row.scheduling_json ?? ''}\0${row.variants_json ?? ''}\0${row.default_scheduling_json ?? ''}\0${row.default_variants_json ?? ''}`;
          let meta = resolveCache.get(cacheKey);
          if (meta === undefined && !resolveCache.has(cacheKey)) {
            meta = this.resolveCandidateMetaForWorker(
              capabilities,
              workerTagsSet,
              row,
              effectiveAllowGpu,
              disallowGpuExclusive
            );
            resolveCache.set(cacheKey, meta);
          }
          if (!meta) {
            continue;
          }
          const resolved = this.materializeResolvedCandidate(meta, row);

          if (matchedPriority === undefined || resolved.score > bestScore) {
            const allowStragglerHold =
              resolved.mergedScheduling?.allowStragglerHold !== false &&
              !upstreamWithDependents.has(row.job_id);
            if (allowStragglerHold && activeViews.length > 1) {
              const taskView = resolved.taskView;
              const claimingEtaMs = estimateTaskDurationMs(
                claimingView,
                taskView,
                ewmaStats,
                { nowMs: now }
              );
              if (claimingEtaMs >= 500) {
                const pendingForClass = Math.max(
                  1,
                  resolved.isGpu ? unblockedGpuPending : unblockedCpuPending
                );
                const heldSinceMs =
                  stagedHoldStarts.get(row.id) ?? this.taskHoldStartMs.get(row.id);
                const holdDecision = shouldHoldForFasterWorker(
                  claimingView,
                  taskView,
                  activeViews,
                  pendingForClass,
                  ewmaStats,
                  {
                    nowMs: now,
                    staleHeartbeatMs: this.workerOfflineMs,
                    ...(resolved.mergedScheduling?.maxHoldMs !== undefined
                      ? { maxHoldCapMs: resolved.mergedScheduling.maxHoldMs }
                      : {})
                  },
                  heldSinceMs
                );
                if (holdDecision.hold) {
                  if (heldSinceMs === undefined) {
                    stagedHoldStarts.set(row.id, now);
                  }
                  continue;
                }
              }
            }

            matchedPriority = row.priority;
            bestCandidateId = row.id;
            bestCandidateResolved = resolved;
            bestScore = resolved.score;
          }
        }

        if (bestCandidateId !== undefined && bestCandidateResolved !== undefined) {
          bestRow = this.readTaskRow(bestCandidateId);
          bestResolved = bestCandidateResolved;
        }
      }

      if (!bestRow || !bestResolved) {
        return null;
      }

      stagedHoldStarts.delete(bestRow.id);
      claimedTaskId = bestRow.id;

      const hasCheckpoint = bestRow.checkpoint_json !== null;
      const resumeProgress = hasCheckpoint
        ? checkpointProgressOrZero(bestRow.checkpoint_json)
        : 0;
      const leaseToken = `lse_${randomUUID()}`;
      const leaseDurationMs = this.leaseDurationFor(bestRow.timeout_ms);
      const leaseExpiresAt = now + leaseDurationMs;

      this.db
        .prepare(
          `UPDATE tasks
           SET status = 'leased',
               attempts = attempts + 1,
               executor = ?,
               entrypoint = ?,
               payload_json = ?,
               assets_json = ?,
               selected_variant_id = ?,
               worker_id = ?,
               lease_token = ?,
               lease_expires_at = ?,
               progress = ?,
               progress_message = CASE WHEN ? THEN progress_message ELSE NULL END,
               goal_json = CASE WHEN ? THEN goal_json ELSE NULL END,
               duration_ms = NULL,
               resumed_from_checkpoint = ?,
               started_at = ?,
               updated_at = ?
           WHERE id = ? AND status = 'pending'`
        )
        .run(
          bestResolved.executor,
          bestResolved.entrypoint,
          bestResolved.payloadJson,
          bestResolved.assetsJson,
          bestResolved.selectedVariantId,
          workerId,
          leaseToken,
          leaseExpiresAt,
          resumeProgress,
          hasCheckpoint ? 1 : 0,
          hasCheckpoint ? 1 : 0,
          hasCheckpoint ? 1 : 0,
          now,
          now,
          bestRow.id
        );

      const keepActive = primaryLease !== undefined;
      this.db
        .prepare(
          `UPDATE workers
           SET status = 'busy',
               active_task_id = CASE WHEN ? THEN active_task_id ELSE ? END,
               active_lease_token = CASE WHEN ? THEN active_lease_token ELSE ? END,
               last_heartbeat_at = ?
           WHERE id = ?`
        )
        .run(
          keepActive ? 1 : 0,
          bestRow.id,
          keepActive ? 1 : 0,
          leaseToken,
          now,
          workerId
        );

      const updatedJob = this.recomputeJob(bestRow.job_id, now);
      const updatedTask = mapTaskRow(
        this.readTaskRow(bestRow.id)!,
        this.assetsDir,
        true
      );
      const updatedWorker = mapWorkerRow(this.readWorkerRow(workerId)!);

      events.push({
        type: 'task.leased',
        timestamp: now,
        data: {
          taskId: updatedTask.id,
          jobId: updatedTask.jobId,
          workerId,
          leaseExpiresAt,
          ...(updatedTask.selectedVariantId !== undefined
            ? { selectedVariantId: updatedTask.selectedVariantId }
            : {})
        }
      });
      events.push({ type: 'worker.updated', timestamp: now, data: updatedWorker });
      if (updatedJob) {
        events.push({ type: 'job.updated', timestamp: now, data: updatedJob });
      }

      return {
        task: updatedTask,
        leaseToken,
        leaseExpiresAt,
        heartbeatIntervalMs: heartbeatIntervalFor(leaseDurationMs)
      };
    });

    for (const [heldTaskId, heldAt] of stagedHoldStarts) {
      if (!this.taskHoldStartMs.has(heldTaskId)) {
        this.taskHoldStartMs.set(heldTaskId, heldAt);
      }
    }
    if (claimedTaskId !== undefined) {
      this.taskHoldStartMs.delete(claimedTaskId);
    }

    this.emitAll(events);
    return grant;
  }

  saveCheckpoint(
    taskId: string,
    sub: TaskCheckpointSubmission
  ): { task: TaskRecord; checkpoint: TaskCheckpoint; leaseExpiresAt: number } | null {
    if (
      !Number.isSafeInteger(sub.seq) ||
      sub.seq < 1 ||
      sub.seq >= Number.MAX_SAFE_INTEGER
    ) {
      return null;
    }

    const now = Date.now();
    const events: GridEvent[] = [];

    const outcome = this.runInTransaction(() => {
      const leased = this.readLeasedTaskByToken(sub.workerId, sub.leaseToken, now);
      if (!leased || leased.id !== taskId) {
        return null;
      }

      if (leased.checkpoint_json !== null) {
        const existing = JSON.parse(leased.checkpoint_json) as TaskCheckpoint;
        if (sub.seq <= existing.seq) {
          return null;
        }
      }

      const progress = clampProgress(sub.progress);
      const checkpoint: TaskCheckpoint = {
        taskId: leased.id,
        jobId: leased.job_id,
        seq: sub.seq,
        progress,
        state: sub.state,
        ...(sub.unitsDone !== undefined ? { unitsDone: sub.unitsDone } : {}),
        ...(sub.unitsTotal !== undefined ? { unitsTotal: sub.unitsTotal } : {}),
        ...(sub.stage !== undefined ? { stage: sub.stage } : {}),
        ...(sub.message !== undefined ? { message: sub.message } : {}),
        savedAt: now,
        workerId: sub.workerId
      };

      const hasGoalFields =
        sub.unitsDone !== undefined ||
        sub.unitsTotal !== undefined ||
        sub.stage !== undefined ||
        sub.message !== undefined;
      let nextGoalJson = leased.goal_json;
      if (hasGoalFields) {
        const existingGoal =
          leased.goal_json !== null
            ? (JSON.parse(leased.goal_json) as TaskGoalTelemetry)
            : undefined;
        const nextGoal: TaskGoalTelemetry = {
          ...(existingGoal ?? { progress }),
          progress,
          ...(sub.unitsDone !== undefined ? { unitsDone: sub.unitsDone } : {}),
          ...(sub.unitsTotal !== undefined ? { unitsTotal: sub.unitsTotal } : {}),
          ...(sub.stage !== undefined ? { stage: sub.stage } : {}),
          ...(sub.message !== undefined ? { message: sub.message } : {})
        };
        nextGoalJson = JSON.stringify(nextGoal);
      }

      const leaseExpiresAt = now + this.leaseDurationFor(leased.timeout_ms);
      const nextMessage =
        sub.message !== undefined ? sub.message : leased.progress_message;
      const stateJson =
        sub.state === undefined ? 'null' : JSON.stringify(sub.state);
      const storedStateJson =
        this.assetsDir !== undefined &&
        Buffer.byteLength(stateJson, 'utf8') > this.resultCasSpillThresholdBytes
          ? spillJsonToCasSync(
              this.assetsDir,
              stateJson,
              this.resultCasSpillThresholdBytes
            )
          : stateJson;
      const storedCheckpoint: TaskCheckpoint =
        storedStateJson !== stateJson
          ? {
              ...checkpoint,
              state: JSON.parse(storedStateJson) as CasRefPointer
            }
          : checkpoint;

      this.db
        .prepare(
          `UPDATE tasks
           SET checkpoint_json = ?,
               goal_json = ?,
               progress = ?,
               progress_message = ?,
               lease_expires_at = ?,
               updated_at = ?
           WHERE id = ?`
        )
        .run(
          JSON.stringify(storedCheckpoint),
          nextGoalJson,
          progress,
          nextMessage,
          leaseExpiresAt,
          now,
          leased.id
        );

      const workerRow = this.readWorkerRow(sub.workerId);
      if (workerRow) {
        const keepActive =
          workerRow.active_task_id !== null &&
          workerRow.active_lease_token !== null &&
          this.readLeasedTaskByToken(sub.workerId, workerRow.active_lease_token, now)?.id ===
            workerRow.active_task_id;
        const activeTaskId = keepActive ? workerRow.active_task_id : leased.id;
        const activeLeaseToken = keepActive ? workerRow.active_lease_token : sub.leaseToken;
        this.db
          .prepare(
            `UPDATE workers
             SET status = CASE WHEN status = 'draining' THEN 'draining' ELSE 'busy' END,
                 active_task_id = ?,
                 active_lease_token = ?,
                 last_heartbeat_at = ?
             WHERE id = ?`
          )
          .run(activeTaskId, activeLeaseToken, now, sub.workerId);
        const updatedWorkerRow = this.readWorkerRow(sub.workerId)!;
        if (updatedWorkerRow.status !== workerRow.status) {
          events.push({
            type: 'worker.updated',
            timestamp: now,
            data: mapWorkerRow(updatedWorkerRow)
          });
        }
      }

      const updatedTask = mapTaskRow(
        this.readTaskRow(leased.id)!,
        this.assetsDir,
        true
      );
      events.push({
        type: 'task.checkpointed',
        timestamp: now,
        data: {
          taskId: leased.id,
          jobId: leased.job_id,
          workerId: sub.workerId,
          seq: checkpoint.seq,
          progress: checkpoint.progress,
          ...(checkpoint.unitsDone !== undefined
            ? { unitsDone: checkpoint.unitsDone }
            : {}),
          ...(checkpoint.unitsTotal !== undefined
            ? { unitsTotal: checkpoint.unitsTotal }
            : {}),
          ...(checkpoint.stage !== undefined ? { stage: checkpoint.stage } : {})
        }
      });

      return { task: updatedTask, checkpoint, leaseExpiresAt };
    });

    this.emitAll(events);
    return outcome;
  }

  completeTask(sub: TaskResultSubmission): TaskRecord | null {
    return this.completeTaskWithEvents(sub)?.task ?? null;
  }

  completeTaskWithEvents(
    sub: TaskResultSubmission
  ): { task: TaskRecord; events: GridEvent[] } | null {
    const now = Date.now();
    const events: GridEvent[] = [];

    const task = this.runInTransaction(() => {
      const leased = this.readLeasedTaskByToken(sub.workerId, sub.leaseToken, now);
      if (!leased || (sub.taskId !== undefined && sub.taskId !== leased.id)) {
        return null;
      }

      const durationMs =
        sub.durationMs ??
        (leased.started_at !== null ? Math.max(0, now - leased.started_at) : null);
      const rawResultJson =
        sub.result === undefined ? null : JSON.stringify(sub.result);
      const resultJson =
        rawResultJson === null
          ? null
          : spillJsonToCasSync(
              this.assetsDir,
              rawResultJson,
              this.resultCasSpillThresholdBytes
            );

      this.db
        .prepare(
          `UPDATE tasks
           SET status = 'completed',
               lease_token = NULL,
               lease_expires_at = NULL,
               progress = 1,
               result_json = ?,
               error = NULL,
               updated_at = ?,
               finished_at = ?,
               duration_ms = ?
           WHERE id = ?`
        )
        .run(resultJson, now, now, durationMs, leased.id);

      const workerRow = this.readWorkerRow(sub.workerId);
      this.recordExecution({
        task: leased,
        workerRow,
        workerId: sub.workerId,
        status: 'completed',
        startedAt: leased.started_at ?? now,
        finishedAt: now,
        durationMs: sanitizeDurationMs(durationMs),
        error: null
      });
      const hasRealDuration =
        sub.durationMs !== undefined ||
        (leased.started_at !== null && now > leased.started_at);
      if (hasRealDuration) {
        const leasedPayload = JSON.parse(leased.payload_json) as Record<string, unknown>;
        const profile = taskProfileKey({
          executor: leased.executor,
          ...(leased.entrypoint !== null ? { entrypoint: leased.entrypoint } : {}),
          payload: leasedPayload
        });
        this.updateThroughputStatOnComplete(
          sub.workerId,
          leased.executor,
          profile,
          sanitizeDurationMs(durationMs),
          now
        );
      }
      this.taskHoldStartMs.delete(leased.id);

      if (workerRow) {
        const clearsActive = workerRow.active_lease_token === sub.leaseToken;
        const preserveDraining = workerRow.status === 'draining';
        if (clearsActive) {
          const remaining = this.findAnyLeasedTask(sub.workerId, now);
          if (remaining && remaining.lease_token !== null) {
            this.db
              .prepare(
                `UPDATE workers
                 SET status = ?,
                     active_task_id = ?,
                     active_lease_token = ?,
                     completed_tasks = completed_tasks + 1,
                     last_heartbeat_at = ?
                 WHERE id = ?`
              )
              .run(
                preserveDraining ? 'draining' : 'busy',
                remaining.id,
                remaining.lease_token,
                now,
                sub.workerId
              );
          } else {
            this.db
              .prepare(
                `UPDATE workers
                 SET status = ?,
                     active_task_id = NULL,
                     active_lease_token = NULL,
                     completed_tasks = completed_tasks + 1,
                     last_heartbeat_at = ?
                 WHERE id = ?`
              )
              .run(preserveDraining ? 'draining' : 'online', now, sub.workerId);
          }
        } else {
          const primaryLive =
            workerRow.active_task_id !== null &&
            workerRow.active_lease_token !== null &&
            this.readLeasedTaskByToken(sub.workerId, workerRow.active_lease_token, now)?.id ===
              workerRow.active_task_id;
          const remaining = primaryLive ? undefined : this.findAnyLeasedTask(sub.workerId, now);
          const nextStatus: WorkerStatus = preserveDraining
            ? 'draining'
            : primaryLive || (remaining && remaining.lease_token !== null)
              ? 'busy'
              : 'online';
          const nextActiveTaskId = primaryLive
            ? workerRow.active_task_id
            : remaining?.lease_token
              ? remaining.id
              : null;
          const nextActiveLeaseToken = primaryLive
            ? workerRow.active_lease_token
            : remaining?.lease_token ?? null;
          this.db
            .prepare(
              `UPDATE workers
               SET status = ?,
                   active_task_id = ?,
                   active_lease_token = ?,
                   completed_tasks = completed_tasks + 1,
                   last_heartbeat_at = ?
               WHERE id = ?`
            )
            .run(nextStatus, nextActiveTaskId, nextActiveLeaseToken, now, sub.workerId);
        }
        events.push({
          type: 'worker.updated',
          timestamp: now,
          data: mapWorkerRow(this.readWorkerRow(sub.workerId)!)
        });
      }

      const updatedTask = mapTaskRow(
        this.readTaskRow(leased.id)!,
        this.assetsDir,
        true
      );

      events.push({
        type: 'task.completed',
        timestamp: now,
        data: {
          taskId: updatedTask.id,
          jobId: updatedTask.jobId,
          workerId: sub.workerId,
          ...(durationMs !== null ? { durationMs } : {})
        }
      });
      this.recomputeJobAndEmit(leased.job_id, now, events);

      return updatedTask;
    });

    if (!task) {
      return null;
    }
    this.emitAll(events);
    return { task, events };
  }

  failTask(sub: TaskFailureSubmission): TaskRecord | null {
    return this.failTaskWithEvents(sub)?.task ?? null;
  }

  failTaskWithEvents(
    sub: TaskFailureSubmission
  ): { task: TaskRecord; events: GridEvent[] } | null {
    const now = Date.now();
    const events: GridEvent[] = [];

    const task = this.runInTransaction(() => {
      const leased = this.readLeasedTaskByToken(sub.workerId, sub.leaseToken, now);
      if (!leased || (sub.taskId !== undefined && sub.taskId !== leased.id)) {
        return null;
      }

      const durationMs =
        sub.durationMs ??
        (leased.started_at !== null ? Math.max(0, now - leased.started_at) : null);
      const requeue = sub.retryable !== false && leased.attempts < leased.max_attempts;

      if (requeue) {
        const requeueProgress = checkpointProgressOrZero(leased.checkpoint_json);
        this.db
          .prepare(
            `UPDATE tasks
             SET status = 'pending',
                 executor = COALESCE(base_executor, executor),
                 entrypoint = CASE WHEN base_executor IS NOT NULL THEN base_entrypoint ELSE entrypoint END,
                 payload_json = COALESCE(base_payload_json, payload_json),
                 assets_json = CASE WHEN base_executor IS NOT NULL THEN COALESCE(base_assets_json, assets_json) ELSE assets_json END,
                 selected_variant_id = NULL,
                 worker_id = NULL,
                 lease_token = NULL,
                 lease_expires_at = NULL,
                 progress = ?,
                 progress_message = CASE WHEN checkpoint_json IS NOT NULL THEN progress_message ELSE NULL END,
                 goal_json = CASE WHEN checkpoint_json IS NOT NULL THEN goal_json ELSE NULL END,
                 error = ?,
                 updated_at = ?,
                 finished_at = NULL,
                 duration_ms = NULL
             WHERE id = ?`
          )
          .run(requeueProgress, sub.error, now, leased.id);
      } else {
        this.db
          .prepare(
            `UPDATE tasks
             SET status = 'failed',
                 lease_token = NULL,
                 lease_expires_at = NULL,
                 error = ?,
                 updated_at = ?,
                 finished_at = ?,
                 duration_ms = ?
             WHERE id = ?`
          )
          .run(sub.error, now, now, durationMs, leased.id);
      }

      const workerRow = this.readWorkerRow(sub.workerId);
      this.recordExecution({
        task: leased,
        workerRow,
        workerId: sub.workerId,
        status: 'failed',
        startedAt: leased.started_at ?? now,
        finishedAt: now,
        durationMs: sanitizeDurationMs(durationMs),
        error: sub.error
      });
      const leasedPayload = JSON.parse(leased.payload_json) as Record<string, unknown>;
      const profile = taskProfileKey({
        executor: leased.executor,
        ...(leased.entrypoint !== null ? { entrypoint: leased.entrypoint } : {}),
        payload: leasedPayload
      });
      this.updateThroughputStatOnFail(sub.workerId, leased.executor, profile, now);
      this.taskHoldStartMs.delete(leased.id);

      if (workerRow) {
        const clearsActive = workerRow.active_lease_token === sub.leaseToken;
        const preserveDraining = workerRow.status === 'draining';
        if (clearsActive) {
          const remaining = this.findAnyLeasedTask(sub.workerId, now);
          if (remaining && remaining.lease_token !== null) {
            this.db
              .prepare(
                `UPDATE workers
                 SET status = ?,
                     active_task_id = ?,
                     active_lease_token = ?,
                     failed_tasks = failed_tasks + 1,
                     last_heartbeat_at = ?
                 WHERE id = ?`
              )
              .run(
                preserveDraining ? 'draining' : 'busy',
                remaining.id,
                remaining.lease_token,
                now,
                sub.workerId
              );
          } else {
            this.db
              .prepare(
                `UPDATE workers
                 SET status = ?,
                     active_task_id = NULL,
                     active_lease_token = NULL,
                     failed_tasks = failed_tasks + 1,
                     last_heartbeat_at = ?
                 WHERE id = ?`
              )
              .run(preserveDraining ? 'draining' : 'online', now, sub.workerId);
          }
        } else {
          const primaryLive =
            workerRow.active_task_id !== null &&
            workerRow.active_lease_token !== null &&
            this.readLeasedTaskByToken(sub.workerId, workerRow.active_lease_token, now)?.id ===
              workerRow.active_task_id;
          const remaining = primaryLive ? undefined : this.findAnyLeasedTask(sub.workerId, now);
          const nextStatus: WorkerStatus = preserveDraining
            ? 'draining'
            : primaryLive || (remaining && remaining.lease_token !== null)
              ? 'busy'
              : 'online';
          const nextActiveTaskId = primaryLive
            ? workerRow.active_task_id
            : remaining?.lease_token
              ? remaining.id
              : null;
          const nextActiveLeaseToken = primaryLive
            ? workerRow.active_lease_token
            : remaining?.lease_token ?? null;
          this.db
            .prepare(
              `UPDATE workers
               SET status = ?,
                   active_task_id = ?,
                   active_lease_token = ?,
                   failed_tasks = failed_tasks + 1,
                   last_heartbeat_at = ?
               WHERE id = ?`
            )
            .run(nextStatus, nextActiveTaskId, nextActiveLeaseToken, now, sub.workerId);
        }
        events.push({
          type: 'worker.updated',
          timestamp: now,
          data: mapWorkerRow(this.readWorkerRow(sub.workerId)!)
        });
      }

      const updatedTask = mapTaskRow(
        this.readTaskRow(leased.id)!,
        this.assetsDir,
        true
      );

      events.push({
        type: 'task.failed',
        timestamp: now,
        data: {
          taskId: updatedTask.id,
          jobId: updatedTask.jobId,
          workerId: sub.workerId,
          error: sub.error,
          requeued: requeue
        }
      });
      if (requeue) {
        events.push({
          type: 'task.requeued',
          timestamp: now,
          data: {
            taskId: updatedTask.id,
            jobId: updatedTask.jobId,
            reason: sub.error
          }
        });
      }
      this.recomputeJobAndEmit(leased.job_id, now, events);

      return updatedTask;
    });

    if (!task) {
      return null;
    }
    this.emitAll(events);
    return { task, events };
  }

  reapExpired(): {
    expiredTasks: string[];
    offlineWorkers: string[];
    prunedWorkers: string[];
  } {
    const { expiredTasks, offlineWorkers, prunedWorkers } =
      this.reapExpiredWithEvents();
    return { expiredTasks, offlineWorkers, prunedWorkers };
  }

  reapExpiredWithEvents(): {
    expiredTasks: string[];
    offlineWorkers: string[];
    prunedWorkers: string[];
    events: GridEvent[];
  } {
    const now = Date.now();
    const inStartupGrace = now < this.startupGraceUntilMs;
    const events: GridEvent[] = [];

    const outcome = this.runInTransaction(() => {
      const expiredRows = inStartupGrace
        ? []
        : (this.db
            .prepare(
              `SELECT * FROM tasks
               WHERE status = 'leased'
                 AND (
                   (lease_expires_at IS NOT NULL AND lease_expires_at < ?)
                   OR (started_at IS NOT NULL AND timeout_ms IS NOT NULL AND started_at + timeout_ms < ?)
                 )`
            )
            .all(now, now) as unknown as TaskRow[]);

      const expiredTasks: string[] = [];
      const affectedJobs = new Set<string>();
      const releasedWorkers = new Set<string>();

      for (const task of expiredRows) {
        expiredTasks.push(task.id);
        affectedJobs.add(task.job_id);

        const taskTimedOut =
          task.started_at !== null &&
          task.timeout_ms !== null &&
          task.started_at + task.timeout_ms < now;
        const requeue = task.attempts < task.max_attempts;
        const execWorkerId = task.worker_id ?? 'unknown';
        const execWorkerRow =
          task.worker_id !== null ? this.readWorkerRow(task.worker_id) : undefined;
        const execError = taskTimedOut
          ? requeue
            ? 'Task timeout exceeded'
            : 'Task timeout exceeded after maximum attempts'
          : requeue
            ? 'Lease expired'
            : 'Lease expired after maximum attempts';
        const requeueReason = taskTimedOut ? 'task_timeout' : 'lease_expired';
        const execDurationMs =
          task.started_at !== null ? Math.max(0, now - task.started_at) : 0;

        this.recordExecution({
          task,
          workerRow: execWorkerRow,
          workerId: execWorkerId,
          status: 'expired',
          startedAt: task.started_at ?? now,
          finishedAt: now,
          durationMs: execDurationMs,
          error: execError
        });

        if (requeue) {
          const requeueProgress = checkpointProgressOrZero(task.checkpoint_json);
          this.db
            .prepare(
              `UPDATE tasks
               SET status = 'pending',
                   executor = COALESCE(base_executor, executor),
                   entrypoint = CASE WHEN base_executor IS NOT NULL THEN base_entrypoint ELSE entrypoint END,
                   payload_json = COALESCE(base_payload_json, payload_json),
                   assets_json = CASE WHEN base_executor IS NOT NULL THEN COALESCE(base_assets_json, assets_json) ELSE assets_json END,
                   selected_variant_id = NULL,
                   worker_id = NULL,
                   lease_token = NULL,
                   lease_expires_at = NULL,
                   progress = ?,
                   progress_message = CASE WHEN checkpoint_json IS NOT NULL THEN progress_message ELSE NULL END,
                   goal_json = CASE WHEN checkpoint_json IS NOT NULL THEN goal_json ELSE NULL END,
                   duration_ms = NULL,
                   error = ?,
                   updated_at = ?,
                   finished_at = NULL
               WHERE id = ?`
            )
            .run(requeueProgress, execError, now, task.id);
          events.push({
            type: 'task.requeued',
            timestamp: now,
            data: {
              taskId: task.id,
              jobId: task.job_id,
              reason: requeueReason
            }
          });
        } else {
          this.db
            .prepare(
              `UPDATE tasks
               SET status = 'failed',
                   lease_token = NULL,
                   lease_expires_at = NULL,
                   error = ?,
                   updated_at = ?,
                   finished_at = ?,
                   duration_ms = ?
               WHERE id = ?`
            )
            .run(execError, now, now, execDurationMs, task.id);
          events.push({
            type: 'task.failed',
            timestamp: now,
            data: {
              taskId: task.id,
              jobId: task.job_id,
              ...(task.worker_id !== null ? { workerId: task.worker_id } : {}),
              error: execError,
              requeued: false
            }
          });
        }

        if (task.worker_id !== null && task.lease_token !== null) {
          const remaining = this.findAnyLeasedTask(task.worker_id, now);
          const cleared = remaining && remaining.lease_token !== null
            ? this.db
                .prepare(
                  `UPDATE workers
                   SET status = CASE
                         WHEN status IN ('offline', 'draining') THEN status
                         ELSE 'busy'
                       END,
                       active_task_id = ?,
                       active_lease_token = ?,
                       failed_tasks = failed_tasks + ?
                   WHERE id = ? AND active_lease_token = ?`
                )
                .run(
                  remaining.id,
                  remaining.lease_token,
                  requeue ? 0 : 1,
                  task.worker_id,
                  task.lease_token
                )
            : this.db
                .prepare(
                  `UPDATE workers
                   SET status = CASE
                         WHEN status IN ('offline', 'draining') THEN status
                         ELSE 'online'
                       END,
                       active_task_id = NULL,
                       active_lease_token = NULL,
                       failed_tasks = failed_tasks + ?
                   WHERE id = ? AND active_lease_token = ?`
                )
                .run(requeue ? 0 : 1, task.worker_id, task.lease_token);
          if (Number(cleared.changes) > 0) {
            releasedWorkers.add(task.worker_id);
          } else if (!requeue) {
            const failedUpdated = this.db
              .prepare(
                `UPDATE workers SET failed_tasks = failed_tasks + 1 WHERE id = ?`
              )
              .run(task.worker_id);
            if (Number(failedUpdated.changes) > 0) {
              releasedWorkers.add(task.worker_id);
            }
          }
        }
      }

      const offlineCutoff = now - this.workerOfflineMs;
      const staleWorkers = inStartupGrace
        ? []
        : (this.db
            .prepare(
              `SELECT * FROM workers
               WHERE status IN ('online', 'busy', 'draining', 'reconnecting')
                 AND last_heartbeat_at < ?`
            )
            .all(offlineCutoff) as unknown as WorkerRow[]);

      const offlineWorkers: string[] = [];
      for (const stale of staleWorkers) {
        offlineWorkers.push(stale.id);
        const failedCount = this.releaseWorkerLeasedTasks(
          stale,
          stale.id,
          now,
          'worker_offline',
          'Worker went offline',
          'Worker went offline after maximum attempts',
          events,
          affectedJobs
        );
        this.db
          .prepare(
            `UPDATE workers
             SET status = 'offline',
                 active_task_id = NULL,
                 active_lease_token = NULL,
                 failed_tasks = failed_tasks + ?
             WHERE id = ?`
          )
          .run(failedCount, stale.id);
        events.push({
          type: 'worker.offline',
          timestamp: now,
          data: { workerId: stale.id }
        });
      }

      const maxTelRow = this.db
        .prepare(`SELECT id FROM worker_telemetry ORDER BY id DESC LIMIT 1 OFFSET ?`)
        .get(MAX_GLOBAL_WORKER_TELEMETRY_ROWS) as { id: number } | undefined;
      if (maxTelRow) {
        this.db
          .prepare(`DELETE FROM worker_telemetry WHERE id <= ?`)
          .run(maxTelRow.id);
      }

      const maxExecRow = this.db
        .prepare(`SELECT id FROM task_executions ORDER BY id DESC LIMIT 1 OFFSET ?`)
        .get(MAX_GLOBAL_TASK_EXECUTION_ROWS) as { id: number } | undefined;
      if (maxExecRow) {
        this.db
          .prepare(`DELETE FROM task_executions WHERE id <= ?`)
          .run(maxExecRow.id);
      }

      const overCapWorkers = this.db
        .prepare(
          `SELECT worker_id
           FROM worker_throughput_stats
           GROUP BY worker_id
           HAVING COUNT(*) > ?`
        )
        .all(MAX_WORKER_THROUGHPUT_STATS_PER_WORKER) as unknown as Array<{
        worker_id: string;
      }>;
      if (overCapWorkers.length > 0) {
        const pruneStatsStmt = this.db.prepare(
          `DELETE FROM worker_throughput_stats
           WHERE worker_id = ?
             AND rowid NOT IN (
               SELECT rowid FROM worker_throughput_stats
               WHERE worker_id = ?
               ORDER BY updated_at DESC, rowid DESC
               LIMIT ?
             )`
        );
        for (const w of overCapWorkers) {
          pruneStatsStmt.run(
            w.worker_id,
            w.worker_id,
            MAX_WORKER_THROUGHPUT_STATS_PER_WORKER
          );
        }
      }

      const staleHoldIds: string[] = [];
      if (this.taskHoldStartMs.size > 0) {
        const heldIds = Array.from(this.taskHoldStartMs.keys());
        const stillPendingIds = new Set<string>();
        const CHUNK_SIZE = 500;
        for (let i = 0; i < heldIds.length; i += CHUNK_SIZE) {
          const chunk = heldIds.slice(i, i + CHUNK_SIZE);
          const placeholders = chunk.map(() => '?').join(', ');
          const pendingRows = this.db
            .prepare(
              `SELECT id FROM tasks WHERE status = 'pending' AND id IN (${placeholders})`
            )
            .all(...chunk) as unknown as Array<{ id: string }>;
          for (const pr of pendingRows) {
            stillPendingIds.add(pr.id);
          }
        }
        for (const id of heldIds) {
          if (!stillPendingIds.has(id)) {
            staleHoldIds.push(id);
          }
        }
      }

      const offlineSet = new Set(offlineWorkers);
      for (const workerId of releasedWorkers) {
        if (!offlineSet.has(workerId)) {
          const row = this.readWorkerRow(workerId);
          if (row) {
            events.push({
              type: 'worker.updated',
              timestamp: now,
              data: mapWorkerRow(row)
            });
          }
        }
      }

      for (const jobId of affectedJobs) {
        this.recomputeJobAndEmit(jobId, now, events);
      }

      return { expiredTasks, offlineWorkers, staleHoldIds };
    });

    const prunedWorkers =
      Number.isFinite(this.staleOfflineWorkerRetentionMs) &&
      this.staleOfflineWorkerRetentionMs >= 0
        ? this.deleteOfflineWorkersOlderThan(
            now - this.staleOfflineWorkerRetentionMs
          )
        : [];

    for (const id of outcome.staleHoldIds) {
      this.taskHoldStartMs.delete(id);
    }

    this.emitAll(events);
    return {
      expiredTasks: outcome.expiredTasks,
      offlineWorkers: outcome.offlineWorkers,
      prunedWorkers,
      events
    };
  }

  getSnapshot(): ClusterSnapshot {
    const now = Date.now();
    const workerCounts = this.db
      .prepare(
        `SELECT
           COALESCE(SUM(CASE WHEN status = 'online' THEN 1 ELSE 0 END), 0) AS online_workers,
           COALESCE(SUM(CASE WHEN status = 'busy' THEN 1 ELSE 0 END), 0) AS busy_workers
         FROM workers`
      )
      .get() as unknown as { online_workers: number; busy_workers: number };

    const jobCounts = this.db
      .prepare(
        `SELECT
           COUNT(*) AS total_jobs,
           COALESCE(SUM(CASE WHEN status IN ('pending', 'running') THEN 1 ELSE 0 END), 0) AS active_jobs
         FROM jobs`
      )
      .get() as unknown as { total_jobs: number; active_jobs: number };

    const taskCounts = this.db
      .prepare(
        `SELECT
           COALESCE(SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END), 0) AS pending_tasks,
           COALESCE(SUM(CASE WHEN status = 'leased' THEN 1 ELSE 0 END), 0) AS leased_tasks,
           COALESCE(SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END), 0) AS completed_tasks,
           COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) AS failed_tasks,
           COALESCE(SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END), 0) AS cancelled_tasks
         FROM tasks`
      )
      .get() as unknown as TaskCountsRow;

    const stats: ClusterStats = {
      onlineWorkers: workerCounts.online_workers,
      busyWorkers: workerCounts.busy_workers,
      totalJobs: jobCounts.total_jobs,
      activeJobs: jobCounts.active_jobs,
      pendingTasks: taskCounts.pending_tasks,
      leasedTasks: taskCounts.leased_tasks,
      completedTasks: taskCounts.completed_tasks,
      failedTasks: taskCounts.failed_tasks,
      cancelledTasks: taskCounts.cancelled_tasks
    };

    const recentRows = this.db
      .prepare(
        `SELECT
           id, job_id, task_key, seq, executor, entrypoint,
           CASE WHEN length(CAST(payload_json AS BLOB)) <= ? THEN payload_json ELSE '{}' END AS payload_json,
           assets_json, requirements_json, scheduling_json, variants_json, selected_variant_id,
           status, priority, attempts, max_attempts, timeout_ms,
           worker_id, lease_token, lease_expires_at, progress, progress_message,
           CASE WHEN checkpoint_json IS NULL OR length(CAST(checkpoint_json AS BLOB)) <= ? THEN checkpoint_json ELSE NULL END AS checkpoint_json,
           goal_json, resumed_from_checkpoint,
           CASE WHEN result_json IS NULL OR length(CAST(result_json AS BLOB)) <= ? THEN result_json ELSE NULL END AS result_json,
           error, created_at, updated_at, started_at, finished_at, duration_ms
         FROM tasks
         ORDER BY updated_at DESC, rowid DESC
         LIMIT ?`
      )
      .all(
        MAX_SNAPSHOT_BLOB_BYTES,
        MAX_SNAPSHOT_BLOB_BYTES,
        MAX_SNAPSHOT_BLOB_BYTES,
        this.recentTasksLimit
      ) as unknown as TaskRow[];

    const workerRows = this.db
      .prepare(
        `SELECT * FROM workers
         ORDER BY
           CASE status WHEN 'busy' THEN 0 WHEN 'online' THEN 1 WHEN 'draining' THEN 2 ELSE 3 END,
           last_heartbeat_at DESC,
           id ASC
         LIMIT ?`
      )
      .all(MAX_SNAPSHOT_WORKERS) as unknown as WorkerRow[];

    const jobRows = this.db
      .prepare(
        `SELECT * FROM jobs
         ORDER BY created_at DESC, rowid DESC
         LIMIT ?`
      )
      .all(MAX_SNAPSHOT_JOBS) as unknown as JobRow[];

    return {
      timestamp: now,
      stats,
      workers: workerRows.map(mapWorkerRow),
      jobs: jobRows.map(mapJobRow),
      recentTasks: recentRows.map((row) => mapTaskRow(row, this.assetsDir, false))
    };
  }

  /**
   * Computes historical observability metrics from the append-only
   * `task_executions` ledger.
   *
   * - `totalComputeMs` sums `durationMs` across all matching attempts (completed,
   *   failed, and expired).
   * - Latency stats (`avgMs`, `p50Ms`, `p95Ms`, `minMs`, `maxMs`, `avgDurationMs`)
   *   are computed over completed attempts (0 when there are no completed attempts).
   * - `shareOfWorkPct` and timeline `byWorker` measure each device's share and
   *   count of completed attempts.
   * - `recent` returns matching executions ordered newest first.
   */
  getMetrics(opts: MetricsQueryOptions = {}): MetricsSnapshot {
    const generatedAt = Date.now();
    const since =
      opts.since !== undefined && Number.isFinite(opts.since)
        ? opts.since
        : undefined;
    const until =
      opts.until !== undefined && Number.isFinite(opts.until)
        ? opts.until
        : undefined;
    const workerId =
      opts.workerId !== undefined && opts.workerId.trim().length > 0
        ? opts.workerId.trim()
        : undefined;
    const jobId =
      opts.jobId !== undefined && opts.jobId.trim().length > 0
        ? opts.jobId.trim()
        : undefined;
    const limit =
      opts.limit !== undefined && Number.isFinite(opts.limit)
        ? Math.min(MAX_METRICS_LIMIT, Math.max(0, Math.floor(opts.limit)))
        : DEFAULT_METRICS_LIMIT;

    const clauses: string[] = [];
    const params: Array<string | number> = [];
    if (since !== undefined) {
      clauses.push('finished_at >= ?');
      params.push(since);
    }
    if (until !== undefined) {
      clauses.push('finished_at <= ?');
      params.push(until);
    }
    if (workerId !== undefined) {
      clauses.push('worker_id = ?');
      params.push(workerId);
    }
    if (jobId !== undefined) {
      clauses.push('job_id = ?');
      params.push(jobId);
    }

    const whereSql = clauses.length > 0 ? `WHERE ${clauses.join(' AND ')}` : '';

    let rawSpanMs = 0;
    if (since !== undefined && until !== undefined && until > since) {
      rawSpanMs = until - since;
    } else if (since !== undefined) {
      rawSpanMs = Math.max(0, (until ?? generatedAt) - since);
    } else if (opts.bucketMs === undefined || !Number.isFinite(opts.bucketMs) || opts.bucketMs <= 0) {
      const bounds = this.db
        .prepare(
          `SELECT MIN(started_at) AS min_started, MAX(finished_at) AS max_finished
           FROM task_executions
           ${whereSql}`
        )
        .get(...params) as unknown as {
          min_started: number | null;
          max_finished: number | null;
        };
      if (bounds.min_started !== null && bounds.max_finished !== null) {
        rawSpanMs = Math.max(0, bounds.max_finished - bounds.min_started);
      }
    }

    const bucketMs =
      opts.bucketMs !== undefined && Number.isFinite(opts.bucketMs) && opts.bucketMs > 0
        ? Math.max(1, Math.floor(opts.bucketMs))
        : chooseBucketMs(rawSpanMs);

    const execStmt = this.db.prepare(
      `SELECT * FROM task_executions
       ${whereSql}
       ORDER BY finished_at DESC, id DESC`
    );

    let totalExecutions = 0;
    let totalCompleted = 0;
    let totalFailed = 0;
    let totalExpired = 0;
    let totalComputeMs = 0;
    const allCompletedDurations: number[] = [];
    const recent: ExecutionRecord[] = [];

    let minStarted = Infinity;
    let maxFinished = -Infinity;

    interface DeviceAcc {
      workerId: string;
      workerName: string;
      platform: string;
      gpuRenderer: string;
      completed: number;
      failed: number;
      expired: number;
      totalComputeMs: number;
      completedDurations: number[];
      firstSeenAt: number;
      lastActiveAt: number;
    }

    interface ExecutorAcc {
      executor: ExecutorKind;
      completed: number;
      failed: number;
      expired: number;
      totalComputeMs: number;
      completedDurations: number[];
    }

    interface BucketAcc {
      bucketStart: number;
      bucketEnd: number;
      completed: number;
      failed: number;
      expired: number;
      completedDurationSum: number;
      totalComputeMs: number;
      byWorker: Record<string, number>;
    }

    const byDevice = new Map<string, DeviceAcc>();
    const byExecutor = new Map<ExecutorKind, ExecutorAcc>();
    const byBucket = new Map<number, BucketAcc>();

    for (const row of execStmt.iterate(...params) as IterableIterator<ExecutionRow>) {
      totalExecutions += 1;
      if (recent.length < limit) {
        recent.push(mapExecutionRow(row));
      }

      if (row.started_at < minStarted) {
        minStarted = row.started_at;
      }
      if (row.finished_at > maxFinished) {
        maxFinished = row.finished_at;
      }
      totalComputeMs += row.duration_ms;

      // Rows arrive newest first, so the first row seen for a worker carries
      // its latest recorded name, platform, and GPU renderer metadata.
      let dev = byDevice.get(row.worker_id);
      if (!dev) {
        dev = {
          workerId: row.worker_id,
          workerName: row.worker_name,
          platform: row.platform,
          gpuRenderer: row.gpu_renderer,
          completed: 0,
          failed: 0,
          expired: 0,
          totalComputeMs: 0,
          completedDurations: [],
          firstSeenAt: row.started_at,
          lastActiveAt: row.finished_at
        };
        byDevice.set(row.worker_id, dev);
      } else {
        if (row.started_at < dev.firstSeenAt) {
          dev.firstSeenAt = row.started_at;
        }
        if (row.finished_at > dev.lastActiveAt) {
          dev.lastActiveAt = row.finished_at;
        }
      }
      dev.totalComputeMs += row.duration_ms;

      let exec = byExecutor.get(row.executor);
      if (!exec) {
        exec = {
          executor: row.executor,
          completed: 0,
          failed: 0,
          expired: 0,
          totalComputeMs: 0,
          completedDurations: []
        };
        byExecutor.set(row.executor, exec);
      }
      exec.totalComputeMs += row.duration_ms;

      const bucketStart = Math.floor(row.finished_at / bucketMs) * bucketMs;
      let bucket = byBucket.get(bucketStart);
      if (!bucket) {
        bucket = {
          bucketStart,
          bucketEnd: bucketStart + bucketMs,
          completed: 0,
          failed: 0,
          expired: 0,
          completedDurationSum: 0,
          totalComputeMs: 0,
          byWorker: Object.create(null) as Record<string, number>
        };
        byBucket.set(bucketStart, bucket);
      }
      bucket.totalComputeMs += row.duration_ms;

      if (row.status === 'completed') {
        totalCompleted += 1;
        dev.completed += 1;
        exec.completed += 1;
        allCompletedDurations.push(row.duration_ms);
        dev.completedDurations.push(row.duration_ms);
        exec.completedDurations.push(row.duration_ms);
        bucket.completed += 1;
        bucket.completedDurationSum += row.duration_ms;
        bucket.byWorker[row.worker_id] = (bucket.byWorker[row.worker_id] ?? 0) + 1;
      } else if (row.status === 'failed') {
        totalFailed += 1;
        dev.failed += 1;
        exec.failed += 1;
        bucket.failed += 1;
      } else {
        totalExpired += 1;
        dev.expired += 1;
        exec.expired += 1;
        bucket.expired += 1;
      }
    }

    const summaryDurations = summarizeDurations(allCompletedDurations);

    if (since === undefined && totalExecutions > 0) {
      rawSpanMs = Math.max(0, maxFinished - minStarted);
    }
    const rateWindowMinutes =
      Math.max(rawSpanMs, MIN_RATE_WINDOW_MS) / 60_000;

    const devices: DeviceMetrics[] = Array.from(byDevice.values())
      .map((dev) => {
        const devTotal = dev.completed + dev.failed + dev.expired;
        const stats = summarizeDurations(dev.completedDurations);
        return {
          workerId: dev.workerId,
          workerName: dev.workerName,
          platform: dev.platform,
          gpuRenderer: dev.gpuRenderer,
          completed: dev.completed,
          failed: dev.failed,
          expired: dev.expired,
          successRate: devTotal > 0 ? dev.completed / devTotal : 0,
          totalComputeMs: dev.totalComputeMs,
          avgMs: stats.avgMs,
          p50Ms: stats.p50Ms,
          p95Ms: stats.p95Ms,
          minMs: stats.minMs,
          maxMs: stats.maxMs,
          tasksPerMin: dev.completed > 0 ? dev.completed / rateWindowMinutes : 0,
          shareOfWorkPct:
            totalCompleted > 0 ? (dev.completed / totalCompleted) * 100 : 0,
          firstSeenAt: dev.firstSeenAt,
          lastActiveAt: dev.lastActiveAt
        };
      })
      .sort((a, b) => {
        if (b.completed !== a.completed) {
          return b.completed - a.completed;
        }
        if (b.totalComputeMs !== a.totalComputeMs) {
          return b.totalComputeMs - a.totalComputeMs;
        }
        return a.workerId.localeCompare(b.workerId);
      });

    const executors: ExecutorMetrics[] = Array.from(byExecutor.values())
      .map((exec) => {
        const stats = summarizeDurations(exec.completedDurations);
        return {
          executor: exec.executor,
          completed: exec.completed,
          failed: exec.failed,
          expired: exec.expired,
          avgMs: stats.avgMs,
          p95Ms: stats.p95Ms,
          totalComputeMs: exec.totalComputeMs
        };
      })
      .sort((a, b) => {
        const aTotal = a.completed + a.failed + a.expired;
        const bTotal = b.completed + b.failed + b.expired;
        if (bTotal !== aTotal) {
          return bTotal - aTotal;
        }
        return a.executor.localeCompare(b.executor);
      });

    const timeline: TimelineBucket[] = Array.from(byBucket.values())
      .sort((a, b) => a.bucketStart - b.bucketStart)
      .map((bucket) => ({
        bucketStart: bucket.bucketStart,
        bucketEnd: bucket.bucketEnd,
        completed: bucket.completed,
        failed: bucket.failed,
        expired: bucket.expired,
        avgDurationMs:
          bucket.completed > 0 ? bucket.completedDurationSum / bucket.completed : 0,
        totalComputeMs: bucket.totalComputeMs,
        byWorker: bucket.byWorker
      }));

    const diagClauses: string[] = ["category = 'boot_failure'"];
    const diagParams: Array<string | number> = [];
    if (since !== undefined) {
      diagClauses.push('timestamp >= ?');
      diagParams.push(since);
    }
    if (until !== undefined) {
      diagClauses.push('timestamp <= ?');
      diagParams.push(until);
    }
    if (workerId !== undefined) {
      diagClauses.push('worker_id = ?');
      diagParams.push(workerId);
    }
    const diagWhereSql = diagClauses.join(' AND ');
    const bootCountRow = this.db
      .prepare(
        `SELECT COUNT(*) AS count, MAX(timestamp) AS last_failure_at
         FROM diagnostic_events
         WHERE ${diagWhereSql}`
      )
      .get(...diagParams) as unknown as {
        count: number;
        last_failure_at: number | null;
      };
    let lastBuildVersion: string | undefined;
    if (bootCountRow.count > 0) {
      const latestBootRow = this.db
        .prepare(
          `SELECT context_json
           FROM diagnostic_events
           WHERE ${diagWhereSql}
           ORDER BY timestamp DESC, id DESC
           LIMIT 1`
        )
        .get(...diagParams) as unknown as { context_json: string | null } | undefined;
      if (latestBootRow?.context_json) {
        try {
          const parsedCtx = JSON.parse(latestBootRow.context_json) as unknown;
          if (
            typeof parsedCtx === 'object' &&
            parsedCtx !== null &&
            !Array.isArray(parsedCtx) &&
            typeof (parsedCtx as Record<string, unknown>).buildVersion === 'string'
          ) {
            const trimmed = (
              (parsedCtx as Record<string, unknown>).buildVersion as string
            ).trim();
            if (trimmed.length > 0) {
              lastBuildVersion = trimmed;
            }
          }
        } catch {
          // Ignore malformed context JSON.
        }
      }
    }
    const bootFailures: BootFailuresSummary = {
      count: bootCountRow.count,
      ...(bootCountRow.last_failure_at !== null
        ? { lastFailureAt: bootCountRow.last_failure_at }
        : {}),
      ...(lastBuildVersion !== undefined ? { lastBuildVersion } : {})
    };

    return {
      generatedAt,
      ...(since !== undefined ? { since } : {}),
      ...(until !== undefined ? { until } : {}),
      summary: {
        totalExecutions,
        completed: totalCompleted,
        failed: totalFailed,
        expired: totalExpired,
        successRate: totalExecutions > 0 ? totalCompleted / totalExecutions : 0,
        totalComputeMs,
        avgMs: summaryDurations.avgMs,
        p50Ms: summaryDurations.p50Ms,
        p95Ms: summaryDurations.p95Ms,
        tasksPerMin: totalCompleted > 0 ? totalCompleted / rateWindowMinutes : 0
      },
      devices,
      executors,
      timeline,
      recent,
      bootFailures
    };
  }

  /**
   * Inserts a structured diagnostic event and trims the table to keep at most
   * the 2000 most recent rows.
   */
  recordDiagnostic(input: DiagnosticEventInput): DiagnosticEventRecord {
    const timestamp =
      input.timestamp !== undefined && Number.isFinite(input.timestamp) && input.timestamp >= 0
        ? Math.floor(input.timestamp)
        : Date.now();
    const contextJson =
      input.context !== undefined ? JSON.stringify(input.context) : null;

    return this.runInTransaction(() => {
      const res = this.db
        .prepare(
          `INSERT INTO diagnostic_events (
             timestamp, source, level, category, message,
             stack, worker_id, task_id, job_id, context_json
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .run(
          timestamp,
          input.source,
          input.level,
          input.category,
          input.message,
          input.stack ?? null,
          input.workerId ?? null,
          input.taskId ?? null,
          input.jobId ?? null,
          contextJson
        );

      const insertedId = Number(res.lastInsertRowid);

      const cutoff = this.db
        .prepare(
          `SELECT id FROM diagnostic_events
           ORDER BY id DESC
           LIMIT 1 OFFSET ?`
        )
        .get(MAX_DIAGNOSTIC_EVENTS) as { id: number } | undefined;
      if (cutoff) {
        this.db
          .prepare('DELETE FROM diagnostic_events WHERE id <= ?')
          .run(cutoff.id);
      }

      const row = this.db
        .prepare('SELECT * FROM diagnostic_events WHERE id = ?')
        .get(insertedId) as unknown as DiagnosticEventRow | undefined;

      if (row) {
        return mapDiagnosticRow(row);
      }

      const fallback: DiagnosticEventRecord = {
        id: insertedId,
        timestamp,
        source: input.source,
        level: input.level,
        category: input.category,
        message: input.message
      };
      if (input.stack !== undefined) fallback.stack = input.stack;
      if (input.workerId !== undefined) fallback.workerId = input.workerId;
      if (input.taskId !== undefined) fallback.taskId = input.taskId;
      if (input.jobId !== undefined) fallback.jobId = input.jobId;
      if (input.context !== undefined) fallback.context = input.context;
      return fallback;
    });
  }

  /**
   * Queries recent diagnostic events ordered newest-first.
   * `limit` defaults to 50 and is clamped to `0..500`.
   */
  listDiagnostics(opts: DiagnosticsQueryOptions = {}): DiagnosticEventRecord[] {
    const limit =
      opts.limit !== undefined && Number.isFinite(opts.limit)
        ? Math.min(MAX_DIAGNOSTICS_LIMIT, Math.max(0, Math.floor(opts.limit)))
        : DEFAULT_DIAGNOSTICS_LIMIT;
    if (limit === 0) {
      return [];
    }

    const clauses: string[] = [];
    const params: Array<string | number> = [];

    if (opts.source !== undefined && opts.source.trim().length > 0) {
      clauses.push('source = ?');
      params.push(opts.source.trim());
    }
    if (opts.level !== undefined && opts.level.trim().length > 0) {
      clauses.push('level = ?');
      params.push(opts.level.trim());
    }
    if (opts.category !== undefined && opts.category.trim().length > 0) {
      clauses.push('category = ?');
      params.push(opts.category.trim());
    }
    if (opts.workerId !== undefined && opts.workerId.trim().length > 0) {
      clauses.push('worker_id = ?');
      params.push(opts.workerId.trim());
    }
    if (opts.since !== undefined && Number.isFinite(opts.since)) {
      clauses.push('timestamp >= ?');
      params.push(opts.since);
    }

    const whereSql = clauses.length > 0 ? `WHERE ${clauses.join(' AND ')}` : '';
    const rows = this.db
      .prepare(
        `SELECT * FROM diagnostic_events
         ${whereSql}
         ORDER BY timestamp DESC, id DESC
         LIMIT ?`
      )
      .all(...params, limit) as unknown as DiagnosticEventRow[];

    return rows.map(mapDiagnosticRow);
  }
}
