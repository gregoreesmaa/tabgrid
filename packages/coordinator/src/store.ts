import { randomUUID } from 'node:crypto';
import type { DatabaseSync } from 'node:sqlite';
import {
  scoreWorkerFit,
  type AssetRef,
  type ClusterSnapshot,
  type ClusterStats,
  type DeviceCapabilities,
  type DeviceMetrics,
  type ExecutionRecord,
  type ExecutionStatus,
  type ExecutorKind,
  type ExecutorMetrics,
  type GridEvent,
  type JobRecord,
  type JobSpec,
  type JobStatus,
  type LeaseGrant,
  type MetricsSnapshot,
  type TaskFailureSubmission,
  type TaskRecord,
  type TaskRequirements,
  type TaskResultSubmission,
  type TaskStatus,
  type TimelineBucket,
  type WorkerRecord,
  type WorkerStatus
} from '@tabgrid/protocol';
import { openDatabase } from './db.js';

export interface GridStoreOptions {
  defaultLeaseMs?: number;
  workerOfflineMs?: number;
  recentTasksLimit?: number;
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

interface JobRow {
  id: string;
  name: string;
  description: string | null;
  metadata_json: string | null;
  status: JobStatus;
  priority: number;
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
  requirements_json: string | null;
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

const DEFAULT_LEASE_MS = 60_000;
const DEFAULT_WORKER_OFFLINE_MS = 45_000;
const DEFAULT_TASK_MAX_ATTEMPTS = 3;
const DEFAULT_TASK_TIMEOUT_MS = 300_000;
const DEFAULT_RECENT_TASKS_LIMIT = 100;
const DEFAULT_METRICS_LIMIT = 50;
const MAX_METRICS_LIMIT = 1_000;
const MIN_RATE_WINDOW_MS = 1_000;

function mergeTags(base?: string[], override?: string[]): string[] | undefined {
  if (!base && !override) {
    return undefined;
  }
  const seen = new Set<string>();
  const out: string[] = [];
  for (const list of [base ?? [], override ?? []]) {
    for (const raw of list) {
      const trimmed = raw.trim();
      const key = trimmed.toLowerCase();
      if (trimmed.length > 0 && !seen.has(key)) {
        seen.add(key);
        out.push(trimmed);
      }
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
  return Array.from(byId.values());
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
  if (row.description !== null) {
    record.description = row.description;
  }
  if (row.metadata_json !== null) {
    record.metadata = JSON.parse(row.metadata_json) as Record<string, unknown>;
  }
  if (row.finished_at !== null) {
    record.finishedAt = row.finished_at;
  }
  return record;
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
  return record;
}

function mapTaskRow(row: TaskRow): TaskRecord {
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
  if (row.result_json !== null) {
    record.result = JSON.parse(row.result_json);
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

function heartbeatIntervalFor(leaseDurationMs: number): number {
  return Math.max(500, Math.min(15_000, Math.floor(leaseDurationMs / 3)));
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
  private readonly recentTasksLimit: number;
  private readonly onEvent?: (event: GridEvent) => void;
  private closed = false;

  constructor(dbPath: string = ':memory:', opts: GridStoreOptions = {}) {
    this.db = openDatabase(dbPath);
    this.defaultLeaseMs = opts.defaultLeaseMs ?? DEFAULT_LEASE_MS;
    this.workerOfflineMs = opts.workerOfflineMs ?? DEFAULT_WORKER_OFFLINE_MS;
    this.recentTasksLimit = opts.recentTasksLimit ?? DEFAULT_RECENT_TASKS_LIMIT;
    this.onEvent = opts.onEvent;
  }

  close(): void {
    if (this.closed) {
      return;
    }
    this.closed = true;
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
    leaseToken: string
  ): TaskRow | undefined {
    return this.db
      .prepare(
        `SELECT * FROM tasks
         WHERE worker_id = ? AND lease_token = ? AND status = 'leased'`
      )
      .get(workerId, leaseToken) as TaskRow | undefined;
  }

  private findAnyLeasedTask(workerId: string): TaskRow | undefined {
    return this.db
      .prepare(
        `SELECT * FROM tasks
         WHERE worker_id = ? AND status = 'leased'
         ORDER BY started_at ASC, rowid ASC
         LIMIT 1`
      )
      .get(workerId) as TaskRow | undefined;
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

    const status = computeJobStatus(counts, forceCancelled);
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
      const capabilitiesJson = JSON.stringify(input.capabilities);

      if (existing) {
        const hasActiveLease =
          existing.active_task_id !== null &&
          existing.active_lease_token !== null &&
          this.readLeasedTaskByToken(id, existing.active_lease_token)?.id ===
            existing.active_task_id;
        const status: WorkerStatus = hasActiveLease ? 'busy' : 'online';
        const activeTaskId = hasActiveLease ? existing.active_task_id : null;
        const activeLeaseToken = hasActiveLease ? existing.active_lease_token : null;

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
      leaseToken?: string;
      progress?: number;
      progressMessage?: string;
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
        this.readLeasedTaskByToken(workerId, existing.active_lease_token)?.id ===
          existing.active_task_id;
      let hasLiveLease = existingLive;

      if (opts.leaseToken !== undefined) {
        const leased = this.readLeasedTaskByToken(workerId, opts.leaseToken);
        if (leased) {
          hasLiveLease = true;
          renewedTaskId = leased.id;
          if (!existingLive) {
            activeTaskId = leased.id;
            activeLeaseToken = opts.leaseToken;
          }
          leaseExpiresAt = now + this.leaseDurationFor(leased.timeout_ms);

          const nextProgress =
            opts.progress !== undefined ? clampProgress(opts.progress) : leased.progress;
          const nextMessage =
            opts.progressMessage !== undefined
              ? opts.progressMessage
              : leased.progress_message;

          this.db
            .prepare(
              `UPDATE tasks
               SET lease_expires_at = ?,
                   progress = ?,
                   progress_message = ?,
                   updated_at = ?
               WHERE id = ?`
            )
            .run(leaseExpiresAt, nextProgress, nextMessage, now, leased.id);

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
        const fallback = this.findAnyLeasedTask(workerId);
        if (fallback && fallback.lease_token !== null) {
          hasLiveLease = true;
          activeTaskId = fallback.id;
          activeLeaseToken = fallback.lease_token;
        } else {
          activeTaskId = null;
          activeLeaseToken = null;
        }
      }

      const nextStatus: WorkerStatus = hasLiveLease ? 'busy' : 'online';
      const nextCapsJson =
        opts.capabilities !== undefined
          ? JSON.stringify(opts.capabilities)
          : existing.capabilities_json;

      this.db
        .prepare(
          `UPDATE workers
           SET status = ?,
               capabilities_json = ?,
               active_task_id = ?,
               active_lease_token = ?,
               last_heartbeat_at = ?
           WHERE id = ?`
        )
        .run(nextStatus, nextCapsJson, activeTaskId, activeLeaseToken, now, workerId);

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

  setWorkerOffline(workerId: string): WorkerRecord | null {
    const now = Date.now();
    const events: GridEvent[] = [];

    const worker = this.runInTransaction(() => {
      const existing = this.readWorkerRow(workerId);
      if (!existing) {
        return null;
      }

      const activeTasks = this.db
        .prepare(
          `SELECT * FROM tasks WHERE worker_id = ? AND status = 'leased'`
        )
        .all(workerId) as unknown as TaskRow[];

      const affectedJobs = new Set<string>();
      for (const task of activeTasks) {
        affectedJobs.add(task.job_id);
        if (task.attempts < task.max_attempts) {
          this.db
            .prepare(
              `UPDATE tasks
               SET status = 'pending',
                   worker_id = NULL,
                   lease_token = NULL,
                   lease_expires_at = NULL,
                   progress = 0,
                   progress_message = NULL,
                   error = 'Worker went offline',
                   updated_at = ?,
                   finished_at = NULL
               WHERE id = ?`
            )
            .run(now, task.id);
          events.push({
            type: 'task.requeued',
            timestamp: now,
            data: { taskId: task.id, jobId: task.job_id, reason: 'worker_offline' }
          });
        } else {
          this.db
            .prepare(
              `UPDATE tasks
               SET status = 'failed',
                   lease_token = NULL,
                   lease_expires_at = NULL,
                   error = 'Worker went offline after maximum attempts',
                   updated_at = ?,
                   finished_at = ?
               WHERE id = ?`
            )
            .run(now, now, task.id);
          events.push({
            type: 'task.failed',
            timestamp: now,
            data: {
              taskId: task.id,
              jobId: task.job_id,
              workerId,
              error: 'Worker went offline after maximum attempts',
              requeued: false
            }
          });
        }
      }

      this.db
        .prepare(
          `UPDATE workers
           SET status = 'offline',
               active_task_id = NULL,
               active_lease_token = NULL
           WHERE id = ?`
        )
        .run(workerId);

      for (const jobId of affectedJobs) {
        const updatedJob = this.recomputeJob(jobId, now);
        if (updatedJob) {
          events.push({ type: 'job.updated', timestamp: now, data: updatedJob });
        }
      }

      events.push({
        type: 'worker.offline',
        timestamp: now,
        data: { workerId }
      });

      return mapWorkerRow(this.readWorkerRow(workerId)!);
    });

    this.emitAll(events);
    return worker;
  }

  listWorkers(): WorkerRecord[] {
    const rows = this.db
      .prepare(
        `SELECT * FROM workers
         ORDER BY
           CASE status WHEN 'busy' THEN 0 WHEN 'online' THEN 1 ELSE 2 END,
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

  createJob(spec: JobSpec): { job: JobRecord; tasks: TaskRecord[] } {
    const now = Date.now();
    const events: GridEvent[] = [];

    const created = this.runInTransaction(() => {
      const jobId = spec.id?.trim() || `job_${randomUUID()}`;
      const jobPriority = spec.priority ?? 0;
      const totalTasks = spec.tasks.length;
      const initialStatus: JobStatus = totalTasks === 0 ? 'completed' : 'pending';
      const finishedAt = totalTasks === 0 ? now : null;

      this.db
        .prepare(
          `INSERT INTO jobs (
             id, name, description, metadata_json, status, priority,
             total_tasks, pending_tasks, leased_tasks, completed_tasks,
             failed_tasks, cancelled_tasks, created_at, updated_at, finished_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, 0, ?, ?, ?)`
        )
        .run(
          jobId,
          spec.name,
          spec.description ?? null,
          spec.metadata !== undefined ? JSON.stringify(spec.metadata) : null,
          initialStatus,
          jobPriority,
          totalTasks,
          totalTasks,
          now,
          now,
          finishedAt
        );

      const insertTask = this.db.prepare(
        `INSERT INTO tasks (
           id, job_id, task_key, seq, executor, entrypoint,
           payload_json, assets_json, requirements_json,
           status, priority, attempts, max_attempts, timeout_ms,
           progress, created_at, updated_at
         ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, 0, ?, ?, 0, ?, ?)`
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
        const priority = taskSpec.priority ?? jobPriority;
        const maxAttempts = taskSpec.maxAttempts ?? DEFAULT_TASK_MAX_ATTEMPTS;
        const timeoutMs = taskSpec.timeoutMs ?? DEFAULT_TASK_TIMEOUT_MS;

        insertTask.run(
          taskId,
          jobId,
          key,
          i,
          taskSpec.executor,
          taskSpec.entrypoint ?? null,
          JSON.stringify(taskSpec.payload),
          JSON.stringify(assets),
          requirements !== undefined ? JSON.stringify(requirements) : null,
          priority,
          maxAttempts,
          timeoutMs,
          now,
          now
        );
      }

      const job = mapJobRow(this.readJobRow(jobId)!);
      const taskRows = this.db
        .prepare('SELECT * FROM tasks WHERE job_id = ? ORDER BY seq ASC, rowid ASC')
        .all(jobId) as unknown as TaskRow[];
      const tasks = taskRows.map(mapTaskRow);

      events.push({ type: 'job.created', timestamp: now, data: job });
      return { job, tasks };
    });

    this.emitAll(events);
    return created;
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
    return rows.map(mapTaskRow);
  }

  getTask(taskId: string): TaskRecord | null {
    const row = this.readTaskRow(taskId);
    return row ? mapTaskRow(row) : null;
  }

  cancelJob(jobId: string): JobRecord | null {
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
               SET status = 'online',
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
        const remaining = this.findAnyLeasedTask(workerId);
        if (remaining && remaining.lease_token !== null) {
          this.db
            .prepare(
              `UPDATE workers
               SET status = CASE WHEN status = 'offline' THEN 'offline' ELSE 'busy' END,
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

      const updatedJob = this.recomputeJob(jobId, now, true)!;
      events.push({ type: 'job.updated', timestamp: now, data: updatedJob });
      return updatedJob;
    });

    this.emitAll(events);
    return job;
  }

  claimTask(
    workerId: string,
    opts: { allowConcurrent?: boolean } = {}
  ): LeaseGrant | null {
    const now = Date.now();
    const events: GridEvent[] = [];

    const grant = this.runInTransaction(() => {
      const workerRow = this.readWorkerRow(workerId);
      if (!workerRow || workerRow.status === 'offline') {
        return null;
      }

      // Prevent a worker with a live lease from claiming a second overlapping task
      // unless concurrent multi-lane claiming is explicitly enabled.
      const existingLease =
        workerRow.status === 'busy' && workerRow.active_lease_token !== null
          ? this.readLeasedTaskByToken(workerId, workerRow.active_lease_token)
          : undefined;
      if (existingLease && !opts.allowConcurrent) {
        return null;
      }

      const capabilities = JSON.parse(workerRow.capabilities_json) as DeviceCapabilities;
      const candidates = this.db
        .prepare(
          `SELECT * FROM tasks
           WHERE status = 'pending'
           ORDER BY priority DESC, created_at ASC, rowid ASC`
        )
        .all() as unknown as TaskRow[];

      let bestRow: TaskRow | undefined;
      let bestScore = -1;
      let matchedPriority: number | undefined;

      for (const row of candidates) {
        if (matchedPriority !== undefined && row.priority < matchedPriority) {
          break;
        }
        const requirements =
          row.requirements_json !== null
            ? (JSON.parse(row.requirements_json) as TaskRequirements)
            : undefined;
        const score = scoreWorkerFit(capabilities, requirements);
        if (score >= 0) {
          if (matchedPriority === undefined) {
            matchedPriority = row.priority;
            bestRow = row;
            bestScore = score;
          } else if (score > bestScore) {
            bestRow = row;
            bestScore = score;
          }
        }
      }

      if (!bestRow) {
        return null;
      }

      const leaseToken = `lse_${randomUUID()}`;
      const leaseDurationMs = this.leaseDurationFor(bestRow.timeout_ms);
      const leaseExpiresAt = now + leaseDurationMs;

      this.db
        .prepare(
          `UPDATE tasks
           SET status = 'leased',
               attempts = attempts + 1,
               worker_id = ?,
               lease_token = ?,
               lease_expires_at = ?,
               progress = 0,
               progress_message = NULL,
               started_at = ?,
               updated_at = ?
           WHERE id = ? AND status = 'pending'`
        )
        .run(workerId, leaseToken, leaseExpiresAt, now, now, bestRow.id);

      const keepActive = existingLease !== undefined;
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
      const updatedTask = mapTaskRow(this.readTaskRow(bestRow.id)!);
      const updatedWorker = mapWorkerRow(this.readWorkerRow(workerId)!);

      events.push({
        type: 'task.leased',
        timestamp: now,
        data: {
          taskId: updatedTask.id,
          jobId: updatedTask.jobId,
          workerId,
          leaseExpiresAt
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

    this.emitAll(events);
    return grant;
  }

  completeTask(sub: TaskResultSubmission): TaskRecord | null {
    const now = Date.now();
    const events: GridEvent[] = [];

    const task = this.runInTransaction(() => {
      const leased = this.readLeasedTaskByToken(sub.workerId, sub.leaseToken);
      if (!leased) {
        return null;
      }

      const durationMs =
        sub.durationMs ??
        (leased.started_at !== null ? Math.max(0, now - leased.started_at) : null);
      const resultJson =
        sub.result === undefined ? null : JSON.stringify(sub.result);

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

      if (workerRow) {
        const clearsActive = workerRow.active_lease_token === sub.leaseToken;
        if (clearsActive) {
          const remaining = this.findAnyLeasedTask(sub.workerId);
          if (remaining && remaining.lease_token !== null) {
            this.db
              .prepare(
                `UPDATE workers
                 SET status = CASE WHEN status = 'offline' THEN 'offline' ELSE 'busy' END,
                     active_task_id = ?,
                     active_lease_token = ?,
                     completed_tasks = completed_tasks + 1,
                     last_heartbeat_at = ?
                 WHERE id = ?`
              )
              .run(remaining.id, remaining.lease_token, now, sub.workerId);
          } else {
            this.db
              .prepare(
                `UPDATE workers
                 SET status = CASE WHEN status = 'offline' THEN 'offline' ELSE 'online' END,
                     active_task_id = NULL,
                     active_lease_token = NULL,
                     completed_tasks = completed_tasks + 1,
                     last_heartbeat_at = ?
                 WHERE id = ?`
              )
              .run(now, sub.workerId);
          }
        } else {
          this.db
            .prepare(
              `UPDATE workers
               SET completed_tasks = completed_tasks + 1,
                   last_heartbeat_at = ?
               WHERE id = ?`
            )
            .run(now, sub.workerId);
        }
        events.push({
          type: 'worker.updated',
          timestamp: now,
          data: mapWorkerRow(this.readWorkerRow(sub.workerId)!)
        });
      }

      const updatedJob = this.recomputeJob(leased.job_id, now);
      const updatedTask = mapTaskRow(this.readTaskRow(leased.id)!);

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
      if (updatedJob) {
        events.push({ type: 'job.updated', timestamp: now, data: updatedJob });
      }

      return updatedTask;
    });

    this.emitAll(events);
    return task;
  }

  failTask(sub: TaskFailureSubmission): TaskRecord | null {
    const now = Date.now();
    const events: GridEvent[] = [];

    const task = this.runInTransaction(() => {
      const leased = this.readLeasedTaskByToken(sub.workerId, sub.leaseToken);
      if (!leased) {
        return null;
      }

      const durationMs =
        sub.durationMs ??
        (leased.started_at !== null ? Math.max(0, now - leased.started_at) : null);
      const requeue = sub.retryable !== false && leased.attempts < leased.max_attempts;

      if (requeue) {
        this.db
          .prepare(
            `UPDATE tasks
             SET status = 'pending',
                 worker_id = NULL,
                 lease_token = NULL,
                 lease_expires_at = NULL,
                 progress = 0,
                 progress_message = NULL,
                 error = ?,
                 updated_at = ?,
                 finished_at = NULL,
                 duration_ms = ?
             WHERE id = ?`
          )
          .run(sub.error, now, durationMs, leased.id);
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

      if (workerRow) {
        const clearsActive = workerRow.active_lease_token === sub.leaseToken;
        if (clearsActive) {
          const remaining = this.findAnyLeasedTask(sub.workerId);
          if (remaining && remaining.lease_token !== null) {
            this.db
              .prepare(
                `UPDATE workers
                 SET status = CASE WHEN status = 'offline' THEN 'offline' ELSE 'busy' END,
                     active_task_id = ?,
                     active_lease_token = ?,
                     failed_tasks = failed_tasks + 1,
                     last_heartbeat_at = ?
                 WHERE id = ?`
              )
              .run(remaining.id, remaining.lease_token, now, sub.workerId);
          } else {
            this.db
              .prepare(
                `UPDATE workers
                 SET status = CASE WHEN status = 'offline' THEN 'offline' ELSE 'online' END,
                     active_task_id = NULL,
                     active_lease_token = NULL,
                     failed_tasks = failed_tasks + 1,
                     last_heartbeat_at = ?
                 WHERE id = ?`
              )
              .run(now, sub.workerId);
          }
        } else {
          this.db
            .prepare(
              `UPDATE workers
               SET failed_tasks = failed_tasks + 1,
                   last_heartbeat_at = ?
               WHERE id = ?`
            )
            .run(now, sub.workerId);
        }
        events.push({
          type: 'worker.updated',
          timestamp: now,
          data: mapWorkerRow(this.readWorkerRow(sub.workerId)!)
        });
      }

      const updatedJob = this.recomputeJob(leased.job_id, now);
      const updatedTask = mapTaskRow(this.readTaskRow(leased.id)!);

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
      if (updatedJob) {
        events.push({ type: 'job.updated', timestamp: now, data: updatedJob });
      }

      return updatedTask;
    });

    this.emitAll(events);
    return task;
  }

  reapExpired(): { expiredTasks: string[]; offlineWorkers: string[] } {
    const now = Date.now();
    const events: GridEvent[] = [];

    const outcome = this.runInTransaction(() => {
      const expiredRows = this.db
        .prepare(
          `SELECT * FROM tasks
           WHERE status = 'leased'
             AND lease_expires_at IS NOT NULL
             AND lease_expires_at < ?`
        )
        .all(now) as unknown as TaskRow[];

      const expiredTasks: string[] = [];
      const affectedJobs = new Set<string>();
      const releasedWorkers = new Set<string>();

      for (const task of expiredRows) {
        expiredTasks.push(task.id);
        affectedJobs.add(task.job_id);

        const requeue = task.attempts < task.max_attempts;
        const execWorkerId = task.worker_id ?? 'unknown';
        const execWorkerRow =
          task.worker_id !== null ? this.readWorkerRow(task.worker_id) : undefined;
        const execError = requeue
          ? 'Lease expired'
          : 'Lease expired after maximum attempts';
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
          this.db
            .prepare(
              `UPDATE tasks
               SET status = 'pending',
                   worker_id = NULL,
                   lease_token = NULL,
                   lease_expires_at = NULL,
                   progress = 0,
                   progress_message = NULL,
                   error = 'Lease expired',
                   updated_at = ?,
                   finished_at = NULL
               WHERE id = ?`
            )
            .run(now, task.id);
          events.push({
            type: 'task.requeued',
            timestamp: now,
            data: {
              taskId: task.id,
              jobId: task.job_id,
              reason: 'lease_expired'
            }
          });
        } else {
          this.db
            .prepare(
              `UPDATE tasks
               SET status = 'failed',
                   lease_token = NULL,
                   lease_expires_at = NULL,
                   error = 'Lease expired after maximum attempts',
                   updated_at = ?,
                   finished_at = ?
               WHERE id = ?`
            )
            .run(now, now, task.id);
          events.push({
            type: 'task.failed',
            timestamp: now,
            data: {
              taskId: task.id,
              jobId: task.job_id,
              ...(task.worker_id !== null ? { workerId: task.worker_id } : {}),
              error: 'Lease expired after maximum attempts',
              requeued: false
            }
          });
        }

        if (task.worker_id !== null && task.lease_token !== null) {
          const remaining = this.findAnyLeasedTask(task.worker_id);
          const cleared = remaining && remaining.lease_token !== null
            ? this.db
                .prepare(
                  `UPDATE workers
                   SET status = CASE WHEN status = 'offline' THEN 'offline' ELSE 'busy' END,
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
                   SET status = CASE WHEN status = 'offline' THEN 'offline' ELSE 'online' END,
                       active_task_id = NULL,
                       active_lease_token = NULL,
                       failed_tasks = failed_tasks + ?
                   WHERE id = ? AND active_lease_token = ?`
                )
                .run(requeue ? 0 : 1, task.worker_id, task.lease_token);
          if (Number(cleared.changes) > 0) {
            releasedWorkers.add(task.worker_id);
          }
        }
      }

      const offlineCutoff = now - this.workerOfflineMs;
      const staleWorkers = this.db
        .prepare(
          `SELECT id FROM workers
           WHERE status != 'offline' AND last_heartbeat_at < ?`
        )
        .all(offlineCutoff) as unknown as Array<{ id: string }>;

      const offlineWorkers: string[] = [];
      for (const stale of staleWorkers) {
        offlineWorkers.push(stale.id);
        this.db
          .prepare(`UPDATE workers SET status = 'offline' WHERE id = ?`)
          .run(stale.id);
        events.push({
          type: 'worker.offline',
          timestamp: now,
          data: { workerId: stale.id }
        });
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
        const updatedJob = this.recomputeJob(jobId, now);
        if (updatedJob) {
          events.push({ type: 'job.updated', timestamp: now, data: updatedJob });
        }
      }

      return { expiredTasks, offlineWorkers };
    });

    this.emitAll(events);
    return outcome;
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
        `SELECT * FROM tasks
         ORDER BY updated_at DESC, rowid DESC
         LIMIT ?`
      )
      .all(this.recentTasksLimit) as unknown as TaskRow[];

    return {
      timestamp: now,
      stats,
      workers: this.listWorkers(),
      jobs: this.listJobs(),
      recentTasks: recentRows.map(mapTaskRow)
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
    const rows = this.db
      .prepare(
        `SELECT * FROM task_executions
         ${whereSql}
         ORDER BY finished_at DESC, id DESC`
      )
      .all(...params) as unknown as ExecutionRow[];

    let totalCompleted = 0;
    let totalFailed = 0;
    let totalExpired = 0;
    let totalComputeMs = 0;
    const allCompletedDurations: number[] = [];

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

    const byDevice = new Map<string, DeviceAcc>();
    const byExecutor = new Map<ExecutorKind, ExecutorAcc>();

    for (const row of rows) {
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

      if (row.status === 'completed') {
        totalCompleted += 1;
        dev.completed += 1;
        exec.completed += 1;
        allCompletedDurations.push(row.duration_ms);
        dev.completedDurations.push(row.duration_ms);
        exec.completedDurations.push(row.duration_ms);
      } else if (row.status === 'failed') {
        totalFailed += 1;
        dev.failed += 1;
        exec.failed += 1;
      } else {
        totalExpired += 1;
        dev.expired += 1;
        exec.expired += 1;
      }
    }

    const totalExecutions = rows.length;
    const summaryDurations = summarizeDurations(allCompletedDurations);

    let rawSpanMs = 0;
    if (since !== undefined && until !== undefined && until > since) {
      rawSpanMs = until - since;
    } else if (since !== undefined) {
      rawSpanMs = Math.max(0, (until ?? generatedAt) - since);
    } else if (totalExecutions > 0) {
      rawSpanMs = Math.max(0, maxFinished - minStarted);
    }
    const rateWindowMinutes =
      Math.max(rawSpanMs, MIN_RATE_WINDOW_MS) / 60_000;

    const bucketMs =
      opts.bucketMs !== undefined && Number.isFinite(opts.bucketMs) && opts.bucketMs > 0
        ? Math.max(1, Math.floor(opts.bucketMs))
        : chooseBucketMs(rawSpanMs);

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

    const byBucket = new Map<number, BucketAcc>();
    for (const row of rows) {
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
          byWorker: {}
        };
        byBucket.set(bucketStart, bucket);
      }
      bucket.totalComputeMs += row.duration_ms;
      if (row.status === 'completed') {
        bucket.completed += 1;
        bucket.completedDurationSum += row.duration_ms;
        bucket.byWorker[row.worker_id] = (bucket.byWorker[row.worker_id] ?? 0) + 1;
      } else if (row.status === 'failed') {
        bucket.failed += 1;
      } else {
        bucket.expired += 1;
      }
    }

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

    const recent: ExecutionRecord[] =
      limit > 0 ? rows.slice(0, limit).map(mapExecutionRow) : [];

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
      recent
    };
  }
}
