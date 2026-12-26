import type {
  AssetRef,
  DeviceCapabilities,
  GridEvent,
  LeaseGrant,
  TaskRecord,
  WorkerRecord
} from '@tabgrid/protocol';
import { probeCapabilities } from './capabilities.js';
import type { GridClient } from './client.js';
import {
  createDefaultRegistry,
  type ExecutorContext,
  type ExecutorRegistry
} from './executors/index.js';
import { OpfsAssetCache } from './opfs_cache.js';
import { TelemetryTracker } from './telemetry.js';
import { WakeLockManager } from './wake_lock.js';
import {
  runTaskWithTimeout,
  TaskAbortedError,
  TaskTimeoutError,
  type RunnableExecutor
} from './worker_host.js';

export type VolunteerState =
  | 'idle'
  | 'subscribing'
  | 'running'
  | 'draining'
  | 'paused'
  | 'error';

export type ActivityLevel = 'info' | 'success' | 'warn' | 'error';

export interface ActivityEntry {
  id: string;
  timestamp: number;
  level: ActivityLevel;
  message: string;
  taskId?: string;
  jobId?: string;
  durationMs?: number;
  error?: string;
}

export interface VolunteerNodeSnapshot {
  state: VolunteerState;
  worker: WorkerRecord | null;
  capabilities: DeviceCapabilities | null;
  activeTasks: TaskRecord[];
  gpuActiveCount: number;
  cpuActiveCount: number;
  maxConcurrency: number;
  tags: string[];
  sseConnected: boolean;
  wakeLockActive: boolean;
  lastError: string | null;
  activity: ActivityEntry[];
  telemetry: ReturnType<TelemetryTracker['getSnapshot']>;
}

export type VolunteerStateListener = (
  state: VolunteerState,
  snapshot: VolunteerNodeSnapshot
) => void;

export interface CapabilityProbeOptions {
  runBenchmark?: boolean;
}

export interface VolunteerNodeOptions {
  client: GridClient;
  registry?: ExecutorRegistry;
  cache?: OpfsAssetCache;
  wakeLock?: WakeLockManager;
  telemetry?: TelemetryTracker;
  workerId?: string;
  workerName?: string;
  tags?: string[];
  maxConcurrency?: number;
  useWakeLock?: boolean;
  heartbeatIntervalMs?: number;
  pollMinBackoffMs?: number;
  pollMaxBackoffMs?: number;
  defaultTaskTimeoutMs?: number;
  maxActivityEntries?: number;
  runBenchmarkOnProbe?: boolean;
  probeFn?: (opts?: CapabilityProbeOptions) => Promise<DeviceCapabilities>;
  onActivity?: (entry: ActivityEntry) => void;
  now?: () => number;
}

interface ActiveLane {
  task: TaskRecord;
  leaseToken: string;
  leaseExpiresAt: number;
  abortController: AbortController;
  progress: number;
  progressMessage?: string;
  startedAt: number;
  isGpu: boolean;
  done: Promise<void>;
}

const DEFAULT_HEARTBEAT_INTERVAL_MS = 15_000;
const DEFAULT_POLL_MIN_BACKOFF_MS = 500;
const DEFAULT_POLL_MAX_BACKOFF_MS = 3_000;
const DEFAULT_TASK_TIMEOUT_MS = 60_000;
const DEFAULT_MAX_ACTIVITY_ENTRIES = 200;

function normalizeTags(tags: string[]): string[] {
  const seen = new Set<string>();
  const result: string[] = [];
  for (const raw of tags) {
    const trimmed = raw.trim();
    if (trimmed.length === 0) {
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

function isGpuTask(task: TaskRecord): boolean {
  return (
    task.executor === 'webgpu-compute' ||
    task.requirements?.webgpu === true ||
    task.requirements?.shaderF16 === true
  );
}

function isNonRetryableError(err: unknown): boolean {
  if (typeof err === 'object' && err !== null && 'retryable' in err) {
    return (err as { retryable?: unknown }).retryable === false;
  }
  return false;
}

function clampProgress(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.max(0, Math.min(1, value));
}

function getExecutorFromRegistry(
  registry: ExecutorRegistry,
  task: TaskRecord
): RunnableExecutor {
  const resolved = registry.get(task.executor);
  if (!resolved) {
    throw new Error(`No executor registered for kind "${task.executor}"`);
  }
  return resolved as RunnableExecutor;
}

/**
 * Browser volunteer node managing capability probing, coordinator registration,
 * SSE wakeups, lease heartbeats, multi-lane task scheduling, and clean teardown.
 */
export class VolunteerNode {
  private readonly client: GridClient;
  private readonly registry: ExecutorRegistry;
  private readonly cache: OpfsAssetCache;
  private readonly wakeLock: WakeLockManager;
  private readonly telemetry: TelemetryTracker;
  private readonly workerName?: string;
  private readonly useWakeLock: boolean;
  private readonly heartbeatIntervalMs: number;
  private readonly pollMinBackoffMs: number;
  private readonly pollMaxBackoffMs: number;
  private readonly defaultTaskTimeoutMs: number;
  private readonly maxActivityEntries: number;
  private readonly runBenchmarkOnProbe: boolean;
  private readonly probeFn: (opts?: CapabilityProbeOptions) => Promise<DeviceCapabilities>;
  private readonly onActivityCallback?: (entry: ActivityEntry) => void;
  private readonly now: () => number;

  private state: VolunteerState = 'idle';
  private worker: WorkerRecord | null = null;
  private workerId?: string;
  private capabilities: DeviceCapabilities | null = null;
  private initialTags: string[];
  private customTags: string[] | null = null;
  private maxConcurrency: number;
  private sseConnected = false;
  private lastError: string | null = null;

  private readonly activeLanes = new Map<string, ActiveLane>();
  private readonly listeners = new Set<VolunteerStateListener>();
  private readonly activity: ActivityEntry[] = [];
  private activitySeq = 0;

  private unsubscribeSse: (() => void) | null = null;
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;
  private heartbeatInFlight = false;
  private pollTimer: ReturnType<typeof setTimeout> | null = null;
  private currentBackoffMs: number;
  private isClaiming = false;
  private pumpPending = false;
  private beforeUnloadAttached = false;

  private subscribePromise: Promise<WorkerRecord> | null = null;
  private drainPromise: Promise<void> | null = null;
  private resolveDrain: (() => void) | null = null;
  private stopRequested = false;

  private readonly handleBeforeUnload = (): void => {
    this.sendOfflineBeacon();
  };

  constructor(opts: VolunteerNodeOptions) {
    this.client = opts.client;
    this.registry = opts.registry ?? createDefaultRegistry();
    this.cache = opts.cache ?? new OpfsAssetCache();
    this.wakeLock = opts.wakeLock ?? new WakeLockManager();
    this.telemetry = opts.telemetry ?? new TelemetryTracker();
    this.workerId = opts.workerId;
    this.workerName = opts.workerName;
    this.initialTags = normalizeTags(opts.tags ?? []);
    this.maxConcurrency = Math.max(1, Math.floor(opts.maxConcurrency ?? 1));
    this.useWakeLock = opts.useWakeLock ?? true;
    this.heartbeatIntervalMs = opts.heartbeatIntervalMs ?? DEFAULT_HEARTBEAT_INTERVAL_MS;
    this.pollMinBackoffMs = opts.pollMinBackoffMs ?? DEFAULT_POLL_MIN_BACKOFF_MS;
    this.pollMaxBackoffMs = Math.max(
      this.pollMinBackoffMs,
      opts.pollMaxBackoffMs ?? DEFAULT_POLL_MAX_BACKOFF_MS
    );
    this.defaultTaskTimeoutMs = opts.defaultTaskTimeoutMs ?? DEFAULT_TASK_TIMEOUT_MS;
    this.maxActivityEntries = Math.max(1, opts.maxActivityEntries ?? DEFAULT_MAX_ACTIVITY_ENTRIES);
    this.runBenchmarkOnProbe = opts.runBenchmarkOnProbe ?? true;
    this.probeFn = opts.probeFn ?? ((probeOpts) => probeCapabilities(probeOpts));
    this.onActivityCallback = opts.onActivity;
    this.now = opts.now ?? (() => Date.now());
    this.currentBackoffMs = this.pollMinBackoffMs;
  }

  getState(): VolunteerState {
    return this.state;
  }

  getWorker(): WorkerRecord | null {
    return this.worker;
  }

  getCapabilities(): DeviceCapabilities | null {
    return this.capabilities;
  }

  getMaxConcurrency(): number {
    return this.maxConcurrency;
  }

  getTags(): string[] {
    if (this.customTags !== null) {
      return [...this.customTags];
    }
    if (this.capabilities) {
      return [...this.capabilities.tags];
    }
    return [...this.initialTags];
  }

  getSseConnected(): boolean {
    return this.sseConnected;
  }

  getActiveTasks(): TaskRecord[] {
    return Array.from(this.activeLanes.values(), (lane) => lane.task);
  }

  getActivity(): ActivityEntry[] {
    return [...this.activity];
  }

  getSnapshot(): VolunteerNodeSnapshot {
    let gpuActiveCount = 0;
    let cpuActiveCount = 0;
    const activeTasks: TaskRecord[] = [];
    for (const lane of this.activeLanes.values()) {
      activeTasks.push(lane.task);
      if (lane.isGpu) {
        gpuActiveCount += 1;
      } else {
        cpuActiveCount += 1;
      }
    }

    return {
      state: this.state,
      worker: this.worker,
      capabilities: this.capabilities,
      activeTasks,
      gpuActiveCount,
      cpuActiveCount,
      maxConcurrency: this.maxConcurrency,
      tags: this.getTags(),
      sseConnected: this.sseConnected,
      wakeLockActive: this.wakeLock.isActive(),
      lastError: this.lastError,
      activity: [...this.activity],
      telemetry: this.telemetry.getSnapshot()
    };
  }

  onStateChange(listener: VolunteerStateListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  async subscribe(): Promise<WorkerRecord> {
    if (this.state === 'running' && this.worker) {
      return this.worker;
    }
    if (this.subscribePromise) {
      return this.subscribePromise;
    }
    if (this.state === 'paused' && this.worker) {
      await this.resume();
      return this.worker;
    }

    this.stopRequested = false;
    this.lastError = null;
    this.setState('subscribing');

    const promise = this.performSubscribe().finally(() => {
      this.subscribePromise = null;
    });
    this.subscribePromise = promise;
    return promise;
  }

  pause(): void {
    if (this.state === 'idle' || this.state === 'paused') {
      return;
    }
    this.clearPollTimer();
    if (this.useWakeLock) {
      void this.wakeLock.disable().catch(() => {});
    }
    this.setState('paused');
    this.recordActivity('info', 'Volunteer paused; active tasks will finish');
  }

  async resume(): Promise<void> {
    if (this.state === 'running') {
      return;
    }
    if (this.state === 'idle' || this.state === 'error' || !this.worker) {
      await this.subscribe();
      return;
    }
    if (this.state !== 'paused') {
      return;
    }

    if (this.useWakeLock) {
      await this.tryEnableWakeLock();
    }
    this.currentBackoffMs = this.pollMinBackoffMs;
    this.setState('running');
    this.recordActivity('info', 'Volunteer resumed');
    this.schedulePump(0);
  }

  async drainAndStop(): Promise<void> {
    if (this.state === 'idle') {
      return;
    }
    if (this.drainPromise) {
      return this.drainPromise;
    }

    this.clearPollTimer();
    this.setState('draining');
    this.recordActivity(
      'info',
      this.activeLanes.size > 0
        ? `Draining ${this.activeLanes.size} active task(s) before stopping`
        : 'Stopping volunteer node'
    );

    if (this.activeLanes.size === 0 && !this.isClaiming) {
      await this.finalizeShutdown(true);
      return;
    }

    this.drainPromise = new Promise<void>((resolve) => {
      this.resolveDrain = resolve;
    });
    return this.drainPromise;
  }

  async stopNow(): Promise<void> {
    this.stopRequested = true;
    this.clearPollTimer();

    const lanes = Array.from(this.activeLanes.values());
    if (lanes.length > 0) {
      this.recordActivity('warn', `Aborting ${lanes.length} active task(s) immediately`);
      for (const lane of lanes) {
        lane.abortController.abort(new Error('Volunteer stopped'));
      }
      await Promise.allSettled(lanes.map((lane) => lane.done));
    }

    await this.finalizeShutdown(true);
  }

  setMaxConcurrency(n: number): void {
    const clamped = Number.isFinite(n) ? Math.max(1, Math.floor(n)) : 1;
    if (clamped === this.maxConcurrency) {
      return;
    }
    this.maxConcurrency = clamped;
    this.recordActivity('info', `Max concurrency set to ${clamped}`);
    this.emitState();

    if (this.state === 'running' && this.activeLanes.size < this.maxConcurrency) {
      this.schedulePump(0);
    }
  }

  setTags(tags: string[]): void {
    const normalized = normalizeTags(tags);
    this.customTags = normalized;
    if (this.capabilities) {
      this.capabilities = {
        ...this.capabilities,
        tags: [...normalized]
      };
    }
    this.recordActivity('info', `Tags updated: ${normalized.join(', ') || '(none)'}`);
    this.emitState();

    if (this.worker && this.capabilities && this.state !== 'idle') {
      void this.client
        .heartbeat(this.worker.id, { capabilities: this.capabilities })
        .catch((err: unknown) => {
          this.recordActivity(
            'warn',
            'Failed to sync updated tags with coordinator',
            { error: errorToString(err) }
          );
        });
    }
  }

  async refreshCapabilities(runBenchmark = false): Promise<DeviceCapabilities> {
    const probed = await this.probeFn({ runBenchmark });
    const mergedTags =
      this.customTags !== null
        ? [...this.customTags]
        : normalizeTags([...probed.tags, ...this.initialTags]);

    const nextCaps: DeviceCapabilities = {
      ...probed,
      tags: mergedTags
    };
    this.capabilities = nextCaps;
    this.recordActivity(
      'info',
      runBenchmark
        ? 'Capabilities and benchmark refreshed'
        : 'Capabilities refreshed'
    );

    if (this.worker && this.state !== 'idle') {
      try {
        const res = await this.client.heartbeat(this.worker.id, {
          capabilities: nextCaps
        });
        this.worker = res.worker;
      } catch (err) {
        this.recordActivity(
          'warn',
          'Failed to report refreshed capabilities to coordinator',
          { error: errorToString(err) }
        );
      }
    }

    this.emitState();
    return nextCaps;
  }

  private async performSubscribe(): Promise<WorkerRecord> {
    let probed: DeviceCapabilities;
    try {
      probed = await this.probeFn({ runBenchmark: this.runBenchmarkOnProbe });
    } catch (err) {
      const msg = errorToString(err);
      this.lastError = msg;
      this.setState('error');
      this.recordActivity('error', `Capability probe failed: ${msg}`, { error: msg });
      throw err;
    }

    const mergedTags =
      this.customTags !== null
        ? [...this.customTags]
        : normalizeTags([...probed.tags, ...this.initialTags]);

    const capabilities: DeviceCapabilities = {
      ...probed,
      tags: mergedTags
    };
    this.capabilities = capabilities;

    let worker: WorkerRecord;
    try {
      worker = await this.client.register({
        id: this.workerId,
        name: this.workerName,
        capabilities
      });
    } catch (err) {
      const msg = errorToString(err);
      this.lastError = msg;
      this.setState('error');
      this.recordActivity('error', `Worker registration failed: ${msg}`, { error: msg });
      throw err;
    }

    this.worker = worker;
    this.workerId = worker.id;

    if (this.stopRequested) {
      await this.safeSetOffline(worker.id);
      this.setState('idle');
      return worker;
    }

    this.attachBeforeUnload();

    if (this.useWakeLock) {
      await this.tryEnableWakeLock();
    }

    this.startSse();
    this.startHeartbeat();

    this.currentBackoffMs = this.pollMinBackoffMs;
    this.setState('running');
    this.recordActivity('info', `Subscribed as worker "${worker.id}"`);
    this.schedulePump(0);
    return worker;
  }

  private async tryEnableWakeLock(): Promise<void> {
    try {
      await this.wakeLock.enable();
    } catch (err) {
      this.recordActivity('warn', 'Could not acquire screen wake lock', {
        error: errorToString(err)
      });
    }
  }

  private startSse(): void {
    if (this.unsubscribeSse) {
      this.unsubscribeSse();
      this.unsubscribeSse = null;
    }

    this.unsubscribeSse = this.client.subscribeEvents(
      (ev) => this.handleGridEvent(ev),
      (connected) => {
        if (this.sseConnected !== connected) {
          this.sseConnected = connected;
          this.emitState();
        }
      }
    );
  }

  private handleGridEvent(ev: GridEvent): void {
    const eventType = (ev as { type: string }).type;
    if (
      eventType === 'job.created' ||
      eventType === 'task.queued' ||
      eventType === 'task.requeued'
    ) {
      if (this.state === 'running') {
        this.currentBackoffMs = this.pollMinBackoffMs;
        this.schedulePump(0);
      }
      return;
    }

    if (eventType === 'task.cancelled') {
      const data = ev.data as { taskId?: string };
      if (data?.taskId) {
        const lane = this.activeLanes.get(data.taskId);
        if (lane) {
          this.recordActivity('warn', `Task "${lane.task.key}" cancelled by coordinator`, {
            taskId: lane.task.id,
            jobId: lane.task.jobId
          });
          lane.abortController.abort(new Error('Task cancelled by coordinator'));
        }
      }
    }
  }

  private startHeartbeat(): void {
    this.stopHeartbeat();
    this.heartbeatTimer = setInterval(() => {
      void this.sendHeartbeat();
    }, this.heartbeatIntervalMs);
  }

  private stopHeartbeat(): void {
    if (this.heartbeatTimer !== null) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  private async sendHeartbeat(): Promise<void> {
    if (!this.worker || this.heartbeatInFlight || this.state === 'idle') {
      return;
    }

    this.heartbeatInFlight = true;
    const workerId = this.worker.id;

    try {
      const lanes = Array.from(this.activeLanes.values());
      if (lanes.length === 0) {
        const res = await this.client.heartbeat(
          workerId,
          this.capabilities ? { capabilities: this.capabilities } : undefined
        );
        this.worker = res.worker;
        return;
      }

      for (const lane of lanes) {
        const body: {
          capabilities?: DeviceCapabilities;
          leaseToken: string;
          progress: number;
          progressMessage?: string;
        } = {
          leaseToken: lane.leaseToken,
          progress: lane.progress
        };
        if (lane.progressMessage !== undefined) {
          body.progressMessage = lane.progressMessage;
        }
        if (this.capabilities) {
          body.capabilities = this.capabilities;
        }

        const res = await this.client.heartbeat(workerId, body);
        this.worker = res.worker;
        if (res.leaseExpiresAt !== undefined) {
          lane.leaseExpiresAt = res.leaseExpiresAt;
        }
      }
    } catch (err) {
      this.recordActivity('warn', 'Heartbeat failed', { error: errorToString(err) });
    } finally {
      this.heartbeatInFlight = false;
    }
  }

  private clearPollTimer(): void {
    if (this.pollTimer !== null) {
      clearTimeout(this.pollTimer);
      this.pollTimer = null;
    }
  }

  private schedulePump(delayMs: number): void {
    if (this.state !== 'running') {
      return;
    }
    this.clearPollTimer();

    if (delayMs <= 0) {
      if (this.isClaiming) {
        this.pumpPending = true;
        return;
      }
      void this.pumpLoop();
      return;
    }

    this.pollTimer = setTimeout(() => {
      this.pollTimer = null;
      void this.pumpLoop();
    }, delayMs);
  }

  private async pumpLoop(): Promise<void> {
    if (this.isClaiming || this.state !== 'running' || !this.worker) {
      return;
    }

    if (this.activeLanes.size >= this.maxConcurrency) {
      return;
    }

    this.isClaiming = true;
    const workerId = this.worker.id;
    let claimedAny = false;
    let shouldBackoff = false;

    try {
      while (
        this.state === 'running' &&
        !this.stopRequested &&
        this.activeLanes.size < this.maxConcurrency
      ) {
        let grant: LeaseGrant | null;
        try {
          grant = await this.client.claimTask(workerId);
        } catch (err) {
          this.recordActivity('warn', 'Task claim failed; backing off', {
            error: errorToString(err)
          });
          shouldBackoff = true;
          break;
        }

        if (!grant) {
          shouldBackoff = true;
          break;
        }

        // If state changed while claim HTTP request was in flight, release the lease immediately.
        if (this.state !== 'running' || this.stopRequested) {
          await this.safeFailTask(
            workerId,
            grant.leaseToken,
            'Worker stopped accepting tasks before execution started',
            true,
            0
          );
          break;
        }

        claimedAny = true;
        this.currentBackoffMs = this.pollMinBackoffMs;
        this.launchLane(grant);
      }
    } finally {
      this.isClaiming = false;
    }

    const postState = this.getState();
    if (postState === 'draining' && this.activeLanes.size === 0) {
      await this.finalizeShutdown(true);
      return;
    }

    if (postState !== 'running') {
      return;
    }

    if (this.pumpPending && this.activeLanes.size < this.maxConcurrency) {
      this.pumpPending = false;
      this.schedulePump(0);
      return;
    }
    this.pumpPending = false;

    if (shouldBackoff && this.activeLanes.size < this.maxConcurrency) {
      const delay = this.currentBackoffMs;
      this.currentBackoffMs = Math.min(this.currentBackoffMs * 2, this.pollMaxBackoffMs);
      this.schedulePump(delay);
    } else if (!claimedAny && this.activeLanes.size < this.maxConcurrency) {
      this.schedulePump(this.currentBackoffMs);
    }
  }

  private launchLane(grant: LeaseGrant): void {
    const workerId = this.worker?.id;
    if (!workerId) {
      return;
    }

    const abortController = new AbortController();
    const lane: ActiveLane = {
      task: grant.task,
      leaseToken: grant.leaseToken,
      leaseExpiresAt: grant.leaseExpiresAt,
      abortController,
      progress: 0,
      startedAt: this.now(),
      isGpu: isGpuTask(grant.task),
      done: Promise.resolve()
    };

    this.activeLanes.set(grant.task.id, lane);
    this.telemetry.setActiveLanes(this.activeLanes.size);
    this.recordActivity('info', `Claimed task "${grant.task.key}"`, {
      taskId: grant.task.id,
      jobId: grant.task.jobId
    });
    this.emitState();

    lane.done = this.executeLane(workerId, lane);
  }

  private async executeLane(workerId: string, lane: ActiveLane): Promise<void> {
    const { task, leaseToken } = lane;

    try {
      const executor = getExecutorFromRegistry(this.registry, task);
      const capabilities = this.capabilities;
      if (!capabilities) {
        throw new Error('Device capabilities are not initialized');
      }

      const fetchAsset = async (assetOrId: AssetRef | string): Promise<ArrayBuffer> => {
        const asset =
          typeof assetOrId === 'string'
            ? task.assets.find((item) => item.id === assetOrId)
            : assetOrId;
        if (!asset) {
          throw new Error(`Asset "${String(assetOrId)}" not found on task "${task.id}"`);
        }
        return this.cache.getOrFetch(asset);
      };

      const ctx: ExecutorContext = {
        task,
        capabilities,
        fetchAsset,
        reportProgress: (progress: number, message?: string) => {
          lane.progress = clampProgress(progress);
          if (message !== undefined) {
            lane.progressMessage = message;
          }
          task.progress = lane.progress;
          if (message !== undefined) {
            task.progressMessage = message;
          }
          this.emitState();
        },
        signal: lane.abortController.signal
      };

      const timeoutMs =
        task.timeoutMs > 0 ? task.timeoutMs : this.defaultTaskTimeoutMs;

      const result = await runTaskWithTimeout(executor, task, ctx, timeoutMs);
      const durationMs = Math.max(0, this.now() - lane.startedAt);

      this.telemetry.recordTaskCompleted(durationMs);
      this.telemetry.sample();

      try {
        await this.client.completeTask({
          workerId,
          leaseToken,
          result,
          durationMs
        });
        this.recordActivity(
          'success',
          `Completed task "${task.key}" in ${Math.round(durationMs)}ms`,
          {
            taskId: task.id,
            jobId: task.jobId,
            durationMs
          }
        );
      } catch (submitErr) {
        this.recordActivity(
          'error',
          `Failed to submit result for task "${task.key}"`,
          {
            taskId: task.id,
            jobId: task.jobId,
            durationMs,
            error: errorToString(submitErr)
          }
        );
      }
    } catch (err) {
      const durationMs = Math.max(0, this.now() - lane.startedAt);
      const message = errorToString(err);
      const isAbort = err instanceof TaskAbortedError;
      const isTimeout = err instanceof TaskTimeoutError;
      const retryable = isAbort || isTimeout || !isNonRetryableError(err);

      this.telemetry.recordTaskFailed(durationMs);
      this.telemetry.sample();
      await this.safeFailTask(workerId, leaseToken, message, retryable, durationMs);

      this.recordActivity(
        isAbort ? 'warn' : 'error',
        isTimeout
          ? `Task "${task.key}" timed out after ${err.timeoutMs}ms`
          : isAbort
            ? `Task "${task.key}" aborted`
            : `Task "${task.key}" failed: ${message}`,
        {
          taskId: task.id,
          jobId: task.jobId,
          durationMs,
          error: message
        }
      );
    } finally {
      this.activeLanes.delete(task.id);
      this.telemetry.setActiveLanes(this.activeLanes.size);
      this.emitState();

      if (this.state === 'draining' && this.activeLanes.size === 0 && !this.isClaiming) {
        await this.finalizeShutdown(true);
      } else if (this.state === 'running' && !this.isClaiming) {
        this.schedulePump(0);
      }
    }
  }

  private async safeFailTask(
    workerId: string,
    leaseToken: string,
    error: string,
    retryable: boolean,
    durationMs: number
  ): Promise<void> {
    try {
      await this.client.failTask({
        workerId,
        leaseToken,
        error,
        retryable,
        durationMs
      });
    } catch (err) {
      this.recordActivity('warn', 'Failed to report task failure to coordinator', {
        error: errorToString(err)
      });
    }
  }

  private async safeSetOffline(workerId: string): Promise<void> {
    try {
      await this.client.setOffline(workerId);
    } catch (err) {
      this.recordActivity('warn', 'Failed to mark worker offline cleanly', {
        error: errorToString(err)
      });
    }
  }

  private async finalizeShutdown(notifyCoordinator: boolean): Promise<void> {
    this.clearPollTimer();
    this.stopHeartbeat();

    if (this.unsubscribeSse) {
      this.unsubscribeSse();
      this.unsubscribeSse = null;
    }
    this.sseConnected = false;

    this.detachBeforeUnload();

    if (this.useWakeLock) {
      await this.wakeLock.disable().catch(() => {});
    }

    const workerId = this.worker?.id;
    if (notifyCoordinator && workerId) {
      await this.safeSetOffline(workerId);
    }

    this.worker = null;
    this.setState('idle');

    if (this.resolveDrain) {
      const resolve = this.resolveDrain;
      this.resolveDrain = null;
      this.drainPromise = null;
      resolve();
    }
  }

  private attachBeforeUnload(): void {
    if (
      this.beforeUnloadAttached ||
      typeof window === 'undefined' ||
      typeof window.addEventListener !== 'function'
    ) {
      return;
    }
    window.addEventListener('beforeunload', this.handleBeforeUnload);
    this.beforeUnloadAttached = true;
  }

  private detachBeforeUnload(): void {
    if (
      !this.beforeUnloadAttached ||
      typeof window === 'undefined' ||
      typeof window.removeEventListener !== 'function'
    ) {
      return;
    }
    window.removeEventListener('beforeunload', this.handleBeforeUnload);
    this.beforeUnloadAttached = false;
  }

  private sendOfflineBeacon(): void {
    const workerId = this.worker?.id;
    if (!workerId || this.state === 'idle') {
      return;
    }
    if (typeof navigator === 'undefined' || typeof navigator.sendBeacon !== 'function') {
      return;
    }

    const url = this.client.getOfflineUrl(workerId);
    const payload =
      typeof Blob === 'function'
        ? new Blob([JSON.stringify({ workerId })], { type: 'application/json' })
        : JSON.stringify({ workerId });
    try {
      navigator.sendBeacon(url, payload);
    } catch {
      // Ignore beacon errors during unload.
    }
  }

  private setState(next: VolunteerState): void {
    this.state = next;
    this.emitState();
  }

  private emitState(): void {
    if (this.listeners.size === 0) {
      return;
    }
    const snapshot = this.getSnapshot();
    for (const listener of this.listeners) {
      listener(this.state, snapshot);
    }
  }

  private recordActivity(
    level: ActivityLevel,
    message: string,
    extra: Partial<Pick<ActivityEntry, 'taskId' | 'jobId' | 'durationMs' | 'error'>> = {}
  ): void {
    this.activitySeq += 1;
    const entry: ActivityEntry = {
      id: `act-${this.activitySeq}`,
      timestamp: this.now(),
      level,
      message,
      ...extra
    };
    this.activity.push(entry);
    if (this.activity.length > this.maxActivityEntries) {
      this.activity.splice(0, this.activity.length - this.maxActivityEntries);
    }
    this.onActivityCallback?.(entry);
  }
}

function errorToString(err: unknown): string {
  if (err instanceof Error) {
    return err.message;
  }
  return String(err);
}
