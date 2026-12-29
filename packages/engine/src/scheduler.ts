import {
  isGpuTask,
  type AssetRef,
  type DeviceCapabilities,
  type GridEvent,
  type LeaseGrant,
  type LiveTaskLogSnapshot,
  type LiveWorkerVitals,
  type RunnerPerformanceTelemetry,
  type TaskCheckpointSubmission,
  type TaskGoalTelemetry,
  type TaskRecord,
  type TelemetryPullRequest,
  type WorkerLiveTelemetrySnapshot,
  type WorkerLogEntry,
  type WorkerLogLevel,
  type WorkerLogStream,
  type WorkerRecord
} from '@tabgrid/protocol';
import {
  applyWebgpuQuarantine,
  classifyWebGpuFailure,
  isConstrainedBrowser,
  probeCapabilities,
  resolveBrowserMaxAssetBytes
} from './capabilities.js';
import {
  GridClientError,
  type ClaimTaskOptions,
  type GridClient,
  type HeartbeatBody,
  type SaveCheckpointResponse
} from './client.js';
import {
  createDefaultRegistry,
  dispatchNormalizedLog,
  type ExecutorContext,
  type ExecutorRegistry
} from './executors/index.js';
import type {
  LiveTaskSnapshotProvider,
  ReportGoalInput,
  SaveCheckpointOptions
} from './executors/types.js';
import { GpuExclusiveLock } from './gpu_lock.js';
import { AssetSizeLimitError, OpfsAssetCache } from './opfs_cache.js';
import { yieldToPaint } from './paint_yield.js';
import {
  GoalProgressTracker,
  TelemetryTracker,
  WorkerLogRingBuffer,
  getCachedBrowserBattery,
  onBrowserBatteryChange,
  sampleBrowserBattery,
  type BrowserBatterySnapshot
} from './telemetry.js';
import { WakeLockManager, type WakeLockState } from './wake_lock.js';
import {
  runTaskWithTimeout,
  TaskAbortedError,
  TaskTimeoutError,
  type RunnableExecutor
} from './worker_host.js';

export const IOS_MEMORY_BUDGET_ERROR_CODE = 'IOS_MEMORY_BUDGET_EXCEEDED';
export const BROWSER_MEMORY_BUDGET_ERROR_CODE = 'BROWSER_MEMORY_BUDGET_EXCEEDED';

/**
 * Retryable non-fatal error thrown when a task's declared or fetched assets
 * exceed an iOS/iPadOS worker's per-tab safe memory budget.
 */
export class IosMemoryBudgetError extends Error {
  readonly code = IOS_MEMORY_BUDGET_ERROR_CODE;
  readonly retryable = true;

  constructor(message: string) {
    super(
      message.startsWith(`${IOS_MEMORY_BUDGET_ERROR_CODE}:`)
        ? message
        : `${IOS_MEMORY_BUDGET_ERROR_CODE}: ${message}`
    );
    this.name = 'IosMemoryBudgetError';
  }
}

/**
 * Retryable non-fatal error thrown when a task's declared or fetched assets
 * exceed a constrained browser worker's safe memory budget (e.g. Steam Deck / low-GPU Linux).
 */
export class BrowserMemoryBudgetError extends Error {
  readonly code = BROWSER_MEMORY_BUDGET_ERROR_CODE;
  readonly retryable = true;

  constructor(message: string) {
    super(
      message.startsWith(`${BROWSER_MEMORY_BUDGET_ERROR_CODE}:`)
        ? message
        : `${BROWSER_MEMORY_BUDGET_ERROR_CODE}: ${message}`
    );
    this.name = 'BrowserMemoryBudgetError';
  }
}

function createMemoryBudgetError(platform: string, detail: string): Error {
  return platform.trim().toLowerCase() === 'ios'
    ? new IosMemoryBudgetError(detail)
    : new BrowserMemoryBudgetError(detail);
}

export type VolunteerState =
  | 'idle'
  | 'subscribing'
  | 'running'
  | 'reconnecting'
  | 'draining'
  | 'paused'
  | 'error';

export type ConnectionState = 'connected' | 'reconnecting' | 'disconnected';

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
  connectionState: ConnectionState;
  worker: WorkerRecord | null;
  capabilities: DeviceCapabilities | null;
  activeTasks: TaskRecord[];
  gpuActiveCount: number;
  cpuActiveCount: number;
  maxConcurrency: number;
  tags: string[];
  sseConnected: boolean;
  wakeLockActive: boolean;
  wakeLockNeedsGesture?: boolean;
  freezeBackpressureActive?: boolean;
  lowBatteryPaused?: boolean;
  webgpuQuarantined?: boolean;
  lastError: string | null;
  lastGoal?: TaskGoalTelemetry;
  lastTelemetry?: RunnerPerformanceTelemetry;
  reconnectAttempts: number;
  lastTaskId?: string;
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

export interface LiveVitalsSampleContext {
  baseTelemetry: RunnerPerformanceTelemetry;
  activeTaskIds: string[];
  childPid?: number;
  childCommand?: string;
}

export interface VolunteerNodeOptions {
  client: GridClient;
  authToken?: string;
  registry?: ExecutorRegistry;
  cache?: OpfsAssetCache;
  wakeLock?: WakeLockManager;
  telemetry?: TelemetryTracker;
  workerId?: string;
  workerName?: string;
  tags?: string[];
  maxConcurrency?: number;
  gpuConcurrency?: number;
  gpuExclusiveLock?: GpuExclusiveLock;
  useWakeLock?: boolean;
  externalEvents?: boolean;
  captureConsole?: boolean;
  heartbeatIntervalMs?: number;
  busyHeartbeatMs?: number;
  maxMissedHeartbeats?: number;
  reconnectBaseMs?: number;
  reconnectMaxMs?: number;
  pollMinBackoffMs?: number;
  pollMaxBackoffMs?: number;
  defaultTaskTimeoutMs?: number;
  maxActivityEntries?: number;
  eventLoopLagCheckIntervalMs?: number;
  eventLoopLagTripMs?: number;
  eventLoopLagRecoverMs?: number;
  lagNow?: () => number;
  /** Grace window (ms) keeping active `command` lanes alive during brief disconnects (default 120_000). */
  commandReconnectGraceMs?: number;
  /** Unplugged battery percentage below which new task claims pause automatically (default 20 on mobile/browser). */
  pauseOnLowBatteryPct?: number | false;
  /** Optional battery status sampler hook (defaults to navigator.getBattery()). */
  getBattery?: () => Promise<BrowserBatterySnapshot | null> | BrowserBatterySnapshot | null;
  runBenchmarkOnProbe?: boolean;
  probeFn?: (opts?: CapabilityProbeOptions) => Promise<DeviceCapabilities>;
  sampleLiveVitals?: (
    ctx: LiveVitalsSampleContext
  ) => Promise<LiveWorkerVitals> | LiveWorkerVitals;
  onActivity?: (entry: ActivityEntry) => void;
  onWakeLockChange?: (state: WakeLockState) => void;
  onReloadRequest?: (data: {
    workerId?: string;
    reason?: string;
    buildVersion?: string;
    mode?: 'soft' | 'hard';
  }) => void;
  onHardReload?: (data: {
    workerId?: string;
    reason?: string;
    buildVersion?: string;
    mode: 'hard';
  }) => void | Promise<void>;
  now?: () => number;
}

interface ActiveLane {
  task: TaskRecord;
  leaseToken: string;
  leaseExpiresAt: number;
  abortController: AbortController;
  progress: number;
  progressMessage?: string;
  goalTracker: GoalProgressTracker;
  lastGoal?: TaskGoalTelemetry;
  nextCheckpointSeq: number;
  abortedForDisconnect: boolean;
  abortedForCancel: boolean;
  startedAt: number;
  isGpu: boolean;
  done: Promise<void>;
}

const DEFAULT_HEARTBEAT_INTERVAL_MS = 15_000;
const DEFAULT_BUSY_HEARTBEAT_MS = 5_000;
const DEFAULT_MAX_MISSED_HEARTBEATS = 2;
const DEFAULT_RECONNECT_BASE_MS = 1_000;
const DEFAULT_RECONNECT_MAX_MS = 15_000;
const DEFAULT_POLL_MIN_BACKOFF_MS = 500;
const DEFAULT_POLL_MAX_BACKOFF_MS = 3_000;
const DEFAULT_TASK_TIMEOUT_MS = 60_000;
const DEFAULT_MAX_ACTIVITY_ENTRIES = 200;
const DEFAULT_EVENT_LOOP_CHECK_INTERVAL_MS = 250;
const DEFAULT_EVENT_LOOP_LAG_TRIP_MS = 1_500;
const DEFAULT_EVENT_LOOP_LAG_RECOVER_MS = 250;
const DEFAULT_COMMAND_RECONNECT_GRACE_MS = 120_000;
const DEFAULT_LOW_BATTERY_PAUSE_PCT = 20;
const WEBGPU_DEVICE_LOST_WINDOW_MS = 60_000;
const WEBGPU_DEVICE_LOST_THRESHOLD = 2;
const DISCONNECT_ABORT_REASON = 'connection-lost';

type ConsoleSink = (level: WorkerLogLevel, line: string) => void;

const activeConsoleSinks = new Set<ConsoleSink>();
let savedConsoleMethods: {
  log: typeof console.log;
  warn: typeof console.warn;
  error: typeof console.error;
} | null = null;

function formatConsoleArg(arg: unknown): string {
  if (typeof arg === 'string') {
    return arg;
  }
  if (arg instanceof Error) {
    return arg.stack || arg.message || String(arg);
  }
  if (
    typeof arg === 'number' ||
    typeof arg === 'boolean' ||
    typeof arg === 'bigint' ||
    arg === null ||
    arg === undefined
  ) {
    return String(arg);
  }
  try {
    return JSON.stringify(arg);
  } catch {
    return String(arg);
  }
}

function registerConsoleSink(sink: ConsoleSink): () => void {
  if (typeof console === 'undefined') {
    return () => {};
  }
  activeConsoleSinks.add(sink);
  if (savedConsoleMethods === null && activeConsoleSinks.size > 0) {
    const origLog = console.log.bind(console);
    const origWarn = console.warn.bind(console);
    const origError = console.error.bind(console);
    savedConsoleMethods = { log: origLog, warn: origWarn, error: origError };
    const dispatch = (level: WorkerLogLevel, args: unknown[]): void => {
      if (activeConsoleSinks.size === 0) {
        return;
      }
      const line = args.map(formatConsoleArg).join(' ');
      if (!line) {
        return;
      }
      for (const s of activeConsoleSinks) {
        try {
          s(level, line);
        } catch {
          // Never interfere with console output.
        }
      }
    };
    console.log = (...args: unknown[]) => {
      origLog(...args);
      dispatch('info', args);
    };
    console.warn = (...args: unknown[]) => {
      origWarn(...args);
      dispatch('warn', args);
    };
    console.error = (...args: unknown[]) => {
      origError(...args);
      dispatch('error', args);
    };
  }
  return () => {
    activeConsoleSinks.delete(sink);
    if (activeConsoleSinks.size === 0 && savedConsoleMethods !== null) {
      console.log = savedConsoleMethods.log;
      console.warn = savedConsoleMethods.warn;
      console.error = savedConsoleMethods.error;
      savedConsoleMethods = null;
    }
  };
}

function isLiveWorkerState(state: VolunteerState): boolean {
  return (
    state === 'subscribing' ||
    state === 'running' ||
    state === 'paused' ||
    state === 'reconnecting'
  );
}

function isNetworkError(err: unknown): boolean {
  if (err instanceof GridClientError) {
    return err.status === 0 || err.status === 404 || err.status === 408 || err.status >= 500;
  }
  return true;
}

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

function isGpuExclusiveTask(task: TaskRecord): boolean {
  return (
    task.requirements?.gpuExclusive === true ||
    task.payload?.gpuExclusive === true
  );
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
  private readonly explicitCacheProvided: boolean;
  private readonly wakeLock: WakeLockManager;
  private readonly telemetry: TelemetryTracker;
  private readonly gpuExclusiveLock: GpuExclusiveLock;
  private workerName?: string;
  private useWakeLock: boolean;
  private readonly externalEvents: boolean;
  private readonly heartbeatIntervalMs: number;
  private readonly busyHeartbeatMs: number;
  private readonly maxMissedHeartbeats: number;
  private readonly reconnectBaseMs: number;
  private readonly reconnectMaxMs: number;
  private readonly pollMinBackoffMs: number;
  private readonly pollMaxBackoffMs: number;
  private readonly defaultTaskTimeoutMs: number;
  private readonly maxActivityEntries: number;
  private readonly eventLoopLagCheckIntervalMs: number;
  private readonly eventLoopLagTripMs: number;
  private readonly eventLoopLagRecoverMs: number;
  private readonly lagNow: () => number;
  private readonly commandReconnectGraceMs: number;
  private readonly pauseOnLowBatteryPctOption: number | false | undefined;
  private readonly getBatteryFn?: () =>
    | Promise<BrowserBatterySnapshot | null>
    | BrowserBatterySnapshot
    | null;
  private readonly runBenchmarkOnProbe: boolean;
  private readonly captureConsole: boolean;
  private readonly probeFn: (opts?: CapabilityProbeOptions) => Promise<DeviceCapabilities>;
  private readonly sampleLiveVitals?: (
    ctx: LiveVitalsSampleContext
  ) => Promise<LiveWorkerVitals> | LiveWorkerVitals;
  private readonly onActivityCallback?: (entry: ActivityEntry) => void;
  private readonly onWakeLockChange?: (state: WakeLockState) => void;
  private readonly onReloadRequest?: (data: {
    workerId?: string;
    reason?: string;
    buildVersion?: string;
    mode?: 'soft' | 'hard';
  }) => void;
  private readonly onHardReload?: (data: {
    workerId?: string;
    reason?: string;
    buildVersion?: string;
    mode: 'hard';
  }) => void | Promise<void>;
  private readonly now: () => number;

  private state: VolunteerState = 'idle';
  private connectionState: ConnectionState = 'disconnected';
  private worker: WorkerRecord | null = null;
  private workerId?: string;
  private capabilities: DeviceCapabilities | null = null;
  private initialTags: string[];
  private customTags: string[] | null = null;
  private maxConcurrency: number;
  private readonly explicitMaxConcurrency: boolean;
  private gpuConcurrency: number;
  private sseConnected = false;
  private freezeBackpressureActive = false;
  private lowBatteryPaused = false;
  private webgpuQuarantined = false;
  private webgpuDeviceLostTimestamps: number[] = [];
  private lastError: string | null = null;
  private lastGoal: TaskGoalTelemetry | undefined;
  private lastTelemetry: RunnerPerformanceTelemetry | undefined;
  private reconnectAttempts = 0;
  private lastTaskId: string | undefined;
  private preferredResumeTaskId: string | undefined;
  private consecutiveNetworkFailures = 0;

  private readonly activeLanes = new Map<string, ActiveLane>();
  private readonly liveTaskProviders = new Map<string, LiveTaskSnapshotProvider>();
  private readonly logBuffer: WorkerLogRingBuffer;
  private unregisterConsoleCapture: (() => void) | null = null;
  private readonly listeners = new Set<VolunteerStateListener>();
  private readonly activity: ActivityEntry[] = [];
  private activitySeq = 0;

  private unsubscribeSse: (() => void) | null = null;
  private unsubscribeBattery: (() => void) | null = null;
  private heartbeatTimer: ReturnType<typeof setTimeout> | null = null;
  private heartbeatInFlight = false;
  private eventLoopWatchdogTimer: ReturnType<typeof setTimeout> | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private commandGraceTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly reconnectWaiters = new Set<() => void>();
  private reconnectInFlight = false;
  private reconnectRequestedAfterInFlight = false;
  private reconnectSeq = 0;
  private pollTimer: ReturnType<typeof setTimeout> | null = null;
  private currentBackoffMs: number;
  private isClaiming = false;
  private pumpPending = false;
  private windowListenersAttached = false;

  private subscribePromise: Promise<WorkerRecord> | null = null;
  private subscribeEpoch = 0;
  private claimLoopSeq = 0;
  private shutdownPromise: Promise<void> | null = null;
  private drainPromise: Promise<void> | null = null;
  private resolveDrain: (() => void) | null = null;
  private stopRequested = false;
  private forceStopping = false;
  private pausedIntent = false;
  private drainingDisconnect = false;
  private lastCustomBattery: BrowserBatterySnapshot | null = null;
  private lastReportedAssetHashesKey = '';

  private readonly handleBeforeUnload = (): void => {
    this.sendOfflineBeacon();
  };

  private readonly handleOffline = (): void => {
    if (
      this.state === 'running' ||
      this.state === 'draining' ||
      this.state === 'paused'
    ) {
      this.enterReconnectingState('browser-offline');
    }
  };

  private readonly handleOnline = (): void => {
    if (this.state === 'reconnecting') {
      this.clearReconnectTimer();
      void this.attemptReconnect();
    }
  };

  constructor(opts: VolunteerNodeOptions) {
    this.client = opts.client;
    if (opts.authToken !== undefined && typeof this.client.setAuthToken === 'function') {
      this.client.setAuthToken(opts.authToken);
    }
    const baseUrl =
      typeof this.client.getBaseUrl === 'function' ? this.client.getBaseUrl() : undefined;
    this.registry = opts.registry ?? createDefaultRegistry({ baseUrl });
    this.explicitCacheProvided = Boolean(opts.cache);
    this.cache = opts.cache ?? new OpfsAssetCache({ baseUrl });
    this.wakeLock = opts.wakeLock ?? new WakeLockManager();
    this.telemetry = opts.telemetry ?? new TelemetryTracker({ now: opts.now });
    this.gpuExclusiveLock = opts.gpuExclusiveLock ?? new GpuExclusiveLock();
    this.workerId = opts.workerId;
    this.workerName = opts.workerName;
    this.initialTags = normalizeTags(opts.tags ?? []);
    this.explicitMaxConcurrency = opts.maxConcurrency !== undefined;
    this.maxConcurrency = Math.max(1, Math.floor(opts.maxConcurrency ?? 1));
    this.gpuConcurrency =
      opts.gpuConcurrency !== undefined && Number.isFinite(opts.gpuConcurrency)
        ? Math.max(0, Math.floor(opts.gpuConcurrency))
        : Number.POSITIVE_INFINITY;
    this.useWakeLock = opts.useWakeLock ?? true;
    this.externalEvents = opts.externalEvents ?? false;
    this.heartbeatIntervalMs = opts.heartbeatIntervalMs ?? DEFAULT_HEARTBEAT_INTERVAL_MS;
    this.busyHeartbeatMs = opts.busyHeartbeatMs ?? DEFAULT_BUSY_HEARTBEAT_MS;
    this.maxMissedHeartbeats = Math.max(
      1,
      Math.floor(opts.maxMissedHeartbeats ?? DEFAULT_MAX_MISSED_HEARTBEATS)
    );
    this.reconnectBaseMs = Math.max(1, opts.reconnectBaseMs ?? DEFAULT_RECONNECT_BASE_MS);
    this.reconnectMaxMs = Math.max(
      this.reconnectBaseMs,
      opts.reconnectMaxMs ?? DEFAULT_RECONNECT_MAX_MS
    );
    this.pollMinBackoffMs = opts.pollMinBackoffMs ?? DEFAULT_POLL_MIN_BACKOFF_MS;
    this.pollMaxBackoffMs = Math.max(
      this.pollMinBackoffMs,
      opts.pollMaxBackoffMs ?? DEFAULT_POLL_MAX_BACKOFF_MS
    );
    this.defaultTaskTimeoutMs = opts.defaultTaskTimeoutMs ?? DEFAULT_TASK_TIMEOUT_MS;
    this.maxActivityEntries = Math.max(1, opts.maxActivityEntries ?? DEFAULT_MAX_ACTIVITY_ENTRIES);
    this.eventLoopLagCheckIntervalMs =
      opts.eventLoopLagCheckIntervalMs !== undefined
        ? Math.max(0, opts.eventLoopLagCheckIntervalMs)
        : DEFAULT_EVENT_LOOP_CHECK_INTERVAL_MS;
    this.eventLoopLagTripMs =
      opts.eventLoopLagTripMs !== undefined && Number.isFinite(opts.eventLoopLagTripMs)
        ? Math.max(1, opts.eventLoopLagTripMs)
        : DEFAULT_EVENT_LOOP_LAG_TRIP_MS;
    this.eventLoopLagRecoverMs =
      opts.eventLoopLagRecoverMs !== undefined && Number.isFinite(opts.eventLoopLagRecoverMs)
        ? Math.max(1, opts.eventLoopLagRecoverMs)
        : DEFAULT_EVENT_LOOP_LAG_RECOVER_MS;
    this.now = opts.now ?? (() => Date.now());
    this.lagNow =
      opts.lagNow ??
      (() =>
        typeof globalThis.performance?.now === 'function'
          ? globalThis.performance.now()
          : this.now());
    this.commandReconnectGraceMs =
      opts.commandReconnectGraceMs !== undefined && Number.isFinite(opts.commandReconnectGraceMs)
        ? Math.max(0, opts.commandReconnectGraceMs)
        : DEFAULT_COMMAND_RECONNECT_GRACE_MS;
    this.pauseOnLowBatteryPctOption = opts.pauseOnLowBatteryPct;
    this.getBatteryFn = opts.getBattery;
    this.runBenchmarkOnProbe = opts.runBenchmarkOnProbe ?? true;
    this.captureConsole = opts.captureConsole ?? true;
    this.probeFn = opts.probeFn ?? ((probeOpts) => probeCapabilities(probeOpts));
    this.sampleLiveVitals = opts.sampleLiveVitals;
    this.logBuffer = new WorkerLogRingBuffer({ maxLines: 200, maxBytes: 16_384, now: opts.now });
    this.onActivityCallback = opts.onActivity;
    this.onWakeLockChange = opts.onWakeLockChange;
    this.onReloadRequest = opts.onReloadRequest;
    this.onHardReload = opts.onHardReload;
    this.currentBackoffMs = this.pollMinBackoffMs;
    if (typeof this.wakeLock.onStateChange === 'function') {
      this.wakeLock.onStateChange((state) => {
        this.onWakeLockChange?.(state);
        this.emitState();
      });
    }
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

  getGpuConcurrency(): number {
    return this.gpuConcurrency;
  }

  getGpuExclusiveLock(): GpuExclusiveLock {
    return this.gpuExclusiveLock;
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

  isFreezeBackpressureActive(): boolean {
    return this.freezeBackpressureActive;
  }

  isLowBatteryPaused(): boolean {
    return this.lowBatteryPaused;
  }

  isWebgpuQuarantined(): boolean {
    return this.webgpuQuarantined;
  }

  getWakeLockState(): WakeLockState {
    if (typeof this.wakeLock.getState === 'function') {
      return this.wakeLock.getState();
    }
    return {
      active: this.wakeLock.isActive(),
      needsGesture: false
    };
  }

  getActiveTasks(): TaskRecord[] {
    return Array.from(this.activeLanes.values(), (lane) => lane.task);
  }

  getActivity(): ActivityEntry[] {
    return [...this.activity];
  }

  getLogBufferEntries(taskId?: string): WorkerLogEntry[] {
    return this.logBuffer.getEntries(taskId);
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

    const wakeLockState = this.getWakeLockState();
    const snapshot: VolunteerNodeSnapshot = {
      state: this.state,
      connectionState: this.connectionState,
      worker: this.worker,
      capabilities: this.capabilities,
      activeTasks,
      gpuActiveCount,
      cpuActiveCount,
      maxConcurrency: this.maxConcurrency,
      tags: this.getTags(),
      sseConnected: this.sseConnected,
      wakeLockActive: wakeLockState.active,
      wakeLockNeedsGesture: wakeLockState.needsGesture,
      freezeBackpressureActive: this.freezeBackpressureActive,
      lowBatteryPaused: this.lowBatteryPaused,
      webgpuQuarantined: this.webgpuQuarantined,
      lastError: this.lastError,
      reconnectAttempts: this.reconnectAttempts,
      activity: [...this.activity],
      telemetry: this.telemetry.getSnapshot()
    };
    if (this.lastGoal !== undefined) {
      snapshot.lastGoal = this.lastGoal;
    }
    if (this.lastTelemetry !== undefined) {
      snapshot.lastTelemetry = this.lastTelemetry;
    }
    if (this.lastTaskId !== undefined) {
      snapshot.lastTaskId = this.lastTaskId;
    }
    return snapshot;
  }

  onStateChange(listener: VolunteerStateListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  async subscribe(): Promise<WorkerRecord> {
    if (this.state === 'draining') {
      throw new Error('Cannot subscribe while volunteer node is draining');
    }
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

    if (this.state === 'reconnecting') {
      this.clearReconnectTimer();
      this.clearCommandGraceTimer();
      this.resolveReconnectWaiters();
      this.reconnectRequestedAfterInFlight = false;
      this.reconnectInFlight = false;
      this.reconnectSeq += 1;
      this.subscribeEpoch += 1;
    }

    this.stopRequested = false;
    this.forceStopping = false;
    this.pausedIntent = false;
    this.drainingDisconnect = false;
    this.lastError = null;
    this.setState('subscribing');

    // Start wake lock synchronously BEFORE any await to preserve iOS/iPadOS user gesture.
    // Do NOT await this before transitioning to 'running': registration and task claiming
    // must never be blocked by screen wake-lock or media autoplay promises.
    if (this.useWakeLock) {
      void this.tryEnableWakeLock();
    }

    const promise = this.performSubscribe(this.useWakeLock).finally(() => {
      if (this.subscribePromise === promise) {
        this.subscribePromise = null;
      }
    });
    this.subscribePromise = promise;
    return promise;
  }

  pause(): void {
    if (this.state === 'idle' || this.state === 'draining') {
      return;
    }
    if (this.state === 'paused') {
      if (!this.pausedIntent) {
        this.pausedIntent = true;
        this.recordActivity('info', 'Volunteer paused manually; active tasks will finish');
        this.emitState();
      }
      return;
    }
    this.pausedIntent = true;
    this.clearPollTimer();
    this.clearReconnectTimer();
    this.stopEventLoopWatchdog();
    if (this.useWakeLock || this.wakeLock.isActive()) {
      void this.wakeLock.disable().catch(() => {});
    }
    this.setState('paused');
    this.recordActivity('info', 'Volunteer paused; active tasks will finish');
  }

  async resume(): Promise<void> {
    if (this.state === 'running') {
      this.pausedIntent = false;
      return;
    }
    if (this.state === 'idle' || this.state === 'error' || !this.worker) {
      this.pausedIntent = false;
      if (this.subscribePromise && this.useWakeLock) {
        void this.tryEnableWakeLock();
      }
      await this.subscribe();
      return;
    }
    if (this.state === 'reconnecting') {
      this.pausedIntent = false;
      this.clearReconnectTimer();
      if (this.reconnectInFlight) {
        this.reconnectRequestedAfterInFlight = true;
      } else {
        void this.attemptReconnect();
      }
      return;
    }
    if (this.state !== 'paused') {
      return;
    }

    this.pausedIntent = false;
    // Start wake lock synchronously BEFORE awaiting battery status so Safari
    // preserves transient user activation from the Resume tap.
    const startedWakeLock = this.useWakeLock;
    if (startedWakeLock) {
      void this.tryEnableWakeLock(true);
    }
    await this.evaluateBatteryStatus(false);
    if (this.stopRequested || this.state !== 'paused') {
      if (startedWakeLock && this.state === 'paused') {
        void this.wakeLock.disable().catch(() => {});
      }
      return;
    }
    if (this.lowBatteryPaused) {
      if (startedWakeLock) {
        void this.wakeLock.disable().catch(() => {});
      }
      this.recordActivity('info', 'Volunteer resume deferred (paused: low battery)');
      this.emitState();
      return;
    }

    if (this.connectionState !== 'connected') {
      if (startedWakeLock) {
        void this.wakeLock.disable().catch(() => {});
      }
      this.enterReconnectingState('resume-disconnected');
      this.clearReconnectTimer();
      if (this.reconnectInFlight) {
        this.reconnectRequestedAfterInFlight = true;
      } else {
        void this.attemptReconnect();
      }
      return;
    }

    if (
      this.stopRequested ||
      this.state !== 'paused' ||
      this.connectionState !== 'connected' ||
      this.lowBatteryPaused
    ) {
      return;
    }
    this.currentBackoffMs = this.pollMinBackoffMs;
    if (this.heartbeatTimer === null && this.connectionState === 'connected') {
      this.startHeartbeat();
    }
    this.setState('running');
    this.startEventLoopWatchdog();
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

    this.stopRequested = true;
    this.subscribeEpoch += 1;
    this.subscribePromise = null;
    this.pausedIntent = false;
    this.clearPollTimer();
    this.clearReconnectTimer();
    this.clearCommandGraceTimer();
    this.stopEventLoopWatchdog();
    if (this.connectionState !== 'connected' && this.activeLanes.size > 0) {
      for (const lane of this.activeLanes.values()) {
        lane.abortedForDisconnect = true;
        lane.abortController.abort(DISCONNECT_ABORT_REASON);
      }
      this.resolveReconnectWaiters();
    }
    this.setState('draining');
    this.recordActivity(
      'info',
      this.activeLanes.size > 0
        ? `Draining ${this.activeLanes.size} active task(s) before stopping`
        : 'Stopping volunteer node'
    );

    if (this.activeLanes.size === 0 && !this.isClaiming) {
      await this.finalizeShutdown(this.connectionState === 'connected');
      return;
    }

    this.drainPromise = new Promise<void>((resolve) => {
      this.resolveDrain = resolve;
    });
    return this.drainPromise;
  }

  async stopNow(): Promise<void> {
    this.stopRequested = true;
    this.subscribeEpoch += 1;
    this.subscribePromise = null;
    this.forceStopping = true;
    this.pausedIntent = false;
    this.clearPollTimer();

    const lanes = Array.from(this.activeLanes.values());
    if (lanes.length > 0) {
      this.recordActivity('warn', `Aborting ${lanes.length} active task(s) immediately`);
      for (const lane of lanes) {
        lane.abortController.abort(new Error('Volunteer stopped'));
      }
      await Promise.allSettled(lanes.map((lane) => lane.done));
    }

    await this.finalizeShutdown(this.connectionState === 'connected');
  }

  setUseWakeLock(enabled: boolean): void {
    const next = Boolean(enabled);
    if (next === this.useWakeLock) {
      return;
    }
    this.useWakeLock = next;
    if (next && (this.state === 'running' || this.state === 'draining')) {
      void this.tryEnableWakeLock(true);
    } else if (!next) {
      void this.wakeLock.disable().catch(() => {});
    }
    this.emitState();
  }

  setWorkerName(name: string): void {
    const trimmed = name.trim();
    const next = trimmed.length > 0 ? trimmed : undefined;
    if (next === this.workerName) {
      return;
    }
    this.workerName = next;
    if (this.worker) {
      this.worker = { ...this.worker, name: next };
    }
    this.emitState();
  }

  handleExternalEvent(event: GridEvent): void {
    this.handleGridEvent(event);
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

  setGpuConcurrency(n: number | undefined): void {
    const next =
      n !== undefined && Number.isFinite(n)
        ? Math.max(0, Math.floor(n))
        : Number.POSITIVE_INFINITY;
    if (next === this.gpuConcurrency) {
      return;
    }
    this.gpuConcurrency = next;
    if (this.state === 'running' && this.activeLanes.size < this.maxConcurrency) {
      this.schedulePump(0);
    }
  }

  private getActiveGpuCount(): number {
    let count = 0;
    for (const lane of this.activeLanes.values()) {
      if (lane.isGpu) {
        count += 1;
      }
    }
    return count;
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

    if (
      this.worker &&
      this.capabilities &&
      this.state !== 'idle' &&
      this.state !== 'reconnecting'
    ) {
      const workerId = this.worker.id;
      const { payload, reportedKey } = this.prepareHeartbeatAffinity({
        capabilities: this.capabilities
      });
      void this.client
        .heartbeat(workerId, payload)
        .then(() => {
          this.ackAssetHashesKey(workerId, reportedKey);
        })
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
    const startWorkerId = this.worker?.id;
    const probed = runBenchmark
      ? await this.gpuExclusiveLock.runExclusive(() => this.probeFn({ runBenchmark }))
      : await this.probeFn({ runBenchmark });
    const mergedTags =
      this.customTags !== null
        ? [...this.customTags]
        : normalizeTags([...probed.tags, ...this.initialTags]);

    const rawNextCaps: DeviceCapabilities = {
      ...probed,
      tags: mergedTags
    };
    const nextCaps = this.webgpuQuarantined
      ? applyWebgpuQuarantine(rawNextCaps)
      : rawNextCaps;
    if ('cachedAssetHashes' in nextCaps) {
      delete (nextCaps as { cachedAssetHashes?: string[] }).cachedAssetHashes;
    }
    if (
      startWorkerId !== undefined &&
      (this.stopRequested ||
        this.state === 'idle' ||
        this.state === 'reconnecting' ||
        this.worker?.id !== startWorkerId)
    ) {
      return nextCaps;
    }
    this.capabilities = nextCaps;
    if (!this.explicitMaxConcurrency && isConstrainedBrowser(nextCaps)) {
      this.maxConcurrency = 1;
    }
    this.applyConstrainedCacheBudget(nextCaps);
    this.recordActivity(
      'info',
      runBenchmark
        ? 'Capabilities and benchmark refreshed'
        : 'Capabilities refreshed'
    );

    if (this.worker && this.state !== 'idle' && this.state !== 'reconnecting') {
      const workerId = this.worker.id;
      try {
        const { payload, reportedKey } = this.prepareHeartbeatAffinity({
          capabilities: nextCaps
        });
        const res = await this.client.heartbeat(workerId, payload);
        this.ackAssetHashesKey(workerId, reportedKey);
        const postState = this.getState();
        if (
          this.stopRequested ||
          postState === 'idle' ||
          postState === 'reconnecting' ||
          this.worker?.id !== workerId
        ) {
          return nextCaps;
        }
        this.worker = res.worker;
      } catch (err) {
        const postState = this.getState();
        if (
          this.stopRequested ||
          postState === 'idle' ||
          postState === 'reconnecting' ||
          this.worker?.id !== workerId
        ) {
          return nextCaps;
        }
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

  private async performSubscribe(startedWakeLock = false): Promise<WorkerRecord> {
    const epoch = ++this.subscribeEpoch;
    const isStale = (): boolean =>
      this.stopRequested || this.subscribeEpoch !== epoch;
    const isSupersededByLiveWorker = (registeredId: string): boolean =>
      this.subscribeEpoch !== epoch &&
      !this.stopRequested &&
      isLiveWorkerState(this.getState()) &&
      (this.workerId === registeredId || this.worker?.id === registeredId);

    let probed: DeviceCapabilities;
    try {
      probed = await this.probeFn({ runBenchmark: this.runBenchmarkOnProbe });
    } catch (err) {
      if (!isStale()) {
        const msg = errorToString(err);
        this.lastError = msg;
        this.setState('error');
        this.recordActivity('error', `Capability probe failed: ${msg}`, { error: msg });
        if (startedWakeLock) {
          void this.wakeLock.disable().catch(() => {});
        }
      }
      throw err;
    }

    if (isStale()) {
      throw new Error('Subscription cancelled');
    }

    const mergedTags =
      this.customTags !== null
        ? [...this.customTags]
        : normalizeTags([...probed.tags, ...this.initialTags]);

    const rawCapabilities: DeviceCapabilities = {
      ...probed,
      tags: mergedTags
    };
    const capabilities = this.webgpuQuarantined
      ? applyWebgpuQuarantine(rawCapabilities)
      : rawCapabilities;
    if ('cachedAssetHashes' in capabilities) {
      delete (capabilities as { cachedAssetHashes?: string[] }).cachedAssetHashes;
    }
    this.capabilities = capabilities;
    if (!this.explicitMaxConcurrency && isConstrainedBrowser(capabilities)) {
      this.maxConcurrency = 1;
    }
    this.applyConstrainedCacheBudget(capabilities);

    const cachedHashes = this.getCachedAssetHashes();
    const registerCapabilities: DeviceCapabilities =
      cachedHashes && cachedHashes.length > 0
        ? { ...capabilities, cachedAssetHashes: cachedHashes }
        : capabilities;
    const registerHashesKey = this.computeAssetHashesSetKey(cachedHashes);

    let worker: WorkerRecord;
    try {
      worker = await this.client.register({
        id: this.workerId,
        name: this.workerName,
        capabilities: registerCapabilities
      });
    } catch (err) {
      if (!isStale()) {
        const msg = errorToString(err);
        this.lastError = msg;
        this.setState('error');
        this.recordActivity('error', `Worker registration failed: ${msg}`, { error: msg });
        if (startedWakeLock) {
          void this.wakeLock.disable().catch(() => {});
        }
      }
      throw err;
    }

    if (isStale()) {
      if (!isSupersededByLiveWorker(worker.id)) {
        await this.safeSetOffline(worker.id);
      }
      if (this.stopRequested || this.state === 'idle') {
        void this.wakeLock.disable().catch(() => {});
      }
      if (this.subscribeEpoch === epoch && this.state !== 'idle') {
        this.worker = null;
        this.setState('idle');
      }
      return worker;
    }

    this.worker = worker;
    this.workerId = worker.id;
    this.lastReportedAssetHashesKey = registerHashesKey;

    this.attachWindowListeners();
    this.attachBatteryListener();
    await this.evaluateBatteryStatus();
    if (isStale()) {
      if (!isSupersededByLiveWorker(worker.id)) {
        await this.safeSetOffline(worker.id);
      }
      if (this.stopRequested || this.state === 'idle') {
        void this.wakeLock.disable().catch(() => {});
      }
      if (this.subscribeEpoch === epoch && this.state !== 'idle') {
        this.worker = null;
        this.setState('idle');
      }
      return worker;
    }

    this.connectionState = 'connected';
    this.consecutiveNetworkFailures = 0;
    this.reconnectAttempts = 0;
    this.startSse();
    this.startHeartbeat();

    this.currentBackoffMs = this.pollMinBackoffMs;
    if (this.pausedIntent || this.lowBatteryPaused) {
      if (this.wakeLock.isActive()) {
        await this.wakeLock.disable().catch(() => {});
      }
      this.setState('paused');
      this.recordActivity(
        'info',
        this.lowBatteryPaused
          ? `Subscribed as worker "${worker.id}" (paused: low battery)`
          : `Subscribed as worker "${worker.id}" (paused)`
      );
      return worker;
    }

    this.setState('running');
    this.startEventLoopWatchdog();
    this.recordActivity('info', `Subscribed as worker "${worker.id}"`);
    this.schedulePump(0);
    return worker;
  }

  private async tryEnableWakeLock(fromGesture = false): Promise<void> {
    try {
      await this.wakeLock.enable(fromGesture ? { fromGesture: true } : undefined);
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

    if (this.externalEvents) {
      return;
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
    if (eventType === 'job.created' || eventType === 'task.requeued') {
      if (this.state === 'running') {
        this.currentBackoffMs = this.pollMinBackoffMs;
        this.schedulePump(0);
      }
      return;
    }

    if (eventType === 'worker.reload') {
      const data = (ev.data ?? {}) as {
        workerId?: string;
        reason?: string;
        buildVersion?: string;
        mode?: 'soft' | 'hard';
      };
      if (!data.workerId || data.workerId === this.worker?.id) {
        const modePart = data.mode ? ` [${data.mode}]` : '';
        const reasonPart = data.reason ? ` (${data.reason})` : '';
        this.recordActivity('info', `Reload requested by coordinator${modePart}${reasonPart}`);
        if (data.mode === 'hard') {
          if (this.onHardReload) {
            try {
              Promise.resolve(this.onHardReload({ ...data, mode: 'hard' })).catch(() => {});
            } catch {
              // Ignore synchronous errors from custom onHardReload handlers.
            }
          } else if (this.onReloadRequest) {
            this.onReloadRequest(data);
          } else if (!this.externalEvents) {
            void this.performHardReload();
          }
        } else {
          this.onReloadRequest?.(data);
        }
      }
      return;
    }

    if (eventType === 'worker.telemetry_pull_req') {
      const data = (ev.data ?? {}) as Partial<TelemetryPullRequest>;
      if (
        typeof data.requestId === 'string' &&
        data.requestId.trim().length > 0 &&
        (!data.workerId || data.workerId === this.worker?.id)
      ) {
        void this.respondToTelemetryPull(data.requestId.trim(), data.taskId);
      }
      return;
    }

    if (eventType === 'task.cancelled') {
      const data = ev.data as { taskId?: string };
      if (data?.taskId) {
        const lane = this.activeLanes.get(data.taskId);
        if (lane) {
          lane.abortedForCancel = true;
          this.recordActivity('warn', `Task "${lane.task.key}" cancelled by coordinator`, {
            taskId: lane.task.id,
            jobId: lane.task.jobId
          });
          lane.abortController.abort(new Error('Task cancelled by coordinator'));
        }
      }
    }
  }

  private getCurrentHeartbeatIntervalMs(): number {
    return this.activeLanes.size > 0
      ? this.busyHeartbeatMs
      : this.heartbeatIntervalMs;
  }

  private startHeartbeat(): void {
    this.scheduleNextHeartbeat(this.getCurrentHeartbeatIntervalMs());
  }

  private scheduleNextHeartbeat(delayMs?: number): void {
    this.stopHeartbeat();
    if (
      this.forceStopping ||
      (this.stopRequested && this.state !== 'draining') ||
      this.state === 'idle' ||
      this.state === 'reconnecting' ||
      this.state === 'error' ||
      !this.worker
    ) {
      return;
    }
    const waitMs = delayMs ?? this.getCurrentHeartbeatIntervalMs();
    this.heartbeatTimer = setTimeout(() => {
      this.heartbeatTimer = null;
      void this.sendHeartbeat().finally(() => {
        const curState = this.getState();
        if (
          !this.forceStopping &&
          (!this.stopRequested || curState === 'draining') &&
          curState !== 'idle' &&
          curState !== 'reconnecting' &&
          curState !== 'error' &&
          this.worker &&
          this.heartbeatTimer === null
        ) {
          this.scheduleNextHeartbeat();
        }
      });
    }, waitMs);
  }

  private stopHeartbeat(): void {
    if (this.heartbeatTimer !== null) {
      clearTimeout(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  private recordHeartbeatRtt(rttMs: unknown): void {
    if (typeof rttMs === 'number' && Number.isFinite(rttMs) && rttMs >= 0) {
      this.telemetry.recordRtt(rttMs);
    }
  }

  private ensureConsoleCapture(): void {
    if (!this.captureConsole || this.unregisterConsoleCapture !== null) {
      return;
    }
    const hasNonCommandLane = Array.from(this.activeLanes.values()).some(
      (lane) => lane.task.executor !== 'command'
    );
    if (!hasNonCommandLane) {
      return;
    }
    this.unregisterConsoleCapture = registerConsoleSink((level, line) => {
      const nonCmdLanes = Array.from(this.activeLanes.values()).filter(
        (lane) => lane.task.executor !== 'command'
      );
      const taskId = nonCmdLanes.length === 1 ? nonCmdLanes[0]!.task.id : undefined;
      this.logBuffer.push({
        stream: 'console',
        level,
        line,
        ...(taskId ? { taskId } : {})
      });
    });
  }

  private releaseConsoleCaptureIfIdle(): void {
    if (this.unregisterConsoleCapture === null) {
      return;
    }
    const hasNonCommandLane = Array.from(this.activeLanes.values()).some(
      (lane) => lane.task.executor !== 'command'
    );
    if (!hasNonCommandLane) {
      this.unregisterConsoleCapture();
      this.unregisterConsoleCapture = null;
    }
  }

  async buildLiveTelemetrySnapshot(taskId?: string): Promise<WorkerLiveTelemetrySnapshot | null> {
    const workerId = this.worker?.id;
    if (!workerId) {
      return null;
    }

    const baseTelemetry = this.buildTelemetry();
    const activeLanesList = Array.from(this.activeLanes.values());
    const activeTaskIds = activeLanesList.map((lane) => lane.task.id);
    const taskLogs: Record<string, LiveTaskLogSnapshot> = {};
    let childPid: number | undefined;
    let childCommand: string | undefined;

    for (const lane of activeLanesList) {
      const id = lane.task.id;
      const provider = this.liveTaskProviders.get(id);
      const provided = provider ? provider() : undefined;
      if (provided?.childPid !== undefined && childPid === undefined) {
        childPid = provided.childPid;
        childCommand = provided.childCommand;
      }
      if (taskId && id !== taskId) {
        continue;
      }
      const laneEntries = this.logBuffer.getEntries(id);
      const stdoutTail =
        provided?.stdoutTail ?? this.logBuffer.getStreamTail('stdout', id);
      const stderrTail =
        provided?.stderrTail ?? this.logBuffer.getStreamTail('stderr', id);
      const goal = provided?.goal ?? lane.lastGoal ?? lane.task.goal;
      taskLogs[id] = {
        taskId: id,
        logs: laneEntries,
        ...(stdoutTail ? { stdoutTail } : {}),
        ...(stderrTail ? { stderrTail } : {}),
        ...(provided?.metrics !== undefined ? { metrics: provided.metrics } : {}),
        ...(goal !== undefined ? { goal } : {})
      };
    }

    let vitals: LiveWorkerVitals = { ...baseTelemetry };
    if (this.sampleLiveVitals) {
      try {
        vitals = await this.sampleLiveVitals({
          baseTelemetry,
          activeTaskIds,
          ...(childPid !== undefined ? { childPid } : {}),
          ...(childCommand !== undefined ? { childCommand } : {})
        });
      } catch {
        vitals = { ...baseTelemetry };
      }
    } else if (this.capabilities?.webgpu && !vitals.gpu) {
      vitals.gpu = {
        backend: 'webgpu',
        name: this.capabilities.gpuRenderer || this.capabilities.gpuVendor || 'WebGPU'
      };
    }

    const scopedLogs = taskId
      ? this.logBuffer.getEntries(taskId)
      : this.logBuffer.getEntries();
    const targetTaskId = taskId ?? activeTaskIds[0];
    const targetTaskSnap = targetTaskId ? taskLogs[targetTaskId] : undefined;
    const stdoutTail =
      targetTaskSnap?.stdoutTail ?? this.logBuffer.getStreamTail('stdout', taskId);
    const stderrTail =
      targetTaskSnap?.stderrTail ?? this.logBuffer.getStreamTail('stderr', taskId);
    const goal =
      targetTaskSnap?.goal ??
      (targetTaskId ? this.activeLanes.get(targetTaskId)?.lastGoal : this.lastGoal);

    const snapshot: WorkerLiveTelemetrySnapshot = {
      workerId,
      sampledAt: this.now(),
      vitals,
      logs: scopedLogs
    };
    if (targetTaskId) {
      snapshot.activeTaskId = targetTaskId;
    }
    if (stdoutTail) {
      snapshot.stdoutTail = stdoutTail;
    }
    if (stderrTail) {
      snapshot.stderrTail = stderrTail;
    }
    if (targetTaskSnap?.metrics !== undefined) {
      snapshot.metrics = targetTaskSnap.metrics;
    } else if (goal?.metrics !== undefined) {
      snapshot.metrics = goal.metrics;
    }
    if (goal !== undefined) {
      snapshot.goal = goal;
    }
    if (Object.keys(taskLogs).length > 0) {
      snapshot.taskLogs = taskLogs;
    }
    return snapshot;
  }

  private async respondToTelemetryPull(requestId: string, taskId?: string): Promise<void> {
    const workerId = this.worker?.id;
    if (!workerId) {
      return;
    }
    try {
      const snapshot = await this.buildLiveTelemetrySnapshot(taskId);
      if (!snapshot) {
        return;
      }
      await this.client.submitLiveTelemetry(workerId, {
        requestId,
        workerId,
        snapshot
      });
    } catch {
      // Best-effort on-demand pull response; never disrupt running worker lanes.
    }
  }

  private buildTelemetry(): RunnerPerformanceTelemetry {
    const telemetry = this.telemetry.buildRunnerTelemetry({
      maxLanes: this.maxConcurrency,
      connectionState: this.connectionState,
      ...(this.getBatteryFn && this.lastCustomBattery
        ? {
            batteryLevel: this.lastCustomBattery.batteryLevel,
            batteryCharging: this.lastCustomBattery.batteryCharging,
          }
        : {}),
    });
    this.lastTelemetry = telemetry;
    return telemetry;
  }

  private shouldAbortInFlight(workerId: string): boolean {
    return (
      this.forceStopping ||
      this.drainingDisconnect ||
      (this.stopRequested && this.state !== 'draining') ||
      this.state === 'idle' ||
      this.state === 'reconnecting' ||
      this.worker?.id !== workerId
    );
  }

  private async sendHeartbeat(): Promise<void> {
    if (
      !this.worker ||
      this.heartbeatInFlight ||
      this.state === 'idle' ||
      this.state === 'reconnecting' ||
      this.forceStopping ||
      this.drainingDisconnect ||
      (this.stopRequested && this.state !== 'draining')
    ) {
      return;
    }

    this.heartbeatInFlight = true;
    const workerId = this.worker.id;

    try {
      await this.evaluateBatteryStatus();
      const lanes = Array.from(this.activeLanes.values());
      if (lanes.length === 0) {
        const telemetry = this.buildTelemetry();
        if (!this.getBatteryFn) {
          this.handleBatterySample(telemetry);
        }
        const body: HeartbeatBody = { telemetry };
        if (this.capabilities) {
          body.capabilities = this.capabilities;
        }
        const { payload, reportedKey } = this.prepareHeartbeatAffinity(body);
        const res = await this.client.heartbeat(workerId, payload);
        if (this.shouldAbortInFlight(workerId)) {
          return;
        }
        this.ackAssetHashesKey(workerId, reportedKey);
        this.worker = res.worker;
        this.recordHeartbeatRtt(res.rttMs);
        this.consecutiveNetworkFailures = 0;
        this.emitState();
        return;
      }

      const initialTelemetry = this.buildTelemetry();
      if (!this.getBatteryFn) {
        this.handleBatterySample(initialTelemetry);
      }

      for (const lane of lanes) {
        if (this.shouldAbortInFlight(workerId)) {
          break;
        }
        if (
          this.activeLanes.get(lane.task.id) !== lane ||
          lane.abortedForDisconnect ||
          lane.abortedForCancel
        ) {
          continue;
        }
        const telemetry = this.buildTelemetry();
        const body: HeartbeatBody = {
          leaseToken: lane.leaseToken,
          progress: lane.progress,
          telemetry
        };
        if (lane.progressMessage !== undefined) {
          body.progressMessage = lane.progressMessage;
        }
        if (lane.lastGoal !== undefined) {
          body.goal = lane.lastGoal;
        }
        if (this.capabilities) {
          body.capabilities = this.capabilities;
        }

        try {
          const { payload, reportedKey } = this.prepareHeartbeatAffinity(body);
          const res = await this.client.heartbeat(workerId, payload);
          if (this.shouldAbortInFlight(workerId)) {
            return;
          }
          this.ackAssetHashesKey(workerId, reportedKey);
          this.worker = res.worker;
          this.recordHeartbeatRtt(res.rttMs);
          this.consecutiveNetworkFailures = 0;
          if (this.activeLanes.get(lane.task.id) === lane) {
            if (res.leaseExpiresAt !== undefined) {
              lane.leaseExpiresAt = res.leaseExpiresAt;
            } else {
              lane.abortedForCancel = true;
              this.client.releaseLeaseTracking?.(lane.leaseToken);
              this.recordActivity(
                'warn',
                `Lease for task "${lane.task.key}" is no longer recognized by coordinator; aborting`,
                { taskId: lane.task.id, jobId: lane.task.jobId }
              );
              lane.abortController.abort(new Error('Lease no longer recognized by coordinator'));
            }
          }
        } catch (err) {
          if (this.shouldAbortInFlight(workerId)) {
            return;
          }
          this.recordActivity('warn', `Heartbeat failed for task "${lane.task.key}"`, {
            taskId: lane.task.id,
            jobId: lane.task.jobId,
            error: errorToString(err)
          });
          if (isNetworkError(err)) {
            this.recordNetworkFailure('heartbeat-failure');
            if (this.getState() === 'reconnecting' || this.drainingDisconnect) {
              return;
            }
          }
        }
      }
      if (this.shouldAbortInFlight(workerId)) {
        return;
      }
      this.emitState();
    } catch (err) {
      if (this.shouldAbortInFlight(workerId)) {
        return;
      }
      this.recordActivity('warn', 'Heartbeat failed', { error: errorToString(err) });
      if (isNetworkError(err)) {
        this.recordNetworkFailure('heartbeat-failure');
      }
    } finally {
      this.heartbeatInFlight = false;
    }
  }

  private recordNetworkFailure(reason: string): void {
    if (
      this.state === 'idle' ||
      this.state === 'reconnecting' ||
      this.forceStopping ||
      (this.stopRequested && this.state !== 'draining')
    ) {
      return;
    }
    this.consecutiveNetworkFailures += 1;
    if (this.consecutiveNetworkFailures >= this.maxMissedHeartbeats) {
      this.enterReconnectingState(reason);
    }
  }

  private enterReconnectingState(_reason: string): void {
    if (this.state === 'idle' || this.state === 'reconnecting') {
      return;
    }
    if (this.state === 'draining') {
      if (this.drainingDisconnect) {
        return;
      }
      this.drainingDisconnect = true;
      this.connectionState = 'disconnected';
      const lanes = Array.from(this.activeLanes.values());
      for (const lane of lanes) {
        lane.abortedForDisconnect = true;
        lane.abortController.abort(DISCONNECT_ABORT_REASON);
      }
      this.recordActivity(
        'warn',
        'Connection lost while draining – aborting active tasks and stopping'
      );
      void this.finalizeShutdown(false);
      return;
    }
    if (this.stopRequested) {
      return;
    }

    this.clearPollTimer();
    this.stopHeartbeat();
    this.clearReconnectTimer();
    this.clearCommandGraceTimer();
    this.stopEventLoopWatchdog();
    this.freezeBackpressureActive = false;
    this.claimLoopSeq += 1;
    this.isClaiming = false;

    if (this.unsubscribeSse) {
      this.unsubscribeSse();
      this.unsubscribeSse = null;
    }
    this.sseConnected = false;

    const lanes = Array.from(this.activeLanes.values());
    const survivingCommandLanes: ActiveLane[] = [];
    const abortNowLanes: ActiveLane[] = [];
    for (const lane of lanes) {
      if (lane.task.executor === 'command' && this.commandReconnectGraceMs > 0) {
        survivingCommandLanes.push(lane);
      } else {
        abortNowLanes.push(lane);
      }
    }

    if (abortNowLanes.length > 0) {
      const lastAbortedLane = abortNowLanes[abortNowLanes.length - 1]!;
      this.preferredResumeTaskId = lastAbortedLane.task.id;
      this.lastTaskId = lastAbortedLane.task.id;
    } else if (survivingCommandLanes.length > 0) {
      this.lastTaskId = survivingCommandLanes[survivingCommandLanes.length - 1]!.task.id;
    }

    this.connectionState = 'reconnecting';
    this.reconnectAttempts = 0;
    this.state = 'reconnecting';

    if (survivingCommandLanes.length > 0) {
      this.recordActivity(
        'warn',
        `Connection lost – keeping ${survivingCommandLanes.length} active command task(s) alive for ${this.commandReconnectGraceMs}ms grace window while reconnecting...`,
        this.preferredResumeTaskId
          ? { taskId: this.preferredResumeTaskId }
          : this.lastTaskId
            ? { taskId: this.lastTaskId }
            : {}
      );
      this.commandGraceTimer = setTimeout(() => {
        this.commandGraceTimer = null;
        if (this.state !== 'reconnecting' || this.stopRequested || this.forceStopping) {
          return;
        }
        const remainingCommands = Array.from(this.activeLanes.values()).filter(
          (lane) => lane.task.executor === 'command' && !lane.abortedForDisconnect
        );
        if (remainingCommands.length === 0) {
          return;
        }
        if (this.preferredResumeTaskId === undefined) {
          this.preferredResumeTaskId = remainingCommands[remainingCommands.length - 1]!.task.id;
        }
        this.recordActivity(
          'warn',
          `Command reconnect grace (${this.commandReconnectGraceMs}ms) expired – aborting ${remainingCommands.length} active command task(s)`,
          { taskId: remainingCommands[remainingCommands.length - 1]!.task.id }
        );
        for (const lane of remainingCommands) {
          lane.abortedForDisconnect = true;
          lane.abortController.abort(DISCONNECT_ABORT_REASON);
        }
        this.resolveReconnectWaiters();
      }, this.commandReconnectGraceMs);
    } else {
      this.recordActivity(
        'warn',
        'Connection lost – ceased in-flight work; waiting to reconnect...',
        this.preferredResumeTaskId ? { taskId: this.preferredResumeTaskId } : {}
      );
    }

    // Abort non-command lanes (and command lanes when grace is 0) immediately without reporting failTask.
    for (const lane of abortNowLanes) {
      lane.abortedForDisconnect = true;
      lane.abortController.abort(DISCONNECT_ABORT_REASON);
    }

    this.emitState();
    this.scheduleReconnect(this.reconnectBaseMs);
  }

  private clearCommandGraceTimer(): void {
    if (this.commandGraceTimer !== null) {
      clearTimeout(this.commandGraceTimer);
      this.commandGraceTimer = null;
    }
  }

  private resolveReconnectWaiters(): void {
    if (this.reconnectWaiters.size === 0) {
      return;
    }
    const waiters = Array.from(this.reconnectWaiters);
    this.reconnectWaiters.clear();
    for (const wake of waiters) {
      wake();
    }
  }

  private async waitForReconnectIfReconnecting(lane: ActiveLane): Promise<void> {
    if (this.state !== 'reconnecting' || lane.abortedForDisconnect || lane.abortedForCancel) {
      return;
    }
    const signal = lane.abortController.signal;
    if (signal.aborted) {
      throw new TaskAbortedError(lane.task.id, signal.reason);
    }
    await new Promise<void>((resolve, reject) => {
      const cleanup = (): void => {
        this.reconnectWaiters.delete(onReconnectOrStateChange);
        signal.removeEventListener('abort', onAbort);
      };
      const onReconnectOrStateChange = (): void => {
        if (signal.aborted) {
          cleanup();
          reject(new TaskAbortedError(lane.task.id, signal.reason));
          return;
        }
        if (this.state !== 'reconnecting') {
          cleanup();
          resolve();
        }
      };
      const onAbort = (): void => {
        cleanup();
        reject(new TaskAbortedError(lane.task.id, signal.reason));
      };
      this.reconnectWaiters.add(onReconnectOrStateChange);
      signal.addEventListener('abort', onAbort, { once: true });
    });
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private scheduleReconnect(delayMs: number): void {
    if (this.state !== 'reconnecting' || this.stopRequested) {
      return;
    }
    this.clearReconnectTimer();
    const jitteredDelay = delayMs * (0.5 + Math.random() * 0.5);
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      void this.attemptReconnect();
    }, jitteredDelay);
  }

  private async attemptReconnect(): Promise<void> {
    if (
      this.state !== 'reconnecting' ||
      this.stopRequested ||
      this.reconnectInFlight
    ) {
      return;
    }

    const epoch = this.subscribeEpoch;
    const reconnectSeq = ++this.reconnectSeq;
    const isStaleAttempt = (): boolean =>
      this.stopRequested ||
      this.getState() !== 'reconnecting' ||
      this.subscribeEpoch !== epoch ||
      this.reconnectSeq !== reconnectSeq;

    this.reconnectInFlight = true;
    this.reconnectAttempts += 1;
    this.emitState();

    let healthOk = false;
    let healthRttMs: number | undefined;
    try {
      const health = await this.client.pingHealth();
      healthOk = health.ok;
      healthRttMs = health.rttMs;
    } catch {
      healthOk = false;
    }

    if (isStaleAttempt()) {
      if (this.reconnectSeq === reconnectSeq) {
        this.reconnectInFlight = false;
        this.reconnectRequestedAfterInFlight = false;
      }
      return;
    }

    if (!healthOk) {
      if (this.reconnectSeq === reconnectSeq) {
        this.reconnectInFlight = false;
      }
      if (this.reconnectRequestedAfterInFlight) {
        this.reconnectRequestedAfterInFlight = false;
        void this.attemptReconnect();
        return;
      }
      const nextDelay = Math.min(
        this.reconnectBaseMs * 2 ** this.reconnectAttempts,
        this.reconnectMaxMs
      );
      this.scheduleReconnect(nextDelay);
      return;
    }

    this.recordHeartbeatRtt(healthRttMs);

    try {
      const probedCaps =
        this.capabilities ??
        (await this.probeFn({ runBenchmark: this.runBenchmarkOnProbe }));
      const capabilities = this.webgpuQuarantined
        ? applyWebgpuQuarantine(probedCaps)
        : { ...probedCaps };
      if ('cachedAssetHashes' in capabilities) {
        delete (capabilities as { cachedAssetHashes?: string[] }).cachedAssetHashes;
      }
      this.capabilities = capabilities;
      if (!this.explicitMaxConcurrency && isConstrainedBrowser(capabilities)) {
        this.maxConcurrency = 1;
      }
      this.applyConstrainedCacheBudget(capabilities);

      const cachedHashes = this.getCachedAssetHashes();
      const registerCapabilities: DeviceCapabilities =
        cachedHashes && cachedHashes.length > 0
          ? { ...capabilities, cachedAssetHashes: cachedHashes }
          : capabilities;
      const registerHashesKey = this.computeAssetHashesSetKey(cachedHashes);

      const worker = await this.client.register({
        id: this.workerId,
        name: this.workerName,
        capabilities: registerCapabilities
      });

      if (isStaleAttempt()) {
        const supersededByLiveWorker =
          this.subscribeEpoch !== epoch &&
          !this.stopRequested &&
          isLiveWorkerState(this.getState()) &&
          (this.workerId === worker.id || this.worker?.id === worker.id);
        if (!supersededByLiveWorker) {
          await this.safeSetOffline(worker.id);
        }
        if (this.reconnectSeq === reconnectSeq) {
          this.reconnectInFlight = false;
          if (
            !this.stopRequested &&
            this.getState() === 'reconnecting' &&
            this.subscribeEpoch === epoch &&
            this.reconnectRequestedAfterInFlight
          ) {
            this.reconnectRequestedAfterInFlight = false;
            void this.attemptReconnect();
          } else {
            this.reconnectRequestedAfterInFlight = false;
          }
        }
        return;
      }

      this.clearCommandGraceTimer();
      this.worker = worker;
      this.workerId = worker.id;
      this.lastReportedAssetHashesKey = registerHashesKey;
      this.consecutiveNetworkFailures = 0;
      this.connectionState = 'connected';
      this.reconnectAttempts = 0;
      this.lastError = null;
      this.currentBackoffMs = this.pollMinBackoffMs;
      this.reconnectInFlight = false;
      this.reconnectRequestedAfterInFlight = false;

      this.startSse();
      if (this.pausedIntent || this.lowBatteryPaused) {
        this.setState('paused');
        this.startHeartbeat();
        this.resolveReconnectWaiters();
        this.recordActivity(
          'info',
          this.lowBatteryPaused
            ? `Reconnected as worker "${worker.id}" (paused: low battery)`
            : `Reconnected as worker "${worker.id}" (paused)`
        );
      } else {
        this.setState('running');
        this.startEventLoopWatchdog();
        if (this.useWakeLock) {
          void this.tryEnableWakeLock();
        }
        this.startHeartbeat();
        this.resolveReconnectWaiters();
        this.recordActivity(
          'info',
          this.preferredResumeTaskId
            ? `Reconnected as worker "${worker.id}"; attempting to resume task "${this.preferredResumeTaskId}"`
            : `Reconnected as worker "${worker.id}"`,
          this.preferredResumeTaskId ? { taskId: this.preferredResumeTaskId } : {}
        );
        this.schedulePump(0);
      }
    } catch (err) {
      if (this.reconnectSeq === reconnectSeq) {
        this.reconnectInFlight = false;
      }
      if (isStaleAttempt()) {
        if (this.reconnectSeq === reconnectSeq) {
          this.reconnectRequestedAfterInFlight = false;
        }
        return;
      }
      if (this.reconnectRequestedAfterInFlight) {
        this.reconnectRequestedAfterInFlight = false;
        void this.attemptReconnect();
        return;
      }
      this.recordActivity('warn', 'Reconnect registration failed; retrying', {
        error: errorToString(err)
      });
      const nextDelay = Math.min(
        this.reconnectBaseMs * 2 ** this.reconnectAttempts,
        this.reconnectMaxMs
      );
      this.scheduleReconnect(nextDelay);
    }
  }

  private startEventLoopWatchdog(): void {
    if (this.eventLoopLagCheckIntervalMs <= 0 || this.eventLoopWatchdogTimer !== null) {
      return;
    }
    if (this.state !== 'running' || this.stopRequested || this.forceStopping) {
      return;
    }
    this.scheduleEventLoopWatchdogTick();
  }

  private stopEventLoopWatchdog(): void {
    if (this.eventLoopWatchdogTimer !== null) {
      clearTimeout(this.eventLoopWatchdogTimer);
      this.eventLoopWatchdogTimer = null;
    }
  }

  private scheduleEventLoopWatchdogTick(): void {
    if (
      this.eventLoopLagCheckIntervalMs <= 0 ||
      this.state !== 'running' ||
      this.stopRequested ||
      this.forceStopping
    ) {
      return;
    }
    const intervalMs = this.eventLoopLagCheckIntervalMs;
    const expectedAt = this.lagNow() + intervalMs;
    this.eventLoopWatchdogTimer = setTimeout(() => {
      this.eventLoopWatchdogTimer = null;
      if (this.state !== 'running' || this.stopRequested || this.forceStopping) {
        return;
      }
      const actualAt = this.lagNow();
      const lagMs = Math.max(0, actualAt - expectedAt);
      this.handleEventLoopLagSample(lagMs);
      this.scheduleEventLoopWatchdogTick();
    }, intervalMs);
  }

  private handleEventLoopLagSample(lagMs: number): void {
    if (!this.freezeBackpressureActive && lagMs > this.eventLoopLagTripMs) {
      this.freezeBackpressureActive = true;
      this.clearPollTimer();
      this.recordActivity(
        'warn',
        `Event-loop lag spike (${Math.round(lagMs)}ms > ${this.eventLoopLagTripMs}ms) – entering freeze-protection backpressure; pausing task claims until lag < ${this.eventLoopLagRecoverMs}ms`
      );
      this.emitState();
      return;
    }
    if (this.freezeBackpressureActive && lagMs < this.eventLoopLagRecoverMs) {
      this.freezeBackpressureActive = false;
      this.recordActivity(
        'info',
        `Event-loop lag settled (${Math.round(lagMs)}ms < ${this.eventLoopLagRecoverMs}ms) – resuming task claims`
      );
      this.emitState();
      if (this.state === 'running' && this.activeLanes.size < this.maxConcurrency) {
        this.schedulePump(0);
      }
    }
  }

  private clearPollTimer(): void {
    if (this.pollTimer !== null) {
      clearTimeout(this.pollTimer);
      this.pollTimer = null;
    }
  }

  private schedulePump(delayMs: number): void {
    if (this.state !== 'running' || this.freezeBackpressureActive || this.lowBatteryPaused) {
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
    if (
      this.isClaiming ||
      this.state !== 'running' ||
      this.freezeBackpressureActive ||
      this.lowBatteryPaused ||
      !this.worker
    ) {
      return;
    }

    if (this.activeLanes.size >= this.maxConcurrency) {
      return;
    }

    this.isClaiming = true;
    const loopSeq = ++this.claimLoopSeq;
    const workerId = this.worker.id;
    let claimedAny = false;
    let shouldBackoff = false;

    try {
      await this.evaluateBatteryStatus();
      while (
        this.claimLoopSeq === loopSeq &&
        this.state === 'running' &&
        !this.freezeBackpressureActive &&
        !this.lowBatteryPaused &&
        !this.stopRequested &&
        this.activeLanes.size < this.maxConcurrency
      ) {
        let grant: LeaseGrant | null;
        const preferredTaskId = this.preferredResumeTaskId;
        if (preferredTaskId !== undefined) {
          this.preferredResumeTaskId = undefined;
        }
        const claimOpts: ClaimTaskOptions = {};
        if (preferredTaskId !== undefined) {
          claimOpts.preferredTaskId = preferredTaskId;
        }
        if (this.activeLanes.size > 0) {
          claimOpts.allowConcurrent = true;
        }
        if (
          this.getActiveGpuCount() >= this.gpuConcurrency ||
          (this.webgpuQuarantined && (this.capabilities?.nativeGpuBackends?.length ?? 0) === 0)
        ) {
          claimOpts.allowGpu = false;
        }
        const hasClaimOpts =
          claimOpts.preferredTaskId !== undefined ||
          claimOpts.allowConcurrent !== undefined ||
          claimOpts.allowGpu !== undefined;

        try {
          grant = hasClaimOpts
            ? await this.client.claimTask(workerId, claimOpts)
            : await this.client.claimTask(workerId);
          if (this.claimLoopSeq === loopSeq) {
            this.consecutiveNetworkFailures = 0;
          }
        } catch (err) {
          if (this.claimLoopSeq !== loopSeq) {
            break;
          }
          if (preferredTaskId !== undefined && isNetworkError(err)) {
            this.preferredResumeTaskId = preferredTaskId;
          }
          this.recordActivity('warn', 'Task claim failed; backing off', {
            error: errorToString(err)
          });
          if (isNetworkError(err)) {
            this.recordNetworkFailure('claim-failure');
          }
          if (this.getState() === 'reconnecting') {
            break;
          }
          shouldBackoff = true;
          break;
        }

        if (!grant) {
          shouldBackoff = true;
          break;
        }

        // If state changed while claim HTTP request was in flight, release the lease immediately
        // unless the connection was just lost (coordinator will reap the lease).
        if (this.getState() === 'reconnecting') {
          if (this.worker?.id === workerId) {
            this.preferredResumeTaskId = grant.task.id;
          }
          this.client.releaseLeaseTracking?.(grant.leaseToken);
          break;
        }
        if (this.getState() !== 'running' || this.stopRequested) {
          await this.safeFailTask(
            workerId,
            grant.leaseToken,
            'Worker stopped accepting tasks before execution started',
            true,
            0,
            grant.task.id
          );
          this.client.releaseLeaseTracking?.(grant.leaseToken);
          break;
        }
        if (this.claimLoopSeq !== loopSeq) {
          await this.safeFailTask(
            workerId,
            grant.leaseToken,
            'Claim loop superseded before execution started',
            true,
            0,
            grant.task.id
          );
          this.client.releaseLeaseTracking?.(grant.leaseToken);
          break;
        }

        claimedAny = true;
        this.currentBackoffMs = this.pollMinBackoffMs;
        this.launchLane(grant);
      }
    } finally {
      if (this.claimLoopSeq === loopSeq) {
        this.isClaiming = false;
      }
    }

    if (this.claimLoopSeq !== loopSeq) {
      return;
    }

    const postState = this.getState();
    if (postState === 'draining' && this.activeLanes.size === 0) {
      await this.finalizeShutdown(this.connectionState === 'connected');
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
      this.client.releaseLeaseTracking?.(grant.leaseToken);
      return;
    }

    const wasIdle = this.activeLanes.size === 0;
    const startedAt = this.now();
    const initialCheckpoint = grant.task.checkpoint;
    const initialProgress = initialCheckpoint
      ? clampProgress(initialCheckpoint.progress)
      : clampProgress(grant.task.progress);
    const goalTracker = new GoalProgressTracker({
      now: this.now,
      startedAt,
      baselineUnitsDone: initialCheckpoint?.unitsDone
    });
    const initialGoal = goalTracker.update({
      progress: initialProgress,
      ...(initialCheckpoint?.unitsDone !== undefined
        ? { unitsDone: initialCheckpoint.unitsDone }
        : {}),
      ...(initialCheckpoint?.unitsTotal !== undefined
        ? { unitsTotal: initialCheckpoint.unitsTotal }
        : {}),
      ...(initialCheckpoint?.stage !== undefined
        ? { stage: initialCheckpoint.stage }
        : {}),
      ...(initialCheckpoint?.message !== undefined
        ? { message: initialCheckpoint.message }
        : {})
    });

    const abortController = new AbortController();
    const lane: ActiveLane = {
      task: grant.task,
      leaseToken: grant.leaseToken,
      leaseExpiresAt: grant.leaseExpiresAt,
      abortController,
      progress: initialProgress,
      ...(initialCheckpoint?.message !== undefined
        ? { progressMessage: initialCheckpoint.message }
        : {}),
      goalTracker,
      lastGoal: initialGoal,
      nextCheckpointSeq: (initialCheckpoint?.seq ?? 0) + 1,
      abortedForDisconnect: false,
      abortedForCancel: false,
      startedAt,
      isGpu: isGpuTask(grant.task),
      done: Promise.resolve()
    };

    this.lastTaskId = grant.task.id;
    this.lastGoal = initialGoal;
    this.activeLanes.set(grant.task.id, lane);
    this.ensureConsoleCapture();
    this.telemetry.setActiveLanes(this.activeLanes.size);
    if (wasIdle && this.state === 'running') {
      this.scheduleNextHeartbeat(this.busyHeartbeatMs);
    }
    this.recordActivity('info', `Claimed task "${grant.task.key}"`, {
      taskId: grant.task.id,
      jobId: grant.task.jobId
    });
    this.emitState();

    lane.done = this.executeLane(workerId, lane);
  }

  private async executeLane(workerId: string, lane: ActiveLane): Promise<void> {
    const { task, leaseToken } = lane;
    let laneAbortReason: unknown;

    try {
      const executor = getExecutorFromRegistry(this.registry, task);
      const capabilities = this.capabilities;
      if (!capabilities) {
        throw new Error('Device capabilities are not initialized');
      }

      const maxAssetBytes = resolveBrowserMaxAssetBytes(capabilities);
      const maxTaskAssetBytes =
        maxAssetBytes !== undefined ? maxAssetBytes * 2 : undefined;
      const capLabel =
        capabilities.platform.trim().toLowerCase() === 'ios' ? 'iOS' : 'browser';

      // Task pre-flight asset size guard: reject oversized tasks cleanly before
      // fetching or allocating WebGPU/ONNX buffers.
      if (maxAssetBytes !== undefined && maxTaskAssetBytes !== undefined && task.assets.length > 0) {
        let declaredTotalBytes = 0;
        for (const declaredAsset of task.assets) {
          if (
            typeof declaredAsset.sizeBytes === 'number' &&
            Number.isFinite(declaredAsset.sizeBytes)
          ) {
            if (declaredAsset.sizeBytes > maxAssetBytes) {
              throw createMemoryBudgetError(
                capabilities.platform,
                `asset "${declaredAsset.id}" (${declaredAsset.sizeBytes} bytes) exceeds ${capLabel} per-tab cap (${maxAssetBytes} bytes)`
              );
            }
            declaredTotalBytes += declaredAsset.sizeBytes;
          }
        }
        if (declaredTotalBytes > maxTaskAssetBytes) {
          throw createMemoryBudgetError(
            capabilities.platform,
            `task "${task.id}" declared assets (${declaredTotalBytes} bytes) exceed ${capLabel} per-tab cumulative cap (${maxTaskAssetBytes} bytes)`
          );
        }
      }

      let cumulativeAssetBytes = 0;
      let inFlightAssetBytes = 0;

      const fetchAsset = async (assetOrId: AssetRef | string): Promise<ArrayBuffer> => {
        const asset =
          typeof assetOrId === 'string'
            ? task.assets.find((item) => item.id === assetOrId)
            : assetOrId;
        if (!asset) {
          throw new Error(`Asset "${String(assetOrId)}" not found on task "${task.id}"`);
        }

        let reservedBytes = 0;
        let effectiveMaxAssetBytes: number | undefined;
        if (maxAssetBytes !== undefined && maxTaskAssetBytes !== undefined) {
          if (typeof asset.sizeBytes === 'number' && Number.isFinite(asset.sizeBytes)) {
            if (asset.sizeBytes > maxAssetBytes) {
              throw createMemoryBudgetError(
                capabilities.platform,
                `asset "${asset.id}" (${asset.sizeBytes} bytes) exceeds ${capLabel} per-tab cap (${maxAssetBytes} bytes)`
              );
            }
            if (cumulativeAssetBytes + inFlightAssetBytes + asset.sizeBytes > maxTaskAssetBytes) {
              throw createMemoryBudgetError(
                capabilities.platform,
                `asset "${asset.id}" (${asset.sizeBytes} bytes) exceeds ${capLabel} per-tab cumulative task cap (${maxTaskAssetBytes} bytes; ${cumulativeAssetBytes + inFlightAssetBytes} bytes already used)`
              );
            }
            reservedBytes = asset.sizeBytes;
            inFlightAssetBytes += reservedBytes;
          }

          const remainingTaskBudget = Math.max(
            0,
            maxTaskAssetBytes - cumulativeAssetBytes - (inFlightAssetBytes - reservedBytes)
          );
          if (remainingTaskBudget <= 0) {
            inFlightAssetBytes -= reservedBytes;
            throw createMemoryBudgetError(
              capabilities.platform,
              `asset "${asset.id}" exceeds ${capLabel} per-tab cumulative task cap (${maxTaskAssetBytes} bytes; ${cumulativeAssetBytes} bytes already fetched)`
            );
          }
          effectiveMaxAssetBytes = Math.min(maxAssetBytes, remainingTaskBudget);
        }

        let buf: ArrayBuffer;
        try {
          buf = await this.cache.getOrFetch(asset, {
            signal: lane.abortController.signal,
            ...(effectiveMaxAssetBytes !== undefined
              ? { maxAssetBytes: effectiveMaxAssetBytes }
              : {})
          });
        } catch (err) {
          if (err instanceof AssetSizeLimitError && maxAssetBytes !== undefined && maxTaskAssetBytes !== undefined) {
            const actualPart =
              err.actualBytes !== undefined ? ` (${err.actualBytes} bytes)` : '';
            if (err.limitBytes < maxAssetBytes) {
              throw createMemoryBudgetError(
                capabilities.platform,
                `asset "${asset.id}"${actualPart} exceeds ${capLabel} per-tab cumulative task cap (${maxTaskAssetBytes} bytes; ${cumulativeAssetBytes} bytes already fetched)`
              );
            }
            throw createMemoryBudgetError(
              capabilities.platform,
              `asset "${asset.id}"${actualPart} exceeds ${capLabel} per-tab cap (${maxAssetBytes} bytes)`
            );
          }
          throw err;
        } finally {
          if (reservedBytes > 0) {
            inFlightAssetBytes -= reservedBytes;
          }
        }

        if (maxAssetBytes !== undefined && maxTaskAssetBytes !== undefined) {
          if (buf.byteLength > maxAssetBytes) {
            throw createMemoryBudgetError(
              capabilities.platform,
              `asset "${asset.id}" (${buf.byteLength} bytes) exceeds ${capLabel} per-tab cap (${maxAssetBytes} bytes)`
            );
          }
          if (cumulativeAssetBytes + buf.byteLength > maxTaskAssetBytes) {
            throw createMemoryBudgetError(
              capabilities.platform,
              `asset "${asset.id}" (${buf.byteLength} bytes) exceeds ${capLabel} per-tab cumulative task cap (${maxTaskAssetBytes} bytes; ${cumulativeAssetBytes} bytes already fetched)`
            );
          }
          cumulativeAssetBytes += buf.byteLength;
        }

        this.telemetry.recordBytesFetched(buf.byteLength);
        this.reportCachedAssetHashesIfChanged(workerId);
        return buf;
      };

      const ctx: ExecutorContext = {
        task,
        capabilities,
        fetchAsset,
        checkpoint: task.checkpoint,
        reportProgress: (progress: number, message?: string) => {
          if (lane.abortController.signal.aborted) {
            return;
          }
          lane.progress = clampProgress(progress);
          if (message !== undefined) {
            lane.progressMessage = message;
          }
          task.progress = lane.progress;
          if (message !== undefined) {
            task.progressMessage = message;
          }
          const updatedGoal = lane.goalTracker.update({
            progress: lane.progress,
            ...(message !== undefined ? { message } : {})
          });
          lane.lastGoal = updatedGoal;
          task.goal = updatedGoal;
          this.lastGoal = updatedGoal;
          if (task.executor !== 'command' && message !== undefined && message.trim().length > 0) {
            this.logBuffer.push({
              stream: 'progress',
              level: 'info',
              line: `${Math.round(lane.progress * 100)}% ${message}`,
              taskId: task.id
            });
          }
          this.emitState();
        },
        reportGoal: (goal: ReportGoalInput) => {
          if (lane.abortController.signal.aborted) {
            return;
          }
          const updatedGoal = lane.goalTracker.update(goal);
          lane.lastGoal = updatedGoal;
          task.goal = updatedGoal;
          this.lastGoal = updatedGoal;
          lane.progress = updatedGoal.progress;
          task.progress = updatedGoal.progress;
          if (updatedGoal.message !== undefined) {
            lane.progressMessage = updatedGoal.message;
            task.progressMessage = updatedGoal.message;
          }
          if (task.executor !== 'command') {
            const goalMsg =
              updatedGoal.message ||
              [
                updatedGoal.stage,
                updatedGoal.unitsDone !== undefined && updatedGoal.unitsTotal !== undefined
                  ? `${updatedGoal.unitsDone}/${updatedGoal.unitsTotal}${updatedGoal.unitLabel ? ` ${updatedGoal.unitLabel}` : ''}`
                  : undefined
              ]
                .filter(Boolean)
                .join(' ');
            if (goalMsg) {
              this.logBuffer.push({
                stream: 'goal',
                level: 'info',
                line: `${Math.round(updatedGoal.progress * 100)}% ${goalMsg}`,
                taskId: task.id
              });
            }
          }
          this.emitState();
        },
        appendLog: (stream: WorkerLogStream, level: WorkerLogLevel, line: string) => {
          this.logBuffer.push({
            stream,
            level,
            line,
            taskId: task.id
          });
        },
        log: (levelOrMessage: WorkerLogLevel | string, maybeMessage?: string) => {
          dispatchNormalizedLog(
            {
              appendLog: (stream, level, line) => {
                this.logBuffer.push({
                  stream,
                  level,
                  line,
                  taskId: task.id
                });
              }
            },
            levelOrMessage,
            maybeMessage
          );
        },
        setLiveTaskProvider: (provider: LiveTaskSnapshotProvider | null) => {
          if (provider) {
            this.liveTaskProviders.set(task.id, provider);
          } else {
            this.liveTaskProviders.delete(task.id);
          }
        },
        saveCheckpoint: async (state: unknown, opts?: SaveCheckpointOptions): Promise<void> => {
          if (lane.abortController.signal.aborted) {
            return;
          }
          const seq = lane.nextCheckpointSeq;
          lane.nextCheckpointSeq += 1;
          const progress =
            opts?.progress !== undefined
              ? clampProgress(opts.progress)
              : opts?.unitsDone !== undefined &&
                  opts?.unitsTotal !== undefined &&
                  opts.unitsTotal > 0
                ? clampProgress(opts.unitsDone / opts.unitsTotal)
                : lane.progress;

          const sub: TaskCheckpointSubmission = {
            workerId,
            leaseToken,
            seq,
            progress,
            state
          };
          if (opts?.unitsDone !== undefined) {
            sub.unitsDone = opts.unitsDone;
          }
          if (opts?.unitsTotal !== undefined) {
            sub.unitsTotal = opts.unitsTotal;
          }
          if (opts?.stage !== undefined) {
            sub.stage = opts.stage;
          }
          if (opts?.message !== undefined) {
            sub.message = opts.message;
          }

          let res: SaveCheckpointResponse;
          try {
            res = await this.client.saveCheckpoint(task.id, sub);
          } catch (err) {
            if (!lane.abortController.signal.aborted && isNetworkError(err)) {
              this.recordNetworkFailure('checkpoint-failure');
            }
            throw err;
          }
          if (lane.abortController.signal.aborted) {
            return;
          }
          this.consecutiveNetworkFailures = 0;
          if (res.leaseExpiresAt !== undefined) {
            lane.leaseExpiresAt = res.leaseExpiresAt;
          }
          lane.nextCheckpointSeq = Math.max(lane.nextCheckpointSeq, res.checkpoint.seq + 1);
          const currentSeq = task.checkpoint?.seq ?? 0;
          if (res.checkpoint.seq > currentSeq) {
            task.checkpoint = res.checkpoint;
            lane.progress = progress;
            task.progress = progress;
            if (opts?.message !== undefined) {
              lane.progressMessage = opts.message;
              task.progressMessage = opts.message;
            }
            const updatedGoal = lane.goalTracker.update({
              progress,
              ...(opts?.unitsDone !== undefined ? { unitsDone: opts.unitsDone } : {}),
              ...(opts?.unitsTotal !== undefined ? { unitsTotal: opts.unitsTotal } : {}),
              ...(opts?.stage !== undefined ? { stage: opts.stage } : {}),
              ...(opts?.message !== undefined ? { message: opts.message } : {})
            });
            lane.lastGoal = updatedGoal;
            this.lastGoal = updatedGoal;
            this.emitState();
          }
        },
        signal: lane.abortController.signal
      };

      const timeoutMs =
        task.timeoutMs > 0 ? task.timeoutMs : this.defaultTaskTimeoutMs;

      await yieldToPaint(lane.abortController.signal);
      if (lane.abortController.signal.aborted) {
        throw new TaskAbortedError(task.id, lane.abortController.signal.reason);
      }

      const releaseGpuExclusive = isGpuExclusiveTask(task)
        ? await this.gpuExclusiveLock.acquire(lane.abortController.signal)
        : undefined;
      let result: unknown;
      try {
        result = await runTaskWithTimeout(executor, task, ctx, timeoutMs);
      } finally {
        releaseGpuExclusive?.();
      }
      const durationMs = Math.max(0, this.now() - lane.startedAt);

      if (this.state === 'reconnecting') {
        await this.waitForReconnectIfReconnecting(lane);
      }
      const submitWorkerId = this.worker?.id ?? workerId;

      try {
        await this.client.completeTask(
          {
            workerId: submitWorkerId,
            leaseToken,
            result,
            durationMs
          },
          task.id
        );
        this.telemetry.recordTaskCompleted(durationMs);
        this.telemetry.sample();
        this.consecutiveNetworkFailures = 0;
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
        if (isNetworkError(submitErr)) {
          this.recordNetworkFailure('complete-failure');
        }
      }
    } catch (err) {
      laneAbortReason = err;
      const durationMs = Math.max(0, this.now() - lane.startedAt);
      const message = errorToString(err);
      const isTimeout = err instanceof TaskTimeoutError;
      const isAbort =
        err instanceof TaskAbortedError ||
        (lane.abortController.signal.aborted && !isTimeout);
      if (isTimeout && !lane.abortController.signal.aborted) {
        lane.abortController.abort(err);
      }
      const isDisconnectAbort =
        lane.abortedForDisconnect ||
        (err instanceof TaskAbortedError && err.reason === DISCONNECT_ABORT_REASON) ||
        lane.abortController.signal.reason === DISCONNECT_ABORT_REASON;

      if (isDisconnectAbort || lane.abortedForCancel) {
        // Do not call failTask or count a task failure when aborted for lost connection
        // or coordinator cancellation; coordinator manages the lease state.
        this.client.releaseLeaseTracking?.(leaseToken);
        return;
      }

      if (
        !isAbort &&
        !isTimeout &&
        (task.executor === 'webgpu-compute' ||
          task.requirements?.webgpu === true ||
          (lane.isGpu && this.capabilities?.webgpu === true))
      ) {
        this.handleWebGpuTaskFailure(task, err);
      }

      const retryable = isAbort || isTimeout || !isNonRetryableError(err);

      if (this.state === 'reconnecting') {
        try {
          await this.waitForReconnectIfReconnecting(lane);
        } catch (waitErr) {
          if (
            waitErr instanceof TaskAbortedError &&
            (lane.abortedForDisconnect ||
              lane.abortedForCancel ||
              lane.abortController.signal.aborted)
          ) {
            this.client.releaseLeaseTracking?.(leaseToken);
            return;
          }
          throw waitErr;
        }
        if (lane.abortedForDisconnect || lane.abortedForCancel) {
          this.client.releaseLeaseTracking?.(leaseToken);
          return;
        }
      }
      const failWorkerId = this.worker?.id ?? workerId;

      this.telemetry.recordTaskFailed(durationMs);
      this.telemetry.sample();
      await this.safeFailTask(failWorkerId, leaseToken, message, retryable, durationMs, task.id);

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
      this.client.releaseLeaseTracking?.(leaseToken);
      this.liveTaskProviders.delete(task.id);
      if (!lane.abortController.signal.aborted) {
        lane.abortController.abort(laneAbortReason ?? new Error('Task lane finished'));
      }
      if (this.activeLanes.get(task.id) === lane) {
        this.activeLanes.delete(task.id);
      }
      if (
        this.activeLanes.size === 0 &&
        this.capabilities &&
        isConstrainedBrowser(this.capabilities)
      ) {
        if (this.capabilities.opfs) {
          this.cache.clearMemoryCache?.();
        }
      }
      this.releaseConsoleCaptureIfIdle();
      this.telemetry.setActiveLanes(this.activeLanes.size);
      if (this.activeLanes.size === 0 && this.state === 'running') {
        this.scheduleNextHeartbeat(this.heartbeatIntervalMs);
      }
      this.emitState();

      if (
        this.state === 'draining' &&
        this.activeLanes.size === 0 &&
        !this.isClaiming &&
        !this.shutdownPromise &&
        !this.drainingDisconnect &&
        !this.forceStopping
      ) {
        await this.finalizeShutdown(this.connectionState === 'connected');
      } else if (this.state === 'running') {
        this.schedulePump(0);
      }
    }
  }

  private async safeFailTask(
    workerId: string,
    leaseToken: string,
    error: string,
    retryable: boolean,
    durationMs: number,
    taskId?: string
  ): Promise<void> {
    try {
      await this.client.failTask(
        {
          workerId,
          leaseToken,
          error,
          retryable,
          durationMs
        },
        taskId
      );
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

  private resolveEffectiveLowBatteryPct(): number {
    if (this.pauseOnLowBatteryPctOption === false) {
      return 0;
    }
    if (typeof this.pauseOnLowBatteryPctOption === 'number') {
      if (!Number.isFinite(this.pauseOnLowBatteryPctOption) || this.pauseOnLowBatteryPctOption <= 0) {
        return 0;
      }
      return Math.min(100, this.pauseOnLowBatteryPctOption);
    }
    const nav = (globalThis as { navigator?: { getBattery?: unknown } }).navigator;
    const isBrowserOrMobile =
      typeof window !== 'undefined' ||
      this.capabilities?.platform === 'ios' ||
      this.capabilities?.platform === 'android' ||
      typeof nav?.getBattery === 'function';
    return isBrowserOrMobile ? DEFAULT_LOW_BATTERY_PAUSE_PCT : 0;
  }

  private attachBatteryListener(): void {
    if (this.unsubscribeBattery !== null) {
      return;
    }
    this.unsubscribeBattery = onBrowserBatteryChange((reading) => {
      this.handleBatterySample(reading);
    });
  }

  private detachBatteryListener(): void {
    if (this.unsubscribeBattery !== null) {
      this.unsubscribeBattery();
      this.unsubscribeBattery = null;
    }
  }

  private async evaluateBatteryStatus(allowAutoResume = true): Promise<void> {
    const thresholdPct = this.resolveEffectiveLowBatteryPct();
    if (thresholdPct <= 0) {
      return;
    }
    if (this.getBatteryFn) {
      try {
        const reading = await this.getBatteryFn();
        this.lastCustomBattery = reading ?? null;
        this.handleBatterySample(reading, allowAutoResume);
      } catch {
        // Ignore custom battery sampler failures.
      }
      return;
    }
    const cached = getCachedBrowserBattery();
    if (cached) {
      this.handleBatterySample(cached, allowAutoResume);
      return;
    }
    const nav = (globalThis as { navigator?: { getBattery?: unknown } }).navigator;
    if (typeof nav?.getBattery === 'function') {
      const sampled = await sampleBrowserBattery().catch(() => null);
      this.handleBatterySample(sampled, allowAutoResume);
    }
  }

  private handleBatterySample(
    reading: BrowserBatterySnapshot | null | undefined,
    allowAutoResume = true
  ): void {
    const thresholdPct = this.resolveEffectiveLowBatteryPct();
    if (thresholdPct <= 0 || !reading) {
      return;
    }
    const level = reading.batteryLevel;
    const charging = reading.batteryCharging;
    const hasLevel = typeof level === 'number' && Number.isFinite(level);
    const pct = hasLevel ? Math.round(level * 10000) / 100 : undefined;

    const isLow = charging === false && pct !== undefined && pct < thresholdPct;
    const isRecovered = charging === true || (pct !== undefined && pct >= thresholdPct);

    if (isLow && !this.lowBatteryPaused) {
      this.lowBatteryPaused = true;
      if (this.state === 'running') {
        this.clearPollTimer();
        this.stopEventLoopWatchdog();
        if (this.useWakeLock || this.wakeLock.isActive()) {
          void this.wakeLock.disable().catch(() => {});
        }
        this.setState('paused');
        this.recordActivity(
          'warn',
          `Low battery (${Math.round(pct!)}% unplugged < ${thresholdPct}%) – pausing task claims until plugged in`
        );
      } else {
        this.emitState();
      }
      return;
    }

    if (isRecovered && this.lowBatteryPaused) {
      this.lowBatteryPaused = false;
      this.recordActivity(
        'info',
        charging === true
          ? 'Charger connected – resuming task claims'
          : 'Battery recovered – resuming task claims'
      );
      if (this.state === 'running') {
        this.emitState();
        this.schedulePump(0);
      } else if (this.state === 'paused' && !this.pausedIntent) {
        if (allowAutoResume) {
          void this.resume();
        } else {
          this.emitState();
          this.schedulePump(0);
        }
      } else {
        this.emitState();
      }
    }
  }

  private handleWebGpuTaskFailure(task: TaskRecord, err: unknown): void {
    if (this.webgpuQuarantined) {
      return;
    }
    const kind = classifyWebGpuFailure(err);
    if (kind === 'adapter-null') {
      this.triggerWebgpuQuarantine('navigator.gpu.requestAdapter() returned null', task, err);
      return;
    }
    if (kind === 'device-lost') {
      const now = this.now();
      const windowStart = now - WEBGPU_DEVICE_LOST_WINDOW_MS;
      this.webgpuDeviceLostTimestamps = this.webgpuDeviceLostTimestamps.filter(
        (ts) => ts >= windowStart
      );
      this.webgpuDeviceLostTimestamps.push(now);
      if (this.webgpuDeviceLostTimestamps.length >= WEBGPU_DEVICE_LOST_THRESHOLD) {
        this.triggerWebgpuQuarantine(
          `Repeated unexpected WebGPU device.lost (${this.webgpuDeviceLostTimestamps.length} in 60s)`,
          task,
          err
        );
      }
    }
  }

  private triggerWebgpuQuarantine(reason: string, task: TaskRecord, err: unknown): void {
    if (this.webgpuQuarantined) {
      return;
    }
    this.webgpuQuarantined = true;
    if (this.capabilities) {
      this.capabilities = applyWebgpuQuarantine(this.capabilities);
    }
    this.recordActivity(
      'error',
      `webgpu_quarantined: ${reason} – advertising webgpu=false`,
      {
        taskId: task.id,
        jobId: task.jobId,
        error: errorToString(err)
      }
    );
    this.emitState();
    if (this.worker && this.connectionState === 'connected' && !this.stopRequested) {
      const workerId = this.worker.id;
      const { payload, reportedKey } = this.prepareHeartbeatAffinity({
        ...(this.capabilities ? { capabilities: this.capabilities } : {})
      });
      void this.client
        .heartbeat(workerId, payload)
        .then(() => {
          this.ackAssetHashesKey(workerId, reportedKey);
        })
        .catch(() => {});
    }
  }

  private async performHardReload(drainTimeoutMs = 10_000): Promise<void> {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let timedOut = false;
    try {
      const drain = this.drainAndStop().catch(() => {});
      if (Number.isFinite(drainTimeoutMs) && drainTimeoutMs > 0) {
        await Promise.race([
          drain,
          new Promise<void>((resolve) => {
            timer = setTimeout(() => {
              timedOut = true;
              resolve();
            }, drainTimeoutMs);
          }),
        ]);
      } else {
        await drain;
      }
      if (timedOut) {
        void this.stopNow().catch(() => {});
      }
    } catch {
      // Ignore drain errors during forced hard reload.
    } finally {
      if (timer !== undefined) {
        clearTimeout(timer);
      }
    }
    const win = (globalThis as { window?: { location?: { reload?: () => void } } }).window;
    if (typeof win?.location?.reload === 'function') {
      try {
        win.location.reload();
      } catch {
        // Ignore reload errors in restricted test environments.
      }
    }
  }

  private finalizeShutdown(notifyCoordinator: boolean): Promise<void> {
    if (this.shutdownPromise) {
      return this.shutdownPromise;
    }
    const promise = this.performFinalizeShutdown(notifyCoordinator).finally(() => {
      if (this.shutdownPromise === promise) {
        this.shutdownPromise = null;
      }
    });
    this.shutdownPromise = promise;
    return promise;
  }

  private async performFinalizeShutdown(notifyCoordinator: boolean): Promise<void> {
    this.clearPollTimer();
    this.stopHeartbeat();
    this.clearReconnectTimer();
    this.clearCommandGraceTimer();
    this.stopEventLoopWatchdog();
    this.freezeBackpressureActive = false;
    this.lowBatteryPaused = false;
    this.claimLoopSeq += 1;
    this.isClaiming = false;

    if (this.unsubscribeSse) {
      this.unsubscribeSse();
      this.unsubscribeSse = null;
    }
    this.sseConnected = false;

    this.detachWindowListeners();
    this.detachBatteryListener();
    this.resolveReconnectWaiters();
    if (this.unregisterConsoleCapture) {
      this.unregisterConsoleCapture();
      this.unregisterConsoleCapture = null;
    }
    this.liveTaskProviders.clear();

    const lanes = Array.from(this.activeLanes.values());
    if (lanes.length > 0) {
      await Promise.allSettled(lanes.map((lane) => lane.done));
    }

    if (this.useWakeLock || this.wakeLock.isActive()) {
      await this.wakeLock.disable().catch(() => {});
    }

    const workerId = this.worker?.id;
    if (notifyCoordinator && workerId) {
      await this.safeSetOffline(workerId);
    }

    this.worker = null;
    this.connectionState = 'disconnected';
    this.reconnectAttempts = 0;
    this.reconnectInFlight = false;
    this.reconnectRequestedAfterInFlight = false;
    this.reconnectSeq += 1;
    this.consecutiveNetworkFailures = 0;
    this.preferredResumeTaskId = undefined;
    this.pausedIntent = false;
    this.drainingDisconnect = false;
    this.lastCustomBattery = null;
    this.lastReportedAssetHashesKey = '';
    this.setState('idle');

    if (this.resolveDrain) {
      const resolve = this.resolveDrain;
      this.resolveDrain = null;
      this.drainPromise = null;
      resolve();
    }
  }

  private attachWindowListeners(): void {
    if (
      this.windowListenersAttached ||
      typeof window === 'undefined' ||
      typeof window.addEventListener !== 'function'
    ) {
      return;
    }
    window.addEventListener('beforeunload', this.handleBeforeUnload);
    window.addEventListener('offline', this.handleOffline);
    window.addEventListener('online', this.handleOnline);
    this.windowListenersAttached = true;
  }

  private detachWindowListeners(): void {
    if (
      !this.windowListenersAttached ||
      typeof window === 'undefined' ||
      typeof window.removeEventListener !== 'function'
    ) {
      return;
    }
    window.removeEventListener('beforeunload', this.handleBeforeUnload);
    window.removeEventListener('offline', this.handleOffline);
    window.removeEventListener('online', this.handleOnline);
    this.windowListenersAttached = false;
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
    try {
      navigator.sendBeacon(url, '');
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
    this.logBuffer.push({
      ts: entry.timestamp,
      stream: 'system',
      level: level === 'error' ? 'error' : level === 'warn' ? 'warn' : 'info',
      line: entry.message,
      ...(extra.taskId ? { taskId: extra.taskId } : {})
    });
    this.onActivityCallback?.(entry);
  }

  private applyConstrainedCacheBudget(capabilities: DeviceCapabilities): void {
    if (this.explicitCacheProvided || !isConstrainedBrowser(capabilities)) {
      return;
    }
    const maxMemoryBytes =
      capabilities.platform.trim().toLowerCase() === 'ios'
        ? 16 * 1024 * 1024
        : 32 * 1024 * 1024;
    this.cache.setMaxMemoryBytes?.(maxMemoryBytes);
  }

  private getCachedAssetHashes(): string[] | undefined {
    const cache = this.cache as
      | { listCachedAssetHashes?: (maxCount?: number) => string[] }
      | undefined;
    const hashes = cache?.listCachedAssetHashes?.(64);
    if (!Array.isArray(hashes) || hashes.length === 0) {
      return undefined;
    }
    return hashes;
  }

  private computeAssetHashesSetKey(hashes: string[] | undefined): string {
    if (!hashes || hashes.length === 0) {
      return '';
    }
    return [...hashes].sort().join(',');
  }

  private prepareHeartbeatAffinity<T extends HeartbeatBody>(body: T): {
    payload: HeartbeatBody;
    reportedKey: string | undefined;
  } {
    const hashes = this.getCachedAssetHashes();
    const nextKey = this.computeAssetHashesSetKey(hashes);
    if (nextKey === this.lastReportedAssetHashesKey) {
      return { payload: body, reportedKey: undefined };
    }
    if (!hashes || hashes.length === 0) {
      return {
        payload: {
          ...body,
          cachedAssetHashes: []
        },
        reportedKey: ''
      };
    }
    return {
      payload: {
        ...body,
        cachedAssetHashes: hashes
      },
      reportedKey: nextKey
    };
  }

  private ackAssetHashesKey(workerId: string, reportedKey: string | undefined): void {
    if (reportedKey === undefined) {
      return;
    }
    if (
      this.stopRequested ||
      this.state === 'idle' ||
      this.state === 'reconnecting' ||
      this.worker?.id !== workerId
    ) {
      return;
    }
    this.lastReportedAssetHashesKey = reportedKey;
  }

  private reportCachedAssetHashesIfChanged(workerId: string): void {
    const hashes = this.getCachedAssetHashes();
    const setKey = this.computeAssetHashesSetKey(hashes);
    if (setKey === this.lastReportedAssetHashesKey) {
      return;
    }
    if (
      !this.worker ||
      this.worker.id !== workerId ||
      this.connectionState !== 'connected' ||
      this.stopRequested ||
      this.forceStopping ||
      this.drainingDisconnect ||
      this.state === 'idle' ||
      this.state === 'reconnecting'
    ) {
      return;
    }
    const { payload, reportedKey } = this.prepareHeartbeatAffinity({
      ...(this.capabilities ? { capabilities: this.capabilities } : {})
    });
    void Promise.resolve(this.client.heartbeat(workerId, payload))
      .then(() => {
        this.ackAssetHashesKey(workerId, reportedKey);
      })
      .catch(() => {});
  }
}

function errorToString(err: unknown): string {
  if (err instanceof Error) {
    return err.message;
  }
  return String(err);
}
