import type {
  RunnerPerformanceTelemetry,
  TaskGoalTelemetry,
  WorkerLogEntry,
  WorkerLogLevel,
  WorkerLogStream
} from '@tabgrid/protocol';

export interface TelemetrySample {
  timestamp: number;
  tasksPerMin: number;
  avgMs: number;
  activeLanes: number;
}

export interface TelemetrySnapshot {
  completed: number;
  failed: number;
  bytesFetched: number;
  activeLanes: number;
  avgMs: number;
  p95Ms: number;
  tasksPerMin: number;
  samples: TelemetrySample[];
}

export interface RunnerTelemetryOptions {
  maxLanes: number;
  connectionState: 'connected' | 'reconnecting' | 'disconnected';
  batteryLevel?: number;
  batteryCharging?: boolean;
}

export interface BrowserBatterySnapshot {
  batteryLevel?: number;
  batteryCharging?: boolean;
}

interface BatteryManagerLike {
  level?: number;
  charging?: boolean;
  addEventListener?: (type: string, listener: () => void) => void;
  removeEventListener?: (type: string, listener: () => void) => void;
}

interface NavigatorWithBattery {
  getBattery?: () => Promise<BatteryManagerLike>;
}

export interface GoalProgressTrackerOptions {
  /** Injectable clock for deterministic testing. */
  now?: () => number;
  /** Optional explicit start timestamp in milliseconds. */
  startedAt?: number;
  /** Default unit label (e.g. "numbers", "rows", "scanlines"). */
  unitLabel?: string;
  /** Completed units restored from a checkpoint before new work begins. */
  baselineUnitsDone?: number;
}

export interface GoalProgressUpdate {
  unitsDone?: number;
  unitsTotal?: number;
  unitLabel?: string;
  progress?: number;
  stage?: string;
  message?: string;
  metrics?: Record<string, number>;
}

export interface TelemetryTrackerOptions {
  /** Maximum number of sparkline samples retained in the ring buffer. */
  maxSamples?: number;
  /** Maximum number of recent task durations kept for rolling averages. */
  maxDurations?: number;
  /** Sliding time window in milliseconds used for tasks/min calculation. */
  windowMs?: number;
  /** Injectable clock for deterministic testing. */
  now?: () => number;
}

function clampUnit(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  if (value <= 0) {
    return 0;
  }
  if (value >= 1) {
    return 1;
  }
  return value;
}

function roundTo(value: number, decimals: number): number {
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}

let browserBatteryPromise: Promise<BrowserBatterySnapshot | null> | null = null;
let browserBatteryManager: BatteryManagerLike | null = null;
let browserBatteryListener: (() => void) | null = null;
let cachedBrowserBattery: BrowserBatterySnapshot | null = null;
let browserBatteryInitialized = false;
let browserBatteryEpoch = 0;
const browserBatteryListeners = new Set<(reading: BrowserBatterySnapshot | null) => void>();

function readBatteryManager(manager: BatteryManagerLike): BrowserBatterySnapshot | null {
  const out: BrowserBatterySnapshot = {};
  if (typeof manager.level === 'number' && Number.isFinite(manager.level)) {
    out.batteryLevel = roundTo(clampUnit(manager.level), 2);
  }
  if (typeof manager.charging === 'boolean') {
    out.batteryCharging = manager.charging;
  }
  return out.batteryLevel !== undefined || out.batteryCharging !== undefined ? out : null;
}

function notifyBrowserBatteryListeners(): void {
  const snapshot = cachedBrowserBattery ? { ...cachedBrowserBattery } : null;
  for (const listener of browserBatteryListeners) {
    try {
      listener(snapshot);
    } catch {
      // Never propagate listener errors.
    }
  }
}

/**
 * Lazily samples the browser Battery Status API (`navigator.getBattery()`) once,
 * subscribes to `levelchange` and `chargingchange` updates, and caches the result.
 * Safely returns `null` in environments without `getBattery` (Safari, iOS, Node).
 */
export function sampleBrowserBattery(): Promise<BrowserBatterySnapshot | null> {
  if (browserBatteryPromise) {
    return browserBatteryPromise;
  }
  const nav = (globalThis as { navigator?: NavigatorWithBattery }).navigator;
  if (typeof nav?.getBattery !== 'function') {
    return Promise.resolve(null);
  }

  const epoch = browserBatteryEpoch;
  browserBatteryInitialized = true;
  browserBatteryPromise = Promise.resolve()
    .then(() => nav.getBattery!())
    .then((manager) => {
      if (epoch !== browserBatteryEpoch || !manager || typeof manager !== 'object') {
        return null;
      }
      browserBatteryManager = manager;
      cachedBrowserBattery = readBatteryManager(manager);
      const onChange = () => {
        if (epoch !== browserBatteryEpoch) {
          return;
        }
        cachedBrowserBattery = readBatteryManager(manager);
        notifyBrowserBatteryListeners();
      };
      browserBatteryListener = onChange;
      manager.addEventListener?.('levelchange', onChange);
      manager.addEventListener?.('chargingchange', onChange);
      notifyBrowserBatteryListeners();
      return cachedBrowserBattery ? { ...cachedBrowserBattery } : null;
    })
    .catch(() => null);

  return browserBatteryPromise;
}

/**
 * Subscribes to live browser battery `levelchange` / `chargingchange` updates.
 */
export function onBrowserBatteryChange(
  listener: (reading: BrowserBatterySnapshot | null) => void
): () => void {
  browserBatteryListeners.add(listener);
  return () => {
    browserBatteryListeners.delete(listener);
  };
}

/**
 * Returns the latest cached browser battery reading synchronously, or `null` if unavailable.
 */
export function getCachedBrowserBattery(): BrowserBatterySnapshot | null {
  return cachedBrowserBattery ? { ...cachedBrowserBattery } : null;
}

/**
 * Clears the cached browser battery sampler and detaches event listeners (for tests).
 */
export function resetBrowserBatteryCache(): void {
  browserBatteryEpoch += 1;
  if (browserBatteryManager && browserBatteryListener) {
    browserBatteryManager.removeEventListener?.('levelchange', browserBatteryListener);
    browserBatteryManager.removeEventListener?.('chargingchange', browserBatteryListener);
  }
  browserBatteryPromise = null;
  browserBatteryManager = null;
  browserBatteryListener = null;
  cachedBrowserBattery = null;
  browserBatteryInitialized = false;
  browserBatteryListeners.clear();
}

function readHeapMemoryMb(): { heapUsedMb?: number; heapTotalMb?: number } {
  const perf = (
    globalThis as {
      performance?: {
        memory?: { usedJSHeapSize?: number; totalJSHeapSize?: number };
      };
    }
  ).performance;

  if (perf?.memory) {
    const used = perf.memory.usedJSHeapSize;
    const total = perf.memory.totalJSHeapSize;
    const out: { heapUsedMb?: number; heapTotalMb?: number } = {};
    if (typeof used === 'number' && Number.isFinite(used) && used >= 0) {
      out.heapUsedMb = roundTo(used / (1024 * 1024), 2);
    }
    if (typeof total === 'number' && Number.isFinite(total) && total >= 0) {
      out.heapTotalMb = roundTo(total / (1024 * 1024), 2);
    }
    if (out.heapUsedMb !== undefined || out.heapTotalMb !== undefined) {
      return out;
    }
  }

  const proc = (
    globalThis as {
      process?: {
        memoryUsage?: () => { heapUsed?: number; heapTotal?: number };
      };
    }
  ).process;

  if (typeof proc?.memoryUsage === 'function') {
    try {
      const usage = proc.memoryUsage();
      const out: { heapUsedMb?: number; heapTotalMb?: number } = {};
      if (
        typeof usage.heapUsed === 'number' &&
        Number.isFinite(usage.heapUsed) &&
        usage.heapUsed >= 0
      ) {
        out.heapUsedMb = roundTo(usage.heapUsed / (1024 * 1024), 2);
      }
      if (
        typeof usage.heapTotal === 'number' &&
        Number.isFinite(usage.heapTotal) &&
        usage.heapTotal >= 0
      ) {
        out.heapTotalMb = roundTo(usage.heapTotal / (1024 * 1024), 2);
      }
      return out;
    } catch {
      return {};
    }
  }

  return {};
}

/**
 * Tracks rolling task durations, throughput (tasks/min), cumulative
 * completed/failed counts, fetched bytes, network RTT, and a ring buffer of
 * samples for live UI sparklines.
 */
export class TelemetryTracker {
  private readonly maxSamples: number;
  private readonly maxDurations: number;
  private readonly windowMs: number;
  private readonly now: () => number;

  private completedCount = 0;
  private failedCount = 0;
  private bytesFetchedTotal = 0;
  private activeLanesCount = 0;
  private latestRttMs: number | undefined;

  private durations: number[] = [];
  private completionTimestamps: number[] = [];
  private samples: TelemetrySample[] = [];

  constructor(opts: TelemetryTrackerOptions = {}) {
    this.maxSamples = Math.max(1, Math.floor(opts.maxSamples ?? 60));
    this.maxDurations = Math.max(1, Math.floor(opts.maxDurations ?? 100));
    this.windowMs = Math.max(1_000, opts.windowMs ?? 60_000);
    this.now = opts.now ?? (() => Date.now());
  }

  private pushDuration(durationMs: number): void {
    if (!Number.isFinite(durationMs) || durationMs < 0) {
      return;
    }
    this.durations.push(durationMs);
    if (this.durations.length > this.maxDurations) {
      this.durations.splice(0, this.durations.length - this.maxDurations);
    }
  }

  private pruneWindow(currentMs: number): void {
    const cutoff = currentMs - this.windowMs;
    let firstKeep = 0;
    while (
      firstKeep < this.completionTimestamps.length &&
      this.completionTimestamps[firstKeep] < cutoff
    ) {
      firstKeep++;
    }
    if (firstKeep > 0) {
      this.completionTimestamps.splice(0, firstKeep);
    }
  }

  recordTaskCompleted(durationMs: number): void {
    const ts = this.now();
    this.completedCount++;
    this.pushDuration(durationMs);
    this.completionTimestamps.push(ts);
    this.pruneWindow(ts);
  }

  recordTaskFailed(durationMs?: number): void {
    this.failedCount++;
    if (typeof durationMs === 'number') {
      this.pushDuration(durationMs);
    }
  }

  recordBytesFetched(bytes: number): void {
    if (Number.isFinite(bytes) && bytes > 0) {
      this.bytesFetchedTotal += bytes;
    }
  }

  recordRtt(rttMs: number): void {
    if (Number.isFinite(rttMs) && rttMs >= 0) {
      this.latestRttMs = rttMs;
    }
  }

  setActiveLanes(count: number): void {
    if (Number.isFinite(count)) {
      this.activeLanesCount = Math.max(0, Math.floor(count));
    }
  }

  getAverageMs(): number {
    if (this.durations.length === 0) {
      return 0;
    }
    let sum = 0;
    for (const d of this.durations) {
      sum += d;
    }
    return sum / this.durations.length;
  }

  getP95Ms(): number {
    if (this.durations.length === 0) {
      return 0;
    }
    const sorted = [...this.durations].sort((a, b) => a - b);
    const idx = Math.min(sorted.length - 1, Math.ceil(sorted.length * 0.95) - 1);
    return sorted[Math.max(0, idx)];
  }

  getTasksPerMin(): number {
    const ts = this.now();
    this.pruneWindow(ts);
    return (this.completionTimestamps.length * 60_000) / this.windowMs;
  }

  buildRunnerTelemetry(opts: RunnerTelemetryOptions): RunnerPerformanceTelemetry {
    const sampledAt = this.now();
    this.pruneWindow(sampledAt);
    const maxLanes = Number.isFinite(opts.maxLanes)
      ? Math.max(0, Math.floor(opts.maxLanes))
      : 0;
    const cpuLoadPct =
      maxLanes > 0
        ? roundTo(Math.min(100, Math.max(0, (this.activeLanesCount / maxLanes) * 100)), 1)
        : 0;
    const heap = readHeapMemoryMb();

    const telemetry: RunnerPerformanceTelemetry = {
      sampledAt,
      cpuLoadPct,
      activeLanes: this.activeLanesCount,
      maxLanes,
      tasksPerMin: (this.completionTimestamps.length * 60_000) / this.windowMs,
      avgTaskMs: this.getAverageMs(),
      connectionState: opts.connectionState,
    };

    if (heap.heapUsedMb !== undefined) {
      telemetry.heapUsedMb = heap.heapUsedMb;
    }
    if (heap.heapTotalMb !== undefined) {
      telemetry.heapTotalMb = heap.heapTotalMb;
    }
    if (this.durations.length > 0) {
      telemetry.p95TaskMs = this.getP95Ms();
    }
    if (this.latestRttMs !== undefined) {
      telemetry.networkRttMs = this.latestRttMs;
    }
    if (typeof opts.batteryLevel === 'number' && Number.isFinite(opts.batteryLevel)) {
      telemetry.batteryLevel = roundTo(clampUnit(opts.batteryLevel), 2);
    }
    if (typeof opts.batteryCharging === 'boolean') {
      telemetry.batteryCharging = opts.batteryCharging;
    }

    if (telemetry.batteryLevel === undefined && telemetry.batteryCharging === undefined) {
      if (!browserBatteryInitialized) {
        void sampleBrowserBattery();
      }
      if (cachedBrowserBattery) {
        if (cachedBrowserBattery.batteryLevel !== undefined) {
          telemetry.batteryLevel = cachedBrowserBattery.batteryLevel;
        }
        if (cachedBrowserBattery.batteryCharging !== undefined) {
          telemetry.batteryCharging = cachedBrowserBattery.batteryCharging;
        }
      }
    }

    return telemetry;
  }

  sample(): TelemetrySample {
    const timestamp = this.now();
    this.pruneWindow(timestamp);
    const entry: TelemetrySample = {
      timestamp,
      tasksPerMin: (this.completionTimestamps.length * 60_000) / this.windowMs,
      avgMs: this.getAverageMs(),
      activeLanes: this.activeLanesCount
    };
    this.samples.push(entry);
    if (this.samples.length > this.maxSamples) {
      this.samples.splice(0, this.samples.length - this.maxSamples);
    }
    return { ...entry };
  }

  getSamples(): TelemetrySample[] {
    return this.samples.map((s) => ({ ...s }));
  }

  getSnapshot(): TelemetrySnapshot {
    return {
      completed: this.completedCount,
      failed: this.failedCount,
      bytesFetched: this.bytesFetchedTotal,
      activeLanes: this.activeLanesCount,
      avgMs: this.getAverageMs(),
      p95Ms: this.getP95Ms(),
      tasksPerMin: this.getTasksPerMin(),
      samples: this.getSamples()
    };
  }

  reset(): void {
    this.completedCount = 0;
    this.failedCount = 0;
    this.bytesFetchedTotal = 0;
    this.activeLanesCount = 0;
    this.latestRttMs = undefined;
    this.durations = [];
    this.completionTimestamps = [];
    this.samples = [];
  }
}

/**
 * Tracks per-task goal completion progress, throughput (units/sec), and ETA.
 */
export class GoalProgressTracker {
  private readonly now: () => number;
  private startedAt: number;
  private baselineUnitsDone: number;
  private unitsDone: number | undefined;
  private unitsTotal: number | undefined;
  private unitLabel: string | undefined;
  private stage: string | undefined;
  private message: string | undefined;
  private metrics: Record<string, number> | undefined;
  private lastProgress = 0;

  constructor(opts: GoalProgressTrackerOptions = {}) {
    this.now = opts.now ?? (() => Date.now());
    this.startedAt = opts.startedAt ?? this.now();
    this.baselineUnitsDone =
      typeof opts.baselineUnitsDone === 'number' &&
      Number.isFinite(opts.baselineUnitsDone) &&
      opts.baselineUnitsDone >= 0
        ? opts.baselineUnitsDone
        : 0;
    this.unitLabel = opts.unitLabel;
  }

  update(input: GoalProgressUpdate): TaskGoalTelemetry {
    if (typeof input.unitsDone === 'number' && Number.isFinite(input.unitsDone) && input.unitsDone >= 0) {
      this.unitsDone = input.unitsDone;
    }
    if (typeof input.unitsTotal === 'number' && Number.isFinite(input.unitsTotal) && input.unitsTotal >= 0) {
      this.unitsTotal = input.unitsTotal;
    }
    if (input.unitLabel !== undefined) {
      this.unitLabel = input.unitLabel;
    }
    if (input.stage !== undefined) {
      this.stage = input.stage;
    }
    if (input.message !== undefined) {
      this.message = input.message;
    }
    if (input.metrics !== undefined) {
      const nextMetrics: Record<string, number> = { ...(this.metrics ?? {}) };
      for (const [k, v] of Object.entries(input.metrics)) {
        if (
          k !== '__proto__' &&
          k !== 'constructor' &&
          k !== 'prototype' &&
          typeof v === 'number' &&
          Number.isFinite(v)
        ) {
          nextMetrics[k] = v;
        }
      }
      if (Object.keys(nextMetrics).length > 0) {
        this.metrics = nextMetrics;
      }
    }

    let progress = this.lastProgress;
    if (typeof input.progress === 'number' && Number.isFinite(input.progress)) {
      progress = clampUnit(input.progress);
    } else if (
      this.unitsDone !== undefined &&
      this.unitsTotal !== undefined &&
      this.unitsTotal > 0
    ) {
      progress = clampUnit(this.unitsDone / this.unitsTotal);
    }
    this.lastProgress = progress;

    const elapsedMs = Math.max(0, this.now() - this.startedAt);
    const elapsedSec = elapsedMs / 1000;

    let unitsPerSec: number | undefined;
    let etaMs: number | undefined;
    const deltaUnits =
      this.unitsDone !== undefined ? this.unitsDone - this.baselineUnitsDone : undefined;

    if (
      this.unitsDone !== undefined &&
      deltaUnits !== undefined &&
      deltaUnits > 0 &&
      elapsedSec > 0
    ) {
      unitsPerSec = deltaUnits / elapsedSec;
      if (
        Number.isFinite(unitsPerSec) &&
        unitsPerSec > 0 &&
        this.unitsTotal !== undefined &&
        this.unitsTotal >= this.unitsDone
      ) {
        const remaining = this.unitsTotal - this.unitsDone;
        etaMs = remaining === 0 ? 0 : (remaining / unitsPerSec) * 1000;
      }
    } else if (progress >= 1) {
      etaMs = 0;
    } else if (this.unitsDone === undefined && progress > 0 && elapsedMs > 0) {
      etaMs = (elapsedMs * (1 - progress)) / progress;
    }

    const goal: TaskGoalTelemetry = { progress };
    if (this.unitsDone !== undefined) {
      goal.unitsDone = this.unitsDone;
    }
    if (this.unitsTotal !== undefined) {
      goal.unitsTotal = this.unitsTotal;
    }
    if (this.unitLabel !== undefined) {
      goal.unitLabel = this.unitLabel;
    }
    if (unitsPerSec !== undefined && Number.isFinite(unitsPerSec) && unitsPerSec >= 0) {
      goal.unitsPerSec = unitsPerSec;
    }
    if (etaMs !== undefined && Number.isFinite(etaMs) && etaMs >= 0) {
      goal.etaMs = etaMs;
    }
    if (this.stage !== undefined) {
      goal.stage = this.stage;
    }
    if (this.message !== undefined) {
      goal.message = this.message;
    }
    if (this.metrics !== undefined) {
      goal.metrics = { ...this.metrics };
    }
    return goal;
  }

  reset(startedAt?: number, baselineUnitsDone = 0): void {
    this.startedAt = startedAt ?? this.now();
    this.baselineUnitsDone =
      Number.isFinite(baselineUnitsDone) && baselineUnitsDone >= 0
        ? baselineUnitsDone
        : 0;
    this.unitsDone = undefined;
    this.unitsTotal = undefined;
    this.stage = undefined;
    this.message = undefined;
    this.metrics = undefined;
    this.lastProgress = 0;
  }
}

export interface WorkerLogRingBufferOptions {
  maxLines?: number;
  maxBytes?: number;
  maxLineChars?: number;
  now?: () => number;
}

/**
 * Lightweight bounded in-memory ring buffer retaining recent worker logs
 * (~200 lines / ~16 KB by default) for zero-overhead on-demand inspection.
 */
export class WorkerLogRingBuffer {
  private readonly maxLines: number;
  private readonly maxBytes: number;
  private readonly maxLineChars: number;
  private readonly now: () => number;
  private readonly entries: Array<{ entry: WorkerLogEntry; bytes: number }> = [];
  private totalBytes = 0;

  constructor(opts: WorkerLogRingBufferOptions = {}) {
    this.maxLines = Math.max(1, Math.floor(opts.maxLines ?? 200));
    this.maxBytes = Math.max(256, Math.floor(opts.maxBytes ?? 16_384));
    this.maxLineChars = Math.max(128, Math.floor(opts.maxLineChars ?? 2_048));
    this.now = opts.now ?? (() => Date.now());
  }

  push(input: {
    ts?: number;
    stream: WorkerLogStream;
    level?: WorkerLogLevel;
    line: string;
    taskId?: string;
  }): void {
    const rawLine = typeof input.line === 'string' ? input.line : String(input.line ?? '');
    const normalized = rawLine.replace(/\r?\n$/, '');
    if (normalized.length === 0) {
      return;
    }
    const line =
      normalized.length > this.maxLineChars
        ? normalized.slice(0, this.maxLineChars)
        : normalized;
    const entry: WorkerLogEntry = {
      ts: typeof input.ts === 'number' && Number.isFinite(input.ts) ? input.ts : this.now(),
      stream: input.stream,
      level: input.level ?? 'info',
      line,
      ...(input.taskId ? { taskId: input.taskId } : {})
    };
    const bytes = line.length * 2 + 64;
    this.entries.push({ entry, bytes });
    this.totalBytes += bytes;

    while (
      this.entries.length > this.maxLines ||
      (this.totalBytes > this.maxBytes && this.entries.length > 1)
    ) {
      const removed = this.entries.shift();
      if (removed) {
        this.totalBytes -= removed.bytes;
      }
    }
  }

  getEntries(taskId?: string): WorkerLogEntry[] {
    if (!taskId) {
      return this.entries.map((item) => ({ ...item.entry }));
    }
    return this.entries
      .filter((item) => item.entry.taskId === taskId)
      .map((item) => ({ ...item.entry }));
  }

  getStreamTail(stream: WorkerLogStream, taskId?: string): string {
    const lines: string[] = [];
    for (const item of this.entries) {
      if (item.entry.stream !== stream) {
        continue;
      }
      if (taskId && item.entry.taskId !== taskId) {
        continue;
      }
      lines.push(item.entry.line);
    }
    return lines.join('\n');
  }

  get size(): number {
    return this.entries.length;
  }

  clear(): void {
    this.entries.length = 0;
    this.totalBytes = 0;
  }
}
