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

/**
 * Tracks rolling task durations, throughput (tasks/min), cumulative
 * completed/failed counts, fetched bytes, and a ring buffer of samples for
 * live UI sparklines.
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
    this.durations = [];
    this.completionTimestamps = [];
    this.samples = [];
  }
}
