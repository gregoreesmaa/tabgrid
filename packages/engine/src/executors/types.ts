import type {
  AssetRef,
  DeviceCapabilities,
  ExecutorKind,
  LiveTaskLogSnapshot,
  TaskCheckpoint,
  TaskRecord,
  WorkerLogLevel,
  WorkerLogStream,
} from '@tabgrid/protocol';

export interface SaveCheckpointOptions {
  progress?: number;
  unitsDone?: number;
  unitsTotal?: number;
  stage?: string;
  message?: string;
}

export interface ReportGoalInput {
  unitsDone?: number;
  unitsTotal?: number;
  unitLabel?: string;
  progress?: number;
  stage?: string;
  message?: string;
  metrics?: Record<string, number>;
}

export type LiveTaskSnapshotProvider = () => Partial<LiveTaskLogSnapshot> & {
  childPid?: number;
  childCommand?: string;
};

/**
 * Runtime context passed to every executor when running a leased task.
 */
export interface ExecutorContext {
  task: TaskRecord;
  capabilities: DeviceCapabilities;
  fetchAsset: (assetOrId: AssetRef | string) => Promise<ArrayBuffer>;
  reportProgress: (progress: number, message?: string) => void;
  signal: AbortSignal;
  /** Latest committed checkpoint from a prior attempt or runner, if any. */
  checkpoint?: TaskCheckpoint;
  /** Persist a resumable checkpoint during long-running task execution. */
  saveCheckpoint?: (state: unknown, opts?: SaveCheckpointOptions) => Promise<void>;
  /** Report structured goal-completion progress for live ETA/rate telemetry. */
  reportGoal?: (goal: ReportGoalInput) => void;
  /** Append a structured log line into the worker's local ring buffer (zero network overhead). */
  appendLog?: (stream: WorkerLogStream, level: WorkerLogLevel, line: string) => void;
  /** Register an on-demand provider for live task stdout/stderr/metrics/childPid inspection. */
  setLiveTaskProvider?: (provider: LiveTaskSnapshotProvider | null) => void;
}

/**
 * Contract implemented by all pluggable TabGrid task executors.
 */
export interface TaskExecutor {
  readonly kind: ExecutorKind;
  execute(ctx: ExecutorContext): Promise<unknown>;
}

/**
 * Creates a standardized AbortError instance compatible with both browsers and Node.
 */
export function createAbortError(message = 'Task execution aborted'): Error {
  if (typeof DOMException === 'function') {
    return new DOMException(message, 'AbortError');
  }
  const error = new Error(message);
  error.name = 'AbortError';
  return error;
}

/**
 * Throws an AbortError if the provided AbortSignal has already been aborted.
 */
export function throwIfAborted(signal: AbortSignal): void {
  if (signal.aborted) {
    const reason = signal.reason;
    if (reason instanceof Error) {
      throw reason;
    }
    throw createAbortError(
      typeof reason === 'string' && reason.length > 0
        ? reason
        : 'Task execution aborted',
    );
  }
}

/**
 * Clamps a numeric progress value into the inclusive [0, 1] range.
 */
export function clampProgress(value: number): number {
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

/**
 * Returns a monotonic timestamp in milliseconds.
 */
export function nowMs(): number {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

/**
 * Computes a deterministic 32-bit FNV-1a checksum formatted as an 8-char hex string.
 */
export function fnv1aHex(bytes: Uint8Array): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i += 1) {
    hash ^= bytes[i]!;
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}

/**
 * Encodes a Uint8Array to a standard base64 string without relying on Node globals
 * or overflowing the argument stack on large buffers.
 */
export function bytesToBase64(bytes: Uint8Array): string {
  if (typeof btoa === 'function') {
    const chunkSize = 0x8000;
    let binary = '';
    for (let i = 0; i < bytes.length; i += chunkSize) {
      const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
      binary += String.fromCharCode(...slice);
    }
    return btoa(binary);
  }

  const alphabet =
    'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  let out = '';
  for (let i = 0; i < bytes.length; i += 3) {
    const a = bytes[i]!;
    const b = i + 1 < bytes.length ? bytes[i + 1]! : 0;
    const c = i + 2 < bytes.length ? bytes[i + 2]! : 0;
    const triple = (a << 16) | (b << 8) | c;
    out += alphabet[(triple >> 18) & 0x3f]!;
    out += alphabet[(triple >> 12) & 0x3f]!;
    out += i + 1 < bytes.length ? alphabet[(triple >> 6) & 0x3f]! : '=';
    out += i + 2 < bytes.length ? alphabet[triple & 0x3f]! : '=';
  }
  return out;
}
