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
import type { OrtRuntimeLike } from './onnx.js';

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
  /** Convenience log helper forwarded to the worker log stream. */
  log?: (levelOrMessage: WorkerLogLevel | string, message?: string) => void;
  /** Optional host/worker ONNX Runtime handle (with session caching when available). */
  ort?: OrtRuntimeLike;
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

const MODULE_SCHEME_RE = /^([a-zA-Z][a-zA-Z0-9+.-]*):/;
const ALLOWED_MODULE_DATA_MIME_RE =
  /^data:(?:text|application)\/javascript(?:;charset=[^;,]+)?(?:;base64)?,/i;
const MODULE_CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;

export interface ModuleUrlPolicyOptions {
  baseUrl?: string;
  allowDataUrls?: boolean;
  sameOriginOnly?: boolean;
  allowedOrigins?: string[];
  label?: string;
}

function assertSafeModulePath(rawPath: string, originalUrl: string, label: string): void {
  if (rawPath.includes('\\')) {
    throw new Error(`${label} "${originalUrl}" cannot contain backslashes`);
  }
  const pathPart = rawPath.split(/[?#]/, 1)[0] ?? '';
  if (pathPart.split('/').includes('..')) {
    throw new Error(
      `${label} "${originalUrl}" cannot contain ".." path-traversal segments`,
    );
  }
  let decoded = pathPart;
  try {
    decoded = decodeURIComponent(pathPart);
  } catch {
    throw new Error(`${label} "${originalUrl}" contains malformed percent-encoding`);
  }
  if (decoded.includes('\\')) {
    throw new Error(`${label} "${originalUrl}" cannot contain backslashes`);
  }
  if (decoded.split('/').includes('..')) {
    throw new Error(
      `${label} "${originalUrl}" cannot contain ".." path-traversal segments`,
    );
  }
}

/**
 * Validates that a module URL is a safe http, https, blob, or relative URL.
 * Rejects backslashes and `..` path-traversal segments.
 * Data URLs are permitted only when explicitly enabled via options.
 */
export function validateModuleUrl(
  rawUrl: string,
  options?: { allowDataUrls?: boolean; label?: string },
): string {
  const label = options?.label ?? 'js-module entrypoint';
  if (typeof rawUrl !== 'string') {
    throw new Error(`${label} must be a string URL`);
  }
  const url = rawUrl.trim();
  if (url.length === 0) {
    throw new Error(`${label} cannot be empty`);
  }
  if (MODULE_CONTROL_CHAR_RE.test(url)) {
    throw new Error(`${label} contains invalid control characters`);
  }
  if (url.startsWith('//')) {
    throw new Error(`${label} "${url}" cannot be a protocol-relative URL`);
  }

  const schemeMatch = MODULE_SCHEME_RE.exec(url);
  if (schemeMatch) {
    const scheme = schemeMatch[1]!.toLowerCase();
    if (scheme === 'http' || scheme === 'https' || scheme === 'blob') {
      assertSafeModulePath(url, url, label);
      let parsed: URL;
      try {
        parsed = new URL(url);
      } catch {
        throw new Error(`Invalid ${label} URL: "${url}"`);
      }
      if (scheme === 'http' || scheme === 'https') {
        assertSafeModulePath(parsed.pathname, url, label);
      }
      return url;
    }
    if (scheme === 'data') {
      if (!options?.allowDataUrls) {
        throw new Error(`${label} data: URLs are disabled by default for safety`);
      }
      if (!ALLOWED_MODULE_DATA_MIME_RE.test(url)) {
        throw new Error(
          `${label} data: URL must use a JavaScript MIME type (text/javascript or application/javascript)`,
        );
      }
      return url;
    }
    throw new Error(
      `Unsupported ${label} URL scheme "${scheme}:". Expected http:, https:, blob:, or a relative URL.`,
    );
  }

  assertSafeModulePath(url, url, label);
  return url;
}

export function resolveModuleUrl(validatedUrl: string, baseUrl?: string): string {
  if (MODULE_SCHEME_RE.test(validatedUrl)) {
    return validatedUrl;
  }
  const explicitBase = baseUrl?.trim();
  const locHref = (globalThis as { location?: { href?: unknown } }).location?.href;
  const fallbackBase =
    typeof locHref === 'string' && locHref.trim().length > 0 ? locHref.trim() : undefined;
  const effectiveBase = explicitBase && explicitBase.length > 0 ? explicitBase : fallbackBase;
  if (!effectiveBase) {
    return validatedUrl;
  }
  return new URL(validatedUrl, effectiveBase).href;
}

export function assertModuleOriginAllowed(
  resolvedUrl: string,
  options: Pick<ModuleUrlPolicyOptions, 'baseUrl' | 'sameOriginOnly' | 'allowedOrigins' | 'label'> = {},
): void {
  if (!/^https?:\/\//i.test(resolvedUrl)) {
    return;
  }

  const label = options.label ?? 'js-module entrypoint';
  const hasExplicitAllowlist =
    Array.isArray(options.allowedOrigins) && options.allowedOrigins.length > 0;
  const enforceSameOrigin = Boolean(options.sameOriginOnly && options.baseUrl?.trim());
  if (!enforceSameOrigin && !hasExplicitAllowlist) {
    return;
  }

  const targetOrigin = new URL(resolvedUrl).origin;
  const permittedOrigins = new Set<string>();
  let baseOrigin: string | undefined;

  if (enforceSameOrigin && options.baseUrl) {
    try {
      baseOrigin = new URL(options.baseUrl).origin;
    } catch {
      throw new Error(
        `Invalid baseUrl "${options.baseUrl}" configured for sameOriginOnly js-module guard`,
      );
    }
    permittedOrigins.add(baseOrigin);
  }

  if (hasExplicitAllowlist && options.allowedOrigins) {
    for (const rawOrigin of options.allowedOrigins) {
      const trimmed = rawOrigin.trim();
      if (trimmed.length === 0) {
        continue;
      }
      try {
        permittedOrigins.add(new URL(trimmed).origin);
      } catch {
        throw new Error(
          `Invalid origin "${rawOrigin}" configured in js-module allowedOrigins`,
        );
      }
    }
  }

  if (!permittedOrigins.has(targetOrigin)) {
    if (enforceSameOrigin && baseOrigin && !hasExplicitAllowlist) {
      throw new Error(
        `${label} "${resolvedUrl}" origin "${targetOrigin}" is not allowed (sameOriginOnly requires "${baseOrigin}")`,
      );
    }
    throw new Error(
      `${label} "${resolvedUrl}" origin "${targetOrigin}" is not in allowed origins`,
    );
  }
}

export function resolveValidatedModuleUrl(
  rawUrl: string,
  options: ModuleUrlPolicyOptions = {},
): string {
  const validatedUrl = validateModuleUrl(rawUrl, {
    allowDataUrls: options.allowDataUrls,
    label: options.label,
  });
  const resolvedCandidate = resolveModuleUrl(validatedUrl, options.baseUrl);
  const resolvedUrl =
    resolvedCandidate !== validatedUrl
      ? validateModuleUrl(resolvedCandidate, {
          allowDataUrls: options.allowDataUrls,
          label: options.label,
        })
      : validatedUrl;
  assertModuleOriginAllowed(resolvedUrl, options);
  return resolvedUrl;
}
