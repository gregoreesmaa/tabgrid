export type DiagnosticSource = 'ui' | 'engine' | 'executor' | 'coordinator' | 'cli' | string;
export type DiagnosticLevel = 'info' | 'warn' | 'error';

export interface ClientDiagnosticInput {
  source: 'ui' | 'engine' | 'executor';
  level: DiagnosticLevel;
  category: string;
  message: string;
  stack?: string;
  workerId?: string;
  taskId?: string;
  context?: Record<string, unknown>;
}

export interface DiagnosticEvent {
  id?: number | string;
  timestamp: number;
  source: DiagnosticSource;
  level: DiagnosticLevel;
  category: string;
  message: string;
  stack?: string;
  workerId?: string;
  taskId?: string;
  context?: Record<string, unknown>;
}

const MAX_MESSAGE_LENGTH = 2000;
const MAX_STACK_LENGTH = 8000;
const DEDUP_WINDOW_MS = 10_000;
const RATE_WINDOW_MS = 10_000;
const MAX_EVENTS_PER_WINDOW = 20;

const recentByKey = new Map<string, number>();
const sentTimestamps: number[] = [];

function normalizeBaseUrl(baseUrl: string): string {
  return baseUrl.trim().replace(/\/+$/, '');
}

function truncateField(value: string, maxLength: number): string {
  if (value.length <= maxLength) {
    return value;
  }
  return `${value.slice(0, Math.max(0, maxLength - 3))}...`;
}

function shouldSendDiagnostic(key: string, now: number): boolean {
  // Prune stale dedup entries.
  for (const [entryKey, ts] of recentByKey) {
    if (now - ts >= DEDUP_WINDOW_MS) {
      recentByKey.delete(entryKey);
    }
  }
  if (recentByKey.has(key)) {
    return false;
  }

  // Prune stale rate-limit timestamps.
  while (sentTimestamps.length > 0 && now - sentTimestamps[0]! >= RATE_WINDOW_MS) {
    sentTimestamps.shift();
  }
  if (sentTimestamps.length >= MAX_EVENTS_PER_WINDOW) {
    return false;
  }

  recentByKey.set(key, now);
  sentTimestamps.push(now);
  return true;
}

/**
 * Reset client-side diagnostic dedup and rate-limit state (useful in tests).
 */
export function resetDiagnosticsLimiter(): void {
  recentByKey.clear();
  sentTimestamps.length = 0;
}

/**
 * Send a structured diagnostic event to the coordinator without blocking UI work.
 */
export function reportClientDiagnostic(
  baseUrl: string,
  event: ClientDiagnosticInput
): void {
  if (typeof fetch !== 'function') {
    return;
  }
  const base = normalizeBaseUrl(baseUrl);
  if (!base) {
    return;
  }

  const now = Date.now();
  const rawMessage = String(event.message ?? '').trim();
  const message = truncateField(rawMessage || 'Unknown diagnostic event', MAX_MESSAGE_LENGTH);
  const stack =
    event.stack !== undefined
      ? truncateField(String(event.stack), MAX_STACK_LENGTH)
      : undefined;

  const dedupKey = `${base}|${event.source}|${event.level}|${event.category}|${message}`;
  if (!shouldSendDiagnostic(dedupKey, now)) {
    return;
  }

  const payload: Record<string, unknown> = {
    source: event.source,
    level: event.level,
    category: event.category,
    message,
    timestamp: now
  };
  if (stack !== undefined) {
    payload.stack = stack;
  }
  if (event.workerId !== undefined) {
    payload.workerId = event.workerId;
  }
  if (event.taskId !== undefined) {
    payload.taskId = event.taskId;
  }
  if (event.context !== undefined) {
    payload.context = event.context;
  }

  try {
    void fetch(`${base}/api/diagnostics`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      keepalive: true
    }).catch(() => {});
  } catch {
    // Never allow diagnostic reporting to interrupt normal execution.
  }
}

/**
 * Attach global window error and unhandledrejection listeners that forward
 * uncaught failures to the coordinator diagnostics endpoint.
 */
export function installGlobalErrorCapture(
  getBaseUrl: () => string,
  getWorkerId: () => string | undefined
): () => void {
  if (typeof window === 'undefined' || typeof window.addEventListener !== 'function') {
    return () => {};
  }

  const onError = (event: ErrorEvent) => {
    const err = event.error instanceof Error ? event.error : undefined;
    const message =
      event.message || err?.message || 'Uncaught window error';
    const stack = err?.stack;
    const context: Record<string, unknown> = {};
    if (event.filename) {
      context.filename = event.filename;
    }
    if (typeof event.lineno === 'number' && event.lineno > 0) {
      context.lineno = event.lineno;
    }
    if (typeof event.colno === 'number' && event.colno > 0) {
      context.colno = event.colno;
    }

    reportClientDiagnostic(getBaseUrl(), {
      source: 'ui',
      level: 'error',
      category: 'window.error',
      message,
      ...(stack !== undefined ? { stack } : {}),
      ...(getWorkerId() !== undefined ? { workerId: getWorkerId() } : {}),
      ...(Object.keys(context).length > 0 ? { context } : {})
    });
  };

  const onUnhandledRejection = (event: PromiseRejectionEvent) => {
    const reason = event.reason;
    const err = reason instanceof Error ? reason : undefined;
    const message = err
      ? err.message || 'Unhandled promise rejection'
      : typeof reason === 'string' && reason.length > 0
        ? reason
        : 'Unhandled promise rejection';
    const stack = err?.stack;

    reportClientDiagnostic(getBaseUrl(), {
      source: 'ui',
      level: 'error',
      category: 'unhandledrejection',
      message,
      ...(stack !== undefined ? { stack } : {}),
      ...(getWorkerId() !== undefined ? { workerId: getWorkerId() } : {})
    });
  };

  window.addEventListener('error', onError);
  window.addEventListener('unhandledrejection', onUnhandledRejection);

  return () => {
    window.removeEventListener('error', onError);
    window.removeEventListener('unhandledrejection', onUnhandledRejection);
  };
}

/**
 * Normalize diagnostic list payloads returned by GET /api/diagnostics.
 */
export function normalizeDiagnosticsResponse(payload: unknown): DiagnosticEvent[] {
  if (Array.isArray(payload)) {
    return payload as DiagnosticEvent[];
  }
  if (typeof payload === 'object' && payload !== null) {
    const record = payload as Record<string, unknown>;
    if (Array.isArray(record.events)) {
      return record.events as DiagnosticEvent[];
    }
    if (Array.isArray(record.diagnostics)) {
      return record.diagnostics as DiagnosticEvent[];
    }
  }
  return [];
}
