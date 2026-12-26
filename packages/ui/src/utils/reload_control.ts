export const AUTO_RESUBSCRIBE_KEY = 'tabgrid.autoResubscribe';
export const PENDING_RELOAD_FROM_KEY = 'tabgrid.pendingReloadFrom';
export const LAST_BUILD_VERSION_KEY = 'tabgrid.lastBuildVersion';

const CACHE_BUST_PARAM = '_v';
const RELOAD_FAILURES_PARAM = '_rf';
const RELATIVE_URL_BASE = 'http://tabgrid.local';

function resolveSessionStorage(storage?: Storage): Storage | null {
  if (storage) {
    return storage;
  }
  try {
    return typeof window !== 'undefined' && window.sessionStorage
      ? window.sessionStorage
      : null;
  } catch {
    return null;
  }
}

function isAbsoluteUrl(href: string): boolean {
  return /^[a-zA-Z][a-zA-Z\d+\-.]*:\/\//.test(href);
}

/**
 * Return a copy of `href` with the `_v` cache-bust query parameter set to `now`,
 * preserving existing query parameters and any hash fragment.
 */
export function buildCacheBustedUrl(href: string, now = Date.now()): string {
  const version = String(Math.floor(now));
  const absolute = isAbsoluteUrl(href);
  try {
    const parsed = new URL(href, absolute ? undefined : RELATIVE_URL_BASE);
    parsed.searchParams.set(CACHE_BUST_PARAM, version);
    if (absolute) {
      return parsed.toString();
    }
    return `${parsed.pathname}${parsed.search}${parsed.hash}`;
  } catch {
    const hashIdx = href.indexOf('#');
    const hash = hashIdx >= 0 ? href.slice(hashIdx) : '';
    const base = hashIdx >= 0 ? href.slice(0, hashIdx) : href;
    const sep = base.includes('?') ? '&' : '?';
    return `${base}${sep}${CACHE_BUST_PARAM}=${encodeURIComponent(version)}${hash}`;
  }
}

/**
 * Return a copy of `href` with the `_v` cache-bust and `_rf` retry-counter query
 * parameters removed, preserving other query parameters and any hash fragment.
 */
export function stripCacheBustParam(href: string): string {
  const absolute = isAbsoluteUrl(href);
  try {
    const parsed = new URL(href, absolute ? undefined : RELATIVE_URL_BASE);
    const hasV = parsed.searchParams.has(CACHE_BUST_PARAM);
    const hasRf = parsed.searchParams.has(RELOAD_FAILURES_PARAM);
    if (!hasV && !hasRf) {
      return href;
    }
    parsed.searchParams.delete(CACHE_BUST_PARAM);
    parsed.searchParams.delete(RELOAD_FAILURES_PARAM);
    if (absolute) {
      return parsed.toString();
    }
    return `${parsed.pathname}${parsed.search}${parsed.hash}`;
  } catch {
    return href;
  }
}

/**
 * Read and clear `tabgrid.autoResubscribe`. Returns true if the previous page
 * requested automatic worker resubscription after reloading.
 */
export function consumeAutoResubscribeFlag(storage?: Storage): boolean {
  const target = resolveSessionStorage(storage);
  if (!target) {
    return false;
  }
  try {
    const value = target.getItem(AUTO_RESUBSCRIBE_KEY);
    if (value !== null) {
      target.removeItem(AUTO_RESUBSCRIBE_KEY);
    }
    return value === '1';
  } catch {
    return false;
  }
}

/**
 * Persist reload handoff state prior to cache-busted navigation so the reloaded
 * page can report reload provenance and auto-resubscribe active volunteers.
 */
export function markReloadPending(opts: {
  wasSubscribed: boolean;
  buildVersion?: string;
  storage?: Storage;
}): void {
  const target = resolveSessionStorage(opts.storage);
  if (!target) {
    return;
  }
  try {
    if (opts.wasSubscribed) {
      target.setItem(AUTO_RESUBSCRIBE_KEY, '1');
    } else {
      target.removeItem(AUTO_RESUBSCRIBE_KEY);
    }
    if (opts.buildVersion) {
      target.setItem(PENDING_RELOAD_FROM_KEY, opts.buildVersion);
    } else {
      target.removeItem(PENDING_RELOAD_FROM_KEY);
    }
  } catch {
    // Ignore storage access errors in restricted environments.
  }
}

/**
 * Decide whether a `worker.reload` SSE event applies to this browser tab.
 * Missing/empty `eventWorkerId` represents a broadcast to all tabs.
 */
export function shouldHandleReloadEvent(
  eventWorkerId: string | undefined,
  myWorkerId: string | null | undefined
): boolean {
  const normalizedTarget = eventWorkerId?.trim();
  if (!normalizedTarget) {
    return true;
  }
  return Boolean(myWorkerId && normalizedTarget === myWorkerId);
}
