export const AUTO_RESUBSCRIBE_KEY = 'tabgrid.autoResubscribe';
export const SUBSCRIBED_STORAGE_KEY = 'tabgrid.subscribed';
export const PENDING_RELOAD_FROM_KEY = 'tabgrid.pendingReloadFrom';
export const LAST_BUILD_VERSION_KEY = 'tabgrid.lastBuildVersion';

const CACHE_BUST_PARAM = '_v';
const RELOAD_FAILURES_PARAM = '_rf';
const RELATIVE_URL_BASE = 'http://tabgrid.local';
const DEFAULT_SOFT_RELOAD_TIMEOUT_MS = 8_000;
const DEFAULT_CSS_SWAP_TIMEOUT_MS = 3_000;
const HOT_CSS_ATTR = 'data-tabgrid-css';

export interface TabgridRuntimeWindow extends Window {
  __TABGRID_BOOT_OK__?: (buildVersion?: string) => void;
  __TABGRID_BOOT_FAIL__?: (phase: string, message: string, stack?: string) => void;
  __TABGRID_APP_DISPOSE__?: () => void;
  __TABGRID_PERSISTENT_WAKELOCK__?: unknown;
  __TABGRID_SOFT_RELOAD_ACTIVE__?: boolean;
  __TABGRID_ACTIVE_SCRIPT_SRC__?: string;
}

export interface ParsedBundleAssets {
  scriptSrc: string | null;
  cssHrefs: string[];
}

export interface SoftReloadOptions {
  currentHref: string;
  disposeCurrentApp: () => void;
  fetchImpl?: typeof fetch;
  importModule?: (url: string) => Promise<unknown>;
  swapStylesheets?: (hrefs: string[]) => Promise<void>;
  timeoutMs?: number;
}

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

function resolveLocalStorage(storage?: Storage): Storage | null {
  if (storage) {
    return storage;
  }
  try {
    return typeof window !== 'undefined' && window.localStorage
      ? window.localStorage
      : null;
  } catch {
    return null;
  }
}

/**
 * Read the user's persisted subscription opt-in flag from localStorage.
 * Cleared only when the user explicitly clicks Drain & Stop or Force Stop.
 */
export function getPersistedSubscribed(storage?: Storage): boolean {
  const target = resolveLocalStorage(storage);
  if (!target) {
    return false;
  }
  try {
    return target.getItem(SUBSCRIBED_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

/**
 * Persist or clear the user's subscription opt-in flag in localStorage.
 */
export function setPersistedSubscribed(
  subscribed: boolean,
  storage?: Storage
): void {
  const target = resolveLocalStorage(storage);
  if (!target) {
    return;
  }
  try {
    if (subscribed) {
      target.setItem(SUBSCRIBED_STORAGE_KEY, '1');
    } else {
      target.removeItem(SUBSCRIBED_STORAGE_KEY);
    }
  } catch {
    // Ignore storage access errors in private browsing or restricted contexts.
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

function resolveBaseOrigin(baseOrigin?: string): string | null {
  if (baseOrigin) {
    try {
      const parsed = new URL(baseOrigin);
      if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
        return parsed.origin;
      }
    } catch {
      return null;
    }
    return null;
  }
  try {
    if (typeof window !== 'undefined' && window.location?.origin) {
      const parsed = new URL(window.location.origin);
      if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
        return parsed.origin;
      }
    }
  } catch {
    return null;
  }
  return null;
}

function sanitizeSameOriginAssetUrl(
  raw: string | null | undefined,
  baseOrigin?: string
): string | null {
  if (typeof raw !== 'string') {
    return null;
  }
  const trimmed = raw.trim();
  if (!trimmed || /[\x00-\x1f\x7f\s]/.test(trimmed)) {
    return null;
  }
  // Reject protocol-relative URLs and backslash tricks that browsers normalize to another host.
  if (trimmed.startsWith('//') || trimmed.startsWith('/\\') || trimmed.includes('\\')) {
    return null;
  }
  if (trimmed.startsWith('/')) {
    try {
      const parsed = new URL(trimmed, RELATIVE_URL_BASE);
      if (parsed.origin !== RELATIVE_URL_BASE) {
        return null;
      }
      return `${parsed.pathname}${parsed.search}`;
    } catch {
      return null;
    }
  }
  if (isAbsoluteUrl(trimmed)) {
    const allowedOrigin = resolveBaseOrigin(baseOrigin);
    if (!allowedOrigin) {
      return null;
    }
    try {
      const parsed = new URL(trimmed);
      if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
        return null;
      }
      if (parsed.origin !== allowedOrigin) {
        return null;
      }
      return `${parsed.pathname}${parsed.search}`;
    } catch {
      return null;
    }
  }
  return null;
}

function getAttrValue(attrs: string, name: string): string | null {
  const re = new RegExp(
    `(?:^|\\s)${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)'|([^\\s"'=<>` + '`]+))',
    'i'
  );
  const match = re.exec(attrs);
  if (!match) {
    return null;
  }
  return match[1] ?? match[2] ?? match[3] ?? null;
}

function isStylesheetRel(rel: string | null | undefined): boolean {
  if (!rel) {
    return false;
  }
  return rel
    .toLowerCase()
    .split(/\s+/)
    .includes('stylesheet');
}

/**
 * Parse Vite module script and stylesheet asset URLs from an HTML document,
 * enforcing that every returned URL is root-relative (`/…`) or same-origin.
 */
export function parseBundleAssetsFromHtml(
  html: string,
  baseOrigin?: string
): ParsedBundleAssets {
  let scriptSrc: string | null = null;
  const cssHrefs: string[] = [];
  const seenCss = new Set<string>();

  const addCss = (raw: string | null | undefined) => {
    const sanitized = sanitizeSameOriginAssetUrl(raw, baseOrigin);
    if (sanitized && !seenCss.has(sanitized)) {
      seenCss.add(sanitized);
      cssHrefs.push(sanitized);
    }
  };

  if (typeof DOMParser === 'function') {
    try {
      const doc = new DOMParser().parseFromString(html, 'text/html');
      const scripts = doc.querySelectorAll('script[src]');
      for (const el of scripts) {
        const typeAttr = (el.getAttribute('type') ?? '').trim().toLowerCase();
        if (typeAttr !== 'module') {
          continue;
        }
        const sanitized = sanitizeSameOriginAssetUrl(el.getAttribute('src'), baseOrigin);
        if (sanitized) {
          scriptSrc = sanitized;
          break;
        }
      }
      const links = doc.querySelectorAll('link[rel][href]');
      for (const el of links) {
        if (!isStylesheetRel(el.getAttribute('rel'))) {
          continue;
        }
        addCss(el.getAttribute('href'));
      }
      return { scriptSrc, cssHrefs };
    } catch {
      // Fall through to lightweight regex parser.
    }
  }

  const stripped = html.replace(/<!--[\s\S]*?-->/g, '');
  const scriptRe = /<script\b([^>]*)>/gi;
  let scriptMatch: RegExpExecArray | null;
  while ((scriptMatch = scriptRe.exec(stripped)) !== null) {
    const attrs = scriptMatch[1] ?? '';
    const typeAttr = (getAttrValue(attrs, 'type') ?? '').trim().toLowerCase();
    if (typeAttr !== 'module') {
      continue;
    }
    const sanitized = sanitizeSameOriginAssetUrl(getAttrValue(attrs, 'src'), baseOrigin);
    if (sanitized) {
      scriptSrc = sanitized;
      break;
    }
  }

  const linkRe = /<link\b([^>]*)>/gi;
  let linkMatch: RegExpExecArray | null;
  while ((linkMatch = linkRe.exec(stripped)) !== null) {
    const attrs = linkMatch[1] ?? '';
    if (!isStylesheetRel(getAttrValue(attrs, 'rel'))) {
      continue;
    }
    addCss(getAttrValue(attrs, 'href'));
  }

  return { scriptSrc, cssHrefs };
}

function normalizeStylesheetKey(link: HTMLLinkElement): string {
  const raw = link.getAttribute('href') ?? link.href ?? '';
  return sanitizeSameOriginAssetUrl(raw) ?? raw;
}

async function defaultSwapStylesheets(
  cssHrefs: string[],
  timeoutMs = DEFAULT_CSS_SWAP_TIMEOUT_MS
): Promise<void> {
  if (typeof document === 'undefined' || !document.head || cssHrefs.length === 0) {
    return;
  }

  const existingLinks = Array.from(
    document.head.querySelectorAll<HTMLLinkElement>('link[rel~="stylesheet"]')
  );
  const existingKeys = new Set(existingLinks.map(normalizeStylesheetKey));
  const nextKeys = new Set(cssHrefs);
  const toAppend = cssHrefs.filter((href) => !existingKeys.has(href));

  if (toAppend.length === 0) {
    for (const oldLink of existingLinks) {
      if (!nextKeys.has(normalizeStylesheetKey(oldLink))) {
        oldLink.parentNode?.removeChild(oldLink);
      }
    }
    return;
  }

  const allLoaded = await new Promise<boolean>((resolve) => {
    let remaining = toAppend.length;
    let failed = false;
    let settled = false;
    const cleanups: Array<() => void> = [];

    const finish = (ok: boolean) => {
      if (settled) {
        return;
      }
      settled = true;
      clearTimeout(timer);
      for (const fn of cleanups) {
        fn();
      }
      resolve(ok);
    };

    const timer = setTimeout(() => {
      finish(false);
    }, timeoutMs);

    for (const href of toAppend) {
      const link = document.createElement('link');
      link.rel = 'stylesheet';
      link.href = href;
      link.setAttribute(HOT_CSS_ATTR, '1');

      const onLoad = () => {
        remaining -= 1;
        if (remaining <= 0) {
          finish(!failed);
        }
      };
      const onError = () => {
        failed = true;
        remaining -= 1;
        if (remaining <= 0) {
          finish(false);
        }
      };

      link.addEventListener('load', onLoad, { once: true });
      link.addEventListener('error', onError, { once: true });
      cleanups.push(() => {
        link.removeEventListener('load', onLoad);
        link.removeEventListener('error', onError);
      });
      document.head.appendChild(link);
    }
  });

  if (allLoaded) {
    for (const oldLink of existingLinks) {
      if (!nextKeys.has(normalizeStylesheetKey(oldLink))) {
        oldLink.parentNode?.removeChild(oldLink);
      }
    }
  }
}

function buildModuleImportUrl(scriptSrc: string, now = Date.now()): string {
  const sep = scriptSrc.includes('?') ? '&' : '?';
  return `${scriptSrc}${sep}${CACHE_BUST_PARAM}=${Math.floor(now)}`;
}

/**
 * Perform an in-place hot swap of the Vite JS + CSS bundles without navigating
 * the document, preserving iOS/iPadOS Wake Lock, playing `<video>`, and
 * `AudioContext` across updates. Returns `false` on any failure so callers
 * can fall back to hard navigation.
 */
export async function performSoftReload(opts: SoftReloadOptions): Promise<boolean> {
  const fetchImpl =
    opts.fetchImpl ?? (typeof fetch === 'function' ? fetch : undefined);
  if (!fetchImpl) {
    return false;
  }

  const timeoutMs = opts.timeoutMs ?? DEFAULT_SOFT_RELOAD_TIMEOUT_MS;
  const controller =
    typeof AbortController === 'function' ? new AbortController() : null;
  let timer: ReturnType<typeof setTimeout> | undefined;

  try {
    if (controller) {
      timer = setTimeout(() => {
        try {
          controller.abort();
        } catch {
          // Ignore abort errors.
        }
      }, timeoutMs);
    }

    const htmlRes = await fetchImpl(`/?${CACHE_BUST_PARAM}=${Date.now()}`, {
      cache: 'no-store',
      ...(controller ? { signal: controller.signal } : {})
    });
    if (!htmlRes.ok) {
      return false;
    }

    const html = await htmlRes.text();
    const baseOrigin = resolveBaseOrigin(opts.currentHref);
    const { scriptSrc, cssHrefs } = parseBundleAssetsFromHtml(html, baseOrigin ?? undefined);
    if (!scriptSrc) {
      return false;
    }

    if (timer !== undefined) {
      clearTimeout(timer);
      timer = undefined;
    }

    const swapStylesheets =
      opts.swapStylesheets ??
      ((hrefs: string[]) => defaultSwapStylesheets(hrefs, DEFAULT_CSS_SWAP_TIMEOUT_MS));
    try {
      await swapStylesheets(cssHrefs);
    } catch {
      // Never let a CSS swap failure block the JS hot-swap.
    }

    opts.disposeCurrentApp();

    const runtimeWin =
      typeof window !== 'undefined' ? (window as TabgridRuntimeWindow) : null;
    const prevActiveScriptSrc = runtimeWin?.__TABGRID_ACTIVE_SCRIPT_SRC__;
    if (runtimeWin) {
      runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__ = scriptSrc;
    }

    const importModule =
      opts.importModule ??
      ((url: string) => import(/* @vite-ignore */ url) as Promise<unknown>);
    try {
      await importModule(buildModuleImportUrl(scriptSrc));
    } catch (importErr) {
      if (runtimeWin) {
        if (prevActiveScriptSrc === undefined) {
          delete runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__;
        } else {
          runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__ = prevActiveScriptSrc;
        }
      }
      throw importErr;
    }
    return true;
  } catch {
    return false;
  } finally {
    if (timer !== undefined) {
      clearTimeout(timer);
    }
  }
}
