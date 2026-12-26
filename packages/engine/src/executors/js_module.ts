import { yieldToPaint } from '../paint_yield.js';
import {
  bytesToBase64,
  clampProgress,
  throwIfAborted,
  type ExecutorContext,
  type TaskExecutor,
} from './types.js';

export type JsModuleEntryFn = (
  payload: Record<string, unknown>,
  ctx: ExecutorContext,
) => unknown | Promise<unknown>;

export interface JsModuleExports {
  run?: JsModuleEntryFn;
  default?: JsModuleEntryFn;
  [key: string]: unknown;
}

export type JsModuleLoader = (url: string) => Promise<JsModuleExports>;

export interface JsModuleExecutorOptions {
  /** Custom module loader hook (useful for testing or sandboxed loading). */
  loader?: JsModuleLoader;
  /** Base URL used to resolve relative module entrypoints (e.g. coordinator origin in Node). */
  baseUrl?: string;
  /** Permit javascript data: URLs (disabled by default). */
  allowDataUrls?: boolean;
  /** When true and baseUrl is set, reject http(s):// entrypoints from a different origin. */
  sameOriginOnly?: boolean;
  /** Optional explicit allowlist of permitted http(s) origins (e.g. ["https://cdn.example.com"]). */
  allowedOrigins?: string[];
}

const SCHEME_RE = /^([a-zA-Z][a-zA-Z0-9+.-]*):/;
const ALLOWED_DATA_MIME_RE =
  /^data:(?:text|application)\/javascript(?:;charset=[^;,]+)?(?:;base64)?,/i;
const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;

function assertSafePath(rawPath: string, originalUrl: string): void {
  if (rawPath.includes('\\')) {
    throw new Error(`js-module entrypoint "${originalUrl}" cannot contain backslashes`);
  }
  const pathPart = rawPath.split(/[?#]/, 1)[0] ?? '';
  if (pathPart.split('/').includes('..')) {
    throw new Error(
      `js-module entrypoint "${originalUrl}" cannot contain ".." path-traversal segments`,
    );
  }
  let decoded = pathPart;
  try {
    decoded = decodeURIComponent(pathPart);
  } catch {
    // Reject malformed percent-encoding only if needed; keep raw check above.
    throw new Error(`js-module entrypoint "${originalUrl}" contains malformed percent-encoding`);
  }
  if (decoded.includes('\\')) {
    throw new Error(`js-module entrypoint "${originalUrl}" cannot contain backslashes`);
  }
  if (decoded.split('/').includes('..')) {
    throw new Error(
      `js-module entrypoint "${originalUrl}" cannot contain ".." path-traversal segments`,
    );
  }
}

/**
 * Validates that a module entrypoint is a safe http, https, blob, or relative URL.
 * Rejects backslashes and `..` path-traversal segments.
 * Data URLs are permitted only when explicitly enabled via options.
 */
export function validateModuleUrl(
  rawUrl: string,
  options?: { allowDataUrls?: boolean },
): string {
  if (typeof rawUrl !== 'string') {
    throw new Error('js-module entrypoint must be a string URL');
  }
  const url = rawUrl.trim();
  if (url.length === 0) {
    throw new Error('js-module entrypoint cannot be empty');
  }
  if (CONTROL_CHAR_RE.test(url)) {
    throw new Error('js-module entrypoint contains invalid control characters');
  }
  if (url.startsWith('//')) {
    throw new Error(
      `js-module entrypoint "${url}" cannot be a protocol-relative URL`,
    );
  }

  const schemeMatch = SCHEME_RE.exec(url);
  if (schemeMatch) {
    const scheme = schemeMatch[1]!.toLowerCase();
    if (scheme === 'http' || scheme === 'https' || scheme === 'blob') {
      assertSafePath(url, url);
      let parsed: URL;
      try {
        // Confirm the absolute URL parses cleanly.
        parsed = new URL(url);
      } catch {
        throw new Error(`Invalid js-module URL: "${url}"`);
      }
      if (scheme === 'http' || scheme === 'https') {
        assertSafePath(parsed.pathname, url);
      }
      return url;
    }
    if (scheme === 'data') {
      if (!options?.allowDataUrls) {
        throw new Error(
          'js-module data: URLs are disabled by default for safety',
        );
      }
      if (!ALLOWED_DATA_MIME_RE.test(url)) {
        throw new Error(
          'js-module data: URL must use a JavaScript MIME type (text/javascript or application/javascript)',
        );
      }
      return url;
    }
    throw new Error(
      `Unsupported js-module URL scheme "${scheme}:". Expected http:, https:, blob:, or a relative URL.`,
    );
  }

  // Relative URL (e.g. "./mod.js", "/assets/mod.js", "tasks/mod.js").
  assertSafePath(url, url);
  return url;
}

function isNodeRuntime(): boolean {
  const g = globalThis as {
    window?: unknown;
    document?: unknown;
    process?: { versions?: { node?: unknown } };
  };
  return (
    g.window === undefined &&
    g.document === undefined &&
    typeof g.process?.versions?.node === 'string'
  );
}

function resolveModuleUrl(validatedUrl: string, baseUrl?: string): string {
  if (SCHEME_RE.test(validatedUrl)) {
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

async function loadDefaultModule(
  url: string,
  signal?: AbortSignal,
): Promise<JsModuleExports> {
  if (isNodeRuntime() && /^https?:\/\//i.test(url)) {
    const res = await fetch(url, signal ? { signal } : undefined);
    if (!res.ok) {
      throw new Error(
        `Failed to fetch js-module "${url}" (HTTP ${res.status} ${res.statusText})`,
      );
    }
    const source = await res.text();
    const encoded = bytesToBase64(new TextEncoder().encode(source));
    const dataUrl = `data:text/javascript;base64,${encoded}`;
    return (await import(/* @vite-ignore */ dataUrl)) as JsModuleExports;
  }
  return (await import(/* @vite-ignore */ url)) as JsModuleExports;
}

/**
 * Dynamically imports an ES module entrypoint and executes `mod.run(payload, ctx)`
 * or `mod.default(payload, ctx)`.
 */
export class JsModuleExecutor implements TaskExecutor {
  readonly kind = 'js-module' as const;
  private readonly customLoader?: JsModuleLoader;
  private readonly baseUrl?: string;
  private readonly allowDataUrls: boolean;
  private readonly sameOriginOnly: boolean;
  private readonly allowedOrigins?: string[];

  constructor(options: JsModuleExecutorOptions = {}) {
    this.customLoader = options.loader;
    this.baseUrl = options.baseUrl;
    this.allowDataUrls = options.allowDataUrls ?? false;
    this.sameOriginOnly = options.sameOriginOnly ?? false;
    this.allowedOrigins = options.allowedOrigins;
  }

  private assertOriginAllowed(resolvedUrl: string): void {
    if (!/^https?:\/\//i.test(resolvedUrl)) {
      return;
    }

    const hasExplicitAllowlist =
      Array.isArray(this.allowedOrigins) && this.allowedOrigins.length > 0;
    const enforceSameOrigin = this.sameOriginOnly && Boolean(this.baseUrl?.trim());
    if (!enforceSameOrigin && !hasExplicitAllowlist) {
      return;
    }

    const targetOrigin = new URL(resolvedUrl).origin;
    const permittedOrigins = new Set<string>();
    let baseOrigin: string | undefined;

    if (enforceSameOrigin && this.baseUrl) {
      try {
        baseOrigin = new URL(this.baseUrl).origin;
      } catch {
        throw new Error(
          `Invalid baseUrl "${this.baseUrl}" configured for sameOriginOnly js-module guard`,
        );
      }
      permittedOrigins.add(baseOrigin);
    }

    if (hasExplicitAllowlist && this.allowedOrigins) {
      for (const rawOrigin of this.allowedOrigins) {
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
          `js-module entrypoint "${resolvedUrl}" origin "${targetOrigin}" is not allowed (sameOriginOnly requires "${baseOrigin}")`,
        );
      }
      throw new Error(
        `js-module entrypoint "${resolvedUrl}" origin "${targetOrigin}" is not in allowed origins`,
      );
    }
  }

  async execute(ctx: ExecutorContext): Promise<unknown> {
    throwIfAborted(ctx.signal);

    const entrypoint = ctx.task.entrypoint;
    if (!entrypoint) {
      throw new Error('js-module task is missing required entrypoint URL');
    }

    const validatedUrl = validateModuleUrl(entrypoint, {
      allowDataUrls: this.allowDataUrls,
    });
    const resolvedCandidate = resolveModuleUrl(validatedUrl, this.baseUrl);
    const resolvedUrl =
      resolvedCandidate !== validatedUrl
        ? validateModuleUrl(resolvedCandidate, { allowDataUrls: this.allowDataUrls })
        : validatedUrl;

    this.assertOriginAllowed(resolvedUrl);

    ctx.reportProgress(clampProgress(0.1), `Loading module ${resolvedUrl}`);
    const mod = this.customLoader
      ? await this.customLoader(resolvedUrl)
      : await loadDefaultModule(resolvedUrl, ctx.signal);
    throwIfAborted(ctx.signal);

    if (!mod || typeof mod !== 'object') {
      throw new Error(`Loaded module "${resolvedUrl}" did not return an object`);
    }

    const entryFn =
      typeof mod.run === 'function'
        ? mod.run
        : typeof mod.default === 'function'
          ? mod.default
          : undefined;

    if (!entryFn) {
      throw new Error(
        `Module "${resolvedUrl}" must export a "run" or "default" function`,
      );
    }

    ctx.reportProgress(clampProgress(0.35), 'Executing module');
    await yieldToPaint(ctx.signal);
    throwIfAborted(ctx.signal);
    const result = await entryFn(ctx.task.payload, ctx);
    throwIfAborted(ctx.signal);

    ctx.reportProgress(1, 'Module execution completed');
    return result;
  }
}
