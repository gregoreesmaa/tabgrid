import {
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
  /** Permit javascript data: URLs (disabled by default). */
  allowDataUrls?: boolean;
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

const defaultModuleLoader: JsModuleLoader = async (url: string) => {
  return (await import(/* @vite-ignore */ url)) as JsModuleExports;
};

/**
 * Dynamically imports an ES module entrypoint and executes `mod.run(payload, ctx)`
 * or `mod.default(payload, ctx)`.
 */
export class JsModuleExecutor implements TaskExecutor {
  readonly kind = 'js-module' as const;
  private readonly loader: JsModuleLoader;
  private readonly allowDataUrls: boolean;

  constructor(options: JsModuleExecutorOptions = {}) {
    this.loader = options.loader ?? defaultModuleLoader;
    this.allowDataUrls = options.allowDataUrls ?? false;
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

    ctx.reportProgress(clampProgress(0.1), `Loading module ${validatedUrl}`);
    const mod = await this.loader(validatedUrl);
    throwIfAborted(ctx.signal);

    if (!mod || typeof mod !== 'object') {
      throw new Error(`Loaded module "${validatedUrl}" did not return an object`);
    }

    const entryFn =
      typeof mod.run === 'function'
        ? mod.run
        : typeof mod.default === 'function'
          ? mod.default
          : undefined;

    if (!entryFn) {
      throw new Error(
        `Module "${validatedUrl}" must export a "run" or "default" function`,
      );
    }

    ctx.reportProgress(clampProgress(0.35), 'Executing module');
    const result = await entryFn(ctx.task.payload, ctx);
    throwIfAborted(ctx.signal);

    ctx.reportProgress(1, 'Module execution completed');
    return result;
  }
}
