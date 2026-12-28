import { isConstrainedBrowser } from '../capabilities.js';
import { yieldToPaint } from '../paint_yield.js';
import type { OnnxSessionCache, OrtRuntimeLike } from './onnx.js';
import {
  bytesToBase64,
  clampProgress,
  resolveValidatedModuleUrl,
  throwIfAborted,
  validateModuleUrl,
  type ExecutorContext,
  type TaskExecutor,
} from './types.js';
import {
  WorkerHostBridge,
  dispatchNormalizedLog,
  isDedicatedWorkerSupported,
  type WorkerFactory,
} from './worker_bridge.js';

export { validateModuleUrl };

export type JsModuleExecutionContext = 'main-thread' | 'dedicated-worker' | 'auto';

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
  /** Custom Dedicated Web Worker factory (for testing or custom worker creation). */
  workerFactory?: WorkerFactory;
  /** Optional ONNX Runtime handle exposed as `ctx.ort` on main thread or host RPC bridge. */
  ort?: OrtRuntimeLike;
  /** Optional ONNX Runtime module URL imported inside native Dedicated Web Workers. */
  ortUrl?: string;
  /** Optional shared OnnxSessionCache for host-side `ctx.ort` RPC bridge. */
  sessionCache?: OnnxSessionCache;
  /** Maximum cached ONNX sessions in bridge cache (default: 2). */
  maxOnnxSessions?: number;
  /** Optional diagnostic callback invoked on dedicated-worker fallback warnings. */
  onDiagnostic?: (message: string) => void;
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
 * or `mod.default(payload, ctx)` either on the current thread or inside a
 * Dedicated Web Worker via `WorkerHostBridge`.
 */
export class JsModuleExecutor implements TaskExecutor {
  readonly kind = 'js-module' as const;
  private readonly customLoader?: JsModuleLoader;
  private readonly baseUrl?: string;
  private readonly allowDataUrls: boolean;
  private readonly sameOriginOnly: boolean;
  private readonly allowedOrigins?: string[];
  private readonly workerFactory?: WorkerFactory;
  private readonly ort?: OrtRuntimeLike;
  private readonly ortUrl?: string;
  private readonly onDiagnostic?: (message: string) => void;
  private readonly workerBridge: WorkerHostBridge;

  constructor(options: JsModuleExecutorOptions = {}) {
    this.customLoader = options.loader;
    this.baseUrl = options.baseUrl;
    this.allowDataUrls = options.allowDataUrls ?? false;
    this.sameOriginOnly = options.sameOriginOnly ?? false;
    this.allowedOrigins = options.allowedOrigins;
    this.workerFactory = options.workerFactory;
    this.ort = options.ort;
    this.ortUrl = options.ortUrl;
    this.onDiagnostic = options.onDiagnostic;
    this.workerBridge = new WorkerHostBridge({
      workerFactory: options.workerFactory,
      ort: options.ort,
      ortUrl: options.ortUrl,
      sessionCache: options.sessionCache,
      maxOnnxSessions: options.maxOnnxSessions,
      baseUrl: options.baseUrl,
      allowDataUrls: this.allowDataUrls,
      sameOriginOnly: this.sameOriginOnly,
      allowedOrigins: this.allowedOrigins,
    });
  }

  getWorkerBridge(): WorkerHostBridge {
    return this.workerBridge;
  }

  async dispose(): Promise<void> {
    await this.workerBridge.dispose();
  }

  private resolveExecutionContext(
    payload: Record<string, unknown>,
    ctx: ExecutorContext,
  ): JsModuleExecutionContext {
    const raw = payload.executionContext;
    if (raw === undefined || raw === null) {
      return isConstrainedBrowser(ctx.capabilities) && !this.customLoader
        ? 'auto'
        : 'main-thread';
    }
    if (raw === 'main-thread' || raw === 'dedicated-worker' || raw === 'auto') {
      return raw;
    }
    throw new Error(
      `Invalid js-module executionContext "${String(raw)}". Expected "main-thread", "dedicated-worker", or "auto".`,
    );
  }

  private shouldAttemptDedicatedWorker(
    mode: JsModuleExecutionContext,
    ctx: ExecutorContext,
  ): boolean {
    if (mode === 'dedicated-worker') {
      return true;
    }
    if (mode === 'auto') {
      const req = ctx.task.requirements;
      const payload = ctx.task.payload ?? {};
      return Boolean(
        req?.webgpu === true ||
          req?.gpuExclusive === true ||
          req?.npu === true ||
          payload.useDedicatedWorker === true ||
          payload.ort !== undefined ||
          payload.onnx !== undefined ||
          (isConstrainedBrowser(ctx.capabilities) && !this.customLoader),
      );
    }
    return false;
  }

  private isWorkerDomFallbackError(err: unknown): boolean {
    if (!(err instanceof Error) || err.name !== 'ReferenceError') {
      return false;
    }
    return /\b(?:window|document|HTMLElement|HTMLCanvasElement|Image|localStorage|sessionStorage)\b/.test(
      err.message,
    );
  }

  async execute(ctx: ExecutorContext): Promise<unknown> {
    throwIfAborted(ctx.signal);

    const entrypoint = ctx.task.entrypoint;
    if (!entrypoint) {
      throw new Error('js-module task is missing required entrypoint URL');
    }

    const resolvedUrl = resolveValidatedModuleUrl(entrypoint, {
      baseUrl: this.baseUrl,
      allowDataUrls: this.allowDataUrls,
      sameOriginOnly: this.sameOriginOnly,
      allowedOrigins: this.allowedOrigins,
      label: 'js-module entrypoint',
    });

    const payload = ctx.task.payload ?? {};
    const rawExecMode = payload.executionContext;
    const execMode = this.resolveExecutionContext(payload, ctx);
    if (this.shouldAttemptDedicatedWorker(execMode, ctx)) {
      if (this.ortUrl !== undefined) {
        resolveValidatedModuleUrl(this.ortUrl, {
          baseUrl: this.baseUrl,
          allowDataUrls: this.allowDataUrls,
          sameOriginOnly: this.sameOriginOnly,
          allowedOrigins: this.allowedOrigins,
          label: 'js-module ortUrl',
        });
      }
      if (payload.ortUrl !== undefined && payload.ortUrl !== null) {
        resolveValidatedModuleUrl(payload.ortUrl as string, {
          baseUrl: this.baseUrl,
          allowDataUrls: this.allowDataUrls,
          sameOriginOnly: this.sameOriginOnly,
          allowedOrigins: this.allowedOrigins,
          label: 'js-module ortUrl',
        });
      }
      if (isDedicatedWorkerSupported(this.workerFactory)) {
        ctx.reportProgress(clampProgress(0.1), `Launching dedicated worker for ${resolvedUrl}`);
        try {
          const workerResult = await this.workerBridge.execute({
            moduleUrl: resolvedUrl,
            ctx,
          });
          throwIfAborted(ctx.signal);
          ctx.reportProgress(1, 'Module execution completed');
          return workerResult;
        } catch (err) {
          const allowMainFallback =
            rawExecMode !== 'dedicated-worker' &&
            !ctx.signal.aborted &&
            this.isWorkerDomFallbackError(err);
          if (!allowMainFallback) {
            throw err;
          }
          const diag = `JsModuleExecutor: dedicated worker lacked DOM global (${err instanceof Error ? err.message : String(err)}); retrying on main thread`;
          ctx.appendLog?.('system', 'warn', diag);
          this.onDiagnostic?.(diag);
        }
      } else {
        const diag = `JsModuleExecutor: executionContext="${execMode}" requested for "${resolvedUrl}" but global Worker is unavailable; falling back to main-thread execution`;
        ctx.appendLog?.('system', 'warn', diag);
        this.onDiagnostic?.(diag);
        if (typeof console !== 'undefined' && typeof console.warn === 'function') {
          console.warn(diag);
        }
      }
    }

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

    const resolvedOrt =
      ctx.ort ??
      this.ort ??
      (globalThis as { ort?: OrtRuntimeLike }).ort;
    const execCtx: ExecutorContext = {
      ...ctx,
      log:
        ctx.log ??
        ((levelOrMessage, maybeMessage) =>
          dispatchNormalizedLog(ctx, levelOrMessage, maybeMessage)),
      ...(resolvedOrt ? { ort: resolvedOrt } : {}),
    };

    ctx.reportProgress(clampProgress(0.35), 'Executing module');
    await yieldToPaint(ctx.signal);
    throwIfAborted(ctx.signal);
    const result = await entryFn(payload, execCtx);
    throwIfAborted(ctx.signal);

    ctx.reportProgress(1, 'Module execution completed');
    return result;
  }
}
