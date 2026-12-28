import type {
  AssetRef,
  DeviceCapabilities,
  TaskRecord,
  WorkerLogLevel,
  WorkerLogStream,
} from '@tabgrid/protocol';
import {
  OnnxSessionCache,
  buildOnnxSessionCacheKey,
  buildOrtFeeds,
  serializeOrtTensor,
  type OrtInferenceSessionLike,
  type OrtRuntimeLike,
  type OrtSessionOptionsLike,
} from './onnx.js';
import {
  clampProgress,
  createAbortError,
  resolveValidatedModuleUrl,
  throwIfAborted,
  type ExecutorContext,
  type ReportGoalInput,
  type SaveCheckpointOptions,
} from './types.js';

export interface WorkerMessageEventLike<T = unknown> {
  data: T;
}

export interface WorkerErrorEventLike {
  message?: string;
  error?: unknown;
  filename?: string;
  lineno?: number;
  colno?: number;
}

export interface DedicatedWorkerLike {
  onmessage: ((event: WorkerMessageEventLike) => void) | null;
  onerror: ((event: WorkerErrorEventLike) => void) | null;
  onmessageerror?: ((event: WorkerMessageEventLike) => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
}

export interface WorkerFactoryParams {
  scriptUrl: string;
  moduleUrl: string;
  task: TaskRecord;
  capabilities: DeviceCapabilities;
}

export type WorkerFactory = (params: WorkerFactoryParams) => DedicatedWorkerLike;

export interface OnnxCreateSessionRpcArgs {
  modelAssetId?: string;
  modelUrl?: string;
  modelSha256?: string;
  executionProviders?: string[];
  sessionOptions?: OrtSessionOptionsLike;
}

export interface OnnxRunRpcArgs {
  sessionId: string;
  feeds: Record<string, unknown>;
  outputNames?: string[];
}

export type WorkerBridgeRpcMethod =
  | 'fetchAsset'
  | 'saveCheckpoint'
  | 'ort.createSession'
  | 'ort.run'
  | 'ort.release';

export type WorkerBridgeHostMessage =
  | {
      type: 'init';
      moduleUrl: string;
      task: TaskRecord;
      capabilities: DeviceCapabilities;
      ortUrl?: string;
      ortExecutionProviders?: string[];
      maxOnnxSessions?: number;
    }
  | {
      type: 'rpc-response';
      id: string;
      ok: true;
      result: unknown;
    }
  | {
      type: 'rpc-response';
      id: string;
      ok: false;
      error: { name?: string; message: string };
    };

export type WorkerBridgeWorkerMessage =
  | {
      type: 'rpc-request';
      id: string;
      method: WorkerBridgeRpcMethod;
      args: unknown[];
    }
  | {
      type: 'progress';
      progress: number;
      message?: string;
    }
  | {
      type: 'goal';
      goal: ReportGoalInput;
    }
  | {
      type: 'log';
      stream?: WorkerLogStream;
      level?: WorkerLogLevel;
      line: string;
    }
  | {
      type: 'result';
      value: unknown;
    }
  | {
      type: 'error';
      error: { name?: string; message: string; stack?: string };
    };

export interface WorkerHostBridgeOptions {
  /** Custom worker factory (for deterministic unit testing or custom worker environments). */
  workerFactory?: WorkerFactory;
  /** Optional host ONNX Runtime for RPC-backed `ctx.ort` calls. */
  ort?: OrtRuntimeLike;
  /** Optional ONNX Runtime module URL imported inside native Dedicated Web Workers. */
  ortUrl?: string;
  /** Base URL used to resolve relative module and ORT URLs. */
  baseUrl?: string;
  /** Permit javascript data: URLs for module and ORT URLs (disabled by default). */
  allowDataUrls?: boolean;
  /** When true and baseUrl is set, reject cross-origin http(s):// module and ORT URLs. */
  sameOriginOnly?: boolean;
  /** Optional explicit allowlist of permitted http(s) origins for module and ORT URLs. */
  allowedOrigins?: string[];
  /** Optional shared ONNX session cache used by host-side ORT RPCs. */
  sessionCache?: OnnxSessionCache;
  /** Max ONNX sessions cached when constructing an internal OnnxSessionCache (default: 2). */
  maxOnnxSessions?: number;
  /** @deprecated Unused; model URLs route through ctx.fetchAsset for URL validation and byte-cap enforcement. */
  fetchImpl?: typeof fetch;
}

export function isDedicatedWorkerSupported(workerFactory?: WorkerFactory): boolean {
  if (typeof workerFactory === 'function') {
    return true;
  }
  return typeof (globalThis as { Worker?: unknown }).Worker === 'function';
}

function normalizeLogLevel(raw: unknown): WorkerLogLevel {
  return raw === 'warn' || raw === 'error' ? raw : 'info';
}

export function dispatchNormalizedLog(
  ctx: Pick<ExecutorContext, 'appendLog' | 'log'>,
  levelOrMessage: WorkerLogLevel | string,
  maybeMessage?: string,
  stream: WorkerLogStream = 'console',
): void {
  let level: WorkerLogLevel = 'info';
  let line: string;
  if (maybeMessage !== undefined) {
    level = normalizeLogLevel(levelOrMessage);
    line = String(maybeMessage);
  } else {
    line = String(levelOrMessage);
  }
  if (typeof ctx.appendLog === 'function') {
    ctx.appendLog(stream, level, line);
    return;
  }
  if (level === 'error') {
    console.error(line);
  } else if (level === 'warn') {
    console.warn(line);
  } else {
    console.log(line);
  }
}

/**
 * Generates the self-contained ES module bootstrap script executed inside native
 * browser Dedicated Web Workers. Provides `ctx.fetchAsset`, `ctx.reportProgress`,
 * `ctx.reportGoal`, `ctx.log`, `ctx.appendLog`, `ctx.saveCheckpoint`, and `ctx.ort`
 * (using worker-local ORT + LRU session cache when available, or host RPC fallback).
 */
export function buildDedicatedWorkerBootstrapSource(): string {
  return `
const pendingRpc = new Map();
let rpcSeq = 0;

function postRpc(method, args) {
  const id = 'rpc-' + (++rpcSeq);
  return new Promise((resolve, reject) => {
    pendingRpc.set(id, { resolve, reject });
    self.postMessage({ type: 'rpc-request', id, method, args });
  });
}

function normalizeProviders(list) {
  if (!Array.isArray(list)) return null;
  const cleaned = list
    .filter((p) => typeof p === 'string' && p.trim().length > 0)
    .map((p) => p.trim());
  return cleaned.length > 0 ? cleaned : null;
}

function createWorkerLocalOrtWrapper(rawOrt, maxSessions) {
  const limit = Number.isFinite(maxSessions) && maxSessions >= 0 ? Math.floor(maxSessions) : 2;
  const cache = new Map();
  const buildKey = (modelId, providers) => (modelId || '') + '|' + (providers || []).join(',');
  return {
    env: rawOrt.env,
    Tensor: rawOrt.Tensor,
    InferenceSession: {
      async create(model, options) {
        const providers = normalizeProviders(options && options.executionProviders) || ['webgpu', 'wasm'];
        const modelKey =
          (options && (options.modelSha256 || options.modelUrl)) ||
          (typeof model === 'string' ? model : '');
        const key = modelKey ? buildKey(modelKey, providers) : '';
        if (key && limit > 0 && cache.has(key)) {
          const hit = cache.get(key);
          cache.delete(key);
          cache.set(key, hit);
          return hit;
        }
        const session = await rawOrt.InferenceSession.create(model, options);
        if (key && limit > 0) {
          while (cache.size >= limit) {
            const oldestKey = cache.keys().next().value;
            if (oldestKey === undefined) break;
            const oldest = cache.get(oldestKey);
            cache.delete(oldestKey);
            try { await (oldest && oldest.release && oldest.release()); } catch {}
          }
          cache.set(key, session);
        }
        return session;
      }
    }
  };
}

function createRpcOrtWrapper(defaultProviders) {
  return {
    InferenceSession: {
      async create(model, options) {
        const providers =
          normalizeProviders(options && options.executionProviders) ||
          normalizeProviders(defaultProviders) ||
          ['webgpu', 'wasm'];
        const meta = await postRpc('ort.createSession', [{
          modelAssetId: typeof model === 'string' && !/^https?:/i.test(model) ? model : undefined,
          modelUrl: typeof model === 'string' && /^https?:/i.test(model) ? model : undefined,
          modelSha256: options && options.modelSha256,
          executionProviders: providers,
          sessionOptions: options
        }]);
        return {
          inputNames: meta.inputNames,
          outputNames: meta.outputNames,
          executionProvider: meta.executionProvider,
          async run(feeds, outputNames) {
            const res = await postRpc('ort.run', [{
              sessionId: meta.sessionId,
              feeds,
              outputNames: Array.isArray(outputNames) ? outputNames : undefined
            }]);
            return res.outputs;
          },
          async release() {
            await postRpc('ort.release', [meta.sessionId]);
          }
        };
      }
    }
  };
}

self.onmessage = async (event) => {
  const msg = event && event.data;
  if (!msg || typeof msg !== 'object') return;

  if (msg.type === 'rpc-response') {
    const entry = pendingRpc.get(msg.id);
    if (!entry) return;
    pendingRpc.delete(msg.id);
    if (msg.ok) {
      entry.resolve(msg.result);
    } else {
      const err = new Error((msg.error && msg.error.message) || 'Worker RPC failed');
      if (msg.error && msg.error.name) err.name = msg.error.name;
      entry.reject(err);
    }
    return;
  }

  if (msg.type !== 'init') return;

  try {
    let localOrt = null;
    if (msg.ortUrl) {
      const importedOrt = await import(/* @vite-ignore */ msg.ortUrl);
      localOrt = (importedOrt && importedOrt.default) || importedOrt;
    } else if (self.ort && self.ort.InferenceSession) {
      localOrt = self.ort;
    }

    const ort = localOrt
      ? createWorkerLocalOrtWrapper(localOrt, msg.maxOnnxSessions)
      : createRpcOrtWrapper(msg.ortExecutionProviders);

    const abortController = new AbortController();
    const ctx = {
      task: msg.task,
      capabilities: msg.capabilities,
      signal: abortController.signal,
      checkpoint: msg.task && msg.task.checkpoint,
      fetchAsset(assetOrId) {
        return postRpc('fetchAsset', [assetOrId]);
      },
      reportProgress(progress, message) {
        self.postMessage({ type: 'progress', progress, message });
      },
      reportGoal(goal) {
        self.postMessage({ type: 'goal', goal });
      },
      appendLog(stream, level, line) {
        self.postMessage({ type: 'log', stream, level, line });
      },
      log(levelOrMessage, maybeMessage) {
        if (maybeMessage !== undefined) {
          self.postMessage({ type: 'log', stream: 'console', level: levelOrMessage, line: String(maybeMessage) });
        } else {
          self.postMessage({ type: 'log', stream: 'console', level: 'info', line: String(levelOrMessage) });
        }
      },
      saveCheckpoint(state, opts) {
        return postRpc('saveCheckpoint', [state, opts]);
      },
      ort
    };

    const mod = await import(/* @vite-ignore */ msg.moduleUrl);
    const entryFn =
      typeof mod.run === 'function'
        ? mod.run
        : typeof mod.default === 'function'
          ? mod.default
          : null;
    if (!entryFn) {
      throw new Error('Module "' + msg.moduleUrl + '" must export a "run" or "default" function');
    }

    const value = await entryFn(msg.task && msg.task.payload ? msg.task.payload : {}, ctx);
    self.postMessage({ type: 'result', value });
  } catch (err) {
    const name = err && typeof err === 'object' && err.name ? String(err.name) : 'Error';
    const message = err && typeof err === 'object' && err.message ? String(err.message) : String(err);
    const stack = err && typeof err === 'object' && err.stack ? String(err.stack) : undefined;
    self.postMessage({ type: 'error', error: { name, message, stack } });
  }
};
`;
}

/**
 * Host-side bridge coordinating Dedicated Web Worker execution, transferable
 * `fetchAsset` RPCs, progress/goal/log forwarding, host `ctx.ort` RPC fallback
 * backed by `OnnxSessionCache`, and immediate worker termination on abort/timeout.
 */
export class WorkerHostBridge {
  private readonly workerFactory?: WorkerFactory;
  private readonly injectedOrt?: OrtRuntimeLike;
  private readonly ortUrl?: string;
  private readonly baseUrl?: string;
  private readonly allowDataUrls: boolean;
  private readonly sameOriginOnly: boolean;
  private readonly allowedOrigins?: string[];
  private readonly sessionCache: OnnxSessionCache;
  private readonly maxOnnxSessions: number;
  private sessionSeq = 0;

  constructor(options: WorkerHostBridgeOptions = {}) {
    this.workerFactory = options.workerFactory;
    this.injectedOrt = options.ort;
    this.ortUrl = options.ortUrl;
    this.baseUrl = options.baseUrl;
    this.allowDataUrls = options.allowDataUrls ?? false;
    this.sameOriginOnly = options.sameOriginOnly ?? false;
    this.allowedOrigins = options.allowedOrigins;
    this.maxOnnxSessions =
      typeof options.maxOnnxSessions === 'number' &&
      Number.isFinite(options.maxOnnxSessions) &&
      options.maxOnnxSessions >= 0
        ? Math.floor(options.maxOnnxSessions)
        : 2;
    this.sessionCache =
      options.sessionCache ?? new OnnxSessionCache({ maxSessions: this.maxOnnxSessions });
  }

  getSessionCache(): OnnxSessionCache {
    return this.sessionCache;
  }

  async dispose(): Promise<void> {
    await this.sessionCache.dispose();
  }

  async execute(params: { moduleUrl: string; ctx: ExecutorContext }): Promise<unknown> {
    const { moduleUrl, ctx } = params;
    throwIfAborted(ctx.signal);

    const urlPolicy = {
      baseUrl: this.baseUrl,
      allowDataUrls: this.allowDataUrls,
      sameOriginOnly: this.sameOriginOnly,
      allowedOrigins: this.allowedOrigins,
    };

    const resolvedModuleUrl = resolveValidatedModuleUrl(moduleUrl, {
      ...urlPolicy,
      label: 'js-module entrypoint',
    });

    const resolvedDefaultOrtUrl =
      this.ortUrl !== undefined
        ? resolveValidatedModuleUrl(this.ortUrl, {
            ...urlPolicy,
            label: 'js-module ortUrl',
          })
        : undefined;

    const rawPayloadOrtUrl = ctx.task.payload?.ortUrl;
    const resolvedPayloadOrtUrl =
      rawPayloadOrtUrl !== undefined && rawPayloadOrtUrl !== null
        ? resolveValidatedModuleUrl(rawPayloadOrtUrl as string, {
            ...urlPolicy,
            label: 'js-module ortUrl',
          })
        : undefined;

    const effectiveOrtUrl = resolvedPayloadOrtUrl ?? resolvedDefaultOrtUrl;
    const payloadProviders = Array.isArray(ctx.task.payload?.executionProviders)
      ? ctx.task.payload.executionProviders
          .filter((p): p is string => typeof p === 'string' && p.trim().length > 0)
          .map((p) => p.trim())
      : undefined;

    let scriptUrl = 'tabgrid-dedicated-worker://bootstrap.mjs';
    let createdBlobUrl = false;
    if (
      typeof Blob === 'function' &&
      typeof URL !== 'undefined' &&
      typeof URL.createObjectURL === 'function'
    ) {
      const source = buildDedicatedWorkerBootstrapSource();
      scriptUrl = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
      createdBlobUrl = true;
    }

    const factory: WorkerFactory =
      this.workerFactory ??
      ((cfg) => {
        const WorkerCtor = (
          globalThis as {
            Worker?: new (
              url: string,
              opts?: { type?: 'classic' | 'module'; name?: string },
            ) => DedicatedWorkerLike;
          }
        ).Worker;
        if (typeof WorkerCtor !== 'function') {
          throw new Error('Global Worker constructor is unavailable');
        }
        return new WorkerCtor(cfg.scriptUrl, {
          type: 'module',
          name: `tabgrid-${cfg.task.id}`,
        });
      });

    let worker: DedicatedWorkerLike;
    try {
      worker = factory({
        scriptUrl,
        moduleUrl: resolvedModuleUrl,
        task: ctx.task,
        capabilities: ctx.capabilities,
      });
    } catch (err) {
      if (createdBlobUrl && typeof URL !== 'undefined' && typeof URL.revokeObjectURL === 'function') {
        URL.revokeObjectURL(scriptUrl);
      }
      throw err;
    }

    const localSessions = new Map<
      string,
      { session: OrtInferenceSessionLike; cacheKey: string; release: () => Promise<void> }
    >();

    return new Promise<unknown>((resolve, reject) => {
      let settled = false;

      const cleanup = (): void => {
        worker.onmessage = null;
        worker.onerror = null;
        if ('onmessageerror' in worker) {
          worker.onmessageerror = null;
        }
        ctx.signal.removeEventListener('abort', onAbort);
        for (const entry of localSessions.values()) {
          void entry.release().catch(() => {});
        }
        localSessions.clear();
        try {
          worker.terminate();
        } catch {
          // Ignore errors terminating already-exited workers.
        }
        if (
          createdBlobUrl &&
          typeof URL !== 'undefined' &&
          typeof URL.revokeObjectURL === 'function'
        ) {
          URL.revokeObjectURL(scriptUrl);
        }
      };

      const settleResolve = (value: unknown): void => {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        resolve(value);
      };

      const settleReject = (err: unknown): void => {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        reject(err);
      };

      const onAbort = (): void => {
        const reason = ctx.signal.reason;
        const abortErr =
          reason instanceof Error
            ? reason
            : createAbortError(
                typeof reason === 'string' && reason.length > 0
                  ? reason
                  : 'Dedicated worker task aborted',
              );
        settleReject(abortErr);
      };

      ctx.signal.addEventListener('abort', onAbort, { once: true });
      if (ctx.signal.aborted) {
        onAbort();
        return;
      }

      const sendRpcResponse = (
        id: string,
        ok: boolean,
        payloadOrErr: unknown,
        transfer?: Transferable[],
      ): void => {
        if (settled || ctx.signal.aborted) {
          return;
        }
        if (ok) {
          const msg: WorkerBridgeHostMessage = {
            type: 'rpc-response',
            id,
            ok: true,
            result: payloadOrErr,
          };
          if (transfer && transfer.length > 0) {
            worker.postMessage(msg, transfer);
          } else {
            worker.postMessage(msg);
          }
          return;
        }
        const errObj = payloadOrErr instanceof Error ? payloadOrErr : new Error(String(payloadOrErr));
        const msg: WorkerBridgeHostMessage = {
          type: 'rpc-response',
          id,
          ok: false,
          error: {
            name: errObj.name,
            message: errObj.message,
          },
        };
        worker.postMessage(msg);
      };

      const handleRpc = async (
        id: string,
        method: WorkerBridgeRpcMethod,
        args: unknown[],
      ): Promise<void> => {
        try {
          if (method === 'fetchAsset') {
            const assetOrId = args[0] as AssetRef | string;
            const buffer = await ctx.fetchAsset(assetOrId);
            if (settled || ctx.signal.aborted) {
              return;
            }
            const transfer = buffer instanceof ArrayBuffer ? [buffer] : undefined;
            sendRpcResponse(id, true, buffer, transfer);
            return;
          }

          if (method === 'saveCheckpoint') {
            if (!ctx.saveCheckpoint) {
              sendRpcResponse(id, true, null);
              return;
            }
            await ctx.saveCheckpoint(args[0], args[1] as SaveCheckpointOptions | undefined);
            sendRpcResponse(id, true, null);
            return;
          }

          if (method === 'ort.createSession') {
            const ort =
              ctx.ort ??
              this.injectedOrt ??
              (globalThis as { ort?: OrtRuntimeLike }).ort;
            if (!ort || typeof ort.InferenceSession?.create !== 'function') {
              throw new Error('ONNX Runtime is unavailable on host bridge');
            }
            const req = (args[0] ?? {}) as OnnxCreateSessionRpcArgs;
            const cleanedProviders = Array.isArray(req.executionProviders)
              ? req.executionProviders
                  .filter((p): p is string => typeof p === 'string' && p.trim().length > 0)
                  .map((p) => p.trim())
              : [];
            const providers = cleanedProviders.length > 0 ? cleanedProviders : ['webgpu', 'wasm'];
            const matchedAsset = req.modelAssetId
              ? ctx.task.assets.find(
                  (a) => a.id === req.modelAssetId || a.cacheKey === req.modelAssetId,
                )
              : undefined;
            const modelSha256 = req.modelSha256?.trim() || matchedAsset?.sha256;
            const modelUrl = req.modelUrl?.trim() || matchedAsset?.url || req.modelAssetId;
            const cacheKey = buildOnnxSessionCacheKey({
              modelSha256,
              modelUrl,
              executionProviders: providers,
            });
            const { session, release } = await this.sessionCache.acquire(
              cacheKey,
              async () => {
                let bytes: ArrayBuffer;
                if (req.modelAssetId) {
                  bytes = await ctx.fetchAsset(req.modelAssetId);
                } else if (req.modelUrl && req.modelUrl.trim().length > 0) {
                  const trimmedUrl = req.modelUrl.trim();
                  bytes = await ctx.fetchAsset({
                    id: trimmedUrl,
                    url: trimmedUrl,
                    ...(modelSha256 ? { sha256: modelSha256 } : {}),
                  });
                } else {
                  throw new Error('ort.createSession requires modelAssetId or modelUrl');
                }
                return ort.InferenceSession.create(new Uint8Array(bytes), {
                  ...(req.sessionOptions ?? {}),
                  executionProviders: providers,
                });
              },
              { signal: ctx.signal },
            );
            if (settled || ctx.signal.aborted) {
              await release().catch(() => {});
              return;
            }
            this.sessionSeq += 1;
            const sessionId = `ort-sess-${this.sessionSeq}`;
            localSessions.set(sessionId, { session, cacheKey, release });
            sendRpcResponse(id, true, {
              sessionId,
              cacheKey,
              inputNames: session.inputNames ?? [],
              outputNames: session.outputNames ?? [],
              executionProvider: session.executionProvider ?? providers[0] ?? 'wasm',
            });
            return;
          }

          if (method === 'ort.run') {
            const ort =
              ctx.ort ??
              this.injectedOrt ??
              (globalThis as { ort?: OrtRuntimeLike }).ort;
            if (!ort) {
              throw new Error('ONNX Runtime is unavailable on host bridge');
            }
            const req = (args[0] ?? {}) as OnnxRunRpcArgs;
            const entry = localSessions.get(req.sessionId);
            if (!entry) {
              throw new Error(`Unknown ONNX session handle "${req.sessionId}"`);
            }
            const feeds = buildOrtFeeds(ort, req.feeds ?? {});
            const rawOutputs =
              req.outputNames && req.outputNames.length > 0
                ? await entry.session.run(feeds, req.outputNames)
                : await entry.session.run(feeds);
            const outputs: Record<string, ReturnType<typeof serializeOrtTensor>> = {};
            for (const [name, tensor] of Object.entries(rawOutputs)) {
              outputs[name] = serializeOrtTensor(tensor);
            }
            sendRpcResponse(id, true, { outputs });
            return;
          }

          if (method === 'ort.release') {
            const sessionId = String(args[0] ?? '');
            const entry = localSessions.get(sessionId);
            localSessions.delete(sessionId);
            if (entry) {
              await entry.release();
            }
            sendRpcResponse(id, true, null);
            return;
          }

          throw new Error(`Unsupported worker RPC method "${String(method)}"`);
        } catch (err) {
          sendRpcResponse(id, false, err);
        }
      };

      worker.onmessage = (event: WorkerMessageEventLike) => {
        if (settled) {
          return;
        }
        const msg = event?.data as WorkerBridgeWorkerMessage | undefined;
        if (!msg || typeof msg !== 'object') {
          return;
        }

        if (msg.type === 'rpc-request') {
          void handleRpc(msg.id, msg.method, Array.isArray(msg.args) ? msg.args : []);
          return;
        }

        if (msg.type === 'progress') {
          ctx.reportProgress(clampProgress(msg.progress), msg.message);
          return;
        }

        if (msg.type === 'goal') {
          ctx.reportGoal?.(msg.goal);
          return;
        }

        if (msg.type === 'log') {
          dispatchNormalizedLog(
            ctx,
            msg.level ?? 'info',
            msg.line,
            msg.stream ?? 'console',
          );
          return;
        }

        if (msg.type === 'result') {
          settleResolve(msg.value);
          return;
        }

        if (msg.type === 'error') {
          const workerErr = new Error(msg.error?.message || 'Dedicated worker task failed');
          if (msg.error?.name) {
            workerErr.name = msg.error.name;
          }
          if (msg.error?.stack) {
            workerErr.stack = msg.error.stack;
          }
          settleReject(workerErr);
        }
      };

      worker.onerror = (event: WorkerErrorEventLike) => {
        if (event?.error instanceof Error) {
          settleReject(event.error);
          return;
        }
        const detail = event?.message || 'Dedicated worker crashed';
        settleReject(new Error(detail));
      };

      if ('onmessageerror' in worker) {
        worker.onmessageerror = () => {
          settleReject(new Error('Dedicated worker message deserialization error'));
        };
      }

      const effectiveMaxOnnxSessions =
        ctx.capabilities.platform.trim().toLowerCase() === 'ios'
          ? Math.min(this.maxOnnxSessions, 1)
          : this.maxOnnxSessions;

      const initMsg: WorkerBridgeHostMessage = {
        type: 'init',
        moduleUrl: resolvedModuleUrl,
        task: ctx.task,
        capabilities: ctx.capabilities,
        ...(effectiveOrtUrl ? { ortUrl: effectiveOrtUrl } : {}),
        ...(payloadProviders && payloadProviders.length > 0
          ? { ortExecutionProviders: payloadProviders }
          : {}),
        maxOnnxSessions: effectiveMaxOnnxSessions,
      };
      worker.postMessage(initMsg);
    });
  }
}
