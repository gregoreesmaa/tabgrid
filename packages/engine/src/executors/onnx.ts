import {
  clampProgress,
  createAbortError,
  throwIfAborted,
  type ExecutorContext,
  type TaskExecutor,
} from './types.js';

export interface OrtTensorLike {
  readonly type: string;
  readonly dims: readonly number[];
  readonly data: ArrayLike<number | string | boolean>;
}

export interface OrtInferenceSessionLike {
  readonly inputNames?: readonly string[];
  readonly outputNames?: readonly string[];
  readonly executionProvider?: string;
  run(
    feeds: Record<string, unknown>,
    fetchesOrOptions?: unknown,
    options?: unknown,
  ): Promise<Record<string, OrtTensorLike>>;
  release?(): Promise<void> | void;
}

export interface OrtSessionOptionsLike {
  executionProviders?: string[];
  graphOptimizationLevel?: string;
  [key: string]: unknown;
}

export interface OrtTensorConstructorLike {
  new (
    type: string,
    data: ArrayLike<number | string | boolean> | ArrayBufferView,
    dims: readonly number[],
  ): OrtTensorLike;
}

export interface OrtRuntimeLike {
  InferenceSession: {
    create(
      model: ArrayBuffer | Uint8Array | string,
      options?: OrtSessionOptionsLike,
    ): Promise<OrtInferenceSessionLike>;
  };
  Tensor?: OrtTensorConstructorLike;
  env?: Record<string, unknown>;
}

export interface OnnxSessionCacheKeyParams {
  modelSha256?: string;
  modelUrl?: string;
  executionProviders?: readonly string[];
}

export interface OnnxSessionCacheOptions {
  /** Maximum number of compiled sessions kept warm in LRU cache (default: 2). */
  maxSessions?: number;
}

export interface OnnxRuntimeExecutorOptions {
  /** Optional injected ONNX Runtime object (defaults to ctx.ort or globalThis.ort). */
  ort?: OrtRuntimeLike;
  /** Optional shared LRU session cache (defaults to a 2-slot OnnxSessionCache). */
  sessionCache?: OnnxSessionCache;
  /** Maximum cached sessions when creating an internal OnnxSessionCache (default: 2). */
  maxSessions?: number;
  /** Default execution providers when payload omits `executionProviders` (default: ['webgpu', 'wasm']). */
  defaultProviders?: string[];
  /** Custom fetch implementation used when fetching remote `modelUrl` directly. */
  fetchImpl?: typeof fetch;
}

export interface SerializedOnnxTensor {
  type: string;
  dims: number[];
  data: Array<number | string | boolean>;
}

export interface OnnxRuntimeTaskResult {
  outputs: Record<string, SerializedOnnxTensor>;
  executionProvider: string;
  cacheHit: boolean;
  cacheKey: string;
}

const DEFAULT_MAX_SESSIONS = 2;

function normalizeModelSha256(sha256?: string): string {
  if (typeof sha256 !== 'string') {
    return '';
  }
  return sha256.trim().toLowerCase().replace(/^sha256:/, '');
}

/**
 * Builds the canonical ONNX session cache key:
 * `${normalizedModelSha256 || modelUrl}|${executionProviders.join(',')}`
 */
export function buildOnnxSessionCacheKey(params: OnnxSessionCacheKeyParams): string {
  const modelId = normalizeModelSha256(params.modelSha256) || params.modelUrl?.trim() || '';
  const providers = (params.executionProviders ?? [])
    .filter((p): p is string => typeof p === 'string' && p.trim().length > 0)
    .map((p) => p.trim());
  return `${modelId}|${providers.join(',')}`;
}

async function safeReleaseSession(session: OrtInferenceSessionLike | undefined): Promise<void> {
  if (!session || typeof session.release !== 'function') {
    return;
  }
  try {
    await session.release();
  } catch {
    // Ignore release errors during LRU eviction or teardown.
  }
}

function resolveKey(keyOrParams: string | OnnxSessionCacheKeyParams): string {
  return typeof keyOrParams === 'string'
    ? keyOrParams
    : buildOnnxSessionCacheKey(keyOrParams);
}

function signalAbortError(signal: AbortSignal): Error {
  const reason = signal.reason;
  if (reason instanceof Error) {
    return reason;
  }
  return createAbortError(
    typeof reason === 'string' && reason.length > 0
      ? reason
      : 'ONNX session operation aborted',
  );
}

function raceWithSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) {
    return promise;
  }
  if (signal.aborted) {
    return Promise.reject(signalAbortError(signal));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => {
      reject(signalAbortError(signal));
    };
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener('abort', onAbort);
        resolve(value);
      },
      (err: unknown) => {
        signal.removeEventListener('abort', onAbort);
        reject(err);
      },
    );
  });
}

interface InFlightWaiter {
  factory: () => Promise<OrtInferenceSessionLike>;
  signal?: AbortSignal;
  acquireLease: boolean;
  settled: boolean;
  leaseGranted: boolean;
}

interface InFlightEntry {
  promise: Promise<OrtInferenceSessionLike>;
  waiters: Set<InFlightWaiter>;
}

export interface OnnxSessionAcquireResult {
  session: OrtInferenceSessionLike;
  cacheHit: boolean;
  release: () => Promise<void>;
}

/**
 * Bounded LRU cache for compiled ONNX Runtime InferenceSessions so consecutive
 * shards for the same model and execution providers skip shader recompilation.
 */
export class OnnxSessionCache {
  readonly maxSessions: number;
  private readonly sessions = new Map<string, OrtInferenceSessionLike>();
  private readonly inFlight = new Map<string, InFlightEntry>();
  private readonly activeLeases = new Map<OrtInferenceSessionLike, number>();
  private readonly deferredReleases = new Set<OrtInferenceSessionLike>();
  private readonly releasedSessions = new WeakSet<OrtInferenceSessionLike>();
  private disposeGeneration = 0;

  constructor(options: OnnxSessionCacheOptions = {}) {
    const rawMax = options.maxSessions;
    this.maxSessions =
      typeof rawMax === 'number' && Number.isFinite(rawMax) && rawMax >= 0
        ? Math.floor(rawMax)
        : DEFAULT_MAX_SESSIONS;
  }

  get size(): number {
    return this.sessions.size;
  }

  keys(): string[] {
    return Array.from(this.sessions.keys());
  }

  has(keyOrParams: string | OnnxSessionCacheKeyParams): boolean {
    return this.sessions.has(resolveKey(keyOrParams));
  }

  get(keyOrParams: string | OnnxSessionCacheKeyParams): OrtInferenceSessionLike | undefined {
    const key = resolveKey(keyOrParams);
    const hit = this.sessions.get(key);
    if (!hit) {
      return undefined;
    }
    this.sessions.delete(key);
    this.sessions.set(key, hit);
    return hit;
  }

  private async safeReleaseOnce(session: OrtInferenceSessionLike | undefined): Promise<void> {
    if (!session || this.releasedSessions.has(session)) {
      return;
    }
    this.releasedSessions.add(session);
    await safeReleaseSession(session);
  }

  private async releaseOrDefer(session: OrtInferenceSessionLike | undefined): Promise<void> {
    if (!session || this.releasedSessions.has(session)) {
      return;
    }
    if ((this.activeLeases.get(session) ?? 0) > 0) {
      this.deferredReleases.add(session);
      return;
    }
    this.deferredReleases.delete(session);
    await this.safeReleaseOnce(session);
  }

  private incrementLease(session: OrtInferenceSessionLike, count = 1): void {
    this.activeLeases.set(session, (this.activeLeases.get(session) ?? 0) + count);
  }

  private async decrementLease(session: OrtInferenceSessionLike): Promise<void> {
    const current = this.activeLeases.get(session) ?? 0;
    if (current <= 1) {
      this.activeLeases.delete(session);
      if (this.deferredReleases.has(session)) {
        this.deferredReleases.delete(session);
        await this.safeReleaseOnce(session);
      }
      return;
    }
    this.activeLeases.set(session, current - 1);
  }

  acquireLease(session: OrtInferenceSessionLike): () => Promise<void> {
    this.incrementLease(session, 1);
    let released = false;
    return async () => {
      if (released) {
        return;
      }
      released = true;
      await this.decrementLease(session);
    };
  }

  private makePreGrantedReleaser(session: OrtInferenceSessionLike): () => Promise<void> {
    let released = false;
    return async () => {
      if (released) {
        return;
      }
      released = true;
      await this.decrementLease(session);
    };
  }

  async set(
    keyOrParams: string | OnnxSessionCacheKeyParams,
    session: OrtInferenceSessionLike,
  ): Promise<void> {
    const key = resolveKey(keyOrParams);
    const gen = this.disposeGeneration;
    if (this.maxSessions <= 0) {
      return;
    }

    const existing = this.sessions.get(key);
    if (existing !== undefined) {
      if (existing === session) {
        this.sessions.delete(key);
        this.sessions.set(key, session);
        return;
      }
      this.sessions.delete(key);
      await this.releaseOrDefer(existing);
      if (gen !== this.disposeGeneration) {
        await this.releaseOrDefer(session);
        return;
      }
    }

    while (this.sessions.size >= this.maxSessions) {
      const oldestKey = this.sessions.keys().next().value;
      if (oldestKey === undefined) {
        break;
      }
      const oldestSession = this.sessions.get(oldestKey);
      this.sessions.delete(oldestKey);
      await this.releaseOrDefer(oldestSession);
      if (gen !== this.disposeGeneration) {
        await this.releaseOrDefer(session);
        return;
      }
    }

    const raced = this.sessions.get(key);
    if (raced !== undefined && raced !== session) {
      this.sessions.delete(key);
      await this.releaseOrDefer(raced);
      if (gen !== this.disposeGeneration) {
        await this.releaseOrDefer(session);
        return;
      }
    }

    this.sessions.set(key, session);
  }

  private async runSharedInFlight(
    key: string,
    factory: () => Promise<OrtInferenceSessionLike>,
    options: { signal?: AbortSignal; acquireLease: boolean },
  ): Promise<{ session: OrtInferenceSessionLike; release?: () => Promise<void> }> {
    const signal = options.signal;
    if (signal?.aborted) {
      throw signalAbortError(signal);
    }

    const waiter: InFlightWaiter = {
      factory,
      signal,
      acquireLease: options.acquireLease,
      settled: false,
      leaseGranted: false,
    };

    let entry = this.inFlight.get(key);
    if (!entry) {
      const gen = this.disposeGeneration;
      const waiters = new Set<InFlightWaiter>([waiter]);
      const creation = (async (): Promise<OrtInferenceSessionLike> => {
        let activeWaiter: InFlightWaiter | undefined = waiter;
        let session: OrtInferenceSessionLike;

        while (true) {
          if (!activeWaiter) {
            throw new Error('All ONNX session creation callers aborted');
          }
          try {
            session = await activeWaiter.factory();
            break;
          } catch (err) {
            if (activeWaiter.signal?.aborted) {
              const replacement = Array.from(waiters).find(
                (w) => w !== activeWaiter && !w.settled && !w.signal?.aborted,
              );
              if (replacement) {
                activeWaiter = replacement;
                continue;
              }
            }
            throw err;
          }
        }

        if (gen !== this.disposeGeneration) {
          await this.safeReleaseOnce(session);
          throw new Error('OnnxSessionCache disposed before session creation completed');
        }
        await this.set(key, session);
        if (gen !== this.disposeGeneration) {
          await this.releaseOrDefer(session);
          throw new Error('OnnxSessionCache disposed before session creation completed');
        }

        for (const w of waiters) {
          if (!w.settled && !w.signal?.aborted && w.acquireLease) {
            this.incrementLease(session, 1);
            w.leaseGranted = true;
          }
        }
        return session;
      })().finally(() => {
        if (this.inFlight.get(key) === entry) {
          this.inFlight.delete(key);
        }
      });

      creation.catch(() => {});
      entry = { promise: creation, waiters };
      this.inFlight.set(key, entry);
    } else {
      entry.waiters.add(waiter);
    }

    const onAbort = (): void => {
      waiter.settled = true;
      entry.waiters.delete(waiter);
    };
    signal?.addEventListener('abort', onAbort, { once: true });

    try {
      const session = await raceWithSignal(entry.promise, signal);
      waiter.settled = true;
      entry.waiters.delete(waiter);
      if (signal?.aborted) {
        if (waiter.leaseGranted) {
          waiter.leaseGranted = false;
          await this.decrementLease(session);
        }
        throw signalAbortError(signal);
      }
      if (!options.acquireLease) {
        return { session };
      }
      const release = waiter.leaseGranted
        ? this.makePreGrantedReleaser(session)
        : this.acquireLease(session);
      return { session, release };
    } catch (err) {
      waiter.settled = true;
      entry.waiters.delete(waiter);
      if (waiter.leaseGranted) {
        void entry.promise
          .then((session) => this.decrementLease(session))
          .catch(() => {});
      }
      throw err;
    } finally {
      signal?.removeEventListener('abort', onAbort);
    }
  }

  async acquire(
    keyOrParams: string | OnnxSessionCacheKeyParams,
    factory: () => Promise<OrtInferenceSessionLike>,
    options: { signal?: AbortSignal } = {},
  ): Promise<OnnxSessionAcquireResult> {
    const signal = options.signal;
    if (signal?.aborted) {
      throw signalAbortError(signal);
    }

    const key = resolveKey(keyOrParams);
    const cached = this.get(key);
    if (cached) {
      return {
        session: cached,
        cacheHit: true,
        release: this.acquireLease(cached),
      };
    }

    if (this.maxSessions <= 0) {
      const gen = this.disposeGeneration;
      const factoryPromise = factory();
      if (signal) {
        factoryPromise.then(
          (session) => {
            if (signal.aborted) {
              void this.safeReleaseOnce(session);
            }
          },
          () => {},
        );
      }
      const session = await raceWithSignal(factoryPromise, signal);
      if (gen !== this.disposeGeneration) {
        await this.safeReleaseOnce(session);
        throw new Error('OnnxSessionCache disposed before session creation completed');
      }
      this.deferredReleases.add(session);
      return {
        session,
        cacheHit: false,
        release: this.acquireLease(session),
      };
    }

    const res = await this.runSharedInFlight(key, factory, {
      signal,
      acquireLease: true,
    });
    return {
      session: res.session,
      cacheHit: false,
      release: res.release!,
    };
  }

  async getOrCreate(
    keyOrParams: string | OnnxSessionCacheKeyParams,
    factory: () => Promise<OrtInferenceSessionLike>,
    options: { signal?: AbortSignal } = {},
  ): Promise<OrtInferenceSessionLike> {
    const signal = options.signal;
    if (signal?.aborted) {
      throw signalAbortError(signal);
    }

    const key = resolveKey(keyOrParams);
    const cached = this.get(key);
    if (cached) {
      return cached;
    }

    if (this.maxSessions <= 0) {
      return raceWithSignal(factory(), signal);
    }

    const res = await this.runSharedInFlight(key, factory, {
      signal,
      acquireLease: false,
    });
    return res.session;
  }

  async delete(keyOrParams: string | OnnxSessionCacheKeyParams): Promise<boolean> {
    const key = resolveKey(keyOrParams);
    const existing = this.sessions.get(key);
    if (!existing) {
      return false;
    }
    this.sessions.delete(key);
    await this.releaseOrDefer(existing);
    return true;
  }

  async dispose(): Promise<void> {
    this.disposeGeneration += 1;
    this.inFlight.clear();
    const entries = Array.from(this.sessions.values());
    this.sessions.clear();
    await Promise.allSettled(entries.map((session) => this.releaseOrDefer(session)));
  }
}

function toBigIntValue(value: unknown, tensorType: string): bigint {
  if (typeof value === 'bigint') {
    return value;
  }
  if (typeof value === 'number' && Number.isInteger(value)) {
    return BigInt(value);
  }
  if (typeof value === 'string' && /^-?\d+$/.test(value.trim())) {
    return BigInt(value.trim());
  }
  throw new Error(`Invalid ${tensorType} value "${String(value)}"`);
}

function toTypedArray(
  tensorType: string,
  data: unknown,
): ArrayBufferView | Array<number | string | boolean> {
  if (ArrayBuffer.isView(data)) {
    return data;
  }
  if (!Array.isArray(data)) {
    throw new Error(`onnx-runtime input data for type "${tensorType}" must be an array or TypedArray`);
  }
  switch (tensorType) {
    case 'float32':
    case 'float':
      return Float32Array.from(data as number[]);
    case 'float64':
    case 'double':
      return Float64Array.from(data as number[]);
    case 'int64':
      return BigInt64Array.from(data.map((v) => toBigIntValue(v, 'int64')));
    case 'uint64':
      return BigUint64Array.from(data.map((v) => toBigIntValue(v, 'uint64')));
    case 'int32':
      return Int32Array.from(data as number[]);
    case 'uint32':
      return Uint32Array.from(data as number[]);
    case 'int16':
      return Int16Array.from(data as number[]);
    case 'uint16':
      return Uint16Array.from(data as number[]);
    case 'int8':
      return Int8Array.from(data as number[]);
    case 'uint8':
      return Uint8Array.from(data as number[]);
    case 'bool':
      return Uint8Array.from((data as unknown[]).map((v) => (v ? 1 : 0)));
    case 'string':
      return data.map((v) => String(v));
    default:
      throw new Error(`Unsupported onnx-runtime input tensor dtype "${tensorType}"`);
  }
}

export function serializeOrtTensor(tensor: OrtTensorLike): SerializedOnnxTensor {
  const dims = Array.from(tensor.dims ?? []);
  const raw = tensor.data;
  const out: Array<number | string | boolean> = [];
  if (raw && typeof raw.length === 'number') {
    for (let i = 0; i < raw.length; i += 1) {
      const value = raw[i];
      if (typeof value === 'bigint') {
        out.push(Number(value));
      } else if (value !== undefined) {
        out.push(value);
      }
    }
  }
  return {
    type: tensor.type || 'float32',
    dims,
    data: out,
  };
}

export function buildOrtFeeds(
  ort: OrtRuntimeLike,
  rawInputs: Record<string, unknown>,
): Record<string, unknown> {
  const TensorCtor = ort.Tensor;
  const feeds: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  for (const [name, spec] of Object.entries(rawInputs)) {
    if (Array.isArray(spec)) {
      if (!TensorCtor) {
        feeds[name] = { type: 'float32', data: Float32Array.from(spec as number[]), dims: [spec.length] };
      } else {
        feeds[name] = new TensorCtor('float32', Float32Array.from(spec as number[]), [spec.length]);
      }
    } else if (typeof spec === 'object' && spec !== null) {
      const obj = spec as { type?: unknown; data?: unknown; dims?: unknown };
      const tensorType =
        typeof obj.type === 'string' && obj.type.trim().length > 0
          ? obj.type.trim().toLowerCase()
          : 'float32';
      if (
        !Array.isArray(obj.dims) ||
        obj.dims.some((d) => typeof d !== 'number' || !Number.isInteger(d) || d < 0)
      ) {
        throw new Error(`onnx-runtime input "${name}" requires non-negative integer "dims"`);
      }
      const typedData = toTypedArray(tensorType, obj.data);
      feeds[name] = TensorCtor
        ? new TensorCtor(tensorType, typedData, obj.dims as number[])
        : { type: tensorType, data: typedData, dims: obj.dims as number[] };
    } else {
      throw new Error(`onnx-runtime input "${name}" must be a tensor descriptor or array`);
    }
  }
  return feeds;
}

/**
 * Browser/worker ONNX Runtime executor backed by `OnnxSessionCache`.
 */
export class OnnxRuntimeExecutor implements TaskExecutor {
  readonly kind = 'onnx-runtime' as const;
  private readonly injectedOrt?: OrtRuntimeLike;
  private readonly sessionCache: OnnxSessionCache;
  private readonly defaultProviders: string[];

  constructor(options: OnnxRuntimeExecutorOptions = {}) {
    this.injectedOrt = options.ort;
    this.sessionCache =
      options.sessionCache ?? new OnnxSessionCache({ maxSessions: options.maxSessions });
    this.defaultProviders =
      options.defaultProviders && options.defaultProviders.length > 0
        ? [...options.defaultProviders]
        : ['webgpu', 'wasm'];
  }

  getSessionCache(): OnnxSessionCache {
    return this.sessionCache;
  }

  async dispose(): Promise<void> {
    await this.sessionCache.dispose();
  }

  private resolveOrt(ctx: ExecutorContext): OrtRuntimeLike {
    const candidate =
      ctx.ort ??
      this.injectedOrt ??
      (globalThis as { ort?: OrtRuntimeLike }).ort;
    if (!candidate || typeof candidate.InferenceSession?.create !== 'function') {
      throw new Error(
        'ONNX Runtime is unavailable: provide ctx.ort, OnnxRuntimeExecutorOptions.ort, or globalThis.ort',
      );
    }
    return candidate;
  }

  async execute(ctx: ExecutorContext): Promise<OnnxRuntimeTaskResult> {
    throwIfAborted(ctx.signal);

    const ort = this.resolveOrt(ctx);
    const payload = ctx.task.payload ?? {};
    const assetKey =
      typeof payload.modelAssetKey === 'string' && payload.modelAssetKey.trim().length > 0
        ? payload.modelAssetKey.trim()
        : typeof payload.modelAssetId === 'string' && payload.modelAssetId.trim().length > 0
          ? payload.modelAssetId.trim()
          : typeof ctx.task.entrypoint === 'string' && ctx.task.entrypoint.trim().length > 0
            ? ctx.task.entrypoint.trim()
            : undefined;
    const modelUrl =
      typeof payload.modelUrl === 'string' && payload.modelUrl.trim().length > 0
        ? payload.modelUrl.trim()
        : undefined;

    if (!assetKey && !modelUrl) {
      throw new Error('onnx-runtime payload requires "modelAssetKey", "modelUrl", or task entrypoint');
    }

    const rawInputs = payload.inputs;
    if (typeof rawInputs !== 'object' || rawInputs === null || Array.isArray(rawInputs)) {
      throw new Error('onnx-runtime payload requires an "inputs" object');
    }

    const requestedProviders = Array.isArray(payload.executionProviders)
      ? payload.executionProviders
          .filter((p): p is string => typeof p === 'string' && p.trim().length > 0)
          .map((p) => p.trim())
      : this.defaultProviders;
    const providers = requestedProviders.length > 0 ? requestedProviders : ['wasm'];

    const matchedAsset = assetKey
      ? ctx.task.assets.find((item) => item.id === assetKey || item.cacheKey === assetKey)
      : undefined;
    const modelSha256 =
      typeof payload.modelSha256 === 'string' && payload.modelSha256.trim().length > 0
        ? payload.modelSha256.trim()
        : matchedAsset?.sha256;
    const effectiveModelUrl = modelUrl ?? matchedAsset?.url ?? assetKey;
    const cacheKey = buildOnnxSessionCacheKey({
      modelSha256,
      modelUrl: effectiveModelUrl,
      executionProviders: providers,
    });

    const cacheHit = this.sessionCache.has(cacheKey);
    ctx.reportProgress(
      clampProgress(0.15),
      cacheHit ? `Reusing cached ONNX session (${cacheKey})` : `Loading ONNX model (${cacheKey})`,
    );

    const { session, release } = await this.sessionCache.acquire(
      cacheKey,
      async () => {
        let modelBytes: ArrayBuffer;
        if (assetKey) {
          modelBytes = await ctx.fetchAsset(assetKey);
        } else {
          modelBytes = await ctx.fetchAsset({
            id: modelUrl!,
            url: modelUrl!,
            ...(modelSha256 ? { sha256: modelSha256 } : {}),
          });
        }
        return ort.InferenceSession.create(new Uint8Array(modelBytes), {
          executionProviders: providers,
        });
      },
      { signal: ctx.signal },
    );

    try {
      throwIfAborted(ctx.signal);
      ctx.reportProgress(clampProgress(0.6), 'Running ONNX inference');

      const feeds = buildOrtFeeds(ort, rawInputs as Record<string, unknown>);
      const outputNames = Array.isArray(payload.outputNames)
        ? payload.outputNames.filter((n): n is string => typeof n === 'string' && n.trim().length > 0)
        : undefined;

      const rawOutputs = outputNames && outputNames.length > 0
        ? await session.run(feeds, outputNames)
        : await session.run(feeds);
      throwIfAborted(ctx.signal);

      const outputs: Record<string, SerializedOnnxTensor> = {};
      for (const [name, tensor] of Object.entries(rawOutputs)) {
        outputs[name] = serializeOrtTensor(tensor);
      }

      const activeProvider =
        typeof session.executionProvider === 'string' && session.executionProvider.trim().length > 0
          ? session.executionProvider.trim()
          : providers[0] ?? 'wasm';

      ctx.reportProgress(1, 'ONNX inference completed');
      return {
        outputs,
        executionProvider: activeProvider,
        cacheHit,
        cacheKey,
      };
    } finally {
      await release();
    }
  }
}
