/**
 * Decoupled OMR batch task adapter for TabGrid (`executor: "js-module"`).
 *
 * Lives strictly under `examples/omr-batch/` so core TabGrid packages remain
 * 100% domain-agnostic. Tasks load this module (compiled to JS) as their
 * `js-module` entrypoint and supply model/image assets through TabGrid's
 * generic OPFS-backed `ctx.fetchAsset` helper.
 */

export type OmrBackend = 'webgpu' | 'wasm';

export interface OmrAssetRef {
  id: string;
  url: string;
  sha256?: string;
  sizeBytes?: number;
  cacheKey?: string;
}

export interface OmrDeviceCapabilities {
  webgpu: boolean;
  shaderF16: boolean;
  maxBufferSize: number;
  wasmSimd: boolean;
  cores: number;
  memoryGb: number;
  opfs: boolean;
  wakeLock: boolean;
  platform: string;
  gpuVendor: string;
  gpuRenderer: string;
  npu?: boolean;
  npuBackend?: string;
  diskQuotaBytes?: number;
  diskAvailableBytes?: number;
  cpuGflops?: number;
  gpuGflops?: number;
  tags: string[];
}

export interface OmrTaskCheckpoint {
  taskId?: string;
  jobId?: string;
  seq: number;
  progress: number;
  state: unknown;
  unitsDone?: number;
  unitsTotal?: number;
  stage?: string;
  message?: string;
  savedAt?: number;
  workerId?: string;
}

export interface OmrSaveCheckpointOptions {
  progress?: number;
  unitsDone?: number;
  unitsTotal?: number;
  stage?: string;
  message?: string;
}

export interface OmrReportGoalInput {
  unitsDone?: number;
  unitsTotal?: number;
  unitLabel?: string;
  progress?: number;
  stage?: string;
  message?: string;
}

export interface OmrExecutorContext {
  task: {
    id: string;
    jobId: string;
    key: string;
    assets: OmrAssetRef[];
    payload: Record<string, unknown>;
  };
  capabilities: OmrDeviceCapabilities;
  fetchAsset: (assetOrId: OmrAssetRef | string) => Promise<ArrayBuffer>;
  reportProgress: (progress: number, message?: string) => void;
  signal: AbortSignal;
  /** Latest committed checkpoint from a prior attempt or runner, if any. */
  checkpoint?: OmrTaskCheckpoint;
  /** Persist a resumable checkpoint during multi-page or single-page decoding. */
  saveCheckpoint?: (state: unknown, opts?: OmrSaveCheckpointOptions) => Promise<void>;
  /** Report structured goal-completion progress for live ETA/rate telemetry. */
  reportGoal?: (goal: OmrReportGoalInput) => void;
}

export interface OmrDecodeFlags {
  /** Rewind decoder KV cache to measure boundaries on detected structural loops. */
  bar_kv_rewind?: boolean;
  /** Enable adaptive two-gear high-resolution band tiling. */
  two_gear?: boolean;
  /** Return calibrated per-page / token uncertainty estimates. */
  uncertainty_calib?: boolean;
  /** Request MusicXML serialization alongside canonical beKern output. */
  emit_musicxml?: boolean;
  /** Allow additional runtime-specific flags without coupling TabGrid to them. */
  [key: string]: unknown;
}

export interface OmrPageSpec {
  /** Unique identifier for the page or region being decoded (e.g. "page-0001"). */
  pageId: string;
  /** Asset ID of this page's image declared in `task.assets`. */
  imageAssetId?: string;
  /** Optional per-page decode flag overrides merged over `payload.decodeFlags`. */
  decodeFlags?: OmrDecodeFlags;
}

export interface OmrTaskPayload {
  /** Unique identifier for the page being decoded (single-page mode). */
  pageId?: string;
  /** Optional list of page/region specs to decode with per-page checkpointing. */
  pages?: OmrPageSpec[];
  /** URL of the user-hosted ES runtime module (e.g. ".../v2_runtime.js"). */
  runtimeUrl: string;
  /** Asset ID of the page image declared in `task.assets` (default: "page-image"). */
  imageAssetId?: string;
  /** Explicit model asset ID override. When omitted, auto-selected by backend. */
  modelAssetId?: string;
  /** Optional model asset ID for WebGPU INT4 bundle (default search key). */
  webgpuModelAssetId?: string;
  /** Optional model asset ID for WASM INT8 bundle (default search key). */
  wasmModelAssetId?: string;
  /** Preferred backend override ("webgpu" | "wasm"). Auto-detected when omitted. */
  preferredBackend?: OmrBackend;
  /** Optional URL to an auxiliary OCR bundle/module consumed by the runtime. */
  ocrUrl?: string;
  /** Optional URL to an auxiliary WASM artifact (e.g. serializer/runtime wasm). */
  wasmUrl?: string;
  /** Runtime decode flags forwarded verbatim to the external OMR engine. */
  decodeFlags?: OmrDecodeFlags;
}

export interface OmrRuntimeDecodeRequest {
  pageId: string;
  imageBytes: ArrayBuffer;
  modelBytes: ArrayBuffer;
  backend: OmrBackend;
  decodeFlags: OmrDecodeFlags;
  ocrUrl?: string;
  wasmUrl?: string;
  signal: AbortSignal;
  onProgress?: (fraction: number, message?: string) => void;
}

export interface OmrRuntimeDecodeOutput {
  bekern: string;
  musicxml?: string;
  uncertainty?: Record<string, unknown> | number;
  backend?: OmrBackend;
}

export interface OmrRuntimeModule {
  decodePage?: (request: OmrRuntimeDecodeRequest) => Promise<OmrRuntimeDecodeOutput>;
  default?: {
    decodePage?: (request: OmrRuntimeDecodeRequest) => Promise<OmrRuntimeDecodeOutput>;
  };
}

export type OmrRuntimeLoader = (url: string) => Promise<OmrRuntimeModule>;

export interface OmrTaskResult {
  pageId: string;
  bekern: string;
  musicxml?: string;
  uncertainty?: Record<string, unknown> | number;
  elapsedMs: number;
  backend: OmrBackend;
}

export interface OmrBatchTaskResult {
  pages: OmrTaskResult[];
  completedPages: Record<string, OmrTaskResult>;
  totalPages: number;
  resumedCount: number;
  elapsedMs: number;
  backend: OmrBackend;
}

export interface OmrTaskModuleOptions {
  /** Override dynamic ES module loading (used in tests or custom sandboxes). */
  loadRuntime?: OmrRuntimeLoader;
  /** Override monotonic clock source for deterministic elapsedMs testing. */
  now?: () => number;
}

const DEFAULT_WEBGPU_MODEL_ID = 'omr-model-webgpu-int4';
const DEFAULT_WASM_MODEL_ID = 'omr-model-wasm-int8';
const DEFAULT_IMAGE_ASSET_ID = 'page-image';

function defaultNow(): number {
  if (typeof globalThis.performance?.now === 'function') {
    return globalThis.performance.now();
  }
  return Date.now();
}

function defaultLoadRuntime(url: string): Promise<OmrRuntimeModule> {
  return import(/* @vite-ignore */ url) as Promise<OmrRuntimeModule>;
}

function assertNotAborted(signal: AbortSignal): void {
  if (signal.aborted) {
    const reason = signal.reason;
    if (reason instanceof Error) {
      throw reason;
    }
    throw new Error(
      typeof reason === 'string' && reason.length > 0
        ? reason
        : 'OMR task execution aborted',
    );
  }
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.max(0, Math.min(1, value));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return false;
  }
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function validateRuntimeUrl(raw: unknown, fieldName = 'runtimeUrl'): string {
  if (typeof raw !== 'string' || raw.trim().length === 0) {
    throw new Error(`OMR task payload requires a non-empty string "${fieldName}"`);
  }
  const trimmed = raw.trim();
  if (
    trimmed.includes('\\') ||
    /[\u0000-\u001f\u007f]/.test(trimmed) ||
    /\s/.test(trimmed)
  ) {
    throw new Error(
      `OMR task payload "${fieldName}" contains disallowed characters: "${trimmed}"`,
    );
  }
  if (trimmed.startsWith('//')) {
    throw new Error(
      `OMR task payload "${fieldName}" must not be protocol-relative: "${trimmed}"`,
    );
  }
  const schemeMatch = /^([a-zA-Z][a-zA-Z\d+.-]*):/.exec(trimmed);
  if (schemeMatch) {
    const scheme = schemeMatch[1]!.toLowerCase();
    if (scheme !== 'http' && scheme !== 'https' && scheme !== 'blob') {
      throw new Error(
        `OMR task payload "${fieldName}" has unsupported scheme "${scheme}:"`,
      );
    }
    if (scheme === 'http' || scheme === 'https') {
      try {
        new URL(trimmed);
      } catch {
        throw new Error(
          `OMR task payload "${fieldName}" is not a valid URL: "${trimmed}"`,
        );
      }
    }
  }
  return trimmed;
}

function toCheckpointPage(entry: OmrTaskResult): OmrTaskResult {
  const compact: OmrTaskResult = {
    pageId: entry.pageId,
    bekern: entry.bekern,
    elapsedMs: entry.elapsedMs,
    backend: entry.backend,
  };
  if (entry.uncertainty !== undefined) {
    compact.uncertainty = entry.uncertainty;
  }
  return compact;
}

function parsePageSpec(raw: unknown, index: number): OmrPageSpec {
  if (!isRecord(raw)) {
    throw new Error(`OMR task payload "pages[${index}]" must be an object`);
  }
  if (typeof raw.pageId !== 'string' || raw.pageId.trim().length === 0) {
    throw new Error(
      `OMR task payload "pages[${index}]" requires a non-empty string "pageId"`,
    );
  }
  const spec: OmrPageSpec = {
    pageId: raw.pageId.trim(),
  };
  if (typeof raw.imageAssetId === 'string' && raw.imageAssetId.trim().length > 0) {
    spec.imageAssetId = raw.imageAssetId.trim();
  }
  if (raw.decodeFlags !== undefined) {
    if (!isRecord(raw.decodeFlags)) {
      throw new Error(
        `OMR task payload "pages[${index}].decodeFlags" must be a plain object`,
      );
    }
    spec.decodeFlags = raw.decodeFlags as OmrDecodeFlags;
  }
  return spec;
}

function parsePayload(raw: Record<string, unknown>): OmrTaskPayload {
  const out: OmrTaskPayload = {
    runtimeUrl: validateRuntimeUrl(raw.runtimeUrl),
  };

  if (raw.pages !== undefined) {
    if (!Array.isArray(raw.pages) || raw.pages.length === 0) {
      throw new Error('OMR task payload "pages" must be a non-empty array');
    }
    const seen = new Set<string>();
    const pages: OmrPageSpec[] = [];
    for (let i = 0; i < raw.pages.length; i += 1) {
      const spec = parsePageSpec(raw.pages[i], i);
      if (seen.has(spec.pageId)) {
        throw new Error(
          `OMR task payload "pages" contains duplicate pageId "${spec.pageId}"`,
        );
      }
      seen.add(spec.pageId);
      pages.push(spec);
    }
    out.pages = pages;
    if (typeof raw.pageId === 'string' && raw.pageId.trim().length > 0) {
      out.pageId = raw.pageId.trim();
    }
  } else {
    if (typeof raw.pageId !== 'string' || raw.pageId.trim().length === 0) {
      throw new Error('OMR task payload requires a non-empty string "pageId"');
    }
    out.pageId = raw.pageId.trim();
  }

  if (typeof raw.imageAssetId === 'string' && raw.imageAssetId.trim().length > 0) {
    out.imageAssetId = raw.imageAssetId.trim();
  }
  if (typeof raw.modelAssetId === 'string' && raw.modelAssetId.trim().length > 0) {
    out.modelAssetId = raw.modelAssetId.trim();
  }
  if (
    typeof raw.webgpuModelAssetId === 'string' &&
    raw.webgpuModelAssetId.trim().length > 0
  ) {
    out.webgpuModelAssetId = raw.webgpuModelAssetId.trim();
  }
  if (
    typeof raw.wasmModelAssetId === 'string' &&
    raw.wasmModelAssetId.trim().length > 0
  ) {
    out.wasmModelAssetId = raw.wasmModelAssetId.trim();
  }
  if (raw.preferredBackend !== undefined) {
    if (raw.preferredBackend !== 'webgpu' && raw.preferredBackend !== 'wasm') {
      throw new Error(
        'OMR task payload "preferredBackend" must be "webgpu" or "wasm"',
      );
    }
    out.preferredBackend = raw.preferredBackend;
  }
  if (typeof raw.ocrUrl === 'string' && raw.ocrUrl.trim().length > 0) {
    out.ocrUrl = validateRuntimeUrl(raw.ocrUrl, 'ocrUrl');
  }
  if (typeof raw.wasmUrl === 'string' && raw.wasmUrl.trim().length > 0) {
    out.wasmUrl = validateRuntimeUrl(raw.wasmUrl, 'wasmUrl');
  }
  if (raw.decodeFlags !== undefined) {
    if (!isRecord(raw.decodeFlags)) {
      throw new Error('OMR task payload "decodeFlags" must be a plain object');
    }
    out.decodeFlags = raw.decodeFlags as OmrDecodeFlags;
  }

  return out;
}

function readCompletedPagesFromCheckpoint(
  checkpoint: OmrTaskCheckpoint | undefined,
  fallbackBackend: OmrBackend,
): Record<string, OmrTaskResult> {
  const restored: Record<string, OmrTaskResult> = Object.create(null) as Record<
    string,
    OmrTaskResult
  >;
  if (!checkpoint || !isRecord(checkpoint.state)) {
    return restored;
  }
  const rawPages = checkpoint.state.completedPages;
  if (!isRecord(rawPages)) {
    return restored;
  }
  for (const [key, value] of Object.entries(rawPages)) {
    if (!isRecord(value) || typeof value.bekern !== 'string') {
      continue;
    }
    const pageId =
      typeof value.pageId === 'string' && value.pageId.trim().length > 0
        ? value.pageId
        : key;
    const entry: OmrTaskResult = {
      pageId,
      bekern: value.bekern,
      elapsedMs:
        typeof value.elapsedMs === 'number' && Number.isFinite(value.elapsedMs)
          ? value.elapsedMs
          : 0,
      backend:
        value.backend === 'webgpu' || value.backend === 'wasm'
          ? value.backend
          : fallbackBackend,
    };
    if (typeof value.musicxml === 'string') {
      entry.musicxml = value.musicxml;
    }
    if (value.uncertainty !== undefined) {
      entry.uncertainty = value.uncertainty as Record<string, unknown> | number;
    }
    restored[key] = entry;
  }
  return restored;
}

function selectBackendAndModelId(
  payload: OmrTaskPayload,
  ctx: OmrExecutorContext,
): { backend: OmrBackend; modelAssetId: string } {
  const assetIds = new Set(ctx.task.assets.map((asset) => asset.id));
  const webgpuId = payload.webgpuModelAssetId ?? DEFAULT_WEBGPU_MODEL_ID;
  const wasmId = payload.wasmModelAssetId ?? DEFAULT_WASM_MODEL_ID;

  if (payload.modelAssetId) {
    const inferredBackend: OmrBackend =
      payload.preferredBackend ??
      (ctx.capabilities.webgpu && !payload.modelAssetId.toLowerCase().includes('wasm')
        ? 'webgpu'
        : 'wasm');
    return {
      backend: inferredBackend,
      modelAssetId: payload.modelAssetId,
    };
  }

  const wantsWebGpu =
    payload.preferredBackend === 'webgpu' ||
    (payload.preferredBackend === undefined && ctx.capabilities.webgpu);

  if (wantsWebGpu && assetIds.has(webgpuId)) {
    return { backend: 'webgpu', modelAssetId: webgpuId };
  }
  if (assetIds.has(wasmId)) {
    return { backend: 'wasm', modelAssetId: wasmId };
  }
  if (assetIds.has(webgpuId)) {
    return { backend: 'webgpu', modelAssetId: webgpuId };
  }

  const fallbackModel = ctx.task.assets.find((asset) =>
    /model|onnx/i.test(asset.id),
  );
  if (fallbackModel) {
    const inferredBackend: OmrBackend =
      payload.preferredBackend ??
      (ctx.capabilities.webgpu && !/wasm/i.test(fallbackModel.id) ? 'webgpu' : 'wasm');
    return { backend: inferredBackend, modelAssetId: fallbackModel.id };
  }

  throw new Error(
    `No OMR model asset declared on task "${ctx.task.key}". Expected "${webgpuId}", "${wasmId}", or payload.modelAssetId.`,
  );
}

/**
 * Factory creating a TabGrid `js-module` runner with injectable runtime loader
 * and clock hooks for clean unit testing.
 */
export function createOmrTaskRunner(options: OmrTaskModuleOptions = {}) {
  const loadRuntime = options.loadRuntime ?? defaultLoadRuntime;
  const now = options.now ?? defaultNow;

  return async function run(
    rawPayload: Record<string, unknown>,
    ctx: OmrExecutorContext,
  ): Promise<OmrTaskResult | OmrBatchTaskResult> {
    assertNotAborted(ctx.signal);
    const startMs = now();
    const payload = parsePayload(rawPayload);
    const isMultiPage = payload.pages !== undefined;
    const pageSpecs: OmrPageSpec[] = isMultiPage
      ? payload.pages!
      : [{ pageId: payload.pageId!, imageAssetId: payload.imageAssetId }];

    const { backend, modelAssetId } = selectBackendAndModelId(payload, ctx);
    const baseDecodeFlags: OmrDecodeFlags = payload.decodeFlags ?? {};
    const unitsTotal = pageSpecs.length;

    const completedPages = readCompletedPagesFromCheckpoint(ctx.checkpoint, backend);
    let unitsDone = 0;
    let resumedCount = 0;
    const pendingPages: OmrPageSpec[] = [];

    for (const spec of pageSpecs) {
      if (Object.prototype.hasOwnProperty.call(completedPages, spec.pageId)) {
        unitsDone += 1;
        resumedCount += 1;
      } else {
        pendingPages.push(spec);
      }
    }

    let highWaterProgress = Math.max(
      ctx.checkpoint && typeof ctx.checkpoint.progress === 'number'
        ? clamp01(ctx.checkpoint.progress)
        : 0,
      clamp01(unitsDone / unitsTotal),
    );
    const emitProgress = (rawFraction: number, message?: string): number => {
      const next = Math.max(highWaterProgress, clamp01(rawFraction));
      highWaterProgress = next;
      ctx.reportProgress(next, message);
      return next;
    };
    const emitGoal = (goal: OmrReportGoalInput): number => {
      const next = Math.max(highWaterProgress, clamp01(goal.progress ?? 0));
      highWaterProgress = next;
      ctx.reportGoal?.({ ...goal, progress: next });
      return next;
    };

    if (pendingPages.length === 0) {
      emitGoal({
        unitsDone,
        unitsTotal,
        unitLabel: 'pages',
        stage: 'decode',
        progress: 1,
        message: `All ${unitsTotal} page(s) restored from checkpoint`,
      });
      if (!isMultiPage) {
        const cached = completedPages[pageSpecs[0]!.pageId]!;
        emitProgress(1, `Restored page "${cached.pageId}" from checkpoint`);
        return cached;
      }
      emitProgress(1, `Restored ${unitsTotal} page(s) from checkpoint`);
      return {
        pages: pageSpecs.map((spec) => completedPages[spec.pageId]!),
        completedPages,
        totalPages: unitsTotal,
        resumedCount,
        elapsedMs: 0,
        backend,
      };
    }

    // TabGrid's ctx.fetchAsset transparently uses OPFS so large model bundles
    // (86 MB WebGPU INT4 or 141 MB WASM INT8) are downloaded and verified once
    // per browser device and reused across all subsequent page tasks.
    const setupScale = 1 / unitsTotal;
    emitProgress(
      0.05 * setupScale,
      `Fetching model asset "${modelAssetId}" (${backend})`,
    );
    const modelBytes = await ctx.fetchAsset(modelAssetId);
    assertNotAborted(ctx.signal);

    let singleImageBytes: ArrayBuffer | undefined;
    if (!isMultiPage) {
      const imageAssetId = pageSpecs[0]!.imageAssetId ?? DEFAULT_IMAGE_ASSET_ID;
      emitProgress(0.15 * setupScale, `Fetching page image "${imageAssetId}"`);
      singleImageBytes = await ctx.fetchAsset(imageAssetId);
      assertNotAborted(ctx.signal);
    }

    emitProgress(0.2 * setupScale, `Loading OMR runtime module`);
    const runtimeMod = await loadRuntime(payload.runtimeUrl);
    assertNotAborted(ctx.signal);

    const decodePage =
      typeof runtimeMod?.decodePage === 'function'
        ? runtimeMod.decodePage
        : typeof runtimeMod?.default?.decodePage === 'function'
          ? runtimeMod.default.decodePage
          : undefined;

    if (!decodePage) {
      throw new Error(
        `OMR runtime module "${payload.runtimeUrl}" must export a decodePage() function`,
      );
    }

    if (resumedCount > 0) {
      const resumedProgress = clamp01(unitsDone / unitsTotal);
      emitGoal({
        unitsDone,
        unitsTotal,
        unitLabel: 'pages',
        stage: 'decode',
        progress: resumedProgress,
        message: `Resuming from checkpoint (${unitsDone}/${unitsTotal} pages done)`,
      });
    }

    let lastBackend: OmrBackend = backend;

    for (const spec of pendingPages) {
      assertNotAborted(ctx.signal);
      const imageAssetId =
        spec.imageAssetId ?? payload.imageAssetId ?? DEFAULT_IMAGE_ASSET_ID;
      const imageBytes = singleImageBytes ?? (await ctx.fetchAsset(imageAssetId));
      assertNotAborted(ctx.signal);

      const pageDecodeFlags: OmrDecodeFlags = spec.decodeFlags
        ? { ...baseDecodeFlags, ...spec.decodeFlags }
        : baseDecodeFlags;
      const pageStartMs = isMultiPage ? now() : startMs;

      if (isMultiPage) {
        emitProgress(
          unitsDone / unitsTotal,
          `Decoding page "${spec.pageId}" (${unitsDone + 1}/${unitsTotal}) via ${backend}`,
        );
      } else {
        emitProgress(0.2, `Decoding page "${spec.pageId}" via ${backend}`);
      }

      const decoded = await decodePage({
        pageId: spec.pageId,
        imageBytes,
        modelBytes,
        backend,
        decodeFlags: pageDecodeFlags,
        ...(payload.ocrUrl !== undefined ? { ocrUrl: payload.ocrUrl } : {}),
        ...(payload.wasmUrl !== undefined ? { wasmUrl: payload.wasmUrl } : {}),
        signal: ctx.signal,
        onProgress: (fraction, message) => {
          const mapped = (unitsDone + clamp01(fraction)) / unitsTotal;
          emitProgress(mapped, message);
        },
      });
      assertNotAborted(ctx.signal);

      if (typeof decoded?.bekern !== 'string') {
        throw new Error(
          `OMR runtime returned invalid output for "${spec.pageId}" (missing string "bekern")`,
        );
      }
      if (
        decoded.backend !== undefined &&
        decoded.backend !== 'webgpu' &&
        decoded.backend !== 'wasm'
      ) {
        throw new Error(
          `OMR runtime returned invalid backend for "${spec.pageId}" (expected "webgpu" or "wasm")`,
        );
      }

      const pageElapsedMs = Math.max(
        0,
        Math.round((now() - pageStartMs) * 100) / 100,
      );
      lastBackend = decoded.backend ?? backend;
      const pageResult: OmrTaskResult = {
        pageId: spec.pageId,
        bekern: decoded.bekern,
        elapsedMs: pageElapsedMs,
        backend: lastBackend,
      };

      if (decoded.musicxml !== undefined) {
        pageResult.musicxml = decoded.musicxml;
      }
      if (decoded.uncertainty !== undefined) {
        pageResult.uncertainty = decoded.uncertainty;
      }

      completedPages[spec.pageId] = pageResult;
      unitsDone += 1;
      const goalMessage = `Decoded page "${spec.pageId}" (${unitsDone}/${unitsTotal})`;

      const progress = emitGoal({
        unitsDone,
        unitsTotal,
        unitLabel: 'pages',
        stage: 'decode',
        progress: clamp01(unitsDone / unitsTotal),
        message: goalMessage,
      });

      const checkpointPages: Record<string, OmrTaskResult> = Object.create(null) as Record<
        string,
        OmrTaskResult
      >;
      for (const [key, entry] of Object.entries(completedPages)) {
        checkpointPages[key] = toCheckpointPage(entry);
      }
      await ctx.saveCheckpoint?.(
        { completedPages: checkpointPages },
        {
          progress,
          unitsDone,
          unitsTotal,
          stage: 'decode',
          message: goalMessage,
        },
      );
    }

    if (!isMultiPage) {
      const result = completedPages[pageSpecs[0]!.pageId]!;
      emitProgress(1, `Decoded page "${result.pageId}" in ${result.elapsedMs}ms`);
      return result;
    }

    const totalElapsedMs = Math.max(0, Math.round((now() - startMs) * 100) / 100);
    emitProgress(
      1,
      `Decoded ${unitsTotal} page(s) (${resumedCount} resumed) in ${totalElapsedMs}ms`,
    );
    return {
      pages: pageSpecs.map((spec) => completedPages[spec.pageId]!),
      completedPages,
      totalPages: unitsTotal,
      resumedCount,
      elapsedMs: totalElapsedMs,
      backend: lastBackend,
    };
  };
}

/**
 * Standard TabGrid `js-module` entrypoint invoked by `JsModuleExecutor`.
 */
export const run = createOmrTaskRunner();

export default run;
