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

export interface OmrTaskPayload {
  /** Unique identifier for the page being decoded (e.g. "page-0001"). */
  pageId: string;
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

function parsePayload(raw: Record<string, unknown>): OmrTaskPayload {
  if (typeof raw.pageId !== 'string' || raw.pageId.trim().length === 0) {
    throw new Error('OMR task payload requires a non-empty string "pageId"');
  }
  if (typeof raw.runtimeUrl !== 'string' || raw.runtimeUrl.trim().length === 0) {
    throw new Error('OMR task payload requires a non-empty string "runtimeUrl"');
  }

  const out: OmrTaskPayload = {
    pageId: raw.pageId.trim(),
    runtimeUrl: raw.runtimeUrl.trim(),
  };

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
  if (raw.preferredBackend === 'webgpu' || raw.preferredBackend === 'wasm') {
    out.preferredBackend = raw.preferredBackend;
  }
  if (typeof raw.ocrUrl === 'string' && raw.ocrUrl.trim().length > 0) {
    out.ocrUrl = raw.ocrUrl.trim();
  }
  if (typeof raw.wasmUrl === 'string' && raw.wasmUrl.trim().length > 0) {
    out.wasmUrl = raw.wasmUrl.trim();
  }
  if (
    typeof raw.decodeFlags === 'object' &&
    raw.decodeFlags !== null &&
    !Array.isArray(raw.decodeFlags)
  ) {
    out.decodeFlags = raw.decodeFlags as OmrDecodeFlags;
  }

  return out;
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
  ): Promise<OmrTaskResult> {
    assertNotAborted(ctx.signal);
    const startMs = now();
    const payload = parsePayload(rawPayload);
    const { backend, modelAssetId } = selectBackendAndModelId(payload, ctx);
    const imageAssetId = payload.imageAssetId ?? DEFAULT_IMAGE_ASSET_ID;
    const decodeFlags: OmrDecodeFlags = payload.decodeFlags ?? {};

    // TabGrid's ctx.fetchAsset transparently uses OPFS so large model bundles
    // (86 MB WebGPU INT4 or 141 MB WASM INT8) are downloaded and verified once
    // per browser device and reused across all subsequent page tasks.
    ctx.reportProgress(0.05, `Fetching model asset "${modelAssetId}" (${backend})`);
    const modelBytes = await ctx.fetchAsset(modelAssetId);
    assertNotAborted(ctx.signal);

    ctx.reportProgress(0.25, `Fetching page image "${imageAssetId}"`);
    const imageBytes = await ctx.fetchAsset(imageAssetId);
    assertNotAborted(ctx.signal);

    ctx.reportProgress(0.4, `Loading OMR runtime module`);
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

    ctx.reportProgress(0.5, `Decoding page "${payload.pageId}" via ${backend}`);
    const decoded = await decodePage({
      pageId: payload.pageId,
      imageBytes,
      modelBytes,
      backend,
      decodeFlags,
      ...(payload.ocrUrl !== undefined ? { ocrUrl: payload.ocrUrl } : {}),
      ...(payload.wasmUrl !== undefined ? { wasmUrl: payload.wasmUrl } : {}),
      signal: ctx.signal,
      onProgress: (fraction, message) => {
        const mapped = 0.5 + clamp01(fraction) * 0.45;
        ctx.reportProgress(mapped, message);
      },
    });
    assertNotAborted(ctx.signal);

    if (typeof decoded?.bekern !== 'string') {
      throw new Error(
        `OMR runtime returned invalid output for "${payload.pageId}" (missing string "bekern")`,
      );
    }

    const elapsedMs = Math.max(0, Math.round((now() - startMs) * 100) / 100);
    const result: OmrTaskResult = {
      pageId: payload.pageId,
      bekern: decoded.bekern,
      elapsedMs,
      backend: decoded.backend ?? backend,
    };

    if (decoded.musicxml !== undefined) {
      result.musicxml = decoded.musicxml;
    }
    if (decoded.uncertainty !== undefined) {
      result.uncertainty = decoded.uncertainty;
    }

    ctx.reportProgress(1, `Decoded page "${payload.pageId}" in ${elapsedMs}ms`);
    return result;
  };
}

/**
 * Standard TabGrid `js-module` entrypoint invoked by `JsModuleExecutor`.
 */
export const run = createOmrTaskRunner();

export default run;
