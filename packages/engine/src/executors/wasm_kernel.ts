import {
  clampProgress,
  throwIfAborted,
  type ExecutorContext,
  type TaskExecutor,
} from './types.js';

export type WasmImports = Record<string, Record<string, unknown>>;

export interface WasmKernelExecutorOptions {
  /** Optional custom import object passed to WebAssembly.instantiate. */
  imports?: WasmImports;
  /** Maximum number of compiled WebAssembly.Module instances cached in memory. */
  maxCachedModules?: number;
}

export interface WasmKernelResult {
  result: unknown;
  memoryBytes: number;
}

type WasmFn = (...args: unknown[]) => unknown;
type WasmAllocFn = (byteLength: number) => number;
type WasmDeallocFn = (ptr: number, byteLength: number) => void;
type WasmLenFn = () => number;

const DEFAULT_MAX_CACHED_MODULES = 16;

function isNumericArg(value: unknown): value is number | bigint {
  return typeof value === 'number' || typeof value === 'bigint';
}

function isRangeInBounds(memory: WebAssembly.Memory, ptr: number, len: number): boolean {
  if (!Number.isSafeInteger(ptr) || ptr < 0 || !Number.isSafeInteger(len) || len < 0) {
    return false;
  }
  const byteLength = memory.buffer.byteLength;
  return ptr <= byteLength && len <= byteLength - ptr;
}

function assertMemoryRange(
  memory: WebAssembly.Memory,
  ptr: number,
  len: number,
  label: string,
): void {
  if (!Number.isSafeInteger(ptr) || ptr < 0 || !Number.isSafeInteger(len) || len < 0) {
    throw new Error(
      `WASM ${label} pointer/length must be non-negative safe integers (got ptr=${String(ptr)}, len=${String(len)})`,
    );
  }
  const byteLength = memory.buffer.byteLength;
  if (ptr > byteLength || len > byteLength - ptr) {
    throw new Error(
      `WASM ${label} range [${ptr}, ${ptr + len}) exceeds linear memory size (${byteLength} bytes)`,
    );
  }
}

function readUtf8(memory: WebAssembly.Memory, ptr: number, len: number): string {
  assertMemoryRange(memory, ptr, len, 'output');
  const view = new Uint8Array(memory.buffer, ptr, len);
  const decoder = new TextDecoder('utf-8');
  return decoder.decode(view);
}

function writeUtf8(memory: WebAssembly.Memory, ptr: number, bytes: Uint8Array): void {
  assertMemoryRange(memory, ptr, bytes.byteLength, 'input');
  const target = new Uint8Array(memory.buffer, ptr, bytes.byteLength);
  target.set(bytes);
}

function shouldUseJsonBridge(
  payload: Record<string, unknown>,
  hasBridgeExports: boolean,
): boolean {
  if (!hasBridgeExports) {
    return false;
  }
  if (payload.mode === 'json' || payload.json !== undefined || payload.input !== undefined) {
    return true;
  }
  const args = payload.args;
  if (args === undefined) {
    return false;
  }
  if (Array.isArray(args)) {
    return args.some((item) => !isNumericArg(item));
  }
  return !isNumericArg(args);
}

async function computeModuleCacheKey(
  bytes: ArrayBuffer,
  sha256?: string,
): Promise<string | undefined> {
  if (sha256) {
    return `sha256:${sha256.trim().toLowerCase().replace(/^sha256:/, '')}`;
  }
  const subtle = globalThis.crypto?.subtle;
  if (subtle && typeof subtle.digest === 'function') {
    const digest = await subtle.digest('SHA-256', bytes);
    const view = new Uint8Array(digest);
    let hex = '';
    for (let i = 0; i < view.length; i += 1) {
      hex += view[i]!.toString(16).padStart(2, '0');
    }
    return `sha256:${hex}`;
  }
  return undefined;
}

/**
 * Executes a WebAssembly module fetched through `ctx.fetchAsset`.
 * Caches compiled WebAssembly.Module instances and supports both direct numeric
 * exports and a WASI-free linear-memory JSON bridge when `memory`, `alloc`, and
 * `dealloc` exports are present.
 */
export class WasmKernelExecutor implements TaskExecutor {
  readonly kind = 'wasm-kernel' as const;
  private readonly imports: WasmImports;
  private readonly maxCachedModules: number;
  private readonly moduleCache = new Map<string, WebAssembly.Module>();

  constructor(options: WasmKernelExecutorOptions = {}) {
    this.imports = options.imports ?? {};
    this.maxCachedModules =
      typeof options.maxCachedModules === 'number' &&
      Number.isFinite(options.maxCachedModules) &&
      options.maxCachedModules >= 0
        ? Math.floor(options.maxCachedModules)
        : DEFAULT_MAX_CACHED_MODULES;
  }

  private async compileOrGetCached(
    bytes: ArrayBuffer,
    sha256?: string,
  ): Promise<WebAssembly.Module> {
    const cacheKey =
      this.maxCachedModules > 0 ? await computeModuleCacheKey(bytes, sha256) : undefined;
    if (cacheKey) {
      const cached = this.moduleCache.get(cacheKey);
      if (cached) {
        this.moduleCache.delete(cacheKey);
        this.moduleCache.set(cacheKey, cached);
        return cached;
      }
    }

    const compiled = await WebAssembly.compile(bytes);
    if (cacheKey && this.maxCachedModules > 0) {
      while (this.moduleCache.size >= this.maxCachedModules) {
        const oldest = this.moduleCache.keys().next().value;
        if (oldest === undefined) {
          break;
        }
        this.moduleCache.delete(oldest);
      }
      this.moduleCache.set(cacheKey, compiled);
    }
    return compiled;
  }

  async execute(ctx: ExecutorContext): Promise<WasmKernelResult> {
    throwIfAborted(ctx.signal);

    const payload = ctx.task.payload ?? {};
    const assetRef = ctx.task.entrypoint ?? 'wasm';
    const fnName =
      typeof payload.fn === 'string' && payload.fn.trim().length > 0
        ? payload.fn.trim()
        : 'run';

    ctx.reportProgress(clampProgress(0.1), `Fetching WASM asset "${assetRef}"`);
    const bytes = await ctx.fetchAsset(assetRef);
    throwIfAborted(ctx.signal);

    if (!(bytes instanceof ArrayBuffer) || bytes.byteLength === 0) {
      throw new Error(`WASM asset "${assetRef}" is empty or invalid`);
    }

    const matchedAsset = ctx.task.assets.find((item) => item.id === assetRef);

    ctx.reportProgress(clampProgress(0.35), 'Instantiating WebAssembly module');
    const module = await this.compileOrGetCached(bytes, matchedAsset?.sha256);
    throwIfAborted(ctx.signal);
    const instance = await WebAssembly.instantiate(
      module,
      this.imports as WebAssembly.Imports,
    );
    throwIfAborted(ctx.signal);

    const exportsMap = instance.exports;
    const targetExport = exportsMap[fnName];
    if (typeof targetExport !== 'function') {
      throw new Error(
        `WASM module "${assetRef}" does not export a callable function named "${fnName}"`,
      );
    }

    const fn = targetExport as WasmFn;
    const memory =
      exportsMap.memory instanceof WebAssembly.Memory
        ? exportsMap.memory
        : undefined;
    const alloc =
      typeof exportsMap.alloc === 'function'
        ? (exportsMap.alloc as WasmAllocFn)
        : undefined;
    const dealloc =
      typeof exportsMap.dealloc === 'function'
        ? (exportsMap.dealloc as WasmDeallocFn)
        : undefined;
    const resultLenFn =
      typeof exportsMap.get_result_len === 'function'
        ? (exportsMap.get_result_len as WasmLenFn)
        : typeof exportsMap.result_len === 'function'
          ? (exportsMap.result_len as WasmLenFn)
          : undefined;

    const hasBridgeExports = Boolean(memory && alloc && dealloc);
    ctx.reportProgress(clampProgress(0.6), `Invoking "${fnName}"`);

    let result: unknown;
    if (shouldUseJsonBridge(payload, hasBridgeExports) && memory && alloc && dealloc) {
      const jsonSource =
        payload.json !== undefined
          ? payload.json
          : payload.input !== undefined
            ? payload.input
            : payload.args ?? null;
      const encoded = new TextEncoder().encode(JSON.stringify(jsonSource));
      const inPtr = alloc(encoded.byteLength);
      if (inPtr === 0 && encoded.byteLength > 0) {
        throw new Error('WASM alloc returned null pointer for JSON payload');
      }
      assertMemoryRange(memory, inPtr, encoded.byteLength, 'input');

      try {
        writeUtf8(memory, inPtr, encoded);
        const rawReturn = fn(inPtr, encoded.byteLength);

        if (typeof rawReturn === 'bigint') {
          // Packed return convention: high 32 bits = pointer, low 32 bits = byte length.
          const outPtr = Number((rawReturn >> 32n) & 0xffffffffn);
          const outLen = Number(rawReturn & 0xffffffffn);
          let text: string;
          try {
            text = readUtf8(memory, outPtr, outLen);
          } finally {
            if (outLen > 0 && outPtr !== inPtr && isRangeInBounds(memory, outPtr, outLen)) {
              dealloc(outPtr, outLen);
            }
          }
          result = text.length > 0 ? JSON.parse(text) : null;
        } else if (typeof rawReturn === 'number' && resultLenFn) {
          const outPtr = rawReturn;
          const outLen = resultLenFn();
          if (typeof outLen !== 'number' || !Number.isSafeInteger(outLen) || outLen < 0) {
            throw new Error(
              `WASM result length must be a non-negative integer, got ${String(outLen)}`,
            );
          }
          let text: string;
          try {
            text = readUtf8(memory, outPtr, outLen);
          } finally {
            if (outLen > 0 && outPtr !== inPtr && isRangeInBounds(memory, outPtr, outLen)) {
              dealloc(outPtr, outLen);
            }
          }
          result = text.length > 0 ? JSON.parse(text) : null;
        } else if (typeof rawReturn === 'number' && payload.outLen !== undefined) {
          if (
            typeof payload.outLen !== 'number' ||
            !Number.isSafeInteger(payload.outLen) ||
            payload.outLen < 0
          ) {
            throw new Error(
              `WASM payload.outLen must be a non-negative integer, got ${String(payload.outLen)}`,
            );
          }
          const outPtr = rawReturn;
          const outLen = payload.outLen;
          let text: string;
          try {
            text = readUtf8(memory, outPtr, outLen);
          } finally {
            if (outLen > 0 && outPtr !== inPtr && isRangeInBounds(memory, outPtr, outLen)) {
              dealloc(outPtr, outLen);
            }
          }
          result = text.length > 0 ? JSON.parse(text) : null;
        } else if (typeof rawReturn === 'number') {
          throw new Error(
            `WASM JSON-bridge function "${fnName}" returned pointer ${rawReturn} without length metadata (export "get_result_len"/"result_len" or provide payload.outLen)`,
          );
        } else {
          result = rawReturn;
        }
      } finally {
        if (encoded.byteLength > 0 && isRangeInBounds(memory, inPtr, encoded.byteLength)) {
          dealloc(inPtr, encoded.byteLength);
        }
      }
      throwIfAborted(ctx.signal);
    } else {
      const rawArgs = payload.args;
      let callArgs: unknown[] = [];
      if (Array.isArray(rawArgs)) {
        callArgs = rawArgs;
      } else if (rawArgs !== undefined) {
        callArgs = [rawArgs];
      }
      if (!callArgs.every(isNumericArg)) {
        throw new Error(
          `WASM function "${fnName}" received non-numeric args, but module does not export memory/alloc/dealloc for the JSON bridge`,
        );
      }
      result = fn(...callArgs);
      throwIfAborted(ctx.signal);
    }

    const memoryBytes = memory ? memory.buffer.byteLength : 0;
    ctx.reportProgress(1, 'WASM execution completed');
    return { result, memoryBytes };
  }
}
