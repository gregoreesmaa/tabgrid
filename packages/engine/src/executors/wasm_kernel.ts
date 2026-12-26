import {
  clampProgress,
  throwIfAborted,
  type ExecutorContext,
  type TaskExecutor,
} from './types.js';

export interface WasmKernelExecutorOptions {
  /** Optional custom import object passed to WebAssembly.instantiate. */
  imports?: WebAssembly.Imports;
}

export interface WasmKernelResult {
  result: unknown;
  memoryBytes: number;
}

type WasmFn = (...args: unknown[]) => unknown;
type WasmAllocFn = (byteLength: number) => number;
type WasmDeallocFn = (ptr: number, byteLength: number) => void;
type WasmLenFn = () => number;

function isNumericArg(value: unknown): value is number | bigint {
  return typeof value === 'number' || typeof value === 'bigint';
}

function readUtf8(memory: WebAssembly.Memory, ptr: number, len: number): string {
  const view = new Uint8Array(memory.buffer, ptr >>> 0, len >>> 0);
  const decoder = new TextDecoder('utf-8');
  return decoder.decode(view);
}

function writeUtf8(memory: WebAssembly.Memory, ptr: number, bytes: Uint8Array): void {
  const target = new Uint8Array(memory.buffer, ptr >>> 0, bytes.byteLength);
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

/**
 * Executes a WebAssembly module fetched through `ctx.fetchAsset`.
 * Supports both direct numeric exports and a WASI-free linear-memory JSON bridge
 * when `memory`, `alloc`, and `dealloc` exports are present.
 */
export class WasmKernelExecutor implements TaskExecutor {
  readonly kind = 'wasm-kernel' as const;
  private readonly imports: WebAssembly.Imports;

  constructor(options: WasmKernelExecutorOptions = {}) {
    this.imports = options.imports ?? {};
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

    ctx.reportProgress(clampProgress(0.35), 'Instantiating WebAssembly module');
    const instantiated = await WebAssembly.instantiate(bytes, this.imports);
    throwIfAborted(ctx.signal);

    const exportsMap = instantiated.instance.exports;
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

      try {
        writeUtf8(memory, inPtr, encoded);
        const rawReturn = fn(inPtr, encoded.byteLength);
        throwIfAborted(ctx.signal);

        if (typeof rawReturn === 'bigint') {
          // Packed return convention: high 32 bits = pointer, low 32 bits = byte length.
          const outPtr = Number((rawReturn >> 32n) & 0xffffffffn);
          const outLen = Number(rawReturn & 0xffffffffn);
          try {
            const text = readUtf8(memory, outPtr, outLen);
            result = text.length > 0 ? JSON.parse(text) : null;
          } finally {
            if (outLen > 0) {
              dealloc(outPtr, outLen);
            }
          }
        } else if (typeof rawReturn === 'number' && resultLenFn) {
          const outPtr = rawReturn >>> 0;
          const outLen = Number(resultLenFn()) >>> 0;
          try {
            const text = readUtf8(memory, outPtr, outLen);
            result = text.length > 0 ? JSON.parse(text) : null;
          } finally {
            if (outLen > 0 && outPtr !== inPtr) {
              dealloc(outPtr, outLen);
            }
          }
        } else if (
          typeof rawReturn === 'number' &&
          typeof payload.outLen === 'number' &&
          payload.outLen > 0
        ) {
          const outPtr = rawReturn >>> 0;
          const outLen = payload.outLen >>> 0;
          try {
            const text = readUtf8(memory, outPtr, outLen);
            result = text.length > 0 ? JSON.parse(text) : null;
          } finally {
            if (outPtr !== inPtr) {
              dealloc(outPtr, outLen);
            }
          }
        } else {
          result = rawReturn;
        }
      } finally {
        if (encoded.byteLength > 0) {
          dealloc(inPtr, encoded.byteLength);
        }
      }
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
