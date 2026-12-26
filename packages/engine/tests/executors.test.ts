import { describe, expect, it, vi } from 'vitest';
import type { DeviceCapabilities, ExecutorKind, TaskRecord } from '@tabgrid/protocol';
import {
  BuiltinDemoExecutor,
  ExecutorRegistry,
  JsModuleExecutor,
  WasmKernelExecutor,
  WebGpuComputeExecutor,
  createDefaultRegistry,
  validateModuleUrl,
  type ExecutorContext,
  type GpuBufferLike,
  type GpuDeviceLike,
  type GpuLike,
  type MandelbrotTileResult,
  type MatmulResult,
  type PrimeSieveResult,
} from '../src/executors/index.js';

function makeCapabilities(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
    webgpu: false,
    shaderF16: false,
    maxBufferSize: 0,
    wasmSimd: true,
    cores: 8,
    memoryGb: 16,
    opfs: true,
    wakeLock: false,
    platform: 'linux',
    gpuVendor: 'unknown',
    gpuRenderer: 'unknown',
    tags: [],
    ...overrides,
  };
}

function makeTask(
  executor: ExecutorKind,
  payload: Record<string, unknown>,
  overrides: Partial<TaskRecord> = {},
): TaskRecord {
  const now = Date.now();
  return {
    id: 'task-1',
    jobId: 'job-1',
    key: 'key-1',
    executor,
    payload,
    assets: [],
    status: 'leased',
    priority: 0,
    attempts: 1,
    maxAttempts: 3,
    timeoutMs: 30_000,
    progress: 0,
    createdAt: now,
    updatedAt: now,
    ...overrides,
  };
}

function makeContext(
  task: TaskRecord,
  options: {
    capabilities?: Partial<DeviceCapabilities>;
    fetchAsset?: ExecutorContext['fetchAsset'];
    signal?: AbortSignal;
  } = {},
): { ctx: ExecutorContext; progressEvents: Array<{ progress: number; message?: string }> } {
  const progressEvents: Array<{ progress: number; message?: string }> = [];
  const ctx: ExecutorContext = {
    task,
    capabilities: makeCapabilities(options.capabilities),
    fetchAsset:
      options.fetchAsset ??
      (async () => {
        throw new Error('Unexpected fetchAsset call');
      }),
    reportProgress: (progress, message) => {
      progressEvents.push({ progress, message });
    },
    signal: options.signal ?? new AbortController().signal,
  };
  return { ctx, progressEvents };
}

function encodeUleb128(value: number): number[] {
  const out: number[] = [];
  let n = value >>> 0;
  do {
    let byte = n & 0x7f;
    n >>>= 7;
    if (n !== 0) {
      byte |= 0x80;
    }
    out.push(byte);
  } while (n !== 0);
  return out;
}

function wasmSection(id: number, body: number[]): number[] {
  return [id, ...encodeUleb128(body.length), ...body];
}

function wasmStr(value: string): number[] {
  const bytes = Array.from(new TextEncoder().encode(value));
  return [...encodeUleb128(bytes.length), ...bytes];
}

function wasmVec(items: number[][]): number[] {
  return [...encodeUleb128(items.length), ...items.flat()];
}

/**
 * Hand-assembled minimal valid WASM binary exporting `add(i32, i32) -> i32`.
 */
function buildAddWasm(): ArrayBuffer {
  const typeSection = wasmSection(1, wasmVec([[0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f]]));
  const funcSection = wasmSection(3, wasmVec([[0x00]]));
  const exportSection = wasmSection(7, wasmVec([[...wasmStr('add'), 0x00, 0x00]]));
  const body = [0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b];
  const codeSection = wasmSection(10, wasmVec([[...encodeUleb128(body.length), ...body]]));
  const bytes = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d,
    0x01, 0x00, 0x00, 0x00,
    ...typeSection,
    ...funcSection,
    ...exportSection,
    ...codeSection,
  ]);
  return bytes.buffer;
}

/**
 * Hand-assembled valid WASM binary implementing a WASI-free linear-memory JSON bridge:
 * - memory (1 page)
 * - alloc(len: i32) -> ptr: i32 (bump allocator starting at offset 16)
 * - dealloc(ptr: i32, len: i32) -> void
 * - result_len() -> i32
 * - run(ptr: i32, len: i32) -> ptr: i32 (copies input JSON into a fresh buffer and records length)
 */
function buildJsonEchoWasm(): ArrayBuffer {
  const I32 = 0x7f;
  const typeSection = wasmSection(
    1,
    wasmVec([
      [0x60, 0x01, I32, 0x01, I32], // 0: (i32) -> i32
      [0x60, 0x02, I32, I32, 0x00], // 1: (i32, i32) -> ()
      [0x60, 0x00, 0x01, I32], // 2: () -> i32
      [0x60, 0x02, I32, I32, 0x01, I32], // 3: (i32, i32) -> i32
    ]),
  );
  // Funcs: 0=alloc, 1=dealloc, 2=result_len, 3=run
  const funcSection = wasmSection(3, wasmVec([[0], [1], [2], [3]]));
  // Memory: min 1 page
  const memorySection = wasmSection(5, wasmVec([[0x00, 0x01]]));
  // Globals: 0=bump_ptr (mut i32 = 16), 1=last_len (mut i32 = 0)
  const globalSection = wasmSection(
    6,
    wasmVec([
      [I32, 0x01, 0x41, 0x10, 0x0b],
      [I32, 0x01, 0x41, 0x00, 0x0b],
    ]),
  );
  const exportSection = wasmSection(
    7,
    wasmVec([
      [...wasmStr('memory'), 0x02, 0x00],
      [...wasmStr('alloc'), 0x00, 0x00],
      [...wasmStr('dealloc'), 0x00, 0x01],
      [...wasmStr('result_len'), 0x00, 0x02],
      [...wasmStr('run'), 0x00, 0x03],
    ]),
  );

  // alloc(len): ptr = g0; g0 = ptr + len; return ptr
  const allocBody = [
    0x00, // 0 locals
    0x23, 0x00, // global.get 0
    0x23, 0x00, // global.get 0
    0x20, 0x00, // local.get 0
    0x6a, // i32.add
    0x24, 0x00, // global.set 0
    0x0b, // end
  ];

  // dealloc(ptr, len): no-op
  const deallocBody = [0x00, 0x0b];

  // result_len(): return g1
  const resultLenBody = [0x00, 0x23, 0x01, 0x0b];

  // run(inPtr, len): local 2 = outPtr = alloc(len); local 3 = i; copy byte-by-byte; g1 = len; return outPtr
  const runBody = [
    0x01, 0x02, I32, // 2 i32 locals: outPtr (2), i (3)
    0x20, 0x01, // local.get 1 (len)
    0x10, 0x00, // call alloc
    0x21, 0x02, // local.set 2 (outPtr)
    0x03, 0x40, // loop void
    0x20, 0x03, // local.get 3 (i)
    0x20, 0x01, // local.get 1 (len)
    0x49, // i32.lt_u
    0x04, 0x40, // if void
    0x20, 0x02, // local.get 2 (outPtr)
    0x20, 0x03, // local.get 3 (i)
    0x6a, // i32.add
    0x20, 0x00, // local.get 0 (inPtr)
    0x20, 0x03, // local.get 3 (i)
    0x6a, // i32.add
    0x2d, 0x00, 0x00, // i32.load8_u align=0 offset=0
    0x3a, 0x00, 0x00, // i32.store8 align=0 offset=0
    0x20, 0x03, // local.get 3 (i)
    0x41, 0x01, // i32.const 1
    0x6a, // i32.add
    0x21, 0x03, // local.set 3 (i)
    0x0c, 0x01, // br 1 (continue loop)
    0x0b, // end if
    0x0b, // end loop
    0x20, 0x01, // local.get 1 (len)
    0x24, 0x01, // global.set 1 (last_len)
    0x20, 0x02, // local.get 2 (outPtr)
    0x0b, // end
  ];

  const codeSection = wasmSection(
    10,
    wasmVec([
      [...encodeUleb128(allocBody.length), ...allocBody],
      [...encodeUleb128(deallocBody.length), ...deallocBody],
      [...encodeUleb128(resultLenBody.length), ...resultLenBody],
      [...encodeUleb128(runBody.length), ...runBody],
    ]),
  );

  const bytes = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d,
    0x01, 0x00, 0x00, 0x00,
    ...typeSection,
    ...funcSection,
    ...memorySection,
    ...globalSection,
    ...exportSection,
    ...codeSection,
  ]);
  return bytes.buffer;
}

function createMockGpu(
  computeFn: (input: Float32Array, outputLength: number) => Float32Array,
  options: { compilationErrors?: Array<{ type: string; message: string; lineNum?: number }> } = {},
) {
  const buffers: Array<{
    size: number;
    usage: number;
    label?: string;
    data: ArrayBuffer;
    destroyed: boolean;
    unmapped: boolean;
  }> = [];
  const dispatches: Array<[number, number?, number?]> = [];
  let destroyedDevice = false;

  const bufferToBacking = new Map<GpuBufferLike, (typeof buffers)[number]>();

  const device: GpuDeviceLike = {
    queue: {
      writeBuffer: vi.fn((buf, offset, data) => {
        const entry = bufferToBacking.get(buf);
        if (!entry) return;
        const src =
          data instanceof ArrayBuffer
            ? new Uint8Array(data)
            : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        new Uint8Array(entry.data, offset, src.byteLength).set(src);
      }),
      submit: vi.fn(),
      onSubmittedWorkDone: vi.fn(async () => {}),
    },
    createBuffer: vi.fn(({ size, usage, label }) => {
      const backing = {
        size,
        usage,
        label,
        data: new ArrayBuffer(size),
        destroyed: false,
        unmapped: false,
      };
      buffers.push(backing);
      const handle: GpuBufferLike = {
        size,
        mapAsync: vi.fn(async () => {}),
        getMappedRange: vi.fn((offset = 0, rangeSize?: number) => {
          return backing.data.slice(offset, rangeSize ? offset + rangeSize : undefined);
        }),
        unmap: vi.fn(() => {
          backing.unmapped = true;
        }),
        destroy: vi.fn(() => {
          backing.destroyed = true;
        }),
      };
      bufferToBacking.set(handle, backing);
      return handle;
    }),
    createShaderModule: vi.fn(() => ({
      getCompilationInfo: async () => ({
        messages: options.compilationErrors ?? [],
      }),
    })),
    createComputePipeline: vi.fn(() => ({
      getBindGroupLayout: vi.fn(() => ({})),
    })),
    createBindGroup: vi.fn(() => ({})),
    createCommandEncoder: vi.fn(() => {
      const ops: Array<{
        type: 'dispatch' | 'copy';
        src?: GpuBufferLike;
        dst?: GpuBufferLike;
        size?: number;
      }> = [];
      let boundInput: GpuBufferLike | undefined;
      let boundOutput: GpuBufferLike | undefined;

      return {
        beginComputePass: () => ({
          setPipeline: vi.fn(),
          setBindGroup: vi.fn(() => {
            boundInput = bufferToBacking.size >= 1 ? Array.from(bufferToBacking.keys())[0] : undefined;
            boundOutput = bufferToBacking.size >= 2 ? Array.from(bufferToBacking.keys())[1] : undefined;
          }),
          dispatchWorkgroups: (x: number, y?: number, z?: number) => {
            dispatches.push([x, y, z]);
            ops.push({ type: 'dispatch' });
          },
          end: vi.fn(),
        }),
        copyBufferToBuffer: (src, _srcOffset, dst, _dstOffset, size) => {
          ops.push({ type: 'copy', src, dst, size });
        },
        finish: () => {
          for (const op of ops) {
            if (op.type === 'dispatch' && boundInput && boundOutput) {
              const inBacking = bufferToBacking.get(boundInput)!;
              const outBacking = bufferToBacking.get(boundOutput)!;
              const inputFloats = new Float32Array(inBacking.data);
              const outLength = Math.floor(outBacking.size / 4);
              const computed = computeFn(inputFloats, outLength);
              new Float32Array(outBacking.data).set(computed.subarray(0, outLength));
            }
            if (op.type === 'copy' && op.src && op.dst) {
              const s = bufferToBacking.get(op.src)!;
              const d = bufferToBacking.get(op.dst)!;
              const len = op.size ?? s.size;
              new Uint8Array(d.data).set(new Uint8Array(s.data, 0, len));
            }
          }
          return {};
        },
      };
    }),
    destroy: vi.fn(() => {
      destroyedDevice = true;
    }),
  };

  const gpu: GpuLike = {
    requestAdapter: vi.fn(async () => ({
      requestDevice: vi.fn(async () => device),
    })),
  };

  return {
    gpu,
    device,
    buffers,
    dispatches,
    wasDeviceDestroyed: () => destroyedDevice,
  };
}

describe('ExecutorRegistry', () => {
  it('registers all four default executors and supports custom registration', () => {
    const registry = createDefaultRegistry();
    expect(registry.listKinds()).toEqual([
      'js-module',
      'wasm-kernel',
      'webgpu-compute',
      'builtin-demo',
    ]);
    expect(registry.has('js-module')).toBe(true);
    expect(registry.has('wasm-kernel')).toBe(true);
    expect(registry.has('webgpu-compute')).toBe(true);
    expect(registry.has('builtin-demo')).toBe(true);

    expect(registry.get('js-module')).toBeInstanceOf(JsModuleExecutor);
    expect(registry.get('wasm-kernel')).toBeInstanceOf(WasmKernelExecutor);
    expect(registry.get('webgpu-compute')).toBeInstanceOf(WebGpuComputeExecutor);
    expect(registry.get('builtin-demo')).toBeInstanceOf(BuiltinDemoExecutor);

    const empty = new ExecutorRegistry();
    expect(empty.has('builtin-demo')).toBe(false);
    expect(empty.get('builtin-demo')).toBeUndefined();

    const custom = new BuiltinDemoExecutor();
    empty.register(custom);
    expect(empty.get('builtin-demo')).toBe(custom);
    expect(empty.listKinds()).toEqual(['builtin-demo']);
  });
});

describe('BuiltinDemoExecutor', () => {
  const executor = new BuiltinDemoExecutor();

  it('computes exact prime-sieve counts, samples, and deterministic checksums', async () => {
    const task = makeTask('builtin-demo', {
      demo: 'prime-sieve',
      start: 1,
      end: 1000,
    });
    const { ctx, progressEvents } = makeContext(task);
    const res1 = (await executor.execute(ctx)) as PrimeSieveResult;
    const res2 = (await executor.execute(makeContext(task).ctx)) as PrimeSieveResult;

    expect(res1.count).toBe(168);
    expect(res1.primesSample.slice(0, 5)).toEqual([2, 3, 5, 7, 11]);
    expect(res1.checksum).toBe(res2.checksum);
    expect(progressEvents.length).toBeGreaterThan(0);
    expect(progressEvents[progressEvents.length - 1]!.progress).toBe(1);

    const rangeTask = makeTask('builtin-demo', {
      demo: 'prime-sieve',
      start: 2,
      end: 100,
    });
    const res100 = (await executor.execute(makeContext(rangeTask).ctx)) as PrimeSieveResult;
    expect(res100.count).toBe(25);
    expect(res100.checksum).not.toBe(res1.checksum);
  });

  it('handles prime-sieve abort signal', async () => {
    const controller = new AbortController();
    controller.abort();
    const task = makeTask('builtin-demo', {
      demo: 'prime-sieve',
      start: 2,
      end: 100_000,
    });
    const { ctx } = makeContext(task, { signal: controller.signal });
    await expect(executor.execute(ctx)).rejects.toMatchObject({ name: 'AbortError' });
  });

  it('computes deterministic matmul on CPU and uses WebGPU when requested and available', async () => {
    const taskA = makeTask('builtin-demo', { demo: 'matmul', size: 16, seed: 42 });
    const taskB = makeTask('builtin-demo', { demo: 'matmul', size: 16, seed: 42 });
    const taskC = makeTask('builtin-demo', { demo: 'matmul', size: 16, seed: 99 });

    const runA = (await executor.execute(makeContext(taskA).ctx)) as MatmulResult;
    const runB = (await executor.execute(makeContext(taskB).ctx)) as MatmulResult;
    const runC = (await executor.execute(makeContext(taskC).ctx)) as MatmulResult;

    expect(runA.size).toBe(16);
    expect(runA.backend).toBe('cpu');
    expect(runA.gflops).toBeGreaterThan(0);
    expect(runA.checksum).toBe(runB.checksum);
    expect(runA.checksum).not.toBe(runC.checksum);

    // WebGPU path with mocked GPUDevice
    const mock = createMockGpu((_input, outLen) => {
      const out = new Float32Array(outLen);
      for (let i = 0; i < outLen; i += 1) {
        out[i] = i * 0.25;
      }
      return out;
    });
    const gpuExec = new BuiltinDemoExecutor({ gpu: mock.gpu });
    const gpuTask = makeTask('builtin-demo', {
      demo: 'matmul',
      size: 8,
      seed: 7,
      useWebGpu: true,
    });
    const gpuRes = (await gpuExec.execute(
      makeContext(gpuTask, { capabilities: { webgpu: true } }).ctx,
    )) as MatmulResult;
    expect(gpuRes.backend).toBe('webgpu');
    expect(gpuRes.size).toBe(8);
    expect(gpuRes.gflops).toBeGreaterThan(0);
    expect(mock.dispatches).toEqual([[1, 1, 1]]);

    // Fallback to CPU when WebGPU requested but unavailable
    const fallbackExec = new BuiltinDemoExecutor({ gpu: null });
    const fallbackRes = (await fallbackExec.execute(
      makeContext(gpuTask, { capabilities: { webgpu: false } }).ctx,
    )) as MatmulResult;
    expect(fallbackRes.backend).toBe('cpu');
  });

  it('renders deterministic mandelbrot-tile mosaics with valid RGBA base64 and histogram', async () => {
    const task0 = makeTask('builtin-demo', {
      demo: 'mandelbrot-tile',
      width: 24,
      height: 16,
      tileX: 0,
      tileY: 0,
      tilesX: 2,
      tilesY: 2,
      maxIter: 64,
    });
    const task1 = makeTask('builtin-demo', {
      demo: 'mandelbrot-tile',
      width: 24,
      height: 16,
      tileX: 1,
      tileY: 1,
      tilesX: 2,
      tilesY: 2,
      maxIter: 64,
    });

    const { ctx, progressEvents } = makeContext(task0);
    const tile0 = (await executor.execute(ctx)) as MandelbrotTileResult;
    const tile0Repeat = (await executor.execute(makeContext(task0).ctx)) as MandelbrotTileResult;
    const tile1 = (await executor.execute(makeContext(task1).ctx)) as MandelbrotTileResult;

    expect(tile0.tileX).toBe(0);
    expect(tile0.tileY).toBe(0);
    expect(tile0.width).toBe(24);
    expect(tile0.height).toBe(16);
    expect(tile0.checksum).toBe(tile0Repeat.checksum);
    expect(tile0.checksum).not.toBe(tile1.checksum);
    expect(tile0.histogram.length).toBe(65);
    expect(tile0.histogram.reduce((acc, v) => acc + v, 0)).toBe(24 * 16);

    const decoded = Buffer.from(tile0.previewRgbaBase64, 'base64');
    expect(decoded.byteLength).toBe(24 * 16 * 4);
    expect(decoded[3]).toBe(255);
    expect(progressEvents[progressEvents.length - 1]!.progress).toBe(1);
  });

  it('rejects unknown demo workloads and abort signals', async () => {
    const bad = makeTask('builtin-demo', { demo: 'unknown-thing' });
    await expect(executor.execute(makeContext(bad).ctx)).rejects.toThrow(
      /Unknown builtin-demo workload/,
    );

    const controller = new AbortController();
    controller.abort();
    const mandelbrot = makeTask('builtin-demo', {
      demo: 'mandelbrot-tile',
      width: 8,
      height: 8,
      tileX: 0,
      tileY: 0,
      tilesX: 1,
      tilesY: 1,
      maxIter: 32,
    });
    await expect(
      executor.execute(makeContext(mandelbrot, { signal: controller.signal }).ctx),
    ).rejects.toMatchObject({ name: 'AbortError' });
  });
});

describe('WasmKernelExecutor', () => {
  const executor = new WasmKernelExecutor();

  it('instantiates a real hand-assembled WASM binary and invokes add(a, b)', async () => {
    const wasmBytes = buildAddWasm();
    const fetchAsset = vi.fn(async () => wasmBytes);
    const task = makeTask(
      'wasm-kernel',
      { fn: 'add', args: [19, 23] },
      { entrypoint: 'add-kernel' },
    );
    const { ctx, progressEvents } = makeContext(task, { fetchAsset });
    const out = await executor.execute(ctx);

    expect(fetchAsset).toHaveBeenCalledWith('add-kernel');
    expect(out).toEqual({ result: 42, memoryBytes: 0 });
    expect(progressEvents[progressEvents.length - 1]!.progress).toBe(1);
  });

  it('supports WASI-free linear memory JSON bridge via memory/alloc/dealloc/result_len', async () => {
    const wasmBytes = buildJsonEchoWasm();
    const fetchAsset = vi.fn(async () => wasmBytes);
    const input = { greeting: 'hello', values: [1, 2, 3] };
    const task = makeTask('wasm-kernel', { json: input });
    const { ctx } = makeContext(task, { fetchAsset });
    const out = await executor.execute(ctx);

    expect(fetchAsset).toHaveBeenCalledWith('wasm');
    expect(out.result).toEqual(input);
    expect(out.memoryBytes).toBe(65536);
  });

  it('throws descriptive errors for missing exports and respects abort', async () => {
    const wasmBytes = buildAddWasm();
    const task = makeTask('wasm-kernel', { fn: 'missing_fn' });
    await expect(
      executor.execute(makeContext(task, { fetchAsset: async () => wasmBytes }).ctx),
    ).rejects.toThrow(/missing_fn/);

    const controller = new AbortController();
    controller.abort();
    await expect(
      executor.execute(
        makeContext(task, { fetchAsset: async () => wasmBytes, signal: controller.signal }).ctx,
      ),
    ).rejects.toMatchObject({ name: 'AbortError' });
  });
});

describe('JsModuleExecutor', () => {
  it('validates allowed and disallowed URL schemes', () => {
    expect(validateModuleUrl('https://example.com/task.js')).toBe('https://example.com/task.js');
    expect(validateModuleUrl('http://localhost:3000/task.js')).toBe('http://localhost:3000/task.js');
    expect(validateModuleUrl('blob:https://example.com/550e8400')).toBe('blob:https://example.com/550e8400');
    expect(validateModuleUrl('./workers/task.js')).toBe('./workers/task.js');
    expect(validateModuleUrl('../shared/task.js')).toBe('../shared/task.js');
    expect(validateModuleUrl('/tasks/task.js')).toBe('/tasks/task.js');

    expect(() => validateModuleUrl('')).toThrow();
    expect(() => validateModuleUrl('//evil.example/a.js')).toThrow();
    expect(() => validateModuleUrl('javascript:alert(1)')).toThrow();
    expect(() => validateModuleUrl('file:///etc/passwd')).toThrow();
    expect(() => validateModuleUrl('ftp://example.com/a.js')).toThrow();
    expect(() => validateModuleUrl('data:text/javascript,export function run(){}')).toThrow();
    expect(
      validateModuleUrl('data:text/javascript,export function run(){}', { allowDataUrls: true }),
    ).toBe('data:text/javascript,export function run(){}');
    expect(() =>
      validateModuleUrl('data:text/plain,hello', { allowDataUrls: true }),
    ).toThrow();
  });

  it('invokes mod.run (preferred) or mod.default via injected loader', async () => {
    const loader = vi.fn(async (url: string) => {
      if (url.endsWith('both.js')) {
        return {
          run: async (payload: Record<string, unknown>) => ({ via: 'run', x: payload.x }),
          default: async () => ({ via: 'default' }),
        };
      }
      return {
        default: async (payload: Record<string, unknown>) => ({ via: 'default', x: payload.x }),
      };
    });

    const executor = new JsModuleExecutor({ loader });
    const runTask = makeTask('js-module', { x: 7 }, { entrypoint: './both.js' });
    const defTask = makeTask('js-module', { x: 9 }, { entrypoint: 'https://example.com/def.js' });

    expect(await executor.execute(makeContext(runTask).ctx)).toEqual({ via: 'run', x: 7 });
    expect(await executor.execute(makeContext(defTask).ctx)).toEqual({ via: 'default', x: 9 });
    expect(loader).toHaveBeenCalledTimes(2);
  });

  it('executes a real data-URI ES module when allowDataUrls is enabled', async () => {
    const code = 'export function run(payload) { return payload.a * payload.b; }';
    const dataUrl = `data:text/javascript;base64,${Buffer.from(code).toString('base64')}`;
    const executor = new JsModuleExecutor({ allowDataUrls: true });
    const task = makeTask('js-module', { a: 6, b: 7 }, { entrypoint: dataUrl });
    const result = await executor.execute(makeContext(task).ctx);
    expect(result).toBe(42);
  });

  it('errors when module lacks run/default or task lacks entrypoint', async () => {
    const missingEntry = makeTask('js-module', {});
    await expect(new JsModuleExecutor().execute(makeContext(missingEntry).ctx)).rejects.toThrow(
      /entrypoint/,
    );

    const badLoader = new JsModuleExecutor({ loader: async () => ({}) });
    const task = makeTask('js-module', {}, { entrypoint: './empty.js' });
    await expect(badLoader.execute(makeContext(task).ctx)).rejects.toThrow(/run.*default/);
  });
});

describe('WebGpuComputeExecutor', () => {
  it('throws a clean error when WebGPU is unavailable or adapter is null', async () => {
    const unavailable = new WebGpuComputeExecutor({ gpu: null });
    const task = makeTask('webgpu-compute', {
      wgsl: '@compute @workgroup_size(64) fn main() {}',
      input: [1, 2, 3],
    });
    await expect(unavailable.execute(makeContext(task).ctx)).rejects.toThrow(/WebGPU is unavailable/);

    const noAdapter = new WebGpuComputeExecutor({
      gpu: { requestAdapter: async () => null },
    });
    await expect(noAdapter.execute(makeContext(task).ctx)).rejects.toThrow(/adapter/);
  });

  it('compiles shader, dispatches expected workgroups, reads back output, and cleans up resources', async () => {
    const mock = createMockGpu((input, outLen) => {
      const out = new Float32Array(outLen);
      for (let i = 0; i < outLen; i += 1) {
        out[i] = (input[i] ?? 0) * 2;
      }
      return out;
    });
    const executor = new WebGpuComputeExecutor({ gpu: mock.gpu });
    const input = Array.from({ length: 10 }, (_, i) => i + 1);
    const task = makeTask('webgpu-compute', {
      wgsl: '@compute @workgroup_size(4) fn main() {}',
      entryPoint: 'main',
      input,
      outputLength: 10,
      workgroupSize: 4,
    });

    const { ctx, progressEvents } = makeContext(task);
    const res = await executor.execute(ctx);

    expect(res.output).toEqual(input.map((v) => v * 2));
    expect(res.dispatchCount).toBe(3);
    expect(res.gpuTimeMs).toBeGreaterThanOrEqual(0);
    expect(mock.dispatches).toEqual([[3, undefined, undefined]]);
    expect(mock.buffers.length).toBe(3);
    expect(mock.buffers.every((b) => b.destroyed)).toBe(true);
    expect(mock.wasDeviceDestroyed()).toBe(true);
    expect(progressEvents[progressEvents.length - 1]!.progress).toBe(1);
  });

  it('surfaces WGSL compilation errors and validates payloads', async () => {
    const mock = createMockGpu(() => new Float32Array(0), {
      compilationErrors: [{ type: 'error', message: 'unexpected token', lineNum: 3 }],
    });
    const executor = new WebGpuComputeExecutor({ gpu: mock.gpu });
    const badShaderTask = makeTask('webgpu-compute', {
      wgsl: 'broken wgsl',
      input: [1, 2],
    });
    await expect(executor.execute(makeContext(badShaderTask).ctx)).rejects.toThrow(
      /line 3: unexpected token/,
    );
    expect(mock.wasDeviceDestroyed()).toBe(true);

    const badPayload = makeTask('webgpu-compute', { wgsl: '', input: [1] });
    await expect(executor.execute(makeContext(badPayload).ctx)).rejects.toThrow(/wgsl/);

    const badInput = makeTask('webgpu-compute', { wgsl: 'fn main(){}', input: ['nope'] });
    await expect(executor.execute(makeContext(badInput).ctx)).rejects.toThrow(/input/);
  });
});
