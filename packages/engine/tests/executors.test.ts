import { describe, expect, it, vi } from 'vitest';
import type {
  DeviceCapabilities,
  ExecutorKind,
  TaskCheckpoint,
  TaskRecord,
} from '@tabgrid/protocol';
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
  type ReportGoalInput,
  type SaveCheckpointOptions,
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
    checkpoint?: TaskCheckpoint;
    saveCheckpoint?: ExecutorContext['saveCheckpoint'];
    reportGoal?: ExecutorContext['reportGoal'];
  } = {},
): {
  ctx: ExecutorContext;
  progressEvents: Array<{ progress: number; message?: string }>;
  goalEvents: ReportGoalInput[];
  checkpoints: Array<{ state: unknown; opts?: SaveCheckpointOptions }>;
} {
  const progressEvents: Array<{ progress: number; message?: string }> = [];
  const goalEvents: ReportGoalInput[] = [];
  const checkpoints: Array<{ state: unknown; opts?: SaveCheckpointOptions }> = [];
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
    checkpoint: options.checkpoint,
    saveCheckpoint:
      options.saveCheckpoint ??
      (async (state, opts) => {
        checkpoints.push({ state, opts });
      }),
    reportGoal:
      options.reportGoal ??
      ((goal) => {
        goalEvents.push(goal);
      }),
  };
  return { ctx, progressEvents, goalEvents, checkpoints };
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

  it('aborts prime-sieve mid-task and resumes from checkpoint with bit-identical output', async () => {
    const task = makeTask('builtin-demo', {
      demo: 'prime-sieve',
      start: 2,
      end: 100_001,
      chunkSize: 25_000,
    });

    // Uninterrupted baseline.
    const baselineRun = makeContext(task);
    const baseline = (await executor.execute(baselineRun.ctx)) as PrimeSieveResult;
    expect(baselineRun.checkpoints).toHaveLength(4);
    expect(baselineRun.goalEvents[0]!.unitLabel).toBe('numbers');
    expect(baselineRun.goalEvents[0]!.stage).toBe('sieving');
    expect(baselineRun.goalEvents[baselineRun.goalEvents.length - 1]!.unitsDone).toBe(100_000);
    expect(baselineRun.goalEvents[baselineRun.goalEvents.length - 1]!.unitsTotal).toBe(100_000);

    // Attempt 1: save checkpoints and abort once >= 50% complete.
    const controller = new AbortController();
    let latestCheckpoint: TaskCheckpoint | undefined;
    let attempt1Checkpoints = 0;
    const attempt1 = makeContext(task, {
      signal: controller.signal,
      saveCheckpoint: async (state, opts) => {
        attempt1Checkpoints += 1;
        latestCheckpoint = {
          taskId: task.id,
          jobId: task.jobId,
          seq: attempt1Checkpoints,
          progress: opts?.progress ?? 0,
          state,
          unitsDone: opts?.unitsDone,
          unitsTotal: opts?.unitsTotal,
          stage: opts?.stage,
          message: opts?.message,
          savedAt: Date.now(),
          workerId: 'worker-a',
        };
        if ((opts?.progress ?? 0) >= 0.5) {
          controller.abort();
        }
      },
    });

    await expect(executor.execute(attempt1.ctx)).rejects.toMatchObject({ name: 'AbortError' });
    expect(latestCheckpoint).toBeDefined();
    expect(attempt1Checkpoints).toBe(2);
    expect(latestCheckpoint!.unitsDone).toBe(50_000);
    expect(latestCheckpoint!.progress).toBeCloseTo(0.5, 6);

    // Attempt 2: resume from the saved checkpoint on a new runner.
    const attempt2 = makeContext(task, { checkpoint: latestCheckpoint });
    const resumed = (await executor.execute(attempt2.ctx)) as PrimeSieveResult;

    expect(resumed).toEqual(baseline);
    // Skipped the first 2 chunks (50,000 numbers).
    expect(attempt2.checkpoints).toHaveLength(2);
    expect(attempt2.goalEvents[0]!.unitsDone).toBe(75_000);
    expect(attempt2.goalEvents[attempt2.goalEvents.length - 1]!.unitsDone).toBe(100_000);

    // Resuming from an already-completed checkpoint skips all chunk work.
    const finalCheckpoint: TaskCheckpoint = {
      ...latestCheckpoint!,
      seq: 99,
      progress: 1,
      state: {
        nextStart: 100_002,
        count: baseline.count,
        checksum: baseline.checksum,
        primesSample: baseline.primesSample,
      },
    };
    const noopRun = makeContext(task, { checkpoint: finalCheckpoint });
    const noopRes = (await executor.execute(noopRun.ctx)) as PrimeSieveResult;
    expect(noopRes).toEqual(baseline);
    expect(noopRun.checkpoints).toHaveLength(0);
  });

  it('checkpoints and resumes matmul row blocks with bit-identical checksum', async () => {
    const task = makeTask('builtin-demo', {
      demo: 'matmul',
      size: 16,
      seed: 123,
      checkpointRows: 4,
    });

    const baselineRun = makeContext(task);
    const baseline = (await executor.execute(baselineRun.ctx)) as MatmulResult;
    expect(baselineRun.checkpoints).toHaveLength(4);
    expect(baselineRun.goalEvents[0]!.unitLabel).toBe('rows');
    expect(baselineRun.goalEvents[0]!.stage).toBe('matmul');

    const controller = new AbortController();
    let midCheckpoint: TaskCheckpoint | undefined;
    let savedCount = 0;
    const attempt1 = makeContext(task, {
      signal: controller.signal,
      saveCheckpoint: async (state, opts) => {
        savedCount += 1;
        midCheckpoint = {
          taskId: task.id,
          jobId: task.jobId,
          seq: savedCount,
          progress: opts?.progress ?? 0,
          state,
          unitsDone: opts?.unitsDone,
          unitsTotal: opts?.unitsTotal,
          stage: opts?.stage,
          savedAt: Date.now(),
          workerId: 'worker-a',
        };
        if ((opts?.unitsDone ?? 0) >= 8) {
          controller.abort();
        }
      },
    });

    await expect(executor.execute(attempt1.ctx)).rejects.toMatchObject({ name: 'AbortError' });
    expect(midCheckpoint?.unitsDone).toBe(8);

    const attempt2 = makeContext(task, { checkpoint: midCheckpoint });
    const resumed = (await executor.execute(attempt2.ctx)) as MatmulResult;
    expect(resumed.checksum).toBe(baseline.checksum);
    expect(resumed.size).toBe(16);
    expect(resumed.backend).toBe('cpu');
    expect(attempt2.checkpoints).toHaveLength(2);
    expect(attempt2.goalEvents[0]!.unitsDone).toBe(9);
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

    const { ctx, progressEvents, goalEvents } = makeContext(task0);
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
    expect(goalEvents.length).toBeGreaterThan(0);
    expect(goalEvents[0]!.unitLabel).toBe('scanlines');
    expect(goalEvents[0]!.stage).toBe('render');
    expect(goalEvents[goalEvents.length - 1]!.unitsDone).toBe(16);
    expect(goalEvents[goalEvents.length - 1]!.unitsTotal).toBe(16);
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
    expect(validateModuleUrl('./foo..bar.js')).toBe('./foo..bar.js');
    expect(validateModuleUrl('/tasks/task.js')).toBe('/tasks/task.js');

    expect(() => validateModuleUrl('../shared/task.js')).toThrow(/\.\./);
    expect(() => validateModuleUrl('./a/../b.js')).toThrow(/\.\./);
    expect(() => validateModuleUrl('./%2e%2e/secret.js')).toThrow(/\.\./);
    expect(() => validateModuleUrl('https://example.com/../secret.js')).toThrow(/\.\./);
    expect(() => validateModuleUrl('..\\secret.js')).toThrow(/backslash/i);
    expect(() => validateModuleUrl('./a\\b.js')).toThrow(/backslash/i);
    expect(() => validateModuleUrl('./%5csecret.js')).toThrow(/backslash/i);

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

  it('resolves relative entrypoints against baseUrl and falls back to globalThis.location.href', async () => {
    const loader = vi.fn(async (url: string) => ({
      run: async () => ({ url }),
    }));

    const withBase = new JsModuleExecutor({
      baseUrl: 'http://127.0.0.1:8765',
      loader,
    });
    const relTask = makeTask('js-module', {}, { entrypoint: '/assets/exp_foo.mjs' });
    const absTask = makeTask('js-module', {}, { entrypoint: 'https://cdn.example/mod.mjs' });

    expect(await withBase.execute(makeContext(relTask).ctx)).toEqual({
      url: 'http://127.0.0.1:8765/assets/exp_foo.mjs',
    });
    expect(await withBase.execute(makeContext(absTask).ctx)).toEqual({
      url: 'https://cdn.example/mod.mjs',
    });

    const originalLocation = (globalThis as { location?: unknown }).location;
    Object.defineProperty(globalThis, 'location', {
      value: { href: 'https://browser.example:8443/worker' },
      configurable: true,
    });
    try {
      const browserExec = new JsModuleExecutor({ loader });
      expect(await browserExec.execute(makeContext(relTask).ctx)).toEqual({
        url: 'https://browser.example:8443/assets/exp_foo.mjs',
      });
    } finally {
      if (originalLocation === undefined) {
        delete (globalThis as { location?: unknown }).location;
      } else {
        Object.defineProperty(globalThis, 'location', {
          value: originalLocation,
          configurable: true,
        });
      }
    }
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

    const oversizedOut = makeTask('webgpu-compute', {
      wgsl: 'fn main(){}',
      input: [1],
      outputLength: 999_999_999,
    });
    await expect(executor.execute(makeContext(oversizedOut).ctx)).rejects.toThrow(/maximum/);

    // Validation and OOM error scopes surface errors cleanly.
    const pushErrorScope = vi.fn();
    const popErrorScope = vi
      .fn()
      .mockResolvedValueOnce({ message: 'invalid bind group' })
      .mockResolvedValueOnce(null);
    const scopedMock = createMockGpu(() => new Float32Array(1));
    scopedMock.device.pushErrorScope = pushErrorScope;
    scopedMock.device.popErrorScope = popErrorScope;
    const scopedExec = new WebGpuComputeExecutor({ gpu: scopedMock.gpu });
    const scopedTask = makeTask('webgpu-compute', {
      wgsl: '@compute @workgroup_size(1) fn main() {}',
      input: [1],
    });
    await expect(scopedExec.execute(makeContext(scopedTask).ctx)).rejects.toThrow(
      /invalid bind group/,
    );
    expect(pushErrorScope).toHaveBeenCalledWith('out-of-memory');
    expect(pushErrorScope).toHaveBeenCalledWith('validation');
    expect(popErrorScope).toHaveBeenCalledTimes(2);

    // Out-of-memory error scope surfaces OOM errors.
    const oomMock = createMockGpu(() => new Float32Array(1));
    oomMock.device.pushErrorScope = vi.fn();
    oomMock.device.popErrorScope = vi
      .fn()
      .mockResolvedValueOnce(null)
      .mockResolvedValueOnce({ message: 'buffer alloc failed' });
    await expect(
      new WebGpuComputeExecutor({ gpu: oomMock.gpu }).execute(makeContext(scopedTask).ctx),
    ).rejects.toThrow(/out-of-memory.*buffer alloc failed/i);

    // popErrorScope rejection is surfaced as an error rather than swallowed.
    const popRejectMock = createMockGpu(() => new Float32Array(1));
    popRejectMock.device.pushErrorScope = vi.fn();
    popRejectMock.device.popErrorScope = vi.fn().mockRejectedValue(new Error('device lost on pop'));
    await expect(
      new WebGpuComputeExecutor({ gpu: popRejectMock.gpu }).execute(makeContext(scopedTask).ctx),
    ).rejects.toThrow(/device lost on pop/);
  });

  it('guards wasm_kernel bigint outPtr === inPtr double-dealloc, bounds checks, and missing length metadata', async () => {
    // Build a synthetic WASM instance by stubbing WebAssembly.compile / instantiate.
    const memory = new WebAssembly.Memory({ initial: 1 });
    const deallocSpy = vi.fn();
    let mode: 'same-ptr' | 'oob' | 'no-len' | 'neg-len' = 'same-ptr';

    const fakeExports: Record<string, unknown> = {
      memory,
      alloc: (len: number) => {
        expect(len).toBeGreaterThan(0);
        return 16;
      },
      dealloc: deallocSpy,
      run: (inPtr: number, inLen: number) => {
        if (mode === 'same-ptr') {
          return (BigInt(inPtr) << 32n) | BigInt(inLen);
        }
        if (mode === 'oob') {
          return (BigInt(65530) << 32n) | BigInt(100);
        }
        if (mode === 'neg-len') {
          return inPtr;
        }
        return inPtr;
      },
    };

    const fakeModule = {} as WebAssembly.Module;
    const compileSpy = vi.spyOn(WebAssembly, 'compile').mockResolvedValue(fakeModule);
    const instSpy = vi
      .spyOn(WebAssembly, 'instantiate')
      .mockResolvedValue({ exports: fakeExports } as unknown as WebAssembly.Instance);

    try {
      const executor = new WasmKernelExecutor();
      const bytes = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]).buffer;

      // 1. outPtr === inPtr calls dealloc only ONCE (outer finally), not twice.
      const res1 = await executor.execute(
        makeContext(makeTask('wasm-kernel', { json: { ok: true } }), {
          fetchAsset: async () => bytes,
        }).ctx,
      );
      expect(res1.result).toEqual({ ok: true });
      expect(deallocSpy).toHaveBeenCalledTimes(1);

      // 2. Module cache reuses compiled WebAssembly.Module for identical bytes.
      deallocSpy.mockClear();
      await executor.execute(
        makeContext(makeTask('wasm-kernel', { json: { ok: true } }), {
          fetchAsset: async () => bytes,
        }).ctx,
      );
      expect(compileSpy).toHaveBeenCalledTimes(1);

      // 3. Out-of-bounds packed range throws without calling dealloc on bad output ptr.
      mode = 'oob';
      deallocSpy.mockClear();
      await expect(
        executor.execute(
          makeContext(makeTask('wasm-kernel', { json: { x: 1 } }), {
            fetchAsset: async () => bytes,
          }).ctx,
        ),
      ).rejects.toThrow(/exceeds linear memory/);
      expect(deallocSpy).toHaveBeenCalledTimes(1);

      // 4. Number return without result_len or payload.outLen throws explicitly.
      mode = 'no-len';
      await expect(
        executor.execute(
          makeContext(makeTask('wasm-kernel', { json: { x: 1 } }), {
            fetchAsset: async () => bytes,
          }).ctx,
        ),
      ).rejects.toThrow(/without length metadata/);

      // 5. Negative payload.outLen throws explicitly.
      mode = 'neg-len';
      await expect(
        executor.execute(
          makeContext(makeTask('wasm-kernel', { json: { x: 1 }, outLen: -4 }), {
            fetchAsset: async () => bytes,
          }).ctx,
        ),
      ).rejects.toThrow(/non-negative integer/);
    } finally {
      compileSpy.mockRestore();
      instSpy.mockRestore();
    }
  });

  it('rethrows abort in runMatmul even when WebGPU throws a non-AbortError, and validates mandelbrot/matmul bounds', async () => {
    const controller = new AbortController();
    const abortingGpu: GpuLike = {
      requestAdapter: vi.fn(async () => {
        controller.abort(new Error('cancelled'));
        throw new Error('GPU driver hiccup');
      }),
    };
    const gpuExec = new BuiltinDemoExecutor({ gpu: abortingGpu });
    const matmulTask = makeTask('builtin-demo', {
      demo: 'matmul',
      size: 4,
      useWebGpu: true,
    });
    await expect(
      gpuExec.execute(
        makeContext(matmulTask, {
          capabilities: { webgpu: true },
          signal: controller.signal,
        }).ctx,
      ),
    ).rejects.toThrow(/GPU driver hiccup/);

    const badSize = makeTask('builtin-demo', { demo: 'matmul', size: 10_000 });
    await expect(gpuExec.execute(makeContext(badSize).ctx)).rejects.toThrow(/maximum/);

    const hugeSieveEnd = makeTask('builtin-demo', {
      demo: 'prime-sieve',
      start: 2,
      end: 50_000_001
    });
    await expect(gpuExec.execute(makeContext(hugeSieveEnd).ctx)).rejects.toThrow(/maximum/);

    const hugeSieveChunk = makeTask('builtin-demo', {
      demo: 'prime-sieve',
      start: 2,
      end: 1000,
      chunkSize: 5_000_001
    });
    await expect(gpuExec.execute(makeContext(hugeSieveChunk).ctx)).rejects.toThrow(/maximum/);

    // Matmul resumed at startRow === size reports gflops = 0 instead of full-matrix FLOPs.
    const doneMatmul = makeTask('builtin-demo', { demo: 'matmul', size: 8, seed: 1 });
    const doneRes = (await gpuExec.execute(
      makeContext(doneMatmul, {
        checkpoint: {
          taskId: doneMatmul.id,
          jobId: doneMatmul.jobId,
          seq: 1,
          progress: 1,
          state: { nextRow: 8, partialChecksum: 'deadbeef' },
          savedAt: Date.now(),
          workerId: 'w-1'
        }
      }).ctx
    )) as MatmulResult;
    expect(doneRes.gflops).toBe(0);

    // WebGpuComputeExecutor rejects dispatchCount > maxComputeWorkgroupsPerDimension.
    const limitMock = createMockGpu(() => new Float32Array(0));
    limitMock.device.limits = { maxComputeWorkgroupsPerDimension: 4 };
    const limitExec = new WebGpuComputeExecutor({ gpu: limitMock.gpu });
    const tooManyGroups = makeTask('webgpu-compute', {
      wgsl: '@compute @workgroup_size(1) fn main() {}',
      input: [1],
      outputLength: 5,
      workgroupSize: 1
    });
    await expect(limitExec.execute(makeContext(tooManyGroups).ctx)).rejects.toThrow(
      /maxComputeWorkgroupsPerDimension/
    );

    // tryMatmulWebGpu checks shader compilation errors, device limits, and error scopes, falling back to CPU.
    const badShaderMatmulMock = createMockGpu(() => new Float32Array(16), {
      compilationErrors: [{ type: 'error', message: 'bad wgsl' }]
    });
    const badShaderMatmulRes = (await new BuiltinDemoExecutor({ gpu: badShaderMatmulMock.gpu }).execute(
      makeContext(makeTask('builtin-demo', { demo: 'matmul', size: 4, useWebGpu: true }), {
        capabilities: { webgpu: true }
      }).ctx
    )) as MatmulResult;
    expect(badShaderMatmulRes.backend).toBe('cpu');
    expect(badShaderMatmulMock.buffers).toHaveLength(0);

    const limitedMatmulMock = createMockGpu(() => new Float32Array(64));
    limitedMatmulMock.device.limits = { maxBufferSize: 16 };
    const limitedMatmulRes = (await new BuiltinDemoExecutor({ gpu: limitedMatmulMock.gpu }).execute(
      makeContext(makeTask('builtin-demo', { demo: 'matmul', size: 4, useWebGpu: true }), {
        capabilities: { webgpu: true }
      }).ctx
    )) as MatmulResult;
    expect(limitedMatmulRes.backend).toBe('cpu');
    expect(limitedMatmulMock.buffers).toHaveLength(0);

    const storageLimitedMock = createMockGpu(() => new Float32Array(64));
    storageLimitedMock.device.limits = { maxStorageBufferBindingSize: 16 };
    const storageLimitedRes = (await new BuiltinDemoExecutor({ gpu: storageLimitedMock.gpu }).execute(
      makeContext(makeTask('builtin-demo', { demo: 'matmul', size: 4, useWebGpu: true }), {
        capabilities: { webgpu: true }
      }).ctx
    )) as MatmulResult;
    expect(storageLimitedRes.backend).toBe('cpu');

    const wgLimitedMock = createMockGpu(() => new Float32Array(256));
    wgLimitedMock.device.limits = { maxComputeWorkgroupsPerDimension: 1 };
    const wgLimitedRes = (await new BuiltinDemoExecutor({ gpu: wgLimitedMock.gpu }).execute(
      makeContext(makeTask('builtin-demo', { demo: 'matmul', size: 16, useWebGpu: true }), {
        capabilities: { webgpu: true }
      }).ctx
    )) as MatmulResult;
    expect(wgLimitedRes.backend).toBe('cpu');

    const scopedMatmulMock = createMockGpu(() => new Float32Array(16));
    const matmulPush = vi.fn();
    const matmulPop = vi.fn().mockResolvedValueOnce({ message: 'bad dispatch' }).mockResolvedValueOnce(null);
    scopedMatmulMock.device.pushErrorScope = matmulPush;
    scopedMatmulMock.device.popErrorScope = matmulPop;
    const scopedMatmulRes = (await new BuiltinDemoExecutor({ gpu: scopedMatmulMock.gpu }).execute(
      makeContext(makeTask('builtin-demo', { demo: 'matmul', size: 4, useWebGpu: true }), {
        capabilities: { webgpu: true }
      }).ctx
    )) as MatmulResult;
    expect(scopedMatmulRes.backend).toBe('cpu');
    expect(matmulPush).toHaveBeenCalledWith('out-of-memory');
    expect(matmulPush).toHaveBeenCalledWith('validation');
    expect(matmulPop).toHaveBeenCalledTimes(2);

    const nonFiniteBounds = makeTask('builtin-demo', {
      demo: 'mandelbrot-tile',
      width: 8,
      height: 8,
      xMin: Number.NaN,
    });
    await expect(gpuExec.execute(makeContext(nonFiniteBounds).ctx)).rejects.toThrow(/finite/);

    const oversizedTile = makeTask('builtin-demo', {
      demo: 'mandelbrot-tile',
      width: 10_000,
      height: 8,
    });
    await expect(gpuExec.execute(makeContext(oversizedTile).ctx)).rejects.toThrow(/maximum/);

    // tryMatmulWebGpu falls back cleanly to CPU when adapter.requestDevice() returns null.
    const nullDeviceGpu: GpuLike = {
      requestAdapter: vi.fn(async () => ({
        requestDevice: vi.fn(async () => null as unknown as GpuDeviceLike),
      })),
    };
    const nullDeviceRes = (await new BuiltinDemoExecutor({ gpu: nullDeviceGpu }).execute(
      makeContext(makeTask('builtin-demo', { demo: 'matmul', size: 4, useWebGpu: true }), {
        capabilities: { webgpu: true },
      }).ctx,
    )) as MatmulResult;
    expect(nullDeviceRes.backend).toBe('cpu');
    expect(nullDeviceRes.size).toBe(4);
  });
});
