import { isBrowserPaintEnvironment, yieldToPaint } from '../paint_yield.js';
import {
  bytesToBase64,
  clampProgress,
  fnv1aHex,
  nowMs,
  throwIfAborted,
  type ExecutorContext,
  type TaskExecutor,
} from './types.js';
import {
  getNavigatorGpu,
  type GpuBufferLike,
  type GpuDeviceLike,
  type GpuLike,
} from './webgpu_compute.js';

export interface PrimeSieveResult {
  count: number;
  checksum: string;
  primesSample: number[];
}

export interface MatmulResult {
  size: number;
  checksum: string;
  gflops: number;
  backend: 'webgpu' | 'cpu';
}

export interface MandelbrotTileResult {
  tileX: number;
  tileY: number;
  width: number;
  height: number;
  checksum: string;
  histogram: number[];
  previewRgbaBase64: string;
}

export interface BuiltinDemoExecutorOptions {
  /** Optional injected GPU interface for matmul WebGPU execution tests. */
  gpu?: GpuLike | null;
}

const DEFAULT_MAP_READ = 0x0001;
const DEFAULT_COPY_SRC = 0x0004;
const DEFAULT_COPY_DST = 0x0008;
const DEFAULT_STORAGE = 0x0080;
const DEFAULT_UNIFORM = 0x0040;
const MAX_PRIME_SIEVE_END = 50_000_000;
const MAX_PRIME_SIEVE_CHUNK_SIZE = 5_000_000;
const MAX_MATMUL_SIZE = 1024;
const MAX_MANDELBROT_DIM = 4096;
const MAX_MANDELBROT_PIXELS = 4096 * 4096;
const MAX_MANDELBROT_ITER = 20_000;
const DEMO_YIELD_STRIDE = 16;
const DEMO_YIELD_INTERVAL_MS = 10;

async function yieldDemoLoop(signal: AbortSignal, lastYieldMs: number): Promise<number> {
  await yieldToPaint(signal);
  const elapsed = nowMs() - lastYieldMs;
  if (!isBrowserPaintEnvironment() && !signal.aborted && elapsed >= DEMO_YIELD_INTERVAL_MS) {
    await new Promise<void>((resolve) => {
      const timer = setTimeout(resolve, 0);
      if (typeof (timer as { unref?: () => void }).unref === 'function') {
        (timer as { unref: () => void }).unref();
      }
    });
    return nowMs();
  }
  return isBrowserPaintEnvironment() ? nowMs() : lastYieldMs;
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface PrimeSieveCheckpointState {
  nextStart: number;
  count: number;
  checksum: string;
  primesSample: number[];
}

interface MatmulCheckpointState {
  nextRow: number;
  partialChecksum: string;
}

function parseHexUint32(value: unknown): number | null {
  if (typeof value !== 'string' || !/^[0-9a-fA-F]{1,8}$/.test(value)) {
    return null;
  }
  const parsed = Number.parseInt(value, 16);
  if (!Number.isInteger(parsed) || parsed < 0 || parsed > 0xffffffff) {
    return null;
  }
  return parsed >>> 0;
}

function hashFloat32Matrix(data: Float32Array): string {
  const normalized = new Float32Array(data.length);
  for (let i = 0; i < data.length; i += 1) {
    const v = data[i]!;
    normalized[i] = v === 0 ? 0 : v;
  }
  return fnv1aHex(new Uint8Array(normalized.buffer));
}

function fnv1aUpdateBytes(hash: number, bytes: Uint8Array): number {
  let h = hash >>> 0;
  for (let i = 0; i < bytes.length; i += 1) {
    h ^= bytes[i]!;
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

function hashFloat32RowUpdate(hash: number, row: Float32Array): number {
  const normalized = new Float32Array(row.length);
  for (let i = 0; i < row.length; i += 1) {
    const v = row[i]!;
    normalized[i] = v === 0 ? 0 : v;
  }
  return fnv1aUpdateBytes(hash, new Uint8Array(normalized.buffer));
}

function parsePrimeSieveCheckpoint(
  rawState: unknown,
  minStart: number,
  maxEnd: number,
): PrimeSieveCheckpointState | null {
  if (!rawState || typeof rawState !== 'object') {
    return null;
  }
  const s = rawState as Record<string, unknown>;
  const nextStart = s.nextStart;
  const count = s.count;
  const checksum = parseHexUint32(s.checksum);
  const primesSample = s.primesSample;
  if (
    typeof nextStart !== 'number' ||
    !Number.isInteger(nextStart) ||
    nextStart < minStart ||
    nextStart > maxEnd + 1
  ) {
    return null;
  }
  if (typeof count !== 'number' || !Number.isInteger(count) || count < 0) {
    return null;
  }
  if (checksum === null) {
    return null;
  }
  if (!Array.isArray(primesSample) || !primesSample.every((p) => typeof p === 'number' && Number.isInteger(p))) {
    return null;
  }
  return {
    nextStart,
    count,
    checksum: checksum.toString(16).padStart(8, '0'),
    primesSample: primesSample.slice(0, 20),
  };
}

function parseMatmulCheckpoint(
  rawState: unknown,
  size: number,
): MatmulCheckpointState | null {
  if (!rawState || typeof rawState !== 'object') {
    return null;
  }
  const s = rawState as Record<string, unknown>;
  const nextRow = s.nextRow;
  const partialChecksum = parseHexUint32(s.partialChecksum);
  if (
    typeof nextRow !== 'number' ||
    !Number.isInteger(nextRow) ||
    nextRow < 0 ||
    nextRow > size
  ) {
    return null;
  }
  if (partialChecksum === null) {
    return null;
  }
  return {
    nextRow,
    partialChecksum: partialChecksum.toString(16).padStart(8, '0'),
  };
}

async function runPrimeSieve(
  payload: Record<string, unknown>,
  ctx: ExecutorContext,
): Promise<PrimeSieveResult> {
  const rawStart = payload.start === undefined ? 2 : Number(payload.start);
  const rawEnd = payload.end === undefined ? 10000 : Number(payload.end);
  const rawChunkSize = payload.chunkSize === undefined ? 50000 : Number(payload.chunkSize);

  if (!Number.isInteger(rawStart) || !Number.isInteger(rawEnd)) {
    throw new Error('prime-sieve requires integer "start" and "end" values');
  }
  if (rawEnd < rawStart) {
    throw new Error('prime-sieve requires "end" >= "start"');
  }
  if (rawEnd > MAX_PRIME_SIEVE_END) {
    throw new Error(
      `prime-sieve "end" (${rawEnd}) exceeds maximum (${MAX_PRIME_SIEVE_END})`,
    );
  }
  if (!Number.isInteger(rawChunkSize) || rawChunkSize <= 0) {
    throw new Error('prime-sieve requires a positive integer "chunkSize"');
  }
  if (rawChunkSize > MAX_PRIME_SIEVE_CHUNK_SIZE) {
    throw new Error(
      `prime-sieve "chunkSize" (${rawChunkSize}) exceeds maximum (${MAX_PRIME_SIEVE_CHUNK_SIZE})`,
    );
  }

  const start = Math.max(2, rawStart);
  const end = rawEnd;
  if (end < 2) {
    ctx.reportProgress(1, 'Completed (no primes below 2)');
    ctx.reportGoal?.({
      unitsDone: 0,
      unitsTotal: 0,
      unitLabel: 'numbers',
      stage: 'sieving',
      progress: 1,
      message: 'Completed (no primes below 2)',
    });
    return { count: 0, checksum: '811c9dc5', primesSample: [] };
  }

  const limit = Math.floor(Math.sqrt(end));
  const isBaseComposite = new Uint8Array(limit + 1);
  const basePrimes: number[] = [];

  for (let p = 2; p <= limit; p += 1) {
    if (isBaseComposite[p] === 0) {
      basePrimes.push(p);
      for (let multiple = p * p; multiple <= limit; multiple += p) {
        isBaseComposite[multiple] = 1;
      }
    }
  }

  const totalSpan = end - start + 1;
  const chunkSize = rawChunkSize;
  const sampleLimit = 20;

  let currentStart = start;
  let count = 0;
  let hash = 0x811c9dc5;
  let primesSample: number[] = [];

  const restored = parsePrimeSieveCheckpoint(ctx.checkpoint?.state, start, end);
  if (restored) {
    currentStart = restored.nextStart;
    count = restored.count;
    hash = Number.parseInt(restored.checksum, 16) >>> 0;
    primesSample = restored.primesSample.slice(0, sampleLimit);
  }

  if (currentStart > end) {
    const checksum = (hash >>> 0).toString(16).padStart(8, '0');
    ctx.reportProgress(1, `Resumed completed sieve at ${end}`);
    ctx.reportGoal?.({
      unitsDone: totalSpan,
      unitsTotal: totalSpan,
      unitLabel: 'numbers',
      stage: 'sieving',
      progress: 1,
      message: `Resumed completed sieve at ${end}`,
    });
    return { count, checksum, primesSample };
  }

  for (let low = currentStart; low <= end; low += chunkSize) {
    throwIfAborted(ctx.signal);

    const high = Math.min(end, low + chunkSize - 1);
    const len = high - low + 1;
    const composite = new Uint8Array(len);

    for (let i = 0; i < basePrimes.length; i += 1) {
      const p = basePrimes[i]!;
      let first = Math.floor((low + p - 1) / p) * p;
      if (first < p * p) {
        first = p * p;
      }
      for (let m = first; m <= high; m += p) {
        composite[m - low] = 1;
      }
    }

    for (let offset = 0; offset < len; offset += 1) {
      if (composite[offset] === 0) {
        const prime = low + offset;
        count += 1;
        // Mix all 4 bytes of the prime into an FNV-1a accumulator.
        hash ^= prime & 0xff;
        hash = Math.imul(hash, 0x01000193);
        hash ^= (prime >>> 8) & 0xff;
        hash = Math.imul(hash, 0x01000193);
        hash ^= (prime >>> 16) & 0xff;
        hash = Math.imul(hash, 0x01000193);
        hash ^= (prime >>> 24) & 0xff;
        hash = Math.imul(hash, 0x01000193);

        if (primesSample.length < sampleLimit) {
          primesSample.push(prime);
        }
      }
    }

    const nextStart = high + 1;
    const unitsDone = Math.min(totalSpan, nextStart - start);
    const progress = clampProgress(unitsDone / totalSpan);
    const checksum = (hash >>> 0).toString(16).padStart(8, '0');
    const message = `Sieved up to ${high}`;

    ctx.reportProgress(progress, message);
    ctx.reportGoal?.({
      unitsDone,
      unitsTotal: totalSpan,
      unitLabel: 'numbers',
      stage: 'sieving',
      progress,
      message,
    });
    if (ctx.saveCheckpoint) {
      await ctx.saveCheckpoint(
        {
          nextStart,
          count,
          checksum,
          primesSample: primesSample.slice(),
        } satisfies PrimeSieveCheckpointState,
        {
          progress,
          unitsDone,
          unitsTotal: totalSpan,
          stage: 'sieving',
          message,
        },
      );
    }
  }

  return {
    count,
    checksum: (hash >>> 0).toString(16).padStart(8, '0'),
    primesSample,
  };
}

const MATMUL_WGSL = /* wgsl */ `
struct Dims {
  size: u32,
};

@group(0) @binding(0) var<storage, read> matA: array<f32>;
@group(0) @binding(1) var<storage, read> matB: array<f32>;
@group(0) @binding(2) var<storage, read_write> matC: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dims;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = dims.size;
  let row = gid.y;
  let col = gid.x;
  if (row >= n || col >= n) {
    return;
  }
  var acc: f32 = 0.0;
  for (var k: u32 = 0u; k < n; k = k + 1u) {
    acc = acc + matA[row * n + k] * matB[k * n + col];
  }
  matC[row * n + col] = acc;
}
`;

async function tryMatmulWebGpu(
  size: number,
  a: Float32Array,
  b: Float32Array,
  gpu: GpuLike,
  ctx: ExecutorContext,
): Promise<Float32Array | null> {
  const adapter = await gpu.requestAdapter();
  throwIfAborted(ctx.signal);
  if (!adapter || typeof adapter.requestDevice !== 'function') {
    return null;
  }
  const device: GpuDeviceLike | null = await adapter.requestDevice();
  if (!device) {
    return null;
  }
  const g = globalThis as {
    GPUBufferUsage?: {
      COPY_SRC?: number;
      COPY_DST?: number;
      STORAGE?: number;
      MAP_READ?: number;
      UNIFORM?: number;
    };
    GPUMapMode?: { READ?: number };
  };
  const COPY_SRC = g.GPUBufferUsage?.COPY_SRC ?? DEFAULT_COPY_SRC;
  const COPY_DST = g.GPUBufferUsage?.COPY_DST ?? DEFAULT_COPY_DST;
  const STORAGE = g.GPUBufferUsage?.STORAGE ?? DEFAULT_STORAGE;
  const MAP_READ = g.GPUBufferUsage?.MAP_READ ?? DEFAULT_MAP_READ;
  const UNIFORM = g.GPUBufferUsage?.UNIFORM ?? DEFAULT_UNIFORM;
  const READ = g.GPUMapMode?.READ ?? DEFAULT_MAP_READ;

  const byteSize = Math.max(4, size * size * 4);
  const groups = Math.max(1, Math.ceil(size / 8));
  let bufA: GpuBufferLike | undefined;
  let bufB: GpuBufferLike | undefined;
  let bufC: GpuBufferLike | undefined;
  let bufDims: GpuBufferLike | undefined;
  let bufRead: GpuBufferLike | undefined;

  try {
    throwIfAborted(ctx.signal);

    const limits = device.limits;
    if (limits) {
      if (
        typeof limits.maxBufferSize === 'number' &&
        Number.isFinite(limits.maxBufferSize) &&
        byteSize > limits.maxBufferSize
      ) {
        return null;
      }
      if (
        typeof limits.maxStorageBufferBindingSize === 'number' &&
        Number.isFinite(limits.maxStorageBufferBindingSize) &&
        byteSize > limits.maxStorageBufferBindingSize
      ) {
        return null;
      }
      if (
        typeof limits.maxComputeWorkgroupsPerDimension === 'number' &&
        Number.isFinite(limits.maxComputeWorkgroupsPerDimension) &&
        groups > limits.maxComputeWorkgroupsPerDimension
      ) {
        return null;
      }
    }

    const hasErrorScope =
      typeof device.pushErrorScope === 'function' &&
      typeof device.popErrorScope === 'function';
    let pushedOom = false;
    let pushedValidation = false;
    let shaderCompilationFailed = false;
    let gpuValidationError: { message?: string } | null = null;
    let gpuOomError: { message?: string } | null = null;
    let scopePopFailed = false;
    let primaryErr: unknown;
    let hasPrimaryErr = false;

    if (hasErrorScope) {
      try {
        device.pushErrorScope!('out-of-memory');
        pushedOom = true;
      } catch {
        // Minimal WebGPU backends/mocks may not support 'out-of-memory' scope.
      }
      device.pushErrorScope!('validation');
      pushedValidation = true;
    }

    try {
      const shaderModule = device.createShaderModule({ code: MATMUL_WGSL });

      if (typeof shaderModule.getCompilationInfo === 'function') {
        const info = await shaderModule.getCompilationInfo();
        throwIfAborted(ctx.signal);
        if (info.messages.some((m) => m.type === 'error')) {
          shaderCompilationFailed = true;
        }
      }

      if (!shaderCompilationFailed) {
        bufA = device.createBuffer({ size: byteSize, usage: STORAGE | COPY_DST });
        bufB = device.createBuffer({ size: byteSize, usage: STORAGE | COPY_DST });
        bufC = device.createBuffer({ size: byteSize, usage: STORAGE | COPY_SRC });
        bufDims = device.createBuffer({ size: 16, usage: UNIFORM | COPY_DST });
        bufRead = device.createBuffer({ size: byteSize, usage: COPY_DST | MAP_READ });

        device.queue.writeBuffer(bufA, 0, a);
        device.queue.writeBuffer(bufB, 0, b);
        const dims = new Uint32Array([size, 0, 0, 0]);
        device.queue.writeBuffer(bufDims, 0, dims);

        const pipeline = device.createComputePipeline({
          layout: 'auto',
          compute: { module: shaderModule, entryPoint: 'main' },
        });
        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: bufA } },
            { binding: 1, resource: { buffer: bufB } },
            { binding: 2, resource: { buffer: bufC } },
            { binding: 3, resource: { buffer: bufDims } },
          ],
        });

        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(groups, groups, 1);
        pass.end();
        if (typeof encoder.copyBufferToBuffer !== 'function') {
          shaderCompilationFailed = true;
        } else {
          encoder.copyBufferToBuffer(bufC, 0, bufRead, 0, byteSize);
          device.queue.submit([encoder.finish()]);
        }
      }
    } catch (err) {
      primaryErr = err;
      hasPrimaryErr = true;
    } finally {
      if (pushedValidation) {
        try {
          gpuValidationError = await device.popErrorScope!();
        } catch {
          scopePopFailed = true;
        }
      }
      if (pushedOom) {
        try {
          gpuOomError = await device.popErrorScope!();
        } catch {
          scopePopFailed = true;
        }
      }
    }

    if (hasPrimaryErr) {
      throw primaryErr;
    }
    if (shaderCompilationFailed || gpuValidationError || gpuOomError || scopePopFailed) {
      return null;
    }
    throwIfAborted(ctx.signal);

    if (typeof device.queue.onSubmittedWorkDone === 'function') {
      await device.queue.onSubmittedWorkDone();
      throwIfAborted(ctx.signal);
    }

    if (
      typeof bufRead?.mapAsync !== 'function' ||
      typeof bufRead?.getMappedRange !== 'function' ||
      typeof bufRead?.unmap !== 'function'
    ) {
      return null;
    }
    await bufRead.mapAsync(READ, 0, byteSize);
    throwIfAborted(ctx.signal);
    const mapped = bufRead.getMappedRange(0, byteSize);
    const out = new Float32Array(mapped.slice(0));
    bufRead.unmap();
    return out;
  } finally {
    bufA?.destroy?.();
    bufB?.destroy?.();
    bufC?.destroy?.();
    bufDims?.destroy?.();
    bufRead?.destroy?.();
    device?.destroy?.();
  }
}

async function runMatmul(
  payload: Record<string, unknown>,
  ctx: ExecutorContext,
  injectedGpu: GpuLike | null | undefined,
): Promise<MatmulResult> {
  const size = payload.size === undefined ? 128 : Number(payload.size);
  const seed = payload.seed === undefined ? 1337 : Number(payload.seed);
  const wantWebGpu =
    payload.useWebGpu === true || payload.backend === 'webgpu';
  const checkpointRows =
    payload.checkpointRows === undefined ? null : Number(payload.checkpointRows);

  if (!Number.isInteger(size) || size <= 0) {
    throw new Error('matmul requires a positive integer "size"');
  }
  if (size > MAX_MATMUL_SIZE) {
    throw new Error(`matmul "size" (${size}) exceeds maximum (${MAX_MATMUL_SIZE})`);
  }
  if (!Number.isFinite(seed)) {
    throw new Error('matmul requires a finite numeric "seed"');
  }
  if (checkpointRows !== null && (!Number.isInteger(checkpointRows) || checkpointRows <= 0)) {
    throw new Error('matmul requires a positive integer "checkpointRows"');
  }

  const restored = parseMatmulCheckpoint(ctx.checkpoint?.state, size);
  const startRow = restored ? restored.nextRow : 0;
  let rollingHash = restored
    ? Number.parseInt(restored.partialChecksum, 16) >>> 0
    : 0x811c9dc5;

  ctx.reportProgress(clampProgress(0.05), `Generating ${size}x${size} matrices`);
  const rng = mulberry32(seed);
  const total = size * size;
  const a = new Float32Array(total);
  const b = new Float32Array(total);
  for (let i = 0; i < total; i += 1) {
    a[i] = rng() * 2 - 1;
    b[i] = rng() * 2 - 1;
  }
  throwIfAborted(ctx.signal);

  const flops = 2 * size * size * size;
  const gpu = injectedGpu !== undefined ? injectedGpu : getNavigatorGpu();

  if (wantWebGpu && startRow === 0 && ctx.capabilities.webgpu && gpu) {
    ctx.reportProgress(clampProgress(0.25), 'Running matmul on WebGPU');
    const startMs = nowMs();
    try {
      const gpuOut = await tryMatmulWebGpu(size, a, b, gpu, ctx);
      if (gpuOut && gpuOut.length === total) {
        const elapsedMs = Math.max(nowMs() - startMs, 0.001);
        const gflops = flops / (elapsedMs / 1000) / 1e9;
        ctx.reportProgress(1, 'WebGPU matmul completed');
        ctx.reportGoal?.({
          unitsDone: size,
          unitsTotal: size,
          unitLabel: 'rows',
          stage: 'matmul',
          progress: 1,
          message: 'WebGPU matmul completed',
        });
        return {
          size,
          checksum: hashFloat32Matrix(gpuOut),
          gflops,
          backend: 'webgpu',
        };
      }
    } catch (err) {
      if (ctx.signal.aborted || (err instanceof Error && err.name === 'AbortError')) {
        throw err;
      }
      // Fall through cleanly to CPU execution if WebGPU runtime fails.
    }
  }

  ctx.reportProgress(clampProgress(0.15), 'Running matmul on CPU');
  const rowOut = new Float32Array(size);
  const startMs = nowMs();
  let lastYieldMs = startMs;
  const reportEvery = Math.max(1, Math.floor(size / 20));

  for (let i = startRow; i < size; i += 1) {
    throwIfAborted(ctx.signal);
    const iRow = i * size;
    rowOut.fill(0);
    for (let k = 0; k < size; k += 1) {
      const aVal = a[iRow + k]!;
      const kRow = k * size;
      for (let j = 0; j < size; j += 1) {
        rowOut[j] = rowOut[j]! + aVal * b[kRow + j]!;
      }
    }
    rollingHash = hashFloat32RowUpdate(rollingHash, rowOut);

    const rowDone = i + 1;
    const progress = clampProgress(0.15 + 0.85 * (rowDone / size));
    const message = `Multiplied row ${rowDone}/${size}`;
    const shouldReport = rowDone % reportEvery === 0 || rowDone === size;
    const shouldCheckpoint =
      checkpointRows !== null &&
      (rowDone % checkpointRows === 0 || rowDone === size);

    if (shouldReport || shouldCheckpoint) {
      ctx.reportProgress(progress, message);
      ctx.reportGoal?.({
        unitsDone: rowDone,
        unitsTotal: size,
        unitLabel: 'rows',
        stage: 'matmul',
        progress: clampProgress(rowDone / size),
        message,
      });
    }

    if (shouldCheckpoint && ctx.saveCheckpoint) {
      await ctx.saveCheckpoint(
        {
          nextRow: rowDone,
          partialChecksum: (rollingHash >>> 0).toString(16).padStart(8, '0'),
        } satisfies MatmulCheckpointState,
        {
          progress: clampProgress(rowDone / size),
          unitsDone: rowDone,
          unitsTotal: size,
          stage: 'matmul',
          message,
        },
      );
    }

    if (
      rowDone < size &&
      ((rowDone - startRow) % DEMO_YIELD_STRIDE === 0 ||
        nowMs() - lastYieldMs >= DEMO_YIELD_INTERVAL_MS)
    ) {
      lastYieldMs = await yieldDemoLoop(ctx.signal, lastYieldMs);
      throwIfAborted(ctx.signal);
    }
  }

  const remainingRows = Math.max(0, size - startRow);
  const cpuFlops = 2 * remainingRows * size * size;
  const elapsedMs = Math.max(nowMs() - startMs, 0.001);
  const gflops = remainingRows === 0 ? 0 : cpuFlops / (elapsedMs / 1000) / 1e9;

  return {
    size,
    checksum: (rollingHash >>> 0).toString(16).padStart(8, '0'),
    gflops,
    backend: 'cpu',
  };
}

function colorForIteration(iter: number, maxIter: number): [number, number, number] {
  if (iter >= maxIter) {
    return [8, 10, 18];
  }
  const t = iter / maxIter;
  // Smooth cyclic RGB palette using phase-shifted cosines.
  const r = Math.round(255 * (0.5 + 0.5 * Math.cos(6.28318 * (t * 1.4 + 0.0))));
  const g = Math.round(255 * (0.5 + 0.5 * Math.cos(6.28318 * (t * 1.4 + 0.33))));
  const b = Math.round(255 * (0.5 + 0.5 * Math.cos(6.28318 * (t * 1.4 + 0.67))));
  return [r, g, b];
}

async function runMandelbrotTile(
  payload: Record<string, unknown>,
  ctx: ExecutorContext,
): Promise<MandelbrotTileResult> {
  const width = payload.width === undefined ? 64 : Number(payload.width);
  const height = payload.height === undefined ? 64 : Number(payload.height);
  const tileX = payload.tileX === undefined ? 0 : Number(payload.tileX);
  const tileY = payload.tileY === undefined ? 0 : Number(payload.tileY);
  const tilesX = payload.tilesX === undefined ? 1 : Number(payload.tilesX);
  const tilesY = payload.tilesY === undefined ? 1 : Number(payload.tilesY);
  const maxIter = payload.maxIter === undefined ? 128 : Number(payload.maxIter);

  const xMin = payload.xMin === undefined ? -2.2 : Number(payload.xMin);
  const xMax = payload.xMax === undefined ? 0.8 : Number(payload.xMax);
  const yMin = payload.yMin === undefined ? -1.25 : Number(payload.yMin);
  const yMax = payload.yMax === undefined ? 1.25 : Number(payload.yMax);

  if (
    !Number.isInteger(width) ||
    width <= 0 ||
    !Number.isInteger(height) ||
    height <= 0
  ) {
    throw new Error('mandelbrot-tile requires positive integer "width" and "height"');
  }
  if (
    width > MAX_MANDELBROT_DIM ||
    height > MAX_MANDELBROT_DIM ||
    width * height > MAX_MANDELBROT_PIXELS
  ) {
    throw new Error(
      `mandelbrot-tile dimensions (${width}x${height}) exceed maximum (${MAX_MANDELBROT_DIM}x${MAX_MANDELBROT_DIM})`,
    );
  }
  if (
    !Number.isInteger(tilesX) ||
    tilesX <= 0 ||
    !Number.isInteger(tilesY) ||
    tilesY <= 0
  ) {
    throw new Error('mandelbrot-tile requires positive integer "tilesX" and "tilesY"');
  }
  if (
    !Number.isInteger(tileX) ||
    tileX < 0 ||
    tileX >= tilesX ||
    !Number.isInteger(tileY) ||
    tileY < 0 ||
    tileY >= tilesY
  ) {
    throw new Error('mandelbrot-tile requires 0 <= tileX < tilesX and 0 <= tileY < tilesY');
  }
  if (!Number.isInteger(maxIter) || maxIter <= 0) {
    throw new Error('mandelbrot-tile requires a positive integer "maxIter"');
  }
  if (maxIter > MAX_MANDELBROT_ITER) {
    throw new Error(
      `mandelbrot-tile "maxIter" (${maxIter}) exceeds maximum (${MAX_MANDELBROT_ITER})`,
    );
  }
  if (
    !Number.isFinite(xMin) ||
    !Number.isFinite(xMax) ||
    !Number.isFinite(yMin) ||
    !Number.isFinite(yMax)
  ) {
    throw new Error('mandelbrot-tile requires finite numeric "xMin", "xMax", "yMin", and "yMax"');
  }

  const totalWidth = width * tilesX;
  const totalHeight = height * tilesY;
  const dx = (xMax - xMin) / totalWidth;
  const dy = (yMax - yMin) / totalHeight;
  const xOffset = tileX * width;
  const yOffset = tileY * height;

  const rgba = new Uint8Array(width * height * 4);
  const binCount = maxIter <= 1024 ? maxIter + 1 : 256;
  const histogram = new Array<number>(binCount).fill(0);
  const reportEvery = Math.max(1, Math.floor(height / 16));
  let lastYieldMs = nowMs();

  for (let py = 0; py < height; py += 1) {
    throwIfAborted(ctx.signal);
    const cy = yMin + (yOffset + py + 0.5) * dy;

    for (let px = 0; px < width; px += 1) {
      if ((px & 255) === 0 && ctx.signal.aborted) {
        throwIfAborted(ctx.signal);
      }
      const cx = xMin + (xOffset + px + 0.5) * dx;
      let zx = 0;
      let zy = 0;
      let iter = 0;

      while (zx * zx + zy * zy <= 4 && iter < maxIter) {
        const nextZx = zx * zx - zy * zy + cx;
        zy = 2 * zx * zy + cy;
        zx = nextZx;
        iter += 1;
      }

      const binIdx =
        binCount === maxIter + 1
          ? iter
          : Math.min(binCount - 1, Math.floor((iter / maxIter) * (binCount - 1)));
      histogram[binIdx] = (histogram[binIdx] ?? 0) + 1;

      const [r, g, b] = colorForIteration(iter, maxIter);
      const outIdx = (py * width + px) * 4;
      rgba[outIdx] = r;
      rgba[outIdx + 1] = g;
      rgba[outIdx + 2] = b;
      rgba[outIdx + 3] = 255;
    }

    const rowDone = py + 1;
    if (rowDone % reportEvery === 0 || rowDone === height) {
      const progress = clampProgress(rowDone / height);
      const message = `Rendered tile (${tileX},${tileY}) row ${rowDone}/${height}`;
      ctx.reportProgress(progress, message);
      ctx.reportGoal?.({
        unitsDone: rowDone,
        unitsTotal: height,
        unitLabel: 'scanlines',
        stage: 'render',
        progress,
        message,
      });
    }

    if (
      rowDone < height &&
      (rowDone % DEMO_YIELD_STRIDE === 0 ||
        nowMs() - lastYieldMs >= DEMO_YIELD_INTERVAL_MS)
    ) {
      lastYieldMs = await yieldDemoLoop(ctx.signal, lastYieldMs);
      throwIfAborted(ctx.signal);
    }
  }

  return {
    tileX,
    tileY,
    width,
    height,
    checksum: fnv1aHex(rgba),
    histogram,
    previewRgbaBase64: bytesToBase64(rgba),
  };
}

/**
 * Built-in verifiable demo workloads for immediately exercising a TabGrid cluster:
 * - `prime-sieve`: segmented Sieve of Eratosthenes
 * - `matmul`: dense Float32 matrix multiplication (WebGPU when requested and available, else CPU)
 * - `mandelbrot-tile`: visual Mandelbrot mosaic tile with RGBA preview & histogram
 */
export class BuiltinDemoExecutor implements TaskExecutor {
  readonly kind = 'builtin-demo' as const;
  private readonly gpu: GpuLike | null | undefined;

  constructor(options: BuiltinDemoExecutorOptions = {}) {
    this.gpu = options.gpu;
  }

  async execute(ctx: ExecutorContext): Promise<unknown> {
    throwIfAborted(ctx.signal);

    const payload = ctx.task.payload ?? {};
    const demo = payload.demo;

    switch (demo) {
      case 'prime-sieve':
        return runPrimeSieve(payload, ctx);
      case 'matmul':
        return runMatmul(payload, ctx, this.gpu);
      case 'mandelbrot-tile':
        return runMandelbrotTile(payload, ctx);
      default:
        throw new Error(
          `Unknown builtin-demo workload "${String(demo)}". Expected "prime-sieve", "matmul", or "mandelbrot-tile".`,
        );
    }
  }
}
