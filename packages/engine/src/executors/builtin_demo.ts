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

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashFloat32Matrix(data: Float32Array): string {
  const normalized = new Float32Array(data.length);
  for (let i = 0; i < data.length; i += 1) {
    const v = data[i]!;
    normalized[i] = v === 0 ? 0 : v;
  }
  return fnv1aHex(new Uint8Array(normalized.buffer));
}

function runPrimeSieve(
  payload: Record<string, unknown>,
  ctx: ExecutorContext,
): PrimeSieveResult {
  const rawStart = payload.start === undefined ? 2 : Number(payload.start);
  const rawEnd = payload.end === undefined ? 10000 : Number(payload.end);

  if (!Number.isInteger(rawStart) || !Number.isInteger(rawEnd)) {
    throw new Error('prime-sieve requires integer "start" and "end" values');
  }
  if (rawEnd < rawStart) {
    throw new Error('prime-sieve requires "end" >= "start"');
  }

  const start = Math.max(2, rawStart);
  const end = rawEnd;
  if (end < 2) {
    ctx.reportProgress(1, 'Completed (no primes below 2)');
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
  const segmentSize = 32768;
  const segmentCount = Math.max(1, Math.ceil(totalSpan / segmentSize));

  let count = 0;
  let hash = 0x811c9dc5;
  const primesSample: number[] = [];
  const sampleLimit = 20;

  for (let segIdx = 0; segIdx < segmentCount; segIdx += 1) {
    throwIfAborted(ctx.signal);

    const low = start + segIdx * segmentSize;
    const high = Math.min(end, low + segmentSize - 1);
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

    ctx.reportProgress(
      clampProgress((segIdx + 1) / segmentCount),
      `Sieved up to ${high}`,
    );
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
  if (!adapter) {
    return null;
  }
  const device: GpuDeviceLike = await adapter.requestDevice();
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
  let bufA: GpuBufferLike | undefined;
  let bufB: GpuBufferLike | undefined;
  let bufC: GpuBufferLike | undefined;
  let bufDims: GpuBufferLike | undefined;
  let bufRead: GpuBufferLike | undefined;

  try {
    throwIfAborted(ctx.signal);
    const shaderModule = device.createShaderModule({ code: MATMUL_WGSL });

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
    const groups = Math.max(1, Math.ceil(size / 8));
    pass.dispatchWorkgroups(groups, groups, 1);
    pass.end();
    encoder.copyBufferToBuffer(bufC, 0, bufRead, 0, byteSize);
    device.queue.submit([encoder.finish()]);

    if (typeof device.queue.onSubmittedWorkDone === 'function') {
      await device.queue.onSubmittedWorkDone();
    }

    await bufRead.mapAsync(READ, 0, byteSize);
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
    device.destroy?.();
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

  if (!Number.isInteger(size) || size <= 0) {
    throw new Error('matmul requires a positive integer "size"');
  }
  if (!Number.isFinite(seed)) {
    throw new Error('matmul requires a finite numeric "seed"');
  }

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

  if (wantWebGpu && ctx.capabilities.webgpu && gpu) {
    ctx.reportProgress(clampProgress(0.25), 'Running matmul on WebGPU');
    const startMs = nowMs();
    try {
      const gpuOut = await tryMatmulWebGpu(size, a, b, gpu, ctx);
      if (gpuOut && gpuOut.length === total) {
        const elapsedMs = Math.max(nowMs() - startMs, 0.001);
        const gflops = flops / (elapsedMs / 1000) / 1e9;
        ctx.reportProgress(1, 'WebGPU matmul completed');
        return {
          size,
          checksum: hashFloat32Matrix(gpuOut),
          gflops,
          backend: 'webgpu',
        };
      }
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        throw err;
      }
      // Fall through cleanly to CPU execution if WebGPU runtime fails.
    }
  }

  ctx.reportProgress(clampProgress(0.15), 'Running matmul on CPU');
  const c = new Float32Array(total);
  const startMs = nowMs();
  const reportEvery = Math.max(1, Math.floor(size / 20));

  for (let i = 0; i < size; i += 1) {
    throwIfAborted(ctx.signal);
    const iRow = i * size;
    for (let k = 0; k < size; k += 1) {
      const aVal = a[iRow + k]!;
      const kRow = k * size;
      for (let j = 0; j < size; j += 1) {
        c[iRow + j] = c[iRow + j]! + aVal * b[kRow + j]!;
      }
    }
    if ((i + 1) % reportEvery === 0 || i + 1 === size) {
      ctx.reportProgress(
        clampProgress(0.15 + 0.85 * ((i + 1) / size)),
        `Multiplied row ${i + 1}/${size}`,
      );
    }
  }

  const elapsedMs = Math.max(nowMs() - startMs, 0.001);
  const gflops = flops / (elapsedMs / 1000) / 1e9;

  return {
    size,
    checksum: hashFloat32Matrix(c),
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

function runMandelbrotTile(
  payload: Record<string, unknown>,
  ctx: ExecutorContext,
): MandelbrotTileResult {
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

  for (let py = 0; py < height; py += 1) {
    throwIfAborted(ctx.signal);
    const cy = yMin + (yOffset + py + 0.5) * dy;

    for (let px = 0; px < width; px += 1) {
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

    if ((py + 1) % reportEvery === 0 || py + 1 === height) {
      ctx.reportProgress(
        clampProgress((py + 1) / height),
        `Rendered tile (${tileX},${tileY}) row ${py + 1}/${height}`,
      );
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
