import type { DeviceCapabilities } from '@tabgrid/protocol';
import type {
  GpuAdapterInfoLike,
  GpuAdapterLike,
  GpuBufferLike,
  GpuCommandEncoderLike,
  GpuComputePassLike,
  GpuDeviceLike,
  GpuFeaturesLike,
  GpuLike,
  GpuLimitsLike,
  GpuQueueLike
} from './gpu_types.js';

export type {
  GpuAdapterInfoLike,
  GpuAdapterLike,
  GpuBufferLike,
  GpuCommandEncoderLike,
  GpuComputePassLike,
  GpuDeviceLike,
  GpuFeaturesLike,
  GpuLike,
  GpuLimitsLike,
  GpuQueueLike
};

interface NavigatorWithCapabilities {
  gpu?: GpuLike;
  ml?: {
    createContext(options?: { deviceType?: string }): Promise<unknown>;
  };
  hardwareConcurrency?: number;
  deviceMemory?: number;
  platform?: string;
  userAgent?: string;
  maxTouchPoints?: number;
  userAgentData?: {
    platform?: string;
  };
  storage?: {
    estimate?(): Promise<{ quota?: number; usage?: number }>;
    getDirectory?(): Promise<unknown>;
  };
  wakeLock?: unknown;
}

export const IOS_IPAD_MEMORY_CAP_GB = 1.0;
export const IOS_IPHONE_MEMORY_CAP_GB = 0.75;
export const IOS_MAX_ASSET_BYTES = 32 * 1024 * 1024;
export const CONSTRAINED_LINUX_MAX_ASSET_BYTES = 48 * 1024 * 1024;
export const LOW_GPU_GFLOPS_THRESHOLD = 100;

export interface ConstrainedBrowserContext {
  platform: string;
  userAgent?: string;
  gpuRenderer?: string;
  memoryGb?: number;
  webgpu?: boolean;
  gpuGflops?: number;
  benchmarkRan?: boolean;
}

/**
 * Returns true when a Linux browser exhibits constrained APU/memory signals
 * (SteamOS/Valve/Steam Deck UA or renderer, deviceMemory <= 4 GiB, or low WebGPU GFLOPS < 100).
 */
export function isConstrainedLinuxBrowser(ctx: ConstrainedBrowserContext): boolean {
  if (ctx.platform.trim().toLowerCase() !== 'linux') {
    return false;
  }
  const ua = (ctx.userAgent ?? '').toLowerCase();
  const renderer = (ctx.gpuRenderer ?? '').toLowerCase();
  if (
    /\bsteamos\b|steam\s*deck|\bvalve\b/.test(ua) ||
    /\bsteamos\b|steam\s*deck|\bvalve\b|vangogh|custom\s*gpu\s*0405/.test(renderer)
  ) {
    return true;
  }
  if (
    typeof ctx.memoryGb === 'number' &&
    Number.isFinite(ctx.memoryGb) &&
    ctx.memoryGb > 0 &&
    ctx.memoryGb <= 4
  ) {
    return true;
  }
  if (
    ctx.webgpu === true &&
    typeof ctx.gpuGflops === 'number' &&
    Number.isFinite(ctx.gpuGflops) &&
    ctx.gpuGflops < LOW_GPU_GFLOPS_THRESHOLD &&
    (ctx.benchmarkRan === true || ctx.gpuGflops > 0)
  ) {
    return true;
  }
  return false;
}

/**
 * Returns true when a browser worker runs in a memory- or GPU-constrained environment
 * (iOS/iPadOS Safari, constrained Linux / Steam Deck, or explicit maxAssetBytes cap).
 */
export function isConstrainedBrowser(
  caps: Pick<
    DeviceCapabilities,
    'platform' | 'gpuRenderer' | 'memoryGb' | 'webgpu' | 'gpuGflops' | 'maxAssetBytes'
  >
): boolean {
  if (caps.platform.trim().toLowerCase() === 'ios') {
    return true;
  }
  if (
    typeof caps.maxAssetBytes === 'number' &&
    Number.isFinite(caps.maxAssetBytes) &&
    caps.maxAssetBytes > 0
  ) {
    return true;
  }
  return isConstrainedLinuxBrowser({
    platform: caps.platform,
    gpuRenderer: caps.gpuRenderer,
    memoryGb: caps.memoryGb,
    webgpu: caps.webgpu,
    gpuGflops: caps.gpuGflops
  });
}

/**
 * Resolves the effective per-asset byte cap for a browser worker, or undefined when unbounded.
 */
export function resolveBrowserMaxAssetBytes(
  caps: Pick<
    DeviceCapabilities,
    'platform' | 'gpuRenderer' | 'memoryGb' | 'webgpu' | 'gpuGflops' | 'maxAssetBytes'
  >
): number | undefined {
  if (
    typeof caps.maxAssetBytes === 'number' &&
    Number.isFinite(caps.maxAssetBytes) &&
    caps.maxAssetBytes > 0
  ) {
    return Math.floor(caps.maxAssetBytes);
  }
  if (caps.platform.trim().toLowerCase() === 'ios') {
    return IOS_MAX_ASSET_BYTES;
  }
  if (
    isConstrainedLinuxBrowser({
      platform: caps.platform,
      gpuRenderer: caps.gpuRenderer,
      memoryGb: caps.memoryGb,
      webgpu: caps.webgpu,
      gpuGflops: caps.gpuGflops
    })
  ) {
    return CONSTRAINED_LINUX_MAX_ASSET_BYTES;
  }
  return undefined;
}

export interface BenchmarkCpuOptions {
  /** Target total duration budget in ms when `roundMs` is not explicitly set. */
  durationMs?: number;
  /** Number of warmup passes before timed trials (default: 2). */
  warmupRounds?: number;
  /** Target duration per warmup pass in ms (default: 30, ~60 ms total). */
  warmupMs?: number;
  /** Number of independent timed rounds (default: 7, must be >= 5 for robust median). */
  rounds?: number;
  /** Target duration per timed round in ms (default: 45). */
  roundMs?: number;
  /** Square matrix dimension M=N=K (multiple of 4) for Float32 GEMM (default: 64). */
  matrixSize?: number;
  /** Legacy inner unrolled FMA loop iterations per batch (overrides Float32 GEMM when set). */
  innerIters?: number;
  /** Fixed batches per timed round (skips warmup calibration when provided). */
  batchesPerRound?: number;
  /** Injectable high-resolution clock in ms (defaults to hrtime.bigint / performance.now). */
  nowMs?: () => number;
}

export interface BenchmarkGpuOptions {
  /** Number of warmup submits before timed trials (default: 2). */
  warmupDispatches?: number;
  /** Number of timed submits (default: 5). */
  timedDispatches?: number;
  /** Square GEMM dimension M=N=K (multiple of 32, default: 512, clamped to buffer limits). */
  matrixSize?: number;
  /** Initial GEMM dispatches per submit (default: 1). */
  initialDispatches?: number;
  /** Maximum GEMM dispatches per submit when auto-scaling fast GPUs (default: 128). */
  maxDispatchesPerSubmit?: number;
  /** Deprecated alias kept for option compatibility (unused by GEMM kernel). */
  initialWorkgroups?: number;
  /** Deprecated alias kept for option compatibility (unused by GEMM kernel). */
  maxWorkgroups?: number;
  /** Minimum warmup submit duration in ms before scaling up dispatches (default: 4). */
  minWarmupMs?: number;
  /** Minimum valid submit duration in ms to guard against timer clamping (default: 0.5). */
  minTrialMs?: number;
  /** Injectable high-resolution clock in ms (defaults to hrtime.bigint / performance.now). */
  nowMs?: () => number;
}

export interface ProbeCapabilitiesOptions {
  tags?: string[];
  runBenchmark?: boolean;
  benchmarkMs?: number;
}

/**
 * Minimal valid WebAssembly module exercising a 128-bit SIMD instruction
 * (`v128.const`). Returns true in `WebAssembly.validate` iff SIMD is supported.
 */
export const WASM_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, // \0asm
  0x01, 0x00, 0x00, 0x00, // version 1
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, // type: () -> v128
  0x03, 0x02, 0x01, 0x00, // func 0 -> type 0
  0x0a, 0x16, 0x01, 0x14, 0x00, // code section: 1 body, 20 bytes, 0 locals
  0xfd, 0x0c, // v128.const
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x0b // end
]);

// Prevent JIT dead-code elimination of the CPU benchmark accumulator.
let cpuBenchmarkSink = 0;

const nodeHrtimeBigint: (() => bigint) | null = (() => {
  const proc = (globalThis as { process?: { hrtime?: { bigint?: () => bigint } } }).process;
  return typeof proc?.hrtime?.bigint === 'function' ? () => proc.hrtime!.bigint!() : null;
})();

// Capture a process-local hrtime origin so nanosecond deltas stay within safe
// IEEE-754 integer precision even on long-uptime hosts.
const hrtimeOriginNs: bigint | null = nodeHrtimeBigint ? nodeHrtimeBigint() : null;

function highResNowMs(): number {
  if (nodeHrtimeBigint && hrtimeOriginNs !== null) {
    return Number(nodeHrtimeBigint() - hrtimeOriginNs) / 1e6;
  }
  if (typeof globalThis.performance?.now === 'function') {
    return globalThis.performance.now();
  }
  return Date.now();
}

function round2(value: number): number {
  if (!Number.isFinite(value) || value <= 0) {
    return 0;
  }
  return Math.round(value * 100) / 100;
}

/**
 * Computes the interquartile / trimmed median of positive finite samples.
 * Discards top and bottom outlier trials (25% from each tail when n >= 4, or
 * min/max when n === 3) and returns the median of the remaining middle trials.
 */
export function computeRobustMedian(samples: readonly number[]): number {
  const valid = samples.filter((v) => Number.isFinite(v) && v > 0);
  if (valid.length === 0) {
    return 0;
  }
  valid.sort((a, b) => a - b);
  const n = valid.length;
  if (n === 1) {
    return valid[0]!;
  }
  if (n === 2) {
    return (valid[0]! + valid[1]!) / 2;
  }
  const trim = n >= 4 ? Math.max(1, Math.floor(n / 4)) : 1;
  const core = valid.slice(trim, n - trim);
  const mid = Math.floor(core.length / 2);
  if (core.length % 2 === 1) {
    return core[mid]!;
  }
  return (core[mid - 1]! + core[mid]!) / 2;
}

export function detectWasmSimd(): boolean {
  try {
    return typeof WebAssembly?.validate === 'function' && WebAssembly.validate(WASM_SIMD_PROBE);
  } catch {
    return false;
  }
}

function detectIosDeviceKind(
  nav: NavigatorWithCapabilities | undefined
): 'iphone' | 'ipad' | null {
  if (!nav) {
    return null;
  }
  const rawPlatform = (nav.userAgentData?.platform || nav.platform || '').toLowerCase();
  const ua = (nav.userAgent || '').toLowerCase();

  if (
    rawPlatform.includes('iphone') ||
    rawPlatform.includes('ipod') ||
    /iphone|ipod/.test(ua)
  ) {
    return 'iphone';
  }
  if (
    rawPlatform.includes('ipad') ||
    rawPlatform.includes('ios') ||
    /ipad/.test(ua) ||
    ((rawPlatform.includes('mac') || ua.includes('macintosh')) &&
      typeof nav.maxTouchPoints === 'number' &&
      nav.maxTouchPoints > 1)
  ) {
    return 'ipad';
  }
  return null;
}

function detectPlatform(nav: NavigatorWithCapabilities | undefined): string {
  if (!nav) {
    return 'unknown';
  }
  if (detectIosDeviceKind(nav) !== null) {
    return 'ios';
  }
  const rawPlatform = (nav.userAgentData?.platform || nav.platform || '').toLowerCase();
  const ua = (nav.userAgent || '').toLowerCase();
  const combined = `${rawPlatform} ${ua}`;

  if (combined.includes('android')) {
    return 'android';
  }
  if (rawPlatform.includes('win') || ua.includes('windows')) {
    return 'windows';
  }
  if (rawPlatform.includes('mac') || ua.includes('mac os') || ua.includes('macintosh')) {
    return 'macos';
  }
  if (rawPlatform.includes('linux') || ua.includes('linux')) {
    return 'linux';
  }
  return 'unknown';
}

function formatPlatformLabel(platform: string): string {
  switch (platform.toLowerCase()) {
    case 'macos':
      return 'macOS';
    case 'ios':
      return 'iOS';
    case 'windows':
      return 'Windows';
    case 'linux':
      return 'Linux';
    case 'android':
      return 'Android';
    default:
      return platform ? platform.charAt(0).toUpperCase() + platform.slice(1) : 'Unknown';
  }
}

function formatBytes(bytes: number): string {
  const gib = 1024 ** 3;
  const mib = 1024 ** 2;
  if (bytes >= gib) {
    return `${(bytes / gib).toFixed(1)} GB`;
  }
  if (bytes >= mib) {
    return `${(bytes / mib).toFixed(0)} MB`;
  }
  return `${Math.max(0, Math.round(bytes / 1024))} KB`;
}

/**
 * Executes a fixed number of batches of an unrolled 2x4 register-blocked
 * Float32 GEMM (`C = A * B` of size `dim x dim`), executing exact
 * `2 * dim^3` FLOPs per matrix multiply with zero clock reads inside the kernel.
 */
function runCpuGemmBatch(
  batches: number,
  dim: number,
  a: Float32Array,
  b: Float32Array,
  c: Float32Array
): number {
  let acc = 0;
  for (let batch = 0; batch < batches; batch++) {
    for (let i = 0; i < dim; i += 2) {
      const r0 = i * dim;
      const r1 = r0 + dim;
      for (let j = 0; j < dim; j += 4) {
        let c00 = 0;
        let c01 = 0;
        let c02 = 0;
        let c03 = 0;
        let c10 = 0;
        let c11 = 0;
        let c12 = 0;
        let c13 = 0;
        for (let k = 0; k < dim; k++) {
          const a0 = a[r0 + k]!;
          const a1 = a[r1 + k]!;
          const bk = k * dim + j;
          const b0 = b[bk]!;
          const b1 = b[bk + 1]!;
          const b2 = b[bk + 2]!;
          const b3 = b[bk + 3]!;
          c00 += a0 * b0;
          c01 += a0 * b1;
          c02 += a0 * b2;
          c03 += a0 * b3;
          c10 += a1 * b0;
          c11 += a1 * b1;
          c12 += a1 * b2;
          c13 += a1 * b3;
        }
        c[r0 + j] = c00;
        c[r0 + j + 1] = c01;
        c[r0 + j + 2] = c02;
        c[r0 + j + 3] = c03;
        c[r1 + j] = c10;
        c[r1 + j + 1] = c11;
        c[r1 + j + 2] = c12;
        c[r1 + j + 3] = c13;
      }
    }
    acc += c[0]! + c[dim * dim - 1]!;
  }
  return acc;
}

/**
 * Executes a fixed number of batches of an 8-way unrolled Float64 FMA loop
 * when legacy `innerIters` is explicitly requested.
 * Each inner step executes 8 accumulators * 2 FMAs * 2 FLOPs = 32 FLOPs.
 */
function runCpuFmaBatch(batches: number, innerIters: number): number {
  let a0 = 1.0001 + (batches & 7) * 1e-6;
  let a1 = 1.0002;
  let a2 = 1.0003;
  let a3 = 1.0004;
  let a4 = 1.0005;
  let a5 = 1.0006;
  let a6 = 1.0007;
  let a7 = 1.0008;
  const m = 0.9999997;
  const c = 0.0000003;

  for (let b = 0; b < batches; b++) {
    for (let i = 0; i < innerIters; i++) {
      a0 = a0 * m + c;
      a1 = a1 * m + c;
      a2 = a2 * m + c;
      a3 = a3 * m + c;
      a4 = a4 * m + c;
      a5 = a5 * m + c;
      a6 = a6 * m + c;
      a7 = a7 * m + c;
      a0 = a0 * m + c;
      a1 = a1 * m + c;
      a2 = a2 * m + c;
      a3 = a3 * m + c;
      a4 = a4 * m + c;
      a5 = a5 * m + c;
      a6 = a6 * m + c;
      a7 = a7 * m + c;
    }
  }

  return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

/**
 * Multi-trial Float32 GEMM micro-benchmark computing repeatable CPU throughput
 * in GFLOPS:
 *  - Warmup phase (default: 2 passes, ~60 ms total) to trigger JIT tier-up
 *    (TurboFan / JSC FTL), ramp CPU boost clocks, and calibrate batch size.
 *  - Timed phase (default: 7 independent fixed-batch rounds, ~45 ms each).
 *  - Exact `2 * M * N * K` FLOP accounting and robust median (`computeRobustMedian`)
 *    discarding transient load/GC outlier trials.
 */
export function benchmarkCpuGflops(
  optionsOrDurationMs: number | BenchmarkCpuOptions = {}
): number {
  let opts: BenchmarkCpuOptions;
  if (typeof optionsOrDurationMs === 'number') {
    if (!Number.isFinite(optionsOrDurationMs) || optionsOrDurationMs <= 0) {
      return 0;
    }
    opts = { durationMs: optionsOrDurationMs };
  } else {
    opts = optionsOrDurationMs ?? {};
    if (opts.durationMs !== undefined && (!Number.isFinite(opts.durationMs) || opts.durationMs <= 0)) {
      return 0;
    }
  }

  const clock = opts.nowMs ?? highResNowMs;
  const warmupRounds =
    opts.warmupRounds !== undefined ? Math.max(0, Math.floor(opts.warmupRounds)) : 2;
  const rounds = opts.rounds !== undefined ? Math.max(0, Math.floor(opts.rounds)) : 7;
  if (rounds <= 0) {
    return 0;
  }

  const useLegacyFma =
    opts.innerIters !== undefined && Number.isFinite(opts.innerIters) && opts.innerIters > 0;
  const innerIters = useLegacyFma ? Math.floor(opts.innerIters!) : 0;

  const rawDim =
    opts.matrixSize !== undefined && Number.isFinite(opts.matrixSize) && opts.matrixSize >= 4
      ? Math.floor(opts.matrixSize)
      : 64;
  const dim = Math.max(4, Math.floor(rawDim / 4) * 4);

  let matA: Float32Array | null = null;
  let matB: Float32Array | null = null;
  let matC: Float32Array | null = null;
  if (!useLegacyFma) {
    const len = dim * dim;
    matA = new Float32Array(len);
    matB = new Float32Array(len);
    matC = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      matA[i] = Math.fround(1.0 + (i & 7) * 0.001);
      matB[i] = Math.fround(0.999 - (i & 7) * 0.001);
    }
  }

  const runBatch = (batches: number): number =>
    useLegacyFma
      ? runCpuFmaBatch(batches, innerIters)
      : runCpuGemmBatch(batches, dim, matA!, matB!, matC!);

  // When a caller passes an explicit durationMs budget (e.g. fast tests passing 10 ms),
  // scale warmup and per-round targets proportionally while preserving multi-trial median.
  const warmupMs =
    opts.warmupMs !== undefined
      ? Math.max(0.5, opts.warmupMs)
      : opts.durationMs !== undefined
        ? Math.max(1, opts.durationMs * 0.15)
        : 30;
  const roundMs =
    opts.roundMs !== undefined
      ? Math.max(0.5, opts.roundMs)
      : opts.durationMs !== undefined
        ? Math.max(1, opts.durationMs * 0.1)
        : 45;

  const flopsPerBatch = useLegacyFma ? innerIters * 32 : 2 * dim * dim * dim;
  let sink = 0;

  // Phase 1: Warmup passes (JIT tier-up + CPU clock ramp + batch-rate calibration).
  // Keep peak steady-state rate so an initial cold-JIT warmup pass never under-sizes rounds.
  let calibratedBatchesPerMs = 0;
  const minWarmupBatches = useLegacyFma || opts.durationMs !== undefined ? 1 : 8;
  for (let w = 0; w < warmupRounds; w++) {
    const wStart = clock();
    let wBatches = 0;
    do {
      sink += runBatch(1);
      wBatches++;
    } while (wBatches < minWarmupBatches || clock() - wStart < warmupMs);
    const wElapsed = clock() - wStart;
    if (wElapsed > 0) {
      calibratedBatchesPerMs = Math.max(calibratedBatchesPerMs, wBatches / wElapsed);
    }
  }

  const batchesPerRound =
    opts.batchesPerRound !== undefined && Number.isFinite(opts.batchesPerRound) && opts.batchesPerRound > 0
      ? Math.floor(opts.batchesPerRound)
      : Math.max(1, Math.round(calibratedBatchesPerMs * roundMs));

  const flopsPerRound = batchesPerRound * flopsPerBatch;

  // Phase 2: Independent fixed-batch timed rounds (default: 7).
  const trialGflops: number[] = [];
  for (let r = 0; r < rounds; r++) {
    const t0 = clock();
    sink += runBatch(batchesPerRound);
    const dt = clock() - t0;
    if (Number.isFinite(dt) && dt > 0) {
      trialGflops.push(flopsPerRound / ((dt / 1000) * 1e9));
    }
  }

  cpuBenchmarkSink = sink;
  if (!Number.isFinite(cpuBenchmarkSink)) {
    cpuBenchmarkSink = 0;
  }
  return round2(computeRobustMedian(trialGflops));
}

const GPU_GEMM_BENCH_WGSL = /* wgsl */ `
struct GemmParams {
  dim: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: GemmParams;
@group(0) @binding(1) var<storage, read> matA: array<f32>;
@group(0) @binding(2) var<storage, read> matB: array<f32>;
@group(0) @binding(3) var<storage, read_write> matC: array<f32>;

const TILE_DIM: u32 = 32u;
const TILE_K: u32 = 16u;

var<workgroup> tileA: array<f32, 512>;
var<workgroup> tileB: array<f32, 512>;

@compute @workgroup_size(8, 8, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let dim = params.dim;
  let lx = lid.x;
  let ly = lid.y;
  let tid = ly * 8u + lx;
  let baseRow = wid.y * TILE_DIM + ly * 4u;
  let baseCol = wid.x * TILE_DIM + lx * 4u;

  var c00: f32 = 0.0; var c01: f32 = 0.0; var c02: f32 = 0.0; var c03: f32 = 0.0;
  var c10: f32 = 0.0; var c11: f32 = 0.0; var c12: f32 = 0.0; var c13: f32 = 0.0;
  var c20: f32 = 0.0; var c21: f32 = 0.0; var c22: f32 = 0.0; var c23: f32 = 0.0;
  var c30: f32 = 0.0; var c31: f32 = 0.0; var c32: f32 = 0.0; var c33: f32 = 0.0;

  for (var kt: u32 = 0u; kt < dim; kt = kt + TILE_K) {
    for (var step: u32 = 0u; step < 8u; step = step + 1u) {
      let idx = tid + step * 64u;
      let aRow = idx / TILE_K;
      let aCol = idx % TILE_K;
      tileA[idx] = matA[(wid.y * TILE_DIM + aRow) * dim + (kt + aCol)];

      let bRow = idx / TILE_DIM;
      let bCol = idx % TILE_DIM;
      tileB[idx] = matB[(kt + bRow) * dim + (wid.x * TILE_DIM + bCol)];
    }

    workgroupBarrier();

    for (var k: u32 = 0u; k < TILE_K; k = k + 1u) {
      let aOff = (ly * 4u) * TILE_K + k;
      let a0 = tileA[aOff];
      let a1 = tileA[aOff + TILE_K];
      let a2 = tileA[aOff + 2u * TILE_K];
      let a3 = tileA[aOff + 3u * TILE_K];

      let bOff = k * TILE_DIM + (lx * 4u);
      let b0 = tileB[bOff];
      let b1 = tileB[bOff + 1u];
      let b2 = tileB[bOff + 2u];
      let b3 = tileB[bOff + 3u];

      c00 = fma(a0, b0, c00); c01 = fma(a0, b1, c01); c02 = fma(a0, b2, c02); c03 = fma(a0, b3, c03);
      c10 = fma(a1, b0, c10); c11 = fma(a1, b1, c11); c12 = fma(a1, b2, c12); c13 = fma(a1, b3, c13);
      c20 = fma(a2, b0, c20); c21 = fma(a2, b1, c21); c22 = fma(a2, b2, c22); c23 = fma(a2, b3, c23);
      c30 = fma(a3, b0, c30); c31 = fma(a3, b1, c31); c32 = fma(a3, b2, c32); c33 = fma(a3, b3, c33);
    }

    workgroupBarrier();
  }

  let r0 = baseRow * dim + baseCol;
  let r1 = r0 + dim;
  let r2 = r1 + dim;
  let r3 = r2 + dim;
  matC[r0] = c00; matC[r0 + 1u] = c01; matC[r0 + 2u] = c02; matC[r0 + 3u] = c03;
  matC[r1] = c10; matC[r1 + 1u] = c11; matC[r1 + 2u] = c12; matC[r1 + 3u] = c13;
  matC[r2] = c20; matC[r2 + 1u] = c21; matC[r2 + 2u] = c22; matC[r2 + 3u] = c23;
  matC[r3] = c30; matC[r3 + 1u] = c31; matC[r3 + 2u] = c32; matC[r3 + 3u] = c33;
}
`;

/**
 * Runs a shared-memory tiled, 4x4 register-blocked FP32 GEMM WGSL compute shader
 * (`2 * M * N * K` FLOPs per dispatch), awaits `queue.onSubmittedWorkDone()`, and
 * returns measured GFLOPS:
 *  - 2 warmup submits to compile the pipeline, stabilize GPU boost clocks, and
 *    auto-scale dispatches per submit if a single pass completes in < 4 ms.
 *  - 5 timed submits with `onSubmittedWorkDone()` strictly inside the timer,
 *    guarding against sub-0.5 ms timer clamping and taking the robust median.
 * Cleans up all GPU buffers and device handles in `finally` with zero leaks.
 * Returns 0 if WebGPU device creation or execution is unavailable or fails.
 */
export async function benchmarkGpuGflops(
  adapter: GpuAdapterLike | null | undefined,
  optionsOrDurationMs: number | BenchmarkGpuOptions = {}
): Promise<number> {
  if (!adapter || typeof adapter.requestDevice !== 'function') {
    return 0;
  }

  let opts: BenchmarkGpuOptions;
  if (typeof optionsOrDurationMs === 'number') {
    if (!Number.isFinite(optionsOrDurationMs) || optionsOrDurationMs <= 0) {
      return 0;
    }
    opts = {};
  } else {
    opts = optionsOrDurationMs ?? {};
  }

  const clock = opts.nowMs ?? highResNowMs;
  const warmupDispatches =
    opts.warmupDispatches !== undefined ? Math.max(0, Math.floor(opts.warmupDispatches)) : 2;
  const timedDispatches =
    opts.timedDispatches !== undefined ? Math.max(0, Math.floor(opts.timedDispatches)) : 5;
  if (timedDispatches <= 0) {
    return 0;
  }

  const tileSize = 32;
  const requestedDim =
    opts.matrixSize !== undefined && Number.isFinite(opts.matrixSize) && opts.matrixSize >= tileSize
      ? Math.floor(opts.matrixSize / tileSize) * tileSize
      : 512;
  const initialDispatches =
    opts.initialDispatches !== undefined && Number.isFinite(opts.initialDispatches) && opts.initialDispatches > 0
      ? Math.floor(opts.initialDispatches)
      : 1;
  const maxDispatchesPerSubmit =
    opts.maxDispatchesPerSubmit !== undefined &&
    Number.isFinite(opts.maxDispatchesPerSubmit) &&
    opts.maxDispatchesPerSubmit >= initialDispatches
      ? Math.floor(opts.maxDispatchesPerSubmit)
      : 128;
  const minWarmupMs =
    opts.minWarmupMs !== undefined && Number.isFinite(opts.minWarmupMs) && opts.minWarmupMs >= 0
      ? opts.minWarmupMs
      : 4;
  const minTrialMs =
    opts.minTrialMs !== undefined && Number.isFinite(opts.minTrialMs) && opts.minTrialMs > 0
      ? opts.minTrialMs
      : 0.5;

  const limitCandidates = [
    adapter.limits?.maxBufferSize,
    adapter.limits?.maxStorageBufferBindingSize
  ].filter((v): v is number => typeof v === 'number' && Number.isFinite(v) && v > 0);
  const maxAllowedBufferBytes =
    limitCandidates.length > 0 ? Math.min(...limitCandidates) : Number.POSITIVE_INFINITY;
  if (maxAllowedBufferBytes < tileSize * tileSize * 4) {
    return 0;
  }

  let dim = requestedDim;
  while (dim > tileSize && dim * dim * 4 > maxAllowedBufferBytes) {
    dim -= tileSize;
  }
  dim = Math.max(tileSize, Math.floor(dim / tileSize) * tileSize);
  const workgroupsXY = Math.max(1, dim / tileSize);
  const maxWorkgroupsPerDim = adapter.limits?.maxComputeWorkgroupsPerDimension;
  if (
    typeof maxWorkgroupsPerDim === 'number' &&
    Number.isFinite(maxWorkgroupsPerDim) &&
    maxWorkgroupsPerDim > 0 &&
    workgroupsXY > maxWorkgroupsPerDim
  ) {
    dim = Math.max(tileSize, Math.floor(maxWorkgroupsPerDim) * tileSize);
  }
  const finalWorkgroupsXY = Math.max(1, dim / tileSize);
  const matrixElemCount = dim * dim;
  const matrixByteSize = matrixElemCount * 4;

  let device: GpuDeviceLike | null = null;
  let paramBuf: GpuBufferLike | null = null;
  let bufA: GpuBufferLike | null = null;
  let bufB: GpuBufferLike | null = null;
  let bufC: GpuBufferLike | null = null;

  try {
    device = await adapter.requestDevice();
    if (!device || !device.queue || typeof device.queue.onSubmittedWorkDone !== 'function') {
      return 0;
    }

    const usageFlags = (globalThis as { GPUBufferUsage?: Record<string, number> }).GPUBufferUsage;
    const UNIFORM = usageFlags?.UNIFORM ?? 0x40;
    const STORAGE = usageFlags?.STORAGE ?? 0x80;
    const COPY_DST = usageFlags?.COPY_DST ?? 0x08;

    const hasErrorScope =
      typeof device.pushErrorScope === 'function' &&
      typeof device.popErrorScope === 'function';
    let scopePushed = false;
    let validationErr: { message?: string } | null = null;
    const trialGflops: number[] = [];

    if (hasErrorScope) {
      device.pushErrorScope!('validation');
      scopePushed = true;
    }

    try {
      const shaderModule = device.createShaderModule({ code: GPU_GEMM_BENCH_WGSL });
      if (typeof shaderModule.getCompilationInfo === 'function') {
        const info = await shaderModule.getCompilationInfo();
        if (info.messages.some((m) => m.type === 'error')) {
          return 0;
        }
      }

      const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: shaderModule, entryPoint: 'main' }
      });

      paramBuf = device.createBuffer({
        size: 16,
        usage: UNIFORM | COPY_DST
      });
      bufA = device.createBuffer({
        size: matrixByteSize,
        usage: STORAGE | COPY_DST
      });
      bufB = device.createBuffer({
        size: matrixByteSize,
        usage: STORAGE | COPY_DST
      });
      bufC = device.createBuffer({
        size: matrixByteSize,
        usage: STORAGE
      });

      const hostA = new Float32Array(matrixElemCount);
      const hostB = new Float32Array(matrixElemCount);
      for (let i = 0; i < matrixElemCount; i++) {
        hostA[i] = Math.fround(1.0 + (i & 7) * 0.001);
        hostB[i] = Math.fround(0.999 - (i & 7) * 0.001);
      }

      device.queue.writeBuffer(paramBuf, 0, new Uint32Array([dim, 0, 0, 0]));
      device.queue.writeBuffer(bufA, 0, hostA);
      device.queue.writeBuffer(bufB, 0, hostB);

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramBuf } },
          { binding: 1, resource: { buffer: bufA } },
          { binding: 2, resource: { buffer: bufB } },
          { binding: 3, resource: { buffer: bufC } }
        ]
      });

      const runSubmit = async (dispatches: number): Promise<number> => {
        const t0 = clock();
        const encoder = device!.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        for (let d = 0; d < dispatches; d++) {
          pass.dispatchWorkgroups(finalWorkgroupsXY, finalWorkgroupsXY, 1);
        }
        pass.end();
        device!.queue.submit([encoder.finish()]);
        await device!.queue.onSubmittedWorkDone!();
        return clock() - t0;
      };

      let dispatchesPerSubmit = initialDispatches;

      // Phase 1: Warmup submits with adaptive dispatch scaling for fast GPUs.
      for (let w = 0; w < warmupDispatches; w++) {
        const dt = await runSubmit(dispatchesPerSubmit);
        if (dt < minWarmupMs && dispatchesPerSubmit < maxDispatchesPerSubmit) {
          const targetMs = Math.max(minWarmupMs * 2, 8);
          const scale =
            dt <= 0.1 ? 8 : Math.max(2, Math.ceil(targetMs / Math.max(dt, 0.25)));
          dispatchesPerSubmit = Math.min(maxDispatchesPerSubmit, dispatchesPerSubmit * scale);
        }
      }

      // Phase 2: Timed submits. Exact GEMM FLOPs = 2 * M * N * K per dispatch.
      const flopsPerSubmit = dispatchesPerSubmit * 2 * dim * dim * dim;
      for (let i = 0; i < timedDispatches; i++) {
        const dt = await runSubmit(dispatchesPerSubmit);
        if (Number.isFinite(dt) && dt >= 0) {
          const safeDt = Math.max(dt, minTrialMs);
          trialGflops.push(flopsPerSubmit / ((safeDt / 1000) * 1e9));
        }
      }
    } finally {
      if (scopePushed) {
        scopePushed = false;
        try {
          validationErr = await device.popErrorScope!();
        } catch {
          validationErr = { message: 'popErrorScope failed' };
        }
      }
    }

    if (validationErr) {
      return 0;
    }
    return round2(computeRobustMedian(trialGflops));
  } catch {
    return 0;
  } finally {
    try {
      paramBuf?.destroy?.();
      bufA?.destroy?.();
      bufB?.destroy?.();
      bufC?.destroy?.();
      device?.destroy?.();
    } catch {
      // Ignore cleanup failures.
    }
  }
}

/**
 * Probes browser hardware capabilities (GPU, CPU/WASM SIMD, RAM, OPFS disk,
 * WebNN NPU, Wake Lock) and optionally runs lightweight FLOPS benchmarks.
 */
export async function probeCapabilities(
  opts: ProbeCapabilitiesOptions = {}
): Promise<DeviceCapabilities> {
  const nav = (globalThis as { navigator?: NavigatorWithCapabilities }).navigator;

  // CPU & platform
  const rawCores = nav?.hardwareConcurrency;
  const cores =
    typeof rawCores === 'number' && Number.isFinite(rawCores) && rawCores > 0
      ? Math.floor(rawCores)
      : 1;
  const wasmSimd = detectWasmSimd();
  const platform = detectPlatform(nav);

  // RAM (deviceMemory is omitted by Safari/Firefox; iOS/iPadOS Safari enforces a ~512MB-1GB per-tab Jetsam cap)
  const rawMemory = nav?.deviceMemory;
  const reportedMemoryGb =
    typeof rawMemory === 'number' && Number.isFinite(rawMemory) && rawMemory > 0
      ? rawMemory
      : 0;
  const iosKind = detectIosDeviceKind(nav);
  const iosMemoryCapGb =
    iosKind === 'iphone'
      ? IOS_IPHONE_MEMORY_CAP_GB
      : iosKind === 'ipad'
        ? IOS_IPAD_MEMORY_CAP_GB
        : null;
  const memoryGb =
    iosMemoryCapGb !== null
      ? reportedMemoryGb > 0
        ? Math.min(reportedMemoryGb, iosMemoryCapGb)
        : iosMemoryCapGb
      : reportedMemoryGb;

  // OPFS & disk storage estimate
  const opfs = Boolean(typeof nav?.storage?.getDirectory === 'function');
  let diskQuotaBytes = 0;
  let diskAvailableBytes = 0;
  if (typeof nav?.storage?.estimate === 'function') {
    try {
      const estimate = await nav.storage.estimate();
      const quota =
        typeof estimate?.quota === 'number' && Number.isFinite(estimate.quota) && estimate.quota >= 0
          ? estimate.quota
          : 0;
      const usage =
        typeof estimate?.usage === 'number' && Number.isFinite(estimate.usage) && estimate.usage >= 0
          ? estimate.usage
          : 0;
      diskQuotaBytes = quota;
      diskAvailableBytes = Math.max(0, quota - usage);
    } catch {
      diskQuotaBytes = 0;
      diskAvailableBytes = 0;
    }
  }

  // Wake Lock
  const wakeLock = Boolean(nav && 'wakeLock' in nav && nav.wakeLock);

  // WebGPU
  let webgpu = false;
  let shaderF16 = false;
  let maxBufferSize = 0;
  let gpuVendor = '';
  let gpuRenderer = '';
  let adapter: GpuAdapterLike | null = null;

  if (typeof nav?.gpu?.requestAdapter === 'function') {
    try {
      adapter = await nav.gpu.requestAdapter();
      if (adapter) {
        webgpu = true;
        shaderF16 = Boolean(adapter.features?.has?.('shader-f16'));
        const limitVal = adapter.limits?.maxBufferSize;
        maxBufferSize =
          typeof limitVal === 'number' && Number.isFinite(limitVal) && limitVal > 0
            ? limitVal
            : 0;

        let info: GpuAdapterInfoLike | undefined = adapter.info;
        if (!info && typeof adapter.requestAdapterInfo === 'function') {
          try {
            info = await adapter.requestAdapterInfo();
          } catch {
            info = undefined;
          }
        }
        if (info) {
          gpuVendor = (info.vendor ?? '').trim();
          gpuRenderer = (info.description || info.device || info.architecture || '').trim();
        }
      }
    } catch {
      adapter = null;
      webgpu = false;
    }
  }

  // NPU (WebNN)
  let npu = false;
  let npuBackend = '';
  if (typeof nav?.ml?.createContext === 'function') {
    try {
      const ctx = await nav.ml.createContext({ deviceType: 'npu' });
      if (ctx) {
        npu = true;
        npuBackend = 'webnn-npu';
        try {
          (ctx as { destroy?: () => void }).destroy?.();
        } catch {
          // Ignore cleanup failures.
        }
      }
    } catch {
      npu = false;
      npuBackend = '';
    }
  }

  // FLOPS micro-benchmarks
  const runBenchmark = opts.runBenchmark !== false;
  let cpuGflops = 0;
  let gpuGflops = 0;
  if (runBenchmark) {
    cpuGflops =
      opts.benchmarkMs !== undefined
        ? benchmarkCpuGflops(opts.benchmarkMs)
        : benchmarkCpuGflops();
    if (adapter) {
      gpuGflops =
        opts.benchmarkMs !== undefined
          ? await benchmarkGpuGflops(adapter, opts.benchmarkMs)
          : await benchmarkGpuGflops(adapter);
    }
  }

  const constrainedLinux = isConstrainedLinuxBrowser({
    platform,
    userAgent: nav?.userAgent,
    gpuRenderer,
    memoryGb,
    webgpu,
    gpuGflops,
    benchmarkRan: runBenchmark
  });
  const maxAssetBytes =
    platform === 'ios'
      ? IOS_MAX_ASSET_BYTES
      : constrainedLinux
        ? CONSTRAINED_LINUX_MAX_ASSET_BYTES
        : undefined;

  const rawTags = Array.isArray(opts.tags)
    ? opts.tags.filter((t): t is string => typeof t === 'string' && t.length > 0)
    : [];
  if (platform === 'ios' && !rawTags.some((t) => t.trim().toLowerCase() === 'ios')) {
    rawTags.push('ios');
  }
  const tags = [...new Set(rawTags)];

  return {
    webgpu,
    shaderF16,
    maxBufferSize,
    wasmSimd,
    cores,
    memoryGb,
    opfs,
    wakeLock,
    platform,
    gpuVendor,
    gpuRenderer,
    npu,
    npuBackend,
    diskQuotaBytes,
    diskAvailableBytes,
    cpuGflops,
    gpuGflops,
    ...(maxAssetBytes !== undefined ? { maxAssetBytes } : {}),
    tags
  };
}

export type WebGpuFailureKind = 'adapter-null' | 'device-lost';

const WEBGPU_ADAPTER_NULL_RE =
  /(?:requestAdapter\(\)\s*(?:returned\s*)?null|failed to acquire a compatible GPU adapter|navigator\.gpu is missing|no compatible (?:web)?gpu adapter|adapter\s+(?:is\s+|returned\s+)?null)/i;
const WEBGPU_DEVICE_LOST_RE =
  /(?:(?:gpu\s*)?device\b.*\b(?:lost|destroyed)\b|\b(?:lost|destroyed)\b.*(?:gpu\s*)?device\b|device\.lost|devicelost|context\s*lost|instance\s*dropped)/i;
const WEBGPU_CONTEXT_NAME_RE = /(?:webgpu|gpudevicelost|gpuerror|\bgpu\b|devicelost)/i;
const WEBGPU_CONTEXT_MSG_RE =
  /(?:webgpu|\bgpu\b|\bdevice\b|\badapter\b|\bwgsl\b|\bdawn\b|\bwgpu\b|context\s*lost|instance\s*dropped)/i;
const MAX_WEBGPU_CAUSE_DEPTH = 8;

function hasGpuErrorContext(record: {
  name?: unknown;
  message?: unknown;
  constructor?: { name?: unknown };
}): boolean {
  if (typeof record.name === 'string' && WEBGPU_CONTEXT_NAME_RE.test(record.name)) {
    return true;
  }
  if (
    typeof record.constructor?.name === 'string' &&
    WEBGPU_CONTEXT_NAME_RE.test(record.constructor.name)
  ) {
    return true;
  }
  if (typeof record.message === 'string' && WEBGPU_CONTEXT_MSG_RE.test(record.message)) {
    return true;
  }
  if ('device' in record || 'adapter' in record || 'gpu' in record) {
    return true;
  }
  return false;
}

function classifyWebGpuFailureInternal(
  err: unknown,
  seen: Set<unknown>,
  depth: number
): WebGpuFailureKind | null {
  if (depth >= MAX_WEBGPU_CAUSE_DEPTH) {
    return null;
  }
  if (typeof err === 'string') {
    if (WEBGPU_ADAPTER_NULL_RE.test(err)) {
      return 'adapter-null';
    }
    if (WEBGPU_DEVICE_LOST_RE.test(err)) {
      return 'device-lost';
    }
    return null;
  }
  if (!err || typeof err !== 'object') {
    return null;
  }
  if (seen.has(err)) {
    return null;
  }
  seen.add(err);

  const record = err as {
    name?: unknown;
    message?: unknown;
    reason?: unknown;
    cause?: unknown;
    constructor?: { name?: unknown };
  };
  if (typeof record.message === 'string' && WEBGPU_ADAPTER_NULL_RE.test(record.message)) {
    return 'adapter-null';
  }
  if (typeof record.name === 'string' && /devicelost/i.test(record.name)) {
    return 'device-lost';
  }
  if (record.reason === 'destroyed') {
    return 'device-lost';
  }
  if (record.reason === 'unknown' && hasGpuErrorContext(record)) {
    return 'device-lost';
  }
  if (typeof record.message === 'string' && WEBGPU_DEVICE_LOST_RE.test(record.message)) {
    return 'device-lost';
  }
  if (record.cause !== undefined) {
    return classifyWebGpuFailureInternal(record.cause, seen, depth + 1);
  }
  return null;
}

/**
 * Classifies a WebGPU task failure into `'adapter-null'` (e.g. Safari returned
 * `null` from `navigator.gpu.requestAdapter()`), `'device-lost'` (unexpected
 * `GPUDevice` loss/destruction), or `null` for non-WebGPU-availability errors.
 */
export function classifyWebGpuFailure(err: unknown): WebGpuFailureKind | null {
  return classifyWebGpuFailureInternal(err, new Set<unknown>(), 0);
}

/**
 * Returns a copy of `caps` with WebGPU quarantined (`webgpu: false`) so the
 * coordinator stops dispatching WebGPU tasks to a poisoned browser tab.
 */
export function applyWebgpuQuarantine(caps: DeviceCapabilities): DeviceCapabilities {
  return {
    ...caps,
    webgpu: false,
    shaderF16: false,
    maxBufferSize: 0,
    gpuGflops: 0
  };
}

/**
 * Formats a concise human-readable hardware badge summary, e.g.:
 * "macOS · WebGPU (FP16) · 14 cores · 18.2 GB disk"
 */
export function formatDeviceSummary(caps: DeviceCapabilities): string {
  const parts: string[] = [formatPlatformLabel(caps.platform)];

  if (caps.webgpu) {
    parts.push(caps.shaderF16 ? 'WebGPU (FP16)' : 'WebGPU');
  }
  if (caps.npu) {
    parts.push('NPU');
  }

  const coreCount = Math.max(0, Math.floor(caps.cores));
  parts.push(`${coreCount} ${coreCount === 1 ? 'core' : 'cores'}`);

  if (typeof caps.diskAvailableBytes === 'number' && caps.diskAvailableBytes > 0) {
    parts.push(`${formatBytes(caps.diskAvailableBytes)} disk`);
  }

  return parts.join(' · ');
}
