import type { DeviceCapabilities } from '@tabgrid/protocol';

export interface GpuAdapterInfoLike {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
}

export interface GpuLimitsLike {
  maxBufferSize?: number;
}

export interface GpuFeaturesLike {
  has(feature: string): boolean;
}

export interface GpuBufferLike {
  destroy?(): void;
}

export interface GpuQueueLike {
  writeBuffer(buffer: GpuBufferLike, bufferOffset: number, data: ArrayBufferView | ArrayBuffer): void;
  submit(commandBuffers: unknown[]): void;
  onSubmittedWorkDone(): Promise<void>;
}

export interface GpuComputePassLike {
  setPipeline(pipeline: unknown): void;
  setBindGroup(index: number, bindGroup: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export interface GpuCommandEncoderLike {
  beginComputePass(): GpuComputePassLike;
  finish(): unknown;
}

export interface GpuDeviceLike {
  queue: GpuQueueLike;
  createShaderModule(desc: { code: string }): unknown;
  createBuffer(desc: { size: number; usage: number }): GpuBufferLike;
  createComputePipeline(desc: {
    layout: 'auto';
    compute: { module: unknown; entryPoint: string };
  }): { getBindGroupLayout(index: number): unknown };
  createBindGroup(desc: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: GpuBufferLike } }>;
  }): unknown;
  createCommandEncoder(): GpuCommandEncoderLike;
  pushErrorScope?(filter: 'validation' | 'out-of-memory' | 'internal'): void;
  popErrorScope?(): Promise<{ message?: string } | null>;
  destroy?(): void;
}

export interface GpuAdapterLike {
  features?: GpuFeaturesLike;
  limits?: GpuLimitsLike;
  info?: GpuAdapterInfoLike;
  requestAdapterInfo?(): Promise<GpuAdapterInfoLike>;
  requestDevice?(): Promise<GpuDeviceLike>;
}

interface NavigatorWithCapabilities {
  gpu?: {
    requestAdapter(): Promise<GpuAdapterLike | null>;
  };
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

export interface ProbeCapabilitiesOptions {
  tags?: string[];
  runBenchmark?: boolean;
  benchmarkMs?: number;
}

/**
 * Minimal valid WebAssembly module exercising a 128-bit SIMD instruction
 * (`v128.const`). Returns true in `WebAssembly.validate` iff SIMD is supported.
 */
const WASM_SIMD_PROBE = new Uint8Array([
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

function nowMs(): number {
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

function detectWasmSimd(): boolean {
  try {
    return typeof WebAssembly?.validate === 'function' && WebAssembly.validate(WASM_SIMD_PROBE);
  } catch {
    return false;
  }
}

function detectPlatform(nav: NavigatorWithCapabilities | undefined): string {
  if (!nav) {
    return 'unknown';
  }
  const rawPlatform = (nav.userAgentData?.platform || nav.platform || '').toLowerCase();
  const ua = (nav.userAgent || '').toLowerCase();
  const combined = `${rawPlatform} ${ua}`;

  if (
    rawPlatform.includes('iphone') ||
    rawPlatform.includes('ipad') ||
    rawPlatform.includes('ipod') ||
    rawPlatform.includes('ios') ||
    /iphone|ipad|ipod/.test(ua) ||
    ((rawPlatform.includes('mac') || ua.includes('macintosh')) &&
      typeof nav.maxTouchPoints === 'number' &&
      nav.maxTouchPoints > 1)
  ) {
    return 'ios';
  }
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
 * Tight Float64 FMA loop computing measured CPU throughput in GFLOPS.
 * Each FMA expression (`a = a * m + c`) counts as 2 floating-point ops.
 */
export function benchmarkCpuGflops(durationMs = 80): number {
  if (!Number.isFinite(durationMs) || durationMs <= 0) {
    return 0;
  }

  let a0 = 1.0001;
  let a1 = 1.0002;
  let a2 = 1.0003;
  let a3 = 1.0004;
  let a4 = 1.0005;
  let a5 = 1.0006;
  let a6 = 1.0007;
  let a7 = 1.0008;
  const m = 0.9999997;
  const c = 0.0000003;

  const innerIters = 4096;
  // 8 accumulators * 2 FMAs each * 2 FLOPs per FMA = 32 FLOPs per inner step
  const flopsPerBatch = innerIters * 32;
  const start = nowMs();
  let totalFlops = 0;

  while (nowMs() - start < durationMs) {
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
    totalFlops += flopsPerBatch;
  }

  const elapsedMs = nowMs() - start;
  cpuBenchmarkSink = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  if (!Number.isFinite(cpuBenchmarkSink)) {
    cpuBenchmarkSink = 0;
  }

  if (elapsedMs <= 0) {
    return 0;
  }
  const gflops = totalFlops / ((elapsedMs / 1000) * 1e9);
  return round2(gflops);
}

const GPU_BENCH_WGSL = /* wgsl */ `
struct Params {
  iters: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> outBuf: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  var a0 = 1.0001 + f32(idx & 7u) * 0.0001;
  var a1 = 1.0002;
  var a2 = 1.0003;
  var a3 = 1.0004;
  let m = 0.9999997;
  let c = 0.0000003;
  for (var i = 0u; i < params.iters; i = i + 1u) {
    a0 = fma(a0, m, c);
    a1 = fma(a1, m, c);
    a2 = fma(a2, m, c);
    a3 = fma(a3, m, c);
    a0 = fma(a0, m, c);
    a1 = fma(a1, m, c);
    a2 = fma(a2, m, c);
    a3 = fma(a3, m, c);
    a0 = fma(a0, m, c);
    a1 = fma(a1, m, c);
    a2 = fma(a2, m, c);
    a3 = fma(a3, m, c);
    a0 = fma(a0, m, c);
    a1 = fma(a1, m, c);
    a2 = fma(a2, m, c);
    a3 = fma(a3, m, c);
  }
  outBuf[idx] = a0 + a1 + a2 + a3;
}
`;

/**
 * Runs a small WGSL compute shader performing unrolled `fma()` iterations per
 * invocation, awaits `queue.onSubmittedWorkDone()`, and returns measured GFLOPS.
 * Returns 0 if WebGPU device creation or execution is unavailable or fails.
 */
export async function benchmarkGpuGflops(
  adapter: GpuAdapterLike | null | undefined,
  durationMs = 100
): Promise<number> {
  if (!adapter || typeof adapter.requestDevice !== 'function') {
    return 0;
  }
  if (!Number.isFinite(durationMs) || durationMs <= 0) {
    return 0;
  }

  let device: GpuDeviceLike | null = null;
  let paramBuf: GpuBufferLike | null = null;
  let outBuf: GpuBufferLike | null = null;

  try {
    device = await adapter.requestDevice();
    if (!device || !device.queue) {
      return 0;
    }

    const workgroupSize = 64;
    const workgroups = 64;
    const invocations = workgroupSize * workgroups;
    const itersPerDispatch = 1024;
    // 16 fma() calls per loop iteration * 2 FLOPs per fma = 32 FLOPs per iter
    const flopsPerDispatch = invocations * itersPerDispatch * 32;

    const usageFlags = (globalThis as { GPUBufferUsage?: Record<string, number> }).GPUBufferUsage;
    const UNIFORM = usageFlags?.UNIFORM ?? 0x40;
    const STORAGE = usageFlags?.STORAGE ?? 0x80;
    const COPY_DST = usageFlags?.COPY_DST ?? 0x08;

    const hasErrorScope =
      typeof device.pushErrorScope === 'function' &&
      typeof device.popErrorScope === 'function';
    let scopePushed = false;
    let validationErr: { message?: string } | null = null;
    let totalFlops = 0;
    let dispatches = 0;
    let elapsedMs = 0;
    const maxDispatches = 128;

    if (hasErrorScope) {
      device.pushErrorScope!('validation');
      scopePushed = true;
    }

    try {
      const shaderModule = device.createShaderModule({ code: GPU_BENCH_WGSL });
      const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: shaderModule, entryPoint: 'main' }
      });

      paramBuf = device.createBuffer({
        size: 16,
        usage: UNIFORM | COPY_DST
      });
      outBuf = device.createBuffer({
        size: invocations * 4,
        usage: STORAGE
      });

      device.queue.writeBuffer(paramBuf, 0, new Uint32Array([itersPerDispatch, 0, 0, 0]));

      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramBuf } },
          { binding: 1, resource: { buffer: outBuf } }
        ]
      });

      const start = nowMs();

      while (dispatches < maxDispatches && (dispatches === 0 || nowMs() - start < durationMs)) {
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(workgroups);
        pass.end();
        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
        totalFlops += flopsPerDispatch;
        dispatches++;
      }

      elapsedMs = nowMs() - start;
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
    if (elapsedMs <= 0) {
      return 0;
    }
    return round2(totalFlops / ((elapsedMs / 1000) * 1e9));
  } catch {
    return 0;
  } finally {
    try {
      paramBuf?.destroy?.();
      outBuf?.destroy?.();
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

  // RAM (deviceMemory is omitted by Safari/Firefox)
  const rawMemory = nav?.deviceMemory;
  const memoryGb =
    typeof rawMemory === 'number' && Number.isFinite(rawMemory) && rawMemory > 0
      ? rawMemory
      : 0;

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
    const cpuMs = opts.benchmarkMs ?? 80;
    const gpuMs = opts.benchmarkMs ?? 100;
    cpuGflops = benchmarkCpuGflops(cpuMs);
    if (adapter) {
      gpuGflops = await benchmarkGpuGflops(adapter, gpuMs);
    }
  }

  const tags = Array.isArray(opts.tags)
    ? [...new Set(opts.tags.filter((t): t is string => typeof t === 'string' && t.length > 0))]
    : [];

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
    tags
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
