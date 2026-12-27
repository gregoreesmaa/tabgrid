import type {
  GpuAdapterLike,
  GpuBindGroupLike,
  GpuBufferLike,
  GpuCommandEncoderLike,
  GpuCompilationMessageLike,
  GpuComputePassEncoderLike,
  GpuComputePipelineLike,
  GpuDeviceLike,
  GpuLike,
  GpuQueueLike,
  GpuShaderModuleLike,
} from '../gpu_types.js';
import {
  clampProgress,
  nowMs,
  throwIfAborted,
  type ExecutorContext,
  type TaskExecutor,
} from './types.js';

export type {
  GpuAdapterLike,
  GpuBindGroupLike,
  GpuBufferLike,
  GpuCommandEncoderLike,
  GpuCompilationMessageLike,
  GpuComputePassEncoderLike,
  GpuComputePipelineLike,
  GpuDeviceLike,
  GpuLike,
  GpuQueueLike,
  GpuShaderModuleLike,
};

export interface WebGpuComputePayload {
  wgsl: string;
  entryPoint?: string;
  input: number[];
  outputLength?: number;
  workgroupSize?: number;
}

export interface WebGpuComputeResult {
  output: number[];
  dispatchCount: number;
  gpuTimeMs: number;
}

export interface GpuDeviceLostInfoLike {
  reason?: 'destroyed' | 'unknown' | string;
  message?: string;
}

export interface GpuDeviceWithLostLike extends GpuDeviceLike {
  lost?: Promise<GpuDeviceLostInfoLike>;
}

export interface WebGpuComputeExecutorOptions {
  /** Optional injected GPU interface (defaults to globalThis.navigator?.gpu). */
  gpu?: GpuLike | null;
  /** Optional provider returning a reusable GPUDevice (caller owns lifecycle). */
  getDevice?: () => Promise<GpuDeviceLike>;
  /**
   * When true, caches the acquired GPUAdapter/GPUDevice across `execute()` calls
   * and attaches a `device.lost` listener for automatic invalidation and recovery.
   * Defaults to `false` (each execution acquires and destroys an owned device).
   */
  cacheDevice?: boolean;
}

const DEFAULT_MAP_READ = 0x0001;
const DEFAULT_COPY_SRC = 0x0004;
const DEFAULT_COPY_DST = 0x0008;
const DEFAULT_STORAGE = 0x0080;
const MAX_INPUT_LENGTH = 16 * 1024 * 1024;
const MAX_OUTPUT_LENGTH = 16 * 1024 * 1024;
const MAX_WORKGROUP_SIZE = 1024;
const DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION = 65535;
const DEVICE_LOST_MESSAGE_RE =
  /(?:(?:gpu\s*)?device\b.*\b(?:lost|destroyed)\b|\b(?:lost|destroyed)\b.*(?:gpu\s*)?device\b|context\s*lost|instance\s*dropped)/i;
const DEVICE_LOST_CONTEXT_NAME_RE = /(?:webgpu|gpudevicelost|gpuerror|\bgpu\b|devicelost)/i;
const DEVICE_LOST_CONTEXT_MSG_RE =
  /(?:webgpu|\bgpu\b|\bdevice\b|\badapter\b|\bwgsl\b|\bdawn\b|\bwgpu\b|context\s*lost|instance\s*dropped)/i;
const MAX_DEVICE_LOST_CAUSE_DEPTH = 8;

function safeDestroyBuffer(buffer: GpuBufferLike | undefined): void {
  if (!buffer || typeof buffer.destroy !== 'function') {
    return;
  }
  try {
    buffer.destroy();
  } catch {
    // Ignore errors when destroying already-lost or destroyed buffers.
  }
}

function safeDestroyDevice(device: GpuDeviceLike | undefined): void {
  if (!device || typeof device.destroy !== 'function') {
    return;
  }
  try {
    device.destroy();
  } catch {
    // Ignore errors when destroying an already-lost or destroyed device.
  }
}

function hasGpuDeviceContext(record: {
  name?: unknown;
  message?: unknown;
  constructor?: { name?: unknown };
}): boolean {
  if (typeof record.name === 'string' && DEVICE_LOST_CONTEXT_NAME_RE.test(record.name)) {
    return true;
  }
  if (
    typeof record.constructor?.name === 'string' &&
    DEVICE_LOST_CONTEXT_NAME_RE.test(record.constructor.name)
  ) {
    return true;
  }
  if (typeof record.message === 'string' && DEVICE_LOST_CONTEXT_MSG_RE.test(record.message)) {
    return true;
  }
  if ('device' in record || 'adapter' in record || 'gpu' in record) {
    return true;
  }
  return false;
}

function isDeviceLostError(
  err: unknown,
  seen: Set<unknown> = new Set(),
  depth = 0,
): boolean {
  if (depth >= MAX_DEVICE_LOST_CAUSE_DEPTH) {
    return false;
  }
  if (!err || typeof err !== 'object') {
    return typeof err === 'string' && DEVICE_LOST_MESSAGE_RE.test(err);
  }
  if (seen.has(err)) {
    return false;
  }
  seen.add(err);

  const record = err as {
    name?: unknown;
    message?: unknown;
    reason?: unknown;
    cause?: unknown;
    constructor?: { name?: unknown };
  };
  if (typeof record.name === 'string' && /devicelost/i.test(record.name)) {
    return true;
  }
  if (record.reason === 'destroyed') {
    return true;
  }
  if (record.reason === 'unknown' && hasGpuDeviceContext(record)) {
    return true;
  }
  if (
    typeof record.message === 'string' &&
    DEVICE_LOST_MESSAGE_RE.test(record.message)
  ) {
    return true;
  }
  if (record.cause !== undefined && isDeviceLostError(record.cause, seen, depth + 1)) {
    return true;
  }
  return false;
}

function bufferUsageFlags(): {
  COPY_SRC: number;
  COPY_DST: number;
  STORAGE: number;
  MAP_READ: number;
} {
  const g = globalThis as {
    GPUBufferUsage?: {
      COPY_SRC?: number;
      COPY_DST?: number;
      STORAGE?: number;
      MAP_READ?: number;
    };
  };
  return {
    COPY_SRC: g.GPUBufferUsage?.COPY_SRC ?? DEFAULT_COPY_SRC,
    COPY_DST: g.GPUBufferUsage?.COPY_DST ?? DEFAULT_COPY_DST,
    STORAGE: g.GPUBufferUsage?.STORAGE ?? DEFAULT_STORAGE,
    MAP_READ: g.GPUBufferUsage?.MAP_READ ?? DEFAULT_MAP_READ,
  };
}

function mapModeRead(): number {
  const g = globalThis as { GPUMapMode?: { READ?: number } };
  return g.GPUMapMode?.READ ?? DEFAULT_MAP_READ;
}

/**
 * Resolves `navigator.gpu` in browser/worker environments without assuming DOM types.
 */
export function getNavigatorGpu(): GpuLike | null {
  const nav = (globalThis as { navigator?: { gpu?: GpuLike } }).navigator;
  return nav?.gpu ?? null;
}

function parsePayload(raw: Record<string, unknown>): Required<WebGpuComputePayload> {
  if (typeof raw.wgsl !== 'string' || raw.wgsl.trim().length === 0) {
    throw new Error('webgpu-compute payload requires a non-empty "wgsl" shader string');
  }
  const entryPoint =
    typeof raw.entryPoint === 'string' && raw.entryPoint.trim().length > 0
      ? raw.entryPoint.trim()
      : 'main';

  if (!Array.isArray(raw.input) || raw.input.some((v) => typeof v !== 'number' || !Number.isFinite(v))) {
    throw new Error('webgpu-compute payload requires "input" as an array of finite numbers');
  }
  if (raw.input.length > MAX_INPUT_LENGTH) {
    throw new Error(
      `webgpu-compute payload "input" length (${raw.input.length}) exceeds maximum (${MAX_INPUT_LENGTH})`,
    );
  }

  const outputLength =
    raw.outputLength === undefined ? raw.input.length : raw.outputLength;
  if (
    typeof outputLength !== 'number' ||
    !Number.isInteger(outputLength) ||
    outputLength <= 0
  ) {
    throw new Error('webgpu-compute payload "outputLength" must be a positive integer');
  }
  if (outputLength > MAX_OUTPUT_LENGTH) {
    throw new Error(
      `webgpu-compute payload "outputLength" (${outputLength}) exceeds maximum (${MAX_OUTPUT_LENGTH})`,
    );
  }

  const workgroupSize =
    raw.workgroupSize === undefined ? 64 : raw.workgroupSize;
  if (
    typeof workgroupSize !== 'number' ||
    !Number.isInteger(workgroupSize) ||
    workgroupSize <= 0
  ) {
    throw new Error('webgpu-compute payload "workgroupSize" must be a positive integer');
  }
  if (workgroupSize > MAX_WORKGROUP_SIZE) {
    throw new Error(
      `webgpu-compute payload "workgroupSize" (${workgroupSize}) exceeds maximum (${MAX_WORKGROUP_SIZE})`,
    );
  }

  return {
    wgsl: raw.wgsl,
    entryPoint,
    input: raw.input as number[],
    outputLength,
    workgroupSize,
  };
}

/**
 * Executes a WGSL compute shader with a single Float32 input storage buffer
 * (`@binding(0)`) and Float32 output storage buffer (`@binding(1)`).
 */
export class WebGpuComputeExecutor implements TaskExecutor {
  readonly kind = 'webgpu-compute' as const;
  private readonly injectedGpu: GpuLike | null | undefined;
  private readonly getDevice?: () => Promise<GpuDeviceLike>;
  private readonly cacheDevice: boolean;
  private cachedDevice: GpuDeviceLike | null = null;
  private pendingAcquire: Promise<GpuDeviceLike> | null = null;
  private deviceGeneration = 0;
  private readonly observedLostDevices = new WeakSet<GpuDeviceLike>();
  private readonly lostDevices = new WeakSet<GpuDeviceLike>();

  constructor(options: WebGpuComputeExecutorOptions = {}) {
    this.injectedGpu = options.gpu;
    this.getDevice = options.getDevice;
    this.cacheDevice = options.cacheDevice ?? false;
  }

  /**
   * Returns true if a live, non-lost GPUDevice is currently cached.
   */
  hasCachedDevice(): boolean {
    return this.cachedDevice !== null && !this.lostDevices.has(this.cachedDevice);
  }

  /**
   * Invalidates and destroys any cached GPUAdapter/GPUDevice references.
   */
  destroyDevice(): void {
    this.deviceGeneration += 1;
    const device = this.cachedDevice;
    this.cachedDevice = null;
    this.pendingAcquire = null;
    if (device) {
      this.lostDevices.add(device);
      safeDestroyDevice(device);
    }
  }

  /**
   * Alias for `destroyDevice()` that resets any cached GPUAdapter/GPUDevice.
   */
  resetDevice(): void {
    this.destroyDevice();
  }

  private attachDeviceLostListener(device: GpuDeviceLike, generation: number): void {
    if (this.observedLostDevices.has(device)) {
      return;
    }
    this.observedLostDevices.add(device);

    const lostPromise = (device as GpuDeviceWithLostLike).lost;
    if (!lostPromise || typeof lostPromise.then !== 'function') {
      return;
    }

    const onLost = (): void => {
      this.lostDevices.add(device);
      if (this.cachedDevice === device || this.deviceGeneration === generation) {
        if (this.cachedDevice === device) {
          this.cachedDevice = null;
          this.pendingAcquire = null;
          this.deviceGeneration += 1;
        }
      }
    };

    lostPromise.then(onLost, onLost);
  }

  private invalidateDevice(device: GpuDeviceLike, destroyIfOwned: boolean): void {
    this.lostDevices.add(device);
    if (this.cachedDevice === device) {
      this.cachedDevice = null;
      this.pendingAcquire = null;
      this.deviceGeneration += 1;
    }
    if (destroyIfOwned) {
      safeDestroyDevice(device);
    }
  }

  private async createAdapterAndDevice(): Promise<{
    adapter: GpuAdapterLike;
    device: GpuDeviceLike;
  }> {
    const gpu =
      this.injectedGpu !== undefined ? this.injectedGpu : getNavigatorGpu();
    if (!gpu || typeof gpu.requestAdapter !== 'function') {
      throw new Error(
        'WebGPU is unavailable in this environment (navigator.gpu is missing).',
      );
    }

    const adapter = await gpu.requestAdapter();
    if (!adapter || typeof adapter.requestDevice !== 'function') {
      throw new Error(
        'WebGPU is unavailable: failed to acquire a compatible GPU adapter.',
      );
    }
    const device = await adapter.requestDevice();
    if (!device) {
      throw new Error('WebGPU is unavailable: failed to create a GPU device.');
    }
    return { adapter, device };
  }

  private async acquireDevice(): Promise<{ device: GpuDeviceLike; owned: boolean }> {
    if (this.getDevice) {
      const device = await this.getDevice();
      if (!device) {
        throw new Error('WebGPU is unavailable: failed to create a GPU device.');
      }
      this.attachDeviceLostListener(device, this.deviceGeneration);
      return { device, owned: false };
    }

    if (this.cacheDevice) {
      for (let attempt = 0; attempt < 2; attempt += 1) {
        if (this.cachedDevice) {
          // Yield a microtask so an already-resolved `device.lost` promise
          // invalidates the cached device before reuse.
          await Promise.resolve();
          if (this.cachedDevice && !this.lostDevices.has(this.cachedDevice)) {
            return { device: this.cachedDevice, owned: true };
          }
        }

        if (!this.pendingAcquire) {
          const gen = this.deviceGeneration;
          this.pendingAcquire = this.createAdapterAndDevice()
            .then(({ device }) => {
              this.attachDeviceLostListener(device, gen);
              if (this.deviceGeneration !== gen || this.lostDevices.has(device)) {
                safeDestroyDevice(device);
                throw new Error('WebGPU device was invalidated during acquisition.');
              }
              this.cachedDevice = device;
              return device;
            })
            .finally(() => {
              if (this.deviceGeneration === gen) {
                this.pendingAcquire = null;
              }
            });
        }

        try {
          const device = await this.pendingAcquire;
          await Promise.resolve();
          if (this.cachedDevice === device && !this.lostDevices.has(device)) {
            return { device, owned: true };
          }
        } catch (err) {
          if (attempt === 1) {
            throw err;
          }
        }
      }
      throw new Error('WebGPU is unavailable: acquired device was immediately lost.');
    }

    const { device } = await this.createAdapterAndDevice();
    this.attachDeviceLostListener(device, this.deviceGeneration);
    return { device, owned: true };
  }

  async execute(ctx: ExecutorContext): Promise<WebGpuComputeResult> {
    throwIfAborted(ctx.signal);

    const payload = parsePayload(ctx.task.payload ?? {});

    const maxAttempts = 2;
    for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
      throwIfAborted(ctx.signal);
      ctx.reportProgress(
        clampProgress(0.1),
        attempt === 0
          ? 'Acquiring WebGPU device'
          : 'Re-acquiring WebGPU device after device loss',
      );

      const { device, owned } = await this.acquireDevice();
      let deviceFailed = false;

      try {
        return await this.executeOnDevice(ctx, payload, device);
      } catch (err) {
        const lost =
          this.lostDevices.has(device) || isDeviceLostError(err);
        if (lost) {
          deviceFailed = true;
          this.invalidateDevice(device, owned);
        }
        if (ctx.signal.aborted) {
          throw err;
        }
        if (lost && attempt + 1 < maxAttempts) {
          continue;
        }
        throw err;
      } finally {
        if (owned && (!this.cacheDevice || deviceFailed)) {
          safeDestroyDevice(device);
        }
      }
    }

    throw new Error('WebGPU compute execution failed after device-loss retry.');
  }

  private async executeOnDevice(
    ctx: ExecutorContext,
    payload: Required<WebGpuComputePayload>,
    device: GpuDeviceLike,
  ): Promise<WebGpuComputeResult> {
    const usage = bufferUsageFlags();

    let inputBuffer: GpuBufferLike | undefined;
    let outputBuffer: GpuBufferLike | undefined;
    let readBuffer: GpuBufferLike | undefined;
    let isReadBufferMapped = false;

    try {
      throwIfAborted(ctx.signal);
      ctx.reportProgress(clampProgress(0.25), 'Compiling WGSL compute shader');

      const shaderModule = device.createShaderModule({
        code: payload.wgsl,
        label: 'tabgrid-compute-shader',
      });

      if (typeof shaderModule.getCompilationInfo === 'function') {
        const info = await shaderModule.getCompilationInfo();
        throwIfAborted(ctx.signal);
        const errors = info.messages.filter((m) => m.type === 'error');
        if (errors.length > 0) {
          const detail = errors
            .map((e) =>
              e.lineNum !== undefined
                ? `line ${e.lineNum}: ${e.message}`
                : e.message,
            )
            .join('; ');
          throw new Error(`WGSL shader compilation failed: ${detail}`);
        }
      }

      const inputArray = Float32Array.from(payload.input);
      const inputByteLength = Math.max(4, inputArray.byteLength);
      const outputByteLength = Math.max(4, payload.outputLength * 4);

      const rawMaxBufferSize = device.limits?.maxBufferSize;
      if (
        typeof rawMaxBufferSize === 'number' &&
        Number.isFinite(rawMaxBufferSize) &&
        rawMaxBufferSize > 0
      ) {
        const maxRequestedBuffer = Math.max(inputByteLength, outputByteLength);
        if (maxRequestedBuffer > rawMaxBufferSize) {
          throw new Error(
            `webgpu-compute buffer size (${maxRequestedBuffer} bytes) exceeds device maxBufferSize (${Math.floor(rawMaxBufferSize)} bytes)`,
          );
        }
      }

      const rawMaxStorageSize = device.limits?.maxStorageBufferBindingSize;
      if (
        typeof rawMaxStorageSize === 'number' &&
        Number.isFinite(rawMaxStorageSize) &&
        rawMaxStorageSize > 0
      ) {
        const maxStorageBuffer = Math.max(inputByteLength, outputByteLength);
        if (maxStorageBuffer > rawMaxStorageSize) {
          throw new Error(
            `webgpu-compute storage buffer size (${maxStorageBuffer} bytes) exceeds device maxStorageBufferBindingSize (${Math.floor(rawMaxStorageSize)} bytes)`,
          );
        }
      }

      const dispatchCount = Math.max(
        1,
        Math.ceil(payload.outputLength / payload.workgroupSize),
      );
      const rawMaxWorkgroups = device.limits?.maxComputeWorkgroupsPerDimension;
      const maxWorkgroups =
        typeof rawMaxWorkgroups === 'number' &&
        Number.isFinite(rawMaxWorkgroups) &&
        rawMaxWorkgroups > 0
          ? Math.floor(rawMaxWorkgroups)
          : DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION;
      if (dispatchCount > maxWorkgroups) {
        throw new Error(
          `webgpu-compute dispatchCount (${dispatchCount}) exceeds maxComputeWorkgroupsPerDimension (${maxWorkgroups})`,
        );
      }
      const hasErrorScope =
        typeof device.pushErrorScope === 'function' &&
        typeof device.popErrorScope === 'function';

      let startMs = nowMs();
      let gpuValidationError: { message?: string } | null = null;
      let gpuOomError: { message?: string } | null = null;
      let scopePopErr: unknown;
      let hasScopePopErr = false;
      let primaryErr: unknown;
      let hasPrimaryErr = false;
      let pushedOom = false;
      let pushedValidation = false;

      if (hasErrorScope) {
        try {
          device.pushErrorScope!('out-of-memory');
          pushedOom = true;
        } catch {
          // Minimal WebGPU backends/mocks may only support 'validation'.
        }
        device.pushErrorScope!('validation');
        pushedValidation = true;
      }
      try {
        inputBuffer = device.createBuffer({
          size: inputByteLength,
          usage: usage.STORAGE | usage.COPY_DST,
          label: 'tabgrid-input',
        });
        outputBuffer = device.createBuffer({
          size: outputByteLength,
          usage: usage.STORAGE | usage.COPY_SRC,
          label: 'tabgrid-output',
        });
        readBuffer = device.createBuffer({
          size: outputByteLength,
          usage: usage.COPY_DST | usage.MAP_READ,
          label: 'tabgrid-readback',
        });

        if (inputArray.byteLength > 0) {
          device.queue.writeBuffer(inputBuffer, 0, inputArray);
        }

        const pipeline = device.createComputePipeline({
          layout: 'auto',
          compute: {
            module: shaderModule,
            entryPoint: payload.entryPoint,
          },
          label: 'tabgrid-compute-pipeline',
        });

        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: inputBuffer } },
            { binding: 1, resource: { buffer: outputBuffer } },
          ],
          label: 'tabgrid-bind-group',
        });

        ctx.reportProgress(
          clampProgress(0.5),
          `Dispatching ${dispatchCount} workgroup(s)`,
        );

        startMs = nowMs();
        const encoder = device.createCommandEncoder({ label: 'tabgrid-encoder' });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(dispatchCount);
        pass.end();
        if (typeof encoder.copyBufferToBuffer !== 'function') {
          throw new Error(
            'WebGPU command encoder does not support copyBufferToBuffer.',
          );
        }
        encoder.copyBufferToBuffer(outputBuffer, 0, readBuffer, 0, outputByteLength);
        device.queue.submit([encoder.finish()]);
      } catch (err) {
        primaryErr = err;
        hasPrimaryErr = true;
      } finally {
        if (pushedValidation) {
          try {
            gpuValidationError = await device.popErrorScope!();
          } catch (err) {
            if (!hasScopePopErr) {
              scopePopErr = err;
              hasScopePopErr = true;
            }
          }
        }
        if (pushedOom) {
          try {
            gpuOomError = await device.popErrorScope!();
          } catch (err) {
            if (!hasScopePopErr) {
              scopePopErr = err;
              hasScopePopErr = true;
            }
          }
        }
      }

      if (hasPrimaryErr) {
        throw primaryErr;
      }
      if (gpuValidationError) {
        throw new Error(
          `WebGPU validation error: ${gpuValidationError.message || 'unknown error'}`,
        );
      }
      if (gpuOomError) {
        throw new Error(
          `WebGPU out-of-memory error: ${gpuOomError.message || 'unknown error'}`,
        );
      }
      if (hasScopePopErr) {
        throw scopePopErr instanceof Error
          ? scopePopErr
          : new Error(`WebGPU popErrorScope failed: ${String(scopePopErr)}`);
      }
      throwIfAborted(ctx.signal);

      if (typeof device.queue.onSubmittedWorkDone === 'function') {
        await device.queue.onSubmittedWorkDone();
        throwIfAborted(ctx.signal);
      }

      if (
        typeof readBuffer!.mapAsync !== 'function' ||
        typeof readBuffer!.getMappedRange !== 'function' ||
        typeof readBuffer!.unmap !== 'function'
      ) {
        throw new Error(
          'WebGPU readback buffer does not support mapAsync/getMappedRange/unmap.',
        );
      }
      await readBuffer!.mapAsync(mapModeRead(), 0, outputByteLength);
      isReadBufferMapped = true;
      const gpuTimeMs = Math.max(0, nowMs() - startMs);
      throwIfAborted(ctx.signal);

      await Promise.resolve();
      if (this.lostDevices.has(device)) {
        throw new Error('WebGPU device was lost during compute execution.');
      }

      ctx.reportProgress(clampProgress(0.85), 'Reading back output buffer');
      const mapped = readBuffer!.getMappedRange(0, outputByteLength);
      const rawFloats = new Float32Array(mapped.slice(0));
      readBuffer!.unmap();
      isReadBufferMapped = false;

      const output = Array.from(rawFloats.subarray(0, payload.outputLength));
      ctx.reportProgress(1, 'WebGPU compute completed');

      return {
        output,
        dispatchCount,
        gpuTimeMs,
      };
    } finally {
      if (isReadBufferMapped) {
        try {
          readBuffer?.unmap?.();
        } catch {
          // Ignore unmap errors on destroyed/lost buffers.
        }
      }
      safeDestroyBuffer(inputBuffer);
      safeDestroyBuffer(outputBuffer);
      safeDestroyBuffer(readBuffer);
    }
  }
}
