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

export interface WebGpuComputeExecutorOptions {
  /** Optional injected GPU interface (defaults to globalThis.navigator?.gpu). */
  gpu?: GpuLike | null;
  /** Optional provider returning a reusable GPUDevice (caller owns lifecycle). */
  getDevice?: () => Promise<GpuDeviceLike>;
}

const DEFAULT_MAP_READ = 0x0001;
const DEFAULT_COPY_SRC = 0x0004;
const DEFAULT_COPY_DST = 0x0008;
const DEFAULT_STORAGE = 0x0080;
const MAX_INPUT_LENGTH = 16 * 1024 * 1024;
const MAX_OUTPUT_LENGTH = 16 * 1024 * 1024;
const MAX_WORKGROUP_SIZE = 1024;
const DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION = 65535;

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

  constructor(options: WebGpuComputeExecutorOptions = {}) {
    this.injectedGpu = options.gpu;
    this.getDevice = options.getDevice;
  }

  private async acquireDevice(): Promise<{ device: GpuDeviceLike; owned: boolean }> {
    if (this.getDevice) {
      return { device: await this.getDevice(), owned: false };
    }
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
    return { device, owned: true };
  }

  async execute(ctx: ExecutorContext): Promise<WebGpuComputeResult> {
    throwIfAborted(ctx.signal);

    const payload = parsePayload(ctx.task.payload ?? {});
    ctx.reportProgress(clampProgress(0.1), 'Acquiring WebGPU device');

    const { device, owned } = await this.acquireDevice();
    const usage = bufferUsageFlags();

    let inputBuffer: GpuBufferLike | undefined;
    let outputBuffer: GpuBufferLike | undefined;
    let readBuffer: GpuBufferLike | undefined;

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
      const gpuTimeMs = Math.max(0, nowMs() - startMs);
      throwIfAborted(ctx.signal);

      ctx.reportProgress(clampProgress(0.85), 'Reading back output buffer');
      const mapped = readBuffer!.getMappedRange(0, outputByteLength);
      const rawFloats = new Float32Array(mapped.slice(0));
      readBuffer!.unmap();

      const output = Array.from(rawFloats.subarray(0, payload.outputLength));
      ctx.reportProgress(1, 'WebGPU compute completed');

      return {
        output,
        dispatchCount,
        gpuTimeMs,
      };
    } finally {
      inputBuffer?.destroy?.();
      outputBuffer?.destroy?.();
      readBuffer?.destroy?.();
      if (owned) {
        device.destroy?.();
      }
    }
  }
}
