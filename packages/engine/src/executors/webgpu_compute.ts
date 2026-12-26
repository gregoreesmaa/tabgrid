import {
  clampProgress,
  nowMs,
  throwIfAborted,
  type ExecutorContext,
  type TaskExecutor,
} from './types.js';

/** Minimal structural WebGPU types so this compiles cleanly without @webgpu/types. */
export interface GpuBufferLike {
  size?: number;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy?(): void;
}

export interface GpuCompilationMessageLike {
  type: 'error' | 'warning' | 'info' | string;
  message: string;
  lineNum?: number;
  linePos?: number;
}

export interface GpuShaderModuleLike {
  getCompilationInfo?(): Promise<{ messages: GpuCompilationMessageLike[] }>;
}

export interface GpuComputePipelineLike {
  getBindGroupLayout(index: number): unknown;
}

export interface GpuBindGroupLike {}

export interface GpuComputePassEncoderLike {
  setPipeline(pipeline: GpuComputePipelineLike): void;
  setBindGroup(index: number, bindGroup: GpuBindGroupLike): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export interface GpuCommandEncoderLike {
  beginComputePass(): GpuComputePassEncoderLike;
  copyBufferToBuffer(
    source: GpuBufferLike,
    sourceOffset: number,
    destination: GpuBufferLike,
    destinationOffset: number,
    size: number,
  ): void;
  finish(): unknown;
}

export interface GpuQueueLike {
  writeBuffer(
    buffer: GpuBufferLike,
    bufferOffset: number,
    data: ArrayBufferView | ArrayBuffer,
    dataOffset?: number,
    size?: number,
  ): void;
  submit(commandBuffers: unknown[]): void;
  onSubmittedWorkDone?(): Promise<void>;
}

export interface GpuDeviceLike {
  queue: GpuQueueLike;
  createBuffer(descriptor: { size: number; usage: number; label?: string }): GpuBufferLike;
  createShaderModule(descriptor: { code: string; label?: string }): GpuShaderModuleLike;
  createComputePipeline(descriptor: {
    layout: 'auto' | unknown;
    compute: { module: GpuShaderModuleLike; entryPoint?: string };
    label?: string;
  }): GpuComputePipelineLike;
  createBindGroup(descriptor: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: GpuBufferLike } }>;
    label?: string;
  }): GpuBindGroupLike;
  createCommandEncoder(descriptor?: { label?: string }): GpuCommandEncoderLike;
  destroy?(): void;
}

export interface GpuAdapterLike {
  requestDevice(descriptor?: unknown): Promise<GpuDeviceLike>;
}

export interface GpuLike {
  requestAdapter(options?: unknown): Promise<GpuAdapterLike | null>;
}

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

  const outputLength =
    raw.outputLength === undefined ? raw.input.length : raw.outputLength;
  if (
    typeof outputLength !== 'number' ||
    !Number.isInteger(outputLength) ||
    outputLength <= 0
  ) {
    throw new Error('webgpu-compute payload "outputLength" must be a positive integer');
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
    if (!adapter) {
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

      const dispatchCount = Math.max(
        1,
        Math.ceil(payload.outputLength / payload.workgroupSize),
      );

      ctx.reportProgress(
        clampProgress(0.5),
        `Dispatching ${dispatchCount} workgroup(s)`,
      );

      const startMs = nowMs();
      const encoder = device.createCommandEncoder({ label: 'tabgrid-encoder' });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(dispatchCount);
      pass.end();
      encoder.copyBufferToBuffer(outputBuffer, 0, readBuffer, 0, outputByteLength);
      device.queue.submit([encoder.finish()]);

      if (typeof device.queue.onSubmittedWorkDone === 'function') {
        await device.queue.onSubmittedWorkDone();
      }

      await readBuffer.mapAsync(mapModeRead(), 0, outputByteLength);
      const gpuTimeMs = Math.max(0, nowMs() - startMs);
      throwIfAborted(ctx.signal);

      ctx.reportProgress(clampProgress(0.85), 'Reading back output buffer');
      const mapped = readBuffer.getMappedRange(0, outputByteLength);
      const rawFloats = new Float32Array(mapped.slice(0));
      readBuffer.unmap();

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
