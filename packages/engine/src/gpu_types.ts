/**
 * Unified minimal structural WebGPU types shared by capability probing
 * (`capabilities.ts`) and compute execution (`executors/webgpu_compute.ts`)
 * so `@tabgrid/engine` compiles cleanly without `@webgpu/types`.
 */

export interface GpuAdapterInfoLike {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
}

export interface GpuLimitsLike {
  maxBufferSize?: number;
  maxStorageBufferBindingSize?: number;
  maxComputeWorkgroupsPerDimension?: number;
}

export interface GpuFeaturesLike {
  has(feature: string): boolean;
}

export interface GpuBufferLike {
  size?: number;
  mapAsync?(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange?(offset?: number, size?: number): ArrayBuffer;
  unmap?(): void;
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

export interface GpuComputePassLike {
  setPipeline(pipeline: GpuComputePipelineLike): void;
  setBindGroup(index: number, bindGroup: GpuBindGroupLike): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export type GpuComputePassEncoderLike = GpuComputePassLike;

export interface GpuCommandEncoderLike {
  beginComputePass(): GpuComputePassLike;
  copyBufferToBuffer?(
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
  limits?: GpuLimitsLike;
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
  pushErrorScope?(filter: 'validation' | 'out-of-memory' | 'internal'): void;
  popErrorScope?(): Promise<{ message?: string } | null>;
  destroy?(): void;
}

export interface GpuAdapterLike {
  features?: GpuFeaturesLike;
  limits?: GpuLimitsLike;
  info?: GpuAdapterInfoLike;
  requestAdapterInfo?(): Promise<GpuAdapterInfoLike>;
  requestDevice?(descriptor?: unknown): Promise<GpuDeviceLike>;
}

export interface GpuLike {
  requestAdapter(options?: unknown): Promise<GpuAdapterLike | null>;
}
