import { describe, expect, it, vi } from 'vitest';
import type { DeviceCapabilities, TaskRecord } from '@tabgrid/protocol';
import {
  WebGpuComputeExecutor,
  type ExecutorContext,
  type GpuAdapterLike,
  type GpuBufferLike,
  type GpuDeviceLike,
  type GpuLike,
} from '../src/executors/index.js';
import type {
  GpuDeviceLostInfoLike,
  GpuDeviceWithLostLike,
} from '../src/executors/webgpu_compute.js';

interface TrackedBuffer {
  label?: string;
  size: number;
  destroyed: boolean;
  mapped: boolean;
  unmapped: boolean;
  data: ArrayBuffer;
}

interface MockDeviceController {
  device: GpuDeviceWithLostLike;
  buffers: TrackedBuffer[];
  resolveLost: (info?: GpuDeviceLostInfoLike) => void;
  wasDestroyed: () => boolean;
}

function makeCapabilities(): DeviceCapabilities {
  return {
    webgpu: true,
    shaderF16: false,
    maxBufferSize: 1024 * 1024,
    wasmSimd: true,
    cores: 8,
    memoryGb: 16,
    opfs: true,
    wakeLock: false,
    platform: 'macos',
    gpuVendor: 'apple',
    gpuRenderer: 'Apple GPU',
    tags: [],
  };
}

function makeTask(
  payload: Record<string, unknown> = {
    wgsl: '@compute @workgroup_size(4) fn main() {}',
    input: [1, 2, 3, 4],
    outputLength: 4,
    workgroupSize: 4,
  },
): TaskRecord {
  const now = Date.now();
  return {
    id: 'task-recovery-1',
    jobId: 'job-recovery-1',
    key: 'key-recovery-1',
    executor: 'webgpu-compute',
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
  };
}

function makeContext(
  task: TaskRecord,
  signal: AbortSignal = new AbortController().signal,
): ExecutorContext {
  return {
    task,
    capabilities: makeCapabilities(),
    fetchAsset: async () => {
      throw new Error('Unexpected fetchAsset call');
    },
    reportProgress: () => {},
    signal,
  };
}

function createRecoverableMockDevice(options: {
  scale?: number;
  onSubmit?: (ctrl: MockDeviceController) => void;
  onMapAsync?: (ctrl: MockDeviceController) => void;
  failOnBufferIndex?: number;
  throwOnBufferDestroy?: boolean;
  limits?: GpuDeviceLike['limits'];
  abortOnMap?: AbortController;
} = {}): MockDeviceController {
  const scale = options.scale ?? 2;
  const buffers: TrackedBuffer[] = [];
  const bufferMap = new Map<GpuBufferLike, TrackedBuffer>();
  let destroyed = false;
  let lastInput = new Float32Array(0);
  let resolveLostFn: (info: GpuDeviceLostInfoLike) => void = () => {};

  const lost = new Promise<GpuDeviceLostInfoLike>((resolve) => {
    resolveLostFn = resolve;
  });

  const controller: MockDeviceController = {
    device: undefined as unknown as GpuDeviceWithLostLike,
    buffers,
    resolveLost: (info = { reason: 'unknown', message: 'device lost' }) => {
      resolveLostFn(info);
    },
    wasDestroyed: () => destroyed,
  };

  const device: GpuDeviceWithLostLike = {
    lost,
    limits: options.limits,
    queue: {
      writeBuffer: vi.fn((buf, _offset, data) => {
        const entry = bufferMap.get(buf);
        if (!entry) return;
        const view =
          data instanceof ArrayBuffer
            ? new Float32Array(data)
            : new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4);
        lastInput = new Float32Array(view);
      }),
      submit: vi.fn(() => {
        options.onSubmit?.(controller);
      }),
      onSubmittedWorkDone: vi.fn(async () => {}),
    },
    createShaderModule: vi.fn(() => ({
      getCompilationInfo: async () => ({ messages: [] }),
    })),
    createBuffer: vi.fn((desc) => {
      if (
        options.failOnBufferIndex !== undefined &&
        buffers.length === options.failOnBufferIndex
      ) {
        throw new Error('GPUDevice was destroyed during createBuffer');
      }
      const entry: TrackedBuffer = {
        label: desc.label,
        size: desc.size,
        destroyed: false,
        mapped: false,
        unmapped: false,
        data: new ArrayBuffer(desc.size),
      };
      buffers.push(entry);
      const buf: GpuBufferLike = {
        size: desc.size,
        mapAsync: vi.fn(async () => {
          options.onMapAsync?.(controller);
          entry.mapped = true;
          if (options.abortOnMap) {
            options.abortOnMap.abort(new Error('aborted after mapAsync'));
          }
          const out = new Float32Array(entry.data);
          for (let i = 0; i < out.length; i += 1) {
            out[i] = (lastInput[i] ?? 0) * scale;
          }
        }),
        getMappedRange: vi.fn(() => entry.data),
        unmap: vi.fn(() => {
          entry.mapped = false;
          entry.unmapped = true;
        }),
        destroy: vi.fn(() => {
          entry.destroyed = true;
          if (options.throwOnBufferDestroy) {
            throw new Error('destroy failed on lost buffer');
          }
        }),
      };
      bufferMap.set(buf, entry);
      return buf;
    }),
    createComputePipeline: vi.fn(() => ({
      getBindGroupLayout: () => ({}),
    })),
    createBindGroup: vi.fn(() => ({})),
    createCommandEncoder: vi.fn(() => ({
      beginComputePass: () => ({
        setPipeline: () => {},
        setBindGroup: () => {},
        dispatchWorkgroups: () => {},
        end: () => {},
      }),
      copyBufferToBuffer: () => {},
      finish: () => ({}),
    })),
    pushErrorScope: vi.fn(),
    popErrorScope: vi.fn(async () => null),
    destroy: vi.fn(() => {
      destroyed = true;
    }),
  };

  controller.device = device;
  return controller;
}

describe('WebGpuComputeExecutor device-lost recovery & VRAM guards', () => {
  it('caches adapter/device when cacheDevice=true and transparently recreates after device.lost resolves', async () => {
    const dev1 = createRecoverableMockDevice({ scale: 2 });
    const dev2 = createRecoverableMockDevice({ scale: 3 });
    const devices = [dev1, dev2];
    let idx = 0;

    const requestDevice = vi.fn(async () => {
      const ctrl = devices[Math.min(idx, devices.length - 1)]!;
      idx += 1;
      return ctrl.device;
    });
    const requestAdapter = vi.fn(async (): Promise<GpuAdapterLike> => ({
      requestDevice,
    }));
    const gpu: GpuLike = { requestAdapter };

    const executor = new WebGpuComputeExecutor({ gpu, cacheDevice: true });
    expect(executor.hasCachedDevice()).toBe(false);

    const res1 = await executor.execute(makeContext(makeTask()));
    expect(res1.output).toEqual([2, 4, 6, 8]);
    expect(executor.hasCachedDevice()).toBe(true);
    expect(requestAdapter).toHaveBeenCalledTimes(1);
    expect(requestDevice).toHaveBeenCalledTimes(1);
    expect(dev1.wasDestroyed()).toBe(false);
    expect(dev1.buffers).toHaveLength(3);
    expect(dev1.buffers.every((b) => b.destroyed)).toBe(true);

    // Second task reuses cached device without re-acquiring adapter/device.
    const res1b = await executor.execute(makeContext(makeTask()));
    expect(res1b.output).toEqual([2, 4, 6, 8]);
    expect(requestAdapter).toHaveBeenCalledTimes(1);
    expect(requestDevice).toHaveBeenCalledTimes(1);

    // Simulate device loss (e.g. Safari sleep / thermal reset).
    dev1.resolveLost({ reason: 'unknown', message: 'Safari background sleep' });
    await Promise.resolve();
    expect(executor.hasCachedDevice()).toBe(false);

    // Next task transparently acquires fresh adapter & device.
    const res2 = await executor.execute(makeContext(makeTask()));
    expect(res2.output).toEqual([3, 6, 9, 12]);
    expect(executor.hasCachedDevice()).toBe(true);
    expect(requestAdapter).toHaveBeenCalledTimes(2);
    expect(requestDevice).toHaveBeenCalledTimes(2);
    expect(dev2.buffers).toHaveLength(3);
    expect(dev2.buffers.every((b) => b.destroyed)).toBe(true);
  });

  it('invalidates synchronously-resolved device.lost even if execute() is called in the same tick', async () => {
    const dev1 = createRecoverableMockDevice({ scale: 2 });
    const dev2 = createRecoverableMockDevice({ scale: 5 });
    const devices = [dev1, dev2];
    let idx = 0;
    const requestDevice = vi.fn(async () => devices[idx++]!.device);
    const gpu: GpuLike = {
      requestAdapter: vi.fn(async () => ({ requestDevice })),
    };

    const executor = new WebGpuComputeExecutor({ gpu, cacheDevice: true });
    expect((await executor.execute(makeContext(makeTask()))).output).toEqual([2, 4, 6, 8]);

    // Resolve device.lost and call execute() immediately without awaiting microtasks.
    dev1.resolveLost({ reason: 'destroyed', message: 'GPU reset' });
    const res = await executor.execute(makeContext(makeTask()));
    expect(res.output).toEqual([5, 10, 15, 20]);
    expect(requestDevice).toHaveBeenCalledTimes(2);
    expect(dev1.buffers.every((b) => b.destroyed)).toBe(true);
    expect(dev2.buffers.every((b) => b.destroyed)).toBe(true);
  });

  it('retries once cleanly when compute dispatch throws a device-lost / destroyed error and destroys all buffers', async () => {
    const dev1 = createRecoverableMockDevice({
      onSubmit: () => {
        throw new Error('Cannot submit to destroyed device');
      },
    });
    const dev2 = createRecoverableMockDevice({ scale: 4 });
    const devices = [dev1, dev2];
    let idx = 0;

    const requestDevice = vi.fn(async () => devices[idx++]!.device);
    const gpu: GpuLike = {
      requestAdapter: vi.fn(async () => ({ requestDevice })),
    };

    const executor = new WebGpuComputeExecutor({ gpu, cacheDevice: true });
    const res = await executor.execute(makeContext(makeTask()));

    expect(res.output).toEqual([4, 8, 12, 16]);
    expect(requestDevice).toHaveBeenCalledTimes(2);
    expect(dev1.wasDestroyed()).toBe(true);
    expect(dev1.buffers).toHaveLength(3);
    expect(dev1.buffers.every((b) => b.destroyed)).toBe(true);
    expect(dev2.buffers).toHaveLength(3);
    expect(dev2.buffers.every((b) => b.destroyed)).toBe(true);
    expect(executor.hasCachedDevice()).toBe(true);
  });

  it('detects mid-flight device.lost resolution during execution and retries cleanly', async () => {
    const dev1 = createRecoverableMockDevice({
      onMapAsync: (ctrl) => {
        ctrl.resolveLost({ reason: 'unknown', message: 'thermal throttling reset' });
      },
    });
    const dev2 = createRecoverableMockDevice({ scale: 7 });
    const devices = [dev1, dev2];
    let idx = 0;

    const executor = new WebGpuComputeExecutor({
      gpu: {
        requestAdapter: vi.fn(async () => ({
          requestDevice: vi.fn(async () => devices[idx++]!.device),
        })),
      },
      cacheDevice: true,
    });

    const res = await executor.execute(makeContext(makeTask()));
    expect(res.output).toEqual([7, 14, 21, 28]);
    expect(dev1.wasDestroyed()).toBe(true);
    expect(dev1.buffers.every((b) => b.destroyed)).toBe(true);
    expect(dev2.buffers.every((b) => b.destroyed)).toBe(true);
  });

  it('does not retry when ctx.signal is aborted during a device-lost failure', async () => {
    const controller = new AbortController();
    const dev1 = createRecoverableMockDevice({
      onSubmit: () => {
        controller.abort(new Error('task cancelled'));
        throw new Error('GPUDevice was lost');
      },
    });
    const requestDevice = vi.fn(async () => dev1.device);
    const executor = new WebGpuComputeExecutor({
      gpu: {
        requestAdapter: vi.fn(async () => ({ requestDevice })),
      },
      cacheDevice: true,
    });

    await expect(
      executor.execute(makeContext(makeTask(), controller.signal)),
    ).rejects.toThrow(/GPUDevice was lost/);
    expect(requestDevice).toHaveBeenCalledTimes(1);
    expect(dev1.wasDestroyed()).toBe(true);
    expect(executor.hasCachedDevice()).toBe(false);
    expect(dev1.buffers.every((b) => b.destroyed)).toBe(true);
  });

  it('fails after one retry if both devices fail with device-lost errors and leaks zero buffers', async () => {
    const dev1 = createRecoverableMockDevice({
      onSubmit: () => {
        throw new Error('Device is lost');
      },
    });
    const dev2 = createRecoverableMockDevice({
      onSubmit: () => {
        throw new Error('Device is lost again');
      },
    });
    const devices = [dev1, dev2];
    let idx = 0;

    const requestDevice = vi.fn(async () => devices[idx++]!.device);
    const executor = new WebGpuComputeExecutor({
      gpu: {
        requestAdapter: vi.fn(async () => ({ requestDevice })),
      },
      cacheDevice: true,
    });

    await expect(executor.execute(makeContext(makeTask()))).rejects.toThrow(
      /Device is lost again/,
    );
    expect(requestDevice).toHaveBeenCalledTimes(2);
    expect(dev1.wasDestroyed()).toBe(true);
    expect(dev2.wasDestroyed()).toBe(true);
    expect(executor.hasCachedDevice()).toBe(false);
    expect(dev1.buffers.every((b) => b.destroyed)).toBe(true);
    expect(dev2.buffers.every((b) => b.destroyed)).toBe(true);
  });

  it('supports resetDevice() and destroyDevice() cleanup helpers including in-flight acquisition', async () => {
    const dev1 = createRecoverableMockDevice({ scale: 2 });
    const dev2 = createRecoverableMockDevice({ scale: 6 });
    const devices = [dev1, dev2];
    let idx = 0;

    const requestDevice = vi.fn(async () => devices[idx++]!.device);
    const executor = new WebGpuComputeExecutor({
      gpu: {
        requestAdapter: vi.fn(async () => ({ requestDevice })),
      },
      cacheDevice: true,
    });

    await executor.execute(makeContext(makeTask()));
    expect(executor.hasCachedDevice()).toBe(true);

    executor.resetDevice();
    expect(executor.hasCachedDevice()).toBe(false);
    expect(dev1.wasDestroyed()).toBe(true);

    // Next execution creates dev2, then destroyDevice() cleans it up too.
    const res2 = await executor.execute(makeContext(makeTask()));
    expect(res2.output).toEqual([6, 12, 18, 24]);
    expect(requestDevice).toHaveBeenCalledTimes(2);
    executor.destroyDevice();
    expect(executor.hasCachedDevice()).toBe(false);
    expect(dev2.wasDestroyed()).toBe(true);

    // Calling resetDevice() while requestDevice is in-flight prevents stale caching.
    let resolveInFlight!: (dev: GpuDeviceLike) => void;
    const staleDev = createRecoverableMockDevice({ scale: 9 });
    const freshDev = createRecoverableMockDevice({ scale: 10 });
    let call = 0;
    const raceExecutor = new WebGpuComputeExecutor({
      gpu: {
        requestAdapter: vi.fn(async () => ({
          requestDevice: vi.fn(async () => {
            call += 1;
            if (call === 1) {
              return new Promise<GpuDeviceLike>((resolve) => {
                resolveInFlight = resolve;
              });
            }
            return freshDev.device;
          }),
        })),
      },
      cacheDevice: true,
    });

    const pendingTask = raceExecutor.execute(makeContext(makeTask()));
    // Let requestAdapter resolve so requestDevice is in flight.
    await Promise.resolve();
    await Promise.resolve();
    raceExecutor.resetDevice();
    resolveInFlight(staleDev.device);

    const raceRes = await pendingTask;
    expect(raceRes.output).toEqual([10, 20, 30, 40]);
    expect(staleDev.wasDestroyed()).toBe(true);
    expect(raceExecutor.hasCachedDevice()).toBe(true);
  });

  it('enforces maxBufferSize and maxStorageBufferBindingSize VRAM guards and cleans up partial buffers', async () => {
    const devLimitedBuffer = createRecoverableMockDevice({
      limits: { maxBufferSize: 8 },
    });
    const execBufferLimit = new WebGpuComputeExecutor({
      gpu: {
        requestAdapter: vi.fn(async () => ({
          requestDevice: vi.fn(async () => devLimitedBuffer.device),
        })),
      },
      cacheDevice: true,
    });
    await expect(
      execBufferLimit.execute(makeContext(makeTask())),
    ).rejects.toThrow(/maxBufferSize/);
    expect(devLimitedBuffer.buffers).toHaveLength(0);
    // Deterministic limit error does not invalidate healthy cached device.
    expect(execBufferLimit.hasCachedDevice()).toBe(true);

    const devLimitedStorage = createRecoverableMockDevice({
      limits: { maxStorageBufferBindingSize: 8 },
    });
    const execStorageLimit = new WebGpuComputeExecutor({
      gpu: {
        requestAdapter: vi.fn(async () => ({
          requestDevice: vi.fn(async () => devLimitedStorage.device),
        })),
      },
    });
    await expect(
      execStorageLimit.execute(makeContext(makeTask())),
    ).rejects.toThrow(/maxStorageBufferBindingSize/);
    expect(devLimitedStorage.buffers).toHaveLength(0);
    expect(devLimitedStorage.wasDestroyed()).toBe(true);

    // Partial createBuffer failure still destroys previously created buffers even if destroy() throws.
    const devPartialFail = createRecoverableMockDevice({
      failOnBufferIndex: 2,
      throwOnBufferDestroy: true,
    });
    const devRetryOk = createRecoverableMockDevice({ scale: 3 });
    const devs = [devPartialFail, devRetryOk];
    let idx = 0;
    const partialExec = new WebGpuComputeExecutor({
      gpu: {
        requestAdapter: vi.fn(async () => ({
          requestDevice: vi.fn(async () => devs[idx++]!.device),
        })),
      },
      cacheDevice: true,
    });
    const res = await partialExec.execute(makeContext(makeTask()));
    expect(res.output).toEqual([3, 6, 9, 12]);
    expect(devPartialFail.buffers).toHaveLength(2);
    expect(devPartialFail.buffers.every((b) => b.destroyed)).toBe(true);
    expect(devRetryOk.buffers).toHaveLength(3);
    expect(devRetryOk.buffers.every((b) => b.destroyed)).toBe(true);

    // Abort after mapAsync unmaps and destroys readBuffer cleanly.
    const abortCtrl = new AbortController();
    const devAbortMapped = createRecoverableMockDevice({ abortOnMap: abortCtrl });
    const abortExec = new WebGpuComputeExecutor({
      gpu: {
        requestAdapter: vi.fn(async () => ({
          requestDevice: vi.fn(async () => devAbortMapped.device),
        })),
      },
    });
    await expect(
      abortExec.execute(makeContext(makeTask(), abortCtrl.signal)),
    ).rejects.toThrow(/aborted after mapAsync/);
    expect(devAbortMapped.buffers).toHaveLength(3);
    expect(devAbortMapped.buffers[2]!.unmapped).toBe(true);
    expect(devAbortMapped.buffers.every((b) => b.destroyed)).toBe(true);
  });
});
