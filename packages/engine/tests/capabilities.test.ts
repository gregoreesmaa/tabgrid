import { afterEach, describe, expect, it, vi } from 'vitest';
import type { AssetRef, DeviceCapabilities } from '@tabgrid/protocol';
import {
  CONSTRAINED_LINUX_MAX_ASSET_BYTES,
  IOS_IPAD_MEMORY_CAP_GB,
  IOS_IPHONE_MEMORY_CAP_GB,
  IOS_MAX_ASSET_BYTES,
  benchmarkCpuGflops,
  benchmarkGpuGflops,
  computeRobustMedian,
  formatDeviceSummary,
  isConstrainedBrowser,
  isConstrainedLinuxBrowser,
  probeCapabilities,
  resolveBrowserMaxAssetBytes,
  type GpuAdapterLike
} from '../src/capabilities.js';
import { OpfsAssetCache } from '../src/opfs_cache.js';
import { WakeLockManager, ScreenWakeLock } from '../src/wake_lock.js';
import {
  GoalProgressTracker,
  TelemetryTracker,
  getCachedBrowserBattery,
  resetBrowserBatteryCache,
  sampleBrowserBattery
} from '../src/telemetry.js';

const originalNavigatorDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
const originalDocumentDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'document');
const originalWindowDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'window');
const originalAudioContextDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'AudioContext');
const originalWebkitAudioContextDescriptor = Object.getOwnPropertyDescriptor(
  globalThis,
  'webkitAudioContext'
);

function setMockNavigator(value: unknown): void {
  Object.defineProperty(globalThis, 'navigator', {
    value,
    configurable: true,
    writable: true
  });
}

function setMockDocument(value: unknown): void {
  Object.defineProperty(globalThis, 'document', {
    value,
    configurable: true,
    writable: true
  });
}

function setMockWindow(value: unknown): void {
  Object.defineProperty(globalThis, 'window', {
    value,
    configurable: true,
    writable: true
  });
}

function restoreGlobals(): void {
  if (originalNavigatorDescriptor) {
    Object.defineProperty(globalThis, 'navigator', originalNavigatorDescriptor);
  } else {
    delete (globalThis as Record<string, unknown>).navigator;
  }
  if (originalDocumentDescriptor) {
    Object.defineProperty(globalThis, 'document', originalDocumentDescriptor);
  } else {
    delete (globalThis as Record<string, unknown>).document;
  }
  if (originalWindowDescriptor) {
    Object.defineProperty(globalThis, 'window', originalWindowDescriptor);
  } else {
    delete (globalThis as Record<string, unknown>).window;
  }
  if (originalAudioContextDescriptor) {
    Object.defineProperty(globalThis, 'AudioContext', originalAudioContextDescriptor);
  } else {
    delete (globalThis as Record<string, unknown>).AudioContext;
  }
  if (originalWebkitAudioContextDescriptor) {
    Object.defineProperty(globalThis, 'webkitAudioContext', originalWebkitAudioContextDescriptor);
  } else {
    delete (globalThis as Record<string, unknown>).webkitAudioContext;
  }
  vi.useRealTimers();
}

async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function createMockGpuAdapter(opts: {
  shaderF16?: boolean;
  maxBufferSize?: number;
  useRequestAdapterInfo?: boolean;
  vendor?: string;
  description?: string;
  architecture?: string;
  workDoneDelayMs?: number;
  destroySpy?: ReturnType<typeof vi.fn>;
} = {}): GpuAdapterLike {
  const destroySpy = opts.destroySpy ?? vi.fn();
  const features = new Set<string>(opts.shaderF16 ? ['shader-f16'] : []);
  const info = {
    vendor: opts.vendor ?? 'apple',
    description: opts.description ?? 'Apple M3 Pro',
    architecture: opts.architecture ?? 'metal-3'
  };

  return {
    features: { has: (name: string) => features.has(name) },
    limits: { maxBufferSize: opts.maxBufferSize ?? 2_147_483_648 },
    ...(opts.useRequestAdapterInfo
      ? { requestAdapterInfo: vi.fn().mockResolvedValue(info) }
      : { info }),
    requestDevice: vi.fn().mockResolvedValue({
      queue: {
        writeBuffer: vi.fn(),
        submit: vi.fn(),
        onSubmittedWorkDone: vi.fn(async () => {
          if (opts.workDoneDelayMs && opts.workDoneDelayMs > 0) {
            await new Promise((resolve) => setTimeout(resolve, opts.workDoneDelayMs));
          }
        })
      },
      createShaderModule: vi.fn().mockReturnValue({}),
      createBuffer: vi.fn().mockReturnValue({ destroy: destroySpy }),
      createComputePipeline: vi.fn().mockReturnValue({
        getBindGroupLayout: vi.fn().mockReturnValue({})
      }),
      createBindGroup: vi.fn().mockReturnValue({}),
      createCommandEncoder: vi.fn().mockReturnValue({
        beginComputePass: vi.fn().mockReturnValue({
          setPipeline: vi.fn(),
          setBindGroup: vi.fn(),
          dispatchWorkgroups: vi.fn(),
          end: vi.fn()
        }),
        finish: vi.fn().mockReturnValue({})
      }),
      destroy: destroySpy
    })
  };
}

function createMockOpfsStorage() {
  const files = new Map<string, ArrayBuffer>();

  const dir = {
    async getDirectoryHandle() {
      return dir;
    },
    async getFileHandle(name: string, options?: { create?: boolean }) {
      if (!files.has(name)) {
        if (!options?.create) {
          throw new DOMException(`File not found: ${name}`, 'NotFoundError');
        }
        files.set(name, new ArrayBuffer(0));
      }
      return {
        kind: 'file' as const,
        async getFile() {
          const data = files.get(name)!;
          return {
            size: data.byteLength,
            async arrayBuffer() {
              return data.slice(0);
            }
          };
        },
        async createWritable() {
          let pending = new ArrayBuffer(0);
          return {
            async write(chunk: ArrayBuffer | Uint8Array) {
              if (chunk instanceof Uint8Array) {
                pending = chunk.buffer.slice(chunk.byteOffset, chunk.byteOffset + chunk.byteLength);
              } else {
                pending = chunk.slice(0);
              }
            },
            async close() {
              files.set(name, pending);
            }
          };
        }
      };
    },
    async removeEntry(name: string) {
      files.delete(name);
    },
    async *entries() {
      for (const name of files.keys()) {
        yield [name, await dir.getFileHandle(name)] as const;
      }
    }
  };

  return {
    files,
    storage: {
      getDirectory: vi.fn().mockResolvedValue(dir),
      estimate: vi.fn().mockResolvedValue({
        quota: 20 * 1024 ** 3,
        usage: 1.8 * 1024 ** 3
      })
    }
  };
}

function createMockEventTarget() {
  const listeners = new Map<string, Set<() => void>>();
  return {
    addEventListener(type: string, listener: () => void) {
      let set = listeners.get(type);
      if (!set) {
        set = new Set();
        listeners.set(type, set);
      }
      set.add(listener);
    },
    removeEventListener(type: string, listener: () => void) {
      listeners.get(type)?.delete(listener);
    },
    dispatch(type: string) {
      for (const listener of [...(listeners.get(type) ?? [])]) {
        listener();
      }
    },
    listenerCount(type: string) {
      return listeners.get(type)?.size ?? 0;
    }
  };
}

afterEach(() => {
  restoreGlobals();
  vi.restoreAllMocks();
});

describe('capabilities', () => {
  it('probes full GPU, NPU, CPU, RAM, disk, OPFS, WakeLock, and tags', async () => {
    const adapter = createMockGpuAdapter({
      shaderF16: true,
      maxBufferSize: 4_294_967_296,
      vendor: 'apple',
      description: 'Apple M3 Max'
    });
    const opfs = createMockOpfsStorage();

    setMockNavigator({
      hardwareConcurrency: 14,
      deviceMemory: 16,
      platform: 'MacIntel',
      userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5)',
      gpu: { requestAdapter: vi.fn().mockResolvedValue(adapter) },
      ml: { createContext: vi.fn().mockResolvedValue({}) },
      storage: opfs.storage,
      wakeLock: { request: vi.fn() }
    });

    const caps = await probeCapabilities({
      tags: ['studio', 'desk', 'studio', ''],
      runBenchmark: false
    });

    expect(caps.webgpu).toBe(true);
    expect(caps.shaderF16).toBe(true);
    expect(caps.maxBufferSize).toBe(4_294_967_296);
    expect(caps.gpuVendor).toBe('apple');
    expect(caps.gpuRenderer).toBe('Apple M3 Max');
    expect(caps.npu).toBe(true);
    expect(caps.npuBackend).toBe('webnn-npu');
    expect(caps.cores).toBe(14);
    expect(caps.memoryGb).toBe(16);
    expect(caps.platform).toBe('macos');
    expect(caps.wasmSimd).toBe(true);
    expect(caps.opfs).toBe(true);
    expect(caps.wakeLock).toBe(true);
    expect(caps.diskQuotaBytes).toBe(20 * 1024 ** 3);
    expect(caps.diskAvailableBytes).toBeCloseTo(18.2 * 1024 ** 3, -3);
    expect(caps.cpuGflops).toBe(0);
    expect(caps.gpuGflops).toBe(0);
    expect(caps.tags).toEqual(['studio', 'desk']);
  });

  it('falls back to requestAdapterInfo() when adapter.info is omitted', async () => {
    const adapter = createMockGpuAdapter({
      shaderF16: false,
      useRequestAdapterInfo: true,
      vendor: 'nvidia',
      description: '',
      architecture: 'ada-lovelace'
    });

    setMockNavigator({
      hardwareConcurrency: 8,
      platform: 'Win32',
      gpu: { requestAdapter: vi.fn().mockResolvedValue(adapter) }
    });

    const caps = await probeCapabilities({ runBenchmark: false });

    expect(caps.webgpu).toBe(true);
    expect(caps.shaderF16).toBe(false);
    expect(caps.gpuVendor).toBe('nvidia');
    expect(caps.gpuRenderer).toBe('ada-lovelace');
    expect(caps.platform).toBe('windows');
    expect(caps.memoryGb).toBe(0);
    expect(caps.opfs).toBe(false);
    expect(caps.wakeLock).toBe(false);
  });

  it('handles throwing GPU, NPU, and storage APIs gracefully', async () => {
    setMockNavigator({
      hardwareConcurrency: 0,
      platform: 'Linux x86_64',
      gpu: { requestAdapter: vi.fn().mockRejectedValue(new Error('no gpu')) },
      ml: { createContext: vi.fn().mockRejectedValue(new Error('no npu')) },
      storage: {
        estimate: vi.fn().mockRejectedValue(new Error('denied')),
        getDirectory: vi.fn()
      }
    });

    const caps = await probeCapabilities({ runBenchmark: false });

    expect(caps.webgpu).toBe(false);
    expect(caps.npu).toBe(false);
    expect(caps.npuBackend).toBe('');
    expect(caps.cores).toBe(1);
    expect(caps.diskQuotaBytes).toBe(0);
    expect(caps.diskAvailableBytes).toBe(0);
    expect(caps.platform).toBe('linux');
  });

  it('normalizes android, ios, iPadOS, and unknown platforms', async () => {
    setMockNavigator({
      userAgent: 'Mozilla/5.0 (Linux; Android 14; Pixel 8)',
      platform: 'Linux armv8l'
    });
    expect((await probeCapabilities({ runBenchmark: false })).platform).toBe('android');

    setMockNavigator({
      userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)',
      platform: 'iPhone'
    });
    const iphoneCaps = await probeCapabilities({ runBenchmark: false });
    expect(iphoneCaps.platform).toBe('ios');
    expect(iphoneCaps.memoryGb).toBe(IOS_IPHONE_MEMORY_CAP_GB);
    expect(iphoneCaps.memoryGb).toBeLessThanOrEqual(1.0);
    expect(iphoneCaps.maxAssetBytes).toBe(IOS_MAX_ASSET_BYTES);
    expect(iphoneCaps.tags).toContain('ios');

    setMockNavigator({
      userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)',
      platform: 'MacIntel',
      maxTouchPoints: 5
    });
    const ipadCaps = await probeCapabilities({ runBenchmark: false, tags: ['webgpu-tab'] });
    expect(ipadCaps.platform).toBe('ios');
    expect(ipadCaps.memoryGb).toBe(IOS_IPAD_MEMORY_CAP_GB);
    expect(ipadCaps.memoryGb).toBeLessThanOrEqual(1.0);
    expect(ipadCaps.maxAssetBytes).toBe(32 * 1024 * 1024);
    expect(ipadCaps.tags).toEqual(['webgpu-tab', 'ios']);

    // Even if an iOS runtime reports an inflated deviceMemory, cap it to Safari's Jetsam ceiling.
    setMockNavigator({
      userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)',
      platform: 'MacIntel',
      maxTouchPoints: 5,
      deviceMemory: 16
    });
    const clampedIpadCaps = await probeCapabilities({ runBenchmark: false });
    expect(clampedIpadCaps.memoryGb).toBe(1.0);
    expect(clampedIpadCaps.maxAssetBytes).toBe(32 * 1024 * 1024);

    // Desktop macOS (maxTouchPoints = 0) stays uncapped and leaves maxAssetBytes undefined.
    setMockNavigator({
      userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)',
      platform: 'MacIntel',
      maxTouchPoints: 0,
      deviceMemory: 8
    });
    const macCaps = await probeCapabilities({ runBenchmark: false });
    expect(macCaps.platform).toBe('macos');
    expect(macCaps.memoryGb).toBe(8);
    expect(macCaps.maxAssetBytes).toBeUndefined();
    expect(macCaps.tags).not.toContain('ios');

    // Steam Deck / constrained Linux browser caps maxAssetBytes to 48 MB.
    setMockNavigator({
      userAgent: 'Mozilla/5.0 (X11; Linux x86_64; SteamOS) AppleWebKit/537.36 Chrome/130.0.0.0',
      platform: 'Linux x86_64',
      deviceMemory: 8
    });
    const steamOsCaps = await probeCapabilities({ runBenchmark: false });
    expect(steamOsCaps.platform).toBe('linux');
    expect(steamOsCaps.maxAssetBytes).toBe(CONSTRAINED_LINUX_MAX_ASSET_BYTES);
    expect(isConstrainedBrowser(steamOsCaps)).toBe(true);
    expect(resolveBrowserMaxAssetBytes(steamOsCaps)).toBe(48 * 1024 * 1024);

    // Linux with deviceMemory <= 4 is also capped at 48 MB.
    setMockNavigator({
      userAgent: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36',
      platform: 'Linux x86_64',
      deviceMemory: 4
    });
    const lowMemLinuxCaps = await probeCapabilities({ runBenchmark: false });
    expect(lowMemLinuxCaps.maxAssetBytes).toBe(48 * 1024 * 1024);

    // Linux with WebGPU benchmark < 100 GFLOPS (e.g. Steam Deck 9.7 GFLOPS) caps at 48 MB,
    // while strong Linux desktop (>= 100 GFLOPS, deviceMemory > 4) stays unbounded.
    expect(
      isConstrainedLinuxBrowser({
        platform: 'linux',
        memoryGb: 8,
        webgpu: true,
        gpuGflops: 9.7
      })
    ).toBe(true);
    expect(
      isConstrainedLinuxBrowser({
        platform: 'linux',
        memoryGb: 8,
        webgpu: true,
        gpuGflops: 450
      })
    ).toBe(false);

    // Real probeCapabilities with mocked slow WebGPU (< 100 GFLOPS) on Linux sets maxAssetBytes = 48 MB.
    const slowLinuxAdapter = createMockGpuAdapter({
      shaderF16: true,
      description: 'AMD Custom GPU 0405',
      workDoneDelayMs: 120
    });
    setMockNavigator({
      hardwareConcurrency: 8,
      deviceMemory: 8,
      platform: 'Linux x86_64',
      userAgent: 'Mozilla/5.0 (X11; Linux x86_64)',
      gpu: { requestAdapter: vi.fn().mockResolvedValue(slowLinuxAdapter) }
    });
    const slowLinuxCaps = await probeCapabilities({ runBenchmark: true, benchmarkMs: 10 });
    expect(slowLinuxCaps.platform).toBe('linux');
    expect(slowLinuxCaps.gpuGflops).toBeLessThan(100);
    expect(slowLinuxCaps.maxAssetBytes).toBe(48 * 1024 * 1024);

    setMockNavigator({});
    expect((await probeCapabilities({ runBenchmark: false })).platform).toBe('unknown');
  });

  it('runs CPU and GPU FLOPS micro-benchmarks when enabled', async () => {
    const destroySpy = vi.fn();
    const adapter = createMockGpuAdapter({
      shaderF16: true,
      workDoneDelayMs: 5,
      destroySpy
    });

    setMockNavigator({
      hardwareConcurrency: 4,
      platform: 'MacIntel',
      gpu: { requestAdapter: vi.fn().mockResolvedValue(adapter) }
    });

    const caps = await probeCapabilities({ runBenchmark: true, benchmarkMs: 10 });
    expect(caps.cpuGflops).toBeGreaterThan(0);
    expect(caps.gpuGflops).toBeGreaterThan(0);
    expect(destroySpy).toHaveBeenCalled();

    expect(benchmarkCpuGflops(0)).toBe(0);
    expect(await benchmarkGpuGflops(null, 10)).toBe(0);

    const failingAdapter: GpuAdapterLike = {
      requestDevice: vi.fn().mockRejectedValue(new Error('device lost'))
    };
    expect(await benchmarkGpuGflops(failingAdapter, 10)).toBe(0);

    // Validation error scope returns 0 instead of bogus GFLOPS.
    const pushErrorScope = vi.fn();
    const popErrorScope = vi.fn().mockResolvedValue({ message: 'bad shader' });
    const scopedAdapter = createMockGpuAdapter({ shaderF16: true });
    const origRequestDevice = scopedAdapter.requestDevice!;
    scopedAdapter.requestDevice = vi.fn(async () => {
      const dev = await origRequestDevice();
      dev.pushErrorScope = pushErrorScope;
      dev.popErrorScope = popErrorScope;
      return dev;
    });
    expect(await benchmarkGpuGflops(scopedAdapter, 10)).toBe(0);
    expect(pushErrorScope).toHaveBeenCalledWith('validation');
    expect(popErrorScope).toHaveBeenCalledTimes(1);
  });

  it('computeRobustMedian rejects 10x GC spike and fast timer-clamp outliers cleanly', () => {
    // 7-trial CPU case with a 10x slower GC pause (1.0 vs ~10.1)
    expect(computeRobustMedian([10.1, 10.2, 10.0, 1.0, 10.3, 10.1, 10.2])).toBeCloseTo(10.1, 5);
    // 5-trial GPU case with both a 10x slow GC outlier and a 10x fast timer-clamp outlier
    expect(computeRobustMedian([1.0, 10.0, 10.1, 10.2, 100.0])).toBeCloseTo(10.1, 5);
    // Edge cases: empty, non-positive/NaN, 1, 2, 3, and even-length arrays
    expect(computeRobustMedian([])).toBe(0);
    expect(computeRobustMedian([0, -5, Number.NaN, Number.POSITIVE_INFINITY])).toBe(0);
    expect(computeRobustMedian([4.2])).toBeCloseTo(4.2, 5);
    expect(computeRobustMedian([4.0, 6.0])).toBeCloseTo(5.0, 5);
    expect(computeRobustMedian([1.0, 5.0, 50.0])).toBeCloseTo(5.0, 5);
    expect(computeRobustMedian([1.0, 10.0, 12.0, 100.0])).toBeCloseTo(11.0, 5);
  });

  it('benchmarkCpuGflops computes exact 2*M*N*K Float32 GEMM FLOPs, rejects outlier trials, and achieves low CV (< 20%) across 3 real runs', () => {
    // Deterministic synthetic clock: 7 timed rounds with a 10x slow GC spike (0.1 ms)
    // and a 10x fast spike (0.001 ms) around nominal 0.01 ms rounds.
    const roundDurationsMs = [0.01, 0.1, 0.01, 0.001, 0.01, 0.01, 0.01];
    const makeFakeClock = () => {
      let t = 0;
      let step = 0;
      return (): number => {
        const idx = Math.floor(step / 2);
        const isEnd = step % 2 === 1;
        step++;
        if (isEnd) {
          t += roundDurationsMs[idx] ?? 0.01;
        }
        return t;
      };
    };

    // Default Float32 GEMM kernel: 2 batches * 2 * 32^3 = 131,072 FLOPs in 0.01 ms (1e-5 s) = 13.1072 -> 13.11 GFLOPS
    const gemmGflops = benchmarkCpuGflops({
      warmupRounds: 0,
      rounds: 7,
      batchesPerRound: 2,
      matrixSize: 32,
      nowMs: makeFakeClock()
    });
    expect(gemmGflops).toBe(13.11);

    // Legacy innerIters compatibility: 5 * 64 * 32 = 10,240 FLOPs in 0.01 ms (1e-5 s) = 1.024 -> 1.02 GFLOPS
    const legacyFmaGflops = benchmarkCpuGflops({
      warmupRounds: 0,
      rounds: 7,
      batchesPerRound: 5,
      innerIters: 64,
      nowMs: makeFakeClock()
    });
    expect(legacyFmaGflops).toBe(1.02);

    // Real repeatability test: 3 consecutive default calls must have CV < 20%.
    const runs = [benchmarkCpuGflops(), benchmarkCpuGflops(), benchmarkCpuGflops()];
    for (const r of runs) {
      expect(r).toBeGreaterThan(0);
    }
    const mean = runs.reduce((acc, v) => acc + v, 0) / runs.length;
    const variance = runs.reduce((acc, v) => acc + (v - mean) ** 2, 0) / runs.length;
    const cv = Math.sqrt(variance) / mean;
    expect(cv).toBeLessThan(0.2);
  });

  it('benchmarkGpuGflops runs Safari-safe tiled GEMM WGSL (2*M*N*K FLOPs), auto-scales submits, clamps sub-ms timers, and destroys all buffers', async () => {
    const dispatchesPerSubmitLog: number[] = [];
    const dispatchCoords: Array<[number, number, number | undefined]> = [];
    const bufferDestroys: ReturnType<typeof vi.fn>[] = [];
    const deviceDestroy = vi.fn();
    let capturedWgsl = '';

    const adapter: GpuAdapterLike = {
      limits: { maxBufferSize: 2_147_483_648 },
      requestDevice: vi.fn().mockResolvedValue({
        queue: {
          writeBuffer: vi.fn(),
          submit: vi.fn(),
          onSubmittedWorkDone: vi.fn().mockResolvedValue(undefined)
        },
        createShaderModule: vi.fn((desc: { code: string }) => {
          capturedWgsl = desc.code;
          return {
            getCompilationInfo: vi.fn().mockResolvedValue({ messages: [] })
          };
        }),
        createBuffer: vi.fn(() => {
          const spy = vi.fn();
          bufferDestroys.push(spy);
          return { destroy: spy };
        }),
        createComputePipeline: vi.fn().mockReturnValue({
          getBindGroupLayout: vi.fn().mockReturnValue({})
        }),
        createBindGroup: vi.fn().mockReturnValue({}),
        createCommandEncoder: vi.fn().mockReturnValue({
          beginComputePass: vi.fn(() => {
            let countInPass = 0;
            return {
              setPipeline: vi.fn(),
              setBindGroup: vi.fn(),
              dispatchWorkgroups: vi.fn((x: number, y?: number, z?: number) => {
                countInPass++;
                dispatchCoords.push([x, y ?? 1, z]);
              }),
              end: vi.fn(() => {
                dispatchesPerSubmitLog.push(countInPass);
              })
            };
          }),
          finish: vi.fn().mockReturnValue({})
        }),
        destroy: deviceDestroy
      })
    };

    // 2 warmup submits (first is 1 ms < 4 ms -> triggers scale up 1 -> 8; second is 8 ms)
    // followed by 5 timed submits: [0 ms (clamped to 0.5 ms), 10 ms, 10 ms, 10 ms, 100 ms (outlier)]
    const submitDurationsMs = [1, 8, 0, 10, 10, 10, 100];
    let t = 0;
    let step = 0;
    const fakeClock = (): number => {
      const idx = Math.floor(step / 2);
      const isEnd = step % 2 === 1;
      step++;
      if (isEnd) {
        t += submitDurationsMs[idx] ?? 10;
      }
      return t;
    };

    const gflops = await benchmarkGpuGflops(adapter, { matrixSize: 256, nowMs: fakeClock });
    // Verify Safari/Metal-safe shared-memory tiled 4x4 register-blocked GEMM WGSL.
    expect(capturedWgsl).toContain('var<workgroup> tileA');
    expect(capturedWgsl).toContain('var<workgroup> tileB');
    expect(capturedWgsl).toContain('workgroupBarrier()');
    expect(capturedWgsl).toContain('@workgroup_size(8, 8, 1)');
    expect(capturedWgsl).toContain('fma(');

    // 2 warmups + 5 timed = 7 submits; scaled from 1 to 8 dispatches per submit.
    expect(dispatchesPerSubmitLog).toEqual([1, 8, 8, 8, 8, 8, 8]);
    // 256 / 32 = 8 workgroups in X and Y.
    expect(dispatchCoords[0]).toEqual([8, 8, 1]);
    // 8 dispatches * 2 * 256^3 = 268,435,456 FLOPs in median 10 ms (0.01 s) = 26.8435456 -> 26.84 GFLOPS
    expect(gflops).toBe(26.84);
    // All 4 GPU buffers (paramBuf, bufA, bufB, bufC) and device must be destroyed cleanly.
    expect(bufferDestroys).toHaveLength(4);
    for (const spy of bufferDestroys) {
      expect(spy).toHaveBeenCalledTimes(1);
    }
    expect(deviceDestroy).toHaveBeenCalledTimes(1);

    // Timer clamping guard: if all 5 timed submits report 0 ms, clamp to minTrialMs (0.5 ms)
    let zeroClockCalls = 0;
    const clampedGflops = await benchmarkGpuGflops(adapter, {
      warmupDispatches: 0,
      timedDispatches: 5,
      matrixSize: 256,
      initialDispatches: 1,
      minTrialMs: 0.5,
      nowMs: () => {
        zeroClockCalls++;
        return 100;
      }
    });
    expect(zeroClockCalls).toBe(10);
    // 1 dispatch * 2 * 256^3 = 33,554,432 FLOPs / 0.0005 s = 67.108864 -> 67.11 GFLOPS
    expect(clampedGflops).toBe(67.11);

    // Returns 0 cleanly if WGSL compilation emits an error and still destroys device.
    const badShaderAdapter: GpuAdapterLike = {
      limits: { maxBufferSize: 16 * 1024 * 1024 },
      requestDevice: vi.fn().mockResolvedValue({
        queue: { writeBuffer: vi.fn(), submit: vi.fn(), onSubmittedWorkDone: vi.fn() },
        createShaderModule: vi.fn().mockReturnValue({
          getCompilationInfo: vi.fn().mockResolvedValue({
            messages: [{ type: 'error', message: 'wgsl compile error' }]
          })
        }),
        createBuffer: vi.fn().mockReturnValue({ destroy: vi.fn() }),
        createComputePipeline: vi.fn(),
        createBindGroup: vi.fn(),
        createCommandEncoder: vi.fn(),
        destroy: vi.fn()
      })
    };
    expect(await benchmarkGpuGflops(badShaderAdapter)).toBe(0);
    // Returns 0 cleanly if maxBufferSize cannot even hold a 32x32 f32 matrix.
    const tinyAdapter: GpuAdapterLike = {
      limits: { maxBufferSize: 1024 },
      requestDevice: vi.fn()
    };
    expect(await benchmarkGpuGflops(tinyAdapter)).toBe(0);
    expect(tinyAdapter.requestDevice).not.toHaveBeenCalled();
  });

  it('calls destroy() on temporary WebNN NPU context during capability probe', async () => {
    const destroy = vi.fn();
    setMockNavigator({
      hardwareConcurrency: 4,
      platform: 'Win32',
      ml: { createContext: vi.fn().mockResolvedValue({ destroy }) }
    });

    const caps = await probeCapabilities({ runBenchmark: false });
    expect(caps.npu).toBe(true);
    expect(destroy).toHaveBeenCalledTimes(1);
  });

  it('formats concise device summary badges', () => {
    const fullCaps: DeviceCapabilities = {
      webgpu: true,
      shaderF16: true,
      maxBufferSize: 1024,
      wasmSimd: true,
      cores: 14,
      memoryGb: 32,
      opfs: true,
      wakeLock: true,
      platform: 'macos',
      gpuVendor: 'apple',
      gpuRenderer: 'Apple M3 Pro',
      npu: true,
      diskAvailableBytes: 18.2 * 1024 ** 3,
      tags: []
    };
    expect(formatDeviceSummary(fullCaps)).toBe('macOS · WebGPU (FP16) · NPU · 14 cores · 18.2 GB disk');

    const minimalCaps: DeviceCapabilities = {
      webgpu: false,
      shaderF16: false,
      maxBufferSize: 0,
      wasmSimd: false,
      cores: 1,
      memoryGb: 0,
      opfs: false,
      wakeLock: false,
      platform: 'linux',
      gpuVendor: '',
      gpuRenderer: '',
      tags: []
    };
    expect(formatDeviceSummary(minimalCaps)).toBe('Linux · 1 core');

    const nonF16Caps: DeviceCapabilities = {
      ...minimalCaps,
      platform: 'windows',
      webgpu: true,
      cores: 8,
      diskAvailableBytes: 512 * 1024 ** 2
    };
    expect(formatDeviceSummary(nonF16Caps)).toBe('Windows · WebGPU · 8 cores · 512 MB disk');
  });
});

describe('OpfsAssetCache', () => {
  it('falls back to memory backend when OPFS is unavailable and caches verified assets', async () => {
    setMockNavigator({});
    const payload = new TextEncoder().encode('hello tabgrid asset');
    const hash = await sha256Hex(payload);

    const fetchMock = vi.fn().mockImplementation(async () => {
      return new Response(payload, {
        status: 200,
        headers: { 'content-length': String(payload.byteLength) }
      });
    });

    const cache = new OpfsAssetCache({ fetchImpl: fetchMock });
    const progressEvents: Array<[number, number]> = [];
    const asset: AssetRef = {
      id: 'kernel-v1',
      url: 'https://example.com/kernel-v1.wasm',
      sha256: `sha256:${hash.toUpperCase()}`,
      cacheKey: 'kernels/v1'
    };

    const first = await cache.getOrFetch(asset, {
      onProgress: (loaded, total) => progressEvents.push([loaded, total])
    });
    expect(new Uint8Array(first)).toEqual(payload);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(progressEvents.length).toBeGreaterThan(0);
    expect(progressEvents[progressEvents.length - 1]).toEqual([payload.byteLength, payload.byteLength]);

    // Mutate returned buffer to confirm cached copy is isolated.
    new Uint8Array(first)[0] = 0xff;

    const second = await cache.getOrFetch(asset);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(new Uint8Array(second)).toEqual(payload);

    expect(await cache.has('kernels/v1')).toBe(true);
    expect(await cache.has('missing')).toBe(false);
    expect(await cache.getStats()).toEqual({
      entries: 1,
      totalBytes: payload.byteLength,
      backend: 'memory'
    });

    await cache.evictAll();
    expect(await cache.has('kernels/v1')).toBe(false);
    expect(await cache.getStats()).toEqual({
      entries: 0,
      totalBytes: 0,
      backend: 'memory'
    });
  });

  it('rejects SHA-256 mismatch and does not cache corrupt bytes', async () => {
    setMockNavigator({});
    const payload = new TextEncoder().encode('corrupted bytes');
    const wrongHash = '0'.repeat(64);
    const fetchMock = vi.fn().mockResolvedValue(new Response(payload, { status: 200 }));

    const cache = new OpfsAssetCache({ fetchImpl: fetchMock });
    const asset: AssetRef = {
      id: 'bad-asset',
      url: 'https://example.com/bad.bin',
      sha256: wrongHash
    };

    await expect(cache.getOrFetch(asset)).rejects.toThrow(/SHA-256 mismatch/i);
    expect(await cache.has('bad-asset')).toBe(false);
    expect((await cache.getStats()).entries).toBe(0);
  });

  it('throws on HTTP error responses', async () => {
    setMockNavigator({});
    const fetchMock = vi.fn().mockResolvedValue(new Response('not found', { status: 404 }));
    const cache = new OpfsAssetCache({ fetchImpl: fetchMock });

    await expect(
      cache.getOrFetch({ id: 'missing', url: 'https://example.com/missing.bin' })
    ).rejects.toThrow(/HTTP 404/);
  });

  it('uses OPFS backend, re-fetches corrupted cached entry, and supports evictAll', async () => {
    const opfs = createMockOpfsStorage();
    setMockNavigator({ storage: opfs.storage });

    const validPayload = new TextEncoder().encode('good-model-weights');
    const validHash = await sha256Hex(validPayload);
    const fetchMock = vi.fn().mockImplementation(async () => {
      return new Response(validPayload, {
        status: 200,
        headers: { 'content-length': String(validPayload.byteLength) }
      });
    });

    const cache = new OpfsAssetCache({ fetchImpl: fetchMock });
    const asset: AssetRef = {
      id: 'weights',
      url: 'https://example.com/weights.bin',
      sha256: validHash
    };

    const buf = await cache.getOrFetch(asset);
    expect(new Uint8Array(buf)).toEqual(validPayload);
    expect(await cache.has('weights')).toBe(true);
    expect(await cache.getStats()).toEqual({
      entries: 1,
      totalBytes: validPayload.byteLength,
      backend: 'opfs'
    });

    // Corrupt the stored OPFS file directly and verify it is evicted & refetched.
    const [storedKey] = [...opfs.files.keys()];
    opfs.files.set(storedKey, new TextEncoder().encode('tampered').buffer);

    const refetched = await cache.getOrFetch(asset);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(new Uint8Array(refetched)).toEqual(validPayload);

    await cache.evictAll();
    expect(await cache.getStats()).toEqual({
      entries: 0,
      totalBytes: 0,
      backend: 'opfs'
    });
  });

  it('falls back to memory backend when OPFS getDirectory throws', async () => {
    setMockNavigator({
      storage: {
        getDirectory: vi.fn().mockRejectedValue(new Error('SecurityError'))
      }
    });

    const payload = new TextEncoder().encode('fallback-data');
    const fetchMock = vi.fn().mockResolvedValue(new Response(payload, { status: 200 }));
    const cache = new OpfsAssetCache({ fetchImpl: fetchMock });

    const buf = await cache.getOrFetch({ id: 'fb', url: 'https://example.com/fb.bin' });
    expect(new Uint8Array(buf)).toEqual(payload);
    expect((await cache.getStats()).backend).toBe('memory');
  });

  it('deduplicates concurrent fetches, validates URL schemes, enforces LRU memory cap, and cleans up partial OPFS writes', async () => {
    setMockNavigator({});
    const payload = new TextEncoder().encode('single-flight-data');
    const fetchMock = vi.fn().mockImplementation(async () => {
      await new Promise((r) => setTimeout(r, 10));
      return new Response(payload, { status: 200 });
    });

    const cache = new OpfsAssetCache({ fetchImpl: fetchMock, maxMemoryBytes: 10 });
    const asset: AssetRef = { id: 'sf', url: 'https://example.com/sf.bin' };
    const [a, b] = await Promise.all([cache.getOrFetch(asset), cache.getOrFetch(asset)]);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(new Uint8Array(a)).toEqual(payload);
    expect(new Uint8Array(b)).toEqual(payload);
    new Uint8Array(a)[0] = 0xaa;
    expect(new Uint8Array(b)[0]).toBe(payload[0]);

    // Invalid URL schemes are rejected.
    await expect(cache.getOrFetch({ id: 'x', url: 'file:///etc/passwd' })).rejects.toThrow(/scheme/i);
    await expect(cache.getOrFetch({ id: 'y', url: 'javascript:alert(1)' })).rejects.toThrow(/scheme/i);

    // LRU cap evicts oldest entries.
    const lruCache = new OpfsAssetCache({
      fetchImpl: async (url) => new Response(new Uint8Array(6).fill(String(url).length), { status: 200 }),
      maxMemoryBytes: 10
    });
    await lruCache.getOrFetch({ id: 'k1', url: 'https://example.com/1' });
    await lruCache.getOrFetch({ id: 'k2', url: 'https://example.com/2' });
    expect(await lruCache.has('k1')).toBe(false);
    expect(await lruCache.has('k2')).toBe(true);

    // OPFS write failure aborts writable, removes partial file, and does not permanently disable OPFS.
    const abortSpy = vi.fn().mockResolvedValue(undefined);
    const removeSpy = vi.fn().mockResolvedValue(undefined);
    const dir = {
      async getDirectoryHandle() {
        return dir;
      },
      async getFileHandle() {
        return {
          kind: 'file' as const,
          async getFile() {
            throw new Error('miss');
          },
          async createWritable() {
            return {
              async write() {
                throw new Error('QuotaExceededError');
              },
              async close() {},
              abort: abortSpy
            };
          }
        };
      },
      removeEntry: removeSpy
    };
    setMockNavigator({ storage: { getDirectory: vi.fn().mockResolvedValue(dir) } });
    const opfsCache = new OpfsAssetCache({
      fetchImpl: async () => new Response(new Uint8Array([1, 2, 3]), { status: 200 })
    });
    const out = await opfsCache.getOrFetch({ id: 'p', url: 'https://example.com/p.bin' });
    expect(new Uint8Array(out)).toEqual(new Uint8Array([1, 2, 3]));
    expect(abortSpy).toHaveBeenCalledTimes(1);
    expect(removeSpy).toHaveBeenCalledTimes(1);
    expect((await opfsCache.getStats()).backend).toBe('opfs');
    // Memory fallback remains readable, visible via has(), counted in getStats(), and cleared on delete.
    expect(await opfsCache.has('p')).toBe(true);
    expect(await opfsCache.getStats()).toEqual({
      entries: 1,
      totalBytes: 3,
      backend: 'opfs'
    });
    const fallbackRead = await opfsCache.getOrFetch({ id: 'p', url: 'https://example.com/p.bin' });
    expect(new Uint8Array(fallbackRead)).toEqual(new Uint8Array([1, 2, 3]));
  });

  it('verifies joining caller sha256, rejects empty normalized sha256, and enforces maxAssetBytes', async () => {
    setMockNavigator({});
    const payload = new TextEncoder().encode('hello-hash-check');
    const goodHash = await sha256Hex(payload);
    const badHash = 'f'.repeat(64);
    const fetchMock = vi.fn().mockImplementation(async () => {
      await new Promise((r) => setTimeout(r, 10));
      return new Response(payload, { status: 200 });
    });

    const cache = new OpfsAssetCache({ fetchImpl: fetchMock });
    // Different expectedHash values do not collide on the same in-flight entry;
    // the caller with the wrong hash rejects while the other succeeds.
    const [firstRes, secondRes] = await Promise.allSettled([
      cache.getOrFetch({ id: 'sf-hash', url: 'https://example.com/h.bin' }),
      cache.getOrFetch({ id: 'sf-hash', url: 'https://example.com/h.bin', sha256: badHash })
    ]);
    expect(firstRes.status).toBe('fulfilled');
    expect(secondRes.status).toBe('rejected');
    expect(fetchMock).toHaveBeenCalledTimes(2);

    // Different URLs with the same cacheKey do not collide or cross-fail.
    const urlFetch = vi.fn(async (url: RequestInfo | URL) => {
      await new Promise((r) => setTimeout(r, 10));
      return new Response(new TextEncoder().encode(String(url)), { status: 200 });
    });
    const urlCache = new OpfsAssetCache({ fetchImpl: urlFetch });
    const [u1, u2] = await Promise.all([
      urlCache.getOrFetch({ id: 'same-key', cacheKey: 'shared', url: 'https://example.com/one' }),
      urlCache.getOrFetch({ id: 'same-key', cacheKey: 'shared', url: 'https://example.com/two' })
    ]);
    expect(urlFetch).toHaveBeenCalledTimes(2);
    expect(new TextDecoder().decode(u1)).toBe('https://example.com/one');
    expect(new TextDecoder().decode(u2)).toBe('https://example.com/two');

    // Throwing onProgress callback on one waiter must not abort the shared fetch.
    const progFetch = vi.fn().mockImplementation(async () => {
      await new Promise((r) => setTimeout(r, 10));
      return new Response(payload, {
        status: 200,
        headers: { 'content-length': String(payload.byteLength) }
      });
    });
    const progCache = new OpfsAssetCache({ fetchImpl: progFetch });
    const receivedProgress: Array<[number, number]> = [];
    const [p1, p2] = await Promise.all([
      progCache.getOrFetch(
        { id: 'sf-prog', url: 'https://example.com/prog.bin' },
        {
          onProgress: () => {
            throw new Error('listener boom');
          }
        }
      ),
      progCache.getOrFetch(
        { id: 'sf-prog', url: 'https://example.com/prog.bin' },
        { onProgress: (loaded, total) => receivedProgress.push([loaded, total]) }
      )
    ]);
    expect(progFetch).toHaveBeenCalledTimes(1);
    expect(new Uint8Array(p1)).toEqual(payload);
    expect(new Uint8Array(p2)).toEqual(payload);
    expect(receivedProgress.length).toBeGreaterThan(0);

    // Matching hash succeeds alongside unhashed caller.
    const cache2 = new OpfsAssetCache({ fetchImpl: fetchMock });
    const [a, b] = await Promise.all([
      cache2.getOrFetch({ id: 'sf-ok', url: 'https://example.com/h2.bin' }),
      cache2.getOrFetch({ id: 'sf-ok', url: 'https://example.com/h2.bin', sha256: goodHash })
    ]);
    expect(new Uint8Array(a)).toEqual(payload);
    expect(new Uint8Array(b)).toEqual(payload);

    // Empty normalized sha256 throws explicitly.
    await expect(
      cache.getOrFetch({ id: 'empty-h', url: 'https://example.com/e.bin', sha256: 'sha256:   ' })
    ).rejects.toThrow(/empty sha256/i);

    // Content-Length exceeding maxAssetBytes rejects and cancels body.
    const bodyCancel = vi.fn().mockResolvedValue(undefined);
    const headerCapCache = new OpfsAssetCache({
      maxAssetBytes: 5,
      fetchImpl: async () =>
        ({
          ok: true,
          status: 200,
          headers: new Headers({ 'content-length': '10' }),
          body: { cancel: bodyCancel, getReader: vi.fn() }
        }) as unknown as Response
    });
    await expect(
      headerCapCache.getOrFetch({ id: 'big-hdr', url: 'https://example.com/big.bin' })
    ).rejects.toThrow(/maxAssetBytes/i);
    expect(bodyCancel).toHaveBeenCalledTimes(1);

    // Streaming body exceeding maxAssetBytes calls reader.cancel() and rejects.
    const readerCancel = vi.fn().mockResolvedValue(undefined);
    const streamCapCache = new OpfsAssetCache({
      maxAssetBytes: 5,
      fetchImpl: async () =>
        ({
          ok: true,
          status: 200,
          headers: new Headers(),
          body: {
            getReader: () => {
              let sent = false;
              return {
                read: async () => {
                  if (sent) {
                    return { done: true, value: undefined };
                  }
                  sent = true;
                  return { done: false, value: new Uint8Array([1, 2, 3, 4, 5, 6]) };
                },
                cancel: readerCancel,
                releaseLock: () => {}
              };
            }
          }
        }) as unknown as Response
    });
    await expect(
      streamCapCache.getOrFetch({ id: 'big-stream', url: 'https://example.com/bigs.bin' })
    ).rejects.toThrow(/maxAssetBytes/i);
    expect(readerCancel).toHaveBeenCalledTimes(1);

    // OPFS readFromCache enforces maxAssetBytes and deletes oversized cached file.
    const opfs = createMockOpfsStorage();
    setMockNavigator({ storage: opfs.storage });
    const opfsCapFetch = vi.fn().mockResolvedValue(new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 }));
    const writerCache = new OpfsAssetCache({ fetchImpl: opfsCapFetch, maxAssetBytes: 100 });
    await writerCache.getOrFetch({ id: 'cap-item', url: 'https://example.com/cap.bin' });
    expect(opfs.files.size).toBe(1);

    const readerCache = new OpfsAssetCache({ fetchImpl: opfsCapFetch, maxAssetBytes: 2 });
    opfsCapFetch.mockResolvedValueOnce(new Response(new Uint8Array([9, 8, 7, 6]), { status: 200 }));
    await expect(
      readerCache.getOrFetch({ id: 'cap-item', url: 'https://example.com/cap.bin' })
    ).rejects.toThrow(/maxAssetBytes/i);
    expect(opfs.files.size).toBe(0);

    // Successful OPFS write evicts stale memory fallback entry.
    let failWrite = true;
    const files2 = new Map<string, ArrayBuffer>();
    const dir2 = {
      async getDirectoryHandle() {
        return dir2;
      },
      async getFileHandle(name: string, options?: { create?: boolean }) {
        if (!files2.has(name)) {
          if (!options?.create) {
            throw new DOMException('miss', 'NotFoundError');
          }
          files2.set(name, new ArrayBuffer(0));
        }
        return {
          kind: 'file' as const,
          async getFile() {
            const data = files2.get(name)!;
            return { size: data.byteLength, async arrayBuffer() { return data.slice(0); } };
          },
          async createWritable() {
            let pending = new ArrayBuffer(0);
            return {
              async write(chunk: ArrayBuffer | Uint8Array) {
                if (failWrite) {
                  throw new Error('transient quota');
                }
                pending =
                  chunk instanceof Uint8Array
                    ? chunk.buffer.slice(chunk.byteOffset, chunk.byteOffset + chunk.byteLength)
                    : chunk.slice(0);
              },
              async close() {
                files2.set(name, pending);
              }
            };
          }
        };
      },
      async removeEntry(name: string) {
        files2.delete(name);
      },
      async *entries() {
        for (const name of files2.keys()) {
          yield [name, await dir2.getFileHandle(name)] as const;
        }
      }
    };
    setMockNavigator({ storage: { getDirectory: vi.fn().mockResolvedValue(dir2) } });
    const healCache = new OpfsAssetCache({
      fetchImpl: async () => new Response(new Uint8Array([1, 2]), { status: 200 })
    });
    const staleHash = await sha256Hex(new Uint8Array([1, 2]));
    await healCache.getOrFetch({ id: 'heal', url: 'https://example.com/heal.bin', sha256: staleHash });
    expect(files2.size).toBe(0);
    // Force re-fetch with new expected hash while OPFS write succeeds -> stale memory entry is deleted.
    failWrite = false;
    const freshBytes = new Uint8Array([5, 6, 7]);
    const freshHash = await sha256Hex(freshBytes);
    const healCache2 = new OpfsAssetCache({
      fetchImpl: async () => new Response(freshBytes, { status: 200 })
    });
    await healCache2.getOrFetch({ id: 'heal', url: 'https://example.com/heal.bin', sha256: freshHash });
    expect(files2.size).toBe(1);
    files2.clear();
    expect(await healCache2.has('heal')).toBe(false);
  });

  it('evicts aborted single-flight entry immediately, ignores aborted entry on re-fetch, and cancels non-ok body', async () => {
    setMockNavigator({});
    const nonOkCancel = vi.fn().mockResolvedValue(undefined);
    const nonOkCache = new OpfsAssetCache({
      fetchImpl: async () =>
        ({
          ok: false,
          status: 500,
          body: { cancel: nonOkCancel }
        }) as unknown as Response
    });
    await expect(
      nonOkCache.getOrFetch({ id: 'err500', url: 'https://example.com/500.bin' })
    ).rejects.toThrow(/HTTP 500/);
    expect(nonOkCancel).toHaveBeenCalledTimes(1);

    // First caller aborts while fetch is pending; second caller starts a brand-new fetch
    // immediately (even before the aborted fetch promise settles) and succeeds.
    const signals: AbortSignal[] = [];
    let callCount = 0;
    let rejectFirst!: (err: unknown) => void;
    const fetchMock = vi.fn((_url: RequestInfo | URL, init?: RequestInit) => {
      callCount += 1;
      signals.push(init!.signal!);
      if (callCount === 1) {
        return new Promise<Response>((_resolve, reject) => {
          rejectFirst = reject;
        });
      }
      return Promise.resolve(new Response(new Uint8Array([9, 8, 7]), { status: 200 }));
    });

    const cache = new OpfsAssetCache({ fetchImpl: fetchMock as unknown as typeof fetch });
    const ac1 = new AbortController();
    const asset: AssetRef = { id: 'abort-race', url: 'https://example.com/race.bin' };

    const p1 = cache.getOrFetch(asset, { signal: ac1.signal });
    await Promise.resolve();
    await Promise.resolve();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    ac1.abort(new Error('caller-1-cancelled'));
    await expect(p1).rejects.toThrow(/caller-1-cancelled/);
    expect(signals[0]!.aborted).toBe(true);

    // First fetch promise has NOT settled yet, but second call must NOT reuse it.
    const p2 = cache.getOrFetch(asset);
    const out = await p2;
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(new Uint8Array(out)).toEqual(new Uint8Array([9, 8, 7]));

    // Now settle the stale aborted first fetch; it must not evict the new entry or break cache.
    rejectFirst(new Error('aborted late'));
    await Promise.resolve();
    expect(await cache.has('abort-race')).toBe(true);
  });

  it('resolves relative asset URLs against baseUrl, preserves absolute/data URLs, and falls back to location.href', async () => {
    setMockNavigator({});
    const requestedUrls: string[] = [];
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      requestedUrls.push(url);
      return new Response(new TextEncoder().encode(url), { status: 200 });
    });

    const withBase = new OpfsAssetCache({
      baseUrl: 'https://192.0.2.50:8443',
      fetchImpl: fetchMock as unknown as typeof fetch
    });

    // Relative /assets/... URL resolves against explicit baseUrl.
    const relBuf = await withBase.getOrFetch({ id: 'rel-json', url: '/assets/foo.json' });
    expect(new TextDecoder().decode(relBuf)).toBe('https://192.0.2.50:8443/assets/foo.json');

    // Absolute http://, https://, and data: URLs are untouched even when baseUrl is set.
    const httpBuf = await withBase.getOrFetch({ id: 'abs-http', url: 'http://cdn.example/a.bin' });
    expect(new TextDecoder().decode(httpBuf)).toBe('http://cdn.example/a.bin');

    const httpsBuf = await withBase.getOrFetch({ id: 'abs-https', url: 'https://cdn.example/b.bin' });
    expect(new TextDecoder().decode(httpsBuf)).toBe('https://cdn.example/b.bin');

    const dataUrl = 'data:application/octet-stream;base64,AQID';
    const dataBuf = await withBase.getOrFetch({ id: 'abs-data', url: dataUrl });
    expect(new TextDecoder().decode(dataBuf)).toBe(dataUrl);

    expect(requestedUrls).toEqual([
      'https://192.0.2.50:8443/assets/foo.json',
      'http://cdn.example/a.bin',
      'https://cdn.example/b.bin',
      dataUrl
    ]);

    // Missing baseUrl in a non-browser environment (no globalThis.location) leaves relative URL unchanged.
    const originalLocation = (globalThis as { location?: unknown }).location;
    delete (globalThis as { location?: unknown }).location;
    try {
      const noBaseFetch = vi.fn(async (input: RequestInfo | URL) => {
        return new Response(new TextEncoder().encode(String(input)), { status: 200 });
      });
      const noBaseCache = new OpfsAssetCache({
        fetchImpl: noBaseFetch as unknown as typeof fetch
      });
      const rawRel = await noBaseCache.getOrFetch({ id: 'no-base', url: '/assets/foo.json' });
      expect(new TextDecoder().decode(rawRel)).toBe('/assets/foo.json');
      expect(noBaseFetch).toHaveBeenCalledWith('/assets/foo.json', expect.any(Object));

      // In browsers without explicit baseUrl, globalThis.location.href is used as fallback.
      Object.defineProperty(globalThis, 'location', {
        value: { href: 'https://browser.example:8443/worker' },
        configurable: true
      });
      const browserFetch = vi.fn(async (input: RequestInfo | URL) => {
        return new Response(new TextEncoder().encode(String(input)), { status: 200 });
      });
      const browserCache = new OpfsAssetCache({
        fetchImpl: browserFetch as unknown as typeof fetch
      });
      const browserRel = await browserCache.getOrFetch({ id: 'browser-rel', url: '/assets/foo.json' });
      expect(new TextDecoder().decode(browserRel)).toBe('https://browser.example:8443/assets/foo.json');
      expect(browserFetch).toHaveBeenCalledWith(
        'https://browser.example:8443/assets/foo.json',
        expect.any(Object)
      );
    } finally {
      if (originalLocation === undefined) {
        delete (globalThis as { location?: unknown }).location;
      } else {
        Object.defineProperty(globalThis, 'location', {
          value: originalLocation,
          configurable: true
        });
      }
    }
  });

  it('keys OPFS filenames by sha256 to prevent asset.id collisions, writes Uint8Array directly, and evicts LRU entries at opfsMaxBytes', async () => {
    const writtenChunks: unknown[] = [];
    const files = new Map<string, { data: ArrayBuffer; lastModified: number }>();
    let clock = 100;
    const dir = {
      async getDirectoryHandle() {
        return dir;
      },
      async getFileHandle(name: string, options?: { create?: boolean }) {
        if (!files.has(name)) {
          if (!options?.create) {
            throw new DOMException(`File not found: ${name}`, 'NotFoundError');
          }
          files.set(name, { data: new ArrayBuffer(0), lastModified: ++clock });
        }
        return {
          kind: 'file' as const,
          async getFile() {
            const entry = files.get(name)!;
            return {
              size: entry.data.byteLength,
              lastModified: entry.lastModified,
              async arrayBuffer() {
                return entry.data.slice(0);
              }
            };
          },
          async createWritable() {
            let pending = new ArrayBuffer(0);
            return {
              async write(chunk: ArrayBuffer | Uint8Array) {
                writtenChunks.push(chunk);
                if (chunk instanceof Uint8Array) {
                  pending = chunk.buffer.slice(
                    chunk.byteOffset,
                    chunk.byteOffset + chunk.byteLength
                  );
                } else {
                  pending = chunk.slice(0);
                }
              },
              async close() {
                files.set(name, { data: pending, lastModified: ++clock });
              }
            };
          }
        };
      },
      async removeEntry(name: string) {
        files.delete(name);
      },
      async *entries() {
        for (const name of files.keys()) {
          yield [name, await dir.getFileHandle(name)] as const;
        }
      }
    };
    setMockNavigator({ storage: { getDirectory: vi.fn().mockResolvedValue(dir) } });

    const bytesA = new TextEncoder().encode('exp-a');
    const bytesB = new TextEncoder().encode('exp-b');
    const hashA = await sha256Hex(bytesA);
    const hashB = await sha256Hex(bytesB);

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/a')) {
        return new Response(bytesA, { status: 200 });
      }
      if (url.includes('/b')) {
        return new Response(bytesB, { status: 200 });
      }
      return new Response(new Uint8Array([1, 2, 3, 4, 5]), { status: 200 });
    });

    const cache = new OpfsAssetCache({
      fetchImpl: fetchMock as unknown as typeof fetch,
      opfsMaxBytes: 12
    });

    // Two different experiments sharing asset.id='weights' with distinct sha256 hashes do NOT collide.
    const outA = await cache.getOrFetch({
      id: 'weights',
      url: 'https://example.com/a',
      sha256: hashA
    });
    const outB = await cache.getOrFetch({
      id: 'weights',
      url: 'https://example.com/b',
      sha256: hashB
    });

    expect(new Uint8Array(outA)).toEqual(bytesA);
    expect(new Uint8Array(outB)).toEqual(bytesB);
    expect(writtenChunks.length).toBe(2);
    expect(writtenChunks.every((c) => c instanceof Uint8Array)).toBe(true);
    expect(files.has(`sha256-${hashA}`)).toBe(true);
    expect(files.has(`sha256-${hashB}`)).toBe(true);
    expect(await cache.has(hashA)).toBe(true);
    expect(await cache.has(`sha256:${hashB}`)).toBe(true);

    // Touch hashA (read hit) so hashB becomes LRU, then fetch a 5-byte asset (5+5+5=15 > 12).
    const hitA = await cache.getOrFetch({
      id: 'weights',
      url: 'https://example.com/a',
      sha256: hashA
    });
    expect(new Uint8Array(hitA)).toEqual(bytesA);
    expect(fetchMock).toHaveBeenCalledTimes(2);

    const bytesC = new Uint8Array([10, 20, 30, 40, 50]);
    const hashC = await sha256Hex(bytesC);
    fetchMock.mockResolvedValueOnce(new Response(bytesC, { status: 200 }));
    await cache.getOrFetch({
      id: 'weights',
      url: 'https://example.com/c',
      sha256: hashC
    });

    // hashB (LRU) was evicted from OPFS while hashA and hashC remain (total 10 <= 12).
    expect(files.has(`sha256-${hashB}`)).toBe(false);
    expect(files.has(`sha256-${hashA}`)).toBe(true);
    expect(files.has(`sha256-${hashC}`)).toBe(true);
    expect(await cache.getStats()).toEqual({
      entries: 2,
      totalBytes: 10,
      backend: 'opfs'
    });

    // A fresh OpfsAssetCache opening the existing OPFS directory discovers pre-existing
    // entries ordered by lastModified and evicts the oldest one when exceeding opfsMaxBytes.
    const cache2 = new OpfsAssetCache({
      fetchImpl: fetchMock as unknown as typeof fetch,
      opfsMaxBytes: 12
    });
    const bytesD = new Uint8Array([9, 8, 7, 6, 5]);
    const hashD = await sha256Hex(bytesD);
    fetchMock.mockResolvedValueOnce(new Response(bytesD, { status: 200 }));
    await cache2.getOrFetch({
      id: 'weights',
      url: 'https://example.com/d',
      sha256: hashD
    });
    expect(files.has(`sha256-${hashA}`)).toBe(false);
    expect(files.has(`sha256-${hashC}`)).toBe(true);
    expect(files.has(`sha256-${hashD}`)).toBe(true);
  });
});

describe('WakeLockManager', () => {
  it('acquires, handles release, re-acquires on visibilitychange, and disables cleanly', async () => {
    const docTarget = createMockEventTarget();
    const doc = {
      visibilityState: 'visible',
      addEventListener: docTarget.addEventListener,
      removeEventListener: docTarget.removeEventListener
    };
    setMockDocument(doc);

    const sentinels: Array<{
      released: boolean;
      release: ReturnType<typeof vi.fn>;
      target: ReturnType<typeof createMockEventTarget>;
    }> = [];

    const request = vi.fn(async () => {
      const target = createMockEventTarget();
      const sentinel = {
        released: false,
        target,
        addEventListener: target.addEventListener,
        removeEventListener: target.removeEventListener,
        release: vi.fn(async () => {
          sentinel.released = true;
          target.dispatch('release');
        })
      };
      sentinels.push(sentinel);
      return sentinel;
    });

    setMockNavigator({ wakeLock: { request } });

    const mgr = new WakeLockManager();
    expect(mgr.isActive()).toBe(false);

    expect(await mgr.enable()).toBe(true);
    expect(mgr.isActive()).toBe(true);
    expect(request).toHaveBeenCalledTimes(1);
    expect(docTarget.listenerCount('visibilitychange')).toBe(1);

    // Simulate browser releasing lock on tab switch.
    sentinels[0].released = true;
    sentinels[0].target.dispatch('release');
    expect(mgr.isActive()).toBe(false);

    // Hidden visibility change should not re-acquire.
    doc.visibilityState = 'hidden';
    docTarget.dispatch('visibilitychange');
    expect(request).toHaveBeenCalledTimes(1);

    // Returning to visible should re-acquire.
    doc.visibilityState = 'visible';
    docTarget.dispatch('visibilitychange');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(request).toHaveBeenCalledTimes(2);
    expect(mgr.isActive()).toBe(true);

    await mgr.disable();
    expect(mgr.isActive()).toBe(false);
    expect(sentinels[1].release).toHaveBeenCalledTimes(1);
    expect(docTarget.listenerCount('visibilitychange')).toBe(0);
  });

  it('returns false when wakeLock API is missing or rejected', async () => {
    setMockNavigator({});
    const mgr = new WakeLockManager();
    expect(await mgr.enable()).toBe(false);
    expect(mgr.isActive()).toBe(false);

    setMockNavigator({
      wakeLock: { request: vi.fn().mockRejectedValue(new Error('denied')) }
    });
    expect(await mgr.enable()).toBe(false);
    expect(mgr.isActive()).toBe(false);
  });

  it('releases late sentinel if disable() is called while request() is in flight', async () => {
    let resolveRequest!: (value: unknown) => void;
    const release = vi.fn().mockResolvedValue(undefined);
    setMockNavigator({
      wakeLock: {
        request: vi.fn(
          () =>
            new Promise((resolve) => {
              resolveRequest = resolve;
            })
        )
      }
    });

    const mgr = new WakeLockManager();
    const pending = mgr.enable();
    await mgr.disable();
    resolveRequest({
      released: false,
      release,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    });

    expect(await pending).toBe(false);
    expect(release).toHaveBeenCalledTimes(1);
    expect(mgr.isActive()).toBe(false);
  });

  it('coalesces concurrent acquire() calls behind a single request', async () => {
    let resolveRequest!: (value: unknown) => void;
    const request = vi.fn(
      () =>
        new Promise((resolve) => {
          resolveRequest = resolve;
        })
    );
    setMockNavigator({ wakeLock: { request } });

    const mgr = new WakeLockManager();
    const p1 = mgr.enable();
    const p2 = mgr.enable();
    expect(request).toHaveBeenCalledTimes(1);

    resolveRequest({
      released: false,
      release: vi.fn().mockResolvedValue(undefined),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    });
    expect(await Promise.all([p1, p2])).toEqual([true, true]);
  });

  it('detaches previous sentinel release listener and ignores stale release events', async () => {
    const docTarget = createMockEventTarget();
    const doc = {
      visibilityState: 'visible',
      addEventListener: docTarget.addEventListener,
      removeEventListener: docTarget.removeEventListener
    };
    setMockDocument(doc);

    const capturedReleaseCallbacks: Array<() => void> = [];
    const makeSentinel = () => {
      const target = createMockEventTarget();
      const removeEventListener = vi.fn((type: string, listener: () => void) => {
        target.removeEventListener(type, listener);
      });
      const addEventListener = vi.fn((type: string, listener: () => void) => {
        if (type === 'release') {
          capturedReleaseCallbacks.push(listener);
        }
        target.addEventListener(type, listener);
      });
      const sentinel = {
        released: false,
        target,
        addEventListener,
        removeEventListener,
        release: vi.fn(async () => {
          sentinel.released = true;
          target.dispatch('release');
        })
      };
      return sentinel;
    };

    const s1 = makeSentinel();
    const s2 = makeSentinel();
    const request = vi.fn().mockResolvedValueOnce(s1).mockResolvedValueOnce(s2);
    setMockNavigator({ wakeLock: { request } });

    const mgr = new WakeLockManager();
    expect(await mgr.enable()).toBe(true);
    expect(mgr.isActive()).toBe(true);
    expect(s1.addEventListener).toHaveBeenCalledWith('release', expect.any(Function));

    // Mark s1 released without dispatching yet, then re-acquire s2 on visibilitychange.
    s1.released = true;
    docTarget.dispatch('visibilitychange');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();

    expect(request).toHaveBeenCalledTimes(2);
    expect(s1.removeEventListener).toHaveBeenCalledWith('release', capturedReleaseCallbacks[0]);
    expect(mgr.isActive()).toBe(true);

    // Fire the stale callback captured from s1 directly; s2 must remain active.
    capturedReleaseCallbacks[0]!();
    expect(mgr.isActive()).toBe(true);

    // Firing s2's own callback clears it properly.
    s2.released = true;
    capturedReleaseCallbacks[1]!();
    expect(mgr.isActive()).toBe(false);

    await mgr.disable();
  });

  it('ScreenWakeLock starts native + viewport-visible looping MP4 video synchronously, loops timeupdate, retries on click/touchend, and cleans up on disable', async () => {
    const docTarget = createMockEventTarget();
    const winTarget = createMockEventTarget();
    const appended: unknown[] = [];

    interface MockVideo {
      src: string;
      muted: boolean;
      defaultMuted?: boolean;
      loop: boolean;
      playsInline: boolean;
      width: number;
      height: number;
      currentTime: number;
      paused: boolean;
      style: { cssText: string };
      attrs: Record<string, string>;
      removed: boolean;
      loadCalled: boolean;
      setAttribute: (k: string, v: string) => void;
      play: ReturnType<typeof vi.fn>;
      pause: ReturnType<typeof vi.fn>;
      load: () => void;
      remove: () => void;
      addEventListener: (type: string, fn: () => void) => void;
      removeEventListener: (type: string, fn: () => void) => void;
      dispatch: (type: string) => void;
      listenerCount: (type: string) => number;
    }

    const videos: MockVideo[] = [];
    let playShouldReject = true;
    let wakeLockShouldReject = true;

    const doc = {
      visibilityState: 'visible',
      body: {
        appendChild: (node: unknown) => {
          appended.push(node);
        }
      },
      createElement: (tag: string) => {
        expect(tag).toBe('video');
        const target = createMockEventTarget();
        const video: MockVideo = {
          src: '',
          muted: false,
          defaultMuted: false,
          loop: false,
          playsInline: false,
          width: 0,
          height: 0,
          currentTime: 0,
          paused: true,
          style: { cssText: '' },
          attrs: {},
          removed: false,
          loadCalled: false,
          setAttribute: (k, v) => {
            video.attrs[k] = v;
          },
          play: vi.fn(() => {
            if (playShouldReject) {
              return Promise.reject(new DOMException('NotAllowedError', 'NotAllowedError'));
            }
            video.paused = false;
            return Promise.resolve();
          }),
          pause: vi.fn(() => {
            video.paused = true;
          }),
          load: () => {
            video.loadCalled = true;
          },
          remove: () => {
            video.removed = true;
          },
          addEventListener: target.addEventListener,
          removeEventListener: target.removeEventListener,
          dispatch: target.dispatch,
          listenerCount: target.listenerCount
        };
        videos.push(video);
        return video;
      },
      addEventListener: docTarget.addEventListener,
      removeEventListener: docTarget.removeEventListener
    };

    const win = {
      addEventListener: vi.fn((type: string, listener: () => void, _opts?: AddEventListenerOptions) => {
        winTarget.addEventListener(type, listener);
      }),
      removeEventListener: vi.fn((type: string, listener: () => void) => {
        winTarget.removeEventListener(type, listener);
      })
    };

    let lastSentinelTarget: ReturnType<typeof createMockEventTarget> | null = null;
    let lastSentinelObj: { released: boolean } | null = null;
    const request = vi.fn(() => {
      if (wakeLockShouldReject) {
        return Promise.reject(new DOMException('NotAllowedError', 'NotAllowedError'));
      }
      const target = createMockEventTarget();
      const sentinel = {
        released: false,
        release: vi.fn().mockResolvedValue(undefined),
        addEventListener: target.addEventListener,
        removeEventListener: target.removeEventListener
      };
      lastSentinelTarget = target;
      lastSentinelObj = sentinel;
      return Promise.resolve(sentinel);
    });

    setMockDocument(doc);
    setMockWindow(win);
    setMockNavigator({ wakeLock: { request } });

    const states: Array<{ active: boolean; needsGesture: boolean }> = [];
    const wake = new ScreenWakeLock({ onStateChange: (s) => states.push(s) });

    // Both native wakeLock.request and video.play MUST be called synchronously before any await.
    const firstEnable = wake.enable();
    expect(request).toHaveBeenCalledTimes(1);
    expect(videos).toHaveLength(1);
    expect(videos[0]!.play).toHaveBeenCalledTimes(1);
    expect(videos[0]!.src.startsWith('data:video/mp4;base64,')).toBe(true);
    expect(videos[0]!.muted).toBe(true);
    expect(videos[0]!.defaultMuted).toBe(true);
    expect(videos[0]!.loop).toBe(true);
    expect(videos[0]!.playsInline).toBe(true);
    expect(videos[0]!.width).toBe(10);
    expect(videos[0]!.height).toBe(10);
    expect(videos[0]!.attrs).toMatchObject({
      muted: '',
      loop: '',
      playsinline: '',
      'webkit-playsinline': '',
      'aria-hidden': 'true'
    });
    expect(videos[0]!.style.cssText).toBe(
      'position:fixed;right:0;bottom:0;width:10px;height:10px;opacity:0.02;pointer-events:none;z-index:1;'
    );
    expect(videos[0]!.style.cssText).not.toContain('left:-9999px');
    expect(videos[0]!.listenerCount('timeupdate')).toBe(1);
    expect(appended).toHaveLength(1);

    // Both reject -> needsGesture = true, iOS-valid gesture listeners attached on window, video removed.
    expect(await firstEnable).toBe(false);
    expect(wake.isActive).toBe(false);
    expect(wake.needsGesture).toBe(true);
    expect(videos[0]!.removed).toBe(true);
    expect(videos[0]!.src).toBe('');
    expect(videos[0]!.listenerCount('timeupdate')).toBe(0);
    expect(winTarget.listenerCount('click')).toBe(1);
    expect(winTarget.listenerCount('touchend')).toBe(1);
    expect(winTarget.listenerCount('keydown')).toBe(1);
    expect(winTarget.listenerCount('pointerdown')).toBe(0);
    expect(winTarget.listenerCount('touchstart')).toBe(0);
    expect(states[states.length - 1]).toEqual({
      active: false,
      needsGesture: true,
      layers: { native: false, video: false, audio: false, webLock: false }
    });

    // Gesture fires while BOTH native and video are still blocked -> stays armed!
    winTarget.dispatch('click');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(wake.isActive).toBe(false);
    expect(wake.needsGesture).toBe(true);
    expect(winTarget.listenerCount('click')).toBe(1);
    expect(winTarget.listenerCount('touchend')).toBe(1);
    expect(winTarget.listenerCount('keydown')).toBe(1);

    // Simulate user touchend where native Wake Lock still fails (iOS) while muted <video>.play() succeeds:
    // muted video alone does NOT prevent iPadOS auto-lock when navigator.wakeLock is available, so
    // needsGesture must remain true and gesture listeners must stay armed until native succeeds.
    playShouldReject = false;
    winTarget.dispatch('touchend');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();

    expect(wake.isActive).toBe(true);
    expect(wake.needsGesture).toBe(true);
    expect(winTarget.listenerCount('click')).toBe(1);
    expect(winTarget.listenerCount('touchend')).toBe(1);
    expect(winTarget.listenerCount('keydown')).toBe(1);
    expect(states[states.length - 1]).toEqual({
      active: true,
      needsGesture: true,
      layers: { native: false, video: true, audio: false, webLock: false }
    });

    const activeVideo = videos[videos.length - 1]!;
    expect(activeVideo.paused).toBe(false);
    expect(activeVideo.removed).toBe(false);

    // Once native wakeLock succeeds on the next user tap, needsGesture clears and listeners detach.
    wakeLockShouldReject = false;
    winTarget.dispatch('touchend');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();

    expect(wake.isActive).toBe(true);
    expect(wake.needsGesture).toBe(false);
    expect(winTarget.listenerCount('click')).toBe(0);
    expect(winTarget.listenerCount('touchend')).toBe(0);
    expect(winTarget.listenerCount('keydown')).toBe(0);
    expect(states[states.length - 1]).toEqual({
      active: true,
      needsGesture: false,
      layers: { native: true, video: true, audio: false, webLock: false }
    });

    // timeupdate seeks back to 0 once currentTime >= 0.7 so iOS AVPlayer stays active.
    activeVideo.currentTime = 0.5;
    activeVideo.dispatch('timeupdate');
    expect(activeVideo.currentTime).toBe(0.5);
    activeVideo.currentTime = 0.7;
    activeVideo.dispatch('timeupdate');
    expect(activeVideo.currentTime).toBe(0);

    // Seek errors are caught cleanly.
    Object.defineProperty(activeVideo, 'currentTime', {
      configurable: true,
      get: () => 0.9,
      set: () => {
        throw new Error('InvalidStateError');
      }
    });
    expect(() => activeVideo.dispatch('timeupdate')).not.toThrow();

    // Simulate visibilitychange -> visible after video pauses and native sentinel releases.
    activeVideo.paused = true;
    activeVideo.dispatch('pause');
    expect(wake.getState().layers?.video).toBe(false);
    expect(wake.isActive).toBe(true);
    lastSentinelObj!.released = true;
    lastSentinelTarget!.dispatch('release');
    expect(wake.isActive).toBe(false);
    doc.visibilityState = 'visible';
    docTarget.dispatch('visibilitychange');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(wake.isActive).toBe(true);

    // disable() cleanly pauses, clears src, removes video, and detaches listeners.
    await wake.disable();
    expect(wake.isActive).toBe(false);
    expect(wake.needsGesture).toBe(false);
    expect(activeVideo.pause).toHaveBeenCalled();
    expect(activeVideo.src).toBe('');
    expect(activeVideo.loadCalled).toBe(true);
    expect(activeVideo.removed).toBe(true);
    expect(activeVideo.listenerCount('timeupdate')).toBe(0);
    expect(docTarget.listenerCount('visibilitychange')).toBe(0);
    expect(winTarget.listenerCount('click')).toBe(0);
    expect(winTarget.listenerCount('touchend')).toBe(0);
    expect(winTarget.listenerCount('keydown')).toBe(0);
  });

  it('starts silent Web Audio keep-alive synchronously on enable(), handles webkitAudioContext, and closes cleanly on disable()', async () => {
    const createMockAudio = () => {
      const target = createMockEventTarget();
      const source = {
        buffer: null as unknown,
        loop: false,
        connect: vi.fn(),
        start: vi.fn(),
        stop: vi.fn(),
        disconnect: vi.fn()
      };
      const gain = {
        gain: { value: 1 },
        connect: vi.fn(),
        disconnect: vi.fn()
      };
      const destination = { kind: 'destination' };
      const ctx = {
        state: 'suspended',
        sampleRate: 48_000,
        destination,
        createBuffer: vi.fn((channels: number, length: number, sampleRate: number) => ({
          channels,
          length,
          sampleRate
        })),
        createBufferSource: vi.fn(() => source),
        createGain: vi.fn(() => gain),
        resume: vi.fn(async () => {
          ctx.state = 'running';
          target.dispatch('statechange');
        }),
        close: vi.fn(async () => {
          ctx.state = 'closed';
        }),
        addEventListener: target.addEventListener,
        removeEventListener: target.removeEventListener,
        dispatch: target.dispatch,
        source,
        gain
      };
      return ctx;
    };

    const created: Array<ReturnType<typeof createMockAudio>> = [];
    const MockWebkitAudioContext = vi.fn(function () {
      const ctx = createMockAudio();
      created.push(ctx);
      return ctx;
    });

    const winTarget = createMockEventTarget();
    setMockNavigator({
      wakeLock: { request: vi.fn().mockRejectedValue(new Error('denied')) }
    });
    setMockWindow({
      webkitAudioContext: MockWebkitAudioContext,
      addEventListener: winTarget.addEventListener,
      removeEventListener: winTarget.removeEventListener
    });

    const mgr = new WakeLockManager();
    // Must construct, wire silent graph, start, and resume synchronously before any await.
    const enablePromise = mgr.enable();
    expect(MockWebkitAudioContext).toHaveBeenCalledTimes(1);
    const ctx = created[0]!;
    expect(ctx.createBuffer).toHaveBeenCalledWith(1, 48_000, 48_000);
    expect(ctx.source.loop).toBe(true);
    expect(ctx.gain.gain.value).toBe(0);
    expect(ctx.source.connect).toHaveBeenCalledWith(ctx.gain);
    expect(ctx.gain.connect).toHaveBeenCalledWith(ctx.destination);
    expect(ctx.source.start).toHaveBeenCalledTimes(1);
    expect(ctx.resume).toHaveBeenCalledTimes(1);

    // Native failed and no video layer active; audio alone prevents JS throttling
    // but NOT screen dimming, so isActive() is true while needsGesture stays true.
    expect(await enablePromise).toBe(true);
    expect(mgr.isActive()).toBe(true);
    expect(mgr.getNeedsGesture()).toBe(true);
    expect(winTarget.listenerCount('click')).toBe(1);
    expect(winTarget.listenerCount('touchend')).toBe(1);
    expect(winTarget.listenerCount('keydown')).toBe(1);
    expect(mgr.getState()).toEqual({
      active: true,
      needsGesture: true,
      layers: { native: false, video: false, audio: true, webLock: false }
    });

    // Suspending the AudioContext drops audio layer cleanly.
    ctx.state = 'suspended';
    ctx.dispatch('statechange');
    expect(mgr.isActive()).toBe(false);
    expect(mgr.getState().layers?.audio).toBe(false);

    // disable() stops, disconnects, and closes cleanly.
    await mgr.disable();
    expect(ctx.source.stop).toHaveBeenCalledTimes(1);
    expect(ctx.source.disconnect).toHaveBeenCalledTimes(1);
    expect(ctx.gain.disconnect).toHaveBeenCalledTimes(1);
    expect(ctx.close).toHaveBeenCalledTimes(1);
    expect(mgr.isActive()).toBe(false);
    expect(mgr.getState().layers).toEqual({
      native: false,
      video: false,
      audio: false,
      webLock: false
    });
  });

  it('acquires and holds navigator.locks tabgrid-active-worker while enabled and releases on disable()', async () => {
    let lockHeld = false;
    let lockResolved = false;
    let lockNameSeen = '';
    const states: Array<{ active: boolean; needsGesture: boolean; layers?: { native: boolean; video: boolean; audio: boolean; webLock: boolean } }> = [];

    const locksRequest = vi.fn((name: string, callback: () => Promise<unknown>) => {
      lockNameSeen = name;
      lockHeld = true;
      return Promise.resolve()
        .then(() => callback())
        .then(() => {
          lockHeld = false;
          lockResolved = true;
        });
    });

    setMockNavigator({ locks: { request: locksRequest } });

    const mgr = new WakeLockManager({ onStateChange: (s) => states.push(s) });
    expect(await mgr.enable()).toBe(false);
    // Allow microtask to enter lock callback.
    await Promise.resolve();
    await Promise.resolve();

    expect(locksRequest).toHaveBeenCalledTimes(1);
    expect(lockNameSeen).toBe('tabgrid-active-worker');
    expect(lockHeld).toBe(true);
    expect(lockResolved).toBe(false);
    // webLock alone does not report screen/media active=true.
    expect(mgr.isActive()).toBe(false);
    expect(mgr.getState().layers).toEqual({
      native: false,
      video: false,
      audio: false,
      webLock: true
    });
    expect(states[states.length - 1]?.layers?.webLock).toBe(true);

    // Calling disable() resolves the held lock callback cleanly.
    await mgr.disable();
    await Promise.resolve();
    await Promise.resolve();
    expect(lockHeld).toBe(false);
    expect(lockResolved).toBe(true);
    expect(mgr.getState().layers?.webLock).toBe(false);
  });

  it('runs 15-second self-healing watchdog to resume paused video / suspended AudioContext / released sentinel and stops on disable()', async () => {
    vi.useFakeTimers();

    const docTarget = createMockEventTarget();
    const videoTarget = createMockEventTarget();
    const audioTarget = createMockEventTarget();

    const video = {
      src: '',
      muted: false,
      loop: false,
      playsInline: false,
      width: 0,
      height: 0,
      paused: true,
      style: { cssText: '' },
      setAttribute: vi.fn(),
      play: vi.fn(async () => {
        video.paused = false;
      }),
      pause: vi.fn(() => {
        video.paused = true;
      }),
      load: vi.fn(),
      remove: vi.fn(),
      addEventListener: videoTarget.addEventListener,
      removeEventListener: videoTarget.removeEventListener
    };

    const doc = {
      visibilityState: 'visible',
      body: { appendChild: vi.fn() },
      createElement: vi.fn(() => video),
      addEventListener: docTarget.addEventListener,
      removeEventListener: docTarget.removeEventListener
    };

    const audioCtx = {
      state: 'suspended',
      sampleRate: 44_100,
      destination: {},
      createBuffer: vi.fn(() => ({})),
      createBufferSource: vi.fn(() => ({
        buffer: null,
        loop: false,
        connect: vi.fn(),
        start: vi.fn(),
        stop: vi.fn(),
        disconnect: vi.fn()
      })),
      createGain: vi.fn(() => ({
        gain: { value: 1 },
        connect: vi.fn(),
        disconnect: vi.fn()
      })),
      resume: vi.fn(async () => {
        audioCtx.state = 'running';
      }),
      close: vi.fn(async () => {
        audioCtx.state = 'closed';
      }),
      addEventListener: audioTarget.addEventListener,
      removeEventListener: audioTarget.removeEventListener
    };

    const MockAudioContext = vi.fn(function () {
      return audioCtx;
    });

    const sentinels: Array<{ released: boolean; release: ReturnType<typeof vi.fn> }> = [];
    const wakeRequest = vi.fn(async () => {
      const s = {
        released: false,
        release: vi.fn(async () => {
          s.released = true;
        }),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn()
      };
      sentinels.push(s);
      return s;
    });

    setMockDocument(doc);
    setMockWindow({
      AudioContext: MockAudioContext,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    });
    setMockNavigator({ wakeLock: { request: wakeRequest } });

    const mgr = new WakeLockManager();
    expect(await mgr.enable()).toBe(true);
    expect(wakeRequest).toHaveBeenCalledTimes(1);
    expect(video.play).toHaveBeenCalledTimes(1);
    expect(audioCtx.resume).toHaveBeenCalledTimes(1);
    expect(mgr.getState().layers).toEqual({
      native: true,
      video: true,
      audio: true,
      webLock: false
    });

    // Mutate all three layers as dropped without dispatching events.
    sentinels[0]!.released = true;
    video.paused = true;
    audioCtx.state = 'suspended';

    // Hidden tab skips watchdog tick.
    doc.visibilityState = 'hidden';
    await vi.advanceTimersByTimeAsync(15_000);
    expect(wakeRequest).toHaveBeenCalledTimes(1);
    expect(video.play).toHaveBeenCalledTimes(1);
    expect(audioCtx.resume).toHaveBeenCalledTimes(1);

    // Visible tab triggers self-healing on next 15s tick.
    doc.visibilityState = 'visible';
    await vi.advanceTimersByTimeAsync(15_000);
    expect(wakeRequest).toHaveBeenCalledTimes(2);
    expect(video.play).toHaveBeenCalledTimes(2);
    expect(audioCtx.resume).toHaveBeenCalledTimes(2);
    expect(mgr.getState().layers).toEqual({
      native: true,
      video: true,
      audio: true,
      webLock: false
    });

    // disable() clears watchdog so subsequent ticks do nothing.
    await mgr.disable();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(wakeRequest).toHaveBeenCalledTimes(2);
    expect(video.play).toHaveBeenCalledTimes(2);
    expect(audioCtx.resume).toHaveBeenCalledTimes(2);
  });

  it('degrades gracefully when AudioContext or navigator.locks throw synchronously', async () => {
    const ThrowingAudio = vi.fn(function () {
      throw new Error('AudioContext blocked');
    });
    const locksRequest = vi.fn(() => {
      throw new Error('Web Locks denied');
    });

    setMockWindow({
      AudioContext: ThrowingAudio,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    });
    setMockNavigator({
      wakeLock: { request: vi.fn().mockRejectedValue(new Error('denied')) },
      locks: { request: locksRequest }
    });

    const mgr = new WakeLockManager();
    expect(await mgr.enable()).toBe(false);
    expect(mgr.isActive()).toBe(false);
    expect(mgr.getNeedsGesture()).toBe(true);
    expect(mgr.getState().layers).toEqual({
      native: false,
      video: false,
      audio: false,
      webLock: false
    });
    await mgr.disable();
  });

  it('does not hang enable() when audioCtx.resume() never resolves and arms gesture retry', async () => {
    vi.useFakeTimers();

    const winTarget = createMockEventTarget();
    const audioTarget = createMockEventTarget();
    const audioCtx = {
      state: 'suspended',
      sampleRate: 44_100,
      destination: {},
      createBuffer: vi.fn(() => ({})),
      createBufferSource: vi.fn(() => ({
        buffer: null,
        loop: false,
        connect: vi.fn(),
        start: vi.fn(),
        stop: vi.fn(),
        disconnect: vi.fn()
      })),
      createGain: vi.fn(() => ({
        gain: { value: 1 },
        connect: vi.fn(),
        disconnect: vi.fn()
      })),
      // Simulate iOS Safari returning a never-settling resume() promise without a user gesture.
      resume: vi.fn(() => new Promise<void>(() => {})),
      close: vi.fn(async () => {
        audioCtx.state = 'closed';
      }),
      addEventListener: audioTarget.addEventListener,
      removeEventListener: audioTarget.removeEventListener
    };
    const MockAudioContext = vi.fn(function () {
      return audioCtx;
    });

    setMockWindow({
      AudioContext: MockAudioContext,
      addEventListener: winTarget.addEventListener,
      removeEventListener: winTarget.removeEventListener
    });
    setMockNavigator({
      wakeLock: { request: vi.fn().mockRejectedValue(new Error('NotAllowedError')) }
    });

    const mgr = new WakeLockManager();
    let settled = false;
    const enablePromise = mgr.enable().then((active) => {
      settled = true;
      return active;
    });

    // Still pending just before 1500ms timeout.
    await vi.advanceTimersByTimeAsync(1_499);
    expect(settled).toBe(false);

    // Settles at 1500ms with active=false and gesture retry armed.
    await vi.advanceTimersByTimeAsync(1);
    expect(await enablePromise).toBe(false);
    expect(settled).toBe(true);
    expect(mgr.isActive()).toBe(false);
    expect(mgr.getNeedsGesture()).toBe(true);
    expect(mgr.getState().layers).toEqual({
      native: false,
      video: false,
      audio: false,
      webLock: false
    });
    expect(winTarget.listenerCount('click')).toBe(1);
    expect(winTarget.listenerCount('touchend')).toBe(1);
    expect(winTarget.listenerCount('keydown')).toBe(1);

    await mgr.disable();
  });

  it('keeps needsGesture=true when both native and video fail even if audio succeeds, then clears on click', async () => {
    const winTarget = createMockEventTarget();
    let allowVideoPlay = false;

    const createVideo = () => {
      const target = createMockEventTarget();
      const video = {
        src: '',
        muted: false,
        defaultMuted: false,
        loop: false,
        playsInline: false,
        width: 0,
        height: 0,
        currentTime: 0,
        paused: true,
        style: { cssText: '' },
        setAttribute: vi.fn(),
        play: vi.fn(async () => {
          if (!allowVideoPlay) {
            throw new DOMException('NotAllowedError', 'NotAllowedError');
          }
          video.paused = false;
        }),
        pause: vi.fn(() => {
          video.paused = true;
        }),
        load: vi.fn(),
        remove: vi.fn(),
        addEventListener: target.addEventListener,
        removeEventListener: target.removeEventListener
      };
      return video;
    };

    const audioCtx = {
      state: 'suspended',
      sampleRate: 44_100,
      destination: {},
      createBuffer: vi.fn(() => ({})),
      createBufferSource: vi.fn(() => ({
        buffer: null,
        loop: false,
        connect: vi.fn(),
        start: vi.fn(),
        stop: vi.fn(),
        disconnect: vi.fn()
      })),
      createGain: vi.fn(() => ({
        gain: { value: 1 },
        connect: vi.fn(),
        disconnect: vi.fn()
      })),
      resume: vi.fn(async () => {
        audioCtx.state = 'running';
      }),
      close: vi.fn(async () => {
        audioCtx.state = 'closed';
      }),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    };

    setMockDocument({
      visibilityState: 'visible',
      body: { appendChild: vi.fn() },
      createElement: vi.fn(createVideo),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    });
    setMockWindow({
      AudioContext: vi.fn(function () {
        return audioCtx;
      }),
      addEventListener: winTarget.addEventListener,
      removeEventListener: winTarget.removeEventListener
    });
    setMockNavigator({
      wakeLock: { request: vi.fn().mockRejectedValue(new DOMException('NotAllowedError', 'NotAllowedError')) }
    });

    const mgr = new WakeLockManager();
    expect(await mgr.enable()).toBe(true);
    expect(mgr.isActive()).toBe(true);
    expect(mgr.getNeedsGesture()).toBe(true);
    expect(mgr.getState()).toEqual({
      active: true,
      needsGesture: true,
      layers: { native: false, video: false, audio: true, webLock: false }
    });
    expect(winTarget.listenerCount('click')).toBe(1);
    expect(winTarget.listenerCount('touchend')).toBe(1);
    expect(winTarget.listenerCount('keydown')).toBe(1);

    // Click while video still fails keeps listeners armed and needsGesture true.
    winTarget.dispatch('click');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(mgr.getNeedsGesture()).toBe(true);
    expect(winTarget.listenerCount('click')).toBe(1);

    // Even when muted video succeeds, navigator.wakeLock is still failing so needsGesture stays true.
    allowVideoPlay = true;
    winTarget.dispatch('click');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(mgr.isActive()).toBe(true);
    expect(mgr.getNeedsGesture()).toBe(true);
    expect(mgr.getState().layers).toEqual({
      native: false,
      video: true,
      audio: true,
      webLock: false
    });
    expect(winTarget.listenerCount('click')).toBe(1);

    // Once native wakeLock succeeds on click, needsGesture clears and gesture listeners detach.
    setMockNavigator({
      wakeLock: {
        request: vi.fn().mockResolvedValue({
          released: false,
          release: vi.fn().mockResolvedValue(undefined),
          addEventListener: vi.fn(),
          removeEventListener: vi.fn()
        })
      }
    });
    winTarget.dispatch('click');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(mgr.isActive()).toBe(true);
    expect(mgr.getNeedsGesture()).toBe(false);
    expect(mgr.getState().layers).toEqual({
      native: true,
      video: true,
      audio: true,
      webLock: false
    });
    expect(winTarget.listenerCount('click')).toBe(0);
    expect(winTarget.listenerCount('touchend')).toBe(0);
    expect(winTarget.listenerCount('keydown')).toBe(0);

    await mgr.disable();
  });

  it('settles enable() within 1500ms when wakeLock.request() and video.play() never resolve, and keeps native success if only audio hangs', async () => {
    vi.useFakeTimers();

    const winTarget = createMockEventTarget();
    const video = {
      src: '',
      muted: false,
      loop: false,
      playsInline: false,
      width: 0,
      height: 0,
      paused: true,
      style: { cssText: '' },
      setAttribute: vi.fn(),
      play: vi.fn(() => new Promise<void>(() => {})),
      pause: vi.fn(),
      load: vi.fn(),
      remove: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    };
    setMockDocument({
      visibilityState: 'visible',
      body: { appendChild: vi.fn() },
      createElement: vi.fn(() => video),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    });
    setMockWindow({
      addEventListener: winTarget.addEventListener,
      removeEventListener: winTarget.removeEventListener
    });
    setMockNavigator({
      wakeLock: { request: vi.fn(() => new Promise(() => {})) }
    });

    const mgr1 = new WakeLockManager();
    const p1 = mgr1.enable();
    await vi.advanceTimersByTimeAsync(1_500);
    expect(await p1).toBe(false);
    expect(mgr1.getNeedsGesture()).toBe(true);
    expect(video.remove).toHaveBeenCalledTimes(1);
    await mgr1.disable();

    // When native wakeLock succeeds while audioCtx.resume() hangs, active=true and needsGesture=false.
    const audioCtx = {
      state: 'suspended',
      sampleRate: 44_100,
      destination: {},
      createBuffer: vi.fn(() => ({})),
      createBufferSource: vi.fn(() => ({
        buffer: null,
        loop: false,
        connect: vi.fn(),
        start: vi.fn(),
        stop: vi.fn(),
        disconnect: vi.fn()
      })),
      createGain: vi.fn(() => ({
        gain: { value: 1 },
        connect: vi.fn(),
        disconnect: vi.fn()
      })),
      resume: vi.fn(() => new Promise<void>(() => {})),
      close: vi.fn(async () => {}),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    };
    setMockDocument(undefined);
    setMockWindow({
      AudioContext: vi.fn(function () {
        return audioCtx;
      }),
      addEventListener: winTarget.addEventListener,
      removeEventListener: winTarget.removeEventListener
    });
    setMockNavigator({
      wakeLock: {
        request: vi.fn().mockResolvedValue({
          released: false,
          release: vi.fn().mockResolvedValue(undefined),
          addEventListener: vi.fn(),
          removeEventListener: vi.fn()
        })
      }
    });

    const mgr2 = new WakeLockManager();
    const p2 = mgr2.enable();
    await vi.advanceTimersByTimeAsync(1_500);
    expect(await p2).toBe(true);
    expect(mgr2.isActive()).toBe(true);
    expect(mgr2.getNeedsGesture()).toBe(false);
    expect(mgr2.getState().layers).toEqual({
      native: true,
      video: false,
      audio: false,
      webLock: false
    });
    await mgr2.disable();
  });

  it('clears needsGesture via muted video on legacy browsers without navigator.wakeLock', async () => {
    const winTarget = createMockEventTarget();
    let allowVideoPlay = false;
    const createVideo = () => {
      const target = createMockEventTarget();
      const video = {
        src: '',
        muted: false,
        defaultMuted: false,
        loop: false,
        playsInline: false,
        width: 0,
        height: 0,
        currentTime: 0,
        paused: true,
        style: { cssText: '' },
        setAttribute: vi.fn(),
        play: vi.fn(async () => {
          if (!allowVideoPlay) {
            throw new DOMException('NotAllowedError', 'NotAllowedError');
          }
          video.paused = false;
        }),
        pause: vi.fn(() => {
          video.paused = true;
        }),
        load: vi.fn(),
        remove: vi.fn(),
        addEventListener: target.addEventListener,
        removeEventListener: target.removeEventListener
      };
      return video;
    };
    setMockNavigator({});
    setMockDocument({
      visibilityState: 'visible',
      body: { appendChild: vi.fn() },
      createElement: vi.fn(createVideo),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    });
    setMockWindow({
      addEventListener: winTarget.addEventListener,
      removeEventListener: winTarget.removeEventListener
    });

    const mgr = new WakeLockManager();
    expect(await mgr.enable()).toBe(false);
    expect(mgr.getNeedsGesture()).toBe(true);
    expect(winTarget.listenerCount('click')).toBe(1);

    allowVideoPlay = true;
    winTarget.dispatch('click');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(mgr.isActive()).toBe(true);
    expect(mgr.getNeedsGesture()).toBe(false);
    expect(winTarget.listenerCount('click')).toBe(0);
    await mgr.disable();
  });

  it('lets a user gesture supersede an in-flight non-gesture acquire and releases the stale sentinel', async () => {
    const winTarget = createMockEventTarget();
    let resolveStale!: (sentinel: {
      released: boolean;
      release: ReturnType<typeof vi.fn>;
      addEventListener: ReturnType<typeof vi.fn>;
      removeEventListener: ReturnType<typeof vi.fn>;
    }) => void;
    const staleRelease = vi.fn(async () => {});
    const freshSentinel = {
      released: false,
      release: vi.fn(async () => {}),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    };
    const request = vi
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveStale = resolve;
          })
      )
      .mockResolvedValueOnce(freshSentinel);

    setMockNavigator({ wakeLock: { request } });
    setMockWindow({
      addEventListener: winTarget.addEventListener,
      removeEventListener: winTarget.removeEventListener
    });

    const mgr = new WakeLockManager();
    const stalePromise = mgr.enable();
    expect(request).toHaveBeenCalledTimes(1);

    // Gesture call supersedes the hanging non-gesture acquire synchronously.
    const gesturePromise = mgr.enable({ fromGesture: true });
    expect(request).toHaveBeenCalledTimes(2);
    expect(await gesturePromise).toBe(true);
    expect(mgr.isActive()).toBe(true);
    expect(mgr.getNeedsGesture()).toBe(false);

    // Late resolution of stale non-gesture sentinel must release immediately without clobbering fresh one.
    resolveStale({
      released: false,
      release: staleRelease,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    });
    expect(await stalePromise).toBe(false);
    expect(staleRelease).toHaveBeenCalledTimes(1);
    expect(freshSentinel.release).not.toHaveBeenCalled();
    expect(mgr.isActive()).toBe(true);

    await mgr.disable();
    expect(freshSentinel.release).toHaveBeenCalledTimes(1);
  });

  it('re-arms needsGesture and capture-phase gesture listeners on sentinel release, tracks lastNativeError, and handles pageshow', async () => {
    const docTarget = createMockEventTarget();
    const winTarget = createMockEventTarget();
    const doc = {
      visibilityState: 'visible',
      addEventListener: docTarget.addEventListener,
      removeEventListener: docTarget.removeEventListener
    };
    const winAddSpy = vi.fn(
      (type: string, listener: () => void, _opts?: AddEventListenerOptions | boolean) => {
        winTarget.addEventListener(type, listener);
      }
    );
    const winRemoveSpy = vi.fn(
      (type: string, listener: () => void, _opts?: EventListenerOptions | boolean) => {
        winTarget.removeEventListener(type, listener);
      }
    );

    const makeSentinel = () => {
      const target = createMockEventTarget();
      return {
        released: false,
        addEventListener: target.addEventListener,
        removeEventListener: target.removeEventListener,
        release: vi.fn(async () => {}),
        dispatch: target.dispatch
      };
    };
    const s1 = makeSentinel();
    const s2 = makeSentinel();
    const s3 = makeSentinel();
    const request = vi
      .fn()
      .mockRejectedValueOnce(new DOMException('Permission denied', 'NotAllowedError'))
      .mockResolvedValueOnce(s1)
      .mockResolvedValueOnce(s2)
      .mockResolvedValueOnce(s3);

    setMockDocument(doc);
    setMockWindow({ addEventListener: winAddSpy, removeEventListener: winRemoveSpy });
    setMockNavigator({ wakeLock: { request } });

    const mgr = new WakeLockManager();
    expect(mgr.getLastNativeError()).toBeNull();
    expect(await mgr.enable()).toBe(false);
    expect(mgr.getNeedsGesture()).toBe(true);
    expect(mgr.getLastNativeError()).toBe('NotAllowedError: Permission denied');
    expect(winAddSpy).toHaveBeenCalledWith('click', expect.any(Function), {
      passive: true,
      capture: true
    });
    expect(winTarget.listenerCount('pageshow')).toBe(1);

    // Tap succeeds -> clears lastNativeError and detaches capture-phase listeners.
    winTarget.dispatch('touchend');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(mgr.isActive()).toBe(true);
    expect(mgr.getNeedsGesture()).toBe(false);
    expect(mgr.getLastNativeError()).toBeNull();
    expect(winRemoveSpy).toHaveBeenCalledWith('click', expect.any(Function), true);

    // Sentinel release re-arms needsGesture & capture listeners without synchronously calling request().
    s1.released = true;
    s1.dispatch('release');
    expect(request).toHaveBeenCalledTimes(2);
    expect(mgr.isActive()).toBe(false);
    expect(mgr.getNeedsGesture()).toBe(true);
    expect(winTarget.listenerCount('click')).toBe(1);

    // visibilitychange -> visible re-acquires s2.
    docTarget.dispatch('visibilitychange');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(request).toHaveBeenCalledTimes(3);
    expect(mgr.isActive()).toBe(true);
    expect(mgr.getNeedsGesture()).toBe(false);

    // Release again, then pageshow (bfcache restore) re-acquires s3.
    s2.released = true;
    s2.dispatch('release');
    expect(mgr.isActive()).toBe(false);
    winTarget.dispatch('pageshow');
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    expect(request).toHaveBeenCalledTimes(4);
    expect(mgr.isActive()).toBe(true);

    // Sync throw records error string; disable clears it and detaches pageshow.
    s3.released = true;
    s3.dispatch('release');
    request.mockImplementationOnce(() => {
      throw new Error('sync boom');
    });
    await mgr.enable({ fromGesture: true });
    expect(mgr.getLastNativeError()).toBe('Error: sync boom');

    await mgr.disable();
    expect(mgr.getLastNativeError()).toBeNull();
    expect(winTarget.listenerCount('pageshow')).toBe(0);
    expect(docTarget.listenerCount('visibilitychange')).toBe(0);
  });
});

describe('TelemetryTracker', () => {
  it('tracks rolling durations, tasks/min, bytes, active lanes, and ring buffer samples', () => {
    let currentMs = 10_000;
    const tracker = new TelemetryTracker({
      maxSamples: 3,
      maxDurations: 4,
      windowMs: 60_000,
      now: () => currentMs
    });

    tracker.setActiveLanes(2);
    tracker.recordTaskCompleted(100);
    currentMs += 10_000;
    tracker.recordTaskCompleted(200);
    tracker.recordBytesFetched(1024);
    currentMs += 10_000;
    tracker.recordTaskFailed(300);
    tracker.recordTaskCompleted(400);
    tracker.recordBytesFetched(2048);

    // Invalid inputs are ignored.
    tracker.recordTaskCompleted(-50);
    tracker.recordBytesFetched(-100);

    const s1 = tracker.sample();
    expect(s1.activeLanes).toBe(2);
    expect(s1.tasksPerMin).toBe(4); // 4 completions (including the 4th call) in 60s window
    expect(s1.avgMs).toBe(250);

    // Push past maxSamples = 3 and maxDurations = 4.
    currentMs += 10_000;
    tracker.recordTaskCompleted(500);
    tracker.sample();
    currentMs += 10_000;
    tracker.setActiveLanes(1);
    tracker.sample();
    currentMs += 10_000;
    tracker.sample();

    const samples = tracker.getSamples();
    expect(samples).toHaveLength(3);
    expect(samples[samples.length - 1].activeLanes).toBe(1);

    // Mutating returned snapshot does not alter internal state.
    samples[0].activeLanes = 999;
    expect(tracker.getSamples()[0].activeLanes).toBe(2);

    // Advance clock past window so early completions expire.
    currentMs += 60_000;
    expect(tracker.getTasksPerMin()).toBe(0);

    const snap = tracker.getSnapshot();
    expect(snap.completed).toBe(5);
    expect(snap.failed).toBe(1);
    expect(snap.bytesFetched).toBe(3072);
    expect(snap.p95Ms).toBe(500);
    expect(snap.avgMs).toBe(350); // (200 + 300 + 400 + 500) / 4

    tracker.reset();
    expect(tracker.getSnapshot()).toEqual({
      completed: 0,
      failed: 0,
      bytesFetched: 0,
      activeLanes: 0,
      avgMs: 0,
      p95Ms: 0,
      tasksPerMin: 0,
      samples: []
    });
  });

  it('builds RunnerPerformanceTelemetry with RTT, battery, load, and real heap metrics', () => {
    let currentMs = 1_000;
    const tracker = new TelemetryTracker({
      windowMs: 60_000,
      now: () => currentMs
    });

    // Empty durations omit p95TaskMs; invalid RTT is ignored.
    tracker.recordRtt(-5);
    tracker.recordRtt(Number.NaN);
    const initial = tracker.buildRunnerTelemetry({
      maxLanes: 4,
      connectionState: 'reconnecting'
    });
    expect(initial.p95TaskMs).toBeUndefined();
    expect(initial.networkRttMs).toBeUndefined();
    expect(initial.cpuLoadPct).toBe(0);
    expect(initial.connectionState).toBe('reconnecting');
    // Node process.memoryUsage() provides real heap metrics in tests.
    expect(initial.heapUsedMb).toBeGreaterThan(0);
    expect(initial.heapTotalMb).toBeGreaterThanOrEqual(initial.heapUsedMb!);

    tracker.setActiveLanes(3);
    tracker.recordRtt(42.5);
    tracker.recordTaskCompleted(100);
    currentMs += 1_000;
    tracker.recordTaskCompleted(300);

    const perf = globalThis.performance as { memory?: unknown };
    const originalMemory = perf.memory;
    try {
      perf.memory = {
        usedJSHeapSize: 128 * 1024 * 1024,
        totalJSHeapSize: 256 * 1024 * 1024
      };
      const built = tracker.buildRunnerTelemetry({
        maxLanes: 4,
        connectionState: 'connected',
        batteryLevel: 1.5,
        batteryCharging: true
      });
      expect(built.sampledAt).toBe(2_000);
      expect(built.activeLanes).toBe(3);
      expect(built.maxLanes).toBe(4);
      expect(built.cpuLoadPct).toBe(75);
      expect(built.tasksPerMin).toBe(2);
      expect(built.avgTaskMs).toBe(200);
      expect(built.p95TaskMs).toBe(300);
      expect(built.networkRttMs).toBe(42.5);
      expect(built.connectionState).toBe('connected');
      expect(built.heapUsedMb).toBe(128);
      expect(built.heapTotalMb).toBe(256);
      expect(built.batteryLevel).toBe(1);
      expect(built.batteryCharging).toBe(true);
    } finally {
      if (originalMemory === undefined) {
        delete perf.memory;
      } else {
        perf.memory = originalMemory;
      }
    }

    tracker.reset();
    const afterReset = tracker.buildRunnerTelemetry({
      maxLanes: 0,
      connectionState: 'disconnected'
    });
    expect(afterReset.networkRttMs).toBeUndefined();
    expect(afterReset.cpuLoadPct).toBe(0);
    expect(afterReset.connectionState).toBe('disconnected');
  });

  it('samples browser battery once, tracks levelchange/chargingchange, rounds to 2 decimals, and no-ops safely when unavailable', async () => {
    resetBrowserBatteryCache();
    try {
      // Missing getBattery (Safari/iOS/Node): returns null and omits fields.
      setMockNavigator({});
      expect(await sampleBrowserBattery()).toBeNull();
      expect(getCachedBrowserBattery()).toBeNull();
      const tracker = new TelemetryTracker({ now: () => 5_000 });
      const noBat = tracker.buildRunnerTelemetry({
        maxLanes: 2,
        connectionState: 'connected'
      });
      expect(noBat.batteryLevel).toBeUndefined();
      expect(noBat.batteryCharging).toBeUndefined();

      // Mock BatteryManager with event target and fractional level.
      const target = createMockEventTarget();
      const manager = {
        level: 0.844,
        charging: false,
        addEventListener: target.addEventListener.bind(target),
        removeEventListener: target.removeEventListener.bind(target)
      };
      const getBattery = vi.fn().mockResolvedValue(manager);
      setMockNavigator({ getBattery });

      const first = await sampleBrowserBattery();
      const second = await sampleBrowserBattery();
      expect(getBattery).toHaveBeenCalledTimes(1);
      expect(first).toEqual({ batteryLevel: 0.84, batteryCharging: false });
      expect(second).toEqual({ batteryLevel: 0.84, batteryCharging: false });

      const built1 = tracker.buildRunnerTelemetry({
        maxLanes: 2,
        connectionState: 'connected'
      });
      expect(built1.batteryLevel).toBe(0.84);
      expect(built1.batteryCharging).toBe(false);

      // Live updates via levelchange & chargingchange events.
      manager.level = 0.916;
      manager.charging = true;
      target.dispatch('levelchange');
      target.dispatch('chargingchange');

      const built2 = tracker.buildRunnerTelemetry({
        maxLanes: 2,
        connectionState: 'connected'
      });
      expect(built2.batteryLevel).toBe(0.92);
      expect(built2.batteryCharging).toBe(true);

      // Explicit caller overrides take precedence and round to 2 decimals.
      const builtOverride = tracker.buildRunnerTelemetry({
        maxLanes: 2,
        connectionState: 'connected',
        batteryLevel: 0.236,
        batteryCharging: false
      });
      expect(builtOverride.batteryLevel).toBe(0.24);
      expect(builtOverride.batteryCharging).toBe(false);

      resetBrowserBatteryCache();
      expect(target.listenerCount('levelchange')).toBe(0);
      expect(target.listenerCount('chargingchange')).toBe(0);
      expect(getCachedBrowserBattery()).toBeNull();

      // Rejecting getBattery degrades cleanly to null without throwing.
      setMockNavigator({ getBattery: vi.fn().mockRejectedValue(new Error('denied')) });
      expect(await sampleBrowserBattery()).toBeNull();
    } finally {
      resetBrowserBatteryCache();
    }
  });
});

describe('GoalProgressTracker', () => {
  it('computes progress, unitsPerSec, and etaMs deterministically', () => {
    let currentMs = 5_000;
    const tracker = new GoalProgressTracker({
      now: () => currentMs,
      unitLabel: 'numbers'
    });

    currentMs += 2_000; // 2s elapsed
    const mid = tracker.update({
      unitsDone: 250,
      unitsTotal: 1_000,
      stage: 'sieving',
      message: 'Quarter done'
    });
    expect(mid.progress).toBeCloseTo(0.25, 6);
    expect(mid.unitsDone).toBe(250);
    expect(mid.unitsTotal).toBe(1_000);
    expect(mid.unitLabel).toBe('numbers');
    expect(mid.unitsPerSec).toBeCloseTo(125, 6);
    expect(mid.etaMs).toBeCloseTo(6_000, 6);
    expect(mid.stage).toBe('sieving');
    expect(mid.message).toBe('Quarter done');

    currentMs += 2_000; // 4s elapsed
    const done = tracker.update({
      unitsDone: 1_000,
      message: 'Finished'
    });
    expect(done.progress).toBe(1);
    expect(done.unitsPerSec).toBeCloseTo(250, 6);
    expect(done.etaMs).toBe(0);
    expect(done.message).toBe('Finished');

    // Explicit progress override and fallback ETA when units are absent.
    tracker.reset(10_000);
    currentMs = 15_000; // 5s elapsed
    const explicit = tracker.update({ progress: 0.5, stage: 'render' });
    expect(explicit.progress).toBe(0.5);
    expect(explicit.unitsPerSec).toBeUndefined();
    expect(explicit.etaMs).toBeCloseTo(5_000, 6);
    expect(explicit.stage).toBe('render');

    const clamped = tracker.update({ progress: 2.5 });
    expect(clamped.progress).toBe(1);
    expect(clamped.etaMs).toBe(0);
  });

  it('computes unitsPerSec and etaMs from new work delta after checkpoint resume', () => {
    let currentMs = 10_000;
    const tracker = new GoalProgressTracker({
      now: () => currentMs,
      startedAt: currentMs,
      baselineUnitsDone: 500,
      unitLabel: 'rows'
    });

    // Initial snapshot matching checkpoint reports no rate or ETA yet.
    const initial = tracker.update({
      progress: 0.5,
      unitsDone: 500,
      unitsTotal: 1_000
    });
    expect(initial.unitsPerSec).toBeUndefined();
    expect(initial.etaMs).toBeUndefined();

    // After 2s and 100 NEW units (600 total), rate is 50/s and ETA for 400 remaining is 8s.
    currentMs += 2_000;
    const resumed = tracker.update({
      unitsDone: 600,
      unitsTotal: 1_000
    });
    expect(resumed.progress).toBeCloseTo(0.6, 6);
    expect(resumed.unitsPerSec).toBeCloseTo(50, 6);
    expect(resumed.etaMs).toBeCloseTo(8_000, 6);

    // Even if time elapses with zero new units, no bogus progress-based ETA is emitted.
    tracker.reset(20_000, 200);
    currentMs = 25_000;
    const stalled = tracker.update({
      progress: 0.2,
      unitsDone: 200,
      unitsTotal: 1_000
    });
    expect(stalled.unitsPerSec).toBeUndefined();
    expect(stalled.etaMs).toBeUndefined();

    // Non-finite unitsPerSec / etaMs from extreme values are omitted.
    tracker.reset(0, 0);
    currentMs = 1e-300;
    const infRate = tracker.update({
      unitsDone: 1e100,
      unitsTotal: 1e200
    });
    expect(infRate.unitsPerSec).toBeUndefined();
    expect(infRate.etaMs).toBeUndefined();

    tracker.reset(0, 0);
    currentMs = 1_000;
    const infEta = tracker.update({
      unitsDone: 1e-300,
      unitsTotal: Number.MAX_VALUE
    });
    expect(infEta.unitsPerSec).toBe(1e-300);
    expect(infEta.etaMs).toBeUndefined();
  });
});
