import { afterEach, describe, expect, it, vi } from 'vitest';
import type { AssetRef, DeviceCapabilities } from '@tabgrid/protocol';
import {
  benchmarkCpuGflops,
  benchmarkGpuGflops,
  formatDeviceSummary,
  probeCapabilities,
  type GpuAdapterLike
} from '../src/capabilities.js';
import { OpfsAssetCache } from '../src/opfs_cache.js';
import { WakeLockManager } from '../src/wake_lock.js';
import { TelemetryTracker } from '../src/telemetry.js';

const originalNavigatorDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
const originalDocumentDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'document');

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
    expect((await probeCapabilities({ runBenchmark: false })).platform).toBe('ios');

    setMockNavigator({
      userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)',
      platform: 'MacIntel',
      maxTouchPoints: 5
    });
    expect((await probeCapabilities({ runBenchmark: false })).platform).toBe('ios');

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
});
