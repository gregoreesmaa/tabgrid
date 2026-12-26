import { describe, expect, it, vi } from 'vitest';
import type { DeviceCapabilities, TaskRecord } from '@tabgrid/protocol';
import {
  GridClient,
  JsModuleExecutor,
  VolunteerNode,
  WASM_SIMD_PROBE,
  WebGpuComputeExecutor,
  benchmarkCpuGflops,
  benchmarkGpuGflops,
  computeRobustMedian,
  createDefaultRegistry,
  detectWasmSimd,
  type BenchmarkCpuOptions,
  type BenchmarkGpuOptions,
  type ExecutorContext,
  type GpuAdapterLike,
  type GpuBufferLike,
  type GpuDeviceLike,
  type GpuLike,
} from '../src/index.js';

function makeCapabilities(): DeviceCapabilities {
  return {
    webgpu: false,
    shaderF16: false,
    maxBufferSize: 0,
    wasmSimd: true,
    cores: 4,
    memoryGb: 8,
    opfs: false,
    wakeLock: false,
    platform: 'linux',
    gpuVendor: '',
    gpuRenderer: '',
    tags: [],
  };
}

function makeTask(entrypoint: string): TaskRecord {
  const now = Date.now();
  return {
    id: 'task-sdk-1',
    jobId: 'job-sdk-1',
    key: 'key-sdk-1',
    executor: 'js-module',
    entrypoint,
    payload: { value: 42 },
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

function makeExecContext(task: TaskRecord): ExecutorContext {
  return {
    task,
    capabilities: makeCapabilities(),
    fetchAsset: async () => new ArrayBuffer(0),
    reportProgress: () => {},
    signal: new AbortController().signal,
  };
}

describe('SDK public exports & unified WebGPU types', () => {
  it('exports benchmark helpers, WASM SIMD probe, and unified GpuAdapterLike compatible with both benchmarkGpuGflops and WebGpuComputeExecutor', async () => {
    expect(WASM_SIMD_PROBE).toBeInstanceOf(Uint8Array);
    expect(WASM_SIMD_PROBE.byteLength).toBeGreaterThan(0);
    expect(typeof detectWasmSimd()).toBe('boolean');
    expect(computeRobustMedian([10, 100, 12, 11, 13, 1, 12])).toBe(12);

    const cpuOpts: BenchmarkCpuOptions = {
      warmupRounds: 0,
      rounds: 2,
      innerIters: 64,
      batchesPerRound: 1,
    };
    expect(benchmarkCpuGflops(cpuOpts)).toBeGreaterThanOrEqual(0);

    let tick = 0;
    const gpuOpts: BenchmarkGpuOptions = {
      warmupDispatches: 1,
      timedDispatches: 3,
      nowMs: () => {
        tick += 5;
        return tick;
      },
    };

    const outputBytes = new Float32Array([7, 8]).buffer;
    const mockBuffer: GpuBufferLike = {
      mapAsync: vi.fn().mockResolvedValue(undefined),
      getMappedRange: vi.fn().mockReturnValue(outputBytes),
      unmap: vi.fn(),
      destroy: vi.fn(),
    };
    const mockDevice: GpuDeviceLike = {
      queue: {
        writeBuffer: vi.fn(),
        submit: vi.fn(),
        onSubmittedWorkDone: vi.fn().mockResolvedValue(undefined),
      },
      createShaderModule: vi.fn().mockReturnValue({}),
      createBuffer: vi.fn().mockReturnValue(mockBuffer),
      createComputePipeline: vi.fn().mockReturnValue({
        getBindGroupLayout: vi.fn().mockReturnValue({}),
      }),
      createBindGroup: vi.fn().mockReturnValue({}),
      createCommandEncoder: vi.fn().mockReturnValue({
        beginComputePass: vi.fn().mockReturnValue({
          setPipeline: vi.fn(),
          setBindGroup: vi.fn(),
          dispatchWorkgroups: vi.fn(),
          end: vi.fn(),
        }),
        copyBufferToBuffer: vi.fn(),
        finish: vi.fn().mockReturnValue({}),
      }),
      destroy: vi.fn(),
    };
    const adapter: GpuAdapterLike = {
      features: { has: () => true },
      limits: { maxBufferSize: 1024 * 1024 },
      info: { vendor: 'test', description: 'Test GPU' },
      requestDevice: vi.fn().mockResolvedValue(mockDevice),
    };

    const gflops = await benchmarkGpuGflops(adapter, gpuOpts);
    expect(gflops).toBeGreaterThan(0);

    const gpu: GpuLike = {
      requestAdapter: vi.fn().mockResolvedValue(adapter),
    };
    const executor = new WebGpuComputeExecutor({ gpu });
    const gpuTask: TaskRecord = {
      ...makeTask(''),
      executor: 'webgpu-compute',
      payload: { wgsl: '@compute @workgroup_size(1) fn main() {}', input: [1, 2], outputLength: 2 },
    };
    const res = await executor.execute(makeExecContext(gpuTask));
    expect(res.output).toEqual([7, 8]);
  });
});

describe('GridClient & VolunteerNode authToken support', () => {
  it('sends Authorization: Bearer header on HTTP calls and ?token= on SSE and offline URLs', async () => {
    const fetchCalls: Array<{ url: string; init?: RequestInit }> = [];
    const fetchImpl: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      fetchCalls.push({ url: String(input), init });
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    }) as typeof fetch;

    const sseUrls: string[] = [];
    class FakeEventSource {
      static readonly CLOSED = 2;
      readyState = 1;
      onopen: ((ev: Event) => void) | null = null;
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: ((ev: Event) => void) | null = null;
      constructor(url: string) {
        sseUrls.push(url);
      }
      addEventListener(): void {}
      close(): void {
        this.readyState = 2;
      }
    }

    const token = 'sec/ret+tok=1';
    const client = new GridClient('http://localhost:8787/', {
      fetchImpl,
      eventSourceImpl: FakeEventSource as unknown as typeof EventSource,
      authToken: `  ${token}  `,
    });

    expect(client.getAuthToken()).toBe(token);
    expect(client.getOfflineUrl('w-1')).toBe(
      `http://localhost:8787/api/workers/w-1/offline?token=${encodeURIComponent(token)}`,
    );

    await client.pingHealth();
    await client.getSnapshot();
    await client.register({ capabilities: makeCapabilities() });

    expect(fetchCalls).toHaveLength(3);
    for (const call of fetchCalls) {
      const headers = call.init?.headers as Record<string, string> | undefined;
      expect(headers?.Authorization).toBe(`Bearer ${token}`);
    }
    const postHeaders = fetchCalls[2]!.init?.headers as Record<string, string>;
    expect(postHeaders['Content-Type']).toBe('application/json');

    const unsub = client.subscribeEvents(() => {});
    expect(sseUrls).toEqual([
      `http://localhost:8787/api/events?token=${encodeURIComponent(token)}`,
    ]);
    unsub();
  });

  it('omits Authorization header and token query param when authToken is not set', async () => {
    const fetchCalls: Array<{ url: string; init?: RequestInit }> = [];
    const fetchImpl: typeof fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      fetchCalls.push({ url: String(input), init });
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as typeof fetch;

    const sseUrls: string[] = [];
    class FakeEventSource {
      static readonly CLOSED = 2;
      readyState = 1;
      onopen: ((ev: Event) => void) | null = null;
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: ((ev: Event) => void) | null = null;
      constructor(url: string) {
        sseUrls.push(url);
      }
      addEventListener(): void {}
      close(): void {}
    }

    const client = new GridClient('http://localhost:8787', {
      fetchImpl,
      eventSourceImpl: FakeEventSource as unknown as typeof EventSource,
    });

    expect(client.getOfflineUrl('w-1')).toBe('http://localhost:8787/api/workers/w-1/offline');
    await client.pingHealth();
    expect(fetchCalls[0]!.init?.headers).toBeUndefined();

    const unsub = client.subscribeEvents(() => {});
    expect(sseUrls).toEqual(['http://localhost:8787/api/events']);
    unsub();
  });

  it('propagates VolunteerNodeOptions.authToken to GridClient', () => {
    const client = new GridClient('http://localhost:8787');
    expect(client.getAuthToken()).toBeUndefined();
    new VolunteerNode({ client, authToken: 'node-token-123' });
    expect(client.getAuthToken()).toBe('node-token-123');
  });
});

describe('JsModuleExecutor sameOriginOnly & allowedOrigins guard', () => {
  it('allows relative and same-origin URLs and rejects cross-origin URLs when sameOriginOnly is true', async () => {
    const loader = vi.fn().mockResolvedValue({
      run: (payload: Record<string, unknown>) => ({ ok: true, value: payload.value }),
    });
    const executor = new JsModuleExecutor({
      baseUrl: 'http://localhost:8787',
      sameOriginOnly: true,
      loader,
    });

    const relRes = await executor.execute(makeExecContext(makeTask('/tasks/mod.js')));
    expect(relRes).toEqual({ ok: true, value: 42 });
    expect(loader).toHaveBeenLastCalledWith('http://localhost:8787/tasks/mod.js');

    const sameRes = await executor.execute(
      makeExecContext(makeTask('http://localhost:8787/other/mod.js')),
    );
    expect(sameRes).toEqual({ ok: true, value: 42 });

    await expect(
      executor.execute(makeExecContext(makeTask('https://evil.example.com/mod.js'))),
    ).rejects.toThrow(/sameOriginOnly/);

    await expect(
      executor.execute(makeExecContext(makeTask('http://localhost:9999/mod.js'))),
    ).rejects.toThrow(/sameOriginOnly/);
  });

  it('allows cross-origin URLs by default when sameOriginOnly is false', async () => {
    const loader = vi.fn().mockResolvedValue({ run: () => 'remote-ok' });
    const executor = new JsModuleExecutor({
      baseUrl: 'http://localhost:8787',
      loader,
    });
    const res = await executor.execute(
      makeExecContext(makeTask('https://cdn.example.com/mod.js')),
    );
    expect(res).toBe('remote-ok');
  });

  it('supports explicit allowedOrigins list and createDefaultRegistry forwarding', async () => {
    const loader = vi.fn().mockResolvedValue({ run: () => 'cdn-ok' });
    const executor = new JsModuleExecutor({
      baseUrl: 'http://localhost:8787',
      allowedOrigins: ['https://cdn.example.com'],
      loader,
    });

    await expect(
      executor.execute(makeExecContext(makeTask('https://cdn.example.com/task.js'))),
    ).resolves.toBe('cdn-ok');

    await expect(
      executor.execute(makeExecContext(makeTask('https://untrusted.example.com/task.js'))),
    ).rejects.toThrow(/not in allowed origins/);

    const registry = createDefaultRegistry({
      baseUrl: 'http://localhost:8787',
      sameOriginOnly: true,
    });
    const regExec = registry.get('js-module')!;
    await expect(
      regExec.execute(makeExecContext(makeTask('https://evil.example.com/x.js'))),
    ).rejects.toThrow(/sameOriginOnly/);
  });
});
