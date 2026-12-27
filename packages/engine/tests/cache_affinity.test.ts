import type {
  DeviceCapabilities,
  LeaseGrant,
  TaskRecord,
  WorkerRecord
} from '@tabgrid/protocol';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { GridClient, type HeartbeatBody, type HeartbeatResponse } from '../src/client.js';
import { ExecutorRegistry } from '../src/executors/index.js';
import { OpfsAssetCache } from '../src/opfs_cache.js';
import { VolunteerNode } from '../src/scheduler.js';

type HeartbeatWithAffinity = HeartbeatBody & {
  cachedAssetHashes?: string[];
};

const originalNavigatorDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');

function restoreNavigator(): void {
  if (originalNavigatorDescriptor) {
    Object.defineProperty(globalThis, 'navigator', originalNavigatorDescriptor);
  } else {
    Reflect.deleteProperty(globalThis, 'navigator');
  }
}

async function sha256Hex(data: Uint8Array): Promise<string> {
  const copy = new Uint8Array(data.byteLength);
  copy.set(data);
  const digest = await globalThis.crypto.subtle.digest('SHA-256', copy.buffer);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function makeCapabilities(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
    webgpu: false,
    shaderF16: false,
    maxBufferSize: 0,
    wasmSimd: true,
    cores: 4,
    memoryGb: 8,
    opfs: true,
    wakeLock: false,
    platform: 'linux',
    gpuVendor: '',
    gpuRenderer: '',
    tags: ['test'],
    ...overrides
  };
}

function makeWorker(id = 'w-affinity', capabilities = makeCapabilities()): WorkerRecord {
  return {
    id,
    name: 'affinity-worker',
    status: 'online',
    capabilities,
    completedTasks: 0,
    failedTasks: 0,
    lastHeartbeatAt: 1_000,
    connectedAt: 1_000
  };
}

function makeTask(overrides: Partial<TaskRecord> = {}): TaskRecord {
  return {
    id: overrides.id ?? 't-aff-1',
    jobId: overrides.jobId ?? 'j-aff-1',
    key: overrides.key ?? 'shard-0',
    executor: overrides.executor ?? 'builtin-demo',
    payload: overrides.payload ?? {},
    assets: overrides.assets ?? [],
    status: overrides.status ?? 'leased',
    priority: overrides.priority ?? 0,
    attempts: overrides.attempts ?? 1,
    maxAttempts: overrides.maxAttempts ?? 3,
    timeoutMs: overrides.timeoutMs ?? 5_000,
    progress: overrides.progress ?? 0,
    createdAt: 1_000,
    updatedAt: 1_000
  };
}

function createMockClient(claimQueue: Array<LeaseGrant | null> = []) {
  let worker = makeWorker();
  const heartbeatPayloads: HeartbeatWithAffinity[] = [];

  const register = vi.fn(
    async (input: { id?: string; name?: string; capabilities: DeviceCapabilities }) => {
      worker = {
        ...makeWorker(input.id ?? 'w-affinity', input.capabilities),
        name: input.name
      };
      return worker;
    }
  );

  const heartbeat = vi.fn(
    async (_workerId: string, body: HeartbeatBody = {}): Promise<HeartbeatResponse> => {
      heartbeatPayloads.push(body as HeartbeatWithAffinity);
      if (body.capabilities) {
        worker = { ...worker, capabilities: body.capabilities };
      }
      return { worker, leaseExpiresAt: 90_000, rttMs: 8 };
    }
  );

  const claimTask = vi.fn(async (): Promise<LeaseGrant | null> => {
    return claimQueue.shift() ?? null;
  });

  const completeTask = vi.fn(async () => makeTask({ status: 'completed' }));

  const client = {
    pingHealth: vi.fn(async () => ({ ok: true, rttMs: 5 })),
    register,
    heartbeat,
    setOffline: vi.fn(async () => {}),
    claimTask,
    saveCheckpoint: vi.fn(),
    completeTask,
    failTask: vi.fn(async () => makeTask({ status: 'failed' })),
    subscribeEvents: vi.fn((_onEvent, onStatus?: (connected: boolean) => void) => {
      onStatus?.(true);
      return () => {};
    }),
    getOfflineUrl: vi.fn(() => 'http://localhost:8765/api/workers/w-affinity/offline')
  } as unknown as GridClient;

  return { client, register, heartbeat, claimTask, completeTask, heartbeatPayloads };
}

async function flushMicrotasks(count = 20): Promise<void> {
  for (let i = 0; i < count; i += 1) {
    await Promise.resolve();
  }
}

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  restoreNavigator();
});

describe('OpfsAssetCache.listCachedAssetHashes', () => {
  it('orders hashes newest-first (LRU), updates recency on cache hit, and clears on evictAll', async () => {
    restoreNavigator();
    const bytesA = new TextEncoder().encode('asset-alpha');
    const bytesB = new TextEncoder().encode('asset-beta');
    const bytesC = new TextEncoder().encode('asset-gamma');
    const [hashA, hashB, hashC] = await Promise.all([
      sha256Hex(bytesA),
      sha256Hex(bytesB),
      sha256Hex(bytesC)
    ]);

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/a')) return new Response(bytesA, { status: 200 });
      if (url.endsWith('/b')) return new Response(bytesB, { status: 200 });
      return new Response(bytesC, { status: 200 });
    });

    const cache = new OpfsAssetCache({ fetchImpl: fetchMock as unknown as typeof fetch });
    expect(cache.listCachedAssetHashes()).toEqual([]);

    await cache.getOrFetch({ id: 'a', url: 'https://example.com/a', sha256: hashA.toUpperCase() });
    await cache.getOrFetch({ id: 'b', url: 'https://example.com/b', sha256: hashB });
    await cache.getOrFetch({ id: 'c', url: 'https://example.com/c', sha256: hashC });

    expect(cache.listCachedAssetHashes()).toEqual([hashC, hashB, hashA]);

    // Cache hit on A promotes A to most-recently-used.
    await cache.getOrFetch({ id: 'a', url: 'https://example.com/a', sha256: hashA });
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(cache.listCachedAssetHashes()).toEqual([hashA, hashC, hashB]);

    await cache.evictAll();
    expect(cache.listCachedAssetHashes()).toEqual([]);
  });

  it('deduplicates hashes across OPFS and memory, normalizes case, and excludes non-hex entries', async () => {
    const files = new Map<string, { data: Uint8Array; lastModified: number }>();
    let tick = 100;

    const dir = {
      kind: 'directory' as const,
      async getDirectoryHandle() {
        return dir;
      },
      async getFileHandle(name: string, opts?: { create?: boolean }) {
        if (!files.has(name) && !opts?.create) {
          throw new Error(`Not found: ${name}`);
        }
        return {
          kind: 'file' as const,
          async getFile() {
            const entry = files.get(name);
            if (!entry) {
              throw new Error(`Not found: ${name}`);
            }
            return {
              size: entry.data.byteLength,
              lastModified: entry.lastModified,
              async arrayBuffer() {
                return entry.data.slice().buffer;
              }
            };
          },
          async createWritable() {
            const chunks: Uint8Array[] = [];
            return {
              async write(chunk: ArrayBuffer | Uint8Array) {
                chunks.push(
                  chunk instanceof Uint8Array
                    ? new Uint8Array(chunk)
                    : new Uint8Array(chunk)
                );
              },
              async close() {
                const total = chunks.reduce((acc, c) => acc + c.byteLength, 0);
                const merged = new Uint8Array(total);
                let offset = 0;
                for (const c of chunks) {
                  merged.set(c, offset);
                  offset += c.byteLength;
                }
                files.set(name, { data: merged, lastModified: ++tick });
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

    Object.defineProperty(globalThis, 'navigator', {
      value: { storage: { getDirectory: vi.fn().mockResolvedValue(dir) } },
      configurable: true,
      writable: true
    });

    const prefix16 = '0123456789abcdef';
    const bytesFull = new TextEncoder().encode('opfs-full-hash');
    const fullHash = await sha256Hex(bytesFull);

    // Pre-populate OPFS directory with valid and invalid entries.
    files.set(`sha256-${prefix16.toUpperCase()}`, {
      data: new Uint8Array([1, 2, 3]),
      lastModified: 10
    });
    files.set('sha256-not_valid_hex!', {
      data: new Uint8Array([4, 5]),
      lastModified: 20
    });
    files.set('sha256-1234567', {
      data: new Uint8Array([6]),
      lastModified: 30
    });
    files.set(`sha256-${'a'.repeat(65)}`, {
      data: new Uint8Array([7]),
      lastModified: 40
    });
    files.set('plain-model-file', {
      data: new Uint8Array([8]),
      lastModified: 50
    });

    const fetchMock = vi.fn(async () => new Response(bytesFull, { status: 200 }));
    const cache = new OpfsAssetCache({ fetchImpl: fetchMock as unknown as typeof fetch });

    // Fetching fullHash triggers syncOpfsIndexFromDir and stores sha256-<fullHash>.
    await cache.getOrFetch({
      id: 'model',
      url: 'https://example.com/model.onnx',
      sha256: fullHash
    });

    // Also store duplicate uppercase prefix and invalid sha256: keys in memory fallback map.
    const internalMemory = (cache as unknown as { memory: Map<string, ArrayBuffer> }).memory;
    internalMemory.set(`sha256:${prefix16.toUpperCase()}`, new ArrayBuffer(2));
    internalMemory.set('sha256:zzzzzzzzzzzzzzzz', new ArrayBuffer(2));
    internalMemory.set('sha256:deadbeef', new ArrayBuffer(2));
    internalMemory.set('non-sha-key', new ArrayBuffer(2));

    const listed = cache.listCachedAssetHashes();
    expect(listed).toContain(fullHash);
    expect(listed).toContain(prefix16);
    expect(listed).toContain('deadbeef');
    expect(new Set(listed).size).toBe(listed.length);
    expect(listed.every((h) => /^[0-9a-f]{8,64}$/.test(h))).toBe(true);
    expect(listed).not.toContain('not_valid_hex!');
    expect(listed).not.toContain('1234567');
    expect(listed).not.toContain('zzzzzzzzzzzzzzzz');
    expect(listed).not.toContain('a'.repeat(65));
  });

  it('enforces the maxCount <= 64 cap and respects smaller/non-positive bounds', async () => {
    restoreNavigator();
    const cache = new OpfsAssetCache({
      fetchImpl: vi.fn(async () => new Response(new Uint8Array([1]), { status: 200 })) as unknown as typeof fetch
    });

    const hashes: string[] = [];
    for (let i = 0; i < 70; i += 1) {
      const hex = i.toString(16).padStart(16, '0');
      hashes.push(hex);
      await cache.getOrFetch({
        id: `asset-${i}`,
        url: `https://example.com/${i}.bin`,
        cacheKey: `sha256:${hex}`
      });
    }

    const defaultList = cache.listCachedAssetHashes();
    expect(defaultList).toHaveLength(64);
    expect(defaultList[0]).toBe(hashes[69]);
    expect(defaultList[63]).toBe(hashes[6]);

    // maxCount > 64 must still cap at 64.
    expect(cache.listCachedAssetHashes(100)).toHaveLength(64);
    expect(cache.listCachedAssetHashes(100)).toEqual(defaultList);

    // Smaller positive maxCount truncates newest-first.
    expect(cache.listCachedAssetHashes(3)).toEqual([hashes[69], hashes[68], hashes[67]]);

    // Zero or negative returns empty.
    expect(cache.listCachedAssetHashes(0)).toEqual([]);
    expect(cache.listCachedAssetHashes(-5)).toEqual([]);
  });

  it('prunes opfsIndex when dir.getFileHandle throws NotFoundError in readFromCache', async () => {
    const files = new Map<string, { data: Uint8Array; lastModified: number }>();
    let tick = 10;
    const makeNotFoundError = (name: string): Error => {
      if (typeof DOMException === 'function') {
        return new DOMException(`File not found: ${name}`, 'NotFoundError');
      }
      const err = new Error(`File not found: ${name}`);
      err.name = 'NotFoundError';
      return err;
    };

    const dir = {
      kind: 'directory' as const,
      async getDirectoryHandle() {
        return dir;
      },
      async getFileHandle(name: string, opts?: { create?: boolean }) {
        if (!files.has(name) && !opts?.create) {
          throw makeNotFoundError(name);
        }
        return {
          kind: 'file' as const,
          async getFile() {
            const entry = files.get(name);
            if (!entry) {
              throw makeNotFoundError(name);
            }
            return {
              size: entry.data.byteLength,
              lastModified: entry.lastModified,
              async arrayBuffer() {
                return entry.data.slice().buffer;
              }
            };
          },
          async createWritable() {
            const chunks: Uint8Array[] = [];
            return {
              async write(chunk: ArrayBuffer | Uint8Array) {
                chunks.push(new Uint8Array(chunk));
              },
              async close() {
                const total = chunks.reduce((acc, c) => acc + c.byteLength, 0);
                const merged = new Uint8Array(total);
                let offset = 0;
                for (const c of chunks) {
                  merged.set(c, offset);
                  offset += c.byteLength;
                }
                files.set(name, { data: merged, lastModified: ++tick });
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

    Object.defineProperty(globalThis, 'navigator', {
      value: { storage: { getDirectory: vi.fn().mockResolvedValue(dir) } },
      configurable: true,
      writable: true
    });

    const bytesA = new TextEncoder().encode('vanishing-asset-a');
    const bytesB = new TextEncoder().encode('persisting-asset-b');
    const [hashA, hashB] = await Promise.all([sha256Hex(bytesA), sha256Hex(bytesB)]);

    let failA = false;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/a')) {
        if (failA) {
          return new Response('missing', { status: 404 });
        }
        return new Response(bytesA, { status: 200 });
      }
      return new Response(bytesB, { status: 200 });
    });

    const cache = new OpfsAssetCache({ fetchImpl: fetchMock as unknown as typeof fetch });
    await cache.getOrFetch({ id: 'a', url: 'https://example.com/a', sha256: hashA });
    await cache.getOrFetch({ id: 'b', url: 'https://example.com/b', sha256: hashB });
    expect(cache.listCachedAssetHashes()).toEqual([hashB, hashA]);

    // Simulate external OPFS eviction of A while B remains intact.
    files.delete(`sha256-${hashA}`);
    failA = true;
    await expect(
      cache.getOrFetch({ id: 'a', url: 'https://example.com/a', sha256: hashA })
    ).rejects.toThrow(/HTTP 404/);

    expect(cache.listCachedAssetHashes()).toEqual([hashB]);
  });
});

describe('VolunteerNode heartbeat cachedAssetHashes affinity reporting', () => {
  it('omits cachedAssetHashes when cache is empty or lacks SHA-256 entries, and handles partial cache mocks', async () => {
    vi.useFakeTimers();
    const cache = new OpfsAssetCache({
      fetchImpl: vi.fn(async () => new Response(new Uint8Array([1, 2, 3]), { status: 200 })) as unknown as typeof fetch
    });
    // Non-SHA-256 asset only.
    await cache.getOrFetch({ id: 'plain', url: 'https://example.com/plain.bin' });

    const mock = createMockClient([]);
    const node = new VolunteerNode({
      client: mock.client,
      cache,
      useWakeLock: false,
      heartbeatIntervalMs: 1_000,
      probeFn: async () => makeCapabilities()
    });

    await node.subscribe();
    await vi.advanceTimersByTimeAsync(1_000);

    expect(mock.heartbeat).toHaveBeenCalledTimes(1);
    const firstPayload = mock.heartbeatPayloads[0]!;
    expect('cachedAssetHashes' in firstPayload).toBe(false);
    expect(firstPayload.cachedAssetHashes).toBeUndefined();

    // Capability update (setTags) also omits cachedAssetHashes when empty.
    node.setTags(['test', 'cpu']);
    expect(mock.heartbeat).toHaveBeenCalledTimes(2);
    expect('cachedAssetHashes' in mock.heartbeatPayloads[1]!).toBe(false);

    await node.stopNow();

    // Duck-typed cache mock without listCachedAssetHashes must remain 100% compatible.
    const partialMock = createMockClient([]);
    const partialNode = new VolunteerNode({
      client: partialMock.client,
      cache: { getOrFetch: vi.fn() } as unknown as OpfsAssetCache,
      useWakeLock: false,
      heartbeatIntervalMs: 1_000,
      probeFn: async () => makeCapabilities()
    });
    await partialNode.subscribe();
    await vi.advanceTimersByTimeAsync(1_000);
    expect(partialMock.heartbeat).toHaveBeenCalledTimes(1);
    expect('cachedAssetHashes' in partialMock.heartbeatPayloads[0]!).toBe(false);
    await partialNode.stopNow();
  });

  it('attaches cachedAssetHashes on heartbeats and capability updates after caching SHA-256 assets', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const modelBytes = new TextEncoder().encode('onnx-weights-v1');
    const modelHash = await sha256Hex(modelBytes);
    const vocabBytes = new TextEncoder().encode('vocab-v2');
    const vocabHash = await sha256Hex(vocabBytes);

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('model')) return new Response(modelBytes, { status: 200 });
      return new Response(vocabBytes, { status: 200 });
    });

    const cache = new OpfsAssetCache({ fetchImpl: fetchMock as unknown as typeof fetch });

    const task: TaskRecord = makeTask({
      id: 't-model',
      assets: [
        {
          id: 'model',
          url: 'https://example.com/model.onnx',
          sha256: modelHash
        }
      ]
    });
    const lease: LeaseGrant = {
      task,
      leaseToken: 'tok-model',
      leaseExpiresAt: 60_000,
      heartbeatIntervalMs: 1_000
    };

    const mock = createMockClient([lease, null]);
    const node = new VolunteerNode({
      client: mock.client,
      cache,
      useWakeLock: false,
      heartbeatIntervalMs: 1_000,
      busyHeartbeatMs: 500,
      probeFn: async () => makeCapabilities(),
      registry: new ExecutorRegistry().register({
        kind: 'builtin-demo',
        execute: async (ctx) => {
          await ctx.fetchAsset('model');
          return { ok: true };
        }
      })
    });

    await node.subscribe();
    await vi.waitFor(() => {
      expect(mock.completeTask).toHaveBeenCalledTimes(1);
    });

    // Immediate affinity update sent when the cached SHA-256 asset set changed.
    expect(mock.heartbeatPayloads.some((p) => p.cachedAssetHashes?.[0] === modelHash)).toBe(true);

    // Pre-cache a second SHA-256 asset and verify periodic heartbeat and capability refresh report newest-first.
    await cache.getOrFetch({
      id: 'vocab',
      url: 'https://example.com/vocab.json',
      sha256: vocabHash
    });

    await vi.advanceTimersByTimeAsync(1_000);
    const periodicPayload = mock.heartbeatPayloads[mock.heartbeatPayloads.length - 1]!;
    expect(periodicPayload.cachedAssetHashes).toEqual([vocabHash, modelHash]);

    // Unchanged heartbeats / capability refreshes must omit cachedAssetHashes.
    await node.refreshCapabilities(false);
    const capPayload = mock.heartbeatPayloads[mock.heartbeatPayloads.length - 1]!;
    expect(capPayload.capabilities).toBeDefined();
    expect('cachedAssetHashes' in capPayload).toBe(false);

    // Transitioning from non-empty to empty sends [] once, then omits on subsequent heartbeats.
    await cache.evictAll();
    await vi.advanceTimersByTimeAsync(1_000);
    const afterEvictPayload = mock.heartbeatPayloads[mock.heartbeatPayloads.length - 1]!;
    expect(afterEvictPayload.cachedAssetHashes).toEqual([]);

    await vi.advanceTimersByTimeAsync(1_000);
    const afterEmptyAckPayload = mock.heartbeatPayloads[mock.heartbeatPayloads.length - 1]!;
    expect('cachedAssetHashes' in afterEmptyAckPayload).toBe(false);

    await node.stopNow();
  });

  it('serializes cachedAssetHashes on GridClient.heartbeat HTTP wire body', async () => {
    const wireBodies: Array<Record<string, unknown>> = [];
    const fetchMock = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      if (typeof init?.body === 'string') {
        wireBodies.push(JSON.parse(init.body) as Record<string, unknown>);
      }
      return new Response(
        JSON.stringify({ worker: makeWorker('w-wire') }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    });

    const client = new GridClient('http://127.0.0.1:8765', {
      fetchImpl: fetchMock as unknown as typeof fetch
    });

    await client.heartbeat('w-wire', { cachedAssetHashes: ['aabbccdd', '11223344'] });
    await client.heartbeat('w-wire', { cachedAssetHashes: [] });
    await client.heartbeat('w-wire', {});

    expect(wireBodies[0]?.cachedAssetHashes).toEqual(['aabbccdd', '11223344']);
    expect(wireBodies[1]?.cachedAssetHashes).toEqual([]);
    expect('cachedAssetHashes' in wireBodies[2]!).toBe(false);
  });

  it('sends cachedAssetHashes on initial register and reconnect, and retries failed heartbeats', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const bytesA = new TextEncoder().encode('pre-cached-a');
    const bytesB = new TextEncoder().encode('newly-cached-b');
    const [hashA, hashB] = await Promise.all([sha256Hex(bytesA), sha256Hex(bytesB)]);

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/a')) return new Response(bytesA, { status: 200 });
      return new Response(bytesB, { status: 200 });
    });

    const cache = new OpfsAssetCache({ fetchImpl: fetchMock as unknown as typeof fetch });
    await cache.getOrFetch({ id: 'a', url: 'https://example.com/a', sha256: hashA });

    const mock = createMockClient([]);
    const node = new VolunteerNode({
      client: mock.client,
      cache,
      useWakeLock: false,
      heartbeatIntervalMs: 1_000,
      reconnectBaseMs: 50,
      reconnectMaxMs: 50,
      probeFn: async () => makeCapabilities()
    });

    await node.subscribe();
    expect(mock.register).toHaveBeenCalledTimes(1);
    expect(mock.register.mock.calls[0]?.[0].capabilities.cachedAssetHashes).toEqual([hashA]);
    // Stored capabilities must not retain cachedAssetHashes across every 5s heartbeat.
    expect(node.getCapabilities()?.cachedAssetHashes).toBeUndefined();

    // Periodic heartbeat with unchanged cache omits cachedAssetHashes.
    await vi.advanceTimersByTimeAsync(1_000);
    expect(mock.heartbeat).toHaveBeenCalledTimes(1);
    expect('cachedAssetHashes' in mock.heartbeatPayloads[0]!).toBe(false);

    // Cache hashB and fail the next heartbeat -> must retry on the subsequent heartbeat.
    await cache.getOrFetch({ id: 'b', url: 'https://example.com/b', sha256: hashB });
    mock.heartbeat.mockImplementationOnce(async (_workerId, body = {}) => {
      mock.heartbeatPayloads.push(body as HeartbeatWithAffinity);
      throw new Error('transient network failure');
    });

    await vi.advanceTimersByTimeAsync(1_000);
    expect(mock.heartbeat).toHaveBeenCalledTimes(2);
    expect(mock.heartbeatPayloads[1]?.cachedAssetHashes).toEqual([hashB, hashA]);

    await vi.advanceTimersByTimeAsync(1_000);
    expect(mock.heartbeat).toHaveBeenCalledTimes(3);
    expect(mock.heartbeatPayloads[2]?.cachedAssetHashes).toEqual([hashB, hashA]);

    // Once acknowledged, next heartbeat omits cachedAssetHashes.
    await vi.advanceTimersByTimeAsync(1_000);
    expect(mock.heartbeat).toHaveBeenCalledTimes(4);
    expect('cachedAssetHashes' in mock.heartbeatPayloads[3]!).toBe(false);

    // Trigger reconnect and verify register carries cachedAssetHashes.
    (node as unknown as { enterReconnectingState: (r: string) => void }).enterReconnectingState('test-drop');
    await vi.advanceTimersByTimeAsync(100);
    await vi.waitFor(() => {
      expect(mock.register).toHaveBeenCalledTimes(2);
    });
    expect(mock.register.mock.calls[1]?.[0].capabilities.cachedAssetHashes).toEqual([
      hashB,
      hashA
    ]);

    await node.stopNow();
  });
});
