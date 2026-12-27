import type { AssetRef } from '@tabgrid/protocol';

export interface OpfsCacheStats {
  entries: number;
  totalBytes: number;
  backend: 'opfs' | 'memory';
}

export interface OpfsAssetCacheOptions {
  directoryName?: string;
  fetchImpl?: typeof fetch;
  /** Base URL used to resolve relative asset URLs (e.g. coordinator origin in Node). */
  baseUrl?: string;
  maxMemoryBytes?: number;
  maxAssetBytes?: number;
}

export interface GetOrFetchOptions {
  signal?: AbortSignal;
  onProgress?: (loaded: number, total: number) => void;
  /** Optional per-call byte limit (tighter than cache-wide maxAssetBytes, e.g. iOS per-tab budget). */
  maxAssetBytes?: number;
}

export class AssetSizeLimitError extends Error {
  readonly actualBytes: number | undefined;
  readonly limitBytes: number;

  constructor(message: string, limitBytes: number, actualBytes?: number) {
    super(message);
    this.name = 'AssetSizeLimitError';
    this.limitBytes = limitBytes;
    this.actualBytes = actualBytes;
  }
}

interface WritableStreamLike {
  write(data: ArrayBuffer | Uint8Array): Promise<void>;
  close(): Promise<void>;
  abort?(): Promise<void>;
}

interface FileHandleLike {
  kind?: 'file';
  getFile(): Promise<{ arrayBuffer(): Promise<ArrayBuffer>; size: number }>;
  createWritable(): Promise<WritableStreamLike>;
}

interface DirectoryHandleLike {
  kind?: 'directory';
  getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<DirectoryHandleLike>;
  getFileHandle(name: string, options?: { create?: boolean }): Promise<FileHandleLike>;
  removeEntry(name: string, options?: { recursive?: boolean }): Promise<void>;
  entries?(): AsyncIterable<[string, FileHandleLike | DirectoryHandleLike]>;
  keys?(): AsyncIterable<string>;
}

const DEFAULT_MAX_MEMORY_BYTES = 256 * 1024 * 1024;
const DEFAULT_MAX_ASSET_BYTES = 512 * 1024 * 1024;
const ASSET_SCHEME_RE = /^([a-zA-Z][a-zA-Z0-9+.-]*):/;
const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;

function validateAssetUrl(rawUrl: string): string {
  if (typeof rawUrl !== 'string') {
    throw new Error('Asset URL must be a string');
  }
  const url = rawUrl.trim();
  if (url.length === 0) {
    throw new Error('Asset URL cannot be empty');
  }
  if (CONTROL_CHAR_RE.test(url)) {
    throw new Error('Asset URL contains invalid control characters');
  }
  if (url.startsWith('//')) {
    throw new Error(`Asset URL "${url}" cannot be protocol-relative`);
  }
  const schemeMatch = ASSET_SCHEME_RE.exec(url);
  if (schemeMatch) {
    const scheme = schemeMatch[1]!.toLowerCase();
    if (scheme !== 'http' && scheme !== 'https' && scheme !== 'data') {
      throw new Error(
        `Unsupported asset URL scheme "${scheme}:". Expected http:, https:, data:, or a relative URL.`
      );
    }
    try {
      new URL(url);
    } catch {
      throw new Error(`Invalid asset URL: "${url}"`);
    }
  }
  return url;
}

function resolveAssetUrl(validatedUrl: string, baseUrl?: string): string {
  if (ASSET_SCHEME_RE.test(validatedUrl)) {
    return validatedUrl;
  }
  const explicitBase = baseUrl?.trim();
  const locHref = (globalThis as { location?: { href?: unknown } }).location?.href;
  const fallbackBase =
    typeof locHref === 'string' && /^https?:\/\//i.test(locHref.trim())
      ? locHref.trim()
      : undefined;
  const effectiveBase = explicitBase && explicitBase.length > 0 ? explicitBase : fallbackBase;
  if (!effectiveBase) {
    return validatedUrl;
  }
  return new URL(validatedUrl, effectiveBase).toString();
}

function createAbortError(reason: unknown): Error {
  if (reason instanceof Error) {
    return reason;
  }
  const message =
    typeof reason === 'string' && reason.length > 0
      ? reason
      : 'Asset fetch aborted';
  if (typeof DOMException === 'function') {
    return new DOMException(message, 'AbortError');
  }
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}

function raceWithSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) {
    return promise;
  }
  if (signal.aborted) {
    return Promise.reject(createAbortError(signal.reason));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => {
      reject(createAbortError(signal.reason));
    };
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener('abort', onAbort);
        resolve(value);
      },
      (err: unknown) => {
        signal.removeEventListener('abort', onAbort);
        reject(err);
      }
    );
  });
}

function resolveKey(asset: AssetRef): string {
  return asset.cacheKey || asset.id || asset.url;
}

/**
 * Produces a collision-resistant, OPFS-safe filename for any logical cache key.
 */
function toSafeFileName(key: string): string {
  const sanitized = key.replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 64) || 'asset';
  // Deterministic 64-bit-ish FNV-1a hex suffix (two 32-bit lanes)
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < key.length; i++) {
    const ch = key.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch + i;
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  const suffix = `${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`;
  return `${sanitized}-${suffix}`;
}

function toHex(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let hex = '';
  for (let i = 0; i < bytes.length; i++) {
    hex += bytes[i].toString(16).padStart(2, '0');
  }
  return hex;
}

function normalizeSha256(hash: string): string {
  return hash.trim().toLowerCase().replace(/^sha256:/, '');
}

async function computeSha256Hex(buffer: ArrayBuffer): Promise<string> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle || typeof subtle.digest !== 'function') {
    throw new Error('SHA-256 verification requires crypto.subtle.digest');
  }
  const digest = await subtle.digest('SHA-256', buffer);
  return toHex(digest);
}

async function readResponseWithProgress(
  response: Response,
  fallbackTotal: number,
  maxAssetBytes: number,
  onProgress?: (loaded: number, total: number) => void
): Promise<ArrayBuffer> {
  const headerLen = Number(response.headers?.get?.('content-length') ?? '0');
  if (Number.isFinite(headerLen) && headerLen > maxAssetBytes) {
    try {
      await response.body?.cancel?.();
    } catch {
      // Ignore cancel errors.
    }
    throw new AssetSizeLimitError(
      `Asset size (${headerLen} bytes) exceeds maxAssetBytes (${maxAssetBytes} bytes)`,
      maxAssetBytes,
      headerLen
    );
  }
  const total =
    Number.isFinite(headerLen) && headerLen > 0
      ? headerLen
      : Number.isFinite(fallbackTotal) && fallbackTotal > 0
        ? fallbackTotal
        : 0;

  if (!response.body || typeof response.body.getReader !== 'function') {
    const buf = await response.arrayBuffer();
    if (buf.byteLength > maxAssetBytes) {
      throw new AssetSizeLimitError(
        `Asset size (${buf.byteLength} bytes) exceeds maxAssetBytes (${maxAssetBytes} bytes)`,
        maxAssetBytes,
        buf.byteLength
      );
    }
    onProgress?.(buf.byteLength, total || buf.byteLength);
    return buf;
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (value && value.byteLength > 0) {
        loaded += value.byteLength;
        if (loaded > maxAssetBytes) {
          try {
            await reader.cancel();
          } catch {
            // Ignore cancel errors.
          }
          throw new AssetSizeLimitError(
            `Asset size exceeds maxAssetBytes (${maxAssetBytes} bytes)`,
            maxAssetBytes,
            loaded
          );
        }
        chunks.push(value);
        onProgress?.(loaded, total);
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // Ignore lock release errors.
    }
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  if (loaded === 0 || total === 0) {
    onProgress?.(loaded, total || loaded);
  }
  return merged.buffer;
}

interface InFlightEntry {
  promise: Promise<ArrayBuffer>;
  controller: AbortController;
  waiters: number;
  totalCallers: number;
  settled: boolean;
  progressListeners: Set<(loaded: number, total: number) => void>;
}

/**
 * OPFS-backed asset cache with optional SHA-256 verification, single-flight
 * per-key deduplication, and automatic fallback to a bounded LRU in-memory Map
 * when OPFS is unavailable (e.g. Node/jsdom tests or restricted private browsing).
 */
export class OpfsAssetCache {
  private readonly directoryName: string;
  private readonly fetchImpl: typeof fetch;
  private readonly baseUrl?: string;
  private readonly maxMemoryBytes: number;
  private readonly maxAssetBytes: number;
  private readonly memory = new Map<string, ArrayBuffer>();
  private readonly inFlight = new Map<string, InFlightEntry>();
  private memoryBytes = 0;
  private opfsDir: DirectoryHandleLike | null = null;
  private opfsDisabled = false;

  constructor(opts: OpfsAssetCacheOptions = {}) {
    this.directoryName = opts.directoryName ?? 'tabgrid-assets';
    this.fetchImpl = opts.fetchImpl ?? ((input, init) => globalThis.fetch(input, init));
    this.baseUrl = opts.baseUrl;
    this.maxMemoryBytes =
      typeof opts.maxMemoryBytes === 'number' &&
      Number.isFinite(opts.maxMemoryBytes) &&
      opts.maxMemoryBytes >= 0
        ? Math.floor(opts.maxMemoryBytes)
        : DEFAULT_MAX_MEMORY_BYTES;
    this.maxAssetBytes =
      typeof opts.maxAssetBytes === 'number' &&
      Number.isFinite(opts.maxAssetBytes) &&
      opts.maxAssetBytes >= 0
        ? Math.floor(opts.maxAssetBytes)
        : DEFAULT_MAX_ASSET_BYTES;
  }

  private setMemory(key: string, buffer: ArrayBuffer): void {
    const existing = this.memory.get(key);
    if (existing !== undefined) {
      this.memory.delete(key);
      this.memoryBytes -= existing.byteLength;
    }
    if (this.maxMemoryBytes <= 0 || buffer.byteLength > this.maxMemoryBytes) {
      return;
    }
    while (
      this.memoryBytes + buffer.byteLength > this.maxMemoryBytes &&
      this.memory.size > 0
    ) {
      const oldestKey = this.memory.keys().next().value;
      if (oldestKey === undefined) {
        break;
      }
      const oldestBuf = this.memory.get(oldestKey);
      this.memory.delete(oldestKey);
      if (oldestBuf !== undefined) {
        this.memoryBytes -= oldestBuf.byteLength;
      }
    }
    this.memory.set(key, buffer);
    this.memoryBytes += buffer.byteLength;
  }

  private deleteMemory(key: string): void {
    const existing = this.memory.get(key);
    if (existing !== undefined) {
      this.memory.delete(key);
      this.memoryBytes -= existing.byteLength;
    }
  }

  private async getOpfsDirectory(): Promise<DirectoryHandleLike | null> {
    if (this.opfsDisabled) {
      return null;
    }
    if (this.opfsDir) {
      return this.opfsDir;
    }

    const storage = (globalThis as { navigator?: { storage?: { getDirectory?: () => Promise<unknown> } } })
      .navigator?.storage;
    if (typeof storage?.getDirectory !== 'function') {
      this.opfsDisabled = true;
      return null;
    }

    try {
      const root = (await storage.getDirectory()) as DirectoryHandleLike;
      const dir = await root.getDirectoryHandle(this.directoryName, { create: true });
      this.opfsDir = dir;
      return dir;
    } catch {
      // Do not permanently disable OPFS on transient lock/quota/context errors.
      return null;
    }
  }

  private async readFromCache(key: string, maxAssetBytes: number): Promise<ArrayBuffer | null> {
    const dir = await this.getOpfsDirectory();
    if (dir) {
      const fileName = toSafeFileName(key);
      try {
        const handle = await dir.getFileHandle(fileName);
        const file = await handle.getFile();
        if (file.size > this.maxAssetBytes) {
          try {
            await dir.removeEntry(fileName);
          } catch {
            // Ignore removal failures for oversized cached entry.
          }
          return null;
        }
        if (file.size > maxAssetBytes) {
          throw new AssetSizeLimitError(
            `Asset size (${file.size} bytes) exceeds maxAssetBytes (${maxAssetBytes} bytes)`,
            maxAssetBytes,
            file.size
          );
        }
        const buffer = await file.arrayBuffer();
        if (buffer.byteLength > this.maxAssetBytes) {
          try {
            await dir.removeEntry(fileName);
          } catch {
            // Ignore removal failures for oversized cached entry.
          }
          return null;
        }
        if (buffer.byteLength > maxAssetBytes) {
          throw new AssetSizeLimitError(
            `Asset size (${buffer.byteLength} bytes) exceeds maxAssetBytes (${maxAssetBytes} bytes)`,
            maxAssetBytes,
            buffer.byteLength
          );
        }
        return buffer;
      } catch (err) {
        if (err instanceof AssetSizeLimitError) {
          throw err;
        }
        // Fall through to in-memory cache fallback on OPFS miss.
      }
    }
    const cached = this.memory.get(key);
    if (cached === undefined) {
      return null;
    }
    if (cached.byteLength > this.maxAssetBytes) {
      this.deleteMemory(key);
      return null;
    }
    if (cached.byteLength > maxAssetBytes) {
      throw new AssetSizeLimitError(
        `Asset size (${cached.byteLength} bytes) exceeds maxAssetBytes (${maxAssetBytes} bytes)`,
        maxAssetBytes,
        cached.byteLength
      );
    }
    // Refresh LRU recency.
    this.memory.delete(key);
    this.memory.set(key, cached);
    return cached.slice(0);
  }

  private async writeToCache(key: string, buffer: ArrayBuffer): Promise<void> {
    const dir = await this.getOpfsDirectory();
    if (dir) {
      const fileName = toSafeFileName(key);
      let writable: WritableStreamLike | undefined;
      let closed = false;
      try {
        const handle = await dir.getFileHandle(fileName, { create: true });
        writable = await handle.createWritable();
        await writable.write(buffer);
        await writable.close();
        closed = true;
        this.deleteMemory(key);
        return;
      } catch {
        if (!closed && writable) {
          try {
            await writable.abort?.();
          } catch {
            // Ignore abort failures during cleanup.
          }
        }
        try {
          await dir.removeEntry(fileName);
        } catch {
          // Ignore removal failures if partial file was not created.
        }
        // Fall through to in-memory cache without permanently disabling OPFS.
      }
    }
    this.setMemory(key, buffer.slice(0));
  }

  private async deleteFromCache(key: string): Promise<void> {
    this.deleteMemory(key);
    const dir = await this.getOpfsDirectory();
    if (dir) {
      try {
        await dir.removeEntry(toSafeFileName(key));
      } catch {
        // Entry may already be absent.
      }
    }
  }

  async getOrFetch(asset: AssetRef, opts: GetOrFetchOptions = {}): Promise<ArrayBuffer> {
    if (opts.signal?.aborted) {
      throw createAbortError(opts.signal.reason);
    }

    const effectiveMaxAssetBytes =
      typeof opts.maxAssetBytes === 'number' &&
      Number.isFinite(opts.maxAssetBytes) &&
      opts.maxAssetBytes >= 0
        ? Math.min(this.maxAssetBytes, Math.floor(opts.maxAssetBytes))
        : this.maxAssetBytes;

    if (
      typeof asset.sizeBytes === 'number' &&
      Number.isFinite(asset.sizeBytes) &&
      asset.sizeBytes > effectiveMaxAssetBytes
    ) {
      throw new AssetSizeLimitError(
        `Asset size (${asset.sizeBytes} bytes) exceeds maxAssetBytes (${effectiveMaxAssetBytes} bytes)`,
        effectiveMaxAssetBytes,
        asset.sizeBytes
      );
    }

    const validatedUrl = validateAssetUrl(asset.url);
    const resolvedCandidate = resolveAssetUrl(validatedUrl, this.baseUrl);
    const fetchUrl =
      resolvedCandidate !== validatedUrl ? validateAssetUrl(resolvedCandidate) : validatedUrl;
    const key = resolveKey(asset);
    let expectedHash: string | undefined;
    if (asset.sha256 !== undefined) {
      const normalized = normalizeSha256(asset.sha256);
      if (normalized.length === 0) {
        throw new Error(`Invalid empty sha256 digest for asset "${asset.id}"`);
      }
      expectedHash = normalized;
    }

    // Try cache first (already returns an isolated ArrayBuffer copy).
    const cached = await this.readFromCache(key, effectiveMaxAssetBytes);
    if (cached !== null) {
      if (expectedHash) {
        const actualHash = await computeSha256Hex(cached);
        if (actualHash !== expectedHash) {
          await this.deleteFromCache(key);
        } else {
          opts.onProgress?.(cached.byteLength, cached.byteLength);
          return cached;
        }
      } else {
        opts.onProgress?.(cached.byteLength, cached.byteLength);
        return cached;
      }
    }

    if (opts.signal?.aborted) {
      throw createAbortError(opts.signal.reason);
    }

    const inFlightKey = `${key}\0${fetchUrl}\0${expectedHash ?? ''}\0${effectiveMaxAssetBytes}`;
    let entry = this.inFlight.get(inFlightKey);
    if (entry?.controller.signal.aborted) {
      entry = undefined;
    }
    if (!entry) {
      const controller = new AbortController();
      const progressListeners = new Set<(loaded: number, total: number) => void>();
      const promise = (async (): Promise<ArrayBuffer> => {
        const response = await this.fetchImpl(fetchUrl, { signal: controller.signal });
        if (!response.ok) {
          await response.body?.cancel?.().catch(() => {});
          throw new Error(
            `Failed to fetch asset "${asset.id}" (${fetchUrl}): HTTP ${response.status}`
          );
        }

        const buffer = await readResponseWithProgress(
          response,
          asset.sizeBytes ?? 0,
          effectiveMaxAssetBytes,
          (loaded, total) => {
            for (const listener of progressListeners) {
              try {
                listener(loaded, total);
              } catch {
                // Isolate waiter progress callbacks from shared fetch.
              }
            }
          }
        );

        if (expectedHash) {
          const actualHash = await computeSha256Hex(buffer);
          if (actualHash !== expectedHash) {
            throw new Error(
              `SHA-256 mismatch for asset "${asset.id}": expected ${expectedHash}, got ${actualHash}`
            );
          }
        }

        await this.writeToCache(key, buffer);
        return buffer;
      })().finally(() => {
        if (entry) {
          entry.settled = true;
        }
        if (this.inFlight.get(inFlightKey) === entry) {
          this.inFlight.delete(inFlightKey);
        }
      });

      entry = {
        promise,
        controller,
        waiters: 0,
        totalCallers: 0,
        settled: false,
        progressListeners
      };
      // Prevent unhandled rejection if every waiter aborts independently.
      promise.catch(() => {});
      this.inFlight.set(inFlightKey, entry);
    }

    entry.waiters += 1;
    entry.totalCallers += 1;
    if (opts.onProgress) {
      entry.progressListeners.add(opts.onProgress);
    }

    try {
      const shared = await raceWithSignal(entry.promise, opts.signal);
      return entry.totalCallers === 1 ? shared : shared.slice(0);
    } finally {
      if (opts.onProgress) {
        entry.progressListeners.delete(opts.onProgress);
      }
      entry.waiters -= 1;
      if (entry.waiters === 0 && !entry.settled && this.inFlight.get(inFlightKey) === entry) {
        this.inFlight.delete(inFlightKey);
        entry.controller.abort(opts.signal?.reason);
      }
    }
  }

  async has(key: string): Promise<boolean> {
    const dir = await this.getOpfsDirectory();
    if (dir) {
      try {
        await dir.getFileHandle(toSafeFileName(key));
        return true;
      } catch {
        // Fall through to in-memory cache fallback.
      }
    }
    return this.memory.has(key);
  }

  async evictAll(): Promise<void> {
    this.memory.clear();
    this.memoryBytes = 0;
    const dir = await this.getOpfsDirectory();
    if (!dir) {
      return;
    }

    const names: string[] = [];
    if (typeof dir.entries === 'function') {
      for await (const [name] of dir.entries()) {
        names.push(name);
      }
    } else if (typeof dir.keys === 'function') {
      for await (const name of dir.keys()) {
        names.push(name);
      }
    }

    for (const name of names) {
      try {
        await dir.removeEntry(name, { recursive: true });
      } catch {
        // Ignore removal errors for entries that vanished concurrently.
      }
    }
  }

  async getStats(): Promise<OpfsCacheStats> {
    const dir = await this.getOpfsDirectory();
    if (dir) {
      let entries = 0;
      let totalBytes = 0;
      const opfsNames = new Set<string>();
      if (typeof dir.entries === 'function') {
        for await (const [name, handle] of dir.entries()) {
          if (handle.kind === 'file' || typeof (handle as FileHandleLike).getFile === 'function') {
            try {
              const file = await (handle as FileHandleLike).getFile();
              entries++;
              totalBytes += file.size;
              opfsNames.add(name);
            } catch {
              // Skip unreadable entries.
            }
          }
        }
      } else if (typeof dir.keys === 'function') {
        for await (const name of dir.keys()) {
          try {
            const handle = await dir.getFileHandle(name);
            const file = await handle.getFile();
            entries++;
            totalBytes += file.size;
            opfsNames.add(name);
          } catch {
            // Skip unreadable entries.
          }
        }
      }
      for (const [key, buf] of this.memory.entries()) {
        if (!opfsNames.has(toSafeFileName(key))) {
          entries++;
          totalBytes += buf.byteLength;
        }
      }
      return { entries, totalBytes, backend: 'opfs' };
    }

    let totalBytes = 0;
    for (const buf of this.memory.values()) {
      totalBytes += buf.byteLength;
    }
    return {
      entries: this.memory.size,
      totalBytes,
      backend: 'memory'
    };
  }
}
