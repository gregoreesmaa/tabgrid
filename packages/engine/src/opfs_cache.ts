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
  /** Maximum total bytes retained in OPFS before LRU eviction (default: 512 MiB). */
  opfsMaxBytes?: number;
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
  getFile(): Promise<{
    arrayBuffer(): Promise<ArrayBuffer>;
    size: number;
    lastModified?: number;
  }>;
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
const DEFAULT_OPFS_MAX_BYTES = 512 * 1024 * 1024;
const MAX_CACHED_ASSET_HASHES = 64;
const SHA256_HEX_RE = /^[a-f0-9]+$/i;
const CACHED_SHA256_HASH_RE = /^[0-9a-f]{8,64}$/;
const ASSET_SCHEME_RE = /^([a-zA-Z][a-zA-Z0-9+.-]*):/;
const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;

function isNotFoundError(err: unknown): boolean {
  return (
    typeof err === 'object' &&
    err !== null &&
    (err as { name?: unknown }).name === 'NotFoundError'
  );
}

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

function toSha256FileName(normalizedSha256: string): string {
  if (SHA256_HEX_RE.test(normalizedSha256) && normalizedSha256.length <= 128) {
    return `sha256-${normalizedSha256}`;
  }
  return toSafeFileName(`sha256:${normalizedSha256}`);
}

function toExactArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  if (
    bytes.byteOffset === 0 &&
    bytes.byteLength === bytes.buffer.byteLength &&
    bytes.buffer instanceof ArrayBuffer
  ) {
    return bytes.buffer;
  }
  return bytes.slice().buffer;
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

function extractCachedSha256Hex(raw: string): string | null {
  let candidate: string | null = null;
  if (raw.startsWith('sha256:')) {
    candidate = raw.slice('sha256:'.length);
  } else if (raw.startsWith('sha256-')) {
    candidate = raw.slice('sha256-'.length);
  }
  if (candidate === null) {
    return null;
  }
  const normalized = candidate.trim().toLowerCase();
  return CACHED_SHA256_HASH_RE.test(normalized) ? normalized : null;
}

async function computeSha256Hex(data: ArrayBuffer | Uint8Array): Promise<string> {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle || typeof subtle.digest !== 'function') {
    throw new Error('SHA-256 verification requires crypto.subtle.digest');
  }
  const input =
    data instanceof Uint8Array
      ? new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength)
      : data;
  const digest = await subtle.digest('SHA-256', input);
  return toHex(digest);
}

async function readResponseWithProgress(
  response: Response,
  fallbackTotal: number,
  maxAssetBytes: number,
  onProgress?: (loaded: number, total: number) => void
): Promise<Uint8Array> {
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
    return new Uint8Array(buf);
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

  if (loaded === 0 || total === 0) {
    onProgress?.(loaded, total || loaded);
  }
  if (chunks.length === 1) {
    return chunks[0]!;
  }
  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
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
  private maxMemoryBytes: number;
  private readonly maxAssetBytes: number;
  private readonly opfsMaxBytes: number;
  private readonly memory = new Map<string, ArrayBuffer>();
  private readonly inFlight = new Map<string, InFlightEntry>();
  private readonly opfsIndex = new Map<string, number>();
  private readonly aliasToStorage = new Map<string, { storageKey: string; fileName: string }>();
  private readonly opfsFileToStorageKey = new Map<string, string>();
  private readonly opfsTouchSeq = new Map<string, number>();
  private readonly memoryTouchSeq = new Map<string, number>();
  private touchSeq = 0;
  private memoryBytes = 0;
  private opfsTotalBytes = 0;
  private opfsIndexSynced = false;
  private opfsGeneration = 0;
  private opfsLock: Promise<void> = Promise.resolve();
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
    this.opfsMaxBytes =
      typeof opts.opfsMaxBytes === 'number' &&
      Number.isFinite(opts.opfsMaxBytes) &&
      opts.opfsMaxBytes >= 0
        ? Math.floor(opts.opfsMaxBytes)
        : DEFAULT_OPFS_MAX_BYTES;
  }

  private withOpfsLock<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.opfsLock.then(fn, fn);
    this.opfsLock = run.then(
      () => {},
      () => {}
    );
    return run;
  }

  private touchOpfsLru(fileName: string, sizeBytes: number): void {
    const existing = this.opfsIndex.get(fileName);
    if (existing !== undefined) {
      this.opfsIndex.delete(fileName);
      this.opfsTotalBytes = Math.max(0, this.opfsTotalBytes - existing);
    }
    this.opfsIndex.set(fileName, sizeBytes);
    this.opfsTotalBytes += sizeBytes;
    this.opfsTouchSeq.set(fileName, ++this.touchSeq);
  }

  private removeOpfsLru(fileName: string): void {
    const existing = this.opfsIndex.get(fileName);
    if (existing !== undefined) {
      this.opfsIndex.delete(fileName);
      this.opfsTotalBytes = Math.max(0, this.opfsTotalBytes - existing);
    }
    this.opfsTouchSeq.delete(fileName);
    this.opfsFileToStorageKey.delete(fileName);
    for (const [alias, mapping] of this.aliasToStorage.entries()) {
      if (mapping.fileName === fileName) {
        this.aliasToStorage.delete(alias);
      }
    }
  }

  private async syncOpfsIndexFromDir(dir: DirectoryHandleLike): Promise<void> {
    if (this.opfsIndexSynced) {
      return;
    }
    this.opfsIndexSynced = true;
    const discovered: Array<{ fileName: string; sizeBytes: number; lastModified: number }> = [];
    try {
      if (typeof dir.entries === 'function') {
        for await (const [name, handle] of dir.entries()) {
          if (handle.kind === 'file' || typeof (handle as FileHandleLike).getFile === 'function') {
            try {
              const file = await (handle as FileHandleLike).getFile();
              discovered.push({
                fileName: name,
                sizeBytes: file.size,
                lastModified: typeof file.lastModified === 'number' ? file.lastModified : 0
              });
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
            discovered.push({
              fileName: name,
              sizeBytes: file.size,
              lastModified: typeof file.lastModified === 'number' ? file.lastModified : 0
            });
          } catch {
            // Skip unreadable entries.
          }
        }
      }
    } catch {
      return;
    }

    discovered.sort((a, b) => a.lastModified - b.lastModified);
    for (const entry of discovered) {
      if (!this.opfsIndex.has(entry.fileName)) {
        this.opfsIndex.set(entry.fileName, entry.sizeBytes);
        this.opfsTotalBytes += entry.sizeBytes;
        this.opfsTouchSeq.set(entry.fileName, ++this.touchSeq);
      }
    }
  }

  private async evictOpfsToFit(
    dir: DirectoryHandleLike,
    incomingBytes: number,
    targetFileName: string
  ): Promise<void> {
    const existing = this.opfsIndex.get(targetFileName);
    if (existing !== undefined) {
      this.opfsIndex.delete(targetFileName);
      this.opfsTotalBytes = Math.max(0, this.opfsTotalBytes - existing);
    }

    while (
      this.opfsTotalBytes + incomingBytes > this.opfsMaxBytes &&
      this.opfsIndex.size > 0
    ) {
      const oldestFileName = this.opfsIndex.keys().next().value;
      if (oldestFileName === undefined) {
        break;
      }
      this.removeOpfsLru(oldestFileName);
      try {
        await dir.removeEntry(oldestFileName);
      } catch {
        // Ignore removal errors for entries that vanished concurrently.
      }
    }
  }

  private resolveStorageTarget(
    logicalKey: string,
    expectedHash?: string
  ): { storageKey: string; fileName: string } {
    if (expectedHash) {
      const storageKey = `sha256:${expectedHash}`;
      const fileName = toSha256FileName(expectedHash);
      this.aliasToStorage.set(logicalKey, { storageKey, fileName });
      return { storageKey, fileName };
    }
    return {
      storageKey: logicalKey,
      fileName: toSafeFileName(logicalKey)
    };
  }

  private resolveLookupTarget(key: string): { storageKey: string; fileName: string } {
    const aliased = this.aliasToStorage.get(key);
    if (aliased) {
      return aliased;
    }
    const trimmed = key.trim();
    if (/^(?:sha256:)?[a-f0-9]{64}$/i.test(trimmed)) {
      const normalized = normalizeSha256(trimmed);
      return {
        storageKey: `sha256:${normalized}`,
        fileName: toSha256FileName(normalized)
      };
    }
    return {
      storageKey: key,
      fileName: toSafeFileName(key)
    };
  }

  private setMemory(key: string, buffer: ArrayBuffer): void {
    const existing = this.memory.get(key);
    if (existing !== undefined) {
      this.memory.delete(key);
      this.memoryTouchSeq.delete(key);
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
      this.memoryTouchSeq.delete(oldestKey);
      if (oldestBuf !== undefined) {
        this.memoryBytes -= oldestBuf.byteLength;
      }
    }
    this.memory.set(key, buffer);
    this.memoryTouchSeq.set(key, ++this.touchSeq);
    this.memoryBytes += buffer.byteLength;
  }

  private deleteMemory(key: string): void {
    const existing = this.memory.get(key);
    if (existing !== undefined) {
      this.memory.delete(key);
      this.memoryTouchSeq.delete(key);
      this.memoryBytes -= existing.byteLength;
    }
  }

  getMaxMemoryBytes(): number {
    return this.maxMemoryBytes;
  }

  setMaxMemoryBytes(limitBytes: number): void {
    const nextLimit =
      typeof limitBytes === 'number' && Number.isFinite(limitBytes) && limitBytes >= 0
        ? Math.floor(limitBytes)
        : 0;
    this.maxMemoryBytes = nextLimit;
    while (this.memoryBytes > nextLimit && this.memory.size > 0) {
      const oldestKey = this.memory.keys().next().value;
      if (oldestKey === undefined) {
        break;
      }
      this.deleteMemory(oldestKey);
    }
  }

  clearMemoryCache(): void {
    this.memory.clear();
    this.memoryTouchSeq.clear();
    this.memoryBytes = 0;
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

  private async readFromCache(
    storageKey: string,
    fileName: string,
    maxAssetBytes: number
  ): Promise<ArrayBuffer | null> {
    const readGen = this.opfsGeneration;
    const dir = await this.getOpfsDirectory();
    if (dir) {
      const opfsBuffer = await this.withOpfsLock(async () => {
        if (readGen !== this.opfsGeneration) {
          return null;
        }
        await this.syncOpfsIndexFromDir(dir);
        try {
          const handle = await dir.getFileHandle(fileName);
          const file = await handle.getFile();
          if (file.size > this.maxAssetBytes) {
            this.removeOpfsLru(fileName);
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
          if (readGen !== this.opfsGeneration) {
            return null;
          }
          if (buffer.byteLength > this.maxAssetBytes) {
            this.removeOpfsLru(fileName);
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
          this.touchOpfsLru(fileName, buffer.byteLength);
          return buffer;
        } catch (err) {
          if (err instanceof AssetSizeLimitError) {
            throw err;
          }
          if (isNotFoundError(err) && this.opfsIndex.has(fileName)) {
            this.removeOpfsLru(fileName);
          }
          return null;
        }
      });
      if (opfsBuffer !== null) {
        return opfsBuffer;
      }
      if (readGen !== this.opfsGeneration) {
        return null;
      }
    }
    const cached = this.memory.get(storageKey);
    if (cached === undefined) {
      return null;
    }
    if (cached.byteLength > this.maxAssetBytes) {
      this.deleteMemory(storageKey);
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
    this.memory.delete(storageKey);
    this.memory.set(storageKey, cached);
    this.memoryTouchSeq.set(storageKey, ++this.touchSeq);
    return cached.slice(0);
  }

  private async writeToCache(
    storageKey: string,
    fileName: string,
    bytes: Uint8Array
  ): Promise<void> {
    const dir = await this.getOpfsDirectory();
    if (dir) {
      const wroteToOpfsOrSkippedByCap = await this.withOpfsLock(async () => {
        await this.syncOpfsIndexFromDir(dir);
        if (this.opfsMaxBytes <= 0 || bytes.byteLength > this.opfsMaxBytes) {
          this.removeOpfsLru(fileName);
          try {
            await dir.removeEntry(fileName);
          } catch {
            // Ignore missing entry.
          }
          this.deleteMemory(storageKey);
          return true;
        }

        await this.evictOpfsToFit(dir, bytes.byteLength, fileName);

        let writable: WritableStreamLike | undefined;
        let closed = false;
        try {
          const handle = await dir.getFileHandle(fileName, { create: true });
          writable = await handle.createWritable();
          // Write the Uint8Array view directly to OPFS without an extra .slice() copy.
          await writable.write(bytes);
          await writable.close();
          closed = true;
          if (storageKey.startsWith('sha256:') && !fileName.startsWith('sha256-')) {
            this.opfsFileToStorageKey.set(fileName, storageKey);
          }
          this.touchOpfsLru(fileName, bytes.byteLength);
          this.deleteMemory(storageKey);
          return true;
        } catch {
          if (!closed && writable) {
            try {
              await writable.abort?.();
            } catch {
              // Ignore abort failures during cleanup.
            }
          }
          this.removeOpfsLru(fileName);
          try {
            await dir.removeEntry(fileName);
          } catch {
            // Ignore removal failures if partial file was not created.
          }
          return false;
        }
      });
      if (wroteToOpfsOrSkippedByCap) {
        return;
      }
    }
    this.setMemory(storageKey, bytes.slice().buffer);
  }

  private async deleteFromCache(storageKey: string, fileName: string): Promise<void> {
    this.deleteMemory(storageKey);
    const dir = await this.getOpfsDirectory();
    if (dir) {
      await this.withOpfsLock(async () => {
        this.removeOpfsLru(fileName);
        try {
          await dir.removeEntry(fileName);
        } catch {
          // Entry may already be absent.
        }
      });
      return;
    }
    this.removeOpfsLru(fileName);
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
    const { storageKey, fileName } = this.resolveStorageTarget(key, expectedHash);

    // Try cache first (already returns an isolated ArrayBuffer copy).
    const cached = await this.readFromCache(storageKey, fileName, effectiveMaxAssetBytes);
    if (cached !== null) {
      if (expectedHash) {
        const actualHash = await computeSha256Hex(cached);
        if (actualHash !== expectedHash) {
          await this.deleteFromCache(storageKey, fileName);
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

    const inFlightKey = `${storageKey}\0${fetchUrl}\0${expectedHash ?? ''}\0${effectiveMaxAssetBytes}`;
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

        const bytes = await readResponseWithProgress(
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
          const actualHash = await computeSha256Hex(bytes);
          if (actualHash !== expectedHash) {
            throw new Error(
              `SHA-256 mismatch for asset "${asset.id}": expected ${expectedHash}, got ${actualHash}`
            );
          }
        }

        if (expectedHash) {
          this.aliasToStorage.set(key, { storageKey, fileName });
        }
        await this.writeToCache(storageKey, fileName, bytes);
        return toExactArrayBuffer(bytes);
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
    const { storageKey, fileName } = this.resolveLookupTarget(key);
    const dir = await this.getOpfsDirectory();
    if (dir) {
      const found = await this.withOpfsLock(async () => {
        try {
          await dir.getFileHandle(fileName);
          return true;
        } catch {
          return false;
        }
      });
      if (found) {
        return true;
      }
    }
    return this.memory.has(storageKey) || this.memory.has(key);
  }

  async evictAll(): Promise<void> {
    this.memory.clear();
    this.memoryTouchSeq.clear();
    this.memoryBytes = 0;
    const dir = await this.getOpfsDirectory();
    if (!dir) {
      this.opfsGeneration += 1;
      this.opfsIndex.clear();
      this.opfsTouchSeq.clear();
      this.opfsFileToStorageKey.clear();
      this.opfsTotalBytes = 0;
      this.aliasToStorage.clear();
      return;
    }

    await this.withOpfsLock(async () => {
      this.opfsGeneration += 1;
      this.memory.clear();
      this.memoryTouchSeq.clear();
      this.memoryBytes = 0;
      this.opfsIndex.clear();
      this.opfsTouchSeq.clear();
      this.opfsFileToStorageKey.clear();
      this.opfsTotalBytes = 0;
      this.aliasToStorage.clear();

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
    });
  }

  async getStats(): Promise<OpfsCacheStats> {
    const dir = await this.getOpfsDirectory();
    if (dir) {
      return this.withOpfsLock(async () => {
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
        for (const [storageKey, buf] of this.memory.entries()) {
          const memFileName = storageKey.startsWith('sha256:')
            ? toSha256FileName(storageKey.slice('sha256:'.length))
            : toSafeFileName(storageKey);
          if (!opfsNames.has(memFileName)) {
            entries++;
            totalBytes += buf.byteLength;
          }
        }
        return { entries, totalBytes, backend: 'opfs' };
      });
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

  /**
   * Returns up to `maxCount` (capped at 64) most-recently-used lowercase SHA-256
   * hex strings/prefixes from cached `sha256:` keys or `sha256-` OPFS entries,
   * ordered newest-first and strictly deduplicated.
   */
  listCachedAssetHashes(maxCount = MAX_CACHED_ASSET_HASHES): string[] {
    const limit =
      typeof maxCount === 'number' && Number.isFinite(maxCount)
        ? Math.max(0, Math.min(MAX_CACHED_ASSET_HASHES, Math.floor(maxCount)))
        : MAX_CACHED_ASSET_HASHES;
    if (limit === 0) {
      return [];
    }

    const latestByHash = new Map<string, number>();
    let fallbackSeq = 0;

    const recordCandidate = (raw: string, seq: number): void => {
      const hash = extractCachedSha256Hex(raw);
      if (!hash) {
        return;
      }
      const prev = latestByHash.get(hash);
      if (prev === undefined || seq > prev) {
        latestByHash.set(hash, seq);
      }
    };

    for (const fileName of this.opfsIndex.keys()) {
      fallbackSeq += 1;
      const seq = this.opfsTouchSeq.get(fileName) ?? fallbackSeq;
      const raw = this.opfsFileToStorageKey.get(fileName) ?? fileName;
      recordCandidate(raw, seq);
    }

    for (const storageKey of this.memory.keys()) {
      fallbackSeq += 1;
      const seq = this.memoryTouchSeq.get(storageKey) ?? fallbackSeq;
      recordCandidate(storageKey, seq);
    }

    if (latestByHash.size === 0) {
      return [];
    }

    return Array.from(latestByHash.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, limit)
      .map(([hash]) => hash);
  }
}
