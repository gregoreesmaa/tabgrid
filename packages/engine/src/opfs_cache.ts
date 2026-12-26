import type { AssetRef } from '@tabgrid/protocol';

export interface OpfsCacheStats {
  entries: number;
  totalBytes: number;
  backend: 'opfs' | 'memory';
}

export interface OpfsAssetCacheOptions {
  directoryName?: string;
  fetchImpl?: typeof fetch;
}

export interface GetOrFetchOptions {
  signal?: AbortSignal;
  onProgress?: (loaded: number, total: number) => void;
}

interface WritableStreamLike {
  write(data: ArrayBuffer | Uint8Array): Promise<void>;
  close(): Promise<void>;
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
  onProgress?: (loaded: number, total: number) => void
): Promise<ArrayBuffer> {
  const headerLen = Number(response.headers?.get?.('content-length') ?? '0');
  const total =
    Number.isFinite(headerLen) && headerLen > 0
      ? headerLen
      : Number.isFinite(fallbackTotal) && fallbackTotal > 0
        ? fallbackTotal
        : 0;

  if (!response.body || typeof response.body.getReader !== 'function') {
    const buf = await response.arrayBuffer();
    onProgress?.(buf.byteLength, total || buf.byteLength);
    return buf;
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    if (value && value.byteLength > 0) {
      chunks.push(value);
      loaded += value.byteLength;
      onProgress?.(loaded, total);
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

/**
 * OPFS-backed asset cache with optional SHA-256 verification and automatic
 * fallback to an in-memory Map when OPFS is unavailable (e.g. Node/jsdom tests
 * or restricted private browsing contexts).
 */
export class OpfsAssetCache {
  private readonly directoryName: string;
  private readonly fetchImpl: typeof fetch;
  private readonly memory = new Map<string, ArrayBuffer>();
  private opfsDir: DirectoryHandleLike | null = null;
  private opfsDisabled = false;

  constructor(opts: OpfsAssetCacheOptions = {}) {
    this.directoryName = opts.directoryName ?? 'tabgrid-assets';
    this.fetchImpl = opts.fetchImpl ?? ((input, init) => globalThis.fetch(input, init));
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
      this.opfsDisabled = true;
      return null;
    }
  }

  private async readFromCache(key: string): Promise<ArrayBuffer | null> {
    const dir = await this.getOpfsDirectory();
    if (dir) {
      try {
        const handle = await dir.getFileHandle(toSafeFileName(key));
        const file = await handle.getFile();
        return await file.arrayBuffer();
      } catch {
        return null;
      }
    }
    const cached = this.memory.get(key);
    return cached ? cached.slice(0) : null;
  }

  private async writeToCache(key: string, buffer: ArrayBuffer): Promise<void> {
    const dir = await this.getOpfsDirectory();
    if (dir) {
      try {
        const handle = await dir.getFileHandle(toSafeFileName(key), { create: true });
        const writable = await handle.createWritable();
        await writable.write(buffer);
        await writable.close();
        return;
      } catch {
        // Fall through to in-memory cache if OPFS writes fail (e.g. quota/private mode).
        this.opfsDisabled = true;
        this.opfsDir = null;
      }
    }
    this.memory.set(key, buffer.slice(0));
  }

  private async deleteFromCache(key: string): Promise<void> {
    const dir = await this.getOpfsDirectory();
    if (dir) {
      try {
        await dir.removeEntry(toSafeFileName(key));
      } catch {
        // Entry may already be absent.
      }
      return;
    }
    this.memory.delete(key);
  }

  async getOrFetch(asset: AssetRef, opts: GetOrFetchOptions = {}): Promise<ArrayBuffer> {
    const key = resolveKey(asset);
    const expectedHash = asset.sha256 ? normalizeSha256(asset.sha256) : undefined;

    // Try cache first
    const cached = await this.readFromCache(key);
    if (cached !== null) {
      if (expectedHash) {
        const actualHash = await computeSha256Hex(cached);
        if (actualHash !== expectedHash) {
          await this.deleteFromCache(key);
        } else {
          opts.onProgress?.(cached.byteLength, cached.byteLength);
          return cached.slice(0);
        }
      } else {
        opts.onProgress?.(cached.byteLength, cached.byteLength);
        return cached.slice(0);
      }
    }

    // Fetch from network
    const response = await this.fetchImpl(asset.url, { signal: opts.signal });
    if (!response.ok) {
      throw new Error(`Failed to fetch asset "${asset.id}" (${asset.url}): HTTP ${response.status}`);
    }

    const buffer = await readResponseWithProgress(response, asset.sizeBytes ?? 0, opts.onProgress);

    if (expectedHash) {
      const actualHash = await computeSha256Hex(buffer);
      if (actualHash !== expectedHash) {
        throw new Error(
          `SHA-256 mismatch for asset "${asset.id}": expected ${expectedHash}, got ${actualHash}`
        );
      }
    }

    await this.writeToCache(key, buffer);
    return buffer.slice(0);
  }

  async has(key: string): Promise<boolean> {
    const dir = await this.getOpfsDirectory();
    if (dir) {
      try {
        await dir.getFileHandle(toSafeFileName(key));
        return true;
      } catch {
        return false;
      }
    }
    return this.memory.has(key);
  }

  async evictAll(): Promise<void> {
    this.memory.clear();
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
      if (typeof dir.entries === 'function') {
        for await (const [, handle] of dir.entries()) {
          if (handle.kind === 'file' || typeof (handle as FileHandleLike).getFile === 'function') {
            try {
              const file = await (handle as FileHandleLike).getFile();
              entries++;
              totalBytes += file.size;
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
          } catch {
            // Skip unreadable entries.
          }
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
