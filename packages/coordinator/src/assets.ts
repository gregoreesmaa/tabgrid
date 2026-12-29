import { createHash, randomUUID } from 'node:crypto';
import { createReadStream, type Dirent } from 'node:fs';
import {
  mkdir,
  open,
  readdir,
  readFile,
  realpath,
  rename,
  rm,
  stat,
  unlink,
  writeFile
} from 'node:fs/promises';
import type { IncomingMessage, ServerResponse } from 'node:http';
import path from 'node:path';

export const ZERO_CDN_CACHE_HEADERS: Readonly<Record<string, string>> = {
  'Cache-Control': 'no-store, no-cache, must-revalidate, private, max-age=0',
  'CDN-Cache-Control': 'no-store',
  'Cloudflare-CDN-Cache-Control': 'no-store',
  'X-Robots-Tag': 'noindex, noai, noimageai'
};

export const DEFAULT_MAX_CHUNK_PART_BYTES = 32 * 1024 * 1024;
export const DEFAULT_MAX_CHUNKED_UPLOAD_BYTES = 32 * 1024 * 1024 * 1024;
export const DEFAULT_UPLOAD_TTL_MS = 6 * 3_600_000;
export const MAX_ENCRYPTED_SLICE_BYTES = 64 * 1024 * 1024;
export const MAX_CHUNK_PART_NUMBER = 10_000;
export const UPLOAD_ID_RE = /^[A-Za-z0-9_-]{8,128}$/;

const ZERO_CDN_PROPAGATED_ON_ERROR = [
  'CDN-Cache-Control',
  'Cloudflare-CDN-Cache-Control',
  'X-Robots-Tag'
] as const;

const ORPHAN_TMP_AGE_MS = 3_600_000;

const MIME_TYPES: Readonly<Record<string, string>> = {
  '.html': 'text/html; charset=utf-8',
  '.htm': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.cjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.map': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.bin': 'application/octet-stream',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.txt': 'text/plain; charset=utf-8',
  '.wgsl': 'text/plain; charset=utf-8',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2'
};

export interface ServeStaticOptions {
  /** Override Cache-Control header value. */
  cacheControl?: string;
  /** Optional extra response headers (e.g. Pragma, Expires). */
  extraHeaders?: Record<string, string>;
  /** Omit ETag and Last-Modified headers and skip 304 revalidation. */
  disableValidators?: boolean;
  /** Apply sandbox CSP header to active untrusted content (.html, .htm, .svg). */
  sandboxActiveContent?: boolean;
  /** Override ETag header value (e.g. quoted SHA-256 for CAS assets). */
  etag?: string;
  /** Override Content-Type header value. */
  contentType?: string;
}

export const SHA256_HEX_RE = /^[a-f0-9]{64}$/;

export class UploadPayloadTooLargeError extends Error {
  constructor(readonly maxBytes: number) {
    super(`Upload exceeds maximum allowed size of ${maxBytes} bytes`);
    this.name = 'UploadPayloadTooLargeError';
  }
}

export class AssetBadRequestError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'AssetBadRequestError';
  }
}

export class AssetNotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'AssetNotFoundError';
  }
}

export class AssetForbiddenError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'AssetForbiddenError';
  }
}

export interface CasAssetIndexEntry {
  sha256: string;
  kind: 'local-ref' | 'cas';
  localPath?: string;
  bytes: number;
  registeredAt: number;
  expiresAt?: number;
  jobId?: string;
  label?: string;
}

export interface ChunkedUploadPartMeta {
  partNumber: number;
  bytes: number;
  sha256: string;
  uploadedAt: number;
}

export interface ChunkedUploadMeta {
  uploadId: string;
  maxPartBytes: number;
  maxTotalBytes: number;
  totalSizeBytes?: number;
  expectedSha256?: string;
  ttlMs?: number;
  filename?: string;
  jobId?: string;
  createdAt: number;
  expiresAt: number;
  parts: Record<string, ChunkedUploadPartMeta>;
}

export interface InitChunkedUploadParams {
  partSizeBytes?: number;
  totalSizeBytes?: number;
  expectedSha256?: string;
  ttlMs?: number;
  filename?: string;
  jobId?: string;
  maxChunkPartBytes: number;
  maxChunkedUploadBytes: number;
}

export interface InitChunkedUploadResult {
  uploadId: string;
  maxPartBytes: number;
  expiresAt: number;
}

export interface CompleteChunkedUploadBody {
  parts?: Array<{ partNumber: number; sha256?: string }>;
  expectedSha256?: string;
}

export interface CompleteChunkedUploadResult {
  sha256: string;
  bytes: number;
  deduplicated: boolean;
  partCount: number;
  expiresAt?: number;
}

export interface RegisterLocalAssetParams {
  path: string;
  sha256?: string;
  sizeBytes?: number;
  ttlMs?: number;
  jobId?: string;
  label?: string;
  verifySha256?: boolean;
}

export interface RegisterLocalAssetResult {
  sha256: string;
  bytes: number;
  url: string;
  kind: 'local-ref';
  expiresAt?: number;
}

export interface PruneAssetsOptions {
  expiredOnly?: boolean;
  olderThanMs?: number;
  dryRun?: boolean;
  nowMs?: number;
}

export interface PruneAssetsResult {
  ok: true;
  dryRun: boolean;
  deletedCasCount: number;
  deletedLocalRefCount: number;
  deletedUploadCount: number;
  reclaimedBytes: number;
}

export interface StoredCasAssetResult {
  sha256: string;
  bytes: number;
  deduplicated: boolean;
}

export interface StoredTaskArtifactResult {
  bytes: number;
  sha256: string;
}

export interface ListedTaskArtifact {
  name: string;
  bytes: number;
}

export function isValidSha256Hex(value: string): boolean {
  return SHA256_HEX_RE.test(value);
}

/**
 * Validates an artifact filename strictly against traversal, separators,
 * null bytes, control characters, and reserved temporary prefixes.
 */
export function sanitizeArtifactName(
  rawName: string
): { ok: true; name: string } | { ok: false; error: string } {
  if (typeof rawName !== 'string' || rawName.length === 0) {
    return { ok: false, error: 'Artifact filename must be a non-empty string' };
  }
  if (rawName.length > 255) {
    return { ok: false, error: 'Artifact filename must be <= 255 characters' };
  }
  if (
    rawName === '.' ||
    rawName === '..' ||
    rawName.includes('..') ||
    rawName.includes('/') ||
    rawName.includes('\\') ||
    rawName.includes('\0')
  ) {
    return {
      ok: false,
      error: 'Artifact filename must not contain path separators, "..", or null bytes'
    };
  }
  if (/[\x00-\x1f\x7f<>:"|?*]/.test(rawName)) {
    return {
      ok: false,
      error: 'Artifact filename contains invalid or control characters'
    };
  }
  if (rawName.startsWith('.tmp-')) {
    return {
      ok: false,
      error: 'Artifact filename must not use reserved ".tmp-" prefix'
    };
  }
  return { ok: true, name: rawName };
}

/**
 * Maps a task ID to a safe single directory segment inside `<artifactsDir>`.
 */
export function resolveSafeTaskIdSegment(taskId: string): string {
  if (
    /^[A-Za-z0-9._-]+$/.test(taskId) &&
    taskId !== '.' &&
    !taskId.includes('..') &&
    !taskId.startsWith('.tmp-') &&
    taskId.length <= 128
  ) {
    return taskId;
  }
  const digest = createHash('sha256').update(taskId, 'utf8').digest('hex').slice(0, 32);
  return `task-${digest}`;
}

async function streamRequestToHashedTempFile(
  req: IncomingMessage,
  destDir: string,
  maxBytes: number
): Promise<{ tmpPath: string; bytes: number; sha256: string }> {
  const contentLengthHeader = req.headers['content-length'];
  if (contentLengthHeader !== undefined) {
    const rawLen = Array.isArray(contentLengthHeader)
      ? contentLengthHeader[0]
      : contentLengthHeader;
    if (typeof rawLen === 'string' && rawLen.trim().length > 0) {
      const declared = Number(rawLen.trim());
      if (Number.isFinite(declared) && declared > maxBytes) {
        throw new UploadPayloadTooLargeError(maxBytes);
      }
    }
  }

  await mkdir(destDir, { recursive: true });
  const tmpPath = path.join(destDir, `.tmp-${randomUUID()}`);
  const fh = await open(tmpPath, 'wx');
  const hasher = createHash('sha256');
  let bytes = 0;
  let success = false;

  try {
    for await (const chunk of req) {
      const buf = typeof chunk === 'string' ? Buffer.from(chunk) : (chunk as Buffer);
      bytes += buf.length;
      if (bytes > maxBytes) {
        throw new UploadPayloadTooLargeError(maxBytes);
      }
      if (buf.length > 0) {
        hasher.update(buf);
        let offset = 0;
        while (offset < buf.length) {
          const { bytesWritten } = await fh.write(buf, offset, buf.length - offset);
          if (bytesWritten <= 0) {
            throw new Error('Failed to write uploaded chunk to temporary file');
          }
          offset += bytesWritten;
        }
      }
    }
    if (req.destroyed && !req.complete) {
      throw new Error('Upload request stream aborted before completion');
    }
    await fh.close();
    success = true;
    return {
      tmpPath,
      bytes,
      sha256: hasher.digest('hex')
    };
  } finally {
    if (!success) {
      await fh.close().catch(() => undefined);
      await unlink(tmpPath).catch(() => undefined);
    }
  }
}

/**
 * Streams a binary payload into `<assetsDir>/cas/<sha256>` atomically while
 * computing SHA-256 and deduplicating identical content.
 */
export async function storeContentAddressedAsset(
  req: IncomingMessage,
  assetsDir: string,
  maxBytes: number
): Promise<StoredCasAssetResult> {
  const casDir = path.join(assetsDir, 'cas');
  const { tmpPath, bytes, sha256 } = await streamRequestToHashedTempFile(
    req,
    casDir,
    maxBytes
  );
  const targetPath = path.join(casDir, sha256);

  try {
    const existing = await stat(targetPath);
    if (existing.isFile()) {
      await unlink(tmpPath).catch(() => undefined);
      return { sha256, bytes, deduplicated: true };
    }
  } catch {
    // Target does not exist yet; proceed with atomic rename.
  }

  try {
    await rename(tmpPath, targetPath);
    return { sha256, bytes, deduplicated: false };
  } catch (err) {
    await unlink(tmpPath).catch(() => undefined);
    try {
      const existing = await stat(targetPath);
      if (existing.isFile()) {
        return { sha256, bytes, deduplicated: true };
      }
    } catch {
      // Ignore secondary stat error and rethrow the original failure.
    }
    throw err;
  }
}

/**
 * Streams a task output artifact into `<artifactsDir>/<safeTaskId>/<safeName>` atomically.
 */
export async function storeTaskArtifact(
  req: IncomingMessage,
  artifactsDir: string,
  taskId: string,
  safeName: string,
  maxBytes: number
): Promise<StoredTaskArtifactResult> {
  const safeTaskId = resolveSafeTaskIdSegment(taskId);
  const taskDir = path.join(artifactsDir, safeTaskId);
  const { tmpPath, bytes, sha256 } = await streamRequestToHashedTempFile(
    req,
    taskDir,
    maxBytes
  );
  const targetPath = path.join(taskDir, safeName);

  try {
    await rename(tmpPath, targetPath);
    return { bytes, sha256 };
  } catch (err) {
    await unlink(tmpPath).catch(() => undefined);
    throw err;
  }
}

/**
 * Lists persisted artifacts for `taskId` inside `<artifactsDir>/<safeTaskId>`.
 */
export async function listTaskArtifacts(
  artifactsDir: string,
  taskId: string
): Promise<ListedTaskArtifact[]> {
  const safeTaskId = resolveSafeTaskIdSegment(taskId);
  const taskDir = path.join(artifactsDir, safeTaskId);
  let entries: Dirent[];
  try {
    entries = await readdir(taskDir, { withFileTypes: true });
  } catch (err) {
    const code = (err as NodeJS.ErrnoException | null)?.code;
    if (code === 'ENOENT') {
      return [];
    }
    throw err;
  }

  const results: ListedTaskArtifact[] = [];
  for (const entry of entries) {
    if (!entry.isFile() || entry.name.startsWith('.tmp-')) {
      continue;
    }
    try {
      const info = await stat(path.join(taskDir, entry.name));
      if (info.isFile()) {
        results.push({ name: entry.name, bytes: info.size });
      }
    } catch {
      // Skip files removed concurrently.
    }
  }

  results.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  return results;
}

export type StaticServeResult = 'served' | 'not_found' | 'forbidden' | 'bad_request';

export function getMimeType(filePath: string): string {
  const ext = path.extname(filePath).toLowerCase();
  return MIME_TYPES[ext] ?? 'application/octet-stream';
}

function makeEtag(size: number, mtimeMs: number): string {
  const mtimeHex = Math.floor(mtimeMs).toString(16);
  return `"${size.toString(16)}-${mtimeHex}"`;
}

function etagMatches(ifNoneMatch: string | undefined, etag: string): boolean {
  if (!ifNoneMatch) {
    return false;
  }
  const trimmed = ifNoneMatch.trim();
  if (trimmed === '*') {
    return true;
  }
  const normalizedTarget = etag.replace(/^W\//, '');
  const parts = trimmed.split(',');
  for (const part of parts) {
    const candidate = part.trim().replace(/^W\//, '');
    if (candidate === normalizedTarget) {
      return true;
    }
  }
  return false;
}

export interface ByteRange {
  start: number;
  end: number;
}

/**
 * Parses a single HTTP Range header (`bytes=start-end`, `bytes=start-`, `bytes=-suffix`).
 * Returns `'none'` when no Range header is present, `'invalid'` when unsatisfiable.
 */
export function parseRangeHeader(
  header: string | undefined,
  totalSize: number
): ByteRange | 'none' | 'invalid' {
  if (!header) {
    return 'none';
  }
  const match = /^bytes=(\d*)-(\d*)$/.exec(header.trim());
  if (!match) {
    return 'invalid';
  }
  const [, startStr, endStr] = match;
  if (startStr === '' && endStr === '') {
    return 'invalid';
  }
  if (totalSize === 0) {
    return 'invalid';
  }

  if (startStr === '') {
    const suffix = Number.parseInt(endStr, 10);
    if (!Number.isSafeInteger(suffix) || suffix <= 0) {
      return 'invalid';
    }
    const start = Math.max(0, totalSize - suffix);
    return { start, end: totalSize - 1 };
  }

  const start = Number.parseInt(startStr, 10);
  if (!Number.isSafeInteger(start) || start < 0 || start >= totalSize) {
    return 'invalid';
  }

  if (endStr === '') {
    return { start, end: totalSize - 1 };
  }

  const end = Number.parseInt(endStr, 10);
  if (!Number.isSafeInteger(end) || end < start) {
    return 'invalid';
  }

  return { start, end: Math.min(end, totalSize - 1) };
}

function isWithinRoot(rootPath: string, candidatePath: string): boolean {
  const root =
    process.platform === 'win32'
      ? rootPath.replace(/^[A-Za-z]:/, (d) => d.toLowerCase())
      : rootPath;
  const candidate =
    process.platform === 'win32'
      ? candidatePath.replace(/^[A-Za-z]:/, (d) => d.toLowerCase())
      : candidatePath;
  const normalizedRoot = root.endsWith(path.sep) ? root : root + path.sep;
  return candidate === root || candidate.startsWith(normalizedRoot);
}

/**
 * Safely resolves a URL-relative path inside `rootDir` against traversal attacks.
 */
export async function resolveSafeAssetPath(
  rootDir: string,
  relativeUrlPath: string
): Promise<
  | { ok: true; filePath: string; size: number; mtimeMs: number }
  | { ok: false; status: 'not_found' | 'forbidden' | 'bad_request' }
> {
  let decoded: string;
  try {
    decoded = decodeURIComponent(relativeUrlPath);
  } catch {
    return { ok: false, status: 'bad_request' };
  }

  if (decoded.includes('\0') || decoded.includes('\\')) {
    return { ok: false, status: 'forbidden' };
  }

  const stripped = decoded.replace(/^\/+/, '');
  const rootResolved = path.resolve(rootDir);
  const candidate = path.resolve(rootResolved, stripped);

  if (!isWithinRoot(rootResolved, candidate)) {
    return { ok: false, status: 'forbidden' };
  }

  let realRoot: string;
  try {
    realRoot = await realpath(rootResolved);
  } catch {
    return { ok: false, status: 'not_found' };
  }

  let fileStat;
  try {
    fileStat = await stat(candidate);
  } catch {
    return { ok: false, status: 'not_found' };
  }

  if (!fileStat.isFile()) {
    return { ok: false, status: 'not_found' };
  }

  let realFile: string;
  try {
    realFile = await realpath(candidate);
  } catch {
    return { ok: false, status: 'not_found' };
  }

  if (!isWithinRoot(realRoot, realFile)) {
    return { ok: false, status: 'forbidden' };
  }

  return {
    ok: true,
    filePath: realFile,
    size: fileStat.size,
    mtimeMs: fileStat.mtimeMs
  };
}

/**
 * Serves a static file with ETag, Cache-Control, MIME typing, HEAD, and HTTP Range support.
 */
export async function serveStaticFile(
  req: IncomingMessage,
  res: ServerResponse,
  rootDir: string,
  relativeUrlPath: string,
  options: ServeStaticOptions = {}
): Promise<StaticServeResult> {
  const resolved = await resolveSafeAssetPath(rootDir, relativeUrlPath);
  if (!resolved.ok) {
    return resolved.status;
  }

  const { filePath, size, mtimeMs } = resolved;
  const mimeType = options.contentType ?? getMimeType(filePath);
  const etag = options.etag ?? makeEtag(size, mtimeMs);
  const ext = path.extname(filePath).toLowerCase();
  const defaultCache =
    ext === '.html' || ext === '.htm' ? 'no-cache' : 'public, max-age=3600';
  const cacheControl = options.cacheControl ?? defaultCache;

  if (!options.disableValidators && etagMatches(req.headers['if-none-match'], etag)) {
    res.setHeader('Cache-Control', cacheControl);
    if (options.extraHeaders) {
      for (const [name, value] of Object.entries(options.extraHeaders)) {
        res.setHeader(name, value);
      }
    }
    res.setHeader('Accept-Ranges', 'bytes');
    res.setHeader('ETag', etag);
    res.setHeader('Last-Modified', new Date(mtimeMs).toUTCString());
    res.statusCode = 304;
    res.end();
    return 'served';
  }

  const rangeHeader = req.headers.range;
  const range = parseRangeHeader(
    typeof rangeHeader === 'string' ? rangeHeader : undefined,
    size
  );

  if (range === 'invalid') {
    res.statusCode = 416;
    res.setHeader('Cache-Control', 'no-store');
    if (options.extraHeaders) {
      for (const headerName of ZERO_CDN_PROPAGATED_ON_ERROR) {
        const val = options.extraHeaders[headerName];
        if (val !== undefined) {
          res.setHeader(headerName, val);
        }
      }
    }
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Content-Range', `bytes */${size}`);
    res.end();
    return 'served';
  }

  res.setHeader('Content-Type', mimeType);
  res.setHeader('X-Content-Type-Options', 'nosniff');
  if (
    options.sandboxActiveContent &&
    (ext === '.html' || ext === '.htm' || ext === '.svg')
  ) {
    res.setHeader('Content-Security-Policy', "default-src 'none'; sandbox");
  }
  res.setHeader('Cache-Control', cacheControl);
  if (options.extraHeaders) {
    for (const [name, value] of Object.entries(options.extraHeaders)) {
      res.setHeader(name, value);
    }
  }
  res.setHeader('Accept-Ranges', 'bytes');

  if (!options.disableValidators) {
    res.setHeader('ETag', etag);
    res.setHeader('Last-Modified', new Date(mtimeMs).toUTCString());
  }

  const isHead = req.method === 'HEAD';

  if (range !== 'none') {
    const chunkLength = range.end - range.start + 1;
    res.statusCode = 206;
    res.setHeader('Content-Range', `bytes ${range.start}-${range.end}/${size}`);
    res.setHeader('Content-Length', String(chunkLength));
    if (isHead) {
      res.end();
      return 'served';
    }
    await streamFile(res, filePath, { start: range.start, end: range.end });
    return 'served';
  }

  res.statusCode = 200;
  res.setHeader('Content-Length', String(size));
  if (isHead) {
    res.end();
    return 'served';
  }
  await streamFile(res, filePath);
  return 'served';
}

function streamFile(
  res: ServerResponse,
  filePath: string,
  range?: { start: number; end: number }
): Promise<void> {
  return new Promise((resolve) => {
    const stream = createReadStream(filePath, range);
    const done = (): void => {
      resolve();
    };
    stream.on('error', () => {
      if (!res.headersSent) {
        res.removeHeader('Content-Length');
        res.removeHeader('Content-Range');
        res.removeHeader('ETag');
        res.removeHeader('Last-Modified');
        res.removeHeader('Accept-Ranges');
        res.removeHeader('Cache-Control');
        res.removeHeader('Pragma');
        res.removeHeader('Expires');
        res.removeHeader('Content-Security-Policy');
        res.removeHeader('X-TabGrid-Sha256');
        res.statusCode = 500;
        res.setHeader('Cache-Control', 'no-store');
        res.setHeader('X-Content-Type-Options', 'nosniff');
        res.setHeader('Content-Type', 'text/plain; charset=utf-8');
        res.setHeader('Content-Length', String(Buffer.byteLength('Internal Server Error')));
        res.end('Internal Server Error');
      } else if (!res.writableEnded && !res.destroyed) {
        res.destroy();
      }
      done();
    });
    stream.on('end', done);
    res.on('close', () => {
      if (!stream.destroyed) {
        stream.destroy();
      }
      done();
    });
    stream.pipe(res);
  });
}

// ---------------------------------------------------------------------------
// CAS Asset Index (zero-copy local references + TTL metadata)
// ---------------------------------------------------------------------------

/**
 * Serialized, atomic JSON index persisted at `<assetsDir>/cas-index.json`.
 */
export class CasAssetIndex {
  private readonly indexPath: string;
  private queue: Promise<void> = Promise.resolve();

  constructor(private readonly assetsDir: string) {
    this.indexPath = path.join(assetsDir, 'cas-index.json');
  }

  private enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.queue.then(fn, fn);
    this.queue = next.then(
      () => undefined,
      () => undefined
    );
    return next;
  }

  private async readEntriesUnlocked(): Promise<Record<string, CasAssetIndexEntry>> {
    try {
      const raw = await readFile(this.indexPath, 'utf8');
      const parsed = JSON.parse(raw) as unknown;
      if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
        return {};
      }
      return parsed as Record<string, CasAssetIndexEntry>;
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | null)?.code;
      if (code === 'ENOENT') {
        return {};
      }
      throw err;
    }
  }

  private async writeEntriesUnlocked(entries: Record<string, CasAssetIndexEntry>): Promise<void> {
    await mkdir(this.assetsDir, { recursive: true });
    const tmpPath = path.join(this.assetsDir, `.cas-index.tmp-${randomUUID()}`);
    try {
      await writeFile(tmpPath, JSON.stringify(entries), 'utf8');
      await rename(tmpPath, this.indexPath);
    } catch (err) {
      await unlink(tmpPath).catch(() => undefined);
      throw err;
    }
  }

  async get(sha256: string): Promise<CasAssetIndexEntry | null> {
    return this.enqueue(async () => {
      const entries = await this.readEntriesUnlocked();
      const entry = entries[sha256];
      return entry ? { ...entry } : null;
    });
  }

  async upsert(entry: CasAssetIndexEntry): Promise<CasAssetIndexEntry> {
    return this.enqueue(async () => {
      const entries = await this.readEntriesUnlocked();
      entries[entry.sha256] = { ...entry };
      await this.writeEntriesUnlocked(entries);
      return { ...entry };
    });
  }

  async remove(sha256: string): Promise<boolean> {
    return this.enqueue(async () => {
      const entries = await this.readEntriesUnlocked();
      if (!(sha256 in entries)) {
        return false;
      }
      delete entries[sha256];
      await this.writeEntriesUnlocked(entries);
      return true;
    });
  }

  async list(): Promise<CasAssetIndexEntry[]> {
    return this.enqueue(async () => {
      const entries = await this.readEntriesUnlocked();
      return Object.values(entries).map((e) => ({ ...e }));
    });
  }

  async mutate<T>(
    fn: (entries: Record<string, CasAssetIndexEntry>) => Promise<{ result: T; dirty: boolean }> | { result: T; dirty: boolean }
  ): Promise<T> {
    return this.enqueue(async () => {
      const entries = await this.readEntriesUnlocked();
      const { result, dirty } = await fn(entries);
      if (dirty) {
        await this.writeEntriesUnlocked(entries);
      }
      return result;
    });
  }
}

export async function computeFileSha256(filePath: string): Promise<string> {
  const hasher = createHash('sha256');
  const stream = createReadStream(filePath);
  for await (const chunk of stream) {
    hasher.update(typeof chunk === 'string' ? Buffer.from(chunk) : (chunk as Buffer));
  }
  return hasher.digest('hex');
}

/**
 * Reads an inclusive byte range `[start, end]` from `filePath` into a Buffer.
 */
export async function readFileByteSlice(
  filePath: string,
  start: number,
  end: number
): Promise<Buffer> {
  const length = end >= start ? end - start + 1 : 0;
  if (length <= 0) {
    return Buffer.alloc(0);
  }
  const fh = await open(filePath, 'r');
  try {
    const buffer = Buffer.allocUnsafe(length);
    let offset = 0;
    while (offset < length) {
      const { bytesRead } = await fh.read(buffer, offset, length - offset, start + offset);
      if (bytesRead === 0) {
        return buffer.subarray(0, offset);
      }
      offset += bytesRead;
    }
    return buffer;
  } finally {
    await fh.close().catch(() => undefined);
  }
}

/**
 * Registers an existing local file in the CAS index without copying bytes.
 */
export async function registerLocalAsset(
  casIndex: CasAssetIndex,
  params: RegisterLocalAssetParams
): Promise<RegisterLocalAssetResult> {
  if (typeof params.path !== 'string' || params.path.length === 0 || !path.isAbsolute(params.path)) {
    throw new AssetBadRequestError('Field "path" must be a non-empty absolute file path');
  }
  if (params.path.includes('\0')) {
    throw new AssetBadRequestError('Field "path" must not contain null bytes');
  }

  let fileStat;
  try {
    fileStat = await stat(params.path);
  } catch (err) {
    const code = (err as NodeJS.ErrnoException | null)?.code;
    if (code === 'ENOENT') {
      throw new AssetNotFoundError(`Local asset file not found: "${params.path}"`);
    }
    throw err;
  }
  if (!fileStat.isFile()) {
    throw new AssetBadRequestError(`Local asset path is not a regular file: "${params.path}"`);
  }

  const realLocalPath = await realpath(params.path);
  if (params.sizeBytes !== undefined) {
    if (
      typeof params.sizeBytes !== 'number' ||
      !Number.isFinite(params.sizeBytes) ||
      !Number.isSafeInteger(params.sizeBytes) ||
      params.sizeBytes < 0
    ) {
      throw new AssetBadRequestError('Field "sizeBytes" must be a non-negative safe integer');
    }
    if (fileStat.size !== params.sizeBytes) {
      throw new AssetBadRequestError(
        `Local asset size mismatch: expected ${params.sizeBytes} bytes, found ${fileStat.size} bytes`
      );
    }
  }

  let sha256: string;
  if (params.sha256 !== undefined) {
    if (typeof params.sha256 !== 'string' || !isValidSha256Hex(params.sha256)) {
      throw new AssetBadRequestError(
        'Field "sha256" must be 64 lowercase hexadecimal characters'
      );
    }
    sha256 = params.sha256;
    if (params.verifySha256 === true) {
      const computed = await computeFileSha256(realLocalPath);
      if (computed !== sha256) {
        throw new AssetBadRequestError(
          `Local asset SHA-256 mismatch: expected ${sha256}, computed ${computed}`
        );
      }
    }
  } else {
    sha256 = await computeFileSha256(realLocalPath);
  }

  let expiresAt: number | undefined;
  const now = Date.now();
  if (params.ttlMs !== undefined) {
    if (typeof params.ttlMs !== 'number' || !Number.isFinite(params.ttlMs) || params.ttlMs <= 0) {
      throw new AssetBadRequestError('Field "ttlMs" must be a positive finite number');
    }
    expiresAt = now + Math.floor(params.ttlMs);
  }

  let jobId: string | undefined;
  if (params.jobId !== undefined) {
    if (typeof params.jobId !== 'string' || params.jobId.trim().length === 0) {
      throw new AssetBadRequestError('Field "jobId" must be a non-empty string');
    }
    jobId = params.jobId.trim();
  }

  let label: string | undefined;
  if (params.label !== undefined) {
    if (typeof params.label !== 'string') {
      throw new AssetBadRequestError('Field "label" must be a string');
    }
    const trimmed = params.label.trim();
    if (trimmed.length > 0) {
      if (trimmed.length > 255) {
        throw new AssetBadRequestError('Field "label" must be <= 255 characters');
      }
      label = trimmed;
    }
  }

  await casIndex.upsert({
    sha256,
    kind: 'local-ref',
    localPath: realLocalPath,
    bytes: fileStat.size,
    registeredAt: now,
    ...(expiresAt !== undefined ? { expiresAt } : {}),
    ...(jobId !== undefined ? { jobId } : {}),
    ...(label !== undefined ? { label } : {})
  });

  return {
    sha256,
    bytes: fileStat.size,
    url: `/api/assets/cas/${sha256}`,
    kind: 'local-ref',
    ...(expiresAt !== undefined ? { expiresAt } : {})
  };
}

// ---------------------------------------------------------------------------
// Chunked Multipart CAS Uploads
// ---------------------------------------------------------------------------

const uploadLocks = new Map<string, Promise<void>>();

function withUploadLock<T>(key: string, fn: () => Promise<T>): Promise<T> {
  const prev = uploadLocks.get(key) ?? Promise.resolve();
  const next = prev.then(fn, fn);
  const tail = next.then(
    () => undefined,
    () => undefined
  );
  uploadLocks.set(key, tail);
  void tail.finally(() => {
    if (uploadLocks.get(key) === tail) {
      uploadLocks.delete(key);
    }
  });
  return next;
}

export function isValidUploadId(uploadId: string): boolean {
  return UPLOAD_ID_RE.test(uploadId);
}

export function parseChunkPartNumber(raw: string): number | null {
  if (!/^[1-9]\d*$/.test(raw)) {
    return null;
  }
  const num = Number.parseInt(raw, 10);
  if (!Number.isSafeInteger(num) || num < 1 || num > MAX_CHUNK_PART_NUMBER) {
    return null;
  }
  return num;
}

function getUploadDir(assetsDir: string, uploadId: string): string {
  return path.join(assetsDir, 'uploads', uploadId);
}

function getPartFileName(partNumber: number): string {
  return `part-${String(partNumber).padStart(6, '0')}.bin`;
}

async function readUploadMetaUnlocked(
  uploadDir: string
): Promise<ChunkedUploadMeta | null> {
  const metaPath = path.join(uploadDir, 'meta.json');
  try {
    const raw = await readFile(metaPath, 'utf8');
    const parsed = JSON.parse(raw) as unknown;
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
      return null;
    }
    return parsed as ChunkedUploadMeta;
  } catch (err) {
    const code = (err as NodeJS.ErrnoException | null)?.code;
    if (code === 'ENOENT') {
      return null;
    }
    throw err;
  }
}

async function writeUploadMetaUnlocked(
  uploadDir: string,
  meta: ChunkedUploadMeta
): Promise<void> {
  const metaPath = path.join(uploadDir, 'meta.json');
  const tmpPath = path.join(uploadDir, `.tmp-meta-${randomUUID()}`);
  try {
    await writeFile(tmpPath, JSON.stringify(meta), 'utf8');
    await rename(tmpPath, metaPath);
  } catch (err) {
    await unlink(tmpPath).catch(() => undefined);
    throw err;
  }
}

export async function initChunkedUpload(
  assetsDir: string,
  params: InitChunkedUploadParams
): Promise<InitChunkedUploadResult> {
  const maxAllowedPart = params.maxChunkPartBytes;
  const maxAllowedTotal = params.maxChunkedUploadBytes;

  let maxPartBytes = maxAllowedPart;
  if (params.partSizeBytes !== undefined) {
    if (
      typeof params.partSizeBytes !== 'number' ||
      !Number.isFinite(params.partSizeBytes) ||
      !Number.isSafeInteger(params.partSizeBytes) ||
      params.partSizeBytes < 1
    ) {
      throw new AssetBadRequestError('Field "partSizeBytes" must be a positive safe integer');
    }
    if (params.partSizeBytes > maxAllowedPart) {
      throw new AssetBadRequestError(
        `Field "partSizeBytes" exceeds maximum allowed part size of ${maxAllowedPart} bytes`
      );
    }
    maxPartBytes = params.partSizeBytes;
  }

  let totalSizeBytes: number | undefined;
  if (params.totalSizeBytes !== undefined) {
    if (
      typeof params.totalSizeBytes !== 'number' ||
      !Number.isFinite(params.totalSizeBytes) ||
      !Number.isSafeInteger(params.totalSizeBytes) ||
      params.totalSizeBytes < 0
    ) {
      throw new AssetBadRequestError('Field "totalSizeBytes" must be a non-negative safe integer');
    }
    if (params.totalSizeBytes > maxAllowedTotal) {
      throw new UploadPayloadTooLargeError(maxAllowedTotal);
    }
    totalSizeBytes = params.totalSizeBytes;
  }

  let expectedSha256: string | undefined;
  if (params.expectedSha256 !== undefined) {
    if (typeof params.expectedSha256 !== 'string' || !isValidSha256Hex(params.expectedSha256)) {
      throw new AssetBadRequestError(
        'Field "expectedSha256" must be 64 lowercase hexadecimal characters'
      );
    }
    expectedSha256 = params.expectedSha256;
  }

  let ttlMs: number | undefined;
  if (params.ttlMs !== undefined) {
    if (typeof params.ttlMs !== 'number' || !Number.isFinite(params.ttlMs) || params.ttlMs <= 0) {
      throw new AssetBadRequestError('Field "ttlMs" must be a positive finite number');
    }
    ttlMs = Math.max(1_000, Math.floor(params.ttlMs));
  }

  let filename: string | undefined;
  if (params.filename !== undefined) {
    if (typeof params.filename !== 'string') {
      throw new AssetBadRequestError('Field "filename" must be a string');
    }
    const trimmed = params.filename.trim();
    if (trimmed.length > 0) {
      if (trimmed.length > 255 || /[\x00-\x1f\x7f]/.test(trimmed)) {
        throw new AssetBadRequestError('Invalid filename metadata');
      }
      filename = trimmed;
    }
  }

  let jobId: string | undefined;
  if (params.jobId !== undefined) {
    if (typeof params.jobId !== 'string' || params.jobId.trim().length === 0) {
      throw new AssetBadRequestError('Field "jobId" must be a non-empty string');
    }
    jobId = params.jobId.trim();
  }

  const now = Date.now();
  const uploadId = randomUUID();
  const sessionTtl = ttlMs ?? DEFAULT_UPLOAD_TTL_MS;
  const expiresAt = now + sessionTtl;
  const uploadDir = getUploadDir(assetsDir, uploadId);
  await mkdir(uploadDir, { recursive: true });

  const meta: ChunkedUploadMeta = {
    uploadId,
    maxPartBytes,
    maxTotalBytes: maxAllowedTotal,
    ...(totalSizeBytes !== undefined ? { totalSizeBytes } : {}),
    ...(expectedSha256 !== undefined ? { expectedSha256 } : {}),
    ...(ttlMs !== undefined ? { ttlMs } : {}),
    ...(filename !== undefined ? { filename } : {}),
    ...(jobId !== undefined ? { jobId } : {}),
    createdAt: now,
    expiresAt,
    parts: {}
  };

  await writeUploadMetaUnlocked(uploadDir, meta);
  return { uploadId, maxPartBytes, expiresAt };
}

export async function uploadChunkPart(
  req: IncomingMessage,
  assetsDir: string,
  uploadId: string,
  partNumber: number,
  opts: {
    expectedPartSha256?: string;
    requireJobId?: string;
    maxUploadBytesOverride?: number;
  } = {}
): Promise<{ uploadId: string; partNumber: number; bytes: number; sha256: string }> {
  if (!isValidUploadId(uploadId)) {
    throw new AssetBadRequestError('Invalid upload ID');
  }
  if (opts.expectedPartSha256 !== undefined && !isValidSha256Hex(opts.expectedPartSha256)) {
    throw new AssetBadRequestError(
      'Header "X-Part-Sha256" must be 64 lowercase hexadecimal characters'
    );
  }

  const uploadDir = getUploadDir(assetsDir, uploadId);
  const initialMeta = await readUploadMetaUnlocked(uploadDir);
  if (!initialMeta || Date.now() >= initialMeta.expiresAt) {
    throw new AssetNotFoundError(`Upload session "${uploadId}" not found or expired`);
  }
  if (opts.requireJobId !== undefined && initialMeta.jobId !== opts.requireJobId) {
    throw new AssetForbiddenError('Capability token jobId does not match upload session');
  }

  const effectiveMaxPartBytes =
    opts.maxUploadBytesOverride !== undefined
      ? Math.min(initialMeta.maxPartBytes, opts.maxUploadBytesOverride)
      : initialMeta.maxPartBytes;

  const { tmpPath, bytes, sha256 } = await streamRequestToHashedTempFile(
    req,
    uploadDir,
    effectiveMaxPartBytes
  );

  if (opts.expectedPartSha256 !== undefined && sha256 !== opts.expectedPartSha256) {
    await unlink(tmpPath).catch(() => undefined);
    throw new AssetBadRequestError(
      `Part ${partNumber} SHA-256 mismatch: expected ${opts.expectedPartSha256}, computed ${sha256}`
    );
  }

  const lockKey = path.resolve(uploadDir);
  return withUploadLock(lockKey, async () => {
    try {
      const meta = await readUploadMetaUnlocked(uploadDir);
      if (!meta || Date.now() >= meta.expiresAt) {
        throw new AssetNotFoundError(`Upload session "${uploadId}" not found or expired`);
      }
      if (opts.requireJobId !== undefined && meta.jobId !== opts.requireJobId) {
        throw new AssetForbiddenError('Capability token jobId does not match upload session');
      }

      const partKey = String(partNumber);
      let otherBytes = 0;
      for (const [k, part] of Object.entries(meta.parts)) {
        if (k !== partKey) {
          otherBytes += part.bytes;
        }
      }
      const projectedTotal = otherBytes + bytes;
      const totalCap = Math.min(
        meta.maxTotalBytes,
        opts.maxUploadBytesOverride ?? meta.maxTotalBytes,
        meta.totalSizeBytes ?? meta.maxTotalBytes
      );
      if (projectedTotal > totalCap) {
        throw new UploadPayloadTooLargeError(totalCap);
      }

      const partPath = path.join(uploadDir, getPartFileName(partNumber));
      await rename(tmpPath, partPath);
      meta.parts[partKey] = {
        partNumber,
        bytes,
        sha256,
        uploadedAt: Date.now()
      };
      await writeUploadMetaUnlocked(uploadDir, meta);
      return { uploadId, partNumber, bytes, sha256 };
    } catch (err) {
      await unlink(tmpPath).catch(() => undefined);
      throw err;
    }
  });
}

export async function completeChunkedUpload(
  assetsDir: string,
  casIndex: CasAssetIndex,
  uploadId: string,
  body: CompleteChunkedUploadBody,
  opts: {
    requireJobId?: string;
    maxUploadBytesOverride?: number;
  } = {}
): Promise<CompleteChunkedUploadResult> {
  if (!isValidUploadId(uploadId)) {
    throw new AssetBadRequestError('Invalid upload ID');
  }

  const uploadDir = getUploadDir(assetsDir, uploadId);
  const lockKey = path.resolve(uploadDir);

  return withUploadLock(lockKey, async () => {
    const meta = await readUploadMetaUnlocked(uploadDir);
    if (!meta || Date.now() >= meta.expiresAt) {
      throw new AssetNotFoundError(`Upload session "${uploadId}" not found or expired`);
    }
    if (opts.requireJobId !== undefined && meta.jobId !== opts.requireJobId) {
      throw new AssetForbiddenError('Capability token jobId does not match upload session');
    }

    const partNumbers = Object.values(meta.parts)
      .map((p) => p.partNumber)
      .sort((a, b) => a - b);

    if (partNumbers.length === 0) {
      throw new AssetBadRequestError('Cannot complete upload session with zero parts');
    }
    for (let i = 0; i < partNumbers.length; i++) {
      if (partNumbers[i] !== i + 1) {
        throw new AssetBadRequestError(
          `Missing upload part ${i + 1}: parts must be contiguous starting at 1`
        );
      }
    }

    if (body.parts !== undefined) {
      if (!Array.isArray(body.parts)) {
        throw new AssetBadRequestError('Field "parts" must be an array');
      }
      if (body.parts.length !== partNumbers.length) {
        throw new AssetBadRequestError(
          `Declared part count (${body.parts.length}) does not match uploaded part count (${partNumbers.length})`
        );
      }
      const seenDeclared = new Set<number>();
      for (const decl of body.parts) {
        if (
          typeof decl !== 'object' ||
          decl === null ||
          typeof decl.partNumber !== 'number' ||
          !Number.isSafeInteger(decl.partNumber) ||
          decl.partNumber < 1 ||
          decl.partNumber > partNumbers.length
        ) {
          throw new AssetBadRequestError('Invalid part entry in "parts"');
        }
        if (seenDeclared.has(decl.partNumber)) {
          throw new AssetBadRequestError(`Duplicate partNumber ${decl.partNumber} in "parts"`);
        }
        seenDeclared.add(decl.partNumber);
        const recorded = meta.parts[String(decl.partNumber)];
        if (!recorded) {
          throw new AssetBadRequestError(`Declared part ${decl.partNumber} was not uploaded`);
        }
        if (decl.sha256 !== undefined) {
          if (typeof decl.sha256 !== 'string' || !isValidSha256Hex(decl.sha256)) {
            throw new AssetBadRequestError(
              `Invalid sha256 for part ${decl.partNumber}`
            );
          }
          if (decl.sha256 !== recorded.sha256) {
            throw new AssetBadRequestError(
              `Part ${decl.partNumber} SHA-256 mismatch: expected ${decl.sha256}, uploaded ${recorded.sha256}`
            );
          }
        }
      }
    }

    const expectedSha256 = body.expectedSha256 ?? meta.expectedSha256;
    if (expectedSha256 !== undefined && (typeof expectedSha256 !== 'string' || !isValidSha256Hex(expectedSha256))) {
      throw new AssetBadRequestError(
        'Field "expectedSha256" must be 64 lowercase hexadecimal characters'
      );
    }

    let declaredTotal = 0;
    for (const partNum of partNumbers) {
      declaredTotal += meta.parts[String(partNum)]!.bytes;
    }
    if (meta.totalSizeBytes !== undefined && declaredTotal !== meta.totalSizeBytes) {
      throw new AssetBadRequestError(
        `Total uploaded size (${declaredTotal}) does not match expected totalSizeBytes (${meta.totalSizeBytes})`
      );
    }
    const totalCap = Math.min(
      meta.maxTotalBytes,
      opts.maxUploadBytesOverride ?? meta.maxTotalBytes
    );
    if (declaredTotal > totalCap) {
      throw new UploadPayloadTooLargeError(totalCap);
    }

    const casDir = path.join(assetsDir, 'cas');
    await mkdir(casDir, { recursive: true });
    const tmpPath = path.join(casDir, `.tmp-${randomUUID()}`);
    const fh = await open(tmpPath, 'wx');
    const hasher = createHash('sha256');
    let actualTotal = 0;
    let success = false;

    try {
      for (const partNum of partNumbers) {
        const partPath = path.join(uploadDir, getPartFileName(partNum));
        const readStream = createReadStream(partPath);
        for await (const chunk of readStream) {
          const buf = typeof chunk === 'string' ? Buffer.from(chunk) : (chunk as Buffer);
          if (buf.length === 0) {
            continue;
          }
          actualTotal += buf.length;
          if (actualTotal > totalCap) {
            throw new UploadPayloadTooLargeError(totalCap);
          }
          hasher.update(buf);
          let offset = 0;
          while (offset < buf.length) {
            const { bytesWritten } = await fh.write(buf, offset, buf.length - offset);
            if (bytesWritten <= 0) {
              throw new Error('Failed to write assembled chunk to temporary CAS file');
            }
            offset += bytesWritten;
          }
        }
      }
      await fh.close();
      const sha256 = hasher.digest('hex');

      if (meta.totalSizeBytes !== undefined && actualTotal !== meta.totalSizeBytes) {
        throw new AssetBadRequestError(
          `Assembled size (${actualTotal}) does not match expected totalSizeBytes (${meta.totalSizeBytes})`
        );
      }
      if (expectedSha256 !== undefined && sha256 !== expectedSha256) {
        throw new AssetBadRequestError(
          `Assembled asset SHA-256 mismatch: expected ${expectedSha256}, computed ${sha256}`
        );
      }

      const targetPath = path.join(casDir, sha256);
      let deduplicated = false;
      try {
        const existing = await stat(targetPath);
        if (existing.isFile()) {
          deduplicated = true;
          await unlink(tmpPath).catch(() => undefined);
        }
      } catch {
        // Target does not exist yet.
      }

      if (!deduplicated) {
        try {
          await rename(tmpPath, targetPath);
        } catch (err) {
          await unlink(tmpPath).catch(() => undefined);
          const existing = await stat(targetPath).catch(() => null);
          if (existing?.isFile()) {
            deduplicated = true;
          } else {
            throw err;
          }
        }
      }

      success = true;
      await rm(uploadDir, { recursive: true, force: true }).catch(() => undefined);

      const now = Date.now();
      const expiresAt = meta.ttlMs !== undefined ? now + meta.ttlMs : undefined;
      if (expiresAt !== undefined || meta.jobId !== undefined) {
        await casIndex.mutate((entries) => {
          const prev = entries[sha256];
          // Preserve non-expiring CAS entries when deduplicating.
          if (prev && prev.kind === 'cas' && prev.expiresAt === undefined) {
            return { result: undefined, dirty: false };
          }
          const nextExpiresAt =
            prev && prev.kind === 'cas' && prev.expiresAt !== undefined && expiresAt !== undefined
              ? Math.max(prev.expiresAt, expiresAt)
              : expiresAt;
          entries[sha256] = {
            sha256,
            kind: 'cas',
            bytes: actualTotal,
            registeredAt: prev?.registeredAt ?? now,
            ...(nextExpiresAt !== undefined ? { expiresAt: nextExpiresAt } : {}),
            ...(meta.jobId !== undefined ? { jobId: meta.jobId } : prev?.jobId !== undefined ? { jobId: prev.jobId } : {})
          };
          return { result: undefined, dirty: true };
        });
      }

      return {
        sha256,
        bytes: actualTotal,
        deduplicated,
        partCount: partNumbers.length,
        ...(expiresAt !== undefined ? { expiresAt } : {})
      };
    } finally {
      if (!success) {
        await fh.close().catch(() => undefined);
        await unlink(tmpPath).catch(() => undefined);
      }
    }
  });
}

export async function deleteChunkedUpload(
  assetsDir: string,
  uploadId: string,
  opts: { requireJobId?: string } = {}
): Promise<void> {
  if (!isValidUploadId(uploadId)) {
    throw new AssetBadRequestError('Invalid upload ID');
  }
  const uploadDir = getUploadDir(assetsDir, uploadId);
  const lockKey = path.resolve(uploadDir);
  await withUploadLock(lockKey, async () => {
    if (opts.requireJobId !== undefined) {
      const meta = await readUploadMetaUnlocked(uploadDir);
      if (!meta) {
        throw new AssetNotFoundError(`Upload session "${uploadId}" not found`);
      }
      if (meta.jobId !== opts.requireJobId) {
        throw new AssetForbiddenError('Capability token jobId does not match upload session');
      }
    }
    await rm(uploadDir, { recursive: true, force: true });
  });
}

// ---------------------------------------------------------------------------
// Asset TTL / GC Pruning
// ---------------------------------------------------------------------------

async function getDirectoryBytes(dirPath: string): Promise<number> {
  let total = 0;
  let entries: Dirent[];
  try {
    entries = await readdir(dirPath, { withFileTypes: true });
  } catch {
    return 0;
  }
  for (const entry of entries) {
    const full = path.join(dirPath, entry.name);
    if (entry.isFile()) {
      const st = await stat(full).catch(() => null);
      if (st?.isFile()) {
        total += st.size;
      }
    } else if (entry.isDirectory()) {
      total += await getDirectoryBytes(full);
    }
  }
  return total;
}

/**
 * Prunes expired `local-ref` index entries (without deleting external user files),
 * expired/old CAS blobs in `<assetsDir>/cas/`, and expired/abandoned upload dirs.
 */
export async function pruneAssets(
  assetsDir: string,
  casIndex: CasAssetIndex,
  opts: PruneAssetsOptions = {}
): Promise<PruneAssetsResult> {
  const dryRun = opts.dryRun === true;
  const nowMs = opts.nowMs ?? Date.now();
  const expiredOnly = opts.expiredOnly ?? opts.olderThanMs === undefined;
  const olderThanMs = opts.olderThanMs;

  let deletedCasCount = 0;
  let deletedLocalRefCount = 0;
  let deletedUploadCount = 0;
  let reclaimedBytes = 0;

  const casDir = path.join(assetsDir, 'cas');

  // 1) Prune local-ref entries (NEVER unlink external files) and indexed CAS blobs.
  await casIndex.mutate(async (entries) => {
    let dirty = false;
    for (const [sha256, entry] of Object.entries(entries)) {
      const isExpired = entry.expiresAt !== undefined && nowMs >= entry.expiresAt;
      const isOld =
        !expiredOnly &&
        olderThanMs !== undefined &&
        nowMs - entry.registeredAt >= olderThanMs;
      if (!isExpired && !isOld) {
        continue;
      }

      if (entry.kind === 'local-ref') {
        deletedLocalRefCount += 1;
        if (!dryRun) {
          delete entries[sha256];
          dirty = true;
        }
        continue;
      }

      // kind === 'cas'
      const blobPath = path.join(casDir, sha256);
      const st = await stat(blobPath).catch(() => null);
      if (st?.isFile()) {
        reclaimedBytes += st.size;
        deletedCasCount += 1;
        if (!dryRun) {
          await unlink(blobPath).catch(() => undefined);
          delete entries[sha256];
          dirty = true;
        }
      } else if (!dryRun) {
        delete entries[sha256];
        dirty = true;
      }
    }
    return { result: undefined, dirty };
  });

  // 2) Prune unindexed old CAS blobs and stale .tmp-* files inside <assetsDir>/cas/.
  const remainingEntries = await casIndex.list();
  const indexedShas = new Set(remainingEntries.map((e) => e.sha256));
  const casDirEntries = await readdir(casDir, { withFileTypes: true }).catch(() => [] as Dirent[]);
  for (const dirent of casDirEntries) {
    if (!dirent.isFile()) {
      continue;
    }
    const fullPath = path.join(casDir, dirent.name);
    if (dirent.name.startsWith('.tmp-')) {
      const st = await stat(fullPath).catch(() => null);
      if (!st?.isFile()) continue;
      const tmpCutoff =
        !expiredOnly && olderThanMs !== undefined
          ? Math.min(ORPHAN_TMP_AGE_MS, olderThanMs)
          : ORPHAN_TMP_AGE_MS;
      if (nowMs - st.mtimeMs >= tmpCutoff) {
        reclaimedBytes += st.size;
        if (!dryRun) {
          await unlink(fullPath).catch(() => undefined);
        }
      }
      continue;
    }
    if (!isValidSha256Hex(dirent.name) || indexedShas.has(dirent.name)) {
      continue;
    }
    if (!expiredOnly && olderThanMs !== undefined) {
      const st = await stat(fullPath).catch(() => null);
      if (st?.isFile() && nowMs - st.mtimeMs >= olderThanMs) {
        reclaimedBytes += st.size;
        deletedCasCount += 1;
        if (!dryRun) {
          await unlink(fullPath).catch(() => undefined);
        }
      }
    }
  }

  // 3) Prune expired or abandoned upload staging directories.
  const uploadsDir = path.join(assetsDir, 'uploads');
  const uploadDirEntries = await readdir(uploadsDir, { withFileTypes: true }).catch(() => [] as Dirent[]);
  for (const dirent of uploadDirEntries) {
    if (!dirent.isDirectory()) {
      continue;
    }
    const dirPath = path.join(uploadsDir, dirent.name);
    const meta = await readUploadMetaUnlocked(dirPath).catch(() => null);
    let shouldDelete = false;
    if (meta) {
      const isExpired = nowMs >= meta.expiresAt;
      const isOld =
        !expiredOnly &&
        olderThanMs !== undefined &&
        nowMs - meta.createdAt >= olderThanMs;
      shouldDelete = isExpired || isOld;
    } else {
      const st = await stat(dirPath).catch(() => null);
      if (st) {
        const orphanCutoff =
          !expiredOnly && olderThanMs !== undefined
            ? Math.min(DEFAULT_UPLOAD_TTL_MS, olderThanMs)
            : DEFAULT_UPLOAD_TTL_MS;
        shouldDelete = nowMs - st.mtimeMs >= orphanCutoff;
      }
    }
    if (shouldDelete) {
      reclaimedBytes += await getDirectoryBytes(dirPath);
      deletedUploadCount += 1;
      if (!dryRun) {
        await rm(dirPath, { recursive: true, force: true }).catch(() => undefined);
      }
    }
  }

  return {
    ok: true,
    dryRun,
    deletedCasCount,
    deletedLocalRefCount,
    deletedUploadCount,
    reclaimedBytes
  };
}
