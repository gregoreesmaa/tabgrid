import { createHash, randomUUID } from 'node:crypto';
import { createReadStream, type Dirent } from 'node:fs';
import { mkdir, open, readdir, realpath, rename, stat, unlink } from 'node:fs/promises';
import type { IncomingMessage, ServerResponse } from 'node:http';
import path from 'node:path';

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

interface ByteRange {
  start: number;
  end: number;
}

/**
 * Parses a single HTTP Range header (`bytes=start-end`, `bytes=start-`, `bytes=-suffix`).
 * Returns `'none'` when no Range header is present, `'invalid'` when unsatisfiable.
 */
function parseRangeHeader(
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
