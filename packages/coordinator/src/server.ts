import { createHash, randomUUID, timingSafeEqual } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { readFile, stat } from 'node:fs/promises';
import http, { type IncomingMessage, type ServerResponse } from 'node:http';
import https from 'node:https';
import type { AddressInfo } from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  validateCachedAssetHashes,
  validateCapabilities,
  validateCheckpointSubmission,
  validateJobSpec,
  validateProgressUpdate,
  validateRunnerTelemetry,
  validateTaskFailure,
  validateTaskGoalTelemetry,
  validateTaskSubmission,
  validateTelemetryPullResponse,
  validateWorkerReloadRequest,
  type ClusterSnapshot,
  type GridEvent,
  type JobStatus,
  type TaskLiveLogsResponse,
  type TaskRecord,
  type WorkerLiveTelemetrySnapshot,
  type WorkerLogEntry,
  type WorkerRecord,
  type WorkerReloadResponse
} from '@tabgrid/protocol';
import {
  ASSET_CAP_TOKEN_PREFIX,
  AssetTokenService,
  AssetTokenValidationError,
  encryptEnvelopeSlice,
  isStrictLoopbackRequest,
  normalizeCapabilityAssetPath,
  type AssetTokenClaims
} from './asset_tokens.js';
import {
  AssetBadRequestError,
  AssetForbiddenError,
  AssetNotFoundError,
  CasAssetIndex,
  completeChunkedUpload,
  DEFAULT_MAX_CHUNK_PART_BYTES,
  DEFAULT_MAX_CHUNKED_UPLOAD_BYTES,
  deleteChunkedUpload,
  initChunkedUpload,
  isValidSha256Hex,
  isValidUploadId,
  listTaskArtifacts,
  MAX_ENCRYPTED_SLICE_BYTES,
  parseChunkPartNumber,
  parseRangeHeader,
  pruneAssets,
  readFileByteSlice,
  registerLocalAsset,
  resolveSafeAssetPath,
  resolveSafeTaskIdSegment,
  sanitizeArtifactName,
  serveStaticFile,
  storeContentAddressedAsset,
  storeTaskArtifact,
  uploadChunkPart,
  UploadPayloadTooLargeError,
  ZERO_CDN_CACHE_HEADERS,
  type CompleteChunkedUploadBody,
  type ServeStaticOptions
} from './assets.js';
import { SseBroker } from './sse.js';
import {
  ConflictError,
  NotFoundError,
  ValidationError,
  type DiagnosticEventInput,
  type GridStore
} from './store.js';

export interface CoordinatorTlsOptions {
  certPath?: string;
  keyPath?: string;
  cert?: string | Buffer;
  key?: string | Buffer;
  httpsPort?: number;
}

export interface CoordinatorServerOptions {
  store: GridStore;
  assetsDir?: string;
  /** Directory for storing task output artifacts (defaults to `<assetsDir>/artifacts` when `assetsDir` is set). */
  artifactsDir?: string;
  uiDistDir?: string;
  /** Optional CORS Access-Control-Allow-Origin value (default null = same-origin only). */
  corsOrigin?: string | null;
  /** Optional Bearer token protecting all /api/* routes except GET /api/health and GET /api/version. */
  authToken?: string;
  reaperIntervalMs?: number;
  /** Opt-in COOP/COEP headers for SharedArrayBuffer / cross-origin isolation. */
  crossOriginIsolation?: boolean;
  /** SSE keepalive ping interval in milliseconds (default 15000). */
  sseKeepaliveMs?: number;
  /** Maximum JSON request body size in bytes (default 16 MiB). */
  maxBodyBytes?: number;
  /** Maximum binary upload size in bytes for POST /api/assets (default 256 MiB). */
  maxAssetUploadBytes?: number;
  /** Maximum binary upload size in bytes for POST /api/tasks/:id/artifacts (default 128 MiB). */
  maxArtifactUploadBytes?: number;
  /** Maximum single part size in bytes for chunked multipart CAS uploads (default 32 MiB). */
  maxChunkPartBytes?: number;
  /** Maximum assembled total size in bytes for chunked multipart CAS uploads (default 32 GiB). */
  maxChunkedUploadBytes?: number;
  /** HMAC secret for scoped per-job asset capability tokens (defaults to TABGRID_ASSET_TOKEN_SECRET, TABGRID_ASSET_TOKEN_SECRET_FILE, or random 32 bytes). */
  assetTokenSecret?: string;
  /** Optional previous HMAC secret accepted during asset capability token rotation grace window. */
  assetTokenPreviousSecret?: string;
  /** Optional file path to load or atomically create persistent HMAC asset capability token secrets. */
  assetTokenSecretFile?: string;
  /** Maximum concurrent SSE clients (default 256). */
  sseMaxClients?: number;
  /** Maximum queued SSE writable bytes per client before disconnecting (default 2 MiB). */
  sseMaxBufferedBytes?: number;
  /** Trust X-Forwarded-Proto headers from a reverse proxy (default false). */
  trustProxy?: boolean;
  /** Optional TLS configuration to serve HTTPS alongside HTTP. */
  tls?: CoordinatorTlsOptions;
  /** Default timeout in ms for on-demand worker telemetry/log pull requests (default 5000). */
  telemetryPullTimeoutMs?: number;
}

export interface CoordinatorServer {
  readonly server: http.Server;
  readonly httpsServer?: https.Server;
  readonly broker: SseBroker;
  readonly url: string;
  readonly httpsUrl?: string;
  start(port?: number, host?: string): Promise<string>;
  stop(): Promise<void>;
}

const DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024;
const DEFAULT_MAX_ASSET_UPLOAD_BYTES = 256 * 1024 * 1024;
const DEFAULT_MAX_ARTIFACT_UPLOAD_BYTES = 128 * 1024 * 1024;
const DEFAULT_REAPER_INTERVAL_MS = 5_000;
const DEFAULT_TELEMETRY_PULL_TIMEOUT_MS = 5_000;
const MAX_SNAPSHOT_BLOB_BYTES = 4_096;
const ALLOWED_DIAGNOSTIC_SOURCES = new Set([
  'ui',
  'cli',
  'engine',
  'executor',
  'coordinator'
]);
const ALLOWED_DIAGNOSTIC_LEVELS = new Set(['info', 'warn', 'error']);
const MAX_DIAGNOSTIC_CATEGORY_LEN = 128;
const MAX_DIAGNOSTIC_MESSAGE_LEN = 4096;
const MAX_DIAGNOSTIC_STACK_LEN = 16384;
const MAX_DIAGNOSTIC_CONTEXT_LEN = 16384;
const MODULE_DIR = path.dirname(fileURLToPath(import.meta.url));
const JOIN_BUNDLE_CANDIDATES = [
  path.join(MODULE_DIR, 'join-bundle.mjs'),
  path.resolve(MODULE_DIR, '..', 'dist', 'join-bundle.mjs')
];
const SAFE_HOST_PATTERN = /^[A-Za-z0-9._:\-[\]]+$/;
const TERMINAL_JOB_STATUSES = new Set<JobStatus>(['completed', 'failed', 'cancelled']);
const DEFAULT_DRAIN_TIMEOUT_MS = 3_000;

function readPackageVersion(pkgPath: string, fallback: string): string {
  try {
    const raw = readFileSync(pkgPath, 'utf8');
    const parsed = JSON.parse(raw) as { version?: unknown };
    if (typeof parsed.version === 'string' && parsed.version.trim().length > 0) {
      return parsed.version.trim();
    }
  } catch {
    // Fall back when package.json is unavailable (e.g. bundled environments).
  }
  return fallback;
}

const COORDINATOR_VERSION = readPackageVersion(
  path.resolve(MODULE_DIR, '..', 'package.json'),
  '0.1.0'
);
const PROTOCOL_VERSION = readPackageVersion(
  path.resolve(MODULE_DIR, '..', '..', 'protocol', 'package.json'),
  COORDINATOR_VERSION
);
const FALLBACK_UI_BUILD_VERSION = `${COORDINATOR_VERSION}-no-ui`;
const FALLBACK_WORKER_BUNDLE_VERSION = `${COORDINATOR_VERSION}-no-bundle`;

let joinBundleCache: {
  path: string;
  mtimeMs: number;
  size: number;
  content: string;
  version: string;
} | null = null;

function sanitizeTaskForPublic(task: TaskRecord): TaskRecord {
  if (!('leaseToken' in task)) {
    return task;
  }
  const { leaseToken: _secret, ...rest } = task;
  return rest;
}

function sanitizeWorkerForPublic(worker: WorkerRecord): WorkerRecord {
  if (!('activeLeaseToken' in worker)) {
    return worker;
  }
  const { activeLeaseToken: _secret, ...rest } = worker;
  return rest;
}

function serializedByteLength(value: unknown): number {
  try {
    const serialized = JSON.stringify(value);
    return serialized === undefined ? 0 : Buffer.byteLength(serialized, 'utf8');
  } catch {
    return MAX_SNAPSHOT_BLOB_BYTES + 1;
  }
}

function isOversizedCasPointer(value: unknown): boolean {
  if (!isRecord(value)) {
    return false;
  }
  const casRef = value.__casRef;
  const sizeBytes = value.sizeBytes;
  return (
    typeof casRef === 'string' &&
    isValidSha256Hex(casRef) &&
    typeof sizeBytes === 'number' &&
    Number.isFinite(sizeBytes) &&
    sizeBytes >= 0 &&
    sizeBytes > MAX_SNAPSHOT_BLOB_BYTES
  );
}

function sanitizeRecentTaskForPublic(task: TaskRecord): TaskRecord {
  const base = sanitizeTaskForPublic(task);
  let next: TaskRecord | undefined;

  if (
    base.result !== undefined &&
    (isOversizedCasPointer(base.result) || serializedByteLength(base.result) > MAX_SNAPSHOT_BLOB_BYTES)
  ) {
    const { result: _omitted, ...rest } = next ?? base;
    next = rest;
  }

  if (serializedByteLength(base.payload) > MAX_SNAPSHOT_BLOB_BYTES) {
    next = { ...(next ?? base), payload: {} };
  }

  if (
    base.checkpoint !== undefined &&
    ((isRecord(base.checkpoint) && isOversizedCasPointer(base.checkpoint.state)) ||
      serializedByteLength(base.checkpoint) > MAX_SNAPSHOT_BLOB_BYTES)
  ) {
    const { checkpoint: _omittedCkpt, ...rest } = next ?? base;
    next = rest;
  }

  return next ?? base;
}

function sanitizeSnapshotForPublic(snapshot: ClusterSnapshot): ClusterSnapshot {
  return {
    ...snapshot,
    workers: snapshot.workers.map(sanitizeWorkerForPublic),
    recentTasks: snapshot.recentTasks.map(sanitizeRecentTaskForPublic)
  };
}

function sanitizeEventForPublic(event: GridEvent): GridEvent {
  if (event.type === 'worker.registered' || event.type === 'worker.updated') {
    return { ...event, data: sanitizeWorkerForPublic(event.data) };
  }
  if (event.type === 'snapshot') {
    return { ...event, data: sanitizeSnapshotForPublic(event.data) };
  }
  return event;
}

function extractRequestHostname(rawHost: string): string | null {
  const trimmed = rawHost.trim();
  if (trimmed.length === 0 || !SAFE_HOST_PATTERN.test(trimmed)) {
    return null;
  }
  const hasMultipleColons =
    trimmed.includes(':') && trimmed.indexOf(':') !== trimmed.lastIndexOf(':');
  const candidate =
    hasMultipleColons && !trimmed.startsWith('[') ? `[${trimmed}]` : trimmed;
  try {
    const parsed = new URL(`https://${candidate}`);
    if (!parsed.hostname || parsed.username !== '' || parsed.password !== '') {
      return null;
    }
    return parsed.hostname.includes(':') && !parsed.hostname.startsWith('[')
      ? `[${parsed.hostname}]`
      : parsed.hostname;
  } catch {
    return null;
  }
}

function isPrivateIpv4(host: string): boolean {
  const parts = host.split('.');
  if (parts.length !== 4) {
    return false;
  }
  const octets = parts.map((p) => (/^\d{1,3}$/.test(p) ? Number(p) : -1));
  if (octets.some((n) => n < 0 || n > 255)) {
    return false;
  }
  const [a, b] = octets;
  if (a === 127) return true;
  if (a === 169 && b === 254) return true;
  if (a === 10) return true;
  if (a === 192 && b === 168) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  if (a === 100 && b >= 64 && b <= 127) return true;
  return false;
}

function extractMappedIpv4(host: string): string | null {
  const dottedMatch = /^::ffff:(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})$/.exec(host);
  if (dottedMatch) {
    return dottedMatch[1]!;
  }
  const hexMatch = /^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(host);
  if (hexMatch) {
    const hi = parseInt(hexMatch[1]!, 16);
    const lo = parseInt(hexMatch[2]!, 16);
    return `${(hi >> 8) & 0xff}.${hi & 0xff}.${(lo >> 8) & 0xff}.${lo & 0xff}`;
  }
  return null;
}

/**
 * Returns true when `origin` is an `https://` URL pointing at localhost / `*.localhost`,
 * loopback (`127.0.0.0/8`, `::1`), link-local (`169.254.0.0/16`, `fe80::/10`),
 * mDNS / `.home.arpa`, IPv6 ULA (`fc00::/7`), RFC1918 / CGNAT private IP ranges,
 * or IPv4-mapped IPv6 (`::ffff:`) forms of those IPv4 ranges.
 */
export function isLocalHttpsOrigin(origin: string): boolean {
  let parsed: URL;
  try {
    parsed = new URL(origin);
  } catch {
    return false;
  }
  if (parsed.protocol !== 'https:') {
    return false;
  }
  const host = parsed.hostname
    .toLowerCase()
    .replace(/^\[|\]$/g, '')
    .replace(/\.+$/, '');
  if (host === 'localhost' || host.endsWith('.localhost') || host === '::1') {
    return true;
  }
  if (host.endsWith('.local') || host.endsWith('.home.arpa')) {
    return true;
  }
  if (host.includes(':')) {
    const mapped = extractMappedIpv4(host);
    if (mapped !== null) {
      return isPrivateIpv4(mapped);
    }
    const firstHextet = host.split(':')[0] ?? '';
    if (/^[0-9a-f]{1,4}$/.test(firstHextet)) {
      const value = parseInt(firstHextet, 16);
      if ((value >= 0xfe80 && value <= 0xfebf) || (value >= 0xfc00 && value <= 0xfdff)) {
        return true;
      }
    }
    return false;
  }
  return isPrivateIpv4(host);
}

function requestOrigin(
  req: IncomingMessage,
  trustProxy: boolean,
  fallbackOrigin = 'http://127.0.0.1:8765'
): string {
  const isEncrypted = (req.socket as { encrypted?: boolean } | undefined)?.encrypted === true;
  let proto: 'http' | 'https' = isEncrypted ? 'https' : 'http';
  if (!isEncrypted && trustProxy) {
    const forwardedProto = req.headers['x-forwarded-proto'];
    const rawProto = Array.isArray(forwardedProto)
      ? forwardedProto[0]
      : typeof forwardedProto === 'string'
        ? forwardedProto.split(',')[0]
        : undefined;
    const candidateProto = rawProto?.trim().toLowerCase();
    if (candidateProto === 'https' || candidateProto === 'http') {
      proto = candidateProto;
    }
  }

  const rawHost = typeof req.headers.host === 'string' ? req.headers.host.trim() : '';
  if (rawHost.length > 0 && SAFE_HOST_PATTERN.test(rawHost)) {
    try {
      const parsed = new URL(`${proto}://${rawHost}`);
      if (parsed.hostname && parsed.username === '' && parsed.password === '') {
        return parsed.origin;
      }
    } catch {
      // Malformed Host authority; fall back safely.
    }
  }
  return fallbackOrigin || 'http://127.0.0.1:8765';
}

function formatListenUrl(
  protocol: 'http' | 'https',
  addr: AddressInfo | string | null,
  fallbackHost: string,
  fallbackPort: number
): string {
  if (addr && typeof addr === 'object') {
    const rawHost = addr.address === '0.0.0.0' || addr.address === '::'
      ? '127.0.0.1'
      : addr.address;
    const host = rawHost.includes(':') && !rawHost.startsWith('[') ? `[${rawHost}]` : rawHost;
    return `${protocol}://${host}:${addr.port}`;
  }
  const host = fallbackHost.includes(':') && !fallbackHost.startsWith('[')
    ? `[${fallbackHost}]`
    : fallbackHost;
  return `${protocol}://${host}:${fallbackPort}`;
}

function closeNodeServer(
  srv: http.Server | https.Server,
  drainTimeoutMs = DEFAULT_DRAIN_TIMEOUT_MS
): Promise<void> {
  return new Promise((resolve, reject) => {
    if (!srv.listening) {
      resolve();
      return;
    }
    let settled = false;
    const drainTimer = setTimeout(() => {
      if (!settled && typeof srv.closeAllConnections === 'function') {
        srv.closeAllConnections();
      }
    }, drainTimeoutMs);
    drainTimer.unref();

    srv.close((err) => {
      settled = true;
      clearTimeout(drainTimer);
      if (err) {
        reject(err);
      } else {
        resolve();
      }
    });
    if (typeof srv.closeIdleConnections === 'function') {
      srv.closeIdleConnections();
    }
  });
}

async function readJoinBundle(): Promise<string | null> {
  for (const candidate of JOIN_BUNDLE_CANDIDATES) {
    try {
      const info = await stat(candidate);
      if (
        joinBundleCache &&
        joinBundleCache.path === candidate &&
        joinBundleCache.mtimeMs === info.mtimeMs &&
        joinBundleCache.size === info.size
      ) {
        return joinBundleCache.content;
      }
      const content = await readFile(candidate, 'utf8');
      const bundleHash = createHash('sha256').update(content).digest('hex').slice(0, 16);
      joinBundleCache = {
        path: candidate,
        mtimeMs: info.mtimeMs,
        size: info.size,
        content,
        version: `${COORDINATOR_VERSION}-${bundleHash}`
      };
      return content;
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | null)?.code;
      if (code === 'ENOENT') {
        continue;
      }
      throw err;
    }
  }
  joinBundleCache = null;
  return null;
}

function sendText(
  res: ServerResponse,
  statusCode: number,
  contentType: string,
  body: string,
  extraHeaders?: Record<string, string>,
  isHead = false
): void {
  res.statusCode = statusCode;
  res.setHeader('Content-Type', contentType);
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Cache-Control', 'no-cache');
  if (extraHeaders) {
    for (const [name, value] of Object.entries(extraHeaders)) {
      res.setHeader(name, value);
    }
  }
  res.setHeader('Content-Length', Buffer.byteLength(body));
  if (isHead) {
    res.end();
  } else {
    res.end(body);
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

class HttpError extends Error {
  constructor(
    readonly statusCode: number,
    message: string,
    readonly headers?: Record<string, string>
  ) {
    super(message);
    this.name = 'HttpError';
  }
}

const CSRF_SIMPLE_CONTENT_TYPES = new Set([
  'text/plain',
  'application/x-www-form-urlencoded',
  'multipart/form-data'
]);

function assertNotSimpleCsrfContentType(req: IncomingMessage): void {
  const rawContentType = req.headers['content-type'];
  const headerValue = Array.isArray(rawContentType)
    ? rawContentType[0]
    : rawContentType;
  if (typeof headerValue !== 'string' || headerValue.trim().length === 0) {
    return;
  }
  const mediaType = headerValue.split(';', 1)[0]!.trim().toLowerCase();
  if (CSRF_SIMPLE_CONTENT_TYPES.has(mediaType)) {
    throw new HttpError(
      415,
      `Unsupported Media Type: "${mediaType}" is not allowed; use application/json`
    );
  }
}

async function readJsonBody(
  req: IncomingMessage,
  maxBytes: number
): Promise<unknown> {
  assertNotSimpleCsrfContentType(req);
  const contentLengthHeader = req.headers['content-length'];
  if (contentLengthHeader !== undefined) {
    const rawLength = Array.isArray(contentLengthHeader)
      ? contentLengthHeader[0]
      : contentLengthHeader;
    if (typeof rawLength === 'string' && rawLength.trim().length > 0) {
      const declaredLength = Number(rawLength.trim());
      if (Number.isFinite(declaredLength) && declaredLength > maxBytes) {
        throw new HttpError(413, `Request body exceeds maximum size of ${maxBytes} bytes`);
      }
    }
  }

  const chunks: Buffer[] = [];
  let total = 0;

  for await (const chunk of req) {
    const buf = typeof chunk === 'string' ? Buffer.from(chunk) : chunk;
    total += buf.length;
    if (total > maxBytes) {
      throw new HttpError(413, `Request body exceeds maximum size of ${maxBytes} bytes`);
    }
    chunks.push(buf);
  }

  if (total === 0) {
    return {};
  }

  const raw = Buffer.concat(chunks).toString('utf8');
  try {
    return JSON.parse(raw) as unknown;
  } catch {
    throw new HttpError(400, 'Invalid JSON request body');
  }
}

function sendJson(
  res: ServerResponse,
  statusCode: number,
  body: unknown,
  extraHeaders?: Readonly<Record<string, string>>
): void {
  const payload = JSON.stringify(body);
  res.statusCode = statusCode;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
  res.setHeader('Pragma', 'no-cache');
  if (extraHeaders) {
    for (const [name, value] of Object.entries(extraHeaders)) {
      res.setHeader(name, value);
    }
  }
  res.setHeader('Content-Length', Buffer.byteLength(payload));
  res.end(payload);
}

function sendNoContent(res: ServerResponse): void {
  res.statusCode = 204;
  res.end();
}

function decodeSegment(raw: string): string {
  try {
    return decodeURIComponent(raw);
  } catch {
    throw new HttpError(400, 'Malformed URL path parameter');
  }
}

function applyBaseHeaders(
  res: ServerResponse,
  corsOrigin: string | null,
  crossOriginIsolation: boolean
): void {
  if (typeof corsOrigin === 'string' && corsOrigin.trim().length > 0) {
    res.setHeader('Access-Control-Allow-Origin', corsOrigin);
    res.setHeader(
      'Access-Control-Allow-Methods',
      'GET, POST, PUT, PATCH, DELETE, OPTIONS'
    );
    res.setHeader(
      'Access-Control-Allow-Headers',
      'Content-Type, Authorization, X-Requested-With, Range, X-TabGrid-Asset-Token, X-TabGrid-Envelope, X-Part-Sha256'
    );
    res.setHeader(
      'Access-Control-Expose-Headers',
      'Content-Length, Content-Range, ETag, Accept-Ranges, X-TabGrid-Encryption, X-TabGrid-Plaintext-Size, X-TabGrid-Plaintext-Range, X-TabGrid-Sha256'
    );
  }
  if (crossOriginIsolation) {
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
  }
}

/**
 * Compares a provided bearer/query token against the expected token in
 * constant time by hashing both values with SHA-256 first so the expected
 * token length is never leaked via timing.
 */
export function timingSafeTokenMatches(
  provided: string | undefined,
  expected: string | Buffer
): boolean {
  if (!provided) {
    return false;
  }
  const providedDigest = createHash('sha256').update(provided, 'utf8').digest();
  const expectedDigest =
    typeof expected === 'string'
      ? createHash('sha256').update(expected, 'utf8').digest()
      : createHash('sha256').update(expected).digest();
  return timingSafeEqual(providedDigest, expectedDigest);
}

function extractBearerToken(req: IncomingMessage): string | undefined {
  const header = req.headers.authorization;
  const raw = Array.isArray(header) ? header[0] : header;
  if (typeof raw !== 'string') {
    return undefined;
  }
  const match = /^Bearer\s+(.+)$/i.exec(raw.trim());
  if (!match) {
    return undefined;
  }
  const token = match[1]!.trim();
  return token.length > 0 ? token : undefined;
}

function extractCapabilityToken(
  req: IncomingMessage
): { present: false } | { present: true; token: string } {
  const headerTokenRaw = req.headers['x-tabgrid-asset-token'];
  if (headerTokenRaw !== undefined) {
    const val = Array.isArray(headerTokenRaw) ? headerTokenRaw[0] : headerTokenRaw;
    return { present: true, token: typeof val === 'string' ? val.trim() : '' };
  }
  const bearer = extractBearerToken(req);
  if (bearer && bearer.startsWith(ASSET_CAP_TOKEN_PREFIX)) {
    return { present: true, token: bearer };
  }
  return { present: false };
}

function isAssetApiPath(rawPathname: string, pathname: string): boolean {
  return (
    pathname === '/api/assets' ||
    pathname.startsWith('/api/assets/') ||
    rawPathname === '/api/assets' ||
    rawPathname.startsWith('/api/assets/')
  );
}

function applyZeroCdnHeaders(res: ServerResponse): void {
  for (const [name, value] of Object.entries(ZERO_CDN_CACHE_HEADERS)) {
    res.setHeader(name, value);
  }
}

function isCapabilityRouteAllowed(
  method: string,
  rawPathname: string,
  pathname: string,
  claims: AssetTokenClaims
): boolean {
  if (rawPathname.includes('..') || pathname.includes('..')) {
    return false;
  }

  // 1) Read CAS asset: GET/HEAD /api/assets/cas/<sha>
  const casMatch = /^\/api\/assets\/cas\/(.+)$/.exec(rawPathname);
  if (casMatch && (method === 'GET' || method === 'HEAD')) {
    let sha: string;
    try {
      sha = decodeURIComponent(casMatch[1]!);
    } catch {
      return false;
    }
    if (!isValidSha256Hex(sha)) {
      return false;
    }
    return Array.isArray(claims.readSha256s) && claims.readSha256s.includes(sha);
  }

  // 2) Read static asset path: GET/HEAD /assets/<relPath>
  if (rawPathname.startsWith('/assets/') && (method === 'GET' || method === 'HEAD')) {
    let decodedRel: string;
    try {
      decodedRel = decodeURIComponent(rawPathname.slice('/assets/'.length));
    } catch {
      return false;
    }
    const norm = normalizeCapabilityAssetPath(decodedRel);
    if (!norm.ok) {
      return false;
    }
    return Array.isArray(claims.readPaths) && claims.readPaths.includes(norm.path);
  }

  // 3) Upload endpoints (require allowUpload === true)
  if (claims.allowUpload === true) {
    if (method === 'POST' && pathname === '/api/assets' && rawPathname === '/api/assets') {
      return true;
    }
    if (
      method === 'POST' &&
      pathname === '/api/assets/upload/init' &&
      rawPathname === '/api/assets/upload/init'
    ) {
      return true;
    }
    if (
      method === 'PUT' &&
      /^\/api\/assets\/upload\/[^/]+\/[^/]+$/.test(pathname) &&
      pathname === rawPathname
    ) {
      return true;
    }
    if (
      method === 'POST' &&
      /^\/api\/assets\/upload\/[^/]+\/complete$/.test(pathname) &&
      pathname === rawPathname
    ) {
      return true;
    }
    if (
      method === 'DELETE' &&
      /^\/api\/assets\/upload\/[^/]+$/.test(pathname) &&
      pathname === rawPathname &&
      pathname !== '/api/assets/upload/init'
    ) {
      return true;
    }
  }

  return false;
}

function getAllowedMethodsForApiPath(pathname: string): string[] | null {
  if (/^\/api\/scheduler\/plan$/.test(pathname)) {
    return ['POST'];
  }
  if (/^\/api\/scheduler\/stats$/.test(pathname)) {
    return ['GET'];
  }
  if (
    pathname === '/api/health' ||
    pathname === '/api/version' ||
    pathname === '/api/snapshot' ||
    pathname === '/api/metrics' ||
    pathname === '/api/events' ||
    pathname === '/api/workers'
  ) {
    return ['GET'];
  }
  if (pathname === '/api/diagnostics' || pathname === '/api/jobs') {
    return ['GET', 'POST'];
  }
  if (
    pathname === '/api/assets' ||
    pathname === '/api/assets/tokens' ||
    pathname === '/api/assets/register-local' ||
    pathname === '/api/assets/prune' ||
    pathname === '/api/assets/upload/init'
  ) {
    return ['POST'];
  }
  if (/^\/api\/assets\/upload\/[^/]+\/complete$/.test(pathname)) {
    return ['POST'];
  }
  if (/^\/api\/assets\/upload\/[^/]+\/[^/]+$/.test(pathname)) {
    return ['PUT'];
  }
  if (/^\/api\/assets\/upload\/[^/]+$/.test(pathname)) {
    return ['DELETE'];
  }
  if (/^\/api\/assets\/cas\/[^/]+$/.test(pathname)) {
    return ['GET', 'HEAD'];
  }
  if (
    pathname === '/api/workers/register' ||
    pathname === '/api/workers/reload' ||
    pathname === '/api/workers/prune' ||
    pathname === '/api/jobs/prune'
  ) {
    return ['POST'];
  }
  if (/^\/api\/workers\/[^/]+\/telemetry$/.test(pathname)) {
    return ['GET'];
  }
  if (/^\/api\/workers\/[^/]+\/telemetry\/live$/.test(pathname)) {
    return ['GET', 'POST'];
  }
  if (/^\/api\/workers\/[^/]+\/(heartbeat|offline|claim|drain)$/.test(pathname)) {
    return ['POST'];
  }
  if (/^\/api\/workers\/[^/]+$/.test(pathname)) {
    return ['DELETE'];
  }
  if (/^\/api\/tasks\/[^/]+\/logs\/live$/.test(pathname)) {
    return ['GET'];
  }
  if (/^\/api\/tasks\/[^/]+\/artifacts$/.test(pathname)) {
    return ['GET', 'POST'];
  }
  if (/^\/api\/tasks\/[^/]+\/artifacts\/[^/]+$/.test(pathname)) {
    return ['GET', 'HEAD'];
  }
  if (/^\/api\/tasks\/[^/]+\/(complete|fail|checkpoint|cancel|retry)$/.test(pathname)) {
    return ['POST'];
  }
  if (/^\/api\/jobs\/[^/]+\/results$/.test(pathname)) {
    return ['GET'];
  }
  if (/^\/api\/jobs\/[^/]+\/cancel$/.test(pathname)) {
    return ['POST'];
  }
  if (/^\/api\/jobs\/[^/]+$/.test(pathname)) {
    return ['GET', 'DELETE'];
  }
  return null;
}

function parseOptionalNumber(
  searchParams: URLSearchParams,
  name: string
): number | undefined {
  const raw = searchParams.get(name);
  if (raw === null || raw.trim() === '') {
    return undefined;
  }
  const num = Number(raw);
  if (!Number.isFinite(num)) {
    throw new HttpError(400, `Query parameter "${name}" must be a finite number`);
  }
  return num;
}

function validateDiagnosticInput(body: unknown): DiagnosticEventInput {
  if (!isRecord(body)) {
    throw new HttpError(400, 'Request body must be an object');
  }

  if (typeof body.source !== 'string' || body.source.trim().length === 0) {
    throw new HttpError(400, 'Diagnostic field "source" must be a non-empty string');
  }
  const source = body.source.trim().toLowerCase();
  if (!ALLOWED_DIAGNOSTIC_SOURCES.has(source)) {
    throw new HttpError(
      400,
      `Diagnostic field "source" must be one of: ${Array.from(ALLOWED_DIAGNOSTIC_SOURCES).join(', ')}`
    );
  }

  if (typeof body.level !== 'string' || body.level.trim().length === 0) {
    throw new HttpError(400, 'Diagnostic field "level" must be a non-empty string');
  }
  const level = body.level.trim().toLowerCase();
  if (!ALLOWED_DIAGNOSTIC_LEVELS.has(level)) {
    throw new HttpError(
      400,
      `Diagnostic field "level" must be one of: ${Array.from(ALLOWED_DIAGNOSTIC_LEVELS).join(', ')}`
    );
  }

  if (typeof body.category !== 'string' || body.category.trim().length === 0) {
    throw new HttpError(400, 'Diagnostic field "category" must be a non-empty string');
  }
  const category = body.category.trim();
  if (category.length > MAX_DIAGNOSTIC_CATEGORY_LEN) {
    throw new HttpError(
      400,
      `Diagnostic field "category" must be <= ${MAX_DIAGNOSTIC_CATEGORY_LEN} characters`
    );
  }

  if (typeof body.message !== 'string' || body.message.trim().length === 0) {
    throw new HttpError(400, 'Diagnostic field "message" must be a non-empty string');
  }
  const message = body.message.trim();
  if (message.length > MAX_DIAGNOSTIC_MESSAGE_LEN) {
    throw new HttpError(
      400,
      `Diagnostic field "message" must be <= ${MAX_DIAGNOSTIC_MESSAGE_LEN} characters`
    );
  }

  const optionalString = (field: string): string | undefined => {
    const value = body[field];
    if (value === undefined || value === null) {
      return undefined;
    }
    if (typeof value !== 'string') {
      throw new HttpError(400, `Diagnostic field "${field}" must be a string`);
    }
    return value.length > 0 ? value : undefined;
  };

  const stack = optionalString('stack');
  if (stack !== undefined && stack.length > MAX_DIAGNOSTIC_STACK_LEN) {
    throw new HttpError(
      400,
      `Diagnostic field "stack" must be <= ${MAX_DIAGNOSTIC_STACK_LEN} characters`
    );
  }
  const workerId = optionalString('workerId')?.trim() || undefined;
  const taskId = optionalString('taskId')?.trim() || undefined;
  const jobId = optionalString('jobId')?.trim() || undefined;

  let context: Record<string, unknown> | undefined;
  if (body.context !== undefined && body.context !== null) {
    if (!isRecord(body.context)) {
      throw new HttpError(400, 'Diagnostic field "context" must be an object');
    }
    let serializedContext: string;
    try {
      serializedContext = JSON.stringify(body.context);
    } catch {
      throw new HttpError(400, 'Diagnostic field "context" must be JSON-serializable');
    }
    if (serializedContext.length > MAX_DIAGNOSTIC_CONTEXT_LEN) {
      throw new HttpError(
        400,
        `Diagnostic field "context" serialized length must be <= ${MAX_DIAGNOSTIC_CONTEXT_LEN} characters`
      );
    }
    context = body.context;
  }

  let timestamp: number | undefined;
  if (body.timestamp !== undefined && body.timestamp !== null) {
    if (
      typeof body.timestamp !== 'number' ||
      !Number.isFinite(body.timestamp) ||
      body.timestamp < 0
    ) {
      throw new HttpError(
        400,
        'Diagnostic field "timestamp" must be a non-negative finite number'
      );
    }
    timestamp = Math.floor(body.timestamp);
  }

  return {
    source,
    level,
    category,
    message,
    ...(stack !== undefined ? { stack } : {}),
    ...(workerId !== undefined ? { workerId } : {}),
    ...(taskId !== undefined ? { taskId } : {}),
    ...(jobId !== undefined ? { jobId } : {}),
    ...(context !== undefined ? { context } : {}),
    ...(timestamp !== undefined ? { timestamp } : {})
  };
}

function recordHttp5xxDiagnostic(
  store: GridStore,
  req: IncomingMessage,
  statusCode: number,
  message: string,
  stack?: string
): void {
  try {
    const rawUrl = req.url ?? '/';
    const sanitizedUrl = rawUrl.replace(/([?&]token=)[^&]*/gi, '$1[REDACTED]');
    store.recordDiagnostic({
      source: 'coordinator',
      level: 'error',
      category: 'http_5xx',
      message,
      ...(stack !== undefined ? { stack } : {}),
      context: {
        statusCode,
        method: req.method ?? 'GET',
        url: sanitizedUrl
      }
    });
  } catch {
    // Never let diagnostic logging mask the HTTP error response.
  }
}

function extractCompletedTaskLogs(task: TaskRecord): {
  stdoutTail: string;
  stderrTail: string;
  logs: WorkerLogEntry[];
  metrics?: Record<string, number>;
} {
  const resultObj = isRecord(task.result) ? task.result : undefined;
  const stdoutTail =
    typeof resultObj?.stdoutTail === 'string' ? resultObj.stdoutTail : '';
  const stderrTail =
    typeof resultObj?.stderrTail === 'string' ? resultObj.stderrTail : '';

  const rawMetrics = isRecord(resultObj?.lastMetrics)
    ? resultObj.lastMetrics
    : isRecord(resultObj?.metrics)
      ? resultObj.metrics
      : task.goal?.metrics;
  let metrics: Record<string, number> | undefined;
  if (rawMetrics) {
    const out: Record<string, number> = {};
    for (const [k, v] of Object.entries(rawMetrics)) {
      if (typeof v === 'number' && Number.isFinite(v)) {
        out[k] = v;
      }
    }
    if (Object.keys(out).length > 0) {
      metrics = out;
    }
  }

  const ts = task.finishedAt ?? task.updatedAt;
  const logs: WorkerLogEntry[] = [];
  if (stdoutTail) {
    for (const line of stdoutTail.split(/\r?\n/)) {
      if (line.length > 0) {
        logs.push({ ts, stream: 'stdout', level: 'info', line, taskId: task.id });
      }
    }
  }
  if (stderrTail) {
    for (const line of stderrTail.split(/\r?\n/)) {
      if (line.length > 0) {
        logs.push({ ts, stream: 'stderr', level: 'info', line, taskId: task.id });
      }
    }
  }
  if (logs.length === 0 && task.progressMessage) {
    logs.push({
      ts,
      stream: 'progress',
      level: 'info',
      line: task.progressMessage,
      taskId: task.id
    });
  }
  if (task.error) {
    logs.push({
      ts,
      stream: 'system',
      level: 'error',
      line: task.error,
      taskId: task.id
    });
  }

  return {
    stdoutTail,
    stderrTail,
    logs,
    ...(metrics !== undefined ? { metrics } : {})
  };
}

/**
 * Creates the TabGrid HTTP/SSE coordinator server with REST API, static asset
 * serving, and optional SPA UI hosting.
 */
export function createCoordinatorServer(
  opts: CoordinatorServerOptions
): CoordinatorServer {
  const {
    store,
    assetsDir,
    artifactsDir,
    uiDistDir,
    corsOrigin = null,
    authToken,
    reaperIntervalMs = DEFAULT_REAPER_INTERVAL_MS,
    crossOriginIsolation = false,
    sseKeepaliveMs = 15_000,
    maxBodyBytes = DEFAULT_MAX_BODY_BYTES,
    maxAssetUploadBytes = DEFAULT_MAX_ASSET_UPLOAD_BYTES,
    maxArtifactUploadBytes = DEFAULT_MAX_ARTIFACT_UPLOAD_BYTES,
    maxChunkPartBytes = DEFAULT_MAX_CHUNK_PART_BYTES,
    maxChunkedUploadBytes = DEFAULT_MAX_CHUNKED_UPLOAD_BYTES,
    assetTokenSecret,
    assetTokenPreviousSecret,
    assetTokenSecretFile,
    sseMaxClients,
    sseMaxBufferedBytes,
    trustProxy = false,
    tls,
    telemetryPullTimeoutMs = DEFAULT_TELEMETRY_PULL_TIMEOUT_MS
  } = opts;
  const effectiveArtifactsDir =
    artifactsDir ?? (assetsDir ? path.join(assetsDir, 'artifacts') : undefined);
  const assetTokens = new AssetTokenService({
    secret: assetTokenSecret,
    previousSecret: assetTokenPreviousSecret,
    secretFilePath: assetTokenSecretFile
  });
  const casIndex = assetsDir ? new CasAssetIndex(assetsDir) : undefined;
  const ASSET_GC_INTERVAL_MS = 60_000;
  const DB_MAINTENANCE_INTERVAL_MS = 10 * 60_000;
  let lastAssetGcAt = 0;
  let lastDbMaintenanceAt = 0;
  let assetGcRunning = false;

  const expectedAuthTokenBuf =
    typeof authToken === 'string' && authToken.trim().length > 0
      ? Buffer.from(authToken.trim(), 'utf8')
      : undefined;

  const broker = new SseBroker({
    keepaliveIntervalMs: sseKeepaliveMs,
    ...(sseMaxClients !== undefined ? { maxClients: sseMaxClients } : {}),
    ...(sseMaxBufferedBytes !== undefined ? { maxBufferedBytes: sseMaxBufferedBytes } : {})
  });
  const startedAt = Date.now();
  const fallbackBuildVersion = `${COORDINATOR_VERSION}-nobuild-${startedAt}`;
  let buildVersionCache: {
    path: string;
    mtimeMs: number;
    size: number;
    version: string;
  } | null = null;
  let currentUrl = '';
  let currentHttpsUrl = '';
  let currentHttpsPort: number | undefined;
  let httpsServer: https.Server | undefined;
  let reaperTimer: NodeJS.Timeout | undefined;
  let starting = false;
  let stopping = false;
  let stopGeneration = 0;

  interface PendingTelemetryPull {
    workerId: string;
    resolve: (snapshot: WorkerLiveTelemetrySnapshot) => void;
    reject: (err: Error) => void;
    timer: ReturnType<typeof setTimeout>;
  }
  const pendingTelemetryPulls = new Map<string, PendingTelemetryPull>();

  const clearPendingTelemetryPulls = (reason: string): void => {
    for (const [requestId, pending] of pendingTelemetryPulls.entries()) {
      clearTimeout(pending.timer);
      pendingTelemetryPulls.delete(requestId);
      pending.reject(new HttpError(503, reason));
    }
  };

  const getUiAndLegacyBuildVersion = async (): Promise<{
    buildVersion: string;
    uiBuildVersion: string;
  }> => {
    if (!uiDistDir) {
      return {
        buildVersion: fallbackBuildVersion,
        uiBuildVersion: FALLBACK_UI_BUILD_VERSION
      };
    }
    const indexPath = path.join(uiDistDir, 'index.html');
    try {
      const info = await stat(indexPath);
      if (!info.isFile()) {
        buildVersionCache = null;
        return {
          buildVersion: fallbackBuildVersion,
          uiBuildVersion: FALLBACK_UI_BUILD_VERSION
        };
      }
      if (
        buildVersionCache &&
        buildVersionCache.path === indexPath &&
        buildVersionCache.mtimeMs === info.mtimeMs &&
        buildVersionCache.size === info.size
      ) {
        return {
          buildVersion: buildVersionCache.version,
          uiBuildVersion: buildVersionCache.version
        };
      }
      const content = await readFile(indexPath);
      const hash = createHash('sha256').update(content).digest('hex').slice(0, 16);
      const version = `${COORDINATOR_VERSION}-${hash}`;
      buildVersionCache = {
        path: indexPath,
        mtimeMs: info.mtimeMs,
        size: info.size,
        version
      };
      return {
        buildVersion: version,
        uiBuildVersion: version
      };
    } catch {
      buildVersionCache = null;
      return {
        buildVersion: fallbackBuildVersion,
        uiBuildVersion: FALLBACK_UI_BUILD_VERSION
      };
    }
  };

  const getWorkerBundleVersion = async (): Promise<string> => {
    try {
      const content = await readJoinBundle();
      if (content !== null && joinBundleCache) {
        return joinBundleCache.version;
      }
    } catch {
      // Fall back stably if bundle cannot be read.
    }
    return FALLBACK_WORKER_BUNDLE_VERSION;
  };

  const getBuildVersions = async (): Promise<{
    buildVersion: string;
    uiBuildVersion: string;
    workerBundleVersion: string;
  }> => {
    const [uiVersions, workerBundleVersion] = await Promise.all([
      getUiAndLegacyBuildVersion(),
      getWorkerBundleVersion()
    ]);
    return {
      buildVersion: uiVersions.buildVersion,
      uiBuildVersion: uiVersions.uiBuildVersion,
      workerBundleVersion
    };
  };

  const requestHttpsUrl = (req: IncomingMessage): string | undefined => {
    if (!httpsServer || currentHttpsPort === undefined) {
      return undefined;
    }
    const rawHost = typeof req.headers.host === 'string' ? req.headers.host : '';
    const hostname = extractRequestHostname(rawHost);
    if (!hostname) {
      return currentHttpsUrl || undefined;
    }
    return `https://${hostname}:${currentHttpsPort}`;
  };

  const emit = (event: GridEvent): void => {
    broker.broadcast(sanitizeEventForPublic(event));
  };

  const pullWorkerLiveTelemetry = (
    workerId: string,
    pullOpts?: { taskId?: string; timeoutMs?: number }
  ): Promise<WorkerLiveTelemetrySnapshot> => {
    const worker = store.getWorker(workerId);
    if (!worker) {
      return Promise.reject(new HttpError(404, `Worker "${workerId}" not found`));
    }
    if (worker.status === 'offline') {
      return Promise.reject(new HttpError(409, `Worker "${workerId}" is offline`));
    }

    const rawTimeout = pullOpts?.timeoutMs ?? telemetryPullTimeoutMs;
    const timeoutMs = Number.isFinite(rawTimeout)
      ? Math.max(100, Math.min(30_000, Math.floor(rawTimeout)))
      : DEFAULT_TELEMETRY_PULL_TIMEOUT_MS;

    const requestId = randomUUID();
    const requestedAt = Date.now();

    return new Promise<WorkerLiveTelemetrySnapshot>((resolve, reject) => {
      const timer = setTimeout(() => {
        pendingTelemetryPulls.delete(requestId);
        reject(
          new HttpError(
            504,
            `Timed out waiting for live telemetry from worker "${workerId}"`
          )
        );
      }, timeoutMs);
      timer.unref?.();

      pendingTelemetryPulls.set(requestId, {
        workerId,
        resolve,
        reject,
        timer
      });

      emit({
        type: 'worker.telemetry_pull_req',
        timestamp: requestedAt,
        data: {
          requestId,
          workerId,
          ...(pullOpts?.taskId ? { taskId: pullOpts.taskId } : {}),
          requestedAt
        }
      });
    });
  };

  const handleRequest = async (
    req: IncomingMessage,
    res: ServerResponse
  ): Promise<void> => {
    applyBaseHeaders(res, corsOrigin, crossOriginIsolation);

    const method = (req.method ?? 'GET').toUpperCase();
    const rawUrl = req.url ?? '/';
    const safeRawUrl = rawUrl.startsWith('//') ? '/' + rawUrl.replace(/^\/+/, '') : rawUrl;
    const qIdx = safeRawUrl.indexOf('?');
    const rawPathname = qIdx === -1 ? safeRawUrl : safeRawUrl.slice(0, qIdx);
    let parsedUrl: URL;
    try {
      parsedUrl = new URL(safeRawUrl, 'http://localhost');
    } catch {
      if (method === 'OPTIONS') {
        sendNoContent(res);
        return;
      }
      throw new HttpError(400, 'Malformed request URL');
    }
    const pathname = parsedUrl.pathname;

    if (
      pathname.startsWith('/api/') ||
      pathname === '/join.mjs' ||
      pathname === '/join.sh' ||
      pathname === '/join.ps1'
    ) {
      res.setHeader('X-Frame-Options', 'DENY');
      res.setHeader('X-Content-Type-Options', 'nosniff');
    }

    if (method === 'OPTIONS') {
      sendNoContent(res);
      return;
    }

    const isAssetApi = isAssetApiPath(rawPathname, pathname);
    if (isAssetApi) {
      applyZeroCdnHeaders(res);
    }

    // ------------------------------------------------------------------
    // Scoped Per-Job Capability Token Authentication & Enforcement
    // ------------------------------------------------------------------
    const capProbe = extractCapabilityToken(req);
    let capClaims: AssetTokenClaims | undefined;
    if (capProbe.present) {
      const verified = assetTokens.verify(capProbe.token);
      if (!verified.ok) {
        throw new HttpError(
          401,
          `Invalid capability token: ${verified.error}`,
          isAssetApi
            ? { 'WWW-Authenticate': 'Bearer', ...ZERO_CDN_CACHE_HEADERS }
            : { 'WWW-Authenticate': 'Bearer' }
        );
      }
      capClaims = verified.claims;
      if (!isCapabilityRouteAllowed(method, rawPathname, pathname, capClaims)) {
        throw new HttpError(
          403,
          'Forbidden: capability token does not permit this route or resource',
          isAssetApi ? { ...ZERO_CDN_CACHE_HEADERS } : undefined
        );
      }
    }

    // ------------------------------------------------------------------
    // API Routes
    // ------------------------------------------------------------------
    if (
      !capClaims &&
      expectedAuthTokenBuf &&
      (pathname.startsWith('/api/') || rawPathname.startsWith('/api/'))
    ) {
      const isPublicApiRoute =
        method === 'GET' &&
        (pathname === '/api/health' || pathname === '/api/version') &&
        (rawPathname === '/api/health' || rawPathname === '/api/version');
      if (!isPublicApiRoute) {
        const bearerToken = extractBearerToken(req);
        const allowQueryToken =
          (pathname === '/api/events' && method === 'GET') ||
          (method === 'POST' && /^\/api\/workers\/[^/]+\/offline$/.test(pathname));
        const queryToken = allowQueryToken
          ? (parsedUrl.searchParams.get('token')?.trim() || undefined)
          : undefined;
        const authorized =
          timingSafeTokenMatches(bearerToken, expectedAuthTokenBuf) ||
          timingSafeTokenMatches(queryToken, expectedAuthTokenBuf);
        if (!authorized) {
          throw new HttpError(401, 'Unauthorized', { 'WWW-Authenticate': 'Bearer' });
        }
      }
    }

    if (pathname === '/api/health' && method === 'GET') {
      const now = Date.now();
      const httpsUrl = requestHttpsUrl(req);
      const { buildVersion, uiBuildVersion, workerBundleVersion } = await getBuildVersions();
      sendJson(res, 200, {
        ok: true,
        buildVersion,
        uiBuildVersion,
        workerBundleVersion,
        uptimeMs: now - startedAt,
        now,
        ...(httpsUrl ? { httpsUrl } : {})
      });
      return;
    }

    if (pathname === '/api/version' && method === 'GET') {
      const { buildVersion, uiBuildVersion, workerBundleVersion } = await getBuildVersions();
      sendJson(res, 200, {
        version: COORDINATOR_VERSION,
        buildVersion,
        uiBuildVersion,
        workerBundleVersion,
        protocolVersion: PROTOCOL_VERSION,
        nodeVersion: process.version
      });
      return;
    }

    if (pathname === '/api/snapshot' && method === 'GET') {
      const httpsUrl = requestHttpsUrl(req);
      const { buildVersion, uiBuildVersion, workerBundleVersion } = await getBuildVersions();
      sendJson(res, 200, {
        ...sanitizeSnapshotForPublic(store.getSnapshot()),
        buildVersion,
        uiBuildVersion,
        workerBundleVersion,
        ...(httpsUrl ? { httpsUrl } : {})
      });
      return;
    }

    if (pathname === '/api/metrics' && method === 'GET') {
      const since = parseOptionalNumber(parsedUrl.searchParams, 'since');
      const until = parseOptionalNumber(parsedUrl.searchParams, 'until');
      const bucketMs = parseOptionalNumber(parsedUrl.searchParams, 'bucketMs');
      const limit = parseOptionalNumber(parsedUrl.searchParams, 'limit');

      if (bucketMs !== undefined && bucketMs <= 0) {
        throw new HttpError(400, 'Query parameter "bucketMs" must be greater than 0');
      }
      if (limit !== undefined && limit < 0) {
        throw new HttpError(400, 'Query parameter "limit" must be non-negative');
      }

      const rawWorkerId = parsedUrl.searchParams.get('workerId');
      const workerId =
        rawWorkerId !== null && rawWorkerId.trim() !== ''
          ? rawWorkerId.trim()
          : undefined;
      const rawJobId = parsedUrl.searchParams.get('jobId');
      const jobId =
        rawJobId !== null && rawJobId.trim() !== ''
          ? rawJobId.trim()
          : undefined;

      sendJson(
        res,
        200,
        store.getMetrics({
          ...(since !== undefined ? { since } : {}),
          ...(until !== undefined ? { until } : {}),
          ...(workerId !== undefined ? { workerId } : {}),
          ...(jobId !== undefined ? { jobId } : {}),
          ...(bucketMs !== undefined ? { bucketMs } : {}),
          ...(limit !== undefined ? { limit } : {})
        })
      );
      return;
    }

    if (pathname === '/api/diagnostics' && method === 'POST') {
      const body = await readJsonBody(req, maxBodyBytes);
      const input = validateDiagnosticInput(body);
      const event = store.recordDiagnostic(input);
      sendJson(res, 201, { ok: true, event });
      return;
    }

    if (pathname === '/api/diagnostics' && method === 'GET') {
      const since = parseOptionalNumber(parsedUrl.searchParams, 'since');
      const limit = parseOptionalNumber(parsedUrl.searchParams, 'limit');
      if (limit !== undefined && limit < 0) {
        throw new HttpError(400, 'Query parameter "limit" must be non-negative');
      }

      const rawSource = parsedUrl.searchParams.get('source');
      const source =
        rawSource !== null && rawSource.trim() !== ''
          ? rawSource.trim().toLowerCase()
          : undefined;
      const rawLevel = parsedUrl.searchParams.get('level');
      const level =
        rawLevel !== null && rawLevel.trim() !== ''
          ? rawLevel.trim().toLowerCase()
          : undefined;
      const rawCategory = parsedUrl.searchParams.get('category');
      const category =
        rawCategory !== null && rawCategory.trim() !== ''
          ? rawCategory.trim()
          : undefined;
      const rawWorkerId = parsedUrl.searchParams.get('workerId');
      const workerId =
        rawWorkerId !== null && rawWorkerId.trim() !== ''
          ? rawWorkerId.trim()
          : undefined;

      const events = store.listDiagnostics({
        ...(source !== undefined ? { source } : {}),
        ...(level !== undefined ? { level } : {}),
        ...(category !== undefined ? { category } : {}),
        ...(workerId !== undefined ? { workerId } : {}),
        ...(since !== undefined ? { since } : {}),
        ...(limit !== undefined ? { limit } : {})
      });
      sendJson(res, 200, { events });
      return;
    }

    if (pathname === '/api/events' && method === 'GET') {
      if (broker.clientCount >= broker.maxClientCount || !broker.canAcceptClient()) {
        throw new HttpError(503, 'Too many SSE clients');
      }
      const httpsUrl = requestHttpsUrl(req);
      const { buildVersion, uiBuildVersion, workerBundleVersion } = await getBuildVersions();
      const snapshot: ClusterSnapshot = {
        ...sanitizeSnapshotForPublic(store.getSnapshot()),
        buildVersion,
        uiBuildVersion,
        workerBundleVersion,
        ...(httpsUrl ? { httpsUrl } : {})
      };
      const added = broker.addClient(res, snapshot);
      if (!added && !res.headersSent && !res.writableEnded && !res.destroyed) {
        throw new HttpError(503, 'Too many SSE clients');
      }
      return;
    }

    if (pathname === '/api/workers/reload' && method === 'POST') {
      const body = await readJsonBody(req, maxBodyBytes);
      const reloadRes = validateWorkerReloadRequest(body);
      if (!reloadRes.ok) {
        throw new HttpError(400, reloadRes.error);
      }
      const { workerId, reason, whenIdle, mode } = reloadRes.value;
      const { buildVersion, uiBuildVersion, workerBundleVersion } = await getBuildVersions();
      const now = Date.now();
      const reloadEventData = {
        ...(workerId ? { workerId } : {}),
        ...(reason ? { reason } : {}),
        buildVersion,
        uiBuildVersion,
        workerBundleVersion,
        ...(whenIdle !== undefined ? { whenIdle } : {}),
        ...(mode !== undefined ? { mode } : {})
      };
      emit({
        type: 'worker.reload',
        timestamp: now,
        data: reloadEventData as Extract<GridEvent, { type: 'worker.reload' }>['data']
      });
      const response: WorkerReloadResponse & {
        whenIdle?: boolean;
        mode?: 'soft' | 'hard';
      } = {
        ok: true,
        ...(workerId ? { workerId } : {}),
        ...(reason ? { reason } : {}),
        buildVersion,
        uiBuildVersion,
        workerBundleVersion,
        ...(whenIdle !== undefined ? { whenIdle } : {}),
        ...(mode !== undefined ? { mode } : {}),
        deliveredAt: now
      };
      sendJson(res, 200, response);
      return;
    }

    if (pathname === '/api/workers' && method === 'GET') {
      sendJson(res, 200, { workers: store.listWorkers().map(sanitizeWorkerForPublic) });
      return;
    }

    if (pathname === '/api/workers/prune' && method === 'POST') {
      const body = await readJsonBody(req, maxBodyBytes);
      if (!isRecord(body)) {
        throw new HttpError(400, 'Request body must be an object');
      }

      let olderThanMs: number | undefined;
      if (body.olderThanMs !== undefined && body.olderThanMs !== null) {
        if (
          typeof body.olderThanMs !== 'number' ||
          !Number.isFinite(body.olderThanMs) ||
          body.olderThanMs < 0
        ) {
          throw new HttpError(400, 'Field "olderThanMs" must be a non-negative finite number');
        }
        olderThanMs = body.olderThanMs;
      }

      const pruned = store.pruneOfflineWorkers({
        ...(olderThanMs !== undefined ? { olderThanMs } : {})
      });
      sendJson(res, 200, {
        ok: true,
        deletedCount: pruned.deletedCount,
        deletedWorkerIds: pruned.deletedWorkerIds
      });
      return;
    }

    const workerDeleteMatch = /^\/api\/workers\/([^/]+)$/.exec(pathname);
    if (
      workerDeleteMatch &&
      method === 'DELETE' &&
      workerDeleteMatch[1] !== 'register' &&
      workerDeleteMatch[1] !== 'reload' &&
      workerDeleteMatch[1] !== 'prune'
    ) {
      const workerId = decodeSegment(workerDeleteMatch[1]);
      const forceParam = parsedUrl.searchParams.get('force');
      const force = forceParam === 'true' || forceParam === '1';
      const deleted = store.deleteWorkerWithEvents(workerId, { force });
      for (const ev of deleted.events) {
        emit(ev);
      }
      sendJson(res, 200, { ok: true, workerId });
      return;
    }

    if (pathname === '/api/workers/register' && method === 'POST') {
      const body = await readJsonBody(req, maxBodyBytes);
      if (!isRecord(body)) {
        throw new HttpError(400, 'Request body must be an object');
      }
      const capsRes = validateCapabilities(body.capabilities);
      if (!capsRes.ok) {
        throw new HttpError(400, capsRes.error);
      }

      const id =
        typeof body.id === 'string' && body.id.trim().length > 0
          ? body.id.trim()
          : undefined;
      const name =
        typeof body.name === 'string' && body.name.trim().length > 0
          ? body.name.trim()
          : undefined;
      const headerUa = req.headers['user-agent'];
      const userAgent =
        typeof body.userAgent === 'string'
          ? body.userAgent
          : typeof headerUa === 'string'
            ? headerUa
            : undefined;

      const worker = sanitizeWorkerForPublic(
        store.registerWorker({
          id,
          name,
          capabilities: capsRes.value,
          userAgent
        })
      );
      emit({
        type: 'worker.registered',
        timestamp: Date.now(),
        data: worker
      });
      sendJson(res, 200, worker);
      return;
    }

    const workerTelemetryLiveMatch = /^\/api\/workers\/([^/]+)\/telemetry\/live$/.exec(
      pathname
    );
    if (workerTelemetryLiveMatch && method === 'GET') {
      const workerId = decodeSegment(workerTelemetryLiveMatch[1]);
      const rawTaskId = parsedUrl.searchParams.get('taskId');
      const taskId =
        rawTaskId !== null && rawTaskId.trim().length > 0 ? rawTaskId.trim() : undefined;
      const timeoutMs = parseOptionalNumber(parsedUrl.searchParams, 'timeoutMs');
      if (timeoutMs !== undefined && timeoutMs <= 0) {
        throw new HttpError(400, 'Query parameter "timeoutMs" must be greater than 0');
      }
      const snapshot = await pullWorkerLiveTelemetry(workerId, {
        ...(taskId !== undefined ? { taskId } : {}),
        ...(timeoutMs !== undefined ? { timeoutMs } : {})
      });
      sendJson(res, 200, snapshot);
      return;
    }

    if (workerTelemetryLiveMatch && method === 'POST') {
      const workerId = decodeSegment(workerTelemetryLiveMatch[1]);
      const body = await readJsonBody(req, maxBodyBytes);
      if (!isRecord(body)) {
        throw new HttpError(400, 'Request body must be an object');
      }
      const pullRes = validateTelemetryPullResponse({
        ...body,
        workerId: typeof body.workerId === 'string' && body.workerId.trim().length > 0 ? body.workerId : workerId
      });
      if (!pullRes.ok) {
        throw new HttpError(400, pullRes.error);
      }
      if (pullRes.value.workerId !== workerId) {
        throw new HttpError(
          409,
          `Worker ID mismatch: URL "${workerId}" does not match body "${pullRes.value.workerId}"`
        );
      }
      const pending = pendingTelemetryPulls.get(pullRes.value.requestId);
      if (!pending) {
        throw new HttpError(404, 'Unknown or expired telemetry pull request');
      }
      if (pending.workerId !== workerId) {
        throw new HttpError(
          409,
          `Telemetry pull request "${pullRes.value.requestId}" belongs to worker "${pending.workerId}"`
        );
      }
      clearTimeout(pending.timer);
      pendingTelemetryPulls.delete(pullRes.value.requestId);
      pending.resolve(pullRes.value.snapshot);
      sendJson(res, 200, { ok: true });
      return;
    }

    const workerTelemetryMatch = /^\/api\/workers\/([^/]+)\/telemetry$/.exec(pathname);
    if (workerTelemetryMatch && method === 'GET') {
      const workerId = decodeSegment(workerTelemetryMatch[1]);
      if (!store.getWorker(workerId)) {
        throw new HttpError(404, `Worker "${workerId}" not found`);
      }

      const since = parseOptionalNumber(parsedUrl.searchParams, 'since');
      const limit = parseOptionalNumber(parsedUrl.searchParams, 'limit');
      if (limit !== undefined && limit < 0) {
        throw new HttpError(400, 'Query parameter "limit" must be non-negative');
      }

      const samples = store.getWorkerTelemetry(workerId, {
        ...(since !== undefined ? { since } : {}),
        ...(limit !== undefined ? { limit } : {})
      });
      sendJson(res, 200, { workerId, samples });
      return;
    }

    const workerMatch = /^\/api\/workers\/([^/]+)\/(heartbeat|offline|claim|drain)$/.exec(
      pathname
    );
    if (workerMatch && method === 'POST') {
      const workerId = decodeSegment(workerMatch[1]);
      const action = workerMatch[2];

      if (action === 'drain') {
        const body = await readJsonBody(req, maxBodyBytes);
        if (!isRecord(body)) {
          throw new HttpError(400, 'Request body must be an object');
        }
        let whenIdle: boolean | undefined;
        if (body.whenIdle !== undefined) {
          if (typeof body.whenIdle !== 'boolean') {
            throw new HttpError(400, 'Field "whenIdle" must be a boolean');
          }
          whenIdle = body.whenIdle;
        }
        let reload: boolean | undefined;
        if (body.reload !== undefined) {
          if (typeof body.reload !== 'boolean') {
            throw new HttpError(400, 'Field "reload" must be a boolean');
          }
          reload = body.reload;
        }
        let mode: 'soft' | 'hard' | undefined;
        if (body.mode !== undefined) {
          if (body.mode !== 'soft' && body.mode !== 'hard') {
            throw new HttpError(400, "Field \"mode\" must be 'soft' or 'hard'");
          }
          mode = body.mode;
        }
        let reason: string | undefined;
        if (body.reason !== undefined) {
          if (typeof body.reason !== 'string') {
            throw new HttpError(400, 'Field "reason" must be a string');
          }
          const trimmedReason = body.reason.trim();
          if (trimmedReason.length > 500) {
            throw new HttpError(400, 'Field "reason" must be <= 500 characters');
          }
          if (trimmedReason.length > 0) {
            reason = trimmedReason;
          }
        }

        const drained = store.setWorkerStatusWithEvents(workerId, 'draining');
        if (!drained) {
          throw new HttpError(404, `Worker "${workerId}" not found`);
        }
        for (const ev of drained.events) {
          emit(ev);
        }

        const shouldReload = reload !== false && (reload === true || whenIdle === true);
        if (shouldReload) {
          const effectiveWhenIdle = whenIdle ?? true;
          const { buildVersion, uiBuildVersion, workerBundleVersion } = await getBuildVersions();
          const now = Date.now();
          const reloadData = {
            workerId,
            ...(reason ? { reason } : {}),
            buildVersion,
            uiBuildVersion,
            workerBundleVersion,
            whenIdle: effectiveWhenIdle,
            ...(mode !== undefined ? { mode } : {})
          };
          emit({
            type: 'worker.reload',
            timestamp: now,
            data: reloadData as Extract<GridEvent, { type: 'worker.reload' }>['data']
          });
          sendJson(res, 200, {
            ok: true,
            worker: sanitizeWorkerForPublic(drained.worker),
            reloadTriggered: true,
            whenIdle: effectiveWhenIdle,
            ...(mode !== undefined ? { mode } : {}),
            buildVersion,
            uiBuildVersion,
            workerBundleVersion
          });
          return;
        }

        sendJson(res, 200, {
          ok: true,
          worker: sanitizeWorkerForPublic(drained.worker)
        });
        return;
      }

      if (action === 'heartbeat') {
        const body = await readJsonBody(req, maxBodyBytes);
        if (!isRecord(body)) {
          throw new HttpError(400, 'Request body must be an object');
        }

        let capabilities = undefined;
        if (body.capabilities !== undefined) {
          const capsRes = validateCapabilities(body.capabilities);
          if (!capsRes.ok) {
            throw new HttpError(400, capsRes.error);
          }
          capabilities = capsRes.value;
        }

        let cachedAssetHashes: string[] | undefined;
        if (body.cachedAssetHashes !== undefined) {
          const hashesRes = validateCachedAssetHashes(body.cachedAssetHashes);
          if (!hashesRes.ok) {
            throw new HttpError(400, hashesRes.error);
          }
          cachedAssetHashes = hashesRes.value;
        }

        let telemetry = undefined;
        if (body.telemetry !== undefined) {
          const telRes = validateRunnerTelemetry(body.telemetry);
          if (!telRes.ok) {
            throw new HttpError(400, telRes.error);
          }
          telemetry = telRes.value;
        }

        let goal = undefined;
        if (body.goal !== undefined) {
          const goalRes = validateTaskGoalTelemetry(body.goal);
          if (!goalRes.ok) {
            throw new HttpError(400, goalRes.error);
          }
          goal = goalRes.value;
        }

        let leaseToken =
          typeof body.leaseToken === 'string' && body.leaseToken.trim().length > 0
            ? body.leaseToken.trim()
            : undefined;
        let progressValue: number | undefined;
        let progressMessage =
          typeof body.progressMessage === 'string' ? body.progressMessage : undefined;

        if (isRecord(body.progress)) {
          const progRes = validateProgressUpdate({ ...body.progress, workerId });
          if (!progRes.ok) {
            throw new HttpError(400, progRes.error);
          }
          leaseToken = progRes.value.leaseToken;
          progressValue = progRes.value.progress;
          progressMessage = progRes.value.message ?? progressMessage;
        } else if (body.progress !== undefined) {
          if (
            typeof body.progress !== 'number' ||
            !Number.isFinite(body.progress) ||
            body.progress < 0 ||
            body.progress > 1
          ) {
            throw new HttpError(400, 'progress must be a finite number between 0 and 1');
          }
          progressValue = body.progress;
        }

        const hbResult = store.heartbeatWorker(workerId, {
          capabilities,
          ...(cachedAssetHashes !== undefined ? { cachedAssetHashes } : {}),
          leaseToken,
          progress: progressValue,
          progressMessage,
          ...(telemetry !== undefined ? { telemetry } : {}),
          ...(goal !== undefined ? { goal } : {})
        });
        if (!hbResult) {
          throw new HttpError(404, `Worker "${workerId}" not found`);
        }

        const { worker: rawWorker, leaseExpiresAt, taskId: renewedTaskId } = hbResult;
        const worker = sanitizeWorkerForPublic(rawWorker);
        const now = Date.now();
        const telemetryTaskId = renewedTaskId ?? worker.activeTaskId;
        if (
          (progressValue !== undefined || progressMessage !== undefined) &&
          renewedTaskId !== undefined
        ) {
          const task = store.getTask(renewedTaskId);
          if (task) {
            emit({
              type: 'task.progress',
              timestamp: now,
              data: {
                taskId: task.id,
                jobId: task.jobId,
                workerId,
                progress: task.progress,
                ...(task.progressMessage !== undefined
                  ? { message: task.progressMessage }
                  : {})
              }
            });
          }
        }
        if (telemetry !== undefined) {
          emit({
            type: 'worker.telemetry',
            timestamp: now,
            data: {
              workerId,
              telemetry,
              ...(goal !== undefined ? { goal } : {}),
              ...(telemetryTaskId !== undefined ? { activeTaskId: telemetryTaskId } : {})
            }
          });
        }
        emit({
          type: 'worker.updated',
          timestamp: now,
          data: worker
        });
        sendJson(res, 200, {
          ok: true,
          worker,
          ...(leaseExpiresAt !== undefined ? { leaseExpiresAt } : {})
        });
        return;
      }

      if (action === 'offline') {
        const offResult = store.setWorkerOfflineWithEvents(workerId);
        if (!offResult) {
          throw new HttpError(404, `Worker "${workerId}" not found`);
        }
        const offlineWorker = sanitizeWorkerForPublic(offResult.worker);
        for (const ev of offResult.events) {
          emit(ev);
        }
        sendJson(res, 200, { ok: true, workerId, worker: offlineWorker });
        return;
      }

      if (action === 'claim') {
        if (!store.getWorker(workerId)) {
          throw new HttpError(404, `Worker "${workerId}" not found`);
        }
        const body = await readJsonBody(req, maxBodyBytes);
        if (!isRecord(body)) {
          throw new HttpError(400, 'Request body must be an object');
        }
        const allowConcurrent = body.allowConcurrent === true;
        const allowGpu = body.allowGpu === false ? false : true;
        const preferredTaskId =
          typeof body.preferredTaskId === 'string' &&
          body.preferredTaskId.trim().length > 0
            ? body.preferredTaskId.trim()
            : undefined;
        const lease = store.claimTask(workerId, {
          allowConcurrent,
          allowGpu,
          ...(preferredTaskId !== undefined ? { preferredTaskId } : {})
        });
        if (!lease) {
          sendNoContent(res);
          return;
        }
        const now = Date.now();
        emit({
          type: 'task.leased',
          timestamp: now,
          data: {
            taskId: lease.task.id,
            jobId: lease.task.jobId,
            workerId,
            leaseExpiresAt: lease.leaseExpiresAt,
            ...(lease.task.selectedVariantId !== undefined
              ? { selectedVariantId: lease.task.selectedVariantId }
              : {})
          }
        });
        const updatedWorker = store.getWorker(workerId);
        if (updatedWorker) {
          emit({
            type: 'worker.updated',
            timestamp: now,
            data: sanitizeWorkerForPublic(updatedWorker)
          });
        }
        const updatedJob = store.getJob(lease.task.jobId);
        if (updatedJob) {
          emit({ type: 'job.updated', timestamp: now, data: updatedJob });
        }
        sendJson(res, 200, {
          lease: {
            ...lease,
            task: sanitizeTaskForPublic(lease.task)
          }
        });
        return;
      }
    }

    if (pathname === '/api/assets/tokens' && method === 'POST') {
      if (capClaims) {
        throw new HttpError(403, 'Forbidden: capability tokens cannot mint tokens');
      }
      if (!isStrictLoopbackRequest(req)) {
        throw new HttpError(403, 'Forbidden: /api/assets/tokens is restricted to direct loopback requests');
      }
      const body = await readJsonBody(req, maxBodyBytes);
      if (!isRecord(body)) {
        throw new HttpError(400, 'Request body must be an object');
      }
      const minted = assetTokens.mint({
        jobId: body.jobId as string,
        ...(body.ttlMs !== undefined ? { ttlMs: body.ttlMs as number } : {}),
        ...(body.readSha256s !== undefined ? { readSha256s: body.readSha256s as string[] } : {}),
        ...(body.readPaths !== undefined ? { readPaths: body.readPaths as string[] } : {}),
        ...(body.allowUpload !== undefined ? { allowUpload: body.allowUpload as boolean } : {}),
        ...(body.maxUploadBytes !== undefined ? { maxUploadBytes: body.maxUploadBytes as number } : {}),
        ...(body.encrypt !== undefined ? { encrypt: body.encrypt as boolean } : {})
      });
      sendJson(res, 201, minted, ZERO_CDN_CACHE_HEADERS);
      return;
    }

    if (pathname === '/api/assets/register-local' && method === 'POST') {
      if (capClaims) {
        throw new HttpError(403, 'Forbidden: capability tokens cannot register local assets');
      }
      if (!isStrictLoopbackRequest(req)) {
        throw new HttpError(403, 'Forbidden: /api/assets/register-local is restricted to direct loopback requests');
      }
      if (!assetsDir || !casIndex) {
        throw new HttpError(404, 'Asset store is not configured');
      }
      const body = await readJsonBody(req, maxBodyBytes);
      if (!isRecord(body)) {
        throw new HttpError(400, 'Request body must be an object');
      }
      const registered = await registerLocalAsset(casIndex, {
        path: body.path as string,
        ...(body.sha256 !== undefined ? { sha256: body.sha256 as string } : {}),
        ...(body.sizeBytes !== undefined ? { sizeBytes: body.sizeBytes as number } : {}),
        ...(body.ttlMs !== undefined ? { ttlMs: body.ttlMs as number } : {}),
        ...(body.jobId !== undefined ? { jobId: body.jobId as string } : {}),
        ...(body.label !== undefined ? { label: body.label as string } : {}),
        ...(body.verifySha256 !== undefined ? { verifySha256: body.verifySha256 as boolean } : {})
      });
      sendJson(res, 201, registered, ZERO_CDN_CACHE_HEADERS);
      return;
    }

    if (pathname === '/api/assets/prune' && method === 'POST') {
      if (capClaims) {
        throw new HttpError(403, 'Forbidden: capability tokens cannot prune assets');
      }
      if (!isStrictLoopbackRequest(req)) {
        throw new HttpError(403, 'Forbidden: /api/assets/prune is restricted to direct loopback requests');
      }
      if (!assetsDir || !casIndex) {
        throw new HttpError(404, 'Asset store is not configured');
      }
      const body = await readJsonBody(req, maxBodyBytes);
      if (!isRecord(body)) {
        throw new HttpError(400, 'Request body must be an object');
      }
      if (body.expiredOnly !== undefined && typeof body.expiredOnly !== 'boolean') {
        throw new HttpError(400, 'Field "expiredOnly" must be a boolean');
      }
      if (body.dryRun !== undefined && typeof body.dryRun !== 'boolean') {
        throw new HttpError(400, 'Field "dryRun" must be a boolean');
      }
      if (
        body.olderThanMs !== undefined &&
        (typeof body.olderThanMs !== 'number' || !Number.isFinite(body.olderThanMs) || body.olderThanMs < 0)
      ) {
        throw new HttpError(400, 'Field "olderThanMs" must be a non-negative finite number');
      }
      const result = await pruneAssets(assetsDir, casIndex, {
        ...(body.expiredOnly !== undefined ? { expiredOnly: body.expiredOnly } : {}),
        ...(body.olderThanMs !== undefined ? { olderThanMs: body.olderThanMs } : {}),
        ...(body.dryRun !== undefined ? { dryRun: body.dryRun } : {})
      });
      sendJson(res, 200, result, ZERO_CDN_CACHE_HEADERS);
      return;
    }

    if (pathname === '/api/assets/upload/init' && method === 'POST') {
      if (!assetsDir || !casIndex) {
        throw new HttpError(404, 'Asset store is not configured');
      }
      const body = await readJsonBody(req, maxBodyBytes);
      if (!isRecord(body)) {
        throw new HttpError(400, 'Request body must be an object');
      }
      const effectiveMaxTotal =
        capClaims?.maxUploadBytes !== undefined
          ? Math.min(maxChunkedUploadBytes, capClaims.maxUploadBytes)
          : maxChunkedUploadBytes;
      const effectiveJobId = capClaims ? capClaims.jobId : (body.jobId as string | undefined);
      const result = await initChunkedUpload(assetsDir, {
        ...(body.partSizeBytes !== undefined ? { partSizeBytes: body.partSizeBytes as number } : {}),
        ...(body.totalSizeBytes !== undefined ? { totalSizeBytes: body.totalSizeBytes as number } : {}),
        ...(body.expectedSha256 !== undefined ? { expectedSha256: body.expectedSha256 as string } : {}),
        ...(body.ttlMs !== undefined ? { ttlMs: body.ttlMs as number } : {}),
        ...(body.filename !== undefined ? { filename: body.filename as string } : {}),
        ...(effectiveJobId !== undefined ? { jobId: effectiveJobId } : {}),
        maxChunkPartBytes,
        maxChunkedUploadBytes: effectiveMaxTotal
      });
      sendJson(res, 201, result, ZERO_CDN_CACHE_HEADERS);
      return;
    }

    const uploadCompleteMatch = /^\/api\/assets\/upload\/([^/]+)\/complete$/.exec(pathname);
    if (uploadCompleteMatch && method === 'POST') {
      if (!assetsDir || !casIndex) {
        throw new HttpError(404, 'Asset store is not configured');
      }
      const uploadId = decodeSegment(uploadCompleteMatch[1]!);
      if (!isValidUploadId(uploadId)) {
        throw new HttpError(400, 'Invalid upload ID');
      }
      const body = await readJsonBody(req, maxBodyBytes);
      if (!isRecord(body)) {
        throw new HttpError(400, 'Request body must be an object');
      }
      const completed = await completeChunkedUpload(
        assetsDir,
        casIndex,
        uploadId,
        body as CompleteChunkedUploadBody,
        {
          ...(capClaims ? { requireJobId: capClaims.jobId } : {}),
          ...(capClaims?.maxUploadBytes !== undefined
            ? { maxUploadBytesOverride: capClaims.maxUploadBytes }
            : {})
        }
      );
      sendJson(
        res,
        completed.deduplicated ? 200 : 201,
        {
          sha256: completed.sha256,
          bytes: completed.bytes,
          url: `/api/assets/cas/${completed.sha256}`,
          deduplicated: completed.deduplicated,
          partCount: completed.partCount,
          ...(completed.expiresAt !== undefined ? { expiresAt: completed.expiresAt } : {})
        },
        ZERO_CDN_CACHE_HEADERS
      );
      return;
    }

    const uploadPartMatch = /^\/api\/assets\/upload\/([^/]+)\/([^/]+)$/.exec(pathname);
    if (uploadPartMatch && method === 'PUT') {
      if (!assetsDir || !casIndex) {
        throw new HttpError(404, 'Asset store is not configured');
      }
      const uploadId = decodeSegment(uploadPartMatch[1]!);
      if (!isValidUploadId(uploadId)) {
        throw new HttpError(400, 'Invalid upload ID');
      }
      const partNumber = parseChunkPartNumber(decodeSegment(uploadPartMatch[2]!));
      if (partNumber === null) {
        throw new HttpError(400, 'Invalid part number: expected integer between 1 and 10000');
      }
      const rawPartSha = req.headers['x-part-sha256'];
      const partShaHeader = Array.isArray(rawPartSha) ? rawPartSha[0] : rawPartSha;
      const expectedPartSha256 =
        typeof partShaHeader === 'string' && partShaHeader.trim().length > 0
          ? partShaHeader.trim()
          : undefined;
      const uploaded = await uploadChunkPart(req, assetsDir, uploadId, partNumber, {
        ...(expectedPartSha256 !== undefined ? { expectedPartSha256 } : {}),
        ...(capClaims ? { requireJobId: capClaims.jobId } : {}),
        ...(capClaims?.maxUploadBytes !== undefined
          ? { maxUploadBytesOverride: capClaims.maxUploadBytes }
          : {})
      });
      sendJson(res, 200, uploaded, ZERO_CDN_CACHE_HEADERS);
      return;
    }

    const uploadDeleteMatch = /^\/api\/assets\/upload\/([^/]+)$/.exec(pathname);
    if (uploadDeleteMatch && method === 'DELETE' && uploadDeleteMatch[1] !== 'init') {
      if (!assetsDir || !casIndex) {
        throw new HttpError(404, 'Asset store is not configured');
      }
      const uploadId = decodeSegment(uploadDeleteMatch[1]!);
      if (!isValidUploadId(uploadId)) {
        throw new HttpError(400, 'Invalid upload ID');
      }
      await deleteChunkedUpload(assetsDir, uploadId, {
        ...(capClaims ? { requireJobId: capClaims.jobId } : {})
      });
      sendJson(res, 200, { ok: true, uploadId }, ZERO_CDN_CACHE_HEADERS);
      return;
    }

    if (pathname === '/api/assets' && method === 'POST') {
      if (!assetsDir) {
        throw new HttpError(404, 'Asset store is not configured');
      }
      const rawQueryFilename =
        parsedUrl.searchParams.get('filename') ?? parsedUrl.searchParams.get('name');
      const rawHeaderFilename =
        req.headers['x-asset-filename'] ?? req.headers['x-filename'];
      const headerFilename = Array.isArray(rawHeaderFilename)
        ? rawHeaderFilename[0]
        : rawHeaderFilename;
      const rawFilename = rawQueryFilename ?? headerFilename;
      let filename: string | undefined;
      if (rawFilename !== undefined) {
        const trimmed = rawFilename.trim();
        if (trimmed.length > 0) {
          if (trimmed.length > 255 || /[\x00-\x1f\x7f]/.test(trimmed)) {
            throw new HttpError(400, 'Invalid asset filename metadata');
          }
          filename = trimmed;
        }
      }
      const effectiveMaxUpload =
        capClaims?.maxUploadBytes !== undefined
          ? Math.min(maxAssetUploadBytes, capClaims.maxUploadBytes)
          : maxAssetUploadBytes;
      const stored = await storeContentAddressedAsset(
        req,
        assetsDir,
        effectiveMaxUpload
      );
      sendJson(
        res,
        stored.deduplicated ? 200 : 201,
        {
          sha256: stored.sha256,
          bytes: stored.bytes,
          url: `/api/assets/cas/${stored.sha256}`,
          deduplicated: stored.deduplicated,
          ...(filename !== undefined ? { filename } : {})
        },
        ZERO_CDN_CACHE_HEADERS
      );
      return;
    }

    const casAssetMatch = /^\/api\/assets\/cas\/(.+)$/.exec(rawPathname);
    if (casAssetMatch && (method === 'GET' || method === 'HEAD')) {
      const sha256 = decodeSegment(casAssetMatch[1]);
      if (!isValidSha256Hex(sha256)) {
        throw new HttpError(
          400,
          'Invalid SHA-256 digest: expected 64 lowercase hex characters'
        );
      }
      if (!assetsDir || !casIndex) {
        throw new HttpError(404, 'Asset store is not configured');
      }

      const rawEnvHeader = req.headers['x-tabgrid-envelope'];
      const envHeader = Array.isArray(rawEnvHeader) ? rawEnvHeader[0] : rawEnvHeader;
      const wantsEnvelope =
        (typeof envHeader === 'string' && envHeader.trim().toLowerCase() === 'aes256gcm') ||
        parsedUrl.searchParams.get('enc')?.trim().toLowerCase() === 'aes256gcm';

      let envelopeKey: Buffer | undefined;
      if (wantsEnvelope) {
        if (!capClaims || !capClaims.encKeyId) {
          throw new HttpError(
            403,
            'Forbidden: AES-256-GCM envelope requires a capability token with an active encryption key'
          );
        }
        const liveKey = assetTokens.getEncryptionKey(capClaims.encKeyId);
        if (!liveKey) {
          throw new HttpError(
            403,
            'Forbidden: encryption key is missing or expired'
          );
        }
        envelopeKey = liveKey;
      }

      const casDir = path.join(assetsDir, 'cas');
      let targetRoot = casDir;
      let targetRel = sha256;
      let resolved = await resolveSafeAssetPath(casDir, sha256);
      if (!resolved.ok && resolved.status === 'not_found') {
        const indexEntry = await casIndex.get(sha256);
        if (
          indexEntry &&
          indexEntry.kind === 'local-ref' &&
          indexEntry.localPath &&
          (indexEntry.expiresAt === undefined || Date.now() < indexEntry.expiresAt)
        ) {
          const localStat = await stat(indexEntry.localPath).catch(() => null);
          if (localStat && localStat.isFile() && localStat.size === indexEntry.bytes) {
            targetRoot = path.dirname(indexEntry.localPath);
            targetRel = encodeURIComponent(path.basename(indexEntry.localPath));
            resolved = await resolveSafeAssetPath(targetRoot, targetRel);
          }
        }
      }

      if (wantsEnvelope && envelopeKey && capClaims) {
        if (!resolved.ok) {
          if (resolved.status === 'forbidden') {
            throw new HttpError(403, 'Forbidden');
          }
          if (resolved.status === 'bad_request') {
            throw new HttpError(400, 'Bad Request');
          }
          throw new HttpError(404, `CAS asset "${sha256}" not found`);
        }

        const rangeHeader = req.headers.range;
        const range = parseRangeHeader(
          typeof rangeHeader === 'string' ? rangeHeader : undefined,
          resolved.size
        );
        if (range === 'invalid') {
          res.statusCode = 416;
          res.setHeader('Cache-Control', 'no-store');
          res.setHeader('CDN-Cache-Control', ZERO_CDN_CACHE_HEADERS['CDN-Cache-Control']!);
          res.setHeader(
            'Cloudflare-CDN-Cache-Control',
            ZERO_CDN_CACHE_HEADERS['Cloudflare-CDN-Cache-Control']!
          );
          res.setHeader('X-Robots-Tag', ZERO_CDN_CACHE_HEADERS['X-Robots-Tag']!);
          res.setHeader('X-Content-Type-Options', 'nosniff');
          res.setHeader('Content-Range', `bytes */${resolved.size}`);
          res.end();
          return;
        }

        const isPartial = range !== 'none';
        const start = range !== 'none' ? range.start : 0;
        const end =
          range !== 'none' ? range.end : resolved.size > 0 ? resolved.size - 1 : 0;
        const sliceLen = resolved.size === 0 ? 0 : end - start + 1;
        if (sliceLen > MAX_ENCRYPTED_SLICE_BYTES) {
          res.setHeader('Content-Range', `bytes */${resolved.size}`);
          sendJson(
            res,
            416,
            {
              error: `Encrypted slice (${sliceLen} bytes) exceeds maximum of ${MAX_ENCRYPTED_SLICE_BYTES} bytes; use HTTP Range requests of <= 64 MiB chunks`
            },
            {
              ...ZERO_CDN_CACHE_HEADERS,
              'Cache-Control': 'no-store'
            }
          );
          return;
        }

        applyZeroCdnHeaders(res);
        res.setHeader('Content-Type', 'application/octet-stream');
        res.setHeader('X-Content-Type-Options', 'nosniff');
        res.setHeader('X-TabGrid-Encryption', 'aes256gcm');
        res.setHeader('X-TabGrid-Plaintext-Size', String(resolved.size));
        res.setHeader('X-TabGrid-Plaintext-Range', `bytes ${start}-${end}/${resolved.size}`);
        res.setHeader('X-TabGrid-Sha256', sha256);
        res.setHeader('Accept-Ranges', 'bytes');

        if (method === 'HEAD') {
          const encryptedLen = 4 + 12 + sliceLen + 16;
          res.statusCode = isPartial ? 206 : 200;
          res.setHeader('Content-Length', String(encryptedLen));
          res.end();
          return;
        }

        const plaintext =
          resolved.size === 0
            ? Buffer.alloc(0)
            : await readFileByteSlice(resolved.filePath, start, end);
        const encrypted = encryptEnvelopeSlice(
          plaintext,
          envelopeKey,
          capClaims.jobId,
          sha256,
          start,
          end
        );
        res.statusCode = isPartial ? 206 : 200;
        res.setHeader('Content-Length', String(encrypted.length));
        res.end(encrypted);
        return;
      }

      if (!resolved.ok) {
        if (resolved.status === 'forbidden') {
          throw new HttpError(403, 'Forbidden');
        }
        if (resolved.status === 'bad_request') {
          throw new HttpError(400, 'Bad Request');
        }
        throw new HttpError(404, `CAS asset "${sha256}" not found`);
      }

      const outcome = await serveStaticFile(req, res, targetRoot, targetRel, {
        contentType: 'application/octet-stream',
        cacheControl: ZERO_CDN_CACHE_HEADERS['Cache-Control'],
        etag: `"${sha256}"`,
        extraHeaders: {
          ...ZERO_CDN_CACHE_HEADERS,
          'X-TabGrid-Sha256': sha256
        }
      });
      if (outcome === 'served') {
        return;
      }
      if (outcome === 'forbidden') {
        throw new HttpError(403, 'Forbidden');
      }
      if (outcome === 'bad_request') {
        throw new HttpError(400, 'Bad Request');
      }
      throw new HttpError(404, `CAS asset "${sha256}" not found`);
    }

    const taskArtifactDownloadMatch = /^\/api\/tasks\/([^/]+)\/artifacts\/(.+)$/.exec(
      rawPathname
    );
    if (taskArtifactDownloadMatch && (method === 'GET' || method === 'HEAD')) {
      const taskId = decodeSegment(taskArtifactDownloadMatch[1]);
      const rawName = decodeSegment(taskArtifactDownloadMatch[2]);
      const nameRes = sanitizeArtifactName(rawName);
      if (!nameRes.ok) {
        throw new HttpError(400, nameRes.error);
      }
      const task = store.getTask(taskId);
      if (!task) {
        throw new HttpError(404, `Task "${taskId}" not found`);
      }
      if (!effectiveArtifactsDir) {
        throw new HttpError(404, 'Artifact store is not configured');
      }
      const taskArtifactsDir = path.join(
        effectiveArtifactsDir,
        resolveSafeTaskIdSegment(taskId)
      );
      const outcome = await serveStaticFile(
        req,
        res,
        taskArtifactsDir,
        encodeURIComponent(nameRes.name),
        {
          cacheControl: ZERO_CDN_CACHE_HEADERS['Cache-Control'],
          extraHeaders: { ...ZERO_CDN_CACHE_HEADERS },
          sandboxActiveContent: true
        }
      );
      if (outcome === 'served') {
        return;
      }
      if (outcome === 'forbidden') {
        throw new HttpError(403, 'Forbidden');
      }
      if (outcome === 'bad_request') {
        throw new HttpError(400, 'Bad Request');
      }
      throw new HttpError(
        404,
        `Artifact "${nameRes.name}" not found for task "${taskId}"`
      );
    }

    const taskArtifactsMatch = /^\/api\/tasks\/([^/]+)\/artifacts$/.exec(pathname);
    if (taskArtifactsMatch && method === 'POST') {
      const taskId = decodeSegment(taskArtifactsMatch[1]);
      const queryName = parsedUrl.searchParams.get('name');
      const rawHeaderName = req.headers['x-artifact-name'];
      const headerName = Array.isArray(rawHeaderName)
        ? rawHeaderName[0]
        : rawHeaderName;
      const rawName =
        queryName !== null
          ? queryName
          : headerName !== undefined
            ? headerName.trim()
            : 'artifact.bin';
      const nameRes = sanitizeArtifactName(rawName);
      if (!nameRes.ok) {
        throw new HttpError(400, nameRes.error);
      }
      const task = store.getTask(taskId);
      if (!task) {
        throw new HttpError(404, `Task "${taskId}" not found`);
      }
      if (!effectiveArtifactsDir) {
        throw new HttpError(404, 'Artifact store is not configured');
      }
      const stored = await storeTaskArtifact(
        req,
        effectiveArtifactsDir,
        taskId,
        nameRes.name,
        maxArtifactUploadBytes
      );
      sendJson(res, 201, {
        taskId,
        name: nameRes.name,
        bytes: stored.bytes,
        sha256: stored.sha256,
        url: `/api/tasks/${encodeURIComponent(taskId)}/artifacts/${encodeURIComponent(nameRes.name)}`
      });
      return;
    }

    if (taskArtifactsMatch && method === 'GET') {
      const taskId = decodeSegment(taskArtifactsMatch[1]);
      const task = store.getTask(taskId);
      if (!task) {
        throw new HttpError(404, `Task "${taskId}" not found`);
      }
      const listed = effectiveArtifactsDir
        ? await listTaskArtifacts(effectiveArtifactsDir, taskId)
        : [];
      sendJson(res, 200, {
        taskId,
        artifacts: listed.map((item) => ({
          name: item.name,
          bytes: item.bytes,
          url: `/api/tasks/${encodeURIComponent(taskId)}/artifacts/${encodeURIComponent(item.name)}`
        }))
      });
      return;
    }

    const taskLogsLiveMatch = /^\/api\/tasks\/([^/]+)\/logs\/live$/.exec(pathname);
    if (taskLogsLiveMatch && method === 'GET') {
      const taskId = decodeSegment(taskLogsLiveMatch[1]);
      const task = store.getTask(taskId);
      if (!task) {
        throw new HttpError(404, `Task "${taskId}" not found`);
      }

      const timeoutMs = parseOptionalNumber(parsedUrl.searchParams, 'timeoutMs');
      if (timeoutMs !== undefined && timeoutMs <= 0) {
        throw new HttpError(400, 'Query parameter "timeoutMs" must be greater than 0');
      }

      if (task.status === 'leased' && task.workerId) {
        const worker = store.getWorker(task.workerId);
        if (worker && worker.status !== 'offline') {
          const snap = await pullWorkerLiveTelemetry(task.workerId, {
            taskId: task.id,
            ...(timeoutMs !== undefined ? { timeoutMs } : {})
          });
          const taskSlice = snap.taskLogs?.[task.id];
          const logs =
            taskSlice?.logs ??
            snap.logs.filter((entry) => !entry.taskId || entry.taskId === task.id);
          const metrics = taskSlice?.metrics ?? snap.metrics ?? task.goal?.metrics;
          const goal = taskSlice?.goal ?? snap.goal ?? task.goal;
          const response: TaskLiveLogsResponse = {
            taskId: task.id,
            jobId: task.jobId,
            key: task.key,
            status: task.status,
            workerId: task.workerId,
            live: true,
            sampledAt: snap.sampledAt,
            stdoutTail: taskSlice?.stdoutTail ?? snap.stdoutTail ?? '',
            stderrTail: taskSlice?.stderrTail ?? snap.stderrTail ?? '',
            logs,
            ...(metrics !== undefined ? { metrics } : {}),
            ...(goal !== undefined ? { goal } : {}),
            vitals: snap.vitals
          };
          sendJson(res, 200, response);
          return;
        }
      }

      const completed = extractCompletedTaskLogs(task);
      const response: TaskLiveLogsResponse = {
        taskId: task.id,
        jobId: task.jobId,
        key: task.key,
        status: task.status,
        ...(task.workerId !== undefined ? { workerId: task.workerId } : {}),
        live: false,
        sampledAt: task.finishedAt ?? task.updatedAt,
        stdoutTail: completed.stdoutTail,
        stderrTail: completed.stderrTail,
        logs: completed.logs,
        ...(completed.metrics !== undefined ? { metrics: completed.metrics } : {}),
        ...(task.goal !== undefined ? { goal: task.goal } : {})
      };
      sendJson(res, 200, response);
      return;
    }

    const taskRetryMatch = /^\/api\/tasks\/([^/]+)\/retry$/.exec(pathname);
    if (taskRetryMatch && method === 'POST') {
      assertNotSimpleCsrfContentType(req);
      const taskId = decodeSegment(taskRetryMatch[1]);
      const retryResult = store.retryTaskWithEvents(taskId);
      if (!retryResult) {
        throw new HttpError(404, `Task "${taskId}" not found`);
      }
      for (const ev of retryResult.events) {
        emit(ev);
      }
      sendJson(res, 200, {
        ok: true,
        task: sanitizeTaskForPublic(retryResult.task),
        ...(retryResult.job ? { job: retryResult.job } : {})
      });
      return;
    }

    const taskCancelMatch = /^\/api\/tasks\/([^/]+)\/cancel$/.exec(pathname);
    if (taskCancelMatch && method === 'POST') {
      assertNotSimpleCsrfContentType(req);
      const taskId = decodeSegment(taskCancelMatch[1]);
      const cancelResult = store.cancelTaskWithEvents(taskId);
      if (!cancelResult) {
        throw new HttpError(404, `Task "${taskId}" not found`);
      }
      for (const ev of cancelResult.events) {
        emit(ev);
      }
      sendJson(res, 200, {
        ok: true,
        task: sanitizeTaskForPublic(cancelResult.task),
        ...(cancelResult.job ? { job: cancelResult.job } : {})
      });
      return;
    }

    const taskMatch = /^\/api\/tasks\/([^/]+)\/(complete|fail|checkpoint)$/.exec(pathname);
    if (taskMatch && method === 'POST') {
      const taskId = decodeSegment(taskMatch[1]);
      const action = taskMatch[2];
      const body = await readJsonBody(req, maxBodyBytes);

      if (action === 'checkpoint') {
        const ckptRes = validateCheckpointSubmission(body);
        if (!ckptRes.ok) {
          throw new HttpError(400, ckptRes.error);
        }
        const existingTask = store.getTask(taskId);
        if (!existingTask) {
          throw new HttpError(404, `Task "${taskId}" not found`);
        }
        if (
          existingTask.status !== 'leased' ||
          existingTask.workerId !== ckptRes.value.workerId ||
          existingTask.leaseToken !== ckptRes.value.leaseToken
        ) {
          throw new HttpError(409, `Unable to checkpoint task "${taskId}" (invalid lease or state)`);
        }
        const prevWorkerStatus = store.getWorker(ckptRes.value.workerId)?.status;
        const saved = store.saveCheckpoint(taskId, ckptRes.value);
        if (!saved) {
          throw new HttpError(
            409,
            `Unable to checkpoint task "${taskId}" (invalid lease, state, or stale checkpoint sequence)`
          );
        }
        const now = Date.now();
        const updatedWorker = store.getWorker(ckptRes.value.workerId);
        if (updatedWorker && updatedWorker.status !== prevWorkerStatus) {
          emit({
            type: 'worker.updated',
            timestamp: now,
            data: sanitizeWorkerForPublic(updatedWorker)
          });
        }
        emit({
          type: 'task.checkpointed',
          timestamp: now,
          data: {
            taskId: saved.task.id,
            jobId: saved.task.jobId,
            workerId: ckptRes.value.workerId,
            seq: saved.checkpoint.seq,
            progress: saved.checkpoint.progress,
            ...(saved.checkpoint.unitsDone !== undefined
              ? { unitsDone: saved.checkpoint.unitsDone }
              : {}),
            ...(saved.checkpoint.unitsTotal !== undefined
              ? { unitsTotal: saved.checkpoint.unitsTotal }
              : {}),
            ...(saved.checkpoint.stage !== undefined
              ? { stage: saved.checkpoint.stage }
              : {})
          }
        });
        sendJson(res, 200, {
          ok: true,
          task: sanitizeTaskForPublic(saved.task),
          checkpoint: saved.checkpoint,
          leaseExpiresAt: saved.leaseExpiresAt
        });
        return;
      }

      if (action === 'complete') {
        const subRes = validateTaskSubmission(body);
        if (!subRes.ok) {
          throw new HttpError(400, subRes.error);
        }
        if (subRes.value.taskId !== undefined && subRes.value.taskId !== taskId) {
          throw new HttpError(
            400,
            `Task ID mismatch: URL "${taskId}" does not match body "${subRes.value.taskId}"`
          );
        }
        const existingTask = store.getTask(taskId);
        if (!existingTask) {
          throw new HttpError(404, `Task "${taskId}" not found`);
        }
        if (
          existingTask.status !== 'leased' ||
          existingTask.workerId !== subRes.value.workerId ||
          existingTask.leaseToken !== subRes.value.leaseToken
        ) {
          throw new HttpError(409, `Unable to complete task "${taskId}" (invalid lease or state)`);
        }
        const completed = store.completeTaskWithEvents(subRes.value);
        if (!completed) {
          throw new HttpError(409, `Unable to complete task "${taskId}" (invalid lease or state)`);
        }
        for (const ev of completed.events) {
          emit(ev);
        }
        const updatedJob = store.getJob(completed.task.jobId);
        sendJson(res, 200, {
          ok: true,
          task: sanitizeTaskForPublic(completed.task),
          job: updatedJob
        });
        return;
      }

      if (action === 'fail') {
        const failRes = validateTaskFailure(body);
        if (!failRes.ok) {
          throw new HttpError(400, failRes.error);
        }
        if (failRes.value.taskId !== undefined && failRes.value.taskId !== taskId) {
          throw new HttpError(
            400,
            `Task ID mismatch: URL "${taskId}" does not match body "${failRes.value.taskId}"`
          );
        }
        const existingTask = store.getTask(taskId);
        if (!existingTask) {
          throw new HttpError(404, `Task "${taskId}" not found`);
        }
        if (
          existingTask.status !== 'leased' ||
          existingTask.workerId !== failRes.value.workerId ||
          existingTask.leaseToken !== failRes.value.leaseToken
        ) {
          throw new HttpError(409, `Unable to fail task "${taskId}" (invalid lease or state)`);
        }
        const failed = store.failTaskWithEvents(failRes.value);
        if (!failed) {
          throw new HttpError(409, `Unable to fail task "${taskId}" (invalid lease or state)`);
        }
        for (const ev of failed.events) {
          emit(ev);
        }
        const requeued = failed.task.status === 'pending';
        const updatedJob = store.getJob(failed.task.jobId);
        sendJson(res, 200, {
          ok: true,
          task: sanitizeTaskForPublic(failed.task),
          job: updatedJob,
          requeued
        });
        return;
      }
    }

    if (pathname === '/api/scheduler/plan' && method === 'POST') {
      const body = await readJsonBody(req, maxBodyBytes);
      const rawSpec = isRecord(body) && 'job' in body ? body.job : body;
      const jobRes = validateJobSpec(rawSpec);
      if (!jobRes.ok) {
        throw new HttpError(400, jobRes.error);
      }
      const plan = store.planJobMakespan(jobRes.value);
      sendJson(res, 200, { ok: true, plan });
      return;
    }

    if (pathname === '/api/scheduler/stats' && method === 'GET') {
      const rawWorkerId = parsedUrl.searchParams.get('workerId');
      const workerId =
        rawWorkerId !== null && rawWorkerId.trim() !== ''
          ? rawWorkerId.trim()
          : undefined;
      sendJson(res, 200, {
        ok: true,
        stats: store.listWorkerThroughputStats(workerId),
        activeWorkerCount: store.listSchedulerWorkerViews().length
      });
      return;
    }

    if (pathname === '/api/jobs' && method === 'GET') {
      sendJson(res, 200, { jobs: store.listJobs() });
      return;
    }

    if (pathname === '/api/jobs' && method === 'POST') {
      const body = await readJsonBody(req, maxBodyBytes);
      const jobRes = validateJobSpec(body);
      if (!jobRes.ok) {
        throw new HttpError(400, jobRes.error);
      }
      const created = store.createJobWithEvents(jobRes.value);
      for (const ev of created.events) {
        emit(ev);
      }
      sendJson(res, 201, {
        job: created.job,
        tasks: created.tasks.map(sanitizeTaskForPublic)
      });
      return;
    }

    const jobResultsMatch = /^\/api\/jobs\/([^/]+)\/results$/.exec(pathname);
    if (jobResultsMatch && method === 'GET') {
      const jobId = decodeSegment(jobResultsMatch[1]);
      const job = store.getJob(jobId);
      if (!job) {
        throw new HttpError(404, `Job "${jobId}" not found`);
      }
      const tasks = store.listJobTasks(jobId);
      const results = tasks
        .filter((t) => t.status === 'completed' || t.status === 'failed' || t.status === 'cancelled')
        .map((t) => ({
          taskId: t.id,
          key: t.key,
          status: t.status,
          executor: t.executor,
          workerId: t.workerId,
          durationMs: t.durationMs,
          result: t.result,
          error: t.error,
          finishedAt: t.finishedAt
        }));

      const format = parsedUrl.searchParams.get('format');
      if (format === 'ndjson' || format === 'jsonl') {
        const lines = results.map((row) => JSON.stringify(row)).join('\n');
        const payload = lines.length > 0 ? lines + '\n' : '';
        res.statusCode = 200;
        res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
        res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate');
        res.setHeader('Pragma', 'no-cache');
        res.setHeader('Content-Length', Buffer.byteLength(payload));
        res.end(payload);
        return;
      }

      sendJson(res, 200, {
        jobId: job.id,
        status: job.status,
        results
      });
      return;
    }

    const jobCancelMatch = /^\/api\/jobs\/([^/]+)\/cancel$/.exec(pathname);
    if (jobCancelMatch && method === 'POST') {
      assertNotSimpleCsrfContentType(req);
      const jobId = decodeSegment(jobCancelMatch[1]);
      const cancelResult = store.cancelJobWithEvents(jobId);
      if (!cancelResult) {
        throw new HttpError(404, `Job "${jobId}" not found`);
      }
      for (const ev of cancelResult.events) {
        emit(ev);
      }
      sendJson(res, 200, { ok: true, job: cancelResult.job });
      return;
    }

    if (pathname === '/api/jobs/prune' && method === 'POST') {
      const body = await readJsonBody(req, maxBodyBytes);
      if (!isRecord(body)) {
        throw new HttpError(400, 'Request body must be an object');
      }

      let olderThanMs: number | undefined;
      if (body.olderThanMs !== undefined && body.olderThanMs !== null) {
        if (
          typeof body.olderThanMs !== 'number' ||
          !Number.isFinite(body.olderThanMs) ||
          body.olderThanMs < 0
        ) {
          throw new HttpError(400, 'Field "olderThanMs" must be a non-negative finite number');
        }
        olderThanMs = body.olderThanMs;
      }

      let statuses: JobStatus[] | undefined;
      if (body.statuses !== undefined && body.statuses !== null) {
        if (!Array.isArray(body.statuses) || body.statuses.length === 0) {
          throw new HttpError(400, 'Field "statuses" must be a non-empty array of terminal job statuses');
        }
        const parsedStatuses: JobStatus[] = [];
        for (const item of body.statuses) {
          if (typeof item !== 'string' || !TERMINAL_JOB_STATUSES.has(item as JobStatus)) {
            throw new HttpError(
              400,
              'Field "statuses" may only contain terminal statuses: completed, failed, cancelled'
            );
          }
          parsedStatuses.push(item as JobStatus);
        }
        statuses = parsedStatuses;
      }

      const pruned = store.pruneJobs({
        ...(olderThanMs !== undefined ? { olderThanMs } : {}),
        ...(statuses !== undefined ? { statuses } : {})
      });
      sendJson(res, 200, {
        ok: true,
        deletedCount: pruned.deletedCount,
        deletedJobIds: pruned.deletedJobIds
      });
      return;
    }

    const jobMatch = /^\/api\/jobs\/([^/]+)$/.exec(pathname);
    if (jobMatch && method === 'GET' && jobMatch[1] !== 'prune') {
      const jobId = decodeSegment(jobMatch[1]);
      const job = store.getJob(jobId);
      if (!job) {
        throw new HttpError(404, `Job "${jobId}" not found`);
      }
      const tasks = store.listJobTasks(jobId).map(sanitizeTaskForPublic);
      sendJson(res, 200, { job, tasks });
      return;
    }

    if (jobMatch && method === 'DELETE' && jobMatch[1] !== 'prune') {
      const jobId = decodeSegment(jobMatch[1]);
      const forceParam = parsedUrl.searchParams.get('force');
      const force = forceParam === 'true' || forceParam === '1';
      const deleted = store.deleteJobWithEvents(jobId, { force });
      for (const ev of deleted.events) {
        emit(ev);
      }
      sendJson(res, 200, { ok: true, jobId: deleted.job.id, job: deleted.job });
      return;
    }

    if (pathname.startsWith('/api/')) {
      const allowed = getAllowedMethodsForApiPath(pathname);
      if (allowed !== null) {
        throw new HttpError(405, 'Method Not Allowed', { Allow: allowed.join(', ') });
      }
      throw new HttpError(404, `Unknown API route: ${method} ${pathname}`);
    }

    // ------------------------------------------------------------------
    // Static Assets (/assets/*)
    // ------------------------------------------------------------------
    if (rawPathname === '/assets' || rawPathname.startsWith('/assets/')) {
      if (method !== 'GET' && method !== 'HEAD') {
        throw new HttpError(405, 'Method Not Allowed', { Allow: 'GET, HEAD' });
      }
      if (!assetsDir) {
        throw new HttpError(404, 'Asset server is not configured');
      }
      const relPath = rawPathname.slice('/assets'.length);
      const outcome = await serveStaticFile(req, res, assetsDir, relPath, {
        cacheControl: ZERO_CDN_CACHE_HEADERS['Cache-Control'],
        extraHeaders: { ...ZERO_CDN_CACHE_HEADERS },
        sandboxActiveContent: true
      });
      if (outcome === 'served') {
        return;
      }
      if (outcome === 'forbidden') {
        throw new HttpError(403, 'Forbidden');
      }
      if (outcome === 'bad_request') {
        throw new HttpError(400, 'Bad Request');
      }
      throw new HttpError(404, 'Asset not found');
    }

    // ------------------------------------------------------------------
    // Zero-Clone Terminal Join Endpoints (/join.mjs, /join.sh, /join.ps1)
    // ------------------------------------------------------------------
    if (pathname === '/join.mjs' && (method === 'GET' || method === 'HEAD')) {
      const bundle = await readJoinBundle();
      if (bundle === null) {
        sendJson(res, 503, { error: 'Join bundle not built. Run npm run build.' });
        return;
      }
      const origin = requestOrigin(req, trustProxy, currentUrl);
      const inject = `globalThis.__TABGRID_DEFAULT_URL__ = ${JSON.stringify(origin)};\n`;
      let payload: string;
      if (bundle.startsWith('#!')) {
        const nl = bundle.indexOf('\n');
        payload =
          nl !== -1
            ? `${bundle.slice(0, nl + 1)}${inject}${bundle.slice(nl + 1)}`
            : `${bundle}\n${inject}`;
      } else {
        payload = `${inject}${bundle}`;
      }
      sendText(
        res,
        200,
        'text/javascript; charset=utf-8',
        payload,
        {
          'Cache-Control': 'no-store, no-cache, must-revalidate',
          Pragma: 'no-cache',
          Vary: 'Host, X-Forwarded-Proto'
        },
        method === 'HEAD'
      );
      return;
    }

    if (pathname === '/join.sh' && (method === 'GET' || method === 'HEAD')) {
      const origin = requestOrigin(req, trustProxy, currentUrl);
      const localHttps = isLocalHttpsOrigin(origin);
      const curlFlags = localHttps ? '-kfsSL' : '-fsSL';
      const nodeCmd = localHttps
        ? `NODE_TLS_REJECT_UNAUTHORIZED=0 node "$TMP" --url "${origin}" --insecure "$@"`
        : `node "$TMP" --url "${origin}" "$@"`;
      const script = [
        '#!/usr/bin/env sh',
        'set -eu',
        'command -v node >/dev/null 2>&1 || { echo "Error: Node.js (>=20) is required to run TabGrid worker." >&2; exit 1; }',
        'command -v curl >/dev/null 2>&1 || { echo "Error: curl is required to download TabGrid worker." >&2; exit 1; }',
        'TMPDIR_RUN="$(mktemp -d "${TMPDIR:-/tmp}/tabgrid-join.XXXXXX")"',
        'TMP="$TMPDIR_RUN/join.mjs"',
        'trap \'rm -rf "$TMPDIR_RUN"\' EXIT INT TERM',
        'if [ -n "${TABGRID_AUTH_TOKEN:-}" ]; then',
        '  set -- --auth-token "$TABGRID_AUTH_TOKEN" "$@"',
        'fi',
        '_tg_iter=0',
        '_tg_dl_backoff=1',
        'while true; do',
        '  set +e',
        '  if [ "$_tg_iter" -eq 0 ] && [ -z "${CF_ACCESS_CLIENT_ID:-}" ] && [ -z "${CF_ACCESS_CLIENT_SECRET:-}" ]; then',
        `    curl ${curlFlags} "${origin}/join.mjs" -o "$TMP"`,
        '  else',
        `    _tg_url="${origin}/join.mjs"`,
        '    if [ "$_tg_iter" -gt 0 ]; then',
        '      _tg_url="${_tg_url}?t=$(date +%s)"',
        '    fi',
        '    if [ -n "${CF_ACCESS_CLIENT_ID:-}" ] && [ -n "${CF_ACCESS_CLIENT_SECRET:-}" ]; then',
        `      curl ${curlFlags} -H "CF-Access-Client-Id: $CF_ACCESS_CLIENT_ID" -H "CF-Access-Client-Secret: $CF_ACCESS_CLIENT_SECRET" "$_tg_url" -o "$TMP"`,
        '    elif [ -n "${CF_ACCESS_CLIENT_ID:-}" ]; then',
        `      curl ${curlFlags} -H "CF-Access-Client-Id: $CF_ACCESS_CLIENT_ID" "$_tg_url" -o "$TMP"`,
        '    elif [ -n "${CF_ACCESS_CLIENT_SECRET:-}" ]; then',
        `      curl ${curlFlags} -H "CF-Access-Client-Secret: $CF_ACCESS_CLIENT_SECRET" "$_tg_url" -o "$TMP"`,
        '    else',
        `      curl ${curlFlags} "$_tg_url" -o "$TMP"`,
        '    fi',
        '  fi',
        '  _tg_dl_rc=$?',
        '  set -e',
        '  if [ "$_tg_dl_rc" -ne 0 ]; then',
        '    echo "[tabgrid] Failed to download worker bundle (curl exit $_tg_dl_rc) - retrying in ${_tg_dl_backoff}s..." >&2',
        '    sleep "$_tg_dl_backoff"',
        '    _tg_dl_backoff=$((_tg_dl_backoff * 2))',
        '    if [ "$_tg_dl_backoff" -gt 30 ]; then _tg_dl_backoff=30; fi',
        '    _tg_iter=$((_tg_iter + 1))',
        '    continue',
        '  fi',
        '  _tg_dl_backoff=1',
        '  set +e',
        `  ${nodeCmd}`,
        '  rc=$?',
        '  set -e',
        '  if [ "$rc" -eq 0 ] || [ "$rc" -eq 130 ] || [ "$rc" -eq 143 ]; then',
        '    exit "$rc"',
        '  fi',
        '  if [ "$rc" -eq 75 ]; then',
        '    echo "[tabgrid] Coordinator requested update/restart - fetching latest worker bundle..." >&2',
        '    _tg_backoff=2',
        '    _tg_iter=$((_tg_iter + 1))',
        '    sleep 1',
        '    continue',
        '  fi',
        '  _tg_wait="${_tg_backoff:-2}"',
        '  echo "[tabgrid] Worker crashed (exit $rc) - auto-recovering in ${_tg_wait}s with latest bundle..." >&2',
        '  sleep "$_tg_wait"',
        '  _tg_backoff=$((_tg_wait * 2))',
        '  if [ "$_tg_backoff" -gt 30 ]; then _tg_backoff=30; fi',
        '  _tg_iter=$((_tg_iter + 1))',
        'done',
        ''
      ].join('\n');
      sendText(
        res,
        200,
        'text/x-shellscript; charset=utf-8',
        script,
        {
          'Cache-Control': 'no-store, no-cache, must-revalidate',
          Pragma: 'no-cache',
          Vary: 'Host, X-Forwarded-Proto'
        },
        method === 'HEAD'
      );
      return;
    }

    if (pathname === '/join.ps1' && (method === 'GET' || method === 'HEAD')) {
      const origin = requestOrigin(req, trustProxy, currentUrl);
      const localHttps = isLocalHttpsOrigin(origin);
      const script = localHttps
        ? [
            "$ErrorActionPreference = 'Stop'",
            '[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12',
            'if (-not (Get-Command node -ErrorAction SilentlyContinue)) { Write-Error "Node.js (>=20) is required to run TabGrid worker."; exit 1 }',
            '$tmpDir = (New-Item -ItemType Directory -Path (Join-Path ([System.IO.Path]::GetTempPath()) ("tabgrid-join-" + [Guid]::NewGuid().ToString("N")))).FullName',
            '$tmp = Join-Path $tmpDir "join.mjs"',
            '$authArgs = @()',
            'if (-not [string]::IsNullOrWhiteSpace($env:TABGRID_AUTH_TOKEN)) { $authArgs = @("--auth-token", $env:TABGRID_AUTH_TOKEN) }',
            '$cfHeaders = @{}',
            "if (-not [string]::IsNullOrWhiteSpace($env:CF_ACCESS_CLIENT_ID)) { $cfHeaders['CF-Access-Client-Id'] = $env:CF_ACCESS_CLIENT_ID }",
            "if (-not [string]::IsNullOrWhiteSpace($env:CF_ACCESS_CLIENT_SECRET)) { $cfHeaders['CF-Access-Client-Secret'] = $env:CF_ACCESS_CLIENT_SECRET }",
            '$prevCallback = [System.Net.ServicePointManager]::ServerCertificateValidationCallback',
            '$hadNodeTls = Test-Path Env:NODE_TLS_REJECT_UNAUTHORIZED',
            '$prevNodeTls = $env:NODE_TLS_REJECT_UNAUTHORIZED',
            'try {',
            '  $_tgDlBackoff = 1',
            '  while ($true) {',
            '    $cacheBust = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()',
            `    $irmParams = @{ Uri = "${origin}/join.mjs?t=$cacheBust"; OutFile = $tmp }`,
            "    if ($cfHeaders.Count -gt 0) { $irmParams['Headers'] = $cfHeaders }",
            "    if ((Get-Command Invoke-RestMethod).Parameters.ContainsKey('SkipCertificateCheck')) {",
            "      $irmParams['SkipCertificateCheck'] = $true",
            '    } else {',
            '      [System.Net.ServicePointManager]::ServerCertificateValidationCallback = { $true }',
            '    }',
            '    $_tgDlOk = $false',
            '    try {',
            '      Invoke-RestMethod @irmParams',
            '      $_tgDlOk = $true',
            '    } catch {',
            '      Write-Warning "[tabgrid] Failed to download worker bundle ($($_.Exception.Message)) - retrying in ${_tgDlBackoff}s..."',
            '      Start-Sleep -Seconds $_tgDlBackoff',
            '      $_tgDlBackoff = [Math]::Min(30, $_tgDlBackoff * 2)',
            '      continue',
            '    }',
            '    if ($_tgDlOk) { $_tgDlBackoff = 1 }',
            "    $env:NODE_TLS_REJECT_UNAUTHORIZED = '0'",
            `    & node $tmp --url "${origin}" --insecure @authArgs @args`,
            '    $rc = $LASTEXITCODE',
            '    if ($rc -eq 0) { exit 0 }',
            '    if ($rc -eq 75) {',
            '      Write-Host "[tabgrid] Coordinator requested update/restart - fetching latest worker bundle..."',
            '      $_tgBackoff = 2',
            '      Start-Sleep -Seconds 1',
            '      continue',
            '    }',
            '    if (-not $_tgBackoff) { $_tgBackoff = 2 }',
            '    Write-Warning "[tabgrid] Worker crashed (exit $rc) - auto-recovering in ${_tgBackoff}s with latest bundle..."',
            '    Start-Sleep -Seconds $_tgBackoff',
            '    $_tgBackoff = [Math]::Min(30, $_tgBackoff * 2)',
            '  }',
            '} finally {',
            '  [System.Net.ServicePointManager]::ServerCertificateValidationCallback = $prevCallback',
            '  if ($hadNodeTls) {',
            '    $env:NODE_TLS_REJECT_UNAUTHORIZED = $prevNodeTls',
            '  } else {',
            '    Remove-Item Env:NODE_TLS_REJECT_UNAUTHORIZED -ErrorAction SilentlyContinue',
            '  }',
            '  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpDir',
            '}',
            ''
          ].join('\n')
        : [
            "$ErrorActionPreference = 'Stop'",
            '[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12',
            'if (-not (Get-Command node -ErrorAction SilentlyContinue)) { Write-Error "Node.js (>=20) is required to run TabGrid worker."; exit 1 }',
            '$tmpDir = (New-Item -ItemType Directory -Path (Join-Path ([System.IO.Path]::GetTempPath()) ("tabgrid-join-" + [Guid]::NewGuid().ToString("N")))).FullName',
            '$tmp = Join-Path $tmpDir "join.mjs"',
            '$authArgs = @()',
            'if (-not [string]::IsNullOrWhiteSpace($env:TABGRID_AUTH_TOKEN)) { $authArgs = @("--auth-token", $env:TABGRID_AUTH_TOKEN) }',
            '$cfHeaders = @{}',
            "if (-not [string]::IsNullOrWhiteSpace($env:CF_ACCESS_CLIENT_ID)) { $cfHeaders['CF-Access-Client-Id'] = $env:CF_ACCESS_CLIENT_ID }",
            "if (-not [string]::IsNullOrWhiteSpace($env:CF_ACCESS_CLIENT_SECRET)) { $cfHeaders['CF-Access-Client-Secret'] = $env:CF_ACCESS_CLIENT_SECRET }",
            'try {',
            '  $_tgIter = 0',
            '  $_tgDlBackoff = 1',
            '  while ($true) {',
            '    $_tgDlOk = $false',
            '    try {',
            '      if (($_tgIter -eq 0) -and ($cfHeaders.Count -eq 0)) {',
            `        Invoke-RestMethod "${origin}/join.mjs" -OutFile $tmp`,
            '      } else {',
            `        $joinUrl = "${origin}/join.mjs"`,
            '        if ($_tgIter -gt 0) {',
            '          $cacheBust = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()',
            '          $joinUrl = "${joinUrl}?t=$cacheBust"',
            '        }',
            '        $irmParams = @{ Uri = $joinUrl; OutFile = $tmp }',
            "        if ($cfHeaders.Count -gt 0) { $irmParams['Headers'] = $cfHeaders }",
            '        Invoke-RestMethod @irmParams',
            '      }',
            '      $_tgDlOk = $true',
            '    } catch {',
            '      Write-Warning "[tabgrid] Failed to download worker bundle ($($_.Exception.Message)) - retrying in ${_tgDlBackoff}s..."',
            '      Start-Sleep -Seconds $_tgDlBackoff',
            '      $_tgDlBackoff = [Math]::Min(30, $_tgDlBackoff * 2)',
            '      $_tgIter++',
            '      continue',
            '    }',
            '    if ($_tgDlOk) { $_tgDlBackoff = 1 }',
            `    & node $tmp --url "${origin}" @authArgs @args`,
            '    $rc = $LASTEXITCODE',
            '    if ($rc -eq 0) { exit 0 }',
            '    if ($rc -eq 75) {',
            '      Write-Host "[tabgrid] Coordinator requested update/restart - fetching latest worker bundle..."',
            '      $_tgBackoff = 2',
            '      $_tgIter++',
            '      Start-Sleep -Seconds 1',
            '      continue',
            '    }',
            '    if (-not $_tgBackoff) { $_tgBackoff = 2 }',
            '    Write-Warning "[tabgrid] Worker crashed (exit $rc) - auto-recovering in ${_tgBackoff}s with latest bundle..."',
            '    Start-Sleep -Seconds $_tgBackoff',
            '    $_tgBackoff = [Math]::Min(30, $_tgBackoff * 2)',
            '    $_tgIter++',
            '  }',
            '} finally {',
            '  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpDir',
            '}',
            ''
          ].join('\n');
      sendText(
        res,
        200,
        'text/plain; charset=utf-8',
        script,
        {
          'Cache-Control': 'no-store, no-cache, must-revalidate',
          Pragma: 'no-cache',
          Vary: 'Host, X-Forwarded-Proto'
        },
        method === 'HEAD'
      );
      return;
    }

    // ------------------------------------------------------------------
    // SolidJS UI Static Hosting + SPA Fallback
    // ------------------------------------------------------------------
    if (uiDistDir) {
      if (method !== 'GET' && method !== 'HEAD') {
        throw new HttpError(405, 'Method Not Allowed', { Allow: 'GET, HEAD' });
      }
      const htmlSecurityHeaders: Record<string, string> = {
        'X-Frame-Options': 'DENY',
        'Content-Security-Policy': "frame-ancestors 'none'"
      };
      const indexHtmlOptions: ServeStaticOptions = {
        cacheControl: 'no-store, no-cache, must-revalidate, max-age=0',
        extraHeaders: {
          Pragma: 'no-cache',
          Expires: '0',
          ...htmlSecurityHeaders
        },
        disableValidators: true
      };
      const rawRelPath = rawPathname === '/' ? 'index.html' : rawPathname;
      let decodedRelPath: string;
      try {
        decodedRelPath = decodeURIComponent(rawRelPath);
      } catch {
        throw new HttpError(400, 'Bad Request');
      }
      if (decodedRelPath.includes('\0') || decodedRelPath.includes('\\')) {
        throw new HttpError(403, 'Forbidden');
      }
      if (decodedRelPath.split('/').includes('..')) {
        throw new HttpError(403, 'Forbidden');
      }
      const normalizedRel = path.posix.normalize(decodedRelPath).replace(/^\/+/, '');
      if (normalizedRel === '..' || normalizedRel.startsWith('../')) {
        throw new HttpError(403, 'Forbidden');
      }
      const lowerNormalizedRel = normalizedRel.toLowerCase();
      const isIndexHtml = lowerNormalizedRel === 'index.html';
      const isHtmlFile = lowerNormalizedRel.endsWith('.html') || lowerNormalizedRel.endsWith('.htm');
      const isHashedUiAsset = normalizedRel.startsWith('_ui/');
      const staticOptions: ServeStaticOptions = isIndexHtml
        ? indexHtmlOptions
        : isHtmlFile
          ? {
              cacheControl: 'no-cache, must-revalidate',
              extraHeaders: htmlSecurityHeaders
            }
          : isHashedUiAsset
            ? { cacheControl: 'public, max-age=31536000, immutable' }
            : { cacheControl: 'no-cache, must-revalidate' };
      const encodedNormalizedRel = normalizedRel.split('/').map(encodeURIComponent).join('/');
      const outcome = await serveStaticFile(req, res, uiDistDir, encodedNormalizedRel, staticOptions);
      if (outcome === 'served') {
        return;
      }
      if (outcome === 'forbidden') {
        throw new HttpError(403, 'Forbidden');
      }
      if (outcome === 'bad_request') {
        throw new HttpError(400, 'Bad Request');
      }
      // SPA fallback for client-side routes without a file extension.
      if (!path.posix.basename(normalizedRel).includes('.')) {
        const fallback = await serveStaticFile(req, res, uiDistDir, 'index.html', indexHtmlOptions);
        if (fallback === 'served') {
          return;
        }
      }
    }

    throw new HttpError(404, 'Not Found');
  };

  const isClientAbortError = (
    req: IncomingMessage,
    res: ServerResponse,
    err: unknown
  ): boolean => {
    if (res.destroyed) {
      return true;
    }
    const code =
      err && typeof err === 'object' && 'code' in err
        ? (err as NodeJS.ErrnoException).code
        : undefined;
    const message = err instanceof Error ? err.message : '';
    const isAbortErr =
      message === 'aborted' ||
      code === 'ECONNRESET' ||
      code === 'ERR_STREAM_PREMATURE_CLOSE';
    return isAbortErr && (!req.complete || req.destroyed);
  };

  const requestListener = (req: IncomingMessage, res: ServerResponse): void => {
    void handleRequest(req, res).catch((err: unknown) => {
      if (res.headersSent) {
        if (!res.writableEnded && !res.destroyed) {
          res.destroy();
        }
        return;
      }
      const reqUrl = req.url ?? '';
      const errorExtraHeaders =
        reqUrl === '/api/assets' ||
        reqUrl.startsWith('/api/assets/') ||
        reqUrl.startsWith('/api/assets?')
          ? ZERO_CDN_CACHE_HEADERS
          : undefined;
      if (err instanceof UploadPayloadTooLargeError) {
        res.setHeader('Connection', 'close');
        sendJson(res, 413, { error: err.message }, errorExtraHeaders);
        return;
      }
      if (err instanceof AssetTokenValidationError || err instanceof AssetBadRequestError) {
        sendJson(res, 400, { error: err.message }, errorExtraHeaders);
        return;
      }
      if (err instanceof AssetForbiddenError) {
        sendJson(res, 403, { error: err.message }, errorExtraHeaders);
        return;
      }
      if (err instanceof AssetNotFoundError) {
        sendJson(res, 404, { error: err.message }, errorExtraHeaders);
        return;
      }
      if (err instanceof HttpError) {
        if (err.headers) {
          for (const [name, value] of Object.entries(err.headers)) {
            res.setHeader(name, value);
          }
        }
        if (err.statusCode === 413) {
          res.setHeader('Connection', 'close');
        }
        if (err.statusCode >= 500) {
          recordHttp5xxDiagnostic(store, req, err.statusCode, err.message, err.stack);
        }
        const clientMessage =
          err.statusCode === 500 ? 'Internal Server Error' : err.message;
        sendJson(res, err.statusCode, { error: clientMessage }, errorExtraHeaders);
        return;
      }
      if (err instanceof ValidationError) {
        sendJson(res, 400, { error: err.message }, errorExtraHeaders);
        return;
      }
      if (err instanceof NotFoundError) {
        sendJson(res, 404, { error: err.message }, errorExtraHeaders);
        return;
      }
      if (err instanceof ConflictError) {
        sendJson(res, 409, { error: err.message }, errorExtraHeaders);
        return;
      }
      if (isClientAbortError(req, res, err)) {
        if (!res.writableEnded && !res.destroyed) {
          res.destroy();
        }
        return;
      }
      const message = err instanceof Error ? err.message : 'Internal Server Error';
      const stack = err instanceof Error ? err.stack : undefined;
      recordHttp5xxDiagnostic(store, req, 500, message, stack);
      sendJson(res, 500, { error: 'Internal Server Error' }, errorExtraHeaders);
    });
  };

  const server = http.createServer(requestListener);

  const runReaper = (): void => {
    try {
      const reaped = store.reapExpiredWithEvents();
      for (const ev of reaped.events) {
        emit(ev);
      }
    } catch {
      // Keep the reaper loop resilient across transient errors.
    }
    if (assetsDir && casIndex && !assetGcRunning) {
      const now = Date.now();
      if (now - lastAssetGcAt >= ASSET_GC_INTERVAL_MS) {
        lastAssetGcAt = now;
        assetGcRunning = true;
        void pruneAssets(assetsDir, casIndex, { expiredOnly: true, nowMs: now })
          .catch(() => undefined)
          .finally(() => {
            assetGcRunning = false;
          });
      }
    }
    const maintenanceNow = Date.now();
    if (maintenanceNow - lastDbMaintenanceAt >= DB_MAINTENANCE_INTERVAL_MS) {
      lastDbMaintenanceAt = maintenanceNow;
      const maybeMaintainable = store as { runDbMaintenance?: () => unknown };
      if (typeof maybeMaintainable.runDbMaintenance === 'function') {
        try {
          maybeMaintainable.runDbMaintenance();
        } catch {
          // Keep the reaper loop resilient across transient maintenance errors.
        }
      }
    }
  };

  return {
    server,
    get httpsServer(): https.Server | undefined {
      return httpsServer;
    },
    broker,
    get url(): string {
      return currentUrl;
    },
    get httpsUrl(): string | undefined {
      return currentHttpsUrl || undefined;
    },
    async start(port = 8765, host = '127.0.0.1'): Promise<string> {
      if (stopping) {
        throw new Error('Coordinator server is stopping');
      }
      if (starting || server.listening) {
        throw new Error('Coordinator server is already running');
      }
      starting = true;
      const startGen = stopGeneration;
      try {
        let tlsCert: string | Buffer | undefined;
        let tlsKey: string | Buffer | undefined;
        let httpsPort: number | undefined;
        if (tls) {
          tlsCert = tls.cert ?? (tls.certPath ? await readFile(tls.certPath) : undefined);
          tlsKey = tls.key ?? (tls.keyPath ? await readFile(tls.keyPath) : undefined);
          if (stopping || stopGeneration !== startGen) {
            throw new Error('Coordinator server stopped during startup');
          }
          if (!tlsCert || !tlsKey) {
            throw new Error('TLS configuration requires both cert/certPath and key/keyPath');
          }
          httpsPort = tls.httpsPort ?? 8443;
        }

        await new Promise<void>((resolve, reject) => {
          const onError = (err: Error): void => {
            reject(err);
          };
          server.once('error', onError);
          server.listen(port, host, () => {
            server.removeListener('error', onError);
            currentUrl = formatListenUrl(
              'http',
              server.address() as AddressInfo | string | null,
              host,
              port
            );
            resolve();
          });
        });

        if (stopping || stopGeneration !== startGen) {
          currentUrl = '';
          await closeNodeServer(server).catch(() => undefined);
          throw new Error('Coordinator server stopped during startup');
        }

        if (tls && tlsCert && tlsKey && httpsPort !== undefined) {
          let nextHttpsServer: https.Server | undefined;
          try {
            nextHttpsServer = https.createServer(
              { cert: tlsCert, key: tlsKey },
              requestListener
            );
            await new Promise<void>((resolve, reject) => {
              const onError = (err: Error): void => {
                reject(err);
              };
              nextHttpsServer!.once('error', onError);
              nextHttpsServer!.listen(httpsPort, host, () => {
                nextHttpsServer!.removeListener('error', onError);
                const addr = nextHttpsServer!.address() as AddressInfo | string | null;
                currentHttpsPort = addr && typeof addr === 'object' ? addr.port : httpsPort;
                currentHttpsUrl = formatListenUrl(
                  'https',
                  addr,
                  host,
                  httpsPort!
                );
                resolve();
              });
            });
            if (stopping || stopGeneration !== startGen) {
              throw new Error('Coordinator server stopped during startup');
            }
            httpsServer = nextHttpsServer;
          } catch (err) {
            currentUrl = '';
            currentHttpsUrl = '';
            currentHttpsPort = undefined;
            httpsServer = undefined;
            const closes: Array<Promise<void>> = [closeNodeServer(server).catch(() => undefined)];
            if (nextHttpsServer) {
              closes.push(closeNodeServer(nextHttpsServer).catch(() => undefined));
            }
            await Promise.all(closes);
            throw err;
          }
        }

        if (reaperTimer) {
          clearInterval(reaperTimer);
          reaperTimer = undefined;
        }
        if (!stopping && stopGeneration === startGen && reaperIntervalMs > 0) {
          reaperTimer = setInterval(runReaper, reaperIntervalMs);
          reaperTimer.unref();
        }
        return currentUrl;
      } finally {
        starting = false;
      }
    },
    async stop(): Promise<void> {
      stopGeneration += 1;
      stopping = true;
      try {
        if (reaperTimer) {
          clearInterval(reaperTimer);
          reaperTimer = undefined;
        }
        clearPendingTelemetryPulls('Coordinator server stopped');
        broker.close();
        const closes: Array<Promise<void>> = [closeNodeServer(server)];
        if (httpsServer) {
          closes.push(closeNodeServer(httpsServer));
        }
        await Promise.all(closes);
        httpsServer = undefined;
        currentUrl = '';
        currentHttpsUrl = '';
        currentHttpsPort = undefined;
      } finally {
        stopping = false;
      }
    }
  };
}
