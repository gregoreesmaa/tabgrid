import { createCipheriv, createHmac, randomBytes, randomUUID, timingSafeEqual } from 'node:crypto';
import {
  chmodSync,
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  unlinkSync,
  writeFileSync
} from 'node:fs';
import type { IncomingMessage } from 'node:http';
import path from 'node:path';

export const ASSET_CAP_TOKEN_PREFIX = 'tgcap_v1.';
const DEFAULT_TOKEN_TTL_MS = 3_600_000;
const MIN_TOKEN_TTL_MS = 1_000;
const MAX_TOKEN_TTL_MS = 24 * 3_600_000;
const SHA256_HEX_RE = /^[a-f0-9]{64}$/;
const BASE64URL_RE = /^[A-Za-z0-9_-]+$/;
const ENVELOPE_MAGIC = Buffer.from('TGE1', 'ascii');
const PROXY_HEADERS = [
  'cf-connecting-ip',
  'cf-ray',
  'x-forwarded-for',
  'forwarded',
  'true-client-ip'
] as const;

export interface AssetTokenClaims {
  v: 1;
  jti: string;
  jobId: string;
  iat: number;
  exp: number;
  readSha256s?: string[];
  readPaths?: string[];
  allowUpload?: boolean;
  maxUploadBytes?: number;
  encKeyId?: string;
}

export interface MintAssetTokenRequest {
  jobId: string;
  ttlMs?: number;
  readSha256s?: string[];
  readPaths?: string[];
  allowUpload?: boolean;
  maxUploadBytes?: number;
  encrypt?: boolean;
}

export interface MintAssetTokenResult {
  token: string;
  expiresAt: number;
  encKeyId?: string;
  /** Standard RFC 4648 base64-encoded 32-byte AES-256-GCM envelope key. */
  aesKeyB64?: string;
}

export type VerifyAssetTokenResult =
  | { ok: true; claims: AssetTokenClaims }
  | { ok: false; error: string };

export class AssetTokenValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'AssetTokenValidationError';
  }
}

interface StoredEncryptionKey {
  key: Buffer;
  exp: number;
  jobId: string;
}

/**
 * Normalizes a capability-scoped asset path by stripping leading slashes and
 * rejecting traversal segments (".."), backslashes, null bytes, or empty paths.
 */
export function normalizeCapabilityAssetPath(
  rawPath: string
): { ok: true; path: string } | { ok: false; error: string } {
  if (typeof rawPath !== 'string' || rawPath.length === 0) {
    return { ok: false, error: 'Asset path must be a non-empty string' };
  }
  if (rawPath.includes('\0') || rawPath.includes('\\') || rawPath.includes('..')) {
    return {
      ok: false,
      error: 'Asset path must not contain "..", backslashes, or null bytes'
    };
  }
  const stripped = rawPath.replace(/^\/+/, '');
  const normalized = path.posix.normalize(stripped).replace(/^\/+/, '');
  if (normalized.length === 0 || normalized === '.' || normalized.includes('..')) {
    return { ok: false, error: 'Asset path must resolve to a valid relative path' };
  }
  return { ok: true, path: normalized };
}

export interface AssetTokenServiceOptions {
  secret?: string;
  previousSecret?: string;
  secrets?: string[];
  secretFilePath?: string;
}

export type AssetTokenSecretSource = 'explicit' | 'env' | 'file' | 'ephemeral';

function dedupeSecrets(secrets: readonly string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of secrets) {
    if (typeof raw !== 'string') {
      continue;
    }
    const trimmed = raw.trim();
    if (trimmed.length > 0 && !seen.has(trimmed)) {
      seen.add(trimmed);
      out.push(trimmed);
    }
  }
  return out;
}

function readPersistentHmacSecrets(filePath: string): string[] {
  const raw = readFileSync(filePath, 'utf8').trim();
  if (raw.length === 0) {
    throw new Error(`Asset token secret file is empty: ${filePath}`);
  }
  if (raw.startsWith('{')) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new Error(`Invalid JSON in asset token secret file ${filePath}: ${msg}`);
    }
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
      throw new Error(`Asset token secret file JSON must be an object: ${filePath}`);
    }
    const obj = parsed as Record<string, unknown>;
    if (typeof obj.current !== 'string' || obj.current.trim().length === 0) {
      throw new Error(`Asset token secret file JSON must contain a non-empty "current" string: ${filePath}`);
    }
    const secrets: string[] = [obj.current.trim()];
    if (obj.previous !== undefined && obj.previous !== null) {
      if (typeof obj.previous === 'string') {
        const prev = obj.previous.trim();
        if (prev.length > 0) {
          secrets.push(prev);
        }
      } else if (Array.isArray(obj.previous)) {
        for (const entry of obj.previous) {
          if (typeof entry !== 'string') {
            throw new Error(`Asset token secret file "previous" array entries must be strings: ${filePath}`);
          }
          const prev = entry.trim();
          if (prev.length > 0) {
            secrets.push(prev);
          }
        }
      } else {
        throw new Error(`Asset token secret file "previous" field must be a string or string array: ${filePath}`);
      }
    }
    return dedupeSecrets(secrets);
  }

  const lines = raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !line.startsWith('#'));
  const deduped = dedupeSecrets(lines);
  if (deduped.length === 0) {
    throw new Error(`Asset token secret file contains no non-empty secrets: ${filePath}`);
  }
  return deduped;
}

/**
 * Loads persistent HMAC asset capability token secrets from `filePath`, or
 * atomically creates a new 32-byte random hex secret at `filePath` (mode 0600)
 * when the file does not yet exist.
 */
export function loadOrCreatePersistentHmacSecrets(filePath: string): string[] {
  const targetPath = typeof filePath === 'string' ? filePath.trim() : '';
  if (targetPath.length === 0) {
    throw new Error('Asset token secret file path must be a non-empty string');
  }
  if (existsSync(targetPath)) {
    return readPersistentHmacSecrets(targetPath);
  }

  mkdirSync(path.dirname(targetPath), { recursive: true, mode: 0o700 });
  const generated = randomBytes(32).toString('hex');
  const tmpPath = `${targetPath}.tmp-${randomUUID()}`;
  try {
    writeFileSync(tmpPath, `${generated}\n`, { encoding: 'utf8', mode: 0o600 });
    try {
      chmodSync(tmpPath, 0o600);
    } catch {
      // Best-effort on filesystems without POSIX chmod semantics.
    }
    try {
      renameSync(tmpPath, targetPath);
    } catch (err) {
      try {
        if (existsSync(tmpPath)) {
          unlinkSync(tmpPath);
        }
      } catch {
        // Ignore temp file cleanup errors.
      }
      if (existsSync(targetPath)) {
        return readPersistentHmacSecrets(targetPath);
      }
      throw err;
    }
  } catch (err) {
    try {
      if (existsSync(tmpPath)) {
        unlinkSync(tmpPath);
      }
    } catch {
      // Ignore temp file cleanup errors.
    }
    throw err;
  }
  return [generated];
}

/**
 * Manages scoped per-job HMAC-SHA256 capability tokens and ephemeral in-memory
 * AES-256-GCM envelope keys (never persisted to disk or SQLite).
 */
export class AssetTokenService {
  readonly secretSource: AssetTokenSecretSource;
  private readonly secrets: Buffer[];
  private readonly encryptionKeys = new Map<string, StoredEncryptionKey>();

  constructor(opts: AssetTokenServiceOptions = {}) {
    let resolved: string[] = [];
    let source: AssetTokenSecretSource = 'ephemeral';

    if (Array.isArray(opts.secrets)) {
      const explicitList = dedupeSecrets(opts.secrets);
      if (explicitList.length > 0) {
        resolved = explicitList;
        source = 'explicit';
      }
    }

    if (resolved.length === 0 && typeof opts.secret === 'string' && opts.secret.trim().length > 0) {
      const explicitPair: string[] = [opts.secret];
      if (typeof opts.previousSecret === 'string' && opts.previousSecret.trim().length > 0) {
        explicitPair.push(opts.previousSecret);
      }
      resolved = dedupeSecrets(explicitPair);
      source = 'explicit';
    }

    if (resolved.length === 0) {
      const envSecretRaw =
        typeof process.env.TABGRID_ASSET_TOKEN_SECRET === 'string'
          ? process.env.TABGRID_ASSET_TOKEN_SECRET.trim()
          : '';
      const envPrevRaw =
        typeof process.env.TABGRID_ASSET_TOKEN_PREVIOUS_SECRET === 'string'
          ? process.env.TABGRID_ASSET_TOKEN_PREVIOUS_SECRET.trim()
          : '';
      if (envSecretRaw.length > 0) {
        const envList =
          envPrevRaw.length > 0
            ? dedupeSecrets([envSecretRaw, envPrevRaw])
            : dedupeSecrets(envSecretRaw.split(','));
        if (envList.length > 0) {
          resolved = envList;
          source = 'env';
        }
      }
    }

    if (resolved.length === 0) {
      const optFile =
        typeof opts.secretFilePath === 'string' && opts.secretFilePath.trim().length > 0
          ? opts.secretFilePath.trim()
          : undefined;
      const envFileRaw = process.env.TABGRID_ASSET_TOKEN_SECRET_FILE;
      const envFile =
        typeof envFileRaw === 'string' && envFileRaw.trim().length > 0
          ? envFileRaw.trim()
          : undefined;
      const secretFile = optFile ?? envFile;
      if (secretFile !== undefined) {
        resolved = dedupeSecrets(loadOrCreatePersistentHmacSecrets(secretFile));
        source = 'file';
      }
    }

    this.secretSource = source;
    this.secrets =
      resolved.length > 0 ? resolved.map((s) => Buffer.from(s, 'utf8')) : [randomBytes(32)];
  }

  /**
   * Purges expired in-memory AES-256-GCM keys and zeroes their buffers.
   */
  purgeExpired(nowMs = Date.now()): number {
    let removed = 0;
    for (const [id, entry] of this.encryptionKeys.entries()) {
      if (nowMs >= entry.exp) {
        entry.key.fill(0);
        this.encryptionKeys.delete(id);
        removed += 1;
      }
    }
    return removed;
  }

  mint(req: MintAssetTokenRequest, nowMs = Date.now()): MintAssetTokenResult {
    this.purgeExpired(nowMs);

    if (typeof req.jobId !== 'string' || req.jobId.trim().length === 0) {
      throw new AssetTokenValidationError('Field "jobId" must be a non-empty string');
    }
    const jobId = req.jobId.trim();
    if (jobId.length > 256 || /[\x00-\x1f\x7f]/.test(jobId)) {
      throw new AssetTokenValidationError('Field "jobId" contains invalid characters or exceeds 256 chars');
    }

    let ttlMs = DEFAULT_TOKEN_TTL_MS;
    if (req.ttlMs !== undefined) {
      if (typeof req.ttlMs !== 'number' || !Number.isFinite(req.ttlMs)) {
        throw new AssetTokenValidationError('Field "ttlMs" must be a finite number');
      }
      ttlMs = Math.max(MIN_TOKEN_TTL_MS, Math.min(MAX_TOKEN_TTL_MS, Math.floor(req.ttlMs)));
    }

    let readSha256s: string[] | undefined;
    if (req.readSha256s !== undefined) {
      if (!Array.isArray(req.readSha256s)) {
        throw new AssetTokenValidationError('Field "readSha256s" must be an array of SHA-256 hex strings');
      }
      const seen = new Set<string>();
      for (const item of req.readSha256s) {
        if (typeof item !== 'string') {
          throw new AssetTokenValidationError('Each entry in "readSha256s" must be a string');
        }
        const normalized = item.trim().toLowerCase();
        if (!SHA256_HEX_RE.test(normalized)) {
          throw new AssetTokenValidationError(`Invalid SHA-256 digest in "readSha256s": "${item}"`);
        }
        seen.add(normalized);
      }
      readSha256s = Array.from(seen);
    }

    let readPaths: string[] | undefined;
    if (req.readPaths !== undefined) {
      if (!Array.isArray(req.readPaths)) {
        throw new AssetTokenValidationError('Field "readPaths" must be an array of relative asset paths');
      }
      const seen = new Set<string>();
      for (const item of req.readPaths) {
        const res = normalizeCapabilityAssetPath(item);
        if (!res.ok) {
          throw new AssetTokenValidationError(res.error);
        }
        seen.add(res.path);
      }
      readPaths = Array.from(seen);
    }

    if (req.allowUpload !== undefined && typeof req.allowUpload !== 'boolean') {
      throw new AssetTokenValidationError('Field "allowUpload" must be a boolean');
    }

    let maxUploadBytes: number | undefined;
    if (req.maxUploadBytes !== undefined) {
      if (
        typeof req.maxUploadBytes !== 'number' ||
        !Number.isFinite(req.maxUploadBytes) ||
        !Number.isSafeInteger(req.maxUploadBytes) ||
        req.maxUploadBytes < 1
      ) {
        throw new AssetTokenValidationError('Field "maxUploadBytes" must be a positive safe integer');
      }
      maxUploadBytes = req.maxUploadBytes;
    }

    if (req.encrypt !== undefined && typeof req.encrypt !== 'boolean') {
      throw new AssetTokenValidationError('Field "encrypt" must be a boolean');
    }

    const exp = nowMs + ttlMs;
    let encKeyId: string | undefined;
    let aesKeyB64: string | undefined;
    if (req.encrypt === true) {
      encKeyId = randomUUID();
      const key = randomBytes(32);
      this.encryptionKeys.set(encKeyId, {
        key,
        exp,
        jobId
      });
      aesKeyB64 = key.toString('base64');
    }

    const claims: AssetTokenClaims = {
      v: 1,
      jti: randomUUID(),
      jobId,
      iat: nowMs,
      exp,
      ...(readSha256s !== undefined ? { readSha256s } : {}),
      ...(readPaths !== undefined ? { readPaths } : {}),
      ...(req.allowUpload !== undefined ? { allowUpload: req.allowUpload } : {}),
      ...(maxUploadBytes !== undefined ? { maxUploadBytes } : {}),
      ...(encKeyId !== undefined ? { encKeyId } : {})
    };

    const payloadB64 = Buffer.from(JSON.stringify(claims), 'utf8').toString('base64url');
    const sigB64 = this.signPayload(payloadB64).toString('base64url');
    const token = `${ASSET_CAP_TOKEN_PREFIX}${payloadB64}.${sigB64}`;

    return {
      token,
      expiresAt: exp,
      ...(encKeyId !== undefined ? { encKeyId, aesKeyB64 } : {})
    };
  }

  verify(token: string, nowMs = Date.now()): VerifyAssetTokenResult {
    if (typeof token !== 'string' || !token.startsWith(ASSET_CAP_TOKEN_PREFIX)) {
      return { ok: false, error: 'Malformed capability token prefix' };
    }
    const rest = token.slice(ASSET_CAP_TOKEN_PREFIX.length);
    const dotIdx = rest.indexOf('.');
    if (dotIdx <= 0 || dotIdx === rest.length - 1 || rest.indexOf('.', dotIdx + 1) !== -1) {
      return { ok: false, error: 'Malformed capability token structure' };
    }
    const payloadB64 = rest.slice(0, dotIdx);
    const sigB64 = rest.slice(dotIdx + 1);
    if (!BASE64URL_RE.test(payloadB64) || !BASE64URL_RE.test(sigB64)) {
      return { ok: false, error: 'Malformed capability token encoding' };
    }

    const providedSig = Buffer.from(sigB64, 'base64url');
    const canonicalSigB64 = providedSig.toString('base64url') === sigB64;
    let matched = false;
    for (const secret of this.secrets) {
      const expectedSig = this.signPayloadWith(payloadB64, secret);
      if (
        providedSig.length === expectedSig.length &&
        timingSafeEqual(providedSig, expectedSig)
      ) {
        matched = true;
      }
    }
    if (!canonicalSigB64 || !matched) {
      return { ok: false, error: 'Invalid capability token signature' };
    }

    const payloadBytes = Buffer.from(payloadB64, 'base64url');
    if (payloadBytes.toString('base64url') !== payloadB64) {
      return { ok: false, error: 'Non-canonical capability token payload encoding' };
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(payloadBytes.toString('utf8'));
    } catch {
      return { ok: false, error: 'Invalid capability token payload JSON' };
    }
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
      return { ok: false, error: 'Invalid capability token claims object' };
    }

    const obj = parsed as Record<string, unknown>;
    if (obj.v !== 1) {
      return { ok: false, error: 'Unsupported capability token version' };
    }
    if (
      typeof obj.jti !== 'string' ||
      obj.jti.length === 0 ||
      typeof obj.jobId !== 'string' ||
      obj.jobId.length === 0 ||
      typeof obj.iat !== 'number' ||
      !Number.isFinite(obj.iat) ||
      typeof obj.exp !== 'number' ||
      !Number.isFinite(obj.exp)
    ) {
      return { ok: false, error: 'Missing required capability token claims' };
    }
    if (
      obj.readSha256s !== undefined &&
      (!Array.isArray(obj.readSha256s) || obj.readSha256s.some((s) => typeof s !== 'string'))
    ) {
      return { ok: false, error: 'Invalid readSha256s claim' };
    }
    if (
      obj.readPaths !== undefined &&
      (!Array.isArray(obj.readPaths) || obj.readPaths.some((p) => typeof p !== 'string'))
    ) {
      return { ok: false, error: 'Invalid readPaths claim' };
    }
    if (obj.allowUpload !== undefined && typeof obj.allowUpload !== 'boolean') {
      return { ok: false, error: 'Invalid allowUpload claim' };
    }
    if (
      obj.maxUploadBytes !== undefined &&
      (typeof obj.maxUploadBytes !== 'number' || !Number.isFinite(obj.maxUploadBytes) || obj.maxUploadBytes < 1)
    ) {
      return { ok: false, error: 'Invalid maxUploadBytes claim' };
    }
    if (obj.encKeyId !== undefined && typeof obj.encKeyId !== 'string') {
      return { ok: false, error: 'Invalid encKeyId claim' };
    }
    if (nowMs >= obj.exp) {
      return { ok: false, error: 'Capability token expired' };
    }

    return { ok: true, claims: obj as unknown as AssetTokenClaims };
  }

  getEncryptionKey(encKeyId: string, nowMs = Date.now()): Buffer | null {
    this.purgeExpired(nowMs);
    const entry = this.encryptionKeys.get(encKeyId);
    if (!entry || nowMs >= entry.exp) {
      return null;
    }
    return Buffer.from(entry.key);
  }

  private signPayload(payloadB64: string): Buffer {
    return this.signPayloadWith(payloadB64, this.secrets[0]!);
  }

  private signPayloadWith(payloadB64: string, secret: Buffer): Buffer {
    return createHmac('sha256', secret)
      .update(`${ASSET_CAP_TOKEN_PREFIX}${payloadB64}`, 'utf8')
      .digest();
  }
}

/**
 * Encrypts a plaintext byte slice with AES-256-GCM using a 12-byte random nonce
 * and AAD bound to `${jobId}:${sha256}:${start}-${end}`.
 * Wire format: `TGE1` (4B) || nonce (12B) || ciphertext || authTag (16B).
 */
export function encryptEnvelopeSlice(
  plaintext: Buffer,
  key: Buffer,
  jobId: string,
  sha256: string,
  start: number,
  end: number
): Buffer {
  if (key.length !== 32) {
    throw new Error('AES-256-GCM envelope key must be exactly 32 bytes');
  }
  const nonce = randomBytes(12);
  const cipher = createCipheriv('aes-256-gcm', key, nonce);
  const aad = Buffer.from(`${jobId}:${sha256}:${start}-${end}`, 'utf8');
  cipher.setAAD(aad);
  const ciphertext = Buffer.concat([cipher.update(plaintext), cipher.final()]);
  const authTag = cipher.getAuthTag();
  return Buffer.concat([ENVELOPE_MAGIC, nonce, ciphertext, authTag]);
}

/**
 * Returns true ONLY when the socket peer address is strictly loopback
 * AND no reverse-proxy / Cloudflare forwarding headers are present.
 */
export function isStrictLoopbackRequest(req: IncomingMessage): boolean {
  const remote = req.socket?.remoteAddress;
  if (remote !== '127.0.0.1' && remote !== '::1' && remote !== '::ffff:127.0.0.1') {
    return false;
  }
  for (const header of PROXY_HEADERS) {
    if (req.headers[header] !== undefined) {
      return false;
    }
  }
  return true;
}
