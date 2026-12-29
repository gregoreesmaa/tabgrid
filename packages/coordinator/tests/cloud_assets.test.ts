import { createDecipheriv, createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, open, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  ASSET_CAP_TOKEN_PREFIX,
  AssetTokenService,
  encryptEnvelopeSlice,
  loadOrCreatePersistentHmacSecrets
} from '../src/asset_tokens.js';
import { ZERO_CDN_CACHE_HEADERS } from '../src/assets.js';
import { createCoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';

function sha256Hex(data: Buffer | string): string {
  return createHash('sha256').update(data).digest('hex');
}

function decryptEnvelopeSlice(
  envelope: Buffer,
  key: Buffer,
  jobId: string,
  sha256: string,
  start: number,
  end: number
): Buffer {
  expect(envelope.length).toBeGreaterThanOrEqual(4 + 12 + 16);
  expect(envelope.subarray(0, 4).toString('ascii')).toBe('TGE1');
  const nonce = envelope.subarray(4, 16);
  const authTag = envelope.subarray(envelope.length - 16);
  const ciphertext = envelope.subarray(16, envelope.length - 16);
  const decipher = createDecipheriv('aes-256-gcm', key, nonce);
  decipher.setAAD(Buffer.from(`${jobId}:${sha256}:${start}-${end}`, 'utf8'));
  decipher.setAuthTag(authTag);
  return Buffer.concat([decipher.update(ciphertext), decipher.final()]);
}

function expectZeroCdnHeaders(headers: Headers, opts?: { is416?: boolean }): void {
  expect(headers.get('cache-control')).toBe(
    opts?.is416 ? 'no-store' : ZERO_CDN_CACHE_HEADERS['Cache-Control']
  );
  expect(headers.get('cdn-cache-control')).toBe('no-store');
  expect(headers.get('cloudflare-cdn-cache-control')).toBe('no-store');
  expect(headers.get('x-robots-tag')).toBe('noindex, noai, noimageai');
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function rawHttpRequest(
  baseUrl: string,
  method: string,
  rawPath: string,
  options?: {
    headers?: Record<string, string>;
    body?: Buffer | string;
  }
): Promise<{ statusCode: number; headers: http.IncomingHttpHeaders; body: Buffer }> {
  const target = new URL(baseUrl);
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        hostname: target.hostname,
        port: Number(target.port),
        method,
        path: rawPath,
        headers: options?.headers
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (chunk) => {
          chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
        });
        res.on('end', () => {
          resolve({
            statusCode: res.statusCode ?? 0,
            headers: res.headers,
            body: Buffer.concat(chunks)
          });
        });
      }
    );
    req.on('error', reject);
    if (options?.body !== undefined) {
      req.end(options.body);
    } else {
      req.end();
    }
  });
}

describe('Cloud asset data plane', () => {
  const cleanups: Array<() => Promise<void> | void> = [];

  afterEach(async () => {
    while (cleanups.length > 0) {
      const fn = cleanups.pop()!;
      await fn();
    }
  });

  async function setupServer(opts?: {
    authToken?: string;
    assetTokenSecret?: string;
    assetTokenPreviousSecret?: string;
    assetTokenSecretFile?: string;
    maxChunkPartBytes?: number;
    maxChunkedUploadBytes?: number;
    maxAssetUploadBytes?: number;
    corsOrigin?: string;
  }) {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-cloud-assets-'));
    const assetsDir = path.join(tmpDir, 'assets');
    const artifactsDir = path.join(tmpDir, 'artifacts');
    const externalDir = path.join(tmpDir, 'external');
    await mkdir(assetsDir, { recursive: true });
    await mkdir(artifactsDir, { recursive: true });
    await mkdir(externalDir, { recursive: true });

    const store = new GridStore(':memory:', { startupGraceMs: 0 });
    const server = createCoordinatorServer({
      store,
      assetsDir,
      artifactsDir,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0,
      ...(opts?.authToken !== undefined ? { authToken: opts.authToken } : {}),
      ...(opts?.assetTokenSecret !== undefined ? { assetTokenSecret: opts.assetTokenSecret } : {}),
      ...(opts?.assetTokenPreviousSecret !== undefined
        ? { assetTokenPreviousSecret: opts.assetTokenPreviousSecret }
        : {}),
      ...(opts?.assetTokenSecretFile !== undefined
        ? { assetTokenSecretFile: opts.assetTokenSecretFile }
        : {}),
      ...(opts?.maxChunkPartBytes !== undefined ? { maxChunkPartBytes: opts.maxChunkPartBytes } : {}),
      ...(opts?.maxChunkedUploadBytes !== undefined ? { maxChunkedUploadBytes: opts.maxChunkedUploadBytes } : {}),
      ...(opts?.maxAssetUploadBytes !== undefined ? { maxAssetUploadBytes: opts.maxAssetUploadBytes } : {}),
      ...(opts?.corsOrigin !== undefined ? { corsOrigin: opts.corsOrigin } : {})
    });

    cleanups.push(async () => {
      await server.stop();
      store.close();
      await rm(tmpDir, { recursive: true, force: true });
    });

    const url = await server.start(0, '127.0.0.1');
    return { url, store, tmpDir, assetsDir, artifactsDir, externalDir };
  }

  it('applies Zero-CDN-Cache headers across CAS, /assets/*, artifacts, and /api/assets/* JSON responses', async () => {
    const { url, store, assetsDir } = await setupServer({ corsOrigin: 'https://app.example' });

    // Static asset
    await writeFile(path.join(assetsDir, 'hello.bin'), '0123456789ABCDEF', 'utf8');
    const staticRes = await fetch(`${url}/assets/hello.bin`);
    expect(staticRes.status).toBe(200);
    expectZeroCdnHeaders(staticRes.headers);

    const staticRange = await fetch(`${url}/assets/hello.bin`, {
      headers: { Range: 'bytes=0-3' }
    });
    expect(staticRange.status).toBe(206);
    expectZeroCdnHeaders(staticRange.headers);

    const static416 = await fetch(`${url}/assets/hello.bin`, {
      headers: { Range: 'bytes=999-1000' }
    });
    expect(static416.status).toBe(416);
    expectZeroCdnHeaders(static416.headers, { is416: true });

    const staticEtag = staticRes.headers.get('etag')!;
    const static304 = await fetch(`${url}/assets/hello.bin`, {
      headers: { 'If-None-Match': staticEtag }
    });
    expect(static304.status).toBe(304);
    expectZeroCdnHeaders(static304.headers);

    // CAS asset upload & download (200/206/304/416/HEAD)
    const casPayload = Buffer.from('tabgrid-zero-cdn-cas-payload');
    const casUpload = await fetch(`${url}/api/assets`, {
      method: 'POST',
      body: casPayload
    });
    expect(casUpload.status).toBe(201);
    expectZeroCdnHeaders(casUpload.headers);
    const { sha256 } = (await casUpload.json()) as { sha256: string };

    const cas200 = await fetch(`${url}/api/assets/cas/${sha256}`);
    expect(cas200.status).toBe(200);
    expectZeroCdnHeaders(cas200.headers);
    expect(cas200.headers.get('etag')).toBe(`"${sha256}"`);
    expect(cas200.headers.get('x-tabgrid-sha256')).toBe(sha256);
    expect(cas200.headers.get('accept-ranges')).toBe('bytes');

    const cas206 = await fetch(`${url}/api/assets/cas/${sha256}`, {
      headers: { Range: 'bytes=0-6' }
    });
    expect(cas206.status).toBe(206);
    expectZeroCdnHeaders(cas206.headers);
    expect(cas206.headers.get('x-tabgrid-sha256')).toBe(sha256);
    expect(Buffer.from(await cas206.arrayBuffer()).toString('utf8')).toBe('tabgrid');

    const cas304 = await fetch(`${url}/api/assets/cas/${sha256}`, {
      headers: { 'If-None-Match': `"${sha256}"` }
    });
    expect(cas304.status).toBe(304);
    expectZeroCdnHeaders(cas304.headers);
    expect(cas304.headers.get('etag')).toBe(`"${sha256}"`);
    expect(cas304.headers.get('x-tabgrid-sha256')).toBe(sha256);
    expect(cas304.headers.get('accept-ranges')).toBe('bytes');

    const cas416 = await fetch(`${url}/api/assets/cas/${sha256}`, {
      headers: { Range: 'bytes=5000-6000' }
    });
    expect(cas416.status).toBe(416);
    expectZeroCdnHeaders(cas416.headers, { is416: true });

    // Task artifact
    const created = store.createJob({
      name: 'zero-cdn-artifact',
      tasks: [{ executor: 'command', payload: { cmd: 'true' } }]
    });
    const taskId = created.tasks[0]!.id;
    const artUp = await fetch(`${url}/api/tasks/${taskId}/artifacts?name=out.bin`, {
      method: 'POST',
      body: Buffer.from('artifact-secret-bytes')
    });
    expect(artUp.status).toBe(201);
    const artGet = await fetch(`${url}/api/tasks/${taskId}/artifacts/out.bin`);
    expect(artGet.status).toBe(200);
    expectZeroCdnHeaders(artGet.headers);

    // /api/assets/* JSON responses + CORS header exposure
    const tokRes = await fetch(`${url}/api/assets/tokens`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jobId: 'job-hdr', readSha256s: [sha256] })
    });
    expect(tokRes.status).toBe(201);
    expectZeroCdnHeaders(tokRes.headers);

    const pruneRes = await fetch(`${url}/api/assets/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ dryRun: true })
    });
    expect(pruneRes.status).toBe(200);
    expectZeroCdnHeaders(pruneRes.headers);

    const preflight = await fetch(`${url}/api/assets/cas/${sha256}`, {
      method: 'OPTIONS'
    });
    expect(preflight.status).toBe(204);
    const allowHeaders = preflight.headers.get('access-control-allow-headers') ?? '';
    expect(allowHeaders).toContain('X-TabGrid-Asset-Token');
    expect(allowHeaders).toContain('X-TabGrid-Envelope');
    expect(allowHeaders).toContain('X-Part-Sha256');
    const exposeHeaders = preflight.headers.get('access-control-expose-headers') ?? '';
    expect(exposeHeaders).toContain('X-TabGrid-Encryption');
    expect(exposeHeaders).toContain('X-TabGrid-Plaintext-Size');
    expect(exposeHeaders).toContain('X-TabGrid-Plaintext-Range');
    expect(exposeHeaders).toContain('X-TabGrid-Sha256');
  });

  it('enforces scoped HMAC capability tokens, expiry/tamper checks, and strict loopback-only admin routes', async () => {
    const secret = 'test-hmac-secret-32-bytes-minimum';
    const globalAuth = 'global-coordinator-secret';
    const { url, assetsDir, externalDir } = await setupServer({
      authToken: globalAuth,
      assetTokenSecret: secret
    });
    const authHeaders = {
      Authorization: `Bearer ${globalAuth}`,
      'Content-Type': 'application/json'
    };

    const allowedBytes = Buffer.from('allowed-cas-content');
    const deniedBytes = Buffer.from('denied-cas-content');
    const up1 = await fetch(`${url}/api/assets`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${globalAuth}` },
      body: allowedBytes
    });
    const allowedSha = ((await up1.json()) as { sha256: string }).sha256;
    const up2 = await fetch(`${url}/api/assets`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${globalAuth}` },
      body: deniedBytes
    });
    const deniedSha = ((await up2.json()) as { sha256: string }).sha256;

    await writeFile(path.join(assetsDir, 'ok.txt'), 'ok-static', 'utf8');
    await writeFile(path.join(assetsDir, 'secret.txt'), 'secret-static', 'utf8');

    // Mint scoped token (leading slash normalized in readPaths)
    const mintRes = await fetch(`${url}/api/assets/tokens`, {
      method: 'POST',
      headers: authHeaders,
      body: JSON.stringify({
        jobId: 'job-cap-1',
        readSha256s: [allowedSha.toUpperCase()],
        readPaths: ['/ok.txt'],
        allowUpload: false
      })
    });
    expect(mintRes.status).toBe(201);
    const { token } = (await mintRes.json()) as { token: string; expiresAt: number };
    expect(token.startsWith(ASSET_CAP_TOKEN_PREFIX)).toBe(true);

    // Allowed reads bypass global authToken
    const readCasOk = await fetch(`${url}/api/assets/cas/${allowedSha}`, {
      headers: { Authorization: `Bearer ${token}` }
    });
    expect(readCasOk.status).toBe(200);
    expect(Buffer.from(await readCasOk.arrayBuffer())).toEqual(allowedBytes);

    // Also works via X-TabGrid-Asset-Token header
    const readPathOk = await fetch(`${url}/assets/ok.txt`, {
      headers: { 'X-TabGrid-Asset-Token': token }
    });
    expect(readPathOk.status).toBe(200);
    expect(await readPathOk.text()).toBe('ok-static');

    // Unlisted CAS & static paths -> 403
    expect(
      (
        await fetch(`${url}/api/assets/cas/${deniedSha}`, {
          headers: { Authorization: `Bearer ${token}` }
        })
      ).status
    ).toBe(403);
    expect(
      (
        await fetch(`${url}/assets/secret.txt`, {
          headers: { 'X-TabGrid-Asset-Token': token }
        })
      ).status
    ).toBe(403);

    // Disallowed admin/mutating routes -> 403
    const extFile = path.join(externalDir, 'ext.bin');
    await writeFile(extFile, 'ext');
    for (const [method, route, body] of [
      ['POST', '/api/jobs', { name: 'evil', tasks: [{ executor: 'command', payload: { cmd: 'id' } }] }],
      ['GET', '/api/workers', undefined],
      ['POST', '/api/workers/reload', {}],
      ['POST', '/api/assets/tokens', { jobId: 'escalation' }],
      ['POST', '/api/assets/register-local', { path: extFile }],
      ['POST', '/api/assets/prune', { dryRun: true }],
      ['POST', '/api/assets', { x: 1 }]
    ] as const) {
      const res = await fetch(`${url}${route}`, {
        method,
        headers: {
          Authorization: `Bearer ${token}`,
          ...(body !== undefined ? { 'Content-Type': 'application/json' } : {})
        },
        ...(body !== undefined ? { body: JSON.stringify(body) } : {})
      });
      expect(res.status, `${method} ${route}`).toBe(403);
    }

    // Tampered token -> 401
    const tampered = `${token.slice(0, -1)}${token.endsWith('a') ? 'b' : 'a'}`;
    expect(
      (
        await fetch(`${url}/api/assets/cas/${allowedSha}`, {
          headers: { Authorization: `Bearer ${tampered}` }
        })
      ).status
    ).toBe(401);

    // Expired token -> 401
    const tokenSvc = new AssetTokenService({ secret });
    const expiredMinted = tokenSvc.mint(
      { jobId: 'job-exp', readSha256s: [allowedSha], ttlMs: 1_000 },
      Date.now() - 10_000
    );
    expect(
      (
        await fetch(`${url}/api/assets/cas/${allowedSha}`, {
          headers: { Authorization: `Bearer ${expiredMinted.token}` }
        })
      ).status
    ).toBe(401);

    // Proxied headers rejected 403 on loopback-only routes
    for (const proxyHeader of [
      { 'cf-connecting-ip': '203.0.113.5' },
      { 'x-forwarded-for': '203.0.113.5' },
      { 'cf-ray': 'abc123-SEA' },
      { forwarded: 'for=203.0.113.5' },
      { 'true-client-ip': '203.0.113.5' }
    ]) {
      for (const [route, payload] of [
        ['/api/assets/tokens', { jobId: 'j1' }],
        ['/api/assets/register-local', { path: extFile }],
        ['/api/assets/prune', { dryRun: true }]
      ] as const) {
        const res = await rawHttpRequest(url, 'POST', route, {
          headers: {
            ...authHeaders,
            ...proxyHeader
          },
          body: JSON.stringify(payload)
        });
        expect(res.statusCode, `${route} with ${Object.keys(proxyHeader)[0]}`).toBe(403);
      }
    }
  });

  it('enforces capability token allowlist even when global authToken is not configured', async () => {
    const { url } = await setupServer();
    const up = await fetch(`${url}/api/assets`, {
      method: 'POST',
      body: Buffer.from('scoped-no-global-auth')
    });
    const { sha256 } = (await up.json()) as { sha256: string };

    const mintRes = await fetch(`${url}/api/assets/tokens`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jobId: 'job-no-auth', readSha256s: [sha256] })
    });
    const { token } = (await mintRes.json()) as { token: string };

    expect(
      (
        await fetch(`${url}/api/workers`, {
          headers: { Authorization: `Bearer ${token}` }
        })
      ).status
    ).toBe(403);
    expect(
      (
        await fetch(`${url}/api/jobs`, {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${token}`,
            'Content-Type': 'application/json'
          },
          body: JSON.stringify({ name: 'nope', tasks: [] })
        })
      ).status
    ).toBe(403);
  });

  it('encrypts CAS full and Range responses with AES-256-GCM envelope and rejects >64 MiB un-ranged slices', async () => {
    const { url, externalDir } = await setupServer();
    const payload = Buffer.from('0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!!');
    const up = await fetch(`${url}/api/assets`, { method: 'POST', body: payload });
    const { sha256 } = (await up.json()) as { sha256: string };

    const mintEnc = await fetch(`${url}/api/assets/tokens`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jobId: 'job-enc-1',
        readSha256s: [sha256],
        encrypt: true
      })
    });
    expect(mintEnc.status).toBe(201);
    const { token: encToken, aesKeyB64 } = (await mintEnc.json()) as {
      token: string;
      encKeyId: string;
      aesKeyB64: string;
    };
    const key = Buffer.from(aesKeyB64, 'base64');
    expect(key.length).toBe(32);

    // Full encrypted download via X-TabGrid-Envelope header
    const fullEnc = await fetch(`${url}/api/assets/cas/${sha256}`, {
      headers: {
        Authorization: `Bearer ${encToken}`,
        'X-TabGrid-Envelope': 'aes256gcm'
      }
    });
    expect(fullEnc.status).toBe(200);
    expectZeroCdnHeaders(fullEnc.headers);
    expect(fullEnc.headers.get('x-tabgrid-encryption')).toBe('aes256gcm');
    expect(fullEnc.headers.get('x-tabgrid-plaintext-size')).toBe(String(payload.length));
    expect(fullEnc.headers.get('x-tabgrid-plaintext-range')).toBe(
      `bytes 0-${payload.length - 1}/${payload.length}`
    );
    expect(fullEnc.headers.get('x-tabgrid-sha256')).toBe(sha256);
    const fullBuf = Buffer.from(await fullEnc.arrayBuffer());
    expect(decryptEnvelopeSlice(fullBuf, key, 'job-enc-1', sha256, 0, payload.length - 1)).toEqual(
      payload
    );

    // Wrong key fails authentication tag verification
    const wrongKey = Buffer.alloc(32, 0xaa);
    expect(() =>
      decryptEnvelopeSlice(fullBuf, wrongKey, 'job-enc-1', sha256, 0, payload.length - 1)
    ).toThrow();

    // HEAD returns exact encrypted length
    const headEnc = await fetch(`${url}/api/assets/cas/${sha256}?enc=aes256gcm`, {
      method: 'HEAD',
      headers: {
        Authorization: `Bearer ${encToken}`,
        Range: 'bytes=10-25'
      }
    });
    expect(headEnc.status).toBe(206);
    expectZeroCdnHeaders(headEnc.headers);
    expect(headEnc.headers.get('content-length')).toBe(String(4 + 12 + 16 + 16));
    expect(headEnc.headers.get('x-tabgrid-plaintext-range')).toBe(
      `bytes 10-25/${payload.length}`
    );

    // Range encrypted download via ?enc=aes256gcm query parameter
    const rangeEnc = await fetch(`${url}/api/assets/cas/${sha256}?enc=aes256gcm`, {
      headers: {
        Authorization: `Bearer ${encToken}`,
        Range: 'bytes=10-25'
      }
    });
    expect(rangeEnc.status).toBe(206);
    expectZeroCdnHeaders(rangeEnc.headers);
    const rangeBuf = Buffer.from(await rangeEnc.arrayBuffer());
    expect(decryptEnvelopeSlice(rangeBuf, key, 'job-enc-1', sha256, 10, 25)).toEqual(
      payload.subarray(10, 26)
    );

    // Missing token or token without encryption key -> 403
    expect(
      (
        await fetch(`${url}/api/assets/cas/${sha256}`, {
          headers: { 'X-TabGrid-Envelope': 'aes256gcm' }
        })
      ).status
    ).toBe(403);
    const mintPlain = await fetch(`${url}/api/assets/tokens`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jobId: 'job-plain', readSha256s: [sha256], encrypt: false })
    });
    const { token: plainToken } = (await mintPlain.json()) as { token: string };
    expect(
      (
        await fetch(`${url}/api/assets/cas/${sha256}`, {
          headers: {
            Authorization: `Bearer ${plainToken}`,
            'X-TabGrid-Envelope': 'aes256gcm'
          }
        })
      ).status
    ).toBe(403);

    // > 64 MiB un-ranged encrypted download -> 416 advising Range chunks
    const hugePath = path.join(externalDir, 'huge-sparse.bin');
    const hugeSize = 65 * 1024 * 1024;
    const fh = await open(hugePath, 'w');
    await fh.truncate(hugeSize);
    await fh.close();
    const hugeSha = '1'.repeat(64);
    const regHuge = await fetch(`${url}/api/assets/register-local`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: hugePath, sha256: hugeSha, sizeBytes: hugeSize })
    });
    expect(regHuge.status).toBe(201);

    const mintHuge = await fetch(`${url}/api/assets/tokens`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jobId: 'job-huge', readSha256s: [hugeSha], encrypt: true })
    });
    const { token: hugeToken } = (await mintHuge.json()) as { token: string };
    const hugeRes = await fetch(`${url}/api/assets/cas/${hugeSha}`, {
      headers: {
        Authorization: `Bearer ${hugeToken}`,
        'X-TabGrid-Envelope': 'aes256gcm'
      }
    });
    expect(hugeRes.status).toBe(416);
    expectZeroCdnHeaders(hugeRes.headers, { is416: true });
    const hugeErr = (await hugeRes.json()) as { error: string };
    expect(hugeErr.error.toLowerCase()).toContain('range');

    // Sanity check direct helper round-trip
    const directSlice = encryptEnvelopeSlice(Buffer.from('hi'), key, 'j', hugeSha, 0, 1);
    expect(decryptEnvelopeSlice(directSlice, key, 'j', hugeSha, 0, 1).toString('utf8')).toBe('hi');
  });

  it('handles chunked multipart CAS uploads, validation, deduplication, delete, and cross-job isolation', async () => {
    const { url, assetsDir } = await setupServer({
      maxChunkPartBytes: 1024,
      maxChunkedUploadBytes: 10_000
    });

    const p1 = Buffer.alloc(400, 0x11);
    const p2 = Buffer.alloc(400, 0x22);
    const p3 = Buffer.alloc(250, 0x33);
    const full = Buffer.concat([p1, p2, p3]);
    const fullSha = sha256Hex(full);

    // Mint upload tokens for two distinct jobs
    const tokARes = await fetch(`${url}/api/assets/tokens`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jobId: 'job-a', allowUpload: true, maxUploadBytes: 2_000 })
    });
    const tokA = ((await tokARes.json()) as { token: string }).token;
    const tokBRes = await fetch(`${url}/api/assets/tokens`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ jobId: 'job-b', allowUpload: true })
    });
    const tokB = ((await tokBRes.json()) as { token: string }).token;

    // Init upload under job-a
    const initRes = await fetch(`${url}/api/assets/upload/init`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${tokA}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        partSizeBytes: 512,
        totalSizeBytes: full.length,
        expectedSha256: fullSha,
        filename: 'weights.bin'
      })
    });
    expect(initRes.status).toBe(201);
    expectZeroCdnHeaders(initRes.headers);
    const { uploadId, maxPartBytes } = (await initRes.json()) as {
      uploadId: string;
      maxPartBytes: number;
      expiresAt: number;
    };
    expect(maxPartBytes).toBe(512);

    // Oversized part -> 413
    const overPart = await fetch(`${url}/api/assets/upload/${uploadId}/1`, {
      method: 'PUT',
      headers: { Authorization: `Bearer ${tokA}` },
      body: Buffer.alloc(600, 0xff)
    });
    expect(overPart.status).toBe(413);

    // Bad X-Part-Sha256 -> 400
    const badShaPart = await fetch(`${url}/api/assets/upload/${uploadId}/1`, {
      method: 'PUT',
      headers: {
        Authorization: `Bearer ${tokA}`,
        'X-Part-Sha256': '0'.repeat(64)
      },
      body: p1
    });
    expect(badShaPart.status).toBe(400);

    // Cross-jobId capability token rejected 403 on PUT, complete, DELETE
    expect(
      (
        await fetch(`${url}/api/assets/upload/${uploadId}/1`, {
          method: 'PUT',
          headers: { Authorization: `Bearer ${tokB}` },
          body: p1
        })
      ).status
    ).toBe(403);
    expect(
      (
        await fetch(`${url}/api/assets/upload/${uploadId}/complete`, {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${tokB}`,
            'Content-Type': 'application/json'
          },
          body: JSON.stringify({})
        })
      ).status
    ).toBe(403);
    expect(
      (
        await fetch(`${url}/api/assets/upload/${uploadId}`, {
          method: 'DELETE',
          headers: { Authorization: `Bearer ${tokB}` }
        })
      ).status
    ).toBe(403);

    // Upload parts 1 and 3, verify gap rejected on complete (400)
    const up1 = await fetch(`${url}/api/assets/upload/${uploadId}/1`, {
      method: 'PUT',
      headers: {
        Authorization: `Bearer ${tokA}`,
        'X-Part-Sha256': sha256Hex(p1)
      },
      body: p1
    });
    expect(up1.status).toBe(200);
    expectZeroCdnHeaders(up1.headers);

    const up3 = await fetch(`${url}/api/assets/upload/${uploadId}/3`, {
      method: 'PUT',
      headers: {
        Authorization: `Bearer ${tokA}`,
        'X-Part-Sha256': sha256Hex(p3)
      },
      body: p3
    });
    expect(up3.status).toBe(200);

    const gapComplete = await fetch(`${url}/api/assets/upload/${uploadId}/complete`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${tokA}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({})
    });
    expect(gapComplete.status).toBe(400);

    // Upload part 2 and complete
    const up2 = await fetch(`${url}/api/assets/upload/${uploadId}/2`, {
      method: 'PUT',
      headers: {
        Authorization: `Bearer ${tokA}`,
        'X-Part-Sha256': sha256Hex(p2)
      },
      body: p2
    });
    expect(up2.status).toBe(200);

    const complete1 = await fetch(`${url}/api/assets/upload/${uploadId}/complete`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${tokA}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        parts: [
          { partNumber: 1, sha256: sha256Hex(p1) },
          { partNumber: 2, sha256: sha256Hex(p2) },
          { partNumber: 3, sha256: sha256Hex(p3) }
        ],
        expectedSha256: fullSha
      })
    });
    expect(complete1.status).toBe(201);
    expectZeroCdnHeaders(complete1.headers);
    expect(await complete1.json()).toEqual({
      sha256: fullSha,
      bytes: full.length,
      url: `/api/assets/cas/${fullSha}`,
      deduplicated: false,
      partCount: 3
    });

    // Staging dir removed
    expect(existsSync(path.join(assetsDir, 'uploads', uploadId))).toBe(false);

    // Download matches byte-for-byte
    const dl = await fetch(`${url}/api/assets/cas/${fullSha}`);
    expect(dl.status).toBe(200);
    expect(Buffer.from(await dl.arrayBuffer())).toEqual(full);

    // Second identical chunked upload -> 200 deduplicated: true
    const init2 = await fetch(`${url}/api/assets/upload/init`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${tokA}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ totalSizeBytes: full.length })
    });
    const uploadId2 = ((await init2.json()) as { uploadId: string }).uploadId;
    await fetch(`${url}/api/assets/upload/${uploadId2}/1`, {
      method: 'PUT',
      headers: { Authorization: `Bearer ${tokA}` },
      body: full.subarray(0, 500)
    });
    await fetch(`${url}/api/assets/upload/${uploadId2}/2`, {
      method: 'PUT',
      headers: { Authorization: `Bearer ${tokA}` },
      body: full.subarray(500)
    });
    const complete2 = await fetch(`${url}/api/assets/upload/${uploadId2}/complete`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${tokA}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({})
    });
    expect(complete2.status).toBe(200);
    expect(((await complete2.json()) as { deduplicated: boolean }).deduplicated).toBe(true);

    // maxUploadBytes enforced (413)
    const overCapInit = await fetch(`${url}/api/assets/upload/init`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${tokA}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ totalSizeBytes: 5_000 })
    });
    expect(overCapInit.status).toBe(413);

    // DELETE cleans up staging dir
    const init3 = await fetch(`${url}/api/assets/upload/init`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${tokA}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({})
    });
    const uploadId3 = ((await init3.json()) as { uploadId: string }).uploadId;
    await fetch(`${url}/api/assets/upload/${uploadId3}/1`, {
      method: 'PUT',
      headers: { Authorization: `Bearer ${tokA}` },
      body: p1
    });
    expect(existsSync(path.join(assetsDir, 'uploads', uploadId3))).toBe(true);
    const delRes = await fetch(`${url}/api/assets/upload/${uploadId3}`, {
      method: 'DELETE',
      headers: { Authorization: `Bearer ${tokA}` }
    });
    expect(delRes.status).toBe(200);
    expectZeroCdnHeaders(delRes.headers);
    expect(await delRes.json()).toEqual({ ok: true, uploadId: uploadId3 });
    expect(existsSync(path.join(assetsDir, 'uploads', uploadId3))).toBe(false);
  });

  it('registers local assets zero-copy, serves Range + AES-256-GCM, and prunes expired index entries without deleting external files', async () => {
    const { url, assetsDir, externalDir } = await setupServer();

    const extBytes = Buffer.from('external-zero-copy-dataset-shard-0001');
    const extSha = sha256Hex(extBytes);
    const extPath = path.join(externalDir, 'shard-0001.bin');
    await writeFile(extPath, extBytes);

    // Mismatched sha256 when verifySha256=true -> 400
    const badVerify = await fetch(`${url}/api/assets/register-local`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        path: extPath,
        sha256: 'f'.repeat(64),
        verifySha256: true
      })
    });
    expect(badVerify.status).toBe(400);

    // Mismatched sizeBytes -> 400
    const badSize = await fetch(`${url}/api/assets/register-local`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: extPath, sizeBytes: extBytes.length + 10 })
    });
    expect(badSize.status).toBe(400);

    // Register with short TTL (no copy into assets/cas/)
    const regRes = await fetch(`${url}/api/assets/register-local`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        path: extPath,
        ttlMs: 120,
        jobId: 'job-local-1',
        label: 'shard-0001'
      })
    });
    expect(regRes.status).toBe(201);
    expectZeroCdnHeaders(regRes.headers);
    const regJson = (await regRes.json()) as {
      sha256: string;
      bytes: number;
      url: string;
      kind: string;
      expiresAt: number;
    };
    expect(regJson.sha256).toBe(extSha);
    expect(regJson.bytes).toBe(extBytes.length);
    expect(regJson.kind).toBe('local-ref');
    expect(regJson.url).toBe(`/api/assets/cas/${extSha}`);

    // Verify NOT copied into <assetsDir>/cas/
    const casDir = path.join(assetsDir, 'cas');
    if (existsSync(casDir)) {
      expect(await readdir(casDir)).toEqual([]);
    }

    // Download Range + AES-256-GCM envelope
    const mintRes = await fetch(`${url}/api/assets/tokens`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jobId: 'job-local-1',
        readSha256s: [extSha],
        encrypt: true
      })
    });
    const { token, aesKeyB64 } = (await mintRes.json()) as {
      token: string;
      aesKeyB64: string;
    };
    const key = Buffer.from(aesKeyB64, 'base64');

    const dlEnc = await fetch(`${url}/api/assets/cas/${extSha}`, {
      headers: {
        Authorization: `Bearer ${token}`,
        'X-TabGrid-Envelope': 'aes256gcm',
        Range: 'bytes=9-17'
      }
    });
    expect(dlEnc.status).toBe(206);
    expectZeroCdnHeaders(dlEnc.headers);
    const decrypted = decryptEnvelopeSlice(
      Buffer.from(await dlEnc.arrayBuffer()),
      key,
      'job-local-1',
      extSha,
      9,
      17
    );
    expect(decrypted.toString('utf8')).toBe('zero-copy');

    // Wait for TTL expiry
    await sleep(180);

    // Expired local-ref returns 404
    const expiredGet = await fetch(`${url}/api/assets/cas/${extSha}`);
    expect(expiredGet.status).toBe(404);

    // Dry-run prune reports 1 local-ref without removing index entry
    const dryPrune = await fetch(`${url}/api/assets/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ expiredOnly: true, dryRun: true })
    });
    expect(dryPrune.status).toBe(200);
    expectZeroCdnHeaders(dryPrune.headers);
    expect(await dryPrune.json()).toEqual({
      ok: true,
      dryRun: true,
      deletedCasCount: 0,
      deletedLocalRefCount: 1,
      deletedUploadCount: 0,
      reclaimedBytes: 0
    });

    // Actual prune removes index entry while preserving external file
    const realPrune = await fetch(`${url}/api/assets/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ expiredOnly: true, dryRun: false })
    });
    expect(realPrune.status).toBe(200);
    expect(await realPrune.json()).toEqual({
      ok: true,
      dryRun: false,
      deletedCasCount: 0,
      deletedLocalRefCount: 1,
      deletedUploadCount: 0,
      reclaimedBytes: 0
    });

    expect(existsSync(extPath)).toBe(true);
    expect(await readFile(extPath)).toEqual(extBytes);

    // Expired CAS blob from chunked upload with short TTL is deleted and bytes reclaimed
    const tempCasData = Buffer.from('ephemeral-cas-blob-1234567890');
    const initExp = await fetch(`${url}/api/assets/upload/init`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ttlMs: 1_000 })
    });
    const expUploadId = ((await initExp.json()) as { uploadId: string }).uploadId;
    await fetch(`${url}/api/assets/upload/${expUploadId}/1`, {
      method: 'PUT',
      body: tempCasData
    });
    const compExp = await fetch(`${url}/api/assets/upload/${expUploadId}/complete`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    expect(compExp.status).toBe(201);
    const expSha = ((await compExp.json()) as { sha256: string }).sha256;
    expect(existsSync(path.join(assetsDir, 'cas', expSha))).toBe(true);

    await sleep(1_100);
    const casPrune = await fetch(`${url}/api/assets/prune`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ expiredOnly: true })
    });
    expect(casPrune.status).toBe(200);
    expect(await casPrune.json()).toEqual({
      ok: true,
      dryRun: false,
      deletedCasCount: 1,
      deletedLocalRefCount: 0,
      deletedUploadCount: 0,
      reclaimedBytes: tempCasData.length
    });
    expect(existsSync(path.join(assetsDir, 'cas', expSha))).toBe(false);
  });

  it('persists HMAC capability token secrets via secretFilePath across full coordinator restarts while keeping TGE1 AES keys ephemeral', async () => {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-persist-secret-'));
    const assetsDir = path.join(tmpDir, 'assets');
    const artifactsDir = path.join(tmpDir, 'artifacts');
    const secretFilePath = path.join(tmpDir, 'nested', 'asset-token.secret');
    await mkdir(assetsDir, { recursive: true });
    await mkdir(artifactsDir, { recursive: true });

    const globalAuth = 'restart-global-auth';
    const payload = Buffer.from('persisted-hmac-cas-read-payload');
    const uploadChunk1 = Buffer.from('chunk-upload-after-restart-part1-');
    const uploadChunk2 = Buffer.from('part2');
    const uploadFull = Buffer.concat([uploadChunk1, uploadChunk2]);
    const uploadFullSha = sha256Hex(uploadFull);

    // Coordinator #1 auto-creates secretFilePath
    const store1 = new GridStore(':memory:', { startupGraceMs: 0 });
    const server1 = createCoordinatorServer({
      store: store1,
      assetsDir,
      artifactsDir,
      authToken: globalAuth,
      assetTokenSecretFile: secretFilePath,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    let server1Stopped = false;
    cleanups.push(async () => {
      if (!server1Stopped) {
        await server1.stop();
        store1.close();
      }
      await rm(tmpDir, { recursive: true, force: true });
    });

    expect(existsSync(secretFilePath)).toBe(true);
    const persistedRaw = (await readFile(secretFilePath, 'utf8')).trim();
    expect(persistedRaw).toMatch(/^[a-f0-9]{64}$/);

    const url1 = await server1.start(0, '127.0.0.1');

    const up = await fetch(`${url1}/api/assets`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${globalAuth}` },
      body: payload
    });
    expect(up.status).toBe(201);
    const { sha256 } = (await up.json()) as { sha256: string };

    // Mint token with read + upload + ephemeral TGE1 encryption key
    const mintRes = await fetch(`${url1}/api/assets/tokens`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${globalAuth}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        jobId: 'job-restart-1',
        readSha256s: [sha256],
        allowUpload: true,
        encrypt: true
      })
    });
    expect(mintRes.status).toBe(201);
    const { token, encKeyId, aesKeyB64 } = (await mintRes.json()) as {
      token: string;
      encKeyId: string;
      aesKeyB64: string;
    };
    expect(token.startsWith(ASSET_CAP_TOKEN_PREFIX)).toBe(true);
    expect(typeof encKeyId).toBe('string');
    const aesKey = Buffer.from(aesKeyB64, 'base64');

    // Verify encrypted read works on Coordinator #1
    const encRes1 = await fetch(`${url1}/api/assets/cas/${sha256}?enc=aes256gcm`, {
      headers: { Authorization: `Bearer ${token}` }
    });
    expect(encRes1.status).toBe(200);
    const decrypted1 = decryptEnvelopeSlice(
      Buffer.from(await encRes1.arrayBuffer()),
      aesKey,
      'job-restart-1',
      sha256,
      0,
      payload.length - 1
    );
    expect(decrypted1).toEqual(payload);

    // Stop Coordinator #1 cleanly to simulate full restart
    await server1.stop();
    store1.close();
    server1Stopped = true;

    // Coordinator #2 reads the same secretFilePath and assetsDir
    const store2 = new GridStore(':memory:', { startupGraceMs: 0 });
    const server2 = createCoordinatorServer({
      store: store2,
      assetsDir,
      artifactsDir,
      authToken: globalAuth,
      assetTokenSecretFile: secretFilePath,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    cleanups.push(async () => {
      await server2.stop();
      store2.close();
    });
    const url2 = await server2.start(0, '127.0.0.1');

    // Secret file was reused, not overwritten
    expect((await readFile(secretFilePath, 'utf8')).trim()).toBe(persistedRaw);

    // Plaintext read authorized by token from Coordinator #1 succeeds
    const read2 = await fetch(`${url2}/api/assets/cas/${sha256}`, {
      headers: { Authorization: `Bearer ${token}` }
    });
    expect(read2.status).toBe(200);
    expect(Buffer.from(await read2.arrayBuffer())).toEqual(payload);

    // TGE1 AES-256-GCM key did NOT persist across restart -> 403
    const encRes2 = await fetch(`${url2}/api/assets/cas/${sha256}?enc=aes256gcm`, {
      headers: { Authorization: `Bearer ${token}` }
    });
    expect(encRes2.status).toBe(403);

    // Chunked multipart upload authenticated by the persistent HMAC token still succeeds
    const initRes = await fetch(`${url2}/api/assets/upload/init`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${token}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        totalSizeBytes: uploadFull.length,
        expectedSha256: uploadFullSha
      })
    });
    expect(initRes.status).toBe(201);
    const { uploadId } = (await initRes.json()) as { uploadId: string };

    const put1 = await fetch(`${url2}/api/assets/upload/${uploadId}/1`, {
      method: 'PUT',
      headers: {
        Authorization: `Bearer ${token}`,
        'X-Part-Sha256': sha256Hex(uploadChunk1)
      },
      body: uploadChunk1
    });
    expect(put1.status).toBe(200);

    const put2 = await fetch(`${url2}/api/assets/upload/${uploadId}/2`, {
      method: 'PUT',
      headers: {
        Authorization: `Bearer ${token}`,
        'X-Part-Sha256': sha256Hex(uploadChunk2)
      },
      body: uploadChunk2
    });
    expect(put2.status).toBe(200);

    const completeRes = await fetch(`${url2}/api/assets/upload/${uploadId}/complete`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${token}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ expectedSha256: uploadFullSha })
    });
    expect(completeRes.status).toBe(201);
    expect(((await completeRes.json()) as { sha256: string }).sha256).toBe(uploadFullSha);
  });

  it('supports [current, previous] HMAC secret rotation grace window across JSON file, explicit options, and env vars', async () => {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-rotate-secret-'));
    cleanups.push(async () => {
      await rm(tmpDir, { recursive: true, force: true });
    });

    const prevSecret = 'previous-rotation-secret-0001';
    const currSecret = 'current-rotation-secret-0002';
    const oldPrevSecret = 'older-rotation-secret-0000';
    const unknownSecret = 'completely-unknown-secret-9999';

    // 1) JSON file with { current, previous } (string and array forms)
    const jsonFile = path.join(tmpDir, 'secrets.json');
    await writeFile(
      jsonFile,
      JSON.stringify({ current: currSecret, previous: [prevSecret, oldPrevSecret, currSecret] }),
      'utf8'
    );
    expect(loadOrCreatePersistentHmacSecrets(jsonFile)).toEqual([
      currSecret,
      prevSecret,
      oldPrevSecret
    ]);

    // Line-based file with comments and blank lines
    const lineFile = path.join(tmpDir, 'secrets.txt');
    await writeFile(lineFile, `# comment\n\n${currSecret}\r\n  ${prevSecret}  \n`, 'utf8');
    expect(loadOrCreatePersistentHmacSecrets(lineFile)).toEqual([currSecret, prevSecret]);

    const prevSvc = new AssetTokenService({ secret: prevSecret });
    const currOnlySvc = new AssetTokenService({ secret: currSecret });
    const unknownSvc = new AssetTokenService({ secret: unknownSecret });
    expect(prevSvc.secretSource).toBe('explicit');

    const prevToken = prevSvc.mint({ jobId: 'job-rot-prev' }).token;
    const unknownToken = unknownSvc.mint({ jobId: 'job-rot-unk' }).token;

    // Coordinator using rotated JSON secret file accepts previous token and signs new tokens with current
    await writeFile(jsonFile, JSON.stringify({ current: currSecret, previous: prevSecret }), 'utf8');
    const { url } = await setupServer({
      authToken: 'rot-admin',
      assetTokenSecretFile: jsonFile
    });
    const up = await fetch(`${url}/api/assets`, {
      method: 'POST',
      headers: { Authorization: 'Bearer rot-admin' },
      body: Buffer.from('rotation-cas-bytes')
    });
    const { sha256 } = (await up.json()) as { sha256: string };

    const prevScopedToken = prevSvc.mint({ jobId: 'job-rot-read', readSha256s: [sha256] }).token;
    const unknownScopedToken = unknownSvc.mint({ jobId: 'job-rot-unk', readSha256s: [sha256] }).token;

    expect(
      (
        await fetch(`${url}/api/assets/cas/${sha256}`, {
          headers: { Authorization: `Bearer ${prevScopedToken}` }
        })
      ).status
    ).toBe(200);
    expect(
      (
        await fetch(`${url}/api/assets/cas/${sha256}`, {
          headers: { Authorization: `Bearer ${unknownScopedToken}` }
        })
      ).status
    ).toBe(401);

    // Newly minted token is signed with current (verifies on currOnlySvc, fails on prevSvc)
    const mintNew = await fetch(`${url}/api/assets/tokens`, {
      method: 'POST',
      headers: {
        Authorization: 'Bearer rot-admin',
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ jobId: 'job-rot-new', readSha256s: [sha256] })
    });
    expect(mintNew.status).toBe(201);
    const newToken = ((await mintNew.json()) as { token: string }).token;
    expect(currOnlySvc.verify(newToken).ok).toBe(true);
    expect(prevSvc.verify(newToken).ok).toBe(false);

    // 2) Explicit [current, previous] and secrets[] options
    const explicitRotated = new AssetTokenService({
      secret: currSecret,
      previousSecret: prevSecret
    });
    expect(explicitRotated.secretSource).toBe('explicit');
    expect(explicitRotated.verify(prevToken).ok).toBe(true);
    expect(explicitRotated.verify(unknownToken).ok).toBe(false);
    expect(currOnlySvc.verify(explicitRotated.mint({ jobId: 'j' }).token).ok).toBe(true);

    const listRotated = new AssetTokenService({ secrets: [currSecret, prevSecret, currSecret] });
    expect(listRotated.secretSource).toBe('explicit');
    expect(listRotated.verify(prevToken).ok).toBe(true);
    expect(listRotated.verify(unknownToken).ok).toBe(false);

    // 3) Environment variables (previousSecret and comma-separated fallback)
    const savedSecret = process.env.TABGRID_ASSET_TOKEN_SECRET;
    const savedPrev = process.env.TABGRID_ASSET_TOKEN_PREVIOUS_SECRET;
    const savedFile = process.env.TABGRID_ASSET_TOKEN_SECRET_FILE;
    try {
      delete process.env.TABGRID_ASSET_TOKEN_SECRET_FILE;
      process.env.TABGRID_ASSET_TOKEN_SECRET = currSecret;
      process.env.TABGRID_ASSET_TOKEN_PREVIOUS_SECRET = prevSecret;
      const envPairSvc = new AssetTokenService();
      expect(envPairSvc.secretSource).toBe('env');
      expect(envPairSvc.verify(prevToken).ok).toBe(true);
      expect(envPairSvc.verify(unknownToken).ok).toBe(false);
      expect(currOnlySvc.verify(envPairSvc.mint({ jobId: 'j-env-1' }).token).ok).toBe(true);

      delete process.env.TABGRID_ASSET_TOKEN_PREVIOUS_SECRET;
      process.env.TABGRID_ASSET_TOKEN_SECRET = `${currSecret}, ${prevSecret}`;
      const envCsvSvc = new AssetTokenService();
      expect(envCsvSvc.secretSource).toBe('env');
      expect(envCsvSvc.verify(prevToken).ok).toBe(true);
      expect(envCsvSvc.verify(unknownToken).ok).toBe(false);
      expect(currOnlySvc.verify(envCsvSvc.mint({ jobId: 'j-env-2' }).token).ok).toBe(true);

      delete process.env.TABGRID_ASSET_TOKEN_SECRET;
      process.env.TABGRID_ASSET_TOKEN_SECRET_FILE = jsonFile;
      const envFileSvc = new AssetTokenService();
      expect(envFileSvc.secretSource).toBe('file');
      expect(envFileSvc.verify(prevToken).ok).toBe(true);

      delete process.env.TABGRID_ASSET_TOKEN_SECRET_FILE;
      const ephemeralSvc = new AssetTokenService();
      expect(ephemeralSvc.secretSource).toBe('ephemeral');
      expect(ephemeralSvc.verify(prevToken).ok).toBe(false);
    } finally {
      if (savedSecret === undefined) delete process.env.TABGRID_ASSET_TOKEN_SECRET;
      else process.env.TABGRID_ASSET_TOKEN_SECRET = savedSecret;
      if (savedPrev === undefined) delete process.env.TABGRID_ASSET_TOKEN_PREVIOUS_SECRET;
      else process.env.TABGRID_ASSET_TOKEN_PREVIOUS_SECRET = savedPrev;
      if (savedFile === undefined) delete process.env.TABGRID_ASSET_TOKEN_SECRET_FILE;
      else process.env.TABGRID_ASSET_TOKEN_SECRET_FILE = savedFile;
    }
  });

  it('strips oversized __casRef pointers (> 4096 bytes) from /api/snapshot while keeping small ones', async () => {
    const { url, store } = await setupServer();
    const caps = {
      webgpu: false,
      shaderF16: false,
      maxBufferSize: 0,
      wasmSimd: true,
      cores: 4,
      memoryGb: 8,
      opfs: true,
      wakeLock: true,
      platform: 'linux',
      gpuVendor: '',
      gpuRenderer: '',
      tags: []
    };

    const bigRef = { __casRef: 'a'.repeat(64), sizeBytes: 4097 };
    const exactLimitRef = { __casRef: 'b'.repeat(64), sizeBytes: 4096 };
    const bigCkptRef = { __casRef: 'c'.repeat(64), sizeBytes: 8192 };
    const smallCkptRef = { __casRef: 'd'.repeat(64), sizeBytes: 4096 };

    store.registerWorker({ id: 'w-cas-snap', capabilities: caps });
    store.createJob({
      id: 'j-cas-snap',
      name: 'cas-snapshot-test',
      tasks: [
        { id: 't-big-res', executor: 'builtin-demo', payload: {} },
        { id: 't-small-res', executor: 'builtin-demo', payload: {} },
        { id: 't-big-ckpt', executor: 'builtin-demo', payload: {} },
        { id: 't-small-ckpt', executor: 'builtin-demo', payload: {} }
      ]
    });

    const l1 = store.claimTask('w-cas-snap')!;
    store.completeTask({ workerId: 'w-cas-snap', leaseToken: l1.leaseToken, result: bigRef });

    const l2 = store.claimTask('w-cas-snap')!;
    store.completeTask({ workerId: 'w-cas-snap', leaseToken: l2.leaseToken, result: exactLimitRef });

    const l3 = store.claimTask('w-cas-snap')!;
    store.saveCheckpoint(l3.task.id, {
      workerId: 'w-cas-snap',
      leaseToken: l3.leaseToken,
      seq: 1,
      progress: 0.5,
      state: bigCkptRef
    });

    // Release l3 so w-cas-snap can claim l4 (or register a second worker)
    store.registerWorker({ id: 'w-cas-snap-2', capabilities: caps });
    const l4 = store.claimTask('w-cas-snap-2')!;
    store.saveCheckpoint(l4.task.id, {
      workerId: 'w-cas-snap-2',
      leaseToken: l4.leaseToken,
      seq: 1,
      progress: 0.5,
      state: smallCkptRef
    });

    const snapRes = await fetch(`${url}/api/snapshot`);
    expect(snapRes.status).toBe(200);
    const snap = (await snapRes.json()) as {
      recentTasks: Array<{ id: string; result?: unknown; checkpoint?: unknown }>;
    };
    const byId = new Map(snap.recentTasks.map((t) => [t.id, t]));

    expect(byId.get(l1.task.id)).toBeDefined();
    expect(byId.get(l1.task.id)!.result).toBeUndefined();

    expect(byId.get(l2.task.id)).toBeDefined();
    expect(byId.get(l2.task.id)!.result).toEqual(exactLimitRef);

    expect(byId.get(l3.task.id)).toBeDefined();
    expect(byId.get(l3.task.id)!.checkpoint).toBeUndefined();

    expect(byId.get(l4.task.id)).toBeDefined();
    expect(byId.get(l4.task.id)!.checkpoint).toBeDefined();
  });
});
