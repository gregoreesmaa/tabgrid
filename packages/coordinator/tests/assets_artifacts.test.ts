import { createHash } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readdir, readFile, rm } from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { ZERO_CDN_CACHE_HEADERS } from '../src/assets.js';
import { createCoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';

function sha256Hex(data: Buffer | string): string {
  return createHash('sha256').update(data).digest('hex');
}

function rawHttpRequest(
  baseUrl: string,
  method: string,
  rawPath: string,
  options?: {
    headers?: Record<string, string>;
    body?: Buffer;
    chunked?: boolean;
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
    if (options?.body) {
      if (options.chunked) {
        const half = Math.max(1, Math.floor(options.body.length / 2));
        req.write(options.body.subarray(0, half));
        req.write(options.body.subarray(half));
        req.end();
      } else {
        req.end(options.body);
      }
    } else {
      req.end();
    }
  });
}

describe('Content-addressed asset store and task binary artifact store', () => {
  const cleanups: Array<() => Promise<void> | void> = [];

  afterEach(async () => {
    while (cleanups.length > 0) {
      const fn = cleanups.pop()!;
      await fn();
    }
  });

  async function setupServer(opts?: {
    maxAssetUploadBytes?: number;
    maxArtifactUploadBytes?: number;
    authToken?: string;
  }) {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-assets-artifacts-'));
    const assetsDir = path.join(tmpDir, 'assets');
    const artifactsDir = path.join(tmpDir, 'artifacts');
    await mkdir(assetsDir, { recursive: true });
    await mkdir(artifactsDir, { recursive: true });

    const store = new GridStore(':memory:', { startupGraceMs: 0 });
    const server = createCoordinatorServer({
      store,
      assetsDir,
      artifactsDir,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0,
      ...(opts?.maxAssetUploadBytes !== undefined
        ? { maxAssetUploadBytes: opts.maxAssetUploadBytes }
        : {}),
      ...(opts?.maxArtifactUploadBytes !== undefined
        ? { maxArtifactUploadBytes: opts.maxArtifactUploadBytes }
        : {}),
      ...(opts?.authToken !== undefined ? { authToken: opts.authToken } : {})
    });

    cleanups.push(async () => {
      await server.stop();
      store.close();
      await rm(tmpDir, { recursive: true, force: true });
    });

    const url = await server.start(0, '127.0.0.1');
    return { url, store, assetsDir, artifactsDir };
  }

  it('uploads CAS assets, verifies SHA-256, deduplicates repeats, and serves immutable headers', async () => {
    const { url, assetsDir } = await setupServer();
    const payload = Buffer.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0xff, 0xab]);
    const expectedSha = sha256Hex(payload);

    // 1) First upload -> 201 Created, deduplicated: false
    const up1 = await fetch(`${url}/api/assets?filename=kernel.wasm`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: payload
    });
    expect(up1.status).toBe(201);
    const body1 = (await up1.json()) as {
      sha256: string;
      bytes: number;
      url: string;
      deduplicated: boolean;
      filename?: string;
    };
    expect(body1).toEqual({
      sha256: expectedSha,
      bytes: payload.length,
      url: `/api/assets/cas/${expectedSha}`,
      deduplicated: false,
      filename: 'kernel.wasm'
    });

    const casFilePath = path.join(assetsDir, 'cas', expectedSha);
    expect(existsSync(casFilePath)).toBe(true);
    expect(await readFile(casFilePath)).toEqual(payload);
    const casEntries = await readdir(path.join(assetsDir, 'cas'));
    expect(casEntries).toEqual([expectedSha]);

    // 2) Second upload of identical payload -> 200 OK, deduplicated: true
    const up2 = await fetch(`${url}/api/assets`, {
      method: 'POST',
      body: payload
    });
    expect(up2.status).toBe(200);
    const body2 = (await up2.json()) as {
      sha256: string;
      bytes: number;
      url: string;
      deduplicated: boolean;
      filename?: string;
    };
    expect(body2).toEqual({
      sha256: expectedSha,
      bytes: payload.length,
      url: `/api/assets/cas/${expectedSha}`,
      deduplicated: true
    });

    // 3) GET /api/assets/cas/:sha256 serves bytes + required headers
    const dl = await fetch(`${url}/api/assets/cas/${expectedSha}`);
    expect(dl.status).toBe(200);
    expect(dl.headers.get('content-type')).toBe('application/octet-stream');
    expect(dl.headers.get('cache-control')).toBe(ZERO_CDN_CACHE_HEADERS['Cache-Control']);
    expect(dl.headers.get('cdn-cache-control')).toBe('no-store');
    expect(dl.headers.get('cloudflare-cdn-cache-control')).toBe('no-store');
    expect(dl.headers.get('x-robots-tag')).toBe('noindex, noai, noimageai');
    expect(dl.headers.get('etag')).toBe(`"${expectedSha}"`);
    expect(dl.headers.get('x-tabgrid-sha256')).toBe(expectedSha);
    const dlBytes = Buffer.from(await dl.arrayBuffer());
    expect(dlBytes).toEqual(payload);

    // 4) ETag conditional revalidation -> 304 Not Modified
    const notMod = await fetch(`${url}/api/assets/cas/${expectedSha}`, {
      headers: { 'If-None-Match': `"${expectedSha}"` }
    });
    expect(notMod.status).toBe(304);

    // 5) HEAD works without body
    const headRes = await fetch(`${url}/api/assets/cas/${expectedSha}`, {
      method: 'HEAD'
    });
    expect(headRes.status).toBe(200);
    expect(headRes.headers.get('content-length')).toBe(String(payload.length));
    expect(headRes.headers.get('x-tabgrid-sha256')).toBe(expectedSha);

    // 6) Nonexistent valid sha256 -> 404
    const missingSha = '0'.repeat(64);
    const missingRes = await fetch(`${url}/api/assets/cas/${missingSha}`);
    expect(missingRes.status).toBe(404);
  });

  it('enforces maxAssetUploadBytes (413) and strict hex validation (400) on CAS routes', async () => {
    const { url, assetsDir } = await setupServer({ maxAssetUploadBytes: 32 });

    // 1) Known Content-Length over limit -> 413
    const oversized = Buffer.alloc(64, 0x42);
    const overRes = await fetch(`${url}/api/assets`, {
      method: 'POST',
      body: oversized
    });
    expect(overRes.status).toBe(413);

    // 2) Streaming chunked upload without Content-Length over limit -> 413 and no leftover .tmp files
    const chunkedOver = await rawHttpRequest(url, 'POST', '/api/assets', {
      headers: { 'Transfer-Encoding': 'chunked' },
      body: Buffer.alloc(48, 0x7a),
      chunked: true
    });
    expect(chunkedOver.statusCode).toBe(413);
    const casDir = path.join(assetsDir, 'cas');
    if (existsSync(casDir)) {
      const leftover = await readdir(casDir);
      expect(leftover.filter((f) => f.startsWith('.tmp-'))).toEqual([]);
    }

    // 3) Invalid sha256 formats and path traversal attempts -> 400
    const badFetchTargets = [
      'not-a-sha256',
      'A'.repeat(64),
      'a'.repeat(63),
      'a'.repeat(65),
      '..%2F..%2Fetc%2Fpasswd',
      '....//....//secret'
    ];
    for (const bad of badFetchTargets) {
      const res = await fetch(`${url}/api/assets/cas/${bad}`);
      expect(res.status).toBe(400);
    }

    // Literal un-normalized traversal over raw HTTP
    const rawTraversal = await rawHttpRequest(
      url,
      'GET',
      '/api/assets/cas/../../etc/passwd'
    );
    expect(rawTraversal.statusCode).toBe(400);
  });

  it('stores, lists, and streams task binary artifacts with sanitization and 404/400/413 checks', async () => {
    const { url, store, artifactsDir } = await setupServer({
      maxArtifactUploadBytes: 128
    });

    const created = store.createJob({
      name: 'artifact-job',
      tasks: [{ executor: 'command', payload: { cmd: 'echo hi' } }]
    });
    const taskId = created.tasks[0]!.id;

    // 1) Empty list before any uploads
    const list0 = await fetch(`${url}/api/tasks/${taskId}/artifacts`);
    expect(list0.status).toBe(200);
    expect(await list0.json()).toEqual({ taskId, artifacts: [] });

    // 2) Upload via ?name=<filename>
    const jsonPayload = Buffer.from(JSON.stringify({ loss: 0.123, ok: true }), 'utf8');
    const up1 = await fetch(`${url}/api/tasks/${taskId}/artifacts?name=eval.json`, {
      method: 'POST',
      body: jsonPayload
    });
    expect(up1.status).toBe(201);
    expect(await up1.json()).toEqual({
      taskId,
      name: 'eval.json',
      bytes: jsonPayload.length,
      sha256: sha256Hex(jsonPayload),
      url: `/api/tasks/${taskId}/artifacts/eval.json`
    });

    // 3) Upload via X-Artifact-Name header
    const binPayload = Buffer.from([1, 2, 3, 4, 5, 6, 7, 8]);
    const up2 = await fetch(`${url}/api/tasks/${taskId}/artifacts`, {
      method: 'POST',
      headers: { 'X-Artifact-Name': 'weights.bin' },
      body: binPayload
    });
    expect(up2.status).toBe(201);
    expect(await up2.json()).toEqual({
      taskId,
      name: 'weights.bin',
      bytes: binPayload.length,
      sha256: sha256Hex(binPayload),
      url: `/api/tasks/${taskId}/artifacts/weights.bin`
    });

    // 4) Upload with default filename (artifact.bin)
    const defPayload = Buffer.from('default-artifact-bytes', 'utf8');
    const up3 = await fetch(`${url}/api/tasks/${taskId}/artifacts`, {
      method: 'POST',
      body: defPayload
    });
    expect(up3.status).toBe(201);
    expect(await up3.json()).toEqual({
      taskId,
      name: 'artifact.bin',
      bytes: defPayload.length,
      sha256: sha256Hex(defPayload),
      url: `/api/tasks/${taskId}/artifacts/artifact.bin`
    });

    // Verify stored on disk under <artifactsDir>/<safeTaskId>/<safeName>
    expect(await readFile(path.join(artifactsDir, taskId, 'eval.json'))).toEqual(jsonPayload);
    expect(await readFile(path.join(artifactsDir, taskId, 'weights.bin'))).toEqual(binPayload);
    expect(await readFile(path.join(artifactsDir, taskId, 'artifact.bin'))).toEqual(defPayload);

    // 5) GET /api/tasks/:id/artifacts returns sorted list
    const list1 = await fetch(`${url}/api/tasks/${taskId}/artifacts`);
    expect(list1.status).toBe(200);
    expect(await list1.json()).toEqual({
      taskId,
      artifacts: [
        {
          name: 'artifact.bin',
          bytes: defPayload.length,
          url: `/api/tasks/${taskId}/artifacts/artifact.bin`
        },
        {
          name: 'eval.json',
          bytes: jsonPayload.length,
          url: `/api/tasks/${taskId}/artifacts/eval.json`
        },
        {
          name: 'weights.bin',
          bytes: binPayload.length,
          url: `/api/tasks/${taskId}/artifacts/weights.bin`
        }
      ]
    });

    // 6) GET /api/tasks/:id/artifacts/:name streams binary artifact
    const dl = await fetch(`${url}/api/tasks/${taskId}/artifacts/weights.bin`);
    expect(dl.status).toBe(200);
    expect(Buffer.from(await dl.arrayBuffer())).toEqual(binPayload);

    // 7) 404 for nonexistent task and nonexistent artifact
    const missingTaskPost = await fetch(`${url}/api/tasks/nonexistent-task/artifacts`, {
      method: 'POST',
      body: Buffer.from('abc')
    });
    expect(missingTaskPost.status).toBe(404);

    const missingTaskList = await fetch(`${url}/api/tasks/nonexistent-task/artifacts`);
    expect(missingTaskList.status).toBe(404);

    const missingTaskGet = await fetch(`${url}/api/tasks/nonexistent-task/artifacts/eval.json`);
    expect(missingTaskGet.status).toBe(404);

    const missingArtifact = await fetch(`${url}/api/tasks/${taskId}/artifacts/nope.bin`);
    expect(missingArtifact.status).toBe(404);

    // 8) 400 for path traversal / invalid filenames
    const badNames = ['../evil', '..\\evil', 'sub/evil.bin', 'sub\\evil.bin', '.tmp-bad', ''];
    for (const badName of badNames) {
      const badPost = await fetch(
        `${url}/api/tasks/${taskId}/artifacts?name=${encodeURIComponent(badName)}`,
        { method: 'POST', body: Buffer.from('bad') }
      );
      expect(badPost.status).toBe(400);

      if (badName.length > 0) {
        const badGet = await fetch(
          `${url}/api/tasks/${taskId}/artifacts/${encodeURIComponent(badName)}`
        );
        expect(badGet.status).toBe(400);
      }
    }

    const rawEncodedDotDot = await rawHttpRequest(
      url,
      'GET',
      `/api/tasks/${taskId}/artifacts/%2e%2e`
    );
    expect(rawEncodedDotDot.statusCode).toBe(400);

    const rawArtifactTraversal = await rawHttpRequest(
      url,
      'GET',
      `/api/tasks/${taskId}/artifacts/../evil`
    );
    expect(rawArtifactTraversal.statusCode).toBe(400);

    const rawDotDot = await rawHttpRequest(
      url,
      'GET',
      `/api/tasks/${taskId}/artifacts/..`
    );
    expect(rawDotDot.statusCode).toBe(400);

    // 9) 413 when exceeding maxArtifactUploadBytes
    const tooBig = await fetch(`${url}/api/tasks/${taskId}/artifacts?name=big.bin`, {
      method: 'POST',
      body: Buffer.alloc(256, 0xaa)
    });
    expect(tooBig.status).toBe(413);
  });

  it('returns accurate 405 Allow headers and enforces bearer auth on asset/artifact routes', async () => {
    const token = 'secret-cas-token';
    const { url, store } = await setupServer({ authToken: token });
    const created = store.createJob({
      name: 'auth-job',
      tasks: [{ executor: 'command', payload: { cmd: 'true' } }]
    });
    const taskId = created.tasks[0]!.id;
    const sha = 'a'.repeat(64);

    // Unauthenticated requests -> 401
    expect((await fetch(`${url}/api/assets`, { method: 'POST', body: 'x' })).status).toBe(401);
    expect((await fetch(`${url}/api/assets/cas/${sha}`)).status).toBe(401);
    expect((await fetch(`${url}/api/tasks/${taskId}/artifacts`)).status).toBe(401);
    expect(
      (await rawHttpRequest(url, 'GET', '/api/assets/cas/../../api/health')).statusCode
    ).toBe(401);

    // Authenticated wrong methods -> 405 + accurate Allow
    const authHeaders = { Authorization: `Bearer ${token}` };

    const assetsGet = await fetch(`${url}/api/assets`, {
      method: 'GET',
      headers: authHeaders
    });
    expect(assetsGet.status).toBe(405);
    expect(assetsGet.headers.get('allow')).toBe('POST');

    const casPost = await fetch(`${url}/api/assets/cas/${sha}`, {
      method: 'POST',
      headers: authHeaders
    });
    expect(casPost.status).toBe(405);
    expect(casPost.headers.get('allow')).toBe('GET, HEAD');

    const artifactsDel = await fetch(`${url}/api/tasks/${taskId}/artifacts`, {
      method: 'DELETE',
      headers: authHeaders
    });
    expect(artifactsDel.status).toBe(405);
    expect(artifactsDel.headers.get('allow')).toBe('GET, POST');

    const artifactPost = await fetch(`${url}/api/tasks/${taskId}/artifacts/out.bin`, {
      method: 'POST',
      headers: authHeaders
    });
    expect(artifactPost.status).toBe(405);
    expect(artifactPost.headers.get('allow')).toBe('GET, HEAD');
  });

  it('uploads and downloads task artifacts containing percent signs in filenames without double-decoding', async () => {
    const { url, store } = await setupServer();
    const created = store.createJob({
      name: 'percent-artifact-job',
      tasks: [{ executor: 'command', payload: { cmd: 'echo ok' } }]
    });
    const taskId = created.tasks[0]!.id;

    const lossBytes = Buffer.from('accuracy=100%\n', 'utf8');
    const upLoss = await fetch(
      `${url}/api/tasks/${taskId}/artifacts?name=${encodeURIComponent('loss_100%.txt')}`,
      {
        method: 'POST',
        body: lossBytes
      }
    );
    expect(upLoss.status).toBe(201);
    const upLossJson = (await upLoss.json()) as { name: string; url: string };
    expect(upLossJson.name).toBe('loss_100%.txt');
    expect(upLossJson.url).toBe(`/api/tasks/${taskId}/artifacts/loss_100%25.txt`);

    const dlLoss = await fetch(`${url}${upLossJson.url}`);
    expect(dlLoss.status).toBe(200);
    expect(Buffer.from(await dlLoss.arrayBuffer())).toEqual(lossBytes);

    const headLoss = await fetch(`${url}${upLossJson.url}`, { method: 'HEAD' });
    expect(headLoss.status).toBe(200);

    const literalEncodedBytes = Buffer.from('literal %20 in filename', 'utf8');
    const upEncoded = await fetch(`${url}/api/tasks/${taskId}/artifacts`, {
      method: 'POST',
      headers: { 'X-Artifact-Name': 'a%20b.txt' },
      body: literalEncodedBytes
    });
    expect(upEncoded.status).toBe(201);
    const upEncodedJson = (await upEncoded.json()) as { name: string; url: string };
    expect(upEncodedJson.name).toBe('a%20b.txt');
    expect(upEncodedJson.url).toBe(`/api/tasks/${taskId}/artifacts/a%2520b.txt`);

    const dlEncoded = await fetch(`${url}${upEncodedJson.url}`);
    expect(dlEncoded.status).toBe(200);
    expect(Buffer.from(await dlEncoded.arrayBuffer())).toEqual(literalEncodedBytes);
  });
});
