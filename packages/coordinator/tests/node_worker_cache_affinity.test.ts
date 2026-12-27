import { createHash } from 'node:crypto';
import http from 'node:http';
import {
  mkdtemp,
  rm,
  symlink,
  unlink,
  utimes,
  writeFile
} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type { TaskRecord } from '@tabgrid/protocol';
import type { ExecutorContext } from '@tabgrid/engine';
import {
  AssetDiskCache,
  CommandExecutor,
  probeNodeCapabilities,
  resolveEffectiveScriptArgs,
  runTerminalWorker
} from '../src/node_worker.js';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';

function sha256Hex(data: Buffer | string): string {
  return createHash('sha256').update(data).digest('hex');
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

interface TempAssetServer {
  url: string;
  close(): Promise<void>;
}

async function startTempAssetServer(
  files: Record<string, Buffer | string>
): Promise<TempAssetServer> {
  const server = http.createServer((req, res) => {
    const reqUrl = req.url ?? '/';
    const pathname = reqUrl.split('?')[0] ?? '/';
    const body = files[pathname];
    if (body === undefined) {
      res.statusCode = 404;
      res.end('Not found');
      return;
    }
    const buf = typeof body === 'string' ? Buffer.from(body, 'utf8') : body;
    res.statusCode = 200;
    res.setHeader('Content-Length', String(buf.byteLength));
    res.end(buf);
  });

  await new Promise<void>((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve());
  });
  const addr = server.address();
  if (!addr || typeof addr === 'string') {
    throw new Error('Failed to bind temp asset server');
  }
  return {
    url: `http://127.0.0.1:${addr.port}`,
    close: () =>
      new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      })
  };
}

const cleanupPaths: string[] = [];
const cleanupClosers: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (cleanupClosers.length > 0) {
    await cleanupClosers.pop()!();
  }
  while (cleanupPaths.length > 0) {
    await rm(cleanupPaths.pop()!, { recursive: true, force: true });
  }
});

describe('AssetDiskCache.listCachedAssetHashes', () => {
  it('returns empty list for missing or empty cache directories', async () => {
    const missingDir = path.join(os.tmpdir(), `tabgrid-missing-${Date.now()}-${Math.random()}`);
    const missingCache = new AssetDiskCache({ cacheDir: missingDir });
    expect(missingCache.listCachedAssetHashes()).toEqual([]);

    const emptyDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-affinity-empty-'));
    cleanupPaths.push(emptyDir);
    const emptyCache = new AssetDiskCache({ cacheDir: emptyDir });
    expect(emptyCache.listCachedAssetHashes()).toEqual([]);
  });

  it('tracks MRU order across stores, promotes hits, and removes LRU-evicted hashes', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-affinity-mru-'));
    cleanupPaths.push(cacheDir);

    const buf1 = Buffer.alloc(600, 1);
    const buf2 = Buffer.alloc(600, 2);
    const buf3 = Buffer.alloc(600, 3);
    const h1 = sha256Hex(buf1);
    const h2 = sha256Hex(buf2);
    const h3 = sha256Hex(buf3);

    const srv = await startTempAssetServer({
      '/a.bin': buf1,
      '/b.bin': buf2,
      '/c.bin': buf3
    });
    cleanupClosers.push(() => srv.close());

    // Budget holds 2 files (1200 <= 1300 < 1800)
    const cache = new AssetDiskCache({ cacheDir, maxBytes: 1300, baseUrl: srv.url });

    // Store a then b -> MRU is [h2, h1]
    const r1 = await cache.getOrFetch({ url: '/a.bin', sha256: h1 });
    const r2 = await cache.getOrFetch({ url: '/b.bin', sha256: h2 });
    expect(cache.listCachedAssetHashes()).toEqual([h2, h1]);

    // Hit a -> promotes h1 to most-recently-used: [h1, h2]
    // Also set older mtime on r2 so disk LRU eviction evicts r2 when r3 arrives
    const oldTime = new Date(Date.now() - 30_000);
    await utimes(r2.filePath, oldTime, oldTime);
    const hit1 = await cache.getOrFetch({ url: '/a.bin', sha256: h1 });
    expect(hit1.hit).toBe(true);
    expect(cache.listCachedAssetHashes()).toEqual([h1, h2]);

    // Store c -> r2 is evicted by LRU, leaving [h3, h1]
    await cache.getOrFetch({ url: '/c.bin', sha256: h3 });
    expect(cache.listCachedAssetHashes()).toEqual([h3, h1]);
    expect(cache.listCachedAssetHashes()).not.toContain(h2);
    expect(r1.sha256).toBe(h1);
  });

  it('caps returned hashes at maxCount <= 64 and respects smaller maxCount bounds', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-affinity-cap-'));
    cleanupPaths.push(cacheDir);

    const payloads = new Map<string, Buffer>();
    const hashes: string[] = [];
    for (let i = 0; i < 70; i++) {
      const payload = Buffer.from(`asset-payload-${i}`, 'utf8');
      const h = sha256Hex(payload);
      payloads.set(`http://127.0.0.1:9999/f-${i}.bin`, payload);
      hashes.push(h);
    }

    const cache = new AssetDiskCache({
      cacheDir,
      baseUrl: 'http://127.0.0.1:9999',
      fetchImpl: async (input) => {
        const key = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
        const body = payloads.get(key);
        if (!body) {
          return new Response('Not found', { status: 404 });
        }
        return new Response(new Uint8Array(body), { status: 200 });
      }
    });
    for (let i = 0; i < hashes.length; i++) {
      await cache.getOrFetch({ url: `/f-${i}.bin`, sha256: hashes[i]! });
    }

    const defaultList = cache.listCachedAssetHashes();
    expect(defaultList).toHaveLength(64);
    expect(defaultList[0]).toBe(hashes[69]);
    expect(defaultList[63]).toBe(hashes[6]);

    const overCapList = cache.listCachedAssetHashes(200);
    expect(overCapList).toHaveLength(64);
    expect(overCapList).toEqual(defaultList);

    expect(cache.listCachedAssetHashes(5)).toEqual([
      hashes[69],
      hashes[68],
      hashes[67],
      hashes[66],
      hashes[65]
    ]);
    expect(cache.listCachedAssetHashes(0)).toEqual([]);
    expect(cache.listCachedAssetHashes(-3)).toEqual([]);
  }, 15_000);

  it('scans pre-existing sha256-* files on startup in MRU order and excludes bare hex, .tmp, non-hex, url-*, and symlinks', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-affinity-scan-'));
    const outsideDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-affinity-outside-'));
    cleanupPaths.push(cacheDir, outsideDir);

    const hashOld = 'a'.repeat(64);
    const hashMidUpper = 'B'.repeat(64);
    const hashNew = 'c'.repeat(64);
    const hashSymlink = 'd'.repeat(64);
    const hashBareHex = '0'.repeat(64);
    const outsideTarget = path.join(outsideDir, 'secret.bin');

    const oldFile = path.join(cacheDir, `sha256-${hashOld}`);
    const midFile = path.join(cacheDir, `sha256-${hashMidUpper}`);
    const newFile = path.join(cacheDir, `sha256-${hashNew}`);

    await writeFile(oldFile, 'old', 'utf8');
    await writeFile(midFile, 'mid', 'utf8');
    await writeFile(newFile, 'new', 'utf8');
    await writeFile(outsideTarget, 'outside', 'utf8');

    // Noise / non-sha256-prefixed files that must be ignored
    await writeFile(path.join(cacheDir, hashBareHex), 'bare-hex', 'utf8');
    await writeFile(path.join(cacheDir, `.sha256-${'e'.repeat(64)}.123.tmp`), 'tmp', 'utf8');
    await writeFile(path.join(cacheDir, `${'f'.repeat(64)}.tmp`), 'tmp2', 'utf8');
    await writeFile(path.join(cacheDir, `url-${'1'.repeat(64)}`), 'url-keyed', 'utf8');
    await writeFile(path.join(cacheDir, 'readme.txt'), 'text', 'utf8');
    await writeFile(path.join(cacheDir, 'sha256-not-hex'), 'bad', 'utf8');
    await writeFile(path.join(cacheDir, 'deadbeef'), 'short', 'utf8');
    await writeFile(path.join(cacheDir, `.${'9'.repeat(64)}`), 'hidden', 'utf8');

    try {
      await symlink(outsideTarget, path.join(cacheDir, `sha256-${hashSymlink}`));
    } catch (err) {
      if ((err as NodeJS.ErrnoException)?.code !== 'EPERM') {
        throw err;
      }
    }

    const baseMs = Date.now();
    await utimes(oldFile, new Date(baseMs - 30_000), new Date(baseMs - 30_000));
    await utimes(midFile, new Date(baseMs - 20_000), new Date(baseMs - 20_000));
    await utimes(newFile, new Date(baseMs - 10_000), new Date(baseMs - 10_000));

    const cache = new AssetDiskCache({ cacheDir });
    expect(cache.listCachedAssetHashes()).toEqual([
      hashNew,
      hashMidUpper.toLowerCase(),
      hashOld
    ]);
    expect(cache.listCachedAssetHashes()).not.toContain(hashBareHex);

    // Prunes vanished files removed externally from disk
    await unlink(midFile);
    expect(cache.listCachedAssetHashes()).toEqual([hashNew, hashOld]);

    // Also verify URL-keyed getOrFetch without sha256 does not pollute listCachedAssetHashes
    const srv = await startTempAssetServer({ '/unverified.bin': Buffer.from('url-only', 'utf8') });
    cleanupClosers.push(() => srv.close());
    const urlCache = new AssetDiskCache({ cacheDir, baseUrl: srv.url });
    await urlCache.getOrFetch({ url: '/unverified.bin' });
    expect(urlCache.listCachedAssetHashes()).toEqual([hashNew, hashOld]);
  });

  it('caps in-memory mruHashes at 256 entries across large caches', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-affinity-256-'));
    cleanupPaths.push(cacheDir);

    const hashes: string[] = [];
    const srvFiles = new Map<string, Buffer>();
    for (let i = 0; i < 270; i++) {
      const payload = Buffer.from(`mru-cap-${i}`, 'utf8');
      const h = sha256Hex(payload);
      hashes.push(h);
      srvFiles.set(`http://127.0.0.1:9999/item-${i}.bin`, payload);
    }

    const cache = new AssetDiskCache({
      cacheDir,
      baseUrl: 'http://127.0.0.1:9999',
      fetchImpl: async (input) => {
        const key = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
        const body = srvFiles.get(key);
        return body
          ? new Response(new Uint8Array(body), { status: 200 })
          : new Response('Not found', { status: 404 });
      }
    });

    for (let i = 0; i < hashes.length; i++) {
      await cache.getOrFetch({ url: `/item-${i}.bin`, sha256: hashes[i]! });
    }

    // Delete the newest 206 files externally so only items 0..63 remain on disk;
    // since mruHashes is capped at 256 (items 14..269), items 0..13 were dropped from MRU.
    for (let i = 64; i < 270; i++) {
      await unlink(path.join(cacheDir, `sha256-${hashes[i]}`));
    }
    const remaining = cache.listCachedAssetHashes(64);
    expect(remaining).toHaveLength(50); // items 14..63
    expect(remaining[0]).toBe(hashes[63]);
    expect(remaining[49]).toBe(hashes[14]);
  }, 20_000);
});

describe('CommandExecutor scriptAsset argument resolution', () => {
  it('resolveEffectiveScriptArgs rewrites scriptFilename/scriptAssetRaw in-place and prepends even when other .py args are present', () => {
    const dest = '/tmp/tabgrid-assets-1/train.py';
    expect(
      resolveEffectiveScriptArgs(['train.py', '--eval-script', 'other.py'], dest, 'train.py', 'train.py')
    ).toEqual([dest, '--eval-script', 'other.py']);
    expect(
      resolveEffectiveScriptArgs(['-u', 'train.py', '--eval-script', 'other.py'], dest, 'train.py', 'train.py')
    ).toEqual(['-u', dest, '--eval-script', 'other.py']);
    expect(
      resolveEffectiveScriptArgs(['--eval-script', 'other.py'], dest, 'train.py', 'train.py')
    ).toEqual([dest, '--eval-script', 'other.py']);
    expect(
      resolveEffectiveScriptArgs(['-c', 'print(1)'], dest, 'train.py', 'train.py')
    ).toEqual(['-c', 'print(1)']);
  });

  it('rewrites scriptFilename in args to scriptDestPath and prepends scriptDestPath even when args contain another .py file', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-cmd-rewrite-'));
    cleanupPaths.push(cacheDir);

    const scriptBody = [
      'import fs from "node:fs";',
      'import path from "node:path";',
      'fs.writeFileSync(',
      '  path.join(process.env.TABGRID_RESULT_DIR, "result.json"),',
      '  JSON.stringify({ argv: process.argv.slice(1) }),',
      '  "utf8"',
      ');'
    ].join('\n');
    const scriptSha = sha256Hex(scriptBody);

    const srv = await startTempAssetServer({
      '/scripts/train.mjs': scriptBody
    });
    cleanupClosers.push(() => srv.close());

    const cache = new AssetDiskCache({ cacheDir, baseUrl: srv.url });
    const exec = new CommandExecutor({
      enabled: true,
      coordinatorUrl: srv.url,
      assetCache: cache
    });

    const makeCtx = (args: string[]): ExecutorContext => ({
      task: {
        id: 'tsk-rewrite',
        jobId: 'job-rewrite',
        key: 'rewrite',
        executor: 'command',
        payload: {
          command: process.execPath,
          args,
          scriptAsset: 'train.mjs'
        },
        assets: [
          {
            id: 'train.mjs',
            url: '/scripts/train.mjs',
            sha256: scriptSha
          }
        ],
        status: 'leased',
        priority: 0,
        attempts: 1,
        maxAttempts: 1,
        timeoutMs: 10_000,
        progress: 0,
        createdAt: Date.now(),
        updatedAt: Date.now()
      },
      capabilities: probeNodeCapabilities({ runBenchmark: false }),
      fetchAsset: async () => new ArrayBuffer(0),
      reportProgress: () => {},
      signal: new AbortController().signal
    });

    // 1. args starts with scriptFilename and also contains another .py arg
    const res1 = await exec.execute(makeCtx(['train.mjs', '--eval-script', 'other.py']));
    const out1 = res1.structuredResult as { argv: string[] };
    expect(path.isAbsolute(out1.argv[0]!)).toBe(true);
    expect(path.basename(out1.argv[0]!)).toBe('train.mjs');
    expect(out1.argv.slice(1)).toEqual(['--eval-script', 'other.py']);

    // 2. args omits scriptFilename and contains another .py arg -> still prepends scriptDestPath
    const res2 = await exec.execute(makeCtx(['--eval-script', 'other.py']));
    const out2 = res2.structuredResult as { argv: string[] };
    expect(path.isAbsolute(out2.argv[0]!)).toBe(true);
    expect(path.basename(out2.argv[0]!)).toBe('train.mjs');
    expect(out2.argv.slice(1)).toEqual(['--eval-script', 'other.py']);
  });
});

describe('runTerminalWorker cachedAssetHashes affinity reporting', () => {
  it('reports disk-cached SHA-256 hashes on registration and updates them on periodic heartbeats', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-worker-affinity-'));
    cleanupPaths.push(cacheDir);

    const preExistingData = Buffer.from('preexisting-checkpoint-weights', 'utf8');
    const preExistingHash = sha256Hex(preExistingData);
    await writeFile(path.join(cacheDir, `sha256-${preExistingHash}`), preExistingData);

    const scriptContent = [
      'import fs from "node:fs";',
      'import path from "node:path";',
      'const dataset = fs.readFileSync(path.join(process.env.TABGRID_ASSETS_DIR, "dataset.bin"), "utf8");',
      'fs.writeFileSync(path.join(process.env.TABGRID_RESULT_DIR, "result.json"), JSON.stringify({ len: dataset.length }), "utf8");'
    ].join('\n');
    const scriptHash = sha256Hex(scriptContent);
    const datasetContent = Buffer.from('new-dataset-shard-bytes', 'utf8');
    const datasetHash = sha256Hex(datasetContent);

    const assetSrv = await startTempAssetServer({
      '/run.mjs': scriptContent,
      '/dataset.bin': datasetContent
    });
    cleanupClosers.push(() => assetSrv.close());

    const store = new GridStore(':memory:');
    const server: CoordinatorServer = createCoordinatorServer({
      store,
      reaperIntervalMs: 0
    });
    const url = await server.start(0, '127.0.0.1');
    const ac = new AbortController();

    try {
      const workerPromise = runTerminalWorker({
        url,
        workerId: 'term-cache-affinity-1',
        name: 'affinity-box',
        allowTrustedCommands: true,
        assetCacheDir: cacheDir,
        runBenchmark: false,
        json: true,
        heartbeatIntervalMs: 40,
        pollMinBackoffMs: 25,
        pollMaxBackoffMs: 50,
        signal: ac.signal,
        loadWebGpu: async () => null,
        loadOnnxRuntime: async () => null,
        probeNvidiaGpu: async () => null,
        probeAppleSiliconGpu: async () => null,
        probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
        stdout: () => {}
      });

      // 1) Registration capabilities include pre-existing cached hash
      const regDeadline = Date.now() + 5_000;
      let registeredHashes = store.getWorker('term-cache-affinity-1')?.capabilities.cachedAssetHashes;
      while (!registeredHashes) {
        if (Date.now() >= regDeadline) {
          throw new Error('Timed out waiting for worker registration with cachedAssetHashes');
        }
        await sleep(25);
        registeredHashes = store.getWorker('term-cache-affinity-1')?.capabilities.cachedAssetHashes;
      }
      expect(registeredHashes).toEqual([preExistingHash]);

      // 2) Dispatch command task that fetches new SHA-256 assets into assetCacheDir
      const jobRes = await fetch(`${url}/api/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: 'cache-affinity-update',
          defaultAssets: [
            {
              id: 'dataset.bin',
              url: `${assetSrv.url}/dataset.bin`,
              sha256: datasetHash
            }
          ],
          tasks: [
            {
              key: 'cmd-fetch-new-asset',
              executor: 'command',
              assets: [
                {
                  id: 'run.mjs',
                  url: `${assetSrv.url}/run.mjs`,
                  sha256: scriptHash
                }
              ],
              payload: {
                command: process.execPath,
                scriptAsset: 'run.mjs'
              },
              requirements: { requireCommand: true }
            }
          ]
        })
      });
      expect(jobRes.ok).toBe(true);
      const created = (await jobRes.json()) as { job: { id: string } };

      // Wait for task completion and heartbeat update on coordinator
      const hbDeadline = Date.now() + 10_000;
      let updatedHashes: string[] | undefined;
      while (Date.now() < hbDeadline) {
        const w = store.getWorker('term-cache-affinity-1');
        const hashes = w?.capabilities.cachedAssetHashes ?? [];
        const job = store.getJob(created.job.id);
        if (
          job?.status === 'completed' &&
          hashes.includes(datasetHash) &&
          hashes.includes(scriptHash)
        ) {
          updatedHashes = hashes;
          break;
        }
        await sleep(25);
      }

      expect(updatedHashes).toBeDefined();
      expect(updatedHashes).toContain(preExistingHash);
      expect(updatedHashes).toContain(datasetHash);
      expect(updatedHashes).toContain(scriptHash);
      // Most recently cached assets appear ahead of pre-existing asset
      expect(updatedHashes!.indexOf(datasetHash)).toBeLessThan(
        updatedHashes!.indexOf(preExistingHash)
      );

      ac.abort();
      await workerPromise;
    } finally {
      ac.abort();
      await server.stop();
      store.close();
    }
  }, 15_000);

  it('sends top-level cachedAssetHashes only on change (without duplicating into capabilities) and sends [] when transitioning to empty', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-worker-delta-'));
    cleanupPaths.push(cacheDir);

    const initialData = Buffer.from('initial-cached-blob', 'utf8');
    const initialHash = sha256Hex(initialData);
    const cachedFilePath = path.join(cacheDir, `sha256-${initialHash}`);
    await writeFile(cachedFilePath, initialData);

    const store = new GridStore(':memory:');
    const coord: CoordinatorServer = createCoordinatorServer({
      store,
      reaperIntervalMs: 0,
      sseKeepaliveMs: 0
    });
    const realUrl = await coord.start(0, '127.0.0.1');
    const realTarget = new URL(realUrl);

    const heartbeatPayloads: Array<Record<string, unknown>> = [];
    const proxyServer = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (chunk) => chunks.push(Buffer.from(chunk)));
      req.on('end', () => {
        const rawBody = Buffer.concat(chunks);
        const reqPath = (req.url ?? '/').split('?')[0] ?? '/';
        if (/^\/api\/workers\/[^/]+\/heartbeat$/.test(reqPath) && req.method === 'POST') {
          const parsed = rawBody.byteLength > 0 ? (JSON.parse(rawBody.toString('utf8')) as Record<string, unknown>) : {};
          heartbeatPayloads.push(parsed);
        }
        const upstreamReq = http.request(
          {
            hostname: realTarget.hostname,
            port: realTarget.port,
            path: req.url,
            method: req.method,
            headers: req.headers
          },
          (upstreamRes) => {
            res.writeHead(upstreamRes.statusCode ?? 500, upstreamRes.headers);
            upstreamRes.pipe(res);
          }
        );
        upstreamReq.on('error', (err) => {
          if (!res.headersSent) {
            res.statusCode = 502;
          }
          res.end(String(err));
        });
        if (rawBody.byteLength > 0) {
          upstreamReq.write(rawBody);
        }
        upstreamReq.end();
      });
    });

    await new Promise<void>((resolve) => proxyServer.listen(0, '127.0.0.1', () => resolve()));
    const proxyAddr = proxyServer.address() as { port: number };
    const proxyUrl = `http://127.0.0.1:${proxyAddr.port}`;

    const ac = new AbortController();
    const workerPromise = runTerminalWorker({
      url: proxyUrl,
      workerId: 'term-delta-1',
      name: 'delta-box',
      assetCacheDir: cacheDir,
      runBenchmark: false,
      json: true,
      heartbeatIntervalMs: 35,
      pollMinBackoffMs: 25,
      pollMaxBackoffMs: 40,
      signal: ac.signal,
      loadWebGpu: async () => null,
      loadOnnxRuntime: async () => null,
      probeNvidiaGpu: async () => null,
      probeAppleSiliconGpu: async () => null,
      probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
      stdout: () => {}
    });

    try {
      // Wait for at least 2 unchanged heartbeats
      const d1 = Date.now() + 5_000;
      while (heartbeatPayloads.length < 2) {
        if (Date.now() >= d1) {
          throw new Error('Timed out waiting for initial heartbeats');
        }
        await sleep(20);
      }

      // Neither unchanged heartbeat should carry cachedAssetHashes or capabilities.cachedAssetHashes
      for (const hb of heartbeatPayloads) {
        expect(hb.cachedAssetHashes).toBeUndefined();
        const caps = hb.capabilities as Record<string, unknown> | undefined;
        expect(caps?.cachedAssetHashes).toBeUndefined();
      }

      // Remove cached file externally -> next heartbeat must report cachedAssetHashes: []
      const countBeforeDelete = heartbeatPayloads.length;
      await unlink(cachedFilePath);

      const d2 = Date.now() + 5_000;
      let clearedPayload: Record<string, unknown> | undefined;
      while (Date.now() < d2) {
        clearedPayload = heartbeatPayloads
          .slice(countBeforeDelete)
          .find((hb) => Array.isArray(hb.cachedAssetHashes));
        if (clearedPayload) {
          break;
        }
        await sleep(20);
      }

      expect(clearedPayload).toBeDefined();
      expect(clearedPayload!.cachedAssetHashes).toEqual([]);
      expect((clearedPayload!.capabilities as Record<string, unknown> | undefined)?.cachedAssetHashes).toBeUndefined();

      // Subsequent heartbeats while still empty should omit cachedAssetHashes again
      const clearedIndex = heartbeatPayloads.indexOf(clearedPayload!);
      const d3 = Date.now() + 5_000;
      while (heartbeatPayloads.length <= clearedIndex + 2) {
        if (Date.now() >= d3) {
          throw new Error('Timed out waiting for steady empty heartbeat');
        }
        await sleep(20);
      }
      expect(heartbeatPayloads[clearedIndex + 1]!.cachedAssetHashes).toBeUndefined();
    } finally {
      ac.abort();
      await workerPromise;
      await new Promise<void>((resolve) => proxyServer.close(() => resolve()));
      await coord.stop();
      store.close();
    }
  }, 15_000);
});
