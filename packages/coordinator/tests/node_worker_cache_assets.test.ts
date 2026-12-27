import { createHash } from 'node:crypto';
import http from 'node:http';
import {
  lstat,
  mkdtemp,
  readdir,
  readFile,
  rm,
  stat,
  symlink,
  utimes,
  writeFile
} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  TABGRID_RESTART_EXIT_CODE,
  validateCapabilities,
  type TaskRecord
} from '@tabgrid/protocol';
import type { ExecutorContext } from '@tabgrid/engine';
import {
  AssetDiskCache,
  buildSanitizedCommandEnv,
  CommandExecutor,
  createPeriodicGpuTelemetryCache,
  detectPythonMlEnvironment,
  parsePythonEnvProbeOutput,
  probeNodeCapabilities,
  probeNodeCapabilitiesAsync,
  resetPeriodicGpuTelemetryCache,
  resolvePersistentWorkerId,
  runTerminalWorker,
  samplePeriodicGpuTelemetry,
  terminateProcessTree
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
  requests: Array<{ url: string; headers: http.IncomingHttpHeaders }>;
  close(): Promise<void>;
}

async function startTempAssetServer(
  files: Record<string, Buffer | string>
): Promise<TempAssetServer> {
  const requests: Array<{ url: string; headers: http.IncomingHttpHeaders }> = [];
  const server = http.createServer((req, res) => {
    const reqUrl = req.url ?? '/';
    requests.push({ url: reqUrl, headers: req.headers });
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
    requests,
    close: () =>
      new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      })
  };
}

const cleanupPaths: string[] = [];
const cleanupClosers: Array<() => Promise<void>> = [];

afterEach(async () => {
  resetPeriodicGpuTelemetryCache();
  while (cleanupClosers.length > 0) {
    await cleanupClosers.pop()!();
  }
  while (cleanupPaths.length > 0) {
    await rm(cleanupPaths.pop()!, { recursive: true, force: true });
  }
});

describe('AssetDiskCache', () => {
  it('defaults to ~/.tabgrid/cache and 2048 MB (overridable via TABGRID_ASSET_CACHE_MAX_MB)', () => {
    const homeDir = path.join(os.tmpdir(), 'fake-home-tabgrid');
    const defCache = new AssetDiskCache({ homeDir, env: {} });
    expect(defCache.cacheDir).toBe(path.join(homeDir, '.tabgrid', 'cache'));
    expect(defCache.maxBytes).toBe(2048 * 1024 * 1024);

    const envCache = new AssetDiskCache({
      homeDir,
      env: { TABGRID_ASSET_CACHE_MAX_MB: '512' }
    });
    expect(envCache.maxBytes).toBe(512 * 1024 * 1024);
  });

  it('handles cache miss, streaming SHA-256 verification, atomic write, and mtime-updated cache hit', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-disk-cache-'));
    cleanupPaths.push(cacheDir);

    const payloadA = Buffer.from('print("hello from cached asset")\n', 'utf8');
    const hashA = sha256Hex(payloadA);
    const payloadB = Buffer.from('binary-weights-payload-123456', 'utf8');

    const srv = await startTempAssetServer({
      '/a.py': payloadA,
      '/b.bin': payloadB
    });
    cleanupClosers.push(() => srv.close());

    const cache = new AssetDiskCache({ cacheDir, baseUrl: srv.url });

    // 1) Miss with sha256 + custom header
    const missRes = await cache.getOrFetch({
      url: '/a.py',
      sha256: hashA,
      filename: 'a.py',
      headers: { 'X-Test-Header': 'ok' }
    });
    expect(missRes.hit).toBe(false);
    expect(missRes.sha256).toBe(hashA);
    expect(missRes.sizeBytes).toBe(payloadA.byteLength);
    expect(await readFile(missRes.filePath)).toEqual(payloadA);
    expect(srv.requests).toHaveLength(1);
    expect(srv.requests[0]!.headers['x-test-header']).toBe('ok');

    // No leftover .tmp files
    const entriesAfterMiss = await readdir(cacheDir);
    expect(entriesAfterMiss.some((n) => n.endsWith('.tmp'))).toBe(false);

    // 2) Set old mtime, then hit should update mtime without hitting server
    const pastTime = new Date(Date.now() - 60_000);
    await utimes(missRes.filePath, pastTime, pastTime);
    const beforeHitMtime = (await stat(missRes.filePath)).mtimeMs;

    const hitRes = await cache.getOrFetch({
      url: `${srv.url}/other-url-same-sha.py`,
      sha256: hashA,
      filename: 'renamed.py'
    });
    expect(hitRes.hit).toBe(true);
    expect(hitRes.filePath).toBe(missRes.filePath);
    expect(srv.requests).toHaveLength(1);
    const afterHitMtime = (await stat(hitRes.filePath)).mtimeMs;
    expect(afterHitMtime).toBeGreaterThan(beforeHitMtime);

    // 3) URL-keyed hit/miss when sha256 is omitted
    const urlMiss = await cache.getOrFetch({ url: '/b.bin' });
    expect(urlMiss.hit).toBe(false);
    expect(srv.requests).toHaveLength(2);

    const urlHit = await cache.getOrFetch({ url: `${srv.url}/b.bin` });
    expect(urlHit.hit).toBe(true);
    expect(urlHit.filePath).toBe(urlMiss.filePath);
    expect(srv.requests).toHaveLength(2);
  });

  it('rejects SHA-256 mismatch and cleans up temporary file without poisoning cache', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-disk-badsha-'));
    cleanupPaths.push(cacheDir);

    const srv = await startTempAssetServer({
      '/tampered.bin': Buffer.from('corrupted-bytes', 'utf8')
    });
    cleanupClosers.push(() => srv.close());

    const cache = new AssetDiskCache({ cacheDir, baseUrl: srv.url });
    const wrongSha = 'a'.repeat(64);

    await expect(
      cache.getOrFetch({ url: '/tampered.bin', sha256: wrongSha })
    ).rejects.toThrow(/SHA-256 mismatch/i);

    const remaining = await readdir(cacheDir);
    expect(remaining).toEqual([]);
  });

  it('evicts least-recently-used entries by mtime when exceeding maxBytes', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-disk-lru-'));
    cleanupPaths.push(cacheDir);

    const buf1 = Buffer.alloc(600, 1);
    const buf2 = Buffer.alloc(600, 2);
    const buf3 = Buffer.alloc(600, 3);
    const srv = await startTempAssetServer({
      '/f1.bin': buf1,
      '/f2.bin': buf2,
      '/f3.bin': buf3
    });
    cleanupClosers.push(() => srv.close());

    // Budget = 1300 bytes: fits 2 files (1200 bytes), evicts oldest when 3rd arrives (1800 > 1300)
    const cache = new AssetDiskCache({ cacheDir, maxBytes: 1300, baseUrl: srv.url });

    const r1 = await cache.getOrFetch({ url: '/f1.bin', sha256: sha256Hex(buf1) });
    const r2 = await cache.getOrFetch({ url: '/f2.bin', sha256: sha256Hex(buf2) });

    // Explicitly order mtimes: r1 newer than r2 so r2 is LRU
    const nowMs = Date.now();
    await utimes(r2.filePath, new Date(nowMs - 20_000), new Date(nowMs - 20_000));
    await utimes(r1.filePath, new Date(nowMs - 5_000), new Date(nowMs - 5_000));

    // Fetch r3 -> r2 should be evicted, r1 and r3 kept
    const r3 = await cache.getOrFetch({ url: '/f3.bin', sha256: sha256Hex(buf3) });

    const files = await readdir(cacheDir);
    expect(files).toContain(path.basename(r1.filePath));
    expect(files).toContain(path.basename(r3.filePath));
    expect(files).not.toContain(path.basename(r2.filePath));
  });

  it('rejects path traversal and directory separators in filename', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-disk-trav-'));
    cleanupPaths.push(cacheDir);
    const cache = new AssetDiskCache({ cacheDir });

    for (const badName of [
      '../evil.py',
      '..\\evil.py',
      'sub/dir.py',
      'sub\\dir.py',
      '..',
      '.',
      '',
      'a..b.py',
      'bad\0name.py'
    ]) {
      await expect(
        cache.getOrFetch({
          url: 'http://127.0.0.1:9999/file.py',
          filename: badName
        })
      ).rejects.toThrow(/Invalid asset filename/i);
    }
  });
});

describe('CommandExecutor TABGRID_URL, TABGRID_RESULT_DIR, scriptAsset, and defaultAssets', () => {
  function makeCommandCtx(overrides: {
    payload: Record<string, unknown>;
    assets?: TaskRecord['assets'];
    defaultAssets?: TaskRecord['assets'];
    capabilities?: ReturnType<typeof probeNodeCapabilities>;
  }): ExecutorContext {
    const baseCaps = overrides.capabilities ?? probeNodeCapabilities({ runBenchmark: false });
    const ctx: ExecutorContext & { job?: { defaultAssets?: TaskRecord['assets'] } } = {
      task: {
        id: 'tsk-cmd-assets',
        jobId: 'job-cmd-assets',
        key: 'cmd-assets',
        executor: 'command',
        payload: overrides.payload,
        assets: overrides.assets ?? [],
        status: 'leased',
        priority: 0,
        attempts: 1,
        maxAttempts: 1,
        timeoutMs: 10_000,
        progress: 0,
        createdAt: Date.now(),
        updatedAt: Date.now()
      },
      capabilities: baseCaps,
      fetchAsset: async () => new ArrayBuffer(0),
      reportProgress: () => {},
      signal: new AbortController().signal,
      ...(overrides.defaultAssets ? { job: { defaultAssets: overrides.defaultAssets } } : {})
    };
    return ctx;
  }

  it('injects TABGRID_URL (without auth tokens), NODE_EXTRA_CA_CERTS, TABGRID_PYTHON, TABGRID_RESULT_DIR, and attaches structuredResult', async () => {
    const saved = {
      TABGRID_TOKEN: process.env.TABGRID_TOKEN,
      TABGRID_AUTH_TOKEN: process.env.TABGRID_AUTH_TOKEN,
      NODE_EXTRA_CA_CERTS: process.env.NODE_EXTRA_CA_CERTS
    };
    process.env.TABGRID_TOKEN = 'secret-token-must-not-leak';
    process.env.TABGRID_AUTH_TOKEN = 'secret-auth-must-not-leak';
    process.env.NODE_EXTRA_CA_CERTS = '/etc/ssl/custom-ca.pem';

    try {
      const exec = new CommandExecutor({
        enabled: true,
        coordinatorUrl: 'https://user:pass@coord.local:8443/'
      });
      const caps = {
        ...probeNodeCapabilities({ runBenchmark: false }),
        python: { path: '/opt/tabgrid-venv/bin/python', version: '3.12.1' }
      };

      const script = [
        'const fs = require("node:fs");',
        'const path = require("node:path");',
        'const out = {',
        '  tabgridUrl: process.env.TABGRID_URL ?? null,',
        '  resultDir: process.env.TABGRID_RESULT_DIR ?? null,',
        '  caCerts: process.env.NODE_EXTRA_CA_CERTS ?? null,',
        '  py: process.env.TABGRID_PYTHON ?? null,',
        '  token: process.env.TABGRID_TOKEN ?? null,',
        '  authToken: process.env.TABGRID_AUTH_TOKEN ?? null',
        '};',
        'fs.writeFileSync(path.join(process.env.TABGRID_RESULT_DIR, "result.json"), JSON.stringify({ ok: true, loss: 0.125, metrics: [1, 2] }), "utf8");',
        'console.log(JSON.stringify(out));'
      ].join('\n');

      const res = await exec.execute(
        makeCommandCtx({
          capabilities: caps,
          payload: {
            command: process.execPath,
            args: ['-e', script]
          }
        })
      );

      const printed = JSON.parse(res.stdoutTail.trim()) as {
        tabgridUrl: string;
        resultDir: string;
        caCerts: string;
        py: string;
        token: string | null;
        authToken: string | null;
      };
      expect(printed.tabgridUrl).toBe('https://coord.local:8443');
      expect(printed.resultDir).toBeTruthy();
      expect(printed.caCerts).toBe('/etc/ssl/custom-ca.pem');
      expect(printed.py).toBe('/opt/tabgrid-venv/bin/python');
      expect(printed.token).toBeNull();
      expect(printed.authToken).toBeNull();

      expect(res.structuredResult).toEqual({
        ok: true,
        loss: 0.125,
        metrics: [1, 2]
      });

      // Temp TABGRID_RESULT_DIR should be cleaned up automatically after execute()
      await expect(stat(printed.resultDir)).rejects.toThrow();
    } finally {
      for (const [k, v] of Object.entries(saved)) {
        if (v === undefined) {
          delete process.env[k];
        } else {
          process.env[k] = v;
        }
      }
    }
  });

  it('ignores oversized (> 2 MB) or malformed result.json safely', async () => {
    const exec = new CommandExecutor({ enabled: true });

    const bigScript = [
      'const fs = require("node:fs");',
      'const path = require("node:path");',
      'const huge = JSON.stringify({ pad: "x".repeat(2 * 1024 * 1024 + 64) });',
      'fs.writeFileSync(path.join(process.env.TABGRID_RESULT_DIR, "result.json"), huge, "utf8");'
    ].join('\n');
    const bigRes = await exec.execute(
      makeCommandCtx({
        payload: { command: process.execPath, args: ['-e', bigScript] }
      })
    );
    expect(bigRes.structuredResult).toBeUndefined();

    const badJsonScript = [
      'const fs = require("node:fs");',
      'const path = require("node:path");',
      'fs.writeFileSync(path.join(process.env.TABGRID_RESULT_DIR, "result.json"), "{not-valid-json", "utf8");'
    ].join('\n');
    const badRes = await exec.execute(
      makeCommandCtx({
        payload: { command: process.execPath, args: ['-e', badJsonScript] }
      })
    );
    expect(badRes.structuredResult).toBeUndefined();
  });

  it('materializes scriptAsset and defaultAssets via AssetDiskCache, runs scriptAsset without explicit script arg, and cleans up per-task dirs', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-cmd-cache-'));
    cleanupPaths.push(cacheDir);

    const scriptBody = [
      'import fs from "node:fs";',
      'import path from "node:path";',
      'const cfg = JSON.parse(fs.readFileSync(path.join(process.env.TABGRID_ASSETS_DIR, "config.json"), "utf8"));',
      'const out = {',
      '  args: process.argv.slice(2),',
      '  scriptPath: process.env.TABGRID_SCRIPT_PATH,',
      '  assetsDir: process.env.TABGRID_ASSETS_DIR,',
      '  cfg',
      '};',
      'fs.writeFileSync(path.join(process.env.TABGRID_RESULT_DIR, "result.json"), JSON.stringify(out), "utf8");'
    ].join('\n');
    const cfgBody = JSON.stringify({ lr: 0.001, model: 'tiny' });

    const srv = await startTempAssetServer({
      '/scripts/run_task.mjs': scriptBody,
      '/assets/config.json': cfgBody
    });
    cleanupClosers.push(() => srv.close());

    const cache = new AssetDiskCache({ cacheDir, baseUrl: srv.url });
    const exec = new CommandExecutor({
      enabled: true,
      coordinatorUrl: srv.url,
      assetCache: cache
    });

    const res = await exec.execute(
      makeCommandCtx({
        defaultAssets: [
          {
            id: 'config.json',
            url: '/assets/config.json',
            sha256: sha256Hex(cfgBody)
          }
        ],
        assets: [
          {
            id: 'run_task.mjs',
            url: '/scripts/run_task.mjs',
            sha256: sha256Hex(scriptBody)
          }
        ],
        payload: {
          command: process.execPath,
          args: ['--batch', '16'],
          scriptAsset: 'run_task.mjs'
        }
      })
    );

    const structured = res.structuredResult as {
      args: string[];
      scriptPath: string;
      assetsDir: string;
      cfg: { lr: number; model: string };
    };
    expect(structured.args).toEqual(['--batch', '16']);
    expect(path.basename(structured.scriptPath)).toBe('run_task.mjs');
    expect(structured.scriptPath.startsWith(structured.assetsDir)).toBe(true);
    expect(structured.cfg).toEqual({ lr: 0.001, model: 'tiny' });
    expect(srv.requests).toHaveLength(2);

    // Per-task assets dir cleaned up, while persistent disk cache retains entries for hit reuse
    await expect(stat(structured.assetsDir)).rejects.toThrow();

    // Second run hits disk cache with 0 additional HTTP requests
    const res2 = await exec.execute(
      makeCommandCtx({
        defaultAssets: [
          {
            id: 'config.json',
            url: '/assets/config.json',
            sha256: sha256Hex(cfgBody)
          }
        ],
        assets: [
          {
            id: 'run_task.mjs',
            url: '/scripts/run_task.mjs',
            sha256: sha256Hex(scriptBody)
          }
        ],
        payload: {
          command: process.execPath,
          scriptAsset: 'run_task.mjs'
        }
      })
    );
    expect((res2.structuredResult as { cfg: { model: string } }).cfg.model).toBe('tiny');
    expect(srv.requests).toHaveLength(2);
  });
});

describe('detectPythonMlEnvironment', () => {
  it('probes candidates in strict priority order and populates capabilities.python', async () => {
    const homeDir = path.join(os.tmpdir(), 'py-home');
    const calls: string[] = [];

    const envFound = await detectPythonMlEnvironment({
      env: { TABGRID_PYTHON: '/custom/venv/python' },
      homeDir,
      execFileFn: (file, _args, _opts, cb) => {
        calls.push(file);
        if (file === '/custom/venv/python') {
          cb(
            null,
            JSON.stringify({
              executable: '/custom/venv/python',
              version: '3.11.9',
              torch: '2.5.1+cu124',
              mps: false,
              cuda: true,
              mlx: false,
              onnxruntime: '1.20.0'
            }),
            ''
          );
          return;
        }
        cb(new Error('ENOENT'), '', '');
      }
    });

    expect(calls).toEqual(['/custom/venv/python']);
    expect(envFound?.executable).toBe('/custom/venv/python');
    expect(envFound?.frameworks).toEqual(['pytorch', 'pytorch-cuda', 'onnxruntime']);
    expect(envFound?.capability).toEqual({
      path: '/custom/venv/python',
      version: '3.11.9',
      packages: {
        torch: '2.5.1+cu124',
        mps: false,
        cuda: true,
        mlx: false,
        onnxruntime: '1.20.0'
      }
    });

    // When TABGRID_PYTHON fails, falls through in exact priority order until python3 succeeds
    const fallbackCalls: string[] = [];
    const fallbackFound = await detectPythonMlEnvironment({
      env: { TABGRID_PYTHON: '/broken/python' },
      homeDir,
      execFileFn: (file, _args, _opts, cb) => {
        fallbackCalls.push(file);
        if (file === 'python3') {
          cb(
            null,
            JSON.stringify({
              executable: '/usr/bin/python3',
              version: '3.12.2',
              torch: '2.4.0',
              mps: true,
              cuda: false,
              mlx: '0.18.0',
              onnxruntime: false
            }),
            ''
          );
          return;
        }
        cb(new Error('not found'), '', '');
      }
    });

    expect(fallbackCalls).toEqual([
      '/broken/python',
      path.join(homeDir, '.tabgrid-venv', 'bin', 'python'),
      path.join(homeDir, '.tabgrid-venv', 'Scripts', 'python.exe'),
      'python3'
    ]);
    expect(fallbackFound?.hasMlx).toBe(true);
    expect(fallbackFound?.frameworks).toEqual(['pytorch', 'pytorch-mps', 'mlx']);
    expect(fallbackFound?.capability.path).toBe('/usr/bin/python3');

    // Integrate into probeNodeCapabilitiesAsync and validateCapabilities
    const probed = await probeNodeCapabilitiesAsync({
      runBenchmark: false,
      loadWebGpu: async () => null,
      loadOnnxRuntime: async () => null,
      probeNvidiaGpu: async () => null,
      probeAppleSiliconGpu: async () => null,
      detectPythonMlEnvironment: async () => fallbackFound
    });
    expect(probed.capabilities.python).toEqual(fallbackFound?.capability);
    expect(probed.capabilities.mlFrameworks).toContain('pytorch-mps');
    expect(probed.capabilities.mlFrameworks).toContain('mlx');
    expect(probed.capabilities.nativeGpuBackends).toContain('mlx');
    expect(validateCapabilities(probed.capabilities).ok).toBe(true);
  });

  it('handles timeouts, malformed JSON, and missing interpreters gracefully without throwing', async () => {
    const res = await detectPythonMlEnvironment({
      env: {},
      homeDir: path.join(os.tmpdir(), 'empty-py-home'),
      timeoutMs: 30,
      execFileFn: (file, _args, _opts, cb) => {
        if (file === 'python3') {
          cb(null, 'not-json{', '');
          return;
        }
        if (file === 'python') {
          // Simulate hung interpreter that never calls callback
          return;
        }
        cb(new Error('ENOENT'), '', '');
      }
    });
    expect(res).toBeNull();
  });
});

describe('samplePeriodicGpuTelemetry', () => {
  it('samples CUDA telemetry via nvidia-smi format, throttles for >= 15s, and refreshes after TTL', async () => {
    let nowMs = 100_000;
    let calls = 0;
    const cacheState = createPeriodicGpuTelemetryCache();
    const cudaCaps = {
      nativeGpuBackends: ['cuda' as const],
      gpuVendor: 'nvidia',
      gpuRenderer: 'NVIDIA GeForce RTX 4080 SUPER',
      tags: ['cuda']
    };

    const s1 = await samplePeriodicGpuTelemetry({
      capabilities: cudaCaps,
      cacheState,
      now: () => nowMs,
      execNvidiaSmiFn: async () => {
        calls++;
        return '42, 4096, 16376\n';
      }
    });
    expect(calls).toBe(1);
    expect(s1).toEqual({
      backend: 'cuda',
      name: 'NVIDIA GeForce RTX 4080 SUPER',
      gpuUtilPct: 42,
      vramUsedMb: 4096,
      vramTotalMb: 16376
    });

    // Within 15s window -> cached, no probe call
    nowMs += 10_000;
    const s2 = await samplePeriodicGpuTelemetry({
      capabilities: cudaCaps,
      cacheState,
      now: () => nowMs,
      execNvidiaSmiFn: async () => {
        calls++;
        return '99, 12000, 16376\n';
      }
    });
    expect(calls).toBe(1);
    expect(s2).toEqual(s1);

    // Past 15s window -> probes again
    nowMs += 5_000;
    const s3 = await samplePeriodicGpuTelemetry({
      capabilities: cudaCaps,
      cacheState,
      now: () => nowMs,
      execNvidiaSmiFn: async () => {
        calls++;
        return '75, 8192, 16376\n';
      }
    });
    expect(calls).toBe(2);
    expect(s3?.gpuUtilPct).toBe(75);
    expect(s3?.vramUsedMb).toBe(8192);
  });

  it('samples macOS darwin/arm64 unified memory stats and falls back gracefully on errors', async () => {
    const macCache = createPeriodicGpuTelemetryCache();
    const macGpu = await samplePeriodicGpuTelemetry({
      platform: 'darwin',
      arch: 'arm64',
      cacheState: macCache,
      capabilities: {
        nativeGpuBackends: ['metal', 'mps', 'mlx'],
        gpuVendor: 'apple',
        gpuRenderer: 'Apple M3 Max',
        unifiedMemoryMb: 36864,
        tags: ['apple-silicon', 'mlx']
      },
      readMemoryFn: () => ({
        freeBytes: 12 * 1024 * 1024 * 1024,
        totalBytes: 36 * 1024 * 1024 * 1024
      })
    });
    expect(macGpu).toEqual({
      backend: 'mlx',
      name: 'Apple M3 Max',
      unifiedMemoryMb: 36864,
      vramTotalMb: 36864,
      vramUsedMb: 24576,
      memoryPressure: 'warn (33% free)'
    });

    // Error / unavailable GPU returns undefined cleanly without throwing
    const errCache = createPeriodicGpuTelemetryCache();
    const failed = await samplePeriodicGpuTelemetry({
      cacheState: errCache,
      capabilities: {
        nativeGpuBackends: ['cuda'],
        gpuVendor: 'nvidia',
        gpuRenderer: 'RTX',
        tags: ['cuda']
      },
      execNvidiaSmiFn: async () => {
        throw new Error('nvidia-smi unavailable');
      }
    });
    expect(failed).toBeUndefined();

    // Non-GPU Linux host returns undefined
    const cpuCache = createPeriodicGpuTelemetryCache();
    const none = await samplePeriodicGpuTelemetry({
      platform: 'linux',
      arch: 'x64',
      cacheState: cpuCache,
      capabilities: {
        gpuVendor: '',
        gpuRenderer: '',
        tags: ['node-cli']
      }
    });
    expect(none).toBeUndefined();
  });

  it('attaches periodic telemetry.gpu onto worker heartbeats without failing heartbeats when probe fails', async () => {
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
        workerId: 'term-gpu-hb-1',
        name: 'gpu-hb-box',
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
        samplePeriodicGpuTelemetry: async () => ({
          backend: 'cuda',
          name: 'Mock RTX 4080S',
          gpuUtilPct: 18,
          vramUsedMb: 1200,
          vramTotalMb: 16376
        }),
        stdout: () => {}
      });

      const deadline = Date.now() + 5_000;
      let gpuTelemetry = store.getWorker('term-gpu-hb-1')?.telemetry?.gpu;
      while (!gpuTelemetry) {
        if (Date.now() >= deadline) {
          throw new Error('Timed out waiting for periodic telemetry.gpu heartbeat');
        }
        await sleep(25);
        gpuTelemetry = store.getWorker('term-gpu-hb-1')?.telemetry?.gpu;
      }

      expect(gpuTelemetry).toEqual({
        backend: 'cuda',
        name: 'Mock RTX 4080S',
        gpuUtilPct: 18,
        vramUsedMb: 1200,
        vramTotalMb: 16376
      });

      ac.abort();
      await workerPromise;
    } finally {
      ac.abort();
      await server.stop();
      store.close();
    }
  });

  it('wires AssetDiskCache, TABGRID_URL, TABGRID_RESULT_DIR, and structuredResult end-to-end through runTerminalWorker', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-e2e-cache-'));
    cleanupPaths.push(cacheDir);
    const store = new GridStore(':memory:');
    const server: CoordinatorServer = createCoordinatorServer({
      store,
      reaperIntervalMs: 0
    });
    const url = await server.start(0, '127.0.0.1');
    const ac = new AbortController();

    const scriptContent = [
      'import fs from "node:fs";',
      'import path from "node:path";',
      'fs.writeFileSync(',
      '  path.join(process.env.TABGRID_RESULT_DIR, "result.json"),',
      '  JSON.stringify({ url: process.env.TABGRID_URL, hasToken: Boolean(process.env.TABGRID_TOKEN), data: fs.readFileSync(path.join(process.env.TABGRID_ASSETS_DIR, "weights.txt"), "utf8") }),',
      '  "utf8"',
      ');'
    ].join('\n');
    const assetSrv = await startTempAssetServer({
      '/e2e_script.mjs': scriptContent,
      '/weights.txt': 'ok-weights'
    });
    cleanupClosers.push(() => assetSrv.close());

    try {
      const createRes = await fetch(`${url}/api/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: 'e2e-cache-assets',
          defaultAssets: [
            {
              id: 'weights.txt',
              url: `${assetSrv.url}/weights.txt`,
              sha256: sha256Hex('ok-weights')
            }
          ],
          tasks: [
            {
              key: 'cmd-script-asset',
              executor: 'command',
              assets: [
                {
                  id: 'e2e_script.mjs',
                  url: `${assetSrv.url}/e2e_script.mjs`,
                  sha256: sha256Hex(scriptContent)
                }
              ],
              payload: {
                command: process.execPath,
                scriptAsset: 'e2e_script.mjs'
              },
              requirements: { requireCommand: true }
            }
          ]
        })
      });
      expect(createRes.ok).toBe(true);
      const created = (await createRes.json()) as { job: { id: string } };

      const workerPromise = runTerminalWorker({
        url,
        authToken: 'e2e-secret-token',
        workerId: 'term-e2e-assets-1',
        name: 'e2e-assets-box',
        allowTrustedCommands: true,
        assetCacheDir: cacheDir,
        runBenchmark: false,
        json: true,
        pollMinBackoffMs: 20,
        pollMaxBackoffMs: 40,
        signal: ac.signal,
        loadWebGpu: async () => null,
        loadOnnxRuntime: async () => null,
        probeNvidiaGpu: async () => null,
        probeAppleSiliconGpu: async () => null,
        probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
        stdout: () => {}
      });

      const deadline = Date.now() + 10_000;
      let jobStatus = 'pending';
      let taskResult: unknown;
      while (Date.now() < deadline) {
        const jobRes = await fetch(`${url}/api/jobs/${encodeURIComponent(created.job.id)}`);
        const jobData = (await jobRes.json()) as {
          job: { status: string };
          tasks: Array<{ result?: unknown }>;
        };
        jobStatus = jobData.job.status;
        if (jobStatus === 'completed' || jobStatus === 'failed' || jobStatus === 'cancelled') {
          taskResult = jobData.tasks[0]?.result;
          break;
        }
        await sleep(25);
      }

      expect(jobStatus).toBe('completed');
      expect((taskResult as { structuredResult?: unknown })?.structuredResult).toEqual({
        url,
        hasToken: false,
        data: 'ok-weights'
      });

      ac.abort();
      await workerPromise;
    } finally {
      ac.abort();
      await server.stop();
      store.close();
    }
  });
});

describe('TW-24 security, race, and reload hardening', () => {
  it('rejects and unlinks symlinked cache entries via lstat on getOrFetch', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-disk-symlink-'));
    const outsideDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-disk-outside-'));
    cleanupPaths.push(cacheDir, outsideDir);

    const secretFile = path.join(outsideDir, 'secret.txt');
    await writeFile(secretFile, 'do-not-expose', 'utf8');

    const payloadUrl = 'http://127.0.0.1:9999/secret.bin';
    const expectedSha = sha256Hex('do-not-expose');
    const cacheKey = `sha256-${expectedSha}`;
    const targetPath = path.join(cacheDir, cacheKey);

    try {
      await symlink(secretFile, targetPath);
    } catch (err) {
      // Skip only if OS forbids unprivileged symlinks entirely (rare on modern Windows/POSIX)
      if ((err as NodeJS.ErrnoException)?.code === 'EPERM') {
        return;
      }
      throw err;
    }

    const cache = new AssetDiskCache({ cacheDir });
    await expect(
      cache.getOrFetch({ url: payloadUrl, sha256: expectedSha })
    ).rejects.toThrow(/not a regular file/i);

    await expect(lstat(targetPath)).rejects.toThrow();
    expect(await readFile(secretFile, 'utf8')).toBe('do-not-expose');
  });

  it('protects actively-leased cache paths from LRU eviction during concurrent fetches and CommandExecutor runs', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-disk-lease-'));
    cleanupPaths.push(cacheDir);

    const buf1 = Buffer.alloc(600, 11);
    const buf2 = Buffer.alloc(600, 22);
    const buf3 = Buffer.alloc(600, 33);
    const srv = await startTempAssetServer({
      '/a.bin': buf1,
      '/b.bin': buf2,
      '/c.bin': buf3
    });
    cleanupClosers.push(() => srv.close());

    // Budget only holds 1 file (700 bytes < 1200 bytes)
    const cache = new AssetDiskCache({ cacheDir, maxBytes: 700, baseUrl: srv.url });

    const r1 = await cache.getOrFetch({ url: '/a.bin', sha256: sha256Hex(buf1) });
    cache.acquirePath(r1.filePath);

    // Concurrently fetch /b.bin and /c.bin while r1 is leased: r1 must NOT be evicted!
    const [r2, r3] = await Promise.all([
      cache.getOrFetch({ url: '/b.bin', sha256: sha256Hex(buf2) }),
      cache.getOrFetch({ url: '/c.bin', sha256: sha256Hex(buf3) })
    ]);

    const filesDuringLease = await readdir(cacheDir);
    expect(filesDuringLease).toContain(path.basename(r1.filePath));
    expect(
      filesDuringLease.includes(path.basename(r2.filePath)) ||
        filesDuringLease.includes(path.basename(r3.filePath))
    ).toBe(true);

    // Make r1 oldest, release lease, then fetch /b.bin again -> r1 can now be evicted
    const past = new Date(Date.now() - 30_000);
    await utimes(r1.filePath, past, past);
    cache.releasePath(r1.filePath);

    const r2Again = await cache.getOrFetch({ url: '/b.bin', sha256: sha256Hex(buf2) });
    expect(r2Again.filePath).toBeTruthy();
    const filesAfterRelease = await readdir(cacheDir);
    expect(filesAfterRelease).not.toContain(path.basename(r1.filePath));
  });

  it('CommandExecutor acquires cache lease around symlinked asset and releases in finally', async () => {
    const cacheDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-cmd-lease-'));
    const syncDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-cmd-sync-'));
    cleanupPaths.push(cacheDir, syncDir);

    const assetData = Buffer.alloc(600, 44);
    const otherData = Buffer.alloc(600, 55);
    const startedFile = path.join(syncDir, 'started.txt');
    const releaseFile = path.join(syncDir, 'release.txt');

    const srv = await startTempAssetServer({
      '/weights.bin': assetData,
      '/other.bin': otherData
    });
    cleanupClosers.push(() => srv.close());

    const cache = new AssetDiskCache({ cacheDir, maxBytes: 700, baseUrl: srv.url });
    const exec = new CommandExecutor({
      enabled: true,
      coordinatorUrl: srv.url,
      assetCache: cache
    });

    const script = [
      'const fs = require("node:fs");',
      'const path = require("node:path");',
      `fs.writeFileSync(${JSON.stringify(startedFile)}, "1", "utf8");`,
      'const deadline = Date.now() + 5000;',
      `while (!fs.existsSync(${JSON.stringify(releaseFile)}) && Date.now() < deadline) {`,
      '  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 15);',
      '}',
      'const len = fs.readFileSync(path.join(process.env.TABGRID_ASSETS_DIR, "weights.bin")).length;',
      'console.log(String(len));'
    ].join('\n');

    const ctx: ExecutorContext = {
      task: {
        id: 'tsk-lease',
        jobId: 'job-lease',
        key: 'lease',
        executor: 'command',
        payload: {
          command: process.execPath,
          args: ['-e', script]
        },
        assets: [
          {
            id: 'weights.bin',
            url: '/weights.bin',
            sha256: sha256Hex(assetData)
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
    };

    const execPromise = exec.execute(ctx);
    const waitDeadline = Date.now() + 5_000;
    while (Date.now() < waitDeadline) {
      try {
        await stat(startedFile);
        break;
      } catch {
        await sleep(15);
      }
    }

    // Trigger LRU eviction while command is still running with weights.bin symlinked
    const otherRes = await cache.getOrFetch({
      url: '/other.bin',
      sha256: sha256Hex(otherData)
    });
    const weightsCachePath = path.join(cacheDir, `sha256-${sha256Hex(assetData)}`);
    const duringFiles = await readdir(cacheDir);
    expect(duringFiles).toContain(path.basename(weightsCachePath));
    expect(duringFiles).toContain(path.basename(otherRes.filePath));

    await writeFile(releaseFile, 'go', 'utf8');
    const res = await execPromise;
    expect(res.stdoutTail.trim()).toBe('600');

    // Once finished, lease is released so weights.bin can be evicted by another fetch
    const old = new Date(Date.now() - 60_000);
    await utimes(weightsCachePath, old, old);
    await cache.getOrFetch({ url: '/other.bin', sha256: sha256Hex(otherData) });
    await rm(otherRes.filePath, { force: true });
    await cache.getOrFetch({ url: '/other.bin', sha256: sha256Hex(otherData) });
    const afterFiles = await readdir(cacheDir);
    expect(afterFiles).not.toContain(path.basename(weightsCachePath));
  });

  it('buildSanitizedCommandEnv strips NODE_OPTIONS, blocks NODE_TLS_REJECT_UNAUTHORIZED, sanitizes TABGRID_URL, and handles MPS HIGH=0.3 safely', () => {
    const sanitized = buildSanitizedCommandEnv(
      {
        PATH: '/usr/bin',
        NODE_OPTIONS: '--require /evil/preload.js',
        NODE_ENV: 'production',
        TABGRID_URL: 'https://user:secret@grid.example.com:8443/'
      },
      undefined,
      { platform: 'darwin', arch: 'arm64' }
    );
    expect(sanitized.NODE_OPTIONS).toBeUndefined();
    expect(sanitized.NODE_ENV).toBe('production');
    expect(sanitized.TABGRID_URL).toBe('https://grid.example.com:8443');
    expect(sanitized.PYTORCH_MPS_HIGH_WATERMARK_RATIO).toBe('0.6');
    expect(sanitized.PYTORCH_MPS_LOW_WATERMARK_RATIO).toBe('0.4');

    expect(() =>
      buildSanitizedCommandEnv(
        { PATH: '/usr/bin' },
        { NODE_TLS_REJECT_UNAUTHORIZED: '0' },
        { platform: 'linux', arch: 'x64' }
      )
    ).toThrow(/blocked/i);

    const lowHighEnv = buildSanitizedCommandEnv(
      { PATH: '/usr/bin', PYTORCH_MPS_LOW_WATERMARK_RATIO: '0.5' },
      { PYTORCH_MPS_HIGH_WATERMARK_RATIO: '0.3' },
      { platform: 'darwin', arch: 'arm64' }
    );
    expect(lowHighEnv.PYTORCH_MPS_HIGH_WATERMARK_RATIO).toBe('0.3');
    if (lowHighEnv.PYTORCH_MPS_LOW_WATERMARK_RATIO !== undefined) {
      expect(Number(lowHighEnv.PYTORCH_MPS_LOW_WATERMARK_RATIO)).toBeLessThan(0.3);
      expect(Number(lowHighEnv.PYTORCH_MPS_LOW_WATERMARK_RATIO)).toBeGreaterThan(0);
    }

    const disabledHighEnv = buildSanitizedCommandEnv(
      { PATH: '/usr/bin' },
      { PYTORCH_MPS_HIGH_WATERMARK_RATIO: '0.0' },
      { platform: 'darwin', arch: 'arm64' }
    );
    expect(disabledHighEnv.PYTORCH_MPS_HIGH_WATERMARK_RATIO).toBe('0.0');
    expect(disabledHighEnv.PYTORCH_MPS_LOW_WATERMARK_RATIO).toBeUndefined();
  });

  it('terminateProcessTree skips redundant second taskkill on Windows once initial taskkill succeeds', async () => {
    const taskkills: number[] = [];
    const childKills: Array<NodeJS.Signals | number | undefined> = [];
    const timer = terminateProcessTree(
      {
        pid: 5150,
        kill(sig) {
          childKills.push(sig);
          return true;
        }
      },
      {
        platform: 'win32',
        sigkillGraceMs: 25,
        execTaskkill: (pid, cb) => {
          taskkills.push(pid);
          cb(null);
        }
      }
    );
    await sleep(60);
    if (timer) {
      clearTimeout(timer);
    }
    expect(taskkills).toEqual([5150]);
    expect(childKills).toEqual([]);
  });

  it('detectPythonMlEnvironment skips non-existent filesystem paths, bounds shared deadline, and treats empty strings as false', async () => {
    const parsedEmpty = parsePythonEnvProbeOutput(
      JSON.stringify({
        executable: '/usr/bin/python3',
        version: '3.12.0',
        torch: '',
        mps: false,
        cuda: false,
        mlx: '   ',
        onnxruntime: false
      }),
      'python3'
    );
    expect(parsedEmpty?.torch).toBe(false);
    expect(parsedEmpty?.mlx).toBe(false);
    expect(parsedEmpty?.frameworks).toEqual([]);

    const calledBins: string[] = [];
    const res = await detectPythonMlEnvironment({
      env: { TABGRID_PYTHON: '/missing/custom/python' },
      homeDir: path.join(os.tmpdir(), 'missing-home-tabgrid'),
      pathExistsFn: () => false,
      timeoutMs: 60,
      execFileFn: (file, _args, _opts, cb) => {
        calledBins.push(file);
        cb(new Error('not found'), '', '');
      }
    });
    expect(res).toBeNull();
    // Only non-path candidates ('python3', 'python') should be attempted when pathExistsFn is false
    expect(calledBins).toEqual(['python3', 'python']);
  });

  it('samplePeriodicGpuTelemetry prefers probeMacOsMemoryPressure on darwin/arm64 and guards stale inFlight cache writes', async () => {
    const macCache = createPeriodicGpuTelemetryCache();
    const macGpu = await samplePeriodicGpuTelemetry({
      platform: 'darwin',
      arch: 'arm64',
      cacheState: macCache,
      capabilities: {
        nativeGpuBackends: ['mlx'],
        gpuVendor: 'apple',
        gpuRenderer: 'Apple M3 Pro',
        unifiedMemoryMb: 18432,
        tags: ['mlx']
      },
      probeMacOsMemoryPressureFn: async () => 'normal (72% free)'
    });
    expect(macGpu?.memoryPressure).toBe('normal (72% free)');

    // Guard stale inFlight mutation if reset/replaced while probe is pending
    const raceCache = createPeriodicGpuTelemetryCache();
    let resolveSlow!: (v: string | null) => void;
    const slowPromise = samplePeriodicGpuTelemetry({
      cacheState: raceCache,
      capabilities: {
        nativeGpuBackends: ['cuda'],
        gpuVendor: 'nvidia',
        gpuRenderer: 'RTX 4080',
        tags: ['cuda']
      },
      execNvidiaSmiFn: () =>
        new Promise<string | null>((resolve) => {
          resolveSlow = resolve;
        })
    });
    await sleep(10);
    // Simulate another forceRefresh replacing cache.inFlight
    const fastPromise = samplePeriodicGpuTelemetry({
      forceRefresh: true,
      cacheState: raceCache,
      capabilities: {
        nativeGpuBackends: ['cuda'],
        gpuVendor: 'nvidia',
        gpuRenderer: 'RTX 4080',
        tags: ['cuda']
      },
      execNvidiaSmiFn: async () => '10, 500, 16000\n'
    });
    const fastVal = await fastPromise;
    expect(fastVal?.gpuUtilPct).toBe(10);

    resolveSlow('99, 15000, 16000\n');
    await slowPromise;
    expect(raceCache.lastValue?.gpuUtilPct).toBe(10);
  });

  it('resolvePersistentWorkerId cleans up tmp files and re-reads persisted ID cleanly', async () => {
    const idDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-wid-'));
    cleanupPaths.push(idDir);

    const id1 = resolvePersistentWorkerId({
      workerName: 'race-box',
      workerIdDir: idDir
    });
    const id2 = resolvePersistentWorkerId({
      workerName: 'race-box',
      workerIdDir: idDir
    });
    expect(id1).toBeTruthy();
    expect(id2).toBe(id1);
    const entries = await readdir(idDir);
    expect(entries).toEqual(['worker-id-race-box.json']);
  });

  it('handleReloadFrame handles mode=hard by immediately stopping active tasks and exiting with restart code', async () => {
    const store = new GridStore(':memory:');
    const server: CoordinatorServer = createCoordinatorServer({
      store,
      reaperIntervalMs: 0
    });
    const url = await server.start(0, '127.0.0.1');
    const ac = new AbortController();
    cleanupClosers.push(async () => {
      ac.abort();
      await server.stop();
      store.close();
    });

    const syncDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-hard-reload-'));
    cleanupPaths.push(syncDir);
    const startedFile = path.join(syncDir, 'started.txt');

    const taskScript = [
      'const fs = require("node:fs");',
      `fs.writeFileSync(${JSON.stringify(startedFile)}, "1", "utf8");`,
      'setInterval(() => {}, 1000);'
    ].join('\n');

    const created = store.createJob({
      name: 'hard-reload-job',
      tasks: [
        {
          executor: 'command',
          payload: { command: process.execPath, args: ['-e', taskScript] },
          requirements: { requireCommand: true }
        }
      ]
    });

    const workerPromise = runTerminalWorker({
      url,
      workerId: 'wrk-hard-reload',
      name: 'hard-reload-box',
      allowTrustedCommands: true,
      runBenchmark: false,
      json: true,
      pollMinBackoffMs: 20,
      pollMaxBackoffMs: 40,
      signal: ac.signal,
      loadWebGpu: async () => null,
      loadOnnxRuntime: async () => null,
      probeNvidiaGpu: async () => null,
      probeAppleSiliconGpu: async () => null,
      probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
      stdout: () => {}
    });

    const waitDeadline = Date.now() + 5_000;
    while (Date.now() < waitDeadline) {
      try {
        await stat(startedFile);
        break;
      } catch {
        await sleep(20);
      }
    }

    const reloadRes = await fetch(`${url}/api/workers/reload`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: 'wrk-hard-reload',
        mode: 'hard',
        reason: 'urgent-hard-restart'
      })
    });
    expect(reloadRes.ok).toBe(true);

    const exitCode = await workerPromise;
    expect(exitCode).toBe(TABGRID_RESTART_EXIT_CODE);
    const taskAfter = store.getTask(created.tasks[0]!.id);
    expect(taskAfter?.status).not.toBe('completed');
  }, 15_000);

  it('handleReloadFrame handles whenIdle=true by deferring restart until active tasks complete', async () => {
    const store = new GridStore(':memory:');
    const server: CoordinatorServer = createCoordinatorServer({
      store,
      reaperIntervalMs: 0
    });
    const url = await server.start(0, '127.0.0.1');
    const ac = new AbortController();
    cleanupClosers.push(async () => {
      ac.abort();
      await server.stop();
      store.close();
    });

    const syncDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-idle-reload-'));
    cleanupPaths.push(syncDir);
    const startedFile = path.join(syncDir, 'started.txt');
    const finishFile = path.join(syncDir, 'finish.txt');

    const taskScript = [
      'const fs = require("node:fs");',
      `fs.writeFileSync(${JSON.stringify(startedFile)}, "1", "utf8");`,
      'const deadline = Date.now() + 5000;',
      `while (!fs.existsSync(${JSON.stringify(finishFile)}) && Date.now() < deadline) {`,
      '  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 15);',
      '}',
      'console.log("done-cleanly");'
    ].join('\n');

    const created = store.createJob({
      name: 'idle-reload-job',
      tasks: [
        {
          executor: 'command',
          payload: { command: process.execPath, args: ['-e', taskScript] },
          requirements: { requireCommand: true }
        }
      ]
    });

    let settled = false;
    const workerPromise = runTerminalWorker({
      url,
      workerId: 'wrk-when-idle',
      name: 'idle-reload-box',
      allowTrustedCommands: true,
      runBenchmark: false,
      json: true,
      pollMinBackoffMs: 20,
      pollMaxBackoffMs: 40,
      signal: ac.signal,
      loadWebGpu: async () => null,
      loadOnnxRuntime: async () => null,
      probeNvidiaGpu: async () => null,
      probeAppleSiliconGpu: async () => null,
      probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
      stdout: () => {}
    }).then((code) => {
      settled = true;
      return code;
    });

    const waitDeadline = Date.now() + 5_000;
    while (Date.now() < waitDeadline) {
      try {
        await stat(startedFile);
        break;
      } catch {
        await sleep(20);
      }
    }

    const reloadRes = await fetch(`${url}/api/workers/reload`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: 'wrk-when-idle',
        whenIdle: true,
        reason: 'wait-for-idle'
      })
    });
    expect(reloadRes.ok).toBe(true);

    // Must still be running while task has not finished
    await sleep(150);
    expect(settled).toBe(false);

    // Let task finish -> deferred restart triggers and exits 75
    await writeFile(finishFile, '1', 'utf8');
    const exitCode = await workerPromise;
    expect(exitCode).toBe(TABGRID_RESTART_EXIT_CODE);
    const jobAfter = store.getJob(created.job.id);
    expect(jobAfter?.status).toBe('completed');
  }, 15_000);

  it('triggerDrain keeps SSE connected during drain so mid-drain task.cancelled arrives', async () => {
    const store = new GridStore(':memory:');
    const server: CoordinatorServer = createCoordinatorServer({
      store,
      reaperIntervalMs: 0
    });
    const url = await server.start(0, '127.0.0.1');
    const ac = new AbortController();
    cleanupClosers.push(async () => {
      ac.abort();
      await server.stop();
      store.close();
    });

    const syncDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-drain-sse-'));
    cleanupPaths.push(syncDir);
    const startedFile = path.join(syncDir, 'started.txt');

    const taskScript = [
      'const fs = require("node:fs");',
      `fs.writeFileSync(${JSON.stringify(startedFile)}, "1", "utf8");`,
      'setInterval(() => {}, 1000);'
    ].join('\n');

    const created = store.createJob({
      name: 'drain-cancel-job',
      tasks: [
        {
          executor: 'command',
          payload: { command: process.execPath, args: ['-e', taskScript] },
          requirements: { requireCommand: true }
        }
      ]
    });

    const workerPromise = runTerminalWorker({
      url,
      workerId: 'wrk-drain-sse',
      name: 'drain-sse-box',
      allowTrustedCommands: true,
      runBenchmark: false,
      json: true,
      pollMinBackoffMs: 20,
      pollMaxBackoffMs: 40,
      signal: ac.signal,
      loadWebGpu: async () => null,
      loadOnnxRuntime: async () => null,
      probeNvidiaGpu: async () => null,
      probeAppleSiliconGpu: async () => null,
      probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
      stdout: () => {}
    });

    const waitDeadline = Date.now() + 5_000;
    while (Date.now() < waitDeadline) {
      try {
        await stat(startedFile);
        break;
      } catch {
        await sleep(20);
      }
    }

    // Start graceful drain via worker.reload (no mode:'hard')
    const reloadRes = await fetch(`${url}/api/workers/reload`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workerId: 'wrk-drain-sse',
        reason: 'graceful-drain'
      })
    });
    expect(reloadRes.ok).toBe(true);
    await sleep(80);

    // Cancel the job while worker is draining -> SSE must still deliver task.cancelled!
    const cancelRes = await fetch(`${url}/api/jobs/${encodeURIComponent(created.job.id)}/cancel`, {
      method: 'POST'
    });
    expect(cancelRes.ok).toBe(true);

    const exitCode = await workerPromise;
    expect(exitCode).toBe(TABGRID_RESTART_EXIT_CODE);
  }, 15_000);
});
