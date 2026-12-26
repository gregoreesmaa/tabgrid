import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, describe, expect, it } from 'vitest';
import { validateCapabilities, type WorkerRecord } from '@tabgrid/protocol';
import { formatNodesTable } from '../src/cli.js';
import {
  detectCliWorkerVersion,
  probeNodeCapabilities,
  probeNodeCapabilitiesAsync,
  runTerminalWorker
} from '../src/node_worker.js';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';

interface TestHarness {
  store: GridStore;
  server: CoordinatorServer;
  url: string;
  cleanup(): Promise<void>;
}

const activeHarnesses: TestHarness[] = [];

async function createHarness(opts: { trustProxy?: boolean } = {}): Promise<TestHarness> {
  const store = new GridStore(':memory:');
  const server = createCoordinatorServer({
    store,
    reaperIntervalMs: 0,
    sseKeepaliveMs: 0,
    trustProxy: opts.trustProxy ?? false
  });
  const url = await server.start(0, '127.0.0.1');
  const harness: TestHarness = {
    store,
    server,
    url,
    async cleanup() {
      await server.stop();
      store.close();
    }
  };
  activeHarnesses.push(harness);
  return harness;
}

function findPosixSh(): string | null {
  if (process.platform === 'win32') {
    const gitSh = 'C:\\Program Files\\Git\\bin\\sh.exe';
    if (existsSync(gitSh)) {
      return gitSh;
    }
    return null;
  }
  return 'sh';
}

function runAsync(
  command: string,
  args: string[],
  opts: { env?: NodeJS.ProcessEnv; input?: string; timeoutMs?: number }
): Promise<{ status: number | null; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      env: opts.env,
      stdio: ['pipe', 'pipe', 'pipe']
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (chunk: Buffer) => {
      stdout += chunk.toString('utf8');
    });
    child.stderr.on('data', (chunk: Buffer) => {
      stderr += chunk.toString('utf8');
    });
    const timer = setTimeout(() => {
      child.kill('SIGKILL');
      reject(new Error(`Timed out waiting for ${command} (stdout=${stdout}, stderr=${stderr})`));
    }, opts.timeoutMs ?? 20_000);
    child.on('error', (err) => {
      clearTimeout(timer);
      reject(err);
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      resolve({ status: code, stdout, stderr });
    });
    if (opts.input !== undefined) {
      child.stdin.write(opts.input);
    }
    child.stdin.end();
  });
}

async function fetchWithHost(
  baseUrl: string,
  reqPath: string,
  headers: Record<string, string>
): Promise<{ status: number; body: string }> {
  const u = new URL(baseUrl);
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        hostname: u.hostname,
        port: Number(u.port),
        path: reqPath,
        headers
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (chunk) => chunks.push(Buffer.from(chunk)));
        res.on('end', () =>
          resolve({
            status: res.statusCode ?? 0,
            body: Buffer.concat(chunks).toString('utf8')
          })
        );
      }
    );
    req.on('error', reject);
    req.end();
  });
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

afterEach(async () => {
  while (activeHarnesses.length > 0) {
    const h = activeHarnesses.pop();
    if (h) {
      await h.cleanup();
    }
  }
});

describe('Worker version detection, protocol validation, and broadcast', () => {
  it('detectCliWorkerVersion returns cli-<8hex> matching node_worker entry SHA-256 and caches it', () => {
    const v1 = detectCliWorkerVersion();
    const v2 = detectCliWorkerVersion();
    expect(v1).toBe(v2);
    expect(v1).toMatch(/^cli-[a-f0-9]{8}$/);

    const nodeWorkerTs = path.resolve(
      path.dirname(fileURLToPath(import.meta.url)),
      '..',
      'src',
      'node_worker.ts'
    );
    const expectedHash = createHash('sha256')
      .update(readFileSync(nodeWorkerTs))
      .digest('hex')
      .slice(0, 8);
    expect(v1).toBe(`cli-${expectedHash}`);
  });

  it('probeNodeCapabilities and probeNodeCapabilitiesAsync include valid workerVersion', async () => {
    const syncCaps = probeNodeCapabilities({ runBenchmark: false });
    expect(syncCaps.workerVersion).toBe(detectCliWorkerVersion());
    const syncValidated = validateCapabilities(syncCaps);
    expect(syncValidated.ok).toBe(true);
    if (syncValidated.ok) {
      expect(syncValidated.value.workerVersion).toBe(syncCaps.workerVersion);
    }

    const asyncProbed = await probeNodeCapabilitiesAsync({
      runBenchmark: false,
      loadWebGpu: async () => null,
      loadOnnxRuntime: async () => null,
      probeNvidiaGpu: async () => null,
      probeAppleSiliconGpu: async () => null,
      probePythonMlStack: async () => ({ frameworks: [], hasMlx: false })
    });
    expect(asyncProbed.capabilities.workerVersion).toBe(detectCliWorkerVersion());
    expect(validateCapabilities(asyncProbed.capabilities).ok).toBe(true);
  });

  it('validateCapabilities trims workerVersion and rejects non-strings or > 64 chars', () => {
    const base = probeNodeCapabilities({ runBenchmark: false });

    const trimmedRes = validateCapabilities({ ...base, workerVersion: '  ui-BI91gxr6  ' });
    expect(trimmedRes.ok).toBe(true);
    if (trimmedRes.ok) {
      expect(trimmedRes.value.workerVersion).toBe('ui-BI91gxr6');
    }

    const emptyRes = validateCapabilities({ ...base, workerVersion: '   ' });
    expect(emptyRes.ok).toBe(true);
    if (emptyRes.ok) {
      expect(emptyRes.value.workerVersion).toBeUndefined();
    }

    const nonStringRes = validateCapabilities({ ...base, workerVersion: 12345 });
    expect(nonStringRes.ok).toBe(false);

    const tooLongRes = validateCapabilities({ ...base, workerVersion: 'a'.repeat(65) });
    expect(tooLongRes.ok).toBe(false);

    const maxLenRes = validateCapabilities({ ...base, workerVersion: 'a'.repeat(64) });
    expect(maxLenRes.ok).toBe(true);
  });

  it('broadcasts workerVersion on register and heartbeat and formats it in formatNodesTable', async () => {
    const harness = await createHarness();
    const expectedVersion = detectCliWorkerVersion();
    const controller = new AbortController();

    const workerPromise = runTerminalWorker({
      url: harness.url,
      workerId: 'version-test-worker',
      name: 'version-node',
      runBenchmark: false,
      json: true,
      heartbeatIntervalMs: 60,
      pollMinBackoffMs: 25,
      pollMaxBackoffMs: 50,
      signal: controller.signal,
      stdout: () => {}
    });

    const deadline = Date.now() + 5_000;
    let workerRecord = harness.store.getWorker('version-test-worker');
    while (!workerRecord && Date.now() < deadline) {
      await sleep(25);
      workerRecord = harness.store.getWorker('version-test-worker');
    }
    expect(workerRecord).toBeDefined();
    expect(workerRecord?.capabilities.workerVersion).toBe(expectedVersion);

    // Wait for at least one heartbeat cycle and verify workerVersion remains intact.
    const initialHeartbeatAt = workerRecord!.lastHeartbeatAt;
    while (
      (harness.store.getWorker('version-test-worker')?.lastHeartbeatAt ?? 0) <=
        initialHeartbeatAt &&
      Date.now() < deadline
    ) {
      await sleep(25);
    }
    const afterHeartbeat = harness.store.getWorker('version-test-worker');
    expect(afterHeartbeat?.lastHeartbeatAt).toBeGreaterThan(initialHeartbeatAt);
    expect(afterHeartbeat?.capabilities.workerVersion).toBe(expectedVersion);

    controller.abort();
    await workerPromise;

    const noVersionWorker: WorkerRecord = {
      ...afterHeartbeat!,
      id: 'legacy-worker',
      name: 'legacy-node',
      capabilities: {
        ...afterHeartbeat!.capabilities,
        workerVersion: undefined
      }
    };
    const table = formatNodesTable([afterHeartbeat!, noVersionWorker]);
    expect(table).toContain('VERSION');
    expect(table).toContain(expectedVersion);
    expect(table).toContain('legacy-node');
  });
});

describe('Join script crash auto-recovery loop and syntax (/join.sh and /join.ps1)', () => {
  it('passes sh -n and PowerShell Parser.ParseInput with 0 errors for both public and local HTTPS variants', async () => {
    const harness = await createHarness({ trustProxy: true });

    const shVariants = await Promise.all([
      fetchWithHost(harness.url, '/join.sh', {
        Host: 'grid.example.com',
        'X-Forwarded-Proto': 'https'
      }),
      fetchWithHost(harness.url, '/join.sh', {
        Host: '192.168.1.50:8443',
        'X-Forwarded-Proto': 'https'
      })
    ]);

    const shBin = findPosixSh();
    for (const res of shVariants) {
      expect(res.status).toBe(200);
      expect(res.body).toContain('if [ "$rc" -eq 0 ] || [ "$rc" -eq 130 ] || [ "$rc" -eq 143 ]; then');
      expect(res.body).toContain('Worker crashed (exit $rc) - auto-recovering');
      if (shBin) {
        const check = spawnSync(shBin, ['-n'], {
          input: res.body,
          encoding: 'utf8'
        });
        expect(check.error).toBeUndefined();
        expect(check.stderr).toBe('');
        expect(check.status).toBe(0);
      }
    }

    const psVariants = await Promise.all([
      fetchWithHost(harness.url, '/join.ps1', {
        Host: 'grid.example.com',
        'X-Forwarded-Proto': 'https'
      }),
      fetchWithHost(harness.url, '/join.ps1', {
        Host: 'grid.home.arpa:8443',
        'X-Forwarded-Proto': 'https'
      })
    ]);

    for (const res of psVariants) {
      expect(res.status).toBe(200);
      expect(res.body).toContain('if ($rc -eq 0) { exit 0 }');
      expect(res.body).toContain('Worker crashed (exit $rc) - auto-recovering');
      if (process.platform === 'win32') {
        const parse = spawnSync(
          'powershell.exe',
          [
            '-NoProfile',
            '-NonInteractive',
            '-Command',
            '$errors = $null; $null = [System.Management.Automation.Language.Parser]::ParseInput($env:TABGRID_TEST_PS1, [ref]$null, [ref]$errors); if ($errors -and $errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }'
          ],
          {
            env: { ...process.env, TABGRID_TEST_PS1: res.body },
            encoding: 'utf8'
          }
        );
        expect(parse.error).toBeUndefined();
        expect(parse.stderr).toBe('');
        expect(parse.status).toBe(0);
      }
    }
  });

  it('auto-recovers from exit 1 with backoff and re-fetches /join.mjs, while exiting cleanly on 0, 130, and 143', async () => {
    const harness = await createHarness({ trustProxy: true });
    let exitSequence: number[] = [1, 0];
    let requests: string[] = [];

    const mockServer = http.createServer((req, res) => {
      if (req.url?.startsWith('/join.mjs')) {
        const idx = requests.length;
        requests.push(req.url);
        const code = exitSequence[idx] ?? 0;
        const payload = [
          `process.stdout.write("RUN=" + ${idx + 1} + " CODE=${code}\\n");`,
          `process.exit(${code});`
        ].join('\n');
        res.writeHead(200, { 'Content-Type': 'text/javascript; charset=utf-8' });
        res.end(payload);
        return;
      }
      res.writeHead(404);
      res.end();
    });

    await new Promise<void>((resolve) => {
      mockServer.listen(0, '127.0.0.1', () => resolve());
    });
    const addr = mockServer.address();
    if (!addr || typeof addr === 'string') {
      mockServer.close();
      throw new Error('Expected numeric mock port');
    }

    try {
      const mockHost = `127.0.0.1:${addr.port}`;
      const shBin = findPosixSh();
      if (shBin) {
        const shRes = await fetchWithHost(harness.url, '/join.sh', { Host: mockHost });
        expect(shRes.status).toBe(200);
        const shEnv =
          process.platform === 'win32'
            ? {
                ...process.env,
                PATH: `C:\\Program Files\\Git\\usr\\bin;${process.env.PATH ?? ''}`
              }
            : process.env;

        // Crash with exit 1 -> backs off 2s, re-fetches cache-busted /join.mjs, then exits 0.
        requests = [];
        exitSequence = [1, 0];
        const crashRun = await runAsync(shBin, ['-s'], {
          input: shRes.body,
          env: shEnv
        });
        expect(crashRun.status).toBe(0);
        expect(crashRun.stdout).toContain('RUN=1 CODE=1');
        expect(crashRun.stdout).toContain('RUN=2 CODE=0');
        expect(crashRun.stderr).toContain(
          '[tabgrid] Worker crashed (exit 1) - auto-recovering in 2s with latest bundle...'
        );
        expect(requests.length).toBe(2);
        expect(requests[0]).toBe('/join.mjs');
        expect(requests[1]).toMatch(/^\/join\.mjs\?t=\d+$/);

        // Clean exit codes (0, 130, 143) exit immediately without retrying.
        for (const cleanCode of [0, 130, 143]) {
          requests = [];
          exitSequence = [cleanCode];
          const cleanRun = await runAsync(shBin, ['-s'], {
            input: shRes.body,
            env: shEnv
          });
          expect(cleanRun.status).toBe(cleanCode);
          expect(requests.length).toBe(1);
          expect(cleanRun.stderr).not.toContain('Worker crashed');
        }
      }

      if (process.platform === 'win32') {
        const psRes = await fetchWithHost(harness.url, '/join.ps1', { Host: mockHost });
        expect(psRes.status).toBe(200);

        requests = [];
        exitSequence = [1, 0];
        const psRun = await runAsync(
          'powershell.exe',
          [
            '-NoProfile',
            '-NonInteractive',
            '-ExecutionPolicy',
            'Bypass',
            '-Command',
            '$ErrorActionPreference = "Stop"; Invoke-Expression $env:TABGRID_TEST_PS1'
          ],
          {
            env: { ...process.env, TABGRID_TEST_PS1: psRes.body }
          }
        );
        expect(psRun.status).toBe(0);
        expect(psRun.stdout).toContain('RUN=1 CODE=1');
        expect(psRun.stdout).toContain('RUN=2 CODE=0');
        expect(psRun.stderr + psRun.stdout).toContain(
          'Worker crashed (exit 1) - auto-recovering in 2s with latest bundle...'
        );
        expect(requests.length).toBe(2);
        expect(requests[0]).toBe('/join.mjs');
        expect(requests[1]).toMatch(/^\/join\.mjs\?t=\d+$/);
      }
    } finally {
      await new Promise<void>((resolve) => mockServer.close(() => resolve()));
    }
  }, 30_000);
});
