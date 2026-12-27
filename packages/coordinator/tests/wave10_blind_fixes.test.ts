import { spawn, spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  isGpuTask,
  matchesRequirements,
  scoreWorkerFit,
  TABGRID_RESTART_EXIT_CODE,
  type DeviceCapabilities
} from '@tabgrid/protocol';

const mockRunTerminalWorker = vi.fn();

vi.mock('../src/node_worker.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/node_worker.js')>();
  return {
    ...actual,
    runTerminalWorker: (...args: unknown[]) => mockRunTerminalWorker(...args)
  };
});

import { parseCliArgs, runCli, validateCommandFlags, type CliIo } from '../src/cli.js';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore, scoreCoordinatorWorkerFit } from '../src/store.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const JOIN_BUNDLE_PATH = path.resolve(__dirname, '..', 'dist', 'join-bundle.mjs');

const BASE_CPU_CAPS: DeviceCapabilities = {
  webgpu: false,
  shaderF16: false,
  maxBufferSize: 0,
  wasmSimd: true,
  cores: 8,
  memoryGb: 16,
  opfs: false,
  wakeLock: false,
  platform: 'linux',
  gpuVendor: '',
  gpuRenderer: '',
  tags: ['node-cli']
};

const COMMAND_CPU_CAPS: DeviceCapabilities = {
  ...BASE_CPU_CAPS,
  commandExec: true
};

const NATIVE_GPU_COMMAND_CAPS: DeviceCapabilities = {
  ...BASE_CPU_CAPS,
  commandExec: true,
  nativeGpuBackends: ['cuda'],
  gpuVendor: 'nvidia',
  gpuRenderer: 'rtx-4080',
  tags: ['node-cli', 'cuda']
};

function createCapturedIo(
  env: Record<string, string | undefined> = {}
): { io: CliIo; stdout: string[]; stderr: string[] } {
  const stdout: string[] = [];
  const stderr: string[] = [];
  return {
    stdout,
    stderr,
    io: {
      stdout: (line) => stdout.push(line),
      stderr: (line) => stderr.push(line),
      readStdin: async () => '',
      env
    }
  };
}

function findPosixSh(): string | null {
  if (process.platform !== 'win32') {
    return '/bin/sh';
  }
  const gitSh = 'C:\\Program Files\\Git\\bin\\sh.exe';
  return existsSync(gitSh) ? gitSh : null;
}

function httpGetWithHost(
  baseUrl: string,
  reqPath: string,
  hostHeader: string
): Promise<{ status: number; body: string }> {
  const parsed = new URL(baseUrl);
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        hostname: parsed.hostname,
        port: Number(parsed.port),
        method: 'GET',
        path: reqPath,
        headers: { Host: hostHeader }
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

function runAsync(
  cmd: string,
  args: string[],
  opts: { input?: string; env?: NodeJS.ProcessEnv } = {}
): Promise<{ status: number | null; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, {
      env: opts.env ?? process.env,
      stdio: ['pipe', 'pipe', 'pipe']
    });
    const out: Buffer[] = [];
    const err: Buffer[] = [];
    child.stdout.on('data', (chunk) => out.push(Buffer.from(chunk)));
    child.stderr.on('data', (chunk) => err.push(Buffer.from(chunk)));
    child.on('error', reject);
    child.on('close', (status) => {
      resolve({
        status,
        stdout: Buffer.concat(out).toString('utf8'),
        stderr: Buffer.concat(err).toString('utf8')
      });
    });
    if (opts.input !== undefined) {
      child.stdin.write(opts.input);
    }
    child.stdin.end();
  });
}

describe('Wave 10 blind-review fixes', () => {
  const activeServers: CoordinatorServer[] = [];
  const activeStores: GridStore[] = [];
  const activeTmpDirs: string[] = [];

  afterEach(async () => {
    vi.restoreAllMocks();
    mockRunTerminalWorker.mockReset();
    while (activeServers.length > 0) {
      await activeServers.pop()!.stop();
    }
    while (activeStores.length > 0) {
      activeStores.pop()!.close();
    }
    while (activeTmpDirs.length > 0) {
      await rm(activeTmpDirs.pop()!, { recursive: true, force: true });
    }
  });

  // ------------------------------------------------------------------
  // 1. CLI & join_standalone fixes
  // ------------------------------------------------------------------
  describe('cli.ts and join_standalone.ts fixes', () => {
    it('propagates primitive number exit codes (including 75) from runTerminalWorker in tabgrid join', async () => {
      mockRunTerminalWorker.mockResolvedValueOnce(TABGRID_RESTART_EXIT_CODE);
      const cap75 = createCapturedIo();
      const code75 = await runCli(['join', '--url', 'http://127.0.0.1:8765'], cap75.io);
      expect(cap75.stderr).toHaveLength(0);
      expect(code75).toBe(75);

      mockRunTerminalWorker.mockResolvedValueOnce(2);
      const cap2 = createCapturedIo();
      const code2 = await runCli(['subscribe', '--url', 'http://127.0.0.1:8765'], cap2.io);
      expect(cap2.stderr).toHaveLength(0);
      expect(code2).toBe(2);

      mockRunTerminalWorker.mockResolvedValueOnce(0);
      const cap0 = createCapturedIo();
      const code0 = await runCli(['join', '--url', 'http://127.0.0.1:8765'], cap0.io);
      expect(cap0.stderr).toHaveLength(0);
      expect(code0).toBe(0);
    });

    it('accepts --allow-cmd, --allowed-command-prefixes, and --allowed-command-prefix in cli.ts', async () => {
      const parsed = parseCliArgs([
        'join',
        '--allow-cmd',
        'python,uv',
        '--allowed-command-prefixes',
        'cargo,node',
        '--allowed-command-prefix=uv,ruff'
      ]);
      expect(() => validateCommandFlags(parsed.command, parsed.flags)).not.toThrow();

      mockRunTerminalWorker.mockResolvedValueOnce(0);
      const cap = createCapturedIo();
      const code = await runCli(
        [
          'join',
          '--url',
          'http://127.0.0.1:8765',
          '--allow-trusted-commands',
          '--allowed-command-prefixes',
          'python,uv',
          '--allowed-command-prefix',
          'cargo',
          '--allow-cmd',
          'uv,node'
        ],
        cap.io
      );
      expect(code).toBe(0);
      expect(cap.stderr).toHaveLength(0);
      expect(mockRunTerminalWorker.mock.calls[0]![0]).toMatchObject({
        allowTrustedCommands: true,
        allowedCommandPrefixes: ['python', 'uv', 'cargo', 'node']
      });
    });

    it('accepts --allow-cmd and --allowed-command-prefixes in join_standalone.ts bundle', async () => {
      expect(existsSync(JOIN_BUNDLE_PATH)).toBe(true);

      const helpRun = spawnSync(process.execPath, [JOIN_BUNDLE_PATH, '--help', '--json'], {
        encoding: 'utf8'
      });
      expect(helpRun.status).toBe(0);
      const helpJson = JSON.parse(helpRun.stdout) as { flags: string[] };
      expect(helpJson.flags).toContain('--allow-cmd');
      expect(helpJson.flags).toContain('--allowed-command-prefixes');

      // Test invalid value handling and acceptance of --allow-cmd against a mock server
      // that immediately shuts down after worker registration.
      const registeredPayloads: Array<Record<string, unknown>> = [];
      const mockServer = http.createServer((req, res) => {
        if (req.url === '/api/workers/register' && req.method === 'POST') {
          const chunks: Buffer[] = [];
          req.on('data', (c) => chunks.push(Buffer.from(c)));
          req.on('end', () => {
            registeredPayloads.push(
              JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>
            );
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ id: 'wrk-standalone-test', status: 'online' }));
          });
          return;
        }
        if (req.url?.startsWith('/api/events')) {
          res.writeHead(200, { 'Content-Type': 'text/event-stream' });
          res.write(
            `event: worker.reload\ndata: ${JSON.stringify({
              type: 'worker.reload',
              timestamp: Date.now(),
              data: { reason: 'test-exit-75' }
            })}\n\n`
          );
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
      });
      await new Promise<void>((resolve) => mockServer.listen(0, '127.0.0.1', resolve));
      const addr = mockServer.address();
      if (!addr || typeof addr === 'string') {
        mockServer.close();
        throw new Error('Expected numeric port');
      }

      try {
        const run = await runAsync(process.execPath, [
          JOIN_BUNDLE_PATH,
          '--url',
          `http://127.0.0.1:${addr.port}`,
          '--no-benchmark',
          '--allow-trusted-commands',
          '--allow-cmd',
          'python,uv',
          '--allowed-command-prefixes',
          'cargo'
        ]);
        expect(run.status).toBe(75);
        expect(registeredPayloads).toHaveLength(1);
        const caps = registeredPayloads[0]!.capabilities as DeviceCapabilities;
        expect(caps.commandExec).toBe(true);
      } finally {
        await new Promise<void>((resolve) => mockServer.close(() => resolve()));
      }
    });

    it('prints reachable non-internal LAN IPv4 URLs when tabgrid serve binds 0.0.0.0', async () => {
      const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-w10-serve-'));
      activeTmpDirs.push(tmpDir);
      const dbPath = path.join(tmpDir, 'serve.db');

      vi.spyOn(os, 'networkInterfaces').mockReturnValue({
        lo: [
          {
            address: '127.0.0.1',
            netmask: '255.0.0.0',
            family: 'IPv4',
            mac: '00:00:00:00:00:00',
            internal: true,
            cidr: '127.0.0.1/8'
          }
        ],
        eth0: [
          {
            address: '192.168.50.25',
            netmask: '255.255.255.0',
            family: 'IPv4',
            mac: '00:11:22:33:44:55',
            internal: false,
            cidr: '192.168.50.25/24'
          },
          {
            address: 'fe80::1',
            netmask: 'ffff:ffff:ffff:ffff::',
            family: 'IPv6',
            mac: '00:11:22:33:44:55',
            internal: false,
            scopeid: 1,
            cidr: 'fe80::1/64'
          }
        ]
      });

      const cap = createCapturedIo();
      const cliPromise = runCli(
        ['serve', '--host', '0.0.0.0', '--port', '0', '--db', dbPath],
        cap.io
      );

      // Wait until the listening lines are emitted, then trigger clean SIGINT shutdown.
      const deadline = Date.now() + 5000;
      while (cap.stdout.length < 2 && Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 20));
      }
      process.emit('SIGINT', 'SIGINT');
      const code = await cliPromise;

      expect(code).toBe(0);
      expect(cap.stderr).toHaveLength(0);
      expect(cap.stdout[0]).toMatch(/^TabGrid coordinator listening on http:\/\/127\.0\.0\.1:\d+/);
      const portMatch = /http:\/\/127\.0\.0\.1:(\d+)/.exec(cap.stdout[0]!);
      expect(portMatch).not.toBeNull();
      const boundPort = portMatch![1]!;
      expect(cap.stdout[1]).toContain(`http://192.168.50.25:${boundPort}`);
      expect(cap.stdout[1]).not.toContain('127.0.0.1');
    });
  });

  // ------------------------------------------------------------------
  // 2. Protocol matcher & store fixes
  // ------------------------------------------------------------------
  describe('matcher.ts and store.ts fixes', () => {
    it('classifies requireNativeGpu and mps/mlx/metal tags in isGpuTask and enforces requireCommand/requireNativeGpu in matcher', () => {
      expect(isGpuTask({ executor: 'command', requirements: { requireNativeGpu: true } })).toBe(true);
      expect(isGpuTask({ executor: 'command', requirements: { tags: ['MPS'] } })).toBe(true);
      expect(isGpuTask({ executor: 'command', requirements: { tags: ['mlx'] } })).toBe(true);
      expect(isGpuTask({ executor: 'command', requirements: { tags: ['Metal'] } })).toBe(true);
      expect(isGpuTask({ executor: 'command', requirements: { requireCommand: true } })).toBe(false);

      expect(matchesRequirements(BASE_CPU_CAPS, { requireCommand: true }).ok).toBe(false);
      expect(matchesRequirements(COMMAND_CPU_CAPS, { requireCommand: true }).ok).toBe(true);

      expect(matchesRequirements(COMMAND_CPU_CAPS, { requireNativeGpu: true }).ok).toBe(false);
      expect(matchesRequirements(NATIVE_GPU_COMMAND_CAPS, { requireNativeGpu: true }).ok).toBe(true);

      expect(scoreWorkerFit(BASE_CPU_CAPS, { requireCommand: true })).toBe(-1);
      expect(scoreWorkerFit(COMMAND_CPU_CAPS, { requireCommand: true })).toBeGreaterThan(0);
      expect(scoreWorkerFit(COMMAND_CPU_CAPS, { requireNativeGpu: true })).toBe(-1);
      expect(scoreWorkerFit(NATIVE_GPU_COMMAND_CAPS, { requireNativeGpu: true })).toBeGreaterThan(0);
    });

    it('always requires caps.commandExec === true for executor=command even when req.requireCommand is omitted', () => {
      const store = new GridStore(':memory:');
      activeStores.push(store);

      expect(
        scoreCoordinatorWorkerFit(BASE_CPU_CAPS, undefined, new Set(['node-cli']), 'command')
      ).toBe(-1);
      expect(
        scoreCoordinatorWorkerFit(COMMAND_CPU_CAPS, undefined, new Set(['node-cli']), 'command')
      ).toBeGreaterThan(0);

      store.registerWorker({ id: 'wrk-no-cmd', name: 'no-cmd', capabilities: BASE_CPU_CAPS });
      store.registerWorker({ id: 'wrk-yes-cmd', name: 'yes-cmd', capabilities: COMMAND_CPU_CAPS });

      // First enqueue only a command task without requireCommand so neither preferredTaskId nor generic claim can touch it.
      store.createJob({
        name: 'cmd-exec-gate-only',
        tasks: [
          {
            id: 'tsk-cmd-no-req',
            executor: 'command',
            payload: { command: 'echo', args: ['hi'] }
          }
        ]
      });

      // Even with preferredTaskId pointing at tsk-cmd-no-req, plain worker must NOT claim it.
      expect(store.claimTask('wrk-no-cmd', { preferredTaskId: 'tsk-cmd-no-req' })).toBeNull();
      expect(store.claimTask('wrk-no-cmd')).toBeNull();

      // Now enqueue a builtin-demo task (also requirements_json = null) to verify scoreCache does not mix executors.
      store.createJob({
        name: 'cmd-exec-gate-demo',
        tasks: [
          {
            id: 'tsk-demo',
            executor: 'builtin-demo',
            payload: { demo: 'prime-sieve', start: 2, end: 10 }
          }
        ]
      });

      // Plain worker still skips tsk-cmd-no-req and claims tsk-demo.
      const plainGrant = store.claimTask('wrk-no-cmd', { preferredTaskId: 'tsk-cmd-no-req' });
      expect(plainGrant?.task.id).toBe('tsk-demo');

      // Trusted-command worker claims tsk-cmd-no-req.
      const cmdGrant = store.claimTask('wrk-yes-cmd');
      expect(cmdGrant?.task.id).toBe('tsk-cmd-no-req');
    });

    it('enforces hardware WebGPU for bare executor=webgpu-compute tasks unless allowSoftwareWebGpu is true', () => {
      const softwareGpuCaps = {
        ...BASE_CPU_CAPS,
        webgpu: true,
        gpuRenderer: 'SwiftShader Device (Subzero)'
      };
      const hardwareGpuCaps = {
        ...BASE_CPU_CAPS,
        webgpu: true,
        gpuRenderer: 'Apple M3 Max'
      };

      expect(
        scoreCoordinatorWorkerFit(BASE_CPU_CAPS, undefined, new Set(), 'webgpu-compute')
      ).toBe(-1);
      expect(
        scoreCoordinatorWorkerFit(softwareGpuCaps, undefined, new Set(), 'webgpu-compute')
      ).toBe(-1);
      expect(
        scoreCoordinatorWorkerFit(
          softwareGpuCaps,
          { allowSoftwareWebGpu: true },
          new Set(),
          'webgpu-compute'
        )
      ).toBeGreaterThan(0);
      expect(
        scoreCoordinatorWorkerFit(hardwareGpuCaps, undefined, new Set(), 'webgpu-compute')
      ).toBeGreaterThan(0);
      expect(
        scoreCoordinatorWorkerFit(hardwareGpuCaps, { webgpu: false }, new Set(), 'webgpu-compute')
      ).toBe(-1);
    });

    it('pruneJobs handles > 32,766 jobs without hitting SQLite bind-variable limit', () => {
      const store = new GridStore(':memory:');
      activeStores.push(store);

      const now = Date.now();
      const db = (store as unknown as {
        db: { exec(sql: string): void; prepare(sql: string): { run(...args: unknown[]): void } };
      }).db;
      db.exec('BEGIN IMMEDIATE');
      const stmt = db.prepare(
        `INSERT INTO jobs (
           id, name, description, metadata_json, status, priority,
           total_tasks, pending_tasks, leased_tasks, completed_tasks,
           failed_tasks, cancelled_tasks, created_at, updated_at, finished_at
         ) VALUES (?, ?, NULL, NULL, 'completed', 0, 0, 0, 0, 0, 0, 0, ?, ?, ?)`
      );
      const totalJobs = 33_500;
      for (let i = 0; i < totalJobs; i++) {
        stmt.run(`job-bulk-${i}`, `bulk-${i}`, now - 10_000, now - 10_000, now - 10_000);
      }
      db.exec('COMMIT');

      const pruned = store.pruneJobs({ olderThanMs: 1_000, statuses: ['completed'] });
      expect(pruned.deletedCount).toBe(totalJobs);
      expect(pruned.deletedJobIds).toHaveLength(totalJobs);
      expect(store.listJobs()).toHaveLength(0);
    });
  });

  // ------------------------------------------------------------------
  // 3. Server auth, CSRF, redaction, and join script retry fixes
  // ------------------------------------------------------------------
  describe('server.ts fixes', () => {
    it('allows ?token= on POST /api/workers/:id/offline for sendBeacon, rejects bad tokens, and blocks CSRF simple POSTs with 415', async () => {
      const store = new GridStore(':memory:');
      activeStores.push(store);
      const server = createCoordinatorServer({
        store,
        authToken: 'secret-tok-123',
        reaperIntervalMs: 0,
        sseKeepaliveMs: 0
      });
      activeServers.push(server);
      const baseUrl = await server.start(0, '127.0.0.1');

      store.registerWorker({ id: 'wrk-beacon', name: 'beacon', capabilities: BASE_CPU_CAPS });

      // Bad query token rejected.
      const badBeacon = await fetch(`${baseUrl}/api/workers/wrk-beacon/offline?token=wrong`, {
        method: 'POST',
        headers: { 'Content-Type': 'text/plain;charset=UTF-8' },
        body: ''
      });
      expect(badBeacon.status).toBe(401);

      // Query token NOT allowed on other POST routes.
      const badJobPost = await fetch(`${baseUrl}/api/jobs?token=secret-tok-123`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: '{}'
      });
      expect(badJobPost.status).toBe(401);

      // Valid ?token= on /api/workers/:id/offline works even with navigator.sendBeacon text/plain.
      const okBeacon = await fetch(
        `${baseUrl}/api/workers/wrk-beacon/offline?token=secret-tok-123`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'text/plain;charset=UTF-8' },
          body: ''
        }
      );
      expect(okBeacon.status).toBe(200);
      expect(store.getWorker('wrk-beacon')?.status).toBe('offline');

      // CSRF simple Content-Types rejected with 415 on mutating JSON POST routes.
      for (const ct of [
        'text/plain',
        'text/plain; charset=utf-8',
        'application/x-www-form-urlencoded',
        'multipart/form-data; boundary=----WebKitFormBoundary7MA4YWxkTrZu0gW'
      ]) {
        const res = await fetch(`${baseUrl}/api/jobs`, {
          method: 'POST',
          headers: {
            Authorization: 'Bearer secret-tok-123',
            'Content-Type': ct
          },
          body: '{"name":"csrf"}'
        });
        expect(res.status).toBe(415);

        const cancelRes = await fetch(`${baseUrl}/api/jobs/job-missing/cancel`, {
          method: 'POST',
          headers: {
            Authorization: 'Bearer secret-tok-123',
            'Content-Type': ct
          }
        });
        expect(cancelRes.status).toBe(415);
      }

      // Omitted Content-Type (no body) and explicit application/json remain accepted,
      // while fetch() with a string body and no Content-Type defaults to text/plain and is blocked (415).
      const emptyCancel = await fetch(`${baseUrl}/api/jobs/job-missing/cancel`, {
        method: 'POST',
        headers: { Authorization: 'Bearer secret-tok-123' }
      });
      expect(emptyCancel.status).toBe(404);

      const emptyBodyPrune = await fetch(`${baseUrl}/api/jobs/prune`, {
        method: 'POST',
        headers: { Authorization: 'Bearer secret-tok-123' }
      });
      expect(emptyBodyPrune.status).toBe(200);

      const jsonPrune = await fetch(`${baseUrl}/api/jobs/prune`, {
        method: 'POST',
        headers: {
          Authorization: 'Bearer secret-tok-123',
          'Content-Type': 'application/json'
        },
        body: '{}'
      });
      expect(jsonPrune.status).toBe(200);

      const implicitTextPlainPrune = await fetch(`${baseUrl}/api/jobs/prune`, {
        method: 'POST',
        headers: { Authorization: 'Bearer secret-tok-123' },
        body: '{}'
      });
      expect(implicitTextPlainPrune.status).toBe(415);
    });

    it('redacts token query parameters in recordHttp5xxDiagnostic', async () => {
      const store = new GridStore(':memory:');
      activeStores.push(store);
      vi.spyOn(store, 'getSnapshot').mockImplementation(() => {
        throw new Error('simulated 500 failure');
      });

      const server = createCoordinatorServer({
        store,
        authToken: 'top-secret-bearer',
        reaperIntervalMs: 0,
        sseKeepaliveMs: 0
      });
      activeServers.push(server);
      const baseUrl = await server.start(0, '127.0.0.1');

      const res = await fetch(
        `${baseUrl}/api/snapshot?foo=1&token=top-secret-bearer&bar=2`,
        {
          headers: { Authorization: 'Bearer top-secret-bearer' }
        }
      );
      expect(res.status).toBe(500);

      const diags = store.listDiagnostics({ category: 'http_5xx' });
      expect(diags).toHaveLength(1);
      expect(diags[0]!.context?.url).toBe('/api/snapshot?foo=1&token=[REDACTED]&bar=2');
      expect(JSON.stringify(diags[0])).not.toContain('top-secret-bearer');
    });

    it('retries /join.mjs download failures with backoff in /join.sh and /join.ps1 instead of aborting', async () => {
      const harnessStore = new GridStore(':memory:');
      activeStores.push(harnessStore);
      const harnessServer = createCoordinatorServer({
        store: harnessStore,
        reaperIntervalMs: 0,
        sseKeepaliveMs: 0
      });
      activeServers.push(harnessServer);
      const harnessUrl = await harnessServer.start(0, '127.0.0.1');

      let attempts = 0;
      const mockServer = http.createServer((req, res) => {
        if (req.url?.startsWith('/join.mjs')) {
          attempts += 1;
          if (attempts === 1) {
            res.writeHead(503, { 'Content-Type': 'text/plain' });
            res.end('Service Unavailable');
            return;
          }
          res.writeHead(200, { 'Content-Type': 'text/javascript; charset=utf-8' });
          res.end(`process.stdout.write("DOWNLOAD_ATTEMPTS=${attempts}\\n"); process.exit(0);\n`);
          return;
        }
        res.writeHead(404);
        res.end();
      });
      await new Promise<void>((resolve) => mockServer.listen(0, '127.0.0.1', resolve));
      const addr = mockServer.address();
      if (!addr || typeof addr === 'string') {
        mockServer.close();
        throw new Error('Expected numeric port');
      }
      const mockHost = `127.0.0.1:${addr.port}`;

      try {
        const shBin = findPosixSh();
        if (shBin) {
          attempts = 0;
          const shRes = await httpGetWithHost(harnessUrl, '/join.sh', mockHost);
          expect(shRes.status).toBe(200);
          const shBody = shRes.body;
          const shEnv =
            process.platform === 'win32'
              ? {
                  ...process.env,
                  PATH: `C:\\Program Files\\Git\\usr\\bin;${process.env.PATH ?? ''}`
                }
              : process.env;
          const shRun = await runAsync(shBin, ['-s'], { input: shBody, env: shEnv });
          expect(shRun.status).toBe(0);
          expect(shRun.stdout).toContain('DOWNLOAD_ATTEMPTS=2');
          expect(shRun.stderr).toContain('Failed to download worker bundle');
        }

        if (process.platform === 'win32') {
          attempts = 0;
          const psRes = await httpGetWithHost(harnessUrl, '/join.ps1', mockHost);
          expect(psRes.status).toBe(200);
          const psBody = psRes.body;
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
              env: { ...process.env, TABGRID_TEST_PS1: psBody }
            }
          );
          expect(psRun.status).toBe(0);
          expect(psRun.stdout).toContain('DOWNLOAD_ATTEMPTS=2');
          expect(psRun.stderr + psRun.stdout).toContain('Failed to download worker bundle');
        }
      } finally {
        await new Promise<void>((resolve) => mockServer.close(() => resolve()));
      }
    }, 30_000);
  });
});
