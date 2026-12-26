import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, describe, expect, it } from 'vitest';
import {
  initSchema,
  OnnxRuntimeNodeExecutor,
  openDatabase,
  probeNodeCapabilities,
  probeNodeCapabilitiesAsync,
  runCli,
  runTerminalWorker,
  type CliIo
} from '../src/index.js';
import {
  assertSameOriginModuleUrl,
  type OnnxRuntimeNodeModule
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

async function createHarness(opts: { authToken?: string } = {}): Promise<TestHarness> {
  const store = new GridStore(':memory:');
  const server = createCoordinatorServer({
    store,
    reaperIntervalMs: 0,
    ...(opts.authToken !== undefined ? { authToken: opts.authToken } : {})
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

function createCapturedIo(
  overrides: Partial<CliIo> = {}
): { io: CliIo; stdout: string[]; stderr: string[] } {
  const stdout: string[] = [];
  const stderr: string[] = [];
  const io: CliIo = {
    stdout: (line) => stdout.push(line),
    stderr: (line) => stderr.push(line),
    readStdin: async () => '',
    env: {},
    ...overrides
  };
  return { io, stdout, stderr };
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForJobStatus(
  store: GridStore,
  jobId: string,
  timeoutMs = 10_000
): Promise<NonNullable<ReturnType<GridStore['getJob']>>> {
  const deadline = Date.now() + timeoutMs;
  while (true) {
    const job = store.getJob(jobId);
    if (
      job &&
      (job.status === 'completed' || job.status === 'failed' || job.status === 'cancelled')
    ) {
      return job;
    }
    if (Date.now() >= deadline) {
      throw new Error(`Timed out waiting for job ${jobId} (status=${job?.status ?? 'missing'})`);
    }
    await sleep(25);
  }
}

function createCompletedJob(store: GridStore, name: string, workerId = 'wrk-helper-1'): string {
  if (!store.getWorker(workerId)) {
    store.registerWorker({
      id: workerId,
      name: workerId,
      capabilities: probeNodeCapabilities({ runBenchmark: false })
    });
  }
  const created = store.createJob({
    name,
    tasks: [
      {
        key: `${name}-task-0`,
        executor: 'builtin-demo',
        payload: { demo: 'prime-sieve', start: 2, end: 10 },
        requirements: { tags: ['node-cli'] }
      }
    ]
  });
  const grant = store.claimTask(workerId);
  if (!grant) {
    throw new Error(`Failed to claim task for job ${created.job.id}`);
  }
  store.completeTask({
    taskId: grant.task.id,
    workerId,
    leaseToken: grant.leaseToken,
    result: { ok: true }
  });
  return created.job.id;
}

afterEach(async () => {
  while (activeHarnesses.length > 0) {
    await activeHarnesses.pop()!.cleanup();
  }
});

describe('CLI unknown flags, --timeout validation, and --version', () => {
  it('rejects unknown flags per command and top-level with exit code 1 and clear stderr', async () => {
    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['wait', 'job-1', '--timout', '60'], io);
      expect(code).toBe(1);
      expect(stdout).toHaveLength(0);
      expect(stderr[0]).toContain('--timout');
      expect(stderr[0]).toContain('wait');
      expect(stderr[0]).toMatch(/unknown flag/i);
    }

    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['status', '--bogus', 'value'], io);
      expect(code).toBe(1);
      expect(stdout).toHaveLength(0);
      expect(stderr[0]).toContain('--bogus');
      expect(stderr[0]).toContain('status');
    }

    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['--bogus', 'value'], io);
      expect(code).toBe(1);
      expect(stdout).toHaveLength(0);
      expect(stderr[0]).toContain('--bogus');
    }

    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['status', 'job-1', '--bogus', '1', '--json'], io);
      expect(code).toBe(1);
      expect(stderr).toHaveLength(0);
      const parsed = JSON.parse(stdout[0]!) as { ok: boolean; error: string };
      expect(parsed.ok).toBe(false);
      expect(parsed.error).toContain('--bogus');
    }
  });

  it('rejects --timeout 0 and --timeout -5 with exit code 1', async () => {
    for (const badTimeout of ['0', '-5']) {
      const waitRes = createCapturedIo();
      const waitCode = await runCli(['wait', 'job-1', '--timeout', badTimeout], waitRes.io);
      expect(waitCode).toBe(1);
      expect(waitRes.stderr[0]).toContain('--timeout');

      const enqueueRes = createCapturedIo();
      const enqueueCode = await runCli(
        [
          'enqueue',
          '--name',
          'timeout-check',
          '--executor',
          'builtin-demo',
          '--timeout',
          badTimeout
        ],
        enqueueRes.io
      );
      expect(enqueueCode).toBe(1);
      expect(enqueueRes.stderr[0]).toContain('--timeout');
    }
  });

  it('prints package version and exits 0 for --version and -v', async () => {
    const thisDir = path.dirname(fileURLToPath(import.meta.url));
    const pkgRaw = readFileSync(path.resolve(thisDir, '..', 'package.json'), 'utf8');
    const expectedVersion = (JSON.parse(pkgRaw) as { version: string }).version;

    for (const flag of ['--version', '-v']) {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli([flag], io);
      expect(code).toBe(0);
      expect(stderr).toHaveLength(0);
      expect(stdout[0]).toContain(expectedVersion);
    }

    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['--version', '--json'], io);
      expect(code).toBe(0);
      expect(stderr).toHaveLength(0);
      expect(JSON.parse(stdout[0]!)).toEqual({
        name: '@tabgrid/coordinator',
        version: expectedVersion
      });
    }
  });
});

describe('CLI delete, prune, auth token, and network error hints', () => {
  it('deletes completed jobs, supports --force on active jobs, and exits non-zero cleanly for unknown jobs', async () => {
    const harness = await createHarness();
    const completedJobId = createCompletedJob(harness.store, 'delete-me');

    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['delete', completedJobId, '--url', harness.url], io);
      expect(code).toBe(0);
      expect(stderr).toHaveLength(0);
      expect(stdout[0]).toContain(completedJobId);
      expect(harness.store.getJob(completedJobId)).toBeNull();
    }

    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['delete', 'nonexistent-job-999', '--url', harness.url], io);
      expect(code).toBe(1);
      expect(stdout).toHaveLength(0);
      expect(stderr[0]).toContain('nonexistent-job-999');
    }

    const activeJob = harness.store.createJob({
      name: 'active-job',
      tasks: [{ executor: 'builtin-demo', payload: { demo: 'prime-sieve', start: 2, end: 10 } }]
    });

    {
      const { io, stderr } = createCapturedIo();
      const code = await runCli(['delete', activeJob.job.id, '--url', harness.url], io);
      expect(code).toBe(1);
      expect(stderr[0]).toContain('force');
    }

    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(
        ['delete', activeJob.job.id, '--force', '--url', harness.url, '--json'],
        io
      );
      expect(code).toBe(0);
      expect(stderr).toHaveLength(0);
      const parsed = JSON.parse(stdout[0]!) as { ok: boolean; jobId: string };
      expect(parsed.ok).toBe(true);
      expect(parsed.jobId).toBe(activeJob.job.id);
      expect(harness.store.getJob(activeJob.job.id)).toBeNull();
    }
  });

  it('prunes completed jobs with --older-than 0s while leaving pending jobs intact', async () => {
    const harness = await createHarness();
    const done1 = createCompletedJob(harness.store, 'prune-done-1');
    const done2 = createCompletedJob(harness.store, 'prune-done-2');
    const pending = harness.store.createJob({
      name: 'keep-pending',
      tasks: [{ executor: 'builtin-demo', payload: { demo: 'prime-sieve', start: 2, end: 10 } }]
    });

    const { io, stdout, stderr } = createCapturedIo();
    const code = await runCli(
      ['prune', '--older-than', '0s', '--url', harness.url, '--json'],
      io
    );
    expect(code).toBe(0);
    expect(stderr).toHaveLength(0);
    const parsed = JSON.parse(stdout[0]!) as {
      ok: boolean;
      deletedCount: number;
      deletedJobIds: string[];
    };
    expect(parsed.ok).toBe(true);
    expect(parsed.deletedCount).toBe(2);
    expect(parsed.deletedJobIds).toEqual(expect.arrayContaining([done1, done2]));
    expect(harness.store.getJob(done1)).toBeNull();
    expect(harness.store.getJob(done2)).toBeNull();
    expect(harness.store.getJob(pending.job.id)).toBeDefined();
  });

  it('enforces auth token end-to-end via --auth-token and TABGRID_AUTH_TOKEN', async () => {
    const harness = await createHarness({ authToken: 'secret-wave3' });
    const jobId = createCompletedJob(harness.store, 'auth-check-job');

    const observedStatuses: number[] = [];
    const spyingFetch: typeof fetch = async (input, init) => {
      const res = await fetch(input, init);
      observedStatuses.push(res.status);
      return res;
    };

    {
      const { io, stdout, stderr } = createCapturedIo({ fetchFn: spyingFetch });
      const code = await runCli(['status', jobId, '--url', harness.url], io);
      expect(code).toBe(1);
      expect(stdout).toHaveLength(0);
      expect(observedStatuses[0]).toBe(401);
      expect(stderr[0]).toMatch(/Unauthorized/i);
    }

    {
      const { io, stdout, stderr } = createCapturedIo({ fetchFn: spyingFetch });
      const code = await runCli(
        ['status', jobId, '--url', harness.url, '--auth-token', 'secret-wave3'],
        io
      );
      expect(code).toBe(0);
      expect(stderr).toHaveLength(0);
      expect(observedStatuses[1]).toBe(200);
      expect(stdout[0]).toContain(jobId);
      expect(stdout[0]).toContain('auth-check-job');
    }

    {
      const { io, stdout, stderr } = createCapturedIo({
        fetchFn: spyingFetch,
        env: { TABGRID_AUTH_TOKEN: 'secret-wave3' }
      });
      const code = await runCli(['status', jobId, '--url', harness.url], io);
      expect(code).toBe(0);
      expect(stderr).toHaveLength(0);
      expect(observedStatuses[2]).toBe(200);
      expect(stdout[0]).toContain(jobId);
    }
  });

  it('emits rich network error hints containing target URL and actionable guidance', async () => {
    {
      const { io, stderr } = createCapturedIo();
      const code = await runCli(['status', 'job-1', '--url', 'http://127.0.0.1:1'], io);
      expect(code).toBe(1);
      expect(stderr[0]).toContain('http://127.0.0.1:1/api/jobs/job-1');
      expect(stderr[0]).toMatch(/hint:|tabgrid serve|--url|failed/i);
    }

    {
      const { io, stderr } = createCapturedIo({
        fetchFn: async () => {
          const cause = Object.assign(new Error('unable to verify the first certificate'), {
            code: 'DEPTH_ZERO_SELF_SIGNED_CERT'
          });
          throw new TypeError('fetch failed', { cause });
        }
      });
      const code = await runCli(['jobs', '--url', 'https://127.0.0.1:8443'], io);
      expect(code).toBe(1);
      expect(stderr[0]).toContain('https://127.0.0.1:8443/api/jobs');
      expect(stderr[0]).toContain('DEPTH_ZERO_SELF_SIGNED_CERT');
      expect(stderr[0]).toContain('--insecure');
      expect(stderr[0]).toContain('TABGRID_INSECURE=1');
    }

    {
      const { io, stderr } = createCapturedIo({
        fetchFn: async () => {
          const cause = Object.assign(new Error('connect ECONNREFUSED 127.0.0.1:1'), {
            code: 'ECONNREFUSED'
          });
          throw new TypeError('fetch failed', { cause });
        }
      });
      const code = await runCli(['jobs', '--url', 'http://127.0.0.1:1'], io);
      expect(code).toBe(1);
      expect(stderr[0]).toContain('http://127.0.0.1:1/api/jobs');
      expect(stderr[0]).toContain('ECONNREFUSED');
      expect(stderr[0]).toContain('tabgrid serve');
    }
  });
});

describe('Node worker security hardening', () => {
  it('validates same-origin js-module URLs and blocks cross-origin/non-HTTP URLs by default', () => {
    expect(assertSameOriginModuleUrl('/assets/worker.mjs', 'http://127.0.0.1:8765')).toBe(
      'http://127.0.0.1:8765/assets/worker.mjs'
    );
    expect(
      assertSameOriginModuleUrl('http://127.0.0.1:8765/assets/worker.mjs', 'http://127.0.0.1:8765')
    ).toBe('http://127.0.0.1:8765/assets/worker.mjs');

    expect(() =>
      assertSameOriginModuleUrl('https://evil.example/payload.mjs', 'http://127.0.0.1:8765')
    ).toThrow(/cross-origin/i);
    expect(() =>
      assertSameOriginModuleUrl('http://127.0.0.1:9999/payload.mjs', 'http://127.0.0.1:8765')
    ).toThrow(/cross-origin/i);
    expect(() =>
      assertSameOriginModuleUrl('//evil.example/payload.mjs', 'http://127.0.0.1:8765')
    ).toThrow(/protocol-relative/i);
    expect(() =>
      assertSameOriginModuleUrl('data:text/javascript,export default 1', 'http://127.0.0.1:8765')
    ).toThrow(/non-HTTP/i);
    expect(() =>
      assertSameOriginModuleUrl('file:///etc/passwd', 'http://127.0.0.1:8765')
    ).toThrow(/non-HTTP/i);
  });

  it('blocks cross-origin js-module execution in runTerminalWorker unless allowRemoteJsModules is true', async () => {
    const harness = await createHarness();
    const remoteServer = http.createServer((req, res) => {
      if (req.url === '/remote_task.mjs') {
        res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' });
        res.end('export function run(payload) { return { doubled: Number(payload.n) * 2 }; }\n');
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => remoteServer.listen(0, '127.0.0.1', () => resolve()));
    const addr = remoteServer.address();
    const remotePort = typeof addr === 'object' && addr ? addr.port : 0;
    const remoteModuleUrl = `http://127.0.0.1:${remotePort}/remote_task.mjs`;

    try {
      // 1) Default (allowRemoteJsModules: false): cross-origin module is blocked.
      const blockedCreated = harness.store.createJob({
        name: 'blocked-remote-js',
        tasks: [
          {
            key: 'blocked',
            executor: 'js-module',
            entrypoint: remoteModuleUrl,
            payload: { n: 21 },
            maxAttempts: 1,
            requirements: { tags: ['node-cli'] }
          }
        ]
      });

      const ac1 = new AbortController();
      const worker1 = runTerminalWorker({
        url: harness.url,
        workerId: 'wrk-sec-block',
        name: 'sec-block',
        runBenchmark: false,
        json: true,
        signal: ac1.signal,
        pollMinBackoffMs: 20,
        pollMaxBackoffMs: 40,
        stdout: () => {}
      });

      const blockedJob = await waitForJobStatus(harness.store, blockedCreated.job.id);
      ac1.abort();
      await worker1;

      expect(blockedJob.status).toBe('failed');
      const blockedTasks = harness.store.listJobTasks(blockedCreated.job.id);
      expect(blockedTasks[0]?.error).toMatch(/cross-origin/i);

      // 2) With allowRemoteJsModules: true: cross-origin module succeeds.
      const allowedCreated = harness.store.createJob({
        name: 'allowed-remote-js',
        tasks: [
          {
            key: 'allowed',
            executor: 'js-module',
            entrypoint: remoteModuleUrl,
            payload: { n: 21 },
            maxAttempts: 1,
            requirements: { tags: ['node-cli'] }
          }
        ]
      });

      const ac2 = new AbortController();
      const worker2 = runTerminalWorker({
        url: harness.url,
        workerId: 'wrk-sec-allow',
        name: 'sec-allow',
        allowRemoteJsModules: true,
        runBenchmark: false,
        json: true,
        signal: ac2.signal,
        pollMinBackoffMs: 20,
        pollMaxBackoffMs: 40,
        stdout: () => {}
      });

      const allowedJob = await waitForJobStatus(harness.store, allowedCreated.job.id);
      ac2.abort();
      await worker2;

      expect(allowedJob.status).toBe('completed');
      const allowedTasks = harness.store.listJobTasks(allowedCreated.job.id);
      expect(allowedTasks[0]?.result).toEqual({ doubled: 42 });
    } finally {
      await new Promise<void>((resolve) => remoteServer.close(() => resolve()));
    }
  });

  it('rejects oversized modelUrl responses (Content-Length and streaming) and keeps feeds __proto__-safe', async () => {
    let seenFeeds: Record<string, unknown> | null = null;
    const mockOrt: OnnxRuntimeNodeModule = {
      Tensor: class MockTensor {
        readonly type: string;
        readonly dims: readonly number[];
        readonly data: ArrayLike<unknown>;
        constructor(
          type: string,
          data: ArrayLike<unknown> | string[] | boolean[],
          dims?: readonly number[]
        ) {
          this.type = type;
          this.data = data;
          this.dims = dims ?? [data.length];
        }
      },
      InferenceSession: {
        async create() {
          return {
            executionProvider: 'cpu',
            async run(feeds) {
              seenFeeds = feeds;
              return {
                out: {
                  type: 'float32',
                  dims: [1],
                  data: Float32Array.from([99])
                }
              };
            },
            release() {}
          };
        }
      }
    };

    const makeCtx = (payload: Record<string, unknown>) => ({
      task: {
        id: 't-ort-sec',
        jobId: 'j-ort-sec',
        key: 'ort-sec',
        executor: 'onnx-runtime' as const,
        assets: [],
        payload,
        status: 'leased' as const,
        priority: 0,
        attempts: 1,
        maxAttempts: 1,
        timeoutMs: 2000,
        progress: 0,
        createdAt: 0,
        updatedAt: 0
      },
      capabilities: probeNodeCapabilities({ runBenchmark: false }),
      fetchAsset: async () => new ArrayBuffer(8),
      reportProgress: () => undefined,
      signal: new AbortController().signal
    });

    const origFetch = globalThis.fetch;
    try {
      const executor = new OnnxRuntimeNodeExecutor(mockOrt, ['cpu'], 16);

      // 1) Content-Length exceeds maxModelBytes
      globalThis.fetch = (async () =>
        new Response(new Uint8Array(4), {
          status: 200,
          headers: { 'Content-Length': '1024' }
        })) as typeof fetch;

      await expect(
        executor.execute(
          makeCtx({
            modelUrl: 'http://127.0.0.1:8765/assets/big.onnx',
            inputs: { x: [1] }
          })
        )
      ).rejects.toThrow(/exceeds maximum allowed size/i);

      // 2) Streaming body without Content-Length exceeds maxModelBytes
      globalThis.fetch = (async () => {
        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(new Uint8Array(10));
            controller.enqueue(new Uint8Array(10));
            controller.close();
          }
        });
        return new Response(stream, { status: 200 });
      }) as typeof fetch;

      await expect(
        executor.execute(
          makeCtx({
            modelUrl: 'http://127.0.0.1:8765/assets/stream-big.onnx',
            inputs: { x: [1] }
          })
        )
      ).rejects.toThrow(/exceeded maximum allowed size/i);

      // 3) __proto__-safe feeds construction (null-prototype dictionary)
      const protoInputs = JSON.parse(
        '{"__proto__": {"type": "float32", "dims": [2], "data": [1, 2]}, "x": {"type": "float32", "dims": [1], "data": [5]}}'
      ) as Record<string, unknown>;

      const res = await executor.execute(
        makeCtx({
          modelAssetKey: 'small-model',
          inputs: protoInputs
        })
      );
      expect(res.outputs.out.data).toEqual([99]);
      expect(seenFeeds).not.toBeNull();
      expect(Object.getPrototypeOf(seenFeeds)).toBeNull();
      expect(Object.prototype.hasOwnProperty.call(seenFeeds, '__proto__')).toBe(true);
      expect(Object.prototype.hasOwnProperty.call(seenFeeds, 'x')).toBe(true);
      expect(({} as { dims?: unknown }).dims).toBeUndefined();
    } finally {
      globalThis.fetch = origFetch;
    }
  });
});

describe('SDK public exports smoke test', () => {
  it('exports core database, worker, capability, ONNX, and CLI primitives from src/index.js', () => {
    expect(typeof openDatabase).toBe('function');
    expect(typeof initSchema).toBe('function');
    expect(typeof runTerminalWorker).toBe('function');
    expect(typeof probeNodeCapabilities).toBe('function');
    expect(typeof probeNodeCapabilitiesAsync).toBe('function');
    expect(typeof OnnxRuntimeNodeExecutor).toBe('function');
    expect(typeof runCli).toBe('function');
  });
});

describe('Join script syntax verification (/join.ps1 and /join.sh)', () => {
  it('serves syntactically valid /join.ps1 (with TLS 1.2 + $authArgs) and /join.sh', async () => {
    const harness = await createHarness();

    const ps1Res = await fetch(`${harness.url}/join.ps1`);
    expect(ps1Res.status).toBe(200);
    const ps1Text = await ps1Res.text();
    expect(ps1Text).toContain('Tls12');
    expect(ps1Text).toContain('$authArgs');
    expect(ps1Text).toContain('TABGRID_AUTH_TOKEN');

    if (process.platform === 'win32') {
      const psParse = spawnSync(
        'powershell.exe',
        [
          '-NoProfile',
          '-NonInteractive',
          '-Command',
          '$errors = $null; $null = [System.Management.Automation.Language.Parser]::ParseInput($env:TABGRID_TEST_PS1, [ref]$null, [ref]$errors); if ($errors -and $errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }'
        ],
        {
          env: { ...process.env, TABGRID_TEST_PS1: ps1Text },
          encoding: 'utf8'
        }
      );
      if (!psParse.error) {
        expect(psParse.stderr).toBe('');
        expect(psParse.status).toBe(0);
      }
    }

    const shRes = await fetch(`${harness.url}/join.sh`);
    expect(shRes.status).toBe(200);
    const shText = await shRes.text();
    expect(shText).toMatch(/^#!\/usr\/bin\/env sh\n/);
    expect(shText).toContain('set -eu');
    expect(shText).toContain('TABGRID_AUTH_TOKEN');
    expect(shText).toContain('--auth-token');

    const shCheck = spawnSync('sh', ['-n'], {
      input: shText,
      encoding: 'utf8'
    });
    if (!shCheck.error && shCheck.status !== null) {
      expect(shCheck.stderr).toBe('');
      expect(shCheck.status).toBe(0);
    }
  });
});
