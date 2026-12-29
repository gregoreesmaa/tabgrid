import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { validateCapabilities, type LeaseGrant, type TaskRecord } from '@tabgrid/protocol';
import { runCli } from '../src/cli.js';
import { createCoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';
import {
  assertProviderNotFrozen,
  buildFreezeRules,
  buildModalScript,
  CloudBridge,
  CloudSlotBusyError,
  ColabAdapter,
  createFreezeRule,
  DEFAULT_COLAB_FREEZE_UNTIL,
  KaggleAdapter,
  ModalAdapter,
  parseCloudRunnerLine,
  parseFreezeSpec,
  ProviderFrozenError,
  type CloudBatchRequest,
  type CloudProviderAdapter,
  type CloudRunnerCredsPayload,
  type CommandExecOptions,
  type CommandExecResult,
  type CommandRunnerFn
} from '../src/cloud/index.js';

const tempDirs: string[] = [];

function createTempRunner(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tg-cloud-test-'));
  tempDirs.push(dir);
  const runnerPath = path.join(dir, 'tabgrid_cloud_runner.py');
  fs.writeFileSync(
    runnerPath,
    'def main(argv=None):\n    print("[tabgrid-cloud-runner] EXIT_RC=0")\n    return 0\n',
    'utf8'
  );
  return runnerPath;
}

function makeTask(overrides: Partial<TaskRecord> & { id: string; jobId: string }): TaskRecord {
  const now = Date.now();
  return {
    key: overrides.id,
    executor: 'command',
    payload: { command: 'python', args: ['run.py'] },
    assets: [],
    status: 'leased',
    priority: 0,
    attempts: 1,
    maxAttempts: 3,
    timeoutMs: 60_000,
    progress: 0,
    createdAt: now,
    updatedAt: now,
    ...overrides
  };
}

function makeCreds(overrides: Partial<CloudRunnerCredsPayload> = {}): CloudRunnerCredsPayload {
  return {
    version: 1,
    provider: 'colab',
    coordinator_url: 'https://tabgrid.example.com',
    job_id: 'job-1',
    worker_id: 'worker-cloud-1',
    asset_token: 'tok-abc',
    asset_token_expires_at: Date.now() + 3600_000,
    encrypt_assets: false,
    assets: [],
    tasks: [],
    ...overrides
  };
}

function makeRequest(
  runnerPath: string,
  overrides: Partial<CloudBatchRequest> = {}
): CloudBatchRequest {
  return {
    slug: 'tg-test-slug',
    jobId: 'job-1',
    tasks: [makeTask({ id: 'task-1', jobId: 'job-1' })],
    creds: makeCreds(),
    runnerPath,
    ...overrides
  };
}

afterEach(() => {
  vi.useRealTimers();
  for (const dir of tempDirs.splice(0)) {
    fs.rmSync(dir, { recursive: true, force: true });
  }
  vi.restoreAllMocks();
});

describe('parseCloudRunnerLine', () => {
  it('parses all five runner protocol prefixes safely', () => {
    expect(
      parseCloudRunnerLine(
        '[tabgrid-cloud-runner] PROGRESS {"taskId":"t1","progress":0.42,"message":"step 4"}'
      )
    ).toEqual({
      type: 'progress',
      payload: { taskId: 't1', progress: 0.42, message: 'step 4' },
      taskId: 't1',
      progress: 0.42,
      message: 'step 4'
    });

    expect(
      parseCloudRunnerLine(
        '[tabgrid-cloud-runner] CHECKPOINT {"task_id":"t1","seq":2,"progress":0.5,"state":{"epoch":2}}'
      )
    ).toEqual({
      type: 'checkpoint',
      payload: { task_id: 't1', seq: 2, progress: 0.5, state: { epoch: 2 } },
      taskId: 't1'
    });

    expect(
      parseCloudRunnerLine(
        '[tabgrid-cloud-runner] TASK_DONE {"taskId":"t1","result":{"ok":true}}'
      )
    ).toEqual({
      type: 'task_done',
      payload: { taskId: 't1', result: { ok: true } },
      taskId: 't1'
    });

    expect(
      parseCloudRunnerLine(
        '[tabgrid-cloud-runner] TASK_FAIL {"taskId":"t1","error":"boom","retryable":false}'
      )
    ).toEqual({
      type: 'task_fail',
      payload: { taskId: 't1', error: 'boom', retryable: false },
      taskId: 't1'
    });

    expect(parseCloudRunnerLine('[tabgrid-cloud-runner] EXIT_RC=0')).toEqual({
      type: 'exit',
      exitRc: 0
    });
    expect(parseCloudRunnerLine('[tabgrid-cloud-runner] EXIT_RC=137')).toEqual({
      type: 'exit',
      exitRc: 137
    });
  });

  it('returns null for malformed JSON, arrays, non-integer EXIT_RC, and unrelated lines', () => {
    expect(parseCloudRunnerLine('normal log line')).toBeNull();
    expect(parseCloudRunnerLine('[tabgrid-cloud-runner] PROGRESS {bad')).toBeNull();
    expect(parseCloudRunnerLine('[tabgrid-cloud-runner] TASK_DONE [1,2]')).toBeNull();
    expect(parseCloudRunnerLine('[tabgrid-cloud-runner] EXIT_RC=nope')).toBeNull();
    expect(parseCloudRunnerLine('[tabgrid-cloud-runner] EXIT_RC=1.5')).toBeNull();
  });
});

describe('freeze guardrails', () => {
  it('blocks Colab by default through Dec 2026 and unfreezes at 2027-01-01T00:00:00+02:00', () => {
    const rules = buildFreezeRules([], undefined, false);
    const beforeMs = Date.parse('2026-12-29T12:00:00Z');
    const exactEndMs = Date.parse(DEFAULT_COLAB_FREEZE_UNTIL);

    expect(() => assertProviderNotFrozen('colab', rules, beforeMs)).toThrow(
      ProviderFrozenError
    );
    expect(() => assertProviderNotFrozen('colab', rules, exactEndMs)).not.toThrow();
    expect(() => assertProviderNotFrozen('kaggle', rules, beforeMs)).not.toThrow();
    expect(() => assertProviderNotFrozen('modal', rules, beforeMs)).not.toThrow();
  });

  it('parses TABGRID_CLOUD_FREEZE specs and supports overrides', () => {
    const parsed = parseFreezeSpec(
      'colab=2027-02-01T00:00:00Z,modal=2027-03-01T00:00:00Z'
    );
    expect(parsed).toHaveLength(2);
    expect(parsed[0]!.provider).toBe('colab');
    expect(parsed[1]!.provider).toBe('modal');

    const rules = buildFreezeRules(
      [createFreezeRule('modal', '2027-04-01T00:00:00Z', 'budget cap')],
      'colab=off',
      false
    );
    const dec2026 = Date.parse('2026-12-30T00:00:00Z');
    expect(() => assertProviderNotFrozen('colab', rules, dec2026)).not.toThrow();
    expect(() => assertProviderNotFrozen('modal', rules, dec2026)).toThrow(
      ProviderFrozenError
    );

    expect(() => parseFreezeSpec('invalid-entry')).toThrow();
    expect(() => parseFreezeSpec('gcp=2027-01-01T00:00:00Z')).toThrow();
    expect(() => parseFreezeSpec('modal=not-a-date')).toThrow();
  });

  it('prevents ColabAdapter from invoking CLI while frozen', async () => {
    const runnerPath = createTempRunner();
    const mockRun = vi.fn<CommandRunnerFn>();
    const adapter = new ColabAdapter({
      cliBin: 'colab-mock',
      now: () => Date.parse('2026-12-29T10:00:00Z'),
      commandRunner: mockRun
    });

    const avail = await adapter.checkAvailability();
    expect(avail.available).toBe(false);
    expect(avail.reason).toBe('frozen');

    await expect(adapter.executeBatch(makeRequest(runnerPath))).rejects.toThrow(
      ProviderFrozenError
    );
    expect(mockRun).not.toHaveBeenCalled();
  });
});

describe('ColabAdapter', () => {
  it('advertises valid capabilities and respects slot cap in checkAvailability()', async () => {
    const mockRun = vi.fn<CommandRunnerFn>(async () => ({
      exitCode: 0,
      stdout: 'Active assignments: 1\nBalance: 120.5 CU\n',
      stderr: ''
    }));
    const adapter = new ColabAdapter({
      cliBin: 'colab-mock',
      gpu: 'T4',
      maxSlots: 1,
      disableDefaultColabFreeze: true,
      commandRunner: mockRun
    });

    const caps = adapter.getCapabilities();
    expect(validateCapabilities(caps).ok).toBe(true);
    expect(caps.cloudBridge).toBe(true);
    expect(caps.cloudProvider).toBe('colab');
    expect(caps.bf16).toBe(false);
    expect(caps.tags).toContain('colab-t4');

    const avail = await adapter.checkAvailability();
    expect(avail).toEqual({
      available: false,
      reason: 'slot_cap',
      detail: 'Active assignments (1) reached maxSlots (1)',
      activeAssignments: 1,
      maxSlots: 1,
      computeUnits: 120.5
    });
  });

  it('omits --high-mem on L4 even when highMem is requested', async () => {
    const runnerPath = createTempRunner();
    const calls: string[][] = [];
    let credsSeenDir: string | undefined;

    const mockRun = vi.fn<CommandRunnerFn>(
      async (_cmd: string, args: string[], opts?: CommandExecOptions) => {
        calls.push(args);
        if (args[0] === 'upload' && args[4] === '/tmp/.tg_job_creds.json') {
          credsSeenDir = path.dirname(args[3]!);
          expect(fs.existsSync(args[3]!)).toBe(true);
        }
        if (args[0] === 'exec') {
          opts?.onStdoutLine?.(
            '[tabgrid-cloud-runner] TASK_DONE {"taskId":"task-1","result":{"ok":true}}'
          );
          opts?.onStdoutLine?.('[tabgrid-cloud-runner] EXIT_RC=0');
        }
        return { exitCode: 0, stdout: '', stderr: '' };
      }
    );

    const adapter = new ColabAdapter({
      cliBin: 'colab-mock',
      gpu: 'L4',
      highMem: true,
      now: () => Date.parse(DEFAULT_COLAB_FREEZE_UNTIL),
      commandRunner: mockRun
    });
    expect(adapter.getCapabilities().bf16).toBe(true);

    const res = await adapter.executeBatch(makeRequest(runnerPath));
    expect(res.exitRc).toBe(0);
    expect(res.doneTaskIds).toEqual(['task-1']);
    expect(calls[0]).toEqual(['new', '-s', 'tg-test-slug', '--gpu', 'L4']);
    expect(calls[calls.length - 1]).toEqual(['stop', '-s', 'tg-test-slug']);
    expect(credsSeenDir).toBeDefined();
    expect(fs.existsSync(credsSeenDir!)).toBe(false);
  });

  it('retries colab new without --high-mem on shape error', async () => {
    const runnerPath = createTempRunner();
    const newCalls: string[][] = [];

    const mockRun = vi.fn<CommandRunnerFn>(
      async (_cmd: string, args: string[], opts?: CommandExecOptions) => {
        if (args[0] === 'new') {
          newCalls.push(args);
          if (args.includes('--high-mem')) {
            return {
              exitCode: 1,
              stdout: '',
              stderr: 'Requested high-mem shape unavailable'
            };
          }
          return { exitCode: 0, stdout: 'Started', stderr: '' };
        }
        if (args[0] === 'exec') {
          opts?.onStdoutLine?.('[tabgrid-cloud-runner] EXIT_RC=0');
        }
        return { exitCode: 0, stdout: '', stderr: '' };
      }
    );

    const adapter = new ColabAdapter({
      cliBin: 'colab-mock',
      gpu: 'A100',
      highMem: true,
      disableDefaultColabFreeze: true,
      commandRunner: mockRun
    });

    await adapter.executeBatch(makeRequest(runnerPath));
    expect(newCalls).toEqual([
      ['new', '-s', 'tg-test-slug', '--gpu', 'A100', '--high-mem'],
      ['new', '-s', 'tg-test-slug', '--gpu', 'A100']
    ]);
  });

  it('fails when EXIT_RC=0 is missing even if colab exec exits 0, and retries stop once', async () => {
    const runnerPath = createTempRunner();
    let stopAttempts = 0;
    let credsPath = '';

    const mockRun = vi.fn<CommandRunnerFn>(async (_cmd: string, args: string[]) => {
      if (args[0] === 'upload' && args[4] === '/tmp/.tg_job_creds.json') {
        credsPath = args[3]!;
      }
      if (args[0] === 'exec') {
        return { exitCode: 0, stdout: 'Traceback: kernel crash\n', stderr: '' };
      }
      if (args[0] === 'stop') {
        stopAttempts++;
        if (stopAttempts === 1) {
          return { exitCode: 1, stdout: '', stderr: 'transient stop error' };
        }
      }
      return { exitCode: 0, stdout: '', stderr: '' };
    });

    const adapter = new ColabAdapter({
      cliBin: 'colab-mock',
      disableDefaultColabFreeze: true,
      commandRunner: mockRun
    });

    await expect(adapter.executeBatch(makeRequest(runnerPath))).rejects.toThrow(
      /EXIT_RC=0/
    );
    expect(stopAttempts).toBe(2);
    expect(credsPath).not.toBe('');
    expect(fs.existsSync(credsPath)).toBe(false);
  });

  it('runs colab stop in finally when exec throws', async () => {
    const runnerPath = createTempRunner();
    const stopCalls: string[][] = [];

    const mockRun = vi.fn<CommandRunnerFn>(async (_cmd: string, args: string[]) => {
      if (args[0] === 'exec') {
        throw new Error('socket hang up');
      }
      if (args[0] === 'stop') {
        stopCalls.push(args);
      }
      return { exitCode: 0, stdout: '', stderr: '' };
    });

    const adapter = new ColabAdapter({
      cliBin: 'colab-mock',
      disableDefaultColabFreeze: true,
      commandRunner: mockRun
    });

    await expect(adapter.executeBatch(makeRequest(runnerPath))).rejects.toThrow(
      /socket hang up/
    );
    expect(stopCalls).toEqual([['stop', '-s', 'tg-test-slug']]);
  });
});

describe('KaggleAdapter', () => {
  it('writes valid kernel-metadata.json with title === slug, polls status, and parses logs', async () => {
    const runnerPath = createTempRunner();
    let capturedMeta: Record<string, unknown> | undefined;
    let capturedWrapper = '';
    let pushDir = '';
    let statusPolls = 0;

    const mockRun = vi.fn<CommandRunnerFn>(async (_cmd: string, args: string[]) => {
      if (args[0] === 'kernels' && args[1] === 'push') {
        pushDir = args[3]!;
        capturedMeta = JSON.parse(
          fs.readFileSync(path.join(pushDir, 'kernel-metadata.json'), 'utf8')
        ) as Record<string, unknown>;
        capturedWrapper = fs.readFileSync(
          path.join(pushDir, 'runner.py'),
          'utf8'
        );
        return { exitCode: 0, stdout: 'Kernel version 1 successfully pushed.', stderr: '' };
      }
      if (args[0] === 'kernels' && args[1] === 'status') {
        statusPolls++;
        return {
          exitCode: 0,
          stdout:
            statusPolls === 1
              ? 'gregor/tg-kag-1 has status "KernelWorkerStatus.RUNNING"'
              : 'gregor/tg-kag-1 has status "KernelWorkerStatus.COMPLETE"',
          stderr: ''
        };
      }
      if (args[0] === 'kernels' && args[1] === 'logs') {
        return {
          exitCode: 0,
          stdout: [
            '[tabgrid-cloud-runner] PROGRESS {"taskId":"task-1","progress":0.5}',
            '[tabgrid-cloud-runner] TASK_DONE {"taskId":"task-1","result":{"score":99}}',
            '[tabgrid-cloud-runner] EXIT_RC=0'
          ].join('\n'),
          stderr: ''
        };
      }
      return { exitCode: 0, stdout: '', stderr: '' };
    });

    const adapter = new KaggleAdapter({
      cliBin: 'kaggle-mock',
      kaggleUser: 'gregor',
      pollIntervalMs: 0,
      sleep: async () => {},
      commandRunner: mockRun
    });

    const caps = adapter.getCapabilities();
    expect(validateCapabilities(caps).ok).toBe(true);
    expect(caps.bf16).toBe(false);
    expect(caps.cloudProvider).toBe('kaggle');
    expect(caps.tags).toContain('kaggle-2xt4');
    expect(caps.tags).toContain('fp16-only');

    const res = await adapter.executeBatch(
      makeRequest(runnerPath, { slug: 'tg-kag-1' })
    );
    expect(capturedMeta).toEqual({
      id: 'gregor/tg-kag-1',
      title: 'tg-kag-1',
      code_file: 'runner.py',
      language: 'python',
      kernel_type: 'script',
      is_private: true,
      enable_gpu: true,
      enable_tpu: false,
      enable_internet: true
    });
    expect(capturedWrapper).toContain('0o600');
    expect(capturedWrapper).toContain('/tmp/.tg_job_creds.json');
    expect(statusPolls).toBe(2);
    expect(res.exitRc).toBe(0);
    expect(res.doneTaskIds).toEqual(['task-1']);
    expect(fs.existsSync(pushDir)).toBe(false);
  });

  it('throws CloudSlotBusyError on maximum batch GPU session count', async () => {
    const runnerPath = createTempRunner();
    const mockRun = vi.fn<CommandRunnerFn>(async () => ({
      exitCode: 1,
      stdout: '',
      stderr: '400 - Maximum batch GPU session count of 2 reached.'
    }));

    const adapter = new KaggleAdapter({
      cliBin: 'kaggle-mock',
      kaggleUser: 'gregor',
      commandRunner: mockRun
    });

    await expect(
      adapter.executeBatch(makeRequest(runnerPath))
    ).rejects.toBeInstanceOf(CloudSlotBusyError);
  });

  it('falls back to kaggle kernels output when logs are empty', async () => {
    const runnerPath = createTempRunner();
    const mockRun = vi.fn<CommandRunnerFn>(async (_cmd: string, args: string[]) => {
      if (args[1] === 'push') {
        return { exitCode: 0, stdout: 'ok', stderr: '' };
      }
      if (args[1] === 'status') {
        return { exitCode: 0, stdout: 'status: complete', stderr: '' };
      }
      if (args[1] === 'logs') {
        return { exitCode: 1, stdout: '', stderr: 'no logs' };
      }
      if (args[1] === 'output') {
        const outDir = args[4]!;
        fs.writeFileSync(
          path.join(outDir, 'kernel.log'),
          '[tabgrid-cloud-runner] TASK_DONE {"taskId":"task-1","result":{}}\n[tabgrid-cloud-runner] EXIT_RC=0\n',
          'utf8'
        );
        return { exitCode: 0, stdout: '', stderr: '' };
      }
      return { exitCode: 0, stdout: '', stderr: '' };
    });

    const adapter = new KaggleAdapter({
      cliBin: 'kaggle-mock',
      kaggleUser: 'gregor',
      pollIntervalMs: 0,
      sleep: async () => {},
      commandRunner: mockRun
    });

    const res = await adapter.executeBatch(makeRequest(runnerPath));
    expect(res.exitRc).toBe(0);
    expect(res.doneTaskIds).toEqual(['task-1']);
  });
});

describe('ModalAdapter', () => {
  it('generates Modal script with @app.function(gpu=...) and parses streamed events', async () => {
    const runnerPath = createTempRunner();
    let scriptPath = '';
    let scriptContent = '';

    const scriptPreview = buildModalScript({
      slug: 'tg-mod-1',
      gpu: 'L4',
      timeoutSec: 1800,
      runnerSource: 'def main(argv=None): return 0',
      credsJson: '{}'
    });
    expect(scriptPreview).toContain('@app.function(gpu="L4", timeout=1800)');
    expect(scriptPreview).toContain('0o600');

    const mockRun = vi.fn<CommandRunnerFn>(
      async (_cmd: string, args: string[], opts?: CommandExecOptions) => {
        scriptPath = args[1]!;
        scriptContent = fs.readFileSync(scriptPath, 'utf8');
        opts?.onStdoutLine?.(
          '[tabgrid-cloud-runner] CHECKPOINT {"taskId":"task-1","seq":1,"progress":0.3,"state":{"step":3}}'
        );
        opts?.onStdoutLine?.(
          '[tabgrid-cloud-runner] TASK_DONE {"taskId":"task-1","result":{"ok":true}}'
        );
        opts?.onStdoutLine?.('[tabgrid-cloud-runner] EXIT_RC=0');
        return { exitCode: 0, stdout: '', stderr: '' };
      }
    );

    const adapter = new ModalAdapter({
      cliBin: 'modal-mock',
      gpu: 'A100',
      timeoutSec: 900,
      commandRunner: mockRun
    });

    const caps = adapter.getCapabilities();
    expect(validateCapabilities(caps).ok).toBe(true);
    expect(caps.bf16).toBe(true);
    expect(caps.cloudProvider).toBe('modal');

    const res = await adapter.executeBatch(makeRequest(runnerPath));
    expect(scriptContent).toContain('@app.function(gpu="A100", timeout=900)');
    expect(res.exitRc).toBe(0);
    expect(res.doneTaskIds).toEqual(['task-1']);
    expect(fs.existsSync(scriptPath)).toBe(false);
  });
});

describe('CloudBridge', () => {
  it('coalesces 2 shards from 1 job, mints scoped encrypted token, renews leases, and completes both tasks', async () => {
    const runnerPath = createTempRunner();
    const prevId = process.env.CF_ACCESS_CLIENT_ID;
    const prevSecret = process.env.CF_ACCESS_CLIENT_SECRET;
    process.env.CF_ACCESS_CLIENT_ID = 'cf-id-test';
    process.env.CF_ACCESS_CLIENT_SECRET = 'cf-secret-test';

    try {
      const taskA = makeTask({
        id: 't-a',
        jobId: 'job-batch',
        assets: [
          {
            id: 'a1',
            url: '/api/assets/cas/aaaa1111',
            sha256: 'AAAA1111',
            ephemeralRamOnly: true
          } as TaskRecord['assets'][number]
        ]
      });
      const taskB = makeTask({
        id: 't-b',
        jobId: 'job-batch',
        assets: [
          {
            id: 'a2',
            url: 'https://tabgrid.example.com/api/assets/cas/bbbb2222',
            sha256: 'bbbb2222'
          }
        ]
      });

      const leases: LeaseGrant[] = [
        {
          task: taskA,
          leaseToken: 'lease-a',
          leaseExpiresAt: Date.now() + 60_000,
          heartbeatIntervalMs: 1000
        },
        {
          task: taskB,
          leaseToken: 'lease-b',
          leaseExpiresAt: Date.now() + 60_000,
          heartbeatIntervalMs: 1000
        }
      ];

      const calls: Array<{ url: string; body: Record<string, unknown> }> = [];
      let claimIdx = 0;

      const mockFetch: typeof fetch = async (input, init) => {
        const url = String(input);
        const body = init?.body
          ? (JSON.parse(String(init.body)) as Record<string, unknown>)
          : {};
        calls.push({ url, body });

        if (url.endsWith('/api/workers/register')) {
          return new Response(
            JSON.stringify({ id: 'w-cloud-1', name: 'bridge', status: 'online' }),
            { status: 200 }
          );
        }
        if (url.endsWith('/claim')) {
          const lease = leases[claimIdx++];
          if (!lease) {
            return new Response(null, { status: 204 });
          }
          return new Response(JSON.stringify({ lease }), { status: 200 });
        }
        if (url.endsWith('/api/assets/tokens')) {
          return new Response(
            JSON.stringify({
              token: 'hmac-tok-123',
              expiresAt: Date.now() + 3600_000,
              encKeyId: 'k-1',
              aesKeyB64: 'YWVzLWtleQ=='
            }),
            { status: 200 }
          );
        }
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      };

      const executeBatch = vi.fn(async (req: CloudBatchRequest) => {
        expect(req.tasks.map((t) => t.id)).toEqual(['t-a', 't-b']);
        expect(req.creds.version).toBe(1);
        expect(req.creds.assets.map((a) => a.id)).toEqual(['a1', 'a2']);
        expect(req.creds.tasks.map((t) => t.task_id)).toEqual(['t-a', 't-b']);
        expect(req.creds.tasks.map((t) => t.task_key)).toEqual(['t-a', 't-b']);
        expect(req.creds.coordinator_url).toBe('https://tabgrid.example.com');
        expect(req.creds.encrypt_assets).toBe(true);
        expect(req.creds.aes_key_b64).toBe('YWVzLWtleQ==');
        expect(req.creds.enc_key_id).toBe('k-1');
        expect(req.creds.cf_access_client_id).toBe('cf-id-test');
        expect(req.creds.cf_access_client_secret).toBe('cf-secret-test');

        req.onEvent?.({
          type: 'progress',
          taskId: 't-a',
          progress: 0.5,
          message: 'halfway',
          payload: { taskId: 't-a', progress: 0.5, message: 'halfway' }
        });
        req.onEvent?.({
          type: 'checkpoint',
          taskId: 't-a',
          payload: { taskId: 't-a', seq: 1, progress: 0.5, state: { step: 5 } }
        });
        req.onEvent?.({
          type: 'task_done',
          taskId: 't-a',
          payload: { taskId: 't-a', result: { shard: 'a' } }
        });
        req.onEvent?.({
          type: 'task_done',
          taskId: 't-b',
          payload: { taskId: 't-b', result: { shard: 'b' } }
        });
        return {
          provider: 'modal' as const,
          slug: req.slug,
          exitRc: 0,
          processExitCode: 0,
          events: [],
          doneTaskIds: ['t-a', 't-b'],
          failedTaskIds: [],
          stdoutTail: '',
          stderrTail: '',
          cleanupOk: true
        };
      });

      const fakeAdapter: CloudProviderAdapter = {
        provider: 'modal',
        getCapabilities: () => new ModalAdapter().getCapabilities(),
        checkAvailability: async () => ({ available: true }),
        executeBatch
      };

      const bridge = new CloudBridge(
        {
          coordinatorUrl: 'http://127.0.0.1:8765',
          publicUrl: 'https://tabgrid.example.com',
          provider: 'modal',
          coalesceBatch: 4,
          runnerPath,
          fetchFn: mockFetch
        },
        fakeAdapter
      );

      const outcome = await bridge.runOnce();
      expect(outcome.status).toBe('executed');
      expect(executeBatch).toHaveBeenCalledTimes(1);

      const tokenCall = calls.find((c) => c.url.endsWith('/api/assets/tokens'));
      expect(tokenCall?.body).toEqual({
        jobId: 'job-batch',
        ttlMs: 6 * 3_600_000,
        readSha256s: ['aaaa1111', 'bbbb2222'],
        readPaths: ['/api/assets/cas/aaaa1111', '/api/assets/cas/bbbb2222'],
        allowUpload: true,
        encrypt: true
      });

      const doneA = calls.find((c) => c.url.endsWith('/api/tasks/t-a/complete'));
      const doneB = calls.find((c) => c.url.endsWith('/api/tasks/t-b/complete'));
      const ckptA = calls.find((c) => c.url.endsWith('/api/tasks/t-a/checkpoint'));
      const hb = calls.find((c) => c.url.endsWith('/heartbeat'));
      expect(doneA?.body.result).toEqual({ shard: 'a' });
      expect(doneB?.body.result).toEqual({ shard: 'b' });
      expect(ckptA?.body.seq).toBe(1);
      expect(hb?.body.leaseToken).toBe('lease-a');
      expect(hb?.body.progress).toBe(0.5);
    } finally {
      if (prevId === undefined) delete process.env.CF_ACCESS_CLIENT_ID;
      else process.env.CF_ACCESS_CLIENT_ID = prevId;
      if (prevSecret === undefined) delete process.env.CF_ACCESS_CLIENT_SECRET;
      else process.env.CF_ACCESS_CLIENT_SECRET = prevSecret;
    }
  });

  it('marks unfinished tasks failed with retryable: true when executeBatch throws, and separates distinct jobIds', async () => {
    const runnerPath = createTempRunner();
    const task1 = makeTask({ id: 't-j1', jobId: 'job-1' });
    const task2 = makeTask({ id: 't-j2', jobId: 'job-2' });
    const leases: LeaseGrant[] = [
      { task: task1, leaseToken: 'l-1', leaseExpiresAt: 0, heartbeatIntervalMs: 1000 },
      { task: task2, leaseToken: 'l-2', leaseExpiresAt: 0, heartbeatIntervalMs: 1000 }
    ];
    let claimIdx = 0;
    const calls: Array<{ url: string; body: Record<string, unknown> }> = [];

    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      const body = init?.body
        ? (JSON.parse(String(init.body)) as Record<string, unknown>)
        : {};
      calls.push({ url, body });
      if (url.endsWith('/api/workers/register')) {
        return new Response(JSON.stringify({ id: 'w-2' }), { status: 200 });
      }
      if (url.endsWith('/claim')) {
        const lease = leases[claimIdx++];
        return lease
          ? new Response(JSON.stringify({ lease }), { status: 200 })
          : new Response(null, { status: 204 });
      }
      if (url.endsWith('/api/assets/tokens')) {
        return new Response(
          JSON.stringify({ token: 'tok', expiresAt: Date.now() + 3600_000 }),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    };

    const executeBatch = vi.fn(async (req: CloudBatchRequest) => {
      if (req.jobId === 'job-1') {
        throw new Error('VM preempted');
      }
      req.onEvent?.({
        type: 'task_done',
        taskId: 't-j2',
        payload: { taskId: 't-j2', result: { ok: true } }
      });
      return {
        provider: 'colab' as const,
        slug: req.slug,
        exitRc: 0,
        processExitCode: 0,
        events: [],
        doneTaskIds: ['t-j2'],
        failedTaskIds: [],
        stdoutTail: '',
        stderrTail: '',
        cleanupOk: true
      };
    });

    const bridge = new CloudBridge(
      {
        coordinatorUrl: 'http://127.0.0.1:8765',
        provider: 'colab',
        coalesceBatch: 2,
        runnerPath,
        fetchFn: mockFetch
      },
      {
        provider: 'colab',
        getCapabilities: () =>
          new ColabAdapter({ disableDefaultColabFreeze: true }).getCapabilities(),
        checkAvailability: async () => ({ available: true }),
        executeBatch
      }
    );

    const outcome = await bridge.runOnce();
    expect(outcome.status).toBe('executed');
    expect(executeBatch).toHaveBeenCalledTimes(2);
    expect(executeBatch.mock.calls[0]![0].jobId).toBe('job-1');
    expect(executeBatch.mock.calls[1]![0].jobId).toBe('job-2');

    const failCall = calls.find((c) => c.url.endsWith('/api/tasks/t-j1/fail'));
    expect(failCall?.body.retryable).toBe(true);
    expect(String(failCall?.body.error)).toContain('VM preempted');
    expect(calls.some((c) => c.url.endsWith('/api/tasks/t-j2/complete'))).toBe(
      true
    );
  });

  it('sends standing idle heartbeats on interval, skips during active batch, and clears timer on stop()', async () => {
    vi.useFakeTimers();
    const runnerPath = createTempRunner();
    let heartbeatCount = 0;
    let registerCount = 0;
    let claimCount = 0;
    let releaseBatch!: () => void;
    const batchStarted = new Promise<void>((resolve) => {
      releaseBatch = resolve;
    });
    let finishBatch!: () => void;
    const batchGate = new Promise<void>((resolve) => {
      finishBatch = resolve;
    });

    const mockFetch: typeof fetch = async (input) => {
      const url = String(input);
      if (url.endsWith('/api/workers/register')) {
        registerCount++;
        return new Response(JSON.stringify({ id: 'wrk_idle_hb' }), { status: 200 });
      }
      if (url.endsWith('/heartbeat')) {
        heartbeatCount++;
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (url.endsWith('/claim')) {
        claimCount++;
        if (claimCount === 3) {
          return new Response(
            JSON.stringify({
              lease: {
                task: makeTask({ id: 't-active', jobId: 'job-active' }),
                leaseToken: 'lease-active',
                leaseExpiresAt: Date.now() + 60_000,
                heartbeatIntervalMs: 30_000
              }
            }),
            { status: 200 }
          );
        }
        return new Response(null, { status: 204 });
      }
      if (url.endsWith('/api/assets/tokens')) {
        return new Response(
          JSON.stringify({ token: 'tok', expiresAt: Date.now() + 3600_000 }),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    };

    const bridge = new CloudBridge(
      {
        coordinatorUrl: 'http://127.0.0.1:8765',
        provider: 'modal',
        workerId: 'wrk_idle_hb',
        pollIntervalMs: 120_000,
        heartbeatIntervalMs: 30_000,
        runnerPath,
        fetchFn: mockFetch
      },
      {
        provider: 'modal',
        getCapabilities: () => new ModalAdapter().getCapabilities(),
        checkAvailability: async () => ({ available: true }),
        executeBatch: async (req) => {
          releaseBatch();
          await batchGate;
          req.onEvent?.({
            type: 'task_done',
            taskId: 't-active',
            payload: { taskId: 't-active', result: { ok: true } }
          });
          return {
            provider: 'modal',
            slug: req.slug,
            exitRc: 0,
            processExitCode: 0,
            events: [],
            doneTaskIds: ['t-active'],
            failedTaskIds: [],
            stdoutTail: '',
            stderrTail: '',
            cleanupOk: true
          };
        }
      }
    );

    const startPromise = bridge.start();
    // Initial register + first idle poll completed; next poll is 120s away.
    await vi.advanceTimersByTimeAsync(0);
    expect(registerCount).toBe(1);
    expect(heartbeatCount).toBe(0);

    // Three 30s intervals keep the worker online past the 90s reaper threshold.
    await vi.advanceTimersByTimeAsync(90_000);
    expect(heartbeatCount).toBe(3);

    // Advance into the next poll (120s) where claim returns a task -> wait for batch start.
    // Note: claimCount is 1 (boot) -> at 120s claimCount becomes 2 (204), at 240s claimCount becomes 3 (task).
    await vi.advanceTimersByTimeAsync(150_000);
    await batchStarted;
    const hbBeforeActiveTick = heartbeatCount;
    // Advance 30s while activeBatchRunning === true: lease timer sends 1 heartbeat, idle timer skips (not 2).
    await vi.advanceTimersByTimeAsync(30_000);
    expect(heartbeatCount - hbBeforeActiveTick).toBe(1);

    finishBatch();
    await bridge.stop();
    await startPromise;

    const hbAfterStop = heartbeatCount;
    await vi.advanceTimersByTimeAsync(90_000);
    expect(heartbeatCount).toBe(hbAfterStop);
  });

  it('retries initial registerWorker() on boot until coordinator responds', async () => {
    vi.useFakeTimers();
    const runnerPath = createTempRunner();
    let registerAttempts = 0;

    const mockFetch: typeof fetch = async (input) => {
      const url = String(input);
      if (url.endsWith('/api/workers/register')) {
        registerAttempts++;
        if (registerAttempts < 3) {
          throw new Error('ECONNREFUSED');
        }
        return new Response(JSON.stringify({ id: 'wrk_boot_retry' }), { status: 200 });
      }
      if (url.endsWith('/claim')) {
        return new Response(null, { status: 204 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    };

    const bridge = new CloudBridge(
      {
        coordinatorUrl: 'http://127.0.0.1:8765',
        provider: 'modal',
        workerId: 'wrk_boot_retry',
        pollIntervalMs: 100,
        heartbeatIntervalMs: 30_000,
        runnerPath,
        fetchFn: mockFetch
      },
      {
        provider: 'modal',
        getCapabilities: () => new ModalAdapter().getCapabilities(),
        checkAvailability: async () => ({ available: true }),
        executeBatch: async () => {
          throw new Error('unexpected');
        }
      }
    );

    const startPromise = bridge.start();
    await vi.advanceTimersByTimeAsync(0);
    expect(registerAttempts).toBe(1);

    // Backoff uses Math.max(500, pollIntervalMs) = 500ms.
    await vi.advanceTimersByTimeAsync(500);
    expect(registerAttempts).toBe(2);

    await vi.advanceTimersByTimeAsync(500);
    expect(registerAttempts).toBe(3);

    await bridge.stop();
    await startPromise;
  });

  it('self-heals by re-registering worker on HTTP 404 from claim or heartbeat', async () => {
    const runnerPath = createTempRunner();
    let registerCalls = 0;
    let claimCalls = 0;
    let heartbeatCalls = 0;
    let available = true;

    const mockFetch: typeof fetch = async (input) => {
      const url = String(input);
      if (url.endsWith('/api/workers/register')) {
        registerCalls++;
        return new Response(JSON.stringify({ id: 'wrk_404_heal' }), { status: 200 });
      }
      if (url.endsWith('/claim')) {
        claimCalls++;
        if (claimCalls === 1) {
          return new Response('worker not found', { status: 404 });
        }
        return new Response(null, { status: 204 });
      }
      if (url.endsWith('/heartbeat')) {
        heartbeatCalls++;
        if (heartbeatCalls === 1) {
          return new Response('worker not found', { status: 404 });
        }
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    };

    const bridge = new CloudBridge(
      {
        coordinatorUrl: 'http://127.0.0.1:8765',
        provider: 'modal',
        workerId: 'wrk_404_heal',
        runnerPath,
        fetchFn: mockFetch
      },
      {
        provider: 'modal',
        getCapabilities: () => new ModalAdapter().getCapabilities(),
        checkAvailability: async () =>
          available
            ? { available: true }
            : { available: false, reason: 'frozen', detail: 'paused' },
        executeBatch: async () => {
          throw new Error('unexpected');
        }
      }
    );

    await bridge.registerWorker();
    expect(registerCalls).toBe(1);

    // 404 from claim triggers automatic re-register and returns idle cleanly.
    const claimOutcome = await bridge.runOnce();
    expect(claimOutcome.status).toBe('idle');
    expect(registerCalls).toBe(2);

    // 404 from heartbeat (while unavailable/frozen) triggers automatic re-register.
    available = false;
    const hbOutcome = await bridge.runOnce();
    expect(hbOutcome.status).toBe('unavailable');
    expect(registerCalls).toBe(3);

    // Subsequent idle call succeeds cleanly without extra re-register.
    available = true;
    const okOutcome = await bridge.runOnce();
    expect(okOutcome.status).toBe('idle');
    expect(registerCalls).toBe(3);
  });

  it('forwards authToken as Authorization: Bearer on register, claim, heartbeat, and /api/assets/tokens', async () => {
    const runnerPath = createTempRunner();
    const recordedAuth = new Map<string, string | null>();
    let claimCount = 0;

    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      const pathname = new URL(url).pathname;
      const authHeader = new Headers(init?.headers).get('authorization');
      recordedAuth.set(pathname, authHeader);

      if (pathname === '/api/workers/register') {
        return new Response(JSON.stringify({ id: 'wrk_auth_test' }), { status: 200 });
      }
      if (pathname.endsWith('/claim')) {
        claimCount++;
        if (claimCount === 1) {
          return new Response(
            JSON.stringify({
              lease: {
                task: makeTask({ id: 't-auth', jobId: 'job-auth' }),
                leaseToken: 'lease-auth',
                leaseExpiresAt: Date.now() + 60_000,
                heartbeatIntervalMs: 30_000
              }
            }),
            { status: 200 }
          );
        }
        return new Response(null, { status: 204 });
      }
      if (pathname === '/api/assets/tokens') {
        return new Response(
          JSON.stringify({ token: 'asset-tok', expiresAt: Date.now() + 3600_000 }),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    };

    const bridge = new CloudBridge(
      {
        coordinatorUrl: 'http://127.0.0.1:8765',
        provider: 'modal',
        workerId: 'wrk_auth_test',
        authToken: 'secret-bearer-token',
        runnerPath,
        fetchFn: mockFetch
      },
      {
        provider: 'modal',
        getCapabilities: () => new ModalAdapter().getCapabilities(),
        checkAvailability: async () => ({ available: true }),
        executeBatch: async (req) => {
          req.onEvent?.({
            type: 'progress',
            taskId: 't-auth',
            progress: 0.5,
            payload: { taskId: 't-auth', progress: 0.5 }
          });
          req.onEvent?.({
            type: 'task_done',
            taskId: 't-auth',
            payload: { taskId: 't-auth', result: { ok: true } }
          });
          return {
            provider: 'modal',
            slug: req.slug,
            exitRc: 0,
            processExitCode: 0,
            events: [],
            doneTaskIds: ['t-auth'],
            failedTaskIds: [],
            stdoutTail: '',
            stderrTail: '',
            cleanupOk: true
          };
        }
      }
    );

    await bridge.registerWorker();
    const outcome = await bridge.runOnce();
    expect(outcome.status).toBe('executed');
    expect(recordedAuth.get('/api/workers/register')).toBe('Bearer secret-bearer-token');
    expect(recordedAuth.get('/api/workers/wrk_auth_test/claim')).toBe('Bearer secret-bearer-token');
    expect(recordedAuth.get('/api/workers/wrk_auth_test/heartbeat')).toBe('Bearer secret-bearer-token');
    expect(recordedAuth.get('/api/assets/tokens')).toBe('Bearer secret-bearer-token');
  });

  it('CLI cloud-bridge --provider colab --gpu H100 --once --json uses deterministic workerId and reports frozen with 0 CLI calls in Dec 2026', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-12-29T12:00:00Z'));

    const stdoutLines: string[] = [];
    const stderrLines: string[] = [];
    const recordedCalls: Array<{ url: string; body: Record<string, unknown> }> = [];
    const spawnSpy = vi.spyOn(ColabAdapter.prototype, 'executeBatch');

    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      const body = init?.body
        ? (JSON.parse(String(init.body)) as Record<string, unknown>)
        : {};
      recordedCalls.push({ url, body });
      if (url.endsWith('/api/workers/register')) {
        return new Response(
          JSON.stringify({ id: body.id ?? 'fallback', status: 'online' }),
          { status: 200 }
        );
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    };

    const code = await runCli(
      [
        'cloud-bridge',
        '--provider',
        'colab',
        '--gpu',
        'H100',
        '--cli-bin',
        'colab-must-not-be-invoked',
        '--once',
        '--json',
        '--url',
        'http://127.0.0.1:8765'
      ],
      {
        stdout: (line) => stdoutLines.push(line),
        stderr: (line) => stderrLines.push(line),
        readStdin: async () => '',
        fetchFn: mockFetch,
        env: {}
      }
    );

    expect(code).toBe(0);
    expect(stderrLines).toEqual([]);
    expect(spawnSpy).not.toHaveBeenCalled();

    const registerCall = recordedCalls.find((c) => c.url.endsWith('/api/workers/register'));
    expect(registerCall?.body.id).toBe('wrk_cloud_colab_h100');

    // Heartbeat sent while frozen, and zero /claim calls issued.
    expect(recordedCalls.some((c) => c.url.endsWith('/api/workers/wrk_cloud_colab_h100/heartbeat'))).toBe(true);
    expect(recordedCalls.some((c) => c.url.endsWith('/claim'))).toBe(false);

    const parsed = JSON.parse(stdoutLines.join('\n')) as {
      status: string;
      availability?: { available: boolean; reason?: string };
    };
    expect(parsed.status).toBe('unavailable');
    expect(parsed.availability?.available).toBe(false);
    expect(parsed.availability?.reason).toBe('frozen');
  });
});

function hasPythonWithCryptography(): boolean {
  const probe = spawnSync(
    'python',
    ['-c', 'import cryptography.hazmat.primitives.ciphers.aead; print("OK")'],
    { encoding: 'utf8', env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1' } }
  );
  return probe.status === 0 && probe.stdout.includes('OK');
}

function buildMinimalTar(entries: Array<{ name: string; content: Buffer }>): Buffer {
  const blocks: Buffer[] = [];
  for (const entry of entries) {
    const header = Buffer.alloc(512, 0);
    header.write(entry.name, 0, Math.min(100, Buffer.byteLength(entry.name)), 'utf8');
    header.write('0000644\0', 100, 8, 'ascii');
    header.write('0000000\0', 108, 8, 'ascii');
    header.write('0000000\0', 116, 8, 'ascii');
    header.write(entry.content.length.toString(8).padStart(11, '0') + '\0', 124, 12, 'ascii');
    header.write('00000000000\0', 136, 12, 'ascii');
    header.write('        ', 148, 8, 'ascii');
    header.write('0', 156, 1, 'ascii');
    header.write('ustar\0', 257, 6, 'ascii');
    header.write('00', 263, 2, 'ascii');
    let checksum = 0;
    for (let i = 0; i < 512; i++) {
      checksum += header[i]!;
    }
    header.write(checksum.toString(8).padStart(6, '0') + '\0 ', 148, 8, 'ascii');
    blocks.push(header);
    blocks.push(entry.content);
    const pad = (512 - (entry.content.length % 512)) % 512;
    if (pad > 0) {
      blocks.push(Buffer.alloc(pad, 0));
    }
  }
  blocks.push(Buffer.alloc(1024, 0));
  return Buffer.concat(blocks);
}

describe('CloudBridge + Python runner loopback E2E', () => {
  it('streams zero-copy encrypted tar, coalesces 2 shards, uploads chunked output, unlinks creds, and completes tasks', async () => {
    const runnerPath = path.resolve(
      import.meta.dirname,
      '../src/cloud/tabgrid_cloud_runner.py'
    );
    expect(fs.existsSync(runnerPath)).toBe(true);
    if (!hasPythonWithCryptography()) {
      throw new Error('python with cryptography package is required for loopback E2E test');
    }

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tg-loopback-e2e-'));
    tempDirs.push(tmpDir);
    const dbPath = path.join(tmpDir, 'tabgrid.db');
    const assetsDir = path.join(tmpDir, 'assets');
    const externalDir = path.join(tmpDir, 'external');
    fs.mkdirSync(assetsDir, { recursive: true });
    fs.mkdirSync(externalDir, { recursive: true });

    const tarBuf = buildMinimalTar([
      { name: 'payload.txt', content: Buffer.from('hello-ephemeral-world', 'utf8') }
    ]);
    const tarPath = path.join(externalDir, 'bundle.tar');
    fs.writeFileSync(tarPath, tarBuf);

    const scriptSrc = [
      'import os, pathlib, sys',
      'shard = os.environ["TABGRID_TASK_KEY"]',
      'bundle_file = pathlib.Path(os.environ["TABGRID_ASSET_BUNDLE_TAR"]) / "payload.txt"',
      'text = bundle_file.read_text(encoding="utf-8")',
      'out_file = pathlib.Path(os.environ["TABGRID_OUT_DIR"]) / f"{shard}.txt"',
      'out_file.write_text(f"{shard}:{text}", encoding="utf-8")',
      'print(f"metric_shard={shard} processed=1", flush=True)'
    ].join('\n');
    const scriptPath = path.join(externalDir, 'worker.py');
    fs.writeFileSync(scriptPath, scriptSrc, 'utf8');

    const store = new GridStore(dbPath);
    const coord = createCoordinatorServer({
      store,
      assetsDir,
      reaperIntervalMs: 0,
      maxChunkPartBytes: 1024 * 1024
    });
    const url = await coord.start(0, '127.0.0.1');

    try {
      const regTarRes = await fetch(`${url}/api/assets/register-local`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: tarPath, verifySha256: true })
      });
      expect(regTarRes.status).toBe(201);
      const regTar = (await regTarRes.json()) as { sha256: string; bytes: number; url: string };

      const regScriptRes = await fetch(`${url}/api/assets/register-local`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: scriptPath, verifySha256: true })
      });
      expect(regScriptRes.status).toBe(201);
      const regScript = (await regScriptRes.json()) as {
        sha256: string;
        bytes: number;
        url: string;
      };

      // Enqueue a 2-shard cloud-opt-in job
      const jobRes = await fetch(`${url}/api/jobs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: 'cloud-e2e-2shard',
          defaultRequirements: {
            allowCloudBurst: true,
            requireCommand: true,
            tags: ['modal']
          },
          defaultAssets: [
            {
              id: 'bundle.tar',
              url: regTar.url,
              sha256: regTar.sha256,
              sizeBytes: regTar.bytes,
              ephemeralRamOnly: true,
              encryption: 'aes256gcm'
            },
            {
              id: 'worker',
              url: regScript.url,
              sha256: regScript.sha256,
              sizeBytes: regScript.bytes
            }
          ],
          tasks: [
            {
              key: 'shard-0',
              executor: 'command',
              payload: { command: 'python', scriptAsset: 'worker' }
            },
            {
              key: 'shard-1',
              executor: 'command',
              payload: { command: 'python', scriptAsset: 'worker' }
            }
          ]
        })
      });
      expect(jobRes.status).toBe(201);
      const created = (await jobRes.json()) as { job: { id: string } };

      let credsPathSeen = '';
      let exitRcSeen: number | undefined;
      let executeCalls = 0;

      const loopbackAdapter: CloudProviderAdapter = {
        provider: 'modal',
        getCapabilities: () =>
          new ModalAdapter({ gpu: 'L4' }).getCapabilities(),
        checkAvailability: async () => ({ available: true }),
        executeBatch: async (req) => {
          executeCalls += 1;
          credsPathSeen = path.join(tmpDir, 'creds.json');
          const credsPayload = {
            ...req.creds,
            work_dir: path.join(tmpDir, 'work'),
            shm_root: path.join(tmpDir, 'fake_shm'),
            range_chunk_bytes: 16 * 1024 * 1024,
            upload_part_bytes: 1024
          };
          fs.writeFileSync(credsPathSeen, JSON.stringify(credsPayload), 'utf8');

          const doneTaskIds: string[] = [];
          const failedTaskIds: string[] = [];
          const events = [];
          let stdoutTail = '';
          let stderrTail = '';

          const exitCode = await new Promise<number>((resolve, reject) => {
            const child = spawn(
              'python',
              [
                runnerPath,
                '--creds',
                credsPathSeen,
                '--allow-non-tmpfs-for-tests'
              ],
              {
                env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1' },
                stdio: ['ignore', 'pipe', 'pipe']
              }
            );
            let buf = '';
            child.stdout.on('data', (chunk: Buffer) => {
              const s = chunk.toString('utf8');
              stdoutTail += s;
              buf += s;
              const lines = buf.split(/\r?\n/);
              buf = lines.pop() ?? '';
              for (const line of lines) {
                const ev = parseCloudRunnerLine(line);
                if (!ev) continue;
                events.push(ev);
                req.onEvent?.(ev);
                if (ev.type === 'task_done' && ev.taskId) doneTaskIds.push(ev.taskId);
                if (ev.type === 'task_fail' && ev.taskId) failedTaskIds.push(ev.taskId);
                if (ev.type === 'exit') exitRcSeen = ev.exitRc;
              }
            });
            child.stderr.on('data', (chunk: Buffer) => {
              stderrTail += chunk.toString('utf8');
            });
            child.on('error', reject);
            child.on('close', (code) => {
              if (buf.trim()) {
                const ev = parseCloudRunnerLine(buf);
                if (ev) {
                  events.push(ev);
                  req.onEvent?.(ev);
                  if (ev.type === 'task_done' && ev.taskId) doneTaskIds.push(ev.taskId);
                  if (ev.type === 'task_fail' && ev.taskId) failedTaskIds.push(ev.taskId);
                  if (ev.type === 'exit') exitRcSeen = ev.exitRc;
                }
              }
              resolve(code ?? 1);
            });
          });

          return {
            provider: 'modal',
            slug: req.slug,
            exitRc: exitRcSeen ?? null,
            processExitCode: exitCode,
            events,
            doneTaskIds,
            failedTaskIds,
            stdoutTail,
            stderrTail,
            cleanupOk: true
          };
        }
      };

      const bridge = new CloudBridge(
        {
          coordinatorUrl: url,
          provider: 'modal',
          coalesceBatch: 4,
          runnerPath
        },
        loopbackAdapter
      );

      await bridge.registerWorker();
      const outcome = await bridge.runOnce();
      await bridge.stop();

      expect(outcome.status).toBe('executed');
      expect(executeCalls).toBe(1);
      expect(exitRcSeen).toBe(0);
      expect(fs.existsSync(credsPathSeen)).toBe(false);

      // Verify both tasks completed and uploaded artifacts back to CAS
      const statusRes = await fetch(`${url}/api/jobs/${created.job.id}`);
      const statusJson = (await statusRes.json()) as {
        job: { status: string; completedTasks: number };
        tasks: Array<{
          key: string;
          status: string;
          result?: { uploadedArtifacts?: Array<{ name: string; sha256: string; url: string }> };
        }>;
      };
      expect(statusJson.job.status).toBe('completed');
      expect(statusJson.job.completedTasks).toBe(2);

      for (const task of statusJson.tasks) {
        expect(task.status).toBe('completed');
        const uploaded = task.result?.uploadedArtifacts ?? [];
        const art = uploaded.find((a) => a.name === `${task.key}.txt`);
        expect(art).toBeDefined();
        const dlRes = await fetch(`${url}${art!.url}`);
        expect(dlRes.status).toBe(200);
        expect(dlRes.headers.get('cdn-cache-control')).toBe('no-store');
        expect(dlRes.headers.get('cloudflare-cdn-cache-control')).toBe('no-store');
        expect(dlRes.headers.get('x-robots-tag')).toBe('noindex, noai, noimageai');
        expect(await dlRes.text()).toBe(`${task.key}:hello-ephemeral-world`);
      }

      // Ephemeral directory must have been wiped on exit
      expect(fs.existsSync(path.join(tmpDir, 'fake_shm', `tabgrid_${created.job.id}`))).toBe(false);
    } finally {
      await coord.stop();
      store.close();
    }
  });

  it('fails closed in tabgrid_cloud_runner.py when /proc/mounts does not prove tmpfs/ramfs', () => {
    const runnerPath = path.resolve(
      import.meta.dirname,
      '../src/cloud/tabgrid_cloud_runner.py'
    );
    const probe = spawnSync(
      'python',
      [
        '-c',
        [
          'import importlib.util, pathlib, tempfile',
          `spec = importlib.util.spec_from_file_location("tg_runner", r"${runnerPath}")`,
          'mod = importlib.util.module_from_spec(spec)',
          'spec.loader.exec_module(mod)',
          'with tempfile.TemporaryDirectory() as d:',
          '    p = pathlib.Path(d) / "mounts"',
          '    p.write_text("/dev/sda1 / ext4 rw 0 0\\n/dev/sdb1 /dev/shm ext4 rw 0 0\\n", encoding="utf-8")',
          '    try:',
          '        mod.validate_ephemeral_ram_dir("/dev/shm", 1024, _proc_mounts_path=p)',
          '        raise SystemExit(2)',
          '    except RuntimeError:',
          '        print("FAIL_CLOSED_OK")'
        ].join('\n')
      ],
      { encoding: 'utf8', env: { ...process.env, CUDA_VISIBLE_DEVICES: '-1' } }
    );
    expect(probe.status).toBe(0);
    expect(probe.stdout).toContain('FAIL_CLOSED_OK');
  });
});
