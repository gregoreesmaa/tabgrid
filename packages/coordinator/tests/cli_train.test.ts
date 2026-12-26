import http from 'node:http';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  TABGRID_RESTART_EXIT_CODE,
  validateJobSpec,
  type JobRecord,
  type JobSpec,
  type TaskRecord
} from '@tabgrid/protocol';

const mockRunTerminalWorker = vi.fn();

vi.mock('../src/node_worker.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/node_worker.js')>();
  return {
    ...actual,
    runTerminalWorker: (...args: unknown[]) => mockRunTerminalWorker(...args)
  };
});

import {
  buildTrainJobSpec,
  parseCliArgs,
  runCli,
  splitCommandLine
} from '../src/cli.js';

interface EphemeralCoordinator {
  url: string;
  jobs: Map<string, { job: JobRecord; tasks: TaskRecord[] }>;
  setTaskOutcome(
    jobId: string,
    opts: {
      status: 'completed' | 'failed';
      result?: unknown;
      error?: string;
    }
  ): void;
  close(): Promise<void>;
}

const activeCoordinators: EphemeralCoordinator[] = [];

async function createEphemeralCoordinator(): Promise<EphemeralCoordinator> {
  const jobs = new Map<string, { job: JobRecord; tasks: TaskRecord[] }>();
  let jobCounter = 0;
  let taskCounter = 0;

  const server = http.createServer(async (req, res) => {
    const method = req.method ?? 'GET';
    const reqUrl = new URL(req.url ?? '/', 'http://127.0.0.1');

    if (reqUrl.pathname === '/api/jobs' && method === 'POST') {
      const chunks: Buffer[] = [];
      for await (const chunk of req) {
        chunks.push(typeof chunk === 'string' ? Buffer.from(chunk) : chunk);
      }
      const raw = Buffer.concat(chunks).toString('utf8');
      const body = JSON.parse(raw) as JobSpec;
      const validated = validateJobSpec(body);
      if (!validated.ok) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: validated.error }));
        return;
      }

      const now = Date.now();
      const jobId = validated.value.id ?? `job-${++jobCounter}`;
      const tasks: TaskRecord[] = validated.value.tasks.map((specTask, idx) => ({
        id: specTask.id ?? `task-${++taskCounter}`,
        jobId,
        key: specTask.key ?? `task-${idx}`,
        executor: specTask.executor,
        ...(specTask.entrypoint !== undefined ? { entrypoint: specTask.entrypoint } : {}),
        payload: specTask.payload,
        assets: specTask.assets ?? validated.value.defaultAssets ?? [],
        ...(specTask.requirements !== undefined ||
        validated.value.defaultRequirements !== undefined
          ? {
              requirements: {
                ...validated.value.defaultRequirements,
                ...specTask.requirements
              }
            }
          : {}),
        status: 'pending',
        priority: specTask.priority ?? validated.value.priority ?? 0,
        attempts: 0,
        maxAttempts: specTask.maxAttempts ?? 3,
        timeoutMs: specTask.timeoutMs ?? 300_000,
        progress: 0,
        createdAt: now,
        updatedAt: now
      }));

      const job: JobRecord = {
        id: jobId,
        name: validated.value.name,
        ...(validated.value.description !== undefined
          ? { description: validated.value.description }
          : {}),
        ...(validated.value.metadata !== undefined
          ? { metadata: validated.value.metadata }
          : {}),
        status: 'pending',
        priority: validated.value.priority ?? 0,
        totalTasks: tasks.length,
        pendingTasks: tasks.length,
        leasedTasks: 0,
        completedTasks: 0,
        failedTasks: 0,
        cancelledTasks: 0,
        createdAt: now,
        updatedAt: now
      };

      jobs.set(jobId, { job, tasks });
      res.writeHead(201, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ job, tasks }));
      return;
    }

    const jobMatch = /^\/api\/jobs\/([^/]+)$/.exec(reqUrl.pathname);
    if (jobMatch && method === 'GET') {
      const jobId = decodeURIComponent(jobMatch[1]!);
      const entry = jobs.get(jobId);
      if (!entry) {
        res.writeHead(404, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: `Job "${jobId}" not found` }));
        return;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(entry));
      return;
    }

    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: 'Not found' }));
  });

  await new Promise<void>((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve());
  });
  const addr = server.address();
  if (!addr || typeof addr === 'string') {
    server.close();
    throw new Error('Expected numeric server address');
  }

  const coordinator: EphemeralCoordinator = {
    url: `http://127.0.0.1:${addr.port}`,
    jobs,
    setTaskOutcome(jobId, opts) {
      const entry = jobs.get(jobId);
      if (!entry) {
        throw new Error(`Missing job ${jobId}`);
      }
      const now = Date.now();
      const task = entry.tasks[0]!;
      task.status = opts.status;
      task.progress = 1;
      task.finishedAt = now;
      task.updatedAt = now;
      if (opts.result !== undefined) {
        task.result = opts.result;
      }
      if (opts.error !== undefined) {
        task.error = opts.error;
      }
      entry.job.status = opts.status;
      entry.job.pendingTasks = 0;
      entry.job.leasedTasks = 0;
      entry.job.completedTasks = opts.status === 'completed' ? 1 : 0;
      entry.job.failedTasks = opts.status === 'failed' ? 1 : 0;
      entry.job.finishedAt = now;
      entry.job.updatedAt = now;
    },
    close() {
      return new Promise<void>((resolve, reject) => {
        server.close((err) => {
          if (err) reject(err);
          else resolve();
        });
      });
    }
  };
  activeCoordinators.push(coordinator);
  return coordinator;
}

function createCapturedIo(
  env: NodeJS.ProcessEnv = {}
): {
  io: {
    stdout(line: string): void;
    stderr(line: string): void;
    readStdin(): Promise<string>;
    env: NodeJS.ProcessEnv;
  };
  stdout: string[];
  stderr: string[];
} {
  const stdout: string[] = [];
  const stderr: string[] = [];
  return {
    io: {
      stdout: (line) => stdout.push(line),
      stderr: (line) => stderr.push(line),
      readStdin: async () => '',
      env
    },
    stdout,
    stderr
  };
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

afterEach(async () => {
  mockRunTerminalWorker.mockReset();
  while (activeCoordinators.length > 0) {
    await activeCoordinators.pop()!.close();
  }
});

describe('splitCommandLine and buildTrainJobSpec', () => {
  it('splits command lines with double quotes, single quotes, escapes, and Windows paths', () => {
    expect(splitCommandLine('python train.py --epochs 10')).toEqual([
      'python',
      'train.py',
      '--epochs',
      '10'
    ]);
    expect(
      splitCommandLine('python -c "import os; print(\\"hi\\")" --tag=\'v1 test\'')
    ).toEqual(['python', '-c', 'import os; print("hi")', '--tag=v1 test']);
    expect(
      splitCommandLine('"C:\\Program Files\\Python\\python.exe" "D:\\my data\\train.py" --msg ""')
    ).toEqual([
      'C:\\Program Files\\Python\\python.exe',
      'D:\\my data\\train.py',
      '--msg',
      ''
    ]);
    expect(() => splitCommandLine('python "unterminated')).toThrow(/unterminated quote/i);
  });

  it('builds a command JobSpec splitting --cmd when --args is omitted and using --args when given', () => {
    const parsedFromCmd = parseCliArgs([
      'train',
      '--cmd',
      'uv run python "train script.py" --epochs 5',
      '--gpu',
      '--tags',
      'cuda,mlx',
      '--cwd',
      '/workspace/proj',
      '--timeout',
      '90'
    ]);
    const builtFromCmd = buildTrainJobSpec(parsedFromCmd.flags);
    expect(builtFromCmd.spec.name).toBe('train:uv');
    expect(builtFromCmd.spec.tasks).toHaveLength(1);
    expect(builtFromCmd.spec.tasks[0]).toMatchObject({
      executor: 'command',
      payload: {
        command: 'uv',
        args: ['run', 'python', 'train script.py', '--epochs', '5'],
        cwd: '/workspace/proj',
        timeoutMs: 90_000
      },
      requirements: {
        requireCommand: true,
        requireNativeGpu: true,
        tags: ['cuda', 'mlx']
      }
    });

    const parsedWithArgs = parseCliArgs([
      'train',
      '--cmd',
      'C:\\Program Files\\Python\\python.exe',
      '--args',
      'train.py --label "two words"',
      '--name',
      'custom-job'
    ]);
    const builtWithArgs = buildTrainJobSpec(parsedWithArgs.flags);
    expect(builtWithArgs.spec.name).toBe('custom-job');
    expect(builtWithArgs.spec.tasks[0]).toMatchObject({
      executor: 'command',
      payload: {
        command: 'C:\\Program Files\\Python\\python.exe',
        args: ['train.py', '--label', 'two words']
      },
      requirements: {
        requireCommand: true,
        requireNativeGpu: false
      }
    });
  });
});

describe('tabgrid train CLI validation, help, and coordinator execution', () => {
  it('validates flags for train (missing --cmd, empty --cmd, unknown flag, bad --timeout)', async () => {
    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['train'], io);
      expect(code).toBe(1);
      expect(stdout).toHaveLength(0);
      expect(stderr[0]).toContain('--cmd');
    }

    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['train', '--cmd', '   ', '--json'], io);
      expect(code).toBe(1);
      expect(stderr).toHaveLength(0);
      const parsed = JSON.parse(stdout[0]!) as { ok: boolean; error: string };
      expect(parsed.ok).toBe(false);
      expect(parsed.error).toContain('--cmd');
    }

    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['train', '--cmd', 'python', '--bogus', '1'], io);
      expect(code).toBe(1);
      expect(stdout).toHaveLength(0);
      expect(stderr[0]).toContain('--bogus');
      expect(stderr[0]).toContain('train');
    }

    {
      const { io, stderr } = createCapturedIo();
      const code = await runCli(['train', '--cmd', 'python', '--timeout', '0'], io);
      expect(code).toBe(1);
      expect(stderr[0]).toContain('--timeout');
    }
  });

  it('lists train in --help --json and documents train and join command flags in --help', async () => {
    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['--help', '--json'], io);
      expect(code).toBe(0);
      expect(stderr).toHaveLength(0);
      const parsed = JSON.parse(stdout[0]!) as { commands: string[] };
      expect(parsed.commands).toContain('train');
    }

    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['--help'], io);
      expect(code).toBe(0);
      expect(stderr).toHaveLength(0);
      const helpText = stdout.join('\n');
      expect(helpText).toContain('train');
      expect(helpText).toContain('--allow-trusted-commands');
      expect(helpText).toContain('--allow-cmd');
    }
  });

  it('enqueues a command job against an ephemeral coordinator with requireCommand, requireNativeGpu, and tags', async () => {
    const coord = await createEphemeralCoordinator();
    const { io, stdout, stderr } = createCapturedIo();

    const code = await runCli(
      [
        'train',
        '--cmd',
        'python train.py --lr 1e-4 --note "hello world"',
        '--cwd',
        '/tmp/work',
        '--tags',
        'cuda,mlx',
        '--gpu',
        '--timeout',
        '45',
        '--name',
        'demo-train-1',
        '--url',
        coord.url,
        '--json'
      ],
      io
    );

    expect(stderr).toEqual([]);
    expect(code).toBe(0);
    const created = JSON.parse(stdout[0]!) as { job: JobRecord; tasks: TaskRecord[] };
    expect(created.job.name).toBe('demo-train-1');
    expect(created.tasks).toHaveLength(1);

    const task = created.tasks[0]!;
    expect(task.executor).toBe('command');
    expect(task.requirements).toEqual({
      requireCommand: true,
      requireNativeGpu: true,
      tags: ['cuda', 'mlx']
    });
    expect(task.payload).toEqual({
      command: 'python',
      args: ['train.py', '--lr', '1e-4', '--note', 'hello world'],
      cwd: '/tmp/work',
      timeoutMs: 45_000
    });

    expect(coord.jobs.get(created.job.id)?.job.name).toBe('demo-train-1');
  });

  it('waits for completion with --wait, prints exitCode/lastMetrics/stdoutTail/stderrTail, and propagates exit status', async () => {
    const coord = await createEphemeralCoordinator();

    // 1. Remote exitCode === 0 -> returns 0 and prints metrics & tails.
    {
      const { io, stdout, stderr } = createCapturedIo();
      const cliPromise = runCli(
        [
          'train',
          '--cmd',
          'python train.py --epochs 3',
          '--tags',
          'cuda',
          '--gpu',
          '--wait',
          '--poll',
          '20',
          '--timeout',
          '5',
          '--url',
          coord.url
        ],
        io
      );

      let jobId: string | undefined;
      for (let i = 0; i < 40; i++) {
        jobId = Array.from(coord.jobs.keys())[0];
        if (jobId) break;
        await sleep(15);
      }
      expect(jobId).toBeDefined();
      coord.setTaskOutcome(jobId!, {
        status: 'completed',
        result: {
          exitCode: 0,
          lastMetrics: { loss: 0.042, epoch: 3 },
          stdoutTail: 'epoch=3 loss=0.042\ndone',
          stderrTail: 'warn: minor'
        }
      });

      const code = await cliPromise;
      expect(code).toBe(0);
      expect(stderr).toHaveLength(0);
      const output = stdout.join('\n');
      expect(output).toContain('exitCode=0');
      expect(output).toContain('lastMetrics');
      expect(output).toContain('0.042');
      expect(output).toContain('stdoutTail');
      expect(output).toContain('epoch=3 loss=0.042');
      expect(output).toContain('stderrTail');
      expect(output).toContain('warn: minor');
    }

    // 2. Non-zero remote exitCode -> returns non-zero and prints metrics & tails.
    {
      const { io, stdout } = createCapturedIo();
      const cliPromise = runCli(
        [
          'train',
          '--cmd',
          'python fail.py',
          '--wait',
          '--poll',
          '20',
          '--timeout',
          '5',
          '--url',
          coord.url,
          '--json'
        ],
        io
      );

      let secondJobId: string | undefined;
      for (let i = 0; i < 40; i++) {
        const keys = Array.from(coord.jobs.keys());
        if (keys.length >= 2) {
          secondJobId = keys[1];
          break;
        }
        await sleep(15);
      }
      expect(secondJobId).toBeDefined();
      coord.setTaskOutcome(secondJobId!, {
        status: 'failed',
        error: 'Command exited with code 2',
        result: {
          exitCode: 2,
          lastMetrics: { step: 5 },
          stdoutTail: 'partial output',
          stderrTail: 'RuntimeError: CUDA out of memory'
        }
      });

      const code = await cliPromise;
      expect(code).toBe(2);
      const payload = JSON.parse(stdout[0]!) as {
        exitCode: number;
        lastMetrics: { step: number };
        stdoutTail: string;
        stderrTail: string;
      };
      expect(payload.exitCode).toBe(2);
      expect(payload.lastMetrics).toEqual({ step: 5 });
      expect(payload.stdoutTail).toBe('partial output');
      expect(payload.stderrTail).toBe('RuntimeError: CUDA out of memory');
    }
  });
});

describe('tabgrid join trusted command options and restart exit code 75', () => {
  it('passes allowTrustedCommands and allowedCommandPrefixes from flags and env, and propagates exitCode 75', async () => {
    mockRunTerminalWorker.mockResolvedValueOnce({ exitCode: TABGRID_RESTART_EXIT_CODE });

    const { io, stderr } = createCapturedIo();
    const code = await runCli(
      [
        'join',
        '--url',
        'http://127.0.0.1:8765',
        '--allow-trusted-commands',
        '--allow-cmd',
        'python,uv,cargo'
      ],
      io
    );

    expect(stderr).toHaveLength(0);
    expect(code).toBe(75);
    expect(mockRunTerminalWorker).toHaveBeenCalledTimes(1);
    expect(mockRunTerminalWorker.mock.calls[0]![0]).toMatchObject({
      allowTrustedCommands: true,
      allowedCommandPrefixes: ['python', 'uv', 'cargo']
    });

    // Reads TABGRID_ALLOW_TRUSTED_COMMANDS=1 from env when flag is omitted.
    mockRunTerminalWorker.mockResolvedValueOnce(undefined);
    const envCapture = createCapturedIo({ TABGRID_ALLOW_TRUSTED_COMMANDS: '1' });
    const envCode = await runCli(['join', '--url', 'http://127.0.0.1:8765'], envCapture.io);
    expect(envCode).toBe(0);
    expect(mockRunTerminalWorker.mock.calls[1]![0]).toMatchObject({
      allowTrustedCommands: true
    });
  });
});
