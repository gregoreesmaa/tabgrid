import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type {
  TaskLiveLogsResponse,
  WorkerLiveTelemetrySnapshot
} from '@tabgrid/protocol';
import {
  GridStore,
  createCoordinatorServer,
  runCli,
  runTerminalWorker
} from '../src/index.js';

import {
  CommandExecutor,
  parseCommandMetricsLine,
  parseMacOsMemoryPressure as parseMacPressureDirect,
  parsePosixPsOutput as parsePosixDirect,
  parseWindowsProcessOutput as parseWinDirect
} from '../src/node_worker.js';

const tempDirs: string[] = [];
const cleanups: Array<() => Promise<void>> = [];

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tabgrid-live-tel-'));
  tempDirs.push(dir);
  return dir;
}

function createCapturedIo(): {
  io: {
    stdout(line: string): void;
    stderr(line: string): void;
    readStdin(): Promise<string>;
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
      readStdin: async () => ''
    },
    stdout,
    stderr
  };
}

afterEach(async () => {
  while (cleanups.length > 0) {
    const fn = cleanups.pop()!;
    await fn().catch(() => {});
  }
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe('Structured TABGRID_METRICS / TABGRID_PROGRESS & OS vitals parsers', () => {
  it('parses TABGRID_METRICS and TABGRID_PROGRESS JSON lines into goal + metrics', () => {
    const m1 = parseCommandMetricsLine(
      'TABGRID_METRICS {"step": 250, "totalSteps": 1000, "loss": 0.412, "lr": 0.0002, "stage": "sft_iter33", "message": "epoch 2"}'
    );
    expect(m1.progress).toBeCloseTo(0.25, 5);
    expect(m1.step).toBe(250);
    expect(m1.totalSteps).toBe(1000);
    expect(m1.stage).toBe('sft_iter33');
    expect(m1.message).toBe('epoch 2');
    expect(m1.metrics).toEqual({ step: 250, totalSteps: 1000, loss: 0.412, lr: 0.0002 });

    const p1 = parseCommandMetricsLine(
      'TABGRID_PROGRESS: {"progress": 0.65, "unitsDone": 65, "unitsTotal": 100, "unitLabel": "pages", "stage": "ocr_eval", "message": "northstar 65/100"}'
    );
    expect(p1.progress).toBeCloseTo(0.65, 5);
    expect(p1.unitsDone).toBe(65);
    expect(p1.unitsTotal).toBe(100);
    expect(p1.unitLabel).toBe('pages');
    expect(p1.stage).toBe('ocr_eval');
    expect(p1.message).toBe('northstar 65/100');
  });

  it('parses macOS memory_pressure, POSIX ps, and Windows PowerShell process vitals', () => {
    expect(
      parseMacPressureDirect('System-wide memory free percentage: 64%')
    ).toBe('normal (64% free)');
    expect(
      parseMacPressureDirect('System-wide memory free percentage: 22%')
    ).toBe('warn (22% free)');
    expect(
      parseMacPressureDirect('System-wide memory free percentage: 9%')
    ).toBe('critical (9% free)');

    expect(parsePosixDirect('  2097152  145.6\n')).toEqual({
      rssMb: 2048,
      cpuPct: 145.6
    });
    expect(parseWinDirect('{"rssMb": 1536.4, "cpuPct": 72.3}')).toEqual({
      rssMb: 1536.4,
      cpuPct: 72.3
    });
  });

  it('CommandExecutor live-updates goal.progress, goal.stage, goal.message, metrics, and log stream', async () => {
    const dir = makeTempDir();
    const scriptPath = path.join(dir, 'emit_metrics.mjs');
    fs.writeFileSync(
      scriptPath,
      [
        'console.log("TABGRID_PROGRESS {\\"progress\\": 0.25, \\"stage\\": \\"warmup\\", \\"message\\": \\"warming up\\"}");',
        'console.log("TABGRID_METRICS {\\"step\\": 50, \\"totalSteps\\": 100, \\"loss\\": 0.125, \\"lr\\": 0.0001, \\"stage\\": \\"train\\"}");',
        'console.error("stderr diagnostic line");'
      ].join('\n'),
      'utf8'
    );

    const progressUpdates: Array<{ progress: number; message?: string }> = [];
    const goalUpdates: Array<Record<string, unknown>> = [];
    const loggedLines: Array<{ stream: string; line: string }> = [];
    let liveProvider: (() => Record<string, unknown>) | null = null;

    const executor = new CommandExecutor({ enabled: true });
    const result = await executor.execute({
      task: {
        id: 't-cmd-1',
        jobId: 'j-cmd-1',
        key: 'train-0',
        executor: 'command',
        payload: { command: process.execPath, args: [scriptPath] },
        assets: [],
        status: 'leased',
        priority: 1,
        attempts: 1,
        maxAttempts: 1,
        timeoutMs: 10_000,
        progress: 0,
        createdAt: Date.now(),
        updatedAt: Date.now()
      },
      capabilities: {
        webgpu: false,
        shaderF16: false,
        maxBufferSize: 0,
        wasmSimd: true,
        cores: 8,
        memoryGb: 16,
        opfs: false,
        wakeLock: false,
        platform: 'windows',
        gpuVendor: 'nvidia',
        gpuRenderer: 'RTX 4080 SUPER',
        commandExec: true,
        tags: []
      },
      fetchAsset: async () => new ArrayBuffer(0),
      reportProgress: (progress, message) => {
        progressUpdates.push({ progress, message });
      },
      reportGoal: (goal) => {
        goalUpdates.push(goal as unknown as Record<string, unknown>);
      },
      appendLog: (stream, _level, line) => {
        loggedLines.push({ stream, line });
      },
      setLiveTaskProvider: (provider) => {
        if (provider) {
          liveProvider = provider as () => Record<string, unknown>;
        }
      },
      signal: new AbortController().signal
    });

    expect(result.exitCode).toBe(0);
    expect(result.lastMetrics).toMatchObject({ step: 50, totalSteps: 100, loss: 0.125, lr: 0.0001 });
    expect(goalUpdates.length).toBeGreaterThanOrEqual(2);
    expect(goalUpdates[0]).toMatchObject({
      progress: 0.25,
      stage: 'warmup',
      message: 'warming up'
    });
    expect(goalUpdates[goalUpdates.length - 1]).toMatchObject({
      progress: 0.5,
      unitsDone: 50,
      unitsTotal: 100,
      stage: 'train',
      metrics: { step: 50, totalSteps: 100, loss: 0.125, lr: 0.0001 }
    });
    expect(loggedLines.some((l) => l.stream === 'stdout' && l.line.includes('TABGRID_METRICS'))).toBe(true);
    expect(loggedLines.some((l) => l.stream === 'stderr' && l.line.includes('stderr diagnostic line'))).toBe(true);
    expect(liveProvider).not.toBeNull();
  });
});

describe('Coordinator on-demand telemetry & live logs pull API + CLI commands', () => {
  it('pulls live worker vitals/logs and live task logs over SSE+HTTP, falls back to stored logs on completion, and runs cli logs / status --logs', async () => {
    const dir = makeTempDir();
    const store = new GridStore(path.join(dir, 'tabgrid.db'));
    const server = createCoordinatorServer({
      store,
      reaperIntervalMs: 500,
      telemetryPullTimeoutMs: 3_000
    });
    const baseUrl = await server.start(0, '127.0.0.1');
    cleanups.push(async () => {
      await server.stop();
      store.close();
    });

    // Gate file so the child training process stays leased while we inspect live logs!
    const gateFile = path.join(dir, 'release.flag');
    const readyFile = path.join(dir, 'ready.flag');
    const scriptPath = path.join(dir, 'long_train.mjs');
    fs.writeFileSync(
      scriptPath,
      [
        'import fs from "node:fs";',
        `const gate = ${JSON.stringify(gateFile)};`,
        `const ready = ${JSON.stringify(readyFile)};`,
        'console.log("TABGRID_METRICS {\\"step\\": 12, \\"totalSteps\\": 40, \\"loss\\": 0.25, \\"stage\\": \\"sft_live\\", \\"message\\": \\"training live\\"}");',
        'console.error("tqdm: 30% [====>     ]");',
        'fs.writeFileSync(ready, "1");',
        'const check = setInterval(() => {',
        '  if (fs.existsSync(gate)) {',
        '    clearInterval(check);',
        '    console.log("TABGRID_METRICS {\\"step\\": 40, \\"totalSteps\\": 40, \\"loss\\": 0.05, \\"stage\\": \\"done\\", \\"message\\": \\"finished\\"}");',
        '    process.exit(0);',
        '  }',
        '}, 30);'
      ].join('\n'),
      'utf8'
    );

    const workerAbort = new AbortController();
    const workerLogs: string[] = [];
    const workerPromise = runTerminalWorker({
      url: baseUrl,
      name: 'cuda-pull-node',
      concurrency: 1,
      runBenchmark: false,
      allowTrustedCommands: true,
      signal: workerAbort.signal,
      stdout: (line) => workerLogs.push(line),
      probeNvidiaGpu: async () => ({
        name: 'NVIDIA GeForce RTX 4080 SUPER',
        vramMb: 16384,
        vramUsedMb: 9200,
        gpuUtilPct: 91,
        driverVersion: '560.94'
      }),
      probeChildProcessVitals: async (pid, command) => ({
        pid,
        command,
        rssMb: 1280,
        cpuPct: 88.5
      }),
      heartbeatIntervalMs: 300,
      busyHeartbeatMs: 300,
      pollMinBackoffMs: 50,
      pollMaxBackoffMs: 150
    });

    cleanups.push(async () => {
      fs.writeFileSync(gateFile, '1');
      workerAbort.abort();
      await workerPromise.catch(() => {});
    });

    // Wait for worker registration + SSE connection.
    let workerId = '';
    for (let i = 0; i < 60; i += 1) {
      const list = store.listWorkers();
      if (list.length > 0 && server.broker.clientCount > 0) {
        workerId = list[0]!.id;
        break;
      }
      await new Promise((r) => setTimeout(r, 50));
    }
    expect(workerId).not.toBe('');

    // Enqueue command job.
    const createRes = await fetch(`${baseUrl}/api/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: 'live-train-test',
        tasks: [
          {
            executor: 'command',
            payload: { command: process.execPath, args: [scriptPath] },
            requirements: { requireCommand: true }
          }
        ]
      })
    });
    expect(createRes.status).toBe(201);
    const created = (await createRes.json()) as {
      job: { id: string };
      tasks: Array<{ id: string }>;
    };
    const jobId = created.job.id;
    const taskId = created.tasks[0]!.id;

    // Wait for child script to emit initial metrics and reach ready state while still leased.
    for (let i = 0; i < 100; i += 1) {
      if (fs.existsSync(readyFile) && store.getTask(taskId)?.status === 'leased') {
        break;
      }
      await new Promise((r) => setTimeout(r, 40));
    }
    expect(fs.existsSync(readyFile)).toBe(true);
    expect(store.getTask(taskId)?.status).toBe('leased');

    // 1) Pull live worker telemetry on demand.
    const workerLiveRes = await fetch(
      `${baseUrl}/api/workers/${encodeURIComponent(workerId)}/telemetry/live`
    );
    expect(workerLiveRes.status).toBe(200);
    const workerLive = (await workerLiveRes.json()) as WorkerLiveTelemetrySnapshot;
    expect(workerLive.workerId).toBe(workerId);
    expect(workerLive.activeTaskId).toBe(taskId);
    expect(workerLive.vitals.gpu).toMatchObject({
      backend: 'cuda',
      name: 'NVIDIA GeForce RTX 4080 SUPER',
      gpuUtilPct: 91,
      vramUsedMb: 9200,
      vramTotalMb: 16384
    });
    expect(workerLive.vitals.childProcess?.rssMb).toBe(1280);
    expect(workerLive.stdoutTail).toContain('sft_live');
    expect(workerLive.stderrTail).toContain('tqdm: 30%');
    expect(workerLive.goal?.stage).toBe('sft_live');
    expect(workerLive.goal?.progress).toBeCloseTo(0.3, 4);
    expect(workerLive.metrics?.loss).toBe(0.25);

    // 2) Pull live task logs on demand via GET /api/tasks/:id/logs/live.
    const taskLiveRes = await fetch(
      `${baseUrl}/api/tasks/${encodeURIComponent(taskId)}/logs/live`
    );
    expect(taskLiveRes.status).toBe(200);
    const taskLive = (await taskLiveRes.json()) as TaskLiveLogsResponse;
    expect(taskLive.live).toBe(true);
    expect(taskLive.status).toBe('leased');
    expect(taskLive.stdoutTail).toContain('TABGRID_METRICS');
    expect(taskLive.stderrTail).toContain('tqdm: 30%');
    expect(taskLive.metrics?.loss).toBe(0.25);
    expect(taskLive.vitals?.gpu?.gpuUtilPct).toBe(91);

    // 3) Test CLI `logs <jobId>` and `status <jobId> --logs` while task is leased!
    const logsCli = createCapturedIo();
    const logsCode = await runCli(['logs', jobId, '--url', baseUrl], logsCli.io);
    expect(logsCode).toBe(0);
    expect(logsCli.stdout.join('\n')).toContain('(live)');
    expect(logsCli.stdout.join('\n')).toContain('tqdm: 30%');

    const statusCli = createCapturedIo();
    const statusCode = await runCli(
      ['status', jobId, '--logs', '--url', baseUrl, '--json'],
      statusCli.io
    );
    expect(statusCode).toBe(0);
    const parsedStatus = JSON.parse(statusCli.stdout.join('')) as {
      liveLogs: Record<string, TaskLiveLogsResponse>;
    };
    expect(parsedStatus.liveLogs[taskId]?.live).toBe(true);
    expect(parsedStatus.liveLogs[taskId]?.stdoutTail).toContain('sft_live');

    // Release child task to finish and verify completed task fallback on /api/tasks/:id/logs/live!
    fs.writeFileSync(gateFile, '1');
    for (let i = 0; i < 100; i += 1) {
      if (store.getTask(taskId)?.status === 'completed') {
        break;
      }
      await new Promise((r) => setTimeout(r, 40));
    }
    expect(store.getTask(taskId)?.status).toBe('completed');

    const doneLogsRes = await fetch(
      `${baseUrl}/api/tasks/${encodeURIComponent(taskId)}/logs/live`
    );
    expect(doneLogsRes.status).toBe(200);
    const doneLogs = (await doneLogsRes.json()) as TaskLiveLogsResponse;
    expect(doneLogs.live).toBe(false);
    expect(doneLogs.status).toBe('completed');
    expect(doneLogs.stdoutTail).toContain('"step": 40');
    expect(doneLogs.metrics?.loss).toBe(0.05);

    const cliLogsDone = createCapturedIo();
    expect(await runCli(['logs', taskId, '--url', baseUrl], cliLogsDone.io)).toBe(0);
    expect(cliLogsDone.stdout.join('\n')).toContain('(stored)');
    expect(cliLogsDone.stdout.join('\n')).toContain('"step": 40');
  });

  it('returns 404 for unknown worker/task, 409 for offline worker, and 504 on pull timeout', async () => {
    const dir = makeTempDir();
    const store = new GridStore(path.join(dir, 'tabgrid.db'));
    const server = createCoordinatorServer({
      store,
      telemetryPullTimeoutMs: 150
    });
    const baseUrl = await server.start(0, '127.0.0.1');
    cleanups.push(async () => {
      await server.stop();
      store.close();
    });

    const missingWorker = await fetch(`${baseUrl}/api/workers/no-such-worker/telemetry/live`);
    expect(missingWorker.status).toBe(404);

    const missingTask = await fetch(`${baseUrl}/api/tasks/no-such-task/logs/live`);
    expect(missingTask.status).toBe(404);

    const registered = store.registerWorker({
      id: 'wrk-timeout-1',
      name: 'Silent-Worker',
      capabilities: {
        webgpu: false,
        shaderF16: false,
        maxBufferSize: 0,
        wasmSimd: true,
        cores: 4,
        memoryGb: 8,
        opfs: false,
        wakeLock: false,
        platform: 'linux',
        gpuVendor: '',
        gpuRenderer: '',
        tags: []
      }
    });

    const timeoutRes = await fetch(
      `${baseUrl}/api/workers/${encodeURIComponent(registered.id)}/telemetry/live`
    );
    expect(timeoutRes.status).toBe(504);

    store.setWorkerOffline(registered.id);
    const offlineRes = await fetch(
      `${baseUrl}/api/workers/${encodeURIComponent(registered.id)}/telemetry/live`
    );
    expect(offlineRes.status).toBe(409);
  });
});
