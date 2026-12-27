import { mkdtemp, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, describe, expect, it } from 'vitest';
import { GridClient, type ExecutorContext } from '@tabgrid/engine';
import {
  TABGRID_RESTART_EXIT_CODE,
  validateCapabilities,
  type JobRecord,
  type TaskRecord
} from '@tabgrid/protocol';
import {
  formatDiagnosticsTable,
  formatHistoryTable,
  formatMetricsReport,
  formatNodesTable,
  parseCliArgs,
  parseDurationSince,
  runCli,
  type MetricsPayload
} from '../src/cli.js';
import {
  benchmarkNodeMultiCoreCpuGflops,
  buildSanitizedCommandEnv,
  CommandExecutor,
  detectOnnxExecutionProviders,
  estimateNativeGpuGflops,
  formatCapabilityBanner,
  isCudaBenchmarkSafe,
  OnnxRuntimeNodeExecutor,
  parseDarwinBattery,
  parseLinuxBattery,
  parseNvidiaSmiOutput,
  probeNodeCapabilities,
  probeNodeCapabilitiesAsync,
  readHostBattery,
  reportCliDiagnostic,
  resetHostBatteryCache,
  resolvePersistentWorkerId,
  runTerminalWorker,
  sanitizeWorkerIdFileName,
  terminateProcessTree,
  type OnnxRuntimeNodeModule
} from '../src/node_worker.js';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore, type DiagnosticEventRecord } from '../src/store.js';

interface TestHarness {
  store: GridStore;
  server: CoordinatorServer;
  url: string;
  cleanup(): Promise<void>;
}

const activeHarnesses: TestHarness[] = [];

async function createHarness(): Promise<TestHarness> {
  const store = new GridStore(':memory:');
  const server = createCoordinatorServer({
    store,
    reaperIntervalMs: 0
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

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForJobTerminal(
  url: string,
  jobId: string,
  timeoutMs = 10_000
): Promise<{ job: JobRecord; tasks: TaskRecord[] }> {
  const deadline = Date.now() + timeoutMs;
  while (true) {
    const res = await fetch(`${url}/api/jobs/${encodeURIComponent(jobId)}`);
    expect(res.ok).toBe(true);
    const data = (await res.json()) as { job: JobRecord; tasks: TaskRecord[] };
    if (
      data.job.status === 'completed' ||
      data.job.status === 'failed' ||
      data.job.status === 'cancelled'
    ) {
      return data;
    }
    if (Date.now() >= deadline) {
      throw new Error(`Timed out waiting for job ${jobId} (status=${data.job.status})`);
    }
    await sleep(25);
  }
}

afterEach(async () => {
  while (activeHarnesses.length > 0) {
    await activeHarnesses.pop()!.cleanup();
  }
});

describe('probeNodeCapabilities', () => {
  it('probes real native Node OS resources with honest terminal flags', () => {
    const caps = probeNodeCapabilities({
      tags: ['rack-a', 'cpu', 'node-cli'],
      runBenchmark: true
    });

    const validated = validateCapabilities(caps);
    expect(validated.ok).toBe(true);

    expect(caps.cores).toBe(Math.max(1, os.cpus().length));
    const expectedMemGb = Math.round((os.totalmem() / 1024 ** 3) * 10) / 10;
    expect(caps.memoryGb).toBe(expectedMemGb);

    expect(typeof caps.diskQuotaBytes).toBe('number');
    expect(typeof caps.diskAvailableBytes).toBe('number');
    expect(caps.diskQuotaBytes!).toBeGreaterThanOrEqual(0);
    expect(caps.diskAvailableBytes!).toBeGreaterThanOrEqual(0);
    expect(caps.diskAvailableBytes!).toBeLessThanOrEqual(caps.diskQuotaBytes!);

    expect(typeof caps.wasmSimd).toBe('boolean');
    expect(caps.wasmSimd).toBe(true);
    expect(caps.cpuGflops).toBeGreaterThan(0);

    // Honest terminal capabilities: no browser GPU/NPU/OPFS/WakeLock.
    expect(caps.webgpu).toBe(false);
    expect(caps.shaderF16).toBe(false);
    expect(caps.maxBufferSize).toBe(0);
    expect(caps.npu).toBe(false);
    expect(caps.opfs).toBe(false);
    expect(caps.wakeLock).toBe(false);
    expect(caps.gpuGflops).toBe(0);

    const expectedPlatform =
      os.platform() === 'darwin'
        ? 'macos'
        : os.platform() === 'win32'
          ? 'windows'
          : os.platform();
    expect(caps.platform).toBe(expectedPlatform);

    // Tags include node-cli, arch, and deduplicated user tags.
    expect(caps.tags).toContain('node-cli');
    expect(caps.tags).toContain(os.arch());
    expect(caps.tags).toContain('rack-a');
    expect(caps.tags).toContain('cpu');
    expect(caps.tags.filter((t) => t.toLowerCase() === 'node-cli')).toHaveLength(1);
  });

  it('skips CPU benchmark when runBenchmark is false', () => {
    const caps = probeNodeCapabilities({ runBenchmark: false });
    expect(caps.cpuGflops).toBe(0);
    expect(validateCapabilities(caps).ok).toBe(true);
  });

  it('produces repeatable CPU GFLOPS (CV < 20%) across 3 consecutive probeNodeCapabilities calls', () => {
    const samples = [
      probeNodeCapabilities({ runBenchmark: true }).cpuGflops ?? 0,
      probeNodeCapabilities({ runBenchmark: true }).cpuGflops ?? 0,
      probeNodeCapabilities({ runBenchmark: true }).cpuGflops ?? 0
    ];
    for (const s of samples) {
      expect(s).toBeGreaterThan(0);
    }
    const mean = samples.reduce((acc, v) => acc + v, 0) / samples.length;
    const variance = samples.reduce((acc, v) => acc + (v - mean) ** 2, 0) / samples.length;
    const cv = Math.sqrt(variance) / mean;
    expect(cv).toBeLessThan(0.2);
  });
});

describe('runTerminalWorker', () => {
  it('connects to a live coordinator, completes a builtin-demo task, and drains cleanly on AbortSignal', async () => {
    const harness = await createHarness();
    const admin = new GridClient(harness.url);

    const created = await admin.createJob({
      name: 'terminal-worker-smoke',
      tasks: [
        {
          key: 'prime-demo',
          executor: 'builtin-demo',
          payload: { demo: 'prime-sieve', start: 2, end: 100 },
          requirements: { tags: ['node-cli'] }
        }
      ]
    });

    const controller = new AbortController();
    const lines: string[] = [];

    const workerPromise = runTerminalWorker({
      url: harness.url,
      workerId: 'term-worker-1',
      name: 'tower-linux',
      concurrency: 2,
      tags: ['rack-1'],
      runBenchmark: false,
      json: true,
      signal: controller.signal,
      pollMinBackoffMs: 20,
      pollMaxBackoffMs: 60,
      stdout: (line) => lines.push(line)
    });

    const finished = await waitForJobTerminal(harness.url, created.job.id);
    expect(finished.job.status).toBe('completed');
    expect(finished.tasks[0]!.workerId).toBe('term-worker-1');
    expect((finished.tasks[0]!.result as { count: number }).count).toBe(25);

    controller.abort();
    await workerPromise;

    const workerRecord = harness.store.getWorker('term-worker-1');
    expect(workerRecord?.status).toBe('offline');
    expect(workerRecord?.completedTasks).toBe(1);
    expect(workerRecord?.capabilities.webgpu).toBe(false);
    expect(workerRecord?.capabilities.tags).toContain('node-cli');
    expect(workerRecord?.capabilities.tags).toContain('rack-1');

    // Verify NDJSON events emitted cleanly.
    const events = lines.map((l) => JSON.parse(l) as { event: string; message?: string });
    expect(events[0]?.event).toBe('subscribed');
    expect(events.some((e) => e.event === 'activity' && e.message?.includes('Completed task'))).toBe(
      true
    );
    expect(events.some((e) => e.event === 'draining')).toBe(true);
    expect(events[events.length - 1]?.event).toBe('stopped');
  });

  it('emits human-readable capability banner and returns immediately if pre-aborted', async () => {
    const controller = new AbortController();
    controller.abort();
    const lines: string[] = [];
    await runTerminalWorker({
      url: 'http://127.0.0.1:1',
      signal: controller.signal,
      stdout: (l) => lines.push(l)
    });
    expect(lines).toHaveLength(0);

    const harness = await createHarness();
    const textLines: string[] = [];
    const liveController = new AbortController();
    const runPromise = runTerminalWorker({
      url: harness.url,
      workerId: 'term-text-1',
      name: 'steam-deck',
      runBenchmark: false,
      json: false,
      signal: liveController.signal,
      pollMinBackoffMs: 25,
      pollMaxBackoffMs: 50,
      stdout: (l) => textLines.push(l)
    });

    const deadline = Date.now() + 5_000;
    while (textLines.length === 0 || !textLines.some((l) => l.includes('steam-deck'))) {
      if (Date.now() >= deadline) {
        throw new Error('Timed out waiting for capability banner');
      }
      await sleep(20);
    }

    liveController.abort();
    await runPromise;

    const joined = textLines.join('\n');
    expect(joined).toContain('TabGrid Terminal Worker Subscribed');
    expect(joined).toContain('steam-deck');
    expect(joined).toContain('webgpu=false');
    expect(joined).toContain('stopped cleanly.');
  });
});

describe('parseDurationSince', () => {
  const fixedNow = Date.parse('2026-12-26T12:00:00.000Z');

  it('parses relative durations, epoch ms, and ISO dates', () => {
    expect(parseDurationSince('500ms', fixedNow)).toBe(fixedNow - 500);
    expect(parseDurationSince('30s', fixedNow)).toBe(fixedNow - 30_000);
    expect(parseDurationSince('30m', fixedNow)).toBe(fixedNow - 30 * 60_000);
    expect(parseDurationSince('1h', fixedNow)).toBe(fixedNow - 3_600_000);
    expect(parseDurationSince('1.5h', fixedNow)).toBe(fixedNow - 5_400_000);
    expect(parseDurationSince('24h', fixedNow)).toBe(fixedNow - 24 * 3_600_000);
    expect(parseDurationSince('7d', fixedNow)).toBe(fixedNow - 7 * 86_400_000);
    expect(parseDurationSince('2w', fixedNow)).toBe(fixedNow - 14 * 86_400_000);
    expect(parseDurationSince('1766750000000', fixedNow)).toBe(1766750000000);
    expect(parseDurationSince('0', fixedNow)).toBe(0);
    expect(parseDurationSince('2026-12-26T10:00:00Z', fixedNow)).toBe(
      Date.parse('2026-12-26T10:00:00Z')
    );
  });

  it('rejects empty or invalid values', () => {
    expect(() => parseDurationSince('', fixedNow)).toThrow();
    expect(() => parseDurationSince('abc', fixedNow)).toThrow();
    expect(() => parseDurationSince('-5h', fixedNow)).toThrow();
  });
});

describe('CLI join, metrics, and history commands', () => {
  const sampleMetrics: MetricsPayload = {
    summary: {
      completedTasks: 120,
      failedTasks: 3,
      avgDurationMs: 245.6,
      p95DurationMs: 680.2,
      totalComputeMs: 29_472,
      tasksPerMinute: 12.5,
      since: Date.parse('2026-12-26T11:00:00.000Z'),
      until: Date.parse('2026-12-26T12:00:00.000Z')
    },
    workers: [
      {
        workerId: 'wrk-1',
        workerName: 'mac-studio',
        completedTasks: 90,
        failedTasks: 1,
        sharePercent: 75,
        avgDurationMs: 180.4,
        p95DurationMs: 410.9,
        totalComputeMs: 16_236,
        tasksPerMinute: 9.2
      },
      {
        workerId: 'wrk-2',
        workerName: 'tower-linux',
        completedTasks: 30,
        failedTasks: 2,
        sharePercent: 25,
        avgDurationMs: 441.2,
        p95DurationMs: 920.5,
        totalComputeMs: 13_236,
        tasksPerMinute: 3.3
      }
    ],
    history: [
      {
        taskId: 'tsk-1',
        key: 'tile-0',
        executor: 'builtin-demo',
        workerId: 'wrk-1',
        workerName: 'mac-studio',
        status: 'completed',
        durationMs: 142.3,
        finishedAt: Date.parse('2026-12-26T11:59:10.000Z')
      },
      {
        taskId: 'tsk-2',
        key: 'tile-1',
        executor: 'js-module',
        workerId: 'wrk-2',
        workerName: 'tower-linux',
        status: 'failed',
        durationMs: 88.7,
        finishedAt: Date.parse('2026-12-26T11:58:05.000Z')
      }
    ]
  };

  it('parses --no-benchmark as a boolean flag for join/subscribe', () => {
    const parsed = parseCliArgs([
      'join',
      '--url',
      'http://127.0.0.1:8765',
      '--name',
      'deck',
      '--concurrency',
      '2',
      '--tag',
      'linux,cpu',
      '--no-benchmark',
      '--json'
    ]);
    expect(parsed.command).toBe('join');
    expect(parsed.flags['no-benchmark']).toBe(true);
    expect(parsed.flags.json).toBe(true);
    expect(parsed.flags.tag).toEqual(['linux', 'cpu']);
  });

  it('formats metrics summary and per-device leaderboard cleanly', () => {
    const report = formatMetricsReport(sampleMetrics);
    expect(report).toContain('Metrics Summary');
    expect(report).toContain('Completed: 120');
    expect(report).toContain('Failed: 3');
    expect(report).toContain('Device');
    expect(report).toContain('Share %');
    expect(report).toContain('Avg ms');
    expect(report).toContain('P95 ms');
    expect(report).toContain('Total Compute');
    expect(report).toContain('Tasks/min');
    expect(report).toContain('mac-studio');
    expect(report).toContain('75.0%');
    expect(report).toContain('tower-linux');
    expect(report).toContain('25.0%');

    const empty = formatMetricsReport({ workers: [] });
    expect(empty).toContain('No device metrics recorded.');
  });

  it('formats chronological execution history table cleanly', () => {
    const table = formatHistoryTable(sampleMetrics.history!);
    expect(table).toContain('Timestamp');
    expect(table).toContain('Device');
    expect(table).toContain('Executor');
    expect(table).toContain('Task');
    expect(table).toContain('Status');
    expect(table).toContain('Duration ms');
    expect(table).toContain('2026-12-26 11:59:10');
    expect(table).toContain('mac-studio');
    expect(table).toContain('tile-0');
    expect(table).toContain('142.3');
    expect(table).toContain('tower-linux');
    expect(table).toContain('failed');

    expect(formatHistoryTable([])).toBe('No task history found.');
  });

  it('dispatches tabgrid metrics and history requests with query params and supports --json', async () => {
    const requestedUrls: string[] = [];
    const mockFetch: typeof fetch = async (input) => {
      requestedUrls.push(String(input));
      return new Response(JSON.stringify(sampleMetrics), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    };

    const stdout: string[] = [];
    const stderr: string[] = [];
    const io = {
      stdout: (line: string) => stdout.push(line),
      stderr: (line: string) => stderr.push(line),
      readStdin: async () => '',
      fetchFn: mockFetch
    };

    const metricsCode = await runCli(
      ['metrics', '--url', 'http://coord:8765', '--since', '24h', '--worker', 'wrk-1', '--job', 'job-9', '--limit', '15'],
      io
    );
    expect(metricsCode).toBe(0);
    expect(stderr).toHaveLength(0);
    expect(stdout[0]).toContain('mac-studio');

    const mUrl = new URL(requestedUrls[0]!);
    expect(mUrl.pathname).toBe('/api/metrics');
    expect(mUrl.searchParams.get('workerId')).toBe('wrk-1');
    expect(mUrl.searchParams.get('jobId')).toBe('job-9');
    expect(mUrl.searchParams.get('limit')).toBe('15');
    const sinceVal = Number(mUrl.searchParams.get('since'));
    expect(Number.isFinite(sinceVal)).toBe(true);
    expect(Date.now() - sinceVal).toBeGreaterThan(23 * 3_600_000);

    stdout.length = 0;
    const metricsJsonCode = await runCli(
      ['metrics', '--url', 'http://coord:8765', '--json'],
      io
    );
    expect(metricsJsonCode).toBe(0);
    expect(JSON.parse(stdout[0]!)).toEqual(sampleMetrics);

    stdout.length = 0;
    const historyCode = await runCli(
      ['history', '--url', 'http://coord:8765', '--limit', '25', '--worker', 'wrk-2', '--since', '7d'],
      io
    );
    expect(historyCode).toBe(0);
    expect(stdout[0]).toContain('tile-0');
    expect(stdout[0]).toContain('tower-linux');
    const hUrl = new URL(requestedUrls[2]!);
    expect(hUrl.pathname).toBe('/api/metrics');
    expect(hUrl.searchParams.get('limit')).toBe('25');
    expect(hUrl.searchParams.get('workerId')).toBe('wrk-2');

    stdout.length = 0;
    const historyJsonCode = await runCli(
      ['history', '--url', 'http://coord:8765', '--json'],
      io
    );
    expect(historyJsonCode).toBe(0);
    expect(JSON.parse(stdout[0]!)).toEqual(sampleMetrics);
  });

  it('formats canonical MetricsSnapshot payloads with devices, recent, and shareOfWorkPct', async () => {
    const canonicalSnapshot = {
      generatedAt: Date.parse('2026-12-26T12:00:00.000Z'),
      since: Date.parse('2026-12-26T11:00:00.000Z'),
      until: Date.parse('2026-12-26T12:00:00.000Z'),
      summary: {
        totalExecutions: 10,
        completed: 9,
        failed: 1,
        expired: 0,
        successRate: 0.9,
        totalComputeMs: 2700,
        avgMs: 300,
        p50Ms: 250,
        p95Ms: 600,
        tasksPerMin: 6.5
      },
      devices: [
        {
          workerId: 'w-canon-1',
          workerName: 'Studio-M3',
          platform: 'macos',
          gpuRenderer: 'Apple M3 Max',
          completed: 9,
          failed: 1,
          expired: 0,
          successRate: 0.9,
          totalComputeMs: 2700,
          avgMs: 300,
          p50Ms: 250,
          p95Ms: 600,
          minMs: 100,
          maxMs: 650,
          tasksPerMin: 6.5,
          shareOfWorkPct: 100,
          firstSeenAt: Date.parse('2026-12-26T11:00:00.000Z'),
          lastActiveAt: Date.parse('2026-12-26T11:59:00.000Z')
        }
      ],
      executors: [],
      timeline: [],
      recent: [
        {
          id: 42,
          taskId: 't-canon-1',
          jobId: 'j-1',
          taskKey: 'mandelbrot-3x2',
          executor: 'builtin-demo',
          workerId: 'w-canon-1',
          workerName: 'Studio-M3',
          platform: 'macos',
          gpuRenderer: 'Apple M3 Max',
          status: 'completed',
          attempt: 1,
          startedAt: Date.parse('2026-12-26T11:58:59.000Z'),
          finishedAt: Date.parse('2026-12-26T11:59:00.000Z'),
          durationMs: 312.4
        }
      ]
    };

    const report = formatMetricsReport(canonicalSnapshot);
    expect(report).toContain('Completed: 9  Failed: 1');
    expect(report).toContain('Rate: 6.50 tasks/min');
    expect(report).toContain('Studio-M3');
    expect(report).toContain('100.0%');
    expect(report).toContain('300.0');
    expect(report).toContain('600.0');
    expect(report).toContain('2.7s');

    const history = formatHistoryTable(canonicalSnapshot.recent);
    expect(history).toContain('Studio-M3');
    expect(history).toContain('mandelbrot-3x2');
    expect(history).toContain('312.4');

    const mockFetch: typeof fetch = async () =>
      new Response(JSON.stringify(canonicalSnapshot), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    const stdout: string[] = [];
    const stderr: string[] = [];
    const code = await runCli(['history', '--url', 'http://coord:8765'], {
      stdout: (l) => stdout.push(l),
      stderr: (l) => stderr.push(l),
      readStdin: async () => '',
      fetchFn: mockFetch
    });
    expect(code).toBe(0);
    expect(stderr).toHaveLength(0);
    expect(stdout[0]).toContain('mandelbrot-3x2');
    expect(stdout[0]).toContain('Studio-M3');
  });

  it('rejects invalid concurrency in join command', async () => {
    const stdout: string[] = [];
    const stderr: string[] = [];
    const code = await runCli(['join', '--concurrency', '0'], {
      stdout: (l) => stdout.push(l),
      stderr: (l) => stderr.push(l),
      readStdin: async () => ''
    });
    expect(code).toBe(1);
    expect(stderr[0]).toContain('--concurrency');
  });
});

describe('Unified diagnostics backend, CLI errors, and terminal worker reporting', () => {
  it('stores, filters, clamps limit, and ring-trims diagnostic events at 2000 rows', () => {
    const store = new GridStore(':memory:');
    try {
      const baseTs = Date.parse('2026-12-26T12:00:00.000Z');
      const e1 = store.recordDiagnostic({
        timestamp: baseTs,
        source: 'ui',
        level: 'error',
        category: 'render_crash',
        message: 'Component blew up',
        stack: 'Error: boom\n  at render',
        workerId: 'wrk-ui-1',
        taskId: 'tsk-1',
        jobId: 'job-1',
        context: { view: 'overview' }
      });
      expect(e1.id).toBeGreaterThan(0);
      expect(e1.context).toEqual({ view: 'overview' });
      expect(e1.stack).toContain('Error: boom');

      store.recordDiagnostic({
        timestamp: baseTs + 1000,
        source: 'cli',
        level: 'warn',
        category: 'connection_lost',
        message: 'Lost connection',
        workerId: 'wrk-cli-1'
      });

      expect(store.listDiagnostics({ source: 'ui' })).toHaveLength(1);
      expect(store.listDiagnostics({ level: 'warn' })[0]?.workerId).toBe('wrk-cli-1');
      expect(store.listDiagnostics({ workerId: 'wrk-ui-1' })[0]?.category).toBe('render_crash');
      expect(store.listDiagnostics({ since: baseTs + 500 })).toHaveLength(1);
      expect(store.listDiagnostics({ limit: 0 })).toEqual([]);
      expect(store.listDiagnostics({ limit: -5 })).toEqual([]);

      // Insert 2010 more rows to verify ring-trimming keeps at most 2000 newest events.
      for (let i = 0; i < 2010; i++) {
        store.recordDiagnostic({
          timestamp: baseTs + 2000 + i,
          source: 'engine',
          level: 'info',
          category: 'bulk',
          message: `msg-${i}`
        });
      }

      const maxPage = store.listDiagnostics({ limit: 999 });
      expect(maxPage).toHaveLength(500);
      expect(maxPage[0]?.message).toBe('msg-2009');

      // Verify total rows trimmed to 2000 by querying far-back rows.
      const oldestUi = store.listDiagnostics({ source: 'ui' });
      expect(oldestUi).toHaveLength(0);
      const oldestCli = store.listDiagnostics({ source: 'cli' });
      expect(oldestCli).toHaveLength(0);
    } finally {
      store.close();
    }
  });

  it('serves POST /api/diagnostics, GET /api/diagnostics with filters, and auto-logs 5xx errors', async () => {
    const harness = await createHarness();

    // Validation errors -> 400
    const badSource = await fetch(`${harness.url}/api/diagnostics`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source: 'unknown',
        level: 'error',
        category: 'test',
        message: 'bad source'
      })
    });
    expect(badSource.status).toBe(400);

    const badLevel = await fetch(`${harness.url}/api/diagnostics`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source: 'ui',
        level: 'critical',
        category: 'test',
        message: 'bad level'
      })
    });
    expect(badLevel.status).toBe(400);

    const baseTs = Date.parse('2026-12-26T12:00:00.000Z');
    const postRes = await fetch(`${harness.url}/api/diagnostics`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source: 'executor',
        level: 'error',
        category: 'wasm_trap',
        message: 'RuntimeError: unreachable',
        stack: 'RuntimeError: unreachable\n  at kernel',
        workerId: 'wrk-42',
        taskId: 'tsk-7',
        jobId: 'job-3',
        context: { attempt: 2 },
        timestamp: baseTs
      })
    });
    expect(postRes.status).toBe(201);
    const posted = (await postRes.json()) as { ok: boolean; event: DiagnosticEventRecord };
    expect(posted.ok).toBe(true);
    expect(posted.event.source).toBe('executor');
    expect(posted.event.workerId).toBe('wrk-42');
    expect(posted.event.context).toEqual({ attempt: 2 });

    await fetch(`${harness.url}/api/diagnostics`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source: 'cli',
        level: 'warn',
        category: 'connection_lost',
        message: 'Dropped briefly',
        workerId: 'wrk-99',
        timestamp: baseTs + 5000
      })
    });

    const filteredRes = await fetch(
      `${harness.url}/api/diagnostics?source=executor&level=error&workerId=wrk-42&since=${baseTs}&limit=10`
    );
    expect(filteredRes.status).toBe(200);
    const filtered = (await filteredRes.json()) as { events: DiagnosticEventRecord[] };
    expect(filtered.events).toHaveLength(1);
    expect(filtered.events[0]?.category).toBe('wasm_trap');

    // Trigger a genuine coordinator-level 500 error and confirm it is auto-logged.
    const origGetSnapshot = harness.store.getSnapshot.bind(harness.store);
    harness.store.getSnapshot = () => {
      throw new Error('simulated coordinator boom');
    };
    const fiveHundredRes = await fetch(`${harness.url}/api/snapshot`);
    expect(fiveHundredRes.status).toBe(500);
    harness.store.getSnapshot = origGetSnapshot;

    const coordErrRes = await fetch(
      `${harness.url}/api/diagnostics?source=coordinator&level=error`
    );
    expect(coordErrRes.status).toBe(200);
    const coordErrs = (await coordErrRes.json()) as { events: DiagnosticEventRecord[] };
    expect(coordErrs.events.some((e) => e.category === 'http_5xx' && e.message.includes('simulated coordinator boom'))).toBe(true);
  });

  it('supports tabgrid errors and tabgrid diagnostics alias with --json and table output', async () => {
    const harness = await createHarness();
    harness.store.recordDiagnostic({
      timestamp: Date.parse('2026-12-26T12:15:00.000Z'),
      source: 'cli',
      level: 'error',
      category: 'task_failed',
      message: 'Failed to load module',
      workerId: 'term-1'
    });
    harness.store.recordDiagnostic({
      timestamp: Date.parse('2026-12-26T12:16:00.000Z'),
      source: 'ui',
      level: 'warn',
      category: 'slow_frame',
      message: 'Frame took 120ms',
      workerId: 'web-1'
    });

    const stdout: string[] = [];
    const stderr: string[] = [];
    const io = {
      stdout: (l: string) => stdout.push(l),
      stderr: (l: string) => stderr.push(l),
      readStdin: async () => ''
    };

    const jsonCode = await runCli(
      ['errors', '--url', harness.url, '--source', 'cli', '--level', 'error', '--worker', 'term-1', '--limit', '10', '--json'],
      io
    );
    expect(jsonCode).toBe(0);
    expect(stderr).toHaveLength(0);
    const parsed = JSON.parse(stdout[0]!) as { events: DiagnosticEventRecord[] };
    expect(parsed.events).toHaveLength(1);
    expect(parsed.events[0]?.category).toBe('task_failed');

    stdout.length = 0;
    const tableCode = await runCli(
      ['diagnostics', '--url', harness.url, '--since', '2026-12-26T12:00:00Z'],
      io
    );
    expect(tableCode).toBe(0);
    expect(stdout[0]).toContain('Timestamp');
    expect(stdout[0]).toContain('Level');
    expect(stdout[0]).toContain('Source');
    expect(stdout[0]).toContain('Category');
    expect(stdout[0]).toContain('Worker');
    expect(stdout[0]).toContain('Message');
    expect(stdout[0]).toContain('task_failed');
    expect(stdout[0]).toContain('slow_frame');

    expect(formatDiagnosticsTable([])).toBe('No diagnostic events recorded.');
  });

  it('reports task failure diagnostics from terminal worker and handles unreachable coordinator safely', async () => {
    const unreachableOk = await reportCliDiagnostic('http://127.0.0.1:1', {
      level: 'error',
      category: 'uncaught_exception',
      message: 'should not throw'
    });
    expect(unreachableOk).toBe(false);

    const harness = await createHarness();
    const admin = new GridClient(harness.url);

    // Enqueue a task that fails immediately (unknown builtin demo).
    const created = await admin.createJob({
      name: 'terminal-worker-fail-diag',
      tasks: [
        {
          key: 'bad-demo',
          executor: 'builtin-demo',
          payload: { demo: 'nonexistent-demo-kind' },
          maxAttempts: 1,
          requirements: { tags: ['node-cli'] }
        }
      ]
    });

    const controller = new AbortController();
    const lines: string[] = [];

    const workerPromise = runTerminalWorker({
      url: harness.url,
      workerId: 'term-diag-1',
      name: 'diag-box',
      runBenchmark: false,
      json: true,
      signal: controller.signal,
      pollMinBackoffMs: 20,
      pollMaxBackoffMs: 50,
      stdout: (l) => lines.push(l)
    });

    const finished = await waitForJobTerminal(harness.url, created.job.id);
    expect(finished.job.status).toBe('failed');

    // Give fire-and-forget POST /api/diagnostics a brief moment to land.
    const deadline = Date.now() + 3_000;
    let events: DiagnosticEventRecord[] = [];
    while (Date.now() < deadline) {
      events = harness.store.listDiagnostics({ source: 'cli', workerId: 'term-diag-1' });
      if (events.some((e) => e.category === 'task_failed')) {
        break;
      }
      await sleep(25);
    }

    controller.abort();
    await workerPromise;

    const taskFailedDiag = events.find((e) => e.category === 'task_failed');
    expect(taskFailedDiag).toBeDefined();
    expect(taskFailedDiag?.level).toBe('error');
    expect(taskFailedDiag?.taskId).toBe(created.tasks[0]!.id);
    expect(taskFailedDiag?.jobId).toBe(created.job.id);

    // Verify NDJSON includes goal progress events cleanly too.
    const ndjson = lines.map((l) => JSON.parse(l) as { event: string });
    expect(ndjson[0]?.event).toBe('subscribed');
    expect(ndjson.some((e) => e.event === 'goal')).toBe(true);
    expect(ndjson[ndjson.length - 1]?.event).toBe('stopped');
  });

  it('surfaces reconnecting state and reports connection_lost / connection_recovered diagnostics', async () => {
    const harness = await createHarness();
    const lines: string[] = [];
    const controller = new AbortController();

    // Intercept coordinator calls to simulate a temporary network outage, then recover.
    const origFetch = globalThis.fetch;
    let failNetwork = true;
    let failedHealthChecks = 0;
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const urlStr = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (
        failNetwork &&
        (urlStr.includes('/heartbeat') ||
          urlStr.includes('/claim') ||
          urlStr.includes('/api/health') ||
          urlStr.includes('/api/diagnostics'))
      ) {
        if (urlStr.includes('/api/health')) {
          failedHealthChecks += 1;
          if (failedHealthChecks >= 1) {
            failNetwork = false;
          }
        }
        throw new TypeError('simulated network drop');
      }
      return origFetch(input, init);
    }) as typeof fetch;

    try {
      const workerPromise = runTerminalWorker({
        url: harness.url,
        workerId: 'term-reconn-1',
        name: 'reconn-box',
        runBenchmark: false,
        json: true,
        signal: controller.signal,
        heartbeatIntervalMs: 30,
        busyHeartbeatMs: 30,
        maxMissedHeartbeats: 2,
        reconnectBaseMs: 30,
        reconnectMaxMs: 60,
        pollMinBackoffMs: 120,
        pollMaxBackoffMs: 240,
        stdout: (l) => lines.push(l)
      });

      const deadline = Date.now() + 5_000;
      while (Date.now() < deadline) {
        const parsed = lines.map((l) => JSON.parse(l) as { event: string; state?: string; previousState?: string });
        const sawReconnect = parsed.some((e) => e.event === 'state' && e.state === 'reconnecting');
        const sawRecover = parsed.some(
          (e) => e.event === 'state' && e.state === 'running' && e.previousState === 'reconnecting'
        );
        if (sawReconnect && sawRecover) {
          break;
        }
        await sleep(25);
      }

      const diagDeadline = Date.now() + 3_000;
      let diags: DiagnosticEventRecord[] = [];
      while (Date.now() < diagDeadline) {
        diags = harness.store.listDiagnostics({ source: 'cli', workerId: 'term-reconn-1' });
        if (
          diags.some((d) => d.category === 'connection_lost') &&
          diags.some((d) => d.category === 'connection_recovered')
        ) {
          break;
        }
        await sleep(25);
      }

      controller.abort();
      await workerPromise;

      const parsed = lines.map((l) => JSON.parse(l) as { event: string; state?: string; previousState?: string });
      expect(parsed.some((e) => e.event === 'state' && e.state === 'reconnecting')).toBe(true);
      expect(
        parsed.some((e) => e.event === 'state' && e.state === 'running' && e.previousState === 'reconnecting')
      ).toBe(true);
      expect(diags.some((d) => d.category === 'connection_lost' && d.level === 'warn')).toBe(true);
      expect(diags.some((d) => d.category === 'connection_recovered' && d.level === 'info')).toBe(true);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('supports optional injected native webgpu and onnxruntime-node backends', async () => {
    const harness = await createHarness();
    const admin = new GridClient(harness.url);

    let released = false;
    let fetchedAssetKey: string | null = null;
    const mockOrt: OnnxRuntimeNodeModule = {
      listSupportedBackends: () => [
        { name: 'coreml' },
        { name: 'cuda' },
        { name: 'dml' },
        { name: 'tensorrt' },
        { name: 'cpu' }
      ],
      Tensor: class MockTensor {
        readonly type: string;
        readonly dims: readonly number[];
        readonly data: ArrayLike<unknown>;
        constructor(type: string, data: ArrayLike<unknown> | string[] | boolean[], dims?: readonly number[]) {
          this.type = type;
          this.data = data;
          this.dims = dims ?? [data.length];
        }
      },
      InferenceSession: {
        async create(_buf, opts) {
          const ep = opts?.executionProviders?.[0] ?? 'cpu';
          return {
            executionProvider: ep,
            async run(feeds) {
              const x = Array.from(feeds.x!.data as ArrayLike<number>);
              return {
                y: {
                  type: 'float32',
                  dims: [x.length],
                  data: Float32Array.from(x.map((v) => v * 2))
                },
                idx: {
                  type: 'int64',
                  dims: [1],
                  data: BigInt64Array.from([42n])
                }
              };
            },
            release() {
              released = true;
            }
          };
        }
      }
    };

    const detected = detectOnnxExecutionProviders(mockOrt, 'darwin', 'arm64');
    expect(detected.providers).toEqual(['coreml', 'cpu']);
    expect(detected.primaryBackend).toBe('coreml');

    const mockGpuMod = {
      create: () => ({
        async requestAdapter() {
          return {
            info: { vendor: 'nvidia', description: 'Mock RTX' },
            features: { has: (f: string) => f === 'shader-f16' },
            limits: { maxBufferSize: 512 * 1024 * 1024 },
            async requestDevice() {
              return {
                queue: {
                  writeBuffer() {},
                  submit() {},
                  async onSubmittedWorkDone() {}
                },
                createBuffer: () => ({
                  async mapAsync() {},
                  getMappedRange: () => Float32Array.from([10, 20]).buffer,
                  unmap() {},
                  destroy() {}
                }),
                createShaderModule: () => ({}),
                createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
                createBindGroup: () => ({}),
                createCommandEncoder: () => ({
                  beginComputePass: () => ({
                    setPipeline() {},
                    setBindGroup() {},
                    dispatchWorkgroups() {},
                    end() {}
                  }),
                  copyBufferToBuffer() {},
                  finish: () => ({})
                }),
                destroy() {}
              };
            }
          };
        }
      })
    };

    const assetData = new Uint8Array([0x08, 0x07, 0x12, 0x00]);
    const origFetch = globalThis.fetch;
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const urlStr = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (urlStr.endsWith('/assets/mock-model.onnx')) {
        fetchedAssetKey = urlStr;
        return new Response(assetData, { status: 200 });
      }
      return origFetch(input, init);
    }) as typeof fetch;

    const lines: string[] = [];
    const controller = new AbortController();
    try {
      const ortJob = await admin.createJob({
        name: 'native-backends-test',
        tasks: [
          {
            key: 'ort-task',
            executor: 'onnx-runtime',
            assets: [{ id: 'my-model', url: `${harness.url}/assets/mock-model.onnx` }],
            payload: {
              modelAssetKey: 'my-model',
              inputs: { x: { type: 'float32', dims: [3], data: [1, 2, 3] } }
            },
            requirements: { npu: true }
          },
          {
            key: 'gpu-task',
            executor: 'webgpu-compute',
            payload: {
              wgsl: '@compute @workgroup_size(1) fn main() {}',
              input: [5, 10],
              outputLength: 2
            },
            requirements: { webgpu: true, shaderF16: true }
          }
        ]
      });

      const workerPromise = runTerminalWorker({
        url: harness.url,
        workerId: 'term-native-1',
        name: 'native-box',
        runBenchmark: false,
        json: false,
        signal: controller.signal,
        pollMinBackoffMs: 20,
        pollMaxBackoffMs: 50,
        loadWebGpu: async () => mockGpuMod,
        loadOnnxRuntime: async () => mockOrt,
        stdout: (l) => lines.push(l)
      });

      const done = await waitForJobTerminal(harness.url, ortJob.job.id);
      expect(done.job.status).toBe('completed');

      const ortRes = done.tasks.find((t) => t.key === 'ort-task')!.result as {
        executionProvider: string;
        outputs: { y: { data: number[] }; idx: { data: number[] } };
      };
      expect(ortRes.outputs.y.data).toEqual([2, 4, 6]);
      expect(ortRes.outputs.idx.data).toEqual([42]);
      expect(typeof ortRes.executionProvider).toBe('string');
      expect(fetchedAssetKey).toContain('/assets/mock-model.onnx');
      expect(released).toBe(true);

      const gpuRes = done.tasks.find((t) => t.key === 'gpu-task')!.result as { output: number[] };
      expect(gpuRes.output).toEqual([10, 20]);

      controller.abort();
      await workerPromise;

      const worker = harness.store.getWorker('term-native-1');
      expect(worker?.capabilities.webgpu).toBe(true);
      expect(worker?.capabilities.shaderF16).toBe(true);
      expect(worker?.capabilities.gpuVendor).toBe('nvidia');
      expect(worker?.capabilities.gpuRenderer).toBe('Mock RTX');
      expect(worker?.capabilities.npu).toBe(true);
      expect(worker?.capabilities.npuBackend).toBeTruthy();

      const banner = lines.join('\n');
      expect(banner).toContain('webgpu=true');
      expect(banner).toContain('shaderF16=true');
      expect(banner).toContain('npu=true');
    } finally {
      controller.abort();
      globalThis.fetch = origFetch;
    }
  });

  it('skips oversized non-reload SSE snapshot frames without disconnecting or reconnecting', async () => {
    const harness = await createHarness();
    const lines: string[] = [];
    const controller = new AbortController();
    const origFetch = globalThis.fetch;
    let sseConnections = 0;

    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const urlStr = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (urlStr.endsWith('/api/events')) {
        sseConnections += 1;
        const enc = new TextEncoder();
        const hugePayload = 'x'.repeat(300 * 1024);
        const body = new ReadableStream<Uint8Array>({
          start(stream) {
            stream.enqueue(enc.encode(`event: snapshot\ndata: {"blob":"${hugePayload}"`));
            stream.enqueue(enc.encode(`}\n\n`));
            stream.enqueue(
              enc.encode(
                `event: worker.reload\ndata: ${JSON.stringify({
                  type: 'worker.reload',
                  timestamp: Date.now(),
                  data: { buildVersion: 'v-after-big-snap', reason: 'sse-test' }
                })}\n\n`
              )
            );
          }
        });
        return new Response(body, {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' }
        });
      }
      return origFetch(input, init);
    }) as typeof fetch;

    try {
      const workerPromise = runTerminalWorker({
        url: harness.url,
        workerId: 'term-sse-skip-1',
        name: 'sse-box',
        runBenchmark: false,
        json: true,
        signal: controller.signal,
        pollMinBackoffMs: 50,
        pollMaxBackoffMs: 100,
        stdout: (l) => lines.push(l)
      });

      const deadline = Date.now() + 3_000;
      while (Date.now() < deadline) {
        if (lines.some((l) => l.includes('v-after-big-snap'))) {
          break;
        }
        await sleep(20);
      }

      controller.abort();
      await workerPromise;

      expect(sseConnections).toBe(1);
      expect(lines.some((l) => l.includes('v-after-big-snap'))).toBe(true);
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('rejects invalid boolean flag values in standalone join bundle and accepts --insecure', () => {
    const thisDir = path.dirname(fileURLToPath(import.meta.url));
    const bundlePath = path.resolve(thisDir, '..', 'dist', 'join-bundle.mjs');

    for (const badFlag of ['--json=yes', '--no-benchmark=invalid', '--insecure=maybe']) {
      const res = spawnSync(process.execPath, [bundlePath, badFlag], { encoding: 'utf8' });
      expect(res.status).toBe(1);
      expect(res.stderr).toMatch(/valid boolean/i);
    }

    const helpRes = spawnSync(process.execPath, [bundlePath, '--help', '--json'], {
      encoding: 'utf8'
    });
    expect(helpRes.status).toBe(0);
    const parsed = JSON.parse(helpRes.stdout) as { flags: string[] };
    expect(parsed.flags).toContain('--insecure');

    const cliParsed = parseCliArgs(['join', '--insecure']);
    expect(cliParsed.flags.insecure).toBe(true);
    expect(() => parseCliArgs(['join', '--insecure=maybe'])).toThrow(/valid boolean/i);
  });

  it('Round 5: reports npu=false for CPU-only onnxruntime-node and hardens OnnxRuntimeNodeExecutor abort/release', async () => {
    const cpuOnlyOrt: OnnxRuntimeNodeModule = {
      listSupportedBackends: () => [{ name: 'cpu' }],
      Tensor: class MockTensor {
        readonly type: string;
        readonly dims: readonly number[];
        readonly data: ArrayLike<unknown>;
        constructor(type: string, data: ArrayLike<unknown> | string[] | boolean[], dims?: readonly number[]) {
          this.type = type;
          this.data = data;
          this.dims = dims ?? [data.length];
        }
      },
      InferenceSession: {
        async create() {
          return {
            executionProvider: 'cpu',
            async run() {
              return {};
            }
          };
        }
      }
    };

    const probed = await probeNodeCapabilitiesAsync({
      runBenchmark: false,
      loadWebGpu: async () => null,
      loadOnnxRuntime: async () => cpuOnlyOrt
    });
    expect(probed.ort).toBe(cpuOnlyOrt);
    expect(probed.ortProviders).toEqual(['cpu']);
    expect(probed.capabilities.npu).toBe(false);
    expect(probed.capabilities.npuBackend).toBe('');

    const baseCtx = (signal: AbortSignal, fetchAsset: (key: string) => Promise<ArrayBuffer>) => ({
      task: {
        id: 't-ort-r5',
        jobId: 'j-ort-r5',
        key: 'ort-r5',
        executor: 'onnx-runtime' as const,
        assets: [],
        payload: {
          modelAssetKey: 'm',
          inputs: { x: [1, 2] }
        },
        status: 'leased' as const,
        priority: 0,
        attempts: 1,
        maxAttempts: 1,
        timeoutMs: 1000,
        progress: 0,
        createdAt: 0,
        updatedAt: 0
      },
      capabilities: probeNodeCapabilities({ runBenchmark: false }),
      fetchAsset,
      reportProgress: () => undefined,
      signal
    });

    // 1) Aborted during fetchAsset -> session.create is never called.
    const acFetch = new AbortController();
    let createCalled = false;
    const execFetch = new OnnxRuntimeNodeExecutor({
      ...cpuOnlyOrt,
      InferenceSession: {
        async create() {
          createCalled = true;
          throw new Error('should not be called');
        }
      }
    });
    await expect(
      execFetch.execute(
        baseCtx(acFetch.signal, async () => {
          acFetch.abort(new Error('aborted during fetch'));
          return new ArrayBuffer(4);
        })
      )
    ).rejects.toThrow(/aborted during fetch/);
    expect(createCalled).toBe(false);

    // 2) Aborted during Session.create -> session.run is never called AND session.release IS called.
    const acCreate = new AbortController();
    let runCalled = false;
    let releaseCalled = false;
    const execCreate = new OnnxRuntimeNodeExecutor({
      ...cpuOnlyOrt,
      InferenceSession: {
        async create() {
          acCreate.abort(new Error('aborted during create'));
          return {
            async run() {
              runCalled = true;
              return {};
            },
            async release() {
              releaseCalled = true;
            }
          };
        }
      }
    });
    await expect(
      execCreate.execute(baseCtx(acCreate.signal, async () => new ArrayBuffer(4)))
    ).rejects.toThrow(/aborted during create/);
    expect(runCalled).toBe(false);
    expect(releaseCalled).toBe(true);

    // 3) Release error never masks the original session.run error.
    const execMask = new OnnxRuntimeNodeExecutor({
      ...cpuOnlyOrt,
      InferenceSession: {
        async create() {
          return {
            async run() {
              throw new Error('original run failure');
            },
            async release() {
              throw new Error('release boom');
            }
          };
        }
      }
    });
    await expect(
      execMask.execute(baseCtx(new AbortController().signal, async () => new ArrayBuffer(4)))
    ).rejects.toThrow(/original run failure/);
  });

  it('executes relative /assets/*.mjs and absolute http:// js-module tasks over HTTP in Node', async () => {
    const assetsDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-node-jsmod-'));
    const store = new GridStore(':memory:');
    const server = createCoordinatorServer({
      store,
      assetsDir,
      reaperIntervalMs: 0
    });
    const url = await server.start(0, '127.0.0.1');
    const controller = new AbortController();

    try {
      await writeFile(
        path.join(assetsDir, 'test_mod.mjs'),
        `// UTF-8 comment check: café\nexport function run(payload) { return { sum: payload.a + payload.b, label: 'café' }; }\n`,
        'utf8'
      );

      const admin = new GridClient(url);
      const created = await admin.createJob({
        name: 'node-js-module-http',
        tasks: [
          {
            key: 'rel-mod',
            executor: 'js-module',
            entrypoint: '/assets/test_mod.mjs',
            payload: { a: 17, b: 25 },
            requirements: { tags: ['node-cli'] }
          },
          {
            key: 'abs-mod',
            executor: 'js-module',
            entrypoint: `${url}/assets/test_mod.mjs`,
            payload: { a: 10, b: 5 },
            requirements: { tags: ['node-cli'] }
          }
        ]
      });

      const workerPromise = runTerminalWorker({
        url,
        workerId: 'term-jsmod-1',
        name: 'tower-cpu',
        runBenchmark: false,
        json: true,
        signal: controller.signal,
        pollMinBackoffMs: 20,
        pollMaxBackoffMs: 50,
        stdout: () => {}
      });

      const finished = await waitForJobTerminal(url, created.job.id);
      expect(finished.job.status).toBe('completed');
      const relTask = finished.tasks.find((t) => t.key === 'rel-mod');
      const absTask = finished.tasks.find((t) => t.key === 'abs-mod');
      expect(relTask?.result).toEqual({ sum: 42, label: 'café' });
      expect(absTask?.result).toEqual({ sum: 15, label: 'café' });

      controller.abort();
      await workerPromise;
    } finally {
      controller.abort();
      await server.stop();
      store.close();
      await rm(assetsDir, { recursive: true, force: true });
    }
  });
});

describe('host battery telemetry', () => {
  it('parses Linux sysfs and macOS pmset battery outputs accurately', () => {
    expect(parseLinuxBattery('84\n', 'Charging\n')).toEqual({
      batteryLevel: 0.84,
      batteryCharging: true
    });
    expect(parseLinuxBattery('100', 'Full')).toEqual({
      batteryLevel: 1,
      batteryCharging: true
    });
    expect(parseLinuxBattery('19', 'Discharging')).toEqual({
      batteryLevel: 0.19,
      batteryCharging: false
    });
    expect(parseLinuxBattery('55', 'Unknown')).toEqual({ batteryLevel: 0.55 });
    expect(parseLinuxBattery('101', 'Charging')).toBeUndefined();
    expect(parseLinuxBattery('nope', 'Charging')).toBeUndefined();

    expect(
      parseDarwinBattery(
        "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t84%; charging; 0:42 remaining present: true"
      )
    ).toEqual({ batteryLevel: 0.84, batteryCharging: true });
    expect(
      parseDarwinBattery(
        "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t62%; discharging; 3:10 remaining present: true"
      )
    ).toEqual({ batteryLevel: 0.62, batteryCharging: false });
    expect(
      parseDarwinBattery("Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged; 0:00 remaining")
    ).toEqual({ batteryLevel: 1, batteryCharging: true });
    expect(parseDarwinBattery("Now drawing from 'AC Power'")).toBeUndefined();
  });

  it('reads Linux BAT* directories, handles missing batteries and pmset failures, and sends battery in terminal worker heartbeats', async () => {
    resetHostBatteryCache();
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-bat-'));
    try {
      // Desktop/server with no BAT* directory returns undefined.
      await mkdir(path.join(tmpDir, 'AC'));
      expect(await readHostBattery({ platform: 'linux', powerSupplyDir: tmpDir })).toBeUndefined();

      // Steam Deck / laptop BAT1 entry returns parsed reading.
      const batDir = path.join(tmpDir, 'BAT1');
      await mkdir(batDir);
      await writeFile(path.join(batDir, 'capacity'), '73\n', 'utf8');
      await writeFile(path.join(batDir, 'status'), 'Discharging\n', 'utf8');
      expect(await readHostBattery({ platform: 'linux', powerSupplyDir: tmpDir })).toEqual({
        batteryLevel: 0.73,
        batteryCharging: false
      });

      // macOS pmset success and error handling.
      expect(
        await readHostBattery({
          platform: 'darwin',
          runPmset: async () =>
            "Now drawing from 'AC Power'\n -InternalBattery-0 (id=9)\t90%; charging; 0:15 remaining"
        })
      ).toEqual({ batteryLevel: 0.9, batteryCharging: true });
      expect(
        await readHostBattery({
          platform: 'darwin',
          runPmset: async () => {
            throw new Error('pmset timed out');
          }
        })
      ).toBeUndefined();

      // Unsupported desktop platform returns undefined.
      expect(await readHostBattery({ platform: 'win32' })).toBeUndefined();

      // Verify terminal worker forwards readBattery() fields inside heartbeat telemetry.
      const harness = await createHarness();
      const controller = new AbortController();
      const workerPromise = runTerminalWorker({
        url: harness.url,
        workerId: 'term-bat-1',
        name: 'steam-deck-cli',
        runBenchmark: false,
        json: true,
        heartbeatIntervalMs: 40,
        pollMinBackoffMs: 25,
        pollMaxBackoffMs: 50,
        signal: controller.signal,
        readBattery: async () => ({ batteryLevel: 0.62, batteryCharging: false }),
        stdout: () => {}
      });

      const deadline = Date.now() + 5_000;
      let workerTelemetry = harness.store.getWorker('term-bat-1')?.telemetry;
      while (workerTelemetry?.batteryLevel === undefined) {
        if (Date.now() >= deadline) {
          throw new Error('Timed out waiting for battery telemetry heartbeat');
        }
        await sleep(25);
        workerTelemetry = harness.store.getWorker('term-bat-1')?.telemetry;
      }

      expect(workerTelemetry.batteryLevel).toBe(0.62);
      expect(workerTelemetry.batteryCharging).toBe(false);

      controller.abort();
      await workerPromise;
    } finally {
      resetHostBatteryCache();
      await rm(tmpDir, { recursive: true, force: true });
    }
  });
});

describe('NVIDIA CUDA GPU capability detection and display', () => {
  it('parses nvidia-smi CSV output and rejects malformed/empty strings', () => {
    expect(
      parseNvidiaSmiOutput('NVIDIA GeForce RTX 4080 SUPER, 16376, 610.88\n')
    ).toEqual({
      name: 'NVIDIA GeForce RTX 4080 SUPER',
      vramMb: 16376,
      driverVersion: '610.88'
    });

    // Multi-GPU output takes the first GPU line cleanly.
    expect(
      parseNvidiaSmiOutput(
        '\nNVIDIA RTX A6000, 49140, 560.35.03\nNVIDIA GeForce RTX 3090, 24576, 560.35.03\n'
      )
    ).toEqual({
      name: 'NVIDIA RTX A6000',
      vramMb: 49140,
      driverVersion: '560.35.03'
    });

    expect(parseNvidiaSmiOutput('')).toBeNull();
    expect(parseNvidiaSmiOutput('   \n  ')).toBeNull();
    expect(parseNvidiaSmiOutput('NVIDIA GeForce RTX 4080 SUPER, not-a-number, 610.88')).toBeNull();
    expect(parseNvidiaSmiOutput('NVIDIA GeForce RTX 4080 SUPER, 0, 610.88')).toBeNull();
    expect(parseNvidiaSmiOutput('incomplete-line')).toBeNull();
  });

  it('populates NVIDIA GPU metadata and deduplicated tags without setting webgpu=true', async () => {
    const probed = await probeNodeCapabilitiesAsync({
      tags: ['worker-gpu-1', 'cuda', 'CUDA'],
      runBenchmark: false,
      loadWebGpu: async () => null,
      loadOnnxRuntime: async () => null,
      probeNvidiaGpu: async () => ({
        name: 'NVIDIA GeForce RTX 4080 SUPER',
        vramMb: 16376,
        driverVersion: '610.88'
      })
    });

    expect(validateCapabilities(probed.capabilities).ok).toBe(true);
    expect(probed.capabilities.webgpu).toBe(false);
    expect(probed.capabilities.gpuVendor).toBe('nvidia');
    expect(probed.capabilities.gpuRenderer).toBe('NVIDIA GeForce RTX 4080 SUPER');
    expect(probed.capabilities.tags).toContain('nvidia');
    expect(probed.capabilities.tags).toContain('cuda');
    expect(probed.capabilities.tags).toContain('vram-16gb');
    expect(
      probed.capabilities.tags.filter((t) => t.toLowerCase() === 'cuda')
    ).toHaveLength(1);

    // Banner and nodes table display CUDA GPU cleanly instead of 'none'.
    const banner = formatCapabilityBanner({
      url: 'http://127.0.0.1:8765',
      workerId: 'wrk-4080',
      workerName: 'workstation-1',
      concurrency: 1,
      caps: probed.capabilities
    });
    expect(banner).toContain('GPU / NPU   : nvidia/NVIDIA GeForce RTX 4080 SUPER | npu=false');
    expect(banner).toContain('webgpu=false');

    const table = formatNodesTable([
      {
        id: 'wrk-4080',
        name: 'workstation-1',
        status: 'online',
        capabilities: probed.capabilities,
        activeTasks: 0,
        completedTasks: 0,
        failedTasks: 0,
        registeredAt: 1,
        lastHeartbeatAt: 1
      }
    ]);
    expect(table).toContain('nvidia/NVIDIA GeForce RTX 4080 SUPER');
    expect(table).not.toContain('  none  ');
  });

  it('handles non-NVIDIA hosts cleanly with gpuRenderer empty and displays none', async () => {
    const probed = await probeNodeCapabilitiesAsync({
      runBenchmark: false,
      loadWebGpu: async () => null,
      loadOnnxRuntime: async () => null,
      probeNvidiaGpu: async () => null
    });

    expect(probed.capabilities.webgpu).toBe(false);
    expect(probed.capabilities.gpuVendor).toBe('');
    expect(probed.capabilities.gpuRenderer).toBe('');
    expect(probed.capabilities.tags).not.toContain('nvidia');
    expect(probed.capabilities.tags).not.toContain('cuda');

    const banner = formatCapabilityBanner({
      url: 'http://127.0.0.1:8765',
      workerId: 'wrk-cpu',
      workerName: 'cpu-node',
      concurrency: 4,
      caps: probed.capabilities
    });
    expect(banner).toContain('GPU / NPU   : none | npu=false');
  });
});

describe('Multi-core CPU and safe native GPU FLOPS benchmarking', () => {
  it('parses 5-column nvidia-smi telemetry and enforces CUDA safety gate strictly', () => {
    expect(
      parseNvidiaSmiOutput('NVIDIA GeForce RTX 4080 SUPER, 16376, 12622, 37, 610.88\n')
    ).toEqual({
      name: 'NVIDIA GeForce RTX 4080 SUPER',
      vramMb: 16376,
      vramUsedMb: 12622,
      gpuUtilPct: 37,
      driverVersion: '610.88'
    });

    // Missing/N/A utilization or memory is tolerated cleanly without bogus numbers.
    expect(
      parseNvidiaSmiOutput('NVIDIA GeForce RTX 4080 SUPER, 16376, [N/A], [Not Supported], 610.88')
    ).toEqual({
      name: 'NVIDIA GeForce RTX 4080 SUPER',
      vramMb: 16376,
      driverVersion: '610.88'
    });

    // Safe only when utilization <= 50%, vramUsed <= 4096 MiB, and >= 2048 MiB free.
    expect(
      isCudaBenchmarkSafe({
        name: 'NVIDIA GeForce RTX 4080 SUPER',
        vramMb: 16376,
        vramUsedMb: 450,
        gpuUtilPct: 4,
        driverVersion: '610.88'
      })
    ).toBe(true);

    // Unsafe when active training holds > 4096 MiB VRAM (e.g. iter46 at 12,622 MiB).
    expect(
      isCudaBenchmarkSafe({
        name: 'NVIDIA GeForce RTX 4080 SUPER',
        vramMb: 16376,
        vramUsedMb: 12622,
        gpuUtilPct: 37,
        driverVersion: '610.88'
      })
    ).toBe(false);

    // Unsafe when GPU utilization > 50%.
    expect(
      isCudaBenchmarkSafe({
        name: 'NVIDIA GeForce RTX 4080 SUPER',
        vramMb: 16376,
        vramUsedMb: 1200,
        gpuUtilPct: 85,
        driverVersion: '610.88'
      })
    ).toBe(false);

    // Unsafe when free VRAM < 2048 MiB even on a smaller 4 GB GPU.
    expect(
      isCudaBenchmarkSafe({
        name: 'NVIDIA GeForce GTX 1650',
        vramMb: 4096,
        vramUsedMb: 2500,
        gpuUtilPct: 5,
        driverVersion: '550.00'
      })
    ).toBe(false);

    // Unsafe when utilization/memory telemetry is omitted.
    expect(
      isCudaBenchmarkSafe({
        name: 'NVIDIA GeForce RTX 4080 SUPER',
        vramMb: 16376,
        driverVersion: '610.88'
      })
    ).toBe(false);
  });

  it('estimates conservative sustained FP32 GFLOPS for known NVIDIA and Apple Silicon GPUs', () => {
    expect(estimateNativeGpuGflops('NVIDIA GeForce RTX 4080 SUPER', 'nvidia')).toBe(46_000);
    expect(estimateNativeGpuGflops('NVIDIA GeForce RTX 4080', 'nvidia')).toBe(43_000);
    expect(estimateNativeGpuGflops('Apple M3 Max', 'apple')).toBe(13_000);
    expect(estimateNativeGpuGflops('Apple M3', 'apple')).toBe(3_400);
    expect(estimateNativeGpuGflops('Unknown Integrated GPU', '')).toBe(0);
  });

  it('measures repeatable multi-core CPU GFLOPS across worker_threads (CV < 20%)', async () => {
    const samples = [
      await benchmarkNodeMultiCoreCpuGflops({ benchmarkMs: 60 }),
      await benchmarkNodeMultiCoreCpuGflops({ benchmarkMs: 60 }),
      await benchmarkNodeMultiCoreCpuGflops({ benchmarkMs: 60 })
    ];
    for (const s of samples) {
      expect(s).toBeGreaterThan(0);
    }
    const mean = samples.reduce((acc, v) => acc + v, 0) / samples.length;
    const variance = samples.reduce((acc, v) => acc + (v - mean) ** 2, 0) / samples.length;
    const cv = Math.sqrt(variance) / mean;
    expect(cv).toBeLessThan(0.2);

    // Falls back gracefully to single-thread Float32 GEMM when threads=1.
    const single = await benchmarkNodeMultiCoreCpuGflops({ threads: 1, benchmarkMs: 40 });
    expect(single).toBeGreaterThan(0);
  });

  it('skips live CUDA GEMM when GPU is busy, caches idle measurements, and formats TFLOPS in banner', async () => {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-gpu-cache-'));
    const cacheFile = path.join(tmpDir, 'gpu-cache.json');
    try {
      let nativeBenchCalls = 0;

      // 1) Busy CUDA GPU (12.6 GiB used): must NOT run live CUDA GEMM; falls back to estimate (46,000).
      const busyProbed = await probeNodeCapabilitiesAsync({
        runBenchmark: true,
        loadWebGpu: async () => null,
        loadOnnxRuntime: async () => null,
        probeNvidiaGpu: async () => ({
          name: 'NVIDIA GeForce RTX 4080 SUPER',
          vramMb: 16376,
          vramUsedMb: 12622,
          gpuUtilPct: 37,
          driverVersion: '610.88'
        }),
        probeAppleSiliconGpu: async () => null,
        probePythonMlStack: async () => ({ frameworks: ['pytorch', 'pytorch-cuda'], hasMlx: false }),
        benchmarkCpuMultiCore: async () => 68.5,
        benchmarkNativeGpu: async () => {
          nativeBenchCalls++;
          return 48_123.45;
        },
        gpuBenchmarkCachePath: cacheFile
      });
      expect(nativeBenchCalls).toBe(0);
      expect(busyProbed.capabilities.cpuGflops).toBe(68.5);
      expect(busyProbed.capabilities.gpuGflops).toBe(46_000);

      // 2) Idle CUDA GPU (400 MiB used, 2% util): runs live GPU GEMM and writes cache.
      const idleProbed = await probeNodeCapabilitiesAsync({
        runBenchmark: true,
        loadWebGpu: async () => null,
        loadOnnxRuntime: async () => null,
        probeNvidiaGpu: async () => ({
          name: 'NVIDIA GeForce RTX 4080 SUPER',
          vramMb: 16376,
          vramUsedMb: 400,
          gpuUtilPct: 2,
          driverVersion: '610.88'
        }),
        probeAppleSiliconGpu: async () => null,
        probePythonMlStack: async () => ({ frameworks: ['pytorch', 'pytorch-cuda'], hasMlx: false }),
        benchmarkCpuMultiCore: async () => 71.2,
        benchmarkNativeGpu: async () => {
          nativeBenchCalls++;
          return 48_123.45;
        },
        gpuBenchmarkCachePath: cacheFile
      });
      expect(nativeBenchCalls).toBe(1);
      expect(idleProbed.capabilities.gpuGflops).toBe(48_123.45);

      // 3) Subsequent busy run on the same GPU reads cached real peak (48,123.45) without touching GPU.
      const cachedBusyProbed = await probeNodeCapabilitiesAsync({
        runBenchmark: true,
        loadWebGpu: async () => null,
        loadOnnxRuntime: async () => null,
        probeNvidiaGpu: async () => ({
          name: 'NVIDIA GeForce RTX 4080 SUPER',
          vramMb: 16376,
          vramUsedMb: 13000,
          gpuUtilPct: 80,
          driverVersion: '610.88'
        }),
        probeAppleSiliconGpu: async () => null,
        probePythonMlStack: async () => ({ frameworks: ['pytorch', 'pytorch-cuda'], hasMlx: false }),
        benchmarkCpuMultiCore: async () => 69.1,
        benchmarkNativeGpu: async () => {
          nativeBenchCalls++;
          return 99_999;
        },
        gpuBenchmarkCachePath: cacheFile
      });
      expect(nativeBenchCalls).toBe(1);
      expect(cachedBusyProbed.capabilities.gpuGflops).toBe(48_123.45);

      const banner = formatCapabilityBanner({
        url: 'http://127.0.0.1:8765',
        workerId: 'wrk-4080s',
        workerName: 'telkutaga',
        concurrency: 6,
        gpuConcurrency: 1,
        caps: cachedBusyProbed.capabilities
      });
      expect(banner).toContain('69.10 GFLOPS');
      expect(banner).toContain('nvidia/NVIDIA GeForce RTX 4080 SUPER (48.12 TFLOPS)');

      // 4) Apple Silicon M3 without Python ML/WebGPU falls back cleanly to conservative estimate (3,400).
      const appleFallback = await probeNodeCapabilitiesAsync({
        runBenchmark: true,
        loadWebGpu: async () => null,
        loadOnnxRuntime: async () => null,
        probeNvidiaGpu: async () => null,
        probeAppleSiliconGpu: async () => ({ name: 'Apple M3', unifiedMemoryMb: 16384 }),
        probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
        benchmarkCpuMultiCore: async () => 42.3,
        gpuBenchmarkCachePath: cacheFile
      });
      expect(appleFallback.capabilities.cpuGflops).toBe(42.3);
      expect(appleFallback.capabilities.gpuGflops).toBe(3_400);
    } finally {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });
});

describe('CommandExecutor env sanitization, hardware defaults, process-tree kill, SSE cancel, and persistent workerId', () => {
  it('strips inherited secrets and non-allowlisted host env vars while preserving runtime vars and explicit payload.env', async () => {
    const fakeHostEnv: NodeJS.ProcessEnv = {
      PATH: '/usr/local/bin:/usr/bin',
      HOME: '/home/worker',
      USERPROFILE: 'C:\\Users\\worker',
      SystemRoot: 'C:\\Windows',
      COMSPEC: 'C:\\Windows\\System32\\cmd.exe',
      TEMP: '/tmp',
      TMP: '/tmp',
      TMPDIR: '/tmp',
      LANG: 'en_US.UTF-8',
      LC_ALL: 'en_US.UTF-8',
      VIRTUAL_ENV: '/opt/venv',
      CONDA_DEFAULT_ENV: 'ml-env',
      CARGO_HOME: '/opt/cargo',
      RUSTUP_HOME: '/opt/rustup',
      TABGRID_PYTHON: '/opt/venv/bin/python',
      CUDA_HOME: '/usr/local/cuda',
      PYTORCH_ENABLE_MPS_FALLBACK: '1',
      OMP_NUM_THREADS: '8',
      MKL_NUM_THREADS: '8',
      NODE_ENV: 'production',
      NODE_EXTRA_CA_CERTS: '/etc/ssl/certs/ca.pem',
      // Secrets and unsafe vars that must be stripped:
      NODE_TLS_REJECT_UNAUTHORIZED: '0',
      TABGRID_AUTH_TOKEN: 'secret-tabgrid-auth',
      TABGRID_TOKEN: 'secret-tabgrid',
      CF_ACCESS_CLIENT_ID: 'cf-client-id',
      CF_ACCESS_CLIENT_SECRET: 'cf-client-secret',
      HF_TOKEN: 'hf_secret_123',
      HUGGING_FACE_HUB_TOKEN: 'hf_hub_secret',
      OPENAI_API_KEY: 'sk-openai-secret',
      ANTHROPIC_API_KEY: 'sk-ant-secret',
      GEMINI_API_KEY: 'gemini-secret',
      AWS_SECRET_ACCESS_KEY: 'aws-secret',
      GITHUB_TOKEN: 'ghp_secret',
      GH_TOKEN: 'ghp_secret2',
      CUSTOM_DB_PASSWORD: 'db-password',
      SERVICE_PRIVATE_KEY: 'pem-key',
      CARGO_REGISTRY_TOKEN: 'cargo-secret-token',
      PYTORCH_API_KEY: 'pytorch-secret-key',
      UNRELATED_HOST_VAR: 'should-not-leak'
    };

    const sanitized = buildSanitizedCommandEnv(
      fakeHostEnv,
      { HF_TOKEN: 'explicit-task-hf-token', TASK_CUSTOM_VAR: 'yes' },
      { platform: 'linux', arch: 'x64', hasCuda: false, isGpuTask: false }
    );

    expect(sanitized.PATH).toBe('/usr/local/bin:/usr/bin');
    expect(sanitized.HOME).toBe('/home/worker');
    expect(sanitized.USERPROFILE).toBe('C:\\Users\\worker');
    expect(sanitized.SystemRoot).toBe('C:\\Windows');
    expect(sanitized.COMSPEC).toBe('C:\\Windows\\System32\\cmd.exe');
    expect(sanitized.TEMP).toBe('/tmp');
    expect(sanitized.TMP).toBe('/tmp');
    expect(sanitized.TMPDIR).toBe('/tmp');
    expect(sanitized.LANG).toBe('en_US.UTF-8');
    expect(sanitized.LC_ALL).toBe('en_US.UTF-8');
    expect(sanitized.VIRTUAL_ENV).toBe('/opt/venv');
    expect(sanitized.CONDA_DEFAULT_ENV).toBe('ml-env');
    expect(sanitized.CARGO_HOME).toBe('/opt/cargo');
    expect(sanitized.RUSTUP_HOME).toBe('/opt/rustup');
    expect(sanitized.TABGRID_PYTHON).toBe('/opt/venv/bin/python');
    expect(sanitized.CUDA_HOME).toBe('/usr/local/cuda');
    expect(sanitized.PYTORCH_ENABLE_MPS_FALLBACK).toBe('1');
    expect(sanitized.OMP_NUM_THREADS).toBe('8');
    expect(sanitized.MKL_NUM_THREADS).toBe('8');
    expect(sanitized.NODE_ENV).toBe('production');
    expect(sanitized.NODE_EXTRA_CA_CERTS).toBe('/etc/ssl/certs/ca.pem');

    expect(sanitized.NODE_TLS_REJECT_UNAUTHORIZED).toBeUndefined();
    expect(sanitized.TABGRID_AUTH_TOKEN).toBeUndefined();
    expect(sanitized.TABGRID_TOKEN).toBeUndefined();
    expect(sanitized.CF_ACCESS_CLIENT_ID).toBeUndefined();
    expect(sanitized.CF_ACCESS_CLIENT_SECRET).toBeUndefined();
    expect(sanitized.HUGGING_FACE_HUB_TOKEN).toBeUndefined();
    expect(sanitized.OPENAI_API_KEY).toBeUndefined();
    expect(sanitized.ANTHROPIC_API_KEY).toBeUndefined();
    expect(sanitized.GEMINI_API_KEY).toBeUndefined();
    expect(sanitized.AWS_SECRET_ACCESS_KEY).toBeUndefined();
    expect(sanitized.GITHUB_TOKEN).toBeUndefined();
    expect(sanitized.GH_TOKEN).toBeUndefined();
    expect(sanitized.CUSTOM_DB_PASSWORD).toBeUndefined();
    expect(sanitized.SERVICE_PRIVATE_KEY).toBeUndefined();
    expect(sanitized.CARGO_REGISTRY_TOKEN).toBeUndefined();
    expect(sanitized.PYTORCH_API_KEY).toBeUndefined();
    expect(sanitized.UNRELATED_HOST_VAR).toBeUndefined();

    // Explicit payload.env overrides are preserved.
    expect(sanitized.HF_TOKEN).toBe('explicit-task-hf-token');
    expect(sanitized.TASK_CUSTOM_VAR).toBe('yes');

    // End-to-end verification in a spawned CommandExecutor child process.
    const saved = {
      TABGRID_AUTH_TOKEN: process.env.TABGRID_AUTH_TOKEN,
      HF_TOKEN: process.env.HF_TOKEN,
      OPENAI_API_KEY: process.env.OPENAI_API_KEY,
      CUSTOM_TEST_PASSWORD: process.env.CUSTOM_TEST_PASSWORD
    };
    process.env.TABGRID_AUTH_TOKEN = 'host-auth-secret';
    process.env.HF_TOKEN = 'host-hf-secret';
    process.env.OPENAI_API_KEY = 'host-openai-secret';
    process.env.CUSTOM_TEST_PASSWORD = 'host-pw-secret';
    try {
      const exec = new CommandExecutor({ enabled: true });
      const baseCaps = probeNodeCapabilities({ runBenchmark: false });
      const ctx: ExecutorContext = {
        task: {
          id: 'tsk-env-strip',
          jobId: 'job-env-strip',
          key: 'env-strip',
          executor: 'command',
          payload: {
            command: process.execPath,
            args: [
              '-e',
              'console.log(JSON.stringify({ auth: process.env.TABGRID_AUTH_TOKEN ?? null, hf: process.env.HF_TOKEN ?? null, openai: process.env.OPENAI_API_KEY ?? null, pw: process.env.CUSTOM_TEST_PASSWORD ?? null, hasPath: Boolean(process.env.PATH), explicit: process.env.TASK_EXPLICIT_VAR ?? null }))'
            ],
            env: { TASK_EXPLICIT_VAR: 'ok' }
          },
          assets: [],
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
        signal: new AbortController().signal
      };
      const res = await exec.execute(ctx);
      expect(JSON.parse(res.stdoutTail.trim())).toEqual({
        auth: null,
        hf: null,
        openai: null,
        pw: null,
        hasPath: true,
        explicit: 'ok'
      });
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

  it('auto-injects macOS arm64 MPS memory watermarks and non-GPU CUDA_VISIBLE_DEVICES="" unless overridden', async () => {
    // 1) macOS arm64 MPS watermarks
    const macEnv = buildSanitizedCommandEnv(
      { PATH: '/usr/bin' },
      undefined,
      { platform: 'darwin', arch: 'arm64', hasCuda: false, isGpuTask: false }
    );
    expect(macEnv.PYTORCH_MPS_HIGH_WATERMARK_RATIO).toBe('0.6');
    expect(macEnv.PYTORCH_MPS_LOW_WATERMARK_RATIO).toBe('0.4');

    const macOverrideEnv = buildSanitizedCommandEnv(
      { PATH: '/usr/bin' },
      { PYTORCH_MPS_HIGH_WATERMARK_RATIO: '0.85' },
      { platform: 'darwin', arch: 'arm64', hasCuda: false, isGpuTask: false }
    );
    expect(macOverrideEnv.PYTORCH_MPS_HIGH_WATERMARK_RATIO).toBe('0.85');
    expect(macOverrideEnv.PYTORCH_MPS_LOW_WATERMARK_RATIO).toBe('0.4');

    const linuxEnv = buildSanitizedCommandEnv(
      { PATH: '/usr/bin' },
      undefined,
      { platform: 'linux', arch: 'x64', hasCuda: false, isGpuTask: false }
    );
    expect(linuxEnv.PYTORCH_MPS_HIGH_WATERMARK_RATIO).toBeUndefined();
    expect(linuxEnv.PYTORCH_MPS_LOW_WATERMARK_RATIO).toBeUndefined();

    // 2) CUDA_VISIBLE_DEVICES="" on CUDA node for non-GPU tasks
    const cudaCpuEnv = buildSanitizedCommandEnv(
      { PATH: '/usr/bin', CUDA_VISIBLE_DEVICES: '0' },
      undefined,
      { platform: 'linux', arch: 'x64', hasCuda: true, isGpuTask: false }
    );
    expect(cudaCpuEnv.CUDA_VISIBLE_DEVICES).toBe('');

    const cudaGpuEnv = buildSanitizedCommandEnv(
      { PATH: '/usr/bin', CUDA_VISIBLE_DEVICES: '0' },
      undefined,
      { platform: 'linux', arch: 'x64', hasCuda: true, isGpuTask: true }
    );
    expect(cudaGpuEnv.CUDA_VISIBLE_DEVICES).toBe('0');

    const cudaExplicitOverrideEnv = buildSanitizedCommandEnv(
      { PATH: '/usr/bin' },
      { CUDA_VISIBLE_DEVICES: '1' },
      { platform: 'linux', arch: 'x64', hasCuda: true, isGpuTask: false }
    );
    expect(cudaExplicitOverrideEnv.CUDA_VISIBLE_DEVICES).toBe('1');

    // End-to-end CommandExecutor verification on a CUDA-capable node
    const exec = new CommandExecutor({ enabled: true });
    const cudaCaps = {
      ...probeNodeCapabilities({ runBenchmark: false }),
      nativeGpuBackends: ['cuda' as const],
      gpuVendor: 'nvidia',
      gpuRenderer: 'NVIDIA GeForce RTX 4080 SUPER'
    };
    const makeCudaCtx = (
      requirements?: TaskRecord['requirements'],
      env?: Record<string, string>
    ): ExecutorContext => ({
      task: {
        id: 'tsk-cuda-env',
        jobId: 'job-cuda-env',
        key: 'cuda-env',
        executor: 'command',
        payload: {
          command: process.execPath,
          args: [
            '-e',
            'console.log(JSON.stringify({ cuda: process.env.CUDA_VISIBLE_DEVICES ?? null }))'
          ],
          ...(env ? { env } : {})
        },
        assets: [],
        ...(requirements ? { requirements } : {}),
        status: 'leased',
        priority: 0,
        attempts: 1,
        maxAttempts: 1,
        timeoutMs: 10_000,
        progress: 0,
        createdAt: Date.now(),
        updatedAt: Date.now()
      },
      capabilities: cudaCaps,
      fetchAsset: async () => new ArrayBuffer(0),
      reportProgress: () => {},
      signal: new AbortController().signal
    });

    const cpuRes = await exec.execute(makeCudaCtx(undefined));
    expect(JSON.parse(cpuRes.stdoutTail.trim())).toEqual({ cuda: '' });

    const gpuRes = await exec.execute(makeCudaCtx({ requireNativeGpu: true }));
    expect(JSON.parse(gpuRes.stdoutTail.trim()).cuda).not.toBe('');

    const overrideRes = await exec.execute(makeCudaCtx(undefined, { CUDA_VISIBLE_DEVICES: '0' }));
    expect(JSON.parse(overrideRes.stdoutTail.trim())).toEqual({ cuda: '0' });
  });

  it('kills process trees on POSIX (-pid) and Windows (taskkill /T /F), and cleans up real grandchildren on abort', async () => {
    // 1) Unit test POSIX detached process group kill (-pid SIGTERM -> SIGKILL)
    const posixCalls: Array<{ pid: number; sig: NodeJS.Signals | number | undefined }> = [];
    const childKillCalls: Array<NodeJS.Signals | number | undefined> = [];
    const posixTimer = terminateProcessTree(
      {
        pid: 4242,
        kill(sig) {
          childKillCalls.push(sig);
          return true;
        }
      },
      {
        platform: 'linux',
        sigkillGraceMs: 25,
        killProcess: (pid, sig) => {
          posixCalls.push({ pid, sig });
        }
      }
    );
    expect(posixCalls).toEqual([{ pid: -4242, sig: 'SIGTERM' }]);
    await sleep(60);
    if (posixTimer) clearTimeout(posixTimer);
    expect(posixCalls).toEqual([
      { pid: -4242, sig: 'SIGTERM' },
      { pid: -4242, sig: 'SIGKILL' }
    ]);
    expect(childKillCalls).toEqual([]);

    // 2) Unit test Windows taskkill /T /F + fallback to child.kill on taskkill error
    const winTaskkills: number[] = [];
    const winFallbackKills: Array<NodeJS.Signals | number | undefined> = [];
    const winTimer = terminateProcessTree(
      {
        pid: 9898,
        kill(sig) {
          winFallbackKills.push(sig);
          return true;
        }
      },
      {
        platform: 'win32',
        sigkillGraceMs: 25,
        execTaskkill: (pid, cb) => {
          winTaskkills.push(pid);
          cb(new Error('taskkill simulated failure'));
        }
      }
    );
    expect(winTaskkills).toEqual([9898]);
    expect(winFallbackKills).toContain('SIGTERM');
    await sleep(60);
    if (winTimer) clearTimeout(winTimer);
    expect(winFallbackKills).toContain('SIGKILL');

    // 3) Real child + grandchild termination on CommandExecutor abort
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-tree-kill-'));
    try {
      const pidFile = path.join(tmpDir, 'grandchild.pid');
      const exec = new CommandExecutor({ enabled: true, sigkillGraceMs: 150 });
      const ac = new AbortController();
      const childScript = [
        'const { spawn } = require("node:child_process");',
        'const fs = require("node:fs");',
        'const gc = spawn(process.execPath, ["-e", "setInterval(() => {}, 1000)"], { stdio: "ignore" });',
        `fs.writeFileSync(${JSON.stringify(pidFile)}, String(gc.pid), "utf8");`,
        'console.log("GRANDCHILD_READY");',
        'setInterval(() => {}, 1000);'
      ].join('\n');

      let ready = false;
      const ctx: ExecutorContext = {
        task: {
          id: 'tsk-tree-1',
          jobId: 'job-tree-1',
          key: 'tree-1',
          executor: 'command',
          payload: { command: process.execPath, args: ['-e', childScript] },
          assets: [],
          status: 'leased',
          priority: 0,
          attempts: 1,
          maxAttempts: 1,
          timeoutMs: 30_000,
          progress: 0,
          createdAt: Date.now(),
          updatedAt: Date.now()
        },
        capabilities: probeNodeCapabilities({ runBenchmark: false }),
        fetchAsset: async () => new ArrayBuffer(0),
        reportProgress: () => {},
        appendLog: (_stream, _level, line) => {
          if (line.includes('GRANDCHILD_READY')) {
            ready = true;
          }
        },
        signal: ac.signal
      };

      const execPromise = exec.execute(ctx);
      const waitStart = Date.now();
      while (!ready && Date.now() - waitStart < 5_000) {
        await sleep(20);
      }
      expect(ready).toBe(true);
      const grandchildPid = Number.parseInt(
        (await readFile(pidFile, 'utf8')).trim(),
        10
      );
      expect(Number.isInteger(grandchildPid) && grandchildPid > 0).toBe(true);

      ac.abort(new Error('cancel-tree'));
      await expect(execPromise).rejects.toThrow(/cancel-tree/);

      // Wait briefly for OS process cleanup and confirm grandchild is dead.
      const deadDeadline = Date.now() + 3_000;
      let alive = true;
      while (Date.now() < deadDeadline) {
        try {
          process.kill(grandchildPid, 0);
          await sleep(25);
        } catch {
          alive = false;
          break;
        }
      }
      expect(alive).toBe(false);
    } finally {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('forwards task.cancelled on CLI SSE and immediately aborts running command tasks', async () => {
    const harness = await createHarness();
    const admin = new GridClient(harness.url);
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-sse-cancel-'));
    const controller = new AbortController();

    try {
      const pidFile = path.join(tmpDir, 'sleep-child.pid');
      const created = await admin.createJob({
        name: 'sse-cancel-command',
        tasks: [
          {
            key: 'long-sleep',
            executor: 'command',
            payload: {
              command: process.execPath,
              args: [
                '-e',
                `require("node:fs").writeFileSync(${JSON.stringify(pidFile)}, String(process.pid), "utf8"); console.log("STARTED"); setInterval(() => {}, 1000);`
              ]
            },
            timeoutMs: 30_000,
            requirements: { requireCommand: true }
          }
        ]
      });

      const lines: string[] = [];
      const workerPromise = runTerminalWorker({
        url: harness.url,
        workerId: 'term-cancel-1',
        name: 'cancel-box',
        workerIdDir: tmpDir,
        allowTrustedCommands: true,
        runBenchmark: false,
        json: true,
        heartbeatIntervalMs: 10_000,
        busyHeartbeatMs: 10_000,
        pollMinBackoffMs: 20,
        pollMaxBackoffMs: 40,
        signal: controller.signal,
        loadWebGpu: async () => null,
        loadOnnxRuntime: async () => null,
        probeNvidiaGpu: async () => null,
        probeAppleSiliconGpu: async () => null,
        probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
        stdout: (l) => lines.push(l)
      });

      // Wait until the child process has actually started and written its PID file.
      const startDeadline = Date.now() + 5_000;
      let childPid = 0;
      while (Date.now() < startDeadline) {
        try {
          const raw = await readFile(pidFile, 'utf8');
          const parsedPid = Number.parseInt(raw.trim(), 10);
          if (Number.isInteger(parsedPid) && parsedPid > 0) {
            childPid = parsedPid;
            break;
          }
        } catch {
          // Wait for child process to write PID file.
        }
        await sleep(20);
      }
      expect(childPid).toBeGreaterThan(0);
      expect(harness.store.getTask(created.tasks[0]!.id)?.status).toBe('leased');

      // Give SSE subscription a tick to settle, then cancel via API.
      await sleep(80);
      const cancelStartedAt = Date.now();
      const cancelRes = await fetch(`${harness.url}/api/jobs/${encodeURIComponent(created.job.id)}/cancel`, {
        method: 'POST'
      });
      expect(cancelRes.ok).toBe(true);

      const finished = await waitForJobTerminal(harness.url, created.job.id, 5_000);
      expect(finished.job.status).toBe('cancelled');
      expect(finished.tasks[0]!.status).toBe('cancelled');

      // Wait for SSE task.cancelled forwarding to abort the lane and kill the child PID.
      const abortDeadline = Date.now() + 3_000;
      let sawCancelActivity = false;
      let childAlive = true;
      while (Date.now() < abortDeadline) {
        sawCancelActivity = lines.some((l) => l.includes('cancelled by coordinator'));
        try {
          process.kill(childPid, 0);
        } catch {
          childAlive = false;
        }
        if (sawCancelActivity && !childAlive) {
          break;
        }
        await sleep(25);
      }
      expect(Date.now() - cancelStartedAt).toBeLessThan(3_000);
      expect(sawCancelActivity).toBe(true);
      expect(childAlive).toBe(false);

      const workerRec = harness.store.getWorker('term-cancel-1');
      expect(workerRec?.status).toBe('online');
      expect(workerRec?.activeTaskId).toBeUndefined();

      controller.abort();
      await workerPromise;
    } finally {
      controller.abort();
      await rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('persists stable CLI workerId across restarts and honors workerBundleVersion + active command task restart deferral', async () => {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-persist-id-'));
    try {
      // 1) Pure resolvePersistentWorkerId unit tests
      expect(sanitizeWorkerIdFileName('My Mac / Studio #1')).toBe('my-mac-studio-1');

      const id1 = resolvePersistentWorkerId({
        workerName: 'telkutaga',
        workerIdDir: tmpDir
      });
      const id2 = resolvePersistentWorkerId({
        workerName: 'telkutaga',
        workerIdDir: tmpDir
      });
      expect(id1).toBeTruthy();
      expect(id2).toBe(id1);

      const stored = JSON.parse(
        await readFile(path.join(tmpDir, 'worker-id-telkutaga.json'), 'utf8')
      ) as { workerId: string };
      expect(stored.workerId).toBe(id1);

      const otherId = resolvePersistentWorkerId({
        workerName: 'macbook-pro',
        workerIdDir: tmpDir
      });
      expect(otherId).toBeTruthy();
      expect(otherId).not.toBe(id1);

      expect(
        resolvePersistentWorkerId({
          explicitWorkerId: 'override-id',
          workerName: 'telkutaga',
          workerIdDir: tmpDir
        })
      ).toBe('override-id');

      expect(
        resolvePersistentWorkerId({
          workerName: 'telkutaga',
          workerIdDir: tmpDir,
          ephemeralId: true
        })
      ).toBeUndefined();

      expect(
        resolvePersistentWorkerId({
          workerName: 'telkutaga',
          workerIdDir: tmpDir,
          env: { TABGRID_EPHEMERAL_ID: '1' }
        })
      ).toBeUndefined();

      expect(
        resolvePersistentWorkerId({
          workerName: 'telkutaga',
          workerIdDir: tmpDir,
          argv: ['node', 'cli.js', '--ephemeral-id']
        })
      ).toBeUndefined();

      // 2) Two sequential runTerminalWorker invocations reuse the same persisted workerId
      const harness = await createHarness();
      const seenWorkerIds: string[] = [];
      for (let i = 0; i < 2; i++) {
        const ac = new AbortController();
        const lines: string[] = [];
        const p = runTerminalWorker({
          url: harness.url,
          name: 'persist-box',
          workerIdDir: tmpDir,
          runBenchmark: false,
          json: true,
          signal: ac.signal,
          pollMinBackoffMs: 25,
          pollMaxBackoffMs: 50,
          loadWebGpu: async () => null,
          loadOnnxRuntime: async () => null,
          probeNvidiaGpu: async () => null,
          probeAppleSiliconGpu: async () => null,
          probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
          stdout: (l) => lines.push(l)
        });
        const subDeadline = Date.now() + 5_000;
        while (!lines.some((l) => l.includes('"subscribed"')) && Date.now() < subDeadline) {
          await sleep(20);
        }
        ac.abort();
        await p;
        const sub = lines
          .map((l) => JSON.parse(l) as { event: string; worker?: { id: string } })
          .find((e) => e.event === 'subscribed');
        expect(sub?.worker?.id).toBeTruthy();
        seenWorkerIds.push(sub!.worker!.id);
      }
      expect(seenWorkerIds[0]).toBe(seenWorkerIds[1]);

      // 3) checkBuildVersionCandidate prefers workerBundleVersion over buildVersion
      //    and defers exit 75 while a command task is actively running until idle.
      const admin = new GridClient(harness.url);
      const job = await admin.createJob({
        name: 'command-defer-restart',
        tasks: [
          {
            key: 'active-cmd',
            executor: 'command',
            payload: {
              command: process.execPath,
              args: ['-e', 'setTimeout(() => console.log("cmd-done"), 300);']
            },
            requirements: { requireCommand: true }
          }
        ]
      });

      const origFetch = globalThis.fetch;
      let sseStreamController: ReadableStreamDefaultController<Uint8Array> | null = null;
      const enc = new TextEncoder();

      globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        const urlStr = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
        if (urlStr.endsWith('/api/version')) {
          return new Response(
            JSON.stringify({ buildVersion: 'ui-1', workerBundleVersion: 'bundle-1' }),
            { status: 200, headers: { 'Content-Type': 'application/json' } }
          );
        }
        if (urlStr.endsWith('/api/events')) {
          const body = new ReadableStream<Uint8Array>({
            start(stream) {
              sseStreamController = stream;
              stream.enqueue(
                enc.encode(
                  `event: snapshot\ndata: ${JSON.stringify({
                    type: 'snapshot',
                    timestamp: Date.now(),
                    data: { buildVersion: 'ui-1', workerBundleVersion: 'bundle-1' }
                  })}\n\n`
                )
              );
            }
          });
          return new Response(body, {
            status: 200,
            headers: { 'Content-Type': 'text/event-stream' }
          });
        }
        return origFetch(input, init);
      }) as typeof fetch;

      try {
        const lines: string[] = [];
        const workerPromise = runTerminalWorker({
          url: harness.url,
          workerId: 'term-defer-75',
          name: 'defer-box',
          workerIdDir: tmpDir,
          allowTrustedCommands: true,
          runBenchmark: false,
          json: true,
          pollMinBackoffMs: 20,
          pollMaxBackoffMs: 40,
          loadWebGpu: async () => null,
          loadOnnxRuntime: async () => null,
          probeNvidiaGpu: async () => null,
          probeAppleSiliconGpu: async () => null,
          probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
          stdout: (l) => lines.push(l)
        });

        // Wait until the command task is actively leased.
        const leaseDeadline = Date.now() + 5_000;
        while (Date.now() < leaseDeadline) {
          if (harness.store.getTask(job.tasks[0]!.id)?.status === 'leased') {
            break;
          }
          await sleep(15);
        }
        expect(harness.store.getTask(job.tasks[0]!.id)?.status).toBe('leased');

        // UI-only buildVersion change with unchanged workerBundleVersion must NOT restart.
        sseStreamController?.enqueue(
          enc.encode(
            `event: snapshot\ndata: ${JSON.stringify({
              type: 'snapshot',
              timestamp: Date.now(),
              data: { buildVersion: 'ui-2', workerBundleVersion: 'bundle-1' }
            })}\n\n`
          )
        );
        await sleep(30);
        expect(lines.some((l) => l.includes('draining'))).toBe(false);

        // workerBundleVersion change while command task is active must DEFER until idle.
        sseStreamController?.enqueue(
          enc.encode(
            `event: snapshot\ndata: ${JSON.stringify({
              type: 'snapshot',
              timestamp: Date.now(),
              data: { buildVersion: 'ui-2', workerBundleVersion: 'bundle-2' }
            })}\n\n`
          )
        );
        await sleep(30);
        expect(lines.some((l) => l.includes('deferring restart'))).toBe(true);
        expect(lines.some((l) => l.includes('draining'))).toBe(false);

        // Once the command task completes cleanly, the worker executes deferred exit 75.
        const exitCode = await workerPromise;
        expect(exitCode).toBe(TABGRID_RESTART_EXIT_CODE);
        expect(harness.store.getTask(job.tasks[0]!.id)?.status).toBe('completed');
      } finally {
        globalThis.fetch = origFetch;
      }
    } finally {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });
});
