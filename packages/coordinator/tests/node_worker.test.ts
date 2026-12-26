import os from 'node:os';
import { afterEach, describe, expect, it } from 'vitest';
import { GridClient } from '@tabgrid/engine';
import { validateCapabilities, type JobRecord, type TaskRecord } from '@tabgrid/protocol';
import {
  formatHistoryTable,
  formatMetricsReport,
  parseCliArgs,
  parseDurationSince,
  runCli,
  type MetricsPayload
} from '../src/cli.js';
import { probeNodeCapabilities, runTerminalWorker } from '../src/node_worker.js';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';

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
