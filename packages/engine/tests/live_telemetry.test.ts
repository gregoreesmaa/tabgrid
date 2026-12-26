import { describe, expect, it, vi } from 'vitest';
import type {
  DeviceCapabilities,
  GridEvent,
  LeaseGrant,
  TaskRecord,
  TelemetryPullResponse,
  WorkerRecord
} from '@tabgrid/protocol';
import {
  ExecutorRegistry,
  GridClient,
  VolunteerNode,
  WorkerLogRingBuffer
} from '../src/index.js';

function makeCaps(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
    webgpu: true,
    shaderF16: true,
    maxBufferSize: 128 * 1024 * 1024,
    wasmSimd: true,
    cores: 8,
    memoryGb: 16,
    opfs: true,
    wakeLock: false,
    platform: 'macos',
    gpuVendor: 'apple',
    gpuRenderer: 'Apple M3 Pro',
    cpuGflops: 65,
    gpuGflops: 4200,
    tags: [],
    ...overrides
  };
}

function makeWorker(id = 'wrk-engine-1'): WorkerRecord {
  const now = Date.now();
  return {
    id,
    name: 'Browser-M3',
    status: 'online',
    capabilities: makeCaps(),
    completedTasks: 0,
    failedTasks: 0,
    lastHeartbeatAt: now,
    connectedAt: now
  };
}

function makeTask(id = 'task-js-1'): TaskRecord {
  const now = Date.now();
  return {
    id,
    jobId: 'job-1',
    key: 'tile-0',
    executor: 'js-module',
    payload: {},
    assets: [],
    status: 'leased',
    priority: 1,
    attempts: 1,
    maxAttempts: 3,
    timeoutMs: 30_000,
    progress: 0,
    createdAt: now,
    updatedAt: now
  };
}

describe('WorkerLogRingBuffer', () => {
  it('bounds retained lines by maxLines and maxBytes without leaking', () => {
    let clock = 1_000;
    const ring = new WorkerLogRingBuffer({
      maxLines: 5,
      maxBytes: 420,
      now: () => ++clock
    });

    for (let i = 0; i < 10; i += 1) {
      ring.push({
        stream: 'console',
        level: 'info',
        line: `line-${i}-abcdefghijklmnopqrstuvwxyz`,
        taskId: i % 2 === 0 ? 't-even' : 't-odd'
      });
    }

    const all = ring.getEntries();
    expect(all.length).toBeLessThanOrEqual(5);
    expect(all[all.length - 1]?.line).toContain('line-9-');
    expect(ring.getEntries('t-even').every((e) => e.taskId === 't-even')).toBe(true);
    expect(ring.getStreamTail('console', 't-odd')).toContain('line-9-');
  });
});

describe('VolunteerNode on-demand live telemetry & console/progress log capture', () => {
  it('captures console.log/warn/error, reportProgress, and reportGoal with zero idle wire traffic until telemetry_pull_req', async () => {
    const submittedPulls: Array<{ workerId: string; payload: TelemetryPullResponse }> = [];
    let eventHandler: ((ev: GridEvent) => void) | null = null;
    let claimedOnce = false;
    let resolveTaskGate: (() => void) | null = null;
    let markTaskStarted!: () => void;
    const startedPromise = new Promise<void>((r) => {
      markTaskStarted = r;
    });

    const task = makeTask('task-live-1');
    const worker = makeWorker('wrk-browser-live');

    const mockClient = {
      getBaseUrl: () => 'http://127.0.0.1:8765',
      setAuthToken: vi.fn(),
      register: vi.fn(async () => worker),
      heartbeat: vi.fn(async () => ({ worker, rttMs: 3 })),
      setOffline: vi.fn(async () => {}),
      claimTask: vi.fn(async (): Promise<LeaseGrant | null> => {
        if (claimedOnce) {
          return null;
        }
        claimedOnce = true;
        return {
          task,
          leaseToken: 'lease-tok-1',
          leaseExpiresAt: Date.now() + 30_000,
          heartbeatIntervalMs: 15_000
        };
      }),
      completeTask: vi.fn(async () => ({ ...task, status: 'completed' as const })),
      failTask: vi.fn(async () => ({ ...task, status: 'failed' as const })),
      releaseLeaseTracking: vi.fn(),
      subscribeEvents: vi.fn((onEvent: (ev: GridEvent) => void) => {
        eventHandler = onEvent;
        return () => {
          eventHandler = null;
        };
      }),
      submitLiveTelemetry: vi.fn(async (wId: string, payload: TelemetryPullResponse) => {
        submittedPulls.push({ workerId: wId, payload });
      })
    } as unknown as GridClient;

    const registry = new ExecutorRegistry();
    registry.register({
      kind: 'js-module',
      execute: async (ctx) => {
        console.log('browser-task-log: init shaders');
        console.warn('browser-task-warn: fallback f32');
        console.error('browser-task-err: non-fatal test');
        ctx.reportProgress(0.4, 'compiling wgsl');
        ctx.reportGoal?.({
          unitsDone: 4,
          unitsTotal: 10,
          unitLabel: 'tiles',
          stage: 'webgpu_pass',
          message: 'tile 4/10',
          metrics: { gflops: 4100 }
        });
        markTaskStarted();
        await new Promise<void>((resolve) => {
          resolveTaskGate = resolve;
        });
        return { ok: true };
      }
    });

    const node = new VolunteerNode({
      client: mockClient,
      registry,
      workerId: worker.id,
      useWakeLock: false,
      runBenchmarkOnProbe: false,
      probeFn: async () => makeCaps(),
      heartbeatIntervalMs: 60_000,
      busyHeartbeatMs: 60_000
    });

    await node.subscribe();
    await startedPromise;

    // Zero telemetry pull submissions occur spontaneously when not requested!
    expect(submittedPulls).toHaveLength(0);

    // Other worker pull requests are ignored.
    eventHandler?.({
      type: 'worker.telemetry_pull_req',
      timestamp: Date.now(),
      data: {
        requestId: 'req-other',
        workerId: 'wrk-someone-else',
        requestedAt: Date.now()
      }
    });
    await new Promise((r) => setTimeout(r, 20));
    expect(submittedPulls).toHaveLength(0);

    // Matching pull request responds with live vitals, goal, metrics, and captured logs!
    eventHandler?.({
      type: 'worker.telemetry_pull_req',
      timestamp: Date.now(),
      data: {
        requestId: 'req-live-1',
        workerId: worker.id,
        taskId: task.id,
        requestedAt: Date.now()
      }
    });
    await vi.waitFor(() => {
      expect(submittedPulls).toHaveLength(1);
    });

    const { payload } = submittedPulls[0]!;
    expect(payload.requestId).toBe('req-live-1');
    expect(payload.workerId).toBe(worker.id);
    expect(payload.snapshot.activeTaskId).toBe(task.id);
    expect(payload.snapshot.vitals.gpu?.backend).toBe('webgpu');
    expect(payload.snapshot.vitals.gpu?.name).toBe('Apple M3 Pro');
    expect(payload.snapshot.goal?.stage).toBe('webgpu_pass');
    expect(payload.snapshot.goal?.progress).toBe(0.4);
    expect(payload.snapshot.metrics).toEqual({ gflops: 4100 });

    const lines = payload.snapshot.logs.map((l) => `${l.stream}/${l.level}: ${l.line}`);
    expect(lines.some((l) => l.includes('console/info: browser-task-log: init shaders'))).toBe(true);
    expect(lines.some((l) => l.includes('console/warn: browser-task-warn: fallback f32'))).toBe(true);
    expect(lines.some((l) => l.includes('console/error: browser-task-err: non-fatal test'))).toBe(true);
    expect(lines.some((l) => l.includes('progress/info: 40% compiling wgsl'))).toBe(true);
    expect(lines.some((l) => l.includes('goal/info: 40% tile 4/10'))).toBe(true);

    resolveTaskGate?.();
    await node.drainAndStop();
  });
});
