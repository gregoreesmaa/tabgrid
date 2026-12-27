// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@solidjs/testing-library';
import { createSignal } from 'solid-js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  DeviceCapabilities,
  GridEvent,
  JobRecord,
  TaskLiveLogsResponse,
  TaskRecord,
  WorkerLiveTelemetrySnapshot,
  WorkerRecord
} from '@tabgrid/protocol';
import { GridClient } from '@tabgrid/engine';
import { FleetPanel } from '../src/components/FleetPanel';
import { FleetRadar } from '../src/components/FleetRadar';
import { JobsPanel } from '../src/components/JobsPanel';
import { LiveTelemetryDrawer } from '../src/components/LiveTelemetryDrawer';
import { MetricSparkline } from '../src/components/MetricSparkline';
import { createGridStore, type MlMetricPoint } from '../src/state/gridStore';
import { resetDiagnosticsLimiter } from '../src/utils/diagnostics';

const originalFetch = globalThis.fetch;

beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(() => null);
});

afterEach(() => {
  cleanup();
  globalThis.fetch = originalFetch;
  window.localStorage.clear();
  window.sessionStorage.clear();
  resetDiagnosticsLimiter();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

function makeCaps(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
    webgpu: false,
    shaderF16: false,
    maxBufferSize: 0,
    wasmSimd: true,
    cores: 8,
    memoryGb: 32,
    opfs: false,
    wakeLock: false,
    platform: 'windows',
    gpuVendor: 'nvidia',
    gpuRenderer: 'RTX 4080 SUPER',
    nativeGpuBackends: ['cuda'],
    cpuGflops: 50,
    gpuGflops: 30_000,
    commandExec: true,
    tags: [],
    ...overrides
  };
}

function makeWorker(
  id: string,
  name: string,
  status: WorkerRecord['status'] = 'online'
): WorkerRecord {
  const now = Date.now();
  return {
    id,
    name,
    status,
    capabilities: makeCaps(),
    completedTasks: 2,
    failedTasks: 0,
    lastHeartbeatAt: now - 1000,
    connectedAt: now - 20_000
  };
}

function makeJob(overrides: Partial<JobRecord> = {}): JobRecord {
  const now = Date.now();
  return {
    id: 'job-1',
    name: 'Train Model',
    status: 'running',
    priority: 10,
    totalTasks: 2,
    pendingTasks: 0,
    leasedTasks: 1,
    completedTasks: 1,
    failedTasks: 0,
    cancelledTasks: 0,
    createdAt: now - 10_000,
    updatedAt: now - 1000,
    ...overrides
  };
}

function makeTask(overrides: Partial<TaskRecord> = {}): TaskRecord {
  const now = Date.now();
  return {
    id: 'task-1',
    jobId: 'job-1',
    key: 'shard-0',
    executor: 'command',
    payload: {},
    assets: [],
    status: 'leased',
    priority: 10,
    attempts: 1,
    maxAttempts: 1,
    timeoutMs: 60_000,
    progress: 0.5,
    createdAt: now - 5_000,
    updatedAt: now - 1_000,
    ...overrides
  };
}

describe('TW-20 UI audit fixes', () => {
  it('slow >3s auto-refresh telemetry pulls are NOT aborted and chain 3s after settle', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] });

    const signals: Array<AbortSignal | undefined> = [];
    let pendingResolve: ((res: Response) => void) | null = null;
    let callNum = 0;

    const makeWorkerSnap = (step: number): WorkerLiveTelemetrySnapshot => ({
      workerId: 'wrk-slow',
      sampledAt: 1000 * step,
      vitals: {
        sampledAt: 1000 * step,
        activeLanes: 1,
        maxLanes: 2,
        tasksPerMin: 1,
        avgTaskMs: 1000,
        connectionState: 'connected'
      },
      logs: [{ ts: 1000 * step, stream: 'stdout', level: 'info', line: `step=${step}` }],
      metrics: { step, loss: 1 / step }
    });

    globalThis.fetch = vi.fn((_input: RequestInfo | URL, init?: RequestInit) => {
      callNum += 1;
      signals.push(init?.signal ?? undefined);
      if (callNum === 2) {
        return new Promise<Response>((resolve) => {
          pendingResolve = resolve;
        });
      }
      return Promise.resolve(
        new Response(JSON.stringify(makeWorkerSnap(callNum * 10)), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        })
      );
    }) as typeof fetch;

    render(() => (
      <LiveTelemetryDrawer
        target={{ kind: 'worker', workerId: 'wrk-slow', workerName: 'SlowWAN' }}
        coordinatorUrl="http://127.0.0.1:8765"
        onClose={vi.fn()}
      />
    ));

    // Wait for initial pull microtasks (fetch + res.json + Solid reactivity)
    for (let i = 0; i < 12; i += 1) {
      await Promise.resolve();
    }
    expect(callNum).toBe(1);
    expect(screen.getByTestId('live-inspector-logs')).toHaveTextContent('step=10');

    // Enable 3s auto-refresh
    fireEvent.click(screen.getByTestId('live-inspector-auto-refresh'));

    // At 3050ms, 2nd pull starts (slow request)
    await vi.advanceTimersByTimeAsync(3_050);
    expect(callNum).toBe(2);
    expect(signals[1]?.aborted).toBe(false);

    // Advance another 5000ms (>3s interval) while 2nd pull is still in flight
    await vi.advanceTimersByTimeAsync(5_000);
    expect(callNum).toBe(2);
    expect(signals[1]?.aborted).toBe(false);

    // Settle the slow 2nd pull -> data updates and next 3s timer starts AFTER settle
    pendingResolve!(
      new Response(JSON.stringify(makeWorkerSnap(20)), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    );
    for (let i = 0; i < 12; i += 1) {
      await Promise.resolve();
    }
    expect(screen.getByTestId('live-inspector-logs')).toHaveTextContent('step=20');

    // Only 2000ms after settle -> 3rd pull has not fired yet
    await vi.advanceTimersByTimeAsync(2_000);
    expect(callNum).toBe(2);

    // After full 3000ms post-settle -> 3rd pull fires
    await vi.advanceTimersByTimeAsync(1_050);
    expect(callNum).toBe(3);
  });

  it('combinedMetricsHistory deduplicates by step/ts and sorts ascending before rendering sparkline', async () => {
    const outOfOrderSeed: MlMetricPoint[] = [
      { step: 30, loss: 0.4, ts: 3000 },
      { step: 10, loss: 0.9, ts: 1000 },
      { step: 20, loss: 0.7, ts: 2000 }
    ];

    let fetchCount = 0;
    globalThis.fetch = vi.fn(async () => {
      fetchCount += 1;
      const step = fetchCount === 1 ? 20 : 40;
      const loss = fetchCount === 1 ? 0.65 : 0.2;
      return new Response(
        JSON.stringify({
          workerId: 'wrk-sort',
          sampledAt: fetchCount === 1 ? 2500 : 4000,
          vitals: {
            sampledAt: 4000,
            activeLanes: 1,
            maxLanes: 2,
            tasksPerMin: 1,
            avgTaskMs: 500,
            connectionState: 'connected'
          },
          logs: [],
          metrics: { step, loss }
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }) as typeof fetch;

    const { container } = render(() => (
      <LiveTelemetryDrawer
        target={{ kind: 'worker', workerId: 'wrk-sort', workerName: 'SortNode' }}
        coordinatorUrl="http://127.0.0.1:8765"
        mlMetricsHistory={outOfOrderSeed}
        onClose={vi.fn()}
      />
    ));

    await waitFor(() => {
      expect(screen.getByTestId('live-inspector-goal')).toHaveTextContent('step=20');
      expect(screen.getByTestId('live-inspector-refresh')).not.toBeDisabled();
    });

    // Latest point in sorted order should be step 30 (loss 0.400) before fetch 2
    expect(
      within(screen.getByTestId('live-inspector-sparkline')).getByTestId('metric-sparkline-readout')
    ).toHaveTextContent('step 30');

    // Trigger refresh -> adds step 40 (loss 0.200)
    fireEvent.click(screen.getByTestId('live-inspector-refresh'));
    await waitFor(() => {
      expect(
        within(screen.getByTestId('live-inspector-sparkline')).getByTestId('metric-sparkline-readout')
      ).toHaveTextContent('step 40');
    });

    // Verify SVG path points descend monotonically in loss (ascend monotonically in SVG Y)
    const lossPath = container.querySelector('[data-series="loss"]')?.getAttribute('d') ?? '';
    const ys = Array.from(lossPath.matchAll(/[ML]\s+[\d.]+\s+([\d.]+)/g)).map((m) =>
      Number(m[1])
    );
    expect(ys).toHaveLength(4);
    for (let i = 1; i < ys.length; i += 1) {
      expect(ys[i]!).toBeGreaterThan(ys[i - 1]!);
    }
  });

  it('window Escape key closes LiveTelemetryDrawer regardless of focus and metrics formatting handles non-finite values safely', async () => {
    globalThis.fetch = vi.fn(async () => {
      return new Response(
        JSON.stringify({
          workerId: 'wrk-esc',
          sampledAt: 1000,
          vitals: {
            sampledAt: 1000,
            activeLanes: 1,
            maxLanes: 2,
            tasksPerMin: 1,
            avgTaskMs: 100,
            connectionState: 'connected'
          },
          logs: [],
          metrics: {
            step: 5,
            loss: 0.125,
            badNum: Number.POSITIVE_INFINITY,
            note: 'warmup'
          }
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }) as typeof fetch;

    const onClose = vi.fn();
    const [target, setTarget] = createSignal<{
      kind: 'worker';
      workerId: string;
      workerName: string;
    } | null>({ kind: 'worker', workerId: 'wrk-esc', workerName: 'EscNode' });

    render(() => (
      <LiveTelemetryDrawer
        target={target()}
        coordinatorUrl="http://127.0.0.1:8765"
        onClose={() => {
          onClose();
          setTarget(null);
        }}
      />
    ));

    await waitFor(() => {
      const goalEl = screen.getByTestId('live-inspector-goal');
      expect(goalEl).toHaveTextContent('step=5');
      expect(goalEl).toHaveTextContent('loss=0.1250');
      expect(goalEl).toHaveTextContent('note=warmup');
    });

    // Dispatch Escape directly on window (drawer does not have focus)
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }));
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId('live-telemetry-drawer')).not.toBeInTheDocument();

    // Subsequent Escape after close does not fire onClose again
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('FleetPanel standalone drain/hard-reload surface HTTP and network errors cleanly and /api/workers/prune sends JSON body', async () => {
    const pruneRequests: Array<{ url: string; contentType: string | null; body: unknown }> = [];
    let mode: 'http500' | 'network' = 'http500';

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/api/workers/prune')) {
        pruneRequests.push({
          url,
          contentType: new Headers(init?.headers).get('Content-Type'),
          body: typeof init?.body === 'string' ? JSON.parse(init.body) : undefined
        });
        return new Response(JSON.stringify({ deletedWorkerIds: ['wrk-off'] }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      if (mode === 'network') {
        throw new Error('Coordinator unreachable');
      }
      return new Response(JSON.stringify({ error: 'Worker busy draining rejected' }), {
        status: 500,
        headers: { 'Content-Type': 'application/json' }
      });
    }) as typeof fetch;

    const online = makeWorker('wrk-1', 'Node-1', 'online');
    const offline = makeWorker('wrk-off', 'Node-Off', 'offline');

    render(() => (
      <FleetPanel
        workers={[online, offline]}
        localWorkerId={null}
        connected={true}
        coordinatorUrl="http://127.0.0.1:8765"
      />
    ));

    // Standalone Drain HTTP 500 surfaces error in panel status note without unhandled rejection
    fireEvent.click(screen.getByTestId('drain-worker-btn'));
    await waitFor(() => {
      expect(screen.getByTestId('fleet-action-note')).toHaveTextContent(
        'Worker busy draining rejected'
      );
    });

    // Standalone Hard Reload network error surfaces error in panel status note
    mode = 'network';
    fireEvent.click(screen.getByTestId('hard-reload-worker-btn'));
    await waitFor(() => {
      expect(screen.getByTestId('fleet-action-note')).toHaveTextContent(
        'Coordinator unreachable'
      );
    });

    // Standalone prune sends Content-Type: application/json and body: {}
    fireEvent.click(screen.getByTestId('fleet-header-prune-btn'));
    await waitFor(() => {
      expect(pruneRequests).toContainEqual({
        url: 'http://127.0.0.1:8765/api/workers/prune',
        contentType: 'application/json',
        body: {}
      });
    });

    // gridStore.pruneOfflineWorkers also sends Content-Type: application/json and body: {}
    pruneRequests.length = 0;
    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: makeCaps()
    });
    expect(await store.pruneOfflineWorkers()).toBe(true);
    expect(pruneRequests).toContainEqual({
      url: 'http://127.0.0.1:8765/api/workers/prune',
      contentType: 'application/json',
      body: {}
    });
    await store.dispose();
  });

  it('applyClusterSnapshot prunes stale mlMetricsHistory keys and caps tracked jobs at 200', async () => {
    const snapshotJobsMany = Array.from({ length: 205 }, (_, idx) =>
      makeJob({
        id: `job-many-${idx}`,
        name: `Job ${idx}`,
        status: 'running',
        metadata: { lastMetrics: { step: 1, loss: 0.5 } }
      })
    );

    let emitSse: ((ev: GridEvent) => void) | null = null;
    vi.spyOn(GridClient.prototype, 'subscribeEvents').mockImplementation((onEvent) => {
      emitSse = onEvent;
      return () => {
        emitSse = null;
      };
    });
    vi.spyOn(GridClient.prototype, 'getSnapshot').mockResolvedValue({
      timestamp: 1000,
      stats: {
        onlineWorkers: 0,
        busyWorkers: 0,
        totalJobs: 2,
        activeJobs: 2,
        pendingTasks: 0,
        leasedTasks: 0,
        completedTasks: 0,
        failedTasks: 0,
        cancelledTasks: 0
      },
      workers: [],
      jobs: [
        makeJob({
          id: 'job-stale',
          metadata: { lastMetrics: { step: 1, loss: 0.9 } }
        }),
        makeJob({
          id: 'job-live',
          metadata: { lastMetrics: { step: 2, loss: 0.5 } }
        })
      ],
      recentTasks: []
    });

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: makeCaps()
    });
    await store.init();
    await waitFor(() => {
      expect(Object.keys(store.mlMetricsHistory()).sort()).toEqual(['job-live', 'job-stale']);
    });
    expect(emitSse).not.toBeNull();

    // Second snapshot drops job-stale (even with a recentTask referencing job-stale)
    emitSse!({
      type: 'snapshot',
      timestamp: 2000,
      data: {
        timestamp: 2000,
        stats: {
          onlineWorkers: 0,
          busyWorkers: 0,
          totalJobs: 1,
          activeJobs: 1,
          pendingTasks: 0,
          leasedTasks: 0,
          completedTasks: 0,
          failedTasks: 0,
          cancelledTasks: 0
        },
        workers: [],
        jobs: [
          makeJob({
            id: 'job-live',
            metadata: { lastMetrics: { step: 3, loss: 0.4 } }
          })
        ],
        recentTasks: [
          makeTask({
            id: 'task-stale',
            jobId: 'job-stale',
            result: { step: 2, loss: 0.8 }
          })
        ]
      }
    });
    expect(Object.keys(store.mlMetricsHistory())).toEqual(['job-live']);

    // Third snapshot has 205 jobs -> capped at 200
    emitSse!({
      type: 'snapshot',
      timestamp: 3000,
      data: {
        timestamp: 3000,
        stats: {
          onlineWorkers: 0,
          busyWorkers: 0,
          totalJobs: 205,
          activeJobs: 205,
          pendingTasks: 0,
          leasedTasks: 0,
          completedTasks: 0,
          failedTasks: 0,
          cancelledTasks: 0
        },
        workers: [],
        jobs: snapshotJobsMany,
        recentTasks: []
      }
    });
    expect(Object.keys(store.mlMetricsHistory()).length).toBeLessThanOrEqual(200);

    await store.dispose();
  });

  it('MetricSparkline handles empty, all-NaN, single-point, MAX_VALUE overflow, and sparse valLoss X-alignment', () => {
    // 1. Empty series
    const emptyRender = render(() => <MetricSparkline series={[]} />);
    expect(screen.getByText('Waiting for metrics...')).toBeInTheDocument();
    expect(emptyRender.container.querySelectorAll('[data-testid="metric-sparkline-path"]')).toHaveLength(0);
    cleanup();

    // 2. All-NaN series
    const nanRender = render(() => (
      <MetricSparkline
        series={[{ label: 'loss', values: [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY] }]}
      />
    ));
    expect(screen.getByText('Waiting for metrics...')).toBeInTheDocument();
    expect(nanRender.container.querySelectorAll('[data-testid="metric-sparkline-path"]')).toHaveLength(0);
    expect(nanRender.container.querySelectorAll('circle')).toHaveLength(0);
    cleanup();

    // 3. Single-point series
    const singleRender = render(() => (
      <MetricSparkline series={[{ label: 'loss', values: [0.42] }]} />
    ));
    expect(screen.getByTestId('metric-sparkline-badge')).toHaveTextContent('0.420');
    const dot = singleRender.container.querySelector('circle')!;
    expect(Number.isFinite(Number(dot.getAttribute('cx')))).toBe(true);
    expect(Number.isFinite(Number(dot.getAttribute('cy')))).toBe(true);
    cleanup();

    // 4. Number.MAX_VALUE constant and full-range overflow guard
    const maxRender = render(() => (
      <MetricSparkline
        series={[
          { label: 'constMax', values: [Number.MAX_VALUE, Number.MAX_VALUE] },
          { label: 'fullRange', values: [-Number.MAX_VALUE, Number.MAX_VALUE] }
        ]}
      />
    ));
    const maxPaths = maxRender.container.querySelectorAll('[data-testid="metric-sparkline-path"]');
    expect(maxPaths).toHaveLength(2);
    for (const p of maxPaths) {
      const d = p.getAttribute('d') ?? '';
      expect(d).not.toContain('NaN');
      expect(d).not.toContain('Infinity');
    }
    cleanup();

    // 5. Sparse valLoss X-alignment against dense loss
    const alignedRender = render(() => (
      <MetricSparkline
        width={220}
        series={[
          { label: 'loss', values: [1.0, 0.8, 0.6, 0.4], x: [10, 20, 30, 40] },
          { label: 'valLoss', values: [1.1, 0.85], x: [10, 20], dashed: true }
        ]}
      />
    ));
    const valPath = alignedRender.container.querySelector('[data-series="valLoss"]')?.getAttribute('d') ?? '';
    const xs = Array.from(valPath.matchAll(/[ML]\s+([\d.]+)\s+[\d.]+/g)).map((m) => Number(m[1]));
    expect(xs).toHaveLength(2);
    // Step 10 -> x=2, step 20 out of [10,40] -> ~74, NOT right edge 218!
    expect(xs[0]).toBeCloseTo(2, 1);
    expect(xs[1]).toBeCloseTo(2 + (1 / 3) * 216, 1);
  });

  it('JobsPanel renders inlineLossSeries for valLoss-only jobs (>=2 pts) and guards inspectJobLiveLogs against concurrent clicks', async () => {
    const job = makeJob({ id: 'job-val-only', status: 'running' });
    const history: Record<string, MlMetricPoint[]> = {
      'job-val-only': [
        { step: 10, valLoss: 1.1, ts: 1000 },
        { step: 20, valLoss: 0.8, ts: 2000 }
      ]
    };

    let resolveTasks: ((tasks: TaskRecord[]) => void) | null = null;
    const onFetchJobResults = vi.fn(
      () =>
        new Promise<TaskRecord[]>((resolve) => {
          resolveTasks = resolve;
        })
    );

    globalThis.fetch = vi.fn(async () => {
      const resp: TaskLiveLogsResponse = {
        taskId: 'task-1',
        jobId: 'job-val-only',
        key: 'shard-0',
        status: 'leased',
        live: true,
        sampledAt: 3000,
        stdoutTail: 'ok',
        stderrTail: '',
        logs: []
      };
      return new Response(JSON.stringify(resp), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }) as typeof fetch;

    render(() => (
      <JobsPanel
        jobs={[job]}
        mlMetricsHistory={history}
        coordinatorUrl="http://127.0.0.1:8765"
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={onFetchJobResults}
      />
    ));

    // Inline sparkline renders with valLoss-only >= 2 pts
    const inlineSpark = screen.getByTestId('job-ml-sparkline');
    expect(inlineSpark.querySelector('[data-series="valLoss"]')).toBeInTheDocument();

    // Double-click Live Logs while first fetch is in flight -> only 1 fetch call
    const liveLogsBtn = screen.getByTestId('job-live-logs-btn');
    fireEvent.click(liveLogsBtn);
    expect(liveLogsBtn).toBeDisabled();
    fireEvent.click(liveLogsBtn);
    expect(onFetchJobResults).toHaveBeenCalledTimes(1);

    resolveTasks!([makeTask({ id: 'task-1', jobId: 'job-val-only' })]);
    await waitFor(() => {
      expect(screen.getByTestId('live-telemetry-drawer')).toBeInTheDocument();
      expect(liveLogsBtn).not.toBeDisabled();
    });
  });

  it('FleetRadar applies amber styling to draining workers and FleetPanel/JobsPanel clear inspectedTarget when target disappears', async () => {
    const drainingWorker = makeWorker('wrk-drain', 'Drain-Node', 'draining');
    const [selectedId, setSelectedId] = createSignal<string | null>(null);
    const radarRender = render(() => (
      <FleetRadar
        workers={[drainingWorker]}
        localWorkerId={null}
        selectedWorkerId={selectedId()}
        onSelectWorker={setSelectedId}
      />
    ));

    const radarSvg = radarRender.container.querySelector('[data-testid="fleet-radar"] svg')!;
    expect(radarSvg.getAttribute('aria-label')).toContain('1 draining');

    const node = radarRender.container.querySelector(
      '.tg-radar-node[data-worker-id="wrk-drain"]'
    ) as SVGGElement;
    const statusDot = node.querySelector('circle[cx="8.5"][cy="-8.5"]') as SVGCircleElement;
    expect(statusDot.getAttribute('fill')).toBe('#f59e0b');

    fireEvent.click(node);
    const pill = screen.getByTestId('radar-detail-pill');
    expect(pill.innerHTML).toContain('amber');
    cleanup();

    // inspectedTarget clears in FleetPanel when inspected worker leaves activeWorkers
    globalThis.fetch = vi.fn(async () => {
      return new Response(
        JSON.stringify({
          workerId: 'wrk-live',
          sampledAt: 1000,
          vitals: {
            sampledAt: 1000,
            activeLanes: 1,
            maxLanes: 2,
            tasksPerMin: 1,
            avgTaskMs: 100,
            connectionState: 'connected'
          },
          logs: []
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }) as typeof fetch;

    const [workers, setWorkers] = createSignal<WorkerRecord[]>([
      makeWorker('wrk-live', 'Live-Node', 'online')
    ]);
    render(() => (
      <FleetPanel
        workers={workers()}
        localWorkerId={null}
        connected={true}
        coordinatorUrl="http://127.0.0.1:8765"
      />
    ));

    fireEvent.click(screen.getByTestId('inspect-worker-btn'));
    await waitFor(() => {
      expect(screen.getByTestId('live-telemetry-drawer')).toBeInTheDocument();
    });

    setWorkers([makeWorker('wrk-live', 'Live-Node', 'offline')]);
    await waitFor(() => {
      expect(screen.queryByTestId('live-telemetry-drawer')).not.toBeInTheDocument();
    });
    cleanup();

    // inspectedTarget clears in JobsPanel when inspected job leaves props.jobs
    globalThis.fetch = vi.fn(async () => {
      return new Response(
        JSON.stringify({
          taskId: 'task-1',
          jobId: 'job-gone',
          key: 'shard-0',
          status: 'leased',
          live: true,
          sampledAt: 1000,
          stdoutTail: '',
          stderrTail: '',
          logs: []
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }) as typeof fetch;

    const [jobs, setJobs] = createSignal<JobRecord[]>([makeJob({ id: 'job-gone' })]);
    render(() => (
      <JobsPanel
        jobs={jobs()}
        coordinatorUrl="http://127.0.0.1:8765"
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => [makeTask({ id: 'task-1', jobId: 'job-gone' })])}
      />
    ));

    fireEvent.click(screen.getByTestId('job-live-logs-btn'));
    await waitFor(() => {
      expect(screen.getByTestId('live-telemetry-drawer')).toBeInTheDocument();
    });

    setJobs([]);
    await waitFor(() => {
      expect(screen.queryByTestId('live-telemetry-drawer')).not.toBeInTheDocument();
    });
  });
});
