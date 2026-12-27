// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@solidjs/testing-library';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  DeviceCapabilities,
  GridEvent,
  JobRecord,
  RunnerPerformanceTelemetry,
  TaskLiveLogsResponse,
  TaskRecord,
  WorkerRecord
} from '@tabgrid/protocol';
import { GridClient } from '@tabgrid/engine';
import { App } from '../src/App';
import { FleetPanel } from '../src/components/FleetPanel';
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
  delete document.documentElement.dataset.theme;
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
    cores: 16,
    memoryGb: 64,
    opfs: false,
    wakeLock: false,
    platform: 'windows',
    gpuVendor: 'nvidia',
    gpuRenderer: 'NVIDIA GeForce RTX 4080 SUPER',
    nativeGpuBackends: ['cuda'],
    cpuGflops: 68.4,
    gpuGflops: 46_000,
    commandExec: true,
    tags: [],
    ...overrides
  };
}

function makeWorker(
  id: string,
  name: string,
  status: WorkerRecord['status'] = 'busy'
): WorkerRecord {
  const now = Date.now();
  return {
    id,
    name,
    status,
    capabilities: makeCaps(),
    activeTaskId: 'task-ml-1',
    completedTasks: 3,
    failedTasks: 0,
    lastHeartbeatAt: now - 1_000,
    connectedAt: now - 30_000
  };
}

function makeJob(overrides: Partial<JobRecord> = {}): JobRecord {
  const now = Date.now();
  return {
    id: 'job-ml-1',
    name: 'UniOMR SFT Training',
    status: 'running',
    priority: 10,
    totalTasks: 4,
    pendingTasks: 1,
    leasedTasks: 1,
    completedTasks: 2,
    failedTasks: 0,
    cancelledTasks: 0,
    createdAt: now - 20_000,
    updatedAt: now - 1_000,
    ...overrides
  };
}

function makeTelemetry(overrides: Partial<RunnerPerformanceTelemetry> = {}): RunnerPerformanceTelemetry {
  return {
    sampledAt: Date.now(),
    cpuLoadPct: 45,
    heapUsedMb: 120,
    activeLanes: 1,
    maxLanes: 2,
    tasksPerMin: 2.5,
    avgTaskMs: 1200,
    connectionState: 'connected',
    ...overrides
  };
}

describe('MetricSparkline component', () => {
  it('renders primary and dashed overlay series, custom dimensions, badges, and step/ETA readout', () => {
    const { container } = render(() => (
      <MetricSparkline
        width={260}
        height={68}
        step={420}
        etaMs={95_000}
        series={[
          { label: 'loss', values: [1.45, 0.92, 0.64, Number.NaN, 0.41], color: '#8f9bf8' },
          { label: 'valLoss', values: [1.5, 1.05, 0.72, 0.53], color: '#e0b050', dashed: true }
        ]}
      />
    ));

    const root = screen.getByTestId('metric-sparkline');
    expect(root).toHaveStyle({ width: '260px' });

    const svg = screen.getByTestId('metric-sparkline-svg');
    expect(svg).toHaveAttribute('viewBox', '0 0 260 68');

    const paths = container.querySelectorAll('[data-testid="metric-sparkline-path"]');
    expect(paths).toHaveLength(2);

    const lossPath = container.querySelector('[data-series="loss"]')!;
    const valLossPath = container.querySelector('[data-series="valLoss"]')!;
    expect(lossPath).toHaveAttribute('data-dashed', 'false');
    expect(lossPath).not.toHaveAttribute('stroke-dasharray');
    expect(lossPath.getAttribute('d')).not.toContain('NaN');

    expect(valLossPath).toHaveAttribute('data-dashed', 'true');
    expect(valLossPath).toHaveAttribute('stroke-dasharray', '4 3');
    expect(valLossPath.getAttribute('d')).not.toContain('NaN');

    const badges = screen.getAllByTestId('metric-sparkline-badge');
    expect(badges).toHaveLength(2);
    expect(badges[0]).toHaveTextContent('loss');
    expect(badges[0]).toHaveTextContent('0.410');
    expect(badges[1]).toHaveTextContent('valLoss');
    expect(badges[1]).toHaveTextContent('0.530');

    expect(screen.getByTestId('metric-sparkline-readout')).toHaveTextContent('step 420');
    expect(screen.getByTestId('metric-sparkline-readout')).toHaveTextContent('ETA 1m 35s');
  });

  it('handles constant series and <2 point fallback without NaN coordinates', () => {
    const { container } = render(() => (
      <MetricSparkline
        series={[
          { label: 'loss', values: [0.5, 0.5, 0.5] }
        ]}
      />
    ));
    const lossPath = container.querySelector('[data-series="loss"]')!;
    expect(lossPath.getAttribute('d')).not.toContain('NaN');
  });
});

describe('gridStore ML metrics buffering & worker drain/reload helpers', () => {
  it('buffers up to 120 ML points per job from worker.telemetry, task.progress, and job updates', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] });

    let emitSse: ((ev: GridEvent) => void) | null = null;
    vi.spyOn(GridClient.prototype, 'getSnapshot').mockResolvedValue({
      timestamp: 1_766_754_000_000,
      stats: {
        onlineWorkers: 1,
        busyWorkers: 1,
        totalJobs: 1,
        activeJobs: 1,
        pendingTasks: 0,
        leasedTasks: 1,
        completedTasks: 0,
        failedTasks: 0,
        cancelledTasks: 0
      },
      workers: [makeWorker('wrk-1', 'telkutaga', 'busy')],
      jobs: [makeJob({ id: 'job-ml-1', status: 'running' })],
      recentTasks: [
        {
          id: 'task-ml-1',
          jobId: 'job-ml-1',
          key: 'train-0',
          executor: 'command',
          payload: {},
          assets: [],
          status: 'leased',
          priority: 10,
          attempts: 1,
          maxAttempts: 1,
          timeoutMs: 60_000,
          workerId: 'wrk-1',
          progress: 0.1,
          createdAt: 1_766_754_000_000,
          updatedAt: 1_766_754_000_000
        }
      ]
    });
    vi.spyOn(GridClient.prototype, 'subscribeEvents').mockImplementation((onEvent) => {
      emitSse = onEvent;
      return () => {
        emitSse = null;
      };
    });

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: makeCaps()
    });
    void store.init();
    await Promise.resolve();
    await Promise.resolve();
    expect(emitSse).not.toBeNull();

    // 1. worker.telemetry with goal.metrics
    emitSse!({
      type: 'worker.telemetry',
      timestamp: 1_766_754_001_000,
      data: {
        workerId: 'wrk-1',
        activeTaskId: 'task-ml-1',
        telemetry: makeTelemetry(),
        goal: {
          progress: 0.2,
          metrics: { step: 10, loss: 1.2, valLoss: 1.35, acc: 0.62 }
        }
      }
    });

    // 2. task.progress carrying lastMetrics
    emitSse!({
      type: 'task.progress',
      timestamp: 1_766_754_002_000,
      data: {
        taskId: 'task-ml-1',
        jobId: 'job-ml-1',
        workerId: 'wrk-1',
        progress: 0.3,
        lastMetrics: { step: 20, loss: 0.95, valLoss: 1.05, acc: 0.74 }
      } as GridEvent extends { type: 'task.progress' } ? GridEvent['data'] : never
    });

    // 3. job.updated carrying metadata.lastMetrics
    emitSse!({
      type: 'job.updated',
      timestamp: 1_766_754_003_000,
      data: makeJob({
        id: 'job-ml-1',
        metadata: {
          lastMetrics: { step: 30, loss: 0.71, valLoss: 0.82, acc: 0.81 }
        }
      })
    });

    vi.advanceTimersByTime(60);

    let history = store.mlMetricsHistory()['job-ml-1'];
    expect(history).toHaveLength(3);
    expect(history![0]).toEqual({
      step: 10,
      loss: 1.2,
      valLoss: 1.35,
      acc: 0.62,
      ts: 1_766_754_001_000
    });
    expect(history![2]).toEqual({
      step: 30,
      loss: 0.71,
      valLoss: 0.82,
      acc: 0.81,
      ts: 1_766_754_003_000
    });

    // 4. Push 125 more steps -> capped at 120 most recent points
    for (let i = 1; i <= 125; i += 1) {
      emitSse!({
        type: 'worker.telemetry',
        timestamp: 1_766_754_003_000 + i * 1000,
        data: {
          workerId: 'wrk-1',
          activeTaskId: 'task-ml-1',
          telemetry: makeTelemetry(),
          goal: {
            progress: 0.5,
            metrics: { step: 30 + i, loss: Math.max(0.05, 0.7 - i * 0.004) }
          }
        }
      });
    }
    vi.advanceTimersByTime(60);

    history = store.mlMetricsHistory()['job-ml-1'];
    expect(history).toHaveLength(120);
    expect(history![0]!.step).toBe(36);
    expect(history![119]!.step).toBe(155);

    await store.dispose();
  });

  it('drainWorker calls /api/workers/:id/drain with reload fallback and hardReloadWorker calls /api/workers/reload', async () => {
    window.sessionStorage.setItem('tabgrid.authToken', 'tok-ctrl');
    const calls: Array<{ url: string; method: string; body: unknown; auth: string | null }> = [];
    let drainStatus = 200;

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? 'GET').toUpperCase();
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined;
      const auth = new Headers(init?.headers).get('Authorization');
      calls.push({ url, method, body, auth });

      if (url.includes('/api/snapshot')) {
        return new Response(
          JSON.stringify({
            timestamp: Date.now(),
            stats: {
              onlineWorkers: 1,
              busyWorkers: 0,
              totalJobs: 0,
              activeJobs: 0,
              pendingTasks: 0,
              leasedTasks: 0,
              completedTasks: 0,
              failedTasks: 0,
              cancelledTasks: 0
            },
            workers: [makeWorker('wrk-alpha', 'Alpha-Node', 'online')],
            jobs: [],
            recentTasks: []
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.endsWith('/api/workers/wrk-alpha/drain')) {
        return new Response(JSON.stringify({ ok: drainStatus === 200 }), {
          status: drainStatus,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      if (url.endsWith('/api/workers/reload')) {
        return new Response(JSON.stringify({ ok: true }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      return new Response('{}', { status: 200 });
    }) as typeof fetch;

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: makeCaps()
    });
    await store.init();
    await waitFor(() => {
      expect(store.workers()).toHaveLength(1);
    });

    // Primary drain endpoint succeeds and marks worker draining
    expect(await store.drainWorker('wrk-alpha', true)).toBe(true);
    expect(store.workers()[0]!.status).toBe('draining');
    expect(calls).toContainEqual({
      url: 'http://127.0.0.1:8765/api/workers/wrk-alpha/drain',
      method: 'POST',
      body: { whenIdle: true },
      auth: 'Bearer tok-ctrl'
    });

    // Fallback to /api/workers/reload when /drain returns 404
    calls.length = 0;
    drainStatus = 404;
    expect(await store.drainWorker('wrk-alpha', true)).toBe(true);
    expect(calls.some((c) => c.url.endsWith('/api/workers/wrk-alpha/drain'))).toBe(true);
    expect(calls).toContainEqual({
      url: 'http://127.0.0.1:8765/api/workers/reload',
      method: 'POST',
      body: { workerId: 'wrk-alpha', whenIdle: true },
      auth: 'Bearer tok-ctrl'
    });

    // Hard reload
    calls.length = 0;
    expect(await store.hardReloadWorker('wrk-alpha')).toBe(true);
    expect(calls).toContainEqual({
      url: 'http://127.0.0.1:8765/api/workers/reload',
      method: 'POST',
      body: {
        workerId: 'wrk-alpha',
        mode: 'hard',
        reason: 'operator-hard-reload'
      },
      auth: 'Bearer tok-ctrl'
    });

    await store.dispose();
  });
});

describe('JobsPanel, LiveTelemetryDrawer, FleetPanel, and App wiring', () => {
  it('renders inline MetricSparkline on active ML jobs with >=2 loss points and larger sparkline in LiveTelemetryDrawer', async () => {
    const activeMlJob = makeJob({
      id: 'job-active-ml',
      name: 'Active ML Train',
      status: 'running',
      leasedTasks: 1
    });
    const singlePointJob = makeJob({
      id: 'job-one-point',
      name: 'Warmup ML Train',
      status: 'running'
    });
    const doneMlJob = makeJob({
      id: 'job-done-ml',
      name: 'Finished ML Train',
      status: 'completed',
      pendingTasks: 0,
      leasedTasks: 0,
      completedTasks: 4
    });

    const history: Record<string, MlMetricPoint[]> = {
      'job-active-ml': [
        { step: 10, loss: 0.9, valLoss: 1.0, ts: 1000 },
        { step: 20, loss: 0.65, valLoss: 0.78, ts: 2000 },
        { step: 30, loss: 0.42, valLoss: 0.55, ts: 3000 }
      ],
      'job-one-point': [{ step: 1, loss: 1.1, ts: 1000 }],
      'job-done-ml': [
        { step: 1, loss: 0.8, ts: 1000 },
        { step: 2, loss: 0.3, ts: 2000 }
      ]
    };

    const task: TaskRecord = {
      id: 'task-active-1',
      jobId: 'job-active-ml',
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
      createdAt: Date.now() - 5000,
      updatedAt: Date.now() - 1000
    };

    globalThis.fetch = vi.fn(async () => {
      const resp: TaskLiveLogsResponse = {
        taskId: 'task-active-1',
        jobId: 'job-active-ml',
        key: 'shard-0',
        status: 'leased',
        live: true,
        sampledAt: 4000,
        stdoutTail: 'step 40 loss=0.31',
        stderrTail: '',
        logs: [],
        metrics: { step: 40, loss: 0.31, valLoss: 0.49 },
        goal: { progress: 0.5, etaMs: 30_000, metrics: { step: 40, loss: 0.31, valLoss: 0.49 } }
      };
      return new Response(JSON.stringify(resp), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }) as typeof fetch;

    const { container } = render(() => (
      <JobsPanel
        jobs={[activeMlJob, singlePointJob, doneMlJob]}
        mlMetricsHistory={history}
        coordinatorUrl="http://127.0.0.1:8765"
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => [task])}
      />
    ));

    const activeCard = container.querySelector('[data-job-id="job-active-ml"]') as HTMLElement;
    const inlineSpark = within(activeCard).getByTestId('job-ml-sparkline');
    expect(inlineSpark).toBeInTheDocument();
    expect(within(inlineSpark).getByTestId('metric-sparkline-readout')).toHaveTextContent(
      'step 30'
    );
    expect(inlineSpark.querySelector('[data-series="loss"]')).toBeInTheDocument();
    expect(inlineSpark.querySelector('[data-series="valLoss"]')).toHaveAttribute(
      'data-dashed',
      'true'
    );

    const warmupCard = container.querySelector('[data-job-id="job-one-point"]') as HTMLElement;
    expect(within(warmupCard).queryByTestId('job-ml-sparkline')).not.toBeInTheDocument();

    const doneCard = container.querySelector('[data-job-id="job-done-ml"]') as HTMLElement;
    expect(within(doneCard).queryByTestId('job-ml-sparkline')).not.toBeInTheDocument();

    // Open LiveTelemetryDrawer from active job -> shows larger MetricSparkline with merged live point
    fireEvent.click(within(activeCard).getByTestId('job-live-logs-btn'));
    await waitFor(() => {
      const drawer = screen.getByTestId('live-telemetry-drawer');
      const drawerSpark = within(drawer).getByTestId('live-inspector-sparkline');
      expect(drawerSpark).toBeInTheDocument();
      expect(within(drawerSpark).getByTestId('metric-sparkline-readout')).toHaveTextContent(
        'step 40'
      );
      expect(within(drawerSpark).getByTestId('metric-sparkline-readout')).toHaveTextContent(
        'ETA 30.00 s'
      );
    });
  });

  it('LiveTelemetryDrawer accumulates live telemetry refreshes into MetricSparkline even without pre-seeded history', async () => {
    let call = 0;
    globalThis.fetch = vi.fn(async () => {
      call += 1;
      return new Response(
        JSON.stringify({
          workerId: 'wrk-1',
          sampledAt: 1000 * call,
          vitals: {
            sampledAt: 1000 * call,
            activeLanes: 1,
            maxLanes: 2,
            tasksPerMin: 1,
            avgTaskMs: 1000,
            connectionState: 'connected'
          },
          logs: [],
          metrics: { step: call * 10, loss: 0.95 / call, valLoss: 1.15 / call },
          goal: { progress: 0.25 * call, etaMs: 12_000 }
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }) as typeof fetch;

    render(() => (
      <LiveTelemetryDrawer
        target={{ kind: 'worker', workerId: 'wrk-1', workerName: 'Node-1' }}
        coordinatorUrl="http://127.0.0.1:8765"
        onClose={vi.fn()}
      />
    ));

    await waitFor(() => {
      expect(screen.getByTestId('live-inspector-goal')).toHaveTextContent('loss=0.9500');
    });
    expect(screen.queryByTestId('live-inspector-sparkline')).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId('live-inspector-refresh'));
    await waitFor(() => {
      const spark = screen.getByTestId('live-inspector-sparkline');
      expect(spark).toBeInTheDocument();
      expect(within(spark).getByTestId('metric-sparkline-readout')).toHaveTextContent('step 20');
    });
  });

  it('renders Drain & Hard Reload buttons + draining status pill in FleetPanel and wires through App.tsx', async () => {
    const onDrainWorker = vi.fn(async () => true);
    const onHardReloadWorker = vi.fn(async () => true);

    const onlineWorker = makeWorker('wrk-online', 'RTX-4080S', 'online');
    const drainingWorker = makeWorker('wrk-draining', 'M4-Max', 'draining');

    const { container } = render(() => (
      <FleetPanel
        workers={[onlineWorker, drainingWorker]}
        localWorkerId={null}
        connected={true}
        onDrainWorker={onDrainWorker}
        onHardReloadWorker={onHardReloadWorker}
      />
    ));

    const onlineRow = container.querySelector('tr[data-worker-id="wrk-online"]') as HTMLElement;
    const drainingRow = container.querySelector('tr[data-worker-id="wrk-draining"]') as HTMLElement;

    const drainingPill = within(drainingRow).getByTestId('worker-status-pill');
    expect(drainingPill).toHaveTextContent('draining');
    expect(drainingPill).toHaveAttribute('data-status', 'draining');
    expect(drainingPill.className).toContain('amber');

    const disabledDrainBtn = within(drainingRow).getByTestId('drain-worker-btn');
    expect(disabledDrainBtn).toBeDisabled();
    expect(disabledDrainBtn).toHaveTextContent('Draining');

    const drainBtn = within(onlineRow).getByTestId('drain-worker-btn');
    const reloadBtn = within(onlineRow).getByTestId('hard-reload-worker-btn');
    expect(drainBtn).not.toBeDisabled();
    fireEvent.click(drainBtn);
    await waitFor(() => {
      expect(onDrainWorker).toHaveBeenCalledWith('wrk-online', true);
    });

    fireEvent.click(reloadBtn);
    await waitFor(() => {
      expect(onHardReloadWorker).toHaveBeenCalledWith('wrk-online');
    });

    cleanup();

    // Verify App.tsx end-to-end wiring for Drain & Hard Reload
    const now = Date.now();
    const fetchCalls: Array<{ url: string; method: string; body: unknown }> = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? 'GET').toUpperCase();
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined;
      fetchCalls.push({ url, method, body });

      if (url.includes('/api/snapshot')) {
        return new Response(
          JSON.stringify({
            timestamp: now,
            stats: {
              onlineWorkers: 1,
              busyWorkers: 0,
              totalJobs: 1,
              activeJobs: 1,
              pendingTasks: 0,
              leasedTasks: 1,
              completedTasks: 0,
              failedTasks: 0,
              cancelledTasks: 0
            },
            workers: [makeWorker('wrk-app-1', 'App-Node', 'online')],
            jobs: [
              makeJob({
                id: 'job-app-ml',
                status: 'running',
                metadata: { lastMetrics: { step: 5, loss: 0.7 } }
              })
            ],
            recentTasks: []
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }) as typeof fetch;

    const appRender = render(() => <App />);
    const tablist = screen.getByRole('tablist', { name: /TabGrid Views/i });
    fireEvent.click(within(tablist).getByRole('tab', { name: /Fleet/i }));

    await waitFor(() => {
      expect(
        appRender.container.querySelector('tr[data-worker-id="wrk-app-1"]')
      ).toBeInTheDocument();
    });

    const appRow = appRender.container.querySelector('tr[data-worker-id="wrk-app-1"]') as HTMLElement;
    fireEvent.click(within(appRow).getByTestId('hard-reload-worker-btn'));
    await waitFor(() => {
      expect(fetchCalls).toContainEqual({
        url: 'http://localhost:3000/api/workers/reload',
        method: 'POST',
        body: {
          workerId: 'wrk-app-1',
          mode: 'hard',
          reason: 'operator-hard-reload'
        }
      });
    });

    fireEvent.click(within(appRow).getByTestId('drain-worker-btn'));
    await waitFor(() => {
      expect(
        fetchCalls.some(
          (c) =>
            c.url.endsWith('/api/workers/wrk-app-1/drain') &&
            c.method === 'POST' &&
            JSON.stringify(c.body) === JSON.stringify({ whenIdle: true })
        )
      ).toBe(true);
    });
    await waitFor(() => {
      expect(within(appRow).getByTestId('worker-status-pill')).toHaveTextContent('draining');
    });
  });
});
