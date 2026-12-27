// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@solidjs/testing-library';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DeviceCapabilities, JobRecord, TaskRecord, WorkerRecord } from '@tabgrid/protocol';
import { App } from '../src/App';
import { FleetPanel } from '../src/components/FleetPanel';
import { JobsPanel } from '../src/components/JobsPanel';
import { createGridStore } from '../src/state/gridStore';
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
  vi.restoreAllMocks();
});

function makeCaps(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
    webgpu: false,
    shaderF16: false,
    maxBufferSize: 0,
    wasmSimd: true,
    cores: 8,
    memoryGb: 16,
    opfs: true,
    wakeLock: false,
    platform: 'linux',
    gpuVendor: '',
    gpuRenderer: '',
    npu: false,
    diskQuotaBytes: 20 * 1024 ** 3,
    diskAvailableBytes: 10 * 1024 ** 3,
    cpuGflops: 20,
    gpuGflops: 0,
    tags: [],
    ...overrides
  };
}

function makeWorker(
  id: string,
  name: string,
  status: WorkerRecord['status'],
  lastHeartbeatAt = Date.now() - 5_000
): WorkerRecord {
  return {
    id,
    name,
    status,
    capabilities: makeCaps(),
    completedTasks: 2,
    failedTasks: 0,
    lastHeartbeatAt,
    connectedAt: lastHeartbeatAt - 30_000
  };
}

function makeJob(overrides: Partial<JobRecord> = {}): JobRecord {
  const now = Date.now();
  return {
    id: 'job-default-1',
    name: 'Test Job',
    status: 'running',
    priority: 10,
    totalTasks: 4,
    pendingTasks: 1,
    leasedTasks: 1,
    completedTasks: 1,
    failedTasks: 1,
    cancelledTasks: 0,
    createdAt: now - 10_000,
    updatedAt: now - 500,
    ...overrides
  };
}

function makeTask(overrides: Partial<TaskRecord> = {}): TaskRecord {
  const now = Date.now();
  return {
    id: 'task-1',
    jobId: 'job-default-1',
    key: 'tile-0',
    executor: 'builtin-demo',
    payload: {},
    assets: [],
    status: 'pending',
    priority: 10,
    attempts: 0,
    maxAttempts: 2,
    timeoutMs: 60_000,
    progress: 0,
    createdAt: now - 5_000,
    updatedAt: now - 1_000,
    ...overrides
  };
}

describe('FleetPanel header Prune Offline (N) & App wiring', () => {
  it('renders Prune Offline (N) in FleetPanel header only when offline workers exist and fires onPruneOfflineWorkers', () => {
    const onPruneOfflineWorkers = vi.fn();
    const online = makeWorker('wrk-on', 'Online-Mac', 'online');
    const off1 = makeWorker('wrk-off-1', 'Offline-1', 'offline');
    const off2 = makeWorker('wrk-off-2', 'Offline-2', 'offline');

    const first = render(() => (
      <FleetPanel
        workers={[online]}
        localWorkerId={null}
        connected={true}
        onPruneOfflineWorkers={onPruneOfflineWorkers}
      />
    ));
    expect(screen.queryByTestId('fleet-header-prune-btn')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Prune Offline/i })).not.toBeInTheDocument();
    first.unmount();

    render(() => (
      <FleetPanel
        workers={[online, off1, off2]}
        localWorkerId={null}
        connected={true}
        onPruneOfflineWorkers={onPruneOfflineWorkers}
      />
    ));
    const pruneBtn = screen.getByRole('button', { name: 'Prune Offline (2)' });
    expect(pruneBtn).toBeInTheDocument();
    fireEvent.click(pruneBtn);
    expect(onPruneOfflineWorkers).toHaveBeenCalledTimes(1);
  });

  it('App.tsx wires onPruneOfflineWorkers, onRemoveOfflineWorker, and Clear Completed with Bearer auth', async () => {
    const now = Date.now();
    window.sessionStorage.setItem('tabgrid.authToken', 'app-token-xyz');

    const activeWorker = makeWorker('wrk-live', 'Live-Node', 'online', now - 1_000);
    const offlineA = makeWorker('wrk-off-1', 'Stale-Node-1', 'offline', now - 120_000);
    const offlineB = makeWorker('wrk-off-2', 'Stale-Node-2', 'offline', now - 240_000);

    const runningJob = makeJob({ id: 'job-running', name: 'Active Sweep', status: 'running' });
    const doneJob = makeJob({
      id: 'job-done',
      name: 'Done Sweep',
      status: 'completed',
      pendingTasks: 0,
      leasedTasks: 0,
      completedTasks: 4,
      failedTasks: 0,
      finishedAt: now - 1_000
    });

    const fetchCalls: Array<{ url: string; method: string; auth: string | null }> = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? 'GET').toUpperCase();
      const headers = new Headers(init?.headers);
      fetchCalls.push({ url, method, auth: headers.get('Authorization') });

      if (url.includes('/api/snapshot')) {
        return new Response(
          JSON.stringify({
            timestamp: now,
            stats: {
              onlineWorkers: 1,
              busyWorkers: 0,
              totalJobs: 2,
              activeJobs: 1,
              pendingTasks: 1,
              leasedTasks: 1,
              completedTasks: 5,
              failedTasks: 1,
              cancelledTasks: 0
            },
            workers: [activeWorker, offlineA, offlineB],
            jobs: [runningJob, doneJob],
            recentTasks: []
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.endsWith('/api/workers/wrk-off-1') && method === 'DELETE') {
        return new Response(JSON.stringify({ ok: true, workerId: 'wrk-off-1' }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      if (url.endsWith('/api/workers/prune') && method === 'POST') {
        return new Response(
          JSON.stringify({ ok: true, deletedCount: 1, deletedWorkerIds: ['wrk-off-2'] }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.endsWith('/api/jobs/prune') && method === 'POST') {
        return new Response(
          JSON.stringify({ ok: true, deletedCount: 1, deletedJobIds: ['job-done'] }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      return new Response('{}', { status: 200, headers: { 'Content-Type': 'application/json' } });
    }) as typeof fetch;

    const { container } = render(() => <App />);

    // Wait for snapshot to populate Fleet & Jobs
    const tablist = screen.getByRole('tablist', { name: /TabGrid Views/i });
    const fleetTab = within(tablist).getByRole('tab', { name: /Fleet/i });
    fireEvent.click(fleetTab);

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Prune Offline (2)' })).toBeInTheDocument();
    });

    // Verify onRemoveOfflineWorker wiring via App -> FleetPanel -> gridStore
    fireEvent.click(screen.getByRole('button', { name: /Show offline \(2\)/i }));
    const rowA = container.querySelector('[data-offline-worker-id="wrk-off-1"]') as HTMLElement;
    fireEvent.click(within(rowA).getByRole('button', { name: 'Remove' }));

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Prune Offline (1)' })).toBeInTheDocument();
    });
    expect(
      fetchCalls.some(
        (c) =>
          c.url.endsWith('/api/workers/wrk-off-1') &&
          c.method === 'DELETE' &&
          c.auth === 'Bearer app-token-xyz'
      )
    ).toBe(true);

    // Verify onPruneOfflineWorkers wiring via header button
    fireEvent.click(screen.getByRole('button', { name: 'Prune Offline (1)' }));
    await waitFor(() => {
      expect(screen.queryByRole('button', { name: /Prune Offline/i })).not.toBeInTheDocument();
    });
    expect(
      fetchCalls.some(
        (c) =>
          c.url.endsWith('/api/workers/prune') &&
          c.method === 'POST' &&
          c.auth === 'Bearer app-token-xyz'
      )
    ).toBe(true);

    // Switch to Jobs tab and click Clear Completed -> POST /api/jobs/prune
    fireEvent.click(within(tablist).getByRole('tab', { name: /Jobs/i }));
    const clearBtn = await screen.findByRole('button', { name: 'Clear Completed' });
    fireEvent.click(clearBtn);

    await waitFor(() => {
      expect(screen.queryByText('Done Sweep')).not.toBeInTheDocument();
      expect(screen.getByText('Active Sweep')).toBeInTheDocument();
      expect(screen.queryByRole('button', { name: 'Clear Completed' })).not.toBeInTheDocument();
    });
    expect(
      fetchCalls.some(
        (c) =>
          c.url.endsWith('/api/jobs/prune') &&
          c.method === 'POST' &&
          c.auth === 'Bearer app-token-xyz'
      )
    ).toBe(true);
  });
});

describe('JobsPanel Clear Completed & per-task Cancel / Retry', () => {
  it('shows Clear Completed only when terminal jobs exist and calls onPruneCompletedJobs / /api/jobs/prune', async () => {
    const runningOnly = makeJob({ id: 'job-run', name: 'Running Only', status: 'running' });
    const failedJob = makeJob({ id: 'job-fail', name: 'Failed Job', status: 'failed' });
    const cancelledJob = makeJob({
      id: 'job-cancel',
      name: 'Cancelled Job',
      status: 'cancelled'
    });

    const first = render(() => (
      <JobsPanel
        jobs={[runningOnly]}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => [])}
      />
    ));
    expect(screen.queryByRole('button', { name: 'Clear Completed' })).not.toBeInTheDocument();
    first.unmount();

    const onPruneCompletedJobs = vi.fn();
    const second = render(() => (
      <JobsPanel
        jobs={[runningOnly, failedJob]}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onPruneCompletedJobs={onPruneCompletedJobs}
        onFetchJobResults={vi.fn(async () => [])}
      />
    ));
    fireEvent.click(screen.getByRole('button', { name: 'Clear Completed' }));
    expect(onPruneCompletedJobs).toHaveBeenCalledTimes(1);
    second.unmount();

    // Standalone fallback without onPruneCompletedJobs calls POST /api/jobs/prune directly
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ ok: true, deletedCount: 1 }), { status: 200 }));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    render(() => (
      <JobsPanel
        jobs={[cancelledJob]}
        coordinatorUrl="http://127.0.0.1:8765"
        authToken="standalone-tok"
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => [])}
      />
    ));

    fireEvent.click(screen.getByRole('button', { name: 'Clear Completed' }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledTimes(1);
    });
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('http://127.0.0.1:8765/api/jobs/prune');
    expect(init.method).toBe('POST');
    expect(new Headers(init.headers).get('Authorization')).toBe('Bearer standalone-tok');
  });

  it('renders per-task Cancel and Retry buttons cleanly in expanded JobsPanel results and wires callbacks', async () => {
    const job = makeJob({ id: 'job-tasks-1', name: 'Task Control Job', status: 'running' });
    const tasks: TaskRecord[] = [
      makeTask({ id: 't-pending', jobId: 'job-tasks-1', key: 'shard-pending', status: 'pending' }),
      makeTask({ id: 't-leased', jobId: 'job-tasks-1', key: 'shard-leased', status: 'leased' }),
      makeTask({
        id: 't-failed',
        jobId: 'job-tasks-1',
        key: 'shard-failed',
        status: 'failed',
        error: 'OOM'
      }),
      makeTask({
        id: 't-cancelled',
        jobId: 'job-tasks-1',
        key: 'shard-cancelled',
        status: 'cancelled',
        checkpoint: {
          taskId: 't-cancelled',
          jobId: 'job-tasks-1',
          workerId: 'wrk-1',
          seq: 2,
          progress: 0.4,
          state: {},
          savedAt: Date.now()
        }
      }),
      makeTask({
        id: 't-completed',
        jobId: 'job-tasks-1',
        key: 'shard-done',
        status: 'completed',
        progress: 1
      })
    ];

    const onCancelTask = vi.fn(async () => true);
    const onRetryTask = vi.fn(async () => true);
    const onFetchJobResults = vi.fn(async () => tasks);

    const { container } = render(() => (
      <JobsPanel
        jobs={[job]}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onCancelTask={onCancelTask}
        onRetryTask={onRetryTask}
        onFetchJobResults={onFetchJobResults}
      />
    ));

    fireEvent.click(screen.getByRole('button', { name: 'View Results' }));

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Cancel task shard-pending' })).toBeInTheDocument();
    });

    // Pending and leased have Cancel, not Retry
    const pendingRow = container.querySelector('[data-task-id="t-pending"]') as HTMLElement;
    expect(within(pendingRow).getByRole('button', { name: 'Cancel task shard-pending' })).toBeInTheDocument();
    expect(within(pendingRow).queryByRole('button', { name: /Retry/i })).not.toBeInTheDocument();

    const leasedRow = container.querySelector('[data-task-id="t-leased"]') as HTMLElement;
    expect(within(leasedRow).getByRole('button', { name: 'Cancel task shard-leased' })).toBeInTheDocument();
    expect(within(leasedRow).getByTestId('task-live-logs-btn')).toBeInTheDocument();

    // Failed and cancelled (including checkpointed) have Retry, not Cancel
    const failedRow = container.querySelector('[data-task-id="t-failed"]') as HTMLElement;
    expect(within(failedRow).getByRole('button', { name: 'Retry task shard-failed' })).toBeInTheDocument();
    expect(within(failedRow).queryByRole('button', { name: /Cancel/i })).not.toBeInTheDocument();

    const cancelledRow = container.querySelector('[data-task-id="t-cancelled"]') as HTMLElement;
    expect(within(cancelledRow).getByRole('button', { name: 'Retry task shard-cancelled' })).toBeInTheDocument();

    // Completed non-checkpointed task does not clutter actionable rows
    expect(container.querySelector('[data-task-id="t-completed"]')).toBeNull();

    // Job-level Cancel button remains unambiguously selectable
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeInTheDocument();

    fireEvent.click(within(pendingRow).getByRole('button', { name: 'Cancel task shard-pending' }));
    await waitFor(() => {
      expect(onCancelTask).toHaveBeenCalledWith('t-pending', 'job-tasks-1');
    });

    fireEvent.click(within(failedRow).getByRole('button', { name: 'Retry task shard-failed' }));
    await waitFor(() => {
      expect(onRetryTask).toHaveBeenCalledWith('t-failed', 'job-tasks-1');
    });
  });

  it('gridStore pruneCompletedJobs, cancelTask, and retryTask handle success, 404, and network errors cleanly', async () => {
    window.sessionStorage.setItem('tabgrid.authToken', 'store-tok');
    const now = Date.now();
    const jobRun = makeJob({ id: 'job-r', status: 'running' });
    const jobDone = makeJob({ id: 'job-d', status: 'completed' });

    let mode: 'ok' | '404' | 'network' = 'ok';
    const calls: Array<{ url: string; method: string; auth: string | null }> = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? 'GET').toUpperCase();
      calls.push({ url, method, auth: new Headers(init?.headers).get('Authorization') });

      if (url.includes('/api/snapshot')) {
        return new Response(
          JSON.stringify({
            timestamp: now,
            stats: {
              onlineWorkers: 0,
              busyWorkers: 0,
              totalJobs: 2,
              activeJobs: 1,
              pendingTasks: 1,
              leasedTasks: 1,
              completedTasks: 2,
              failedTasks: 0,
              cancelledTasks: 0
            },
            workers: [],
            jobs: [jobRun, jobDone],
            recentTasks: []
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (mode === '404') {
        return new Response('Not Found', { status: 404 });
      }
      if (mode === 'network') {
        throw new Error('Network down');
      }
      if (url.endsWith('/api/jobs/prune')) {
        return new Response(
          JSON.stringify({ ok: true, deletedCount: 1, deletedJobIds: ['job-d'] }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.endsWith('/api/tasks/t-1/cancel') || url.endsWith('/api/tasks/t-2/retry')) {
        return new Response(JSON.stringify({ ok: true, job: jobRun }), {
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
      expect(store.jobs()).toHaveLength(2);
    });

    expect(await store.pruneCompletedJobs()).toBe(true);
    expect(store.jobs().map((j) => j.id)).toEqual(['job-r']);

    expect(await store.cancelTask('t-1', 'job-r')).toBe(true);
    expect(await store.retryTask('t-2', 'job-r')).toBe(true);

    expect(calls).toContainEqual({
      url: 'http://127.0.0.1:8765/api/jobs/prune',
      method: 'POST',
      auth: 'Bearer store-tok'
    });
    expect(calls).toContainEqual({
      url: 'http://127.0.0.1:8765/api/tasks/t-1/cancel',
      method: 'POST',
      auth: 'Bearer store-tok'
    });
    expect(calls).toContainEqual({
      url: 'http://127.0.0.1:8765/api/tasks/t-2/retry',
      method: 'POST',
      auth: 'Bearer store-tok'
    });

    mode = '404';
    expect(await store.pruneCompletedJobs()).toBe(false);
    expect(await store.cancelTask('t-1', 'job-r')).toBe(false);
    expect(await store.retryTask('t-2', 'job-r')).toBe(false);

    mode = 'network';
    expect(await store.pruneCompletedJobs()).toBe(false);
    expect(await store.cancelTask('t-1', 'job-r')).toBe(false);
    expect(await store.retryTask('t-2', 'job-r')).toBe(false);

    await store.dispose();
  });
});
