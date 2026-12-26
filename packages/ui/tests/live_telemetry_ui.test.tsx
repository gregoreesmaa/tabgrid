// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@solidjs/testing-library';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type {
  DeviceCapabilities,
  JobRecord,
  TaskLiveLogsResponse,
  TaskRecord,
  WorkerLiveTelemetrySnapshot,
  WorkerRecord
} from '@tabgrid/protocol';
import { FleetPanel } from '../src/components/FleetPanel';
import { JobsPanel } from '../src/components/JobsPanel';

const originalFetch = globalThis.fetch;

afterEach(() => {
  cleanup();
  globalThis.fetch = originalFetch;
  vi.useRealTimers();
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

function makeWorker(id: string, name: string): WorkerRecord {
  const now = Date.now();
  return {
    id,
    name,
    status: 'busy',
    capabilities: makeCaps(),
    activeTaskId: 'task-run-1',
    completedTasks: 4,
    failedTasks: 0,
    lastHeartbeatAt: now - 1000,
    connectedAt: now - 30_000
  };
}

function makeJob(): JobRecord {
  const now = Date.now();
  return {
    id: 'job-live-1',
    name: 'train:uniomr',
    status: 'running',
    priority: 10,
    totalTasks: 1,
    pendingTasks: 0,
    leasedTasks: 1,
    completedTasks: 0,
    failedTasks: 0,
    cancelledTasks: 0,
    createdAt: now - 5_000,
    updatedAt: now - 1_000
  };
}

function makeTask(): TaskRecord {
  const now = Date.now();
  return {
    id: 'task-run-1',
    jobId: 'job-live-1',
    key: 'task-0',
    executor: 'command',
    payload: { command: 'python' },
    assets: [],
    status: 'leased',
    priority: 10,
    attempts: 1,
    maxAttempts: 1,
    timeoutMs: 60_000,
    workerId: 'wrk-4080s',
    progress: 0.45,
    createdAt: now - 5_000,
    updatedAt: now - 1_000
  };
}

describe('WebUI On-Demand Live Telemetry & Log Inspector', () => {
  it('opens FleetPanel Inspect drawer on demand, supports manual Refresh and 3s auto-refresh, and stops polling on close', async () => {
    let callCount = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      callCount += 1;
      const url = String(input);
      expect(url).toBe('http://127.0.0.1:8765/api/workers/wrk-4080s/telemetry/live');
      const snap: WorkerLiveTelemetrySnapshot = {
        workerId: 'wrk-4080s',
        sampledAt: 1766754000000 + callCount * 1000,
        activeTaskId: 'task-run-1',
        vitals: {
          sampledAt: 1766754000000,
          cpuLoadPct: 50,
          heapUsedMb: 92,
          rssMb: 210,
          activeLanes: 1,
          maxLanes: 2,
          tasksPerMin: 0.5,
          avgTaskMs: 1200,
          connectionState: 'connected',
          gpu: {
            backend: 'cuda',
            name: 'RTX 4080 SUPER',
            gpuUtilPct: 93,
            vramUsedMb: 11200,
            vramTotalMb: 16384
          },
          childProcess: {
            pid: 9876,
            command: 'python',
            rssMb: 4096,
            cpuPct: 110
          }
        },
        logs: [
          {
            ts: 1766754000000,
            stream: 'stdout',
            level: 'info',
            line: `step=${callCount * 100}/1000 loss=0.25`
          }
        ],
        metrics: { loss: 0.25 },
        goal: { progress: 0.45, stage: 'sft_train', message: 'step=450/1000' }
      };
      return new Response(JSON.stringify(snap), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const worker = makeWorker('wrk-4080s', 'telkutaga');
    render(() => (
      <FleetPanel
        workers={[worker]}
        localWorkerId={null}
        connected={true}
        coordinatorUrl="http://127.0.0.1:8765"
      />
    ));

    // Zero fetch calls before Inspect is clicked!
    expect(fetchMock).not.toHaveBeenCalled();

    const inspectBtn = screen.getByTestId('inspect-worker-btn');
    fireEvent.click(inspectBtn);

    await waitFor(() => {
      expect(screen.getByTestId('live-telemetry-drawer')).toBeInTheDocument();
      expect(screen.getByTestId('live-inspector-logs')).toHaveTextContent(
        'step=100/1000 loss=0.25'
      );
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId('live-inspector-vitals')).toHaveTextContent('93% util');
    expect(screen.getByTestId('live-inspector-vitals')).toHaveTextContent('11200/16384 MiB VRAM');
    expect(screen.getByTestId('live-inspector-vitals')).toHaveTextContent('PID 9876');

    // Manual Refresh button triggers a second fetch.
    fireEvent.click(screen.getByTestId('live-inspector-refresh'));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledTimes(2);
      expect(screen.getByTestId('live-inspector-logs')).toHaveTextContent(
        'step=200/1000 loss=0.25'
      );
    });

    // Enable 3s auto-refresh, advance timer, then close and confirm polling stops immediately!
    vi.useFakeTimers();
    const autoToggle = screen.getByTestId('live-inspector-auto-refresh') as HTMLInputElement;
    fireEvent.click(autoToggle);
    expect(autoToggle.checked).toBe(true);

    await vi.advanceTimersByTimeAsync(3_050);
    expect(fetchMock).toHaveBeenCalledTimes(3);

    fireEvent.click(screen.getByTestId('live-inspector-close'));
    expect(screen.queryByTestId('live-telemetry-drawer')).not.toBeInTheDocument();

    await vi.advanceTimersByTimeAsync(9_000);
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });

  it('opens JobsPanel Live Logs drawer for a running job and displays task logs & errors cleanly', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      expect(url).toBe('http://127.0.0.1:8765/api/tasks/task-run-1/logs/live');
      const res: TaskLiveLogsResponse = {
        taskId: 'task-run-1',
        jobId: 'job-live-1',
        key: 'task-0',
        status: 'leased',
        workerId: 'wrk-4080s',
        live: true,
        sampledAt: 1766754005000,
        stdoutTail: 'TABGRID_METRICS {"step":450,"loss":0.18}',
        stderrTail: 'epoch 3/10',
        logs: [
          {
            ts: 1766754005000,
            stream: 'stdout',
            level: 'info',
            line: 'TABGRID_METRICS {"step":450,"loss":0.18}',
            taskId: 'task-run-1'
          },
          {
            ts: 1766754005100,
            stream: 'stderr',
            level: 'info',
            line: 'epoch 3/10',
            taskId: 'task-run-1'
          }
        ],
        metrics: { step: 450, loss: 0.18 },
        goal: { progress: 0.45, stage: 'train', message: 'step=450/1000' }
      };
      return new Response(JSON.stringify(res), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const job = makeJob();
    const task = makeTask();
    render(() => (
      <JobsPanel
        jobs={[job]}
        coordinatorUrl="http://127.0.0.1:8765"
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => [task])}
      />
    ));

    const liveLogsBtn = screen.getByTestId('job-live-logs-btn');
    fireEvent.click(liveLogsBtn);

    await waitFor(() => {
      const drawer = screen.getByTestId('live-telemetry-drawer');
      expect(within(drawer).getByTestId('live-inspector-logs')).toHaveTextContent('epoch 3/10');
      expect(within(drawer).getByTestId('live-inspector-goal')).toHaveTextContent('45%');
      expect(within(drawer).getByTestId('live-inspector-goal')).toHaveTextContent('loss=0.1800');
    });
  });
});
