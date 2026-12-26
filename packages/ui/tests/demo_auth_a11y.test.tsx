// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@solidjs/testing-library';
import { createSignal } from 'solid-js';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { VolunteerNode } from '@tabgrid/engine';
import type {
  DeviceCapabilities,
  JobRecord,
  MetricsSnapshot,
  TaskRecord,
  WorkerRecord
} from '@tabgrid/protocol';
import { App } from '../src/App';
import { FleetPanel } from '../src/components/FleetPanel';
import { JobsPanel } from '../src/components/JobsPanel';
import { ObservabilityPanel } from '../src/components/ObservabilityPanel';
import { TerminalJoinCard } from '../src/components/TerminalJoinCard';
import { VolunteerHero } from '../src/components/VolunteerHero';
import { createGridStore } from '../src/state/gridStore';
import { resetDiagnosticsLimiter } from '../src/utils/diagnostics';

const originalFetch = globalThis.fetch;
const originalEventSource = globalThis.EventSource;
const originalMatchMedia = window.matchMedia;
const originalInnerWidth = window.innerWidth;

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  globalThis.fetch = originalFetch;
  globalThis.EventSource = originalEventSource;
  window.matchMedia = originalMatchMedia;
  Object.defineProperty(window, 'innerWidth', {
    configurable: true,
    writable: true,
    value: originalInnerWidth
  });
  window.localStorage.clear();
  window.sessionStorage.clear();
  delete document.documentElement.dataset.theme;
  document.head.querySelectorAll('meta[data-test-theme-meta="1"]').forEach((el) => el.remove());
  resetDiagnosticsLimiter();
  vi.restoreAllMocks();
});

const SAMPLE_CAPS: DeviceCapabilities = {
  webgpu: true,
  shaderF16: true,
  maxBufferSize: 512 * 1024 * 1024,
  wasmSimd: true,
  cores: 8,
  memoryGb: 16,
  opfs: true,
  wakeLock: true,
  platform: 'macos',
  gpuVendor: 'apple',
  gpuRenderer: 'Apple M2',
  npu: false,
  diskQuotaBytes: 10 * 1024 ** 3,
  diskAvailableBytes: 6 * 1024 ** 3,
  cpuGflops: 42.0,
  gpuGflops: 1800,
  tags: ['gpu']
};

const SAMPLE_WORKERS: WorkerRecord[] = [
  {
    id: 'worker-alpha-001',
    name: 'Alpha Studio',
    status: 'online',
    capabilities: SAMPLE_CAPS,
    completedTasks: 5,
    failedTasks: 0,
    lastHeartbeatAt: Date.now() - 1_500,
    connectedAt: Date.now() - 60_000
  },
  {
    id: 'worker-beta-002',
    name: 'Beta Deck',
    status: 'busy',
    capabilities: { ...SAMPLE_CAPS, npu: true, npuBackend: 'webnn-npu' },
    activeTaskId: 'task-9',
    completedTasks: 3,
    failedTasks: 0,
    lastHeartbeatAt: Date.now() - 2_000,
    connectedAt: Date.now() - 30_000
  }
];

const SAMPLE_JOB: JobRecord = {
  id: 'job-demo-1234',
  name: 'Mandelbrot Mosaic (8 tiles)',
  description: 'Demo fractal job',
  status: 'pending',
  priority: 10,
  totalTasks: 8,
  pendingTasks: 8,
  leasedTasks: 0,
  completedTasks: 0,
  failedTasks: 0,
  cancelledTasks: 0,
  createdAt: Date.now() - 1_000,
  updatedAt: Date.now() - 1_000
};

const SAMPLE_METRICS: MetricsSnapshot = {
  generatedAt: Date.now(),
  since: Date.now() - 3_600_000,
  until: Date.now(),
  summary: {
    totalExecutions: 10,
    completed: 10,
    failed: 0,
    expired: 0,
    successRate: 1,
    totalComputeMs: 1200,
    avgMs: 120,
    p50Ms: 110,
    p95Ms: 210,
    tasksPerMin: 12
  },
  devices: [
    {
      workerId: 'worker-alpha-001',
      workerName: 'Alpha Studio',
      platform: 'macos',
      gpuRenderer: 'Apple M2',
      completed: 10,
      failed: 0,
      expired: 0,
      successRate: 1,
      totalComputeMs: 1200,
      avgMs: 120,
      p50Ms: 110,
      p95Ms: 210,
      minMs: 80,
      maxMs: 240,
      tasksPerMin: 12,
      shareOfWorkPct: 100,
      firstSeenAt: Date.now() - 60_000,
      lastActiveAt: Date.now() - 1_000
    }
  ],
  executors: [],
  timeline: [],
  recent: []
};

function makeEmptySnapshotBody() {
  return JSON.stringify({
    timestamp: Date.now(),
    stats: {
      onlineWorkers: 0,
      busyWorkers: 0,
      totalJobs: 0,
      activeJobs: 0,
      pendingTasks: 0,
      leasedTasks: 0,
      completedTasks: 0,
      failedTasks: 0,
      cancelledTasks: 0
    },
    workers: [],
    jobs: [],
    recentTasks: []
  });
}

function createMockEventSourceTracker() {
  const urls: string[] = [];
  const instances: Array<{
    url: string;
    onopen: (() => void) | null;
    onmessage: ((ev: MessageEvent) => void) | null;
    onerror: (() => void) | null;
    close: () => void;
  }> = [];

  class MockES {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSED = 2;
    readyState = 1;
    url: string;
    onopen: (() => void) | null = null;
    onmessage: ((ev: MessageEvent) => void) | null = null;
    onerror: (() => void) | null = null;
    constructor(url: string | URL) {
      this.url = String(url);
      urls.push(this.url);
      instances.push(this);
    }
    addEventListener() {}
    removeEventListener() {}
    close() {
      this.readyState = 2;
    }
  }

  globalThis.EventSource = MockES as unknown as typeof EventSource;
  return { urls, instances };
}

function createHeroProps(overrides: Partial<Parameters<typeof VolunteerHero>[0]> = {}) {
  return {
    status: 'idle' as const,
    workerId: null,
    deviceName: 'TestDevice',
    concurrency: 2,
    wakeLockEnabled: false,
    wakeLockSupported: false,
    wakeLockActive: false,
    tagsInput: '',
    coordinatorUrl: 'http://127.0.0.1:8765',
    activeTasks: [],
    completedCount: 0,
    failedCount: 0,
    avgDurationMs: null,
    errorMessage: null,
    onDeviceNameChange: vi.fn(),
    onConcurrencyChange: vi.fn(),
    onWakeLockToggle: vi.fn(),
    onTagsInputChange: vi.fn(),
    onCoordinatorUrlApply: vi.fn(),
    onRunDemo: vi.fn(),
    onSubscribe: vi.fn(),
    onPause: vi.fn(),
    onResume: vi.fn(),
    onDrain: vi.fn(),
    onStop: vi.fn(),
    ...overrides
  };
}

describe('Run Demo Job CTA & auto-subscribe lifecycle', () => {
  it('controls VolunteerHero run-demo-cta visibility and disabled state across lifecycle edge cases', () => {
    const first = render(() =>
      <VolunteerHero
        {...createHeroProps({
          status: 'online',
          workerId: 'w-online',
          hasJobs: false,
          completedCount: 2
        })}
      />
    );
    expect(screen.getByTestId('run-demo-cta')).toBeEnabled();
    first.unmount();

    const busy = render(() =>
      <VolunteerHero
        {...createHeroProps({
          status: 'busy',
          workerId: 'w-busy',
          hasJobs: false,
          completedCount: 0
        })}
      />
    );
    expect(screen.queryByTestId('run-demo-cta')).not.toBeInTheDocument();
    busy.unmount();

    const paused = render(() =>
      <VolunteerHero
        {...createHeroProps({
          status: 'paused',
          workerId: 'w-paused',
          hasJobs: false,
          completedCount: 0
        })}
      />
    );
    expect(screen.queryByTestId('run-demo-cta')).not.toBeInTheDocument();
    paused.unmount();

    const doneWithJobs = render(() =>
      <VolunteerHero
        {...createHeroProps({
          status: 'online',
          workerId: 'w-done',
          hasJobs: true,
          completedCount: 1
        })}
      />
    );
    expect(screen.queryByTestId('run-demo-cta')).not.toBeInTheDocument();
    doneWithJobs.unmount();

    render(() =>
      <VolunteerHero
        {...createHeroProps({
          status: 'idle',
          hasJobs: false,
          completedCount: 0,
          demoBusy: true
        })}
      />
    );
    expect(screen.getByTestId('run-demo-cta')).toBeDisabled();
  });

  it('auto-subscribes once when idle, avoids duplicate-subscribe when online/busy, and resumes when paused', async () => {
    let createdJobCount = 0;
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/api/jobs') && init?.method === 'POST') {
        createdJobCount += 1;
        return new Response(
          JSON.stringify({
            job: { ...SAMPLE_JOB, id: `job-demo-${createdJobCount}` },
            tasks: []
          }),
          { status: 201, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.includes('/api/snapshot')) {
        return new Response(makeEmptySnapshotBody(), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      return new Response('{}', { status: 200 });
    }) as typeof fetch;

    const listeners = new Set<
      (state: string, snapshot: ReturnType<VolunteerNode['getSnapshot']>) => void
    >();
    let currentState: 'idle' | 'running' | 'paused' = 'idle';
    const emitSnapshot = () => {
      const snap = {
        state: currentState,
        worker: currentState === 'idle' ? null : SAMPLE_WORKERS[0]!,
        capabilities: SAMPLE_CAPS,
        activeTasks: [],
        telemetry: { completed: 0, failed: 0, avgMs: 0, samples: [] },
        wakeLockActive: false,
        lastError: null,
        reconnectAttempts: 0
      } as unknown as ReturnType<VolunteerNode['getSnapshot']>;
      for (const listener of listeners) {
        listener(currentState, snap);
      }
    };

    vi.spyOn(VolunteerNode.prototype, 'onStateChange').mockImplementation((listener) => {
      listeners.add(listener as never);
      return () => {
        listeners.delete(listener as never);
      };
    });
    const subscribeSpy = vi
      .spyOn(VolunteerNode.prototype, 'subscribe')
      .mockImplementation(async () => {
        currentState = 'running';
        emitSnapshot();
        return SAMPLE_WORKERS[0]!;
      });
    const pauseSpy = vi
      .spyOn(VolunteerNode.prototype, 'pause')
      .mockImplementation(() => {
        currentState = 'paused';
        emitSnapshot();
      });
    const resumeSpy = vi
      .spyOn(VolunteerNode.prototype, 'resume')
      .mockImplementation(async () => {
        currentState = 'running';
        emitSnapshot();
      });
    vi.spyOn(VolunteerNode.prototype, 'stopNow').mockResolvedValue();

    const store = createGridStore({ initialCoordinatorUrl: 'http://127.0.0.1:8765' });

    // 1. Idle -> auto-subscribes once and enqueues demo job
    await store.launchDemoJob('mandelbrot', { autoSubscribeIfIdle: true });
    expect(subscribeSpy).toHaveBeenCalledTimes(1);
    expect(createdJobCount).toBe(1);
    expect(store.nodeStatus()).toBe('online');
    expect(store.jobs()).toHaveLength(1);

    // 2. Already online -> does NOT duplicate-subscribe, still enqueues job
    await store.launchDemoJob('mandelbrot', { autoSubscribeIfIdle: true });
    expect(subscribeSpy).toHaveBeenCalledTimes(1);
    expect(createdJobCount).toBe(2);

    // 3. Paused -> calls resume() without calling subscribe() again
    store.pause();
    expect(pauseSpy).toHaveBeenCalledTimes(1);
    expect(store.nodeStatus()).toBe('paused');
    await store.launchDemoJob('matmul', { autoSubscribeIfIdle: true });
    expect(resumeSpy).toHaveBeenCalledTimes(1);
    expect(subscribeSpy).toHaveBeenCalledTimes(1);
    expect(createdJobCount).toBe(3);

    await store.dispose();
  });

  it('aborts demo job enqueue if auto-subscribe fails', async () => {
    const postSpy = vi.fn();
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/api/jobs') && init?.method === 'POST') {
        postSpy();
      }
      return new Response(makeEmptySnapshotBody(), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }) as typeof fetch;

    vi.spyOn(VolunteerNode.prototype, 'subscribe').mockRejectedValue(
      new Error('Coordinator refused worker')
    );
    vi.spyOn(VolunteerNode.prototype, 'stopNow').mockResolvedValue();

    const store = createGridStore({ initialCoordinatorUrl: 'http://127.0.0.1:8765' });
    await store.launchDemoJob('mandelbrot', { autoSubscribeIfIdle: true });

    expect(store.nodeStatus()).toBe('error');
    expect(postSpy).not.toHaveBeenCalled();
    await store.dispose();
  });

  it('clicks run-demo-cta in App when idle, auto-subscribes + enqueues, and hides CTA once job completes', async () => {
    const esTracker = createMockEventSourceTracker();
    let jobPosted = false;
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/api/jobs') && init?.method === 'POST') {
        jobPosted = true;
        return new Response(JSON.stringify({ job: SAMPLE_JOB, tasks: [] }), {
          status: 201,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      if (url.includes('/api/snapshot')) {
        return new Response(makeEmptySnapshotBody(), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      return new Response('{}', { status: 200 });
    }) as typeof fetch;

    const listeners = new Set<
      (state: string, snapshot: ReturnType<VolunteerNode['getSnapshot']>) => void
    >();
    const emitNodeSnap = (state: 'running', completed: number) => {
      const snap = {
        state,
        worker: SAMPLE_WORKERS[0]!,
        capabilities: SAMPLE_CAPS,
        activeTasks: [],
        telemetry: { completed, failed: 0, avgMs: completed > 0 ? 95 : 0, samples: [] },
        wakeLockActive: false,
        lastError: null,
        reconnectAttempts: 0
      } as unknown as ReturnType<VolunteerNode['getSnapshot']>;
      for (const listener of listeners) {
        listener(state, snap);
      }
    };

    vi.spyOn(VolunteerNode.prototype, 'onStateChange').mockImplementation((listener) => {
      listeners.add(listener as never);
      return () => listeners.delete(listener as never);
    });
    const subscribeSpy = vi
      .spyOn(VolunteerNode.prototype, 'subscribe')
      .mockImplementation(async () => {
        emitNodeSnap('running', 0);
        return SAMPLE_WORKERS[0]!;
      });
    vi.spyOn(VolunteerNode.prototype, 'stopNow').mockResolvedValue();

    render(() => <App />);
    expect(esTracker.instances.length).toBeGreaterThanOrEqual(1);

    const cta = screen.getByTestId('run-demo-cta');
    fireEvent.click(cta);

    await waitFor(() => {
      expect(subscribeSpy).toHaveBeenCalledTimes(1);
      expect(jobPosted).toBe(true);
    });

    // Simulate first completed task on the local node while job is recorded -> CTA hides
    emitNodeSnap('running', 1);
    await waitFor(() => {
      expect(screen.queryByTestId('run-demo-cta')).not.toBeInTheDocument();
    });
  });
});

describe('JobsPanel zero-worker status banner', () => {
  it('renders role="status" banner only when onlineWorkerCount === 0 and hides when >= 1 or undefined', () => {
    const [onlineCount, setOnlineCount] = createSignal<number | undefined>(0);
    render(() => (
      <JobsPanel
        jobs={[]}
        onlineWorkerCount={onlineCount()}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => [])}
      />
    ));

    const banner = screen.getByText(/No online workers connected yet/i);
    expect(banner).toHaveAttribute('role', 'status');

    setOnlineCount(1);
    expect(screen.queryByText(/No online workers connected yet/i)).not.toBeInTheDocument();

    setOnlineCount(3);
    expect(screen.queryByText(/No online workers connected yet/i)).not.toBeInTheDocument();

    setOnlineCount(undefined);
    expect(screen.queryByText(/No online workers connected yet/i)).not.toBeInTheDocument();

    setOnlineCount(0);
    expect(screen.getByText(/No online workers connected yet/i)).toBeInTheDocument();
  });
});

describe('Access Token sessionStorage persistence, Bearer auth, and SSE ?token=', () => {
  it('loads pre-existing sessionStorage token on boot and attaches Bearer to all direct fetch calls', async () => {
    window.sessionStorage.setItem('tabgrid.authToken', 'boot-token-xyz');
    const esTracker = createMockEventSourceTracker();
    const recordedRequests: Array<{ url: string; auth: string | null }> = [];

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const headers = new Headers(init?.headers);
      recordedRequests.push({ url, auth: headers.get('Authorization') });
      if (url.includes('/api/metrics')) {
        return new Response(JSON.stringify(SAMPLE_METRICS), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      if (url.includes('/api/diagnostics')) {
        return new Response(JSON.stringify({ events: [] }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      if (url.endsWith('/api/jobs/job-demo-1234/cancel')) {
        return new Response(
          JSON.stringify({ job: { ...SAMPLE_JOB, status: 'cancelled' } }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.endsWith('/api/jobs/job-demo-1234')) {
        return new Response(JSON.stringify({ tasks: [] as TaskRecord[] }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      if (url.endsWith('/api/jobs') && init?.method === 'POST') {
        return new Response(JSON.stringify({ job: SAMPLE_JOB, tasks: [] }), {
          status: 201,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      return new Response(makeEmptySnapshotBody(), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }) as typeof fetch;

    const store = createGridStore({ initialCoordinatorUrl: 'http://127.0.0.1:8765' });
    expect(store.authToken()).toBe('boot-token-xyz');

    await store.init();
    expect(esTracker.urls.some((u) => u.includes('/api/events?token=boot-token-xyz'))).toBe(true);

    await store.fetchMetrics();
    await store.fetchDiagnostics();
    await store.fetchJobResults('job-demo-1234');
    await store.cancelJob('job-demo-1234');
    await store.enqueueJob({
      name: 'Auth Job',
      tasks: [{ key: 't1', executor: 'builtin-demo', payload: {} }]
    });

    const apiCalls = recordedRequests.filter((r) => r.url.includes('/api/'));
    expect(apiCalls.length).toBeGreaterThanOrEqual(6);
    for (const call of apiCalls) {
      expect(call.auth).toBe('Bearer boot-token-xyz');
    }

    // Clearing via whitespace-only token removes sessionStorage and strips Bearer + ?token=
    await store.applyAuthToken('   ');
    expect(window.sessionStorage.getItem('tabgrid.authToken')).toBeNull();
    expect(store.authToken()).toBe('');

    const lastEsUrl = esTracker.urls[esTracker.urls.length - 1]!;
    expect(lastEsUrl).toContain('/api/events');
    expect(lastEsUrl).not.toContain('token=');

    recordedRequests.length = 0;
    await store.fetchMetrics();
    await store.fetchJobResults('job-demo-1234');
    for (const call of recordedRequests) {
      expect(call.auth).toBeNull();
    }

    await store.dispose();
  });

  it('re-subscribes automatically only when already subscribed upon token change, and persists via App UI', async () => {
    window.sessionStorage.setItem('tabgrid.authToken', 'initial-ui-tok');
    const esTracker = createMockEventSourceTracker();
    globalThis.fetch = vi.fn(async () => {
      return new Response(makeEmptySnapshotBody(), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }) as typeof fetch;

    const subscribeSpy = vi
      .spyOn(VolunteerNode.prototype, 'subscribe')
      .mockResolvedValue(SAMPLE_WORKERS[0]!);
    vi.spyOn(VolunteerNode.prototype, 'stopNow').mockResolvedValue();

    // Verify App renders preloaded token in VolunteerHero settings and updates on submit
    const app = render(() => <App />);
    const settingsSummary = screen
      .getByText(/Settings & Live Telemetry/i)
      .closest('summary') as HTMLElement;
    fireEvent.click(settingsSummary);
    await waitFor(() => {
      expect(settingsSummary).toHaveAttribute('aria-expanded', 'true');
    });

    const tokenInput = await screen.findByLabelText('Access Token');
    expect((tokenInput as HTMLInputElement).value).toBe('initial-ui-tok');

    const saveTokenBtn = await screen.findByRole('button', { name: 'Save Token' });
    fireEvent.input(tokenInput, { target: { value: 'updated-ui-tok' } });
    fireEvent.click(saveTokenBtn);

    await waitFor(() => {
      expect(window.sessionStorage.getItem('tabgrid.authToken')).toBe('updated-ui-tok');
    });
    expect(subscribeSpy).not.toHaveBeenCalled();

    // Clear token through form
    fireEvent.input(tokenInput, { target: { value: '' } });
    fireEvent.click(saveTokenBtn);
    await waitFor(() => {
      expect(window.sessionStorage.getItem('tabgrid.authToken')).toBeNull();
    });
    expect(esTracker.urls[esTracker.urls.length - 1]).not.toContain('token=');
    app.unmount();

    // Verify subscribed store re-subscribes on token rotation
    const store = createGridStore({ initialCoordinatorUrl: 'http://127.0.0.1:8765' });
    const listeners = new Set<
      (state: string, snapshot: ReturnType<VolunteerNode['getSnapshot']>) => void
    >();
    vi.spyOn(VolunteerNode.prototype, 'onStateChange').mockImplementation((listener) => {
      listeners.add(listener as never);
      return () => listeners.delete(listener as never);
    });
    subscribeSpy.mockImplementation(async () => {
      const snap = {
        state: 'running',
        worker: SAMPLE_WORKERS[0]!,
        capabilities: SAMPLE_CAPS,
        activeTasks: [],
        telemetry: { completed: 0, failed: 0, avgMs: 0, samples: [] },
        wakeLockActive: false,
        lastError: null,
        reconnectAttempts: 0
      } as unknown as ReturnType<VolunteerNode['getSnapshot']>;
      for (const listener of listeners) {
        listener('running', snap);
      }
      return SAMPLE_WORKERS[0]!;
    });

    await store.subscribe();
    expect(subscribeSpy).toHaveBeenCalledTimes(1);
    await store.applyAuthToken('rotated-tok');
    expect(subscribeSpy).toHaveBeenCalledTimes(2);
    await store.dispose();
  });
});

describe('Keyboard accessibility, ARIA contracts, theme-color, and drawer collapse sync', () => {
  it('supports ArrowRight/ArrowLeft/Home/End roving tabIndex and focus movement on desktop and mobile tablists', async () => {
    createMockEventSourceTracker();
    globalThis.fetch = vi.fn(async () => {
      return new Response(makeEmptySnapshotBody(), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }) as typeof fetch;

    render(() => <App />);

    const desktopList = screen.getByRole('tablist', { name: 'TabGrid Views' });
    const desktopTabs = within(desktopList).getAllByRole('tab');
    expect(desktopTabs.map((t) => t.getAttribute('tabindex'))).toEqual(['0', '-1', '-1', '-1']);

    desktopTabs[0]!.focus();
    fireEvent.keyDown(desktopList, { key: 'ArrowRight' });
    expect(desktopTabs[1]).toHaveAttribute('aria-selected', 'true');
    expect(desktopTabs.map((t) => t.getAttribute('tabindex'))).toEqual(['-1', '0', '-1', '-1']);
    expect(document.activeElement).toBe(desktopTabs[1]);

    fireEvent.keyDown(desktopList, { key: 'End' });
    await waitFor(() => {
      expect(desktopTabs[3]).toHaveAttribute('aria-selected', 'true');
    });
    expect(desktopTabs.map((t) => t.getAttribute('tabindex'))).toEqual(['-1', '-1', '-1', '0']);
    expect(document.activeElement).toBe(desktopTabs[3]);

    // ArrowRight from last wraps to first
    fireEvent.keyDown(desktopList, { key: 'ArrowRight' });
    expect(desktopTabs[0]).toHaveAttribute('aria-selected', 'true');
    expect(document.activeElement).toBe(desktopTabs[0]);

    // ArrowLeft from first wraps to last
    fireEvent.keyDown(desktopList, { key: 'ArrowLeft' });
    expect(desktopTabs[3]).toHaveAttribute('aria-selected', 'true');
    expect(document.activeElement).toBe(desktopTabs[3]);

    // Home returns to first tab
    fireEvent.keyDown(desktopList, { key: 'Home' });
    expect(desktopTabs[0]).toHaveAttribute('aria-selected', 'true');
    expect(document.activeElement).toBe(desktopTabs[0]);

    // Mobile tablist shares roving tabIndex & keyboard navigation
    const mobileList = screen.getByRole('tablist', { name: 'TabGrid Mobile Views' });
    const mobileTabs = within(mobileList).getAllByRole('tab');
    fireEvent.keyDown(mobileList, { key: 'ArrowRight' });
    expect(mobileTabs[1]).toHaveAttribute('aria-selected', 'true');
    expect(mobileTabs.map((t) => t.getAttribute('tabindex'))).toEqual(['-1', '0', '-1', '-1']);
    expect(document.activeElement).toBe(mobileTabs[1]);
  });

  it('toggles FleetPanel Topology Radar aria-expanded/aria-controls, keyboard row selection, and responsive KPI grid', () => {
    Object.defineProperty(window, 'innerWidth', {
      configurable: true,
      writable: true,
      value: 375
    });

    const mobileFleet = render(() => (
      <FleetPanel workers={SAMPLE_WORKERS} localWorkerId="worker-alpha-001" connected={true} />
    ));

    // Mobile starts with radar collapsed
    const mobileToggle = screen.getByRole('button', { name: /Topology Radar/i });
    expect(mobileToggle).toHaveAttribute('aria-expanded', 'false');
    const mobilePanelId = mobileToggle.getAttribute('aria-controls')!;
    const mobileRadarPanel = mobileFleet.container.querySelector(`#${CSS.escape(mobilePanelId)}`) as HTMLElement;
    expect(mobileRadarPanel).toHaveAttribute('data-open', 'false');
    expect(mobileRadarPanel).toHaveAttribute('aria-hidden', 'true');
    expect(mobileRadarPanel).toHaveAttribute('inert');

    // Click expands radar and clears inert/aria-hidden
    fireEvent.click(mobileToggle);
    expect(mobileToggle).toHaveAttribute('aria-expanded', 'true');
    expect(mobileRadarPanel).toHaveAttribute('data-open', 'true');
    expect(mobileRadarPanel).toHaveAttribute('aria-hidden', 'false');
    expect(mobileRadarPanel).not.toHaveAttribute('inert');

    // Click collapses again
    fireEvent.click(mobileToggle);
    expect(mobileToggle).toHaveAttribute('aria-expanded', 'false');
    expect(mobileRadarPanel).toHaveAttribute('data-open', 'false');
    expect(mobileRadarPanel).toHaveAttribute('aria-hidden', 'true');
    expect(mobileRadarPanel).toHaveAttribute('inert');

    // Responsive KPI grid & de-jargonized "Live" badge
    const summaryGrid = mobileFleet.container.querySelector('.fleet-summary') as HTMLElement;
    expect(summaryGrid).toHaveClass('grid', 'grid-cols-2', 'sm:grid-cols-3', 'lg:flex');
    expect(screen.getAllByText('Live').length).toBeGreaterThanOrEqual(1);

    // Keyboard row selection via Enter and Space updates aria-selected
    const row = mobileFleet.container.querySelector(
      'tr[data-worker-id="worker-beta-002"]'
    ) as HTMLElement;
    expect(row).toHaveAttribute('tabindex', '0');
    expect(row).toHaveAttribute('aria-selected', 'false');
    fireEvent.keyDown(row, { key: 'Enter' });
    expect(row).toHaveAttribute('aria-selected', 'true');
    fireEvent.keyDown(row, { key: ' ' });
    expect(row).toHaveAttribute('aria-selected', 'false');
  });

  it('updates meta[name="theme-color"] between #0b0d11 and #f6f7f9 and syncs 440ms drawer collapse', () => {
    const meta = document.createElement('meta');
    meta.setAttribute('name', 'theme-color');
    meta.setAttribute('content', '#0b0d11');
    meta.setAttribute('data-test-theme-meta', '1');
    document.head.appendChild(meta);

    createMockEventSourceTracker();
    globalThis.fetch = vi.fn(async () => {
      return new Response(makeEmptySnapshotBody(), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }) as typeof fetch;

    vi.useFakeTimers({
      toFake: ['setTimeout', 'clearTimeout', 'requestAnimationFrame', 'cancelAnimationFrame']
    });
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn()
    }));

    const { container } = render(() => <App />);
    expect(meta).toHaveAttribute('content', '#0b0d11');

    // Header connection badge uses de-jargonized "Connecting..." initially
    const headerStatus = container.querySelector('header [role="status"]') as HTMLElement;
    expect(headerStatus).toHaveAttribute('title', 'Connecting...');

    fireEvent.click(screen.getByRole('button', { name: /Switch to light theme/i }));
    expect(meta).toHaveAttribute('content', '#f6f7f9');

    fireEvent.click(screen.getByRole('button', { name: /Switch to dark theme/i }));
    expect(meta).toHaveAttribute('content', '#0b0d11');

    // CollapsibleDrawer 440ms collapse sync (Device Hardware drawer)
    const hwSummary = screen.getByText('Device Hardware').closest('summary') as HTMLElement;
    const hwDetails = hwSummary.closest('details') as HTMLDetailsElement;
    const hwContent = container.querySelector(
      `#${CSS.escape(hwSummary.getAttribute('aria-controls')!)}`
    ) as HTMLElement;

    expect(hwDetails.open).toBe(false);
    expect(hwSummary).toHaveAttribute('aria-expanded', 'false');

    // Open drawer (advance past 2 RAF frames)
    fireEvent.click(hwSummary);
    vi.advanceTimersByTime(50);
    expect(hwDetails.open).toBe(true);
    expect(hwSummary).toHaveAttribute('aria-expanded', 'true');
    expect(hwContent).toHaveAttribute('data-open', 'true');
    expect(hwContent).toHaveAttribute('aria-hidden', 'false');

    // Close drawer: details stays open during 440ms animation, closes right at 440ms
    fireEvent.click(hwSummary);
    expect(hwSummary).toHaveAttribute('aria-expanded', 'false');
    expect(hwContent).toHaveAttribute('data-open', 'false');
    expect(hwContent).toHaveAttribute('aria-hidden', 'true');
    expect(hwDetails.open).toBe(true);

    vi.advanceTimersByTime(439);
    expect(hwDetails.open).toBe(true);
    vi.advanceTimersByTime(1);
    expect(hwDetails.open).toBe(false);
  });

  it('announces TerminalJoinCard clipboard fallback and JobsPanel copy feedback via aria-live="polite"', async () => {
    const origClipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
    const origExecCommand = document.execCommand;
    try {
      Object.defineProperty(navigator, 'clipboard', {
        configurable: true,
        value: {
          writeText: vi.fn().mockRejectedValue(new Error('Clipboard denied'))
        }
      });
      document.execCommand = vi.fn().mockReturnValue(false);

      const joinCard = render(() => (
        <TerminalJoinCard coordinatorUrl="http://127.0.0.1:8765" />
      ));
      fireEvent.click(screen.getByRole('button', { name: 'Copy terminal join command' }));
      const hintStatus = await screen.findByText(/Selected – press Ctrl\+C/i);
      expect(hintStatus).toHaveAttribute('role', 'status');
      expect(hintStatus).toHaveAttribute('aria-live', 'polite');
      joinCard.unmount();

      // JobsPanel copy status live region updates on job ID copy
      Object.defineProperty(navigator, 'clipboard', {
        configurable: true,
        value: {
          writeText: vi.fn().mockResolvedValue(undefined)
        }
      });
      const jobsRender = render(() => (
        <JobsPanel
          jobs={[SAMPLE_JOB]}
          onlineWorkerCount={1}
          onLaunchDemo={vi.fn()}
          onOpenEnqueueModal={vi.fn()}
          onCancelJob={vi.fn()}
          onFetchJobResults={vi.fn(async () => [])}
        />
      ));
      fireEvent.click(screen.getByRole('button', { name: `Copy job ID ${SAMPLE_JOB.id}` }));
      await waitFor(() => {
        const liveRegion = jobsRender.container.querySelector(
          'span.sr-only[role="status"][aria-live="polite"]'
        );
        expect(liveRegion).toHaveTextContent(`Copied job ID ${SAMPLE_JOB.id} to clipboard`);
      });
    } finally {
      if (origClipboard) {
        Object.defineProperty(navigator, 'clipboard', origClipboard);
      } else {
        delete (navigator as { clipboard?: Clipboard }).clipboard;
      }
      document.execCommand = origExecCommand;
    }
  });
});

describe('Mobile anti-iOS-zoom & focus-visible styling contracts', () => {
  it('ObservabilityPanel device select carries text-base, sm:text-xs, and focus-visible outline classes', () => {
    render(() => (
      <ObservabilityPanel
        metrics={SAMPLE_METRICS}
        loading={false}
        error={null}
        range="24h"
        onRangeChange={vi.fn()}
        onRefresh={vi.fn()}
        selectedWorkerId=""
        onSelectWorker={vi.fn()}
      />
    ));

    const select = screen.getByLabelText('Filter by device');
    expect(select).toHaveClass(
      'tg-obs-device-select',
      'text-base',
      'sm:text-xs',
      'focus-visible:outline-2',
      'focus-visible:outline-offset-1',
      'focus-visible:outline-accent'
    );
  });

  it('VolunteerHero inputs and primary CTAs carry text-base anti-zoom and focus-visible outline classes', () => {
    render(() => (
      <VolunteerHero
        {...createHeroProps({
          defaultSettingsOpen: true,
          onAuthTokenApply: vi.fn()
        })}
      />
    ));

    expect(screen.getByRole('button', { name: /Subscribe to Tasks/i })).toHaveClass(
      'focus-visible:outline-2',
      'focus-visible:outline-accent'
    );
    expect(screen.getByTestId('run-demo-cta')).toHaveClass(
      'focus-visible:outline-2',
      'focus-visible:outline-accent'
    );

    const deviceNameInput = screen.getByPlaceholderText(/e\.g\. M3-Air/i);
    const urlInput = screen.getByPlaceholderText('http://127.0.0.1:8765');
    const tokenInput = screen.getByLabelText('Access Token');
    const tagInput = screen.getByLabelText(/Add capability tag/i);

    for (const input of [deviceNameInput, urlInput, tokenInput, tagInput]) {
      expect(input).toHaveClass('text-base', 'sm:text-xs', 'focus-visible:outline-2');
    }
  });
});
