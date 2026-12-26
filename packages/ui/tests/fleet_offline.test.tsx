// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@solidjs/testing-library';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { DeviceCapabilities, WorkerRecord } from '@tabgrid/protocol';
import { FleetPanel } from '../src/components/FleetPanel';
import { FleetRadar } from '../src/components/FleetRadar';
import { createGridStore } from '../src/state/gridStore';

const originalFetch = globalThis.fetch;

afterEach(() => {
  cleanup();
  globalThis.fetch = originalFetch;
  window.localStorage.clear();
  window.sessionStorage.clear();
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
  capsOverrides: Partial<DeviceCapabilities> = {},
  lastHeartbeatAt = Date.now() - 5_000
): WorkerRecord {
  return {
    id,
    name,
    status,
    capabilities: makeCaps(capsOverrides),
    completedTasks: 5,
    failedTasks: 0,
    lastHeartbeatAt,
    connectedAt: lastHeartbeatAt - 60_000
  };
}

describe('Fleet active-only default & offline disclosure', () => {
  it('hides offline workers from main table and FleetRadar by default, and excludes them from all KPIs', () => {
    const now = Date.now();
    const activeOnline = makeWorker(
      'wrk-live-mac',
      'M3-Air',
      'online',
      {
        webgpu: true,
        cores: 8,
        platform: 'macos',
        gpuVendor: 'apple',
        gpuRenderer: 'Apple M3',
        cpuGflops: 40,
        gpuGflops: 1600,
        diskAvailableBytes: 8 * 1024 ** 3
      },
      now - 2_000
    );
    const activeBusy = makeWorker(
      'wrk-live-ipad',
      'iPad-Pro',
      'busy',
      {
        webgpu: true,
        npu: true,
        npuBackend: 'webnn-npu',
        cores: 10,
        platform: 'ios',
        gpuVendor: 'apple',
        gpuRenderer: 'Apple M4',
        cpuGflops: 50,
        gpuGflops: 2400,
        diskAvailableBytes: 4 * 1024 ** 3
      },
      now - 1_000
    );
    const offlineRtx = makeWorker(
      'wrk-old-4080s',
      'gpu-workstation',
      'offline',
      {
        webgpu: false,
        cores: 32,
        platform: 'windows',
        gpuVendor: 'nvidia',
        gpuRenderer: 'NVIDIA GeForce RTX 4080 SUPER',
        cpuGflops: 250,
        gpuGflops: 42000,
        diskAvailableBytes: 500 * 1024 ** 3
      },
      now - 3_600_000
    );
    const offlineCpu = makeWorker(
      'wrk-old-cpu',
      'cpu-server',
      'offline',
      {
        webgpu: false,
        cores: 64,
        platform: 'linux',
        cpuGflops: 400,
        gpuGflops: 0,
        diskAvailableBytes: 200 * 1024 ** 3
      },
      now - 7_200_000
    );

    const { container } = render(() => (
      <FleetPanel
        workers={[activeOnline, activeBusy, offlineRtx, offlineCpu]}
        localWorkerId="wrk-live-mac"
        connected={true}
      />
    ));

    // Main table & Radar only contain the 2 active workers
    const tableRows = container.querySelectorAll('tbody tr[data-worker-id]');
    expect(tableRows).toHaveLength(2);
    expect(Array.from(tableRows).map((r) => r.getAttribute('data-worker-id'))).toEqual([
      'wrk-live-ipad',
      'wrk-live-mac'
    ]);

    const radarNodes = container.querySelectorAll('.tg-radar-node[data-worker-id]');
    expect(radarNodes).toHaveLength(2);
    expect(container.querySelector('.tg-radar-node[data-worker-id="wrk-old-4080s"]')).toBeNull();
    expect(container.querySelector('.tg-radar-node[data-worker-id="wrk-old-cpu"]')).toBeNull();
    expect(screen.getByRole('button', { name: /Topology Radar/i })).toHaveTextContent('2/2');

    // Offline device names are not rendered in the DOM until expanded
    expect(screen.queryByText('gpu-workstation')).not.toBeInTheDocument();
    expect(screen.queryByText('cpu-server')).not.toBeInTheDocument();

    // KPIs strictly sum active workers only:
    // Online=1, Busy=1, Total Cores=8+10=18, WebGPU Nodes=2, Total GFLOPS=40+1600+50+2400=4090 (4.09 TFLOPS), Total Disk=12 GiB, NPU Nodes=1
    const summary = container.querySelector('.fleet-summary') as HTMLElement;
    expect(within(summary).getByText('18')).toBeInTheDocument();
    expect(within(summary).getByText('4.09 TFLOPS')).toBeInTheDocument();
    expect(within(summary).getByText('12.0 GiB')).toBeInTheDocument();
    expect(summary.textContent).not.toContain('114');
    expect(summary.textContent).not.toContain('46.7');

    // Toggle exists and is collapsed by default
    const toggle = screen.getByRole('button', { name: /Show offline \(2\)/i });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('button', { name: /Clear all offline/i })).not.toBeInTheDocument();
  });

  it('hides the offline toggle when no offline workers exist and handles offline-only fleet cleanly', () => {
    const onlineOnly = makeWorker('wrk-1', 'Active-Mac', 'online', { cores: 8 });
    const first = render(() => (
      <FleetPanel workers={[onlineOnly]} localWorkerId={null} connected={true} />
    ));
    expect(first.container.querySelector('tbody tr[data-worker-id]')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Show offline/i })).not.toBeInTheDocument();
    first.unmount();

    const offlineOnly = makeWorker('wrk-off-only', 'cpu-server', 'offline', { cores: 16 });
    const second = render(() => (
      <FleetPanel workers={[offlineOnly]} localWorkerId={null} connected={true} />
    ));
    expect(second.container.querySelector('tbody tr[data-worker-id]')).toBeNull();
    expect(second.container.querySelector('.tg-radar-node')).toBeNull();
    expect(screen.getByText(/No active devices are currently connected/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Show offline \(1\)/i })).toHaveAttribute(
      'aria-expanded',
      'false'
    );
  });

  it('standalone FleetRadar excludes offline workers and shows standing-by state when only offline workers exist', () => {
    const offlineOnly = makeWorker('wrk-off', 'gpu-workstation', 'offline', {
      webgpu: true,
      cores: 16
    });
    const { container } = render(() => <FleetRadar workers={[offlineOnly]} localWorkerId={null} />);
    expect(container.querySelector('.tg-radar-node')).toBeNull();
    expect(screen.getByText(/Radar standing by/i)).toBeInTheDocument();
    expect(
      screen.getByRole('group', { name: /0 devices connected, standing by/i })
    ).toBeInTheDocument();
  });

  it('expands offline section with last-seen timestamp and wires Remove & Clear all offline to gridStore with Bearer auth', async () => {
    const now = Date.now();
    window.sessionStorage.setItem('tabgrid.authToken', 'secret-token-123');

    const activeWorker = makeWorker('wrk-active', 'Live-Node', 'online', { cores: 4 }, now - 1_000);
    const offlineA = makeWorker(
      'wrk-off-a',
      'gpu-workstation',
      'offline',
      { cores: 16, gpuRenderer: 'NVIDIA GeForce RTX 4080 SUPER', gpuGflops: 30000 },
      now - 180_000
    );
    const offlineB = makeWorker(
      'wrk-off-b',
      'cpu-server',
      'offline',
      { cores: 32 },
      now - 300_000
    );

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
              totalJobs: 0,
              activeJobs: 0,
              pendingTasks: 0,
              leasedTasks: 0,
              completedTasks: 0,
              failedTasks: 0,
              cancelledTasks: 0
            },
            workers: [activeWorker, offlineA, offlineB],
            jobs: [],
            recentTasks: []
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.endsWith('/api/workers/wrk-off-a') && method === 'DELETE') {
        return new Response(JSON.stringify({ ok: true, workerId: 'wrk-off-a' }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      if (url.endsWith('/api/workers/prune') && method === 'POST') {
        return new Response(
          JSON.stringify({ ok: true, deletedWorkerIds: ['wrk-off-b'] }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      return new Response('{}', { status: 200 });
    }) as typeof fetch;

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: makeCaps()
    });
    await store.init();

    await waitFor(() => {
      expect(store.workers()).toHaveLength(3);
    });

    const { container } = render(() => (
      <FleetPanel
        workers={store.workers()}
        localWorkerId={store.workerId()}
        connected={store.sseConnected()}
        onRemoveOfflineWorker={store.removeOfflineWorker}
        onPruneOfflineWorkers={store.pruneOfflineWorkers}
      />
    ));

    const toggle = screen.getByRole('button', { name: /Show offline \(2\)/i });
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');

    const offlineSection = screen.getByTestId('fleet-offline-section');
    expect(within(offlineSection).getByText('gpu-workstation')).toBeInTheDocument();
    expect(within(offlineSection).getByText('cpu-server')).toBeInTheDocument();
    expect(within(offlineSection).getByText(/Last seen 3m ago/i)).toBeInTheDocument();
    expect(within(offlineSection).getByText(/Last seen 5m ago/i)).toBeInTheDocument();

    // Remove single offline worker
    const rowA = container.querySelector('[data-offline-worker-id="wrk-off-a"]') as HTMLElement;
    fireEvent.click(within(rowA).getByRole('button', { name: 'Remove' }));

    await waitFor(() => {
      expect(store.workers().map((w) => w.id)).toEqual(['wrk-active', 'wrk-off-b']);
      expect(screen.queryByText('gpu-workstation')).not.toBeInTheDocument();
      expect(screen.getByRole('button', { name: /Show offline \(1\)/i })).toBeInTheDocument();
    });

    expect(fetchCalls).toContainEqual({
      url: 'http://127.0.0.1:8765/api/workers/wrk-off-a',
      method: 'DELETE',
      auth: 'Bearer secret-token-123'
    });

    // Clear all remaining offline workers
    fireEvent.click(screen.getByRole('button', { name: /Clear all offline/i }));

    await waitFor(() => {
      expect(store.workers().map((w) => w.id)).toEqual(['wrk-active']);
      expect(screen.queryByRole('button', { name: /Show offline/i })).not.toBeInTheDocument();
      expect(screen.queryByTestId('fleet-offline-section')).not.toBeInTheDocument();
    });

    expect(fetchCalls).toContainEqual({
      url: 'http://127.0.0.1:8765/api/workers/prune',
      method: 'POST',
      auth: 'Bearer secret-token-123'
    });

    await store.dispose();
  });

  it('gracefully handles 404 and network errors on removeOfflineWorker and pruneOfflineWorkers without throwing', async () => {
    const now = Date.now();
    const activeWorker = makeWorker('wrk-active', 'Live-Node', 'online', { cores: 4 }, now - 1_000);
    const offlineA = makeWorker('wrk-off-404', 'Old-Node', 'offline', { cores: 8 }, now - 60_000);

    let mode: '404' | 'network' = '404';
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/api/snapshot')) {
        return new Response(
          JSON.stringify({
            timestamp: now,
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
            workers: [activeWorker, offlineA],
            jobs: [],
            recentTasks: []
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (mode === '404') {
        return new Response('Not Found', { status: 404 });
      }
      throw new Error('Network unreachable');
    }) as typeof fetch;

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: makeCaps()
    });
    await store.init();
    await waitFor(() => {
      expect(store.workers()).toHaveLength(2);
    });

    expect(await store.removeOfflineWorker('wrk-off-404')).toBe(false);
    expect(await store.pruneOfflineWorkers()).toBe(false);
    expect(store.workers()).toHaveLength(2);

    mode = 'network';
    expect(await store.removeOfflineWorker('wrk-off-404')).toBe(false);
    expect(await store.pruneOfflineWorkers()).toBe(false);
    expect(store.workers()).toHaveLength(2);

    await store.dispose();
  });

  it('supports standalone FleetPanel fallback when callbacks are omitted and handles 404 cleanly', async () => {
    const offlineWorker = makeWorker('wrk-off-standalone', 'cpu-server', 'offline', {
      cores: 12
    });
    let return404 = true;
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes('/api/workers/wrk-off-standalone') && init?.method === 'DELETE') {
        return return404
          ? new Response('Not Found', { status: 404 })
          : new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      return new Response('{}', { status: 200 });
    }) as typeof fetch;

    render(() => (
      <FleetPanel workers={[offlineWorker]} localWorkerId={null} connected={true} />
    ));

    fireEvent.click(screen.getByRole('button', { name: /Show offline \(1\)/i }));
    fireEvent.click(screen.getByRole('button', { name: 'Remove' }));

    await waitFor(() => {
      expect(screen.getByRole('status')).toHaveTextContent(/HTTP 404/i);
    });

    return404 = false;
    fireEvent.click(screen.getByRole('button', { name: 'Remove' }));

    await waitFor(() => {
      expect(screen.queryByText('cpu-server')).not.toBeInTheDocument();
      expect(screen.queryByRole('button', { name: /Show offline/i })).not.toBeInTheDocument();
    });
  });
});
