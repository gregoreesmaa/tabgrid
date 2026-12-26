// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@solidjs/testing-library';
import { createSignal } from 'solid-js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { VolunteerNode } from '@tabgrid/engine';
import type {
  DeviceCapabilities,
  JobRecord,
  TaskRecord,
  WorkerRecord
} from '@tabgrid/protocol';
import { App } from '../src/App';
import { ActivityFeed, type ActivityEntry } from '../src/components/ActivityFeed';
import { CommandPalette, type CommandItem } from '../src/components/CommandPalette';
import { EnqueueModal } from '../src/components/EnqueueModal';
import { FleetPanel } from '../src/components/FleetPanel';
import { FleetRadar } from '../src/components/FleetRadar';
import { HardwareGrid } from '../src/components/HardwareGrid';
import { JobsPanel } from '../src/components/JobsPanel';
import { ObservabilityPanel } from '../src/components/ObservabilityPanel';
import {
  TerminalJoinCard,
  buildTerminalJoinCommand,
  isLocalHttpsUrl
} from '../src/components/TerminalJoinCard';
import { ToastHost, type ToastItem } from '../src/components/ToastHost';
import {
  VolunteerHero,
  type ActiveTaskView,
  type NodeLifecycleState,
  type RecentRunView
} from '../src/components/VolunteerHero';
import {
  installGlobalErrorCapture,
  normalizeDiagnosticsResponse,
  reportClientDiagnostic,
  resetDiagnosticsLimiter,
  type DiagnosticEvent
} from '../src/utils/diagnostics';
import { createGridStore } from '../src/state/gridStore';
import {
  detectBrowserFamily,
  getResourceEnableGuidance
} from '../src/utils/enable_guidance';
import {
  buildDemoJobSpec,
  compareFleetWorkers,
  deduplicateFleetWorkers,
  formatGpuLabel,
  getNativeGpuBackend,
  hasAnyGpu,
  hasNativeGpu
} from '../src/utils/format';

const originalFetch = globalThis.fetch;

beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(() => null);
});

afterEach(() => {
  cleanup();
  globalThis.fetch = originalFetch;
  window.localStorage.clear();
  delete document.documentElement.dataset.theme;
  resetDiagnosticsLimiter();
  vi.restoreAllMocks();
});

function encodeRgbaBase64(width: number, height: number, r: number, g: number, b: number): string {
  const bytes = new Uint8Array(width * height * 4);
  for (let i = 0; i < bytes.length; i += 4) {
    bytes[i] = r;
    bytes[i + 1] = g;
    bytes[i + 2] = b;
    bytes[i + 3] = 255;
  }
  let binary = '';
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i] ?? 0);
  }
  return btoa(binary);
}

const SAMPLE_CAPS: DeviceCapabilities = {
  webgpu: true,
  shaderF16: true,
  maxBufferSize: 1024 * 1024 * 1024, // 1 GiB
  wasmSimd: true,
  cores: 14,
  memoryGb: 32,
  opfs: true,
  wakeLock: true,
  platform: 'macos',
  gpuVendor: 'apple',
  gpuRenderer: 'Apple M3 Max',
  npu: true,
  npuBackend: 'webnn-npu',
  diskQuotaBytes: 40 * 1024 ** 3,
  diskAvailableBytes: 28 * 1024 ** 3,
  cpuGflops: 64.5,
  gpuGflops: 4250,
  tags: ['gpu-heavy', 'lan-fast']
};

const MINIMAL_CAPS: DeviceCapabilities = {
  webgpu: false,
  shaderF16: false,
  maxBufferSize: 0,
  wasmSimd: false,
  cores: 4,
  memoryGb: 0,
  opfs: false,
  wakeLock: false,
  platform: 'linux',
  gpuVendor: '',
  gpuRenderer: '',
  npu: false,
  diskQuotaBytes: 0,
  diskAvailableBytes: 0,
  cpuGflops: 0,
  gpuGflops: 0,
  tags: []
};

const REMOTE_WORKERS: WorkerRecord[] = [
  {
    id: 'worker-mac-1234',
    name: 'Work MacBook Pro',
    status: 'busy',
    capabilities: SAMPLE_CAPS,
    activeTaskId: 'task-1',
    completedTasks: 42,
    failedTasks: 1,
    lastHeartbeatAt: Date.now() - 2_000,
    connectedAt: Date.now() - 600_000
  },
  {
    id: 'worker-deck-5678',
    name: 'Steam Deck',
    status: 'online',
    capabilities: {
      webgpu: true,
      shaderF16: false,
      maxBufferSize: 256 * 1024 * 1024,
      wasmSimd: true,
      cores: 8,
      memoryGb: 16,
      opfs: true,
      wakeLock: false,
      platform: 'linux',
      gpuVendor: 'amd',
      gpuRenderer: 'Van Gogh RDNA2',
      npu: false,
      diskQuotaBytes: 20 * 1024 ** 3,
      diskAvailableBytes: 12 * 1024 ** 3,
      cpuGflops: 18.2,
      gpuGflops: 820,
      tags: ['handheld']
    },
    completedTasks: 11,
    failedTasks: 0,
    lastHeartbeatAt: Date.now() - 4_000,
    connectedAt: Date.now() - 300_000
  }
];

const SAMPLE_JOBS: JobRecord[] = [
  {
    id: 'job-mandel-001',
    name: 'Mandelbrot Mosaic (8 tiles)',
    description: 'Distributed fractal sweep',
    status: 'running',
    priority: 10,
    totalTasks: 8,
    pendingTasks: 2,
    leasedTasks: 2,
    completedTasks: 4,
    failedTasks: 0,
    cancelledTasks: 0,
    createdAt: Date.now() - 15_000,
    updatedAt: Date.now() - 1_000
  }
];

const SAMPLE_TASKS: TaskRecord[] = [
  {
    id: 'task-1',
    jobId: 'job-mandel-001',
    key: 'mandelbrot-0x0',
    executor: 'builtin-demo',
    payload: { demo: 'mandelbrot-tile', tilesX: 2, tilesY: 2 },
    assets: [],
    status: 'completed',
    priority: 10,
    attempts: 1,
    maxAttempts: 2,
    timeoutMs: 60_000,
    workerId: 'worker-mac-1234',
    progress: 1,
    result: { checksum: 'deadbeef', width: 96, height: 96 },
    createdAt: Date.now() - 14_000,
    updatedAt: Date.now() - 2_000,
    durationMs: 240
  }
];

describe('HardwareGrid', () => {
  it('displays GPU, CPU/CORES, RAM, DISK, NPU, and FLOPS cards with OPFS meter and Re-benchmark', () => {
    const onRebenchmark = vi.fn();
    const { container } = render(() => (
      <HardwareGrid capabilities={SAMPLE_CAPS} onRebenchmark={onRebenchmark} />
    ));

    const gpuCard = container.querySelector('[data-resource="gpu"]') as HTMLElement;
    const cpuCard = container.querySelector('[data-resource="cpu"]') as HTMLElement;
    const ramCard = container.querySelector('[data-resource="ram"]') as HTMLElement;
    const diskCard = container.querySelector('[data-resource="disk"]') as HTMLElement;
    const npuCard = container.querySelector('[data-resource="npu"]') as HTMLElement;
    const flopsCard = container.querySelector('[data-resource="flops"]') as HTMLElement;

    expect(within(gpuCard).getByText('GPU')).toBeInTheDocument();
    expect(within(gpuCard).getByText('Apple M3 Max')).toBeInTheDocument();
    expect(within(gpuCard).getByText(/shader-f16: Supported/i)).toBeInTheDocument();
    expect(within(gpuCard).getByText('FP16')).toBeInTheDocument();

    expect(within(cpuCard).getByText('CPU & CORES')).toBeInTheDocument();
    expect(within(cpuCard).getByText('14 Cores')).toBeInTheDocument();
    expect(within(cpuCard).getByText('WASM SIMD')).toBeInTheDocument();

    expect(within(ramCard).getByText('RAM')).toBeInTheDocument();
    expect(within(ramCard).getByText('32 GiB')).toBeInTheDocument();

    expect(within(diskCard).getByText('DISK')).toBeInTheDocument();
    expect(within(diskCard).getByText('28.0 GiB free')).toBeInTheDocument();
    expect(within(diskCard).getByText(/40\.0 GiB/i)).toBeInTheDocument();
    const opfsMeter = within(diskCard).getByRole('progressbar', { name: /OPFS free storage/i });
    expect(opfsMeter).toHaveAttribute('aria-valuenow', '70');

    expect(within(npuCard).getByText('NPU')).toBeInTheDocument();
    expect(within(npuCard).getByText('webnn-npu')).toBeInTheDocument();

    expect(within(flopsCard).getByText('FLOPS')).toBeInTheDocument();
    expect(within(flopsCard).getByText('CPU 64.5 GFLOPS')).toBeInTheDocument();
    expect(within(flopsCard).getByText('64.5 GFLOPS')).toBeInTheDocument();
    expect(within(flopsCard).getByText(/4\.25 TFLOPS/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Re-benchmark/i }));
    expect(onRebenchmark).toHaveBeenCalledTimes(1);
  });

  it('shows probing fallback when capabilities are null', () => {
    render(() => <HardwareGrid capabilities={null} probing />);
    expect(screen.getByText(/Detecting GPU, CPU cores/i)).toBeInTheDocument();
    expect(screen.getByText(/Probing hardware/i)).toBeInTheDocument();
  });

  it('renders graceful fallbacks for minimal devices and disables Re-benchmark while benchmarking', () => {
    const onRebenchmark = vi.fn();
    render(() => (
      <HardwareGrid
        capabilities={MINIMAL_CAPS}
        benchmarking={true}
        onRebenchmark={onRebenchmark}
      />
    ));

    expect(screen.getByText('No WebGPU')).toBeInTheDocument();
    expect(screen.getByText('Hidden')).toBeInTheDocument();
    expect(screen.getByText('No NPU')).toBeInTheDocument();
    expect(screen.getByText('Pending')).toBeInTheDocument();

    const benchBtn = screen.getByRole('button', { name: /Benchmarking/i });
    expect(benchBtn).toBeDisabled();
    expect(benchBtn).toHaveAttribute('aria-busy', 'true');
  });

  it('wires aria-describedby routing hints (.tg-hw-tooltip) on all 6 hardware cards', () => {
    const { container } = render(() => <HardwareGrid capabilities={SAMPLE_CAPS} />);
    const resources = ['gpu', 'cpu', 'ram', 'disk', 'npu', 'flops'];

    for (const kind of resources) {
      const card = container.querySelector(`[data-resource="${kind}"]`) as HTMLElement;
      expect(card).toBeInTheDocument();
      const describedBy = card.getAttribute('aria-describedby');
      expect(describedBy).toBeTruthy();

      const tooltip = card.querySelector('.tg-hw-tooltip') as HTMLElement;
      expect(tooltip).toBeInTheDocument();
      expect(tooltip.id).toBe(describedBy);
      expect(tooltip.textContent?.trim().length).toBeGreaterThan(5);
    }

    expect(container.querySelectorAll('.tg-hw-tooltip')).toHaveLength(6);
  });

  it('renders a clickable HTTPS :8443 link inside .tg-enable-guide when not a secure context', () => {
    const origSecure = Object.getOwnPropertyDescriptor(window, 'isSecureContext');
    const origLocation = Object.getOwnPropertyDescriptor(window, 'location');

    try {
      Object.defineProperty(window, 'isSecureContext', {
        configurable: true,
        value: false
      });
      Object.defineProperty(window, 'location', {
        configurable: true,
        value: {
          protocol: 'http:',
          hostname: '192.0.2.50',
          port: '8765',
          host: '192.0.2.50:8765',
          origin: 'http://192.0.2.50:8765',
          href: 'http://192.0.2.50:8765/',
          pathname: '/',
          search: ''
        }
      });

      const { container } = render(() => (
        <HardwareGrid capabilities={{ ...MINIMAL_CAPS, platform: 'macos' }} />
      ));
      const guideLink = container.querySelector(
        'details.tg-enable-guide a[href="https://192.0.2.50:8443"]'
      ) as HTMLAnchorElement | null;
      expect(guideLink).toBeInTheDocument();
      expect(guideLink).toHaveAttribute('href', 'https://192.0.2.50:8443');
      expect(guideLink?.textContent).toContain('https://192.0.2.50:8443');
    } finally {
      if (origSecure) {
        Object.defineProperty(window, 'isSecureContext', origSecure);
      } else {
        delete (window as { isSecureContext?: boolean }).isSecureContext;
      }
      if (origLocation) {
        Object.defineProperty(window, 'location', origLocation);
      }
    }
  });
});

describe('VolunteerHero', () => {
  it('transitions through Subscribe, Pause, Resume, Drain, and Stop states', () => {
    const [status, setStatus] = createSignal<NodeLifecycleState>('idle');
    const onSubscribe = vi.fn(() => setStatus('online'));
    const onPause = vi.fn(() => setStatus('paused'));
    const onResume = vi.fn(() => setStatus('busy'));
    const onDrain = vi.fn(() => setStatus('draining'));
    const onStop = vi.fn(() => setStatus('idle'));

    render(() => (
      <VolunteerHero
        status={status()}
        workerId={status() === 'idle' ? null : 'worker-local-1'}
        deviceName="M3-Air"
        concurrency={2}
        wakeLockEnabled={true}
        wakeLockSupported={true}
        wakeLockActive={status() === 'online' || status() === 'busy'}
        tagsInput="gpu-heavy, lan-fast"
        coordinatorUrl="http://127.0.0.1:8765"
        activeTasks={
          status() === 'busy' || status() === 'draining'
            ? [
                {
                  task: SAMPLE_TASKS[0],
                  progress: 0.65,
                  message: 'Rendering tile row 62/96',
                  startedAt: Date.now()
                }
              ]
            : []
        }
        completedCount={7}
        failedCount={0}
        avgDurationMs={180}
        errorMessage={null}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onSubscribe={onSubscribe}
        onPause={onPause}
        onResume={onResume}
        onDrain={onDrain}
        onStop={onStop}
      />
    ));

    expect(screen.getByTestId('node-status')).toHaveTextContent('Ready');

    fireEvent.click(screen.getByRole('button', { name: /Subscribe to Tasks/i }));
    expect(onSubscribe).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId('node-status')).toHaveTextContent('Active · Receiving Tasks');

    fireEvent.click(screen.getByRole('button', { name: 'Pause' }));
    expect(onPause).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId('node-status')).toHaveTextContent('Paused');

    fireEvent.click(screen.getByRole('button', { name: 'Resume' }));
    expect(onResume).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId('node-status')).toHaveTextContent('Active · Receiving Tasks');
    expect(screen.getByText('65%')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Drain & Stop/i }));
    expect(onDrain).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId('node-status')).toHaveTextContent('Draining Current Task');
    expect(screen.getByText(/Finishing in-flight task before disconnecting/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Force Stop/i }));
    expect(onStop).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId('node-status')).toHaveTextContent('Ready');
  });

  it('supports segmented concurrency selection and Wake Lock switch toggle', () => {
    const [concurrency, setConcurrency] = createSignal(2);
    const [wakeLock, setWakeLock] = createSignal(true);
    const onConcurrencyChange = vi.fn((v: number) => setConcurrency(v));
    const onWakeLockToggle = vi.fn((v: boolean) => setWakeLock(v));

    render(() => (
      <VolunteerHero
        status="online"
        workerId="worker-1"
        deviceName="M3-Air"
        concurrency={concurrency()}
        wakeLockEnabled={wakeLock()}
        wakeLockSupported={true}
        wakeLockActive={wakeLock()}
        defaultSettingsOpen={true}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        activeTasks={[]}
        completedCount={0}
        failedCount={0}
        avgDurationMs={null}
        errorMessage={null}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={onConcurrencyChange}
        onWakeLockToggle={onWakeLockToggle}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));

    const group = screen.getByRole('group', { name: 'Concurrency' });
    expect(within(group).getByRole('button', { name: '2' })).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(within(group).getByRole('button', { name: '6' }));
    expect(onConcurrencyChange).toHaveBeenCalledWith(6);
    expect(within(group).getByRole('button', { name: '6' })).toHaveAttribute('aria-pressed', 'true');

    const wakeSwitch = screen.getByRole('switch', { name: /Screen Wake Lock/i });
    expect(wakeSwitch).toHaveAttribute('aria-checked', 'true');
    fireEvent.click(wakeSwitch);
    expect(onWakeLockToggle).toHaveBeenCalledWith(false);
    expect(wakeSwitch).toHaveAttribute('aria-checked', 'false');
  });

  it('adds, deduplicates, and removes interactive capability tag chips', () => {
    const [tagsInput, setTagsInput] = createSignal('gpu-heavy');
    const onTagsInputChange = vi.fn((raw: string) => setTagsInput(raw));

    render(() => (
      <VolunteerHero
        status="idle"
        workerId={null}
        deviceName="Studio"
        concurrency={2}
        wakeLockEnabled={false}
        wakeLockSupported={false}
        wakeLockActive={false}
        defaultSettingsOpen={true}
        tagsInput={tagsInput()}
        coordinatorUrl="http://127.0.0.1:8765"
        activeTasks={[]}
        completedCount={0}
        failedCount={0}
        avgDurationMs={null}
        errorMessage={null}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={onTagsInputChange}
        onCoordinatorUrlApply={vi.fn()}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));

    expect(screen.getByRole('switch', { name: /Screen Wake Lock/i })).toBeDisabled();
    expect(screen.getByText('gpu-heavy')).toBeInTheDocument();

    const input = screen.getByLabelText(/Add capability tag/i);
    fireEvent.input(input, { target: { value: 'lan-fast, GPU-HEAVY, edge' } });
    fireEvent.keyDown(input, { key: 'Enter' });

    expect(onTagsInputChange).toHaveBeenCalledWith('gpu-heavy, lan-fast, edge');
    expect(screen.getByText('lan-fast')).toBeInTheDocument();
    expect(screen.getByText('edge')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Remove tag lan-fast' }));
    expect(onTagsInputChange).toHaveBeenLastCalledWith('gpu-heavy, edge');
    expect(screen.queryByText('lan-fast')).not.toBeInTheDocument();
  });

  it('toggles collapsible Settings & Live Telemetry, applies coordinator URL, and shows concise summary + ThroughputSparkline', async () => {
    const onCoordinatorUrlApply = vi.fn();
    const onDeviceNameChange = vi.fn();
    const now = Date.now();

    const { container } = render(() => (
      <VolunteerHero
        status="online"
        workerId="worker-m3"
        deviceName="M3-Max"
        concurrency={4}
        wakeLockEnabled={true}
        wakeLockSupported={true}
        wakeLockActive={true}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        activeTasks={[]}
        completedCount={12}
        failedCount={1}
        avgDurationMs={220}
        errorMessage="Sample coordinator blip"
        capabilities={SAMPLE_CAPS}
        throughputSamples={[
          { timestamp: now - 10_000, tasksPerMin: 5, avgMs: 240, activeLanes: 2 },
          { timestamp: now, tasksPerMin: 11.5, avgMs: 220, activeLanes: 4 }
        ]}
        onDeviceNameChange={onDeviceNameChange}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={onCoordinatorUrlApply}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));

    // Concise 1-line summary & error banner
    expect(screen.getByText('12 done · 220 ms avg · 1 failed')).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent('Sample coordinator blip');

    // Settings & Live Telemetry disclosure starts collapsed (hidden from AT until opened)
    const details = container.querySelector('details') as HTMLDetailsElement;
    expect(details).toBeInTheDocument();
    expect(details.open).toBe(false);
    expect(screen.queryByRole('img', { name: /latest 11\.5 tasks per minute/i })).not.toBeInTheDocument();
    const summary = screen.getByText(/Settings & Live Telemetry/i).closest('summary') as HTMLElement;
    expect(summary).toHaveTextContent('4 lanes · M3-Max');

    fireEvent.click(summary);
    expect(details.open).toBe(true);
    await waitFor(() => {
      expect(screen.getByRole('img', { name: /latest 11\.5 tasks per minute/i })).toBeInTheDocument();
    });

    const nameInput = screen.getByPlaceholderText(/e\.g\. M3-Air/i);
    fireEvent.input(nameInput, { target: { value: 'Studio-Box' } });
    expect(onDeviceNameChange).toHaveBeenCalledWith('Studio-Box');

    const urlInput = screen.getByPlaceholderText('http://127.0.0.1:8765');
    fireEvent.input(urlInput, { target: { value: 'http://192.168.1.25:8765' } });
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }));
    expect(onCoordinatorUrlApply).toHaveBeenCalledWith('http://192.168.1.25:8765');
  });

  it('sets data-node-state and .tg-hero-panel--active when active and shows concise idle summary', () => {
    const [status, setStatus] = createSignal<NodeLifecycleState>('idle');
    const { container } = render(() => (
      <VolunteerHero
        status={status()}
        workerId={status() === 'idle' ? null : 'worker-active-9'}
        deviceName="Studio"
        concurrency={2}
        wakeLockEnabled={false}
        wakeLockSupported={true}
        wakeLockActive={false}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        activeTasks={[]}
        completedCount={0}
        failedCount={0}
        avgDurationMs={null}
        errorMessage={null}
        capabilities={SAMPLE_CAPS}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));

    const hero = container.querySelector('.tg-hero-panel') as HTMLElement;
    expect(hero).toHaveAttribute('data-node-state', 'idle');
    expect(hero).not.toHaveClass('tg-hero-panel--active');
    expect(
      screen.getByText('14 cores · WebGPU FP16 · 32 GiB · WebNN NPU')
    ).toBeInTheDocument();

    setStatus('online');
    expect(hero).toHaveAttribute('data-node-state', 'online');
    expect(hero).toHaveClass('tg-hero-panel--active');
    expect(screen.queryByText('14 cores · WebGPU FP16 · 32 GiB · WebNN NPU')).not.toBeInTheDocument();
  });

  it('renders a direct HTTPS :8443 upgrade link on plain LAN HTTP when not a secure context', () => {
    const origSecure = Object.getOwnPropertyDescriptor(window, 'isSecureContext');
    const origLocation = Object.getOwnPropertyDescriptor(window, 'location');

    try {
      Object.defineProperty(window, 'isSecureContext', {
        configurable: true,
        value: false
      });
      Object.defineProperty(window, 'location', {
        configurable: true,
        value: {
          protocol: 'http:',
          hostname: '192.0.2.50',
          port: '8765',
          host: '192.0.2.50:8765',
          origin: 'http://192.0.2.50:8765',
          href: 'http://192.0.2.50:8765/',
          pathname: '/',
          search: ''
        }
      });

      render(() => (
        <VolunteerHero
          status="idle"
          workerId={null}
          deviceName="Phone"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://192.0.2.50:8765"
          activeTasks={[]}
          completedCount={0}
          failedCount={0}
          avgDurationMs={null}
          errorMessage={null}
          capabilities={MINIMAL_CAPS}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));

      const link = screen.getByRole('link', { name: /https:\/\/192\.0\.2\.50:8443/i });
      expect(link).toBeInTheDocument();
      expect(link).toHaveAttribute('href', 'https://192.0.2.50:8443');
    } finally {
      if (origSecure) {
        Object.defineProperty(window, 'isSecureContext', origSecure);
      } else {
        delete (window as { isSecureContext?: boolean }).isSecureContext;
      }
      if (origLocation) {
        Object.defineProperty(window, 'location', origLocation);
      }
    }
  });
});

describe('FleetPanel', () => {
  it('renders summary stat pills, multi-device rows, and highlights local device', () => {
    const { container } = render(() => (
      <FleetPanel
        workers={REMOTE_WORKERS}
        localWorkerId="worker-mac-1234"
        connected={true}
      />
    ));

    const summary = container.querySelector('.fleet-summary') as HTMLElement;
    expect(within(summary).getByText('Online')).toBeInTheDocument();
    expect(within(summary).getByText('Busy')).toBeInTheDocument();
    expect(within(summary).getByText('Total Cores')).toBeInTheDocument();
    expect(within(summary).getByText('22')).toBeInTheDocument();
    expect(within(summary).getByText('WebGPU Nodes')).toBeInTheDocument();
    expect(within(summary).getByText('NPU Nodes')).toBeInTheDocument();

    expect(screen.getByText('Work MacBook Pro')).toBeInTheDocument();
    expect(screen.getByText('This device')).toBeInTheDocument();
    expect(screen.getByText('Steam Deck')).toBeInTheDocument();
    expect(screen.getByText('Apple M3 Max')).toBeInTheDocument();
    expect(screen.getByText('Van Gogh RDNA2')).toBeInTheDocument();
    expect(screen.getByText('14 cores')).toBeInTheDocument();
    expect(screen.getByText('8 cores')).toBeInTheDocument();
    expect(screen.getByText('32 GiB')).toBeInTheDocument();
    expect(screen.getByText('16 GiB')).toBeInTheDocument();
    expect(screen.getByText('webnn-npu')).toBeInTheDocument();
    expect(screen.getByText(/4\.25 TFLOPS/i)).toBeInTheDocument();
    expect(screen.getByText(/820 GFLOPS/i)).toBeInTheDocument();
    expect(screen.getAllByText('Live').length).toBeGreaterThanOrEqual(2);
  });

  it('shows empty state and Reconnecting badge when no workers are registered', () => {
    render(() => <FleetPanel workers={[]} localWorkerId={null} connected={false} />);
    expect(screen.getByText(/No devices are currently registered/i)).toBeInTheDocument();
    expect(screen.getByText('Reconnecting')).toBeInTheDocument();
  });

  it('highlights the selected fleet row from radar or row click and clears selection', () => {
    const { container } = render(() => (
      <FleetPanel
        workers={REMOTE_WORKERS}
        localWorkerId="worker-mac-1234"
        connected={true}
      />
    ));

    const radarNode = container.querySelector(
      '.tg-radar-node[data-worker-id="worker-deck-5678"]'
    ) as HTMLElement;
    expect(radarNode).toBeInTheDocument();
    fireEvent.click(radarNode);

    const selectedRow = container.querySelector(
      'tr[data-worker-id="worker-deck-5678"]'
    ) as HTMLElement;
    expect(selectedRow).toHaveClass('selected-row');
    expect(selectedRow).toHaveAttribute('data-selected', 'true');
    expect(screen.getByTestId('radar-detail-pill')).toHaveTextContent('Steam Deck');
    expect(screen.getByText(/Focused row:/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Clear selection' }));
    expect(selectedRow).not.toHaveClass('selected-row');
    expect(selectedRow).not.toHaveAttribute('data-selected');
    expect(screen.queryByTestId('radar-detail-pill')).not.toBeInTheDocument();
  });

  it('renders crisp battery pills for charging, discharging, and low battery workers and omits when absent', () => {
    const now = Date.now();
    const workers: WorkerRecord[] = [
      {
        ...REMOTE_WORKERS[0]!,
        id: 'w-charging',
        name: 'Laptop Charging',
        telemetry: {
          sampledAt: now,
          activeLanes: 1,
          maxLanes: 4,
          tasksPerMin: 2,
          avgTaskMs: 120,
          connectionState: 'connected',
          batteryLevel: 0.84,
          batteryCharging: true
        }
      },
      {
        ...REMOTE_WORKERS[1]!,
        id: 'w-low',
        name: 'Deck Low Battery',
        telemetry: {
          sampledAt: now,
          activeLanes: 0,
          maxLanes: 2,
          tasksPerMin: 0,
          avgTaskMs: 0,
          connectionState: 'connected',
          batteryLevel: 0.18,
          batteryCharging: false
        }
      },
      {
        ...REMOTE_WORKERS[1]!,
        id: 'w-discharging',
        name: 'iPad On Battery',
        telemetry: {
          sampledAt: now,
          activeLanes: 0,
          maxLanes: 2,
          tasksPerMin: 0,
          avgTaskMs: 0,
          connectionState: 'connected',
          batteryLevel: 0.62,
          batteryCharging: false
        }
      },
      {
        ...REMOTE_WORKERS[1]!,
        id: 'w-nobat',
        name: 'Desktop Tower',
        telemetry: {
          sampledAt: now,
          activeLanes: 0,
          maxLanes: 8,
          tasksPerMin: 0,
          avgTaskMs: 0,
          connectionState: 'connected'
        }
      }
    ];

    const { container } = render(() => (
      <FleetPanel workers={workers} localWorkerId={null} connected={true} />
    ));

    const chargingRow = container.querySelector('tr[data-worker-id="w-charging"]') as HTMLElement;
    const chargingPill = within(chargingRow).getByTestId('battery-pill');
    expect(chargingPill).toHaveTextContent('⚡ 84%');
    expect(chargingPill).toHaveAttribute('aria-label', 'Battery 84%, charging');
    expect(chargingPill).not.toHaveAttribute('data-battery-low');

    const lowRow = container.querySelector('tr[data-worker-id="w-low"]') as HTMLElement;
    const lowPill = within(lowRow).getByTestId('battery-pill');
    expect(lowPill).toHaveTextContent('18%');
    expect(lowPill).toHaveAttribute('data-battery-low', 'true');
    expect(lowPill.className).toContain('amber');

    const dischargingRow = container.querySelector('tr[data-worker-id="w-discharging"]') as HTMLElement;
    const dischargingPill = within(dischargingRow).getByTestId('battery-pill');
    expect(dischargingPill).toHaveTextContent('62%');
    expect(dischargingPill).not.toHaveAttribute('data-battery-low');

    const noBatRow = container.querySelector('tr[data-worker-id="w-nobat"]') as HTMLElement;
    expect(within(noBatRow).queryByTestId('battery-pill')).not.toBeInTheDocument();
  });
});

describe('VolunteerHero battery readout', () => {
  it('displays live reactive battery readout in telemetry strip and amber tint when low discharging', () => {
    const [tel, setTel] = createSignal({
      sampledAt: Date.now(),
      activeLanes: 1,
      maxLanes: 4,
      tasksPerMin: 3,
      avgTaskMs: 100,
      networkRttMs: 12,
      connectionState: 'connected' as const,
      batteryLevel: 0.84,
      batteryCharging: true
    });

    render(() => (
      <VolunteerHero
        status="online"
        workerId="worker-bat-1"
        deviceName="MacBook"
        concurrency={4}
        wakeLockEnabled={true}
        wakeLockSupported={true}
        wakeLockActive={true}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        activeTasks={[]}
        completedCount={1}
        failedCount={0}
        avgDurationMs={100}
        errorMessage={null}
        lastTelemetry={tel()}
        defaultSettingsOpen={true}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));

    const bat = screen.getByTestId('hero-battery');
    expect(bat).toHaveTextContent('⚡ 84%');
    expect(bat).not.toHaveAttribute('data-battery-low');

    setTel({ ...tel(), batteryLevel: 0.15, batteryCharging: false });
    expect(screen.getByTestId('hero-battery')).toHaveTextContent('15%');
    expect(screen.getByTestId('hero-battery')).toHaveAttribute('data-battery-low', 'true');
  });
});

describe('FleetRadar', () => {
  const MIXED_WORKERS: WorkerRecord[] = [
    {
      id: 'w-gpu',
      name: 'GPU Rig',
      status: 'busy',
      capabilities: {
        ...SAMPLE_CAPS,
        npu: false,
        npuBackend: undefined,
        webgpu: true
      },
      completedTasks: 9,
      failedTasks: 0,
      lastHeartbeatAt: Date.now() - 1_000,
      connectedAt: Date.now() - 60_000
    },
    {
      id: 'w-npu',
      name: 'NPU Laptop',
      status: 'online',
      capabilities: {
        ...SAMPLE_CAPS,
        npu: true,
        npuBackend: 'webnn-npu'
      },
      completedTasks: 5,
      failedTasks: 0,
      lastHeartbeatAt: Date.now() - 2_000,
      connectedAt: Date.now() - 60_000
    },
    {
      id: 'w-cpu',
      name: 'CPU Box',
      status: 'online',
      capabilities: {
        ...MINIMAL_CAPS,
        cores: 8,
        cpuGflops: 24.5
      },
      completedTasks: 3,
      failedTasks: 1,
      lastHeartbeatAt: Date.now() - 3_000,
      connectedAt: Date.now() - 60_000
    },
    {
      id: 'w-off',
      name: 'Offline Node',
      status: 'offline',
      capabilities: {
        ...MINIMAL_CAPS,
        cores: 4
      },
      completedTasks: 1,
      failedTasks: 0,
      lastHeartbeatAt: Date.now() - 90_000,
      connectedAt: Date.now() - 120_000
    }
  ];

  it('renders standing-by empty state when no workers exist', () => {
    render(() => <FleetRadar workers={[]} localWorkerId={null} />);
    expect(screen.getByTestId('fleet-radar')).toBeInTheDocument();
    expect(
      screen.getByRole('group', { name: /0 devices connected, standing by/i })
    ).toBeInTheDocument();
    expect(screen.getByText(/Radar standing by/i)).toBeInTheDocument();
    expect(screen.queryByTestId('radar-detail-pill')).not.toBeInTheDocument();
  });

  it('renders WebGPU, NPU, and CPU nodes while hiding offline nodes and supports click + Enter selection', () => {
    const [selectedId, setSelectedId] = createSignal<string | null>(null);
    const { container } = render(() => (
      <FleetRadar
        workers={MIXED_WORKERS}
        localWorkerId="w-gpu"
        selectedWorkerId={selectedId()}
        onSelectWorker={setSelectedId}
      />
    ));

    const gpuNode = container.querySelector('.tg-radar-node[data-worker-id="w-gpu"]') as HTMLElement;
    const npuNode = container.querySelector('.tg-radar-node[data-worker-id="w-npu"]') as HTMLElement;
    const cpuNode = container.querySelector('.tg-radar-node[data-worker-id="w-cpu"]') as HTMLElement;
    const offNode = container.querySelector('.tg-radar-node[data-worker-id="w-off"]');

    expect(gpuNode).toHaveAttribute('data-tier', 'webgpu');
    expect(npuNode).toHaveAttribute('data-tier', 'npu');
    expect(cpuNode).toHaveAttribute('data-tier', 'cpu');
    expect(offNode).toBeNull();

    fireEvent.click(gpuNode);
    const pill = screen.getByTestId('radar-detail-pill');
    expect(pill).toHaveTextContent('GPU Rig');
    expect(pill).toHaveTextContent('Local node');
    expect(gpuNode).toHaveAttribute('aria-pressed', 'true');

    fireEvent.keyDown(npuNode, { key: 'Enter' });
    expect(screen.getByTestId('radar-detail-pill')).toHaveTextContent('NPU Laptop');
    expect(screen.getByTestId('radar-detail-pill')).toHaveTextContent('WebGPU + NPU');
    expect(npuNode).toHaveAttribute('aria-pressed', 'true');

    fireEvent.keyDown(npuNode, { key: 'Escape' });
    expect(screen.queryByTestId('radar-detail-pill')).not.toBeInTheDocument();
  });
});

describe('JobsPanel', () => {
  it('renders progress bars, launches demos, cancels jobs, and expands JSON results', async () => {
    const onLaunchDemo = vi.fn();
    const onOpenEnqueueModal = vi.fn();
    const onCancelJob = vi.fn();
    const onFetchJobResults = vi.fn(async () => SAMPLE_TASKS);

    render(() => (
      <JobsPanel
        jobs={SAMPLE_JOBS}
        onLaunchDemo={onLaunchDemo}
        onOpenEnqueueModal={onOpenEnqueueModal}
        onCancelJob={onCancelJob}
        onFetchJobResults={onFetchJobResults}
      />
    ));

    expect(screen.getByText('Mandelbrot Mosaic (8 tiles)')).toBeInTheDocument();
    expect(screen.getByText('4 / 8 tasks complete')).toBeInTheDocument();
    expect(screen.getByText('50%')).toBeInTheDocument();
    expect(screen.getByRole('progressbar', { name: /Mandelbrot Mosaic/i })).toHaveAttribute(
      'aria-valuenow',
      '50'
    );

    fireEvent.click(screen.getByRole('button', { name: /Launch Mandelbrot Demo/i }));
    expect(onLaunchDemo).toHaveBeenCalledWith('mandelbrot');

    fireEvent.click(screen.getByRole('button', { name: /Launch MatMul Demo/i }));
    expect(onLaunchDemo).toHaveBeenCalledWith('matmul');

    fireEvent.click(screen.getByRole('button', { name: /Enqueue JSON Job/i }));
    expect(onOpenEnqueueModal).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(onCancelJob).toHaveBeenCalledWith('job-mandel-001');

    fireEvent.click(screen.getByRole('button', { name: 'View Results' }));
    expect(onFetchJobResults).toHaveBeenCalledWith('job-mandel-001');
    await waitFor(() => {
      expect(screen.getByText(/deadbeef/i)).toBeInTheDocument();
    });
    const resultsCollapse = screen
      .getByText(/deadbeef/i)
      .closest('.tg-collapse') as HTMLElement;
    expect(resultsCollapse).toHaveAttribute('data-open', 'true');
    expect(resultsCollapse).toHaveAttribute('aria-hidden', 'false');

    fireEvent.click(screen.getByRole('button', { name: 'Hide Results' }));
    expect(resultsCollapse).toBeInTheDocument();
    expect(resultsCollapse).toHaveAttribute('data-open', 'false');
    expect(resultsCollapse).toHaveAttribute('aria-hidden', 'true');
    expect(resultsCollapse).toHaveAttribute('inert');
  });

  it('renders MandelbrotMosaic inside expanded results when RGBA preview tiles exist', async () => {
    const origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = vi.fn(() => ({
      putImageData: vi.fn(),
      fillRect: vi.fn(),
      strokeRect: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      setLineDash: vi.fn(),
      createImageData: vi.fn((w: number, h: number) => ({
        width: w,
        height: h,
        data: new Uint8ClampedArray(w * h * 4)
      })),
      fillStyle: '',
      strokeStyle: '',
      lineWidth: 1
    })) as unknown as typeof HTMLCanvasElement.prototype.getContext;

    try {
      const tileTasks: TaskRecord[] = [
        {
          ...SAMPLE_TASKS[0],
          result: {
            tileX: 0,
            tileY: 0,
            width: 4,
            height: 4,
            previewRgbaBase64: encodeRgbaBase64(4, 4, 56, 189, 248)
          }
        }
      ];

      render(() => (
        <JobsPanel
          jobs={SAMPLE_JOBS}
          onLaunchDemo={vi.fn()}
          onOpenEnqueueModal={vi.fn()}
          onCancelJob={vi.fn()}
          onFetchJobResults={vi.fn(async () => tileTasks)}
        />
      ));

      fireEvent.click(screen.getByRole('button', { name: 'View Results' }));
      await waitFor(() => {
        expect(screen.getByText('1 / 4 tiles rendered')).toBeInTheDocument();
      });
    } finally {
      HTMLCanvasElement.prototype.getContext = origGetContext;
    }
  });

  it('shows empty state when no jobs are queued', () => {
    render(() => (
      <JobsPanel
        jobs={[]}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => [])}
      />
    ));
    expect(screen.getByText(/No jobs queued yet/i)).toBeInTheDocument();
  });

  it('collapses more than 12 checkpointed tasks behind "Show all N tasks"', async () => {
    const ckptTasks: TaskRecord[] = Array.from({ length: 15 }, (_, idx) => ({
      ...SAMPLE_TASKS[0]!,
      id: `task-ckpt-${idx}`,
      key: `tile-ckpt-${idx}`,
      status: idx < 2 ? 'leased' : 'completed',
      resumedFromCheckpoint: idx === 0,
      checkpoint: {
        taskId: `task-ckpt-${idx}`,
        jobId: 'job-mandel-001',
        seq: idx + 1,
        progress: 0.5,
        state: { row: idx },
        unitsDone: 5,
        unitsTotal: 10,
        stage: 'sweep',
        savedAt: Date.now() - 1000,
        workerId: 'worker-mac-1234'
      }
    }));

    const { container } = render(() => (
      <JobsPanel
        jobs={SAMPLE_JOBS}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => ckptTasks)}
      />
    ));

    fireEvent.click(screen.getByRole('button', { name: 'View Results' }));
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Show all 15 tasks' })).toBeInTheDocument();
    });

    const toggleBtn = screen.getByRole('button', { name: 'Show all 15 tasks' });
    expect(toggleBtn).toHaveAttribute('aria-expanded', 'false');
    expect(container.querySelectorAll('.tg-task-checkpoint-row')).toHaveLength(12);

    fireEvent.click(toggleBtn);
    expect(toggleBtn).toHaveAttribute('aria-expanded', 'true');
    expect(toggleBtn).toHaveTextContent('Show fewer tasks');
    expect(container.querySelectorAll('.tg-task-checkpoint-row')).toHaveLength(15);

    fireEvent.click(toggleBtn);
    expect(toggleBtn).toHaveAttribute('aria-expanded', 'false');
    expect(toggleBtn).toHaveTextContent('Show all 15 tasks');
    expect(container.querySelectorAll('.tg-task-checkpoint-row')).toHaveLength(12);
  });

  it('copies job ID pill, shows live ETA badge on running job, and exports JSON & NDJSON results', async () => {
    const origClipboard = navigator.clipboard;
    const origCreateObjectURL = URL.createObjectURL;
    const origRevokeObjectURL = URL.revokeObjectURL;
    const writeText = vi.fn(async () => {});
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText }
    });
    const createObjectURL = vi.fn(() => 'blob:tabgrid-test-download');
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, 'createObjectURL', {
      configurable: true,
      value: createObjectURL
    });
    Object.defineProperty(URL, 'revokeObjectURL', {
      configurable: true,
      value: revokeObjectURL
    });
    const anchorClickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(() => {});

    try {
      const runningJob: JobRecord = {
        ...SAMPLE_JOBS[0]!,
        id: 'job-eta-copy-999',
        status: 'running',
        totalTasks: 10,
        completedTasks: 5,
        pendingTasks: 3,
        leasedTasks: 2,
        createdAt: Date.now() - 10_000,
        updatedAt: Date.now() - 500
      };

      const { container } = render(() => (
        <JobsPanel
          jobs={[runningJob]}
          onLaunchDemo={vi.fn()}
          onOpenEnqueueModal={vi.fn()}
          onCancelJob={vi.fn()}
          onFetchJobResults={vi.fn(async () => SAMPLE_TASKS)}
        />
      ));

      const etaBadge = container.querySelector('.tg-job-eta') as HTMLElement;
      expect(etaBadge).toBeInTheDocument();
      expect(etaBadge.textContent).toMatch(/left/i);

      const copyPill = screen.getByRole('button', { name: /Copy job ID job-eta-copy-999/i });
      fireEvent.click(copyPill);
      await waitFor(() => {
        expect(writeText).toHaveBeenCalledWith('job-eta-copy-999');
        expect(copyPill).toHaveTextContent('Copied');
      });

      fireEvent.click(screen.getByRole('button', { name: 'View Results' }));
      await waitFor(() => {
        expect(screen.getByRole('button', { name: 'Download JSON' })).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Download NDJSON' })).toBeInTheDocument();
      });

      fireEvent.click(screen.getByRole('button', { name: 'Download JSON' }));
      fireEvent.click(screen.getByRole('button', { name: 'Download NDJSON' }));
      expect(createObjectURL).toHaveBeenCalledTimes(2);
      expect(anchorClickSpy).toHaveBeenCalledTimes(2);
    } finally {
      Object.defineProperty(navigator, 'clipboard', {
        configurable: true,
        value: origClipboard
      });
      Object.defineProperty(URL, 'createObjectURL', {
        configurable: true,
        value: origCreateObjectURL
      });
      Object.defineProperty(URL, 'revokeObjectURL', {
        configurable: true,
        value: origRevokeObjectURL
      });
    }
  });
});

describe('CommandPalette', () => {
  it('renders grouped commands, filters fuzzily, handles empty state, ArrowDown/Enter, and Escape', () => {
    const runNav = vi.fn();
    const runAction = vi.fn();
    const onClose = vi.fn();
    const commands: CommandItem[] = [
      {
        id: 'go-fleet',
        label: 'Go to Fleet',
        group: 'Navigation',
        shortcut: '2',
        keywords: ['devices', 'radar'],
        run: runNav
      },
      {
        id: 'launch-mandel',
        label: 'Launch Mandelbrot Demo',
        group: 'Jobs',
        hint: 'Dispatch fractal tiles',
        run: runAction
      }
    ];

    render(() => (
      <CommandPalette open={true} onClose={onClose} commands={commands} />
    ));

    expect(screen.getByRole('dialog', { name: 'Command palette' })).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Navigation' })).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'Jobs' })).toBeInTheDocument();

    const input = screen.getByRole('combobox', { name: 'Search commands' });

    fireEvent.input(input, { target: { value: 'zzzz-no-such-cmd' } });
    expect(screen.getByText('No matching commands')).toBeInTheDocument();

    fireEvent.input(input, { target: { value: 'mndb' } });
    expect(screen.getByRole('option', { name: /Launch Mandelbrot Demo/i })).toBeInTheDocument();
    expect(screen.queryByRole('option', { name: /Go to Fleet/i })).not.toBeInTheDocument();

    fireEvent.input(input, { target: { value: '' } });
    fireEvent.keyDown(input, { key: 'ArrowDown' });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(runAction).toHaveBeenCalledTimes(1);
    expect(runNav).not.toHaveBeenCalled();

    fireEvent.keyDown(input, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(2);
  });
});

describe('EnqueueModal', () => {
  it('validates invalid JSON and submits a valid preset JobSpec', async () => {
    const onClose = vi.fn();
    const onSubmit = vi.fn(async () => {});

    render(() => (
      <EnqueueModal open={true} onClose={onClose} onSubmit={onSubmit} />
    ));

    const textarea = screen.getByRole('textbox');
    fireEvent.input(textarea, { target: { value: '{not valid json' } });
    expect(screen.getByRole('alert')).toHaveTextContent(/Invalid JSON/i);
    expect(screen.getByRole('button', { name: 'Enqueue Job' })).toBeDisabled();

    fireEvent.click(screen.getByRole('button', { name: 'MatMul Preset' }));
    expect(screen.getByRole('button', { name: 'Enqueue Job' })).not.toBeDisabled();

    fireEvent.click(screen.getByRole('button', { name: 'Enqueue Job' }));
    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledTimes(1);
    });
  });

  it('applies Prime Sieve, Mandelbrot, JS Module, and WebGPU presets cleanly', () => {
    render(() => (
      <EnqueueModal open={true} onClose={vi.fn()} onSubmit={vi.fn(async () => {})} />
    ));

    fireEvent.click(screen.getByRole('button', { name: 'Prime Sieve Preset' }));
    expect(screen.getByRole('status')).toHaveTextContent(/Prime Sieve/i);

    fireEvent.click(screen.getByRole('button', { name: 'JS Module Template' }));
    expect(screen.getByRole('status')).toHaveTextContent(/Custom JS Module Job/i);

    fireEvent.click(screen.getByRole('button', { name: 'WebGPU Template' }));
    expect(screen.getByRole('status')).toHaveTextContent(/WebGPU Compute Job/i);

    fireEvent.click(screen.getByRole('button', { name: 'Mandelbrot Preset' }));
    expect(screen.getByRole('status')).toHaveTextContent(/Mandelbrot/i);
  });

  it('loads a dropped JSON file and displays its filename', async () => {
    render(() => (
      <EnqueueModal open={true} onClose={vi.fn()} onSubmit={vi.fn(async () => {})} />
    ));

    const dropZone = screen.getByTestId('json-drop-zone');
    const specJson = JSON.stringify({
      name: 'Dropped Test Job',
      tasks: [{ key: 'k0', executor: 'builtin-demo', payload: { demo: 'prime-sieve', start: 2, end: 50 } }]
    });
    const fakeFile = {
      name: 'my-job.json',
      text: async () => specJson
    };

    fireEvent.dragEnter(dropZone);
    expect(screen.getByText(/Release to load JSON job spec/i)).toBeInTheDocument();

    fireEvent.drop(dropZone, {
      dataTransfer: { files: [fakeFile] }
    });

    await waitFor(() => {
      expect(screen.getByText('my-job.json')).toBeInTheDocument();
      expect(screen.getByRole('status')).toHaveTextContent(/Dropped Test Job/i);
    });
  });

  it('rejects files larger than 5 MiB before reading file text', async () => {
    const onClose = vi.fn();
    render(() => (
      <EnqueueModal open={true} onClose={onClose} onSubmit={vi.fn(async () => {})} />
    ));

    const textSpy = vi.fn(async () => '{}');
    const oversizedFile = {
      name: 'huge.json',
      size: 5 * 1024 * 1024 + 1,
      text: textSpy
    } as unknown as File;

    const dropZone = screen.getByTestId('json-drop-zone');
    fireEvent.drop(dropZone, {
      dataTransfer: { files: [oversizedFile] }
    });

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(/5 MiB/i);
    });
    expect(textSpy).not.toHaveBeenCalled();
  });

  it('closes when Escape is pressed inside the dialog', () => {
    const onClose = vi.fn();
    render(() => (
      <EnqueueModal open={true} onClose={onClose} onSubmit={vi.fn(async () => {})} />
    ));

    const dialog = screen.getByRole('dialog');
    fireEvent.keyDown(dialog, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});

describe('ActivityFeed', () => {
  it('filters entries with pill buttons, shows per-level counts, and clears log', () => {
    const onClear = vi.fn();
    const entries: ActivityEntry[] = [
      {
        id: '1',
        timestamp: Date.now(),
        level: 'success',
        source: 'task',
        message: 'Tile completed'
      },
      {
        id: '2',
        timestamp: Date.now(),
        level: 'error',
        source: 'worker',
        message: 'Network timeout'
      },
      {
        id: '3',
        timestamp: Date.now(),
        level: 'info',
        source: 'probe',
        message: 'Probed 14 cores'
      }
    ];

    render(() => <ActivityFeed entries={entries} onClear={onClear} />);
    expect(screen.getByText('Tile completed')).toBeInTheDocument();
    expect(screen.getByText('Network timeout')).toBeInTheDocument();
    expect(screen.getByText('Probed 14 cores')).toBeInTheDocument();

    const filterGroup = screen.getByRole('group', { name: /Filter activity level/i });
    expect(within(filterGroup).getByRole('button', { name: /All\s*3/i })).toHaveAttribute(
      'aria-pressed',
      'true'
    );
    expect(within(filterGroup).getByRole('button', { name: /Success\s*1/i })).toBeInTheDocument();
    expect(within(filterGroup).getByRole('button', { name: /Error\s*1/i })).toBeInTheDocument();
    expect(within(filterGroup).getByRole('button', { name: /Warn\s*0/i })).toBeInTheDocument();

    fireEvent.click(within(filterGroup).getByRole('button', { name: /Error/i }));
    expect(screen.queryByText('Tile completed')).not.toBeInTheDocument();
    expect(screen.getByText('Network timeout')).toBeInTheDocument();

    fireEvent.click(within(filterGroup).getByRole('button', { name: /Warn/i }));
    expect(screen.getByText(/No warn events recorded yet/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Show all \(3\)/i }));
    expect(screen.getByText('Tile completed')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Clear' }));
    expect(onClear).toHaveBeenCalledTimes(1);
  });

  it('shows empty state and disables Clear when no entries exist', () => {
    render(() => <ActivityFeed entries={[]} onClear={vi.fn()} />);
    expect(screen.getByText('No activity events yet.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Clear' })).toBeDisabled();
  });
});

describe('ToastHost', () => {
  it('renders toast items with appropriate ARIA roles and fires dismiss callback', () => {
    const onDismiss = vi.fn();
    const toasts: ToastItem[] = [
      {
        id: 't-1',
        level: 'success',
        title: 'Subscribed',
        message: 'Connected to grid',
        timestamp: Date.now(),
        durationMs: 0
      },
      {
        id: 't-2',
        level: 'error',
        title: 'Failed',
        message: 'Request timed out',
        timestamp: Date.now(),
        durationMs: 0
      }
    ];

    render(() => <ToastHost toasts={toasts} onDismiss={onDismiss} />);
    expect(screen.getByRole('region', { name: 'Notifications' })).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent('Connected to grid');
    expect(screen.getByRole('alert')).toHaveTextContent('Request timed out');

    const dismissButtons = screen.getAllByRole('button', { name: 'Dismiss notification' });
    expect(dismissButtons).toHaveLength(2);
    fireEvent.click(dismissButtons[0]!);
    expect(onDismiss).toHaveBeenCalledWith('t-1');
  });

  it('keeps the aria-live container permanently mounted and top-pinned when toasts list is empty', () => {
    render(() => <ToastHost toasts={[]} onDismiss={vi.fn()} />);
    const region = screen.getByRole('region', { name: 'Notifications' });
    expect(region).toBeInTheDocument();
    expect(region).toHaveAttribute('aria-live', 'polite');
    expect(region.className).toContain('top-4');
    expect(region.className).toContain('flex-col-reverse');
    expect(region.className).toContain('pointer-events-none');
    expect(screen.queryByRole('status')).not.toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Dismiss notification' })).not.toBeInTheDocument();
  });
});

describe('App', () => {
  function stubAppFetch() {
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/api/snapshot')) {
        return new Response(
          JSON.stringify({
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
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.includes('/api/metrics')) {
        return new Response(
          JSON.stringify({
            generatedAt: Date.now(),
            summary: {
              totalExecutions: 0,
              completed: 0,
              failed: 0,
              expired: 0,
              successRate: 0,
              totalComputeMs: 0,
              avgMs: 0,
              p50Ms: 0,
              p95Ms: 0,
              tasksPerMin: 0
            },
            devices: [],
            executors: [],
            timeline: [],
            recent: []
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.includes('/api/diagnostics')) {
        return new Response(JSON.stringify({ events: [] }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        });
      }
      return new Response('{}', { status: 200 });
    }) as typeof fetch;
  }

  it('renders 4 accessible tabs and switches panels cleanly', async () => {
    stubAppFetch();
    render(() => <App />);

    const tablist = screen.getByRole('tablist', { name: /TabGrid Views/i });
    const tabs = within(tablist).getAllByRole('tab');
    expect(tabs).toHaveLength(4);
    expect(tabs[0]).toHaveTextContent('This Device');
    expect(tabs[1]).toHaveTextContent(/Fleet/);
    expect(tabs[2]).toHaveTextContent(/Jobs/);
    expect(tabs[3]).toHaveTextContent('History & Metrics');

    expect(tabs[0]).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByRole('tabpanel')).toHaveAttribute('aria-labelledby', tabs[0]!.id);
    expect(screen.getByRole('heading', { name: /This Device \(Volunteer Node\)/i })).toBeInTheDocument();
    expect(within(screen.getByRole('tabpanel')).getByText('Join via Terminal').closest('summary')).toHaveAttribute('aria-expanded', 'false');

    fireEvent.click(tabs[1]!);
    expect(tabs[1]).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByRole('heading', { name: /Connected Fleet/i })).toBeInTheDocument();
    expect(within(screen.getByRole('tabpanel')).getByText('Join via Terminal').closest('summary')).toHaveAttribute('aria-expanded', 'false');

    fireEvent.click(tabs[2]!);
    expect(tabs[2]).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByRole('heading', { name: /Jobs & Queue/i })).toBeInTheDocument();

    fireEvent.click(tabs[3]!);
    expect(tabs[3]).toHaveAttribute('aria-selected', 'true');
    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Cross-Device Observability/i })).toBeInTheDocument();
    });
  });

  it('toggles dark/light theme and updates document.documentElement.dataset.theme', () => {
    stubAppFetch();
    render(() => <App />);

    expect(document.documentElement.dataset.theme).toBe('dark');
    const toggle = screen.getByRole('button', { name: /Switch to light theme/i });
    expect(toggle).toHaveAttribute('aria-pressed', 'false');

    fireEvent.click(toggle);
    expect(document.documentElement.dataset.theme).toBe('light');
    expect(screen.getByRole('button', { name: /Switch to dark theme/i })).toHaveAttribute(
      'aria-pressed',
      'true'
    );

    fireEvent.click(screen.getByRole('button', { name: /Switch to dark theme/i }));
    expect(document.documentElement.dataset.theme).toBe('dark');
  });

  it('supports Ctrl+K command palette, 1-4 tab shortcuts, and ignores shortcuts inside inputs', async () => {
    stubAppFetch();
    render(() => <App />);

    // 1-4 shortcuts switch tabs
    fireEvent.keyDown(window, { key: '2' });
    expect(screen.getByRole('heading', { name: /Connected Fleet/i })).toBeInTheDocument();

    fireEvent.keyDown(window, { key: '3' });
    expect(screen.getByRole('heading', { name: /Jobs & Queue/i })).toBeInTheDocument();

    fireEvent.keyDown(window, { key: '4' });
    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Cross-Device Observability/i })).toBeInTheDocument();
    });

    fireEvent.keyDown(window, { key: '1' });
    expect(screen.getByRole('heading', { name: /This Device \(Volunteer Node\)/i })).toBeInTheDocument();

    // Typing "2" inside an <input> must NOT switch tabs
    const tagInput = screen.getByLabelText(/Add capability tag/i);
    tagInput.focus();
    fireEvent.keyDown(tagInput, { key: '2' });
    expect(screen.getByRole('heading', { name: /This Device \(Volunteer Node\)/i })).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: /Connected Fleet/i })).not.toBeInTheDocument();

    // Ctrl+K opens Command Palette, filter + Enter runs navigation
    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    expect(screen.getByRole('dialog', { name: 'Command palette' })).toBeInTheDocument();

    const paletteInput = screen.getByRole('combobox', { name: 'Search commands' });
    fireEvent.input(paletteInput, { target: { value: 'fleet' } });
    fireEvent.keyDown(paletteInput, { key: 'Enter' });

    expect(screen.queryByRole('dialog', { name: 'Command palette' })).not.toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /Connected Fleet/i })).toBeInTheDocument();
  });

  it('keeps Device Hardware, Join via Terminal, and Activity Log drawers collapsed on initial render of This Device', () => {
    stubAppFetch();
    const { container } = render(() => <App />);

    const panel = container.querySelector('#panel-device') as HTMLElement;
    expect(panel).toBeInTheDocument();

    const drawerLabels = ['Device Hardware', 'Join via Terminal', 'Activity Log'];
    for (const label of drawerLabels) {
      const summary = within(panel).getByText(label).closest('summary') as HTMLElement;
      expect(summary).toBeInTheDocument();
      const details = summary.closest('details') as HTMLDetailsElement;
      expect(details).toBeInTheDocument();
      expect(details.open).toBe(false);
    }

    const heroDetails = panel.querySelector('.tg-hero-panel details') as HTMLDetailsElement;
    expect(heroDetails).toBeInTheDocument();
    expect(heroDetails.open).toBe(false);
  });
});

describe('TerminalJoinCard', () => {
  const originalClipboard = navigator.clipboard;

  afterEach(() => {
    vi.useRealTimers();
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: originalClipboard
    });
  });

  it('builds all 3 platform commands using the normalized live coordinatorUrl', () => {
    render(() => <TerminalJoinCard coordinatorUrl="https://grid.example.com:8765///" />);

    const code = screen.getByTestId('terminal-join-command');
    const group = screen.getByRole('group', { name: 'Terminal platform' });

    const posixBtn = within(group).getByRole('button', { name: 'macOS / Linux' });
    const psBtn = within(group).getByRole('button', { name: 'PowerShell' });
    const nodeBtn = within(group).getByRole('button', { name: 'Direct Node' });

    expect(posixBtn).toHaveAttribute('aria-pressed', 'true');
    expect(code).toHaveTextContent("curl -fsSL 'https://grid.example.com:8765/join.sh' | sh");

    fireEvent.click(psBtn);
    expect(psBtn).toHaveAttribute('aria-pressed', 'true');
    expect(posixBtn).toHaveAttribute('aria-pressed', 'false');
    expect(code).toHaveTextContent("irm 'https://grid.example.com:8765/join.ps1' | iex");

    fireEvent.click(nodeBtn);
    expect(nodeBtn).toHaveAttribute('aria-pressed', 'true');
    expect(psBtn).toHaveAttribute('aria-pressed', 'false');
    expect(code).toHaveTextContent(
      "curl -fsSL 'https://grid.example.com:8765/join.mjs' -o tabgrid-join.mjs && node tabgrid-join.mjs"
    );

    expect(
      screen.getByText(
        'No git clone or npm install needed – paste into any terminal with Node 20+.'
      )
    ).toBeInTheDocument();
  });

  it('copies the active command with navigator.clipboard, invokes onCopied, and shows Copied! for 2 seconds', async () => {
    vi.useFakeTimers();
    const writeText = vi.fn(async () => {});
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText }
    });
    const onCopied = vi.fn();

    render(() => (
      <TerminalJoinCard
        coordinatorUrl="http://192.168.1.40:8765"
        onCopied={onCopied}
        compact
      />
    ));

    fireEvent.click(screen.getByRole('button', { name: 'PowerShell' }));
    const expectedCmd = "irm 'http://192.168.1.40:8765/join.ps1' | iex";

    fireEvent.click(screen.getByRole('button', { name: /Copy terminal join command/i }));

    await Promise.resolve();
    await Promise.resolve();

    expect(writeText).toHaveBeenCalledTimes(1);
    expect(writeText).toHaveBeenCalledWith(expectedCmd);
    expect(onCopied).toHaveBeenCalledWith(expectedCmd);
    expect(screen.getByRole('button', { name: 'Copied!' })).toBeInTheDocument();

    vi.advanceTimersByTime(2000);
    expect(
      screen.getByRole('button', { name: /Copy terminal join command/i })
    ).toHaveTextContent('Copy');
  });

  it('falls back to textarea execCommand copy when navigator.clipboard is unavailable', async () => {
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: undefined
    });
    const execCommand = vi.fn(() => true);
    Object.defineProperty(document, 'execCommand', {
      configurable: true,
      value: execCommand
    });
    const onCopied = vi.fn();

    render(() => (
      <TerminalJoinCard
        coordinatorUrl="http://10.0.0.5:8765"
        onCopied={onCopied}
      />
    ));

    fireEvent.click(screen.getByRole('button', { name: /Copy terminal join command/i }));

    await waitFor(() => {
      expect(execCommand).toHaveBeenCalledWith('copy');
      expect(onCopied).toHaveBeenCalledWith("curl -fsSL 'http://10.0.0.5:8765/join.sh' | sh");
      expect(screen.getByRole('button', { name: 'Copied!' })).toBeInTheDocument();
    });
  });

  it('falls back to window.location.origin when coordinatorUrl is empty', () => {
    render(() => <TerminalJoinCard coordinatorUrl="" />);
    expect(screen.getByTestId('terminal-join-command')).toHaveTextContent(
      `curl -fsSL '${window.location.origin.replace(/\/+$/, '')}/join.sh' | sh`
    );
  });

  it('rejects unsafe schemes and shell metacharacters to prevent command injection', () => {
    const payloads = [
      'javascript:alert(1)',
      'file:///etc/passwd',
      'http://evil.com:8765; rm -rf /',
      'http://evil.com/$(whoami)',
      "http://evil.com' | sh #",
      'http://evil.com/`id`',
      'http://evil.com/\nwhoami'
    ];
    for (const payload of payloads) {
      const { unmount } = render(() => <TerminalJoinCard coordinatorUrl={payload} />);
      const text = screen.getByTestId('terminal-join-command').textContent ?? '';
      expect(text).toBe(
        `curl -fsSL '${window.location.origin.replace(/\/+$/, '')}/join.sh' | sh`
      );
      unmount();
    }
  });
});

describe('Live Telemetry, Reconnecting Banner, Checkpoint Badges & Diagnostics', () => {
  it('renders VolunteerHero reconnecting banner and live Performance & Goal Telemetry strip', () => {
    const onStop = vi.fn();
    render(() => (
      <VolunteerHero
        status="reconnecting"
        workerId="worker-live-7"
        deviceName="Studio-M3"
        concurrency={4}
        wakeLockEnabled={true}
        wakeLockSupported={true}
        wakeLockActive={false}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        activeTasks={[]}
        completedCount={5}
        failedCount={0}
        avgDurationMs={320}
        errorMessage={null}
        reconnectAttempts={3}
        lastTelemetry={{
          sampledAt: Date.now(),
          networkRttMs: 18.4,
          heapUsedMb: 64.2,
          heapTotalMb: 128,
          cpuLoadPct: 47.6,
          activeLanes: 2,
          maxLanes: 4,
          tasksPerMin: 12,
          avgTaskMs: 320,
          connectionState: 'reconnecting'
        }}
        lastGoal={{
          progress: 0.6,
          unitsDone: 6,
          unitsTotal: 10,
          unitLabel: 'tiles',
          unitsPerSec: 2.5,
          etaMs: 12_000,
          stage: 'render'
        }}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={onStop}
      />
    ));

    expect(screen.getByTestId('node-status')).toHaveTextContent('Reconnecting...');
    const banner = screen
      .getAllByRole('status')
      .find((el) => el.textContent?.includes('Connection lost'));
    expect(banner).toBeDefined();
    expect(banner).toHaveTextContent(
      'Connection lost – in-flight work ceased. Waiting to resubscribe (attempt 3)...'
    );

    const strip = screen.getByTestId('perf-goal-strip');
    expect(strip).toHaveTextContent('18 ms');
    expect(strip).toHaveTextContent('64.2 / 128 MB');
    expect(strip).toHaveTextContent('48%');
    expect(strip).toHaveTextContent('render');
    expect(strip).toHaveTextContent('6 / 10 tiles');
    expect(strip).toHaveTextContent('2.5 tiles/s');
    expect(strip).toHaveTextContent('ETA 12s');

    fireEvent.click(screen.getByRole('button', { name: /Force Stop/i }));
    expect(onStop).toHaveBeenCalledTimes(1);
  });

  it('displays live RTT, Heap/CPU, and goal progress in FleetPanel', () => {
    const telemetryWorkers: WorkerRecord[] = [
      {
        ...REMOTE_WORKERS[0]!,
        status: 'reconnecting',
        telemetry: {
          sampledAt: Date.now(),
          networkRttMs: 22.1,
          heapUsedMb: 92,
          cpuLoadPct: 71,
          activeLanes: 1,
          maxLanes: 4,
          tasksPerMin: 8,
          avgTaskMs: 410,
          connectionState: 'reconnecting'
        },
        goal: {
          progress: 0.75,
          unitsDone: 3,
          unitsTotal: 4,
          stage: 'reduce'
        }
      }
    ];

    render(() => (
      <FleetPanel
        workers={telemetryWorkers}
        localWorkerId={null}
        connected={true}
      />
    ));

    expect(screen.getByText('reconnecting')).toBeInTheDocument();
    expect(screen.getByText('RTT 22 ms')).toBeInTheDocument();
    expect(screen.getByText('92 MB · 71% CPU')).toBeInTheDocument();
    expect(screen.getByText('reduce · 3/4')).toBeInTheDocument();
  });

  it('renders checkpoint badge and resumed pill in JobsPanel expanded results', async () => {
    const ckptTasks: TaskRecord[] = [
      {
        ...SAMPLE_TASKS[0]!,
        id: 'task-ckpt-1',
        key: 'tile-ckpt-0',
        status: 'leased',
        resumedFromCheckpoint: true,
        checkpoint: {
          taskId: 'task-ckpt-1',
          jobId: 'job-mandel-001',
          seq: 3,
          progress: 0.6,
          state: { row: 60 },
          unitsDone: 60,
          unitsTotal: 100,
          stage: 'sweep',
          savedAt: Date.now() - 1000,
          workerId: 'worker-mac-1234'
        }
      }
    ];

    render(() => (
      <JobsPanel
        jobs={SAMPLE_JOBS}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => ckptTasks)}
      />
    ));

    fireEvent.click(screen.getByRole('button', { name: 'View Results' }));
    await waitFor(() => {
      expect(screen.getByText('ckpt #3 · 60%')).toBeInTheDocument();
      expect(screen.getByText('resumed')).toBeInTheDocument();
    });
  });

  it('posts client diagnostics with keepalive and captures global errors', () => {
    const fetchMock = vi.fn<typeof fetch>(async () => new Response('{}', { status: 200 }));
    globalThis.fetch = fetchMock;

    reportClientDiagnostic('http://127.0.0.1:8765///', {
      source: 'ui',
      level: 'error',
      category: 'render.crash',
      message: 'Boom',
      workerId: 'w-99',
      taskId: 't-42',
      context: { attempt: 2 }
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe('http://127.0.0.1:8765/api/diagnostics');
    expect(init?.method).toBe('POST');
    expect(init?.keepalive).toBe(true);
    expect(init?.headers).toEqual({ 'Content-Type': 'application/json' });
    const parsed = JSON.parse(String(init?.body));
    expect(parsed).toMatchObject({
      source: 'ui',
      level: 'error',
      category: 'render.crash',
      message: 'Boom',
      workerId: 'w-99',
      taskId: 't-42',
      context: { attempt: 2 }
    });

    const cleanupCapture = installGlobalErrorCapture(
      () => 'http://127.0.0.1:8765',
      () => 'w-global'
    );
    window.dispatchEvent(
      new ErrorEvent('error', {
        message: 'Script blew up',
        error: new Error('Script blew up'),
        filename: 'app.js',
        lineno: 12,
        colno: 4
      })
    );
    expect(fetchMock).toHaveBeenCalledTimes(2);
    const errBody = JSON.parse(String(fetchMock.mock.calls[1]![1]?.body));
    expect(errBody).toMatchObject({
      source: 'ui',
      level: 'error',
      category: 'window.error',
      message: 'Script blew up',
      workerId: 'w-global'
    });

    cleanupCapture();
    window.dispatchEvent(new ErrorEvent('error', { message: 'Ignored after cleanup' }));
    expect(fetchMock).toHaveBeenCalledTimes(2);

    expect(normalizeDiagnosticsResponse([{ timestamp: 1, source: 'ui', level: 'info', category: 'a', message: 'b' }])).toHaveLength(1);
    expect(normalizeDiagnosticsResponse({ events: [{ timestamp: 1, source: 'ui', level: 'info', category: 'a', message: 'b' }] })).toHaveLength(1);
    expect(normalizeDiagnosticsResponse({ diagnostics: [{ timestamp: 1, source: 'ui', level: 'info', category: 'a', message: 'b' }] })).toHaveLength(1);
    expect(normalizeDiagnosticsResponse(null)).toEqual([]);
  });

  it('renders ObservabilityPanel Diagnostics & Errors section with error pill and empty state', () => {
    const events: DiagnosticEvent[] = [
      {
        id: 1,
        timestamp: Date.now() - 2_000,
        source: 'engine',
        level: 'error',
        category: 'task.failed',
        workerId: 'worker-mac-1234',
        message: 'GPU device lost'
      },
      {
        id: 2,
        timestamp: Date.now() - 5_000,
        source: 'ui',
        level: 'warn',
        category: 'sse.drop',
        message: 'SSE reconnecting'
      }
    ];

    const { unmount } = render(() => (
      <ObservabilityPanel
        metrics={null}
        loading={false}
        error={null}
        range="24h"
        onRangeChange={vi.fn()}
        onRefresh={vi.fn()}
        selectedWorkerId=""
        onSelectWorker={vi.fn()}
        diagnostics={events}
      />
    ));

    expect(screen.getByText('Diagnostics & Errors')).toBeInTheDocument();
    expect(screen.getByTestId('diagnostics-error-count')).toHaveTextContent('1 error');
    expect(screen.getByText('GPU device lost')).toBeInTheDocument();
    expect(screen.getByText('task.failed')).toBeInTheDocument();
    expect(screen.getByText('SSE reconnecting')).toBeInTheDocument();
    unmount();

    render(() => (
      <ObservabilityPanel
        metrics={null}
        loading={false}
        error={null}
        range="24h"
        onRangeChange={vi.fn()}
        onRefresh={vi.fn()}
        selectedWorkerId=""
        onSelectWorker={vi.fn()}
        diagnostics={[]}
      />
    ));

    expect(screen.queryByTestId('diagnostics-error-count')).not.toBeInTheDocument();
    expect(screen.getByText('No diagnostic events recorded.')).toBeInTheDocument();
  });
});

describe('enable_guidance', () => {
  it('detects browser families accurately including Edge before Chrome and Safari exclusions', () => {
    expect(
      detectBrowserFamily(
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0'
      )
    ).toBe('edge');
    expect(
      detectBrowserFamily(
        'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 EdgiOS/131.0 Mobile/15E148 Safari/604.1'
      )
    ).toBe('edge');
    expect(
      detectBrowserFamily(
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15'
      )
    ).toBe('safari');
    expect(
      detectBrowserFamily(
        'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1'
      )
    ).toBe('safari');
    expect(
      detectBrowserFamily(
        'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/131.0.0.0 Mobile/15E148 Safari/604.1'
      )
    ).toBe('chrome');
    expect(
      detectBrowserFamily(
        'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
      )
    ).toBe('chrome');
    expect(
      detectBrowserFamily(
        'Mozilla/5.0 (X11; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0'
      )
    ).toBe('firefox');
    expect(
      detectBrowserFamily(
        'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) FxiOS/132.0 Mobile/15E148 Safari/605.1.15'
      )
    ).toBe('firefox');
    expect(
      detectBrowserFamily(
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130.0.0.0 Safari/537.36 OPR/114.0.0.0'
      )
    ).toBe('other');
    expect(detectBrowserFamily('')).toBe('other');
  });

  it('returns null for every resource when fully available', () => {
    const resources = ['gpu', 'cpu', 'ram', 'disk', 'npu', 'flops'] as const;
    for (const resource of resources) {
      expect(
        getResourceEnableGuidance({
          resource,
          capabilities: SAMPLE_CAPS,
          browser: 'chrome',
          isSecureContext: true,
          origin: 'https://192.168.1.50:8443'
        })
      ).toBeNull();
    }
  });

  it('returns exact HTTPS :8443 guidance when on insecure LAN HTTP', () => {
    const guide = getResourceEnableGuidance({
      resource: 'gpu',
      capabilities: { ...MINIMAL_CAPS, platform: 'macos' },
      browser: 'safari',
      isSecureContext: false,
      origin: 'http://192.168.1.50:8765'
    });
    expect(guide).not.toBeNull();
    expect(guide!.summary).toMatch(/WebGPU.*OPFS.*WebNN.*Wake Lock.*crypto\.subtle/i);
    expect(guide!.steps.join(' ')).toContain('https://192.168.1.50:8443');
  });

  it('provides browser and OS specific guidance for GPU, NPU, RAM, Disk, CPU, and FLOPS', () => {
    const macSafariGpu = getResourceEnableGuidance({
      resource: 'gpu',
      capabilities: { ...MINIMAL_CAPS, platform: 'macos' },
      browser: 'safari',
      isSecureContext: true
    });
    expect(macSafariGpu!.steps.join(' ')).toMatch(/macOS 14/i);
    expect(macSafariGpu!.steps.join(' ')).toMatch(/Feature Flags/i);

    const iosSafariGpu = getResourceEnableGuidance({
      resource: 'gpu',
      capabilities: { ...MINIMAL_CAPS, platform: 'ios' },
      browser: 'safari',
      isSecureContext: true
    });
    expect(iosSafariGpu!.steps.join(' ')).toMatch(/Settings -> Apps -> Safari/i);

    const linuxChromeGpu = getResourceEnableGuidance({
      resource: 'gpu',
      capabilities: { ...MINIMAL_CAPS, platform: 'linux' },
      browser: 'chrome',
      isSecureContext: true
    });
    expect(linuxChromeGpu!.steps.join(' ')).toContain('chrome://flags/#enable-unsafe-webgpu');
    expect(linuxChromeGpu!.steps.join(' ')).toMatch(/Hardware Acceleration/i);

    const winEdgeGpu = getResourceEnableGuidance({
      resource: 'gpu',
      capabilities: { ...MINIMAL_CAPS, platform: 'windows' },
      browser: 'edge',
      isSecureContext: true
    });
    expect(winEdgeGpu!.steps.join(' ')).toMatch(/Hardware Acceleration/i);
    expect(winEdgeGpu!.steps.join(' ')).toMatch(/GPU driver/i);

    const ffGpu = getResourceEnableGuidance({
      resource: 'gpu',
      capabilities: { ...MINIMAL_CAPS, platform: 'linux' },
      browser: 'firefox',
      isSecureContext: true
    });
    expect(ffGpu!.steps.join(' ')).toContain('dom.webgpu.enabled');
    expect(ffGpu!.steps.join(' ')).toMatch(/FP16/i);

    const noF16Gpu = getResourceEnableGuidance({
      resource: 'gpu',
      capabilities: { ...SAMPLE_CAPS, shaderF16: false },
      browser: 'firefox',
      isSecureContext: true
    });
    expect(noF16Gpu!.summary).toMatch(/shader-f16/i);

    const chromeNpu = getResourceEnableGuidance({
      resource: 'npu',
      capabilities: { ...MINIMAL_CAPS, platform: 'macos' },
      browser: 'chrome',
      isSecureContext: true
    });
    expect(chromeNpu!.steps.join(' ')).toContain(
      'chrome://flags/#web-machine-learning-neural-network'
    );
    expect(chromeNpu!.steps.join(' ')).toMatch(/CoreML\/ANE/i);
    expect(chromeNpu!.steps.join(' ')).toMatch(/DirectML/i);

    const edgeNpu = getResourceEnableGuidance({
      resource: 'npu',
      capabilities: { ...MINIMAL_CAPS, platform: 'windows' },
      browser: 'edge',
      isSecureContext: true
    });
    expect(edgeNpu!.steps.join(' ')).toContain(
      'edge://flags/#web-machine-learning-neural-network'
    );

    const safariNpu = getResourceEnableGuidance({
      resource: 'npu',
      capabilities: { ...MINIMAL_CAPS, platform: 'macos' },
      browser: 'safari',
      isSecureContext: true
    });
    expect(safariNpu!.summary).toMatch(/Chromium-only/i);

    const safariRam = getResourceEnableGuidance({
      resource: 'ram',
      capabilities: { ...MINIMAL_CAPS, memoryGb: 0 },
      browser: 'safari',
      isSecureContext: true
    });
    expect(safariRam!.summary).toMatch(/navigator\.deviceMemory/i);
    expect(safariRam!.steps.join(' ')).toMatch(/minMemoryGb/i);

    const privateOpfs = getResourceEnableGuidance({
      resource: 'disk',
      capabilities: { ...MINIMAL_CAPS, opfs: false },
      browser: 'chrome',
      isSecureContext: true
    });
    expect(privateOpfs!.summary).toMatch(/Private\/Incognito/i);

    const zeroQuotaOpfs = getResourceEnableGuidance({
      resource: 'disk',
      capabilities: { ...SAMPLE_CAPS, diskQuotaBytes: 0 },
      browser: 'chrome',
      isSecureContext: true
    });
    expect(zeroQuotaOpfs!.summary).toMatch(/0 bytes/i);

    const noSimd = getResourceEnableGuidance({
      resource: 'cpu',
      capabilities: { ...MINIMAL_CAPS, wasmSimd: false },
      browser: 'other',
      isSecureContext: true
    });
    expect(noSimd!.steps.join(' ')).toMatch(/WebAssembly SIMD/i);

    const unmeasuredFlops = getResourceEnableGuidance({
      resource: 'flops',
      capabilities: { ...SAMPLE_CAPS, gpuGflops: 0 },
      browser: 'chrome',
      isSecureContext: true
    });
    expect(unmeasuredFlops!.steps.join(' ')).toMatch(/Re-benchmark/i);

    expect(
      getResourceEnableGuidance({
        resource: 'flops',
        capabilities: { ...MINIMAL_CAPS, webgpu: false, gpuGflops: 0 },
        browser: 'chrome',
        isSecureContext: true
      })
    ).toBeNull();
  });

  it('shows collapsible How to enable guides in HardwareGrid only for unavailable resources', () => {
    const origSecure = Object.getOwnPropertyDescriptor(window, 'isSecureContext');
    const origUa = Object.getOwnPropertyDescriptor(navigator, 'userAgent');
    const origLocation = window.location;

    try {
      Object.defineProperty(window, 'isSecureContext', {
        configurable: true,
        value: true
      });
      Object.defineProperty(navigator, 'userAgent', {
        configurable: true,
        value: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36'
      });

      const availableRender = render(() => <HardwareGrid capabilities={SAMPLE_CAPS} />);
      expect(availableRender.container.querySelectorAll('.tg-enable-guide')).toHaveLength(0);
      availableRender.unmount();

      const minimalRender = render(() => (
        <HardwareGrid capabilities={{ ...MINIMAL_CAPS, platform: 'linux' }} />
      ));
      const guides = minimalRender.container.querySelectorAll('details.tg-enable-guide');
      expect(guides).toHaveLength(5);
      const gpuCard = minimalRender.container.querySelector('[data-resource="gpu"]') as HTMLElement;
      expect(within(gpuCard).getByText('How to enable')).toBeInTheDocument();
      expect(gpuCard.textContent).toContain('chrome://flags/#enable-unsafe-webgpu');
      const flopsCard = minimalRender.container.querySelector(
        '[data-resource="flops"]'
      ) as HTMLElement;
      expect(flopsCard.querySelector('.tg-enable-guide')).toBeNull();
      minimalRender.unmount();

      Object.defineProperty(window, 'isSecureContext', {
        configurable: true,
        value: false
      });
      const insecureRender = render(() => (
        <HardwareGrid capabilities={{ ...MINIMAL_CAPS, platform: 'macos' }} />
      ));
      expect(insecureRender.container.textContent).toContain(
        `https://${origLocation.hostname}:8443`
      );
      insecureRender.unmount();
    } finally {
      if (origSecure) {
        Object.defineProperty(window, 'isSecureContext', origSecure);
      } else {
        delete (window as { isSecureContext?: boolean }).isSecureContext;
      }
      if (origUa) {
        Object.defineProperty(navigator, 'userAgent', origUa);
      }
    }
  });
});

describe('Round-1 audit regression tests', () => {
  it('dedups, rate-limits, and truncates oversized diagnostic payloads', () => {
    vi.useFakeTimers();
    try {
      const fetchMock = vi.fn<typeof fetch>(async () => new Response('{}', { status: 200 }));
      globalThis.fetch = fetchMock;

      const longMsg = 'x'.repeat(2500);
      const longStack = 's'.repeat(9000);

      // Identical event twice should be deduplicated to 1 POST.
      reportClientDiagnostic('http://127.0.0.1:8765', {
        source: 'ui',
        level: 'error',
        category: 'test.trunc',
        message: longMsg,
        stack: longStack
      });
      reportClientDiagnostic('http://127.0.0.1:8765', {
        source: 'ui',
        level: 'error',
        category: 'test.trunc',
        message: longMsg,
        stack: longStack
      });

      expect(fetchMock).toHaveBeenCalledTimes(1);
      const body = JSON.parse(String(fetchMock.mock.calls[0]![1]?.body));
      expect(body.message.length).toBeLessThanOrEqual(2000);
      expect(body.stack.length).toBeLessThanOrEqual(8000);

      // Rate limit caps burst at 20 events per 10s window.
      for (let i = 0; i < 30; i += 1) {
        reportClientDiagnostic('http://127.0.0.1:8765', {
          source: 'ui',
          level: 'warn',
          category: 'test.burst',
          message: `unique-msg-${i}`
        });
      }
      expect(fetchMock).toHaveBeenCalledTimes(20);
    } finally {
      vi.useRealTimers();
    }
  });

  it('defers metrics/diagnostics until metrics tab opens, keeps panels mounted, and moves mobile nav out of header', async () => {
    const requestedUrls: string[] = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      requestedUrls.push(url);
      if (url.includes('/api/snapshot')) {
        return new Response(
          JSON.stringify({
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
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.includes('/api/metrics')) {
        return new Response(
          JSON.stringify({
            generatedAt: Date.now(),
            summary: {
              totalExecutions: 0,
              completed: 0,
              failed: 0,
              expired: 0,
              successRate: 0,
              totalComputeMs: 0,
              avgMs: 0,
              p50Ms: 0,
              p95Ms: 0,
              tasksPerMin: 0
            },
            devices: [],
            executors: [],
            timeline: [],
            recent: []
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      return new Response(JSON.stringify({ events: [] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }) as typeof fetch;

    const { container } = render(() => <App />);
    await waitFor(() => {
      expect(requestedUrls.some((u) => u.includes('/api/snapshot'))).toBe(true);
    });

    // Metrics and diagnostics must NOT be fetched on initial load.
    expect(requestedUrls.some((u) => u.includes('/api/metrics'))).toBe(false);
    expect(requestedUrls.some((u) => u.includes('/api/diagnostics'))).toBe(false);

    // Mobile bottom nav must be a sibling of header, not nested inside it.
    const header = container.querySelector('header') as HTMLElement;
    const mobileNav = container.querySelector('nav[aria-label="TabGrid Mobile Views"]') as HTMLElement;
    expect(mobileNav).toBeInTheDocument();
    expect(header.contains(mobileNav)).toBe(false);

    // All 4 tab panels remain mounted with hidden attribute toggling visibility.
    const panelDevice = container.querySelector('#panel-device') as HTMLElement;
    const panelJobs = container.querySelector('#panel-jobs') as HTMLElement;
    const panelMetrics = container.querySelector('#panel-metrics') as HTMLElement;
    expect(panelDevice.hidden).toBe(false);
    expect(panelJobs.hidden).toBe(true);
    expect(panelMetrics.hidden).toBe(true);

    // Clicking History & Metrics tab triggers deferred fetch.
    fireEvent.click(container.querySelector('#tab-metrics') as HTMLButtonElement);
    await waitFor(() => {
      expect(requestedUrls.some((u) => u.includes('/api/metrics'))).toBe(true);
      expect(requestedUrls.some((u) => u.includes('/api/diagnostics'))).toBe(true);
    });
    expect(panelDevice.hidden).toBe(true);
    expect(panelMetrics.hidden).toBe(false);
  });

  it('rejects non-http/https coordinator URLs and updates theme-color meta on theme change', async () => {
    const meta = document.createElement('meta');
    meta.setAttribute('name', 'theme-color');
    meta.setAttribute('content', '#0b0d11');
    document.head.appendChild(meta);

    try {
      const store = createGridStore({
        initialCoordinatorUrl: 'http://127.0.0.1:8765',
        initialTheme: 'dark'
      });

      await store.applyCoordinatorUrl('javascript:alert(1)');
      expect(store.coordinatorUrl()).toBe('http://127.0.0.1:8765');

      await store.applyCoordinatorUrl('ftp://evil.example.com');
      expect(store.coordinatorUrl()).toBe('http://127.0.0.1:8765');

      store.setTheme('light');
      expect(document.documentElement.dataset.theme).toBe('light');
      expect(meta.getAttribute('content')).toBe('#f6f7f9');

      store.setTheme('dark');
      expect(document.documentElement.dataset.theme).toBe('dark');
      expect(meta.getAttribute('content')).toBe('#0b0d11');

      await store.dispose();
    } finally {
      meta.remove();
    }
  });

  it('does not overwrite volunteer errorMessage on job enqueue failures', async () => {
    globalThis.fetch = vi.fn(async () => new Response('boom', { status: 500 })) as typeof fetch;
    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765'
    });

    await expect(
      store.enqueueJob({
        name: 'Fail Job',
        tasks: [{ key: 't1', executor: 'builtin-demo', payload: {} }]
      })
    ).rejects.toThrow();

    expect(store.errorMessage()).toBeNull();
    expect(store.toasts().some((t) => t.level === 'error')).toBe(true);
    await store.dispose();
  });

  it('does not re-fetch /api/metrics?workerId= when selecting a leaderboard worker', async () => {
    const requestedUrls: string[] = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      requestedUrls.push(String(input));
      return new Response(
        JSON.stringify({
          generatedAt: Date.now(),
          summary: {
            totalExecutions: 0,
            completed: 0,
            failed: 0,
            expired: 0,
            successRate: 0,
            totalComputeMs: 0,
            avgMs: 0,
            p50Ms: 0,
            p95Ms: 0,
            tasksPerMin: 0
          },
          devices: [],
          executors: [],
          timeline: [],
          recent: []
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }) as typeof fetch;

    const store = createGridStore({ initialCoordinatorUrl: 'http://127.0.0.1:8765' });
    await store.fetchMetrics();
    const countBefore = requestedUrls.length;
    store.setSelectedMetricsWorkerId('w-1');
    expect(store.selectedMetricsWorkerId()).toBe('w-1');
    expect(requestedUrls.length).toBe(countBefore);
    await store.dispose();
  });

  it('respects explicit server httpsUrl in VolunteerHero and omits link when null', () => {
    const origSecure = Object.getOwnPropertyDescriptor(window, 'isSecureContext');
    const origLocation = Object.getOwnPropertyDescriptor(window, 'location');
    try {
      Object.defineProperty(window, 'isSecureContext', { configurable: true, value: false });
      Object.defineProperty(window, 'location', {
        configurable: true,
        value: {
          protocol: 'http:',
          hostname: '192.0.2.10',
          port: '8765',
          host: '192.0.2.10:8765',
          origin: 'http://192.0.2.10:8765',
          href: 'http://192.0.2.10:8765/',
          pathname: '/',
          search: ''
        }
      });

      const disabled = render(() => (
        <VolunteerHero
          status="idle"
          workerId={null}
          deviceName="Phone"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://192.0.2.10:8765"
          httpsUrl={null}
          activeTasks={[]}
          completedCount={0}
          failedCount={0}
          avgDurationMs={null}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));
      expect(screen.queryByRole('link', { name: /Unlock WebGPU/i })).not.toBeInTheDocument();
      disabled.unmount();

      render(() => (
        <VolunteerHero
          status="idle"
          workerId={null}
          deviceName="Phone"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://192.0.2.10:8765"
          httpsUrl="https://192.0.2.10:9443"
          activeTasks={[]}
          completedCount={0}
          failedCount={0}
          avgDurationMs={null}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));
      const link = screen.getByRole('link', { name: /https:\/\/192\.0\.2\.10:9443/i });
      expect(link).toHaveAttribute('href', 'https://192.0.2.10:9443');
    } finally {
      if (origSecure) {
        Object.defineProperty(window, 'isSecureContext', origSecure);
      } else {
        delete (window as { isSecureContext?: boolean }).isSecureContext;
      }
      if (origLocation) {
        Object.defineProperty(window, 'location', origLocation);
      }
    }
  });

  it('keeps Clear filter outside summary in ObservabilityPanel and removes blur/style from FleetRadar', () => {
    const { container } = render(() => (
      <ObservabilityPanel
        metrics={{
          generatedAt: Date.now(),
          summary: {
            totalExecutions: 1,
            completed: 1,
            failed: 0,
            expired: 0,
            successRate: 1,
            totalComputeMs: 100,
            avgMs: 100,
            p50Ms: 100,
            p95Ms: 100,
            tasksPerMin: 1
          },
          devices: [],
          executors: [],
          timeline: [
            {
              bucketStart: Date.now() - 60_000,
              bucketEnd: Date.now(),
              completed: 1,
              failed: 0,
              expired: 0,
              avgDurationMs: 100,
              totalComputeMs: 100,
              byWorker: { 'w-1': 1 }
            }
          ],
          recent: []
        }}
        loading={false}
        error={null}
        range="24h"
        onRangeChange={vi.fn()}
        onRefresh={vi.fn()}
        selectedWorkerId="w-1"
        onSelectWorker={vi.fn()}
      />
    ));

    const clearBtn = screen.getByRole('button', { name: 'Clear filter' });
    expect(clearBtn.closest('summary')).toBeNull();
    const chartSvg = container.querySelector('.tg-obs-chart') as SVGElement;
    expect(chartSvg.classList.contains('min-w-[540px]')).toBe(true);
    expect(chartSvg.parentElement?.classList.contains('overflow-x-auto')).toBe(true);

    const radar = render(() => <FleetRadar workers={REMOTE_WORKERS} localWorkerId="worker-mac-1234" />);
    expect(radar.container.querySelector('style')).toBeNull();
    expect(radar.container.querySelector('feGaussianBlur')).toBeNull();
  });

  it('does not auto-dismiss inside ToastHost when store owns timers', () => {
    vi.useFakeTimers();
    try {
      const onDismiss = vi.fn();
      render(() => (
        <ToastHost
          toasts={[
            {
              id: 't-store-owned',
              level: 'info',
              message: 'Timer owned by gridStore',
              timestamp: Date.now(),
              durationMs: 1000
            }
          ]}
          onDismiss={onDismiss}
        />
      ));
      vi.advanceTimersByTime(10_000);
      expect(onDismiss).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('Round 2 fixes and Recent Completed mini-receipt', () => {
  it('supports IPv6 coordinator URLs with curl -g in TerminalJoinCard while rejecting bracketed paths', () => {
    expect(buildTerminalJoinCommand('posix', 'http://[::1]:8765')).toBe(
      "curl -g -fsSL 'http://[::1]:8765/join.sh' | sh"
    );
    expect(buildTerminalJoinCommand('node', 'http://[fd00::1]:8765')).toBe(
      "curl -g -fsSL 'http://[fd00::1]:8765/join.mjs' -o tabgrid-join.mjs && node tabgrid-join.mjs"
    );
    expect(buildTerminalJoinCommand('powershell', 'http://[fd00::1]:8765')).toBe(
      "irm 'http://[fd00::1]:8765/join.ps1' | iex"
    );
    expect(buildTerminalJoinCommand('posix', 'http://127.0.0.1:8765')).toBe(
      "curl -fsSL 'http://127.0.0.1:8765/join.sh' | sh"
    );
    expect(buildTerminalJoinCommand('posix', 'http://evil.example/[glob]')).not.toContain('[glob]');
  });

  it('tracks reconnecting workers explicitly with amber dots in FleetRadar and enables keyboard rows in FleetPanel', () => {
    const reconnectingWorker: WorkerRecord = {
      id: 'w-reconn',
      name: 'Reconnecting iPad',
      status: 'reconnecting',
      capabilities: { ...SAMPLE_CAPS, webgpu: false, npu: false },
      completedTasks: 2,
      failedTasks: 0,
      lastHeartbeatAt: Date.now() - 8_000,
      connectedAt: Date.now() - 60_000
    };

    const { container } = render(() => (
      <FleetPanel
        workers={[...REMOTE_WORKERS, reconnectingWorker]}
        localWorkerId="worker-mac-1234"
        connected={true}
      />
    ));

    const summary = container.querySelector('.fleet-summary') as HTMLElement;
    expect(summary.classList.contains('lg:flex-nowrap')).toBe(true);
    expect(summary.classList.contains('sm:flex-nowrap')).toBe(false);

    const radarSvg = container.querySelector('[data-testid="fleet-radar"] svg') as SVGElement;
    expect(radarSvg.getAttribute('aria-label')).toContain('1 reconnecting');

    const reconnNode = container.querySelector(
      '.tg-radar-node[data-worker-id="w-reconn"]'
    ) as SVGGElement;
    const statusDot = reconnNode.querySelector('circle[cx="8.5"][cy="-8.5"]') as SVGCircleElement;
    expect(statusDot.getAttribute('fill')).toBe('#fbbf24');

    const row = container.querySelector('tr[data-worker-id="w-reconn"]') as HTMLTableRowElement;
    expect(row.getAttribute('tabindex')).toBe('0');
    fireEvent.keyDown(row, { key: 'Enter' });
    expect(row).toHaveAttribute('data-selected', 'true');
    fireEvent.keyDown(row, { key: ' ' });
    expect(row).not.toHaveAttribute('data-selected');
  });

  it('renders minimal 1-line unified task feed with hairline progressbars, overflow toggle, and no verbose goal clutter', () => {
    const taskA: TaskRecord = {
      ...SAMPLE_TASKS[0],
      id: 't-a',
      key: 'tile-a',
      goal: { progress: 0.4, unitsDone: 4, unitsTotal: 10, unitLabel: 'rows' }
    };
    const taskB: TaskRecord = {
      ...SAMPLE_TASKS[0],
      id: 't-b',
      key: 'tile-b'
    };

    const { rerender } = (() => {
      const [tasks, setTasks] = createSignal([
        { task: taskA, progress: 0.4, startedAt: Date.now() },
        { task: taskB, progress: 0.2, startedAt: Date.now() }
      ]);
      const [completed, setCompleted] = createSignal(5);
      const rendered = render(() => (
        <VolunteerHero
          status="busy"
          workerId="w-local"
          deviceName="iPad"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://127.0.0.1:8765"
          activeTasks={tasks()}
          recentRuns={[
            {
              key: 'matmul-64',
              executor: 'webgpu-compute',
              status: 'completed',
              durationMs: 12,
              finishedAt: Date.now() - 1000
            },
            {
              key: 'tile-err',
              executor: 'builtin-demo',
              status: 'failed',
              durationMs: 45,
              finishedAt: Date.now() - 2000
            },
            {
              key: 'tile-3',
              executor: 'builtin-demo',
              status: 'completed',
              durationMs: 57,
              finishedAt: Date.now() - 3000
            },
            {
              key: 'tile-hidden-4th',
              executor: 'builtin-demo',
              status: 'completed',
              durationMs: 99,
              finishedAt: Date.now() - 4000
            }
          ]}
          completedCount={completed()}
          failedCount={1}
          avgDurationMs={30}
          lastGoal={{ progress: 0.99, unitsDone: 99, unitsTotal: 100, unitLabel: 'items' }}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));
      return { ...rendered, rerender: { setTasks, setCompleted } };
    })();

    // Unified 1-line feed: 2 active + 2 completed = 4 primary rows
    const receipt = screen.getByTestId('recent-local-runs');
    const primaryRows = receipt.querySelectorAll('li');
    expect(primaryRows).toHaveLength(4);
    expect(primaryRows[0]).toHaveAttribute('data-row-state', 'active');
    expect(primaryRows[1]).toHaveAttribute('data-row-state', 'active');
    expect(within(primaryRows[0] as HTMLElement).getByRole('progressbar')).toHaveAttribute(
      'aria-valuenow',
      '40'
    );
    expect(within(primaryRows[1] as HTMLElement).getByRole('progressbar')).toHaveAttribute(
      'aria-valuenow',
      '20'
    );
    expect(receipt).toHaveTextContent('tile-a');
    expect(receipt).toHaveTextContent('tile-b');
    expect(receipt).toHaveTextContent('matmul-64');
    expect(receipt).toHaveTextContent('tile-err');
    expect(receipt).toHaveTextContent('12 ms');
    expect(receipt).toHaveTextContent('just now');
    expect(receipt).not.toHaveTextContent('tile-3');
    expect(receipt).not.toHaveTextContent('tile-hidden-4th');

    // Verbose goal clutter must NOT appear inside task rows
    expect(receipt).not.toHaveTextContent('4/10 rows');
    expect(receipt).not.toHaveTextContent('99/100 items');
    expect(screen.queryByText('4/10 rows')).not.toBeInTheDocument();
    expect(screen.queryByText('99/100 items')).not.toBeInTheDocument();

    // Overflow drawer starts collapsed behind "Show 2 more"
    const toggleBtn = screen.getByTestId('toggle-more-runs');
    expect(toggleBtn).toHaveTextContent('Show 2 more');
    expect(toggleBtn).toHaveAttribute('aria-expanded', 'false');
    const olderList = document.getElementById('older-local-runs') as HTMLElement;
    const olderCollapse = olderList.closest('.tg-collapse') as HTMLElement;
    expect(olderCollapse).toHaveAttribute('data-open', 'false');
    expect(olderCollapse).toHaveAttribute('aria-hidden', 'true');
    expect(olderList.querySelectorAll('li')).toHaveLength(2);
    expect(olderList).not.toHaveTextContent('4/10 rows');
    expect(olderList).not.toHaveTextContent('99/100 items');

    // Clicking toggles open to reveal older rows and changes label to "Show less"
    fireEvent.click(toggleBtn);
    expect(toggleBtn).toHaveTextContent('Show less');
    expect(toggleBtn).toHaveAttribute('aria-expanded', 'true');
    expect(olderCollapse).toHaveAttribute('data-open', 'true');
    expect(olderCollapse).toHaveAttribute('aria-hidden', 'false');
    expect(olderList).toHaveTextContent('tile-3');
    expect(olderList).toHaveTextContent('tile-hidden-4th');

    // Reducing active tasks shifts history up cleanly without leaking stale lastGoal
    rerender.setTasks([{ task: taskB, progress: 0.2, startedAt: Date.now() }]);
    rerender.setCompleted(0);
    expect(receipt.querySelectorAll('li')).toHaveLength(4);
    expect(receipt).toHaveTextContent('tile-3');
    expect(olderList.querySelectorAll('li')).toHaveLength(1);
    expect(screen.queryByText('99/100 items')).not.toBeInTheDocument();
  });

  it('deduplicates active tasks against matching taskId in recentRuns and morphs row in place', () => {
    const taskMorph: TaskRecord = {
      ...SAMPLE_TASKS[0]!,
      id: 't-morph',
      key: 'tile-morph'
    };
    const [activeTasks, setActiveTasks] = createSignal<ActiveTaskView[]>([
      { task: taskMorph, progress: 0.5, startedAt: Date.now() - 500 }
    ]);
    const [recentRuns, setRecentRuns] = createSignal<RecentRunView[]>([]);

    const { container } = render(() => (
      <VolunteerHero
        status="busy"
        workerId="w-local"
        deviceName="iPad"
        concurrency={2}
        wakeLockEnabled={false}
        wakeLockSupported={false}
        wakeLockActive={false}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        activeTasks={activeTasks()}
        recentRuns={recentRuns()}
        completedCount={0}
        failedCount={0}
        avgDurationMs={null}
        errorMessage={null}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));

    const initialMatches = container.querySelectorAll('li[data-task-id="t-morph"]');
    expect(initialMatches).toHaveLength(1);
    const originalNode = initialMatches[0] as HTMLLIElement;
    expect(originalNode).toHaveAttribute('data-row-state', 'active');
    expect(within(originalNode).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '50');

    // Add matching completed run with the same taskId while still active -> no duplicate row
    setRecentRuns([
      {
        taskId: 't-morph',
        key: 'tile-morph',
        executor: 'webgpu-compute',
        status: 'completed',
        durationMs: 42,
        finishedAt: Date.now()
      }
    ]);

    const overlapMatches = container.querySelectorAll('li[data-task-id="t-morph"]');
    expect(overlapMatches).toHaveLength(1);
    expect(overlapMatches[0]).toBe(originalNode);
    expect(originalNode).toHaveAttribute('data-row-state', 'active');

    // Remove from activeTasks -> exact same DOM node morphs in place to completed
    setActiveTasks([]);

    const morphedMatches = container.querySelectorAll('li[data-task-id="t-morph"]');
    expect(morphedMatches).toHaveLength(1);
    expect(morphedMatches[0]).toBe(originalNode);
    expect(originalNode).toHaveAttribute('data-row-state', 'completed');
    expect(within(originalNode).queryByRole('progressbar')).not.toBeInTheDocument();
    expect(originalNode).toHaveTextContent('42 ms');
  });

  it('toggles Show N more / Show less collapse state and auto-collapses when overflow shrinks', () => {
    const makeRuns = (count: number): RecentRunView[] =>
      Array.from({ length: count }, (_, idx) => ({
        taskId: `run-${idx}`,
        key: `task-${idx}`,
        executor: 'builtin-demo',
        status: 'completed' as const,
        durationMs: 10 + idx,
        finishedAt: Date.now() - (idx + 1) * 1000
      }));

    const [recentRuns, setRecentRuns] = createSignal<RecentRunView[]>(makeRuns(6));

    render(() => (
      <VolunteerHero
        status="online"
        workerId="w-local"
        deviceName="MacBook"
        concurrency={2}
        wakeLockEnabled={false}
        wakeLockSupported={false}
        wakeLockActive={false}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        activeTasks={[]}
        recentRuns={recentRuns()}
        completedCount={6}
        failedCount={0}
        avgDurationMs={12}
        errorMessage={null}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));

    const getCollapse = () =>
      (document.getElementById('older-local-runs') as HTMLElement).closest(
        '.tg-collapse'
      ) as HTMLElement;

    expect(screen.getByTestId('recent-local-runs').querySelectorAll('li')).toHaveLength(4);
    expect(screen.getByTestId('toggle-more-runs')).toHaveTextContent('Show 2 more');
    expect(screen.getByTestId('toggle-more-runs')).toHaveAttribute('aria-expanded', 'false');
    expect(getCollapse()).toHaveAttribute('data-open', 'false');
    expect(getCollapse()).toHaveAttribute('aria-hidden', 'true');

    fireEvent.click(screen.getByTestId('toggle-more-runs'));
    expect(screen.getByTestId('toggle-more-runs')).toHaveTextContent('Show less');
    expect(screen.getByTestId('toggle-more-runs')).toHaveAttribute('aria-expanded', 'true');
    expect(getCollapse()).toHaveAttribute('data-open', 'true');
    expect(getCollapse()).toHaveAttribute('aria-hidden', 'false');

    // Shrink overflow to 0 -> toggle disappears and expanded state auto-resets, while fixed h-8 footer slot remains stable
    setRecentRuns(makeRuns(4));
    expect(screen.queryByTestId('toggle-more-runs')).not.toBeInTheDocument();
    expect(document.getElementById('older-local-runs')).not.toBeInTheDocument();
    expect(screen.getByTestId('feed-footer-slot')).toHaveClass('h-8');

    // Growing overflow back shows collapsed state again
    setRecentRuns(makeRuns(6));
    expect(screen.getByTestId('feed-footer-slot')).toHaveClass('h-8');
    expect(screen.getByTestId('toggle-more-runs')).toHaveTextContent('Show 2 more');
    expect(screen.getByTestId('toggle-more-runs')).toHaveAttribute('aria-expanded', 'false');
    expect(getCollapse()).toHaveAttribute('data-open', 'false');
    expect(getCollapse()).toHaveAttribute('aria-hidden', 'true');
  });

  it('guards EnqueueModal close while submitting, clears submitError on reopen, uses mobile-safe classes, and checks isConnected', async () => {
    let rejectSubmit!: (err: Error) => void;
    const onSubmit = vi.fn(
      () =>
        new Promise<void>((_resolve, reject) => {
          rejectSubmit = reject;
        })
    );
    const onClose = vi.fn();
    const [open, setOpen] = createSignal(true);

    const { container } = render(() => (
      <EnqueueModal open={open()} onClose={onClose} onSubmit={onSubmit} />
    ));

    const dialog = screen.getByRole('dialog');
    expect(dialog.className).toContain('max-h-[90dvh]');
    const textarea = container.querySelector('textarea') as HTMLTextAreaElement;
    expect(textarea.className).toContain('text-base');
    expect(textarea.className).toContain('sm:text-xs');

    fireEvent.click(screen.getByRole('button', { name: 'Enqueue Job' }));
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Enqueueing...' })).toBeDisabled();
    });

    // While submitting, Escape, backdrop click, Close, Cancel must NOT close.
    fireEvent.keyDown(dialog, { key: 'Escape' });
    fireEvent.click(dialog.parentElement as HTMLElement);
    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(onClose).not.toHaveBeenCalled();

    rejectSubmit(new Error('server rejected job'));
    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent('server rejected job');
    });

    // Close and reopen -> submitError cleared.
    setOpen(false);
    setOpen(true);
    await waitFor(() => {
      expect(screen.queryByText('server rejected job')).not.toBeInTheDocument();
    });
  });

  it('ignores IME composing keydown events in CommandPalette', () => {
    const onRun = vi.fn();
    const onClose = vi.fn();
    const cmds: CommandItem[] = [
      { id: 'c1', label: 'Run Task', group: 'Actions', run: onRun }
    ];
    render(() => <CommandPalette open={true} onClose={onClose} commands={cmds} />);

    const dialog = screen.getByRole('dialog', { name: 'Command palette' });
    const enterComposing = new KeyboardEvent('keydown', { key: 'Enter', bubbles: true });
    Object.defineProperty(enterComposing, 'isComposing', { value: true });
    dialog.dispatchEvent(enterComposing);
    expect(onRun).not.toHaveBeenCalled();
    expect(onClose).not.toHaveBeenCalled();
  });

  it('places ObservabilityPanel tooltip outside overflow-x-auto, removes dead data-label attrs, and guards workerSum', () => {
    const { container } = render(() => (
      <ObservabilityPanel
        metrics={{
          generatedAt: Date.now(),
          summary: {
            totalExecutions: 2,
            completed: 2,
            failed: 0,
            expired: 0,
            successRate: 1,
            totalComputeMs: 200,
            avgMs: 100,
            p50Ms: 100,
            p95Ms: 100,
            tasksPerMin: 2
          },
          devices: [
            {
              workerId: 'w-1',
              workerName: 'Node 1',
              platform: 'macos',
              gpuRenderer: 'Apple M3',
              completed: 2,
              failed: 0,
              expired: 0,
              successRate: 1,
              shareOfWorkPct: 100,
              totalComputeMs: 200,
              avgMs: 100,
              p50Ms: 100,
              p95Ms: 100,
              minMs: 80,
              maxMs: 120,
              tasksPerMin: 2,
              firstSeenAt: Date.now() - 10_000,
              lastActiveAt: Date.now()
            }
          ],
          executors: [],
          timeline: [
            {
              bucketStart: Date.now() - 60_000,
              bucketEnd: Date.now(),
              completed: 2,
              failed: 0,
              expired: 0,
              avgDurationMs: 100,
              totalComputeMs: 200,
              byWorker: { 'w-1': 2, bad: Number.NaN }
            }
          ],
          recent: []
        }}
        loading={false}
        error={null}
        range="24h"
        onRangeChange={vi.fn()}
        onRefresh={vi.fn()}
        selectedWorkerId=""
        onSelectWorker={vi.fn()}
      />
    ));

    expect(container.querySelectorAll('td[data-label]')).toHaveLength(0);
    const hitTarget = container.querySelector('.tg-obs-hit') as SVGRectElement;
    fireEvent.mouseEnter(hitTarget);
    const tooltip = container.querySelector('.tg-obs-tooltip') as HTMLElement;
    expect(tooltip).toBeInTheDocument();
    expect(tooltip.closest('.overflow-x-auto')).toBeNull();
  });

  it('prunes stale cached results when jobs are removed in JobsPanel', async () => {
    const [jobs, setJobs] = createSignal<JobRecord[]>(SAMPLE_JOBS);
    const onFetchJobResults = vi.fn(async () => SAMPLE_TASKS);

    render(() => (
      <JobsPanel
        jobs={jobs()}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={onFetchJobResults}
      />
    ));

    fireEvent.click(screen.getByRole('button', { name: 'View Results' }));
    await waitFor(() => {
      expect(screen.getByText(/1 task result/i)).toBeInTheDocument();
    });

    setJobs([]);
    setJobs(SAMPLE_JOBS);
    expect(screen.queryByText(/1 task result/i)).not.toBeInTheDocument();
  });

  it('builds balanced exact 4x2 grid for 8-tile Mandelbrot demo', () => {
    const spec = buildDemoJobSpec('mandelbrot', 8);
    expect(spec.tasks).toHaveLength(8);
    expect(spec.tasks[0]?.payload).toMatchObject({ tilesX: 4, tilesY: 2 });
    const keys = spec.tasks.map((t) => t.key);
    expect(new Set(keys).size).toBe(8);
    expect(keys).toContain('mandelbrot-3x1');
  });

  it('resets state on applyCoordinatorUrl, drops stale diagnostics, and guards pause when idle in gridStore', async () => {
    let resolveOldDiag!: (res: Response) => void;
    let diagCall = 0;
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes('/api/diagnostics')) {
        diagCall += 1;
        if (diagCall === 1) {
          return new Promise<Response>((resolve) => {
            resolveOldDiag = resolve;
          });
        }
        return new Response(
          JSON.stringify({
            events: [
              {
                id: 'new-1',
                timestamp: Date.now(),
                source: 'ui',
                level: 'warn',
                category: 'test',
                message: 'Fresh diagnostic'
              }
            ]
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url.includes('/api/snapshot')) {
        return new Response(
          JSON.stringify({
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
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      return new Response(
        JSON.stringify({
          generatedAt: Date.now(),
          summary: {
            totalExecutions: 0,
            completed: 0,
            failed: 0,
            expired: 0,
            successRate: 0,
            totalComputeMs: 0,
            avgMs: 0,
            p50Ms: 0,
            p95Ms: 0,
            tasksPerMin: 0
          },
          devices: [],
          executors: [],
          timeline: [],
          recent: []
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }) as typeof fetch;

    const store = createGridStore({ initialCoordinatorUrl: 'http://127.0.0.1:8765' });

    // pause() while idle must be a no-op
    store.pause();
    expect(store.nodeStatus()).toBe('idle');

    // Out-of-order fetchDiagnostics: newer completes first, older resolves after
    const oldReq = store.fetchDiagnostics();
    await store.fetchDiagnostics();
    expect(store.diagnostics()[0]?.message).toBe('Fresh diagnostic');

    resolveOldDiag(
      new Response(
        JSON.stringify({
          events: [
            {
              id: 'old-1',
              timestamp: Date.now() - 10_000,
              source: 'ui',
              level: 'error',
              category: 'stale',
              message: 'Stale diagnostic'
            }
          ]
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    );
    await oldReq;
    expect(store.diagnostics()[0]?.message).toBe('Fresh diagnostic');

    // applyCoordinatorUrl resets selectedMetricsWorkerId and diagnostics/metrics
    store.setSelectedMetricsWorkerId('w-old');
    await store.applyCoordinatorUrl('http://127.0.0.1:9999');
    expect(store.coordinatorUrl()).toBe('http://127.0.0.1:9999');
    expect(store.selectedMetricsWorkerId()).toBeNull();
    expect(store.workers()).toEqual([]);
    expect(store.jobs()).toEqual([]);

    await store.dispose();
  });

  it('tracks drainingNode so Force Stop aborts an in-flight drain and delegates wakeLock to active node', async () => {
    let resolveDrain!: () => void;
    const drainSpy = vi.spyOn(VolunteerNode.prototype, 'drainAndStop').mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          resolveDrain = resolve;
        })
    );
    const stopSpy = vi.spyOn(VolunteerNode.prototype, 'stopNow').mockResolvedValue();
    const wakeLockSpy = vi.spyOn(VolunteerNode.prototype, 'setUseWakeLock').mockImplementation(() => {});
    const subscribeSpy = vi.spyOn(VolunteerNode.prototype, 'subscribe').mockResolvedValue({
      id: 'w-local-drain',
      name: 'Drain Test',
      status: 'online',
      capabilities: SAMPLE_CAPS,
      completedTasks: 0,
      failedTasks: 0,
      lastHeartbeatAt: Date.now(),
      connectedAt: Date.now()
    });

    const store = createGridStore({ initialCoordinatorUrl: 'http://127.0.0.1:8765' });
    await store.subscribe();
    expect(subscribeSpy).toHaveBeenCalledTimes(1);

    // While node exists, setWakeLockEnabled delegates directly to node.setUseWakeLock
    store.setWakeLockEnabled(false);
    expect(wakeLockSpy).toHaveBeenCalledWith(false);

    // Start drain (leaves drainingNode tracked), then Force Stop immediately
    const drainPromise = store.drain();
    expect(drainSpy).toHaveBeenCalledTimes(1);

    await store.stop();
    expect(stopSpy).toHaveBeenCalledTimes(1);
    expect(store.nodeStatus()).toBe('idle');

    // Resolving the old drain after Force Stop must NOT push a stale "Drained" toast
    const toastCountBefore = store.toasts().filter((t) => t.title === 'Drained').length;
    resolveDrain();
    await drainPromise;
    expect(store.toasts().filter((t) => t.title === 'Drained').length).toBe(toastCountBefore);

    await store.dispose();
  });
});

describe('Round 3 UI polish & regression fixes', () => {
  it('formats 119_600 ms as 2m 0s and falls back empty diagnostics messages', async () => {
    const { formatDuration } = await import('../src/utils/format');
    expect(formatDuration(119_600)).toBe('2m 0s');
    expect(formatDuration(60_000)).toBe('1m 0s');

    const fetchSpy = vi.fn(
      async (_input?: RequestInfo | URL, _init?: RequestInit) => new Response('{}', { status: 201 })
    );
    globalThis.fetch = fetchSpy as unknown as typeof fetch;
    reportClientDiagnostic('http://127.0.0.1:8765', {
      source: 'ui',
      level: 'error',
      category: 'blank',
      message: '   \n\t  '
    });
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    const body = JSON.parse(String(fetchSpy.mock.calls[0]?.[1]?.body));
    expect(body.message).toBe('Unknown diagnostic event');
  });

  it('defaults TerminalJoinCard to powershell on Windows user agents and shows selection hint when copy fails', async () => {
    const origPlatform = Object.getOwnPropertyDescriptor(navigator, 'platform');
    const origUa = Object.getOwnPropertyDescriptor(navigator, 'userAgent');
    const origClipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
    const origExec = Object.getOwnPropertyDescriptor(document, 'execCommand');

    Object.defineProperty(navigator, 'platform', { configurable: true, value: 'Win32' });
    Object.defineProperty(navigator, 'userAgent', {
      configurable: true,
      value: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'
    });
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined });
    Object.defineProperty(document, 'execCommand', {
      configurable: true,
      value: vi.fn(() => false)
    });

    try {
      render(() => <TerminalJoinCard coordinatorUrl="http://127.0.0.1:8765" />);
      expect(screen.getByTestId('terminal-join-command')).toHaveTextContent(
        "irm 'http://127.0.0.1:8765/join.ps1' | iex"
      );
      fireEvent.click(screen.getByRole('button', { name: /Copy terminal join command/i }));
      await waitFor(() => {
        expect(screen.getByRole('status')).toHaveTextContent(
          'Selected – press Ctrl+C / Cmd+C'
        );
      });
    } finally {
      if (origPlatform) Object.defineProperty(navigator, 'platform', origPlatform);
      if (origUa) Object.defineProperty(navigator, 'userAgent', origUa);
      if (origClipboard) Object.defineProperty(navigator, 'clipboard', origClipboard);
      if (origExec) Object.defineProperty(document, 'execCommand', origExec);
    }
  });

  it('does not leak stale lastGoal onto active tasks without goal and labels progressbar and recentRuns', () => {
    render(() => (
      <VolunteerHero
        status="busy"
        workerId="w-1"
        deviceName="Test"
        concurrency={2}
        wakeLockEnabled={true}
        wakeLockSupported={true}
        wakeLockActive={true}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        activeTasks={[
          {
            task: { ...SAMPLE_TASKS[0]!, goal: undefined },
            progress: 0.4,
            startedAt: Date.now()
          }
        ]}
        recentRuns={[
          {
            key: 'done-1',
            executor: 'builtin-demo',
            status: 'completed',
            durationMs: 120,
            finishedAt: Date.now() - 1000
          }
        ]}
        completedCount={1}
        failedCount={0}
        avgDurationMs={120}
        errorMessage={null}
        lastGoal={{
          progress: 0.99,
          unitsDone: 99,
          unitsTotal: 100,
          unitLabel: 'stale-units'
        }}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));

    const bar = screen.getByRole('progressbar', { name: 'Task progress' });
    expect(bar).toHaveAttribute('aria-valuenow', '40');
    expect(screen.getByRole('list', { name: 'Recent task runs' })).toBeInTheDocument();
    // Active task card must not display stale lastGoal.
    expect(bar.parentElement?.textContent).not.toContain('99/100 stale-units');
  });

  it('uses data-selected and aria-selected on FleetPanel rows', () => {
    const { container } = render(() => (
      <FleetPanel workers={REMOTE_WORKERS} localWorkerId={null} connected={true} />
    ));
    const row = container.querySelector('tbody tr') as HTMLTableRowElement;
    expect(row).toHaveAttribute('aria-selected', 'false');
    fireEvent.click(row);
    expect(row).toHaveAttribute('data-selected', 'true');
    expect(row).toHaveAttribute('aria-selected', 'true');
  });

  it('supports Tab trapping and text-base sm:text-sm input in CommandPalette', () => {
    const cmds: CommandItem[] = [
      { id: 'c1', label: 'First', group: 'G', run: vi.fn() },
      { id: 'c2', label: 'Second', group: 'G', run: vi.fn() }
    ];
    render(() => <CommandPalette open={true} onClose={vi.fn()} commands={cmds} />);
    const input = screen.getByRole('combobox', { name: 'Search commands' });
    expect(input.className).toContain('text-base');
    expect(input.className).toContain('sm:text-sm');
    const closeBtn = screen.getByRole('button', { name: 'Close command palette' });
    closeBtn.focus();
    fireEvent.keyDown(closeBtn, { key: 'Tab' });
    expect(document.activeElement).toBe(input);
    fireEvent.keyDown(input, { key: 'Tab', shiftKey: true });
    expect(document.activeElement).toBe(closeBtn);
  });

  it('supports arrow/Home/End keys on App tablist', () => {
    globalThis.fetch = vi.fn(async () => new Response('{}', { status: 200 })) as typeof fetch;
    render(() => <App />);
    const tablist = screen.getByRole('tablist', { name: /TabGrid Views/i });
    const tabs = within(tablist).getAllByRole('tab');
    tabs[0]!.focus();
    fireEvent.keyDown(tablist, { key: 'ArrowRight' });
    expect(tabs[1]).toHaveAttribute('aria-selected', 'true');
    fireEvent.keyDown(tablist, { key: 'End' });
    expect(tabs[3]).toHaveAttribute('aria-selected', 'true');
    fireEvent.keyDown(tablist, { key: 'Home' });
    expect(tabs[0]).toHaveAttribute('aria-selected', 'true');
    fireEvent.keyDown(tablist, { key: 'ArrowLeft' });
    expect(tabs[3]).toHaveAttribute('aria-selected', 'true');
  });
});

describe('Local-SSL TerminalJoinCard, iOS wake-lock UX, and Round 4 UI polish', () => {
  it('detects local/LAN HTTPS URLs and emits TLS-tolerant curl / PowerShell commands plus GPU/NPU tip', () => {
    expect(isLocalHttpsUrl('https://localhost:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://app.localhost:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://127.0.0.1:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://127.255.0.2:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://169.254.10.20:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://[::1]:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://[fe80::1]:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://[febf::abcd]:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://[fc00::1]:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://[fd12:3456::1]:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://macbook.local:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://grid.home.arpa:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://10.0.0.5:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://192.168.1.40:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://172.16.0.1:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://172.31.255.1:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://100.64.0.1:8443')).toBe(true);
    expect(isLocalHttpsUrl('https://100.127.0.1:8443')).toBe(true);

    expect(isLocalHttpsUrl('http://192.168.1.40:8765')).toBe(false);
    expect(isLocalHttpsUrl('https://169.255.0.1:8443')).toBe(false);
    expect(isLocalHttpsUrl('https://[fe8::1]:8443')).toBe(false);
    expect(isLocalHttpsUrl('https://[fec0::1]:8443')).toBe(false);
    expect(isLocalHttpsUrl('https://[fe00::1]:8443')).toBe(false);
    expect(isLocalHttpsUrl('https://172.15.0.1:8443')).toBe(false);
    expect(isLocalHttpsUrl('https://172.32.0.1:8443')).toBe(false);
    expect(isLocalHttpsUrl('https://100.63.0.1:8443')).toBe(false);
    expect(isLocalHttpsUrl('https://100.128.0.1:8443')).toBe(false);
    expect(isLocalHttpsUrl('https://grid.example.com:8443')).toBe(false);
    expect(isLocalHttpsUrl('not-a-url')).toBe(false);

    expect(buildTerminalJoinCommand('posix', 'https://192.168.1.40:8443')).toBe(
      "curl -kfsSL 'https://192.168.1.40:8443/join.sh' | sh"
    );
    expect(buildTerminalJoinCommand('posix', 'https://[::1]:8443')).toBe(
      "curl -gkfsSL 'https://[::1]:8443/join.sh' | sh"
    );
    expect(buildTerminalJoinCommand('node', 'https://localhost:8443')).toBe(
      "curl -kfsSL 'https://localhost:8443/join.mjs' -o tabgrid-join.mjs && node tabgrid-join.mjs"
    );
    expect(buildTerminalJoinCommand('powershell', 'https://192.168.1.40:8443')).toBe(
      "if($PSVersionTable.PSVersion.Major -ge 7){irm -SkipCertificateCheck 'https://192.168.1.40:8443/join.ps1'|iex}else{$c=[Net.ServicePointManager]::ServerCertificateValidationCallback;try{[Net.ServicePointManager]::ServerCertificateValidationCallback={$true};irm 'https://192.168.1.40:8443/join.ps1'|iex}finally{[Net.ServicePointManager]::ServerCertificateValidationCallback=$c}}"
    );
    expect(buildTerminalJoinCommand('powershell', 'https://grid.example.com')).toBe(
      "irm 'https://grid.example.com/join.ps1' | iex"
    );

    render(() => <TerminalJoinCard coordinatorUrl="https://192.168.1.40:8443" />);
    expect(screen.getByText(/Optional native GPU\/NPU:/i)).toBeInTheDocument();
    expect(screen.getByText(/locally in your project/i)).toBeInTheDocument();
    expect(screen.getByText(/Python CUDA\/MPS\/MLX/i)).toBeInTheDocument();
  });

  it('shows Tap anywhere to keep screen awake pill when wakeLockNeedsGesture is true while subscribed', () => {
    const onWakeLockGesture = vi.fn();
    const { rerender } = (() => {
      const [status, setStatus] = createSignal<NodeLifecycleState>('idle');
      const [needsGesture, setNeedsGesture] = createSignal(true);
      render(() => (
        <VolunteerHero
          status={status()}
          workerId="w-ios"
          deviceName="iPad"
          concurrency={2}
          wakeLockEnabled={true}
          wakeLockSupported={true}
          wakeLockActive={false}
          wakeLockNeedsGesture={needsGesture()}
          tagsInput=""
          coordinatorUrl="https://192.168.1.40:8443"
          activeTasks={[]}
          completedCount={0}
          failedCount={0}
          avgDurationMs={null}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onWakeLockGesture={onWakeLockGesture}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));
      return {
        rerender: (nextStatus: NodeLifecycleState, nextNeeds: boolean) => {
          setStatus(nextStatus);
          setNeedsGesture(nextNeeds);
        }
      };
    })();

    // Hidden while idle.
    expect(screen.queryByTestId('wakelock-gesture-pill')).not.toBeInTheDocument();

    // Visible while subscribed and needs gesture.
    rerender('online', true);
    const pill = screen.getByTestId('wakelock-gesture-pill');
    expect(pill).toHaveTextContent('Tap anywhere to keep screen awake');
    fireEvent.click(pill);
    expect(onWakeLockGesture).toHaveBeenCalledTimes(1);

    // Hidden once gesture is no longer needed.
    rerender('online', false);
    expect(screen.queryByTestId('wakelock-gesture-pill')).not.toBeInTheDocument();
  });

  it('blocks Cmd+K/Ctrl+K from closing EnqueueModal while submitting', async () => {
    let resolveSubmit!: (res: Response) => void;
    globalThis.fetch = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith('/api/jobs') && init?.method === 'POST') {
        return new Promise<Response>((resolve) => {
          resolveSubmit = resolve;
        });
      }
      return Promise.resolve(new Response('{}', { status: 200 }));
    }) as typeof fetch;

    render(() => <App />);
    fireEvent.keyDown(window, { key: '3' });
    fireEvent.click(screen.getByRole('button', { name: /Enqueue JSON/i }));
    const dialog = screen.getByRole('dialog', { name: /Enqueue JSON Job/i });
    expect(dialog).toBeInTheDocument();

    const submitBtn = within(dialog).getByRole('button', { name: /Enqueue Job/i });
    fireEvent.click(submitBtn);

    await waitFor(() => {
      expect(within(dialog).getByRole('button', { name: /Enqueueing/i })).toBeDisabled();
    });

    // Cmd+K and Ctrl+K must NOT close EnqueueModal or open CommandPalette while submitting.
    fireEvent.keyDown(window, { key: 'k', metaKey: true });
    fireEvent.keyDown(window, { key: 'k', ctrlKey: true });
    expect(screen.getByRole('dialog', { name: /Enqueue JSON Job/i })).toBeInTheDocument();
    expect(screen.queryByRole('dialog', { name: 'Command palette' })).not.toBeInTheDocument();

    resolveSubmit(
      new Response(JSON.stringify({ job: { ...SAMPLE_JOBS[0]!, id: 'job-new' } }), { status: 201 })
    );
    await waitFor(() => {
      expect(screen.queryByRole('dialog', { name: /Enqueue JSON Job/i })).not.toBeInTheDocument();
    });
  });

  it('does not run active command when pressing Enter on CommandPalette Close button', () => {
    const runSpy = vi.fn();
    const onClose = vi.fn();
    const cmds: CommandItem[] = [
      { id: 'c1', label: 'Run Me', group: 'G', run: runSpy }
    ];
    render(() => <CommandPalette open={true} onClose={onClose} commands={cmds} />);
    const closeBtn = screen.getByRole('button', { name: 'Close command palette' });
    closeBtn.focus();
    fireEvent.keyDown(closeBtn, { key: 'Enter' });
    expect(runSpy).not.toHaveBeenCalled();
  });

  it('uses overflow-x-auto on FleetPanel table wrapper and guards non-finite values', () => {
    const { container } = render(() => (
      <FleetPanel
        workers={[
          {
            ...REMOTE_WORKERS[0]!,
            capabilities: {
              ...REMOTE_WORKERS[0]!.capabilities,
              cores: Number.NaN,
              diskAvailableBytes: Number.NaN
            },
            goal: { progress: 0.5, unitsDone: Number.NaN, unitsTotal: 10 }
          }
        ]}
        localWorkerId={null}
        connected={true}
      />
    ));
    const table = container.querySelector('table');
    expect(table?.parentElement?.className).toContain('overflow-x-auto');
    expect(container.textContent).toContain('50%');
  });

  it('clamps FleetRadar outer-orbit node label x inside [56, 464]', () => {
    const manyWorkers: WorkerRecord[] = Array.from({ length: 12 }, (_, idx) => ({
      ...REMOTE_WORKERS[0]!,
      id: `cpu-node-${idx}`,
      name: `VeryLongNodeName-${idx}`,
      status: 'online' as const,
      capabilities: {
        ...MINIMAL_CAPS,
        cores: 4
      }
    }));
    const { container } = render(() => <FleetRadar workers={manyWorkers} />);
    const groups = container.querySelectorAll<SVGGElement>('.tg-radar-node');
    expect(groups.length).toBe(12);
    for (const g of groups) {
      const m = /translate\(([-0-9.]+)\s+([-0-9.]+)\)/.exec(g.getAttribute('transform') ?? '');
      expect(m).not.toBeNull();
      const nodeX = Number(m![1]);
      const label = g.querySelector('.tg-radar-node-label');
      const offsetX = Number(label?.getAttribute('x') ?? '0');
      const absX = nodeX + offsetX;
      expect(absX).toBeGreaterThanOrEqual(55.9);
      expect(absX).toBeLessThanOrEqual(464.1);
    }
  });

  it('guards NaN cpuGflops in HardwareGrid without hiding valid gpuGflops bar and guards NaN metrics in VolunteerHero', () => {
    render(() => (
      <HardwareGrid
        capabilities={{
          ...SAMPLE_CAPS,
          cpuGflops: Number.NaN,
          gpuGflops: 120
        }}
      />
    ));
    const cpuBar = screen.getByRole('progressbar', { name: 'CPU benchmark throughput' });
    const gpuBar = screen.getByRole('progressbar', { name: 'GPU benchmark throughput' });
    expect(cpuBar).toHaveAttribute('aria-valuenow', '0');
    expect(gpuBar).toHaveAttribute('aria-valuenow', '100');

    cleanup();
    render(() => (
      <VolunteerHero
        status="reconnecting"
        workerId="w-1"
        deviceName="Test"
        concurrency={2}
        wakeLockEnabled={false}
        wakeLockSupported={false}
        wakeLockActive={false}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        activeTasks={[]}
        completedCount={1}
        failedCount={0}
        avgDurationMs={Number.NaN}
        reconnectAttempts={Number.NaN}
        errorMessage={null}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));
    const reconnectBanner = screen
      .getAllByRole('status')
      .find((el) => el.textContent?.includes('Connection lost'));
    expect(reconnectBanner).toBeDefined();
    expect(reconnectBanner).toHaveTextContent('attempt 1');
    expect(reconnectBanner?.textContent).not.toContain('NaN');
  });
});

describe('Stable device workerId persistence & Fleet deduplication', () => {
  it('deduplicates stale offline refreshes when an active worker with the same name+platform exists', () => {
    const now = 1_700_000_000_000;
    const result = deduplicateFleetWorkers([
      {
        ...REMOTE_WORKERS[0]!,
        id: 'wrk-old-off-1',
        name: '  work macbook pro ',
        status: 'offline',
        capabilities: { ...SAMPLE_CAPS, platform: 'MACOS' },
        lastHeartbeatAt: now - 50_000,
        connectedAt: now - 60_000
      },
      {
        ...REMOTE_WORKERS[0]!,
        id: 'wrk-live',
        name: 'Work MacBook Pro',
        status: 'online',
        capabilities: { ...SAMPLE_CAPS, platform: 'macos' },
        lastHeartbeatAt: now - 1_000,
        connectedAt: now - 10_000
      },
      {
        ...REMOTE_WORKERS[0]!,
        id: 'wrk-old-off-2',
        name: 'Work MacBook Pro',
        status: 'offline',
        capabilities: { ...SAMPLE_CAPS, platform: 'macos' },
        lastHeartbeatAt: now - 20_000,
        connectedAt: now - 30_000
      }
    ]);

    expect(result.map((w) => w.id)).toEqual(['wrk-live']);
  });

  it('collapses multiple offline refreshes of the same offline device to the single latest entry', () => {
    const now = 1_700_000_000_000;
    const result = deduplicateFleetWorkers([
      {
        ...REMOTE_WORKERS[1]!,
        id: 'deck-off-oldest',
        name: 'Steam Deck',
        status: 'offline',
        capabilities: { ...SAMPLE_CAPS, platform: 'linux' },
        lastHeartbeatAt: now - 120_000,
        connectedAt: now - 130_000
      },
      {
        ...REMOTE_WORKERS[1]!,
        id: 'deck-off-newest',
        name: 'steam deck ',
        status: 'offline',
        capabilities: { ...SAMPLE_CAPS, platform: 'Linux' },
        lastHeartbeatAt: now - 15_000,
        connectedAt: now - 40_000
      },
      {
        ...REMOTE_WORKERS[1]!,
        id: 'deck-off-mid',
        name: 'Steam Deck',
        status: 'offline',
        capabilities: { ...SAMPLE_CAPS, platform: 'linux' },
        lastHeartbeatAt: now - 60_000,
        connectedAt: now - 70_000
      }
    ]);

    expect(result.map((w) => w.id)).toEqual(['deck-off-newest']);
  });

  it('keeps distinct devices, concurrent online duplicates, and orders connected before offline deterministically by name then id', () => {
    const now = 1_700_000_000_000;
    const result = deduplicateFleetWorkers([
      {
        ...REMOTE_WORKERS[1]!,
        id: 'off-b',
        name: 'Old Tablet',
        status: 'offline',
        capabilities: { ...MINIMAL_CAPS, platform: 'android' },
        lastHeartbeatAt: now - 90_000,
        connectedAt: now - 100_000
      },
      {
        ...REMOTE_WORKERS[1]!,
        id: 'off-a',
        name: 'Old iPad',
        status: 'offline',
        capabilities: { ...MINIMAL_CAPS, platform: 'ios' },
        lastHeartbeatAt: now - 30_000,
        connectedAt: now - 40_000
      },
      {
        ...REMOTE_WORKERS[0]!,
        id: 'mac-win',
        name: 'Shared Name',
        status: 'reconnecting',
        capabilities: { ...MINIMAL_CAPS, platform: 'windows' },
        lastHeartbeatAt: now - 5_000,
        connectedAt: now - 20_000
      },
      {
        ...REMOTE_WORKERS[0]!,
        id: 'mac-1',
        name: 'Shared Name',
        status: 'busy',
        capabilities: { ...SAMPLE_CAPS, platform: 'macos' },
        lastHeartbeatAt: now - 2_000,
        connectedAt: now - 10_000
      },
      {
        ...REMOTE_WORKERS[0]!,
        id: 'mac-2',
        name: 'Shared Name',
        status: 'online',
        capabilities: { ...SAMPLE_CAPS, platform: 'macos' },
        lastHeartbeatAt: now - 1_000,
        connectedAt: now - 8_000
      },
      {
        ...REMOTE_WORKERS[0]!,
        id: 'mac-stale-off',
        name: 'Shared Name',
        status: 'offline',
        capabilities: { ...SAMPLE_CAPS, platform: 'macos' },
        lastHeartbeatAt: now - 500,
        connectedAt: now - 50_000
      }
    ]);

    expect(result.map((w) => w.id)).toEqual([
      'mac-1',
      'mac-2',
      'mac-win',
      'off-a',
      'off-b'
    ]);
  });

  it('handles unnamed workers without crashing or merging distinct unnamed ids', () => {
    const now = 1_700_000_000_000;
    const result = deduplicateFleetWorkers([
      {
        ...REMOTE_WORKERS[0]!,
        id: 'anon-1',
        name: undefined,
        status: 'offline',
        capabilities: { ...MINIMAL_CAPS, platform: 'linux' },
        lastHeartbeatAt: now - 20_000,
        connectedAt: now - 30_000
      },
      {
        ...REMOTE_WORKERS[0]!,
        id: 'anon-2',
        name: '   ',
        status: 'offline',
        capabilities: { ...MINIMAL_CAPS, platform: 'linux' },
        lastHeartbeatAt: now - 10_000,
        connectedAt: now - 15_000
      }
    ]);

    expect(result.map((w) => w.id)).toEqual(['anon-1', 'anon-2']);
  });

  it('keeps FleetPanel table and FleetRadar order rock-solid across status toggles, task updates, heartbeats, and shuffled API order', () => {
    const baseTime = 1_700_000_000_000;
    const makeWorker = (
      id: string,
      name: string,
      status: WorkerRecord['status'],
      heartbeatOffsetMs: number,
      webgpu = false
    ): WorkerRecord => ({
      ...REMOTE_WORKERS[1]!,
      id,
      name,
      status,
      capabilities: {
        ...MINIMAL_CAPS,
        webgpu,
        platform: name.toLowerCase().includes('ios') ? 'ios' : 'linux'
      },
      activeTaskId: status === 'busy' ? `task-${id}` : undefined,
      completedTasks: 5,
      failedTasks: 0,
      lastHeartbeatAt: baseTime + heartbeatOffsetMs,
      connectedAt: baseTime - 60_000
    });

    const initialFleet: WorkerRecord[] = [
      makeWorker('wrk-6', 'tower-cpu', 'online', 1000, true),
      makeWorker('wrk-3', 'Ios-Node-v32h', 'busy', 6000, false),
      makeWorker('wrk-1', 'rpi5-worker', 'online', 2000, false),
      makeWorker('wrk-5', 'rpi3-worker', 'reconnecting', 3000, false),
      makeWorker('wrk-2', 'Ios-Node-uu4v', 'online', 5000, false),
      makeWorker('wrk-4', 'Linux-Node-c2gl', 'busy', 4000, true)
    ];

    const expectedConnectedOrder = [
      'wrk-2', // Ios-Node-uu4v
      'wrk-3', // Ios-Node-v32h
      'wrk-4', // Linux-Node-c2gl
      'wrk-5', // rpi3-worker
      'wrk-1', // rpi5-worker
      'wrk-6'  // tower-cpu
    ];

    expect(deduplicateFleetWorkers(initialFleet).map((w) => w.id)).toEqual(
      expectedConnectedOrder
    );
    expect([...initialFleet].sort(compareFleetWorkers).map((w) => w.id)).toEqual(
      expectedConnectedOrder
    );

    const [workers, setWorkers] = createSignal<WorkerRecord[]>(initialFleet);
    const { container } = render(() => (
      <FleetPanel workers={workers()} localWorkerId="wrk-6" connected={true} />
    ));

    const getRowIds = () =>
      Array.from(container.querySelectorAll('tbody tr[data-worker-id]')).map((row) =>
        row.getAttribute('data-worker-id')
      );
    const getRadarIds = () =>
      Array.from(container.querySelectorAll('.tg-radar-node[data-worker-id]')).map((node) =>
        node.getAttribute('data-worker-id')
      );

    expect(getRowIds()).toEqual(expectedConnectedOrder);
    const initialRadarIds = getRadarIds();
    // Inner orbit (WebGPU): wrk-4, wrk-6; outer orbit (CPU): wrk-2, wrk-3, wrk-5, wrk-1
    expect(initialRadarIds).toEqual(['wrk-4', 'wrk-6', 'wrk-2', 'wrk-3', 'wrk-5', 'wrk-1']);

    // Mutate statuses (online <-> busy), heartbeats, activeTaskId, completedTasks, and shuffle array
    setWorkers([
      {
        ...initialFleet[4]!, // wrk-2 Ios-Node-uu4v
        status: 'busy',
        activeTaskId: 'task-new-2',
        completedTasks: 99,
        lastHeartbeatAt: baseTime + 50_000
      },
      {
        ...initialFleet[0]!, // wrk-6 tower-cpu
        status: 'busy',
        activeTaskId: 'task-new-6',
        completedTasks: 42,
        lastHeartbeatAt: baseTime + 90_000
      },
      {
        ...initialFleet[1]!, // wrk-3 Ios-Node-v32h
        status: 'online',
        activeTaskId: undefined,
        completedTasks: 12,
        lastHeartbeatAt: baseTime + 10_000
      },
      {
        ...initialFleet[5]!, // wrk-4 Linux-Node-c2gl
        status: 'online',
        activeTaskId: undefined,
        completedTasks: 77,
        lastHeartbeatAt: baseTime + 80_000
      },
      {
        ...initialFleet[3]!, // wrk-5 rpi3-worker
        status: 'online',
        completedTasks: 15,
        lastHeartbeatAt: baseTime + 70_000
      },
      {
        ...initialFleet[2]!, // wrk-1 rpi5-worker
        status: 'busy',
        activeTaskId: 'task-new-1',
        completedTasks: 31,
        lastHeartbeatAt: baseTime + 20_000
      }
    ]);

    expect(getRowIds()).toEqual(expectedConnectedOrder);
    expect(getRadarIds()).toEqual(initialRadarIds);

    // Moving a worker to offline removes it from the active table and moves it to collapsed offline disclosure
    setWorkers((prev) =>
      prev.map((w) =>
        w.id === 'wrk-2'
          ? { ...w, status: 'offline', activeTaskId: undefined, lastHeartbeatAt: baseTime + 120_000 }
          : w
      )
    );

    expect(getRowIds()).toEqual([
      'wrk-3',
      'wrk-4',
      'wrk-5',
      'wrk-1',
      'wrk-6'
    ]);
    expect(screen.getByRole('button', { name: /Show offline \(1\)/i })).toBeInTheDocument();
  });

  it('deduplicates FleetPanel table, FleetRadar nodes, and App Fleet tab badge', async () => {
    const now = Date.now();
    const workers: WorkerRecord[] = [
      {
        ...REMOTE_WORKERS[0]!,
        id: 'wrk-mac-old-1',
        name: 'Work MacBook Pro',
        status: 'offline',
        lastHeartbeatAt: now - 120_000,
        connectedAt: now - 150_000
      },
      {
        ...REMOTE_WORKERS[0]!,
        id: 'wrk-mac-live',
        name: 'Work MacBook Pro',
        status: 'online',
        lastHeartbeatAt: now - 1_000,
        connectedAt: now - 10_000
      },
      {
        ...REMOTE_WORKERS[1]!,
        id: 'wrk-deck-old-1',
        name: 'Steam Deck',
        status: 'offline',
        lastHeartbeatAt: now - 90_000,
        connectedAt: now - 120_000
      },
      {
        ...REMOTE_WORKERS[1]!,
        id: 'wrk-deck-old-2',
        name: 'Steam Deck',
        status: 'offline',
        lastHeartbeatAt: now - 30_000,
        connectedAt: now - 60_000
      }
    ];

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).includes('/api/snapshot')) {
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
            workers,
            jobs: [],
            recentTasks: []
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      return new Response('{}', { status: 200 });
    }) as typeof fetch;

    const { container } = render(() => <App />);
    await waitFor(() => {
      const tablist = screen.getByRole('tablist', { name: /TabGrid Views/i });
      const fleetTab = within(tablist).getByRole('tab', { name: /Fleet/i });
      expect(fleetTab).toHaveTextContent('1');
    });

    fireEvent.click(within(screen.getByRole('tablist', { name: /TabGrid Views/i })).getByRole('tab', { name: /Fleet/i }));

    await waitFor(() => {
      const rows = container.querySelectorAll('tbody tr[data-worker-id]');
      expect(rows).toHaveLength(1);
      const ids = Array.from(rows).map((r) => r.getAttribute('data-worker-id'));
      expect(ids).toEqual(['wrk-mac-live']);
      const radarNodes = container.querySelectorAll('.tg-radar-node[data-worker-id]');
      expect(radarNodes).toHaveLength(1);
      expect(screen.getByRole('button', { name: /Topology Radar/i })).toHaveTextContent('1/1');
      expect(screen.getByRole('button', { name: /Show offline \(1\)/i })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /Show offline \(1\)/i }));
    expect(
      container.querySelector('[data-offline-worker-id="wrk-deck-old-2"]')
    ).toBeInTheDocument();
  });

  it('persists and reuses localStorage["tabgrid.deviceWorkerId"] across gridStore instances', async () => {
    const registeredIds: Array<string | undefined> = [];
    const registerSpy = vi.spyOn(VolunteerNode.prototype, 'subscribe').mockImplementation(
      async function (this: VolunteerNode) {
        const internal = this as unknown as { workerId?: string };
        registeredIds.push(internal.workerId);
        return {
          ...REMOTE_WORKERS[0]!,
          id: internal.workerId ?? 'fallback',
          status: 'online'
        };
      }
    );
    vi.spyOn(VolunteerNode.prototype, 'stopNow').mockResolvedValue(undefined);

    const store1 = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS
    });
    const persisted = window.localStorage.getItem('tabgrid.deviceWorkerId');
    expect(persisted).toMatch(/^wrk_/);

    await store1.subscribe();
    await store1.dispose();

    const store2 = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS
    });
    expect(window.localStorage.getItem('tabgrid.deviceWorkerId')).toBe(persisted);

    await store2.subscribe();
    await store2.dispose();

    expect(registerSpy).toHaveBeenCalledTimes(2);
    expect(registeredIds).toEqual([persisted, persisted]);
  });

  it('degrades gracefully when localStorage throws in private mode', async () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('SecurityError');
    });
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('QuotaExceededError');
    });

    let seenWorkerId: string | undefined;
    vi.spyOn(VolunteerNode.prototype, 'subscribe').mockImplementation(
      async function (this: VolunteerNode) {
        const internal = this as unknown as { workerId?: string };
        seenWorkerId = internal.workerId;
        return {
          ...REMOTE_WORKERS[0]!,
          id: internal.workerId ?? 'fallback',
          status: 'online'
        };
      }
    );
    vi.spyOn(VolunteerNode.prototype, 'stopNow').mockResolvedValue(undefined);

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS
    });
    await store.subscribe();
    await store.dispose();

    expect(seenWorkerId).toMatch(/^wrk_/);
  });
});

describe('UX-9 smoothness, stability, and mobile layout regressions', () => {
  it('FleetPanel puts Live cell on full-width row 4 on mobile and keeps tr DOM node & focus stable across heartbeats', () => {
    const [workers, setWorkers] = createSignal<WorkerRecord[]>(REMOTE_WORKERS);
    const { container } = render(() => (
      <FleetPanel workers={workers()} localWorkerId="worker-mac-1234" connected={true} />
    ));

    const initialRow = container.querySelector(
      'tr[data-worker-id="worker-mac-1234"]'
    ) as HTMLTableRowElement;
    expect(initialRow).toBeInTheDocument();
    initialRow.focus();
    expect(document.activeElement).toBe(initialRow);

    const cells = initialRow.querySelectorAll('td');
    const liveCell = cells[cells.length - 1] as HTMLTableCellElement;
    expect(liveCell).toHaveClass('col-span-2', 'row-start-4', 'md:col-span-1', 'md:row-start-auto');

    // Simulate heartbeat + telemetry SSE update replacing object references
    setWorkers((prev) =>
      prev.map((w) =>
        w.id === 'worker-mac-1234'
          ? {
              ...w,
              completedTasks: w.completedTasks + 1,
              lastHeartbeatAt: Date.now(),
              telemetry: {
                sampledAt: Date.now(),
                activeLanes: 1,
                maxLanes: 4,
                tasksPerMin: 12,
                avgTaskMs: 80,
                connectionState: 'connected',
                networkRttMs: 9
              },
              goal: {
                stage: 'evaluating',
                progress: 0.5,
                unitsDone: 5,
                unitsTotal: 10
              }
            }
          : { ...w }
      )
    );

    const updatedRow = container.querySelector(
      'tr[data-worker-id="worker-mac-1234"]'
    ) as HTMLTableRowElement;
    expect(updatedRow).toBe(initialRow);
    expect(document.activeElement).toBe(initialRow);
    expect(updatedRow.textContent).toContain('43 ok');
    expect(updatedRow.textContent).toContain('evaluating');
  });

  it('JobsPanel keeps article DOM node & focus stable across job.updated ticks and wires aria-controls + inert', () => {
    const [jobs, setJobs] = createSignal<JobRecord[]>(SAMPLE_JOBS);
    const { container } = render(() => (
      <JobsPanel
        jobs={jobs()}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => [])}
      />
    ));

    const initialArticle = container.querySelector(
      'article[data-job-id="job-mandel-001"]'
    ) as HTMLElement;
    const viewBtn = within(initialArticle).getByRole('button', { name: 'View Results' });
    const controlsId = viewBtn.getAttribute('aria-controls');
    expect(controlsId).toBeTruthy();
    const collapse = container.querySelector(`#${controlsId}`) as HTMLElement;
    expect(collapse).toHaveClass('tg-collapse');
    expect(collapse).toHaveAttribute('data-open', 'false');
    expect(collapse).toHaveAttribute('aria-hidden', 'true');
    expect(collapse).toHaveAttribute('inert');
    expect(collapse).not.toHaveClass('invisible');

    viewBtn.focus();
    expect(document.activeElement).toBe(viewBtn);

    // Simulate job.updated SSE tick replacing job object reference
    setJobs([
      {
        ...SAMPLE_JOBS[0]!,
        completedTasks: 6,
        pendingTasks: 0,
        leasedTasks: 2,
        updatedAt: Date.now()
      }
    ]);

    const updatedArticle = container.querySelector(
      'article[data-job-id="job-mandel-001"]'
    ) as HTMLElement;
    expect(updatedArticle).toBe(initialArticle);
    expect(document.activeElement).toBe(viewBtn);
    expect(updatedArticle.textContent).toContain('6 / 8 tasks complete');
  });

  it('FleetRadar attaches tg-radar-node-body to the inner node group', () => {
    const { container } = render(() => (
      <FleetRadar workers={REMOTE_WORKERS} localWorkerId="worker-mac-1234" />
    ));
    const bodies = container.querySelectorAll('.tg-radar-node .tg-radar-node-body');
    expect(bodies.length).toBe(REMOTE_WORKERS.length);
  });

  it('VolunteerHero wires Settings aria-controls/inert, double-rAF open without double-tap stuck state, stacked mobile URL, and stable interval', () => {
    vi.useFakeTimers();
    const rafQueue: Array<FrameRequestCallback> = [];
    const origRaf = window.requestAnimationFrame;
    const origCancelRaf = window.cancelAnimationFrame;
    const origMatchMedia = window.matchMedia;
    let nextRafId = 1;
    const rafMap = new Map<number, FrameRequestCallback>();

    window.requestAnimationFrame = vi.fn((cb: FrameRequestCallback) => {
      const id = nextRafId++;
      rafMap.set(id, cb);
      rafQueue.push(cb);
      return id;
    });
    window.cancelAnimationFrame = vi.fn((id: number) => {
      rafMap.delete(id);
    });
    window.matchMedia = vi.fn(() => ({
      matches: false,
      media: '',
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn()
    })) as unknown as typeof window.matchMedia;

    const setIntervalSpy = vi.spyOn(globalThis, 'setInterval');
    try {
      const makeRun = (n: number): RecentRunView => ({
        taskId: `t-${n}`,
        key: `task-${n}`,
        executor: 'builtin-demo',
        status: 'completed',
        durationMs: 12,
        finishedAt: Date.now()
      });

      const [recentRuns, setRecentRuns] = createSignal<RecentRunView[]>([makeRun(1)]);
      const { container } = render(() => (
        <VolunteerHero
          status="online"
          workerId="w-1"
          deviceName="Mac"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={true}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://127.0.0.1:8765"
          activeTasks={[]}
          recentRuns={recentRuns()}
          completedCount={1}
          failedCount={0}
          avgDurationMs={12}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));

      const callsAfterFirst = setIntervalSpy.mock.calls.length;
      setRecentRuns([makeRun(1), makeRun(2)]);
      setRecentRuns([makeRun(1), makeRun(2), makeRun(3)]);
      expect(setIntervalSpy.mock.calls.length).toBe(callsAfterFirst);

      const summary = screen.getByText(/Settings & Live Telemetry/i).closest('summary') as HTMLElement;
      const controlsId = summary.getAttribute('aria-controls');
      expect(controlsId).toBeTruthy();
      const collapse = container.querySelector(`#${controlsId}`) as HTMLElement;
      expect(summary).toHaveAttribute('aria-expanded', 'false');
      expect(collapse).toHaveAttribute('aria-hidden', 'true');
      expect(collapse).toHaveAttribute('inert');

      // Flush any pending feed-row enter rAFs before testing Settings double-rAF
      rafMap.clear();

      // Open -> triggers double-rAF
      fireEvent.click(summary);
      expect(rafMap.size).toBe(1);
      expect(collapse).toHaveAttribute('data-open', 'false');
      const firstCb = [...rafMap.values()][0]!;
      rafMap.clear();
      firstCb(16);
      expect(rafMap.size).toBe(1);
      expect(collapse).toHaveAttribute('data-open', 'false');
      const secondCb = [...rafMap.values()][0]!;
      rafMap.clear();
      secondCb(32);
      expect(summary).toHaveAttribute('aria-expanded', 'true');
      expect(collapse).toHaveAttribute('data-open', 'true');
      expect(collapse).toHaveAttribute('aria-hidden', 'false');
      expect(collapse).not.toHaveAttribute('inert');

      // Immediately close and re-open mid-collapse (no double-tap bug)
      fireEvent.click(summary);
      expect(summary).toHaveAttribute('aria-expanded', 'false');
      expect(collapse).toHaveAttribute('data-open', 'false');
      expect(collapse).toHaveAttribute('aria-hidden', 'true');
      expect(collapse).toHaveAttribute('inert');

      fireEvent.click(summary);
      expect(rafMap.size).toBe(1);

      // URL input row stacks cleanly on mobile
      const urlRow = screen.getByPlaceholderText('http://127.0.0.1:8765').parentElement as HTMLElement;
      expect(urlRow).toHaveClass('flex-col', 'sm:flex-row');
    } finally {
      window.requestAnimationFrame = origRaf;
      window.cancelAnimationFrame = origCancelRaf;
      window.matchMedia = origMatchMedia;
      vi.useRealTimers();
    }
  });

  it('ActivityFeed uses full-width wrapping on mobile and ObservabilityPanel deduplicates legend names & tightens table padding', () => {
    const entries: ActivityEntry[] = [
      {
        id: 'a-1',
        timestamp: Date.now(),
        level: 'info',
        source: 'runner',
        message: 'Long task status message for mobile wrapping check'
      }
    ];
    const { container: feedContainer } = render(() => <ActivityFeed entries={entries} />);
    const msg = feedContainer.querySelector('.tg-feed-item span:last-child') as HTMLElement;
    expect(msg).toHaveClass('basis-full', 'sm:basis-0');

    const { container: obsContainer } = render(() => (
      <ObservabilityPanel
        metrics={{
          generatedAt: Date.now(),
          summary: {
            totalExecutions: 10,
            completed: 10,
            failed: 0,
            expired: 0,
            successRate: 1,
            totalComputeMs: 1000,
            avgMs: 100,
            p50Ms: 90,
            p95Ms: 140,
            tasksPerMin: 5
          },
          devices: [
            {
              workerId: 'w-a',
              workerName: 'Shared Mac',
              platform: 'macos',
              gpuRenderer: 'Apple M3 Max',
              completed: 6,
              failed: 0,
              expired: 0,
              successRate: 1,
              totalComputeMs: 600,
              avgMs: 100,
              minMs: 80,
              p50Ms: 90,
              p95Ms: 130,
              maxMs: 140,
              shareOfWorkPct: 60,
              tasksPerMin: 3,
              firstSeenAt: Date.now() - 60_000,
              lastActiveAt: Date.now()
            },
            {
              workerId: 'w-b',
              workerName: 'Shared Mac',
              platform: 'macos',
              gpuRenderer: 'Apple M3 Max',
              completed: 4,
              failed: 0,
              expired: 0,
              successRate: 1,
              totalComputeMs: 400,
              avgMs: 100,
              minMs: 85,
              p50Ms: 95,
              p95Ms: 140,
              maxMs: 150,
              shareOfWorkPct: 40,
              tasksPerMin: 2,
              firstSeenAt: Date.now() - 60_000,
              lastActiveAt: Date.now()
            }
          ],
          executors: [],
          timeline: [],
          recent: []
        }}
        loading={false}
        error={null}
        range="24h"
        onRangeChange={vi.fn()}
        onRefresh={vi.fn()}
        selectedWorkerId=""
        onSelectWorker={vi.fn()}
      />
    ));

    const legendItems = obsContainer.querySelectorAll('.tg-obs-legend-item');
    expect(legendItems).toHaveLength(1);
    expect(legendItems[0]!.textContent).toContain('Shared Mac');

    const th = obsContainer.querySelector('.tg-obs-table thead th') as HTMLElement;
    const td = obsContainer.querySelector('.tg-obs-table tbody td') as HTMLElement;
    expect(th).toHaveClass('px-3', 'py-2.5');
    expect(td).toHaveClass('px-3', 'py-2.5');
  });

  it('App hides Ctrl K shortcut button on mobile and wires CollapsibleDrawer + EnableGuide aria-controls/inert', () => {
    globalThis.fetch = vi.fn(async () => new Response('{}', { status: 200 }));
    const { container } = render(() => <App />);

    const paletteBtn = screen.getByRole('button', { name: 'Open command palette' });
    expect(paletteBtn).toHaveClass('hidden', 'sm:inline-flex');

    const hwSummary = screen.getByText('Device Hardware').closest('summary') as HTMLElement;
    const hwControlsId = hwSummary.getAttribute('aria-controls');
    expect(hwControlsId).toBeTruthy();
    const hwCollapse = container.querySelector(`#${hwControlsId}`) as HTMLElement;
    expect(hwCollapse).toHaveAttribute('aria-hidden', 'true');
    expect(hwCollapse).toHaveAttribute('inert');

    const { container: hwGridContainer } = render(() => (
      <HardwareGrid capabilities={{ ...MINIMAL_CAPS, platform: 'macos' }} />
    ));
    const guideSummary = hwGridContainer.querySelector(
      'details.tg-enable-guide summary'
    ) as HTMLElement;
    const guideControlsId = guideSummary.getAttribute('aria-controls');
    expect(guideControlsId).toBeTruthy();
    const guideCollapse = hwGridContainer.querySelector(`#${guideControlsId}`) as HTMLElement;
    expect(guideCollapse).toHaveAttribute('aria-hidden', 'true');
    expect(guideCollapse).toHaveAttribute('inert');
  });

  it('smoothly staggers entering -> open phases for newly arriving tasks in VolunteerHero', () => {
    vi.useFakeTimers();
    const origRaf = window.requestAnimationFrame;
    const origCancelRaf = window.cancelAnimationFrame;
    const origMatchMedia = window.matchMedia;
    let nextRafId = 1;
    const rafMap = new Map<number, FrameRequestCallback>();
    const flushRaf = () => {
      const callbacks = [...rafMap.values()];
      rafMap.clear();
      for (const cb of callbacks) {
        cb(performance.now());
      }
    };

    window.requestAnimationFrame = vi.fn((cb: FrameRequestCallback) => {
      const id = nextRafId++;
      rafMap.set(id, cb);
      return id;
    });
    window.cancelAnimationFrame = vi.fn((id: number) => {
      rafMap.delete(id);
    });
    window.matchMedia = vi.fn(() => ({
      matches: false,
      media: '',
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn()
    })) as unknown as typeof window.matchMedia;

    try {
      const makeRun = (id: string): RecentRunView => ({
        taskId: id,
        key: id,
        executor: 'builtin-demo',
        status: 'completed',
        durationMs: 25,
        finishedAt: Date.now()
      });

      const [runs, setRuns] = createSignal<RecentRunView[]>([makeRun('initial-1')]);
      const { container } = render(() => (
        <VolunteerHero
          status="online"
          workerId="w-1"
          deviceName="Mac"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://127.0.0.1:8765"
          activeTasks={[]}
          recentRuns={runs()}
          completedCount={runs().length}
          failedCount={0}
          avgDurationMs={25}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));

      // Initial mount row starts open immediately at slot index 0 inside <ol class="tg-feed-list">
      const primaryList = screen.getByTestId('recent-local-runs') as HTMLOListElement;
      expect(primaryList.tagName).toBe('OL');
      expect(primaryList).toHaveClass('tg-feed-list');
      expect(primaryList.style.height).toBe('38px');

      const initialRow = container.querySelector('li[data-task-id="initial-1"]') as HTMLLIElement;
      expect(initialRow).toHaveClass('tg-feed-slot');
      expect(initialRow).toHaveAttribute('data-phase', 'open');
      expect(initialRow.style.getPropertyValue('--tg-slot-index')).toBe('0');
      const taskRowInner = initialRow.querySelector('.tg-task-row') as HTMLElement;
      expect(taskRowInner).toHaveClass('h-[38px]', 'overflow-hidden', 'whitespace-nowrap');

      // Burst of 2 new rows arrives simultaneously; existing row glides 0 -> 2 via --tg-slot-index
      setRuns([makeRun('burst-2'), makeRun('burst-1'), makeRun('initial-1')]);

      expect(primaryList.style.height).toBe('126px');
      const rowBurst2 = container.querySelector('li[data-task-id="burst-2"]') as HTMLLIElement;
      const rowBurst1 = container.querySelector('li[data-task-id="burst-1"]') as HTMLLIElement;
      expect(rowBurst2).toHaveAttribute('data-phase', 'entering');
      expect(rowBurst1).toHaveAttribute('data-phase', 'entering');
      expect(rowBurst2.style.getPropertyValue('--tg-slot-index')).toBe('0');
      expect(rowBurst1.style.getPropertyValue('--tg-slot-index')).toBe('1');
      expect(initialRow.style.getPropertyValue('--tg-slot-index')).toBe('2');

      // First row opens via double-rAF with zero setTimeout delay; second stays entering due to 160ms stagger
      flushRaf();
      expect(rowBurst2).toHaveAttribute('data-phase', 'entering');
      flushRaf();
      expect(rowBurst2).toHaveAttribute('data-phase', 'open');
      expect(rowBurst1).toHaveAttribute('data-phase', 'entering');

      // Second row opens after the 160ms burst stagger + rAF
      vi.advanceTimersByTime(160);
      flushRaf();
      expect(rowBurst1).toHaveAttribute('data-phase', 'open');
    } finally {
      window.requestAnimationFrame = origRaf;
      window.cancelAnimationFrame = origCancelRaf;
      window.matchMedia = origMatchMedia;
      vi.useRealTimers();
    }
  });

  it('defers smooth exit for finished rows aging past DEFAULT_VISIBLE_RUNS before moving to overflow', () => {
    vi.useFakeTimers();
    const origMatchMedia = window.matchMedia;
    window.matchMedia = vi.fn(() => ({
      matches: false,
      media: '',
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn()
    })) as unknown as typeof window.matchMedia;

    try {
      const makeRun = (id: string, offsetMs: number): RecentRunView => ({
        taskId: id,
        key: id,
        executor: 'builtin-demo',
        status: 'completed',
        durationMs: 30,
        finishedAt: Date.now() - offsetMs
      });

      const initial = [
        makeRun('run-1', 1000),
        makeRun('run-2', 2000),
        makeRun('run-3', 3000),
        makeRun('run-4', 4000)
      ];
      const [runs, setRuns] = createSignal<RecentRunView[]>(initial);

      const { container } = render(() => (
        <VolunteerHero
          status="online"
          workerId="w-1"
          deviceName="Mac"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://127.0.0.1:8765"
          activeTasks={[]}
          recentRuns={runs()}
          completedCount={runs().length}
          failedCount={0}
          avgDurationMs={30}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));

      const primaryList = screen.getByTestId('recent-local-runs') as HTMLOListElement;
      expect(primaryList.style.height).toBe('170px');

      const agedNodeBefore = container.querySelector('li[data-task-id="run-4"]') as HTMLLIElement;
      expect(agedNodeBefore).toHaveAttribute('data-phase', 'open');
      expect(agedNodeBefore.style.getPropertyValue('--tg-slot-index')).toBe('3');

      // Push a 5th newer run -> run-4 ages past DEFAULT_VISIBLE_RUNS (4), container height stays 170px
      setRuns([makeRun('run-5', 0), ...initial]);

      // Exact same DOM node stays in primary list in exiting phase at slot index 4 (zero duplication in overflow)
      expect(primaryList.style.height).toBe('170px');
      const agedInPrimary = primaryList.querySelector('li[data-task-id="run-4"]') as HTMLLIElement;
      expect(agedInPrimary).toBe(agedNodeBefore);
      expect(agedInPrimary).toHaveAttribute('data-phase', 'exiting');
      expect(agedInPrimary.style.getPropertyValue('--tg-slot-index')).toBe('4');
      expect(agedInPrimary).toHaveAttribute('aria-hidden', 'true');
      expect(
        (primaryList.querySelector('li[data-task-id="run-1"]') as HTMLLIElement).style.getPropertyValue(
          '--tg-slot-index'
        )
      ).toBe('1');
      expect(container.querySelectorAll('li[data-task-id="run-4"]')).toHaveLength(1);
      expect(screen.queryByTestId('toggle-more-runs')).not.toBeInTheDocument();

      // After 520ms exit envelope completes, run-4 unmounts from primary and moves to static overflow
      vi.advanceTimersByTime(520);
      expect(primaryList.style.height).toBe('170px');
      expect(primaryList.querySelector('li[data-task-id="run-4"]')).toBeNull();
      expect(screen.getByTestId('toggle-more-runs')).toHaveTextContent('Show 1 more');
      const olderList = document.getElementById('older-local-runs') as HTMLElement;
      const agedInOverflow = olderList.querySelector('li[data-task-id="run-4"]') as HTMLLIElement;
      expect(agedInOverflow).toBeTruthy();
      expect(agedInOverflow).toHaveClass('tg-feed-overflow-slot');
      expect(agedInOverflow.style.getPropertyValue('--tg-slot-index')).toBe('');
      expect(agedInOverflow).toHaveAttribute('data-phase', 'open');

      // Clicking "Show N more" mid-exit flushes exiting row into overflow with zero duplicates
      setRuns([makeRun('run-6', 0), makeRun('run-5', 500), ...initial]);
      expect(primaryList.querySelector('li[data-task-id="run-3"]')).toHaveAttribute(
        'data-phase',
        'exiting'
      );
      fireEvent.click(screen.getByTestId('toggle-more-runs'));
      expect(primaryList.querySelector('li[data-task-id="run-3"]')).toBeNull();
      expect(container.querySelectorAll('li[data-task-id="run-3"]')).toHaveLength(1);
      expect(
        (document.getElementById('older-local-runs') as HTMLElement).querySelector(
          'li[data-task-id="run-3"]'
        )
      ).toHaveAttribute('data-phase', 'open');
    } finally {
      window.matchMedia = origMatchMedia;
      vi.useRealTimers();
    }
  });

  it('prevents ultra-fast active tasks (< 400ms) from strobing and preserves DOM node on morph', () => {
    vi.useFakeTimers();
    const origMatchMedia = window.matchMedia;
    window.matchMedia = vi.fn(() => ({
      matches: false,
      media: '',
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn()
    })) as unknown as typeof window.matchMedia;

    try {
      const fastTask: TaskRecord = {
        ...SAMPLE_TASKS[0]!,
        id: 't-fast',
        key: 'fast-shard'
      };
      const startTs = Date.now();
      const [activeTasks, setActiveTasks] = createSignal<ActiveTaskView[]>([
        { task: fastTask, progress: 0.3, startedAt: startTs }
      ]);
      const [recentRuns, setRecentRuns] = createSignal<RecentRunView[]>([]);

      const { container } = render(() => (
        <VolunteerHero
          status="busy"
          workerId="w-1"
          deviceName="Mac"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://127.0.0.1:8765"
          activeTasks={activeTasks()}
          recentRuns={recentRuns()}
          completedCount={recentRuns().length}
          failedCount={0}
          avgDurationMs={50}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));

      const originalNode = container.querySelector('li[data-task-id="t-fast"]') as HTMLLIElement;
      expect(originalNode).toHaveAttribute('data-row-state', 'active');

      // Finishes in 50ms (< 400ms)
      vi.advanceTimersByTime(50);
      setRecentRuns([
        {
          taskId: 't-fast',
          key: 'fast-shard',
          executor: 'webgpu-compute',
          status: 'completed',
          durationMs: 50,
          finishedAt: Date.now()
        }
      ]);
      setActiveTasks([]);

      // Holds calmly at 100% active state on the exact same DOM node until 400ms
      expect(container.querySelector('li[data-task-id="t-fast"]')).toBe(originalNode);
      expect(originalNode).toHaveAttribute('data-row-state', 'active');
      expect(within(originalNode).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '100');

      // After remaining 350ms, morphs smoothly in place to completed with zero DOM teardown
      vi.advanceTimersByTime(350);
      expect(container.querySelector('li[data-task-id="t-fast"]')).toBe(originalNode);
      expect(originalNode).toHaveAttribute('data-row-state', 'completed');
      expect(within(originalNode).queryByRole('progressbar')).not.toBeInTheDocument();
      expect(originalNode).toHaveTextContent('50 ms');
    } finally {
      window.matchMedia = origMatchMedia;
      vi.useRealTimers();
    }
  });

  it('renders feed enter, exit, and fast morph immediately under prefers-reduced-motion: reduce', () => {
    vi.useFakeTimers();
    const origMatchMedia = window.matchMedia;
    window.matchMedia = vi.fn((query: string) => ({
      matches: query === '(prefers-reduced-motion: reduce)',
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn()
    })) as unknown as typeof window.matchMedia;

    try {
      const makeRun = (id: string, offsetMs: number): RecentRunView => ({
        taskId: id,
        key: id,
        executor: 'builtin-demo',
        status: 'completed',
        durationMs: 15,
        finishedAt: Date.now() - offsetMs
      });

      const fastTask: TaskRecord = {
        ...SAMPLE_TASKS[0]!,
        id: 't-rm-fast',
        key: 'rm-fast'
      };
      const [activeTasks, setActiveTasks] = createSignal<ActiveTaskView[]>([
        { task: fastTask, progress: 0.2, startedAt: Date.now() }
      ]);
      const [runs, setRuns] = createSignal<RecentRunView[]>([
        makeRun('rm-1', 1000),
        makeRun('rm-2', 2000),
        makeRun('rm-3', 3000)
      ]);

      const { container } = render(() => (
        <VolunteerHero
          status="busy"
          workerId="w-1"
          deviceName="Mac"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://127.0.0.1:8765"
          activeTasks={activeTasks()}
          recentRuns={runs()}
          completedCount={runs().length}
          failedCount={0}
          avgDurationMs={15}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));

      // Ultra-fast task finishes immediately under reduced motion
      const fastNode = container.querySelector('li[data-task-id="t-rm-fast"]') as HTMLLIElement;
      setRuns([makeRun('t-rm-fast', 0), ...runs()]);
      setActiveTasks([]);
      expect(container.querySelector('li[data-task-id="t-rm-fast"]')).toBe(fastNode);
      expect(fastNode).toHaveAttribute('data-row-state', 'completed');

      // New row enters immediately as open at slot 0, existing rows shift --tg-slot-index, aged row moves immediately to overflow (never exiting)
      setRuns([makeRun('rm-new', 0), ...runs()]);
      const primaryList = screen.getByTestId('recent-local-runs') as HTMLOListElement;
      const newRow = primaryList.querySelector('li[data-task-id="rm-new"]') as HTMLLIElement;
      expect(newRow).toHaveAttribute('data-phase', 'open');
      expect(newRow.style.getPropertyValue('--tg-slot-index')).toBe('0');
      expect(fastNode.style.getPropertyValue('--tg-slot-index')).toBe('1');
      expect(primaryList.querySelector('li[data-task-id="rm-3"]')).toBeNull();
      expect(screen.getByTestId('toggle-more-runs')).toHaveTextContent('Show 1 more');
    } finally {
      window.matchMedia = origMatchMedia;
      vi.useRealTimers();
    }
  });
});

describe('VolunteerHero task settle animations', () => {
  const mockMatchMedia = (reduced: boolean) => {
    const origMatchMedia = window.matchMedia;
    window.matchMedia = vi.fn((query: string) => ({
      matches: reduced && query === '(prefers-reduced-motion: reduce)',
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn()
    })) as unknown as typeof window.matchMedia;
    return () => {
      window.matchMedia = origMatchMedia;
    };
  };

  it('settles live active -> completed rows in place with checkmark SVG, progress bar resolve, and 820ms cleanup', () => {
    vi.useFakeTimers();
    const restoreMatchMedia = mockMatchMedia(false);

    try {
      const slowTask: TaskRecord = {
        ...SAMPLE_TASKS[0]!,
        id: 't-settle-ok-slow',
        key: 'tile-slow-ok'
      };
      const fastTask: TaskRecord = {
        ...SAMPLE_TASKS[0]!,
        id: 't-settle-ok-fast',
        key: 'tile-fast-ok'
      };
      const startTs = Date.now();
      const [activeTasks, setActiveTasks] = createSignal<ActiveTaskView[]>([
        { task: slowTask, progress: 0.4, startedAt: startTs },
        { task: fastTask, progress: 0.25, startedAt: startTs }
      ]);
      const [recentRuns, setRecentRuns] = createSignal<RecentRunView[]>([]);

      const { container } = render(() => (
        <VolunteerHero
          status="busy"
          workerId="w-1"
          deviceName="Mac"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://127.0.0.1:8765"
          activeTasks={activeTasks()}
          recentRuns={recentRuns()}
          completedCount={recentRuns().length}
          failedCount={0}
          avgDurationMs={250}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));

      const fastLi = container.querySelector('li[data-task-id="t-settle-ok-fast"]') as HTMLLIElement;
      const slowLi = container.querySelector('li[data-task-id="t-settle-ok-slow"]') as HTMLLIElement;
      expect(fastLi).toHaveAttribute('data-row-state', 'active');
      expect(slowLi).toHaveAttribute('data-row-state', 'active');

      // 1) Fast task finishes at 60ms (< 400ms FAST_TASK_MIN_ACTIVE_MS): holds active until 400ms
      vi.advanceTimersByTime(60);
      setRecentRuns([
        {
          taskId: 't-settle-ok-fast',
          key: 'tile-fast-ok',
          executor: 'webgpu-compute',
          status: 'completed',
          durationMs: 60,
          finishedAt: Date.now()
        }
      ]);
      setActiveTasks([{ task: slowTask, progress: 0.7, startedAt: startTs }]);

      const fastRow = fastLi.querySelector('.tg-task-row') as HTMLElement;
      expect(fastRow).not.toHaveAttribute('data-settled');
      expect(fastLi).toHaveAttribute('data-row-state', 'active');

      // Advance remaining 340ms -> fast task settles at 400ms with zero DOM teardown
      vi.advanceTimersByTime(340);
      expect(container.querySelector('li[data-task-id="t-settle-ok-fast"]')).toBe(fastLi);
      expect(fastLi).toHaveAttribute('data-row-state', 'completed');
      expect(fastRow).toHaveAttribute('data-settled', 'completed');
      expect(fastRow.querySelector('.tg-settle-check')).toBeInTheDocument();
      expect(fastRow.querySelector('.sr-only')).toHaveTextContent('completed');

      const fastBarTrack = fastRow.querySelector('.tg-bar-track') as HTMLElement;
      expect(fastBarTrack).toBeInTheDocument();
      expect(fastBarTrack).toHaveAttribute('aria-hidden', 'true');
      expect(fastBarTrack).not.toHaveAttribute('role');
      const fastBarFill = fastRow.querySelector('.tg-bar-fill') as HTMLElement;
      expect(fastBarFill).toBeInTheDocument();
      expect(fastBarFill.style.transform).toBe('scaleX(1)');
      expect(fastBarFill).toHaveClass('bg-ok/85');

      // 2) Slow task finishes at 450ms (>= 400ms): settles immediately with zero delay
      vi.advanceTimersByTime(50);
      setRecentRuns((prev) => [
        {
          taskId: 't-settle-ok-slow',
          key: 'tile-slow-ok',
          executor: 'webgpu-compute',
          status: 'completed',
          durationMs: 450,
          finishedAt: Date.now()
        },
        ...prev
      ]);
      setActiveTasks([]);

      const slowRow = slowLi.querySelector('.tg-task-row') as HTMLElement;
      expect(container.querySelector('li[data-task-id="t-settle-ok-slow"]')).toBe(slowLi);
      expect(slowLi).toHaveAttribute('data-row-state', 'completed');
      expect(slowRow).toHaveAttribute('data-settled', 'completed');
      expect(slowRow.querySelector('.tg-settle-check')).toBeInTheDocument();
      const slowBarTrack = slowRow.querySelector('.tg-bar-track') as HTMLElement;
      expect(slowBarTrack).toBeInTheDocument();
      expect(slowBarTrack).toHaveAttribute('aria-hidden', 'true');
      expect(slowBarTrack).not.toHaveAttribute('role');
      expect((slowRow.querySelector('.tg-bar-fill') as HTMLElement).style.transform).toBe(
        'scaleX(1)'
      );

      // 770ms later (820ms after fast task settled): fast task clears data-settled & unmounts bar; slow task still settling
      vi.advanceTimersByTime(770);
      expect(fastRow).not.toHaveAttribute('data-settled');
      expect(fastRow.querySelector('.tg-bar-track')).toBeNull();
      expect(fastRow.querySelector('.tg-settle-check')).toBeInTheDocument();
      expect(slowRow).toHaveAttribute('data-settled', 'completed');
      expect(slowRow.querySelector('.tg-bar-track')).toBeInTheDocument();

      // 50ms later (820ms after slow task settled): slow task clears data-settled & unmounts bar
      vi.advanceTimersByTime(50);
      expect(slowRow).not.toHaveAttribute('data-settled');
      expect(slowRow.querySelector('.tg-bar-track')).toBeNull();
      expect(slowRow.querySelector('.tg-settle-check')).toBeInTheDocument();
    } finally {
      restoreMatchMedia();
      vi.useRealTimers();
    }
  });

  it('settles live active -> failed rows with cross SVG paths, sr-only label, error bar styling, and 820ms cleanup', () => {
    vi.useFakeTimers();
    const restoreMatchMedia = mockMatchMedia(false);

    try {
      const failTask: TaskRecord = {
        ...SAMPLE_TASKS[0]!,
        id: 't-settle-err',
        key: 'tile-fail'
      };
      const startTs = Date.now();
      const [activeTasks, setActiveTasks] = createSignal<ActiveTaskView[]>([
        { task: failTask, progress: 0.55, startedAt: startTs }
      ]);
      const [recentRuns, setRecentRuns] = createSignal<RecentRunView[]>([]);

      const { container } = render(() => (
        <VolunteerHero
          status="busy"
          workerId="w-1"
          deviceName="Mac"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://127.0.0.1:8765"
          activeTasks={activeTasks()}
          recentRuns={recentRuns()}
          completedCount={0}
          failedCount={recentRuns().length}
          avgDurationMs={null}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));

      const li = container.querySelector('li[data-task-id="t-settle-err"]') as HTMLLIElement;
      expect(li).toHaveAttribute('data-row-state', 'active');

      // Runs >= 400ms then fails
      vi.advanceTimersByTime(450);
      setRecentRuns([
        {
          taskId: 't-settle-err',
          key: 'tile-fail',
          executor: 'webgpu-compute',
          status: 'failed',
          durationMs: 450,
          finishedAt: Date.now()
        }
      ]);
      setActiveTasks([]);

      expect(container.querySelector('li[data-task-id="t-settle-err"]')).toBe(li);
      expect(li).toHaveAttribute('data-row-state', 'failed');
      const row = li.querySelector('.tg-task-row') as HTMLElement;
      expect(row).toHaveAttribute('data-settled', 'failed');
      expect(row.querySelector('.tg-settle-cross-a')).toBeInTheDocument();
      expect(row.querySelector('.tg-settle-cross-b')).toBeInTheDocument();
      expect(row.querySelector('.sr-only')).toHaveTextContent('failed');

      const barTrack = row.querySelector('.tg-bar-track') as HTMLElement;
      expect(barTrack).toBeInTheDocument();
      expect(barTrack).toHaveAttribute('aria-hidden', 'true');
      expect(barTrack).not.toHaveAttribute('role');
      const barFill = row.querySelector('.tg-bar-fill') as HTMLElement;
      expect(barFill).toBeInTheDocument();
      expect(barFill.className).toContain('bg-err');
      expect(barFill.style.transform).toBe('scaleX(1)');

      // Still settling at 819ms
      vi.advanceTimersByTime(819);
      expect(row).toHaveAttribute('data-settled', 'failed');
      expect(row.querySelector('.tg-bar-track')).toBeInTheDocument();

      // Cleared cleanly at 820ms
      vi.advanceTimersByTime(1);
      expect(row).not.toHaveAttribute('data-settled');
      expect(row.querySelector('.tg-bar-track')).toBeNull();
      expect(row.querySelector('.tg-settle-cross-a')).toBeInTheDocument();
      expect(row.querySelector('.tg-settle-cross-b')).toBeInTheDocument();
    } finally {
      restoreMatchMedia();
      vi.useRealTimers();
    }
  });

  it('does not attach data-settled or mount .tg-bar-track for initial-mount or historical finished rows', () => {
    vi.useFakeTimers();
    const restoreMatchMedia = mockMatchMedia(false);

    try {
      const now = Date.now();
      const [recentRuns, setRecentRuns] = createSignal<RecentRunView[]>([
        {
          taskId: 'hist-ok',
          key: 'hist-ok',
          executor: 'builtin-demo',
          status: 'completed',
          durationMs: 90,
          finishedAt: now - 3000
        },
        {
          taskId: 'hist-err',
          key: 'hist-err',
          executor: 'builtin-demo',
          status: 'failed',
          durationMs: 110,
          finishedAt: now - 5000
        }
      ]);

      const { container } = render(() => (
        <VolunteerHero
          status="online"
          workerId="w-1"
          deviceName="Mac"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://127.0.0.1:8765"
          activeTasks={[]}
          recentRuns={recentRuns()}
          completedCount={1}
          failedCount={1}
          avgDurationMs={90}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));

      const okRow = container.querySelector('li[data-task-id="hist-ok"] .tg-task-row') as HTMLElement;
      const errRow = container.querySelector('li[data-task-id="hist-err"] .tg-task-row') as HTMLElement;

      expect(okRow).not.toHaveAttribute('data-settled');
      expect(okRow.querySelector('.tg-bar-track')).toBeNull();
      expect(okRow.querySelector('.tg-settle-check')).toBeInTheDocument();

      expect(errRow).not.toHaveAttribute('data-settled');
      expect(errRow.querySelector('.tg-bar-track')).toBeNull();
      expect(errRow.querySelector('.tg-settle-cross-a')).toBeInTheDocument();
      expect(errRow.querySelector('.tg-settle-cross-b')).toBeInTheDocument();

      // Newly arriving historical finished row (never active) also skips settle & bar
      setRecentRuns((prev) => [
        {
          taskId: 'hist-new-ok',
          key: 'hist-new-ok',
          executor: 'builtin-demo',
          status: 'completed',
          durationMs: 42,
          finishedAt: Date.now()
        },
        ...prev
      ]);
      const newHistRow = container.querySelector(
        'li[data-task-id="hist-new-ok"] .tg-task-row'
      ) as HTMLElement;
      expect(newHistRow).not.toHaveAttribute('data-settled');
      expect(newHistRow.querySelector('.tg-bar-track')).toBeNull();
    } finally {
      restoreMatchMedia();
      vi.useRealTimers();
    }
  });

  it('cancels pending settle timer on rapid slotId re-activation and cleans up cleanly on unmount', () => {
    vi.useFakeTimers();
    const restoreMatchMedia = mockMatchMedia(false);

    try {
      const reusedTask: TaskRecord = {
        ...SAMPLE_TASKS[0]!,
        id: 't-reuse',
        key: 'reusable-slot'
      };
      const startTs = Date.now();
      const [activeTasks, setActiveTasks] = createSignal<ActiveTaskView[]>([
        { task: reusedTask, progress: 0.5, startedAt: startTs }
      ]);
      const [recentRuns, setRecentRuns] = createSignal<RecentRunView[]>([]);

      const { container, unmount } = render(() => (
        <VolunteerHero
          status="busy"
          workerId="w-1"
          deviceName="Mac"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://127.0.0.1:8765"
          activeTasks={activeTasks()}
          recentRuns={recentRuns()}
          completedCount={recentRuns().length}
          failedCount={0}
          avgDurationMs={420}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));

      const li = container.querySelector('li[data-task-id="t-reuse"]') as HTMLLIElement;
      const row = li.querySelector('.tg-task-row') as HTMLElement;

      // Finish after 450ms -> enters 820ms settle window
      vi.advanceTimersByTime(450);
      setRecentRuns([
        {
          taskId: 't-reuse',
          key: 'reusable-slot',
          executor: 'webgpu-compute',
          status: 'completed',
          durationMs: 450,
          finishedAt: Date.now()
        }
      ]);
      setActiveTasks([]);
      expect(row).toHaveAttribute('data-settled', 'completed');

      // Re-activate the exact same slotId mid-settle (at 300ms)
      vi.advanceTimersByTime(300);
      setActiveTasks([{ task: reusedTask, progress: 0.2, startedAt: Date.now() }]);
      expect(container.querySelector('li[data-task-id="t-reuse"]')).toBe(li);
      expect(li).toHaveAttribute('data-row-state', 'active');
      expect(row).not.toHaveAttribute('data-settled');
      expect(within(li).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '20');

      // Advance past the original 820ms deadline -> cancelled timer must not affect active state
      vi.advanceTimersByTime(600);
      expect(li).toHaveAttribute('data-row-state', 'active');
      expect(row).not.toHaveAttribute('data-settled');
      expect(within(li).getByRole('progressbar')).toBeInTheDocument();

      // Finish a second time -> starts a fresh settle timer, then unmount mid-settle
      setRecentRuns([
        {
          taskId: 't-reuse',
          key: 'reusable-slot',
          executor: 'webgpu-compute',
          status: 'failed',
          durationMs: 600,
          finishedAt: Date.now()
        }
      ]);
      setActiveTasks([]);
      expect(row).toHaveAttribute('data-settled', 'failed');

      unmount();
      // Advancing timers after unmount must not throw or leave leaked timers
      expect(() => vi.advanceTimersByTime(2000)).not.toThrow();
      expect(vi.getTimerCount()).toBe(0);
    } finally {
      restoreMatchMedia();
      vi.useRealTimers();
    }
  });

  it('bypasses data-settled and renders static SVG icons immediately under prefers-reduced-motion: reduce', () => {
    vi.useFakeTimers();
    const restoreMatchMedia = mockMatchMedia(true);

    try {
      const okTask: TaskRecord = {
        ...SAMPLE_TASKS[0]!,
        id: 't-rm-settle-ok',
        key: 'rm-settle-ok'
      };
      const errTask: TaskRecord = {
        ...SAMPLE_TASKS[0]!,
        id: 't-rm-settle-err',
        key: 'rm-settle-err'
      };
      const startTs = Date.now();
      const [activeTasks, setActiveTasks] = createSignal<ActiveTaskView[]>([
        { task: okTask, progress: 0.3, startedAt: startTs },
        { task: errTask, progress: 0.4, startedAt: startTs }
      ]);
      const [recentRuns, setRecentRuns] = createSignal<RecentRunView[]>([]);

      const { container } = render(() => (
        <VolunteerHero
          status="busy"
          workerId="w-1"
          deviceName="Mac"
          concurrency={2}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://127.0.0.1:8765"
          activeTasks={activeTasks()}
          recentRuns={recentRuns()}
          completedCount={1}
          failedCount={1}
          avgDurationMs={50}
          errorMessage={null}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));

      const okLi = container.querySelector('li[data-task-id="t-rm-settle-ok"]') as HTMLLIElement;
      const errLi = container.querySelector('li[data-task-id="t-rm-settle-err"]') as HTMLLIElement;

      // Finish both tasks immediately (no settle delay, no data-settled)
      setRecentRuns([
        {
          taskId: 't-rm-settle-ok',
          key: 'rm-settle-ok',
          executor: 'webgpu-compute',
          status: 'completed',
          durationMs: 20,
          finishedAt: Date.now()
        },
        {
          taskId: 't-rm-settle-err',
          key: 'rm-settle-err',
          executor: 'webgpu-compute',
          status: 'failed',
          durationMs: 25,
          finishedAt: Date.now()
        }
      ]);
      setActiveTasks([]);

      const okRow = okLi.querySelector('.tg-task-row') as HTMLElement;
      expect(container.querySelector('li[data-task-id="t-rm-settle-ok"]')).toBe(okLi);
      expect(okLi).toHaveAttribute('data-row-state', 'completed');
      expect(okRow).not.toHaveAttribute('data-settled');
      expect(okRow.querySelector('.tg-bar-track')).toBeNull();
      expect(okRow.querySelector('.tg-settle-check')).toBeInTheDocument();
      expect(okRow.querySelector('.sr-only')).toHaveTextContent('completed');

      const errRow = errLi.querySelector('.tg-task-row') as HTMLElement;
      expect(container.querySelector('li[data-task-id="t-rm-settle-err"]')).toBe(errLi);
      expect(errLi).toHaveAttribute('data-row-state', 'failed');
      expect(errRow).not.toHaveAttribute('data-settled');
      expect(errRow.querySelector('.tg-bar-track')).toBeNull();
      expect(errRow.querySelector('.tg-settle-cross-a')).toBeInTheDocument();
      expect(errRow.querySelector('.tg-settle-cross-b')).toBeInTheDocument();
      expect(errRow.querySelector('.sr-only')).toHaveTextContent('failed');
    } finally {
      restoreMatchMedia();
      vi.useRealTimers();
    }
  });
});

describe('Native CLI GPU rendering (CUDA / non-WebGPU)', () => {
  const NATIVE_CUDA_CAPS: DeviceCapabilities = {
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
    npu: false,
    cpuGflops: 120,
    gpuGflops: 52000,
    tags: ['nvidia', 'cuda', 'vram-16gb']
  };

  const NATIVE_CUDA_WORKER: WorkerRecord = {
    id: 'worker-cuda-4080s',
    name: 'Desktop-4080S-CLI',
    status: 'online',
    capabilities: NATIVE_CUDA_CAPS,
    completedTasks: 42,
    failedTasks: 0,
    lastHeartbeatAt: Date.now() - 1_500,
    connectedAt: Date.now() - 120_000
  };

  it('detects and formats WebGPU, native CUDA/ROCm/Metal GPUs, and CPU-only nodes', () => {
    expect(hasNativeGpu(NATIVE_CUDA_CAPS)).toBe(true);
    expect(hasAnyGpu(NATIVE_CUDA_CAPS)).toBe(true);
    expect(getNativeGpuBackend(NATIVE_CUDA_CAPS)).toBe('CUDA');
    expect(formatGpuLabel(NATIVE_CUDA_CAPS)).toBe('NVIDIA GeForce RTX 4080 SUPER');
    expect(formatGpuLabel(NATIVE_CUDA_CAPS, { includeBackend: true })).toBe(
      'NVIDIA GeForce RTX 4080 SUPER (CUDA)'
    );

    expect(hasNativeGpu(SAMPLE_CAPS)).toBe(false);
    expect(hasAnyGpu(SAMPLE_CAPS)).toBe(true);
    expect(formatGpuLabel(SAMPLE_CAPS)).toBe('Apple M3 Max');

    expect(hasNativeGpu(MINIMAL_CAPS)).toBe(false);
    expect(hasAnyGpu(MINIMAL_CAPS)).toBe(false);
    expect(formatGpuLabel(MINIMAL_CAPS)).toBe('No GPU');
    expect(
      hasNativeGpu({ webgpu: false, gpuRenderer: 'unknown' })
    ).toBe(false);
  });

  it('renders native CUDA CLI worker GPU name and CUDA badge in FleetPanel without "No GPU"', () => {
    const cpuOnlyWorker: WorkerRecord = {
      id: 'worker-cpu-only',
      name: 'Pi-CPU-Box',
      status: 'online',
      capabilities: { ...MINIMAL_CAPS, cores: 4 },
      completedTasks: 2,
      failedTasks: 0,
      lastHeartbeatAt: Date.now() - 2_000,
      connectedAt: Date.now() - 60_000
    };

    const { container } = render(() => (
      <FleetPanel
        workers={[NATIVE_CUDA_WORKER, cpuOnlyWorker]}
        localWorkerId={null}
        connected={true}
      />
    ));

    const summary = container.querySelector('.fleet-summary') as HTMLElement;
    expect(within(summary).getByText('GPU Nodes')).toBeInTheDocument();

    const cudaRow = container.querySelector(
      'tr[data-worker-id="worker-cuda-4080s"]'
    ) as HTMLElement;
    expect(cudaRow).toBeInTheDocument();
    expect(within(cudaRow).getByText('NVIDIA GeForce RTX 4080 SUPER')).toBeInTheDocument();
    expect(within(cudaRow).getByText('CUDA')).toBeInTheDocument();
    expect(within(cudaRow).queryByText(/no gpu/i)).not.toBeInTheDocument();

    const cpuRow = container.querySelector(
      'tr[data-worker-id="worker-cpu-only"]'
    ) as HTMLElement;
    expect(cpuRow).toBeInTheDocument();
    expect(within(cpuRow).getByText('No GPU')).toBeInTheDocument();
  });

  it('places native CUDA worker on GPU tier in FleetRadar and shows CUDA details on click', () => {
    const [selectedId, setSelectedId] = createSignal<string | null>(null);
    const { container } = render(() => (
      <FleetRadar
        workers={[NATIVE_CUDA_WORKER]}
        localWorkerId={null}
        selectedWorkerId={selectedId()}
        onSelectWorker={setSelectedId}
      />
    ));

    const cudaNode = container.querySelector(
      '.tg-radar-node[data-worker-id="worker-cuda-4080s"]'
    ) as HTMLElement;
    expect(cudaNode).toBeInTheDocument();
    expect(cudaNode).toHaveAttribute('data-tier', 'webgpu');
    expect(cudaNode).toHaveAttribute('aria-label', expect.stringContaining('CUDA'));

    fireEvent.click(cudaNode);
    const pill = screen.getByTestId('radar-detail-pill');
    expect(pill).toHaveTextContent('Desktop-4080S-CLI');
    expect(pill).toHaveTextContent('CUDA');
    expect(pill).toHaveTextContent('NVIDIA GeForce RTX 4080 SUPER (CUDA)');
  });

  it('renders native CUDA GPU cleanly in HardwareGrid and VolunteerHero idle summary', () => {
    const hw = render(() => <HardwareGrid capabilities={NATIVE_CUDA_CAPS} />);
    const gpuCard = hw.container.querySelector('[data-resource="gpu"]') as HTMLElement;
    expect(gpuCard).toHaveClass('hw-capable');
    expect(within(gpuCard).getByText('CUDA')).toBeInTheDocument();
    expect(within(gpuCard).getByText('NVIDIA GeForce RTX 4080 SUPER')).toBeInTheDocument();
    expect(within(gpuCard).queryByText(/No WebGPU/i)).not.toBeInTheDocument();
    hw.unmount();

    render(() => (
      <VolunteerHero
        status="idle"
        workerId={null}
        deviceName="Desktop-4080S-CLI"
        concurrency={2}
        wakeLockEnabled={false}
        wakeLockSupported={false}
        wakeLockActive={false}
        tagsInput="nvidia, cuda, vram-16gb"
        coordinatorUrl="http://127.0.0.1:8787"
        activeTasks={[]}
        completedCount={0}
        failedCount={0}
        avgDurationMs={null}
        errorMessage={null}
        capabilities={NATIVE_CUDA_CAPS}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));

    expect(screen.getByText(/NVIDIA GeForce RTX 4080 SUPER \(CUDA\)/)).toBeInTheDocument();
    expect(screen.queryByText(/CPU Mode/i)).not.toBeInTheDocument();
  });
});

describe('TG-16 public UI/UX polish, 1-click demo CTA, auth token & accessibility', () => {
  it('renders Run Demo Job CTA in VolunteerHero when completedCount is 0 and invokes onRunDemo', () => {
    const onRunDemo = vi.fn();
    const { unmount } = render(() => (
      <VolunteerHero
        status="idle"
        workerId={null}
        deviceName="Newcomer"
        concurrency={2}
        wakeLockEnabled={false}
        wakeLockSupported={false}
        wakeLockActive={false}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        hasJobs={false}
        activeTasks={[]}
        completedCount={0}
        failedCount={0}
        avgDurationMs={null}
        errorMessage={null}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onRunDemo={onRunDemo}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));

    const statusPill = screen.getByTestId('node-status');
    expect(statusPill).toHaveAttribute('role', 'status');
    expect(statusPill).toHaveAttribute('aria-live', 'polite');

    const cta = screen.getByTestId('run-demo-cta');
    expect(cta).toHaveTextContent('Run Demo Job');
    fireEvent.click(cta);
    expect(onRunDemo).toHaveBeenCalledTimes(1);
    unmount();

    // Hidden once completedCount > 0 and hasJobs is true
    render(() => (
      <VolunteerHero
        status="idle"
        workerId={null}
        deviceName="Returning"
        concurrency={2}
        wakeLockEnabled={false}
        wakeLockSupported={false}
        wakeLockActive={false}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        hasJobs={true}
        activeTasks={[]}
        completedCount={3}
        failedCount={0}
        avgDurationMs={120}
        errorMessage={null}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onRunDemo={onRunDemo}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));
    expect(screen.queryByTestId('run-demo-cta')).not.toBeInTheDocument();
  });

  it('saves Access Token in VolunteerHero settings and attaches Bearer + SSE ?token= in gridStore', async () => {
    const onAuthTokenApply = vi.fn();
    render(() => (
      <VolunteerHero
        status="idle"
        workerId={null}
        deviceName="SecureNode"
        concurrency={2}
        wakeLockEnabled={false}
        wakeLockSupported={false}
        wakeLockActive={false}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        authToken=""
        defaultSettingsOpen={true}
        activeTasks={[]}
        completedCount={0}
        failedCount={0}
        avgDurationMs={null}
        errorMessage={null}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onAuthTokenApply={onAuthTokenApply}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));

    const tokenInput = screen.getByLabelText('Access Token') as HTMLInputElement;
    expect(tokenInput.type).toBe('password');
    fireEvent.input(tokenInput, { target: { value: '  secret-123  ' } });
    fireEvent.submit(tokenInput.closest('form')!);
    expect(onAuthTokenApply).toHaveBeenCalledWith('secret-123');

    // Verify gridStore persists to sessionStorage and forwards Bearer header + SSE ?token=
    const capturedUrls: string[] = [];
    const capturedAuthHeaders: Array<string | null> = [];
    const origEventSource = globalThis.EventSource;
    const origFetch = globalThis.fetch;

    class MockES {
      static CONNECTING = 0;
      static OPEN = 1;
      static CLOSED = 2;
      readyState = 1;
      onopen: (() => void) | null = null;
      onmessage: ((ev: MessageEvent) => void) | null = null;
      onerror: (() => void) | null = null;
      constructor(url: string) {
        capturedUrls.push(url);
      }
      addEventListener() {}
      removeEventListener() {}
      close() {
        this.readyState = 2;
      }
    }

    globalThis.EventSource = MockES as unknown as typeof EventSource;
    globalThis.fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      const headers = new Headers(init?.headers);
      capturedAuthHeaders.push(headers.get('Authorization'));
      return new Response(JSON.stringify({ workers: [], jobs: [], timestamp: Date.now() }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }) as typeof fetch;

    try {
      const store = createGridStore({
        initialCoordinatorUrl: 'http://127.0.0.1:8765'
      });
      await store.applyAuthToken('tok-abc');
      expect(window.sessionStorage.getItem('tabgrid.authToken')).toBe('tok-abc');
      expect(capturedUrls.some((u) => u.includes('/api/events?token=tok-abc'))).toBe(true);
      expect(capturedAuthHeaders.some((h) => h === 'Bearer tok-abc')).toBe(true);

      await store.applyAuthToken('');
      expect(window.sessionStorage.getItem('tabgrid.authToken')).toBeNull();
      await store.dispose();
    } finally {
      globalThis.EventSource = origEventSource;
      globalThis.fetch = origFetch;
      window.sessionStorage.removeItem('tabgrid.authToken');
    }
  });

  it('wires skip link, #main-content, roving tabIndex, aria-selected rows, aria-controls radar, and no-workers demo hint', () => {
    const app = render(() => <App />);
    const skipLink = screen.getByRole('link', { name: 'Skip to main content' });
    expect(skipLink).toHaveAttribute('href', '#main-content');
    expect(app.container.querySelector('main#main-content')).toBeInTheDocument();

    // Roving tabIndex on desktop tabs
    const deviceTab = app.container.querySelector('#tab-device') as HTMLButtonElement;
    const fleetTab = app.container.querySelector('#tab-fleet') as HTMLButtonElement;
    expect(deviceTab).toHaveAttribute('tabindex', '0');
    expect(fleetTab).toHaveAttribute('tabindex', '-1');
    fireEvent.click(fleetTab);
    expect(deviceTab).toHaveAttribute('tabindex', '-1');
    expect(fleetTab).toHaveAttribute('tabindex', '0');
    app.unmount();

    // FleetPanel aria-controls on radar toggle & aria-selected on rows
    const fleet = render(() => (
      <FleetPanel workers={REMOTE_WORKERS} localWorkerId={null} connected={true} />
    ));
    const radarBtn = screen.getByRole('button', { name: /Topology Radar/i });
    const controlsId = radarBtn.getAttribute('aria-controls');
    expect(controlsId).toBeTruthy();
    expect(fleet.container.querySelector(`#${CSS.escape(controlsId!)}`)).toBeInTheDocument();

    const row = fleet.container.querySelector('tr[data-worker-id="worker-mac-1234"]') as HTMLElement;
    expect(row).toHaveAttribute('aria-selected', 'false');
    fireEvent.click(row);
    expect(row).toHaveAttribute('aria-selected', 'true');
    fleet.unmount();

    // JobsPanel shows helpful hint when onlineWorkerCount === 0
    render(() => (
      <JobsPanel
        jobs={[]}
        onlineWorkerCount={0}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => [])}
      />
    ));
    expect(screen.getByText(/No online workers connected yet/i)).toBeInTheDocument();
  });
});
