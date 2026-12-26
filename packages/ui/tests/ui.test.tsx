// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@solidjs/testing-library';
import { createSignal } from 'solid-js';
import { afterEach, describe, expect, it, vi } from 'vitest';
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
import { TerminalJoinCard } from '../src/components/TerminalJoinCard';
import { ToastHost, type ToastItem } from '../src/components/ToastHost';
import {
  VolunteerHero,
  type NodeLifecycleState
} from '../src/components/VolunteerHero';

const originalFetch = globalThis.fetch;

afterEach(() => {
  cleanup();
  globalThis.fetch = originalFetch;
  window.localStorage.clear();
  delete document.documentElement.dataset.theme;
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

    fireEvent.click(screen.getByRole('button', { name: /Resume Tasks/i }));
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

  it('toggles collapsible Connection Settings, applies coordinator URL, and shows device summary + ThroughputSparkline', () => {
    const onCoordinatorUrlApply = vi.fn();
    const onDeviceNameChange = vi.fn();
    const now = Date.now();

    render(() => (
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

    // Device summary strip & error banner & live sparkline
    expect(screen.getByText(/macOS · WebGPU FP16 · 14 cores · 28\.0 GiB free · WebNN NPU/i)).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent('Sample coordinator blip');
    expect(screen.getByRole('img', { name: /latest 11\.5 tasks per minute/i })).toBeInTheDocument();

    // Collapsible settings starts closed
    const toggle = screen.getByRole('button', { name: /Connection Settings/i });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByPlaceholderText(/e\.g\. M3-Air/i)).not.toBeInTheDocument();

    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute('aria-expanded', 'true');

    const nameInput = screen.getByPlaceholderText(/e\.g\. M3-Air/i);
    fireEvent.input(nameInput, { target: { value: 'Studio-Box' } });
    expect(onDeviceNameChange).toHaveBeenCalledWith('Studio-Box');

    const urlInput = screen.getByPlaceholderText('http://127.0.0.1:8765');
    fireEvent.input(urlInput, { target: { value: 'http://192.168.1.25:8765' } });
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }));
    expect(onCoordinatorUrlApply).toHaveBeenCalledWith('http://192.168.1.25:8765');
  });

  it('sets data-node-state and .tg-hero-panel--active when active and shows idle contribution pitch', () => {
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
      screen.getByText(/Ready to contribute 14 cores, WebGPU FP16, WebNN NPU, and 32 GiB RAM to the grid/i)
    ).toBeInTheDocument();

    setStatus('online');
    expect(hero).toHaveAttribute('data-node-state', 'online');
    expect(hero).toHaveClass('tg-hero-panel--active');
    expect(screen.queryByText(/Ready to contribute/i)).not.toBeInTheDocument();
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
    expect(screen.getByText('SSE Live')).toBeInTheDocument();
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
      screen.getByRole('img', { name: /0 devices connected, standing by/i })
    ).toBeInTheDocument();
    expect(screen.getByText(/Radar standing by/i)).toBeInTheDocument();
    expect(screen.queryByTestId('radar-detail-pill')).not.toBeInTheDocument();
  });

  it('renders WebGPU, NPU, CPU, and offline nodes and supports click + Enter selection', () => {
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
    const offNode = container.querySelector('.tg-radar-node[data-worker-id="w-off"]') as HTMLElement;

    expect(gpuNode).toHaveAttribute('data-tier', 'webgpu');
    expect(npuNode).toHaveAttribute('data-tier', 'npu');
    expect(cpuNode).toHaveAttribute('data-tier', 'cpu');
    expect(offNode).toHaveAttribute('data-tier', 'offline');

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

    fireEvent.click(screen.getByRole('button', { name: 'Hide Results' }));
    expect(screen.queryByText(/deadbeef/i)).not.toBeInTheDocument();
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

  it('closes when Escape is pressed', () => {
    const onClose = vi.fn();
    render(() => (
      <EnqueueModal open={true} onClose={onClose} onSubmit={vi.fn(async () => {})} />
    ));

    fireEvent.keyDown(window, { key: 'Escape' });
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

  it('renders nothing when toasts list is empty', () => {
    render(() => <ToastHost toasts={[]} onDismiss={vi.fn()} />);
    expect(screen.queryByRole('region', { name: 'Notifications' })).not.toBeInTheDocument();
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
    expect(screen.getByRole('region', { name: /Join via Terminal/i })).toBeInTheDocument();

    fireEvent.click(tabs[1]!);
    expect(tabs[1]).toHaveAttribute('aria-selected', 'true');
    expect(screen.getByRole('heading', { name: /Connected Fleet/i })).toBeInTheDocument();
    expect(screen.getByRole('region', { name: /Join via Terminal/i })).toBeInTheDocument();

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
    expect(code).toHaveTextContent('curl -fsSL https://grid.example.com:8765/join.sh | sh');

    fireEvent.click(psBtn);
    expect(psBtn).toHaveAttribute('aria-pressed', 'true');
    expect(posixBtn).toHaveAttribute('aria-pressed', 'false');
    expect(code).toHaveTextContent('irm https://grid.example.com:8765/join.ps1 | iex');

    fireEvent.click(nodeBtn);
    expect(nodeBtn).toHaveAttribute('aria-pressed', 'true');
    expect(psBtn).toHaveAttribute('aria-pressed', 'false');
    expect(code).toHaveTextContent(
      'curl -fsSL https://grid.example.com:8765/join.mjs -o tabgrid-join.mjs && node tabgrid-join.mjs'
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
    const expectedCmd = 'irm http://192.168.1.40:8765/join.ps1 | iex';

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
      expect(onCopied).toHaveBeenCalledWith('curl -fsSL http://10.0.0.5:8765/join.sh | sh');
      expect(screen.getByRole('button', { name: 'Copied!' })).toBeInTheDocument();
    });
  });

  it('falls back to window.location.origin when coordinatorUrl is empty', () => {
    render(() => <TerminalJoinCard coordinatorUrl="" />);
    expect(screen.getByTestId('terminal-join-command')).toHaveTextContent(
      `curl -fsSL ${window.location.origin.replace(/\/+$/, '')}/join.sh | sh`
    );
  });
});
