// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, within } from '@solidjs/testing-library';
import { createSignal } from 'solid-js';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { MetricsSnapshot } from '@tabgrid/protocol';
import { MandelbrotMosaic } from '../src/components/MandelbrotMosaic';
import {
  ObservabilityPanel,
  type MetricsRange
} from '../src/components/ObservabilityPanel';
import { ThroughputSparkline } from '../src/components/ThroughputSparkline';

afterEach(() => {
  cleanup();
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

const SAMPLE_METRICS: MetricsSnapshot = {
  generatedAt: Date.now(),
  since: Date.now() - 3_600_000,
  until: Date.now(),
  summary: {
    totalExecutions: 20,
    completed: 18,
    failed: 1,
    expired: 1,
    successRate: 0.9,
    totalComputeMs: 5400,
    avgMs: 300,
    p50Ms: 240,
    p95Ms: 620,
    tasksPerMin: 12.5
  },
  devices: [
    {
      workerId: 'w-mac',
      workerName: 'MacBook-Pro',
      platform: 'macos',
      gpuRenderer: 'Apple M3 Max',
      completed: 12,
      failed: 0,
      expired: 0,
      successRate: 1,
      totalComputeMs: 2800,
      avgMs: 233,
      p50Ms: 210,
      p95Ms: 410,
      minMs: 120,
      maxMs: 480,
      tasksPerMin: 8.2,
      shareOfWorkPct: 66.7,
      firstSeenAt: Date.now() - 3_000_000,
      lastActiveAt: Date.now() - 5_000
    },
    {
      workerId: 'w-win',
      workerName: 'Desktop-4080S',
      platform: 'windows',
      gpuRenderer: 'NVIDIA RTX 4080 SUPER',
      completed: 6,
      failed: 1,
      expired: 1,
      successRate: 0.75,
      totalComputeMs: 2600,
      avgMs: 433,
      p50Ms: 390,
      p95Ms: 680,
      minMs: 250,
      maxMs: 700,
      tasksPerMin: 4.3,
      shareOfWorkPct: 33.3,
      firstSeenAt: Date.now() - 2_000_000,
      lastActiveAt: Date.now() - 15_000
    }
  ],
  executors: [
    {
      executor: 'builtin-demo',
      completed: 14,
      failed: 1,
      expired: 0,
      avgMs: 260,
      p95Ms: 520,
      totalComputeMs: 3640
    },
    {
      executor: 'webgpu-compute',
      completed: 4,
      failed: 0,
      expired: 1,
      avgMs: 440,
      p95Ms: 680,
      totalComputeMs: 1760
    }
  ],
  timeline: [
    {
      bucketStart: Date.now() - 120_000,
      bucketEnd: Date.now() - 60_000,
      completed: 8,
      failed: 0,
      expired: 0,
      avgDurationMs: 260,
      totalComputeMs: 2080,
      byWorker: { 'w-mac': 5, 'w-win': 3 }
    },
    {
      bucketStart: Date.now() - 60_000,
      bucketEnd: Date.now(),
      completed: 10,
      failed: 1,
      expired: 1,
      avgDurationMs: 332,
      totalComputeMs: 3320,
      byWorker: { 'w-mac': 7, 'w-win': 3 }
    }
  ],
  recent: [
    {
      id: 2,
      taskId: 't-2',
      jobId: 'j-1',
      taskKey: 'mandelbrot-1x0',
      executor: 'builtin-demo',
      workerId: 'w-mac',
      workerName: 'MacBook-Pro',
      platform: 'macos',
      gpuRenderer: 'Apple M3 Max',
      status: 'completed',
      attempt: 1,
      startedAt: Date.now() - 6_000,
      finishedAt: Date.now() - 5_750,
      durationMs: 250
    },
    {
      id: 1,
      taskId: 't-1',
      jobId: 'j-1',
      taskKey: 'matmul-0',
      executor: 'webgpu-compute',
      workerId: 'w-win',
      workerName: 'Desktop-4080S',
      platform: 'windows',
      gpuRenderer: 'NVIDIA RTX 4080 SUPER',
      status: 'failed',
      attempt: 2,
      startedAt: Date.now() - 12_000,
      finishedAt: Date.now() - 11_500,
      durationMs: 500,
      error: 'GPU buffer timeout'
    }
  ]
};

describe('ThroughputSparkline', () => {
  it('shows graceful flat-line empty state with fewer than 2 samples', () => {
    render(() => <ThroughputSparkline samples={[]} label="Cluster Speed" />);
    expect(screen.getByText('Cluster Speed')).toBeInTheDocument();
    expect(screen.getByText('Waiting for telemetry')).toBeInTheDocument();
    expect(screen.getByRole('img', { name: /waiting for samples/i })).toBeInTheDocument();
  });

  it('renders SVG trend path and latest tabular readout for multiple samples', () => {
    const now = Date.now();
    const { container } = render(() => (
      <ThroughputSparkline
        height={64}
        label="Live Rate"
        samples={[
          { timestamp: now - 20_000, tasksPerMin: 4, avgMs: 250, activeLanes: 1 },
          { timestamp: now - 10_000, tasksPerMin: 9.5, avgMs: 180, activeLanes: 2 },
          { timestamp: now, tasksPerMin: 14, avgMs: 150, activeLanes: 3 }
        ]}
      />
    ));

    expect(screen.getByText('Live Rate')).toBeInTheDocument();
    expect(screen.getByRole('img', { name: /latest 14\.0 tasks per minute/i })).toBeInTheDocument();
    expect(container.querySelector('.tg-sparkline-line')).toBeInTheDocument();
    expect(container.querySelector('.tg-sparkline-area')).toBeInTheDocument();
    expect(screen.getByText(/Avg 150 ms \| 3 lanes/i)).toBeInTheDocument();
  });
});

describe('MandelbrotMosaic', () => {
  it('handles null getContext("2d") safely in jsdom and tracks tile badge', () => {
    const tile0 = encodeRgbaBase64(4, 4, 56, 189, 248);
    const tile1 = encodeRgbaBase64(4, 4, 52, 211, 153);

    render(() => (
      <MandelbrotMosaic
        tilesX={2}
        tilesY={2}
        tiles={[
          { tileX: 0, tileY: 0, width: 4, height: 4, previewRgbaBase64: tile0 },
          { tileX: 1, tileY: 0, width: 4, height: 4, previewRgbaBase64: tile1 },
          // Duplicate coordinate should not double-count.
          { tileX: 0, tileY: 0, width: 4, height: 4, previewRgbaBase64: tile0 }
        ]}
      />
    ));

    expect(screen.getByText('2 / 4 tiles rendered')).toBeInTheDocument();
    expect(screen.getByRole('img', { name: /2 of 4 tiles rendered/i })).toBeInTheDocument();
  });

  it('draws decoded ImageData tiles when 2D canvas context is provided', () => {
    const putImageData = vi.fn();
    const fillRect = vi.fn();
    const strokeRect = vi.fn();
    const save = vi.fn();
    const restore = vi.fn();
    const setLineDash = vi.fn();
    const createImageData = vi.fn((w: number, h: number) => ({
      width: w,
      height: h,
      data: new Uint8ClampedArray(w * h * 4)
    }));

    const origGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = vi.fn(() => ({
      putImageData,
      fillRect,
      strokeRect,
      save,
      restore,
      setLineDash,
      createImageData,
      fillStyle: '',
      strokeStyle: '',
      lineWidth: 1
    })) as unknown as typeof HTMLCanvasElement.prototype.getContext;

    try {
      render(() => (
        <MandelbrotMosaic
          tilesX={2}
          tilesY={1}
          tiles={[
            {
              tileX: 0,
              tileY: 0,
              width: 4,
              height: 4,
              previewRgbaBase64: encodeRgbaBase64(4, 4, 10, 20, 30)
            },
            {
              tileX: 1,
              tileY: 0,
              width: 4,
              height: 4,
              previewRgbaBase64: '!!!invalid-base64!!!'
            }
          ]}
        />
      ));
      expect(putImageData).toHaveBeenCalledTimes(1);
      expect(screen.getByText('1 / 2 tiles rendered')).toBeInTheDocument();
    } finally {
      HTMLCanvasElement.prototype.getContext = origGetContext;
    }
  });
});

describe('ObservabilityPanel', () => {
  it('renders KPIs, stacked timeline with tooltip, leaderboard, executors, and filters ledger', () => {
    const [range, setRange] = createSignal<MetricsRange>('1h');
    const [selectedWorkerId, setSelectedWorkerId] = createSignal('');
    const onRefresh = vi.fn();

    const { container } = render(() => (
      <ObservabilityPanel
        metrics={SAMPLE_METRICS}
        loading={false}
        error={null}
        range={range()}
        onRangeChange={setRange}
        onRefresh={onRefresh}
        selectedWorkerId={selectedWorkerId()}
        onSelectWorker={setSelectedWorkerId}
      />
    ));

    // KPI strip
    expect(screen.getByText('20')).toBeInTheDocument();
    expect(screen.getByText(/90% success/i)).toBeInTheDocument();
    expect(screen.getByText('5.40 s')).toBeInTheDocument();
    expect(screen.getByText(/240 ms \/ 620 ms/i)).toBeInTheDocument();
    expect(screen.getByText(/12\.5/)).toBeInTheDocument();

    // Time range pills & refresh
    fireEvent.click(screen.getByRole('button', { name: '24h' }));
    expect(range()).toBe('24h');
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
    expect(onRefresh).toHaveBeenCalledTimes(1);

    // Stacked SVG chart & hover tooltip
    const hitTargets = container.querySelectorAll('.tg-obs-hit');
    expect(hitTargets.length).toBe(2);
    expect(container.querySelectorAll('.tg-obs-marker-failed').length).toBe(1);
    expect(container.querySelectorAll('.tg-obs-marker-expired').length).toBe(1);
    fireEvent.mouseEnter(hitTargets[1]!);
    expect(screen.getByRole('status')).toHaveTextContent(/10 completed/i);
    expect(screen.getByRole('status')).toHaveTextContent(/332 ms/i);

    // Executor pills (all 4 canonical executors shown)
    const executorSection = container.querySelector('.tg-obs-executors') as HTMLElement;
    expect(within(executorSection).getByText('builtin-demo')).toBeInTheDocument();
    expect(within(executorSection).getByText('js-module')).toBeInTheDocument();
    expect(within(executorSection).getByText('wasm-kernel')).toBeInTheDocument();
    expect(within(executorSection).getByText('webgpu-compute')).toBeInTheDocument();

    // Ledger initially shows both executions
    const ledger = container.querySelector('.tg-obs-ledger-table') as HTMLElement;
    expect(within(ledger).getByText('mandelbrot-1x0')).toBeInTheDocument();
    expect(within(ledger).getByText('matmul-0')).toBeInTheDocument();
    expect(within(ledger).getByText('GPU buffer timeout')).toBeInTheDocument();

    // Clicking a device row in leaderboard filters the execution ledger
    const leaderboard = container.querySelector('.tg-obs-leaderboard') as HTMLElement;
    fireEvent.click(within(leaderboard).getByText('MacBook-Pro'));
    expect(selectedWorkerId()).toBe('w-mac');
    expect(within(ledger).getByText('mandelbrot-1x0')).toBeInTheDocument();
    expect(within(ledger).queryByText('matmul-0')).not.toBeInTheDocument();

    // Clear filter restores all records
    fireEvent.click(screen.getByRole('button', { name: 'Clear filter' }));
    expect(selectedWorkerId()).toBe('');
    expect(within(ledger).getByText('matmul-0')).toBeInTheDocument();
  });

  it('shows error alert cleanly when error prop is provided', () => {
    render(() => (
      <ObservabilityPanel
        metrics={null}
        loading={false}
        error="Coordinator unreachable"
        range="1h"
        onRangeChange={vi.fn()}
        onRefresh={vi.fn()}
        selectedWorkerId=""
        onSelectWorker={vi.fn()}
      />
    ));

    expect(screen.getByRole('alert')).toHaveTextContent('Coordinator unreachable');
  });

  it('guards null byWorker and non-finite shareOfWorkPct, prefers recent workerName, uses role=group and data-selected, and supports tap tooltip', () => {
    const { container } = render(() => (
      <ObservabilityPanel
        metrics={{
          generatedAt: Date.now(),
          summary: {
            totalExecutions: 3,
            completed: 3,
            failed: 0,
            expired: 0,
            successRate: 1,
            totalComputeMs: 300,
            avgMs: 100,
            p50Ms: 100,
            p95Ms: 100,
            tasksPerMin: 3
          },
          devices: [
            {
              workerId: 'w-nan',
              workerName: 'Device NaN',
              platform: 'linux',
              gpuRenderer: 'unknown',
              completed: 2,
              failed: 0,
              expired: 0,
              successRate: 1,
              totalComputeMs: 200,
              avgMs: 100,
              p50Ms: 100,
              p95Ms: 100,
              minMs: 100,
              maxMs: 100,
              tasksPerMin: 2,
              shareOfWorkPct: Number.NaN,
              firstSeenAt: Date.now() - 10_000,
              lastActiveAt: Date.now()
            }
          ],
          executors: [],
          timeline: [
            {
              bucketStart: Date.now() - 120_000,
              bucketEnd: Date.now() - 60_000,
              completed: 1,
              failed: 0,
              expired: 0,
              avgDurationMs: 100,
              totalComputeMs: 100,
              byWorker: null as unknown as Record<string, number>
            },
            {
              bucketStart: Date.now() - 60_000,
              bucketEnd: Date.now(),
              completed: 2,
              failed: 0,
              expired: 0,
              avgDurationMs: 100,
              totalComputeMs: 200,
              byWorker: { 'w-ghost-123456789': 2 }
            }
          ],
          recent: [
            {
              id: 1,
              taskId: 't-1',
              jobId: 'j-1',
              taskKey: 'ghost-task',
              executor: 'builtin-demo',
              workerId: 'w-ghost-123456789',
              workerName: 'Ghost Friendly Name',
              platform: 'macos',
              gpuRenderer: 'unknown',
              status: 'completed',
              attempt: 1,
              startedAt: Date.now() - 200,
              finishedAt: Date.now() - 100,
              durationMs: 100
            }
          ]
        }}
        loading={false}
        error={null}
        range="24h"
        onRangeChange={vi.fn()}
        onRefresh={vi.fn()}
        selectedWorkerId="w-nan"
        onSelectWorker={vi.fn()}
      />
    ));

    // Interactive chart uses role="group" (not role="img").
    const svg = container.querySelector('.tg-obs-chart') as SVGElement;
    expect(svg).toHaveAttribute('role', 'group');

    // Leaderboard row uses data-selected and aria-selected, and guards NaN shareOfWorkPct.
    const row = container.querySelector('.tg-obs-device-row') as HTMLTableRowElement;
    expect(row).toHaveAttribute('data-selected', 'true');
    expect(row).toHaveAttribute('aria-selected', 'true');
    expect(row.textContent).toContain('0.0%');

    // Legend prefers recent[].workerName over truncated timeline worker ID.
    expect(container.querySelector('.tg-obs-legend')?.textContent).toContain(
      'Ghost Friendly Name'
    );

    // Tap (click) toggles tooltip on timeline hit target.
    const hitTargets = container.querySelectorAll('.tg-obs-hit');
    fireEvent.click(hitTargets[1]!);
    expect(screen.getByRole('status')).toHaveTextContent(/Ghost Friendly Name: 2/);
    fireEvent.click(hitTargets[1]!);
    expect(container.querySelector('.tg-obs-tooltip')).toBeNull();
  });

  it('guards partial summary/timeline, non-finite bucket.completed, and touch pointerenter on bars', () => {
    const { container } = render(() => (
      <ObservabilityPanel
        metrics={{
          generatedAt: Date.now(),
          summary: {} as MetricsSnapshot['summary'],
          devices: [],
          executors: [],
          timeline: [
            {
              bucketStart: Date.now() - 60_000,
              bucketEnd: Date.now(),
              completed: Number.NaN,
              failed: 0,
              expired: 0,
              avgDurationMs: 0,
              totalComputeMs: 0,
              byWorker: {}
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

    const hit = container.querySelector('.tg-obs-hit') as SVGRectElement;
    expect(hit).toBeInTheDocument();
    // Touch pointerenter must NOT open the tooltip before click.
    const touchEnter = new Event('pointerenter', { bubbles: true });
    Object.defineProperty(touchEnter, 'pointerType', { value: 'touch' });
    hit.dispatchEvent(touchEnter);
    expect(container.querySelector('.tg-obs-tooltip')).toBeNull();
    // Compatibility mouseEnter after touch must also be ignored.
    fireEvent.mouseEnter(hit);
    expect(container.querySelector('.tg-obs-tooltip')).toBeNull();
    // Tap click opens cleanly with guarded finite count (0, not NaN), second click closes cleanly.
    fireEvent.click(hit);
    expect(container.querySelector('.tg-obs-tooltip')).toHaveTextContent('0 completed');
    fireEvent.click(hit);
    expect(container.querySelector('.tg-obs-tooltip')).toBeNull();
    // Non-finite completed must not crash or render NaN rect heights.
    expect(container.querySelectorAll('.tg-obs-bar-segment')).toHaveLength(0);
  });

  it('prevents pointerdown->focus->click double-toggle, keeps keyboard focus tooltip, renders residual unknown segment, and guards NaN fields', () => {
    const now = Date.now();
    const { container } = render(() => (
      <ObservabilityPanel
        metrics={{
          generatedAt: now,
          summary: {
            totalExecutions: Number.NaN,
            completed: Number.NaN,
            failed: Number.NaN,
            expired: Number.NaN,
            successRate: Number.NaN,
            totalComputeMs: Number.NaN,
            avgMs: Number.NaN,
            p50Ms: Number.NaN,
            p95Ms: Number.NaN,
            tasksPerMin: Number.NaN
          },
          devices: [
            {
              workerId: 'w-nan',
              workerName: 'NaN Node',
              platform: 'linux',
              gpuRenderer: 'unknown',
              completed: Number.NaN,
              failed: Number.NaN,
              expired: Number.NaN,
              successRate: Number.NaN,
              totalComputeMs: Number.NaN,
              avgMs: Number.NaN,
              p50Ms: Number.NaN,
              p95Ms: Number.NaN,
              minMs: Number.NaN,
              maxMs: Number.NaN,
              tasksPerMin: Number.NaN,
              shareOfWorkPct: Number.NaN,
              firstSeenAt: now - 10_000,
              lastActiveAt: now
            },
            {
              workerId: 'w-ok',
              workerName: 'OK Node',
              platform: 'macos',
              gpuRenderer: 'Apple M3',
              completed: 5,
              failed: 1,
              expired: 0,
              successRate: 0.83,
              totalComputeMs: 500,
              avgMs: 100,
              p50Ms: 100,
              p95Ms: 150,
              minMs: 80,
              maxMs: 160,
              tasksPerMin: 5,
              shareOfWorkPct: 100,
              firstSeenAt: now - 10_000,
              lastActiveAt: now
            }
          ],
          executors: [
            {
              executor: 'builtin-demo',
              completed: Number.NaN,
              failed: Number.NaN,
              expired: Number.NaN,
              avgMs: Number.NaN,
              p95Ms: Number.NaN,
              totalComputeMs: Number.NaN
            }
          ],
          timeline: [
            {
              bucketStart: now - 60_000,
              bucketEnd: now,
              completed: 10,
              failed: Number.NaN,
              expired: Number.NaN,
              avgDurationMs: 100,
              totalComputeMs: 1000,
              byWorker: { 'w-ok': 6 }
            }
          ],
          recent: [
            {
              id: 1,
              taskId: 't-nan',
              jobId: 'j-1',
              taskKey: 'nan-task',
              executor: 'builtin-demo',
              workerId: 'w-nan',
              workerName: 'NaN Node',
              platform: 'linux',
              gpuRenderer: 'unknown',
              status: 'completed',
              attempt: 1,
              startedAt: now - 1000,
              finishedAt: Number.NaN,
              durationMs: 100
            },
            {
              id: 2,
              taskId: 't-ok',
              jobId: 'j-1',
              taskKey: 'ok-task',
              executor: 'builtin-demo',
              workerId: 'w-ok',
              workerName: 'OK Node',
              platform: 'macos',
              gpuRenderer: 'Apple M3',
              status: 'completed',
              attempt: 1,
              startedAt: now - 500,
              finishedAt: now - 200,
              durationMs: 100
            }
          ]
        }}
        diagnostics={[
          {
            id: 'd-nan',
            timestamp: Number.NaN,
            source: 'ui',
            level: 'warn',
            category: 'test',
            message: 'NaN timestamp event'
          },
          {
            id: 'd-ok',
            timestamp: now - 100,
            source: 'ui',
            level: 'error',
            category: 'test',
            message: 'Valid timestamp event'
          }
        ]}
        loading={false}
        error={null}
        range="24h"
        onRangeChange={vi.fn()}
        onRefresh={vi.fn()}
        selectedWorkerId=""
        onSelectWorker={vi.fn()}
      />
    ));

    // Residual unknown segment added when completed (10) > workerSum (6).
    const segments = container.querySelectorAll('.tg-obs-bar-segment');
    expect(segments).toHaveLength(2);

    // Zero NaN text rendered anywhere in KPI strip, aria-label, leaderboard, or executors.
    const hit = container.querySelector('.tg-obs-hit') as SVGRectElement;
    expect(hit.getAttribute('aria-label')).toContain('10 completed, 0 failed, 0 expired');
    expect(hit.getAttribute('aria-label')).not.toContain('NaN');
    expect(container.querySelector('.tg-obs-kpis')?.textContent).not.toContain('NaN');
    expect(container.querySelector('.tg-obs-executors')?.textContent).not.toContain('NaN');

    // Device leaderboard ranks finite completed (5) ahead of NaN (0) without NaN output.
    const deviceRows = container.querySelectorAll('.tg-obs-device-row');
    expect(deviceRows[0]?.textContent).toContain('OK Node');
    expect(deviceRows[1]?.textContent).toContain('NaN Node');
    expect(deviceRows[1]?.textContent).toContain('0 / 0 / 0');

    // Recent ledger & diagnostics sort finite timestamps ahead of NaN.
    const ledgerRows = container.querySelectorAll('.tg-obs-ledger-row');
    expect(ledgerRows[0]?.textContent).toContain('ok-task');
    const diagRows = container.querySelectorAll('.tg-diag-row');
    expect(diagRows[0]?.textContent).toContain('Valid timestamp event');

    // Simulated pointer click #1 (pointerdown -> focus -> click) opens tooltip without double-toggle!
    hit.dispatchEvent(new Event('pointerdown', { bubbles: true }));
    fireEvent.focus(hit);
    fireEvent.click(hit);
    expect(container.querySelector('.tg-obs-tooltip')).toHaveTextContent('10 completed');

    // Simulated pointer click #2 closes tooltip cleanly.
    hit.dispatchEvent(new Event('pointerdown', { bubbles: true }));
    fireEvent.click(hit);
    expect(container.querySelector('.tg-obs-tooltip')).toBeNull();

    // Pure keyboard focus (no pointerdown) still opens tooltip, blur closes it.
    fireEvent.focus(hit);
    expect(container.querySelector('.tg-obs-tooltip')).toHaveTextContent('10 completed');
    fireEvent.blur(hit);
    expect(container.querySelector('.tg-obs-tooltip')).toBeNull();
  });
});
