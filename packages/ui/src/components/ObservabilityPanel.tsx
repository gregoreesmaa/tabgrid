import { For, Show, createMemo, createSignal } from 'solid-js';
import type {
  DeviceMetrics,
  ExecutionStatus,
  ExecutorKind,
  ExecutorMetrics,
  MetricsSnapshot,
  TimelineBucket
} from '@tabgrid/protocol';
import {
  formatDuration,
  formatPercent,
  formatRelativeTime,
  formatTimestamp
} from '../utils/format';

export type MetricsRange = '1h' | '24h' | '7d' | 'all';

export interface ObservabilityPanelProps {
  metrics: MetricsSnapshot | null;
  loading: boolean;
  error: string | null;
  range: MetricsRange;
  onRangeChange: (r: MetricsRange) => void;
  onRefresh: () => void;
  selectedWorkerId: string;
  onSelectWorker: (id: string) => void;
}

const RANGE_OPTIONS: Array<{ value: MetricsRange; label: string }> = [
  { value: '1h', label: '1h' },
  { value: '24h', label: '24h' },
  { value: '7d', label: '7d' },
  { value: 'all', label: 'All' }
];

const KNOWN_EXECUTORS: ExecutorKind[] = [
  'builtin-demo',
  'js-module',
  'wasm-kernel',
  'webgpu-compute'
];

const WORKER_PALETTE = [
  '#38bdf8',
  '#34d399',
  '#a78bfa',
  '#fbbf24',
  '#fb7185',
  '#2dd4bf',
  '#60a5fa',
  '#f97316',
  '#c084fc',
  '#4ade80'
];

const CHART_WIDTH = 760;
const CHART_HEIGHT = 210;
const CHART_PAD_LEFT = 42;
const CHART_PAD_RIGHT = 14;
const CHART_PAD_TOP = 18;
const CHART_PAD_BOTTOM = 28;

function formatRate(value: number): string {
  if (!Number.isFinite(value) || value <= 0) {
    return '0';
  }
  if (value < 100) {
    return value.toFixed(1);
  }
  return Math.round(value).toString();
}

function executionStatusBadge(status: ExecutionStatus): string {
  switch (status) {
    case 'completed':
      return 'badge-success';
    case 'failed':
      return 'badge-danger';
    case 'expired':
      return 'badge-warning';
    default:
      return 'badge-muted';
  }
}

export function ObservabilityPanel(props: ObservabilityPanelProps) {
  const [hoveredBucketIdx, setHoveredBucketIdx] = createSignal<number | null>(null);

  const rankedDevices = createMemo<DeviceMetrics[]>(() => {
    const devices = props.metrics?.devices ?? [];
    return [...devices].sort((a, b) => {
      if (b.completed !== a.completed) return b.completed - a.completed;
      if (b.shareOfWorkPct !== a.shareOfWorkPct) return b.shareOfWorkPct - a.shareOfWorkPct;
      return b.totalComputeMs - a.totalComputeMs;
    });
  });

  const workerMeta = createMemo(() => {
    const colorMap = new Map<string, string>();
    const nameMap = new Map<string, string>();
    const devices = rankedDevices();

    devices.forEach((dev, idx) => {
      colorMap.set(dev.workerId, WORKER_PALETTE[idx % WORKER_PALETTE.length] ?? '#38bdf8');
      nameMap.set(dev.workerId, dev.workerName || dev.workerId);
    });

    // Also include any worker IDs appearing only in timeline or recent records.
    let nextIdx = devices.length;
    const timeline = props.metrics?.timeline ?? [];
    for (const bucket of timeline) {
      for (const workerId of Object.keys(bucket.byWorker)) {
        if (!colorMap.has(workerId)) {
          colorMap.set(workerId, WORKER_PALETTE[nextIdx % WORKER_PALETTE.length] ?? '#38bdf8');
          nameMap.set(workerId, workerId.slice(0, 12));
          nextIdx += 1;
        }
      }
    }
    const recent = props.metrics?.recent ?? [];
    for (const rec of recent) {
      if (!nameMap.has(rec.workerId)) {
        nameMap.set(rec.workerId, rec.workerName || rec.workerId);
      }
      if (!colorMap.has(rec.workerId)) {
        colorMap.set(rec.workerId, WORKER_PALETTE[nextIdx % WORKER_PALETTE.length] ?? '#38bdf8');
        nextIdx += 1;
      }
    }

    return { colorMap, nameMap };
  });

  const workerColor = (workerId: string): string =>
    workerMeta().colorMap.get(workerId) ?? '#38bdf8';

  const workerLabel = (workerId: string): string =>
    workerMeta().nameMap.get(workerId) ?? workerId.slice(0, 12);

  const legendWorkers = createMemo(() => {
    const seen = new Set<string>();
    const items: Array<{ workerId: string; name: string; color: string }> = [];
    for (const dev of rankedDevices()) {
      if (!seen.has(dev.workerId)) {
        seen.add(dev.workerId);
        items.push({
          workerId: dev.workerId,
          name: dev.workerName || dev.workerId,
          color: workerColor(dev.workerId)
        });
      }
    }
    for (const bucket of props.metrics?.timeline ?? []) {
      for (const workerId of Object.keys(bucket.byWorker)) {
        if (!seen.has(workerId)) {
          seen.add(workerId);
          items.push({
            workerId,
            name: workerLabel(workerId),
            color: workerColor(workerId)
          });
        }
      }
    }
    return items;
  });

  const executorBreakdown = createMemo<ExecutorMetrics[]>(() => {
    const raw = props.metrics?.executors ?? [];
    const byKind = new Map<string, ExecutorMetrics>();
    for (const entry of raw) {
      byKind.set(entry.executor, entry);
    }

    const result: ExecutorMetrics[] = KNOWN_EXECUTORS.map((kind) => {
      return (
        byKind.get(kind) ?? {
          executor: kind,
          completed: 0,
          failed: 0,
          expired: 0,
          avgMs: 0,
          p95Ms: 0,
          totalComputeMs: 0
        }
      );
    });

    for (const entry of raw) {
      if (!KNOWN_EXECUTORS.includes(entry.executor)) {
        result.push(entry);
      }
    }
    return result;
  });

  const filteredRecent = createMemo(() => {
    const recent = props.metrics?.recent ?? [];
    const workerId = props.selectedWorkerId;
    const filtered = workerId
      ? recent.filter((rec) => rec.workerId === workerId)
      : recent;
    return [...filtered].sort((a, b) => b.finishedAt - a.finishedAt);
  });

  const chartLayout = createMemo(() => {
    const timeline = props.metrics?.timeline ?? [];
    const plotW = CHART_WIDTH - CHART_PAD_LEFT - CHART_PAD_RIGHT;
    const plotH = CHART_HEIGHT - CHART_PAD_TOP - CHART_PAD_BOTTOM;
    const baselineY = CHART_PAD_TOP + plotH;

    let maxTotal = 0;
    let hasFailed = false;
    let hasExpired = false;

    for (const bucket of timeline) {
      const workerSum = Object.values(bucket.byWorker).reduce((acc, n) => acc + Math.max(0, n), 0);
      const bucketTotal = Math.max(bucket.completed, workerSum);
      if (bucketTotal > maxTotal) maxTotal = bucketTotal;
      if (bucket.failed > 0) hasFailed = true;
      if (bucket.expired > 0) hasExpired = true;
    }

    const yMax = Math.max(1, maxTotal);
    const yTicks = [0, Math.round(yMax / 2), yMax].filter(
      (val, idx, arr) => arr.indexOf(val) === idx
    );

    const slotW = timeline.length > 0 ? plotW / timeline.length : plotW;
    const barW = Math.max(3, Math.min(36, slotW * 0.72));

    const bars = timeline.map((bucket, idx) => {
      const slotX = CHART_PAD_LEFT + idx * slotW;
      const barX = slotX + (slotW - barW) / 2;

      const entries = Object.entries(bucket.byWorker)
        .filter(([, count]) => count > 0)
        .sort(([a], [b]) => a.localeCompare(b));

      let currentTop = baselineY;
      const segments: Array<{
        workerId: string;
        count: number;
        y: number;
        h: number;
        color: string;
      }> = [];

      if (entries.length > 0) {
        for (const [workerId, count] of entries) {
          const segH = (count / yMax) * plotH;
          const segY = currentTop - segH;
          segments.push({
            workerId,
            count,
            y: segY,
            h: segH,
            color: workerColor(workerId)
          });
          currentTop = segY;
        }
      } else if (bucket.completed > 0) {
        const segH = (bucket.completed / yMax) * plotH;
        const segY = currentTop - segH;
        segments.push({
          workerId: 'unknown',
          count: bucket.completed,
          y: segY,
          h: segH,
          color: '#38bdf8'
        });
        currentTop = segY;
      }

      return {
        idx,
        bucket,
        slotX,
        slotW,
        barX,
        barW,
        centerX: slotX + slotW / 2,
        topY: currentTop,
        segments
      };
    });

    const xLabels: Array<{ x: number; text: string; anchor: 'start' | 'middle' | 'end' }> = [];
    if (timeline.length > 0) {
      const first = timeline[0];
      if (first) {
        xLabels.push({
          x: CHART_PAD_LEFT,
          text: formatTimestamp(first.bucketStart),
          anchor: 'start'
        });
      }
      if (timeline.length >= 3) {
        const midIdx = Math.floor(timeline.length / 2);
        const mid = timeline[midIdx];
        if (mid) {
          xLabels.push({
            x: CHART_PAD_LEFT + (midIdx + 0.5) * slotW,
            text: formatTimestamp(mid.bucketStart),
            anchor: 'middle'
          });
        }
      }
      if (timeline.length >= 2) {
        const last = timeline[timeline.length - 1];
        if (last) {
          xLabels.push({
            x: CHART_WIDTH - CHART_PAD_RIGHT,
            text: formatTimestamp(last.bucketEnd),
            anchor: 'end'
          });
        }
      }
    }

    return {
      plotW,
      plotH,
      baselineY,
      yMax,
      yTicks,
      bars,
      xLabels,
      hasFailed,
      hasExpired
    };
  });

  const hoveredBucket = createMemo<TimelineBucket | null>(() => {
    const idx = hoveredBucketIdx();
    const timeline = props.metrics?.timeline ?? [];
    if (idx === null || idx < 0 || idx >= timeline.length) {
      return null;
    }
    return timeline[idx] ?? null;
  });

  function toggleWorker(workerId: string) {
    props.onSelectWorker(props.selectedWorkerId === workerId ? '' : workerId);
  }

  return (
    <section class="panel tg-obs" aria-label="Cross-Device Historical Observability">
      {/* Toolbar */}
      <div
        class="panel-header tg-obs-toolbar"
        style={{
          display: 'flex',
          'flex-wrap': 'wrap',
          'align-items': 'center',
          'justify-content': 'space-between',
          gap: '12px'
        }}
      >
        <div>
          <h2 class="panel-title">Cross-Device Observability</h2>
          <p class="panel-subtitle">
            Historical throughput, per-device work shares, latency percentiles, and execution audit trail.
          </p>
        </div>

        <div
          class="tg-obs-controls"
          style={{
            display: 'flex',
            'flex-wrap': 'wrap',
            'align-items': 'center',
            gap: '8px'
          }}
        >
          <div
            class="tg-obs-range-group"
            role="group"
            aria-label="Time range"
            style={{
              display: 'inline-flex',
              background: 'var(--surface-muted)',
              border: '1px solid var(--border)',
              'border-radius': 'var(--radius-sm)',
              padding: '3px',
              gap: '2px'
            }}
          >
            <For each={RANGE_OPTIONS}>
              {(opt) => {
                const active = () => props.range === opt.value;
                return (
                  <button
                    type="button"
                    class={`btn btn-sm tg-obs-range-btn ${active() ? 'active' : ''}`}
                    aria-pressed={active()}
                    onClick={() => props.onRangeChange(opt.value)}
                    style={{
                      padding: '5px 10px',
                      border: active()
                        ? '1px solid var(--border-strong)'
                        : '1px solid transparent',
                      background: active() ? 'var(--surface-elevated)' : 'transparent',
                      color: active() ? 'var(--accent)' : 'var(--text-muted)'
                    }}
                  >
                    {opt.label}
                  </button>
                );
              }}
            </For>
          </div>

          <select
            class="select tg-obs-device-select"
            aria-label="Filter by device"
            value={props.selectedWorkerId}
            onChange={(e) => props.onSelectWorker(e.currentTarget.value)}
            style={{ width: 'auto', 'min-width': '160px' }}
          >
            <option value="">All devices</option>
            <For each={rankedDevices()}>
              {(device) => (
                <option value={device.workerId}>
                  {device.workerName || device.workerId}
                </option>
              )}
            </For>
            <Show
              when={
                props.selectedWorkerId &&
                !rankedDevices().some((d) => d.workerId === props.selectedWorkerId)
              }
            >
              <option value={props.selectedWorkerId}>
                {workerLabel(props.selectedWorkerId)}
              </option>
            </Show>
          </select>

          <button
            type="button"
            class="btn btn-sm tg-obs-refresh-btn"
            disabled={props.loading}
            onClick={() => props.onRefresh()}
          >
            {props.loading ? 'Refreshing...' : 'Refresh'}
          </button>
        </div>
      </div>

      {/* Error Banner */}
      <Show when={props.error}>
        <div class="alert alert-danger tg-obs-error" role="alert" style={{ 'margin-bottom': '16px' }}>
          {props.error}
        </div>
      </Show>

      {/* Initial Loading State */}
      <Show when={props.loading && !props.metrics}>
        <div class="empty-state tg-obs-loading">Loading observability metrics...</div>
      </Show>

      {/* Empty Fallback when no metrics loaded */}
      <Show when={!props.loading && !props.metrics && !props.error}>
        <div class="empty-state tg-obs-empty">
          No historical observability metrics available yet.
        </div>
      </Show>

      {/* Main Content */}
      <Show when={props.metrics}>
        {(snapshot) => (
          <div class="stack-lg tg-obs-body">
            {/* 4-Card KPI Strip */}
            <div
              class="tg-obs-kpis"
              style={{
                display: 'grid',
                'grid-template-columns': 'repeat(auto-fit, minmax(190px, 1fr))',
                gap: '12px'
              }}
            >
              <div class="stat-box tg-obs-kpi">
                <div class="stat-label">Total Executions</div>
                <div
                  class="stat-value"
                  style={{ 'font-variant-numeric': 'tabular-nums' }}
                >
                  {snapshot().summary.totalExecutions.toLocaleString()}
                </div>
                <div
                  class="tg-obs-kpi-sub"
                  style={{
                    'font-size': '0.76rem',
                    color: 'var(--text-muted)',
                    'margin-top': '4px',
                    'font-variant-numeric': 'tabular-nums'
                  }}
                >
                  {formatPercent(snapshot().summary.successRate)} success (
                  {snapshot().summary.completed} ok
                  <Show when={snapshot().summary.failed > 0}>
                    , {snapshot().summary.failed} fail
                  </Show>
                  <Show when={snapshot().summary.expired > 0}>
                    , {snapshot().summary.expired} exp
                  </Show>
                  )
                </div>
              </div>

              <div class="stat-box tg-obs-kpi">
                <div class="stat-label">Total Compute Time</div>
                <div
                  class="stat-value"
                  style={{ 'font-variant-numeric': 'tabular-nums' }}
                >
                  {formatDuration(snapshot().summary.totalComputeMs)}
                </div>
                <div
                  class="tg-obs-kpi-sub"
                  style={{
                    'font-size': '0.76rem',
                    color: 'var(--text-muted)',
                    'margin-top': '4px',
                    'font-variant-numeric': 'tabular-nums'
                  }}
                >
                  Avg {formatDuration(snapshot().summary.avgMs)} / task
                </div>
              </div>

              <div class="stat-box tg-obs-kpi">
                <div class="stat-label">Median / P95 Speed</div>
                <div
                  class="stat-value"
                  style={{
                    'font-variant-numeric': 'tabular-nums',
                    'font-size': '1.18rem'
                  }}
                >
                  {formatDuration(snapshot().summary.p50Ms)} /{' '}
                  {formatDuration(snapshot().summary.p95Ms)}
                </div>
                <div
                  class="tg-obs-kpi-sub"
                  style={{
                    'font-size': '0.76rem',
                    color: 'var(--text-muted)',
                    'margin-top': '4px'
                  }}
                >
                  P50 / P95 execution latency
                </div>
              </div>

              <div class="stat-box tg-obs-kpi">
                <div class="stat-label">Throughput</div>
                <div
                  class="stat-value"
                  style={{ 'font-variant-numeric': 'tabular-nums' }}
                >
                  {formatRate(snapshot().summary.tasksPerMin)}{' '}
                  <span style={{ 'font-size': '0.82rem', color: 'var(--text-muted)' }}>
                    /min
                  </span>
                </div>
                <div
                  class="tg-obs-kpi-sub"
                  style={{
                    'font-size': '0.76rem',
                    color: 'var(--text-muted)',
                    'margin-top': '4px',
                    'font-variant-numeric': 'tabular-nums'
                  }}
                >
                  {rankedDevices().length}{' '}
                  {rankedDevices().length === 1 ? 'device' : 'devices'} contributed
                </div>
              </div>
            </div>

            {/* Stacked Historical Timeline Chart */}
            <div
              class="tg-obs-section tg-obs-timeline"
              style={{
                background: 'var(--surface-muted)',
                border: '1px solid var(--border)',
                'border-radius': 'var(--radius-sm)',
                padding: '16px',
                display: 'flex',
                'flex-direction': 'column',
                gap: '12px'
              }}
            >
              <div
                style={{
                  display: 'flex',
                  'flex-wrap': 'wrap',
                  'align-items': 'center',
                  'justify-content': 'space-between',
                  gap: '8px'
                }}
              >
                <h3 style={{ margin: 0, 'font-size': '0.96rem', 'font-weight': 700 }}>
                  Execution Timeline
                </h3>
                <div
                  class="tg-obs-legend"
                  style={{
                    display: 'flex',
                    'flex-wrap': 'wrap',
                    'align-items': 'center',
                    gap: '10px',
                    'font-size': '0.76rem'
                  }}
                >
                  <For each={legendWorkers()}>
                    {(item) => {
                      const isSelected = () => props.selectedWorkerId === item.workerId;
                      return (
                        <button
                          type="button"
                          class={`tg-obs-legend-item ${isSelected() ? 'active' : ''}`}
                          onClick={() => toggleWorker(item.workerId)}
                          style={{
                            appearance: 'none',
                            border: isSelected()
                              ? `1px solid ${item.color}`
                              : '1px solid transparent',
                            background: isSelected()
                              ? 'rgba(56, 189, 248, 0.1)'
                              : 'transparent',
                            color: 'var(--text-muted)',
                            'border-radius': '999px',
                            padding: '2px 8px',
                            display: 'inline-flex',
                            'align-items': 'center',
                            gap: '5px',
                            cursor: 'pointer'
                          }}
                        >
                          <span
                            style={{
                              width: '8px',
                              height: '8px',
                              'border-radius': '2px',
                              background: item.color,
                              display: 'inline-block'
                            }}
                          />
                          <span>{item.name}</span>
                        </button>
                      );
                    }}
                  </For>
                  <Show when={chartLayout().hasFailed}>
                    <span
                      class="tg-obs-legend-item"
                      style={{
                        display: 'inline-flex',
                        'align-items': 'center',
                        gap: '5px',
                        color: 'var(--danger)'
                      }}
                    >
                      <span
                        style={{
                          width: '8px',
                          height: '8px',
                          'border-radius': '50%',
                          background: 'var(--danger)',
                          display: 'inline-block'
                        }}
                      />
                      Failed
                    </span>
                  </Show>
                  <Show when={chartLayout().hasExpired}>
                    <span
                      class="tg-obs-legend-item"
                      style={{
                        display: 'inline-flex',
                        'align-items': 'center',
                        gap: '5px',
                        color: 'var(--warning)'
                      }}
                    >
                      <span
                        style={{
                          width: '8px',
                          height: '8px',
                          'border-radius': '2px',
                          transform: 'rotate(45deg)',
                          background: 'var(--warning)',
                          display: 'inline-block'
                        }}
                      />
                      Expired
                    </span>
                  </Show>
                </div>
              </div>

              <Show
                when={snapshot().timeline.length > 0}
                fallback={
                  <div class="empty-state">
                    No timeline buckets recorded in this window yet.
                  </div>
                }
              >
                <div style={{ position: 'relative' }}>
                  <svg
                    class="tg-obs-chart"
                    viewBox={`0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`}
                    role="img"
                    aria-label={`Stacked historical timeline across ${snapshot().timeline.length} buckets`}
                    style={{
                      display: 'block',
                      width: '100%',
                      height: 'auto',
                      overflow: 'visible'
                    }}
                  >
                    {/* Y-axis gridlines & labels */}
                    <For each={chartLayout().yTicks}>
                      {(tick) => {
                        const y =
                          chartLayout().baselineY -
                          (tick / chartLayout().yMax) * chartLayout().plotH;
                        return (
                          <g>
                            <line
                              x1={CHART_PAD_LEFT}
                              y1={y}
                              x2={CHART_WIDTH - CHART_PAD_RIGHT}
                              y2={y}
                              stroke="var(--border)"
                              stroke-width="1"
                              stroke-dasharray={tick === 0 ? undefined : '3 4'}
                            />
                            <text
                              x={CHART_PAD_LEFT - 8}
                              y={y + 4}
                              text-anchor="end"
                              fill="var(--text-dim)"
                              font-size="11"
                              font-family="var(--font-mono)"
                            >
                              {tick}
                            </text>
                          </g>
                        );
                      }}
                    </For>

                    {/* Stacked bars + hover hit targets */}
                    <For each={chartLayout().bars}>
                      {(bar) => {
                        const isHovered = () => hoveredBucketIdx() === bar.idx;
                        return (
                          <g class="tg-obs-bar-group">
                            <Show when={isHovered()}>
                              <rect
                                x={bar.slotX}
                                y={CHART_PAD_TOP}
                                width={bar.slotW}
                                height={chartLayout().plotH}
                                fill="rgba(56, 189, 248, 0.08)"
                                rx="3"
                              />
                            </Show>

                            <For each={bar.segments}>
                              {(seg) => (
                                <rect
                                  class="tg-obs-bar-segment"
                                  x={bar.barX}
                                  y={seg.y}
                                  width={bar.barW}
                                  height={Math.max(1, seg.h)}
                                  fill={seg.color}
                                  rx="1.5"
                                  opacity={
                                    props.selectedWorkerId &&
                                    seg.workerId !== props.selectedWorkerId
                                      ? 0.28
                                      : 0.92
                                  }
                                />
                              )}
                            </For>

                            <Show when={bar.bucket.failed > 0}>
                              <circle
                                class="tg-obs-marker-failed"
                                cx={bar.centerX}
                                cy={Math.max(CHART_PAD_TOP - 6, bar.topY - 7)}
                                r="3.5"
                                fill="var(--danger)"
                                stroke="var(--bg)"
                                stroke-width="1"
                              />
                            </Show>

                            <Show when={bar.bucket.expired > 0}>
                              <rect
                                class="tg-obs-marker-expired"
                                x={bar.centerX - 3 + (bar.bucket.failed > 0 ? 8 : 0)}
                                y={Math.max(CHART_PAD_TOP - 9, bar.topY - 10)}
                                width="6"
                                height="6"
                                fill="var(--warning)"
                                stroke="var(--bg)"
                                stroke-width="1"
                                transform={`rotate(45 ${bar.centerX + (bar.bucket.failed > 0 ? 8 : 0)} ${Math.max(CHART_PAD_TOP - 6, bar.topY - 7)})`}
                              />
                            </Show>

                            <rect
                              class="tg-obs-hit"
                              x={bar.slotX}
                              y={CHART_PAD_TOP}
                              width={bar.slotW}
                              height={chartLayout().plotH}
                              fill="transparent"
                              tabIndex={0}
                              aria-label={`${formatTimestamp(bar.bucket.bucketStart)}: ${bar.bucket.completed} completed, ${bar.bucket.failed} failed, ${bar.bucket.expired} expired, avg ${formatDuration(bar.bucket.avgDurationMs)}`}
                              onMouseEnter={() => setHoveredBucketIdx(bar.idx)}
                              onMouseLeave={() => setHoveredBucketIdx(null)}
                              onFocus={() => setHoveredBucketIdx(bar.idx)}
                              onBlur={() => setHoveredBucketIdx(null)}
                            />
                          </g>
                        );
                      }}
                    </For>

                    {/* X-axis tick labels */}
                    <For each={chartLayout().xLabels}>
                      {(lbl) => (
                        <text
                          x={lbl.x}
                          y={CHART_HEIGHT - 6}
                          text-anchor={lbl.anchor}
                          fill="var(--text-dim)"
                          font-size="11"
                          font-family="var(--font-mono)"
                        >
                          {lbl.text}
                        </text>
                      )}
                    </For>
                  </svg>

                  {/* Hover Tooltip */}
                  <Show when={hoveredBucket()}>
                    {(bucket) => (
                      <div
                        class="tg-obs-tooltip"
                        role="status"
                        aria-live="polite"
                        style={{
                          'margin-top': '8px',
                          padding: '8px 12px',
                          'border-radius': 'var(--radius-sm)',
                          background: 'var(--surface-elevated)',
                          border: '1px solid var(--border-strong)',
                          'font-size': '0.78rem',
                          'font-variant-numeric': 'tabular-nums',
                          display: 'flex',
                          'flex-wrap': 'wrap',
                          'align-items': 'center',
                          gap: '12px'
                        }}
                      >
                        <span class="mono" style={{ 'font-weight': 700, color: 'var(--text)' }}>
                          {formatTimestamp(bucket().bucketStart)} –{' '}
                          {formatTimestamp(bucket().bucketEnd)}
                        </span>
                        <span style={{ color: 'var(--success)' }}>
                          {bucket().completed} completed
                        </span>
                        <Show when={bucket().failed > 0}>
                          <span style={{ color: 'var(--danger)' }}>
                            {bucket().failed} failed
                          </span>
                        </Show>
                        <Show when={bucket().expired > 0}>
                          <span style={{ color: 'var(--warning)' }}>
                            {bucket().expired} expired
                          </span>
                        </Show>
                        <span style={{ color: 'var(--text-muted)' }}>
                          Avg {formatDuration(bucket().avgDurationMs)}
                        </span>
                        <For
                          each={Object.entries(bucket().byWorker).filter(([, c]) => c > 0)}
                        >
                          {([wId, count]) => (
                            <span
                              style={{
                                display: 'inline-flex',
                                'align-items': 'center',
                                gap: '4px',
                                color: 'var(--text-muted)'
                              }}
                            >
                              <span
                                style={{
                                  width: '7px',
                                  height: '7px',
                                  'border-radius': '2px',
                                  background: workerColor(wId),
                                  display: 'inline-block'
                                }}
                              />
                              {workerLabel(wId)}: {count}
                            </span>
                          )}
                        </For>
                      </div>
                    )}
                  </Show>
                </div>
              </Show>
            </div>

            {/* Per-Device Historical Leaderboard */}
            <div class="tg-obs-section tg-obs-leaderboard stack-md">
              <div
                style={{
                  display: 'flex',
                  'flex-wrap': 'wrap',
                  'align-items': 'center',
                  'justify-content': 'space-between',
                  gap: '8px'
                }}
              >
                <h3 style={{ margin: 0, 'font-size': '0.96rem', 'font-weight': 700 }}>
                  Device Leaderboard
                </h3>
                <span style={{ 'font-size': '0.78rem', color: 'var(--text-muted)' }}>
                  Click any device row to filter the execution ledger
                </span>
              </div>

              <Show
                when={rankedDevices().length > 0}
                fallback={
                  <div class="empty-state">
                    No devices have completed tasks in this window yet.
                  </div>
                }
              >
                <div class="table-wrap">
                  <table class="data-table tg-obs-table">
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>Device</th>
                        <th>Work Share</th>
                        <th>Done / Fail / Exp</th>
                        <th>Avg / P50 / P95</th>
                        <th>Compute Time</th>
                        <th>Tasks/min</th>
                        <th>Last Active</th>
                      </tr>
                    </thead>
                    <tbody>
                      <For each={rankedDevices()}>
                        {(device, idx) => {
                          const isSelected = () => props.selectedWorkerId === device.workerId;
                          const sharePct = () =>
                            Math.max(0, Math.min(100, device.shareOfWorkPct));
                          return (
                            <tr
                              class={`tg-obs-device-row ${isSelected() ? 'tg-obs-row-selected local-row' : ''}`}
                              aria-selected={isSelected()}
                              tabIndex={0}
                              onClick={() => toggleWorker(device.workerId)}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter' || e.key === ' ') {
                                  e.preventDefault();
                                  toggleWorker(device.workerId);
                                }
                              }}
                              style={{ cursor: 'pointer' }}
                            >
                              <td
                                data-label="#"
                                class="mono"
                                style={{
                                  'font-variant-numeric': 'tabular-nums',
                                  color: 'var(--text-muted)'
                                }}
                              >
                                {idx() + 1}
                              </td>
                              <td data-label="Device">
                                <div
                                  style={{
                                    display: 'flex',
                                    'align-items': 'center',
                                    gap: '8px',
                                    'font-weight': 700
                                  }}
                                >
                                  <span
                                    style={{
                                      width: '9px',
                                      height: '9px',
                                      'border-radius': '3px',
                                      background: workerColor(device.workerId),
                                      'flex-shrink': 0
                                    }}
                                  />
                                  <span>{device.workerName || device.workerId}</span>
                                </div>
                                <div
                                  class="job-meta"
                                  style={{ 'margin-top': '2px', 'font-size': '0.76rem' }}
                                >
                                  <span>{device.platform || 'unknown'}</span>
                                  <Show when={device.gpuRenderer}>
                                    <span>{device.gpuRenderer}</span>
                                  </Show>
                                </div>
                              </td>
                              <td data-label="Work Share" style={{ 'min-width': '140px' }}>
                                <div
                                  class="tg-obs-share-row"
                                  style={{
                                    display: 'flex',
                                    'align-items': 'center',
                                    gap: '8px'
                                  }}
                                >
                                  <div
                                    class="progress-track tg-obs-share-bar"
                                    style={{ flex: 1, height: '7px' }}
                                  >
                                    <div
                                      class="progress-fill"
                                      style={{
                                        width: `${sharePct()}%`,
                                        background: workerColor(device.workerId)
                                      }}
                                    />
                                  </div>
                                  <span
                                    class="mono"
                                    style={{
                                      'font-size': '0.78rem',
                                      'font-variant-numeric': 'tabular-nums',
                                      'min-width': '42px',
                                      'text-align': 'right'
                                    }}
                                  >
                                    {sharePct().toFixed(1)}%
                                  </span>
                                </div>
                              </td>
                              <td
                                data-label="Done / Fail / Exp"
                                class="mono"
                                style={{ 'font-variant-numeric': 'tabular-nums', 'white-space': 'nowrap' }}
                              >
                                <span style={{ color: 'var(--success)' }}>{device.completed}</span>
                                {' / '}
                                <span
                                  style={{
                                    color: device.failed > 0 ? 'var(--danger)' : 'var(--text-dim)'
                                  }}
                                >
                                  {device.failed}
                                </span>
                                {' / '}
                                <span
                                  style={{
                                    color: device.expired > 0 ? 'var(--warning)' : 'var(--text-dim)'
                                  }}
                                >
                                  {device.expired}
                                </span>
                              </td>
                              <td
                                data-label="Avg / P50 / P95"
                                class="mono"
                                style={{ 'font-variant-numeric': 'tabular-nums', 'white-space': 'nowrap' }}
                              >
                                {formatDuration(device.avgMs)} / {formatDuration(device.p50Ms)} /{' '}
                                {formatDuration(device.p95Ms)}
                              </td>
                              <td
                                data-label="Compute Time"
                                class="mono"
                                style={{ 'font-variant-numeric': 'tabular-nums', 'white-space': 'nowrap' }}
                              >
                                {formatDuration(device.totalComputeMs)}
                              </td>
                              <td
                                data-label="Tasks/min"
                                class="mono"
                                style={{ 'font-variant-numeric': 'tabular-nums', 'white-space': 'nowrap' }}
                              >
                                {formatRate(device.tasksPerMin)}
                              </td>
                              <td
                                data-label="Last Active"
                                class="mono"
                                style={{ 'white-space': 'nowrap', color: 'var(--text-muted)' }}
                              >
                                {formatRelativeTime(device.lastActiveAt)}
                              </td>
                            </tr>
                          );
                        }}
                      </For>
                    </tbody>
                  </table>
                </div>
              </Show>
            </div>

            {/* Per-Executor Breakdown Pills */}
            <div class="tg-obs-section tg-obs-executors stack-md">
              <h3 style={{ margin: 0, 'font-size': '0.96rem', 'font-weight': 700 }}>
                Executor Breakdown
              </h3>
              <div
                style={{
                  display: 'flex',
                  'flex-wrap': 'wrap',
                  gap: '10px'
                }}
              >
                <For each={executorBreakdown()}>
                  {(exec) => {
                    const total = () => exec.completed + exec.failed + exec.expired;
                    return (
                      <div
                        class={`tg-obs-executor-pill ${total() > 0 ? 'active' : 'muted'}`}
                        style={{
                          padding: '8px 12px',
                          'border-radius': 'var(--radius-sm)',
                          background: 'var(--surface-muted)',
                          border:
                            total() > 0
                              ? '1px solid var(--border-strong)'
                              : '1px solid var(--border)',
                          display: 'flex',
                          'flex-direction': 'column',
                          gap: '2px',
                          'min-width': '160px',
                          opacity: total() > 0 ? 1 : 0.65
                        }}
                      >
                        <div
                          style={{
                            display: 'flex',
                            'align-items': 'center',
                            'justify-content': 'space-between',
                            gap: '8px'
                          }}
                        >
                          <span class="mono" style={{ 'font-size': '0.82rem', 'font-weight': 700 }}>
                            {exec.executor}
                          </span>
                          <span
                            class={`badge ${total() > 0 ? 'badge-accent' : 'badge-muted'}`}
                            style={{ 'font-variant-numeric': 'tabular-nums' }}
                          >
                            {exec.completed}
                          </span>
                        </div>
                        <div
                          class="mono"
                          style={{
                            'font-size': '0.73rem',
                            'font-variant-numeric': 'tabular-nums',
                            color: 'var(--text-muted)'
                          }}
                        >
                          Avg {total() > 0 ? formatDuration(exec.avgMs) : '-'} | P95{' '}
                          {total() > 0 ? formatDuration(exec.p95Ms) : '-'}
                        </div>
                        <Show when={exec.failed > 0 || exec.expired > 0}>
                          <div
                            class="mono"
                            style={{
                              'font-size': '0.71rem',
                              'font-variant-numeric': 'tabular-nums',
                              color: 'var(--text-dim)'
                            }}
                          >
                            <Show when={exec.failed > 0}>
                              <span style={{ color: 'var(--danger)' }}>
                                {exec.failed} fail
                              </span>{' '}
                            </Show>
                            <Show when={exec.expired > 0}>
                              <span style={{ color: 'var(--warning)' }}>
                                {exec.expired} exp
                              </span>
                            </Show>
                          </div>
                        </Show>
                      </div>
                    );
                  }}
                </For>
              </div>
            </div>

            {/* Chronological Execution History Ledger */}
            <div class="tg-obs-section tg-obs-ledger stack-md">
              <div
                style={{
                  display: 'flex',
                  'flex-wrap': 'wrap',
                  'align-items': 'center',
                  'justify-content': 'space-between',
                  gap: '8px'
                }}
              >
                <h3 style={{ margin: 0, 'font-size': '0.96rem', 'font-weight': 700 }}>
                  Execution History Ledger
                </h3>
                <Show when={props.selectedWorkerId}>
                  <div style={{ display: 'flex', 'align-items': 'center', gap: '8px' }}>
                    <span class="badge badge-accent">
                      Filtered: {workerLabel(props.selectedWorkerId)}
                    </span>
                    <button
                      type="button"
                      class="btn btn-sm"
                      onClick={() => props.onSelectWorker('')}
                    >
                      Clear filter
                    </button>
                  </div>
                </Show>
              </div>

              <Show
                when={filteredRecent().length > 0}
                fallback={
                  <div class="empty-state">
                    {props.selectedWorkerId
                      ? 'No executions found for the selected device in this range.'
                      : 'No execution records logged yet.'}
                  </div>
                }
              >
                <div class="table-wrap">
                  <table class="data-table tg-obs-ledger-table">
                    <thead>
                      <tr>
                        <th>Time</th>
                        <th>Device</th>
                        <th>Executor</th>
                        <th>Task Key</th>
                        <th>Attempt</th>
                        <th>Status</th>
                        <th>Duration</th>
                      </tr>
                    </thead>
                    <tbody>
                      <For each={filteredRecent()}>
                        {(rec) => (
                          <tr class="tg-obs-ledger-row" title={rec.error || undefined}>
                            <td
                              data-label="Time"
                              class="mono"
                              style={{ 'white-space': 'nowrap', 'font-variant-numeric': 'tabular-nums' }}
                            >
                              {formatTimestamp(rec.finishedAt)}
                            </td>
                            <td data-label="Device">
                              <div style={{ 'font-weight': 600 }}>
                                {rec.workerName || rec.workerId}
                              </div>
                              <div style={{ 'font-size': '0.74rem', color: 'var(--text-dim)' }}>
                                {rec.platform}
                              </div>
                            </td>
                            <td data-label="Executor">
                              <span class="badge badge-muted mono">{rec.executor}</span>
                            </td>
                            <td data-label="Task Key" class="mono">
                              <div>{rec.taskKey}</div>
                              <Show when={rec.error}>
                                <div
                                  style={{
                                    'font-size': '0.72rem',
                                    color: 'var(--danger)',
                                    'max-width': '260px',
                                    overflow: 'hidden',
                                    'text-overflow': 'ellipsis',
                                    'white-space': 'nowrap'
                                  }}
                                >
                                  {rec.error}
                                </div>
                              </Show>
                            </td>
                            <td
                              data-label="Attempt"
                              class="mono"
                              style={{ 'font-variant-numeric': 'tabular-nums', color: 'var(--text-muted)' }}
                            >
                              #{rec.attempt}
                            </td>
                            <td data-label="Status">
                              <span class={`badge ${executionStatusBadge(rec.status)}`}>
                                {rec.status}
                              </span>
                            </td>
                            <td
                              data-label="Duration"
                              class="mono"
                              style={{
                                'font-variant-numeric': 'tabular-nums',
                                'white-space': 'nowrap'
                              }}
                            >
                              {formatDuration(rec.durationMs)}
                            </td>
                          </tr>
                        )}
                      </For>
                    </tbody>
                  </table>
                </div>
              </Show>
            </div>
          </div>
        )}
      </Show>
    </section>
  );
}
