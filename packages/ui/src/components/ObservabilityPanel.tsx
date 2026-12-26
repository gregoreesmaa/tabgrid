import { For, Show, createEffect, createMemo, createSignal } from 'solid-js';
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
import type { DiagnosticEvent } from '../utils/diagnostics';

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
  diagnostics?: DiagnosticEvent[];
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

const FALLBACK_CHART_COLOR = '#6366f1';
const RESIDUAL_CHART_COLOR = '#64748b';

const WORKER_PALETTE = [
  '#6366f1', // indigo
  '#10b981', // emerald
  '#0ea5e9', // sky
  '#d97706', // amber
  '#8b5cf6', // violet
  '#0d9488', // teal
  '#3b82f6', // blue
  '#64748b', // slate
  '#a855f7', // purple
  '#059669'  // deep emerald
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

function executionStatusBadgeClasses(status: ExecutionStatus): string {
  switch (status) {
    case 'completed':
      return 'border-ok/20 bg-ok/[0.08] text-ok';
    case 'failed':
      return 'border-err/20 bg-err/[0.08] text-err';
    case 'expired':
      return 'border-warn/20 bg-warn/[0.08] text-warn';
    default:
      return 'border-border/70 bg-subtle/60 text-muted';
  }
}

function diagnosticLevelClasses(level: DiagnosticEvent['level']): string {
  switch (level) {
    case 'error':
      return 'border-err/20 bg-err/[0.08] text-err';
    case 'warn':
      return 'border-warn/20 bg-warn/[0.08] text-warn';
    default:
      return 'border-border/70 bg-subtle/60 text-muted';
  }
}

function getSafeByWorkerEntries(bucket: TimelineBucket): Array<[string, number]> {
  const byWorker = bucket.byWorker;
  if (!byWorker || typeof byWorker !== 'object') {
    return [];
  }
  const entries: Array<[string, number]> = [];
  for (const key of Object.keys(byWorker)) {
    if (Object.hasOwn(byWorker, key)) {
      const val = byWorker[key];
      if (typeof val === 'number' && Number.isFinite(val) && val > 0) {
        entries.push([key, val]);
      }
    }
  }
  return entries;
}

export function ObservabilityPanel(props: ObservabilityPanelProps) {
  const [hoveredBucketIdx, setHoveredBucketIdx] = createSignal<number | null>(null);
  let selectRef: HTMLSelectElement | undefined;
  let lastPointerType = 'mouse';
  let suppressNextFocusIdx: number | null = null;

  const rankedDevices = createMemo<DeviceMetrics[]>(() => {
    const devices = props.metrics?.devices ?? [];
    return [...devices].sort((a, b) => {
      const aCompleted = Number.isFinite(a.completed) ? a.completed : 0;
      const bCompleted = Number.isFinite(b.completed) ? b.completed : 0;
      if (bCompleted !== aCompleted) return bCompleted - aCompleted;
      const aShare = Number.isFinite(a.shareOfWorkPct) ? a.shareOfWorkPct : 0;
      const bShare = Number.isFinite(b.shareOfWorkPct) ? b.shareOfWorkPct : 0;
      if (bShare !== aShare) return bShare - aShare;
      const aCompute = Number.isFinite(a.totalComputeMs) ? a.totalComputeMs : 0;
      const bCompute = Number.isFinite(b.totalComputeMs) ? b.totalComputeMs : 0;
      return bCompute - aCompute;
    });
  });

  createEffect(() => {
    const target = props.selectedWorkerId;
    rankedDevices();
    if (selectRef && selectRef.value !== target) {
      selectRef.value = target;
    }
  });

  const workerMeta = createMemo(() => {
    const colorMap = new Map<string, string>();
    const nameMap = new Map<string, string>();
    const devices = rankedDevices();

    devices.forEach((dev, idx) => {
      colorMap.set(dev.workerId, WORKER_PALETTE[idx % WORKER_PALETTE.length] ?? FALLBACK_CHART_COLOR);
      nameMap.set(dev.workerId, dev.workerName || dev.workerId);
    });

    // Populate recent[].workerName before falling back to truncated timeline IDs.
    let nextIdx = devices.length;
    const recent = props.metrics?.recent ?? [];
    for (const rec of recent) {
      if (!nameMap.has(rec.workerId)) {
        nameMap.set(rec.workerId, rec.workerName || rec.workerId);
      }
      if (!colorMap.has(rec.workerId)) {
        colorMap.set(rec.workerId, WORKER_PALETTE[nextIdx % WORKER_PALETTE.length] ?? FALLBACK_CHART_COLOR);
        nextIdx += 1;
      }
    }
    const timeline = props.metrics?.timeline ?? [];
    for (const bucket of timeline) {
      for (const [workerId] of getSafeByWorkerEntries(bucket)) {
        if (!colorMap.has(workerId)) {
          colorMap.set(workerId, WORKER_PALETTE[nextIdx % WORKER_PALETTE.length] ?? FALLBACK_CHART_COLOR);
          if (!nameMap.has(workerId)) {
            nameMap.set(workerId, workerId.slice(0, 12));
          }
          nextIdx += 1;
        }
      }
    }

    return { colorMap, nameMap };
  });

  const workerColor = (workerId: string): string =>
    workerMeta().colorMap.get(workerId) ?? FALLBACK_CHART_COLOR;

  const workerLabel = (workerId: string): string =>
    workerMeta().nameMap.get(workerId) ?? workerId.slice(0, 12);

  const legendWorkers = createMemo(() => {
    const seenIds = new Set<string>();
    const seenNames = new Set<string>();
    const items: Array<{ workerId: string; name: string; color: string }> = [];
    for (const dev of rankedDevices()) {
      const name = dev.workerName || dev.workerId;
      const nameKey = name.trim().toLowerCase();
      if (!seenIds.has(dev.workerId) && !seenNames.has(nameKey)) {
        seenIds.add(dev.workerId);
        seenNames.add(nameKey);
        items.push({
          workerId: dev.workerId,
          name,
          color: workerColor(dev.workerId)
        });
      }
    }
    for (const bucket of props.metrics?.timeline ?? []) {
      for (const [workerId] of getSafeByWorkerEntries(bucket)) {
        const name = workerLabel(workerId);
        const nameKey = name.trim().toLowerCase();
        if (!seenIds.has(workerId) && !seenNames.has(nameKey)) {
          seenIds.add(workerId);
          seenNames.add(nameKey);
          items.push({
            workerId,
            name,
            color: workerColor(workerId)
          });
        }
      }
    }
    return items;
  });

  const executorBreakdown = createMemo<ExecutorMetrics[]>(() => {
    const sanitizeExecutor = (entry: ExecutorMetrics): ExecutorMetrics => ({
      ...entry,
      completed: Number.isFinite(entry.completed) ? entry.completed : 0,
      failed: Number.isFinite(entry.failed) ? entry.failed : 0,
      expired: Number.isFinite(entry.expired) ? entry.expired : 0,
      avgMs: Number.isFinite(entry.avgMs) ? entry.avgMs : 0,
      p95Ms: Number.isFinite(entry.p95Ms) ? entry.p95Ms : 0,
      totalComputeMs: Number.isFinite(entry.totalComputeMs) ? entry.totalComputeMs : 0
    });
    const raw = props.metrics?.executors ?? [];
    const byKind = new Map<string, ExecutorMetrics>();
    for (const entry of raw) {
      byKind.set(entry.executor, sanitizeExecutor(entry));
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
        result.push(sanitizeExecutor(entry));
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
    return [...filtered].sort((a, b) => {
      const aFin = Number.isFinite(a.finishedAt) ? a.finishedAt : 0;
      const bFin = Number.isFinite(b.finishedAt) ? b.finishedAt : 0;
      return bFin - aFin;
    });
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
      let workerSum = 0;
      for (const [, val] of getSafeByWorkerEntries(bucket)) {
        workerSum += val;
      }
      const completedCount =
        Number.isFinite(bucket.completed) && bucket.completed > 0 ? bucket.completed : 0;
      const bucketTotal = Math.max(completedCount, workerSum);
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

      const entries = getSafeByWorkerEntries(bucket).sort(([a], [b]) =>
        a.localeCompare(b)
      );

      let currentTop = baselineY;
      const segments: Array<{
        workerId: string;
        count: number;
        y: number;
        h: number;
        color: string;
      }> = [];

      const completedCount =
        Number.isFinite(bucket.completed) && bucket.completed > 0 ? bucket.completed : 0;
      if (entries.length > 0) {
        let workerSum = 0;
        for (const [workerId, count] of entries) {
          workerSum += count;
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
        const residual = completedCount - workerSum;
        if (residual > 0) {
          const segH = (residual / yMax) * plotH;
          const segY = currentTop - segH;
          segments.push({
            workerId: 'unknown',
            count: residual,
            y: segY,
            h: segH,
            color: RESIDUAL_CHART_COLOR
          });
          currentTop = segY;
        }
      } else if (completedCount > 0) {
        const segH = (completedCount / yMax) * plotH;
        const segY = currentTop - segH;
        segments.push({
          workerId: 'unknown',
          count: completedCount,
          y: segY,
          h: segH,
          color: RESIDUAL_CHART_COLOR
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

  const diagnosticEvents = createMemo(() => {
    const list = props.diagnostics ?? [];
    return [...list].sort((a, b) => {
      const aTs = Number.isFinite(a.timestamp) ? a.timestamp : 0;
      const bTs = Number.isFinite(b.timestamp) ? b.timestamp : 0;
      return bTs - aTs;
    });
  });

  const diagnosticErrorCount = createMemo(
    () => diagnosticEvents().filter((ev) => ev.level === 'error').length
  );

  return (
    <section
      class="tg-obs min-w-0 rounded-2xl border border-border bg-surface p-5 shadow-[var(--tg-shadow-panel)] sm:p-6"
      aria-label="Cross-Device Historical Observability"
    >
      {/* Toolbar */}
      <div class="tg-obs-toolbar flex flex-col gap-3.5 lg:flex-row lg:items-center lg:justify-between">
        <div class="min-w-0">
          <h2 class="text-base font-semibold tracking-tight text-ink">
            Cross-Device Observability
          </h2>
          <p class="mt-0.5 text-xs leading-relaxed text-muted">
            Historical throughput, per-device work shares, latency percentiles, and execution audit trail.
          </p>
        </div>

        <div class="tg-obs-controls flex flex-wrap items-center gap-2">
          <div
            class="tg-obs-range-group inline-flex items-center gap-0.5 rounded-lg border border-border/80 bg-subtle/60 p-0.5"
            role="group"
            aria-label="Time range"
          >
            <For each={RANGE_OPTIONS}>
              {(opt) => {
                const active = () => props.range === opt.value;
                return (
                  <button
                    type="button"
                    class={`tg-obs-range-btn cursor-pointer rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                      active()
                        ? 'active bg-surface text-ink shadow-xs ring-1 ring-border-strong/70'
                        : 'text-muted hover:text-ink'
                    }`}
                    aria-pressed={active()}
                    onClick={() => props.onRangeChange(opt.value)}
                  >
                    {opt.label}
                  </button>
                );
              }}
            </For>
          </div>

          <select
            ref={selectRef}
            class="tg-obs-device-select min-w-[148px] max-w-full cursor-pointer rounded-lg border border-border/80 bg-surface/80 px-2.5 py-1.5 text-base sm:text-xs font-medium text-ink transition-colors hover:border-border-strong focus:border-secondary/60 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
            aria-label="Filter by device"
            value={props.selectedWorkerId}
            onChange={(e) => props.onSelectWorker(e.currentTarget.value)}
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
            class="tg-obs-refresh-btn inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-border/80 bg-surface/80 px-3 py-1.5 text-xs font-medium text-ink transition-colors hover:border-border-strong hover:bg-elevated disabled:cursor-not-allowed disabled:opacity-55"
            disabled={props.loading}
            onClick={() => props.onRefresh()}
          >
            {props.loading ? 'Refreshing...' : 'Refresh'}
          </button>
        </div>
      </div>

      {/* Error Banner */}
      <Show when={props.error}>
        <div
          class="tg-obs-error mt-4 rounded-xl border border-err/25 bg-err/[0.08] px-3.5 py-2.5 text-xs font-medium text-err"
          role="alert"
        >
          {props.error}
        </div>
      </Show>

      {/* Initial Loading State */}
      <Show when={props.loading && !props.metrics}>
        <div class="tg-obs-loading mt-5 rounded-xl border border-dashed border-border-strong/70 bg-subtle/40 px-4 py-10 text-center text-xs text-muted">
          Loading observability metrics...
        </div>
      </Show>

      {/* Empty Fallback when no metrics loaded */}
      <Show when={!props.loading && !props.metrics && !props.error}>
        <div class="tg-obs-empty mt-5 rounded-xl border border-dashed border-border-strong/70 bg-subtle/40 px-4 py-10 text-center text-xs text-muted">
          No historical observability metrics available yet.
        </div>
      </Show>

      {/* Main Content */}
      <Show when={props.metrics}>
        {(snapshot) => (
          <div class="tg-obs-body mt-5 flex flex-col gap-6">
            {/* 4-Card KPI Strip */}
            <div class="tg-obs-kpis grid grid-cols-1 gap-3.5 sm:grid-cols-2 xl:grid-cols-4">
              <div class="tg-obs-kpi rounded-xl border border-border/80 bg-elevated/40 p-4 transition-all duration-300 ease-out hover:border-border-strong/80 hover:bg-elevated/55 sm:p-5">
                <div class="text-[11px] font-medium uppercase tracking-[0.06em] text-muted">
                  Total Executions
                </div>
                <div class="mt-2 text-2xl font-semibold tracking-tight tabular-nums text-ink transition-colors duration-300 ease-out">
                  {(Number.isFinite(snapshot()?.summary?.totalExecutions)
                    ? snapshot()!.summary!.totalExecutions
                    : 0
                  ).toLocaleString()}
                </div>
                <div class="tg-obs-kpi-sub mt-1.5 text-xs tabular-nums text-dim transition-colors duration-300 ease-out">
                  {formatPercent(snapshot()?.summary?.successRate ?? 0)} success (
                  {Number.isFinite(snapshot()?.summary?.completed)
                    ? snapshot()!.summary!.completed
                    : 0}{' '}
                  ok
                  <Show
                    when={
                      Number.isFinite(snapshot()?.summary?.failed) &&
                      snapshot()!.summary!.failed > 0
                    }
                  >
                    , <span class="text-err">{snapshot()!.summary!.failed} fail</span>
                  </Show>
                  <Show
                    when={
                      Number.isFinite(snapshot()?.summary?.expired) &&
                      snapshot()!.summary!.expired > 0
                    }
                  >
                    , <span class="text-warn">{snapshot()!.summary!.expired} exp</span>
                  </Show>
                  )
                </div>
              </div>

              <div class="tg-obs-kpi rounded-xl border border-border/80 bg-elevated/40 p-4 transition-all duration-300 ease-out hover:border-border-strong/80 hover:bg-elevated/55 sm:p-5">
                <div class="text-[11px] font-medium uppercase tracking-[0.06em] text-muted">
                  Total Compute Time
                </div>
                <div class="mt-2 text-2xl font-semibold tracking-tight tabular-nums text-ink transition-colors duration-300 ease-out">
                  {formatDuration(snapshot()?.summary?.totalComputeMs ?? 0)}
                </div>
                <div class="tg-obs-kpi-sub mt-1.5 text-xs tabular-nums text-dim transition-colors duration-300 ease-out">
                  Avg {formatDuration(snapshot()?.summary?.avgMs ?? 0)} / task
                </div>
              </div>

              <div class="tg-obs-kpi rounded-xl border border-border/80 bg-elevated/40 p-4 transition-all duration-300 ease-out hover:border-border-strong/80 hover:bg-elevated/55 sm:p-5">
                <div class="text-[11px] font-medium uppercase tracking-[0.06em] text-muted">
                  Median / P95 Speed
                </div>
                <div class="mt-2 text-xl font-semibold tracking-tight tabular-nums text-ink transition-colors duration-300 ease-out">
                  {formatDuration(snapshot()?.summary?.p50Ms ?? 0)} /{' '}
                  {formatDuration(snapshot()?.summary?.p95Ms ?? 0)}
                </div>
                <div class="tg-obs-kpi-sub mt-1.5 text-xs text-dim transition-colors duration-300 ease-out">
                  P50 / P95 execution latency
                </div>
              </div>

              <div class="tg-obs-kpi rounded-xl border border-border/80 bg-elevated/40 p-4 transition-all duration-300 ease-out hover:border-border-strong/80 hover:bg-elevated/55 sm:p-5">
                <div class="text-[11px] font-medium uppercase tracking-[0.06em] text-muted">
                  Throughput
                </div>
                <div class="mt-2 text-2xl font-semibold tracking-tight tabular-nums text-ink transition-colors duration-300 ease-out">
                  {formatRate(snapshot()?.summary?.tasksPerMin ?? 0)}{' '}
                  <span class="text-sm font-normal text-muted">/min</span>
                </div>
                <div class="tg-obs-kpi-sub mt-1.5 text-xs tabular-nums text-dim transition-colors duration-300 ease-out">
                  {rankedDevices().length}{' '}
                  {rankedDevices().length === 1 ? 'device' : 'devices'} contributed
                </div>
              </div>
            </div>

            {/* Stacked Historical Timeline Chart */}
            <div class="tg-obs-section tg-obs-timeline flex flex-col gap-3.5 rounded-xl border border-border/80 bg-elevated/30 p-4 sm:p-5">
              <div class="flex flex-wrap items-center justify-between gap-2">
                <h3 class="text-sm font-medium text-ink">Execution Timeline</h3>
                <div class="tg-obs-legend flex flex-wrap items-center gap-1.5 text-xs">
                  <For each={legendWorkers()}>
                    {(item) => {
                      const isSelected = () => props.selectedWorkerId === item.workerId;
                      return (
                        <button
                          type="button"
                          class={`tg-obs-legend-item inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium transition-colors ${
                            isSelected()
                              ? 'active bg-elevated text-ink'
                              : 'border-transparent text-muted hover:bg-elevated/70 hover:text-ink'
                          }`}
                          style={isSelected() ? { 'border-color': item.color } : undefined}
                          onClick={() => toggleWorker(item.workerId)}
                        >
                          <span
                            class="inline-block size-2 rounded-[2px]"
                            style={{ background: item.color }}
                          />
                          <span>{item.name}</span>
                        </button>
                      );
                    }}
                  </For>
                  <Show when={chartLayout().hasFailed}>
                    <span class="tg-obs-legend-item inline-flex items-center gap-1.5 px-1.5 text-[11px] font-medium text-err/90">
                      <span class="inline-block size-2 rounded-full bg-err/90" />
                      Failed
                    </span>
                  </Show>
                  <Show when={chartLayout().hasExpired}>
                    <span class="tg-obs-legend-item inline-flex items-center gap-1.5 px-1.5 text-[11px] font-medium text-warn/90">
                      <span class="inline-block size-2 rotate-45 rounded-[2px] bg-warn/90" />
                      Expired
                    </span>
                  </Show>
                </div>
              </div>

              <Show
                when={(snapshot()?.timeline?.length ?? 0) > 0}
                fallback={
                  <div class="rounded-lg border border-dashed border-border-strong/60 bg-subtle/30 px-4 py-8 text-center text-xs text-muted">
                    No timeline buckets recorded in this window yet.
                  </div>
                }
              >
                <div class="relative overflow-x-auto">
                  <svg
                    class="tg-obs-chart block h-auto w-full min-w-[540px] overflow-visible"
                    viewBox={`0 0 ${CHART_WIDTH} ${CHART_HEIGHT}`}
                    role="group"
                    aria-label={`Stacked historical timeline across ${snapshot()?.timeline?.length ?? 0} buckets`}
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
                              stroke="var(--color-border-strong)"
                              stroke-opacity={tick === 0 ? '0.65' : '0.38'}
                              stroke-width="1"
                              stroke-dasharray={tick === 0 ? undefined : '2 4'}
                            />
                            <text
                              x={CHART_PAD_LEFT - 10}
                              y={y + 3.5}
                              text-anchor="end"
                              fill="var(--color-dim)"
                              font-size="10.5"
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
                                class="transition-all duration-300 ease-out"
                                x={bar.slotX}
                                y={CHART_PAD_TOP}
                                width={bar.slotW}
                                height={chartLayout().plotH}
                                fill="var(--color-ink)"
                                fill-opacity="0.04"
                                rx="4"
                              />
                            </Show>

                            <For each={bar.segments}>
                              {(seg) => (
                                <rect
                                  class="tg-obs-bar-segment transition-all duration-300 ease-out"
                                  x={bar.barX}
                                  y={seg.y}
                                  width={bar.barW}
                                  height={Math.max(1, seg.h)}
                                  fill={seg.color}
                                  rx="2"
                                  opacity={
                                    props.selectedWorkerId &&
                                    seg.workerId !== props.selectedWorkerId
                                      ? 0.2
                                      : 0.88
                                  }
                                />
                              )}
                            </For>

                            <Show when={bar.bucket.failed > 0}>
                              <circle
                                class="tg-obs-marker-failed transition-all duration-300 ease-out"
                                cx={bar.centerX}
                                cy={Math.max(CHART_PAD_TOP - 6, bar.topY - 7)}
                                r="3"
                                fill="var(--color-err)"
                                stroke="var(--color-surface)"
                                stroke-width="1.25"
                              />
                            </Show>

                            <Show when={bar.bucket.expired > 0}>
                              <rect
                                class="tg-obs-marker-expired transition-all duration-300 ease-out"
                                x={bar.centerX - 2.75 + (bar.bucket.failed > 0 ? 8 : 0)}
                                y={Math.max(CHART_PAD_TOP - 8.75, bar.topY - 9.75)}
                                width="5.5"
                                height="5.5"
                                fill="var(--color-warn)"
                                stroke="var(--color-surface)"
                                stroke-width="1.25"
                                transform={`rotate(45 ${bar.centerX + (bar.bucket.failed > 0 ? 8 : 0)} ${Math.max(CHART_PAD_TOP - 6, bar.topY - 7)})`}
                              />
                            </Show>

                            <rect
                              class="tg-obs-hit cursor-crosshair"
                              x={bar.slotX}
                              y={CHART_PAD_TOP}
                              width={bar.slotW}
                              height={chartLayout().plotH}
                              fill="transparent"
                              tabIndex={0}
                              aria-label={`${formatTimestamp(bar.bucket.bucketStart)}: ${Number.isFinite(bar.bucket.completed) ? bar.bucket.completed : 0} completed, ${Number.isFinite(bar.bucket.failed) ? bar.bucket.failed : 0} failed, ${Number.isFinite(bar.bucket.expired) ? bar.bucket.expired : 0} expired, avg ${formatDuration(bar.bucket.avgDurationMs)}`}
                              onPointerDown={() => {
                                suppressNextFocusIdx = bar.idx;
                              }}
                              onPointerCancel={() => {
                                if (suppressNextFocusIdx === bar.idx) {
                                  suppressNextFocusIdx = null;
                                }
                              }}
                              onPointerEnter={(e) => {
                                const pt = e.pointerType || '';
                                if (pt) {
                                  lastPointerType = pt;
                                }
                                if (pt === 'mouse') {
                                  setHoveredBucketIdx(bar.idx);
                                }
                              }}
                              onPointerLeave={(e) => {
                                const pt = e.pointerType || lastPointerType;
                                if (pt === 'mouse') {
                                  setHoveredBucketIdx(null);
                                }
                              }}
                              onMouseEnter={() => {
                                if (lastPointerType === 'mouse') {
                                  setHoveredBucketIdx(bar.idx);
                                }
                              }}
                              onMouseLeave={() => {
                                if (lastPointerType === 'mouse') {
                                  setHoveredBucketIdx(null);
                                }
                              }}
                              onFocus={() => {
                                if (suppressNextFocusIdx === bar.idx) {
                                  suppressNextFocusIdx = null;
                                  return;
                                }
                                suppressNextFocusIdx = null;
                                setHoveredBucketIdx(bar.idx);
                              }}
                              onBlur={() => {
                                if (suppressNextFocusIdx === bar.idx) {
                                  suppressNextFocusIdx = null;
                                }
                                setHoveredBucketIdx(null);
                              }}
                              onClick={() => {
                                if (suppressNextFocusIdx === bar.idx) {
                                  suppressNextFocusIdx = null;
                                }
                                setHoveredBucketIdx((prev) =>
                                  prev === bar.idx ? null : bar.idx
                                );
                              }}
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
                          fill="var(--color-dim)"
                          font-size="10.5"
                          font-family="var(--font-mono)"
                        >
                          {lbl.text}
                        </text>
                      )}
                    </For>
                  </svg>
                </div>

                {/* Hover Tooltip (outside overflow-x-auto so it never scrolls or clips) */}
                <Show when={hoveredBucket()}>
                  {(bucket) => (
                    <div
                      class="tg-obs-tooltip mt-1.5 flex flex-wrap items-center gap-x-3.5 gap-y-1 rounded-lg border border-border/80 bg-surface px-3.5 py-2 text-xs tabular-nums shadow-xs"
                      role="status"
                      aria-live="polite"
                    >
                      <span class="font-mono font-medium text-ink">
                        {formatTimestamp(bucket().bucketStart)} –{' '}
                        {formatTimestamp(bucket().bucketEnd)}
                      </span>
                      <span class="font-medium text-ok">
                        {Number.isFinite(bucket().completed) ? bucket().completed : 0} completed
                      </span>
                      <Show when={bucket().failed > 0}>
                        <span class="font-medium text-err">
                          {bucket().failed} failed
                        </span>
                      </Show>
                      <Show when={bucket().expired > 0}>
                        <span class="font-medium text-warn">
                          {bucket().expired} expired
                        </span>
                      </Show>
                      <span class="text-muted">
                        Avg {formatDuration(bucket().avgDurationMs)}
                      </span>
                      <For each={getSafeByWorkerEntries(bucket())}>
                        {([wId, count]) => (
                          <span class="inline-flex items-center gap-1.5 text-muted">
                            <span
                              class="inline-block size-2 rounded-[2px]"
                              style={{ background: workerColor(wId) }}
                            />
                            {workerLabel(wId)}: {count}
                          </span>
                        )}
                      </For>
                    </div>
                  )}
                </Show>
              </Show>
            </div>

            {/* Per-Device Historical Leaderboard */}
            <div class="tg-obs-section tg-obs-leaderboard flex flex-col gap-3">
              <div class="flex flex-wrap items-center justify-between gap-2">
                <h3 class="text-sm font-medium text-ink">Device Leaderboard</h3>
                <span class="text-xs text-dim">
                  Click any device row to filter the execution ledger
                </span>
              </div>

              <Show
                when={rankedDevices().length > 0}
                fallback={
                  <div class="rounded-xl border border-dashed border-border-strong/70 bg-subtle/40 px-4 py-8 text-center text-xs text-muted">
                    No devices have completed tasks in this window yet.
                  </div>
                }
              >
                <div class="overflow-x-auto rounded-xl border border-border/80 bg-elevated/25">
                  <table class="tg-obs-table w-full border-collapse text-left text-xs">
                    <thead>
                      <tr class="border-b border-border/80 bg-subtle/50 text-[10.5px] font-medium uppercase tracking-[0.06em] text-dim">
                        <th class="px-3 py-2.5">#</th>
                        <th class="px-3 py-2.5">Device</th>
                        <th class="min-w-[128px] px-3 py-2.5">Work Share</th>
                        <th class="whitespace-nowrap px-3 py-2.5">Done / Fail / Exp</th>
                        <th class="whitespace-nowrap px-3 py-2.5">Avg / P50 / P95</th>
                        <th class="whitespace-nowrap px-3 py-2.5">Compute Time</th>
                        <th class="whitespace-nowrap px-3 py-2.5">Tasks/min</th>
                        <th class="whitespace-nowrap px-3 py-2.5">Last Active</th>
                      </tr>
                    </thead>
                    <tbody class="divide-y divide-border/60">
                      <For each={rankedDevices()}>
                        {(device, idx) => {
                          const isSelected = () => props.selectedWorkerId === device.workerId;
                          const sharePct = () =>
                            Number.isFinite(device.shareOfWorkPct)
                              ? Math.max(0, Math.min(100, device.shareOfWorkPct))
                              : 0;
                          return (
                            <tr
                              class={`tg-obs-device-row cursor-pointer transition-colors ${
                                isSelected()
                                  ? 'tg-obs-row-selected bg-secondary/[0.08] ring-1 ring-inset ring-secondary/30'
                                  : 'hover:bg-elevated/60'
                              }`}
                              data-selected={isSelected() ? 'true' : undefined}
                              aria-selected={isSelected()}
                              tabIndex={0}
                              onClick={() => toggleWorker(device.workerId)}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter' || e.key === ' ') {
                                  e.preventDefault();
                                  toggleWorker(device.workerId);
                                }
                              }}
                            >
                              <td class="px-3 py-2.5 font-mono tabular-nums text-dim">
                                {idx() + 1}
                              </td>
                              <td class="px-3 py-2.5">
                                <div class="flex items-center gap-2 font-medium text-ink">
                                  <span
                                    class="size-2 shrink-0 rounded-[2px]"
                                    style={{ background: workerColor(device.workerId) }}
                                  />
                                  <span class="whitespace-nowrap">
                                    {device.workerName || device.workerId}
                                  </span>
                                </div>
                                <div class="mt-0.5 flex flex-wrap gap-x-2 font-mono text-[11px] text-dim">
                                  <span>{device.platform || 'unknown'}</span>
                                  <Show when={device.gpuRenderer}>
                                    <span>{device.gpuRenderer}</span>
                                  </Show>
                                </div>
                              </td>
                              <td class="min-w-[128px] px-3 py-2.5">
                                <div class="tg-obs-share-row flex items-center gap-2.5">
                                  <div class="tg-obs-share-bar h-1.5 flex-1 overflow-hidden rounded-full bg-subtle">
                                    <div
                                      class="tg-bar-smooth h-full rounded-full transition-all duration-300 ease-out"
                                      style={{
                                        width: `${sharePct()}%`,
                                        background: workerColor(device.workerId)
                                      }}
                                    />
                                  </div>
                                  <span class="min-w-[44px] text-right font-mono text-[11px] font-medium tabular-nums text-ink">
                                    {sharePct().toFixed(1)}%
                                  </span>
                                </div>
                              </td>
                              <td class="whitespace-nowrap px-3 py-2.5 font-mono tabular-nums text-dim">
                                <span class="font-medium text-ok">
                                  {Number.isFinite(device.completed) ? device.completed : 0}
                                </span>
                                {' / '}
                                <span
                                  class={
                                    Number.isFinite(device.failed) && device.failed > 0
                                      ? 'font-medium text-err'
                                      : 'text-dim'
                                  }
                                >
                                  {Number.isFinite(device.failed) ? device.failed : 0}
                                </span>
                                {' / '}
                                <span
                                  class={
                                    Number.isFinite(device.expired) && device.expired > 0
                                      ? 'font-medium text-warn'
                                      : 'text-dim'
                                  }
                                >
                                  {Number.isFinite(device.expired) ? device.expired : 0}
                                </span>
                              </td>
                              <td class="whitespace-nowrap px-3 py-2.5 font-mono tabular-nums text-ink">
                                {formatDuration(device.avgMs)} / {formatDuration(device.p50Ms)} /{' '}
                                {formatDuration(device.p95Ms)}
                              </td>
                              <td class="whitespace-nowrap px-3 py-2.5 font-mono tabular-nums text-ink">
                                {formatDuration(device.totalComputeMs)}
                              </td>
                              <td class="whitespace-nowrap px-3 py-2.5 font-mono tabular-nums text-ink">
                                {formatRate(device.tasksPerMin)}
                              </td>
                              <td class="whitespace-nowrap px-3 py-2.5 font-mono text-muted">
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
            <div class="tg-obs-section tg-obs-executors flex flex-col gap-3">
              <h3 class="text-sm font-medium text-ink">Executor Breakdown</h3>
              <div class="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <For each={executorBreakdown()}>
                  {(exec) => {
                    const total = () => exec.completed + exec.failed + exec.expired;
                    return (
                      <div
                        class={`tg-obs-executor-pill flex flex-col gap-1.5 rounded-xl border p-3.5 transition-all duration-300 ease-out ${
                          total() > 0
                            ? 'active border-border/80 bg-elevated/45'
                            : 'muted border-border/60 bg-elevated/20 opacity-60'
                        }`}
                      >
                        <div class="flex items-center justify-between gap-2">
                          <span class="truncate font-mono text-xs font-medium text-ink">
                            {exec.executor}
                          </span>
                          <span
                            class={`inline-flex shrink-0 items-center rounded-full border px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums ${
                              total() > 0
                                ? 'border-secondary/25 bg-secondary/[0.08] text-secondary'
                                : 'border-border/70 bg-subtle/60 text-muted'
                            }`}
                          >
                            {exec.completed}
                          </span>
                        </div>
                        <div class="font-mono text-[11px] tabular-nums text-dim">
                          Avg {total() > 0 ? formatDuration(exec.avgMs) : '-'} | P95{' '}
                          {total() > 0 ? formatDuration(exec.p95Ms) : '-'}
                        </div>
                        <Show when={exec.failed > 0 || exec.expired > 0}>
                          <div class="flex flex-wrap gap-2 font-mono text-[11px] tabular-nums">
                            <Show when={exec.failed > 0}>
                              <span class="text-err">{exec.failed} fail</span>
                            </Show>
                            <Show when={exec.expired > 0}>
                              <span class="text-warn">{exec.expired} exp</span>
                            </Show>
                          </div>
                        </Show>
                      </div>
                    );
                  }}
                </For>
              </div>
            </div>

            {/* Progressive Disclosure: Chronological Execution History Ledger */}
            <details
              open
              class="tg-obs-section tg-obs-ledger group overflow-hidden rounded-xl border border-border/80 bg-elevated/25"
            >
              <summary class="flex cursor-pointer list-none flex-wrap items-center justify-between gap-2 px-4 py-3 transition-colors hover:bg-elevated/55 [&::-webkit-details-marker]:hidden">
                <div class="flex flex-wrap items-center gap-2">
                  <svg
                    width="14"
                    height="14"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    stroke-width="2"
                    stroke-linecap="round"
                    stroke-linejoin="round"
                    aria-hidden="true"
                    class="shrink-0 text-dim transition-transform duration-150 group-open:rotate-90"
                  >
                    <polyline points="9 18 15 12 9 6" />
                  </svg>
                  <h3 class="text-sm font-medium text-ink">
                    Execution History Ledger
                  </h3>
                  <span class="inline-flex items-center rounded-full border border-border/70 bg-subtle/60 px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums text-muted">
                    {filteredRecent().length}
                  </span>
                </div>

                <Show when={props.selectedWorkerId}>
                  <span class="inline-flex items-center rounded-full border border-secondary/25 bg-secondary/[0.08] px-2.5 py-0.5 text-[11px] font-medium text-secondary">
                    Filtered: {workerLabel(props.selectedWorkerId)}
                  </span>
                </Show>
              </summary>

              <div class="border-t border-border/70">
                <Show when={props.selectedWorkerId}>
                  <div class="flex flex-wrap items-center justify-between gap-2 border-b border-border/70 bg-secondary/[0.05] px-4 py-2 text-xs">
                    <span class="text-muted">
                      Showing executions for{' '}
                      <strong class="font-medium text-ink">
                        {workerLabel(props.selectedWorkerId)}
                      </strong>
                    </span>
                    <button
                      type="button"
                      class="cursor-pointer rounded-lg border border-border/80 bg-surface px-2.5 py-1 text-[11px] font-medium text-ink transition-colors hover:border-border-strong hover:bg-elevated"
                      onClick={() => props.onSelectWorker('')}
                    >
                      Clear filter
                    </button>
                  </div>
                </Show>
                <Show
                  when={filteredRecent().length > 0}
                  fallback={
                    <div class="px-4 py-8 text-center text-xs text-muted">
                      {props.selectedWorkerId
                        ? 'No executions found for the selected device in this range.'
                        : 'No execution records logged yet.'}
                    </div>
                  }
                >
                  <div class="overflow-x-auto">
                    <table class="tg-obs-ledger-table w-full border-collapse text-left text-xs">
                      <thead>
                        <tr class="border-b border-border/80 bg-subtle/50 text-[10.5px] font-medium uppercase tracking-[0.06em] text-dim">
                          <th class="whitespace-nowrap px-4 py-2.5">Time</th>
                          <th class="px-4 py-2.5">Device</th>
                          <th class="px-4 py-2.5">Executor</th>
                          <th class="px-4 py-2.5">Task Key</th>
                          <th class="whitespace-nowrap px-4 py-2.5">Attempt</th>
                          <th class="px-4 py-2.5">Status</th>
                          <th class="whitespace-nowrap px-4 py-2.5">Duration</th>
                        </tr>
                      </thead>
                      <tbody class="divide-y divide-border/60">
                        <For each={filteredRecent()}>
                          {(rec) => (
                            <tr
                              class="tg-obs-ledger-row tg-row-enter transition-colors duration-200 ease-out hover:bg-elevated/55"
                              title={rec.error || undefined}
                            >
                              <td class="whitespace-nowrap px-4 py-2.5 font-mono tabular-nums text-dim">
                                {formatTimestamp(rec.finishedAt)}
                              </td>
                              <td class="px-4 py-2.5">
                                <div class="whitespace-nowrap font-medium text-ink">
                                  {rec.workerName || rec.workerId}
                                </div>
                                <div class="font-mono text-[11px] text-dim">
                                  {rec.platform}
                                </div>
                              </td>
                              <td class="px-4 py-2.5">
                                <span class="inline-flex items-center rounded-md border border-border/70 bg-subtle/60 px-1.5 py-0.5 font-mono text-[11px] text-muted">
                                  {rec.executor}
                                </span>
                              </td>
                              <td class="px-4 py-2.5 font-mono text-ink">
                                <div class="break-all">{rec.taskKey}</div>
                                <Show when={rec.error}>
                                  <div class="mt-0.5 max-w-[260px] truncate text-[11px] text-err">
                                    {rec.error}
                                  </div>
                                </Show>
                              </td>
                              <td class="whitespace-nowrap px-4 py-2.5 font-mono tabular-nums text-muted">
                                #{rec.attempt}
                              </td>
                              <td class="px-4 py-2.5">
                                <span
                                  class={`inline-flex items-center rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wide ${executionStatusBadgeClasses(rec.status)}`}
                                >
                                  {rec.status}
                                </span>
                              </td>
                              <td class="whitespace-nowrap px-4 py-2.5 font-mono tabular-nums text-ink">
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
            </details>
          </div>
        )}
      </Show>

      {/* Progressive Disclosure: Diagnostics & Errors */}
      <Show
        when={diagnosticEvents().length > 0}
        fallback={
          <div class="tg-obs-section tg-obs-diagnostics mt-6 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-border/80 bg-elevated/25 px-4 py-3">
            <h3 class="text-xs font-medium text-ink">Diagnostics &amp; Errors</h3>
            <span class="tg-diag-empty text-xs text-dim">
              No diagnostic events recorded.
            </span>
          </div>
        }
      >
        <details
          open
          class={`tg-obs-section tg-obs-diagnostics group mt-6 overflow-hidden rounded-xl border ${
            diagnosticErrorCount() > 0
              ? 'border-err/25 bg-err/[0.04]'
              : 'border-border/80 bg-elevated/25'
          }`}
        >
          <summary class="flex cursor-pointer list-none flex-wrap items-center justify-between gap-2 px-4 py-3 transition-colors hover:bg-elevated/50 [&::-webkit-details-marker]:hidden">
            <div class="flex flex-wrap items-center gap-2">
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="2"
                stroke-linecap="round"
                stroke-linejoin="round"
                aria-hidden="true"
                class={`shrink-0 transition-transform duration-150 group-open:rotate-90 ${
                  diagnosticErrorCount() > 0 ? 'text-err' : 'text-dim'
                }`}
              >
                <polyline points="9 18 15 12 9 6" />
              </svg>
              <h3 class="text-sm font-medium text-ink">
                Diagnostics &amp; Errors
              </h3>
              <Show when={diagnosticErrorCount() > 0}>
                <span
                  class="tg-diag-error-count inline-flex items-center gap-1.5 rounded-full border border-err/25 bg-err/[0.1] px-2 py-0.5 font-mono text-[11px] font-medium tabular-nums text-err"
                  data-testid="diagnostics-error-count"
                >
                  <span class="size-1.5 rounded-full bg-err" aria-hidden="true" />
                  {diagnosticErrorCount()}{' '}
                  {diagnosticErrorCount() === 1 ? 'error' : 'errors'}
                </span>
              </Show>
            </div>
            <span class="font-mono text-[11px] tabular-nums text-dim">
              {diagnosticEvents().length}{' '}
              {diagnosticEvents().length === 1 ? 'event' : 'events'}
            </span>
          </summary>

          <div
            class={`overflow-x-auto border-t ${
              diagnosticErrorCount() > 0 ? 'border-err/20' : 'border-border/70'
            }`}
          >
            <table class="tg-diag-table w-full border-collapse text-left text-xs">
              <thead>
                <tr class="border-b border-border/80 bg-subtle/50 text-[10.5px] font-medium uppercase tracking-[0.06em] text-dim">
                  <th class="whitespace-nowrap px-4 py-2.5">Time</th>
                  <th class="px-4 py-2.5">Source</th>
                  <th class="px-4 py-2.5">Level</th>
                  <th class="px-4 py-2.5">Category</th>
                  <th class="px-4 py-2.5">Worker</th>
                  <th class="px-4 py-2.5">Message</th>
                </tr>
              </thead>
              <tbody class="divide-y divide-border/60">
                <For each={diagnosticEvents()}>
                  {(ev) => (
                    <tr
                      class="tg-diag-row transition-colors hover:bg-surface/50"
                      title={ev.stack || undefined}
                    >
                      <td class="whitespace-nowrap px-4 py-2.5 font-mono tabular-nums text-dim">
                        {formatTimestamp(ev.timestamp)}
                      </td>
                      <td class="px-4 py-2.5">
                        <span class="inline-flex items-center rounded-md border border-border/70 bg-subtle/60 px-1.5 py-0.5 font-mono text-[11px] text-muted">
                          {ev.source}
                        </span>
                      </td>
                      <td class="px-4 py-2.5">
                        <span
                          class={`inline-flex items-center rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wide ${diagnosticLevelClasses(ev.level)}`}
                        >
                          {ev.level}
                        </span>
                      </td>
                      <td class="whitespace-nowrap px-4 py-2.5 font-mono text-ink">
                        {ev.category}
                      </td>
                      <td class="whitespace-nowrap px-4 py-2.5 font-mono tabular-nums text-muted">
                        {ev.workerId ? ev.workerId.slice(0, 12) : '-'}
                      </td>
                      <td class="max-w-[420px] break-words px-4 py-2.5 text-ink">
                        {ev.message}
                      </td>
                    </tr>
                  )}
                </For>
              </tbody>
            </table>
          </div>
        </details>
      </Show>
    </section>
  );
}
