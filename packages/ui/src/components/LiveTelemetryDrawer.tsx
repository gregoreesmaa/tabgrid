import { For, Show, createEffect, createMemo, createSignal, onCleanup } from 'solid-js';
import type {
  LiveWorkerVitals,
  TaskGoalTelemetry,
  TaskLiveLogsResponse,
  WorkerLiveTelemetrySnapshot,
  WorkerLogEntry
} from '@tabgrid/protocol';
import type { MlMetricPoint } from '../state/gridStore';
import { formatDuration, formatPercent, formatTimestamp } from '../utils/format';
import {
  MetricSparkline,
  buildLossSparklineSeries,
  type MetricSparklineSeries
} from './MetricSparkline';

export type LiveInspectTarget =
  | { kind: 'worker'; workerId: string; workerName?: string }
  | { kind: 'task'; taskId: string; taskKey?: string; jobName?: string; jobId?: string };

export interface LiveTelemetryDrawerProps {
  target: LiveInspectTarget | null;
  coordinatorUrl?: string;
  authToken?: string;
  mlMetricsHistory?: MlMetricPoint[];
  onClose: () => void;
}

const STORAGE_KEY_AUTH_TOKEN = 'tabgrid.authToken';
const AUTO_REFRESH_INTERVAL_MS = 3_000;

function readAuthToken(explicitToken?: string): string {
  const trimmed = explicitToken?.trim() ?? '';
  if (trimmed.length > 0) {
    return trimmed;
  }
  try {
    return typeof window !== 'undefined'
      ? (window.sessionStorage.getItem(STORAGE_KEY_AUTH_TOKEN) ?? '').trim()
      : '';
  } catch {
    return '';
  }
}

function buildRequestHeaders(explicitToken?: string): HeadersInit | undefined {
  const token = readAuthToken(explicitToken);
  return token ? { Authorization: `Bearer ${token}` } : undefined;
}

function normalizeBaseUrl(raw?: string): string {
  return (raw ?? '').trim().replace(/\/+$/, '');
}

function isTaskLiveLogsResponse(
  value: WorkerLiveTelemetrySnapshot | TaskLiveLogsResponse
): value is TaskLiveLogsResponse {
  return 'taskId' in value && 'status' in value;
}

function formatGpuVitalsSummary(vitals: LiveWorkerVitals): string | null {
  const gpu = vitals.gpu;
  if (!gpu) {
    return null;
  }
  const parts: string[] = [gpu.name || gpu.backend];
  if (gpu.gpuUtilPct !== undefined) {
    parts.push(`${Math.round(gpu.gpuUtilPct)}% util`);
  }
  if (gpu.vramUsedMb !== undefined && gpu.vramTotalMb !== undefined) {
    parts.push(`${Math.round(gpu.vramUsedMb)}/${Math.round(gpu.vramTotalMb)} MiB VRAM`);
  } else if (gpu.unifiedMemoryMb !== undefined) {
    const gib = gpu.unifiedMemoryMb / 1024;
    const label = Number.isInteger(gib) ? `${gib} GiB` : `${gib.toFixed(1)} GiB`;
    parts.push(`${label} unified`);
  }
  if (gpu.memoryPressure) {
    parts.push(`pressure: ${gpu.memoryPressure}`);
  }
  return parts.join(' \u00b7 ');
}

function formatChildProcessSummary(vitals: LiveWorkerVitals): string | null {
  const cp = vitals.childProcess;
  if (!cp) {
    return null;
  }
  const parts: string[] = [];
  if (cp.command) {
    parts.push(cp.command);
  }
  if (cp.pid !== undefined) {
    parts.push(`PID ${cp.pid}`);
  }
  if (cp.rssMb !== undefined) {
    parts.push(`${cp.rssMb} MiB RSS`);
  }
  if (cp.cpuPct !== undefined) {
    parts.push(`${cp.cpuPct}% CPU`);
  }
  return parts.length > 0 ? parts.join(' \u00b7 ') : null;
}

function streamBadgeClass(stream: WorkerLogEntry['stream'], level: WorkerLogEntry['level']): string {
  if (level === 'error' || stream === 'stderr') {
    return 'border-err/25 bg-err/[0.08] text-err';
  }
  if (level === 'warn') {
    return 'border-warn/25 bg-warn/[0.08] text-warn';
  }
  if (stream === 'progress' || stream === 'goal') {
    return 'border-secondary/25 bg-secondary/[0.08] text-secondary';
  }
  return 'border-border bg-elevated text-muted';
}

export function LiveTelemetryDrawer(props: LiveTelemetryDrawerProps) {
  const [loading, setLoading] = createSignal(false);
  const [error, setError] = createSignal<string | null>(null);
  const [data, setData] = createSignal<WorkerLiveTelemetrySnapshot | TaskLiveLogsResponse | null>(
    null
  );
  const [liveHistory, setLiveHistory] = createSignal<MlMetricPoint[]>([]);
  const [autoRefresh, setAutoRefresh] = createSignal(false);

  let activeController: AbortController | null = null;
  let refreshTimer: ReturnType<typeof setTimeout> | null = null;
  let requestSeq = 0;
  let disposed = false;

  function abortInFlight() {
    requestSeq += 1;
    if (activeController) {
      activeController.abort();
      activeController = null;
    }
  }

  function stopAutoRefreshTimer() {
    if (refreshTimer !== null) {
      clearTimeout(refreshTimer);
      refreshTimer = null;
    }
  }

  function scheduleAutoRefresh() {
    stopAutoRefreshTimer();
    if (disposed || !autoRefresh() || !props.target) {
      return;
    }
    refreshTimer = setTimeout(() => {
      refreshTimer = null;
      const current = props.target;
      if (disposed || !autoRefresh() || !current) {
        return;
      }
      if (activeController !== null) {
        scheduleAutoRefresh();
        return;
      }
      void fetchLiveSnapshot(current);
    }, AUTO_REFRESH_INTERVAL_MS);
  }

  async function fetchLiveSnapshot(target: LiveInspectTarget): Promise<void> {
    stopAutoRefreshTimer();
    abortInFlight();
    const controller = new AbortController();
    activeController = controller;
    const seq = ++requestSeq;
    const base = normalizeBaseUrl(props.coordinatorUrl);
    const url =
      target.kind === 'worker'
        ? `${base}/api/workers/${encodeURIComponent(target.workerId)}/telemetry/live`
        : `${base}/api/tasks/${encodeURIComponent(target.taskId)}/logs/live`;

    setLoading(true);
    setError(null);
    try {
      const res = await fetch(url, {
        method: 'GET',
        headers: buildRequestHeaders(props.authToken),
        signal: controller.signal
      });
      if (seq !== requestSeq || controller.signal.aborted) {
        return;
      }
      if (!res.ok) {
        let message = `HTTP ${res.status}`;
        try {
          const body = (await res.json()) as { error?: unknown };
          if (typeof body?.error === 'string' && body.error.trim().length > 0) {
            message = body.error.trim();
          }
        } catch {
          // Use status fallback.
        }
        throw new Error(message);
      }
      const parsed = (await res.json()) as
        | WorkerLiveTelemetrySnapshot
        | TaskLiveLogsResponse;
      if (seq !== requestSeq || controller.signal.aborted) {
        return;
      }
      setData(parsed);
      const rawMetrics = parsed.metrics ?? parsed.goal?.metrics;
      if (rawMetrics) {
        const loss =
          typeof rawMetrics.loss === 'number' && Number.isFinite(rawMetrics.loss)
            ? rawMetrics.loss
            : typeof rawMetrics.trainLoss === 'number' && Number.isFinite(rawMetrics.trainLoss)
              ? rawMetrics.trainLoss
              : undefined;
        const valLoss =
          typeof rawMetrics.valLoss === 'number' && Number.isFinite(rawMetrics.valLoss)
            ? rawMetrics.valLoss
            : undefined;
        const acc =
          typeof rawMetrics.acc === 'number' && Number.isFinite(rawMetrics.acc)
            ? rawMetrics.acc
            : typeof rawMetrics.valAcc === 'number' && Number.isFinite(rawMetrics.valAcc)
              ? rawMetrics.valAcc
              : undefined;
        if (loss !== undefined || valLoss !== undefined || acc !== undefined) {
          const stepRaw =
            typeof rawMetrics.step === 'number' && Number.isFinite(rawMetrics.step)
              ? Math.floor(rawMetrics.step)
              : typeof rawMetrics.round === 'number' && Number.isFinite(rawMetrics.round)
                ? Math.floor(rawMetrics.round)
                : undefined;
          const pt: MlMetricPoint = {
            ...(stepRaw !== undefined ? { step: stepRaw } : {}),
            ...(loss !== undefined ? { loss } : {}),
            ...(valLoss !== undefined ? { valLoss } : {}),
            ...(acc !== undefined ? { acc } : {}),
            ts: parsed.sampledAt || Date.now()
          };
          setLiveHistory((prev) => {
            const last = prev[prev.length - 1];
            if (
              last &&
              last.step === pt.step &&
              last.loss === pt.loss &&
              last.valLoss === pt.valLoss &&
              last.acc === pt.acc
            ) {
              return prev;
            }
            const next = [...prev, pt];
            return next.length > 120 ? next.slice(next.length - 120) : next;
          });
        }
      }
    } catch (err) {
      if (
        seq !== requestSeq ||
        controller.signal.aborted ||
        (err instanceof DOMException && err.name === 'AbortError')
      ) {
        return;
      }
      setError(err instanceof Error ? err.message : 'Failed to fetch live telemetry');
    } finally {
      if (seq === requestSeq) {
        setLoading(false);
        if (activeController === controller) {
          activeController = null;
        }
        if (!disposed && autoRefresh() && props.target) {
          scheduleAutoRefresh();
        }
      }
    }
  }

  createEffect(() => {
    const target = props.target;
    stopAutoRefreshTimer();
    abortInFlight();
    if (!target) {
      setData(null);
      setLiveHistory([]);
      setError(null);
      setLoading(false);
      setAutoRefresh(false);
      return;
    }
    setData(null);
    setLiveHistory([]);
    setError(null);
    void fetchLiveSnapshot(target);
  });

  createEffect(() => {
    const target = props.target;
    const enabled = autoRefresh();
    stopAutoRefreshTimer();
    if (!target || !enabled || disposed) {
      return;
    }
    if (activeController === null) {
      scheduleAutoRefresh();
    }
  });

  createEffect(() => {
    if (!props.target || typeof window === 'undefined') {
      return;
    }
    const handleWindowKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !e.defaultPrevented) {
        e.preventDefault();
        props.onClose();
      }
    };
    window.addEventListener('keydown', handleWindowKeyDown);
    onCleanup(() => {
      window.removeEventListener('keydown', handleWindowKeyDown);
    });
  });

  onCleanup(() => {
    disposed = true;
    stopAutoRefreshTimer();
    abortInFlight();
  });

  const vitals = (): LiveWorkerVitals | undefined => data()?.vitals;
  const goal = (): TaskGoalTelemetry | undefined => data()?.goal;
  const metrics = (): Record<string, number> | undefined => {
    const current = data();
    return current?.metrics ?? current?.goal?.metrics;
  };
  const logs = (): WorkerLogEntry[] => data()?.logs ?? [];
  const stdoutTail = (): string => data()?.stdoutTail ?? '';
  const stderrTail = (): string => data()?.stderrTail ?? '';

  const combinedMetricsHistory = createMemo<MlMetricPoint[]>(() => {
    const seeded = props.mlMetricsHistory ?? [];
    const polled = liveHistory();
    if (seeded.length === 0 && polled.length === 0) {
      return [];
    }
    const byKey = new Map<string, MlMetricPoint>();
    for (const pt of seeded) {
      const key = pt.step != null ? `s:${pt.step}` : `t:${pt.ts}`;
      byKey.set(key, pt);
    }
    for (const pt of polled) {
      const key = pt.step != null ? `s:${pt.step}` : `t:${pt.ts}`;
      byKey.set(key, pt);
    }
    const merged = Array.from(byKey.values());
    merged.sort((a, b) => {
      if (a.step != null && b.step != null && a.step !== b.step) {
        return a.step - b.step;
      }
      return a.ts - b.ts;
    });
    return merged.length > 120 ? merged.slice(merged.length - 120) : merged;
  });

  const sparklineSeries = createMemo<MetricSparklineSeries[]>(() =>
    buildLossSparklineSeries(combinedMetricsHistory())
  );

  const latestMetricStep = createMemo(() => {
    const pts = combinedMetricsHistory();
    for (let i = pts.length - 1; i >= 0; i -= 1) {
      if (pts[i]!.step !== undefined) {
        return pts[i]!.step;
      }
    }
    return undefined;
  });

  return (
    <Show when={props.target}>
      {(target) => {
        const targetLabel = () => {
          const t = target();
          return t.kind === 'worker' ? t.workerName || t.workerId : t.taskKey || t.taskId;
        };
        return (
        <section
          class="flex flex-col gap-3 rounded-xl border border-indigo-500/30 bg-elevated/75 p-4 shadow-sm"
          role="region"
          aria-label={
            target().kind === 'worker'
              ? `Live Telemetry for ${targetLabel()}`
              : `Live Logs for ${targetLabel()}`
          }
          data-testid="live-telemetry-drawer"
          onKeyDown={(e) => {
            if (e.key === 'Escape') {
              e.stopPropagation();
              props.onClose();
            }
          }}
        >
          <div class="flex flex-wrap items-center justify-between gap-2 border-b border-border/70 pb-2.5">
            <div class="min-w-0">
              <div class="flex flex-wrap items-center gap-2">
                <h3 class="text-xs font-semibold uppercase tracking-[0.06em] text-ink">
                  {target().kind === 'worker' ? 'Live Worker Telemetry' : 'Live Task Logs'}
                </h3>
                <span class="truncate font-mono text-xs text-muted">
                  {targetLabel()}
                </span>
                <Show when={data()}>
                  {(snapshot) => {
                    const isLive = () => {
                      const snap = snapshot();
                      return isTaskLiveLogsResponse(snap) ? snap.live : true;
                    };
                    return (
                      <span
                        class={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                          isLive()
                            ? 'border-emerald-500/25 bg-emerald-500/[0.08] text-emerald-300 light:text-emerald-700'
                            : 'border-border bg-subtle text-muted'
                        }`}
                      >
                        <span
                          class={`h-1.5 w-1.5 rounded-full ${
                            isLive() ? 'bg-emerald-400' : 'bg-dim'
                          }`}
                        />
                        {isLive() ? 'Live' : 'Completed'}
                      </span>
                    );
                  }}
                </Show>
              </div>
              <Show when={data()?.sampledAt}>
                {(ts) => (
                  <div class="mt-0.5 font-mono text-[10.5px] text-dim tabular-nums">
                    Sampled at {formatTimestamp(ts())}
                  </div>
                )}
              </Show>
            </div>

            <div class="flex flex-wrap items-center gap-2">
              <label class="inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-muted select-none">
                <input
                  type="checkbox"
                  class="h-3.5 w-3.5 cursor-pointer accent-indigo-500"
                  checked={autoRefresh()}
                  data-testid="live-inspector-auto-refresh"
                  onChange={(e) => setAutoRefresh(e.currentTarget.checked)}
                />
                Auto-refresh (3s)
              </label>

              <button
                type="button"
                class="cursor-pointer rounded-lg border border-border bg-surface px-2.5 py-1 text-[11px] font-medium text-ink transition-colors hover:border-border-strong hover:bg-elevated disabled:cursor-not-allowed disabled:opacity-50"
                disabled={loading()}
                data-testid="live-inspector-refresh"
                onClick={() => void fetchLiveSnapshot(target())}
              >
                {loading() ? 'Refreshing...' : 'Refresh'}
              </button>

              <button
                type="button"
                class="cursor-pointer rounded-lg border border-border bg-surface px-2.5 py-1 text-[11px] font-medium text-muted transition-colors hover:border-border-strong hover:text-ink"
                data-testid="live-inspector-close"
                onClick={() => props.onClose()}
              >
                Close
              </button>
            </div>
          </div>

          <Show when={error()}>
            {(errMsg) => (
              <div
                class="rounded-lg border border-err/25 bg-err/[0.08] px-3 py-2 text-xs text-err"
                role="alert"
                data-testid="live-inspector-error"
              >
                {errMsg()}
              </div>
            )}
          </Show>

          <Show when={loading() && !data() && !error()}>
            <div class="flex items-center gap-2 py-2 text-xs text-muted">
              <span class="h-3.5 w-3.5 animate-spin rounded-full border-2 border-border-strong border-t-indigo-400" />
              Pulling live telemetry and logs from worker...
            </div>
          </Show>

          <Show when={vitals()}>
            {(v) => {
              const gpuSummary = () => formatGpuVitalsSummary(v());
              const childSummary = () => formatChildProcessSummary(v());
              return (
                <div
                  class="grid grid-cols-2 gap-2 rounded-lg border border-border/80 bg-surface/70 p-2.5 text-[11px] tabular-nums sm:grid-cols-4"
                  data-testid="live-inspector-vitals"
                >
                  <div>
                    <div class="text-[10px] uppercase tracking-wider text-dim">Lanes / CPU</div>
                    <div class="mt-0.5 font-mono font-medium text-ink">
                      {v().activeLanes}/{v().maxLanes} lanes
                      {v().cpuLoadPct !== undefined ? ` \u00b7 ${Math.round(v().cpuLoadPct!)}%` : ''}
                    </div>
                  </div>
                  <div>
                    <div class="text-[10px] uppercase tracking-wider text-dim">Memory</div>
                    <div class="mt-0.5 font-mono font-medium text-ink">
                      {v().heapUsedMb !== undefined ? `${Math.round(v().heapUsedMb!)} MB heap` : '-'}
                      {v().rssMb !== undefined ? ` \u00b7 ${Math.round(v().rssMb!)} MB RSS` : ''}
                    </div>
                  </div>
                  <div>
                    <div class="text-[10px] uppercase tracking-wider text-dim">GPU</div>
                    <div class="mt-0.5 font-mono font-medium text-ink">
                      {gpuSummary() || 'No live GPU data'}
                    </div>
                  </div>
                  <div>
                    <div class="text-[10px] uppercase tracking-wider text-dim">
                      {childSummary() ? 'Child Process' : 'Network / Battery'}
                    </div>
                    <div class="mt-0.5 font-mono font-medium text-ink">
                      {childSummary() ||
                        [
                          v().networkRttMs !== undefined
                            ? `RTT ${Math.round(v().networkRttMs!)} ms`
                            : null,
                          v().batteryLevel !== undefined
                            ? `${Math.round(v().batteryLevel! * 100)}%${v().batteryCharging ? '+' : ''}`
                            : null
                        ]
                          .filter(Boolean)
                          .join(' \u00b7 ') ||
                        '-'}
                    </div>
                  </div>
                </div>
              );
            }}
          </Show>

          <Show when={goal() || (metrics() && Object.keys(metrics()!).length > 0)}>
            <div
              class="flex flex-wrap items-center gap-2 rounded-lg border border-border/80 bg-surface/60 px-3 py-2 text-[11px] font-mono tabular-nums"
              data-testid="live-inspector-goal"
            >
              <Show when={goal()}>
                {(g) => (
                  <>
                    <span class="rounded border border-indigo-500/25 bg-indigo-500/[0.08] px-1.5 py-0.5 font-semibold text-indigo-300 light:text-indigo-700">
                      {formatPercent(g().progress)}
                    </span>
                    <Show when={g().stage}>
                      <span class="text-ink">{g().stage}</span>
                    </Show>
                    <Show when={g().unitsDone !== undefined && g().unitsTotal !== undefined}>
                      <span class="text-muted">
                        {g().unitsDone}/{g().unitsTotal}
                        {g().unitLabel ? ` ${g().unitLabel}` : ''}
                      </span>
                    </Show>
                    <Show when={g().etaMs !== undefined}>
                      <span class="text-dim">ETA {formatDuration(g().etaMs)}</span>
                    </Show>
                    <Show when={g().message}>
                      <span class="truncate text-muted">{g().message}</span>
                    </Show>
                  </>
                )}
              </Show>
              <Show when={metrics() && Object.keys(metrics()!).length > 0}>
                <For each={Object.entries(metrics()!)}>
                  {([k, val]) => {
                    const formatted =
                      typeof val === 'number' && Number.isFinite(val)
                        ? Number.isInteger(val)
                          ? String(val)
                          : val.toFixed(4)
                        : String(val);
                    return (
                      <span class="rounded border border-border bg-elevated px-1.5 py-0.5 text-[10.5px] text-muted">
                        {k}={formatted}
                      </span>
                    );
                  }}
                </For>
              </Show>
            </div>
          </Show>

          <Show when={sparklineSeries().length > 0}>
            <div data-testid="live-inspector-sparkline">
              <MetricSparkline
                series={sparklineSeries()}
                height={72}
                step={latestMetricStep()}
                etaMs={goal()?.etaMs}
              />
            </div>
          </Show>

          <Show when={data()}>
            <div class="flex flex-col gap-2">
              <Show
                when={logs().length > 0}
                fallback={
                  <Show
                    when={stdoutTail() || stderrTail()}
                    fallback={
                      <div class="rounded-lg border border-dashed border-border bg-surface/50 px-3 py-4 text-center text-xs text-dim">
                        No log lines captured yet.
                      </div>
                    }
                  >
                    <div class="flex flex-col gap-2" data-testid="live-inspector-logs">
                      <Show when={stdoutTail()}>
                        <pre class="max-h-60 overflow-auto rounded-lg border border-border bg-surface/90 p-3 font-mono text-[11px] leading-relaxed text-ink">
                          {stdoutTail()}
                        </pre>
                      </Show>
                      <Show when={stderrTail()}>
                        <pre class="max-h-60 overflow-auto rounded-lg border border-err/25 bg-err/[0.04] p-3 font-mono text-[11px] leading-relaxed text-err">
                          {stderrTail()}
                        </pre>
                      </Show>
                    </div>
                  </Show>
                }
              >
                <div
                  class="max-h-64 overflow-auto rounded-lg border border-border bg-surface/90 p-2.5 font-mono text-[11px] leading-relaxed"
                  data-testid="live-inspector-logs"
                >
                  <For each={logs()}>
                    {(entry) => (
                      <div class="flex items-start gap-2 py-0.5">
                        <span class="shrink-0 text-[10px] text-dim tabular-nums">
                          {formatTimestamp(entry.ts)}
                        </span>
                        <span
                          class={`shrink-0 rounded border px-1 py-px text-[9.5px] uppercase ${streamBadgeClass(
                            entry.stream,
                            entry.level
                          )}`}
                        >
                          {entry.stream}
                        </span>
                        <span class="min-w-0 break-all whitespace-pre-wrap text-ink">
                          {entry.line}
                        </span>
                      </div>
                    )}
                  </For>
                </div>
              </Show>
            </div>
          </Show>
        </section>
        );
      }}
    </Show>
  );
}
