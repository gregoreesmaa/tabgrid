import { For, Show, createEffect, createMemo, createSignal, onCleanup } from 'solid-js';
import type {
  DeviceCapabilities,
  RunnerPerformanceTelemetry,
  TaskGoalTelemetry,
  TaskRecord
} from '@tabgrid/protocol';
import { formatDuration, formatPercent, formatRelativeTime, parseTagsInput } from '../utils/format';
import { ThroughputSparkline, type ThroughputSample } from './ThroughputSparkline';

export type { ThroughputSample };

export type NodeLifecycleState =
  | 'idle'
  | 'subscribing'
  | 'online'
  | 'busy'
  | 'reconnecting'
  | 'paused'
  | 'draining'
  | 'error';

export interface ActiveTaskView {
  task: TaskRecord;
  progress: number;
  message?: string;
  startedAt: number;
}

export interface RecentRunView {
  key: string;
  executor: string;
  status: 'completed' | 'failed';
  durationMs?: number;
  finishedAt: number;
}

export interface VolunteerHeroProps {
  status: NodeLifecycleState;
  workerId: string | null;
  deviceName: string;
  concurrency: number;
  wakeLockEnabled: boolean;
  wakeLockSupported: boolean;
  wakeLockActive: boolean;
  wakeLockNeedsGesture?: boolean;
  tagsInput: string;
  coordinatorUrl: string;
  httpsUrl?: string | null;
  activeTasks: ActiveTaskView[];
  recentRuns?: RecentRunView[];
  completedCount: number;
  failedCount: number;
  avgDurationMs: number | null;
  errorMessage: string | null;
  capabilities?: DeviceCapabilities | null;
  throughputSamples?: ThroughputSample[];
  reconnectAttempts?: number;
  lastTelemetry?: RunnerPerformanceTelemetry | null;
  lastGoal?: TaskGoalTelemetry | null;
  defaultSettingsOpen?: boolean;
  onDeviceNameChange: (name: string) => void;
  onConcurrencyChange: (value: number) => void;
  onWakeLockToggle: (enabled: boolean) => void;
  onWakeLockGesture?: () => void;
  onTagsInputChange: (raw: string) => void;
  onCoordinatorUrlApply: (url: string) => void;
  onSubscribe: () => void;
  onPause: () => void;
  onResume: () => void;
  onDrain: () => void;
  onStop: () => void;
}

const CONCURRENCY_OPTIONS = [1, 2, 4, 6, 8] as const;
const MAX_LOCAL_SAMPLES = 24;
const BUSY_DWELL_MS = 650;
const LONG_TASK_THRESHOLD_MS = 350;

function isTaskDetailVisible(entry: ActiveTaskView, nowMs: number): boolean {
  if (entry.task.goal) {
    return true;
  }
  if (Number.isFinite(entry.progress) && entry.progress > 0) {
    return true;
  }
  if (Number.isFinite(entry.startedAt) && nowMs - entry.startedAt >= LONG_TASK_THRESHOLD_MS) {
    return true;
  }
  return false;
}

function statusPillClasses(status: NodeLifecycleState, displayBusy = false): string {
  switch (status) {
    case 'online':
    case 'busy':
      return displayBusy
        ? 'border-accent/25 bg-accent/8 text-accent'
        : 'border-ok/25 bg-ok/8 text-ok';
    case 'subscribing':
      return 'border-accent/25 bg-accent/8 text-accent';
    case 'paused':
    case 'draining':
    case 'reconnecting':
      return 'border-warn/25 bg-warn/8 text-warn';
    case 'error':
      return 'border-err/25 bg-err/8 text-err';
    default:
      return 'border-border bg-elevated/80 text-muted';
  }
}

function statusLabel(status: NodeLifecycleState): string {
  switch (status) {
    case 'idle':
      return 'Ready';
    case 'subscribing':
      return 'Subscribing...';
    case 'online':
    case 'busy':
      return 'Active · Receiving Tasks';
    case 'reconnecting':
      return 'Reconnecting...';
    case 'paused':
      return 'Paused';
    case 'draining':
      return 'Draining Current Task';
    case 'error':
      return 'Connection Error';
  }
}

function formatIdleSummary(caps?: DeviceCapabilities | null): string | null {
  if (!caps) {
    return null;
  }
  const parts: string[] = [];
  if (caps.cores > 0) {
    parts.push(`${caps.cores} ${caps.cores === 1 ? 'core' : 'cores'}`);
  }
  if (caps.webgpu) {
    parts.push(caps.shaderF16 ? 'WebGPU FP16' : 'WebGPU');
  } else {
    parts.push('CPU Mode');
  }
  if (caps.memoryGb > 0) {
    parts.push(`${caps.memoryGb} GiB`);
  }
  if (caps.npu) {
    parts.push('WebNN NPU');
  }
  return parts.length > 0 ? parts.join(' · ') : null;
}

function formatActiveSummary(
  completedCount: number,
  avgDurationMs: number | null,
  networkRttMs: number | undefined,
  failedCount: number
): string {
  const parts: string[] = [`${completedCount} done`];
  if (avgDurationMs !== null && Number.isFinite(avgDurationMs)) {
    parts.push(`${formatDuration(avgDurationMs)} avg`);
  }
  if (typeof networkRttMs === 'number' && Number.isFinite(networkRttMs)) {
    parts.push(`${Math.round(networkRttMs)} ms RTT`);
  }
  if (failedCount > 0) {
    parts.push(`${failedCount} failed`);
  }
  return parts.join(' · ');
}

function getLanHttpsUpgradeUrl(serverHttpsUrl?: string | null): string | null {
  if (typeof window === 'undefined' || window.isSecureContext !== false) {
    return null;
  }
  const loc = window.location;
  if (!loc || loc.protocol !== 'http:') {
    return null;
  }
  const rawHost = (loc.hostname || '').trim();
  const lower = rawHost.toLowerCase();
  if (
    !lower ||
    lower === 'localhost' ||
    lower === '127.0.0.1' ||
    lower === '::1' ||
    lower === '[::1]' ||
    lower.endsWith('.localhost')
  ) {
    return null;
  }
  if (serverHttpsUrl !== undefined) {
    if (!serverHttpsUrl || !serverHttpsUrl.trim()) {
      return null;
    }
    try {
      const parsed = new URL(serverHttpsUrl.trim());
      if (parsed.protocol !== 'https:') {
        return null;
      }
      return parsed.href.replace(/\/+$/, '');
    } catch {
      return null;
    }
  }
  const hostForUrl =
    rawHost.includes(':') && !rawHost.startsWith('[') ? `[${rawHost}]` : rawHost;
  return `https://${hostForUrl}:8443`;
}

function formatHeapLabel(telemetry: RunnerPerformanceTelemetry): string | null {
  if (typeof telemetry.heapUsedMb !== 'number' || !Number.isFinite(telemetry.heapUsedMb)) {
    return null;
  }
  const used =
    telemetry.heapUsedMb >= 100
      ? telemetry.heapUsedMb.toFixed(0)
      : telemetry.heapUsedMb.toFixed(1);
  if (
    typeof telemetry.heapTotalMb === 'number' &&
    Number.isFinite(telemetry.heapTotalMb) &&
    telemetry.heapTotalMb > 0
  ) {
    return `${used} / ${telemetry.heapTotalMb.toFixed(0)} MB`;
  }
  return `${used} MB`;
}

function formatGoalEta(etaMs?: number): string | null {
  if (typeof etaMs !== 'number' || !Number.isFinite(etaMs) || etaMs < 0) {
    return null;
  }
  if (etaMs < 1000) {
    return '<1s';
  }
  if (etaMs < 60_000) {
    return `${Math.ceil(etaMs / 1000)}s`;
  }
  const mins = Math.floor(etaMs / 60_000);
  const secs = Math.round((etaMs % 60_000) / 1000);
  return secs > 0 && secs < 60 ? `${mins}m ${secs}s` : `${mins + (secs === 60 ? 1 : 0)}m`;
}

function formatGoalLine(goal: TaskGoalTelemetry): string {
  const parts: string[] = [];
  if (
    typeof goal.unitsDone === 'number' &&
    Number.isFinite(goal.unitsDone) &&
    typeof goal.unitsTotal === 'number' &&
    Number.isFinite(goal.unitsTotal)
  ) {
    const suffix = goal.unitLabel ? ` ${goal.unitLabel}` : '';
    parts.push(`${goal.unitsDone}/${goal.unitsTotal}${suffix}`);
  } else {
    parts.push(formatPercent(goal.progress));
  }
  const eta = formatGoalEta(goal.etaMs);
  if (eta) {
    parts.push(`ETA ${eta}`);
  }
  return parts.join(' · ');
}

function clampProgressPct(progress: number): number {
  if (!Number.isFinite(progress)) {
    return 0;
  }
  return Math.max(0, Math.min(100, Math.round(progress * 100)));
}

function StatusRing(props: { status: NodeLifecycleState; busy?: boolean }) {
  const isRunning = () => props.status === 'online' || props.status === 'busy';
  const isSpinning = () =>
    props.status === 'subscribing' || props.status === 'reconnecting';

  return (
    <span
      class="relative inline-flex h-2.5 w-2.5 shrink-0 items-center justify-center"
      aria-hidden="true"
    >
      <Show
        when={isRunning()}
        fallback={
          <Show
            when={isSpinning()}
            fallback={
              <span
                class={`inline-flex h-2 w-2 rounded-full transition-colors duration-300 ${
                  props.status === 'idle' ? 'bg-dim' : 'bg-current'
                }`}
              />
            }
          >
            <span class="inline-block h-2.5 w-2.5 animate-spin rounded-full border-[1.5px] border-current border-t-transparent" />
          </Show>
        }
      >
        <Show when={props.busy}>
          <span class="absolute inline-flex h-2.5 w-2.5 animate-pulse-ring rounded-full bg-current opacity-45" />
        </Show>
        <span class="relative inline-flex h-2 w-2 rounded-full bg-current transition-colors duration-300" />
      </Show>
    </span>
  );
}

export function VolunteerHero(props: VolunteerHeroProps) {
  const [urlDraft, setUrlDraft] = createSignal(props.coordinatorUrl);
  const [tagDraft, setTagDraft] = createSignal('');
  const [localSamples, setLocalSamples] = createSignal<ThroughputSample[]>([]);
  const [nowMs, setNowMs] = createSignal(Date.now());
  const [taskClockMs, setTaskClockMs] = createSignal(Date.now());
  const [displayBusy, setDisplayBusy] = createSignal(
    (props.status === 'busy' || props.activeTasks.length > 0) &&
      (props.status === 'online' || props.status === 'busy')
  );

  let busyDwellTimer: ReturnType<typeof setTimeout> | undefined;
  const clearBusyDwellTimer = () => {
    if (busyDwellTimer !== undefined) {
      clearTimeout(busyDwellTimer);
      busyDwellTimer = undefined;
    }
  };

  onCleanup(() => {
    clearBusyDwellTimer();
  });

  // Calm 650ms busy-dwell so rapid bursts of short tasks keep a serene working state
  createEffect(() => {
    const status = props.status;
    const isOnlineOrBusy = status === 'online' || status === 'busy';
    const hasWork = status === 'busy' || props.activeTasks.length > 0;

    if (!isOnlineOrBusy) {
      clearBusyDwellTimer();
      setDisplayBusy(false);
      return;
    }

    if (hasWork) {
      clearBusyDwellTimer();
      setDisplayBusy(true);
      return;
    }

    if (displayBusy() && busyDwellTimer === undefined) {
      busyDwellTimer = setTimeout(() => {
        busyDwellTimer = undefined;
        setDisplayBusy(false);
      }, BUSY_DWELL_MS);
    }
  });

  // Single precision timer for tasks crossing the 350ms detail display threshold
  createEffect(() => {
    const tasks = props.activeTasks;
    const now = Date.now();
    let earliestRemaining = Number.POSITIVE_INFINITY;
    for (const entry of tasks) {
      if (isTaskDetailVisible(entry, now)) {
        continue;
      }
      if (Number.isFinite(entry.startedAt)) {
        const remaining = LONG_TASK_THRESHOLD_MS - (now - entry.startedAt);
        if (remaining > 0 && remaining < earliestRemaining) {
          earliestRemaining = remaining;
        }
      }
    }
    if (!Number.isFinite(earliestRemaining)) {
      return;
    }
    const timer = setTimeout(() => {
      setTaskClockMs(Date.now());
    }, Math.ceil(earliestRemaining));
    onCleanup(() => clearTimeout(timer));
  });

  createEffect(() => {
    if ((props.recentRuns?.length ?? 0) === 0) {
      return;
    }
    setNowMs(Date.now());
    const timer = setInterval(() => {
      setNowMs(Date.now());
    }, 1000);
    onCleanup(() => clearInterval(timer));
  });

  let prevCompleted = props.completedCount;
  let prevTimestamp = Date.now();

  createEffect(() => {
    setUrlDraft(props.coordinatorUrl);
  });

  createEffect(() => {
    if (props.throughputSamples !== undefined) {
      return;
    }
    const completed = props.completedCount;
    const activeLanes = props.activeTasks.length;
    const avgMs =
      typeof props.avgDurationMs === 'number' && Number.isFinite(props.avgDurationMs)
        ? props.avgDurationMs
        : 0;
    const now = Date.now();
    if (completed < prevCompleted) {
      prevCompleted = completed;
      prevTimestamp = now;
    }
    const deltaCompleted = Math.max(0, completed - prevCompleted);
    const elapsedMin = Math.max(1 / 60, (now - prevTimestamp) / 60_000);
    const estimatedRate =
      deltaCompleted > 0
        ? deltaCompleted / elapsedMin
        : activeLanes > 0 && avgMs > 0
          ? (60_000 / avgMs) * activeLanes
          : 0;

    if (deltaCompleted > 0) {
      prevCompleted = completed;
      prevTimestamp = now;
    }

    setLocalSamples((prev) => {
      const last = prev[prev.length - 1];
      if (
        last &&
        last.activeLanes === activeLanes &&
        deltaCompleted === 0 &&
        Math.abs(last.avgMs - avgMs) < 1
      ) {
        return prev;
      }
      const next: ThroughputSample = {
        timestamp: now,
        tasksPerMin: Math.round(estimatedRate * 10) / 10,
        avgMs,
        activeLanes
      };
      return [...prev, next].slice(-MAX_LOCAL_SAMPLES);
    });
  });

  const tags = createMemo(() => parseTagsInput(props.tagsInput));
  const idleSummary = createMemo(() => formatIdleSummary(props.capabilities));
  const sparklineSamples = createMemo(() => props.throughputSamples ?? localSamples());
  const lanHttpsUrl = createMemo(() => getLanHttpsUpgradeUrl(props.httpsUrl));

  const isActive = () => props.status === 'online' || props.status === 'busy';

  const isSubscribed = () =>
    props.status === 'online' ||
    props.status === 'busy' ||
    props.status === 'reconnecting' ||
    props.status === 'paused' ||
    props.status === 'draining';

  const summaryLine = createMemo(() => {
    if (isSubscribed()) {
      return formatActiveSummary(
        props.completedCount,
        props.avgDurationMs,
        props.lastTelemetry?.networkRttMs,
        props.failedCount
      );
    }
    return idleSummary() ?? 'Share idle browser compute with the grid';
  });

  const reconnectAttemptCount = () =>
    typeof props.reconnectAttempts === 'number' &&
    Number.isFinite(props.reconnectAttempts) &&
    props.reconnectAttempts > 0
      ? props.reconnectAttempts
      : 1;

  const showErrorBanner = () =>
    props.status === 'error' || Boolean(props.errorMessage);

  const detailedActiveTasks = createMemo(() => {
    const now = Math.max(taskClockMs(), Date.now());
    return props.activeTasks.filter((entry) => isTaskDetailVisible(entry, now));
  });

  const hasShortBurstTasks = createMemo(
    () => props.activeTasks.length > detailedActiveTasks().length
  );

  const showWorkingStrip = createMemo(
    () =>
      isActive() &&
      detailedActiveTasks().length === 0 &&
      (displayBusy() || hasShortBurstTasks())
  );

  const hasOverlays = () =>
    props.status === 'draining' ||
    props.status === 'reconnecting' ||
    showErrorBanner() ||
    detailedActiveTasks().length > 0;

  const showPerfGoalStrip = () =>
    Boolean(props.lastTelemetry || props.lastGoal);

  const commitTagDraft = () => {
    const incoming = parseTagsInput(tagDraft());
    if (incoming.length === 0) {
      setTagDraft('');
      return;
    }
    const existing = tags();
    const seen = new Set(existing.map((t) => t.toLowerCase()));
    const merged = existing.slice();
    for (const candidate of incoming) {
      const key = candidate.toLowerCase();
      if (!seen.has(key)) {
        seen.add(key);
        merged.push(candidate);
      }
    }
    props.onTagsInputChange(merged.join(', '));
    setTagDraft('');
  };

  const removeTag = (target: string) => {
    const next = tags().filter((tag) => tag !== target);
    props.onTagsInputChange(next.join(', '));
  };

  const wakeLockCaption = () => {
    if (!props.wakeLockSupported) {
      return 'Unsupported';
    }
    if (props.wakeLockActive) {
      return 'Active · awake';
    }
    return props.wakeLockEnabled ? 'Armed' : 'Off';
  };

  return (
    <section
      class={`tg-hero-panel rounded-2xl border bg-surface p-6 sm:p-8 shadow-xs transition-colors duration-300 ${
        isActive()
          ? displayBusy()
            ? 'tg-hero-panel--active border-accent/30'
            : 'tg-hero-panel--active border-ok/30'
          : 'border-border'
      }`}
      data-node-state={props.status}
      data-status={props.status}
      data-busy={displayBusy() ? 'true' : 'false'}
      aria-label="Volunteer Node Controls"
    >
      <h2 class="sr-only">This Device (Volunteer Node)</h2>

      {/* Centered above-the-fold centerpiece */}
      <div class="mx-auto flex max-w-xl flex-col items-center text-center">
        {/* Status ring + calm pill */}
        <span
          class={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1 text-xs font-medium tracking-tight transition-colors duration-300 ${statusPillClasses(
            props.status,
            displayBusy()
          )}`}
          data-testid="node-status"
          data-busy={displayBusy() ? 'true' : 'false'}
        >
          <StatusRing status={props.status} busy={displayBusy()} />
          <span>{statusLabel(props.status)}</span>
        </span>

        {/* Single primary action isolation */}
        <div class="mt-6 flex flex-wrap items-center justify-center gap-3">
          <Show when={props.status === 'idle' || props.status === 'error'}>
            <button
              type="button"
              class="inline-flex min-h-12 cursor-pointer items-center justify-center gap-2.5 rounded-xl bg-accent-strong px-8 py-3 text-[15px] font-semibold tracking-[-0.01em] text-canvas transition-all duration-150 hover:brightness-110 active:scale-[0.985] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent light:text-white"
              onClick={() => props.onSubscribe()}
            >
              <svg
                class="h-3.5 w-3.5 shrink-0"
                viewBox="0 0 16 16"
                fill="currentColor"
                aria-hidden="true"
              >
                <polygon points="4 2.5 13 8 4 13.5 4 2.5" />
              </svg>
              <span>Subscribe to Tasks</span>
            </button>
          </Show>

          <Show when={props.status === 'subscribing'}>
            <button
              type="button"
              disabled
              class="inline-flex min-h-12 cursor-not-allowed items-center justify-center gap-2.5 rounded-xl border border-accent/25 bg-accent/10 px-8 py-3 text-[15px] font-semibold tracking-[-0.01em] text-accent opacity-80"
            >
              <span
                class="inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-current border-t-transparent"
                aria-hidden="true"
              />
              <span>Subscribing...</span>
            </button>
          </Show>

          <Show when={props.status === 'online' || props.status === 'busy'}>
            <button
              type="button"
              class="inline-flex min-h-12 cursor-pointer items-center justify-center gap-2 rounded-xl border border-border-strong bg-elevated px-7 py-3 text-[15px] font-semibold tracking-[-0.01em] text-ink transition-colors hover:bg-subtle active:scale-[0.985]"
              onClick={() => props.onPause()}
            >
              Pause
            </button>
            <button
              type="button"
              class="inline-flex min-h-11 cursor-pointer items-center justify-center rounded-xl px-4 py-2.5 text-sm font-medium text-muted transition-colors hover:bg-err/10 hover:text-err active:scale-[0.985]"
              onClick={() => props.onDrain()}
            >
              Drain &amp; Stop
            </button>
          </Show>

          <Show when={props.status === 'paused'}>
            <button
              type="button"
              class="inline-flex min-h-12 cursor-pointer items-center justify-center gap-2 rounded-xl bg-accent-strong px-8 py-3 text-[15px] font-semibold tracking-[-0.01em] text-canvas transition-all duration-150 hover:brightness-110 active:scale-[0.985] light:text-white"
              onClick={() => props.onResume()}
            >
              Resume
            </button>
            <button
              type="button"
              class="inline-flex min-h-11 cursor-pointer items-center justify-center rounded-xl px-4 py-2.5 text-sm font-medium text-muted transition-colors hover:bg-err/10 hover:text-err active:scale-[0.985]"
              onClick={() => props.onStop()}
            >
              Force Stop
            </button>
          </Show>

          <Show when={props.status === 'draining' || props.status === 'reconnecting'}>
            <button
              type="button"
              class="inline-flex min-h-11 cursor-pointer items-center justify-center rounded-xl border border-border-strong bg-elevated px-6 py-2.5 text-sm font-medium text-muted transition-colors hover:border-err/40 hover:bg-err/10 hover:text-err active:scale-[0.985]"
              onClick={() => props.onStop()}
            >
              Force Stop
            </button>
          </Show>
        </div>

        {/* Single 1-line summary */}
        <p class="mt-4 max-w-full text-sm text-muted tabular-nums">
          {summaryLine()}
        </p>

        {/* Fixed-height calm burst activity strip (zero layout jump during fast bursts) */}
        <Show when={isActive() && detailedActiveTasks().length === 0}>
          <div
            class="mt-3 flex h-8 w-full max-w-md flex-col items-center justify-center gap-1.5"
            data-testid="calm-activity-bar"
            aria-live="polite"
          >
            <div
              class={`flex w-full flex-col items-center gap-1.5 transition-opacity duration-300 ${
                showWorkingStrip() ? 'opacity-100' : 'opacity-0'
              }`}
              aria-hidden={!showWorkingStrip()}
            >
              <span class="text-xs font-medium text-muted tabular-nums">
                Working · Processing tasks
                <Show when={props.completedCount > 0}>
                  <span class="text-dim"> · {props.completedCount} completed</span>
                </Show>
              </span>
              <div class="h-[2px] w-44 overflow-hidden rounded-full bg-border/60">
                <div class="h-full w-2/5 mx-auto animate-pulse rounded-full bg-accent/60" />
              </div>
            </div>
          </div>
        </Show>

        {/* iOS keep-awake gesture hint after remote reload + auto-resubscribe */}
        <Show when={Boolean(props.wakeLockNeedsGesture) && isSubscribed()}>
          <button
            type="button"
            class="mt-3 inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-warn/35 bg-warn/10 px-3.5 py-1.5 text-xs font-medium text-warn transition-colors hover:border-warn/55 hover:bg-warn/15 active:scale-[0.985]"
            data-testid="wakelock-gesture-pill"
            onClick={() => props.onWakeLockGesture?.()}
          >
            <span class="h-1.5 w-1.5 rounded-full bg-warn" aria-hidden="true" />
            <span>Tap anywhere to keep screen awake</span>
          </button>
        </Show>

        {/* Calm, non-jumping 3-row receipt for recent local runs */}
        <Show when={(props.recentRuns?.length ?? 0) > 0}>
          <ul
            class="mt-4 w-full max-w-md divide-y divide-border/60 overflow-hidden rounded-xl border border-border/75 bg-subtle/40 text-xs tabular-nums"
            aria-label="Recent task runs"
            data-testid="recent-local-runs"
          >
            <For each={(props.recentRuns ?? []).slice(0, 3)}>
              {(run) => (
                <li class="flex h-8 items-center justify-between gap-3 px-3">
                  <div class="flex min-w-0 items-center gap-2">
                    <span
                      class={`shrink-0 text-[11px] font-semibold ${
                        run.status === 'completed' ? 'text-ok' : 'text-err'
                      }`}
                      aria-hidden="true"
                    >
                      {run.status === 'completed' ? '\u2713' : '\u2715'}
                    </span>
                    <span class="sr-only">{run.status}</span>
                    <span class="truncate text-xs font-medium text-ink">{run.key}</span>
                  </div>
                  <div class="flex shrink-0 items-center gap-2 text-[11px] text-dim">
                    <Show when={run.durationMs !== undefined && Number.isFinite(run.durationMs)}>
                      <span>{formatDuration(run.durationMs)}</span>
                    </Show>
                    <span>{formatRelativeTime(run.finishedAt, nowMs())}</span>
                  </div>
                </li>
              )}
            </For>
          </ul>
        </Show>

        {/* Direct 1-tap HTTPS upgrade link on plain LAN HTTP */}
        <Show when={lanHttpsUrl()}>
          {(url) => (
            <a
              href={url()}
              class="mt-3 inline-flex max-w-full flex-wrap items-center justify-center gap-1.5 rounded-full border border-accent/25 bg-accent/10 px-3.5 py-1.5 text-xs text-muted transition-colors hover:border-accent/45 hover:bg-accent/15 hover:text-ink"
            >
              <span>Unlock WebGPU &amp; OPFS:</span>
              <strong class="font-semibold text-accent">
                Open {url()} &rarr;
              </strong>
            </a>
          )}
        </Show>
      </div>

      {/* Contextual overlays (rendered only when relevant) */}
      <Show when={hasOverlays()}>
        <div class="mx-auto mt-5 flex w-full max-w-xl flex-col gap-3">
          <Show when={props.status === 'reconnecting'}>
            <div
              class="flex items-center gap-2.5 rounded-xl border border-warn/30 bg-warn/10 px-4 py-2.5 text-sm text-warn"
              role="status"
            >
              <span
                class="relative inline-flex h-2.5 w-2.5 shrink-0 items-center justify-center"
                aria-hidden="true"
              >
                <span class="absolute inline-flex h-2.5 w-2.5 animate-pulse-ring rounded-full bg-warn opacity-60" />
                <span class="relative inline-flex h-2 w-2 rounded-full bg-warn" />
              </span>
              <span>
                Connection lost – in-flight work ceased. Waiting to resubscribe (attempt{' '}
                {reconnectAttemptCount()})...
              </span>
            </div>
          </Show>

          <Show when={props.status === 'draining'}>
            <div
              class="flex items-center gap-2.5 rounded-xl border border-warn/30 bg-warn/10 px-4 py-2.5 text-sm text-warn"
              role="status"
            >
              <span
                class="h-2 w-2 shrink-0 rounded-full bg-warn"
                aria-hidden="true"
              />
              <span>Finishing in-flight task before disconnecting...</span>
            </div>
          </Show>

          <Show when={showErrorBanner()}>
            <div
              class="rounded-xl border border-err/30 bg-err/10 px-4 py-2.5 text-sm text-err"
              role="alert"
            >
              {props.errorMessage ?? 'Unable to connect to the coordinator.'}
            </div>
          </Show>

          <Show when={detailedActiveTasks().length > 0}>
            <div class="flex min-h-[84px] flex-col gap-2.5 transition-opacity duration-200">
              <For each={detailedActiveTasks()}>
                {(entry) => {
                  const pct = () => clampProgressPct(entry.progress);
                  return (
                    <div class="rounded-xl border border-border/80 bg-elevated/70 px-4 py-3.5 text-left transition-opacity duration-200">
                      <div class="flex items-center justify-between gap-3">
                        <div class="flex min-w-0 items-center gap-2">
                          <span class="truncate text-xs font-medium text-ink">
                            {entry.task.key}
                          </span>
                          <span class="shrink-0 rounded-md bg-subtle px-1.5 py-0.5 text-[11px] font-medium text-muted">
                            {entry.task.executor}
                          </span>
                        </div>
                        <span class="shrink-0 text-xs font-semibold text-ink tabular-nums">
                          {formatPercent(entry.progress)}
                        </span>
                      </div>

                      <div
                        class="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-subtle"
                        role="progressbar"
                        aria-label="Task progress"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={pct()}
                      >
                        <div
                          class="h-full rounded-full bg-accent transition-[width] duration-300 ease-out"
                          style={{ width: `${Math.max(2, pct())}%` }}
                        />
                      </div>

                      <div class="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-muted tabular-nums">
                        <span class="truncate">
                          {entry.message || `Job: ${entry.task.jobId}`}
                        </span>
                        <Show when={entry.task.goal}>
                          {(goal) => (
                            <span class="shrink-0 text-[11px] text-dim">
                              {formatGoalLine(goal())}
                            </span>
                          )}
                        </Show>
                      </div>
                    </div>
                  );
                }}
              </For>
            </div>
          </Show>
        </div>
      </Show>

      {/* Single collapsed disclosure for settings and live telemetry */}
      <details
        class="group mx-auto mt-6 w-full max-w-2xl border-t border-border pt-4"
        open={props.defaultSettingsOpen ? true : undefined}
      >
        <summary class="flex cursor-pointer list-none items-center justify-between gap-3 rounded-lg px-1 py-1 text-xs font-medium text-muted transition-colors hover:text-ink [&::-webkit-details-marker]:hidden">
          <span class="inline-flex items-center gap-2">
            <svg
              class="h-3.5 w-3.5 text-dim transition-transform duration-150 group-open:rotate-90"
              viewBox="0 0 16 16"
              fill="none"
              stroke="currentColor"
              stroke-width="2"
              stroke-linecap="round"
              stroke-linejoin="round"
              aria-hidden="true"
            >
              <path d="M6 3.5L10.5 8 6 12.5" />
            </svg>
            <span>Settings &amp; Live Telemetry</span>
          </span>
          <span class="truncate text-[11px] text-dim tabular-nums">
            {props.concurrency} {props.concurrency === 1 ? 'lane' : 'lanes'} ·{' '}
            {props.deviceName || 'Auto name'}
          </span>
        </summary>

        <div class="mt-4 animate-panel-in space-y-4">
          {/* Primary node settings */}
          <div class="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {/* Segmented Concurrency selector */}
            <div class="flex flex-col gap-1.5">
              <span class="text-[11px] font-medium uppercase tracking-wider text-dim">
                Concurrency
              </span>
              <div
                class="grid grid-cols-5 gap-1 rounded-xl border border-border bg-subtle p-1"
                role="group"
                aria-label="Concurrency"
              >
                <For each={CONCURRENCY_OPTIONS}>
                  {(value) => {
                    const selected = () => props.concurrency === value;
                    return (
                      <button
                        type="button"
                        aria-pressed={selected()}
                        onClick={() => props.onConcurrencyChange(value)}
                        class={`cursor-pointer rounded-lg border py-1.5 text-xs font-semibold tabular-nums transition-colors ${
                          selected()
                            ? 'border-accent/40 bg-accent/15 text-accent'
                            : 'border-transparent bg-transparent text-muted hover:bg-elevated hover:text-ink'
                        }`}
                      >
                        {value}
                      </button>
                    );
                  }}
                </For>
              </div>
            </div>

            {/* Screen Wake Lock toggle switch */}
            <div class="flex flex-col gap-1.5">
              <span class="text-[11px] font-medium uppercase tracking-wider text-dim">
                Screen Wake Lock
              </span>
              <button
                type="button"
                role="switch"
                aria-checked={props.wakeLockEnabled}
                aria-label="Screen Wake Lock"
                disabled={!props.wakeLockSupported}
                onClick={() => props.onWakeLockToggle(!props.wakeLockEnabled)}
                class={`flex min-h-[38px] w-full items-center justify-between gap-2 rounded-xl border border-border bg-subtle px-3 py-1.5 text-left transition-colors ${
                  props.wakeLockSupported
                    ? 'cursor-pointer hover:border-border-strong hover:bg-elevated'
                    : 'cursor-not-allowed opacity-60'
                }`}
              >
                <span class="inline-flex min-w-0 items-center gap-2">
                  <span
                    class={`h-2 w-2 shrink-0 rounded-full ${
                      props.wakeLockActive
                        ? 'bg-ok'
                        : props.wakeLockEnabled && props.wakeLockSupported
                          ? 'bg-accent'
                          : 'bg-dim'
                    }`}
                    aria-hidden="true"
                  />
                  <span class="truncate text-xs text-ink">
                    {wakeLockCaption()}
                  </span>
                </span>
                <span
                  class={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors ${
                    props.wakeLockEnabled && props.wakeLockSupported
                      ? props.wakeLockActive
                        ? 'bg-ok'
                        : 'bg-accent-strong'
                      : 'bg-border-strong'
                  }`}
                  aria-hidden="true"
                >
                  <span
                    class={`inline-block h-4 w-4 rounded-full bg-white shadow-xs transition-transform ${
                      props.wakeLockEnabled && props.wakeLockSupported
                        ? 'translate-x-[18px]'
                        : 'translate-x-0.5'
                    }`}
                  />
                </span>
              </button>
            </div>

            {/* Interactive Capability Tag chips */}
            <div class="flex flex-col gap-1.5 sm:col-span-2 lg:col-span-1">
              <span class="text-[11px] font-medium uppercase tracking-wider text-dim">
                Capability Tags
              </span>
              <div class="flex min-h-[38px] flex-wrap items-center gap-1.5 rounded-xl border border-border bg-subtle px-2.5 py-1.5 focus-within:border-accent/50">
                <For each={tags()}>
                  {(tag) => (
                    <span class="inline-flex items-center gap-1 rounded-md border border-accent/25 bg-accent/10 py-0.5 pl-2 pr-1 text-[11px] font-medium text-accent">
                      <span>{tag}</span>
                      <button
                        type="button"
                        aria-label={`Remove tag ${tag}`}
                        onClick={() => removeTag(tag)}
                        class="cursor-pointer rounded px-0.5 text-xs leading-none opacity-80 transition-opacity hover:opacity-100"
                      >
                        ×
                      </button>
                    </span>
                  )}
                </For>
                <input
                  type="text"
                  aria-label="Add capability tag"
                  value={tagDraft()}
                  placeholder={tags().length === 0 ? 'Add tag...' : 'Add...'}
                  onInput={(e) => setTagDraft(e.currentTarget.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ',') {
                      e.preventDefault();
                      commitTagDraft();
                    } else if (
                      e.key === 'Backspace' &&
                      tagDraft() === '' &&
                      tags().length > 0
                    ) {
                      removeTag(tags()[tags().length - 1]);
                    }
                  }}
                  onBlur={() => {
                    if (tagDraft().trim().length > 0) {
                      commitTagDraft();
                    }
                  }}
                  class="min-w-[72px] flex-1 bg-transparent px-1 py-0.5 text-base sm:text-xs text-ink placeholder:text-dim focus:outline-none"
                />
              </div>
            </div>
          </div>

          {/* Device Name & Coordinator URL form */}
          <div class="grid grid-cols-1 gap-4 rounded-xl border border-border bg-subtle/60 p-4 sm:grid-cols-2">
            <label class="flex flex-col gap-1.5">
              <span class="text-[11px] font-medium uppercase tracking-wider text-dim">
                Device Name
              </span>
              <input
                type="text"
                value={props.deviceName}
                placeholder="e.g. M3-Air, Steam-Deck"
                onInput={(e) => props.onDeviceNameChange(e.currentTarget.value)}
                class="min-h-[38px] w-full rounded-lg border border-border bg-surface px-3 py-1.5 text-base sm:text-xs text-ink placeholder:text-dim focus:border-accent/50 focus:outline-none"
              />
            </label>

            <form
              class="flex flex-col gap-1.5"
              onSubmit={(e) => {
                e.preventDefault();
                props.onCoordinatorUrlApply(urlDraft().trim());
              }}
            >
              <span class="text-[11px] font-medium uppercase tracking-wider text-dim">
                Coordinator URL
              </span>
              <div class="flex items-center gap-2">
                <input
                  type="url"
                  value={urlDraft()}
                  placeholder="http://127.0.0.1:8765"
                  onInput={(e) => setUrlDraft(e.currentTarget.value)}
                  class="min-h-[38px] min-w-0 flex-1 rounded-lg border border-border bg-surface px-3 py-1.5 font-mono text-base sm:text-xs text-ink placeholder:text-dim focus:border-accent/50 focus:outline-none"
                />
                <button
                  type="submit"
                  class="min-h-[38px] shrink-0 cursor-pointer rounded-lg border border-border-strong bg-elevated px-3.5 py-1.5 text-xs font-semibold text-ink transition-colors hover:bg-surface"
                >
                  Connect
                </button>
              </div>
            </form>

            <Show when={props.workerId}>
              <div class="sm:col-span-2 text-[11px] text-dim">
                Worker ID: <span class="font-mono text-muted">{props.workerId}</span>
              </div>
            </Show>
          </div>

          {/* Live ThroughputSparkline & counters */}
          <div class="grid grid-cols-1 gap-3 sm:grid-cols-12">
            <div class="grid grid-cols-2 gap-2.5 sm:col-span-5">
              <div class="rounded-xl border border-border bg-subtle/60 px-3 py-2.5">
                <div class="text-[10px] font-medium uppercase tracking-wider text-dim">
                  Completed
                </div>
                <div class="mt-0.5 text-lg font-semibold text-ok tabular-nums">
                  {props.completedCount}
                </div>
              </div>
              <div class="rounded-xl border border-border bg-subtle/60 px-3 py-2.5">
                <div class="text-[10px] font-medium uppercase tracking-wider text-dim">
                  Failed
                </div>
                <div
                  class={`mt-0.5 text-lg font-semibold tabular-nums ${
                    props.failedCount > 0 ? 'text-err' : 'text-ink'
                  }`}
                >
                  {props.failedCount}
                </div>
              </div>
              <div class="rounded-xl border border-border bg-subtle/60 px-3 py-2.5">
                <div class="text-[10px] font-medium uppercase tracking-wider text-dim">
                  Active
                </div>
                <div
                  class={`mt-0.5 text-lg font-semibold tabular-nums ${
                    props.activeTasks.length > 0 ? 'text-accent' : 'text-ink'
                  }`}
                >
                  {props.activeTasks.length}
                </div>
              </div>
              <div class="rounded-xl border border-border bg-subtle/60 px-3 py-2.5">
                <div class="text-[10px] font-medium uppercase tracking-wider text-dim">
                  Avg Latency
                </div>
                <div class="mt-0.5 text-lg font-semibold text-ink tabular-nums">
                  {props.avgDurationMs !== null ? formatDuration(props.avgDurationMs) : '-'}
                </div>
              </div>
            </div>

            <div class="flex flex-col justify-between rounded-xl border border-border bg-subtle/60 px-3.5 py-2.5 sm:col-span-7">
              <ThroughputSparkline
                samples={sparklineSamples()}
                height={52}
                label="Throughput"
              />
            </div>
          </div>

          {/* Performance & Goal telemetry strip */}
          <Show when={showPerfGoalStrip()}>
            <div
              class="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border border-border bg-subtle/60 px-3.5 py-2.5 text-xs tabular-nums"
              data-testid="perf-goal-strip"
            >
              <Show when={props.lastTelemetry}>
                {(tel) => {
                  const heap = () => formatHeapLabel(tel());
                  return (
                    <>
                      <Show
                        when={
                          typeof tel().networkRttMs === 'number' &&
                          Number.isFinite(tel().networkRttMs)
                        }
                      >
                        <span class="inline-flex items-center gap-1.5">
                          <span class="text-dim">RTT</span>
                          <strong class="font-semibold text-ink">
                            {Math.round(tel().networkRttMs!)} ms
                          </strong>
                        </span>
                      </Show>
                      <Show when={heap()}>
                        {(heapText) => (
                          <span class="inline-flex items-center gap-1.5">
                            <span class="text-dim">Heap</span>
                            <strong class="font-semibold text-ink">
                              {heapText()}
                            </strong>
                          </span>
                        )}
                      </Show>
                      <Show
                        when={
                          typeof tel().cpuLoadPct === 'number' &&
                          Number.isFinite(tel().cpuLoadPct)
                        }
                      >
                        <span class="inline-flex items-center gap-1.5">
                          <span class="text-dim">CPU</span>
                          <strong class="font-semibold text-ink">
                            {Math.round(tel().cpuLoadPct!)}%
                          </strong>
                        </span>
                      </Show>
                      <Show
                        when={
                          typeof tel().batteryLevel === 'number' &&
                          Number.isFinite(tel().batteryLevel) &&
                          tel().batteryLevel! >= 0 &&
                          tel().batteryLevel! <= 1
                        }
                      >
                        <span
                          class="inline-flex items-center gap-1.5"
                          data-testid="hero-battery"
                          data-battery-low={
                            tel().batteryLevel! < 0.25 && tel().batteryCharging !== true
                              ? 'true'
                              : undefined
                          }
                        >
                          <span class="text-dim">Battery</span>
                          <strong
                            class={`font-semibold ${
                              tel().batteryLevel! < 0.25 && tel().batteryCharging !== true
                                ? 'text-amber-300 light:text-amber-700'
                                : 'text-ink'
                            }`}
                          >
                            {tel().batteryCharging === true
                              ? `\u26a1 ${Math.round(tel().batteryLevel! * 100)}%`
                              : `${Math.round(tel().batteryLevel! * 100)}%`}
                          </strong>
                        </span>
                      </Show>
                    </>
                  );
                }}
              </Show>

              <Show when={props.lastGoal}>
                {(goal) => {
                  const hasUnits = () =>
                    typeof goal().unitsDone === 'number' &&
                    Number.isFinite(goal().unitsDone) &&
                    typeof goal().unitsTotal === 'number' &&
                    Number.isFinite(goal().unitsTotal);
                  const etaText = () => formatGoalEta(goal().etaMs);
                  return (
                    <span class="ml-auto inline-flex flex-wrap items-center gap-1.5 text-ink">
                      <span class="text-dim">Goal</span>
                      <Show when={goal().stage}>
                        <span class="rounded-md border border-accent/25 bg-accent/10 px-1.5 py-0.5 text-[11px] font-medium text-accent">
                          {goal().stage}
                        </span>
                      </Show>
                      <Show
                        when={hasUnits()}
                        fallback={
                          <strong class="font-semibold">
                            {formatPercent(goal().progress)}
                          </strong>
                        }
                      >
                        <strong class="font-semibold">
                          {goal().unitsDone} / {goal().unitsTotal}
                          {goal().unitLabel ? ` ${goal().unitLabel}` : ''}
                        </strong>
                      </Show>
                      <Show
                        when={
                          typeof goal().unitsPerSec === 'number' &&
                          Number.isFinite(goal().unitsPerSec) &&
                          goal().unitsPerSec! > 0
                        }
                      >
                        <span class="text-muted">
                          {goal().unitsPerSec! >= 10
                            ? Math.round(goal().unitsPerSec!)
                            : goal().unitsPerSec!.toFixed(1)}{' '}
                          {goal().unitLabel ? `${goal().unitLabel}/s` : 'units/s'}
                        </span>
                      </Show>
                      <Show when={etaText()}>
                        {(eta) => (
                          <span class="rounded-md border border-border bg-elevated px-1.5 py-0.5 text-[11px] text-muted">
                            ETA {eta()}
                          </span>
                        )}
                      </Show>
                    </span>
                  );
                }}
              </Show>
            </div>
          </Show>
        </div>
      </details>
    </section>
  );
}
