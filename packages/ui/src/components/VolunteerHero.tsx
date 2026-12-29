import { For, Show, createEffect, createMemo, createSignal, createUniqueId, onCleanup, untrack } from 'solid-js';
import type {
  DeviceCapabilities,
  RunnerPerformanceTelemetry,
  TaskGoalTelemetry,
  TaskRecord
} from '@tabgrid/protocol';
import {
  formatDuration,
  formatGpuLabel,
  formatPercent,
  formatRelativeTime,
  hasNativeGpu,
  parseTagsInput
} from '../utils/format';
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
  taskId?: string;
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
  authToken?: string;
  httpsUrl?: string | null;
  hasJobs?: boolean;
  demoBusy?: boolean;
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
  onAuthTokenApply?: (token: string) => void;
  onRunDemo?: () => void;
  onSubscribe: () => void;
  onPause: () => void;
  onResume: () => void;
  onDrain: () => void;
  onStop: () => void;
}

const CONCURRENCY_OPTIONS = [1, 2, 4, 6, 8] as const;
const MAX_LOCAL_SAMPLES = 24;
const BUSY_DWELL_MS = 650;
const DEFAULT_VISIBLE_RUNS = 4;
const ROW_HEIGHT_PX = 38;
const ROW_GAP_PX = 6;
const ROW_STRIDE_PX = ROW_HEIGHT_PX + ROW_GAP_PX;
const COLLAPSE_DURATION_MS = 440;
const FEED_ENTER_STAGGER_MS = 160;
const MAX_ENTER_STAGGER_SLOTS = 4;
const FEED_EXIT_MS = 520;
const FAST_TASK_MIN_ACTIVE_MS = 400;
const FEED_SETTLE_MS = 820;

type FeedRowPhase = 'entering' | 'open' | 'exiting';
type FeedRowSettled = 'completed' | 'failed' | null;

type UnifiedFeedItem =
  | {
      kind: 'active';
      slotId: string;
      taskId: string;
      key: string;
      progress: number;
      startedAt: number;
    }
  | {
      kind: 'finished';
      slotId: string;
      taskId?: string;
      key: string;
      status: 'completed' | 'failed';
      durationMs?: number;
      finishedAt: number;
    };

interface FeedRowHandle {
  slotId: string;
  item: () => UnifiedFeedItem;
  setItem: (next: UnifiedFeedItem) => void;
  phase: () => FeedRowPhase;
  setPhase: (next: FeedRowPhase) => void;
  slotIndex: () => number;
  setSlotIndex: (next: number) => void;
  settled: () => FeedRowSettled;
  setSettled: (next: FeedRowSettled) => void;
}

function sameHandleList(a: FeedRowHandle[], b: FeedRowHandle[]): boolean {
  if (a.length !== b.length) {
    return false;
  }
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) {
      return false;
    }
  }
  return true;
}

function sameFeedItem(a: UnifiedFeedItem, b: UnifiedFeedItem): boolean {
  if (a.kind !== b.kind || a.key !== b.key || a.taskId !== b.taskId) {
    return false;
  }
  if (a.kind === 'active' && b.kind === 'active') {
    return a.progress === b.progress && a.startedAt === b.startedAt;
  }
  if (a.kind === 'finished' && b.kind === 'finished') {
    return (
      a.status === b.status &&
      a.durationMs === b.durationMs &&
      a.finishedAt === b.finishedAt
    );
  }
  return false;
}

function formatElapsed(startedAt: number, nowMs: number): string {
  if (!Number.isFinite(startedAt)) {
    return 'running';
  }
  const elapsedMs = Math.max(0, nowMs - startedAt);
  if (elapsedMs < 10_000) {
    return `${(elapsedMs / 1000).toFixed(1)}s`;
  }
  return formatDuration(elapsedMs);
}

function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  try {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch {
    return false;
  }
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
  } else if (hasNativeGpu(caps)) {
    parts.push(formatGpuLabel(caps, { includeBackend: true }));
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
  const [tokenDraft, setTokenDraft] = createSignal(props.authToken ?? '');
  const [tagDraft, setTagDraft] = createSignal('');
  const [localSamples, setLocalSamples] = createSignal<ThroughputSample[]>([]);
  const [nowMs, setNowMs] = createSignal(Date.now());
  const [showMoreRuns, setShowMoreRuns] = createSignal(false);
  const [settingsMountedOpen, setSettingsMountedOpen] = createSignal(
    Boolean(props.defaultSettingsOpen)
  );
  const [settingsVisualOpen, setSettingsVisualOpen] = createSignal(
    Boolean(props.defaultSettingsOpen)
  );
  const settingsPanelId = `${createUniqueId()}-settings-panel`;
  const [displayBusy, setDisplayBusy] = createSignal(
    (props.status === 'busy' || props.activeTasks.length > 0) &&
      (props.status === 'online' || props.status === 'busy')
  );

  const [exitTick, setExitTick] = createSignal(0);

  let busyDwellTimer: ReturnType<typeof setTimeout> | undefined;
  let settingsCloseTimer: ReturnType<typeof setTimeout> | undefined;
  let settingsOpenRaf1: number | undefined;
  let settingsOpenRaf2: number | undefined;

  const rowCache = new Map<string, FeedRowHandle>();
  let prevActiveKeyToSlotId = new Map<string, string>();
  let activeSlotOrder: string[] = [];
  let prevPrimaryFinishedIds = new Set<string>();
  const exitingMap = new Map<string, FeedRowHandle>();
  const enterTimers = new Map<string, ReturnType<typeof setTimeout>>();
  const enterRafs = new Map<string, number>();
  const exitTimers = new Map<string, ReturnType<typeof setTimeout>>();
  const fastFinishTimers = new Map<string, ReturnType<typeof setTimeout>>();
  const fastFinishPending = new Map<string, UnifiedFeedItem>();
  const settleTimers = new Map<string, ReturnType<typeof setTimeout>>();
  const activeFirstSeenAt = new Map<string, number>();
  let hasInitialFeedMount = false;

  const cancelRowEnter = (slotId: string) => {
    const timer = enterTimers.get(slotId);
    if (timer !== undefined) {
      clearTimeout(timer);
      enterTimers.delete(slotId);
    }
    const raf = enterRafs.get(slotId);
    if (raf !== undefined) {
      if (typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(raf);
      }
      enterRafs.delete(slotId);
    }
  };

  const cancelRowExit = (slotId: string) => {
    const timer = exitTimers.get(slotId);
    if (timer !== undefined) {
      clearTimeout(timer);
      exitTimers.delete(slotId);
    }
  };

  const cancelFastFinish = (slotId: string) => {
    const timer = fastFinishTimers.get(slotId);
    if (timer !== undefined) {
      clearTimeout(timer);
      fastFinishTimers.delete(slotId);
    }
    fastFinishPending.delete(slotId);
  };

  const cancelRowSettle = (slotId: string) => {
    const timer = settleTimers.get(slotId);
    if (timer !== undefined) {
      clearTimeout(timer);
      settleTimers.delete(slotId);
    }
  };

  const triggerRowSettle = (
    handle: FeedRowHandle,
    status: 'completed' | 'failed'
  ) => {
    cancelRowSettle(handle.slotId);
    if (prefersReducedMotion()) {
      handle.setSettled(null);
      return;
    }
    handle.setSettled(status);
    const timer = setTimeout(() => {
      settleTimers.delete(handle.slotId);
      if (rowCache.get(handle.slotId) === handle) {
        handle.setSettled(null);
      }
    }, FEED_SETTLE_MS);
    settleTimers.set(handle.slotId, timer);
  };

  const clearFeedTimers = () => {
    for (const timer of enterTimers.values()) {
      clearTimeout(timer);
    }
    enterTimers.clear();
    if (typeof cancelAnimationFrame === 'function') {
      for (const raf of enterRafs.values()) {
        cancelAnimationFrame(raf);
      }
    }
    enterRafs.clear();
    for (const timer of exitTimers.values()) {
      clearTimeout(timer);
    }
    exitTimers.clear();
    for (const timer of fastFinishTimers.values()) {
      clearTimeout(timer);
    }
    fastFinishTimers.clear();
    fastFinishPending.clear();
    for (const timer of settleTimers.values()) {
      clearTimeout(timer);
    }
    settleTimers.clear();
    exitingMap.clear();
    activeFirstSeenAt.clear();
    prevPrimaryFinishedIds.clear();
  };

  const openOnNextFrame = (handle: FeedRowHandle, doubleFrame: boolean) => {
    if (typeof requestAnimationFrame !== 'function') {
      if (handle.phase() === 'entering') {
        handle.setPhase('open');
      }
      return;
    }
    const raf1 = requestAnimationFrame(() => {
      enterRafs.delete(handle.slotId);
      if (handle.phase() !== 'entering') {
        return;
      }
      if (!doubleFrame) {
        handle.setPhase('open');
        return;
      }
      const raf2 = requestAnimationFrame(() => {
        enterRafs.delete(handle.slotId);
        if (handle.phase() === 'entering') {
          handle.setPhase('open');
        }
      });
      enterRafs.set(handle.slotId, raf2);
    });
    enterRafs.set(handle.slotId, raf1);
  };

  const scheduleRowEnter = (handle: FeedRowHandle, burstIndex: number) => {
    cancelRowEnter(handle.slotId);
    if (prefersReducedMotion()) {
      handle.setPhase('open');
      return;
    }
    if (burstIndex <= 0) {
      openOnNextFrame(handle, true);
      return;
    }
    const cappedBurstIndex = Math.min(burstIndex, MAX_ENTER_STAGGER_SLOTS);
    const timer = setTimeout(() => {
      enterTimers.delete(handle.slotId);
      if (handle.phase() !== 'entering') {
        return;
      }
      openOnNextFrame(handle, false);
    }, cappedBurstIndex * FEED_ENTER_STAGGER_MS);
    enterTimers.set(handle.slotId, timer);
  };

  const clearBusyDwellTimer = () => {
    if (busyDwellTimer !== undefined) {
      clearTimeout(busyDwellTimer);
      busyDwellTimer = undefined;
    }
  };

  const clearSettingsTimers = () => {
    if (settingsCloseTimer !== undefined) {
      clearTimeout(settingsCloseTimer);
      settingsCloseTimer = undefined;
    }
    if (settingsOpenRaf1 !== undefined && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(settingsOpenRaf1);
      settingsOpenRaf1 = undefined;
    }
    if (settingsOpenRaf2 !== undefined && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(settingsOpenRaf2);
      settingsOpenRaf2 = undefined;
    }
  };

  onCleanup(() => {
    clearBusyDwellTimer();
    clearSettingsTimers();
    clearFeedTimers();
    rowCache.clear();
    prevActiveKeyToSlotId.clear();
    activeSlotOrder = [];
  });

  const handleSettingsToggleClick = (event: MouseEvent) => {
    event.preventDefault();
    clearSettingsTimers();
    if (settingsVisualOpen()) {
      setSettingsVisualOpen(false);
      if (prefersReducedMotion()) {
        setSettingsMountedOpen(false);
        return;
      }
      settingsCloseTimer = setTimeout(() => {
        settingsCloseTimer = undefined;
        setSettingsMountedOpen(false);
      }, COLLAPSE_DURATION_MS);
    } else {
      setSettingsMountedOpen(true);
      if (prefersReducedMotion() || typeof requestAnimationFrame !== 'function') {
        setSettingsVisualOpen(true);
        return;
      }
      settingsOpenRaf1 = requestAnimationFrame(() => {
        settingsOpenRaf1 = undefined;
        settingsOpenRaf2 = requestAnimationFrame(() => {
          settingsOpenRaf2 = undefined;
          setSettingsVisualOpen(true);
        });
      });
    }
  };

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

  const hasActiveTasks = createMemo(() => props.activeTasks.length > 0);
  const hasTimedRows = createMemo(
    () => props.activeTasks.length > 0 || (props.recentRuns?.length ?? 0) > 0
  );

  // Update live elapsed / relative timestamps only when the unified feed has rows
  createEffect(() => {
    if (!hasTimedRows()) {
      return;
    }
    setNowMs(Date.now());
    const intervalMs = hasActiveTasks() ? 250 : 1000;
    const timer = setInterval(() => {
      setNowMs(Date.now());
    }, intervalMs);
    onCleanup(() => clearInterval(timer));
  });

  let prevCompleted = props.completedCount;
  let prevTimestamp = Date.now();

  createEffect(() => {
    setUrlDraft(props.coordinatorUrl);
  });

  createEffect(() => {
    setTokenDraft(props.authToken ?? '');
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

  const unifiedFeed = createMemo(() => {
    exitTick();
    const isExpanded = showMoreRuns();
    const reducedMotion = prefersReducedMotion();
    const activeEntries = props.activeTasks;
    const recentEntries = props.recentRuns ?? [];

    const activeIds = new Set<string>();
    const activeKeys = new Set<string>();
    const nextActiveKeyToSlotId = new Map<string, string>();
    const claimedSlotIds = new Set<string>();
    const newlyCreatedIds = new Set<string>();

    const acquireHandle = (slotId: string, nextItem: UnifiedFeedItem): FeedRowHandle => {
      const existing = rowCache.get(slotId);
      if (existing) {
        const current = untrack(existing.item);
        if (nextItem.kind === 'active') {
          cancelFastFinish(slotId);
          cancelRowSettle(slotId);
          existing.setSettled(null);
          if (!activeFirstSeenAt.has(slotId)) {
            activeFirstSeenAt.set(
              slotId,
              Number.isFinite(nextItem.startedAt)
                ? Math.min(Date.now(), nextItem.startedAt)
                : Date.now()
            );
          }
          if (!sameFeedItem(current, nextItem)) {
            existing.setItem(nextItem);
          }
        } else if (current.kind === 'active' && !reducedMotion) {
          const startedAt = Number.isFinite(current.startedAt)
            ? current.startedAt
            : Date.now();
          const firstSeen = activeFirstSeenAt.get(slotId) ?? startedAt;
          const elapsed = Date.now() - Math.min(startedAt, firstSeen);
          const remaining = FAST_TASK_MIN_ACTIVE_MS - elapsed;
          if (remaining > 0) {
            fastFinishPending.set(slotId, nextItem);
            if (current.progress < 1) {
              existing.setItem({ ...current, progress: 1 });
            }
            if (!fastFinishTimers.has(slotId)) {
              const timer = setTimeout(() => {
                fastFinishTimers.delete(slotId);
                const pending = fastFinishPending.get(slotId);
                fastFinishPending.delete(slotId);
                activeFirstSeenAt.delete(slotId);
                if (pending && rowCache.get(slotId) === existing) {
                  existing.setItem(pending);
                  if (pending.kind === 'finished') {
                    triggerRowSettle(existing, pending.status);
                  }
                }
              }, remaining);
              fastFinishTimers.set(slotId, timer);
            }
          } else {
            cancelFastFinish(slotId);
            activeFirstSeenAt.delete(slotId);
            existing.setItem(nextItem);
            triggerRowSettle(existing, nextItem.status);
          }
        } else {
          cancelFastFinish(slotId);
          activeFirstSeenAt.delete(slotId);
          if (!sameFeedItem(current, nextItem)) {
            existing.setItem(nextItem);
          }
        }
        return existing;
      }

      if (nextItem.kind === 'active') {
        activeFirstSeenAt.set(
          slotId,
          Number.isFinite(nextItem.startedAt)
            ? Math.min(Date.now(), nextItem.startedAt)
            : Date.now()
        );
      }
      const [item, setItem] = createSignal<UnifiedFeedItem>(nextItem);
      const [phase, setPhase] = createSignal<FeedRowPhase>('open');
      const [slotIndex, setSlotIndex] = createSignal<number>(0);
      const [settled, setSettled] = createSignal<FeedRowSettled>(null);
      const handle: FeedRowHandle = {
        slotId,
        item,
        setItem,
        phase,
        setPhase,
        slotIndex,
        setSlotIndex,
        settled,
        setSettled
      };
      rowCache.set(slotId, handle);
      newlyCreatedIds.add(slotId);
      return handle;
    };

    const activeBySlotId = new Map<string, FeedRowHandle>();
    for (const entry of activeEntries) {
      const id = entry.task.id;
      if (activeIds.has(id)) {
        continue;
      }
      activeIds.add(id);
      activeKeys.add(entry.task.key);
      const slotId = id || `key:${entry.task.key}`;
      claimedSlotIds.add(slotId);
      if (!nextActiveKeyToSlotId.has(entry.task.key)) {
        nextActiveKeyToSlotId.set(entry.task.key, slotId);
      }
      activeBySlotId.set(
        slotId,
        acquireHandle(slotId, {
          kind: 'active',
          slotId,
          taskId: id,
          key: entry.task.key,
          progress: entry.progress,
          startedAt: entry.startedAt
        })
      );
    }

    let orderedActiveIds: string[] = [];
    if (activeBySlotId.size > 0) {
      const nextOrder: Array<string | null> = activeSlotOrder.map((slotId) =>
        activeBySlotId.has(slotId) ? slotId : null
      );
      const placed = new Set<string>();
      for (const slotId of nextOrder) {
        if (slotId !== null) {
          placed.add(slotId);
        }
      }
      for (const slotId of activeBySlotId.keys()) {
        if (placed.has(slotId)) {
          continue;
        }
        const vacantIdx = nextOrder.indexOf(null);
        if (vacantIdx !== -1) {
          nextOrder[vacantIdx] = slotId;
        } else {
          nextOrder.push(slotId);
        }
      }
      orderedActiveIds = nextOrder.filter((slotId): slotId is string => slotId !== null);
    }
    activeSlotOrder = orderedActiveIds;
    const activeHandles = orderedActiveIds.map((slotId) => activeBySlotId.get(slotId)!);

    const historyHandles: FeedRowHandle[] = [];
    const seenHistoryCounts = new Map<string, number>();
    for (const run of recentEntries) {
      if (run.taskId && activeIds.has(run.taskId)) {
        continue;
      }
      if (!run.taskId && activeKeys.has(run.key)) {
        continue;
      }

      let slotId: string;
      if (run.taskId) {
        slotId = run.taskId;
      } else {
        const previousActiveSlot = prevActiveKeyToSlotId.get(run.key);
        if (previousActiveSlot && !claimedSlotIds.has(previousActiveSlot)) {
          slotId = previousActiveSlot;
        } else {
          const baseKey = `run:${run.key}:${run.finishedAt}`;
          const count = seenHistoryCounts.get(baseKey) ?? 0;
          seenHistoryCounts.set(baseKey, count + 1);
          slotId = count === 0 ? baseKey : `${baseKey}:${count}`;
        }
      }

      if (claimedSlotIds.has(slotId)) {
        continue;
      }
      claimedSlotIds.add(slotId);

      historyHandles.push(
        acquireHandle(slotId, {
          kind: 'finished',
          slotId,
          ...(run.taskId ? { taskId: run.taskId } : {}),
          key: run.key,
          status: run.status,
          durationMs: run.durationMs,
          finishedAt: run.finishedAt
        })
      );
    }

    for (const cachedId of [...rowCache.keys()]) {
      if (!claimedSlotIds.has(cachedId)) {
        cancelRowEnter(cachedId);
        cancelRowExit(cachedId);
        cancelFastFinish(cachedId);
        cancelRowSettle(cachedId);
        exitingMap.delete(cachedId);
        activeFirstSeenAt.delete(cachedId);
        rowCache.delete(cachedId);
      }
    }
    prevActiveKeyToSlotId = nextActiveKeyToSlotId;

    const historySlots = Math.max(0, DEFAULT_VISIBLE_RUNS - activeHandles.length);
    const basePrimary = [...activeHandles, ...historyHandles.slice(0, historySlots)];
    const baseOverflow = historyHandles.slice(historySlots);
    const basePrimaryIds = new Set(basePrimary.map((h) => h.slotId));
    const baseOverflowMap = new Map(baseOverflow.map((h) => [h.slotId, h]));

    // Flush pending fast-finish holds for rows that already moved into overflow
    for (const [slotId, handle] of baseOverflowMap) {
      const pending = fastFinishPending.get(slotId);
      if (pending) {
        cancelFastFinish(slotId);
        cancelRowSettle(slotId);
        handle.setSettled(null);
        activeFirstSeenAt.delete(slotId);
        handle.setItem(pending);
      }
    }

    // Animate newly arriving rows in the primary visible list (after initial mount)
    if (hasInitialFeedMount && !reducedMotion) {
      let burstIndex = 0;
      for (const handle of basePrimary) {
        if (newlyCreatedIds.has(handle.slotId)) {
          handle.setPhase('entering');
          scheduleRowEnter(handle, burstIndex);
          burstIndex += 1;
        }
      }
    }

    // Reconcile deferred-exit rows when older finished rows age past DEFAULT_VISIBLE_RUNS
    if (reducedMotion || isExpanded) {
      for (const [slotId, handle] of exitingMap) {
        cancelRowExit(slotId);
        handle.setPhase('open');
      }
      exitingMap.clear();
    } else {
      for (const [slotId, handle] of [...exitingMap.entries()]) {
        if (basePrimaryIds.has(slotId)) {
          cancelRowExit(slotId);
          exitingMap.delete(slotId);
          handle.setPhase('open');
        } else if (!baseOverflowMap.has(slotId)) {
          cancelRowExit(slotId);
          exitingMap.delete(slotId);
        }
      }

      if (hasInitialFeedMount) {
        for (const prevSlotId of prevPrimaryFinishedIds) {
          const agedHandle = baseOverflowMap.get(prevSlotId);
          if (agedHandle && !exitingMap.has(prevSlotId)) {
            cancelRowEnter(prevSlotId);
            agedHandle.setPhase('exiting');
            exitingMap.set(prevSlotId, agedHandle);
            const timer = setTimeout(() => {
              exitTimers.delete(prevSlotId);
              if (exitingMap.delete(prevSlotId)) {
                agedHandle.setPhase('open');
                setExitTick((tick) => tick + 1);
              }
            }, FEED_EXIT_MS);
            exitTimers.set(prevSlotId, timer);
          }
        }
      }
    }

    prevPrimaryFinishedIds = new Set(
      basePrimary
        .filter((h) => untrack(h.item).kind === 'finished' || fastFinishPending.has(h.slotId))
        .map((h) => h.slotId)
    );
    hasInitialFeedMount = true;

    const primary = [...basePrimary, ...exitingMap.values()];
    primary.forEach((handle, idx) => {
      if (untrack(handle.slotIndex) !== idx) {
        handle.setSlotIndex(idx);
      }
    });
    const overflow = baseOverflow.filter((h) => !exitingMap.has(h.slotId));
    return { primary, overflow, visibleCount: basePrimary.length };
  }, undefined, {
    equals: (prev, next) =>
      prev.visibleCount === next.visibleCount &&
      sameHandleList(prev.primary, next.primary) &&
      sameHandleList(prev.overflow, next.overflow)
  });

  const feedListHeightPx = createMemo(() => {
    const count = unifiedFeed().visibleCount;
    if (count <= 0) {
      return 0;
    }
    return count * ROW_STRIDE_PX - ROW_GAP_PX;
  });

  createEffect(() => {
    if (unifiedFeed().overflow.length === 0 && showMoreRuns()) {
      setShowMoreRuns(false);
    }
  });

  const hasOverlays = () =>
    props.status === 'draining' ||
    props.status === 'reconnecting' ||
    showErrorBanner();

  const renderFeedRow = (handle: FeedRowHandle, isPrimary: boolean) => {
    const item = handle.item;
    const finishedItem = () => {
      const current = item();
      return current.kind === 'finished' ? current : null;
    };
    const isRowActive = () => item().kind === 'active';
    const isCompleted = () => finishedItem()?.status === 'completed';
    const progressPct = () => {
      const current = item();
      return current.kind === 'active' ? clampProgressPct(current.progress) : 0;
    };
    const barScaleX = () => {
      if (!isRowActive()) {
        return 1;
      }
      const pct = progressPct();
      return (pct === 0 ? 12 : Math.max(2, pct)) / 100;
    };
    const activeStatusLabel = () => {
      const current = item();
      if (current.kind !== 'active') {
        return '';
      }
      if (Number.isFinite(current.progress) && current.progress > 0) {
        return formatPercent(current.progress);
      }
      return formatElapsed(current.startedAt, nowMs());
    };

    return (
      <li
        class={isPrimary ? 'tg-feed-slot' : 'tg-feed-overflow-slot'}
        style={
          isPrimary
            ? { '--tg-slot-index': String(handle.slotIndex()) }
            : undefined
        }
        data-phase={handle.phase()}
        data-slot-index={isPrimary ? String(handle.slotIndex()) : undefined}
        data-row-state={
          isRowActive() ? 'active' : isCompleted() ? 'completed' : 'failed'
        }
        data-task-id={item().taskId}
        aria-hidden={handle.phase() === 'exiting' ? 'true' : undefined}
      >
        <div
          class={`tg-task-row relative flex h-[38px] items-center justify-between gap-3 overflow-hidden whitespace-nowrap rounded-lg border px-3 ${
            isRowActive()
              ? 'border-accent/25 bg-accent/[0.06]'
              : 'border-border/50 bg-surface/65'
          }`}
          data-settled={handle.settled() ?? undefined}
        >
          <div class="flex min-w-0 items-center gap-2">
            <Show
              when={isRowActive()}
              fallback={
                <>
                  <span
                    class={`tg-settle-badge inline-flex h-3 w-3 shrink-0 items-center justify-center ${
                      isCompleted() ? 'text-ok' : 'text-err'
                    }`}
                    aria-hidden="true"
                  >
                    <Show
                      when={isCompleted()}
                      fallback={
                        <svg
                          class="h-3 w-3"
                          viewBox="0 0 12 12"
                          fill="none"
                          stroke="currentColor"
                          stroke-width="1.75"
                          stroke-linecap="round"
                          stroke-linejoin="round"
                        >
                          <path class="tg-settle-cross-a" d="M3 3L9 9" />
                          <path class="tg-settle-cross-b" d="M9 3L3 9" />
                        </svg>
                      }
                    >
                      <svg
                        class="h-3 w-3"
                        viewBox="0 0 12 12"
                        fill="none"
                        stroke="currentColor"
                        stroke-width="1.75"
                        stroke-linecap="round"
                        stroke-linejoin="round"
                      >
                        <path
                          class="tg-settle-check"
                          d="M2.25 6.4L4.85 9L9.75 3.25"
                        />
                      </svg>
                    </Show>
                  </span>
                  <span class="sr-only">
                    {isCompleted() ? 'completed' : 'failed'}
                  </span>
                </>
              }
            >
              <span
                class="relative inline-flex h-3 w-3 shrink-0 items-center justify-center"
                aria-hidden="true"
              >
                <span class="absolute inline-flex h-2.5 w-2.5 animate-pulse-ring rounded-full bg-accent opacity-45" />
                <span class="relative inline-flex h-1.5 w-1.5 rounded-full bg-accent" />
              </span>
              <span class="sr-only">running</span>
            </Show>
            <span class="truncate text-xs font-medium text-ink">{item().key}</span>
          </div>

          <Show
            when={isRowActive()}
            fallback={
              <Show when={finishedItem()}>
                {(run) => (
                  <div class="tg-settle-meta flex shrink-0 items-center gap-1.5 text-[11px] text-dim tabular-nums">
                    <Show
                      when={
                        run().durationMs !== undefined &&
                        Number.isFinite(run().durationMs)
                      }
                    >
                      <span>{formatDuration(run().durationMs)}</span>
                      <span aria-hidden="true">·</span>
                    </Show>
                    <span>{formatRelativeTime(run().finishedAt, nowMs())}</span>
                  </div>
                )}
              </Show>
            }
          >
            <span class="shrink-0 text-[11px] font-medium text-accent tabular-nums">
              {activeStatusLabel()}
            </span>
          </Show>

          <Show when={isRowActive() || handle.settled() !== null}>
            <div
              class="tg-bar-track pointer-events-none absolute inset-x-0 bottom-0 h-[2px] overflow-hidden bg-border/40"
              role={isRowActive() ? 'progressbar' : undefined}
              aria-label={isRowActive() ? 'Task progress' : undefined}
              aria-valuemin={isRowActive() ? 0 : undefined}
              aria-valuemax={isRowActive() ? 100 : undefined}
              aria-valuenow={isRowActive() ? progressPct() : undefined}
              aria-hidden={!isRowActive() ? 'true' : undefined}
            >
              <div
                class={`tg-bar-fill tg-bar-smooth h-full w-full origin-left ${
                  isRowActive()
                    ? `bg-accent/85 ${progressPct() === 0 ? 'animate-pulse' : ''}`
                    : handle.settled() === 'failed'
                      ? 'bg-err/85'
                      : 'bg-ok/85'
                }`}
                style={{
                  transform: `scaleX(${barScaleX()})`
                }}
              />
            </div>
          </Show>
        </div>
      </li>
    );
  };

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
    if (props.wakeLockNeedsGesture && isSubscribed()) {
      return 'Tap to keep awake';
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
          role="status"
          aria-live="polite"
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

          <Show
            when={
              Boolean(props.onRunDemo) &&
              (props.completedCount === 0 || props.hasJobs === false) &&
              (props.status === 'idle' ||
                props.status === 'error' ||
                props.status === 'online')
            }
          >
            <button
              type="button"
              data-testid="run-demo-cta"
              disabled={props.demoBusy}
              class="inline-flex min-h-12 cursor-pointer items-center justify-center gap-2 rounded-xl border border-border-strong bg-elevated/80 px-5 py-3 text-sm font-medium text-ink transition-all duration-150 hover:border-accent/40 hover:bg-elevated active:scale-[0.985] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-55"
              onClick={() => props.onRunDemo?.()}
            >
              <svg
                class="h-3.5 w-3.5 shrink-0 text-accent"
                viewBox="0 0 16 16"
                fill="none"
                stroke="currentColor"
                stroke-width="1.75"
                stroke-linecap="round"
                stroke-linejoin="round"
                aria-hidden="true"
              >
                <path d="M8.5 1.5 3.5 9h4.5l-.5 5.5 5-7.5H8l.5-5.5Z" />
              </svg>
              <span>Run Demo Job</span>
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

        {/* Single unified, calm task feed (active tasks + recent completed/failed) */}
        <Show when={unifiedFeed().primary.length > 0 || unifiedFeed().overflow.length > 0}>
          <div class="mt-4 w-full max-w-md overflow-hidden rounded-xl border border-border/75 bg-subtle/40 text-left text-xs tabular-nums transition-colors duration-200">
            <div class="tg-feed-viewport p-1.5" data-testid="feed-viewport">
              <ol
                class="tg-feed-list"
                style={{ height: `${feedListHeightPx()}px` }}
                aria-label="Recent task runs"
                data-testid="recent-local-runs"
              >
                <For each={unifiedFeed().primary}>
                  {(handle) => renderFeedRow(handle, true)}
                </For>
              </ol>
            </div>

            <Show when={unifiedFeed().overflow.length > 0}>
              <div
                class="tg-collapse"
                data-open={showMoreRuns() ? 'true' : 'false'}
                aria-hidden={!showMoreRuns()}
                {...({ 'attr:inert': !showMoreRuns() ? '' : undefined } as Record<string, string | undefined>)}
              >
                <div class="tg-collapse-inner">
                  <ul
                    id="older-local-runs"
                    class="tg-feed-overflow-list max-h-[220px] space-y-1.5 overflow-y-auto overscroll-contain border-t border-border/60 p-1.5"
                    aria-label="Older task runs"
                  >
                    <For each={unifiedFeed().overflow}>
                      {(handle) => renderFeedRow(handle, false)}
                    </For>
                  </ul>
                </div>
              </div>
            </Show>

            <div
              class="h-8 w-full overflow-hidden border-t border-border/60"
              data-testid="feed-footer-slot"
            >
              <Show
                when={unifiedFeed().overflow.length > 0}
                fallback={
                  <div
                    class="flex h-full w-full select-none items-center justify-center text-[11px] font-medium text-dim/75"
                    aria-hidden="true"
                  >
                    {props.activeTasks.length > DEFAULT_VISIBLE_RUNS
                      ? `${props.activeTasks.length} active lanes · scroll for more`
                      : (props.recentRuns?.length ?? 0) > 0
                        ? 'Latest runs'
                        : 'Active runs'}
                  </div>
                }
              >
                <button
                  type="button"
                  data-testid="toggle-more-runs"
                  aria-expanded={showMoreRuns()}
                  aria-controls="older-local-runs"
                  onClick={() => setShowMoreRuns((open) => !open)}
                  class="flex h-full w-full cursor-pointer items-center justify-center bg-transparent text-[11px] font-medium text-dim transition-colors hover:bg-elevated/60 hover:text-muted focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent"
                >
                  {showMoreRuns()
                    ? 'Show less'
                    : `Show ${unifiedFeed().overflow.length} more`}
                </button>
              </Show>
            </div>
          </div>
        </Show>

        {/* Direct 1-tap HTTPS upgrade link on plain LAN HTTP */}
        <Show when={lanHttpsUrl()}>
          {(url) => (
            <a
              href={url()}
              class="mt-3 inline-flex max-w-full flex-wrap items-center justify-center gap-1.5 rounded-full border border-accent/25 bg-accent/10 px-3.5 py-1.5 text-xs text-muted transition-colors hover:border-accent/45 hover:bg-accent/15 hover:text-ink"
            >
              <span>Unlock WebGPU &amp; local cache:</span>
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
        </div>
      </Show>

      {/* Single collapsed disclosure for settings and live telemetry */}
      <details
        class="group mx-auto mt-6 w-full max-w-2xl border-t border-border pt-4"
        open={settingsMountedOpen() ? true : undefined}
        onToggle={(e) => {
          const isOpen = e.currentTarget.open;
          if (isOpen !== settingsMountedOpen()) {
            clearSettingsTimers();
            setSettingsMountedOpen(isOpen);
            setSettingsVisualOpen(isOpen);
          }
        }}
      >
        <summary
          onClick={handleSettingsToggleClick}
          aria-expanded={settingsVisualOpen()}
          aria-controls={settingsPanelId}
          class="flex cursor-pointer list-none items-center justify-between gap-3 rounded-lg px-1 py-1 text-xs font-medium text-muted transition-colors hover:text-ink [&::-webkit-details-marker]:hidden"
        >
          <span class="inline-flex items-center gap-2">
            <svg
              class={`h-3.5 w-3.5 text-dim transition-transform duration-200 ${
                settingsVisualOpen() ? 'rotate-90' : ''
              }`}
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

        <div
          id={settingsPanelId}
          class="tg-collapse"
          data-open={settingsVisualOpen() ? 'true' : 'false'}
          aria-hidden={!settingsVisualOpen()}
          {...({ 'attr:inert': !settingsVisualOpen() ? '' : undefined } as Record<string, string | undefined>)}
        >
          <div class="tg-collapse-inner">
            <div class="mt-4 space-y-4">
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
                      props.wakeLockNeedsGesture && isSubscribed()
                        ? 'bg-warn'
                        : props.wakeLockActive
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
                      ? props.wakeLockNeedsGesture && isSubscribed()
                        ? 'bg-warn'
                        : props.wakeLockActive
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
                  class="min-w-[72px] flex-1 bg-transparent px-1 py-0.5 text-base sm:text-xs text-ink placeholder:text-dim focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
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
                class="min-h-[38px] w-full rounded-lg border border-border bg-surface px-3 py-1.5 text-base sm:text-xs text-ink placeholder:text-dim focus:border-accent/50 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent"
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
              <div class="flex flex-col gap-2 sm:flex-row sm:items-center">
                <input
                  type="url"
                  value={urlDraft()}
                  placeholder="http://127.0.0.1:8765"
                  onInput={(e) => setUrlDraft(e.currentTarget.value)}
                  class="min-h-[38px] w-full min-w-0 rounded-lg border border-border bg-surface px-3 py-1.5 font-mono text-base text-ink placeholder:text-dim focus:border-accent/50 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent sm:flex-1 sm:text-xs"
                />
                <button
                  type="submit"
                  class="min-h-[38px] w-full shrink-0 cursor-pointer rounded-lg border border-border-strong bg-elevated px-3.5 py-1.5 text-xs font-semibold text-ink transition-colors hover:bg-surface sm:w-auto"
                >
                  Connect
                </button>
              </div>
            </form>

            <Show when={props.onAuthTokenApply}>
              <form
                class="flex flex-col gap-1.5 sm:col-span-2"
                onSubmit={(e) => {
                  e.preventDefault();
                  props.onAuthTokenApply?.(tokenDraft().trim());
                }}
              >
                <span class="text-[11px] font-medium uppercase tracking-wider text-dim">
                  Access Token (Optional)
                </span>
                <div class="flex flex-col gap-2 sm:flex-row sm:items-center">
                  <input
                    type="password"
                    aria-label="Access Token"
                    autocomplete="off"
                    value={tokenDraft()}
                    placeholder="Bearer token for protected coordinators"
                    onInput={(e) => setTokenDraft(e.currentTarget.value)}
                    class="min-h-[38px] w-full min-w-0 rounded-lg border border-border bg-surface px-3 py-1.5 font-mono text-base text-ink placeholder:text-dim focus:border-accent/50 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent sm:flex-1 sm:text-xs"
                  />
                  <button
                    type="submit"
                    class="min-h-[38px] w-full shrink-0 cursor-pointer rounded-lg border border-border-strong bg-elevated px-3.5 py-1.5 text-xs font-semibold text-ink transition-colors hover:bg-surface sm:w-auto"
                  >
                    Save Token
                  </button>
                </div>
              </form>
            </Show>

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
          </div>
        </div>
      </details>
    </section>
  );
}
