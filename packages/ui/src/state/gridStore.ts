import { createSignal } from 'solid-js';
import {
  GridClient,
  VolunteerNode,
  WakeLockManager,
  probeCapabilities,
  type ActivityEntry as EngineActivityEntry,
  type TelemetrySample,
  type VolunteerNodeSnapshot,
  type WakeLockState
} from '@tabgrid/engine';
import type {
  ClusterSnapshot,
  DeviceCapabilities,
  GridEvent,
  JobRecord,
  JobSpec,
  MetricsSnapshot,
  RunnerPerformanceTelemetry,
  TaskGoalTelemetry,
  TaskRecord,
  WorkerRecord
} from '@tabgrid/protocol';
import type { ActivityEntry, ActivityLevel } from '../components/ActivityFeed';
import type { ToastItem, ToastLevel } from '../components/ToastHost';
import type {
  ActiveTaskView,
  NodeLifecycleState,
  RecentRunView
} from '../components/VolunteerHero';
import {
  installGlobalErrorCapture,
  normalizeDiagnosticsResponse,
  reportClientDiagnostic,
  type DiagnosticEvent
} from '../utils/diagnostics';
import {
  buildDemoJobSpec,
  getDefaultDeviceName,
  parseTagsInput,
  type DemoJobKind
} from '../utils/format';
import {
  buildCacheBustedUrl,
  consumeAutoResubscribeFlag,
  markReloadPending,
  performSoftReload,
  shouldHandleReloadEvent,
  stripCacheBustParam,
  type TabgridRuntimeWindow
} from '../utils/reload_control';

export type MetricsRange = '1h' | '24h' | '7d' | 'all';
export type ThemeMode = 'dark' | 'light';

export interface LocalRunEntry extends RecentRunView {
  taskId?: string;
}

const MAX_ACTIVITY_ENTRIES = 200;
const MAX_RECENT_LOCAL_RUNS = 15;
const MAX_TOASTS = 5;
const STORAGE_KEY_NAME = 'tabgrid.deviceName';
const STORAGE_KEY_TAGS = 'tabgrid.tags';
const STORAGE_KEY_CONCURRENCY = 'tabgrid.concurrency';
const STORAGE_KEY_URL = 'tabgrid.coordinatorUrl';
const STORAGE_KEY_THEME = 'tabgrid.theme';
const STORAGE_KEY_WORKER_ID = 'tabgrid.deviceWorkerId';

function mintDeviceWorkerId(): string {
  try {
    if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
      return `wrk_${crypto.randomUUID()}`;
    }
  } catch {
    // Fallback when crypto.randomUUID is unavailable.
  }
  const rand = Math.random().toString(36).slice(2, 10);
  return `wrk_${Date.now().toString(36)}_${rand}`;
}

function getOrCreateDeviceWorkerId(): string {
  const existing = safeStorageGet(STORAGE_KEY_WORKER_ID)?.trim();
  if (existing) {
    return existing;
  }
  const created = mintDeviceWorkerId();
  safeStorageSet(STORAGE_KEY_WORKER_ID, created);
  return created;
}

function safeStorageGet(key: string): string | null {
  try {
    return typeof window !== 'undefined' ? window.localStorage.getItem(key) : null;
  } catch {
    return null;
  }
}

function safeStorageSet(key: string, value: string): void {
  try {
    if (typeof window !== 'undefined') {
      window.localStorage.setItem(key, value);
    }
  } catch {
    // Ignore storage quota or private-mode errors.
  }
}

function validateCoordinatorUrl(rawUrl: string): string | null {
  const trimmed = rawUrl.trim();
  if (!trimmed || /[\x00-\x1f\x7f\s]/.test(trimmed)) {
    return null;
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return null;
    }
    const cleanPath = parsed.pathname.replace(/\/+$/, '');
    return `${parsed.origin}${cleanPath}`;
  } catch {
    return null;
  }
}

function getDefaultCoordinatorUrl(): string {
  const saved = safeStorageGet(STORAGE_KEY_URL);
  if (saved) {
    const validated = validateCoordinatorUrl(saved);
    if (validated) {
      return validated;
    }
  }
  if (typeof window !== 'undefined' && window.location?.origin) {
    return window.location.origin.replace(/\/+$/, '');
  }
  return 'http://127.0.0.1:8765';
}

function getInitialTheme(): ThemeMode {
  const saved = safeStorageGet(STORAGE_KEY_THEME);
  if (saved === 'light' || saved === 'dark') {
    return saved;
  }
  try {
    if (
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-color-scheme: light)').matches
    ) {
      return 'light';
    }
  } catch {
    // Ignore matchMedia errors in non-browser environments.
  }
  return 'dark';
}

function syncThemeToDom(mode: ThemeMode): void {
  try {
    if (typeof document !== 'undefined' && document.documentElement) {
      document.documentElement.dataset.theme = mode;
      const color = mode === 'light' ? '#f4f3ef' : '#090b10';
      const metas = document.querySelectorAll('meta[name="theme-color"]');
      for (const meta of metas) {
        meta.setAttribute('content', color);
      }
    }
  } catch {
    // Ignore DOM access errors in non-browser environments.
  }
}

type ExtendedVolunteerNode = VolunteerNode & {
  handleExternalEvent?: (ev: GridEvent) => void;
  setUseWakeLock?: (enabled: boolean) => void;
  setWorkerName?: (name: string) => void;
};

type ExtendedVolunteerNodeOptions = ConstructorParameters<typeof VolunteerNode>[0] & {
  externalEvents?: boolean;
  onWakeLockChange?: (state: { active: boolean; needsGesture: boolean }) => void;
};

type SnapshotWithHttps = ClusterSnapshot & {
  httpsUrl?: string | null;
};

function rangeToSince(range: MetricsRange, nowMs = Date.now()): number | undefined {
  switch (range) {
    case '1h':
      return nowMs - 3_600_000;
    case '24h':
      return nowMs - 86_400_000;
    case '7d':
      return nowMs - 7 * 86_400_000;
    case 'all':
    default:
      return undefined;
  }
}

function mapVolunteerState(snapshot: VolunteerNodeSnapshot): NodeLifecycleState {
  if (snapshot.state === 'running') {
    return snapshot.activeTasks.length > 0 ? 'busy' : 'online';
  }
  return snapshot.state;
}

function upsertById<T extends { id: string }>(list: T[], item: T): T[] {
  const idx = list.findIndex((existing) => existing.id === item.id);
  if (idx === -1) {
    return [item, ...list];
  }
  const next = list.slice();
  next[idx] = item;
  return next;
}

function isWakeLockSupported(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    'wakeLock' in navigator &&
    Boolean((navigator as { wakeLock?: unknown }).wakeLock)
  );
}

let activitySeq = 0;
let toastSeq = 0;

function makeActivity(
  level: ActivityLevel,
  source: string,
  message: string,
  timestamp = Date.now()
): ActivityEntry {
  activitySeq += 1;
  return {
    id: `act-${timestamp}-${activitySeq}`,
    timestamp,
    level,
    source,
    message
  };
}

export interface GridStoreOptions {
  initialCoordinatorUrl?: string;
  initialCapabilities?: DeviceCapabilities | null;
  initialTheme?: ThemeMode;
  autoInit?: boolean;
  navigateTo?: (url: string) => void;
  softReload?: () => Promise<boolean>;
  reloadDrainTimeoutMs?: number;
}

const DEFAULT_RELOAD_DRAIN_TIMEOUT_MS = 3_000;
const STUCK_HEALTH_POLL_INTERVAL_MS = 10_000;
const SUBSCRIBE_STUCK_TIMEOUT_MS = 20_000;

type GridStoreRuntimeWindow = TabgridRuntimeWindow & {
  __TABGRID_SOFT_RELOAD_AUTORESUBSCRIBE__?: boolean;
};

function getRuntimeWindow(): GridStoreRuntimeWindow | null {
  return typeof window !== 'undefined' ? (window as GridStoreRuntimeWindow) : null;
}

function setSoftReloadAutoResubscribe(active: boolean): void {
  const win = getRuntimeWindow();
  if (!win) {
    return;
  }
  if (active) {
    win.__TABGRID_SOFT_RELOAD_AUTORESUBSCRIBE__ = true;
  } else {
    delete win.__TABGRID_SOFT_RELOAD_AUTORESUBSCRIBE__;
  }
}

function consumeSoftReloadAutoResubscribe(): boolean {
  const win = getRuntimeWindow();
  if (!win) {
    return false;
  }
  const active = Boolean(win.__TABGRID_SOFT_RELOAD_AUTORESUBSCRIBE__);
  if ('__TABGRID_SOFT_RELOAD_AUTORESUBSCRIBE__' in win) {
    delete win.__TABGRID_SOFT_RELOAD_AUTORESUBSCRIBE__;
  }
  return active;
}

function getOrCreatePersistentWakeLockManager(): WakeLockManager {
  const win = getRuntimeWindow();
  if (win) {
    const existing = win.__TABGRID_PERSISTENT_WAKELOCK__;
    if (existing instanceof WakeLockManager) {
      return existing;
    }
    const created = new WakeLockManager();
    win.__TABGRID_PERSISTENT_WAKELOCK__ = created;
    return created;
  }
  return new WakeLockManager();
}

function isSoftReloadActive(): boolean {
  return Boolean(getRuntimeWindow()?.__TABGRID_SOFT_RELOAD_ACTIVE__);
}

function setSoftReloadActive(active: boolean): void {
  const win = getRuntimeWindow();
  if (!win) {
    return;
  }
  if (active) {
    win.__TABGRID_SOFT_RELOAD_ACTIVE__ = true;
  } else {
    delete win.__TABGRID_SOFT_RELOAD_ACTIVE__;
  }
}

function getAppDispose(): (() => void) | undefined {
  const fn = getRuntimeWindow()?.__TABGRID_APP_DISPOSE__;
  return typeof fn === 'function' ? fn : undefined;
}

function callBootOk(buildVersion?: string): void {
  try {
    getRuntimeWindow()?.__TABGRID_BOOT_OK__?.(buildVersion);
  } catch {
    // Ignore watchdog hook errors.
  }
}

function callBootFail(phase: string, message: string, stack?: string): void {
  try {
    getRuntimeWindow()?.__TABGRID_BOOT_FAIL__?.(phase, message, stack);
  } catch {
    // Ignore watchdog hook errors.
  }
}

export function createGridStore(options: GridStoreOptions = {}) {
  const initialUrl = (
    options.initialCoordinatorUrl ?? getDefaultCoordinatorUrl()
  ).replace(/\/+$/, '');

  const initialTheme: ThemeMode = options.initialTheme ?? getInitialTheme();
  syncThemeToDom(initialTheme);

  const savedConcurrencyRaw = Number(safeStorageGet(STORAGE_KEY_CONCURRENCY) ?? '2');
  const initialConcurrency =
    Number.isFinite(savedConcurrencyRaw) && savedConcurrencyRaw >= 1
      ? Math.min(8, Math.floor(savedConcurrencyRaw))
      : 2;
  const stableDeviceWorkerId = getOrCreateDeviceWorkerId();

  const [capabilities, setCapabilities] = createSignal<DeviceCapabilities | null>(
    options.initialCapabilities ?? null
  );
  const [probing, setProbing] = createSignal(false);
  const [benchmarking, setBenchmarking] = createSignal(false);
  const [nodeStatus, setNodeStatusRaw] = createSignal<NodeLifecycleState>('idle');
  const [workerId, setWorkerId] = createSignal<string | null>(null);
  const [deviceName, setDeviceNameSignal] = createSignal(
    safeStorageGet(STORAGE_KEY_NAME) ?? ''
  );
  const [concurrency, setConcurrencySignal] = createSignal(initialConcurrency);
  const wakeLockManager = getOrCreatePersistentWakeLockManager();
  const initialWakeLockState: WakeLockState =
    typeof wakeLockManager.getState === 'function'
      ? wakeLockManager.getState()
      : { active: wakeLockManager.isActive(), needsGesture: false };
  const [wakeLockEnabled, setWakeLockEnabledSignal] = createSignal(true);
  const [wakeLockActive, setWakeLockActive] = createSignal(initialWakeLockState.active);
  const [wakeLockNeedsGesture, setWakeLockNeedsGesture] = createSignal(
    initialWakeLockState.needsGesture
  );
  const [tagsInput, setTagsInputSignal] = createSignal(
    safeStorageGet(STORAGE_KEY_TAGS) ?? ''
  );
  const [coordinatorUrl, setCoordinatorUrl] = createSignal(initialUrl);
  const [serverHttpsUrl, setServerHttpsUrl] = createSignal<string | null>(null);
  const [sseConnected, setSseConnected] = createSignal(false);

  const [workers, setWorkers] = createSignal<WorkerRecord[]>([]);
  const [jobs, setJobs] = createSignal<JobRecord[]>([]);
  const [activeTasks, setActiveTasks] = createSignal<ActiveTaskView[]>([]);
  const [recentLocalRuns, setRecentLocalRuns] = createSignal<LocalRunEntry[]>([]);
  const [completedCount, setCompletedCount] = createSignal(0);
  const [failedCount, setFailedCount] = createSignal(0);
  const [avgDurationMs, setAvgDurationMs] = createSignal<number | null>(null);
  const [telemetrySamples, setTelemetrySamples] = createSignal<TelemetrySample[]>([]);
  const [reconnectAttempts, setReconnectAttempts] = createSignal(0);
  const [lastTelemetry, setLastTelemetry] = createSignal<RunnerPerformanceTelemetry | null>(null);
  const [lastGoal, setLastGoal] = createSignal<TaskGoalTelemetry | null>(null);
  const [diagnostics, setDiagnostics] = createSignal<DiagnosticEvent[]>([]);
  const [errorMessage, setErrorMessage] = createSignal<string | null>(null);
  const [jobActionBusy, setJobActionBusy] = createSignal(false);
  const [activity, setActivity] = createSignal<ActivityEntry[]>([]);

  // Observability metrics state
  const [metrics, setMetrics] = createSignal<MetricsSnapshot | null>(null);
  const [metricsLoading, setMetricsLoading] = createSignal(false);
  const [metricsError, setMetricsError] = createSignal<string | null>(null);
  const [metricsRange, setMetricsRangeSignal] = createSignal<MetricsRange>('24h');
  const [selectedMetricsWorkerId, setSelectedMetricsWorkerIdSignal] =
    createSignal<string | null>(null);

  // Theme state
  const [theme, setThemeSignal] = createSignal<ThemeMode>(initialTheme);

  // Toast notifications state
  const [toasts, setToasts] = createSignal<ToastItem[]>([]);
  const toastTimers = new Map<string, ReturnType<typeof setTimeout>>();

  let preservingWakeLockForSoftReload = false;
  const wakeLockUnsubs: Array<() => void> = [];

  function shouldPreserveWakeLock(): boolean {
    return preservingWakeLockForSoftReload || isSoftReloadActive();
  }

  const nodeWakeLock = {
    enable: () => wakeLockManager.enable(),
    disable: () => {
      if (shouldPreserveWakeLock()) {
        return Promise.resolve();
      }
      return wakeLockManager.disable();
    },
    isActive: () => wakeLockManager.isActive(),
    getNeedsGesture: () =>
      typeof wakeLockManager.getNeedsGesture === 'function'
        ? wakeLockManager.getNeedsGesture()
        : false,
    getState: (): WakeLockState =>
      typeof wakeLockManager.getState === 'function'
        ? wakeLockManager.getState()
        : { active: wakeLockManager.isActive(), needsGesture: false },
    onStateChange: (listener: (state: WakeLockState) => void) => {
      if (typeof wakeLockManager.onStateChange !== 'function') {
        return () => {};
      }
      const unsub = wakeLockManager.onStateChange(listener);
      wakeLockUnsubs.push(unsub);
      return () => {
        const idx = wakeLockUnsubs.indexOf(unsub);
        if (idx >= 0) {
          wakeLockUnsubs.splice(idx, 1);
        }
        unsub();
      };
    }
  } as unknown as WakeLockManager;

  let client = new GridClient(initialUrl);
  let node: ExtendedVolunteerNode | null = null;
  let drainingNode: ExtendedVolunteerNode | null = null;
  const nodeUnsubscribes = new Map<ExtendedVolunteerNode, () => void>();
  const taskMetaById = new Map<string, { key: string; executor: string }>();
  let unsubscribeSse: (() => void) | null = null;
  let cleanupErrorCapture: (() => void) | null = null;
  let lastReportedNodeError: string | null = null;
  let sseSnapshotReceived = false;
  let metricsInitialized = false;
  let disposed = false;
  let metricsRequestSeq = 0;
  let diagnosticsRequestSeq = 0;
  let feedSeq = 0;
  let wakeLockSeq = 0;
  let bootCompleted = false;
  let knownBuildVersion: string | undefined;
  let isReloading = false;
  let shouldAutoResubscribe = false;
  let autoResubscribeDone = false;
  let autoResubscribeCancelled = false;
  let switchingCoordinator = false;
  let switchSeq = 0;
  let initialProbePromise: Promise<void> | null = null;
  let healthPollTimer: ReturnType<typeof setInterval> | null = null;
  let healthPollInFlight = false;
  let subscribeStuckTimer: ReturnType<typeof setTimeout> | null = null;
  let subscribeStuckReported = false;
  const reloadDrainTimeoutMs = options.reloadDrainTimeoutMs ?? DEFAULT_RELOAD_DRAIN_TIMEOUT_MS;

  function stopHealthPollTimer(): void {
    if (healthPollTimer !== null) {
      clearInterval(healthPollTimer);
      healthPollTimer = null;
    }
  }

  function stopSubscribeStuckTimer(): void {
    if (subscribeStuckTimer !== null) {
      clearTimeout(subscribeStuckTimer);
      subscribeStuckTimer = null;
    }
    subscribeStuckReported = false;
  }

  async function checkBuildVersionWhileStuck(): Promise<void> {
    if (disposed || isReloading || healthPollInFlight) {
      return;
    }
    const status = nodeStatus();
    if (status !== 'subscribing' && status !== 'error') {
      stopHealthPollTimer();
      return;
    }
    if (typeof fetch !== 'function') {
      return;
    }
    const polledUrl = coordinatorUrl();
    healthPollInFlight = true;
    try {
      const res = await fetch(`${polledUrl}/api/health?_t=${Date.now()}`, {
        cache: 'no-store'
      });
      if (!res.ok || disposed || isReloading || coordinatorUrl() !== polledUrl) {
        return;
      }
      const data = (await res.json().catch(() => null)) as { buildVersion?: unknown } | null;
      if (disposed || isReloading || coordinatorUrl() !== polledUrl) {
        return;
      }
      const currentStatus = nodeStatus();
      if (currentStatus !== 'subscribing' && currentStatus !== 'error') {
        return;
      }
      const nextVersion =
        typeof data?.buildVersion === 'string' && data.buildVersion.trim().length > 0
          ? data.buildVersion.trim()
          : undefined;
      if (!nextVersion) {
        return;
      }
      if (knownBuildVersion && nextVersion !== knownBuildVersion) {
        const forceAutoResubscribe = currentStatus === 'subscribing' || shouldAutoResubscribe;
        void triggerGracefulReload(
          `update-during-subscribing: ${knownBuildVersion} -> ${nextVersion}`,
          { forceAutoResubscribe }
        );
      } else if (!knownBuildVersion) {
        knownBuildVersion = nextVersion;
      }
    } catch {
      // Ignore transient health poll failures; next interval will retry.
    } finally {
      healthPollInFlight = false;
    }
  }

  function syncSafeguardTimers(status: NodeLifecycleState): void {
    if (disposed) {
      stopHealthPollTimer();
      stopSubscribeStuckTimer();
      return;
    }

    if (status === 'subscribing' || status === 'error') {
      if (healthPollTimer === null) {
        healthPollTimer = setInterval(() => {
          void checkBuildVersionWhileStuck();
        }, STUCK_HEALTH_POLL_INTERVAL_MS);
      }
    } else {
      stopHealthPollTimer();
    }

    if (status === 'subscribing') {
      if (subscribeStuckTimer === null && !subscribeStuckReported) {
        subscribeStuckTimer = setTimeout(() => {
          subscribeStuckTimer = null;
          if (disposed || subscribeStuckReported || nodeStatus() !== 'subscribing') {
            return;
          }
          subscribeStuckReported = true;
          pushActivity('error', 'worker', 'Subscribe timed out after 20s');
          reportClientDiagnostic(coordinatorUrl(), {
            source: 'engine',
            level: 'error',
            category: 'worker_error',
            message: 'Subscribe timed out after 20s',
            ...(workerId() ? { workerId: workerId()! } : {})
          });
        }, SUBSCRIBE_STUCK_TIMEOUT_MS);
      }
    } else {
      stopSubscribeStuckTimer();
    }
  }

  function setNodeStatus(next: NodeLifecycleState): void {
    setNodeStatusRaw(next);
    syncSafeguardTimers(next);
  }
  const navigateTo =
    options.navigateTo ??
    ((url: string) => {
      if (typeof window !== 'undefined' && window.location?.replace) {
        window.location.replace(url);
      }
    });

  function unsubscribeNodeInstance(target: ExtendedVolunteerNode) {
    const unsub = nodeUnsubscribes.get(target);
    if (unsub) {
      nodeUnsubscribes.delete(target);
      unsub();
    }
  }

  function recordLocalRun(entry: EngineActivityEntry) {
    if (!entry.taskId) {
      return;
    }
    let status: 'completed' | 'failed' | null = null;
    if (entry.level === 'success' && entry.message.startsWith('Completed task ')) {
      status = 'completed';
    } else if (
      entry.level === 'error' &&
      (entry.message.startsWith('Task "') ||
        entry.message.startsWith('Failed to submit result for task "'))
    ) {
      status = 'failed';
    }
    if (!status) {
      return;
    }
    const meta = taskMetaById.get(entry.taskId);
    taskMetaById.delete(entry.taskId);
    const quotedKeyMatch = entry.message.match(/"([^"]+)"/);
    const key = meta?.key ?? quotedKeyMatch?.[1] ?? entry.taskId.slice(0, 12);
    const executor = meta?.executor ?? 'task';
    const nextRun: LocalRunEntry = {
      taskId: entry.taskId,
      key,
      executor,
      status,
      ...(typeof entry.durationMs === 'number' && Number.isFinite(entry.durationMs)
        ? { durationMs: entry.durationMs }
        : {}),
      finishedAt: entry.timestamp
    };
    setRecentLocalRuns((prev) => [nextRun, ...prev].slice(0, MAX_RECENT_LOCAL_RUNS));
  }

  const wakeLockSupported = isWakeLockSupported();

  function dismissToast(id: string) {
    const existingTimer = toastTimers.get(id);
    if (existingTimer !== undefined) {
      clearTimeout(existingTimer);
      toastTimers.delete(id);
    }
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }

  function pushToast(
    level: ToastLevel,
    message: string,
    opts: { title?: string; durationMs?: number } = {}
  ): string {
    toastSeq += 1;
    const timestamp = Date.now();
    const id = `toast-${timestamp}-${toastSeq}`;
    const durationMs =
      opts.durationMs !== undefined
        ? opts.durationMs
        : level === 'error'
          ? 6500
          : 4500;
    const item: ToastItem = {
      id,
      level,
      message,
      timestamp,
      durationMs,
      ...(opts.title !== undefined ? { title: opts.title } : {})
    };

    setToasts((prev) => {
      const next = [...prev, item];
      if (next.length > MAX_TOASTS) {
        const dropped = next.splice(0, next.length - MAX_TOASTS);
        for (const removed of dropped) {
          const t = toastTimers.get(removed.id);
          if (t !== undefined) {
            clearTimeout(t);
            toastTimers.delete(removed.id);
          }
        }
      }
      return next;
    });

    if (durationMs > 0 && !disposed) {
      const timer = setTimeout(() => {
        dismissToast(id);
      }, durationMs);
      toastTimers.set(id, timer);
    }

    return id;
  }

  function clearAllToastTimers() {
    for (const timer of toastTimers.values()) {
      clearTimeout(timer);
    }
    toastTimers.clear();
  }

  function setTheme(next: ThemeMode) {
    setThemeSignal(next);
    safeStorageSet(STORAGE_KEY_THEME, next);
    syncThemeToDom(next);
  }

  function toggleTheme() {
    setTheme(theme() === 'dark' ? 'light' : 'dark');
  }

  function pushActivity(
    level: ActivityLevel,
    source: string,
    message: string,
    timestamp?: number
  ) {
    const entry = makeActivity(level, source, message, timestamp);
    setActivity((prev) => [entry, ...prev].slice(0, MAX_ACTIVITY_ENTRIES));
  }

  async function fetchMetrics(override?: {
    range?: MetricsRange;
    workerId?: string | null;
  }): Promise<void> {
    metricsInitialized = true;
    const range = override?.range ?? metricsRange();
    const workerFilter =
      override && 'workerId' in override ? override.workerId ?? null : null;

    const params = new URLSearchParams();
    const since = rangeToSince(range);
    if (since !== undefined) {
      params.set('since', String(since));
    }
    if (workerFilter) {
      params.set('workerId', workerFilter);
    }

    const query = params.toString();
    const url = `${coordinatorUrl()}/api/metrics${query ? `?${query}` : ''}`;
    const reqId = ++metricsRequestSeq;

    setMetricsLoading(true);
    setMetricsError(null);
    try {
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`Failed to fetch metrics (HTTP ${res.status})`);
      }
      const data = (await res.json()) as MetricsSnapshot;
      if (!disposed && reqId === metricsRequestSeq) {
        setMetrics(data);
      }
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Failed to fetch metrics';
      if (!disposed && reqId === metricsRequestSeq) {
        setMetricsError(msg);
        pushActivity('warn', 'metrics', msg);
        reportClientDiagnostic(coordinatorUrl(), {
          source: 'ui',
          level: 'warn',
          category: 'metrics.fetch',
          message: msg,
          workerId: workerId() ?? undefined
        });
      }
    } finally {
      if (!disposed && reqId === metricsRequestSeq) {
        setMetricsLoading(false);
      }
    }
  }

  async function fetchDiagnostics(): Promise<void> {
    const reqId = ++diagnosticsRequestSeq;
    try {
      const res = await fetch(`${coordinatorUrl()}/api/diagnostics?limit=50`);
      if (!res.ok) {
        return;
      }
      const data = await res.json();
      if (!disposed && reqId === diagnosticsRequestSeq) {
        setDiagnostics(normalizeDiagnosticsResponse(data));
      }
    } catch {
      // Gracefully ignore missing diagnostics endpoint in older coordinators or offline mode.
    }
  }

  function setMetricsRange(range: MetricsRange) {
    setMetricsRangeSignal(range);
    void fetchMetrics({ range });
  }

  function setSelectedMetricsWorkerId(nextWorkerId: string | null) {
    const normalized = nextWorkerId && nextWorkerId.trim().length > 0 ? nextWorkerId.trim() : null;
    setSelectedMetricsWorkerIdSignal(normalized);
  }

  function applyClusterSnapshot(snapshot: ClusterSnapshot) {
    setWorkers(snapshot.workers ?? []);
    setJobs(snapshot.jobs ?? []);
    const maybeHttpsUrl = (snapshot as SnapshotWithHttps).httpsUrl;
    if (typeof maybeHttpsUrl === 'string' && maybeHttpsUrl.trim().length > 0) {
      const validated = validateCoordinatorUrl(maybeHttpsUrl);
      if (validated && validated.startsWith('https://')) {
        setServerHttpsUrl(validated);
      } else {
        setServerHttpsUrl(null);
      }
    } else {
      setServerHttpsUrl(null);
    }
  }

  async function triggerGracefulReload(
    reason?: string,
    opts?: { forceAutoResubscribe?: boolean }
  ): Promise<void> {
    if (isReloading || disposed) {
      return;
    }
    isReloading = true;
    stopHealthPollTimer();
    stopSubscribeStuckTimer();

    const isUserDraining = drainingNode !== null && node === null;
    const targetNode = node ?? drainingNode;
    const status = nodeStatus();
    const nodeState = targetNode?.getState?.();
    const wasSubscribed =
      !isUserDraining &&
      (Boolean(opts?.forceAutoResubscribe) ||
        (status !== 'idle' && status !== 'error') ||
        (Boolean(node) && nodeState !== 'idle' && nodeState !== 'error'));

    const shouldTrySoftReload =
      typeof options.softReload === 'function' ||
      (!options.navigateTo && typeof getAppDispose() === 'function');
    const preserveWakeLockForReload = shouldTrySoftReload && wasSubscribed;
    if (preserveWakeLockForReload) {
      preservingWakeLockForSoftReload = true;
      setSoftReloadActive(true);
      setSoftReloadAutoResubscribe(true);
    } else {
      setSoftReloadAutoResubscribe(false);
    }

    markReloadPending({
      wasSubscribed,
      buildVersion: knownBuildVersion
    });

    pushActivity(
      'info',
      'coordinator',
      reason ? `Reloading for update (${reason})...` : 'Reloading for updated build...'
    );

    if ((wasSubscribed || isUserDraining) && targetNode) {
      let timer: ReturnType<typeof setTimeout> | undefined;
      try {
        await Promise.race([
          targetNode.drainAndStop().catch(() => {}),
          new Promise<void>((resolve) => {
            timer = setTimeout(resolve, reloadDrainTimeoutMs);
          })
        ]);
      } finally {
        if (timer !== undefined) {
          clearTimeout(timer);
        }
      }
    }

    if (disposed) {
      if (preserveWakeLockForReload) {
        setSoftReloadActive(false);
        setSoftReloadAutoResubscribe(false);
      }
      return;
    }

    const currentHref =
      typeof window !== 'undefined' && window.location?.href
        ? window.location.href
        : `${coordinatorUrl()}/`;

    if (shouldTrySoftReload) {
      const softReloadFn =
        options.softReload ??
        (() =>
          performSoftReload({
            currentHref,
            disposeCurrentApp: () => {
              getAppDispose()?.();
            }
          }));
      let softReloadOk = false;
      try {
        softReloadOk = await softReloadFn();
      } catch {
        softReloadOk = false;
      } finally {
        if (preserveWakeLockForReload) {
          setSoftReloadActive(false);
        }
      }
      if (softReloadOk) {
        return;
      }
      if (preserveWakeLockForReload) {
        setSoftReloadAutoResubscribe(false);
      }
    }

    navigateTo(buildCacheBustedUrl(currentHref));
  }

  function handleSnapshotSuccess(snapshot: ClusterSnapshot): void {
    applyClusterSnapshot(snapshot);
    const snapVersion =
      typeof snapshot.buildVersion === 'string' && snapshot.buildVersion.trim().length > 0
        ? snapshot.buildVersion.trim()
        : undefined;

    if (!bootCompleted) {
      bootCompleted = true;
      knownBuildVersion = snapVersion;
      callBootOk(snapVersion);
      if (shouldAutoResubscribe && !autoResubscribeDone) {
        autoResubscribeDone = true;
        shouldAutoResubscribe = false;
        if (initialProbePromise) {
          void initialProbePromise.finally(() => {
            if (!disposed && !autoResubscribeCancelled && nodeStatus() === 'idle') {
              void subscribe();
            }
          });
        } else if (!disposed && !autoResubscribeCancelled && nodeStatus() === 'idle') {
          void subscribe();
        }
      }
      return;
    }

    if (knownBuildVersion && snapVersion && snapVersion !== knownBuildVersion) {
      void triggerGracefulReload(
        `buildVersion changed from ${knownBuildVersion} to ${snapVersion}`
      );
    } else if (!knownBuildVersion && snapVersion) {
      knownBuildVersion = snapVersion;
    }
  }

  function handleGridEvent(event: GridEvent) {
    switch (event.type) {
      case 'snapshot':
        sseSnapshotReceived = true;
        handleSnapshotSuccess(event.data);
        break;
      case 'worker.reload':
        if (shouldHandleReloadEvent(event.data.workerId, workerId())) {
          void triggerGracefulReload(event.data.reason);
        }
        break;
      case 'worker.registered':
      case 'worker.updated':
        setWorkers((prev) => upsertById(prev, event.data));
        break;
      case 'worker.offline':
        setWorkers((prev) =>
          prev.map((w) =>
            w.id === event.data.workerId ? { ...w, status: 'offline' as const } : w
          )
        );
        pushActivity('warn', 'fleet', `Worker offline: ${event.data.workerId}`);
        break;
      case 'job.created':
        setJobs((prev) => upsertById(prev, event.data));
        pushActivity('info', 'jobs', `Job created: ${event.data.name}`);
        break;
      case 'job.updated':
        setJobs((prev) => upsertById(prev, event.data));
        break;
      case 'task.progress':
        setActiveTasks((prev) =>
          prev.map((entry) =>
            entry.task.id === event.data.taskId
              ? {
                  ...entry,
                  progress: event.data.progress,
                  message: event.data.message
                }
              : entry
          )
        );
        break;
      case 'task.checkpointed':
        setActiveTasks((prev) =>
          prev.map((entry) => {
            if (entry.task.id !== event.data.taskId) {
              return entry;
            }
            const currentSeq = entry.task.checkpoint?.seq ?? -1;
            if (event.data.seq <= currentSeq) {
              return entry;
            }
            return {
              ...entry,
              progress: Math.max(entry.progress, event.data.progress),
              message: event.data.stage ?? entry.message,
              task: {
                ...entry.task,
                checkpoint: {
                  taskId: event.data.taskId,
                  jobId: event.data.jobId,
                  workerId: event.data.workerId,
                  seq: event.data.seq,
                  progress: event.data.progress,
                  state: entry.task.checkpoint?.state ?? null,
                  ...(event.data.unitsDone !== undefined
                    ? { unitsDone: event.data.unitsDone }
                    : {}),
                  ...(event.data.unitsTotal !== undefined
                    ? { unitsTotal: event.data.unitsTotal }
                    : {}),
                  ...(event.data.stage !== undefined
                    ? { stage: event.data.stage }
                    : {}),
                  savedAt: event.timestamp
                }
              }
            };
          })
        );
        break;
      case 'worker.telemetry':
        setWorkers((prev) =>
          prev.map((w) =>
            w.id === event.data.workerId
              ? {
                  ...w,
                  telemetry: event.data.telemetry,
                  ...(event.data.goal !== undefined ? { goal: event.data.goal } : {}),
                  ...(event.data.activeTaskId !== undefined
                    ? { activeTaskId: event.data.activeTaskId }
                    : {})
                }
              : w
          )
        );
        if (workerId() && event.data.workerId === workerId()) {
          setLastTelemetry(event.data.telemetry);
          if (event.data.goal !== undefined) {
            setLastGoal(event.data.goal);
            if (event.data.activeTaskId) {
              setActiveTasks((prev) =>
                prev.map((entry) =>
                  entry.task.id === event.data.activeTaskId
                    ? { ...entry, task: { ...entry.task, goal: event.data.goal } }
                    : entry
                )
              );
            }
          }
        }
        break;
      case 'task.completed':
        pushActivity(
          'success',
          'task',
          `Task ${event.data.taskId.slice(0, 8)} completed on ${event.data.workerId.slice(0, 8)}`
        );
        break;
      case 'task.failed':
        pushActivity(
          event.data.requeued ? 'warn' : 'error',
          'task',
          `Task ${event.data.taskId.slice(0, 8)} failed: ${event.data.error}`
        );
        break;
      case 'task.requeued':
        pushActivity(
          'warn',
          'queue',
          `Task ${event.data.taskId.slice(0, 8)} requeued (${event.data.reason})`
        );
        break;
      case 'task.cancelled':
        pushActivity(
          'warn',
          'queue',
          `Task ${event.data.taskId.slice(0, 8)} cancelled`
        );
        break;
      default:
        break;
    }
    node?.handleExternalEvent?.(event);
  }

  function connectClusterFeed() {
    if (unsubscribeSse) {
      unsubscribeSse();
      unsubscribeSse = null;
    }
    const seq = ++feedSeq;
    sseSnapshotReceived = false;

    void client
      .getSnapshot()
      .then((snap) => {
        if (!disposed && seq === feedSeq && !sseSnapshotReceived) {
          handleSnapshotSuccess(snap);
        }
      })
      .catch((error: unknown) => {
        if (!disposed && seq === feedSeq) {
          const msg =
            error instanceof Error
              ? error.message
              : 'Coordinator snapshot unavailable';
          pushActivity(
            'warn',
            'coordinator',
            error instanceof Error
              ? `Snapshot unavailable: ${msg}`
              : 'Coordinator snapshot unavailable'
          );
          if (!bootCompleted && !sseSnapshotReceived) {
            callBootFail(
              'initial_connect',
              msg,
              error instanceof Error ? error.stack : undefined
            );
          }
        }
      });

    unsubscribeSse = client.subscribeEvents(
      (event) => {
        if (!disposed && seq === feedSeq) {
          handleGridEvent(event);
        }
      },
      (connected) => {
        if (!disposed && seq === feedSeq) {
          setSseConnected(connected);
        }
      }
    );
  }

  function syncNodeSnapshot(snapshot: VolunteerNodeSnapshot) {
    setNodeStatus(mapVolunteerState(snapshot));
    setWorkerId(snapshot.worker?.id ?? null);
    if (snapshot.capabilities) {
      setCapabilities(snapshot.capabilities);
    }
    setWakeLockActive(snapshot.wakeLockActive);
    setCompletedCount(snapshot.telemetry.completed);
    setFailedCount(snapshot.telemetry.failed);
    setAvgDurationMs(
      snapshot.telemetry.completed > 0 || snapshot.telemetry.failed > 0
        ? snapshot.telemetry.avgMs
        : null
    );
    setTelemetrySamples(snapshot.telemetry.samples ?? []);
    setReconnectAttempts(snapshot.reconnectAttempts ?? 0);
    setLastTelemetry(snapshot.lastTelemetry ?? null);
    setLastGoal(snapshot.lastGoal ?? null);
    for (const task of snapshot.activeTasks) {
      taskMetaById.set(task.id, { key: task.key, executor: task.executor });
    }
    if (taskMetaById.size > 100) {
      const activeIds = new Set(snapshot.activeTasks.map((t) => t.id));
      for (const id of taskMetaById.keys()) {
        if (!activeIds.has(id)) {
          taskMetaById.delete(id);
          if (taskMetaById.size <= 100) {
            break;
          }
        }
      }
    }
    setActiveTasks((prev) => {
      const prevById = new Map(prev.map((entry) => [entry.task.id, entry]));
      return [...snapshot.activeTasks]
        .sort((a, b) => (a.startedAt ?? 0) - (b.startedAt ?? 0) || a.id.localeCompare(b.id))
        .map((task) => {
          const existing = prevById.get(task.id);
          const nextProgress = Math.max(task.progress ?? 0, existing?.progress ?? 0);
          const nextMessage = task.progressMessage || existing?.message;
          const nextGoal = task.goal ?? existing?.task.goal;
          return {
            task: nextGoal !== task.goal ? { ...task, goal: nextGoal } : task,
            progress: nextProgress,
            message: nextMessage,
            startedAt: existing?.startedAt ?? task.startedAt ?? Date.now()
          };
        });
    });
    if (snapshot.lastError) {
      setErrorMessage(snapshot.lastError);
      if (snapshot.lastError !== lastReportedNodeError) {
        lastReportedNodeError = snapshot.lastError;
        reportClientDiagnostic(coordinatorUrl(), {
          source: 'engine',
          level: 'error',
          category: `node.${snapshot.state}`,
          message: snapshot.lastError,
          workerId: snapshot.worker?.id
        });
      }
    } else {
      lastReportedNodeError = null;
      setErrorMessage(null);
    }
  }

  function createNodeInstance(): ExtendedVolunteerNode {
    const nodeOptions: ExtendedVolunteerNodeOptions = {
      client,
      workerId: stableDeviceWorkerId,
      workerName: deviceName().trim() || undefined,
      tags: parseTagsInput(tagsInput()),
      maxConcurrency: concurrency(),
      useWakeLock: wakeLockEnabled(),
      wakeLock: nodeWakeLock,
      runBenchmarkOnProbe: true,
      externalEvents: true,
      onWakeLockChange: (state: { active: boolean; needsGesture: boolean }) => {
        if (!disposed && (instance === node || (node === null && instance === drainingNode))) {
          setWakeLockActive(state.active);
          setWakeLockNeedsGesture(state.needsGesture);
        }
      },
      onActivity: (entry: EngineActivityEntry) => {
        if (!disposed && (instance === node || (node === null && instance === drainingNode))) {
          pushActivity(entry.level, 'worker', entry.message, entry.timestamp);
          recordLocalRun(entry);
          if (entry.level === 'error') {
            reportClientDiagnostic(coordinatorUrl(), {
              source: 'engine',
              level: 'error',
              category: 'worker.activity',
              message: entry.error || entry.message,
              ...(workerId() ? { workerId: workerId()! } : {}),
              ...(entry.taskId ? { taskId: entry.taskId } : {}),
              ...(entry.jobId ? { context: { jobId: entry.jobId } } : {})
            });
          }
        }
      }
    };
    const instance = new VolunteerNode(nodeOptions) as ExtendedVolunteerNode;
    const unsub = instance.onStateChange((_state, snapshot) => {
      if (!disposed && (instance === node || (node === null && instance === drainingNode))) {
        syncNodeSnapshot(snapshot);
      }
    });
    nodeUnsubscribes.set(instance, unsub);
    return instance;
  }

  function ensureNode(): VolunteerNode {
    if (!node) {
      node = createNodeInstance();
    }
    return node;
  }

  async function teardownNode(force = false, preserveWakeLock = false) {
    wakeLockSeq += 1;
    const activeTarget = node;
    const drainTarget = drainingNode;
    node = null;
    drainingNode = null;

    const targets: ExtendedVolunteerNode[] = [];
    if (activeTarget) {
      targets.push(activeTarget);
    }
    if (drainTarget && drainTarget !== activeTarget) {
      targets.push(drainTarget);
    }
    for (const target of targets) {
      try {
        if (force) {
          await target.stopNow().catch(() => {});
        } else {
          await target.drainAndStop().catch(() => {});
        }
      } finally {
        unsubscribeNodeInstance(target);
      }
    }
    if (node === null && drainingNode === null) {
      setNodeStatus('idle');
      setActiveTasks([]);
      if (!preserveWakeLock) {
        setWakeLockActive(false);
        setWakeLockNeedsGesture(false);
      }
      setReconnectAttempts(0);
      setLastGoal(null);
    }
  }

  async function reprobeCapabilities(runBenchmark = true) {
    if (runBenchmark) {
      setBenchmarking(true);
    } else {
      setProbing(true);
    }
    setErrorMessage(null);

    try {
      const probed = node
        ? await node.refreshCapabilities(runBenchmark)
        : await probeCapabilities({
            tags: parseTagsInput(tagsInput()),
            runBenchmark
          });
      if (disposed) {
        return;
      }
      setCapabilities(probed);
      if (!deviceName().trim()) {
        const defaultName = getDefaultDeviceName(probed);
        setDeviceNameSignal(defaultName);
        safeStorageSet(STORAGE_KEY_NAME, defaultName);
      }
      pushActivity(
        'info',
        'probe',
        `Probed ${probed.cores} cores, GPU: ${probed.webgpu ? 'WebGPU' : 'none'}, CPU: ${(probed.cpuGflops ?? 0).toFixed(1)} GFLOPS`
      );
    } catch (error) {
      if (disposed) {
        return;
      }
      const msg = error instanceof Error ? error.message : 'Capability probe failed';
      setErrorMessage(msg);
      pushActivity('error', 'probe', msg);
      pushToast('error', msg, { title: 'Capability Probe Failed' });
      reportClientDiagnostic(coordinatorUrl(), {
        source: 'engine',
        level: 'error',
        category: 'capabilities.probe',
        message: msg,
        ...(error instanceof Error && error.stack ? { stack: error.stack } : {}),
        ...(workerId() ? { workerId: workerId()! } : {})
      });
    } finally {
      if (!disposed) {
        setProbing(false);
        setBenchmarking(false);
      }
    }
  }

  async function init() {
    if (
      typeof window !== 'undefined' &&
      window.location?.href &&
      window.history &&
      typeof window.history.replaceState === 'function'
    ) {
      const stripped = stripCacheBustParam(window.location.href);
      if (stripped !== window.location.href) {
        try {
          window.history.replaceState(window.history.state, '', stripped);
        } catch {
          // Ignore history restrictions in sandboxed environments.
        }
      }
    }
    const sessionAutoResubscribe = consumeAutoResubscribeFlag();
    const memAutoResubscribe = consumeSoftReloadAutoResubscribe();
    shouldAutoResubscribe = sessionAutoResubscribe || memAutoResubscribe;
    if (!cleanupErrorCapture) {
      cleanupErrorCapture = installGlobalErrorCapture(
        () => coordinatorUrl(),
        () => workerId() ?? undefined
      );
    }
    connectClusterFeed();
    const probe = reprobeCapabilities(true);
    initialProbePromise = probe;
    try {
      await probe;
    } finally {
      if (initialProbePromise === probe) {
        initialProbePromise = null;
      }
    }
  }

  async function dispose(disposeOpts?: { preserveWakeLock?: boolean }) {
    const preserveWakeLock =
      disposeOpts?.preserveWakeLock ?? isSoftReloadActive();
    if (preserveWakeLock) {
      preservingWakeLockForSoftReload = true;
    }
    disposed = true;
    autoResubscribeCancelled = true;
    if (!preserveWakeLock) {
      setWakeLockNeedsGesture(false);
    }
    stopHealthPollTimer();
    stopSubscribeStuckTimer();
    clearAllToastTimers();
    if (cleanupErrorCapture) {
      cleanupErrorCapture();
      cleanupErrorCapture = null;
    }
    if (unsubscribeSse) {
      unsubscribeSse();
      unsubscribeSse = null;
    }
    for (const unsub of wakeLockUnsubs.splice(0)) {
      try {
        unsub();
      } catch {
        // Ignore unsubscribe errors.
      }
    }
    await teardownNode(true, preserveWakeLock);
    if (!preserveWakeLock) {
      await wakeLockManager.disable().catch(() => {});
    }
  }

  async function subscribe() {
    autoResubscribeCancelled = true;
    if (switchingCoordinator || disposed) {
      return;
    }
    setErrorMessage(null);
    const activeNode = ensureNode();
    try {
      const worker = await activeNode.subscribe();
      if (disposed || activeNode !== node) {
        return;
      }
      const label = worker.name || worker.id;
      setWorkerId(worker.id);
      setWorkers((prev) => upsertById(prev, worker));
      pushActivity('success', 'worker', `Subscribed to grid as ${label}`);
      pushToast('success', `Connected to grid as ${label}`, { title: 'Subscribed' });
    } catch (error) {
      if (disposed || activeNode !== node) {
        return;
      }
      const msg = error instanceof Error ? error.message : 'Failed to subscribe to coordinator';
      setErrorMessage(msg);
      setNodeStatus('error');
      pushActivity('error', 'worker', msg);
      pushToast('error', msg, { title: 'Subscribe Failed' });
      reportClientDiagnostic(coordinatorUrl(), {
        source: 'engine',
        level: 'error',
        category: 'worker.subscribe',
        message: msg,
        ...(error instanceof Error && error.stack ? { stack: error.stack } : {})
      });
    }
  }

  function pause() {
    if (!node || (nodeStatus() !== 'online' && nodeStatus() !== 'busy')) {
      return;
    }
    node.pause();
    setNodeStatus('paused');
    setWakeLockActive(false);
    pushToast('info', 'Volunteer paused; active tasks will finish.');
  }

  async function resume() {
    setErrorMessage(null);
    if (!node) {
      await subscribe();
      return;
    }
    const activeNode = node;
    try {
      await activeNode.resume();
      if (disposed || activeNode !== node) {
        return;
      }
      pushToast('info', 'Volunteer resumed and accepting tasks.');
    } catch (error) {
      if (disposed || activeNode !== node) {
        return;
      }
      const msg = error instanceof Error ? error.message : 'Failed to resume volunteer node';
      setErrorMessage(msg);
      pushActivity('error', 'worker', msg);
      pushToast('error', msg, { title: 'Resume Failed' });
      reportClientDiagnostic(coordinatorUrl(), {
        source: 'engine',
        level: 'error',
        category: 'worker.resume',
        message: msg,
        ...(error instanceof Error && error.stack ? { stack: error.stack } : {}),
        ...(workerId() ? { workerId: workerId()! } : {})
      });
    }
  }

  async function drain() {
    autoResubscribeCancelled = true;
    if (!node) {
      setWakeLockNeedsGesture(false);
      return;
    }
    const target = node;
    node = null;
    drainingNode = target;
    setWakeLockNeedsGesture(false);
    const hadActive = activeTasks().length > 0;
    pushToast(
      'info',
      hadActive
        ? 'Draining active tasks before disconnecting...'
        : 'Disconnecting volunteer node...'
    );
    let drainedCleanly = false;
    try {
      await target.drainAndStop();
      drainedCleanly = true;
    } finally {
      unsubscribeNodeInstance(target);
      if (drainingNode === target) {
        drainingNode = null;
        if (!node) {
          setNodeStatus('idle');
          setActiveTasks([]);
          setWakeLockActive(false);
          setWakeLockNeedsGesture(false);
          setReconnectAttempts(0);
          setLastGoal(null);
          if (drainedCleanly && !disposed) {
            pushToast('success', 'Volunteer drained and disconnected cleanly.', {
              title: 'Drained'
            });
          }
        }
      }
    }
  }

  async function stop() {
    autoResubscribeCancelled = true;
    setWakeLockNeedsGesture(false);
    await teardownNode(true);
    if (disposed) {
      return;
    }
    await wakeLockManager.disable().catch(() => {});
    pushActivity('warn', 'worker', 'Volunteer node stopped immediately');
    pushToast('warn', 'Volunteer node stopped immediately.', { title: 'Stopped' });
  }

  function setDeviceName(name: string) {
    setDeviceNameSignal(name);
    safeStorageSet(STORAGE_KEY_NAME, name);
    node?.setWorkerName?.(name);
  }

  function setConcurrency(value: number) {
    const clamped = Math.max(1, Math.min(8, Math.floor(value || 1)));
    setConcurrencySignal(clamped);
    safeStorageSet(STORAGE_KEY_CONCURRENCY, String(clamped));
    node?.setMaxConcurrency(clamped);
  }

  function setWakeLockEnabled(enabled: boolean) {
    setWakeLockEnabledSignal(enabled);
    const seq = ++wakeLockSeq;
    if (node) {
      node.setUseWakeLock?.(enabled);
      return;
    }
    if (!enabled) {
      void wakeLockManager
        .disable()
        .then(() => {
          if (!disposed && seq === wakeLockSeq) {
            setWakeLockActive(false);
          }
        })
        .catch(() => {});
    } else if (nodeStatus() === 'online' || nodeStatus() === 'busy') {
      void wakeLockManager
        .enable()
        .then((active) => {
          if (!disposed && seq === wakeLockSeq) {
            setWakeLockActive(active);
          }
        })
        .catch(() => {});
    }
  }

  function retryWakeLockFromGesture() {
    if (
      disposed ||
      !wakeLockEnabled() ||
      (nodeStatus() !== 'online' && nodeStatus() !== 'busy')
    ) {
      return;
    }
    const seq = ++wakeLockSeq;
    void wakeLockManager
      .enable()
      .then((active) => {
        if (!disposed && seq === wakeLockSeq) {
          setWakeLockActive(active);
          if (active) {
            setWakeLockNeedsGesture(false);
          }
        }
      })
      .catch(() => {});
  }

  function setTagsInput(raw: string) {
    setTagsInputSignal(raw);
    safeStorageSet(STORAGE_KEY_TAGS, raw);
    const tags = parseTagsInput(raw);
    const currentCaps = capabilities();
    if (currentCaps) {
      setCapabilities({ ...currentCaps, tags });
    }
    node?.setTags(tags);
  }

  async function applyCoordinatorUrl(rawUrl: string) {
    const normalized = validateCoordinatorUrl(rawUrl);
    if (!normalized) {
      if (rawUrl.trim().length > 0) {
        pushToast('error', 'Coordinator URL must be a valid http:// or https:// URL.', {
          title: 'Invalid URL'
        });
      }
      return;
    }
    autoResubscribeCancelled = true;
    const seq = ++switchSeq;
    const isUserDraining = drainingNode !== null && node === null;
    const wasSubscribed =
      !isUserDraining && nodeStatus() !== 'idle' && nodeStatus() !== 'error';
    switchingCoordinator = true;
    try {
      await teardownNode(true);
      if (disposed || seq !== switchSeq) {
        return;
      }
      client = new GridClient(normalized);
      taskMetaById.clear();
      setWorkerId(null);
      setCoordinatorUrl(normalized);
      setServerHttpsUrl(null);
      setWorkers([]);
      setJobs([]);
      setDiagnostics([]);
      setMetrics(null);
      setMetricsError(null);
      setMetricsLoading(false);
      setSelectedMetricsWorkerIdSignal(null);
      setSseConnected(false);
      knownBuildVersion = undefined;
      metricsRequestSeq += 1;
      diagnosticsRequestSeq += 1;
      safeStorageSet(STORAGE_KEY_URL, normalized);
      setErrorMessage(null);
      pushActivity('info', 'coordinator', `Switched coordinator to ${normalized}`);
      pushToast('info', `Coordinator set to ${normalized}`);
      connectClusterFeed();
      if (metricsInitialized) {
        void fetchMetrics();
        void fetchDiagnostics();
      }
    } finally {
      if (seq === switchSeq) {
        switchingCoordinator = false;
      }
    }
    if (wasSubscribed && !disposed && seq === switchSeq) {
      await subscribe();
    }
  }

  async function enqueueJob(spec: JobSpec): Promise<void> {
    setJobActionBusy(true);
    try {
      const response = await client.createJob(spec);
      if (disposed) {
        return;
      }
      if (response?.job) {
        setJobs((prev) => upsertById(prev, response.job));
        const msg = `Enqueued "${response.job.name}" (${response.job.totalTasks} tasks)`;
        pushActivity('success', 'jobs', msg);
        pushToast('success', msg, { title: 'Job Launched' });
      }
    } catch (error) {
      if (!disposed) {
        const msg = error instanceof Error ? error.message : 'Failed to enqueue job';
        pushActivity('error', 'jobs', msg);
        pushToast('error', msg, { title: 'Job Launch Failed' });
        reportClientDiagnostic(coordinatorUrl(), {
          source: 'ui',
          level: 'error',
          category: 'jobs.enqueue',
          message: msg,
          ...(error instanceof Error && error.stack ? { stack: error.stack } : {}),
          ...(workerId() ? { workerId: workerId()! } : {})
        });
      }
      throw error;
    } finally {
      if (!disposed) {
        setJobActionBusy(false);
      }
    }
  }

  async function launchDemoJob(kind: DemoJobKind = 'mandelbrot'): Promise<void> {
    const spec = buildDemoJobSpec(kind, 8);
    try {
      await enqueueJob(spec);
    } catch {
      // Error state, activity log, and toast already updated by enqueueJob.
    }
  }

  async function cancelJob(jobId: string): Promise<void> {
    setJobActionBusy(true);
    try {
      const res = await fetch(
        `${coordinatorUrl()}/api/jobs/${encodeURIComponent(jobId)}/cancel`,
        { method: 'POST' }
      );
      if (disposed) {
        return;
      }
      if (!res.ok) {
        throw new Error(`Cancel failed (HTTP ${res.status})`);
      }
      const data = (await res.json()) as { job?: JobRecord } | JobRecord;
      if (disposed) {
        return;
      }
      const updated = 'job' in data && data.job ? data.job : (data as JobRecord);
      if (updated?.id) {
        setJobs((prev) => upsertById(prev, updated));
      }
      const msg = `Cancelled job ${jobId.slice(0, 8)}`;
      pushActivity('warn', 'jobs', msg);
      pushToast('warn', msg, { title: 'Job Cancelled' });
    } catch (error) {
      if (disposed) {
        return;
      }
      const msg = error instanceof Error ? error.message : 'Failed to cancel job';
      pushActivity('error', 'jobs', msg);
      pushToast('error', msg, { title: 'Cancel Failed' });
      reportClientDiagnostic(coordinatorUrl(), {
        source: 'ui',
        level: 'error',
        category: 'jobs.cancel',
        message: msg,
        ...(error instanceof Error && error.stack ? { stack: error.stack } : {}),
        ...(workerId() ? { workerId: workerId()! } : {}),
        context: { jobId }
      });
    } finally {
      if (!disposed) {
        setJobActionBusy(false);
      }
    }
  }

  async function fetchJobResults(jobId: string): Promise<TaskRecord[]> {
    const res = await fetch(`${coordinatorUrl()}/api/jobs/${encodeURIComponent(jobId)}`);
    if (!res.ok) {
      throw new Error(`Failed to fetch job results (HTTP ${res.status})`);
    }
    const data = (await res.json()) as { tasks?: TaskRecord[] };
    return data.tasks ?? [];
  }

  function clearActivity() {
    setActivity([]);
  }

  if (options.autoInit) {
    void init();
  }

  return {
    capabilities,
    probing,
    benchmarking,
    nodeStatus,
    workerId,
    deviceName,
    concurrency,
    wakeLockEnabled,
    wakeLockSupported,
    wakeLockActive,
    wakeLockNeedsGesture,
    tagsInput,
    coordinatorUrl,
    serverHttpsUrl,
    sseConnected,
    workers,
    jobs,
    activeTasks,
    recentLocalRuns,
    completedCount,
    failedCount,
    avgDurationMs,
    telemetrySamples,
    reconnectAttempts,
    lastTelemetry,
    lastGoal,
    diagnostics,
    errorMessage,
    jobActionBusy,
    activity,
    metrics,
    metricsLoading,
    metricsError,
    metricsRange,
    selectedMetricsWorkerId,
    theme,
    toasts,
    init,
    dispose,
    reprobeCapabilities,
    subscribe,
    pause,
    resume,
    drain,
    stop,
    setDeviceName,
    setConcurrency,
    setWakeLockEnabled,
    retryWakeLockFromGesture,
    setTagsInput,
    applyCoordinatorUrl,
    launchDemoJob,
    enqueueJob,
    cancelJob,
    fetchJobResults,
    clearActivity,
    fetchMetrics,
    fetchDiagnostics,
    setMetricsRange,
    setSelectedMetricsWorkerId,
    setTheme,
    toggleTheme,
    pushToast,
    dismissToast
  };
}
