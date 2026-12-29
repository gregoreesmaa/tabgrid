import { batch, createSignal } from 'solid-js';
import {
  GridClient,
  VolunteerNode,
  WAKE_LOCK_API_VERSION,
  WakeLockManager,
  isConstrainedBrowser,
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
  getPersistedSubscribed,
  markReloadPending,
  performSoftReload,
  setPersistedSubscribed,
  shouldHandleReloadEvent,
  stripCacheBustParam,
  type TabgridRuntimeWindow
} from '../utils/reload_control';

export type MetricsRange = '1h' | '24h' | '7d' | 'all';
export type ThemeMode = 'dark' | 'light';

export interface LocalRunEntry extends RecentRunView {
  taskId?: string;
}

export interface MlMetricPoint {
  step?: number;
  loss?: number;
  valLoss?: number;
  acc?: number;
  ts: number;
}

const MAX_ACTIVITY_ENTRIES = 200;
const MAX_RECENT_LOCAL_RUNS = 15;
const MAX_TOASTS = 5;
const MAX_ML_METRICS_HISTORY = 120;
const MAX_ML_METRIC_JOBS = 200;
const MAX_TASK_JOB_MAP = 2000;

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function finiteMetricNum(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function extractMlPointFromRecord(
  rec: Record<string, unknown>,
  ts: number
): MlMetricPoint | null {
  const loss =
    finiteMetricNum(rec.loss) ??
    finiteMetricNum(rec.trainLoss) ??
    finiteMetricNum(rec.train_loss);
  const valLoss = finiteMetricNum(rec.valLoss) ?? finiteMetricNum(rec.val_loss);
  const acc =
    finiteMetricNum(rec.acc) ??
    finiteMetricNum(rec.valAcc) ??
    finiteMetricNum(rec.val_acc);
  if (loss === undefined && valLoss === undefined && acc === undefined) {
    return null;
  }
  const step = finiteMetricNum(rec.step) ?? finiteMetricNum(rec.round);
  const pointTs = finiteMetricNum(rec.ts) ?? ts;
  return {
    ...(step !== undefined ? { step: Math.floor(step) } : {}),
    ...(loss !== undefined ? { loss } : {}),
    ...(valLoss !== undefined ? { valLoss } : {}),
    ...(acc !== undefined ? { acc } : {}),
    ts: pointTs
  };
}

function extractMlPointFromContainer(
  container: unknown,
  ts: number
): MlMetricPoint | null {
  if (!isPlainRecord(container)) {
    return null;
  }
  let merged: MlMetricPoint | null = null;
  const mergePoint = (candidate: MlMetricPoint | null) => {
    if (!candidate) {
      return;
    }
    if (!merged) {
      merged = candidate;
      return;
    }
    merged = {
      ...(candidate.step !== undefined
        ? { step: candidate.step }
        : merged.step !== undefined
          ? { step: merged.step }
          : {}),
      ...(candidate.loss !== undefined
        ? { loss: candidate.loss }
        : merged.loss !== undefined
          ? { loss: merged.loss }
          : {}),
      ...(candidate.valLoss !== undefined
        ? { valLoss: candidate.valLoss }
        : merged.valLoss !== undefined
          ? { valLoss: merged.valLoss }
          : {}),
      ...(candidate.acc !== undefined
        ? { acc: candidate.acc }
        : merged.acc !== undefined
          ? { acc: merged.acc }
          : {}),
      ts: candidate.ts
    };
  };

  if (isPlainRecord(container.goal) && isPlainRecord(container.goal.metrics)) {
    mergePoint(extractMlPointFromRecord(container.goal.metrics, ts));
  }
  for (const key of ['lastMetrics', 'latestMetrics', 'metrics', 'ml', 'training', 'telemetry']) {
    const nested = container[key];
    if (isPlainRecord(nested)) {
      mergePoint(extractMlPointFromRecord(nested, ts));
    }
  }
  mergePoint(extractMlPointFromRecord(container, ts));
  return merged;
}

function appendMlPointToRecord(
  record: Record<string, MlMetricPoint[]>,
  jobId: string,
  point: MlMetricPoint
): Record<string, MlMetricPoint[]> {
  const prevList = record[jobId] ?? [];
  const last = prevList[prevList.length - 1];
  if (
    last &&
    last.step === point.step &&
    last.loss === point.loss &&
    last.valLoss === point.valLoss &&
    last.acc === point.acc
  ) {
    return record;
  }
  const nextList = [...prevList, point];
  const bounded =
    nextList.length > MAX_ML_METRICS_HISTORY
      ? nextList.slice(nextList.length - MAX_ML_METRICS_HISTORY)
      : nextList;
  const nextRecord: Record<string, MlMetricPoint[]> = { ...record, [jobId]: bounded };
  const keys = Object.keys(nextRecord);
  if (keys.length <= MAX_ML_METRIC_JOBS) {
    return nextRecord;
  }
  const capped: Record<string, MlMetricPoint[]> = {};
  for (const k of keys.slice(keys.length - MAX_ML_METRIC_JOBS)) {
    capped[k] = nextRecord[k]!;
  }
  return capped;
}
const STORAGE_KEY_NAME = 'tabgrid.deviceName';
const STORAGE_KEY_TAGS = 'tabgrid.tags';
const STORAGE_KEY_CONCURRENCY = 'tabgrid.concurrency';
const STORAGE_KEY_URL = 'tabgrid.coordinatorUrl';
const STORAGE_KEY_THEME = 'tabgrid.theme';
const STORAGE_KEY_WORKER_ID = 'tabgrid.deviceWorkerId';
const STORAGE_KEY_AUTH_TOKEN = 'tabgrid.authToken';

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

function safeSessionGet(key: string): string | null {
  try {
    return typeof window !== 'undefined' ? window.sessionStorage.getItem(key) : null;
  } catch {
    return null;
  }
}

function safeSessionSet(key: string, value: string): void {
  try {
    if (typeof window !== 'undefined') {
      window.sessionStorage.setItem(key, value);
    }
  } catch {
    // Ignore storage quota or private-mode errors.
  }
}

function safeSessionRemove(key: string): void {
  try {
    if (typeof window !== 'undefined') {
      window.sessionStorage.removeItem(key);
    }
  } catch {
    // Ignore storage errors.
  }
}

function appendTokenParam(url: string, token: string): string {
  try {
    const base =
      typeof window !== 'undefined' && window.location?.href
        ? window.location.href
        : 'http://127.0.0.1';
    const parsed = new URL(url, base);
    parsed.searchParams.set('token', token);
    return parsed.toString();
  } catch {
    const sep = url.includes('?') ? '&' : '?';
    return `${url}${sep}token=${encodeURIComponent(token)}`;
  }
}

function createAuthenticatedClient(baseUrl: string, rawToken: string): GridClient {
  const token = rawToken.trim();
  if (!token) {
    return new GridClient(baseUrl);
  }
  const fetchImpl: typeof fetch = (input, init) => {
    const headers = new Headers(init?.headers);
    if (!headers.has('Authorization')) {
      headers.set('Authorization', `Bearer ${token}`);
    }
    return globalThis.fetch(input, { ...init, headers });
  };
  const eventSourceImpl =
    typeof globalThis.EventSource === 'function'
      ? (class AuthenticatedEventSource {
          static readonly CONNECTING = globalThis.EventSource.CONNECTING ?? 0;
          static readonly OPEN = globalThis.EventSource.OPEN ?? 1;
          static readonly CLOSED = globalThis.EventSource.CLOSED ?? 2;
          constructor(url: string | URL, init?: EventSourceInit) {
            const authedUrl = appendTokenParam(String(url), token);
            return new globalThis.EventSource(authedUrl, init);
          }
        } as unknown as typeof EventSource)
      : undefined;
  return new GridClient(baseUrl, {
    fetchImpl,
    ...(eventSourceImpl ? { eventSourceImpl } : {})
  });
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
      const color = mode === 'light' ? '#f6f7f9' : '#0b0d11';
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

const MAX_WORKER_VERSION_LEN = 64;

function normalizeUiVersionTag(raw: string): string {
  const trimmed = raw.trim();
  const prefixed = trimmed.startsWith('ui-') ? trimmed : `ui-${trimmed}`;
  return prefixed.slice(0, MAX_WORKER_VERSION_LEN);
}

function extractBundleHashFromScriptSrc(src: string | null | undefined): string | null {
  if (typeof src !== 'string' || src.trim().length === 0) {
    return null;
  }
  const cleanPath = src.trim().split(/[?#]/)[0] ?? '';
  const fileName = cleanPath.split('/').pop() ?? '';
  const match = /-([A-Za-z0-9_-]{6,32})\.(?:m?js)$/i.exec(fileName);
  return match?.[1] ? normalizeUiVersionTag(match[1]) : null;
}

/**
 * Detects the active WebUI worker version from the loaded Vite module bundle hash
 * (e.g. `/_ui/index-BI91gxr6.js` -> `ui-BI91gxr6`), falling back to
 * `meta[name="tabgrid-build-version"]`, `coordinatorBuildVersion`, or `'ui-dev'`.
 */
export function detectUiWorkerVersion(
  coordinatorBuildVersion?: string,
  moduleUrl?: string
): string {
  try {
    const activeSrc = getRuntimeWindow()?.__TABGRID_ACTIVE_SCRIPT_SRC__;
    const activeHash = extractBundleHashFromScriptSrc(activeSrc);
    if (activeHash) {
      return activeHash;
    }
  } catch {
    // Ignore runtime window access errors in non-browser environments.
  }

  try {
    const currentModuleUrl =
      typeof moduleUrl === 'string'
        ? moduleUrl
        : typeof import.meta !== 'undefined' && typeof import.meta.url === 'string'
          ? import.meta.url
          : null;
    if (currentModuleUrl && currentModuleUrl.includes('/_ui/')) {
      const moduleHash = extractBundleHashFromScriptSrc(currentModuleUrl);
      if (moduleHash) {
        return moduleHash;
      }
    }
  } catch {
    // Ignore import.meta access errors in restricted environments.
  }

  try {
    if (typeof document !== 'undefined' && typeof document.querySelector === 'function') {
      const uiScript = document.querySelector('script[type="module"][src*="/_ui/"]');
      const uiHash = extractBundleHashFromScriptSrc(uiScript?.getAttribute('src'));
      if (uiHash) {
        return uiHash;
      }

      if (typeof document.querySelectorAll === 'function') {
        const moduleScripts = document.querySelectorAll('script[type="module"][src]');
        for (const script of moduleScripts) {
          const hash = extractBundleHashFromScriptSrc(script.getAttribute('src'));
          if (hash) {
            return hash;
          }
        }
      }

      const metaContent = document
        .querySelector('meta[name="tabgrid-build-version"]')
        ?.getAttribute('content');
      if (typeof metaContent === 'string' && metaContent.trim().length > 0) {
        return normalizeUiVersionTag(metaContent);
      }
    }
  } catch {
    // Ignore DOM access errors in non-browser environments.
  }

  if (typeof coordinatorBuildVersion === 'string' && coordinatorBuildVersion.trim().length > 0) {
    return normalizeUiVersionTag(coordinatorBuildVersion);
  }

  return 'ui-dev';
}

export interface GridStoreOptions {
  initialCoordinatorUrl?: string;
  initialCapabilities?: DeviceCapabilities | null;
  initialTheme?: ThemeMode;
  autoInit?: boolean;
  navigateTo?: (url: string) => void;
  softReload?: () => Promise<boolean>;
  hardReload?: () => void | Promise<void>;
  reloadDrainTimeoutMs?: number;
}

const DEFAULT_RELOAD_DRAIN_TIMEOUT_MS = 3_000;
const STUCK_HEALTH_POLL_INTERVAL_MS = 10_000;
const SUBSCRIBE_STUCK_TIMEOUT_MS = 20_000;
const SSE_COALESCE_CAP_MS = 50;
const STORAGE_WRITE_DEBOUNCE_MS = 120;

function sameTelemetrySamples(
  prev: TelemetrySample[],
  next: TelemetrySample[]
): boolean {
  if (prev === next) {
    return true;
  }
  if (prev.length !== next.length) {
    return false;
  }
  if (prev.length === 0) {
    return true;
  }
  const prevFirst = prev[0]!;
  const nextFirst = next[0]!;
  const prevLast = prev[prev.length - 1]!;
  const nextLast = next[next.length - 1]!;
  return (
    prevFirst.timestamp === nextFirst.timestamp &&
    prevLast.timestamp === nextLast.timestamp &&
    prevLast.tasksPerMin === nextLast.tasksPerMin &&
    prevLast.avgMs === nextLast.avgMs &&
    prevLast.activeLanes === nextLast.activeLanes
  );
}

function sameActiveTaskList(
  prev: ActiveTaskView[],
  next: ActiveTaskView[]
): boolean {
  if (prev === next) {
    return true;
  }
  if (prev.length !== next.length) {
    return false;
  }
  for (let i = 0; i < prev.length; i += 1) {
    const a = prev[i]!;
    const b = next[i]!;
    if (
      a.task.id !== b.task.id ||
      a.task.key !== b.task.key ||
      a.progress !== b.progress ||
      a.message !== b.message ||
      a.startedAt !== b.startedAt ||
      a.task.goal !== b.task.goal
    ) {
      return false;
    }
  }
  return true;
}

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

function isCompatibleWakeLockManager(candidate: unknown): candidate is WakeLockManager {
  if (!candidate || typeof candidate !== 'object') {
    return false;
  }
  const obj = candidate as Record<string, unknown>;
  return (
    obj.wakeLockApiVersion === WAKE_LOCK_API_VERSION &&
    typeof obj.enable === 'function' &&
    typeof obj.disable === 'function' &&
    typeof obj.isActive === 'function' &&
    typeof obj.getState === 'function' &&
    typeof obj.onStateChange === 'function'
  );
}

function getOrCreatePersistentWakeLockManager(): WakeLockManager {
  const win = getRuntimeWindow();
  if (win) {
    const existing = win.__TABGRID_PERSISTENT_WAKELOCK__;
    if (isCompatibleWakeLockManager(existing)) {
      return existing;
    }
    if (
      existing &&
      typeof existing === 'object' &&
      typeof (existing as { disable?: unknown }).disable === 'function'
    ) {
      void Promise.resolve((existing as { disable: () => unknown }).disable()).catch(
        () => {}
      );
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

  const savedConcurrencyStr = safeStorageGet(STORAGE_KEY_CONCURRENCY);
  let hasExplicitSavedConcurrency =
    savedConcurrencyStr !== null && savedConcurrencyStr.trim().length > 0;
  const savedConcurrencyRaw = Number(savedConcurrencyStr ?? '2');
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
  const [authToken, setAuthTokenSignal] = createSignal(
    (safeSessionGet(STORAGE_KEY_AUTH_TOKEN) ?? '').trim()
  );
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
  const [mlMetricsHistory, setMlMetricsHistory] = createSignal<Record<string, MlMetricPoint[]>>(
    {}
  );
  const taskToJobId = new Map<string, string>();

  function rememberTaskJob(taskId: string | undefined, jobId: string | undefined): void {
    if (!taskId || !jobId) {
      return;
    }
    taskToJobId.set(taskId, jobId);
    if (taskToJobId.size > MAX_TASK_JOB_MAP) {
      const oldest = taskToJobId.keys().next().value;
      if (oldest !== undefined) {
        taskToJobId.delete(oldest);
      }
    }
  }

  function resolveJobIdForTaskOrWorker(
    taskId?: string,
    explicitJobId?: string,
    currentJobs?: readonly JobRecord[]
  ): string | undefined {
    if (explicitJobId) {
      return explicitJobId;
    }
    if (taskId) {
      const mapped = taskToJobId.get(taskId);
      if (mapped) {
        return mapped;
      }
      const localMatch = activeTasks().find((entry) => entry.task.id === taskId);
      if (localMatch?.task.jobId) {
        return localMatch.task.jobId;
      }
    }
    const jobList = currentJobs ?? jobs();
    const runningJobs = jobList.filter((j) => j.status === 'running');
    if (runningJobs.length === 1) {
      return runningJobs[0]!.id;
    }
    return undefined;
  }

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

  // Debounced localStorage writes to avoid synchronous storage stalls on rapid edits
  const pendingStorageWrites = new Map<string, string>();
  let storageFlushTimer: ReturnType<typeof setTimeout> | null = null;

  function flushPendingStorageWrites(): void {
    if (storageFlushTimer !== null) {
      clearTimeout(storageFlushTimer);
      storageFlushTimer = null;
    }
    if (pendingStorageWrites.size === 0) {
      return;
    }
    for (const [key, value] of pendingStorageWrites) {
      safeStorageSet(key, value);
    }
    pendingStorageWrites.clear();
  }

  function scheduleStorageSet(key: string, value: string): void {
    pendingStorageWrites.set(key, value);
    if (storageFlushTimer !== null) {
      clearTimeout(storageFlushTimer);
    }
    storageFlushTimer = setTimeout(() => {
      storageFlushTimer = null;
      flushPendingStorageWrites();
    }, STORAGE_WRITE_DEBOUNCE_MS);
  }

  // Coalesce high-frequency SSE delta bursts into one animation-frame batch (capped at 50ms)
  let pendingSseEvents: GridEvent[] = [];
  let sseFlushRaf: number | null = null;
  let sseFlushTimer: ReturnType<typeof setTimeout> | null = null;

  function cancelSseFlush(): void {
    if (sseFlushRaf !== null) {
      if (typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(sseFlushRaf);
      }
      sseFlushRaf = null;
    }
    if (sseFlushTimer !== null) {
      clearTimeout(sseFlushTimer);
      sseFlushTimer = null;
    }
  }

  function scheduleSseFlush(): void {
    if (disposed || sseFlushRaf !== null || sseFlushTimer !== null) {
      return;
    }
    sseFlushTimer = setTimeout(() => {
      sseFlushTimer = null;
      flushPendingSseEvents();
    }, SSE_COALESCE_CAP_MS);
    if (typeof requestAnimationFrame === 'function') {
      sseFlushRaf = requestAnimationFrame(() => {
        sseFlushRaf = null;
        flushPendingSseEvents();
      });
    }
  }

  function flushPendingSseEvents(): void {
    cancelSseFlush();
    if (disposed || pendingSseEvents.length === 0) {
      pendingSseEvents = [];
      return;
    }
    const events = pendingSseEvents;
    pendingSseEvents = [];

    let workerMap: Map<string, WorkerRecord> | null = null;
    let existingWorkers: WorkerRecord[] | null = null;
    const insertedWorkerIds: string[] = [];
    let workersChanged = false;

    let jobMap: Map<string, JobRecord> | null = null;
    let existingJobs: JobRecord[] | null = null;
    const insertedJobIds: string[] = [];
    let jobsChanged = false;

    let nextActiveTasks: ActiveTaskView[] | null = null;
    let activeTasksChanged = false;

    let hasTelemetryUpdate = false;
    let nextLastTelemetry: RunnerPerformanceTelemetry | null = null;
    let hasGoalUpdate = false;
    let nextLastGoal: TaskGoalTelemetry | null = null;
    let nextMlHistory: Record<string, MlMetricPoint[]> | null = null;

    const newActivities: ActivityEntry[] = [];
    const selfWorkerId = workerId();

    const bufferMlPoint = (jobId: string | undefined, point: MlMetricPoint | null) => {
      if (!jobId || !point) {
        return;
      }
      if (!nextMlHistory) {
        nextMlHistory = mlMetricsHistory();
      }
      nextMlHistory = appendMlPointToRecord(nextMlHistory, jobId, point);
    };

    const ensureWorkerMap = (): Map<string, WorkerRecord> => {
      if (!workerMap) {
        existingWorkers = workers();
        workerMap = new Map(existingWorkers.map((w) => [w.id, w]));
      }
      return workerMap;
    };

    const ensureJobMap = (): Map<string, JobRecord> => {
      if (!jobMap) {
        existingJobs = jobs();
        jobMap = new Map(existingJobs.map((j) => [j.id, j]));
      }
      return jobMap;
    };

    const ensureActiveTasks = (): ActiveTaskView[] => {
      if (!nextActiveTasks) {
        nextActiveTasks = activeTasks().slice();
      }
      return nextActiveTasks;
    };

    for (const event of events) {
      switch (event.type) {
        case 'worker.registered':
        case 'worker.updated': {
          const map = ensureWorkerMap();
          if (!map.has(event.data.id)) {
            insertedWorkerIds.push(event.data.id);
          }
          map.set(event.data.id, event.data);
          workersChanged = true;
          break;
        }
        case 'worker.offline': {
          const map = ensureWorkerMap();
          const existing = map.get(event.data.workerId);
          if (existing) {
            map.set(event.data.workerId, { ...existing, status: 'offline' as const });
            workersChanged = true;
          }
          newActivities.push(
            makeActivity('warn', 'fleet', `Worker offline: ${event.data.workerId}`)
          );
          break;
        }
        case 'job.created': {
          const map = ensureJobMap();
          if (!map.has(event.data.id)) {
            insertedJobIds.push(event.data.id);
          }
          map.set(event.data.id, event.data);
          jobsChanged = true;
          const jobTs = event.timestamp ?? event.data.updatedAt ?? Date.now();
          bufferMlPoint(
            event.data.id,
            extractMlPointFromContainer(event.data, jobTs) ??
              extractMlPointFromContainer(event.data.metadata, jobTs)
          );
          newActivities.push(
            makeActivity('info', 'jobs', `Job created: ${event.data.name}`)
          );
          break;
        }
        case 'job.updated': {
          const map = ensureJobMap();
          if (!map.has(event.data.id)) {
            insertedJobIds.push(event.data.id);
          }
          map.set(event.data.id, event.data);
          jobsChanged = true;
          const jobTs = event.timestamp ?? event.data.updatedAt ?? Date.now();
          bufferMlPoint(
            event.data.id,
            extractMlPointFromContainer(event.data, jobTs) ??
              extractMlPointFromContainer(event.data.metadata, jobTs)
          );
          break;
        }
        case 'task.leased': {
          rememberTaskJob(event.data.taskId, event.data.jobId);
          break;
        }
        case 'task.progress': {
          rememberTaskJob(event.data.taskId, event.data.jobId);
          const progressPoint = extractMlPointFromContainer(
            event.data,
            event.timestamp ?? Date.now()
          );
          bufferMlPoint(event.data.jobId, progressPoint);
          const list = ensureActiveTasks();
          const idx = list.findIndex((entry) => entry.task.id === event.data.taskId);
          if (idx !== -1) {
            const existing = list[idx]!;
            list[idx] = {
              ...existing,
              progress: event.data.progress,
              message: event.data.message
            };
            activeTasksChanged = true;
          }
          break;
        }
        case 'task.checkpointed': {
          rememberTaskJob(event.data.taskId, event.data.jobId);
          const ckptPoint = extractMlPointFromContainer(
            event.data,
            event.timestamp ?? Date.now()
          );
          bufferMlPoint(event.data.jobId, ckptPoint);
          const list = ensureActiveTasks();
          const idx = list.findIndex((entry) => entry.task.id === event.data.taskId);
          if (idx !== -1) {
            const existing = list[idx]!;
            const currentSeq = existing.task.checkpoint?.seq ?? -1;
            if (event.data.seq > currentSeq) {
              list[idx] = {
                ...existing,
                progress: Math.max(existing.progress, event.data.progress),
                message: event.data.stage ?? existing.message,
                task: {
                  ...existing.task,
                  checkpoint: {
                    taskId: event.data.taskId,
                    jobId: event.data.jobId,
                    workerId: event.data.workerId,
                    seq: event.data.seq,
                    progress: event.data.progress,
                    state: existing.task.checkpoint?.state ?? null,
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
              activeTasksChanged = true;
            }
          }
          break;
        }
        case 'worker.telemetry': {
          const map = ensureWorkerMap();
          const existing = map.get(event.data.workerId);
          if (existing) {
            map.set(event.data.workerId, {
              ...existing,
              telemetry: event.data.telemetry,
              ...(event.data.goal !== undefined ? { goal: event.data.goal } : {}),
              ...(event.data.activeTaskId !== undefined
                ? { activeTaskId: event.data.activeTaskId }
                : {})
            });
            workersChanged = true;
          }
          const telTs =
            event.timestamp ?? event.data.telemetry?.sampledAt ?? Date.now();
          const telPoint = extractMlPointFromContainer(event.data, telTs);
          if (telPoint) {
            const rawEventData = event.data as Record<string, unknown>;
            const explicitJobId =
              typeof rawEventData.jobId === 'string' ? rawEventData.jobId : undefined;
            const resolvedTaskId =
              event.data.activeTaskId ?? existing?.activeTaskId;
            const activeJobMap = jobMap as Map<string, JobRecord> | null;
            const currentJobList = activeJobMap
              ? Array.from(activeJobMap.values())
              : jobs();
            const targetJobId = resolveJobIdForTaskOrWorker(
              resolvedTaskId,
              explicitJobId,
              currentJobList
            );
            bufferMlPoint(targetJobId, telPoint);
          }
          if (selfWorkerId && event.data.workerId === selfWorkerId) {
            hasTelemetryUpdate = true;
            nextLastTelemetry = event.data.telemetry;
            if (event.data.goal !== undefined) {
              hasGoalUpdate = true;
              nextLastGoal = event.data.goal;
              if (event.data.activeTaskId) {
                const list = ensureActiveTasks();
                const idx = list.findIndex(
                  (entry) => entry.task.id === event.data.activeTaskId
                );
                if (idx !== -1) {
                  const active = list[idx]!;
                  list[idx] = {
                    ...active,
                    task: { ...active.task, goal: event.data.goal }
                  };
                  activeTasksChanged = true;
                }
              }
            }
          }
          break;
        }
        case 'task.completed':
          rememberTaskJob(event.data.taskId, event.data.jobId);
          newActivities.push(
            makeActivity(
              'success',
              'task',
              `Task ${event.data.taskId.slice(0, 8)} completed on ${event.data.workerId.slice(0, 8)}`
            )
          );
          break;
        case 'task.failed':
          rememberTaskJob(event.data.taskId, event.data.jobId);
          newActivities.push(
            makeActivity(
              event.data.requeued ? 'warn' : 'error',
              'task',
              `Task ${event.data.taskId.slice(0, 8)} failed: ${event.data.error}`
            )
          );
          break;
        case 'task.requeued':
          rememberTaskJob(event.data.taskId, event.data.jobId);
          newActivities.push(
            makeActivity(
              'warn',
              'queue',
              `Task ${event.data.taskId.slice(0, 8)} requeued (${event.data.reason})`
            )
          );
          break;
        case 'task.cancelled':
          rememberTaskJob(event.data.taskId, event.data.jobId);
          newActivities.push(
            makeActivity(
              'warn',
              'queue',
              `Task ${event.data.taskId.slice(0, 8)} cancelled`
            )
          );
          break;
        default:
          break;
      }
    }

    batch(() => {
      if (workersChanged && workerMap && existingWorkers) {
        const mergedWorkers: WorkerRecord[] = [];
        for (let i = insertedWorkerIds.length - 1; i >= 0; i -= 1) {
          const item = workerMap.get(insertedWorkerIds[i]!);
          if (item) {
            mergedWorkers.push(item);
          }
        }
        for (const existing of existingWorkers) {
          const item = workerMap.get(existing.id);
          if (item) {
            mergedWorkers.push(item);
          }
        }
        setWorkers(mergedWorkers);
      }
      if (jobsChanged && jobMap && existingJobs) {
        const mergedJobs: JobRecord[] = [];
        for (let i = insertedJobIds.length - 1; i >= 0; i -= 1) {
          const item = jobMap.get(insertedJobIds[i]!);
          if (item) {
            mergedJobs.push(item);
          }
        }
        for (const existing of existingJobs) {
          const item = jobMap.get(existing.id);
          if (item) {
            mergedJobs.push(item);
          }
        }
        setJobs(mergedJobs);
      }
      if (activeTasksChanged && nextActiveTasks) {
        setActiveTasks(nextActiveTasks);
      }
      if (hasTelemetryUpdate) {
        setLastTelemetry(nextLastTelemetry);
      }
      if (hasGoalUpdate) {
        setLastGoal(nextLastGoal);
      }
      if (nextMlHistory !== null) {
        setMlMetricsHistory(nextMlHistory);
      }
      if (newActivities.length > 0) {
        newActivities.reverse();
        setActivity((prev) => [...newActivities, ...prev].slice(0, MAX_ACTIVITY_ENTRIES));
      }
    });
  }

  let preservingWakeLockForSoftReload = false;
  const wakeLockUnsubs: Array<() => void> = [];

  function shouldPreserveWakeLock(): boolean {
    return preservingWakeLockForSoftReload || isSoftReloadActive();
  }

  const nodeWakeLock = {
    enable: (opts?: { fromGesture?: boolean }) => wakeLockManager.enable(opts),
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
    getLastNativeError: () =>
      typeof wakeLockManager.getLastNativeError === 'function'
        ? wakeLockManager.getLastNativeError()
        : null,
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

  let client = createAuthenticatedClient(initialUrl, authToken());

  function fetchWithAuth(url: string, init?: RequestInit): Promise<Response> {
    const token = authToken().trim();
    if (!token) {
      return init !== undefined ? fetch(url, init) : fetch(url);
    }
    const headers = new Headers(init?.headers);
    if (!headers.has('Authorization')) {
      headers.set('Authorization', `Bearer ${token}`);
    }
    return fetch(url, { ...init, headers });
  }
  let node: ExtendedVolunteerNode | null = null;
  let drainingNode: ExtendedVolunteerNode | null = null;
  const nodeUnsubscribes = new Map<ExtendedVolunteerNode, () => void>();
  const taskMetaById = new Map<string, { key: string; executor: string }>();
  let unsubscribeSse: (() => void) | null = null;
  let cleanupErrorCapture: (() => void) | null = null;
  let lastReportedNodeError: string | null = null;
  let lastReportedWakeLockError: string | null = null;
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
  let explicitlyStopped = false;
  let autoResubscribeRetryTimer: ReturnType<typeof setTimeout> | null = null;
  let autoResubscribeRetryAttempt = 0;
  let cleanupLifecycleListeners: (() => void) | null = null;
  let switchingCoordinator = false;
  let switchSeq = 0;
  let initialProbePromise: Promise<void> | null = null;
  let healthPollTimer: ReturnType<typeof setInterval> | null = null;
  let healthPollInFlight = false;
  let subscribeStuckTimer: ReturnType<typeof setTimeout> | null = null;
  let subscribeStuckReported = false;
  const reloadDrainTimeoutMs = options.reloadDrainTimeoutMs ?? DEFAULT_RELOAD_DRAIN_TIMEOUT_MS;

  function clearAutoResubscribeRetryTimer(): void {
    if (autoResubscribeRetryTimer !== null) {
      clearTimeout(autoResubscribeRetryTimer);
      autoResubscribeRetryTimer = null;
    }
  }

  function scheduleAutoResubscribeRetry(): void {
    if (
      disposed ||
      explicitlyStopped ||
      switchingCoordinator ||
      !getPersistedSubscribed() ||
      autoResubscribeRetryTimer !== null
    ) {
      return;
    }
    const delaysMs = [3_000, 6_000, 12_000, 15_000];
    const delay =
      delaysMs[Math.min(autoResubscribeRetryAttempt, delaysMs.length - 1)]!;
    autoResubscribeRetryAttempt += 1;
    autoResubscribeRetryTimer = setTimeout(() => {
      autoResubscribeRetryTimer = null;
      if (
        disposed ||
        explicitlyStopped ||
        switchingCoordinator ||
        !getPersistedSubscribed()
      ) {
        return;
      }
      const status = nodeStatus();
      if (status === 'idle' || status === 'error') {
        void subscribe({ fromAutoResubscribe: true });
      }
    }, delay);
  }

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
      const res = await fetchWithAuth(`${polledUrl}/api/health?_t=${Date.now()}`, {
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

  const hardReload =
    options.hardReload !== undefined
      ? () => options.hardReload!()
      : (currentHref: string) => {
          if (typeof window !== 'undefined' && typeof window.location?.reload === 'function') {
            try {
              window.location.reload();
              return;
            } catch {
              // Fall back to cache-busted navigation if location.reload throws.
            }
          }
          navigateTo(buildCacheBustedUrl(currentHref));
        };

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
    const timestamp = Date.now();
    const defaultDurationMs = level === 'error' ? 6500 : 4500;

    if (level === 'error' || level === 'warn') {
      const existing = toasts().find(
        (t) =>
          t.level === level &&
          t.message === message &&
          (t.title ?? undefined) === (opts.title ?? undefined)
      );
      if (existing) {
        const prevTimer = toastTimers.get(existing.id);
        if (prevTimer !== undefined) {
          clearTimeout(prevTimer);
          toastTimers.delete(existing.id);
        }
        const durationMs =
          opts.durationMs !== undefined
            ? opts.durationMs
            : existing.durationMs !== undefined
              ? existing.durationMs
              : defaultDurationMs;
        setToasts((prev) =>
          prev.map((t) =>
            t.id === existing.id ? { ...t, timestamp, durationMs } : t
          )
        );
        if (durationMs > 0 && !disposed) {
          const timer = setTimeout(() => {
            dismissToast(existing.id);
          }, durationMs);
          toastTimers.set(existing.id, timer);
        }
        return existing.id;
      }
    }

    toastSeq += 1;
    const id = `toast-${timestamp}-${toastSeq}`;
    const durationMs =
      opts.durationMs !== undefined ? opts.durationMs : defaultDurationMs;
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
    scheduleStorageSet(STORAGE_KEY_THEME, next);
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
      const res = await fetchWithAuth(url);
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
      const res = await fetchWithAuth(`${coordinatorUrl()}/api/diagnostics?limit=50`);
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
    const snapshotWorkers = snapshot.workers ?? [];
    const snapshotJobs = snapshot.jobs ?? [];
    const snapshotTasks = snapshot.recentTasks ?? [];

    for (const task of snapshotTasks) {
      rememberTaskJob(task.id, task.jobId);
    }

    const liveJobIds = new Set(snapshotJobs.map((job) => job.id));
    let nextHistory = mlMetricsHistory();
    let historyChanged = false;
    const existingKeys = Object.keys(nextHistory);
    if (
      existingKeys.some((key) => !liveJobIds.has(key)) ||
      existingKeys.length > MAX_ML_METRIC_JOBS
    ) {
      const keptKeys = existingKeys.filter((key) => liveJobIds.has(key));
      const cappedKeys =
        keptKeys.length > MAX_ML_METRIC_JOBS
          ? keptKeys.slice(keptKeys.length - MAX_ML_METRIC_JOBS)
          : keptKeys;
      const pruned: Record<string, MlMetricPoint[]> = {};
      for (const key of cappedKeys) {
        pruned[key] = nextHistory[key]!;
      }
      nextHistory = pruned;
      historyChanged = true;
    }

    const snapTs = snapshot.timestamp ?? Date.now();
    const recordPoint = (jobId: string | undefined, pt: MlMetricPoint | null) => {
      if (!jobId || !pt || !liveJobIds.has(jobId)) {
        return;
      }
      const updated = appendMlPointToRecord(nextHistory, jobId, pt);
      if (updated !== nextHistory) {
        nextHistory = updated;
        historyChanged = true;
      }
    };

    for (const job of snapshotJobs) {
      const jobTs = job.updatedAt ?? snapTs;
      recordPoint(
        job.id,
        extractMlPointFromContainer(job, jobTs) ??
          extractMlPointFromContainer(job.metadata, jobTs)
      );
    }
    for (const task of snapshotTasks) {
      const taskTs = task.updatedAt ?? snapTs;
      recordPoint(
        task.jobId,
        extractMlPointFromContainer(task, taskTs) ??
          extractMlPointFromContainer(task.result, taskTs)
      );
    }
    for (const worker of snapshotWorkers) {
      const pt = extractMlPointFromContainer(
        worker,
        worker.telemetry?.sampledAt ?? snapTs
      );
      if (pt) {
        const jobId = resolveJobIdForTaskOrWorker(
          worker.activeTaskId,
          undefined,
          snapshotJobs
        );
        recordPoint(jobId, pt);
      }
    }

    batch(() => {
      setWorkers(snapshotWorkers);
      setJobs(snapshotJobs);
      if (historyChanged) {
        setMlMetricsHistory(nextHistory);
      }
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
    });
  }

  async function triggerGracefulReload(
    reason?: string,
    opts?: {
      forceAutoResubscribe?: boolean;
      mode?: 'soft' | 'hard';
      whenIdle?: boolean;
    }
  ): Promise<void> {
    if (isReloading || disposed) {
      return;
    }
    isReloading = true;
    stopHealthPollTimer();
    stopSubscribeStuckTimer();

    const isHardMode = opts?.mode === 'hard';
    const isUserDraining = drainingNode !== null && node === null;
    const targetNode = node ?? drainingNode;
    const status = nodeStatus();
    const nodeState = targetNode?.getState?.();
    const wasSubscribed =
      !isUserDraining &&
      (Boolean(opts?.forceAutoResubscribe) ||
        getPersistedSubscribed() ||
        (status !== 'idle' && status !== 'error') ||
        (Boolean(node) && nodeState !== 'idle' && nodeState !== 'error'));

    const shouldTrySoftReload =
      !isHardMode &&
      (typeof options.softReload === 'function' ||
        (!options.navigateTo && typeof getAppDispose() === 'function'));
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
      isHardMode
        ? reason
          ? `Hard reloading tab (${reason})...`
          : 'Hard reloading tab...'
        : reason
          ? `Reloading for update (${reason})...`
          : 'Reloading for updated build...'
    );

    if ((wasSubscribed || isUserDraining) && targetNode) {
      if (opts?.whenIdle) {
        await targetNode.drainAndStop().catch(() => {});
      } else {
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

    if (isHardMode) {
      await Promise.resolve(hardReload(currentHref)).catch(() => {});
      return;
    }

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
        const runAutoSubscribe = () => {
          if (
            !disposed &&
            !autoResubscribeCancelled &&
            !explicitlyStopped &&
            (nodeStatus() === 'idle' || nodeStatus() === 'error')
          ) {
            void subscribe({ fromAutoResubscribe: true });
          }
        };
        if (initialProbePromise) {
          void initialProbePromise.finally(runAutoSubscribe);
        } else {
          runAutoSubscribe();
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
    if (event.type === 'snapshot') {
      cancelSseFlush();
      pendingSseEvents = [];
      sseSnapshotReceived = true;
      handleSnapshotSuccess(event.data);
    } else if (event.type === 'worker.reload') {
      if (shouldHandleReloadEvent(event.data.workerId, workerId())) {
        void triggerGracefulReload(event.data.reason, {
          mode: event.data.mode,
          whenIdle: event.data.whenIdle
        });
      }
    } else {
      pendingSseEvents.push(event);
      scheduleSseFlush();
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

    batch(() => {
      setNodeStatus(mapVolunteerState(snapshot));
      setWorkerId(snapshot.worker?.id ?? null);
      if (snapshot.capabilities) {
        setCapabilities(snapshot.capabilities);
      }
      setWakeLockActive(snapshot.wakeLockActive);
      setWakeLockNeedsGesture(Boolean(snapshot.wakeLockNeedsGesture));
      setCompletedCount(snapshot.telemetry.completed);
      setFailedCount(snapshot.telemetry.failed);
      setAvgDurationMs(
        snapshot.telemetry.completed > 0 || snapshot.telemetry.failed > 0
          ? snapshot.telemetry.avgMs
          : null
      );
      const nextSamples = snapshot.telemetry.samples ?? [];
      setTelemetrySamples((prev) =>
        sameTelemetrySamples(prev, nextSamples) ? prev : nextSamples
      );
      setReconnectAttempts(snapshot.reconnectAttempts ?? 0);
      setLastTelemetry(snapshot.lastTelemetry ?? null);
      setLastGoal(snapshot.lastGoal ?? null);
      setActiveTasks((prev) => {
        if (snapshot.activeTasks.length === 0 && prev.length === 0) {
          return prev;
        }
        const prevById = new Map(prev.map((entry) => [entry.task.id, entry]));
        const nextList = [...snapshot.activeTasks]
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
        return sameActiveTaskList(prev, nextList) ? prev : nextList;
      });
      if (snapshot.lastError) {
        setErrorMessage(snapshot.lastError);
      } else {
        setErrorMessage(null);
      }
    });

    if (snapshot.lastError) {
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
    }
  }

  function createNodeInstance(): ExtendedVolunteerNode {
    const nodeOptions: ExtendedVolunteerNodeOptions = {
      client,
      workerId: stableDeviceWorkerId,
      workerName: deviceName().trim() || undefined,
      tags: parseTagsInput(tagsInput()),
      maxConcurrency: concurrency(),
      gpuConcurrency: 1,
      useWakeLock: wakeLockEnabled(),
      wakeLock: nodeWakeLock,
      runBenchmarkOnProbe: true,
      externalEvents: true,
      probeFn: async (probeOpts) => {
        const probed = await probeCapabilities({
          tags: parseTagsInput(tagsInput()),
          runBenchmark: probeOpts?.runBenchmark ?? true
        });
        const withVersion = {
          ...probed,
          workerVersion: detectUiWorkerVersion(knownBuildVersion)
        };
        if (!hasExplicitSavedConcurrency && isConstrainedBrowser(withVersion)) {
          setConcurrencySignal(1);
          instance.setMaxConcurrency(1);
        }
        return withVersion;
      },
      onWakeLockChange: (state: WakeLockState) => {
        if (!disposed && (instance === node || (node === null && instance === drainingNode))) {
          setWakeLockActive(state.active);
          setWakeLockNeedsGesture(state.needsGesture);
          if (state.needsGesture) {
            const nativeErr =
              typeof wakeLockManager.getLastNativeError === 'function'
                ? wakeLockManager.getLastNativeError()
                : null;
            if (nativeErr && nativeErr !== lastReportedWakeLockError) {
              lastReportedWakeLockError = nativeErr;
              reportClientDiagnostic(coordinatorUrl(), {
                source: 'engine',
                level: 'warn',
                category: 'worker.wake_lock',
                message: `Screen wake lock waiting for tap: ${nativeErr}`,
                ...(workerId() ? { workerId: workerId()! } : {}),
                context: {
                  layers: state.layers,
                  visibilityState:
                    typeof document !== 'undefined' ? document.visibilityState : 'unknown'
                }
              });
            }
          } else if (state.layers?.native) {
            lastReportedWakeLockError = null;
          }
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
        : {
            ...(await probeCapabilities({
              tags: parseTagsInput(tagsInput()),
              runBenchmark
            })),
            workerVersion: detectUiWorkerVersion(knownBuildVersion)
          };
      if (disposed) {
        return;
      }
      if (!hasExplicitSavedConcurrency && isConstrainedBrowser(probed)) {
        setConcurrencySignal(1);
        node?.setMaxConcurrency(1);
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
        `Probed ${probed.cores} cores, GPU: ${probed.webgpu ? 'WebGPU' : 'none'}, CPU: ${(probed.cpuGflops ?? 0).toFixed(1)} GFLOPS${probed.gpuGflops && probed.gpuGflops > 0 ? `, GPU: ${probed.gpuGflops >= 1000 ? `${(probed.gpuGflops / 1000).toFixed(2)} TFLOPS` : `${probed.gpuGflops.toFixed(1)} GFLOPS`}` : ''}`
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
    const persistedSubscribed = getPersistedSubscribed();
    shouldAutoResubscribe =
      !autoResubscribeCancelled &&
      !explicitlyStopped &&
      (sessionAutoResubscribe || memAutoResubscribe || persistedSubscribed);
    if (!cleanupLifecycleListeners) {
      const cleanups: Array<() => void> = [];
      const handleLifecycleRestore = (isBfcacheRestore: boolean) => {
        if (disposed || explicitlyStopped || switchingCoordinator || isReloading) {
          return;
        }
        if (isBfcacheRestore && !sseConnected()) {
          connectClusterFeed();
        }
        if (!getPersistedSubscribed()) {
          return;
        }
        const status = nodeStatus();
        if (status === 'idle' || status === 'error') {
          void subscribe({ fromAutoResubscribe: true });
        }
      };
      if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
        const onPageShow = (event: PageTransitionEvent) => {
          if (event.persisted) {
            handleLifecycleRestore(true);
          }
        };
        window.addEventListener('pageshow', onPageShow);
        cleanups.push(() => window.removeEventListener('pageshow', onPageShow));
      }
      if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
        const onVisibilityChange = () => {
          if (document.visibilityState === 'visible') {
            handleLifecycleRestore(false);
          }
        };
        document.addEventListener('visibilitychange', onVisibilityChange);
        cleanups.push(() =>
          document.removeEventListener('visibilitychange', onVisibilityChange)
        );
      }
      cleanupLifecycleListeners = () => {
        for (const fn of cleanups) {
          fn();
        }
      };
    }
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
    clearAutoResubscribeRetryTimer();
    if (!preserveWakeLock) {
      setWakeLockNeedsGesture(false);
    }
    stopHealthPollTimer();
    stopSubscribeStuckTimer();
    cancelSseFlush();
    pendingSseEvents = [];
    flushPendingStorageWrites();
    clearAllToastTimers();
    if (cleanupLifecycleListeners) {
      cleanupLifecycleListeners();
      cleanupLifecycleListeners = null;
    }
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

  async function subscribe(subscribeOpts?: { fromAutoResubscribe?: boolean }) {
    autoResubscribeCancelled = true;
    explicitlyStopped = false;
    clearAutoResubscribeRetryTimer();
    if (switchingCoordinator || disposed) {
      return;
    }
    setPersistedSubscribed(true);
    setErrorMessage(null);
    const activeNode = ensureNode();
    try {
      const worker = await activeNode.subscribe();
      if (disposed || activeNode !== node) {
        return;
      }
      autoResubscribeRetryAttempt = 0;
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
      if (
        subscribeOpts?.fromAutoResubscribe &&
        getPersistedSubscribed() &&
        !explicitlyStopped
      ) {
        scheduleAutoResubscribeRetry();
      }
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
    explicitlyStopped = true;
    clearAutoResubscribeRetryTimer();
    setPersistedSubscribed(false);
    consumeAutoResubscribeFlag();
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
    explicitlyStopped = true;
    clearAutoResubscribeRetryTimer();
    setPersistedSubscribed(false);
    consumeAutoResubscribeFlag();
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
    scheduleStorageSet(STORAGE_KEY_NAME, name);
    node?.setWorkerName?.(name);
  }

  function setConcurrency(value: number) {
    const clamped = Math.max(1, Math.min(8, Math.floor(value || 1)));
    hasExplicitSavedConcurrency = true;
    setConcurrencySignal(clamped);
    scheduleStorageSet(STORAGE_KEY_CONCURRENCY, String(clamped));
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
            setWakeLockNeedsGesture(false);
          }
        })
        .catch(() => {});
    } else if (nodeStatus() === 'online' || nodeStatus() === 'busy') {
      void wakeLockManager
        .enable({ fromGesture: true })
        .then((active) => {
          if (!disposed && seq === wakeLockSeq) {
            const wlState =
              typeof wakeLockManager.getState === 'function'
                ? wakeLockManager.getState()
                : { active, needsGesture: false };
            setWakeLockActive(wlState.active);
            setWakeLockNeedsGesture(wlState.needsGesture);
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
      .enable({ fromGesture: true })
      .then((active) => {
        if (!disposed && seq === wakeLockSeq) {
          const wlState =
            typeof wakeLockManager.getState === 'function'
              ? wakeLockManager.getState()
              : { active, needsGesture: false };
          setWakeLockActive(wlState.active);
          setWakeLockNeedsGesture(wlState.needsGesture);
        }
      })
      .catch(() => {});
  }

  function setTagsInput(raw: string) {
    setTagsInputSignal(raw);
    scheduleStorageSet(STORAGE_KEY_TAGS, raw);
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
      client = createAuthenticatedClient(normalized, authToken());
      cancelSseFlush();
      pendingSseEvents = [];
      taskMetaById.clear();
      taskToJobId.clear();
      setWorkerId(null);
      setCoordinatorUrl(normalized);
      setServerHttpsUrl(null);
      setWorkers([]);
      setJobs([]);
      setMlMetricsHistory({});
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

  async function applyAuthToken(rawToken: string) {
    const trimmed = rawToken.trim();
    if (trimmed) {
      safeSessionSet(STORAGE_KEY_AUTH_TOKEN, trimmed);
    } else {
      safeSessionRemove(STORAGE_KEY_AUTH_TOKEN);
    }
    setAuthTokenSignal(trimmed);

    const isUserDraining = drainingNode !== null && node === null;
    const wasSubscribed =
      !isUserDraining && nodeStatus() !== 'idle' && nodeStatus() !== 'error';
    const seq = ++switchSeq;
    switchingCoordinator = true;
    try {
      if (wasSubscribed) {
        await teardownNode(true);
        if (disposed || seq !== switchSeq) {
          return;
        }
      }
      client = createAuthenticatedClient(coordinatorUrl(), trimmed);
      setSseConnected(false);
      pushActivity(
        'info',
        'coordinator',
        trimmed ? 'Access token updated' : 'Access token cleared'
      );
      pushToast(
        'info',
        trimmed ? 'Access token saved – reconnecting.' : 'Access token cleared.'
      );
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

  async function launchDemoJob(
    kind: DemoJobKind = 'mandelbrot',
    opts: { autoSubscribeIfIdle?: boolean } = {}
  ): Promise<void> {
    const hasOnlineWorker = workers().some((w) => w.status !== 'offline');
    if (opts.autoSubscribeIfIdle || !hasOnlineWorker) {
      const status = nodeStatus();
      if (status === 'idle' || status === 'error') {
        if (!hasOnlineWorker) {
          pushToast(
            'info',
            'No online workers detected – subscribing this tab to run the demo.'
          );
        }
        await subscribe();
        if (disposed || nodeStatus() === 'error') {
          return;
        }
      } else if (status === 'paused') {
        if (!hasOnlineWorker) {
          pushToast(
            'info',
            'No online workers detected – resuming this tab to run the demo.'
          );
        }
        await resume();
        if (disposed || nodeStatus() === 'error') {
          return;
        }
      }
    }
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
      const res = await fetchWithAuth(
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
    const res = await fetchWithAuth(`${coordinatorUrl()}/api/jobs/${encodeURIComponent(jobId)}`);
    if (!res.ok) {
      throw new Error(`Failed to fetch job results (HTTP ${res.status})`);
    }
    const data = (await res.json()) as { tasks?: TaskRecord[] };
    return data.tasks ?? [];
  }

  async function pruneCompletedJobs(): Promise<boolean> {
    setJobActionBusy(true);
    try {
      const res = await fetchWithAuth(`${coordinatorUrl()}/api/jobs/prune`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({})
      });
      if (disposed) {
        return false;
      }
      if (!res.ok) {
        throw new Error(`Clear completed failed (HTTP ${res.status})`);
      }
      const data = (await res.json().catch(() => null)) as {
        deletedCount?: unknown;
        deletedJobIds?: unknown;
      } | null;
      if (disposed) {
        return false;
      }
      const deletedIds = Array.isArray(data?.deletedJobIds)
        ? new Set(
            data.deletedJobIds.filter((id): id is string => typeof id === 'string')
          )
        : null;
      setJobs((prev) =>
        deletedIds
          ? prev.filter((j) => !deletedIds.has(j.id))
          : prev.filter(
              (j) =>
                j.status !== 'completed' &&
                j.status !== 'failed' &&
                j.status !== 'cancelled'
            )
      );
      setMlMetricsHistory((prev) => {
        const liveIds = new Set(jobs().map((j) => j.id));
        const keys = Object.keys(prev);
        if (keys.every((k) => liveIds.has(k))) {
          return prev;
        }
        const next: Record<string, MlMetricPoint[]> = {};
        for (const k of keys) {
          if (liveIds.has(k)) {
            next[k] = prev[k]!;
          }
        }
        return next;
      });
      const count =
        typeof data?.deletedCount === 'number' && Number.isFinite(data.deletedCount)
          ? data.deletedCount
          : deletedIds
            ? deletedIds.size
            : undefined;
      const msg =
        count !== undefined
          ? `Cleared ${count} finished ${count === 1 ? 'job' : 'jobs'}`
          : 'Cleared finished jobs';
      pushActivity('info', 'jobs', msg);
      pushToast('info', msg, { title: 'Jobs Cleared' });
      return true;
    } catch (error) {
      if (!disposed) {
        const msg =
          error instanceof Error ? error.message : 'Failed to clear completed jobs';
        pushActivity('warn', 'jobs', msg);
        pushToast('error', msg, { title: 'Clear Failed' });
      }
      return false;
    } finally {
      if (!disposed) {
        setJobActionBusy(false);
      }
    }
  }

  async function cancelTask(taskId: string, jobId?: string): Promise<boolean> {
    const trimmedId = taskId.trim();
    if (!trimmedId) {
      return false;
    }
    try {
      const res = await fetchWithAuth(
        `${coordinatorUrl()}/api/tasks/${encodeURIComponent(trimmedId)}/cancel`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({})
        }
      );
      if (disposed) {
        return false;
      }
      if (!res.ok) {
        const msg =
          res.status === 404
            ? `Task cancel endpoint unavailable for ${trimmedId.slice(0, 8)} (HTTP 404)`
            : `Failed to cancel task ${trimmedId.slice(0, 8)} (HTTP ${res.status})`;
        pushActivity('warn', 'queue', msg);
        pushToast('warn', msg, { title: 'Task Cancel Unavailable' });
        return false;
      }
      const data = (await res.json().catch(() => null)) as {
        job?: JobRecord;
      } | null;
      if (!disposed && data?.job?.id) {
        setJobs((prev) => upsertById(prev, data.job!));
      }
      const msg = `Cancelled task ${trimmedId.slice(0, 8)}`;
      pushActivity('warn', 'queue', msg);
      pushToast('warn', msg, { title: 'Task Cancelled' });
      return true;
    } catch (error) {
      if (!disposed) {
        const msg =
          error instanceof Error ? error.message : 'Failed to cancel task';
        pushActivity('warn', 'queue', msg);
        pushToast('error', msg, {
          title: 'Task Cancel Failed',
          ...(jobId ? {} : {})
        });
      }
      return false;
    }
  }

  async function retryTask(taskId: string, jobId?: string): Promise<boolean> {
    const trimmedId = taskId.trim();
    if (!trimmedId) {
      return false;
    }
    try {
      const res = await fetchWithAuth(
        `${coordinatorUrl()}/api/tasks/${encodeURIComponent(trimmedId)}/retry`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({})
        }
      );
      if (disposed) {
        return false;
      }
      if (!res.ok) {
        const msg =
          res.status === 404
            ? `Task retry endpoint unavailable for ${trimmedId.slice(0, 8)} (HTTP 404)`
            : `Failed to retry task ${trimmedId.slice(0, 8)} (HTTP ${res.status})`;
        pushActivity('warn', 'queue', msg);
        pushToast('warn', msg, { title: 'Task Retry Unavailable' });
        return false;
      }
      const data = (await res.json().catch(() => null)) as {
        job?: JobRecord;
      } | null;
      if (!disposed && data?.job?.id) {
        setJobs((prev) => upsertById(prev, data.job!));
      }
      const msg = `Retried task ${trimmedId.slice(0, 8)}`;
      pushActivity('info', 'queue', msg);
      pushToast('info', msg, { title: 'Task Retried' });
      return true;
    } catch (error) {
      if (!disposed) {
        const msg =
          error instanceof Error ? error.message : 'Failed to retry task';
        pushActivity('warn', 'queue', msg);
        pushToast('error', msg, {
          title: 'Task Retry Failed',
          ...(jobId ? {} : {})
        });
      }
      return false;
    }
  }

  async function removeOfflineWorker(workerIdToRemove: string): Promise<boolean> {
    const trimmedId = workerIdToRemove.trim();
    if (!trimmedId) {
      return false;
    }
    try {
      const res = await fetchWithAuth(
        `${coordinatorUrl()}/api/workers/${encodeURIComponent(trimmedId)}`,
        { method: 'DELETE' }
      );
      if (disposed) {
        return false;
      }
      if (res.ok) {
        setWorkers((prev) => prev.filter((w) => w.id !== trimmedId));
        pushActivity('info', 'fleet', `Removed offline worker ${trimmedId}`);
        return true;
      }
      if (res.status === 404) {
        pushActivity(
          'warn',
          'fleet',
          `Worker ${trimmedId} could not be removed (HTTP 404)`
        );
        return false;
      }
      pushActivity(
        'warn',
        'fleet',
        `Failed to remove worker ${trimmedId} (HTTP ${res.status})`
      );
      return false;
    } catch (error) {
      if (!disposed) {
        const msg =
          error instanceof Error ? error.message : 'Failed to remove offline worker';
        pushActivity('warn', 'fleet', msg);
      }
      return false;
    }
  }

  async function pruneOfflineWorkers(): Promise<boolean> {
    try {
      const res = await fetchWithAuth(`${coordinatorUrl()}/api/workers/prune`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({})
      });
      if (disposed) {
        return false;
      }
      if (res.ok) {
        const data = (await res.json().catch(() => null)) as {
          deletedWorkerIds?: unknown;
        } | null;
        const deletedIds = Array.isArray(data?.deletedWorkerIds)
          ? new Set(
              data.deletedWorkerIds.filter((id): id is string => typeof id === 'string')
            )
          : null;
        setWorkers((prev) =>
          deletedIds
            ? prev.filter((w) => !deletedIds.has(w.id))
            : prev.filter((w) => w.status !== 'offline')
        );
        pushActivity('info', 'fleet', 'Pruned offline workers');
        return true;
      }
      if (res.status === 404) {
        pushActivity(
          'warn',
          'fleet',
          'Coordinator does not support pruning offline workers (HTTP 404)'
        );
        return false;
      }
      pushActivity(
        'warn',
        'fleet',
        `Failed to prune offline workers (HTTP ${res.status})`
      );
      return false;
    } catch (error) {
      if (!disposed) {
        const msg =
          error instanceof Error ? error.message : 'Failed to prune offline workers';
        pushActivity('warn', 'fleet', msg);
      }
      return false;
    }
  }

  async function drainWorker(targetWorkerId: string, whenIdle = true): Promise<boolean> {
    const trimmedId = targetWorkerId.trim();
    if (!trimmedId) {
      return false;
    }
    try {
      let res = await fetchWithAuth(
        `${coordinatorUrl()}/api/workers/${encodeURIComponent(trimmedId)}/drain`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ whenIdle })
        }
      );
      if (!disposed && (res.status === 404 || res.status === 405 || res.status === 501)) {
        res = await fetchWithAuth(`${coordinatorUrl()}/api/workers/reload`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ workerId: trimmedId, whenIdle })
        });
      }
      if (disposed) {
        return false;
      }
      if (!res.ok) {
        const msg = `Failed to drain worker ${trimmedId.slice(0, 12)} (HTTP ${res.status})`;
        pushActivity('warn', 'fleet', msg);
        pushToast('warn', msg, { title: 'Worker Drain Failed' });
        return false;
      }
      const data = (await res.json().catch(() => null)) as {
        worker?: WorkerRecord;
      } | null;
      if (!disposed) {
        if (data?.worker?.id) {
          setWorkers((prev) => upsertById(prev, data.worker!));
        } else {
          setWorkers((prev) =>
            prev.map((w) =>
              w.id === trimmedId ? { ...w, status: 'draining' as const } : w
            )
          );
        }
      }
      pushActivity('info', 'fleet', `Draining worker ${trimmedId}`);
      pushToast('info', `Draining worker ${trimmedId.slice(0, 12)}`, {
        title: 'Worker Draining'
      });
      return true;
    } catch (error) {
      if (!disposed) {
        const msg =
          error instanceof Error ? error.message : 'Failed to drain worker';
        pushActivity('warn', 'fleet', msg);
        pushToast('error', msg, { title: 'Worker Drain Failed' });
      }
      return false;
    }
  }

  async function hardReloadWorker(targetWorkerId: string): Promise<boolean> {
    const trimmedId = targetWorkerId.trim();
    if (!trimmedId) {
      return false;
    }
    try {
      const res = await fetchWithAuth(`${coordinatorUrl()}/api/workers/reload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          workerId: trimmedId,
          mode: 'hard',
          reason: 'operator-hard-reload'
        })
      });
      if (disposed) {
        return false;
      }
      if (!res.ok) {
        const msg = `Failed to hard reload worker ${trimmedId.slice(0, 12)} (HTTP ${res.status})`;
        pushActivity('warn', 'fleet', msg);
        pushToast('warn', msg, { title: 'Hard Reload Failed' });
        return false;
      }
      pushActivity('warn', 'fleet', `Hard reload sent to worker ${trimmedId}`);
      pushToast('info', `Hard reload sent to ${trimmedId.slice(0, 12)}`, {
        title: 'Hard Reload Sent'
      });
      return true;
    } catch (error) {
      if (!disposed) {
        const msg =
          error instanceof Error ? error.message : 'Failed to hard reload worker';
        pushActivity('warn', 'fleet', msg);
        pushToast('error', msg, { title: 'Hard Reload Failed' });
      }
      return false;
    }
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
    authToken,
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
    mlMetricsHistory,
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
    applyAuthToken,
    launchDemoJob,
    enqueueJob,
    cancelJob,
    pruneCompletedJobs,
    cancelTask,
    retryTask,
    fetchJobResults,
    removeOfflineWorker,
    pruneOfflineWorkers,
    drainWorker,
    hardReloadWorker,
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
