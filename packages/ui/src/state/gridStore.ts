import { createSignal } from 'solid-js';
import {
  GridClient,
  VolunteerNode,
  WakeLockManager,
  probeCapabilities,
  type ActivityEntry as EngineActivityEntry,
  type TelemetrySample,
  type VolunteerNodeSnapshot
} from '@tabgrid/engine';
import type {
  ClusterSnapshot,
  DeviceCapabilities,
  GridEvent,
  JobRecord,
  JobSpec,
  MetricsSnapshot,
  TaskRecord,
  WorkerRecord
} from '@tabgrid/protocol';
import type { ActivityEntry, ActivityLevel } from '../components/ActivityFeed';
import type { ToastItem, ToastLevel } from '../components/ToastHost';
import type { ActiveTaskView, NodeLifecycleState } from '../components/VolunteerHero';
import {
  buildDemoJobSpec,
  getDefaultDeviceName,
  parseTagsInput,
  type DemoJobKind
} from '../utils/format';

export type MetricsRange = '1h' | '24h' | '7d' | 'all';
export type ThemeMode = 'dark' | 'light';

const MAX_ACTIVITY_ENTRIES = 200;
const MAX_TOASTS = 5;
const STORAGE_KEY_NAME = 'tabgrid.deviceName';
const STORAGE_KEY_TAGS = 'tabgrid.tags';
const STORAGE_KEY_CONCURRENCY = 'tabgrid.concurrency';
const STORAGE_KEY_URL = 'tabgrid.coordinatorUrl';
const STORAGE_KEY_THEME = 'tabgrid.theme';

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

function getDefaultCoordinatorUrl(): string {
  const saved = safeStorageGet(STORAGE_KEY_URL);
  if (saved && saved.trim().length > 0) {
    return saved.trim().replace(/\/+$/, '');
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
  return 'dark';
}

function syncThemeToDom(mode: ThemeMode): void {
  try {
    if (typeof document !== 'undefined' && document.documentElement) {
      document.documentElement.dataset.theme = mode;
    }
  } catch {
    // Ignore DOM access errors in non-browser environments.
  }
}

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

  const [capabilities, setCapabilities] = createSignal<DeviceCapabilities | null>(
    options.initialCapabilities ?? null
  );
  const [probing, setProbing] = createSignal(false);
  const [benchmarking, setBenchmarking] = createSignal(false);
  const [nodeStatus, setNodeStatus] = createSignal<NodeLifecycleState>('idle');
  const [workerId, setWorkerId] = createSignal<string | null>(null);
  const [deviceName, setDeviceNameSignal] = createSignal(
    safeStorageGet(STORAGE_KEY_NAME) ?? ''
  );
  const [concurrency, setConcurrencySignal] = createSignal(initialConcurrency);
  const [wakeLockEnabled, setWakeLockEnabledSignal] = createSignal(true);
  const [wakeLockActive, setWakeLockActive] = createSignal(false);
  const [tagsInput, setTagsInputSignal] = createSignal(
    safeStorageGet(STORAGE_KEY_TAGS) ?? ''
  );
  const [coordinatorUrl, setCoordinatorUrl] = createSignal(initialUrl);
  const [sseConnected, setSseConnected] = createSignal(false);

  const [workers, setWorkers] = createSignal<WorkerRecord[]>([]);
  const [jobs, setJobs] = createSignal<JobRecord[]>([]);
  const [activeTasks, setActiveTasks] = createSignal<ActiveTaskView[]>([]);
  const [completedCount, setCompletedCount] = createSignal(0);
  const [failedCount, setFailedCount] = createSignal(0);
  const [avgDurationMs, setAvgDurationMs] = createSignal<number | null>(null);
  const [telemetrySamples, setTelemetrySamples] = createSignal<TelemetrySample[]>([]);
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

  const wakeLockManager = new WakeLockManager();
  let client = new GridClient(initialUrl);
  let node: VolunteerNode | null = null;
  let unsubscribeNode: (() => void) | null = null;
  let unsubscribeSse: (() => void) | null = null;
  let disposed = false;
  let metricsRequestSeq = 0;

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
    const range = override?.range ?? metricsRange();
    const workerFilter =
      override && 'workerId' in override
        ? override.workerId ?? null
        : selectedMetricsWorkerId();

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
      }
    } finally {
      if (!disposed && reqId === metricsRequestSeq) {
        setMetricsLoading(false);
      }
    }
  }

  function setMetricsRange(range: MetricsRange) {
    setMetricsRangeSignal(range);
    void fetchMetrics({ range });
  }

  function setSelectedMetricsWorkerId(nextWorkerId: string | null) {
    const normalized = nextWorkerId && nextWorkerId.trim().length > 0 ? nextWorkerId.trim() : null;
    setSelectedMetricsWorkerIdSignal(normalized);
    void fetchMetrics({ workerId: normalized });
  }

  function applyClusterSnapshot(snapshot: ClusterSnapshot) {
    setWorkers(snapshot.workers ?? []);
    setJobs(snapshot.jobs ?? []);
  }

  function handleGridEvent(event: GridEvent) {
    switch (event.type) {
      case 'snapshot':
        applyClusterSnapshot(event.data);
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
  }

  function connectClusterFeed() {
    if (unsubscribeSse) {
      unsubscribeSse();
      unsubscribeSse = null;
    }

    void client
      .getSnapshot()
      .then((snap) => {
        if (!disposed) {
          applyClusterSnapshot(snap);
        }
      })
      .catch((error: unknown) => {
        if (!disposed) {
          pushActivity(
            'warn',
            'coordinator',
            error instanceof Error
              ? `Snapshot unavailable: ${error.message}`
              : 'Coordinator snapshot unavailable'
          );
        }
      });

    unsubscribeSse = client.subscribeEvents(
      (event) => {
        if (!disposed) {
          handleGridEvent(event);
        }
      },
      (connected) => {
        if (!disposed) {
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
    setActiveTasks(
      snapshot.activeTasks.map((task) => ({
        task,
        progress: task.progress ?? 0,
        message: task.progressMessage,
        startedAt: task.startedAt ?? Date.now()
      }))
    );
    if (snapshot.lastError) {
      setErrorMessage(snapshot.lastError);
    }
  }

  function createNodeInstance(): VolunteerNode {
    const instance = new VolunteerNode({
      client,
      workerName: deviceName().trim() || undefined,
      tags: parseTagsInput(tagsInput()),
      maxConcurrency: concurrency(),
      useWakeLock: wakeLockEnabled(),
      wakeLock: wakeLockManager,
      runBenchmarkOnProbe: true,
      onActivity: (entry: EngineActivityEntry) => {
        pushActivity(entry.level, 'worker', entry.message, entry.timestamp);
      }
    });
    unsubscribeNode = instance.onStateChange((_state, snapshot) => {
      if (!disposed) {
        syncNodeSnapshot(snapshot);
      }
    });
    return instance;
  }

  function ensureNode(): VolunteerNode {
    if (!node) {
      node = createNodeInstance();
    }
    return node;
  }

  async function teardownNode(force = false) {
    if (node) {
      const target = node;
      node = null;
      if (force) {
        await target.stopNow().catch(() => {});
      } else {
        await target.drainAndStop().catch(() => {});
      }
    }
    if (unsubscribeNode) {
      unsubscribeNode();
      unsubscribeNode = null;
    }
    setNodeStatus('idle');
    setActiveTasks([]);
    setWakeLockActive(false);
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
      const msg = error instanceof Error ? error.message : 'Capability probe failed';
      setErrorMessage(msg);
      pushActivity('error', 'probe', msg);
      pushToast('error', msg, { title: 'Capability Probe Failed' });
    } finally {
      setProbing(false);
      setBenchmarking(false);
    }
  }

  async function init() {
    connectClusterFeed();
    void fetchMetrics();
    await reprobeCapabilities(true);
  }

  async function dispose() {
    disposed = true;
    clearAllToastTimers();
    if (unsubscribeSse) {
      unsubscribeSse();
      unsubscribeSse = null;
    }
    await teardownNode(true);
    await wakeLockManager.disable().catch(() => {});
  }

  async function subscribe() {
    setErrorMessage(null);
    const activeNode = ensureNode();
    try {
      const worker = await activeNode.subscribe();
      const label = worker.name || worker.id;
      setWorkerId(worker.id);
      setWorkers((prev) => upsertById(prev, worker));
      pushActivity('success', 'worker', `Subscribed to grid as ${label}`);
      pushToast('success', `Connected to grid as ${label}`, { title: 'Subscribed' });
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Failed to subscribe to coordinator';
      setErrorMessage(msg);
      setNodeStatus('error');
      pushActivity('error', 'worker', msg);
      pushToast('error', msg, { title: 'Subscribe Failed' });
    }
  }

  function pause() {
    node?.pause();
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
    try {
      await node.resume();
      pushToast('info', 'Volunteer resumed and accepting tasks.');
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Failed to resume volunteer node';
      setErrorMessage(msg);
      pushActivity('error', 'worker', msg);
      pushToast('error', msg, { title: 'Resume Failed' });
    }
  }

  async function drain() {
    if (!node) {
      return;
    }
    const hadActive = activeTasks().length > 0;
    pushToast(
      'info',
      hadActive
        ? 'Draining active tasks before disconnecting...'
        : 'Disconnecting volunteer node...'
    );
    await node.drainAndStop();
    setNodeStatus('idle');
    setActiveTasks([]);
    setWakeLockActive(false);
    pushToast('success', 'Volunteer drained and disconnected cleanly.', {
      title: 'Drained'
    });
  }

  async function stop() {
    await teardownNode(true);
    pushActivity('warn', 'worker', 'Volunteer node stopped immediately');
    pushToast('warn', 'Volunteer node stopped immediately.', { title: 'Stopped' });
  }

  function setDeviceName(name: string) {
    setDeviceNameSignal(name);
    safeStorageSet(STORAGE_KEY_NAME, name);
  }

  function setConcurrency(value: number) {
    const clamped = Math.max(1, Math.min(8, Math.floor(value || 1)));
    setConcurrencySignal(clamped);
    safeStorageSet(STORAGE_KEY_CONCURRENCY, String(clamped));
    node?.setMaxConcurrency(clamped);
  }

  function setWakeLockEnabled(enabled: boolean) {
    setWakeLockEnabledSignal(enabled);
    if (!enabled) {
      void wakeLockManager.disable().then(() => setWakeLockActive(false));
    } else if (nodeStatus() === 'online' || nodeStatus() === 'busy') {
      void wakeLockManager.enable().then((active) => setWakeLockActive(active));
    }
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
    const normalized = rawUrl.trim().replace(/\/+$/, '');
    if (!normalized) {
      return;
    }
    const wasSubscribed = nodeStatus() !== 'idle' && nodeStatus() !== 'error';
    await teardownNode(true);
    setCoordinatorUrl(normalized);
    safeStorageSet(STORAGE_KEY_URL, normalized);
    client = new GridClient(normalized);
    setErrorMessage(null);
    pushActivity('info', 'coordinator', `Switched coordinator to ${normalized}`);
    pushToast('info', `Coordinator set to ${normalized}`);
    connectClusterFeed();
    void fetchMetrics();
    if (wasSubscribed) {
      await subscribe();
    }
  }

  async function enqueueJob(spec: JobSpec): Promise<void> {
    setJobActionBusy(true);
    setErrorMessage(null);
    try {
      const response = await client.createJob(spec);
      if (response?.job) {
        setJobs((prev) => upsertById(prev, response.job));
        const msg = `Enqueued "${response.job.name}" (${response.job.totalTasks} tasks)`;
        pushActivity('success', 'jobs', msg);
        pushToast('success', msg, { title: 'Job Launched' });
      }
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Failed to enqueue job';
      setErrorMessage(msg);
      pushActivity('error', 'jobs', msg);
      pushToast('error', msg, { title: 'Job Launch Failed' });
      throw error;
    } finally {
      setJobActionBusy(false);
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
      if (!res.ok) {
        throw new Error(`Cancel failed (HTTP ${res.status})`);
      }
      const data = (await res.json()) as { job?: JobRecord } | JobRecord;
      const updated = 'job' in data && data.job ? data.job : (data as JobRecord);
      if (updated?.id) {
        setJobs((prev) => upsertById(prev, updated));
      }
      const msg = `Cancelled job ${jobId.slice(0, 8)}`;
      pushActivity('warn', 'jobs', msg);
      pushToast('warn', msg, { title: 'Job Cancelled' });
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Failed to cancel job';
      setErrorMessage(msg);
      pushActivity('error', 'jobs', msg);
      pushToast('error', msg, { title: 'Cancel Failed' });
    } finally {
      setJobActionBusy(false);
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
    tagsInput,
    coordinatorUrl,
    sseConnected,
    workers,
    jobs,
    activeTasks,
    completedCount,
    failedCount,
    avgDurationMs,
    telemetrySamples,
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
    setTagsInput,
    applyCoordinatorUrl,
    launchDemoJob,
    enqueueJob,
    cancelJob,
    fetchJobResults,
    clearActivity,
    fetchMetrics,
    setMetricsRange,
    setSelectedMetricsWorkerId,
    setTheme,
    toggleTheme,
    pushToast,
    dismissToast
  };
}
