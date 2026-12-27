import { For, Show, createEffect, createMemo, createSignal, onCleanup } from 'solid-js';
import type { JobRecord, TaskRecord } from '@tabgrid/protocol';
import type { MlMetricPoint } from '../state/gridStore';
import {
  formatDuration,
  formatPercent,
  formatRelativeTime,
  getJobProgress
} from '../utils/format';
import type { DemoJobKind } from '../utils/format';
import { MandelbrotMosaic, type MandelbrotTile } from './MandelbrotMosaic';
import { LiveTelemetryDrawer, type LiveInspectTarget } from './LiveTelemetryDrawer';
import {
  MetricSparkline,
  buildLossSparklineSeries,
  type MetricSparklineSeries
} from './MetricSparkline';

export interface JobsPanelProps {
  jobs: JobRecord[];
  busyAction?: boolean;
  onlineWorkerCount?: number;
  coordinatorUrl?: string;
  authToken?: string;
  mlMetricsHistory?: Record<string, MlMetricPoint[]>;
  onLaunchDemo: (kind: DemoJobKind) => void;
  onOpenEnqueueModal: () => void;
  onCancelJob: (jobId: string) => void;
  onPruneCompletedJobs?: () => void | Promise<unknown>;
  onCancelTask?: (taskId: string, jobId: string) => void | Promise<unknown>;
  onRetryTask?: (taskId: string, jobId: string) => void | Promise<unknown>;
  onFetchJobResults: (jobId: string) => Promise<TaskRecord[]>;
}

const STORAGE_KEY_AUTH_TOKEN = 'tabgrid.authToken';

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

function normalizeBaseUrl(raw?: string): string {
  return (raw ?? '').trim().replace(/\/+$/, '');
}

function buildJsonHeaders(explicitToken?: string): HeadersInit {
  const token = readAuthToken(explicitToken);
  return token
    ? { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` }
    : { 'Content-Type': 'application/json' };
}

function jobBadgeClasses(status: JobRecord['status']): { pill: string; dot: string } {
  switch (status) {
    case 'completed':
      return {
        pill: 'border-ok/20 bg-ok/[0.08] text-ok',
        dot: 'bg-ok'
      };
    case 'running':
      return {
        pill: 'border-secondary/25 bg-secondary/[0.08] text-secondary',
        dot: 'bg-secondary'
      };
    case 'failed':
      return {
        pill: 'border-err/20 bg-err/[0.08] text-err',
        dot: 'bg-err'
      };
    case 'cancelled':
      return {
        pill: 'border-warn/20 bg-warn/[0.08] text-warn',
        dot: 'bg-warn'
      };
    default:
      return {
        pill: 'border-border bg-elevated/60 text-muted',
        dot: 'bg-dim'
      };
  }
}

function progressFillClass(status: JobRecord['status']): string {
  switch (status) {
    case 'completed':
      return 'bg-ok/85';
    case 'running':
      return 'bg-secondary';
    case 'failed':
      return 'bg-err/85';
    case 'cancelled':
      return 'bg-warn/85';
    default:
      return 'bg-dim/60';
  }
}

function formatEtaLabel(etaMs: number): string {
  if (etaMs < 1000) {
    return '~<1s left';
  }
  if (etaMs < 60_000) {
    return `~${Math.ceil(etaMs / 1000)}s left`;
  }
  if (etaMs < 3_600_000) {
    const mins = Math.floor(etaMs / 60_000);
    const secs = Math.round((etaMs % 60_000) / 1000);
    if (secs === 60) {
      return `~${mins + 1}m left`;
    }
    return secs > 0 ? `~${mins}m ${secs}s left` : `~${mins}m left`;
  }
  const hours = Math.floor(etaMs / 3_600_000);
  const mins = Math.round((etaMs % 3_600_000) / 60_000);
  if (mins === 60) {
    return `~${hours + 1}h left`;
  }
  return mins > 0 ? `~${hours}h ${mins}m left` : `~${hours}h left`;
}

function computeJobRateEta(
  job: JobRecord,
  nowMs: number
): { label: string; title: string } | null {
  if (
    job.status !== 'running' ||
    job.completedTasks <= 0 ||
    job.totalTasks <= job.completedTasks
  ) {
    return null;
  }
  const elapsedMs = Math.max(1, nowMs - job.createdAt);
  const ratePerMs = job.completedTasks / elapsedMs;
  if (!Number.isFinite(ratePerMs) || ratePerMs <= 0) {
    return null;
  }
  const remaining = job.totalTasks - job.completedTasks;
  const etaMs = remaining / ratePerMs;
  const tasksPerSec = ratePerMs * 1000;
  const rateLabel =
    tasksPerSec >= 1
      ? `${tasksPerSec >= 10 ? Math.round(tasksPerSec) : tasksPerSec.toFixed(1)}/s`
      : `${tasksPerSec * 60 >= 10 ? Math.round(tasksPerSec * 60) : (tasksPerSec * 60).toFixed(1)}/min`;
  const etaLabel = formatEtaLabel(etaMs);
  return {
    label: `${rateLabel} · ${etaLabel}`,
    title: `Estimated from ${job.completedTasks} of ${job.totalTasks} tasks completed in ${formatDuration(elapsedMs)}`
  };
}

function copyTextFallback(text: string): boolean {
  if (typeof document === 'undefined' || !document.body) {
    return false;
  }
  const textarea = document.createElement('textarea');
  textarea.value = text;
  textarea.setAttribute('readonly', '');
  textarea.style.position = 'fixed';
  textarea.style.top = '-9999px';
  textarea.style.left = '-9999px';
  textarea.style.opacity = '0';
  document.body.appendChild(textarea);
  textarea.select();
  textarea.setSelectionRange(0, text.length);
  let ok = false;
  try {
    if (typeof document.execCommand === 'function') {
      ok = document.execCommand('copy');
    }
  } catch {
    ok = false;
  } finally {
    document.body.removeChild(textarea);
  }
  return ok;
}

function downloadBlob(filename: string, content: string, mimeType: string): void {
  if (
    typeof document === 'undefined' ||
    typeof Blob === 'undefined' ||
    typeof URL === 'undefined' ||
    typeof URL.createObjectURL !== 'function'
  ) {
    return;
  }
  const blob = new Blob([content], { type: mimeType });
  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = objectUrl;
  anchor.download = filename;
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  setTimeout(() => {
    if (typeof URL.revokeObjectURL === 'function') {
      URL.revokeObjectURL(objectUrl);
    }
  }, 10_000);
}

function safeFileStem(jobId: string): string {
  return jobId.replace(/[^a-zA-Z0-9._-]+/g, '-').replace(/^-+|-+$/g, '') || 'job';
}

function jobDurationMs(job: JobRecord, nowMs = Date.now()): number | undefined {
  if (typeof job.finishedAt === 'number' && job.finishedAt >= job.createdAt) {
    return job.finishedAt - job.createdAt;
  }
  if (job.status === 'running' || job.status === 'pending') {
    return Math.max(0, nowMs - job.createdAt);
  }
  if (job.updatedAt >= job.createdAt) {
    return job.updatedAt - job.createdAt;
  }
  return undefined;
}

function extractMandelbrotMosaic(tasks: TaskRecord[]): {
  tiles: MandelbrotTile[];
  tilesX?: number;
  tilesY?: number;
} {
  const tiles: MandelbrotTile[] = [];
  let tilesX: number | undefined;
  let tilesY: number | undefined;

  for (const task of tasks) {
    const payload = task.payload;
    if (payload && typeof payload === 'object') {
      if (typeof payload.tilesX === 'number' && Number.isFinite(payload.tilesX) && payload.tilesX > 0) {
        tilesX = Math.max(tilesX ?? 0, Math.floor(payload.tilesX));
      }
      if (typeof payload.tilesY === 'number' && Number.isFinite(payload.tilesY) && payload.tilesY > 0) {
        tilesY = Math.max(tilesY ?? 0, Math.floor(payload.tilesY));
      }
    }

    const res = task.result;
    if (typeof res !== 'object' || res === null || Array.isArray(res)) {
      continue;
    }
    const rec = res as Record<string, unknown>;
    if (
      typeof rec.previewRgbaBase64 === 'string' &&
      rec.previewRgbaBase64.length > 0 &&
      typeof rec.tileX === 'number' &&
      typeof rec.tileY === 'number' &&
      typeof rec.width === 'number' &&
      typeof rec.height === 'number'
    ) {
      tiles.push({
        tileX: rec.tileX,
        tileY: rec.tileY,
        width: rec.width,
        height: rec.height,
        previewRgbaBase64: rec.previewRgbaBase64
      });
    }
  }

  return { tiles, tilesX, tilesY };
}

function compactResult(result: unknown): unknown {
  if (typeof result !== 'object' || result === null || Array.isArray(result)) {
    return result;
  }
  const record = result as Record<string, unknown>;
  const preview = record.previewRgbaBase64;
  if (typeof preview === 'string' && preview.length > 64) {
    return {
      ...record,
      previewRgbaBase64: `[base64 RGBA preview: ${preview.length} chars]`
    };
  }
  return result;
}

export interface MlTrainingSummary {
  label: string;
  title: string;
  loss?: number;
  valLoss?: number;
  valAcc?: number;
  round?: number;
  step?: number;
}

interface RawMlMetrics {
  loss?: number;
  valLoss?: number;
  valAcc?: number;
  round?: number;
  step?: number;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function finiteNumber(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function finiteAccuracyPct(value: unknown): number | undefined {
  const num = finiteNumber(value);
  if (num === undefined || num < 0 || num > 100) {
    return undefined;
  }
  return num <= 1 ? num * 100 : num;
}

function finiteNonNegInt(value: unknown): number | undefined {
  const num = finiteNumber(value);
  if (num === undefined || num < 0) {
    return undefined;
  }
  return Math.floor(num);
}

function formatMlLoss(value: number): string {
  if (value > 0 && value < 0.001) {
    return value.toFixed(4);
  }
  if (Math.abs(value) >= 100) {
    return value.toFixed(1);
  }
  if (Math.abs(value) >= 10) {
    return value.toFixed(2);
  }
  return value.toFixed(3);
}

function pickMlFields(record: Record<string, unknown>): RawMlMetrics {
  return {
    loss: finiteNumber(record.loss) ?? finiteNumber(record.trainLoss),
    valLoss: finiteNumber(record.valLoss),
    valAcc: finiteAccuracyPct(record.valAcc) ?? finiteAccuracyPct(record.acc),
    round: finiteNonNegInt(record.round),
    step: finiteNonNegInt(record.step)
  };
}

function mergeMlFields(base: RawMlMetrics, overlay: RawMlMetrics): RawMlMetrics {
  return {
    loss: overlay.loss ?? base.loss,
    valLoss: overlay.valLoss ?? base.valLoss,
    valAcc: overlay.valAcc ?? base.valAcc,
    round: overlay.round ?? base.round,
    step: overlay.step ?? base.step
  };
}

function extractFromContainer(container: unknown): RawMlMetrics {
  if (!isPlainRecord(container)) {
    return {};
  }
  let merged = pickMlFields(container);
  for (const key of ['latestMetrics', 'metrics', 'ml', 'training', 'telemetry']) {
    const nested = container[key];
    if (isPlainRecord(nested)) {
      merged = mergeMlFields(pickMlFields(nested), merged);
    }
  }
  return merged;
}

export function extractMlTrainingSummary(
  job: JobRecord,
  tasks?: readonly TaskRecord[]
): MlTrainingSummary | null {
  let metrics = extractFromContainer(job.metadata);

  if (tasks && tasks.length > 0) {
    const ordered = [...tasks].sort((a, b) => {
      const aTs = Math.max(a.finishedAt ?? 0, a.updatedAt ?? 0, a.createdAt ?? 0);
      const bTs = Math.max(b.finishedAt ?? 0, b.updatedAt ?? 0, b.createdAt ?? 0);
      return bTs - aTs;
    });
    for (const task of ordered) {
      const fromResult = extractFromContainer(task.result);
      const fromCkpt = task.checkpoint ? extractFromContainer(task.checkpoint.state) : {};
      const fromGoal = task.goal ? extractFromContainer(task.goal) : {};
      const fromTask = mergeMlFields(mergeMlFields(fromGoal, fromCkpt), fromResult);
      if (
        fromTask.loss !== undefined ||
        fromTask.valLoss !== undefined ||
        fromTask.valAcc !== undefined ||
        fromTask.round !== undefined ||
        fromTask.step !== undefined
      ) {
        metrics = mergeMlFields(fromTask, metrics);
        break;
      }
    }
  }

  const parts: string[] = [];
  const titleParts: string[] = [];

  if (metrics.loss !== undefined) {
    const formatted = formatMlLoss(metrics.loss);
    parts.push(`loss ${formatted}`);
    titleParts.push(`loss ${formatted}`);
  }
  if (metrics.valLoss !== undefined) {
    const formatted = formatMlLoss(metrics.valLoss);
    parts.push(`valLoss ${formatted}`);
    titleParts.push(`val loss ${formatted}`);
  }
  if (metrics.valAcc !== undefined) {
    const formatted = `${metrics.valAcc.toFixed(1)}%`;
    parts.push(`acc ${formatted}`);
    titleParts.push(`accuracy ${formatted}`);
  }
  if (metrics.round !== undefined) {
    parts.push(`r${metrics.round}`);
    titleParts.push(`round ${metrics.round}`);
  }
  if (metrics.step !== undefined) {
    parts.push(`step ${metrics.step}`);
    titleParts.push(`step ${metrics.step}`);
  }

  if (parts.length === 0) {
    return null;
  }

  return {
    label: parts.join(' · '),
    title: `Live ML training telemetry: ${titleParts.join(', ')}`,
    loss: metrics.loss,
    valLoss: metrics.valLoss,
    valAcc: metrics.valAcc,
    round: metrics.round,
    step: metrics.step
  };
}

const GHOST_BTN =
  'inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-border/80 bg-surface/60 px-2.5 py-1.5 text-xs font-medium text-muted transition-colors hover:border-border-strong hover:bg-elevated hover:text-ink disabled:cursor-not-allowed disabled:opacity-50';

const GHOST_DANGER_BTN =
  'inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-transparent bg-transparent px-2.5 py-1.5 text-xs font-medium text-err/90 transition-colors hover:border-err/25 hover:bg-err/[0.08] hover:text-err disabled:cursor-not-allowed disabled:opacity-50';

const PRIMARY_BTN =
  'inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-lg bg-secondary px-3 py-1.5 text-xs font-medium text-slate-950 shadow-xs transition-colors hover:bg-secondary/90 light:text-white disabled:cursor-not-allowed disabled:opacity-50';

const TASK_ACTION_BTN =
  'cursor-pointer rounded border border-border bg-surface px-1.5 py-0.5 text-[10px] font-medium text-muted transition-colors hover:border-border-strong hover:text-ink disabled:cursor-not-allowed disabled:opacity-50';

const TASK_CANCEL_BTN =
  'cursor-pointer rounded border border-transparent bg-transparent px-1.5 py-0.5 text-[10px] font-medium text-err/90 transition-colors hover:border-err/25 hover:bg-err/[0.08] hover:text-err disabled:cursor-not-allowed disabled:opacity-50';

const TASK_CHIP_COLLAPSE_LIMIT = 12;

const UNSAFE_LABEL_CHARS_RE =
  /[\u0000-\u001F\u007F\u061C\u200E\u200F\u202A-\u202E\u2066-\u2069]/g;

function sanitizeLabelString(value: unknown): string | null {
  if (typeof value !== 'string') {
    return null;
  }
  const cleaned = value.replace(UNSAFE_LABEL_CHARS_RE, '').trim();
  return cleaned.length > 0 ? cleaned : null;
}

function resolveJobProfile(job: JobRecord, tasks?: readonly TaskRecord[]): string | null {
  const directProfile = sanitizeLabelString(job.defaultScheduling?.profile);
  if (directProfile) {
    return directProfile;
  }
  if (Array.isArray(tasks)) {
    for (const task of tasks) {
      const taskProfile = sanitizeLabelString(task?.scheduling?.profile);
      if (taskProfile) {
        return taskProfile;
      }
    }
  }
  return null;
}

function normalizeSelectedVariantId(task: TaskRecord): string | null {
  return sanitizeLabelString(task.selectedVariantId);
}

function TaskVariantPill(props: { variantId?: string }) {
  const variant = () => sanitizeLabelString(props.variantId);
  return (
    <Show when={variant()}>
      {(variantId) => (
        <span
          data-testid="task-variant-badge"
          class="inline-block max-w-[14rem] truncate align-middle rounded-md border border-secondary/25 bg-secondary/[0.08] px-1.5 py-0.5 font-mono text-[10.5px] font-medium text-secondary"
          title={`Selected execution variant: ${variantId()}`}
        >
          variant: {variantId()}
        </span>
      )}
    </Show>
  );
}

export function JobsPanel(props: JobsPanelProps) {
  const [expandedJobId, setExpandedJobId] = createSignal<string | null>(null);
  const [inspectedTarget, setInspectedTarget] = createSignal<LiveInspectTarget | null>(null);
  const [expandedTasksMap, setExpandedTasksMap] = createSignal<Record<string, boolean>>({});
  const [expandedActionTasksMap, setExpandedActionTasksMap] = createSignal<Record<string, boolean>>({});
  const [expandedVariantTasksMap, setExpandedVariantTasksMap] = createSignal<Record<string, boolean>>({});
  const [loadingResultsId, setLoadingResultsId] = createSignal<string | null>(null);
  const [resultsMap, setResultsMap] = createSignal<Record<string, TaskRecord[]>>({});
  const [resultsErrorMap, setResultsErrorMap] = createSignal<Record<string, string | null>>({});
  const [copiedJobId, setCopiedJobId] = createSignal<string | null>(null);
  const [pruningJobs, setPruningJobs] = createSignal(false);
  const [pruneError, setPruneError] = createSignal<string | null>(null);
  const [busyTaskIds, setBusyTaskIds] = createSignal<ReadonlySet<string>>(new Set());
  const [inspectingJobIds, setInspectingJobIds] = createSignal<ReadonlySet<string>>(new Set());
  const [nowMs, setNowMs] = createSignal(Date.now());
  const resultsRequestSeq = new Map<string, number>();
  let inspectReqSeq = 0;
  let copiedResetTimer: ReturnType<typeof setTimeout> | undefined;

  onCleanup(() => {
    if (copiedResetTimer !== undefined) {
      clearTimeout(copiedResetTimer);
    }
  });

  const jobById = createMemo(() => {
    const map = new Map<string, JobRecord>();
    for (const job of props.jobs) {
      map.set(job.id, job);
    }
    return map;
  });

  const jobIds = createMemo(
    () => props.jobs.map((job) => job.id),
    [] as string[],
    {
      equals: (a, b) => a.length === b.length && a.every((id, idx) => id === b[idx])
    }
  );

  const hasRunning = createMemo(() =>
    props.jobs.some(
      (job) =>
        job.status === 'running' &&
        job.completedTasks > 0 &&
        job.totalTasks > job.completedTasks
    )
  );

  const hasTerminalJobs = createMemo(() =>
    props.jobs.some(
      (job) =>
        job.status === 'completed' ||
        job.status === 'failed' ||
        job.status === 'cancelled'
    )
  );

  createEffect(() => {
    const liveIds = new Set(props.jobs.map((job) => job.id));
    setResultsMap((prev) => {
      const keys = Object.keys(prev);
      if (keys.every((key) => liveIds.has(key))) {
        return prev;
      }
      const next: Record<string, TaskRecord[]> = {};
      for (const key of keys) {
        if (liveIds.has(key)) {
          next[key] = prev[key]!;
        }
      }
      return next;
    });
    setResultsErrorMap((prev) => {
      const keys = Object.keys(prev);
      if (keys.every((key) => liveIds.has(key))) {
        return prev;
      }
      const next: Record<string, string | null> = {};
      for (const key of keys) {
        if (liveIds.has(key)) {
          next[key] = prev[key] ?? null;
        }
      }
      return next;
    });
    setExpandedTasksMap((prev) => {
      const keys = Object.keys(prev);
      if (keys.every((key) => liveIds.has(key))) {
        return prev;
      }
      const next: Record<string, boolean> = {};
      for (const key of keys) {
        if (liveIds.has(key)) {
          next[key] = prev[key] ?? false;
        }
      }
      return next;
    });
    setExpandedActionTasksMap((prev) => {
      const keys = Object.keys(prev);
      if (keys.every((key) => liveIds.has(key))) {
        return prev;
      }
      const next: Record<string, boolean> = {};
      for (const key of keys) {
        if (liveIds.has(key)) {
          next[key] = prev[key] ?? false;
        }
      }
      return next;
    });
    setExpandedVariantTasksMap((prev) => {
      const keys = Object.keys(prev);
      if (keys.every((key) => liveIds.has(key))) {
        return prev;
      }
      const next: Record<string, boolean> = {};
      for (const key of keys) {
        if (liveIds.has(key)) {
          next[key] = prev[key] ?? false;
        }
      }
      return next;
    });
    for (const key of resultsRequestSeq.keys()) {
      if (!liveIds.has(key)) {
        resultsRequestSeq.delete(key);
      }
    }
    const expanded = expandedJobId();
    if (expanded !== null && !liveIds.has(expanded)) {
      setExpandedJobId(null);
    }
  });

  createEffect(() => {
    const target = inspectedTarget();
    if (!target || target.kind !== 'task' || !target.jobId) {
      return;
    }
    if (!props.jobs.some((job) => job.id === target.jobId)) {
      setInspectedTarget(null);
    }
  });

  createEffect(() => {
    if (!hasRunning()) {
      return;
    }
    const timer = setInterval(() => {
      setNowMs(Date.now());
    }, 1000);
    onCleanup(() => clearInterval(timer));
  });

  async function copyJobId(jobId: string) {
    let ok = false;
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(jobId);
        ok = true;
      } else {
        ok = copyTextFallback(jobId);
      }
    } catch {
      ok = copyTextFallback(jobId);
    }
    if (!ok) {
      return;
    }
    setCopiedJobId(jobId);
    if (copiedResetTimer !== undefined) {
      clearTimeout(copiedResetTimer);
    }
    copiedResetTimer = setTimeout(() => {
      setCopiedJobId(null);
      copiedResetTimer = undefined;
    }, 1800);
  }

  function handleDownloadJson(jobId: string, tasks: TaskRecord[]) {
    const content = JSON.stringify(tasks, null, 2);
    downloadBlob(
      `${safeFileStem(jobId)}-results.json`,
      content,
      'application/json;charset=utf-8'
    );
  }

  function handleDownloadNdjson(jobId: string, tasks: TaskRecord[]) {
    const content =
      tasks.length > 0 ? `${tasks.map((task) => JSON.stringify(task)).join('\n')}\n` : '';
    downloadBlob(
      `${safeFileStem(jobId)}-results.ndjson`,
      content,
      'application/x-ndjson;charset=utf-8'
    );
  }

  async function toggleResults(jobId: string) {
    if (expandedJobId() === jobId) {
      setExpandedJobId(null);
      return;
    }

    setExpandedJobId(jobId);
    setResultsErrorMap((prev) => ({ ...prev, [jobId]: null }));
    setLoadingResultsId(jobId);
    const reqId = (resultsRequestSeq.get(jobId) ?? 0) + 1;
    resultsRequestSeq.set(jobId, reqId);
    try {
      const tasks = await props.onFetchJobResults(jobId);
      if (resultsRequestSeq.get(jobId) === reqId) {
        setResultsMap((prev) => ({ ...prev, [jobId]: tasks }));
      }
    } catch (error) {
      if (resultsRequestSeq.get(jobId) === reqId) {
        setResultsErrorMap((prev) => ({
          ...prev,
          [jobId]:
            error instanceof Error ? error.message : 'Failed to load job results'
        }));
      }
    } finally {
      if (resultsRequestSeq.get(jobId) === reqId) {
        setLoadingResultsId((curr) => (curr === jobId ? null : curr));
      }
    }
  }

  async function inspectJobLiveLogs(job: JobRecord) {
    if (inspectingJobIds().has(job.id)) {
      return;
    }
    const seq = ++inspectReqSeq;
    setInspectingJobIds((prev) => {
      const next = new Set(prev);
      next.add(job.id);
      return next;
    });
    setResultsErrorMap((prev) => ({ ...prev, [job.id]: null }));
    try {
      const tasks = await props.onFetchJobResults(job.id);
      if (!props.jobs.some((j) => j.id === job.id)) {
        return;
      }
      setResultsMap((prev) => ({ ...prev, [job.id]: tasks }));
      if (seq !== inspectReqSeq) {
        return;
      }
      const targetTask =
        tasks.find((t) => t.status === 'leased') ??
        tasks.find((t) => t.status === 'completed' || t.status === 'failed') ??
        tasks[0];
      if (!targetTask) {
        return;
      }
      setInspectedTarget({
        kind: 'task',
        taskId: targetTask.id,
        taskKey: targetTask.key,
        jobName: job.name,
        jobId: job.id
      });
    } catch (error) {
      setResultsErrorMap((prev) => ({
        ...prev,
        [job.id]:
          error instanceof Error ? error.message : 'Failed to load job tasks'
      }));
    } finally {
      setInspectingJobIds((prev) => {
        const next = new Set(prev);
        next.delete(job.id);
        return next;
      });
    }
  }

  async function refreshExpandedJobTasks(jobId: string): Promise<void> {
    if (expandedJobId() !== jobId) {
      return;
    }
    const reqId = (resultsRequestSeq.get(jobId) ?? 0) + 1;
    resultsRequestSeq.set(jobId, reqId);
    try {
      const tasks = await props.onFetchJobResults(jobId);
      if (resultsRequestSeq.get(jobId) === reqId) {
        setResultsMap((prev) => ({ ...prev, [jobId]: tasks }));
      }
    } catch {
      // Keep existing task rows if refresh fails.
    }
  }

  async function handlePruneCompletedJobs(): Promise<void> {
    if (pruningJobs()) {
      return;
    }
    setPruneError(null);
    setPruningJobs(true);
    try {
      if (props.onPruneCompletedJobs) {
        await props.onPruneCompletedJobs();
        return;
      }
      const baseUrl = normalizeBaseUrl(props.coordinatorUrl);
      const res = await fetch(`${baseUrl}/api/jobs/prune`, {
        method: 'POST',
        headers: buildJsonHeaders(props.authToken),
        body: JSON.stringify({})
      });
      if (!res.ok) {
        setPruneError(`Failed to clear completed jobs (HTTP ${res.status}).`);
      }
    } catch (error) {
      setPruneError(
        error instanceof Error ? error.message : 'Failed to clear completed jobs.'
      );
    } finally {
      setPruningJobs(false);
    }
  }

  async function handleTaskAction(
    task: TaskRecord,
    action: 'cancel' | 'retry'
  ): Promise<void> {
    if (busyTaskIds().has(task.id)) {
      return;
    }
    setBusyTaskIds((prev) => {
      const next = new Set(prev);
      next.add(task.id);
      return next;
    });
    setResultsErrorMap((prev) => ({ ...prev, [task.jobId]: null }));
    try {
      let ok = true;
      const callback = action === 'cancel' ? props.onCancelTask : props.onRetryTask;
      if (callback) {
        const res = await callback(task.id, task.jobId);
        if (res === false) {
          ok = false;
        }
      } else {
        const baseUrl = normalizeBaseUrl(props.coordinatorUrl);
        const res = await fetch(
          `${baseUrl}/api/tasks/${encodeURIComponent(task.id)}/${action}`,
          {
            method: 'POST',
            headers: buildJsonHeaders(props.authToken),
            body: JSON.stringify({})
          }
        );
        if (!res.ok) {
          ok = false;
          setResultsErrorMap((prev) => ({
            ...prev,
            [task.jobId]:
              res.status === 404
                ? `Coordinator does not support ${action === 'cancel' ? 'cancelling' : 'retrying'} individual tasks yet (HTTP 404).`
                : `Failed to ${action} task (HTTP ${res.status}).`
          }));
        }
      }
      if (ok) {
        await refreshExpandedJobTasks(task.jobId);
      }
    } catch (error) {
      setResultsErrorMap((prev) => ({
        ...prev,
        [task.jobId]:
          error instanceof Error ? error.message : `Failed to ${action} task`
      }));
    } finally {
      setBusyTaskIds((prev) => {
        const next = new Set(prev);
        next.delete(task.id);
        return next;
      });
    }
  }

  return (
    <section
      class="flex flex-col gap-5 rounded-2xl border border-border bg-surface p-5 shadow-[var(--tg-shadow-panel)] animate-panel-in sm:p-6"
      aria-label="Jobs and Queue"
    >
      <span class="sr-only" role="status" aria-live="polite">
        {copiedJobId() ? `Copied job ID ${copiedJobId()} to clipboard` : ''}
      </span>
      <div class="flex flex-col gap-3.5 sm:flex-row sm:items-center sm:justify-between">
        <div class="min-w-0">
          <h2 class="text-base font-semibold tracking-tight text-ink">Jobs &amp; Queue</h2>
          <p class="mt-0.5 text-xs leading-relaxed text-muted">
            Track distributed jobs, run quick demos, or enqueue a custom JSON spec.
          </p>
        </div>
        <div class="flex flex-wrap items-center gap-1.5">
          <Show when={hasTerminalJobs()}>
            <button
              type="button"
              class={GHOST_BTN}
              disabled={props.busyAction || pruningJobs()}
              data-testid="jobs-prune-btn"
              onClick={() => void handlePruneCompletedJobs()}
            >
              {pruningJobs() ? 'Clearing...' : 'Clear Completed'}
            </button>
          </Show>
          <button
            type="button"
            class={GHOST_BTN}
            disabled={props.busyAction}
            onClick={() => props.onLaunchDemo('mandelbrot')}
          >
            Launch Mandelbrot Demo
          </button>
          <button
            type="button"
            class={GHOST_BTN}
            disabled={props.busyAction}
            onClick={() => props.onLaunchDemo('matmul')}
          >
            Launch MatMul Demo
          </button>
          <button
            type="button"
            class={PRIMARY_BTN}
            disabled={props.busyAction}
            onClick={() => props.onOpenEnqueueModal()}
          >
            Enqueue JSON Job
          </button>
        </div>
      </div>

      <Show when={pruneError()}>
        {(err) => (
          <div
            class="rounded-xl border border-err/25 bg-err/[0.08] px-3.5 py-2 text-xs text-err"
            role="alert"
          >
            {err()}
          </div>
        )}
      </Show>

      <Show when={props.onlineWorkerCount === 0}>
        <div
          class="rounded-xl border border-warn/25 bg-warn/[0.06] px-3.5 py-2 text-xs text-muted"
          role="status"
        >
          No online workers connected yet – launching a demo will automatically subscribe this
          browser tab so tasks start right away.
        </div>
      </Show>

      <Show
        when={props.jobs.length > 0}
        fallback={
          <div class="rounded-xl border border-dashed border-border-strong/70 bg-subtle/40 px-6 py-12 text-center text-xs leading-relaxed text-muted">
            No jobs queued yet. Click{' '}
            <strong class="font-medium text-ink">Enqueue JSON Job</strong> or{' '}
            <strong class="font-medium text-ink">Launch Mandelbrot Demo</strong> to dispatch
            tasks across connected devices.
          </div>
        }
      >
        <div class="flex flex-col gap-2.5">
          <For each={jobIds()}>
            {(jobId) => (
              <Show when={jobById().get(jobId)}>
                {(job) => {
                  const progress = () => getJobProgress(job());
                  const pct = () => Math.round(progress() * 100);
                  const canCancel = () =>
                    job().status === 'pending' || job().status === 'running';
                  const isExpanded = () => expandedJobId() === jobId;
                  const isCopied = () => copiedJobId() === jobId;
                  const duration = () => jobDurationMs(job(), nowMs());
                  const eta = () => computeJobRateEta(job(), nowMs());
                  const mlSummary = () => extractMlTrainingSummary(job(), resultsMap()[jobId]);
                  const isActiveJob = () =>
                    job().status === 'running' || job().status === 'pending';
                  const jobHistory = () => props.mlMetricsHistory?.[jobId] ?? [];
                  const inlineLossSeries = createMemo<MetricSparklineSeries[]>(() =>
                    buildLossSparklineSeries(jobHistory())
                  );
                  const latestHistoryStep = () => {
                    const pts = jobHistory();
                    for (let i = pts.length - 1; i >= 0; i -= 1) {
                      if (pts[i]!.step !== undefined) {
                        return pts[i]!.step;
                      }
                    }
                    return mlSummary()?.step;
                  };
                  const badge = () => jobBadgeClasses(job().status);
                  const jobProfile = () => resolveJobProfile(job(), resultsMap()[jobId]);
                  const resultsPanelId = `job-results-${jobId}`;

                  return (
                    <article
                      class="tg-row-enter flex flex-col gap-3 rounded-xl border border-border/80 bg-elevated/35 p-4 transition-colors duration-300 ease-out hover:border-border-strong/80 hover:bg-elevated/55"
                      data-job-id={jobId}
                      data-status={job().status}
                    >
                      <div class="flex flex-col gap-2.5 sm:flex-row sm:items-start sm:justify-between">
                        <div class="min-w-0 flex-1">
                          <div class="flex flex-wrap items-center gap-2">
                            <h3 class="truncate text-sm font-medium text-ink">{job().name}</h3>
                            <span
                              class={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize transition-colors duration-300 ease-out ${badge().pill}`}
                            >
                              <span class={`h-1.5 w-1.5 rounded-full transition-colors duration-300 ease-out ${badge().dot}`} />
                              {job().status}
                            </span>
                            <Show when={jobProfile()}>
                              {(profile) => (
                                <span
                                  data-testid="job-profile-badge"
                                  class="inline-block max-w-[12rem] truncate align-middle rounded-md border border-border/80 bg-subtle/70 px-1.5 py-0.5 font-mono text-[10.5px] font-medium text-muted"
                                  title={`Workload profile: ${profile()}`}
                                >
                                  {profile()}
                                </span>
                              )}
                            </Show>
                          </div>
                          <Show when={job().description}>
                            <p class="mt-1 line-clamp-1 text-xs text-muted">{job().description}</p>
                          </Show>
                        </div>

                        <div class="flex shrink-0 items-center gap-1">
                          <Show when={job().status === 'running' || job().leasedTasks > 0}>
                            <button
                              type="button"
                              class={GHOST_BTN}
                              disabled={inspectingJobIds().has(jobId)}
                              data-testid="job-live-logs-btn"
                              onClick={() => void inspectJobLiveLogs(job())}
                            >
                              {inspectingJobIds().has(jobId) ? 'Loading...' : 'Live Logs'}
                            </button>
                          </Show>
                          <Show when={canCancel()}>
                            <button
                              type="button"
                              class={GHOST_DANGER_BTN}
                              disabled={props.busyAction}
                              onClick={() => props.onCancelJob(jobId)}
                            >
                              Cancel
                            </button>
                          </Show>
                          <button
                            type="button"
                            class={GHOST_BTN}
                            aria-expanded={isExpanded()}
                            aria-controls={resultsPanelId}
                            onClick={() => void toggleResults(jobId)}
                          >
                            <svg
                              width="12"
                              height="12"
                              viewBox="0 0 24 24"
                              fill="none"
                              stroke="currentColor"
                              stroke-width="2"
                              stroke-linecap="round"
                              stroke-linejoin="round"
                              aria-hidden="true"
                              class={`shrink-0 text-dim transition-transform duration-200 ${isExpanded() ? 'rotate-90' : ''}`}
                            >
                              <polyline points="9 18 15 12 9 6" />
                            </svg>
                            {isExpanded() ? 'Hide Results' : 'View Results'}
                          </button>
                        </div>
                      </div>

                      <div class="flex flex-col gap-2">
                        <div
                          class="h-1.5 w-full overflow-hidden rounded-full bg-subtle"
                          role="progressbar"
                          aria-label={`${job().name} progress`}
                          aria-valuemin={0}
                          aria-valuemax={100}
                          aria-valuenow={pct()}
                        >
                          <div
                            class={`tg-bar-smooth h-full rounded-full ${progressFillClass(job().status)}`}
                            style={{
                              width: `${pct()}%`,
                              'transition-property': 'width, background-color, height, opacity'
                            }}
                          />
                        </div>

                        <div class="flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5 text-xs">
                          <div class="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-muted tabular-nums">
                            <span class="font-mono text-[11px]">
                              {job().completedTasks} / {job().totalTasks} tasks complete
                            </span>
                            <Show when={duration() !== undefined}>
                              <span class="text-dim">·</span>
                              <span class="font-mono text-[11px] text-dim">
                                {formatDuration(duration())}
                              </span>
                            </Show>
                            <Show when={eta()}>
                              {(info) => (
                                <span
                                  class="tg-job-eta inline-flex items-center rounded-md border border-secondary/20 bg-secondary/[0.08] px-1.5 py-0.5 font-mono text-[10.5px] font-medium tabular-nums text-secondary"
                                  title={info().title}
                                >
                                  {info().label}
                                </span>
                              )}
                            </Show>
                            <Show when={mlSummary()}>
                              {(ml) => (
                                <span
                                  data-testid="job-ml-metrics"
                                  class="tg-job-ml-metrics inline-flex items-center rounded-md border border-accent/25 bg-accent/[0.08] px-1.5 py-0.5 font-mono text-[10.5px] font-medium tabular-nums text-accent"
                                  title={ml().title}
                                >
                                  {ml().label}
                                </span>
                              )}
                            </Show>
                          </div>

                          <div class="flex items-center gap-2.5">
                            <button
                              type="button"
                              class={`tg-job-id-pill inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-1.5 py-0.5 font-mono text-[10.5px] tabular-nums transition-colors ${
                                isCopied()
                                  ? 'is-copied border-ok/25 bg-ok/[0.08] text-ok'
                                  : 'border-border/70 bg-subtle/60 text-dim hover:border-border-strong hover:text-muted'
                              }`}
                              title={isCopied() ? 'Copied to clipboard' : `Copy job ID: ${jobId}`}
                              aria-label={isCopied() ? `Copied job ID ${jobId}` : `Copy job ID ${jobId}`}
                              onClick={() => void copyJobId(jobId)}
                            >
                              <Show
                                when={isCopied()}
                                fallback={
                                  <svg
                                    width="10"
                                    height="10"
                                    viewBox="0 0 24 24"
                                    fill="none"
                                    stroke="currentColor"
                                    stroke-width="2"
                                    stroke-linecap="round"
                                    stroke-linejoin="round"
                                    aria-hidden="true"
                                  >
                                    <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
                                    <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
                                  </svg>
                                }
                              >
                                <svg
                                  width="10"
                                  height="10"
                                  viewBox="0 0 24 24"
                                  fill="none"
                                  stroke="currentColor"
                                  stroke-width="2.5"
                                  stroke-linecap="round"
                                  stroke-linejoin="round"
                                  aria-hidden="true"
                                >
                                  <polyline points="20 6 9 17 4 12" />
                                </svg>
                              </Show>
                              <span>{isCopied() ? 'Copied' : `ID: ${jobId.slice(0, 12)}`}</span>
                            </button>
                            <strong class="min-w-[3rem] text-right font-mono text-xs font-semibold tabular-nums text-ink">
                              {formatPercent(progress())}
                            </strong>
                          </div>
                        </div>

                        <Show when={isActiveJob() && inlineLossSeries().length > 0}>
                          <div data-testid="job-ml-sparkline">
                            <MetricSparkline
                              compact={true}
                              height={32}
                              step={latestHistoryStep()}
                              series={inlineLossSeries()}
                            />
                          </div>
                        </Show>
                      </div>

                      <div
                        id={resultsPanelId}
                        class="tg-collapse"
                        data-open={isExpanded() ? 'true' : 'false'}
                        aria-hidden={!isExpanded()}
                        {...({ 'attr:inert': !isExpanded() ? '' : undefined } as Record<string, string | undefined>)}
                      >
                        <div class="tg-collapse-inner">
                          <div class="mt-0.5 flex flex-col gap-3 border-t border-border/70 pt-3.5">
                            <div class="flex flex-wrap items-center gap-1.5 font-mono text-[11px] tabular-nums text-muted">
                              <span class="rounded-md border border-border/70 bg-subtle/60 px-2 py-0.5 transition-colors duration-300 ease-out">
                                Pending: {job().pendingTasks}
                              </span>
                              <span
                                class={`rounded-md border px-2 py-0.5 transition-colors duration-300 ease-out ${
                                  job().leasedTasks > 0
                                    ? 'border-secondary/25 bg-secondary/[0.08] text-secondary'
                                    : 'border-border/70 bg-subtle/60'
                                }`}
                              >
                                Leased: {job().leasedTasks}
                              </span>
                              <span
                                class={`rounded-md border px-2 py-0.5 transition-colors duration-300 ease-out ${
                                  job().completedTasks > 0
                                    ? 'border-ok/20 bg-ok/[0.08] text-ok'
                                    : 'border-border/70 bg-subtle/60'
                                }`}
                              >
                                Done: {job().completedTasks}
                              </span>
                              <span
                                class={`rounded-md border px-2 py-0.5 transition-colors duration-300 ease-out ${
                                  job().failedTasks > 0
                                    ? 'border-err/20 bg-err/[0.08] text-err'
                                    : 'border-border/70 bg-subtle/60'
                                }`}
                              >
                                Failed: {job().failedTasks}
                              </span>
                              <Show when={job().cancelledTasks > 0}>
                                <span class="rounded-md border border-warn/20 bg-warn/[0.08] px-2 py-0.5 text-warn transition-colors duration-300 ease-out">
                                  Cancelled: {job().cancelledTasks}
                                </span>
                              </Show>
                              <Show when={duration() !== undefined}>
                                <span class="rounded-md border border-border/70 bg-subtle/60 px-2 py-0.5 text-dim">
                                  Duration: {formatDuration(duration())}
                                </span>
                              </Show>
                              <span class="rounded-md border border-border/70 bg-subtle/60 px-2 py-0.5 font-sans text-dim">
                                Created {formatRelativeTime(job().createdAt)}
                              </span>
                            </div>

                            <Show when={loadingResultsId() === jobId}>
                              <div class="flex items-center gap-2 text-xs text-muted">
                                <span class="h-3.5 w-3.5 animate-spin rounded-full border-2 border-border-strong border-t-secondary" />
                                Loading task results...
                              </div>
                            </Show>

                            <Show when={resultsErrorMap()[jobId]}>
                              <div
                                class="rounded-lg border border-err/25 bg-err/[0.08] px-3 py-2 text-xs text-err"
                                role="alert"
                              >
                                {resultsErrorMap()[jobId]}
                              </div>
                            </Show>

                            <Show when={resultsMap()[jobId]}>
                              {(tasks) => {
                                const mosaic = createMemo(() => extractMandelbrotMosaic(tasks()));
                                const checkpointedTasks = createMemo(() =>
                                  tasks().filter((t) => Boolean(t.checkpoint || t.resumedFromCheckpoint))
                                );
                                const actionableTasks = createMemo(() =>
                                  tasks().filter(
                                    (t) =>
                                      !t.checkpoint &&
                                      !t.resumedFromCheckpoint &&
                                      (t.status === 'pending' ||
                                        t.status === 'leased' ||
                                        t.status === 'failed' ||
                                        t.status === 'cancelled')
                                  )
                                );
                                const completedVariantTasks = createMemo(() =>
                                  tasks().filter(
                                    (t) =>
                                      !t.checkpoint &&
                                      !t.resumedFromCheckpoint &&
                                      t.status === 'completed' &&
                                      normalizeSelectedVariantId(t) !== null
                                  )
                                );
                                const showAllTasks = () => Boolean(expandedTasksMap()[jobId]);
                                const hasHiddenTasks = () =>
                                  checkpointedTasks().length > TASK_CHIP_COLLAPSE_LIMIT;
                                const visibleCheckpointedTasks = createMemo(() =>
                                  showAllTasks()
                                    ? checkpointedTasks()
                                    : checkpointedTasks().slice(0, TASK_CHIP_COLLAPSE_LIMIT)
                                );
                                const showAllActionTasks = () =>
                                  Boolean(expandedActionTasksMap()[jobId]);
                                const hasHiddenActionTasks = () =>
                                  actionableTasks().length > TASK_CHIP_COLLAPSE_LIMIT;
                                const visibleActionableTasks = createMemo(() =>
                                  showAllActionTasks()
                                    ? actionableTasks()
                                    : actionableTasks().slice(0, TASK_CHIP_COLLAPSE_LIMIT)
                                );
                                const showAllVariantTasks = () =>
                                  Boolean(expandedVariantTasksMap()[jobId]);
                                const hasHiddenVariantTasks = () =>
                                  completedVariantTasks().length > TASK_CHIP_COLLAPSE_LIMIT;
                                const visibleCompletedVariantTasks = createMemo(() =>
                                  showAllVariantTasks()
                                    ? completedVariantTasks()
                                    : completedVariantTasks().slice(0, TASK_CHIP_COLLAPSE_LIMIT)
                                );
                                return (
                                  <>
                                    <div class="tg-results-toolbar flex flex-wrap items-center justify-between gap-2">
                                      <span class="font-mono text-[11px] tabular-nums text-dim">
                                        {tasks().length} {tasks().length === 1 ? 'task result' : 'task results'}
                                      </span>
                                      <div class="flex flex-wrap items-center gap-1.5">
                                        <button
                                          type="button"
                                          class={`tg-download-json-btn ${GHOST_BTN}`}
                                          disabled={tasks().length === 0}
                                          onClick={() => handleDownloadJson(jobId, tasks())}
                                        >
                                          Download JSON
                                        </button>
                                        <button
                                          type="button"
                                          class={`tg-download-ndjson-btn ${GHOST_BTN}`}
                                          disabled={tasks().length === 0}
                                          onClick={() => handleDownloadNdjson(jobId, tasks())}
                                        >
                                          Download NDJSON
                                        </button>
                                      </div>
                                    </div>

                                    <Show when={checkpointedTasks().length > 0}>
                                      <div class="tg-task-checkpoints flex flex-col gap-1.5">
                                        <For each={visibleCheckpointedTasks()}>
                                          {(task) => (
                                            <div
                                              class="tg-task-checkpoint-row tg-row-enter flex flex-wrap items-center gap-2 rounded-lg border border-border/70 bg-subtle/60 px-3 py-1.5 text-xs transition-colors duration-200 ease-out"
                                              data-task-id={task.id}
                                            >
                                              <span class="font-mono font-medium text-ink">
                                                {task.key}
                                              </span>
                                              <span class="rounded-md border border-border/70 bg-elevated/70 px-1.5 py-0.5 text-[10.5px] text-muted">
                                                {task.status}
                                              </span>
                                              <TaskVariantPill variantId={task.selectedVariantId} />
                                              <Show when={task.checkpoint}>
                                                {(ckpt) => (
                                                  <span
                                                    class="tg-checkpoint-badge rounded-md border border-secondary/25 bg-secondary/[0.08] px-2 py-0.5 font-mono text-[10.5px] font-medium tabular-nums text-secondary"
                                                    title={ckpt().stage || ckpt().message || undefined}
                                                  >
                                                    ckpt #{ckpt().seq} · {formatPercent(ckpt().progress)}
                                                  </span>
                                                )}
                                              </Show>
                                              <Show when={task.resumedFromCheckpoint}>
                                                <span class="tg-resumed-pill rounded-md border border-ok/20 bg-ok/[0.08] px-2 py-0.5 text-[10.5px] font-medium text-ok">
                                                  resumed
                                                </span>
                                              </Show>
                                              <div class="ml-auto flex items-center gap-1.5">
                                                <button
                                                  type="button"
                                                  class={TASK_ACTION_BTN}
                                                  data-testid="task-live-logs-btn"
                                                  onClick={() =>
                                                    setInspectedTarget({
                                                      kind: 'task',
                                                      taskId: task.id,
                                                      taskKey: task.key,
                                                      jobName: job().name,
                                                      jobId: job().id
                                                    })
                                                  }
                                                >
                                                  Live Logs
                                                </button>
                                                <Show when={task.status === 'pending' || task.status === 'leased'}>
                                                  <button
                                                    type="button"
                                                    class={TASK_CANCEL_BTN}
                                                    data-testid="task-cancel-btn"
                                                    aria-label={`Cancel task ${task.key}`}
                                                    disabled={props.busyAction || busyTaskIds().has(task.id)}
                                                    onClick={() => void handleTaskAction(task, 'cancel')}
                                                  >
                                                    Cancel
                                                  </button>
                                                </Show>
                                                <Show when={task.status === 'failed' || task.status === 'cancelled'}>
                                                  <button
                                                    type="button"
                                                    class={TASK_ACTION_BTN}
                                                    data-testid="task-retry-btn"
                                                    aria-label={`Retry task ${task.key}`}
                                                    disabled={props.busyAction || busyTaskIds().has(task.id)}
                                                    onClick={() => void handleTaskAction(task, 'retry')}
                                                  >
                                                    Retry
                                                  </button>
                                                </Show>
                                              </div>
                                            </div>
                                          )}
                                        </For>
                                        <Show when={hasHiddenTasks()}>
                                          <button
                                            type="button"
                                            class={`self-start ${GHOST_BTN}`}
                                            aria-expanded={showAllTasks()}
                                            onClick={() =>
                                              setExpandedTasksMap((prev) => ({
                                                ...prev,
                                                [jobId]: !prev[jobId]
                                              }))
                                            }
                                          >
                                            {showAllTasks()
                                              ? 'Show fewer tasks'
                                              : `Show all ${checkpointedTasks().length} tasks`}
                                          </button>
                                        </Show>
                                      </div>
                                    </Show>

                                    <Show when={mosaic().tiles.length > 0}>
                                      <div class="rounded-xl border border-border/70 bg-subtle/50 p-3">
                                        <MandelbrotMosaic
                                          tiles={mosaic().tiles}
                                          tilesX={mosaic().tilesX}
                                          tilesY={mosaic().tilesY}
                                        />
                                      </div>
                                    </Show>

                                    <Show when={actionableTasks().length > 0}>
                                      <div class="tg-task-actions flex flex-col gap-1.5">
                                        <For each={visibleActionableTasks()}>
                                          {(task) => (
                                            <div
                                              class="tg-task-action-row tg-row-enter flex flex-wrap items-center gap-2 rounded-lg border border-border/70 bg-subtle/60 px-3 py-1.5 text-xs transition-colors duration-200 ease-out"
                                              data-task-id={task.id}
                                            >
                                              <span class="font-mono font-medium text-ink">
                                                {task.key}
                                              </span>
                                              <span class="rounded-md border border-border/70 bg-elevated/70 px-1.5 py-0.5 text-[10.5px] text-muted">
                                                {task.status}
                                              </span>
                                              <TaskVariantPill variantId={task.selectedVariantId} />
                                              <div class="ml-auto flex items-center gap-1.5">
                                                <Show when={task.status === 'leased'}>
                                                  <button
                                                    type="button"
                                                    class={TASK_ACTION_BTN}
                                                    data-testid="task-live-logs-btn"
                                                    aria-label={`Live logs for task ${task.key}`}
                                                    onClick={() =>
                                                      setInspectedTarget({
                                                        kind: 'task',
                                                        taskId: task.id,
                                                        taskKey: task.key,
                                                        jobName: job().name,
                                                        jobId: job().id
                                                      })
                                                    }
                                                  >
                                                    Live Logs
                                                  </button>
                                                </Show>
                                                <Show when={task.status === 'pending' || task.status === 'leased'}>
                                                  <button
                                                    type="button"
                                                    class={TASK_CANCEL_BTN}
                                                    data-testid="task-cancel-btn"
                                                    aria-label={`Cancel task ${task.key}`}
                                                    disabled={props.busyAction || busyTaskIds().has(task.id)}
                                                    onClick={() => void handleTaskAction(task, 'cancel')}
                                                  >
                                                    Cancel
                                                  </button>
                                                </Show>
                                                <Show when={task.status === 'failed' || task.status === 'cancelled'}>
                                                  <button
                                                    type="button"
                                                    class={TASK_ACTION_BTN}
                                                    data-testid="task-retry-btn"
                                                    aria-label={`Retry task ${task.key}`}
                                                    disabled={props.busyAction || busyTaskIds().has(task.id)}
                                                    onClick={() => void handleTaskAction(task, 'retry')}
                                                  >
                                                    Retry
                                                  </button>
                                                </Show>
                                              </div>
                                            </div>
                                          )}
                                        </For>
                                        <Show when={hasHiddenActionTasks()}>
                                          <button
                                            type="button"
                                            class={`self-start ${GHOST_BTN}`}
                                            aria-expanded={showAllActionTasks()}
                                            onClick={() =>
                                              setExpandedActionTasksMap((prev) => ({
                                                ...prev,
                                                [jobId]: !prev[jobId]
                                              }))
                                            }
                                          >
                                            {showAllActionTasks()
                                              ? 'Show fewer tasks'
                                              : `Show all ${actionableTasks().length} actionable tasks`}
                                          </button>
                                        </Show>
                                      </div>
                                    </Show>

                                    <Show when={completedVariantTasks().length > 0}>
                                      <div class="tg-task-variants flex flex-col gap-1.5">
                                        <For each={visibleCompletedVariantTasks()}>
                                          {(task) => (
                                            <div
                                              class="tg-task-variant-row tg-row-enter flex flex-wrap items-center gap-2 rounded-lg border border-border/70 bg-subtle/60 px-3 py-1.5 text-xs transition-colors duration-200 ease-out"
                                              data-task-id={task.id}
                                            >
                                              <span class="font-mono font-medium text-ink">
                                                {task.key}
                                              </span>
                                              <span class="rounded-md border border-border/70 bg-elevated/70 px-1.5 py-0.5 text-[10.5px] text-muted">
                                                {task.status}
                                              </span>
                                              <TaskVariantPill variantId={task.selectedVariantId} />
                                            </div>
                                          )}
                                        </For>
                                        <Show when={hasHiddenVariantTasks()}>
                                          <button
                                            type="button"
                                            class={`self-start ${GHOST_BTN}`}
                                            aria-expanded={showAllVariantTasks()}
                                            onClick={() =>
                                              setExpandedVariantTasksMap((prev) => ({
                                                ...prev,
                                                [jobId]: !prev[jobId]
                                              }))
                                            }
                                          >
                                            {showAllVariantTasks()
                                              ? 'Show fewer tasks'
                                              : `Show all ${completedVariantTasks().length} variant tasks`}
                                          </button>
                                        </Show>
                                      </div>
                                    </Show>

                                    <pre class="max-h-96 overflow-auto rounded-xl border border-border/70 bg-subtle/70 p-3.5 font-mono text-[11px] leading-relaxed text-muted">
                                      {JSON.stringify(
                                        tasks().map((t) => ({
                                          key: t.key,
                                          status: t.status,
                                          executor: t.executor,
                                          ...(t.selectedVariantId
                                            ? { selectedVariantId: t.selectedVariantId }
                                            : {}),
                                          workerId: t.workerId,
                                          durationMs: t.durationMs,
                                          ...(t.checkpoint
                                            ? { checkpointSeq: t.checkpoint.seq }
                                            : {}),
                                          ...(t.resumedFromCheckpoint
                                            ? { resumedFromCheckpoint: true }
                                            : {}),
                                          result: compactResult(t.result),
                                          error: t.error
                                        })),
                                        null,
                                        2
                                      )}
                                    </pre>
                                  </>
                                );
                              }}
                            </Show>
                          </div>
                        </div>
                      </div>
                    </article>
                  );
                }}
              </Show>
            )}
          </For>
        </div>

        <LiveTelemetryDrawer
          target={inspectedTarget()}
          coordinatorUrl={props.coordinatorUrl}
          authToken={props.authToken}
          mlMetricsHistory={
            inspectedTarget()?.kind === 'task' &&
            (inspectedTarget() as { jobId?: string }).jobId
              ? props.mlMetricsHistory?.[(inspectedTarget() as { jobId?: string }).jobId!]
              : undefined
          }
          onClose={() => setInspectedTarget(null)}
        />
      </Show>
    </section>
  );
}
