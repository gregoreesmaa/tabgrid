import { For, Show, createEffect, createMemo, createSignal, onCleanup } from 'solid-js';
import type { JobRecord, TaskRecord } from '@tabgrid/protocol';
import {
  formatDuration,
  formatPercent,
  formatRelativeTime,
  getJobProgress
} from '../utils/format';
import type { DemoJobKind } from '../utils/format';
import { MandelbrotMosaic, type MandelbrotTile } from './MandelbrotMosaic';

export interface JobsPanelProps {
  jobs: JobRecord[];
  busyAction?: boolean;
  onLaunchDemo: (kind: DemoJobKind) => void;
  onOpenEnqueueModal: () => void;
  onCancelJob: (jobId: string) => void;
  onFetchJobResults: (jobId: string) => Promise<TaskRecord[]>;
}

function jobBadgeClasses(status: JobRecord['status']): { pill: string; dot: string } {
  switch (status) {
    case 'completed':
      return {
        pill: 'border-ok/30 bg-ok/10 text-ok',
        dot: 'bg-ok'
      };
    case 'running':
      return {
        pill: 'border-accent/35 bg-accent/10 text-accent',
        dot: 'bg-accent animate-pulse'
      };
    case 'failed':
      return {
        pill: 'border-err/30 bg-err/10 text-err',
        dot: 'bg-err'
      };
    case 'cancelled':
      return {
        pill: 'border-warn/30 bg-warn/10 text-warn',
        dot: 'bg-warn'
      };
    default:
      return {
        pill: 'border-border bg-elevated text-muted',
        dot: 'bg-dim'
      };
  }
}

function progressFillClass(status: JobRecord['status']): string {
  switch (status) {
    case 'completed':
      return 'bg-ok';
    case 'running':
      return 'bg-gradient-to-r from-accent-strong via-accent to-secondary';
    case 'failed':
      return 'bg-err';
    case 'cancelled':
      return 'bg-warn';
    default:
      return 'bg-dim';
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

const GHOST_BTN =
  'inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-border bg-transparent px-3 py-1.5 text-xs font-medium text-muted transition-colors hover:border-border-strong hover:bg-elevated hover:text-ink disabled:cursor-not-allowed disabled:opacity-50';

const GHOST_DANGER_BTN =
  'inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-err/25 bg-transparent px-3 py-1.5 text-xs font-medium text-err transition-colors hover:border-err/50 hover:bg-err/10 disabled:cursor-not-allowed disabled:opacity-50';

const PRIMARY_BTN =
  'inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-lg bg-accent-strong px-3.5 py-2 text-xs font-semibold text-slate-950 shadow-sm transition-colors hover:bg-accent light:text-white disabled:cursor-not-allowed disabled:opacity-50';

export function JobsPanel(props: JobsPanelProps) {
  const [expandedJobId, setExpandedJobId] = createSignal<string | null>(null);
  const [loadingResultsId, setLoadingResultsId] = createSignal<string | null>(null);
  const [resultsMap, setResultsMap] = createSignal<Record<string, TaskRecord[]>>({});
  const [resultsErrorMap, setResultsErrorMap] = createSignal<Record<string, string | null>>({});
  const [copiedJobId, setCopiedJobId] = createSignal<string | null>(null);
  const [nowMs, setNowMs] = createSignal(Date.now());
  const resultsRequestSeq = new Map<string, number>();
  let copiedResetTimer: ReturnType<typeof setTimeout> | undefined;

  onCleanup(() => {
    if (copiedResetTimer !== undefined) {
      clearTimeout(copiedResetTimer);
    }
  });

  const hasRunning = createMemo(() =>
    props.jobs.some(
      (job) =>
        job.status === 'running' &&
        job.completedTasks > 0 &&
        job.totalTasks > job.completedTasks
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

  return (
    <section
      class="flex flex-col gap-5 rounded-2xl border border-border bg-surface/85 p-5 shadow-lg backdrop-blur-sm animate-panel-in"
      aria-label="Jobs and Queue"
    >
      <div class="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div class="min-w-0">
          <h2 class="text-lg font-semibold tracking-tight text-ink">Jobs &amp; Queue</h2>
          <p class="mt-0.5 text-sm text-muted">
            Track distributed jobs, run quick demos, or enqueue a custom JSON spec.
          </p>
        </div>
        <div class="flex flex-wrap items-center gap-2">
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

      <Show
        when={props.jobs.length > 0}
        fallback={
          <div class="rounded-xl border border-dashed border-border-strong bg-subtle/50 px-6 py-10 text-center text-sm text-muted">
            No jobs queued yet. Click{' '}
            <strong class="font-medium text-ink">Enqueue JSON Job</strong> or{' '}
            <strong class="font-medium text-ink">Launch Mandelbrot Demo</strong> to dispatch
            tasks across connected devices.
          </div>
        }
      >
        <div class="flex flex-col gap-3">
          <For each={props.jobs}>
            {(job) => {
              const progress = () => getJobProgress(job);
              const pct = () => Math.round(progress() * 100);
              const canCancel = () =>
                job.status === 'pending' || job.status === 'running';
              const isExpanded = () => expandedJobId() === job.id;
              const isCopied = () => copiedJobId() === job.id;
              const duration = () => jobDurationMs(job, nowMs());
              const eta = () => computeJobRateEta(job, nowMs());
              const badge = () => jobBadgeClasses(job.status);

              return (
                <article
                  class="flex flex-col gap-3 rounded-xl border border-border bg-surface p-4 transition-colors hover:border-border-strong"
                  data-job-id={job.id}
                  data-status={job.status}
                >
                  <div class="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                    <div class="min-w-0 flex-1">
                      <div class="flex flex-wrap items-center gap-2">
                        <h3 class="truncate text-sm font-semibold text-ink">{job.name}</h3>
                        <span
                          class={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize ${badge().pill}`}
                        >
                          <span class={`h-1.5 w-1.5 rounded-full ${badge().dot}`} />
                          {job.status}
                        </span>
                      </div>
                      <Show when={job.description}>
                        <p class="mt-1 line-clamp-1 text-xs text-muted">{job.description}</p>
                      </Show>
                    </div>

                    <div class="flex shrink-0 items-center gap-1.5">
                      <button
                        type="button"
                        class={GHOST_BTN}
                        aria-expanded={isExpanded()}
                        onClick={() => void toggleResults(job.id)}
                      >
                        {isExpanded() ? 'Hide Results' : 'View Results'}
                      </button>
                      <Show when={canCancel()}>
                        <button
                          type="button"
                          class={GHOST_DANGER_BTN}
                          disabled={props.busyAction}
                          onClick={() => props.onCancelJob(job.id)}
                        >
                          Cancel
                        </button>
                      </Show>
                    </div>
                  </div>

                  <div class="flex flex-col gap-1.5">
                    <div
                      class="h-1.5 w-full overflow-hidden rounded-full bg-elevated"
                      role="progressbar"
                      aria-label={`${job.name} progress`}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={pct()}
                    >
                      <div
                        class={`h-full rounded-full transition-[width] duration-300 ease-out ${progressFillClass(job.status)}`}
                        style={{ width: `${pct()}%` }}
                      />
                    </div>

                    <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <div class="flex flex-wrap items-center gap-2.5 font-mono text-muted">
                        <span>
                          {job.completedTasks} / {job.totalTasks} tasks complete
                        </span>
                        <Show when={eta()}>
                          {(info) => (
                            <span
                              class="tg-job-eta inline-flex items-center rounded-md border border-accent/25 bg-accent/10 px-1.5 py-0.5 text-[11px] font-medium text-accent"
                              title={info().title}
                            >
                              {info().label}
                            </span>
                          )}
                        </Show>
                      </div>

                      <div class="flex items-center gap-2.5">
                        <button
                          type="button"
                          class={`tg-job-id-pill inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2 py-0.5 font-mono text-[11px] transition-colors ${
                            isCopied()
                              ? 'is-copied border-ok/35 bg-ok/10 text-ok'
                              : 'border-border bg-subtle text-dim hover:border-border-strong hover:text-muted'
                          }`}
                          title={isCopied() ? 'Copied to clipboard' : `Copy job ID: ${job.id}`}
                          aria-label={isCopied() ? `Copied job ID ${job.id}` : `Copy job ID ${job.id}`}
                          onClick={() => void copyJobId(job.id)}
                        >
                          <Show
                            when={isCopied()}
                            fallback={
                              <svg
                                width="11"
                                height="11"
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
                              width="11"
                              height="11"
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
                          <span>{isCopied() ? 'Copied' : `ID: ${job.id.slice(0, 12)}`}</span>
                        </button>
                        <strong class="font-mono text-xs font-semibold text-ink">
                          {formatPercent(progress())}
                        </strong>
                      </div>
                    </div>
                  </div>

                  <Show when={isExpanded()}>
                    <div class="mt-1 flex flex-col gap-3 border-t border-border pt-3.5 animate-panel-in">
                      <div class="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-muted">
                        <span class="rounded-md border border-border bg-subtle px-2 py-0.5">
                          Pending: {job.pendingTasks}
                        </span>
                        <span
                          class={`rounded-md border px-2 py-0.5 ${
                            job.leasedTasks > 0
                              ? 'border-accent/30 bg-accent/10 text-accent'
                              : 'border-border bg-subtle'
                          }`}
                        >
                          Leased: {job.leasedTasks}
                        </span>
                        <span
                          class={`rounded-md border px-2 py-0.5 ${
                            job.completedTasks > 0
                              ? 'border-ok/30 bg-ok/10 text-ok'
                              : 'border-border bg-subtle'
                          }`}
                        >
                          Done: {job.completedTasks}
                        </span>
                        <span
                          class={`rounded-md border px-2 py-0.5 ${
                            job.failedTasks > 0
                              ? 'border-err/30 bg-err/10 text-err'
                              : 'border-border bg-subtle'
                          }`}
                        >
                          Failed: {job.failedTasks}
                        </span>
                        <Show when={job.cancelledTasks > 0}>
                          <span class="rounded-md border border-warn/30 bg-warn/10 px-2 py-0.5 text-warn">
                            Cancelled: {job.cancelledTasks}
                          </span>
                        </Show>
                        <Show when={duration() !== undefined}>
                          <span class="rounded-md border border-border bg-subtle px-2 py-0.5 text-dim">
                            Duration: {formatDuration(duration())}
                          </span>
                        </Show>
                        <span class="rounded-md border border-border bg-subtle px-2 py-0.5 font-sans text-dim">
                          Created {formatRelativeTime(job.createdAt)}
                        </span>
                      </div>

                      <Show when={loadingResultsId() === job.id}>
                        <div class="flex items-center gap-2 text-xs text-muted">
                          <span class="h-3.5 w-3.5 animate-spin rounded-full border-2 border-border-strong border-t-accent" />
                          Loading task results...
                        </div>
                      </Show>

                      <Show when={resultsErrorMap()[job.id]}>
                        <div
                          class="rounded-lg border border-err/30 bg-err/10 px-3 py-2 text-xs text-err"
                          role="alert"
                        >
                          {resultsErrorMap()[job.id]}
                        </div>
                      </Show>

                      <Show when={resultsMap()[job.id]}>
                        {(tasks) => {
                          const mosaic = createMemo(() => extractMandelbrotMosaic(tasks()));
                          const checkpointedTasks = createMemo(() =>
                            tasks().filter((t) => Boolean(t.checkpoint || t.resumedFromCheckpoint))
                          );
                          return (
                            <>
                              <div class="tg-results-toolbar flex flex-wrap items-center justify-between gap-2">
                                <span class="font-mono text-xs text-dim">
                                  {tasks().length} {tasks().length === 1 ? 'task result' : 'task results'}
                                </span>
                                <div class="flex flex-wrap items-center gap-1.5">
                                  <button
                                    type="button"
                                    class={`tg-download-json-btn ${GHOST_BTN}`}
                                    disabled={tasks().length === 0}
                                    onClick={() => handleDownloadJson(job.id, tasks())}
                                  >
                                    Download JSON
                                  </button>
                                  <button
                                    type="button"
                                    class={`tg-download-ndjson-btn ${GHOST_BTN}`}
                                    disabled={tasks().length === 0}
                                    onClick={() => handleDownloadNdjson(job.id, tasks())}
                                  >
                                    Download NDJSON
                                  </button>
                                </div>
                              </div>

                              <Show when={checkpointedTasks().length > 0}>
                                <div class="tg-task-checkpoints flex flex-col gap-1.5">
                                  <For each={checkpointedTasks()}>
                                    {(task) => (
                                      <div
                                        class="tg-task-checkpoint-row flex flex-wrap items-center gap-2 rounded-lg border border-border bg-subtle px-3 py-1.5 text-xs"
                                        data-task-id={task.id}
                                      >
                                        <span class="font-mono font-semibold text-ink">
                                          {task.key}
                                        </span>
                                        <span class="rounded-md border border-border bg-elevated px-1.5 py-0.5 text-[11px] text-muted">
                                          {task.status}
                                        </span>
                                        <Show when={task.checkpoint}>
                                          {(ckpt) => (
                                            <span
                                              class="tg-checkpoint-badge rounded-md border border-accent/30 bg-accent/10 px-2 py-0.5 font-mono text-[11px] font-medium text-accent"
                                              title={ckpt().stage || ckpt().message || undefined}
                                            >
                                              ckpt #{ckpt().seq} · {formatPercent(ckpt().progress)}
                                            </span>
                                          )}
                                        </Show>
                                        <Show when={task.resumedFromCheckpoint}>
                                          <span class="tg-resumed-pill rounded-md border border-ok/30 bg-ok/10 px-2 py-0.5 text-[11px] font-medium text-ok">
                                            resumed
                                          </span>
                                        </Show>
                                      </div>
                                    )}
                                  </For>
                                </div>
                              </Show>

                              <Show when={mosaic().tiles.length > 0}>
                                <div class="rounded-xl border border-border bg-subtle/70 p-3">
                                  <MandelbrotMosaic
                                    tiles={mosaic().tiles}
                                    tilesX={mosaic().tilesX}
                                    tilesY={mosaic().tilesY}
                                  />
                                </div>
                              </Show>

                              <pre class="max-h-96 overflow-auto rounded-xl border border-border bg-subtle p-3.5 font-mono text-[11px] leading-relaxed text-muted">
                                {JSON.stringify(
                                  tasks().map((t) => ({
                                    key: t.key,
                                    status: t.status,
                                    executor: t.executor,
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
                  </Show>
                </article>
              );
            }}
          </For>
        </div>
      </Show>
    </section>
  );
}
