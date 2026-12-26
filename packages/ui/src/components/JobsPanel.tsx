import { For, Show, createEffect, createSignal, onCleanup } from 'solid-js';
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

function jobBadgeClass(status: JobRecord['status']): string {
  switch (status) {
    case 'completed':
      return 'badge-success';
    case 'running':
      return 'badge-accent';
    case 'failed':
      return 'badge-danger';
    case 'cancelled':
      return 'badge-warning';
    default:
      return 'badge-muted';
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
  }, 1000);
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

export function JobsPanel(props: JobsPanelProps) {
  const [expandedJobId, setExpandedJobId] = createSignal<string | null>(null);
  const [loadingResultsId, setLoadingResultsId] = createSignal<string | null>(null);
  const [resultsMap, setResultsMap] = createSignal<Record<string, TaskRecord[]>>({});
  const [resultsError, setResultsError] = createSignal<string | null>(null);
  const [copiedJobId, setCopiedJobId] = createSignal<string | null>(null);
  const [nowMs, setNowMs] = createSignal(Date.now());
  let copiedResetTimer: ReturnType<typeof setTimeout> | undefined;

  onCleanup(() => {
    if (copiedResetTimer !== undefined) {
      clearTimeout(copiedResetTimer);
    }
  });

  createEffect(() => {
    const hasRunningProgress = props.jobs.some(
      (job) =>
        job.status === 'running' &&
        job.completedTasks > 0 &&
        job.totalTasks > job.completedTasks
    );
    if (!hasRunningProgress) {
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
    setResultsError(null);
    setLoadingResultsId(jobId);
    try {
      const tasks = await props.onFetchJobResults(jobId);
      setResultsMap((prev) => ({ ...prev, [jobId]: tasks }));
    } catch (error) {
      setResultsError(
        error instanceof Error ? error.message : 'Failed to load job results'
      );
    } finally {
      setLoadingResultsId(null);
    }
  }

  return (
    <section class="panel" aria-label="Jobs and Queue">
      <div class="panel-header">
        <div>
          <h2 class="panel-title">Jobs &amp; Queue</h2>
          <p class="panel-subtitle">
            Monitor distributed job progress, launch built-in demos, or enqueue arbitrary JSON tasks.
          </p>
        </div>
        <div class="hero-actions">
          <button
            type="button"
            class="btn btn-primary"
            disabled={props.busyAction}
            onClick={() => props.onLaunchDemo('mandelbrot')}
          >
            Launch Mandelbrot Demo
          </button>
          <button
            type="button"
            class="btn"
            disabled={props.busyAction}
            onClick={() => props.onLaunchDemo('matmul')}
          >
            Launch MatMul Demo
          </button>
          <button
            type="button"
            class="btn"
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
          <div class="empty-state">
            No jobs queued yet. Click <strong>Launch Mandelbrot Demo</strong> to dispatch a
            multi-tile Mandelbrot mosaic across connected devices.
          </div>
        }
      >
        <div class="stack-md">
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

              return (
                <article class="job-card" data-job-id={job.id} data-status={job.status}>
                  <div class="job-card-top">
                    <div>
                      <div
                        style={{
                          display: 'flex',
                          'align-items': 'center',
                          gap: '8px',
                          'flex-wrap': 'wrap'
                        }}
                      >
                        <h3 class="job-title">{job.name}</h3>
                        <span class={`badge ${jobBadgeClass(job.status)}`}>
                          <span class="status-dot" />
                          {job.status}
                        </span>
                      </div>
                      <Show when={job.description}>
                        <p class="panel-subtitle">{job.description}</p>
                      </Show>
                    </div>
                    <div class="job-actions">
                      <button
                        type="button"
                        class="btn btn-sm"
                        aria-expanded={isExpanded()}
                        onClick={() => void toggleResults(job.id)}
                      >
                        {isExpanded() ? 'Hide Results' : 'View Results'}
                      </button>
                      <Show when={canCancel()}>
                        <button
                          type="button"
                          class="btn btn-danger btn-sm"
                          disabled={props.busyAction}
                          onClick={() => props.onCancelJob(job.id)}
                        >
                          Cancel
                        </button>
                      </Show>
                    </div>
                  </div>

                  <div>
                    <div
                      style={{
                        display: 'flex',
                        'justify-content': 'space-between',
                        'font-size': '0.82rem',
                        'margin-bottom': '6px',
                        gap: '8px',
                        'flex-wrap': 'wrap'
                      }}
                    >
                      <span class="mono">
                        {job.completedTasks} / {job.totalTasks} tasks complete
                      </span>
                      <span class="mono" style={{ display: 'inline-flex', 'align-items': 'center', gap: '10px', 'flex-wrap': 'wrap' }}>
                        <Show when={eta()}>
                          {(info) => (
                            <span
                              class="badge badge-accent mono tg-job-eta"
                              title={info().title}
                              style={{ 'font-size': '0.72rem', padding: '2px 7px' }}
                            >
                              {info().label}
                            </span>
                          )}
                        </Show>
                        <Show when={duration() !== undefined}>
                          <span style={{ color: 'var(--text-muted)' }}>
                            Duration: {formatDuration(duration())}
                          </span>
                        </Show>
                        <strong>{formatPercent(progress())}</strong>
                      </span>
                    </div>
                    <div
                      class="progress-track"
                      role="progressbar"
                      aria-label={`${job.name} progress`}
                      aria-valuemin={0}
                      aria-valuemax={100}
                      aria-valuenow={pct()}
                    >
                      <div
                        class={`progress-fill ${job.status === 'running' ? 'progress-fill-animated' : ''}`}
                        style={{
                          width: `${pct()}%`,
                          transition: 'width 260ms cubic-bezier(0.22, 1, 0.36, 1)'
                        }}
                      />
                    </div>
                  </div>

                  <div class="job-meta" style={{ gap: '8px' }}>
                    <button
                      type="button"
                      class={`badge mono tg-job-id-pill${isCopied() ? ' badge-success is-copied' : ' badge-muted'}`}
                      title={isCopied() ? 'Copied to clipboard' : `Copy job ID: ${job.id}`}
                      aria-label={isCopied() ? `Copied job ID ${job.id}` : `Copy job ID ${job.id}`}
                      onClick={() => void copyJobId(job.id)}
                      style={{
                        cursor: 'pointer',
                        display: 'inline-flex',
                        'align-items': 'center',
                        gap: '5px',
                        'font-family': 'var(--font-mono)'
                      }}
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
                    <span class="badge badge-muted mono">
                      Pending: {job.pendingTasks}
                    </span>
                    <span
                      class={`badge ${job.leasedTasks > 0 ? 'badge-accent' : 'badge-muted'} mono`}
                    >
                      Leased: {job.leasedTasks}
                    </span>
                    <span
                      class={`badge ${job.completedTasks > 0 ? 'badge-success' : 'badge-muted'} mono`}
                    >
                      Done: {job.completedTasks}
                    </span>
                    <span
                      class={`badge ${job.failedTasks > 0 ? 'badge-danger' : 'badge-muted'} mono`}
                    >
                      Failed: {job.failedTasks}
                    </span>
                    <Show when={job.cancelledTasks > 0}>
                      <span class="badge badge-warning mono">
                        Cancelled: {job.cancelledTasks}
                      </span>
                    </Show>
                    <span class="badge badge-muted">
                      Created {formatRelativeTime(job.createdAt)}
                    </span>
                  </div>

                  <Show when={isExpanded()}>
                    <div
                      class="results-drawer stack-md"
                      style={{
                        'margin-top': '4px',
                        'padding-top': '12px',
                        'border-top': '1px solid var(--border)'
                      }}
                    >
                      <Show when={loadingResultsId() === job.id}>
                        <div class="job-meta">Loading task results...</div>
                      </Show>
                      <Show when={resultsError()}>
                        <div class="alert alert-danger" role="alert">
                          {resultsError()}
                        </div>
                      </Show>
                      <Show when={resultsMap()[job.id]}>
                        {(tasks) => {
                          const mosaic = () => extractMandelbrotMosaic(tasks());
                          return (
                            <>
                              <div
                                class="tg-results-toolbar"
                                style={{
                                  display: 'flex',
                                  'align-items': 'center',
                                  'justify-content': 'space-between',
                                  gap: '8px',
                                  'flex-wrap': 'wrap'
                                }}
                              >
                                <span
                                  class="mono"
                                  style={{
                                    'font-size': '0.76rem',
                                    color: 'var(--text-muted)'
                                  }}
                                >
                                  {tasks().length} {tasks().length === 1 ? 'task result' : 'task results'}
                                </span>
                                <div style={{ display: 'inline-flex', gap: '6px', 'flex-wrap': 'wrap' }}>
                                  <button
                                    type="button"
                                    class="btn btn-sm tg-download-json-btn"
                                    disabled={tasks().length === 0}
                                    onClick={() => handleDownloadJson(job.id, tasks())}
                                  >
                                    Download JSON
                                  </button>
                                  <button
                                    type="button"
                                    class="btn btn-sm tg-download-ndjson-btn"
                                    disabled={tasks().length === 0}
                                    onClick={() => handleDownloadNdjson(job.id, tasks())}
                                  >
                                    Download NDJSON
                                  </button>
                                </div>
                              </div>
                              <Show when={mosaic().tiles.length > 0}>
                                <div class="mosaic-wrap">
                                  <MandelbrotMosaic
                                    tiles={mosaic().tiles}
                                    tilesX={mosaic().tilesX}
                                    tilesY={mosaic().tilesY}
                                  />
                                </div>
                              </Show>
                              <pre class="results-preview">
                                {JSON.stringify(
                                  tasks().map((t) => ({
                                    key: t.key,
                                    status: t.status,
                                    executor: t.executor,
                                    workerId: t.workerId,
                                    durationMs: t.durationMs,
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
