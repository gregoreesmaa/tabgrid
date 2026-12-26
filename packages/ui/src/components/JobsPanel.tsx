import { For, Show, createSignal } from 'solid-js';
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

function jobDurationMs(job: JobRecord): number | undefined {
  if (typeof job.finishedAt === 'number' && job.finishedAt >= job.createdAt) {
    return job.finishedAt - job.createdAt;
  }
  if (job.status === 'running' || job.status === 'pending') {
    return Math.max(0, Date.now() - job.createdAt);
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
              const duration = () => jobDurationMs(job);

              return (
                <article class="job-card" data-job-id={job.id}>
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
                      <span class="mono" style={{ display: 'inline-flex', gap: '10px' }}>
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
                    <span class="badge badge-muted mono">ID: {job.id.slice(0, 12)}</span>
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
