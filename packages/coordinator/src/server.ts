import { readFile } from 'node:fs/promises';
import http, { type IncomingMessage, type ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  validateCapabilities,
  validateJobSpec,
  validateProgressUpdate,
  validateTaskFailure,
  validateTaskSubmission,
  type GridEvent
} from '@tabgrid/protocol';
import { serveStaticFile } from './assets.js';
import { SseBroker } from './sse.js';
import type { GridStore } from './store.js';

export interface CoordinatorServerOptions {
  store: GridStore;
  assetsDir?: string;
  uiDistDir?: string;
  corsOrigin?: string;
  reaperIntervalMs?: number;
  /** Opt-in COOP/COEP headers for SharedArrayBuffer / cross-origin isolation. */
  crossOriginIsolation?: boolean;
  /** SSE keepalive ping interval in milliseconds (default 15000). */
  sseKeepaliveMs?: number;
  /** Maximum JSON request body size in bytes (default 16 MiB). */
  maxBodyBytes?: number;
}

export interface CoordinatorServer {
  readonly server: http.Server;
  readonly broker: SseBroker;
  readonly url: string;
  start(port?: number, host?: string): Promise<string>;
  stop(): Promise<void>;
}

const DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024;
const DEFAULT_REAPER_INTERVAL_MS = 5_000;
const MODULE_DIR = path.dirname(fileURLToPath(import.meta.url));
const JOIN_BUNDLE_CANDIDATES = [
  path.join(MODULE_DIR, 'join-bundle.mjs'),
  path.resolve(MODULE_DIR, '..', 'dist', 'join-bundle.mjs')
];
const SAFE_HOST_PATTERN = /^[A-Za-z0-9._:\-[\]]+$/;

function requestOrigin(req: IncomingMessage): string {
  const forwardedProto = req.headers['x-forwarded-proto'];
  const rawProto = Array.isArray(forwardedProto)
    ? forwardedProto[0]
    : typeof forwardedProto === 'string'
      ? forwardedProto.split(',')[0]
      : undefined;
  const candidateProto = rawProto?.trim().toLowerCase();
  const proto = candidateProto === 'https' || candidateProto === 'http' ? candidateProto : 'http';

  const rawHost = typeof req.headers.host === 'string' ? req.headers.host.trim() : '';
  const host = rawHost.length > 0 && SAFE_HOST_PATTERN.test(rawHost) ? rawHost : '127.0.0.1:8765';
  return `${proto}://${host}`;
}

async function readJoinBundle(): Promise<string | null> {
  for (const candidate of JOIN_BUNDLE_CANDIDATES) {
    try {
      return await readFile(candidate, 'utf8');
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | null)?.code;
      if (code === 'ENOENT') {
        continue;
      }
      throw err;
    }
  }
  return null;
}

function sendText(
  res: ServerResponse,
  statusCode: number,
  contentType: string,
  body: string
): void {
  res.statusCode = statusCode;
  res.setHeader('Content-Type', contentType);
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Content-Length', Buffer.byteLength(body));
  res.end(body);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

class HttpError extends Error {
  constructor(
    readonly statusCode: number,
    message: string
  ) {
    super(message);
    this.name = 'HttpError';
  }
}

async function readJsonBody(
  req: IncomingMessage,
  maxBytes: number
): Promise<unknown> {
  const chunks: Buffer[] = [];
  let total = 0;

  for await (const chunk of req) {
    const buf = typeof chunk === 'string' ? Buffer.from(chunk) : chunk;
    total += buf.length;
    if (total > maxBytes) {
      throw new HttpError(413, `Request body exceeds maximum size of ${maxBytes} bytes`);
    }
    chunks.push(buf);
  }

  if (total === 0) {
    return {};
  }

  const raw = Buffer.concat(chunks).toString('utf8');
  try {
    return JSON.parse(raw) as unknown;
  } catch {
    throw new HttpError(400, 'Invalid JSON request body');
  }
}

function sendJson(
  res: ServerResponse,
  statusCode: number,
  body: unknown
): void {
  const payload = JSON.stringify(body);
  res.statusCode = statusCode;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('Content-Length', Buffer.byteLength(payload));
  res.end(payload);
}

function sendNoContent(res: ServerResponse): void {
  res.statusCode = 204;
  res.end();
}

function decodeSegment(raw: string): string {
  try {
    return decodeURIComponent(raw);
  } catch {
    throw new HttpError(400, 'Malformed URL path parameter');
  }
}

function applyBaseHeaders(
  res: ServerResponse,
  corsOrigin: string,
  crossOriginIsolation: boolean
): void {
  res.setHeader('Access-Control-Allow-Origin', corsOrigin);
  res.setHeader(
    'Access-Control-Allow-Methods',
    'GET, POST, PUT, PATCH, DELETE, OPTIONS'
  );
  res.setHeader(
    'Access-Control-Allow-Headers',
    'Content-Type, Authorization, X-Requested-With, Range'
  );
  res.setHeader(
    'Access-Control-Expose-Headers',
    'Content-Length, Content-Range, ETag, Accept-Ranges'
  );
  if (crossOriginIsolation) {
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
  }
}

function isNotFoundError(err: unknown): boolean {
  if (!(err instanceof Error)) {
    return false;
  }
  return /not found/i.test(err.message);
}

function isConflictError(err: unknown): boolean {
  if (!(err instanceof Error)) {
    return false;
  }
  return /lease|conflict|token|mismatch|expired|not leased|already/i.test(err.message);
}

/**
 * Creates the TabGrid HTTP/SSE coordinator server with REST API, static asset
 * serving, and optional SPA UI hosting.
 */
export function createCoordinatorServer(
  opts: CoordinatorServerOptions
): CoordinatorServer {
  const {
    store,
    assetsDir,
    uiDistDir,
    corsOrigin = '*',
    reaperIntervalMs = DEFAULT_REAPER_INTERVAL_MS,
    crossOriginIsolation = false,
    sseKeepaliveMs = 15_000,
    maxBodyBytes = DEFAULT_MAX_BODY_BYTES
  } = opts;

  const broker = new SseBroker({ keepaliveIntervalMs: sseKeepaliveMs });
  const startedAt = Date.now();
  let currentUrl = '';
  let reaperTimer: NodeJS.Timeout | undefined;

  const emit = (event: GridEvent): void => {
    broker.broadcast(event);
  };

  const handleRequest = async (
    req: IncomingMessage,
    res: ServerResponse
  ): Promise<void> => {
    applyBaseHeaders(res, corsOrigin, crossOriginIsolation);

    const method = (req.method ?? 'GET').toUpperCase();
    if (method === 'OPTIONS') {
      sendNoContent(res);
      return;
    }

    const rawUrl = req.url ?? '/';
    const qIdx = rawUrl.indexOf('?');
    const rawPathname = qIdx === -1 ? rawUrl : rawUrl.slice(0, qIdx);
    const parsedUrl = new URL(rawUrl, 'http://localhost');
    const pathname = rawPathname;

    // ------------------------------------------------------------------
    // API Routes
    // ------------------------------------------------------------------
    if (pathname === '/api/health' && method === 'GET') {
      const now = Date.now();
      sendJson(res, 200, {
        ok: true,
        uptimeMs: now - startedAt,
        now
      });
      return;
    }

    if (pathname === '/api/snapshot' && method === 'GET') {
      sendJson(res, 200, store.getSnapshot());
      return;
    }

    if (pathname === '/api/metrics' && method === 'GET') {
      const parseOptionalNumber = (name: string): number | undefined => {
        const raw = parsedUrl.searchParams.get(name);
        if (raw === null || raw.trim() === '') {
          return undefined;
        }
        const num = Number(raw);
        if (!Number.isFinite(num)) {
          throw new HttpError(400, `Query parameter "${name}" must be a finite number`);
        }
        return num;
      };

      const since = parseOptionalNumber('since');
      const until = parseOptionalNumber('until');
      const bucketMs = parseOptionalNumber('bucketMs');
      const limit = parseOptionalNumber('limit');

      if (bucketMs !== undefined && bucketMs <= 0) {
        throw new HttpError(400, 'Query parameter "bucketMs" must be greater than 0');
      }
      if (limit !== undefined && limit < 0) {
        throw new HttpError(400, 'Query parameter "limit" must be non-negative');
      }

      const rawWorkerId = parsedUrl.searchParams.get('workerId');
      const workerId =
        rawWorkerId !== null && rawWorkerId.trim() !== ''
          ? rawWorkerId.trim()
          : undefined;
      const rawJobId = parsedUrl.searchParams.get('jobId');
      const jobId =
        rawJobId !== null && rawJobId.trim() !== ''
          ? rawJobId.trim()
          : undefined;

      sendJson(
        res,
        200,
        store.getMetrics({
          ...(since !== undefined ? { since } : {}),
          ...(until !== undefined ? { until } : {}),
          ...(workerId !== undefined ? { workerId } : {}),
          ...(jobId !== undefined ? { jobId } : {}),
          ...(bucketMs !== undefined ? { bucketMs } : {}),
          ...(limit !== undefined ? { limit } : {})
        })
      );
      return;
    }

    if (pathname === '/api/events' && method === 'GET') {
      broker.addClient(res, store.getSnapshot());
      return;
    }

    if (pathname === '/api/workers' && method === 'GET') {
      sendJson(res, 200, { workers: store.listWorkers() });
      return;
    }

    if (pathname === '/api/workers/register' && method === 'POST') {
      const body = await readJsonBody(req, maxBodyBytes);
      if (!isRecord(body)) {
        throw new HttpError(400, 'Request body must be an object');
      }
      const capsRes = validateCapabilities(body.capabilities);
      if (!capsRes.ok) {
        throw new HttpError(400, capsRes.error);
      }

      const id =
        typeof body.id === 'string' && body.id.trim().length > 0
          ? body.id.trim()
          : undefined;
      const name =
        typeof body.name === 'string' && body.name.trim().length > 0
          ? body.name.trim()
          : undefined;
      const headerUa = req.headers['user-agent'];
      const userAgent =
        typeof body.userAgent === 'string'
          ? body.userAgent
          : typeof headerUa === 'string'
            ? headerUa
            : undefined;

      const worker = store.registerWorker({
        id,
        name,
        capabilities: capsRes.value,
        userAgent
      });
      emit({
        type: 'worker.registered',
        timestamp: Date.now(),
        data: worker
      });
      sendJson(res, 200, worker);
      return;
    }

    const workerMatch = /^\/api\/workers\/([^/]+)\/(heartbeat|offline|claim)$/.exec(
      pathname
    );
    if (workerMatch && method === 'POST') {
      const workerId = decodeSegment(workerMatch[1]);
      const action = workerMatch[2];

      if (action === 'heartbeat') {
        const body = await readJsonBody(req, maxBodyBytes);
        if (!isRecord(body)) {
          throw new HttpError(400, 'Request body must be an object');
        }

        let capabilities = undefined;
        if (body.capabilities !== undefined) {
          const capsRes = validateCapabilities(body.capabilities);
          if (!capsRes.ok) {
            throw new HttpError(400, capsRes.error);
          }
          capabilities = capsRes.value;
        }

        let leaseToken =
          typeof body.leaseToken === 'string' && body.leaseToken.trim().length > 0
            ? body.leaseToken.trim()
            : undefined;
        let progressValue: number | undefined;
        let progressMessage =
          typeof body.progressMessage === 'string' ? body.progressMessage : undefined;

        if (isRecord(body.progress)) {
          const progRes = validateProgressUpdate({ workerId, ...body.progress });
          if (!progRes.ok) {
            throw new HttpError(400, progRes.error);
          }
          leaseToken = progRes.value.leaseToken;
          progressValue = progRes.value.progress;
          progressMessage = progRes.value.message ?? progressMessage;
        } else if (body.progress !== undefined) {
          if (
            typeof body.progress !== 'number' ||
            !Number.isFinite(body.progress) ||
            body.progress < 0 ||
            body.progress > 1
          ) {
            throw new HttpError(400, 'progress must be a finite number between 0 and 1');
          }
          progressValue = body.progress;
        }

        const hbResult = store.heartbeatWorker(workerId, {
          capabilities,
          leaseToken,
          progress: progressValue,
          progressMessage
        });
        if (!hbResult) {
          throw new HttpError(404, `Worker "${workerId}" not found`);
        }

        const { worker, leaseExpiresAt, taskId: renewedTaskId } = hbResult;
        const now = Date.now();
        const progressTaskId = renewedTaskId ?? worker.activeTaskId;
        if (
          (progressValue !== undefined || progressMessage !== undefined) &&
          progressTaskId
        ) {
          const task = store.getTask(progressTaskId);
          if (task) {
            emit({
              type: 'task.progress',
              timestamp: now,
              data: {
                taskId: task.id,
                jobId: task.jobId,
                workerId,
                progress: task.progress,
                ...(task.progressMessage !== undefined
                  ? { message: task.progressMessage }
                  : {})
              }
            });
          }
        }
        emit({
          type: 'worker.updated',
          timestamp: now,
          data: worker
        });
        sendJson(res, 200, {
          ok: true,
          worker,
          ...(leaseExpiresAt !== undefined ? { leaseExpiresAt } : {})
        });
        return;
      }

      if (action === 'offline') {
        const offlineWorker = store.setWorkerOffline(workerId);
        if (!offlineWorker) {
          throw new HttpError(404, `Worker "${workerId}" not found`);
        }
        const now = Date.now();
        emit({
          type: 'worker.offline',
          timestamp: now,
          data: { workerId }
        });
        sendJson(res, 200, { ok: true, workerId, worker: offlineWorker });
        return;
      }

      if (action === 'claim') {
        if (!store.getWorker(workerId)) {
          throw new HttpError(404, `Worker "${workerId}" not found`);
        }
        const body = await readJsonBody(req, maxBodyBytes);
        const allowConcurrent = isRecord(body) && body.allowConcurrent === true;
        const lease = store.claimTask(workerId, { allowConcurrent });
        if (!lease) {
          sendNoContent(res);
          return;
        }
        const now = Date.now();
        emit({
          type: 'task.leased',
          timestamp: now,
          data: {
            taskId: lease.task.id,
            jobId: lease.task.jobId,
            workerId,
            leaseExpiresAt: lease.leaseExpiresAt
          }
        });
        const updatedWorker = store.getWorker(workerId);
        if (updatedWorker) {
          emit({ type: 'worker.updated', timestamp: now, data: updatedWorker });
        }
        const updatedJob = store.getJob(lease.task.jobId);
        if (updatedJob) {
          emit({ type: 'job.updated', timestamp: now, data: updatedJob });
        }
        sendJson(res, 200, { lease });
        return;
      }
    }

    const taskMatch = /^\/api\/tasks\/([^/]+)\/(complete|fail)$/.exec(pathname);
    if (taskMatch && method === 'POST') {
      const taskId = decodeSegment(taskMatch[1]);
      const action = taskMatch[2];
      const body = await readJsonBody(req, maxBodyBytes);

      if (action === 'complete') {
        const subRes = validateTaskSubmission(body);
        if (!subRes.ok) {
          throw new HttpError(400, subRes.error);
        }
        const existingTask = store.getTask(taskId);
        if (!existingTask) {
          throw new HttpError(404, `Task "${taskId}" not found`);
        }
        if (
          existingTask.status !== 'leased' ||
          existingTask.workerId !== subRes.value.workerId ||
          existingTask.leaseToken !== subRes.value.leaseToken
        ) {
          throw new HttpError(409, `Unable to complete task "${taskId}" (invalid lease or state)`);
        }
        const task = store.completeTask(subRes.value);
        if (!task) {
          throw new HttpError(409, `Unable to complete task "${taskId}" (invalid lease or state)`);
        }
        const now = Date.now();
        emit({
          type: 'task.completed',
          timestamp: now,
          data: {
            taskId: task.id,
            jobId: task.jobId,
            workerId: subRes.value.workerId,
            durationMs: task.durationMs
          }
        });
        const updatedWorker = store.getWorker(subRes.value.workerId);
        if (updatedWorker) {
          emit({ type: 'worker.updated', timestamp: now, data: updatedWorker });
        }
        const updatedJob = store.getJob(task.jobId);
        if (updatedJob) {
          emit({ type: 'job.updated', timestamp: now, data: updatedJob });
        }
        sendJson(res, 200, { ok: true, task, job: updatedJob });
        return;
      }

      if (action === 'fail') {
        const failRes = validateTaskFailure(body);
        if (!failRes.ok) {
          throw new HttpError(400, failRes.error);
        }
        const existingTask = store.getTask(taskId);
        if (!existingTask) {
          throw new HttpError(404, `Task "${taskId}" not found`);
        }
        if (
          existingTask.status !== 'leased' ||
          existingTask.workerId !== failRes.value.workerId ||
          existingTask.leaseToken !== failRes.value.leaseToken
        ) {
          throw new HttpError(409, `Unable to fail task "${taskId}" (invalid lease or state)`);
        }
        const task = store.failTask(failRes.value);
        if (!task) {
          throw new HttpError(409, `Unable to fail task "${taskId}" (invalid lease or state)`);
        }
        const now = Date.now();
        const requeued = task.status === 'pending';
        emit({
          type: 'task.failed',
          timestamp: now,
          data: {
            taskId: task.id,
            jobId: task.jobId,
            workerId: failRes.value.workerId,
            error: failRes.value.error,
            requeued
          }
        });
        if (requeued) {
          emit({
            type: 'task.requeued',
            timestamp: now,
            data: {
              taskId: task.id,
              jobId: task.jobId,
              reason: failRes.value.error
            }
          });
        }
        const updatedWorker = store.getWorker(failRes.value.workerId);
        if (updatedWorker) {
          emit({ type: 'worker.updated', timestamp: now, data: updatedWorker });
        }
        const updatedJob = store.getJob(task.jobId);
        if (updatedJob) {
          emit({ type: 'job.updated', timestamp: now, data: updatedJob });
        }
        sendJson(res, 200, { ok: true, task, job: updatedJob, requeued });
        return;
      }
    }

    if (pathname === '/api/jobs' && method === 'GET') {
      sendJson(res, 200, { jobs: store.listJobs() });
      return;
    }

    if (pathname === '/api/jobs' && method === 'POST') {
      const body = await readJsonBody(req, maxBodyBytes);
      const jobRes = validateJobSpec(body);
      if (!jobRes.ok) {
        throw new HttpError(400, jobRes.error);
      }
      const created = store.createJob(jobRes.value);
      emit({
        type: 'job.created',
        timestamp: Date.now(),
        data: created.job
      });
      sendJson(res, 201, created);
      return;
    }

    const jobResultsMatch = /^\/api\/jobs\/([^/]+)\/results$/.exec(pathname);
    if (jobResultsMatch && method === 'GET') {
      const jobId = decodeSegment(jobResultsMatch[1]);
      const job = store.getJob(jobId);
      if (!job) {
        throw new HttpError(404, `Job "${jobId}" not found`);
      }
      const tasks = store.listJobTasks(jobId);
      const results = tasks
        .filter((t) => t.status === 'completed' || t.status === 'failed' || t.status === 'cancelled')
        .map((t) => ({
          taskId: t.id,
          key: t.key,
          status: t.status,
          executor: t.executor,
          workerId: t.workerId,
          durationMs: t.durationMs,
          result: t.result,
          error: t.error,
          finishedAt: t.finishedAt
        }));

      const format = parsedUrl.searchParams.get('format');
      if (format === 'ndjson' || format === 'jsonl') {
        const lines = results.map((row) => JSON.stringify(row)).join('\n');
        const payload = lines.length > 0 ? lines + '\n' : '';
        res.statusCode = 200;
        res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
        res.setHeader('Cache-Control', 'no-store');
        res.setHeader('Content-Length', Buffer.byteLength(payload));
        res.end(payload);
        return;
      }

      sendJson(res, 200, {
        jobId: job.id,
        status: job.status,
        results
      });
      return;
    }

    const jobCancelMatch = /^\/api\/jobs\/([^/]+)\/cancel$/.exec(pathname);
    if (jobCancelMatch && method === 'POST') {
      const jobId = decodeSegment(jobCancelMatch[1]);
      const cancelled = store.cancelJob(jobId);
      if (!cancelled) {
        throw new HttpError(404, `Job "${jobId}" not found`);
      }
      const now = Date.now();
      emit({
        type: 'job.updated',
        timestamp: now,
        data: cancelled
      });
      for (const task of store.listJobTasks(jobId)) {
        if (task.status === 'cancelled') {
          emit({
            type: 'task.cancelled',
            timestamp: now,
            data: { taskId: task.id, jobId }
          });
        }
      }
      sendJson(res, 200, { ok: true, job: cancelled });
      return;
    }

    const jobMatch = /^\/api\/jobs\/([^/]+)$/.exec(pathname);
    if (jobMatch && method === 'GET') {
      const jobId = decodeSegment(jobMatch[1]);
      const job = store.getJob(jobId);
      if (!job) {
        throw new HttpError(404, `Job "${jobId}" not found`);
      }
      const tasks = store.listJobTasks(jobId);
      sendJson(res, 200, { job, tasks });
      return;
    }

    if (pathname.startsWith('/api/')) {
      throw new HttpError(404, `Unknown API route: ${method} ${pathname}`);
    }

    // ------------------------------------------------------------------
    // Static Assets (/assets/*)
    // ------------------------------------------------------------------
    if (pathname === '/assets' || pathname.startsWith('/assets/')) {
      if (method !== 'GET' && method !== 'HEAD') {
        throw new HttpError(405, 'Method Not Allowed');
      }
      if (!assetsDir) {
        throw new HttpError(404, 'Asset server is not configured');
      }
      const relPath = pathname.slice('/assets'.length);
      const outcome = await serveStaticFile(req, res, assetsDir, relPath);
      if (outcome === 'served') {
        return;
      }
      if (outcome === 'forbidden') {
        throw new HttpError(403, 'Forbidden');
      }
      if (outcome === 'bad_request') {
        throw new HttpError(400, 'Bad Request');
      }
      throw new HttpError(404, 'Asset not found');
    }

    // ------------------------------------------------------------------
    // Zero-Clone Terminal Join Endpoints (/join.mjs, /join.sh, /join.ps1)
    // ------------------------------------------------------------------
    if (pathname === '/join.mjs' && method === 'GET') {
      const bundle = await readJoinBundle();
      if (bundle === null) {
        sendJson(res, 503, { error: 'Join bundle not built. Run npm run build.' });
        return;
      }
      const origin = requestOrigin(req);
      const inject = `globalThis.__TABGRID_DEFAULT_URL__ = ${JSON.stringify(origin)};\n`;
      let payload: string;
      if (bundle.startsWith('#!')) {
        const nl = bundle.indexOf('\n');
        payload =
          nl !== -1
            ? `${bundle.slice(0, nl + 1)}${inject}${bundle.slice(nl + 1)}`
            : `${bundle}\n${inject}`;
      } else {
        payload = `${inject}${bundle}`;
      }
      sendText(res, 200, 'text/javascript; charset=utf-8', payload);
      return;
    }

    if (pathname === '/join.sh' && method === 'GET') {
      const origin = requestOrigin(req);
      const script = [
        '#!/usr/bin/env sh',
        'set -eu',
        'command -v node >/dev/null 2>&1 || { echo "Error: Node.js (>=20) is required to run TabGrid worker." >&2; exit 1; }',
        'TMP="$(mktemp "${TMPDIR:-/tmp}/tabgrid-join.XXXXXX.mjs")"',
        'trap \'rm -f "$TMP"\' EXIT INT TERM',
        `curl -fsSL "${origin}/join.mjs" -o "$TMP"`,
        `exec node "$TMP" --url "${origin}" "$@"`,
        ''
      ].join('\n');
      sendText(res, 200, 'text/x-shellscript; charset=utf-8', script);
      return;
    }

    if (pathname === '/join.ps1' && method === 'GET') {
      const origin = requestOrigin(req);
      const script = [
        "$ErrorActionPreference = 'Stop'",
        'if (-not (Get-Command node -ErrorAction SilentlyContinue)) { Write-Error "Node.js (>=20) is required to run TabGrid worker."; exit 1 }',
        '$tmp = Join-Path ([System.IO.Path]::GetTempPath()) "tabgrid-join-$PID.mjs"',
        'try {',
        `  Invoke-RestMethod "${origin}/join.mjs" -OutFile $tmp`,
        `  & node $tmp --url "${origin}" @args`,
        '} finally {',
        '  Remove-Item -Force -ErrorAction SilentlyContinue $tmp',
        '}',
        ''
      ].join('\n');
      sendText(res, 200, 'text/plain; charset=utf-8', script);
      return;
    }

    // ------------------------------------------------------------------
    // SolidJS UI Static Hosting + SPA Fallback
    // ------------------------------------------------------------------
    if (uiDistDir) {
      if (method !== 'GET' && method !== 'HEAD') {
        throw new HttpError(405, 'Method Not Allowed');
      }
      const relPath = pathname === '/' ? 'index.html' : pathname;
      const outcome = await serveStaticFile(req, res, uiDistDir, relPath);
      if (outcome === 'served') {
        return;
      }
      if (outcome === 'forbidden') {
        throw new HttpError(403, 'Forbidden');
      }
      if (outcome === 'bad_request') {
        throw new HttpError(400, 'Bad Request');
      }
      // SPA fallback for client-side routes without a file extension.
      const fallback = await serveStaticFile(req, res, uiDistDir, 'index.html', {
        cacheControl: 'no-cache'
      });
      if (fallback === 'served') {
        return;
      }
    }

    throw new HttpError(404, 'Not Found');
  };

  const server = http.createServer((req, res) => {
    void handleRequest(req, res).catch((err: unknown) => {
      if (res.headersSent) {
        if (!res.writableEnded && !res.destroyed) {
          res.destroy();
        }
        return;
      }
      if (err instanceof HttpError) {
        sendJson(res, err.statusCode, { error: err.message });
        return;
      }
      if (isNotFoundError(err)) {
        sendJson(res, 404, { error: (err as Error).message });
        return;
      }
      if (isConflictError(err)) {
        sendJson(res, 409, { error: (err as Error).message });
        return;
      }
      const message = err instanceof Error ? err.message : 'Internal Server Error';
      sendJson(res, 500, { error: message });
    });
  });

  const runReaper = (): void => {
    try {
      const reaped = store.reapExpired();
      const now = Date.now();
      const affectedJobs = new Set<string>();
      for (const taskId of reaped.expiredTasks) {
        const task = store.getTask(taskId);
        if (!task) {
          continue;
        }
        affectedJobs.add(task.jobId);
        if (task.status === 'pending') {
          emit({
            type: 'task.requeued',
            timestamp: now,
            data: {
              taskId: task.id,
              jobId: task.jobId,
              reason: 'lease_expired'
            }
          });
        } else if (task.status === 'failed') {
          emit({
            type: 'task.failed',
            timestamp: now,
            data: {
              taskId: task.id,
              jobId: task.jobId,
              workerId: task.workerId,
              error: task.error ?? 'Lease expired',
              requeued: false
            }
          });
        }
      }
      for (const workerId of reaped.offlineWorkers) {
        emit({
          type: 'worker.offline',
          timestamp: now,
          data: { workerId }
        });
      }
      for (const jobId of affectedJobs) {
        const job = store.getJob(jobId);
        if (job) {
          emit({ type: 'job.updated', timestamp: now, data: job });
        }
      }
    } catch {
      // Keep the reaper loop resilient across transient errors.
    }
  };

  return {
    server,
    broker,
    get url(): string {
      return currentUrl;
    },
    start(port = 8765, host = '127.0.0.1'): Promise<string> {
      return new Promise((resolve, reject) => {
        const onError = (err: Error): void => {
          reject(err);
        };
        server.once('error', onError);
        server.listen(port, host, () => {
          server.removeListener('error', onError);
          const addr = server.address() as AddressInfo | string | null;
          if (addr && typeof addr === 'object') {
            const displayHost = addr.address === '0.0.0.0' || addr.address === '::'
              ? '127.0.0.1'
              : addr.address;
            currentUrl = `http://${displayHost}:${addr.port}`;
          } else {
            currentUrl = `http://${host}:${port}`;
          }
          if (reaperIntervalMs > 0) {
            reaperTimer = setInterval(runReaper, reaperIntervalMs);
            reaperTimer.unref();
          }
          resolve(currentUrl);
        });
      });
    },
    stop(): Promise<void> {
      if (reaperTimer) {
        clearInterval(reaperTimer);
        reaperTimer = undefined;
      }
      broker.close();
      return new Promise((resolve, reject) => {
        if (!server.listening) {
          resolve();
          return;
        }
        server.close((err) => {
          if (err) {
            reject(err);
          } else {
            resolve();
          }
        });
        if (typeof server.closeAllConnections === 'function') {
          server.closeAllConnections();
        }
      });
    }
  };
}
