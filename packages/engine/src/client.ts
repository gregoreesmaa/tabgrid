import type {
  ClusterSnapshot,
  DeviceCapabilities,
  GridEvent,
  JobRecord,
  JobResultsResponse,
  JobSpec,
  LeaseGrant,
  RunnerPerformanceTelemetry,
  TaskCheckpoint,
  TaskCheckpointSubmission,
  TaskFailureSubmission,
  TaskGoalTelemetry,
  TaskRecord,
  TaskResultSubmission,
  TelemetryPullResponse,
  WorkerRecord,
  WorkerReloadRequest,
  WorkerReloadResponse
} from '@tabgrid/protocol';

export type { JobResultsResponse };

export interface GridClientOptions {
  fetchImpl?: typeof fetch;
  eventSourceImpl?: typeof EventSource;
  sseReconnectBaseMs?: number;
  sseReconnectMaxMs?: number;
  authToken?: string;
}

export interface HeartbeatBody {
  capabilities?: DeviceCapabilities;
  leaseToken?: string;
  progress?: number;
  progressMessage?: string;
  telemetry?: RunnerPerformanceTelemetry;
  goal?: TaskGoalTelemetry;
  cachedAssetHashes?: string[];
}

export interface HeartbeatResponse {
  worker: WorkerRecord;
  leaseExpiresAt?: number;
  rttMs: number;
}

export interface ClaimTaskOptions {
  allowConcurrent?: boolean;
  preferredTaskId?: string;
  allowGpu?: boolean;
  timeoutMs?: number;
}

export interface HealthPingResponse {
  ok: boolean;
  rttMs: number;
}

export interface SaveCheckpointResponse {
  task: TaskRecord;
  checkpoint: TaskCheckpoint;
  leaseExpiresAt?: number;
}

export interface RegisterWorkerInput {
  id?: string;
  name?: string;
  capabilities: DeviceCapabilities;
}

export interface CreateJobResponse {
  job: JobRecord;
  tasks: TaskRecord[];
}

export class GridClientError extends Error {
  readonly status: number;
  readonly body?: unknown;

  constructor(message: string, status: number, body?: unknown) {
    super(message);
    this.name = 'GridClientError';
    this.status = status;
    this.body = body;
  }
}

export const SSE_EVENT_TYPES = [
  'snapshot',
  'worker.registered',
  'worker.updated',
  'worker.offline',
  'worker.telemetry',
  'worker.telemetry_pull_req',
  'worker.reload',
  'job.created',
  'job.updated',
  'task.leased',
  'task.progress',
  'task.checkpointed',
  'task.completed',
  'task.failed',
  'task.requeued',
  'task.cancelled',
  'heartbeat'
] as const;

const DEFAULT_SSE_RECONNECT_BASE_MS = 500;
const DEFAULT_SSE_RECONNECT_MAX_MS = 10_000;
const DEFAULT_HEALTH_TIMEOUT_MS = 5_000;
const DEFAULT_CLAIM_TIMEOUT_MS = 15_000;
const DEFAULT_HEARTBEAT_TIMEOUT_MS = 15_000;
const DEFAULT_REGISTER_TIMEOUT_MS = 30_000;
const DEFAULT_OFFLINE_TIMEOUT_MS = 5_000;

function createTimeoutAbort(timeoutMs: number): {
  signal: AbortSignal | undefined;
  cleanup: () => void;
} {
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    return { signal: undefined, cleanup: () => {} };
  }
  if (typeof AbortController === 'function') {
    const controller = new AbortController();
    const timer = setTimeout(() => {
      try {
        controller.abort(new Error(`Coordinator request timed out after ${timeoutMs}ms`));
      } catch {
        controller.abort();
      }
    }, timeoutMs);
    if (typeof (timer as { unref?: () => void }).unref === 'function') {
      (timer as { unref: () => void }).unref();
    }
    return {
      signal: controller.signal,
      cleanup: () => clearTimeout(timer)
    };
  }
  if (typeof AbortSignal !== 'undefined' && typeof AbortSignal.timeout === 'function') {
    return { signal: AbortSignal.timeout(timeoutMs), cleanup: () => {} };
  }
  return { signal: undefined, cleanup: () => {} };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function normalizeBaseUrl(baseUrl: string): string {
  return baseUrl.trim().replace(/\/+$/, '');
}

function normalizeAuthToken(token: string | undefined): string | undefined {
  if (typeof token !== 'string') {
    return undefined;
  }
  const trimmed = token.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function extractErrorMessage(status: number, body: unknown): string {
  if (typeof body === 'object' && body !== null) {
    const record = body as Record<string, unknown>;
    if (typeof record.error === 'string' && record.error.trim().length > 0) {
      return record.error;
    }
    if (typeof record.message === 'string' && record.message.trim().length > 0) {
      return record.message;
    }
  }
  if (typeof body === 'string' && body.trim().length > 0) {
    return body;
  }
  return `Coordinator request failed with HTTP ${status}`;
}

function parseEventPayload(raw: string, fallbackType?: string): GridEvent | null {
  try {
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed === 'object' && parsed !== null) {
      const record = parsed as Record<string, unknown>;
      if (typeof record.type === 'string') {
        return record as unknown as GridEvent;
      }
      if (fallbackType) {
        return {
          type: fallbackType,
          timestamp: typeof record.timestamp === 'number' ? record.timestamp : Date.now(),
          data: parsed
        } as unknown as GridEvent;
      }
    }
    return null;
  } catch {
    return null;
  }
}

/**
 * HTTP and SSE client for the TabGrid coordinator server.
 */
export class GridClient {
  private readonly baseUrl: string;
  private readonly fetchImpl?: typeof fetch;
  private readonly eventSourceImpl?: typeof EventSource;
  private readonly sseReconnectBaseMs: number;
  private readonly sseReconnectMaxMs: number;
  private authToken?: string;
  private readonly leaseTaskIds = new Map<string, string>();

  constructor(baseUrl: string, opts: GridClientOptions = {}) {
    this.baseUrl = normalizeBaseUrl(baseUrl);
    this.fetchImpl = opts.fetchImpl;
    this.eventSourceImpl = opts.eventSourceImpl;
    this.sseReconnectBaseMs = opts.sseReconnectBaseMs ?? DEFAULT_SSE_RECONNECT_BASE_MS;
    this.sseReconnectMaxMs = opts.sseReconnectMaxMs ?? DEFAULT_SSE_RECONNECT_MAX_MS;
    this.authToken = normalizeAuthToken(opts.authToken);
  }

  getBaseUrl(): string {
    return this.baseUrl;
  }

  getAuthToken(): string | undefined {
    return this.authToken;
  }

  setAuthToken(token: string | undefined): void {
    this.authToken = normalizeAuthToken(token);
  }

  getOfflineUrl(workerId: string): string {
    const base = `${this.baseUrl}/api/workers/${encodeURIComponent(workerId)}/offline`;
    if (this.authToken) {
      return `${base}?token=${encodeURIComponent(this.authToken)}`;
    }
    return base;
  }

  async pingHealth(timeoutMs = DEFAULT_HEALTH_TIMEOUT_MS): Promise<HealthPingResponse> {
    const t0 = Date.now();
    let signal: AbortSignal | undefined;
    let fallbackTimer: ReturnType<typeof setTimeout> | undefined;
    if (Number.isFinite(timeoutMs) && timeoutMs > 0) {
      if (typeof AbortSignal !== 'undefined' && typeof AbortSignal.timeout === 'function') {
        signal = AbortSignal.timeout(timeoutMs);
      } else if (typeof AbortController !== 'undefined') {
        const controller = new AbortController();
        fallbackTimer = setTimeout(() => controller.abort(), timeoutMs);
        signal = controller.signal;
      }
    }
    try {
      const res = await this.rawFetch('GET', '/api/health', undefined, signal);
      const rttMs = Math.max(0, Date.now() - t0);
      if (!res.ok) {
        await res.body?.cancel().catch(() => {});
        return { ok: false, rttMs };
      }
      const text = await res.text();
      const parsed = this.tryParseBody(text);
      if (isRecord(parsed) && typeof parsed.ok === 'boolean') {
        return { ok: parsed.ok, rttMs };
      }
      return { ok: true, rttMs };
    } catch {
      return { ok: false, rttMs: Math.max(0, Date.now() - t0) };
    } finally {
      if (fallbackTimer !== undefined) {
        clearTimeout(fallbackTimer);
      }
    }
  }

  async register(input: RegisterWorkerInput): Promise<WorkerRecord> {
    return this.requestJson<WorkerRecord>(
      'POST',
      '/api/workers/register',
      input,
      DEFAULT_REGISTER_TIMEOUT_MS
    );
  }

  async heartbeat(workerId: string, body: HeartbeatBody = {}): Promise<HeartbeatResponse> {
    const wireBody: Record<string, unknown> = {};
    if (body.capabilities !== undefined) {
      wireBody.capabilities = body.capabilities;
    }
    if (body.leaseToken !== undefined) {
      wireBody.leaseToken = body.leaseToken;
    }
    if (body.leaseToken !== undefined && body.progress !== undefined) {
      const progressUpdate: Record<string, unknown> = {
        workerId,
        leaseToken: body.leaseToken,
        progress: body.progress
      };
      if (body.progressMessage !== undefined) {
        progressUpdate.message = body.progressMessage;
      }
      wireBody.progress = progressUpdate;
    } else if (body.progressMessage !== undefined) {
      wireBody.progressMessage = body.progressMessage;
    }
    if (body.telemetry !== undefined) {
      wireBody.telemetry = body.telemetry;
    }
    if (body.goal !== undefined) {
      wireBody.goal = body.goal;
    }
    if (body.cachedAssetHashes !== undefined) {
      wireBody.cachedAssetHashes = body.cachedAssetHashes;
    }

    const t0 = Date.now();
    const raw = await this.requestJson<unknown>(
      'POST',
      `/api/workers/${encodeURIComponent(workerId)}/heartbeat`,
      wireBody,
      DEFAULT_HEARTBEAT_TIMEOUT_MS
    );
    const rttMs = Math.max(0, Date.now() - t0);

    if (isRecord(raw) && 'worker' in raw) {
      const res: HeartbeatResponse = {
        worker: raw.worker as WorkerRecord,
        rttMs
      };
      if (typeof raw.leaseExpiresAt === 'number') {
        res.leaseExpiresAt = raw.leaseExpiresAt;
      }
      return res;
    }

    return { worker: raw as WorkerRecord, rttMs };
  }

  async setOffline(workerId: string): Promise<void> {
    await this.requestJson<void>(
      'POST',
      `/api/workers/${encodeURIComponent(workerId)}/offline`,
      {},
      DEFAULT_OFFLINE_TIMEOUT_MS
    );
  }

  async claimTask(workerId: string, opts?: ClaimTaskOptions): Promise<LeaseGrant | null> {
    const wireBody: Record<string, unknown> = {};
    if (opts?.allowConcurrent !== undefined) {
      wireBody.allowConcurrent = opts.allowConcurrent;
    }
    if (opts?.preferredTaskId !== undefined) {
      wireBody.preferredTaskId = opts.preferredTaskId;
    }
    if (opts?.allowGpu !== undefined) {
      wireBody.allowGpu = opts.allowGpu;
    }

    const { signal, cleanup } = createTimeoutAbort(opts?.timeoutMs ?? DEFAULT_CLAIM_TIMEOUT_MS);
    try {
      const res = await this.rawFetch(
        'POST',
        `/api/workers/${encodeURIComponent(workerId)}/claim`,
        wireBody,
        signal
      );

      if (res.status === 204) {
        return null;
      }

      const text = await res.text();
      if (!res.ok) {
        const body = this.tryParseBody(text);
        throw new GridClientError(extractErrorMessage(res.status, body), res.status, body);
      }

      const trimmed = text.trim();
      if (trimmed.length === 0 || trimmed === 'null') {
        return null;
      }

      const parsed = JSON.parse(trimmed) as unknown;
      const lease = (
        isRecord(parsed) && 'lease' in parsed ? parsed.lease : parsed
      ) as LeaseGrant | null;

      if (!lease) {
        return null;
      }

      this.leaseTaskIds.set(lease.leaseToken, lease.task.id);
      return lease;
    } finally {
      cleanup();
    }
  }

  async saveCheckpoint(
    taskId: string,
    sub: TaskCheckpointSubmission
  ): Promise<SaveCheckpointResponse> {
    const raw = await this.requestJson<unknown>(
      'POST',
      `/api/tasks/${encodeURIComponent(taskId)}/checkpoint`,
      sub
    );

    if (isRecord(raw) && 'task' in raw && 'checkpoint' in raw) {
      const res: SaveCheckpointResponse = {
        task: raw.task as TaskRecord,
        checkpoint: raw.checkpoint as TaskCheckpoint
      };
      if (typeof raw.leaseExpiresAt === 'number') {
        res.leaseExpiresAt = raw.leaseExpiresAt;
      }
      return res;
    }

    throw new GridClientError(
      'Invalid checkpoint response from coordinator',
      502,
      raw
    );
  }

  releaseLeaseTracking(leaseToken: string): void {
    this.leaseTaskIds.delete(leaseToken);
  }

  async completeTask(sub: TaskResultSubmission, taskId?: string): Promise<TaskRecord> {
    const resolvedTaskId = taskId ?? this.leaseTaskIds.get(sub.leaseToken);
    if (!resolvedTaskId || resolvedTaskId.trim().length === 0) {
      throw new GridClientError(
        'Cannot complete task without taskId or tracked leaseToken',
        400
      );
    }
    const path = `/api/tasks/${encodeURIComponent(resolvedTaskId)}/complete`;
    const wireSub: TaskResultSubmission = {
      ...sub,
      result: sub.result === undefined ? null : sub.result
    };
    let shouldRelease = false;
    try {
      const raw = await this.requestJson<unknown>('POST', path, wireSub);
      shouldRelease = true;
      return (isRecord(raw) && 'task' in raw ? raw.task : raw) as TaskRecord;
    } catch (err) {
      if (err instanceof GridClientError && err.status >= 400 && err.status < 500) {
        shouldRelease = true;
      }
      throw err;
    } finally {
      if (shouldRelease) {
        this.leaseTaskIds.delete(sub.leaseToken);
      }
    }
  }

  async failTask(sub: TaskFailureSubmission, taskId?: string): Promise<TaskRecord> {
    const resolvedTaskId = taskId ?? this.leaseTaskIds.get(sub.leaseToken);
    if (!resolvedTaskId || resolvedTaskId.trim().length === 0) {
      throw new GridClientError(
        'Cannot fail task without taskId or tracked leaseToken',
        400
      );
    }
    const path = `/api/tasks/${encodeURIComponent(resolvedTaskId)}/fail`;
    let shouldRelease = false;
    try {
      const raw = await this.requestJson<unknown>('POST', path, sub);
      shouldRelease = true;
      return (isRecord(raw) && 'task' in raw ? raw.task : raw) as TaskRecord;
    } catch (err) {
      if (err instanceof GridClientError && err.status >= 400 && err.status < 500) {
        shouldRelease = true;
      }
      throw err;
    } finally {
      if (shouldRelease) {
        this.leaseTaskIds.delete(sub.leaseToken);
      }
    }
  }

  async getSnapshot(): Promise<ClusterSnapshot> {
    return this.requestJson<ClusterSnapshot>('GET', '/api/snapshot');
  }

  async createJob(spec: JobSpec): Promise<CreateJobResponse> {
    return this.requestJson<CreateJobResponse>('POST', '/api/jobs', spec);
  }

  async cancelJob(jobId: string): Promise<JobRecord> {
    const raw = await this.requestJson<unknown>(
      'POST',
      `/api/jobs/${encodeURIComponent(jobId)}/cancel`,
      {}
    );
    return (isRecord(raw) && 'job' in raw ? raw.job : raw) as JobRecord;
  }

  async getJobResults(jobId: string): Promise<JobResultsResponse> {
    return this.requestJson<JobResultsResponse>(
      'GET',
      `/api/jobs/${encodeURIComponent(jobId)}/results`
    );
  }

  async triggerReload(req: WorkerReloadRequest = {}): Promise<WorkerReloadResponse> {
    return this.requestJson<WorkerReloadResponse>('POST', '/api/workers/reload', req);
  }

  async submitLiveTelemetry(
    workerId: string,
    payload: TelemetryPullResponse
  ): Promise<void> {
    await this.requestJson<void>(
      'POST',
      `/api/workers/${encodeURIComponent(workerId)}/telemetry/live`,
      payload
    );
  }

  subscribeEvents(
    onEvent: (ev: GridEvent) => void,
    onStatus?: (connected: boolean) => void
  ): () => void {
    const EventSourceCtor =
      this.eventSourceImpl ??
      (typeof globalThis.EventSource === 'function' ? globalThis.EventSource : undefined);

    if (!EventSourceCtor) {
      onStatus?.(false);
      return () => {};
    }

    let closedByCaller = false;
    let currentSource: EventSource | null = null;
    let reconnectTimer: ReturnType<typeof setTimeout> | undefined;
    let reconnectAttempt = 0;
    let hasNotifiedStatus = false;
    let isConnected = false;

    const notifyStatus = (connected: boolean): void => {
      if (!hasNotifiedStatus || isConnected !== connected) {
        hasNotifiedStatus = true;
        isConnected = connected;
        onStatus?.(connected);
      }
    };

    const clearReconnectTimer = (): void => {
      if (reconnectTimer !== undefined) {
        clearTimeout(reconnectTimer);
        reconnectTimer = undefined;
      }
    };

    const detachSource = (source: EventSource): void => {
      source.onopen = null;
      source.onmessage = null;
      source.onerror = null;
      try {
        source.close();
      } catch {
        // Ignore close errors during teardown or reconnect.
      }
    };

    const scheduleReconnect = (): void => {
      if (closedByCaller || reconnectTimer !== undefined) {
        return;
      }
      const baseDelay = Math.min(
        this.sseReconnectBaseMs * 2 ** reconnectAttempt,
        this.sseReconnectMaxMs
      );
      const delay = baseDelay * (0.5 + Math.random() * 0.5);
      reconnectAttempt += 1;
      reconnectTimer = setTimeout(() => {
        reconnectTimer = undefined;
        connect();
      }, delay);
    };

    const handleRawMessage = (rawData: unknown, fallbackType?: string): void => {
      if (closedByCaller || typeof rawData !== 'string') {
        return;
      }
      const event = parseEventPayload(rawData, fallbackType);
      if (event) {
        onEvent(event);
      }
    };

    const connect = (): void => {
      if (closedByCaller) {
        return;
      }

      if (currentSource) {
        detachSource(currentSource);
        currentSource = null;
      }

      let source: EventSource;
      try {
        const eventsUrl = this.authToken
          ? `${this.baseUrl}/api/events?token=${encodeURIComponent(this.authToken)}`
          : `${this.baseUrl}/api/events`;
        source = new EventSourceCtor(eventsUrl);
      } catch {
        notifyStatus(false);
        scheduleReconnect();
        return;
      }

      currentSource = source;

      source.onopen = () => {
        if (closedByCaller || currentSource !== source) {
          return;
        }
        reconnectAttempt = 0;
        notifyStatus(true);
      };

      source.onmessage = (msg: MessageEvent) => {
        if (closedByCaller || currentSource !== source) {
          return;
        }
        handleRawMessage(msg.data);
      };

      if (typeof source.addEventListener === 'function') {
        for (const eventName of SSE_EVENT_TYPES) {
          source.addEventListener(eventName, (ev: Event) => {
            if (closedByCaller || currentSource !== source) {
              return;
            }
            handleRawMessage((ev as MessageEvent).data, eventName);
          });
        }
      }

      source.onerror = () => {
        if (closedByCaller || currentSource !== source) {
          return;
        }
        notifyStatus(false);

        const closedState =
          typeof EventSourceCtor.CLOSED === 'number' ? EventSourceCtor.CLOSED : 2;
        if (source.readyState === closedState || source.readyState === undefined) {
          detachSource(source);
          currentSource = null;
          scheduleReconnect();
        }
      };
    };

    connect();

    return () => {
      closedByCaller = true;
      clearReconnectTimer();
      if (currentSource) {
        detachSource(currentSource);
        currentSource = null;
      }
    };
  }

  private async requestJson<T>(
    method: string,
    path: string,
    body?: unknown,
    timeoutMs?: number
  ): Promise<T> {
    const { signal, cleanup } =
      timeoutMs !== undefined ? createTimeoutAbort(timeoutMs) : { signal: undefined, cleanup: () => {} };
    try {
      const res = await this.rawFetch(method, path, body, signal);

      if (res.status === 204) {
        return undefined as T;
      }

      const text = await res.text();
      const parsed = this.tryParseBody(text);

      if (!res.ok) {
        throw new GridClientError(extractErrorMessage(res.status, parsed), res.status, parsed);
      }

      return parsed as T;
    } finally {
      cleanup();
    }
  }

  private async rawFetch(
    method: string,
    path: string,
    body?: unknown,
    signal?: AbortSignal
  ): Promise<Response> {
    const fetchFn = this.fetchImpl ?? globalThis.fetch;
    if (typeof fetchFn !== 'function') {
      throw new Error('No fetch implementation available for GridClient');
    }

    const init: RequestInit = {
      method
    };

    const headers: Record<string, string> = {};
    if (body !== undefined) {
      headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(body);
    }
    if (this.authToken) {
      headers['Authorization'] = `Bearer ${this.authToken}`;
    }
    if (Object.keys(headers).length > 0) {
      init.headers = headers;
    }

    if (signal !== undefined) {
      init.signal = signal;
    }

    return fetchFn.call(globalThis, `${this.baseUrl}${path}`, init);
  }

  private tryParseBody(text: string): unknown {
    const trimmed = text.trim();
    if (trimmed.length === 0) {
      return undefined;
    }
    try {
      return JSON.parse(trimmed);
    } catch {
      return trimmed;
    }
  }
}
