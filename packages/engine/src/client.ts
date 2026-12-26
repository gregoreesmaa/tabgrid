import type {
  ClusterSnapshot,
  DeviceCapabilities,
  GridEvent,
  JobRecord,
  JobSpec,
  LeaseGrant,
  TaskFailureSubmission,
  TaskRecord,
  TaskResultSubmission,
  WorkerRecord
} from '@tabgrid/protocol';

export interface GridClientOptions {
  fetchImpl?: typeof fetch;
  eventSourceImpl?: typeof EventSource;
  sseReconnectBaseMs?: number;
  sseReconnectMaxMs?: number;
}

export interface HeartbeatBody {
  capabilities?: DeviceCapabilities;
  leaseToken?: string;
  progress?: number;
  progressMessage?: string;
}

export interface HeartbeatResponse {
  worker: WorkerRecord;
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

export interface JobResultsResponse {
  jobId: string;
  status: string;
  results: unknown[];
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

const SSE_EVENT_TYPES = [
  'snapshot',
  'worker.registered',
  'worker.updated',
  'worker.offline',
  'job.created',
  'job.updated',
  'task.leased',
  'task.progress',
  'task.completed',
  'task.failed',
  'task.requeued',
  'task.cancelled',
  'task.queued',
  'heartbeat'
] as const;

const DEFAULT_SSE_RECONNECT_BASE_MS = 500;
const DEFAULT_SSE_RECONNECT_MAX_MS = 10_000;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function normalizeBaseUrl(baseUrl: string): string {
  return baseUrl.trim().replace(/\/+$/, '');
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
  private readonly leaseTaskIds = new Map<string, string>();

  constructor(baseUrl: string, opts: GridClientOptions = {}) {
    this.baseUrl = normalizeBaseUrl(baseUrl);
    this.fetchImpl = opts.fetchImpl;
    this.eventSourceImpl = opts.eventSourceImpl;
    this.sseReconnectBaseMs = opts.sseReconnectBaseMs ?? DEFAULT_SSE_RECONNECT_BASE_MS;
    this.sseReconnectMaxMs = opts.sseReconnectMaxMs ?? DEFAULT_SSE_RECONNECT_MAX_MS;
  }

  getBaseUrl(): string {
    return this.baseUrl;
  }

  getOfflineUrl(workerId: string): string {
    return `${this.baseUrl}/api/workers/${encodeURIComponent(workerId)}/offline`;
  }

  async register(input: RegisterWorkerInput): Promise<WorkerRecord> {
    return this.requestJson<WorkerRecord>('POST', '/api/workers/register', input);
  }

  async heartbeat(workerId: string, body: HeartbeatBody = {}): Promise<HeartbeatResponse> {
    const wireBody: Record<string, unknown> = {};
    if (body.capabilities !== undefined) {
      wireBody.capabilities = body.capabilities;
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
    }

    const raw = await this.requestJson<unknown>(
      'POST',
      `/api/workers/${encodeURIComponent(workerId)}/heartbeat`,
      wireBody
    );

    if (isRecord(raw) && 'worker' in raw) {
      const res: HeartbeatResponse = {
        worker: raw.worker as WorkerRecord
      };
      if (typeof raw.leaseExpiresAt === 'number') {
        res.leaseExpiresAt = raw.leaseExpiresAt;
      }
      return res;
    }

    return { worker: raw as WorkerRecord };
  }

  async setOffline(workerId: string): Promise<void> {
    await this.requestJson<void>(
      'POST',
      `/api/workers/${encodeURIComponent(workerId)}/offline`,
      {}
    );
  }

  async claimTask(workerId: string): Promise<LeaseGrant | null> {
    const res = await this.rawFetch(
      'POST',
      `/api/workers/${encodeURIComponent(workerId)}/claim`,
      {}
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
  }

  async completeTask(sub: TaskResultSubmission, taskId?: string): Promise<TaskRecord> {
    const resolvedTaskId = taskId ?? this.leaseTaskIds.get(sub.leaseToken);
    const path = resolvedTaskId
      ? `/api/tasks/${encodeURIComponent(resolvedTaskId)}/complete`
      : '/api/tasks/complete';
    const raw = await this.requestJson<unknown>('POST', path, sub);
    this.leaseTaskIds.delete(sub.leaseToken);
    return (isRecord(raw) && 'task' in raw ? raw.task : raw) as TaskRecord;
  }

  async failTask(sub: TaskFailureSubmission, taskId?: string): Promise<TaskRecord> {
    const resolvedTaskId = taskId ?? this.leaseTaskIds.get(sub.leaseToken);
    const path = resolvedTaskId
      ? `/api/tasks/${encodeURIComponent(resolvedTaskId)}/fail`
      : '/api/tasks/fail';
    const raw = await this.requestJson<unknown>('POST', path, sub);
    this.leaseTaskIds.delete(sub.leaseToken);
    return (isRecord(raw) && 'task' in raw ? raw.task : raw) as TaskRecord;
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
      const delay = Math.min(
        this.sseReconnectBaseMs * 2 ** reconnectAttempt,
        this.sseReconnectMaxMs
      );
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
        source = new EventSourceCtor(`${this.baseUrl}/api/events`);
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

  private async requestJson<T>(method: string, path: string, body?: unknown): Promise<T> {
    const res = await this.rawFetch(method, path, body);

    if (res.status === 204) {
      return undefined as T;
    }

    const text = await res.text();
    const parsed = this.tryParseBody(text);

    if (!res.ok) {
      throw new GridClientError(extractErrorMessage(res.status, parsed), res.status, parsed);
    }

    return parsed as T;
  }

  private async rawFetch(method: string, path: string, body?: unknown): Promise<Response> {
    const fetchFn = this.fetchImpl ?? globalThis.fetch;
    if (typeof fetchFn !== 'function') {
      throw new Error('No fetch implementation available for GridClient');
    }

    const init: RequestInit = {
      method
    };

    if (body !== undefined) {
      init.headers = { 'Content-Type': 'application/json' };
      init.body = JSON.stringify(body);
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
