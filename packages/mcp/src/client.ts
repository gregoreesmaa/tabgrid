export interface TabGridHttpClientOptions {
  baseUrl?: string;
  token?: string;
  cfAccessClientId?: string;
  cfAccessClientSecret?: string;
  fetchFn?: typeof fetch;
  env?: NodeJS.ProcessEnv;
}

export interface WorkerCapabilitiesSummary {
  webgpu?: boolean;
  shaderF16?: boolean;
  maxBufferSize?: number;
  wasmSimd?: boolean;
  cores?: number;
  memoryGb?: number;
  opfs?: boolean;
  wakeLock?: boolean;
  platform?: string;
  gpuVendor?: string;
  gpuRenderer?: string;
  npu?: boolean;
  npuBackend?: string;
  diskQuotaBytes?: number;
  diskAvailableBytes?: number;
  cpuGflops?: number;
  gpuGflops?: number;
  nativeGpuBackends?: string[];
  mlFrameworks?: string[];
  unifiedMemoryMb?: number;
  commandExec?: boolean;
  workerVersion?: string;
  maxAssetBytes?: number;
  tags?: string[];
  [key: string]: unknown;
}

export interface WorkerTelemetrySummary {
  sampledAt?: number;
  cpuLoadPct?: number;
  heapUsedMb?: number;
  heapTotalMb?: number;
  rssMb?: number;
  activeLanes?: number;
  maxLanes?: number;
  tasksPerMin?: number;
  avgTaskMs?: number;
  p95TaskMs?: number;
  networkRttMs?: number;
  connectionState?: string;
  [key: string]: unknown;
}

export interface WorkerRecordSummary {
  id: string;
  name?: string;
  status: string;
  capabilities: WorkerCapabilitiesSummary;
  activeTaskId?: string;
  completedTasks?: number;
  failedTasks?: number;
  lastHeartbeatAt?: number;
  connectedAt?: number;
  telemetry?: WorkerTelemetrySummary;
  goal?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface JobSpecInput {
  id?: string;
  name: string;
  owner?: string;
  description?: string;
  metadata?: Record<string, unknown>;
  defaultRequirements?: Record<string, unknown>;
  defaultScheduling?: Record<string, unknown>;
  defaultAssets?: Array<Record<string, unknown>>;
  defaultVariants?: Array<Record<string, unknown>>;
  priority?: number;
  dependsOn?: string[];
  tasks: Array<Record<string, unknown>>;
}

export interface JobResultRow {
  taskId: string;
  key: string;
  status: string;
  executor: string;
  workerId?: string;
  durationMs?: number;
  result?: unknown;
  error?: string;
  finishedAt?: number;
}

export interface JobResultsResponse {
  jobId: string;
  status: string;
  results: JobResultRow[];
}

export interface DrainWorkerInput {
  whenIdle?: boolean;
  reload?: boolean;
  mode?: 'soft' | 'hard';
  reason?: string;
}

export interface ReloadWorkersInput {
  workerId?: string;
  whenIdle?: boolean;
  hard?: boolean;
  mode?: 'soft' | 'hard';
  reason?: string;
}

export class TabGridHttpError extends Error {
  readonly status: number;
  readonly statusText: string;
  readonly body: unknown;
  readonly url: string;

  constructor(
    status: number,
    statusText: string,
    message: string,
    url: string,
    body?: unknown
  ) {
    super(message);
    this.name = 'TabGridHttpError';
    this.status = status;
    this.statusText = statusText;
    this.url = url;
    this.body = body;
  }
}

function trimNonEmpty(value: string | undefined): string | undefined {
  if (typeof value !== 'string') {
    return undefined;
  }
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

/**
 * Thin HTTP client for the TabGrid Coordinator REST API.
 */
export class TabGridHttpClient {
  readonly baseUrl: string;
  private readonly token: string | undefined;
  private readonly cfAccessClientId: string | undefined;
  private readonly cfAccessClientSecret: string | undefined;
  private readonly fetchFn: typeof fetch;

  constructor(options: TabGridHttpClientOptions = {}) {
    const env = options.env ?? process.env;
    const rawBaseUrl =
      trimNonEmpty(options.baseUrl) ??
      trimNonEmpty(env.TABGRID_URL) ??
      'http://127.0.0.1:8765';
    this.baseUrl = rawBaseUrl.replace(/\/+$/, '');
    this.token =
      trimNonEmpty(options.token) ??
      trimNonEmpty(env.TABGRID_TOKEN) ??
      trimNonEmpty(env.TABGRID_AUTH_TOKEN);
    this.cfAccessClientId =
      trimNonEmpty(options.cfAccessClientId) ??
      trimNonEmpty(env.TABGRID_CF_ACCESS_CLIENT_ID) ??
      trimNonEmpty(env.CF_ACCESS_CLIENT_ID);
    this.cfAccessClientSecret =
      trimNonEmpty(options.cfAccessClientSecret) ??
      trimNonEmpty(env.TABGRID_CF_ACCESS_CLIENT_SECRET) ??
      trimNonEmpty(env.CF_ACCESS_CLIENT_SECRET);
    this.fetchFn = options.fetchFn ?? globalThis.fetch;
  }

  async request<T>(
    method: 'GET' | 'POST' | 'DELETE',
    path: string,
    body?: unknown
  ): Promise<T> {
    const url = `${this.baseUrl}${path.startsWith('/') ? path : `/${path}`}`;
    const headers = new Headers();
    headers.set('Accept', 'application/json');

    if (this.token) {
      headers.set('Authorization', `Bearer ${this.token}`);
    }
    if (this.cfAccessClientId) {
      headers.set('CF-Access-Client-Id', this.cfAccessClientId);
    }
    if (this.cfAccessClientSecret) {
      headers.set('CF-Access-Client-Secret', this.cfAccessClientSecret);
    }

    const init: RequestInit = { method, headers };
    if (body !== undefined) {
      headers.set('Content-Type', 'application/json');
      init.body = JSON.stringify(body);
    } else if (method === 'POST') {
      headers.set('Content-Type', 'application/json');
      init.body = '{}';
    }

    let response: Response;
    let rawText: string;
    try {
      response = await this.fetchFn(url, init);
      rawText = await response.text();
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      throw new Error(`TabGrid request ${method} ${url} failed: ${detail}`, {
        cause: err
      });
    }

    let parsed: unknown = undefined;
    let jsonParseFailed = false;
    if (rawText.trim().length > 0) {
      try {
        parsed = JSON.parse(rawText);
      } catch {
        parsed = rawText;
        jsonParseFailed = true;
      }
    }

    if (!response.ok) {
      const apiError =
        typeof parsed === 'object' &&
        parsed !== null &&
        'error' in parsed &&
        typeof (parsed as { error: unknown }).error === 'string'
          ? (parsed as { error: string }).error
          : undefined;
      const message = apiError
        ? `HTTP ${response.status} ${response.statusText}: ${apiError}`
        : `HTTP ${response.status} ${response.statusText}`;
      throw new TabGridHttpError(
        response.status,
        response.statusText,
        message,
        url,
        parsed
      );
    }

    if (jsonParseFailed) {
      const snippet = rawText.trim().slice(0, 200);
      throw new TabGridHttpError(
        response.status,
        response.statusText,
        `Expected JSON response from ${url}, received non-JSON body (HTTP ${response.status}): ${snippet}`,
        url,
        rawText
      );
    }

    return parsed as T;
  }

  async listWorkers(): Promise<{ workers: WorkerRecordSummary[] }> {
    return this.request<{ workers: WorkerRecordSummary[] }>('GET', '/api/workers');
  }

  async submitJob(spec: JobSpecInput): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>('POST', '/api/jobs', spec);
  }

  async planJob(spec: JobSpecInput): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>('POST', '/api/scheduler/plan', {
      job: spec
    });
  }

  async getJobStatus(jobId: string): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>(
      'GET',
      `/api/jobs/${encodeURIComponent(jobId)}`
    );
  }

  async getJobResults(jobId: string): Promise<JobResultsResponse> {
    return this.request<JobResultsResponse>(
      'GET',
      `/api/jobs/${encodeURIComponent(jobId)}/results`
    );
  }

  async getWorkerLiveTelemetry(
    workerId: string,
    options?: { taskId?: string; timeoutMs?: number }
  ): Promise<Record<string, unknown>> {
    const params = new URLSearchParams();
    if (options?.taskId) {
      params.set('taskId', options.taskId);
    }
    if (options?.timeoutMs !== undefined) {
      params.set('timeoutMs', String(options.timeoutMs));
    }
    const query = params.toString();
    return this.request<Record<string, unknown>>(
      'GET',
      `/api/workers/${encodeURIComponent(workerId)}/telemetry/live${query ? `?${query}` : ''}`
    );
  }

  async getWorkerTelemetry(
    workerId: string,
    options?: { since?: number; limit?: number }
  ): Promise<Record<string, unknown>> {
    const params = new URLSearchParams();
    if (options?.since !== undefined) {
      params.set('since', String(options.since));
    }
    if (options?.limit !== undefined) {
      params.set('limit', String(options.limit));
    }
    const query = params.toString();
    return this.request<Record<string, unknown>>(
      'GET',
      `/api/workers/${encodeURIComponent(workerId)}/telemetry${query ? `?${query}` : ''}`
    );
  }

  async cancelTask(taskId: string): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>(
      'POST',
      `/api/tasks/${encodeURIComponent(taskId)}/cancel`
    );
  }

  async drainWorker(
    workerId: string,
    options: DrainWorkerInput = {}
  ): Promise<Record<string, unknown>> {
    const payload: Record<string, unknown> = {};
    if (options.whenIdle !== undefined) {
      payload.whenIdle = options.whenIdle;
    }
    if (options.reload !== undefined) {
      payload.reload = options.reload;
    }
    if (options.mode !== undefined) {
      payload.mode = options.mode;
    }
    if (options.reason !== undefined && options.reason.trim().length > 0) {
      payload.reason = options.reason.trim();
    }
    return this.request<Record<string, unknown>>(
      'POST',
      `/api/workers/${encodeURIComponent(workerId)}/drain`,
      payload
    );
  }

  async reloadWorkers(options: ReloadWorkersInput = {}): Promise<Record<string, unknown>> {
    const payload: Record<string, unknown> = {};
    if (options.workerId !== undefined && options.workerId.trim().length > 0) {
      payload.workerId = options.workerId.trim();
    }
    if (options.whenIdle !== undefined) {
      payload.whenIdle = options.whenIdle;
    }
    if (options.mode !== undefined) {
      payload.mode = options.mode;
    } else if (options.hard !== undefined) {
      payload.mode = options.hard ? 'hard' : 'soft';
    }
    if (options.reason !== undefined && options.reason.trim().length > 0) {
      payload.reason = options.reason.trim();
    }
    return this.request<Record<string, unknown>>('POST', '/api/workers/reload', payload);
  }
}
