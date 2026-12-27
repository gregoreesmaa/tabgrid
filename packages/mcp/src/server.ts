import {
  TabGridHttpClient,
  TabGridHttpError,
  type JobSpecInput,
  type WorkerRecordSummary
} from './client.js';

export type JsonRpcId = string | number;

export interface JsonRpcRequest {
  jsonrpc: '2.0';
  id?: JsonRpcId;
  method: string;
  params?: Record<string, unknown>;
}

export interface JsonRpcErrorObject {
  code: number;
  message: string;
  data?: unknown;
}

export interface JsonRpcResponse {
  jsonrpc: '2.0';
  id: JsonRpcId | null;
  result?: unknown;
  error?: JsonRpcErrorObject;
}

export interface McpToolDefinition {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

export interface McpTextContent {
  type: 'text';
  text: string;
}

export interface McpToolCallResult {
  content: McpTextContent[];
  isError?: boolean;
}

export const MCP_PROTOCOL_VERSION = '2024-11-05';

const SUPPORTED_PROTOCOL_VERSIONS = new Set(['2024-11-05', '2025-03-26']);

export const JSON_RPC_ERROR = {
  PARSE_ERROR: -32700,
  INVALID_REQUEST: -32600,
  METHOD_NOT_FOUND: -32601,
  INVALID_PARAMS: -32602,
  INTERNAL_ERROR: -32603
} as const;

const WORKLOAD_PROFILE_VALUES = [
  'auto',
  'cpu-light',
  'cpu-heavy',
  'gpu-infer',
  'gpu-train',
  'onnx-web',
  'wasm-cpu',
  'python-ml'
] as const;

const VALID_WORKLOAD_PROFILES: ReadonlySet<string> = new Set(WORKLOAD_PROFILE_VALUES);

const JOB_SPEC_PROPERTIES: Record<string, Record<string, unknown>> = {
  id: { type: 'string', description: 'Optional explicit job ID.' },
  name: { type: 'string', description: 'Human-readable job name.' },
  owner: { type: 'string', description: 'Optional owner identifier.' },
  description: { type: 'string', description: 'Optional job description.' },
  priority: { type: 'number', description: 'Optional job priority.' },
  metadata: { type: 'object', description: 'Optional arbitrary metadata object.' },
  profile: {
    type: 'string',
    enum: [...WORKLOAD_PROFILE_VALUES],
    description:
      'Optional shorthand workload profile mapped to defaultScheduling.profile (e.g. "auto", "cpu-light", "cpu-heavy", "gpu-infer", "gpu-train", "onnx-web", "wasm-cpu", "python-ml").'
  },
  defaultRequirements: {
    type: 'object',
    description: 'Optional default TaskRequirements applied to tasks.'
  },
  defaultScheduling: {
    type: 'object',
    description: 'Optional default SchedulingHints applied to tasks.'
  },
  defaultAssets: {
    type: 'array',
    description: 'Optional default AssetRef entries.',
    items: { type: 'object' }
  },
  defaultVariants: {
    type: 'array',
    description:
      'Optional default TaskVariant entries applied to tasks without explicit variants.',
    items: { type: 'object' }
  },
  dependsOn: {
    type: 'array',
    description: 'Optional list of upstream job IDs that must complete before this job runs.',
    items: { type: 'string' }
  },
  tasks: {
    type: 'array',
    minItems: 1,
    description: 'Non-empty array of TaskSpec objects.',
    items: { type: 'object' }
  }
};

export const MCP_TOOLS: readonly McpToolDefinition[] = [
  {
    name: 'tabgrid_fleet_status',
    description:
      'List TabGrid workers (online, busy, draining, reconnecting, offline), capabilities, GPU TFLOPS/GFLOPS, and active/max lanes.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        includeOffline: {
          type: 'boolean',
          description: 'Include offline workers in the response (default: true).'
        },
        status: {
          type: 'string',
          enum: ['online', 'busy', 'draining', 'reconnecting', 'offline'],
          description: 'Optional worker status filter.'
        }
      }
    }
  },
  {
    name: 'tabgrid_submit_job',
    description: 'Submit a TabGrid JobSpec JSON payload to POST /api/jobs.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['name', 'tasks'],
      properties: {
        ...JOB_SPEC_PROPERTIES
      }
    }
  },
  {
    name: 'tabgrid_job_status',
    description:
      'Get current status, task states, progress, checkpoints, and errors for a TabGrid job.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['jobId'],
      properties: {
        jobId: { type: 'string', description: 'Target job ID.' }
      }
    }
  },
  {
    name: 'tabgrid_job_results',
    description:
      'Fetch completed, failed, or cancelled task results and stdout/stderr tails for a job.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['jobId'],
      properties: {
        jobId: { type: 'string', description: 'Target job ID.' },
        tailLines: {
          type: 'integer',
          minimum: 1,
          description: 'Optional max trailing lines to retain in stdoutTail/stderrTail.'
        }
      }
    }
  },
  {
    name: 'tabgrid_worker_telemetry',
    description:
      'Fetch on-demand live telemetry (or historical samples when live=false) for a TabGrid worker.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['workerId'],
      properties: {
        workerId: { type: 'string', description: 'Target worker ID.' },
        live: {
          type: 'boolean',
          description:
            'When true (default), pulls live telemetry via /api/workers/:id/telemetry/live; when false, reads stored history.'
        },
        taskId: {
          type: 'string',
          description: 'Optional task ID filter when pulling live telemetry.'
        },
        timeoutMs: {
          type: 'number',
          description: 'Optional timeout in milliseconds for live telemetry pull.'
        },
        since: {
          type: 'number',
          description: 'Optional epoch ms start timestamp when live=false.'
        },
        limit: {
          type: 'integer',
          minimum: 1,
          description: 'Optional max samples when live=false.'
        }
      }
    }
  },
  {
    name: 'tabgrid_cancel_task',
    description: 'Cancel a pending or leased task via POST /api/tasks/:id/cancel.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['taskId'],
      properties: {
        taskId: { type: 'string', description: 'Target task ID.' }
      }
    }
  },
  {
    name: 'tabgrid_drain_worker',
    description:
      'Set a worker to draining status (and optionally trigger reload) via POST /api/workers/:id/drain.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['workerId'],
      properties: {
        workerId: { type: 'string', description: 'Target worker ID.' },
        whenIdle: {
          type: 'boolean',
          description: 'Trigger reload once active tasks finish.'
        },
        reload: {
          type: 'boolean',
          description: 'Trigger a worker reload broadcast alongside draining.'
        },
        mode: {
          type: 'string',
          enum: ['soft', 'hard'],
          description: 'Reload mode if reload/whenIdle is requested.'
        },
        reason: {
          type: 'string',
          description: 'Optional reason recorded on the reload event.'
        }
      }
    }
  },
  {
    name: 'tabgrid_reload_workers',
    description:
      'Broadcast a worker reload event via POST /api/workers/reload with optional workerId, whenIdle, and hard options.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        workerId: {
          type: 'string',
          description: 'Optional specific worker ID; omit to reload all connected workers.'
        },
        whenIdle: {
          type: 'boolean',
          description: 'Wait until active tasks finish before reloading.'
        },
        hard: {
          type: 'boolean',
          description: 'Request a hard reload (maps to mode="hard").'
        },
        mode: {
          type: 'string',
          enum: ['soft', 'hard'],
          description: 'Explicit reload mode ("soft" or "hard").'
        },
        reason: {
          type: 'string',
          description: 'Optional reason for reload.'
        }
      }
    }
  },
  {
    name: 'tabgrid_plan_job',
    description:
      'Dry-run fleet makespan planner via POST /api/scheduler/plan. Accepts a job spec (or shorthand profile + tasks) and returns predicted makespan, FIFO baseline makespan, speedup ratio, per-worker assignments, and any unschedulable task keys.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        job: {
          type: 'object',
          description:
            'Optional full JobSpec object to plan (alternative to providing top-level tasks/profile/job fields).'
        },
        ...JOB_SPEC_PROPERTIES
      }
    }
  }
];

const VALID_WORKER_STATUSES: ReadonlySet<string> = new Set([
  'online',
  'busy',
  'draining',
  'reconnecting',
  'offline'
]);

function assertNoUnknownKeys(
  tool: McpToolDefinition,
  args: Record<string, unknown>
): void {
  const schema = tool.inputSchema;
  if (schema.additionalProperties !== false || !isPlainObject(schema.properties)) {
    return;
  }
  const allowed = new Set(Object.keys(schema.properties));
  const unknown = Object.keys(args).filter((k) => !allowed.has(k));
  if (unknown.length > 0) {
    throw new InvalidParamsError(
      `Unknown argument(s) for ${tool.name}: ${unknown.join(', ')}`
    );
  }
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function requireNonEmptyString(
  args: Record<string, unknown>,
  field: string
): string {
  const value = args[field];
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw new InvalidParamsError(`Field "${field}" must be a non-empty string`);
  }
  return value.trim();
}

function optionalString(
  args: Record<string, unknown>,
  field: string
): string | undefined {
  const value = args[field];
  if (value === undefined) {
    return undefined;
  }
  if (typeof value !== 'string') {
    throw new InvalidParamsError(`Field "${field}" must be a string`);
  }
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function optionalBoolean(
  args: Record<string, unknown>,
  field: string
): boolean | undefined {
  const value = args[field];
  if (value === undefined) {
    return undefined;
  }
  if (typeof value !== 'boolean') {
    throw new InvalidParamsError(`Field "${field}" must be a boolean`);
  }
  return value;
}

function optionalPositiveNumber(
  args: Record<string, unknown>,
  field: string
): number | undefined {
  const value = args[field];
  if (value === undefined) {
    return undefined;
  }
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    throw new InvalidParamsError(`Field "${field}" must be a positive number`);
  }
  return value;
}

function optionalNonNegativeNumber(
  args: Record<string, unknown>,
  field: string
): number | undefined {
  const value = args[field];
  if (value === undefined) {
    return undefined;
  }
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    throw new InvalidParamsError(`Field "${field}" must be a non-negative number`);
  }
  return value;
}

function sliceTail(text: string, tailLines: number): string {
  const lines = text.split(/\r?\n/);
  return lines.slice(-tailLines).join('\n');
}

function summarizeFleet(
  workers: WorkerRecordSummary[],
  filter: { includeOffline: boolean; status?: string }
): Record<string, unknown> {
  const countsByStatus: Record<string, number> = {
    online: 0,
    busy: 0,
    draining: 0,
    reconnecting: 0,
    offline: 0
  };

  for (const w of workers) {
    countsByStatus[w.status] = (countsByStatus[w.status] ?? 0) + 1;
  }

  const filtered = workers.filter((w) => {
    if (filter.status !== undefined) {
      return w.status === filter.status;
    }
    return filter.includeOffline ? true : w.status !== 'offline';
  });

  let totalCpuGflops = 0;
  let totalGpuGflops = 0;
  let activeLanes = 0;
  let maxLanes = 0;

  const formattedWorkers = filtered.map((w) => {
    const caps = isPlainObject(w.capabilities) ? w.capabilities : {};
    const tel = isPlainObject(w.telemetry) ? w.telemetry : undefined;
    const cpuGflops =
      typeof caps.cpuGflops === 'number' && Number.isFinite(caps.cpuGflops)
        ? caps.cpuGflops
        : undefined;
    const gpuGflops =
      typeof caps.gpuGflops === 'number' && Number.isFinite(caps.gpuGflops)
        ? caps.gpuGflops
        : undefined;
    const gpuTflops =
      gpuGflops !== undefined ? Math.round((gpuGflops / 1000) * 10000) / 10000 : undefined;
    const wActiveLanes =
      typeof tel?.activeLanes === 'number' && Number.isFinite(tel.activeLanes)
        ? tel.activeLanes
        : w.activeTaskId
          ? 1
          : 0;
    const wMaxLanes =
      typeof tel?.maxLanes === 'number' && Number.isFinite(tel.maxLanes)
        ? tel.maxLanes
        : undefined;

    if (w.status !== 'offline') {
      if (cpuGflops !== undefined) {
        totalCpuGflops += cpuGflops;
      }
      if (gpuGflops !== undefined) {
        totalGpuGflops += gpuGflops;
      }
      activeLanes += wActiveLanes;
      if (wMaxLanes !== undefined) {
        maxLanes += wMaxLanes;
      }
    }

    return {
      id: w.id,
      ...(w.name !== undefined ? { name: w.name } : {}),
      status: w.status,
      capabilities: caps,
      ...(gpuTflops !== undefined ? { gpuTflops } : {}),
      activeLanes: wActiveLanes,
      ...(wMaxLanes !== undefined ? { maxLanes: wMaxLanes } : {}),
      ...(w.activeTaskId !== undefined ? { activeTaskId: w.activeTaskId } : {}),
      ...(w.completedTasks !== undefined ? { completedTasks: w.completedTasks } : {}),
      ...(w.failedTasks !== undefined ? { failedTasks: w.failedTasks } : {}),
      ...(w.lastHeartbeatAt !== undefined ? { lastHeartbeatAt: w.lastHeartbeatAt } : {}),
      ...(tel !== undefined ? { telemetry: tel } : {}),
      ...(w.goal !== undefined ? { goal: w.goal } : {})
    };
  });

  const roundedCpu = Math.round(totalCpuGflops * 100) / 100;
  const roundedGpuGflops = Math.round(totalGpuGflops * 100) / 100;
  const roundedGpuTflops = Math.round((totalGpuGflops / 1000) * 10000) / 10000;

  return {
    totalWorkers: workers.length,
    returnedWorkers: formattedWorkers.length,
    countsByStatus,
    totalCpuGflops: roundedCpu,
    totalGpuGflops: roundedGpuGflops,
    totalGpuTflops: roundedGpuTflops,
    activeLanes,
    maxLanes,
    workers: formattedWorkers
  };
}

function validateWorkloadProfile(value: unknown, field: string): string {
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw new InvalidParamsError(`Field "${field}" must be a non-empty string`);
  }
  const trimmed = value.trim();
  if (!VALID_WORKLOAD_PROFILES.has(trimmed)) {
    throw new InvalidParamsError(
      `Field "${field}" must be one of: ${WORKLOAD_PROFILE_VALUES.join(', ')}`
    );
  }
  return trimmed;
}

function buildJobSpec(
  raw: Record<string, unknown>,
  options: { requireName: boolean }
): JobSpecInput {
  const name = options.requireName
    ? requireNonEmptyString(raw, 'name')
    : raw.name !== undefined
      ? requireNonEmptyString(raw, 'name')
      : 'dry-run-plan';

  const rawTasks = raw.tasks;
  if (!Array.isArray(rawTasks) || rawTasks.length === 0) {
    throw new InvalidParamsError('Field "tasks" must be a non-empty array');
  }
  const normalizedTasks: Array<Record<string, unknown>> = [];
  for (let i = 0; i < rawTasks.length; i++) {
    const rawTask = rawTasks[i];
    if (!isPlainObject(rawTask)) {
      throw new InvalidParamsError(`Task at index ${i} must be an object`);
    }
    if (rawTask.scheduling !== undefined) {
      if (!isPlainObject(rawTask.scheduling)) {
        throw new InvalidParamsError(`Field "tasks[${i}].scheduling" must be an object`);
      }
      if (rawTask.scheduling.profile !== undefined) {
        const taskProfile = validateWorkloadProfile(
          rawTask.scheduling.profile,
          `tasks[${i}].scheduling.profile`
        );
        normalizedTasks.push({
          ...rawTask,
          scheduling: {
            ...rawTask.scheduling,
            profile: taskProfile
          }
        });
        continue;
      }
    }
    normalizedTasks.push(rawTask);
  }

  const spec: JobSpecInput = {
    name,
    tasks: normalizedTasks
  };

  const id = optionalString(raw, 'id');
  if (id !== undefined) spec.id = id;
  const owner = optionalString(raw, 'owner');
  if (owner !== undefined) spec.owner = owner;
  const description = optionalString(raw, 'description');
  if (description !== undefined) spec.description = description;

  if (raw.priority !== undefined) {
    if (typeof raw.priority !== 'number' || !Number.isFinite(raw.priority)) {
      throw new InvalidParamsError('Field "priority" must be a finite number');
    }
    spec.priority = raw.priority;
  }

  if (raw.metadata !== undefined) {
    if (!isPlainObject(raw.metadata)) {
      throw new InvalidParamsError('Field "metadata" must be an object');
    }
    spec.metadata = raw.metadata;
  }

  if (raw.defaultRequirements !== undefined) {
    if (!isPlainObject(raw.defaultRequirements)) {
      throw new InvalidParamsError('Field "defaultRequirements" must be an object');
    }
    spec.defaultRequirements = raw.defaultRequirements;
  }

  let profile: string | undefined;
  if (raw.profile !== undefined) {
    profile = validateWorkloadProfile(raw.profile, 'profile');
  }

  let defaultScheduling: Record<string, unknown> | undefined;
  if (raw.defaultScheduling !== undefined) {
    if (!isPlainObject(raw.defaultScheduling)) {
      throw new InvalidParamsError('Field "defaultScheduling" must be an object');
    }
    defaultScheduling = { ...raw.defaultScheduling };
    if (defaultScheduling.profile !== undefined) {
      const normalizedDefaultProfile = validateWorkloadProfile(
        defaultScheduling.profile,
        'defaultScheduling.profile'
      );
      defaultScheduling.profile = normalizedDefaultProfile;
      if (profile !== undefined && profile !== normalizedDefaultProfile) {
        throw new InvalidParamsError(
          `Conflicting workload profiles: "profile" ("${profile}") does not match "defaultScheduling.profile" ("${normalizedDefaultProfile}")`
        );
      }
    }
  }
  if (profile !== undefined) {
    defaultScheduling = {
      ...(defaultScheduling ?? {}),
      profile
    };
  }
  if (defaultScheduling !== undefined) {
    spec.defaultScheduling = defaultScheduling;
  }

  if (raw.defaultAssets !== undefined) {
    if (!Array.isArray(raw.defaultAssets)) {
      throw new InvalidParamsError('Field "defaultAssets" must be an array');
    }
    for (let i = 0; i < raw.defaultAssets.length; i++) {
      if (!isPlainObject(raw.defaultAssets[i])) {
        throw new InvalidParamsError(`Field "defaultAssets[${i}]" must be an object`);
      }
    }
    spec.defaultAssets = raw.defaultAssets as Array<Record<string, unknown>>;
  }

  if (raw.defaultVariants !== undefined) {
    if (!Array.isArray(raw.defaultVariants) || raw.defaultVariants.length === 0) {
      throw new InvalidParamsError('Field "defaultVariants" must be a non-empty array');
    }
    for (let i = 0; i < raw.defaultVariants.length; i++) {
      if (!isPlainObject(raw.defaultVariants[i])) {
        throw new InvalidParamsError(
          `Field "defaultVariants[${i}]" must be an object`
        );
      }
    }
    spec.defaultVariants = raw.defaultVariants as Array<Record<string, unknown>>;
  }

  if (raw.dependsOn !== undefined) {
    if (!Array.isArray(raw.dependsOn)) {
      throw new InvalidParamsError(
        'Field "dependsOn" must be an array of non-empty strings'
      );
    }
    const deps: string[] = [];
    const seenDeps = new Set<string>();
    for (let i = 0; i < raw.dependsOn.length; i++) {
      const dep = raw.dependsOn[i];
      if (typeof dep !== 'string' || dep.trim().length === 0) {
        throw new InvalidParamsError(
          `Field "dependsOn[${i}]" must be a non-empty string`
        );
      }
      const trimmedDep = dep.trim();
      if (!seenDeps.has(trimmedDep)) {
        seenDeps.add(trimmedDep);
        deps.push(trimmedDep);
      }
    }
    spec.dependsOn = deps;
  }

  return spec;
}

class InvalidParamsError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'InvalidParamsError';
  }
}

export interface TabGridMcpServerOptions {
  client?: TabGridHttpClient;
  name?: string;
  version?: string;
}

/**
 * Lightweight JSON-RPC 2.0 MCP server for TabGrid.
 */
export class TabGridMcpServer {
  private readonly client: TabGridHttpClient;
  private readonly serverName: string;
  private readonly serverVersion: string;

  constructor(options: TabGridMcpServerOptions = {}) {
    this.client = options.client ?? new TabGridHttpClient();
    this.serverName = options.name ?? 'tabgrid-mcp';
    this.serverVersion = options.version ?? '0.1.0';
  }

  /**
   * Parses and dispatches a single raw JSON-RPC 2.0 line.
   * Returns `null` for notifications (which must not receive a response).
   */
  async handleLine(rawLine: string): Promise<JsonRpcResponse | null> {
    let parsed: unknown;
    try {
      parsed = JSON.parse(rawLine);
    } catch {
      return {
        jsonrpc: '2.0',
        id: null,
        error: {
          code: JSON_RPC_ERROR.PARSE_ERROR,
          message: 'Parse error: invalid JSON'
        }
      };
    }

    return this.handleMessage(parsed);
  }

  /**
   * Dispatches a decoded JSON-RPC 2.0 request or notification object.
   * Returns `null` when the incoming message is a valid notification.
   */
  async handleMessage(message: unknown): Promise<JsonRpcResponse | null> {
    if (!isPlainObject(message)) {
      return {
        jsonrpc: '2.0',
        id: null,
        error: {
          code: JSON_RPC_ERROR.INVALID_REQUEST,
          message: 'Invalid Request: expected JSON object'
        }
      };
    }

    const rawId = message.id;
    const hasId = 'id' in message && rawId !== undefined;
    const isValidRpcId =
      typeof rawId === 'string' ||
      (typeof rawId === 'number' && Number.isFinite(rawId));
    const validId = rawId === null || isValidRpcId ? rawId : null;

    if (
      message.jsonrpc !== '2.0' ||
      typeof message.method !== 'string' ||
      message.method.length === 0 ||
      (hasId && !isValidRpcId)
    ) {
      return {
        jsonrpc: '2.0',
        id: validId,
        error: {
          code: JSON_RPC_ERROR.INVALID_REQUEST,
          message: 'Invalid Request: malformed JSON-RPC 2.0 envelope'
        }
      };
    }

    if (
      message.params !== undefined &&
      !isPlainObject(message.params)
    ) {
      return {
        jsonrpc: '2.0',
        id: hasId ? (rawId as JsonRpcId) : null,
        error: {
          code: JSON_RPC_ERROR.INVALID_REQUEST,
          message: 'Invalid Request: params must be an object'
        }
      };
    }

    const params = isPlainObject(message.params) ? message.params : {};
    const method = message.method;

    // Notifications do not have an id and must not receive a response.
    if (!hasId) {
      return null;
    }

    const id = rawId as JsonRpcId;

    try {
      const result = await this.dispatchMethod(method, params);
      return {
        jsonrpc: '2.0',
        id,
        result
      };
    } catch (err) {
      if (err instanceof MethodNotFoundError) {
        return {
          jsonrpc: '2.0',
          id,
          error: {
            code: JSON_RPC_ERROR.METHOD_NOT_FOUND,
            message: err.message
          }
        };
      }
      if (err instanceof InvalidParamsError) {
        return {
          jsonrpc: '2.0',
          id,
          error: {
            code: JSON_RPC_ERROR.INVALID_PARAMS,
            message: err.message
          }
        };
      }
      return {
        jsonrpc: '2.0',
        id,
        error: {
          code: JSON_RPC_ERROR.INTERNAL_ERROR,
          message: err instanceof Error ? err.message : String(err)
        }
      };
    }
  }

  private async dispatchMethod(
    method: string,
    params: Record<string, unknown>
  ): Promise<unknown> {
    switch (method) {
      case 'initialize': {
        const requestedVersion =
          typeof params.protocolVersion === 'string'
            ? params.protocolVersion
            : undefined;
        const protocolVersion =
          requestedVersion && SUPPORTED_PROTOCOL_VERSIONS.has(requestedVersion)
            ? requestedVersion
            : MCP_PROTOCOL_VERSION;
        return {
          protocolVersion,
          capabilities: {
            tools: {
              listChanged: false
            }
          },
          serverInfo: {
            name: this.serverName,
            version: this.serverVersion
          }
        };
      }

      case 'ping':
        return {};

      case 'tools/list':
        return {
          tools: MCP_TOOLS
        };

      case 'tools/call':
        return this.handleToolCall(params);

      default:
        throw new MethodNotFoundError(`Method not found: ${method}`);
    }
  }

  private async handleToolCall(
    params: Record<string, unknown>
  ): Promise<McpToolCallResult> {
    const name = params.name;
    if (typeof name !== 'string' || name.trim().length === 0) {
      throw new InvalidParamsError('tools/call requires a non-empty string "name"');
    }
    const toolName = name.trim();
    const knownTool = MCP_TOOLS.find((t) => t.name === toolName);
    if (!knownTool) {
      throw new InvalidParamsError(`Unknown tool: ${toolName}`);
    }

    if (params.arguments !== undefined && !isPlainObject(params.arguments)) {
      throw new InvalidParamsError('tools/call "arguments" must be an object');
    }
    const args = isPlainObject(params.arguments) ? params.arguments : {};
    assertNoUnknownKeys(knownTool, args);

    try {
      const payload = await this.executeTool(toolName, args);
      return {
        content: [
          {
            type: 'text',
            text: JSON.stringify(payload, null, 2)
          }
        ]
      };
    } catch (err) {
      if (err instanceof InvalidParamsError) {
        throw err;
      }
      if (err instanceof TabGridHttpError) {
        return {
          isError: true,
          content: [
            {
              type: 'text',
              text: JSON.stringify(
                {
                  error: err.message,
                  status: err.status,
                  url: err.url,
                  ...(err.body !== undefined ? { details: err.body } : {})
                },
                null,
                2
              )
            }
          ]
        };
      }
      return {
        isError: true,
        content: [
          {
            type: 'text',
            text: JSON.stringify(
              {
                error: err instanceof Error ? err.message : String(err)
              },
              null,
              2
            )
          }
        ]
      };
    }
  }

  private async executeTool(
    toolName: string,
    args: Record<string, unknown>
  ): Promise<unknown> {
    switch (toolName) {
      case 'tabgrid_fleet_status': {
        const includeOffline = optionalBoolean(args, 'includeOffline') ?? true;
        let status: string | undefined;
        if (args.status !== undefined) {
          if (
            typeof args.status !== 'string' ||
            !VALID_WORKER_STATUSES.has(args.status.trim())
          ) {
            throw new InvalidParamsError(
              `Field "status" must be one of: ${Array.from(VALID_WORKER_STATUSES).join(', ')}`
            );
          }
          status = args.status.trim();
        }
        const { workers } = await this.client.listWorkers();
        return summarizeFleet(workers, { includeOffline, status });
      }

      case 'tabgrid_submit_job': {
        const spec = buildJobSpec(args, { requireName: true });
        return this.client.submitJob(spec);
      }

      case 'tabgrid_plan_job': {
        if (args.job !== undefined) {
          if (!isPlainObject(args.job)) {
            throw new InvalidParamsError('Field "job" must be an object');
          }
          const extraTopLevel = Object.keys(args).filter(
            (k) => k !== 'job' && k !== 'profile'
          );
          if (extraTopLevel.length > 0) {
            throw new InvalidParamsError(
              `Do not combine "job" with other top-level fields: ${extraTopLevel.join(', ')}`
            );
          }
          const allowedJobKeys = new Set(Object.keys(JOB_SPEC_PROPERTIES));
          const unknownJobKeys = Object.keys(args.job).filter(
            (k) => !allowedJobKeys.has(k)
          );
          if (unknownJobKeys.length > 0) {
            throw new InvalidParamsError(
              `Unknown argument(s) for tabgrid_plan_job.job: ${unknownJobKeys.join(', ')}`
            );
          }
          let overrideProfile: string | undefined;
          if (args.profile !== undefined) {
            overrideProfile = validateWorkloadProfile(args.profile, 'profile');
            if (args.job.profile !== undefined) {
              const jobProfile = validateWorkloadProfile(args.job.profile, 'job.profile');
              if (jobProfile !== overrideProfile) {
                throw new InvalidParamsError(
                  `Conflicting workload profiles: "profile" ("${overrideProfile}") does not match "job.profile" ("${jobProfile}")`
                );
              }
            }
          }
          const merged: Record<string, unknown> = {
            ...args.job,
            ...(overrideProfile !== undefined ? { profile: overrideProfile } : {})
          };
          const spec = buildJobSpec(merged, { requireName: false });
          return this.client.planJob(spec);
        }
        const spec = buildJobSpec(args, { requireName: false });
        return this.client.planJob(spec);
      }

      case 'tabgrid_job_status': {
        const jobId = requireNonEmptyString(args, 'jobId');
        return this.client.getJobStatus(jobId);
      }

      case 'tabgrid_job_results': {
        const jobId = requireNonEmptyString(args, 'jobId');
        const tailLines = optionalPositiveNumber(args, 'tailLines');
        if (tailLines !== undefined && !Number.isInteger(tailLines)) {
          throw new InvalidParamsError('Field "tailLines" must be a positive integer');
        }
        const data = await this.client.getJobResults(jobId);
        const results = data.results.map((row) => {
          if (
            tailLines === undefined ||
            !isPlainObject(row.result)
          ) {
            return row;
          }
          const nextResult = { ...row.result };
          if (typeof nextResult.stdoutTail === 'string') {
            nextResult.stdoutTail = sliceTail(nextResult.stdoutTail, tailLines);
          }
          if (typeof nextResult.stderrTail === 'string') {
            nextResult.stderrTail = sliceTail(nextResult.stderrTail, tailLines);
          }
          return { ...row, result: nextResult };
        });

        const tails = results.map((row) => {
          const resultObj = isPlainObject(row.result) ? row.result : undefined;
          return {
            taskId: row.taskId,
            key: row.key,
            status: row.status,
            ...(typeof resultObj?.stdoutTail === 'string'
              ? { stdoutTail: resultObj.stdoutTail }
              : {}),
            ...(typeof resultObj?.stderrTail === 'string'
              ? { stderrTail: resultObj.stderrTail }
              : {}),
            ...(row.error !== undefined ? { error: row.error } : {})
          };
        });

        return {
          jobId: data.jobId,
          status: data.status,
          results,
          tails
        };
      }

      case 'tabgrid_worker_telemetry': {
        const workerId = requireNonEmptyString(args, 'workerId');
        const live = optionalBoolean(args, 'live') ?? true;
        if (live) {
          const taskId = optionalString(args, 'taskId');
          const timeoutMs = optionalPositiveNumber(args, 'timeoutMs');
          return this.client.getWorkerLiveTelemetry(workerId, {
            ...(taskId !== undefined ? { taskId } : {}),
            ...(timeoutMs !== undefined ? { timeoutMs } : {})
          });
        }
        const since = optionalNonNegativeNumber(args, 'since');
        const limit = optionalPositiveNumber(args, 'limit');
        if (limit !== undefined && !Number.isInteger(limit)) {
          throw new InvalidParamsError('Field "limit" must be a positive integer');
        }
        return this.client.getWorkerTelemetry(workerId, {
          ...(since !== undefined ? { since } : {}),
          ...(limit !== undefined ? { limit } : {})
        });
      }

      case 'tabgrid_cancel_task': {
        const taskId = requireNonEmptyString(args, 'taskId');
        return this.client.cancelTask(taskId);
      }

      case 'tabgrid_drain_worker': {
        const workerId = requireNonEmptyString(args, 'workerId');
        const whenIdle = optionalBoolean(args, 'whenIdle');
        const reload = optionalBoolean(args, 'reload');
        const modeRaw = optionalString(args, 'mode');
        if (modeRaw !== undefined && modeRaw !== 'soft' && modeRaw !== 'hard') {
          throw new InvalidParamsError('Field "mode" must be "soft" or "hard"');
        }
        const reason = optionalString(args, 'reason');
        return this.client.drainWorker(workerId, {
          ...(whenIdle !== undefined ? { whenIdle } : {}),
          ...(reload !== undefined ? { reload } : {}),
          ...(modeRaw !== undefined ? { mode: modeRaw } : {}),
          ...(reason !== undefined ? { reason } : {})
        });
      }

      case 'tabgrid_reload_workers': {
        const workerId = optionalString(args, 'workerId');
        const whenIdle = optionalBoolean(args, 'whenIdle');
        const hard = optionalBoolean(args, 'hard');
        const modeRaw = optionalString(args, 'mode');
        if (modeRaw !== undefined && modeRaw !== 'soft' && modeRaw !== 'hard') {
          throw new InvalidParamsError('Field "mode" must be "soft" or "hard"');
        }
        const reason = optionalString(args, 'reason');
        return this.client.reloadWorkers({
          ...(workerId !== undefined ? { workerId } : {}),
          ...(whenIdle !== undefined ? { whenIdle } : {}),
          ...(hard !== undefined ? { hard } : {}),
          ...(modeRaw !== undefined ? { mode: modeRaw } : {}),
          ...(reason !== undefined ? { reason } : {})
        });
      }

      default:
        throw new InvalidParamsError(`Unknown tool: ${toolName}`);
    }
  }
}

class MethodNotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'MethodNotFoundError';
  }
}
