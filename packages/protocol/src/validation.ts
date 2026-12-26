import type {
  AssetRef,
  DeviceCapabilities,
  ExecutorKind,
  JobSpec,
  ProgressUpdate,
  TaskFailureSubmission,
  TaskRequirements,
  TaskResultSubmission,
  TaskSpec,
  ValidationResult
} from './types.js';

const VALID_EXECUTORS: ReadonlySet<string> = new Set<ExecutorKind>([
  'js-module',
  'wasm-kernel',
  'webgpu-compute',
  'builtin-demo'
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function ok<T>(value: T): ValidationResult<T> {
  return { ok: true, value };
}

function err<T>(error: string): ValidationResult<T> {
  return { ok: false, error };
}

function validateStringArray(
  value: unknown,
  field: string
): ValidationResult<string[]> {
  if (!Array.isArray(value)) {
    return err(`${field} must be an array of strings`);
  }
  const result: string[] = [];
  for (let i = 0; i < value.length; i++) {
    const item = value[i];
    if (typeof item !== 'string') {
      return err(`${field}[${i}] must be a string`);
    }
    const trimmed = item.trim();
    if (trimmed.length > 0) {
      result.push(trimmed);
    }
  }
  return ok(result);
}

function validateRequirements(
  value: unknown,
  field: string
): ValidationResult<TaskRequirements> {
  if (!isRecord(value)) {
    return err(`${field} must be an object`);
  }

  const out: TaskRequirements = {};

  for (const boolKey of ['webgpu', 'shaderF16', 'wasmSimd', 'npu'] as const) {
    if (value[boolKey] !== undefined) {
      if (typeof value[boolKey] !== 'boolean') {
        return err(`${field}.${boolKey} must be a boolean`);
      }
      out[boolKey] = value[boolKey];
    }
  }

  for (const numKey of [
    'minCores',
    'minMemoryGb',
    'minBufferBytes',
    'minDiskBytes',
    'minCpuGflops',
    'minGpuGflops'
  ] as const) {
    if (value[numKey] !== undefined) {
      if (!isFiniteNumber(value[numKey]) || value[numKey] < 0) {
        return err(`${field}.${numKey} must be a non-negative finite number`);
      }
      out[numKey] = value[numKey];
    }
  }

  if (value.tags !== undefined) {
    const tagsRes = validateStringArray(value.tags, `${field}.tags`);
    if (!tagsRes.ok) {
      return tagsRes;
    }
    out.tags = tagsRes.value;
  }

  return ok(out);
}

function validateAsset(value: unknown, field: string): ValidationResult<AssetRef> {
  if (!isRecord(value)) {
    return err(`${field} must be an object`);
  }
  if (!isNonEmptyString(value.id)) {
    return err(`${field}.id must be a non-empty string`);
  }
  if (!isNonEmptyString(value.url)) {
    return err(`${field}.url must be a non-empty string`);
  }

  const asset: AssetRef = {
    id: value.id.trim(),
    url: value.url.trim()
  };

  if (value.sha256 !== undefined) {
    if (!isNonEmptyString(value.sha256)) {
      return err(`${field}.sha256 must be a non-empty string`);
    }
    asset.sha256 = value.sha256.trim();
  }
  if (value.sizeBytes !== undefined) {
    if (!isFiniteNumber(value.sizeBytes) || value.sizeBytes < 0) {
      return err(`${field}.sizeBytes must be a non-negative finite number`);
    }
    asset.sizeBytes = value.sizeBytes;
  }
  if (value.cacheKey !== undefined) {
    if (!isNonEmptyString(value.cacheKey)) {
      return err(`${field}.cacheKey must be a non-empty string`);
    }
    asset.cacheKey = value.cacheKey.trim();
  }

  return ok(asset);
}

function validateAssets(value: unknown, field: string): ValidationResult<AssetRef[]> {
  if (!Array.isArray(value)) {
    return err(`${field} must be an array`);
  }
  const assets: AssetRef[] = [];
  for (let i = 0; i < value.length; i++) {
    const res = validateAsset(value[i], `${field}[${i}]`);
    if (!res.ok) {
      return res;
    }
    assets.push(res.value);
  }
  return ok(assets);
}

function validateTaskSpec(value: unknown, field: string): ValidationResult<TaskSpec> {
  if (!isRecord(value)) {
    return err(`${field} must be an object`);
  }
  if (typeof value.executor !== 'string' || !VALID_EXECUTORS.has(value.executor)) {
    return err(
      `${field}.executor must be one of: ${Array.from(VALID_EXECUTORS).join(', ')}`
    );
  }
  if (!isRecord(value.payload)) {
    return err(`${field}.payload must be an object`);
  }

  const task: TaskSpec = {
    executor: value.executor as ExecutorKind,
    payload: value.payload
  };

  if (value.id !== undefined) {
    if (!isNonEmptyString(value.id)) {
      return err(`${field}.id must be a non-empty string`);
    }
    task.id = value.id.trim();
  }
  if (value.key !== undefined) {
    if (!isNonEmptyString(value.key)) {
      return err(`${field}.key must be a non-empty string`);
    }
    task.key = value.key.trim();
  }
  if (value.entrypoint !== undefined) {
    if (!isNonEmptyString(value.entrypoint)) {
      return err(`${field}.entrypoint must be a non-empty string`);
    }
    task.entrypoint = value.entrypoint.trim();
  }
  if (value.assets !== undefined) {
    const assetsRes = validateAssets(value.assets, `${field}.assets`);
    if (!assetsRes.ok) {
      return assetsRes;
    }
    task.assets = assetsRes.value;
  }
  if (value.requirements !== undefined) {
    const reqRes = validateRequirements(value.requirements, `${field}.requirements`);
    if (!reqRes.ok) {
      return reqRes;
    }
    task.requirements = reqRes.value;
  }
  if (value.priority !== undefined) {
    if (!isFiniteNumber(value.priority)) {
      return err(`${field}.priority must be a finite number`);
    }
    task.priority = value.priority;
  }
  if (value.maxAttempts !== undefined) {
    if (
      !isFiniteNumber(value.maxAttempts) ||
      !Number.isInteger(value.maxAttempts) ||
      value.maxAttempts < 1
    ) {
      return err(`${field}.maxAttempts must be an integer >= 1`);
    }
    task.maxAttempts = value.maxAttempts;
  }
  if (value.timeoutMs !== undefined) {
    if (!isFiniteNumber(value.timeoutMs) || value.timeoutMs < 1) {
      return err(`${field}.timeoutMs must be a positive finite number`);
    }
    task.timeoutMs = value.timeoutMs;
  }

  return ok(task);
}

/**
 * Validates a worker's reported DeviceCapabilities payload.
 */
export function validateCapabilities(
  input: unknown
): ValidationResult<DeviceCapabilities> {
  if (!isRecord(input)) {
    return err('capabilities must be an object');
  }

  for (const boolKey of ['webgpu', 'shaderF16', 'wasmSimd', 'opfs', 'wakeLock'] as const) {
    if (typeof input[boolKey] !== 'boolean') {
      return err(`capabilities.${boolKey} must be a boolean`);
    }
  }

  if (!isFiniteNumber(input.maxBufferSize) || input.maxBufferSize < 0) {
    return err('capabilities.maxBufferSize must be a non-negative finite number');
  }
  if (!isFiniteNumber(input.cores) || input.cores < 1) {
    return err('capabilities.cores must be a finite number >= 1');
  }
  if (!isFiniteNumber(input.memoryGb) || input.memoryGb < 0) {
    return err('capabilities.memoryGb must be a non-negative finite number');
  }
  if (typeof input.platform !== 'string') {
    return err('capabilities.platform must be a string');
  }
  if (typeof input.gpuVendor !== 'string') {
    return err('capabilities.gpuVendor must be a string');
  }
  if (typeof input.gpuRenderer !== 'string') {
    return err('capabilities.gpuRenderer must be a string');
  }

  const tagsRes = validateStringArray(input.tags, 'capabilities.tags');
  if (!tagsRes.ok) {
    return tagsRes;
  }

  const out: DeviceCapabilities = {
    webgpu: input.webgpu as boolean,
    shaderF16: input.shaderF16 as boolean,
    maxBufferSize: input.maxBufferSize,
    wasmSimd: input.wasmSimd as boolean,
    cores: input.cores,
    memoryGb: input.memoryGb,
    opfs: input.opfs as boolean,
    wakeLock: input.wakeLock as boolean,
    platform: input.platform.trim(),
    gpuVendor: input.gpuVendor.trim(),
    gpuRenderer: input.gpuRenderer.trim(),
    tags: tagsRes.value
  };

  if (input.npu !== undefined) {
    if (typeof input.npu !== 'boolean') {
      return err('capabilities.npu must be a boolean');
    }
    out.npu = input.npu;
  }
  if (input.npuBackend !== undefined) {
    if (typeof input.npuBackend !== 'string') {
      return err('capabilities.npuBackend must be a string');
    }
    out.npuBackend = input.npuBackend.trim();
  }
  for (const numKey of [
    'diskQuotaBytes',
    'diskAvailableBytes',
    'cpuGflops',
    'gpuGflops'
  ] as const) {
    if (input[numKey] !== undefined) {
      if (!isFiniteNumber(input[numKey]) || (input[numKey] as number) < 0) {
        return err(`capabilities.${numKey} must be a non-negative finite number`);
      }
      out[numKey] = input[numKey] as number;
    }
  }

  return ok(out);
}

/**
 * Validates a JobSpec submission payload.
 */
export function validateJobSpec(input: unknown): ValidationResult<JobSpec> {
  if (!isRecord(input)) {
    return err('job must be an object');
  }
  if (!isNonEmptyString(input.name)) {
    return err('job.name must be a non-empty string');
  }
  if (!Array.isArray(input.tasks) || input.tasks.length === 0) {
    return err('job.tasks must be a non-empty array');
  }

  const job: JobSpec = {
    name: input.name.trim(),
    tasks: []
  };

  if (input.id !== undefined) {
    if (!isNonEmptyString(input.id)) {
      return err('job.id must be a non-empty string');
    }
    job.id = input.id.trim();
  }
  if (input.description !== undefined) {
    if (typeof input.description !== 'string') {
      return err('job.description must be a string');
    }
    job.description = input.description;
  }
  if (input.metadata !== undefined) {
    if (!isRecord(input.metadata)) {
      return err('job.metadata must be an object');
    }
    job.metadata = input.metadata;
  }
  if (input.defaultRequirements !== undefined) {
    const reqRes = validateRequirements(
      input.defaultRequirements,
      'job.defaultRequirements'
    );
    if (!reqRes.ok) {
      return reqRes;
    }
    job.defaultRequirements = reqRes.value;
  }
  if (input.defaultAssets !== undefined) {
    const assetsRes = validateAssets(input.defaultAssets, 'job.defaultAssets');
    if (!assetsRes.ok) {
      return assetsRes;
    }
    job.defaultAssets = assetsRes.value;
  }
  if (input.priority !== undefined) {
    if (!isFiniteNumber(input.priority)) {
      return err('job.priority must be a finite number');
    }
    job.priority = input.priority;
  }

  for (let i = 0; i < input.tasks.length; i++) {
    const taskRes = validateTaskSpec(input.tasks[i], `job.tasks[${i}]`);
    if (!taskRes.ok) {
      return taskRes;
    }
    job.tasks.push(taskRes.value);
  }

  return ok(job);
}

/**
 * Validates a worker task completion submission.
 */
export function validateTaskSubmission(
  input: unknown
): ValidationResult<TaskResultSubmission> {
  if (!isRecord(input)) {
    return err('submission must be an object');
  }
  if (!isNonEmptyString(input.workerId)) {
    return err('submission.workerId must be a non-empty string');
  }
  if (!isNonEmptyString(input.leaseToken)) {
    return err('submission.leaseToken must be a non-empty string');
  }
  if (!('result' in input)) {
    return err('submission.result is required');
  }

  const out: TaskResultSubmission = {
    workerId: input.workerId.trim(),
    leaseToken: input.leaseToken.trim(),
    result: input.result
  };

  if (input.durationMs !== undefined) {
    if (!isFiniteNumber(input.durationMs) || input.durationMs < 0) {
      return err('submission.durationMs must be a non-negative finite number');
    }
    out.durationMs = input.durationMs;
  }

  if (input.metrics !== undefined) {
    if (!isRecord(input.metrics)) {
      return err('submission.metrics must be an object');
    }
    const metrics: Record<string, number> = {};
    for (const [k, v] of Object.entries(input.metrics)) {
      if (!isFiniteNumber(v)) {
        return err(`submission.metrics.${k} must be a finite number`);
      }
      metrics[k] = v;
    }
    out.metrics = metrics;
  }

  return ok(out);
}

/**
 * Validates a worker task failure submission.
 */
export function validateTaskFailure(
  input: unknown
): ValidationResult<TaskFailureSubmission> {
  if (!isRecord(input)) {
    return err('failure must be an object');
  }
  if (!isNonEmptyString(input.workerId)) {
    return err('failure.workerId must be a non-empty string');
  }
  if (!isNonEmptyString(input.leaseToken)) {
    return err('failure.leaseToken must be a non-empty string');
  }
  if (!isNonEmptyString(input.error)) {
    return err('failure.error must be a non-empty string');
  }

  const out: TaskFailureSubmission = {
    workerId: input.workerId.trim(),
    leaseToken: input.leaseToken.trim(),
    error: input.error
  };

  if (input.retryable !== undefined) {
    if (typeof input.retryable !== 'boolean') {
      return err('failure.retryable must be a boolean');
    }
    out.retryable = input.retryable;
  }
  if (input.durationMs !== undefined) {
    if (!isFiniteNumber(input.durationMs) || input.durationMs < 0) {
      return err('failure.durationMs must be a non-negative finite number');
    }
    out.durationMs = input.durationMs;
  }

  return ok(out);
}

/**
 * Validates a worker task progress update payload.
 */
export function validateProgressUpdate(
  input: unknown
): ValidationResult<ProgressUpdate> {
  if (!isRecord(input)) {
    return err('progress must be an object');
  }
  if (!isNonEmptyString(input.workerId)) {
    return err('progress.workerId must be a non-empty string');
  }
  if (!isNonEmptyString(input.leaseToken)) {
    return err('progress.leaseToken must be a non-empty string');
  }
  if (
    !isFiniteNumber(input.progress) ||
    input.progress < 0 ||
    input.progress > 1
  ) {
    return err('progress.progress must be a finite number between 0 and 1');
  }

  const out: ProgressUpdate = {
    workerId: input.workerId.trim(),
    leaseToken: input.leaseToken.trim(),
    progress: input.progress
  };

  if (input.message !== undefined) {
    if (typeof input.message !== 'string') {
      return err('progress.message must be a string');
    }
    out.message = input.message;
  }

  return ok(out);
}
