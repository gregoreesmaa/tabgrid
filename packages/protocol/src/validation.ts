import type {
  AssetRef,
  ComputeClassWeights,
  DeviceCapabilities,
  DiagnosticCategory,
  ExecutorKind,
  JobSpec,
  LiveChildProcessVitals,
  LiveGpuVitals,
  LiveTaskLogSnapshot,
  MlFramework,
  NativeGpuBackend,
  ProgressUpdate,
  RunnerPerformanceTelemetry,
  SchedulingHints,
  TaskCheckpointSubmission,
  TaskFailureSubmission,
  TaskGoalTelemetry,
  TaskRequirements,
  TaskResultSubmission,
  TaskSpec,
  TaskSpecBase,
  TaskVariant,
  TelemetryPullResponse,
  ValidationResult,
  WorkerLiveTelemetrySnapshot,
  WorkerLogEntry,
  WorkerLogLevel,
  WorkerLogStream,
  WorkerReloadRequest,
  WorkloadProfile
} from './types.js';

export const VALID_DIAGNOSTIC_CATEGORIES: ReadonlySet<string> = new Set<DiagnosticCategory>([
  'boot_failure',
  'render_crash',
  'task_failed',
  'worker_error',
  'connection_lost',
  'connection_recovered',
  'uncaught_exception',
  'http_5xx'
]);

export const VALID_WORKLOAD_PROFILES: ReadonlySet<string> = new Set<WorkloadProfile>([
  'auto',
  'cpu-light',
  'cpu-heavy',
  'gpu-infer',
  'gpu-train',
  'onnx-web',
  'wasm-cpu',
  'python-ml'
]);

const VALID_SCHEDULING_HINT_KEYS: ReadonlySet<string> = new Set([
  'profile',
  'preferNative',
  'preferGpu',
  'preferCachedAssets',
  'cacheAffinityWeight',
  'classWeights',
  'preferredTags',
  'avoidTags',
  'preferredPlatforms',
  'preferredExecutors',
  'allowFallback',
  'allowStragglerHold',
  'maxHoldMs',
  'estimatedDurationMs',
  'estimatedMemoryMb'
]);

const VALID_TASK_VARIANT_KEYS: ReadonlySet<string> = new Set([
  'id',
  'label',
  'executor',
  'entrypoint',
  'payload',
  'assets',
  'requirements',
  'scheduling',
  'speedMultiplier'
]);

const MAX_HOLD_MS = 3_600_000;
const MAX_SPEED_MULTIPLIER = 1000;
const MAX_CACHE_AFFINITY_WEIGHT = 1000;
const MAX_CLASS_WEIGHT = 1000;
const MAX_COMMAND_ARGS = 512;
const MAX_COMMAND_ARG_LEN = 32_768;
const MAX_VERIFY_OUTPUTS = 64;
const MAX_VERIFY_OUTPUT_LEN = 4096;

const VALID_COMPUTE_CLASS_WEIGHT_KEYS: ReadonlySet<string> = new Set([
  'nativeGpu',
  'webgpu',
  'npu',
  'wasmSimd',
  'nativeCpu',
  'browserCpu'
]);

const MAX_CACHED_ASSET_HASHES = 64;
const MAX_TASK_VARIANTS = 16;
const MAX_VARIANT_ID_LEN = 128;
const HEX_HASH_PREFIX_RE = /^[0-9a-f]{8,64}$/i;

const MAX_RELOAD_WORKER_ID_LEN = 128;
const MAX_RELOAD_REASON_LEN = 500;
const MAX_JOB_OWNER_LEN = 128;

const VALID_REQUIREMENT_KEYS: ReadonlySet<string> = new Set([
  'webgpu',
  'shaderF16',
  'wasmSimd',
  'npu',
  'requireCommand',
  'requireNativeGpu',
  'allowCloudBurst',
  'allowSoftwareWebGpu',
  'gpuExclusive',
  'minCores',
  'minMemoryGb',
  'minBufferBytes',
  'minDiskBytes',
  'minCpuGflops',
  'minGpuGflops',
  'minAssetBudgetMb',
  'tags'
]);

const VALID_CONNECTION_STATES: ReadonlySet<string> = new Set([
  'connected',
  'reconnecting',
  'disconnected'
]);

const VALID_EXECUTORS: ReadonlySet<string> = new Set<ExecutorKind>([
  'js-module',
  'wasm-kernel',
  'webgpu-compute',
  'onnx-runtime',
  'builtin-demo',
  'command'
]);

const VALID_NATIVE_GPU_BACKENDS: ReadonlySet<string> = new Set<NativeGpuBackend>([
  'cuda',
  'metal',
  'mps',
  'mlx',
  'rocm',
  'directml'
]);

const VALID_ML_FRAMEWORKS: ReadonlySet<string> = new Set<MlFramework>([
  'pytorch',
  'pytorch-cuda',
  'pytorch-mps',
  'mlx',
  'onnxruntime'
]);

const MAX_JOB_TASKS = 10_000;
const MAX_JOB_DEPENDS_ON = 1024;
const MAX_TAGS = 64;
const MAX_ASSETS = 128;
const MAX_ATTEMPTS = 100;
const MAX_TIMEOUT_MS = 86_400_000; // 24 hours in ms
const MAX_METRICS_KEYS = 64;
const MAX_DURATION_MS = 31_536_000_000; // 1 year in ms
const FORBIDDEN_METRIC_KEYS: ReadonlySet<string> = new Set([
  '__proto__',
  'constructor',
  'prototype'
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return false;
  }
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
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
  if (value.length > MAX_TAGS) {
    return err(`${field} must not exceed ${MAX_TAGS} entries`);
  }
  const result: string[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < value.length; i++) {
    const item = value[i];
    if (typeof item !== 'string') {
      return err(`${field}[${i}] must be a string`);
    }
    const trimmed = item.trim();
    if (trimmed.length > 0) {
      const key = trimmed.toLowerCase();
      if (!seen.has(key)) {
        seen.add(key);
        result.push(trimmed);
      }
    }
  }
  return ok(result);
}

function validateEnumArray<T extends string>(
  value: unknown,
  allowed: ReadonlySet<string>,
  field: string
): ValidationResult<T[]> {
  if (!Array.isArray(value)) {
    return err(`${field} must be an array`);
  }
  if (value.length > MAX_TAGS) {
    return err(`${field} must not exceed ${MAX_TAGS} entries`);
  }
  const result: T[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < value.length; i++) {
    const item = value[i];
    if (typeof item !== 'string' || !allowed.has(item)) {
      return err(
        `${field}[${i}] must be one of: ${Array.from(allowed).join(', ')}`
      );
    }
    if (!seen.has(item)) {
      seen.add(item);
      result.push(item as T);
    }
  }
  return ok(result);
}

export function validateRequirements(
  value: unknown,
  field = 'requirements'
): ValidationResult<TaskRequirements> {
  if (!isRecord(value)) {
    return err(`${field} must be an object`);
  }

  const unknownKeys = Object.keys(value).filter((k) => !VALID_REQUIREMENT_KEYS.has(k));
  if (unknownKeys.length > 0) {
    return err(
      `${field} contains unknown key(s): ${unknownKeys.join(', ')}. Valid keys: ${Array.from(VALID_REQUIREMENT_KEYS).join(', ')}`
    );
  }

  const out: TaskRequirements = {};

  for (const boolKey of [
    'webgpu',
    'shaderF16',
    'wasmSimd',
    'npu',
    'requireCommand',
    'requireNativeGpu',
    'allowCloudBurst',
    'allowSoftwareWebGpu',
    'gpuExclusive'
  ] as const) {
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
    'minGpuGflops',
    'minAssetBudgetMb'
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

/**
 * Validates and normalizes an array of `8..64`-char hexadecimal cached asset
 * SHA-256 prefixes (capped at 64 entries, normalized lowercase, deduplicated).
 */
export function validateCachedAssetHashes(
  value: unknown,
  field = 'cachedAssetHashes'
): ValidationResult<string[]> {
  if (!Array.isArray(value)) {
    return err(`${field} must be an array of hex hash strings`);
  }
  if (value.length > MAX_CACHED_ASSET_HASHES) {
    return err(`${field} must not exceed ${MAX_CACHED_ASSET_HASHES} entries`);
  }

  const out: string[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < value.length; i++) {
    const raw = value[i];
    if (typeof raw !== 'string') {
      return err(`${field}[${i}] must be a string`);
    }
    const trimmed = raw.trim();
    if (!HEX_HASH_PREFIX_RE.test(trimmed)) {
      return err(
        `${field}[${i}] must be an 8..64 character hexadecimal SHA-256 prefix`
      );
    }
    const normalized = trimmed.toLowerCase();
    if (!seen.has(normalized)) {
      seen.add(normalized);
      out.push(normalized);
    }
  }

  return ok(out);
}

function validateComputeClassWeights(
  value: unknown,
  field: string
): ValidationResult<ComputeClassWeights> {
  if (!isRecord(value)) {
    return err(`${field} must be an object`);
  }
  const unknownKeys = Object.keys(value).filter(
    (k) => !VALID_COMPUTE_CLASS_WEIGHT_KEYS.has(k)
  );
  if (unknownKeys.length > 0) {
    return err(
      `${field} contains unknown key(s): ${unknownKeys.join(', ')}. Valid keys: ${Array.from(VALID_COMPUTE_CLASS_WEIGHT_KEYS).join(', ')}`
    );
  }

  const out: ComputeClassWeights = {};
  for (const key of [
    'nativeGpu',
    'webgpu',
    'npu',
    'wasmSimd',
    'nativeCpu',
    'browserCpu'
  ] as const) {
    if (value[key] !== undefined) {
      if (
        !isFiniteNumber(value[key]) ||
        (value[key] as number) < 0 ||
        (value[key] as number) > MAX_CLASS_WEIGHT
      ) {
        return err(
          `${field}.${key} must be a finite number between 0 and ${MAX_CLASS_WEIGHT}`
        );
      }
      out[key] = value[key] as number;
    }
  }

  return ok(out);
}

/**
 * Validates a `SchedulingHints` object against a strict allowlist of keys.
 */
export function validateSchedulingHints(
  value: unknown,
  field = 'scheduling'
): ValidationResult<SchedulingHints> {
  if (!isRecord(value)) {
    return err(`${field} must be an object`);
  }

  const unknownKeys = Object.keys(value).filter(
    (k) => !VALID_SCHEDULING_HINT_KEYS.has(k)
  );
  if (unknownKeys.length > 0) {
    return err(
      `${field} contains unknown key(s): ${unknownKeys.join(', ')}. Valid keys: ${Array.from(VALID_SCHEDULING_HINT_KEYS).join(', ')}`
    );
  }

  const out: SchedulingHints = {};

  if (value.profile !== undefined) {
    if (typeof value.profile !== 'string' || !VALID_WORKLOAD_PROFILES.has(value.profile)) {
      return err(
        `${field}.profile must be one of: ${Array.from(VALID_WORKLOAD_PROFILES).join(', ')}`
      );
    }
    out.profile = value.profile as WorkloadProfile;
  }

  for (const boolKey of [
    'preferNative',
    'preferGpu',
    'preferCachedAssets',
    'allowFallback',
    'allowStragglerHold'
  ] as const) {
    if (value[boolKey] !== undefined) {
      if (typeof value[boolKey] !== 'boolean') {
        return err(`${field}.${boolKey} must be a boolean`);
      }
      out[boolKey] = value[boolKey];
    }
  }

  if (value.maxHoldMs !== undefined) {
    if (
      !isFiniteNumber(value.maxHoldMs) ||
      value.maxHoldMs < 0 ||
      value.maxHoldMs > MAX_HOLD_MS
    ) {
      return err(
        `${field}.maxHoldMs must be a finite number between 0 and ${MAX_HOLD_MS}`
      );
    }
    out.maxHoldMs = value.maxHoldMs;
  }

  if (value.cacheAffinityWeight !== undefined) {
    if (
      !isFiniteNumber(value.cacheAffinityWeight) ||
      value.cacheAffinityWeight < 0 ||
      value.cacheAffinityWeight > MAX_CACHE_AFFINITY_WEIGHT
    ) {
      return err(
        `${field}.cacheAffinityWeight must be a finite number between 0 and ${MAX_CACHE_AFFINITY_WEIGHT}`
      );
    }
    out.cacheAffinityWeight = value.cacheAffinityWeight;
  }

  for (const numKey of [
    'estimatedDurationMs',
    'estimatedMemoryMb'
  ] as const) {
    if (value[numKey] !== undefined) {
      if (!isFiniteNumber(value[numKey]) || (value[numKey] as number) < 0) {
        return err(`${field}.${numKey} must be a non-negative finite number`);
      }
      out[numKey] = value[numKey] as number;
    }
  }

  if (value.classWeights !== undefined) {
    const weightsRes = validateComputeClassWeights(
      value.classWeights,
      `${field}.classWeights`
    );
    if (!weightsRes.ok) {
      return weightsRes;
    }
    out.classWeights = weightsRes.value;
  }

  for (const tagField of ['preferredTags', 'avoidTags'] as const) {
    if (value[tagField] !== undefined) {
      const tagsRes = validateStringArray(value[tagField], `${field}.${tagField}`);
      if (!tagsRes.ok) {
        return tagsRes;
      }
      out[tagField] = tagsRes.value;
    }
  }

  if (value.preferredPlatforms !== undefined) {
    const platRes = validateStringArray(
      value.preferredPlatforms,
      `${field}.preferredPlatforms`
    );
    if (!platRes.ok) {
      return platRes;
    }
    out.preferredPlatforms = platRes.value.map((p) => p.toLowerCase());
  }

  if (value.preferredExecutors !== undefined) {
    const execRes = validateEnumArray<ExecutorKind>(
      value.preferredExecutors,
      VALID_EXECUTORS,
      `${field}.preferredExecutors`
    );
    if (!execRes.ok) {
      return execRes;
    }
    out.preferredExecutors = execRes.value;
  }

  return ok(out);
}

/**
 * Validates a single `TaskVariant` definition.
 */
export function validateTaskVariant(
  value: unknown,
  field = 'variant'
): ValidationResult<TaskVariant> {
  if (!isRecord(value)) {
    return err(`${field} must be an object`);
  }
  const unknownKeys = Object.keys(value).filter(
    (k) => !VALID_TASK_VARIANT_KEYS.has(k)
  );
  if (unknownKeys.length > 0) {
    return err(
      `${field} contains unknown key(s): ${unknownKeys.join(', ')}. Valid keys: ${Array.from(VALID_TASK_VARIANT_KEYS).join(', ')}`
    );
  }
  if (!isNonEmptyString(value.id)) {
    return err(`${field}.id must be a non-empty string`);
  }
  const trimmedId = value.id.trim();
  if (trimmedId.length > MAX_VARIANT_ID_LEN) {
    return err(`${field}.id must not exceed ${MAX_VARIANT_ID_LEN} characters`);
  }
  if (typeof value.executor !== 'string' || !VALID_EXECUTORS.has(value.executor)) {
    return err(
      `${field}.executor must be one of: ${Array.from(VALID_EXECUTORS).join(', ')}`
    );
  }

  const variant: TaskVariant = {
    id: trimmedId,
    executor: value.executor as ExecutorKind
  };

  if (value.label !== undefined) {
    if (!isNonEmptyString(value.label)) {
      return err(`${field}.label must be a non-empty string`);
    }
    variant.label = value.label.trim();
  }

  if (value.entrypoint !== undefined) {
    if (!isNonEmptyString(value.entrypoint)) {
      return err(`${field}.entrypoint must be a non-empty string`);
    }
    variant.entrypoint = value.entrypoint.trim();
  }

  if (value.payload !== undefined) {
    if (!isRecord(value.payload)) {
      return err(`${field}.payload must be an object`);
    }
    if (variant.executor === 'command') {
      const cmdRes = validateCommandPayload(value.payload, `${field}.payload`);
      if (!cmdRes.ok) {
        return cmdRes;
      }
    }
    variant.payload = value.payload;
  } else if (variant.executor === 'command') {
    return err(`${field}.payload.command must be a non-empty string`);
  }

  if (value.assets !== undefined) {
    const assetsRes = validateAssets(value.assets, `${field}.assets`);
    if (!assetsRes.ok) {
      return assetsRes;
    }
    variant.assets = assetsRes.value;
  }

  if (value.requirements !== undefined) {
    const reqRes = validateRequirements(value.requirements, `${field}.requirements`);
    if (!reqRes.ok) {
      return reqRes;
    }
    variant.requirements = reqRes.value;
  }

  if (value.scheduling !== undefined) {
    const schedRes = validateSchedulingHints(value.scheduling, `${field}.scheduling`);
    if (!schedRes.ok) {
      return schedRes;
    }
    variant.scheduling = schedRes.value;
  }

  if (value.speedMultiplier !== undefined) {
    if (
      !isFiniteNumber(value.speedMultiplier) ||
      value.speedMultiplier <= 0 ||
      value.speedMultiplier > MAX_SPEED_MULTIPLIER
    ) {
      return err(
        `${field}.speedMultiplier must be a positive finite number <= ${MAX_SPEED_MULTIPLIER}`
      );
    }
    variant.speedMultiplier = value.speedMultiplier;
  }

  return ok(variant);
}

/**
 * Validates an array of 1..16 `TaskVariant` entries with unique IDs.
 */
export function validateTaskVariants(
  value: unknown,
  field = 'variants'
): ValidationResult<TaskVariant[]> {
  if (!Array.isArray(value)) {
    return err(`${field} must be an array`);
  }
  if (value.length === 0 || value.length > MAX_TASK_VARIANTS) {
    return err(
      `${field} must contain between 1 and ${MAX_TASK_VARIANTS} variants`
    );
  }

  const out: TaskVariant[] = [];
  const seenIds = new Set<string>();
  for (let i = 0; i < value.length; i++) {
    const res = validateTaskVariant(value[i], `${field}[${i}]`);
    if (!res.ok) {
      return res;
    }
    if (seenIds.has(res.value.id)) {
      return err(
        `${field}[${i}].id duplicates an earlier variant id "${res.value.id}"`
      );
    }
    seenIds.add(res.value.id);
    out.push(res.value);
  }

  return ok(out);
}

function validateAssetUrl(raw: string, field: string): ValidationResult<string> {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return err(`${field} must be a non-empty string`);
  }
  if (/[\u0000-\u001f\u007f]/.test(trimmed)) {
    return err(`${field} must not contain control characters`);
  }
  if (trimmed.includes('\\')) {
    return err(`${field} must not contain backslashes`);
  }
  if (trimmed.startsWith('//')) {
    return err(`${field} must not be protocol-relative`);
  }
  const schemeMatch = /^([a-zA-Z][a-zA-Z\d+.-]*):/.exec(trimmed);
  if (schemeMatch) {
    const scheme = schemeMatch[1]!.toLowerCase();
    if (scheme !== 'http' && scheme !== 'https') {
      return err(`${field} must use http:, https:, or a relative / path`);
    }
    try {
      new URL(trimmed);
    } catch {
      return err(`${field} is not a valid URL`);
    }
    return ok(trimmed);
  }
  if (!trimmed.startsWith('/')) {
    return err(`${field} must use http:, https:, or a relative / path`);
  }
  return ok(trimmed);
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
  const urlRes = validateAssetUrl(value.url, `${field}.url`);
  if (!urlRes.ok) {
    return urlRes;
  }

  const asset: AssetRef = {
    id: value.id.trim(),
    url: urlRes.value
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
  if (value.ephemeralRamOnly !== undefined) {
    if (typeof value.ephemeralRamOnly !== 'boolean') {
      return err(`${field}.ephemeralRamOnly must be a boolean`);
    }
    asset.ephemeralRamOnly = value.ephemeralRamOnly;
  }
  if (value.encryption !== undefined) {
    if (value.encryption !== 'aes256gcm') {
      return err(`${field}.encryption must be 'aes256gcm'`);
    }
    asset.encryption = value.encryption;
  }

  return ok(asset);
}

function validateAssets(value: unknown, field: string): ValidationResult<AssetRef[]> {
  if (!Array.isArray(value)) {
    return err(`${field} must be an array`);
  }
  if (value.length > MAX_ASSETS) {
    return err(`${field} must not exceed ${MAX_ASSETS} entries`);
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

function validateCommandPayload(
  value: Record<string, unknown>,
  field: string
): ValidationResult<Record<string, unknown>> {
  if (!isNonEmptyString(value.command)) {
    return err(`${field}.command must be a non-empty string`);
  }
  if (value.args !== undefined) {
    if (!Array.isArray(value.args)) {
      return err(`${field}.args must be an array of strings`);
    }
    if (value.args.length > MAX_COMMAND_ARGS) {
      return err(`${field}.args must not exceed ${MAX_COMMAND_ARGS} entries`);
    }
    for (let i = 0; i < value.args.length; i++) {
      const arg = value.args[i];
      if (typeof arg !== 'string') {
        return err(`${field}.args[${i}] must be a string`);
      }
      if (arg.length > MAX_COMMAND_ARG_LEN) {
        return err(
          `${field}.args[${i}] must not exceed ${MAX_COMMAND_ARG_LEN} characters`
        );
      }
    }
  }
  if (value.cwd !== undefined && !isNonEmptyString(value.cwd)) {
    return err(`${field}.cwd must be a non-empty string`);
  }
  if (value.env !== undefined) {
    if (!isRecord(value.env)) {
      return err(`${field}.env must be an object`);
    }
    for (const [k, v] of Object.entries(value.env)) {
      if (FORBIDDEN_METRIC_KEYS.has(k)) {
        return err(`${field}.env key "${k}" is forbidden`);
      }
      if (typeof v !== 'string') {
        return err(`${field}.env.${k} must be a string`);
      }
    }
  }
  if (
    value.timeoutMs !== undefined &&
    (!isFiniteNumber(value.timeoutMs) ||
      value.timeoutMs <= 0 ||
      value.timeoutMs > MAX_TIMEOUT_MS)
  ) {
    return err(
      `${field}.timeoutMs must be a positive finite number <= ${MAX_TIMEOUT_MS}`
    );
  }
  if (
    value.metricPattern !== undefined &&
    !isNonEmptyString(value.metricPattern)
  ) {
    return err(`${field}.metricPattern must be a non-empty string`);
  }
  if (value.verifyOutputs !== undefined) {
    if (!Array.isArray(value.verifyOutputs)) {
      return err(`${field}.verifyOutputs must be an array of non-empty strings`);
    }
    if (value.verifyOutputs.length > MAX_VERIFY_OUTPUTS) {
      return err(
        `${field}.verifyOutputs must not exceed ${MAX_VERIFY_OUTPUTS} entries`
      );
    }
    for (let i = 0; i < value.verifyOutputs.length; i++) {
      const outputPath = value.verifyOutputs[i];
      if (!isNonEmptyString(outputPath)) {
        return err(`${field}.verifyOutputs[${i}] must be a non-empty string`);
      }
      if (outputPath.length > MAX_VERIFY_OUTPUT_LEN) {
        return err(
          `${field}.verifyOutputs[${i}] must not exceed ${MAX_VERIFY_OUTPUT_LEN} characters`
        );
      }
    }
  }
  if (
    value.requestedBackend !== undefined &&
    !isNonEmptyString(value.requestedBackend)
  ) {
    return err(`${field}.requestedBackend must be a non-empty string`);
  }
  if (
    value.scriptAsset !== undefined &&
    !isNonEmptyString(value.scriptAsset)
  ) {
    return err(`${field}.scriptAsset must be a non-empty string`);
  }
  return ok(value);
}

export function validateTaskSpec(
  value: unknown,
  field = 'task',
  hasJobDefaultVariants = false
): ValidationResult<TaskSpec> {
  if (!isRecord(value)) {
    return err(`${field} must be an object`);
  }

  let validatedVariants: TaskVariant[] | undefined;
  if (value.variants !== undefined) {
    const variantsRes = validateTaskVariants(value.variants, `${field}.variants`);
    if (!variantsRes.ok) {
      return variantsRes;
    }
    validatedVariants = variantsRes.value;
  }

  const hasVariants = validatedVariants !== undefined && validatedVariants.length > 0;

  let resolvedExecutor: ExecutorKind | undefined;
  if (value.executor === undefined) {
    if (hasVariants) {
      resolvedExecutor = validatedVariants![0]!.executor;
    } else if (!hasJobDefaultVariants) {
      return err(
        `${field}.executor must be one of: ${Array.from(VALID_EXECUTORS).join(', ')}`
      );
    }
  } else if (typeof value.executor !== 'string' || !VALID_EXECUTORS.has(value.executor)) {
    return err(
      `${field}.executor must be one of: ${Array.from(VALID_EXECUTORS).join(', ')}`
    );
  } else {
    resolvedExecutor = value.executor as ExecutorKind;
  }

  let resolvedPayload: Record<string, unknown> | undefined;
  if (value.payload === undefined) {
    if (hasVariants) {
      resolvedPayload = validatedVariants![0]!.payload ?? {};
    } else if (!hasJobDefaultVariants || resolvedExecutor === 'command') {
      return err(`${field}.payload must be an object`);
    }
  } else if (!isRecord(value.payload)) {
    return err(`${field}.payload must be an object`);
  } else {
    resolvedPayload = value.payload;
  }

  if (resolvedExecutor === 'command' && resolvedPayload !== undefined) {
    const cmdRes = validateCommandPayload(resolvedPayload, `${field}.payload`);
    if (!cmdRes.ok) {
      return cmdRes;
    }
  }

  const task: TaskSpecBase & {
    executor?: ExecutorKind;
    payload?: Record<string, unknown>;
    variants?: TaskVariant[];
  } = {};
  if (resolvedExecutor !== undefined) {
    task.executor = resolvedExecutor;
  }
  if (resolvedPayload !== undefined) {
    task.payload = resolvedPayload;
  }

  if (validatedVariants !== undefined) {
    task.variants = validatedVariants;
  }
  if (value.scheduling !== undefined) {
    const schedRes = validateSchedulingHints(value.scheduling, `${field}.scheduling`);
    if (!schedRes.ok) {
      return schedRes;
    }
    task.scheduling = schedRes.value;
  }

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
      !Number.isSafeInteger(value.maxAttempts) ||
      value.maxAttempts < 1 ||
      value.maxAttempts > MAX_ATTEMPTS
    ) {
      return err(`${field}.maxAttempts must be a safe integer between 1 and ${MAX_ATTEMPTS}`);
    }
    task.maxAttempts = value.maxAttempts;
  }
  if (value.timeoutMs !== undefined) {
    if (
      !isFiniteNumber(value.timeoutMs) ||
      value.timeoutMs < 1 ||
      value.timeoutMs > MAX_TIMEOUT_MS
    ) {
      return err(`${field}.timeoutMs must be a finite number between 1 and ${MAX_TIMEOUT_MS}`);
    }
    task.timeoutMs = value.timeoutMs;
  }

  return ok(task as TaskSpec);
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
    'gpuGflops',
    'unifiedMemoryMb',
    'maxAssetBytes'
  ] as const) {
    if (input[numKey] !== undefined) {
      if (!isFiniteNumber(input[numKey]) || (input[numKey] as number) < 0) {
        return err(`capabilities.${numKey} must be a non-negative finite number`);
      }
      out[numKey] = input[numKey] as number;
    }
  }

  if (input.nativeGpuBackends !== undefined) {
    const backendsRes = validateEnumArray<NativeGpuBackend>(
      input.nativeGpuBackends,
      VALID_NATIVE_GPU_BACKENDS,
      'capabilities.nativeGpuBackends'
    );
    if (!backendsRes.ok) {
      return backendsRes;
    }
    out.nativeGpuBackends = backendsRes.value;
  }

  if (input.mlFrameworks !== undefined) {
    const frameworksRes = validateEnumArray<MlFramework>(
      input.mlFrameworks,
      VALID_ML_FRAMEWORKS,
      'capabilities.mlFrameworks'
    );
    if (!frameworksRes.ok) {
      return frameworksRes;
    }
    out.mlFrameworks = frameworksRes.value;
  }

  if (input.commandExec !== undefined) {
    if (typeof input.commandExec !== 'boolean') {
      return err('capabilities.commandExec must be a boolean');
    }
    out.commandExec = input.commandExec;
  }

  if (input.cloudBridge !== undefined) {
    if (typeof input.cloudBridge !== 'boolean') {
      return err('capabilities.cloudBridge must be a boolean');
    }
    out.cloudBridge = input.cloudBridge;
  }

  if (input.cloudProvider !== undefined) {
    if (typeof input.cloudProvider !== 'string') {
      return err('capabilities.cloudProvider must be a string');
    }
    const trimmedProvider = input.cloudProvider.trim();
    if (trimmedProvider.length === 0) {
      return err('capabilities.cloudProvider must be a non-empty string');
    }
    if (trimmedProvider.length > 64) {
      return err('capabilities.cloudProvider must not exceed 64 characters');
    }
    out.cloudProvider = trimmedProvider;
  }

  if (input.bf16 !== undefined) {
    if (typeof input.bf16 !== 'boolean') {
      return err('capabilities.bf16 must be a boolean');
    }
    out.bf16 = input.bf16;
  }

  if (input.workerVersion !== undefined) {
    if (typeof input.workerVersion !== 'string') {
      return err('capabilities.workerVersion must be a string');
    }
    const trimmedVersion = input.workerVersion.trim();
    if (trimmedVersion.length > 64) {
      return err('capabilities.workerVersion must not exceed 64 characters');
    }
    if (trimmedVersion.length > 0) {
      out.workerVersion = trimmedVersion;
    }
  }

  if (input.python !== undefined) {
    if (!isRecord(input.python)) {
      return err('capabilities.python must be an object');
    }
    if (!isNonEmptyString(input.python.path)) {
      return err('capabilities.python.path must be a non-empty string');
    }
    const py: NonNullable<DeviceCapabilities['python']> = {
      path: input.python.path.trim()
    };
    if (input.python.version !== undefined) {
      if (typeof input.python.version !== 'string') {
        return err('capabilities.python.version must be a string');
      }
      const trimmedPyVer = input.python.version.trim();
      if (trimmedPyVer.length > 0) {
        py.version = trimmedPyVer;
      }
    }
    if (input.python.packages !== undefined) {
      if (!isRecord(input.python.packages)) {
        return err('capabilities.python.packages must be an object');
      }
      const packages: Record<string, string | boolean> = {};
      for (const [k, v] of Object.entries(input.python.packages)) {
        if (FORBIDDEN_METRIC_KEYS.has(k)) {
          return err(`capabilities.python.packages key "${k}" is forbidden`);
        }
        if (typeof v !== 'string' && typeof v !== 'boolean') {
          return err(
            `capabilities.python.packages.${k} must be a string or boolean`
          );
        }
        packages[k] = typeof v === 'string' ? v.trim() : v;
      }
      py.packages = packages;
    }
    out.python = py;
  }

  if (input.cachedAssetHashes !== undefined) {
    const hashesRes = validateCachedAssetHashes(
      input.cachedAssetHashes,
      'capabilities.cachedAssetHashes'
    );
    if (!hashesRes.ok) {
      return hashesRes;
    }
    out.cachedAssetHashes = hashesRes.value;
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
  if (input.tasks.length > MAX_JOB_TASKS) {
    return err(`job.tasks must not exceed ${MAX_JOB_TASKS} entries`);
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
  if (input.owner !== undefined) {
    if (typeof input.owner !== 'string') {
      return err('job.owner must be a string');
    }
    const trimmedOwner = input.owner.trim();
    if (trimmedOwner.length === 0) {
      return err('job.owner must be a non-empty string');
    }
    if (trimmedOwner.length > MAX_JOB_OWNER_LEN) {
      return err(`job.owner must be <= ${MAX_JOB_OWNER_LEN} characters`);
    }
    job.owner = trimmedOwner;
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
  if (input.defaultScheduling !== undefined) {
    const schedRes = validateSchedulingHints(
      input.defaultScheduling,
      'job.defaultScheduling'
    );
    if (!schedRes.ok) {
      return schedRes;
    }
    job.defaultScheduling = schedRes.value;
  }
  if (input.defaultVariants !== undefined) {
    const variantsRes = validateTaskVariants(
      input.defaultVariants,
      'job.defaultVariants'
    );
    if (!variantsRes.ok) {
      return variantsRes;
    }
    job.defaultVariants = variantsRes.value;
  }
  if (input.priority !== undefined) {
    if (!isFiniteNumber(input.priority)) {
      return err('job.priority must be a finite number');
    }
    job.priority = input.priority;
  }
  if (input.dependsOn !== undefined) {
    if (!Array.isArray(input.dependsOn)) {
      return err('job.dependsOn must be an array of non-empty strings');
    }
    if (input.dependsOn.length > MAX_JOB_DEPENDS_ON) {
      return err(`job.dependsOn must not exceed ${MAX_JOB_DEPENDS_ON} entries`);
    }
    const deps: string[] = [];
    const seenDeps = new Set<string>();
    for (let i = 0; i < input.dependsOn.length; i++) {
      const dep = input.dependsOn[i];
      if (!isNonEmptyString(dep)) {
        return err(`job.dependsOn[${i}] must be a non-empty string`);
      }
      const trimmedDep = dep.trim();
      if (job.id !== undefined && trimmedDep === job.id) {
        return err(`job.dependsOn[${i}] cannot reference the job itself ("${job.id}")`);
      }
      if (!seenDeps.has(trimmedDep)) {
        seenDeps.add(trimmedDep);
        deps.push(trimmedDep);
      }
    }
    job.dependsOn = deps;
  }

  const hasJobDefaultVariants =
    job.defaultVariants !== undefined && job.defaultVariants.length > 0;
  const seenTaskIds = new Set<string>();
  for (let i = 0; i < input.tasks.length; i++) {
    const taskRes = validateTaskSpec(
      input.tasks[i],
      `job.tasks[${i}]`,
      hasJobDefaultVariants
    );
    if (!taskRes.ok) {
      return taskRes;
    }
    if (taskRes.value.id !== undefined) {
      if (seenTaskIds.has(taskRes.value.id)) {
        return err(
          `job.tasks[${i}].id duplicates an earlier task id "${taskRes.value.id}"`
        );
      }
      seenTaskIds.add(taskRes.value.id);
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
  if (!('result' in input) || input.result === undefined) {
    return err('submission.result is required');
  }

  const out: TaskResultSubmission = {
    workerId: input.workerId.trim(),
    leaseToken: input.leaseToken.trim(),
    result: input.result
  };

  if (input.taskId !== undefined) {
    if (!isNonEmptyString(input.taskId)) {
      return err('submission.taskId must be a non-empty string');
    }
    out.taskId = input.taskId.trim();
  }

  if (input.durationMs !== undefined) {
    if (
      !isFiniteNumber(input.durationMs) ||
      input.durationMs < 0 ||
      input.durationMs > MAX_DURATION_MS
    ) {
      return err(
        `submission.durationMs must be a finite number between 0 and ${MAX_DURATION_MS}`
      );
    }
    out.durationMs = input.durationMs;
  }

  if (input.metrics !== undefined) {
    if (!isRecord(input.metrics)) {
      return err('submission.metrics must be an object');
    }
    const entries = Object.entries(input.metrics);
    if (entries.length > MAX_METRICS_KEYS) {
      return err(`submission.metrics must not exceed ${MAX_METRICS_KEYS} entries`);
    }
    const metrics: Record<string, number> = {};
    for (const [k, v] of entries) {
      if (FORBIDDEN_METRIC_KEYS.has(k)) {
        return err(`submission.metrics key "${k}" is forbidden`);
      }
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

  if (input.taskId !== undefined) {
    if (!isNonEmptyString(input.taskId)) {
      return err('failure.taskId must be a non-empty string');
    }
    out.taskId = input.taskId.trim();
  }

  if (input.retryable !== undefined) {
    if (typeof input.retryable !== 'boolean') {
      return err('failure.retryable must be a boolean');
    }
    out.retryable = input.retryable;
  }
  if (input.durationMs !== undefined) {
    if (
      !isFiniteNumber(input.durationMs) ||
      input.durationMs < 0 ||
      input.durationMs > MAX_DURATION_MS
    ) {
      return err(
        `failure.durationMs must be a finite number between 0 and ${MAX_DURATION_MS}`
      );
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

/**
 * Validates a worker task checkpoint submission payload.
 */
export function validateCheckpointSubmission(
  input: unknown
): ValidationResult<TaskCheckpointSubmission> {
  if (!isRecord(input)) {
    return err('checkpoint must be an object');
  }
  if (!isNonEmptyString(input.workerId)) {
    return err('checkpoint.workerId must be a non-empty string');
  }
  if (!isNonEmptyString(input.leaseToken)) {
    return err('checkpoint.leaseToken must be a non-empty string');
  }
  if (
    !isFiniteNumber(input.seq) ||
    !Number.isSafeInteger(input.seq) ||
    input.seq < 1 ||
    input.seq >= Number.MAX_SAFE_INTEGER
  ) {
    return err('checkpoint.seq must be a safe integer in [1, MAX_SAFE_INTEGER - 1]');
  }
  if (
    !isFiniteNumber(input.progress) ||
    input.progress < 0 ||
    input.progress > 1
  ) {
    return err('checkpoint.progress must be a finite number between 0 and 1');
  }
  if (!('state' in input) || input.state === undefined) {
    return err('checkpoint.state is required');
  }

  const out: TaskCheckpointSubmission = {
    workerId: input.workerId.trim(),
    leaseToken: input.leaseToken.trim(),
    seq: input.seq,
    progress: input.progress,
    state: input.state
  };

  for (const numKey of ['unitsDone', 'unitsTotal'] as const) {
    if (input[numKey] !== undefined) {
      if (!isFiniteNumber(input[numKey]) || input[numKey] < 0) {
        return err(`checkpoint.${numKey} must be a non-negative finite number`);
      }
      out[numKey] = input[numKey];
    }
  }

  for (const strKey of ['stage', 'message'] as const) {
    if (input[strKey] !== undefined) {
      if (typeof input[strKey] !== 'string') {
        return err(`checkpoint.${strKey} must be a string`);
      }
      out[strKey] = input[strKey];
    }
  }

  return ok(out);
}

const VALID_LOG_STREAMS: ReadonlySet<string> = new Set<WorkerLogStream>([
  'stdout',
  'stderr',
  'console',
  'progress',
  'goal',
  'system'
]);

const VALID_LOG_LEVELS: ReadonlySet<string> = new Set<WorkerLogLevel>([
  'info',
  'warn',
  'error'
]);

const MAX_LIVE_LOG_ENTRIES = 500;
const MAX_LIVE_LOG_LINE_LEN = 4096;
const MAX_LIVE_TAIL_LEN = 65_536;

function validateNumericMetricsMap(
  value: unknown,
  field: string
): ValidationResult<Record<string, number>> {
  if (!isRecord(value)) {
    return err(`${field} must be an object`);
  }
  const entries = Object.entries(value);
  if (entries.length > MAX_METRICS_KEYS) {
    return err(`${field} must not exceed ${MAX_METRICS_KEYS} entries`);
  }
  const metrics: Record<string, number> = {};
  for (const [k, v] of entries) {
    if (FORBIDDEN_METRIC_KEYS.has(k)) {
      return err(`${field} key "${k}" is forbidden`);
    }
    if (!isFiniteNumber(v)) {
      return err(`${field}.${k} must be a finite number`);
    }
    metrics[k] = v;
  }
  return ok(metrics);
}

function validateLiveGpuVitals(
  input: unknown,
  field: string
): ValidationResult<LiveGpuVitals> {
  if (!isRecord(input)) {
    return err(`${field} must be an object`);
  }
  if (!isNonEmptyString(input.backend)) {
    return err(`${field}.backend must be a non-empty string`);
  }
  const out: LiveGpuVitals = {
    backend: input.backend.trim()
  };
  if (input.name !== undefined) {
    if (typeof input.name !== 'string') {
      return err(`${field}.name must be a string`);
    }
    out.name = input.name.trim();
  }
  if (input.gpuUtilPct !== undefined) {
    if (!isFiniteNumber(input.gpuUtilPct) || input.gpuUtilPct < 0 || input.gpuUtilPct > 100) {
      return err(`${field}.gpuUtilPct must be a finite number between 0 and 100`);
    }
    out.gpuUtilPct = input.gpuUtilPct;
  }
  for (const numKey of ['vramUsedMb', 'vramTotalMb', 'unifiedMemoryMb'] as const) {
    if (input[numKey] !== undefined) {
      if (!isFiniteNumber(input[numKey]) || input[numKey] < 0) {
        return err(`${field}.${numKey} must be a non-negative finite number`);
      }
      out[numKey] = input[numKey];
    }
  }
  if (input.memoryPressure !== undefined) {
    if (typeof input.memoryPressure !== 'string') {
      return err(`${field}.memoryPressure must be a string`);
    }
    out.memoryPressure = input.memoryPressure.trim();
  }
  return ok(out);
}

function validateLiveChildProcessVitals(
  input: unknown,
  field: string
): ValidationResult<LiveChildProcessVitals> {
  if (!isRecord(input)) {
    return err(`${field} must be an object`);
  }
  const out: LiveChildProcessVitals = {};
  if (input.pid !== undefined) {
    if (!isFiniteNumber(input.pid) || !Number.isSafeInteger(input.pid) || input.pid < 1) {
      return err(`${field}.pid must be a positive safe integer`);
    }
    out.pid = input.pid;
  }
  if (input.command !== undefined) {
    if (typeof input.command !== 'string') {
      return err(`${field}.command must be a string`);
    }
    out.command = input.command;
  }
  for (const numKey of ['rssMb', 'cpuPct'] as const) {
    if (input[numKey] !== undefined) {
      if (!isFiniteNumber(input[numKey]) || input[numKey] < 0) {
        return err(`${field}.${numKey} must be a non-negative finite number`);
      }
      out[numKey] = input[numKey];
    }
  }
  return ok(out);
}

function validateWorkerLogEntries(
  input: unknown,
  field: string
): ValidationResult<WorkerLogEntry[]> {
  if (!Array.isArray(input)) {
    return err(`${field} must be an array`);
  }
  if (input.length > MAX_LIVE_LOG_ENTRIES) {
    return err(`${field} must not exceed ${MAX_LIVE_LOG_ENTRIES} entries`);
  }
  const out: WorkerLogEntry[] = [];
  for (let i = 0; i < input.length; i++) {
    const item = input[i];
    if (!isRecord(item)) {
      return err(`${field}[${i}] must be an object`);
    }
    if (!isFiniteNumber(item.ts) || item.ts < 0) {
      return err(`${field}[${i}].ts must be a non-negative finite number`);
    }
    if (typeof item.stream !== 'string' || !VALID_LOG_STREAMS.has(item.stream)) {
      return err(
        `${field}[${i}].stream must be one of: ${Array.from(VALID_LOG_STREAMS).join(', ')}`
      );
    }
    if (typeof item.level !== 'string' || !VALID_LOG_LEVELS.has(item.level)) {
      return err(
        `${field}[${i}].level must be one of: ${Array.from(VALID_LOG_LEVELS).join(', ')}`
      );
    }
    if (typeof item.line !== 'string') {
      return err(`${field}[${i}].line must be a string`);
    }
    const line =
      item.line.length > MAX_LIVE_LOG_LINE_LEN
        ? item.line.slice(0, MAX_LIVE_LOG_LINE_LEN)
        : item.line;
    const entry: WorkerLogEntry = {
      ts: item.ts,
      stream: item.stream as WorkerLogStream,
      level: item.level as WorkerLogLevel,
      line
    };
    if (item.taskId !== undefined) {
      if (typeof item.taskId !== 'string') {
        return err(`${field}[${i}].taskId must be a string`);
      }
      if (item.taskId.trim().length > 0) {
        entry.taskId = item.taskId.trim();
      }
    }
    out.push(entry);
  }
  return ok(out);
}

/**
 * Validates a worker runner performance telemetry payload.
 */
export function validateRunnerTelemetry(
  input: unknown
): ValidationResult<RunnerPerformanceTelemetry> {
  if (!isRecord(input)) {
    return err('telemetry must be an object');
  }
  if (!isFiniteNumber(input.sampledAt) || input.sampledAt < 0) {
    return err('telemetry.sampledAt must be a non-negative finite number');
  }
  if (
    !isFiniteNumber(input.activeLanes) ||
    !Number.isSafeInteger(input.activeLanes) ||
    input.activeLanes < 0
  ) {
    return err('telemetry.activeLanes must be a non-negative safe integer');
  }
  if (
    !isFiniteNumber(input.maxLanes) ||
    !Number.isSafeInteger(input.maxLanes) ||
    input.maxLanes < 0
  ) {
    return err('telemetry.maxLanes must be a non-negative safe integer');
  }
  if (!isFiniteNumber(input.tasksPerMin) || input.tasksPerMin < 0) {
    return err('telemetry.tasksPerMin must be a non-negative finite number');
  }
  if (!isFiniteNumber(input.avgTaskMs) || input.avgTaskMs < 0) {
    return err('telemetry.avgTaskMs must be a non-negative finite number');
  }
  if (
    typeof input.connectionState !== 'string' ||
    !VALID_CONNECTION_STATES.has(input.connectionState)
  ) {
    return err(
      `telemetry.connectionState must be one of: ${Array.from(VALID_CONNECTION_STATES).join(', ')}`
    );
  }

  const out: RunnerPerformanceTelemetry = {
    sampledAt: input.sampledAt,
    activeLanes: input.activeLanes,
    maxLanes: input.maxLanes,
    tasksPerMin: input.tasksPerMin,
    avgTaskMs: input.avgTaskMs,
    connectionState: input.connectionState as RunnerPerformanceTelemetry['connectionState']
  };

  if (input.cpuLoadPct !== undefined) {
    if (
      !isFiniteNumber(input.cpuLoadPct) ||
      input.cpuLoadPct < 0 ||
      input.cpuLoadPct > 100
    ) {
      return err('telemetry.cpuLoadPct must be a finite number between 0 and 100');
    }
    out.cpuLoadPct = input.cpuLoadPct;
  }

  for (const numKey of [
    'heapUsedMb',
    'heapTotalMb',
    'rssMb',
    'p95TaskMs',
    'networkRttMs'
  ] as const) {
    if (input[numKey] !== undefined) {
      if (!isFiniteNumber(input[numKey]) || input[numKey] < 0) {
        return err(`telemetry.${numKey} must be a non-negative finite number`);
      }
      out[numKey] = input[numKey];
    }
  }

  if (input.batteryLevel !== undefined) {
    if (
      !isFiniteNumber(input.batteryLevel) ||
      input.batteryLevel < 0 ||
      input.batteryLevel > 1
    ) {
      return err('telemetry.batteryLevel must be a finite number between 0 and 1');
    }
    out.batteryLevel = input.batteryLevel;
  }

  if (input.batteryCharging !== undefined) {
    if (typeof input.batteryCharging !== 'boolean') {
      return err('telemetry.batteryCharging must be a boolean');
    }
    out.batteryCharging = input.batteryCharging;
  }

  if (input.gpu !== undefined) {
    const gpuRes = validateLiveGpuVitals(input.gpu, 'telemetry.gpu');
    if (!gpuRes.ok) {
      return gpuRes;
    }
    out.gpu = gpuRes.value;
  }

  if (input.childProcess !== undefined) {
    const childRes = validateLiveChildProcessVitals(
      input.childProcess,
      'telemetry.childProcess'
    );
    if (!childRes.ok) {
      return childRes;
    }
    out.childProcess = childRes.value;
  }

  return ok(out);
}

/**
 * Validates a task goal telemetry payload.
 */
export function validateTaskGoalTelemetry(
  input: unknown
): ValidationResult<TaskGoalTelemetry> {
  if (!isRecord(input)) {
    return err('goal must be an object');
  }
  if (
    !isFiniteNumber(input.progress) ||
    input.progress < 0 ||
    input.progress > 1
  ) {
    return err('goal.progress must be a finite number between 0 and 1');
  }

  const out: TaskGoalTelemetry = {
    progress: input.progress
  };

  for (const numKey of [
    'unitsDone',
    'unitsTotal',
    'unitsPerSec',
    'etaMs'
  ] as const) {
    if (input[numKey] !== undefined) {
      if (!isFiniteNumber(input[numKey]) || input[numKey] < 0) {
        return err(`goal.${numKey} must be a non-negative finite number`);
      }
      out[numKey] = input[numKey];
    }
  }

  for (const strKey of ['unitLabel', 'stage', 'message'] as const) {
    if (input[strKey] !== undefined) {
      if (typeof input[strKey] !== 'string') {
        return err(`goal.${strKey} must be a string`);
      }
      out[strKey] = input[strKey];
    }
  }

  if (input.metrics !== undefined) {
    const metricsRes = validateNumericMetricsMap(input.metrics, 'goal.metrics');
    if (!metricsRes.ok) {
      return metricsRes;
    }
    out.metrics = metricsRes.value;
  }

  return ok(out);
}

/**
 * Validates an on-demand worker live telemetry pull response payload.
 */
export function validateTelemetryPullResponse(
  input: unknown
): ValidationResult<TelemetryPullResponse> {
  if (!isRecord(input)) {
    return err('telemetry pull response must be an object');
  }
  if (!isNonEmptyString(input.requestId)) {
    return err('telemetryPullResponse.requestId must be a non-empty string');
  }
  if (!isNonEmptyString(input.workerId)) {
    return err('telemetryPullResponse.workerId must be a non-empty string');
  }
  if (!isRecord(input.snapshot)) {
    return err('telemetryPullResponse.snapshot must be an object');
  }

  const snap = input.snapshot;
  if (!isNonEmptyString(snap.workerId)) {
    return err('snapshot.workerId must be a non-empty string');
  }
  if (!isFiniteNumber(snap.sampledAt) || snap.sampledAt < 0) {
    return err('snapshot.sampledAt must be a non-negative finite number');
  }
  const vitalsRes = validateRunnerTelemetry(snap.vitals);
  if (!vitalsRes.ok) {
    return vitalsRes;
  }
  const logsRes = validateWorkerLogEntries(snap.logs, 'snapshot.logs');
  if (!logsRes.ok) {
    return logsRes;
  }

  const outSnap: WorkerLiveTelemetrySnapshot = {
    workerId: snap.workerId.trim(),
    sampledAt: snap.sampledAt,
    vitals: vitalsRes.value,
    logs: logsRes.value
  };

  if (snap.activeTaskId !== undefined) {
    if (typeof snap.activeTaskId !== 'string') {
      return err('snapshot.activeTaskId must be a string');
    }
    if (snap.activeTaskId.trim().length > 0) {
      outSnap.activeTaskId = snap.activeTaskId.trim();
    }
  }

  for (const tailKey of ['stdoutTail', 'stderrTail'] as const) {
    if (snap[tailKey] !== undefined) {
      if (typeof snap[tailKey] !== 'string') {
        return err(`snapshot.${tailKey} must be a string`);
      }
      const val = snap[tailKey] as string;
      outSnap[tailKey] = val.length > MAX_LIVE_TAIL_LEN ? val.slice(-MAX_LIVE_TAIL_LEN) : val;
    }
  }

  if (snap.metrics !== undefined) {
    const metricsRes = validateNumericMetricsMap(snap.metrics, 'snapshot.metrics');
    if (!metricsRes.ok) {
      return metricsRes;
    }
    outSnap.metrics = metricsRes.value;
  }

  if (snap.goal !== undefined) {
    const goalRes = validateTaskGoalTelemetry(snap.goal);
    if (!goalRes.ok) {
      return goalRes;
    }
    outSnap.goal = goalRes.value;
  }

  if (snap.taskLogs !== undefined) {
    if (!isRecord(snap.taskLogs)) {
      return err('snapshot.taskLogs must be an object');
    }
    const taskLogs: Record<string, LiveTaskLogSnapshot> = {};
    for (const [taskKey, rawTaskLog] of Object.entries(snap.taskLogs)) {
      if (FORBIDDEN_METRIC_KEYS.has(taskKey)) {
        return err(`snapshot.taskLogs key "${taskKey}" is forbidden`);
      }
      if (!isRecord(rawTaskLog)) {
        return err(`snapshot.taskLogs.${taskKey} must be an object`);
      }
      const tLogsRes = validateWorkerLogEntries(
        rawTaskLog.logs ?? [],
        `snapshot.taskLogs.${taskKey}.logs`
      );
      if (!tLogsRes.ok) {
        return tLogsRes;
      }
      const entry: LiveTaskLogSnapshot = {
        taskId: isNonEmptyString(rawTaskLog.taskId) ? rawTaskLog.taskId.trim() : taskKey,
        logs: tLogsRes.value
      };
      for (const tailKey of ['stdoutTail', 'stderrTail'] as const) {
        if (rawTaskLog[tailKey] !== undefined) {
          if (typeof rawTaskLog[tailKey] !== 'string') {
            return err(`snapshot.taskLogs.${taskKey}.${tailKey} must be a string`);
          }
          const val = rawTaskLog[tailKey] as string;
          entry[tailKey] = val.length > MAX_LIVE_TAIL_LEN ? val.slice(-MAX_LIVE_TAIL_LEN) : val;
        }
      }
      if (rawTaskLog.metrics !== undefined) {
        const mRes = validateNumericMetricsMap(
          rawTaskLog.metrics,
          `snapshot.taskLogs.${taskKey}.metrics`
        );
        if (!mRes.ok) {
          return mRes;
        }
        entry.metrics = mRes.value;
      }
      if (rawTaskLog.goal !== undefined) {
        const gRes = validateTaskGoalTelemetry(rawTaskLog.goal);
        if (!gRes.ok) {
          return gRes;
        }
        entry.goal = gRes.value;
      }
      taskLogs[taskKey] = entry;
    }
    outSnap.taskLogs = taskLogs;
  }

  return ok({
    requestId: input.requestId.trim(),
    workerId: input.workerId.trim(),
    snapshot: outSnap
  });
}

/**
 * Validates an optional remote client reload request body.
 */
export function validateWorkerReloadRequest(
  input: unknown
): ValidationResult<WorkerReloadRequest> {
  if (!isRecord(input)) {
    return err('reload request body must be an object');
  }

  const out: WorkerReloadRequest = {};

  if (input.workerId !== undefined) {
    if (typeof input.workerId !== 'string') {
      return err('workerId must be a string');
    }
    const trimmed = input.workerId.trim();
    if (trimmed.length === 0) {
      return err('workerId must be a non-empty string');
    }
    if (trimmed.length > MAX_RELOAD_WORKER_ID_LEN) {
      return err(`workerId must be <= ${MAX_RELOAD_WORKER_ID_LEN} characters`);
    }
    out.workerId = trimmed;
  }

  if (input.reason !== undefined) {
    if (typeof input.reason !== 'string') {
      return err('reason must be a string');
    }
    const trimmed = input.reason.trim();
    if (trimmed.length > MAX_RELOAD_REASON_LEN) {
      return err(`reason must be <= ${MAX_RELOAD_REASON_LEN} characters`);
    }
    if (trimmed.length > 0) {
      out.reason = trimmed;
    }
  }

  if (input.whenIdle !== undefined) {
    if (typeof input.whenIdle !== 'boolean') {
      return err('whenIdle must be a boolean');
    }
    out.whenIdle = input.whenIdle;
  }

  if (input.mode !== undefined) {
    if (input.mode !== 'soft' && input.mode !== 'hard') {
      return err("mode must be 'soft' or 'hard'");
    }
    out.mode = input.mode;
  }

  return ok(out);
}
