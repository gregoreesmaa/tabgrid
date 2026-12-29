/**
 * Shared protocol types for TabGrid.
 * Completely domain-agnostic: coordinates arbitrary compute tasks across
 * browser tabs using WebGPU, WebAssembly, JavaScript, and OPFS caching.
 */

/**
 * Exit code returned by CLI workers when requesting an automatic wrapper restart
 * (e.g. after self-update or environment reload). Shared between `node_worker.ts`,
 * `/join.sh`, and `/join.ps1`.
 */
export const TABGRID_RESTART_EXIT_CODE = 75;

export type ExecutorKind =
  | 'js-module'
  | 'wasm-kernel'
  | 'webgpu-compute'
  | 'onnx-runtime'
  | 'builtin-demo'
  | 'command';

/** Alias for `ExecutorKind` representing supported task execution backends. */
export type TaskKind = ExecutorKind;

/** Alias for `ExecutorKind` used by auto-scheduling and task variants. */
export type TaskExecutor = ExecutorKind;

export type WorkloadProfile =
  | 'auto'
  | 'cpu-light'
  | 'cpu-heavy'
  | 'gpu-infer'
  | 'gpu-train'
  | 'onnx-web'
  | 'wasm-cpu'
  | 'python-ml';

export interface ComputeClassWeights {
  nativeGpu?: number;
  webgpu?: number;
  npu?: number;
  wasmSimd?: number;
  nativeCpu?: number;
  browserCpu?: number;
}

export interface SchedulingHints {
  /** High-level workload profile used to expand sensible default TaskRequirements. */
  profile?: WorkloadProfile;
  /** Prefer native/CLI workers over browser tabs when both are eligible. */
  preferNative?: boolean;
  /** Prefer hardware GPU workers over CPU-only workers even when GPU is optional. */
  preferGpu?: boolean;
  /** Prefer workers that advertise matching cached asset hashes (default true). */
  preferCachedAssets?: boolean;
  /** Optional multiplier applied to asset cache affinity bonus (default 1, >= 0). */
  cacheAffinityWeight?: number;
  /** Optional per-compute-class preference weights for scoring/routing. */
  classWeights?: ComputeClassWeights;
  /** Soft preference for workers possessing these tags (case-insensitive). */
  preferredTags?: string[];
  /** Soft penalty for workers possessing these tags (case-insensitive). */
  avoidTags?: string[];
  /** Soft preference for normalized platforms (e.g. "linux", "macos", "windows"). */
  preferredPlatforms?: string[];
  /** Preferred executor order when choosing among TaskVariants. */
  preferredExecutors?: ExecutorKind[];
  /** Whether non-preferred fallback variants/workers are permitted (default true). */
  allowFallback?: boolean;
  /** Whether slow workers may hold off claiming tail tasks while faster workers are active. */
  allowStragglerHold?: boolean;
  /** Maximum straggler hold duration in ms (finite number in [0, 3_600_000]). */
  maxHoldMs?: number;
  /** Estimated task execution duration in ms for scheduling/batching heuristics. */
  estimatedDurationMs?: number;
  /** Estimated peak memory footprint in MiB for memory-aware packing. */
  estimatedMemoryMb?: number;
}

export interface ExpandedWorkloadProfile {
  profile: WorkloadProfile;
  requirements: TaskRequirements;
  preferredExecutors: ExecutorKind[];
  classWeights: ComputeClassWeights;
  preferNative: boolean;
  preferGpu: boolean;
}

export interface TaskVariant {
  id: string;
  label?: string;
  executor: ExecutorKind;
  entrypoint?: string;
  payload?: Record<string, unknown>;
  assets?: AssetRef[];
  requirements?: TaskRequirements;
  scheduling?: SchedulingHints;
  speedMultiplier?: number;
}

export type NativeGpuBackend =
  | 'cuda'
  | 'metal'
  | 'mps'
  | 'mlx'
  | 'rocm'
  | 'directml';

export type MlFramework =
  | 'pytorch'
  | 'pytorch-cuda'
  | 'pytorch-mps'
  | 'mlx'
  | 'onnxruntime';

export type TaskStatus =
  | 'pending'
  | 'leased'
  | 'completed'
  | 'failed'
  | 'cancelled';

export type JobStatus =
  | 'pending'
  | 'running'
  | 'completed'
  | 'failed'
  | 'cancelled';

export type WorkerStatus =
  | 'online'
  | 'busy'
  | 'draining'
  | 'reconnecting'
  | 'offline';

export type WorkerLogStream =
  | 'stdout'
  | 'stderr'
  | 'console'
  | 'progress'
  | 'goal'
  | 'system';

export type WorkerLogLevel = 'info' | 'warn' | 'error';

export interface WorkerLogEntry {
  ts: number;
  stream: WorkerLogStream;
  level: WorkerLogLevel;
  line: string;
  taskId?: string;
}

export interface LiveGpuVitals {
  backend: string;
  name?: string;
  gpuUtilPct?: number;
  vramUsedMb?: number;
  vramTotalMb?: number;
  unifiedMemoryMb?: number;
  memoryPressure?: string;
}

export interface LiveChildProcessVitals {
  pid?: number;
  command?: string;
  rssMb?: number;
  cpuPct?: number;
}

export interface RunnerPerformanceTelemetry {
  sampledAt: number;
  cpuLoadPct?: number;
  heapUsedMb?: number;
  heapTotalMb?: number;
  rssMb?: number;
  activeLanes: number;
  maxLanes: number;
  tasksPerMin: number;
  avgTaskMs: number;
  p95TaskMs?: number;
  networkRttMs?: number;
  connectionState: 'connected' | 'reconnecting' | 'disconnected';
  batteryLevel?: number;
  batteryCharging?: boolean;
  gpu?: LiveGpuVitals;
  childProcess?: LiveChildProcessVitals;
}

export type LiveWorkerVitals = RunnerPerformanceTelemetry;

export interface TaskGoalTelemetry {
  progress: number;
  unitsDone?: number;
  unitsTotal?: number;
  unitLabel?: string;
  unitsPerSec?: number;
  etaMs?: number;
  stage?: string;
  message?: string;
  metrics?: Record<string, number>;
}

export interface LiveTaskLogSnapshot {
  taskId: string;
  stdoutTail?: string;
  stderrTail?: string;
  logs: WorkerLogEntry[];
  metrics?: Record<string, number>;
  goal?: TaskGoalTelemetry;
}

export interface WorkerLiveTelemetrySnapshot {
  workerId: string;
  sampledAt: number;
  activeTaskId?: string;
  vitals: LiveWorkerVitals;
  logs: WorkerLogEntry[];
  stdoutTail?: string;
  stderrTail?: string;
  metrics?: Record<string, number>;
  goal?: TaskGoalTelemetry;
  taskLogs?: Record<string, LiveTaskLogSnapshot>;
}

export interface TelemetryPullRequest {
  requestId: string;
  workerId: string;
  taskId?: string;
  requestedAt: number;
}

export interface TelemetryPullResponse {
  requestId: string;
  workerId: string;
  snapshot: WorkerLiveTelemetrySnapshot;
}

export interface TaskLiveLogsResponse {
  taskId: string;
  jobId: string;
  key: string;
  status: TaskStatus;
  workerId?: string;
  live: boolean;
  sampledAt: number;
  stdoutTail: string;
  stderrTail: string;
  logs: WorkerLogEntry[];
  metrics?: Record<string, number>;
  goal?: TaskGoalTelemetry;
  vitals?: LiveWorkerVitals;
}

export interface TaskCheckpoint {
  taskId: string;
  jobId: string;
  seq: number;
  progress: number;
  state: unknown;
  unitsDone?: number;
  unitsTotal?: number;
  stage?: string;
  message?: string;
  savedAt: number;
  workerId: string;
}

export interface TaskCheckpointSubmission {
  workerId: string;
  leaseToken: string;
  seq: number;
  progress: number;
  state: unknown;
  unitsDone?: number;
  unitsTotal?: number;
  stage?: string;
  message?: string;
}

export interface WorkerTelemetryRecord {
  id: number;
  workerId: string;
  sampledAt: number;
  telemetry: RunnerPerformanceTelemetry;
  goal?: TaskGoalTelemetry;
  activeTaskId?: string;
}

export interface DeviceCapabilities {
  /** True when WebGPU adapter acquisition succeeded. */
  webgpu: boolean;
  /** True when the WebGPU adapter supports the `shader-f16` feature. */
  shaderF16: boolean;
  /** Maximum storage/general buffer size reported by WebGPU (0 if unavailable). */
  maxBufferSize: number;
  /** True when WebAssembly SIMD instructions are supported. */
  wasmSimd: boolean;
  /** Reported logical CPU core count (navigator.hardwareConcurrency). */
  cores: number;
  /** Approximate device memory in GiB (0 if browser omits navigator.deviceMemory). */
  memoryGb: number;
  /** True when Origin Private File System (OPFS) is available. */
  opfs: boolean;
  /** True when Screen Wake Lock API is available. */
  wakeLock: boolean;
  /** Normalized OS/platform label (e.g. "windows", "macos", "linux", "android", "ios"). */
  platform: string;
  /** GPU adapter vendor string, or empty/unknown if unavailable. */
  gpuVendor: string;
  /** GPU adapter architecture/renderer string, or empty/unknown if unavailable. */
  gpuRenderer: string;
  /** True when WebNN NPU context creation succeeded. */
  npu?: boolean;
  /** Optional NPU/WebNN backend label (e.g. "webnn-npu"). */
  npuBackend?: string;
  /** Estimated browser storage (OPFS) quota in bytes (0 if unavailable). */
  diskQuotaBytes?: number;
  /** Estimated available browser storage (OPFS) in bytes (0 if unavailable). */
  diskAvailableBytes?: number;
  /** Measured CPU compute throughput in GFLOPS (from startup micro-benchmark). */
  cpuGflops?: number;
  /** Measured WebGPU compute throughput in GFLOPS (from startup micro-benchmark). */
  gpuGflops?: number;
  /** Native GPU acceleration backends detected by CLI/native workers. */
  nativeGpuBackends?: NativeGpuBackend[];
  /** Native ML frameworks installed and usable on CLI/native workers. */
  mlFrameworks?: MlFramework[];
  /** Shared/unified memory capacity in MiB (e.g. Apple Silicon unified memory). */
  unifiedMemoryMb?: number;
  /** True when the worker explicitly opts in to trusted `'command'` task execution. */
  commandExec?: boolean;
  /** True when the worker represents a cloud provider bridge requiring explicit opt-in. */
  cloudBridge?: boolean;
  /** Optional cloud provider identifier advertised by a cloud bridge worker (e.g. "colab", "kaggle", "modal"). */
  cloudProvider?: string;
  /** True when the worker supports bfloat16 (BF16) compute. */
  bf16?: boolean;
  /** Worker code or bundle version identifier (e.g. "cli-a1b2c3d4" or "ui-BI91gxr6"). */
  workerVersion?: string;
  /** Optional per-asset byte ceiling advertised by memory-constrained workers (e.g. 32 MiB on iOS/iPadOS). */
  maxAssetBytes?: number;
  /** Detected Python interpreter and installed packages on CLI/native workers. */
  python?: {
    path: string;
    version?: string;
    packages?: Record<string, string | boolean>;
  };
  /** SHA-256 hex prefixes (8..64 chars) of assets currently cached on this worker. */
  cachedAssetHashes?: string[];
  /** Arbitrary user- or runtime-assigned capability tags. */
  tags: string[];
}

export interface TaskRequirements {
  webgpu?: boolean;
  shaderF16?: boolean;
  wasmSimd?: boolean;
  npu?: boolean;
  requireCommand?: boolean;
  requireNativeGpu?: boolean;
  /** Explicitly allow (true) or forbid (false) routing to cloud bridge workers. */
  allowCloudBurst?: boolean;
  /** Allow software WebGPU renderers (e.g. SwiftShader, llvmpipe) when `webgpu: true`. */
  allowSoftwareWebGpu?: boolean;
  /** Hint/constraint requesting exclusive GPU access on the worker. */
  gpuExclusive?: boolean;
  minCores?: number;
  minMemoryGb?: number;
  minBufferBytes?: number;
  minDiskBytes?: number;
  minCpuGflops?: number;
  minGpuGflops?: number;
  /** Minimum per-asset memory budget in MiB required on the worker (checked against maxAssetBytes when set). */
  minAssetBudgetMb?: number;
  tags?: string[];
}

export interface CommandTaskPayload {
  command: string;
  args?: string[];
  cwd?: string;
  env?: Record<string, string>;
  timeoutMs?: number;
  metricPattern?: string;
  verifyOutputs?: string[];
  requestedBackend?: string;
  scriptAsset?: string;
}

export interface CommandOutputFileHash {
  path: string;
  resolvedPath: string;
  sha256: string;
  sizeBytes: number;
}

export interface CommandProvenance {
  command: string;
  args: string[];
  cwd: string;
  hostname: string;
  platform: string;
  arch: string;
  exitCode: number | null;
  signal: string | null;
  timedOut: boolean;
  aborted: boolean;
  durationMs: number;
  stdoutSha256: string;
  stderrSha256: string;
  gpuBackends: NativeGpuBackend[];
  gpuRenderer: string;
  requestedBackend: string | null;
  gitCommit: string | null;
  gitDirty: boolean | null;
  outputFileHashes: CommandOutputFileHash[];
}

export interface AssetRef {
  id: string;
  url: string;
  sha256?: string;
  sizeBytes?: number;
  cacheKey?: string;
  /** Hint that the asset must remain in volatile RAM only and never be persisted to disk. */
  ephemeralRamOnly?: boolean;
  /** Optional encryption envelope format applied to the asset payload. */
  encryption?: 'aes256gcm';
}

export interface TaskSpecBase {
  id?: string;
  key?: string;
  entrypoint?: string;
  assets?: AssetRef[];
  requirements?: TaskRequirements;
  scheduling?: SchedulingHints;
  priority?: number;
  maxAttempts?: number;
  timeoutMs?: number;
}

export type TaskSpec =
  | (TaskSpecBase & {
      executor: ExecutorKind;
      payload: Record<string, unknown>;
      variants?: TaskVariant[];
    })
  | (TaskSpecBase & {
      executor?: ExecutorKind;
      payload?: Record<string, unknown>;
      variants: [TaskVariant, ...TaskVariant[]];
    });

export interface TaskRecord {
  id: string;
  jobId: string;
  key: string;
  executor: ExecutorKind;
  entrypoint?: string;
  payload: Record<string, unknown>;
  assets: AssetRef[];
  requirements?: TaskRequirements;
  scheduling?: SchedulingHints;
  variants?: TaskVariant[];
  selectedVariantId?: string;
  status: TaskStatus;
  priority: number;
  attempts: number;
  maxAttempts: number;
  timeoutMs: number;
  workerId?: string;
  leaseToken?: string;
  leaseExpiresAt?: number;
  progress: number;
  progressMessage?: string;
  checkpoint?: TaskCheckpoint;
  goal?: TaskGoalTelemetry;
  resumedFromCheckpoint?: boolean;
  result?: unknown;
  error?: string;
  createdAt: number;
  updatedAt: number;
  startedAt?: number;
  finishedAt?: number;
  durationMs?: number;
}

export interface JobSpec {
  id?: string;
  name: string;
  owner?: string;
  description?: string;
  metadata?: Record<string, unknown>;
  defaultRequirements?: TaskRequirements;
  defaultAssets?: AssetRef[];
  defaultScheduling?: SchedulingHints;
  defaultVariants?: TaskVariant[];
  priority?: number;
  dependsOn?: string[];
  tasks: TaskSpec[];
}

export interface JobRecord {
  id: string;
  name: string;
  owner?: string;
  description?: string;
  metadata?: Record<string, unknown>;
  defaultScheduling?: SchedulingHints;
  defaultVariants?: TaskVariant[];
  status: JobStatus;
  priority: number;
  dependsOn?: string[];
  totalTasks: number;
  pendingTasks: number;
  leasedTasks: number;
  completedTasks: number;
  failedTasks: number;
  cancelledTasks: number;
  createdAt: number;
  updatedAt: number;
  finishedAt?: number;
}

export interface WorkerRecord {
  id: string;
  name?: string;
  status: WorkerStatus;
  capabilities: DeviceCapabilities;
  activeTaskId?: string;
  activeLeaseToken?: string;
  completedTasks: number;
  failedTasks: number;
  lastHeartbeatAt: number;
  connectedAt: number;
  userAgent?: string;
  telemetry?: RunnerPerformanceTelemetry;
  goal?: TaskGoalTelemetry;
}

export interface LeaseGrant {
  task: TaskRecord;
  leaseToken: string;
  leaseExpiresAt: number;
  heartbeatIntervalMs: number;
}

export interface TaskResultSubmission {
  taskId?: string;
  workerId: string;
  leaseToken: string;
  result: unknown;
  durationMs?: number;
  metrics?: Record<string, number>;
}

export interface TaskFailureSubmission {
  taskId?: string;
  workerId: string;
  leaseToken: string;
  error: string;
  retryable?: boolean;
  durationMs?: number;
}

export interface ProgressUpdate {
  workerId: string;
  leaseToken: string;
  progress: number;
  message?: string;
}

export interface WorkerHeartbeatRequest {
  capabilities?: DeviceCapabilities;
  cachedAssetHashes?: string[];
  leaseToken?: string;
  progress?: number | (Omit<ProgressUpdate, 'workerId'> & { workerId?: string });
  progressMessage?: string;
  telemetry?: RunnerPerformanceTelemetry;
  goal?: TaskGoalTelemetry;
}

export interface ClusterStats {
  onlineWorkers: number;
  busyWorkers: number;
  totalJobs: number;
  activeJobs: number;
  pendingTasks: number;
  leasedTasks: number;
  completedTasks: number;
  failedTasks: number;
  cancelledTasks: number;
}

export interface BootFailuresSummary {
  count: number;
  lastFailureAt?: number;
  lastBuildVersion?: string;
}

export type DiagnosticCategory =
  | 'boot_failure'
  | 'render_crash'
  | 'task_failed'
  | 'worker_error'
  | 'connection_lost'
  | 'connection_recovered'
  | 'uncaught_exception'
  | 'http_5xx';

export interface WorkerReloadRequest {
  workerId?: string;
  reason?: string;
  whenIdle?: boolean;
  mode?: 'soft' | 'hard';
}

export interface WorkerReloadResponse {
  ok: true;
  workerId?: string;
  reason?: string;
  whenIdle?: boolean;
  mode?: 'soft' | 'hard';
  buildVersion: string;
  uiBuildVersion?: string;
  workerBundleVersion?: string;
  deliveredAt: number;
}

export interface HealthResponse {
  ok: true;
  buildVersion: string;
  uiBuildVersion?: string;
  workerBundleVersion?: string;
  uptimeMs: number;
  now: number;
  httpsUrl?: string;
}

export interface ClusterSnapshot {
  timestamp: number;
  buildVersion?: string;
  uiBuildVersion?: string;
  workerBundleVersion?: string;
  httpsUrl?: string;
  stats: ClusterStats;
  workers: WorkerRecord[];
  jobs: JobRecord[];
  recentTasks: TaskRecord[];
}

export interface JobResultEntry {
  taskId: string;
  key: string;
  status: TaskStatus;
  executor: ExecutorKind;
  selectedVariantId?: string;
  workerId?: string;
  durationMs?: number;
  result?: unknown;
  error?: string;
  finishedAt?: number;
}

export interface JobResultsResponse {
  jobId: string;
  status: JobStatus;
  results: JobResultEntry[];
}

export type GridEvent =
  | { type: 'snapshot'; timestamp: number; data: ClusterSnapshot }
  | { type: 'worker.registered'; timestamp: number; data: WorkerRecord }
  | { type: 'worker.updated'; timestamp: number; data: WorkerRecord }
  | { type: 'worker.offline'; timestamp: number; data: { workerId: string } }
  | { type: 'job.created'; timestamp: number; data: JobRecord }
  | { type: 'job.updated'; timestamp: number; data: JobRecord }
  | {
      type: 'task.leased';
      timestamp: number;
      data: {
        taskId: string;
        jobId: string;
        workerId: string;
        leaseExpiresAt: number;
        selectedVariantId?: string;
      };
    }
  | {
      type: 'task.progress';
      timestamp: number;
      data: {
        taskId: string;
        jobId: string;
        workerId: string;
        progress: number;
        message?: string;
      };
    }
  | {
      type: 'task.checkpointed';
      timestamp: number;
      data: {
        taskId: string;
        jobId: string;
        workerId: string;
        seq: number;
        progress: number;
        unitsDone?: number;
        unitsTotal?: number;
        stage?: string;
      };
    }
  | {
      type: 'worker.telemetry';
      timestamp: number;
      data: {
        workerId: string;
        telemetry: RunnerPerformanceTelemetry;
        goal?: TaskGoalTelemetry;
        activeTaskId?: string;
      };
    }
  | {
      type: 'task.completed';
      timestamp: number;
      data: { taskId: string; jobId: string; workerId: string; durationMs?: number };
    }
  | {
      type: 'task.failed';
      timestamp: number;
      data: {
        taskId: string;
        jobId: string;
        workerId?: string;
        error: string;
        requeued: boolean;
      };
    }
  | {
      type: 'task.requeued';
      timestamp: number;
      data: { taskId: string; jobId: string; reason: string };
    }
  | {
      type: 'task.cancelled';
      timestamp: number;
      data: { taskId: string; jobId: string };
    }
  | {
      type: 'worker.reload';
      timestamp: number;
      data: {
        workerId?: string;
        reason?: string;
        whenIdle?: boolean;
        mode?: 'soft' | 'hard';
        buildVersion?: string;
        uiBuildVersion?: string;
        workerBundleVersion?: string;
      };
    }
  | {
      type: 'worker.telemetry_pull_req';
      timestamp: number;
      data: TelemetryPullRequest;
    }
  | { type: 'heartbeat'; timestamp: number; data: { ok: true } };

export interface RequirementMatchResult {
  ok: boolean;
  reasons: string[];
}

export type ValidationResult<T> =
  | { ok: true; value: T }
  | { ok: false; error: string };

export type ExecutionStatus = 'completed' | 'failed' | 'expired';

export interface ExecutionRecord {
  id: number;
  taskId: string;
  jobId: string;
  taskKey: string;
  executor: ExecutorKind;
  selectedVariantId?: string;
  workerId: string;
  workerName: string;
  platform: string;
  gpuRenderer: string;
  status: ExecutionStatus;
  attempt: number;
  startedAt: number;
  finishedAt: number;
  durationMs: number;
  error?: string;
}

export interface DeviceMetrics {
  workerId: string;
  workerName: string;
  platform: string;
  gpuRenderer: string;
  completed: number;
  failed: number;
  expired: number;
  successRate: number;
  totalComputeMs: number;
  avgMs: number;
  p50Ms: number;
  p95Ms: number;
  minMs: number;
  maxMs: number;
  tasksPerMin: number;
  shareOfWorkPct: number;
  firstSeenAt: number;
  lastActiveAt: number;
}

export interface ExecutorMetrics {
  executor: ExecutorKind;
  completed: number;
  failed: number;
  expired: number;
  avgMs: number;
  p95Ms: number;
  totalComputeMs: number;
}

export interface TimelineBucket {
  bucketStart: number;
  bucketEnd: number;
  completed: number;
  failed: number;
  expired: number;
  avgDurationMs: number;
  totalComputeMs: number;
  byWorker: Record<string, number>;
}

export interface MetricsSnapshot {
  generatedAt: number;
  since?: number;
  until?: number;
  summary: {
    totalExecutions: number;
    completed: number;
    failed: number;
    expired: number;
    successRate: number;
    totalComputeMs: number;
    avgMs: number;
    p50Ms: number;
    p95Ms: number;
    tasksPerMin: number;
  };
  devices: DeviceMetrics[];
  executors: ExecutorMetrics[];
  timeline: TimelineBucket[];
  recent: ExecutionRecord[];
  bootFailures?: BootFailuresSummary;
}
