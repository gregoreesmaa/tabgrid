/**
 * Shared protocol types for TabGrid.
 * Completely domain-agnostic: coordinates arbitrary compute tasks across
 * browser tabs using WebGPU, WebAssembly, JavaScript, and OPFS caching.
 */

export type ExecutorKind =
  | 'js-module'
  | 'wasm-kernel'
  | 'webgpu-compute'
  | 'onnx-runtime'
  | 'builtin-demo';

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

export type WorkerStatus = 'online' | 'busy' | 'reconnecting' | 'offline';

export interface RunnerPerformanceTelemetry {
  sampledAt: number;
  cpuLoadPct?: number;
  heapUsedMb?: number;
  heapTotalMb?: number;
  activeLanes: number;
  maxLanes: number;
  tasksPerMin: number;
  avgTaskMs: number;
  p95TaskMs?: number;
  networkRttMs?: number;
  connectionState: 'connected' | 'reconnecting' | 'disconnected';
  batteryLevel?: number;
  batteryCharging?: boolean;
}

export interface TaskGoalTelemetry {
  progress: number;
  unitsDone?: number;
  unitsTotal?: number;
  unitLabel?: string;
  unitsPerSec?: number;
  etaMs?: number;
  stage?: string;
  message?: string;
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
  /** Arbitrary user- or runtime-assigned capability tags. */
  tags: string[];
}

export interface TaskRequirements {
  webgpu?: boolean;
  shaderF16?: boolean;
  wasmSimd?: boolean;
  npu?: boolean;
  minCores?: number;
  minMemoryGb?: number;
  minBufferBytes?: number;
  minDiskBytes?: number;
  minCpuGflops?: number;
  minGpuGflops?: number;
  tags?: string[];
}

export interface AssetRef {
  id: string;
  url: string;
  sha256?: string;
  sizeBytes?: number;
  cacheKey?: string;
}

export interface TaskSpec {
  id?: string;
  key?: string;
  executor: ExecutorKind;
  entrypoint?: string;
  payload: Record<string, unknown>;
  assets?: AssetRef[];
  requirements?: TaskRequirements;
  priority?: number;
  maxAttempts?: number;
  timeoutMs?: number;
}

export interface TaskRecord {
  id: string;
  jobId: string;
  key: string;
  executor: ExecutorKind;
  entrypoint?: string;
  payload: Record<string, unknown>;
  assets: AssetRef[];
  requirements?: TaskRequirements;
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
  description?: string;
  metadata?: Record<string, unknown>;
  defaultRequirements?: TaskRequirements;
  defaultAssets?: AssetRef[];
  priority?: number;
  tasks: TaskSpec[];
}

export interface JobRecord {
  id: string;
  name: string;
  description?: string;
  metadata?: Record<string, unknown>;
  status: JobStatus;
  priority: number;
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
}

export interface WorkerReloadResponse {
  ok: true;
  workerId?: string;
  reason?: string;
  buildVersion: string;
  deliveredAt: number;
}

export interface ClusterSnapshot {
  timestamp: number;
  buildVersion?: string;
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
      data: { taskId: string; jobId: string; workerId: string; leaseExpiresAt: number };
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
      data: { workerId?: string; reason?: string; buildVersion?: string };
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
