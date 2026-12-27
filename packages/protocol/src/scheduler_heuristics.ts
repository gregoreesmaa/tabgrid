import { isGpuTask, isSoftwareGpuRenderer, matchesRequirements } from './matcher.js';
import type {
  AssetRef,
  DeviceCapabilities,
  ExecutorKind,
  RunnerPerformanceTelemetry,
  TaskGoalTelemetry,
  TaskRequirements,
  TaskSpec,
  WorkerStatus
} from './types.js';

const DEFAULT_WORK_GFLOP = 100;
const DEFAULT_GPU_GFLOPS = 100;
const SOFTWARE_GPU_FALLBACK_GFLOPS = 2.0;
const NON_SIMD_WASM_PENALTY = 0.45;
const DEFAULT_BANDWIDTH_BPS = 10 * 1024 * 1024;
const DEFAULT_STALE_HEARTBEAT_MS = 60_000;
const DEFAULT_BUSY_ETA_MS = 30_000;
const DEFAULT_STRAGGLER_FACTOR = 1.2;
const DEFAULT_MAX_HOLD_CAP_MS = 60_000;
const DEFAULT_MAX_HOLD_FRACTION = 0.5;
const DEFAULT_SPECULATIVE_MIN_ELAPSED_MS = 15_000;
const DEFAULT_SPECULATIVE_MEDIAN_FACTOR = 2.0;
const DEFAULT_SPECULATIVE_BACKUP_RATIO = 0.5;
const BINARY_SEARCH_STEPS = 32;
const MAX_TASK_ETA_MS = 86_400_000;
const MAX_SIM_CLASS_WORKER_PRODUCT = 50_000;
const HEX_HASH_PREFIX_RE = /^[0-9a-f]{8,64}$/i;

function sanitizePositive(value: number | undefined, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
    ? value
    : fallback;
}

function sanitizeMin(value: number | undefined, fallback: number, min: number): number {
  return typeof value === 'number' && Number.isFinite(value)
    ? Math.max(min, value)
    : fallback;
}

function sanitizeNowMs(value: number | undefined): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : Date.now();
}

export interface SchedulerWorkerView {
  id: string;
  name?: string;
  status: WorkerStatus;
  capabilities: DeviceCapabilities;
  lastHeartbeatAt?: number;
  activeLanes?: number;
  maxLanes?: number;
  activeTaskCount?: number;
  activeTaskEtaMs?: number;
  activeTaskIsGpuExclusive?: boolean;
  laneReadyAtMs?: readonly number[];
  cachedAssetHashes?: ReadonlySet<string> | readonly string[];
  estBandwidthBps?: number;
  networkRttMs?: number;
  telemetry?: RunnerPerformanceTelemetry;
  goal?: TaskGoalTelemetry;
  tagsSet?: ReadonlySet<string>;
}

export interface EwmaDurationStat {
  ewmaMs: number;
  sampleCount: number;
  lastUpdatedAt?: number;
  minMs?: number;
  maxMs?: number;
}

export type EwmaStatsMap =
  | ReadonlyMap<string, EwmaDurationStat>
  | Readonly<Record<string, EwmaDurationStat>>;

export interface SchedulerHeuristicOptions {
  nowMs?: number;
  staleHeartbeatMs?: number;
  defaultWorkGflop?: number;
  defaultGpuGflops?: number;
  softwareGpuFallbackGflops?: number;
  nonSimdWasmPenalty?: number;
  defaultBandwidthBps?: number;
  defaultNetworkRttMs?: number;
  defaultBusyEtaMs?: number;
  stragglerFactor?: number;
  maxHoldCapMs?: number;
  maxHoldFractionOfEta?: number;
  pendingTaskCount?: number;
  allowCommandBackup?: boolean;
  speculativeMinElapsedMs?: number;
  speculativeMedianFactor?: number;
  speculativeBackupRatio?: number;
  allowBusyWorkers?: boolean;
}

export interface StragglerHoldDecision {
  hold: boolean;
  reason: string;
  myEtaMs: number;
  fastDrainTimeMs: number;
  minFastReadyAtMs: number;
  maxHoldMs: number;
  heldForMs: number;
  fasterWorkerIds: string[];
}

export interface SpeculativeBackupCandidate {
  taskId: string;
  taskKey: string;
  originalWorkerId: string;
  backupWorkerId: string;
  elapsedMs: number;
  estimatedRemainingMs: number;
  backupEtaMs: number;
  expectedSavingsMs: number;
}

export interface SimulatedWorkerAssignment {
  taskKey: string;
  taskId?: string;
  workerId: string;
  startMs: number;
  endMs: number;
  durationMs: number;
}

export interface SimulatedStragglerHold {
  taskKey: string;
  taskId?: string;
  workerId: string;
  atMs: number;
  myEtaMs: number;
  fastDrainTimeMs: number;
  reason: string;
}

export interface MakespanPlanResult {
  fifoMakespanMs: number;
  predictedMakespanMs: number;
  speedupRatio: number;
  scheduledTaskCount: number;
  unschedulableTaskKeys: string[];
  workerAssignments: SimulatedWorkerAssignment[];
  stragglerHolds: SimulatedStragglerHold[];
  computeTimeMs: number;
}

export type SpeculativeActiveTaskInput =
  | (TaskSpec & {
      id: string;
      key?: string;
      workerId?: string;
      startedAt?: number;
      progress?: number;
      goal?: TaskGoalTelemetry;
      elapsedMs?: number;
      hasSpeculativeBackup?: boolean;
    })
  | {
      task: TaskSpec & { id: string; key?: string };
      workerId: string;
      startedAt?: number;
      elapsedMs?: number;
      progress?: number;
      goal?: TaskGoalTelemetry;
      goalEtaMs?: number;
      hasSpeculativeBackup?: boolean;
    };

export type SchedulerTaskInput = Pick<
  TaskSpec,
  'id' | 'key' | 'executor' | 'entrypoint' | 'payload' | 'assets' | 'requirements' | 'priority'
>;

/**
 * Builds the deterministic EWMA statistics lookup key for a worker, executor,
 * and workload profile.
 */
export function ewmaStatsKey(
  workerId: string,
  executor: ExecutorKind,
  profile?: string
): string {
  const cleanProfile =
    typeof profile === 'string' && profile.trim().length > 0
      ? profile.trim()
      : 'default';
  return `${workerId}::${executor}::${cleanProfile}`;
}

/**
 * Derives a compact workload profile identifier from a task spec for EWMA
 * duration grouping.
 */
export function taskProfileKey(
  task: Pick<TaskSpec, 'executor' | 'entrypoint' | 'payload'>
): string {
  const payload = task.payload as Record<string, unknown> | undefined;
  if (payload && typeof payload.profile === 'string' && payload.profile.trim().length > 0) {
    return payload.profile.trim();
  }
  if (typeof task.entrypoint === 'string' && task.entrypoint.trim().length > 0) {
    return task.entrypoint.trim();
  }
  if (
    task.executor === 'command' &&
    payload &&
    typeof payload.command === 'string' &&
    payload.command.trim().length > 0
  ) {
    return `cmd:${payload.command.trim()}`;
  }
  return 'default';
}

/**
 * Returns the concurrent execution lane capacity of a worker for a task.
 * Exclusive GPU tasks are restricted to 1 lane regardless of CPU lane count.
 */
export function workerLaneCapacity(
  view: SchedulerWorkerView,
  task: Pick<TaskSpec, 'executor' | 'requirements'>
): number {
  const configured = Math.max(
    1,
    Math.floor(view.maxLanes ?? view.telemetry?.maxLanes ?? 1)
  );
  if (task.requirements?.gpuExclusive === true) {
    return 1;
  }
  return configured;
}

/**
 * Checks whether a worker is active, heartbeat-fresh, and satisfies all
 * executor and capability requirements for a task.
 */
export function isEligibleOnlineWorker(
  view: SchedulerWorkerView,
  task: Pick<TaskSpec, 'executor' | 'requirements' | 'assets'>,
  nowMs: number,
  opts?: SchedulerHeuristicOptions
): boolean {
  if (view.status !== 'online' && view.status !== 'busy') {
    return false;
  }
  if (opts?.allowBusyWorkers === false && view.status === 'busy') {
    return false;
  }
  const staleMs = sanitizeMin(opts?.staleHeartbeatMs, DEFAULT_STALE_HEARTBEAT_MS, 0);
  if (
    typeof view.lastHeartbeatAt === 'number' &&
    Number.isFinite(view.lastHeartbeatAt) &&
    nowMs - view.lastHeartbeatAt > staleMs
  ) {
    return false;
  }
  if (task.executor === 'command' && view.capabilities.commandExec !== true) {
    return false;
  }
  if (task.executor === 'webgpu-compute' && !view.capabilities.webgpu) {
    return false;
  }
  return matchesRequirements(
    view.capabilities,
    task.requirements,
    view.tagsSet,
    task.assets
  ).ok;
}

function lookupEwmaStat(
  ewmaStats: EwmaStatsMap | undefined,
  key: string
): EwmaDurationStat | undefined {
  if (!ewmaStats) {
    return undefined;
  }
  if (ewmaStats instanceof Map) {
    return ewmaStats.get(key);
  }
  if (typeof (ewmaStats as ReadonlyMap<string, EwmaDurationStat>).get === 'function') {
    return (ewmaStats as ReadonlyMap<string, EwmaDurationStat>).get(key);
  }
  return (ewmaStats as Readonly<Record<string, EwmaDurationStat>>)[key];
}

interface CachedAssetLookup {
  exactLower: Set<string>;
  hexPrefixes: string[];
}

function buildCachedAssetLookup(
  ...sources: Array<ReadonlySet<string> | readonly string[] | undefined>
): CachedAssetLookup | undefined {
  const exactLower = new Set<string>();
  const hexPrefixes: string[] = [];
  const seenPrefixes = new Set<string>();

  for (const src of sources) {
    if (!src) {
      continue;
    }
    for (const raw of src) {
      if (typeof raw !== 'string') {
        continue;
      }
      const norm = raw.trim().toLowerCase();
      if (norm.length === 0) {
        continue;
      }
      exactLower.add(norm);
      if (HEX_HASH_PREFIX_RE.test(norm) && !seenPrefixes.has(norm)) {
        seenPrefixes.add(norm);
        hexPrefixes.push(norm);
      }
    }
  }

  if (exactLower.size === 0) {
    return undefined;
  }
  return { exactLower, hexPrefixes };
}

function isAssetCached(
  asset: AssetRef,
  lookup: CachedAssetLookup | undefined
): boolean {
  if (!lookup) {
    return false;
  }
  if (typeof asset.sha256 === 'string') {
    const normSha = asset.sha256.trim().toLowerCase();
    if (normSha.length > 0) {
      if (lookup.exactLower.has(normSha)) {
        return true;
      }
      if (HEX_HASH_PREFIX_RE.test(normSha)) {
        for (let i = 0; i < lookup.hexPrefixes.length; i++) {
          const prefix = lookup.hexPrefixes[i]!;
          if (normSha.length >= prefix.length && normSha.startsWith(prefix)) {
            return true;
          }
        }
      }
    }
  }
  if (typeof asset.cacheKey === 'string') {
    const normKey = asset.cacheKey.trim().toLowerCase();
    if (normKey.length > 0 && lookup.exactLower.has(normKey)) {
      return true;
    }
  }
  if (typeof asset.id === 'string') {
    const normId = asset.id.trim().toLowerCase();
    if (normId.length > 0 && lookup.exactLower.has(normId)) {
      return true;
    }
  }
  return false;
}

function computeEffectiveGflops(
  caps: DeviceCapabilities,
  task: Pick<TaskSpec, 'executor' | 'requirements'>,
  opts?: SchedulerHeuristicOptions
): number {
  const gpuTask = isGpuTask(task);
  if (gpuTask) {
    if (
      typeof caps.gpuGflops === 'number' &&
      Number.isFinite(caps.gpuGflops) &&
      caps.gpuGflops > 0
    ) {
      return Math.max(0.1, caps.gpuGflops);
    }
    if (isSoftwareGpuRenderer(caps.gpuRenderer)) {
      return Math.max(
        0.1,
        sanitizePositive(
          opts?.softwareGpuFallbackGflops,
          SOFTWARE_GPU_FALLBACK_GFLOPS
        )
      );
    }
    if (caps.webgpu || (caps.nativeGpuBackends?.length ?? 0) > 0) {
      return Math.max(
        0.1,
        sanitizePositive(opts?.defaultGpuGflops, DEFAULT_GPU_GFLOPS)
      );
    }
    return Math.max(
      0.1,
      sanitizePositive(
        opts?.softwareGpuFallbackGflops,
        SOFTWARE_GPU_FALLBACK_GFLOPS
      )
    );
  }

  const safeCores =
    typeof caps.cores === 'number' && Number.isFinite(caps.cores) && caps.cores > 0
      ? caps.cores
      : 1;
  let cpuGflops =
    typeof caps.cpuGflops === 'number' &&
    Number.isFinite(caps.cpuGflops) &&
    caps.cpuGflops > 0
      ? caps.cpuGflops
      : Math.max(1, safeCores) * 5;

  if (task.executor === 'wasm-kernel' && !caps.wasmSimd) {
    cpuGflops *= sanitizePositive(opts?.nonSimdWasmPenalty, NON_SIMD_WASM_PENALTY);
  }
  return Math.max(0.1, cpuGflops);
}

function readPositiveNumber(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
    ? value
    : undefined;
}

function computeWorkerRttMs(
  view: SchedulerWorkerView,
  opts?: SchedulerHeuristicOptions
): number {
  const defaultRtt = sanitizeMin(opts?.defaultNetworkRttMs, 0, 0);
  const raw =
    view.networkRttMs ?? view.telemetry?.networkRttMs ?? defaultRtt;
  return Number.isFinite(raw) && raw > 0 ? raw : 0;
}

function computeAssetPenaltyMs(
  view: SchedulerWorkerView,
  assets: readonly AssetRef[] | undefined,
  rttMs: number,
  opts?: SchedulerHeuristicOptions
): number {
  if (!assets || assets.length === 0) {
    return 0;
  }
  const cachedLookup = buildCachedAssetLookup(
    view.cachedAssetHashes,
    view.capabilities.cachedAssetHashes
  );
  let uncachedBytes = 0;
  for (let i = 0; i < assets.length; i++) {
    const asset = assets[i]!;
    if (!isAssetCached(asset, cachedLookup)) {
      const size = asset.sizeBytes;
      if (typeof size === 'number' && Number.isFinite(size) && size > 0) {
        uncachedBytes += size;
      }
    }
  }
  if (uncachedBytes <= 0) {
    return 0;
  }
  const bandwidthBps =
    readPositiveNumber(view.estBandwidthBps) ??
    sanitizePositive(opts?.defaultBandwidthBps, DEFAULT_BANDWIDTH_BPS);
  return (uncachedBytes / Math.max(1, bandwidthBps)) * 1000 + rttMs;
}

/**
 * Estimates task execution duration (ms) for a worker by combining a
 * hardware-GFLOPS cold-start prior, smooth EWMA observation blending
 * (`alpha = min(0.85, sampleCount / (sampleCount + 2))`), and uncached
 * asset transfer penalties (which stay outside steady-state EWMA).
 */
export function estimateTaskDurationMs(
  view: SchedulerWorkerView,
  task: Pick<TaskSpec, 'executor' | 'entrypoint' | 'payload' | 'assets' | 'requirements'>,
  ewmaStats?: EwmaStatsMap,
  opts?: SchedulerHeuristicOptions
): number {
  const effectiveGflops = computeEffectiveGflops(view.capabilities, task, opts);
  const payload = task.payload as Record<string, unknown> | undefined;
  const workGflop =
    readPositiveNumber(payload?.estimatedGflop) ??
    sanitizePositive(opts?.defaultWorkGflop, DEFAULT_WORK_GFLOP);
  const speedMultiplier = readPositiveNumber(payload?.speedMultiplier) ?? 1.0;
  const rttMs = computeWorkerRttMs(view, opts);

  const priorSteadyMs = (workGflop / effectiveGflops) * 1000 / speedMultiplier + rttMs;

  const key = ewmaStatsKey(view.id, task.executor ?? 'js-module', taskProfileKey(task));
  const stat = lookupEwmaStat(ewmaStats, key);

  let steadyStateMs = priorSteadyMs;
  if (
    stat &&
    Number.isFinite(stat.sampleCount) &&
    stat.sampleCount > 0 &&
    Number.isFinite(stat.ewmaMs) &&
    stat.ewmaMs >= 0
  ) {
    const alpha = Math.min(0.85, stat.sampleCount / (stat.sampleCount + 2));
    steadyStateMs = alpha * stat.ewmaMs + (1 - alpha) * priorSteadyMs;
  }

  const assetPenaltyMs = computeAssetPenaltyMs(view, task.assets, rttMs, opts);
  const totalMs = steadyStateMs + assetPenaltyMs;
  return Number.isFinite(totalMs) ? Math.max(1, totalMs) : MAX_TASK_ETA_MS;
}

function getWorkerLaneReadyTimes(
  view: SchedulerWorkerView,
  task: Pick<TaskSpec, 'executor' | 'requirements'>,
  opts?: SchedulerHeuristicOptions
): number[] {
  const capacity = workerLaneCapacity(view, task);
  const defaultBusyEta =
    view.activeTaskEtaMs ??
    view.goal?.etaMs ??
    (view.telemetry?.avgTaskMs && view.telemetry.avgTaskMs > 0
      ? view.telemetry.avgTaskMs
      : undefined) ??
    sanitizeMin(opts?.defaultBusyEtaMs, DEFAULT_BUSY_ETA_MS, 0);
  const clampedBusyEta = Number.isFinite(defaultBusyEta)
    ? Math.min(MAX_TASK_ETA_MS, Math.max(0, defaultBusyEta))
    : 0;

  if (view.activeTaskIsGpuExclusive && isGpuTask(task)) {
    const out: number[] = [];
    for (let i = 0; i < capacity; i++) {
      out.push(clampedBusyEta);
    }
    return out;
  }

  if (view.laneReadyAtMs && view.laneReadyAtMs.length > 0) {
    const sorted = view.laneReadyAtMs
      .map((x) =>
        Number.isFinite(x) && x > 0 ? Math.min(MAX_TASK_ETA_MS, x) : 0
      )
      .sort((a, b) => a - b);
    const out: number[] = [];
    const freePad = Math.max(0, capacity - sorted.length);
    for (let i = 0; i < freePad; i++) {
      out.push(0);
    }
    for (let i = 0; i < sorted.length && out.length < capacity; i++) {
      out.push(sorted[i]!);
    }
    return out;
  }

  const rawActive =
    view.activeLanes ??
    view.activeTaskCount ??
    view.telemetry?.activeLanes ??
    (view.status === 'busy' ? capacity : 0);
  const busyCount = Math.min(capacity, Math.max(0, Math.floor(rawActive)));
  const freeCount = capacity - busyCount;
  const out: number[] = [];
  for (let i = 0; i < freeCount; i++) {
    out.push(0);
  }
  for (let i = 0; i < busyCount; i++) {
    out.push(clampedBusyEta);
  }
  return out;
}

interface FastLane {
  readyAt: number;
  eta: number;
}

function solveParallelDrainTimeMs(lanes: readonly FastLane[], pendingCount: number): number {
  const n = Number.isFinite(pendingCount) ? Math.max(1, Math.floor(pendingCount)) : 1;
  let lo = Infinity;
  let hi = Infinity;
  for (let i = 0; i < lanes.length; i++) {
    const lane = lanes[i]!;
    const safeReady = Number.isFinite(lane.readyAt) && lane.readyAt > 0 ? lane.readyAt : 0;
    const safeEta = Number.isFinite(lane.eta) && lane.eta > 0 ? lane.eta : 1;
    if (safeReady < lo) {
      lo = safeReady;
    }
    const singleLaneTime = safeReady + n * safeEta;
    if (singleLaneTime < hi) {
      hi = singleLaneTime;
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
    return Infinity;
  }
  for (let step = 0; step < BINARY_SEARCH_STEPS; step++) {
    const mid = lo + (hi - lo) / 2;
    let completed = 0;
    for (let i = 0; i < lanes.length; i++) {
      const lane = lanes[i]!;
      const safeReady = Number.isFinite(lane.readyAt) && lane.readyAt > 0 ? lane.readyAt : 0;
      const safeEta = Number.isFinite(lane.eta) && lane.eta > 0 ? lane.eta : 1;
      if (mid > safeReady) {
        completed += Math.floor((mid - safeReady) / safeEta);
        if (completed >= n) {
          break;
        }
      }
    }
    if (completed >= n) {
      hi = mid;
    } else {
      lo = mid;
    }
  }
  return hi;
}

/**
 * Decides whether `claimingView` should hold off claiming `task` so faster
 * workers can finish the remaining queue sooner, subject to a starvation guard
 * and busy-worker bypass.
 */
export function shouldHoldForFasterWorker(
  claimingView: SchedulerWorkerView,
  task: SchedulerTaskInput,
  allActiveWorkers: readonly SchedulerWorkerView[],
  pendingTaskCount: number,
  ewmaStats?: EwmaStatsMap,
  opts?: SchedulerHeuristicOptions,
  heldSinceMs?: number
): StragglerHoldDecision {
  const myEtaMs = estimateTaskDurationMs(claimingView, task, ewmaStats, opts);
  const maxHoldCapMs = sanitizeMin(opts?.maxHoldCapMs, DEFAULT_MAX_HOLD_CAP_MS, 0);
  const maxHoldFraction = sanitizeMin(
    opts?.maxHoldFractionOfEta,
    DEFAULT_MAX_HOLD_FRACTION,
    0
  );
  const maxHoldMs = Math.max(0, Math.min(maxHoldCapMs, myEtaMs * maxHoldFraction));
  const stragglerFactor = sanitizeMin(
    opts?.stragglerFactor,
    DEFAULT_STRAGGLER_FACTOR,
    1
  );
  const effectiveNowMs = sanitizeNowMs(opts?.nowMs);
  const heldForMs =
    heldSinceMs !== undefined && Number.isFinite(heldSinceMs)
      ? Math.max(0, effectiveNowMs - heldSinceMs)
      : 0;

  if (!Number.isFinite(pendingTaskCount) || pendingTaskCount <= 0) {
    return {
      hold: false,
      reason: 'no_pending_tasks',
      myEtaMs,
      fastDrainTimeMs: 0,
      minFastReadyAtMs: Infinity,
      maxHoldMs,
      heldForMs,
      fasterWorkerIds: []
    };
  }

  if (maxHoldMs <= 0) {
    return {
      hold: false,
      reason: 'max_hold_disabled',
      myEtaMs,
      fastDrainTimeMs: 0,
      minFastReadyAtMs: Infinity,
      maxHoldMs: 0,
      heldForMs,
      fasterWorkerIds: []
    };
  }

  if (heldSinceMs !== undefined && heldForMs >= maxHoldMs) {
    return {
      hold: false,
      reason: 'starvation_guard_released',
      myEtaMs,
      fastDrainTimeMs: 0,
      minFastReadyAtMs: 0,
      maxHoldMs,
      heldForMs,
      fasterWorkerIds: []
    };
  }

  const fastLanes: FastLane[] = [];
  const fasterWorkerIds: string[] = [];
  let minFastReadyAtMs = Infinity;

  for (let i = 0; i < allActiveWorkers.length; i++) {
    const w = allActiveWorkers[i]!;
    if (w.id === claimingView.id) {
      continue;
    }
    if (!isEligibleOnlineWorker(w, task, effectiveNowMs, opts)) {
      continue;
    }
    const wEta = estimateTaskDurationMs(w, task, ewmaStats, opts);
    if (wEta >= myEtaMs) {
      continue;
    }
    fasterWorkerIds.push(w.id);
    const laneReady = getWorkerLaneReadyTimes(w, task, opts);
    for (let l = 0; l < laneReady.length; l++) {
      const readyAt = laneReady[l]!;
      if (readyAt < minFastReadyAtMs) {
        minFastReadyAtMs = readyAt;
      }
      fastLanes.push({ readyAt, eta: wEta });
    }
  }

  if (fastLanes.length === 0) {
    return {
      hold: false,
      reason: 'no_faster_worker',
      myEtaMs,
      fastDrainTimeMs: myEtaMs,
      minFastReadyAtMs: Infinity,
      maxHoldMs,
      heldForMs,
      fasterWorkerIds
    };
  }

  if (minFastReadyAtMs > maxHoldMs) {
    return {
      hold: false,
      reason: 'faster_workers_busy_beyond_max_hold',
      myEtaMs,
      fastDrainTimeMs: minFastReadyAtMs,
      minFastReadyAtMs,
      maxHoldMs,
      heldForMs,
      fasterWorkerIds
    };
  }

  const n = Math.max(1, Math.floor(pendingTaskCount));
  const fastDrainTimeMs = solveParallelDrainTimeMs(fastLanes, n);
  const hold =
    Number.isFinite(fastDrainTimeMs) && myEtaMs > fastDrainTimeMs * stragglerFactor;

  return {
    hold,
    reason: hold ? 'straggler_hold_for_faster_pool' : 'worker_needed_for_queue_drain',
    myEtaMs,
    fastDrainTimeMs,
    minFastReadyAtMs,
    maxHoldMs,
    heldForMs,
    fasterWorkerIds
  };
}

function computeMedian(values: readonly number[]): number {
  const clean: number[] = [];
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!;
    if (Number.isFinite(v) && v >= 0) {
      clean.push(v);
    }
  }
  if (clean.length === 0) {
    return 0;
  }
  clean.sort((a, b) => a - b);
  const mid = Math.floor(clean.length / 2);
  if (clean.length % 2 === 1) {
    return clean[mid]!;
  }
  return (clean[mid - 1]! + clean[mid]!) / 2;
}

function hasImmediateIdleLane(
  view: SchedulerWorkerView,
  task: Pick<TaskSpec, 'executor' | 'requirements'>,
  opts?: SchedulerHeuristicOptions
): boolean {
  if (view.status !== 'online') {
    return false;
  }
  if (view.activeTaskIsGpuExclusive && isGpuTask(task)) {
    return false;
  }
  const laneReady = getWorkerLaneReadyTimes(view, task, opts);
  for (let i = 0; i < laneReady.length; i++) {
    if (laneReady[i]! <= 0) {
      return true;
    }
  }
  return false;
}

interface NormalizedActiveTask {
  task: TaskSpec & { id: string; key?: string };
  workerId: string;
  elapsedMs: number;
  progress?: number;
  goalEtaMs?: number;
  hasSpeculativeBackup: boolean;
}

function normalizeActiveTask(
  item: SpeculativeActiveTaskInput,
  nowMs: number
): NormalizedActiveTask | null {
  if ('task' in item && item.task) {
    const elapsedMs =
      item.elapsedMs ??
      (item.startedAt !== undefined ? Math.max(0, nowMs - item.startedAt) : 0);
    return {
      task: item.task,
      workerId: item.workerId,
      elapsedMs,
      progress: item.progress,
      goalEtaMs: item.goalEtaMs ?? item.goal?.etaMs,
      hasSpeculativeBackup: item.hasSpeculativeBackup === true
    };
  }
  const flat = item as TaskSpec & {
    id: string;
    key?: string;
    workerId?: string;
    startedAt?: number;
    progress?: number;
    goal?: TaskGoalTelemetry;
    elapsedMs?: number;
    hasSpeculativeBackup?: boolean;
  };
  if (!flat.workerId) {
    return null;
  }
  const elapsedMs =
    flat.elapsedMs ??
    (flat.startedAt !== undefined ? Math.max(0, nowMs - flat.startedAt) : 0);
  return {
    task: flat,
    workerId: flat.workerId,
    elapsedMs,
    progress: flat.progress,
    goalEtaMs: flat.goal?.etaMs,
    hasSpeculativeBackup: flat.hasSpeculativeBackup === true
  };
}

/**
 * Finds the highest-savings speculative tail backup candidate when no pending
 * tasks remain and an active non-side-effecting task is stalled beyond
 * `max(15_000, 2.0 * medianCompletedMs)`.
 */
export function findSpeculativeBackupCandidate(
  activeTasks: readonly SpeculativeActiveTaskInput[],
  allActiveWorkers: readonly SchedulerWorkerView[],
  completedDurationsMs: readonly number[],
  ewmaStats?: EwmaStatsMap,
  opts?: SchedulerHeuristicOptions
): SpeculativeBackupCandidate | null {
  const pendingCount = sanitizeMin(opts?.pendingTaskCount, 0, 0);
  if (pendingCount > 0 || activeTasks.length === 0) {
    return null;
  }

  const nowMs = sanitizeNowMs(opts?.nowMs);
  const medianCompletedMs = computeMedian(completedDurationsMs);
  const minElapsed = sanitizeMin(
    opts?.speculativeMinElapsedMs,
    DEFAULT_SPECULATIVE_MIN_ELAPSED_MS,
    0
  );
  const medianFactor = sanitizeMin(
    opts?.speculativeMedianFactor,
    DEFAULT_SPECULATIVE_MEDIAN_FACTOR,
    0
  );
  const stallThresholdMs = Math.max(minElapsed, medianFactor * medianCompletedMs);
  const backupRatio = sanitizePositive(
    opts?.speculativeBackupRatio,
    DEFAULT_SPECULATIVE_BACKUP_RATIO
  );
  const allowCommandBackup = opts?.allowCommandBackup === true;

  const workersById = new Map<string, SchedulerWorkerView>();
  for (let i = 0; i < allActiveWorkers.length; i++) {
    const w = allActiveWorkers[i]!;
    workersById.set(w.id, w);
  }

  let best: SpeculativeBackupCandidate | null = null;

  for (let i = 0; i < activeTasks.length; i++) {
    const normalized = normalizeActiveTask(activeTasks[i]!, nowMs);
    if (!normalized || normalized.hasSpeculativeBackup) {
      continue;
    }
    const { task, workerId, elapsedMs, progress, goalEtaMs } = normalized;
    if (elapsedMs <= stallThresholdMs) {
      continue;
    }
    const payload = task.payload as Record<string, unknown> | undefined;
    if (
      task.executor === 'command' &&
      !allowCommandBackup &&
      payload?.idempotent !== true
    ) {
      continue;
    }

    let estimatedRemainingMs: number;
    if (goalEtaMs !== undefined && Number.isFinite(goalEtaMs) && goalEtaMs >= 0) {
      estimatedRemainingMs = goalEtaMs;
    } else {
      const origWorker = workersById.get(workerId);
      const origEta = origWorker
        ? estimateTaskDurationMs(origWorker, task, ewmaStats, opts)
        : Math.max(elapsedMs * 2, stallThresholdMs);
      const remByPrior = origEta - elapsedMs;
      if (
        progress !== undefined &&
        Number.isFinite(progress) &&
        progress > 0.02 &&
        progress < 1
      ) {
        const remByProgress = elapsedMs * ((1 - progress) / progress);
        estimatedRemainingMs = Math.max(remByPrior, remByProgress);
      } else {
        estimatedRemainingMs = Math.max(remByPrior, elapsedMs);
      }
    }

    if (estimatedRemainingMs <= 0) {
      continue;
    }

    for (let j = 0; j < allActiveWorkers.length; j++) {
      const candidate = allActiveWorkers[j]!;
      if (candidate.id === workerId) {
        continue;
      }
      if (!isEligibleOnlineWorker(candidate, task, nowMs, opts)) {
        continue;
      }
      if (!hasImmediateIdleLane(candidate, task, opts)) {
        continue;
      }
      const backupEtaMs = estimateTaskDurationMs(candidate, task, ewmaStats, opts);
      if (backupEtaMs < backupRatio * estimatedRemainingMs) {
        const expectedSavingsMs = estimatedRemainingMs - backupEtaMs;
        if (!best || expectedSavingsMs > best.expectedSavingsMs) {
          best = {
            taskId: task.id,
            taskKey: task.key ?? task.id,
            originalWorkerId: workerId,
            backupWorkerId: candidate.id,
            elapsedMs,
            estimatedRemainingMs,
            backupEtaMs,
            expectedSavingsMs
          };
        }
      }
    }
  }

  return best;
}

function serializeRequirementsKey(req: TaskRequirements | undefined): string {
  if (!req) {
    return '';
  }
  const tags = req.tags
    ? req.tags.map((t) => t.trim().toLowerCase()).sort().join(',')
    : '';
  return [
    req.webgpu ? 1 : 0,
    req.shaderF16 ? 1 : 0,
    req.wasmSimd ? 1 : 0,
    req.npu ? 1 : 0,
    req.requireCommand ? 1 : 0,
    req.requireNativeGpu ? 1 : 0,
    req.allowSoftwareWebGpu ? 1 : 0,
    req.gpuExclusive ? 1 : 0,
    req.minCores ?? '',
    req.minMemoryGb ?? '',
    req.minBufferBytes ?? '',
    req.minDiskBytes ?? '',
    req.minCpuGflops ?? '',
    req.minGpuGflops ?? '',
    req.minAssetBudgetMb ?? '',
    tags
  ].join('|');
}

function serializeAssetsKey(assets: readonly AssetRef[] | undefined): string {
  if (!assets || assets.length === 0) {
    return '';
  }
  let out = '';
  for (let i = 0; i < assets.length; i++) {
    const a = assets[i]!;
    out += `${a.id}:${a.cacheKey ?? ''}:${a.sha256 ?? ''}:${a.sizeBytes ?? 0};`;
  }
  return out;
}

function buildMemoClassKey(task: SchedulerTaskInput): string {
  const payload = task.payload as Record<string, unknown> | undefined;
  const gflop = readPositiveNumber(payload?.estimatedGflop) ?? '';
  const mult = readPositiveNumber(payload?.speedMultiplier) ?? '';
  return `${task.executor}#${taskProfileKey(task)}#${gflop}#${mult}#${serializeRequirementsKey(
    task.requirements
  )}#${serializeAssetsKey(task.assets)}`;
}

interface SimTaskEntry {
  originalIndex: number;
  classId: number;
  priority: number;
  taskKey: string;
  taskId?: string;
}

function initWorkerLaneMatrix(
  workers: readonly SchedulerWorkerView[],
  maxCaps: readonly number[],
  opts?: SchedulerHeuristicOptions
): number[][] {
  const lanes: number[][] = new Array(workers.length);
  for (let w = 0; w < workers.length; w++) {
    const view = workers[w]!;
    const cap = maxCaps[w]!;
    const arr = new Array<number>(cap);
    const defaultBusyEta =
      view.activeTaskEtaMs ??
      view.goal?.etaMs ??
      (view.telemetry?.avgTaskMs && view.telemetry.avgTaskMs > 0
        ? view.telemetry.avgTaskMs
        : undefined) ??
      sanitizeMin(opts?.defaultBusyEtaMs, DEFAULT_BUSY_ETA_MS, 0);
    const clampedBusyEta = Number.isFinite(defaultBusyEta)
      ? Math.min(MAX_TASK_ETA_MS, Math.max(0, defaultBusyEta))
      : 0;

    if (view.laneReadyAtMs && view.laneReadyAtMs.length > 0) {
      const sorted = view.laneReadyAtMs
        .map((x) =>
          Number.isFinite(x) && x > 0 ? Math.min(MAX_TASK_ETA_MS, x) : 0
        )
        .sort((a, b) => a - b);
      const freePad = Math.max(0, cap - sorted.length);
      let idx = 0;
      for (let i = 0; i < freePad && idx < cap; i++) {
        arr[idx++] = 0;
      }
      for (let i = 0; i < sorted.length && idx < cap; i++) {
        arr[idx++] = sorted[i]!;
      }
      while (idx < cap) {
        arr[idx++] = 0;
      }
    } else {
      const rawActive =
        view.activeLanes ??
        view.activeTaskCount ??
        view.telemetry?.activeLanes ??
        (view.status === 'busy' ? cap : 0);
      const busyCount = Math.min(cap, Math.max(0, Math.floor(rawActive)));
      const freeCount = cap - busyCount;
      for (let i = 0; i < freeCount; i++) {
        arr[i] = 0;
      }
      for (let i = freeCount; i < cap; i++) {
        arr[i] = clampedBusyEta;
      }
    }
    lanes[w] = arr;
  }
  return lanes;
}

/**
 * Runs an `O(W * C)` task-class-memoized discrete-event simulation comparing
 * Pass A (greedy FIFO baseline) against Pass B (makespan-minimizing heuristic
 * with straggler holding and starvation guard).
 */
export function simulateJobMakespan(
  tasks: readonly SchedulerTaskInput[],
  allActiveWorkers: readonly SchedulerWorkerView[],
  ewmaStats?: EwmaStatsMap,
  opts?: SchedulerHeuristicOptions
): MakespanPlanResult {
  const tStart = performance.now();
  const W = allActiveWorkers.length;

  if (tasks.length === 0 || W === 0) {
    const unschedulable =
      W === 0
        ? tasks.map((t, i) => t.key ?? t.id ?? `task-${i}`)
        : [];
    return {
      fifoMakespanMs: 0,
      predictedMakespanMs: 0,
      speedupRatio: 1,
      scheduledTaskCount: 0,
      unschedulableTaskKeys: unschedulable,
      workerAssignments: [],
      stragglerHolds: [],
      computeTimeMs: performance.now() - tStart
    };
  }

  // Group tasks into C distinct equivalence classes for O(W * C) memoization.
  const classIndexByKey = new Map<string, number>();
  const classReps: SchedulerTaskInput[] = [];
  const taskClassIds = new Int32Array(tasks.length);

  for (let i = 0; i < tasks.length; i++) {
    const task = tasks[i]!;
    const key = buildMemoClassKey(task);
    let cid = classIndexByKey.get(key);
    if (cid === undefined) {
      cid = classReps.length;
      classIndexByKey.set(key, cid);
      classReps.push(task);
    }
    taskClassIds[i] = cid;
  }

  const C = classReps.length;
  const eligible = new Uint8Array(W * C);
  const etaMatrix = new Float64Array(W * C);
  const capMatrix = new Int32Array(W * C);
  const classIsGpu = new Uint8Array(C);
  const classIsGpuExclusive = new Uint8Array(C);
  const maxCaps = new Int32Array(W);

  for (let w = 0; w < W; w++) {
    const view = allActiveWorkers[w]!;
    maxCaps[w] = Math.max(
      1,
      Math.floor(view.maxLanes ?? view.telemetry?.maxLanes ?? 1)
    );
  }

  for (let c = 0; c < C; c++) {
    const rep = classReps[c]!;
    classIsGpu[c] = isGpuTask(rep) ? 1 : 0;
    classIsGpuExclusive[c] = rep.requirements?.gpuExclusive === true ? 1 : 0;
  }

  const effectiveNowMs = sanitizeNowMs(opts?.nowMs);
  const classHasEligible = new Uint8Array(C);
  for (let w = 0; w < W; w++) {
    const view = allActiveWorkers[w]!;
    for (let c = 0; c < C; c++) {
      const rep = classReps[c]!;
      const idx = w * C + c;
      if (isEligibleOnlineWorker(view, rep, effectiveNowMs, opts)) {
        eligible[idx] = 1;
        const rawEta = estimateTaskDurationMs(view, rep, ewmaStats, opts);
        etaMatrix[idx] = Number.isFinite(rawEta)
          ? Math.max(1, Math.min(MAX_TASK_ETA_MS, rawEta))
          : MAX_TASK_ETA_MS;
        capMatrix[idx] = workerLaneCapacity(view, rep);
        classHasEligible[c] = 1;
      } else {
        eligible[idx] = 0;
        etaMatrix[idx] = Infinity;
        capMatrix[idx] = 0;
      }
    }
  }

  const schedulable: SimTaskEntry[] = [];
  const unschedulableTaskKeys: string[] = [];

  for (let i = 0; i < tasks.length; i++) {
    const t = tasks[i]!;
    const cid = taskClassIds[i]!;
    const taskKey = t.key ?? t.id ?? `task-${i}`;
    if (classHasEligible[cid] === 0) {
      unschedulableTaskKeys.push(taskKey);
    } else {
      schedulable.push({
        originalIndex: i,
        classId: cid,
        priority: t.priority ?? 0,
        taskKey,
        taskId: t.id
      });
    }
  }

  if (schedulable.length === 0) {
    return {
      fifoMakespanMs: 0,
      predictedMakespanMs: 0,
      speedupRatio: 1,
      scheduledTaskCount: 0,
      unschedulableTaskKeys,
      workerAssignments: [],
      stragglerHolds: [],
      computeTimeMs: performance.now() - tStart
    };
  }

  // Sort by descending priority, preserving FIFO order on equal priority.
  schedulable.sort((a, b) => {
    if (b.priority !== a.priority) {
      return b.priority - a.priority;
    }
    return a.originalIndex - b.originalIndex;
  });

  const maxCapsArr = Array.from(maxCaps);

  // --- Pass A: Greedy FIFO Baseline ---
  const fifoLanes = initWorkerLaneMatrix(allActiveWorkers, maxCapsArr, opts);
  const fifoGpuBusyUntil = new Float64Array(W);
  for (let w = 0; w < W; w++) {
    if (allActiveWorkers[w]!.activeTaskIsGpuExclusive) {
      let maxLane = 0;
      const wl = fifoLanes[w]!;
      for (let l = 0; l < wl.length; l++) {
        if (wl[l]! > maxLane) maxLane = wl[l]!;
      }
      fifoGpuBusyUntil[w] = maxLane;
    }
  }

  const fastPathToPassA = C * W > MAX_SIM_CLASS_WORKER_PRODUCT;
  const fifoAssignments: SimulatedWorkerAssignment[] = [];
  let fifoScheduledCount = 0;
  let fifoMakespanMs = 0;
  for (let ti = 0; ti < schedulable.length; ti++) {
    const entry = schedulable[ti]!;
    const cid = entry.classId;
    const isGpu = classIsGpu[cid] === 1;
    const isGpuEx = classIsGpuExclusive[cid] === 1;

    let bestW = -1;
    let bestLane = 0;
    let bestStart = Infinity;

    for (let w = 0; w < W; w++) {
      const idx = w * C + cid;
      if (eligible[idx] === 0) {
        continue;
      }
      const cap = capMatrix[idx]!;
      const wl = fifoLanes[w]!;
      let earliestLane = 0;
      let earliestTime = wl[0]!;
      for (let l = 1; l < cap; l++) {
        if (wl[l]! < earliestTime) {
          earliestTime = wl[l]!;
          earliestLane = l;
        }
      }
      let startAt = earliestTime;
      if (isGpu && fifoGpuBusyUntil[w]! > startAt) {
        startAt = fifoGpuBusyUntil[w]!;
      }
      if (isGpuEx) {
        let maxAll = startAt;
        for (let l = 0; l < wl.length; l++) {
          if (wl[l]! > maxAll) maxAll = wl[l]!;
        }
        startAt = maxAll;
      }
      if (startAt < bestStart) {
        bestStart = startAt;
        bestW = w;
        bestLane = earliestLane;
      }
    }

    if (bestW >= 0) {
      const dur = etaMatrix[bestW * C + cid]!;
      const endAt = bestStart + dur;
      fifoLanes[bestW]![bestLane] = endAt;
      if (isGpuEx) {
        const wl = fifoLanes[bestW]!;
        for (let l = 0; l < wl.length; l++) {
          wl[l] = endAt;
        }
        fifoGpuBusyUntil[bestW] = endAt;
      }
      if (endAt > fifoMakespanMs) {
        fifoMakespanMs = endAt;
      }
      fifoScheduledCount++;
      if (fastPathToPassA) {
        fifoAssignments.push({
          taskKey: entry.taskKey,
          ...(entry.taskId !== undefined ? { taskId: entry.taskId } : {}),
          workerId: allActiveWorkers[bestW]!.id,
          startMs: bestStart,
          endMs: endAt,
          durationMs: dur
        });
      }
    }
  }

  if (fastPathToPassA) {
    return {
      fifoMakespanMs,
      predictedMakespanMs: fifoMakespanMs,
      speedupRatio: 1,
      scheduledTaskCount: fifoScheduledCount,
      unschedulableTaskKeys,
      workerAssignments: fifoAssignments,
      stragglerHolds: [],
      computeTimeMs: performance.now() - tStart
    };
  }

  // --- Pass B: Heuristic Makespan-Minimizing Scheduler ---
  const heurLanes = initWorkerLaneMatrix(allActiveWorkers, maxCapsArr, opts);
  const heurGpuBusyUntil = new Float64Array(W);
  for (let w = 0; w < W; w++) {
    if (allActiveWorkers[w]!.activeTaskIsGpuExclusive) {
      let maxLane = 0;
      const wl = heurLanes[w]!;
      for (let l = 0; l < wl.length; l++) {
        if (wl[l]! > maxLane) maxLane = wl[l]!;
      }
      heurGpuBusyUntil[w] = maxLane;
    }
  }

  const stragglerFactor = sanitizeMin(
    opts?.stragglerFactor,
    DEFAULT_STRAGGLER_FACTOR,
    1
  );
  const maxHoldCapMs = sanitizeMin(opts?.maxHoldCapMs, DEFAULT_MAX_HOLD_CAP_MS, 0);
  const maxHoldFraction = sanitizeMin(
    opts?.maxHoldFractionOfEta,
    DEFAULT_MAX_HOLD_FRACTION,
    0
  );

  // Per-class FIFO queues of remaining tasks (ordered by descending priority).
  const remainingCount = schedulable.length;
  const consumed = new Uint8Array(remainingCount);
  const classQueues: number[][] = Array.from({ length: C }, () => []);
  for (let ti = 0; ti < remainingCount; ti++) {
    classQueues[schedulable[ti]!.classId]!.push(ti);
  }
  const classHeadPtr = new Int32Array(C);

  // Starvation hold start timestamps and hold memoization per (worker, class).
  const heldSinceMatrix = new Float64Array(W * C);
  heldSinceMatrix.fill(-1);
  const holdSkipEpoch = new Int32Array(W * C);
  holdSkipEpoch.fill(-1);
  const loggedHoldMatrix = new Uint8Array(W * C);
  let laneAssignEpoch = 0;

  const workerAssignments: SimulatedWorkerAssignment[] = [];
  const stragglerHolds: SimulatedStragglerHold[] = [];
  const fastReadyScratch: number[] = [];
  const fastEtaScratch: number[] = [];
  const activeClasses: number[] = [];
  const freeWorkers: number[] = [];

  let scheduledDone = 0;
  let headScanIdx = 0;
  let currentTime = 0;
  let predictedMakespanMs = 0;
  const maxSimIterations = Math.max(10_000, remainingCount * 20 + W * 10 + 1000);
  const maxSimTimeMs = Math.min(
    Number.MAX_SAFE_INTEGER,
    Math.max(86_400_000 * 365, (remainingCount + 1) * MAX_TASK_ETA_MS)
  );
  let simIterations = 0;

  while (scheduledDone < remainingCount && simIterations < maxSimIterations) {
    simIterations++;
    if (!Number.isFinite(currentTime) || currentTime > maxSimTimeMs) {
      break;
    }
    while (headScanIdx < remainingCount && consumed[headScanIdx] === 1) {
      headScanIdx++;
    }
    if (headScanIdx >= remainingCount) {
      break;
    }

    let progressMade = false;

    // Collect distinct active task classes in priority order.
    activeClasses.length = 0;
    for (let c = 0; c < C; c++) {
      if (classHeadPtr[c]! < classQueues[c]!.length) {
        activeClasses.push(c);
      }
    }
    // Sort active classes by the priority/index of their head task so higher
    // priority classes are always dispatched first.
    activeClasses.sort((ca, cb) => {
      const idxA = classQueues[ca]![classHeadPtr[ca]!]!;
      const idxB = classQueues[cb]![classHeadPtr[cb]!]!;
      return idxA - idxB;
    });

    // Try assigning free workers across active classes, fastest eligible workers first.
    for (let ac = 0; ac < activeClasses.length; ac++) {
      const cid = activeClasses[ac]!;
      const q = classQueues[cid]!;
      if (classHeadPtr[cid]! >= q.length) {
        continue;
      }
      const isGpu = classIsGpu[cid] === 1;
      const isGpuEx = classIsGpuExclusive[cid] === 1;
      const curEpoch = laneAssignEpoch;

      // Gather free eligible workers for this class at currentTime.
      freeWorkers.length = 0;
      for (let w = 0; w < W; w++) {
        const idx = w * C + cid;
        if (eligible[idx] === 0) {
          continue;
        }
        const heldSince = heldSinceMatrix[idx]!;
        if (heldSince >= 0 && holdSkipEpoch[idx] === curEpoch) {
          const myEta = etaMatrix[idx]!;
          const maxHoldMs = Math.max(0, Math.min(maxHoldCapMs, myEta * maxHoldFraction));
          if (currentTime < heldSince + maxHoldMs) {
            continue;
          }
        }
        const cap = capMatrix[idx]!;
        const wl = heurLanes[w]!;
        let minReady = wl[0]!;
        for (let l = 1; l < cap; l++) {
          if (wl[l]! < minReady) minReady = wl[l]!;
        }
        if (isGpu && heurGpuBusyUntil[w]! > minReady) {
          minReady = heurGpuBusyUntil[w]!;
        }
        if (isGpuEx) {
          for (let l = 0; l < wl.length; l++) {
            if (wl[l]! > minReady) minReady = wl[l]!;
          }
        }
        if (minReady <= currentTime) {
          freeWorkers.push(w);
        }
      }

      if (freeWorkers.length === 0) {
        continue;
      }

      // Process fastest free workers first so optimal workers claim immediately.
      freeWorkers.sort((wa, wb) => etaMatrix[wa * C + cid]! - etaMatrix[wb * C + cid]!);

      for (let fi = 0; fi < freeWorkers.length; fi++) {
        if (classHeadPtr[cid]! >= q.length) {
          break;
        }
        const w = freeWorkers[fi]!;
        const idx = w * C + cid;
        const myEta = etaMatrix[idx]!;
        const cap = capMatrix[idx]!;
        const wl = heurLanes[w]!;

        // Re-verify worker still has a free lane at currentTime.
        let freeLane = -1;
        let minReady = Infinity;
        for (let l = 0; l < cap; l++) {
          if (wl[l]! < minReady) {
            minReady = wl[l]!;
            freeLane = l;
          }
        }
        if (isGpu && heurGpuBusyUntil[w]! > minReady) {
          minReady = heurGpuBusyUntil[w]!;
        }
        if (isGpuEx) {
          for (let l = 0; l < wl.length; l++) {
            if (wl[l]! > minReady) minReady = wl[l]!;
          }
        }
        if (freeLane < 0 || minReady > currentTime) {
          continue;
        }

        // Evaluate straggler hold against faster workers.
        const maxHoldMs = Math.max(0, Math.min(maxHoldCapMs, myEta * maxHoldFraction));
        const heldSince = heldSinceMatrix[idx]!;
        const starvationReleased =
          heldSince >= 0 && currentTime - heldSince >= maxHoldMs;

        let shouldHold = false;
        let fastDrainTimeMs = myEta;
        let holdReason = 'worker_needed_for_queue_drain';

        if (!starvationReleased) {
          fastReadyScratch.length = 0;
          fastEtaScratch.length = 0;
          let minFastReadyAt = Infinity;

          for (let ow = 0; ow < W; ow++) {
            if (ow === w) {
              continue;
            }
            const oIdx = ow * C + cid;
            if (eligible[oIdx] === 0) {
              continue;
            }
            const oEta = etaMatrix[oIdx]!;
            if (oEta >= myEta) {
              continue;
            }
            const oCap = capMatrix[oIdx]!;
            const oLanes = heurLanes[ow]!;
            for (let ol = 0; ol < oCap; ol++) {
              let r = oLanes[ol]!;
              if (isGpu && heurGpuBusyUntil[ow]! > r) {
                r = heurGpuBusyUntil[ow]!;
              }
              if (isGpuEx) {
                for (let k = 0; k < oLanes.length; k++) {
                  if (oLanes[k]! > r) r = oLanes[k]!;
                }
              }
              const relReady = Math.max(0, r - currentTime);
              if (relReady < minFastReadyAt) {
                minFastReadyAt = relReady;
              }
              fastReadyScratch.push(relReady);
              fastEtaScratch.push(oEta);
            }
          }

          if (fastReadyScratch.length > 0 && minFastReadyAt <= maxHoldMs) {
            const classPending = q.length - classHeadPtr[cid]!;
            const n = Math.max(1, classPending);
            const thresh = myEta / stragglerFactor;
            if (thresh > minFastReadyAt) {
              // Fast O(F) threshold check before running binary search:
              // fastDrainTimeMs < thresh iff fast pool completes >= n tasks by thresh.
              const probeT = thresh * (1 - 1e-9);
              let doneAtThresh = 0;
              for (let l = 0; l < fastReadyScratch.length; l++) {
                const r = fastReadyScratch[l]!;
                if (probeT > r) {
                  doneAtThresh += Math.floor((probeT - r) / fastEtaScratch[l]!);
                  if (doneAtThresh >= n) break;
                }
              }
              if (doneAtThresh >= n) {
                shouldHold = true;
                holdReason = 'straggler_hold_for_faster_pool';
                if (loggedHoldMatrix[idx] === 0) {
                  // Compute exact fastDrainTimeMs only once when recording the hold event.
                  let lo = minFastReadyAt;
                  let hi = Infinity;
                  for (let l = 0; l < fastReadyScratch.length; l++) {
                    const singleT = fastReadyScratch[l]! + n * fastEtaScratch[l]!;
                    if (singleT < hi) hi = singleT;
                  }
                  for (let step = 0; step < BINARY_SEARCH_STEPS; step++) {
                    const mid = lo + (hi - lo) / 2;
                    let done = 0;
                    for (let l = 0; l < fastReadyScratch.length; l++) {
                      const r = fastReadyScratch[l]!;
                      if (mid > r) {
                        done += Math.floor((mid - r) / fastEtaScratch[l]!);
                        if (done >= n) break;
                      }
                    }
                    if (done >= n) {
                      hi = mid;
                    } else {
                      lo = mid;
                    }
                  }
                  fastDrainTimeMs = hi;
                }
              }
            }
          }
        }

        if (shouldHold) {
          if (heldSinceMatrix[idx]! < 0) {
            heldSinceMatrix[idx] = currentTime;
          }
          holdSkipEpoch[idx] = laneAssignEpoch;
          if (loggedHoldMatrix[idx] === 0) {
            loggedHoldMatrix[idx] = 1;
            const headTask = schedulable[q[classHeadPtr[cid]!]!]!;
            stragglerHolds.push({
              taskKey: headTask.taskKey,
              ...(headTask.taskId !== undefined ? { taskId: headTask.taskId } : {}),
              workerId: allActiveWorkers[w]!.id,
              atMs: currentTime,
              myEtaMs: myEta,
              fastDrainTimeMs,
              reason: holdReason
            });
          }
          continue;
        }

        // Claim the head task of this class.
        const ti = q[classHeadPtr[cid]!]!;
        classHeadPtr[cid]!++;
        consumed[ti] = 1;
        scheduledDone++;
        progressMade = true;
        heldSinceMatrix[idx] = -1;
        holdSkipEpoch[idx] = -1;

        const entry = schedulable[ti]!;
        const endAt = currentTime + myEta;
        wl[freeLane] = endAt;
        laneAssignEpoch++;
        if (isGpuEx) {
          for (let l = 0; l < wl.length; l++) {
            wl[l] = endAt;
          }
          heurGpuBusyUntil[w] = endAt;
        }
        if (endAt > predictedMakespanMs) {
          predictedMakespanMs = endAt;
        }

        workerAssignments.push({
          taskKey: entry.taskKey,
          ...(entry.taskId !== undefined ? { taskId: entry.taskId } : {}),
          workerId: allActiveWorkers[w]!.id,
          startMs: currentTime,
          endMs: endAt,
          durationMs: myEta
        });

        // If this worker still has another free lane, decrement fi to allow it
        // to evaluate another task in the same tick if eligible.
        if (cap > 1) {
          let anotherFree = false;
          for (let l = 0; l < cap; l++) {
            if (wl[l]! <= currentTime) {
              anotherFree = true;
              break;
            }
          }
          if (anotherFree) {
            fi--;
          }
        }
      }
    }

    if (scheduledDone >= remainingCount) {
      break;
    }

    if (!progressMade) {
      // Advance simulation clock to the earliest lane completion or starvation
      // guard release strictly after currentTime.
      let nextTime = Infinity;

      for (let w = 0; w < W; w++) {
        const wl = heurLanes[w]!;
        for (let l = 0; l < wl.length; l++) {
          const t = wl[l]!;
          if (t > currentTime && t < nextTime) {
            nextTime = t;
          }
        }
        if (heurGpuBusyUntil[w]! > currentTime && heurGpuBusyUntil[w]! < nextTime) {
          nextTime = heurGpuBusyUntil[w]!;
        }
        for (let ac = 0; ac < activeClasses.length; ac++) {
          const cid = activeClasses[ac]!;
          const idx = w * C + cid;
          const heldSince = heldSinceMatrix[idx]!;
          if (heldSince >= 0) {
            const mh = Math.max(
              0,
              Math.min(maxHoldCapMs, etaMatrix[idx]! * maxHoldFraction)
            );
            const releaseAt = heldSince + mh;
            if (releaseAt > currentTime && releaseAt < nextTime) {
              nextTime = releaseAt;
            }
          }
        }
      }

      if (!Number.isFinite(nextTime) || nextTime <= currentTime) {
        // Fallback safety advance to guarantee termination.
        nextTime = currentTime + 1;
      }
      if (!Number.isFinite(nextTime) || nextTime > maxSimTimeMs) {
        break;
      }
      currentTime = nextTime;
    }
  }

  const speedupRatio =
    predictedMakespanMs > 0
      ? fifoMakespanMs / predictedMakespanMs
      : fifoMakespanMs > 0
        ? fifoMakespanMs
        : 1;

  return {
    fifoMakespanMs,
    predictedMakespanMs,
    speedupRatio,
    scheduledTaskCount: scheduledDone,
    unschedulableTaskKeys,
    workerAssignments,
    stragglerHolds,
    computeTimeMs: performance.now() - tStart
  };
}
