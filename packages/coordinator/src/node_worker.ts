import { execFile } from 'node:child_process';
import fs from 'node:fs';
import { readdir, readFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import type {
  DeviceCapabilities,
  RunnerPerformanceTelemetry,
  TaskCheckpoint,
  TaskGoalTelemetry
} from '@tabgrid/protocol';
import {
  benchmarkCpuGflops,
  benchmarkGpuGflops,
  BuiltinDemoExecutor,
  createDefaultRegistry,
  GridClient,
  OpfsAssetCache,
  VolunteerNode,
  WebGpuComputeExecutor,
  type ActivityEntry,
  type ExecutorContext,
  type GpuAdapterInfoLike,
  type GpuFeaturesLike,
  type GpuLike,
  type GpuLimitsLike,
  type GridClientOptions,
  type OpfsAssetCacheOptions,
  type TaskExecutor,
  type VolunteerNodeOptions,
  type VolunteerNodeSnapshot,
  type VolunteerState
} from '@tabgrid/engine';

/**
 * Minimal valid WebAssembly module exercising a 128-bit SIMD instruction
 * (`v128.const`). Returns true in `WebAssembly.validate` iff SIMD is supported.
 */
const WASM_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, // \0asm
  0x01, 0x00, 0x00, 0x00, // version 1
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b, // type: () -> v128
  0x03, 0x02, 0x01, 0x00, // func 0 -> type 0
  0x0a, 0x16, 0x01, 0x14, 0x00, // code section: 1 body, 20 bytes, 0 locals
  0xfd, 0x0c, // v128.const
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x0b // end
]);

export interface NodeGpuAdapterLike {
  features?: GpuFeaturesLike;
  limits?: GpuLimitsLike;
  info?: GpuAdapterInfoLike;
  requestAdapterInfo?(): Promise<GpuAdapterInfoLike>;
  requestDevice?(descriptor?: unknown): Promise<unknown>;
}

export interface NodeWebGpuModule {
  create?: (flags?: string[]) => GpuLike | null | undefined;
  globals?: Record<string, unknown>;
}

export interface OnnxTensorLike {
  readonly type: string;
  readonly dims: readonly number[];
  readonly data: ArrayLike<unknown>;
}

export interface OnnxInferenceSessionLike {
  readonly executionProvider?: string;
  readonly inputNames?: readonly string[];
  readonly outputNames?: readonly string[];
  run(
    feeds: Record<string, OnnxTensorLike>,
    fetches?: string[]
  ): Promise<Record<string, OnnxTensorLike>>;
  release?(): Promise<void> | void;
}

export interface OnnxRuntimeNodeModule {
  InferenceSession?: {
    create(
      buffer: Uint8Array | ArrayBuffer,
      options?: { executionProviders?: string[] }
    ): Promise<OnnxInferenceSessionLike>;
  };
  Tensor?: new (
    type: string,
    data: ArrayLike<unknown> | string[] | boolean[],
    dims?: readonly number[]
  ) => OnnxTensorLike;
  listSupportedBackends?: () => Array<{ name: string; bundled?: boolean }>;
}

export interface NvidiaGpuInfo {
  name: string;
  vramMb: number;
  driverVersion: string;
}

export interface ProbeNodeCapabilitiesOptions {
  tags?: string[];
  runBenchmark?: boolean;
  benchmarkMs?: number;
  loadWebGpu?: () => Promise<NodeWebGpuModule | null>;
  loadOnnxRuntime?: () => Promise<OnnxRuntimeNodeModule | null>;
  probeNvidiaGpu?: () => Promise<NvidiaGpuInfo | null>;
}

/**
 * Parses `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits`
 * stdout into structured GPU info (first GPU line). Returns null on empty or malformed output.
 */
export function parseNvidiaSmiOutput(output: string): NvidiaGpuInfo | null {
  const firstLine = output
    .split(/\r?\n/)
    .map((line) => line.trim())
    .find((line) => line.length > 0);
  if (!firstLine) {
    return null;
  }
  const parts = firstLine.split(',').map((part) => part.trim());
  if (parts.length < 3) {
    return null;
  }
  const name = parts[0]!;
  const vramMb = Number.parseFloat(parts[1]!);
  const driverVersion = parts[2]!;
  if (!name || !Number.isFinite(vramMb) || vramMb <= 0) {
    return null;
  }
  return {
    name,
    vramMb: Math.round(vramMb),
    driverVersion
  };
}

/**
 * Probes a local NVIDIA GPU via `nvidia-smi`.
 * Returns null cleanly on machines without NVIDIA drivers or `nvidia-smi`.
 */
export function probeNvidiaGpu(): Promise<NvidiaGpuInfo | null> {
  return new Promise((resolve) => {
    try {
      execFile(
        'nvidia-smi',
        ['--query-gpu=name,memory.total,driver_version', '--format=csv,noheader,nounits'],
        { timeout: 2_000, windowsHide: true },
        (err, stdout) => {
          if (err || typeof stdout !== 'string') {
            resolve(null);
            return;
          }
          resolve(parseNvidiaSmiOutput(stdout));
        }
      );
    } catch {
      resolve(null);
    }
  });
}

export interface HostBatteryReading {
  batteryLevel: number;
  batteryCharging?: boolean;
}

export interface ReadHostBatteryOptions {
  platform?: string;
  powerSupplyDir?: string;
  runPmset?: () => Promise<string>;
  forceRefresh?: boolean;
  now?: number;
  cacheTtlMs?: number;
}

const HOST_BATTERY_CACHE_TTL_MS = 30_000;
let hostBatteryCache: { expiresAt: number; value: HostBatteryReading | undefined } | null = null;
let hostBatteryInFlight: Promise<HostBatteryReading | undefined> | null = null;

/**
 * Parses Linux sysfs `/sys/class/power_supply/BAT*` capacity and status files.
 */
export function parseLinuxBattery(
  capacityRaw: string,
  statusRaw?: string
): HostBatteryReading | undefined {
  const trimmed = capacityRaw.trim();
  if (!/^\d{1,3}$/.test(trimmed)) {
    return undefined;
  }
  const pct = Number.parseInt(trimmed, 10);
  if (!Number.isFinite(pct) || pct < 0 || pct > 100) {
    return undefined;
  }
  const reading: HostBatteryReading = {
    batteryLevel: Math.round(pct) / 100
  };
  const status = statusRaw?.trim().toLowerCase();
  if (status === 'charging' || status === 'full') {
    reading.batteryCharging = true;
  } else if (status === 'discharging') {
    reading.batteryCharging = false;
  }
  return reading;
}

/**
 * Parses macOS `pmset -g batt` output.
 */
export function parseDarwinBattery(output: string): HostBatteryReading | undefined {
  const match = /(\d{1,3})%/.exec(output);
  if (!match) {
    return undefined;
  }
  const pct = Number.parseInt(match[1]!, 10);
  if (!Number.isFinite(pct) || pct < 0 || pct > 100) {
    return undefined;
  }
  const reading: HostBatteryReading = {
    batteryLevel: Math.round(pct) / 100
  };
  if (/\bdischarging\b/i.test(output)) {
    reading.batteryCharging = false;
  } else if (
    /\b(charging|charged|finishing charge)\b/i.test(output) ||
    /\bAC Power\b/i.test(output)
  ) {
    reading.batteryCharging = true;
  } else if (/\bBattery Power\b/i.test(output)) {
    reading.batteryCharging = false;
  }
  return reading;
}

function execPmsetBattery(): Promise<string> {
  return new Promise((resolve, reject) => {
    execFile(
      'pmset',
      ['-g', 'batt'],
      { timeout: 1_000, windowsHide: true },
      (err, stdout) => {
        if (err) {
          reject(err);
          return;
        }
        resolve(stdout);
      }
    );
  });
}

async function readLinuxBattery(powerSupplyDir: string): Promise<HostBatteryReading | undefined> {
  try {
    const entries = await readdir(powerSupplyDir);
    const batEntry = entries.find((entry) => /^BAT/i.test(entry));
    if (!batEntry) {
      return undefined;
    }
    const batDir = path.join(powerSupplyDir, batEntry);
    const capacityRaw = await readFile(path.join(batDir, 'capacity'), 'utf8');
    let statusRaw: string | undefined;
    try {
      statusRaw = await readFile(path.join(batDir, 'status'), 'utf8');
    } catch {
      statusRaw = undefined;
    }
    return parseLinuxBattery(capacityRaw, statusRaw);
  } catch {
    return undefined;
  }
}

/**
 * Reads host OS battery level and charging status without blocking the event loop.
 * Results (including `undefined` for battery-less desktops/servers) are cached for 30s.
 */
export async function readHostBattery(
  opts: ReadHostBatteryOptions = {}
): Promise<HostBatteryReading | undefined> {
  const usesCustomSource =
    opts.platform !== undefined ||
    opts.powerSupplyDir !== undefined ||
    opts.runPmset !== undefined;
  const now = opts.now ?? Date.now();
  const ttlMs = opts.cacheTtlMs ?? HOST_BATTERY_CACHE_TTL_MS;

  if (!usesCustomSource && !opts.forceRefresh && hostBatteryCache && now < hostBatteryCache.expiresAt) {
    return hostBatteryCache.value ? { ...hostBatteryCache.value } : undefined;
  }

  if (!usesCustomSource && !opts.forceRefresh && hostBatteryInFlight) {
    const value = await hostBatteryInFlight;
    return value ? { ...value } : undefined;
  }

  const probe = async (): Promise<HostBatteryReading | undefined> => {
    const platform = opts.platform ?? os.platform();
    if (platform === 'linux') {
      return readLinuxBattery(opts.powerSupplyDir ?? '/sys/class/power_supply');
    }
    if (platform === 'darwin') {
      try {
        const runPmset = opts.runPmset ?? execPmsetBattery;
        const output = await runPmset();
        return parseDarwinBattery(output);
      } catch {
        return undefined;
      }
    }
    return undefined;
  };

  if (usesCustomSource) {
    return probe();
  }

  const promise = probe().then((value) => {
    hostBatteryCache = { expiresAt: (opts.now ?? Date.now()) + ttlMs, value };
    hostBatteryInFlight = null;
    return value;
  });
  hostBatteryInFlight = promise;
  const value = await promise;
  return value ? { ...value } : undefined;
}

/**
 * Clears the cached host battery reading (for deterministic tests).
 */
export function resetHostBatteryCache(): void {
  hostBatteryCache = null;
  hostBatteryInFlight = null;
}

export interface TerminalWorkerOptions {
  url: string;
  authToken?: string;
  name?: string;
  concurrency?: number;
  gpuConcurrency?: number;
  tags?: string[];
  runBenchmark?: boolean;
  /** Allow js-module entrypoints from origins other than the coordinator (default false). */
  allowRemoteJsModules?: boolean;
  json?: boolean;
  signal?: AbortSignal;
  stdout?: (s: string) => void;
  workerId?: string;
  heartbeatIntervalMs?: number;
  busyHeartbeatMs?: number;
  maxMissedHeartbeats?: number;
  reconnectBaseMs?: number;
  reconnectMaxMs?: number;
  pollMinBackoffMs?: number;
  pollMaxBackoffMs?: number;
  /** Report fatal thrown errors to /api/diagnostics (default true). */
  reportFatalDiagnostic?: boolean;
  /** Optional loader override for native Node WebGPU (`webgpu` / Dawn). */
  loadWebGpu?: () => Promise<NodeWebGpuModule | null>;
  /** Optional loader override for native ONNX Runtime (`onnxruntime-node`). */
  loadOnnxRuntime?: () => Promise<OnnxRuntimeNodeModule | null>;
  /** Optional battery sampler override for tests. */
  readBattery?: () => Promise<HostBatteryReading | undefined>;
}

export interface CliDiagnosticReport {
  level: 'info' | 'warn' | 'error';
  category: string;
  message: string;
  stack?: string;
  workerId?: string;
  taskId?: string;
  jobId?: string;
  context?: Record<string, unknown>;
  timestamp?: number;
}

/**
 * Sends a fire-and-forget CLI diagnostic event to the coordinator.
 * Never throws or rejects, returning whether the HTTP response succeeded.
 */
export function reportCliDiagnostic(
  coordinatorUrl: string,
  report: CliDiagnosticReport,
  fetchImpl: typeof fetch = globalThis.fetch,
  authToken?: string
): Promise<boolean> {
  const base = coordinatorUrl.trim().replace(/\/+$/, '');
  if (!base || typeof fetchImpl !== 'function') {
    return Promise.resolve(false);
  }
  const body: Record<string, unknown> = {
    source: 'cli',
    level: report.level,
    category: report.category,
    message: report.message,
    timestamp: report.timestamp ?? Date.now()
  };
  if (report.stack !== undefined) body.stack = report.stack;
  if (report.workerId !== undefined) body.workerId = report.workerId;
  if (report.taskId !== undefined) body.taskId = report.taskId;
  if (report.jobId !== undefined) body.jobId = report.jobId;
  if (report.context !== undefined) body.context = report.context;

  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  const trimmedToken = authToken?.trim();
  if (trimmedToken) {
    headers.Authorization = `Bearer ${trimmedToken}`;
  }

  return Promise.resolve()
    .then(() =>
      fetchImpl(`${base}/api/diagnostics`, {
        method: 'POST',
        headers,
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(2000)
      })
    )
    .then((res) => res.ok)
    .catch(() => false);
}

function normalizePlatform(rawPlatform: string): string {
  switch (rawPlatform.toLowerCase()) {
    case 'darwin':
      return 'macos';
    case 'win32':
      return 'windows';
    case 'linux':
      return 'linux';
    case 'freebsd':
      return 'freebsd';
    case 'openbsd':
      return 'openbsd';
    case 'android':
      return 'android';
    default:
      return rawPlatform.toLowerCase() || 'unknown';
  }
}

function normalizeTags(tags: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of tags) {
    const trimmed = raw.trim();
    if (trimmed.length === 0) {
      continue;
    }
    const key = trimmed.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(trimmed);
    }
  }
  return out;
}

function detectWasmSimd(): boolean {
  try {
    const wasm = (
      globalThis as {
        WebAssembly?: { validate?: (bytes: Uint8Array) => boolean };
      }
    ).WebAssembly;
    return typeof wasm?.validate === 'function' && wasm.validate(WASM_SIMD_PROBE);
  } catch {
    return false;
  }
}

function probeDiskBytes(dir: string): { quota: number; available: number } {
  try {
    if (typeof fs.statfsSync !== 'function') {
      return { quota: 0, available: 0 };
    }
    const stat = fs.statfsSync(dir);
    const bsize = Number(stat.bsize);
    const blocks = Number(stat.blocks);
    const bavail = Number(stat.bavail);
    const quota =
      Number.isFinite(bsize) && Number.isFinite(blocks) && bsize > 0 && blocks >= 0
        ? Math.floor(bsize * blocks)
        : 0;
    const available =
      Number.isFinite(bsize) && Number.isFinite(bavail) && bsize > 0 && bavail >= 0
        ? Math.floor(bsize * bavail)
        : 0;
    return { quota, available };
  } catch {
    return { quota: 0, available: 0 };
  }
}

function formatBytesHuman(bytes: number | undefined): string {
  if (!bytes || bytes <= 0) {
    return '-';
  }
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx++;
  }
  return `${value >= 10 || idx === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[idx]}`;
}

function formatTimeStamp(ts: number): string {
  return new Date(ts).toISOString().slice(11, 19);
}

function formatEtaShort(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) {
    return '-';
  }
  if (ms < 1_000) {
    return `${Math.round(ms)}ms`;
  }
  const sec = ms / 1_000;
  if (sec < 60) {
    return `${sec.toFixed(1)}s`;
  }
  const totalSec = Math.round(sec);
  const mins = Math.floor(totalSec / 60);
  const remSec = totalSec % 60;
  return `${mins}m${String(remSec).padStart(2, '0')}s`;
}

function formatActivityLine(entry: ActivityEntry): string {
  const levelTag =
    entry.level === 'success'
      ? 'OK  '
      : entry.level === 'warn'
        ? 'WARN'
        : entry.level === 'error'
          ? 'ERR '
          : 'INFO';
  return `[${formatTimeStamp(entry.timestamp)}] [${levelTag}] ${entry.message}`;
}

function formatTelemetryLine(t: RunnerPerformanceTelemetry): string {
  const parts: string[] = [
    `conn=${t.connectionState}`,
    `lanes=${t.activeLanes}/${t.maxLanes}`,
    `rate=${t.tasksPerMin.toFixed(1)}/m`,
    `avg=${Math.round(t.avgTaskMs)}ms`
  ];
  if (t.networkRttMs !== undefined) {
    parts.push(`rtt=${Math.round(t.networkRttMs)}ms`);
  }
  if (t.cpuLoadPct !== undefined) {
    parts.push(`cpu=${t.cpuLoadPct.toFixed(0)}%`);
  }
  if (typeof t.batteryLevel === 'number' && Number.isFinite(t.batteryLevel)) {
    parts.push(`bat=${Math.round(t.batteryLevel * 100)}%${t.batteryCharging ? '+' : ''}`);
  }
  return `[${formatTimeStamp(t.sampledAt)}] [STAT] Telemetry: ${parts.join(' ')}`;
}

function formatGoalLine(goal: TaskGoalTelemetry, ts: number): string {
  const pct = `${Math.round(goal.progress * 100)}%`;
  const parts: string[] = [pct];
  if (goal.unitsDone !== undefined && goal.unitsTotal !== undefined) {
    const label = goal.unitLabel ? ` ${goal.unitLabel}` : '';
    parts.push(`(${goal.unitsDone}/${goal.unitsTotal}${label})`);
  }
  if (goal.stage) {
    parts.push(`[${goal.stage}]`);
  }
  if (goal.unitsPerSec !== undefined && goal.unitsPerSec > 0) {
    parts.push(`${goal.unitsPerSec.toFixed(1)}/s`);
  }
  if (goal.etaMs !== undefined) {
    parts.push(`eta=${formatEtaShort(goal.etaMs)}`);
  }
  if (goal.message) {
    parts.push(goal.message);
  }
  return `[${formatTimeStamp(ts)}] [GOAL] ${parts.join(' ')}`;
}

function formatCheckpointLine(taskKey: string, ckpt: TaskCheckpoint): string {
  const pct = `${Math.round(ckpt.progress * 100)}%`;
  const parts: string[] = [`task=${taskKey}`, `ckpt #${ckpt.seq}`, pct];
  if (ckpt.unitsDone !== undefined && ckpt.unitsTotal !== undefined) {
    parts.push(`units=${ckpt.unitsDone}/${ckpt.unitsTotal}`);
  }
  if (ckpt.stage) {
    parts.push(`stage=${ckpt.stage}`);
  }
  if (ckpt.message) {
    parts.push(ckpt.message);
  }
  return `[${formatTimeStamp(ckpt.savedAt)}] [CKPT] ${parts.join(' ')}`;
}

export function formatCapabilityBanner(opts: {
  url: string;
  workerId: string;
  workerName: string;
  concurrency: number;
  gpuConcurrency?: number;
  caps: DeviceCapabilities;
}): string {
  const { url, workerId, workerName, concurrency, gpuConcurrency, caps } = opts;
  const gpuConcurrencySuffix =
    gpuConcurrency !== undefined && Number.isFinite(gpuConcurrency)
      ? ` (gpu: ${gpuConcurrency})`
      : '';
  const disk = `${formatBytesHuman(caps.diskAvailableBytes)} free / ${formatBytesHuman(caps.diskQuotaBytes)} total`;
  const cpuPerf =
    caps.cpuGflops && caps.cpuGflops > 0
      ? `${caps.cpuGflops.toFixed(2)} GFLOPS`
      : 'skipped';
  const gpuPerf =
    caps.webgpu && caps.gpuGflops && caps.gpuGflops > 0
      ? ` (${caps.gpuGflops.toFixed(2)} GFLOPS)`
      : '';
  const gpuDesc = caps.webgpu
    ? `${caps.gpuVendor || 'unknown'}/${caps.gpuRenderer || 'unknown'}${caps.shaderF16 ? ' f16' : ''}${gpuPerf}`
    : caps.gpuRenderer
      ? `${caps.gpuVendor || 'unknown'}/${caps.gpuRenderer}`
      : 'none';
  const npuDesc = caps.npu ? caps.npuBackend || 'yes' : 'false';
  const tagsLabel = caps.tags.length > 0 ? caps.tags.join(', ') : '(none)';
  return [
    'TabGrid Terminal Worker Subscribed',
    `  Coordinator : ${url}`,
    `  Worker      : ${workerName} (${workerId})`,
    `  Platform    : ${caps.platform} (${os.arch()})`,
    `  CPU / RAM   : ${caps.cores} core(s) | ${caps.memoryGb} GB RAM | ${cpuPerf}`,
    `  GPU / NPU   : ${gpuDesc} | npu=${npuDesc}`,
    `  Disk        : ${disk}`,
    `  Features    : wasmSimd=${caps.wasmSimd} webgpu=${caps.webgpu} shaderF16=${caps.shaderF16} npu=${Boolean(caps.npu)} opfs=false wakeLock=false`,
    `  Concurrency : ${concurrency}${gpuConcurrencySuffix}`,
    `  Tags        : ${tagsLabel}`,
    'Listening for tasks. Press Ctrl+C to drain and stop.'
  ].join('\n');
}

/**
 * Dynamically attempts to load the optional `webgpu` (Google Dawn) native package.
 * Returns null if not installed or if native initialization fails.
 */
export async function tryLoadNodeWebGpu(): Promise<NodeWebGpuModule | null> {
  try {
    const pkgName = 'webgpu';
    const mod = (await import(pkgName)) as unknown as NodeWebGpuModule | null;
    if (mod && typeof mod.create === 'function') {
      return mod;
    }
    return null;
  } catch {
    return null;
  }
}

/**
 * Dynamically attempts to load the optional `onnxruntime-node` native package.
 * Returns null if not installed or if native bindings fail to load.
 */
export async function tryLoadOnnxRuntimeNode(): Promise<OnnxRuntimeNodeModule | null> {
  try {
    const pkgName = 'onnxruntime-node';
    const mod = (await import(pkgName)) as unknown as OnnxRuntimeNodeModule | null;
    if (mod && typeof mod.InferenceSession?.create === 'function' && typeof mod.Tensor === 'function') {
      return mod;
    }
    return null;
  } catch {
    return null;
  }
}

function mapProviderToBackendLabel(provider: string): string {
  switch (provider.toLowerCase()) {
    case 'coreml':
      return 'coreml';
    case 'dml':
    case 'directml':
      return 'directml';
    case 'cuda':
      return 'cuda';
    case 'tensorrt':
      return 'tensorrt';
    default:
      return 'onnxruntime-node';
  }
}

/**
 * Determines candidate native ONNX Runtime execution providers for the current
 * OS/architecture, optionally filtered by `ort.listSupportedBackends()`.
 */
export function detectOnnxExecutionProviders(
  ort: OnnxRuntimeNodeModule,
  platform: string = os.platform(),
  arch: string = os.arch()
): { providers: string[]; primaryBackend: string } {
  const candidates: string[] =
    platform === 'darwin'
      ? arch === 'arm64'
        ? ['coreml', 'cpu']
        : ['cpu']
      : platform === 'win32'
        ? ['cuda', 'dml', 'cpu']
        : platform === 'linux'
          ? ['tensorrt', 'cuda', 'cpu']
          : ['cpu'];

  let supported: Set<string> | null = null;
  if (typeof ort.listSupportedBackends === 'function') {
    try {
      const list = ort.listSupportedBackends();
      if (Array.isArray(list) && list.length > 0) {
        supported = new Set(list.map((b) => b.name.toLowerCase()));
      }
    } catch {
      supported = null;
    }
  }

  let providers = supported
    ? candidates.filter((p) => p === 'cpu' || supported!.has(p.toLowerCase()))
    : candidates;

  if (providers.length === 0) {
    providers = ['cpu'];
  } else if (!providers.includes('cpu')) {
    providers = [...providers, 'cpu'];
  }

  const firstHardware = providers.find((p) => p !== 'cpu');
  const primaryBackend = firstHardware
    ? mapProviderToBackendLabel(firstHardware)
    : 'onnxruntime-node';

  return { providers, primaryBackend };
}

function validateRemoteModelUrl(raw: string): string {
  const trimmed = raw.trim();
  if (trimmed.length === 0 || /[\u0000-\u001f\u007f]/.test(trimmed) || trimmed.includes('\\')) {
    throw new Error('onnx-runtime payload "modelUrl" is invalid');
  }
  if (trimmed.startsWith('//')) {
    throw new Error('onnx-runtime payload "modelUrl" must not be protocol-relative');
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error(`onnx-runtime payload "modelUrl" is not a valid URL: "${trimmed}"`);
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(
      `onnx-runtime payload "modelUrl" must use http: or https: scheme (got "${parsed.protocol}")`
    );
  }
  return trimmed;
}

function toTypedOnnxData(
  type: string,
  raw: unknown
): ArrayLike<unknown> | string[] | boolean[] {
  if (
    raw instanceof Float32Array ||
    raw instanceof Float64Array ||
    raw instanceof Int32Array ||
    raw instanceof Uint32Array ||
    raw instanceof Int16Array ||
    raw instanceof Uint16Array ||
    raw instanceof Int8Array ||
    raw instanceof Uint8Array ||
    raw instanceof BigInt64Array ||
    raw instanceof BigUint64Array
  ) {
    return raw;
  }
  if (!Array.isArray(raw)) {
    throw new Error(`onnx-runtime input data for type "${type}" must be an array or TypedArray`);
  }
  switch (type) {
    case 'float32':
      return Float32Array.from(raw.map((v) => Number(v)));
    case 'float64':
      return Float64Array.from(raw.map((v) => Number(v)));
    case 'int32':
      return Int32Array.from(raw.map((v) => Number(v)));
    case 'uint32':
      return Uint32Array.from(raw.map((v) => Number(v)));
    case 'int16':
      return Int16Array.from(raw.map((v) => Number(v)));
    case 'uint16':
      return Uint16Array.from(raw.map((v) => Number(v)));
    case 'int8':
      return Int8Array.from(raw.map((v) => Number(v)));
    case 'uint8':
      return Uint8Array.from(raw.map((v) => Number(v)));
    case 'int64':
      return BigInt64Array.from(raw.map((v) => BigInt(v as string | number | bigint)));
    case 'uint64':
      return BigUint64Array.from(raw.map((v) => BigInt(v as string | number | bigint)));
    case 'bool':
      return raw.map((v) => Boolean(v));
    case 'string':
      return raw.map((v) => String(v));
    default:
      throw new Error(`Unsupported onnx-runtime tensor type: "${type}"`);
  }
}

function serializeOnnxOutputTensor(tensor: OnnxTensorLike): {
  type: string;
  dims: number[];
  data: Array<number | string | boolean>;
} {
  const rawArr = Array.from(tensor.data as ArrayLike<unknown>);
  const data = rawArr.map((v) => {
    if (typeof v === 'bigint') {
      const asNum = Number(v);
      return Number.isSafeInteger(asNum) ? asNum : v.toString();
    }
    if (typeof v === 'boolean' || typeof v === 'number' || typeof v === 'string') {
      return v;
    }
    return String(v);
  });
  return {
    type: tensor.type,
    dims: Array.from(tensor.dims),
    data
  };
}

function throwIfAborted(signal: AbortSignal): void {
  if (signal.aborted) {
    throw signal.reason instanceof Error
      ? signal.reason
      : new Error('Task execution aborted');
  }
}

const DEFAULT_MAX_ONNX_MODEL_BYTES = 512 * 1024 * 1024;

/**
 * Validates that a js-module entrypoint resolves to the same origin as the
 * coordinator URL. Blocks cross-origin HTTP(S), data:, blob:, and file: URLs
 * unless `--allow-remote-js-modules` is explicitly enabled.
 */
export function assertSameOriginModuleUrl(
  entrypoint: string,
  coordinatorUrl: string
): string {
  const trimmed = entrypoint.trim();
  if (trimmed.length === 0 || /[\u0000-\u001f\u007f]/.test(trimmed)) {
    throw new Error('js-module entrypoint is invalid');
  }
  if (trimmed.startsWith('//')) {
    throw new Error(
      `Refusing to load protocol-relative js-module "${trimmed}". Pass --allow-remote-js-modules to permit remote modules.`
    );
  }
  let coordParsed: URL;
  try {
    coordParsed = new URL(coordinatorUrl);
  } catch {
    throw new Error(`Invalid coordinator URL "${coordinatorUrl}" for js-module origin check`);
  }
  let resolved: URL;
  try {
    resolved = new URL(trimmed, coordParsed);
  } catch {
    throw new Error(`Invalid js-module entrypoint URL: "${trimmed}"`);
  }
  if (resolved.protocol !== 'http:' && resolved.protocol !== 'https:') {
    throw new Error(
      `Refusing to load non-HTTP(S) js-module "${trimmed}" (scheme "${resolved.protocol}"). Pass --allow-remote-js-modules to permit remote modules.`
    );
  }
  if (resolved.origin !== coordParsed.origin) {
    throw new Error(
      `Refusing to load cross-origin js-module "${trimmed}" (origin "${resolved.origin}" != coordinator origin "${coordParsed.origin}"). Pass --allow-remote-js-modules to permit remote modules.`
    );
  }
  return resolved.href;
}

async function readResponseBytesWithLimit(
  res: Response,
  maxBytes: number,
  signal?: AbortSignal
): Promise<ArrayBuffer> {
  const contentLengthRaw = res.headers?.get?.('content-length');
  if (contentLengthRaw !== null && contentLengthRaw !== undefined) {
    const contentLength = Number(contentLengthRaw);
    if (Number.isFinite(contentLength) && contentLength > maxBytes) {
      await res.body?.cancel?.().catch(() => {});
      throw new Error(
        `ONNX model exceeds maximum allowed size of ${maxBytes} bytes (Content-Length: ${contentLength})`
      );
    }
  }

  if (res.body && typeof res.body.getReader === 'function') {
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let totalBytes = 0;
    try {
      while (true) {
        if (signal) {
          throwIfAborted(signal);
        }
        const { value, done } = await reader.read();
        if (done) {
          break;
        }
        if (value) {
          const chunk =
            value instanceof Uint8Array
              ? value
              : new Uint8Array(value as ArrayBufferLike);
          totalBytes += chunk.byteLength;
          if (totalBytes > maxBytes) {
            await reader.cancel().catch(() => {});
            throw new Error(
              `ONNX model download exceeded maximum allowed size of ${maxBytes} bytes`
            );
          }
          chunks.push(chunk);
        }
      }
    } finally {
      reader.releaseLock();
    }
    const combined = new Uint8Array(totalBytes);
    let offset = 0;
    for (const chunk of chunks) {
      combined.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return combined.buffer;
  }

  const buf = await res.arrayBuffer();
  if (buf.byteLength > maxBytes) {
    throw new Error(
      `ONNX model download exceeded maximum allowed size of ${maxBytes} bytes (got ${buf.byteLength})`
    );
  }
  return buf;
}

/**
 * Native terminal ONNX Runtime executor backed by optional `onnxruntime-node`.
 */
export class OnnxRuntimeNodeExecutor implements TaskExecutor {
  readonly kind = 'onnx-runtime' as const;
  private readonly ort: OnnxRuntimeNodeModule;
  private readonly defaultProviders: string[];
  private readonly maxModelBytes: number;

  constructor(
    ort: OnnxRuntimeNodeModule,
    defaultProviders: string[] = ['cpu'],
    maxModelBytes: number = DEFAULT_MAX_ONNX_MODEL_BYTES
  ) {
    this.ort = ort;
    this.defaultProviders = defaultProviders.length > 0 ? defaultProviders : ['cpu'];
    this.maxModelBytes =
      Number.isFinite(maxModelBytes) && maxModelBytes > 0
        ? Math.floor(maxModelBytes)
        : DEFAULT_MAX_ONNX_MODEL_BYTES;
  }

  async execute(ctx: ExecutorContext): Promise<{
    outputs: Record<string, { type: string; dims: number[]; data: Array<number | string | boolean> }>;
    executionProvider: string;
  }> {
    throwIfAborted(ctx.signal);
    const payload = ctx.task.payload ?? {};
    const assetKey =
      typeof payload.modelAssetKey === 'string' && payload.modelAssetKey.trim().length > 0
        ? payload.modelAssetKey.trim()
        : typeof payload.modelAssetId === 'string' && payload.modelAssetId.trim().length > 0
          ? payload.modelAssetId.trim()
          : undefined;
    const modelUrl =
      typeof payload.modelUrl === 'string' && payload.modelUrl.trim().length > 0
        ? payload.modelUrl.trim()
        : undefined;

    let modelBytes: ArrayBuffer;
    if (assetKey) {
      modelBytes = await ctx.fetchAsset(assetKey);
    } else if (modelUrl) {
      const safeUrl = validateRemoteModelUrl(modelUrl);
      const res = await fetch(safeUrl, { signal: ctx.signal });
      if (!res.ok) {
        await res.body?.cancel?.().catch(() => {});
        throw new Error(`Failed to fetch ONNX model (${res.status} ${res.statusText})`);
      }
      modelBytes = await readResponseBytesWithLimit(res, this.maxModelBytes, ctx.signal);
    } else {
      throw new Error('onnx-runtime payload requires "modelAssetKey" or "modelUrl"');
    }
    throwIfAborted(ctx.signal);

    const rawInputs = payload.inputs;
    if (typeof rawInputs !== 'object' || rawInputs === null || Array.isArray(rawInputs)) {
      throw new Error('onnx-runtime payload requires an "inputs" object');
    }

    const requestedProviders = Array.isArray(payload.executionProviders)
      ? payload.executionProviders
          .filter((p): p is string => typeof p === 'string' && p.trim().length > 0)
          .map((p) => p.trim())
      : this.defaultProviders;
    const providers = requestedProviders.length > 0 ? requestedProviders : ['cpu'];

    const SessionCtor = this.ort.InferenceSession;
    const TensorCtor = this.ort.Tensor;
    if (!SessionCtor || !TensorCtor) {
      throw new Error('onnxruntime-node module is missing InferenceSession or Tensor');
    }

    let session: OnnxInferenceSessionLike;
    let activeProvider = providers[0] ?? 'cpu';
    try {
      session = await SessionCtor.create(new Uint8Array(modelBytes), {
        executionProviders: providers
      });
    } catch (err) {
      if (providers.length === 1 && providers[0] === 'cpu') {
        throw err;
      }
      session = await SessionCtor.create(new Uint8Array(modelBytes), {
        executionProviders: ['cpu']
      });
      activeProvider = 'cpu';
    }

    if (typeof session.executionProvider === 'string' && session.executionProvider.trim().length > 0) {
      activeProvider = session.executionProvider.trim();
    }

    try {
      throwIfAborted(ctx.signal);
      const feeds: Record<string, OnnxTensorLike> = Object.create(null) as Record<
        string,
        OnnxTensorLike
      >;
      for (const [name, spec] of Object.entries(rawInputs as Record<string, unknown>)) {
        if (Array.isArray(spec)) {
          feeds[name] = new TensorCtor('float32', toTypedOnnxData('float32', spec), [spec.length]);
        } else if (typeof spec === 'object' && spec !== null) {
          const obj = spec as { type?: unknown; data?: unknown; dims?: unknown };
          const tensorType =
            typeof obj.type === 'string' && obj.type.trim().length > 0
              ? obj.type.trim().toLowerCase()
              : 'float32';
          if (
            !Array.isArray(obj.dims) ||
            obj.dims.some((d) => typeof d !== 'number' || !Number.isInteger(d) || d < 0)
          ) {
            throw new Error(`onnx-runtime input "${name}" requires non-negative integer "dims"`);
          }
          const data = toTypedOnnxData(tensorType, obj.data);
          feeds[name] = new TensorCtor(tensorType, data, obj.dims as number[]);
        } else {
          throw new Error(`onnx-runtime input "${name}" must be a tensor descriptor or array`);
        }
      }

      const fetches = Array.isArray(payload.outputNames)
        ? payload.outputNames.filter((n): n is string => typeof n === 'string' && n.trim().length > 0)
        : undefined;

      const rawOutputs = await session.run(feeds, fetches);
      const outputs: Record<string, { type: string; dims: number[]; data: Array<number | string | boolean> }> = {};
      for (const [name, tensor] of Object.entries(rawOutputs)) {
        outputs[name] = serializeOnnxOutputTensor(tensor);
      }
      return { outputs, executionProvider: activeProvider };
    } finally {
      try {
        await session.release?.();
      } catch {
        // Ignore release errors so original task errors are never masked.
      }
    }
  }
}

export interface ProbedNativeBackends {
  gpu: GpuLike | null;
  ort: OnnxRuntimeNodeModule | null;
  ortProviders: string[];
  capabilities: DeviceCapabilities;
}

/**
 * Probes native Node OS resources plus optional native `webgpu` (Dawn) and
 * `onnxruntime-node` backends asynchronously.
 */
export async function probeNodeCapabilitiesAsync(
  opts: ProbeNodeCapabilitiesOptions = {}
): Promise<ProbedNativeBackends> {
  const runBenchmark = opts.runBenchmark !== false;
  const base = probeNodeCapabilities({
    tags: opts.tags,
    runBenchmark,
    benchmarkMs: opts.benchmarkMs
  });

  const loadWebGpu = opts.loadWebGpu ?? tryLoadNodeWebGpu;
  const loadOnnxRuntime = opts.loadOnnxRuntime ?? tryLoadOnnxRuntimeNode;

  let gpu: GpuLike | null = null;
  let webgpu = false;
  let shaderF16 = false;
  let maxBufferSize = 0;
  let gpuVendor = '';
  let gpuRenderer = '';
  let gpuGflops = 0;

  try {
    const gpuMod = await loadWebGpu();
    if (gpuMod && typeof gpuMod.create === 'function') {
      const candidateGpu = gpuMod.create([]);
      if (candidateGpu && typeof candidateGpu.requestAdapter === 'function') {
        const adapter = (await candidateGpu.requestAdapter()) as NodeGpuAdapterLike | null;
        if (adapter) {
          gpu = candidateGpu;
          webgpu = true;
          shaderF16 = Boolean(adapter.features?.has?.('shader-f16'));
          const limitVal = adapter.limits?.maxBufferSize;
          maxBufferSize =
            typeof limitVal === 'number' && Number.isFinite(limitVal) && limitVal > 0
              ? limitVal
              : 0;
          let info: GpuAdapterInfoLike | undefined = adapter.info;
          if (!info && typeof adapter.requestAdapterInfo === 'function') {
            try {
              info = await adapter.requestAdapterInfo();
            } catch {
              info = undefined;
            }
          }
          if (info) {
            gpuVendor = (info.vendor ?? '').trim();
            gpuRenderer = (info.description || info.device || info.architecture || '').trim();
          }
          if (runBenchmark) {
            try {
              gpuGflops =
                opts.benchmarkMs !== undefined
                  ? await benchmarkGpuGflops(
                      adapter as Parameters<typeof benchmarkGpuGflops>[0],
                      opts.benchmarkMs
                    )
                  : await benchmarkGpuGflops(
                      adapter as Parameters<typeof benchmarkGpuGflops>[0]
                    );
            } catch {
              gpuGflops = 0;
            }
          }
        }
      }
    }
  } catch {
    gpu = null;
    webgpu = false;
  }

  let ort: OnnxRuntimeNodeModule | null = null;
  let ortProviders: string[] = [];
  let npu = false;
  let npuBackend = '';

  try {
    const ortMod = await loadOnnxRuntime();
    if (
      ortMod &&
      typeof ortMod.InferenceSession?.create === 'function' &&
      typeof ortMod.Tensor === 'function'
    ) {
      ort = ortMod;
      const detected = detectOnnxExecutionProviders(ortMod);
      ortProviders = detected.providers;
      const hasHardwareProvider = detected.providers.some((p) => {
        const lower = p.toLowerCase();
        return (
          lower === 'coreml' ||
          lower === 'dml' ||
          lower === 'directml' ||
          lower === 'cuda' ||
          lower === 'tensorrt'
        );
      });
      if (hasHardwareProvider) {
        npu = true;
        npuBackend = detected.primaryBackend;
      } else {
        npu = false;
        npuBackend = '';
      }
    }
  } catch {
    ort = null;
    ortProviders = [];
    npu = false;
    npuBackend = '';
  }

  let tags = base.tags;
  try {
    const nvidia = await (opts.probeNvidiaGpu ?? probeNvidiaGpu)();
    if (nvidia) {
      gpuVendor = gpuVendor || 'nvidia';
      gpuRenderer = gpuRenderer || nvidia.name;
      const vramGb = Math.max(1, Math.round(nvidia.vramMb / 1024));
      tags = normalizeTags([...tags, 'nvidia', 'cuda', `vram-${vramGb}gb`]);
    }
  } catch {
    // Ignore nvidia-smi probe failures on non-NVIDIA hosts.
  }

  return {
    gpu,
    ort,
    ortProviders,
    capabilities: {
      ...base,
      webgpu,
      shaderF16,
      maxBufferSize,
      gpuVendor,
      gpuRenderer,
      gpuGflops,
      npu,
      npuBackend,
      tags
    }
  };
}

/**
 * Probes real native Node 24 OS resources and reports honest terminal capabilities
 * (no WebGPU, WebNN NPU, OPFS, or Wake Lock).
 */
export function probeNodeCapabilities(
  opts: ProbeNodeCapabilitiesOptions = {}
): DeviceCapabilities {
  const cores = Math.max(1, os.cpus().length);
  const memoryGb = Math.round((os.totalmem() / 1024 ** 3) * 10) / 10;
  const disk = probeDiskBytes(process.cwd());
  const platform = normalizePlatform(os.platform());
  const wasmSimd = detectWasmSimd();
  const cpuGflops =
    opts.runBenchmark === false
      ? 0
      : opts.benchmarkMs !== undefined
        ? benchmarkCpuGflops(opts.benchmarkMs)
        : benchmarkCpuGflops();
  const tags = normalizeTags(['node-cli', os.arch(), ...(opts.tags ?? [])]);

  return {
    webgpu: false,
    shaderF16: false,
    maxBufferSize: 0,
    wasmSimd,
    cores,
    memoryGb,
    opfs: false,
    wakeLock: false,
    platform,
    gpuVendor: '',
    gpuRenderer: '',
    npu: false,
    npuBackend: '',
    diskQuotaBytes: disk.quota,
    diskAvailableBytes: disk.available,
    cpuGflops,
    gpuGflops: 0,
    tags
  };
}

/**
 * Runs a headless terminal resource-provider worker that subscribes to a TabGrid
 * coordinator, executes tasks using `@tabgrid/engine`, streams human-readable or
 * NDJSON logs, and drains gracefully on SIGINT, SIGTERM, or `opts.signal`.
 */
export async function runTerminalWorker(opts: TerminalWorkerOptions): Promise<void> {
  const stdout = opts.stdout ?? ((line: string) => process.stdout.write(line + '\n'));
  const jsonMode = opts.json === true;
  const runBenchmark = opts.runBenchmark !== false;
  const normalizedUrl = opts.url.trim().replace(/\/+$/, '');
  const rawAuthToken =
    opts.authToken ?? process.env.TABGRID_AUTH_TOKEN ?? process.env.TABGRID_TOKEN;
  const authToken =
    rawAuthToken !== undefined && rawAuthToken.trim().length > 0
      ? rawAuthToken.trim()
      : undefined;
  const allowRemoteJsModules = opts.allowRemoteJsModules === true;
  const workerName = opts.name?.trim() || os.hostname();
  const concurrency = Math.max(1, Math.floor(opts.concurrency ?? 1));
  const explicitGpuConcurrency =
    opts.gpuConcurrency !== undefined && Number.isFinite(opts.gpuConcurrency)
      ? Math.max(0, Math.floor(opts.gpuConcurrency))
      : undefined;

  if (opts.signal?.aborted) {
    return;
  }

  let coordinatorOrigin: string | null = null;
  try {
    coordinatorOrigin = new URL(normalizedUrl).origin;
  } catch {
    coordinatorOrigin = null;
  }

  const sameOriginAuthFetch: typeof fetch | undefined =
    authToken && typeof globalThis.fetch === 'function'
      ? (input, init) => {
          const targetStr =
            typeof input === 'string'
              ? input
              : input instanceof URL
                ? input.href
                : input.url;
          let isSameOrigin = false;
          if (coordinatorOrigin) {
            try {
              isSameOrigin = new URL(targetStr, normalizedUrl).origin === coordinatorOrigin;
            } catch {
              isSameOrigin = false;
            }
          }
          if (!isSameOrigin) {
            return globalThis.fetch(input, init);
          }
          const headers = new Headers(
            init?.headers ?? (input instanceof Request ? input.headers : undefined)
          );
          if (!headers.has('authorization')) {
            headers.set('Authorization', `Bearer ${authToken}`);
          }
          return globalThis.fetch(input, { ...init, headers });
        }
      : undefined;

  const clientOptions: GridClientOptions & { authToken?: string } = {};
  if (authToken) {
    clientOptions.authToken = authToken;
  }
  if (sameOriginAuthFetch) {
    clientOptions.fetchImpl = sameOriginAuthFetch;
  }
  const client = new GridClient(normalizedUrl, clientOptions);
  const batteryReader = opts.readBattery ?? readHostBattery;
  const origHeartbeat = client.heartbeat.bind(client);
  client.heartbeat = async (workerId, body = {}) => {
    if (body.telemetry) {
      const battery = await batteryReader().catch(() => undefined);
      if (battery) {
        const enrichedTelemetry: RunnerPerformanceTelemetry = {
          ...body.telemetry,
          ...(body.telemetry.batteryLevel === undefined
            ? { batteryLevel: battery.batteryLevel }
            : {}),
          ...(body.telemetry.batteryCharging === undefined &&
          battery.batteryCharging !== undefined
            ? { batteryCharging: battery.batteryCharging }
            : {})
        };
        return origHeartbeat(workerId, { ...body, telemetry: enrichedTelemetry });
      }
    }
    return origHeartbeat(workerId, body);
  };
  const registry = createDefaultRegistry({ baseUrl: normalizedUrl });
  if (!allowRemoteJsModules) {
    const baseJsExecutor = registry.get('js-module');
    if (baseJsExecutor) {
      registry.register({
        kind: 'js-module',
        execute: async (ctx: ExecutorContext) => {
          const entrypoint = ctx.task.entrypoint;
          if (typeof entrypoint === 'string' && entrypoint.trim().length > 0) {
            assertSameOriginModuleUrl(entrypoint, normalizedUrl);
          }
          return baseJsExecutor.execute(ctx);
        }
      });
    }
  }
  const cacheOptions: OpfsAssetCacheOptions = {
    baseUrl: normalizedUrl,
    ...(sameOriginAuthFetch ? { fetchImpl: sameOriginAuthFetch } : {})
  };
  const cache = new OpfsAssetCache(cacheOptions);
  let registeredNativeOrt: OnnxRuntimeNodeModule | null = null;
  let registeredNativeGpu: GpuLike | null = null;

  const configureNativeBackends = (probed: ProbedNativeBackends): void => {
    if (probed.gpu && probed.gpu !== registeredNativeGpu) {
      registeredNativeGpu = probed.gpu;
      registry.register(new WebGpuComputeExecutor({ gpu: probed.gpu }));
      registry.register(new BuiltinDemoExecutor({ gpu: probed.gpu }));
    }
    if (probed.ort && probed.ort !== registeredNativeOrt) {
      registeredNativeOrt = probed.ort;
      registry.register(new OnnxRuntimeNodeExecutor(probed.ort, probed.ortProviders));
    }
  };

  const emitJson = (payload: Record<string, unknown>): void => {
    stdout(JSON.stringify(payload));
  };

  let subscribedWorkerId: string | undefined;
  let subscribed = false;
  let draining = false;
  let pendingDrainReason: string | null = null;
  let sseAbort: AbortController | null = null;
  const bufferedActivity: ActivityEntry[] = [];
  const bufferedOutput: Array<{ json: Record<string, unknown>; text: string }> = [];
  const pendingDropDiagnostics: CliDiagnosticReport[] = [];
  const MAX_PENDING_DROP_DIAGNOSTICS = 20;

  let prevState: VolunteerState | null = null;
  let lastReconnectAttempts = 0;
  let lastTelemetryRef: RunnerPerformanceTelemetry | undefined;
  let lastTelemetrySampledAt: number | undefined;
  let lastGoalKey: string | undefined;
  const lastCheckpointSeqByTask = new Map<string, number>();

  const emitStructured = (json: Record<string, unknown>, text: string): void => {
    if (!subscribed) {
      bufferedOutput.push({ json, text });
      return;
    }
    if (jsonMode) {
      emitJson(json);
    } else {
      stdout(text);
    }
  };

  const emitActivity = (entry: ActivityEntry): void => {
    if (jsonMode) {
      emitJson({
        event: 'activity',
        timestamp: entry.timestamp,
        level: entry.level,
        message: entry.message,
        ...(entry.taskId !== undefined ? { taskId: entry.taskId } : {}),
        ...(entry.jobId !== undefined ? { jobId: entry.jobId } : {}),
        ...(entry.durationMs !== undefined ? { durationMs: entry.durationMs } : {}),
        ...(entry.error !== undefined ? { error: entry.error } : {})
      });
    } else {
      stdout(formatActivityLine(entry));
    }
  };

  const queueDropDiagnostic = (report: CliDiagnosticReport): void => {
    void reportCliDiagnostic(normalizedUrl, report, globalThis.fetch, authToken).then((ok) => {
      if (!ok) {
        pendingDropDiagnostics.push(report);
        if (pendingDropDiagnostics.length > MAX_PENDING_DROP_DIAGNOSTICS) {
          pendingDropDiagnostics.shift();
        }
      }
    });
  };

  const flushDropDiagnostics = (): void => {
    if (pendingDropDiagnostics.length === 0) {
      return;
    }
    const batch = pendingDropDiagnostics.splice(0);
    for (const report of batch) {
      void reportCliDiagnostic(normalizedUrl, report, globalThis.fetch, authToken);
    }
  };

  const volunteerOpts: VolunteerNodeOptions & { authToken?: string } = {
    client,
    registry,
    cache,
    workerId: opts.workerId,
    workerName,
    tags: opts.tags,
    maxConcurrency: concurrency,
    gpuConcurrency: explicitGpuConcurrency,
    useWakeLock: false,
    runBenchmarkOnProbe: runBenchmark,
    heartbeatIntervalMs: opts.heartbeatIntervalMs,
    busyHeartbeatMs: opts.busyHeartbeatMs,
    maxMissedHeartbeats: opts.maxMissedHeartbeats,
    reconnectBaseMs: opts.reconnectBaseMs,
    reconnectMaxMs: opts.reconnectMaxMs,
    pollMinBackoffMs: opts.pollMinBackoffMs,
    pollMaxBackoffMs: opts.pollMaxBackoffMs,
    ...(authToken ? { authToken } : {}),
    probeFn: async (probeOpts) => {
      const probed = await probeNodeCapabilitiesAsync({
        tags: opts.tags,
        runBenchmark: probeOpts?.runBenchmark ?? runBenchmark,
        loadWebGpu: opts.loadWebGpu,
        loadOnnxRuntime: opts.loadOnnxRuntime
      });
      configureNativeBackends(probed);
      const hasGpu =
        probed.capabilities.webgpu ||
        probed.capabilities.gpuRenderer.trim().length > 0 ||
        probed.capabilities.tags.some((t) => {
          const lower = t.trim().toLowerCase();
          return lower === 'cuda' || lower === 'nvidia' || lower === 'gpu';
        });
      if (explicitGpuConcurrency === undefined && hasGpu) {
        node.setGpuConcurrency(1);
      }
      return probed.capabilities;
    },
    onActivity: (entry) => {
      if (entry.level === 'error' && !draining) {
        const context: Record<string, unknown> = {};
        if (entry.error !== undefined) {
          context.error = entry.error;
        }
        if (entry.durationMs !== undefined) {
          context.durationMs = entry.durationMs;
        }
        void reportCliDiagnostic(
          normalizedUrl,
          {
            level: 'error',
            category: entry.taskId ? 'task_failed' : 'worker_error',
            message: entry.message,
            timestamp: entry.timestamp,
            ...(subscribedWorkerId ? { workerId: subscribedWorkerId } : {}),
            ...(entry.taskId !== undefined ? { taskId: entry.taskId } : {}),
            ...(entry.jobId !== undefined ? { jobId: entry.jobId } : {}),
            ...(Object.keys(context).length > 0 ? { context } : {})
          },
          globalThis.fetch,
          authToken
        );
      }
      if (!subscribed) {
        bufferedActivity.push(entry);
        return;
      }
      emitActivity(entry);
    }
  };
  const node = new VolunteerNode(volunteerOpts);

  const handleStateChange = (
    state: VolunteerState,
    snapshot: VolunteerNodeSnapshot
  ): void => {
    const now = Date.now();
    const workerId = snapshot.worker?.id ?? subscribedWorkerId;

    if (state === 'reconnecting') {
      if (prevState !== 'reconnecting') {
        lastReconnectAttempts = snapshot.reconnectAttempts;
        emitStructured(
          {
            event: 'state',
            timestamp: now,
            state: 'reconnecting',
            ...(prevState !== null ? { previousState: prevState } : {}),
            connectionState: snapshot.connectionState,
            reconnectAttempts: snapshot.reconnectAttempts,
            ...(workerId ? { workerId } : {})
          },
          `[${formatTimeStamp(now)}] [WARN] State: reconnecting (attempt ${snapshot.reconnectAttempts}) – connection lost, waiting to recover...`
        );
        queueDropDiagnostic({
          level: 'warn',
          category: 'connection_lost',
          message: `Terminal worker lost connection to coordinator (previous state: ${prevState ?? 'unknown'})`,
          timestamp: now,
          ...(workerId ? { workerId } : {}),
          ...(snapshot.lastTaskId ? { taskId: snapshot.lastTaskId } : {}),
          context: {
            previousState: prevState,
            reconnectAttempts: snapshot.reconnectAttempts
          }
        });
      } else if (snapshot.reconnectAttempts > lastReconnectAttempts) {
        lastReconnectAttempts = snapshot.reconnectAttempts;
        emitStructured(
          {
            event: 'state',
            timestamp: now,
            state: 'reconnecting',
            connectionState: snapshot.connectionState,
            reconnectAttempts: snapshot.reconnectAttempts,
            ...(workerId ? { workerId } : {})
          },
          `[${formatTimeStamp(now)}] [WARN] Reconnecting (attempt ${snapshot.reconnectAttempts})...`
        );
      }
    } else if (prevState === 'reconnecting' && state === 'running') {
      const attempts = lastReconnectAttempts;
      lastReconnectAttempts = 0;
      emitStructured(
        {
          event: 'state',
          timestamp: now,
          state: 'running',
          previousState: 'reconnecting',
          connectionState: snapshot.connectionState,
          reconnectAttempts: 0,
          ...(workerId ? { workerId } : {})
        },
        `[${formatTimeStamp(now)}] [OK  ] State: reconnected and running`
      );
      flushDropDiagnostics();
      void reportCliDiagnostic(
        normalizedUrl,
        {
          level: 'info',
          category: 'connection_recovered',
          message: `Terminal worker reconnected to coordinator after ${attempts} attempt(s)`,
          timestamp: now,
          ...(workerId ? { workerId } : {}),
          ...(snapshot.lastTaskId ? { taskId: snapshot.lastTaskId } : {}),
          context: { reconnectAttempts: attempts }
        },
        globalThis.fetch,
        authToken
      );
    } else if (state === 'error' && prevState !== 'error') {
      const errMsg = snapshot.lastError ?? 'Worker entered error state';
      emitStructured(
        {
          event: 'state',
          timestamp: now,
          state: 'error',
          ...(prevState !== null ? { previousState: prevState } : {}),
          connectionState: snapshot.connectionState,
          error: errMsg,
          ...(workerId ? { workerId } : {})
        },
        `[${formatTimeStamp(now)}] [ERR ] State: error – ${errMsg}`
      );
    }

    prevState = state;

    if (snapshot.lastTelemetry) {
      const tel = snapshot.lastTelemetry;
      if (tel !== lastTelemetryRef || tel.sampledAt !== lastTelemetrySampledAt) {
        lastTelemetryRef = tel;
        lastTelemetrySampledAt = tel.sampledAt;
        emitStructured(
          {
            event: 'telemetry',
            timestamp: tel.sampledAt,
            ...(workerId ? { workerId } : {}),
            telemetry: tel,
            ...(snapshot.lastGoal ? { goal: snapshot.lastGoal } : {})
          },
          formatTelemetryLine(tel)
        );
      }
    }

    const activeTaskIds = new Set<string>();
    for (const task of snapshot.activeTasks) {
      activeTaskIds.add(task.id);
      const ckpt = task.checkpoint;
      if (!ckpt) {
        continue;
      }
      const prevSeq = lastCheckpointSeqByTask.get(task.id) ?? 0;
      if (ckpt.seq > prevSeq) {
        lastCheckpointSeqByTask.set(task.id, ckpt.seq);
        const ckptSummary: Record<string, unknown> = {
          seq: ckpt.seq,
          progress: ckpt.progress
        };
        if (ckpt.unitsDone !== undefined) ckptSummary.unitsDone = ckpt.unitsDone;
        if (ckpt.unitsTotal !== undefined) ckptSummary.unitsTotal = ckpt.unitsTotal;
        if (ckpt.stage !== undefined) ckptSummary.stage = ckpt.stage;
        if (ckpt.message !== undefined) ckptSummary.message = ckpt.message;
        emitStructured(
          {
            event: 'checkpoint',
            timestamp: ckpt.savedAt,
            ...(workerId ? { workerId } : {}),
            taskId: task.id,
            jobId: task.jobId,
            checkpoint: ckptSummary
          },
          formatCheckpointLine(task.key, ckpt)
        );
      }
    }
    for (const taskId of lastCheckpointSeqByTask.keys()) {
      if (!activeTaskIds.has(taskId)) {
        lastCheckpointSeqByTask.delete(taskId);
      }
    }

    if (snapshot.lastGoal) {
      const g = snapshot.lastGoal;
      const pct = Math.round(g.progress * 100);
      const goalKey = `${snapshot.lastTaskId ?? ''}:${pct}:${g.unitsDone ?? ''}:${g.unitsTotal ?? ''}:${g.stage ?? ''}:${g.message ?? ''}`;
      if (goalKey !== lastGoalKey) {
        lastGoalKey = goalKey;
        emitStructured(
          {
            event: 'goal',
            timestamp: now,
            ...(workerId ? { workerId } : {}),
            ...(snapshot.lastTaskId ? { taskId: snapshot.lastTaskId } : {}),
            goal: g
          },
          formatGoalLine(g, now)
        );
      }
    }
  };

  const unsubscribeState = node.onStateChange(handleStateChange);

  let stopPromise: Promise<void> | null = null;
  let resolveStopped: (() => void) | null = null;

  const stopped = new Promise<void>((resolve) => {
    resolveStopped = resolve;
  });

  const abortSse = (): void => {
    if (sseAbort) {
      sseAbort.abort();
      sseAbort = null;
    }
  };
  let reloadSeq = 0;

  const startReloadEventListener = (workerId: string): void => {
    if (sseAbort || typeof globalThis.fetch !== 'function') {
      return;
    }
    const controller = new AbortController();
    sseAbort = controller;

    const handleReloadFrame = (eventName: string, rawData: string): void => {
      if (!rawData) {
        return;
      }
      let parsed: unknown;
      try {
        parsed = JSON.parse(rawData);
      } catch {
        return;
      }
      if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
        return;
      }
      const ev = parsed as {
        type?: unknown;
        timestamp?: unknown;
        data?: { workerId?: unknown; reason?: unknown; buildVersion?: unknown };
      };
      const type = typeof ev.type === 'string' ? ev.type : eventName;
      if (type !== 'worker.reload') {
        return;
      }
      const data = ev.data;
      const targetWorkerId =
        typeof data?.workerId === 'string' && data.workerId.trim().length > 0
          ? data.workerId.trim()
          : undefined;
      if (targetWorkerId && targetWorkerId !== workerId) {
        return;
      }
      const buildVersion =
        typeof data?.buildVersion === 'string' && data.buildVersion.trim().length > 0
          ? data.buildVersion.trim()
          : 'unknown';
      const reason =
        typeof data?.reason === 'string' && data.reason.trim().length > 0
          ? data.reason.trim()
          : undefined;
      const timestamp =
        typeof ev.timestamp === 'number' && Number.isFinite(ev.timestamp)
          ? ev.timestamp
          : Date.now();
      const targetLabel = targetWorkerId ? `worker ${targetWorkerId}` : 'all workers';
      const reasonSuffix = reason ? ` (reason: ${reason})` : '';
      emitActivity({
        id: `reload-${++reloadSeq}`,
        timestamp,
        level: 'info',
        message: `Reload requested for ${targetLabel} – buildVersion=${buildVersion}${reasonSuffix}`
      });
    };

    const waitRetry = (ms: number): Promise<void> =>
      new Promise((resolve) => {
        if (controller.signal.aborted) {
          resolve();
          return;
        }
        const timer = setTimeout(() => {
          controller.signal.removeEventListener('abort', onAbortWait);
          resolve();
        }, ms);
        timer.unref?.();
        const onAbortWait = (): void => {
          clearTimeout(timer);
          resolve();
        };
        controller.signal.addEventListener('abort', onAbortWait, { once: true });
      });

    void (async () => {
      const MAX_SSE_BUFFER_BYTES = 256 * 1024;
      while (!controller.signal.aborted) {
        try {
          const sseHeaders: Record<string, string> = { Accept: 'text/event-stream' };
          if (authToken) {
            sseHeaders.Authorization = `Bearer ${authToken}`;
          }
          const res = await fetch(`${normalizedUrl}/api/events`, {
            headers: sseHeaders,
            signal: controller.signal
          });
          if (!res.ok || !res.body) {
            await res.body?.cancel().catch(() => {});
            await waitRetry(1000);
            continue;
          }
          const reader = res.body.getReader();
          const decoder = new TextDecoder();
          let buffer = '';
          let currentEvent = '';
          let currentDataLines: string[] = [];
          let currentDataBytes = 0;
          let discardingOversizedFrame = false;
          let discardingLine = false;

          const processLines = (lines: string[]): void => {
            for (const line of lines) {
              if (line.length === 0) {
                if (!discardingOversizedFrame && currentDataLines.length > 0) {
                  handleReloadFrame(currentEvent, currentDataLines.join('\n'));
                }
                discardingOversizedFrame = false;
                currentEvent = '';
                currentDataLines = [];
                currentDataBytes = 0;
              } else if (discardingOversizedFrame) {
                continue;
              } else if (line.startsWith(':')) {
                continue;
              } else if (line.startsWith('event:')) {
                currentEvent = line.slice(6).trim();
              } else if (line.startsWith('data:')) {
                const piece = line.slice(5).trimStart();
                currentDataBytes += Buffer.byteLength(piece, 'utf8') + 1;
                if (currentDataBytes > MAX_SSE_BUFFER_BYTES) {
                  discardingOversizedFrame = true;
                  currentEvent = '';
                  currentDataLines = [];
                  currentDataBytes = 0;
                  continue;
                }
                currentDataLines.push(piece);
              }
            }
          };

          while (!controller.signal.aborted) {
            const { value, done } = await reader.read();
            if (done) {
              if (!discardingLine) {
                buffer += decoder.decode();
                if (buffer.length > 0) {
                  processLines(buffer.split(/\r?\n/));
                }
              }
              if (!discardingOversizedFrame && currentDataLines.length > 0) {
                handleReloadFrame(currentEvent, currentDataLines.join('\n'));
              }
              break;
            }
            let chunkText = decoder.decode(value, { stream: true });
            if (discardingLine) {
              const nlIdx = chunkText.indexOf('\n');
              if (nlIdx === -1) {
                continue;
              }
              chunkText = chunkText.slice(nlIdx + 1);
              discardingLine = false;
            }
            buffer += chunkText;
            const lines = buffer.split(/\r?\n/);
            buffer = lines.pop() ?? '';
            processLines(lines);
            if (Buffer.byteLength(buffer, 'utf8') > MAX_SSE_BUFFER_BYTES) {
              buffer = '';
              currentEvent = '';
              currentDataLines = [];
              currentDataBytes = 0;
              discardingOversizedFrame = true;
              discardingLine = true;
            }
          }
        } catch {
          // Never crash the worker on SSE disconnect or transient fetch errors.
        }
        if (!controller.signal.aborted) {
          await waitRetry(1000);
        }
      }
    })();
  };

  const triggerDrain = (reason: string): void => {
    if (!subscribed) {
      pendingDrainReason = pendingDrainReason ?? reason;
      return;
    }
    if (stopPromise) {
      return;
    }
    draining = true;
    abortSse();
    if (jsonMode) {
      emitJson({
        event: 'draining',
        timestamp: Date.now(),
        reason,
        ...(subscribedWorkerId ? { workerId: subscribedWorkerId } : {})
      });
    } else {
      stdout(`Received ${reason}; draining active task(s) before exit...`);
    }
    stopPromise = node
      .drainAndStop()
      .catch(() => node.stopNow().catch(() => {}))
      .finally(() => {
        resolveStopped?.();
      });
  };

  const onSigint = (): void => triggerDrain('SIGINT');
  const onSigterm = (): void => triggerDrain('SIGTERM');
  const onAbort = (): void => triggerDrain('abort');

  const detachSignals = (): void => {
    process.removeListener('SIGINT', onSigint);
    process.removeListener('SIGTERM', onSigterm);
    opts.signal?.removeEventListener('abort', onAbort);
  };

  process.once('SIGINT', onSigint);
  process.once('SIGTERM', onSigterm);
  opts.signal?.addEventListener('abort', onAbort, { once: true });

  try {
    const worker = await node.subscribe();
    subscribed = true;
    subscribedWorkerId = worker.id;
    const caps = node.getCapabilities() ?? worker.capabilities;
    const effectiveGpuConcurrency = node.getGpuConcurrency();

    if (jsonMode) {
      emitJson({
        event: 'subscribed',
        timestamp: Date.now(),
        url: normalizedUrl,
        worker: {
          id: worker.id,
          name: worker.name ?? workerName,
          status: worker.status
        },
        concurrency,
        ...(Number.isFinite(effectiveGpuConcurrency)
          ? { gpuConcurrency: effectiveGpuConcurrency }
          : {}),
        capabilities: caps
      });
    } else {
      stdout(
        formatCapabilityBanner({
          url: normalizedUrl,
          workerId: worker.id,
          workerName: worker.name ?? workerName,
          concurrency,
          ...(Number.isFinite(effectiveGpuConcurrency)
            ? { gpuConcurrency: effectiveGpuConcurrency }
            : {}),
          caps
        })
      );
    }

    for (const entry of bufferedActivity.splice(0)) {
      emitActivity(entry);
    }
    for (const item of bufferedOutput.splice(0)) {
      if (jsonMode) {
        emitJson(item.json);
      } else {
        stdout(item.text);
      }
    }

    if (pendingDrainReason) {
      triggerDrain(pendingDrainReason);
    } else if (opts.signal?.aborted) {
      triggerDrain('abort');
    } else {
      startReloadEventListener(worker.id);
    }

    await stopped;
    unsubscribeState();

    if (jsonMode) {
      emitJson({
        event: 'stopped',
        timestamp: Date.now(),
        workerId: worker.id
      });
    } else {
      stdout(`Worker ${worker.id} stopped cleanly.`);
    }
  } catch (err) {
    if (opts.reportFatalDiagnostic !== false) {
      const message = err instanceof Error ? err.message : String(err);
      const stack = err instanceof Error ? err.stack : undefined;
      void reportCliDiagnostic(
        normalizedUrl,
        {
          level: 'error',
          category: 'uncaught_exception',
          message,
          ...(stack !== undefined ? { stack } : {}),
          ...(subscribedWorkerId ? { workerId: subscribedWorkerId } : {})
        },
        globalThis.fetch,
        authToken
      );
    }
    throw err;
  } finally {
    abortSse();
    unsubscribeState();
    if (!subscribed) {
      for (const entry of bufferedActivity.splice(0)) {
        emitActivity(entry);
      }
      for (const item of bufferedOutput.splice(0)) {
        if (jsonMode) {
          emitJson(item.json);
        } else {
          stdout(item.text);
        }
      }
    }
    detachSignals();
  }
}
