import { execFile, spawn, type ChildProcess } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import fs from 'node:fs';
import { readdir, readFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import {
  isGpuTask,
  TABGRID_RESTART_EXIT_CODE,
  type AssetRef,
  type CommandOutputFileHash,
  type CommandProvenance,
  type DeviceCapabilities,
  type GridEvent,
  type LiveChildProcessVitals,
  type LiveGpuVitals,
  type LiveWorkerVitals,
  type MlFramework,
  type NativeGpuBackend,
  type RunnerPerformanceTelemetry,
  type TaskCheckpoint,
  type TaskGoalTelemetry
} from '@tabgrid/protocol';
import {
  benchmarkCpuGflops,
  benchmarkGpuGflops,
  BuiltinDemoExecutor,
  computeRobustMedian,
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
  type LiveVitalsSampleContext,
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
  vramUsedMb?: number;
  gpuUtilPct?: number;
}

export interface AppleSiliconGpuInfo {
  name: string;
  unifiedMemoryMb: number;
}

export interface PythonMlStackInfo {
  frameworks: MlFramework[];
  hasMlx: boolean;
}

export interface DetectedPythonMlEnvironment {
  executable: string;
  version?: string;
  torch: string | boolean;
  mps: boolean;
  cuda: boolean;
  mlx: string | boolean;
  onnxruntime: string | boolean;
  frameworks: MlFramework[];
  hasMlx: boolean;
  capability: NonNullable<DeviceCapabilities['python']>;
}

export interface DetectPythonMlEnvironmentOptions {
  env?: NodeJS.ProcessEnv;
  homeDir?: string;
  pathExistsFn?: (filePath: string) => boolean;
  execFileFn?: (
    file: string,
    args: string[],
    options: { timeout?: number; windowsHide?: boolean },
    callback: (err: Error | null, stdout: string, stderr: string) => void
  ) => void;
  timeoutMs?: number;
}

export interface BenchmarkNodeCpuOptions {
  threads?: number;
  benchmarkMs?: number;
  warmupMs?: number;
  roundMs?: number;
  rounds?: number;
  matrixSize?: number;
  timeoutMs?: number;
}

export interface ProbeNodeCapabilitiesOptions {
  tags?: string[];
  runBenchmark?: boolean;
  benchmarkMs?: number;
  allowTrustedCommands?: boolean;
  loadWebGpu?: () => Promise<NodeWebGpuModule | null>;
  loadOnnxRuntime?: () => Promise<OnnxRuntimeNodeModule | null>;
  probeNvidiaGpu?: () => Promise<NvidiaGpuInfo | null>;
  probeAppleSiliconGpu?: () => Promise<AppleSiliconGpuInfo | null>;
  probePythonMlStack?: () => Promise<PythonMlStackInfo | null>;
  detectPythonMlEnvironment?: () => Promise<DetectedPythonMlEnvironment | null>;
  benchmarkCpuMultiCore?: (opts?: BenchmarkNodeCpuOptions) => Promise<number>;
  benchmarkNativeGpu?: (backend: 'cuda' | 'mps' | 'mlx') => Promise<number>;
  gpuBenchmarkCachePath?: string | null;
}

function parseOptionalMetric(raw: string | undefined): number | undefined {
  if (raw === undefined) {
    return undefined;
  }
  const value = Number.parseFloat(raw.trim());
  if (!Number.isFinite(value) || value < 0) {
    return undefined;
  }
  return Math.round(value);
}

/**
 * Parses `nvidia-smi` CSV output (either 3-column `name,memory.total,driver_version`
 * or 5-column `name,memory.total,memory.used,utilization.gpu,driver_version`)
 * into structured GPU info (first GPU line). Returns null on empty or malformed output.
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
  if (!name || !Number.isFinite(vramMb) || vramMb <= 0) {
    return null;
  }
  if (parts.length >= 5) {
    const vramUsedMb = parseOptionalMetric(parts[2]);
    const gpuUtilPct = parseOptionalMetric(parts[3]);
    const driverVersion = parts[4]!;
    return {
      name,
      vramMb: Math.round(vramMb),
      driverVersion,
      ...(vramUsedMb !== undefined ? { vramUsedMb } : {}),
      ...(gpuUtilPct !== undefined ? { gpuUtilPct } : {})
    };
  }
  const driverVersion = parts[2]!;
  return {
    name,
    vramMb: Math.round(vramMb),
    driverVersion
  };
}

/**
 * Probes a local NVIDIA GPU via `nvidia-smi`, including memory used and
 * utilization telemetry so active GPU training jobs are never disturbed.
 * Returns null cleanly on machines without NVIDIA drivers or `nvidia-smi`.
 */
export function probeNvidiaGpu(): Promise<NvidiaGpuInfo | null> {
  return new Promise((resolve) => {
    try {
      execFile(
        'nvidia-smi',
        [
          '--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version',
          '--format=csv,noheader,nounits'
        ],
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

/**
 * Parses macOS `sysctl -n machdep.cpu.brand_string`, `sysctl -n hw.memsize`, and
 * optional `system_profiler SPDisplaysDataType` output into Apple Silicon GPU &
 * unified memory info. Returns null on non-Apple-Silicon hosts.
 */
export function parseAppleSiliconInfo(
  brandString: string,
  memSizeRaw?: string,
  systemProfilerOutput?: string
): AppleSiliconGpuInfo | null {
  const trimmedBrand = brandString.trim();
  const profiler = systemProfilerOutput ?? '';

  const profilerChipMatch =
    /Chipset Model:\s*(Apple\s+M[^\r\n]+)/i.exec(profiler) ??
    /\b(Apple\s+M\d+(?:\s+(?:Pro|Max|Ultra))?)\b/i.exec(profiler);
  const brandMatch = /\b(Apple\s+M\d+(?:\s+(?:Pro|Max|Ultra))?)\b/i.exec(trimmedBrand);
  const isGenericApple = /^apple\b/i.test(trimmedBrand);

  const name = profilerChipMatch?.[1]?.trim() || brandMatch?.[1]?.trim() || (isGenericApple ? trimmedBrand : '');
  if (!name) {
    return null;
  }

  let unifiedMemoryMb = 0;
  if (typeof memSizeRaw === 'string' && memSizeRaw.trim().length > 0) {
    const memBytes = Number.parseFloat(memSizeRaw.trim());
    if (Number.isFinite(memBytes) && memBytes > 0) {
      unifiedMemoryMb = Math.round(memBytes / (1024 * 1024));
    }
  }
  if (unifiedMemoryMb <= 0 && profiler) {
    const memGbMatch = /Memory:\s*(\d+(?:\.\d+)?)\s*GB/i.exec(profiler);
    if (memGbMatch) {
      const gb = Number.parseFloat(memGbMatch[1]!);
      if (Number.isFinite(gb) && gb > 0) {
        unifiedMemoryMb = Math.round(gb * 1024);
      }
    }
  }

  return {
    name,
    unifiedMemoryMb
  };
}

function execFileStdout(
  file: string,
  args: string[],
  timeoutMs: number,
  cwd?: string
): Promise<string | null> {
  return new Promise((resolve) => {
    try {
      execFile(
        file,
        args,
        { timeout: timeoutMs, windowsHide: true, ...(cwd !== undefined ? { cwd } : {}) },
        (err, stdout) => {
          if (err || typeof stdout !== 'string') {
            resolve(null);
            return;
          }
          resolve(stdout);
        }
      );
    } catch {
      resolve(null);
    }
  });
}

/**
 * Probes macOS Apple Silicon Metal/MPS GPU and Unified Memory via `sysctl`
 * (with `system_profiler SPDisplaysDataType` fallback). Returns null cleanly on
 * non-macOS or Intel Mac hosts.
 */
export async function probeAppleSiliconGpu(
  platform: string = os.platform()
): Promise<AppleSiliconGpuInfo | null> {
  if (platform !== 'darwin') {
    return null;
  }
  const [brandOut, memOut] = await Promise.all([
    execFileStdout('sysctl', ['-n', 'machdep.cpu.brand_string'], 1_500),
    execFileStdout('sysctl', ['-n', 'hw.memsize'], 1_500)
  ]);

  const brand = brandOut ?? '';
  let profilerOut: string | undefined;
  const hasBrandM = /\bApple\s+M\d/i.test(brand);
  const isIntel = /\bintel\b/i.test(brand);
  if (!hasBrandM && !isIntel) {
    profilerOut = (await execFileStdout('system_profiler', ['SPDisplaysDataType'], 2_000)) ?? undefined;
  }

  const parsed = parseAppleSiliconInfo(brand, memOut ?? undefined, profilerOut);
  if (!parsed) {
    return null;
  }
  if (parsed.unifiedMemoryMb <= 0) {
    const totalMemMb = Math.round(os.totalmem() / (1024 * 1024));
    if (Number.isFinite(totalMemMb) && totalMemMb > 0) {
      return { ...parsed, unifiedMemoryMb: totalMemMb };
    }
  }
  return parsed;
}

const VALID_PYTHON_ML_FRAMEWORKS: ReadonlySet<string> = new Set<MlFramework>([
  'pytorch',
  'pytorch-cuda',
  'pytorch-mps',
  'mlx',
  'onnxruntime'
]);

/**
 * Parses stdout JSON from the Python ML stack probe into validated frameworks.
 */
export function parsePythonMlProbeOutput(output: string): PythonMlStackInfo {
  const trimmed = output.trim();
  if (!trimmed) {
    return { frameworks: [], hasMlx: false };
  }
  try {
    const parsed = JSON.parse(trimmed) as unknown;
    if (!Array.isArray(parsed)) {
      return { frameworks: [], hasMlx: false };
    }
    const frameworks: MlFramework[] = [];
    const seen = new Set<string>();
    for (const item of parsed) {
      if (typeof item === 'string' && VALID_PYTHON_ML_FRAMEWORKS.has(item) && !seen.has(item)) {
        seen.add(item);
        frameworks.push(item as MlFramework);
      }
    }
    return {
      frameworks,
      hasMlx: seen.has('mlx')
    };
  } catch {
    return { frameworks: [], hasMlx: false };
  }
}

const PYTHON_ML_PROBE_SCRIPT = [
  'import importlib.util, json',
  'out = []',
  "if importlib.util.find_spec('torch') is not None:",
  '  try:',
  '    import torch',
  "    out.append('pytorch')",
  "    if getattr(torch, 'cuda', None) and torch.cuda.is_available():",
  "      out.append('pytorch-cuda')",
  "    mps = getattr(getattr(torch, 'backends', None), 'mps', None)",
  '    if mps and mps.is_available():',
  "      out.append('pytorch-mps')",
  '  except Exception:',
  "    out.append('pytorch')",
  "if importlib.util.find_spec('mlx') is not None:",
  "  out.append('mlx')",
  'print(json.dumps(out))'
].join('\n');

const PYTHON_ENV_PROBE_SCRIPT = [
  'import importlib.util, json, platform, sys',
  'out = {',
  "  'executable': sys.executable or '',",
  "  'version': platform.python_version(),",
  "  'torch': False,",
  "  'mps': False,",
  "  'cuda': False,",
  "  'mlx': False,",
  "  'onnxruntime': False",
  '}',
  "if importlib.util.find_spec('torch') is not None:",
  '  try:',
  '    import torch',
  "    out['torch'] = getattr(torch, '__version__', True) or True",
  "    out['cuda'] = bool(getattr(torch, 'cuda', None) and torch.cuda.is_available())",
  "    mps = getattr(getattr(torch, 'backends', None), 'mps', None)",
  "    out['mps'] = bool(mps and mps.is_available())",
  '  except Exception:',
  "    out['torch'] = True",
  "if importlib.util.find_spec('mlx') is not None:",
  '  try:',
  '    import mlx',
  "    out['mlx'] = getattr(mlx, '__version__', True) or True",
  '  except Exception:',
  "    out['mlx'] = True",
  "if importlib.util.find_spec('onnxruntime') is not None:",
  '  try:',
  '    import onnxruntime as ort',
  "    out['onnxruntime'] = getattr(ort, '__version__', True) or True",
  '  except Exception:',
  "    out['onnxruntime'] = True",
  'print(json.dumps(out))'
].join('\n');

function normalizePythonPkgValue(raw: unknown): string | boolean {
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    return trimmed.length > 0 ? trimmed : false;
  }
  return Boolean(raw);
}

/**
 * Parses JSON output from `PYTHON_ENV_PROBE_SCRIPT` into a validated
 * `DetectedPythonMlEnvironment` structure. Returns null on malformed output.
 */
export function parsePythonEnvProbeOutput(
  output: string,
  fallbackExecutable: string
): DetectedPythonMlEnvironment | null {
  const trimmed = output.trim();
  if (!trimmed) {
    return null;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    return null;
  }
  const rec = parsed as Record<string, unknown>;
  const executable =
    typeof rec.executable === 'string' && rec.executable.trim().length > 0
      ? rec.executable.trim()
      : fallbackExecutable;
  const version =
    typeof rec.version === 'string' && rec.version.trim().length > 0
      ? rec.version.trim()
      : undefined;
  const torch = normalizePythonPkgValue(rec.torch);
  const mps = Boolean(rec.mps);
  const cuda = Boolean(rec.cuda);
  const mlx = normalizePythonPkgValue(rec.mlx);
  const onnxruntime = normalizePythonPkgValue(rec.onnxruntime);

  const frameworks: MlFramework[] = [];
  if (torch) {
    frameworks.push('pytorch');
    if (cuda) {
      frameworks.push('pytorch-cuda');
    }
    if (mps) {
      frameworks.push('pytorch-mps');
    }
  }
  if (mlx) {
    frameworks.push('mlx');
  }
  if (onnxruntime) {
    frameworks.push('onnxruntime');
  }

  return {
    executable,
    ...(version !== undefined ? { version } : {}),
    torch,
    mps,
    cuda,
    mlx,
    onnxruntime,
    frameworks,
    hasMlx: Boolean(mlx),
    capability: {
      path: executable,
      ...(version !== undefined ? { version } : {}),
      packages: {
        torch,
        mps,
        cuda,
        mlx,
        onnxruntime
      }
    }
  };
}

/**
 * Discovers a Python ML runtime in priority order:
 * `env.TABGRID_PYTHON`, `~/.tabgrid-venv/bin/python`,
 * `~/.tabgrid-venv/Scripts/python.exe`, `python3`, `python`.
 * Runs a single fast (< 5s) JSON probe script and gracefully falls back on
 * error or timeout without ever throwing.
 */
export async function detectPythonMlEnvironment(
  opts: DetectPythonMlEnvironmentOptions = {}
): Promise<DetectedPythonMlEnvironment | null> {
  const env = opts.env ?? process.env;
  const homeDir = opts.homeDir ?? os.homedir();
  const totalBudgetMs =
    opts.timeoutMs !== undefined && Number.isFinite(opts.timeoutMs) && opts.timeoutMs > 0
      ? Math.min(4_900, Math.floor(opts.timeoutMs))
      : 4_500;
  const deadline = Date.now() + totalBudgetMs;
  const pathExists =
    opts.pathExistsFn ?? (opts.execFileFn ? () => true : fs.existsSync);
  const execFn =
    opts.execFileFn ??
    ((
      file: string,
      args: string[],
      execOpts: { timeout?: number; windowsHide?: boolean },
      cb: (err: Error | null, stdout: string, stderr: string) => void
    ) => {
      execFile(file, args, execOpts, cb);
    });

  const rawCandidates = [
    env.TABGRID_PYTHON?.trim(),
    path.join(homeDir, '.tabgrid-venv', 'bin', 'python'),
    path.join(homeDir, '.tabgrid-venv', 'Scripts', 'python.exe'),
    'python3',
    'python'
  ];

  const candidates: string[] = [];
  const seen = new Set<string>();
  for (const c of rawCandidates) {
    if (c && c.length > 0 && !seen.has(c)) {
      seen.add(c);
      candidates.push(c);
    }
  }

  for (const bin of candidates) {
    const remainingMs = deadline - Date.now();
    if (remainingMs <= 0) {
      break;
    }
    const isFilesystemPath =
      path.isAbsolute(bin) || bin.includes('/') || bin.includes('\\');
    if (isFilesystemPath && !pathExists(bin)) {
      continue;
    }
    const perCandidateTimeoutMs = Math.max(1, remainingMs);

    const out = await new Promise<string | null>((resolve) => {
      let settled = false;
      const timer = setTimeout(() => {
        if (!settled) {
          settled = true;
          resolve(null);
        }
      }, perCandidateTimeoutMs + 50);
      timer.unref?.();

      try {
        execFn(
          bin,
          ['-c', PYTHON_ENV_PROBE_SCRIPT],
          { timeout: perCandidateTimeoutMs, windowsHide: true },
          (err, stdout) => {
            if (settled) {
              return;
            }
            settled = true;
            clearTimeout(timer);
            if (err || typeof stdout !== 'string') {
              resolve(null);
              return;
            }
            resolve(stdout);
          }
        );
      } catch {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          resolve(null);
        }
      }
    });

    if (out !== null) {
      const parsed = parsePythonEnvProbeOutput(out, bin);
      if (parsed) {
        return parsed;
      }
    }
  }

  return null;
}

/**
 * Fast non-blocking probe for Python ML frameworks (`torch` / `mlx`).
 * Never throws or blocks longer than ~4.5s if Python is unavailable.
 */
export async function probePythonMlStack(): Promise<PythonMlStackInfo> {
  const detected = await detectPythonMlEnvironment();
  if (detected) {
    return {
      frameworks: detected.frameworks,
      hasMlx: detected.hasMlx
    };
  }
  const candidates = process.platform === 'win32' ? ['python', 'python3'] : ['python3', 'python'];
  for (const bin of candidates) {
    const out = await execFileStdout(bin, ['-c', PYTHON_ML_PROBE_SCRIPT], 2_000);
    if (out !== null) {
      const parsed = parsePythonMlProbeOutput(out);
      if (parsed.frameworks.length > 0 || out.trim().startsWith('[')) {
        return parsed;
      }
    }
  }
  return { frameworks: [], hasMlx: false };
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

const DEFAULT_GPU_TELEMETRY_INTERVAL_MS = 15_000;

export interface PeriodicGpuTelemetryCacheState {
  lastSampledAt: number | null;
  lastValue: LiveGpuVitals | undefined;
  inFlight: Promise<LiveGpuVitals | undefined> | null;
}

export function createPeriodicGpuTelemetryCache(): PeriodicGpuTelemetryCacheState {
  return {
    lastSampledAt: null,
    lastValue: undefined,
    inFlight: null
  };
}

let defaultPeriodicGpuCache: PeriodicGpuTelemetryCacheState =
  createPeriodicGpuTelemetryCache();

export function resetPeriodicGpuTelemetryCache(): void {
  defaultPeriodicGpuCache = createPeriodicGpuTelemetryCache();
}

export interface SamplePeriodicGpuTelemetryOptions {
  capabilities?: Pick<
    DeviceCapabilities,
    'nativeGpuBackends' | 'gpuVendor' | 'gpuRenderer' | 'unifiedMemoryMb' | 'tags'
  > | null;
  platform?: string;
  arch?: string;
  now?: () => number;
  minIntervalMs?: number;
  execNvidiaSmiFn?: () => Promise<string | null>;
  readMemoryFn?: () => { freeBytes: number; totalBytes: number };
  probeMacOsMemoryPressureFn?: () => Promise<string | undefined>;
  forceRefresh?: boolean;
  cacheState?: PeriodicGpuTelemetryCacheState;
}

/**
 * Parses 3-column `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits`
 * CSV output into `LiveGpuVitals`. Returns undefined on empty or malformed output.
 */
export function parseNvidiaSmiTelemetryOutput(
  output: string,
  gpuName?: string
): LiveGpuVitals | undefined {
  const firstLine = output
    .split(/\r?\n/)
    .map((line) => line.trim())
    .find((line) => line.length > 0);
  if (!firstLine) {
    return undefined;
  }
  const parts = firstLine.split(',').map((part) => part.trim());
  if (parts.length < 3) {
    return undefined;
  }
  const rawUtil = parseOptionalMetric(parts[0]);
  const vramUsedMb = parseOptionalMetric(parts[1]);
  const vramTotalMb = parseOptionalMetric(parts[2]);
  if (rawUtil === undefined && vramUsedMb === undefined && vramTotalMb === undefined) {
    return undefined;
  }
  const gpuUtilPct =
    rawUtil !== undefined ? Math.max(0, Math.min(100, rawUtil)) : undefined;
  const trimmedName = gpuName?.trim();
  return {
    backend: 'cuda',
    ...(trimmedName ? { name: trimmedName } : {}),
    ...(gpuUtilPct !== undefined ? { gpuUtilPct } : {}),
    ...(vramUsedMb !== undefined ? { vramUsedMb } : {}),
    ...(vramTotalMb !== undefined ? { vramTotalMb } : {})
  };
}

/**
 * Lightweight, throttled (>= 15s cache) non-blocking GPU and unified-memory
 * probe for periodic worker heartbeats. Never throws or blocks heartbeat delivery.
 */
export async function samplePeriodicGpuTelemetry(
  opts: SamplePeriodicGpuTelemetryOptions = {}
): Promise<LiveGpuVitals | undefined> {
  const cache = opts.cacheState ?? defaultPeriodicGpuCache;
  const nowFn = opts.now ?? Date.now;
  const now = nowFn();
  const minIntervalMs =
    opts.minIntervalMs !== undefined && Number.isFinite(opts.minIntervalMs)
      ? Math.max(0, opts.minIntervalMs)
      : DEFAULT_GPU_TELEMETRY_INTERVAL_MS;

  if (
    !opts.forceRefresh &&
    cache.lastSampledAt !== null &&
    now - cache.lastSampledAt < minIntervalMs
  ) {
    return cache.lastValue ? { ...cache.lastValue } : undefined;
  }

  if (!opts.forceRefresh && cache.inFlight) {
    const val = await cache.inFlight;
    return val ? { ...val } : undefined;
  }

  const runProbe = async (): Promise<LiveGpuVitals | undefined> => {
    const caps = opts.capabilities ?? undefined;
    const platform = opts.platform ?? os.platform();
    const arch = opts.arch ?? os.arch();
    const hasCuda = nodeHasCudaCapabilities(caps);

    if (hasCuda) {
      try {
        const execNvidia =
          opts.execNvidiaSmiFn ??
          (() =>
            execFileStdout(
              'nvidia-smi',
              [
                '--query-gpu=utilization.gpu,memory.used,memory.total',
                '--format=csv,noheader,nounits'
              ],
              1_500
            ));
        const raw = await execNvidia();
        if (raw) {
          return parseNvidiaSmiTelemetryOutput(raw, caps?.gpuRenderer);
        }
      } catch {
        return undefined;
      }
      return undefined;
    }

    if (platform === 'darwin' && arch === 'arm64') {
      try {
        const mem = opts.readMemoryFn
          ? opts.readMemoryFn()
          : { freeBytes: os.freemem(), totalBytes: os.totalmem() };
        if (
          !Number.isFinite(mem.totalBytes) ||
          mem.totalBytes <= 0 ||
          !Number.isFinite(mem.freeBytes) ||
          mem.freeBytes < 0
        ) {
          return undefined;
        }
        const totalMb = Math.round(mem.totalBytes / (1024 * 1024));
        let freeMb = Math.round(mem.freeBytes / (1024 * 1024));
        let freePct = Math.round((mem.freeBytes / mem.totalBytes) * 100);
        let macPressure: string | undefined;
        if (opts.probeMacOsMemoryPressureFn || !opts.readMemoryFn) {
          const probePressure =
            opts.probeMacOsMemoryPressureFn ?? (() => probeMacOsMemoryPressure(platform));
          macPressure = await probePressure().catch(() => undefined);
          if (macPressure && !opts.readMemoryFn) {
            const pctMatch = /(\d{1,3})%\s*free/i.exec(macPressure);
            if (pctMatch) {
              const parsedPct = Number.parseInt(pctMatch[1]!, 10);
              if (Number.isFinite(parsedPct) && parsedPct >= 0 && parsedPct <= 100) {
                freePct = parsedPct;
                freeMb = Math.round((totalMb * freePct) / 100);
              }
            }
          }
        }
        const usedMb = Math.max(0, totalMb - freeMb);
        const level = freePct < 15 ? 'critical' : freePct < 35 ? 'warn' : 'normal';
        const backends = new Set(
          (caps?.nativeGpuBackends ?? []).map((b) => String(b).toLowerCase())
        );
        const backend = backends.has('mlx')
          ? 'mlx'
          : backends.has('mps')
            ? 'mps'
            : 'metal';
        return {
          backend,
          name: caps?.gpuRenderer || 'Apple Silicon GPU',
          unifiedMemoryMb: caps?.unifiedMemoryMb ?? totalMb,
          vramTotalMb: totalMb,
          vramUsedMb: usedMb,
          memoryPressure: macPressure ?? `${level} (${freePct}% free)`
        };
      } catch {
        return undefined;
      }
    }

    return undefined;
  };

  let promise!: Promise<LiveGpuVitals | undefined>;
  promise = runProbe()
    .catch(() => undefined)
    .then((value) => {
      if (cache.inFlight === promise) {
        cache.lastSampledAt = nowFn();
        cache.lastValue = value ? { ...value } : undefined;
        cache.inFlight = null;
      }
      return value;
    });

  cache.inFlight = promise;
  const result = await promise;
  return result ? { ...result } : undefined;
}

export interface TerminalWorkerOptions {
  url: string;
  authToken?: string;
  cfAccessClientId?: string;
  cfAccessClientSecret?: string;
  name?: string;
  concurrency?: number;
  gpuConcurrency?: number;
  tags?: string[];
  runBenchmark?: boolean;
  /** Allow js-module entrypoints from origins other than the coordinator (default false). */
  allowRemoteJsModules?: boolean;
  /** Explicitly opt in to running trusted native `'command'` tasks (default false). */
  allowTrustedCommands?: boolean;
  /** Optional basename allowlist for `CommandExecutor` when trusted commands are enabled. */
  allowedCommandPrefixes?: string[];
  json?: boolean;
  signal?: AbortSignal;
  stdout?: (s: string) => void;
  workerId?: string;
  /** Disable persistent workerId storage and generate a fresh UUID for this run. */
  ephemeralId?: boolean;
  /** Optional directory override for persistent workerId files (defaults to `~/.tabgrid`). */
  workerIdDir?: string;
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
  /** Optional override for NVIDIA GPU probing in tests. */
  probeNvidiaGpu?: () => Promise<NvidiaGpuInfo | null>;
  /** Optional override for Apple Silicon GPU probing in tests. */
  probeAppleSiliconGpu?: () => Promise<AppleSiliconGpuInfo | null>;
  /** Optional override for Python ML stack probing in tests. */
  probePythonMlStack?: () => Promise<PythonMlStackInfo | null>;
  /** Optional battery sampler override for tests. */
  readBattery?: () => Promise<HostBatteryReading | undefined>;
  /** Optional macOS memory pressure probe override for tests. */
  probeMacOsMemoryPressure?: () => Promise<string | undefined>;
  /** Optional child process vitals probe override for tests. */
  probeChildProcessVitals?: (
    pid: number,
    command?: string
  ) => Promise<LiveChildProcessVitals | undefined>;
  /** Optional override for persistent disk asset cache directory (defaults to `~/.tabgrid/cache`). */
  assetCacheDir?: string;
  /** Optional override for persistent disk asset cache max bytes (defaults to 2048 MiB). */
  assetCacheMaxBytes?: number;
  /** Optional override for periodic heartbeat GPU telemetry sampling in tests. */
  samplePeriodicGpuTelemetry?: () => Promise<LiveGpuVitals | undefined>;
  /** Optional override for Python ML environment discovery in tests. */
  detectPythonMlEnvironment?: () => Promise<DetectedPythonMlEnvironment | null>;
}

export interface CloudflareAccessCredentials {
  clientId?: string;
  clientSecret?: string;
}

function resolveCloudflareAccessCredentials(
  clientId?: string,
  clientSecret?: string
): CloudflareAccessCredentials {
  const rawId = clientId ?? process.env.CF_ACCESS_CLIENT_ID;
  const rawSecret = clientSecret ?? process.env.CF_ACCESS_CLIENT_SECRET;
  const trimmedId = rawId?.trim();
  const trimmedSecret = rawSecret?.trim();
  return {
    ...(trimmedId ? { clientId: trimmedId } : {}),
    ...(trimmedSecret ? { clientSecret: trimmedSecret } : {})
  };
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
  authToken?: string,
  cfAccess?: CloudflareAccessCredentials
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
  const cf = resolveCloudflareAccessCredentials(cfAccess?.clientId, cfAccess?.clientSecret);
  if (cf.clientId) {
    headers['CF-Access-Client-Id'] = cf.clientId;
  }
  if (cf.clientSecret) {
    headers['CF-Access-Client-Secret'] = cf.clientSecret;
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
  const formatBannerGflops = (gflops: number): string =>
    gflops >= 1000 ? `${(gflops / 1000).toFixed(2)} TFLOPS` : `${gflops.toFixed(2)} GFLOPS`;
  const cpuPerf =
    caps.cpuGflops && caps.cpuGflops > 0
      ? formatBannerGflops(caps.cpuGflops)
      : 'skipped';
  const gpuPerf =
    caps.gpuGflops && caps.gpuGflops > 0
      ? ` (${formatBannerGflops(caps.gpuGflops)})`
      : '';
  const gpuDesc = caps.webgpu
    ? `${caps.gpuVendor || 'unknown'}/${caps.gpuRenderer || 'unknown'}${caps.shaderF16 ? ' f16' : ''}${gpuPerf}`
    : caps.gpuRenderer
      ? `${caps.gpuVendor || 'unknown'}/${caps.gpuRenderer}${gpuPerf}`
      : 'none';
  const npuDesc = caps.npu ? caps.npuBackend || 'yes' : 'false';
  const tagsLabel = caps.tags.length > 0 ? caps.tags.join(', ') : '(none)';
  const nativeBackends = caps.nativeGpuBackends?.length
    ? caps.nativeGpuBackends.join(', ')
    : 'none';
  const mlStack = caps.mlFrameworks?.length ? caps.mlFrameworks.join(', ') : 'none';
  const unifiedMemSuffix =
    caps.unifiedMemoryMb && caps.unifiedMemoryMb > 0
      ? ` | unified=${caps.unifiedMemoryMb}MB`
      : '';
  return [
    'TabGrid Terminal Worker Subscribed',
    `  Coordinator : ${url}`,
    `  Worker      : ${workerName} (${workerId})${caps.workerVersion ? ` [${caps.workerVersion}]` : ''}`,
    `  Platform    : ${caps.platform} (${os.arch()})`,
    `  CPU / RAM   : ${caps.cores} core(s) | ${caps.memoryGb} GB RAM${unifiedMemSuffix} | ${cpuPerf}`,
    `  GPU / NPU   : ${gpuDesc} | npu=${npuDesc} | native=${nativeBackends} | ml=${mlStack}`,
    `  Disk        : ${disk}`,
    `  Features    : wasmSimd=${caps.wasmSimd} webgpu=${caps.webgpu} shaderF16=${caps.shaderF16} npu=${Boolean(caps.npu)} commandExec=${Boolean(caps.commandExec)} opfs=false wakeLock=false`,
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
  _arch: string = os.arch()
): { providers: string[]; primaryBackend: string } {
  const candidates: string[] =
    platform === 'darwin'
      ? ['coreml', 'cpu']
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

const DEFAULT_COMMAND_TAIL_BYTES = 16_384;
const DEFAULT_SIGKILL_GRACE_MS = 3_000;
const FORBIDDEN_ENV_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const BLOCKED_ENV_OVERRIDES = new Set([
  'PATH',
  'LD_PRELOAD',
  'LD_LIBRARY_PATH',
  'LD_AUDIT',
  'DYLD_INSERT_LIBRARIES',
  'DYLD_LIBRARY_PATH',
  'DYLD_FRAMEWORK_PATH',
  'NODE_OPTIONS',
  'NODE_TLS_REJECT_UNAUTHORIZED',
  'PYTHONPATH',
  'PYTHONSTARTUP',
  'PYTHONHOME',
  'BASH_ENV',
  'ENV',
  'RUBYOPT',
  'PERL5OPT',
  'JAVA_TOOL_OPTIONS',
  'GIT_SSH_COMMAND'
]);

function sha256File(filePath: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const hash = createHash('sha256');
    const stream = fs.createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.once('error', reject);
    stream.once('end', () => resolve(hash.digest('hex')));
  });
}

function isPathInsideDir(baseDir: string, targetPath: string): boolean {
  const rel = path.relative(baseDir, targetPath);
  return (
    rel !== '' &&
    rel !== '..' &&
    !rel.startsWith(`..${path.sep}`) &&
    !path.isAbsolute(rel)
  );
}

async function hashVerifiedOutputs(
  verifyOutputs: readonly string[],
  cwd: string
): Promise<CommandOutputFileHash[]> {
  const results: CommandOutputFileHash[] = [];
  const resolvedCwd = path.resolve(cwd);
  let realCwd: string | null = null;
  for (const rawPath of verifyOutputs) {
    const resolvedPath = path.resolve(resolvedCwd, rawPath);
    if (!isPathInsideDir(resolvedCwd, resolvedPath)) {
      throw new Error(
        `Declared output path escapes working directory: ${rawPath}`
      );
    }
    let stats: fs.Stats;
    try {
      stats = await fs.promises.stat(resolvedPath);
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      throw new Error(
        `Declared output file missing or unreadable (${code ?? 'error'}): ${rawPath}`
      );
    }
    if (realCwd === null) {
      try {
        realCwd = await fs.promises.realpath(resolvedCwd);
      } catch {
        realCwd = resolvedCwd;
      }
    }
    let realPath: string;
    try {
      realPath = await fs.promises.realpath(resolvedPath);
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      throw new Error(
        `Declared output file missing or unreadable (${code ?? 'error'}): ${rawPath}`
      );
    }
    if (!isPathInsideDir(realCwd, realPath)) {
      throw new Error(
        `Declared output path escapes working directory: ${rawPath}`
      );
    }
    if (!stats.isFile()) {
      throw new Error(`Declared output path is not a regular file: ${rawPath}`);
    }
    if (stats.size <= 0) {
      throw new Error(`Declared output file is empty (0 bytes): ${rawPath}`);
    }
    const sha256 = await sha256File(realPath);
    results.push({
      path: rawPath,
      resolvedPath,
      sha256,
      sizeBytes: stats.size
    });
  }
  return results;
}

async function probeGitProvenance(
  cwd: string
): Promise<{ gitCommit: string | null; gitDirty: boolean | null }> {
  const [commitOut, statusOut] = await Promise.all([
    execFileStdout('git', ['rev-parse', '--short', 'HEAD'], 1_000, cwd),
    execFileStdout('git', ['status', '--porcelain'], 1_000, cwd)
  ]);
  const gitCommit =
    commitOut !== null && commitOut.trim().length > 0 ? commitOut.trim() : null;
  if (gitCommit === null) {
    return { gitCommit: null, gitDirty: null };
  }
  const gitDirty = statusOut !== null ? statusOut.trim().length > 0 : null;
  return { gitCommit, gitDirty };
}

export interface CommandMetricsParseResult {
  progress?: number;
  step?: number;
  totalSteps?: number;
  unitsDone?: number;
  unitsTotal?: number;
  unitLabel?: string;
  stage?: string;
  message?: string;
  metrics: Record<string, number>;
}

/**
 * Parses macOS `memory_pressure` output into a concise human-readable pressure label.
 */
export function parseMacOsMemoryPressure(output: string): string | undefined {
  const freeMatch = /free\s+percentage:\s*(\d+)\s*%/i.exec(output);
  if (freeMatch) {
    const freePct = Number.parseInt(freeMatch[1]!, 10);
    if (Number.isFinite(freePct)) {
      const level = freePct < 15 ? 'critical' : freePct < 35 ? 'warn' : 'normal';
      return `${level} (${freePct}% free)`;
    }
  }
  const levelMatch = /memory\s+pressure\s+level:\s*([a-zA-Z]+)/i.exec(output);
  if (levelMatch) {
    return levelMatch[1]!.toLowerCase();
  }
  return undefined;
}

/**
 * Probes macOS unified memory pressure via `memory_pressure -Q` (with `os.freemem()` fallback).
 */
export async function probeMacOsMemoryPressure(
  platform: string = os.platform()
): Promise<string | undefined> {
  if (platform !== 'darwin') {
    return undefined;
  }
  const out = await execFileStdout('memory_pressure', ['-Q'], 1_500);
  if (out) {
    const parsed = parseMacOsMemoryPressure(out);
    if (parsed) {
      return parsed;
    }
  }
  const total = os.totalmem();
  const free = os.freemem();
  if (total > 0 && free >= 0) {
    const freePct = Math.round((free / total) * 100);
    const level = freePct < 15 ? 'critical' : freePct < 35 ? 'warn' : 'normal';
    return `${level} (${freePct}% free)`;
  }
  return undefined;
}

/**
 * Parses POSIX `ps -o rss=,pcpu= -p <pid>` output into `{ rssMb, cpuPct }`.
 */
export function parsePosixPsOutput(
  output: string
): { rssMb?: number; cpuPct?: number } | null {
  const line = output
    .split(/\r?\n/)
    .map((l) => l.trim())
    .find((l) => l.length > 0);
  if (!line) {
    return null;
  }
  const parts = line.split(/\s+/);
  if (parts.length < 2) {
    return null;
  }
  const rssKb = Number.parseFloat(parts[0]!);
  const cpuPct = Number.parseFloat(parts[1]!);
  const out: { rssMb?: number; cpuPct?: number } = {};
  if (Number.isFinite(rssKb) && rssKb >= 0) {
    out.rssMb = Math.round((rssKb / 1024) * 10) / 10;
  }
  if (Number.isFinite(cpuPct) && cpuPct >= 0) {
    out.cpuPct = Math.round(cpuPct * 10) / 10;
  }
  return out.rssMb !== undefined || out.cpuPct !== undefined ? out : null;
}

/**
 * Parses JSON output from Windows PowerShell process inspection.
 */
export function parseWindowsProcessOutput(
  output: string
): { rssMb?: number; cpuPct?: number } | null {
  const trimmed = output.trim();
  if (!trimmed) {
    return null;
  }
  try {
    const parsed = JSON.parse(trimmed) as { rssMb?: unknown; cpuPct?: unknown };
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return null;
    }
    const out: { rssMb?: number; cpuPct?: number } = {};
    if (typeof parsed.rssMb === 'number' && Number.isFinite(parsed.rssMb) && parsed.rssMb >= 0) {
      out.rssMb = Math.round(parsed.rssMb * 10) / 10;
    }
    if (typeof parsed.cpuPct === 'number' && Number.isFinite(parsed.cpuPct) && parsed.cpuPct >= 0) {
      out.cpuPct = Math.round(parsed.cpuPct * 10) / 10;
    }
    return out.rssMb !== undefined || out.cpuPct !== undefined ? out : null;
  } catch {
    return null;
  }
}

/**
 * Probes live RSS and CPU % for an active child process on demand.
 */
export async function probeChildProcessVitals(
  pid: number,
  command?: string,
  platform: string = os.platform()
): Promise<LiveChildProcessVitals | undefined> {
  if (!Number.isSafeInteger(pid) || pid <= 0) {
    return undefined;
  }
  let metrics: { rssMb?: number; cpuPct?: number } | null = null;
  if (platform === 'win32') {
    const script = `$p = Get-Process -Id ${pid} -ErrorAction SilentlyContinue; if ($p) { [PSCustomObject]@{ rssMb = [math]::Round($p.WorkingSet64 / 1MB, 1) } | ConvertTo-Json -Compress }`;
    const out = await execFileStdout(
      'powershell',
      ['-NoProfile', '-NonInteractive', '-Command', script],
      1_500
    );
    if (out) {
      metrics = parseWindowsProcessOutput(out);
    }
  } else {
    const out = await execFileStdout('ps', ['-o', 'rss=,pcpu=', '-p', String(pid)], 1_500);
    if (out) {
      metrics = parsePosixPsOutput(out);
    }
  }

  return {
    pid,
    ...(command ? { command } : {}),
    ...(metrics?.rssMb !== undefined ? { rssMb: metrics.rssMb } : {}),
    ...(metrics?.cpuPct !== undefined ? { cpuPct: metrics.cpuPct } : {})
  };
}

function clampUnitInterval(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.max(0, Math.min(1, value));
}

function parseStructuredTabgridJsonLine(line: string): CommandMetricsParseResult | null {
  const match = /^\s*(?:TABGRID_METRICS|TABGRID_PROGRESS)\b\s*:?\s*(\{.*\})\s*$/.exec(line);
  if (!match) {
    return null;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(match[1]!);
  } catch {
    return null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    return null;
  }

  const record = parsed as Record<string, unknown>;
  const metrics: Record<string, number> = {};
  let progress: number | undefined;
  let step: number | undefined;
  let totalSteps: number | undefined;
  let unitsDone: number | undefined;
  let unitsTotal: number | undefined;
  let unitLabel: string | undefined;
  let stage: string | undefined;
  let message: string | undefined;

  for (const [k, v] of Object.entries(record)) {
    if (FORBIDDEN_ENV_KEYS.has(k)) {
      continue;
    }
    if (k === 'stage' && typeof v === 'string' && v.trim().length > 0) {
      stage = v.trim();
      continue;
    }
    if ((k === 'message' || k === 'msg') && typeof v === 'string') {
      message = v;
      continue;
    }
    if ((k === 'unitLabel' || k === 'unit_label') && typeof v === 'string' && v.trim().length > 0) {
      unitLabel = v.trim();
      continue;
    }
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      continue;
    }
    if (k === 'progress') {
      progress = clampUnitInterval(v);
      metrics.progress = progress;
      continue;
    }
    if (k === 'step' && v >= 0) {
      step = v;
      metrics.step = v;
      continue;
    }
    if ((k === 'totalSteps' || k === 'total_steps') && v > 0) {
      totalSteps = v;
      metrics.totalSteps = v;
      continue;
    }
    if ((k === 'unitsDone' || k === 'units_done' || k === 'done') && v >= 0) {
      unitsDone = v;
      continue;
    }
    if ((k === 'unitsTotal' || k === 'units_total' || k === 'total') && v >= 0) {
      unitsTotal = v;
      continue;
    }
    metrics[k] = v;
  }

  if (unitsDone === undefined && step !== undefined) {
    unitsDone = step;
  }
  if (unitsTotal === undefined && totalSteps !== undefined) {
    unitsTotal = totalSteps;
  }
  if (step === undefined && unitsDone !== undefined) {
    step = unitsDone;
  }
  if (totalSteps === undefined && unitsTotal !== undefined && unitsTotal > 0) {
    totalSteps = unitsTotal;
  }
  if (progress === undefined && unitsDone !== undefined && unitsTotal !== undefined && unitsTotal > 0) {
    progress = clampUnitInterval(unitsDone / unitsTotal);
  }

  return {
    ...(progress !== undefined ? { progress } : {}),
    ...(step !== undefined ? { step } : {}),
    ...(totalSteps !== undefined ? { totalSteps } : {}),
    ...(unitsDone !== undefined ? { unitsDone } : {}),
    ...(unitsTotal !== undefined ? { unitsTotal } : {}),
    ...(unitLabel !== undefined ? { unitLabel } : {}),
    ...(stage !== undefined ? { stage } : {}),
    ...(message !== undefined ? { message } : {}),
    metrics
  };
}

/**
 * Parses standard training progress and metric tokens from a single stdout/stderr line.
 * Supports `TABGRID_METRICS {...}`, `TABGRID_PROGRESS {...}`, `step=X/Y` / `step X/Y`,
 * `loss=...`, `lr=...`, `progress=...`, and an optional custom `metricPattern` regex string.
 */
export function parseCommandMetricsLine(
  line: string,
  customPattern?: string
): CommandMetricsParseResult {
  const structured = parseStructuredTabgridJsonLine(line);
  if (structured) {
    return structured;
  }

  const metrics: Record<string, number> = {};
  let progress: number | undefined;
  let step: number | undefined;
  let totalSteps: number | undefined;

  const stepMatch = /\bstep\s*[=:]?\s*(\d+)\s*\/\s*(\d+)\b/i.exec(line);
  if (stepMatch) {
    const parsedStep = Number.parseInt(stepMatch[1]!, 10);
    const parsedTotal = Number.parseInt(stepMatch[2]!, 10);
    if (Number.isFinite(parsedStep) && Number.isFinite(parsedTotal) && parsedTotal > 0) {
      step = parsedStep;
      totalSteps = parsedTotal;
      metrics.step = parsedStep;
      metrics.totalSteps = parsedTotal;
      progress = clampUnitInterval(parsedStep / parsedTotal);
    }
  }

  const progMatch = /\bprogress\s*[=:]\s*([+-]?\d+(?:\.\d+)?)(%?)/i.exec(line);
  if (progMatch) {
    const rawVal = Number.parseFloat(progMatch[1]!);
    if (Number.isFinite(rawVal)) {
      const normalized = progMatch[2] === '%' ? rawVal / 100 : rawVal;
      progress = clampUnitInterval(normalized);
      metrics.progress = progress;
    }
  }

  const lossMatch = /\bloss\s*[=:]\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)/i.exec(line);
  if (lossMatch) {
    const lossVal = Number.parseFloat(lossMatch[1]!);
    if (Number.isFinite(lossVal)) {
      metrics.loss = lossVal;
    }
  }

  const lrMatch = /\blr\s*[=:]\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)/i.exec(line);
  if (lrMatch) {
    const lrVal = Number.parseFloat(lrMatch[1]!);
    if (Number.isFinite(lrVal)) {
      metrics.lr = lrVal;
    }
  }

  if (customPattern && customPattern.trim().length > 0) {
    const regex = new RegExp(customPattern, 'i');
    const match = regex.exec(line);
    if (match) {
      if (match.groups) {
        for (const [k, raw] of Object.entries(match.groups)) {
          if (FORBIDDEN_ENV_KEYS.has(k) || typeof raw !== 'string') {
            continue;
          }
          const num = Number.parseFloat(raw);
          if (!Number.isFinite(num)) {
            continue;
          }
          metrics[k] = num;
          if (k === 'progress') {
            progress = clampUnitInterval(num);
          } else if (k === 'step') {
            step = num;
          } else if (k === 'total' || k === 'totalSteps') {
            totalSteps = num;
          }
        }
        if (
          progress === undefined &&
          step !== undefined &&
          totalSteps !== undefined &&
          totalSteps > 0
        ) {
          progress = clampUnitInterval(step / totalSteps);
        }
      } else if (match[1] !== undefined) {
        const first = Number.parseFloat(match[1]);
        const second = match[2] !== undefined ? Number.parseFloat(match[2]) : Number.NaN;
        if (Number.isFinite(first) && Number.isFinite(second) && second > 0) {
          step = first;
          totalSteps = second;
          metrics.step = first;
          metrics.totalSteps = second;
          if (progress === undefined) {
            progress = clampUnitInterval(first / second);
          }
        } else if (Number.isFinite(first)) {
          metrics.value = first;
          if (progress === undefined && first >= 0 && first <= 1) {
            progress = first;
          }
        }
      }
    }
  }

  return {
    ...(progress !== undefined ? { progress } : {}),
    ...(step !== undefined ? { step } : {}),
    ...(totalSteps !== undefined ? { totalSteps } : {}),
    metrics
  };
}

function appendBoundedTail(current: string, chunk: string, maxChars: number): string {
  const combined = current + chunk;
  if (combined.length <= maxChars) {
    return combined;
  }
  return combined.slice(combined.length - maxChars);
}

function normalizeCommandPathForMatch(value: string): string {
  const normalized = path.normalize(value);
  return process.platform === 'win32' ? normalized.toLowerCase() : normalized;
}

function matchesBareCommandName(commandName: string, bareEntry: string): boolean {
  if (bareEntry === commandName) {
    return true;
  }
  if (process.platform === 'win32') {
    const lowerCmd = commandName.toLowerCase();
    const lowerEntry = bareEntry.toLowerCase();
    const cmdNoExe = lowerCmd.replace(/\.(exe|cmd|bat)$/i, '');
    const entryNoExe = lowerEntry.replace(/\.(exe|cmd|bat)$/i, '');
    if (lowerEntry === lowerCmd || entryNoExe === cmdNoExe) {
      return true;
    }
  }
  return false;
}

function matchesCommandAllowlist(command: string, allowlist: readonly string[]): boolean {
  const trimmedCmd = command.trim();
  if (!trimmedCmd || trimmedCmd.includes('\0')) {
    return false;
  }
  const cmdHasSep = trimmedCmd.includes('/') || trimmedCmd.includes('\\');
  const cmdHasDotDot = trimmedCmd.includes('..');
  const cmdSegments = trimmedCmd.split(/[\\/]/);
  const cmdHasTraversalSegment = cmdSegments.includes('..');
  const normalizedCmd = normalizeCommandPathForMatch(trimmedCmd);
  const normalizedProcessExec = process.execPath
    ? normalizeCommandPathForMatch(process.execPath)
    : '';
  const isCurrentNodeBinary =
    normalizedProcessExec.length > 0 && normalizedCmd === normalizedProcessExec;

  for (const rawEntry of allowlist) {
    const entry = rawEntry.trim();
    if (!entry) {
      continue;
    }
    const entryHasSep = entry.includes('/') || entry.includes('\\');
    if (!entryHasSep) {
      if (cmdHasDotDot) {
        continue;
      }
      if (cmdHasSep) {
        // Allow the worker's own verified Node binary (process.execPath) when its
        // bare command name (e.g. 'node') is explicitly allowlisted.
        if (isCurrentNodeBinary) {
          const execBase = path.basename(process.execPath);
          if (matchesBareCommandName(execBase, entry)) {
            return true;
          }
        }
        continue;
      }
      if (matchesBareCommandName(trimmedCmd, entry)) {
        return true;
      }
      continue;
    }

    if (cmdHasTraversalSegment) {
      continue;
    }
    if (normalizedCmd === normalizeCommandPathForMatch(entry)) {
      return true;
    }
  }
  return false;
}

const STRIPPED_SECRET_ENV_KEYS = new Set([
  'TABGRID_AUTH_TOKEN',
  'TABGRID_TOKEN',
  'CF_ACCESS_CLIENT_ID',
  'CF_ACCESS_CLIENT_SECRET',
  'HF_TOKEN',
  'HUGGING_FACE_HUB_TOKEN',
  'OPENAI_API_KEY',
  'ANTHROPIC_API_KEY',
  'GEMINI_API_KEY',
  'AWS_SECRET_ACCESS_KEY',
  'GITHUB_TOKEN',
  'GH_TOKEN',
  'NODE_TLS_REJECT_UNAUTHORIZED',
  'NODE_OPTIONS'
]);
const SECRET_ENV_KEY_PATTERN = /(SECRET|TOKEN|PASSWORD|API_KEY|PRIVATE_KEY)$/i;
const ALLOWED_RUNTIME_ENV_KEYS = new Set([
  'PATH',
  'PATHEXT',
  'HOME',
  'USERPROFILE',
  'HOMEDRIVE',
  'HOMEPATH',
  'SYSTEMROOT',
  'SYSTEMDRIVE',
  'WINDIR',
  'COMSPEC',
  'TEMP',
  'TMP',
  'TMPDIR',
  'LANG',
  'VIRTUAL_ENV',
  'TABGRID_PYTHON',
  'OS',
  'APPDATA',
  'LOCALAPPDATA',
  'PROGRAMDATA',
  'PROGRAMFILES',
  'PROGRAMFILES(X86)',
  'COMMONPROGRAMFILES',
  'NUMBER_OF_PROCESSORS',
  'PROCESSOR_ARCHITECTURE',
  'USER',
  'USERNAME',
  'LOGNAME',
  'SHELL',
  'TERM',
  'TZ',
  'COLORTERM',
  'FORCE_COLOR',
  'NO_COLOR',
  'CI',
  'SSL_CERT_FILE',
  'SSL_CERT_DIR',
  'REQUESTS_CA_BUNDLE',
  'HF_HOME',
  'TORCH_HOME',
  'PYTHONUNBUFFERED',
  'PYTHONIOENCODING',
  'PYTHONUTF8',
  'NODE_EXTRA_CA_CERTS',
  'TABGRID_URL',
  'LD_LIBRARY_PATH',
  'DYLD_LIBRARY_PATH',
  'DYLD_FALLBACK_LIBRARY_PATH'
]);
const ALLOWED_RUNTIME_ENV_PREFIXES = [
  'LC_',
  'VIRTUAL_ENV_',
  'CONDA_',
  'CARGO_',
  'RUSTUP_',
  'CUDA_',
  'PYTORCH_',
  'OMP_',
  'MKL_',
  'NODE_',
  'MLX_',
  'UV_',
  'XDG_'
];

export interface SanitizeCommandEnvOptions {
  platform?: string;
  arch?: string;
  hasCuda?: boolean;
  isGpuTask?: boolean;
}

function hasEnvKeyCaseInsensitive(
  obj: Record<string, unknown> | undefined,
  targetUpper: string
): boolean {
  if (!obj) {
    return false;
  }
  for (const key of Object.keys(obj)) {
    if (key.toUpperCase() === targetUpper) {
      return true;
    }
  }
  return false;
}

function getEnvValueCaseInsensitive(
  env: NodeJS.ProcessEnv,
  targetUpper: string
): string | undefined {
  for (const [key, value] of Object.entries(env)) {
    if (key.toUpperCase() === targetUpper && value !== undefined) {
      return value;
    }
  }
  return undefined;
}

function deleteEnvKeyCaseInsensitive(env: NodeJS.ProcessEnv, targetUpper: string): void {
  for (const key of Object.keys(env)) {
    if (key.toUpperCase() === targetUpper) {
      delete env[key];
    }
  }
}

/**
 * Checks whether the current worker capabilities indicate an NVIDIA CUDA GPU.
 */
export function nodeHasCudaCapabilities(
  caps: Pick<DeviceCapabilities, 'nativeGpuBackends' | 'gpuVendor' | 'gpuRenderer' | 'tags'> | undefined
): boolean {
  if (!caps) {
    return false;
  }
  if (caps.nativeGpuBackends?.some((b) => String(b).toLowerCase() === 'cuda')) {
    return true;
  }
  if (caps.gpuVendor?.trim().toLowerCase() === 'nvidia') {
    return true;
  }
  if (caps.tags?.some((t) => t.trim().toLowerCase() === 'cuda')) {
    return true;
  }
  return /\bnvidia\b|\bgeforce\b|\brtx\b|\bgtx\b/i.test(caps.gpuRenderer ?? '');
}

/**
 * Builds an allowlist-sanitized environment for `CommandExecutor` child processes:
 * strips inherited secrets (`*_TOKEN`, `*_SECRET`, `*_API_KEY`, `NODE_TLS_REJECT_UNAUTHORIZED`, etc.)
 * while keeping standard runtime variables, validates and merges explicit `payload.env`,
 * and injects safe hardware memory/GPU defaults when not overridden by `payload.env`.
 */
export function buildSanitizedCommandEnv(
  processEnv: NodeJS.ProcessEnv = process.env,
  payloadEnv?: Record<string, unknown>,
  opts: SanitizeCommandEnvOptions = {}
): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {};

  for (const [key, value] of Object.entries(processEnv)) {
    if (value === undefined || FORBIDDEN_ENV_KEYS.has(key)) {
      continue;
    }
    const upperKey = key.toUpperCase();
    if (STRIPPED_SECRET_ENV_KEYS.has(upperKey) || SECRET_ENV_KEY_PATTERN.test(key)) {
      continue;
    }
    if (
      ALLOWED_RUNTIME_ENV_KEYS.has(upperKey) ||
      ALLOWED_RUNTIME_ENV_PREFIXES.some((prefix) => upperKey.startsWith(prefix))
    ) {
      env[key] =
        upperKey === 'TABGRID_URL' ? sanitizeCoordinatorUrlForEnv(value) : value;
    }
  }

  if (payloadEnv !== undefined) {
    if (typeof payloadEnv !== 'object' || payloadEnv === null || Array.isArray(payloadEnv)) {
      throw new Error('command payload "env" must be an object of string values');
    }
    for (const [k, v] of Object.entries(payloadEnv)) {
      if (FORBIDDEN_ENV_KEYS.has(k)) {
        continue;
      }
      const upperKey = k.toUpperCase();
      if (BLOCKED_ENV_OVERRIDES.has(upperKey)) {
        throw new Error(`command payload env.${k} is blocked for security reasons`);
      }
      if (typeof v !== 'string') {
        throw new Error(`command payload env.${k} must be a string`);
      }
      deleteEnvKeyCaseInsensitive(env, upperKey);
      env[k] = v;
    }
  }

  const platform = opts.platform ?? process.platform;
  const arch = opts.arch ?? process.arch;
  if (platform === 'darwin' && arch === 'arm64') {
    const hasPayloadHigh = hasEnvKeyCaseInsensitive(
      payloadEnv,
      'PYTORCH_MPS_HIGH_WATERMARK_RATIO'
    );
    const hasPayloadLow = hasEnvKeyCaseInsensitive(
      payloadEnv,
      'PYTORCH_MPS_LOW_WATERMARK_RATIO'
    );
    if (!hasPayloadHigh) {
      deleteEnvKeyCaseInsensitive(env, 'PYTORCH_MPS_HIGH_WATERMARK_RATIO');
      env.PYTORCH_MPS_HIGH_WATERMARK_RATIO = '0.6';
      if (!hasPayloadLow) {
        deleteEnvKeyCaseInsensitive(env, 'PYTORCH_MPS_LOW_WATERMARK_RATIO');
        env.PYTORCH_MPS_LOW_WATERMARK_RATIO = '0.4';
      }
    } else if (!hasPayloadLow) {
      deleteEnvKeyCaseInsensitive(env, 'PYTORCH_MPS_LOW_WATERMARK_RATIO');
      const explicitHighRaw = getEnvValueCaseInsensitive(
        env,
        'PYTORCH_MPS_HIGH_WATERMARK_RATIO'
      );
      const parsedHigh =
        explicitHighRaw !== undefined ? Number.parseFloat(explicitHighRaw) : Number.NaN;
      if (Number.isFinite(parsedHigh) && parsedHigh > 0) {
        if (parsedHigh > 0.4) {
          env.PYTORCH_MPS_LOW_WATERMARK_RATIO = '0.4';
        } else {
          const clampedLow = Math.round(parsedHigh * 0.5 * 1000) / 1000;
          if (clampedLow > 0 && clampedLow < parsedHigh) {
            env.PYTORCH_MPS_LOW_WATERMARK_RATIO = String(clampedLow);
          }
        }
      }
    }
  }

  if (opts.hasCuda === true && opts.isGpuTask === false) {
    if (!hasEnvKeyCaseInsensitive(payloadEnv, 'CUDA_VISIBLE_DEVICES')) {
      deleteEnvKeyCaseInsensitive(env, 'CUDA_VISIBLE_DEVICES');
      env.CUDA_VISIBLE_DEVICES = '';
    }
  }

  return env;
}

export interface TerminateProcessTreeTarget {
  pid?: number;
  kill(signal?: NodeJS.Signals | number): boolean;
}

export interface TerminateProcessTreeOptions {
  platform?: string;
  sigkillGraceMs?: number;
  killProcess?: (pid: number, signal?: NodeJS.Signals | number) => void;
  execTaskkill?: (pid: number, cb: (err: Error | null) => void) => void;
}

/**
 * Terminates a child process and its descendant process tree cleanly:
 * on POSIX kills the detached process group (`-pid`) with SIGTERM then SIGKILL;
 * on Windows runs `taskkill /PID <pid> /T /F` (with `child.kill` fallback).
 */
export function terminateProcessTree(
  child: TerminateProcessTreeTarget,
  opts: TerminateProcessTreeOptions = {}
): ReturnType<typeof setTimeout> | undefined {
  const platform = opts.platform ?? process.platform;
  const sigkillGraceMs = opts.sigkillGraceMs ?? DEFAULT_SIGKILL_GRACE_MS;
  const killProcess = opts.killProcess ?? ((pid, sig) => process.kill(pid, sig));
  const execTaskkill =
    opts.execTaskkill ??
    ((pid, cb) => {
      execFile(
        'taskkill',
        ['/PID', String(pid), '/T', '/F'],
        { windowsHide: true, timeout: 5_000 },
        (err) => cb(err)
      );
    });
  const pid = typeof child.pid === 'number' && child.pid > 0 ? child.pid : undefined;

  if (platform === 'win32') {
    let taskkillSucceeded = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    if (pid !== undefined) {
      execTaskkill(pid, (err) => {
        if (!err) {
          taskkillSucceeded = true;
          if (timer !== undefined) {
            clearTimeout(timer);
          }
          return;
        }
        try {
          child.kill('SIGTERM');
        } catch {
          // Process may have already exited.
        }
      });
    } else {
      try {
        child.kill('SIGTERM');
      } catch {
        // Process may have already exited.
      }
    }
    if (taskkillSucceeded) {
      return undefined;
    }
    timer = setTimeout(() => {
      if (taskkillSucceeded) {
        return;
      }
      if (pid !== undefined) {
        execTaskkill(pid, () => {});
      }
      try {
        child.kill('SIGKILL');
      } catch {
        // Ignore SIGKILL error if already dead.
      }
    }, sigkillGraceMs);
    timer.unref?.();
    return timer;
  }

  const sendPosixSignal = (signal: NodeJS.Signals): void => {
    if (pid !== undefined) {
      try {
        killProcess(-pid, signal);
        return;
      } catch {
        // Fallback to direct child signal if process group signal fails.
      }
    }
    try {
      child.kill(signal);
    } catch {
      // Process may have already exited.
    }
  };

  sendPosixSignal('SIGTERM');
  const timer = setTimeout(() => {
    sendPosixSignal('SIGKILL');
  }, sigkillGraceMs);
  timer.unref?.();
  return timer;
}

const DEFAULT_ASSET_CACHE_MAX_MB = 2048;
const MAX_DISK_CACHE_AFFINITY_HASHES = 64;
const MAX_MRU_HASH_ENTRIES = 256;
const DEFAULT_MAX_STRUCTURED_RESULT_BYTES = 2 * 1024 * 1024;
const CONTROL_CHARS_RE = /[\u0000-\u001f\u007f]/;
const SHA256_HEX_64_RE = /^[a-f0-9]{64}$/i;

function extractDiskCacheSha256Hex(fileName: string): string | null {
  if (!fileName || fileName.startsWith('.') || fileName.endsWith('.tmp')) {
    return null;
  }
  const lower = fileName.toLowerCase();
  if (!lower.startsWith('sha256-')) {
    return null;
  }
  const candidate = lower.slice('sha256-'.length);
  return /^[a-f0-9]{64}$/.test(candidate) ? candidate : null;
}

function mergeCachedAssetHashes(
  primary: readonly string[],
  secondary: readonly string[] = [],
  maxCount = MAX_DISK_CACHE_AFFINITY_HASHES
): string[] {
  const limit =
    typeof maxCount === 'number' && Number.isFinite(maxCount)
      ? Math.max(0, Math.min(MAX_DISK_CACHE_AFFINITY_HASHES, Math.floor(maxCount)))
      : MAX_DISK_CACHE_AFFINITY_HASHES;
  if (limit === 0) {
    return [];
  }
  const out: string[] = [];
  const seen = new Set<string>();
  for (const list of [primary, secondary]) {
    for (const raw of list) {
      if (typeof raw !== 'string') {
        continue;
      }
      const norm = raw.trim().toLowerCase();
      if (!/^[a-f0-9]{8,64}$/.test(norm) || seen.has(norm)) {
        continue;
      }
      seen.add(norm);
      out.push(norm);
      if (out.length >= limit) {
        return out;
      }
    }
  }
  return out;
}
const INLINE_EXEC_FLAGS = new Set(['-c', '-e', '-m', '--eval', '-p', '--print']);

/**
 * Validates a cache or materialized asset filename, rejecting empty values,
 * control characters, directory separators, and `..` path traversal.
 */
export function validateCacheFilename(filename: string): string {
  if (typeof filename !== 'string') {
    throw new Error('Asset filename must be a string');
  }
  const trimmed = filename.trim();
  if (
    trimmed.length === 0 ||
    CONTROL_CHARS_RE.test(trimmed) ||
    trimmed.includes('/') ||
    trimmed.includes('\\') ||
    trimmed.includes('..') ||
    trimmed === '.' ||
    path.basename(trimmed) !== trimmed
  ) {
    throw new Error(`Invalid asset filename "${filename}": path traversal or separators are not allowed`);
  }
  return trimmed;
}

function resolveAssetFetchUrl(rawUrl: string, baseUrl?: string): string {
  if (typeof rawUrl !== 'string') {
    throw new Error('Asset URL must be a string');
  }
  const trimmed = rawUrl.trim();
  if (trimmed.length === 0 || CONTROL_CHARS_RE.test(trimmed) || trimmed.includes('\\')) {
    throw new Error(`Invalid asset URL: "${rawUrl}"`);
  }
  if (trimmed.startsWith('//')) {
    throw new Error(`Asset URL "${trimmed}" cannot be protocol-relative`);
  }
  let parsed: URL;
  try {
    parsed = baseUrl ? new URL(trimmed, baseUrl) : new URL(trimmed);
  } catch {
    throw new Error(`Invalid asset URL: "${trimmed}"`);
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Unsupported asset URL scheme "${parsed.protocol}" (expected http: or https:)`);
  }
  return parsed.href;
}

function deriveSafeAssetFilenameFromUrl(rawUrl: string): string {
  try {
    const u = new URL(rawUrl, 'http://localhost');
    const base = path.posix.basename(u.pathname);
    if (base && base !== '/' && base !== '.' && base !== '..' && !base.includes('..')) {
      return base;
    }
  } catch {
    // Fall back to default name.
  }
  return 'asset.bin';
}

export function sanitizeCoordinatorUrlForEnv(rawUrl: string): string {
  const trimmed = rawUrl.trim().replace(/\/+$/, '');
  try {
    const parsed = new URL(trimmed);
    parsed.username = '';
    parsed.password = '';
    return parsed.href.replace(/\/+$/, '');
  } catch {
    return trimmed;
  }
}

export interface AssetDiskCacheOptions {
  cacheDir?: string;
  maxBytes?: number;
  homeDir?: string;
  env?: NodeJS.ProcessEnv;
  fetchImpl?: typeof fetch;
  baseUrl?: string;
}

export interface AssetDiskCacheGetOrFetchOptions {
  url: string;
  sha256?: string;
  filename?: string;
  headers?: Record<string, string>;
  signal?: AbortSignal;
}

export interface AssetDiskCacheResult {
  filePath: string;
  cacheKey: string;
  hit: boolean;
  sizeBytes: number;
  sha256?: string;
}

/**
 * Persistent content-addressed + LRU disk cache (default `~/.tabgrid/cache`,
 * default max budget `2048 MB` or `TABGRID_ASSET_CACHE_MAX_MB`).
 */
export class AssetDiskCache {
  readonly cacheDir: string;
  readonly maxBytes: number;
  private readonly fetchImpl: typeof fetch;
  private readonly baseUrl?: string;
  private readonly inFlight = new Map<string, Promise<AssetDiskCacheResult>>();
  private readonly activeLeases = new Map<string, number>();
  private readonly mruHashes = new Map<string, string>();
  private lruQueue: Promise<void> = Promise.resolve();

  constructor(opts: AssetDiskCacheOptions = {}) {
    const homeDir = opts.homeDir ?? os.homedir();
    const env = opts.env ?? process.env;
    this.cacheDir =
      opts.cacheDir && opts.cacheDir.trim().length > 0
        ? path.resolve(opts.cacheDir)
        : path.join(homeDir, '.tabgrid', 'cache');

    if (opts.maxBytes !== undefined && Number.isFinite(opts.maxBytes) && opts.maxBytes >= 0) {
      this.maxBytes = Math.floor(opts.maxBytes);
    } else {
      const envMbRaw = env.TABGRID_ASSET_CACHE_MAX_MB?.trim();
      const envMb = envMbRaw ? Number.parseFloat(envMbRaw) : Number.NaN;
      const effectiveMb =
        Number.isFinite(envMb) && envMb >= 0 ? envMb : DEFAULT_ASSET_CACHE_MAX_MB;
      this.maxBytes = Math.floor(effectiveMb * 1024 * 1024);
    }

    this.fetchImpl = opts.fetchImpl ?? globalThis.fetch;
    this.baseUrl = opts.baseUrl?.trim() ? opts.baseUrl.trim() : undefined;
    this.scanCacheDirOnStartup();
  }

  private touchMruHash(sha256: string, fileName?: string): void {
    const normalized = sha256.trim().toLowerCase();
    if (!SHA256_HEX_64_RE.test(normalized)) {
      return;
    }
    const storedName = fileName ?? this.mruHashes.get(normalized) ?? `sha256-${normalized}`;
    this.mruHashes.delete(normalized);
    this.mruHashes.set(normalized, storedName);
    while (this.mruHashes.size > MAX_MRU_HASH_ENTRIES) {
      const oldestKey = this.mruHashes.keys().next().value;
      if (oldestKey === undefined) {
        break;
      }
      this.mruHashes.delete(oldestKey);
    }
  }

  private removeMruHash(sha256: string): void {
    const normalized = sha256.trim().toLowerCase();
    this.mruHashes.delete(normalized);
  }

  private scanCacheDirOnStartup(): void {
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(this.cacheDir, { withFileTypes: true });
    } catch {
      return;
    }
    const found: Array<{ hash: string; fileName: string; mtimeMs: number }> = [];
    for (const entry of entries) {
      if (!entry.isFile()) {
        continue;
      }
      const hash = extractDiskCacheSha256Hex(entry.name);
      if (!hash) {
        continue;
      }
      try {
        const st = fs.lstatSync(path.join(this.cacheDir, entry.name));
        if (st.isSymbolicLink() || !st.isFile()) {
          continue;
        }
        found.push({ hash, fileName: entry.name, mtimeMs: st.mtimeMs });
      } catch {
        // Ignore entries removed concurrently during startup scan.
      }
    }
    found.sort((a, b) => a.mtimeMs - b.mtimeMs);
    for (const item of found) {
      this.touchMruHash(item.hash, item.fileName);
    }
  }

  /**
   * Returns up to `Math.min(64, maxCount)` most-recently-used lowercase
   * 64-character SHA-256 hex hashes of cached files in `cacheDir`.
   */
  listCachedAssetHashes(maxCount = MAX_DISK_CACHE_AFFINITY_HASHES): string[] {
    const limit =
      typeof maxCount === 'number' && Number.isFinite(maxCount)
        ? Math.max(0, Math.min(MAX_DISK_CACHE_AFFINITY_HASHES, Math.floor(maxCount)))
        : MAX_DISK_CACHE_AFFINITY_HASHES;
    if (limit === 0 || this.mruHashes.size === 0) {
      return [];
    }
    const ordered = Array.from(this.mruHashes.keys());
    const out: string[] = [];
    for (let i = ordered.length - 1; i >= 0; i--) {
      const hash = ordered[i]!;
      const fileName = this.mruHashes.get(hash) ?? `sha256-${hash}`;
      if (!fs.existsSync(path.join(this.cacheDir, fileName))) {
        this.mruHashes.delete(hash);
        continue;
      }
      if (out.length < limit) {
        out.push(hash);
      }
    }
    return out;
  }

  acquirePath(filePath: string): void {
    const normalized = path.resolve(filePath);
    this.activeLeases.set(normalized, (this.activeLeases.get(normalized) ?? 0) + 1);
  }

  releasePath(filePath: string): void {
    const normalized = path.resolve(filePath);
    const current = this.activeLeases.get(normalized);
    if (current === undefined) {
      return;
    }
    if (current <= 1) {
      this.activeLeases.delete(normalized);
    } else {
      this.activeLeases.set(normalized, current - 1);
    }
  }

  async getOrFetch(opts: AssetDiskCacheGetOrFetchOptions): Promise<AssetDiskCacheResult> {
    if (opts.filename !== undefined) {
      validateCacheFilename(opts.filename);
    }

    let expectedSha256: string | undefined;
    if (opts.sha256 !== undefined) {
      const trimmedSha = opts.sha256.trim().toLowerCase();
      if (!SHA256_HEX_64_RE.test(trimmedSha)) {
        throw new Error(`Invalid sha256 digest "${opts.sha256}"`);
      }
      expectedSha256 = trimmedSha;
    }

    const resolvedUrl = resolveAssetFetchUrl(opts.url, this.baseUrl);
    const cacheKey = expectedSha256
      ? `sha256-${expectedSha256}`
      : `url-${createHash('sha256').update(resolvedUrl).digest('hex')}`;
    const targetPath = path.join(this.cacheDir, cacheKey);

    let existingStat: fs.Stats | null = null;
    try {
      existingStat = await fs.promises.lstat(targetPath);
    } catch (err) {
      const code = (err as NodeJS.ErrnoException)?.code;
      if (code !== 'ENOENT') {
        throw err;
      }
    }
    if (existingStat !== null) {
      if (existingStat.isSymbolicLink() || !existingStat.isFile()) {
        await fs.promises.unlink(targetPath).catch(() => {});
        if (expectedSha256) {
          this.removeMruHash(expectedSha256);
        }
        throw new Error(
          `Refusing unsafe cache entry "${cacheKey}": target is not a regular file`
        );
      }
      const now = new Date();
      await fs.promises.utimes(targetPath, now, now).catch(() => {});
      if (expectedSha256) {
        this.touchMruHash(expectedSha256);
      }
      await this.enforceLruBudget(targetPath);
      return {
        filePath: targetPath,
        cacheKey,
        hit: true,
        sizeBytes: existingStat.size,
        ...(expectedSha256 !== undefined ? { sha256: expectedSha256 } : {})
      };
    }

    const existing = this.inFlight.get(cacheKey);
    if (existing) {
      return existing;
    }

    const promise = this.fetchAndStore(
      resolvedUrl,
      cacheKey,
      targetPath,
      expectedSha256,
      opts.headers,
      opts.signal
    ).finally(() => {
      if (this.inFlight.get(cacheKey) === promise) {
        this.inFlight.delete(cacheKey);
      }
    });
    this.inFlight.set(cacheKey, promise);
    return promise;
  }

  private async fetchAndStore(
    resolvedUrl: string,
    cacheKey: string,
    targetPath: string,
    expectedSha256: string | undefined,
    headers: Record<string, string> | undefined,
    signal: AbortSignal | undefined
  ): Promise<AssetDiskCacheResult> {
    if (typeof this.fetchImpl !== 'function') {
      throw new Error('fetch is not available for AssetDiskCache');
    }
    if (signal?.aborted) {
      throwIfAborted(signal);
    }

    const res = await this.fetchImpl(resolvedUrl, {
      ...(headers ? { headers } : {}),
      ...(signal ? { signal } : {})
    });
    if (!res.ok) {
      await res.body?.cancel?.().catch(() => {});
      throw new Error(`Failed to fetch asset "${resolvedUrl}" (${res.status} ${res.statusText})`);
    }

    await fs.promises.mkdir(this.cacheDir, { recursive: true });
    const tmpPath = path.join(
      this.cacheDir,
      `.${cacheKey}.${process.pid}.${randomUUID()}.tmp`
    );

    const hash = createHash('sha256');
    let fh: fs.promises.FileHandle | null = null;
    try {
      fh = await fs.promises.open(tmpPath, 'wx');
      if (res.body && typeof res.body.getReader === 'function') {
        const reader = res.body.getReader();
        try {
          while (true) {
            if (signal?.aborted) {
              await reader.cancel().catch(() => {});
              throwIfAborted(signal);
            }
            const { value, done } = await reader.read();
            if (done) {
              break;
            }
            if (value && value.byteLength > 0) {
              const chunk =
                value instanceof Uint8Array
                  ? value
                  : new Uint8Array(value as ArrayBufferLike);
              hash.update(chunk);
              let offset = 0;
              while (offset < chunk.byteLength) {
                const { bytesWritten } = await fh.write(chunk, offset, chunk.byteLength - offset);
                if (bytesWritten <= 0) {
                  throw new Error('Short write while writing asset to disk cache');
                }
                offset += bytesWritten;
              }
            }
          }
        } finally {
          reader.releaseLock();
        }
      } else {
        if (signal?.aborted) {
          throwIfAborted(signal);
        }
        const buf = new Uint8Array(await res.arrayBuffer());
        if (signal?.aborted) {
          throwIfAborted(signal);
        }
        hash.update(buf);
        let offset = 0;
        while (offset < buf.byteLength) {
          const { bytesWritten } = await fh.write(buf, offset, buf.byteLength - offset);
          if (bytesWritten <= 0) {
            throw new Error('Short write while writing asset to disk cache');
          }
          offset += bytesWritten;
        }
      }
      await fh.close();
      fh = null;

      const actualSha256 = hash.digest('hex');
      if (expectedSha256 && actualSha256 !== expectedSha256) {
        throw new Error(
          `Asset SHA-256 mismatch for "${resolvedUrl}": expected ${expectedSha256}, got ${actualSha256}`
        );
      }

      const st = await fs.promises.lstat(tmpPath);
      await fs.promises.rename(tmpPath, targetPath);
      const now = new Date();
      await fs.promises.utimes(targetPath, now, now).catch(() => {});
      if (expectedSha256) {
        this.touchMruHash(actualSha256);
      }
      await this.enforceLruBudget(targetPath);

      return {
        filePath: targetPath,
        cacheKey,
        hit: false,
        sizeBytes: st.size,
        sha256: actualSha256
      };
    } catch (err) {
      if (fh !== null) {
        await fh.close().catch(() => {});
        fh = null;
      }
      await fs.promises.unlink(tmpPath).catch(() => {});
      throw err;
    }
  }

  private enforceLruBudget(protectedPath: string): Promise<void> {
    const run = this.lruQueue.then(
      () => this.runEnforceLruBudget(protectedPath),
      () => this.runEnforceLruBudget(protectedPath)
    );
    this.lruQueue = run.catch(() => {});
    return run;
  }

  private async runEnforceLruBudget(protectedPath: string): Promise<void> {
    let entries: fs.Dirent[];
    try {
      entries = await fs.promises.readdir(this.cacheDir, { withFileTypes: true });
    } catch {
      return;
    }

    const resolvedProtected = path.resolve(protectedPath);
    const files: Array<{ filePath: string; size: number; mtimeMs: number }> = [];
    let totalBytes = 0;
    for (const entry of entries) {
      if (!entry.isFile() || entry.name.endsWith('.tmp')) {
        continue;
      }
      const filePath = path.join(this.cacheDir, entry.name);
      try {
        const st = await fs.promises.lstat(filePath);
        if (st.isSymbolicLink() || !st.isFile()) {
          continue;
        }
        totalBytes += st.size;
        files.push({ filePath, size: st.size, mtimeMs: st.mtimeMs });
      } catch {
        // Ignore files concurrently removed.
      }
    }

    if (totalBytes <= this.maxBytes) {
      return;
    }

    files.sort((a, b) => a.mtimeMs - b.mtimeMs);
    for (const item of files) {
      if (totalBytes <= this.maxBytes) {
        break;
      }
      const resolvedItem = path.resolve(item.filePath);
      const itemCacheKey = path.basename(item.filePath);
      if (
        resolvedItem === resolvedProtected ||
        this.inFlight.has(itemCacheKey) ||
        (this.activeLeases.get(resolvedItem) ?? 0) > 0
      ) {
        continue;
      }
      try {
        await fs.promises.unlink(item.filePath);
        totalBytes -= item.size;
        const evictedHash = extractDiskCacheSha256Hex(itemCacheKey);
        if (evictedHash) {
          this.removeMruHash(evictedHash);
        }
      } catch {
        // Ignore removal errors.
      }
    }
  }
}

export interface CommandExecutorOptions {
  /** Must be explicitly true to allow executing native OS commands (default false). */
  enabled?: boolean;
  /** Optional basename allowlist for permitted executables. */
  allowedCommandPrefixes?: string[];
  /** Maximum characters retained in stdoutTail/stderrTail (default 16384). */
  maxOutputTailBytes?: number;
  /** Delay before escalating SIGTERM to SIGKILL on abort/timeout (default 3000ms). */
  sigkillGraceMs?: number;
  /** Coordinator base URL injected as TABGRID_URL (without auth tokens). */
  coordinatorUrl?: string;
  /** Persistent disk cache used to materialize task assets and scriptAsset. */
  assetCache?: AssetDiskCache;
  /** Retain per-task TABGRID_RESULT_DIR after completion (default false). */
  retainResultDir?: boolean;
}

export interface CommandExecutionResult {
  exitCode: number;
  stdoutTail: string;
  stderrTail: string;
  durationMs: number;
  lastMetrics: Record<string, number>;
  provenance: CommandProvenance;
  structuredResult?: unknown;
}

interface AssetMaterializationSpec {
  asset: AssetRef;
  filename: string;
  isScript: boolean;
}

function isAssetRefLike(value: unknown): value is AssetRef & { filename?: string } {
  return (
    typeof value === 'object' &&
    value !== null &&
    !Array.isArray(value) &&
    typeof (value as { url?: unknown }).url === 'string' &&
    (value as { url: string }).url.trim().length > 0
  );
}

function resolveAssetEntryFilename(asset: AssetRef & { filename?: unknown }): string {
  if (typeof asset.filename === 'string' && asset.filename.trim().length > 0) {
    return validateCacheFilename(asset.filename);
  }
  if (typeof asset.id === 'string' && asset.id.trim().length > 0) {
    return validateCacheFilename(asset.id);
  }
  return validateCacheFilename(deriveSafeAssetFilenameFromUrl(asset.url));
}

export function resolveEffectiveScriptArgs(
  args: readonly string[],
  scriptDestPath: string,
  scriptFilename: string,
  scriptAssetRaw: string | undefined
): string[] {
  const nextArgs = [...args];
  if (nextArgs.includes(scriptDestPath)) {
    return nextArgs;
  }
  const matchIdx = nextArgs.findIndex(
    (arg) =>
      arg === scriptFilename ||
      (scriptAssetRaw !== undefined && arg === scriptAssetRaw)
  );
  if (matchIdx !== -1) {
    nextArgs[matchIdx] = scriptDestPath;
    return nextArgs;
  }
  if (nextArgs.some((arg) => INLINE_EXEC_FLAGS.has(arg))) {
    return nextArgs;
  }
  return [scriptDestPath, ...nextArgs];
}

async function readStructuredResultFile(
  resultDir: string,
  appendLog?: ExecutorContext['appendLog']
): Promise<unknown> {
  const resultJsonPath = path.join(resultDir, 'result.json');
  let st: fs.Stats;
  try {
    st = await fs.promises.lstat(resultJsonPath);
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') {
      return undefined;
    }
    return undefined;
  }
  if (st.isSymbolicLink() || !st.isFile()) {
    return undefined;
  }
  if (st.size > DEFAULT_MAX_STRUCTURED_RESULT_BYTES) {
    appendLog?.(
      'system',
      'warn',
      `Ignoring result.json (${st.size} bytes exceeds ${DEFAULT_MAX_STRUCTURED_RESULT_BYTES} byte limit)`
    );
    return undefined;
  }
  try {
    const raw = await fs.promises.readFile(resultJsonPath, 'utf8');
    return JSON.parse(raw) as unknown;
  } catch {
    appendLog?.('system', 'warn', 'Ignoring malformed JSON in TABGRID_RESULT_DIR/result.json');
    return undefined;
  }
}

/**
 * Trusted native OS command executor for `'command'` tasks.
 * Disabled by default for public safety unless explicitly opted in.
 */
export class CommandExecutor implements TaskExecutor {
  readonly kind = 'command' as const;
  private readonly enabled: boolean;
  private readonly allowedCommandPrefixes?: string[];
  private readonly maxOutputTailBytes: number;
  private readonly sigkillGraceMs: number;
  private readonly coordinatorUrl?: string;
  private readonly assetCache?: AssetDiskCache;
  private readonly retainResultDir: boolean;

  constructor(opts: CommandExecutorOptions = {}) {
    this.enabled = opts.enabled === true;
    this.allowedCommandPrefixes =
      opts.allowedCommandPrefixes !== undefined
        ? opts.allowedCommandPrefixes.map((p) => p.trim()).filter((p) => p.length > 0)
        : undefined;
    this.maxOutputTailBytes =
      opts.maxOutputTailBytes !== undefined &&
      Number.isFinite(opts.maxOutputTailBytes) &&
      opts.maxOutputTailBytes > 0
        ? Math.floor(opts.maxOutputTailBytes)
        : DEFAULT_COMMAND_TAIL_BYTES;
    this.sigkillGraceMs =
      opts.sigkillGraceMs !== undefined &&
      Number.isFinite(opts.sigkillGraceMs) &&
      opts.sigkillGraceMs >= 0
        ? Math.floor(opts.sigkillGraceMs)
        : DEFAULT_SIGKILL_GRACE_MS;
    this.coordinatorUrl =
      opts.coordinatorUrl && opts.coordinatorUrl.trim().length > 0
        ? sanitizeCoordinatorUrlForEnv(opts.coordinatorUrl)
        : undefined;
    this.assetCache = opts.assetCache;
    this.retainResultDir = opts.retainResultDir === true;
  }

  async execute(ctx: ExecutorContext): Promise<CommandExecutionResult> {
    if (!this.enabled) {
      throw new Error(
        'CommandExecutor is disabled by default; start worker with --allow-trusted-commands (or TABGRID_ALLOW_TRUSTED_COMMANDS=1) to enable command execution'
      );
    }
    throwIfAborted(ctx.signal);

    const payload = ctx.task.payload ?? {};
    if (typeof payload.command !== 'string' || payload.command.trim().length === 0) {
      throw new Error('command payload requires a non-empty "command" string');
    }
    const command = payload.command.trim();

    if (
      this.allowedCommandPrefixes !== undefined &&
      !matchesCommandAllowlist(command, this.allowedCommandPrefixes)
    ) {
      throw new Error(
        `Command "${command}" is not permitted by allowedCommandPrefixes allowlist`
      );
    }

    let args: string[] = [];
    if (payload.args !== undefined) {
      if (!Array.isArray(payload.args) || payload.args.some((a) => typeof a !== 'string')) {
        throw new Error('command payload "args" must be an array of strings');
      }
      args = payload.args as string[];
    }

    const cwd =
      typeof payload.cwd === 'string' && payload.cwd.trim().length > 0
        ? payload.cwd.trim()
        : undefined;
    const effectiveCwd = cwd ?? process.cwd();

    if (payload.env !== undefined && (typeof payload.env !== 'object' || payload.env === null || Array.isArray(payload.env))) {
      throw new Error('command payload "env" must be an object of string values');
    }
    const payloadEnv = payload.env as Record<string, unknown> | undefined;
    const env = buildSanitizedCommandEnv(
      process.env,
      payloadEnv,
      {
        platform: process.platform,
        arch: process.arch,
        hasCuda: nodeHasCudaCapabilities(ctx.capabilities),
        isGpuTask: isGpuTask(ctx.task)
      }
    );

    if (this.coordinatorUrl && !hasEnvKeyCaseInsensitive(payloadEnv, 'TABGRID_URL')) {
      deleteEnvKeyCaseInsensitive(env, 'TABGRID_URL');
      env.TABGRID_URL = this.coordinatorUrl;
    }

    const discoveredPython = ctx.capabilities?.python?.path?.trim();
    if (
      discoveredPython &&
      !env.TABGRID_PYTHON &&
      !hasEnvKeyCaseInsensitive(payloadEnv, 'TABGRID_PYTHON')
    ) {
      env.TABGRID_PYTHON = discoveredPython;
    }

    let verifyOutputs: string[] = [];
    if (payload.verifyOutputs !== undefined) {
      if (
        !Array.isArray(payload.verifyOutputs) ||
        payload.verifyOutputs.some((p) => typeof p !== 'string' || p.trim().length === 0)
      ) {
        throw new Error('command payload "verifyOutputs" must be an array of non-empty strings');
      }
      verifyOutputs = payload.verifyOutputs.map((p) => p.trim());
    }

    let requestedBackend: string | null = null;
    if (payload.requestedBackend !== undefined && payload.requestedBackend !== null) {
      if (typeof payload.requestedBackend !== 'string') {
        throw new Error('command payload "requestedBackend" must be a string');
      }
      const trimmedBackend = payload.requestedBackend.trim();
      requestedBackend = trimmedBackend.length > 0 ? trimmedBackend : null;
    }

    let payloadTimeoutMs: number | undefined;
    if (payload.timeoutMs !== undefined) {
      if (
        typeof payload.timeoutMs !== 'number' ||
        !Number.isFinite(payload.timeoutMs) ||
        payload.timeoutMs <= 0
      ) {
        throw new Error('command payload "timeoutMs" must be a positive finite number');
      }
      payloadTimeoutMs = payload.timeoutMs;
    }

    let metricPattern: string | undefined;
    if (payload.metricPattern !== undefined) {
      if (typeof payload.metricPattern !== 'string' || payload.metricPattern.trim().length === 0) {
        throw new Error('command payload "metricPattern" must be a non-empty string');
      }
      metricPattern = payload.metricPattern;
      // Validate regex eagerly before spawning.
      new RegExp(metricPattern, 'i');
    }

    const jobDefaultAssets = (
      ctx as ExecutorContext & { job?: { defaultAssets?: unknown } }
    ).job?.defaultAssets;
    const assetById = new Map<string, AssetRef & { filename?: string }>();
    const collectAssets = (list: unknown): void => {
      if (!Array.isArray(list)) {
        return;
      }
      for (const item of list) {
        if (isAssetRefLike(item)) {
          const key = item.id?.trim() || item.cacheKey?.trim() || item.url;
          assetById.set(key, item);
        }
      }
    };
    collectAssets(jobDefaultAssets);
    collectAssets(ctx.task.assets);
    collectAssets(payload.assets);

    let scriptAssetRaw: string | undefined;
    let scriptAssetSpec: (AssetRef & { filename?: string }) | undefined;
    if (payload.scriptAsset !== undefined && payload.scriptAsset !== null) {
      if (typeof payload.scriptAsset === 'string') {
        const trimmedScript = payload.scriptAsset.trim();
        if (trimmedScript.length === 0) {
          throw new Error('command payload "scriptAsset" must be a non-empty string');
        }
        scriptAssetRaw = trimmedScript;
        const matched =
          assetById.get(trimmedScript) ??
          Array.from(assetById.values()).find(
            (a) => a.id === trimmedScript || a.cacheKey === trimmedScript
          );
        if (matched) {
          scriptAssetSpec = matched;
        } else if (
          /^https?:\/\//i.test(trimmedScript) ||
          trimmedScript.startsWith('/')
        ) {
          const derivedId = deriveSafeAssetFilenameFromUrl(trimmedScript);
          scriptAssetSpec = { id: derivedId, url: trimmedScript };
          assetById.set(derivedId, scriptAssetSpec);
        } else {
          throw new Error(
            `command payload scriptAsset "${trimmedScript}" not found in task assets`
          );
        }
      } else if (isAssetRefLike(payload.scriptAsset)) {
        scriptAssetSpec = payload.scriptAsset;
        const key = scriptAssetSpec.id?.trim() || scriptAssetSpec.url;
        scriptAssetRaw = key;
        assetById.set(key, scriptAssetSpec);
      } else {
        throw new Error('command payload "scriptAsset" must be a non-empty string');
      }
    }

    const materializations: AssetMaterializationSpec[] = [];
    const seenFilenames = new Set<string>();
    for (const asset of assetById.values()) {
      const filename = resolveAssetEntryFilename(asset);
      if (seenFilenames.has(filename)) {
        throw new Error(`Duplicate asset filename "${filename}" in task`);
      }
      seenFilenames.add(filename);
      const isScript =
        scriptAssetSpec !== undefined &&
        (asset === scriptAssetSpec ||
          (asset.id && asset.id === scriptAssetSpec.id) ||
          asset.url === scriptAssetSpec.url);
      materializations.push({ asset, filename, isScript });
    }

    const resultDir = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'tabgrid-result-'));
    env.TABGRID_RESULT_DIR = resultDir;
    let assetsDir: string | undefined;
    let assetCacheForRelease: AssetDiskCache | undefined;
    const acquiredCachePaths: string[] = [];

    try {
      let effectiveArgs = [...args];
      if (materializations.length > 0) {
        assetsDir = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'tabgrid-assets-'));
        const cache =
          this.assetCache ?? new AssetDiskCache({ baseUrl: this.coordinatorUrl });
        assetCacheForRelease = cache;
        let scriptDestPath: string | undefined;
        let scriptFilename: string | undefined;

        for (const item of materializations) {
          throwIfAborted(ctx.signal);
          const fetched = await cache.getOrFetch({
            url: item.asset.url,
            sha256: item.asset.sha256,
            filename: item.filename,
            signal: ctx.signal
          });
          const destPath = path.join(assetsDir, item.filename);
          if (!isPathInsideDir(assetsDir, destPath)) {
            throw new Error(`Asset filename escapes per-task directory: ${item.filename}`);
          }
          if (item.isScript) {
            await fs.promises.copyFile(fetched.filePath, destPath);
            if (process.platform !== 'win32') {
              await fs.promises.chmod(destPath, 0o755).catch(() => {});
            }
            scriptDestPath = destPath;
            scriptFilename = item.filename;
          } else {
            cache.acquirePath(fetched.filePath);
            acquiredCachePaths.push(fetched.filePath);
            try {
              await fs.promises.symlink(fetched.filePath, destPath);
            } catch {
              await fs.promises.copyFile(fetched.filePath, destPath);
            }
          }
        }

        env.TABGRID_ASSETS_DIR = assetsDir;
        if (scriptDestPath && scriptFilename) {
          env.TABGRID_SCRIPT_PATH = scriptDestPath;
          effectiveArgs = resolveEffectiveScriptArgs(
            effectiveArgs,
            scriptDestPath,
            scriptFilename,
            scriptAssetRaw
          );
        }
      }

      throwIfAborted(ctx.signal);

      const startedAt = Date.now();
      const stdoutHash = createHash('sha256');
      const stderrHash = createHash('sha256');
      let stdoutTail = '';
      let stderrTail = '';
      let stdoutLineBuf = '';
      let stderrLineBuf = '';
      const lastMetrics: Record<string, number> = {};
      let lastProgress = 0;
      let lastStage: string | undefined;
      let lastUnitLabel: string | undefined;
      let lastUnitsDone: number | undefined;
      let lastUnitsTotal: number | undefined;

      const handleLine = (line: string, isStderr: boolean): void => {
        const trimmed = line.trim();
        if (!trimmed) {
          return;
        }
        ctx.appendLog?.(isStderr ? 'stderr' : 'stdout', 'info', trimmed);
        const parsed = parseCommandMetricsLine(trimmed, metricPattern);
        const metricEntries = Object.entries(parsed.metrics);
        const hasGoalFields =
          parsed.progress !== undefined ||
          parsed.step !== undefined ||
          parsed.totalSteps !== undefined ||
          parsed.unitsDone !== undefined ||
          parsed.unitsTotal !== undefined ||
          parsed.stage !== undefined ||
          parsed.message !== undefined;
        if (metricEntries.length === 0 && !hasGoalFields) {
          return;
        }
        for (const [k, v] of metricEntries) {
          lastMetrics[k] = v;
        }
        if (parsed.progress !== undefined) {
          lastProgress = parsed.progress;
        }
        if (parsed.stage !== undefined) {
          lastStage = parsed.stage;
        }
        if (parsed.unitLabel !== undefined) {
          lastUnitLabel = parsed.unitLabel;
        }
        if (parsed.unitsDone !== undefined) {
          lastUnitsDone = parsed.unitsDone;
        } else if (parsed.step !== undefined) {
          lastUnitsDone = parsed.step;
        }
        if (parsed.unitsTotal !== undefined) {
          lastUnitsTotal = parsed.unitsTotal;
        } else if (parsed.totalSteps !== undefined) {
          lastUnitsTotal = parsed.totalSteps;
        }

        const summaryParts: string[] = [];
        if (lastUnitsDone !== undefined && lastUnitsTotal !== undefined) {
          summaryParts.push(`step=${lastUnitsDone}/${lastUnitsTotal}`);
        }
        if (lastMetrics.loss !== undefined) {
          summaryParts.push(`loss=${lastMetrics.loss}`);
        }
        if (lastMetrics.lr !== undefined) {
          summaryParts.push(`lr=${lastMetrics.lr}`);
        }
        const message =
          parsed.message !== undefined
            ? parsed.message
            : summaryParts.length > 0
              ? summaryParts.join(' ')
              : lastStage
                ? lastStage
                : trimmed.slice(0, 200);
        ctx.reportProgress(lastProgress, message);
        if (ctx.reportGoal) {
          ctx.reportGoal({
            progress: lastProgress,
            ...(lastUnitsDone !== undefined ? { unitsDone: lastUnitsDone } : {}),
            ...(lastUnitsTotal !== undefined ? { unitsTotal: lastUnitsTotal } : {}),
            ...(lastUnitLabel !== undefined
              ? { unitLabel: lastUnitLabel }
              : lastUnitsDone !== undefined && lastUnitsTotal !== undefined
                ? { unitLabel: 'steps' }
                : {}),
            ...(lastStage !== undefined ? { stage: lastStage } : {}),
            message,
            ...(Object.keys(lastMetrics).length > 0
              ? { metrics: { ...lastMetrics } }
              : {})
          });
        }
      };

      const MAX_LINE_BUFFER_BYTES = 65_536;
      const consumeLines = (
        lineBuf: string,
        chunkStr: string,
        isStderr: boolean
      ): string => {
        let nextBuf = lineBuf + chunkStr;
        const lines = nextBuf.split(/\r\n|\n|\r/);
        nextBuf = lines.pop() ?? '';
        if (Buffer.byteLength(nextBuf, 'utf8') > MAX_LINE_BUFFER_BYTES) {
          nextBuf = nextBuf.slice(-MAX_LINE_BUFFER_BYTES);
          while (Buffer.byteLength(nextBuf, 'utf8') > MAX_LINE_BUFFER_BYTES) {
            nextBuf = nextBuf.slice(-Math.floor(nextBuf.length / 2));
          }
        }
        for (const line of lines) {
          handleLine(line, isStderr);
        }
        return nextBuf;
      };

      const feedChunk = (chunkStr: string, isStderr: boolean): void => {
        if (isStderr) {
          stderrTail = appendBoundedTail(stderrTail, chunkStr, this.maxOutputTailBytes);
          stderrLineBuf = consumeLines(stderrLineBuf, chunkStr, true);
        } else {
          stdoutTail = appendBoundedTail(stdoutTail, chunkStr, this.maxOutputTailBytes);
          stdoutLineBuf = consumeLines(stdoutLineBuf, chunkStr, false);
        }
      };

      return await new Promise<CommandExecutionResult>((resolve, reject) => {
        let settled = false;
        let killTimer: ReturnType<typeof setTimeout> | undefined;
        let timeoutTimer: ReturnType<typeof setTimeout> | undefined;
        let terminationReason: Error | null = null;
        let timedOut = false;
        let aborted = false;

        const isPosix = process.platform !== 'win32';
        const child: ChildProcess = spawn(command, effectiveArgs, {
          ...(cwd !== undefined ? { cwd } : {}),
          env,
          shell: false,
          windowsHide: true,
          ...(isPosix ? { detached: true } : {})
        });

        ctx.setLiveTaskProvider?.(() => ({
          taskId: ctx.task.id,
          stdoutTail,
          stderrTail,
          metrics: { ...lastMetrics },
          ...(ctx.task.goal !== undefined ? { goal: ctx.task.goal } : {}),
          ...(typeof child.pid === 'number'
            ? { childPid: child.pid, childCommand: command }
            : {})
        }));

        const terminateChild = (err: Error): void => {
          if (terminationReason) {
            return;
          }
          terminationReason = err;
          if (killTimer === undefined) {
            killTimer = terminateProcessTree(child, {
              sigkillGraceMs: this.sigkillGraceMs
            });
          }
        };

        const onAbort = (): void => {
          aborted = true;
          const err =
            ctx.signal.reason instanceof Error
              ? ctx.signal.reason
              : new Error('Command execution aborted');
          terminateChild(err);
        };

        const cleanup = (): void => {
          ctx.setLiveTaskProvider?.(null);
          ctx.signal.removeEventListener('abort', onAbort);
          if (killTimer !== undefined) {
            clearTimeout(killTimer);
            killTimer = undefined;
          }
          if (timeoutTimer !== undefined) {
            clearTimeout(timeoutTimer);
            timeoutTimer = undefined;
          }
        };

        ctx.signal.addEventListener('abort', onAbort, { once: true });
        if (ctx.signal.aborted) {
          onAbort();
        }

        if (payloadTimeoutMs !== undefined) {
          timeoutTimer = setTimeout(() => {
            timedOut = true;
            terminateChild(
              new Error(`Command "${command}" timed out after ${payloadTimeoutMs}ms`)
            );
          }, Math.min(payloadTimeoutMs, 0x7fffffff));
          timeoutTimer.unref?.();
        }

        child.stdout?.on('data', (chunk: Buffer | string) => {
          stdoutHash.update(chunk);
          feedChunk(typeof chunk === 'string' ? chunk : chunk.toString('utf8'), false);
        });

        child.stderr?.on('data', (chunk: Buffer | string) => {
          stderrHash.update(chunk);
          feedChunk(typeof chunk === 'string' ? chunk : chunk.toString('utf8'), true);
        });

        child.once('error', (err) => {
          if (settled) {
            return;
          }
          settled = true;
          cleanup();
          reject(terminationReason ?? err);
        });

        child.once('close', (code, signal) => {
          if (settled) {
            return;
          }
          settled = true;
          cleanup();

          if (stdoutLineBuf.length > 0) {
            handleLine(stdoutLineBuf, false);
            stdoutLineBuf = '';
          }
          if (stderrLineBuf.length > 0) {
            handleLine(stderrLineBuf, true);
            stderrLineBuf = '';
          }

          if (aborted || ctx.signal.aborted) {
            reject(
              terminationReason ??
                (ctx.signal.reason instanceof Error
                  ? ctx.signal.reason
                  : new Error('Command execution aborted'))
            );
            return;
          }

          if (timedOut) {
            reject(
              terminationReason ??
                new Error(`Command "${command}" timed out after ${payloadTimeoutMs}ms`)
            );
            return;
          }

          if (terminationReason) {
            reject(terminationReason);
            return;
          }

          const durationMs = Math.max(0, Date.now() - startedAt);
          if (code !== 0) {
            const exitDesc = code !== null ? `code ${code}` : `signal ${signal ?? 'unknown'}`;
            const tail = stderrTail.trim().slice(-300);
            reject(
              new Error(
                `Command "${command}" exited with ${exitDesc}${tail ? `: ${tail}` : ''}`
              )
            );
            return;
          }

          const stdoutSha256 = stdoutHash.digest('hex');
          const stderrSha256 = stderrHash.digest('hex');

          void (async () => {
            try {
              const outputFileHashes = await hashVerifiedOutputs(verifyOutputs, effectiveCwd);
              throwIfAborted(ctx.signal);
              const structuredResult = await readStructuredResultFile(resultDir, ctx.appendLog);
              throwIfAborted(ctx.signal);
              const gitInfo = await probeGitProvenance(effectiveCwd);
              throwIfAborted(ctx.signal);
              const provenance: CommandProvenance = {
                command,
                args: [...effectiveArgs],
                cwd: effectiveCwd,
                hostname: os.hostname(),
                platform: os.platform(),
                arch: os.arch(),
                exitCode: code,
                signal: signal ?? null,
                timedOut,
                aborted,
                durationMs,
                stdoutSha256,
                stderrSha256,
                gpuBackends: [...(ctx.capabilities?.nativeGpuBackends ?? [])],
                gpuRenderer: ctx.capabilities?.gpuRenderer ?? '',
                requestedBackend,
                gitCommit: gitInfo.gitCommit,
                gitDirty: gitInfo.gitDirty,
                outputFileHashes
              };
              resolve({
                exitCode: 0,
                stdoutTail,
                stderrTail,
                durationMs,
                lastMetrics,
                provenance,
                ...(structuredResult !== undefined ? { structuredResult } : {})
              });
            } catch (err) {
              reject(err instanceof Error ? err : new Error(String(err)));
            }
          })();
        });
      });
    } finally {
      for (const cachedPath of acquiredCachePaths) {
        assetCacheForRelease?.releasePath(cachedPath);
      }
      if (assetsDir) {
        await fs.promises.rm(assetsDir, { recursive: true, force: true }).catch(() => {});
      }
      if (!this.retainResultDir) {
        await fs.promises.rm(resultDir, { recursive: true, force: true }).catch(() => {});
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

function round2Gflops(value: number): number {
  if (!Number.isFinite(value) || value <= 0) {
    return 0;
  }
  return Math.round(value * 100) / 100;
}

/**
 * Returns true only when an NVIDIA CUDA GPU has low utilization (<= 50%),
 * low VRAM usage (<= 4096 MiB), and >= 2048 MiB free VRAM headroom so running
 * a small GEMM micro-benchmark will never disturb or OOM active GPU training.
 */
export function isCudaBenchmarkSafe(nvidia: NvidiaGpuInfo | null | undefined): boolean {
  if (!nvidia) {
    return false;
  }
  if (
    typeof nvidia.gpuUtilPct !== 'number' ||
    !Number.isFinite(nvidia.gpuUtilPct) ||
    nvidia.gpuUtilPct < 0 ||
    nvidia.gpuUtilPct > 50
  ) {
    return false;
  }
  if (
    typeof nvidia.vramUsedMb !== 'number' ||
    !Number.isFinite(nvidia.vramUsedMb) ||
    nvidia.vramUsedMb < 0 ||
    nvidia.vramUsedMb > 4096
  ) {
    return false;
  }
  return nvidia.vramMb - nvidia.vramUsedMb >= 2048;
}

const NATIVE_GPU_FP32_ESTIMATES: ReadonlyArray<readonly [RegExp, number]> = [
  [/\brtx\s*5090\b/i, 90_000],
  [/\brtx\s*5080\b/i, 50_000],
  [/\brtx\s*5070\s*ti\b/i, 40_000],
  [/\brtx\s*5070\b/i, 29_000],
  [/\brtx\s*4090\b/i, 72_000],
  [/\brtx\s*4080\s*super\b/i, 46_000],
  [/\brtx\s*4080\b/i, 43_000],
  [/\brtx\s*4070\s*ti\s*super\b/i, 38_000],
  [/\brtx\s*4070\s*ti\b/i, 35_000],
  [/\brtx\s*4070\s*super\b/i, 31_000],
  [/\brtx\s*4070\b/i, 26_000],
  [/\brtx\s*4060\s*ti\b/i, 19_000],
  [/\brtx\s*4060\b/i, 13_000],
  [/\brtx\s*3090\s*ti\b/i, 35_000],
  [/\brtx\s*3090\b/i, 31_000],
  [/\brtx\s*3080\s*ti\b/i, 30_000],
  [/\brtx\s*3080\b/i, 26_000],
  [/\brtx\s*3070\s*ti\b/i, 19_000],
  [/\brtx\s*3070\b/i, 18_000],
  [/\brtx\s*3060\s*ti\b/i, 14_500],
  [/\brtx\s*3060\b/i, 11_000],
  [/\brtx\s*a6000\b/i, 34_000],
  [/\brtx\s*a5000\b/i, 24_000],
  [/\brtx\s*a4000\b/i, 17_000],
  [/\bh100\b/i, 60_000],
  [/\ba100\b/i, 19_500],
  [/\bl40s\b/i, 80_000],
  [/\bl40\b/i, 78_000],
  [/\bl4\b/i, 26_000],
  [/\ba10g?\b/i, 27_000],
  [/\bt4\b/i, 7_500],
  [/\bapple\s*m4\s*max\b/i, 15_000],
  [/\bapple\s*m4\s*pro\b/i, 6_500],
  [/\bapple\s*m4\b/i, 4_200],
  [/\bapple\s*m3\s*ultra\b/i, 26_000],
  [/\bapple\s*m3\s*max\b/i, 13_000],
  [/\bapple\s*m3\s*pro\b/i, 4_100],
  [/\bapple\s*m3\b/i, 3_400],
  [/\bapple\s*m2\s*ultra\b/i, 24_000],
  [/\bapple\s*m2\s*max\b/i, 12_000],
  [/\bapple\s*m2\s*pro\b/i, 6_000],
  [/\bapple\s*m2\b/i, 3_400],
  [/\bapple\s*m1\s*ultra\b/i, 19_000],
  [/\bapple\s*m1\s*max\b/i, 9_500],
  [/\bapple\s*m1\s*pro\b/i, 4_800],
  [/\bapple\s*m1\b/i, 2_400]
];

/**
 * Returns a conservative sustained FP32 GEMM GFLOPS estimate for known native GPUs
 * when live GPU benchmarking is skipped (e.g. busy CUDA training or missing runtime).
 */
export function estimateNativeGpuGflops(gpuRenderer: string, gpuVendor = ''): number {
  const combined = `${gpuVendor} ${gpuRenderer}`.trim();
  if (!combined) {
    return 0;
  }
  for (const [pattern, gflops] of NATIVE_GPU_FP32_ESTIMATES) {
    if (pattern.test(combined)) {
      return gflops;
    }
  }
  return 0;
}

const GPU_BENCH_CACHE_TTL_MS = 30 * 24 * 60 * 60 * 1000;

interface GpuBenchCacheEntry {
  gflops: number;
  updatedAt: number;
}

function readGpuBenchmarkCache(cachePath: string | null, key: string): number {
  if (!cachePath || !key) {
    return 0;
  }
  try {
    const raw = fs.readFileSync(cachePath, 'utf8');
    const parsed = JSON.parse(raw) as Record<string, GpuBenchCacheEntry>;
    const entry = parsed?.[key];
    if (
      entry &&
      typeof entry.gflops === 'number' &&
      Number.isFinite(entry.gflops) &&
      entry.gflops > 0 &&
      typeof entry.updatedAt === 'number' &&
      Date.now() - entry.updatedAt <= GPU_BENCH_CACHE_TTL_MS
    ) {
      return round2Gflops(entry.gflops);
    }
  } catch {
    // Missing or unreadable cache is harmless.
  }
  return 0;
}

function writeGpuBenchmarkCache(cachePath: string | null, key: string, gflops: number): void {
  if (!cachePath || !key || !Number.isFinite(gflops) || gflops <= 0) {
    return;
  }
  try {
    let existing: Record<string, GpuBenchCacheEntry> = {};
    try {
      const raw = fs.readFileSync(cachePath, 'utf8');
      const parsed = JSON.parse(raw) as unknown;
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        existing = parsed as Record<string, GpuBenchCacheEntry>;
      }
    } catch {
      existing = {};
    }
    existing[key] = { gflops: round2Gflops(gflops), updatedAt: Date.now() };
    fs.writeFileSync(cachePath, JSON.stringify(existing), 'utf8');
  } catch {
    // Ignore non-writable temp cache paths.
  }
}

const PYTHON_GPU_GEMM_SCRIPT = [
  'import json, sys, time',
  'backend = sys.argv[1]',
  'N = 2048',
  'flops = 2.0 * N * N * N',
  'trials = []',
  "if backend == 'mlx':",
  '  import mlx.core as mx',
  '  a = mx.ones((N, N), dtype=mx.float32)',
  '  b = mx.ones((N, N), dtype=mx.float32)',
  '  mx.eval(a, b)',
  '  for _ in range(3):',
  '    c = mx.matmul(a, b)',
  '    mx.eval(c)',
  '  for _ in range(7):',
  '    t0 = time.perf_counter()',
  '    c = mx.matmul(a, b)',
  '    mx.eval(c)',
  '    dt = time.perf_counter() - t0',
  '    if dt > 0: trials.append(flops / (dt * 1e9))',
  'else:',
  '  import torch',
  "  dev = torch.device('cuda' if backend == 'cuda' else 'mps')",
  '  a = torch.ones((N, N), device=dev, dtype=torch.float32)',
  '  b = torch.ones((N, N), device=dev, dtype=torch.float32)',
  "  sync = torch.cuda.synchronize if backend == 'cuda' else torch.mps.synchronize",
  '  sync()',
  '  for _ in range(3):',
  '    c = torch.matmul(a, b)',
  '    sync()',
  '  for _ in range(7):',
  '    t0 = time.perf_counter()',
  '    c = torch.matmul(a, b)',
  '    sync()',
  '    dt = time.perf_counter() - t0',
  '    if dt > 0: trials.append(flops / (dt * 1e9))',
  'trials.sort()',
  'mid = trials[len(trials) // 2] if trials else 0.0',
  'print(json.dumps({"gflops": round(mid, 2)}))'
].join('\n');

async function runPythonGpuGemmBenchmark(
  backend: 'cuda' | 'mps' | 'mlx'
): Promise<number> {
  const candidates: string[] = [];
  const envPy = process.env.TABGRID_PYTHON?.trim();
  if (envPy) {
    candidates.push(envPy);
  }
  if (process.platform === 'win32') {
    candidates.push('python', 'python3');
  } else {
    candidates.push('python3', 'python');
  }
  for (const bin of candidates) {
    const out = await execFileStdout(bin, ['-c', PYTHON_GPU_GEMM_SCRIPT, backend], 8_000);
    if (!out) {
      continue;
    }
    try {
      const parsed = JSON.parse(out.trim()) as { gflops?: unknown };
      if (
        typeof parsed.gflops === 'number' &&
        Number.isFinite(parsed.gflops) &&
        parsed.gflops > 0
      ) {
        return round2Gflops(parsed.gflops);
      }
    } catch {
      // Try next Python candidate.
    }
  }
  return 0;
}

function buildMultiCoreCpuWorkerCode(dim: number): string {
  return `
const { parentPort } = require('node:worker_threads');
const DIM = ${dim};
const LEN = DIM * DIM;
const A = new Float32Array(LEN);
const B = new Float32Array(LEN);
const C = new Float32Array(LEN);
for (let i = 0; i < LEN; i++) {
  A[i] = Math.fround(1.0 + (i & 7) * 0.001);
  B[i] = Math.fround(0.999 - (i & 7) * 0.001);
}
function runGemmBatch(batches) {
  let acc = 0;
  for (let batch = 0; batch < batches; batch++) {
    for (let i = 0; i < DIM; i += 2) {
      const r0 = i * DIM;
      const r1 = r0 + DIM;
      for (let j = 0; j < DIM; j += 4) {
        let c00 = 0, c01 = 0, c02 = 0, c03 = 0;
        let c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        for (let k = 0; k < DIM; k++) {
          const a0 = A[r0 + k], a1 = A[r1 + k];
          const bk = k * DIM + j;
          const b0 = B[bk], b1 = B[bk + 1], b2 = B[bk + 2], b3 = B[bk + 3];
          c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
          c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
        }
        C[r0 + j] = c00; C[r0 + j + 1] = c01; C[r0 + j + 2] = c02; C[r0 + j + 3] = c03;
        C[r1 + j] = c10; C[r1 + j + 1] = c11; C[r1 + j + 2] = c12; C[r1 + j + 3] = c13;
      }
    }
    acc += C[0] + C[LEN - 1];
  }
  return acc;
}
function nowMs() {
  return Number(process.hrtime.bigint()) / 1e6;
}
parentPort.on('message', (msg) => {
  if (msg.type === 'warmup') {
    let bestRate = 0;
    let sum = 0;
    for (let w = 0; w < msg.warmupRounds; w++) {
      const t0 = nowMs();
      let batches = 0;
      do {
        sum += runGemmBatch(1);
        batches++;
      } while (batches < msg.minBatches || nowMs() - t0 < msg.warmupMs);
      const dt = nowMs() - t0;
      if (dt > 0) bestRate = Math.max(bestRate, batches / dt);
    }
    parentPort.postMessage({ batchesPerMs: bestRate, sum });
  } else if (msg.type === 'run') {
    const sum = runGemmBatch(msg.batches);
    parentPort.postMessage({ sum });
  }
});
`;
}

/**
 * Measures true simultaneous multi-core CPU GFLOPS using `node:worker_threads`
 * running the exact 2x4 register-blocked Float32 GEMM (`2 * M * N * K` FLOPs)
 * across available logical CPU cores, with warmup calibration, 7 timed wall-clock
 * rounds via `process.hrtime.bigint()`, robust median outlier rejection, timeout
 * protection, and clean single-thread fallback.
 */
export async function benchmarkNodeMultiCoreCpuGflops(
  opts: BenchmarkNodeCpuOptions = {}
): Promise<number> {
  const threadCount = Math.min(
    64,
    Math.max(1, Math.floor(opts.threads ?? os.cpus().length))
  );
  if (threadCount <= 1) {
    return opts.benchmarkMs !== undefined
      ? benchmarkCpuGflops(opts.benchmarkMs)
      : benchmarkCpuGflops();
  }

  const rawDim =
    opts.matrixSize !== undefined && Number.isFinite(opts.matrixSize) && opts.matrixSize >= 4
      ? Math.floor(opts.matrixSize)
      : 64;
  const dim = Math.max(4, Math.floor(rawDim / 4) * 4);
  const rounds = Math.max(5, Math.floor(opts.rounds ?? 7));
  const warmupMs =
    opts.warmupMs !== undefined
      ? Math.max(1, opts.warmupMs)
      : opts.benchmarkMs !== undefined
        ? Math.max(2, opts.benchmarkMs * 0.2)
        : 25;
  const roundMs =
    opts.roundMs !== undefined
      ? Math.max(1, opts.roundMs)
      : opts.benchmarkMs !== undefined
        ? Math.max(2, opts.benchmarkMs * 0.12)
        : 40;
  const timeoutMs = Math.max(500, Math.floor(opts.timeoutMs ?? 8_000));
  const workerScript = buildMultiCoreCpuWorkerCode(dim);
  const flopsPerBatch = 2 * dim * dim * dim;

  const workers: Worker[] = [];
  let timer: ReturnType<typeof setTimeout> | undefined;

  const runWorkers = async (): Promise<number> => {
    for (let i = 0; i < threadCount; i++) {
      workers.push(new Worker(workerScript, { eval: true }));
    }

    const sendAll = <T>(payload: unknown): Promise<T[]> =>
      Promise.all(
        workers.map(
          (worker) =>
            new Promise<T>((resolve, reject) => {
              const onMessage = (msg: T): void => {
                cleanup();
                resolve(msg);
              };
              const onError = (err: Error): void => {
                cleanup();
                reject(err);
              };
              const onExit = (code: number): void => {
                cleanup();
                reject(new Error(`Worker exited early with code ${code}`));
              };
              const cleanup = (): void => {
                worker.off('message', onMessage);
                worker.off('error', onError);
                worker.off('exit', onExit);
              };
              worker.on('message', onMessage);
              worker.on('error', onError);
              worker.on('exit', onExit);
              worker.postMessage(payload);
            })
        )
      );

    // Phase 1: Warmup & JIT tier-up across all worker threads simultaneously.
    const warmupResults = await sendAll<{ batchesPerMs: number }>({
      type: 'warmup',
      warmupRounds: 2,
      warmupMs,
      minBatches: opts.benchmarkMs !== undefined ? 2 : 8
    });
    let maxRate = 0;
    for (const r of warmupResults) {
      if (Number.isFinite(r.batchesPerMs) && r.batchesPerMs > maxRate) {
        maxRate = r.batchesPerMs;
      }
    }
    const batchesPerRound = Math.max(1, Math.round(maxRate * roundMs));
    const flopsPerRound = threadCount * batchesPerRound * flopsPerBatch;

    // Phase 2: 7 simultaneous wall-clock rounds timed via hrtime.bigint().
    const trialGflops: number[] = [];
    for (let r = 0; r < rounds; r++) {
      const t0 = process.hrtime.bigint();
      await sendAll<{ sum: number }>({ type: 'run', batches: batchesPerRound });
      const dtMs = Number(process.hrtime.bigint() - t0) / 1e6;
      if (Number.isFinite(dtMs) && dtMs > 0) {
        trialGflops.push(flopsPerRound / ((dtMs / 1000) * 1e9));
      }
    }
    return round2Gflops(computeRobustMedian(trialGflops));
  };

  try {
    const measured = await Promise.race([
      runWorkers(),
      new Promise<number>((_, reject) => {
        timer = setTimeout(() => reject(new Error('CPU multi-core benchmark timed out')), timeoutMs);
        timer.unref?.();
      })
    ]);
    if (Number.isFinite(measured) && measured > 0) {
      return measured;
    }
  } catch {
    // Fall back to single-thread Float32 GEMM below if worker_threads fails.
  } finally {
    if (timer !== undefined) {
      clearTimeout(timer);
    }
    await Promise.allSettled(workers.map((w) => w.terminate()));
  }

  return opts.benchmarkMs !== undefined
    ? benchmarkCpuGflops(opts.benchmarkMs)
    : benchmarkCpuGflops();
}

/**
 * Probes native Node OS resources plus optional native `webgpu` (Dawn),
 * `onnxruntime-node`, NVIDIA CUDA, Apple Silicon Metal/MPS, and Python ML stacks.
 */
export async function probeNodeCapabilitiesAsync(
  opts: ProbeNodeCapabilitiesOptions = {}
): Promise<ProbedNativeBackends> {
  const runBenchmark = opts.runBenchmark !== false;
  const base = probeNodeCapabilities({
    tags: opts.tags,
    runBenchmark: false
  });

  const loadWebGpu = opts.loadWebGpu ?? tryLoadNodeWebGpu;
  const loadOnnxRuntime = opts.loadOnnxRuntime ?? tryLoadOnnxRuntimeNode;
  const hasMockGpuProbes =
    opts.probeNvidiaGpu !== undefined ||
    opts.probeAppleSiliconGpu !== undefined ||
    opts.benchmarkNativeGpu !== undefined;
  const gpuCachePath =
    opts.gpuBenchmarkCachePath !== undefined
      ? opts.gpuBenchmarkCachePath
      : hasMockGpuProbes
        ? null
        : path.join(os.tmpdir(), 'tabgrid-gpu-bench-cache.json');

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

  const nativeGpuBackends: NativeGpuBackend[] = [];
  const addNativeGpuBackend = (backend: NativeGpuBackend): void => {
    if (!nativeGpuBackends.includes(backend)) {
      nativeGpuBackends.push(backend);
    }
  };
  const mlFrameworks: MlFramework[] = [];
  const addMlFramework = (fw: MlFramework): void => {
    if (!mlFrameworks.includes(fw)) {
      mlFrameworks.push(fw);
    }
  };
  let unifiedMemoryMb: number | undefined;
  let tags = base.tags;

  const cpuBenchPromise = runBenchmark
    ? (opts.benchmarkCpuMultiCore ?? benchmarkNodeMultiCoreCpuGflops)({
        benchmarkMs: opts.benchmarkMs
      }).catch(() =>
        opts.benchmarkMs !== undefined
          ? benchmarkCpuGflops(opts.benchmarkMs)
          : benchmarkCpuGflops()
      )
    : Promise.resolve(0);

  const [cpuGflops, nvidiaResult, appleResult, pythonEnvResult] = await Promise.all([
    cpuBenchPromise,
    (opts.probeNvidiaGpu ?? probeNvidiaGpu)().then(
      (value) => ({ status: 'fulfilled' as const, value }),
      (reason) => ({ status: 'rejected' as const, reason })
    ),
    (opts.probeAppleSiliconGpu ?? probeAppleSiliconGpu)().then(
      (value) => ({ status: 'fulfilled' as const, value }),
      (reason) => ({ status: 'rejected' as const, reason })
    ),
    (opts.probePythonMlStack
      ? opts.probePythonMlStack().then((stack) =>
          stack
            ? {
                frameworks: stack.frameworks,
                hasMlx: stack.hasMlx,
                capability: undefined as DeviceCapabilities['python'] | undefined
              }
            : null
        )
      : (opts.detectPythonMlEnvironment ?? detectPythonMlEnvironment)().then((env) =>
          env
            ? {
                frameworks: env.frameworks,
                hasMlx: env.hasMlx,
                capability: env.capability
              }
            : null
        )
    ).then(
      (value) => ({ status: 'fulfilled' as const, value }),
      (reason) => ({ status: 'rejected' as const, reason })
    )
  ]);

  let nvidiaInfo: NvidiaGpuInfo | null = null;
  if (nvidiaResult.status === 'fulfilled' && nvidiaResult.value) {
    nvidiaInfo = nvidiaResult.value;
    gpuVendor = gpuVendor || 'nvidia';
    gpuRenderer = gpuRenderer || nvidiaInfo.name;
    addNativeGpuBackend('cuda');
    const vramGb = Math.max(1, Math.round(nvidiaInfo.vramMb / 1024));
    tags = normalizeTags([...tags, 'nvidia', 'cuda', `vram-${vramGb}gb`]);
  }

  let appleInfo: AppleSiliconGpuInfo | null = null;
  if (appleResult.status === 'fulfilled' && appleResult.value) {
    appleInfo = appleResult.value;
    gpuVendor = gpuVendor || 'apple';
    gpuRenderer = gpuRenderer || appleInfo.name;
    if (appleInfo.unifiedMemoryMb > 0) {
      unifiedMemoryMb = appleInfo.unifiedMemoryMb;
    }
    addNativeGpuBackend('metal');
    addNativeGpuBackend('mps');
    tags = normalizeTags([...tags, 'apple-silicon', 'metal', 'mps']);
  }

  let pythonCapability: DeviceCapabilities['python'] | undefined;
  if (pythonEnvResult.status === 'fulfilled' && pythonEnvResult.value) {
    const pyMl = pythonEnvResult.value;
    for (const fw of pyMl.frameworks) {
      addMlFramework(fw);
    }
    if (pyMl.hasMlx || pyMl.frameworks.includes('mlx')) {
      addMlFramework('mlx');
      addNativeGpuBackend('mlx');
      tags = normalizeTags([...tags, 'mlx']);
    }
    if (pyMl.capability) {
      pythonCapability = pyMl.capability;
    }
  }

  if (ort !== null) {
    addMlFramework('onnxruntime');
  }

  if (runBenchmark && (nvidiaInfo || appleInfo)) {
    const cacheBackend = nvidiaInfo
      ? 'cuda'
      : mlFrameworks.includes('mlx')
        ? 'mlx'
        : 'mps';
    const cacheKey = `${gpuVendor.toLowerCase()}|${gpuRenderer.toLowerCase()}|${nvidiaInfo?.driverVersion ?? ''}|${cacheBackend}`;

    if (gpuGflops > 0) {
      writeGpuBenchmarkCache(gpuCachePath, cacheKey, gpuGflops);
    } else {
      const benchNativeGpu = opts.benchmarkNativeGpu ?? runPythonGpuGemmBenchmark;
      let measured = 0;

      if (nvidiaInfo && isCudaBenchmarkSafe(nvidiaInfo) && mlFrameworks.includes('pytorch-cuda')) {
        try {
          measured = await benchNativeGpu('cuda');
        } catch {
          measured = 0;
        }
      } else if (appleInfo) {
        const appleBackend = mlFrameworks.includes('mlx')
          ? 'mlx'
          : mlFrameworks.includes('pytorch-mps')
            ? 'mps'
            : null;
        if (appleBackend && os.freemem() >= 512 * 1024 * 1024) {
          try {
            measured = await benchNativeGpu(appleBackend);
          } catch {
            measured = 0;
          }
        }
      }

      if (measured > 0) {
        gpuGflops = round2Gflops(measured);
        writeGpuBenchmarkCache(gpuCachePath, cacheKey, gpuGflops);
      } else {
        gpuGflops = readGpuBenchmarkCache(gpuCachePath, cacheKey);
        if (gpuGflops <= 0) {
          gpuGflops = estimateNativeGpuGflops(gpuRenderer, gpuVendor);
        }
      }
    }
  }

  const commandExec = opts.allowTrustedCommands === true;
  if (commandExec) {
    tags = normalizeTags([...tags, 'trusted-cmd']);
  }

  return {
    gpu,
    ort,
    ortProviders,
    capabilities: {
      ...base,
      cpuGflops,
      webgpu,
      shaderF16,
      maxBufferSize,
      gpuVendor,
      gpuRenderer,
      gpuGflops,
      npu,
      npuBackend,
      ...(nativeGpuBackends.length > 0 ? { nativeGpuBackends } : {}),
      ...(mlFrameworks.length > 0 ? { mlFrameworks } : {}),
      ...(unifiedMemoryMb !== undefined && unifiedMemoryMb > 0 ? { unifiedMemoryMb } : {}),
      ...(pythonCapability !== undefined ? { python: pythonCapability } : {}),
      commandExec,
      tags
    }
  };
}

let cachedCliWorkerVersion: string | null = null;

/**
 * Computes and caches the CLI worker version hash from the running entry file
 * (`fileURLToPath(import.meta.url)` or `process.argv[1]`), formatted as `cli-<8hex>`.
 * Falls back to `cli-0.1.0` if no entry file is readable.
 */
export function detectCliWorkerVersion(): string {
  if (cachedCliWorkerVersion !== null) {
    return cachedCliWorkerVersion;
  }
  const candidates: string[] = [];
  try {
    if (typeof import.meta?.url === 'string' && import.meta.url.startsWith('file:')) {
      candidates.push(fileURLToPath(import.meta.url));
    }
  } catch {
    // Ignore invalid import.meta.url.
  }
  if (typeof process.argv[1] === 'string' && process.argv[1].trim().length > 0) {
    candidates.push(process.argv[1]);
  }
  for (const candidate of candidates) {
    try {
      const content = fs.readFileSync(candidate);
      const hash = createHash('sha256').update(content).digest('hex').slice(0, 8);
      cachedCliWorkerVersion = `cli-${hash}`;
      return cachedCliWorkerVersion;
    } catch {
      // Try next candidate path.
    }
  }
  cachedCliWorkerVersion = 'cli-0.1.0';
  return cachedCliWorkerVersion;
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
    workerVersion: detectCliWorkerVersion(),
    tags
  };
}

export interface ResolvePersistentWorkerIdOptions {
  explicitWorkerId?: string;
  workerName?: string;
  ephemeralId?: boolean;
  workerIdDir?: string;
  env?: NodeJS.ProcessEnv;
  argv?: readonly string[];
}

/**
 * Sanitizes a worker name into a safe filename component for `~/.tabgrid/worker-id-<safeName>.json`.
 */
export function sanitizeWorkerIdFileName(name: string): string {
  const cleaned = name
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 64);
  return cleaned.length > 0 ? cleaned : 'default';
}

/**
 * Resolves a persistent per-machine/per-name workerId stored in `~/.tabgrid/worker-id-<safeName>.json`
 * so CLI worker restarts reuse their identity instead of creating ghost UUIDs.
 * Returns `explicitWorkerId` when supplied, or `undefined` when `--ephemeral-id` / `ephemeralId` is active.
 */
export function resolvePersistentWorkerId(
  opts: ResolvePersistentWorkerIdOptions = {}
): string | undefined {
  const explicit = opts.explicitWorkerId?.trim();
  if (explicit) {
    return explicit;
  }

  const env = opts.env ?? process.env;
  const argv = opts.argv ?? process.argv;
  const envEphemeral = env.TABGRID_EPHEMERAL_ID?.trim().toLowerCase();
  if (
    opts.ephemeralId === true ||
    envEphemeral === '1' ||
    envEphemeral === 'true' ||
    argv.includes('--ephemeral-id')
  ) {
    return undefined;
  }

  const rawName = opts.workerName?.trim() || os.hostname();
  const safeName = sanitizeWorkerIdFileName(rawName);
  const dir = opts.workerIdDir ?? path.join(os.homedir(), '.tabgrid');
  const filePath = path.join(dir, `worker-id-${safeName}.json`);

  const readExisting = (): string | undefined => {
    try {
      const raw = fs.readFileSync(filePath, 'utf8');
      const parsed = JSON.parse(raw) as { workerId?: unknown };
      if (typeof parsed?.workerId === 'string' && parsed.workerId.trim().length > 0) {
        return parsed.workerId.trim();
      }
    } catch {
      // Missing or unreadable worker-id file: generate and persist a fresh stable UUID.
    }
    return undefined;
  };

  const existingId = readExisting();
  if (existingId) {
    return existingId;
  }

  const newId = randomUUID();
  const tmpPath = `${filePath}.${process.pid}.${randomUUID()}.tmp`;
  try {
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(
      tmpPath,
      JSON.stringify({ workerId: newId, workerName: rawName, createdAt: Date.now() }, null, 2) + '\n',
      { encoding: 'utf8', mode: 0o600, flag: 'wx' }
    );
    try {
      fs.linkSync(tmpPath, filePath);
      try {
        fs.unlinkSync(tmpPath);
      } catch {
        // Ignore tmp cleanup error.
      }
    } catch (linkErr) {
      const code = (linkErr as NodeJS.ErrnoException)?.code;
      if (code === 'EEXIST') {
        try {
          fs.unlinkSync(tmpPath);
        } catch {
          // Ignore tmp cleanup error.
        }
        const concurrentId = readExisting();
        if (concurrentId) {
          return concurrentId;
        }
        throw linkErr;
      }
      if (code === 'EPERM' || code === 'ENOSYS' || code === 'ENOTSUP') {
        fs.renameSync(tmpPath, filePath);
      } else {
        throw linkErr;
      }
    }
  } catch {
    try {
      fs.unlinkSync(tmpPath);
    } catch {
      // Ignore tmp cleanup error.
    }
    const concurrentId = readExisting();
    if (concurrentId) {
      return concurrentId;
    }
  }
  return newId;
}

/**
 * Runs a headless terminal resource-provider worker that subscribes to a TabGrid
 * coordinator, executes tasks using `@tabgrid/engine`, streams human-readable or
 * NDJSON logs, and drains gracefully on SIGINT, SIGTERM, or `opts.signal`.
 */
export async function runTerminalWorker(opts: TerminalWorkerOptions): Promise<number> {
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
  const cfAccess = resolveCloudflareAccessCredentials(
    opts.cfAccessClientId,
    opts.cfAccessClientSecret
  );
  const allowRemoteJsModules = opts.allowRemoteJsModules === true;
  const envAllowTrusted = process.env.TABGRID_ALLOW_TRUSTED_COMMANDS?.trim().toLowerCase();
  const allowTrustedCommands =
    opts.allowTrustedCommands !== undefined
      ? opts.allowTrustedCommands === true
      : envAllowTrusted === '1' || envAllowTrusted === 'true';
  const workerName = opts.name?.trim() || os.hostname();
  const concurrency = Math.max(1, Math.floor(opts.concurrency ?? 1));
  const explicitGpuConcurrency =
    opts.gpuConcurrency !== undefined && Number.isFinite(opts.gpuConcurrency)
      ? Math.max(0, Math.floor(opts.gpuConcurrency))
      : undefined;

  if (opts.signal?.aborted) {
    return 0;
  }

  const resolvedWorkerId = resolvePersistentWorkerId({
    explicitWorkerId: opts.workerId,
    workerName,
    ephemeralId: opts.ephemeralId,
    workerIdDir: opts.workerIdDir
  });

  let coordinatorOrigin: string | null = null;
  try {
    coordinatorOrigin = new URL(normalizedUrl).origin;
  } catch {
    coordinatorOrigin = null;
  }

  const hasCoordinatorAuth = Boolean(
    authToken || cfAccess.clientId || cfAccess.clientSecret
  );
  const sameOriginAuthFetch: typeof fetch | undefined =
    hasCoordinatorAuth && typeof globalThis.fetch === 'function'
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
          if (authToken && !headers.has('authorization')) {
            headers.set('Authorization', `Bearer ${authToken}`);
          }
          if (cfAccess.clientId && !headers.has('cf-access-client-id')) {
            headers.set('CF-Access-Client-Id', cfAccess.clientId);
          }
          if (cfAccess.clientSecret && !headers.has('cf-access-client-secret')) {
            headers.set('CF-Access-Client-Secret', cfAccess.clientSecret);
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
  const diskAssetCache = new AssetDiskCache({
    cacheDir: opts.assetCacheDir,
    maxBytes: opts.assetCacheMaxBytes,
    baseUrl: normalizedUrl,
    ...(sameOriginAuthFetch ? { fetchImpl: sameOriginAuthFetch } : {})
  });
  const cacheOptions: OpfsAssetCacheOptions = {
    baseUrl: normalizedUrl,
    ...(sameOriginAuthFetch ? { fetchImpl: sameOriginAuthFetch } : {})
  };
  const cache = new OpfsAssetCache(cacheOptions);
  const origOpfsListCachedAssetHashes = cache.listCachedAssetHashes.bind(cache);
  cache.listCachedAssetHashes = (maxCount = MAX_DISK_CACHE_AFFINITY_HASHES): string[] =>
    mergeCachedAssetHashes(
      diskAssetCache.listCachedAssetHashes(maxCount),
      origOpfsListCachedAssetHashes(maxCount),
      maxCount
    );
  const batteryReader = opts.readBattery ?? readHostBattery;
  const gpuCacheState = createPeriodicGpuTelemetryCache();
  const gpuTelemetryReader =
    opts.samplePeriodicGpuTelemetry ??
    (() =>
      samplePeriodicGpuTelemetry({
        capabilities: node.getCapabilities(),
        cacheState: gpuCacheState
      }));
  const origRegister = client.register.bind(client);
  let lastAckedAssetHashesKey: string | null = null;
  const computeHashesKey = (hashes: readonly string[] | undefined): string =>
    hashes && hashes.length > 0 ? hashes.join(',') : '';

  client.register = async (payload) => {
    const res = await origRegister(payload);
    lastAckedAssetHashesKey = computeHashesKey(
      payload.capabilities?.cachedAssetHashes
    );
    return res;
  };

  const origHeartbeat = client.heartbeat.bind(client);
  client.heartbeat = async (workerId, body = {}) => {
    const bodyWithAffinity = body as typeof body & { cachedAssetHashes?: string[] };
    const cachedHashes = cache.listCachedAssetHashes(MAX_DISK_CACHE_AFFINITY_HASHES);
    const nextHashesKey = computeHashesKey(cachedHashes);
    let nextBody: typeof body & { cachedAssetHashes?: string[] } = {
      ...bodyWithAffinity
    };
    if (nextBody.capabilities?.cachedAssetHashes !== undefined) {
      const { cachedAssetHashes: _ignored, ...restCaps } = nextBody.capabilities;
      nextBody.capabilities = restCaps;
    }
    delete nextBody.cachedAssetHashes;

    const hasChanged = nextHashesKey !== lastAckedAssetHashesKey;
    if (hasChanged) {
      if (cachedHashes.length > 0) {
        nextBody.cachedAssetHashes = cachedHashes;
      } else if (lastAckedAssetHashesKey !== null && lastAckedAssetHashesKey !== '') {
        nextBody.cachedAssetHashes = [];
      }
    }

    if (nextBody.telemetry) {
      const [battery, gpu] = await Promise.all([
        nextBody.telemetry.batteryLevel === undefined
          ? batteryReader().catch(() => undefined)
          : Promise.resolve(undefined),
        nextBody.telemetry.gpu === undefined
          ? gpuTelemetryReader().catch(() => undefined)
          : Promise.resolve(undefined)
      ]);
      if (battery || gpu) {
        const enrichedTelemetry: RunnerPerformanceTelemetry = {
          ...nextBody.telemetry,
          ...(battery && nextBody.telemetry.batteryLevel === undefined
            ? { batteryLevel: battery.batteryLevel }
            : {}),
          ...(battery &&
          nextBody.telemetry.batteryCharging === undefined &&
          battery.batteryCharging !== undefined
            ? { batteryCharging: battery.batteryCharging }
            : {}),
          ...(gpu && nextBody.telemetry.gpu === undefined ? { gpu } : {})
        };
        const res = await origHeartbeat(workerId, {
          ...nextBody,
          telemetry: enrichedTelemetry
        });
        lastAckedAssetHashesKey = nextHashesKey;
        return res;
      }
    }
    const res = await origHeartbeat(workerId, nextBody);
    lastAckedAssetHashesKey = nextHashesKey;
    return res;
  };
  const registry = createDefaultRegistry({ baseUrl: normalizedUrl });
  registry.register(
    new CommandExecutor({
      enabled: allowTrustedCommands,
      coordinatorUrl: normalizedUrl,
      assetCache: diskAssetCache,
      ...(opts.allowedCommandPrefixes !== undefined
        ? { allowedCommandPrefixes: opts.allowedCommandPrefixes }
        : {})
    })
  );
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
  let sseLoopPromise: Promise<void> | null = null;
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
    void reportCliDiagnostic(
      normalizedUrl,
      report,
      globalThis.fetch,
      authToken,
      cfAccess
    ).then((ok) => {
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
      void reportCliDiagnostic(
        normalizedUrl,
        report,
        globalThis.fetch,
        authToken,
        cfAccess
      );
    }
  };

  const probeNvidiaFn = opts.probeNvidiaGpu ?? probeNvidiaGpu;
  const probeAppleFn = opts.probeAppleSiliconGpu ?? probeAppleSiliconGpu;
  const probeMacPressureFn = opts.probeMacOsMemoryPressure ?? probeMacOsMemoryPressure;
  const probeChildFn = opts.probeChildProcessVitals ?? probeChildProcessVitals;

  const sampleLiveVitals = async (
    ctx: LiveVitalsSampleContext
  ): Promise<LiveWorkerVitals> => {
    const caps = node.getCapabilities();
    const vitals: LiveWorkerVitals = { ...ctx.baseTelemetry };
    try {
      const mem = process.memoryUsage();
      if (Number.isFinite(mem.rss) && mem.rss >= 0) {
        vitals.rssMb = Math.round((mem.rss / (1024 * 1024)) * 10) / 10;
      }
    } catch {
      // Ignore memoryUsage errors.
    }

    const battery = await batteryReader().catch(() => undefined);
    if (battery) {
      if (vitals.batteryLevel === undefined) {
        vitals.batteryLevel = battery.batteryLevel;
      }
      if (vitals.batteryCharging === undefined && battery.batteryCharging !== undefined) {
        vitals.batteryCharging = battery.batteryCharging;
      }
    }

    const backends = new Set(
      (caps?.nativeGpuBackends ?? []).map((b) => String(b).toLowerCase())
    );
    const hasCuda =
      backends.has('cuda') ||
      caps?.gpuVendor?.toLowerCase() === 'nvidia' ||
      /nvidia|geforce|rtx|gtx/i.test(caps?.gpuRenderer ?? '');
    const hasApple =
      backends.has('mps') ||
      backends.has('metal') ||
      backends.has('mlx') ||
      caps?.gpuVendor?.toLowerCase() === 'apple' ||
      /\bapple\s+m\d/i.test(caps?.gpuRenderer ?? '');

    const [nvidiaInfo, appleInfo, macPressure, childVitals] = await Promise.all([
      hasCuda ? probeNvidiaFn().catch(() => null) : Promise.resolve(null),
      hasApple && !caps?.gpuRenderer
        ? probeAppleFn().catch(() => null)
        : Promise.resolve(null),
      hasApple ? probeMacPressureFn().catch(() => undefined) : Promise.resolve(undefined),
      ctx.childPid !== undefined
        ? probeChildFn(ctx.childPid, ctx.childCommand).catch(() => undefined)
        : Promise.resolve(undefined)
    ]);

    if (nvidiaInfo) {
      const gpu: LiveGpuVitals = {
        backend: 'cuda',
        name: nvidiaInfo.name,
        vramTotalMb: nvidiaInfo.vramMb
      };
      if (nvidiaInfo.gpuUtilPct !== undefined) {
        gpu.gpuUtilPct = nvidiaInfo.gpuUtilPct;
      }
      if (nvidiaInfo.vramUsedMb !== undefined) {
        gpu.vramUsedMb = nvidiaInfo.vramUsedMb;
      }
      vitals.gpu = gpu;
    } else if (hasApple) {
      const unifiedMemoryMb =
        caps?.unifiedMemoryMb ?? appleInfo?.unifiedMemoryMb;
      const gpu: LiveGpuVitals = {
        backend: backends.has('mps') ? 'mps' : 'metal',
        name: caps?.gpuRenderer || appleInfo?.name || 'Apple Silicon GPU'
      };
      if (unifiedMemoryMb !== undefined && unifiedMemoryMb > 0) {
        gpu.unifiedMemoryMb = unifiedMemoryMb;
      }
      if (macPressure) {
        gpu.memoryPressure = macPressure;
      }
      vitals.gpu = gpu;
    }

    if (childVitals) {
      vitals.childProcess = childVitals;
    }

    return vitals;
  };

  const volunteerOpts: VolunteerNodeOptions & { authToken?: string } = {
    client,
    registry,
    cache,
    workerId: resolvedWorkerId,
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
    sampleLiveVitals,
    ...(authToken ? { authToken } : {}),
    probeFn: async (probeOpts) => {
      const probed = await probeNodeCapabilitiesAsync({
        tags: opts.tags,
        runBenchmark: probeOpts?.runBenchmark ?? runBenchmark,
        allowTrustedCommands,
        loadWebGpu: opts.loadWebGpu,
        loadOnnxRuntime: opts.loadOnnxRuntime,
        probeNvidiaGpu: opts.probeNvidiaGpu,
        probeAppleSiliconGpu: opts.probeAppleSiliconGpu,
        probePythonMlStack: opts.probePythonMlStack,
        detectPythonMlEnvironment: opts.detectPythonMlEnvironment
      });
      configureNativeBackends(probed);
      const hasGpu =
        probed.capabilities.webgpu ||
        (probed.capabilities.nativeGpuBackends?.length ?? 0) > 0 ||
        probed.capabilities.gpuRenderer.trim().length > 0 ||
        probed.capabilities.tags.some((t) => {
          const lower = t.trim().toLowerCase();
          return (
            lower === 'cuda' ||
            lower === 'nvidia' ||
            lower === 'gpu' ||
            lower === 'metal' ||
            lower === 'mps' ||
            lower === 'mlx'
          );
        });
      if (explicitGpuConcurrency === undefined && hasGpu) {
        node.setGpuConcurrency(1);
      }
      const cachedAssetHashes = cache.listCachedAssetHashes(MAX_DISK_CACHE_AFFINITY_HASHES);
      if (cachedAssetHashes.length > 0) {
        return {
          ...probed.capabilities,
          cachedAssetHashes
        };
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
          authToken,
          cfAccess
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
        authToken,
        cfAccess
      );
      void probeCoordinatorBuildVersion('reconnect');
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

    const hasActiveCommand = snapshot.activeTasks.some((t) => t.executor === 'command');
    const isIdleForDeferred = deferredRequireFullIdle
      ? snapshot.activeTasks.length === 0
      : !hasActiveCommand;
    if (
      deferredRestartReason &&
      isIdleForDeferred &&
      !restartRequested &&
      !draining &&
      (state === 'running' || state === 'paused')
    ) {
      const reason = deferredRestartReason;
      deferredRestartReason = null;
      deferredRequireFullIdle = false;
      restartRequested = true;
      emitActivity({
        id: `reload-${++reloadSeq}`,
        timestamp: Date.now(),
        level: 'info',
        message: `Active task(s) finished – executing deferred restart (${reason})`
      });
      triggerDrain(reason);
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
  const awaitSseSettled = async (): Promise<void> => {
    if (!sseLoopPromise) {
      return;
    }
    const pending = sseLoopPromise;
    await Promise.race([
      pending.catch(() => {}),
      new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, 100);
        timer.unref?.();
      })
    ]);
  };
  let reloadSeq = 0;
  let knownBuildVersion: string | undefined;
  let restartRequested = false;
  let deferredRestartReason: string | null = null;
  let deferredRequireFullIdle = false;

  const hasActiveCommandTask = (): boolean =>
    node.getActiveTasks().some((t) => t.executor === 'command');

  const checkBuildVersionCandidate = (
    rawCandidate: unknown,
    sourceLabel: string
  ): void => {
    let trimmed = '';
    if (typeof rawCandidate === 'string') {
      trimmed = rawCandidate.trim();
    } else if (
      typeof rawCandidate === 'object' &&
      rawCandidate !== null &&
      !Array.isArray(rawCandidate)
    ) {
      const obj = rawCandidate as {
        workerBundleVersion?: unknown;
        buildVersion?: unknown;
      };
      const bundleVer =
        typeof obj.workerBundleVersion === 'string' ? obj.workerBundleVersion.trim() : '';
      const buildVer = typeof obj.buildVersion === 'string' ? obj.buildVersion.trim() : '';
      trimmed = bundleVer || buildVer;
    }
    if (!trimmed) {
      return;
    }
    if (!knownBuildVersion) {
      knownBuildVersion = trimmed;
      return;
    }
    if (trimmed !== knownBuildVersion && !restartRequested) {
      if (hasActiveCommandTask()) {
        if (!deferredRestartReason) {
          deferredRestartReason = 'buildVersion-mismatch';
          emitActivity({
            id: `reload-${++reloadSeq}`,
            timestamp: Date.now(),
            level: 'info',
            message: `Coordinator version mismatch (${knownBuildVersion} -> ${trimmed} via ${sourceLabel}) – deferring restart until active command task(s) finish`
          });
        }
        return;
      }
      restartRequested = true;
      emitActivity({
        id: `reload-${++reloadSeq}`,
        timestamp: Date.now(),
        level: 'info',
        message: `Coordinator buildVersion mismatch (${knownBuildVersion} -> ${trimmed} via ${sourceLabel}) – draining for restart`
      });
      triggerDrain('buildVersion-mismatch');
    }
  };

  const probeCoordinatorBuildVersion = async (sourceLabel: string): Promise<void> => {
    const fetchFn = sameOriginAuthFetch ?? globalThis.fetch;
    if (typeof fetchFn !== 'function' || draining) {
      return;
    }
    try {
      const res = await fetchFn(`${normalizedUrl}/api/version`, {
        signal: AbortSignal.timeout(2_000)
      });
      if (!res.ok) {
        await res.body?.cancel().catch(() => {});
        return;
      }
      const data = (await res.json()) as {
        workerBundleVersion?: unknown;
        buildVersion?: unknown;
      };
      checkBuildVersionCandidate(data, sourceLabel);
    } catch {
      // Ignore transient version check errors.
    }
  };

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
        data?: {
          workerId?: unknown;
          reason?: unknown;
          whenIdle?: unknown;
          mode?: unknown;
          workerBundleVersion?: unknown;
          buildVersion?: unknown;
        };
      };
      const type = typeof ev.type === 'string' ? ev.type : eventName;
      if (type === 'snapshot') {
        checkBuildVersionCandidate(ev.data, 'sse-snapshot');
        return;
      }
      if (
        type === 'worker.telemetry_pull_req' ||
        type === 'task.cancelled' ||
        type === 'job.created' ||
        type === 'task.requeued'
      ) {
        const gridEvent =
          typeof ev.type === 'string'
            ? (parsed as GridEvent)
            : ({ ...ev, type } as GridEvent);
        node.handleExternalEvent(gridEvent);
        return;
      }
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
      if (data?.mode === 'hard') {
        deferredRestartReason = null;
        deferredRequireFullIdle = false;
        restartRequested = true;
        draining = true;
        if (!stopPromise) {
          if (jsonMode) {
            emitJson({
              event: 'draining',
              timestamp: Date.now(),
              reason: 'worker.reload (hard)',
              ...(subscribedWorkerId ? { workerId: subscribedWorkerId } : {})
            });
          } else {
            stdout('Received worker.reload (hard); stopping immediately...');
          }
        }
        const hardStop = node
          .stopNow()
          .catch(() => {})
          .finally(() => {
            abortSse();
            resolveStopped?.();
          });
        if (!stopPromise) {
          stopPromise = hardStop;
        }
      } else if (data?.whenIdle === true && node.getActiveTasks().length > 0) {
        if (!restartRequested && !deferredRestartReason) {
          deferredRestartReason = 'worker.reload';
          deferredRequireFullIdle = true;
        }
      } else if (!restartRequested) {
        deferredRestartReason = null;
        deferredRequireFullIdle = false;
        restartRequested = true;
        triggerDrain('worker.reload');
      }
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

    sseLoopPromise = (async () => {
      const MAX_SSE_BUFFER_BYTES = 256 * 1024;
      while (!controller.signal.aborted) {
        try {
          const sseHeaders: Record<string, string> = { Accept: 'text/event-stream' };
          if (authToken) {
            sseHeaders.Authorization = `Bearer ${authToken}`;
          }
          if (cfAccess.clientId) {
            sseHeaders['CF-Access-Client-Id'] = cfAccess.clientId;
          }
          if (cfAccess.clientSecret) {
            sseHeaders['CF-Access-Client-Secret'] = cfAccess.clientSecret;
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
          const onAbortCancel = (): void => {
            void reader.cancel().catch(() => {});
          };
          controller.signal.addEventListener('abort', onAbortCancel, { once: true });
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

          try {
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
          } finally {
            controller.signal.removeEventListener('abort', onAbortCancel);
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
        abortSse();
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
      void probeCoordinatorBuildVersion('subscribe');
    }

    await stopped;
    unsubscribeState();

    const exitCode = restartRequested ? TABGRID_RESTART_EXIT_CODE : 0;
    if (jsonMode) {
      emitJson({
        event: 'stopped',
        timestamp: Date.now(),
        workerId: worker.id,
        ...(restartRequested ? { restart: true, exitCode } : {})
      });
    } else if (restartRequested) {
      stdout(`Worker ${worker.id} drained cleanly for restart (exitCode=${exitCode}).`);
    } else {
      stdout(`Worker ${worker.id} stopped cleanly.`);
    }
    return exitCode;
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
        authToken,
        cfAccess
      );
    }
    throw err;
  } finally {
    abortSse();
    await awaitSseSettled();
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
