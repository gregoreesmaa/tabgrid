import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { assertProviderNotFrozen, buildFreezeRules } from './freeze.js';
import {
  defaultCommandRunner,
  parseCloudRunnerLine,
  tailText,
  type CloudAvailability,
  type CloudBatchRequest,
  type CloudBatchResult,
  type CloudDeviceCapabilities,
  type CloudProviderAdapter,
  type CloudRunnerEvent,
  type CommandRunnerFn,
  type ProviderFreezeRule
} from './types.js';

const DEFAULT_FALLBACK_COLAB_BIN =
  'C:\\Users\\grego\\projects\\sheet-music-converter\\.venv\\Scripts\\colab.exe';

const REMOTE_RUNNER_PATH = '/content/tabgrid_cloud_runner.py';
const REMOTE_CREDS_PATH = '/tmp/.tg_job_creds.json';

const HIGH_MEM_ERROR_RE = /high.?mem|shape|unavailable|not available/i;
const ACTIVE_ASSIGNMENTS_RE = /active\s+assignments[:\s]+(\d+)/i;
const COMPUTE_UNITS_RE =
  /(?:balance[:\s]+([0-9]+(?:\.[0-9]+)?)|([0-9]+(?:\.[0-9]+)?)\s*(?:CU|compute\s+units?))/i;

interface ColabGpuSpec {
  memoryGb: number;
  vramGb: number;
  cores: number;
  gpuRenderer: string;
  supportsHighMem: boolean;
}

const COLAB_GPU_SPECS: Record<string, ColabGpuSpec> = {
  T4: {
    memoryGb: 12,
    vramGb: 16,
    cores: 2,
    gpuRenderer: 'NVIDIA Tesla T4 (cc 7.5, fp16)',
    supportsHighMem: true
  },
  L4: {
    memoryGb: 53,
    vramGb: 24,
    cores: 12,
    gpuRenderer: 'NVIDIA L4 (cc 8.9, bf16)',
    supportsHighMem: false
  },
  G4: {
    memoryGb: 64,
    vramGb: 48,
    cores: 12,
    gpuRenderer: 'NVIDIA G4 (bf16)',
    supportsHighMem: true
  },
  A100: {
    memoryGb: 83,
    vramGb: 40,
    cores: 12,
    gpuRenderer: 'NVIDIA A100-SXM4 (cc 8.0, bf16)',
    supportsHighMem: true
  },
  H100: {
    memoryGb: 160,
    vramGb: 80,
    cores: 16,
    gpuRenderer: 'NVIDIA H100 (cc 9.0, bf16)',
    supportsHighMem: true
  }
};

export type ColabGpuType = 'T4' | 'L4' | 'G4' | 'H100' | 'A100';

export interface ColabAdapterOptions {
  cliBin?: string;
  gpu?: ColabGpuType | string;
  highMem?: boolean;
  maxSlots?: number;
  freezeRules?: ProviderFreezeRule[];
  freezeEnvRaw?: string;
  disableDefaultColabFreeze?: boolean;
  tags?: string[];
  now?: () => number;
  commandRunner?: CommandRunnerFn;
  pathExistsFn?: (filePath: string) => boolean;
}

function findOnPath(
  executableName: string,
  pathExistsFn: (filePath: string) => boolean
): string | null {
  const pathEnv = process.env.PATH ?? '';
  const dirs = pathEnv.split(path.delimiter).filter((d) => d.length > 0);
  const candidates =
    process.platform === 'win32'
      ? [`${executableName}.exe`, `${executableName}.cmd`, executableName]
      : [executableName];
  for (const dir of dirs) {
    for (const candidate of candidates) {
      const fullPath = path.join(dir, candidate);
      if (pathExistsFn(fullPath)) {
        return fullPath;
      }
    }
  }
  return null;
}

export function resolveColabBinary(
  explicitBin?: string,
  pathExistsFn: (filePath: string) => boolean = fs.existsSync
): string {
  if (explicitBin && explicitBin.trim().length > 0) {
    return explicitBin.trim();
  }
  const envBin = process.env.TABGRID_COLAB_BIN;
  if (envBin && envBin.trim().length > 0) {
    return envBin.trim();
  }
  const onPath = findOnPath('colab', pathExistsFn);
  if (onPath) {
    return onPath;
  }
  if (pathExistsFn(DEFAULT_FALLBACK_COLAB_BIN)) {
    return DEFAULT_FALLBACK_COLAB_BIN;
  }
  return 'colab';
}

function normalizeGpuType(raw?: string): string {
  const upper = (raw ?? 'T4').trim().toUpperCase();
  return upper.length > 0 ? upper : 'T4';
}

function buildUniqueTags(base: string[], extra?: string[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const tag of [...base, ...(extra ?? [])]) {
    const trimmed = tag.trim();
    if (!trimmed) {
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

export class ColabAdapter implements CloudProviderAdapter {
  readonly provider = 'colab' as const;

  private readonly cliBin: string;
  private readonly gpu: string;
  private readonly highMem: boolean;
  private readonly maxSlots: number;
  private readonly freezeRules: ProviderFreezeRule[];
  private readonly extraTags?: string[];
  private readonly now: () => number;
  private readonly runCommand: CommandRunnerFn;

  constructor(options: ColabAdapterOptions = {}) {
    this.cliBin = resolveColabBinary(options.cliBin, options.pathExistsFn);
    this.gpu = normalizeGpuType(options.gpu);
    this.highMem = options.highMem === true;
    this.maxSlots = Math.max(1, options.maxSlots ?? 1);
    this.freezeRules = buildFreezeRules(
      options.freezeRules ?? [],
      options.freezeEnvRaw ?? process.env.TABGRID_CLOUD_FREEZE,
      options.disableDefaultColabFreeze === true
    );
    this.extraTags = options.tags;
    this.now = options.now ?? (() => Date.now());
    this.runCommand = options.commandRunner ?? defaultCommandRunner;
  }

  getCapabilities(): CloudDeviceCapabilities {
    const spec = COLAB_GPU_SPECS[this.gpu] ?? {
      memoryGb: 16,
      vramGb: 16,
      cores: 4,
      gpuRenderer: `NVIDIA ${this.gpu}`,
      supportsHighMem: true
    };
    const isT4 = this.gpu === 'T4';
    const baseTags = [
      'cloud',
      'cloud-gpu',
      'cloud-bridge',
      'colab',
      `colab-${this.gpu.toLowerCase()}`
    ];
    if (isT4) {
      baseTags.push('fp16-only');
    }

    return {
      webgpu: false,
      shaderF16: false,
      maxBufferSize: 0,
      wasmSimd: true,
      cores: spec.cores,
      memoryGb: this.highMem && spec.supportsHighMem ? spec.memoryGb * 2 : spec.memoryGb,
      opfs: false,
      wakeLock: false,
      platform: 'linux',
      gpuVendor: 'NVIDIA',
      gpuRenderer: spec.gpuRenderer,
      diskAvailableBytes: 80 * 1024 ** 3,
      nativeGpuBackends: ['cuda'],
      commandExec: true,
      cloudBridge: true,
      cloudProvider: 'colab',
      bf16: !isT4,
      tags: buildUniqueTags(baseTags, this.extraTags)
    };
  }

  async checkAvailability(): Promise<CloudAvailability> {
    try {
      assertProviderNotFrozen(this.provider, this.freezeRules, this.now());
    } catch (err) {
      return {
        available: false,
        reason: 'frozen',
        detail: err instanceof Error ? err.message : String(err)
      };
    }

    try {
      const res = await this.runCommand(this.cliBin, ['usage']);
      if (res.exitCode !== 0) {
        return {
          available: false,
          reason: 'cli_error',
          detail: tailText(`${res.stdout}\n${res.stderr}`.trim(), 512)
        };
      }
      const combined = `${res.stdout}\n${res.stderr}`;
      const activeMatch = ACTIVE_ASSIGNMENTS_RE.exec(combined);
      const activeAssignments = activeMatch
        ? Number.parseInt(activeMatch[1]!, 10)
        : 0;
      const cuMatch = COMPUTE_UNITS_RE.exec(combined);
      const cuRaw = cuMatch?.[1] ?? cuMatch?.[2];
      const computeUnits =
        cuRaw !== undefined ? Number.parseFloat(cuRaw) : undefined;

      if (activeAssignments >= this.maxSlots) {
        return {
          available: false,
          reason: 'slot_cap',
          detail: `Active assignments (${activeAssignments}) reached maxSlots (${this.maxSlots})`,
          activeAssignments,
          maxSlots: this.maxSlots,
          ...(computeUnits !== undefined && Number.isFinite(computeUnits)
            ? { computeUnits }
            : {})
        };
      }

      return {
        available: true,
        activeAssignments,
        maxSlots: this.maxSlots,
        ...(computeUnits !== undefined && Number.isFinite(computeUnits)
          ? { computeUnits }
          : {})
      };
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | undefined)?.code;
      return {
        available: false,
        reason: code === 'ENOENT' ? 'missing_cli' : 'cli_error',
        detail: err instanceof Error ? err.message : String(err)
      };
    }
  }

  async executeBatch(request: CloudBatchRequest): Promise<CloudBatchResult> {
    // Defense-in-depth: re-verify freeze guardrail before any CLI call or temp file creation.
    assertProviderNotFrozen(this.provider, this.freezeRules, this.now());

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tabgrid-colab-'));
    const localCredsPath = path.join(tmpDir, 'tg_job_creds.json');
    fs.writeFileSync(localCredsPath, JSON.stringify(request.creds), {
      encoding: 'utf8',
      mode: 0o600
    });

    const events: CloudRunnerEvent[] = [];
    const doneTaskIds: string[] = [];
    const failedTaskIds: string[] = [];
    let exitRc: number | null = null;
    let processExitCode: number | null = null;
    let stdoutTail = '';
    let stderrTail = '';
    let vmStarted = false;
    let cleanupOk = true;
    let cleanupError: string | undefined;
    let primaryError: unknown;

    const handleLine = (line: string, stream: 'stdout' | 'stderr') => {
      request.onLog?.(line, stream);
      if (stream === 'stdout') {
        const ev = parseCloudRunnerLine(line);
        if (ev) {
          events.push(ev);
          if (ev.type === 'exit') {
            exitRc = ev.exitRc;
          } else if (ev.type === 'task_done' && ev.taskId) {
            doneTaskIds.push(ev.taskId);
          } else if (ev.type === 'task_fail' && ev.taskId) {
            failedTaskIds.push(ev.taskId);
          }
          request.onEvent?.(ev);
        }
      }
    };

    try {
      const useHighMem = this.highMem && this.gpu !== 'L4';
      const buildNewArgs = (withHighMem: boolean): string[] => {
        const args = ['new', '-s', request.slug, '--gpu', this.gpu];
        if (withHighMem) {
          args.push('--high-mem');
        }
        return args;
      };

      let newRes = await this.runCommand(this.cliBin, buildNewArgs(useHighMem), {
        signal: request.signal
      });
      if (
        newRes.exitCode !== 0 &&
        useHighMem &&
        HIGH_MEM_ERROR_RE.test(`${newRes.stdout}\n${newRes.stderr}`)
      ) {
        newRes = await this.runCommand(this.cliBin, buildNewArgs(false), {
          signal: request.signal
        });
      }

      if (newRes.exitCode !== 0) {
        throw new Error(
          `colab new failed (exit ${newRes.exitCode}): ${tailText(
            `${newRes.stdout}\n${newRes.stderr}`.trim(),
            1024
          )}`
        );
      }
      vmStarted = true;

      const upRunner = await this.runCommand(
        this.cliBin,
        ['upload', '-s', request.slug, request.runnerPath, REMOTE_RUNNER_PATH],
        { signal: request.signal }
      );
      if (upRunner.exitCode !== 0) {
        throw new Error(
          `colab upload runner failed (exit ${upRunner.exitCode}): ${tailText(
            `${upRunner.stdout}\n${upRunner.stderr}`.trim(),
            1024
          )}`
        );
      }

      const upCreds = await this.runCommand(
        this.cliBin,
        ['upload', '-s', request.slug, localCredsPath, REMOTE_CREDS_PATH],
        { signal: request.signal }
      );
      if (upCreds.exitCode !== 0) {
        throw new Error(
          `colab upload creds failed (exit ${upCreds.exitCode}): ${tailText(
            `${upCreds.stdout}\n${upCreds.stderr}`.trim(),
            1024
          )}`
        );
      }

      const execRes = await this.runCommand(
        this.cliBin,
        ['exec', '-s', request.slug, '--timeout', '0', '-f', REMOTE_RUNNER_PATH],
        {
          signal: request.signal,
          onStdoutLine: (line) => handleLine(line, 'stdout'),
          onStderrLine: (line) => handleLine(line, 'stderr')
        }
      );

      processExitCode = execRes.exitCode;
      stdoutTail = tailText(execRes.stdout);
      stderrTail = tailText(execRes.stderr);

      if (execRes.exitCode !== 0) {
        throw new Error(
          `colab exec failed (exit ${execRes.exitCode}): ${tailText(
            `${execRes.stdout}\n${execRes.stderr}`.trim(),
            1024
          )}`
        );
      }
      if (exitRc === null) {
        throw new Error(
          'colab exec exited 0 without emitting [tabgrid-cloud-runner] EXIT_RC=0'
        );
      }
      if (exitRc !== 0) {
        throw new Error(
          `colab runner exited with non-zero EXIT_RC=${exitRc}`
        );
      }
    } catch (err) {
      primaryError = err;
    } finally {
      if (vmStarted) {
        const stopOk = await this.stopSessionWithRetry(request.slug);
        cleanupOk = stopOk.ok;
        cleanupError = stopOk.error;
      }
      try {
        fs.rmSync(tmpDir, { recursive: true, force: true });
      } catch {
        // Best-effort temp cleanup.
      }
    }

    if (primaryError !== undefined) {
      throw primaryError;
    }

    return {
      provider: this.provider,
      slug: request.slug,
      exitRc,
      processExitCode,
      events,
      doneTaskIds,
      failedTaskIds,
      stdoutTail,
      stderrTail,
      cleanupOk,
      ...(cleanupError !== undefined ? { cleanupError } : {})
    };
  }

  private async stopSessionWithRetry(
    slug: string
  ): Promise<{ ok: boolean; error?: string }> {
    let lastErr = '';
    for (let attempt = 1; attempt <= 2; attempt++) {
      try {
        const res = await this.runCommand(this.cliBin, ['stop', '-s', slug]);
        if (res.exitCode === 0) {
          return { ok: true };
        }
        lastErr = `colab stop attempt ${attempt} exited ${res.exitCode}: ${tailText(
          `${res.stdout}\n${res.stderr}`.trim(),
          512
        )}`;
      } catch (err) {
        lastErr = `colab stop attempt ${attempt} threw: ${
          err instanceof Error ? err.message : String(err)
        }`;
      }
    }
    return { ok: false, error: lastErr };
  }
}
