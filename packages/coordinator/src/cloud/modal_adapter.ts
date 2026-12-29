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

const DEFAULT_FALLBACK_MODAL_BIN =
  'C:\\Users\\grego\\projects\\sheet-music-converter\\.venv\\Scripts\\modal.exe';

interface ModalGpuSpec {
  memoryGb: number;
  cores: number;
  gpuRenderer: string;
}

const MODAL_GPU_SPECS: Record<string, ModalGpuSpec> = {
  T4: {
    memoryGb: 16,
    cores: 4,
    gpuRenderer: 'NVIDIA Tesla T4 (cc 7.5, fp16)'
  },
  L4: {
    memoryGb: 24,
    cores: 8,
    gpuRenderer: 'NVIDIA L4 (cc 8.9, bf16)'
  },
  A10G: {
    memoryGb: 24,
    cores: 8,
    gpuRenderer: 'NVIDIA A10G (cc 8.6, bf16)'
  },
  A100: {
    memoryGb: 40,
    cores: 12,
    gpuRenderer: 'NVIDIA A100 (cc 8.0, bf16)'
  },
  H100: {
    memoryGb: 80,
    cores: 16,
    gpuRenderer: 'NVIDIA H100 (cc 9.0, bf16)'
  }
};

export type ModalGpuType = 'T4' | 'L4' | 'A10G' | 'A100' | 'H100';

export interface ModalAdapterOptions {
  cliBin?: string;
  gpu?: ModalGpuType | string;
  timeoutSec?: number;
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

export function resolveModalBinary(
  explicitBin?: string,
  pathExistsFn: (filePath: string) => boolean = fs.existsSync
): string {
  if (explicitBin && explicitBin.trim().length > 0) {
    return explicitBin.trim();
  }
  const envBin = process.env.TABGRID_MODAL_BIN;
  if (envBin && envBin.trim().length > 0) {
    return envBin.trim();
  }
  const onPath = findOnPath('modal', pathExistsFn);
  if (onPath) {
    return onPath;
  }
  if (pathExistsFn(DEFAULT_FALLBACK_MODAL_BIN)) {
    return DEFAULT_FALLBACK_MODAL_BIN;
  }
  return 'modal';
}

function normalizeGpuType(raw?: string): string {
  const upper = (raw ?? 'L4').trim().toUpperCase();
  return upper.length > 0 ? upper : 'L4';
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

export function buildModalScript(options: {
  slug: string;
  gpu: string;
  timeoutSec: number;
  runnerSource: string;
  credsJson: string;
}): string {
  const runnerB64 = Buffer.from(options.runnerSource, 'utf8').toString('base64');
  const credsB64 = Buffer.from(options.credsJson, 'utf8').toString('base64');
  const safeAppName = options.slug.replace(/[^a-zA-Z0-9_-]/g, '-');

  return [
    'import base64',
    'import os',
    'import types',
    'import modal',
    '',
    `app = modal.App("tabgrid-cloud-${safeAppName}")`,
    `RUNNER_B64 = "${runnerB64}"`,
    `CREDS_B64 = "${credsB64}"`,
    'CREDS_PATH = "/tmp/.tg_job_creds.json"',
    '',
    `@app.function(gpu="${options.gpu}", timeout=${options.timeoutSec})`,
    'def run_batch() -> int:',
    '    fd = os.open(CREDS_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)',
    '    try:',
    '        with os.fdopen(fd, "wb") as fh:',
    '            fh.write(base64.b64decode(CREDS_B64))',
    '    except Exception:',
    '        try:',
    '            os.unlink(CREDS_PATH)',
    '        except OSError:',
    '            pass',
    '        raise',
    '    runner_src = base64.b64decode(RUNNER_B64).decode("utf-8")',
    '    mod = types.ModuleType("tabgrid_cloud_runner")',
    '    mod.__file__ = "tabgrid_cloud_runner.py"',
    '    exec(compile(runner_src, mod.__file__, "exec"), mod.__dict__)',
    '    rc = 1',
    '    try:',
    '        res = mod.main(["--creds", CREDS_PATH])',
    '        rc = 0 if res is None else int(res)',
    '    finally:',
    '        try:',
    '            os.unlink(CREDS_PATH)',
    '        except OSError:',
    '            pass',
    '    print(f"[tabgrid-cloud-runner] EXIT_RC={rc}", flush=True)',
    '    return rc',
    '',
    '@app.local_entrypoint()',
    'def main():',
    '    rc = run_batch.remote()',
    '    if rc != 0:',
    '        raise SystemExit(rc)',
    ''
  ].join('\n');
}

export class ModalAdapter implements CloudProviderAdapter {
  readonly provider = 'modal' as const;

  private readonly cliBin: string;
  private readonly gpu: string;
  private readonly timeoutSec: number;
  private readonly freezeRules: ProviderFreezeRule[];
  private readonly extraTags?: string[];
  private readonly now: () => number;
  private readonly runCommand: CommandRunnerFn;

  constructor(options: ModalAdapterOptions = {}) {
    this.cliBin = resolveModalBinary(options.cliBin, options.pathExistsFn);
    this.gpu = normalizeGpuType(options.gpu);
    this.timeoutSec = Math.max(60, Math.floor(options.timeoutSec ?? 3600));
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
    const spec = MODAL_GPU_SPECS[this.gpu] ?? {
      memoryGb: 24,
      cores: 8,
      gpuRenderer: `NVIDIA ${this.gpu}`
    };
    const isT4 = this.gpu === 'T4';
    const baseTags = [
      'cloud',
      'cloud-gpu',
      'cloud-bridge',
      'modal',
      `modal-${this.gpu.toLowerCase()}`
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
      memoryGb: spec.memoryGb,
      opfs: false,
      wakeLock: false,
      platform: 'linux',
      gpuVendor: 'NVIDIA',
      gpuRenderer: spec.gpuRenderer,
      diskAvailableBytes: 50 * 1024 ** 3,
      nativeGpuBackends: ['cuda'],
      commandExec: true,
      cloudBridge: true,
      cloudProvider: 'modal',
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
      const res = await this.runCommand(this.cliBin, ['--version']);
      if (res.exitCode !== 0) {
        return {
          available: false,
          reason: 'cli_error',
          detail: tailText(`${res.stdout}\n${res.stderr}`.trim(), 512)
        };
      }
      return { available: true };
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
    assertProviderNotFrozen(this.provider, this.freezeRules, this.now());

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tabgrid-modal-'));
    const tmpScript = path.join(tmpDir, 'modal_runner.py');
    const events: CloudRunnerEvent[] = [];
    const doneTaskIds: string[] = [];
    const failedTaskIds: string[] = [];
    let exitRc: number | null = null;
    let processExitCode: number | null = null;
    let stdoutTail = '';
    let stderrTail = '';

    try {
      const runnerSource = fs.readFileSync(request.runnerPath, 'utf8');
      const scriptSource = buildModalScript({
        slug: request.slug,
        gpu: this.gpu,
        timeoutSec: this.timeoutSec,
        runnerSource,
        credsJson: JSON.stringify(request.creds)
      });
      fs.writeFileSync(tmpScript, scriptSource, 'utf8');

      const res = await this.runCommand(this.cliBin, ['run', tmpScript], {
        signal: request.signal,
        onStdoutLine: (line) => {
          request.onLog?.(line, 'stdout');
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
        },
        onStderrLine: (line) => {
          request.onLog?.(line, 'stderr');
        }
      });

      processExitCode = res.exitCode;
      stdoutTail = tailText(res.stdout);
      stderrTail = tailText(res.stderr);

      if (res.exitCode !== 0) {
        throw new Error(
          `modal run failed (exit ${res.exitCode}): ${tailText(
            `${res.stdout}\n${res.stderr}`.trim(),
            1024
          )}`
        );
      }
      if (exitRc === null) {
        throw new Error(
          'modal run exited 0 without emitting [tabgrid-cloud-runner] EXIT_RC=0'
        );
      }
      if (exitRc !== 0) {
        throw new Error(
          `modal runner exited with non-zero EXIT_RC=${exitRc}`
        );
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
        cleanupOk: true
      };
    } finally {
      try {
        fs.rmSync(tmpDir, { recursive: true, force: true });
      } catch {
        // Best-effort temp cleanup.
      }
    }
  }
}
