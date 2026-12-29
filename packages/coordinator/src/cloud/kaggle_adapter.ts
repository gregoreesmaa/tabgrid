import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { assertProviderNotFrozen, buildFreezeRules } from './freeze.js';
import {
  CloudSlotBusyError,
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

const DEFAULT_FALLBACK_KAGGLE_BIN =
  'C:\\Users\\grego\\projects\\sheet-music-converter\\.venv\\Scripts\\kaggle.exe';

const SLOT_BUSY_RE = /maximum batch gpu session count/i;

export interface KaggleAdapterOptions {
  cliBin?: string;
  kaggleUser?: string;
  pollIntervalMs?: number;
  freezeRules?: ProviderFreezeRule[];
  freezeEnvRaw?: string;
  disableDefaultColabFreeze?: boolean;
  tags?: string[];
  now?: () => number;
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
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

export function resolveKaggleBinary(
  explicitBin?: string,
  pathExistsFn: (filePath: string) => boolean = fs.existsSync
): string {
  if (explicitBin && explicitBin.trim().length > 0) {
    return explicitBin.trim();
  }
  const envBin = process.env.TABGRID_KAGGLE_BIN;
  if (envBin && envBin.trim().length > 0) {
    return envBin.trim();
  }
  const onPath = findOnPath('kaggle', pathExistsFn);
  if (onPath) {
    return onPath;
  }
  if (pathExistsFn(DEFAULT_FALLBACK_KAGGLE_BIN)) {
    return DEFAULT_FALLBACK_KAGGLE_BIN;
  }
  return 'kaggle';
}

function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new Error('Kaggle polling aborted'));
    };
    if (signal) {
      if (signal.aborted) {
        onAbort();
      } else {
        signal.addEventListener('abort', onAbort, { once: true });
      }
    }
  });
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

function parseKaggleKernelStatus(
  output: string
): 'running' | 'complete' | 'error' | 'cancel' | 'unknown' {
  const lower = output.toLowerCase();
  if (lower.includes('complete')) {
    return 'complete';
  }
  if (lower.includes('error') || lower.includes('fail')) {
    return 'error';
  }
  if (lower.includes('cancel')) {
    return 'cancel';
  }
  if (lower.includes('queued') || lower.includes('running')) {
    return 'running';
  }
  return 'unknown';
}

function readOutputLogText(outDir: string): string {
  if (!fs.existsSync(outDir)) {
    return '';
  }
  const parts: string[] = [];
  const entries = fs.readdirSync(outDir, { withFileTypes: true });
  for (const entry of entries) {
    if (!entry.isFile()) {
      continue;
    }
    if (/\.(log|txt|out)$/i.test(entry.name)) {
      try {
        parts.push(fs.readFileSync(path.join(outDir, entry.name), 'utf8'));
      } catch {
        // Ignore unreadable fallback log file.
      }
    }
  }
  return parts.join('\n');
}

export function buildKaggleWrapperScript(
  runnerSource: string,
  credsJson: string
): string {
  const runnerB64 = Buffer.from(runnerSource, 'utf8').toString('base64');
  const credsB64 = Buffer.from(credsJson, 'utf8').toString('base64');

  return [
    'import base64',
    'import os',
    'import sys',
    'import types',
    '',
    `RUNNER_B64 = "${runnerB64}"`,
    `CREDS_B64 = "${credsB64}"`,
    'CREDS_PATH = "/tmp/.tg_job_creds.json"',
    '',
    'def _run():',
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
    '    if rc != 0:',
    '        sys.exit(rc)',
    '',
    'if __name__ == "__main__":',
    '    _run()',
    ''
  ].join('\n');
}

export class KaggleAdapter implements CloudProviderAdapter {
  readonly provider = 'kaggle' as const;

  private readonly cliBin: string;
  private readonly kaggleUser: string;
  private readonly pollIntervalMs: number;
  private readonly freezeRules: ProviderFreezeRule[];
  private readonly extraTags?: string[];
  private readonly now: () => number;
  private readonly sleep: (ms: number, signal?: AbortSignal) => Promise<void>;
  private readonly runCommand: CommandRunnerFn;

  constructor(options: KaggleAdapterOptions = {}) {
    this.cliBin = resolveKaggleBinary(options.cliBin, options.pathExistsFn);
    this.kaggleUser = (
      options.kaggleUser ??
      process.env.KAGGLE_USERNAME ??
      ''
    ).trim();
    this.pollIntervalMs = Math.max(0, options.pollIntervalMs ?? 15_000);
    this.freezeRules = buildFreezeRules(
      options.freezeRules ?? [],
      options.freezeEnvRaw ?? process.env.TABGRID_CLOUD_FREEZE,
      options.disableDefaultColabFreeze === true
    );
    this.extraTags = options.tags;
    this.now = options.now ?? (() => Date.now());
    this.sleep = options.sleep ?? defaultSleep;
    this.runCommand = options.commandRunner ?? defaultCommandRunner;
  }

  getCapabilities(): CloudDeviceCapabilities {
    return {
      webgpu: false,
      shaderF16: false,
      maxBufferSize: 0,
      wasmSimd: true,
      cores: 4,
      memoryGb: 30,
      opfs: false,
      wakeLock: false,
      platform: 'linux',
      gpuVendor: 'NVIDIA',
      gpuRenderer: '2x NVIDIA Tesla T4 (cc 7.5, fp16-only)',
      diskAvailableBytes: 20 * 1024 ** 3,
      nativeGpuBackends: ['cuda'],
      commandExec: true,
      cloudBridge: true,
      cloudProvider: 'kaggle',
      bf16: false,
      tags: buildUniqueTags(
        [
          'cloud',
          'cloud-gpu',
          'cloud-bridge',
          'kaggle',
          'kaggle-t4',
          'kaggle-2xt4',
          'fp16-only'
        ],
        this.extraTags
      )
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

    if (!this.kaggleUser) {
      return {
        available: false,
        reason: 'misconfigured',
        detail: 'Missing Kaggle username (kaggleUser or KAGGLE_USERNAME)'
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
    if (!this.kaggleUser) {
      throw new Error(
        'Missing Kaggle username (kaggleUser or KAGGLE_USERNAME)'
      );
    }

    const kernelId = `${this.kaggleUser}/${request.slug}`;
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tabgrid-kaggle-'));
    const outDir = path.join(tmpDir, 'output');
    const events: CloudRunnerEvent[] = [];
    const doneTaskIds: string[] = [];
    const failedTaskIds: string[] = [];
    let exitRc: number | null = null;
    let processExitCode: number | null = null;
    let stdoutTail = '';
    let stderrTail = '';

    try {
      const metadata = {
        id: kernelId,
        title: request.slug,
        code_file: 'runner.py',
        language: 'python',
        kernel_type: 'script',
        is_private: true,
        enable_gpu: true,
        enable_tpu: false,
        enable_internet: true
      };
      fs.writeFileSync(
        path.join(tmpDir, 'kernel-metadata.json'),
        JSON.stringify(metadata, null, 2),
        'utf8'
      );

      const runnerSource = fs.readFileSync(request.runnerPath, 'utf8');
      const wrapperSource = buildKaggleWrapperScript(
        runnerSource,
        JSON.stringify(request.creds)
      );
      fs.writeFileSync(path.join(tmpDir, 'runner.py'), wrapperSource, 'utf8');

      const pushRes = await this.runCommand(
        this.cliBin,
        ['kernels', 'push', '-p', tmpDir],
        { signal: request.signal }
      );
      const pushCombined = `${pushRes.stdout}\n${pushRes.stderr}`;
      if (SLOT_BUSY_RE.test(pushCombined)) {
        throw new CloudSlotBusyError(
          this.provider,
          `Kaggle GPU batch slot busy: ${tailText(pushCombined.trim(), 512)}`
        );
      }
      if (pushRes.exitCode !== 0) {
        throw new Error(
          `kaggle kernels push failed (exit ${pushRes.exitCode}): ${tailText(
            pushCombined.trim(),
            1024
          )}`
        );
      }

      let terminalStatus: 'complete' | 'error' | 'cancel' = 'complete';
      while (true) {
        const statusRes = await this.runCommand(
          this.cliBin,
          ['kernels', 'status', kernelId],
          { signal: request.signal }
        );
        if (statusRes.exitCode !== 0) {
          throw new Error(
            `kaggle kernels status failed (exit ${statusRes.exitCode}): ${tailText(
              `${statusRes.stdout}\n${statusRes.stderr}`.trim(),
              1024
            )}`
          );
        }
        const parsed = parseKaggleKernelStatus(
          `${statusRes.stdout}\n${statusRes.stderr}`
        );
        if (parsed === 'complete' || parsed === 'error' || parsed === 'cancel') {
          terminalStatus = parsed;
          break;
        }
        await this.sleep(this.pollIntervalMs, request.signal);
      }

      let logText = '';
      try {
        const logsRes = await this.runCommand(
          this.cliBin,
          ['kernels', 'logs', kernelId],
          { signal: request.signal }
        );
        processExitCode = logsRes.exitCode;
        stderrTail = tailText(logsRes.stderr);
        if (logsRes.exitCode === 0 && logsRes.stdout.trim().length > 0) {
          logText = logsRes.stdout;
        }
      } catch {
        // Fallback to kernels output below.
      }

      if (logText.trim().length === 0) {
        fs.mkdirSync(outDir, { recursive: true });
        const outputRes = await this.runCommand(
          this.cliBin,
          ['kernels', 'output', kernelId, '-p', outDir],
          { signal: request.signal }
        );
        if (processExitCode === null) {
          processExitCode = outputRes.exitCode;
        }
        if (outputRes.stderr) {
          stderrTail = tailText(`${stderrTail}\n${outputRes.stderr}`.trim());
        }
        logText = readOutputLogText(outDir);
        if (logText.trim().length === 0 && outputRes.stdout.trim().length > 0) {
          logText = outputRes.stdout;
        }
      }

      stdoutTail = tailText(logText);
      for (const line of logText.split(/\r?\n/)) {
        if (line.length === 0) {
          continue;
        }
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
      }

      if (terminalStatus !== 'complete') {
        throw new Error(
          `Kaggle kernel "${kernelId}" finished with status "${terminalStatus}"`
        );
      }
      if (exitRc === null) {
        throw new Error(
          `Kaggle kernel "${kernelId}" completed without emitting [tabgrid-cloud-runner] EXIT_RC=0`
        );
      }
      if (exitRc !== 0) {
        throw new Error(
          `Kaggle runner exited with non-zero EXIT_RC=${exitRc}`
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
