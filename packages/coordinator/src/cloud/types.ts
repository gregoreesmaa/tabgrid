import { spawn } from 'node:child_process';
import type { AssetRef, DeviceCapabilities, TaskRecord } from '@tabgrid/protocol';

export type CloudProviderName = 'colab' | 'kaggle' | 'modal';

export const CLOUD_RUNNER_PREFIX = '[tabgrid-cloud-runner] ';

/**
 * Forward-compatible AssetRef extension matching Workstream A's protocol additions.
 */
export type CloudAssetRef = AssetRef & {
  ephemeralRamOnly?: boolean;
  encryption?: 'aes256gcm';
};

/**
 * Forward-compatible DeviceCapabilities extension matching Workstream A's protocol additions.
 */
export type CloudDeviceCapabilities = DeviceCapabilities & {
  cloudBridge?: boolean;
  cloudProvider?: string;
  bf16?: boolean;
};

export interface ProviderFreezeRule {
  provider: CloudProviderName;
  until: string;
  untilMs: number;
  reason?: string;
}

export class ProviderFrozenError extends Error {
  readonly provider: CloudProviderName;
  readonly until: string;
  readonly untilMs: number;
  readonly reason?: string;

  constructor(rule: ProviderFreezeRule) {
    const suffix = rule.reason ? ` (${rule.reason})` : '';
    super(
      `Cloud provider "${rule.provider}" is frozen until ${rule.until}${suffix}`
    );
    this.name = 'ProviderFrozenError';
    this.provider = rule.provider;
    this.until = rule.until;
    this.untilMs = rule.untilMs;
    this.reason = rule.reason;
  }
}

export class CloudSlotBusyError extends Error {
  readonly provider: CloudProviderName;

  constructor(provider: CloudProviderName, message: string) {
    super(message);
    this.name = 'CloudSlotBusyError';
    this.provider = provider;
  }
}

export interface CloudAvailability {
  available: boolean;
  reason?: 'frozen' | 'slot_cap' | 'missing_cli' | 'cli_error' | 'misconfigured';
  detail?: string;
  activeAssignments?: number;
  maxSlots?: number;
  computeUnits?: number;
}

export type CloudRunnerEvent =
  | {
      type: 'progress';
      payload: Record<string, unknown>;
      taskId?: string;
      progress?: number;
      message?: string;
    }
  | {
      type: 'checkpoint';
      payload: Record<string, unknown>;
      taskId?: string;
    }
  | {
      type: 'task_done';
      payload: Record<string, unknown>;
      taskId?: string;
    }
  | {
      type: 'task_fail';
      payload: Record<string, unknown>;
      taskId?: string;
    }
  | {
      type: 'exit';
      exitRc: number;
    };

export interface CloudRunnerCredsTask {
  task_id: string;
  task_key: string;
  executor: string;
  entrypoint?: string;
  payload: Record<string, unknown>;
  requirements?: Record<string, unknown>;
  timeout_ms: number;
  checkpoint?: unknown;
}

export interface CloudRunnerCredsPayload {
  version: 1;
  provider: CloudProviderName;
  coordinator_url: string;
  job_id: string;
  worker_id: string;
  asset_token: string;
  asset_token_expires_at: number;
  encrypt_assets: boolean;
  aes_key_b64?: string;
  enc_key_id?: string;
  cf_access_client_id?: string;
  cf_access_client_secret?: string;
  assets: CloudAssetRef[];
  tasks: CloudRunnerCredsTask[];
}

export interface CloudBatchRequest {
  slug: string;
  jobId: string;
  tasks: TaskRecord[];
  creds: CloudRunnerCredsPayload;
  runnerPath: string;
  signal?: AbortSignal;
  onEvent?: (event: CloudRunnerEvent) => void;
  onLog?: (line: string, stream: 'stdout' | 'stderr') => void;
}

export interface CloudBatchResult {
  provider: CloudProviderName;
  slug: string;
  exitRc: number | null;
  processExitCode: number | null;
  events: CloudRunnerEvent[];
  doneTaskIds: string[];
  failedTaskIds: string[];
  stdoutTail: string;
  stderrTail: string;
  cleanupOk: boolean;
  cleanupError?: string;
}

export interface CommandExecOptions {
  cwd?: string;
  env?: NodeJS.ProcessEnv;
  timeoutMs?: number;
  signal?: AbortSignal;
  onStdoutLine?: (line: string) => void;
  onStderrLine?: (line: string) => void;
}

export interface CommandExecResult {
  exitCode: number | null;
  signal?: NodeJS.Signals | string | null;
  stdout: string;
  stderr: string;
}

export type CommandRunnerFn = (
  command: string,
  args: string[],
  options?: CommandExecOptions
) => Promise<CommandExecResult>;

export interface CloudProviderAdapter {
  readonly provider: CloudProviderName;
  getCapabilities(): CloudDeviceCapabilities;
  checkAvailability(): Promise<CloudAvailability>;
  executeBatch(request: CloudBatchRequest): Promise<CloudBatchResult>;
}

export interface CloudBridgeConfig {
  coordinatorUrl: string;
  publicUrl?: string;
  authToken?: string;
  provider: CloudProviderName;
  workerId?: string;
  workerName?: string;
  gpu?: string;
  highMem?: boolean;
  maxSlots?: number;
  coalesceBatch?: number;
  pollIntervalMs?: number;
  heartbeatIntervalMs?: number;
  tokenTtlMs?: number;
  taskTimeoutSec?: number;
  encryptAssets?: boolean;
  cliBin?: string;
  kaggleUser?: string;
  freezeRules?: ProviderFreezeRule[];
  freezeEnvRaw?: string;
  disableDefaultColabFreeze?: boolean;
  cfAccessClientId?: string;
  cfAccessClientSecret?: string;
  runnerPath?: string;
  tags?: string[];
  now?: () => number;
  onEvent?: (event: CloudRunnerEvent) => void;
  onLog?: (line: string, stream: 'stdout' | 'stderr') => void;
  fetchFn?: typeof fetch;
  commandRunner?: CommandRunnerFn;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function readOptionalString(
  obj: Record<string, unknown>,
  ...keys: string[]
): string | undefined {
  for (const key of keys) {
    const val = obj[key];
    if (typeof val === 'string' && val.trim().length > 0) {
      return val.trim();
    }
  }
  return undefined;
}

function parseJsonObject(raw: string): Record<string, unknown> | null {
  try {
    const parsed: unknown = JSON.parse(raw);
    return isPlainObject(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

/**
 * Parses a single stdout line emitted by `tabgrid_cloud_runner.py`.
 * Returns `null` for non-protocol lines or malformed payloads without throwing.
 */
export function parseCloudRunnerLine(line: string): CloudRunnerEvent | null {
  const trimmed = line.replace(/\r$/, '');
  const idx = trimmed.indexOf(CLOUD_RUNNER_PREFIX);
  if (idx === -1) {
    return null;
  }
  const body = trimmed.slice(idx + CLOUD_RUNNER_PREFIX.length);

  if (body.startsWith('EXIT_RC=')) {
    const rcRaw = body.slice('EXIT_RC='.length).trim();
    if (!/^-?\d+$/.test(rcRaw)) {
      return null;
    }
    const exitRc = Number.parseInt(rcRaw, 10);
    if (!Number.isSafeInteger(exitRc)) {
      return null;
    }
    return { type: 'exit', exitRc };
  }

  if (body.startsWith('PROGRESS ')) {
    const payload = parseJsonObject(body.slice('PROGRESS '.length));
    if (!payload) {
      return null;
    }
    const taskId = readOptionalString(payload, 'taskId', 'task_id');
    const rawProgress = payload.progress;
    const progress =
      typeof rawProgress === 'number' && Number.isFinite(rawProgress)
        ? Math.max(0, Math.min(1, rawProgress))
        : undefined;
    const message = readOptionalString(payload, 'message', 'msg');
    return {
      type: 'progress',
      payload,
      ...(taskId !== undefined ? { taskId } : {}),
      ...(progress !== undefined ? { progress } : {}),
      ...(message !== undefined ? { message } : {})
    };
  }

  if (body.startsWith('CHECKPOINT ')) {
    const payload = parseJsonObject(body.slice('CHECKPOINT '.length));
    if (!payload) {
      return null;
    }
    const taskId = readOptionalString(payload, 'taskId', 'task_id');
    return {
      type: 'checkpoint',
      payload,
      ...(taskId !== undefined ? { taskId } : {})
    };
  }

  if (body.startsWith('TASK_DONE ')) {
    const payload = parseJsonObject(body.slice('TASK_DONE '.length));
    if (!payload) {
      return null;
    }
    const taskId = readOptionalString(payload, 'taskId', 'task_id');
    return {
      type: 'task_done',
      payload,
      ...(taskId !== undefined ? { taskId } : {})
    };
  }

  if (body.startsWith('TASK_FAIL ')) {
    const payload = parseJsonObject(body.slice('TASK_FAIL '.length));
    if (!payload) {
      return null;
    }
    const taskId = readOptionalString(payload, 'taskId', 'task_id');
    return {
      type: 'task_fail',
      payload,
      ...(taskId !== undefined ? { taskId } : {})
    };
  }

  return null;
}

/**
 * Keeps the last `maxChars` characters of a string for concise diagnostics.
 */
export function tailText(input: string, maxChars = 4096): string {
  if (input.length <= maxChars) {
    return input;
  }
  return input.slice(input.length - maxChars);
}

/**
 * Default spawn-based command runner with line-buffered stdout/stderr streaming,
 * AbortSignal handling, and optional timeout enforcement.
 */
export const defaultCommandRunner: CommandRunnerFn = (
  command: string,
  args: string[],
  options?: CommandExecOptions
): Promise<CommandExecResult> => {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      cwd: options?.cwd,
      env: options?.env,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe']
    });

    let stdout = '';
    let stderr = '';
    let stdoutBuf = '';
    let stderrBuf = '';
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const flushLineBuffer = (
      buf: string,
      chunk: string,
      cb?: (line: string) => void
    ): string => {
      if (!cb) {
        return '';
      }
      const combined = buf + chunk;
      const parts = combined.split(/\r?\n/);
      const remainder = parts.pop() ?? '';
      for (const line of parts) {
        cb(line);
      }
      return remainder;
    };

    const cleanup = () => {
      if (timer) {
        clearTimeout(timer);
        timer = undefined;
      }
      if (options?.signal) {
        options.signal.removeEventListener('abort', onAbort);
      }
    };

    const onAbort = () => {
      if (!settled) {
        try {
          child.kill('SIGTERM');
        } catch {
          // Ignore kill failures on already-exited process.
        }
      }
    };

    if (options?.signal) {
      if (options.signal.aborted) {
        onAbort();
      } else {
        options.signal.addEventListener('abort', onAbort, { once: true });
      }
    }

    if (options?.timeoutMs && options.timeoutMs > 0) {
      timer = setTimeout(() => {
        if (!settled) {
          try {
            child.kill('SIGKILL');
          } catch {
            // Ignore kill failures on already-exited process.
          }
        }
      }, options.timeoutMs);
    }

    child.stdout?.setEncoding('utf8');
    child.stdout?.on('data', (chunk: string) => {
      stdout += chunk;
      stdoutBuf = flushLineBuffer(stdoutBuf, chunk, options?.onStdoutLine);
    });

    child.stderr?.setEncoding('utf8');
    child.stderr?.on('data', (chunk: string) => {
      stderr += chunk;
      stderrBuf = flushLineBuffer(stderrBuf, chunk, options?.onStderrLine);
    });

    child.once('error', (err) => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      reject(err);
    });

    child.once('close', (exitCode, signal) => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      if (options?.onStdoutLine && stdoutBuf.length > 0) {
        options.onStdoutLine(stdoutBuf);
      }
      if (options?.onStderrLine && stderrBuf.length > 0) {
        options.onStderrLine(stderrBuf);
      }
      resolve({ exitCode, signal, stdout, stderr });
    });
  });
};
