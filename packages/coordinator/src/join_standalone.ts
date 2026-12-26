import { TABGRID_RESTART_EXIT_CODE } from '@tabgrid/protocol';
import { reportCliDiagnostic, runTerminalWorker } from './node_worker.js';

interface ParsedJoinArgs {
  url: string;
  authToken?: string;
  name?: string;
  concurrency?: number;
  gpuConcurrency?: number;
  tags: string[];
  runBenchmark: boolean;
  allowRemoteJsModules: boolean;
  allowTrustedCommands: boolean;
  allowedCommandPrefixes?: string[];
  insecure: boolean;
  json: boolean;
  help: boolean;
}

const DEFAULT_URL =
  (globalThis as { __TABGRID_DEFAULT_URL__?: string }).__TABGRID_DEFAULT_URL__ ||
  process.env.TABGRID_URL ||
  'http://127.0.0.1:8765';

const HELP_TEXT = `TabGrid Standalone Terminal Worker

Usage:
  node join.mjs [options]

Options:
  --url <url>                      Coordinator base URL (default: ${DEFAULT_URL})
  --auth-token <token>             Bearer auth token (env TABGRID_AUTH_TOKEN or TABGRID_TOKEN)
  --name <name>                    Worker display name (default: hostname)
  --concurrency <N>                Maximum concurrent tasks (default: 1)
  --gpu-concurrency <N>            Maximum concurrent GPU tasks (default: 1 when GPU detected)
  --tag <t>                        Worker tag (repeatable or comma-separated)
  --no-benchmark                   Skip startup CPU/GPU GFLOPS micro-benchmark
  --allow-remote-js-modules        Allow loading js-module entrypoints from non-coordinator origins
  --allow-trusted-commands         Opt in to executing trusted native 'command' tasks (env TABGRID_ALLOW_TRUSTED_COMMANDS=1)
  --allow-cmd <p>                  Optional comma-separated basename allowlist for 'command' tasks
  --allowed-command-prefixes <p>   Alias for --allow-cmd
  --insecure                       Disable TLS certificate verification for self-signed HTTPS
  --json                           Emit NDJSON lifecycle and activity events
  -h, --help                       Show this help message
`;

function parseBooleanFlagValue(flag: string, value: string): boolean {
  const normalized = value.trim().toLowerCase();
  if (normalized === 'true' || normalized === '1') {
    return true;
  }
  if (normalized === 'false' || normalized === '0') {
    return false;
  }
  throw new Error(
    `Flag --${flag} must be a valid boolean ("true", "false", "1", or "0") (got "${value}")`
  );
}

function parseJoinArgs(argv: string[]): ParsedJoinArgs {
  let url = DEFAULT_URL;
  const rawEnvToken = process.env.TABGRID_AUTH_TOKEN ?? process.env.TABGRID_TOKEN;
  let authToken: string | undefined =
    rawEnvToken !== undefined && rawEnvToken.trim().length > 0
      ? rawEnvToken.trim()
      : undefined;
  let name: string | undefined;
  let concurrency: number | undefined;
  let gpuConcurrency: number | undefined;
  const tags: string[] = [];
  let runBenchmark = true;
  let allowRemoteJsModules = false;
  const envAllowTrusted = process.env.TABGRID_ALLOW_TRUSTED_COMMANDS?.trim().toLowerCase();
  let allowTrustedCommands = envAllowTrusted === '1' || envAllowTrusted === 'true';
  const rawEnvPrefixes = process.env.TABGRID_ALLOWED_COMMAND_PREFIXES?.trim();
  const allowedCommandPrefixesList: string[] = rawEnvPrefixes
    ? rawEnvPrefixes.split(',').map((s) => s.trim()).filter((s) => s.length > 0)
    : [];
  let hasAllowedCommandPrefixes = Boolean(rawEnvPrefixes);
  const envInsecure = process.env.TABGRID_INSECURE?.trim().toLowerCase();
  let insecure = envInsecure === '1' || envInsecure === 'true';
  let json = false;
  let help = false;

  const takeValue = (flag: string, explicit: string | undefined, idx: number): [string, number] => {
    if (explicit !== undefined) {
      return [explicit, idx];
    }
    if (idx + 1 < argv.length) {
      return [argv[idx + 1], idx + 1];
    }
    throw new Error(`Missing value for flag --${flag}`);
  };

  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];

    if (token === '-h' || token === '--help') {
      help = true;
      continue;
    }
    if (token === '--') {
      break;
    }
    if (!token.startsWith('--')) {
      throw new Error(`Unexpected argument: ${token}`);
    }

    const eqIdx = token.indexOf('=');
    const key = eqIdx === -1 ? token.slice(2) : token.slice(2, eqIdx);
    const explicit = eqIdx === -1 ? undefined : token.slice(eqIdx + 1);

    switch (key) {
      case 'url': {
        const [value, nextIdx] = takeValue(key, explicit, i);
        i = nextIdx;
        const trimmed = value.trim();
        if (trimmed.length === 0) {
          throw new Error('--url must be a non-empty string');
        }
        url = trimmed;
        break;
      }
      case 'auth-token': {
        const [value, nextIdx] = takeValue(key, explicit, i);
        i = nextIdx;
        const trimmed = value.trim();
        authToken = trimmed.length > 0 ? trimmed : undefined;
        break;
      }
      case 'allow-remote-js-modules': {
        if (explicit === undefined) {
          allowRemoteJsModules = true;
        } else {
          allowRemoteJsModules = parseBooleanFlagValue(key, explicit);
        }
        break;
      }
      case 'allow-trusted-commands': {
        if (explicit === undefined) {
          allowTrustedCommands = true;
        } else {
          allowTrustedCommands = parseBooleanFlagValue(key, explicit);
        }
        break;
      }
      case 'allow-cmd':
      case 'allowed-command-prefix':
      case 'allowed-command-prefixes': {
        const [value, nextIdx] = takeValue(key, explicit, i);
        i = nextIdx;
        hasAllowedCommandPrefixes = true;
        for (const part of value.split(',')) {
          const trimmed = part.trim();
          if (trimmed.length > 0 && !allowedCommandPrefixesList.includes(trimmed)) {
            allowedCommandPrefixesList.push(trimmed);
          }
        }
        break;
      }
      case 'name': {
        const [value, nextIdx] = takeValue(key, explicit, i);
        i = nextIdx;
        name = value;
        break;
      }
      case 'concurrency': {
        const [value, nextIdx] = takeValue(key, explicit, i);
        i = nextIdx;
        const parsed = Number(value);
        if (!Number.isInteger(parsed) || parsed < 1) {
          throw new Error(`--concurrency must be an integer >= 1 (got "${value}")`);
        }
        concurrency = parsed;
        break;
      }
      case 'gpu-concurrency': {
        const [value, nextIdx] = takeValue(key, explicit, i);
        i = nextIdx;
        const parsed = Number(value);
        if (!Number.isInteger(parsed) || parsed < 0) {
          throw new Error(`--gpu-concurrency must be an integer >= 0 (got "${value}")`);
        }
        gpuConcurrency = parsed;
        break;
      }
      case 'tag': {
        const [value, nextIdx] = takeValue(key, explicit, i);
        i = nextIdx;
        for (const part of value.split(',')) {
          const trimmed = part.trim();
          if (trimmed.length > 0) {
            tags.push(trimmed);
          }
        }
        break;
      }
      case 'no-benchmark': {
        if (explicit === undefined) {
          runBenchmark = false;
        } else {
          runBenchmark = !parseBooleanFlagValue(key, explicit);
        }
        break;
      }
      case 'insecure': {
        if (explicit === undefined) {
          insecure = true;
        } else {
          insecure = parseBooleanFlagValue(key, explicit);
        }
        break;
      }
      case 'json': {
        if (explicit === undefined) {
          json = true;
        } else {
          json = parseBooleanFlagValue(key, explicit);
        }
        break;
      }
      case 'help': {
        if (explicit === undefined) {
          help = true;
        } else {
          help = parseBooleanFlagValue(key, explicit);
        }
        break;
      }
      default:
        throw new Error(`Unknown flag: --${key}`);
    }
  }

  return {
    url,
    authToken,
    name,
    concurrency,
    gpuConcurrency,
    tags,
    runBenchmark,
    allowRemoteJsModules,
    allowTrustedCommands,
    ...(hasAllowedCommandPrefixes ? { allowedCommandPrefixes: allowedCommandPrefixesList } : {}),
    insecure,
    json,
    help
  };
}

function extractAuthTokenFromArgv(argv: string[]): string | undefined {
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--') {
      break;
    }
    if (token === '--auth-token' && i + 1 < argv.length) {
      const value = argv[i + 1].trim();
      return value.length > 0 ? value : undefined;
    }
    if (token.startsWith('--auth-token=')) {
      const value = token.slice('--auth-token='.length).trim();
      return value.length > 0 ? value : undefined;
    }
  }
  const envToken = process.env.TABGRID_AUTH_TOKEN ?? process.env.TABGRID_TOKEN;
  return envToken !== undefined && envToken.trim().length > 0
    ? envToken.trim()
    : undefined;
}

function extractUrlFromArgv(argv: string[]): string {
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token === '--') {
      break;
    }
    if (token === '--url' && i + 1 < argv.length && argv[i + 1].trim().length > 0) {
      return argv[i + 1].trim();
    }
    if (token.startsWith('--url=')) {
      const value = token.slice('--url='.length).trim();
      if (value.length > 0) {
        return value;
      }
    }
  }
  return DEFAULT_URL;
}

function waitAtMost(promise: Promise<unknown>, ms: number): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    timer.unref?.();
    void promise.finally(() => {
      clearTimeout(timer);
      resolve();
    });
  });
}

function hasJsonFlag(argv: string[]): boolean {
  const ddIdx = argv.indexOf('--');
  const slice = ddIdx === -1 ? argv : argv.slice(0, ddIdx);
  return slice.some(
    (token) => token === '--json' || token === '--json=true' || token === '--json=1'
  );
}

function emitError(message: string, jsonMode: boolean): void {
  if (jsonMode) {
    process.stdout.write(JSON.stringify({ ok: false, error: message }) + '\n');
  } else {
    process.stderr.write(`${message}\n`);
  }
}

const rawArgv = process.argv.slice(2);
let activeCoordinatorUrl = extractUrlFromArgv(rawArgv);
let activeAuthToken = extractAuthTokenFromArgv(rawArgv);
let activeJsonMode = hasJsonFlag(rawArgv);
let fatalReported = false;

async function reportFatalAndWait(category: string, err: unknown): Promise<void> {
  const message = err instanceof Error ? err.message : String(err);
  const stack = err instanceof Error ? err.stack : undefined;
  await waitAtMost(
    reportCliDiagnostic(
      activeCoordinatorUrl,
      {
        level: 'error',
        category,
        message,
        ...(stack !== undefined ? { stack } : {})
      },
      globalThis.fetch,
      activeAuthToken
    ),
    500
  );
}

process.on('uncaughtException', (err: Error) => {
  emitError(`Uncaught exception: ${err.message}`, activeJsonMode);
  if (fatalReported) {
    process.exit(1);
    return;
  }
  fatalReported = true;
  void reportFatalAndWait('uncaught_exception', err).finally(() => {
    process.exit(1);
  });
});

process.on('unhandledRejection', (reason: unknown) => {
  const message = reason instanceof Error ? reason.message : String(reason);
  emitError(`Unhandled rejection: ${message}`, activeJsonMode);
  void reportFatalAndWait('unhandled_rejection', reason);
});

async function main(): Promise<void> {
  let args: ParsedJoinArgs;
  try {
    args = parseJoinArgs(rawArgv);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    emitError(message, activeJsonMode);
    process.exitCode = 1;
    return;
  }
  activeCoordinatorUrl = args.url;
  activeAuthToken = args.authToken;
  activeJsonMode = args.json;
  if (args.help) {
    if (args.json) {
      process.stdout.write(
        JSON.stringify({
          defaultUrl: DEFAULT_URL,
          flags: [
            '--url',
            '--auth-token',
            '--name',
            '--concurrency',
            '--gpu-concurrency',
            '--tag',
            '--no-benchmark',
            '--allow-remote-js-modules',
            '--allow-trusted-commands',
            '--allow-cmd',
            '--allowed-command-prefixes',
            '--insecure',
            '--json',
            '--help'
          ]
        }) + '\n'
      );
    } else {
      process.stdout.write(HELP_TEXT);
    }
    return;
  }

  if (args.insecure) {
    process.env.NODE_TLS_REJECT_UNAUTHORIZED = '0';
  }

  const exitCode = await runTerminalWorker({
    url: args.url,
    authToken: args.authToken,
    name: args.name,
    concurrency: args.concurrency,
    gpuConcurrency: args.gpuConcurrency,
    tags: args.tags,
    runBenchmark: args.runBenchmark,
    allowRemoteJsModules: args.allowRemoteJsModules,
    allowTrustedCommands: args.allowTrustedCommands,
    ...(args.allowedCommandPrefixes !== undefined
      ? { allowedCommandPrefixes: args.allowedCommandPrefixes }
      : {}),
    json: args.json,
    reportFatalDiagnostic: false
  });
  if (exitCode === TABGRID_RESTART_EXIT_CODE || exitCode !== 0) {
    process.exitCode = exitCode;
    // Allow aborted SSE/fetch handles a tick to unwind cleanly before forced exit.
    await new Promise<void>((resolve) => {
      const timer = setTimeout(resolve, 25);
      timer.unref?.();
    });
    process.exit(exitCode);
  }
}

void main().catch((err: unknown) => {
  const message = err instanceof Error ? err.message : String(err);
  emitError(message, activeJsonMode);
  process.exitCode = 1;
  if (!fatalReported) {
    fatalReported = true;
    void reportFatalAndWait('uncaught_exception', err);
  }
});
