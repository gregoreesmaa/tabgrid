import { runTerminalWorker } from './node_worker.js';

interface ParsedJoinArgs {
  url: string;
  name?: string;
  concurrency?: number;
  tags: string[];
  runBenchmark: boolean;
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
  --url <url>           Coordinator base URL (default: ${DEFAULT_URL})
  --name <name>         Worker display name (default: hostname)
  --concurrency <N>     Maximum concurrent tasks (default: 1)
  --tag <t>             Worker tag (repeatable or comma-separated)
  --no-benchmark        Skip startup CPU GFLOPS micro-benchmark
  --json                Emit NDJSON lifecycle and activity events
  -h, --help            Show this help message
`;

function parseJoinArgs(argv: string[]): ParsedJoinArgs {
  let url = DEFAULT_URL;
  let name: string | undefined;
  let concurrency: number | undefined;
  const tags: string[] = [];
  let runBenchmark = true;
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
        if (value.trim().length > 0) {
          url = value.trim();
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
          runBenchmark = !(explicit === 'true' || explicit === '1');
        }
        break;
      }
      case 'json': {
        if (explicit === undefined) {
          json = true;
        } else {
          json = explicit === 'true' || explicit === '1';
        }
        break;
      }
      case 'help': {
        if (explicit === undefined) {
          help = true;
        } else {
          help = explicit === 'true' || explicit === '1';
        }
        break;
      }
      default:
        throw new Error(`Unknown flag: --${key}`);
    }
  }

  return { url, name, concurrency, tags, runBenchmark, json, help };
}

async function main(): Promise<void> {
  const args = parseJoinArgs(process.argv.slice(2));
  if (args.help) {
    if (args.json) {
      process.stdout.write(
        JSON.stringify({
          defaultUrl: DEFAULT_URL,
          flags: ['--url', '--name', '--concurrency', '--tag', '--no-benchmark', '--json', '--help']
        }) + '\n'
      );
    } else {
      process.stdout.write(HELP_TEXT);
    }
    return;
  }

  await runTerminalWorker({
    url: args.url,
    name: args.name,
    concurrency: args.concurrency,
    tags: args.tags,
    runBenchmark: args.runBenchmark,
    json: args.json
  });
}

void main().catch((err: unknown) => {
  const message = err instanceof Error ? err.message : String(err);
  process.stderr.write(`${message}\n`);
  process.exitCode = 1;
});
