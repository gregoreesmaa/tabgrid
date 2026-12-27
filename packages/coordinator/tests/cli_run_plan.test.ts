import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type {
  DeviceCapabilities,
  JobRecord,
  JobSpec,
  MakespanPlanResult,
  TaskRecord,
  WorkerRecord
} from '@tabgrid/protocol';
import {
  parseCliArgs,
  parseRunAssetSpec,
  runCli,
  type CliIo
} from '../src/cli.js';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';

function sha256Hex(data: Buffer | string): string {
  return createHash('sha256').update(data).digest('hex');
}

function createCapturedIo(
  overrides: Partial<CliIo> = {}
): { io: CliIo; stdout: string[]; stderr: string[] } {
  const stdout: string[] = [];
  const stderr: string[] = [];
  const io: CliIo = {
    stdout: (line) => stdout.push(line),
    stderr: (line) => stderr.push(line),
    readStdin: async () => '',
    env: {},
    ...overrides
  };
  return { io, stdout, stderr };
}

function makeWorker(
  id: string,
  capsOverrides: Partial<DeviceCapabilities> = {},
  status: WorkerRecord['status'] = 'online'
): WorkerRecord {
  const now = Date.now();
  return {
    id,
    name: id,
    status,
    capabilities: {
      webgpu: false,
      shaderF16: false,
      maxBufferSize: 0,
      wasmSimd: true,
      cores: 8,
      memoryGb: 16,
      opfs: true,
      wakeLock: true,
      platform: 'linux',
      gpuVendor: '',
      gpuRenderer: '',
      commandExec: false,
      tags: [],
      ...capsOverrides
    },
    completedTasks: 0,
    failedTasks: 0,
    lastHeartbeatAt: now,
    connectedAt: now
  };
}

interface RecordedRequest {
  method: string;
  url: string;
  pathname: string;
  bodyText?: string;
  bodyBytes?: Buffer;
}

function createMockFetch(opts: {
  workers?: WorkerRecord[];
  planResult?: MakespanPlanResult | ((spec: JobSpec) => MakespanPlanResult);
  schedulerPlanStatus?: number;
  pollStates?: Array<{ job: JobRecord; tasks: TaskRecord[] }>;
} = {}) {
  const requests: RecordedRequest[] = [];
  let jobCounter = 0;
  let pollCounter = 0;

  const fetchFn: typeof fetch = async (input, init) => {
    const rawUrl = String(input);
    const parsedUrl = new URL(rawUrl);
    const method = (init?.method ?? 'GET').toUpperCase();

    let bodyBytes: Buffer | undefined;
    let bodyText: string | undefined;
    if (init?.body instanceof Uint8Array) {
      bodyBytes = Buffer.from(init.body);
    } else if (typeof init?.body === 'string') {
      bodyText = init.body;
    }

    requests.push({
      method,
      url: rawUrl,
      pathname: parsedUrl.pathname,
      ...(bodyText !== undefined ? { bodyText } : {}),
      ...(bodyBytes !== undefined ? { bodyBytes } : {})
    });

    if (parsedUrl.pathname === '/api/assets' && method === 'POST') {
      const sha = sha256Hex(bodyBytes ?? Buffer.alloc(0));
      const filename = parsedUrl.searchParams.get('filename') ?? undefined;
      return new Response(
        JSON.stringify({
          sha256: sha,
          bytes: bodyBytes?.byteLength ?? 0,
          url: `/api/assets/cas/${sha}`,
          deduplicated: false,
          ...(filename ? { filename } : {})
        }),
        { status: 201, headers: { 'Content-Type': 'application/json' } }
      );
    }

    if (parsedUrl.pathname === '/api/workers' && method === 'GET') {
      return new Response(
        JSON.stringify({ workers: opts.workers ?? [] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }

    if (parsedUrl.pathname === '/api/scheduler/plan' && method === 'POST') {
      if (opts.schedulerPlanStatus && opts.schedulerPlanStatus !== 200) {
        return new Response(
          JSON.stringify({ error: `HTTP ${opts.schedulerPlanStatus}` }),
          {
            status: opts.schedulerPlanStatus,
            headers: { 'Content-Type': 'application/json' }
          }
        );
      }
      const body = JSON.parse(bodyText ?? '{}') as { job: JobSpec };
      const plan =
        typeof opts.planResult === 'function'
          ? opts.planResult(body.job)
          : opts.planResult ?? {
              fifoMakespanMs: 2400,
              predictedMakespanMs: 800,
              speedupRatio: 3.0,
              scheduledTaskCount: body.job.tasks.length,
              unschedulableTaskKeys: [],
              workerAssignments: body.job.tasks.map((t, idx) => ({
                taskKey: t.key ?? `task-${idx}`,
                workerId: `wrk-${idx % 2}`,
                startMs: Math.floor(idx / 2) * 400,
                endMs: (Math.floor(idx / 2) + 1) * 400,
                durationMs: 400
              })),
              stragglerHolds: [],
              computeTimeMs: 1.2
            };
      return new Response(JSON.stringify({ ok: true, plan }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }

    if (parsedUrl.pathname === '/api/jobs' && method === 'POST') {
      const spec = JSON.parse(bodyText ?? '{}') as JobSpec;
      const now = Date.now();
      const jobId = `job-mock-${++jobCounter}`;
      const tasks: TaskRecord[] = spec.tasks.map((t, idx) => ({
        id: `task-mock-${idx + 1}`,
        jobId,
        key: t.key ?? `task-${idx}`,
        executor: t.executor!,
        ...(t.entrypoint !== undefined ? { entrypoint: t.entrypoint } : {}),
        payload: t.payload ?? {},
        assets: t.assets ?? spec.defaultAssets ?? [],
        ...(t.requirements || spec.defaultRequirements
          ? {
              requirements: {
                ...spec.defaultRequirements,
                ...t.requirements
              }
            }
          : {}),
        ...(t.scheduling ? { scheduling: t.scheduling } : {}),
        status: 'pending',
        priority: t.priority ?? spec.priority ?? 0,
        attempts: 0,
        maxAttempts: t.maxAttempts ?? 3,
        timeoutMs: t.timeoutMs ?? 300_000,
        progress: 0,
        createdAt: now,
        updatedAt: now
      }));
      const job: JobRecord = {
        id: jobId,
        name: spec.name,
        ...(spec.owner !== undefined ? { owner: spec.owner } : {}),
        ...(spec.metadata !== undefined ? { metadata: spec.metadata } : {}),
        ...(spec.defaultScheduling !== undefined
          ? { defaultScheduling: spec.defaultScheduling }
          : {}),
        status: 'pending',
        priority: spec.priority ?? 0,
        totalTasks: tasks.length,
        pendingTasks: tasks.length,
        leasedTasks: 0,
        completedTasks: 0,
        failedTasks: 0,
        cancelledTasks: 0,
        createdAt: now,
        updatedAt: now
      };
      return new Response(JSON.stringify({ job, tasks }), {
        status: 201,
        headers: { 'Content-Type': 'application/json' }
      });
    }

    if (/^\/api\/jobs\/[^/]+$/.test(parsedUrl.pathname) && method === 'GET') {
      const states = opts.pollStates ?? [];
      const state = states[Math.min(pollCounter, Math.max(0, states.length - 1))];
      pollCounter += 1;
      if (!state) {
        return new Response(JSON.stringify({ error: 'Not found' }), { status: 404 });
      }
      return new Response(JSON.stringify(state), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      });
    }

    return new Response(JSON.stringify({ error: `Unhandled ${method} ${parsedUrl.pathname}` }), {
      status: 404
    });
  };

  return { fetchFn, requests };
}

const tempDirs: string[] = [];

function createTempDir(): string {
  const dir = mkdtempSync(path.join(os.tmpdir(), 'tabgrid-cli-run-plan-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('tabgrid run entrypoint auto-detection, CAS upload, and profile expansion', () => {
  it('uploads .py entrypoint + local/URL assets via CAS, sets python-ml defaults, --cwd, --env, --tag/--tags, and passthrough args', async () => {
    const dir = createTempDir();
    const scriptPath = path.join(dir, 'train_model.py');
    const weightsPath = path.join(dir, 'weights.bin');
    const scriptContent = Buffer.from('import sys\nprint("args", sys.argv[1:])\n');
    const weightsContent = Buffer.from([1, 2, 3, 4, 5, 6]);
    writeFileSync(scriptPath, scriptContent);
    writeFileSync(weightsPath, weightsContent);

    const scriptSha = sha256Hex(scriptContent);
    const weightsSha = sha256Hex(weightsContent);

    const mock = createMockFetch();
    const { io, stdout, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });

    const code = await runCli(
      [
        'run',
        scriptPath,
        '--asset',
        `weights=${weightsPath}`,
        '--asset',
        'https://cdn.example.com/vocab.json?v=2',
        '--asset',
        '/assets/tokenizer.json',
        '--cwd',
        '/workspace/exp',
        '--env',
        'CUDA_VISIBLE_DEVICES=0,1',
        '--env',
        'WANDB_MODE=offline',
        '--tag',
        'cuda',
        '--tags',
        'cuda,h100',
        '--owner',
        'agent-14',
        '--priority',
        '5',
        '--max-attempts',
        '2',
        '--timeout',
        '120',
        '--name',
        'my-py-run',
        '--url',
        'http://127.0.0.1:8765',
        '--json',
        '--',
        '--epochs',
        '10',
        '--lr',
        '3e-4'
      ],
      io
    );

    expect(stderr).toEqual([]);
    expect(code).toBe(0);

    const assetUploads = mock.requests.filter(
      (r) => r.pathname === '/api/assets' && r.method === 'POST'
    );
    expect(assetUploads).toHaveLength(2);
    expect(assetUploads[0]!.url).toContain('filename=train_model.py');
    expect(assetUploads[0]!.bodyBytes).toEqual(scriptContent);
    expect(assetUploads[1]!.url).toContain('filename=weights.bin');
    expect(assetUploads[1]!.bodyBytes).toEqual(weightsContent);

    const jobPost = mock.requests.find(
      (r) => r.pathname === '/api/jobs' && r.method === 'POST'
    );
    expect(jobPost).toBeDefined();
    const submittedSpec = JSON.parse(jobPost!.bodyText!) as JobSpec;

    expect(submittedSpec.name).toBe('my-py-run');
    expect(submittedSpec.owner).toBe('agent-14');
    expect(submittedSpec.metadata).toEqual({ owner: 'agent-14' });
    expect(submittedSpec.priority).toBe(5);
    expect(submittedSpec.defaultScheduling).toEqual({ profile: 'python-ml' });
    expect(submittedSpec.defaultRequirements).toMatchObject({
      requireCommand: true,
      minMemoryGb: 4,
      tags: ['cuda', 'h100']
    });
    expect(submittedSpec.defaultAssets).toEqual([
      {
        id: 'train_model.py',
        url: `/api/assets/cas/${scriptSha}`,
        sha256: scriptSha,
        sizeBytes: scriptContent.byteLength
      },
      {
        id: 'weights',
        url: `/api/assets/cas/${weightsSha}`,
        sha256: weightsSha,
        sizeBytes: weightsContent.byteLength
      },
      {
        id: 'vocab.json',
        url: 'https://cdn.example.com/vocab.json?v=2'
      },
      {
        id: 'tokenizer.json',
        url: '/assets/tokenizer.json'
      }
    ]);

    expect(submittedSpec.tasks).toHaveLength(1);
    expect(submittedSpec.tasks[0]).toMatchObject({
      key: 'shard-0',
      executor: 'command',
      priority: 5,
      maxAttempts: 2,
      timeoutMs: 120_000,
      payload: {
        command: 'python',
        args: ['train_model.py', '--epochs', '10', '--lr', '3e-4'],
        scriptAsset: 'train_model.py',
        cwd: '/workspace/exp',
        timeoutMs: 120_000,
        env: {
          CUDA_VISIBLE_DEVICES: '0,1',
          WANDB_MODE: 'offline',
          TABGRID_SHARD_INDEX: '0',
          TABGRID_SHARD_COUNT: '1'
        },
        shard: 0,
        totalShards: 1
      }
    });

    const out = JSON.parse(stdout[0]!) as { job: JobRecord };
    expect(out.job.name).toBe('my-py-run');
  });

  it('auto-detects .mjs/.js (cpu-light vs wasm-cpu when .wasm asset attached), .onnx (onnx-web), and .wasm (wasm-cpu)', async () => {
    const dir = createTempDir();
    const mjsPath = path.join(dir, 'worker.mjs');
    const jsPath = path.join(dir, 'worker.js');
    const extraWasmPath = path.join(dir, 'helper.wasm');
    const onnxPath = path.join(dir, 'encoder.onnx');
    const wasmPath = path.join(dir, 'kernel.wasm');

    const mjsBuf = Buffer.from('export function run(p) { return p.shard; }\n');
    const jsBuf = Buffer.from('export default function(p) { return p.shard; }\n');
    const extraWasmBuf = Buffer.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
    const onnxBuf = Buffer.from('fake-onnx-model-bytes');
    const wasmBuf = Buffer.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01]);

    writeFileSync(mjsPath, mjsBuf);
    writeFileSync(jsPath, jsBuf);
    writeFileSync(extraWasmPath, extraWasmBuf);
    writeFileSync(onnxPath, onnxBuf);
    writeFileSync(wasmPath, wasmBuf);

    // 1. .mjs without .wasm asset -> js-module + cpu-light
    {
      const mock = createMockFetch({
        workers: [makeWorker('w1'), makeWorker('w2')]
      });
      const { io, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(
        ['run', mjsPath, '--url', 'http://127.0.0.1:8765', '--json'],
        io
      );
      expect(stderr).toEqual([]);
      expect(code).toBe(0);
      const spec = JSON.parse(
        mock.requests.find((r) => r.pathname === '/api/jobs')!.bodyText!
      ) as JobSpec;
      expect(spec.defaultScheduling).toEqual({ profile: 'cpu-light' });
      expect(spec.tasks).toHaveLength(4); // 2 eligible workers * 2
      expect(spec.tasks[0]).toMatchObject({
        executor: 'js-module',
        entrypoint: `/api/assets/cas/${sha256Hex(mjsBuf)}`,
        payload: { shard: 0, totalShards: 4 }
      });
    }

    // 2. .js with .wasm --asset -> js-module + wasm-cpu
    {
      const mock = createMockFetch({
        workers: [makeWorker('w-simd', { wasmSimd: true, cores: 4 })]
      });
      const { io, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(
        [
          'run',
          jsPath,
          '--asset',
          extraWasmPath,
          '--shards',
          '2',
          '--url',
          'http://127.0.0.1:8765',
          '--json'
        ],
        io
      );
      expect(stderr).toEqual([]);
      expect(code).toBe(0);
      const spec = JSON.parse(
        mock.requests.find((r) => r.pathname === '/api/jobs')!.bodyText!
      ) as JobSpec;
      expect(spec.defaultScheduling).toEqual({ profile: 'wasm-cpu' });
      expect(spec.defaultRequirements).toMatchObject({
        wasmSimd: true,
        minCores: 2
      });
      expect(spec.defaultAssets).toEqual([
        {
          id: 'helper.wasm',
          url: `/api/assets/cas/${sha256Hex(extraWasmBuf)}`,
          sha256: sha256Hex(extraWasmBuf),
          sizeBytes: extraWasmBuf.byteLength
        }
      ]);
      expect(spec.tasks[0]?.entrypoint).toBe(`/api/assets/cas/${sha256Hex(jsBuf)}`);
    }

    // 3. .onnx -> onnx-runtime + onnx-web + defaultAssets(id: 'model') + payload { modelAssetId, modelUrl }
    {
      const mock = createMockFetch();
      const { io, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(
        ['run', onnxPath, '--shards', '2', '--url', 'http://127.0.0.1:8765', '--json'],
        io
      );
      expect(stderr).toEqual([]);
      expect(code).toBe(0);
      const spec = JSON.parse(
        mock.requests.find((r) => r.pathname === '/api/jobs')!.bodyText!
      ) as JobSpec;
      const onnxSha = sha256Hex(onnxBuf);
      expect(spec.defaultScheduling).toEqual({ profile: 'onnx-web' });
      expect(spec.defaultRequirements).toMatchObject({
        webgpu: true,
        wasmSimd: true
      });
      expect(spec.defaultAssets).toEqual([
        {
          id: 'model',
          url: `/api/assets/cas/${onnxSha}`,
          sha256: onnxSha,
          sizeBytes: onnxBuf.byteLength
        }
      ]);
      expect(spec.tasks[0]).toMatchObject({
        executor: 'onnx-runtime',
        payload: {
          modelAssetId: 'model',
          modelUrl: `/api/assets/cas/${onnxSha}`,
          shard: 0,
          totalShards: 2
        }
      });
    }

    // 4. .wasm -> wasm-kernel + wasm-cpu + defaultAssets(id: 'kernel-wasm')
    {
      const mock = createMockFetch();
      const { io, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(
        [
          'run',
          wasmPath,
          '--shards',
          '3',
          '--url',
          'http://127.0.0.1:8765',
          '--json',
          '--',
          'arg1',
          'arg2'
        ],
        io
      );
      expect(stderr).toEqual([]);
      expect(code).toBe(0);
      const spec = JSON.parse(
        mock.requests.find((r) => r.pathname === '/api/jobs')!.bodyText!
      ) as JobSpec;
      const wasmSha = sha256Hex(wasmBuf);
      expect(spec.defaultScheduling).toEqual({ profile: 'wasm-cpu' });
      expect(spec.defaultRequirements).toMatchObject({
        wasmSimd: true,
        minCores: 2
      });
      expect(spec.defaultAssets).toEqual([
        {
          id: 'kernel-wasm',
          url: `/api/assets/cas/${wasmSha}`,
          sha256: wasmSha,
          sizeBytes: wasmBuf.byteLength
        }
      ]);
      expect(spec.tasks).toHaveLength(3);
      expect(spec.tasks[2]).toMatchObject({
        executor: 'wasm-kernel',
        entrypoint: 'kernel-wasm',
        payload: {
          args: ['arg1', 'arg2'],
          shard: 2,
          totalShards: 3
        }
      });
    }
  });
});

describe('tabgrid run --shards auto and --shards N injection', () => {
  it('computes clamp(eligibleCount * 2, 1, 64) by filtering workers by capabilities, status, and tags', async () => {
    const dir = createTempDir();
    const onnxPath = path.join(dir, 'net.onnx');
    writeFileSync(onnxPath, Buffer.from('onnx-bytes'));

    // Only 2 workers satisfy onnx-web (webgpu + wasmSimd) and status online/busy:
    // - w-ok-1: eligible
    // - w-ok-2: eligible (busy counts as online active)
    // - w-no-webgpu: ineligible
    // - w-no-simd: ineligible (wasmSimd false)
    // - w-offline: ineligible (offline)
    const workers: WorkerRecord[] = [
      makeWorker('w-ok-1', { webgpu: true, wasmSimd: true, memoryGb: 8 }),
      makeWorker('w-ok-2', { webgpu: true, wasmSimd: true, memoryGb: 16 }, 'busy'),
      makeWorker('w-no-webgpu', { webgpu: false, wasmSimd: true, memoryGb: 16 }),
      makeWorker('w-no-simd', { webgpu: true, wasmSimd: false, memoryGb: 16 }),
      makeWorker('w-offline', { webgpu: true, wasmSimd: true, memoryGb: 16 }, 'offline')
    ];

    {
      const mock = createMockFetch({ workers });
      const { io, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(
        ['run', onnxPath, '--url', 'http://127.0.0.1:8765', '--json'],
        io
      );
      expect(stderr).toEqual([]);
      expect(code).toBe(0);
      const spec = JSON.parse(
        mock.requests.find((r) => r.pathname === '/api/jobs')!.bodyText!
      ) as JobSpec;
      // 2 eligible * 2 = 4 shards
      expect(spec.tasks).toHaveLength(4);
      expect(spec.tasks.map((t) => t.payload)).toEqual([
        expect.objectContaining({ shard: 0, totalShards: 4 }),
        expect.objectContaining({ shard: 1, totalShards: 4 }),
        expect.objectContaining({ shard: 2, totalShards: 4 }),
        expect.objectContaining({ shard: 3, totalShards: 4 })
      ]);
    }

    // Clamps lower bound to 1 when 0 eligible workers exist.
    {
      const mock = createMockFetch({ workers: [] });
      const { io, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(
        ['run', onnxPath, '--url', 'http://127.0.0.1:8765', '--json'],
        io
      );
      expect(stderr).toEqual([]);
      expect(code).toBe(0);
      const spec = JSON.parse(
        mock.requests.find((r) => r.pathname === '/api/jobs')!.bodyText!
      ) as JobSpec;
      expect(spec.tasks).toHaveLength(1);
    }

    // Clamps upper bound to 64 when > 32 eligible workers exist.
    {
      const mjsPath = path.join(dir, 'fan.mjs');
      writeFileSync(mjsPath, Buffer.from('export function run() { return 1; }'));
      const manyWorkers = Array.from({ length: 40 }, (_, i) => makeWorker(`w-${i}`));
      const mock = createMockFetch({ workers: manyWorkers });
      const { io, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(
        ['run', mjsPath, '--url', 'http://127.0.0.1:8765', '--json'],
        io
      );
      expect(stderr).toEqual([]);
      expect(code).toBe(0);
      const spec = JSON.parse(
        mock.requests.find((r) => r.pathname === '/api/jobs')!.bodyText!
      ) as JobSpec;
      expect(spec.tasks).toHaveLength(64);
    }
  });

  it('injects shard + totalShards and TABGRID_SHARD_INDEX/TABGRID_SHARD_COUNT env for --shards 4 on .py', async () => {
    const dir = createTempDir();
    const pyPath = path.join(dir, 'eval.py');
    writeFileSync(pyPath, Buffer.from('print("ok")'));

    const mock = createMockFetch();
    const { io, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
    const code = await runCli(
      [
        'run',
        pyPath,
        '--shards',
        '4',
        '--env',
        'OMP_NUM_THREADS=1',
        '--url',
        'http://127.0.0.1:8765',
        '--json'
      ],
      io
    );
    expect(stderr).toEqual([]);
    expect(code).toBe(0);

    const spec = JSON.parse(
      mock.requests.find((r) => r.pathname === '/api/jobs')!.bodyText!
    ) as JobSpec;
    expect(spec.tasks).toHaveLength(4);
    for (let i = 0; i < 4; i++) {
      expect(spec.tasks[i]!.payload).toMatchObject({
        command: 'python',
        args: ['eval.py'],
        scriptAsset: 'eval.py',
        shard: i,
        totalShards: 4,
        env: {
          OMP_NUM_THREADS: '1',
          TABGRID_SHARD_INDEX: String(i),
          TABGRID_SHARD_COUNT: '4'
        }
      });
    }
  });
});

describe('tabgrid run --dry-run-plan and --wait', () => {
  it('makes zero POST /api/assets or POST /api/jobs calls on --dry-run-plan and exits 0 when schedulable', async () => {
    const dir = createTempDir();
    const pyPath = path.join(dir, 'bench.py');
    const dataPath = path.join(dir, 'data.bin');
    const pyBuf = Buffer.from('print("bench")');
    const dataBuf = Buffer.from('binary-data');
    writeFileSync(pyPath, pyBuf);
    writeFileSync(dataPath, dataBuf);

    const mock = createMockFetch({
      planResult: {
        fifoMakespanMs: 3000,
        predictedMakespanMs: 1000,
        speedupRatio: 3.0,
        scheduledTaskCount: 2,
        unschedulableTaskKeys: [],
        workerAssignments: [
          { taskKey: 'shard-0', workerId: 'wrk-a', startMs: 0, endMs: 1000, durationMs: 1000 },
          { taskKey: 'shard-1', workerId: 'wrk-b', startMs: 0, endMs: 1000, durationMs: 1000 }
        ],
        stragglerHolds: [],
        computeTimeMs: 0.9
      }
    });

    const { io, stdout, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
    const code = await runCli(
      [
        'run',
        pyPath,
        '--asset',
        `dataset=${dataPath}`,
        '--shards',
        '2',
        '--dry-run-plan',
        '--url',
        'http://127.0.0.1:8765'
      ],
      io
    );

    expect(stderr).toEqual([]);
    expect(code).toBe(0);
    expect(mock.requests.some((r) => r.pathname === '/api/assets')).toBe(false);
    expect(mock.requests.some((r) => r.pathname === '/api/jobs')).toBe(false);

    const planReq = mock.requests.find((r) => r.pathname === '/api/scheduler/plan');
    expect(planReq).toBeDefined();
    const sent = JSON.parse(planReq!.bodyText!) as { job: JobSpec };
    expect(sent.job.defaultAssets).toEqual([
      {
        id: 'bench.py',
        url: `/api/assets/cas/${sha256Hex(pyBuf)}`,
        sha256: sha256Hex(pyBuf),
        sizeBytes: pyBuf.byteLength
      },
      {
        id: 'dataset',
        url: `/api/assets/cas/${sha256Hex(dataBuf)}`,
        sha256: sha256Hex(dataBuf),
        sizeBytes: dataBuf.byteLength
      }
    ]);

    const report = stdout.join('\n');
    expect(report).toContain('predicted=1.0s');
    expect(report).toContain('FIFO=3.0s');
    expect(report).toContain('speedup=3.00x');
    expect(report).toContain('wrk-a');
    expect(report).toContain('shard-0');
  });

  it('exits 1 and prints unschedulable warnings on --dry-run-plan when tasks are unschedulable (human and --json)', async () => {
    const dir = createTempDir();
    const wasmPath = path.join(dir, 'sim.wasm');
    writeFileSync(wasmPath, Buffer.from([0x00, 0x61, 0x73, 0x6d]));

    const unschedPlan: MakespanPlanResult = {
      fifoMakespanMs: 0,
      predictedMakespanMs: 0,
      speedupRatio: 1,
      scheduledTaskCount: 0,
      unschedulableTaskKeys: ['shard-0', 'shard-1'],
      workerAssignments: [],
      stragglerHolds: [],
      computeTimeMs: 0.4
    };

    {
      const mock = createMockFetch({ planResult: unschedPlan });
      const { io, stdout, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(
        [
          'run',
          wasmPath,
          '--shards',
          '2',
          '--dry-run-plan',
          '--url',
          'http://127.0.0.1:8765'
        ],
        io
      );
      expect(stderr).toEqual([]);
      expect(code).toBe(1);
      expect(mock.requests.some((r) => r.pathname === '/api/assets')).toBe(false);
      expect(mock.requests.some((r) => r.pathname === '/api/jobs')).toBe(false);
      const output = stdout.join('\n');
      expect(output).toContain('unschedulable');
      expect(output).toContain('shard-0, shard-1');
    }

    {
      const mock = createMockFetch({ planResult: unschedPlan });
      const { io, stdout, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(
        [
          'run',
          wasmPath,
          '--shards',
          '2',
          '--dry-run-plan',
          '--json',
          '--url',
          'http://127.0.0.1:8765'
        ],
        io
      );
      expect(stderr).toEqual([]);
      expect(code).toBe(1);
      const parsed = JSON.parse(stdout[0]!) as MakespanPlanResult;
      expect(parsed.unschedulableTaskKeys).toEqual(['shard-0', 'shard-1']);
    }
  });

  it('polls pollJobUntilTerminal when --wait is set and prints final status and results cleanly', async () => {
    const dir = createTempDir();
    const mjsPath = path.join(dir, 'map.mjs');
    writeFileSync(mjsPath, Buffer.from('export function run(p) { return p.shard * 10; }'));

    const now = Date.now();
    const runningJob: JobRecord = {
      id: 'job-mock-1',
      name: 'run:map.mjs',
      status: 'running',
      priority: 0,
      totalTasks: 2,
      pendingTasks: 0,
      leasedTasks: 2,
      completedTasks: 0,
      failedTasks: 0,
      cancelledTasks: 0,
      createdAt: now,
      updatedAt: now
    };
    const completedJob: JobRecord = {
      ...runningJob,
      status: 'completed',
      leasedTasks: 0,
      completedTasks: 2,
      finishedAt: now + 50
    };
    const completedTasks: TaskRecord[] = [0, 1].map((idx) => ({
      id: `t-${idx}`,
      jobId: 'job-mock-1',
      key: `shard-${idx}`,
      executor: 'js-module',
      payload: { shard: idx, totalShards: 2 },
      assets: [],
      status: 'completed',
      priority: 0,
      attempts: 1,
      maxAttempts: 3,
      timeoutMs: 300_000,
      progress: 1,
      result: { sum: idx * 10 },
      createdAt: now,
      updatedAt: now
    }));

    const mock = createMockFetch({
      pollStates: [
        { job: runningJob, tasks: completedTasks.map((t) => ({ ...t, status: 'leased' })) },
        { job: completedJob, tasks: completedTasks }
      ]
    });
    const { io, stdout, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
    const code = await runCli(
      [
        'run',
        mjsPath,
        '--shards',
        '2',
        '--wait',
        '--poll',
        '10',
        '--timeout',
        '5',
        '--url',
        'http://127.0.0.1:8765'
      ],
      io
    );

    expect(stderr).toEqual([]);
    expect(code).toBe(0);
    const out = stdout.join('\n');
    expect(out).toContain('Enqueued job job-mock-1');
    expect(out).toContain('finished with status "completed"');
    expect(out).toContain('shard-0 [completed]: {"sum":0}');
    expect(out).toContain('shard-1 [completed]: {"sum":10}');
  });
});

describe('tabgrid plan command and CLI validation', () => {
  it('reads job.json or stdin, calls POST /api/scheduler/plan, and prints plan table or --json', async () => {
    const dir = createTempDir();
    const jobFile = path.join(dir, 'job.json');
    const spec: JobSpec = {
      name: 'planned-job',
      tasks: [
        { key: 't-a', executor: 'wasm-kernel', entrypoint: 'k.wasm', payload: {} },
        { key: 't-b', executor: 'wasm-kernel', entrypoint: 'k.wasm', payload: {} }
      ]
    };
    writeFileSync(jobFile, JSON.stringify(spec));

    // 1. File input + human table output
    {
      const mock = createMockFetch({
        planResult: {
          fifoMakespanMs: 1600,
          predictedMakespanMs: 800,
          speedupRatio: 2.0,
          scheduledTaskCount: 2,
          unschedulableTaskKeys: [],
          workerAssignments: [
            { taskKey: 't-a', workerId: 'wrk-1', startMs: 0, endMs: 800, durationMs: 800 },
            { taskKey: 't-b', workerId: 'wrk-2', startMs: 0, endMs: 800, durationMs: 800 }
          ],
          stragglerHolds: [
            {
              taskKey: 't-b',
              workerId: 'wrk-slow',
              atMs: 0,
              myEtaMs: 4000,
              fastDrainTimeMs: 800,
              reason: 'straggler_hold_for_faster_pool'
            }
          ],
          computeTimeMs: 1.7
        }
      });
      const { io, stdout, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(['plan', jobFile, '--url', 'http://127.0.0.1:8765'], io);
      expect(stderr).toEqual([]);
      expect(code).toBe(0);
      const output = stdout.join('\n');
      expect(output).toContain('Makespan Plan');
      expect(output).toContain('predicted=800ms');
      expect(output).toContain('FIFO=1.6s');
      expect(output).toContain('speedup=2.00x');
      expect(output).toContain('wrk-1');
      expect(output).toContain('t-a');
      expect(output).toContain('Straggler holds (1)');
    }

    // 2. Stdin '-' + --json output + unschedulable exit 1
    {
      const mock = createMockFetch({
        planResult: {
          fifoMakespanMs: 0,
          predictedMakespanMs: 0,
          speedupRatio: 1,
          scheduledTaskCount: 0,
          unschedulableTaskKeys: ['t-a'],
          workerAssignments: [],
          stragglerHolds: [],
          computeTimeMs: 0.5
        }
      });
      const { io, stdout, stderr } = createCapturedIo({
        fetchFn: mock.fetchFn,
        readStdin: async () => JSON.stringify(spec)
      });
      const code = await runCli(
        ['plan', '-', '--json', '--url', 'http://127.0.0.1:8765'],
        io
      );
      expect(stderr).toEqual([]);
      expect(code).toBe(1);
      const parsed = JSON.parse(stdout[0]!) as MakespanPlanResult;
      expect(parsed.unschedulableTaskKeys).toEqual(['t-a']);
    }
  });

  it('registers run and plan in --help, validates flags, and rejects missing/invalid inputs', async () => {
    {
      const { io, stdout, stderr } = createCapturedIo();
      const code = await runCli(['--help', '--json'], io);
      expect(code).toBe(0);
      expect(stderr).toEqual([]);
      const parsed = JSON.parse(stdout[0]!) as { commands: string[] };
      expect(parsed.commands).toContain('run');
      expect(parsed.commands).toContain('plan');
    }

    {
      const { io, stdout } = createCapturedIo();
      const code = await runCli(['--help'], io);
      expect(code).toBe(0);
      const help = stdout.join('\n');
      expect(help).toContain('run <entrypoint>');
      expect(help).toContain('plan <file|->');
      expect(help).toContain('--dry-run-plan');
    }

    // Parse check for --dry-run-plan boolean + -- passthrough
    const parsedRun = parseCliArgs([
      'run',
      'train.py',
      '--dry-run-plan',
      '--asset',
      'a.bin',
      '--asset',
      'b.bin',
      '--',
      '--lr',
      '0.01'
    ]);
    expect(parsedRun.flags['dry-run-plan']).toBe(true);
    expect(parsedRun.flags.asset).toEqual(['a.bin', 'b.bin']);
    expect(parsedRun.passthroughArgs).toEqual(['--lr', '0.01']);

    // Missing entrypoint before --
    {
      const { io, stderr } = createCapturedIo();
      const code = await runCli(['run', '--', '--epochs', '5'], io);
      expect(code).toBe(1);
      expect(stderr[0]).toContain('run requires <entrypoint>');
    }

    // Unknown flag for run
    {
      const { io, stderr } = createCapturedIo();
      const code = await runCli(['run', 'script.py', '--bogus-flag=1'], io);
      expect(code).toBe(1);
      expect(stderr[0]).toContain('Unknown flag "--bogus-flag"');
    }

    // Unsupported extension
    {
      const dir = createTempDir();
      const badFile = path.join(dir, 'readme.txt');
      writeFileSync(badFile, 'hello');
      const { io, stderr } = createCapturedIo();
      const code = await runCli(['run', badFile], io);
      expect(code).toBe(1);
      expect(stderr[0]).toContain('Unsupported entrypoint extension');
    }

    // Invalid --shards / --profile / --env / missing plan file
    {
      const dir = createTempDir();
      const pyFile = path.join(dir, 's.py');
      writeFileSync(pyFile, 'pass');

      const badShards = createCapturedIo();
      expect(await runCli(['run', pyFile, '--shards', '0'], badShards.io)).toBe(1);
      expect(badShards.stderr[0]).toContain('--shards');

      const badProfile = createCapturedIo();
      expect(await runCli(['run', pyFile, '--profile', 'warp9'], badProfile.io)).toBe(1);
      expect(badProfile.stderr[0]).toContain('--profile');

      const badEnv = createCapturedIo();
      expect(await runCli(['run', pyFile, '--env', 'NO_EQUALS'], badEnv.io)).toBe(1);
      expect(badEnv.stderr[0]).toContain('--env');

      const missingPlan = createCapturedIo();
      expect(await runCli(['plan'], missingPlan.io)).toBe(1);
      expect(missingPlan.stderr[0]).toContain('plan requires <file.json | ->');
    }
  });

  it('validates parseRunAssetSpec POSIX vs URL classification, rejects unsafe asset IDs, deduplicates CAS uploads, rejects directories, and handles /api/scheduler/plan 404', async () => {
    // 1. POSIX existing paths vs coordinator /assets/ and /api/ URLs vs missing POSIX paths
    const posixWeights = path.resolve('/tmp/weights.bin');
    const posixJson = path.resolve('/home/user/data.json');
    const mockExists = (p: string) => p === posixWeights || p === posixJson;

    expect(parseRunAssetSpec('/tmp/weights.bin', mockExists)).toEqual({
      kind: 'file',
      id: 'weights.bin',
      filePath: '/tmp/weights.bin',
      isWasm: false
    });
    expect(parseRunAssetSpec('data=/home/user/data.json', mockExists)).toEqual({
      kind: 'file',
      id: 'data',
      filePath: '/home/user/data.json',
      isWasm: false
    });
    expect(parseRunAssetSpec('/assets/tokenizer.json', mockExists)).toEqual({
      kind: 'url',
      id: 'tokenizer.json',
      url: '/assets/tokenizer.json',
      isWasm: false
    });
    expect(parseRunAssetSpec('/api/assets/cas/abcdef', mockExists)).toEqual({
      kind: 'url',
      id: 'abcdef',
      url: '/api/assets/cas/abcdef',
      isWasm: false
    });
    expect(parseRunAssetSpec('/tmp/missing.bin', mockExists)).toEqual({
      kind: 'file',
      id: 'missing.bin',
      filePath: '/tmp/missing.bin',
      isWasm: false
    });

    // 2. Rejects unsafe asset IDs upfront
    for (const badSpec of [
      '../evil=weights.bin',
      'foo/bar=weights.bin',
      'foo\\bar=weights.bin',
      '.=weights.bin',
      'a..b=weights.bin',
      'bad\u0000id=weights.bin'
    ]) {
      expect(() => parseRunAssetSpec(badSpec, () => false)).toThrow(/Invalid --asset/i);
    }

    // 3. Rejects directory inputs cleanly instead of raw EISDIR
    const dir = createTempDir();
    const subDir = path.join(dir, 'fake.py');
    mkdirSync(subDir);
    const pyFile = path.join(dir, 'ok.py');
    writeFileSync(pyFile, 'print(1)\n');
    const assetDir = path.join(dir, 'asset-dir');
    mkdirSync(assetDir);

    {
      const { io, stderr } = createCapturedIo();
      expect(await runCli(['run', subDir], io)).toBe(1);
      expect(stderr[0]).toContain('not a regular file');
    }
    {
      const { io, stderr } = createCapturedIo();
      expect(await runCli(['run', pyFile, '--asset', `bad=${assetDir}`], io)).toBe(1);
      expect(stderr[0]).toContain('not a regular file');
    }

    // 4. Deduplicates CAS uploads by asset.id and sha256
    const sharedBuf = Buffer.from('shared-weights-bytes');
    const weightsA = path.join(dir, 'weights-a.bin');
    const weightsB = path.join(dir, 'weights-b.bin');
    writeFileSync(weightsA, sharedBuf);
    writeFileSync(weightsB, sharedBuf);
    {
      const mock = createMockFetch();
      const { io, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(
        [
          'run',
          pyFile,
          '--asset',
          `w1=${weightsA}`,
          '--asset',
          `w1=${weightsA}`,
          '--asset',
          `w2=${weightsB}`,
          '--asset',
          `dupentry=${pyFile}`,
          '--url',
          'http://127.0.0.1:8765',
          '--json'
        ],
        io
      );
      expect(stderr).toEqual([]);
      expect(code).toBe(0);
      const uploads = mock.requests.filter(
        (r) => r.pathname === '/api/assets' && r.method === 'POST'
      );
      // 1 for ok.py (dupentry reuses sha) + 1 for shared weights (w1 dup + w2 same sha reuse)
      expect(uploads).toHaveLength(2);
    }

    // 5. Helpful 404 message on /api/scheduler/plan for both run --dry-run-plan and plan
    {
      const mock = createMockFetch({ schedulerPlanStatus: 404 });
      const { io, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(
        ['run', pyFile, '--dry-run-plan', '--url', 'http://127.0.0.1:8765'],
        io
      );
      expect(code).toBe(1);
      expect(stderr[0]).toContain('/api/scheduler/plan');
      expect(stderr[0]).toContain('404');
    }
    {
      const jobJson = path.join(dir, 'job.json');
      writeFileSync(
        jobJson,
        JSON.stringify({
          name: 'p',
          tasks: [{ key: 't1', executor: 'js-module', entrypoint: '/a.mjs', payload: {} }]
        })
      );
      const mock = createMockFetch({ schedulerPlanStatus: 404 });
      const { io, stderr } = createCapturedIo({ fetchFn: mock.fetchFn });
      const code = await runCli(
        ['plan', jobJson, '--url', 'http://127.0.0.1:8765'],
        io
      );
      expect(code).toBe(1);
      expect(stderr[0]).toContain('/api/scheduler/plan');
      expect(stderr[0]).toContain('404');
    }
  });

  it('integrates with a real CoordinatorServer HTTP endpoint for run --dry-run-plan and tabgrid plan', async () => {
    const dir = createTempDir();
    const assetsDir = path.join(dir, 'cas-assets');
    mkdirSync(assetsDir, { recursive: true });

    async function startCoordinatorServer(opts: {
      dbPath: string;
      port: number;
      assetsDir: string;
    }): Promise<{ store: GridStore; server: CoordinatorServer; url: string }> {
      const store = new GridStore(opts.dbPath, { startupGraceMs: 0 });
      const server = createCoordinatorServer({
        store,
        assetsDir: opts.assetsDir,
        reaperIntervalMs: 0,
        sseKeepaliveMs: 0
      });
      const url = await server.start(opts.port, '127.0.0.1');
      return { store, server, url };
    }

    const coord = await startCoordinatorServer({
      dbPath: ':memory:',
      port: 0,
      assetsDir
    });

    try {
      coord.store.registerWorker({
        id: 'real-cmd-worker-1',
        name: 'real-cmd-worker-1',
        capabilities: {
          webgpu: false,
          shaderF16: false,
          maxBufferSize: 0,
          wasmSimd: true,
          cores: 8,
          memoryGb: 16,
          opfs: false,
          wakeLock: false,
          platform: 'linux',
          gpuVendor: '',
          gpuRenderer: '',
          commandExec: true,
          cpuGflops: 120,
          tags: ['python']
        }
      });

      const pyPath = path.join(dir, 'train_real.py');
      writeFileSync(pyPath, 'print("hello")\n');

      // 1. run --dry-run-plan against real HTTP server (returns { ok: true, plan } envelope)
      {
        const { io, stdout, stderr } = createCapturedIo();
        const code = await runCli(
          ['run', pyPath, '--dry-run-plan', '--url', coord.url, '--json'],
          io
        );
        expect(stderr).toEqual([]);
        expect(code).toBe(0);
        const plan = JSON.parse(stdout[0]!) as MakespanPlanResult;
        expect(plan.scheduledTaskCount).toBe(1);
        expect(plan.unschedulableTaskKeys).toEqual([]);
        expect(plan.workerAssignments[0]?.workerId).toBe('real-cmd-worker-1');
        // Dry run must not create jobs
        expect(coord.store.listJobs()).toHaveLength(0);
      }

      // 2. tabgrid plan <file> against real HTTP server
      const jobPath = path.join(dir, 'real-job.json');
      writeFileSync(
        jobPath,
        JSON.stringify({
          name: 'real-plan-job',
          tasks: [
            {
              key: 'k1',
              executor: 'command',
              payload: { command: 'python', args: ['train_real.py'] },
              requirements: { requireCommand: true }
            }
          ]
        })
      );
      {
        const { io, stdout, stderr } = createCapturedIo();
        const code = await runCli(['plan', jobPath, '--url', coord.url], io);
        expect(stderr).toEqual([]);
        expect(code).toBe(0);
        const out = stdout.join('\n');
        expect(out).toContain('Makespan Plan:');
        expect(out).toContain('real-cmd-worker-1');
        expect(out).toContain('k1');
      }
    } finally {
      await coord.server.stop();
      coord.store.close();
      await rm(assetsDir, { recursive: true, force: true });
    }
  });
});
