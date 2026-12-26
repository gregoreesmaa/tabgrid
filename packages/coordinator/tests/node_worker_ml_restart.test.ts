import { spawn } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, describe, expect, it } from 'vitest';
import { GridClient, type ExecutorContext } from '@tabgrid/engine';
import {
  TABGRID_RESTART_EXIT_CODE,
  validateCapabilities,
  type DeviceCapabilities,
  type JobRecord,
  type TaskRecord
} from '@tabgrid/protocol';
import {
  CommandExecutor,
  detectOnnxExecutionProviders,
  parseAppleSiliconInfo,
  parseCommandMetricsLine,
  parsePythonMlProbeOutput,
  probeAppleSiliconGpu,
  probeNodeCapabilities,
  probeNodeCapabilitiesAsync,
  runTerminalWorker,
  type OnnxRuntimeNodeModule
} from '../src/node_worker.js';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore, isCoordinatorGpuTask } from '../src/store.js';

interface TestHarness {
  store: GridStore;
  server: CoordinatorServer;
  url: string;
  cleanup(): Promise<void>;
}

const activeHarnesses: TestHarness[] = [];

async function createHarness(): Promise<TestHarness> {
  const store = new GridStore(':memory:');
  const server = createCoordinatorServer({
    store,
    reaperIntervalMs: 0
  });
  const url = await server.start(0, '127.0.0.1');
  const harness: TestHarness = {
    store,
    server,
    url,
    async cleanup() {
      await server.stop();
      store.close();
    }
  };
  activeHarnesses.push(harness);
  return harness;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForJobTerminal(
  url: string,
  jobId: string,
  timeoutMs = 10_000
): Promise<{ job: JobRecord; tasks: TaskRecord[] }> {
  const deadline = Date.now() + timeoutMs;
  while (true) {
    const res = await fetch(`${url}/api/jobs/${encodeURIComponent(jobId)}`);
    expect(res.ok).toBe(true);
    const data = (await res.json()) as { job: JobRecord; tasks: TaskRecord[] };
    if (
      data.job.status === 'completed' ||
      data.job.status === 'failed' ||
      data.job.status === 'cancelled'
    ) {
      return data;
    }
    if (Date.now() >= deadline) {
      throw new Error(`Timed out waiting for job ${jobId} (status=${data.job.status})`);
    }
    await sleep(25);
  }
}

function makeCaps(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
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
    tags: ['node-cli'],
    ...overrides
  };
}

function makeExecutorCtx(
  taskOverrides: Partial<TaskRecord> & { payload: Record<string, unknown> },
  opts: {
    signal?: AbortSignal;
    onProgress?: (progress: number, message?: string) => void;
    onGoal?: (goal: { progress?: number; unitsDone?: number; unitsTotal?: number }) => void;
  } = {}
): ExecutorContext {
  const now = Date.now();
  const task: TaskRecord = {
    id: taskOverrides.id ?? 'tsk-cmd-1',
    jobId: taskOverrides.jobId ?? 'job-cmd-1',
    key: taskOverrides.key ?? 'cmd-1',
    executor: taskOverrides.executor ?? 'command',
    payload: taskOverrides.payload,
    assets: taskOverrides.assets ?? [],
    status: 'leased',
    priority: 0,
    attempts: 1,
    maxAttempts: 1,
    timeoutMs: 30_000,
    progress: 0,
    createdAt: now,
    updatedAt: now
  };
  return {
    task,
    capabilities: probeNodeCapabilities({ runBenchmark: false }),
    fetchAsset: async () => new ArrayBuffer(0),
    reportProgress: (progress, message) => opts.onProgress?.(progress, message),
    reportGoal: (goal) => opts.onGoal?.(goal),
    signal: opts.signal ?? new AbortController().signal
  };
}

afterEach(async () => {
  while (activeHarnesses.length > 0) {
    await activeHarnesses.pop()!.cleanup();
  }
});

describe('Native ML, CUDA, and Apple Silicon capability probing', () => {
  it('parses Apple Silicon sysctl and system_profiler outputs and rejects Intel Macs', async () => {
    expect(parseAppleSiliconInfo('Apple M3 Max\n', '68719476736\n')).toEqual({
      name: 'Apple M3 Max',
      unifiedMemoryMb: 65536
    });

    expect(
      parseAppleSiliconInfo(
        'Apple processor',
        '',
        'Graphics/Displays:\n  Apple M2 Pro:\n    Chipset Model: Apple M2 Pro\n    Memory: 32 GB\n    Metal Support: Metal 3'
      )
    ).toEqual({
      name: 'Apple M2 Pro',
      unifiedMemoryMb: 32768
    });

    expect(
      parseAppleSiliconInfo('Intel(R) Core(TM) i9-9880H CPU @ 2.30GHz', '17179869184')
    ).toBeNull();
    expect(parseAppleSiliconInfo('')).toBeNull();

    // Non-darwin hosts short-circuit immediately.
    expect(await probeAppleSiliconGpu('linux')).toBeNull();
    expect(await probeAppleSiliconGpu('win32')).toBeNull();
  });

  it('parses Python ML probe output safely for pytorch, pytorch-cuda, pytorch-mps, and mlx', () => {
    expect(parsePythonMlProbeOutput('["pytorch", "pytorch-cuda"]\n')).toEqual({
      frameworks: ['pytorch', 'pytorch-cuda'],
      hasMlx: false
    });
    expect(
      parsePythonMlProbeOutput('["pytorch", "pytorch-mps", "mlx", "unknown-fw", "mlx"]')
    ).toEqual({
      frameworks: ['pytorch', 'pytorch-mps', 'mlx'],
      hasMlx: true
    });
    expect(parsePythonMlProbeOutput('')).toEqual({ frameworks: [], hasMlx: false });
    expect(parsePythonMlProbeOutput('not-json')).toEqual({ frameworks: [], hasMlx: false });
    expect(parsePythonMlProbeOutput('{"torch": true}')).toEqual({
      frameworks: [],
      hasMlx: false
    });
  });

  it('populates Apple Silicon Metal/MPS/MLX capabilities and CoreML ONNX provider', async () => {
    const probed = await probeNodeCapabilitiesAsync({
      runBenchmark: false,
      loadWebGpu: async () => null,
      loadOnnxRuntime: async () => null,
      probeNvidiaGpu: async () => null,
      probeAppleSiliconGpu: async () => ({
        name: 'Apple M3 Max',
        unifiedMemoryMb: 65536
      }),
      probePythonMlStack: async () => ({
        frameworks: ['pytorch', 'pytorch-mps', 'mlx'],
        hasMlx: true
      })
    });

    expect(validateCapabilities(probed.capabilities).ok).toBe(true);
    expect(probed.capabilities.gpuVendor).toBe('apple');
    expect(probed.capabilities.gpuRenderer).toBe('Apple M3 Max');
    expect(probed.capabilities.unifiedMemoryMb).toBe(65536);
    expect(probed.capabilities.nativeGpuBackends).toEqual(['metal', 'mps', 'mlx']);
    expect(probed.capabilities.mlFrameworks).toEqual(['pytorch', 'pytorch-mps', 'mlx']);
    expect(probed.capabilities.commandExec).toBe(false);
    expect(probed.capabilities.tags).toContain('apple-silicon');
    expect(probed.capabilities.tags).toContain('metal');
    expect(probed.capabilities.tags).toContain('mps');
    expect(probed.capabilities.tags).toContain('mlx');
    expect(probed.capabilities.tags).not.toContain('trusted-cmd');

    const mockOrt: OnnxRuntimeNodeModule = {
      listSupportedBackends: () => [{ name: 'coreml' }, { name: 'cpu' }]
    };
    expect(detectOnnxExecutionProviders(mockOrt, 'darwin', 'arm64')).toEqual({
      providers: ['coreml', 'cpu'],
      primaryBackend: 'coreml'
    });
    expect(detectOnnxExecutionProviders(mockOrt, 'darwin', 'x64')).toEqual({
      providers: ['coreml', 'cpu'],
      primaryBackend: 'coreml'
    });
  });

  it('populates NVIDIA CUDA nativeGpuBackends and pytorch-cuda mlFrameworks', async () => {
    const probed = await probeNodeCapabilitiesAsync({
      runBenchmark: false,
      allowTrustedCommands: true,
      loadWebGpu: async () => null,
      loadOnnxRuntime: async () => null,
      probeNvidiaGpu: async () => ({
        name: 'NVIDIA GeForce RTX 4080 SUPER',
        vramMb: 16376,
        driverVersion: '610.88'
      }),
      probeAppleSiliconGpu: async () => null,
      probePythonMlStack: async () => ({
        frameworks: ['pytorch', 'pytorch-cuda'],
        hasMlx: false
      })
    });

    expect(validateCapabilities(probed.capabilities).ok).toBe(true);
    expect(probed.capabilities.gpuVendor).toBe('nvidia');
    expect(probed.capabilities.gpuRenderer).toBe('NVIDIA GeForce RTX 4080 SUPER');
    expect(probed.capabilities.nativeGpuBackends).toEqual(['cuda']);
    expect(probed.capabilities.mlFrameworks).toEqual(['pytorch', 'pytorch-cuda']);
    expect(probed.capabilities.commandExec).toBe(true);
    expect(probed.capabilities.tags).toContain('cuda');
    expect(probed.capabilities.tags).toContain('trusted-cmd');
  });

  it('auto-defaults gpuConcurrency = 1 whenever Apple Silicon metal/mps or CUDA is detected', async () => {
    const harness = await createHarness();
    const lines: string[] = [];
    const controller = new AbortController();

    const workerPromise = runTerminalWorker({
      url: harness.url,
      workerId: 'term-apple-1',
      name: 'mac-studio',
      concurrency: 4,
      runBenchmark: false,
      json: true,
      signal: controller.signal,
      pollMinBackoffMs: 25,
      pollMaxBackoffMs: 50,
      loadWebGpu: async () => null,
      loadOnnxRuntime: async () => null,
      probeNvidiaGpu: async () => null,
      probeAppleSiliconGpu: async () => ({
        name: 'Apple M2 Ultra',
        unifiedMemoryMb: 131072
      }),
      probePythonMlStack: async () => ({
        frameworks: ['pytorch', 'pytorch-mps', 'mlx'],
        hasMlx: true
      }),
      stdout: (line) => lines.push(line)
    });

    const deadline = Date.now() + 5_000;
    while (!lines.some((l) => l.includes('"subscribed"')) && Date.now() < deadline) {
      await sleep(20);
    }

    controller.abort();
    await workerPromise;

    const subEvent = lines
      .map((l) => JSON.parse(l) as { event: string; gpuConcurrency?: number })
      .find((e) => e.event === 'subscribed');
    expect(subEvent?.gpuConcurrency).toBe(1);

    const registered = harness.store.getWorker('term-apple-1');
    expect(registered?.capabilities.nativeGpuBackends).toEqual(['metal', 'mps', 'mlx']);
    expect(registered?.capabilities.unifiedMemoryMb).toBe(131072);
  });
});

describe('CommandExecutor and Cloudflare Access headers', () => {
  it('parses standard training metrics and custom metricPattern lines', () => {
    expect(parseCommandMetricsLine('epoch=1 step=5/10 loss=0.42 lr=3e-4')).toEqual({
      progress: 0.5,
      step: 5,
      totalSteps: 10,
      metrics: { step: 5, totalSteps: 10, loss: 0.42, lr: 0.0003 }
    });
    expect(parseCommandMetricsLine('step 3/4 progress=75%')).toEqual({
      progress: 0.75,
      step: 3,
      totalSteps: 4,
      metrics: { step: 3, totalSteps: 4, progress: 0.75 }
    });
    expect(
      parseCommandMetricsLine('iter=8/16 custom_loss=0.125', 'iter=(?<step>\\d+)/(?<total>\\d+).*custom_loss=(?<custom_loss>[0-9.]+)')
    ).toEqual({
      progress: 0.5,
      step: 8,
      totalSteps: 16,
      metrics: { step: 8, total: 16, custom_loss: 0.125 }
    });
  });

  it('is disabled by default and rejects execution unless explicitly enabled', async () => {
    const exec = new CommandExecutor();
    await expect(
      exec.execute(
        makeExecutorCtx({
          payload: { command: process.execPath, args: ['-e', 'console.log("hi")'] }
        })
      )
    ).rejects.toThrow(/disabled by default/i);
  });

  it('executes node -e training script, reports live progress/metrics, enforces allowlist, and handles abort', async () => {
    const exec = new CommandExecutor({
      enabled: true,
      allowedCommandPrefixes: ['node'],
      sigkillGraceMs: 250
    });

    const progressUpdates: Array<{ progress: number; message?: string }> = [];
    const result = await exec.execute(
      makeExecutorCtx(
        {
          payload: {
            command: process.execPath,
            args: [
              '-e',
              [
                'console.log("step=5/10 loss=0.42 lr=0.001");',
                'console.error("step=10/10 loss=0.11");'
              ].join('\n')
            ]
          }
        },
        {
          onProgress: (progress, message) => {
            progressUpdates.push({ progress, message });
          }
        }
      )
    );

    expect(result.exitCode).toBe(0);
    expect(result.stdoutTail).toContain('step=5/10 loss=0.42');
    expect(result.stderrTail).toContain('step=10/10 loss=0.11');
    expect(result.durationMs).toBeGreaterThanOrEqual(0);
    expect(result.lastMetrics).toEqual({
      step: 10,
      totalSteps: 10,
      loss: 0.11,
      lr: 0.001
    });
    expect(progressUpdates.length).toBeGreaterThanOrEqual(2);
    expect(progressUpdates[0]?.progress).toBeCloseTo(0.5, 5);
    expect(progressUpdates[0]?.message).toContain('loss=0.42');
    expect(progressUpdates[progressUpdates.length - 1]?.progress).toBeCloseTo(1, 5);

    // Enforces allowedCommandPrefixes basename check.
    await expect(
      exec.execute(
        makeExecutorCtx({
          payload: { command: '/usr/bin/python3', args: ['-c', 'print(1)'] }
        })
      )
    ).rejects.toThrow(/allowedCommandPrefixes/i);

    // Handles AbortSignal cleanly by killing child process.
    const ac = new AbortController();
    const abortPromise = exec.execute(
      makeExecutorCtx(
        {
          payload: {
            command: process.execPath,
            args: ['-e', 'setInterval(() => {}, 1000);']
          }
        },
        { signal: ac.signal }
      )
    );
    setTimeout(() => ac.abort(new Error('abort command test')), 60);
    await expect(abortPromise).rejects.toThrow(/abort command test/i);
  });

  it('passes CF-Access-Client-Id and CF-Access-Client-Secret on HTTP and SSE requests', async () => {
    const harness = await createHarness();
    const seenCfHeaders: Array<{ url: string; id: string | null; secret: string | null }> = [];
    const origFetch = globalThis.fetch;

    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const urlStr = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      const headers = new Headers(
        init?.headers ?? (input instanceof Request ? input.headers : undefined)
      );
      if (urlStr.startsWith(harness.url)) {
        seenCfHeaders.push({
          url: urlStr,
          id: headers.get('cf-access-client-id'),
          secret: headers.get('cf-access-client-secret')
        });
      }
      return origFetch(input, init);
    }) as typeof fetch;

    const controller = new AbortController();
    try {
      const workerPromise = runTerminalWorker({
        url: harness.url,
        workerId: 'term-cf-1',
        name: 'cf-box',
        cfAccessClientId: 'cf-id-123',
        cfAccessClientSecret: 'cf-secret-456',
        runBenchmark: false,
        json: true,
        signal: controller.signal,
        pollMinBackoffMs: 25,
        pollMaxBackoffMs: 50,
        loadWebGpu: async () => null,
        loadOnnxRuntime: async () => null,
        probeNvidiaGpu: async () => null,
        probeAppleSiliconGpu: async () => null,
        probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
        stdout: () => {}
      });

      const deadline = Date.now() + 5_000;
      while (
        !seenCfHeaders.some((h) => h.url.endsWith('/api/events')) &&
        Date.now() < deadline
      ) {
        await sleep(20);
      }

      controller.abort();
      await workerPromise;

      const regReq = seenCfHeaders.find((h) => h.url.endsWith('/api/workers/register'));
      expect(regReq).toBeDefined();
      expect(regReq?.id).toBe('cf-id-123');
      expect(regReq?.secret).toBe('cf-secret-456');

      const sseReq = seenCfHeaders.find((h) => h.url.endsWith('/api/events'));
      expect(sseReq).toBeDefined();
      expect(sseReq?.id).toBe('cf-id-123');
      expect(sseReq?.secret).toBe('cf-secret-456');
    } finally {
      globalThis.fetch = origFetch;
    }
  });
});

describe('store.ts requireCommand, requireNativeGpu, and isGpuTask matching', () => {
  it('enforces requireCommand and requireNativeGpu and treats GPU command tasks as GPU lane tasks', () => {
    // Verify isCoordinatorGpuTask classifies command tasks with requireNativeGpu or cuda/mps/mlx tags.
    expect(isCoordinatorGpuTask({ executor: 'command' })).toBe(false);
    expect(
      isCoordinatorGpuTask({
        executor: 'command',
        requirements: { requireCommand: true }
      })
    ).toBe(false);
    expect(
      isCoordinatorGpuTask({
        executor: 'command',
        requirements: { requireCommand: true, requireNativeGpu: true }
      })
    ).toBe(true);
    expect(
      isCoordinatorGpuTask({
        executor: 'command',
        requirements: { requireCommand: true, tags: ['cuda'] }
      })
    ).toBe(true);
    expect(
      isCoordinatorGpuTask({
        executor: 'command',
        requirements: { requireCommand: true, tags: ['mps'] }
      })
    ).toBe(true);
    expect(
      isCoordinatorGpuTask({
        executor: 'command',
        requirements: { requireCommand: true, tags: ['mlx'] }
      })
    ).toBe(true);

    const store = new GridStore(':memory:');
    try {
      const plainWorker = store.registerWorker({
        id: 'w-plain',
        capabilities: makeCaps({ commandExec: false })
      });
      const cmdOnlyWorker = store.registerWorker({
        id: 'w-cmd-cpu',
        capabilities: makeCaps({ commandExec: true, tags: ['node-cli', 'trusted-cmd'] })
      });
      const nativeGpuNoCmdWorker = store.registerWorker({
        id: 'w-gpu-nocmd',
        capabilities: makeCaps({
          commandExec: false,
          nativeGpuBackends: ['cuda'],
          tags: ['node-cli', 'cuda']
        })
      });
      const nativeGpuCmdWorker = store.registerWorker({
        id: 'w-gpu-cmd',
        capabilities: makeCaps({
          commandExec: true,
          nativeGpuBackends: ['metal', 'mps', 'mlx'],
          tags: ['node-cli', 'trusted-cmd', 'metal', 'mps', 'mlx']
        })
      });

      store.createJob({
        name: 'cmd-gpu-matching',
        tasks: [
          {
            id: 't-cmd-gpu',
            executor: 'js-module',
            payload: { command: 'python3', args: ['train.py'] },
            requirements: { requireCommand: true, requireNativeGpu: true },
            priority: 10
          },
          {
            id: 't-cmd-mps-tag',
            executor: 'js-module',
            payload: { command: 'python3', args: ['eval_mps.py'] },
            requirements: { requireCommand: true, tags: ['mps'] },
            priority: 8
          },
          {
            id: 't-cmd-mlx-tag',
            executor: 'js-module',
            payload: { command: 'python3', args: ['eval_mlx.py'] },
            requirements: { requireCommand: true, tags: ['mlx'] },
            priority: 6
          },
          {
            id: 't-cmd-cpu',
            executor: 'js-module',
            payload: { command: 'node', args: ['prep.js'] },
            requirements: { requireCommand: true },
            priority: 1
          },
          {
            id: 't-native-gpu-only',
            executor: 'onnx-runtime',
            payload: { modelUrl: 'https://example.com/m.onnx', inputs: {} },
            requirements: { requireNativeGpu: true },
            priority: 2
          }
        ]
      });

      // Plain worker cannot claim requireCommand or requireNativeGpu tasks.
      expect(store.claimTask(plainWorker.id)).toBeNull();

      // Command-only worker skips GPU/native-GPU tasks and claims t-cmd-cpu.
      expect(store.claimTask(cmdOnlyWorker.id)?.task.id).toBe('t-cmd-cpu');

      // Native-GPU worker without commandExec skips requireCommand tasks and claims t-native-gpu-only.
      expect(store.claimTask(nativeGpuNoCmdWorker.id)?.task.id).toBe('t-native-gpu-only');

      // When allowGpu is false on a GPU+command worker, GPU tasks (requireNativeGpu, mps, mlx)
      // are all excluded, including via preferredTaskId.
      expect(
        store.claimTask(nativeGpuCmdWorker.id, {
          allowGpu: false,
          preferredTaskId: 't-cmd-gpu'
        })
      ).toBeNull();
      expect(store.claimTask(nativeGpuCmdWorker.id, { allowGpu: false })).toBeNull();

      // With allowGpu enabled, nativeGpuCmdWorker claims all three GPU tasks in priority order.
      expect(store.claimTask(nativeGpuCmdWorker.id)?.task.id).toBe('t-cmd-gpu');
      expect(
        store.claimTask(nativeGpuCmdWorker.id, { allowConcurrent: true })?.task.id
      ).toBe('t-cmd-mps-tag');
      expect(
        store.claimTask(nativeGpuCmdWorker.id, { allowConcurrent: true })?.task.id
      ).toBe('t-cmd-mlx-tag');
    } finally {
      store.close();
    }
  });
});

describe('Graceful remote restart (TABGRID_RESTART_EXIT_CODE = 75)', () => {
  it('drains in-flight task, deregisters cleanly, and returns exit code 75 on matching worker.reload', async () => {
    const assetsDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-reload-drain-'));
    const store = new GridStore(':memory:');
    const server = createCoordinatorServer({
      store,
      assetsDir,
      reaperIntervalMs: 0
    });
    const url = await server.start(0, '127.0.0.1');

    try {
      await writeFile(
        path.join(assetsDir, 'slow_task.mjs'),
        'export async function run(payload) { await new Promise((r) => setTimeout(r, 180)); return { ok: true, tag: payload.tag }; }\n',
        'utf8'
      );

      const admin = new GridClient(url);
      // Enqueue a js-module task that takes 180ms to finish, plus a second task
      // that must NOT be claimed once worker.reload arrives.
      const created = await admin.createJob({
        name: 'reload-drain-job',
        tasks: [
          {
            key: 'inflight-task',
            executor: 'js-module',
            entrypoint: '/assets/slow_task.mjs',
            payload: { tag: 'drained' }
          },
          {
            key: 'queued-after-reload',
            executor: 'builtin-demo',
            payload: { demo: 'prime-sieve', start: 2, end: 20 }
          }
        ]
      });

      const lines: string[] = [];
      const workerPromise = runTerminalWorker({
        url,
        workerId: 'term-reload-drain-1',
        name: 'reload-drain-box',
        runBenchmark: false,
        json: true,
        pollMinBackoffMs: 20,
        pollMaxBackoffMs: 40,
        loadWebGpu: async () => null,
        loadOnnxRuntime: async () => null,
        probeNvidiaGpu: async () => null,
        probeAppleSiliconGpu: async () => null,
        probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
        stdout: (line) => lines.push(line)
      });

      // Wait until the first task is actively leased before sending reload.
      const leaseDeadline = Date.now() + 5_000;
      while (Date.now() < leaseDeadline) {
        const task = store.getTask(created.tasks[0]!.id);
        if (task?.status === 'leased') {
          break;
        }
        await sleep(15);
      }

      // Non-matching worker.reload must be ignored.
      const otherReloadRes = await fetch(`${url}/api/workers/reload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ workerId: 'some-other-worker', reason: 'ignore' })
      });
      expect(otherReloadRes.status).toBe(200);

      // Trigger reload for this worker while task 1 is in flight.
      const reloadRes = await fetch(`${url}/api/workers/reload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ workerId: 'term-reload-drain-1', reason: 'upgrade' })
      });
      expect(reloadRes.status).toBe(200);

      const exitCode = await workerPromise;
      expect(exitCode).toBe(TABGRID_RESTART_EXIT_CODE);
      expect(exitCode).toBe(75);

      // In-flight task completed cleanly, second task stayed pending (not claimed during drain).
      const t1 = store.getTask(created.tasks[0]!.id);
      const t2 = store.getTask(created.tasks[1]!.id);
      expect(t1?.status).toBe('completed');
      expect(t1?.result).toEqual({ ok: true, tag: 'drained' });
      expect(t2?.status).toBe('pending');

      // Worker deregistered cleanly.
      expect(store.getWorker('term-reload-drain-1')?.status).toBe('offline');
    } finally {
      await server.stop();
      store.close();
      await rm(assetsDir, { recursive: true, force: true });
    }
  });

  it('triggers graceful exit code 75 when SSE snapshot reports a buildVersion mismatch', async () => {
    const harness = await createHarness();
    const origFetch = globalThis.fetch;

    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const urlStr = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
      if (urlStr.endsWith('/api/events')) {
        const enc = new TextEncoder();
        const body = new ReadableStream<Uint8Array>({
          start(stream) {
            stream.enqueue(
              enc.encode(
                `event: snapshot\ndata: ${JSON.stringify({
                  type: 'snapshot',
                  timestamp: Date.now(),
                  data: { buildVersion: 'v1.0.0' }
                })}\n\n`
              )
            );
            setTimeout(() => {
              try {
                stream.enqueue(
                  enc.encode(
                    `event: snapshot\ndata: ${JSON.stringify({
                      type: 'snapshot',
                      timestamp: Date.now(),
                      data: { buildVersion: 'v2.0.0' }
                    })}\n\n`
                  )
                );
              } catch {
                // Stream closed.
              }
            }, 50);
          }
        });
        return new Response(body, {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' }
        });
      }
      return origFetch(input, init);
    }) as typeof fetch;

    try {
      const exitCode = await runTerminalWorker({
        url: harness.url,
        workerId: 'term-bv-1',
        name: 'bv-box',
        runBenchmark: false,
        json: true,
        pollMinBackoffMs: 50,
        pollMaxBackoffMs: 100,
        loadWebGpu: async () => null,
        loadOnnxRuntime: async () => null,
        probeNvidiaGpu: async () => null,
        probeAppleSiliconGpu: async () => null,
        probePythonMlStack: async () => ({ frameworks: [], hasMlx: false }),
        stdout: () => {}
      });

      expect(exitCode).toBe(TABGRID_RESTART_EXIT_CODE);
      expect(harness.store.getWorker('term-bv-1')?.status).toBe('offline');
    } finally {
      globalThis.fetch = origFetch;
    }
  });

  it('exits join_standalone process with exit code 75 on worker.reload', async () => {
    const harness = await createHarness();
    const thisDir = path.dirname(fileURLToPath(import.meta.url));
    const bundlePath = path.resolve(thisDir, '..', 'dist', 'join-bundle.mjs');

    const child = spawn(
      process.execPath,
      [
        bundlePath,
        '--url',
        harness.url,
        '--name',
        'standalone-reload-test',
        '--no-benchmark',
        '--allow-trusted-commands',
        '--json'
      ],
      { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true }
    );

    let stdout = '';
    let stderr = '';
    child.stdout?.on('data', (chunk: Buffer | string) => {
      stdout += chunk.toString();
    });
    child.stderr?.on('data', (chunk: Buffer | string) => {
      stderr += chunk.toString();
    });

    const exitPromise = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>(
      (resolve, reject) => {
        child.once('error', reject);
        child.once('exit', (code, signal) => resolve({ code, signal }));
      }
    );

    try {
      // Wait for standalone worker to subscribe and appear in store with commandExec=true.
      const subDeadline = Date.now() + 8_000;
      let workerId: string | undefined;
      while (Date.now() < subDeadline) {
        const workers = harness.store.listWorkers();
        const found = workers.find((w) => w.name === 'standalone-reload-test' && w.status === 'online');
        if (found && harness.server.broker.clientCount >= 1) {
          workerId = found.id;
          expect(found.capabilities.commandExec).toBe(true);
          expect(found.capabilities.tags).toContain('trusted-cmd');
          break;
        }
        await sleep(25);
      }
      expect(workerId).toBeDefined();

      const reloadRes = await fetch(`${harness.url}/api/workers/reload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ workerId, reason: 'standalone-restart' })
      });
      expect(reloadRes.status).toBe(200);

      const exitResult = await Promise.race([
        exitPromise,
        sleep(8_000).then(() => {
          throw new Error(`Timed out waiting for join-bundle exit (stdout=${stdout}, stderr=${stderr})`);
        })
      ]);

      expect(exitResult.code).toBe(TABGRID_RESTART_EXIT_CODE);
      expect(harness.store.getWorker(workerId!)?.status).toBe('offline');
    } finally {
      if (child.exitCode === null) {
        child.kill('SIGKILL');
      }
    }
  });
});
