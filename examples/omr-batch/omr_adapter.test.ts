import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';
import { describe, expect, it, vi } from 'vitest';
import { validateJobSpec } from '../../packages/protocol/src/index.js';
import {
  buildOmrJobSpec,
} from './generate_omr_job.mjs';
import {
  createOmrTaskRunner,
  type OmrDeviceCapabilities,
  type OmrExecutorContext,
} from './omr_task_module.js';

const execFileAsync = promisify(execFile);
const THIS_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(THIS_DIR, '..', '..');
const GENERATOR_SCRIPT = path.join(THIS_DIR, 'generate_omr_job.mjs');

function makeCaps(overrides: Partial<OmrDeviceCapabilities> = {}): OmrDeviceCapabilities {
  return {
    webgpu: true,
    shaderF16: true,
    maxBufferSize: 1024 * 1024 * 1024,
    wasmSimd: true,
    cores: 8,
    memoryGb: 16,
    opfs: true,
    wakeLock: true,
    platform: 'macos',
    gpuVendor: 'apple',
    gpuRenderer: 'apple-m3',
    tags: [],
    ...overrides,
  };
}

function makeCtx(overrides: Partial<OmrExecutorContext> = {}): OmrExecutorContext {
  const controller = new AbortController();
  return {
    task: {
      id: 'tsk_test_1',
      jobId: 'job_test_1',
      key: 'page-0001',
      assets: [
        {
          id: 'omr-model-webgpu-int4',
          url: 'http://coordinator.local:8765/assets/omr/models/uniomr-webgpu-int4.onnx',
          sizeBytes: 90177536,
        },
        {
          id: 'omr-model-wasm-int8',
          url: 'http://coordinator.local:8765/assets/omr/models/uniomr-wasm-int8.onnx',
          sizeBytes: 147849216,
        },
        {
          id: 'page-image',
          url: 'http://coordinator.local:8765/assets/omr/pages/page-0001.png',
        },
      ],
      payload: {},
    },
    capabilities: makeCaps(),
    fetchAsset: vi.fn(async (ref) => {
      const id = typeof ref === 'string' ? ref : ref.id;
      return new TextEncoder().encode(`bytes:${id}`).buffer;
    }),
    reportProgress: vi.fn(),
    signal: controller.signal,
    ...overrides,
  };
}

async function collectFilesRecursive(dir: string): Promise<string[]> {
  const entries = await readdir(dir, { withFileTypes: true });
  const files: string[] = [];
  for (const entry of entries) {
    if (entry.name === 'node_modules' || entry.name === 'dist' || entry.name === '.git') {
      continue;
    }
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      files.push(...(await collectFilesRecursive(full)));
    } else if (entry.isFile()) {
      files.push(full);
    }
  }
  return files;
}

describe('example TabGrid JobSpec files', () => {
  it('validates omr-eval-job.example.json with validateJobSpec()', async () => {
    const raw = await readFile(path.join(THIS_DIR, 'omr-eval-job.example.json'), 'utf8');
    const parsed = JSON.parse(raw) as unknown;
    const res = validateJobSpec(parsed);
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.value.defaultRequirements?.webgpu).toBe(true);
      expect(res.value.defaultAssets?.[0]?.id).toBe('omr-model-webgpu-int4');
      expect(res.value.tasks.length).toBeGreaterThan(0);
      expect(res.value.tasks.every((t) => t.executor === 'js-module')).toBe(true);
    }
    // Ensure placeholder hostnames only (no private IPv4 literals).
    expect(raw).not.toMatch(/\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+/);
  });

  it('validates rism-pseudo-job.example.json with validateJobSpec()', async () => {
    const raw = await readFile(path.join(THIS_DIR, 'rism-pseudo-job.example.json'), 'utf8');
    const parsed = JSON.parse(raw) as unknown;
    const res = validateJobSpec(parsed);
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.value.defaultRequirements?.wasmSimd).toBe(true);
      expect(res.value.defaultAssets?.[0]?.id).toBe('omr-model-wasm-int8');
      expect(res.value.tasks.length).toBeGreaterThan(0);
      expect(res.value.tasks.every((t) => t.executor === 'js-module')).toBe(true);
    }
    expect(raw).not.toMatch(/\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+/);
  });
});

describe('generate_omr_job.mjs', () => {
  it('converts a JSONL manifest into a valid WebGPU JobSpec', async () => {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-omr-gen-'));
    try {
      const manifestPath = path.join(tmpDir, 'pages.jsonl');
      const outPath = path.join(tmpDir, 'job.json');
      await writeFile(
        manifestPath,
        [
          JSON.stringify({ pageId: 'p01', image: 'omr/pages/p01.png' }),
          JSON.stringify({
            pageId: 'p02',
            imageUrl: 'http://coordinator.local:8765/assets/omr/pages/p02.png',
            sha256: 'abc123',
            decodeFlags: { emit_musicxml: true },
          }),
        ].join('\n') + '\n',
        'utf8',
      );

      await execFileAsync(process.execPath, [
        GENERATOR_SCRIPT,
        '--manifest',
        manifestPath,
        '--name',
        'sample-eval',
        '--assets-base-url',
        'http://coordinator.local:8765/assets',
        '--require-webgpu',
        '--min-gpu-gflops',
        '750',
        '--tag',
        'eval,gpu',
        '--out',
        outPath,
      ]);

      const raw = await readFile(outPath, 'utf8');
      const validated = validateJobSpec(JSON.parse(raw) as unknown);
      expect(validated.ok).toBe(true);
      if (!validated.ok) return;

      expect(validated.value.name).toBe('sample-eval');
      expect(validated.value.defaultRequirements).toEqual({
        webgpu: true,
        minGpuGflops: 750,
        tags: ['eval', 'gpu'],
      });
      expect(validated.value.defaultAssets?.[0]?.id).toBe('omr-model-webgpu-int4');
      expect(validated.value.tasks).toHaveLength(2);
      expect(validated.value.tasks[0]?.assets?.[0]?.url).toBe(
        'http://coordinator.local:8765/assets/omr/pages/p01.png',
      );
      expect(validated.value.tasks[1]?.assets?.[0]?.sha256).toBe('abc123');
      expect(
        (validated.value.tasks[1]?.payload.decodeFlags as Record<string, unknown>)
          .emit_musicxml,
      ).toBe(true);
    } finally {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('converts a JSON array manifest to stdout with WASM defaults', async () => {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-omr-gen-wasm-'));
    try {
      const manifestPath = path.join(tmpDir, 'pages.json');
      await writeFile(
        manifestPath,
        JSON.stringify([{ id: 'folio-1', path: 'omr/pages/folio-1.jpg' }]),
        'utf8',
      );

      const { stdout } = await execFileAsync(process.execPath, [
        GENERATOR_SCRIPT,
        '--manifest',
        manifestPath,
        '--name',
        'sample-wasm',
        '--assets-base-url',
        'http://coordinator.local:8765/assets/',
        '--require-wasm-simd',
        '--min-cores',
        '4',
      ]);

      const validated = validateJobSpec(JSON.parse(stdout) as unknown);
      expect(validated.ok).toBe(true);
      if (!validated.ok) return;

      expect(validated.value.defaultAssets?.[0]?.id).toBe('omr-model-wasm-int8');
      expect(validated.value.defaultRequirements).toEqual({
        wasmSimd: true,
        minCores: 4,
      });
      expect(validated.value.tasks[0]?.payload.preferredBackend).toBe('wasm');
    } finally {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('hashes resolved URLs into default cacheKeys, derives GPU defaults from f16/minGpuGflops, and rejects duplicate pageIds or protocol-relative URLs', () => {
    const jobA = buildOmrJobSpec([{ pageId: 'p1', image: 'pages/p1.png' }], {
      name: 'job-a',
      assetsBaseUrl: 'http://host-a.local:8765/assets',
      requireF16: true,
    });
    const jobB = buildOmrJobSpec([{ pageId: 'p1', image: 'pages/p1.png' }], {
      name: 'job-b',
      assetsBaseUrl: 'http://host-b.local:8765/assets',
      minGpuGflops: 500,
    });

    expect(jobA.defaultAssets?.[0]?.id).toBe('omr-model-webgpu-int4');
    expect(jobA.tasks[0]?.payload.preferredBackend).toBe('webgpu');
    expect(jobB.defaultAssets?.[0]?.id).toBe('omr-model-webgpu-int4');
    expect(jobB.tasks[0]?.payload.preferredBackend).toBe('webgpu');

    expect(jobA.tasks[0]?.assets?.[0]?.cacheKey).not.toBe(
      jobB.tasks[0]?.assets?.[0]?.cacheKey,
    );
    expect(jobA.defaultAssets?.[0]?.cacheKey).not.toBe(
      jobB.defaultAssets?.[0]?.cacheKey,
    );

    expect(() =>
      buildOmrJobSpec(
        [
          { pageId: 'dup', image: 'a.png' },
          { pageId: 'dup', image: 'b.png' },
        ],
        { name: 'dup-job', assetsBaseUrl: 'http://host.local/assets' },
      ),
    ).toThrow(/Duplicate pageId/);

    expect(() =>
      buildOmrJobSpec([{ pageId: 'p1', image: '//evil.example/a.png' }], {
        name: 'proto-rel',
        assetsBaseUrl: 'http://host.local/assets',
      }),
    ).toThrow(/Protocol-relative/);

    expect(() =>
      buildOmrJobSpec([{ pageId: 'p1', image: 'a.png' }], {
        name: 'bad-scheme',
        assetsBaseUrl: 'file:///tmp/assets',
      }),
    ).toThrow(/http: or https:/);

    expect(() =>
      buildOmrJobSpec([{ pageId: 'p1', image: 'a.png' }], {
        name: 'js-scheme',
        assetsBaseUrl: 'javascript:alert(1)',
      }),
    ).toThrow(/http: or https:/);

    expect(() =>
      buildOmrJobSpec([{ pageId: 'p1', image: 'a.png' }], {
        name: 'query-base',
        assetsBaseUrl: 'http://host.local/assets?token=1',
      }),
    ).toThrow(/query|fragment/i);
    expect(() =>
      buildOmrJobSpec([{ pageId: 'p1', image: 'a.png' }], {
        name: 'hash-base',
        assetsBaseUrl: 'http://host.local/assets#frag',
      }),
    ).toThrow(/query|fragment/i);
    expect(() =>
      buildOmrJobSpec([{ pageId: 'p1', image: 'a.png' }], {
        name: 'empty-query-base',
        assetsBaseUrl: 'http://host.local/assets?',
      }),
    ).toThrow(/query|fragment/i);

    for (const badImage of [
      'javascript:alert(1)',
      'data:image/png;base64,AAAA',
      'file:///etc/passwd',
      'pages/bad\\path.png',
      'pages/bad\npath.png',
      'pages/has space.png',
      'http://[invalid',
    ]) {
      expect(() =>
        buildOmrJobSpec([{ pageId: 'p1', image: badImage }], {
          name: 'bad-image-url',
          assetsBaseUrl: 'http://host.local/assets',
        }),
      ).toThrow();
    }

    for (const badUrl of [
      'javascript:alert(1)',
      'data:text/javascript,alert(1)',
      'file:///etc/passwd',
      '//evil.example/mod.js',
      '/\\evil.example/mod.js',
      'relative/mod.js',
    ]) {
      expect(() =>
        buildOmrJobSpec([{ pageId: 'p1', image: 'a.png' }], {
          name: 'bad-entry',
          assetsBaseUrl: 'http://host.local/assets',
          entrypoint: badUrl,
        }),
      ).toThrow(/entrypoint/i);
      expect(() =>
        buildOmrJobSpec([{ pageId: 'p1', image: 'a.png' }], {
          name: 'bad-runtime',
          assetsBaseUrl: 'http://host.local/assets',
          runtimeUrl: badUrl,
        }),
      ).toThrow(/runtime-url/i);
    }

    const okUrls = buildOmrJobSpec([{ pageId: 'p1', image: 'a.png' }], {
      name: 'ok-urls',
      assetsBaseUrl: 'http://host.local/assets',
      entrypoint: '/assets/omr/custom.js',
      runtimeUrl: 'https://cdn.example.com/omr/v2_runtime.js',
    });
    expect(okUrls.tasks[0]?.entrypoint).toBe('/assets/omr/custom.js');
    expect(okUrls.tasks[0]?.payload.runtimeUrl).toBe('https://cdn.example.com/omr/v2_runtime.js');
  });

  it('validates CLI flags strictly (unknown, booleans, whitespace, maxAttempts, timeoutMs, negative priority)', async () => {
    const tmpDir = await mkdtemp(path.join(os.tmpdir(), 'tabgrid-omr-gen-cli-'));
    try {
      const manifestPath = path.join(tmpDir, 'pages.json');
      await writeFile(
        manifestPath,
        JSON.stringify([{ pageId: 'p1', image: 'p1.png' }]),
        'utf8',
      );
      const base = [
        GENERATOR_SCRIPT,
        '--manifest',
        manifestPath,
        '--name',
        'cli-test',
        '--assets-base-url',
        'http://coordinator.local:8765/assets',
      ];

      // Negative finite priority is allowed.
      const { stdout } = await execFileAsync(process.execPath, [
        ...base,
        '--priority=-5',
        '--max-attempts',
        '3',
        '--timeout-ms',
        '15000',
        '--bar-kv-rewind=false',
      ]);
      const parsed = JSON.parse(stdout) as {
        priority: number;
        tasks: Array<{ maxAttempts: number; timeoutMs: number; payload: { decodeFlags: { bar_kv_rewind: boolean } } }>;
      };
      expect(parsed.priority).toBe(-5);
      expect(parsed.tasks[0]?.maxAttempts).toBe(3);
      expect(parsed.tasks[0]?.timeoutMs).toBe(15000);
      expect(parsed.tasks[0]?.payload.decodeFlags.bar_kv_rewind).toBe(false);

      await expect(
        execFileAsync(process.execPath, [...base, '--bogus-flag']),
      ).rejects.toThrow(/Unknown flag/);
      await expect(
        execFileAsync(process.execPath, [...base, '--require-webgpu=maybe']),
      ).rejects.toThrow(/boolean/);
      await expect(
        execFileAsync(process.execPath, [...base, '--model-id', '   ']),
      ).rejects.toThrow(/whitespace/);
      await expect(
        execFileAsync(process.execPath, [...base, '--max-attempts', '1.5']),
      ).rejects.toThrow(/safe integer/);
      await expect(
        execFileAsync(process.execPath, [...base, '--max-attempts', '0']),
      ).rejects.toThrow(/>= 1/);
      await expect(
        execFileAsync(process.execPath, [...base, '--timeout-ms', '0']),
      ).rejects.toThrow(/>= 1/);
    } finally {
      await rm(tmpDir, { recursive: true, force: true });
    }
  });
});

describe('omr_task_module.ts', () => {
  it('fetches cached WebGPU model + image, forwards decodeFlags, and returns structured result', async () => {
    const decodePage = vi.fn(async (req) => {
      req.onProgress?.(0.5, 'Halfway through decode');
      return {
        bekern: '**kern\n=1\n4c\n==\n*-\n',
        musicxml: '<score-partwise/>',
        uncertainty: { meanNll: 0.03 },
      };
    });
    const loadRuntime = vi.fn(async () => ({ decodePage }));

    let tick = 1000;
    const run = createOmrTaskRunner({
      loadRuntime,
      now: () => {
        tick += 42.5;
        return tick;
      },
    });

    const ctx = makeCtx();
    const result = await run(
      {
        pageId: 'page-0001',
        runtimeUrl: 'http://coordinator.local:8765/assets/omr/v2_runtime.js',
        ocrUrl: 'http://coordinator.local:8765/assets/omr/ocr_bundle.js',
        wasmUrl: 'http://coordinator.local:8765/assets/omr/serializer.wasm',
        decodeFlags: {
          bar_kv_rewind: true,
          two_gear: true,
          uncertainty_calib: true,
        },
      },
      ctx,
    );

    expect(ctx.fetchAsset).toHaveBeenCalledWith('omr-model-webgpu-int4');
    expect(ctx.fetchAsset).toHaveBeenCalledWith('page-image');
    expect(loadRuntime).toHaveBeenCalledWith(
      'http://coordinator.local:8765/assets/omr/v2_runtime.js',
    );
    expect(decodePage).toHaveBeenCalledWith(
      expect.objectContaining({
        pageId: 'page-0001',
        backend: 'webgpu',
        ocrUrl: 'http://coordinator.local:8765/assets/omr/ocr_bundle.js',
        wasmUrl: 'http://coordinator.local:8765/assets/omr/serializer.wasm',
        decodeFlags: {
          bar_kv_rewind: true,
          two_gear: true,
          uncertainty_calib: true,
        },
      }),
    );

    expect(result).toEqual({
      pageId: 'page-0001',
      bekern: '**kern\n=1\n4c\n==\n*-\n',
      musicxml: '<score-partwise/>',
      uncertainty: { meanNll: 0.03 },
      elapsedMs: 42.5,
      backend: 'webgpu',
    });

    const progressCalls = vi.mocked(ctx.reportProgress).mock.calls;
    expect(progressCalls.length).toBeGreaterThanOrEqual(4);
    expect(progressCalls[progressCalls.length - 1]?.[0]).toBe(1);
  });

  it('selects WASM INT8 model automatically when WebGPU is unavailable', async () => {
    const decodePage = vi.fn(async () => ({
      bekern: '**kern\n*-\n',
    }));
    const run = createOmrTaskRunner({
      loadRuntime: async () => ({ default: { decodePage } }),
    });

    const ctx = makeCtx({
      capabilities: makeCaps({ webgpu: false, shaderF16: false }),
    });

    const result = await run(
      {
        pageId: 'folio-0001',
        runtimeUrl: 'http://coordinator.local:8765/assets/omr/v2_runtime.js',
      },
      ctx,
    );

    expect(ctx.fetchAsset).toHaveBeenCalledWith('omr-model-wasm-int8');
    expect(result).toMatchObject({
      backend: 'wasm',
    });
    expect('musicxml' in result ? result.musicxml : undefined).toBeUndefined();
    expect('uncertainty' in result ? result.uncertainty : undefined).toBeUndefined();
  });

  it('checkpoints each page in a multi-page batch and reports goal telemetry', async () => {
    const decodePage = vi.fn(async (req) => {
      req.onProgress?.(0.5, `Halfway ${req.pageId}`);
      return {
        bekern: `**kern\n*${req.pageId}\n*-\n`,
      };
    });
    const run = createOmrTaskRunner({
      loadRuntime: async () => ({ decodePage }),
    });

    const saveCheckpoint = vi.fn(async () => undefined);
    const reportGoal = vi.fn();
    const ctx = makeCtx({
      task: {
        id: 'tsk_batch_1',
        jobId: 'job_batch_1',
        key: 'batch-1-2',
        assets: [
          {
            id: 'omr-model-webgpu-int4',
            url: 'http://coordinator.local:8765/assets/omr/models/uniomr-webgpu-int4.onnx',
          },
          {
            id: 'img-page-1',
            url: 'http://coordinator.local:8765/assets/omr/pages/page-0001.png',
          },
          {
            id: 'img-page-2',
            url: 'http://coordinator.local:8765/assets/omr/pages/page-0002.png',
          },
        ],
        payload: {},
      },
      saveCheckpoint,
      reportGoal,
    });

    const result = await run(
      {
        runtimeUrl: 'http://coordinator.local:8765/assets/omr/v2_runtime.js',
        pages: [
          { pageId: 'page-0001', imageAssetId: 'img-page-1' },
          { pageId: 'page-0002', imageAssetId: 'img-page-2' },
        ],
      },
      ctx,
    );

    expect(decodePage).toHaveBeenCalledTimes(2);
    expect(reportGoal).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        unitsDone: 1,
        unitsTotal: 2,
        unitLabel: 'pages',
        stage: 'decode',
        progress: 0.5,
      }),
    );
    expect(reportGoal).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        unitsDone: 2,
        unitsTotal: 2,
        unitLabel: 'pages',
        stage: 'decode',
        progress: 1,
      }),
    );

    expect(saveCheckpoint).toHaveBeenCalledTimes(2);
    const firstState = saveCheckpoint.mock.calls[0]?.[0] as {
      completedPages: Record<string, unknown>;
    };
    const secondState = saveCheckpoint.mock.calls[1]?.[0] as {
      completedPages: Record<string, unknown>;
    };
    expect(Object.keys(firstState.completedPages)).toEqual(['page-0001']);
    expect(Object.keys(secondState.completedPages)).toEqual(['page-0001', 'page-0002']);
    expect(saveCheckpoint.mock.calls[0]?.[1]).toMatchObject({
      progress: 0.5,
      unitsDone: 1,
      unitsTotal: 2,
      stage: 'decode',
    });
    expect(saveCheckpoint.mock.calls[1]?.[1]).toMatchObject({
      progress: 1,
      unitsDone: 2,
      unitsTotal: 2,
      stage: 'decode',
    });

    expect(result).toMatchObject({
      totalPages: 2,
      resumedCount: 0,
      backend: 'webgpu',
      pages: [
        expect.objectContaining({ pageId: 'page-0001', bekern: '**kern\n*page-0001\n*-\n' }),
        expect.objectContaining({ pageId: 'page-0002', bekern: '**kern\n*page-0002\n*-\n' }),
      ],
    });
  });

  it('resumes a multi-page batch from ctx.checkpoint without re-decoding completed pages', async () => {
    const page1Result = {
      pageId: 'page-0001',
      bekern: '**kern\n=1\n4c\n==\n*-\n',
      musicxml: '<score-partwise id="p1"/>',
      elapsedMs: 120,
      backend: 'webgpu' as const,
    };
    const decodePage = vi.fn(async (req) => ({
      bekern: '**kern\n=1\n4g\n==\n*-\n',
      uncertainty: { meanNll: 0.02 },
      backend: req.backend,
    }));
    const run = createOmrTaskRunner({
      loadRuntime: async () => ({ decodePage }),
    });

    const saveCheckpoint = vi.fn(async () => undefined);
    const reportGoal = vi.fn();
    const fetchAsset = vi.fn(async (ref) => {
      const id = typeof ref === 'string' ? ref : ref.id;
      return new TextEncoder().encode(`bytes:${id}`).buffer;
    });

    const ctx = makeCtx({
      task: {
        id: 'tsk_resume_1',
        jobId: 'job_resume_1',
        key: 'batch-resume',
        assets: [
          {
            id: 'omr-model-webgpu-int4',
            url: 'http://coordinator.local:8765/assets/omr/models/uniomr-webgpu-int4.onnx',
          },
          {
            id: 'img-page-1',
            url: 'http://coordinator.local:8765/assets/omr/pages/page-0001.png',
          },
          {
            id: 'img-page-2',
            url: 'http://coordinator.local:8765/assets/omr/pages/page-0002.png',
          },
        ],
        payload: {},
      },
      fetchAsset,
      checkpoint: {
        seq: 1,
        progress: 0.5,
        unitsDone: 1,
        unitsTotal: 2,
        stage: 'decode',
        state: {
          completedPages: {
            'page-0001': page1Result,
          },
        },
      },
      saveCheckpoint,
      reportGoal,
    });

    const result = await run(
      {
        runtimeUrl: 'http://coordinator.local:8765/assets/omr/v2_runtime.js',
        pages: [
          { pageId: 'page-0001', imageAssetId: 'img-page-1' },
          { pageId: 'page-0002', imageAssetId: 'img-page-2' },
        ],
      },
      ctx,
    );

    // Page 1 must NOT be re-fetched or re-decoded.
    expect(fetchAsset).toHaveBeenCalledWith('omr-model-webgpu-int4');
    expect(fetchAsset).not.toHaveBeenCalledWith('img-page-1');
    expect(fetchAsset).toHaveBeenCalledWith('img-page-2');
    expect(decodePage).toHaveBeenCalledTimes(1);
    expect(decodePage).toHaveBeenCalledWith(
      expect.objectContaining({ pageId: 'page-0002', backend: 'webgpu' }),
    );

    expect(reportGoal).toHaveBeenCalledWith(
      expect.objectContaining({
        unitsDone: 2,
        unitsTotal: 2,
        unitLabel: 'pages',
        stage: 'decode',
        progress: 1,
      }),
    );

    expect(saveCheckpoint).toHaveBeenCalledTimes(1);
    const savedState = saveCheckpoint.mock.calls[0]?.[0] as {
      completedPages: Record<string, Record<string, unknown>>;
    };
    expect(savedState.completedPages['page-0001']).toEqual({
      pageId: 'page-0001',
      bekern: '**kern\n=1\n4c\n==\n*-\n',
      elapsedMs: 120,
      backend: 'webgpu',
    });
    expect('musicxml' in (savedState.completedPages['page-0001'] ?? {})).toBe(false);
    expect(savedState.completedPages['page-0002']).toMatchObject({
      pageId: 'page-0002',
      bekern: '**kern\n=1\n4g\n==\n*-\n',
      uncertainty: { meanNll: 0.02 },
    });
    expect(saveCheckpoint.mock.calls[0]?.[1]).toMatchObject({
      progress: 1,
      unitsDone: 2,
      unitsTotal: 2,
      stage: 'decode',
    });

    expect(result).toMatchObject({
      totalPages: 2,
      resumedCount: 1,
      backend: 'webgpu',
      pages: [
        page1Result,
        expect.objectContaining({
          pageId: 'page-0002',
          bekern: '**kern\n=1\n4g\n==\n*-\n',
        }),
      ],
      completedPages: {
        'page-0001': page1Result,
        'page-0002': expect.objectContaining({
          pageId: 'page-0002',
          bekern: '**kern\n=1\n4g\n==\n*-\n',
        }),
      },
    });
  });

  it('skips decoding in single-page mode when pageId is already committed in checkpoint', async () => {
    const cachedPage = {
      pageId: 'page-single',
      bekern: '**kern\n=1\n2e\n==\n*-\n',
      elapsedMs: 55,
      backend: 'webgpu' as const,
    };
    const decodePage = vi.fn(async () => ({ bekern: '**kern\n*-\n' }));
    const loadRuntime = vi.fn(async () => ({ decodePage }));
    const reportGoal = vi.fn();
    const run = createOmrTaskRunner({ loadRuntime });

    const ctx = makeCtx({
      checkpoint: {
        seq: 1,
        progress: 1,
        unitsDone: 1,
        unitsTotal: 1,
        stage: 'decode',
        state: {
          completedPages: {
            'page-single': cachedPage,
          },
        },
      },
      reportGoal,
    });

    const result = await run(
      {
        pageId: 'page-single',
        runtimeUrl: 'http://coordinator.local:8765/assets/omr/v2_runtime.js',
      },
      ctx,
    );

    expect(ctx.fetchAsset).not.toHaveBeenCalled();
    expect(loadRuntime).not.toHaveBeenCalled();
    expect(decodePage).not.toHaveBeenCalled();
    expect(reportGoal).toHaveBeenCalledWith(
      expect.objectContaining({
        unitsDone: 1,
        unitsTotal: 1,
        unitLabel: 'pages',
        stage: 'decode',
        progress: 1,
      }),
    );
    expect(result).toEqual(cachedPage);
  });

  it('rejects invalid payloads and aborts cleanly', async () => {
    const run = createOmrTaskRunner({
      loadRuntime: async () => ({
        decodePage: async () => ({ bekern: '**kern\n*-\n' }),
      }),
    });

    await expect(run({ runtimeUrl: 'http://x/r.js' }, makeCtx())).rejects.toThrow(
      /pageId/,
    );
    await expect(run({ pageId: 'p1' }, makeCtx())).rejects.toThrow(/runtimeUrl/);

    const aborted = new AbortController();
    aborted.abort(new Error('Task cancelled'));
    await expect(
      run(
        { pageId: 'p1', runtimeUrl: 'http://x/r.js' },
        makeCtx({ signal: aborted.signal }),
      ),
    ).rejects.toThrow(/cancelled/i);
  });

  it('keeps progress monotonic across reportProgress/reportGoal/saveCheckpoint and omits musicxml from checkpoints', async () => {
    const timeline: number[] = [];
    const saveCheckpoint = vi.fn(async (_state: unknown, opts?: { progress?: number }) => {
      if (opts?.progress !== undefined) timeline.push(opts.progress);
    });
    const reportGoal = vi.fn((goal: { progress?: number }) => {
      if (goal.progress !== undefined) timeline.push(goal.progress);
    });
    const reportProgress = vi.fn((p: number) => {
      timeline.push(p);
    });
    const decodePage = vi.fn(async (req) => {
      req.onProgress?.(0.2, '20%');
      req.onProgress?.(0.8, '80%');
      return {
        bekern: '**kern\n*-\n',
        musicxml: '<score-partwise>BULKY</score-partwise>',
      };
    });
    const run = createOmrTaskRunner({
      loadRuntime: async () => ({ decodePage }),
    });

    const ctx = makeCtx({
      task: {
        id: 'tsk_mono',
        jobId: 'job_mono',
        key: 'mono',
        assets: [
          { id: 'omr-model-webgpu-int4', url: 'http://x/model.onnx' },
          { id: 'img-1', url: 'http://x/1.png' },
          { id: 'img-2', url: 'http://x/2.png' },
        ],
        payload: {},
      },
      checkpoint: {
        seq: 1,
        progress: 0.6,
        state: {
          completedPages: {
            p1: {
              pageId: 'p1',
              bekern: '**kern\n=1\n4c\n*-\n',
              elapsedMs: 10,
              backend: 'webgpu',
            },
          },
        },
      },
      reportProgress,
      reportGoal,
      saveCheckpoint,
    });

    const res = await run(
      {
        runtimeUrl: 'https://x/r.js',
        pages: [
          { pageId: 'p1', imageAssetId: 'img-1' },
          { pageId: 'p2', imageAssetId: 'img-2' },
        ],
      },
      ctx,
    );

    expect(timeline.length).toBeGreaterThan(0);
    expect(timeline[0]).toBeGreaterThanOrEqual(0.6);
    for (let i = 1; i < timeline.length; i += 1) {
      expect(timeline[i]!).toBeGreaterThanOrEqual(timeline[i - 1]!);
    }
    expect(timeline[timeline.length - 1]).toBe(1);

    // Returned result retains musicxml, checkpoint omits it.
    expect('pages' in res && res.pages[1]?.musicxml).toBe(
      '<score-partwise>BULKY</score-partwise>',
    );
    const saved = saveCheckpoint.mock.calls[0]?.[0] as {
      completedPages: Record<string, Record<string, unknown>>;
    };
    expect(saved.completedPages.p2?.musicxml).toBeUndefined();
    expect(saved.completedPages.p2?.bekern).toBe('**kern\n*-\n');
  });

  it('validates runtimeUrl scheme/chars and throws on invalid optional payload or runtime backend fields', async () => {
    const run = createOmrTaskRunner({
      loadRuntime: async () => ({
        decodePage: async () => ({ bekern: '**kern\n*-\n' }),
      }),
    });

    for (const badUrl of [
      'javascript:alert(1)',
      'data:text/javascript,export function decodePage(){}',
      'file:///tmp/r.js',
      '//evil.example/r.js',
      'https://example.com/a\\b.js',
      'https://example.com/a\nb.js',
      'https://example.com/a b.js',
      'http://[invalid/r.js',
    ]) {
      await expect(
        run({ pageId: 'p1', runtimeUrl: badUrl }, makeCtx()),
      ).rejects.toThrow(/runtimeUrl/);
      await expect(
        run({ pageId: 'p1', runtimeUrl: 'https://x/r.js', ocrUrl: badUrl }, makeCtx()),
      ).rejects.toThrow(/ocrUrl/);
      await expect(
        run({ pageId: 'p1', runtimeUrl: 'https://x/r.js', wasmUrl: badUrl }, makeCtx()),
      ).rejects.toThrow(/wasmUrl/);
    }

    // Allowed schemes: blob: and safe relative URLs.
    await expect(
      run({ pageId: 'p1', runtimeUrl: 'blob:https://example.com/1234' }, makeCtx()),
    ).resolves.toMatchObject({ pageId: 'p1' });
    await expect(
      run({ pageId: 'p1', runtimeUrl: './omr/v2_runtime.js' }, makeCtx()),
    ).resolves.toMatchObject({ pageId: 'p1' });

    await expect(
      run(
        { pageId: 'p1', runtimeUrl: 'https://x/r.js', preferredBackend: 'cuda' },
        makeCtx(),
      ),
    ).rejects.toThrow(/preferredBackend/);
    await expect(
      run(
        { pageId: 'p1', runtimeUrl: 'https://x/r.js', decodeFlags: 'bad' },
        makeCtx(),
      ),
    ).rejects.toThrow(/decodeFlags/);
    await expect(
      run(
        {
          runtimeUrl: 'https://x/r.js',
          pages: [{ pageId: 'p1', decodeFlags: [] }],
        },
        makeCtx(),
      ),
    ).rejects.toThrow(/decodeFlags/);

    const badBackendRun = createOmrTaskRunner({
      loadRuntime: async () => ({
        decodePage: async () => ({
          bekern: '**kern\n*-\n',
          backend: 'tpu' as unknown as 'webgpu',
        }),
      }),
    });
    await expect(
      badBackendRun({ pageId: 'p1', runtimeUrl: 'https://x/r.js' }, makeCtx()),
    ).rejects.toThrow(/invalid backend/i);
  });

  it('uses null-prototype maps for completedPages and checkpointPages (safe for __proto__/toString pageIds)', async () => {
    const run = createOmrTaskRunner({
      loadRuntime: async () => ({
        decodePage: async (req) => ({ bekern: `**kern\n*${req.pageId}\n*-\n` }),
      }),
    });
    const saveCheckpoint = vi.fn(async () => undefined);
    const ctx = makeCtx({
      task: {
        id: 'tsk_proto',
        jobId: 'job_proto',
        key: 'proto',
        assets: [
          { id: 'omr-model-webgpu-int4', url: 'http://x/m.onnx' },
          { id: 'img-1', url: 'http://x/1.png' },
          { id: 'img-2', url: 'http://x/2.png' },
        ],
        payload: {},
      },
      saveCheckpoint,
    });
    const res = (await run(
      {
        runtimeUrl: 'https://x/r.js',
        pages: [
          { pageId: '__proto__', imageAssetId: 'img-1' },
          { pageId: 'toString', imageAssetId: 'img-2' },
        ],
      },
      ctx,
    )) as { completedPages: Record<string, { bekern: string }> };

    expect(Object.getPrototypeOf(res.completedPages)).toBeNull();
    expect(res.completedPages['__proto__']?.bekern).toBe('**kern\n*__proto__\n*-\n');
    expect(res.completedPages['toString']?.bekern).toBe('**kern\n*toString\n*-\n');
    const savedState = saveCheckpoint.mock.calls[1]?.[0] as {
      completedPages: Record<string, { bekern: string }>;
    };
    expect(Object.getPrototypeOf(savedState.completedPages)).toBeNull();
    expect(savedState.completedPages['__proto__']?.bekern).toBe('**kern\n*__proto__\n*-\n');
  });
});

describe('core TabGrid boundary isolation', () => {
  it('contains zero OMR or music-domain imports or terms under packages/', async () => {
    const packagesDir = path.join(REPO_ROOT, 'packages');
    const files = await collectFilesRecursive(packagesDir);
    expect(files.length).toBeGreaterThan(0);

    const forbidden =
      /sheet-music-converter|uniomr|bekern|mscz|musicxml|northstar|\brism\b|\bomr\b/i;

    const violations: string[] = [];
    for (const file of files) {
      const ext = path.extname(file).toLowerCase();
      if (!['.ts', '.tsx', '.js', '.mjs', '.cjs', '.json', '.css', '.html'].includes(ext)) {
        continue;
      }
      const content = await readFile(file, 'utf8');
      const match = forbidden.exec(content);
      if (match) {
        violations.push(`${path.relative(REPO_ROOT, file)}: matched "${match[0]}"`);
      }
    }

    expect(violations).toEqual([]);
  });
});
