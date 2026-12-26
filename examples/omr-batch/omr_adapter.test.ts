import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';
import { describe, expect, it, vi } from 'vitest';
import { validateJobSpec } from '../../packages/protocol/src/index.js';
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
    expect(result.backend).toBe('wasm');
    expect(result.musicxml).toBeUndefined();
    expect(result.uncertainty).toBeUndefined();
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
