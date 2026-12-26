#!/usr/bin/env node
/**
 * Converts a page manifest (JSON array, `{ pages: [...] }`, or JSONL/NDJSON)
 * into a generic TabGrid JobSpec JSON ready for `tabgrid enqueue`.
 *
 * Example:
 *   node examples/omr-batch/generate_omr_job.mjs \
 *     --manifest pages.jsonl \
 *     --name "omr-eval-example" \
 *     --assets-base-url "http://coordinator.local:8765/assets" \
 *     --require-webgpu \
 *     --min-gpu-gflops 500 \
 *     --out omr-eval-job.json
 */

import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const BOOLEAN_FLAGS = new Set([
  'help',
  'require-webgpu',
  'require-f16',
  'require-wasm-simd',
  'bar-kv-rewind',
  'two-gear',
  'uncertainty-calib',
  'emit-musicxml',
]);

const VALUE_FLAGS = new Set([
  'manifest',
  'name',
  'assets-base-url',
  'out',
  'entrypoint',
  'runtime-url',
  'ocr-path',
  'wasm-path',
  'model-id',
  'model-file',
  'model-sha256',
  'model-size',
  'min-gpu-gflops',
  'min-cores',
  'min-memory-gb',
  'min-disk-bytes',
  'tag',
  'priority',
  'max-attempts',
  'timeout-ms',
]);

const OPTIONAL_STRING_FLAGS = new Set([
  'out',
  'entrypoint',
  'runtime-url',
  'ocr-path',
  'wasm-path',
  'model-id',
  'model-file',
  'model-sha256',
]);

const DEFAULT_WEBGPU_MODEL_ID = 'omr-model-webgpu-int4';
const DEFAULT_WASM_MODEL_ID = 'omr-model-wasm-int8';
const DEFAULT_WEBGPU_MODEL_FILE = 'omr/models/omr-model-webgpu-int4.onnx';
const DEFAULT_WASM_MODEL_FILE = 'omr/models/omr-model-wasm-int8.onnx';
const DEFAULT_WEBGPU_MODEL_BYTES = 86 * 1024 * 1024;
const DEFAULT_WASM_MODEL_BYTES = 141 * 1024 * 1024;

function urlCacheSuffix(url) {
  return createHash('sha256').update(url).digest('hex').slice(0, 16);
}

function parseBooleanValue(raw, flagName) {
  const normalized = raw.trim().toLowerCase();
  if (normalized === 'true' || normalized === '1') {
    return true;
  }
  if (normalized === 'false' || normalized === '0') {
    return false;
  }
  throw new Error(
    `Flag --${flagName} must be a valid boolean ("true", "false", "1", or "0")`,
  );
}

function parseArgs(argv) {
  const flags = {};
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i];
    if (token === '-h') {
      flags.help = true;
      continue;
    }
    if (!token.startsWith('--')) {
      throw new Error(`Unexpected positional argument: ${token}`);
    }
    const eqIdx = token.indexOf('=');
    const key = eqIdx === -1 ? token.slice(2) : token.slice(2, eqIdx);
    const explicit = eqIdx === -1 ? undefined : token.slice(eqIdx + 1);

    if (!BOOLEAN_FLAGS.has(key) && !VALUE_FLAGS.has(key)) {
      throw new Error(`Unknown flag --${key}`);
    }

    if (BOOLEAN_FLAGS.has(key) && explicit === undefined) {
      flags[key] = true;
      continue;
    }

    const value = explicit !== undefined ? explicit : argv[++i];
    if (value === undefined) {
      throw new Error(`Missing value for flag --${key}`);
    }

    if (BOOLEAN_FLAGS.has(key)) {
      flags[key] = parseBooleanValue(value, key);
    } else if (key === 'tag') {
      if (value.trim().length === 0) {
        throw new Error('Flag --tag must not be empty or whitespace-only');
      }
      const parts = value
        .split(',')
        .map((s) => s.trim())
        .filter((s) => s.length > 0);
      if (parts.length === 0) {
        throw new Error('Flag --tag must contain at least one non-empty tag');
      }
      flags.tag = Array.isArray(flags.tag) ? [...flags.tag, ...parts] : parts;
    } else {
      if (OPTIONAL_STRING_FLAGS.has(key) && value.trim().length === 0) {
        throw new Error(`Flag --${key} must not be empty or whitespace-only`);
      }
      flags[key] = OPTIONAL_STRING_FLAGS.has(key) ? value.trim() : value;
    }
  }
  return flags;
}

function parseNumber(raw, flagName, options = {}) {
  if (raw === undefined) {
    return undefined;
  }
  if (typeof raw !== 'string' || raw.trim().length === 0) {
    throw new Error(`Flag --${flagName} must be a valid finite number`);
  }
  const num = Number(raw);
  if (!Number.isFinite(num)) {
    throw new Error(`Flag --${flagName} must be a finite number`);
  }
  if (!options.allowNegative && num < 0) {
    throw new Error(`Flag --${flagName} must be a non-negative finite number`);
  }
  if (options.min !== undefined && num < options.min) {
    throw new Error(`Flag --${flagName} must be a finite number >= ${options.min}`);
  }
  if (options.safeInteger && !Number.isSafeInteger(num)) {
    throw new Error(`Flag --${flagName} must be a safe integer`);
  }
  return num;
}

function joinAssetUrl(baseUrl, target) {
  const trimmedBase = baseUrl.trim();
  const trimmedTarget = target.trim();
  if (trimmedTarget.length === 0) {
    throw new Error('Asset URL/path must not be empty');
  }
  if (
    /[\u0000-\u001f\u007f]/.test(trimmedTarget) ||
    /\s/.test(trimmedTarget) ||
    trimmedTarget.includes('\\')
  ) {
    throw new Error(`Invalid characters or whitespace in asset URL: "${trimmedTarget}"`);
  }
  if (trimmedTarget.startsWith('//')) {
    throw new Error(`Protocol-relative asset URL is not allowed: ${trimmedTarget}`);
  }
  const schemeMatch = /^([a-zA-Z][a-zA-Z\d+.-]*):/.exec(trimmedTarget);
  if (schemeMatch) {
    const scheme = schemeMatch[1].toLowerCase();
    if (scheme !== 'http' && scheme !== 'https') {
      throw new Error(
        `Asset URL must use http: or https: scheme (got "${scheme}:")`,
      );
    }
    try {
      new URL(trimmedTarget);
    } catch {
      throw new Error(`Invalid absolute asset URL: "${trimmedTarget}"`);
    }
    return trimmedTarget;
  }
  if (
    /[\u0000-\u001f\u007f]/.test(trimmedBase) ||
    /\s/.test(trimmedBase) ||
    trimmedBase.includes('\\')
  ) {
    throw new Error(`Invalid characters or whitespace in base URL: "${trimmedBase}"`);
  }
  if (trimmedBase.startsWith('//')) {
    throw new Error(`Protocol-relative base URL is not allowed: ${trimmedBase}`);
  }
  const cleanBase = trimmedBase.replace(/\/+$/, '');
  const cleanPath = trimmedTarget.replace(/^\/+/, '');
  const joined = `${cleanBase}/${cleanPath}`;
  if (/^https?:/i.test(joined)) {
    try {
      new URL(joined);
    } catch {
      throw new Error(`Invalid resolved asset URL: "${joined}"`);
    }
  }
  return joined;
}

function validateExplicitUrl(raw, flagName) {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    throw new Error(`Flag --${flagName} must be a non-empty URL or path`);
  }
  if (/[\u0000-\u001f\u007f]/.test(trimmed)) {
    throw new Error(`Flag --${flagName} must not contain control characters`);
  }
  if (trimmed.includes('\\')) {
    throw new Error(`Flag --${flagName} must not contain backslashes`);
  }
  if (trimmed.startsWith('//')) {
    throw new Error(`Protocol-relative URL is not allowed for --${flagName}: ${trimmed}`);
  }
  const schemeMatch = /^([a-zA-Z][a-zA-Z\d+.-]*):/.exec(trimmed);
  if (schemeMatch) {
    const scheme = schemeMatch[1].toLowerCase();
    if (scheme !== 'http' && scheme !== 'https') {
      throw new Error(
        `Flag --${flagName} must use http:, https:, or a relative / path (got "${scheme}:")`,
      );
    }
    try {
      new URL(trimmed);
    } catch {
      throw new Error(`Invalid URL for --${flagName}: "${trimmed}"`);
    }
    return trimmed;
  }
  if (!trimmed.startsWith('/')) {
    throw new Error(
      `Flag --${flagName} must use http:, https:, or a relative / path (got "${trimmed}")`,
    );
  }
  return trimmed;
}

export function parseManifestText(text) {
  const trimmed = text.trim();
  if (trimmed.length === 0) {
    return [];
  }

  if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      // Fall through to JSONL parsing for multi-line NDJSON starting with '{'.
      parsed = undefined;
    }
    if (parsed !== undefined) {
      if (Array.isArray(parsed)) {
        return parsed;
      }
      if (Array.isArray(parsed.pages)) {
        return parsed.pages;
      }
      if (Array.isArray(parsed.items)) {
        return parsed.items;
      }
      return [parsed];
    }
  }

  const lines = trimmed.split(/\r?\n/);
  const items = [];
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i].trim();
    if (!line || line.startsWith('#')) {
      continue;
    }
    try {
      items.push(JSON.parse(line));
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new Error(`Invalid JSONL on line ${i + 1}: ${msg}`);
    }
  }
  return items;
}

function resolvePageEntry(entry, index, assetsBaseUrl) {
  if (typeof entry !== 'object' || entry === null || Array.isArray(entry)) {
    throw new Error(`Manifest entry at index ${index} must be an object`);
  }

  const rawId = entry.pageId ?? entry.id ?? entry.stem ?? entry.key;
  const pageId =
    typeof rawId === 'string' && rawId.trim().length > 0
      ? rawId.trim()
      : `page-${String(index + 1).padStart(4, '0')}`;

  const rawImage = entry.imageUrl ?? entry.image ?? entry.url ?? entry.path;
  if (typeof rawImage !== 'string' || rawImage.trim().length === 0) {
    throw new Error(
      `Manifest entry "${pageId}" is missing image path/URL ("imageUrl", "image", "url", or "path")`,
    );
  }

  const resolvedUrl = joinAssetUrl(assetsBaseUrl, rawImage.trim());
  const imageAsset = {
    id: 'page-image',
    url: resolvedUrl,
  };
  if (typeof entry.sha256 === 'string' && entry.sha256.trim().length > 0) {
    imageAsset.sha256 = entry.sha256.trim();
  }
  if (
    typeof entry.sizeBytes === 'number' &&
    Number.isFinite(entry.sizeBytes) &&
    entry.sizeBytes >= 0
  ) {
    imageAsset.sizeBytes = entry.sizeBytes;
  }
  if (typeof entry.cacheKey === 'string' && entry.cacheKey.trim().length > 0) {
    imageAsset.cacheKey = entry.cacheKey.trim();
  } else {
    imageAsset.cacheKey = `page:${pageId}:${urlCacheSuffix(resolvedUrl)}`;
  }

  return {
    pageId,
    imageAsset,
    decodeFlags:
      typeof entry.decodeFlags === 'object' &&
      entry.decodeFlags !== null &&
      !Array.isArray(entry.decodeFlags)
        ? entry.decodeFlags
        : undefined,
    priority:
      typeof entry.priority === 'number' && Number.isFinite(entry.priority)
        ? entry.priority
        : undefined,
  };
}

export function buildOmrJobSpec(entries, options) {
  if (!Array.isArray(entries) || entries.length === 0) {
    throw new Error('Manifest contains no page entries');
  }
  const name = (options.name ?? '').trim();
  if (!name) {
    throw new Error('Missing required --name');
  }
  const assetsBaseUrl = (options.assetsBaseUrl ?? '').trim().replace(/\/+$/, '');
  if (!assetsBaseUrl) {
    throw new Error('Missing required --assets-base-url');
  }
  let parsedBase;
  try {
    parsedBase = new URL(assetsBaseUrl);
  } catch {
    throw new Error(`Invalid --assets-base-url: "${assetsBaseUrl}"`);
  }
  if (parsedBase.protocol !== 'http:' && parsedBase.protocol !== 'https:') {
    throw new Error(
      `--assets-base-url must use http: or https: scheme (got "${parsedBase.protocol}")`,
    );
  }
  if (
    parsedBase.search ||
    parsedBase.hash ||
    assetsBaseUrl.includes('?') ||
    assetsBaseUrl.includes('#')
  ) {
    throw new Error('--assets-base-url must not contain query parameters or hash fragments');
  }

  const requireWebGpu = Boolean(options.requireWebGpu);
  const useGpuDefaults = Boolean(
    options.requireWebGpu ||
      options.requireF16 ||
      (options.minGpuGflops ?? 0) > 0,
  );
  const modelId =
    options.modelId ??
    (useGpuDefaults ? DEFAULT_WEBGPU_MODEL_ID : DEFAULT_WASM_MODEL_ID);
  const modelFile =
    options.modelFile ??
    (useGpuDefaults ? DEFAULT_WEBGPU_MODEL_FILE : DEFAULT_WASM_MODEL_FILE);
  const modelSizeBytes =
    options.modelSizeBytes ??
    (useGpuDefaults ? DEFAULT_WEBGPU_MODEL_BYTES : DEFAULT_WASM_MODEL_BYTES);

  const modelUrl = joinAssetUrl(assetsBaseUrl, modelFile);
  const defaultModelAsset = {
    id: modelId,
    url: modelUrl,
    sizeBytes: modelSizeBytes,
    cacheKey: `model:${modelId}:${urlCacheSuffix(modelUrl)}`,
  };
  if (options.modelSha256) {
    defaultModelAsset.sha256 = options.modelSha256;
  }

  const entrypoint =
    options.entrypoint !== undefined
      ? validateExplicitUrl(options.entrypoint, 'entrypoint')
      : joinAssetUrl(assetsBaseUrl, 'omr/omr_task_module.js');
  const runtimeUrl =
    options.runtimeUrl !== undefined
      ? validateExplicitUrl(options.runtimeUrl, 'runtime-url')
      : joinAssetUrl(assetsBaseUrl, 'omr/v2_runtime.js');
  const ocrUrl = options.ocrPath
    ? joinAssetUrl(assetsBaseUrl, options.ocrPath)
    : undefined;
  const wasmUrl = options.wasmPath
    ? joinAssetUrl(assetsBaseUrl, options.wasmPath)
    : undefined;

  const requirements = {};
  if (requireWebGpu) {
    requirements.webgpu = true;
  }
  if (options.requireF16) {
    requirements.shaderF16 = true;
  }
  if (options.requireWasmSimd) {
    requirements.wasmSimd = true;
  }
  if (options.minCores !== undefined) {
    requirements.minCores = options.minCores;
  }
  if (options.minMemoryGb !== undefined) {
    requirements.minMemoryGb = options.minMemoryGb;
  }
  if (options.minGpuGflops !== undefined) {
    requirements.minGpuGflops = options.minGpuGflops;
  }
  if (options.minDiskBytes !== undefined) {
    requirements.minDiskBytes = options.minDiskBytes;
  }
  if (Array.isArray(options.tags) && options.tags.length > 0) {
    requirements.tags = options.tags;
  }

  const baseDecodeFlags = {
    bar_kv_rewind: options.barKvRewind ?? true,
    two_gear: options.twoGear ?? true,
    uncertainty_calib: options.uncertaintyCalib ?? true,
    ...(options.emitMusicXml ? { emit_musicxml: true } : {}),
  };

  const seenPageIds = new Set();
  const tasks = entries.map((entry, idx) => {
    const page = resolvePageEntry(entry, idx, assetsBaseUrl);
    if (seenPageIds.has(page.pageId)) {
      throw new Error(`Duplicate pageId "${page.pageId}" in manifest`);
    }
    seenPageIds.add(page.pageId);
    const payload = {
      pageId: page.pageId,
      runtimeUrl,
      imageAssetId: 'page-image',
      modelAssetId: modelId,
      preferredBackend: useGpuDefaults ? 'webgpu' : 'wasm',
      decodeFlags: {
        ...baseDecodeFlags,
        ...(page.decodeFlags ?? {}),
      },
    };
    if (ocrUrl) {
      payload.ocrUrl = ocrUrl;
    }
    if (wasmUrl) {
      payload.wasmUrl = wasmUrl;
    }

    const task = {
      key: page.pageId,
      executor: 'js-module',
      entrypoint,
      payload,
      assets: [page.imageAsset],
    };
    if (page.priority !== undefined) {
      task.priority = page.priority;
    }
    if (options.maxAttempts !== undefined) {
      task.maxAttempts = options.maxAttempts;
    }
    if (options.timeoutMs !== undefined) {
      task.timeoutMs = options.timeoutMs;
    }
    return task;
  });

  const jobSpec = {
    name,
    description: `Decoupled OMR batch job (${tasks.length} page(s))`,
    metadata: {
      generator: 'examples/omr-batch/generate_omr_job.mjs',
      pageCount: tasks.length,
      backend: useGpuDefaults ? 'webgpu' : 'wasm',
    },
    defaultAssets: [defaultModelAsset],
    tasks,
  };

  if (Object.keys(requirements).length > 0) {
    jobSpec.defaultRequirements = requirements;
  }
  if (options.priority !== undefined) {
    jobSpec.priority = options.priority;
  }

  return jobSpec;
}

const HELP_TEXT = `Generate a generic TabGrid JobSpec JSON from an OMR page manifest.

Usage:
  node examples/omr-batch/generate_omr_job.mjs --manifest <file> --name <job-name> --assets-base-url <url> [options]

Required:
  --manifest <path>          Page manifest (.json array, { pages: [...] }, or .jsonl)
  --name <str>               TabGrid job name
  --assets-base-url <url>    Base URL serving model, runtime, and page assets

Optional:
  --out <path>               Output JSON path (prints to stdout when omitted)
  --entrypoint <url>         Compiled omr_task_module.js URL
  --runtime-url <url>        External runtime module URL (default: <base>/omr/v2_runtime.js)
  --ocr-path <path>          Optional OCR module/bundle path relative to base URL
  --wasm-path <path>         Optional WASM artifact path relative to base URL
  --model-id <id>            Override default model asset ID
  --model-file <path>        Override model path relative to base URL
  --model-sha256 <hex>       Optional SHA-256 checksum for OPFS verification
  --model-size <bytes>       Model byte size hint
  --require-webgpu           Require WebGPU-capable worker tabs (uses INT4 model default)
  --require-f16              Require shader-f16 support
  --require-wasm-simd        Require WebAssembly SIMD support
  --min-gpu-gflops <num>     Minimum measured WebGPU GFLOPS
  --min-cores <num>          Minimum logical CPU cores
  --min-memory-gb <num>      Minimum reported device RAM (GiB)
  --min-disk-bytes <num>     Minimum free OPFS storage (bytes)
  --tag <name>               Required worker tag (repeatable or comma-separated)
  --priority <num>           Job priority
  --max-attempts <num>       Max retry attempts per page task
  --timeout-ms <num>         Per-task timeout in milliseconds
  --emit-musicxml            Include MusicXML serialization flag
  --bar-kv-rewind            Enable bar_kv_rewind flag (default: true)
  --two-gear                 Enable two_gear flag (default: true)
  --uncertainty-calib        Enable uncertainty_calib flag (default: true)
  -h, --help                 Show this help text
`;

async function main() {
  const flags = parseArgs(process.argv.slice(2));
  if (flags.help) {
    process.stdout.write(HELP_TEXT);
    return;
  }

  if (typeof flags.manifest !== 'string' || flags.manifest.trim().length === 0) {
    throw new Error('Missing required flag --manifest');
  }
  if (typeof flags.name !== 'string' || flags.name.trim().length === 0) {
    throw new Error('Missing required flag --name');
  }
  if (
    typeof flags['assets-base-url'] !== 'string' ||
    flags['assets-base-url'].trim().length === 0
  ) {
    throw new Error('Missing required flag --assets-base-url');
  }

  const manifestRaw = await readFile(path.resolve(flags.manifest), 'utf8');
  const entries = parseManifestText(manifestRaw);

  const jobSpec = buildOmrJobSpec(entries, {
    name: flags.name,
    assetsBaseUrl: flags['assets-base-url'],
    entrypoint: typeof flags.entrypoint === 'string' ? flags.entrypoint : undefined,
    runtimeUrl: typeof flags['runtime-url'] === 'string' ? flags['runtime-url'] : undefined,
    ocrPath: typeof flags['ocr-path'] === 'string' ? flags['ocr-path'] : undefined,
    wasmPath: typeof flags['wasm-path'] === 'string' ? flags['wasm-path'] : undefined,
    modelId: typeof flags['model-id'] === 'string' ? flags['model-id'] : undefined,
    modelFile: typeof flags['model-file'] === 'string' ? flags['model-file'] : undefined,
    modelSha256:
      typeof flags['model-sha256'] === 'string' ? flags['model-sha256'] : undefined,
    modelSizeBytes: parseNumber(flags['model-size'], 'model-size'),
    requireWebGpu: Boolean(flags['require-webgpu']),
    requireF16: Boolean(flags['require-f16']),
    requireWasmSimd: Boolean(flags['require-wasm-simd']),
    minGpuGflops: parseNumber(flags['min-gpu-gflops'], 'min-gpu-gflops'),
    minCores: parseNumber(flags['min-cores'], 'min-cores'),
    minMemoryGb: parseNumber(flags['min-memory-gb'], 'min-memory-gb'),
    minDiskBytes: parseNumber(flags['min-disk-bytes'], 'min-disk-bytes'),
    tags: Array.isArray(flags.tag) ? flags.tag : undefined,
    priority: parseNumber(flags.priority, 'priority', { allowNegative: true }),
    maxAttempts: parseNumber(flags['max-attempts'], 'max-attempts', {
      min: 1,
      safeInteger: true,
    }),
    timeoutMs: parseNumber(flags['timeout-ms'], 'timeout-ms', { min: 1 }),
    emitMusicXml: Boolean(flags['emit-musicxml']),
    barKvRewind: flags['bar-kv-rewind'] !== undefined ? Boolean(flags['bar-kv-rewind']) : true,
    twoGear: flags['two-gear'] !== undefined ? Boolean(flags['two-gear']) : true,
    uncertaintyCalib:
      flags['uncertainty-calib'] !== undefined ? Boolean(flags['uncertainty-calib']) : true,
  });

  const formatted = JSON.stringify(jobSpec, null, 2) + '\n';
  if (typeof flags.out === 'string' && flags.out.trim().length > 0) {
    const outPath = path.resolve(flags.out);
    await writeFile(outPath, formatted, 'utf8');
    process.stderr.write(
      `Wrote TabGrid JobSpec (${jobSpec.tasks.length} task(s)) to ${outPath}\n`,
    );
  } else {
    process.stdout.write(formatted);
  }
}

const isMain =
  typeof process.argv[1] === 'string' &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isMain) {
  main().catch((err) => {
    process.stderr.write(`Error: ${err instanceof Error ? err.message : String(err)}\n`);
    process.exitCode = 1;
  });
}
