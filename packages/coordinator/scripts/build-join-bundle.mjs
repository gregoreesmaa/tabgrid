import { copyFileSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const pkgDir = path.resolve(scriptDir, '..');

await build({
  entryPoints: [path.join(pkgDir, 'src', 'join_standalone.ts')],
  outfile: path.join(pkgDir, 'dist', 'join-bundle.mjs'),
  bundle: true,
  platform: 'node',
  format: 'esm',
  target: 'node20',
  external: ['webgpu', 'onnxruntime-node'],
  banner: {
    js: '#!/usr/bin/env node'
  },
  logLevel: 'info'
});

const cloudRunnerSrc = path.join(pkgDir, 'src', 'cloud', 'tabgrid_cloud_runner.py');
const cloudRunnerDst = path.join(pkgDir, 'dist', 'cloud', 'tabgrid_cloud_runner.py');
mkdirSync(path.dirname(cloudRunnerDst), { recursive: true });
copyFileSync(cloudRunnerSrc, cloudRunnerDst);
