import { createHash } from 'node:crypto';
import { mkdtemp, mkdir, rm, symlink, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type { ExecutorContext } from '@tabgrid/engine';
import type { DeviceCapabilities, TaskRecord } from '@tabgrid/protocol';
import { CommandExecutor, probeNodeCapabilities } from '../src/node_worker.js';

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function makeContext(
  payload: Record<string, unknown>,
  opts: {
    onProgress?: (progress: number, message?: string) => void;
    capabilities?: Partial<DeviceCapabilities>;
    signal?: AbortSignal;
  } = {}
): ExecutorContext {
  const now = Date.now();
  const baseCaps = probeNodeCapabilities({ runBenchmark: false });
  const task: TaskRecord = {
    id: 'tsk-sec-1',
    jobId: 'job-sec-1',
    key: 'sec-1',
    executor: 'command',
    payload,
    assets: [],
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
    capabilities: {
      ...baseCaps,
      ...opts.capabilities
    },
    fetchAsset: async () => new ArrayBuffer(0),
    reportProgress: opts.onProgress ?? (() => {}),
    signal: opts.signal ?? new AbortController().signal
  };
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('CommandExecutor security hardening', () => {
  it('enforces bare command vs path-qualified allowlist entries without basename bypass', async () => {
    const bareExec = new CommandExecutor({
      enabled: true,
      allowedCommandPrefixes: ['python3']
    });

    const bypassCandidates = [
      '/tmp/evil/python3',
      '\\\\attacker\\share\\python3.exe',
      './python3',
      '../python3',
      'python3..evil'
    ];
    for (const badCmd of bypassCandidates) {
      await expect(
        bareExec.execute(makeContext({ command: badCmd, args: ['--version'] }))
      ).rejects.toThrow(/allowedCommandPrefixes/i);
    }

    const pathExec = new CommandExecutor({
      enabled: true,
      allowedCommandPrefixes: [process.execPath]
    });

    // Bare name must NOT match an allowlist entry that specifies a path.
    await expect(
      pathExec.execute(makeContext({ command: 'node', args: ['-v'] }))
    ).rejects.toThrow(/allowedCommandPrefixes/i);

    // Non-matching path with same basename must NOT match.
    await expect(
      pathExec.execute(makeContext({ command: '/tmp/evil/node', args: ['-v'] }))
    ).rejects.toThrow(/allowedCommandPrefixes/i);

    // Normalized equivalent path to the allowlisted path is permitted.
    const dotNormalizedCmd = path.join(
      path.dirname(process.execPath),
      '.',
      path.basename(process.execPath)
    );
    const res = await pathExec.execute(
      makeContext({
        command: dotNormalizedCmd,
        args: ['-e', 'console.log("ok")']
      })
    );
    expect(res.exitCode).toBe(0);
    expect(res.stdoutTail.trim()).toBe('ok');
  });

  it('blocks all dangerous env overrides case-insensitively', async () => {
    const exec = new CommandExecutor({ enabled: true });
    const blockedKeys = [
      'PATH',
      'path',
      'LD_PRELOAD',
      'ld_preload',
      'LD_LIBRARY_PATH',
      'LD_AUDIT',
      'DYLD_INSERT_LIBRARIES',
      'DYLD_LIBRARY_PATH',
      'DYLD_FRAMEWORK_PATH',
      'NODE_OPTIONS',
      'PYTHONPATH',
      'pythonpath',
      'PYTHONSTARTUP',
      'PYTHONHOME',
      'BASH_ENV',
      'ENV',
      'env',
      'RUBYOPT',
      'PERL5OPT',
      'JAVA_TOOL_OPTIONS',
      'GIT_SSH_COMMAND',
      'git_ssh_command'
    ];

    for (const key of blockedKeys) {
      await expect(
        exec.execute(
          makeContext({
            command: process.execPath,
            args: ['-e', 'console.log("blocked")'],
            env: { [key]: 'evil-value' }
          })
        )
      ).rejects.toThrow(/blocked for security reasons/i);
    }

    const safeRes = await exec.execute(
      makeContext({
        command: process.execPath,
        args: ['-e', 'console.log(process.env.TABGRID_SAFE_VAR)'],
        env: { TABGRID_SAFE_VAR: 'allowed-123' }
      })
    );
    expect(safeRes.stdoutTail.trim()).toBe('allowed-123');
  });

  it('strips NODE_TLS_REJECT_UNAUTHORIZED from inherited child process environment', async () => {
    const prev = process.env.NODE_TLS_REJECT_UNAUTHORIZED;
    process.env.NODE_TLS_REJECT_UNAUTHORIZED = '0';
    try {
      const exec = new CommandExecutor({ enabled: true });
      const res = await exec.execute(
        makeContext({
          command: process.execPath,
          args: [
            '-e',
            'console.log(JSON.stringify({ tls: process.env.NODE_TLS_REJECT_UNAUTHORIZED ?? null }))'
          ]
        })
      );
      expect(JSON.parse(res.stdoutTail.trim())).toEqual({ tls: null });
    } finally {
      if (prev === undefined) {
        delete process.env.NODE_TLS_REJECT_UNAUTHORIZED;
      } else {
        process.env.NODE_TLS_REJECT_UNAUTHORIZED = prev;
      }
    }
  });

  it('rejects verifyOutputs paths that escape cwd via ../, absolute paths, or symlinks', async () => {
    const rootDir = await makeTempDir('tabgrid-verify-root-');
    const workDir = path.join(rootDir, 'work');
    const siblingDir = path.join(rootDir, 'work-sibling');
    await mkdir(workDir, { recursive: true });
    await mkdir(siblingDir, { recursive: true });

    const outsideSecret = path.join(rootDir, 'secret.txt');
    const siblingSecret = path.join(siblingDir, 'sibling.txt');
    await writeFile(outsideSecret, 'top-secret-data', 'utf8');
    await writeFile(siblingSecret, 'sibling-secret-data', 'utf8');

    const exec = new CommandExecutor({ enabled: true });

    await expect(
      exec.execute(
        makeContext({
          command: process.execPath,
          args: ['-e', 'console.log("ok")'],
          cwd: workDir,
          verifyOutputs: ['../secret.txt']
        })
      )
    ).rejects.toThrow(/escapes working directory/i);

    await expect(
      exec.execute(
        makeContext({
          command: process.execPath,
          args: ['-e', 'console.log("ok")'],
          cwd: workDir,
          verifyOutputs: [outsideSecret]
        })
      )
    ).rejects.toThrow(/escapes working directory/i);

    await expect(
      exec.execute(
        makeContext({
          command: process.execPath,
          args: ['-e', 'console.log("ok")'],
          cwd: workDir,
          verifyOutputs: [siblingSecret]
        })
      )
    ).rejects.toThrow(/escapes working directory/i);

    // Symlink inside cwd pointing outside cwd must also be rejected when symlinks are supported.
    const symlinkPath = path.join(workDir, 'link-secret.txt');
    let symlinkCreated = false;
    try {
      await symlink(outsideSecret, symlinkPath, 'file');
      symlinkCreated = true;
    } catch {
      symlinkCreated = false;
    }
    if (symlinkCreated) {
      await expect(
        exec.execute(
          makeContext({
            command: process.execPath,
            args: ['-e', 'console.log("ok")'],
            cwd: workDir,
            verifyOutputs: ['link-secret.txt']
          })
        )
      ).rejects.toThrow(/escapes working directory/i);
    }

    // Valid relative and absolute paths strictly inside cwd succeed.
    const nestedDir = path.join(workDir, 'nested');
    await mkdir(nestedDir, { recursive: true });
    const insideFile = path.join(nestedDir, 'out.bin');
    const insideContent = 'verified-artifact';
    await writeFile(insideFile, insideContent, 'utf8');
    const expectedHash = createHash('sha256').update(insideContent, 'utf8').digest('hex');

    const okRes = await exec.execute(
      makeContext({
        command: process.execPath,
        args: ['-e', 'console.log("ok")'],
        cwd: workDir,
        verifyOutputs: ['nested/out.bin', insideFile]
      })
    );
    expect(okRes.provenance.outputFileHashes).toHaveLength(2);
    expect(okRes.provenance.outputFileHashes[0]?.sha256).toBe(expectedHash);
    expect(okRes.provenance.outputFileHashes[1]?.sha256).toBe(expectedHash);
  });

  it('parses carriage-return (\\r) tqdm progress lines and caps unbounded single-line buffers', async () => {
    const exec = new CommandExecutor({ enabled: true, maxOutputTailBytes: 1024 });
    const progressUpdates: Array<{ progress: number; message?: string }> = [];

    const script = [
      'process.stderr.write("step=1/4 loss=0.90\\rstep=2/4 loss=0.50\\r");',
      'process.stdout.write("x".repeat(200000) + "\\nstep=4/4 loss=0.10\\n");'
    ].join('\n');

    const res = await exec.execute(
      makeContext(
        {
          command: process.execPath,
          args: ['-e', script]
        },
        {
          onProgress: (progress, message) => {
            progressUpdates.push({ progress, message });
          }
        }
      )
    );

    expect(res.exitCode).toBe(0);
    expect(progressUpdates.some((u) => Math.abs(u.progress - 0.25) < 1e-6)).toBe(true);
    expect(progressUpdates.some((u) => Math.abs(u.progress - 0.5) < 1e-6)).toBe(true);
    expect(progressUpdates.some((u) => Math.abs(u.progress - 1) < 1e-6)).toBe(true);
    expect(res.lastMetrics).toEqual({
      step: 4,
      totalSteps: 4,
      loss: 0.1
    });
  });
});
