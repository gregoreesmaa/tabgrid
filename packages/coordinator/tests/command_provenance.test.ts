import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { afterEach, describe, expect, it } from 'vitest';
import type { ExecutorContext } from '@tabgrid/engine';
import type { DeviceCapabilities, TaskRecord } from '@tabgrid/protocol';
import { initSchema } from '../src/db.js';
import { CommandExecutor, probeNodeCapabilities } from '../src/node_worker.js';

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

function sha256Text(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex');
}

function makeContext(
  payload: Record<string, unknown>,
  opts: {
    capabilities?: Partial<DeviceCapabilities>;
    signal?: AbortSignal;
  } = {}
): ExecutorContext {
  const now = Date.now();
  const baseCaps = probeNodeCapabilities({ runBenchmark: false });
  const capabilities: DeviceCapabilities = {
    ...baseCaps,
    nativeGpuBackends: ['cuda'],
    gpuRenderer: 'NVIDIA RTX 4080 SUPER',
    ...opts.capabilities
  };
  const task: TaskRecord = {
    id: 'tsk-prov-1',
    jobId: 'job-prov-1',
    key: 'prov-1',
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
    capabilities,
    fetchAsset: async () => new ArrayBuffer(0),
    reportProgress: () => {},
    signal: opts.signal ?? new AbortController().signal
  };
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe('CommandExecutor provenance attestation & security', () => {
  it('computes full stdoutSha256, stderrSha256, outputFileHashes, and hardware provenance', async () => {
    const workDir = await makeTempDir('tabgrid-prov-ok-');
    const exec = new CommandExecutor({ enabled: true, maxOutputTailBytes: 64 });

    const outContent = 'alpha-line\n'.repeat(25) + 'done\n';
    const errContent = 'warn-line\n'.repeat(12);
    const expectedArtifactText = 'weights-header-v1\n0123456789abcdef\n';
    const script = [
      'const fs = require("node:fs");',
      `process.stdout.write(${JSON.stringify(outContent)});`,
      `process.stderr.write(${JSON.stringify(errContent)});`,
      `fs.writeFileSync("artifact.bin", ${JSON.stringify(expectedArtifactText)}, "utf8");`
    ].join('\n');

    const result = await exec.execute(
      makeContext({
        command: process.execPath,
        args: ['-e', script],
        cwd: workDir,
        verifyOutputs: ['artifact.bin'],
        requestedBackend: 'cuda'
      })
    );

    expect(result.exitCode).toBe(0);
    // Tail is bounded to 64 chars while hashes cover full stdout/stderr.
    expect(result.stdoutTail.length).toBeLessThanOrEqual(64);
    expect(result.provenance.stdoutSha256).toBe(sha256Text(outContent));
    expect(result.provenance.stderrSha256).toBe(sha256Text(errContent));
    expect(result.provenance.command).toBe(process.execPath);
    expect(result.provenance.args).toEqual(['-e', script]);
    expect(result.provenance.cwd).toBe(workDir);
    expect(result.provenance.hostname).toBe(os.hostname());
    expect(result.provenance.platform).toBe(os.platform());
    expect(result.provenance.arch).toBe(os.arch());
    expect(result.provenance.exitCode).toBe(0);
    expect(result.provenance.signal).toBeNull();
    expect(result.provenance.timedOut).toBe(false);
    expect(result.provenance.aborted).toBe(false);
    expect(result.provenance.durationMs).toBeGreaterThanOrEqual(0);
    expect(result.provenance.gpuBackends).toEqual(['cuda']);
    expect(result.provenance.gpuRenderer).toBe('NVIDIA RTX 4080 SUPER');
    expect(result.provenance.requestedBackend).toBe('cuda');
    // Temp dir outside any git repo reports null git metadata.
    expect(result.provenance.gitCommit).toBeNull();
    expect(result.provenance.gitDirty).toBeNull();
    expect(result.provenance.outputFileHashes).toEqual([
      {
        path: 'artifact.bin',
        resolvedPath: path.resolve(workDir, 'artifact.bin'),
        sha256: sha256Text(expectedArtifactText),
        sizeBytes: Buffer.byteLength(expectedArtifactText, 'utf8')
      }
    ]);
  });

  it('probes gitCommit and gitDirty accurately inside a git repository', async () => {
    const repoDir = await makeTempDir('tabgrid-prov-git-');
    execFileSync('git', ['init'], { cwd: repoDir, stdio: 'ignore' });
    execFileSync('git', ['config', 'user.email', 'test@example.com'], {
      cwd: repoDir,
      stdio: 'ignore'
    });
    execFileSync('git', ['config', 'user.name', 'Test User'], {
      cwd: repoDir,
      stdio: 'ignore'
    });
    await writeFile(path.join(repoDir, 'README.md'), 'hello\n', 'utf8');
    execFileSync('git', ['add', 'README.md'], { cwd: repoDir, stdio: 'ignore' });
    execFileSync('git', ['commit', '-m', 'init'], { cwd: repoDir, stdio: 'ignore' });
    const headShort = execFileSync('git', ['rev-parse', '--short', 'HEAD'], {
      cwd: repoDir,
      encoding: 'utf8'
    }).trim();

    const exec = new CommandExecutor({ enabled: true });
    const cleanRes = await exec.execute(
      makeContext({
        command: process.execPath,
        args: ['-e', 'console.log("clean")'],
        cwd: repoDir
      })
    );
    expect(cleanRes.provenance.gitCommit).toBe(headShort);
    expect(cleanRes.provenance.gitDirty).toBe(false);

    await writeFile(path.join(repoDir, 'README.md'), 'modified\n', 'utf8');
    const dirtyRes = await exec.execute(
      makeContext({
        command: process.execPath,
        args: ['-e', 'console.log("dirty")'],
        cwd: repoDir
      })
    );
    expect(dirtyRes.provenance.gitCommit).toBe(headShort);
    expect(dirtyRes.provenance.gitDirty).toBe(true);
  });

  it('fails when verifyOutputs file is missing or 0 bytes', async () => {
    const workDir = await makeTempDir('tabgrid-prov-missing-');
    const exec = new CommandExecutor({ enabled: true });

    await expect(
      exec.execute(
        makeContext({
          command: process.execPath,
          args: ['-e', 'console.log("ok")'],
          cwd: workDir,
          verifyOutputs: ['does-not-exist.onnx']
        })
      )
    ).rejects.toThrow(/missing/i);

    await expect(
      exec.execute(
        makeContext({
          command: process.execPath,
          args: [
            '-e',
            'require("node:fs").writeFileSync("empty.bin", Buffer.alloc(0));'
          ],
          cwd: workDir,
          verifyOutputs: ['empty.bin']
        })
      )
    ).rejects.toThrow(/0 bytes/i);
  });

  it('hard-fails on non-zero exit code and timeout with diagnostic details', async () => {
    const exec = new CommandExecutor({ enabled: true, sigkillGraceMs: 100 });

    await expect(
      exec.execute(
        makeContext({
          command: process.execPath,
          args: ['-e', 'console.error("fatal OOM"); process.exit(2);']
        })
      )
    ).rejects.toThrow(/code 2.*fatal OOM/i);

    await expect(
      exec.execute(
        makeContext({
          command: process.execPath,
          args: ['-e', 'setInterval(() => {}, 1000);'],
          timeoutMs: 80
        })
      )
    ).rejects.toThrow(/timed out/i);
  });

  it('rejects dangerous env overrides case-insensitively (LD_PRELOAD, DYLD_INSERT_LIBRARIES, NODE_OPTIONS)', async () => {
    const exec = new CommandExecutor({ enabled: true });

    for (const key of [
      'LD_PRELOAD',
      'ld_preload',
      'DYLD_INSERT_LIBRARIES',
      'dyld_insert_libraries',
      'NODE_OPTIONS',
      'node_options'
    ]) {
      await expect(
        exec.execute(
          makeContext({
            command: process.execPath,
            args: ['-e', 'console.log("should not run")'],
            env: { [key]: '/tmp/evil.so' }
          })
        )
      ).rejects.toThrow(new RegExp(`${key}.*blocked`, 'i'));
    }
  });
});

describe('db.ts initSchema CHECK constraint migration for command executor', () => {
  it('migrates pre-Wave-7 tasks, task_executions, and task_runs tables without losing existing rows or indexes', () => {
    const db = new DatabaseSync(':memory:');
    db.exec('PRAGMA foreign_keys = ON;');
    const now = Date.now();

    // Legacy 5-executor schema (pre-'command').
    db.exec(`
      CREATE TABLE jobs (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT,
        metadata_json TEXT,
        status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled')),
        priority REAL NOT NULL DEFAULT 0,
        total_tasks INTEGER NOT NULL,
        pending_tasks INTEGER NOT NULL,
        leased_tasks INTEGER NOT NULL,
        completed_tasks INTEGER NOT NULL,
        failed_tasks INTEGER NOT NULL,
        cancelled_tasks INTEGER NOT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        finished_at INTEGER
      );
      CREATE TABLE workers (
        id TEXT PRIMARY KEY,
        name TEXT,
        status TEXT NOT NULL CHECK (status IN ('online', 'busy', 'reconnecting', 'offline')),
        capabilities_json TEXT NOT NULL,
        active_task_id TEXT,
        active_lease_token TEXT,
        completed_tasks INTEGER NOT NULL DEFAULT 0,
        failed_tasks INTEGER NOT NULL DEFAULT 0,
        last_heartbeat_at INTEGER NOT NULL,
        connected_at INTEGER NOT NULL,
        user_agent TEXT,
        telemetry_json TEXT,
        goal_json TEXT
      );
      CREATE TABLE tasks (
        id TEXT PRIMARY KEY,
        job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
        task_key TEXT NOT NULL,
        seq INTEGER NOT NULL,
        executor TEXT NOT NULL CHECK (executor IN ('js-module', 'wasm-kernel', 'webgpu-compute', 'onnx-runtime', 'builtin-demo')),
        entrypoint TEXT,
        payload_json TEXT NOT NULL,
        assets_json TEXT NOT NULL,
        requirements_json TEXT,
        status TEXT NOT NULL CHECK (status IN ('pending', 'leased', 'completed', 'failed', 'cancelled')),
        priority REAL NOT NULL DEFAULT 0,
        attempts INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL DEFAULT 3,
        timeout_ms INTEGER NOT NULL DEFAULT 300000,
        worker_id TEXT REFERENCES workers(id) ON DELETE SET NULL,
        lease_token TEXT,
        lease_expires_at INTEGER,
        progress REAL NOT NULL DEFAULT 0,
        progress_message TEXT,
        checkpoint_json TEXT,
        goal_json TEXT,
        resumed_from_checkpoint INTEGER NOT NULL DEFAULT 0,
        result_json TEXT,
        error TEXT,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        started_at INTEGER,
        finished_at INTEGER,
        duration_ms REAL
      );
      CREATE TABLE task_executions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        task_id TEXT NOT NULL,
        job_id TEXT NOT NULL,
        task_key TEXT NOT NULL,
        executor TEXT NOT NULL CHECK (executor IN ('js-module', 'wasm-kernel', 'webgpu-compute', 'onnx-runtime', 'builtin-demo')),
        worker_id TEXT NOT NULL,
        worker_name TEXT NOT NULL,
        platform TEXT NOT NULL,
        gpu_renderer TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('completed', 'failed', 'expired')),
        attempt INTEGER NOT NULL,
        started_at INTEGER NOT NULL,
        finished_at INTEGER NOT NULL,
        duration_ms REAL NOT NULL,
        error TEXT
      );
      CREATE TABLE task_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        task_id TEXT NOT NULL,
        executor TEXT NOT NULL CHECK (executor IN ('js-module', 'wasm-kernel', 'webgpu-compute', 'onnx-runtime', 'builtin-demo'))
      );
      CREATE INDEX idx_custom_task_runs_task_id ON task_runs (task_id);
    `);

    db.prepare(
      `INSERT INTO jobs (
         id, name, status, priority, total_tasks, pending_tasks, leased_tasks,
         completed_tasks, failed_tasks, cancelled_tasks, created_at, updated_at
       ) VALUES ('job-1', 'Legacy', 'pending', 0, 1, 1, 0, 0, 0, 0, ?, ?)`
    ).run(now, now);

    db.prepare(
      `INSERT INTO tasks (
         id, job_id, task_key, seq, executor, payload_json, assets_json,
         status, priority, attempts, max_attempts, timeout_ms, progress,
         created_at, updated_at
       ) VALUES ('t-old', 'job-1', 'k-old', 0, 'onnx-runtime', '{"old":true}', '[]', 'completed', 0, 1, 3, 60000, 1, ?, ?)`
    ).run(now, now);

    db.prepare(
      `INSERT INTO task_executions (
         task_id, job_id, task_key, executor, worker_id, worker_name,
         platform, gpu_renderer, status, attempt, started_at, finished_at, duration_ms
       ) VALUES ('t-old', 'job-1', 'k-old', 'onnx-runtime', 'w-1', 'box', 'linux', '', 'completed', 1, ?, ?, 15)`
    ).run(now, now);

    db.prepare(
      `INSERT INTO task_runs (task_id, executor) VALUES ('t-old', 'onnx-runtime')`
    ).run();

    // Pre-migration insert of 'command' must fail the old CHECK constraint.
    expect(() =>
      db
        .prepare(
          `INSERT INTO tasks (
             id, job_id, task_key, seq, executor, payload_json, assets_json,
             status, priority, attempts, max_attempts, timeout_ms, progress,
             created_at, updated_at
           ) VALUES ('t-fail', 'job-1', 'k-fail', 1, 'command', '{}', '[]', 'pending', 0, 0, 3, 60000, 0, ?, ?)`
        )
        .run(now, now)
    ).toThrow(/CHECK constraint failed/i);

    // Run initSchema twice to confirm live migration + idempotency.
    initSchema(db);
    initSchema(db);

    // PRAGMA foreign_keys stays ON after migration.
    const fkAfter = db.prepare('PRAGMA foreign_keys').get() as { foreign_keys: number };
    expect(fkAfter.foreign_keys).toBe(1);

    // Existing rows preserved.
    const oldTask = db.prepare("SELECT id, executor, payload_json FROM tasks WHERE id = 't-old'").get() as {
      id: string;
      executor: string;
      payload_json: string;
    };
    expect(oldTask).toEqual({ id: 't-old', executor: 'onnx-runtime', payload_json: '{"old":true}' });

    const oldExec = db
      .prepare("SELECT task_id, executor FROM task_executions WHERE task_id = 't-old'")
      .get() as { task_id: string; executor: string };
    expect(oldExec).toEqual({ task_id: 't-old', executor: 'onnx-runtime' });

    const oldRun = db
      .prepare("SELECT task_id, executor FROM task_runs WHERE task_id = 't-old'")
      .get() as { task_id: string; executor: string };
    expect(oldRun).toEqual({ task_id: 't-old', executor: 'onnx-runtime' });

    // Inserting 'command' now succeeds across tasks, task_executions, and task_runs.
    db.prepare(
      `INSERT INTO tasks (
         id, job_id, task_key, seq, executor, payload_json, assets_json,
         status, priority, attempts, max_attempts, timeout_ms, progress,
         created_at, updated_at
       ) VALUES ('t-cmd', 'job-1', 'k-cmd', 2, 'command', '{"command":"echo"}', '[]', 'pending', 0, 0, 3, 60000, 0, ?, ?)`
    ).run(now, now);

    db.prepare(
      `INSERT INTO task_executions (
         task_id, job_id, task_key, executor, worker_id, worker_name,
         platform, gpu_renderer, status, attempt, started_at, finished_at, duration_ms
       ) VALUES ('t-cmd', 'job-1', 'k-cmd', 'command', 'w-1', 'box', 'linux', '', 'completed', 1, ?, ?, 42)`
    ).run(now, now);

    db.prepare(
      `INSERT INTO task_runs (task_id, executor) VALUES ('t-cmd', 'command')`
    ).run();

    const cmdTask = db.prepare("SELECT id, executor FROM tasks WHERE id = 't-cmd'").get() as {
      id: string;
      executor: string;
    };
    expect(cmdTask).toEqual({ id: 't-cmd', executor: 'command' });

    // Indexes preserved & recreated.
    const indexNames = (
      db
        .prepare("SELECT name FROM sqlite_master WHERE type = 'index'")
        .all() as Array<{ name: string }>
    ).map((r) => r.name);
    expect(indexNames).toContain('idx_tasks_status_priority');
    expect(indexNames).toContain('idx_tasks_job_seq');
    expect(indexNames).toContain('idx_task_executions_job_id');
    expect(indexNames).toContain('idx_custom_task_runs_task_id');

    db.close();
  });
});
