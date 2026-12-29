import {
  existsSync,
  mkdtempSync,
  readdirSync,
  rmSync,
  unlinkSync
} from 'node:fs';
import { createHash } from 'node:crypto';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DeviceCapabilities } from '@tabgrid/protocol';
import {
  DEFAULT_COMPLETED_JOB_RETENTION_MS,
  DEFAULT_RESULT_CAS_SPILL_THRESHOLD_BYTES,
  GridStore,
  isCasRefPointer
} from '../src/store.js';

function makeCaps(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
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
    tags: [],
    ...overrides
  };
}

describe('GridStore CAS spill, retention, and incremental auto-vacuum', () => {
  let tempDir: string;
  let dbPath: string;
  let assetsDir: string;

  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-12-29T09:00:00.000Z'));
    tempDir = mkdtempSync(join(tmpdir(), 'tabgrid-cas-spill-'));
    dbPath = join(tempDir, 'grid.db');
    assetsDir = join(tempDir, 'assets');
  });

  afterEach(() => {
    vi.useRealTimers();
    rmSync(tempDir, { recursive: true, force: true });
  });

  it('validates CAS reference pointers strictly', () => {
    const validHash = 'a'.repeat(64);
    expect(isCasRefPointer({ __casRef: validHash, sizeBytes: 40_000 })).toBe(true);
    expect(isCasRefPointer({ __casRef: validHash, sizeBytes: 0 })).toBe(true);
    expect(isCasRefPointer({ __casRef: validHash.toUpperCase(), sizeBytes: 10 })).toBe(false);
    expect(isCasRefPointer({ __casRef: 'a'.repeat(63), sizeBytes: 10 })).toBe(false);
    expect(isCasRefPointer({ __casRef: validHash, sizeBytes: -1 })).toBe(false);
    expect(isCasRefPointer({ __casRef: validHash, sizeBytes: 1.5 })).toBe(false);
    expect(isCasRefPointer({ __casRef: validHash, sizeBytes: 10, extra: true })).toBe(false);
    expect(isCasRefPointer(null)).toBe(false);
    expect(isCasRefPointer([validHash, 10])).toBe(false);
  });

  it('keeps results and checkpoints <= 32 KiB inline without creating CAS files', () => {
    expect(DEFAULT_RESULT_CAS_SPILL_THRESHOLD_BYTES).toBe(32 * 1024);
    expect(DEFAULT_COMPLETED_JOB_RETENTION_MS).toBe(14 * 24 * 60 * 60 * 1000);

    const store = new GridStore(dbPath, { assetsDir });
    try {
      const worker = store.registerWorker({ id: 'w-inline', capabilities: makeCaps() });
      store.createJob({
        id: 'j-inline',
        name: 'Inline Job',
        tasks: [{ id: 't-inline', executor: 'js-module', payload: {} }]
      });

      const grant = store.claimTask(worker.id)!;

      // Build checkpoint state whose JSON is exactly 32 KiB (32768 bytes).
      const prefix = '{"d":"';
      const suffix = '"}';
      const padLen = DEFAULT_RESULT_CAS_SPILL_THRESHOLD_BYTES - prefix.length - suffix.length;
      const exactState = { d: 'x'.repeat(padLen) };
      expect(Buffer.byteLength(JSON.stringify(exactState), 'utf8')).toBe(
        DEFAULT_RESULT_CAS_SPILL_THRESHOLD_BYTES
      );

      const saved = store.saveCheckpoint('t-inline', {
        workerId: worker.id,
        leaseToken: grant.leaseToken,
        seq: 1,
        progress: 0.5,
        state: exactState
      })!;
      expect(saved.checkpoint.state).toEqual(exactState);
      expect(saved.task.checkpoint?.state).toEqual(exactState);

      const exactResult = { d: 'r'.repeat(padLen) };
      expect(Buffer.byteLength(JSON.stringify(exactResult), 'utf8')).toBe(
        DEFAULT_RESULT_CAS_SPILL_THRESHOLD_BYTES
      );
      const completed = store.completeTask({
        workerId: worker.id,
        leaseToken: grant.leaseToken,
        result: exactResult
      })!;
      expect(completed.result).toEqual(exactResult);

      const casDir = join(assetsDir, 'cas');
      expect(existsSync(casDir)).toBe(false);

      const rawDb = new DatabaseSync(dbPath);
      try {
        const row = rawDb
          .prepare('SELECT checkpoint_json, result_json FROM tasks WHERE id = ?')
          .get('t-inline') as { checkpoint_json: string; result_json: string };
        expect(isCasRefPointer(JSON.parse(row.result_json))).toBe(false);
        expect(isCasRefPointer(JSON.parse(row.checkpoint_json).state)).toBe(false);
      } finally {
        rawDb.close();
      }
    } finally {
      store.close();
    }
  });

  it('spills > 32 KiB results and checkpoints to CAS, deduplicates, hydrates transparently, and keeps getSnapshot pointer-only', () => {
    const store = new GridStore(dbPath, { assetsDir });
    try {
      const worker = store.registerWorker({ id: 'w-cas', capabilities: makeCaps() });
      store.createJob({
        id: 'j-cas',
        name: 'CAS Spill Job',
        tasks: [
          { id: 't-1', executor: 'js-module', payload: {}, priority: 10, maxAttempts: 3 },
          { id: 't-2', executor: 'js-module', payload: {}, priority: 5, maxAttempts: 3 }
        ]
      });

      const bigState = { kind: 'checkpoint', data: 'c'.repeat(40_000) };
      const bigStateJson = JSON.stringify(bigState);
      const bigStateHash = createHash('sha256').update(bigStateJson, 'utf8').digest('hex');

      const bigResult = { kind: 'result', data: 'r'.repeat(42_000) };
      const bigResultJson = JSON.stringify(bigResult);
      const bigResultHash = createHash('sha256').update(bigResultJson, 'utf8').digest('hex');

      // Task 1: checkpoint, requeue, resume, checkpoint seq 2, complete.
      const g1 = store.claimTask(worker.id)!;
      expect(g1.task.id).toBe('t-1');

      const saved1 = store.saveCheckpoint('t-1', {
        workerId: worker.id,
        leaseToken: g1.leaseToken,
        seq: 1,
        progress: 0.4,
        state: bigState,
        unitsDone: 4,
        unitsTotal: 10,
        stage: 'map',
        message: 'halfway'
      })!;
      expect(saved1.checkpoint.state).toEqual(bigState);
      expect(saved1.task.checkpoint?.state).toEqual(bigState);

      // Verify SQLite stores pointer with inline checkpoint metadata.
      const rawDb = new DatabaseSync(dbPath);
      try {
        const row = rawDb
          .prepare('SELECT checkpoint_json FROM tasks WHERE id = ?')
          .get('t-1') as { checkpoint_json: string };
        const storedCkpt = JSON.parse(row.checkpoint_json);
        expect(storedCkpt.seq).toBe(1);
        expect(storedCkpt.progress).toBe(0.4);
        expect(storedCkpt.unitsDone).toBe(4);
        expect(storedCkpt.stage).toBe('map');
        expect(storedCkpt.message).toBe('halfway');
        expect(storedCkpt.state).toEqual({
          __casRef: bigStateHash,
          sizeBytes: Buffer.byteLength(bigStateJson, 'utf8')
        });
      } finally {
        rawDb.close();
      }

      // Duplicate/stale seq check still works without reading CAS.
      expect(
        store.saveCheckpoint('t-1', {
          workerId: worker.id,
          leaseToken: g1.leaseToken,
          seq: 1,
          progress: 0.5,
          state: { small: true }
        })
      ).toBeNull();

      // Requeue via failTaskWithEvents and confirm hydration.
      const failed1 = store.failTaskWithEvents({
        workerId: worker.id,
        leaseToken: g1.leaseToken,
        error: 'transient',
        retryable: true
      })!;
      expect(failed1.task.checkpoint?.state).toEqual(bigState);
      expect(failed1.task.progress).toBe(0.4);

      // Resume via claimTask and confirm hydration.
      const g1Resumed = store.claimTask(worker.id, { preferredTaskId: 't-1' })!;
      expect(g1Resumed.task.resumedFromCheckpoint).toBe(true);
      expect(g1Resumed.task.checkpoint?.state).toEqual(bigState);

      // Save identical bigState at seq 2 -> deduplicated!
      store.saveCheckpoint('t-1', {
        workerId: worker.id,
        leaseToken: g1Resumed.leaseToken,
        seq: 2,
        progress: 0.8,
        state: bigState
      });

      const done1 = store.completeTaskWithEvents({
        workerId: worker.id,
        leaseToken: g1Resumed.leaseToken,
        result: bigResult
      })!;
      expect(done1.task.result).toEqual(bigResult);
      expect(done1.task.checkpoint?.state).toEqual(bigState);

      // Task 2: save same bigState and complete with same bigResult -> deduplicated!
      const g2 = store.claimTask(worker.id)!;
      expect(g2.task.id).toBe('t-2');
      store.saveCheckpoint('t-2', {
        workerId: worker.id,
        leaseToken: g2.leaseToken,
        seq: 1,
        progress: 0.6,
        state: bigState
      });
      const done2 = store.completeTask({
        workerId: worker.id,
        leaseToken: g2.leaseToken,
        result: bigResult
      })!;
      expect(done2.result).toEqual(bigResult);

      // Confirm only 2 CAS files exist (1 checkpoint blob + 1 result blob).
      const casDir = join(assetsDir, 'cas');
      const casFiles = readdirSync(casDir).sort();
      expect(casFiles).toEqual([`${bigStateHash}.json`, `${bigResultHash}.json`].sort());

      // getTask & listJobTasks hydrate transparently.
      expect(store.getTask('t-1')?.result).toEqual(bigResult);
      expect(store.getTask('t-1')?.checkpoint?.state).toEqual(bigState);
      const jobTasks = store.listJobTasks('j-cas');
      expect(jobTasks.map((t) => t.result)).toEqual([bigResult, bigResult]);
      expect(jobTasks.map((t) => t.checkpoint?.state)).toEqual([bigState, bigState]);

      // getSnapshot does NOT hydrate from disk; returns pointer objects.
      const snapshot = store.getSnapshot();
      const snapTask1 = snapshot.recentTasks.find((t) => t.id === 't-1')!;
      expect(snapTask1.result).toEqual({
        __casRef: bigResultHash,
        sizeBytes: Buffer.byteLength(bigResultJson, 'utf8')
      });
      expect(snapTask1.checkpoint?.state).toEqual({
        __casRef: bigStateHash,
        sizeBytes: Buffer.byteLength(bigStateJson, 'utf8')
      });

      // Verify SQLite stores pointer for result_json.
      const rawDb2 = new DatabaseSync(dbPath);
      try {
        const rows = rawDb2
          .prepare('SELECT id, result_json FROM tasks ORDER BY seq ASC')
          .all() as Array<{ id: string; result_json: string }>;
        for (const row of rows) {
          expect(JSON.parse(row.result_json)).toEqual({
            __casRef: bigResultHash,
            sizeBytes: Buffer.byteLength(bigResultJson, 'utf8')
          });
        }
      } finally {
        rawDb2.close();
      }
    } finally {
      store.close();
    }
  });

  it('gracefully returns { __casRef, sizeBytes, missing: true } when a CAS blob is deleted', () => {
    const store = new GridStore(dbPath, { assetsDir });
    try {
      const worker = store.registerWorker({ id: 'w-miss', capabilities: makeCaps() });
      store.createJob({
        id: 'j-miss',
        name: 'Missing CAS Job',
        tasks: [{ id: 't-miss', executor: 'js-module', payload: {} }]
      });

      const bigState = { s: 's'.repeat(40_000) };
      const bigResult = { r: 'r'.repeat(40_000) };
      const stateJson = JSON.stringify(bigState);
      const resultJson = JSON.stringify(bigResult);
      const stateHash = createHash('sha256').update(stateJson, 'utf8').digest('hex');
      const resultHash = createHash('sha256').update(resultJson, 'utf8').digest('hex');

      const grant = store.claimTask(worker.id)!;
      store.saveCheckpoint('t-miss', {
        workerId: worker.id,
        leaseToken: grant.leaseToken,
        seq: 1,
        progress: 0.5,
        state: bigState
      });
      store.completeTask({
        workerId: worker.id,
        leaseToken: grant.leaseToken,
        result: bigResult
      });

      unlinkSync(join(assetsDir, 'cas', `${stateHash}.json`));
      unlinkSync(join(assetsDir, 'cas', `${resultHash}.json`));

      const task = store.getTask('t-miss')!;
      expect(task.result).toEqual({
        __casRef: resultHash,
        sizeBytes: Buffer.byteLength(resultJson, 'utf8'),
        missing: true
      });
      expect(task.checkpoint?.state).toEqual({
        __casRef: stateHash,
        sizeBytes: Buffer.byteLength(stateJson, 'utf8'),
        missing: true
      });
    } finally {
      store.close();
    }
  });

  it('prunes old terminal jobs according to completedJobRetentionMs while preserving active and recent jobs', () => {
    const retentionMs = 7 * 24 * 60 * 60 * 1000;
    const store = new GridStore(dbPath, {
      assetsDir,
      completedJobRetentionMs: retentionMs
    });
    try {
      const worker = store.registerWorker({ id: 'w-ret', capabilities: makeCaps() });

      // Old completed job.
      store.createJob({
        id: 'j-old-done',
        name: 'Old Completed',
        tasks: [{ id: 't-old-done', executor: 'js-module', payload: {} }]
      });
      const gDone = store.claimTask(worker.id)!;
      store.completeTask({ workerId: worker.id, leaseToken: gDone.leaseToken, result: 'ok' });

      // Old failed job.
      store.createJob({
        id: 'j-old-fail',
        name: 'Old Failed',
        tasks: [{ id: 't-old-fail', executor: 'js-module', payload: {}, maxAttempts: 1 }]
      });
      const gFail = store.claimTask(worker.id)!;
      store.failTask({
        workerId: worker.id,
        leaseToken: gFail.leaseToken,
        error: 'boom',
        retryable: false
      });

      // Old cancelled job.
      store.createJob({
        id: 'j-old-cancel',
        name: 'Old Cancelled',
        tasks: [{ id: 't-old-cancel', executor: 'js-module', payload: {} }]
      });
      store.cancelJob('j-old-cancel');

      // Active pending job (must NOT be pruned).
      store.createJob({
        id: 'j-pending',
        name: 'Pending Job',
        tasks: [{ id: 't-pending', executor: 'js-module', payload: {}, priority: 1 }]
      });

      // Active running job (must NOT be pruned).
      store.createJob({
        id: 'j-running',
        name: 'Running Job',
        tasks: [{ id: 't-running', executor: 'js-module', payload: {}, priority: 10 }]
      });
      store.claimTask(worker.id);

      // Advance past retentionMs and create a recent completed job.
      vi.advanceTimersByTime(retentionMs + 60_000);
      store.createJob({
        id: 'j-recent-done',
        name: 'Recent Completed',
        tasks: [{ id: 't-recent-done', executor: 'js-module', payload: {} }]
      });
      const w2 = store.registerWorker({ id: 'w-ret-2', capabilities: makeCaps() });
      const gRecent = store.claimTask(w2.id, { preferredTaskId: 't-recent-done' })!;
      store.completeTask({ workerId: w2.id, leaseToken: gRecent.leaseToken, result: 'fresh' });

      const maint = store.runDbMaintenance();
      expect(maint.prunedJobs.deletedCount).toBe(3);
      expect(maint.prunedJobs.deletedJobIds.sort()).toEqual([
        'j-old-cancel',
        'j-old-done',
        'j-old-fail'
      ]);

      expect(store.getJob('j-old-done')).toBeNull();
      expect(store.getJob('j-old-fail')).toBeNull();
      expect(store.getJob('j-old-cancel')).toBeNull();
      expect(store.getJob('j-pending')).not.toBeNull();
      expect(store.getJob('j-running')).not.toBeNull();
      expect(store.getJob('j-recent-done')).not.toBeNull();
    } finally {
      store.close();
    }
  });

  it('enables incremental auto-vacuum on fresh DBs, vacuums only when no tasks are leased, and converts legacy DBs when idle', () => {
    const store = new GridStore(dbPath, { assetsDir });
    try {
      const rawDb = new DatabaseSync(dbPath);
      try {
        const modeRow = rawDb.prepare('PRAGMA auto_vacuum').get() as { auto_vacuum: number };
        expect(modeRow.auto_vacuum).toBe(2);
      } finally {
        rawDb.close();
      }

      // Create and delete a job with large inline payloads to generate freelist pages.
      const worker = store.registerWorker({ id: 'w-vac', capabilities: makeCaps() });
      store.createJob({
        id: 'j-bulk',
        name: 'Bulk Inline Job',
        tasks: Array.from({ length: 12 }, (_, i) => ({
          id: `t-bulk-${i}`,
          executor: 'js-module' as const,
          payload: { blob: 'p'.repeat(20_000), index: i }
        }))
      });
      store.cancelJob('j-bulk');
      store.deleteJob('j-bulk');

      // While a task is leased, runIncrementalVacuum skips and enableIncrementalAutoVacuumAndVacuum refuses.
      store.createJob({
        id: 'j-active',
        name: 'Active Job',
        tasks: [{ id: 't-active', executor: 'js-module', payload: {} }]
      });
      const grant = store.claimTask(worker.id)!;

      const vacWhileLeased = store.runIncrementalVacuum(2000);
      expect(vacWhileLeased.ran).toBe(false);
      expect(vacWhileLeased.autoVacuumMode).toBe(2);
      expect(vacWhileLeased.freelistBefore).toBeGreaterThan(0);
      expect(vacWhileLeased.freelistAfter).toBe(vacWhileLeased.freelistBefore);

      const fullWhileActive = store.enableIncrementalAutoVacuumAndVacuum();
      expect(fullWhileActive).toEqual({
        vacuumed: false,
        reason: 'active_work_in_progress',
        activeJobs: 1,
        activeTasks: 1
      });

      // Complete the active task and run incremental vacuum when idle.
      store.completeTask({ workerId: worker.id, leaseToken: grant.leaseToken, result: 'done' });
      const vacIdle = store.runIncrementalVacuum(2000);
      expect(vacIdle.ran).toBe(true);
      expect(vacIdle.autoVacuumMode).toBe(2);
      expect(vacIdle.freelistBefore).toBeGreaterThan(0);
      expect(vacIdle.freelistAfter).toBeLessThan(vacIdle.freelistBefore);

      // Full enableIncrementalAutoVacuumAndVacuum succeeds when idle.
      const fullIdle = store.enableIncrementalAutoVacuumAndVacuum();
      expect(fullIdle.vacuumed).toBe(true);
      if (fullIdle.vacuumed) {
        expect(fullIdle.autoVacuumAfter).toBe(2);
        expect(fullIdle.pageCountAfter).toBeGreaterThan(0);
      }
    } finally {
      store.close();
    }

    // Verify upgrading a legacy DB with auto_vacuum = 0 (NONE).
    const legacyDbPath = join(tempDir, 'legacy.db');
    const legacyRaw = new DatabaseSync(legacyDbPath);
    legacyRaw.exec('PRAGMA auto_vacuum = NONE; CREATE TABLE legacy_seed (id INTEGER PRIMARY KEY, body TEXT);');
    legacyRaw.exec(`INSERT INTO legacy_seed (body) VALUES ('${'x'.repeat(8000)}');`);
    legacyRaw.close();

    const legacyStore = new GridStore(legacyDbPath, { assetsDir });
    try {
      const upgraded = legacyStore.enableIncrementalAutoVacuumAndVacuum();
      expect(upgraded.vacuumed).toBe(true);
      if (upgraded.vacuumed) {
        expect(upgraded.autoVacuumBefore).toBe(0);
        expect(upgraded.autoVacuumAfter).toBe(2);
      }
    } finally {
      legacyStore.close();
    }
  });
});
