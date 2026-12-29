import { mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

const TASKS_BODY_SQL = `(
  id TEXT PRIMARY KEY,
  job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
  task_key TEXT NOT NULL,
  seq INTEGER NOT NULL,
  executor TEXT NOT NULL CHECK (executor IN ('js-module', 'wasm-kernel', 'webgpu-compute', 'onnx-runtime', 'builtin-demo', 'command')),
  entrypoint TEXT,
  payload_json TEXT NOT NULL,
  assets_json TEXT NOT NULL,
  base_executor TEXT,
  base_entrypoint TEXT,
  base_payload_json TEXT,
  base_assets_json TEXT,
  requirements_json TEXT,
  scheduling_json TEXT,
  variants_json TEXT,
  selected_variant_id TEXT,
  status TEXT NOT NULL CHECK (status IN ('pending', 'leased', 'completed', 'failed', 'cancelled')),
  priority REAL NOT NULL DEFAULT 0,
  attempts INTEGER NOT NULL DEFAULT 0,
  max_attempts INTEGER NOT NULL DEFAULT 3,
  timeout_ms INTEGER NOT NULL DEFAULT 300000,
  worker_id TEXT,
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
)`;

const TASK_EXECUTIONS_BODY_SQL = `(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id TEXT NOT NULL,
  job_id TEXT NOT NULL,
  task_key TEXT NOT NULL,
  executor TEXT NOT NULL CHECK (executor IN ('js-module', 'wasm-kernel', 'webgpu-compute', 'onnx-runtime', 'builtin-demo', 'command')),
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
)`;

const TASKS_INDEXES_SQL = `
CREATE INDEX IF NOT EXISTS idx_tasks_status_priority
  ON tasks (status, priority DESC, created_at ASC, seq ASC);

CREATE INDEX IF NOT EXISTS idx_tasks_job_seq
  ON tasks (job_id, seq ASC);

CREATE INDEX IF NOT EXISTS idx_tasks_lease_expires
  ON tasks (status, lease_expires_at);

CREATE INDEX IF NOT EXISTS idx_tasks_worker_id
  ON tasks (worker_id);

CREATE INDEX IF NOT EXISTS idx_tasks_worker_status
  ON tasks (worker_id, status);

CREATE INDEX IF NOT EXISTS idx_tasks_updated_at
  ON tasks (updated_at DESC);
`;

const TASK_EXECUTIONS_INDEXES_SQL = `
CREATE INDEX IF NOT EXISTS idx_task_executions_finished_at
  ON task_executions (finished_at);

CREATE INDEX IF NOT EXISTS idx_task_executions_worker_id
  ON task_executions (worker_id);

CREATE INDEX IF NOT EXISTS idx_task_executions_job_id
  ON task_executions (job_id);
`;

const WORKERS_BODY_SQL = `(
  id TEXT PRIMARY KEY,
  name TEXT,
  status TEXT NOT NULL CHECK (status IN ('online', 'busy', 'draining', 'reconnecting', 'offline')),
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
)`;

const WORKERS_INDEXES_SQL = `
CREATE INDEX IF NOT EXISTS idx_workers_status_heartbeat
  ON workers (status, last_heartbeat_at);
`;

const SCHEMA_SQL = `
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  owner TEXT,
  description TEXT,
  metadata_json TEXT,
  status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'completed', 'failed', 'cancelled')),
  priority REAL NOT NULL DEFAULT 0,
  depends_on_json TEXT,
  default_scheduling_json TEXT,
  default_variants_json TEXT,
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

CREATE TABLE IF NOT EXISTS workers ${WORKERS_BODY_SQL};

CREATE TABLE IF NOT EXISTS tasks ${TASKS_BODY_SQL};

CREATE TABLE IF NOT EXISTS task_executions ${TASK_EXECUTIONS_BODY_SQL};

CREATE TABLE IF NOT EXISTS worker_telemetry (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  worker_id TEXT NOT NULL,
  sampled_at INTEGER NOT NULL,
  active_task_id TEXT,
  telemetry_json TEXT NOT NULL,
  goal_json TEXT
);

CREATE TABLE IF NOT EXISTS diagnostic_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp INTEGER NOT NULL,
  source TEXT NOT NULL,
  level TEXT NOT NULL,
  category TEXT NOT NULL,
  message TEXT NOT NULL,
  stack TEXT,
  worker_id TEXT,
  task_id TEXT,
  job_id TEXT,
  context_json TEXT
);

CREATE TABLE IF NOT EXISTS worker_throughput_stats (
  worker_id TEXT NOT NULL REFERENCES workers(id) ON DELETE CASCADE,
  executor TEXT NOT NULL,
  profile TEXT NOT NULL DEFAULT '',
  ewma_duration_ms REAL NOT NULL,
  sample_count INTEGER NOT NULL DEFAULT 0,
  fail_ewma REAL NOT NULL DEFAULT 0,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (worker_id, executor, profile)
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_priority
  ON jobs (status, priority DESC, created_at ASC);

CREATE INDEX IF NOT EXISTS idx_workers_status_heartbeat
  ON workers (status, last_heartbeat_at);

${TASKS_INDEXES_SQL}

${TASK_EXECUTIONS_INDEXES_SQL}

CREATE INDEX IF NOT EXISTS idx_worker_telemetry_worker_time
  ON worker_telemetry (worker_id, sampled_at DESC);

CREATE INDEX IF NOT EXISTS idx_worker_telemetry_worker_id
  ON worker_telemetry (worker_id, id DESC);

CREATE INDEX IF NOT EXISTS idx_diagnostic_events_time
  ON diagnostic_events (timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_diagnostic_events_cat_time
  ON diagnostic_events (category, timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_diagnostic_events_worker_id
  ON diagnostic_events (worker_id, id DESC);
`;

const JOB_MIGRATIONS: ReadonlyArray<{ name: string; definition: string }> = [
  { name: 'owner', definition: 'TEXT' },
  { name: 'depends_on_json', definition: 'TEXT' },
  { name: 'default_scheduling_json', definition: 'TEXT' },
  { name: 'default_variants_json', definition: 'TEXT' }
];

const TASK_MIGRATIONS: ReadonlyArray<{ name: string; definition: string }> = [
  { name: 'checkpoint_json', definition: 'TEXT' },
  { name: 'goal_json', definition: 'TEXT' },
  { name: 'resumed_from_checkpoint', definition: 'INTEGER NOT NULL DEFAULT 0' },
  { name: 'scheduling_json', definition: 'TEXT' },
  { name: 'variants_json', definition: 'TEXT' },
  { name: 'selected_variant_id', definition: 'TEXT' },
  { name: 'base_executor', definition: 'TEXT' },
  { name: 'base_entrypoint', definition: 'TEXT' },
  { name: 'base_payload_json', definition: 'TEXT' },
  { name: 'base_assets_json', definition: 'TEXT' }
];

const WORKER_MIGRATIONS: ReadonlyArray<{ name: string; definition: string }> = [
  { name: 'telemetry_json', definition: 'TEXT' },
  { name: 'goal_json', definition: 'TEXT' }
];

function ensureColumns(
  db: DatabaseSync,
  tableName: string,
  columns: ReadonlyArray<{ name: string; definition: string }>
): void {
  const existing = new Set(
    (
      db.prepare(`PRAGMA table_info(${tableName})`).all() as Array<{ name: string }>
    ).map((row) => row.name)
  );
  for (const column of columns) {
    if (!existing.has(column.name)) {
      db.exec(`ALTER TABLE ${tableName} ADD COLUMN ${column.name} ${column.definition}`);
    }
  }
}

const EXECUTOR_CHECK_PATTERN = /CHECK\s*\(\s*executor\s+IN\s*\(/i;

function getTableSql(db: DatabaseSync, tableName: string): string | null {
  const row = db
    .prepare("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?")
    .get(tableName) as { sql?: string | null } | undefined;
  return typeof row?.sql === 'string' ? row.sql : null;
}

function needsExecutorCommandMigration(sql: string | null): boolean {
  if (!sql) {
    return false;
  }
  return EXECUTOR_CHECK_PATTERN.test(sql) && !/'command'/i.test(sql);
}

function getTableColumnNames(db: DatabaseSync, tableName: string): string[] {
  const rows = db.prepare(`PRAGMA table_info(${tableName})`).all() as Array<{ name: string }>;
  return rows.map((row) => row.name);
}

function getTableObjectSqls(
  db: DatabaseSync,
  tableName: string,
  objectType: 'index' | 'trigger'
): string[] {
  const rows = db
    .prepare(
      'SELECT sql FROM sqlite_master WHERE type = ? AND tbl_name = ? AND sql IS NOT NULL'
    )
    .all(objectType, tableName) as Array<{ sql: string }>;
  return rows.map((row) => row.sql);
}

function recreateTableWithBody(
  db: DatabaseSync,
  tableName: string,
  bodySql: string,
  defaultIndexesSql?: string
): void {
  const tmpName = `${tableName}__migrated`;
  const existingIndexes = getTableObjectSqls(db, tableName, 'index');
  const existingTriggers = getTableObjectSqls(db, tableName, 'trigger');

  db.exec(`DROP TABLE IF EXISTS ${tmpName};`);
  db.exec(`CREATE TABLE ${tmpName} ${bodySql};`);

  const sourceCols = new Set(getTableColumnNames(db, tableName));
  const targetCols = getTableColumnNames(db, tmpName).filter((col) => sourceCols.has(col));
  if (targetCols.length > 0) {
    const colsCsv = targetCols.map((c) => `"${c}"`).join(', ');
    db.exec(`INSERT INTO ${tmpName} (${colsCsv}) SELECT ${colsCsv} FROM ${tableName};`);
  }

  db.exec(`DROP TABLE ${tableName};`);
  db.exec(`ALTER TABLE ${tmpName} RENAME TO ${tableName};`);

  for (const indexSql of existingIndexes) {
    db.exec(indexSql);
  }
  if (defaultIndexesSql) {
    db.exec(defaultIndexesSql);
  }
  for (const triggerSql of existingTriggers) {
    db.exec(triggerSql);
  }
}

function recreateGenericExecutorTable(
  db: DatabaseSync,
  tableName: string,
  originalSql: string
): void {
  const tmpName = `${tableName}__migrated`;
  const existingIndexes = getTableObjectSqls(db, tableName, 'index');
  const existingTriggers = getTableObjectSqls(db, tableName, 'trigger');
  const patchedSql = originalSql
    .replace(
      new RegExp(
        `^(\\s*CREATE\\s+TABLE\\s+(?:IF\\s+NOT\\s+EXISTS\\s+)?)(?:"?${tableName}"?)`,
        'i'
      ),
      `$1${tmpName}`
    )
    .replace(
      /CHECK\s*\(\s*executor\s+IN\s*\(([^)]+)\)\s*\)/i,
      "CHECK (executor IN ($1, 'command'))"
    );

  db.exec(`DROP TABLE IF EXISTS ${tmpName};`);
  db.exec(patchedSql);

  const cols = getTableColumnNames(db, tableName);
  if (cols.length > 0) {
    const colsCsv = cols.map((c) => `"${c}"`).join(', ');
    db.exec(`INSERT INTO ${tmpName} (${colsCsv}) SELECT ${colsCsv} FROM ${tableName};`);
  }

  db.exec(`DROP TABLE ${tableName};`);
  db.exec(`ALTER TABLE ${tmpName} RENAME TO ${tableName};`);

  for (const indexSql of existingIndexes) {
    db.exec(indexSql);
  }
  for (const triggerSql of existingTriggers) {
    db.exec(triggerSql);
  }
}

function migrateExecutorCheckConstraints(db: DatabaseSync): void {
  const tasksSql = getTableSql(db, 'tasks');
  const taskExecutionsSql = getTableSql(db, 'task_executions');
  const taskRunsSql = getTableSql(db, 'task_runs');

  const migrateTasks = needsExecutorCommandMigration(tasksSql);
  const migrateTaskExecutions = needsExecutorCommandMigration(taskExecutionsSql);
  const migrateTaskRuns = needsExecutorCommandMigration(taskRunsSql);

  if (!migrateTasks && !migrateTaskExecutions && !migrateTaskRuns) {
    return;
  }

  const fkRow = db.prepare('PRAGMA foreign_keys').get() as { foreign_keys?: number } | undefined;
  const hadForeignKeys = fkRow?.foreign_keys === 1;
  db.exec('PRAGMA foreign_keys = OFF;');
  try {
    db.exec('BEGIN;');
    try {
      if (migrateTasks) {
        recreateTableWithBody(db, 'tasks', TASKS_BODY_SQL, TASKS_INDEXES_SQL);
      }
      if (migrateTaskExecutions) {
        recreateTableWithBody(
          db,
          'task_executions',
          TASK_EXECUTIONS_BODY_SQL,
          TASK_EXECUTIONS_INDEXES_SQL
        );
      }
      if (migrateTaskRuns && taskRunsSql) {
        recreateGenericExecutorTable(db, 'task_runs', taskRunsSql);
      }
      db.exec('COMMIT;');
    } catch (err) {
      try {
        db.exec('ROLLBACK;');
      } catch {
        // Ignore rollback error when transaction is already inactive.
      }
      throw err;
    }
  } finally {
    if (hadForeignKeys) {
      db.exec('PRAGMA foreign_keys = ON;');
    }
  }
}

function needsWorkerDrainingMigration(sql: string | null): boolean {
  if (!sql) {
    return false;
  }
  return /CHECK\s*\(\s*status\s+IN\s*\(/i.test(sql) && !/'draining'/i.test(sql);
}

function migrateWorkersStatusCheckConstraint(db: DatabaseSync): void {
  const workersSql = getTableSql(db, 'workers');
  if (!needsWorkerDrainingMigration(workersSql)) {
    return;
  }

  const fkRow = db.prepare('PRAGMA foreign_keys').get() as { foreign_keys?: number } | undefined;
  const hadForeignKeys = fkRow?.foreign_keys === 1;
  db.exec('PRAGMA foreign_keys = OFF;');
  try {
    db.exec('BEGIN;');
    try {
      recreateTableWithBody(db, 'workers', WORKERS_BODY_SQL, WORKERS_INDEXES_SQL);
      db.exec('COMMIT;');
    } catch (err) {
      try {
        db.exec('ROLLBACK;');
      } catch {
        // Ignore rollback error when transaction is already inactive.
      }
      throw err;
    }
  } finally {
    if (hadForeignKeys) {
      db.exec('PRAGMA foreign_keys = ON;');
    }
  }
}

/**
 * Creates the normalized coordinator tables and indexes if they do not exist,
 * and applies safe idempotent column and CHECK-constraint migrations for existing databases.
 */
export function initSchema(db: DatabaseSync): void {
  db.exec(SCHEMA_SQL);
  ensureColumns(db, 'jobs', JOB_MIGRATIONS);
  ensureColumns(db, 'tasks', TASK_MIGRATIONS);
  ensureColumns(db, 'workers', WORKER_MIGRATIONS);
  migrateWorkersStatusCheckConstraint(db);
  migrateExecutorCheckConstraints(db);
}

/**
 * Opens a SQLite database using Node 24's built-in `node:sqlite` driver,
 * configures WAL journaling and foreign-key enforcement, and ensures the schema exists.
 */
export function openDatabase(dbPath: string = ':memory:'): DatabaseSync {
  if (dbPath !== ':memory:') {
    mkdirSync(dirname(dbPath), { recursive: true });
  }
  const db = new DatabaseSync(dbPath);
  const pageCountRow = db.prepare('PRAGMA page_count').get() as
    | { page_count?: number }
    | undefined;
  if ((pageCountRow?.page_count ?? 0) === 0) {
    db.exec('PRAGMA auto_vacuum = INCREMENTAL;');
  }
  db.exec('PRAGMA journal_mode = WAL;');
  db.exec('PRAGMA synchronous = NORMAL;');
  db.exec('PRAGMA foreign_keys = ON;');
  db.exec('PRAGMA busy_timeout = 5000;');
  db.exec('PRAGMA journal_size_limit = 67108864;');
  if (dbPath !== ':memory:') {
    try {
      db.exec('PRAGMA wal_checkpoint(TRUNCATE);');
    } catch {
      // Best-effort WAL truncation on startup; never fail database open if busy.
    }
  }
  initSchema(db);
  return db;
}
