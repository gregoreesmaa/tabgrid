import { mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

const SCHEMA_SQL = `
CREATE TABLE IF NOT EXISTS jobs (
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

CREATE TABLE IF NOT EXISTS workers (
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

CREATE TABLE IF NOT EXISTS tasks (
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

CREATE TABLE IF NOT EXISTS task_executions (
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

CREATE INDEX IF NOT EXISTS idx_jobs_status_priority
  ON jobs (status, priority DESC, created_at ASC);

CREATE INDEX IF NOT EXISTS idx_workers_status_heartbeat
  ON workers (status, last_heartbeat_at);

CREATE INDEX IF NOT EXISTS idx_tasks_status_priority
  ON tasks (status, priority DESC, created_at ASC, seq ASC);

CREATE INDEX IF NOT EXISTS idx_tasks_job_seq
  ON tasks (job_id, seq ASC);

CREATE INDEX IF NOT EXISTS idx_tasks_lease_expires
  ON tasks (status, lease_expires_at);

CREATE INDEX IF NOT EXISTS idx_tasks_worker_id
  ON tasks (worker_id);

CREATE INDEX IF NOT EXISTS idx_tasks_updated_at
  ON tasks (updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_task_executions_finished_at
  ON task_executions (finished_at);

CREATE INDEX IF NOT EXISTS idx_task_executions_worker_id
  ON task_executions (worker_id);

CREATE INDEX IF NOT EXISTS idx_task_executions_job_id
  ON task_executions (job_id);

CREATE INDEX IF NOT EXISTS idx_worker_telemetry_worker_time
  ON worker_telemetry (worker_id, sampled_at DESC);

CREATE INDEX IF NOT EXISTS idx_worker_telemetry_worker_id
  ON worker_telemetry (worker_id, id DESC);

CREATE INDEX IF NOT EXISTS idx_diagnostic_events_time
  ON diagnostic_events (timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_diagnostic_events_cat_time
  ON diagnostic_events (category, timestamp DESC);
`;

const TASK_MIGRATIONS: ReadonlyArray<{ name: string; definition: string }> = [
  { name: 'checkpoint_json', definition: 'TEXT' },
  { name: 'goal_json', definition: 'TEXT' },
  { name: 'resumed_from_checkpoint', definition: 'INTEGER NOT NULL DEFAULT 0' }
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

/**
 * Creates the normalized coordinator tables and indexes if they do not exist,
 * and applies safe idempotent column migrations for existing databases.
 */
export function initSchema(db: DatabaseSync): void {
  db.exec(SCHEMA_SQL);
  ensureColumns(db, 'tasks', TASK_MIGRATIONS);
  ensureColumns(db, 'workers', WORKER_MIGRATIONS);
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
  db.exec('PRAGMA journal_mode = WAL;');
  db.exec('PRAGMA synchronous = NORMAL;');
  db.exec('PRAGMA foreign_keys = ON;');
  db.exec('PRAGMA busy_timeout = 5000;');
  initSchema(db);
  return db;
}
