import { randomBytes } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { LeaseGrant, TaskRecord, WorkerRecord } from '@tabgrid/protocol';
import { ColabAdapter } from './colab_adapter.js';
import { KaggleAdapter } from './kaggle_adapter.js';
import { ModalAdapter } from './modal_adapter.js';
import {
  CloudSlotBusyError,
  ProviderFrozenError,
  type CloudAssetRef,
  type CloudAvailability,
  type CloudBatchResult,
  type CloudBridgeConfig,
  type CloudProviderAdapter,
  type CloudRunnerCredsPayload,
  type CloudRunnerEvent
} from './types.js';

export interface AssetTokenResponse {
  token: string;
  expiresAt: number;
  encKeyId?: string;
  aesKeyB64?: string;
}

export interface BatchAssetScope {
  readSha256s: string[];
  readPaths: string[];
  shouldEncrypt: boolean;
}

export type CloudBridgeRunOnceResult =
  | { status: 'idle' }
  | { status: 'unavailable'; availability: CloudAvailability }
  | {
      status: 'executed';
      batches: Array<{
        jobId: string;
        slug: string;
        taskIds: string[];
        result?: CloudBatchResult;
        error?: string;
      }>;
    };

/**
 * Locates `tabgrid_cloud_runner.py` relative to `import.meta.url`, handling both
 * `src/cloud/` (vitest/tsx) and compiled `dist/cloud/` layouts.
 */
export function resolveCloudRunnerPath(explicitPath?: string): string {
  if (explicitPath && explicitPath.trim().length > 0) {
    const resolved = path.resolve(explicitPath.trim());
    if (fs.existsSync(resolved)) {
      return resolved;
    }
    throw new Error(`Cloud runner script not found at explicit path: ${resolved}`);
  }

  const here = path.dirname(fileURLToPath(import.meta.url));
  const candidates = [
    path.resolve(here, 'tabgrid_cloud_runner.py'),
    path.resolve(here, '../../src/cloud/tabgrid_cloud_runner.py'),
    path.resolve(here, '../cloud/tabgrid_cloud_runner.py')
  ];

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }

  throw new Error(
    `Unable to locate tabgrid_cloud_runner.py. Checked: ${candidates.join(', ')}`
  );
}

/**
 * Computes the minimal scoped asset token permissions for a batch of tasks.
 */
export function collectBatchAssetScope(
  tasks: TaskRecord[],
  forceEncrypt = false
): BatchAssetScope {
  const shaSet = new Set<string>();
  const pathSet = new Set<string>();
  let shouldEncrypt = forceEncrypt;

  for (const task of tasks) {
    for (const rawAsset of task.assets ?? []) {
      const asset = rawAsset as CloudAssetRef;
      if (asset.ephemeralRamOnly === true || asset.encryption === 'aes256gcm') {
        shouldEncrypt = true;
      }
      if (typeof asset.sha256 === 'string' && asset.sha256.trim().length > 0) {
        shaSet.add(asset.sha256.trim().toLowerCase());
      }
      if (typeof asset.url === 'string' && asset.url.trim().length > 0) {
        const urlStr = asset.url.trim();
        let pathname = urlStr;
        if (/^https?:\/\//i.test(urlStr)) {
          try {
            pathname = new URL(urlStr).pathname;
          } catch {
            pathname = urlStr;
          }
        }
        if (pathname.includes('/assets/')) {
          pathSet.add(pathname);
        }
      }
    }
  }

  return {
    readSha256s: Array.from(shaSet),
    readPaths: Array.from(pathSet),
    shouldEncrypt
  };
}

export function createCloudProviderAdapter(
  config: CloudBridgeConfig
): CloudProviderAdapter {
  const shared = {
    cliBin: config.cliBin,
    freezeRules: config.freezeRules,
    freezeEnvRaw: config.freezeEnvRaw,
    disableDefaultColabFreeze: config.disableDefaultColabFreeze,
    tags: config.tags,
    now: config.now,
    commandRunner: config.commandRunner
  };

  switch (config.provider) {
    case 'colab':
      return new ColabAdapter({
        ...shared,
        gpu: config.gpu,
        highMem: config.highMem,
        maxSlots: config.maxSlots
      });
    case 'kaggle':
      return new KaggleAdapter({
        ...shared,
        kaggleUser: config.kaggleUser,
        pollIntervalMs: config.pollIntervalMs
      });
    case 'modal':
      return new ModalAdapter({
        ...shared,
        gpu: config.gpu,
        timeoutSec: config.taskTimeoutSec
      });
  }
}

function buildSlug(provider: string, jobId: string): string {
  const cleanJob = jobId
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 20);
  const rand = randomBytes(4).toString('hex');
  return `tg-${provider}-${cleanJob || 'job'}-${rand}`;
}

function sleepMs(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      resolve();
    };
    if (signal) {
      if (signal.aborted) {
        onAbort();
      } else {
        signal.addEventListener('abort', onAbort, { once: true });
      }
    }
  });
}

function extractOptionalNumber(
  obj: Record<string, unknown>,
  ...keys: string[]
): number | undefined {
  for (const key of keys) {
    const val = obj[key];
    if (typeof val === 'number' && Number.isFinite(val)) {
      return val;
    }
  }
  return undefined;
}

function extractOptionalString(
  obj: Record<string, unknown>,
  ...keys: string[]
): string | undefined {
  for (const key of keys) {
    const val = obj[key];
    if (typeof val === 'string') {
      return val;
    }
  }
  return undefined;
}

export class HttpError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'HttpError';
    this.status = status;
  }
}

function isHttp404(err: unknown): boolean {
  return err instanceof HttpError && err.status === 404;
}

export class CloudBridge {
  private readonly config: CloudBridgeConfig;
  private readonly adapter: CloudProviderAdapter;
  private readonly coordinatorUrl: string;
  private readonly assetBaseUrl: string;
  private readonly fetchFn: typeof fetch;
  private readonly coalesceBatch: number;
  private readonly pollIntervalMs: number;
  private readonly heartbeatIntervalMs: number;
  private readonly tokenTtlMs: number;
  private workerId?: string;
  private stopping = false;
  private activeBatchRunning = false;
  private idleHeartbeatInFlight = false;
  private idleHeartbeatTimer?: ReturnType<typeof setInterval>;
  private activeAbort?: AbortController;
  private carryoverLeases: LeaseGrant[] = [];

  constructor(config: CloudBridgeConfig, adapter?: CloudProviderAdapter) {
    this.config = config;
    this.adapter = adapter ?? createCloudProviderAdapter(config);
    this.coordinatorUrl = config.coordinatorUrl.replace(/\/+$/, '');
    this.assetBaseUrl = (config.publicUrl ?? config.coordinatorUrl).replace(
      /\/+$/,
      ''
    );
    this.fetchFn = config.fetchFn ?? fetch;
    this.coalesceBatch = Math.max(1, Math.floor(config.coalesceBatch ?? 1));
    this.pollIntervalMs = Math.max(0, config.pollIntervalMs ?? 5_000);
    this.heartbeatIntervalMs = Math.max(
      1_000,
      config.heartbeatIntervalMs ?? 30_000
    );
    this.tokenTtlMs = Math.max(60_000, config.tokenTtlMs ?? 6 * 3_600_000);
    this.workerId = config.workerId;
  }

  getWorkerId(): string | undefined {
    return this.workerId;
  }

  async registerWorker(): Promise<WorkerRecord> {
    const res = await this.postJson<WorkerRecord>('/api/workers/register', {
      ...(this.workerId ? { id: this.workerId } : {}),
      name: this.config.workerName ?? `cloud-bridge-${this.adapter.provider}`,
      capabilities: this.adapter.getCapabilities()
    });
    this.workerId = res.id;
    return res;
  }

  async start(): Promise<void> {
    this.stopping = false;
    const retryDelayMs = Math.max(500, this.pollIntervalMs);

    while (!this.stopping) {
      this.activeAbort = new AbortController();
      try {
        await this.registerWorker();
        break;
      } catch (err) {
        if (this.stopping) {
          this.activeAbort = undefined;
          return;
        }
        this.config.onLog?.(
          `CloudBridge initial registerWorker() failed, retrying in ${retryDelayMs}ms: ${
            err instanceof Error ? err.message : String(err)
          }`,
          'stderr'
        );
        await sleepMs(retryDelayMs, this.activeAbort.signal);
      } finally {
        this.activeAbort = undefined;
      }
    }

    if (this.stopping) {
      return;
    }

    this.idleHeartbeatTimer = setInterval(() => {
      void this.sendIdleHeartbeat();
    }, this.heartbeatIntervalMs);
    this.idleHeartbeatTimer.unref?.();

    try {
      while (!this.stopping) {
        this.activeAbort = new AbortController();
        try {
          const outcome = await this.runOnce(this.activeAbort.signal);
          if (this.stopping) {
            break;
          }
          if (outcome.status === 'idle' || outcome.status === 'unavailable') {
            await sleepMs(this.pollIntervalMs, this.activeAbort.signal);
          }
        } catch (err) {
          if (this.stopping) {
            break;
          }
          this.config.onLog?.(
            `CloudBridge iteration error: ${
              err instanceof Error ? err.message : String(err)
            }`,
            'stderr'
          );
          await sleepMs(this.pollIntervalMs, this.activeAbort.signal);
        } finally {
          this.activeAbort = undefined;
        }
      }
    } finally {
      this.clearIdleHeartbeatTimer();
      await this.markOffline();
    }
  }

  async stop(): Promise<void> {
    this.stopping = true;
    this.clearIdleHeartbeatTimer();
    this.activeAbort?.abort();
    await this.markOffline();
  }

  private clearIdleHeartbeatTimer(): void {
    if (this.idleHeartbeatTimer) {
      clearInterval(this.idleHeartbeatTimer);
      this.idleHeartbeatTimer = undefined;
    }
  }

  private async sendIdleHeartbeat(): Promise<void> {
    if (
      this.stopping ||
      this.activeBatchRunning ||
      !this.workerId ||
      this.idleHeartbeatInFlight
    ) {
      return;
    }
    this.idleHeartbeatInFlight = true;
    try {
      await this.sendHeartbeat({});
    } catch (err) {
      if (this.stopping) {
        return;
      }
      this.config.onLog?.(
        `Idle heartbeat failed: ${
          err instanceof Error ? err.message : String(err)
        }`,
        'stderr'
      );
    } finally {
      this.idleHeartbeatInFlight = false;
    }
  }

  async runOnce(signal?: AbortSignal): Promise<CloudBridgeRunOnceResult> {
    if (!this.workerId) {
      await this.registerWorker();
    }

    const availability = await this.adapter.checkAvailability();
    if (!availability.available) {
      await this.sendHeartbeat({}).catch(() => {});
      return { status: 'unavailable', availability };
    }

    const batchesToRun: LeaseGrant[][] = [];

    if (this.carryoverLeases.length > 0) {
      const first = this.carryoverLeases.shift()!;
      const group: LeaseGrant[] = [first];
      const remaining: LeaseGrant[] = [];
      for (const lease of this.carryoverLeases) {
        if (
          lease.task.jobId === first.task.jobId &&
          group.length < this.coalesceBatch
        ) {
          group.push(lease);
        } else {
          remaining.push(lease);
        }
      }
      this.carryoverLeases = remaining;
      batchesToRun.push(group);
    } else {
      let primary: LeaseGrant | null;
      try {
        primary = await this.claimOne();
      } catch (err) {
        if (isHttp404(err) && !this.stopping) {
          await this.registerWorker();
          return { status: 'idle' };
        }
        throw err;
      }
      if (!primary) {
        return { status: 'idle' };
      }
      const primaryGroup: LeaseGrant[] = [primary];
      const extraByJob = new Map<string, LeaseGrant[]>();

      for (let i = 1; i < this.coalesceBatch; i++) {
        if (signal?.aborted) {
          break;
        }
        let next: LeaseGrant | null;
        try {
          next = await this.claimOne();
        } catch (err) {
          if (isHttp404(err) && !this.stopping) {
            await this.registerWorker();
            break;
          }
          throw err;
        }
        if (!next) {
          break;
        }
        if (next.task.jobId === primary.task.jobId) {
          primaryGroup.push(next);
        } else {
          const existing = extraByJob.get(next.task.jobId) ?? [];
          existing.push(next);
          extraByJob.set(next.task.jobId, existing);
        }
      }

      batchesToRun.push(primaryGroup);
      for (const group of extraByJob.values()) {
        batchesToRun.push(group);
      }
    }

    const results: Array<{
      jobId: string;
      slug: string;
      taskIds: string[];
      result?: CloudBatchResult;
      error?: string;
    }> = [];

    for (const batch of batchesToRun) {
      const jobId = batch[0]!.task.jobId;
      const slug = buildSlug(this.adapter.provider, jobId);
      const taskIds = batch.map((l) => l.task.id);
      try {
        const result = await this.executeLeaseBatch(batch, slug, signal);
        results.push({ jobId, slug, taskIds, result });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        results.push({ jobId, slug, taskIds, error: msg });
        if (
          err instanceof CloudSlotBusyError ||
          err instanceof ProviderFrozenError
        ) {
          // Return remaining batches cleanly as retryable failures so they are never stuck leased.
          const currentIdx = batchesToRun.indexOf(batch);
          for (const unrun of batchesToRun.slice(currentIdx + 1)) {
            await this.failUnfinishedTasks(
              unrun,
              new Set(),
              `Provider unavailable before execution: ${msg}`
            );
          }
          break;
        }
      }
    }

    return { status: 'executed', batches: results };
  }

  private async executeLeaseBatch(
    leases: LeaseGrant[],
    slug: string,
    signal?: AbortSignal
  ): Promise<CloudBatchResult> {
    this.activeBatchRunning = true;
    try {
      return await this.executeLeaseBatchInner(leases, slug, signal);
    } finally {
      this.activeBatchRunning = false;
    }
  }

  private async executeLeaseBatchInner(
    leases: LeaseGrant[],
    slug: string,
    signal?: AbortSignal
  ): Promise<CloudBatchResult> {
    const jobId = leases[0]!.task.jobId;
    const tasks = leases.map((l) => l.task);
    const leaseByTaskId = new Map<string, LeaseGrant>(
      leases.map((l) => [l.task.id, l])
    );
    const finalizedTaskIds = new Set<string>();

    let creds: CloudRunnerCredsPayload;
    let runnerPath: string;
    try {
      runnerPath = resolveCloudRunnerPath(this.config.runnerPath);
      const scope = collectBatchAssetScope(
        tasks,
        this.config.encryptAssets === true
      );
      const tokenRes = await this.postJson<AssetTokenResponse>(
        '/api/assets/tokens',
        {
          jobId,
          ttlMs: this.tokenTtlMs,
          readSha256s: scope.readSha256s,
          readPaths: scope.readPaths,
          allowUpload: true,
          encrypt: scope.shouldEncrypt
        }
      );

      const cfAccessClientId =
        this.config.cfAccessClientId ?? process.env.CF_ACCESS_CLIENT_ID;
      const cfAccessClientSecret =
        this.config.cfAccessClientSecret ?? process.env.CF_ACCESS_CLIENT_SECRET;

      const dedupedAssets: CloudAssetRef[] = [];
      const seenAssets = new Map<string, CloudAssetRef>();
      for (const t of tasks) {
        for (const rawAsset of t.assets ?? []) {
          const asset = rawAsset as CloudAssetRef;
          const existing = seenAssets.get(asset.id);
          if (existing) {
            if (
              existing.url !== asset.url ||
              (existing.sha256 ?? '').toLowerCase() !==
                (asset.sha256 ?? '').toLowerCase()
            ) {
              throw new Error(
                `Conflicting asset definition for id "${asset.id}" in coalesced job "${jobId}"`
              );
            }
            continue;
          }
          seenAssets.set(asset.id, asset);
          dedupedAssets.push(asset);
        }
      }

      creds = {
        version: 1,
        provider: this.adapter.provider,
        coordinator_url: this.assetBaseUrl,
        job_id: jobId,
        worker_id: this.workerId!,
        asset_token: tokenRes.token,
        asset_token_expires_at: tokenRes.expiresAt,
        encrypt_assets: scope.shouldEncrypt,
        ...(tokenRes.aesKeyB64 !== undefined
          ? { aes_key_b64: tokenRes.aesKeyB64 }
          : {}),
        ...(tokenRes.encKeyId !== undefined
          ? { enc_key_id: tokenRes.encKeyId }
          : {}),
        ...(cfAccessClientId ? { cf_access_client_id: cfAccessClientId } : {}),
        ...(cfAccessClientSecret
          ? { cf_access_client_secret: cfAccessClientSecret }
          : {}),
        assets: dedupedAssets,
        tasks: tasks.map((t) => ({
          task_id: t.id,
          task_key: t.key,
          executor: t.executor,
          ...(t.entrypoint !== undefined ? { entrypoint: t.entrypoint } : {}),
          payload:
            t.payload.timeoutMs === undefined
              ? { ...t.payload, timeoutMs: t.timeoutMs }
              : t.payload,
          ...(t.requirements !== undefined
            ? { requirements: t.requirements as Record<string, unknown> }
            : {}),
          timeout_ms: t.timeoutMs,
          ...(t.checkpoint !== undefined ? { checkpoint: t.checkpoint } : {})
        }))
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      await this.failUnfinishedTasks(leases, finalizedTaskIds, msg);
      throw err;
    }

    let eventChain: Promise<void> = Promise.resolve();
    const enqueueEvent = (ev: CloudRunnerEvent) => {
      this.config.onEvent?.(ev);
      eventChain = eventChain
        .then(() => this.forwardEvent(ev, leaseByTaskId, finalizedTaskIds))
        .catch((err) => {
          this.config.onLog?.(
            `Failed to forward ${ev.type} event: ${
              err instanceof Error ? err.message : String(err)
            }`,
            'stderr'
          );
        });
    };

    const hbTimer = setInterval(() => {
      for (const lease of leases) {
        if (!finalizedTaskIds.has(lease.task.id)) {
          void this.sendHeartbeat({ leaseToken: lease.leaseToken }).catch(
            () => {}
          );
        }
      }
    }, this.heartbeatIntervalMs);
    hbTimer.unref?.();

    let batchResult: CloudBatchResult | undefined;
    let batchError: unknown;
    try {
      batchResult = await this.adapter.executeBatch({
        slug,
        jobId,
        tasks,
        creds,
        runnerPath,
        signal,
        onEvent: enqueueEvent,
        onLog: this.config.onLog
      });
    } catch (err) {
      batchError = err;
    } finally {
      clearInterval(hbTimer);
      await eventChain;
    }

    const fallbackReason =
      batchError !== undefined
        ? batchError instanceof Error
          ? batchError.message
          : String(batchError)
        : `Cloud batch "${slug}" exited without finalizing task`;
    await this.failUnfinishedTasks(leases, finalizedTaskIds, fallbackReason);

    if (batchError !== undefined) {
      throw batchError;
    }
    return batchResult!;
  }

  private async forwardEvent(
    ev: CloudRunnerEvent,
    leaseByTaskId: Map<string, LeaseGrant>,
    finalizedTaskIds: Set<string>
  ): Promise<void> {
    if (ev.type === 'exit') {
      return;
    }
    const targetLease = ev.taskId
      ? leaseByTaskId.get(ev.taskId)
      : leaseByTaskId.size === 1
        ? leaseByTaskId.values().next().value
        : undefined;
    if (!targetLease) {
      return;
    }
    const taskId = targetLease.task.id;

    if (ev.type === 'progress') {
      await this.sendHeartbeat({
        leaseToken: targetLease.leaseToken,
        ...(ev.progress !== undefined ? { progress: ev.progress } : {}),
        ...(ev.message !== undefined ? { progressMessage: ev.message } : {})
      });
      return;
    }

    if (ev.type === 'checkpoint') {
      const seq = extractOptionalNumber(ev.payload, 'seq') ?? 1;
      const progress = extractOptionalNumber(ev.payload, 'progress') ?? 0;
      const unitsDone = extractOptionalNumber(
        ev.payload,
        'unitsDone',
        'units_done'
      );
      const unitsTotal = extractOptionalNumber(
        ev.payload,
        'unitsTotal',
        'units_total'
      );
      const stage = extractOptionalString(ev.payload, 'stage');
      const message = extractOptionalString(ev.payload, 'message', 'msg');
      await this.postJson(`/api/tasks/${encodeURIComponent(taskId)}/checkpoint`, {
        workerId: this.workerId,
        leaseToken: targetLease.leaseToken,
        seq,
        progress,
        state: 'state' in ev.payload ? ev.payload.state : ev.payload,
        ...(unitsDone !== undefined ? { unitsDone } : {}),
        ...(unitsTotal !== undefined ? { unitsTotal } : {}),
        ...(stage !== undefined ? { stage } : {}),
        ...(message !== undefined ? { message } : {})
      });
      return;
    }

    if (ev.type === 'task_done') {
      if (finalizedTaskIds.has(taskId)) {
        return;
      }
      const durationMs = extractOptionalNumber(
        ev.payload,
        'durationMs',
        'duration_ms'
      );
      const metrics =
        typeof ev.payload.metrics === 'object' &&
        ev.payload.metrics !== null &&
        !Array.isArray(ev.payload.metrics)
          ? ev.payload.metrics
          : undefined;
      await this.postJson(`/api/tasks/${encodeURIComponent(taskId)}/complete`, {
        taskId,
        workerId: this.workerId,
        leaseToken: targetLease.leaseToken,
        result: 'result' in ev.payload ? ev.payload.result : ev.payload,
        ...(durationMs !== undefined ? { durationMs } : {}),
        ...(metrics !== undefined ? { metrics } : {})
      });
      finalizedTaskIds.add(taskId);
      return;
    }

    if (ev.type === 'task_fail') {
      if (finalizedTaskIds.has(taskId)) {
        return;
      }
      const errorMsg =
        extractOptionalString(ev.payload, 'error', 'message') ??
        'Cloud runner reported task failure';
      const retryable =
        typeof ev.payload.retryable === 'boolean'
          ? ev.payload.retryable
          : true;
      const durationMs = extractOptionalNumber(
        ev.payload,
        'durationMs',
        'duration_ms'
      );
      await this.postJson(`/api/tasks/${encodeURIComponent(taskId)}/fail`, {
        taskId,
        workerId: this.workerId,
        leaseToken: targetLease.leaseToken,
        error: errorMsg,
        retryable,
        ...(durationMs !== undefined ? { durationMs } : {})
      });
      finalizedTaskIds.add(taskId);
    }
  }

  private async failUnfinishedTasks(
    leases: LeaseGrant[],
    finalizedTaskIds: Set<string>,
    reason: string
  ): Promise<void> {
    for (const lease of leases) {
      if (finalizedTaskIds.has(lease.task.id)) {
        continue;
      }
      try {
        await this.postJson(
          `/api/tasks/${encodeURIComponent(lease.task.id)}/fail`,
          {
            taskId: lease.task.id,
            workerId: this.workerId,
            leaseToken: lease.leaseToken,
            error: reason,
            retryable: true
          }
        );
        finalizedTaskIds.add(lease.task.id);
      } catch {
        // Best-effort lease release on coordinator failure.
      }
    }
  }

  private buildHeaders(): Record<string, string> {
    const headers: Record<string, string> = {
      'content-type': 'application/json'
    };
    const token = this.config.authToken?.trim();
    if (token) {
      headers.Authorization = `Bearer ${token}`;
    }
    return headers;
  }

  private async claimOne(): Promise<LeaseGrant | null> {
    const res = await this.fetchFn(
      `${this.coordinatorUrl}/api/workers/${encodeURIComponent(
        this.workerId!
      )}/claim`,
      {
        method: 'POST',
        headers: this.buildHeaders(),
        body: JSON.stringify({ allowConcurrent: true })
      }
    );
    if (res.status === 204) {
      return null;
    }
    if (!res.ok) {
      const text = await res.text().catch(() => '');
      throw new HttpError(res.status, `claim failed (${res.status}): ${text}`);
    }
    const body = (await res.json()) as { lease?: LeaseGrant };
    return body.lease ?? null;
  }

  private async sendHeartbeat(payload: Record<string, unknown>): Promise<void> {
    if (!this.workerId) {
      return;
    }
    try {
      await this.postJson(
        `/api/workers/${encodeURIComponent(this.workerId)}/heartbeat`,
        payload
      );
    } catch (err) {
      if (isHttp404(err) && !this.stopping) {
        await this.registerWorker();
        return;
      }
      throw err;
    }
  }

  private async markOffline(): Promise<void> {
    if (!this.workerId) {
      return;
    }
    const workerId = this.workerId;
    try {
      await this.postJson(
        `/api/workers/${encodeURIComponent(workerId)}/offline`,
        {}
      );
    } catch {
      // Best-effort offline marker.
    }
  }

  private async postJson<T = unknown>(
    pathname: string,
    body: Record<string, unknown>
  ): Promise<T> {
    const res = await this.fetchFn(`${this.coordinatorUrl}${pathname}`, {
      method: 'POST',
      headers: this.buildHeaders(),
      body: JSON.stringify(body)
    });
    if (!res.ok) {
      const text = await res.text().catch(() => '');
      throw new HttpError(
        res.status,
        `POST ${pathname} failed (${res.status}): ${text}`
      );
    }
    return (await res.json()) as T;
  }
}
