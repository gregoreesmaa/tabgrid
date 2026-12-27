import { For, Show, createEffect, createMemo, createSignal, createUniqueId } from 'solid-js';
import type { DeviceCapabilities, WorkerRecord } from '@tabgrid/protocol';
import {
  deduplicateFleetWorkers,
  formatBytes,
  formatGflops,
  formatGpuLabel,
  formatRelativeTime,
  formatTimestamp,
  getNativeGpuBackend,
  hasNativeGpu
} from '../utils/format';
import { FleetRadar } from './FleetRadar';
import { LiveTelemetryDrawer, type LiveInspectTarget } from './LiveTelemetryDrawer';

export interface FleetPanelProps {
  workers: WorkerRecord[];
  localWorkerId: string | null;
  connected: boolean;
  coordinatorUrl?: string;
  authToken?: string;
  onRemoveOfflineWorker?: (workerId: string) => void | Promise<unknown>;
  onPruneOfflineWorkers?: () => void | Promise<unknown>;
  onDrainWorker?: (workerId: string, whenIdle?: boolean) => void | Promise<unknown>;
  onHardReloadWorker?: (workerId: string) => void | Promise<unknown>;
}

const STORAGE_KEY_AUTH_TOKEN = 'tabgrid.authToken';

function readStandaloneAuthToken(explicitToken?: string): string {
  const trimmed = explicitToken?.trim() ?? '';
  if (trimmed.length > 0) {
    return trimmed;
  }
  try {
    return typeof window !== 'undefined'
      ? (window.sessionStorage.getItem(STORAGE_KEY_AUTH_TOKEN) ?? '').trim()
      : '';
  } catch {
    return '';
  }
}

function buildStandaloneHeaders(explicitToken?: string): HeadersInit | undefined {
  const token = readStandaloneAuthToken(explicitToken);
  return token ? { Authorization: `Bearer ${token}` } : undefined;
}

function normalizeCoordinatorUrl(raw?: string): string {
  return (raw ?? '').trim().replace(/\/+$/, '');
}

function workerBadgeClass(status: WorkerRecord['status']): string {
  switch (status) {
    case 'online':
      return 'border-emerald-500/25 bg-emerald-500/[0.08] text-emerald-300 light:text-emerald-700';
    case 'busy':
      return 'border-indigo-500/25 bg-indigo-500/[0.08] text-indigo-300 light:text-indigo-700';
    case 'draining':
      return 'border-amber-500/25 bg-amber-500/[0.08] text-amber-300 light:text-amber-700';
    case 'reconnecting':
      return 'border-amber-500/25 bg-amber-500/[0.08] text-amber-300 light:text-amber-700';
    case 'offline':
    default:
      return 'border-border bg-subtle text-muted';
  }
}

function workerDotColor(status: WorkerRecord['status']): string {
  switch (status) {
    case 'online':
      return '#10b981';
    case 'busy':
      return '#6366f1';
    case 'draining':
      return '#f59e0b';
    case 'reconnecting':
      return '#fbbf24';
    case 'offline':
    default:
      return '#64748b';
  }
}

interface BatteryBadgeInfo {
  label: string;
  ariaLabel: string;
  low: boolean;
}

function getBatteryBadge(worker: WorkerRecord): BatteryBadgeInfo | null {
  const level = worker.telemetry?.batteryLevel;
  if (typeof level !== 'number' || !Number.isFinite(level) || level < 0 || level > 1) {
    return null;
  }
  const pct = Math.round(level * 100);
  const charging = worker.telemetry?.batteryCharging === true;
  return {
    label: charging ? `\u26a1 ${pct}%` : `${pct}%`,
    ariaLabel: charging ? `Battery ${pct}%, charging` : `Battery ${pct}%`,
    low: level < 0.25 && !charging
  };
}

function formatWorkerTelemetryBits(worker: WorkerRecord): string[] {
  const parts: string[] = [];
  const tel = worker.telemetry;
  if (tel) {
    if (typeof tel.networkRttMs === 'number' && Number.isFinite(tel.networkRttMs)) {
      parts.push(`RTT ${Math.round(tel.networkRttMs)} ms`);
    }
    const resourceBits: string[] = [];
    if (typeof tel.heapUsedMb === 'number' && Number.isFinite(tel.heapUsedMb)) {
      resourceBits.push(`${Math.round(tel.heapUsedMb)} MB`);
    }
    if (typeof tel.cpuLoadPct === 'number' && Number.isFinite(tel.cpuLoadPct)) {
      resourceBits.push(`${Math.round(tel.cpuLoadPct)}% CPU`);
    }
    if (resourceBits.length > 0) {
      parts.push(resourceBits.join(' \u00b7 '));
    }
  }
  return parts;
}

function formatWorkerGoalLabel(worker: WorkerRecord): string | null {
  const goal = worker.goal;
  if (!goal) {
    return null;
  }
  const bits: string[] = [];
  if (goal.stage) {
    bits.push(goal.stage);
  }
  if (
    typeof goal.unitsDone === 'number' &&
    Number.isFinite(goal.unitsDone) &&
    typeof goal.unitsTotal === 'number' &&
    Number.isFinite(goal.unitsTotal)
  ) {
    bits.push(`${goal.unitsDone}/${goal.unitsTotal}`);
  } else if (Number.isFinite(goal.progress)) {
    bits.push(`${Math.round(Math.max(0, Math.min(1, goal.progress)) * 100)}%`);
  }
  return bits.length > 0 ? bits.join(' \u00b7 ') : null;
}

const NATIVE_GPU_BACKENDS = new Set([
  'cuda',
  'metal',
  'mps',
  'mlx',
  'rocm',
  'directml'
]);

function hasFleetNativeGpu(caps: DeviceCapabilities): boolean {
  if (hasNativeGpu(caps)) {
    return true;
  }
  if (
    Array.isArray(caps.nativeGpuBackends) &&
    caps.nativeGpuBackends.some((backend) =>
      NATIVE_GPU_BACKENDS.has(String(backend).trim().toLowerCase())
    )
  ) {
    return true;
  }
  if (!caps.webgpu && caps.gpuVendor?.trim().toLowerCase() === 'apple') {
    return true;
  }
  return false;
}

function hasFleetAnyGpu(caps: DeviceCapabilities): boolean {
  return Boolean(caps.webgpu || hasFleetNativeGpu(caps));
}

function formatFleetGpuLabel(caps: DeviceCapabilities): string {
  const label = formatGpuLabel(caps);
  if (label !== 'No GPU') {
    return label;
  }
  const vendor = caps.gpuVendor?.trim() ?? '';
  if (vendor.toLowerCase() === 'apple') {
    return 'Apple Silicon GPU';
  }
  if (vendor) {
    return vendor;
  }
  if (
    Array.isArray(caps.nativeGpuBackends) &&
    caps.nativeGpuBackends.some((b) =>
      ['metal', 'mps', 'mlx'].includes(String(b).trim().toLowerCase())
    )
  ) {
    return 'Apple Silicon GPU';
  }
  if (Array.isArray(caps.nativeGpuBackends) && caps.nativeGpuBackends.length > 0) {
    return 'Native GPU';
  }
  return 'No GPU';
}

function getHardwareAcceleratorBadges(caps: DeviceCapabilities): string[] {
  const badges: string[] = [];
  const seen = new Set<string>();
  const add = (badge: string) => {
    if (!seen.has(badge)) {
      seen.add(badge);
      badges.push(badge);
    }
  };

  const backends = new Set(
    (caps.nativeGpuBackends ?? []).map((b) => String(b).trim().toLowerCase())
  );
  const frameworks = new Set(
    (caps.mlFrameworks ?? []).map((f) => String(f).trim().toLowerCase())
  );
  const lowerTags = new Set(
    (Array.isArray(caps.tags) ? caps.tags : [])
      .filter((t): t is string => typeof t === 'string')
      .map((t) => t.trim().toLowerCase())
  );
  const detectedBackend = !caps.webgpu ? getNativeGpuBackend(caps) : null;

  if (
    backends.has('cuda') ||
    frameworks.has('pytorch-cuda') ||
    lowerTags.has('cuda') ||
    detectedBackend === 'CUDA'
  ) {
    add('CUDA');
  }
  if (
    backends.has('mps') ||
    frameworks.has('pytorch-mps') ||
    lowerTags.has('mps')
  ) {
    add('MPS');
  }
  if (
    backends.has('mlx') ||
    frameworks.has('mlx') ||
    lowerTags.has('mlx')
  ) {
    add('MLX');
  }
  if (
    (backends.has('metal') || lowerTags.has('metal') || detectedBackend === 'Metal') &&
    !seen.has('MPS')
  ) {
    add('Metal');
  }
  if (
    backends.has('rocm') ||
    lowerTags.has('rocm') ||
    detectedBackend === 'ROCm'
  ) {
    add('ROCm');
  }
  if (
    backends.has('directml') ||
    lowerTags.has('directml') ||
    lowerTags.has('dml') ||
    detectedBackend === 'DirectML'
  ) {
    add('DirectML');
  }
  if (lowerTags.has('vulkan') || detectedBackend === 'Vulkan') {
    add('Vulkan');
  }
  if (
    frameworks.has('pytorch') ||
    frameworks.has('pytorch-cuda') ||
    frameworks.has('pytorch-mps') ||
    lowerTags.has('pytorch') ||
    lowerTags.has('torch')
  ) {
    add('PyTorch');
  }

  return badges;
}

function formatGpuMemoryLabel(caps: DeviceCapabilities): string | null {
  if (
    typeof caps.unifiedMemoryMb === 'number' &&
    Number.isFinite(caps.unifiedMemoryMb) &&
    caps.unifiedMemoryMb > 0
  ) {
    if (caps.unifiedMemoryMb >= 1024) {
      const gib = caps.unifiedMemoryMb / 1024;
      const formatted = Number.isInteger(gib) ? String(gib) : gib.toFixed(1);
      return `${formatted} GiB unified`;
    }
    return `${Math.round(caps.unifiedMemoryMb)} MiB unified`;
  }
  for (const tag of Array.isArray(caps.tags) ? caps.tags : []) {
    if (typeof tag !== 'string') {
      continue;
    }
    const match = /^vram[-_:]?(\d+(?:\.\d+)?)\s*(gb|gib|mb|mib)$/i.exec(tag.trim());
    if (match) {
      return `${match[1]} ${match[2].toUpperCase()} VRAM`;
    }
  }
  return null;
}

const CACHED_ASSET_HASH_RE = /^[0-9a-f]{8,64}$/i;

function getCachedAssetSummary(
  caps: DeviceCapabilities
): { count: number; label: string; title: string } | null {
  const rawHashes = caps.cachedAssetHashes;
  if (!Array.isArray(rawHashes)) {
    return null;
  }
  const hashes: string[] = [];
  const seen = new Set<string>();
  for (const entry of rawHashes) {
    if (typeof entry !== 'string') {
      continue;
    }
    const normalized = entry.trim().toLowerCase();
    if (!CACHED_ASSET_HASH_RE.test(normalized) || seen.has(normalized)) {
      continue;
    }
    seen.add(normalized);
    hashes.push(normalized);
  }
  if (hashes.length === 0) {
    return null;
  }
  const previewLimit = 8;
  const shown = hashes.slice(0, previewLimit).map((hash) => hash.slice(0, 12));
  const suffix = hashes.length > previewLimit ? `, +${hashes.length - previewLimit} more` : '';
  return {
    count: hashes.length,
    label: `${hashes.length} cached`,
    title: `Cached asset hashes (${hashes.length}): ${shown.join(', ')}${suffix}`
  };
}

function initialRadarOpen(): boolean {
  if (typeof window === 'undefined') {
    return true;
  }
  return window.innerWidth >= 640;
}

export function FleetPanel(props: FleetPanelProps) {
  const [selectedId, setSelectedId] = createSignal<string | null>(null);
  const [inspectedTarget, setInspectedTarget] = createSignal<LiveInspectTarget | null>(null);
  const [radarOpen, setRadarOpen] = createSignal<boolean>(initialRadarOpen());
  const [offlineOpen, setOfflineOpen] = createSignal<boolean>(false);
  const [dismissedOfflineIds, setDismissedOfflineIds] = createSignal<ReadonlySet<string>>(new Set());
  const [removingIds, setRemovingIds] = createSignal<ReadonlySet<string>>(new Set());
  const [drainingIds, setDrainingIds] = createSignal<ReadonlySet<string>>(new Set());
  const [reloadingIds, setReloadingIds] = createSignal<ReadonlySet<string>>(new Set());
  const [pruningOffline, setPruningOffline] = createSignal<boolean>(false);
  const [offlineNote, setOfflineNote] = createSignal<string | null>(null);
  const [actionNote, setActionNote] = createSignal<string | null>(null);

  const uniquePrefix = createUniqueId();
  const radarPanelId = `${uniquePrefix}-fleet-radar`;
  const offlinePanelId = `${uniquePrefix}-fleet-offline`;

  const deduplicatedWorkers = createMemo(() => deduplicateFleetWorkers(props.workers));
  const activeWorkers = createMemo(() =>
    deduplicatedWorkers().filter((worker) => worker.status !== 'offline')
  );

  createEffect(() => {
    const target = inspectedTarget();
    if (!target || target.kind !== 'worker') {
      return;
    }
    if (!activeWorkers().some((worker) => worker.id === target.workerId)) {
      setInspectedTarget(null);
    }
  });
  const offlineWorkers = createMemo(() => {
    const dismissed = dismissedOfflineIds();
    return deduplicatedWorkers().filter(
      (worker) => worker.status === 'offline' && !dismissed.has(worker.id)
    );
  });

  const workerById = createMemo(() => {
    const map = new Map<string, WorkerRecord>();
    for (const worker of activeWorkers()) {
      map.set(worker.id, worker);
    }
    return map;
  });
  const workerIds = createMemo(
    () => activeWorkers().map((worker) => worker.id),
    [] as string[],
    {
      equals: (a, b) => a.length === b.length && a.every((id, idx) => id === b[idx])
    }
  );

  const effectiveSelectedId = createMemo(() => {
    const id = selectedId();
    if (!id) {
      return null;
    }
    return activeWorkers().some((worker) => worker.id === id) ? id : null;
  });

  const selectedWorker = createMemo(() => {
    const id = effectiveSelectedId();
    if (!id) {
      return null;
    }
    return activeWorkers().find((worker) => worker.id === id) ?? null;
  });

  const summary = createMemo(() => {
    let online = 0;
    let busy = 0;
    let totalCores = 0;
    let gpuNodes = 0;
    let nativeGpuNodes = 0;
    let npuNodes = 0;
    let totalDiskBytes = 0;
    let totalCpuGflops = 0;
    let totalGpuGflops = 0;

    for (const worker of activeWorkers()) {
      if (worker.status === 'online') {
        online += 1;
      } else if (worker.status === 'busy') {
        busy += 1;
      }
      if (
        typeof worker.capabilities.cores === 'number' &&
        Number.isFinite(worker.capabilities.cores) &&
        worker.capabilities.cores > 0
      ) {
        totalCores += worker.capabilities.cores;
      }
      if (hasFleetAnyGpu(worker.capabilities)) {
        gpuNodes += 1;
      }
      if (hasFleetNativeGpu(worker.capabilities)) {
        nativeGpuNodes += 1;
      }
      if (worker.capabilities.npu) {
        npuNodes += 1;
      }
      if (
        typeof worker.capabilities.diskAvailableBytes === 'number' &&
        Number.isFinite(worker.capabilities.diskAvailableBytes) &&
        worker.capabilities.diskAvailableBytes > 0
      ) {
        totalDiskBytes += worker.capabilities.diskAvailableBytes;
      }
      if (
        typeof worker.capabilities.cpuGflops === 'number' &&
        Number.isFinite(worker.capabilities.cpuGflops) &&
        worker.capabilities.cpuGflops > 0
      ) {
        totalCpuGflops += worker.capabilities.cpuGflops;
      }
      if (
        typeof worker.capabilities.gpuGflops === 'number' &&
        Number.isFinite(worker.capabilities.gpuGflops) &&
        worker.capabilities.gpuGflops > 0
      ) {
        totalGpuGflops += worker.capabilities.gpuGflops;
      }
    }

    return {
      online,
      busy,
      active: online + busy,
      totalCores,
      gpuNodes,
      nativeGpuNodes,
      npuNodes,
      totalDiskBytes,
      totalCpuGflops,
      totalGpuGflops,
      totalGflops: totalCpuGflops + totalGpuGflops
    };
  });

  async function handleRemoveOfflineWorker(workerId: string): Promise<void> {
    if (removingIds().has(workerId)) {
      return;
    }
    setOfflineNote(null);
    setRemovingIds((prev) => {
      const next = new Set(prev);
      next.add(workerId);
      return next;
    });
    try {
      if (props.onRemoveOfflineWorker) {
        await props.onRemoveOfflineWorker(workerId);
        return;
      }
      const baseUrl = normalizeCoordinatorUrl(props.coordinatorUrl);
      const res = await fetch(`${baseUrl}/api/workers/${encodeURIComponent(workerId)}`, {
        method: 'DELETE',
        headers: buildStandaloneHeaders(props.authToken)
      });
      if (res.ok) {
        setDismissedOfflineIds((prev) => {
          const next = new Set(prev);
          next.add(workerId);
          return next;
        });
      } else if (res.status === 404) {
        setOfflineNote('Coordinator does not support removing offline workers yet (HTTP 404).');
      } else {
        setOfflineNote(`Could not remove worker (HTTP ${res.status}).`);
      }
    } catch {
      setOfflineNote('Could not reach coordinator to remove offline worker.');
    } finally {
      setRemovingIds((prev) => {
        const next = new Set(prev);
        next.delete(workerId);
        return next;
      });
    }
  }

  async function handlePruneOfflineWorkers(): Promise<void> {
    if (pruningOffline()) {
      return;
    }
    setOfflineNote(null);
    setPruningOffline(true);
    try {
      if (props.onPruneOfflineWorkers) {
        await props.onPruneOfflineWorkers();
        return;
      }
      const currentOfflineIds = offlineWorkers().map((worker) => worker.id);
      const baseUrl = normalizeCoordinatorUrl(props.coordinatorUrl);
      const token = readStandaloneAuthToken(props.authToken);
      const headers: HeadersInit = token
        ? { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` }
        : { 'Content-Type': 'application/json' };
      const res = await fetch(`${baseUrl}/api/workers/prune`, {
        method: 'POST',
        headers,
        body: JSON.stringify({})
      });
      if (res.ok) {
        setDismissedOfflineIds((prev) => {
          const next = new Set(prev);
          for (const id of currentOfflineIds) {
            next.add(id);
          }
          return next;
        });
      } else if (res.status === 404) {
        setOfflineNote('Coordinator does not support clearing offline workers yet (HTTP 404).');
      } else {
        setOfflineNote(`Could not clear offline workers (HTTP ${res.status}).`);
      }
    } catch {
      setOfflineNote('Could not reach coordinator to clear offline workers.');
    } finally {
      setPruningOffline(false);
    }
  }

  async function readResponseErrorMessage(res: Response, fallback: string): Promise<string> {
    try {
      const body = (await res.json()) as { error?: unknown };
      if (typeof body?.error === 'string' && body.error.trim().length > 0) {
        return body.error.trim();
      }
    } catch {
      // Use fallback message.
    }
    return fallback;
  }

  async function handleDrainWorker(workerId: string): Promise<void> {
    if (drainingIds().has(workerId)) {
      return;
    }
    setActionNote(null);
    setDrainingIds((prev) => {
      const next = new Set(prev);
      next.add(workerId);
      return next;
    });
    try {
      if (props.onDrainWorker) {
        const res = await props.onDrainWorker(workerId, true);
        if (res === false) {
          setActionNote(`Failed to drain worker ${workerId.slice(0, 12)}.`);
        }
        return;
      }
      const baseUrl = normalizeCoordinatorUrl(props.coordinatorUrl);
      const token = readStandaloneAuthToken(props.authToken);
      const headers: HeadersInit = token
        ? { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` }
        : { 'Content-Type': 'application/json' };
      let res = await fetch(`${baseUrl}/api/workers/${encodeURIComponent(workerId)}/drain`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ whenIdle: true })
      });
      if (res.status === 404 || res.status === 405 || res.status === 501) {
        res = await fetch(`${baseUrl}/api/workers/reload`, {
          method: 'POST',
          headers,
          body: JSON.stringify({ workerId, whenIdle: true })
        });
      }
      if (!res.ok) {
        setActionNote(
          await readResponseErrorMessage(res, `Could not drain worker (HTTP ${res.status}).`)
        );
      }
    } catch (error) {
      setActionNote(
        error instanceof Error && error.message
          ? error.message
          : 'Could not reach coordinator to drain worker.'
      );
    } finally {
      setDrainingIds((prev) => {
        const next = new Set(prev);
        next.delete(workerId);
        return next;
      });
    }
  }

  async function handleHardReloadWorker(workerId: string): Promise<void> {
    if (reloadingIds().has(workerId)) {
      return;
    }
    setActionNote(null);
    setReloadingIds((prev) => {
      const next = new Set(prev);
      next.add(workerId);
      return next;
    });
    try {
      if (props.onHardReloadWorker) {
        const res = await props.onHardReloadWorker(workerId);
        if (res === false) {
          setActionNote(`Failed to hard reload worker ${workerId.slice(0, 12)}.`);
        }
        return;
      }
      const baseUrl = normalizeCoordinatorUrl(props.coordinatorUrl);
      const token = readStandaloneAuthToken(props.authToken);
      const headers: HeadersInit = token
        ? { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` }
        : { 'Content-Type': 'application/json' };
      const res = await fetch(`${baseUrl}/api/workers/reload`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          workerId,
          mode: 'hard',
          reason: 'operator-hard-reload'
        })
      });
      if (!res.ok) {
        setActionNote(
          await readResponseErrorMessage(
            res,
            `Could not hard reload worker (HTTP ${res.status}).`
          )
        );
      }
    } catch (error) {
      setActionNote(
        error instanceof Error && error.message
          ? error.message
          : 'Could not reach coordinator to hard reload worker.'
      );
    } finally {
      setReloadingIds((prev) => {
        const next = new Set(prev);
        next.delete(workerId);
        return next;
      });
    }
  }

  return (
    <section
      class="flex flex-col gap-5 rounded-2xl border border-border bg-surface/95 p-5 shadow-[var(--tg-shadow-panel)] animate-[var(--animate-panel-in)] sm:p-6"
      aria-label="Connected Fleet"
    >
      <header class="flex flex-wrap items-start justify-between gap-3">
        <div class="min-w-0">
          <h2 class="text-base font-semibold tracking-[-0.015em] text-ink sm:text-[17px]">
            Connected Fleet
          </h2>
          <p class="mt-0.5 text-xs text-muted">
            Hardware inventory and live status across connected coordinator devices.
          </p>
        </div>

        <div class="flex flex-wrap items-center gap-2">
          <Show when={offlineWorkers().length > 0}>
            <button
              type="button"
              class="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-border bg-surface px-2.5 py-1.5 text-[11px] font-medium text-muted transition-colors duration-200 hover:border-border-strong hover:text-ink disabled:cursor-not-allowed disabled:opacity-50"
              disabled={pruningOffline()}
              data-testid="fleet-header-prune-btn"
              onClick={() => void handlePruneOfflineWorkers()}
            >
              {pruningOffline() ? 'Pruning...' : `Prune Offline (${offlineWorkers().length})`}
            </button>
          </Show>
          <button
            type="button"
            class={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition-colors duration-200 ${
              radarOpen()
                ? 'border-border-strong bg-elevated text-ink'
                : 'border-border bg-transparent text-muted hover:border-border-strong hover:text-ink'
            }`}
            aria-expanded={radarOpen()}
            aria-controls={radarPanelId}
            onClick={() => setRadarOpen((open) => !open)}
          >
            <svg
              class="h-3.5 w-3.5 shrink-0 text-muted"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              stroke-width="1.75"
              stroke-linecap="round"
              stroke-linejoin="round"
              aria-hidden="true"
            >
              <circle cx="12" cy="12" r="2.5" />
              <circle cx="5" cy="18" r="1.75" />
              <circle cx="19" cy="18" r="1.75" />
              <circle cx="12" cy="4.5" r="1.75" />
              <path d="M12 7v2.5M10.2 13.7 6.5 16.7M13.8 13.7l3.7 3" />
            </svg>
            Topology Radar
            <span class="font-mono text-[10px] tabular-nums text-dim">
              {summary().active}/{activeWorkers().length}
            </span>
          </button>

          <span
            class={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition-colors duration-300 ${
              props.connected
                ? 'border-border bg-subtle/60 text-muted'
                : 'border-amber-500/25 bg-amber-500/[0.08] text-amber-300 light:text-amber-700'
            }`}
          >
            <span
              class="h-1.5 w-1.5 rounded-full transition-colors duration-300"
              style={{ background: props.connected ? '#10b981' : '#fbbf24' }}
            />
            {props.connected ? 'Live' : 'Reconnecting'}
          </span>
        </div>
      </header>

      <Show when={actionNote()}>
        {(note) => (
          <div
            role="alert"
            data-testid="fleet-action-note"
            class="rounded-xl border border-err/25 bg-err/[0.08] px-3.5 py-2 text-xs text-err"
          >
            {note()}
          </div>
        )}
      </Show>

      <div class="fleet-summary grid grid-cols-2 sm:grid-cols-3 gap-px overflow-hidden rounded-xl border border-border bg-border lg:flex lg:flex-nowrap lg:gap-0 lg:divide-x lg:divide-border lg:bg-subtle/40">
        <div class="flex min-w-0 flex-1 items-baseline justify-between gap-2 bg-surface/95 px-3.5 py-2.5 lg:bg-transparent">
          <span class="text-[11px] font-medium text-muted">Online</span>
          <span
            class={`text-sm font-semibold tabular-nums ${
              summary().online > 0 ? 'text-emerald-400 light:text-emerald-700' : 'text-ink'
            }`}
          >
            {summary().online}
          </span>
        </div>
        <div class="flex min-w-0 flex-1 items-baseline justify-between gap-2 bg-surface/95 px-3.5 py-2.5 lg:bg-transparent">
          <span class="text-[11px] font-medium text-muted">Busy</span>
          <span
            class={`text-sm font-semibold tabular-nums ${
              summary().busy > 0 ? 'text-indigo-400 light:text-indigo-700' : 'text-ink'
            }`}
          >
            {summary().busy}
          </span>
        </div>
        <div class="flex min-w-0 flex-1 items-baseline justify-between gap-2 bg-surface/95 px-3.5 py-2.5 lg:bg-transparent">
          <span class="text-[11px] font-medium text-muted">Total Cores</span>
          <span class="text-sm font-semibold tabular-nums text-ink">{summary().totalCores}</span>
        </div>
        <div class="flex min-w-0 flex-1 items-baseline justify-between gap-2 bg-surface/95 px-3.5 py-2.5 lg:bg-transparent">
          <span class="text-[11px] font-medium text-muted">
            {summary().nativeGpuNodes > 0 ? 'GPU Nodes' : 'WebGPU Nodes'}
          </span>
          <span class="text-sm font-semibold tabular-nums text-ink">{summary().gpuNodes}</span>
        </div>
        <div
          class="flex min-w-0 flex-1 flex-col justify-center gap-0.5 bg-surface/95 px-3.5 py-2.5 lg:bg-transparent"
          title={
            summary().totalGflops > 0
              ? `CPU ${summary().totalCpuGflops > 0 ? formatGflops(summary().totalCpuGflops) : '0 GFLOPS'} + GPU ${summary().totalGpuGflops > 0 ? formatGflops(summary().totalGpuGflops) : '0 GFLOPS'}`
              : 'No benchmark FLOPS reported yet'
          }
          data-testid="fleet-total-gflops"
        >
          <div class="flex items-baseline justify-between gap-2">
            <span class="text-[11px] font-medium text-muted">Total GFLOPS</span>
            <span class="text-sm font-semibold tabular-nums text-ink">
              {summary().totalGflops > 0 ? formatGflops(summary().totalGflops) : '0 GFLOPS'}
            </span>
          </div>
          <Show when={summary().totalGpuGflops > 0}>
            <div class="text-right text-[10px] tabular-nums text-dim" data-testid="fleet-gflops-breakdown">
              {`${summary().totalGpuGflops > 0 ? formatGflops(summary().totalGpuGflops) : '0 GFLOPS'} GPU · ${summary().totalCpuGflops > 0 ? formatGflops(summary().totalCpuGflops) : '0 GFLOPS'} CPU`}
            </div>
          </Show>
        </div>
        <div class="flex min-w-0 flex-1 items-baseline justify-between gap-2 bg-surface/95 px-3.5 py-2.5 lg:bg-transparent">
          <span class="text-[11px] font-medium text-muted">Total Disk</span>
          <span class="text-sm font-semibold tabular-nums text-ink">
            {summary().totalDiskBytes > 0 ? formatBytes(summary().totalDiskBytes) : '0 B'}
          </span>
        </div>
        <Show when={summary().npuNodes > 0}>
          <div class="flex min-w-0 flex-1 items-baseline justify-between gap-2 bg-surface/95 px-3.5 py-2.5 lg:bg-transparent">
            <span class="text-[11px] font-medium text-muted">NPU Nodes</span>
            <span class="text-sm font-semibold tabular-nums text-ink">{summary().npuNodes}</span>
          </div>
        </Show>
      </div>

      <div
        id={radarPanelId}
        class="tg-collapse"
        data-open={radarOpen() ? 'true' : 'false'}
        aria-hidden={!radarOpen()}
        style={{
          'margin-top': radarOpen() ? '0px' : '-1.25rem',
          transition:
            'grid-template-rows 240ms cubic-bezier(0.22, 1, 0.36, 1), opacity 200ms ease, margin-top 240ms cubic-bezier(0.22, 1, 0.36, 1)'
        }}
        {...({ 'attr:inert': !radarOpen() ? '' : undefined } as Record<string, string | undefined>)}
      >
        <div class="tg-collapse-inner">
          <FleetRadar
            workers={activeWorkers()}
            localWorkerId={props.localWorkerId}
            selectedWorkerId={effectiveSelectedId()}
            onSelectWorker={setSelectedId}
          />
        </div>
      </div>

      <Show
        when={activeWorkers().length > 0}
        fallback={
          <div class="rounded-xl border border-dashed border-border-strong bg-subtle/30 px-5 py-10 text-center text-xs text-muted">
            {offlineWorkers().length > 0 ? (
              <>
                No active devices are currently connected. {offlineWorkers().length}{' '}
                {offlineWorkers().length === 1 ? 'offline device is' : 'offline devices are'}{' '}
                hidden below.
              </>
            ) : (
              <>
                No devices are currently registered with the coordinator. Click{' '}
                <strong class="font-medium text-ink">Subscribe to Tasks</strong> on the first tab
                to join the fleet.
              </>
            )}
          </div>
        }
      >
        <Show when={selectedWorker()}>
          {(worker) => (
            <div class="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border-strong bg-elevated/70 px-3.5 py-2 text-xs text-ink">
              <span class="inline-flex items-center gap-2">
                <span class="h-1.5 w-1.5 rounded-full bg-indigo-500" />
                <span>
                  Focused row: <strong class="font-semibold">{worker().name || worker().id}</strong>
                </span>
              </span>
              <button
                type="button"
                class="cursor-pointer rounded-md border border-border bg-surface px-2.5 py-0.5 text-[11px] font-medium text-muted transition-colors duration-200 hover:border-border-strong hover:text-ink"
                onClick={() => setSelectedId(null)}
              >
                Clear selection
              </button>
            </div>
          )}
        </Show>

        <div class="w-full overflow-x-auto rounded-xl border border-border bg-surface">
          <table class="block w-full border-collapse md:table">
            <thead class="hidden border-b border-border bg-subtle/50 text-left text-[11px] font-medium uppercase tracking-[0.06em] text-dim md:table-header-group">
              <tr>
                <th class="px-4 py-3">Device</th>
                <th class="px-4 py-3">Status</th>
                <th class="px-4 py-3">Hardware</th>
                <th class="px-4 py-3">Tasks</th>
                <th class="px-4 py-3 text-right md:text-left">Live</th>
              </tr>
            </thead>
            <tbody class="grid gap-2.5 p-3 md:table-row-group md:divide-y md:divide-border/70 md:p-0">
              <For each={workerIds()}>
                {(workerId) => (
                  <Show when={workerById().get(workerId)}>
                    {(worker) => {
                      const caps = () => worker().capabilities;
                      const isLocal = () =>
                        props.localWorkerId !== null && workerId === props.localWorkerId;
                      const isSelected = () => effectiveSelectedId() === workerId;
                      const telBits = () => formatWorkerTelemetryBits(worker());
                      const goalLabel = () => formatWorkerGoalLabel(worker());
                      const batteryBadge = () => getBatteryBadge(worker());
                      const acceleratorBadges = () => getHardwareAcceleratorBadges(caps());
                      const gpuMemoryLabel = () => formatGpuMemoryLabel(caps());
                      const cacheSummary = () => getCachedAssetSummary(caps());

                      return (
                        <tr
                          class={`tg-row-enter grid cursor-pointer grid-cols-[minmax(0,1fr)_auto] items-start gap-y-2.5 rounded-xl border p-3.5 transition-colors duration-200 md:table-row md:rounded-none md:border-0 md:p-0 ${
                            isSelected()
                              ? 'selected-row border-indigo-500/35 bg-indigo-500/[0.06] md:shadow-[inset_2px_0_0_#6366f1]'
                              : 'border-border bg-surface hover:bg-elevated/55 md:bg-transparent'
                          }`}
                          tabIndex={0}
                          aria-selected={isSelected()}
                          data-worker-id={workerId}
                          data-selected={isSelected() ? 'true' : undefined}
                          onClick={() => setSelectedId(isSelected() ? null : workerId)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              setSelectedId(isSelected() ? null : workerId);
                            }
                          }}
                        >
                          <td class="col-start-1 row-start-1 min-w-0 pr-3 md:table-cell md:px-4 md:py-3.5 md:align-top">
                            <div class="flex flex-wrap items-center gap-2">
                              <span class="truncate text-sm font-medium text-ink">
                                {worker().name || workerId}
                              </span>
                              <Show when={isLocal()}>
                                <span class="inline-flex items-center rounded-md border border-border bg-elevated px-1.5 py-0.5 text-[10px] font-medium text-muted">
                                  This device
                                </span>
                              </Show>
                              <Show when={caps().workerVersion}>
                                {(ver) => (
                                  <span
                                    class="inline-flex items-center rounded-md border border-border/80 bg-subtle/70 px-1.5 py-0.5 font-mono text-[10px] text-dim"
                                    title={`Worker version: ${ver()}`}
                                    data-testid="worker-version-badge"
                                  >
                                    {ver()}
                                  </span>
                                )}
                              </Show>
                            </div>
                            <div class="mt-0.5 flex flex-wrap items-center gap-1.5 text-[11px] text-dim tabular-nums">
                              <span class="font-mono">{workerId.slice(0, 12)}</span>
                              <span aria-hidden="true">{'\u00b7'}</span>
                              <span>{formatRelativeTime(worker().lastHeartbeatAt)}</span>
                            </div>
                          </td>

                          <td class="col-start-2 row-start-1 justify-self-end md:table-cell md:px-4 md:py-3.5 md:align-top">
                            <span
                              class={`inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize whitespace-nowrap transition-colors duration-300 ${workerBadgeClass(worker().status)}`}
                              data-testid="worker-status-pill"
                              data-status={worker().status}
                            >
                              <span
                                class="h-1.5 w-1.5 rounded-full transition-colors duration-300"
                                style={{ background: workerDotColor(worker().status) }}
                              />
                              {worker().status}
                            </span>
                          </td>

                          <td class="col-span-2 row-start-2 md:table-cell md:px-4 md:py-3.5 md:align-top">
                            <div class="flex flex-col gap-1">
                              <div class="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs">
                                <Show
                                  when={hasFleetAnyGpu(caps())}
                                  fallback={<span class="text-dim">No GPU</span>}
                                >
                                  <span class="font-medium text-ink">
                                    {formatFleetGpuLabel(caps())}
                                  </span>
                                  <Show when={caps().webgpu && caps().shaderF16}>
                                    <span class="rounded border border-border bg-elevated px-1 py-px text-[10px] font-medium text-muted">
                                      FP16
                                    </span>
                                  </Show>
                                </Show>

                                <For each={acceleratorBadges()}>
                                  {(badge) => (
                                    <span
                                      class="rounded border border-emerald-500/25 bg-emerald-500/[0.08] px-1.5 py-px text-[10px] font-medium text-emerald-300 light:text-emerald-700"
                                      data-testid="gpu-accelerator-badge"
                                      data-accelerator={badge.toLowerCase()}
                                    >
                                      {badge}
                                    </span>
                                  )}
                                </For>

                                <Show when={gpuMemoryLabel()}>
                                  {(memLabel) => (
                                    <span
                                      class="text-[11px] font-medium tabular-nums text-muted"
                                      data-testid="gpu-memory-label"
                                    >
                                      {memLabel()}
                                    </span>
                                  )}
                                </Show>

                                <Show when={caps().npu}>
                                  <span class="rounded border border-border bg-elevated px-1.5 py-px text-[10px] font-medium text-ink">
                                    {caps().npuBackend || 'WebNN'}
                                  </span>
                                </Show>

                                <Show when={caps().commandExec === true}>
                                  <span
                                    class="inline-flex shrink-0 items-center rounded-full border border-amber-500/35 bg-amber-500/[0.10] px-1.5 py-px text-[10px] font-medium text-amber-300 light:text-amber-700"
                                    title="Trusted command/training execution enabled"
                                    aria-label="Shell: Trusted command/training execution enabled"
                                    data-testid="shell-trust-badge"
                                  >
                                    Shell
                                  </span>
                                </Show>

                                <Show when={batteryBadge()}>
                                  {(bat) => (
                                    <span
                                      class={`inline-flex shrink-0 items-center rounded-full border px-1.5 py-px text-[10px] font-medium tabular-nums whitespace-nowrap ${
                                        bat().low
                                          ? 'border-amber-500/30 bg-amber-500/[0.10] text-amber-300 light:text-amber-700'
                                          : 'border-border bg-subtle/70 text-muted'
                                      }`}
                                      aria-label={bat().ariaLabel}
                                      data-testid="battery-pill"
                                      data-battery-low={bat().low ? 'true' : undefined}
                                    >
                                      {bat().label}
                                    </span>
                                  )}
                                </Show>
                              </div>

                              <div class="flex flex-wrap items-center gap-x-1.5 gap-y-1 text-[11px] tabular-nums text-muted">
                                <span>{caps().cores} cores</span>
                                <span class="text-dim">{caps().platform}</span>
                                <Show when={caps().wasmSimd}>
                                  <span class="text-dim">SIMD</span>
                                </Show>
                                <Show when={caps().memoryGb > 0}>
                                  <span class="text-dim" aria-hidden="true">{'\u00b7'}</span>
                                  <span>{caps().memoryGb} GiB</span>
                                </Show>
                                <Show when={caps().opfs}>
                                  <span class="text-dim" aria-hidden="true">{'\u00b7'}</span>
                                  <span>
                                    {caps().diskAvailableBytes
                                      ? `${formatBytes(caps().diskAvailableBytes)} free`
                                      : 'OPFS'}
                                  </span>
                                </Show>
                                <Show when={cacheSummary()}>
                                  {(cache) => (
                                    <>
                                      <span class="text-dim" aria-hidden="true">{'\u00b7'}</span>
                                      <span
                                        data-testid="worker-cache-badge"
                                        class="inline-flex items-center rounded border border-emerald-500/25 bg-emerald-500/[0.08] px-1.5 py-px font-mono text-[10px] font-medium tabular-nums text-emerald-300 light:text-emerald-700"
                                        title={cache().title}
                                      >
                                        {cache().label}
                                      </span>
                                    </>
                                  )}
                                </Show>
                                <span class="text-dim" aria-hidden="true">{'\u00b7'}</span>
                                <span data-testid="worker-cpu-flops">
                                  {typeof caps().cpuGflops === 'number' && Number.isFinite(caps().cpuGflops) && caps().cpuGflops! > 0
                                    ? `${formatGflops(caps().cpuGflops)} CPU`
                                    : 'N/A CPU'}
                                </span>
                                <span class="text-dim" aria-hidden="true">{'\u00b7'}</span>
                                <span
                                  data-testid="worker-gpu-flops"
                                  class={
                                    typeof caps().gpuGflops === 'number' && Number.isFinite(caps().gpuGflops) && caps().gpuGflops! > 0
                                      ? 'inline-flex items-center rounded border border-indigo-500/25 bg-indigo-500/[0.08] px-1.5 py-px text-[10px] font-semibold tabular-nums text-indigo-300 light:text-indigo-700'
                                      : 'text-dim'
                                  }
                                  title={`GPU ${typeof caps().gpuGflops === 'number' && Number.isFinite(caps().gpuGflops) && caps().gpuGflops! > 0 ? formatGflops(caps().gpuGflops) : '0 GFLOPS'}${caps().cpuGflops && caps().cpuGflops! > 0 ? ` · CPU ${formatGflops(caps().cpuGflops)}` : ''}`}
                                >
                                  {typeof caps().gpuGflops === 'number' && Number.isFinite(caps().gpuGflops) && caps().gpuGflops! > 0
                                    ? `${formatGflops(caps().gpuGflops)} GPU`
                                    : '0 GFLOPS GPU'}
                                </span>
                              </div>

                              <Show when={Array.isArray(caps().tags) && caps().tags.length > 0}>
                                <div class="mt-0.5 flex flex-wrap items-center gap-1">
                                  <For each={caps().tags}>
                                    {(tag) => (
                                      <span class="inline-flex items-center rounded border border-border/80 bg-subtle/60 px-1.5 py-px text-[10px] text-dim">
                                        {tag}
                                      </span>
                                    )}
                                  </For>
                                </div>
                              </Show>
                            </div>
                          </td>

                          <td class="col-span-2 row-start-3 border-t border-border/60 pt-2.5 text-xs tabular-nums md:col-span-1 md:row-start-auto md:table-cell md:border-0 md:px-4 md:py-3.5 md:align-top md:whitespace-nowrap">
                            <div class="flex items-center gap-2 md:flex-col md:items-start md:gap-0.5">
                              <span class="font-medium text-ink">{worker().completedTasks} ok</span>
                              <Show when={worker().failedTasks > 0}>
                                <span class="text-[11px] text-err">{worker().failedTasks} fail</span>
                              </Show>
                            </div>
                          </td>

                          <td class="col-span-2 row-start-4 border-t border-border/60 pt-2.5 text-left text-[11px] tabular-nums md:col-span-1 md:row-start-auto md:table-cell md:border-0 md:px-4 md:py-3.5 md:text-left md:align-top md:whitespace-nowrap">
                            <div class="flex flex-wrap items-center justify-between gap-2 md:flex-col md:items-start md:gap-1.5">
                              <Show
                                when={telBits().length > 0 || goalLabel() !== null}
                                fallback={<span class="text-dim">-</span>}
                              >
                                <div class="flex flex-wrap items-center justify-start gap-1.5 md:flex-col md:items-start md:gap-1">
                                  <For each={telBits()}>
                                    {(bit) => <span class="text-muted">{bit}</span>}
                                  </For>
                                  <Show when={goalLabel()}>
                                    {(label) => (
                                      <span class="inline-flex items-center rounded-md border border-indigo-500/25 bg-indigo-500/[0.08] px-1.5 py-0.5 text-[10px] font-medium text-indigo-300 light:text-indigo-700">
                                        {label()}
                                      </span>
                                    )}
                                  </Show>
                                </div>
                              </Show>
                              <Show when={worker().status !== 'offline'}>
                                <div class="flex flex-wrap items-center gap-1">
                                  <button
                                    type="button"
                                    class="cursor-pointer rounded-md border border-border bg-surface px-2 py-0.5 text-[10.5px] font-medium text-muted transition-colors hover:border-border-strong hover:bg-elevated hover:text-ink"
                                    data-testid="inspect-worker-btn"
                                    aria-label={`Inspect live telemetry for ${worker().name || workerId}`}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      const current = inspectedTarget();
                                      if (current?.kind === 'worker' && current.workerId === workerId) {
                                        setInspectedTarget(null);
                                      } else {
                                        setInspectedTarget({
                                          kind: 'worker',
                                          workerId,
                                          workerName: worker().name || workerId
                                        });
                                      }
                                    }}
                                  >
                                    Inspect
                                  </button>
                                  <button
                                    type="button"
                                    class="cursor-pointer rounded-md border border-border bg-surface px-2 py-0.5 text-[10.5px] font-medium text-muted transition-colors hover:border-border-strong hover:bg-elevated hover:text-ink disabled:cursor-not-allowed disabled:opacity-50"
                                    data-testid="drain-worker-btn"
                                    aria-label={`Drain worker ${worker().name || workerId}`}
                                    disabled={
                                      worker().status === 'draining' || drainingIds().has(workerId)
                                    }
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      void handleDrainWorker(workerId);
                                    }}
                                  >
                                    {worker().status === 'draining' || drainingIds().has(workerId)
                                      ? 'Draining'
                                      : 'Drain'}
                                  </button>
                                  <button
                                    type="button"
                                    class="cursor-pointer rounded-md border border-border bg-surface px-2 py-0.5 text-[10.5px] font-medium text-warn/90 transition-colors hover:border-warn/30 hover:bg-warn/[0.08] hover:text-warn disabled:cursor-not-allowed disabled:opacity-50"
                                    data-testid="hard-reload-worker-btn"
                                    aria-label={`Hard reload worker ${worker().name || workerId}`}
                                    disabled={reloadingIds().has(workerId)}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      void handleHardReloadWorker(workerId);
                                    }}
                                  >
                                    {reloadingIds().has(workerId) ? 'Reloading...' : 'Hard Reload'}
                                  </button>
                                </div>
                              </Show>
                            </div>
                          </td>
                        </tr>
                      );
                    }}
                  </Show>
                )}
              </For>
            </tbody>
          </table>
        </div>

        <LiveTelemetryDrawer
          target={inspectedTarget()}
          coordinatorUrl={props.coordinatorUrl}
          authToken={props.authToken}
          onClose={() => setInspectedTarget(null)}
        />
      </Show>

      <Show when={offlineWorkers().length > 0}>
        <div class="flex flex-col gap-3 border-t border-border/70 pt-3">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              class="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-border bg-subtle/40 px-2.5 py-1 text-[11px] font-medium text-muted transition-colors duration-200 hover:border-border-strong hover:text-ink"
              aria-expanded={offlineOpen()}
              aria-controls={offlinePanelId}
              onClick={() => setOfflineOpen((open) => !open)}
            >
              <svg
                class={`h-3 w-3 shrink-0 transition-transform duration-200 ${
                  offlineOpen() ? 'rotate-90' : ''
                }`}
                viewBox="0 0 16 16"
                fill="none"
                stroke="currentColor"
                stroke-width="1.75"
                stroke-linecap="round"
                stroke-linejoin="round"
                aria-hidden="true"
              >
                <path d="M6 4l4 4-4 4" />
              </svg>
              <span>Show offline ({offlineWorkers().length})</span>
            </button>

            <Show when={offlineOpen()}>
              <button
                type="button"
                class="cursor-pointer rounded-lg border border-border bg-surface px-2.5 py-1 text-[11px] font-medium text-muted transition-colors duration-200 hover:border-border-strong hover:text-ink disabled:cursor-not-allowed disabled:opacity-50"
                disabled={pruningOffline()}
                onClick={() => void handlePruneOfflineWorkers()}
              >
                {pruningOffline() ? 'Clearing...' : 'Clear all offline'}
              </button>
            </Show>
          </div>

          <Show when={offlineNote() && !offlineOpen()}>
            <p role="status" class="text-[11px] text-amber-300 light:text-amber-700">
              {offlineNote()}
            </p>
          </Show>

          <Show when={offlineOpen()}>
            <div
              id={offlinePanelId}
              data-testid="fleet-offline-section"
              class="flex flex-col gap-2 rounded-xl border border-border/80 bg-subtle/30 p-3"
            >
              <Show when={offlineNote()}>
                {(note) => (
                  <p role="status" class="text-[11px] text-amber-300 light:text-amber-700">
                    {note()}
                  </p>
                )}
              </Show>

              <ul class="divide-y divide-border/60">
                <For each={offlineWorkers()}>
                  {(worker) => {
                    const isRemoving = () => removingIds().has(worker.id);
                    const caps = () => worker.capabilities;
                    return (
                      <li
                        data-offline-worker-id={worker.id}
                        class="flex flex-wrap items-center justify-between gap-2 py-2 first:pt-0 last:pb-0"
                      >
                        <div class="min-w-0 flex-1">
                          <div class="flex flex-wrap items-center gap-2">
                            <span class="truncate text-xs font-medium text-muted">
                              {worker.name || worker.id}
                            </span>
                            <span class="font-mono text-[10px] text-dim">
                              {worker.id.slice(0, 12)}
                            </span>
                            <Show when={hasFleetAnyGpu(caps())}>
                              <span class="text-[10px] text-dim">{formatFleetGpuLabel(caps())}</span>
                            </Show>
                          </div>
                          <div class="mt-0.5 flex flex-wrap items-center gap-1.5 text-[11px] tabular-nums text-dim">
                            <span>{caps().cores} cores</span>
                            <span aria-hidden="true">{'\u00b7'}</span>
                            <span title={formatTimestamp(worker.lastHeartbeatAt)}>
                              Last seen {formatRelativeTime(worker.lastHeartbeatAt)}
                            </span>
                          </div>
                        </div>

                        <button
                          type="button"
                          class="cursor-pointer rounded-md border border-border bg-surface px-2 py-1 text-[11px] font-medium text-muted transition-colors duration-200 hover:border-border-strong hover:text-ink disabled:cursor-not-allowed disabled:opacity-50"
                          disabled={isRemoving() || pruningOffline()}
                          onClick={() => void handleRemoveOfflineWorker(worker.id)}
                        >
                          {isRemoving() ? 'Removing...' : 'Remove'}
                        </button>
                      </li>
                    );
                  }}
                </For>
              </ul>
            </div>
          </Show>
        </div>
      </Show>
    </section>
  );
}
