import { For, Show, createMemo } from 'solid-js';
import type { WorkerRecord } from '@tabgrid/protocol';
import {
  compareFleetWorkers,
  deduplicateFleetWorkers,
  formatGflops,
  formatGpuLabel,
  getNativeGpuBackend,
  hasAnyGpu,
  hasNativeGpu
} from '../utils/format';

export interface FleetRadarProps {
  workers: WorkerRecord[];
  localWorkerId?: string | null;
  selectedWorkerId?: string | null;
  onSelectWorker?: (workerId: string | null) => void;
}

type NodeTier = 'webgpu' | 'npu' | 'cpu' | 'offline';

interface TierMeta {
  tier: NodeTier;
  label: string;
  shortTag: string;
  badgeClass: string;
}

const TIER_META: Record<NodeTier, TierMeta> = {
  webgpu: {
    tier: 'webgpu',
    label: 'WebGPU',
    shortTag: 'GPU',
    badgeClass: 'border-border bg-elevated/80 text-ink'
  },
  npu: {
    tier: 'npu',
    label: 'NPU',
    shortTag: 'NPU',
    badgeClass: 'border-border bg-elevated/80 text-ink'
  },
  cpu: {
    tier: 'cpu',
    label: 'CPU',
    shortTag: 'CPU',
    badgeClass: 'border-border bg-elevated/80 text-muted'
  },
  offline: {
    tier: 'offline',
    label: 'Offline',
    shortTag: 'OFF',
    badgeClass: 'border-border bg-subtle text-dim'
  }
};

// Restrained architectural status palette (Emerald / Indigo / Amber / Slate)
const STATUS_COLORS = {
  online: '#10b981',
  busy: '#6366f1',
  draining: '#f59e0b',
  reconnecting: '#fbbf24',
  offline: '#64748b'
} as const;

const VIEWBOX_W = 520;
const VIEWBOX_H = 260;
const HUB_X = VIEWBOX_W / 2;
const HUB_Y = VIEWBOX_H / 2;

const INNER_RX = 128;
const INNER_RY = 62;
const OUTER_RX = 204;
const OUTER_RY = 94;

interface TopologyNodeLayout {
  worker: WorkerRecord;
  x: number;
  y: number;
  labelX: number;
  labelY: number;
  displayLabel: string;
  tier: NodeTier;
  meta: TierMeta;
  tierLabel: string;
  statusColor: string;
  hasDualAccel: boolean;
  isInnerOrbit: boolean;
  isBusy: boolean;
  isReconnecting: boolean;
  isOffline: boolean;
  isLocal: boolean;
  arcPath: string;
  ariaLabel: string;
}

function classifyWorkerTier(worker: WorkerRecord): NodeTier {
  if (worker.status === 'offline') {
    return 'offline';
  }
  if (worker.capabilities.npu) {
    return 'npu';
  }
  if (hasAnyGpu(worker.capabilities)) {
    return 'webgpu';
  }
  return 'cpu';
}

function statusDotColor(status: WorkerRecord['status']): string {
  switch (status) {
    case 'busy':
      return STATUS_COLORS.busy;
    case 'online':
      return STATUS_COLORS.online;
    case 'draining':
      return STATUS_COLORS.draining;
    case 'reconnecting':
      return STATUS_COLORS.reconnecting;
    case 'offline':
    default:
      return STATUS_COLORS.offline;
  }
}

function truncateText(text: string, maxLen: number): string {
  if (text.length <= maxLen) {
    return text;
  }
  return `${text.slice(0, Math.max(1, maxLen - 1))}\u2026`;
}

// Orbit assignment depends strictly on hardware capability and online state
// so nodes do not jump orbits when tasks rapidly toggle busy <-> online.
function isInnerOrbitWorker(worker: WorkerRecord): boolean {
  if (worker.status === 'offline') {
    return false;
  }
  return hasAnyGpu(worker.capabilities) || Boolean(worker.capabilities.npu);
}

function computeOrbitPosition(
  index: number,
  total: number,
  rx: number,
  ry: number,
  startAngle: number,
  stagger: boolean
): { x: number; y: number } {
  const angle = startAngle + (total > 0 ? (index * Math.PI * 2) / total : 0);
  const radialShift = stagger && total >= 8 ? (index % 2 === 0 ? -0.045 : 0.045) : 0;
  const x = HUB_X + rx * (1 + radialShift) * Math.cos(angle);
  const y = HUB_Y + ry * (1 + radialShift) * Math.sin(angle);
  return { x, y };
}

function computeArcPath(x: number, y: number, index: number): string {
  const dx = x - HUB_X;
  const dy = y - HUB_Y;
  const dist = Math.hypot(dx, dy) || 1;
  const midX = (HUB_X + x) / 2;
  const midY = (HUB_Y + y) / 2;
  // Subtle perpendicular bend keeps spokes crisp and readable without clutter.
  const bend = (index % 2 === 0 ? 1 : -1) * Math.min(14, dist * 0.085);
  const cpX = midX - (dy / dist) * bend;
  const cpY = midY + (dx / dist) * bend;
  return `M ${HUB_X} ${HUB_Y} Q ${cpX.toFixed(1)} ${cpY.toFixed(1)} ${x.toFixed(1)} ${y.toFixed(1)}`;
}

function formatHardwareSummary(worker: WorkerRecord): string {
  const caps = worker.capabilities;
  const parts: string[] = [];
  if (hasAnyGpu(caps)) {
    parts.push(formatGpuLabel(caps, { includeBackend: true }));
  }
  if (caps.npu) {
    parts.push(caps.npuBackend || 'WebNN NPU');
  }
  parts.push(`${caps.cores} ${caps.cores === 1 ? 'core' : 'cores'}`);
  if (caps.gpuGflops && caps.gpuGflops > 0) {
    parts.push(`GPU ${formatGflops(caps.gpuGflops)}`);
  }
  if (caps.cpuGflops && caps.cpuGflops > 0) {
    parts.push(`CPU ${formatGflops(caps.cpuGflops)}`);
  }
  return parts.join(' \u00b7 ');
}

function statusBadgeClass(status: WorkerRecord['status']): string {
  switch (status) {
    case 'busy':
      return 'border-indigo-500/25 bg-indigo-500/10 text-indigo-300 light:text-indigo-700';
    case 'online':
      return 'border-emerald-500/25 bg-emerald-500/10 text-emerald-300 light:text-emerald-700';
    case 'draining':
    case 'reconnecting':
      return 'border-amber-500/25 bg-amber-500/10 text-amber-300 light:text-amber-700';
    case 'offline':
    default:
      return 'border-border bg-subtle text-muted';
  }
}

function getTierGlyph(tier: NodeTier) {
  switch (tier) {
    case 'webgpu':
      return (
        <path
          d="M 0 -4.2 L 4 0 L 0 4.2 L -4 0 Z"
          fill="none"
          stroke="currentColor"
          stroke-width="1.4"
          stroke-linejoin="round"
        />
      );
    case 'npu':
      return (
        <g fill="currentColor">
          <line
            x1="0"
            y1="-3.4"
            x2="-3.2"
            y2="2.6"
            stroke="currentColor"
            stroke-width="1.1"
            stroke-opacity="0.7"
          />
          <line
            x1="0"
            y1="-3.4"
            x2="3.2"
            y2="2.6"
            stroke="currentColor"
            stroke-width="1.1"
            stroke-opacity="0.7"
          />
          <line
            x1="-3.2"
            y1="2.6"
            x2="3.2"
            y2="2.6"
            stroke="currentColor"
            stroke-width="1.1"
            stroke-opacity="0.7"
          />
          <circle cx="0" cy="-3.4" r="1.35" />
          <circle cx="-3.2" cy="2.6" r="1.35" />
          <circle cx="3.2" cy="2.6" r="1.35" />
        </g>
      );
    case 'cpu':
      return (
        <rect
          x="-3.2"
          y="-3.2"
          width="6.4"
          height="6.4"
          rx="1.2"
          fill="none"
          stroke="currentColor"
          stroke-width="1.4"
        />
      );
    case 'offline':
    default:
      return (
        <line
          x1="-3.2"
          y1="0"
          x2="3.2"
          y2="0"
          stroke="currentColor"
          stroke-width="1.4"
          stroke-linecap="round"
        />
      );
  }
}

export function FleetRadar(props: FleetRadarProps) {
  const visibleWorkers = createMemo(() =>
    deduplicateFleetWorkers(props.workers).filter((worker) => worker.status !== 'offline')
  );

  const counts = createMemo(() => {
    let online = 0;
    let busy = 0;
    let draining = 0;
    let reconnecting = 0;
    let offline = 0;
    let webgpu = 0;
    let nativeGpu = 0;
    let npu = 0;
    for (const w of visibleWorkers()) {
      if (w.status === 'busy') {
        busy += 1;
      } else if (w.status === 'online') {
        online += 1;
      } else if (w.status === 'draining') {
        draining += 1;
      } else if (w.status === 'reconnecting') {
        reconnecting += 1;
      } else {
        offline += 1;
      }
      if (w.status !== 'offline') {
        if (w.capabilities.webgpu) webgpu += 1;
        else if (hasNativeGpu(w.capabilities)) nativeGpu += 1;
        if (w.capabilities.npu) npu += 1;
      }
    }
    return {
      total: visibleWorkers().length,
      active: online + busy,
      online,
      busy,
      draining,
      reconnecting,
      offline,
      webgpu,
      nativeGpu,
      npu
    };
  });

  const nodes = createMemo<TopologyNodeLayout[]>(() => {
    const innerWorkers: WorkerRecord[] = [];
    const outerWorkers: WorkerRecord[] = [];

    for (const w of visibleWorkers()) {
      if (isInnerOrbitWorker(w)) {
        innerWorkers.push(w);
      } else {
        outerWorkers.push(w);
      }
    }

    innerWorkers.sort(compareFleetWorkers);
    outerWorkers.sort(compareFleetWorkers);

    const innerStart = innerWorkers.length === 1 ? -0.18 * Math.PI : -0.62 * Math.PI;
    const outerStart =
      outerWorkers.length === 1
        ? 0.82 * Math.PI
        : innerStart + Math.PI / Math.max(2, innerWorkers.length || 2);

    const buildNode = (
      worker: WorkerRecord,
      pos: { x: number; y: number },
      isInnerOrbit: boolean,
      arcIndex: number
    ): TopologyNodeLayout => {
      const tier = classifyWorkerTier(worker);
      const meta = TIER_META[tier];
      const isBusy = worker.status === 'busy';
      const isReconnecting = worker.status === 'reconnecting';
      const isOffline = worker.status === 'offline';
      const isLocal = Boolean(props.localWorkerId && worker.id === props.localWorkerId);
      const rawName = worker.name || worker.id.slice(0, 12);
      const shortName = truncateText(rawName, 14);
      const hasGpu = hasAnyGpu(worker.capabilities);
      const nativeBackend = hasNativeGpu(worker.capabilities)
        ? (getNativeGpuBackend(worker.capabilities) ?? 'GPU')
        : null;
      const hasDualAccel = !isOffline && hasGpu && Boolean(worker.capabilities.npu);
      const tierLabel = hasDualAccel
        ? `${nativeBackend ?? 'WebGPU'} + NPU`
        : !isOffline && tier === 'webgpu' && nativeBackend
          ? nativeBackend
          : meta.label;
      const tagSuffix = hasDualAccel ? 'GPU+NPU' : meta.shortTag;
      const displayLabel = `${shortName} \u00b7 ${tagSuffix}`;
      const labelX = Math.max(56, Math.min(VIEWBOX_W - 56, pos.x));
      const labelY = pos.y > HUB_Y + 62 ? pos.y - 20 : pos.y + 23;
      const arcPath = computeArcPath(pos.x, pos.y, arcIndex);
      const ariaLabel = `${rawName}, ${tierLabel}, ${worker.status}${isLocal ? ', local device' : ''}, ${worker.completedTasks} tasks completed`;

      return {
        worker,
        x: pos.x,
        y: pos.y,
        labelX,
        labelY,
        displayLabel,
        tier,
        meta,
        tierLabel,
        statusColor: statusDotColor(worker.status),
        hasDualAccel,
        isInnerOrbit,
        isBusy,
        isReconnecting,
        isOffline,
        isLocal,
        arcPath,
        ariaLabel
      };
    };

    const layout: TopologyNodeLayout[] = [];

    innerWorkers.forEach((worker, idx) => {
      const pos = computeOrbitPosition(
        idx,
        innerWorkers.length,
        INNER_RX,
        INNER_RY,
        innerStart,
        true
      );
      layout.push(buildNode(worker, pos, true, idx));
    });

    outerWorkers.forEach((worker, idx) => {
      const pos = computeOrbitPosition(
        idx,
        outerWorkers.length,
        OUTER_RX,
        OUTER_RY,
        outerStart,
        true
      );
      layout.push(buildNode(worker, pos, false, idx + innerWorkers.length));
    });

    return layout;
  });

  const selectedNode = createMemo(() => {
    const id = props.selectedWorkerId;
    if (!id) {
      return null;
    }
    return nodes().find((node) => node.worker.id === id) ?? null;
  });

  const svgAriaLabel = createMemo(() => {
    const c = counts();
    if (c.total === 0) {
      return 'Cluster topology radar: 0 devices connected, standing by for nodes';
    }
    const parts = [
      `Cluster topology radar: ${c.active} of ${c.total} ${c.total === 1 ? 'device' : 'devices'} online`,
      c.busy > 0 ? `${c.busy} busy` : null,
      c.draining > 0 ? `${c.draining} draining` : null,
      c.reconnecting > 0 ? `${c.reconnecting} reconnecting` : null,
      c.webgpu > 0 ? `${c.webgpu} WebGPU` : null,
      c.nativeGpu > 0 ? `${c.nativeGpu} native GPU` : null,
      c.npu > 0 ? `${c.npu} NPU` : null
    ].filter(Boolean);
    return parts.join(', ');
  });

  function toggleWorker(workerId: string) {
    if (!props.onSelectWorker) {
      return;
    }
    props.onSelectWorker(props.selectedWorkerId === workerId ? null : workerId);
  }

  function handleNodeKeyDown(event: KeyboardEvent, workerId: string) {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      toggleWorker(workerId);
    } else if (event.key === 'Escape' && props.selectedWorkerId === workerId) {
      event.preventDefault();
      props.onSelectWorker?.(null);
    }
  }

  return (
    <div
      class="relative overflow-hidden rounded-xl border border-border bg-subtle/50 p-3.5 sm:p-4"
      data-testid="fleet-radar"
    >
      <div class="mb-2 flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5">
        <div class="inline-flex items-center gap-2 text-xs font-medium text-ink">
          <span
            class="h-1.5 w-1.5 rounded-full transition-colors duration-300"
            style={{
              background:
                counts().busy > 0
                  ? STATUS_COLORS.busy
                  : counts().online > 0
                    ? STATUS_COLORS.online
                    : STATUS_COLORS.offline
            }}
          />
          Cluster Topology
          <span class="font-mono text-[11px] font-normal tabular-nums text-dim">
            {counts().active}/{counts().total}
          </span>
        </div>

        <div class="flex flex-wrap items-center gap-x-3.5 gap-y-1 text-[11px] text-muted" aria-hidden="true">
          <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span
              class="h-1.5 w-1.5 shrink-0 rounded-full"
              style={{ background: STATUS_COLORS.online }}
            />
            Online
          </span>
          <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span
              class="h-1.5 w-1.5 shrink-0 rounded-full"
              style={{ background: STATUS_COLORS.busy }}
            />
            Working
          </span>
          <Show when={counts().draining > 0}>
            <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
              <span
                class="h-1.5 w-1.5 shrink-0 rounded-full"
                style={{ background: STATUS_COLORS.draining }}
              />
              Draining
            </span>
          </Show>
          <Show when={counts().reconnecting > 0}>
            <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
              <span
                class="h-1.5 w-1.5 shrink-0 rounded-full"
                style={{ background: STATUS_COLORS.reconnecting }}
              />
              Reconnecting
            </span>
          </Show>
          <Show when={props.localWorkerId}>
            <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
              <span class="h-2.5 w-2.5 shrink-0 rounded-full border border-dashed border-muted" />
              Local
            </span>
          </Show>
        </div>
      </div>

      <div class="relative w-full">
        <svg
          class="block h-auto max-h-[244px] w-full select-none"
          viewBox={`0 0 ${VIEWBOX_W} ${VIEWBOX_H}`}
          width="100%"
          role="group"
          aria-label={svgAriaLabel()}
        >
          {/* Subtle architectural concentric guides */}
          <ellipse
            cx={HUB_X}
            cy={HUB_Y}
            rx={OUTER_RX}
            ry={OUTER_RY}
            fill="none"
            stroke="var(--color-border)"
            stroke-width="1"
            stroke-opacity="0.7"
          />
          <ellipse
            cx={HUB_X}
            cy={HUB_Y}
            rx={INNER_RX}
            ry={INNER_RY}
            fill="none"
            stroke="var(--color-border-strong)"
            stroke-width="1"
            stroke-opacity="0.45"
            stroke-dasharray="2 5"
          />

          {/* Clean hairline connection arcs */}
          <g>
            <For each={nodes()}>
              {(node) => {
                const isSelected = () =>
                  Boolean(props.selectedWorkerId && node.worker.id === props.selectedWorkerId);
                const arcStroke = () => {
                  if (node.isBusy) return STATUS_COLORS.busy;
                  if (isSelected()) return node.statusColor;
                  return node.isOffline ? 'var(--color-border)' : 'var(--color-border-strong)';
                };
                const arcWidth = () => {
                  if (isSelected() && node.isBusy) return '2';
                  if (node.isBusy || isSelected()) return '1.5';
                  return '1';
                };
                const arcOpacity = () => {
                  if (node.isBusy && isSelected()) return '0.9';
                  if (node.isBusy) return '0.68';
                  if (isSelected()) return '0.78';
                  if (node.isOffline) return '0.45';
                  return '0.6';
                };

                return (
                  <path
                    d={node.arcPath}
                    fill="none"
                    stroke={arcStroke()}
                    stroke-width={arcWidth()}
                    stroke-opacity={arcOpacity()}
                    stroke-dasharray={node.isOffline ? '3 4' : undefined}
                    stroke-linecap="round"
                    style={{
                      transition: 'stroke 300ms ease, stroke-opacity 300ms ease, stroke-width 200ms ease'
                    }}
                  />
                );
              }}
            </For>
          </g>

          {/* Calm central coordinator hub */}
          <g pointer-events="none">
            <circle
              cx={HUB_X}
              cy={HUB_Y}
              r="28"
              fill="none"
              stroke="var(--color-border)"
              stroke-width="1"
              stroke-opacity="0.55"
            />
            <circle
              cx={HUB_X}
              cy={HUB_Y}
              r="22"
              fill="var(--color-surface)"
              stroke={
                counts().busy > 0
                  ? STATUS_COLORS.busy
                  : counts().online > 0
                    ? STATUS_COLORS.online
                    : 'var(--color-border-strong)'
              }
              stroke-opacity={counts().active > 0 ? '0.65' : '0.9'}
              stroke-width="1.25"
              style={{ transition: 'stroke 300ms ease, stroke-opacity 300ms ease' }}
            />
            <text
              x={HUB_X}
              y={HUB_Y - 2.5}
              text-anchor="middle"
              dominant-baseline="middle"
              fill="var(--color-ink)"
              style={{
                'font-family': 'var(--font-sans)',
                'font-size': '13.5px',
                'font-weight': '600',
                'font-variant-numeric': 'tabular-nums'
              }}
            >
              {counts().active}
            </text>
            <text
              x={HUB_X}
              y={HUB_Y + 9.5}
              text-anchor="middle"
              dominant-baseline="middle"
              fill="var(--color-dim)"
              style={{
                'font-family': 'var(--font-sans)',
                'font-size': '7.5px',
                'font-weight': '500',
                'letter-spacing': '0.08em'
              }}
            >
              HUB
            </text>
          </g>

          {/* Device nodes */}
          <g>
            <For each={nodes()}>
              {(node) => {
                const isSelected = () =>
                  Boolean(props.selectedWorkerId && node.worker.id === props.selectedWorkerId);
                return (
                  <g
                    class="tg-radar-node"
                    transform={`translate(${node.x.toFixed(1)} ${node.y.toFixed(1)})`}
                    role="button"
                    tabIndex={0}
                    aria-label={node.ariaLabel}
                    aria-pressed={isSelected()}
                    data-worker-id={node.worker.id}
                    data-tier={node.tier}
                    style={{
                      transition: 'transform 200ms cubic-bezier(0.22, 1, 0.36, 1), opacity 200ms ease',
                      opacity: node.isOffline ? '0.68' : '1'
                    }}
                    onClick={() => toggleWorker(node.worker.id)}
                    onKeyDown={(e) => handleNodeKeyDown(e, node.worker.id)}
                  >
                    <circle r="22" fill="transparent" />

                    <circle
                      class="tg-radar-focus-ring"
                      r="19"
                      fill="none"
                      stroke={STATUS_COLORS.busy}
                      stroke-width="1.5"
                      opacity="0"
                      style={{ transition: 'opacity 200ms ease' }}
                    />

                    <Show when={isSelected()}>
                      <circle
                        r="17"
                        fill={node.statusColor}
                        fill-opacity="0.09"
                        stroke={node.statusColor}
                        stroke-opacity="0.7"
                        stroke-width="1.25"
                        style={{ transition: 'stroke 300ms ease, fill 300ms ease' }}
                      />
                    </Show>

                    <Show when={node.isLocal}>
                      <circle
                        r="14.8"
                        fill="none"
                        stroke="var(--color-muted)"
                        stroke-width="1"
                        stroke-dasharray="2.5 2.5"
                        stroke-opacity="0.7"
                      />
                    </Show>

                    <g class="tg-radar-node-body">
                      <circle
                        r="11"
                        fill="var(--color-surface)"
                        stroke={
                          isSelected()
                            ? node.statusColor
                            : node.isBusy
                              ? STATUS_COLORS.busy
                              : 'var(--color-border-strong)'
                        }
                        stroke-opacity={isSelected() || node.isBusy ? '0.85' : '0.9'}
                        stroke-width={isSelected() ? '1.5' : '1.2'}
                        style={{ transition: 'stroke 300ms ease, stroke-width 200ms ease' }}
                      />

                      <g
                        color={
                          node.isBusy
                            ? STATUS_COLORS.busy
                            : node.isOffline
                              ? 'var(--color-dim)'
                              : 'var(--color-muted)'
                        }
                        style={{ transition: 'color 300ms ease' }}
                      >
                        {getTierGlyph(node.tier)}
                      </g>

                      <circle
                        cx="8.5"
                        cy="-8.5"
                        r="3.2"
                        fill={node.statusColor}
                        stroke="var(--color-surface)"
                        stroke-width="1.5"
                        style={{ transition: 'fill 300ms ease' }}
                      />
                    </g>

                    <text
                      class="tg-radar-node-label"
                      x={node.labelX - node.x}
                      y={node.labelY - node.y}
                      text-anchor="middle"
                      dominant-baseline="middle"
                      style={{
                        'font-family': 'var(--font-sans)',
                        'font-size': '9.5px',
                        'font-weight': isSelected() ? '600' : '500',
                        'font-variant-numeric': 'tabular-nums',
                        fill: isSelected() ? 'var(--color-ink)' : 'var(--color-muted)',
                        transition: 'fill 200ms ease'
                      }}
                    >
                      {node.displayLabel}
                    </text>
                  </g>
                );
              }}
            </For>
          </g>
        </svg>

        <Show when={visibleWorkers().length === 0}>
          <p class="pb-1 text-center text-xs text-muted">
            Radar standing by. Click <strong class="font-medium text-ink">Subscribe to Tasks</strong>{' '}
            or paste the <strong class="font-medium text-ink">terminal join command</strong> to
            connect your first device.
          </p>
        </Show>
      </div>

      <Show when={visibleWorkers().length > 0}>
        <div class="mt-2.5 flex min-h-[36px] flex-wrap items-center justify-between gap-2 border-t border-border/80 pt-2.5">
          <Show
            when={selectedNode()}
            fallback={
              <span class="text-xs text-dim">
                Select a node to inspect hardware details and highlight its row below.
              </span>
            }
          >
            {(node) => (
              <div
                class="flex w-full flex-wrap items-center justify-between gap-x-3 gap-y-2 animate-[var(--animate-panel-in)]"
                data-testid="radar-detail-pill"
              >
                <div class="flex min-w-0 flex-wrap items-center gap-2">
                  <span class="text-xs font-semibold text-ink">
                    {node().worker.name || node().worker.id}
                  </span>
                  <Show when={node().isLocal}>
                    <span class="inline-flex items-center rounded-md border border-border bg-elevated px-1.5 py-0.5 text-[10px] font-medium text-muted">
                      Local node
                    </span>
                  </Show>
                  <span
                    class={`inline-flex items-center rounded-md border px-1.5 py-0.5 text-[10px] font-medium transition-colors duration-300 ${node().meta.badgeClass}`}
                  >
                    {node().tierLabel}
                  </span>
                  <span
                    class={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-medium capitalize transition-colors duration-300 ${statusBadgeClass(node().worker.status)}`}
                  >
                    <span
                      class="h-1.5 w-1.5 rounded-full transition-colors duration-300"
                      style={{ background: node().statusColor }}
                    />
                    {node().worker.status}
                  </span>
                  <span class="text-[11px] tabular-nums text-muted">
                    {formatHardwareSummary(node().worker)}
                  </span>
                </div>

                <div class="flex flex-wrap items-center gap-2">
                  <span class="text-[11px] tabular-nums text-muted">
                    {node().worker.completedTasks} done
                    {node().worker.failedTasks > 0 ? ` / ${node().worker.failedTasks} fail` : ''}
                  </span>
                  <button
                    type="button"
                    class="cursor-pointer rounded-md border border-border bg-surface px-2 py-0.5 text-[11px] font-medium text-muted transition-colors duration-200 hover:border-border-strong hover:text-ink"
                    aria-label="Clear radar selection"
                    onClick={() => props.onSelectWorker?.(null)}
                  >
                    Clear
                  </button>
                </div>
              </div>
            )}
          </Show>
        </div>
      </Show>
    </div>
  );
}
