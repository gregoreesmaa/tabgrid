import { For, Show, createMemo, createSignal, createUniqueId, onCleanup, onMount } from 'solid-js';
import type { WorkerRecord } from '@tabgrid/protocol';
import { deduplicateFleetWorkers, formatGflops } from '../utils/format';

export interface FleetRadarProps {
  workers: WorkerRecord[];
  localWorkerId?: string | null;
  selectedWorkerId?: string | null;
  onSelectWorker?: (workerId: string | null) => void;
}

type NodeTier = 'webgpu' | 'npu' | 'cpu' | 'offline';

interface TierPalette {
  tier: NodeTier;
  label: string;
  shortTag: string;
  stroke: string;
  secondary: string;
  fill: string;
  glow: string;
  badgeClass: string;
}

const TIER_PALETTES: Record<NodeTier, TierPalette> = {
  webgpu: {
    tier: 'webgpu',
    label: 'WebGPU',
    shortTag: 'GPU',
    stroke: '#38bdf8',
    secondary: '#818cf8',
    fill: 'rgba(56, 189, 248, 0.16)',
    glow: 'rgba(56, 189, 248, 0.45)',
    badgeClass: 'border-accent/35 bg-accent/15 text-accent'
  },
  npu: {
    tier: 'npu',
    label: 'NPU',
    shortTag: 'NPU',
    stroke: '#e879f9',
    secondary: '#fbbf24',
    fill: 'rgba(232, 121, 249, 0.16)',
    glow: 'rgba(232, 121, 249, 0.42)',
    badgeClass: 'border-npu/35 bg-npu/15 text-npu'
  },
  cpu: {
    tier: 'cpu',
    label: 'CPU',
    shortTag: 'CPU',
    stroke: '#34d399',
    secondary: '#10b981',
    fill: 'rgba(52, 211, 153, 0.15)',
    glow: 'rgba(52, 211, 153, 0.38)',
    badgeClass: 'border-ok/35 bg-ok/15 text-ok'
  },
  offline: {
    tier: 'offline',
    label: 'Offline',
    shortTag: 'OFF',
    stroke: '#7b8798',
    secondary: '#64748b',
    fill: 'rgba(123, 135, 152, 0.12)',
    glow: 'rgba(123, 135, 152, 0.22)',
    badgeClass: 'border-border bg-elevated text-muted'
  }
};

const VIEWBOX_W = 520;
const VIEWBOX_H = 260;
const HUB_X = VIEWBOX_W / 2;
const HUB_Y = VIEWBOX_H / 2;

const INNER_RX = 128;
const INNER_RY = 62;
const OUTER_RX = 204;
const OUTER_RY = 94;

const COMPASS_TICKS = Array.from({ length: 12 }, (_, idx) => {
  const angle = (idx * Math.PI) / 6;
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const isCardinal = idx % 3 === 0;
  const innerScale = isCardinal ? 0.945 : 0.968;
  return {
    x1: HUB_X + OUTER_RX * innerScale * cos,
    y1: HUB_Y + OUTER_RY * innerScale * sin,
    x2: HUB_X + OUTER_RX * 1.02 * cos,
    y2: HUB_Y + OUTER_RY * 1.02 * sin,
    isCardinal
  };
});

interface RadarNodeLayout {
  worker: WorkerRecord;
  x: number;
  y: number;
  labelX: number;
  labelY: number;
  displayLabel: string;
  tier: NodeTier;
  palette: TierPalette;
  hasDualAccel: boolean;
  isInnerOrbit: boolean;
  isBusy: boolean;
  isReconnecting: boolean;
  isOffline: boolean;
  isLocal: boolean;
  beamPath: string;
  ariaLabel: string;
}

function classifyWorkerTier(worker: WorkerRecord): NodeTier {
  if (worker.status === 'offline') {
    return 'offline';
  }
  if (worker.capabilities.npu) {
    return 'npu';
  }
  if (worker.capabilities.webgpu) {
    return 'webgpu';
  }
  return 'cpu';
}

function truncateText(text: string, maxLen: number): string {
  if (text.length <= maxLen) {
    return text;
  }
  return `${text.slice(0, Math.max(1, maxLen - 1))}\u2026`;
}

function isInnerOrbitWorker(worker: WorkerRecord): boolean {
  if (worker.status === 'offline') {
    return false;
  }
  return (
    worker.status === 'busy' ||
    worker.capabilities.webgpu ||
    Boolean(worker.capabilities.npu)
  );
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

function formatHardwareSummary(worker: WorkerRecord): string {
  const caps = worker.capabilities;
  const parts: string[] = [];
  if (caps.webgpu) {
    parts.push(caps.gpuRenderer || caps.gpuVendor || 'WebGPU');
  }
  if (caps.npu) {
    parts.push(caps.npuBackend || 'WebNN NPU');
  }
  parts.push(`${caps.cores} ${caps.cores === 1 ? 'core' : 'cores'}`);
  if (caps.gpuGflops && caps.gpuGflops > 0) {
    parts.push(`GPU ${formatGflops(caps.gpuGflops)}`);
  } else if (caps.cpuGflops && caps.cpuGflops > 0) {
    parts.push(`CPU ${formatGflops(caps.cpuGflops)}`);
  }
  return parts.join(' \u00b7 ');
}

function statusBadgeClass(status: WorkerRecord['status']): string {
  switch (status) {
    case 'busy':
      return 'border-accent/35 bg-accent/15 text-accent';
    case 'online':
      return 'border-ok/35 bg-ok/15 text-ok';
    case 'reconnecting':
      return 'border-warn/35 bg-warn/15 text-warn';
    case 'offline':
    default:
      return 'border-border bg-elevated text-muted';
  }
}

function getTierGlyph(tier: NodeTier) {
  switch (tier) {
    case 'webgpu':
      return (
        <path
          d="M 0 -4.8 L 4.5 0 L 0 4.8 L -4.5 0 Z"
          fill="currentColor"
          fill-opacity="0.9"
        />
      );
    case 'npu':
      return (
        <g fill="currentColor">
          <line
            x1="0"
            y1="-3.8"
            x2="-3.6"
            y2="2.8"
            stroke="currentColor"
            stroke-width="1.15"
            stroke-opacity="0.7"
          />
          <line
            x1="0"
            y1="-3.8"
            x2="3.6"
            y2="2.8"
            stroke="currentColor"
            stroke-width="1.15"
            stroke-opacity="0.7"
          />
          <line
            x1="-3.6"
            y1="2.8"
            x2="3.6"
            y2="2.8"
            stroke="currentColor"
            stroke-width="1.15"
            stroke-opacity="0.7"
          />
          <circle cx="0" cy="-3.8" r="1.6" />
          <circle cx="-3.6" cy="2.8" r="1.6" />
          <circle cx="3.6" cy="2.8" r="1.6" />
        </g>
      );
    case 'cpu':
      return (
        <g>
          <rect
            x="-3.6"
            y="-3.6"
            width="7.2"
            height="7.2"
            rx="1.2"
            fill="currentColor"
            fill-opacity="0.88"
          />
          <rect x="-1.4" y="-1.4" width="2.8" height="2.8" rx="0.5" fill="var(--color-surface)" />
        </g>
      );
    case 'offline':
    default:
      return (
        <line
          x1="-3.8"
          y1="0"
          x2="3.8"
          y2="0"
          stroke="currentColor"
          stroke-width="1.8"
          stroke-linecap="round"
        />
      );
  }
}

export function FleetRadar(props: FleetRadarProps) {
  const uid = createUniqueId();
  const bgGradId = `tg-radar-bg-${uid}`;
  const sweepGradId = `tg-radar-sweep-${uid}`;
  const [prefersReducedMotion, setPrefersReducedMotion] = createSignal(
    typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );

  onMount(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return;
    }
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setPrefersReducedMotion(mq.matches);
    const onChange = (event: MediaQueryListEvent) => {
      setPrefersReducedMotion(event.matches);
    };
    if (typeof mq.addEventListener === 'function') {
      mq.addEventListener('change', onChange);
      onCleanup(() => mq.removeEventListener('change', onChange));
    }
  });

  const visibleWorkers = createMemo(() => deduplicateFleetWorkers(props.workers));

  const counts = createMemo(() => {
    let online = 0;
    let busy = 0;
    let reconnecting = 0;
    let offline = 0;
    let webgpu = 0;
    let npu = 0;
    for (const w of visibleWorkers()) {
      if (w.status === 'busy') {
        busy += 1;
      } else if (w.status === 'online') {
        online += 1;
      } else if (w.status === 'reconnecting') {
        reconnecting += 1;
      } else {
        offline += 1;
      }
      if (w.status !== 'offline') {
        if (w.capabilities.webgpu) webgpu += 1;
        if (w.capabilities.npu) npu += 1;
      }
    }
    return {
      total: visibleWorkers().length,
      active: online + busy,
      online,
      busy,
      reconnecting,
      offline,
      webgpu,
      npu
    };
  });

  const nodes = createMemo<RadarNodeLayout[]>(() => {
    const innerWorkers: WorkerRecord[] = [];
    const outerWorkers: WorkerRecord[] = [];

    for (const w of visibleWorkers()) {
      if (isInnerOrbitWorker(w)) {
        innerWorkers.push(w);
      } else {
        outerWorkers.push(w);
      }
    }

    innerWorkers.sort((a, b) => a.id.localeCompare(b.id));
    outerWorkers.sort((a, b) => a.id.localeCompare(b.id));

    const innerStart = innerWorkers.length === 1 ? -0.18 * Math.PI : -0.62 * Math.PI;
    const outerStart =
      outerWorkers.length === 1
        ? 0.82 * Math.PI
        : innerStart + Math.PI / Math.max(2, innerWorkers.length || 2);

    const buildNode = (
      worker: WorkerRecord,
      pos: { x: number; y: number },
      isInnerOrbit: boolean
    ): RadarNodeLayout => {
      const tier = classifyWorkerTier(worker);
      const palette = TIER_PALETTES[tier];
      const isBusy = worker.status === 'busy';
      const isReconnecting = worker.status === 'reconnecting';
      const isOffline = worker.status === 'offline';
      const isLocal = Boolean(props.localWorkerId && worker.id === props.localWorkerId);
      const rawName = worker.name || worker.id.slice(0, 12);
      const shortName = truncateText(rawName, 13);
      const tagSuffix =
        worker.capabilities.webgpu && worker.capabilities.npu && !isOffline
          ? 'GPU+NPU'
          : palette.shortTag;
      const displayLabel = `${shortName} \u00b7 ${tagSuffix}`;
      const labelX = Math.max(56, Math.min(VIEWBOX_W - 56, pos.x));
      const labelY = pos.y > HUB_Y + 62 ? pos.y - 20 : pos.y + 23;
      const beamPath = `M ${HUB_X} ${HUB_Y} L ${pos.x.toFixed(1)} ${pos.y.toFixed(1)}`;
      const ariaLabel = `${rawName}, ${palette.label}, ${worker.status}${isLocal ? ', local device' : ''}, ${worker.completedTasks} tasks completed`;

      return {
        worker,
        x: pos.x,
        y: pos.y,
        labelX,
        labelY,
        displayLabel,
        tier,
        palette,
        hasDualAccel:
          !isOffline && worker.capabilities.webgpu && Boolean(worker.capabilities.npu),
        isInnerOrbit,
        isBusy,
        isReconnecting,
        isOffline,
        isLocal,
        beamPath,
        ariaLabel
      };
    };

    const layout: RadarNodeLayout[] = [];

    innerWorkers.forEach((worker, idx) => {
      const pos = computeOrbitPosition(
        idx,
        innerWorkers.length,
        INNER_RX,
        INNER_RY,
        innerStart,
        true
      );
      layout.push(buildNode(worker, pos, true));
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
      layout.push(buildNode(worker, pos, false));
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
      c.reconnecting > 0 ? `${c.reconnecting} reconnecting` : null,
      c.webgpu > 0 ? `${c.webgpu} WebGPU` : null,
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
      class="relative overflow-hidden rounded-xl border border-border bg-surface/80 p-3 shadow-inner"
      data-testid="fleet-radar"
    >
      <div class="mb-1 flex flex-wrap items-center justify-between gap-x-3 gap-y-1.5">
        <div class="inline-flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">
          <span
            class={`h-1.5 w-1.5 rounded-full ${counts().active > 0 ? 'bg-ok shadow-[0_0_6px_var(--color-ok)]' : 'bg-dim'}`}
          />
          Live Cluster Topology
        </div>

        <div class="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted" aria-hidden="true">
          <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span class="h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: TIER_PALETTES.webgpu.stroke }} />
            WebGPU
          </span>
          <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span class="h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: TIER_PALETTES.npu.stroke }} />
            NPU
          </span>
          <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span class="h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: TIER_PALETTES.cpu.stroke }} />
            CPU
          </span>
          <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span class="h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: TIER_PALETTES.offline.stroke }} />
            Offline
          </span>
          <Show when={counts().busy > 0}>
            <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
              <span
                class="h-0.5 w-3.5 shrink-0 rounded-full"
                style={{
                  background: 'repeating-linear-gradient(90deg, #38bdf8 0 4px, transparent 4px 7px)'
                }}
              />
              Active
            </span>
          </Show>
          <Show when={props.localWorkerId}>
            <span class="inline-flex items-center gap-1.5 whitespace-nowrap">
              <span class="h-2.5 w-2.5 shrink-0 rounded-full border border-dashed border-accent" />
              Local
            </span>
          </Show>
        </div>
      </div>

      <div class="relative w-full">
        <svg
          class="block h-auto max-h-[240px] w-full select-none"
          viewBox={`0 0 ${VIEWBOX_W} ${VIEWBOX_H}`}
          width="100%"
          role="group"
          aria-label={svgAriaLabel()}
        >
          <defs>
            <radialGradient id={bgGradId} cx="50%" cy="50%" r="55%">
              <stop offset="0%" stop-color="var(--color-accent)" stop-opacity="0.14" />
              <stop offset="55%" stop-color="var(--color-secondary)" stop-opacity="0.05" />
              <stop offset="100%" stop-color="var(--color-accent)" stop-opacity="0" />
            </radialGradient>

            <linearGradient id={sweepGradId} x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stop-color="var(--color-accent)" stop-opacity="0" />
              <stop offset="100%" stop-color="var(--color-accent)" stop-opacity="0.22" />
            </linearGradient>
          </defs>

          <ellipse cx={HUB_X} cy={HUB_Y} rx={OUTER_RX + 26} ry={OUTER_RY + 22} fill={`url(#${bgGradId})`} />

          <line
            x1={HUB_X - OUTER_RX - 14}
            y1={HUB_Y}
            x2={HUB_X + OUTER_RX + 14}
            y2={HUB_Y}
            stroke="var(--color-border)"
            stroke-width="1"
            stroke-dasharray="2 6"
          />
          <line
            x1={HUB_X}
            y1={HUB_Y - OUTER_RY - 12}
            x2={HUB_X}
            y2={HUB_Y + OUTER_RY + 12}
            stroke="var(--color-border)"
            stroke-width="1"
            stroke-dasharray="2 6"
          />

          <ellipse
            cx={HUB_X}
            cy={HUB_Y}
            rx={OUTER_RX}
            ry={OUTER_RY}
            fill="none"
            stroke="var(--color-border-strong)"
            stroke-width="1"
            stroke-dasharray="4 6"
            opacity="0.7"
          />
          <ellipse
            cx={HUB_X}
            cy={HUB_Y}
            rx={(INNER_RX + OUTER_RX) / 2}
            ry={(INNER_RY + OUTER_RY) / 2}
            fill="none"
            stroke="var(--color-border)"
            stroke-width="1"
            stroke-dasharray="2 7"
            opacity="0.65"
          />
          <ellipse
            cx={HUB_X}
            cy={HUB_Y}
            rx={INNER_RX}
            ry={INNER_RY}
            fill="none"
            stroke="var(--color-accent)"
            stroke-opacity="0.24"
            stroke-width="1"
            stroke-dasharray="3 5"
          />

          <g opacity="0.55">
            <For each={COMPASS_TICKS}>
              {(tick) => (
                <line
                  x1={tick.x1}
                  y1={tick.y1}
                  x2={tick.x2}
                  y2={tick.y2}
                  stroke={tick.isCardinal ? 'var(--color-accent)' : 'var(--color-border-strong)'}
                  stroke-width={tick.isCardinal ? '1.3' : '0.9'}
                  stroke-linecap="round"
                />
              )}
            </For>
          </g>

          <g
            transform={`translate(${HUB_X} ${HUB_Y}) scale(1 ${(OUTER_RY / OUTER_RX).toFixed(4)})`}
            pointer-events="none"
          >
            <g class={counts().total === 0 ? 'tg-radar-sweep tg-radar-sweep-idle' : 'tg-radar-sweep'}>
              <path
                d={`M 0 0 L ${OUTER_RX} 0 A ${OUTER_RX} ${OUTER_RX} 0 0 0 ${(
                  OUTER_RX * Math.cos(-0.62)
                ).toFixed(1)} ${(OUTER_RX * Math.sin(-0.62)).toFixed(1)} Z`}
                fill={`url(#${sweepGradId})`}
                opacity={counts().total === 0 ? '0.85' : '0.45'}
              />
              <line
                x1="0"
                y1="0"
                x2={OUTER_RX}
                y2="0"
                stroke="var(--color-accent)"
                stroke-width="1.2"
                stroke-opacity={counts().total === 0 ? '0.55' : '0.28'}
              />
            </g>
          </g>

          <text
            x={HUB_X}
            y={HUB_Y - INNER_RY - 5}
            text-anchor="middle"
            font-size="7.5"
            font-family="var(--font-mono)"
            letter-spacing="0.1em"
            fill="var(--color-dim)"
            opacity="0.72"
            pointer-events="none"
          >
            ACCELERATED
          </text>
          <text
            x={HUB_X}
            y={HUB_Y - OUTER_RY - 5}
            text-anchor="middle"
            font-size="7.5"
            font-family="var(--font-mono)"
            letter-spacing="0.1em"
            fill="var(--color-dim)"
            opacity="0.62"
            pointer-events="none"
          >
            STANDBY / CPU
          </text>

          <g>
            <For each={nodes()}>
              {(node) => {
                const isSelected = () =>
                  Boolean(props.selectedWorkerId && node.worker.id === props.selectedWorkerId);
                return (
                  <g>
                    <Show
                      when={node.isBusy}
                      fallback={
                        <path
                          d={node.beamPath}
                          fill="none"
                          stroke={node.palette.stroke}
                          stroke-width={isSelected() ? '1.8' : node.isOffline ? '1' : '1.25'}
                          stroke-opacity={
                            isSelected() ? '0.68' : node.isOffline ? '0.24' : '0.32'
                          }
                          stroke-dasharray={node.isOffline ? '2 5' : undefined}
                          stroke-linecap="round"
                        />
                      }
                    >
                      <path
                        d={node.beamPath}
                        fill="none"
                        stroke={node.palette.stroke}
                        stroke-width={isSelected() ? '5.5' : '4'}
                        stroke-opacity="0.2"
                        stroke-linecap="round"
                      />
                      <path
                        class="tg-radar-beam-active"
                        d={node.beamPath}
                        fill="none"
                        stroke={node.palette.stroke}
                        stroke-width={isSelected() ? '2.4' : '1.8'}
                        stroke-opacity="0.92"
                        stroke-linecap="round"
                      />
                      <Show when={!prefersReducedMotion()}>
                        <circle r="2.7" fill={node.palette.secondary}>
                          <animateMotion dur="1.7s" repeatCount="indefinite" path={node.beamPath} />
                        </circle>
                      </Show>
                    </Show>
                  </g>
                );
              }}
            </For>
          </g>

          <g pointer-events="none">
            <Show when={counts().active > 0}>
              <circle
                class="tg-radar-hub-halo"
                cx={HUB_X}
                cy={HUB_Y}
                r="24"
                fill="none"
                stroke="var(--color-accent)"
                stroke-width="1.4"
              />
            </Show>

            <circle cx={HUB_X} cy={HUB_Y - 23} r="2" fill="var(--color-accent)" opacity="0.7" />
            <circle cx={HUB_X + 23} cy={HUB_Y} r="2" fill="var(--color-secondary)" opacity="0.7" />
            <circle cx={HUB_X} cy={HUB_Y + 23} r="2" fill="var(--color-accent)" opacity="0.7" />
            <circle cx={HUB_X - 23} cy={HUB_Y} r="2" fill="var(--color-secondary)" opacity="0.7" />

            <circle
              cx={HUB_X}
              cy={HUB_Y}
              r="22"
              fill="var(--color-surface)"
              stroke={
                counts().busy > 0
                  ? 'var(--color-accent)'
                  : counts().active > 0
                    ? 'var(--color-ok)'
                    : 'var(--color-border-strong)'
              }
              stroke-width="2"
            />
            <circle
              cx={HUB_X}
              cy={HUB_Y}
              r="18"
              fill="none"
              stroke="var(--color-secondary)"
              stroke-opacity="0.35"
              stroke-width="1"
              stroke-dasharray="2 3"
            />
            <text
              x={HUB_X}
              y={HUB_Y + 1}
              text-anchor="middle"
              dominant-baseline="middle"
              font-family="var(--font-mono)"
              font-size="13"
              font-weight="800"
              fill="var(--color-ink)"
            >
              {counts().active}
            </text>
            <text
              x={HUB_X}
              y={HUB_Y + 12}
              text-anchor="middle"
              dominant-baseline="middle"
              font-family="var(--font-mono)"
              font-size="6.4"
              font-weight="700"
              letter-spacing="0.08em"
              fill="var(--color-muted)"
            >
              {counts().active > 0 ? 'LIVE' : 'IDLE'}
            </text>
            <text
              x={HUB_X}
              y={HUB_Y + 34}
              text-anchor="middle"
              font-family="var(--font-mono)"
              font-size="8"
              font-weight="700"
              letter-spacing="0.08em"
              fill="var(--color-dim)"
            >
              HUB
            </text>
          </g>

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
                    onClick={() => toggleWorker(node.worker.id)}
                    onKeyDown={(e) => handleNodeKeyDown(e, node.worker.id)}
                  >
                    <circle r="22" fill="transparent" />

                    <circle
                      class="tg-radar-focus-ring"
                      r="21"
                      fill="none"
                      stroke="var(--color-accent)"
                      stroke-width="1.8"
                      opacity="0"
                    />

                    <Show when={isSelected()}>
                      <circle
                        r="19.5"
                        fill={node.palette.fill}
                        stroke={node.palette.stroke}
                        stroke-width="1.8"
                      />
                    </Show>

                    <Show when={node.isLocal}>
                      <circle
                        r="16.5"
                        fill="none"
                        stroke="var(--color-accent)"
                        stroke-width="1.35"
                        stroke-dasharray="3 2.5"
                        opacity="0.88"
                      />
                    </Show>

                    <g class="tg-radar-node-body">
                      <Show when={node.isBusy}>
                        <circle r="14.5" fill={node.palette.glow} opacity="0.32" />
                      </Show>

                      <circle
                        r={node.isBusy || isSelected() ? '12' : '10.8'}
                        fill="var(--color-surface)"
                        stroke={node.palette.stroke}
                        stroke-width={isSelected() ? '2.2' : node.isBusy ? '2' : '1.6'}
                      />
                      <circle
                        r={node.isBusy || isSelected() ? '9.6' : '8.5'}
                        fill={node.palette.fill}
                      />

                      <Show when={node.hasDualAccel}>
                        <path
                          d="M 0 -12 A 12 12 0 0 1 12 0"
                          fill="none"
                          stroke="#38bdf8"
                          stroke-width="2"
                          stroke-linecap="round"
                        />
                      </Show>

                      <g color={node.palette.stroke}>{getTierGlyph(node.tier)}</g>

                      <circle
                        cx="8.5"
                        cy="-8.5"
                        r="3.2"
                        fill={
                          node.isBusy
                            ? '#38bdf8'
                            : node.isReconnecting
                              ? '#fbbf24'
                              : node.isOffline
                                ? '#64748b'
                                : '#34d399'
                        }
                        stroke="var(--color-surface)"
                        stroke-width="1.3"
                      />
                    </g>

                    <text
                      class="tg-radar-node-label"
                      x={node.labelX - node.x}
                      y={node.labelY - node.y}
                      text-anchor="middle"
                      dominant-baseline="middle"
                    >
                      {node.displayLabel}
                    </text>
                  </g>
                );
              }}
            </For>
          </g>
        </svg>

        <Show when={props.workers.length === 0}>
          <p class="pb-1 text-center text-xs text-muted">
            Radar standing by. Click <strong class="font-semibold text-ink">Subscribe to Tasks</strong> or
            paste the <strong class="font-semibold text-ink">terminal join command</strong> to bring your
            first device onto the grid.
          </p>
        </Show>
      </div>

      <Show when={props.workers.length > 0}>
        <div class="mt-2 flex min-h-[38px] flex-wrap items-center justify-between gap-2 border-t border-border pt-2.5">
          <Show
            when={selectedNode()}
            fallback={
              <span class="text-xs text-muted">
                Click or focus any node on the radar to inspect live telemetry and highlight it below.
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
                    <span class="inline-flex items-center rounded-full border border-accent/35 bg-accent/15 px-2 py-0.5 text-[11px] font-medium text-accent">
                      Local node
                    </span>
                  </Show>
                  <span
                    class={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium ${node().palette.badgeClass}`}
                  >
                    {node().hasDualAccel ? 'WebGPU + NPU' : node().palette.label}
                  </span>
                  <span
                    class={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium ${statusBadgeClass(node().worker.status)}`}
                  >
                    <span class="h-1.5 w-1.5 rounded-full bg-current" />
                    {node().worker.status}
                  </span>
                  <span class="font-mono text-[11px] tabular-nums text-muted">
                    {formatHardwareSummary(node().worker)}
                  </span>
                </div>

                <div class="flex flex-wrap items-center gap-2">
                  <span class="inline-flex items-center rounded-full border border-border bg-elevated px-2 py-0.5 font-mono text-[11px] tabular-nums text-muted">
                    {node().worker.completedTasks} done
                    {node().worker.failedTasks > 0 ? ` / ${node().worker.failedTasks} fail` : ''}
                  </span>
                  <button
                    type="button"
                    class="cursor-pointer rounded-md border border-border bg-elevated/70 px-2 py-0.5 text-[11px] font-medium text-muted transition-colors hover:border-border-strong hover:text-ink"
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
