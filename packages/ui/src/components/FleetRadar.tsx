import { For, Show, createMemo, createUniqueId } from 'solid-js';
import type { WorkerRecord } from '@tabgrid/protocol';
import { formatGflops } from '../utils/format';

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
  badgeBg: string;
  badgeBorder: string;
  badgeText: string;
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
    badgeBg: 'rgba(56, 189, 248, 0.14)',
    badgeBorder: 'rgba(56, 189, 248, 0.36)',
    badgeText: 'var(--accent-gpu, #38bdf8)'
  },
  npu: {
    tier: 'npu',
    label: 'NPU',
    shortTag: 'NPU',
    stroke: '#e879f9',
    secondary: '#fbbf24',
    fill: 'rgba(232, 121, 249, 0.16)',
    glow: 'rgba(232, 121, 249, 0.42)',
    badgeBg: 'rgba(232, 121, 249, 0.14)',
    badgeBorder: 'rgba(232, 121, 249, 0.36)',
    badgeText: 'var(--accent-npu, #e879f9)'
  },
  cpu: {
    tier: 'cpu',
    label: 'CPU',
    shortTag: 'CPU',
    stroke: '#34d399',
    secondary: '#10b981',
    fill: 'rgba(52, 211, 153, 0.15)',
    glow: 'rgba(52, 211, 153, 0.38)',
    badgeBg: 'rgba(52, 211, 153, 0.14)',
    badgeBorder: 'rgba(52, 211, 153, 0.34)',
    badgeText: 'var(--status-online, #34d399)'
  },
  offline: {
    tier: 'offline',
    label: 'Offline',
    shortTag: 'OFF',
    stroke: '#7b8798',
    secondary: '#64748b',
    fill: 'rgba(123, 135, 152, 0.12)',
    glow: 'rgba(123, 135, 152, 0.22)',
    badgeBg: 'rgba(123, 135, 152, 0.12)',
    badgeBorder: 'rgba(123, 135, 152, 0.28)',
    badgeText: 'var(--text-muted, #98a4b7)'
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
  labelY: number;
  displayLabel: string;
  tier: NodeTier;
  palette: TierPalette;
  hasDualAccel: boolean;
  isInnerOrbit: boolean;
  isBusy: boolean;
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
          <rect x="-1.4" y="-1.4" width="2.8" height="2.8" rx="0.5" fill="var(--bg-surface, #0f131b)" />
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
  const glowFilterId = `tg-radar-glow-${uid}`;

  const counts = createMemo(() => {
    let online = 0;
    let busy = 0;
    let offline = 0;
    let webgpu = 0;
    let npu = 0;
    for (const w of props.workers) {
      if (w.status === 'busy') {
        busy += 1;
      } else if (w.status === 'online') {
        online += 1;
      } else {
        offline += 1;
      }
      if (w.status !== 'offline') {
        if (w.capabilities.webgpu) webgpu += 1;
        if (w.capabilities.npu) npu += 1;
      }
    }
    return {
      total: props.workers.length,
      active: online + busy,
      online,
      busy,
      offline,
      webgpu,
      npu
    };
  });

  const nodes = createMemo<RadarNodeLayout[]>(() => {
    const innerWorkers: WorkerRecord[] = [];
    const outerWorkers: WorkerRecord[] = [];

    for (const w of props.workers) {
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
      const isOffline = worker.status === 'offline';
      const isLocal = Boolean(props.localWorkerId && worker.id === props.localWorkerId);
      const rawName = worker.name || worker.id.slice(0, 12);
      const shortName = truncateText(rawName, 13);
      const tagSuffix =
        worker.capabilities.webgpu && worker.capabilities.npu && !isOffline
          ? 'GPU+NPU'
          : palette.shortTag;
      const displayLabel = `${shortName} \u00b7 ${tagSuffix}`;
      const labelY = pos.y > HUB_Y + 62 ? pos.y - 20 : pos.y + 23;
      const beamPath = `M ${HUB_X} ${HUB_Y} L ${pos.x.toFixed(1)} ${pos.y.toFixed(1)}`;
      const ariaLabel = `${rawName}, ${palette.label}, ${worker.status}${isLocal ? ', local device' : ''}, ${worker.completedTasks} tasks completed`;

      return {
        worker,
        x: pos.x,
        y: pos.y,
        labelY,
        displayLabel,
        tier,
        palette,
        hasDualAccel:
          !isOffline && worker.capabilities.webgpu && Boolean(worker.capabilities.npu),
        isInnerOrbit,
        isBusy,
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
    <div class="tg-radar-card" data-testid="fleet-radar">
      <style>{`
        .tg-radar-card {
          position: relative;
          border-radius: var(--radius-md, 12px);
          border: 1px solid var(--border-subtle, rgba(255, 255, 255, 0.08));
          background: linear-gradient(
            180deg,
            var(--bg-recessed, #0b0e14) 0%,
            var(--bg-surface, #0f131b) 100%
          );
          overflow: hidden;
          margin-bottom: 16px;
          box-shadow: var(--edge-highlight, inset 0 1px 0 rgba(255, 255, 255, 0.04));
        }

        .tg-radar-topbar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 8px 14px;
          padding: 10px 14px 4px;
        }

        .tg-radar-heading {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.08em;
          text-transform: uppercase;
          color: var(--text-muted, #98a4b7);
        }

        .tg-radar-legend {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 10px;
          font-size: 0.7rem;
          color: var(--text-muted, #98a4b7);
        }

        .tg-radar-legend-item {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          white-space: nowrap;
        }

        .tg-radar-swatch {
          width: 7px;
          height: 7px;
          border-radius: 50%;
          flex-shrink: 0;
        }

        .tg-radar-swatch-ring {
          width: 9px;
          height: 9px;
          border-radius: 50%;
          border: 1.5px dashed var(--accent-primary, #38bdf8);
          flex-shrink: 0;
        }

        .tg-radar-swatch-beam {
          width: 14px;
          height: 2px;
          border-radius: 2px;
          background: repeating-linear-gradient(
            90deg,
            #38bdf8 0 4px,
            transparent 4px 7px
          );
          flex-shrink: 0;
        }

        .tg-radar-stage {
          position: relative;
          width: 100%;
          padding: 2px 8px 6px;
        }

        .tg-radar-svg {
          display: block;
          width: 100%;
          height: auto;
          max-height: 290px;
          user-select: none;
        }

        @keyframes tg-radar-sweep-rot {
          from {
            transform: rotate(0deg);
          }
          to {
            transform: rotate(360deg);
          }
        }

        @keyframes tg-radar-beam-flow {
          from {
            stroke-dashoffset: 26;
          }
          to {
            stroke-dashoffset: 0;
          }
        }

        @keyframes tg-radar-hub-pulse {
          0% {
            transform: scale(0.92);
            opacity: 0.55;
          }
          70%,
          100% {
            transform: scale(1.42);
            opacity: 0;
          }
        }

        @keyframes tg-radar-detail-in {
          from {
            opacity: 0;
            transform: translateY(4px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }

        .tg-radar-sweep {
          transform-origin: 0 0;
          animation: tg-radar-sweep-rot 9s linear infinite;
        }

        .tg-radar-sweep-idle {
          animation-duration: 6.5s;
        }

        .tg-radar-beam-active {
          stroke-dasharray: 6 7;
          animation: tg-radar-beam-flow 1.15s linear infinite;
        }

        .tg-radar-hub-halo {
          transform-box: fill-box;
          transform-origin: center;
          animation: tg-radar-hub-pulse 2.6s cubic-bezier(0.16, 1, 0.3, 1) infinite;
        }

        .tg-radar-node {
          cursor: pointer;
          outline: none;
          transition: opacity 150ms ease;
        }

        .tg-radar-node .tg-radar-node-body {
          transition: transform 180ms cubic-bezier(0.22, 1, 0.36, 1),
            filter 180ms ease;
          transform-box: fill-box;
          transform-origin: center;
        }

        .tg-radar-node:hover .tg-radar-node-body,
        .tg-radar-node:focus-visible .tg-radar-node-body,
        .tg-radar-node.is-selected .tg-radar-node-body {
          transform: scale(1.16);
        }

        .tg-radar-node:focus-visible .tg-radar-focus-ring {
          opacity: 1;
        }

        .tg-radar-node-label {
          font-family: var(--font-mono, ui-monospace, monospace);
          font-size: 9px;
          font-weight: 600;
          fill: var(--text-muted, #98a4b7);
          pointer-events: none;
          transition: fill 150ms ease;
        }

        .tg-radar-node:hover .tg-radar-node-label,
        .tg-radar-node:focus-visible .tg-radar-node-label,
        .tg-radar-node.is-selected .tg-radar-node-label {
          fill: var(--text-primary, #eef2f7);
        }

        .tg-radar-footer {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          padding: 9px 14px 11px;
          border-top: 1px solid var(--border-subtle, rgba(255, 255, 255, 0.065));
          background: rgba(255, 255, 255, 0.015);
          min-height: 44px;
        }

        .tg-radar-detail-pill {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 8px 12px;
          width: 100%;
          animation: tg-radar-detail-in 180ms cubic-bezier(0.16, 1, 0.3, 1) both;
        }

        .tg-radar-detail-main {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 6px 10px;
          min-width: 0;
        }

        .tg-radar-detail-name {
          font-weight: 700;
          font-size: 0.82rem;
          color: var(--text-primary, #eef2f7);
        }

        .tg-radar-detail-specs {
          font-family: var(--font-mono, ui-monospace, monospace);
          font-size: 0.72rem;
          color: var(--text-muted, #98a4b7);
          font-variant-numeric: tabular-nums;
        }

        .tg-radar-detail-right {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
        }

        .tg-radar-hint {
          font-size: 0.76rem;
          color: var(--text-muted, #98a4b7);
        }

        .tg-radar-empty-overlay {
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          gap: 4px;
          text-align: center;
          padding: 0 14px 12px;
          font-size: 0.78rem;
          color: var(--text-muted, #98a4b7);
        }

        .tg-radar-empty-overlay strong {
          color: var(--text-primary, #eef2f7);
        }

        @media (prefers-reduced-motion: reduce) {
          .tg-radar-sweep,
          .tg-radar-beam-active,
          .tg-radar-hub-halo {
            animation: none !important;
          }
        }
      `}</style>

      <div class="tg-radar-topbar">
        <div class="tg-radar-heading">
          <span
            class="status-dot"
            style={{
              color:
                counts().active > 0
                  ? 'var(--status-online, #34d399)'
                  : 'var(--text-dim, #667387)'
            }}
          />
          Live Cluster Topology
        </div>

        <div class="tg-radar-legend" aria-hidden="true">
          <span class="tg-radar-legend-item">
            <span class="tg-radar-swatch" style={{ background: TIER_PALETTES.webgpu.stroke }} />
            WebGPU
          </span>
          <span class="tg-radar-legend-item">
            <span class="tg-radar-swatch" style={{ background: TIER_PALETTES.npu.stroke }} />
            NPU
          </span>
          <span class="tg-radar-legend-item">
            <span class="tg-radar-swatch" style={{ background: TIER_PALETTES.cpu.stroke }} />
            CPU
          </span>
          <span class="tg-radar-legend-item">
            <span class="tg-radar-swatch" style={{ background: TIER_PALETTES.offline.stroke }} />
            Offline
          </span>
          <Show when={counts().busy > 0}>
            <span class="tg-radar-legend-item">
              <span class="tg-radar-swatch-beam" />
              Active beam
            </span>
          </Show>
          <Show when={props.localWorkerId}>
            <span class="tg-radar-legend-item">
              <span class="tg-radar-swatch-ring" />
              Local
            </span>
          </Show>
        </div>
      </div>

      <div class="tg-radar-stage">
        <svg
          class="tg-radar-svg"
          viewBox={`0 0 ${VIEWBOX_W} ${VIEWBOX_H}`}
          width="100%"
          role="img"
          aria-label={svgAriaLabel()}
        >
          <defs>
            <radialGradient id={bgGradId} cx="50%" cy="50%" r="55%">
              <stop offset="0%" stop-color="var(--accent-primary, #38bdf8)" stop-opacity="0.14" />
              <stop offset="55%" stop-color="var(--accent-secondary, #818cf8)" stop-opacity="0.05" />
              <stop offset="100%" stop-color="var(--accent-primary, #38bdf8)" stop-opacity="0" />
            </radialGradient>

            <linearGradient id={sweepGradId} x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stop-color="var(--accent-primary, #38bdf8)" stop-opacity="0" />
              <stop offset="100%" stop-color="var(--accent-primary, #38bdf8)" stop-opacity="0.22" />
            </linearGradient>

            <filter id={glowFilterId} x="-40%" y="-40%" width="180%" height="180%">
              <feGaussianBlur stdDeviation="2.6" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Ambient radial glow */}
          <ellipse cx={HUB_X} cy={HUB_Y} rx={OUTER_RX + 26} ry={OUTER_RY + 22} fill={`url(#${bgGradId})`} />

          {/* Subtle crosshair axes */}
          <line
            x1={HUB_X - OUTER_RX - 14}
            y1={HUB_Y}
            x2={HUB_X + OUTER_RX + 14}
            y2={HUB_Y}
            stroke="var(--border-subtle, rgba(255, 255, 255, 0.08))"
            stroke-width="1"
            stroke-dasharray="2 6"
          />
          <line
            x1={HUB_X}
            y1={HUB_Y - OUTER_RY - 12}
            x2={HUB_X}
            y2={HUB_Y + OUTER_RY + 12}
            stroke="var(--border-subtle, rgba(255, 255, 255, 0.08))"
            stroke-width="1"
            stroke-dasharray="2 6"
          />

          {/* Concentric dashed radar rings */}
          <ellipse
            cx={HUB_X}
            cy={HUB_Y}
            rx={OUTER_RX}
            ry={OUTER_RY}
            fill="none"
            stroke="var(--border-strong, rgba(255, 255, 255, 0.14))"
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
            stroke="var(--border-subtle, rgba(255, 255, 255, 0.09))"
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
            stroke="var(--accent-primary, #38bdf8)"
            stroke-opacity="0.22"
            stroke-width="1"
            stroke-dasharray="3 5"
          />

          {/* Outer compass ticks */}
          <g opacity="0.55">
            <For each={COMPASS_TICKS}>
              {(tick) => (
                <line
                  x1={tick.x1}
                  y1={tick.y1}
                  x2={tick.x2}
                  y2={tick.y2}
                  stroke={
                    tick.isCardinal
                      ? 'var(--accent-primary, #38bdf8)'
                      : 'var(--border-strong, rgba(255, 255, 255, 0.2))'
                  }
                  stroke-width={tick.isCardinal ? '1.3' : '0.9'}
                  stroke-linecap="round"
                />
              )}
            </For>
          </g>

          {/* Subtle elliptical radar sweep cone */}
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
                stroke="var(--accent-primary, #38bdf8)"
                stroke-width="1.2"
                stroke-opacity={counts().total === 0 ? '0.55' : '0.28'}
              />
            </g>
          </g>

          {/* Orbit labels */}
          <text
            x={HUB_X}
            y={HUB_Y - INNER_RY - 5}
            text-anchor="middle"
            font-size="7.5"
            font-family="var(--font-mono, ui-monospace, monospace)"
            letter-spacing="0.1em"
            fill="var(--text-dim, #667387)"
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
            font-family="var(--font-mono, ui-monospace, monospace)"
            letter-spacing="0.1em"
            fill="var(--text-dim, #667387)"
            opacity="0.62"
            pointer-events="none"
          >
            STANDBY / CPU
          </text>

          {/* Connection beams from Hub to each Worker */}
          <g class="tg-radar-beams">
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
                      filter={`url(#${glowFilterId})`}
                    />
                    <circle r="2.7" fill={node.palette.secondary} filter={`url(#${glowFilterId})`}>
                      <animateMotion dur="1.7s" repeatCount="indefinite" path={node.beamPath} />
                    </circle>
                  </Show>
                </g>
                );
              }}
            </For>
          </g>

          {/* Center Coordinator Hub */}
          <g class="tg-radar-hub" pointer-events="none">
            <Show when={counts().active > 0}>
              <circle
                class="tg-radar-hub-halo"
                cx={HUB_X}
                cy={HUB_Y}
                r="24"
                fill="none"
                stroke="var(--accent-primary, #38bdf8)"
                stroke-width="1.4"
              />
            </Show>

            {/* Cardinal connector pins */}
            <circle cx={HUB_X} cy={HUB_Y - 23} r="2" fill="var(--accent-primary, #38bdf8)" opacity="0.7" />
            <circle cx={HUB_X + 23} cy={HUB_Y} r="2" fill="var(--accent-secondary, #818cf8)" opacity="0.7" />
            <circle cx={HUB_X} cy={HUB_Y + 23} r="2" fill="var(--accent-primary, #38bdf8)" opacity="0.7" />
            <circle cx={HUB_X - 23} cy={HUB_Y} r="2" fill="var(--accent-secondary, #818cf8)" opacity="0.7" />

            <circle
              cx={HUB_X}
              cy={HUB_Y}
              r="22"
              fill="var(--bg-surface, #0f131b)"
              stroke={
                counts().busy > 0
                  ? 'var(--accent-primary, #38bdf8)'
                  : counts().active > 0
                    ? 'var(--status-online, #34d399)'
                    : 'var(--border-strong, rgba(255, 255, 255, 0.25))'
              }
              stroke-width="2"
            />
            <circle
              cx={HUB_X}
              cy={HUB_Y}
              r="18"
              fill="none"
              stroke="var(--accent-secondary, #818cf8)"
              stroke-opacity="0.35"
              stroke-width="1"
              stroke-dasharray="2 3"
            />
            <text
              x={HUB_X}
              y={HUB_Y + 1}
              text-anchor="middle"
              dominant-baseline="middle"
              font-family="var(--font-mono, ui-monospace, monospace)"
              font-size="13"
              font-weight="800"
              fill="var(--text-primary, #eef2f7)"
            >
              {counts().active}
            </text>
            <text
              x={HUB_X}
              y={HUB_Y + 12}
              text-anchor="middle"
              dominant-baseline="middle"
              font-family="var(--font-mono, ui-monospace, monospace)"
              font-size="6.4"
              font-weight="700"
              letter-spacing="0.08em"
              fill="var(--text-muted, #98a4b7)"
            >
              {counts().active > 0 ? 'LIVE' : 'IDLE'}
            </text>
            <text
              x={HUB_X}
              y={HUB_Y + 34}
              text-anchor="middle"
              font-family="var(--font-mono, ui-monospace, monospace)"
              font-size="8"
              font-weight="700"
              letter-spacing="0.08em"
              fill="var(--text-dim, #667387)"
            >
              HUB
            </text>
          </g>

          {/* Interactive Worker Nodes */}
          <g class="tg-radar-nodes">
            <For each={nodes()}>
              {(node) => {
                const isSelected = () =>
                  Boolean(props.selectedWorkerId && node.worker.id === props.selectedWorkerId);
                return (
                <g
                  class={`tg-radar-node ${isSelected() ? 'is-selected' : ''} ${
                    node.isLocal ? 'is-local' : ''
                  }`}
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
                  {/* Larger invisible hit area for effortless click/tap */}
                  <circle r="22" fill="transparent" />

                  {/* Keyboard focus ring */}
                  <circle
                    class="tg-radar-focus-ring"
                    r="21"
                    fill="none"
                    stroke="var(--border-focus, #38bdf8)"
                    stroke-width="1.8"
                    opacity="0"
                  />

                  {/* Selected halo ring */}
                  <Show when={isSelected()}>
                    <circle
                      r="19.5"
                      fill={node.palette.fill}
                      stroke={node.palette.stroke}
                      stroke-width="1.8"
                      filter={`url(#${glowFilterId})`}
                    />
                  </Show>

                  {/* Local device subtle outer dashed ring */}
                  <Show when={node.isLocal}>
                    <circle
                      r="16.5"
                      fill="none"
                      stroke="var(--accent-primary, #38bdf8)"
                      stroke-width="1.35"
                      stroke-dasharray="3 2.5"
                      opacity="0.88"
                    />
                  </Show>

                  {/* Node body */}
                  <g class="tg-radar-node-body">
                    <Show when={node.isBusy}>
                      <circle
                        r="14.5"
                        fill={node.palette.glow}
                        opacity="0.32"
                      />
                    </Show>

                    <circle
                      r={node.isBusy || isSelected() ? '12' : '10.8'}
                      fill="var(--bg-surface, #0f131b)"
                      stroke={node.palette.stroke}
                      stroke-width={isSelected() ? '2.2' : node.isBusy ? '2' : '1.6'}
                    />
                    <circle
                      r={node.isBusy || isSelected() ? '9.6' : '8.5'}
                      fill={node.palette.fill}
                    />

                    {/* Dual GPU+NPU accent arc */}
                    <Show when={node.hasDualAccel}>
                      <path
                        d="M 0 -12 A 12 12 0 0 1 12 0"
                        fill="none"
                        stroke="#38bdf8"
                        stroke-width="2"
                        stroke-linecap="round"
                      />
                    </Show>

                    {/* Hardware tier glyph */}
                    <g color={node.palette.stroke}>{getTierGlyph(node.tier)}</g>

                    {/* Status dot on top-right rim */}
                    <circle
                      cx="8.5"
                      cy="-8.5"
                      r="3.2"
                      fill={
                        node.isBusy
                          ? '#38bdf8'
                          : node.isOffline
                            ? '#64748b'
                            : '#34d399'
                      }
                      stroke="var(--bg-surface, #0f131b)"
                      stroke-width="1.3"
                    />
                  </g>

                  {/* Concise node label */}
                  <text
                    class="tg-radar-node-label"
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
          <div class="tg-radar-empty-overlay">
            <div>
              Radar standing by. Click <strong>Subscribe to Tasks</strong> or paste the{' '}
              <strong>terminal join command</strong> to bring your first device onto the grid.
            </div>
          </div>
        </Show>
      </div>

      <Show when={props.workers.length > 0}>
        <div class="tg-radar-footer">
          <Show
            when={selectedNode()}
            fallback={
              <span class="tg-radar-hint">
                Click or focus any node on the radar to inspect live telemetry and highlight it below.
              </span>
            }
          >
            {(node) => (
              <div class="tg-radar-detail-pill" data-testid="radar-detail-pill">
                <div class="tg-radar-detail-main">
                  <span class="tg-radar-detail-name">
                    {node().worker.name || node().worker.id}
                  </span>
                  <Show when={node().isLocal}>
                    <span class="badge badge-accent">Local node</span>
                  </Show>
                  <span
                    class="badge"
                    style={{
                      background: node().palette.badgeBg,
                      'border-color': node().palette.badgeBorder,
                      color: node().palette.badgeText
                    }}
                  >
                    {node().hasDualAccel ? 'WebGPU + NPU' : node().palette.label}
                  </span>
                  <span
                    class={`badge ${
                      node().worker.status === 'busy'
                        ? 'badge-accent'
                        : node().worker.status === 'online'
                          ? 'badge-success'
                          : 'badge-muted'
                    }`}
                  >
                    <span class="status-dot" />
                    {node().worker.status}
                  </span>
                  <span class="tg-radar-detail-specs">
                    {formatHardwareSummary(node().worker)}
                  </span>
                </div>

                <div class="tg-radar-detail-right">
                  <span class="badge badge-muted mono">
                    {node().worker.completedTasks} done
                    {node().worker.failedTasks > 0 ? ` / ${node().worker.failedTasks} fail` : ''}
                  </span>
                  <button
                    type="button"
                    class="btn btn-sm btn-ghost"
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
