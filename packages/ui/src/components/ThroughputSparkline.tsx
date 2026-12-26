import { Show, createMemo, createSignal, createUniqueId } from 'solid-js';
import { formatDuration, formatTimestamp } from '../utils/format';

export interface ThroughputSample {
  timestamp: number;
  tasksPerMin: number;
  avgMs: number;
  activeLanes: number;
}

export interface ThroughputSparklineProps {
  samples: ThroughputSample[];
  height?: number;
  label?: string;
}

const VIEWBOX_WIDTH = 240;
const PAD_TOP = 6;
const PAD_BOTTOM = 6;

function formatRate(value: number): string {
  if (!Number.isFinite(value) || value <= 0) {
    return '0';
  }
  if (value < 100) {
    return value.toFixed(1);
  }
  return Math.round(value).toString();
}

export function ThroughputSparkline(props: ThroughputSparklineProps) {
  const gradientId = `tg-spark-grad-${createUniqueId()}`;
  const [hoverIndex, setHoverIndex] = createSignal<number | null>(null);

  const height = () => {
    const raw = props.height ?? 56;
    return Number.isFinite(raw) && raw >= 24 ? Math.round(raw) : 56;
  };

  const label = () => props.label ?? 'Throughput';

  const hasTrend = createMemo(() => props.samples.length >= 2);

  const stats = createMemo(() => {
    const list = props.samples;
    if (list.length === 0) {
      return {
        latest: null as ThroughputSample | null,
        maxRate: 0,
        minRate: 0
      };
    }
    let maxRate = 0;
    let minRate = Number.POSITIVE_INFINITY;
    for (const s of list) {
      const rate = Number.isFinite(s.tasksPerMin) && s.tasksPerMin >= 0 ? s.tasksPerMin : 0;
      if (rate > maxRate) maxRate = rate;
      if (rate < minRate) minRate = rate;
    }
    return {
      latest: list[list.length - 1] ?? null,
      maxRate,
      minRate: Number.isFinite(minRate) ? minRate : 0
    };
  });

  const activeSample = createMemo(() => {
    const idx = hoverIndex();
    if (idx !== null && idx >= 0 && idx < props.samples.length) {
      return props.samples[idx] ?? null;
    }
    return stats().latest;
  });

  const geometry = createMemo(() => {
    const list = props.samples;
    const h = height();
    const usableH = Math.max(4, h - PAD_TOP - PAD_BOTTOM);
    const baselineY = h - PAD_BOTTOM;

    if (list.length < 2) {
      return {
        linePath: '',
        areaPath: '',
        baselineY,
        points: [] as Array<{ x: number; y: number; xPct: number; yPct: number }>
      };
    }

    const maxVal = stats().maxRate;
    const ceiling = maxVal > 0 ? maxVal * 1.12 : 1;
    const stepX = VIEWBOX_WIDTH / (list.length - 1);

    const points = list.map((sample, idx) => {
      const rate =
        Number.isFinite(sample.tasksPerMin) && sample.tasksPerMin >= 0
          ? sample.tasksPerMin
          : 0;
      const x = idx * stepX;
      const ratio = maxVal > 0 ? Math.min(1, rate / ceiling) : 0;
      const y = baselineY - ratio * usableH;
      return {
        x,
        y,
        xPct: (x / VIEWBOX_WIDTH) * 100,
        yPct: (y / h) * 100
      };
    });

    const linePath = points
      .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt.x.toFixed(2)} ${pt.y.toFixed(2)}`)
      .join(' ');

    const first = points[0];
    const last = points[points.length - 1];
    const areaPath =
      first && last
        ? `${linePath} L ${last.x.toFixed(2)} ${baselineY.toFixed(2)} L ${first.x.toFixed(2)} ${baselineY.toFixed(2)} Z`
        : '';

    return { linePath, areaPath, baselineY, points };
  });

  const ariaLabel = createMemo(() => {
    const latest = stats().latest;
    if (!hasTrend()) {
      return `${label()} sparkline: waiting for samples`;
    }
    return `${label()} sparkline: latest ${formatRate(latest?.tasksPerMin ?? 0)} tasks per minute across ${props.samples.length} samples`;
  });

  function handlePointerMove(event: PointerEvent) {
    const list = props.samples;
    if (list.length < 2) {
      return;
    }
    const target = event.currentTarget as HTMLElement | null;
    if (!target) {
      return;
    }
    const rect = target.getBoundingClientRect();
    if (rect.width <= 0) {
      return;
    }
    const fraction = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    const idx = Math.round(fraction * (list.length - 1));
    setHoverIndex(idx);
  }

  function handlePointerLeave() {
    setHoverIndex(null);
  }

  const focusedPoint = createMemo(() => {
    const pts = geometry().points;
    if (pts.length === 0) {
      return null;
    }
    const idx = hoverIndex();
    if (idx !== null && idx >= 0 && idx < pts.length) {
      return pts[idx] ?? null;
    }
    return pts[pts.length - 1] ?? null;
  });

  return (
    <div
      class="tg-sparkline"
      style={{
        display: 'flex',
        'flex-direction': 'column',
        gap: '6px',
        width: '100%'
      }}
    >
      <div
        class="tg-sparkline-header"
        style={{
          display: 'flex',
          'align-items': 'baseline',
          'justify-content': 'space-between',
          gap: '8px',
          'flex-wrap': 'wrap'
        }}
      >
        <span
          class="tg-sparkline-label"
          style={{
            'font-size': '0.75rem',
            'font-weight': 600,
            'text-transform': 'uppercase',
            'letter-spacing': '0.05em',
            color: 'var(--text-muted)'
          }}
        >
          {label()}
        </span>
        <span
          class="tg-sparkline-value mono"
          style={{
            'font-size': '1rem',
            'font-weight': 700,
            'font-variant-numeric': 'tabular-nums',
            color: 'var(--text)'
          }}
        >
          <Show when={activeSample()} fallback={<span>-</span>}>
            {(sample) => (
              <>
                {formatRate(sample().tasksPerMin)}{' '}
                <span
                  style={{
                    'font-size': '0.75rem',
                    'font-weight': 500,
                    color: 'var(--text-muted)'
                  }}
                >
                  /min
                </span>
              </>
            )}
          </Show>
        </span>
      </div>

      <div
        class="tg-sparkline-stage"
        role="img"
        aria-label={ariaLabel()}
        style={{
          position: 'relative',
          width: '100%',
          height: `${height()}px`,
          'border-radius': 'var(--radius-sm)',
          background: 'rgba(15, 23, 42, 0.55)',
          border: '1px solid var(--border)',
          overflow: 'hidden'
        }}
        onPointerMove={handlePointerMove}
        onPointerLeave={handlePointerLeave}
      >
        <svg
          class="tg-sparkline-svg"
          viewBox={`0 0 ${VIEWBOX_WIDTH} ${height()}`}
          preserveAspectRatio="none"
          aria-hidden="true"
          style={{
            display: 'block',
            width: '100%',
            height: '100%'
          }}
        >
          <defs>
            <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.38" />
              <stop offset="100%" stop-color="var(--accent)" stop-opacity="0.02" />
            </linearGradient>
          </defs>

          <line
            class="tg-sparkline-baseline"
            x1="0"
            y1={geometry().baselineY}
            x2={VIEWBOX_WIDTH}
            y2={geometry().baselineY}
            stroke="var(--border-strong)"
            stroke-width="1"
            stroke-dasharray={hasTrend() ? '2 4' : '4 4'}
            vector-effect="non-scaling-stroke"
          />

          <Show when={hasTrend()}>
            <path
              class="tg-sparkline-area"
              d={geometry().areaPath}
              fill={`url(#${gradientId})`}
            />
            <path
              class="tg-sparkline-line"
              d={geometry().linePath}
              fill="none"
              stroke="var(--accent)"
              stroke-width="2"
              stroke-linecap="round"
              stroke-linejoin="round"
              vector-effect="non-scaling-stroke"
            />
          </Show>
        </svg>

        <Show when={focusedPoint()}>
          {(pt) => (
            <span
              class="tg-sparkline-dot"
              aria-hidden="true"
              style={{
                position: 'absolute',
                left: `${pt().xPct}%`,
                top: `${pt().yPct}%`,
                width: '8px',
                height: '8px',
                transform: 'translate(-50%, -50%)',
                'border-radius': '50%',
                background: 'var(--accent)',
                border: '2px solid var(--bg)',
                'box-shadow': '0 0 0 3px rgba(56, 189, 248, 0.25)',
                'pointer-events': 'none'
              }}
            />
          )}
        </Show>

        <Show when={!hasTrend()}>
          <span
            class="tg-sparkline-empty"
            style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              'align-items': 'center',
              'justify-content': 'center',
              'font-size': '0.72rem',
              color: 'var(--text-dim)',
              'pointer-events': 'none'
            }}
          >
            {props.samples.length === 1 ? 'Collecting baseline...' : 'Waiting for telemetry'}
          </span>
        </Show>
      </div>

      <div
        class="tg-sparkline-meta mono"
        style={{
          display: 'flex',
          'align-items': 'center',
          'justify-content': 'space-between',
          gap: '8px',
          'font-size': '0.72rem',
          'font-variant-numeric': 'tabular-nums',
          color: 'var(--text-muted)',
          'flex-wrap': 'wrap'
        }}
      >
        <Show
          when={activeSample()}
          fallback={<span>Avg -  |  0 lanes</span>}
        >
          {(sample) => (
            <>
              <span>
                Avg {formatDuration(sample().avgMs)} | {sample().activeLanes}{' '}
                {sample().activeLanes === 1 ? 'lane' : 'lanes'}
              </span>
              <span>
                {hoverIndex() !== null
                  ? formatTimestamp(sample().timestamp)
                  : `Peak ${formatRate(stats().maxRate)} /min`}
              </span>
            </>
          )}
        </Show>
      </div>
    </div>
  );
}
