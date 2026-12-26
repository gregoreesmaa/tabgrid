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

function buildSmoothLinePath(
  points: Array<{ x: number; y: number }>,
  minY: number,
  maxY: number
): string {
  const n = points.length;
  if (n === 0) return '';
  if (n === 1) return `M ${points[0]!.x.toFixed(2)} ${points[0]!.y.toFixed(2)}`;
  if (n === 2) {
    return `M ${points[0]!.x.toFixed(2)} ${points[0]!.y.toFixed(2)} L ${points[1]!.x.toFixed(2)} ${points[1]!.y.toFixed(2)}`;
  }

  // Monotone cubic Hermite tangents (Fritsch-Carlson) for calm, overshoot-free curves.
  const dx: number[] = [];
  const dy: number[] = [];
  const m: number[] = [];
  for (let i = 0; i < n - 1; i += 1) {
    const p0 = points[i]!;
    const p1 = points[i + 1]!;
    const dxi = p1.x - p0.x;
    const dyi = p1.y - p0.y;
    dx.push(dxi);
    dy.push(dyi);
    m.push(dxi !== 0 ? dyi / dxi : 0);
  }

  const tangents: number[] = new Array(n).fill(0);
  tangents[0] = m[0] ?? 0;
  tangents[n - 1] = m[n - 2] ?? 0;
  for (let i = 1; i < n - 1; i += 1) {
    const mPrev = m[i - 1]!;
    const mNext = m[i]!;
    if (mPrev * mNext <= 0) {
      tangents[i] = 0;
    } else {
      tangents[i] = (mPrev + mNext) / 2;
    }
  }

  for (let i = 0; i < n - 1; i += 1) {
    const mi = m[i]!;
    if (mi === 0) {
      tangents[i] = 0;
      tangents[i + 1] = 0;
    } else {
      const a = tangents[i]! / mi;
      const b = tangents[i + 1]! / mi;
      const s = a * a + b * b;
      if (s > 9) {
        const tau = 3 / Math.sqrt(s);
        tangents[i] = tau * a * mi;
        tangents[i + 1] = tau * b * mi;
      }
    }
  }

  const clampY = (y: number) => Math.max(minY, Math.min(maxY, y));
  let path = `M ${points[0]!.x.toFixed(2)} ${points[0]!.y.toFixed(2)}`;
  for (let i = 0; i < n - 1; i += 1) {
    const p0 = points[i]!;
    const p1 = points[i + 1]!;
    const step = dx[i]! / 3;
    const cp1x = p0.x + step;
    const cp1y = clampY(p0.y + tangents[i]! * step);
    const cp2x = p1.x - step;
    const cp2y = clampY(p1.y - tangents[i + 1]! * step);
    path += ` C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p1.x.toFixed(2)} ${p1.y.toFixed(2)}`;
  }
  return path;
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
        maxRate: 0
      };
    }
    let maxRate = 0;
    for (const s of list) {
      const rate = Number.isFinite(s.tasksPerMin) && s.tasksPerMin >= 0 ? s.tasksPerMin : 0;
      if (rate > maxRate) maxRate = rate;
    }
    return {
      latest: list[list.length - 1] ?? null,
      maxRate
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

    const linePath = buildSmoothLinePath(points, PAD_TOP, baselineY);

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
    <div class="tg-sparkline flex w-full flex-col gap-2.5 rounded-xl border border-border/80 bg-elevated/40 p-3.5">
      <div class="tg-sparkline-header flex flex-wrap items-baseline justify-between gap-2">
        <span class="tg-sparkline-label text-[11px] font-medium uppercase tracking-[0.06em] text-muted">
          {label()}
        </span>
        <span class="tg-sparkline-value font-mono text-base font-semibold tabular-nums text-ink">
          <Show when={activeSample()} fallback={<span class="text-dim">-</span>}>
            {(sample) => (
              <>
                {formatRate(sample().tasksPerMin)}{' '}
                <span class="text-xs font-normal text-muted">/min</span>
              </>
            )}
          </Show>
        </span>
      </div>

      <div
        class="tg-sparkline-stage relative w-full overflow-hidden rounded-lg border border-border/60 bg-subtle/50"
        role="img"
        aria-label={ariaLabel()}
        style={{ height: `${height()}px` }}
        onPointerMove={handlePointerMove}
        onPointerLeave={handlePointerLeave}
      >
        <svg
          class="tg-sparkline-svg block h-full w-full"
          viewBox={`0 0 ${VIEWBOX_WIDTH} ${height()}`}
          preserveAspectRatio="none"
          aria-hidden="true"
        >
          <defs>
            <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="var(--color-secondary)" stop-opacity="0.18" />
              <stop offset="100%" stop-color="var(--color-secondary)" stop-opacity="0" />
            </linearGradient>
          </defs>

          <line
            class="tg-sparkline-baseline"
            x1="0"
            y1={geometry().baselineY}
            x2={VIEWBOX_WIDTH}
            y2={geometry().baselineY}
            stroke="var(--color-border-strong)"
            stroke-opacity="0.5"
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
              stroke="var(--color-secondary)"
              stroke-width="1.75"
              stroke-linecap="round"
              stroke-linejoin="round"
              vector-effect="non-scaling-stroke"
            />
          </Show>
        </svg>

        <Show when={focusedPoint()}>
          {(pt) => (
            <span
              class={`tg-sparkline-dot pointer-events-none absolute size-2 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-surface bg-secondary ${
                hoverIndex() === null ? 'transition-[left,top] duration-200 ease-out' : ''
              }`}
              aria-hidden="true"
              style={{
                left: `${pt().xPct}%`,
                top: `${pt().yPct}%`
              }}
            />
          )}
        </Show>

        <Show when={!hasTrend()}>
          <span class="tg-sparkline-empty pointer-events-none absolute inset-0 flex items-center justify-center text-[11px] font-medium text-dim">
            {props.samples.length === 1 ? 'Collecting baseline...' : 'Waiting for telemetry'}
          </span>
        </Show>
      </div>

      <div class="tg-sparkline-meta flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] tabular-nums text-muted">
        <Show when={activeSample()} fallback={<span>Avg - | 0 lanes</span>}>
          {(sample) => (
            <>
              <span>
                Avg {formatDuration(sample().avgMs)} | {sample().activeLanes}{' '}
                {sample().activeLanes === 1 ? 'lane' : 'lanes'}
              </span>
              <span class="text-dim">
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
