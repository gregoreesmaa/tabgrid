import { For, Show, createMemo } from 'solid-js';
import { formatDuration } from '../utils/format';

export interface MetricSparklineSeries {
  label: string;
  values: number[];
  x?: number[];
  color?: string;
  dashed?: boolean;
}

export interface SparklinePointInput {
  step?: number;
  loss?: number;
  valLoss?: number;
  ts?: number;
}

export function buildLossSparklineSeries(
  pts: readonly SparklinePointInput[]
): MetricSparklineSeries[] {
  const metricPts = pts.filter(
    (p) =>
      (typeof p.loss === 'number' && Number.isFinite(p.loss)) ||
      (typeof p.valLoss === 'number' && Number.isFinite(p.valLoss))
  );
  if (metricPts.length === 0) {
    return [];
  }
  const allHaveStep = metricPts.every(
    (p) => typeof p.step === 'number' && Number.isFinite(p.step)
  );
  const lossVals: number[] = [];
  const lossX: number[] = [];
  const valLossVals: number[] = [];
  const valLossX: number[] = [];

  for (let i = 0; i < metricPts.length; i += 1) {
    const p = metricPts[i]!;
    const xCoord = allHaveStep ? p.step! : i;
    if (typeof p.loss === 'number' && Number.isFinite(p.loss)) {
      lossVals.push(p.loss);
      lossX.push(xCoord);
    }
    if (typeof p.valLoss === 'number' && Number.isFinite(p.valLoss)) {
      valLossVals.push(p.valLoss);
      valLossX.push(xCoord);
    }
  }

  const list: MetricSparklineSeries[] = [];
  if (lossVals.length >= 2) {
    list.push({
      label: 'loss',
      values: lossVals,
      x: lossX,
      color: 'var(--color-accent)'
    });
  }
  if (valLossVals.length >= 2) {
    list.push({
      label: 'valLoss',
      values: valLossVals,
      x: valLossX,
      color: 'var(--color-warn)',
      dashed: true
    });
  }
  return list;
}

export interface MetricSparklineProps {
  series: MetricSparklineSeries[];
  height?: number;
  width?: number;
  step?: number;
  etaMs?: number;
  compact?: boolean;
  ariaLabel?: string;
  class?: string;
}

const DEFAULT_COLORS = [
  'var(--color-accent)',
  'var(--color-warn)',
  'var(--color-ok)',
  'var(--color-secondary)'
];

const DEFAULT_VIEWBOX_WIDTH = 220;
const PAD_X = 2;
const PAD_Y = 4;

function formatMetricValue(value: number): string {
  if (!Number.isFinite(value)) {
    return '-';
  }
  const abs = Math.abs(value);
  if (abs === 0) {
    return '0';
  }
  if (abs < 0.001) {
    return value.toExponential(2);
  }
  if (abs < 10) {
    return value.toFixed(3);
  }
  if (abs < 100) {
    return value.toFixed(2);
  }
  return value.toFixed(1);
}

interface NormalizedSeries {
  label: string;
  values: number[];
  xs?: number[];
  color: string;
  dashed: boolean;
  latest: number | undefined;
}

function safeNormalizedRatio(value: number, lo: number, hi: number, span: number): number {
  if (span === 0) {
    return 0.5;
  }
  if (!Number.isFinite(span)) {
    const halfHi = hi * 0.5;
    const halfLo = lo * 0.5;
    const halfSpan = halfHi - halfLo;
    if (!Number.isFinite(halfSpan) || halfSpan <= 0) {
      return 0.5;
    }
    return Math.max(0, Math.min(1, (halfHi - value * 0.5) / halfSpan));
  }
  return Math.max(0, Math.min(1, (hi - value) / span));
}

function safeForwardRatio(value: number, minX: number, maxX: number, spanX: number): number {
  if (spanX === 0) {
    return 0.5;
  }
  if (!Number.isFinite(spanX)) {
    const halfMax = maxX * 0.5;
    const halfMin = minX * 0.5;
    const halfSpan = halfMax - halfMin;
    if (!Number.isFinite(halfSpan) || halfSpan <= 0) {
      return 0.5;
    }
    return Math.max(0, Math.min(1, (value * 0.5 - halfMin) / halfSpan));
  }
  return Math.max(0, Math.min(1, (value - minX) / spanX));
}

export function MetricSparkline(props: MetricSparklineProps) {
  const compact = () => Boolean(props.compact);

  const height = () => {
    const raw = props.height;
    if (typeof raw === 'number' && Number.isFinite(raw) && raw >= 16) {
      return Math.round(raw);
    }
    return compact() ? 28 : 64;
  };

  const viewBoxWidth = () => {
    const raw = props.width;
    if (typeof raw === 'number' && Number.isFinite(raw) && raw >= 40) {
      return Math.round(raw);
    }
    return DEFAULT_VIEWBOX_WIDTH;
  };

  const normalizedSeries = createMemo<NormalizedSeries[]>(() =>
    props.series.map((item, idx) => {
      const rawValues = item.values ?? [];
      const hasX = Array.isArray(item.x);
      const finite: number[] = [];
      const finiteX: number[] = [];
      const len = hasX ? Math.min(rawValues.length, item.x!.length) : rawValues.length;
      for (let i = 0; i < len; i += 1) {
        const v = rawValues[i];
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          continue;
        }
        if (hasX) {
          const xVal = item.x![i];
          if (typeof xVal !== 'number' || !Number.isFinite(xVal)) {
            continue;
          }
          finiteX.push(xVal);
        }
        finite.push(v);
      }
      return {
        label: item.label,
        values: finite,
        ...(hasX ? { xs: finiteX } : {}),
        color: item.color ?? DEFAULT_COLORS[idx % DEFAULT_COLORS.length]!,
        dashed: Boolean(item.dashed),
        latest: finite.length > 0 ? finite[finite.length - 1] : undefined
      };
    })
  );

  const bounds = createMemo(() => {
    let minVal = Number.POSITIVE_INFINITY;
    let maxVal = Number.NEGATIVE_INFINITY;
    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxCount = 0;

    for (const s of normalizedSeries()) {
      if (s.values.length > maxCount) {
        maxCount = s.values.length;
      }
      for (const v of s.values) {
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
      if (s.xs) {
        for (const xv of s.xs) {
          if (xv < minX) minX = xv;
          if (xv > maxX) maxX = xv;
        }
      }
    }

    const hasXBounds = Number.isFinite(minX) && Number.isFinite(maxX);
    const rawXSpan = hasXBounds ? maxX - minX : 0;
    const xBounds = hasXBounds
      ? {
          hasX: true,
          minX,
          maxX,
          spanX: maxX > minX ? (Number.isFinite(rawXSpan) ? rawXSpan : Number.POSITIVE_INFINITY) : 0
        }
      : { hasX: false, minX: 0, maxX: 0, spanX: 0 };

    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
      return { lo: 0, hi: 1, span: 1, maxCount, ...xBounds };
    }

    if (minVal === maxVal) {
      const rawPad = Math.abs(minVal) > 0 ? Math.abs(minVal) * 0.1 : 0.5;
      const candidateLo = minVal - rawPad;
      const candidateHi = maxVal + rawPad;
      if (
        Number.isFinite(candidateLo) &&
        Number.isFinite(candidateHi) &&
        Number.isFinite(candidateHi - candidateLo) &&
        candidateHi > candidateLo
      ) {
        return {
          lo: candidateLo,
          hi: candidateHi,
          span: candidateHi - candidateLo,
          maxCount,
          ...xBounds
        };
      }
      return { lo: minVal, hi: maxVal, span: 0, maxCount, ...xBounds };
    }

    const rawSpan = maxVal - minVal;
    if (!Number.isFinite(rawSpan) || rawSpan <= 0) {
      return {
        lo: minVal,
        hi: maxVal,
        span: Number.POSITIVE_INFINITY,
        maxCount,
        ...xBounds
      };
    }

    const pad = rawSpan * 0.06;
    const candidateLo = minVal - pad;
    const candidateHi = maxVal + pad;
    const lo = Number.isFinite(candidateLo) ? candidateLo : minVal;
    const hi = Number.isFinite(candidateHi) ? candidateHi : maxVal;
    const candidateSpan = hi - lo;
    const span = Number.isFinite(candidateSpan) && candidateSpan > 0 ? candidateSpan : rawSpan;
    return { lo, hi, span, maxCount, ...xBounds };
  });

  const paths = createMemo(() => {
    const h = height();
    const w = viewBoxWidth();
    const usableW = Math.max(4, w - PAD_X * 2);
    const usableH = Math.max(4, h - PAD_Y * 2);
    const { lo, hi, span, hasX, minX, maxX, spanX } = bounds();

    return normalizedSeries().map((s) => {
      const pts = s.values;
      const xs = s.xs;
      const useAlignedX = Boolean(xs && xs.length === pts.length && hasX && maxX > minX);
      if (pts.length === 0) {
        return { ...s, d: '', lastPoint: null as { x: number; y: number } | null };
      }
      if (pts.length === 1) {
        const y = PAD_Y + safeNormalizedRatio(pts[0]!, lo, hi, span) * usableH;
        const x = useAlignedX
          ? PAD_X + safeForwardRatio(xs![0]!, minX, maxX, spanX) * usableW
          : w - PAD_X;
        return { ...s, d: '', lastPoint: { x, y } };
      }
      const stepX = usableW / (pts.length - 1);
      let d = '';
      let lastX = PAD_X;
      let lastY = PAD_Y;
      for (let i = 0; i < pts.length; i += 1) {
        const x = useAlignedX
          ? PAD_X + safeForwardRatio(xs![i]!, minX, maxX, spanX) * usableW
          : PAD_X + i * stepX;
        const y = PAD_Y + safeNormalizedRatio(pts[i]!, lo, hi, span) * usableH;
        d += `${i === 0 ? 'M' : ' L'} ${x.toFixed(2)} ${y.toFixed(2)}`;
        lastX = x;
        lastY = y;
      }
      return {
        ...s,
        d,
        lastPoint: { x: lastX, y: lastY }
      };
    });
  });

  const hasAnyTrend = createMemo(() =>
    normalizedSeries().some((s) => s.values.length >= 2)
  );

  const readoutText = createMemo(() => {
    const parts: string[] = [];
    if (typeof props.step === 'number' && Number.isFinite(props.step) && props.step >= 0) {
      parts.push(`step ${Math.floor(props.step)}`);
    }
    if (
      typeof props.etaMs === 'number' &&
      Number.isFinite(props.etaMs) &&
      props.etaMs >= 0
    ) {
      parts.push(`ETA ${formatDuration(props.etaMs)}`);
    }
    return parts.join(' \u00b7 ');
  });

  const computedAriaLabel = createMemo(() => {
    if (props.ariaLabel) {
      return props.ariaLabel;
    }
    const summary = normalizedSeries()
      .filter((s) => s.latest !== undefined)
      .map((s) => `${s.label} ${formatMetricValue(s.latest!)}`)
      .join(', ');
    if (!summary) {
      return 'Metric sparkline: no data yet';
    }
    const readout = readoutText();
    return readout ? `Metric sparkline: ${summary} (${readout})` : `Metric sparkline: ${summary}`;
  });

  const containerStyle = () => {
    const style: Record<string, string> = {};
    if (typeof props.width === 'number' && Number.isFinite(props.width) && props.width > 0) {
      style.width = `${Math.round(props.width)}px`;
      style['max-width'] = '100%';
    }
    return style;
  };

  return (
    <div
      class={`tg-metric-sparkline flex flex-col ${
        compact()
          ? 'gap-1.5 rounded-lg border border-border/70 bg-subtle/45 px-2.5 py-2'
          : 'gap-2 rounded-xl border border-border/80 bg-surface/65 p-3'
      } ${props.class ?? ''}`}
      style={containerStyle()}
      data-testid="metric-sparkline"
    >
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="flex flex-wrap items-center gap-1.5">
          <For each={normalizedSeries()}>
            {(s) => (
              <Show when={s.latest !== undefined}>
                <span
                  class="inline-flex items-center gap-1.5 rounded border border-border/70 bg-elevated/80 px-1.5 py-0.5 font-mono text-[10.5px] font-medium tabular-nums text-ink"
                  data-testid="metric-sparkline-badge"
                  data-series-badge={s.label}
                >
                  <span
                    class="inline-block h-0.5 w-2.5 shrink-0"
                    style={{
                      'background-color': s.dashed ? 'transparent' : s.color,
                      'border-top': s.dashed ? `2px dashed ${s.color}` : 'none'
                    }}
                    aria-hidden="true"
                  />
                  <span class="text-muted">{s.label}</span>
                  <span>{formatMetricValue(s.latest!)}</span>
                </span>
              </Show>
            )}
          </For>
        </div>

        <Show when={readoutText().length > 0}>
          <span
            class="font-mono text-[10.5px] tabular-nums text-dim"
            data-testid="metric-sparkline-readout"
          >
            {readoutText()}
          </span>
        </Show>
      </div>

      <div
        class="relative w-full overflow-hidden rounded border border-border/50 bg-subtle/50"
        style={{ height: `${height()}px` }}
        role="img"
        aria-label={computedAriaLabel()}
      >
        <svg
          class="block h-full w-full"
          viewBox={`0 0 ${viewBoxWidth()} ${height()}`}
          preserveAspectRatio="none"
          aria-hidden="true"
          data-testid="metric-sparkline-svg"
        >
          <line
            x1="0"
            y1={height() - PAD_Y}
            x2={viewBoxWidth()}
            y2={height() - PAD_Y}
            stroke="var(--color-border-strong)"
            stroke-opacity="0.4"
            stroke-width="1"
            stroke-dasharray="2 4"
            vector-effect="non-scaling-stroke"
          />

          <For each={paths()}>
            {(s) => (
              <Show when={s.d.length > 0}>
                <path
                  d={s.d}
                  fill="none"
                  stroke={s.color}
                  stroke-width={compact() ? 1.5 : 1.75}
                  stroke-dasharray={s.dashed ? '4 3' : undefined}
                  stroke-linecap="round"
                  stroke-linejoin="round"
                  vector-effect="non-scaling-stroke"
                  data-testid="metric-sparkline-path"
                  data-series={s.label}
                  data-dashed={s.dashed ? 'true' : 'false'}
                />
              </Show>
            )}
          </For>

          <For each={paths()}>
            {(s) => (
              <Show when={s.lastPoint}>
                {(pt) => (
                  <circle
                    cx={pt().x.toFixed(2)}
                    cy={pt().y.toFixed(2)}
                    r={compact() ? 2 : 2.5}
                    fill={s.color}
                    vector-effect="non-scaling-stroke"
                  />
                )}
              </Show>
            )}
          </For>
        </svg>

        <Show when={!hasAnyTrend()}>
          <span class="pointer-events-none absolute inset-0 flex items-center justify-center text-[10.5px] text-dim">
            Waiting for metrics...
          </span>
        </Show>
      </div>
    </div>
  );
}
