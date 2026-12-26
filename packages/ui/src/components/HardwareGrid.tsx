import { Show, createUniqueId } from 'solid-js';
import type { DeviceCapabilities } from '@tabgrid/protocol';
import { formatBytes, formatGflops } from '../utils/format';

export interface HardwareGridProps {
  capabilities: DeviceCapabilities | null;
  probing?: boolean;
  benchmarking?: boolean;
  onRebenchmark?: () => void;
}

const TABULAR_NUMS = { 'font-variant-numeric': 'tabular-nums' } as const;

const RESOURCE_ACCENTS = {
  gpu: '#38bdf8',
  cpu: '#818cf8',
  ram: '#34d399',
  disk: '#fbbf24',
  npu: '#e879f9',
  flops: '#fb923c'
} as const;

const RESOURCE_HINTS: Record<keyof typeof RESOURCE_ACCENTS, string> = {
  gpu: 'Routes WebGPU & shader-f16 tasks',
  cpu: 'Parallel WASM SIMD & JS worker lanes',
  ram: 'Enforces minMemoryGb task requirements',
  disk: 'Caches large model/WASM assets in OPFS',
  npu: 'Enables WebNN neural accelerator routing',
  flops: 'Ranks nodes for minCpuGflops / minGpuGflops'
};

function RoutingHint(props: { id: string; kind: keyof typeof RESOURCE_ACCENTS }) {
  const text = () => RESOURCE_HINTS[props.kind];
  return (
    <span
      id={props.id}
      class="tg-hw-tooltip"
      title={text()}
      style={{
        display: 'inline-flex',
        'align-items': 'center',
        gap: '5px',
        'margin-top': 'auto',
        'padding-top': '6px',
        'font-size': '0.72rem',
        'line-height': '1.3',
        color: 'var(--text-dim)'
      }}
    >
      <svg
        width="12"
        height="12"
        viewBox="0 0 16 16"
        fill="none"
        stroke="currentColor"
        stroke-width="1.5"
        stroke-linecap="round"
        stroke-linejoin="round"
        aria-hidden="true"
        style={{ 'flex-shrink': '0', opacity: '0.75' }}
      >
        <circle cx="8" cy="8" r="6" />
        <path d="M8 7.2v3.6M8 4.8h.01" />
      </svg>
      <span>{text()}</span>
    </span>
  );
}

function CardIcon(props: { kind: keyof typeof RESOURCE_ACCENTS }) {
  const stroke = () => RESOURCE_ACCENTS[props.kind];
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 16 16"
      fill="none"
      stroke={stroke()}
      stroke-width="1.6"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
      style={{ 'flex-shrink': '0' }}
    >
      {props.kind === 'gpu' && (
        <>
          <rect x="2" y="4" width="12" height="8" rx="1.5" />
          <path d="M5 12v2M8 12v2M11 12v2M5 7h2v2H5zM9 7h2" />
        </>
      )}
      {props.kind === 'cpu' && (
        <>
          <rect x="4" y="4" width="8" height="8" rx="1" />
          <path d="M6 1v3M10 1v3M6 12v3M10 12v3M1 6h3M1 10h3M12 6h3M12 10h3" />
        </>
      )}
      {props.kind === 'ram' && (
        <>
          <rect x="1.5" y="4.5" width="13" height="6" rx="1" />
          <path d="M4.5 6.5v2M8 6.5v2M11.5 6.5v2M3.5 10.5v2M8 10.5v2M12.5 10.5v2" />
        </>
      )}
      {props.kind === 'disk' && (
        <>
          <ellipse cx="8" cy="4" rx="5.5" ry="2" />
          <path d="M2.5 4v8c0 1.1 2.46 2 5.5 2s5.5-.9 5.5-2V4" />
          <path d="M2.5 8c0 1.1 2.46 2 5.5 2s5.5-.9 5.5-2" />
        </>
      )}
      {props.kind === 'npu' && (
        <>
          <circle cx="8" cy="8" r="2.2" />
          <circle cx="3" cy="3.5" r="1.2" />
          <circle cx="13" cy="3.5" r="1.2" />
          <circle cx="3" cy="12.5" r="1.2" />
          <circle cx="13" cy="12.5" r="1.2" />
          <path d="M4 4.3l2.3 2.1M12 4.3L9.7 6.4M4 11.7l2.3-2.1M12 11.7L9.7 9.6" />
        </>
      )}
      {props.kind === 'flops' && <path d="M9 1.5L3.5 9H8l-1 5.5L12.5 7H8l1-5.5z" />}
    </svg>
  );
}

function RefreshIcon(props: { spinning: boolean }) {
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      stroke-width="1.8"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
      class={props.spinning ? 'tg-spin' : undefined}
      style={{ 'flex-shrink': '0' }}
    >
      <path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9L13.5 5.5" />
      <path d="M13.5 2v3.5H10" />
      <Show when={props.spinning}>
        <animateTransform
          attributeName="transform"
          type="rotate"
          from="0 8 8"
          to="360 8 8"
          dur="0.85s"
          repeatCount="indefinite"
        />
      </Show>
    </svg>
  );
}

function computeBarPercent(value: number, maxValue: number): number {
  if (!Number.isFinite(value) || value <= 0 || !Number.isFinite(maxValue) || maxValue <= 0) {
    return 0;
  }
  return Math.min(100, Math.max(4, (value / maxValue) * 100));
}

export function HardwareGrid(props: HardwareGridProps) {
  const idPrefix = createUniqueId();
  const hintId = (kind: keyof typeof RESOURCE_ACCENTS) => `${idPrefix}-hw-tip-${kind}`;
  const caps = () => props.capabilities;

  const isWorking = () => Boolean(props.probing || props.benchmarking);

  const diskMetrics = () => {
    const c = caps();
    if (!c) {
      return { free: 0, quota: 0, used: 0, freePct: 0, hasQuota: false };
    }
    const quota = Math.max(0, c.diskQuotaBytes ?? 0);
    const free = Math.max(0, c.diskAvailableBytes ?? 0);
    const hasQuota = quota > 0;
    const clampedFree = hasQuota ? Math.min(free, quota) : free;
    const used = hasQuota ? Math.max(0, quota - clampedFree) : 0;
    const freePct = hasQuota ? Math.round((clampedFree / quota) * 100) : 0;
    return { free: clampedFree, quota, used, freePct, hasQuota };
  };

  const flopsMetrics = () => {
    const c = caps();
    const cpu = Math.max(0, c?.cpuGflops ?? 0);
    const gpu = Math.max(0, c?.gpuGflops ?? 0);
    const peak = Math.max(cpu, gpu, 0);
    return {
      cpu,
      gpu,
      hasAny: cpu > 0 || gpu > 0,
      cpuPct: computeBarPercent(cpu, peak),
      gpuPct: computeBarPercent(gpu, peak)
    };
  };

  const cardStyle = (kind: keyof typeof RESOURCE_ACCENTS, capable: boolean) => ({
    'border-top': `2px solid ${capable ? RESOURCE_ACCENTS[kind] : 'var(--border)'}`,
    'min-width': '0'
  });

  return (
    <section class="panel tg-hw-panel" aria-label="Device Hardware Resources">
      <div class="panel-header">
        <div>
          <h2 class="panel-title">Device Hardware Resources</h2>
          <p class="panel-subtitle">
            Automatically probed capabilities exposed to the TabGrid scheduler.
          </p>
        </div>
        <div class="hero-actions">
          <Show when={props.probing}>
            <span class="badge badge-accent">Probing hardware...</span>
          </Show>
          <Show when={props.onRebenchmark}>
            <button
              type="button"
              class="btn btn-sm tg-rebenchmark-btn"
              aria-busy={props.benchmarking ? 'true' : 'false'}
              disabled={isWorking()}
              onClick={() => props.onRebenchmark?.()}
            >
              <RefreshIcon spinning={Boolean(props.benchmarking)} />
              <span>{props.benchmarking ? 'Benchmarking...' : 'Re-benchmark'}</span>
            </button>
          </Show>
        </div>
      </div>

      <Show
        when={caps()}
        fallback={
          <div class="empty-state">
            {props.probing
              ? 'Detecting GPU, CPU cores, RAM, disk quota, NPU, and FLOPS...'
              : 'Hardware capabilities have not been probed yet.'}
          </div>
        }
      >
        {(c) => (
          <div
            class="hw-grid tg-hw-grid"
            style={{ 'grid-template-columns': 'repeat(auto-fit, minmax(min(220px, 100%), 1fr))' }}
          >
            {/* GPU */}
            <article
              class={`hw-card tg-hw-card tg-hw-card--gpu ${c().webgpu ? 'hw-capable' : ''}`}
              data-resource="gpu"
              title={RESOURCE_HINTS.gpu}
              aria-describedby={hintId('gpu')}
              style={cardStyle('gpu', c().webgpu)}
            >
              <div class="hw-card-top">
                <span
                  class="hw-label"
                  style={{ display: 'inline-flex', 'align-items': 'center', gap: '6px', color: RESOURCE_ACCENTS.gpu }}
                >
                  <CardIcon kind="gpu" />
                  <span>GPU</span>
                </span>
                <div style={{ display: 'inline-flex', gap: '4px', 'flex-wrap': 'wrap', 'justify-content': 'flex-end' }}>
                  <span class={`badge ${c().webgpu ? 'badge-success' : 'badge-muted'}`}>
                    {c().webgpu ? 'WebGPU' : 'Unavailable'}
                  </span>
                  <Show when={c().webgpu && c().shaderF16}>
                    <span class="badge badge-accent">FP16</span>
                  </Show>
                </div>
              </div>
              <div class="hw-primary" style={TABULAR_NUMS}>
                {c().webgpu
                  ? c().gpuRenderer || c().gpuVendor || 'WebGPU Adapter'
                  : 'No WebGPU'}
              </div>
              <div class="hw-detail" style={TABULAR_NUMS}>
                <span>Vendor: {c().gpuVendor || 'Unknown'}</span>
                <span>
                  shader-f16: {c().shaderF16 ? 'Supported' : 'Not available'}
                </span>
                <span>
                  Max buffer:{' '}
                  {c().maxBufferSize > 0 ? formatBytes(c().maxBufferSize) : 'N/A'}
                </span>
              </div>
              <RoutingHint id={hintId('gpu')} kind="gpu" />
            </article>

            {/* CPU & CORES */}
            <article
              class="hw-card tg-hw-card tg-hw-card--cpu hw-capable"
              data-resource="cpu"
              title={RESOURCE_HINTS.cpu}
              aria-describedby={hintId('cpu')}
              style={cardStyle('cpu', true)}
            >
              <div class="hw-card-top">
                <span
                  class="hw-label"
                  style={{ display: 'inline-flex', 'align-items': 'center', gap: '6px', color: RESOURCE_ACCENTS.cpu }}
                >
                  <CardIcon kind="cpu" />
                  <span>CPU &amp; CORES</span>
                </span>
                <span class={`badge ${c().wasmSimd ? 'badge-success' : 'badge-muted'}`}>
                  {c().wasmSimd ? 'WASM SIMD' : 'Scalar WASM'}
                </span>
              </div>
              <div class="hw-primary tabular-nums" style={TABULAR_NUMS}>
                {c().cores} Cores
              </div>
              <div class="hw-detail" style={TABULAR_NUMS}>
                <span>Platform: {c().platform || 'Unknown'}</span>
                <span>Wake Lock: {c().wakeLock ? 'Available' : 'Unsupported'}</span>
              </div>
              <RoutingHint id={hintId('cpu')} kind="cpu" />
            </article>

            {/* RAM */}
            <article
              class={`hw-card tg-hw-card tg-hw-card--ram ${c().memoryGb > 0 ? 'hw-capable' : ''}`}
              data-resource="ram"
              title={RESOURCE_HINTS.ram}
              aria-describedby={hintId('ram')}
              style={cardStyle('ram', c().memoryGb > 0)}
            >
              <div class="hw-card-top">
                <span
                  class="hw-label"
                  style={{ display: 'inline-flex', 'align-items': 'center', gap: '6px', color: RESOURCE_ACCENTS.ram }}
                >
                  <CardIcon kind="ram" />
                  <span>RAM</span>
                </span>
                <span class={`badge ${c().memoryGb > 0 ? 'badge-accent' : 'badge-muted'}`}>
                  {c().memoryGb > 0 ? 'Reported' : 'Browser Hidden'}
                </span>
              </div>
              <div class="hw-primary tabular-nums" style={TABULAR_NUMS}>
                {c().memoryGb > 0 ? `${c().memoryGb} GiB` : 'Hidden'}
              </div>
              <div class="hw-detail" style={TABULAR_NUMS}>
                <span>
                  {c().memoryGb > 0
                    ? 'Approximate navigator.deviceMemory hint'
                    : 'Browser omits navigator.deviceMemory for privacy'}
                </span>
              </div>
              <RoutingHint id={hintId('ram')} kind="ram" />
            </article>

            {/* DISK */}
            <article
              class={`hw-card tg-hw-card tg-hw-card--disk ${c().opfs ? 'hw-capable' : ''}`}
              data-resource="disk"
              title={RESOURCE_HINTS.disk}
              aria-describedby={hintId('disk')}
              style={cardStyle('disk', c().opfs)}
            >
              <div class="hw-card-top">
                <span
                  class="hw-label"
                  style={{ display: 'inline-flex', 'align-items': 'center', gap: '6px', color: RESOURCE_ACCENTS.disk }}
                >
                  <CardIcon kind="disk" />
                  <span>DISK</span>
                </span>
                <span class={`badge ${c().opfs ? 'badge-success' : 'badge-muted'}`}>
                  {c().opfs ? 'OPFS' : 'Unavailable'}
                </span>
              </div>
              <div class="hw-primary tabular-nums" style={TABULAR_NUMS}>
                {diskMetrics().free > 0
                  ? `${formatBytes(diskMetrics().free)} free`
                  : c().opfs
                    ? 'OPFS Enabled'
                    : 'Unavailable'}
              </div>
              <Show when={diskMetrics().hasQuota}>
                <div style={{ display: 'flex', 'flex-direction': 'column', gap: '4px' }}>
                  <div
                    class="progress-track tg-opfs-meter"
                    role="progressbar"
                    aria-label="OPFS free storage"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={diskMetrics().freePct}
                    style={{ height: '7px' }}
                  >
                    <div
                      class="progress-fill"
                      style={{
                        width: `${diskMetrics().freePct}%`,
                        background:
                          diskMetrics().freePct < 15
                            ? 'var(--danger)'
                            : `linear-gradient(90deg, ${RESOURCE_ACCENTS.disk}, #34d399)`
                      }}
                    />
                  </div>
                  <div
                    style={{
                      display: 'flex',
                      'justify-content': 'space-between',
                      'font-size': '0.74rem',
                      color: 'var(--text-dim)',
                      ...TABULAR_NUMS
                    }}
                  >
                    <span>{diskMetrics().freePct}% free</span>
                    <span>Used: {formatBytes(diskMetrics().used)}</span>
                  </div>
                </div>
              </Show>
              <div class="hw-detail tabular-nums" style={TABULAR_NUMS}>
                <span>
                  Quota: {diskMetrics().hasQuota ? formatBytes(diskMetrics().quota) : 'Unknown'}
                </span>
                <span>Origin Private File System asset cache</span>
              </div>
              <RoutingHint id={hintId('disk')} kind="disk" />
            </article>

            {/* NPU */}
            <article
              class={`hw-card tg-hw-card tg-hw-card--npu ${c().npu ? 'hw-capable' : ''}`}
              data-resource="npu"
              title={RESOURCE_HINTS.npu}
              aria-describedby={hintId('npu')}
              style={cardStyle('npu', Boolean(c().npu))}
            >
              <div class="hw-card-top">
                <span
                  class="hw-label"
                  style={{ display: 'inline-flex', 'align-items': 'center', gap: '6px', color: RESOURCE_ACCENTS.npu }}
                >
                  <CardIcon kind="npu" />
                  <span>NPU</span>
                </span>
                <span class={`badge ${c().npu ? 'badge-success' : 'badge-muted'}`}>
                  {c().npu ? 'WebNN' : 'Unavailable'}
                </span>
              </div>
              <div class="hw-primary" style={TABULAR_NUMS}>
                {c().npu ? c().npuBackend || 'WebNN NPU' : 'No NPU'}
              </div>
              <div class="hw-detail" style={TABULAR_NUMS}>
                <span>
                  {c().npu
                    ? 'Neural accelerator context detected'
                    : 'WebNN NPU not exposed in this browser'}
                </span>
              </div>
              <RoutingHint id={hintId('npu')} kind="npu" />
            </article>

            {/* FLOPS */}
            <article
              class={`hw-card tg-hw-card tg-hw-card--flops ${flopsMetrics().hasAny ? 'hw-capable' : ''}`}
              data-resource="flops"
              title={RESOURCE_HINTS.flops}
              aria-describedby={hintId('flops')}
              style={cardStyle('flops', flopsMetrics().hasAny)}
            >
              <div class="hw-card-top">
                <span
                  class="hw-label"
                  style={{ display: 'inline-flex', 'align-items': 'center', gap: '6px', color: RESOURCE_ACCENTS.flops }}
                >
                  <CardIcon kind="flops" />
                  <span>FLOPS</span>
                </span>
                <span class={`badge ${flopsMetrics().hasAny ? 'badge-accent' : 'badge-muted'}`}>
                  {flopsMetrics().hasAny ? 'Measured' : 'Pending'}
                </span>
              </div>
              <div class="hw-primary tabular-nums" style={TABULAR_NUMS}>
                CPU {formatGflops(c().cpuGflops)}
              </div>
              <div
                class="tg-flops-bars"
                style={{ display: 'flex', 'flex-direction': 'column', gap: '6px', 'margin-top': '2px' }}
              >
                <div style={{ display: 'flex', 'flex-direction': 'column', gap: '3px' }}>
                  <div
                    style={{
                      display: 'flex',
                      'justify-content': 'space-between',
                      'font-size': '0.76rem',
                      color: 'var(--text-muted)',
                      ...TABULAR_NUMS
                    }}
                  >
                    <span>CPU</span>
                    <span class="mono">{formatGflops(c().cpuGflops)}</span>
                  </div>
                  <div
                    class="progress-track"
                    role="progressbar"
                    aria-label="CPU benchmark throughput"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={Math.round(flopsMetrics().cpuPct)}
                    style={{ height: '6px' }}
                  >
                    <div
                      class="progress-fill"
                      style={{
                        width: `${flopsMetrics().cpuPct}%`,
                        background: RESOURCE_ACCENTS.cpu
                      }}
                    />
                  </div>
                </div>
                <div style={{ display: 'flex', 'flex-direction': 'column', gap: '3px' }}>
                  <div
                    style={{
                      display: 'flex',
                      'justify-content': 'space-between',
                      'font-size': '0.76rem',
                      color: 'var(--text-muted)',
                      ...TABULAR_NUMS
                    }}
                  >
                    <span>GPU</span>
                    <span class="mono">{formatGflops(c().gpuGflops)}</span>
                  </div>
                  <div
                    class="progress-track"
                    role="progressbar"
                    aria-label="GPU benchmark throughput"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={Math.round(flopsMetrics().gpuPct)}
                    style={{ height: '6px' }}
                  >
                    <div
                      class="progress-fill"
                      style={{
                        width: `${flopsMetrics().gpuPct}%`,
                        background: `linear-gradient(90deg, ${RESOURCE_ACCENTS.gpu}, ${RESOURCE_ACCENTS.flops})`
                      }}
                    />
                  </div>
                </div>
              </div>
              <div class="hw-detail" style={TABULAR_NUMS}>
                <span>Startup micro-benchmark throughput</span>
              </div>
              <RoutingHint id={hintId('flops')} kind="flops" />
            </article>
          </div>
        )}
      </Show>
    </section>
  );
}
