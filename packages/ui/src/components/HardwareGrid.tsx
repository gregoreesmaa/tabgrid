import { For, Show, createSignal, createUniqueId, onCleanup } from 'solid-js';
import type { DeviceCapabilities } from '@tabgrid/protocol';
import {
  formatBytes,
  formatGflops,
  formatGpuLabel,
  getNativeGpuBackend,
  hasAnyGpu,
  hasNativeGpu
} from '../utils/format';
import {
  detectBrowserFamily,
  getResourceEnableGuidance,
  type EnableGuidance,
  type ResourceId
} from '../utils/enable_guidance';

export interface HardwareGridProps {
  capabilities: DeviceCapabilities | null;
  probing?: boolean;
  benchmarking?: boolean;
  httpsUrl?: string | null;
  onRebenchmark?: () => void;
}

const RESOURCE_HINTS: Record<ResourceId, string> = {
  gpu: 'Routes WebGPU & shader-f16 tasks',
  cpu: 'Parallel WASM SIMD & JS worker lanes',
  ram: 'Enforces minMemoryGb task requirements',
  disk: 'Caches large model/WASM assets in OPFS',
  npu: 'Enables WebNN neural accelerator routing',
  flops: 'Ranks nodes for minCpuGflops / minGpuGflops'
};

const PILL_BASE =
  'inline-flex items-center rounded-md border px-1.5 py-0.5 text-[11px] font-medium leading-none whitespace-nowrap';
const PILL_OK = `${PILL_BASE} border-ok/20 bg-ok/8 text-ok`;
const PILL_ACCENT = `${PILL_BASE} border-border bg-elevated text-muted`;
const PILL_MUTED = `${PILL_BASE} border-border bg-subtle/60 text-dim`;

function RoutingHint(props: { id: string; kind: ResourceId }) {
  const text = () => RESOURCE_HINTS[props.kind];
  return (
    <span
      id={props.id}
      class="tg-hw-tooltip mt-auto inline-flex items-center gap-1.5 pt-1 text-[11px] leading-tight text-dim"
      title={text()}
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
        class="shrink-0 opacity-75"
      >
        <circle cx="8" cy="8" r="6" />
        <path d="M8 7.2v3.6M8 4.8h.01" />
      </svg>
      <span class="truncate">{text()}</span>
    </span>
  );
}

function CardIcon(props: { kind: ResourceId; capable: boolean }) {
  return (
    <svg
      width="13"
      height="13"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      stroke-width="1.5"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
      class={`shrink-0 ${props.capable ? 'text-muted' : 'text-dim/70'}`}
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
      width="13"
      height="13"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      stroke-width="1.8"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
      class={props.spinning ? 'shrink-0 animate-spin' : 'shrink-0'}
    >
      <path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9L13.5 5.5" />
      <path d="M13.5 2v3.5H10" />
    </svg>
  );
}

function isSafeHttpUrl(raw?: string): boolean {
  if (!raw) {
    return false;
  }
  try {
    const parsed = new URL(raw);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:';
  } catch {
    return false;
  }
}

const GUIDE_COLLAPSE_MS = 440;

function EnableGuide(props: { guide: EnableGuidance | null }) {
  const [mountedOpen, setMountedOpen] = createSignal(false);
  const [expanded, setExpanded] = createSignal(false);
  const contentId = `${createUniqueId()}-guide-content`;
  let rafId1: number | null = null;
  let rafId2: number | null = null;
  let closeTimer: ReturnType<typeof setTimeout> | null = null;

  function clearTimers() {
    if (rafId1 !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(rafId1);
      rafId1 = null;
    }
    if (rafId2 !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(rafId2);
      rafId2 = null;
    }
    if (closeTimer !== null) {
      clearTimeout(closeTimer);
      closeTimer = null;
    }
  }

  function prefersReducedMotion(): boolean {
    return (
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches
    );
  }

  function handleSummaryClick(event: MouseEvent) {
    event.preventDefault();
    clearTimers();
    if (!expanded()) {
      setMountedOpen(true);
      if (prefersReducedMotion() || typeof requestAnimationFrame !== 'function') {
        setExpanded(true);
      } else {
        rafId1 = requestAnimationFrame(() => {
          rafId1 = null;
          rafId2 = requestAnimationFrame(() => {
            rafId2 = null;
            setExpanded(true);
          });
        });
      }
    } else {
      setExpanded(false);
      if (prefersReducedMotion()) {
        setMountedOpen(false);
      } else {
        closeTimer = setTimeout(() => {
          closeTimer = null;
          setMountedOpen(false);
        }, GUIDE_COLLAPSE_MS);
      }
    }
  }

  function handleToggle(event: Event) {
    const el = event.currentTarget as HTMLDetailsElement;
    if (el.open !== mountedOpen()) {
      clearTimers();
      setMountedOpen(el.open);
      setExpanded(el.open);
    }
  }

  onCleanup(clearTimers);

  return (
    <Show when={props.guide}>
      {(g) => (
        <details
          class="group tg-enable-guide mt-1 rounded-md border border-border bg-subtle/40 px-2.5 py-1.5 text-[11px] leading-relaxed text-muted transition-colors duration-200 open:border-border-strong"
          open={mountedOpen()}
          onToggle={handleToggle}
        >
          <summary
            class="flex cursor-pointer list-none select-none items-center gap-1.5 font-medium text-ink/85 hover:text-ink transition-colors [&::-webkit-details-marker]:hidden"
            aria-expanded={expanded()}
            aria-controls={contentId}
            onClick={handleSummaryClick}
          >
            <svg
              class={`h-3 w-3 shrink-0 text-dim transition-transform duration-200 ease-out ${
                expanded() ? 'rotate-90' : 'group-open:rotate-90'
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
            <span>How to enable</span>
          </summary>
          <div
            id={contentId}
            class="tg-collapse"
            data-open={expanded() ? 'true' : 'false'}
            aria-hidden={!expanded()}
            {...({ 'attr:inert': !expanded() ? '' : undefined } as Record<string, string | undefined>)}
          >
            <div class="tg-collapse-inner">
              <p class="mt-1.5 mb-1 text-ink">{g().summary}</p>
              <ul class="m-0 flex flex-col gap-0.5 pl-4 list-disc">
                <For each={g().steps}>{(step) => <li>{step}</li>}</For>
              </ul>
              <Show when={isSafeHttpUrl(g().actionUrl) ? g().actionUrl : undefined}>
                {(url) => (
                  <a
                    href={url()}
                    class="inline-flex items-center gap-1.5 mt-2 max-w-full break-all rounded-md border border-border bg-elevated px-2.5 py-1 text-xs font-medium text-ink hover:border-border-strong transition-colors"
                  >
                    {g().actionLabel ?? `Open ${url()}`} →
                  </a>
                )}
              </Show>
            </div>
          </div>
        </details>
      )}
    </Show>
  );
}

function computeBarPercent(value: number, maxValue: number): number {
  if (!Number.isFinite(value) || value <= 0 || !Number.isFinite(maxValue) || maxValue <= 0) {
    return 0;
  }
  return Math.min(100, Math.max(4, (value / maxValue) * 100));
}

function cardClass(kind: ResourceId, capable: boolean): string {
  return `tg-hw-card tg-hw-card--${kind} flex min-w-0 flex-col gap-2 rounded-lg border border-border ${
    capable ? 'bg-elevated/45' : 'bg-subtle/35'
  } p-3.5 transition-colors hover:border-border-strong${capable ? ' hw-capable' : ''}`;
}

export function HardwareGrid(props: HardwareGridProps) {
  const idPrefix = createUniqueId();
  const hintId = (kind: ResourceId) => `${idPrefix}-hw-tip-${kind}`;
  const caps = () => props.capabilities;

  const isWorking = () => Boolean(props.probing || props.benchmarking);

  const diskMetrics = () => {
    const c = caps();
    if (!c) {
      return { free: 0, quota: 0, used: 0, freePct: 0, hasQuota: false };
    }
    const rawQuota = c.diskQuotaBytes;
    const rawFree = c.diskAvailableBytes;
    const quota =
      typeof rawQuota === 'number' && Number.isFinite(rawQuota) ? Math.max(0, rawQuota) : 0;
    const free =
      typeof rawFree === 'number' && Number.isFinite(rawFree) ? Math.max(0, rawFree) : 0;
    const hasQuota = quota > 0;
    const clampedFree = hasQuota ? Math.min(free, quota) : free;
    const used = hasQuota ? Math.max(0, quota - clampedFree) : 0;
    const freePct = hasQuota ? Math.round((clampedFree / quota) * 100) : 0;
    return { free: clampedFree, quota, used, freePct, hasQuota };
  };

  const flopsMetrics = () => {
    const c = caps();
    const cpu =
      typeof c?.cpuGflops === 'number' && Number.isFinite(c.cpuGflops)
        ? Math.max(0, c.cpuGflops)
        : 0;
    const gpu =
      typeof c?.gpuGflops === 'number' && Number.isFinite(c.gpuGflops)
        ? Math.max(0, c.gpuGflops)
        : 0;
    const peak = Math.max(cpu, gpu, 0);
    return {
      cpu,
      gpu,
      hasAny: cpu > 0 || gpu > 0,
      cpuPct: computeBarPercent(cpu, peak),
      gpuPct: computeBarPercent(gpu, peak)
    };
  };

  const guideFor = (
    resource: ResourceId,
    capabilities: DeviceCapabilities
  ): EnableGuidance | null => {
    const isSecureContext =
      typeof window !== 'undefined' && typeof window.isSecureContext === 'boolean'
        ? window.isSecureContext
        : true;
    const origin =
      typeof window !== 'undefined' && window.location ? window.location.origin : undefined;
    return getResourceEnableGuidance({
      resource,
      capabilities,
      browser: detectBrowserFamily(),
      isSecureContext,
      origin,
      ...(props.httpsUrl !== undefined ? { httpsUrl: props.httpsUrl } : {})
    });
  };

  return (
    <section
      class="tg-hw-panel rounded-xl border border-border bg-surface p-4 sm:p-5"
      aria-label="Device Hardware Resources"
    >
      <div class="mb-3.5 flex flex-wrap items-center justify-between gap-3">
        <div class="min-w-0">
          <h2 class="text-sm font-semibold tracking-tight text-ink">Device Hardware Resources</h2>
          <p class="mt-0.5 text-xs text-muted">
            Automatically probed capabilities exposed to the TabGrid scheduler.
          </p>
        </div>
        <div class="flex items-center gap-2">
          <Show when={props.probing}>
            <span class={PILL_ACCENT}>Probing hardware...</span>
          </Show>
          <Show when={props.onRebenchmark}>
            <button
              type="button"
              class="tg-rebenchmark-btn inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-border bg-elevated px-2.5 py-1.5 text-xs font-medium text-ink transition-colors hover:border-border-strong hover:bg-subtle disabled:cursor-not-allowed disabled:opacity-50"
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
          <div class="rounded-lg border border-dashed border-border bg-subtle/30 px-4 py-6 text-center text-xs text-muted">
            {props.probing
              ? 'Detecting GPU, CPU cores, RAM, disk quota, NPU, and FLOPS...'
              : 'Hardware capabilities have not been probed yet.'}
          </div>
        }
      >
        {(c) => (
          <div class="tg-hw-grid grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            {/* GPU */}
            <article
              class={cardClass('gpu', hasAnyGpu(c()))}
              data-resource="gpu"
              title={RESOURCE_HINTS.gpu}
              aria-describedby={hintId('gpu')}
            >
              <div class="flex items-center justify-between gap-2">
                <span class="inline-flex items-center gap-1.5 text-xs font-medium text-muted">
                  <CardIcon kind="gpu" capable={hasAnyGpu(c())} />
                  <span>GPU</span>
                </span>
                <div class="flex flex-wrap items-center justify-end gap-1">
                  <span class={hasAnyGpu(c()) ? PILL_OK : PILL_MUTED}>
                    {c().webgpu
                      ? 'WebGPU'
                      : hasNativeGpu(c())
                        ? (getNativeGpuBackend(c()) ?? 'Native GPU')
                        : 'Unavailable'}
                  </span>
                  <Show when={c().webgpu && c().shaderF16}>
                    <span class={PILL_ACCENT}>FP16</span>
                  </Show>
                </div>
              </div>
              <div
                class="truncate text-[15px] font-semibold tracking-tight text-ink tabular-nums leading-snug"
                title={
                  c().webgpu
                    ? c().gpuRenderer || c().gpuVendor || 'WebGPU Adapter'
                    : hasNativeGpu(c())
                      ? formatGpuLabel(c())
                      : 'No WebGPU'
                }
              >
                {c().webgpu
                  ? c().gpuRenderer || c().gpuVendor || 'WebGPU Adapter'
                  : hasNativeGpu(c())
                    ? formatGpuLabel(c())
                    : 'No WebGPU'}
              </div>
              <div class="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[11px] leading-relaxed text-dim tabular-nums">
                <span>Vendor: {c().gpuVendor || 'Unknown'}</span>
                <span>shader-f16: {c().shaderF16 ? 'Supported' : 'Not available'}</span>
                <span>
                  Max buffer: {c().maxBufferSize > 0 ? formatBytes(c().maxBufferSize) : 'N/A'}
                </span>
              </div>
              <EnableGuide guide={guideFor('gpu', c())} />
              <RoutingHint id={hintId('gpu')} kind="gpu" />
            </article>

            {/* CPU & CORES */}
            <article
              class={cardClass('cpu', true)}
              data-resource="cpu"
              title={RESOURCE_HINTS.cpu}
              aria-describedby={hintId('cpu')}
            >
              <div class="flex items-center justify-between gap-2">
                <span class="inline-flex items-center gap-1.5 text-xs font-medium text-muted">
                  <CardIcon kind="cpu" capable={true} />
                  <span>CPU &amp; CORES</span>
                </span>
                <span class={c().wasmSimd ? PILL_OK : PILL_MUTED}>
                  {c().wasmSimd ? 'WASM SIMD' : 'Scalar WASM'}
                </span>
              </div>
              <div class="truncate text-[15px] font-semibold tracking-tight text-ink tabular-nums leading-snug">
                {c().cores} Cores
              </div>
              <div class="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[11px] leading-relaxed text-dim tabular-nums">
                <span>Platform: {c().platform || 'Unknown'}</span>
                <span>Wake Lock: {c().wakeLock ? 'Available' : 'Unsupported'}</span>
              </div>
              <EnableGuide guide={guideFor('cpu', c())} />
              <RoutingHint id={hintId('cpu')} kind="cpu" />
            </article>

            {/* RAM */}
            <article
              class={cardClass('ram', c().memoryGb > 0)}
              data-resource="ram"
              title={RESOURCE_HINTS.ram}
              aria-describedby={hintId('ram')}
            >
              <div class="flex items-center justify-between gap-2">
                <span class="inline-flex items-center gap-1.5 text-xs font-medium text-muted">
                  <CardIcon kind="ram" capable={c().memoryGb > 0} />
                  <span>RAM</span>
                </span>
                <span class={c().memoryGb > 0 ? PILL_ACCENT : PILL_MUTED}>
                  {c().memoryGb > 0 ? 'Reported' : 'Browser Hidden'}
                </span>
              </div>
              <div class="truncate text-[15px] font-semibold tracking-tight text-ink tabular-nums leading-snug">
                {c().memoryGb > 0 ? `${c().memoryGb} GiB` : 'Hidden'}
              </div>
              <div class="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[11px] leading-relaxed text-dim tabular-nums">
                <span>
                  {c().memoryGb > 0
                    ? 'Approximate navigator.deviceMemory hint'
                    : 'Browser omits navigator.deviceMemory for privacy'}
                </span>
              </div>
              <EnableGuide guide={guideFor('ram', c())} />
              <RoutingHint id={hintId('ram')} kind="ram" />
            </article>

            {/* DISK */}
            <article
              class={cardClass('disk', c().opfs)}
              data-resource="disk"
              title={RESOURCE_HINTS.disk}
              aria-describedby={hintId('disk')}
            >
              <div class="flex items-center justify-between gap-2">
                <span class="inline-flex items-center gap-1.5 text-xs font-medium text-muted">
                  <CardIcon kind="disk" capable={c().opfs} />
                  <span>DISK</span>
                </span>
                <span class={c().opfs ? PILL_OK : PILL_MUTED}>
                  {c().opfs ? 'OPFS' : 'Unavailable'}
                </span>
              </div>
              <div class="truncate text-[15px] font-semibold tracking-tight text-ink tabular-nums leading-snug">
                {diskMetrics().free > 0
                  ? `${formatBytes(diskMetrics().free)} free`
                  : c().opfs
                    ? 'OPFS Enabled'
                    : 'Unavailable'}
              </div>
              <Show when={diskMetrics().hasQuota}>
                <div class="flex flex-col gap-1">
                  <div
                    class="tg-opfs-meter h-1 w-full overflow-hidden rounded-full bg-subtle"
                    role="progressbar"
                    aria-label="OPFS free storage"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={diskMetrics().freePct}
                  >
                    <div
                      class={`tg-bar-smooth h-full rounded-full transition-all duration-300 ease-out ${
                        diskMetrics().freePct < 15 ? 'bg-err/85' : 'bg-ok/80'
                      }`}
                      style={{ width: `${diskMetrics().freePct}%` }}
                    />
                  </div>
                  <div class="flex justify-between text-[11px] text-dim tabular-nums">
                    <span>{diskMetrics().freePct}% free</span>
                    <span>Used: {formatBytes(diskMetrics().used)}</span>
                  </div>
                </div>
              </Show>
              <div class="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[11px] leading-relaxed text-dim tabular-nums">
                <span>
                  Quota: {diskMetrics().hasQuota ? formatBytes(diskMetrics().quota) : 'Unknown'}
                </span>
                <span>Origin Private File System</span>
              </div>
              <EnableGuide guide={guideFor('disk', c())} />
              <RoutingHint id={hintId('disk')} kind="disk" />
            </article>

            {/* NPU */}
            <article
              class={cardClass('npu', Boolean(c().npu))}
              data-resource="npu"
              title={RESOURCE_HINTS.npu}
              aria-describedby={hintId('npu')}
            >
              <div class="flex items-center justify-between gap-2">
                <span class="inline-flex items-center gap-1.5 text-xs font-medium text-muted">
                  <CardIcon kind="npu" capable={Boolean(c().npu)} />
                  <span>NPU</span>
                </span>
                <span class={c().npu ? PILL_OK : PILL_MUTED}>
                  {c().npu ? 'WebNN' : 'Unavailable'}
                </span>
              </div>
              <div
                class="truncate text-[15px] font-semibold tracking-tight text-ink tabular-nums leading-snug"
                title={c().npu ? c().npuBackend || 'WebNN NPU' : 'No NPU'}
              >
                {c().npu ? c().npuBackend || 'WebNN NPU' : 'No NPU'}
              </div>
              <div class="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[11px] leading-relaxed text-dim tabular-nums">
                <span>
                  {c().npu
                    ? 'Neural accelerator context detected'
                    : 'WebNN NPU not exposed in this browser'}
                </span>
              </div>
              <EnableGuide guide={guideFor('npu', c())} />
              <RoutingHint id={hintId('npu')} kind="npu" />
            </article>

            {/* FLOPS */}
            <article
              class={cardClass('flops', flopsMetrics().hasAny)}
              data-resource="flops"
              title={RESOURCE_HINTS.flops}
              aria-describedby={hintId('flops')}
            >
              <div class="flex items-center justify-between gap-2">
                <span class="inline-flex items-center gap-1.5 text-xs font-medium text-muted">
                  <CardIcon kind="flops" capable={flopsMetrics().hasAny} />
                  <span>FLOPS</span>
                </span>
                <span class={flopsMetrics().hasAny ? PILL_ACCENT : PILL_MUTED}>
                  {flopsMetrics().hasAny ? 'Measured' : 'Pending'}
                </span>
              </div>
              <div class="truncate text-[15px] font-semibold tracking-tight text-ink tabular-nums leading-snug">
                CPU {formatGflops(c().cpuGflops)}
              </div>
              <div class="tg-flops-bars flex flex-col gap-1.5">
                <div class="flex flex-col gap-1">
                  <div class="flex justify-between text-[11px] text-dim tabular-nums">
                    <span>CPU</span>
                    <span class="font-mono text-ink/90">{formatGflops(c().cpuGflops)}</span>
                  </div>
                  <div
                    class="h-1 w-full overflow-hidden rounded-full bg-subtle"
                    role="progressbar"
                    aria-label="CPU benchmark throughput"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={Math.round(flopsMetrics().cpuPct)}
                  >
                    <div
                      class="tg-bar-smooth h-full rounded-full bg-muted/75 transition-all duration-300 ease-out"
                      style={{ width: `${flopsMetrics().cpuPct}%` }}
                    />
                  </div>
                </div>
                <div class="flex flex-col gap-1">
                  <div class="flex justify-between text-[11px] text-dim tabular-nums">
                    <span>GPU</span>
                    <span class="font-mono text-ink/90">{formatGflops(c().gpuGflops)}</span>
                  </div>
                  <div
                    class="h-1 w-full overflow-hidden rounded-full bg-subtle"
                    role="progressbar"
                    aria-label="GPU benchmark throughput"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={Math.round(flopsMetrics().gpuPct)}
                  >
                    <div
                      class="tg-bar-smooth h-full rounded-full bg-accent/80 transition-all duration-300 ease-out"
                      style={{ width: `${flopsMetrics().gpuPct}%` }}
                    />
                  </div>
                </div>
              </div>
              <EnableGuide guide={guideFor('flops', c())} />
              <RoutingHint id={hintId('flops')} kind="flops" />
            </article>
          </div>
        )}
      </Show>
    </section>
  );
}
