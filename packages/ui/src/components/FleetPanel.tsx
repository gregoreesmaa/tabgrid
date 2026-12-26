import { For, Show, createMemo, createSignal } from 'solid-js';
import type { WorkerRecord } from '@tabgrid/protocol';
import { formatBytes, formatGflops, formatRelativeTime } from '../utils/format';
import { FleetRadar } from './FleetRadar';

export interface FleetPanelProps {
  workers: WorkerRecord[];
  localWorkerId: string | null;
  connected: boolean;
}

function workerBadgeClass(status: WorkerRecord['status']): string {
  switch (status) {
    case 'online':
      return 'badge-success';
    case 'busy':
      return 'badge-accent';
    case 'offline':
    default:
      return 'badge-muted';
  }
}

export function FleetPanel(props: FleetPanelProps) {
  const [selectedId, setSelectedId] = createSignal<string | null>(null);

  const effectiveSelectedId = createMemo(() => {
    const id = selectedId();
    if (!id) {
      return null;
    }
    return props.workers.some((worker) => worker.id === id) ? id : null;
  });

  const selectedWorker = createMemo(() => {
    const id = effectiveSelectedId();
    if (!id) {
      return null;
    }
    return props.workers.find((worker) => worker.id === id) ?? null;
  });

  const summary = createMemo(() => {
    let online = 0;
    let busy = 0;
    let offline = 0;
    let totalCores = 0;
    let gpuNodes = 0;
    let npuNodes = 0;
    let totalDiskBytes = 0;

    for (const worker of props.workers) {
      if (worker.status === 'online') {
        online += 1;
      } else if (worker.status === 'busy') {
        busy += 1;
      } else {
        offline += 1;
      }
      if (worker.status !== 'offline') {
        totalCores += worker.capabilities.cores;
        if (worker.capabilities.webgpu) {
          gpuNodes += 1;
        }
        if (worker.capabilities.npu) {
          npuNodes += 1;
        }
        if (
          typeof worker.capabilities.diskAvailableBytes === 'number' &&
          worker.capabilities.diskAvailableBytes > 0
        ) {
          totalDiskBytes += worker.capabilities.diskAvailableBytes;
        }
      }
    }

    return { online, busy, offline, totalCores, gpuNodes, npuNodes, totalDiskBytes };
  });

  return (
    <section class="panel" aria-label="Connected Fleet">
      <div class="panel-header">
        <div>
          <h2 class="panel-title">Connected Fleet</h2>
          <p class="panel-subtitle">
            Live hardware inventory of every device connected to the coordinator.
          </p>
        </div>
        <span class={`badge ${props.connected ? 'badge-success' : 'badge-warning'}`}>
          <span class="status-dot" />
          {props.connected ? 'SSE Live' : 'Reconnecting'}
        </span>
      </div>

      <div class="stats-row fleet-summary" style={{ 'margin-top': 0, 'margin-bottom': '16px' }}>
        <div class="stat-box">
          <div class="stat-label">Online</div>
          <div class="stat-value" style={{ color: 'var(--success)' }}>
            {summary().online}
          </div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Busy</div>
          <div class="stat-value" style={{ color: 'var(--accent)' }}>
            {summary().busy}
          </div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Total Cores</div>
          <div class="stat-value">{summary().totalCores}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">WebGPU Nodes</div>
          <div class="stat-value">{summary().gpuNodes}</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">Total Disk</div>
          <div class="stat-value">
            {summary().totalDiskBytes > 0 ? formatBytes(summary().totalDiskBytes) : '0 B'}
          </div>
        </div>
        <Show when={summary().npuNodes > 0}>
          <div class="stat-box">
            <div class="stat-label">NPU Nodes</div>
            <div class="stat-value">{summary().npuNodes}</div>
          </div>
        </Show>
      </div>

      <FleetRadar
        workers={props.workers}
        localWorkerId={props.localWorkerId}
        selectedWorkerId={effectiveSelectedId()}
        onSelectWorker={setSelectedId}
      />

      <Show
        when={props.workers.length > 0}
        fallback={
          <div class="empty-state">
            No devices are currently registered with the coordinator. Click{' '}
            <strong>Subscribe to Tasks</strong> on the first tab to join the fleet.
          </div>
        }
      >
        <Show when={selectedWorker()}>
          {(worker) => (
            <div
              class="fleet-selection-bar"
              style={{
                display: 'flex',
                'flex-wrap': 'wrap',
                'align-items': 'center',
                'justify-content': 'space-between',
                gap: '8px',
                'margin-bottom': '10px',
                padding: '6px 10px',
                'border-radius': 'var(--radius-sm, 9px)',
                background: 'var(--accent-primary-soft, rgba(56, 189, 248, 0.12))',
                border: '1px solid var(--accent-primary-border, rgba(56, 189, 248, 0.3))',
                'font-size': 'var(--text-xs, 0.75rem)'
              }}
            >
              <span>
                Focused row: <strong>{worker().name || worker().id}</strong>
              </span>
              <button
                type="button"
                class="badge badge-accent"
                style={{ cursor: 'pointer' }}
                onClick={() => setSelectedId(null)}
              >
                Clear selection
              </button>
            </div>
          )}
        </Show>

        <div class="table-wrap">
          <table class="data-table fleet-table">
            <thead>
              <tr>
                <th>Device</th>
                <th>Status</th>
                <th>GPU</th>
                <th>CPU &amp; Cores</th>
                <th>RAM</th>
                <th>Disk (OPFS)</th>
                <th>NPU</th>
                <th>FLOPS</th>
                <th>Tasks</th>
                <th>Tags</th>
                <th>Seen</th>
              </tr>
            </thead>
            <tbody>
              <For each={props.workers}>
                {(worker) => {
                  const caps = () => worker.capabilities;
                  const isLocal = () =>
                    props.localWorkerId !== null && worker.id === props.localWorkerId;
                  const isSelected = () => effectiveSelectedId() === worker.id;
                  const rowClasses = () => {
                    const classes: string[] = [];
                    if (isLocal()) classes.push('local-row');
                    if (isSelected()) classes.push('selected-row');
                    return classes.join(' ');
                  };
                  return (
                    <tr
                      class={rowClasses()}
                      data-worker-id={worker.id}
                      data-selected={isSelected() ? 'true' : undefined}
                      style={{
                        cursor: 'pointer',
                        ...(isSelected()
                          ? {
                              background:
                                'var(--accent-primary-soft, rgba(56, 189, 248, 0.14))',
                              outline:
                                '1px solid var(--accent-primary-border, rgba(56, 189, 248, 0.45))',
                              'outline-offset': '-1px'
                            }
                          : {})
                      }}
                      onClick={() =>
                        setSelectedId(isSelected() ? null : worker.id)
                      }
                    >
                      <td data-label="Device">
                        <div style={{ 'font-weight': 700 }}>
                          {worker.name || worker.id}
                        </div>
                        <div class="job-meta">
                          <span class="mono">{worker.id.slice(0, 12)}</span>
                          <Show when={isLocal()}>
                            <span class="badge badge-accent">This device</span>
                          </Show>
                        </div>
                      </td>
                      <td data-label="Status">
                        <span class={`badge ${workerBadgeClass(worker.status)}`}>
                          <span class="status-dot" />
                          {worker.status}
                        </span>
                      </td>
                      <td data-label="GPU">
                        <Show
                          when={caps().webgpu}
                          fallback={<span class="badge badge-muted">None</span>}
                        >
                          <div style={{ 'font-weight': 600 }}>
                            {caps().gpuRenderer || caps().gpuVendor || 'WebGPU'}
                          </div>
                          <div class="job-meta" style={{ 'margin-top': '3px', gap: '4px' }}>
                            <span class="badge badge-accent">
                              {caps().gpuVendor || 'WebGPU'}
                            </span>
                            <Show when={caps().shaderF16}>
                              <span class="badge badge-success">FP16</span>
                            </Show>
                          </div>
                        </Show>
                      </td>
                      <td data-label="CPU & Cores">
                        <div class="mono" style={{ 'font-weight': 600 }}>
                          {caps().cores} cores
                        </div>
                        <div class="job-meta" style={{ 'margin-top': '3px', gap: '4px' }}>
                          <span class="badge badge-muted">{caps().platform}</span>
                          <Show when={caps().wasmSimd}>
                            <span class="badge badge-accent">SIMD</span>
                          </Show>
                        </div>
                      </td>
                      <td data-label="RAM" class="mono">
                        <Show
                          when={caps().memoryGb > 0}
                          fallback={<span class="badge badge-muted">Hidden</span>}
                        >
                          <span class="badge badge-muted">{caps().memoryGb} GiB</span>
                        </Show>
                      </td>
                      <td data-label="Disk (OPFS)">
                        <Show
                          when={caps().opfs}
                          fallback={<span class="badge badge-muted">No OPFS</span>}
                        >
                          <div class="mono">
                            {caps().diskAvailableBytes
                              ? `${formatBytes(caps().diskAvailableBytes)} free`
                              : 'Ready'}
                          </div>
                          <Show when={caps().diskQuotaBytes}>
                            <div class="job-meta">
                              Quota {formatBytes(caps().diskQuotaBytes)}
                            </div>
                          </Show>
                        </Show>
                      </td>
                      <td data-label="NPU">
                        <Show
                          when={caps().npu}
                          fallback={<span class="badge badge-muted">None</span>}
                        >
                          <span class="badge badge-success">
                            {caps().npuBackend || 'WebNN'}
                          </span>
                        </Show>
                      </td>
                      <td data-label="FLOPS" class="mono">
                        <div style={{ display: 'flex', 'flex-direction': 'column', gap: '3px' }}>
                          <span class="badge badge-muted">
                            CPU: {formatGflops(caps().cpuGflops)}
                          </span>
                          <span
                            class={`badge ${caps().gpuGflops ? 'badge-accent' : 'badge-muted'}`}
                          >
                            GPU: {formatGflops(caps().gpuGflops)}
                          </span>
                        </div>
                      </td>
                      <td data-label="Tasks" class="mono">
                        <div>{worker.completedTasks} ok</div>
                        <Show when={worker.failedTasks > 0}>
                          <div style={{ color: 'var(--danger)' }}>
                            {worker.failedTasks} fail
                          </div>
                        </Show>
                      </td>
                      <td data-label="Tags">
                        <div class="tag-list">
                          <Show
                            when={caps().tags.length > 0}
                            fallback={<span class="job-meta">-</span>}
                          >
                            <For each={caps().tags}>
                              {(tag) => <span class="badge badge-muted">{tag}</span>}
                            </For>
                          </Show>
                        </div>
                      </td>
                      <td data-label="Seen" class="mono" style={{ 'white-space': 'nowrap' }}>
                        {formatRelativeTime(worker.lastHeartbeatAt)}
                      </td>
                    </tr>
                  );
                }}
              </For>
            </tbody>
          </table>
        </div>
      </Show>
    </section>
  );
}
