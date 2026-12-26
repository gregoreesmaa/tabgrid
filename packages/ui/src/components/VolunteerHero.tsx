import { For, Show, createEffect, createMemo, createSignal } from 'solid-js';
import type { DeviceCapabilities, TaskRecord } from '@tabgrid/protocol';
import { formatBytes, formatDuration, formatPercent, parseTagsInput } from '../utils/format';
import { ThroughputSparkline, type ThroughputSample } from './ThroughputSparkline';

export type { ThroughputSample };

export type NodeLifecycleState =
  | 'idle'
  | 'subscribing'
  | 'online'
  | 'busy'
  | 'paused'
  | 'draining'
  | 'error';

export interface ActiveTaskView {
  task: TaskRecord;
  progress: number;
  message?: string;
  startedAt: number;
}

export interface VolunteerHeroProps {
  status: NodeLifecycleState;
  workerId: string | null;
  deviceName: string;
  concurrency: number;
  wakeLockEnabled: boolean;
  wakeLockSupported: boolean;
  wakeLockActive: boolean;
  tagsInput: string;
  coordinatorUrl: string;
  activeTasks: ActiveTaskView[];
  completedCount: number;
  failedCount: number;
  avgDurationMs: number | null;
  errorMessage: string | null;
  capabilities?: DeviceCapabilities | null;
  throughputSamples?: ThroughputSample[];
  defaultSettingsOpen?: boolean;
  onDeviceNameChange: (name: string) => void;
  onConcurrencyChange: (value: number) => void;
  onWakeLockToggle: (enabled: boolean) => void;
  onTagsInputChange: (raw: string) => void;
  onCoordinatorUrlApply: (url: string) => void;
  onSubscribe: () => void;
  onPause: () => void;
  onResume: () => void;
  onDrain: () => void;
  onStop: () => void;
}

const CONCURRENCY_OPTIONS = [1, 2, 4, 6, 8] as const;
const MAX_LOCAL_SAMPLES = 24;
const TABULAR_NUMS = { 'font-variant-numeric': 'tabular-nums' } as const;

function statusBadgeClass(status: NodeLifecycleState): string {
  switch (status) {
    case 'online':
    case 'busy':
      return 'badge-success';
    case 'subscribing':
      return 'badge-accent';
    case 'paused':
    case 'draining':
      return 'badge-warning';
    case 'error':
      return 'badge-danger';
    default:
      return 'badge-muted';
  }
}

function statusLabel(status: NodeLifecycleState): string {
  switch (status) {
    case 'idle':
      return 'Ready';
    case 'subscribing':
      return 'Subscribing...';
    case 'online':
    case 'busy':
      return 'Active · Receiving Tasks';
    case 'paused':
      return 'Paused';
    case 'draining':
      return 'Draining Current Task';
    case 'error':
      return 'Connection Error';
  }
}

function formatPlatformLabel(platform: string): string {
  const lower = platform.trim().toLowerCase();
  switch (lower) {
    case 'macos':
    case 'mac':
      return 'macOS';
    case 'ios':
      return 'iOS';
    case 'ipados':
      return 'iPadOS';
    case 'windows':
    case 'win32':
      return 'Windows';
    case 'linux':
      return 'Linux';
    case 'android':
      return 'Android';
    case 'chromeos':
      return 'ChromeOS';
    default:
      return platform ? platform.charAt(0).toUpperCase() + platform.slice(1) : 'Browser';
  }
}

function formatDeviceSummary(caps?: DeviceCapabilities | null): string | null {
  if (!caps) {
    return null;
  }
  const parts: string[] = [];
  if (caps.platform) {
    parts.push(formatPlatformLabel(caps.platform));
  }
  if (caps.webgpu) {
    parts.push(caps.shaderF16 ? 'WebGPU FP16' : 'WebGPU');
  } else {
    parts.push('CPU Mode');
  }
  if (caps.cores > 0) {
    parts.push(`${caps.cores} ${caps.cores === 1 ? 'core' : 'cores'}`);
  }
  if (caps.diskAvailableBytes && caps.diskAvailableBytes > 0) {
    parts.push(`${formatBytes(caps.diskAvailableBytes)} free`);
  }
  if (caps.npu) {
    parts.push('WebNN NPU');
  }
  return parts.length > 0 ? parts.join(' · ') : null;
}

function joinWithAnd(items: string[]): string {
  if (items.length <= 1) {
    return items[0] ?? '';
  }
  if (items.length === 2) {
    return `${items[0]} and ${items[1]}`;
  }
  return `${items.slice(0, -1).join(', ')}, and ${items[items.length - 1]}`;
}

function formatContributionPitch(caps?: DeviceCapabilities | null): string | null {
  if (!caps) {
    return null;
  }
  const highlights: string[] = [];
  if (caps.cores > 0) {
    highlights.push(`${caps.cores} ${caps.cores === 1 ? 'core' : 'cores'}`);
  }
  if (caps.webgpu) {
    highlights.push(caps.shaderF16 ? 'WebGPU FP16' : 'WebGPU');
  }
  if (caps.npu) {
    highlights.push('WebNN NPU');
  }
  if (caps.memoryGb > 0) {
    highlights.push(`${caps.memoryGb} GiB RAM`);
  }
  if (highlights.length === 0) {
    return null;
  }
  return `Ready to contribute ${joinWithAnd(highlights)} to the grid`;
}

function compactUrlLabel(rawUrl: string): string {
  try {
    const parsed = new URL(rawUrl);
    return parsed.host || rawUrl;
  } catch {
    return rawUrl || 'Not configured';
  }
}

function HeartbeatRing(props: { status: NodeLifecycleState }) {
  const isRunning = () => props.status === 'online' || props.status === 'busy';
  const isSubscribing = () => props.status === 'subscribing';

  return (
    <span
      class={`tg-heartbeat-ring ${isRunning() ? 'tg-heartbeat-ring--active' : ''}`}
      aria-hidden="true"
      style={{
        display: 'inline-flex',
        'align-items': 'center',
        'justify-content': 'center',
        width: '14px',
        height: '14px',
        'flex-shrink': '0'
      }}
    >
      <Show
        when={isRunning()}
        fallback={
          <Show
            when={isSubscribing()}
            fallback={<span class="status-dot" />}
          >
            <svg width="12" height="12" viewBox="0 0 16 16" fill="none">
              <circle
                cx="8"
                cy="8"
                r="5.5"
                stroke="currentColor"
                stroke-width="2"
                stroke-opacity="0.28"
              />
              <path
                d="M13.5 8A5.5 5.5 0 0 0 8 2.5"
                stroke="currentColor"
                stroke-width="2"
                stroke-linecap="round"
              >
                <animateTransform
                  attributeName="transform"
                  type="rotate"
                  from="0 8 8"
                  to="360 8 8"
                  dur="0.8s"
                  repeatCount="indefinite"
                />
              </path>
            </svg>
          </Show>
        }
      >
        <svg width="14" height="14" viewBox="0 0 16 16" fill="none">
          <circle cx="8" cy="8" r="4" fill="currentColor" opacity="0.28">
            <animate
              attributeName="r"
              values="3.5;7.2;3.5"
              dur={props.status === 'busy' ? '1.15s' : '2.1s'}
              repeatCount="indefinite"
            />
            <animate
              attributeName="opacity"
              values="0.55;0;0.55"
              dur={props.status === 'busy' ? '1.15s' : '2.1s'}
              repeatCount="indefinite"
            />
          </circle>
          <circle cx="8" cy="8" r="3.4" fill="currentColor" />
        </svg>
      </Show>
    </span>
  );
}

export function VolunteerHero(props: VolunteerHeroProps) {
  const [urlDraft, setUrlDraft] = createSignal(props.coordinatorUrl);
  const [tagDraft, setTagDraft] = createSignal('');
  const [settingsOpen, setSettingsOpen] = createSignal(Boolean(props.defaultSettingsOpen));
  const [localSamples, setLocalSamples] = createSignal<ThroughputSample[]>([]);

  let prevCompleted = props.completedCount;
  let prevTimestamp = Date.now();

  createEffect(() => {
    setUrlDraft(props.coordinatorUrl);
  });

  createEffect(() => {
    const completed = props.completedCount;
    const activeLanes = props.activeTasks.length;
    const avgMs = props.avgDurationMs ?? 0;
    const now = Date.now();
    const deltaCompleted = Math.max(0, completed - prevCompleted);
    const elapsedMin = Math.max(1 / 60, (now - prevTimestamp) / 60_000);
    const estimatedRate =
      deltaCompleted > 0
        ? deltaCompleted / elapsedMin
        : activeLanes > 0 && avgMs > 0
          ? (60_000 / avgMs) * activeLanes
          : 0;

    if (deltaCompleted > 0) {
      prevCompleted = completed;
      prevTimestamp = now;
    }

    setLocalSamples((prev) => {
      const last = prev[prev.length - 1];
      if (
        last &&
        last.activeLanes === activeLanes &&
        deltaCompleted === 0 &&
        Math.abs(last.avgMs - avgMs) < 1
      ) {
        return prev;
      }
      const next: ThroughputSample = {
        timestamp: now,
        tasksPerMin: Math.round(estimatedRate * 10) / 10,
        avgMs,
        activeLanes
      };
      return [...prev, next].slice(-MAX_LOCAL_SAMPLES);
    });
  });

  const tags = createMemo(() => parseTagsInput(props.tagsInput));
  const deviceSummary = createMemo(() => formatDeviceSummary(props.capabilities));
  const contributionPitch = createMemo(() => formatContributionPitch(props.capabilities));
  const sparklineSamples = createMemo(() => props.throughputSamples ?? localSamples());

  const isActive = () => props.status === 'online' || props.status === 'busy';

  const isSubscribed = () =>
    props.status === 'online' ||
    props.status === 'busy' ||
    props.status === 'paused' ||
    props.status === 'draining';

  const commitTagDraft = () => {
    const incoming = parseTagsInput(tagDraft());
    if (incoming.length === 0) {
      setTagDraft('');
      return;
    }
    const existing = tags();
    const seen = new Set(existing.map((t) => t.toLowerCase()));
    const merged = existing.slice();
    for (const candidate of incoming) {
      const key = candidate.toLowerCase();
      if (!seen.has(key)) {
        seen.add(key);
        merged.push(candidate);
      }
    }
    props.onTagsInputChange(merged.join(', '));
    setTagDraft('');
  };

  const removeTag = (target: string) => {
    const next = tags().filter((tag) => tag !== target);
    props.onTagsInputChange(next.join(', '));
  };

  const wakeLockCaption = () => {
    if (!props.wakeLockSupported) {
      return 'Unsupported in browser';
    }
    if (props.wakeLockActive) {
      return 'Active · screen awake';
    }
    return props.wakeLockEnabled ? 'Armed · keeps screen awake' : 'Off';
  };

  return (
    <section
      class={`panel tg-hero-panel${isActive() ? ' tg-hero-panel--active is-running' : ''}`}
      data-node-state={props.status}
      data-status={props.status}
      aria-label="Volunteer Node Controls"
    >
      <div class="hero-top">
        <div style={{ 'min-width': '0', flex: '1 1 260px' }}>
          <div style={{ display: 'flex', 'align-items': 'center', gap: '10px', 'flex-wrap': 'wrap' }}>
            <h2 class="panel-title">This Device (Volunteer Node)</h2>
            <span class={`badge tg-status-badge ${statusBadgeClass(props.status)}`} data-testid="node-status">
              <HeartbeatRing status={props.status} />
              <span>{statusLabel(props.status)}</span>
            </span>
          </div>
          <Show
            when={props.status === 'idle' && contributionPitch()}
            fallback={
              <p class="panel-subtitle" style={{ 'margin-top': '4px' }}>
                <Show
                  when={deviceSummary()}
                  fallback={<span>Share this tab&apos;s idle compute with the grid.</span>}
                >
                  {(summary) => (
                    <span class="tg-device-summary" style={TABULAR_NUMS}>
                      {summary()}
                    </span>
                  )}
                </Show>
                <Show when={props.workerId}>
                  <span class="mono" style={{ 'margin-left': '8px', 'font-size': '0.78rem', color: 'var(--text-dim)' }}>
                    ID: {props.workerId}
                  </span>
                </Show>
              </p>
            }
          >
            {(pitch) => (
              <p class="panel-subtitle tg-contribution-pitch" style={{ 'margin-top': '4px', ...TABULAR_NUMS }}>
                <span>{pitch()}</span>
                <Show when={props.workerId}>
                  <span class="mono" style={{ 'margin-left': '8px', 'font-size': '0.78rem', color: 'var(--text-dim)' }}>
                    ID: {props.workerId}
                  </span>
                </Show>
              </p>
            )}
          </Show>
        </div>

        <div class="hero-actions tg-hero-actions">
          <Show when={props.status === 'idle' || props.status === 'error'}>
            <button
              type="button"
              class="btn btn-primary btn-lg tg-subscribe-btn"
              onClick={() => props.onSubscribe()}
              style={{
                'min-height': '46px',
                'box-shadow': '0 6px 22px rgba(56, 189, 248, 0.28)'
              }}
            >
              <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <polygon points="4 2.5 13 8 4 13.5 4 2.5" fill="currentColor" />
              </svg>
              <span>Subscribe to Tasks</span>
            </button>
          </Show>

          <Show when={props.status === 'subscribing'}>
            <button type="button" class="btn btn-primary btn-lg tg-subscribe-btn" disabled>
              Connecting...
            </button>
          </Show>

          <Show when={props.status === 'paused'}>
            <button
              type="button"
              class="btn btn-primary btn-lg tg-subscribe-btn"
              onClick={() => props.onResume()}
            >
              Resume Tasks
            </button>
          </Show>

          <Show when={props.status === 'online' || props.status === 'busy'}>
            <button
              type="button"
              class="btn btn-warning"
              onClick={() => props.onPause()}
            >
              Pause
            </button>
          </Show>

          <Show when={isSubscribed() && props.status !== 'draining'}>
            <button
              type="button"
              class="btn btn-danger"
              onClick={() => props.onDrain()}
            >
              Drain &amp; Stop
            </button>
          </Show>

          <Show when={props.status === 'draining'}>
            <button type="button" class="btn btn-warning" disabled>
              Draining...
            </button>
            <button
              type="button"
              class="btn btn-danger"
              onClick={() => props.onStop()}
            >
              Force Stop
            </button>
          </Show>
        </div>
      </div>

      <Show when={props.status === 'draining'}>
        <div
          class="alert tg-draining-banner"
          role="status"
          style={{
            'margin-top': '12px',
            background: 'var(--warning-soft)',
            'border-color': 'rgba(251, 191, 36, 0.42)',
            color: '#fde68a',
            display: 'flex',
            'align-items': 'center',
            gap: '8px'
          }}
        >
          <span
            aria-hidden="true"
            style={{
              width: '8px',
              height: '8px',
              'border-radius': '50%',
              background: 'var(--warning)',
              'flex-shrink': '0'
            }}
          />
          <span>Finishing in-flight task before disconnecting...</span>
        </div>
      </Show>

      <Show when={props.errorMessage}>
        <div class="alert alert-danger" role="alert" style={{ 'margin-top': '12px' }}>
          {props.errorMessage}
        </div>
      </Show>

      {/* Primary controls: concurrency, wake lock, capability tags */}
      <div
        class="hero-controls tg-hero-controls"
        style={{
          'grid-template-columns': 'repeat(auto-fit, minmax(min(220px, 100%), 1fr))',
          'align-items': 'start'
        }}
      >
        {/* Segmented Concurrency Selector */}
        <div class="field">
          <span class="field-label">Concurrency (Lanes)</span>
          <div
            class="tg-segmented"
            role="group"
            aria-label="Concurrency"
            style={{
              display: 'grid',
              'grid-template-columns': `repeat(${CONCURRENCY_OPTIONS.length}, minmax(0, 1fr))`,
              gap: '4px',
              padding: '3px',
              'border-radius': 'var(--radius-sm)',
              background: 'var(--surface-muted)',
              border: '1px solid var(--border)'
            }}
          >
            <For each={CONCURRENCY_OPTIONS}>
              {(value) => {
                const selected = () => props.concurrency === value;
                return (
                  <button
                    type="button"
                    class={`tg-segmented-btn ${selected() ? 'active' : ''}`}
                    aria-pressed={selected()}
                    onClick={() => props.onConcurrencyChange(value)}
                    style={{
                      appearance: 'none',
                      border: selected()
                        ? '1px solid rgba(56, 189, 248, 0.45)'
                        : '1px solid transparent',
                      background: selected() ? 'var(--accent-soft)' : 'transparent',
                      color: selected() ? 'var(--accent)' : 'var(--text-muted)',
                      padding: '6px 0',
                      'border-radius': '6px',
                      'font-weight': '700',
                      'font-size': '0.88rem',
                      cursor: 'pointer',
                      ...TABULAR_NUMS
                    }}
                  >
                    {value}
                  </button>
                );
              }}
            </For>
          </div>
        </div>

        {/* Ergonomic Screen Wake Lock Toggle Switch */}
        <div class="field">
          <span class="field-label">Screen Wake Lock</span>
          <button
            type="button"
            role="switch"
            aria-checked={props.wakeLockEnabled}
            aria-label="Screen Wake Lock"
            disabled={!props.wakeLockSupported}
            onClick={() => props.onWakeLockToggle(!props.wakeLockEnabled)}
            class={`toggle-row tg-wakelock-switch ${props.wakeLockActive ? 'is-active' : ''}`}
            style={{
              width: '100%',
              opacity: props.wakeLockSupported ? '1' : '0.6',
              cursor: props.wakeLockSupported ? 'pointer' : 'not-allowed',
              'text-align': 'left'
            }}
          >
            <span style={{ display: 'inline-flex', 'align-items': 'center', gap: '8px', 'min-width': '0' }}>
              <span
                aria-hidden="true"
                style={{
                  width: '8px',
                  height: '8px',
                  'border-radius': '50%',
                  background: props.wakeLockActive
                    ? 'var(--success)'
                    : props.wakeLockEnabled && props.wakeLockSupported
                      ? 'var(--accent)'
                      : 'var(--text-dim)',
                  'flex-shrink': '0'
                }}
              />
              <span style={{ 'font-size': '0.86rem', overflow: 'hidden', 'text-overflow': 'ellipsis', 'white-space': 'nowrap' }}>
                {wakeLockCaption()}
              </span>
            </span>
            <span
              aria-hidden="true"
              style={{
                position: 'relative',
                width: '36px',
                height: '20px',
                'border-radius': '999px',
                background:
                  props.wakeLockEnabled && props.wakeLockSupported
                    ? props.wakeLockActive
                      ? 'var(--success)'
                      : 'var(--accent-strong)'
                    : 'var(--border-strong)',
                transition: 'background 140ms ease',
                'flex-shrink': '0'
              }}
            >
              <span
                style={{
                  position: 'absolute',
                  top: '2px',
                  left: props.wakeLockEnabled && props.wakeLockSupported ? '18px' : '2px',
                  width: '16px',
                  height: '16px',
                  'border-radius': '50%',
                  background: '#f8fafc',
                  transition: 'left 140ms ease'
                }}
              />
            </span>
          </button>
        </div>

        {/* Interactive Capability Tag Chips */}
        <div class="field" style={{ 'grid-column': 'span 1' }}>
          <span class="field-label">Capability Tags</span>
          <div
            class="tg-tag-editor"
            style={{
              display: 'flex',
              'flex-wrap': 'wrap',
              'align-items': 'center',
              gap: '6px',
              padding: '5px 8px',
              'min-height': '38px',
              background: 'var(--surface-muted)',
              border: '1px solid var(--border)',
              'border-radius': 'var(--radius-sm)'
            }}
          >
            <For each={tags()}>
              {(tag) => (
                <span
                  class="badge badge-accent tg-tag-chip"
                  style={{ 'padding-right': '4px', gap: '4px' }}
                >
                  <span>{tag}</span>
                  <button
                    type="button"
                    aria-label={`Remove tag ${tag}`}
                    onClick={() => removeTag(tag)}
                    style={{
                      appearance: 'none',
                      border: 'none',
                      background: 'transparent',
                      color: 'inherit',
                      cursor: 'pointer',
                      padding: '0 3px',
                      'line-height': '1',
                      'font-size': '0.9rem',
                      opacity: '0.85'
                    }}
                  >
                    ×
                  </button>
                </span>
              )}
            </For>
            <input
              type="text"
              aria-label="Add capability tag"
              value={tagDraft()}
              placeholder={tags().length === 0 ? 'Add tag (e.g. lan-fast)' : 'Add tag...'}
              onInput={(e) => setTagDraft(e.currentTarget.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ',') {
                  e.preventDefault();
                  commitTagDraft();
                } else if (e.key === 'Backspace' && tagDraft() === '' && tags().length > 0) {
                  removeTag(tags()[tags().length - 1]);
                }
              }}
              onBlur={() => {
                if (tagDraft().trim().length > 0) {
                  commitTagDraft();
                }
              }}
              style={{
                flex: '1 1 90px',
                'min-width': '80px',
                border: 'none',
                background: 'transparent',
                padding: '2px 4px',
                'font-size': '0.85rem',
                outline: 'none',
                color: 'var(--text)'
              }}
            />
          </div>
        </div>
      </div>

      {/* Collapsible Connection Settings */}
      <div
        class="tg-connection-settings"
        style={{
          'margin-top': '12px',
          'border-top': '1px solid var(--border)',
          'padding-top': '10px'
        }}
      >
        <button
          type="button"
          class="tg-settings-toggle"
          aria-expanded={settingsOpen()}
          aria-controls="tg-connection-settings-panel"
          onClick={() => setSettingsOpen((open) => !open)}
          style={{
            appearance: 'none',
            border: 'none',
            background: 'transparent',
            padding: '4px 0',
            width: '100%',
            display: 'flex',
            'flex-wrap': 'wrap',
            'align-items': 'center',
            'justify-content': 'space-between',
            gap: '8px',
            cursor: 'pointer',
            color: 'var(--text-muted)',
            'font-size': '0.82rem',
            'font-weight': '600'
          }}
        >
          <span style={{ display: 'inline-flex', 'align-items': 'center', gap: '6px' }}>
            <svg
              width="12"
              height="12"
              viewBox="0 0 16 16"
              fill="none"
              stroke="currentColor"
              stroke-width="2"
              stroke-linecap="round"
              stroke-linejoin="round"
              aria-hidden="true"
              style={{
                transform: settingsOpen() ? 'rotate(90deg)' : 'rotate(0deg)',
                transition: 'transform 140ms ease'
              }}
            >
              <path d="M6 3.5L10.5 8 6 12.5" />
            </svg>
            <span>Connection Settings</span>
          </span>
          <span class="mono" style={{ 'font-size': '0.76rem', color: 'var(--text-dim)' }}>
            {props.deviceName || 'Auto name'} · {compactUrlLabel(props.coordinatorUrl)}
          </span>
        </button>

        <Show when={settingsOpen()}>
          <div
            id="tg-connection-settings-panel"
            style={{
              display: 'grid',
              'grid-template-columns': 'repeat(auto-fit, minmax(min(240px, 100%), 1fr))',
              gap: '12px',
              'margin-top': '10px',
              padding: '12px',
              'border-radius': 'var(--radius-sm)',
              background: 'var(--surface-muted)',
              border: '1px solid var(--border)'
            }}
          >
            <label class="field">
              <span class="field-label">Device Name</span>
              <input
                type="text"
                class="input"
                value={props.deviceName}
                placeholder="e.g. M3-Air, Steam-Deck"
                onInput={(e) => props.onDeviceNameChange(e.currentTarget.value)}
              />
            </label>

            <form
              class="field"
              onSubmit={(e) => {
                e.preventDefault();
                props.onCoordinatorUrlApply(urlDraft().trim());
              }}
            >
              <span class="field-label">Coordinator URL</span>
              <div class="input-row">
                <input
                  type="url"
                  class="input mono"
                  value={urlDraft()}
                  placeholder="http://127.0.0.1:8765"
                  onInput={(e) => setUrlDraft(e.currentTarget.value)}
                />
                <button type="submit" class="btn btn-sm">
                  Connect
                </button>
              </div>
            </form>
          </div>
        </Show>
      </div>

      {/* Active Task Progress Bars */}
      <Show when={props.activeTasks.length > 0}>
        <div class="stack-md tg-active-tasks" style={{ 'margin-top': '16px' }}>
          <For each={props.activeTasks}>
            {(entry) => (
              <div class="active-task" style={{ 'margin-top': '0' }}>
                <div class="active-task-header">
                  <div>
                    <strong>Active Task:</strong>{' '}
                    <span class="mono">{entry.task.key}</span>{' '}
                    <span class="badge badge-accent">{entry.task.executor}</span>
                  </div>
                  <span class="mono tabular-nums" style={TABULAR_NUMS}>
                    {formatPercent(entry.progress)}
                  </span>
                </div>
                <div
                  class="progress-track"
                  role="progressbar"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(entry.progress * 100)}
                >
                  <div
                    class="progress-fill"
                    style={{ width: `${Math.max(2, Math.round(entry.progress * 100))}%` }}
                  />
                </div>
                <div class="job-meta" style={{ 'margin-top': '6px' }}>
                  <span>Job: {entry.task.jobId}</span>
                  <Show when={entry.message}>
                    <span>{entry.message}</span>
                  </Show>
                </div>
              </div>
            )}
          </For>
        </div>
      </Show>

      {/* Live Telemetry Strip */}
      <div
        class="tg-telemetry-strip"
        style={{
          display: 'flex',
          'flex-wrap': 'wrap',
          gap: '12px',
          'margin-top': '16px',
          'align-items': 'stretch'
        }}
      >
        <div class="stat-box" style={{ flex: '1 1 110px', 'min-width': '0' }}>
          <div class="stat-label">Completed</div>
          <div class="stat-value tabular-nums" style={{ ...TABULAR_NUMS, color: 'var(--success)' }}>
            {props.completedCount}
          </div>
        </div>
        <div class="stat-box" style={{ flex: '1 1 110px', 'min-width': '0' }}>
          <div class="stat-label">Failed</div>
          <div
            class="stat-value tabular-nums"
            style={{
              ...TABULAR_NUMS,
              color: props.failedCount > 0 ? 'var(--danger)' : 'var(--text)'
            }}
          >
            {props.failedCount}
          </div>
        </div>
        <div class="stat-box" style={{ flex: '1 1 110px', 'min-width': '0' }}>
          <div class="stat-label">Active Tasks</div>
          <div class="stat-value tabular-nums" style={{ ...TABULAR_NUMS, color: props.activeTasks.length > 0 ? 'var(--accent)' : 'var(--text)' }}>
            {props.activeTasks.length}
          </div>
        </div>
        <div class="stat-box" style={{ flex: '1 1 120px', 'min-width': '0' }}>
          <div class="stat-label">Avg Latency</div>
          <div class="stat-value tabular-nums" style={TABULAR_NUMS}>
            {props.avgDurationMs !== null ? formatDuration(props.avgDurationMs) : '-'}
          </div>
        </div>
        <div
          class="stat-box tg-sparkline-box"
          style={{
            flex: '2 1 220px',
            'min-width': '0',
            display: 'flex',
            'flex-direction': 'column',
            'justify-content': 'space-between',
            gap: '4px'
          }}
        >
          <ThroughputSparkline
            samples={sparklineSamples()}
            height={52}
            label="Throughput"
          />
        </div>
      </div>
    </section>
  );
}
