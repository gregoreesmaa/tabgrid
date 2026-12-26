import { For, Show, createMemo, createSignal } from 'solid-js';
import { formatTimestamp } from '../utils/format';

export type ActivityLevel = 'info' | 'success' | 'warn' | 'error';

export interface ActivityEntry {
  id: string;
  timestamp: number;
  level: ActivityLevel;
  source: string;
  message: string;
}

export interface ActivityFeedProps {
  entries: ActivityEntry[];
  onClear?: () => void;
}

type FilterValue = ActivityLevel | 'all';

const FILTER_OPTIONS: { value: FilterValue; label: string; dotColor?: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'info', label: 'Info', dotColor: '#38bdf8' },
  { value: 'success', label: 'Success', dotColor: '#34d399' },
  { value: 'warn', label: 'Warn', dotColor: '#fbbf24' },
  { value: 'error', label: 'Error', dotColor: '#f87171' }
];

function levelDotColor(level: ActivityLevel): string {
  switch (level) {
    case 'success':
      return '#34d399';
    case 'warn':
      return '#fbbf24';
    case 'error':
      return '#f87171';
    default:
      return '#38bdf8';
  }
}

function levelBadgeClass(level: ActivityLevel): string {
  switch (level) {
    case 'success':
      return 'badge-success';
    case 'warn':
      return 'badge-warning';
    case 'error':
      return 'badge-danger';
    default:
      return 'badge-muted';
  }
}

export function ActivityFeed(props: ActivityFeedProps) {
  const [filter, setFilter] = createSignal<FilterValue>('all');

  const counts = createMemo(() => {
    const tally: Record<FilterValue, number> = {
      all: props.entries.length,
      info: 0,
      success: 0,
      warn: 0,
      error: 0
    };
    for (const entry of props.entries) {
      tally[entry.level] += 1;
    }
    return tally;
  });

  const filtered = createMemo(() => {
    const level = filter();
    if (level === 'all') {
      return props.entries;
    }
    return props.entries.filter((entry) => entry.level === level);
  });

  return (
    <section class="panel tg-activity-panel" aria-label="Live Activity Feed">
      <div class="panel-header">
        <div>
          <h2 class="panel-title">Live Activity Feed</h2>
          <p class="panel-subtitle">
            Real-time log of task leases, completions, benchmarks, and coordinator events.
          </p>
        </div>
        <div
          class="hero-actions tg-activity-toolbar"
          style={{ display: 'flex', 'flex-wrap': 'wrap', 'align-items': 'center', gap: '8px' }}
        >
          <div
            class="tg-filter-pills"
            role="group"
            aria-label="Filter activity level"
            style={{
              display: 'inline-flex',
              'flex-wrap': 'wrap',
              gap: '4px',
              padding: '3px',
              'border-radius': '10px',
              background: 'var(--surface-muted)',
              border: '1px solid var(--border)'
            }}
          >
            <For each={FILTER_OPTIONS}>
              {(opt) => {
                const active = () => filter() === opt.value;
                return (
                  <button
                    type="button"
                    class={`tg-filter-pill ${active() ? 'active' : ''}`}
                    aria-pressed={active()}
                    onClick={() => setFilter(opt.value)}
                    style={{
                      appearance: 'none',
                      border: active()
                        ? '1px solid var(--border-strong)'
                        : '1px solid transparent',
                      background: active() ? 'var(--surface-elevated)' : 'transparent',
                      color: active() ? 'var(--text)' : 'var(--text-muted)',
                      padding: '4px 9px',
                      'border-radius': '7px',
                      'font-size': '0.78rem',
                      'font-weight': '600',
                      cursor: 'pointer',
                      display: 'inline-flex',
                      'align-items': 'center',
                      gap: '5px',
                      'white-space': 'nowrap'
                    }}
                  >
                    <Show when={opt.dotColor}>
                      <span
                        aria-hidden="true"
                        style={{
                          width: '6px',
                          height: '6px',
                          'border-radius': '50%',
                          background: opt.dotColor,
                          'flex-shrink': '0'
                        }}
                      />
                    </Show>
                    <span>{opt.label}</span>
                    <span
                      class="mono tabular-nums"
                      style={{
                        'font-size': '0.7rem',
                        color: active() ? 'var(--accent)' : 'var(--text-dim)',
                        'font-variant-numeric': 'tabular-nums'
                      }}
                    >
                      {counts()[opt.value]}
                    </span>
                  </button>
                );
              }}
            </For>
          </div>
          <Show when={props.onClear}>
            <button
              type="button"
              class="btn btn-sm"
              disabled={props.entries.length === 0}
              onClick={() => props.onClear?.()}
            >
              Clear
            </button>
          </Show>
        </div>
      </div>

      <Show
        when={filtered().length > 0}
        fallback={
          <div
            class="empty-state tg-activity-empty"
            style={{
              display: 'flex',
              'flex-direction': 'column',
              'align-items': 'center',
              gap: '8px'
            }}
          >
            <svg
              width="28"
              height="28"
              viewBox="0 0 24 24"
              fill="none"
              stroke="var(--text-dim)"
              stroke-width="1.5"
              stroke-linecap="round"
              stroke-linejoin="round"
              aria-hidden="true"
            >
              <polyline points="22 12 18 12 15 20 9 4 6 12 2 12" />
            </svg>
            <Show
              when={props.entries.length === 0}
              fallback={
                <>
                  <span>No {filter()} events recorded yet.</span>
                  <button
                    type="button"
                    class="btn btn-sm"
                    onClick={() => setFilter('all')}
                  >
                    Show all ({props.entries.length})
                  </button>
                </>
              }
            >
              <span>No activity events yet.</span>
              <span style={{ 'font-size': '0.8rem', color: 'var(--text-dim)' }}>
                Task leases, completions, benchmarks, and coordinator updates appear here live.
              </span>
            </Show>
          </div>
        }
      >
        <ul class="feed-list tg-feed-list">
          <For each={filtered()}>
            {(entry) => (
              <li
                class={`feed-item tg-feed-item tg-feed-item--${entry.level}`}
                style={{ 'align-items': 'center' }}
              >
                <span
                  aria-hidden="true"
                  class="tg-feed-dot"
                  style={{
                    width: '7px',
                    height: '7px',
                    'border-radius': '50%',
                    background: levelDotColor(entry.level),
                    'box-shadow': `0 0 0 3px color-mix(in srgb, ${levelDotColor(entry.level)} 18%, transparent)`,
                    'flex-shrink': '0'
                  }}
                />
                <span
                  class="feed-time tabular-nums"
                  style={{ 'font-variant-numeric': 'tabular-nums' }}
                >
                  {formatTimestamp(entry.timestamp)}
                </span>
                <span class={`badge ${levelBadgeClass(entry.level)}`}>
                  {entry.level}
                </span>
                <span class="badge badge-accent">{entry.source}</span>
                <span class="feed-message" style={{ 'min-width': '0', 'word-break': 'break-word' }}>
                  {entry.message}
                </span>
              </li>
            )}
          </For>
        </ul>
      </Show>
    </section>
  );
}
