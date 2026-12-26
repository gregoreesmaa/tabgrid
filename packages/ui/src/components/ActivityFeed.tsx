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

const FILTER_OPTIONS: { value: FilterValue; label: string; dotClass?: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'info', label: 'Info', dotClass: 'bg-accent' },
  { value: 'success', label: 'Success', dotClass: 'bg-ok' },
  { value: 'warn', label: 'Warn', dotClass: 'bg-warn' },
  { value: 'error', label: 'Error', dotClass: 'bg-err' }
];

function levelDotClass(level: ActivityLevel): string {
  switch (level) {
    case 'success':
      return 'bg-ok ring-ok/25';
    case 'warn':
      return 'bg-warn ring-warn/25';
    case 'error':
      return 'bg-err ring-err/25';
    default:
      return 'bg-accent ring-accent/25';
  }
}

function levelBadgeClasses(level: ActivityLevel): string {
  switch (level) {
    case 'success':
      return 'border-ok/30 bg-ok/10 text-ok';
    case 'warn':
      return 'border-warn/30 bg-warn/10 text-warn';
    case 'error':
      return 'border-err/30 bg-err/10 text-err';
    default:
      return 'border-border bg-subtle text-muted';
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
    <section
      class="tg-activity-panel min-w-0 rounded-2xl border border-border bg-surface p-4 shadow-[var(--tg-shadow-panel)] sm:p-5"
      aria-label="Live Activity Feed"
    >
      <div class="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div class="min-w-0">
          <h2 class="text-base font-semibold tracking-tight text-ink">
            Live Activity Feed
          </h2>
          <p class="mt-0.5 text-xs leading-relaxed text-muted">
            Real-time log of task leases, completions, benchmarks, and coordinator events.
          </p>
        </div>

        <div class="tg-activity-toolbar flex flex-wrap items-center gap-2">
          <div
            class="tg-filter-pills inline-flex max-w-full flex-wrap items-center gap-1 rounded-xl border border-border bg-subtle p-1"
            role="group"
            aria-label="Filter activity level"
          >
            <For each={FILTER_OPTIONS}>
              {(opt) => {
                const active = () => filter() === opt.value;
                return (
                  <button
                    type="button"
                    class={`tg-filter-pill inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors ${
                      active()
                        ? 'bg-surface text-ink shadow-xs ring-1 ring-border-strong'
                        : 'text-muted hover:bg-elevated/60 hover:text-ink'
                    }`}
                    aria-pressed={active()}
                    onClick={() => setFilter(opt.value)}
                  >
                    <Show when={opt.dotClass}>
                      <span
                        aria-hidden="true"
                        class={`size-1.5 shrink-0 rounded-full ${opt.dotClass}`}
                      />
                    </Show>
                    <span>{opt.label}</span>
                    <span
                      class={`font-mono text-[11px] tabular-nums ${
                        active() ? 'text-accent' : 'text-dim'
                      }`}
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
              class="inline-flex cursor-pointer items-center rounded-xl border border-border-strong bg-elevated px-3 py-1.5 text-xs font-semibold text-ink transition-colors hover:border-err/40 hover:text-err disabled:cursor-not-allowed disabled:opacity-45"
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
          <div class="tg-activity-empty mt-4 flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-border-strong bg-elevated/40 px-4 py-8 text-center text-sm text-muted">
            <svg
              width="26"
              height="26"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              stroke-width="1.5"
              stroke-linecap="round"
              stroke-linejoin="round"
              aria-hidden="true"
              class="text-dim"
            >
              <polyline points="22 12 18 12 15 20 9 4 6 12 2 12" />
            </svg>
            <Show
              when={props.entries.length === 0}
              fallback={
                <>
                  <span class="font-medium text-ink">
                    No {filter()} events recorded yet.
                  </span>
                  <button
                    type="button"
                    class="mt-1 inline-flex cursor-pointer items-center rounded-lg border border-border-strong bg-surface px-3 py-1 text-xs font-semibold text-ink transition-colors hover:border-accent/50 hover:text-accent"
                    onClick={() => setFilter('all')}
                  >
                    Show all ({props.entries.length})
                  </button>
                </>
              }
            >
              <span class="font-medium text-ink">No activity events yet.</span>
              <span class="max-w-md text-xs text-dim">
                Task leases, completions, benchmarks, and coordinator updates appear here live.
              </span>
            </Show>
          </div>
        }
      >
        <ul class="tg-feed-list mt-4 divide-y divide-border overflow-hidden rounded-xl border border-border bg-elevated/35">
          <For each={filtered()}>
            {(entry) => (
              <li
                class={`tg-feed-item tg-feed-item--${entry.level} flex flex-wrap items-center gap-x-2.5 gap-y-1 px-3 py-2.5 text-xs transition-colors hover:bg-elevated/70 sm:flex-nowrap sm:px-3.5`}
              >
                <span
                  aria-hidden="true"
                  class={`tg-feed-dot size-2 shrink-0 rounded-full ring-2 ${levelDotClass(entry.level)}`}
                />
                <span class="shrink-0 font-mono text-[11px] tabular-nums text-dim">
                  {formatTimestamp(entry.timestamp)}
                </span>
                <span
                  class={`inline-flex shrink-0 items-center rounded-md border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wide ${levelBadgeClasses(entry.level)}`}
                >
                  {entry.level}
                </span>
                <span class="inline-flex shrink-0 items-center rounded-md border border-accent/25 bg-accent/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-accent">
                  {entry.source}
                </span>
                <span class="min-w-0 flex-1 break-words text-[13px] leading-snug text-ink">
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
