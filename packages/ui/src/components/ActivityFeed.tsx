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
      return 'bg-ok/85';
    case 'warn':
      return 'bg-warn/85';
    case 'error':
      return 'bg-err/85';
    default:
      return 'bg-muted/70';
  }
}

function levelTextClass(level: ActivityLevel): string {
  switch (level) {
    case 'success':
      return 'text-ok';
    case 'warn':
      return 'text-warn';
    case 'error':
      return 'text-err';
    default:
      return 'text-muted';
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
      class="tg-activity-panel min-w-0 rounded-xl border border-border bg-surface p-4 sm:p-5"
      aria-label="Live Activity Feed"
    >
      <div class="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div class="min-w-0">
          <h2 class="text-sm font-semibold tracking-tight text-ink">
            Live Activity Feed
          </h2>
          <p class="mt-0.5 text-xs leading-relaxed text-muted">
            Real-time log of task leases, completions, benchmarks, and coordinator events.
          </p>
        </div>

        <div class="tg-activity-toolbar flex flex-wrap items-center gap-2">
          <div
            class="tg-filter-pills inline-flex max-w-full flex-wrap items-center gap-0.5 rounded-lg border border-border bg-subtle/60 p-0.5"
            role="group"
            aria-label="Filter activity level"
          >
            <For each={FILTER_OPTIONS}>
              {(opt) => {
                const active = () => filter() === opt.value;
                return (
                  <button
                    type="button"
                    class={`tg-filter-pill inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-md px-2 py-1 text-xs font-medium transition-colors ${
                      active()
                        ? 'bg-elevated text-ink ring-1 ring-border-strong'
                        : 'text-muted hover:text-ink'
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
                    <span class="font-mono text-[11px] tabular-nums text-dim">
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
              class="inline-flex cursor-pointer items-center rounded-md border border-border bg-elevated px-2.5 py-1.5 text-xs font-medium text-muted transition-colors hover:border-border-strong hover:text-ink disabled:cursor-not-allowed disabled:opacity-45"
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
          <div class="tg-activity-empty mt-4 flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-border bg-elevated/20 px-4 py-8 text-center text-sm text-muted">
            <svg
              width="22"
              height="22"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              stroke-width="1.5"
              stroke-linecap="round"
              stroke-linejoin="round"
              aria-hidden="true"
              class="text-dim/70"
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
                    class="mt-1 inline-flex cursor-pointer items-center rounded-md border border-border bg-elevated px-3 py-1 text-xs font-medium text-ink transition-colors hover:border-border-strong"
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
        <ul class="tg-feed-list mt-3.5 divide-y divide-border overflow-hidden rounded-lg border border-border bg-elevated/25">
          <For each={filtered()}>
            {(entry) => (
              <li
                class={`tg-feed-item tg-feed-item--${entry.level} tg-row-enter flex flex-wrap items-center gap-x-2.5 gap-y-1 px-3 py-2 text-xs transition-colors duration-200 hover:bg-elevated/55 sm:flex-nowrap sm:px-3.5`}
              >
                <span
                  aria-hidden="true"
                  class={`tg-feed-dot size-1.5 shrink-0 rounded-full ${levelDotClass(entry.level)}`}
                />
                <span class="shrink-0 font-mono text-[11px] tabular-nums text-dim">
                  {formatTimestamp(entry.timestamp)}
                </span>
                <span
                  class={`w-12 shrink-0 text-[11px] font-medium capitalize ${levelTextClass(entry.level)}`}
                >
                  {entry.level}
                </span>
                <span class="inline-flex shrink-0 items-center rounded bg-subtle/80 px-1.5 py-0.5 font-mono text-[11px] text-muted">
                  {entry.source}
                </span>
                <span class="min-w-0 grow shrink basis-full sm:basis-0 break-words text-[13px] leading-snug text-ink/95">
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
