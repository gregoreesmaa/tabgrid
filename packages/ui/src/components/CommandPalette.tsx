import { For, Show, createEffect, createMemo, createSignal, onCleanup } from 'solid-js';

export interface CommandItem {
  id: string;
  label: string;
  group: string;
  hint?: string;
  shortcut?: string;
  keywords?: string[];
  run: () => void;
}

export interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  commands: CommandItem[];
}

interface IndexedCommand {
  command: CommandItem;
  flatIndex: number;
}

interface CommandGroup {
  group: string;
  items: IndexedCommand[];
}

function scoreField(text: string, query: string): number {
  if (!query || !text) {
    return -1;
  }
  const haystack = text.toLowerCase();
  const needle = query.toLowerCase();

  if (haystack === needle) {
    return 1000;
  }

  const subIndex = haystack.indexOf(needle);
  if (subIndex !== -1) {
    const prev = subIndex === 0 ? '' : (haystack[subIndex - 1] ?? '');
    const atWordStart = subIndex === 0 || /[\s\-_/&]/.test(prev);
    return (
      600 +
      (atWordStart ? 200 : 0) -
      Math.min(subIndex * 2, 120) -
      Math.min(haystack.length, 60)
    );
  }

  // Ordered subsequence fuzzy match
  let hi = 0;
  let ni = 0;
  let score = 0;
  let consecutive = 0;
  let firstMatch = -1;

  while (hi < haystack.length && ni < needle.length) {
    if (haystack[hi] === needle[ni]) {
      if (firstMatch === -1) {
        firstMatch = hi;
      }
      const prev = hi === 0 ? '' : (haystack[hi - 1] ?? '');
      const atWordStart = hi === 0 || /[\s\-_/&]/.test(prev);
      score += 12 + consecutive * 10 + (atWordStart ? 18 : 0);
      consecutive += 1;
      ni += 1;
    } else {
      consecutive = 0;
    }
    hi += 1;
  }

  if (ni !== needle.length) {
    return -1;
  }

  const span = hi - firstMatch;
  return Math.max(1, 200 + score - span * 3);
}

function scoreCommandToken(command: CommandItem, token: string): number {
  let best = scoreField(command.label, token);
  const groupScore = scoreField(command.group, token);
  if (groupScore >= 0) {
    best = Math.max(best, groupScore - 40);
  }
  if (command.hint) {
    const hintScore = scoreField(command.hint, token);
    if (hintScore >= 0) {
      best = Math.max(best, hintScore - 60);
    }
  }
  if (command.keywords) {
    for (const kw of command.keywords) {
      const kwScore = scoreField(kw, token);
      if (kwScore >= 0) {
        best = Math.max(best, kwScore - 20);
      }
    }
  }
  return best;
}

function matchCommand(command: CommandItem, rawQuery: string): number {
  const trimmed = rawQuery.trim().toLowerCase();
  if (!trimmed) {
    return 0;
  }

  // Try full-string match first for highest precision on phrases.
  const fullScore = scoreCommandToken(command, trimmed);
  if (fullScore >= 0) {
    return fullScore + 100;
  }

  const tokens = trimmed.split(/\s+/).filter(Boolean);
  if (tokens.length <= 1) {
    return -1;
  }

  let total = 0;
  for (const token of tokens) {
    const tokenScore = scoreCommandToken(command, token);
    if (tokenScore < 0) {
      return -1;
    }
    total += tokenScore;
  }
  return total / tokens.length;
}

function groupHeaderId(group: string): string {
  return `tg-palette-group-${group.toLowerCase().replace(/[^a-z0-9]+/g, '-')}`;
}

export function CommandPalette(props: CommandPaletteProps) {
  const [query, setQuery] = createSignal('');
  const [activeIndex, setActiveIndex] = createSignal(0);

  let inputRef: HTMLInputElement | undefined;
  let dialogRef: HTMLDivElement | undefined;
  let ranCommand = false;
  const optionRefs = new Map<string, HTMLElement>();

  const filtered = createMemo<CommandItem[]>(() => {
    const raw = query();
    const list = props.commands;
    if (!raw.trim()) {
      return list;
    }
    const scored: Array<{ command: CommandItem; score: number; order: number }> = [];
    for (let i = 0; i < list.length; i += 1) {
      const command = list[i]!;
      const score = matchCommand(command, raw);
      if (score >= 0) {
        scored.push({ command, score, order: i });
      }
    }
    scored.sort((a, b) => b.score - a.score || a.order - b.order);
    return scored.map((entry) => entry.command);
  });

  const grouped = createMemo<CommandGroup[]>(() => {
    const items = filtered();
    const map = new Map<string, IndexedCommand[]>();
    const order: string[] = [];

    for (let i = 0; i < items.length; i += 1) {
      const command = items[i]!;
      let bucket = map.get(command.group);
      if (!bucket) {
        bucket = [];
        map.set(command.group, bucket);
        order.push(command.group);
      }
      bucket.push({ command, flatIndex: i });
    }

    return order.map((group) => ({ group, items: map.get(group)! }));
  });

  const activeCommand = createMemo<CommandItem | undefined>(() => {
    const list = filtered();
    if (list.length === 0) {
      return undefined;
    }
    const idx = Math.max(0, Math.min(activeIndex(), list.length - 1));
    return list[idx];
  });

  const activeOptionId = createMemo(() => {
    const cmd = activeCommand();
    return cmd ? `tg-palette-opt-${cmd.id}` : undefined;
  });

  function scrollActiveIntoView(cmd: CommandItem | undefined) {
    if (!cmd) {
      return;
    }
    const el = optionRefs.get(cmd.id);
    if (el && typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ block: 'nearest' });
    }
  }

  function executeCommand(command: CommandItem) {
    ranCommand = true;
    props.onClose();
    command.run();
  }

  createEffect(() => {
    if (!props.open) {
      return;
    }

    ranCommand = false;
    setQuery('');
    setActiveIndex(0);

    const previousFocus =
      typeof document !== 'undefined' && document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;

    queueMicrotask(() => {
      inputRef?.focus();
    });

    onCleanup(() => {
      optionRefs.clear();
      if (
        !ranCommand &&
        previousFocus &&
        previousFocus.isConnected &&
        typeof previousFocus.focus === 'function'
      ) {
        previousFocus.focus();
      }
    });
  });

  // Clamp activeIndex and prune unmounted optionRefs when the filtered list changes.
  createEffect(() => {
    const items = filtered();
    const len = items.length;
    if (len === 0) {
      if (activeIndex() !== 0) {
        setActiveIndex(0);
      }
    } else if (activeIndex() >= len) {
      setActiveIndex(len - 1);
    }
    const activeIds = new Set(items.map((cmd) => cmd.id));
    for (const id of optionRefs.keys()) {
      if (!activeIds.has(id)) {
        optionRefs.delete(id);
      }
    }
  });

  function trapTabFocus(event: KeyboardEvent) {
    if (!dialogRef) {
      return;
    }
    const focusables = Array.from(
      dialogRef.querySelectorAll<HTMLElement>(
        'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'
      )
    ).filter(
      (el) =>
        !el.hasAttribute('disabled') &&
        !el.closest('[hidden]') &&
        el.getAttribute('aria-hidden') !== 'true' &&
        el.style.display !== 'none'
    );
    if (focusables.length === 0) {
      event.preventDefault();
      return;
    }
    const first = focusables[0]!;
    const last = focusables[focusables.length - 1]!;
    const active = document.activeElement as HTMLElement | null;
    if (event.shiftKey) {
      if (!active || !dialogRef.contains(active) || active === first) {
        event.preventDefault();
        last.focus();
      }
    } else if (!active || !dialogRef.contains(active) || active === last) {
      event.preventDefault();
      first.focus();
    }
  }

  function handleKeyDown(event: KeyboardEvent) {
    if (event.isComposing) {
      return;
    }
    if (event.key === 'Tab') {
      trapTabFocus(event);
      return;
    }
    const list = filtered();
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      props.onClose();
      return;
    }
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      if (list.length === 0) {
        return;
      }
      const next = (activeIndex() + 1) % list.length;
      setActiveIndex(next);
      scrollActiveIntoView(list[next]);
      return;
    }
    if (event.key === 'ArrowUp') {
      event.preventDefault();
      if (list.length === 0) {
        return;
      }
      const next = (activeIndex() - 1 + list.length) % list.length;
      setActiveIndex(next);
      scrollActiveIntoView(list[next]);
      return;
    }
    if (event.key === 'Enter') {
      const target = event.target;
      if (target instanceof HTMLElement && target.closest('button')) {
        return;
      }
      const cmd = activeCommand();
      if (cmd) {
        event.preventDefault();
        executeCommand(cmd);
      }
    }
  }

  return (
    <Show when={props.open}>
      <div
        class="fixed inset-0 z-50 flex items-start justify-center bg-black/45 px-4 pt-[clamp(3rem,12vh,7.5rem)] backdrop-blur-sm light:bg-slate-900/20"
        onClick={(e) => {
          if (e.target === e.currentTarget) {
            props.onClose();
          }
        }}
      >
        <div
          ref={dialogRef}
          class="flex max-h-[min(72dvh,560px)] w-full max-w-lg flex-col overflow-hidden rounded-xl border border-border-strong bg-surface/95 backdrop-blur-xl shadow-[0_24px_64px_rgba(0,0,0,0.45)] light:shadow-[0_20px_50px_rgba(15,23,42,0.16)] animate-panel-in"
          role="dialog"
          aria-modal="true"
          aria-label="Command palette"
          onKeyDown={handleKeyDown}
        >
          <div class="flex items-center gap-2.5 border-b border-border bg-surface/80 px-4 py-3">
            <svg
              class="h-4 w-4 shrink-0 text-dim"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              stroke-width="1.8"
              stroke-linecap="round"
              stroke-linejoin="round"
              aria-hidden="true"
            >
              <circle cx="11" cy="11" r="8" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
            <input
              ref={inputRef}
              type="text"
              class="min-w-0 flex-1 bg-transparent py-0.5 text-base sm:text-sm text-ink placeholder:text-dim focus:outline-none"
              role="combobox"
              aria-expanded="true"
              aria-controls="tg-palette-listbox"
              aria-activedescendant={activeOptionId()}
              aria-autocomplete="list"
              aria-label="Search commands"
              placeholder="Type a command or search..."
              autocomplete="off"
              spellcheck={false}
              value={query()}
              onInput={(e) => {
                setQuery(e.currentTarget.value);
                setActiveIndex(0);
              }}
            />
            <button
              type="button"
              class="inline-flex items-center rounded border border-border bg-subtle/80 px-1.5 py-0.5 font-mono text-[10px] font-medium text-muted transition-colors hover:border-border-strong hover:text-ink cursor-pointer"
              aria-label="Close command palette"
              onClick={() => props.onClose()}
            >
              <kbd>Esc</kbd>
            </button>
          </div>

          <div
            id="tg-palette-listbox"
            class="flex flex-1 flex-col gap-1.5 overflow-y-auto p-1.5"
            role="listbox"
            aria-label="Commands"
          >
            <Show
              when={filtered().length > 0}
              fallback={
                <div class="px-4 py-10 text-center text-sm text-muted" role="status">
                  <div class="font-medium text-ink">No matching commands</div>
                  <Show when={query().trim()}>
                    <div class="mt-1 text-xs text-dim">
                      No commands match &ldquo;{query().trim()}&rdquo;
                    </div>
                  </Show>
                </div>
              }
            >
              <For each={grouped()}>
                {(section) => {
                  const headerId = groupHeaderId(section.group);
                  return (
                    <div role="group" aria-labelledby={headerId}>
                      <div
                        id={headerId}
                        class="px-2.5 pt-2 pb-1 text-[11px] font-medium text-dim"
                      >
                        {section.group}
                      </div>
                      <For each={section.items}>
                        {(entry) => {
                          const isSelected = () => activeIndex() === entry.flatIndex;
                          return (
                            <div
                              ref={(el) => {
                                optionRefs.set(entry.command.id, el);
                              }}
                              id={`tg-palette-opt-${entry.command.id}`}
                              role="option"
                              aria-selected={isSelected()}
                              class={`flex cursor-pointer items-center justify-between gap-3 rounded-lg border px-2.5 py-2 transition-colors ${
                                isSelected()
                                  ? 'border-border bg-elevated text-ink'
                                  : 'border-transparent text-muted hover:bg-elevated/50'
                              }`}
                              onMouseEnter={() => setActiveIndex(entry.flatIndex)}
                              onClick={() => executeCommand(entry.command)}
                            >
                              <div class="flex min-w-0 flex-col gap-0.5">
                                <span
                                  class={`truncate text-sm ${
                                    isSelected() ? 'font-medium text-ink' : 'font-normal text-ink/90'
                                  }`}
                                >
                                  {entry.command.label}
                                </span>
                                <Show when={entry.command.hint}>
                                  <span class="truncate text-xs text-dim">
                                    {entry.command.hint}
                                  </span>
                                </Show>
                              </div>

                              <Show when={entry.command.shortcut}>
                                <kbd
                                  class={`inline-flex min-w-[22px] shrink-0 items-center justify-center rounded border border-border bg-subtle/80 px-1.5 py-0.5 font-mono text-[10px] font-medium leading-tight ${
                                    isSelected() ? 'text-ink' : 'text-dim'
                                  }`}
                                >
                                  {entry.command.shortcut}
                                </kbd>
                              </Show>
                            </div>
                          );
                        }}
                      </For>
                    </div>
                  );
                }}
              </For>
            </Show>
          </div>

          <div class="flex flex-wrap items-center justify-between gap-2.5 border-t border-border bg-surface/80 px-4 py-2 text-[11px] text-dim">
            <div class="flex items-center gap-3">
              <span class="inline-flex items-center gap-1.5">
                <kbd class="inline-flex items-center rounded border border-border bg-subtle px-1 py-0.5 font-mono text-[10px] leading-none text-muted">
                  ↑↓
                </kbd>
                <span>Navigate</span>
              </span>
              <span class="inline-flex items-center gap-1.5">
                <kbd class="inline-flex items-center rounded border border-border bg-subtle px-1 py-0.5 font-mono text-[10px] leading-none text-muted">
                  ↵
                </kbd>
                <span>Run</span>
              </span>
              <span class="inline-flex items-center gap-1.5">
                <kbd class="inline-flex items-center rounded border border-border bg-subtle px-1 py-0.5 font-mono text-[10px] leading-none text-muted">
                  Esc
                </kbd>
                <span>Close</span>
              </span>
            </div>
            <span class="font-mono tabular-nums text-dim">
              {filtered().length} {filtered().length === 1 ? 'command' : 'commands'}
            </span>
          </div>
        </div>
      </div>
    </Show>
  );
}

export default CommandPalette;
