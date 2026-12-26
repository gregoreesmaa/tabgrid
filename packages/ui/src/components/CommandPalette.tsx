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
    return 600 + (atWordStart ? 200 : 0) - Math.min(subIndex * 2, 120) - Math.min(haystack.length, 60);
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

  // Clamp activeIndex if the filtered command list shrinks dynamically.
  createEffect(() => {
    const len = filtered().length;
    if (len === 0) {
      if (activeIndex() !== 0) {
        setActiveIndex(0);
      }
    } else if (activeIndex() >= len) {
      setActiveIndex(len - 1);
    }
  });

  function handleKeyDown(event: KeyboardEvent) {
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
        class="modal-backdrop tg-palette-backdrop"
        style={{
          'align-items': 'start',
          'padding-top': 'clamp(48px, 12vh, 120px)'
        }}
        onClick={(e) => {
          if (e.target === e.currentTarget) {
            props.onClose();
          }
        }}
      >
        <div
          class="tg-palette"
          role="dialog"
          aria-modal="true"
          aria-label="Command palette"
          onKeyDown={handleKeyDown}
          style={{
            width: 'min(620px, 100%)',
            'max-height': 'min(72dvh, 560px)',
            display: 'flex',
            'flex-direction': 'column',
            overflow: 'hidden',
            background: 'var(--bg-surface)',
            border: '1px solid var(--border-strong)',
            'border-radius': 'var(--radius-lg)',
            'box-shadow': 'var(--shadow-lg)',
            animation: 'tg-modal-in var(--dur-base) var(--ease-out-expo) both'
          }}
        >
          <div
            class="tg-palette-search"
            style={{
              display: 'flex',
              'align-items': 'center',
              gap: '10px',
              padding: '12px 16px',
              'border-bottom': '1px solid var(--border-subtle)',
              background: 'var(--bg-elevated)'
            }}
          >
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              stroke-width="2"
              stroke-linecap="round"
              stroke-linejoin="round"
              aria-hidden="true"
              style={{ color: 'var(--text-dim)', 'flex-shrink': '0' }}
            >
              <circle cx="11" cy="11" r="8" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
            <input
              ref={inputRef}
              type="text"
              class="tg-palette-input"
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
              style={{
                flex: '1',
                'min-width': '0',
                border: '0',
                outline: 'none',
                background: 'transparent',
                color: 'var(--text-primary)',
                'font-size': 'var(--text-md)',
                'line-height': '1.4',
                padding: '4px 0'
              }}
            />
            <button
              type="button"
              class="btn btn-sm"
              aria-label="Close command palette"
              onClick={() => props.onClose()}
              style={{
                padding: '2px 7px',
                'min-height': '24px',
                'font-size': 'var(--text-xs)',
                color: 'var(--text-muted)'
              }}
            >
              <kbd class="tg-kbd">Esc</kbd>
            </button>
          </div>

          <div
            id="tg-palette-listbox"
            class="tg-palette-list"
            role="listbox"
            aria-label="Commands"
            style={{
              flex: '1',
              'overflow-y': 'auto',
              padding: '8px',
              display: 'flex',
              'flex-direction': 'column',
              gap: '6px'
            }}
          >
            <Show
              when={filtered().length > 0}
              fallback={
                <div
                  class="tg-palette-empty"
                  role="status"
                  style={{
                    padding: '32px 16px',
                    'text-align': 'center',
                    color: 'var(--text-muted)',
                    'font-size': 'var(--text-sm)'
                  }}
                >
                  <div style={{ 'font-weight': '600', color: 'var(--text-primary)' }}>
                    No matching commands
                  </div>
                  <Show when={query().trim()}>
                    <div style={{ 'margin-top': '4px', color: 'var(--text-dim)' }}>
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
                    <div class="tg-palette-group" role="group" aria-labelledby={headerId}>
                      <div
                        id={headerId}
                        class="tg-palette-group-label"
                        style={{
                          padding: '6px 10px 4px',
                          'font-size': '0.68rem',
                          'font-weight': '700',
                          'text-transform': 'uppercase',
                          'letter-spacing': '0.08em',
                          color: 'var(--text-dim)'
                        }}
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
                              class={`tg-palette-item${isSelected() ? ' is-selected' : ''}`}
                              onMouseEnter={() => setActiveIndex(entry.flatIndex)}
                              onClick={() => executeCommand(entry.command)}
                              style={{
                                display: 'flex',
                                'align-items': 'center',
                                'justify-content': 'space-between',
                                gap: '12px',
                                padding: '9px 12px',
                                'border-radius': 'var(--radius-sm)',
                                cursor: 'pointer',
                                background: isSelected()
                                  ? 'var(--accent-primary-soft)'
                                  : 'transparent',
                                color: isSelected()
                                  ? 'var(--text-primary)'
                                  : 'var(--text-muted)',
                                border: isSelected()
                                  ? '1px solid var(--accent-primary-border)'
                                  : '1px solid transparent',
                                transition:
                                  'background var(--dur-fast) var(--ease-out-expo), border-color var(--dur-fast) var(--ease-out-expo), color var(--dur-fast) var(--ease-out-expo)'
                              }}
                            >
                              <div
                                style={{
                                  display: 'flex',
                                  'flex-direction': 'column',
                                  'min-width': '0',
                                  gap: '1px'
                                }}
                              >
                                <span
                                  style={{
                                    'font-size': 'var(--text-sm)',
                                    'font-weight': isSelected() ? '600' : '500',
                                    color: 'var(--text-primary)',
                                    overflow: 'hidden',
                                    'text-overflow': 'ellipsis',
                                    'white-space': 'nowrap'
                                  }}
                                >
                                  {entry.command.label}
                                </span>
                                <Show when={entry.command.hint}>
                                  <span
                                    style={{
                                      'font-size': 'var(--text-xs)',
                                      color: 'var(--text-dim)',
                                      overflow: 'hidden',
                                      'text-overflow': 'ellipsis',
                                      'white-space': 'nowrap'
                                    }}
                                  >
                                    {entry.command.hint}
                                  </span>
                                </Show>
                              </div>

                              <Show when={entry.command.shortcut}>
                                <kbd
                                  class="tg-kbd"
                                  style={{
                                    'flex-shrink': '0',
                                    display: 'inline-flex',
                                    'align-items': 'center',
                                    'justify-content': 'center',
                                    'min-width': '22px',
                                    padding: '2px 6px',
                                    'border-radius': 'var(--radius-xs)',
                                    border: '1px solid var(--border-strong)',
                                    background: 'var(--bg-recessed)',
                                    color: isSelected()
                                      ? 'var(--accent-primary)'
                                      : 'var(--text-dim)',
                                    'font-family': 'var(--font-mono)',
                                    'font-size': '0.68rem',
                                    'font-weight': '600',
                                    'line-height': '1.2',
                                    'box-shadow': '0 1px 0 var(--border-subtle)'
                                  }}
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

          <div
            class="tg-palette-footer"
            style={{
              display: 'flex',
              'flex-wrap': 'wrap',
              'align-items': 'center',
              'justify-content': 'space-between',
              gap: '10px',
              padding: '8px 14px',
              'border-top': '1px solid var(--border-subtle)',
              background: 'var(--bg-recessed)',
              'font-size': 'var(--text-xs)',
              color: 'var(--text-dim)'
            }}
          >
            <div style={{ display: 'flex', 'align-items': 'center', gap: '12px' }}>
              <span style={{ display: 'inline-flex', 'align-items': 'center', gap: '5px' }}>
                <kbd
                  class="tg-kbd"
                  style={{
                    padding: '1px 5px',
                    'border-radius': 'var(--radius-xs)',
                    border: '1px solid var(--border-subtle)',
                    background: 'var(--bg-surface)',
                    'font-family': 'var(--font-mono)',
                    'font-size': '0.66rem'
                  }}
                >
                  ↑↓
                </kbd>
                Navigate
              </span>
              <span style={{ display: 'inline-flex', 'align-items': 'center', gap: '5px' }}>
                <kbd
                  class="tg-kbd"
                  style={{
                    padding: '1px 5px',
                    'border-radius': 'var(--radius-xs)',
                    border: '1px solid var(--border-subtle)',
                    background: 'var(--bg-surface)',
                    'font-family': 'var(--font-mono)',
                    'font-size': '0.66rem'
                  }}
                >
                  ↵
                </kbd>
                Run
              </span>
              <span style={{ display: 'inline-flex', 'align-items': 'center', gap: '5px' }}>
                <kbd
                  class="tg-kbd"
                  style={{
                    padding: '1px 5px',
                    'border-radius': 'var(--radius-xs)',
                    border: '1px solid var(--border-subtle)',
                    background: 'var(--bg-surface)',
                    'font-family': 'var(--font-mono)',
                    'font-size': '0.66rem'
                  }}
                >
                  Esc
                </kbd>
                Close
              </span>
            </div>
            <span class="mono" style={{ color: 'var(--text-dim)' }}>
              {filtered().length} {filtered().length === 1 ? 'command' : 'commands'}
            </span>
          </div>
        </div>
      </div>
    </Show>
  );
}

export default CommandPalette;
