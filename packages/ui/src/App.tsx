import { Show, createMemo, createSignal, createUniqueId, onCleanup, onMount, type JSX } from 'solid-js';
import { ActivityFeed } from './components/ActivityFeed';
import { CommandPalette, type CommandItem } from './components/CommandPalette';
import { EnqueueModal } from './components/EnqueueModal';
import { FleetPanel } from './components/FleetPanel';
import { HardwareGrid } from './components/HardwareGrid';
import { JobsPanel } from './components/JobsPanel';
import { ObservabilityPanel } from './components/ObservabilityPanel';
import { TerminalJoinCard, buildTerminalJoinCommand, isMacPlatform } from './components/TerminalJoinCard';
import { ToastHost } from './components/ToastHost';
import { VolunteerHero } from './components/VolunteerHero';
import { createGridStore } from './state/gridStore';
import { deduplicateFleetWorkers, getNativeGpuBackend, hasNativeGpu } from './utils/format';

type ActiveTab = 'device' | 'fleet' | 'jobs' | 'metrics';
const TAB_ORDER: ActiveTab[] = ['device', 'fleet', 'jobs', 'metrics'];

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false;
  }
  const tag = target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
    return true;
  }
  if (target.isContentEditable) {
    return true;
  }
  return Boolean(target.closest('[contenteditable="true"], [contenteditable=""]'));
}

async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall through to execCommand fallback.
  }
  if (typeof document === 'undefined' || !document.body) {
    return false;
  }
  const textarea = document.createElement('textarea');
  textarea.value = text;
  textarea.setAttribute('readonly', '');
  textarea.style.position = 'fixed';
  textarea.style.top = '-9999px';
  textarea.style.left = '-9999px';
  textarea.style.opacity = '0';
  document.body.appendChild(textarea);
  textarea.select();
  textarea.setSelectionRange(0, text.length);
  try {
    return typeof document.execCommand === 'function' ? document.execCommand('copy') : false;
  } catch {
    return false;
  } finally {
    document.body.removeChild(textarea);
  }
}

function isApplePlatform(): boolean {
  if (typeof navigator === 'undefined') {
    return false;
  }
  const nav = navigator as Navigator & {
    userAgentData?: { platform?: string };
  };
  const platform = nav.userAgentData?.platform || nav.platform || nav.userAgent || '';
  return /mac|iphone|ipad|ipod/i.test(platform);
}

function DrawerChevron(props: { open?: boolean }) {
  return (
    <svg
      class={`h-4 w-4 shrink-0 text-dim transition-transform duration-200 ease-out ${
        props.open ? 'rotate-90' : 'group-open:rotate-90'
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
  );
}

const DRAWER_COLLAPSE_MS = 440;

interface CollapsibleDrawerProps {
  label: string;
  meta: JSX.Element;
  children: JSX.Element;
}

function CollapsibleDrawer(props: CollapsibleDrawerProps) {
  const [mountedOpen, setMountedOpen] = createSignal(false);
  const [expanded, setExpanded] = createSignal(false);
  const contentId = `${createUniqueId()}-drawer-content`;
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
        }, DRAWER_COLLAPSE_MS);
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
    <details
      class="group overflow-hidden rounded-xl border border-border bg-surface/50 transition-colors duration-200 hover:border-border-strong open:border-border-strong open:bg-surface/75"
      open={mountedOpen()}
      onToggle={handleToggle}
    >
      <summary
        class="flex cursor-pointer list-none items-center justify-between gap-3 px-4 py-3 text-sm font-medium text-ink select-none [&::-webkit-details-marker]:hidden"
        aria-expanded={expanded()}
        aria-controls={contentId}
        onClick={handleSummaryClick}
      >
        <span class="flex items-center gap-2.5">
          <DrawerChevron open={expanded()} />
          <span>{props.label}</span>
        </span>
        <span class="text-xs font-normal tabular-nums text-dim">{props.meta}</span>
      </summary>
      <div
        id={contentId}
        class="tg-collapse"
        data-open={expanded() ? 'true' : 'false'}
        aria-hidden={!expanded()}
        {...({ 'attr:inert': !expanded() ? '' : undefined } as Record<string, string | undefined>)}
      >
        <div class="tg-collapse-inner">
          <div
            class={`border-t p-3.5 transition-colors duration-200 ${
              expanded() ? 'border-border' : 'border-transparent'
            }`}
          >
            {props.children}
          </div>
        </div>
      </div>
    </details>
  );
}

export function App() {
  const store = createGridStore();
  const [activeTab, setActiveTab] = createSignal<ActiveTab>('device');
  const [enqueueOpen, setEnqueueOpen] = createSignal(false);
  const [enqueueSubmitting, setEnqueueSubmitting] = createSignal(false);
  const [paletteOpen, setPaletteOpen] = createSignal(false);

  function selectTab(tab: ActiveTab) {
    setActiveTab(tab);
    if (tab === 'metrics') {
      void store.fetchMetrics();
      void store.fetchDiagnostics();
    }
  }

  function handleTabListKeyDown(event: KeyboardEvent) {
    const currentTarget = event.currentTarget as HTMLElement | null;
    if (!currentTarget) {
      return;
    }
    const idx = TAB_ORDER.indexOf(activeTab());
    let nextIdx = -1;
    if (event.key === 'ArrowRight') {
      nextIdx = (idx + 1) % TAB_ORDER.length;
    } else if (event.key === 'ArrowLeft') {
      nextIdx = (idx - 1 + TAB_ORDER.length) % TAB_ORDER.length;
    } else if (event.key === 'Home') {
      nextIdx = 0;
    } else if (event.key === 'End') {
      nextIdx = TAB_ORDER.length - 1;
    } else {
      return;
    }
    event.preventDefault();
    const nextTab = TAB_ORDER[nextIdx]!;
    selectTab(nextTab);
    const buttons = currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]');
    buttons[nextIdx]?.focus();
  }

  onMount(() => {
    void store.init();

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.isComposing) {
        return;
      }

      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        if (enqueueOpen() && enqueueSubmitting()) {
          return;
        }
        setPaletteOpen((prev) => {
          const next = !prev;
          if (next) {
            setEnqueueOpen(false);
          }
          return next;
        });
        return;
      }

      if (event.key === 'Escape') {
        if (paletteOpen()) {
          event.preventDefault();
          setPaletteOpen(false);
          return;
        }
        if (enqueueOpen()) {
          if (!enqueueSubmitting()) {
            event.preventDefault();
            setEnqueueOpen(false);
          }
          return;
        }
      }

      if (
        paletteOpen() ||
        enqueueOpen() ||
        event.metaKey ||
        event.ctrlKey ||
        event.altKey ||
        isEditableTarget(event.target)
      ) {
        return;
      }

      switch (event.key) {
        case '1':
          event.preventDefault();
          selectTab('device');
          break;
        case '2':
          event.preventDefault();
          selectTab('fleet');
          break;
        case '3':
          event.preventDefault();
          selectTab('jobs');
          break;
        case '4':
          event.preventDefault();
          selectTab('metrics');
          break;
        case '?':
          event.preventDefault();
          setPaletteOpen(true);
          break;
        default:
          break;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    onCleanup(() => {
      window.removeEventListener('keydown', onKeyDown);
    });
  });

  onCleanup(() => {
    void store.dispose();
  });

  const fleetWorkers = createMemo(() => deduplicateFleetWorkers(store.workers()));

  const onlineWorkerCount = () =>
    fleetWorkers().filter((worker) => worker.status !== 'offline').length;

  const activeJobCount = () =>
    store.jobs().filter((job) => job.status === 'pending' || job.status === 'running').length;

  const hardwareSummary = createMemo(() => {
    const caps = store.capabilities();
    if (store.probing()) {
      return 'Probing...';
    }
    if (!caps) {
      return 'Probe failed';
    }
    const accel = caps.webgpu
      ? 'WebGPU'
      : hasNativeGpu(caps)
        ? (getNativeGpuBackend(caps) ?? 'Native GPU')
        : caps.wasmSimd
          ? 'WASM SIMD'
          : 'CPU';
    const parts: string[] = [accel];
    if (caps.cores > 0) {
      parts.push(`${caps.cores} ${caps.cores === 1 ? 'core' : 'cores'}`);
    }
    return parts.join(' · ');
  });

  const activitySummary = createMemo(() => {
    const count = store.activity().length;
    return `${count} ${count === 1 ? 'event' : 'events'}`;
  });

  async function copyJoinCommand(
    platform: 'posix' | 'powershell',
    label: string,
    options?: { isMac?: boolean }
  ) {
    const cmd = buildTerminalJoinCommand(platform, store.coordinatorUrl(), {
      deviceName: store.deviceName(),
      ...(options?.isMac !== undefined ? { isMac: options.isMac } : {})
    });
    const copied = await copyTextToClipboard(cmd);
    if (copied) {
      store.pushToast('info', `Copied ${label} join command to clipboard`);
    } else {
      store.pushToast('warn', `Could not access clipboard. Run: ${cmd}`);
    }
  }

  const commands = createMemo<CommandItem[]>(() => {
    const status = store.nodeStatus();
    const volunteerCommands: CommandItem[] = [];

    if (status === 'idle' || status === 'error') {
      volunteerCommands.push({
        id: 'volunteer-subscribe',
        label: 'Subscribe to Tasks',
        group: 'Volunteer Actions',
        hint: 'Connect this device to the coordinator and begin executing tasks',
        keywords: ['start', 'join', 'connect', 'worker', 'volunteer'],
        run: () => {
          void store.subscribe();
        }
      });
    } else if (status === 'online' || status === 'busy') {
      volunteerCommands.push(
        {
          id: 'volunteer-pause',
          label: 'Pause',
          group: 'Volunteer Actions',
          hint: 'Stop claiming new tasks while finishing active work',
          keywords: ['pause', 'hold', 'suspend', 'worker'],
          run: () => {
            store.pause();
          }
        },
        {
          id: 'volunteer-drain',
          label: 'Drain & Stop',
          group: 'Volunteer Actions',
          hint: 'Finish in-flight tasks and disconnect cleanly',
          keywords: ['drain', 'stop', 'disconnect', 'quit', 'leave'],
          run: () => {
            void store.drain();
          }
        }
      );
    } else if (status === 'paused') {
      volunteerCommands.push(
        {
          id: 'volunteer-resume',
          label: 'Resume',
          group: 'Volunteer Actions',
          hint: 'Resume claiming and executing tasks from the queue',
          keywords: ['resume', 'unpause', 'continue', 'start', 'worker'],
          run: () => {
            void store.resume();
          }
        },
        {
          id: 'volunteer-stop',
          label: 'Force Stop',
          group: 'Volunteer Actions',
          hint: 'Abort paused volunteer session and disconnect immediately',
          keywords: ['stop', 'force', 'abort', 'disconnect', 'leave'],
          run: () => {
            void store.stop();
          }
        }
      );
    } else if (status === 'draining' || status === 'reconnecting') {
      volunteerCommands.push({
        id: 'volunteer-stop',
        label: 'Force Stop',
        group: 'Volunteer Actions',
        hint:
          status === 'reconnecting'
            ? 'Abort reconnection attempts and disconnect'
            : 'Abort draining and disconnect immediately',
        keywords: ['stop', 'force', 'abort', 'disconnect'],
        run: () => {
          void store.stop();
        }
      });
    } else {
      volunteerCommands.push({
        id: 'volunteer-stop',
        label: 'Force Stop',
        group: 'Volunteer Actions',
        hint: 'Cancel connection and stop volunteer worker',
        keywords: ['stop', 'force', 'cancel', 'disconnect'],
        run: () => {
          void store.stop();
        }
      });
    }

    volunteerCommands.push({
      id: 'volunteer-benchmark',
      label: 'Re-run Hardware Benchmark',
      group: 'Volunteer Actions',
      hint: 'Re-probe GPU, CPU, memory, and GFLOPS capabilities',
      keywords: ['probe', 'benchmark', 'flops', 'gpu', 'hardware', 'reprobe'],
      run: () => {
        void store.reprobeCapabilities(true);
      }
    });

    const nextTheme = store.theme() === 'dark' ? 'light' : 'dark';

    return [
      {
        id: 'nav-device',
        label: 'Go to This Device',
        group: 'Navigation',
        shortcut: '1',
        keywords: ['device', 'local', 'volunteer', 'home', 'hardware', 'tab'],
        run: () => selectTab('device')
      },
      {
        id: 'nav-fleet',
        label: 'Go to Fleet',
        group: 'Navigation',
        shortcut: '2',
        hint: `${onlineWorkerCount()} online`,
        keywords: ['fleet', 'workers', 'nodes', 'cluster', 'devices', 'tab'],
        run: () => selectTab('fleet')
      },
      {
        id: 'nav-jobs',
        label: 'Go to Jobs & Queue',
        group: 'Navigation',
        shortcut: '3',
        hint: `${activeJobCount()} active`,
        keywords: ['jobs', 'queue', 'tasks', 'demo', 'tab'],
        run: () => selectTab('jobs')
      },
      {
        id: 'nav-metrics',
        label: 'Go to History & Metrics',
        group: 'Navigation',
        shortcut: '4',
        keywords: ['metrics', 'history', 'observability', 'stats', 'charts', 'tab'],
        run: () => selectTab('metrics')
      },
      ...volunteerCommands,
      {
        id: 'job-mandelbrot',
        label: 'Launch Mandelbrot Demo',
        group: 'Jobs & Queue',
        hint: 'Dispatch an 8-tile distributed Mandelbrot mosaic job',
        keywords: ['mandelbrot', 'fractal', 'demo', 'launch', 'mosaic'],
        run: () => {
          selectTab('jobs');
          void store.launchDemoJob('mandelbrot');
        }
      },
      {
        id: 'job-matmul',
        label: 'Launch MatMul Demo',
        group: 'Jobs & Queue',
        hint: 'Dispatch a distributed matrix multiplication benchmark job',
        keywords: ['matmul', 'matrix', 'multiply', 'demo', 'launch', 'benchmark'],
        run: () => {
          selectTab('jobs');
          void store.launchDemoJob('matmul');
        }
      },
      {
        id: 'job-enqueue-json',
        label: 'Enqueue Custom JSON Job',
        group: 'Jobs & Queue',
        hint: 'Open the JobSpec JSON editor and file dropzone',
        keywords: ['enqueue', 'json', 'custom', 'upload', 'jobspec', 'create'],
        run: () => {
          setEnqueueOpen(true);
        }
      },
      {
        id: 'join-copy-posix',
        label: 'Copy macOS / Linux Join Command',
        group: 'Terminal Join',
        hint: buildTerminalJoinCommand('posix', store.coordinatorUrl(), {
          deviceName: store.deviceName()
        }),
        keywords: ['copy', 'terminal', 'mac', 'macos', 'linux', 'posix', 'sh', 'curl', 'bash', 'caffeinate'],
        run: () => {
          void copyJoinCommand('posix', 'macOS / Linux');
        }
      },
      ...(isMacPlatform()
        ? [
            {
              id: 'join-copy-linux',
              label: 'Copy Linux Join Command (no caffeinate)',
              group: 'Terminal Join',
              hint: buildTerminalJoinCommand('posix', store.coordinatorUrl(), {
                deviceName: store.deviceName(),
                isMac: false
              }),
              keywords: ['copy', 'terminal', 'linux', 'posix', 'sh', 'curl', 'bash'],
              run: () => {
                void copyJoinCommand('posix', 'Linux', { isMac: false });
              }
            }
          ]
        : [
            {
              id: 'join-copy-macos',
              label: 'Copy macOS Join Command (caffeinate)',
              group: 'Terminal Join',
              hint: buildTerminalJoinCommand('posix', store.coordinatorUrl(), {
                deviceName: store.deviceName(),
                isMac: true
              }),
              keywords: ['copy', 'terminal', 'mac', 'macos', 'caffeinate', 'sleep', 'm3'],
              run: () => {
                void copyJoinCommand('posix', 'macOS (caffeinate)', { isMac: true });
              }
            }
          ]),
      {
        id: 'join-copy-powershell',
        label: 'Copy PowerShell Join Command',
        group: 'Terminal Join',
        hint: buildTerminalJoinCommand('powershell', store.coordinatorUrl(), {
          deviceName: store.deviceName()
        }),
        keywords: ['copy', 'terminal', 'windows', 'powershell', 'ps1', 'irm', 'iex'],
        run: () => {
          void copyJoinCommand('powershell', 'PowerShell');
        }
      },
      {
        id: 'theme-toggle',
        label: 'Toggle Dark / Light Theme',
        group: 'Appearance',
        hint: `Switch to ${nextTheme} mode`,
        keywords: ['theme', 'dark', 'light', 'mode', 'color', 'appearance'],
        run: () => {
          store.toggleTheme();
        }
      }
    ];
  });

  const paletteShortcutLabel = isApplePlatform() ? '⌘K' : 'Ctrl K';

  const tabClass = (tab: ActiveTab, mobile = false) =>
    `inline-flex items-center justify-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer sm:px-3 ${
      mobile ? 'min-h-[44px] ' : ''
    }${
      activeTab() === tab
        ? 'bg-elevated text-ink ring-1 ring-border-strong'
        : 'text-muted hover:text-ink'
    }`;

  const renderTabButtons = () => (
    <>
      <button
        id="tab-device"
        type="button"
        role="tab"
        tabIndex={activeTab() === 'device' ? 0 : -1}
        aria-selected={activeTab() === 'device'}
        aria-controls="panel-device"
        class={tabClass('device')}
        onClick={() => selectTab('device')}
      >
        <span class="sm:hidden">Device</span>
        <span class="hidden sm:inline">This Device</span>
      </button>
      <button
        id="tab-fleet"
        type="button"
        role="tab"
        tabIndex={activeTab() === 'fleet' ? 0 : -1}
        aria-selected={activeTab() === 'fleet'}
        aria-controls="panel-fleet"
        class={tabClass('fleet')}
        onClick={() => selectTab('fleet')}
      >
        <span>Fleet</span>
        <span class="font-mono text-[11px] tabular-nums text-dim">{onlineWorkerCount()}</span>
      </button>
      <button
        id="tab-jobs"
        type="button"
        role="tab"
        tabIndex={activeTab() === 'jobs' ? 0 : -1}
        aria-selected={activeTab() === 'jobs'}
        aria-controls="panel-jobs"
        class={tabClass('jobs')}
        onClick={() => selectTab('jobs')}
      >
        <span>Jobs</span>
        <span class="font-mono text-[11px] tabular-nums text-dim">{activeJobCount()}</span>
      </button>
      <button
        id="tab-metrics"
        type="button"
        role="tab"
        tabIndex={activeTab() === 'metrics' ? 0 : -1}
        aria-selected={activeTab() === 'metrics'}
        aria-controls="panel-metrics"
        class={tabClass('metrics')}
        onClick={() => selectTab('metrics')}
      >
        <span class="sm:hidden">Metrics</span>
        <span class="hidden sm:inline">History &amp; Metrics</span>
      </button>
    </>
  );

  return (
    <div class="min-h-dvh flex flex-col">
      <a
        href="#main-content"
        class="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-lg focus:border focus:border-accent focus:bg-surface focus:px-3 focus:py-2 focus:text-xs focus:font-semibold focus:text-ink focus:shadow-md"
      >
        Skip to main content
      </a>
      <header class="sticky top-0 z-30 pt-[env(safe-area-inset-top)]">
        <div
          aria-hidden="true"
          class="pointer-events-none absolute inset-0 -z-10 border-b border-border bg-canvas/85 backdrop-blur-md"
        />
        <div class="mx-auto flex h-14 max-w-5xl items-center justify-between gap-3 px-4 sm:px-6">
          <div class="flex items-center gap-2">
            <h1 class="text-sm font-semibold tracking-tight text-ink">TabGrid</h1>
            <span
              class={`inline-flex h-1.5 w-1.5 shrink-0 rounded-full ${
                store.sseConnected() ? 'bg-ok/85' : 'bg-warn/85'
              }`}
              role="status"
              title={store.sseConnected() ? 'Coordinator live' : 'Connecting...'}
            >
              <span class="sr-only">
                {store.sseConnected() ? 'Coordinator live' : 'Connecting...'}
              </span>
            </span>
          </div>

          <nav
            role="tablist"
            aria-label="TabGrid Views"
            class="hidden sm:flex sm:items-center sm:gap-0.5 sm:rounded-lg sm:border sm:border-border sm:bg-surface/60 sm:p-0.5"
            onKeyDown={handleTabListKeyDown}
          >
            {renderTabButtons()}
          </nav>

          <div class="flex items-center gap-1.5">
            <button
              type="button"
              class="hidden sm:inline-flex h-8 items-center gap-1.5 rounded-md border border-transparent px-1.5 text-xs font-medium text-muted transition-colors hover:border-border hover:bg-surface/80 hover:text-ink cursor-pointer"
              aria-label="Open command palette"
              aria-haspopup="dialog"
              aria-expanded={paletteOpen()}
              onClick={() => {
                setEnqueueOpen(false);
                setPaletteOpen(true);
              }}
            >
              <kbd class="inline-flex items-center rounded border border-border bg-surface px-1.5 py-0.5 font-mono text-[11px] leading-none text-dim">
                {paletteShortcutLabel}
              </kbd>
            </button>
            <button
              type="button"
              class="inline-flex h-8 w-8 items-center justify-center rounded-md border border-transparent text-muted transition-colors hover:border-border hover:bg-surface/80 hover:text-ink cursor-pointer"
              aria-label={`Switch to ${store.theme() === 'dark' ? 'light' : 'dark'} theme`}
              aria-pressed={store.theme() === 'light'}
              onClick={() => store.toggleTheme()}
            >
              <Show
                when={store.theme() === 'dark'}
                fallback={
                  <svg
                    class="h-4 w-4"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    stroke-width="1.8"
                    stroke-linecap="round"
                    stroke-linejoin="round"
                    aria-hidden="true"
                  >
                    <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
                  </svg>
                }
              >
                <svg
                  class="h-4 w-4"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  stroke-width="1.8"
                  stroke-linecap="round"
                  stroke-linejoin="round"
                  aria-hidden="true"
                >
                  <circle cx="12" cy="12" r="4" />
                  <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
                </svg>
              </Show>
            </button>
          </div>
        </div>
      </header>

      <main id="main-content" class="flex-1 px-4 pt-6 pb-[calc(5.25rem+env(safe-area-inset-bottom))] sm:px-6 sm:pt-8 sm:pb-8">
        <div
          id="panel-device"
          role="tabpanel"
          aria-labelledby="tab-device"
          hidden={activeTab() !== 'device'}
          class="tg-tab-panel mx-auto flex w-full max-w-2xl flex-col gap-5"
        >
          <VolunteerHero
            status={store.nodeStatus()}
            workerId={store.workerId()}
            deviceName={store.deviceName()}
            concurrency={store.concurrency()}
            wakeLockEnabled={store.wakeLockEnabled()}
            wakeLockSupported={store.wakeLockSupported}
            wakeLockActive={store.wakeLockActive()}
            wakeLockNeedsGesture={store.wakeLockNeedsGesture()}
            tagsInput={store.tagsInput()}
            coordinatorUrl={store.coordinatorUrl()}
            authToken={store.authToken()}
            httpsUrl={store.serverHttpsUrl()}
            hasJobs={store.jobs().length > 0}
            demoBusy={store.jobActionBusy()}
            activeTasks={store.activeTasks()}
            recentRuns={store.recentLocalRuns()}
            completedCount={store.completedCount()}
            failedCount={store.failedCount()}
            avgDurationMs={store.avgDurationMs()}
            errorMessage={store.errorMessage()}
            capabilities={store.capabilities()}
            throughputSamples={store.telemetrySamples()}
            reconnectAttempts={store.reconnectAttempts()}
            lastTelemetry={store.lastTelemetry()}
            lastGoal={store.lastGoal()}
            onDeviceNameChange={store.setDeviceName}
            onConcurrencyChange={store.setConcurrency}
            onWakeLockToggle={store.setWakeLockEnabled}
            onWakeLockGesture={store.retryWakeLockFromGesture}
            onTagsInputChange={store.setTagsInput}
            onCoordinatorUrlApply={(url) => void store.applyCoordinatorUrl(url)}
            onAuthTokenApply={(token) => void store.applyAuthToken(token)}
            onRunDemo={() =>
              void store.launchDemoJob('mandelbrot', { autoSubscribeIfIdle: true })
            }
            onSubscribe={() => void store.subscribe()}
            onPause={store.pause}
            onResume={() => void store.resume()}
            onDrain={() => void store.drain()}
            onStop={() => void store.stop()}
          />

          <div class="flex flex-col gap-2">
            <CollapsibleDrawer label="Device Hardware" meta={hardwareSummary()}>
              <HardwareGrid
                capabilities={store.capabilities()}
                probing={store.probing()}
                benchmarking={store.benchmarking()}
                httpsUrl={store.serverHttpsUrl()}
                onRebenchmark={() => void store.reprobeCapabilities(true)}
              />
            </CollapsibleDrawer>

            <CollapsibleDrawer label="Join via Terminal" meta="No clone">
              <TerminalJoinCard
                coordinatorUrl={store.coordinatorUrl()}
                deviceName={store.deviceName()}
                onCopied={() =>
                  store.pushToast('info', 'Copied terminal join command to clipboard')
                }
              />
            </CollapsibleDrawer>

            <CollapsibleDrawer label="Activity Log" meta={activitySummary()}>
              <ActivityFeed entries={store.activity()} onClear={store.clearActivity} />
            </CollapsibleDrawer>
          </div>
        </div>

        <div
          id="panel-fleet"
          role="tabpanel"
          aria-labelledby="tab-fleet"
          hidden={activeTab() !== 'fleet'}
          class="tg-tab-panel mx-auto flex w-full max-w-5xl flex-col gap-5"
        >
          <FleetPanel
            workers={fleetWorkers()}
            localWorkerId={store.workerId()}
            connected={store.sseConnected()}
            coordinatorUrl={store.coordinatorUrl()}
            authToken={store.authToken()}
            onRemoveOfflineWorker={store.removeOfflineWorker}
            onPruneOfflineWorkers={store.pruneOfflineWorkers}
            onDrainWorker={(id, whenIdle) => store.drainWorker(id, whenIdle)}
            onHardReloadWorker={(id) => store.hardReloadWorker(id)}
          />

          <CollapsibleDrawer label="Join via Terminal" meta="No clone">
            <TerminalJoinCard
              coordinatorUrl={store.coordinatorUrl()}
              deviceName={store.deviceName()}
              onCopied={() =>
                store.pushToast('info', 'Copied terminal join command to clipboard')
              }
            />
          </CollapsibleDrawer>
        </div>

        <div
          id="panel-jobs"
          role="tabpanel"
          aria-labelledby="tab-jobs"
          hidden={activeTab() !== 'jobs'}
          class="tg-tab-panel mx-auto flex w-full max-w-5xl flex-col gap-5"
        >
          <JobsPanel
            jobs={store.jobs()}
            busyAction={store.jobActionBusy()}
            onlineWorkerCount={onlineWorkerCount()}
            coordinatorUrl={store.coordinatorUrl()}
            authToken={store.authToken()}
            mlMetricsHistory={store.mlMetricsHistory()}
            onLaunchDemo={(kind) => void store.launchDemoJob(kind)}
            onOpenEnqueueModal={() => setEnqueueOpen(true)}
            onCancelJob={(jobId) => void store.cancelJob(jobId)}
            onPruneCompletedJobs={() => store.pruneCompletedJobs()}
            onCancelTask={(taskId, jobId) => store.cancelTask(taskId, jobId)}
            onRetryTask={(taskId, jobId) => store.retryTask(taskId, jobId)}
            onFetchJobResults={store.fetchJobResults}
          />
        </div>

        <div
          id="panel-metrics"
          role="tabpanel"
          aria-labelledby="tab-metrics"
          hidden={activeTab() !== 'metrics'}
          class="tg-tab-panel mx-auto flex w-full max-w-5xl flex-col gap-5"
        >
          <ObservabilityPanel
            metrics={store.metrics()}
            loading={store.metricsLoading()}
            error={store.metricsError()}
            range={store.metricsRange()}
            selectedWorkerId={store.selectedMetricsWorkerId() ?? ''}
            onRangeChange={store.setMetricsRange}
            onSelectWorker={(id) => store.setSelectedMetricsWorkerId(id || null)}
            onRefresh={() => {
              void store.fetchMetrics();
              void store.fetchDiagnostics();
            }}
            diagnostics={store.diagnostics()}
          />
        </div>
      </main>

      <nav
        role="tablist"
        aria-label="TabGrid Mobile Views"
        class="fixed inset-x-0 bottom-0 z-40 grid grid-cols-4 gap-1 border-t border-border bg-canvas/95 px-2 pt-2 pb-[calc(0.5rem+env(safe-area-inset-bottom))] backdrop-blur-md sm:hidden"
        onKeyDown={handleTabListKeyDown}
      >
        <button
          id="tab-device-mobile"
          type="button"
          role="tab"
          tabIndex={activeTab() === 'device' ? 0 : -1}
          aria-selected={activeTab() === 'device'}
          aria-controls="panel-device"
          class={tabClass('device', true)}
          onClick={() => selectTab('device')}
        >
          Device
        </button>
        <button
          id="tab-fleet-mobile"
          type="button"
          role="tab"
          tabIndex={activeTab() === 'fleet' ? 0 : -1}
          aria-selected={activeTab() === 'fleet'}
          aria-controls="panel-fleet"
          class={tabClass('fleet', true)}
          onClick={() => selectTab('fleet')}
        >
          <span>Fleet</span>
          <span class="font-mono text-[11px] tabular-nums text-dim">{onlineWorkerCount()}</span>
        </button>
        <button
          id="tab-jobs-mobile"
          type="button"
          role="tab"
          tabIndex={activeTab() === 'jobs' ? 0 : -1}
          aria-selected={activeTab() === 'jobs'}
          aria-controls="panel-jobs"
          class={tabClass('jobs', true)}
          onClick={() => selectTab('jobs')}
        >
          <span>Jobs</span>
          <span class="font-mono text-[11px] tabular-nums text-dim">{activeJobCount()}</span>
        </button>
        <button
          id="tab-metrics-mobile"
          type="button"
          role="tab"
          tabIndex={activeTab() === 'metrics' ? 0 : -1}
          aria-selected={activeTab() === 'metrics'}
          aria-controls="panel-metrics"
          class={tabClass('metrics', true)}
          onClick={() => selectTab('metrics')}
        >
          Metrics
        </button>
      </nav>

      <CommandPalette
        open={paletteOpen()}
        onClose={() => setPaletteOpen(false)}
        commands={commands()}
      />

      <EnqueueModal
        open={enqueueOpen()}
        onClose={() => setEnqueueOpen(false)}
        onSubmit={store.enqueueJob}
        onSubmittingChange={setEnqueueSubmitting}
      />

      <ToastHost toasts={store.toasts()} onDismiss={store.dismissToast} />
    </div>
  );
}

export default App;
