import { Show, createMemo, createSignal, onCleanup, onMount } from 'solid-js';
import { ActivityFeed } from './components/ActivityFeed';
import { CommandPalette, type CommandItem } from './components/CommandPalette';
import { EnqueueModal } from './components/EnqueueModal';
import { FleetPanel } from './components/FleetPanel';
import { HardwareGrid } from './components/HardwareGrid';
import { JobsPanel } from './components/JobsPanel';
import { ObservabilityPanel } from './components/ObservabilityPanel';
import { TerminalJoinCard, buildTerminalJoinCommand } from './components/TerminalJoinCard';
import { ToastHost } from './components/ToastHost';
import { VolunteerHero } from './components/VolunteerHero';
import { createGridStore } from './state/gridStore';

type ActiveTab = 'device' | 'fleet' | 'jobs' | 'metrics';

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

export function App() {
  const store = createGridStore();
  const [activeTab, setActiveTab] = createSignal<ActiveTab>('device');
  const [enqueueOpen, setEnqueueOpen] = createSignal(false);
  const [paletteOpen, setPaletteOpen] = createSignal(false);

  function selectTab(tab: ActiveTab) {
    setActiveTab(tab);
    if (tab === 'metrics') {
      void store.fetchMetrics();
    }
  }

  onMount(() => {
    void store.init();

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.isComposing) {
        return;
      }

      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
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
          event.preventDefault();
          setEnqueueOpen(false);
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

  const onlineWorkerCount = () =>
    store.workers().filter((worker) => worker.status !== 'offline').length;

  const activeJobCount = () =>
    store.jobs().filter((job) => job.status === 'pending' || job.status === 'running').length;

  async function copyJoinCommand(platform: 'posix' | 'powershell', label: string) {
    const cmd = buildTerminalJoinCommand(platform, store.coordinatorUrl());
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
          id: 'volunteer-drain',
          label: 'Drain & Stop',
          group: 'Volunteer Actions',
          hint: 'Finish any remaining work and disconnect cleanly',
          keywords: ['drain', 'stop', 'disconnect', 'leave'],
          run: () => {
            void store.drain();
          }
        }
      );
    } else if (status === 'draining') {
      volunteerCommands.push({
        id: 'volunteer-stop',
        label: 'Force Stop',
        group: 'Volunteer Actions',
        hint: 'Abort draining and disconnect immediately',
        keywords: ['stop', 'force', 'abort', 'disconnect'],
        run: () => {
          void store.stop();
        }
      });
    } else {
      volunteerCommands.push({
        id: 'volunteer-drain',
        label: 'Drain & Stop',
        group: 'Volunteer Actions',
        hint: 'Cancel connection and stop volunteer worker',
        keywords: ['drain', 'stop', 'cancel', 'disconnect'],
        run: () => {
          void store.drain();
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
        hint: buildTerminalJoinCommand('posix', store.coordinatorUrl()),
        keywords: ['copy', 'terminal', 'mac', 'macos', 'linux', 'posix', 'sh', 'curl', 'bash'],
        run: () => {
          void copyJoinCommand('posix', 'macOS / Linux');
        }
      },
      {
        id: 'join-copy-powershell',
        label: 'Copy PowerShell Join Command',
        group: 'Terminal Join',
        hint: buildTerminalJoinCommand('powershell', store.coordinatorUrl()),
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

  return (
    <div class="app-shell">
      <header class="app-header">
        <div class="brand">
          <div class="brand-mark" aria-hidden="true">
            TG
          </div>
          <div>
            <h1 class="brand-title">TabGrid</h1>
            <p class="brand-subtitle">Browser Volunteer Compute Grid</p>
          </div>
        </div>

        <div class="header-status">
          <span
            class={`badge ${store.sseConnected() ? 'badge-success' : 'badge-warning'}`}
          >
            <span class="status-dot" />
            {store.sseConnected() ? 'Coordinator Live' : 'Connecting SSE'}
          </span>
          <span
            class="badge badge-muted mono"
            style={{
              'max-width': 'min(260px, 60vw)',
              overflow: 'hidden',
              'text-overflow': 'ellipsis'
            }}
            title={store.coordinatorUrl()}
          >
            {store.coordinatorUrl()}
          </span>
          <button
            type="button"
            class="btn btn-sm theme-toggle cmd-palette-trigger"
            aria-label="Open command palette"
            aria-haspopup="dialog"
            aria-expanded={paletteOpen()}
            onClick={() => {
              setEnqueueOpen(false);
              setPaletteOpen(true);
            }}
          >
            <span>Commands</span>
            <kbd
              class="tg-kbd"
              style={{
                display: 'inline-flex',
                'align-items': 'center',
                padding: '1px 5px',
                'border-radius': 'var(--radius-xs)',
                border: '1px solid var(--border-strong)',
                background: 'var(--bg-surface)',
                'font-family': 'var(--font-mono)',
                'font-size': '0.68rem',
                'line-height': '1.25',
                color: 'var(--text-dim)'
              }}
            >
              ⌘K
            </kbd>
          </button>
          <button
            type="button"
            class="btn btn-sm theme-toggle"
            aria-label={`Switch to ${store.theme() === 'dark' ? 'light' : 'dark'} theme`}
            aria-pressed={store.theme() === 'light'}
            onClick={() => store.toggleTheme()}
          >
            {store.theme() === 'dark' ? 'Light' : 'Dark'}
          </button>
        </div>
      </header>

      <nav class="tab-bar" role="tablist" aria-label="TabGrid Views">
        <button
          id="tab-device"
          type="button"
          role="tab"
          aria-selected={activeTab() === 'device'}
          aria-controls="panel-device"
          class={`tab-btn ${activeTab() === 'device' ? 'active' : ''}`}
          onClick={() => selectTab('device')}
        >
          This Device
        </button>
        <button
          id="tab-fleet"
          type="button"
          role="tab"
          aria-selected={activeTab() === 'fleet'}
          aria-controls="panel-fleet"
          class={`tab-btn ${activeTab() === 'fleet' ? 'active' : ''}`}
          onClick={() => selectTab('fleet')}
        >
          Fleet ({onlineWorkerCount()})
        </button>
        <button
          id="tab-jobs"
          type="button"
          role="tab"
          aria-selected={activeTab() === 'jobs'}
          aria-controls="panel-jobs"
          class={`tab-btn ${activeTab() === 'jobs' ? 'active' : ''}`}
          onClick={() => selectTab('jobs')}
        >
          Jobs ({activeJobCount()})
        </button>
        <button
          id="tab-metrics"
          type="button"
          role="tab"
          aria-selected={activeTab() === 'metrics'}
          aria-controls="panel-metrics"
          class={`tab-btn ${activeTab() === 'metrics' ? 'active' : ''}`}
          onClick={() => selectTab('metrics')}
        >
          History &amp; Metrics
        </button>
      </nav>

      <main class="stack-lg">
        <Show when={activeTab() === 'device'}>
          <div
            id="panel-device"
            role="tabpanel"
            aria-labelledby="tab-device"
            class="stack-lg"
          >
            <VolunteerHero
              status={store.nodeStatus()}
              workerId={store.workerId()}
              deviceName={store.deviceName()}
              concurrency={store.concurrency()}
              wakeLockEnabled={store.wakeLockEnabled()}
              wakeLockSupported={store.wakeLockSupported}
              wakeLockActive={store.wakeLockActive()}
              tagsInput={store.tagsInput()}
              coordinatorUrl={store.coordinatorUrl()}
              activeTasks={store.activeTasks()}
              completedCount={store.completedCount()}
              failedCount={store.failedCount()}
              avgDurationMs={store.avgDurationMs()}
              errorMessage={store.errorMessage()}
              capabilities={store.capabilities()}
              throughputSamples={store.telemetrySamples()}
              onDeviceNameChange={store.setDeviceName}
              onConcurrencyChange={store.setConcurrency}
              onWakeLockToggle={store.setWakeLockEnabled}
              onTagsInputChange={store.setTagsInput}
              onCoordinatorUrlApply={(url) => void store.applyCoordinatorUrl(url)}
              onSubscribe={() => void store.subscribe()}
              onPause={store.pause}
              onResume={() => void store.resume()}
              onDrain={() => void store.drain()}
              onStop={() => void store.stop()}
            />

            <HardwareGrid
              capabilities={store.capabilities()}
              probing={store.probing()}
              benchmarking={store.benchmarking()}
              onRebenchmark={() => void store.reprobeCapabilities(true)}
            />

            <TerminalJoinCard
              coordinatorUrl={store.coordinatorUrl()}
              onCopied={() =>
                store.pushToast('info', 'Copied terminal join command to clipboard')
              }
            />

            <ActivityFeed entries={store.activity()} onClear={store.clearActivity} />
          </div>
        </Show>

        <Show when={activeTab() === 'fleet'}>
          <div
            id="panel-fleet"
            role="tabpanel"
            aria-labelledby="tab-fleet"
            class="stack-lg"
          >
            <TerminalJoinCard
              coordinatorUrl={store.coordinatorUrl()}
              onCopied={() =>
                store.pushToast('info', 'Copied terminal join command to clipboard')
              }
            />

            <FleetPanel
              workers={store.workers()}
              localWorkerId={store.workerId()}
              connected={store.sseConnected()}
            />
          </div>
        </Show>

        <Show when={activeTab() === 'jobs'}>
          <div
            id="panel-jobs"
            role="tabpanel"
            aria-labelledby="tab-jobs"
            class="stack-lg"
          >
            <JobsPanel
              jobs={store.jobs()}
              busyAction={store.jobActionBusy()}
              onLaunchDemo={(kind) => void store.launchDemoJob(kind)}
              onOpenEnqueueModal={() => setEnqueueOpen(true)}
              onCancelJob={(jobId) => void store.cancelJob(jobId)}
              onFetchJobResults={store.fetchJobResults}
            />
          </div>
        </Show>

        <Show when={activeTab() === 'metrics'}>
          <div
            id="panel-metrics"
            role="tabpanel"
            aria-labelledby="tab-metrics"
            class="stack-lg"
          >
            <ObservabilityPanel
              metrics={store.metrics()}
              loading={store.metricsLoading()}
              error={store.metricsError()}
              range={store.metricsRange()}
              selectedWorkerId={store.selectedMetricsWorkerId() ?? ''}
              onRangeChange={store.setMetricsRange}
              onSelectWorker={(id) => store.setSelectedMetricsWorkerId(id || null)}
              onRefresh={() => void store.fetchMetrics()}
            />
          </div>
        </Show>
      </main>

      <CommandPalette
        open={paletteOpen()}
        onClose={() => setPaletteOpen(false)}
        commands={commands()}
      />

      <EnqueueModal
        open={enqueueOpen()}
        onClose={() => setEnqueueOpen(false)}
        onSubmit={store.enqueueJob}
      />

      <ToastHost toasts={store.toasts()} onDismiss={store.dismissToast} />
    </div>
  );
}

export default App;
