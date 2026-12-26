import { Show, createSignal, onCleanup, onMount } from 'solid-js';
import { ActivityFeed } from './components/ActivityFeed';
import { EnqueueModal } from './components/EnqueueModal';
import { FleetPanel } from './components/FleetPanel';
import { HardwareGrid } from './components/HardwareGrid';
import { JobsPanel } from './components/JobsPanel';
import { ObservabilityPanel } from './components/ObservabilityPanel';
import { TerminalJoinCard } from './components/TerminalJoinCard';
import { ToastHost } from './components/ToastHost';
import { VolunteerHero } from './components/VolunteerHero';
import { createGridStore } from './state/gridStore';

type ActiveTab = 'device' | 'fleet' | 'jobs' | 'metrics';

export function App() {
  const store = createGridStore();
  const [activeTab, setActiveTab] = createSignal<ActiveTab>('device');
  const [enqueueOpen, setEnqueueOpen] = createSignal(false);

  onMount(() => {
    void store.init();

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && enqueueOpen()) {
        event.preventDefault();
        setEnqueueOpen(false);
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

  function selectTab(tab: ActiveTab) {
    setActiveTab(tab);
    if (tab === 'metrics') {
      void store.fetchMetrics();
    }
  }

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
