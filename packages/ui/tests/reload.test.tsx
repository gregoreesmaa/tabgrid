// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import indexHtml from '../index.html?raw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { VolunteerNode, WAKE_LOCK_API_VERSION, WakeLockManager } from '@tabgrid/engine';
import type { ClusterSnapshot, DeviceCapabilities, GridEvent, WorkerRecord } from '@tabgrid/protocol';
import { createGridStore } from '../src/state/gridStore';
import {
  AUTO_RESUBSCRIBE_KEY,
  LAST_BUILD_VERSION_KEY,
  PENDING_RELOAD_FROM_KEY,
  SUBSCRIBED_STORAGE_KEY,
  buildCacheBustedUrl,
  consumeAutoResubscribeFlag,
  getPersistedSubscribed,
  markReloadPending,
  parseBundleAssetsFromHtml,
  performSoftReload,
  setPersistedSubscribed,
  shouldHandleReloadEvent,
  stripCacheBustParam,
  type TabgridRuntimeWindow
} from '../src/utils/reload_control';

const originalFetch = globalThis.fetch;
const originalEventSource = globalThis.EventSource;

const SAMPLE_CAPS: DeviceCapabilities = {
  webgpu: false,
  shaderF16: false,
  maxBufferSize: 0,
  wasmSimd: true,
  cores: 8,
  memoryGb: 16,
  opfs: true,
  wakeLock: false,
  platform: 'windows',
  gpuVendor: '',
  gpuRenderer: '',
  tags: ['test']
};

function makeSnapshot(buildVersion?: string): ClusterSnapshot {
  return {
    timestamp: Date.now(),
    ...(buildVersion !== undefined ? { buildVersion } : {}),
    stats: {
      onlineWorkers: 0,
      busyWorkers: 0,
      totalJobs: 0,
      activeJobs: 0,
      pendingTasks: 0,
      leasedTasks: 0,
      completedTasks: 0,
      failedTasks: 0,
      cancelledTasks: 0
    },
    workers: [],
    jobs: [],
    recentTasks: []
  };
}

function makeWorker(id = 'w-self'): WorkerRecord {
  return {
    id,
    name: 'Test Tab',
    status: 'online',
    capabilities: SAMPLE_CAPS,
    completedTasks: 0,
    failedTasks: 0,
    lastHeartbeatAt: Date.now(),
    connectedAt: Date.now()
  };
}

function installMockEventSource() {
  const listeners = new Map<string, Array<(ev: Event) => void>>();

  class MockEventSource {
    static CLOSED = 2;
    readyState = 1;
    onopen: (() => void) | null = null;
    onmessage: ((ev: MessageEvent) => void) | null = null;
    onerror: (() => void) | null = null;
    constructor(public url: string) {
      queueMicrotask(() => this.onopen?.());
    }
    addEventListener(type: string, cb: (ev: Event) => void) {
      const list = listeners.get(type) ?? [];
      list.push(cb);
      listeners.set(type, list);
    }
    close() {
      this.readyState = 2;
    }
  }

  globalThis.EventSource = MockEventSource as unknown as typeof EventSource;

  return {
    emit(event: GridEvent) {
      const list = listeners.get(event.type) ?? [];
      const msg = { data: JSON.stringify(event) } as MessageEvent;
      for (const cb of list) {
        cb(msg);
      }
    }
  };
}

function extractWatchdogScript(): string {
  const matches = Array.from(indexHtml.matchAll(/<script>([\s\S]*?)<\/script>/g));
  const watchdog = matches.find((m) => m[1]?.includes('__TABGRID_BOOT_OK__'));
  if (!watchdog?.[1]) {
    throw new Error('Could not locate inline boot watchdog script in packages/ui/index.html');
  }
  return watchdog[1];
}

function mountWatchdogInHarness(opts: {
  fetchMock: ReturnType<typeof vi.fn>;
  href?: string;
  pathname?: string;
}) {
  const replace = vi.fn();
  const winListeners = new Map<string, Array<{ fn: EventListener; capture: boolean }>>();

  const locationMock = {
    href: opts.href ?? 'http://127.0.0.1:8765/?tab=device#top',
    pathname: opts.pathname ?? '/'
  } as { href: string; pathname: string; replace: typeof replace };
  locationMock.replace = replace;

  const mockWindow = {
    __TABGRID_BOOT_OK__: undefined as undefined | ((buildVersion?: string) => void),
    __TABGRID_BOOT_FAIL__: undefined as
      | undefined
      | ((phase: string, message: string, stack?: string) => void),
    sessionStorage: window.sessionStorage,
    localStorage: window.localStorage,
    fetch: opts.fetchMock,
    location: locationMock,
    addEventListener(type: string, fn: EventListener, capture = false) {
      const list = winListeners.get(type) ?? [];
      list.push({ fn, capture: Boolean(capture) });
      winListeners.set(type, list);
    },
    removeEventListener(type: string, fn: EventListener, capture = false) {
      const list = winListeners.get(type) ?? [];
      winListeners.set(
        type,
        list.filter((entry) => !(entry.fn === fn && entry.capture === Boolean(capture)))
      );
    },
    dispatch(type: string, event: unknown) {
      const list = [...(winListeners.get(type) ?? [])];
      for (const entry of list) {
        entry.fn(event as Event);
      }
    }
  };

  const script = extractWatchdogScript();
  const runner = new Function(
    'window',
    'document',
    'setTimeout',
    'clearTimeout',
    'URL',
    'Date',
    script
  );
  runner(mockWindow, document, globalThis.setTimeout, globalThis.clearTimeout, URL, Date);

  return {
    mockWindow,
    replace,
    listenerCount(type: string) {
      return (winListeners.get(type) ?? []).length;
    }
  };
}

async function flushAsync(turns = 8): Promise<void> {
  for (let i = 0; i < turns; i += 1) {
    await Promise.resolve();
  }
}

afterEach(() => {
  globalThis.fetch = originalFetch;
  globalThis.EventSource = originalEventSource;
  window.sessionStorage.clear();
  window.localStorage.clear();
  document.body.innerHTML = '';
  window.history.replaceState(null, '', '/');
  const win = window as TabgridRuntimeWindow;
  delete win.__TABGRID_BOOT_OK__;
  delete win.__TABGRID_BOOT_FAIL__;
  delete win.__TABGRID_APP_DISPOSE__;
  delete win.__TABGRID_PERSISTENT_WAKELOCK__;
  delete win.__TABGRID_SOFT_RELOAD_ACTIVE__;
  document.head.innerHTML = '';
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe('reload_control helpers', () => {
  it('sets, replaces, and strips _v while preserving params and hash', () => {
    expect(buildCacheBustedUrl('http://127.0.0.1:8765/?foo=bar#section', 1234)).toBe(
      'http://127.0.0.1:8765/?foo=bar&_v=1234#section'
    );
    expect(buildCacheBustedUrl('http://127.0.0.1:8765/?_v=111&foo=bar#section', 222)).toBe(
      'http://127.0.0.1:8765/?_v=222&foo=bar#section'
    );
    expect(buildCacheBustedUrl('/dashboard?a=1#h', 99)).toBe('/dashboard?a=1&_v=99#h');

    expect(stripCacheBustParam('http://127.0.0.1:8765/?foo=bar&_v=1234#section')).toBe(
      'http://127.0.0.1:8765/?foo=bar#section'
    );
    expect(stripCacheBustParam('http://127.0.0.1:8765/?_v=1234#section')).toBe(
      'http://127.0.0.1:8765/#section'
    );
    expect(stripCacheBustParam('http://127.0.0.1:8765/?_v=1234')).toBe(
      'http://127.0.0.1:8765/'
    );
    expect(stripCacheBustParam('/dashboard?_v=5&a=1#top')).toBe('/dashboard?a=1#top');
    expect(stripCacheBustParam('/dashboard?_rf=3&a=1#top')).toBe('/dashboard?a=1#top');
    expect(stripCacheBustParam('http://127.0.0.1:8765/?_v=5&_rf=4&foo=bar#sec')).toBe(
      'http://127.0.0.1:8765/?foo=bar#sec'
    );
    expect(stripCacheBustParam('/dashboard?a=1')).toBe('/dashboard?a=1');
  });

  it('persists and consumes autoResubscribe and pendingReloadFrom flags', () => {
    markReloadPending({ wasSubscribed: true, buildVersion: '0.1.0-v1' });
    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBe('1');
    expect(window.sessionStorage.getItem(PENDING_RELOAD_FROM_KEY)).toBe('0.1.0-v1');

    expect(consumeAutoResubscribeFlag()).toBe(true);
    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBeNull();
    expect(consumeAutoResubscribeFlag()).toBe(false);

    window.sessionStorage.setItem(AUTO_RESUBSCRIBE_KEY, '1');
    markReloadPending({ wasSubscribed: false });
    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBeNull();
    expect(window.sessionStorage.getItem(PENDING_RELOAD_FROM_KEY)).toBeNull();
  });

  it('matches broadcast, target, and non-matching worker.reload events', () => {
    expect(shouldHandleReloadEvent(undefined, 'w-1')).toBe(true);
    expect(shouldHandleReloadEvent('', 'w-1')).toBe(true);
    expect(shouldHandleReloadEvent('  ', null)).toBe(true);
    expect(shouldHandleReloadEvent('w-1', 'w-1')).toBe(true);
    expect(shouldHandleReloadEvent('w-2', 'w-1')).toBe(false);
    expect(shouldHandleReloadEvent('w-2', null)).toBe(false);
    expect(shouldHandleReloadEvent('w-2', undefined)).toBe(false);
  });
});

describe('gridStore remote reload & boot lifecycle', () => {
  it('drains subscribed client, sets autoResubscribe, and navigates with _v on broadcast worker.reload; ignores other workerId', async () => {
    const sse = installMockEventSource();
    const navigateTo = vi.fn();

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-build1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const subscribeSpy = vi
      .spyOn(VolunteerNode.prototype, 'subscribe')
      .mockResolvedValue(makeWorker('w-self'));
    const drainSpy = vi
      .spyOn(VolunteerNode.prototype, 'drainAndStop')
      .mockResolvedValue(undefined);
    const getStateSpy = vi
      .spyOn(VolunteerNode.prototype, 'getState')
      .mockReturnValue('running');

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS,
      navigateTo
    });

    const bootOkSpy = vi.fn();
    (window as { __TABGRID_BOOT_OK__?: unknown }).__TABGRID_BOOT_OK__ = bootOkSpy;

    await store.init();
    await flushAsync();
    expect(bootOkSpy).toHaveBeenCalledWith('0.1.0-build1');

    await store.subscribe();
    expect(subscribeSpy).toHaveBeenCalledTimes(1);
    expect(store.workerId()).toBe('w-self');

    // Non-matching workerId must be ignored.
    sse.emit({
      type: 'worker.reload',
      timestamp: Date.now(),
      data: { workerId: 'w-other', reason: 'single-tab' }
    });
    await flushAsync();
    expect(drainSpy).not.toHaveBeenCalled();
    expect(navigateTo).not.toHaveBeenCalled();
    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBeNull();

    // Broadcast reload drains, flags autoResubscribe + pendingReloadFrom, and cache-busts URL.
    sse.emit({
      type: 'worker.reload',
      timestamp: Date.now(),
      data: { reason: 'new-build' }
    });
    await flushAsync();

    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBe('1');
    expect(window.sessionStorage.getItem(PENDING_RELOAD_FROM_KEY)).toBe('0.1.0-build1');
    expect(drainSpy).toHaveBeenCalledTimes(1);
    expect(navigateTo).toHaveBeenCalledTimes(1);
    const targetUrl = String(navigateTo.mock.calls[0]?.[0]);
    expect(new URL(targetUrl).searchParams.get('_v')).toMatch(/^\d+$/);

    getStateSpy.mockRestore();
    await store.dispose();
  });

  it('triggers graceful reload when a subsequent snapshot reports a new buildVersion', async () => {
    const sse = installMockEventSource();
    const navigateTo = vi.fn();

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS,
      navigateTo
    });

    await store.init();
    await flushAsync();
    expect(navigateTo).not.toHaveBeenCalled();

    // Same buildVersion does not reload.
    sse.emit({
      type: 'snapshot',
      timestamp: Date.now(),
      data: makeSnapshot('0.1.0-v1')
    });
    await flushAsync();
    expect(navigateTo).not.toHaveBeenCalled();

    // New buildVersion triggers graceful cache-busted reload.
    sse.emit({
      type: 'snapshot',
      timestamp: Date.now(),
      data: makeSnapshot('0.1.0-v2')
    });
    await flushAsync();
    expect(navigateTo).toHaveBeenCalledTimes(1);
    expect(window.sessionStorage.getItem(PENDING_RELOAD_FROM_KEY)).toBe('0.1.0-v1');
    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBeNull();

    await store.dispose();
  });

  it('strips _v, consumes autoResubscribe, disarms watchdog, and auto-subscribes on init()', async () => {
    installMockEventSource();
    window.history.replaceState(null, '', '/?foo=1&_v=123456#panel');
    window.sessionStorage.setItem(AUTO_RESUBSCRIBE_KEY, '1');

    const bootOkSpy = vi.fn();
    const bootFailSpy = vi.fn();
    (window as { __TABGRID_BOOT_OK__?: unknown }).__TABGRID_BOOT_OK__ = bootOkSpy;
    (window as { __TABGRID_BOOT_FAIL__?: unknown }).__TABGRID_BOOT_FAIL__ = bootFailSpy;

    const subscribeSpy = vi
      .spyOn(VolunteerNode.prototype, 'subscribe')
      .mockResolvedValue(makeWorker('w-restored'));

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v2')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS
    });

    await store.init();
    await flushAsync();

    expect(window.location.search).toBe('?foo=1');
    expect(window.location.hash).toBe('#panel');
    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBeNull();
    expect(bootOkSpy).toHaveBeenCalledWith('0.1.0-v2');
    expect(bootFailSpy).not.toHaveBeenCalled();
    expect(subscribeSpy).toHaveBeenCalledTimes(1);

    await store.dispose();
  });

  it('does NOT call __TABGRID_BOOT_FAIL__ on post-boot snapshot errors, only on initial boot failure', async () => {
    installMockEventSource();
    const navigateTo = vi.fn();
    const bootOkSpy = vi.fn();
    const bootFailSpy = vi.fn();
    (window as { __TABGRID_BOOT_OK__?: unknown }).__TABGRID_BOOT_OK__ = bootOkSpy;
    (window as { __TABGRID_BOOT_FAIL__?: unknown }).__TABGRID_BOOT_FAIL__ = bootFailSpy;

    let failSnapshot = false;
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        if (failSnapshot) {
          throw new TypeError('network down');
        }
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS,
      navigateTo
    });

    await store.init();
    await flushAsync();
    expect(bootOkSpy).toHaveBeenCalledTimes(1);
    expect(bootFailSpy).not.toHaveBeenCalled();

    // Post-boot network loss must never trigger boot failure or reload.
    failSnapshot = true;
    await store.applyCoordinatorUrl('http://127.0.0.1:9999');
    await flushAsync();
    expect(bootFailSpy).not.toHaveBeenCalled();
    expect(navigateTo).not.toHaveBeenCalled();
    await store.dispose();

    // Fresh store failing very first snapshot MUST call __TABGRID_BOOT_FAIL__('initial_connect', ...).
    const bootOkSpy2 = vi.fn();
    const bootFailSpy2 = vi.fn();
    (window as { __TABGRID_BOOT_OK__?: unknown }).__TABGRID_BOOT_OK__ = bootOkSpy2;
    (window as { __TABGRID_BOOT_FAIL__?: unknown }).__TABGRID_BOOT_FAIL__ = bootFailSpy2;

    const failingStore = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS,
      navigateTo
    });
    await failingStore.init();
    await flushAsync();
    expect(bootOkSpy2).not.toHaveBeenCalled();
    expect(bootFailSpy2).toHaveBeenCalledWith(
      'initial_connect',
      expect.stringContaining('network down'),
      expect.anything()
    );
    await failingStore.dispose();
  });
});

describe('index.html inline boot-failure self-healing watchdog', () => {
  it('posts boot_failure with previousWorkingBuildVersion, latches broken v2 from first /api/health, and waits for v3', async () => {
    vi.useFakeTimers();
    document.body.innerHTML = '<div id="root"></div>';
    window.sessionStorage.setItem(AUTO_RESUBSCRIBE_KEY, '1');
    window.sessionStorage.setItem(LAST_BUILD_VERSION_KEY, 'build-v1');
    window.sessionStorage.setItem(PENDING_RELOAD_FROM_KEY, 'build-v1');

    let healthVersion = 'build-v2';
    const fetchMock = vi.fn(async (input: string, init?: RequestInit) => {
      if (input === '/api/diagnostics') {
        expect(init?.keepalive).toBe(true);
        return new Response(JSON.stringify({ ok: true }), { status: 201 });
      }
      if (input.startsWith('/api/health?_t=')) {
        expect(init?.cache).toBe('no-store');
        return new Response(JSON.stringify({ ok: true, buildVersion: healthVersion }), {
          status: 200
        });
      }
      return new Response('not found', { status: 404 });
    });

    const { mockWindow, replace } = mountWatchdogInHarness({ fetchMock });

    mockWindow.dispatch('error', {
      target: mockWindow,
      message: 'SyntaxError: broken bundle',
      error: new Error('SyntaxError: broken bundle')
    });
    await flushAsync();

    // Diagnostic sent with previousWorkingBuildVersion separated from broken buildVersion.
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/diagnostics',
      expect.objectContaining({ method: 'POST', keepalive: true })
    );
    const diagBody = JSON.parse(String(fetchMock.mock.calls[0]?.[1]?.body));
    expect(diagBody).toMatchObject({
      source: 'ui',
      level: 'error',
      category: 'boot_failure',
      message: 'SyntaxError: broken bundle',
      context: {
        buildVersion: null,
        previousWorkingBuildVersion: 'build-v1',
        triggeredByReload: true,
        consecutiveFailures: 1,
        phase: 'runtime_error',
        url: '/'
      }
    });

    // Recovery overlay rendered inside #root.
    const overlay = document.querySelector('[data-tabgrid-recovery="1"]');
    expect(overlay).toBeInTheDocument();
    expect(overlay?.textContent).toContain('Recovery mode – waiting for a working build...');
    expect(overlay?.textContent).toContain('Reload now');

    // Poll 1 (5s): first /api/health returns broken build-v2 -> latches brokenBuildVersion, MUST NOT reload!
    await vi.advanceTimersByTimeAsync(5_000);
    await flushAsync();
    expect(replace).not.toHaveBeenCalled();
    expect(window.sessionStorage.getItem('tabgrid.brokenBuildVersion')).toBe('build-v2');
    expect(overlay?.textContent).toContain('Waiting for a newer build than build-v2...');

    // Poll 2 (10s): still build-v2 -> MUST NOT reload.
    await vi.advanceTimersByTimeAsync(10_000);
    await flushAsync();
    expect(replace).not.toHaveBeenCalled();

    // Poll 3 (20s backoff): new build-v3 -> MUST reload with _v and keep autoResubscribe.
    healthVersion = 'build-v3';
    await vi.advanceTimersByTimeAsync(19_999);
    expect(fetchMock.mock.calls.filter(([u]) => String(u).startsWith('/api/health'))).toHaveLength(2);
    await vi.advanceTimersByTimeAsync(1);
    await flushAsync();

    expect(replace).toHaveBeenCalledTimes(1);
    const reloadUrl = new URL(String(replace.mock.calls[0]?.[0]));
    expect(reloadUrl.searchParams.get('_v')).toMatch(/^\d+$/);
    expect(reloadUrl.searchParams.get('tab')).toBe('device');
    expect(reloadUrl.hash).toBe('#top');
    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBe('1');
    expect(window.sessionStorage.getItem('tabgrid.brokenBuildVersion')).toBe('build-v3');
  });

  it('prevents infinite reload loop when /api/health omits buildVersion and pauses after cap', async () => {
    vi.useFakeTimers();
    document.body.innerHTML = '<div id="root"></div>';

    const fetchMock = vi.fn(async (input: string) => {
      if (input === '/api/diagnostics') {
        return new Response(JSON.stringify({ ok: true }), { status: 201 });
      }
      if (input.startsWith('/api/health?_t=')) {
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      return new Response('not found', { status: 404 });
    });

    const { mockWindow, replace } = mountWatchdogInHarness({ fetchMock });
    mockWindow.dispatch('error', {
      target: mockWindow,
      message: '   ',
      error: new Error('   ')
    });
    await flushAsync();

    // Whitespace-only message falls back to non-empty default.
    const diagCall = fetchMock.mock.calls[0] as unknown as [string, RequestInit | undefined];
    const diagBody = JSON.parse(String(diagCall?.[1]?.body));
    expect(diagBody.message).toBe('Application failed to boot');

    // Advance across 5+ polls (5+10+20+30+30 = 95s) -> never reloads, pauses auto-reload.
    await vi.advanceTimersByTimeAsync(120_000);
    await flushAsync();
    expect(replace).not.toHaveBeenCalled();
    const overlay = document.querySelector('[data-tabgrid-recovery="1"]');
    expect(overlay?.textContent).toContain(
      'Recovery paused after repeated failures – waiting for a newer build'
    );
  });

  it('validates custom coordinatorUrl /api/health + /api/snapshot, caps retries, and offers reset button', async () => {
    vi.useFakeTimers();
    document.body.innerHTML = '<div id="root"></div>';
    window.localStorage.setItem('tabgrid.coordinatorUrl', 'http://192.168.1.50:9000/');
    window.sessionStorage.setItem('tabgrid.bootFailures', '4');

    const requestedUrls: string[] = [];
    const fetchMock = vi.fn(async (input: string) => {
      requestedUrls.push(input);
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    });

    const { mockWindow, replace } = mountWatchdogInHarness({ fetchMock });
    mockWindow.__TABGRID_BOOT_FAIL__?.('initial_connect', 'Custom coordinator offline');
    await flushAsync();

    const overlay = document.querySelector('[data-tabgrid-recovery="1"]') as HTMLElement;
    expect(overlay).toBeInTheDocument();
    expect(overlay.textContent).toContain(
      'Could not reach coordinator after repeated attempts – check connection or URL'
    );

    // Must NOT auto-reload after reaching consecutiveFailures === 5.
    await vi.advanceTimersByTimeAsync(60_000);
    await flushAsync();
    expect(replace).not.toHaveBeenCalled();

    // Reset button clears localStorage coordinatorUrl and reloads.
    const buttons = Array.from(overlay.querySelectorAll('button'));
    const resetBtn = buttons.find((b) =>
      b.textContent?.includes('Reset Coordinator URL & Reload')
    );
    expect(resetBtn).toBeDefined();
    resetBtn!.click();
    expect(window.localStorage.getItem('tabgrid.coordinatorUrl')).toBeNull();
    expect(window.sessionStorage.getItem('tabgrid.bootFailures')).toBeNull();
    expect(replace).toHaveBeenCalledTimes(1);
  });

  it('polls custom coordinator origin /api/health and requires /api/snapshot HTTP 200 before initial_connect reload', async () => {
    vi.useFakeTimers();
    document.body.innerHTML = '<div id="root"></div>';
    window.localStorage.setItem('tabgrid.coordinatorUrl', 'http://192.168.1.50:9000/sub');

    let snapshotStatus = 503;
    const requestedUrls: string[] = [];
    const fetchMock = vi.fn(async (input: string) => {
      requestedUrls.push(input);
      if (input === '/api/diagnostics') {
        return new Response(JSON.stringify({ ok: true }), { status: 201 });
      }
      if (input.startsWith('http://192.168.1.50:9000/sub/api/health?_t=')) {
        return new Response(JSON.stringify({ ok: true, buildVersion: 'v1' }), { status: 200 });
      }
      if (input.startsWith('http://192.168.1.50:9000/sub/api/snapshot?_t=')) {
        return new Response(snapshotStatus === 200 ? '{}' : 'unavailable', {
          status: snapshotStatus
        });
      }
      return new Response('not found', { status: 404 });
    });

    const { mockWindow, replace } = mountWatchdogInHarness({ fetchMock });
    mockWindow.__TABGRID_BOOT_FAIL__?.('initial_connect', 'Failed to fetch snapshot');
    await flushAsync();

    // Poll 1 (5s): health OK, snapshot 503 -> MUST NOT reload.
    await vi.advanceTimersByTimeAsync(5_000);
    await flushAsync();
    expect(requestedUrls.some((u) => u.startsWith('http://192.168.1.50:9000/sub/api/health?_t='))).toBe(true);
    expect(requestedUrls.some((u) => u.startsWith('http://192.168.1.50:9000/sub/api/snapshot?_t='))).toBe(true);
    expect(replace).not.toHaveBeenCalled();

    // Poll 2 (10s): health OK, snapshot 200 -> reloads!
    snapshotStatus = 200;
    await vi.advanceTimersByTimeAsync(10_000);
    await flushAsync();
    expect(replace).toHaveBeenCalledTimes(1);
  });

  it('aborts hung postDiagnostic (4s) and pollHealth (8s) requests via AbortController', async () => {
    vi.useFakeTimers();
    document.body.innerHTML = '<div id="root"></div>';

    const abortedUrls: string[] = [];
    const fetchMock = vi.fn((input: string, init?: RequestInit) => {
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          abortedUrls.push(input);
          reject(new DOMException('Aborted', 'AbortError'));
        });
      });
    });

    const { mockWindow } = mountWatchdogInHarness({ fetchMock });
    mockWindow.dispatch('error', {
      target: mockWindow,
      message: 'Hung fetch test'
    });
    await flushAsync();

    // Diagnostic aborts after 4s.
    await vi.advanceTimersByTimeAsync(4_000);
    await flushAsync();
    expect(abortedUrls).toContain('/api/diagnostics');

    // First poll starts at 5s and aborts at 5s + 8s = 13s.
    await vi.advanceTimersByTimeAsync(9_000);
    await flushAsync();
    expect(abortedUrls.some((u) => u.startsWith('/api/health?_t='))).toBe(true);
  });

  it('buffers boot_failure during initial_connect outage, flushes on /api/health + /api/snapshot recovery, and reloads', async () => {
    vi.useFakeTimers();
    document.body.innerHTML = '<div id="root"></div>';
    window.sessionStorage.setItem(AUTO_RESUBSCRIBE_KEY, '1');

    let serverUp = false;
    const calls: string[] = [];
    const fetchMock = vi.fn(async (input: string) => {
      calls.push(input);
      if (input === '/api/diagnostics') {
        if (!serverUp) {
          throw new TypeError('connection refused');
        }
        return new Response(JSON.stringify({ ok: true }), { status: 201 });
      }
      if (input.startsWith('/api/health?_t=')) {
        if (!serverUp) {
          throw new TypeError('connection refused');
        }
        return new Response(JSON.stringify({ ok: true, buildVersion: 'v1' }), {
          status: 200
        });
      }
      if (input.startsWith('/api/snapshot?_t=')) {
        if (!serverUp) {
          throw new TypeError('connection refused');
        }
        return new Response('{}', { status: 200 });
      }
      return new Response('not found', { status: 404 });
    });

    const { mockWindow, replace } = mountWatchdogInHarness({ fetchMock });

    mockWindow.__TABGRID_BOOT_FAIL__?.('initial_connect', 'Failed to fetch');
    await flushAsync();
    expect(calls).toEqual(['/api/diagnostics']);
    expect(replace).not.toHaveBeenCalled();

    // First health poll at 5s while still down -> stays in recovery.
    await vi.advanceTimersByTimeAsync(5_000);
    await flushAsync();
    expect(replace).not.toHaveBeenCalled();

    // Server returns at 10s poll -> verifies snapshot 200, flushes buffered diagnostic THEN reloads.
    serverUp = true;
    await vi.advanceTimersByTimeAsync(10_000);
    await flushAsync();

    const postCalls = calls.filter((c) => c === '/api/diagnostics');
    expect(postCalls).toHaveLength(2);
    expect(replace).toHaveBeenCalledTimes(1);
    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBe('1');
  });

  it('catches failed script loads and boot timeout before boot completes', async () => {
    vi.useFakeTimers();
    document.body.innerHTML = '<div id="root"></div>';

    const fetchMock1 = vi.fn(async (_input: string, _init?: RequestInit) =>
      new Response(JSON.stringify({ ok: true }), { status: 201 })
    );
    const h1 = mountWatchdogInHarness({ fetchMock: fetchMock1 });
    h1.mockWindow.dispatch('error', {
      target: { tagName: 'SCRIPT', src: 'http://127.0.0.1:8765/_ui/main.js' }
    });
    await flushAsync();
    const body1 = JSON.parse(String(fetchMock1.mock.calls[0]?.[1]?.body));
    expect(body1.context.phase).toBe('asset_load');
    expect(body1.message).toContain('script');
    h1.mockWindow.__TABGRID_BOOT_OK__?.('v1');

    // Boot timeout after 12s.
    const fetchMock2 = vi.fn(async (_input: string, _init?: RequestInit) =>
      new Response(JSON.stringify({ ok: true }), { status: 201 })
    );
    mountWatchdogInHarness({ fetchMock: fetchMock2 });
    await vi.advanceTimersByTimeAsync(12_000);
    await flushAsync();
    const body2 = JSON.parse(String(fetchMock2.mock.calls[0]?.[1]?.body));
    expect(body2.context.phase).toBe('boot_timeout');
  });

  it('permanently disarms after __TABGRID_BOOT_OK__ and ignores later errors', async () => {
    vi.useFakeTimers();
    document.body.innerHTML = '<div id="root"></div>';
    window.sessionStorage.setItem('tabgrid.bootFailures', '3');
    window.sessionStorage.setItem(PENDING_RELOAD_FROM_KEY, 'old-build');

    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ ok: true }), { status: 201 }));
    const { mockWindow, replace, listenerCount } = mountWatchdogInHarness({ fetchMock });

    expect(listenerCount('error')).toBe(1);
    expect(listenerCount('unhandledrejection')).toBe(1);

    mockWindow.__TABGRID_BOOT_OK__?.('build-good');

    expect(listenerCount('error')).toBe(0);
    expect(listenerCount('unhandledrejection')).toBe(0);
    expect(window.sessionStorage.getItem('tabgrid.bootFailures')).toBeNull();
    expect(window.sessionStorage.getItem(PENDING_RELOAD_FROM_KEY)).toBeNull();
    expect(window.sessionStorage.getItem('tabgrid.brokenBuildVersion')).toBeNull();
    expect(window.sessionStorage.getItem(LAST_BUILD_VERSION_KEY)).toBe('build-good');

    // Subsequent runtime errors, rejections, explicit fail hook, and elapsed timeout do nothing.
    mockWindow.dispatch('error', {
      target: mockWindow,
      message: 'Late runtime error',
      error: new Error('Late runtime error')
    });
    mockWindow.dispatch('unhandledrejection', { reason: new Error('Late rejection') });
    mockWindow.__TABGRID_BOOT_FAIL__?.('initial_connect', 'Late network drop');
    await vi.advanceTimersByTimeAsync(60_000);
    await flushAsync();

    expect(fetchMock).not.toHaveBeenCalled();
    expect(replace).not.toHaveBeenCalled();
    expect(document.querySelector('[data-tabgrid-recovery="1"]')).toBeNull();
  });

  it('does NOT set autoResubscribe during user-initiated drain() on worker.reload', async () => {
    const sse = installMockEventSource();
    const navigateTo = vi.fn();

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    let resolveDrain!: () => void;
    const sharedDrainPromise = new Promise<void>((resolve) => {
      resolveDrain = resolve;
    });
    vi.spyOn(VolunteerNode.prototype, 'subscribe').mockResolvedValue(makeWorker('w-drain'));
    vi.spyOn(VolunteerNode.prototype, 'drainAndStop').mockReturnValue(sharedDrainPromise);
    vi.spyOn(VolunteerNode.prototype, 'getState').mockReturnValue('draining');

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS,
      navigateTo
    });

    await store.init();
    await flushAsync();
    await store.subscribe();

    const drainPromise = store.drain();
    sse.emit({
      type: 'worker.reload',
      timestamp: Date.now(),
      data: { reason: 'deploy' }
    });
    await flushAsync();
    resolveDrain();
    await drainPromise;
    await flushAsync();

    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBeNull();
    expect(navigateTo).toHaveBeenCalledTimes(1);
    await store.dispose();
  });

  it('rejects non-JSON HTTP 200 /api/snapshot during initial_connect and upgrades boot_timeout to initial_connect cleanly', async () => {
    vi.useFakeTimers();
    document.body.innerHTML = '<div id="root"></div>';

    let snapshotBody = '<html>captive portal</html>';
    const fetchMock = vi.fn(async (input: string) => {
      if (input === '/api/diagnostics') {
        return new Response(JSON.stringify({ ok: true }), { status: 201 });
      }
      if (input.startsWith('/api/health?_t=')) {
        return new Response(JSON.stringify({ ok: true, buildVersion: 'v1' }), { status: 200 });
      }
      if (input.startsWith('/api/snapshot?_t=')) {
        return new Response(snapshotBody, { status: 200 });
      }
      return new Response('not found', { status: 404 });
    });

    const { mockWindow, replace } = mountWatchdogInHarness({ fetchMock });

    // Trigger boot_timeout first, let pollHealth latch brokenBuildVersion.
    await vi.advanceTimersByTimeAsync(12_000);
    await flushAsync();
    await vi.advanceTimersByTimeAsync(5_000);
    await flushAsync();
    expect(window.sessionStorage.getItem('tabgrid.brokenBuildVersion')).toBe('v1');

    // Upgrade to initial_connect: clears latched brokenBuildVersion.
    mockWindow.__TABGRID_BOOT_FAIL__?.('initial_connect', 'Snapshot failed');
    expect(window.sessionStorage.getItem('tabgrid.brokenBuildVersion')).toBeNull();

    // Non-JSON 200 snapshot must NOT reload.
    await vi.advanceTimersByTimeAsync(10_000);
    await flushAsync();
    expect(replace).not.toHaveBeenCalled();

    // Valid JSON object snapshot reloads.
    snapshotBody = '{"workers":[]}';
    await vi.advanceTimersByTimeAsync(20_000);
    await flushAsync();
    expect(replace).toHaveBeenCalledTimes(1);
    expect(window.sessionStorage.getItem('tabgrid.brokenBuildVersion')).toBeNull();
  });

  it('tracks failure count via _rf query param when sessionStorage throws', async () => {
    vi.useFakeTimers();
    document.body.innerHTML = '<div id="root"></div>';

    const throwingStorage = {
      getItem: () => {
        throw new Error('SecurityError');
      },
      setItem: () => {
        throw new Error('SecurityError');
      },
      removeItem: () => {
        throw new Error('SecurityError');
      }
    };

    const fetchMock = vi.fn(async (input: string) => {
      if (input === '/api/diagnostics') {
        return new Response(JSON.stringify({ ok: true }), { status: 201 });
      }
      if (input.startsWith('/api/health?_t=')) {
        return new Response(JSON.stringify({ ok: true, buildVersion: 'v1' }), { status: 200 });
      }
      if (input.startsWith('/api/snapshot?_t=')) {
        return new Response('{}', { status: 200 });
      }
      return new Response('not found', { status: 404 });
    });

    const replace = vi.fn();
    const mockWindow = {
      sessionStorage: throwingStorage,
      localStorage: window.localStorage,
      fetch: fetchMock,
      location: {
        href: 'http://127.0.0.1:8765/?_rf=3',
        pathname: '/',
        replace
      },
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    } as unknown as {
      __TABGRID_BOOT_FAIL__?: (phase: string, msg: string) => void;
    };

    const runner = new Function(
      'window',
      'document',
      'setTimeout',
      'clearTimeout',
      'URL',
      'Date',
      extractWatchdogScript()
    );
    runner(mockWindow, document, globalThis.setTimeout, globalThis.clearTimeout, URL, Date);

    mockWindow.__TABGRID_BOOT_FAIL__?.('initial_connect', 'offline');
    await flushAsync();

    // _rf=3 + 1 = 4 -> polls once and reloads with _rf=4.
    await vi.advanceTimersByTimeAsync(5_000);
    await flushAsync();
    expect(replace).toHaveBeenCalledTimes(1);
    const nextUrl = new URL(String(replace.mock.calls[0]?.[0]));
    expect(nextUrl.searchParams.get('_rf')).toBe('4');

    // _rf=4 + 1 = 5 -> pauses immediately without reloading.
    document.body.innerHTML = '<div id="root"></div>';
    const replace2 = vi.fn();
    const mockWindow2 = {
      sessionStorage: throwingStorage,
      localStorage: window.localStorage,
      fetch: fetchMock,
      location: {
        href: 'http://127.0.0.1:8765/?_rf=4',
        pathname: '/',
        replace: replace2
      },
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    } as unknown as {
      __TABGRID_BOOT_FAIL__?: (phase: string, msg: string) => void;
    };
    runner(mockWindow2, document, globalThis.setTimeout, globalThis.clearTimeout, URL, Date);
    mockWindow2.__TABGRID_BOOT_FAIL__?.('initial_connect', 'offline');
    await flushAsync();
    await vi.advanceTimersByTimeAsync(60_000);
    await flushAsync();
    expect(replace2).not.toHaveBeenCalled();
    expect(document.querySelector('[data-tabgrid-recovery="1"]')?.textContent).toContain(
      'Could not reach coordinator after repeated attempts – check connection or URL'
    );
  });

  it('validates saved coordinatorUrl, cancels deferred autoResubscribe on stop(), and resets wakeLockNeedsGesture', async () => {
    installMockEventSource();
    window.localStorage.setItem('tabgrid.coordinatorUrl', 'javascript:alert(1)');
    window.sessionStorage.setItem(AUTO_RESUBSCRIBE_KEY, '1');

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const subscribeSpy = vi
      .spyOn(VolunteerNode.prototype, 'subscribe')
      .mockResolvedValue(makeWorker('w-1'));

    const store = createGridStore({
      initialCapabilities: SAMPLE_CAPS
    });

    // Invalid javascript: URL must be ignored and fall back to location origin.
    expect(store.coordinatorUrl()).toBe(window.location.origin.replace(/\/+$/, ''));

    // Cancel autoResubscribe before init finishes.
    await store.stop();
    await store.init();
    await flushAsync();
    expect(subscribeSpy).not.toHaveBeenCalled();

    expect(store.wakeLockNeedsGesture()).toBe(false);
    await store.dispose();
  });

  it('respects _rf=<n> query count when sessionStorage.getItem returns null without throwing', async () => {
    vi.useFakeTimers();
    document.body.innerHTML = '<div id="root"></div>';

    const noopStorage = {
      getItem: () => null,
      setItem: () => false,
      removeItem: () => {}
    };

    const fetchMock = vi.fn(async (input: string) => {
      if (input === '/api/diagnostics') {
        return new Response(JSON.stringify({ ok: true }), { status: 201 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    });

    const replace = vi.fn();
    const mockWindow = {
      sessionStorage: noopStorage,
      localStorage: window.localStorage,
      fetch: fetchMock,
      location: {
        href: 'http://127.0.0.1:8765/?_rf=4',
        pathname: '/',
        replace
      },
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    } as unknown as {
      __TABGRID_BOOT_FAIL__?: (phase: string, msg: string) => void;
    };

    const runner = new Function(
      'window',
      'document',
      'setTimeout',
      'clearTimeout',
      'URL',
      'Date',
      extractWatchdogScript()
    );
    runner(mockWindow, document, globalThis.setTimeout, globalThis.clearTimeout, URL, Date);

    mockWindow.__TABGRID_BOOT_FAIL__?.('initial_connect', 'offline');
    await flushAsync();
    await vi.advanceTimersByTimeAsync(60_000);
    await flushAsync();

    // _rf=4 + 1 = 5 -> MUST pause immediately without auto-reloading.
    expect(replace).not.toHaveBeenCalled();
    expect(document.querySelector('[data-tabgrid-recovery="1"]')?.textContent).toContain(
      'Could not reach coordinator after repeated attempts – check connection or URL'
    );
  });

  it('ignores stale same-origin pollHealth response after boot_timeout upgrades to initial_connect', async () => {
    vi.useFakeTimers();
    document.body.innerHTML = '<div id="root"></div>';
    window.localStorage.setItem('tabgrid.coordinatorUrl', 'http://192.168.1.99:9000');

    let resolveStaleHealth!: (res: Response) => void;
    let healthCall = 0;
    const requestedUrls: string[] = [];
    const fetchMock = vi.fn((input: string) => {
      requestedUrls.push(input);
      if (input === '/api/diagnostics') {
        return Promise.resolve(new Response(JSON.stringify({ ok: true }), { status: 201 }));
      }
      if (input.startsWith('/api/health?_t=')) {
        healthCall += 1;
        if (healthCall === 1) {
          return new Promise<Response>((resolve) => {
            resolveStaleHealth = resolve;
          });
        }
      }
      if (input.startsWith('http://192.168.1.99:9000/api/health?_t=')) {
        return Promise.resolve(
          new Response(JSON.stringify({ ok: true, buildVersion: 'v9' }), { status: 200 })
        );
      }
      if (input.startsWith('http://192.168.1.99:9000/api/snapshot?_t=')) {
        return Promise.resolve(new Response('{}', { status: 200 }));
      }
      return Promise.resolve(new Response('not found', { status: 404 }));
    });

    const { mockWindow, replace } = mountWatchdogInHarness({ fetchMock });

    // boot_timeout fires and kicks off same-origin /api/health (kept in flight).
    await vi.advanceTimersByTimeAsync(12_000);
    await flushAsync();
    await vi.advanceTimersByTimeAsync(5_000);
    await flushAsync();
    expect(healthCall).toBe(1);

    // Upgrade to initial_connect while same-origin health request is still in flight.
    mockWindow.__TABGRID_BOOT_FAIL__?.('initial_connect', 'Custom coord unreachable');

    // Now the stale same-origin health response resolves with buildVersion: 'stale-v1'.
    resolveStaleHealth(
      new Response(JSON.stringify({ ok: true, buildVersion: 'stale-v1' }), { status: 200 })
    );
    await flushAsync();

    // Must NOT latch brokenBuildVersion from the stale response.
    expect(window.sessionStorage.getItem('tabgrid.brokenBuildVersion')).toBeNull();
    expect(replace).not.toHaveBeenCalled();

    // Polling resumes cleanly for initial_connect against custom coordinator URL and reloads.
    await vi.advanceTimersByTimeAsync(10_000);
    await flushAsync();
    expect(
      requestedUrls.some((u) => u.startsWith('http://192.168.1.99:9000/api/health?_t='))
    ).toBe(true);
    expect(
      requestedUrls.some((u) => u.startsWith('http://192.168.1.99:9000/api/snapshot?_t='))
    ).toBe(true);
    expect(replace).toHaveBeenCalledTimes(1);
  });

  it('strips query/hash in coordinatorUrl, validates before cancelling autoResubscribe, guards overlapping applyCoordinatorUrl, and gates retryWakeLockFromGesture', async () => {
    installMockEventSource();
    window.sessionStorage.setItem(AUTO_RESUBSCRIBE_KEY, '1');

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const subscribeSpy = vi
      .spyOn(VolunteerNode.prototype, 'subscribe')
      .mockResolvedValue(makeWorker('w-old'));
    let stopCalls = 0;
    const stopResolvers: Array<() => void> = [];
    vi.spyOn(VolunteerNode.prototype, 'stopNow').mockImplementation(() => {
      stopCalls += 1;
      return new Promise<void>((resolve) => {
        stopResolvers.push(resolve);
      });
    });

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS
    });

    // Invalid URL must NOT cancel pending autoResubscribe.
    await store.applyCoordinatorUrl('ftp://invalid.local');
    await store.init();
    await flushAsync();
    expect(subscribeSpy).toHaveBeenCalledTimes(1);
    expect(store.workerId()).toBe('w-old');

    // Overlapping switches: first targets coord-a, second targets coord-b with query+hash.
    const switch1 = store.applyCoordinatorUrl('http://127.0.0.1:9001/a/?x=1#frag');
    const switch2 = store.applyCoordinatorUrl('http://127.0.0.1:9002/b/?y=2#top');
    for (const r of stopResolvers) {
      r();
    }
    await Promise.all([switch1, switch2]);
    expect(stopCalls).toBeGreaterThanOrEqual(1);
    expect(store.coordinatorUrl()).toBe('http://127.0.0.1:9002/b');
    expect(window.localStorage.getItem('tabgrid.coordinatorUrl')).toBe('http://127.0.0.1:9002/b');

    // Fresh switch clears old workerId before resubscribe resolves.
    subscribeSpy.mockRejectedValueOnce(new Error('offline'));
    const switch3 = store.applyCoordinatorUrl('http://127.0.0.1:9003/c?foo=bar#baz');
    await flushAsync();
    for (const r of stopResolvers) {
      r();
    }
    await switch3;
    expect(store.coordinatorUrl()).toBe('http://127.0.0.1:9003/c');
    expect(store.workerId()).toBeNull();

    // retryWakeLockFromGesture is a no-op when wakeLock disabled or node is idle.
    const wakeLockSpy = vi.fn(async () => true);
    const origWakeLock = Object.getOwnPropertyDescriptor(navigator, 'wakeLock');
    Object.defineProperty(navigator, 'wakeLock', {
      configurable: true,
      value: { request: wakeLockSpy }
    });
    try {
      store.setWakeLockEnabled(false);
      store.retryWakeLockFromGesture();
      await flushAsync();
      expect(wakeLockSpy).not.toHaveBeenCalled();

      store.setWakeLockEnabled(true);
      store.retryWakeLockFromGesture();
      await flushAsync();
      expect(wakeLockSpy).not.toHaveBeenCalled();
    } finally {
      if (origWakeLock) {
        Object.defineProperty(navigator, 'wakeLock', origWakeLock);
      } else {
        delete (navigator as { wakeLock?: unknown }).wakeLock;
      }
    }

    // stop() after dispose() does not emit a stale Stopped toast.
    await store.dispose();
    const toastsBefore = store.toasts().length;
    await store.stop();
    expect(store.toasts().length).toBe(toastsBefore);
  });

  it('polls /api/health while stuck in subscribing, reports 20s timeout diagnostic, and reloads with autoResubscribe=1 on newer buildVersion', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] });
    installMockEventSource();
    const navigateTo = vi.fn();
    let healthVersion = '0.1.0-v1';
    const healthCalls: string[] = [];
    const diagBodies: Array<Record<string, unknown>> = [];

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      if (url.includes('/api/health?_t=')) {
        healthCalls.push(url);
        expect(init?.cache).toBe('no-store');
        return new Response(JSON.stringify({ ok: true, buildVersion: healthVersion }), {
          status: 200
        });
      }
      if (url.endsWith('/api/diagnostics')) {
        if (init?.body) {
          diagBodies.push(JSON.parse(String(init.body)));
        }
        return new Response(JSON.stringify({ ok: true }), { status: 201 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    vi.spyOn(VolunteerNode.prototype, 'subscribe').mockImplementation(function (this: VolunteerNode) {
      // Transition node into 'subscribing' and never settle (simulates iOS Safari hang).
      (this as unknown as { setState: (s: string) => void }).setState('subscribing');
      return new Promise<WorkerRecord>(() => {});
    });
    vi.spyOn(VolunteerNode.prototype, 'drainAndStop').mockResolvedValue(undefined);

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS,
      navigateTo
    });

    await store.init();
    await flushAsync();

    // Start subscribing (hangs forever in 'subscribing').
    void store.subscribe();
    expect(store.nodeStatus()).toBe('subscribing');

    // First /api/health poll at 10s returns same buildVersion -> no reload, no timeout diagnostic yet.
    await vi.advanceTimersByTimeAsync(10_000);
    await flushAsync();
    expect(healthCalls).toHaveLength(1);
    expect(navigateTo).not.toHaveBeenCalled();
    expect(diagBodies.some((d) => d.category === 'worker_error')).toBe(false);

    // At 20s, subscribing-stuck timeout emits worker_error diagnostic, and 2nd health poll sees new buildVersion.
    healthVersion = '0.1.0-v2';
    await vi.advanceTimersByTimeAsync(10_000);
    await flushAsync();

    expect(diagBodies).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          source: 'engine',
          level: 'error',
          category: 'worker_error',
          message: 'Subscribe timed out after 20s'
        })
      ])
    );
    expect(healthCalls).toHaveLength(2);
    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBe('1');
    expect(window.sessionStorage.getItem(PENDING_RELOAD_FROM_KEY)).toBe('0.1.0-v1');
    expect(navigateTo).toHaveBeenCalledTimes(1);
    expect(new URL(String(navigateTo.mock.calls[0]?.[0])).searchParams.get('_v')).toMatch(/^\d+$/);

    await store.dispose();
  });

  it('polls /api/health while in error state, triggers cache-busted reload on newer buildVersion, and cleans up timers on dispose()', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] });
    installMockEventSource();
    const navigateTo = vi.fn();
    let healthVersion = '0.1.0-v1';
    const healthCalls: string[] = [];

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      if (url.includes('/api/health?_t=')) {
        healthCalls.push(url);
        expect(init?.cache).toBe('no-store');
        return new Response(JSON.stringify({ ok: true, buildVersion: healthVersion }), {
          status: 200
        });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    vi.spyOn(VolunteerNode.prototype, 'subscribe').mockRejectedValue(new Error('boom'));

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS,
      navigateTo
    });

    await store.init();
    await flushAsync();
    await store.subscribe();
    expect(store.nodeStatus()).toBe('error');

    // Poll at 10s sees same version -> no reload.
    await vi.advanceTimersByTimeAsync(10_000);
    await flushAsync();
    expect(healthCalls).toHaveLength(1);
    expect(navigateTo).not.toHaveBeenCalled();

    // Poll at 20s sees newer buildVersion -> triggers cache-busted reload.
    healthVersion = '0.1.0-v2';
    await vi.advanceTimersByTimeAsync(10_000);
    await flushAsync();
    expect(healthCalls).toHaveLength(2);
    expect(navigateTo).toHaveBeenCalledTimes(1);
    expect(new URL(String(navigateTo.mock.calls[0]?.[0])).searchParams.get('_v')).toMatch(/^\d+$/);

    await store.dispose();

    // Verify dispose() stops timers cleanly for a fresh error-state store.
    const healthCalls2: string[] = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      if (url.includes('/api/health?_t=')) {
        healthCalls2.push(url);
        return new Response(JSON.stringify({ ok: true, buildVersion: '0.1.0-v2' }), {
          status: 200
        });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const store2 = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS,
      navigateTo: vi.fn()
    });
    await store2.init();
    await flushAsync();
    await store2.subscribe();
    expect(store2.nodeStatus()).toBe('error');
    await store2.dispose();
    await vi.advanceTimersByTimeAsync(30_000);
    await flushAsync();
    expect(healthCalls2).toHaveLength(0);
  });
});

describe('zero-navigation soft reload', () => {
  it('parseBundleAssetsFromHtml extracts Vite module JS and CSS and rejects unsafe/cross-origin URLs', () => {
    const html = `
      <!doctype html>
      <html>
        <head>
          <link rel="icon" href="/favicon.svg">
          <link crossorigin href="/_ui/index-NEW.css" rel="stylesheet">
          <link rel="stylesheet" href="/_ui/index-NEW.css">
          <link rel="stylesheet" href="https://evil.example/bad.css">
          <link rel="stylesheet" href="//evil.example/proto.css">
          <link rel="stylesheet" href="javascript:alert(1)">
          <link rel="stylesheet" href="http://127.0.0.1:8765/_ui/extra.css?v=2">
          <script type="text/javascript" src="/legacy.js"></script>
          <script type="module" src="https://evil.example/xss.js"></script>
          <script type="module" src="javascript:alert(1)"></script>
          <script type="module" src="//evil.example/proto.js"></script>
          <script type="module" src="/\\evil.example/slash.js"></script>
          <script crossorigin src="/_ui/index-NEW.js" type="module"></script>
        </head>
        <body><div id="root"></div></body>
      </html>
    `;

    const parsed = parseBundleAssetsFromHtml(html, 'http://127.0.0.1:8765');
    expect(parsed).toEqual({
      scriptSrc: '/_ui/index-NEW.js',
      cssHrefs: ['/_ui/index-NEW.css', '/_ui/extra.css?v=2']
    });

    expect(
      parseBundleAssetsFromHtml(
        '<script type="module" src="data:text/javascript,alert(1)"></script>',
        'http://127.0.0.1:8765'
      )
    ).toEqual({ scriptSrc: null, cssHrefs: [] });

    expect(
      parseBundleAssetsFromHtml(
        '<script type="module" src="https://attacker.test/_ui/index.js"></script>',
        'http://127.0.0.1:8765'
      )
    ).toEqual({ scriptSrc: null, cssHrefs: [] });
  });

  it('performSoftReload fetches fresh HTML, swaps CSS, disposes old app, and imports cache-busted module', async () => {
    const order: string[] = [];
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      order.push('fetch');
      expect(String(input)).toMatch(/^\/\?_v=\d+$/);
      expect(init?.cache).toBe('no-store');
      expect(init?.signal).toBeDefined();
      return new Response(
        '<html><head><script type="module" crossorigin src="/_ui/index-NEW.js"></script><link rel="stylesheet" crossorigin href="/_ui/index-NEW.css"></head></html>',
        { status: 200 }
      );
    }) as unknown as typeof fetch;

    const swapStylesheets = vi.fn(async (hrefs: string[]) => {
      order.push(`css:${hrefs.join(',')}`);
    });
    const disposeCurrentApp = vi.fn(() => {
      order.push('dispose');
    });
    const importModule = vi.fn(async (url: string) => {
      order.push(`import:${url}`);
    });

    const ok = await performSoftReload({
      currentHref: 'http://127.0.0.1:8765/?tab=device',
      disposeCurrentApp,
      fetchImpl,
      swapStylesheets,
      importModule
    });

    expect(ok).toBe(true);
    expect(order[0]).toBe('fetch');
    expect(order[1]).toBe('css:/_ui/index-NEW.css');
    expect(order[2]).toBe('dispose');
    expect(order[3]).toMatch(/^import:\/_ui\/index-NEW\.js\?_v=\d+$/);
    expect(disposeCurrentApp).toHaveBeenCalledTimes(1);
    expect(importModule).toHaveBeenCalledTimes(1);
  });

  it('performSoftReload default stylesheet swap appends data-tabgrid-css="1" and removes old CSS after load', async () => {
    const oldLink = document.createElement('link');
    oldLink.rel = 'stylesheet';
    oldLink.href = '/_ui/index-OLD.css';
    document.head.appendChild(oldLink);

    const fetchImpl = vi.fn(async () =>
      new Response(
        '<html><head><script type="module" src="/_ui/index-NEW.js"></script><link rel="stylesheet" href="/_ui/index-NEW.css"></head></html>',
        { status: 200 }
      )
    ) as unknown as typeof fetch;
    const disposeCurrentApp = vi.fn();
    const importModule = vi.fn(async () => {});

    const reloadPromise = performSoftReload({
      currentHref: 'http://127.0.0.1:8765/',
      disposeCurrentApp,
      fetchImpl,
      importModule
    });

    await flushAsync();
    const hotLink = document.head.querySelector<HTMLLinkElement>('link[data-tabgrid-css="1"]');
    expect(hotLink).not.toBeNull();
    expect(hotLink?.getAttribute('href')).toBe('/_ui/index-NEW.css');
    // Old stylesheet remains until the new stylesheet finishes loading.
    expect(document.head.contains(oldLink)).toBe(true);

    hotLink!.dispatchEvent(new Event('load'));
    expect(await reloadPromise).toBe(true);
    expect(document.head.contains(oldLink)).toBe(false);
    expect(document.head.contains(hotLink)).toBe(true);
  });

  it('performSoftReload returns false when fetch fails, script tag is missing, or import throws', async () => {
    const disposeSpy = vi.fn();

    // Fetch error.
    expect(
      await performSoftReload({
        currentHref: 'http://127.0.0.1:8765/',
        disposeCurrentApp: disposeSpy,
        fetchImpl: vi.fn(async () => {
          throw new TypeError('offline');
        }) as unknown as typeof fetch,
        importModule: vi.fn()
      })
    ).toBe(false);
    expect(disposeSpy).not.toHaveBeenCalled();

    // Non-OK HTTP status.
    expect(
      await performSoftReload({
        currentHref: 'http://127.0.0.1:8765/',
        disposeCurrentApp: disposeSpy,
        fetchImpl: vi.fn(async () => new Response('err', { status: 503 })) as unknown as typeof fetch,
        importModule: vi.fn()
      })
    ).toBe(false);
    expect(disposeSpy).not.toHaveBeenCalled();

    // Missing or cross-origin module script tag.
    expect(
      await performSoftReload({
        currentHref: 'http://127.0.0.1:8765/',
        disposeCurrentApp: disposeSpy,
        fetchImpl: vi.fn(async () =>
          new Response(
            '<html><head><script type="module" src="https://evil.example/a.js"></script></head></html>',
            { status: 200 }
          )
        ) as unknown as typeof fetch,
        importModule: vi.fn()
      })
    ).toBe(false);
    expect(disposeSpy).not.toHaveBeenCalled();

    // Dynamic import throws.
    expect(
      await performSoftReload({
        currentHref: 'http://127.0.0.1:8765/',
        disposeCurrentApp: disposeSpy,
        fetchImpl: vi.fn(async () =>
          new Response(
            '<html><head><script type="module" src="/_ui/index-NEW.js"></script></head></html>',
            { status: 200 }
          )
        ) as unknown as typeof fetch,
        swapStylesheets: vi.fn(async () => {}),
        importModule: vi.fn(async () => {
          throw new Error('chunk load failed');
        })
      })
    ).toBe(false);
    expect(disposeSpy).toHaveBeenCalledTimes(1);
  });

  it('performSoftReload sets __TABGRID_ACTIVE_SCRIPT_SRC__ before importModule and restores it if import throws', async () => {
    const runtimeWin = window as TabgridRuntimeWindow;
    const origActive = runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__;
    try {
      runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__ = '/_ui/index-Prev1111.js';
      const fetchOk = () =>
        new Response(
          '<html><head><script type="module" src="/_ui/index-Next2222.js"></script></head></html>',
          { status: 200 }
        );

      let seenDuringImport: string | undefined;
      const ok = await performSoftReload({
        currentHref: 'http://127.0.0.1:8765/',
        disposeCurrentApp: vi.fn(),
        fetchImpl: vi.fn(async () => fetchOk()) as unknown as typeof fetch,
        swapStylesheets: vi.fn(async () => {}),
        importModule: vi.fn(async () => {
          seenDuringImport = runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__;
        })
      });
      expect(ok).toBe(true);
      expect(seenDuringImport).toBe('/_ui/index-Next2222.js');
      expect(runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__).toBe('/_ui/index-Next2222.js');

      const failOk = await performSoftReload({
        currentHref: 'http://127.0.0.1:8765/',
        disposeCurrentApp: vi.fn(),
        fetchImpl: vi.fn(async () =>
          new Response(
            '<html><head><script type="module" src="/_ui/index-Fail3333.js"></script></head></html>',
            { status: 200 }
          )
        ) as unknown as typeof fetch,
        swapStylesheets: vi.fn(async () => {}),
        importModule: vi.fn(async () => {
          expect(runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__).toBe('/_ui/index-Fail3333.js');
          throw new Error('import boom');
        })
      });
      expect(failOk).toBe(false);
      expect(runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__).toBe('/_ui/index-Next2222.js');
    } finally {
      if (origActive === undefined) {
        delete runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__;
      } else {
        runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__ = origActive;
      }
    }
  });

  it('gridStore soft reloads in place without navigateTo, preserves persistent WakeLockManager, and falls back to hard reload on failure', async () => {
    const sse = installMockEventSource();
    const navigateTo = vi.fn();

    const persistentWl = new WakeLockManager();
    const wlEnableSpy = vi.spyOn(persistentWl, 'enable').mockResolvedValue(true);
    const wlDisableSpy = vi.spyOn(persistentWl, 'disable').mockResolvedValue(undefined);
    const wlIsActiveSpy = vi.spyOn(persistentWl, 'isActive').mockReturnValue(true);
    const wlGetStateSpy = vi.spyOn(persistentWl, 'getState').mockReturnValue({
      active: true,
      needsGesture: false,
      layers: { native: true, video: true, audio: false, webLock: true }
    });
    const win = window as TabgridRuntimeWindow;
    win.__TABGRID_PERSISTENT_WAKELOCK__ = persistentWl;

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    vi.spyOn(VolunteerNode.prototype, 'subscribe').mockResolvedValue(makeWorker('w-soft'));
    const drainSpy = vi.spyOn(VolunteerNode.prototype, 'drainAndStop').mockImplementation(async function (this: VolunteerNode) {
      // Simulate VolunteerNode calling wakeLock.disable() during drainAndStop().
      await (this as unknown as { wakeLock: WakeLockManager }).wakeLock.disable();
    });
    vi.spyOn(VolunteerNode.prototype, 'getState').mockReturnValue('running');

    let resolveSoftReloadDone!: () => void;
    const softReloadDone = new Promise<void>((resolve) => {
      resolveSoftReloadDone = resolve;
    });
    const softReload = vi.fn(async () => {
      // Simulate main.tsx unmount calling store.dispose() while __TABGRID_SOFT_RELOAD_ACTIVE__ is set.
      expect(win.__TABGRID_SOFT_RELOAD_ACTIVE__).toBe(true);
      await store1.dispose();
      resolveSoftReloadDone();
      return true;
    });

    const store1 = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS,
      navigateTo,
      softReload
    });

    await store1.init();
    await flushAsync();
    await store1.subscribe();
    expect(store1.wakeLockActive()).toBe(true);

    sse.emit({
      type: 'worker.reload',
      timestamp: Date.now(),
      data: { reason: 'hot-deploy' }
    });
    await softReloadDone;
    await flushAsync();

    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBe('1');
    expect(drainSpy).toHaveBeenCalledTimes(1);
    expect(softReload).toHaveBeenCalledTimes(1);
    expect(navigateTo).not.toHaveBeenCalled();
    expect(wlDisableSpy).not.toHaveBeenCalled();
    expect(win.__TABGRID_PERSISTENT_WAKELOCK__).toBe(persistentWl);
    expect(win.__TABGRID_SOFT_RELOAD_ACTIVE__).toBeUndefined();

    // Newly mounted store reuses the exact same persistent WakeLockManager and sees active=true immediately.
    const store2 = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS,
      navigateTo,
      softReload: async () => false
    });
    expect(store2.wakeLockActive()).toBe(true);
    await store2.init();
    await flushAsync();
    expect(store2.workerId()).toBe('w-soft');

    // Soft reload failure immediately falls back to hard navigateTo with _v.
    sse.emit({
      type: 'worker.reload',
      timestamp: Date.now(),
      data: { reason: 'broken-soft-reload' }
    });
    await flushAsync();
    expect(navigateTo).toHaveBeenCalledTimes(1);
    expect(new URL(String(navigateTo.mock.calls[0]?.[0])).searchParams.get('_v')).toMatch(/^\d+$/);

    // Explicit Stop on a normal store disables the persistent WakeLockManager.
    const store3 = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS,
      navigateTo: vi.fn()
    });
    await store3.stop();
    expect(wlDisableSpy).toHaveBeenCalledTimes(1);
    await store3.dispose();
    expect(wlDisableSpy).toHaveBeenCalledTimes(2);
    await store2.dispose();

    wlEnableSpy.mockRestore();
    wlIsActiveSpy.mockRestore();
    wlGetStateSpy.mockRestore();
  });

  it('gridStore triggers softReload automatically when __TABGRID_APP_DISPOSE__ exists and navigateTo is not overridden', async () => {
    const sse = installMockEventSource();
    const disposeAppSpy = vi.fn();
    const win = window as TabgridRuntimeWindow;
    win.__TABGRID_APP_DISPOSE__ = disposeAppSpy;

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      if (url.startsWith('/?_v=')) {
        // Missing script tag triggers false return cleanly in jsdom without hitting real network.
        return new Response('<html><head></head></html>', { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const origLocation = window.location;
    const replaceSpy = vi.fn();
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: {
        ...origLocation,
        href: origLocation.href,
        origin: origLocation.origin,
        pathname: origLocation.pathname,
        search: origLocation.search,
        hash: origLocation.hash,
        replace: replaceSpy
      }
    });

    let store: ReturnType<typeof createGridStore> | undefined;
    try {
      store = createGridStore({
        initialCoordinatorUrl: 'http://127.0.0.1:8765',
        initialCapabilities: SAMPLE_CAPS
      });

      await store.init();
      await flushAsync();

      sse.emit({
        type: 'worker.reload',
        timestamp: Date.now(),
        data: { reason: 'default-soft-reload' }
      });
      await flushAsync(20);

      // Tried fetching /?_v=..., saw missing scriptSrc, returned false, fell back to location.replace.
      expect(
        (globalThis.fetch as unknown as ReturnType<typeof vi.fn>).mock.calls.some(([u]) =>
          String(u).startsWith('/?_v=')
        )
      ).toBe(true);
      expect(disposeAppSpy).not.toHaveBeenCalled();
      expect(replaceSpy).toHaveBeenCalledTimes(1);
      expect(String(replaceSpy.mock.calls[0]?.[0])).toMatch(/[?&]_v=\d+/);
    } finally {
      await store?.dispose();
      Object.defineProperty(window, 'location', {
        configurable: true,
        value: origLocation
      });
    }
  });

  it('worker.reload with mode: "hard" invokes window.location.reload() (never performSoftReload) while mode: "soft" invokes softReload', async () => {
    const sse = installMockEventSource();
    const disposeAppSpy = vi.fn();
    const win = window as TabgridRuntimeWindow;
    win.__TABGRID_APP_DISPOSE__ = disposeAppSpy;

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const origLocation = window.location;
    const reloadSpy = vi.fn();
    const replaceSpy = vi.fn();
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: {
        ...origLocation,
        href: origLocation.href,
        origin: origLocation.origin,
        pathname: origLocation.pathname,
        search: origLocation.search,
        hash: origLocation.hash,
        reload: reloadSpy,
        replace: replaceSpy
      }
    });

    let softStore: ReturnType<typeof createGridStore> | undefined;
    let hardStore: ReturnType<typeof createGridStore> | undefined;
    try {
      // 1) mode: 'soft' uses softReload and does NOT call window.location.reload().
      const softReload = vi.fn(async () => true);
      softStore = createGridStore({
        initialCoordinatorUrl: 'http://127.0.0.1:8765',
        initialCapabilities: SAMPLE_CAPS,
        softReload
      });
      await softStore.init();
      await flushAsync();

      sse.emit({
        type: 'worker.reload',
        timestamp: Date.now(),
        data: { reason: 'soft-update', mode: 'soft' }
      });
      await flushAsync();

      expect(softReload).toHaveBeenCalledTimes(1);
      expect(reloadSpy).not.toHaveBeenCalled();
      expect(replaceSpy).not.toHaveBeenCalled();
      await softStore.dispose();

      // 2) mode: 'hard' bypasses performSoftReload / __TABGRID_APP_DISPOSE__ and calls window.location.reload().
      const hardSoftReloadSpy = vi.fn(async () => true);
      hardStore = createGridStore({
        initialCoordinatorUrl: 'http://127.0.0.1:8765',
        initialCapabilities: SAMPLE_CAPS,
        softReload: hardSoftReloadSpy
      });
      await hardStore.init();
      await flushAsync();

      sse.emit({
        type: 'worker.reload',
        timestamp: Date.now(),
        data: { reason: 'wasm-memory-reset', mode: 'hard' }
      });
      await flushAsync();

      expect(hardSoftReloadSpy).not.toHaveBeenCalled();
      expect(disposeAppSpy).not.toHaveBeenCalled();
      expect(
        (globalThis.fetch as unknown as ReturnType<typeof vi.fn>).mock.calls.some(([u]) =>
          String(u).startsWith('/?_v=')
        )
      ).toBe(false);
      expect(reloadSpy).toHaveBeenCalledTimes(1);
      expect(replaceSpy).not.toHaveBeenCalled();
      expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBeNull();
    } finally {
      await softStore?.dispose();
      await hardStore?.dispose();
      Object.defineProperty(window, 'location', {
        configurable: true,
        value: origLocation
      });
    }
  });

  it('worker.reload with mode: "hard" and whenIdle: true waits for in-flight task completion before invoking hardReload', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const sse = installMockEventSource();
    const hardReload = vi.fn();
    const softReload = vi.fn(async () => true);

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    let resolveDrain!: () => void;
    const drainPromise = new Promise<void>((resolve) => {
      resolveDrain = resolve;
    });
    vi.spyOn(VolunteerNode.prototype, 'subscribe').mockResolvedValue(makeWorker('w-busy'));
    const drainSpy = vi
      .spyOn(VolunteerNode.prototype, 'drainAndStop')
      .mockReturnValue(drainPromise);
    vi.spyOn(VolunteerNode.prototype, 'getState').mockReturnValue('running');

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS,
      softReload,
      hardReload,
      reloadDrainTimeoutMs: 100
    });

    await store.init();
    await flushAsync();
    await store.subscribe();

    sse.emit({
      type: 'worker.reload',
      timestamp: Date.now(),
      data: { workerId: 'w-busy', reason: 'reset-wasm-when-idle', mode: 'hard', whenIdle: true }
    });
    await flushAsync();

    // Even well past reloadDrainTimeoutMs (100ms), whenIdle waits for drainAndStop() to finish.
    await vi.advanceTimersByTimeAsync(500);
    await flushAsync();
    expect(drainSpy).toHaveBeenCalledTimes(1);
    expect(hardReload).not.toHaveBeenCalled();
    expect(softReload).not.toHaveBeenCalled();

    // Once the in-flight task finishes and drainAndStop resolves, hardReload triggers.
    resolveDrain();
    await flushAsync();

    expect(window.sessionStorage.getItem(AUTO_RESUBSCRIBE_KEY)).toBe('1');
    expect(hardReload).toHaveBeenCalledTimes(1);
    expect(softReload).not.toHaveBeenCalled();

    await store.dispose();
  });

  it('reuses a cross-bundle duck-typed WakeLockManager matching WAKE_LOCK_API_VERSION without calling disable', async () => {
    installMockEventSource();
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const disableSpy = vi.fn(async () => {});
    const enableSpy = vi.fn(async () => true);
    const duckTypedV2 = {
      wakeLockApiVersion: WAKE_LOCK_API_VERSION,
      enable: enableSpy,
      disable: disableSpy,
      isActive: () => true,
      getNeedsGesture: () => false,
      getLastNativeError: () => null,
      getState: () => ({
        active: true,
        needsGesture: false,
        layers: { native: true, video: false, audio: false, webLock: true }
      }),
      onStateChange: () => () => {}
    };
    const win = window as TabgridRuntimeWindow;
    win.__TABGRID_PERSISTENT_WAKELOCK__ = duckTypedV2;

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS
    });
    expect(store.wakeLockActive()).toBe(true);
    expect(win.__TABGRID_PERSISTENT_WAKELOCK__).toBe(duckTypedV2);
    expect(disableSpy).not.toHaveBeenCalled();

    await store.dispose();
  });

  it('disables and replaces an incompatible legacy v1 persistent WakeLockManager', async () => {
    installMockEventSource();
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const legacyDisable = vi.fn(async () => {});
    const legacyV1 = {
      enable: vi.fn(async () => true),
      disable: legacyDisable,
      isActive: () => true,
      getState: () => ({ active: true, needsGesture: false }),
      onStateChange: () => () => {}
    };
    const win = window as TabgridRuntimeWindow;
    win.__TABGRID_PERSISTENT_WAKELOCK__ = legacyV1;

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: SAMPLE_CAPS
    });
    expect(legacyDisable).toHaveBeenCalledTimes(1);
    expect(win.__TABGRID_PERSISTENT_WAKELOCK__).not.toBe(legacyV1);
    expect(win.__TABGRID_PERSISTENT_WAKELOCK__).toBeInstanceOf(WakeLockManager);

    await store.dispose();
  });

  it('retryWakeLockFromGesture forwards fromGesture: true and keeps wakeLockNeedsGesture true when only media fallback is active', async () => {
    installMockEventSource();
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const enableSpy = vi.fn(async () => true);
    const duckTypedV2 = {
      wakeLockApiVersion: WAKE_LOCK_API_VERSION,
      enable: enableSpy,
      disable: vi.fn(async () => {}),
      isActive: () => true,
      getNeedsGesture: () => true,
      getLastNativeError: () => 'NotAllowedError: denied',
      getState: () => ({
        active: true,
        needsGesture: true,
        layers: { native: false, video: true, audio: false, webLock: false }
      }),
      onStateChange: () => () => {}
    };
    const win = window as TabgridRuntimeWindow;
    win.__TABGRID_PERSISTENT_WAKELOCK__ = duckTypedV2;

    let emitNodeState: ((state: string, snapshot: unknown) => void) | undefined;
    vi.spyOn(VolunteerNode.prototype, 'onStateChange').mockImplementation((listener) => {
      emitNodeState = listener as (state: string, snapshot: unknown) => void;
      return () => {
        emitNodeState = undefined;
      };
    });
    const worker = makeWorker('w-gesture');
    vi.spyOn(VolunteerNode.prototype, 'subscribe').mockImplementation(async () => {
      emitNodeState?.('running', {
        state: 'running',
        worker,
        capabilities: { ...SAMPLE_CAPS, platform: 'ios', wakeLock: true },
        wakeLockActive: true,
        wakeLockNeedsGesture: true,
        activeTasks: [],
        telemetry: { completed: 0, failed: 0, avgMs: 0, samples: [] },
        reconnectAttempts: 0,
        lastTelemetry: null,
        lastError: null
      });
      return worker;
    });
    vi.spyOn(VolunteerNode.prototype, 'getState').mockReturnValue('running');

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: { ...SAMPLE_CAPS, platform: 'ios', wakeLock: true }
    });
    try {
      await store.init();
      await flushAsync();
      await store.subscribe();
      expect(store.nodeStatus()).toBe('online');

      enableSpy.mockClear();
      store.retryWakeLockFromGesture();
      await flushAsync();

      expect(enableSpy).toHaveBeenCalledWith({ fromGesture: true });
      expect(store.wakeLockActive()).toBe(true);
      expect(store.wakeLockNeedsGesture()).toBe(true);
    } finally {
      await store.dispose();
    }
  });
});

describe('localStorage auto-resubscribe persistence across Jetsam/crash reloads', () => {
  it('persists tabgrid.subscribed in localStorage, survives dispose()/reload without sessionStorage, and clears only on explicit drain()/stop()', async () => {
    installMockEventSource();
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    const subscribeSpy = vi
      .spyOn(VolunteerNode.prototype, 'subscribe')
      .mockResolvedValue(makeWorker('w-ipad'));
    vi.spyOn(VolunteerNode.prototype, 'drainAndStop').mockResolvedValue(undefined);
    vi.spyOn(VolunteerNode.prototype, 'stopNow').mockResolvedValue(undefined);

    const store1 = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: { ...SAMPLE_CAPS, platform: 'ios', memoryGb: 1 }
    });
    await store1.init();
    await flushAsync();
    expect(getPersistedSubscribed()).toBe(false);

    await store1.subscribe();
    expect(window.localStorage.getItem(SUBSCRIBED_STORAGE_KEY)).toBe('1');
    expect(getPersistedSubscribed()).toBe(true);

    // Simulate OS Jetsam tab kill + fresh reload (dispose does NOT clear localStorage, sessionStorage is empty).
    await store1.dispose();
    window.sessionStorage.clear();
    expect(getPersistedSubscribed()).toBe(true);

    const store2 = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: { ...SAMPLE_CAPS, platform: 'ios', memoryGb: 1 }
    });
    await store2.init();
    await flushAsync();
    expect(subscribeSpy).toHaveBeenCalledTimes(2);
    expect(store2.workerId()).toBe('w-ipad');

    // Explicit drain() clears localStorage persistence.
    await store2.drain();
    expect(window.localStorage.getItem(SUBSCRIBED_STORAGE_KEY)).toBeNull();
    expect(getPersistedSubscribed()).toBe(false);
    await store2.dispose();

    // Fresh store after explicit drain does NOT auto-resubscribe.
    const store3 = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: { ...SAMPLE_CAPS, platform: 'ios', memoryGb: 1 }
    });
    await store3.init();
    await flushAsync();
    expect(subscribeSpy).toHaveBeenCalledTimes(2);

    // Subscribe again, then explicit stop() also clears persistence.
    await store3.subscribe();
    expect(getPersistedSubscribed()).toBe(true);
    await store3.stop();
    expect(getPersistedSubscribed()).toBe(false);
    await store3.dispose();
  });

  it('auto-resubscribes cleanly even when iOS Wake Lock rejects with NotAllowedError and retries transient subscribe failures', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    installMockEventSource();
    setPersistedSubscribed(true);

    const origWakeLock = Object.getOwnPropertyDescriptor(navigator, 'wakeLock');
    Object.defineProperty(navigator, 'wakeLock', {
      configurable: true,
      value: {
        request: vi.fn().mockRejectedValue(new DOMException('NotAllowedError', 'NotAllowedError'))
      }
    });

    try {
      globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).endsWith('/api/snapshot')) {
          return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
        }
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }) as unknown as typeof fetch;

      let attempts = 0;
      vi.spyOn(VolunteerNode.prototype, 'subscribe').mockImplementation(async function (this: VolunteerNode) {
        attempts += 1;
        if (attempts === 1) {
          throw new Error('Transient register failure');
        }
        return makeWorker('w-recovered');
      });

      const store = createGridStore({
        initialCoordinatorUrl: 'http://127.0.0.1:8765',
        initialCapabilities: { ...SAMPLE_CAPS, platform: 'ios', wakeLock: true }
      });

      await store.init();
      await flushAsync();
      expect(attempts).toBe(1);
      expect(store.nodeStatus()).toBe('error');

      // Backoff retry at 3s recovers automatically without user tap!
      await vi.advanceTimersByTimeAsync(3_000);
      await flushAsync();
      expect(attempts).toBe(2);
      expect(store.workerId()).toBe('w-recovered');

      // If node drops back to idle/error, pageshow (bfcache) or visibilitychange triggers recovery.
      await store.dispose();
    } finally {
      if (origWakeLock) {
        Object.defineProperty(navigator, 'wakeLock', origWakeLock);
      } else {
        delete (navigator as { wakeLock?: unknown }).wakeLock;
      }
    }
  });

  it('auto-resubscribes on pageshow (bfcache restore) and visibilitychange when persisted subscribed', async () => {
    installMockEventSource();
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    let failFirst = true;
    const subscribeSpy = vi
      .spyOn(VolunteerNode.prototype, 'subscribe')
      .mockImplementation(async () => {
        if (failFirst) {
          failFirst = false;
          throw new Error('offline during restore');
        }
        return makeWorker('w-bfcache');
      });

    setPersistedSubscribed(true);
    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: { ...SAMPLE_CAPS, platform: 'ios' }
    });
    await store.init();
    await flushAsync();
    expect(subscribeSpy).toHaveBeenCalledTimes(1);
    expect(store.nodeStatus()).toBe('error');

    const pageShowEvent = new Event('pageshow') as PageTransitionEvent;
    Object.defineProperty(pageShowEvent, 'persisted', { value: true });
    window.dispatchEvent(pageShowEvent);
    await flushAsync();
    expect(subscribeSpy).toHaveBeenCalledTimes(2);
    expect(store.workerId()).toBe('w-bfcache');

    await store.dispose();
  });

  it('configures browser VolunteerNode with gpuConcurrency: 1 to prevent overlapping WebGPU leases', async () => {
    installMockEventSource();
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/api/snapshot')) {
        return new Response(JSON.stringify(makeSnapshot('0.1.0-v1')), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    }) as unknown as typeof fetch;

    let observedGpuConcurrency: number | undefined;
    vi.spyOn(VolunteerNode.prototype, 'subscribe').mockImplementation(async function (
      this: VolunteerNode
    ) {
      observedGpuConcurrency = this.getGpuConcurrency();
      return makeWorker('w-gpu-cap');
    });

    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      initialCapabilities: { ...SAMPLE_CAPS, platform: 'macos', webgpu: true }
    });
    await store.init();
    await store.subscribe();
    expect(observedGpuConcurrency).toBe(1);
    await store.dispose();
  });
});
