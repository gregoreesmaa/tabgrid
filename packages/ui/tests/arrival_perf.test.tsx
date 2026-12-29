/// <reference types="node" />
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import '@testing-library/jest-dom/vitest';
import { cleanup, render, screen } from '@solidjs/testing-library';
import { createEffect, createRoot, createSignal } from 'solid-js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { GridEvent, JobRecord, RunnerPerformanceTelemetry, TaskRecord, WorkerRecord } from '@tabgrid/protocol';
import { GridClient } from '@tabgrid/engine';
import {
  VolunteerHero,
  type ActiveTaskView,
  type RecentRunView,
  type ThroughputSample
} from '../src/components/VolunteerHero';
import { createGridStore } from '../src/state/gridStore';

function makeTask(id: string, key = id): TaskRecord {
  return {
    id,
    jobId: 'job-burst',
    key,
    executor: 'js-module',
    payload: {},
    assets: [],
    status: 'leased',
    priority: 0,
    attempts: 1,
    maxAttempts: 3,
    timeoutMs: 30_000,
    progress: 0,
    createdAt: Date.now(),
    updatedAt: Date.now()
  };
}

function makeWorker(id: string, status: WorkerRecord['status'] = 'online'): WorkerRecord {
  return {
    id,
    name: `node-${id}`,
    status,
    capabilities: {
      webgpu: false,
      shaderF16: false,
      maxBufferSize: 0,
      wasmSimd: true,
      cores: 4,
      memoryGb: 8,
      opfs: false,
      wakeLock: false,
      platform: 'ios',
      gpuVendor: 'apple',
      gpuRenderer: 'apple-gpu',
      cpuGflops: 25,
      gpuGflops: 0,
      tags: ['auto']
    },
    completedTasks: 0,
    failedTasks: 0,
    lastHeartbeatAt: Date.now(),
    connectedAt: Date.now()
  };
}

function makeJob(id: string, completedTasks = 0, totalTasks = 24): JobRecord {
  return {
    id,
    name: `job-${id}`,
    status: completedTasks >= totalTasks ? 'completed' : 'running',
    priority: 0,
    totalTasks,
    pendingTasks: Math.max(0, totalTasks - completedTasks),
    leasedTasks: 0,
    completedTasks,
    failedTasks: 0,
    cancelledTasks: 0,
    createdAt: Date.now(),
    updatedAt: Date.now()
  };
}

describe('Task-arrival UI freeze & burst regression tests', () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('handles a rapid burst of 24 task arrivals in VolunteerHero with zero DOM teardown, bounded timers, and no nowMs/prop thrash', () => {
    vi.useFakeTimers();
    const origRaf = window.requestAnimationFrame;
    const origCancelRaf = window.cancelAnimationFrame;
    const origMatchMedia = window.matchMedia;

    const rafQueue = new Map<number, FrameRequestCallback>();
    let nextRafId = 1;
    window.requestAnimationFrame = vi.fn((cb: FrameRequestCallback) => {
      const id = nextRafId++;
      rafQueue.set(id, cb);
      return id;
    });
    window.cancelAnimationFrame = vi.fn((id: number) => {
      rafQueue.delete(id);
    });
    window.matchMedia = vi.fn(() => ({
      matches: false,
      media: '',
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn()
    })) as unknown as typeof window.matchMedia;

    const flushRaf = () => {
      const batch = [...rafQueue.entries()];
      rafQueue.clear();
      for (const [, cb] of batch) {
        cb(performance.now());
      }
    };

    try {
      const [activeTasks, setActiveTasks] = createSignal<ActiveTaskView[]>([]);
      const [recentRuns, setRecentRuns] = createSignal<RecentRunView[]>([]);
      const [completedCount, setCompletedCount] = createSignal(0);
      const [avgDurationMs, setAvgDurationMs] = createSignal<number | null>(null);
      const [telemetry, setTelemetry] = createSignal<RunnerPerformanceTelemetry | null>(null);
      const [samples, setSamples] = createSignal<ThroughputSample[]>([]);

      const { container } = render(() => (
        <VolunteerHero
          status="busy"
          workerId="w-1"
          deviceName="iPad"
          concurrency={8}
          wakeLockEnabled={false}
          wakeLockSupported={false}
          wakeLockActive={false}
          tagsInput=""
          coordinatorUrl="http://127.0.0.1:8765"
          activeTasks={activeTasks()}
          recentRuns={recentRuns()}
          completedCount={completedCount()}
          failedCount={0}
          avgDurationMs={avgDurationMs()}
          errorMessage={null}
          lastTelemetry={telemetry()}
          throughputSamples={samples()}
          onDeviceNameChange={vi.fn()}
          onConcurrencyChange={vi.fn()}
          onWakeLockToggle={vi.fn()}
          onTagsInputChange={vi.fn()}
          onCoordinatorUrlApply={vi.fn()}
          onSubscribe={vi.fn()}
          onPause={vi.fn()}
          onResume={vi.fn()}
          onDrain={vi.fn()}
          onStop={vi.fn()}
        />
      ));

      // Burst of 24 tasks arrives at once
      const now = Date.now();
      const burst: ActiveTaskView[] = Array.from({ length: 24 }, (_, idx) => ({
        task: makeTask(`task-${idx}`, `shard-${idx}`),
        progress: 0,
        startedAt: now
      }));
      setActiveTasks(burst);

      const primaryList = screen.getByTestId('recent-local-runs');
      const initialNodes = new Map<string, HTMLLIElement>();
      for (let i = 0; i < 24; i += 1) {
        const el = primaryList.querySelector(`li[data-task-id="task-${i}"]`) as HTMLLIElement;
        expect(el).toBeTruthy();
        expect(el).toHaveAttribute('data-phase', 'entering');
        initialNodes.set(`task-${i}`, el);
      }

      // Bounded stagger: all 24 rows open within <= 4 * 160ms = 640ms + double-rAF
      flushRaf();
      flushRaf();
      expect(initialNodes.get('task-0')).toHaveAttribute('data-phase', 'open');

      vi.advanceTimersByTime(640);
      flushRaf();
      flushRaf();
      for (let i = 0; i < 24; i += 1) {
        expect(initialNodes.get(`task-${i}`)).toHaveAttribute('data-phase', 'open');
      }

      // Progress updates + unrelated prop updates + nowMs 250ms/1000ms ticks must NEVER recreate DOM nodes or reset phase
      const rafCallsBeforeTicks = (window.requestAnimationFrame as ReturnType<typeof vi.fn>).mock.calls.length;
      setActiveTasks(
        burst.map((entry, idx) => ({
          ...entry,
          progress: (idx + 1) / 24
        }))
      );
      setCompletedCount(5);
      setAvgDurationMs(42);
      setTelemetry({
        sampledAt: Date.now(),
        networkRttMs: 14,
        heapUsedMb: 48,
        heapTotalMb: 128,
        cpuLoadPct: 22,
        activeLanes: 8,
        maxLanes: 8,
        tasksPerMin: 18,
        avgTaskMs: 42,
        connectionState: 'connected'
      });
      setSamples([
        { timestamp: now, tasksPerMin: 12, avgMs: 40, activeLanes: 8 },
        { timestamp: now + 1000, tasksPerMin: 18, avgMs: 42, activeLanes: 8 }
      ]);

      // Advance multiple nowMs ticks
      vi.advanceTimersByTime(3000);

      for (let i = 0; i < 24; i += 1) {
        const currentEl = primaryList.querySelector(`li[data-task-id="task-${i}"]`) as HTMLLIElement;
        expect(currentEl).toBe(initialNodes.get(`task-${i}`));
        expect(currentEl).toHaveAttribute('data-phase', 'open');
      }
      expect((window.requestAnimationFrame as ReturnType<typeof vi.fn>).mock.calls.length).toBe(
        rafCallsBeforeTicks
      );

      // Complete all 24 tasks cleanly without errors
      setActiveTasks([]);
      setRecentRuns(
        Array.from({ length: 24 }, (_, idx) => ({
          taskId: `task-${idx}`,
          key: `shard-${idx}`,
          executor: 'js-module',
          status: 'completed' as const,
          durationMs: 35,
          finishedAt: Date.now()
        }))
      );
      vi.advanceTimersByTime(1500);
      expect(container.querySelectorAll('li').length).toBeGreaterThan(0);
    } finally {
      window.requestAnimationFrame = origRaf;
      window.cancelAnimationFrame = origCancelRaf;
      window.matchMedia = origMatchMedia;
    }
  });

  it('coalesces 50 rapid SSE burst events in gridStore into a single reactive flush without losing final state', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] });
    const origRaf = window.requestAnimationFrame;
    const origCancelRaf = window.cancelAnimationFrame;

    const rafQueue: FrameRequestCallback[] = [];
    window.requestAnimationFrame = vi.fn((cb: FrameRequestCallback) => {
      rafQueue.push(cb);
      return rafQueue.length;
    });
    window.cancelAnimationFrame = vi.fn();

    let emitSse: ((ev: GridEvent) => void) | null = null;
    vi.spyOn(GridClient.prototype, 'getSnapshot').mockResolvedValue({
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
      recentTasks: [],
      timestamp: Date.now(),
      buildVersion: 'test-v1'
    });
    vi.spyOn(GridClient.prototype, 'subscribeEvents').mockImplementation((onEvent) => {
      emitSse = onEvent;
      return () => {
        emitSse = null;
      };
    });

    try {
      let workerUpdates = 0;
      let jobUpdates = 0;
      let activityUpdates = 0;

      await new Promise<void>((resolve, reject) => {
        createRoot((disposeRoot) => {
          void (async () => {
            try {
              const store = createGridStore({
                initialCoordinatorUrl: 'http://127.0.0.1:8765'
              });

              createEffect(() => {
                store.workers();
                workerUpdates += 1;
              });
              createEffect(() => {
                store.jobs();
                jobUpdates += 1;
              });
              createEffect(() => {
                store.activity();
                activityUpdates += 1;
              });

              // Kick off SSE subscription (skip full capability probe wait)
              void store.init();
              await Promise.resolve();
              expect(emitSse).not.toBeNull();

              // Reset counters after initial mount/snapshot
              workerUpdates = 0;
              jobUpdates = 0;
              activityUpdates = 0;

              // Emit 50 rapid SSE events synchronously in one burst
              const now = Date.now();
              for (let i = 0; i < 10; i += 1) {
                emitSse!({
                  type: 'worker.registered',
                  timestamp: now + i,
                  data: makeWorker(`w-${i}`, 'online')
                });
              }
              for (let i = 0; i < 15; i += 1) {
                emitSse!({
                  type: 'worker.updated',
                  timestamp: now + 10 + i,
                  data: { ...makeWorker(`w-${i % 10}`, 'busy'), completedTasks: i + 1 }
                });
              }
              emitSse!({
                type: 'worker.offline',
                timestamp: now + 26,
                data: { workerId: 'w-0' }
              });
              emitSse!({
                type: 'job.created',
                timestamp: now + 27,
                data: makeJob('job-1', 0, 20)
              });
              for (let i = 1; i <= 12; i += 1) {
                emitSse!({
                  type: 'job.updated',
                  timestamp: now + 27 + i,
                  data: makeJob('job-1', i, 20)
                });
              }
              for (let i = 0; i < 11; i += 1) {
                emitSse!({
                  type: 'task.completed',
                  timestamp: now + 40 + i,
                  data: {
                    taskId: `task-done-${i}`,
                    jobId: 'job-1',
                    workerId: `w-${i % 10}`,
                    durationMs: 25
                  }
                });
              }

              // Before next animation frame, zero reactive updates have fired yet
              expect(workerUpdates).toBe(0);
              expect(jobUpdates).toBe(0);
              expect(activityUpdates).toBe(0);
              expect(rafQueue.length).toBe(1);

              // Flush animation frame -> all 50 events coalesce into exactly 1 batched update per signal
              rafQueue.shift()!(16);

              expect(workerUpdates).toBe(1);
              expect(jobUpdates).toBe(1);
              expect(activityUpdates).toBe(1);

              // Verify exact final state preserved with zero lost updates
              expect(store.workers()).toHaveLength(10);
              expect(store.workers().find((w) => w.id === 'w-0')?.status).toBe('offline');
              expect(store.workers().find((w) => w.id === 'w-4')?.completedTasks).toBe(15);
              expect(store.jobs()).toHaveLength(1);
              expect(store.jobs()[0]?.completedTasks).toBe(12);
              expect(store.activity().length).toBeGreaterThanOrEqual(13);

              // Also verify 50ms timeout fallback when rAF does not fire
              workerUpdates = 0;
              emitSse!({
                type: 'worker.updated',
                timestamp: now + 100,
                data: { ...makeWorker('w-1', 'online'), completedTasks: 99 }
              });
              expect(workerUpdates).toBe(0);
              vi.advanceTimersByTime(50);
              expect(workerUpdates).toBe(1);
              expect(store.workers().find((w) => w.id === 'w-1')?.completedTasks).toBe(99);

              await store.dispose();
              disposeRoot();
              resolve();
            } catch (err) {
              disposeRoot();
              reject(err);
            }
          })();
        });
      });
    } finally {
      window.requestAnimationFrame = origRaf;
      window.cancelAnimationFrame = origCancelRaf;
    }
  });

  it('debounces rapid localStorage preference writes in gridStore and flushes on dispose', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval'] });
    const setItemSpy = vi.spyOn(Storage.prototype, 'setItem');

    await new Promise<void>((resolve, reject) => {
      createRoot((disposeRoot) => {
        void (async () => {
          try {
            const store = createGridStore({
              initialCoordinatorUrl: 'http://127.0.0.1:8765'
            });
            setItemSpy.mockClear();

            // Simulate 10 rapid keystrokes in Device Name
            const chars = ['i', 'P', 'a', 'd', '-', 'P', 'r', 'o', '-', '1'];
            let draft = '';
            for (const ch of chars) {
              draft += ch;
              store.setDeviceName(draft);
            }

            // No synchronous localStorage.setItem stall during typing
            expect(setItemSpy).not.toHaveBeenCalled();

            vi.advanceTimersByTime(120);
            expect(setItemSpy).toHaveBeenCalledTimes(1);
            expect(setItemSpy).toHaveBeenCalledWith('tabgrid.deviceName', 'iPad-Pro-1');

            // Pending write before debounce expires is flushed on dispose
            setItemSpy.mockClear();
            store.setConcurrency(4);
            expect(setItemSpy).not.toHaveBeenCalled();
            await store.dispose();
            expect(setItemSpy).toHaveBeenCalledWith('tabgrid.concurrency', '4');

            disposeRoot();
            resolve();
          } catch (err) {
            disposeRoot();
            reject(err);
          }
        })();
      });
    });
  });

  it('isolates feed list/slot painting and scopes will-change to active transitions in app.css', () => {
    const cssPath = resolve(process.cwd(), 'src/styles/app.css');
    const css = readFileSync(cssPath, 'utf8');

    const feedListBlock = css.match(/ol\.tg-feed-list\s*\{[^}]*\}/)?.[0] ?? '';
    const feedSlotBlock = css.match(/ol\.tg-feed-list\s*>\s*\.tg-feed-slot\s*\{[^}]*\}/)?.[0] ?? '';
    const activePhaseBlock =
      css.match(
        /ol\.tg-feed-list\s*>\s*\.tg-feed-slot\[data-phase="entering"\],\s*ol\.tg-feed-list\s*>\s*\.tg-feed-slot\[data-phase="exiting"\]\s*\{[^}]*\}/
      )?.[0] ?? '';

    expect(feedListBlock).toContain('contain: layout style paint;');
    expect(feedSlotBlock).toContain('contain: layout style paint;');
    expect(feedSlotBlock).not.toContain('will-change');
    expect(activePhaseBlock).toContain('will-change: transform, opacity;');

    const viewportBlock = css.match(/\.tg-feed-viewport\s*\{[^}]*\}/)?.[0] ?? '';
    const enteringBlock =
      css.match(/ol\.tg-feed-list\s*>\s*\.tg-feed-slot\[data-phase="entering"\]\s*\{[^}]*\}/)?.[0] ??
      '';
    expect(viewportBlock).toContain('max-height: 182px;');
    expect(viewportBlock).toContain('overflow-y: auto;');
    expect(enteringBlock).toContain('var(--tg-slot-index, 0)');
    expect(enteringBlock).not.toContain('-14px');
  });

  it('bounds the 8-lane tasklist viewport and pins surviving active rows to their slots', () => {
    const now = Date.now();
    const makeActive = (id: string): ActiveTaskView => ({
      task: makeTask(id, `lane-${id}`),
      progress: 0.25,
      startedAt: now
    });

    const initial = Array.from({ length: 8 }, (_, idx) => makeActive(`t${idx}`));
    const [activeTasks, setActiveTasks] = createSignal<ActiveTaskView[]>(initial);

    render(() => (
      <VolunteerHero
        status="busy"
        workerId="w-8"
        deviceName="Desktop"
        concurrency={8}
        wakeLockEnabled={false}
        wakeLockSupported={false}
        wakeLockActive={false}
        tagsInput=""
        coordinatorUrl="http://127.0.0.1:8765"
        activeTasks={activeTasks()}
        recentRuns={[]}
        completedCount={0}
        failedCount={0}
        avgDurationMs={null}
        errorMessage={null}
        lastTelemetry={null}
        throughputSamples={[]}
        onDeviceNameChange={vi.fn()}
        onConcurrencyChange={vi.fn()}
        onWakeLockToggle={vi.fn()}
        onTagsInputChange={vi.fn()}
        onCoordinatorUrlApply={vi.fn()}
        onSubscribe={vi.fn()}
        onPause={vi.fn()}
        onResume={vi.fn()}
        onDrain={vi.fn()}
        onStop={vi.fn()}
      />
    ));

    const viewport = screen.getByTestId('feed-viewport');
    expect(viewport).toHaveClass('tg-feed-viewport');
    expect(screen.getByTestId('feed-footer-slot')).toHaveTextContent(
      '8 active lanes · scroll for more'
    );

    const primaryList = screen.getByTestId('recent-local-runs');
    const nodesBefore = new Map<string, HTMLLIElement>();
    for (let i = 0; i < 8; i += 1) {
      const el = primaryList.querySelector(`li[data-task-id="t${i}"]`) as HTMLLIElement;
      expect(el).toBeTruthy();
      expect(el).toHaveAttribute('data-slot-index', String(i));
      nodesBefore.set(`t${i}`, el);
    }

    // Replace t0 with t8 -> t8 reuses vacated slot 0 while t1..t7 stay pinned to slots 1..7
    setActiveTasks([...initial.slice(1), makeActive('t8')]);

    const t8El = primaryList.querySelector('li[data-task-id="t8"]') as HTMLLIElement;
    expect(t8El).toBeTruthy();
    expect(t8El).toHaveAttribute('data-slot-index', '0');

    for (let i = 1; i < 8; i += 1) {
      const currentEl = primaryList.querySelector(`li[data-task-id="t${i}"]`) as HTMLLIElement;
      expect(currentEl).toBe(nodesBefore.get(`t${i}`));
      expect(currentEl).toHaveAttribute('data-slot-index', String(i));
    }
  });
});
