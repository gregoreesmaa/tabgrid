// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@solidjs/testing-library';
import { createSignal } from 'solid-js';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { JobSpec } from '@tabgrid/protocol';
import { App } from '../src/App';
import { CommandPalette, type CommandItem } from '../src/components/CommandPalette';
import { EnqueueModal } from '../src/components/EnqueueModal';
import { TerminalJoinCard } from '../src/components/TerminalJoinCard';
import { createGridStore } from '../src/state/gridStore';

const originalFetch = globalThis.fetch;
const originalEventSource = globalThis.EventSource;
const originalMatchMedia = window.matchMedia;

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  globalThis.fetch = originalFetch;
  globalThis.EventSource = originalEventSource;
  window.matchMedia = originalMatchMedia;
  window.localStorage.clear();
  window.sessionStorage.clear();
  delete document.documentElement.dataset.theme;
  document.head.querySelectorAll('meta[data-wave10-theme="1"]').forEach((el) => el.remove());
  vi.restoreAllMocks();
});

function installMockNetwork() {
  globalThis.EventSource = class MockEventSource {
    close() {}
    addEventListener() {}
    removeEventListener() {}
  } as unknown as typeof EventSource;

  globalThis.fetch = vi.fn(async () => {
    return new Response(
      JSON.stringify({
        timestamp: Date.now(),
        stats: {
          onlineWorkers: 0,
          busyWorkers: 0,
          totalJobs: 0,
          activeJobs: 0,
          pendingTasks: 0,
          leasedTasks: 0,
          completedTasks: 0,
          failedTasks: 0
        },
        workers: [],
        jobs: []
      }),
      { status: 200, headers: { 'Content-Type': 'application/json' } }
    );
  }) as typeof fetch;
}

describe('Wave 10 UI, Mobile, iOS Safari & Accessibility fixes', () => {
  it('EnqueueModal WebGPU Template has valid WGSL shader + input [1,2,3,4] + workgroups: 1 and submits cleanly', async () => {
    const submitted: JobSpec[] = [];
    const onSubmit = vi.fn(async (spec: JobSpec) => {
      submitted.push(spec);
    });
    const onClose = vi.fn();

    render(() => <EnqueueModal open={true} onClose={onClose} onSubmit={onSubmit} />);

    fireEvent.click(screen.getByRole('button', { name: 'WebGPU Template' }));
    expect(screen.getByRole('status')).toHaveTextContent(/Valid JobSpec: WebGPU Compute Job/i);

    const textarea = screen.getByRole('textbox') as HTMLTextAreaElement;
    expect(textarea.className).toContain('text-base');
    expect(textarea.className).toContain('sm:text-xs');

    const parsed = JSON.parse(textarea.value) as JobSpec;
    expect(parsed.tasks).toHaveLength(1);
    const task = parsed.tasks[0]!;
    expect(task.executor).toBe('webgpu-compute');
    expect(typeof task.payload?.wgsl).toBe('string');
    expect(String(task.payload?.wgsl)).toContain('@compute');
    expect(String(task.payload?.wgsl)).toContain('@binding(0)');
    expect(String(task.payload?.wgsl)).toContain('@binding(1)');
    expect(task.payload?.input).toEqual([1, 2, 3, 4]);
    expect(task.payload?.workgroups).toBe(1);

    fireEvent.click(screen.getByRole('button', { name: 'Enqueue Job' }));
    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledTimes(1);
      expect(onClose).toHaveBeenCalledTimes(1);
    });
    expect(submitted[0]?.tasks[0]?.payload?.input).toEqual([1, 2, 3, 4]);
  });

  it('EnqueueModal auto-focuses on open, traps Tab/Shift+Tab, closes on Escape, and restores focus', async () => {
    const [open, setOpen] = createSignal(false);
    const trigger = document.createElement('button');
    trigger.textContent = 'Open Enqueue';
    document.body.appendChild(trigger);
    trigger.focus();

    try {
      render(() => (
        <EnqueueModal
          open={open()}
          onClose={() => setOpen(false)}
          onSubmit={vi.fn(async () => {})}
        />
      ));

      setOpen(true);
      const dialog = await screen.findByRole('dialog');
      const textarea = screen.getByRole('textbox') as HTMLTextAreaElement;
      await waitFor(() => {
        expect(document.activeElement).toBe(textarea);
      });

      const closeBtn = screen.getByRole('button', { name: 'Close' });
      const submitBtn = screen.getByRole('button', { name: 'Enqueue Job' });

      submitBtn.focus();
      fireEvent.keyDown(dialog, { key: 'Tab' });
      expect(document.activeElement).toBe(closeBtn);

      fireEvent.keyDown(dialog, { key: 'Tab', shiftKey: true });
      expect(document.activeElement).toBe(submitBtn);

      fireEvent.keyDown(dialog, { key: 'Escape' });
      await waitFor(() => {
        expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
        expect(document.activeElement).toBe(trigger);
      });
    } finally {
      trigger.remove();
    }
  });

  it('CommandPalette implements listbox/option ARIA, aria-activedescendant, Tab trap, anti-zoom input, and focus restore', async () => {
    const [open, setOpen] = createSignal(false);
    const trigger = document.createElement('button');
    trigger.textContent = 'Trigger Palette';
    document.body.appendChild(trigger);
    trigger.focus();

    const commands: CommandItem[] = [
      { id: 'cmd-one', label: 'First Action', group: 'Actions', run: vi.fn() },
      { id: 'cmd-two', label: 'Second Action', group: 'Actions', run: vi.fn() }
    ];

    try {
      render(() => (
        <CommandPalette open={open()} onClose={() => setOpen(false)} commands={commands} />
      ));

      setOpen(true);
      const input = (await screen.findByRole('combobox', {
        name: 'Search commands'
      })) as HTMLInputElement;
      expect(input.className).toContain('text-base');
      expect(input.className).toContain('sm:text-sm');

      await waitFor(() => {
        expect(document.activeElement).toBe(input);
      });

      const listbox = screen.getByRole('listbox', { name: 'Commands' });
      const options = within(listbox).getAllByRole('option');
      expect(options).toHaveLength(2);
      expect(options[0]).toHaveAttribute('aria-selected', 'true');
      expect(options[1]).toHaveAttribute('aria-selected', 'false');
      expect(input).toHaveAttribute('aria-activedescendant', options[0]!.id);

      fireEvent.keyDown(input, { key: 'ArrowDown' });
      expect(options[0]).toHaveAttribute('aria-selected', 'false');
      expect(options[1]).toHaveAttribute('aria-selected', 'true');
      expect(input).toHaveAttribute('aria-activedescendant', options[1]!.id);

      const closeBtn = screen.getByRole('button', { name: 'Close command palette' });
      closeBtn.focus();
      fireEvent.keyDown(closeBtn, { key: 'Tab' });
      expect(document.activeElement).toBe(input);
      fireEvent.keyDown(input, { key: 'Tab', shiftKey: true });
      expect(document.activeElement).toBe(closeBtn);

      fireEvent.keyDown(input, { key: 'Escape' });
      await waitFor(() => {
        expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
        expect(document.activeElement).toBe(trigger);
      });
    } finally {
      trigger.remove();
    }
  });

  it('App mobile bottom nav buttons use min-h-[44px], main has safe-area bottom padding, and tabs/panels wire ARIA ids', () => {
    installMockNetwork();
    const { container } = render(() => <App />);

    const main = container.querySelector('main#main-content') as HTMLElement;
    expect(main.className).toContain('pb-[calc(5.25rem+env(safe-area-inset-bottom))]');
    expect(main.className).toContain('sm:pb-8');

    const mobileNav = screen.getByRole('tablist', { name: 'TabGrid Mobile Views' });
    const mobileTabs = within(mobileNav).getAllByRole('tab');
    expect(mobileTabs).toHaveLength(4);
    for (const tab of mobileTabs) {
      expect(tab.className).toContain('min-h-[44px]');
      const controlsId = tab.getAttribute('aria-controls');
      expect(controlsId).toBeTruthy();
      const panel = container.querySelector(`#${CSS.escape(controlsId!)}`) as HTMLElement;
      expect(panel).toHaveAttribute('role', 'tabpanel');
      expect(panel.getAttribute('aria-labelledby')).toBeTruthy();
    }

    const desktopNav = screen.getByRole('tablist', { name: 'TabGrid Views' });
    const desktopTabs = within(desktopNav).getAllByRole('tab');
    for (const tab of desktopTabs) {
      const panelId = tab.getAttribute('aria-controls')!;
      const panel = container.querySelector(`#${CSS.escape(panelId)}`) as HTMLElement;
      expect(panel).toHaveAttribute('role', 'tabpanel');
      expect(panel).toHaveAttribute('aria-labelledby', tab.id);
    }
  });

  it('index.html pre-paint script syncs meta[name="theme-color"] to #f6f7f9 when tabgrid.theme is light', () => {
    const htmlPath = resolve(__dirname, '../index.html');
    const html = readFileSync(htmlPath, 'utf8');
    const headEnd = html.indexOf('</head>');
    expect(headEnd).toBeGreaterThan(0);
    const headHtml = html.slice(0, headEnd);

    const scriptMatches = Array.from(headHtml.matchAll(/<script>([\s\S]*?)<\/script>/g));
    const themeScript = scriptMatches
      .map((m) => m[1] ?? '')
      .find((code) => code.includes('tabgrid.theme') && code.includes('theme-color'));
    expect(themeScript).toBeDefined();

    const metaDark = document.createElement('meta');
    metaDark.setAttribute('name', 'theme-color');
    metaDark.setAttribute('content', '#0b0d11');
    metaDark.setAttribute('media', '(prefers-color-scheme: dark)');
    metaDark.setAttribute('data-wave10-theme', '1');
    document.head.appendChild(metaDark);

    const metaLight = document.createElement('meta');
    metaLight.setAttribute('name', 'theme-color');
    metaLight.setAttribute('content', '#f6f7f9');
    metaLight.setAttribute('media', '(prefers-color-scheme: light)');
    metaLight.setAttribute('data-wave10-theme', '1');
    document.head.appendChild(metaLight);

    window.localStorage.setItem('tabgrid.theme', 'light');
    new Function(themeScript!)();

    expect(document.documentElement.dataset.theme).toBe('light');
    expect(metaDark).toHaveAttribute('content', '#f6f7f9');
    expect(metaLight).toHaveAttribute('content', '#f6f7f9');

    window.localStorage.setItem('tabgrid.theme', 'dark');
    new Function(themeScript!)();

    expect(document.documentElement.dataset.theme).toBe('dark');
    expect(metaDark).toHaveAttribute('content', '#0b0d11');
    expect(metaLight).toHaveAttribute('content', '#0b0d11');
  });

  it('TerminalJoinCard clarifies Direct Node single-run behavior and accurate native GPU/NPU install note', () => {
    render(() => <TerminalJoinCard coordinatorUrl="http://192.168.1.50:8765" />);

    expect(screen.getByText(/Direct Node/i, { selector: 'strong' })).toBeInTheDocument();
    expect(screen.getByText(/runs/i, { selector: 'p' })).toHaveTextContent(
      /macOS \/ Linux or Windows tabs for automatic self-update & crash recovery; Direct Node runs join\.mjs once without auto-restart/i
    );
    expect(
      screen.queryByText(/npm i -g onnxruntime-node webgpu/i)
    ).not.toBeInTheDocument();
    expect(screen.getByText(/Optional native GPU\/NPU:/i)).toHaveTextContent(
      /install onnxruntime-node \/ webgpu locally in your project, or use Python CUDA\/MPS\/MLX with --allow-trusted-commands/i
    );
  });

  it('gridStore deduplicates identical active error/warn toasts and refreshes their timer', async () => {
    vi.useFakeTimers();
    const store = createGridStore({
      initialCoordinatorUrl: 'http://127.0.0.1:8765',
      autoInit: false
    });

    const id1 = store.pushToast('error', 'Connection lost', {
      title: 'Coordinator Offline',
      durationMs: 4000
    });
    vi.advanceTimersByTime(2500);

    const id2 = store.pushToast('error', 'Connection lost', {
      title: 'Coordinator Offline',
      durationMs: 4000
    });
    expect(id2).toBe(id1);
    expect(store.toasts()).toHaveLength(1);

    // Timer should have refreshed so after 2000ms (4500ms total since id1) it is still active.
    vi.advanceTimersByTime(2000);
    expect(store.toasts()).toHaveLength(1);

    // Distinct message or title is NOT deduplicated.
    const id3 = store.pushToast('warn', 'High latency detected', {
      title: 'Network Warning'
    });
    const id4 = store.pushToast('warn', 'High latency detected', {
      title: 'Network Warning'
    });
    expect(id4).toBe(id3);
    expect(store.toasts()).toHaveLength(2);

    const id5 = store.pushToast('warn', 'Different warning', {
      title: 'Network Warning'
    });
    expect(id5).not.toBe(id3);
    expect(store.toasts()).toHaveLength(3);

    // After full refreshed duration expires, the toast auto-dismisses and can be pushed again later.
    vi.advanceTimersByTime(5000);
    expect(store.toasts()).toHaveLength(0);

    const id6 = store.pushToast('error', 'Connection lost', {
      title: 'Coordinator Offline'
    });
    expect(id6).not.toBe(id1);
    expect(store.toasts()).toHaveLength(1);

    await store.dispose();
  });
});
