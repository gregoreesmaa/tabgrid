import { Show, createEffect, createMemo, createSignal, onCleanup } from 'solid-js';
import { validateJobSpec } from '@tabgrid/protocol';
import type { JobSpec } from '@tabgrid/protocol';
import { buildDemoJobSpec } from '../utils/format';

export interface EnqueueModalProps {
  open: boolean;
  onClose: () => void;
  onSubmit: (spec: JobSpec) => Promise<void>;
  onSubmittingChange?: (submitting: boolean) => void;
}

const PRIME_SIEVE_TEMPLATE: JobSpec = {
  name: 'Prime Sieve (4 ranges)',
  description: 'Segmented Sieve of Eratosthenes distributed across connected browser tabs.',
  priority: 10,
  tasks: Array.from({ length: 4 }, (_, index) => {
    const span = 250_000;
    const start = index === 0 ? 2 : index * span + 1;
    const end = (index + 1) * span;
    return {
      key: `prime-sieve-${index}`,
      executor: 'builtin-demo' as const,
      payload: {
        demo: 'prime-sieve',
        start,
        end
      },
      maxAttempts: 2,
      timeoutMs: 60_000
    };
  })
};

const JS_MODULE_TEMPLATE: JobSpec = {
  name: 'Custom JS Module Job',
  description: 'Runs an ES module entrypoint across available browser tabs.',
  priority: 5,
  tasks: [
    {
      key: 'chunk-0',
      executor: 'js-module',
      entrypoint: '/assets/sample-task.js',
      payload: { chunkIndex: 0, values: [1, 2, 3, 4] }
    },
    {
      key: 'chunk-1',
      executor: 'js-module',
      entrypoint: '/assets/sample-task.js',
      payload: { chunkIndex: 1, values: [5, 6, 7, 8] }
    }
  ]
};

const WEBGPU_TEMPLATE: JobSpec = {
  name: 'WebGPU Compute Job',
  description: 'Targets WebGPU-capable nodes for shader-based batch compute.',
  priority: 8,
  defaultRequirements: {
    webgpu: true
  },
  tasks: [
    {
      key: 'gpu-0',
      executor: 'webgpu-compute',
      payload: {
        wgsl: [
          '@group(0) @binding(0) var<storage, read> inputData: array<f32>;',
          '@group(0) @binding(1) var<storage, read_write> outputData: array<f32>;',
          '@compute @workgroup_size(64)',
          'fn main(@builtin(global_invocation_id) id: vec3<u32>) {',
          '  let i = id.x;',
          '  if (i < arrayLength(&outputData)) {',
          '    outputData[i] = inputData[i] * 2.0;',
          '  }',
          '}'
        ].join('\n'),
        entryPoint: 'main',
        input: [1, 2, 3, 4],
        outputLength: 4,
        workgroupSize: 64,
        workgroups: 1
      }
    }
  ]
};

const MAX_JSON_FILE_BYTES = 5 * 1024 * 1024; // 5 MiB

const CHIP_BTN =
  'cursor-pointer rounded-md border border-border bg-elevated/50 px-2.5 py-1 text-xs font-medium text-muted transition-colors hover:border-border-strong hover:bg-elevated hover:text-ink';

const GHOST_BTN =
  'inline-flex cursor-pointer items-center justify-center rounded-lg border border-border bg-transparent px-3 py-1.5 text-xs font-medium text-muted transition-colors hover:border-border-strong hover:bg-elevated hover:text-ink disabled:cursor-not-allowed disabled:opacity-50';

const PRIMARY_BTN =
  'inline-flex cursor-pointer items-center justify-center rounded-lg bg-ink px-4 py-1.5 text-xs font-medium text-canvas transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50';

export function EnqueueModal(props: EnqueueModalProps) {
  const [rawJson, setRawJson] = createSignal(
    JSON.stringify(buildDemoJobSpec('mandelbrot', 4), null, 2)
  );
  const [submitting, setSubmitting] = createSignal(false);
  const [submitError, setSubmitError] = createSignal<string | null>(null);
  const [dragOver, setDragOver] = createSignal(false);
  const [loadedFileName, setLoadedFileName] = createSignal<string | null>(null);

  let textareaRef: HTMLTextAreaElement | undefined;
  let dialogRef: HTMLDivElement | undefined;
  let dragDepth = 0;

  createEffect(() => {
    props.onSubmittingChange?.(submitting());
  });

  createEffect(() => {
    if (!props.open) {
      props.onSubmittingChange?.(false);
      return;
    }

    setSubmitError(null);

    const previousFocus =
      typeof document !== 'undefined' && document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;

    queueMicrotask(() => {
      textareaRef?.focus();
    });

    onCleanup(() => {
      props.onSubmittingChange?.(false);
      setDragOver(false);
      dragDepth = 0;
      if (
        previousFocus &&
        previousFocus.isConnected &&
        typeof previousFocus.focus === 'function'
      ) {
        previousFocus.focus();
      }
    });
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

  const parsed = createMemo(() => {
    try {
      const json: unknown = JSON.parse(rawJson());
      return validateJobSpec(json);
    } catch (error) {
      return {
        ok: false as const,
        error: error instanceof Error ? `Invalid JSON: ${error.message}` : 'Invalid JSON'
      };
    }
  });

  function applyPreset(spec: JobSpec) {
    setRawJson(JSON.stringify(spec, null, 2));
    setSubmitError(null);
    setLoadedFileName(null);
  }

  async function handleFileUpload(file: File | undefined) {
    if (!file) {
      return;
    }
    if (file.size > MAX_JSON_FILE_BYTES) {
      setSubmitError(
        `File exceeds maximum size of 5 MiB (${(file.size / (1024 * 1024)).toFixed(1)} MiB).`
      );
      return;
    }
    try {
      const text = await file.text();
      setRawJson(text);
      setLoadedFileName(file.name);
      setSubmitError(null);
    } catch (error) {
      setSubmitError(
        error instanceof Error ? `Failed to read file: ${error.message}` : 'Failed to read file'
      );
    }
  }

  function handleDragEnter(event: DragEvent) {
    event.preventDefault();
    event.stopPropagation();
    dragDepth += 1;
    setDragOver(true);
  }

  function handleDragOver(event: DragEvent) {
    event.preventDefault();
    event.stopPropagation();
    if (event.dataTransfer) {
      event.dataTransfer.dropEffect = 'copy';
    }
    if (!dragOver()) {
      setDragOver(true);
    }
  }

  function handleDragLeave(event: DragEvent) {
    event.preventDefault();
    event.stopPropagation();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      setDragOver(false);
    }
  }

  function handleDrop(event: DragEvent) {
    event.preventDefault();
    event.stopPropagation();
    dragDepth = 0;
    setDragOver(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      void handleFileUpload(file);
    }
  }

  async function handleSubmit(event: Event) {
    event.preventDefault();
    const result = parsed();
    if (!result.ok) {
      return;
    }
    setSubmitting(true);
    setSubmitError(null);
    try {
      await props.onSubmit(result.value);
      props.onClose();
    } catch (error) {
      setSubmitError(error instanceof Error ? error.message : 'Failed to enqueue job');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <Show when={props.open}>
      <div
        class="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4 backdrop-blur-sm light:bg-slate-900/20"
        onClick={(e) => {
          if (e.target === e.currentTarget && !submitting()) {
            props.onClose();
          }
        }}
      >
        <div
          ref={dialogRef}
          class="flex max-h-[90dvh] w-full max-w-2xl flex-col gap-4 overflow-y-auto rounded-xl border border-border-strong bg-surface/95 p-5 backdrop-blur-xl shadow-[0_24px_64px_rgba(0,0,0,0.45)] light:shadow-[0_20px_50px_rgba(15,23,42,0.16)] animate-panel-in"
          role="dialog"
          aria-modal="true"
          aria-labelledby="enqueue-modal-title"
          onKeyDown={(e) => {
            if (e.key === 'Tab') {
              trapTabFocus(e);
              return;
            }
            if (e.key === 'Escape') {
              e.preventDefault();
              e.stopPropagation();
              if (!submitting()) {
                props.onClose();
              }
            }
          }}
        >
          <div class="flex items-start justify-between gap-3">
            <div class="min-w-0">
              <h2 id="enqueue-modal-title" class="text-base font-semibold tracking-tight text-ink">
                Enqueue JSON Job
              </h2>
              <p class="mt-0.5 text-xs text-muted">
                Paste, pick a preset, or drop a <span class="font-mono">.json</span> TabGrid{' '}
                <span class="font-mono">JobSpec</span> file.
              </p>
            </div>
            <button
              type="button"
              class={GHOST_BTN}
              disabled={submitting()}
              onClick={() => {
                if (!submitting()) {
                  props.onClose();
                }
              }}
            >
              Close
            </button>
          </div>

          <div class="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              class={CHIP_BTN}
              onClick={() => applyPreset(buildDemoJobSpec('mandelbrot', 8))}
            >
              Mandelbrot Preset
            </button>
            <button
              type="button"
              class={CHIP_BTN}
              onClick={() => applyPreset(buildDemoJobSpec('matmul', 8))}
            >
              MatMul Preset
            </button>
            <button
              type="button"
              class={CHIP_BTN}
              onClick={() => applyPreset(PRIME_SIEVE_TEMPLATE)}
            >
              Prime Sieve Preset
            </button>
            <button
              type="button"
              class={CHIP_BTN}
              onClick={() => applyPreset(JS_MODULE_TEMPLATE)}
            >
              JS Module Template
            </button>
            <button
              type="button"
              class={CHIP_BTN}
              onClick={() => applyPreset(WEBGPU_TEMPLATE)}
            >
              WebGPU Template
            </button>
          </div>

          <div
            class={`drop-zone flex flex-wrap items-center justify-between gap-3 rounded-lg px-4 py-3 transition-colors ${
              dragOver()
                ? 'drag-over border border-dashed border-accent/60 bg-accent/8'
                : 'border border-dashed border-border-strong bg-subtle/40'
            }`}
            data-testid="json-drop-zone"
            onDragEnter={handleDragEnter}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
          >
            <div class="text-xs text-muted">
              <Show
                when={dragOver()}
                fallback={
                  <span>
                    Drop a <span class="font-mono">.json</span> job spec here
                    <Show when={loadedFileName()}>
                      {(name) => (
                        <>
                          {' '}
                          (loaded <strong class="font-mono text-ink">{name()}</strong>)
                        </>
                      )}
                    </Show>
                  </span>
                }
              >
                <strong class="font-medium text-accent">
                  Release to load JSON job spec
                </strong>
              </Show>
            </div>
            <label class={GHOST_BTN}>
              Load .json File
              <input
                type="file"
                accept=".json,application/json"
                class="sr-only"
                onChange={(e) => {
                  void handleFileUpload(e.currentTarget.files?.[0]);
                  e.currentTarget.value = '';
                }}
              />
            </label>
          </div>

          <form class="flex flex-col gap-3" onSubmit={(e) => void handleSubmit(e)}>
            <label class="flex flex-col gap-1.5">
              <span class="text-xs font-medium text-muted">JobSpec JSON</span>
              <textarea
                ref={textareaRef}
                class="min-h-64 w-full resize-y rounded-lg border border-border bg-subtle/70 p-3 font-mono text-base sm:text-xs leading-relaxed text-ink transition-colors focus:border-border-strong focus:outline-none focus:ring-2 focus:ring-accent/25"
                spellcheck={false}
                value={rawJson()}
                onInput={(e) => {
                  setRawJson(e.currentTarget.value);
                  setSubmitError(null);
                  setLoadedFileName(null);
                }}
              />
            </label>

            <Show when={parsed().ok}>
              <div
                class="flex items-center gap-2 rounded-lg border border-ok/25 bg-ok/8 px-3 py-2 text-xs text-ok"
                role="status"
              >
                <span class="h-1.5 w-1.5 shrink-0 rounded-full bg-ok/85" />
                <span>
                  Valid JobSpec:{' '}
                  <strong class="font-medium">
                    {(parsed() as { ok: true; value: JobSpec }).value.name}
                  </strong>{' '}
                  (
                  <span class="font-mono tabular-nums">
                    {(parsed() as { ok: true; value: JobSpec }).value.tasks.length}
                  </span>{' '}
                  tasks)
                </span>
              </div>
            </Show>

            <Show when={!parsed().ok}>
              <div
                class="rounded-lg border border-err/25 bg-err/8 px-3 py-2 text-xs text-err"
                role="alert"
              >
                {parsed().ok ? '' : (parsed() as { ok: false; error: string }).error}
              </div>
            </Show>

            <Show when={submitError()}>
              <div
                class="rounded-lg border border-err/25 bg-err/8 px-3 py-2 text-xs text-err"
                role="alert"
              >
                {submitError()}
              </div>
            </Show>

            <div class="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                class={GHOST_BTN}
                disabled={submitting()}
                onClick={() => {
                  if (!submitting()) {
                    props.onClose();
                  }
                }}
              >
                Cancel
              </button>
              <button
                type="submit"
                class={PRIMARY_BTN}
                disabled={!parsed().ok || submitting()}
              >
                {submitting() ? 'Enqueueing...' : 'Enqueue Job'}
              </button>
            </div>
          </form>
        </div>
      </div>
    </Show>
  );
}
