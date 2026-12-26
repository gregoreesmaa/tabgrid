import { Show, createEffect, createMemo, createSignal, onCleanup } from 'solid-js';
import { validateJobSpec } from '@tabgrid/protocol';
import type { JobSpec } from '@tabgrid/protocol';
import { buildDemoJobSpec } from '../utils/format';

export interface EnqueueModalProps {
  open: boolean;
  onClose: () => void;
  onSubmit: (spec: JobSpec) => Promise<void>;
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
      payload: { workgroups: 64, length: 4096 }
    }
  ]
};

export function EnqueueModal(props: EnqueueModalProps) {
  const [rawJson, setRawJson] = createSignal(
    JSON.stringify(buildDemoJobSpec('mandelbrot', 4), null, 2)
  );
  const [submitting, setSubmitting] = createSignal(false);
  const [submitError, setSubmitError] = createSignal<string | null>(null);
  const [dragOver, setDragOver] = createSignal(false);
  const [loadedFileName, setLoadedFileName] = createSignal<string | null>(null);

  let textareaRef: HTMLTextAreaElement | undefined;
  let dragDepth = 0;

  createEffect(() => {
    if (!props.open) {
      return;
    }

    const previousFocus =
      typeof document !== 'undefined' && document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;

    queueMicrotask(() => {
      textareaRef?.focus();
    });

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        props.onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    onCleanup(() => {
      window.removeEventListener('keydown', onKeyDown);
      setDragOver(false);
      dragDepth = 0;
      if (previousFocus && typeof previousFocus.focus === 'function') {
        previousFocus.focus();
      }
    });
  });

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
        class="modal-backdrop"
        onClick={(e) => {
          if (e.target === e.currentTarget) {
            props.onClose();
          }
        }}
      >
        <div
          class="modal-card"
          role="dialog"
          aria-modal="true"
          aria-labelledby="enqueue-modal-title"
        >
          <div class="modal-header">
            <div>
              <h2 id="enqueue-modal-title" class="panel-title">
                Enqueue JSON Job
              </h2>
              <p class="panel-subtitle">
                Paste, pick a preset, or drop a <span class="mono">.json</span> TabGrid{' '}
                <span class="mono">JobSpec</span> file.
              </p>
            </div>
            <button type="button" class="btn btn-sm" onClick={() => props.onClose()}>
              Close
            </button>
          </div>

          <div class="preset-row">
            <button
              type="button"
              class="btn btn-sm"
              onClick={() => applyPreset(buildDemoJobSpec('mandelbrot', 8))}
            >
              Mandelbrot Preset
            </button>
            <button
              type="button"
              class="btn btn-sm"
              onClick={() => applyPreset(buildDemoJobSpec('matmul', 8))}
            >
              MatMul Preset
            </button>
            <button
              type="button"
              class="btn btn-sm"
              onClick={() => applyPreset(PRIME_SIEVE_TEMPLATE)}
            >
              Prime Sieve Preset
            </button>
            <button
              type="button"
              class="btn btn-sm"
              onClick={() => applyPreset(JS_MODULE_TEMPLATE)}
            >
              JS Module Template
            </button>
            <button
              type="button"
              class="btn btn-sm"
              onClick={() => applyPreset(WEBGPU_TEMPLATE)}
            >
              WebGPU Template
            </button>
          </div>

          <div
            class={`drop-zone ${dragOver() ? 'drag-over' : ''}`}
            data-testid="json-drop-zone"
            onDragEnter={handleDragEnter}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            style={{
              display: 'flex',
              'flex-wrap': 'wrap',
              'align-items': 'center',
              'justify-content': 'space-between',
              gap: '10px',
              padding: '12px 14px',
              'border-radius': 'var(--radius-sm, 8px)',
              border: dragOver()
                ? '2px dashed var(--accent)'
                : '1px dashed var(--border-strong)',
              background: dragOver() ? 'var(--accent-soft)' : 'var(--surface-muted)',
              transition: 'border-color 140ms ease, background 140ms ease'
            }}
          >
            <div style={{ 'font-size': '0.84rem', color: 'var(--text-muted)' }}>
              <Show
                when={dragOver()}
                fallback={
                  <span>
                    Drop a <span class="mono">.json</span> job spec here
                    <Show when={loadedFileName()}>
                      {(name) => (
                        <>
                          {' '}
                          (loaded <strong class="mono" style={{ color: 'var(--text)' }}>{name()}</strong>)
                        </>
                      )}
                    </Show>
                  </span>
                }
              >
                <strong style={{ color: 'var(--accent)' }}>
                  Release to load JSON job spec
                </strong>
              </Show>
            </div>
            <label class="btn btn-sm" style={{ cursor: 'pointer' }}>
              Load .json File
              <input
                type="file"
                accept=".json,application/json"
                style={{ display: 'none' }}
                onChange={(e) => {
                  void handleFileUpload(e.currentTarget.files?.[0]);
                  e.currentTarget.value = '';
                }}
              />
            </label>
          </div>

          <form class="stack-md" onSubmit={(e) => void handleSubmit(e)}>
            <label class="field">
              <span class="field-label">JobSpec JSON</span>
              <textarea
                ref={textareaRef}
                class="textarea"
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
                class="alert"
                role="status"
                style={{
                  background: 'var(--success-soft)',
                  'border-color': 'var(--success)',
                  color: 'var(--success)'
                }}
              >
                Valid JobSpec:{' '}
                <strong>
                  {(parsed() as { ok: true; value: JobSpec }).value.name}
                </strong>{' '}
                (
                <span class="mono">
                  {(parsed() as { ok: true; value: JobSpec }).value.tasks.length}
                </span>{' '}
                tasks)
              </div>
            </Show>

            <Show when={!parsed().ok}>
              <div class="alert alert-danger" role="alert">
                {parsed().ok ? '' : (parsed() as { ok: false; error: string }).error}
              </div>
            </Show>

            <Show when={submitError()}>
              <div class="alert alert-danger" role="alert">
                {submitError()}
              </div>
            </Show>

            <div class="modal-footer">
              <button type="button" class="btn" onClick={() => props.onClose()}>
                Cancel
              </button>
              <button
                type="submit"
                class="btn btn-primary"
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
