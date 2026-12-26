import { For, Show } from 'solid-js';

export type ToastLevel = 'info' | 'success' | 'warn' | 'error';

export interface ToastItem {
  id: string;
  level: ToastLevel;
  title?: string;
  message: string;
  timestamp: number;
  durationMs?: number;
}

export interface ToastHostProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

function toastBorderClass(level: ToastLevel): string {
  switch (level) {
    case 'success':
      return 'border-l-ok';
    case 'warn':
      return 'border-l-warn';
    case 'error':
      return 'border-l-err';
    case 'info':
    default:
      return 'border-l-accent';
  }
}

function toastLabelColorClass(level: ToastLevel): string {
  switch (level) {
    case 'success':
      return 'text-ok';
    case 'warn':
      return 'text-warn';
    case 'error':
      return 'text-err';
    case 'info':
    default:
      return 'text-accent';
  }
}

function toastLevelLabel(level: ToastLevel): string {
  switch (level) {
    case 'success':
      return 'OK';
    case 'warn':
      return 'WARN';
    case 'error':
      return 'ERR';
    case 'info':
    default:
      return 'INFO';
  }
}

interface ToastCardProps {
  toast: ToastItem;
  onDismiss: (id: string) => void;
}

function ToastCard(props: ToastCardProps) {
  return (
    <div
      class={`pointer-events-auto flex max-w-full items-start gap-2.5 rounded-xl border border-border-strong border-l-2 bg-elevated/95 px-3.5 py-3 text-sm leading-snug text-ink shadow-xl backdrop-blur-md animate-panel-in ${toastBorderClass(props.toast.level)}`}
      role={props.toast.level === 'error' ? 'alert' : 'status'}
    >
      <span
        class={`mt-0.5 shrink-0 font-mono text-[10px] font-semibold tracking-wider ${toastLabelColorClass(props.toast.level)}`}
      >
        {toastLevelLabel(props.toast.level)}
      </span>

      <div class="min-w-0 flex-1">
        <Show when={props.toast.title}>
          <div class="mb-0.5 text-xs font-semibold text-ink">{props.toast.title}</div>
        </Show>
        <div class="break-words text-xs text-muted">{props.toast.message}</div>
      </div>

      <button
        type="button"
        class="shrink-0 rounded-md p-0.5 text-dim transition-colors hover:bg-surface hover:text-ink cursor-pointer"
        aria-label="Dismiss notification"
        onClick={() => props.onDismiss(props.toast.id)}
      >
        <svg
          class="h-3.5 w-3.5"
          viewBox="0 0 16 16"
          fill="none"
          stroke="currentColor"
          stroke-width="1.75"
          stroke-linecap="round"
          aria-hidden="true"
        >
          <path d="M4 4l8 8M12 4l-8 8" />
        </svg>
      </button>
    </div>
  );
}

export function ToastHost(props: ToastHostProps) {
  return (
    <Show when={props.toasts.length > 0}>
      <div
        class="pointer-events-none fixed right-4 bottom-[calc(5.25rem+env(safe-area-inset-bottom))] z-50 flex w-[calc(100vw-2rem)] max-w-sm flex-col gap-2 sm:bottom-5"
        role="region"
        aria-label="Notifications"
        aria-live="polite"
        aria-relevant="additions text"
      >
        <For each={props.toasts}>
          {(toast) => <ToastCard toast={toast} onDismiss={props.onDismiss} />}
        </For>
      </div>
    </Show>
  );
}
