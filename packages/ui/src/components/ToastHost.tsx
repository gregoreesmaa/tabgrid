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
      return 'border-l-ok/80';
    case 'warn':
      return 'border-l-warn/80';
    case 'error':
      return 'border-l-err/80';
    case 'info':
    default:
      return 'border-l-accent/80';
  }
}

function toastIconColorClass(level: ToastLevel): string {
  switch (level) {
    case 'success':
      return 'text-ok';
    case 'warn':
      return 'text-warn';
    case 'error':
      return 'text-err';
    case 'info':
    default:
      return 'text-muted';
  }
}

function ToastIcon(props: { level: ToastLevel }) {
  return (
    <svg
      class={`mt-0.5 h-3.5 w-3.5 shrink-0 ${toastIconColorClass(props.level)}`}
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      stroke-width="1.75"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
    >
      {props.level === 'success' && <path d="M3.5 8.5l3 3 6-6.5" />}
      {props.level === 'warn' && (
        <>
          <path d="M8 2.5l6 11H2l6-11z" />
          <path d="M8 6.5v3M8 11.5h.01" />
        </>
      )}
      {props.level === 'error' && (
        <>
          <circle cx="8" cy="8" r="6" />
          <path d="M6 6l4 4M10 6l-4 4" />
        </>
      )}
      {props.level === 'info' && (
        <>
          <circle cx="8" cy="8" r="6" />
          <path d="M8 7v4M8 5h.01" />
        </>
      )}
    </svg>
  );
}

interface ToastCardProps {
  toast: ToastItem;
  onDismiss: (id: string) => void;
}

function ToastCard(props: ToastCardProps) {
  return (
    <div
      class={`tg-toast-enter pointer-events-auto flex max-w-full items-start gap-2.5 rounded-lg border border-border-strong border-l-[3px] bg-surface/95 px-3.5 py-2.5 text-sm leading-snug text-ink shadow-[0_12px_32px_rgba(0,0,0,0.32)] transition-[opacity,transform] duration-200 ease-out will-change-transform light:shadow-[0_10px_28px_rgba(15,23,42,0.12)] backdrop-blur-md ${toastBorderClass(props.toast.level)}`}
      role={props.toast.level === 'error' ? 'alert' : 'status'}
    >
      <ToastIcon level={props.toast.level} />

      <div class="min-w-0 flex-1">
        <Show when={props.toast.title}>
          <div class="mb-0.5 text-[13px] font-medium text-ink">{props.toast.title}</div>
        </Show>
        <div class="break-words text-xs leading-relaxed text-muted">{props.toast.message}</div>
      </div>

      <button
        type="button"
        class="shrink-0 rounded-md p-1 text-dim transition-colors hover:bg-elevated hover:text-ink cursor-pointer"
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
    <div
      class="pointer-events-none fixed top-4 right-4 bottom-[calc(5.25rem+env(safe-area-inset-bottom))] z-50 flex w-[calc(100vw-2rem)] max-w-sm flex-col-reverse gap-2 overflow-hidden [contain:layout_style] sm:bottom-5"
      role="region"
      aria-label="Notifications"
      aria-live="polite"
      aria-relevant="additions text"
    >
      <For each={props.toasts}>
        {(toast) => <ToastCard toast={toast} onDismiss={props.onDismiss} />}
      </For>
    </div>
  );
}
