import { For, Show, onCleanup, onMount } from 'solid-js';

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

function toastAccentVar(level: ToastLevel): string {
  switch (level) {
    case 'success':
      return 'var(--success)';
    case 'warn':
      return 'var(--warning)';
    case 'error':
      return 'var(--danger)';
    case 'info':
    default:
      return 'var(--accent)';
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
  let timer: ReturnType<typeof setTimeout> | undefined;

  onMount(() => {
    const duration =
      props.toast.durationMs !== undefined
        ? props.toast.durationMs
        : props.toast.level === 'error'
          ? 6500
          : 4500;
    if (duration > 0) {
      timer = setTimeout(() => {
        props.onDismiss(props.toast.id);
      }, duration);
    }
  });

  onCleanup(() => {
    if (timer !== undefined) {
      clearTimeout(timer);
      timer = undefined;
    }
  });

  const accent = () => toastAccentVar(props.toast.level);

  return (
    <div
      class={`toast-item toast-${props.toast.level}`}
      role={props.toast.level === 'error' ? 'alert' : 'status'}
      style={{
        'pointer-events': 'auto',
        display: 'flex',
        'align-items': 'flex-start',
        gap: '10px',
        padding: '11px 13px',
        'border-radius': 'var(--radius-sm, 8px)',
        background: 'var(--surface-elevated, #1a2540)',
        color: 'var(--text, #e2e8f0)',
        border: '1px solid var(--border-strong, #374b78)',
        'border-left': `3px solid ${accent()}`,
        'box-shadow': 'var(--shadow, 0 12px 32px rgba(2, 6, 23, 0.35))',
        'font-size': '0.86rem',
        'line-height': '1.4',
        'max-width': '100%'
      }}
    >
      <span
        class="mono"
        style={{
          'font-size': '0.7rem',
          'font-weight': 700,
          'letter-spacing': '0.05em',
          color: accent(),
          'margin-top': '2px',
          'flex-shrink': 0
        }}
      >
        {toastLevelLabel(props.toast.level)}
      </span>

      <div style={{ flex: 1, 'min-width': 0 }}>
        <Show when={props.toast.title}>
          <div style={{ 'font-weight': 700, 'margin-bottom': '2px' }}>
            {props.toast.title}
          </div>
        </Show>
        <div style={{ 'word-break': 'break-word' }}>{props.toast.message}</div>
      </div>

      <button
        type="button"
        class="toast-close"
        aria-label="Dismiss notification"
        onClick={() => props.onDismiss(props.toast.id)}
        style={{
          appearance: 'none',
          background: 'transparent',
          border: 'none',
          color: 'var(--text-muted, #94a3b8)',
          cursor: 'pointer',
          padding: '0 4px',
          'font-size': '1rem',
          'line-height': '1.2',
          'flex-shrink': 0
        }}
      >
        x
      </button>
    </div>
  );
}

export function ToastHost(props: ToastHostProps) {
  return (
    <Show when={props.toasts.length > 0}>
      <div
        class="toast-host"
        role="region"
        aria-label="Notifications"
        aria-live="polite"
        aria-relevant="additions text"
        style={{
          position: 'fixed',
          right: '16px',
          bottom: '16px',
          'z-index': 1200,
          display: 'flex',
          'flex-direction': 'column',
          gap: '8px',
          width: 'min(360px, calc(100vw - 32px))',
          'pointer-events': 'none'
        }}
      >
        <For each={props.toasts}>
          {(toast) => <ToastCard toast={toast} onDismiss={props.onDismiss} />}
        </For>
      </div>
    </Show>
  );
}
