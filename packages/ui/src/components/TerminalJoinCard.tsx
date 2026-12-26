import { createMemo, createSignal, For, onCleanup } from 'solid-js';

export type TerminalPlatform = 'posix' | 'powershell' | 'node';

export interface TerminalJoinCardProps {
  coordinatorUrl: string;
  onCopied?: (cmd: string) => void;
  compact?: boolean;
}

interface PlatformOption {
  id: TerminalPlatform;
  label: string;
}

const PLATFORM_OPTIONS: PlatformOption[] = [
  { id: 'posix', label: 'macOS / Linux' },
  { id: 'powershell', label: 'PowerShell' },
  { id: 'node', label: 'Direct Node' }
];

function normalizeBaseUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, '');
  if (trimmed.length > 0) {
    return trimmed;
  }
  if (typeof window !== 'undefined' && window.location?.origin) {
    return window.location.origin.replace(/\/+$/, '');
  }
  return 'http://127.0.0.1:8765';
}

export function buildTerminalJoinCommand(
  platform: TerminalPlatform,
  coordinatorUrl: string
): string {
  const baseUrl = normalizeBaseUrl(coordinatorUrl);
  switch (platform) {
    case 'powershell':
      return `irm ${baseUrl}/join.ps1 | iex`;
    case 'node':
      return `curl -fsSL ${baseUrl}/join.mjs -o tabgrid-join.mjs && node tabgrid-join.mjs`;
    case 'posix':
    default:
      return `curl -fsSL ${baseUrl}/join.sh | sh`;
  }
}

function copyWithTextareaFallback(text: string): boolean {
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
  let ok = false;
  try {
    if (typeof document.execCommand === 'function') {
      ok = document.execCommand('copy');
    }
  } catch {
    ok = false;
  } finally {
    document.body.removeChild(textarea);
  }
  return ok;
}

export function TerminalJoinCard(props: TerminalJoinCardProps) {
  const [platform, setPlatform] = createSignal<TerminalPlatform>('posix');
  const [copied, setCopied] = createSignal(false);
  let codeEl: HTMLElement | undefined;
  let resetTimer: ReturnType<typeof setTimeout> | undefined;

  const command = createMemo(() =>
    buildTerminalJoinCommand(platform(), props.coordinatorUrl)
  );

  onCleanup(() => {
    if (resetTimer !== undefined) {
      clearTimeout(resetTimer);
    }
  });

  function selectCommandText() {
    if (!codeEl || typeof window === 'undefined' || typeof document === 'undefined') {
      return;
    }
    const selection = window.getSelection?.();
    if (!selection || typeof document.createRange !== 'function') {
      return;
    }
    const range = document.createRange();
    range.selectNodeContents(codeEl);
    selection.removeAllRanges();
    selection.addRange(range);
  }

  function markCopied(cmd: string) {
    setCopied(true);
    if (resetTimer !== undefined) {
      clearTimeout(resetTimer);
    }
    resetTimer = setTimeout(() => {
      setCopied(false);
      resetTimer = undefined;
    }, 2000);
    props.onCopied?.(cmd);
  }

  async function handleCopy() {
    const cmd = command();
    let succeeded = false;
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(cmd);
        succeeded = true;
      } else {
        succeeded = copyWithTextareaFallback(cmd);
      }
    } catch {
      succeeded = copyWithTextareaFallback(cmd);
    }
    if (succeeded) {
      markCopied(cmd);
    } else {
      selectCommandText();
    }
  }

  function handleSelectPlatform(next: TerminalPlatform) {
    setPlatform(next);
    if (copied()) {
      setCopied(false);
      if (resetTimer !== undefined) {
        clearTimeout(resetTimer);
        resetTimer = undefined;
      }
    }
  }

  return (
    <section
      class={`panel tg-terminal-join${props.compact ? ' tg-terminal-join--compact' : ''}`}
      aria-label="Join via Terminal"
    >
      <div class="tg-terminal-join__header">
        <div class="tg-terminal-join__heading">
          <div class="tg-terminal-join__title-row">
            <span class="tg-terminal-join__icon" aria-hidden="true">
              <svg
                width="15"
                height="15"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="2"
                stroke-linecap="round"
                stroke-linejoin="round"
              >
                <polyline points="4 17 10 11 4 5" />
                <line x1="12" y1="19" x2="20" y2="19" />
              </svg>
            </span>
            <h3 class="tg-terminal-join__title">
              Join via Terminal (No Clone Required)
            </h3>
          </div>
          <p class="tg-terminal-join__caption">
            No git clone or npm install needed – paste into any terminal with Node 20+.
          </p>
        </div>

        <div
          class="tg-terminal-join__platforms"
          role="group"
          aria-label="Terminal platform"
        >
          <For each={PLATFORM_OPTIONS}>
            {(option) => (
              <button
                type="button"
                class={`tg-terminal-join__pill${platform() === option.id ? ' is-active' : ''}`}
                aria-pressed={platform() === option.id}
                onClick={() => handleSelectPlatform(option.id)}
              >
                {option.label}
              </button>
            )}
          </For>
        </div>
      </div>

      <div class="tg-terminal-join__cmd-row">
        <div class="tg-terminal-join__code-wrap" onClick={selectCommandText}>
          <span class="tg-terminal-join__prompt" aria-hidden="true">
            {platform() === 'powershell' ? 'PS>' : '$'}
          </span>
          <code
            ref={codeEl}
            class="tg-terminal-join__code mono"
            data-testid="terminal-join-command"
          >
            {command()}
          </code>
        </div>

        <button
          type="button"
          class={`btn btn-sm tg-terminal-join__copy${copied() ? ' is-copied' : ''}`}
          aria-label={copied() ? 'Copied!' : 'Copy terminal join command'}
          onClick={() => void handleCopy()}
        >
          {copied() ? (
            <>
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="2.5"
                stroke-linecap="round"
                stroke-linejoin="round"
                aria-hidden="true"
              >
                <polyline points="20 6 9 17 4 12" />
              </svg>
              <span>Copied!</span>
            </>
          ) : (
            <>
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="2"
                stroke-linecap="round"
                stroke-linejoin="round"
                aria-hidden="true"
              >
                <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
                <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
              </svg>
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
    </section>
  );
}

export default TerminalJoinCard;
