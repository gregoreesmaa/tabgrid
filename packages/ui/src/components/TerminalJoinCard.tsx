import { createMemo, createSignal, For, onCleanup, Show } from 'solid-js';

export type TerminalPlatform = 'posix' | 'powershell' | 'node';

export interface TerminalJoinCardProps {
  coordinatorUrl: string;
  deviceName?: string;
  isMac?: boolean;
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

const UNSAFE_URL_CHAR_RE = /[\x00-\x1f\x7f\s'";|&`$<>\\(){}]/;

function validateBaseUrl(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed || UNSAFE_URL_CHAR_RE.test(trimmed)) {
    return null;
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return null;
    }
    const cleanPath = parsed.pathname.replace(/\/+$/, '');
    if (/[\[\]]/.test(cleanPath)) {
      return null;
    }
    const normalized = `${parsed.origin}${cleanPath}`;
    if (UNSAFE_URL_CHAR_RE.test(normalized)) {
      return null;
    }
    return normalized;
  } catch {
    return null;
  }
}

function normalizeBaseUrl(raw: string): string {
  const validated = validateBaseUrl(raw);
  if (validated) {
    return validated;
  }
  if (typeof window !== 'undefined' && window.location?.origin) {
    const originValid = validateBaseUrl(window.location.origin);
    if (originValid) {
      return originValid;
    }
  }
  return 'http://127.0.0.1:8765';
}

export function isLocalHttpsUrl(urlStr: string): boolean {
  let parsed: URL;
  try {
    parsed = new URL(urlStr);
  } catch {
    return false;
  }
  if (parsed.protocol !== 'https:') {
    return false;
  }
  const rawHost = parsed.hostname.toLowerCase();
  const host =
    rawHost.startsWith('[') && rawHost.endsWith(']')
      ? rawHost.slice(1, -1)
      : rawHost;
  if (
    host === 'localhost' ||
    host === '127.0.0.1' ||
    host === '::1' ||
    (host.endsWith('.localhost') && host.length > 10) ||
    (host.endsWith('.local') && host.length > 6) ||
    (host.endsWith('.home.arpa') && host.length > 10)
  ) {
    return true;
  }
  if (host.includes(':')) {
    const firstHextet = host.split(':')[0] ?? '';
    if (/^[0-9a-f]{1,4}$/.test(firstHextet)) {
      const val = parseInt(firstHextet, 16);
      // Link-local fe80::/10 (0xfe80..0xfebf)
      if (val >= 0xfe80 && val <= 0xfebf) return true;
      // Unique local fc00::/7 (0xfc00..0xfdff)
      if (val >= 0xfc00 && val <= 0xfdff) return true;
    }
  }
  const ipv4Match = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host);
  if (ipv4Match) {
    const a = Number(ipv4Match[1]);
    const b = Number(ipv4Match[2]);
    const c = Number(ipv4Match[3]);
    const d = Number(ipv4Match[4]);
    if (a <= 255 && b <= 255 && c <= 255 && d <= 255) {
      if (a === 127) return true;
      if (a === 169 && b === 254) return true;
      if (a === 10) return true;
      if (a === 192 && b === 168) return true;
      if (a === 172 && b >= 16 && b <= 31) return true;
      if (a === 100 && b >= 64 && b <= 127) return true;
    }
  }
  return false;
}

export interface BuildTerminalJoinCommandOptions {
  allowTrustedCommands?: boolean;
  deviceName?: string;
  isMac?: boolean;
}

export function isMacPlatform(): boolean {
  if (typeof navigator === 'undefined') {
    return false;
  }
  const nav = navigator as Navigator & {
    userAgentData?: { platform?: string };
  };
  const platform = nav.userAgentData?.platform || nav.platform || '';
  const ua = nav.userAgent || '';
  if (/iphone|ipad|ipod/i.test(platform) || /iphone|ipad|ipod/i.test(ua)) {
    return false;
  }
  return /mac|darwin/i.test(`${platform} ${ua}`);
}

export function sanitizeTerminalDeviceName(raw?: string): string {
  if (!raw) {
    return '';
  }
  return raw.trim().replace(/[^A-Za-z0-9._-]+/g, '');
}

export function buildTerminalJoinCommand(
  platform: TerminalPlatform,
  coordinatorUrl: string,
  options?: BuildTerminalJoinCommandOptions
): string {
  const baseUrl = normalizeBaseUrl(coordinatorUrl);
  const isIpv6 = baseUrl.includes('[');
  const isLocalHttps = isLocalHttpsUrl(baseUrl);
  const allowTrusted = options?.allowTrustedCommands === true;
  const isMac = options?.isMac ?? isMacPlatform();
  const safeDeviceName = sanitizeTerminalDeviceName(options?.deviceName);
  const extraParts: string[] = [];
  if (safeDeviceName) {
    extraParts.push(`--name ${safeDeviceName}`);
  }
  if (allowTrusted) {
    extraParts.push('--allow-trusted-commands');
  }
  const extraArgs = extraParts.join(' ');
  const curlFlags = isLocalHttps
    ? isIpv6
      ? '-gkfsSL'
      : '-kfsSL'
    : isIpv6
      ? '-g -fsSL'
      : '-fsSL';
  switch (platform) {
    case 'powershell':
      if (extraArgs) {
        return isLocalHttps
          ? `if($PSVersionTable.PSVersion.Major -ge 7){&([scriptblock]::Create((irm -SkipCertificateCheck '${baseUrl}/join.ps1'))) ${extraArgs}}else{$c=[Net.ServicePointManager]::ServerCertificateValidationCallback;try{[Net.ServicePointManager]::ServerCertificateValidationCallback={$true};&([scriptblock]::Create((irm '${baseUrl}/join.ps1'))) ${extraArgs}}finally{[Net.ServicePointManager]::ServerCertificateValidationCallback=$c}}`
          : `& ([scriptblock]::Create((irm '${baseUrl}/join.ps1'))) ${extraArgs}`;
      }
      return isLocalHttps
        ? `if($PSVersionTable.PSVersion.Major -ge 7){irm -SkipCertificateCheck '${baseUrl}/join.ps1'|iex}else{$c=[Net.ServicePointManager]::ServerCertificateValidationCallback;try{[Net.ServicePointManager]::ServerCertificateValidationCallback={$true};irm '${baseUrl}/join.ps1'|iex}finally{[Net.ServicePointManager]::ServerCertificateValidationCallback=$c}}`
        : `irm '${baseUrl}/join.ps1' | iex`;
    case 'node': {
      const cmd = extraArgs
        ? `curl ${curlFlags} '${baseUrl}/join.mjs' -o tabgrid-join.mjs && node tabgrid-join.mjs ${extraArgs}`
        : `curl ${curlFlags} '${baseUrl}/join.mjs' -o tabgrid-join.mjs && node tabgrid-join.mjs`;
      return isMac ? `caffeinate -dimsu -- sh -c "${cmd}"` : cmd;
    }
    case 'posix':
    default: {
      const cmd = extraArgs
        ? `curl ${curlFlags} '${baseUrl}/join.sh' | sh -s -- ${extraArgs}`
        : `curl ${curlFlags} '${baseUrl}/join.sh' | sh`;
      return isMac ? `caffeinate -dimsu -- sh -c "${cmd}"` : cmd;
    }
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

function getDefaultTerminalPlatform(): TerminalPlatform {
  if (typeof navigator === 'undefined') {
    return 'posix';
  }
  const nav = navigator as Navigator & {
    userAgentData?: { platform?: string };
  };
  const platform = nav.userAgentData?.platform || nav.platform || '';
  const ua = nav.userAgent || '';
  if (/windows/i.test(platform) || /^win/i.test(platform) || /windows/i.test(ua)) {
    return 'powershell';
  }
  return 'posix';
}

export function TerminalJoinCard(props: TerminalJoinCardProps) {
  const [platform, setPlatform] = createSignal<TerminalPlatform>(
    getDefaultTerminalPlatform()
  );
  const [allowTrustedCommands, setAllowTrustedCommands] = createSignal(false);
  const [keepMacAwake, setKeepMacAwake] = createSignal(
    props.isMac ?? isMacPlatform()
  );
  const [copied, setCopied] = createSignal(false);
  const [copyHint, setCopyHint] = createSignal<string | null>(null);
  let codeEl: HTMLElement | undefined;
  let resetTimer: ReturnType<typeof setTimeout> | undefined;
  let hintTimer: ReturnType<typeof setTimeout> | undefined;

  const command = createMemo(() =>
    buildTerminalJoinCommand(platform(), props.coordinatorUrl, {
      allowTrustedCommands: allowTrustedCommands(),
      deviceName: props.deviceName,
      isMac: keepMacAwake()
    })
  );

  onCleanup(() => {
    if (resetTimer !== undefined) {
      clearTimeout(resetTimer);
    }
    if (hintTimer !== undefined) {
      clearTimeout(hintTimer);
    }
  });

  function clearCopyHint() {
    if (hintTimer !== undefined) {
      clearTimeout(hintTimer);
      hintTimer = undefined;
    }
    setCopyHint(null);
  }

  function showSelectionHint() {
    setCopyHint('Selected – press Ctrl+C / Cmd+C');
    if (hintTimer !== undefined) {
      clearTimeout(hintTimer);
    }
    hintTimer = setTimeout(() => {
      setCopyHint(null);
      hintTimer = undefined;
    }, 3000);
  }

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
    clearCopyHint();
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
      showSelectionHint();
    }
  }

  function handleToggleTrustedCommands(checked: boolean) {
    setAllowTrustedCommands(checked);
    clearCopyHint();
    if (copied()) {
      setCopied(false);
      if (resetTimer !== undefined) {
        clearTimeout(resetTimer);
        resetTimer = undefined;
      }
    }
  }

  function handleToggleKeepMacAwake(checked: boolean) {
    setKeepMacAwake(checked);
    clearCopyHint();
    if (copied()) {
      setCopied(false);
      if (resetTimer !== undefined) {
        clearTimeout(resetTimer);
        resetTimer = undefined;
      }
    }
  }

  function handleSelectPlatform(next: TerminalPlatform) {
    setPlatform(next);
    clearCopyHint();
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
      class={`tg-terminal-join min-w-0 max-w-full rounded-xl border border-border bg-surface ${
        props.compact ? 'p-3.5 sm:p-4' : 'p-4 sm:p-5'
      }`}
      aria-label="Join via Terminal"
    >
      <div class="flex min-w-0 flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div class="min-w-0">
          <div class="flex items-center gap-2">
            <svg
              width="14"
              height="14"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              stroke-width="1.8"
              stroke-linecap="round"
              stroke-linejoin="round"
              aria-hidden="true"
              class="shrink-0 text-dim"
            >
              <polyline points="4 17 10 11 4 5" />
              <line x1="12" y1="19" x2="20" y2="19" />
            </svg>
            <h3 class="text-sm font-semibold tracking-tight text-ink">
              Join via Terminal (No Clone Required)
            </h3>
          </div>
          <p class="mt-1 text-xs leading-relaxed text-muted">
            No git clone or npm install needed – paste into any terminal with Node 20+.
          </p>
        </div>

        <div
          class="inline-flex w-full shrink-0 items-center gap-0.5 rounded-lg border border-border bg-subtle/70 p-0.5 sm:w-auto"
          role="group"
          aria-label="Terminal platform"
        >
          <For each={PLATFORM_OPTIONS}>
            {(option) => {
              const active = () => platform() === option.id;
              return (
                <button
                  type="button"
                  class={`flex-1 cursor-pointer whitespace-nowrap rounded-md px-2 py-1 text-[11px] font-medium transition-colors sm:flex-none sm:px-2.5 sm:text-xs ${
                    active()
                      ? 'bg-elevated text-ink ring-1 ring-border-strong'
                      : 'text-muted hover:text-ink'
                  }`}
                  aria-pressed={active()}
                  onClick={() => handleSelectPlatform(option.id)}
                >
                  {option.label}
                </button>
              );
            }}
          </For>
        </div>
      </div>

      <div class="mt-3 flex min-w-0 flex-col gap-2 sm:flex-row sm:items-stretch">
        <div
          class="flex min-w-0 flex-1 cursor-text items-center gap-2 overflow-x-auto rounded-lg border border-border bg-subtle px-3 py-2 font-mono text-xs leading-relaxed text-ink"
          onClick={selectCommandText}
        >
          <span
            class="shrink-0 select-none font-medium text-dim"
            aria-hidden="true"
          >
            {platform() === 'powershell' ? 'PS>' : '$'}
          </span>
          <code
            ref={codeEl}
            class="whitespace-nowrap font-mono text-ink"
            data-testid="terminal-join-command"
          >
            {command()}
          </code>
        </div>

        <button
          type="button"
          class={`inline-flex shrink-0 cursor-pointer items-center justify-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition-colors sm:py-0 ${
            copied()
              ? 'border-ok/30 bg-ok/10 text-ok'
              : 'border-border bg-elevated text-ink hover:border-border-strong hover:bg-subtle'
          }`}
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

      <div class="mt-2.5 flex flex-col gap-1.5">
        <label class="inline-flex w-fit cursor-pointer items-center gap-2 text-xs text-muted select-none">
          <input
            type="checkbox"
            class="h-3.5 w-3.5 cursor-pointer rounded border-border bg-subtle accent-amber-500"
            checked={allowTrustedCommands()}
            onChange={(e) => handleToggleTrustedCommands(e.currentTarget.checked)}
          />
          <span class="font-medium text-ink">
            Allow trusted training commands (
            <code class="font-mono text-[11px] text-amber-300 light:text-amber-700">
              --allow-trusted-commands
            </code>
            )
          </span>
          <span class="text-[11px] text-dim">Personal trusted machines only</span>
        </label>

        <Show when={platform() !== 'powershell'}>
          <label class="inline-flex w-fit cursor-pointer items-center gap-2 text-xs text-muted select-none">
            <input
              type="checkbox"
              class="h-3.5 w-3.5 cursor-pointer rounded border-border bg-subtle accent-amber-500"
              checked={keepMacAwake()}
              onChange={(e) => handleToggleKeepMacAwake(e.currentTarget.checked)}
            />
            <span class="font-medium text-ink">
              Keep macOS awake (
              <code class="font-mono text-[11px] text-muted">
                caffeinate -dimsu
              </code>
              )
            </span>
            <span class="text-[11px] text-dim">
              Prevents MacBooks from sleeping mid-job
            </span>
          </label>
        </Show>

        <p class="text-[11px] leading-relaxed text-dim">
          Optional native GPU/NPU: install{' '}
          <code class="rounded border border-border/60 bg-subtle/70 px-1 py-0.5 font-mono text-[10.5px] text-muted">
            onnxruntime-node
          </code>{' '}
          /{' '}
          <code class="rounded border border-border/60 bg-subtle/70 px-1 py-0.5 font-mono text-[10.5px] text-muted">
            webgpu
          </code>{' '}
          locally in your project, or use Python CUDA/MPS/MLX with{' '}
          <code class="rounded border border-border/60 bg-subtle/70 px-1 py-0.5 font-mono text-[10.5px] text-muted">
            --allow-trusted-commands
          </code>
          .
        </p>

        <p class="text-[11px] leading-relaxed text-dim">
          CLI join scripts automatically update and restart on coordinator reload (use{' '}
          <strong class="font-medium text-muted">macOS / Linux</strong> or{' '}
          <strong class="font-medium text-muted">Windows</strong> tabs for automatic self-update
          &amp; crash recovery;{' '}
          <strong class="font-medium text-muted">Direct Node</strong> runs{' '}
          <code class="rounded border border-border/60 bg-subtle/70 px-1 py-0.5 font-mono text-[10.5px] text-muted">
            join.mjs
          </code>{' '}
          once without auto-restart).
        </p>
      </div>

      <Show when={copyHint()}>
        {(hint) => (
          <p class="mt-2 text-xs text-muted" role="status" aria-live="polite">
            {hint()}
          </p>
        )}
      </Show>
    </section>
  );
}

export default TerminalJoinCard;
