// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, within } from '@solidjs/testing-library';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { DeviceCapabilities, WorkerRecord } from '@tabgrid/protocol';
import App from '../src/App';
import { FleetPanel } from '../src/components/FleetPanel';
import { FleetRadar } from '../src/components/FleetRadar';
import {
  TerminalJoinCard,
  buildTerminalJoinCommand,
  isMacPlatform
} from '../src/components/TerminalJoinCard';
import { detectUiWorkerVersion } from '../src/state/gridStore';
import type { TabgridRuntimeWindow } from '../src/utils/reload_control';

afterEach(() => {
  cleanup();
});

function makeCaps(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
    webgpu: false,
    shaderF16: false,
    maxBufferSize: 0,
    wasmSimd: true,
    cores: 12,
    memoryGb: 32,
    opfs: false,
    wakeLock: false,
    platform: 'macos',
    gpuVendor: '',
    gpuRenderer: '',
    npu: false,
    cpuGflops: 90,
    gpuGflops: 0,
    tags: [],
    ...overrides
  };
}

function makeWorker(
  id: string,
  name: string,
  capsOverrides: Partial<DeviceCapabilities> = {}
): WorkerRecord {
  const now = Date.now();
  return {
    id,
    name,
    status: 'online',
    capabilities: makeCaps(capsOverrides),
    completedTasks: 10,
    failedTasks: 0,
    lastHeartbeatAt: now - 2_000,
    connectedAt: now - 60_000
  };
}

describe('FleetPanel native GPU accelerators & Shell trust boundary', () => {
  it('renders Apple Silicon CLI node with MPS/MLX/PyTorch badges, unified memory, GPU Nodes KPI, and no Shell badge', () => {
    const appleNode = makeWorker('wrk-apple-m3', 'MacBook-M3-Pro', {
      webgpu: false,
      platform: 'macos',
      gpuVendor: 'apple',
      gpuRenderer: 'Apple M3 Pro',
      nativeGpuBackends: ['metal', 'mps', 'mlx'],
      mlFrameworks: ['mlx', 'pytorch-mps'],
      unifiedMemoryMb: 36864,
      commandExec: false,
      gpuGflops: 4200
    });

    const { container } = render(() => (
      <FleetPanel workers={[appleNode]} localWorkerId={null} connected={true} />
    ));

    const summary = container.querySelector('.fleet-summary') as HTMLElement;
    const gpuNodesLabel = within(summary).getByText('GPU Nodes');
    expect(gpuNodesLabel).toBeInTheDocument();
    expect(within(gpuNodesLabel.parentElement as HTMLElement).getByText('1')).toBeInTheDocument();

    const row = container.querySelector('tr[data-worker-id="wrk-apple-m3"]') as HTMLElement;
    expect(row).toBeInTheDocument();
    expect(within(row).getByText('Apple M3 Pro')).toBeInTheDocument();
    expect(within(row).getByText('MPS')).toBeInTheDocument();
    expect(within(row).getByText('MLX')).toBeInTheDocument();
    expect(within(row).getByText('PyTorch')).toBeInTheDocument();
    expect(within(row).getByText('36 GiB unified')).toBeInTheDocument();
    expect(within(row).queryByText('No GPU')).not.toBeInTheDocument();
    expect(within(row).queryByTestId('shell-trust-badge')).not.toBeInTheDocument();
    expect(within(row).queryByText('Shell')).not.toBeInTheDocument();
  });

  it('recognizes Apple/ROCm/DirectML native GPU nodes even when gpuRenderer is empty', () => {
    const appleNoRenderer = makeWorker('wrk-apple-headless', 'Mac-Studio-CLI', {
      webgpu: false,
      platform: 'macos',
      gpuVendor: 'apple',
      gpuRenderer: '',
      nativeGpuBackends: ['metal', 'mps', 'mlx'],
      unifiedMemoryMb: 24576,
      commandExec: false
    });
    const rocmNode = makeWorker('wrk-rocm', 'AMD-ROCm-Box', {
      webgpu: false,
      platform: 'linux',
      gpuVendor: 'amd',
      gpuRenderer: '',
      nativeGpuBackends: ['rocm']
    });
    const directMlNode = makeWorker('wrk-dml', 'Win-DirectML-Box', {
      webgpu: false,
      platform: 'windows',
      gpuVendor: 'amd',
      gpuRenderer: '',
      nativeGpuBackends: ['directml']
    });

    const { container } = render(() => (
      <FleetPanel
        workers={[appleNoRenderer, rocmNode, directMlNode]}
        localWorkerId={null}
        connected={true}
      />
    ));

    const summary = container.querySelector('.fleet-summary') as HTMLElement;
    const gpuNodesLabel = within(summary).getByText('GPU Nodes');
    expect(gpuNodesLabel).toBeInTheDocument();
    expect(within(gpuNodesLabel.parentElement as HTMLElement).getByText('3')).toBeInTheDocument();

    const appleRow = container.querySelector(
      'tr[data-worker-id="wrk-apple-headless"]'
    ) as HTMLElement;
    expect(within(appleRow).getByText('Apple Silicon GPU')).toBeInTheDocument();
    expect(within(appleRow).getByText('MPS')).toBeInTheDocument();
    expect(within(appleRow).getByText('MLX')).toBeInTheDocument();
    expect(within(appleRow).getByText('24 GiB unified')).toBeInTheDocument();
    expect(within(appleRow).queryByText('No GPU')).not.toBeInTheDocument();

    const rocmRow = container.querySelector('tr[data-worker-id="wrk-rocm"]') as HTMLElement;
    expect(within(rocmRow).getByText('ROCm')).toBeInTheDocument();
    expect(within(rocmRow).queryByTestId('shell-trust-badge')).not.toBeInTheDocument();

    const dmlRow = container.querySelector('tr[data-worker-id="wrk-dml"]') as HTMLElement;
    expect(within(dmlRow).getByText('DirectML')).toBeInTheDocument();
    expect(within(dmlRow).queryByTestId('shell-trust-badge')).not.toBeInTheDocument();
  });

  it('renders trusted CUDA node with both CUDA badge and distinct Shell badge tooltip', () => {
    const trustedCudaNode = makeWorker('wrk-cuda-trusted', 'Train-4080S', {
      webgpu: false,
      platform: 'windows',
      gpuVendor: 'nvidia',
      gpuRenderer: 'NVIDIA GeForce RTX 4080 SUPER',
      nativeGpuBackends: ['cuda'],
      mlFrameworks: ['pytorch-cuda'],
      commandExec: true,
      gpuGflops: 52000,
      tags: ['vram-16gb']
    });

    const { container } = render(() => (
      <FleetPanel workers={[trustedCudaNode]} localWorkerId={null} connected={true} />
    ));

    const row = container.querySelector('tr[data-worker-id="wrk-cuda-trusted"]') as HTMLElement;
    expect(row).toBeInTheDocument();
    expect(within(row).getByText('NVIDIA GeForce RTX 4080 SUPER')).toBeInTheDocument();
    expect(within(row).getByText('CUDA')).toBeInTheDocument();
    expect(within(row).getByText('PyTorch')).toBeInTheDocument();
    expect(within(row).getByText('16 GB VRAM')).toBeInTheDocument();

    const shellBadge = within(row).getByTestId('shell-trust-badge');
    expect(shellBadge).toHaveTextContent('Shell');
    expect(shellBadge).toHaveAttribute('title', 'Trusted command/training execution enabled');
  });

  it('keeps GPU presence and Shell trust strictly independent on CPU-only trusted workers', () => {
    const cpuTrusted = makeWorker('wrk-cpu-shell', 'CPU-Runner', {
      webgpu: false,
      platform: 'linux',
      gpuVendor: '',
      gpuRenderer: '',
      commandExec: true
    });

    const { container } = render(() => (
      <FleetPanel workers={[cpuTrusted]} localWorkerId={null} connected={true} />
    ));

    const summary = container.querySelector('.fleet-summary') as HTMLElement;
    const gpuNodesLabel = within(summary).getByText('WebGPU Nodes');
    expect(gpuNodesLabel).toBeInTheDocument();
    expect(within(gpuNodesLabel.parentElement as HTMLElement).getByText('0')).toBeInTheDocument();

    const row = container.querySelector('tr[data-worker-id="wrk-cpu-shell"]') as HTMLElement;
    expect(within(row).getByText('No GPU')).toBeInTheDocument();
    const shellBadge = within(row).getByTestId('shell-trust-badge');
    expect(shellBadge).toHaveTextContent('Shell');
    expect(shellBadge).toHaveAttribute('title', 'Trusted command/training execution enabled');
  });
});

describe('TerminalJoinCard trusted command toggle & auto-update note', () => {
  it('omits --allow-trusted-commands when toggle is OFF and appends it to POSIX & PowerShell when ON', () => {
    render(() => <TerminalJoinCard coordinatorUrl="http://192.168.1.50:8765" />);

    const toggle = screen.getByRole('checkbox', {
      name: /Allow trusted training commands/i
    }) as HTMLInputElement;
    expect(toggle.checked).toBe(false);
    expect(screen.getByText(/Personal trusted machines only/i)).toBeInTheDocument();
    expect(
      screen.getByText(/CLI join scripts automatically update and restart on coordinator reload/i)
    ).toBeInTheDocument();

    const group = screen.getByRole('group', { name: 'Terminal platform' });
    const posixBtn = within(group).getByRole('button', { name: 'macOS / Linux' });
    const psBtn = within(group).getByRole('button', { name: 'PowerShell' });
    const code = screen.getByTestId('terminal-join-command');

    // Ensure POSIX active initially and toggle OFF omits flag
    fireEvent.click(posixBtn);
    expect(code.textContent).toBe("curl -fsSL 'http://192.168.1.50:8765/join.sh' | sh");
    expect(code.textContent).not.toContain('--allow-trusted-commands');

    // Toggle OFF on PowerShell omits flag
    fireEvent.click(psBtn);
    expect(code.textContent).toBe("irm 'http://192.168.1.50:8765/join.ps1' | iex");
    expect(code.textContent).not.toContain('--allow-trusted-commands');

    // Toggle ON appends --allow-trusted-commands to PowerShell
    fireEvent.click(toggle);
    expect(toggle.checked).toBe(true);
    expect(code.textContent).toContain('--allow-trusted-commands');
    expect(code.textContent).toBe(
      "& ([scriptblock]::Create((irm 'http://192.168.1.50:8765/join.ps1'))) --allow-trusted-commands"
    );

    // Switch to POSIX while ON -> appends --allow-trusted-commands
    fireEvent.click(posixBtn);
    expect(code.textContent).toBe(
      "curl -fsSL 'http://192.168.1.50:8765/join.sh' | sh -s -- --allow-trusted-commands"
    );

    // Toggle back OFF -> removes --allow-trusted-commands
    fireEvent.click(toggle);
    expect(toggle.checked).toBe(false);
    expect(code.textContent).toBe("curl -fsSL 'http://192.168.1.50:8765/join.sh' | sh");
  });

  it('builds local HTTPS and Direct Node commands properly with allowTrustedCommands option', () => {
    expect(
      buildTerminalJoinCommand('posix', 'https://192.168.1.40:8443', {
        allowTrustedCommands: true
      })
    ).toBe(
      "curl -kfsSL 'https://192.168.1.40:8443/join.sh' | sh -s -- --allow-trusted-commands"
    );

    expect(
      buildTerminalJoinCommand('powershell', 'https://192.168.1.40:8443', {
        allowTrustedCommands: true
      })
    ).toBe(
      "if($PSVersionTable.PSVersion.Major -ge 7){&([scriptblock]::Create((irm -SkipCertificateCheck 'https://192.168.1.40:8443/join.ps1'))) --allow-trusted-commands}else{$c=[Net.ServicePointManager]::ServerCertificateValidationCallback;try{[Net.ServicePointManager]::ServerCertificateValidationCallback={$true};&([scriptblock]::Create((irm 'https://192.168.1.40:8443/join.ps1'))) --allow-trusted-commands}finally{[Net.ServicePointManager]::ServerCertificateValidationCallback=$c}}"
    );

    expect(
      buildTerminalJoinCommand('node', 'https://grid.example.com', {
        allowTrustedCommands: true
      })
    ).toBe(
      "curl -fsSL 'https://grid.example.com/join.mjs' -o tabgrid-join.mjs && node tabgrid-join.mjs --allow-trusted-commands"
    );
  });

  it('includes --name <safeName> across posix, powershell, and node when deviceName is provided', () => {
    expect(
      buildTerminalJoinCommand('posix', 'http://192.168.1.50:8765', {
        deviceName: 'Macos-Node-v9lm'
      })
    ).toBe(
      "curl -fsSL 'http://192.168.1.50:8765/join.sh' | sh -s -- --name Macos-Node-v9lm"
    );
    expect(
      buildTerminalJoinCommand('powershell', 'http://192.168.1.50:8765', {
        deviceName: 'Macos-Node-v9lm'
      })
    ).toBe(
      "& ([scriptblock]::Create((irm 'http://192.168.1.50:8765/join.ps1'))) --name Macos-Node-v9lm"
    );
    expect(
      buildTerminalJoinCommand('node', 'http://192.168.1.50:8765', {
        deviceName: 'Macos-Node-v9lm'
      })
    ).toBe(
      "curl -fsSL 'http://192.168.1.50:8765/join.mjs' -o tabgrid-join.mjs && node tabgrid-join.mjs --name Macos-Node-v9lm"
    );

    expect(
      buildTerminalJoinCommand('posix', 'http://192.168.1.50:8765', {
        deviceName: 'Macos-Node-v9lm',
        allowTrustedCommands: true
      })
    ).toBe(
      "curl -fsSL 'http://192.168.1.50:8765/join.sh' | sh -s -- --name Macos-Node-v9lm --allow-trusted-commands"
    );
    expect(
      buildTerminalJoinCommand('powershell', 'https://192.168.1.40:8443', {
        deviceName: 'Macos-Node-v9lm',
        allowTrustedCommands: true
      })
    ).toBe(
      "if($PSVersionTable.PSVersion.Major -ge 7){&([scriptblock]::Create((irm -SkipCertificateCheck 'https://192.168.1.40:8443/join.ps1'))) --name Macos-Node-v9lm --allow-trusted-commands}else{$c=[Net.ServicePointManager]::ServerCertificateValidationCallback;try{[Net.ServicePointManager]::ServerCertificateValidationCallback={$true};&([scriptblock]::Create((irm 'https://192.168.1.40:8443/join.ps1'))) --name Macos-Node-v9lm --allow-trusted-commands}finally{[Net.ServicePointManager]::ServerCertificateValidationCallback=$c}}"
    );
    expect(
      buildTerminalJoinCommand('node', 'http://192.168.1.50:8765', {
        deviceName: 'Macos-Node-v9lm',
        allowTrustedCommands: true
      })
    ).toBe(
      "curl -fsSL 'http://192.168.1.50:8765/join.mjs' -o tabgrid-join.mjs && node tabgrid-join.mjs --name Macos-Node-v9lm --allow-trusted-commands"
    );
  });

  it('strips unsafe shell characters from deviceName and omits --name when empty after sanitization', () => {
    expect(
      buildTerminalJoinCommand('posix', 'http://192.168.1.50:8765', {
        deviceName: '  Macos-Node; rm -rf / $(whoami)  '
      })
    ).toBe(
      "curl -fsSL 'http://192.168.1.50:8765/join.sh' | sh -s -- --name Macos-Noderm-rfwhoami"
    );
    expect(
      buildTerminalJoinCommand('posix', 'http://192.168.1.50:8765', {
        deviceName: " ;|&`$<>{}()'\" "
      })
    ).toBe("curl -fsSL 'http://192.168.1.50:8765/join.sh' | sh");
  });

  it('renders --name <deviceName> in TerminalJoinCard copyable command', () => {
    render(() => (
      <TerminalJoinCard
        coordinatorUrl="http://192.168.1.50:8765"
        deviceName="Macos-Node-v9lm"
      />
    ));

    const group = screen.getByRole('group', { name: 'Terminal platform' });
    const posixBtn = within(group).getByRole('button', { name: 'macOS / Linux' });
    const psBtn = within(group).getByRole('button', { name: 'PowerShell' });
    const nodeBtn = within(group).getByRole('button', { name: 'Direct Node' });
    const code = screen.getByTestId('terminal-join-command');

    fireEvent.click(posixBtn);
    expect(code.textContent).toBe(
      "curl -fsSL 'http://192.168.1.50:8765/join.sh' | sh -s -- --name Macos-Node-v9lm"
    );

    fireEvent.click(psBtn);
    expect(code.textContent).toBe(
      "& ([scriptblock]::Create((irm 'http://192.168.1.50:8765/join.ps1'))) --name Macos-Node-v9lm"
    );

    fireEvent.click(nodeBtn);
    expect(code.textContent).toBe(
      "curl -fsSL 'http://192.168.1.50:8765/join.mjs' -o tabgrid-join.mjs && node tabgrid-join.mjs --name Macos-Node-v9lm"
    );
  });

  it('prefixes macOS CLI commands with caffeinate -dimsu -- while keeping Linux and Windows clean', () => {
    expect(
      buildTerminalJoinCommand('posix', 'http://192.168.1.50:8765', {
        isMac: true
      })
    ).toBe(
      'caffeinate -dimsu -- sh -c "curl -fsSL \'http://192.168.1.50:8765/join.sh\' | sh"'
    );

    expect(
      buildTerminalJoinCommand('posix', 'https://192.168.1.40:8443', {
        isMac: true,
        deviceName: 'Kerstin-M3-Air',
        allowTrustedCommands: true
      })
    ).toBe(
      'caffeinate -dimsu -- sh -c "curl -kfsSL \'https://192.168.1.40:8443/join.sh\' | sh -s -- --name Kerstin-M3-Air --allow-trusted-commands"'
    );

    expect(
      buildTerminalJoinCommand('node', 'http://192.168.1.50:8765', {
        isMac: true,
        deviceName: 'Kerstin-M3-Air'
      })
    ).toBe(
      'caffeinate -dimsu -- sh -c "curl -fsSL \'http://192.168.1.50:8765/join.mjs\' -o tabgrid-join.mjs && node tabgrid-join.mjs --name Kerstin-M3-Air"'
    );

    // PowerShell / Windows never includes caffeinate even if isMac is true.
    expect(
      buildTerminalJoinCommand('powershell', 'http://192.168.1.50:8765', {
        isMac: true
      })
    ).toBe("irm 'http://192.168.1.50:8765/join.ps1' | iex");

    // Linux (isMac: false) remains clean without caffeinate.
    expect(
      buildTerminalJoinCommand('posix', 'http://192.168.1.50:8765', {
        isMac: false
      })
    ).toBe("curl -fsSL 'http://192.168.1.50:8765/join.sh' | sh");
    expect(
      buildTerminalJoinCommand('node', 'http://192.168.1.50:8765', {
        isMac: false
      })
    ).toBe(
      "curl -fsSL 'http://192.168.1.50:8765/join.mjs' -o tabgrid-join.mjs && node tabgrid-join.mjs"
    );
  });

  it('auto-detects macOS from navigator and enables caffeinate -dimsu -- in TerminalJoinCard and CommandPalette', () => {
    const origPlatform = Object.getOwnPropertyDescriptor(navigator, 'platform');
    const origUa = Object.getOwnPropertyDescriptor(navigator, 'userAgent');
    const origUaData = Object.getOwnPropertyDescriptor(navigator, 'userAgentData');
    const origFetch = globalThis.fetch;

    try {
      // Non-macOS Linux / Windows / iOS should return false for isMacPlatform()
      Object.defineProperty(navigator, 'platform', { configurable: true, value: 'Linux x86_64' });
      Object.defineProperty(navigator, 'userAgent', {
        configurable: true,
        value: 'Mozilla/5.0 (X11; Linux x86_64)'
      });
      Object.defineProperty(navigator, 'userAgentData', { configurable: true, value: undefined });
      expect(isMacPlatform()).toBe(false);

      Object.defineProperty(navigator, 'platform', { configurable: true, value: 'iPhone' });
      Object.defineProperty(navigator, 'userAgent', {
        configurable: true,
        value: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)'
      });
      expect(isMacPlatform()).toBe(false);

      // macOS detection via navigator.platform === 'MacIntel'
      Object.defineProperty(navigator, 'platform', { configurable: true, value: 'MacIntel' });
      Object.defineProperty(navigator, 'userAgent', {
        configurable: true,
        value: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'
      });
      expect(isMacPlatform()).toBe(true);
      expect(buildTerminalJoinCommand('posix', 'http://192.168.1.50:8765')).toMatch(
        /^caffeinate -dimsu -- /
      );

      const card = render(() => (
        <TerminalJoinCard coordinatorUrl="http://192.168.1.50:8765" />
      ));
      const wakeToggle = screen.getByRole('checkbox', {
        name: /Keep macOS awake/i
      }) as HTMLInputElement;
      expect(wakeToggle.checked).toBe(true);
      const code = screen.getByTestId('terminal-join-command');
      expect(code.textContent).toBe(
        'caffeinate -dimsu -- sh -c "curl -fsSL \'http://192.168.1.50:8765/join.sh\' | sh"'
      );

      // Unchecking switches cleanly to Linux command without caffeinate
      fireEvent.click(wakeToggle);
      expect(wakeToggle.checked).toBe(false);
      expect(code.textContent).toBe("curl -fsSL 'http://192.168.1.50:8765/join.sh' | sh");

      // Switching to PowerShell hides the macOS keep-awake toggle and omits caffeinate
      fireEvent.click(wakeToggle);
      expect(wakeToggle.checked).toBe(true);
      const group = screen.getByRole('group', { name: 'Terminal platform' });
      fireEvent.click(within(group).getByRole('button', { name: 'PowerShell' }));
      expect(
        screen.queryByRole('checkbox', { name: /Keep macOS awake/i })
      ).not.toBeInTheDocument();
      expect(code.textContent).toBe("irm 'http://192.168.1.50:8765/join.ps1' | iex");
      card.unmount();

      // App Command Palette exposes caffeinate command on macOS and Linux fallback
      globalThis.fetch = vi.fn(async () => new Response('{}', { status: 200 })) as typeof fetch;
      const app = render(() => <App />);
      fireEvent.keyDown(window, { key: 'k', metaKey: true });
      expect(
        screen.getByText('Copy macOS / Linux Join Command')
      ).toBeInTheDocument();
      expect(
        screen.getByText('Copy Linux Join Command (no caffeinate)')
      ).toBeInTheDocument();
      const hints = Array.from(document.querySelectorAll('[role="option"]')).map(
        (el) => el.textContent ?? ''
      );
      expect(hints.some((t) => t.includes('caffeinate -dimsu -- '))).toBe(true);
      app.unmount();
    } finally {
      globalThis.fetch = origFetch;
      if (origPlatform) Object.defineProperty(navigator, 'platform', origPlatform);
      if (origUa) Object.defineProperty(navigator, 'userAgent', origUa);
      if (origUaData) Object.defineProperty(navigator, 'userAgentData', origUaData);
    }
  });
});

describe('Worker version badge & detectUiWorkerVersion', () => {
  it('renders data-testid="worker-version-badge" with cli-deadbeef and ui-BI91gxr6 and omits it when absent', () => {
    const cliNode = makeWorker('wrk-cli-ver', 'Workstation-CLI', {
      workerVersion: 'cli-deadbeef'
    });
    const uiNode = makeWorker('wrk-ui-ver', 'Browser-Tab', {
      webgpu: true,
      platform: 'macos',
      workerVersion: 'ui-BI91gxr6'
    });
    const legacyNode = makeWorker('wrk-legacy-ver', 'Legacy-Node');

    const { container } = render(() => (
      <FleetPanel
        workers={[cliNode, uiNode, legacyNode]}
        localWorkerId={null}
        connected={true}
      />
    ));

    const cliRow = container.querySelector('tr[data-worker-id="wrk-cli-ver"]') as HTMLElement;
    expect(within(cliRow).getByTestId('worker-version-badge')).toHaveTextContent('cli-deadbeef');

    const uiRow = container.querySelector('tr[data-worker-id="wrk-ui-ver"]') as HTMLElement;
    expect(within(uiRow).getByTestId('worker-version-badge')).toHaveTextContent('ui-BI91gxr6');

    const legacyRow = container.querySelector('tr[data-worker-id="wrk-legacy-ver"]') as HTMLElement;
    expect(within(legacyRow).queryByTestId('worker-version-badge')).not.toBeInTheDocument();
  });

  it('detects bundle hash from /_ui/ module script, meta tag, coordinatorBuildVersion, and falls back to ui-dev', () => {
    document.head.innerHTML = '';
    expect(detectUiWorkerVersion()).toBe('ui-dev');
    expect(detectUiWorkerVersion('0.1.0-abcdef12')).toBe('ui-0.1.0-abcdef12');

    const meta = document.createElement('meta');
    meta.setAttribute('name', 'tabgrid-build-version');
    meta.setAttribute('content', 'meta-build-99');
    document.head.appendChild(meta);
    expect(detectUiWorkerVersion('0.1.0-ignored')).toBe('ui-meta-build-99');

    const script = document.createElement('script');
    script.setAttribute('type', 'module');
    script.setAttribute('src', '/_ui/index-BI91gxr6.js?_v=12345');
    document.head.appendChild(script);
    expect(detectUiWorkerVersion()).toBe('ui-BI91gxr6');

    document.head.innerHTML = '';
  });

  it('prefers __TABGRID_ACTIVE_SCRIPT_SRC__ and /_ui/ moduleUrl over stale DOM script tags after soft reload', () => {
    document.head.innerHTML = '';
    const staleScript = document.createElement('script');
    staleScript.setAttribute('type', 'module');
    staleScript.setAttribute('src', '/_ui/index-OldDom11.js');
    document.head.appendChild(staleScript);

    const runtimeWin = window as TabgridRuntimeWindow;
    const prevActive = runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__;
    try {
      delete runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__;
      // Non-/_ui/ moduleUrl falls through to the DOM script tag.
      expect(
        detectUiWorkerVersion(undefined, 'file:///repo/packages/ui/src/state/gridStore.ts')
      ).toBe('ui-OldDom11');

      // /_ui/ moduleUrl overrides the stale DOM script tag (first soft reload from older bundle).
      expect(
        detectUiWorkerVersion(
          undefined,
          'https://telkutaga.home.arpa:8443/_ui/index-MetaHash88.js?_v=123'
        )
      ).toBe('ui-MetaHash88');

      // __TABGRID_ACTIVE_SCRIPT_SRC__ takes highest priority over both moduleUrl and DOM script.
      runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__ = '/_ui/index-NewSoft99.js';
      expect(
        detectUiWorkerVersion(
          undefined,
          'https://telkutaga.home.arpa:8443/_ui/index-MetaHash88.js?_v=123'
        )
      ).toBe('ui-NewSoft99');
    } finally {
      if (prevActive === undefined) {
        delete runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__;
      } else {
        runtimeWin.__TABGRID_ACTIVE_SCRIPT_SRC__ = prevActive;
      }
      document.head.innerHTML = '';
    }
  });
});

describe('Fleet FLOPS TFLOPS formatting & CPU/GPU breakdown tooltips', () => {
  it('renders Total GFLOPS as TFLOPS when >= 1000 with visible GPU & CPU FLOPS in Fleet rows, KPI breakdown, and FleetRadar', () => {
    const cudaNode = makeWorker('wrk-telkutaga', 'telkutaga', {
      webgpu: false,
      platform: 'windows',
      cores: 16,
      gpuVendor: 'nvidia',
      gpuRenderer: 'NVIDIA GeForce RTX 4080 SUPER',
      nativeGpuBackends: ['cuda'],
      cpuGflops: 68.4,
      gpuGflops: 46_000,
      tags: ['cuda', 'vram-16gb']
    });
    const cpuOnlyNode = makeWorker('wrk-rpi5', 'homeassistant-rpi5', {
      webgpu: false,
      platform: 'linux',
      cores: 4,
      cpuGflops: 12.6,
      gpuGflops: 0,
      tags: ['rpi5']
    });

    const midGpuNode = makeWorker('wrk-midgpu', 'Office-Mac-WebGPU', {
      webgpu: true,
      platform: 'macos',
      cores: 8,
      gpuVendor: 'apple',
      gpuRenderer: 'Apple M1',
      cpuGflops: 44.3,
      gpuGflops: 537
    });

    const { container } = render(() => (
      <FleetPanel
        workers={[cudaNode, midGpuNode, cpuOnlyNode]}
        localWorkerId={null}
        connected={true}
      />
    ));

    const totalKpi = within(container).getByTestId('fleet-total-gflops');
    expect(totalKpi).toHaveTextContent('46.66 TFLOPS');
    expect(totalKpi).toHaveAttribute('title', 'CPU 125 GFLOPS + GPU 46.54 TFLOPS');
    expect(within(totalKpi).getByTestId('fleet-gflops-breakdown')).toHaveTextContent(
      '46.54 TFLOPS GPU · 125 GFLOPS CPU'
    );

    const cudaRow = container.querySelector('tr[data-worker-id="wrk-telkutaga"]') as HTMLElement;
    expect(within(cudaRow).getByTestId('worker-gpu-flops')).toHaveTextContent('46.00 TFLOPS GPU');
    expect(within(cudaRow).getByTestId('worker-cpu-flops')).toHaveTextContent('68.4 GFLOPS CPU');

    const midRow = container.querySelector('tr[data-worker-id="wrk-midgpu"]') as HTMLElement;
    expect(within(midRow).getByTestId('worker-gpu-flops')).toHaveTextContent('537 GFLOPS GPU');
    expect(within(midRow).getByTestId('worker-cpu-flops')).toHaveTextContent('44.3 GFLOPS CPU');

    const cpuRow = container.querySelector('tr[data-worker-id="wrk-rpi5"]') as HTMLElement;
    expect(within(cpuRow).getByTestId('worker-gpu-flops')).toHaveTextContent('0 GFLOPS GPU');
    expect(within(cpuRow).getByTestId('worker-cpu-flops')).toHaveTextContent('12.6 GFLOPS CPU');

    const radar = render(() => (
      <FleetRadar workers={[cudaNode]} localWorkerId={null} selectedWorkerId="wrk-telkutaga" />
    ));
    const radarNode = radar.container.querySelector(
      '.tg-radar-node[data-worker-id="wrk-telkutaga"]'
    ) as HTMLElement;
    expect(radarNode).toBeInTheDocument();
    expect(radar.container.textContent).toContain('GPU 46.00 TFLOPS');
    expect(radar.container.textContent).toContain('CPU 68.4 GFLOPS');
  });
});
