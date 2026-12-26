import type { DeviceCapabilities } from '@tabgrid/protocol';

export type BrowserFamily = 'safari' | 'chrome' | 'edge' | 'firefox' | 'other';
export type ResourceId = 'gpu' | 'cpu' | 'ram' | 'disk' | 'npu' | 'flops';

export interface EnableGuidance {
  summary: string;
  steps: string[];
  actionUrl?: string;
  actionLabel?: string;
}

export interface ResourceGuidanceOptions {
  resource: ResourceId;
  capabilities: DeviceCapabilities;
  browser: BrowserFamily;
  isSecureContext: boolean;
  origin?: string;
  httpsUrl?: string | null;
}

export function detectBrowserFamily(userAgent?: string): BrowserFamily {
  const ua = (
    userAgent ?? (typeof navigator !== 'undefined' ? navigator.userAgent : '')
  ).toLowerCase();

  if (!ua) {
    return 'other';
  }

  // Edge must be checked before Chrome because Edge UAs include "Chrome/".
  if (/\b(?:edg|edga|edgios|edge)\//.test(ua)) {
    return 'edge';
  }

  if (/\b(?:firefox|fxios)\//.test(ua)) {
    return 'firefox';
  }

  if (/\b(?:opr|opera|samsungbrowser)\//.test(ua)) {
    return 'other';
  }

  if (
    ua.includes('safari/') &&
    !ua.includes('chrome/') &&
    !ua.includes('crios/') &&
    !ua.includes('chromium/')
  ) {
    return 'safari';
  }

  if (
    ua.includes('chrome/') ||
    ua.includes('crios/') ||
    ua.includes('chromium/')
  ) {
    return 'chrome';
  }

  return 'other';
}

function normalizeExplicitHttpsUrl(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) {
    return null;
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'https:') {
      return null;
    }
    return parsed.href.replace(/\/+$/, '');
  } catch {
    return null;
  }
}

function resolveHttpsUrl(
  origin?: string,
  explicitHttpsUrl?: string | null
): { url: string | null; hasAction: boolean } {
  if (explicitHttpsUrl !== undefined) {
    if (explicitHttpsUrl === null) {
      return { url: null, hasAction: false };
    }
    const normalized = normalizeExplicitHttpsUrl(explicitHttpsUrl);
    if (normalized) {
      return { url: normalized, hasAction: true };
    }
    return { url: null, hasAction: false };
  }

  const hasLocation = typeof window !== 'undefined' && Boolean(window.location);
  const rawOrigin = origin ?? (hasLocation ? window.location.origin : '');
  const locPathname = hasLocation ? window.location.pathname || '' : '';
  const locSearch = hasLocation ? window.location.search || '' : '';

  if (rawOrigin) {
    try {
      const parsed = new URL(rawOrigin);
      if (parsed.hostname) {
        const sameOrigin = hasLocation && window.location.origin === parsed.origin;
        const rawPath =
          origin === undefined
            ? locPathname
            : parsed.pathname && parsed.pathname !== '/'
              ? parsed.pathname
              : sameOrigin
                ? locPathname
                : '';
        const query =
          origin === undefined
            ? locSearch
            : parsed.search
              ? parsed.search
              : sameOrigin
                ? locSearch
                : '';
        const path = rawPath === '/' && !query ? '' : rawPath;
        return {
          url: `https://${parsed.hostname}:8443${path}${query}`,
          hasAction: true
        };
      }
    } catch {
      // Fallback below when origin is not a valid URL.
    }
  }
  return { url: 'https://<hostname>:8443', hasAction: false };
}

function isResourceAvailable(
  resource: ResourceId,
  capabilities: DeviceCapabilities
): boolean {
  switch (resource) {
    case 'gpu':
      return capabilities.webgpu && capabilities.shaderF16;
    case 'cpu':
      return capabilities.wasmSimd;
    case 'ram':
      return capabilities.memoryGb > 0;
    case 'disk':
      return capabilities.opfs && (capabilities.diskQuotaBytes ?? 0) > 0;
    case 'npu':
      return capabilities.npu === true;
    case 'flops':
      return capabilities.webgpu && (capabilities.gpuGflops ?? 0) > 0;
  }
}

function getInsecureContextGuidance(
  origin?: string,
  explicitHttpsUrl?: string | null
): EnableGuidance {
  const { url: httpsUrl, hasAction } = resolveHttpsUrl(origin, explicitHttpsUrl);
  if (!httpsUrl) {
    return {
      summary:
        'Plain HTTP blocks WebGPU, OPFS, WebNN, Wake Lock, and crypto.subtle on non-localhost origins.',
      steps: [
        'Enable HTTPS on the coordinator (for example with --https-port 8443) or serve behind a TLS proxy.',
        'Open TabGrid over HTTPS or localhost so browser hardware APIs are unlocked.'
      ]
    };
  }
  return {
    summary:
      'Plain HTTP blocks WebGPU, OPFS, WebNN, Wake Lock, and crypto.subtle on non-localhost origins.',
    steps: [
      `Open TabGrid over HTTPS at ${httpsUrl} instead of plain HTTP.`,
      'Accept the local TLS certificate prompt once if shown, then reload.',
      'Use localhost or an HTTPS origin so browser hardware APIs are unlocked.'
    ],
    ...(hasAction
      ? {
          actionUrl: httpsUrl,
          actionLabel: `Open ${httpsUrl}`
        }
      : {})
  };
}

function getGpuGuidance(
  capabilities: DeviceCapabilities,
  browser: BrowserFamily
): EnableGuidance {
  const os = (capabilities.platform || '').trim().toLowerCase();
  const isMac = os === 'macos' || os.includes('mac') || os.includes('darwin');
  const isIos = os === 'ios' || os.includes('iphone') || os.includes('ipad');
  const isLinux = os === 'linux' || os.includes('linux');
  const isWindows = os === 'windows' || os.includes('win');

  if (capabilities.webgpu && !capabilities.shaderF16) {
    if (browser === 'firefox') {
      return {
        summary: 'WebGPU is active, but shader-f16 is not exposed in this Firefox build.',
        steps: [
          'Use Chrome or Edge for WebGPU shader-f16 (FP16) task routing.',
          'Keep Firefox updated and verify about:config -> dom.webgpu.enabled is true.'
        ]
      };
    }
    return {
      summary: 'WebGPU is active, but this browser or GPU driver does not expose shader-f16.',
      steps: [
        'Update your browser and GPU drivers to the latest release.',
        isLinux
          ? 'Verify current Vulkan drivers are installed and check chrome://gpu or edge://gpu.'
          : 'Confirm graphics/hardware acceleration is enabled in browser settings.'
      ]
    };
  }

  if (isMac && browser === 'safari') {
    return {
      summary: 'WebGPU is disabled behind a Safari feature flag or requires macOS 14+.',
      steps: [
        'Update to macOS 14 (Sonoma) or newer.',
        'Open Safari Settings -> Advanced and enable developer features.',
        'Open Safari Settings -> Feature Flags, enable WebGPU, and restart Safari.'
      ]
    };
  }

  if (isIos && browser === 'safari') {
    return {
      summary: 'WebGPU is disabled behind a Safari feature flag on iOS.',
      steps: [
        'Open Settings -> Apps -> Safari -> Advanced -> Feature Flags (or Safari -> Advanced -> Feature Flags).',
        'Toggle WebGPU on, then close and reopen Safari.'
      ]
    };
  }

  if (isLinux && (browser === 'chrome' || browser === 'edge')) {
    const scheme = browser === 'edge' ? 'edge' : 'chrome';
    return {
      summary: 'Chromium disables WebGPU by default on some Linux GPU setups.',
      steps: [
        `Open ${scheme}://flags/#enable-unsafe-webgpu and set it to Enabled.`,
        `Enable Hardware Acceleration in ${scheme}://settings/system and relaunch.`,
        'Ensure current Vulkan drivers (Mesa or NVIDIA) are installed.'
      ]
    };
  }

  if (isWindows && (browser === 'chrome' || browser === 'edge')) {
    const scheme = browser === 'edge' ? 'edge' : 'chrome';
    return {
      summary: 'WebGPU could not initialize in this Windows browser session.',
      steps: [
        `Enable Hardware Acceleration in ${scheme}://settings/system and relaunch.`,
        'Update your GPU driver (DirectX 12 / Vulkan) and restart the browser.',
        `Check ${scheme}://gpu if WebGPU still appears disabled.`
      ]
    };
  }

  if (browser === 'firefox') {
    return {
      summary: 'WebGPU is disabled by default or lacks FP16 support in Firefox.',
      steps: [
        'Open about:config, set dom.webgpu.enabled = true, and restart Firefox.',
        'Use Chrome or Edge for full WebGPU + shader-f16 (FP16) support.'
      ]
    };
  }

  if (browser === 'chrome' || browser === 'edge') {
    const scheme = browser === 'edge' ? 'edge' : 'chrome';
    return {
      summary: 'WebGPU adapter acquisition failed in this browser.',
      steps: [
        `Enable Hardware Acceleration in ${scheme}://settings/system and relaunch.`,
        `If still unavailable, try ${scheme}://flags/#enable-unsafe-webgpu and update GPU drivers.`
      ]
    };
  }

  return {
    summary: 'WebGPU is not exposed by this browser.',
    steps: [
      'Open TabGrid in a modern version of Chrome, Edge, or Safari with WebGPU enabled.',
      'Ensure graphics/hardware acceleration is turned on in browser settings.'
    ]
  };
}

export function getResourceEnableGuidance(
  opts: ResourceGuidanceOptions
): EnableGuidance | null {
  const { resource, capabilities, browser, isSecureContext, origin, httpsUrl } = opts;

  if (isResourceAvailable(resource, capabilities)) {
    return null;
  }

  if (!isSecureContext && resource !== 'cpu') {
    return getInsecureContextGuidance(origin, httpsUrl);
  }

  switch (resource) {
    case 'gpu':
      return getGpuGuidance(capabilities, browser);

    case 'npu':
      if (browser === 'chrome' || browser === 'edge') {
        const scheme = browser === 'edge' ? 'edge' : 'chrome';
        return {
          summary: 'WebNN NPU acceleration is disabled behind a browser flag.',
          steps: [
            `Open ${scheme}://flags/#web-machine-learning-neural-network and set it to Enabled.`,
            'Relaunch the browser (supports Apple Silicon CoreML/ANE and Windows DirectML).'
          ]
        };
      }
      return {
        summary: 'WebNN is currently Chromium-only and unavailable in Safari or Firefox.',
        steps: [
          'Open TabGrid in Chrome or Edge to use NPU routing.',
          'Enable chrome://flags/#web-machine-learning-neural-network (or edge://flags/...) and relaunch.'
        ]
      };

    case 'ram':
      if (browser === 'safari' || browser === 'firefox') {
        return {
          summary: 'Safari and Firefox intentionally omit navigator.deviceMemory for privacy.',
          steps: [
            'Most tasks still run normally without reported RAM.',
            'Use Chrome or Edge if tasks require minMemoryGb capability matching.'
          ]
        };
      }
      return {
        summary: 'This browser omitted navigator.deviceMemory.',
        steps: [
          'Use Chrome or Edge on HTTPS if tasks require minMemoryGb capability matching.'
        ]
      };

    case 'disk':
      if (!capabilities.opfs) {
        return {
          summary: 'OPFS is disabled in Private/Incognito windows or insecure HTTP.',
          steps: [
            'Open TabGrid in a normal (non-Private/Incognito) HTTPS window.',
            'Confirm site storage is allowed in browser settings, then reload.'
          ]
        };
      }
      return {
        summary: 'OPFS is available, but storage quota is reported as 0 bytes.',
        steps: [
          'Switch from a Private/Incognito window to a normal HTTPS window if applicable.',
          'Free local disk space if browser storage quota is exhausted, then reload.'
        ]
      };

    case 'cpu':
      return {
        summary: 'WebAssembly SIMD is unavailable in this browser.',
        steps: [
          'Update your browser to a modern version with WebAssembly SIMD enabled.',
          'Check that restrictive browser security modes are not disabling WASM SIMD.'
        ]
      };

    case 'flops':
      if (capabilities.webgpu && !(capabilities.gpuGflops && capabilities.gpuGflops > 0)) {
        return {
          summary: 'GPU GFLOPS throughput has not been measured yet.',
          steps: ['Click Re-benchmark on HTTPS to measure GPU GFLOPS.']
        };
      }
      return null;
  }
}
