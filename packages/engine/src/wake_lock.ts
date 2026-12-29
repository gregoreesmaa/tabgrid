interface WakeLockSentinelLike {
  readonly released?: boolean;
  release(): Promise<void>;
  addEventListener?(type: string, listener: () => void): void;
  removeEventListener?(type: string, listener: () => void): void;
}

interface LockManagerLike {
  request(name: string, callback: () => Promise<unknown>): Promise<unknown>;
}

interface NavigatorWithWakeLock {
  wakeLock?: {
    request(type: 'screen'): Promise<WakeLockSentinelLike>;
  };
  locks?: LockManagerLike;
}

interface VideoElementLike {
  src: string;
  muted: boolean;
  defaultMuted?: boolean;
  loop: boolean;
  playsInline: boolean;
  width: number;
  height: number;
  currentTime?: number;
  paused?: boolean;
  style?: { cssText: string };
  setAttribute?(name: string, value: string): void;
  play?(): Promise<void> | void;
  pause?(): void;
  load?(): void;
  remove?(): void;
  parentNode?: { removeChild?(node: unknown): void } | null;
  addEventListener?(type: string, listener: () => void): void;
  removeEventListener?(type: string, listener: () => void): void;
}

interface AudioBufferSourceNodeLike {
  buffer: unknown;
  loop: boolean;
  connect(destination: unknown): void;
  start(when?: number): void;
  stop?(when?: number): void;
  disconnect?(): void;
}

interface GainNodeLike {
  gain: { value: number };
  connect(destination: unknown): void;
  disconnect?(): void;
}

interface AudioContextLike {
  readonly state?: string;
  readonly sampleRate?: number;
  readonly destination: unknown;
  createBuffer(channels: number, length: number, sampleRate: number): unknown;
  createBufferSource(): AudioBufferSourceNodeLike;
  createGain(): GainNodeLike;
  resume?(): Promise<void> | void;
  close?(): Promise<void> | void;
  addEventListener?(type: string, listener: () => void): void;
  removeEventListener?(type: string, listener: () => void): void;
}

type AudioContextConstructor = new () => AudioContextLike;

interface DocumentLike {
  visibilityState?: string;
  body?: { appendChild?(node: unknown): void } | null;
  createElement?(tag: string): unknown;
  addEventListener?(type: string, listener: () => void): void;
  removeEventListener?(type: string, listener: () => void): void;
}

interface WindowLike {
  AudioContext?: AudioContextConstructor;
  webkitAudioContext?: AudioContextConstructor;
  addEventListener?(
    type: string,
    listener: () => void,
    options?: AddEventListenerOptions | boolean
  ): void;
  removeEventListener?(
    type: string,
    listener: () => void,
    options?: EventListenerOptions | boolean
  ): void;
}

export const WAKE_LOCK_API_VERSION = 2;

export interface WakeLockEnableOptions {
  fromGesture?: boolean;
}

export interface WakeLockLayers {
  native: boolean;
  video: boolean;
  audio: boolean;
  webLock: boolean;
}

export interface WakeLockState {
  active: boolean;
  needsGesture: boolean;
  layers?: WakeLockLayers;
}

export interface WakeLockManagerOptions {
  onStateChange?: (state: WakeLockState) => void;
}

// Valid minimal H.264 Constrained Baseline yuv420p silent 1s MP4 (810 bytes).
const SILENT_MP4_DATA_URI =
  'data:video/mp4;base64,AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAALrbW9vdgAAAGxtdmhkAAAAAAAAAAAAAAAAAAAD6AAAA+gAAQAAAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAjp0cmFrAAAAXHRraGQAAAADAAAAAAAAAAAAAAABAAAAAAAAA+gAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAIAAAACAAAAAAAkZWR0cwAAABxlbHN0AAAAAAAAAAEAAAPoAAAAAAABAAAAAAGybWRpYQAAACBtZGhkAAAAAAAAAAAAAAAAAABAAAAAQABVxAAAAAAALWhkbHIAAAAAAAAAAHZpZGUAAAAAAAAAAAAAAABWaWRlb0hhbmRsZXIAAAABXW1pbmYAAAAUdm1oZAAAAAEAAAAAAAAAAAAAACRkaW5mAAAAHGRyZWYAAAAAAAAAAQAAAAx1cmwgAAAAAQAAAR1zdGJsAAAAuXN0c2QAAAAAAAAAAQAAAKlhdmMxAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAIAAgBIAAAASAAAAAAAAAABDExhdmMgbGlieDI2NAAAAAAAAAAAAAAAAAAAAAAAAAAAGP//AAAAL2F2Y0MBQsAe/+EAF2dCwB7d+IiMBEAAAAMAQAAAAwCDxYvgAQAFaM4BlLIAAAAQcGFzcAAAAAEAAAABAAAAFGJ0cnQAAAAAAAAAeAAAAAAAAAAYc3R0cwAAAAAAAAABAAAAAQAAQAAAAAAcc3RzYwAAAAAAAAABAAAAAQAAAAEAAAABAAAAFHN0c3oAAAAAAAAADwAAAAEAAAAUc3RjbwAAAAAAAAABAAADGwAAAD11ZHRhAAAANW1ldGEAAAAAAAAAIWhkbHIAAAAAAAAAAG1kaXJhcHBsAAAAAAAAAAAAAAAACGlsc3QAAAAIZnJlZQAAABdtZGF0AAAAC2WIhAS8mKAAIL+A';

const GESTURE_EVENTS = ['click', 'touchend', 'keydown'] as const;
const HIDDEN_VIDEO_STYLE =
  'position:fixed;right:0;bottom:0;width:10px;height:10px;opacity:0.02;pointer-events:none;z-index:1;';
const WEB_LOCK_NAME = 'tabgrid-active-worker';
const WATCHDOG_INTERVAL_MS = 15_000;
const LAYER_REQUEST_TIMEOUT_MS = 1_500;

class LayerTimeoutError extends Error {
  constructor(ms: number) {
    super(`Wake lock layer timed out after ${ms}ms`);
    this.name = 'LayerTimeoutError';
  }
}

function withTimeout<T>(
  promise: Promise<T>,
  ms: number,
  onTimeout?: () => void
): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      onTimeout?.();
      reject(new LayerTimeoutError(ms));
    }, ms);
    if (typeof (timer as { unref?: () => void }).unref === 'function') {
      (timer as { unref: () => void }).unref();
    }
    promise.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      (err) => {
        clearTimeout(timer);
        reject(err);
      }
    );
  });
}

function getAudioContextConstructor(): AudioContextConstructor | null {
  const g = globalThis as {
    AudioContext?: AudioContextConstructor;
    webkitAudioContext?: AudioContextConstructor;
    window?: WindowLike;
  };
  const ctor =
    g.window?.AudioContext ??
    g.window?.webkitAudioContext ??
    g.AudioContext ??
    g.webkitAudioContext;
  return typeof ctor === 'function' ? ctor : null;
}

/**
 * Manages stacked browser keep-awake and anti-tab-freeze layers:
 * 1. Screen Wake Lock sentinel (`navigator.wakeLock.request('screen')`).
 * 2. Viewport-visible 10x10px muted looping playsinline H.264 MP4 `<video>` fallback.
 * 3. Silent looping Web Audio API `AudioBufferSourceNode` routed through a 0-gain `GainNode`.
 * 4. Held Web Locks API lock (`'tabgrid-active-worker'`) to prevent tab freeze/discard.
 * 5. Self-healing 15-second watchdog timer that re-acquires or resumes dropped layers.
 *
 * Screen/media layers start synchronously inside `enable()` before any `await`
 * so Safari preserves user gesture activation. If neither screen keep-awake layer
 * (`native` or `video`) is active after an attempt, passive gesture retry listeners
 * (`click`, `touchend`, `keydown`) remain armed on `window` and `needsGesture: true`
 * is reported until a screen layer succeeds.
 */
export class WakeLockManager {
  readonly wakeLockApiVersion = WAKE_LOCK_API_VERSION;
  private enabled = false;
  private sentinel: WakeLockSentinelLike | null = null;
  private sentinelReleaseListener: (() => void) | null = null;
  private videoEl: VideoElementLike | null = null;
  private videoActive = false;
  private audioCtx: AudioContextLike | null = null;
  private audioSource: AudioBufferSourceNodeLike | null = null;
  private audioGain: GainNodeLike | null = null;
  private audioStateListener: (() => void) | null = null;
  private audioActive = false;
  private webLockActive = false;
  private webLockRelease: (() => void) | null = null;
  private webLockEpoch = 0;
  private watchdogTimer: ReturnType<typeof setInterval> | null = null;
  private needsGestureFlag = false;
  private acquirePromise: Promise<boolean> | null = null;
  private acquireInFlightFromGesture = false;
  private acquireEpoch = 0;
  private lastNativeErrorValue: string | null = null;
  private visibilityListenerAttached = false;
  private pageShowListenerAttached = false;
  private gestureListenersAttached = false;
  private lastEmittedState = {
    active: false,
    needsGesture: false,
    native: false,
    video: false,
    audio: false,
    webLock: false
  };
  private readonly stateListeners = new Set<(state: WakeLockState) => void>();

  constructor(opts: WakeLockManagerOptions = {}) {
    if (opts.onStateChange) {
      this.stateListeners.add(opts.onStateChange);
    }
  }

  private detachSentinelListener(sentinel: WakeLockSentinelLike | null): void {
    if (sentinel && this.sentinelReleaseListener) {
      sentinel.removeEventListener?.('release', this.sentinelReleaseListener);
    }
    this.sentinelReleaseListener = null;
  }

  private detachAudioListener(ctx: AudioContextLike | null): void {
    if (ctx && this.audioStateListener) {
      ctx.removeEventListener?.('statechange', this.audioStateListener);
    }
    this.audioStateListener = null;
  }

  private readonly onVideoPauseOrEnd = (): void => {
    this.videoActive = false;
    this.emitStateIfChanged();
  };

  private readonly onVideoTimeUpdate = (): void => {
    const video = this.videoEl;
    if (!video) {
      return;
    }
    try {
      if (typeof video.currentTime === 'number' && video.currentTime >= 0.7) {
        video.currentTime = 0;
      }
    } catch {
      // Ignore seek errors on uninitialized or torn-down media elements.
    }
  };

  private canCreateVideoElement(doc?: DocumentLike): boolean {
    return (
      doc !== undefined &&
      typeof doc.createElement === 'function' &&
      typeof doc.body?.appendChild === 'function'
    );
  }

  private isAudioNeedsResume(): boolean {
    if (!this.audioCtx) {
      return false;
    }
    return this.audioCtx.state === 'suspended' || this.audioCtx.state === 'interrupted';
  }

  private hasWebLocksApi(): boolean {
    const nav = (globalThis as { navigator?: NavigatorWithWakeLock }).navigator;
    return typeof nav?.locks?.request === 'function';
  }

  private hasNativeWakeLockApi(): boolean {
    const nav = (globalThis as { navigator?: NavigatorWithWakeLock }).navigator;
    return typeof nav?.wakeLock?.request === 'function';
  }

  private hasScreenWakeLock(): boolean {
    return this.hasNativeWakeLockApi() ? this.hasActiveSentinel() : this.videoActive;
  }

  private formatError(err: unknown): string {
    if (err && typeof err === 'object') {
      const name =
        typeof (err as { name?: unknown }).name === 'string'
          ? (err as { name: string }).name.trim()
          : '';
      const message =
        typeof (err as { message?: unknown }).message === 'string'
          ? (err as { message: string }).message.trim()
          : '';
      if (name) {
        return message ? `${name}: ${message}` : name;
      }
      if (message) {
        return message;
      }
    }
    return String(err);
  }

  private markNeedsGestureIfScreenUnprotected(): void {
    if (this.enabled && !this.hasScreenWakeLock()) {
      this.needsGestureFlag = true;
      this.attachGestureListeners();
    }
  }

  private readonly onPageShow = (): void => {
    this.onVisibilityChange();
  };

  private readonly onVisibilityChange = (): void => {
    const doc = (globalThis as { document?: DocumentLike }).document;
    if (!this.enabled || doc?.visibilityState !== 'visible') {
      return;
    }
    if (this.hasWebLocksApi() && this.webLockRelease === null) {
      this.acquireWebLock();
    }
    if (!this.hasScreenWakeLock()) {
      this.markNeedsGestureIfScreenUnprotected();
      this.emitStateIfChanged();
    }
    const needsAudio =
      this.audioCtx !== null
        ? this.isAudioNeedsResume() || !this.audioActive
        : !this.audioActive && getAudioContextConstructor() !== null;
    if (!this.hasActiveSentinel() || !this.videoActive || needsAudio) {
      void this.acquire(false);
    }
  };

  private readonly onUserGesture = (): void => {
    if (this.enabled) {
      void this.enable({ fromGesture: true });
    }
  };

  private runWatchdogTick(): void {
    if (!this.enabled) {
      this.stopWatchdog();
      return;
    }
    const doc = (globalThis as { document?: DocumentLike }).document;
    if (doc?.visibilityState === 'hidden') {
      return;
    }
    const nativeSupported = this.hasNativeWakeLockApi();
    const needsNative = nativeSupported && !this.hasActiveSentinel();

    let needsVideo = false;
    if (this.videoEl !== null) {
      if (this.videoEl.paused === true) {
        this.videoActive = false;
        needsVideo = true;
      }
    } else if (!this.videoActive && this.canCreateVideoElement(doc)) {
      needsVideo = true;
    }

    let needsAudio = false;
    if (this.audioCtx !== null) {
      if (this.isAudioNeedsResume()) {
        this.audioActive = false;
        needsAudio = true;
      }
    } else if (!this.audioActive && getAudioContextConstructor() !== null) {
      needsAudio = true;
    }

    if (this.hasWebLocksApi() && this.webLockRelease === null) {
      this.acquireWebLock();
    }

    if (!this.hasScreenWakeLock()) {
      this.markNeedsGestureIfScreenUnprotected();
      this.emitStateIfChanged();
    }

    if (needsNative || needsVideo || needsAudio) {
      this.emitStateIfChanged();
      void this.acquire(false);
    }
  }

  private startWatchdog(): void {
    if (this.watchdogTimer !== null) {
      return;
    }
    this.watchdogTimer = setInterval(() => {
      this.runWatchdogTick();
    }, WATCHDOG_INTERVAL_MS);
    if (typeof (this.watchdogTimer as { unref?: () => void }).unref === 'function') {
      (this.watchdogTimer as { unref: () => void }).unref();
    }
  }

  private stopWatchdog(): void {
    if (this.watchdogTimer !== null) {
      clearInterval(this.watchdogTimer);
      this.watchdogTimer = null;
    }
  }

  private hasActiveSentinel(): boolean {
    return this.sentinel !== null && this.sentinel.released !== true;
  }

  private getLayers(): WakeLockLayers {
    return {
      native: this.hasActiveSentinel(),
      video: this.videoActive,
      audio: this.audioActive,
      webLock: this.webLockActive
    };
  }

  private emitStateIfChanged(): void {
    const active = this.isActive();
    const needsGesture = this.needsGestureFlag;
    const layers = this.getLayers();
    const prev = this.lastEmittedState;
    if (
      active === prev.active &&
      needsGesture === prev.needsGesture &&
      layers.native === prev.native &&
      layers.video === prev.video &&
      layers.audio === prev.audio &&
      layers.webLock === prev.webLock
    ) {
      return;
    }
    this.lastEmittedState = {
      active,
      needsGesture,
      native: layers.native,
      video: layers.video,
      audio: layers.audio,
      webLock: layers.webLock
    };
    const state: WakeLockState = { active, needsGesture, layers };
    for (const listener of this.stateListeners) {
      try {
        listener(state);
      } catch {
        // Isolate listener errors from wake-lock management.
      }
    }
  }

  private attachVisibilityListener(): void {
    if (!this.visibilityListenerAttached) {
      const doc = (globalThis as { document?: DocumentLike }).document;
      if (typeof doc?.addEventListener === 'function') {
        doc.addEventListener('visibilitychange', this.onVisibilityChange);
        this.visibilityListenerAttached = true;
      }
    }
    if (!this.pageShowListenerAttached) {
      const win = (globalThis as { window?: WindowLike }).window;
      if (typeof win?.addEventListener === 'function') {
        win.addEventListener('pageshow', this.onPageShow);
        this.pageShowListenerAttached = true;
      }
    }
  }

  private detachVisibilityListener(): void {
    if (this.visibilityListenerAttached) {
      const doc = (globalThis as { document?: DocumentLike }).document;
      if (typeof doc?.removeEventListener === 'function') {
        doc.removeEventListener('visibilitychange', this.onVisibilityChange);
      }
      this.visibilityListenerAttached = false;
    }
    if (this.pageShowListenerAttached) {
      const win = (globalThis as { window?: WindowLike }).window;
      if (typeof win?.removeEventListener === 'function') {
        win.removeEventListener('pageshow', this.onPageShow);
      }
      this.pageShowListenerAttached = false;
    }
  }

  private attachGestureListeners(): void {
    if (this.gestureListenersAttached) {
      return;
    }
    const win = (globalThis as { window?: WindowLike }).window;
    if (typeof win?.addEventListener !== 'function') {
      return;
    }
    for (const eventName of GESTURE_EVENTS) {
      win.addEventListener(eventName, this.onUserGesture, { passive: true, capture: true });
    }
    this.gestureListenersAttached = true;
  }

  private detachGestureListeners(): void {
    if (!this.gestureListenersAttached) {
      return;
    }
    const win = (globalThis as { window?: WindowLike }).window;
    if (typeof win?.removeEventListener === 'function') {
      for (const eventName of GESTURE_EVENTS) {
        win.removeEventListener(eventName, this.onUserGesture, true);
      }
    }
    this.gestureListenersAttached = false;
  }

  private createHiddenVideo(doc: DocumentLike): VideoElementLike | null {
    if (!this.canCreateVideoElement(doc)) {
      return null;
    }
    const video = doc.createElement!('video') as VideoElementLike | null;
    if (!video || typeof video.play !== 'function') {
      return null;
    }
    video.src = SILENT_MP4_DATA_URI;
    video.muted = true;
    video.defaultMuted = true;
    video.loop = true;
    video.playsInline = true;
    video.width = 10;
    video.height = 10;
    video.setAttribute?.('muted', '');
    video.setAttribute?.('loop', '');
    video.setAttribute?.('playsinline', '');
    video.setAttribute?.('webkit-playsinline', '');
    video.setAttribute?.('aria-hidden', 'true');
    if (video.style) {
      video.style.cssText = HIDDEN_VIDEO_STYLE;
    }
    video.addEventListener?.('pause', this.onVideoPauseOrEnd);
    video.addEventListener?.('ended', this.onVideoPauseOrEnd);
    video.addEventListener?.('timeupdate', this.onVideoTimeUpdate);
    doc.body!.appendChild!(video);
    return video;
  }

  private destroyVideo(video: VideoElementLike | null): void {
    if (!video) {
      return;
    }
    video.removeEventListener?.('pause', this.onVideoPauseOrEnd);
    video.removeEventListener?.('ended', this.onVideoPauseOrEnd);
    video.removeEventListener?.('timeupdate', this.onVideoTimeUpdate);
    try {
      video.pause?.();
    } catch {
      // Ignore pause failures during teardown.
    }
    try {
      video.src = '';
    } catch {
      // Ignore src reset failures.
    }
    try {
      video.load?.();
    } catch {
      // Ignore load failures in minimal DOM environments.
    }
    try {
      if (typeof video.remove === 'function') {
        video.remove();
      } else {
        video.parentNode?.removeChild?.(video);
      }
    } catch {
      // Ignore DOM removal failures.
    }
  }

  private createSilentAudio(): AudioContextLike | null {
    const AudioCtxCtor = getAudioContextConstructor();
    if (!AudioCtxCtor) {
      return null;
    }
    const ctx = new AudioCtxCtor();
    let source: AudioBufferSourceNodeLike | null = null;
    let gain: GainNodeLike | null = null;
    try {
      const sampleRate =
        typeof ctx.sampleRate === 'number' && Number.isFinite(ctx.sampleRate) && ctx.sampleRate > 0
          ? Math.round(ctx.sampleRate)
          : 44_100;
      const buffer = ctx.createBuffer(1, sampleRate, sampleRate);
      source = ctx.createBufferSource();
      source.buffer = buffer;
      source.loop = true;
      gain = ctx.createGain();
      gain.gain.value = 0;
      source.connect(gain);
      gain.connect(ctx.destination);
      source.start();

      const onStateChange = (): void => {
        if (this.audioCtx !== ctx) {
          return;
        }
        const nextActive = ctx.state === 'running';
        if (nextActive !== this.audioActive) {
          this.audioActive = nextActive;
          this.emitStateIfChanged();
        }
      };
      this.audioCtx = ctx;
      this.audioSource = source;
      this.audioGain = gain;
      this.audioStateListener = onStateChange;
      ctx.addEventListener?.('statechange', onStateChange);
      return ctx;
    } catch (err) {
      this.detachAudioListener(ctx);
      try {
        source?.stop?.();
      } catch {
        // Ignore stop failures during partial setup cleanup.
      }
      try {
        source?.disconnect?.();
      } catch {
        // Ignore disconnect failures during partial setup cleanup.
      }
      try {
        gain?.disconnect?.();
      } catch {
        // Ignore disconnect failures during partial setup cleanup.
      }
      try {
        const closed = ctx.close?.();
        if (closed && typeof (closed as Promise<void>).catch === 'function') {
          void (closed as Promise<void>).catch(() => {});
        }
      } catch {
        // Ignore close failures during partial setup cleanup.
      }
      throw err;
    }
  }

  private async stopAudio(): Promise<void> {
    const ctx = this.audioCtx;
    const source = this.audioSource;
    const gain = this.audioGain;
    this.audioCtx = null;
    this.audioSource = null;
    this.audioGain = null;
    this.audioActive = false;
    this.detachAudioListener(ctx);

    try {
      source?.stop?.();
    } catch {
      // Ignore stop failures (e.g. already stopped).
    }
    try {
      source?.disconnect?.();
    } catch {
      // Ignore disconnect failures.
    }
    try {
      gain?.disconnect?.();
    } catch {
      // Ignore disconnect failures.
    }
    if (ctx) {
      try {
        await ctx.close?.();
      } catch {
        // Ignore close failures (e.g. already closed).
      }
    }
  }

  private acquireWebLock(): void {
    if (this.webLockRelease !== null) {
      return;
    }
    const nav = (globalThis as { navigator?: NavigatorWithWakeLock }).navigator;
    if (typeof nav?.locks?.request !== 'function') {
      return;
    }
    const lockEpoch = ++this.webLockEpoch;
    let releaseFn!: () => void;
    const heldPromise = new Promise<void>((resolve) => {
      releaseFn = resolve;
    });
    this.webLockRelease = releaseFn;

    try {
      const lockPromise = nav.locks.request(WEB_LOCK_NAME, async () => {
        if (!this.enabled || this.webLockEpoch !== lockEpoch) {
          return;
        }
        this.webLockActive = true;
        this.emitStateIfChanged();
        await heldPromise;
      });
      if (lockPromise && typeof (lockPromise as Promise<unknown>).then === 'function') {
        void (lockPromise as Promise<unknown>).then(
          () => {
            if (this.webLockEpoch === lockEpoch) {
              this.webLockActive = false;
              this.webLockRelease = null;
              this.emitStateIfChanged();
            }
          },
          () => {
            if (this.webLockEpoch === lockEpoch) {
              this.webLockActive = false;
              this.webLockRelease = null;
              this.emitStateIfChanged();
            }
          }
        );
      }
    } catch {
      if (this.webLockEpoch === lockEpoch) {
        this.webLockActive = false;
        this.webLockRelease = null;
      }
    }
  }

  private releaseWebLock(): void {
    this.webLockEpoch += 1;
    const release = this.webLockRelease;
    this.webLockRelease = null;
    this.webLockActive = false;
    if (release) {
      release();
    }
  }

  private acquire(fromGesture = false): Promise<boolean> {
    if (this.acquirePromise) {
      if (!fromGesture || this.acquireInFlightFromGesture) {
        return this.acquirePromise;
      }
      // Supersede an in-flight non-gesture acquire so user activation is used synchronously.
      this.acquirePromise = null;
      this.acquireInFlightFromGesture = false;
    }

    const nav = (globalThis as { navigator?: NavigatorWithWakeLock }).navigator;
    const doc = (globalThis as { document?: DocumentLike }).document;
    const wakeLock = nav?.wakeLock;
    const canTryNative = typeof wakeLock?.request === 'function' && !this.hasActiveSentinel();
    const canCreateVideo = this.videoEl !== null || this.canCreateVideoElement(doc);
    const canTryVideo = canCreateVideo && !this.videoActive;
    const audioCtor = getAudioContextConstructor();
    const canTryAudio =
      this.audioCtx !== null
        ? this.isAudioNeedsResume() || !this.audioActive
        : audioCtor !== null && !this.audioActive;

    // Ensure the Web Locks tab-freeze guard is requested synchronously while enabled.
    if (this.hasWebLocksApi() && this.webLockRelease === null) {
      this.acquireWebLock();
    }

    if (!canTryNative && !canTryVideo && !canTryAudio) {
      return Promise.resolve(this.isActive());
    }

    const epoch = ++this.acquireEpoch;
    this.acquireInFlightFromGesture = fromGesture;

    // Layer 1: Start native Wake Lock synchronously before any await to preserve user gesture.
    let nativeAttempted = false;
    let nativePromise: Promise<WakeLockSentinelLike | null> | null = null;
    let nativeThrewSync = false;
    let nativeSyncError: unknown = null;
    if (canTryNative) {
      nativeAttempted = true;
      try {
        nativePromise = wakeLock!.request('screen');
      } catch (err) {
        nativePromise = null;
        nativeThrewSync = true;
        nativeSyncError = err;
      }
    }

    // Layer 2: Start viewport-visible silent looping MP4 <video> synchronously before any await for iOS Safari.
    let videoAttempted = false;
    let createdVideo: VideoElementLike | null = null;
    let videoPromise: Promise<void> | void | null = null;
    let videoSyncFailed = false;
    if (canTryVideo) {
      try {
        const video = this.videoEl ?? this.createHiddenVideo(doc!);
        if (video) {
          videoAttempted = true;
          createdVideo = video;
          this.videoEl = video;
          videoPromise = video.play?.();
        }
      } catch {
        if (createdVideo) {
          this.destroyVideo(createdVideo);
          if (this.videoEl === createdVideo) {
            this.videoEl = null;
          }
          createdVideo = null;
        }
        videoAttempted = true;
        videoSyncFailed = true;
      }
    }

    // Layer 3: Start/resume silent Web Audio API keep-alive synchronously before any await.
    let audioAttempted = false;
    let activeAudioCtx: AudioContextLike | null = null;
    let audioPromise: Promise<void> | void | null = null;
    let audioSyncFailed = false;
    if (canTryAudio) {
      try {
        const ctx = this.audioCtx ?? this.createSilentAudio();
        if (ctx) {
          audioAttempted = true;
          activeAudioCtx = ctx;
          audioPromise = ctx.resume?.();
        }
      } catch {
        void this.stopAudio();
        audioAttempted = true;
        audioSyncFailed = true;
      }
    }

    const promise = (async (): Promise<boolean> => {
      try {
        let nativeTimedOut = false;
        if (nativeAttempted && nativePromise) {
          void Promise.resolve(nativePromise).then(
            (lateSentinel) => {
              if (nativeTimedOut && lateSentinel && typeof lateSentinel.release === 'function') {
                try {
                  void Promise.resolve(lateSentinel.release()).catch(() => {});
                } catch {
                  // Ignore synchronous release errors.
                }
              }
            },
            () => {
              // Ignore late rejections; handled by withTimeout below.
            }
          );
        }

        const [nativeResult, videoResult, audioResult] = await Promise.allSettled([
          nativeAttempted && nativePromise
            ? withTimeout(
                Promise.resolve(nativePromise),
                LAYER_REQUEST_TIMEOUT_MS,
                () => {
                  nativeTimedOut = true;
                }
              )
            : Promise.resolve(null),
          videoAttempted && !videoSyncFailed
            ? withTimeout(Promise.resolve(videoPromise), LAYER_REQUEST_TIMEOUT_MS)
            : Promise.resolve(undefined),
          audioAttempted && !audioSyncFailed
            ? withTimeout(Promise.resolve(audioPromise), LAYER_REQUEST_TIMEOUT_MS)
            : Promise.resolve(undefined)
        ]);

        const sentinel: WakeLockSentinelLike | null =
          nativeAttempted && nativePromise && nativeResult.status === 'fulfilled'
            ? nativeResult.value
            : null;

        let videoOk = this.videoActive;
        if (videoAttempted) {
          videoOk =
            !videoSyncFailed &&
            videoResult.status === 'fulfilled' &&
            createdVideo !== null &&
            createdVideo.paused !== true;
        }

        let audioOk = this.audioActive;
        if (audioAttempted) {
          audioOk =
            !audioSyncFailed &&
            activeAudioCtx !== null &&
            ((audioResult.status === 'fulfilled' &&
              activeAudioCtx.state !== 'suspended' &&
              activeAudioCtx.state !== 'interrupted' &&
              activeAudioCtx.state !== 'closed') ||
              (audioResult.status === 'rejected' &&
                audioResult.reason instanceof LayerTimeoutError &&
                activeAudioCtx.state === 'running'));
        }

        if (!this.enabled || this.acquireEpoch !== epoch) {
          // disable() or a newer enable() ran while requests were in flight.
          if (sentinel) {
            try {
              await sentinel.release();
            } catch {
              // Ignore release failures.
            }
          }
          if (createdVideo && createdVideo !== this.videoEl) {
            this.destroyVideo(createdVideo);
          } else if (createdVideo && !this.enabled) {
            this.destroyVideo(createdVideo);
            this.videoEl = null;
            this.videoActive = false;
          }
          if (activeAudioCtx && !this.enabled) {
            await this.stopAudio();
          }
          return false;
        }

        if (nativeAttempted) {
          if (sentinel) {
            if (this.sentinel) {
              this.detachSentinelListener(this.sentinel);
            }
            this.lastNativeErrorValue = null;
            const acquiredSentinel = sentinel;
            const onRelease = (): void => {
              if (this.sentinel !== acquiredSentinel) {
                return;
              }
              this.detachSentinelListener(acquiredSentinel);
              this.sentinel = null;
              if (this.enabled) {
                this.markNeedsGestureIfScreenUnprotected();
              }
              this.emitStateIfChanged();
            };
            this.sentinel = acquiredSentinel;
            this.sentinelReleaseListener = onRelease;
            acquiredSentinel.addEventListener?.('release', onRelease);
          } else if (!this.hasActiveSentinel()) {
            if (this.sentinel) {
              this.detachSentinelListener(this.sentinel);
            }
            this.sentinel = null;
            this.lastNativeErrorValue = nativeThrewSync
              ? this.formatError(nativeSyncError)
              : nativeResult.status === 'rejected'
                ? this.formatError(nativeResult.reason)
                : 'Screen wake lock unavailable';
          }
        }

        if (videoAttempted) {
          if (videoOk && this.videoEl === createdVideo) {
            this.videoActive = true;
          } else if (createdVideo && this.videoEl === createdVideo) {
            this.videoActive = false;
            this.videoEl = null;
            this.destroyVideo(createdVideo);
          }
        }

        if (audioAttempted && activeAudioCtx && this.audioCtx === activeAudioCtx) {
          this.audioActive = audioOk;
        }

        const active = this.isActive();
        const screenActive = this.hasScreenWakeLock();
        if (screenActive) {
          this.needsGestureFlag = false;
          this.detachGestureListeners();
        } else if (nativeAttempted || videoAttempted || audioAttempted) {
          this.needsGestureFlag = true;
          this.attachGestureListeners();
        }

        this.emitStateIfChanged();
        return active;
      } finally {
        if (this.acquireEpoch === epoch) {
          this.acquirePromise = null;
          this.acquireInFlightFromGesture = false;
        }
      }
    })();

    this.acquirePromise = promise;
    return promise;
  }

  onStateChange(listener: (state: WakeLockState) => void): () => void {
    this.stateListeners.add(listener);
    return () => {
      this.stateListeners.delete(listener);
    };
  }

  enable(opts?: WakeLockEnableOptions): Promise<boolean> {
    this.enabled = true;
    this.attachVisibilityListener();
    this.startWatchdog();
    return this.acquire(Boolean(opts?.fromGesture));
  }

  async disable(): Promise<void> {
    this.enabled = false;
    this.acquireEpoch += 1;
    this.acquirePromise = null;
    this.acquireInFlightFromGesture = false;
    this.needsGestureFlag = false;
    this.lastNativeErrorValue = null;
    this.stopWatchdog();
    this.detachVisibilityListener();
    this.detachGestureListeners();
    this.releaseWebLock();

    const currentVideo = this.videoEl;
    this.videoEl = null;
    this.videoActive = false;
    this.destroyVideo(currentVideo);

    await this.stopAudio();

    const current = this.sentinel;
    this.sentinel = null;
    this.detachSentinelListener(current);
    if (current) {
      try {
        await current.release();
      } catch {
        // Ignore release failures (e.g. already released by the UA).
      }
    }

    this.emitStateIfChanged();
  }

  isActive(): boolean {
    return this.hasActiveSentinel() || this.videoActive || this.audioActive;
  }

  getNeedsGesture(): boolean {
    return this.needsGestureFlag;
  }

  getLastNativeError(): string | null {
    return this.lastNativeErrorValue;
  }

  getState(): WakeLockState {
    return {
      active: this.isActive(),
      needsGesture: this.needsGestureFlag,
      layers: this.getLayers()
    };
  }
}

/**
 * Ergonomic Screen Wake Lock wrapper exposing `isActive` and `needsGesture`
 * getters over `WakeLockManager`.
 */
export class ScreenWakeLock {
  private readonly manager: WakeLockManager;

  constructor(opts: WakeLockManagerOptions = {}) {
    this.manager = new WakeLockManager(opts);
  }

  get isActive(): boolean {
    return this.manager.isActive();
  }

  get needsGesture(): boolean {
    return this.manager.getNeedsGesture();
  }

  getLastNativeError(): string | null {
    return this.manager.getLastNativeError();
  }

  getState(): WakeLockState {
    return this.manager.getState();
  }

  onStateChange(listener: (state: WakeLockState) => void): () => void {
    return this.manager.onStateChange(listener);
  }

  enable(opts?: WakeLockEnableOptions): Promise<boolean> {
    return this.manager.enable(opts);
  }

  disable(): Promise<void> {
    return this.manager.disable();
  }
}
