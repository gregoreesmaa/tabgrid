interface WakeLockSentinelLike {
  readonly released?: boolean;
  release(): Promise<void>;
  addEventListener?(type: string, listener: () => void): void;
  removeEventListener?(type: string, listener: () => void): void;
}

interface NavigatorWithWakeLock {
  wakeLock?: {
    request(type: 'screen'): Promise<WakeLockSentinelLike>;
  };
}

interface VideoElementLike {
  src: string;
  muted: boolean;
  loop: boolean;
  playsInline: boolean;
  width: number;
  height: number;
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

interface DocumentLike {
  visibilityState?: string;
  body?: { appendChild?(node: unknown): void } | null;
  createElement?(tag: string): unknown;
  addEventListener?(type: string, listener: () => void): void;
  removeEventListener?(type: string, listener: () => void): void;
}

interface WindowLike {
  addEventListener?(type: string, listener: () => void, options?: AddEventListenerOptions): void;
  removeEventListener?(type: string, listener: () => void): void;
}

export interface WakeLockState {
  active: boolean;
  needsGesture: boolean;
}

export interface WakeLockManagerOptions {
  onStateChange?: (state: WakeLockState) => void;
}

// Valid minimal H.264 Constrained Baseline yuv420p silent 1s MP4 (810 bytes, rendered at 1x1px).
const SILENT_MP4_DATA_URI =
  'data:video/mp4;base64,AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAALrbW9vdgAAAGxtdmhkAAAAAAAAAAAAAAAAAAAD6AAAA+gAAQAAAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAjp0cmFrAAAAXHRraGQAAAADAAAAAAAAAAAAAAABAAAAAAAAA+gAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAIAAAACAAAAAAAkZWR0cwAAABxlbHN0AAAAAAAAAAEAAAPoAAAAAAABAAAAAAGybWRpYQAAACBtZGhkAAAAAAAAAAAAAAAAAABAAAAAQABVxAAAAAAALWhkbHIAAAAAAAAAAHZpZGUAAAAAAAAAAAAAAABWaWRlb0hhbmRsZXIAAAABXW1pbmYAAAAUdm1oZAAAAAEAAAAAAAAAAAAAACRkaW5mAAAAHGRyZWYAAAAAAAAAAQAAAAx1cmwgAAAAAQAAAR1zdGJsAAAAuXN0c2QAAAAAAAAAAQAAAKlhdmMxAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAIAAgBIAAAASAAAAAAAAAABDExhdmMgbGlieDI2NAAAAAAAAAAAAAAAAAAAAAAAAAAAGP//AAAAL2F2Y0MBQsAe/+EAF2dCwB7d+IiMBEAAAAMAQAAAAwCDxYvgAQAFaM4BlLIAAAAQcGFzcAAAAAEAAAABAAAAFGJ0cnQAAAAAAAAAeAAAAAAAAAAYc3R0cwAAAAAAAAABAAAAAQAAQAAAAAAcc3RzYwAAAAAAAAABAAAAAQAAAAEAAAABAAAAFHN0c3oAAAAAAAAADwAAAAEAAAAUc3RjbwAAAAAAAAABAAADGwAAAD11ZHRhAAAANW1ldGEAAAAAAAAAIWhkbHIAAAAAAAAAAG1kaXJhcHBsAAAAAAAAAAAAAAAACGlsc3QAAAAIZnJlZQAAABdtZGF0AAAAC2WIhAS8mKAAIL+A';

const GESTURE_EVENTS = ['pointerdown', 'touchstart', 'keydown'] as const;
const HIDDEN_VIDEO_STYLE =
  'position:fixed;left:-9999px;top:0;width:1px;height:1px;opacity:0.001;pointer-events:none';

/**
 * Manages a Screen Wake Lock sentinel with an iOS/iPadOS-safe 1x1px muted
 * looping playsinline MP4 `<video>` fallback. Both mechanisms start
 * synchronously inside `enable()` before any `await` so Safari preserves user
 * gesture activation. If both fail, attaches one-time passive gesture retry
 * listeners on `window` and reports `needsGesture: true`.
 */
export class WakeLockManager {
  private enabled = false;
  private sentinel: WakeLockSentinelLike | null = null;
  private sentinelReleaseListener: (() => void) | null = null;
  private videoEl: VideoElementLike | null = null;
  private videoActive = false;
  private needsGestureFlag = false;
  private acquirePromise: Promise<boolean> | null = null;
  private acquireEpoch = 0;
  private visibilityListenerAttached = false;
  private gestureListenersAttached = false;
  private lastEmittedActive = false;
  private lastEmittedNeedsGesture = false;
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

  private readonly onVideoPauseOrEnd = (): void => {
    this.videoActive = false;
    this.emitStateIfChanged();
  };

  private readonly onVisibilityChange = (): void => {
    const doc = (globalThis as { document?: DocumentLike }).document;
    if (
      this.enabled &&
      doc?.visibilityState === 'visible' &&
      (!this.hasActiveSentinel() || !this.videoActive)
    ) {
      void this.acquire();
    }
  };

  private readonly onUserGesture = (): void => {
    this.detachGestureListeners();
    if (this.enabled) {
      void this.enable();
    }
  };

  private hasActiveSentinel(): boolean {
    return this.sentinel !== null && this.sentinel.released !== true;
  }

  private emitStateIfChanged(): void {
    const active = this.isActive();
    const needsGesture = this.needsGestureFlag;
    if (active === this.lastEmittedActive && needsGesture === this.lastEmittedNeedsGesture) {
      return;
    }
    this.lastEmittedActive = active;
    this.lastEmittedNeedsGesture = needsGesture;
    const state: WakeLockState = { active, needsGesture };
    for (const listener of this.stateListeners) {
      try {
        listener(state);
      } catch {
        // Isolate listener errors from wake-lock management.
      }
    }
  }

  private attachVisibilityListener(): void {
    if (this.visibilityListenerAttached) {
      return;
    }
    const doc = (globalThis as { document?: DocumentLike }).document;
    if (typeof doc?.addEventListener === 'function') {
      doc.addEventListener('visibilitychange', this.onVisibilityChange);
      this.visibilityListenerAttached = true;
    }
  }

  private detachVisibilityListener(): void {
    if (!this.visibilityListenerAttached) {
      return;
    }
    const doc = (globalThis as { document?: DocumentLike }).document;
    if (typeof doc?.removeEventListener === 'function') {
      doc.removeEventListener('visibilitychange', this.onVisibilityChange);
    }
    this.visibilityListenerAttached = false;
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
      win.addEventListener(eventName, this.onUserGesture, { passive: true });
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
        win.removeEventListener(eventName, this.onUserGesture);
      }
    }
    this.gestureListenersAttached = false;
  }

  private createHiddenVideo(doc: DocumentLike): VideoElementLike | null {
    if (typeof doc.createElement !== 'function' || typeof doc.body?.appendChild !== 'function') {
      return null;
    }
    const video = doc.createElement('video') as VideoElementLike | null;
    if (!video || typeof video.play !== 'function') {
      return null;
    }
    video.src = SILENT_MP4_DATA_URI;
    video.muted = true;
    video.loop = true;
    video.playsInline = true;
    video.width = 1;
    video.height = 1;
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
    doc.body.appendChild(video);
    return video;
  }

  private destroyVideo(video: VideoElementLike | null): void {
    if (!video) {
      return;
    }
    video.removeEventListener?.('pause', this.onVideoPauseOrEnd);
    video.removeEventListener?.('ended', this.onVideoPauseOrEnd);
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

  private acquire(): Promise<boolean> {
    if (this.acquirePromise) {
      return this.acquirePromise;
    }

    const nav = (globalThis as { navigator?: NavigatorWithWakeLock }).navigator;
    const doc = (globalThis as { document?: DocumentLike }).document;
    const wakeLock = nav?.wakeLock;
    const canTryNative = typeof wakeLock?.request === 'function' && !this.hasActiveSentinel();
    const canCreateVideo =
      this.videoEl !== null ||
      (doc !== undefined &&
        typeof doc.createElement === 'function' &&
        typeof doc.body?.appendChild === 'function');
    const canTryVideo = canCreateVideo && !this.videoActive;

    if (this.hasActiveSentinel() && (this.videoActive || !canCreateVideo)) {
      return Promise.resolve(true);
    }
    if (!canTryNative && !canTryVideo) {
      return Promise.resolve(this.isActive());
    }

    const epoch = ++this.acquireEpoch;

    // Start native Wake Lock synchronously before any await to preserve user gesture.
    let nativeAttempted = false;
    let nativePromise: Promise<WakeLockSentinelLike | null> | null = null;
    if (canTryNative) {
      nativeAttempted = true;
      try {
        nativePromise = wakeLock!.request('screen');
      } catch {
        nativePromise = null;
      }
    }

    // Start 1x1 silent looping MP4 <video> synchronously before any await for iOS Safari.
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

    const promise = (async (): Promise<boolean> => {
      try {
        let sentinel: WakeLockSentinelLike | null = null;
        let videoOk = this.videoActive;

        if (nativePromise && videoAttempted && !videoSyncFailed) {
          const [nativeResult, videoResult] = await Promise.allSettled([
            nativePromise,
            Promise.resolve(videoPromise)
          ]);
          sentinel = nativeResult.status === 'fulfilled' ? nativeResult.value : null;
          videoOk =
            videoResult.status === 'fulfilled' &&
            createdVideo !== null &&
            createdVideo.paused !== true;
        } else {
          if (nativePromise) {
            try {
              sentinel = await nativePromise;
            } catch {
              sentinel = null;
            }
          }
          if (videoAttempted && !videoSyncFailed) {
            try {
              await videoPromise;
              videoOk = createdVideo !== null && createdVideo.paused !== true;
            } catch {
              videoOk = false;
            }
          } else if (videoSyncFailed) {
            videoOk = false;
          }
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
          return false;
        }

        if (nativeAttempted) {
          if (sentinel) {
            if (this.sentinel) {
              this.detachSentinelListener(this.sentinel);
            }
            const acquiredSentinel = sentinel;
            const onRelease = (): void => {
              if (this.sentinel !== acquiredSentinel) {
                return;
              }
              this.detachSentinelListener(acquiredSentinel);
              this.sentinel = null;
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

        const active = this.isActive();
        if (active) {
          this.needsGestureFlag = false;
          this.detachGestureListeners();
        } else if (nativeAttempted || videoAttempted) {
          this.needsGestureFlag = true;
          this.attachGestureListeners();
        }

        this.emitStateIfChanged();
        return active;
      } finally {
        if (this.acquireEpoch === epoch) {
          this.acquirePromise = null;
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

  enable(): Promise<boolean> {
    this.enabled = true;
    this.attachVisibilityListener();
    return this.acquire();
  }

  async disable(): Promise<void> {
    this.enabled = false;
    this.acquireEpoch += 1;
    this.acquirePromise = null;
    this.needsGestureFlag = false;
    this.detachVisibilityListener();
    this.detachGestureListeners();

    const currentVideo = this.videoEl;
    this.videoEl = null;
    this.videoActive = false;
    this.destroyVideo(currentVideo);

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
    return this.hasActiveSentinel() || this.videoActive;
  }

  getNeedsGesture(): boolean {
    return this.needsGestureFlag;
  }

  getState(): WakeLockState {
    return {
      active: this.isActive(),
      needsGesture: this.needsGestureFlag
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

  getState(): WakeLockState {
    return this.manager.getState();
  }

  onStateChange(listener: (state: WakeLockState) => void): () => void {
    return this.manager.onStateChange(listener);
  }

  enable(): Promise<boolean> {
    return this.manager.enable();
  }

  disable(): Promise<void> {
    return this.manager.disable();
  }
}
