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

interface DocumentLike {
  visibilityState?: string;
  addEventListener?(type: string, listener: () => void): void;
  removeEventListener?(type: string, listener: () => void): void;
}

/**
 * Manages a Screen Wake Lock sentinel and automatically re-acquires it when
 * the page returns to the foreground (`document.visibilitychange`).
 */
export class WakeLockManager {
  private enabled = false;
  private sentinel: WakeLockSentinelLike | null = null;
  private acquirePromise: Promise<boolean> | null = null;
  private visibilityListenerAttached = false;

  private readonly onSentinelRelease = (): void => {
    this.sentinel = null;
  };

  private readonly onVisibilityChange = (): void => {
    const doc = (globalThis as { document?: DocumentLike }).document;
    if (this.enabled && !this.isActive() && doc?.visibilityState === 'visible') {
      void this.acquire();
    }
  };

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

  private acquire(): Promise<boolean> {
    if (this.isActive()) {
      return Promise.resolve(true);
    }
    if (this.acquirePromise) {
      return this.acquirePromise;
    }
    const nav = (globalThis as { navigator?: NavigatorWithWakeLock }).navigator;
    const wakeLock = nav?.wakeLock;
    if (typeof wakeLock?.request !== 'function') {
      return Promise.resolve(false);
    }

    const promise = (async (): Promise<boolean> => {
      try {
        const sentinel = await wakeLock.request('screen');
        if (!this.enabled) {
          // disable() was called while request('screen') was in flight.
          try {
            await sentinel.release();
          } catch {
            // Ignore release failures.
          }
          return false;
        }
        this.sentinel = sentinel;
        sentinel.addEventListener?.('release', this.onSentinelRelease);
        return this.isActive();
      } catch {
        this.sentinel = null;
        return false;
      } finally {
        this.acquirePromise = null;
      }
    })();

    this.acquirePromise = promise;
    return promise;
  }

  async enable(): Promise<boolean> {
    this.enabled = true;
    this.attachVisibilityListener();
    return this.acquire();
  }

  async disable(): Promise<void> {
    this.enabled = false;
    this.detachVisibilityListener();

    const current = this.sentinel;
    this.sentinel = null;
    if (current) {
      current.removeEventListener?.('release', this.onSentinelRelease);
      try {
        await current.release();
      } catch {
        // Ignore release failures (e.g. already released by the UA).
      }
    }
  }

  isActive(): boolean {
    return this.sentinel !== null && this.sentinel.released !== true;
  }
}
