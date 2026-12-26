import type { ServerResponse } from 'node:http';
import type { ClusterSnapshot, GridEvent } from '@tabgrid/protocol';

export interface SseBrokerOptions {
  /** Keepalive comment interval in milliseconds. Defaults to 15000. */
  keepaliveIntervalMs?: number;
}

function formatEvent(event: GridEvent): string {
  return `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`;
}

/**
 * Manages Server-Sent Events (SSE) client streams for real-time grid updates.
 */
export class SseBroker {
  private readonly clients = new Set<ServerResponse>();
  private readonly keepaliveTimer: NodeJS.Timeout | undefined;
  private closed = false;

  constructor(options: SseBrokerOptions = {}) {
    const keepaliveMs = options.keepaliveIntervalMs ?? 15_000;
    if (keepaliveMs > 0) {
      this.keepaliveTimer = setInterval(() => {
        this.sendPing();
      }, keepaliveMs);
      this.keepaliveTimer.unref();
    }
  }

  /** Number of currently connected SSE clients. */
  get clientCount(): number {
    return this.clients.size;
  }

  /**
   * Upgrades an HTTP response to an SSE stream and sends the initial snapshot.
   */
  addClient(res: ServerResponse, initialSnapshot: ClusterSnapshot): void {
    if (this.closed || res.writableEnded || res.destroyed) {
      if (!res.writableEnded && !res.destroyed) {
        res.statusCode = 503;
        res.end('SSE broker closed');
      }
      return;
    }

    res.statusCode = 200;
    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    if (typeof res.flushHeaders === 'function') {
      res.flushHeaders();
    }

    const cleanup = (): void => {
      this.clients.delete(res);
    };

    res.on('close', cleanup);
    res.on('error', cleanup);
    res.on('finish', cleanup);

    this.clients.add(res);

    const snapshotEvent: GridEvent = {
      type: 'snapshot',
      timestamp: Date.now(),
      data: initialSnapshot
    };

    if (!this.safeWrite(res, formatEvent(snapshotEvent))) {
      this.clients.delete(res);
    }
  }

  /**
   * Broadcasts a GridEvent to all connected SSE clients.
   */
  broadcast(event: GridEvent): void {
    if (this.closed || this.clients.size === 0) {
      return;
    }
    const frame = formatEvent(event);
    for (const res of Array.from(this.clients)) {
      if (!this.safeWrite(res, frame)) {
        this.clients.delete(res);
      }
    }
  }

  /**
   * Sends a keepalive comment frame to all connected clients.
   */
  sendPing(): void {
    if (this.closed || this.clients.size === 0) {
      return;
    }
    const frame = ': ping\n\n';
    for (const res of Array.from(this.clients)) {
      if (!this.safeWrite(res, frame)) {
        this.clients.delete(res);
      }
    }
  }

  /**
   * Stops keepalive timers and closes all active SSE connections.
   */
  close(): void {
    if (this.closed) {
      return;
    }
    this.closed = true;
    if (this.keepaliveTimer) {
      clearInterval(this.keepaliveTimer);
    }
    for (const res of Array.from(this.clients)) {
      this.clients.delete(res);
      if (!res.writableEnded && !res.destroyed) {
        try {
          res.end();
        } catch {
          // Ignore write errors during shutdown.
        }
      }
    }
  }

  private safeWrite(res: ServerResponse, chunk: string): boolean {
    if (res.writableEnded || res.destroyed) {
      return false;
    }
    try {
      res.write(chunk);
      return true;
    } catch {
      try {
        res.destroy();
      } catch {
        // Ignore destroy errors.
      }
      return false;
    }
  }
}
