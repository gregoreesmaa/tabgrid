import type { ServerResponse } from 'node:http';
import type { ClusterSnapshot, GridEvent } from '@tabgrid/protocol';

export interface SseBrokerOptions {
  /** Keepalive comment interval in milliseconds. Defaults to 15000. */
  keepaliveIntervalMs?: number;
  /** Maximum number of concurrent SSE clients. Defaults to 256. */
  maxClients?: number;
  /** Maximum queued writable bytes before disconnecting a stalled client. Defaults to 2 MiB. */
  maxBufferedBytes?: number;
}

const DEFAULT_MAX_CLIENTS = 256;
const DEFAULT_MAX_BUFFERED_BYTES = 2 * 1024 * 1024;

function formatEvent(event: GridEvent): string {
  return `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`;
}

/**
 * Manages Server-Sent Events (SSE) client streams for real-time grid updates.
 */
export class SseBroker {
  private readonly clients = new Set<ServerResponse>();
  private readonly keepaliveTimer: NodeJS.Timeout | undefined;
  private readonly maxClients: number;
  private readonly maxBufferedBytes: number;
  private closed = false;

  constructor(options: SseBrokerOptions = {}) {
    const keepaliveMs = options.keepaliveIntervalMs ?? 15_000;
    this.maxClients = options.maxClients ?? DEFAULT_MAX_CLIENTS;
    this.maxBufferedBytes = options.maxBufferedBytes ?? DEFAULT_MAX_BUFFERED_BYTES;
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

  /** Maximum number of concurrent SSE clients permitted. */
  get maxClientCount(): number {
    return this.maxClients;
  }

  /** Returns true when the broker is open and has capacity for another client. */
  canAcceptClient(): boolean {
    return !this.closed && this.clients.size < this.maxClients;
  }

  /**
   * Upgrades an HTTP response to an SSE stream and sends the initial snapshot.
   * Returns false if the broker is closed or at `maxClients` capacity.
   */
  addClient(res: ServerResponse, initialSnapshot: ClusterSnapshot): boolean {
    if (this.closed || res.writableEnded || res.destroyed) {
      if (!res.writableEnded && !res.destroyed) {
        res.statusCode = 503;
        res.end('SSE broker closed');
      }
      return false;
    }

    if (this.clients.size >= this.maxClients) {
      return false;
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

    const frame = formatEvent(snapshotEvent);
    const frameBytes = Buffer.byteLength(frame, 'utf8');
    if (!this.safeWrite(res, frame, frameBytes)) {
      this.clients.delete(res);
      return false;
    }
    return true;
  }

  /**
   * Broadcasts a GridEvent to all connected SSE clients.
   */
  broadcast(event: GridEvent): void {
    if (this.closed || this.clients.size === 0) {
      return;
    }
    const frame = formatEvent(event);
    const chunkBytes = Buffer.byteLength(frame, 'utf8');
    for (const res of Array.from(this.clients)) {
      if (!this.safeWrite(res, frame, chunkBytes)) {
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
    const chunkBytes = Buffer.byteLength(frame, 'utf8');
    for (const res of Array.from(this.clients)) {
      if (!this.safeWrite(res, frame, chunkBytes)) {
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

  private safeWrite(res: ServerResponse, chunk: string, chunkBytes: number): boolean {
    if (res.writableEnded || res.destroyed) {
      return false;
    }
    const buffered = typeof res.writableLength === 'number' ? res.writableLength : 0;
    if (buffered + chunkBytes > this.maxBufferedBytes) {
      try {
        res.destroy();
      } catch {
        // Ignore destroy errors.
      }
      return false;
    }
    try {
      res.write(chunk);
      const afterBuffered = typeof res.writableLength === 'number' ? res.writableLength : 0;
      if (afterBuffered > this.maxBufferedBytes) {
        try {
          res.destroy();
        } catch {
          // Ignore destroy errors.
        }
        return false;
      }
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
