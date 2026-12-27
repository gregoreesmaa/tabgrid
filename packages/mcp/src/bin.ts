#!/usr/bin/env node
import { realpathSync } from 'node:fs';
import path from 'node:path';
import { StringDecoder } from 'node:string_decoder';
import { fileURLToPath } from 'node:url';
import { TabGridHttpClient } from './client.js';
import { TabGridMcpServer } from './server.js';

export interface StdioTransportOptions {
  input?: NodeJS.ReadableStream;
  output?: NodeJS.WritableStream;
  stderr?: NodeJS.WritableStream;
}

/**
 * Runs newline-delimited JSON-RPC 2.0 MCP transport over stdio streams.
 * Never writes diagnostics to stdout; stdout is reserved strictly for JSON-RPC frames.
 */
export function attachStdioTransport(
  server: TabGridMcpServer,
  options: StdioTransportOptions = {}
): Promise<void> {
  const input = options.input ?? process.stdin;
  const output = options.output ?? process.stdout;
  const stderr = options.stderr ?? process.stderr;

  return new Promise<void>((resolve) => {
    const decoder = new StringDecoder('utf8');
    let buffer = '';
    let chain: Promise<void> = Promise.resolve();
    let closed = false;

    const enqueueLine = (rawLine: string): void => {
      const line = rawLine.trim();
      if (line.length === 0) {
        return;
      }
      chain = chain
        .then(async () => {
          const response = await server.handleLine(line);
          if (response !== null) {
            output.write(`${JSON.stringify(response)}\n`);
          }
        })
        .catch((err: unknown) => {
          const msg = err instanceof Error ? err.stack ?? err.message : String(err);
          stderr.write(`[tabgrid-mcp] unhandled transport error: ${msg}\n`);
        });
    };

    const drainLines = (): void => {
      let newlineIdx = buffer.indexOf('\n');
      while (newlineIdx !== -1) {
        const line = buffer.slice(0, newlineIdx);
        buffer = buffer.slice(newlineIdx + 1);
        enqueueLine(line);
        newlineIdx = buffer.indexOf('\n');
      }
    };

    const onData = (chunk: string | Buffer): void => {
      buffer += typeof chunk === 'string' ? chunk : decoder.write(chunk);
      drainLines();
    };

    const finish = (): void => {
      if (closed) {
        return;
      }
      closed = true;
      buffer += decoder.end();
      drainLines();
      if (buffer.trim().length > 0) {
        const remaining = buffer;
        buffer = '';
        enqueueLine(remaining);
      }
      void chain.finally(() => {
        resolve();
      });
    };

    const onError = (err: unknown): void => {
      const msg = err instanceof Error ? err.message : String(err);
      stderr.write(`[tabgrid-mcp] stdin error: ${msg}\n`);
      finish();
    };

    input.on('data', onData);
    input.on('end', finish);
    input.on('close', finish);
    input.on('error', onError);
    if ('resume' in input && typeof input.resume === 'function') {
      input.resume();
    }
  });
}

function isMainModule(): boolean {
  if (typeof process.argv[1] !== 'string') {
    return false;
  }
  try {
    return (
      realpathSync(path.resolve(process.argv[1])) ===
      realpathSync(fileURLToPath(import.meta.url))
    );
  } catch {
    return (
      path.resolve(process.argv[1]) ===
      path.resolve(fileURLToPath(import.meta.url))
    );
  }
}

if (isMainModule()) {
  const client = new TabGridHttpClient();
  const server = new TabGridMcpServer({ client });
  process.stderr.write(
    `[tabgrid-mcp] stdio server ready (coordinator=${client.baseUrl})\n`
  );
  attachStdioTransport(server).catch((err: unknown) => {
    const msg = err instanceof Error ? err.stack ?? err.message : String(err);
    process.stderr.write(`[tabgrid-mcp] fatal: ${msg}\n`);
    process.exitCode = 1;
  });
}
