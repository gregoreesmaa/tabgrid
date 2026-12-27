import { PassThrough } from 'node:stream';
import { describe, expect, it } from 'vitest';
import {
  JSON_RPC_ERROR,
  MCP_PROTOCOL_VERSION,
  MCP_TOOLS,
  TabGridHttpClient,
  TabGridHttpError,
  TabGridMcpServer,
  attachStdioTransport,
  type JsonRpcResponse
} from '../src/index.js';

interface RecordedRequest {
  url: string;
  method: string;
  headers: Record<string, string>;
  body?: unknown;
}

function createMockFetch(
  handler: (
    req: RecordedRequest
  ) => { status?: number; body?: unknown; rawBody?: string; contentType?: string }
): {
  fetchFn: typeof fetch;
  requests: RecordedRequest[];
} {
  const requests: RecordedRequest[] = [];
  const fetchFn: typeof fetch = async (input, init) => {
    const url = typeof input === 'string' ? input : input.toString();
    const method = (init?.method ?? 'GET').toUpperCase();
    const headers: Record<string, string> = {};
    if (init?.headers) {
      new Headers(init.headers).forEach((value, key) => {
        headers[key.toLowerCase()] = value;
      });
    }
    let body: unknown = undefined;
    if (typeof init?.body === 'string' && init.body.length > 0) {
      try {
        body = JSON.parse(init.body);
      } catch {
        body = init.body;
      }
    }
    requests.push({ url, method, headers, body });

    const resSpec = handler({ url, method, headers, body });
    const status = resSpec.status ?? 200;
    const text =
      resSpec.rawBody !== undefined
        ? resSpec.rawBody
        : resSpec.body === undefined
          ? ''
          : JSON.stringify(resSpec.body);
    return new Response(text, {
      status,
      headers: { 'Content-Type': resSpec.contentType ?? 'application/json' }
    });
  };
  return { fetchFn, requests };
}

function parseToolText(res: JsonRpcResponse | null): Record<string, unknown> {
  expect(res).not.toBeNull();
  expect(res?.error).toBeUndefined();
  const result = res?.result as {
    content: Array<{ type: string; text: string }>;
    isError?: boolean;
  };
  expect(Array.isArray(result.content)).toBe(true);
  expect(result.content[0]?.type).toBe('text');
  return JSON.parse(result.content[0]!.text) as Record<string, unknown>;
}

describe('@tabgrid/mcp', () => {
  it('handles initialize, notifications/initialized, ping, and tools/list', async () => {
    const { fetchFn } = createMockFetch(() => ({ body: {} }));
    const client = new TabGridHttpClient({ fetchFn });
    const server = new TabGridMcpServer({ client });

    const initRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 1,
      method: 'initialize',
      params: {
        protocolVersion: '2024-11-05',
        clientInfo: { name: 'test-client', version: '1.0.0' }
      }
    });
    expect(initRes).toEqual({
      jsonrpc: '2.0',
      id: 1,
      result: {
        protocolVersion: MCP_PROTOCOL_VERSION,
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: 'tabgrid-mcp', version: '0.1.0' }
      }
    });

    const notifRes = await server.handleMessage({
      jsonrpc: '2.0',
      method: 'notifications/initialized'
    });
    expect(notifRes).toBeNull();

    const pingRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 'ping-1',
      method: 'ping'
    });
    expect(pingRes).toEqual({ jsonrpc: '2.0', id: 'ping-1', result: {} });

    const listRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/list'
    });
    const listResult = listRes?.result as { tools: typeof MCP_TOOLS };
    expect(listResult.tools).toHaveLength(9);
    expect(listResult.tools.map((t) => t.name)).toEqual([
      'tabgrid_fleet_status',
      'tabgrid_submit_job',
      'tabgrid_job_status',
      'tabgrid_job_results',
      'tabgrid_worker_telemetry',
      'tabgrid_cancel_task',
      'tabgrid_drain_worker',
      'tabgrid_reload_workers',
      'tabgrid_plan_job'
    ]);
  });

  it('forwards auth bearer token and Cloudflare Access headers from options and env', async () => {
    const { fetchFn, requests } = createMockFetch(() => ({
      body: { workers: [] }
    }));

    const clientFromEnv = new TabGridHttpClient({
      fetchFn,
      env: {
        TABGRID_URL: 'https://grid.example.com/',
        TABGRID_TOKEN: 'secret-bearer',
        TABGRID_CF_ACCESS_CLIENT_ID: 'cf-id-123',
        TABGRID_CF_ACCESS_CLIENT_SECRET: 'cf-sec-456'
      }
    });
    await clientFromEnv.listWorkers();

    expect(requests).toHaveLength(1);
    expect(requests[0]?.url).toBe('https://grid.example.com/api/workers');
    expect(requests[0]?.headers.authorization).toBe('Bearer secret-bearer');
    expect(requests[0]?.headers['cf-access-client-id']).toBe('cf-id-123');
    expect(requests[0]?.headers['cf-access-client-secret']).toBe('cf-sec-456');
  });

  it('executes all 8 MCP tools with expected REST calls and payloads', async () => {
    const { fetchFn, requests } = createMockFetch(({ url, method }) => {
      if (url.endsWith('/api/workers') && method === 'GET') {
        return {
          body: {
            workers: [
              {
                id: 'w-gpu',
                name: 'rtx-4080s',
                status: 'busy',
                activeTaskId: 't-1',
                completedTasks: 12,
                failedTasks: 0,
                capabilities: {
                  webgpu: true,
                  shaderF16: true,
                  cores: 16,
                  memoryGb: 64,
                  cpuGflops: 120,
                  gpuGflops: 52000,
                  tags: ['cuda']
                },
                telemetry: { activeLanes: 1, maxLanes: 2, tasksPerMin: 4.5 }
              },
              {
                id: 'w-drain',
                name: 'mac-mini',
                status: 'draining',
                completedTasks: 5,
                failedTasks: 1,
                capabilities: { cores: 8, memoryGb: 16, gpuGflops: 4500, tags: ['mlx'] },
                telemetry: { activeLanes: 0, maxLanes: 1, tasksPerMin: 1.0 }
              },
              {
                id: 'w-off',
                name: 'ipad',
                status: 'offline',
                completedTasks: 2,
                failedTasks: 0,
                capabilities: { cores: 8, memoryGb: 8, gpuGflops: 3000, tags: ['ios'] }
              }
            ]
          }
        };
      }
      if (url.endsWith('/api/jobs') && method === 'POST') {
        return {
          status: 201,
          body: {
            job: { id: 'job-1', name: 'smoke', status: 'pending' },
            tasks: [{ id: 'task-1', key: 'k-0', status: 'pending' }]
          }
        };
      }
      if (url.endsWith('/api/jobs/job-1') && method === 'GET') {
        return {
          body: {
            job: { id: 'job-1', status: 'running', completedTasks: 0, totalTasks: 1 },
            tasks: [{ id: 'task-1', status: 'leased', progress: 0.5 }]
          }
        };
      }
      if (url.endsWith('/api/jobs/job-1/results') && method === 'GET') {
        return {
          body: {
            jobId: 'job-1',
            status: 'completed',
            results: [
              {
                taskId: 'task-1',
                key: 'k-0',
                status: 'completed',
                executor: 'command',
                result: {
                  exitCode: 0,
                  stdoutTail: 'line1\nline2\nline3',
                  stderrTail: 'warn1\nwarn2'
                }
              }
            ]
          }
        };
      }
      if (url.includes('/api/workers/w-gpu/telemetry/live') && method === 'GET') {
        return {
          body: {
            workerId: 'w-gpu',
            sampledAt: 1700000000000,
            vitals: { activeLanes: 1, maxLanes: 2, cpuLoadPct: 42.5 }
          }
        };
      }
      if (url.endsWith('/api/tasks/task-1/cancel') && method === 'POST') {
        return {
          body: { ok: true, task: { id: 'task-1', status: 'cancelled' } }
        };
      }
      if (url.endsWith('/api/workers/w-gpu/drain') && method === 'POST') {
        return {
          body: { ok: true, worker: { id: 'w-gpu', status: 'draining' } }
        };
      }
      if (url.endsWith('/api/workers/reload') && method === 'POST') {
        return {
          body: { ok: true, buildVersion: 'abc123', whenIdle: true, mode: 'hard' }
        };
      }
      if (url.endsWith('/api/scheduler/plan') && method === 'POST') {
        return {
          body: {
            fifoMakespanMs: 1200,
            predictedMakespanMs: 400,
            speedupRatio: 3.0,
            scheduledTaskCount: 2,
            unschedulableTaskKeys: [],
            workerAssignments: [
              { taskKey: 't-0', workerId: 'w-gpu', startMs: 0, endMs: 400, durationMs: 400 }
            ],
            stragglerHolds: [],
            computeTimeMs: 1.5
          }
        };
      }
      return { status: 404, body: { error: `Unhandled ${method} ${url}` } };
    });

    const client = new TabGridHttpClient({
      baseUrl: 'http://127.0.0.1:8765',
      fetchFn
    });
    const server = new TabGridMcpServer({ client });

    // 1. tabgrid_fleet_status
    const fleetRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 10,
      method: 'tools/call',
      params: { name: 'tabgrid_fleet_status', arguments: {} }
    });
    const fleet = parseToolText(fleetRes);
    expect(fleet.totalWorkers).toBe(3);
    expect(fleet.returnedWorkers).toBe(3);
    expect(fleet.totalGpuGflops).toBe(56500);
    expect(fleet.totalGpuTflops).toBe(56.5);
    expect(fleet.activeLanes).toBe(1);
    expect(fleet.maxLanes).toBe(3);
    expect((fleet.countsByStatus as Record<string, number>).draining).toBe(1);

    // 2. tabgrid_submit_job
    const submitRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 11,
      method: 'tools/call',
      params: {
        name: 'tabgrid_submit_job',
        arguments: {
          name: 'smoke',
          tasks: [{ executor: 'builtin-demo', payload: { ms: 10 } }]
        }
      }
    });
    const submitted = parseToolText(submitRes);
    expect((submitted.job as { id: string }).id).toBe('job-1');

    // 3. tabgrid_job_status
    const statusRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 12,
      method: 'tools/call',
      params: { name: 'tabgrid_job_status', arguments: { jobId: 'job-1' } }
    });
    const jobStatus = parseToolText(statusRes);
    expect((jobStatus.job as { status: string }).status).toBe('running');

    // 4. tabgrid_job_results with tailLines slicing
    const resultsRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 13,
      method: 'tools/call',
      params: {
        name: 'tabgrid_job_results',
        arguments: { jobId: 'job-1', tailLines: 2 }
      }
    });
    const results = parseToolText(resultsRes);
    const tails = results.tails as Array<{ stdoutTail: string; stderrTail: string }>;
    expect(tails[0]?.stdoutTail).toBe('line2\nline3');
    expect(tails[0]?.stderrTail).toBe('warn1\nwarn2');

    // 5. tabgrid_worker_telemetry
    const telRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 14,
      method: 'tools/call',
      params: {
        name: 'tabgrid_worker_telemetry',
        arguments: { workerId: 'w-gpu', taskId: 'task-1', timeoutMs: 2500 }
      }
    });
    const telemetry = parseToolText(telRes);
    expect(telemetry.workerId).toBe('w-gpu');
    expect(requests.some((r) => r.url.includes('/api/workers/w-gpu/telemetry/live?taskId=task-1&timeoutMs=2500'))).toBe(true);

    // 6. tabgrid_cancel_task
    const cancelRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 15,
      method: 'tools/call',
      params: { name: 'tabgrid_cancel_task', arguments: { taskId: 'task-1' } }
    });
    expect(parseToolText(cancelRes).ok).toBe(true);

    // 7. tabgrid_drain_worker
    const drainRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 16,
      method: 'tools/call',
      params: {
        name: 'tabgrid_drain_worker',
        arguments: { workerId: 'w-gpu', whenIdle: true, reason: 'maintenance' }
      }
    });
    expect(parseToolText(drainRes).ok).toBe(true);
    const drainReq = requests.find((r) => r.url.endsWith('/api/workers/w-gpu/drain'));
    expect(drainReq?.body).toEqual({ whenIdle: true, reason: 'maintenance' });

    // 8. tabgrid_reload_workers
    const reloadRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 17,
      method: 'tools/call',
      params: {
        name: 'tabgrid_reload_workers',
        arguments: { workerId: 'w-gpu', whenIdle: true, hard: true, reason: 'update' }
      }
    });
    expect(parseToolText(reloadRes).ok).toBe(true);
    const reloadReq = requests.find((r) => r.url.endsWith('/api/workers/reload'));
    expect(reloadReq?.body).toEqual({
      workerId: 'w-gpu',
      whenIdle: true,
      mode: 'hard',
      reason: 'update'
    });

    // 9. tabgrid_plan_job
    const planRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 18,
      method: 'tools/call',
      params: {
        name: 'tabgrid_plan_job',
        arguments: {
          profile: 'gpu-infer',
          tasks: [{ key: 't-0', executor: 'onnx-runtime', payload: {} }]
        }
      }
    });
    const planPayload = parseToolText(planRes);
    expect(planPayload.predictedMakespanMs).toBe(400);
    expect(planPayload.fifoMakespanMs).toBe(1200);
    expect(planPayload.speedupRatio).toBe(3.0);
    expect(planPayload.unschedulableTaskKeys).toEqual([]);
    const planReq = requests.find((r) => r.url.endsWith('/api/scheduler/plan'));
    expect(planReq?.body).toEqual({
      job: {
        name: 'dry-run-plan',
        defaultScheduling: { profile: 'gpu-infer' },
        tasks: [{ key: 't-0', executor: 'onnx-runtime', payload: {} }]
      }
    });
  });

  it('handles unknown tools, HTTP 4xx/5xx errors, and malformed JSON-RPC', async () => {
    const { fetchFn } = createMockFetch(({ url }) => {
      if (url.includes('missing-job')) {
        return { status: 404, body: { error: 'Job "missing-job" not found' } };
      }
      return { status: 500, body: { error: 'Database unavailable' } };
    });

    const client = new TabGridHttpClient({ fetchFn });
    const server = new TabGridMcpServer({ client });

    // Malformed JSON line -> -32700 Parse error
    const parseErr = await server.handleLine('{not valid json');
    expect(parseErr).toEqual({
      jsonrpc: '2.0',
      id: null,
      error: {
        code: JSON_RPC_ERROR.PARSE_ERROR,
        message: 'Parse error: invalid JSON'
      }
    });

    // Invalid JSON-RPC envelope -> -32600 Invalid Request
    const invalidReq = await server.handleMessage({ id: 9, method: 'ping' });
    expect(invalidReq?.error?.code).toBe(JSON_RPC_ERROR.INVALID_REQUEST);

    // Unknown RPC method -> -32601 Method not found
    const unknownMethod = await server.handleMessage({
      jsonrpc: '2.0',
      id: 10,
      method: 'resources/list'
    });
    expect(unknownMethod?.error?.code).toBe(JSON_RPC_ERROR.METHOD_NOT_FOUND);

    // Unknown tool -> -32602 Invalid params
    const unknownTool = await server.handleMessage({
      jsonrpc: '2.0',
      id: 11,
      method: 'tools/call',
      params: { name: 'tabgrid_nonexistent', arguments: {} }
    });
    expect(unknownTool?.error?.code).toBe(JSON_RPC_ERROR.INVALID_PARAMS);

    // HTTP 404 -> MCP tool result with isError: true
    const notFoundRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 12,
      method: 'tools/call',
      params: { name: 'tabgrid_job_status', arguments: { jobId: 'missing-job' } }
    });
    const notFoundResult = notFoundRes?.result as {
      isError: boolean;
      content: Array<{ text: string }>;
    };
    expect(notFoundResult.isError).toBe(true);
    const errPayload404 = JSON.parse(notFoundResult.content[0]!.text) as {
      status: number;
      error: string;
    };
    expect(errPayload404.status).toBe(404);
    expect(errPayload404.error).toContain('Job "missing-job" not found');

    // HTTP 500 -> MCP tool result with isError: true
    const serverErrRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 13,
      method: 'tools/call',
      params: { name: 'tabgrid_fleet_status', arguments: {} }
    });
    const serverErrResult = serverErrRes?.result as {
      isError: boolean;
      content: Array<{ text: string }>;
    };
    expect(serverErrResult.isError).toBe(true);
    const errPayload500 = JSON.parse(serverErrResult.content[0]!.text) as {
      status: number;
      error: string;
    };
    expect(errPayload500.status).toBe(500);
    expect(errPayload500.error).toContain('Database unavailable');
  });

  it('frames newline-delimited JSON-RPC messages over stdio streams without stdout noise', async () => {
    const { fetchFn } = createMockFetch(() => ({ body: { workers: [] } }));
    const server = new TabGridMcpServer({
      client: new TabGridHttpClient({ fetchFn })
    });

    const input = new PassThrough();
    const output = new PassThrough();
    const stderr = new PassThrough();

    const stdoutChunks: string[] = [];
    const stderrChunks: string[] = [];
    output.on('data', (c) => stdoutChunks.push(c.toString('utf8')));
    stderr.on('data', (c) => stderrChunks.push(c.toString('utf8')));

    const done = attachStdioTransport(server, { input, output, stderr });

    // Send chunked frames across writes, including CRLF and a notification.
    input.write('{"jsonrpc":"2.0","id":1,"method":"init');
    input.write('ialize","params":{}}\r\n');
    input.write('{"jsonrpc":"2.0","method":"notifications/initialized"}\n');
    input.write('{"jsonrpc":"2.0","id":2,"method":"ping"}\n');
    input.end();

    await done;

    expect(stderrChunks.join('')).toBe('');
    const lines = stdoutChunks
      .join('')
      .trim()
      .split('\n')
      .map((line) => JSON.parse(line) as JsonRpcResponse);
    expect(lines).toHaveLength(2);
    expect(lines[0]?.id).toBe(1);
    expect((lines[0]?.result as { protocolVersion: string }).protocolVersion).toBe(
      MCP_PROTOCOL_VERSION
    );
    expect(lines[1]).toEqual({ jsonrpc: '2.0', id: 2, result: {} });
  });

  it('supports dependsOn in tabgrid_submit_job schema and execution', async () => {
    const submitTool = MCP_TOOLS.find((t) => t.name === 'tabgrid_submit_job');
    const props = submitTool?.inputSchema.properties as Record<string, unknown>;
    expect(props.dependsOn).toBeDefined();

    const { fetchFn, requests } = createMockFetch(() => ({
      status: 201,
      body: { job: { id: 'job-2', status: 'pending' }, tasks: [] }
    }));
    const server = new TabGridMcpServer({
      client: new TabGridHttpClient({ fetchFn })
    });

    const okRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 20,
      method: 'tools/call',
      params: {
        name: 'tabgrid_submit_job',
        arguments: {
          name: 'downstream',
          dependsOn: ['  job-0  ', 'job-1', 'job-0'],
          tasks: [{ executor: 'builtin-demo', payload: {} }]
        }
      }
    });
    expect(parseToolText(okRes).job).toEqual({ id: 'job-2', status: 'pending' });
    expect(requests[0]?.body).toEqual({
      name: 'downstream',
      dependsOn: ['job-0', 'job-1'],
      tasks: [{ executor: 'builtin-demo', payload: {} }]
    });

    const badDependsRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 21,
      method: 'tools/call',
      params: {
        name: 'tabgrid_submit_job',
        arguments: {
          name: 'bad-deps',
          dependsOn: ['job-0', '   '],
          tasks: [{ executor: 'builtin-demo', payload: {} }]
        }
      }
    });
    expect(badDependsRes?.error?.code).toBe(JSON_RPC_ERROR.INVALID_PARAMS);
  });

  it('rejects unknown argument keys across all 9 tools and invalid status enum in tabgrid_fleet_status', async () => {
    const { fetchFn } = createMockFetch(() => ({ body: { workers: [] } }));
    const server = new TabGridMcpServer({
      client: new TabGridHttpClient({ fetchFn })
    });

    const toolArgsWithUnknown: Array<{ name: string; args: Record<string, unknown> }> = [
      { name: 'tabgrid_fleet_status', args: { extraKey: true } },
      {
        name: 'tabgrid_submit_job',
        args: { name: 'j', tasks: [{ executor: 'builtin-demo', payload: {} }], bogus: 1 }
      },
      { name: 'tabgrid_job_status', args: { jobId: 'j1', extra: 'no' } },
      { name: 'tabgrid_job_results', args: { jobId: 'j1', nope: 2 } },
      { name: 'tabgrid_worker_telemetry', args: { workerId: 'w1', unknownFlag: true } },
      { name: 'tabgrid_cancel_task', args: { taskId: 't1', force: true } },
      { name: 'tabgrid_drain_worker', args: { workerId: 'w1', extra: 'x' } },
      { name: 'tabgrid_reload_workers', args: { unknownOpt: 123 } },
      {
        name: 'tabgrid_plan_job',
        args: { tasks: [{ executor: 'builtin-demo', payload: {} }], bogusPlan: true }
      }
    ];

    for (const entry of toolArgsWithUnknown) {
      const res = await server.handleMessage({
        jsonrpc: '2.0',
        id: `unknown-${entry.name}`,
        method: 'tools/call',
        params: { name: entry.name, arguments: entry.args }
      });
      expect(res?.error?.code).toBe(JSON_RPC_ERROR.INVALID_PARAMS);
      expect(res?.error?.message).toContain('Unknown argument');
    }

    for (const badStatus of ['idle', '', '   ', 42]) {
      const res = await server.handleMessage({
        jsonrpc: '2.0',
        id: `bad-status-${String(badStatus)}`,
        method: 'tools/call',
        params: {
          name: 'tabgrid_fleet_status',
          arguments: { status: badStatus }
        }
      });
      expect(res?.error?.code).toBe(JSON_RPC_ERROR.INVALID_PARAMS);
    }

    for (const goodStatus of ['online', 'busy', 'draining', 'reconnecting', 'offline']) {
      const res = await server.handleMessage({
        jsonrpc: '2.0',
        id: `good-status-${goodStatus}`,
        method: 'tools/call',
        params: {
          name: 'tabgrid_fleet_status',
          arguments: { status: goodStatus }
        }
      });
      expect(res?.error).toBeUndefined();
    }
  });

  it('handles id: 0, rejects id: null, and returns -32600 for non-object or primitive params', async () => {
    const { fetchFn } = createMockFetch(() => ({ body: {} }));
    const server = new TabGridMcpServer({
      client: new TabGridHttpClient({ fetchFn })
    });

    const idZero = await server.handleMessage({
      jsonrpc: '2.0',
      id: 0,
      method: 'ping'
    });
    expect(idZero).toEqual({ jsonrpc: '2.0', id: 0, result: {} });

    const idNull = await server.handleMessage({
      jsonrpc: '2.0',
      id: null,
      method: 'ping'
    });
    expect(idNull?.id).toBeNull();
    expect(idNull?.error?.code).toBe(JSON_RPC_ERROR.INVALID_REQUEST);

    for (const badParams of ['str', 123, true, null, [1, 2]]) {
      const res = await server.handleMessage({
        jsonrpc: '2.0',
        id: 99,
        method: 'ping',
        params: badParams
      });
      expect(res?.id).toBe(99);
      expect(res?.error?.code).toBe(JSON_RPC_ERROR.INVALID_REQUEST);
    }

    const notifBadParams = await server.handleMessage({
      jsonrpc: '2.0',
      method: 'ping',
      params: 'bad'
    });
    expect(notifBadParams?.id).toBeNull();
    expect(notifBadParams?.error?.code).toBe(JSON_RPC_ERROR.INVALID_REQUEST);
  });

  it('throws TabGridHttpError when a 200 OK non-empty response is non-JSON HTML', async () => {
    const html = '<!DOCTYPE html><html><title>Cloudflare Access</title></html>';
    const { fetchFn } = createMockFetch(({ url }) => {
      if (url.endsWith('/api/empty')) {
        return { status: 200, rawBody: '' };
      }
      return {
        status: 200,
        rawBody: html,
        contentType: 'text/html; charset=utf-8'
      };
    });

    const client = new TabGridHttpClient({
      baseUrl: 'https://grid.example.com',
      fetchFn
    });

    await expect(client.request('GET', '/api/empty')).resolves.toBeUndefined();
    await expect(client.listWorkers()).rejects.toThrow(TabGridHttpError);

    const server = new TabGridMcpServer({ client });
    const toolRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 30,
      method: 'tools/call',
      params: { name: 'tabgrid_fleet_status', arguments: {} }
    });
    const result = toolRes?.result as {
      isError: boolean;
      content: Array<{ text: string }>;
    };
    expect(result.isError).toBe(true);
    const payload = JSON.parse(result.content[0]!.text) as {
      status: number;
      error: string;
      details: string;
    };
    expect(payload.status).toBe(200);
    expect(payload.error).toContain('non-JSON body');
    expect(payload.details).toBe(html);
  });

  it('URL-encodes path ids containing /, ?, and # across client methods', async () => {
    const { fetchFn, requests } = createMockFetch(() => ({
      body: { ok: true, results: [] }
    }));
    const client = new TabGridHttpClient({
      baseUrl: 'http://127.0.0.1:8765',
      fetchFn
    });

    const specialId = 'id/with?special#chars';
    const encoded = encodeURIComponent(specialId);

    await client.getJobStatus(specialId);
    await client.getJobResults(specialId);
    await client.getWorkerLiveTelemetry(specialId);
    await client.getWorkerTelemetry(specialId);
    await client.cancelTask(specialId);
    await client.drainWorker(specialId);

    expect(requests.map((r) => r.url)).toEqual([
      `http://127.0.0.1:8765/api/jobs/${encoded}`,
      `http://127.0.0.1:8765/api/jobs/${encoded}/results`,
      `http://127.0.0.1:8765/api/workers/${encoded}/telemetry/live`,
      `http://127.0.0.1:8765/api/workers/${encoded}/telemetry`,
      `http://127.0.0.1:8765/api/tasks/${encoded}/cancel`,
      `http://127.0.0.1:8765/api/workers/${encoded}/drain`
    ]);
  });

  it('decodes split multi-byte UTF-8 chunks and flushes trailing frame on end in stdio transport', async () => {
    const { fetchFn, requests } = createMockFetch(() => ({
      status: 201,
      body: { job: { id: 'job-utf8' }, tasks: [] }
    }));
    const server = new TabGridMcpServer({
      client: new TabGridHttpClient({ fetchFn })
    });

    const input = new PassThrough();
    const output = new PassThrough();
    const stderr = new PassThrough();

    const stdoutChunks: Buffer[] = [];
    const stderrChunks: string[] = [];
    output.on('data', (c: Buffer | string) => {
      stdoutChunks.push(typeof c === 'string' ? Buffer.from(c, 'utf8') : c);
    });
    stderr.on('data', (c: Buffer | string) => {
      stderrChunks.push(typeof c === 'string' ? c : c.toString('utf8'));
    });

    const done = attachStdioTransport(server, { input, output, stderr });

    const frame1 = Buffer.from(
      `${JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/call',
        params: {
          name: 'tabgrid_submit_job',
          arguments: {
            name: 'UTF8 🚀 € 日本語',
            tasks: [{ executor: 'builtin-demo', payload: {} }]
          }
        }
      })}\n`,
      'utf8'
    );
    // Split right in the middle of the 4-byte emoji UTF-8 sequence.
    const rocketStart = frame1.indexOf(Buffer.from('🚀', 'utf8'));
    expect(rocketStart).toBeGreaterThan(0);
    input.write(frame1.subarray(0, rocketStart + 2));
    input.write(frame1.subarray(rocketStart + 2));

    // Trailing frame with NO trailing newline, flushed on end().
    input.write(Buffer.from('{"jsonrpc":"2.0","id":2,"method":"ping"}', 'utf8'));
    input.end();

    await done;

    expect(stderrChunks.join('')).toBe('');
    expect(requests[0]?.body).toMatchObject({ name: 'UTF8 🚀 € 日本語' });

    const lines = Buffer.concat(stdoutChunks)
      .toString('utf8')
      .trim()
      .split('\n')
      .map((line) => JSON.parse(line) as JsonRpcResponse);
    expect(lines).toHaveLength(2);
    expect(lines[0]?.id).toBe(1);
    expect(lines[0]?.error).toBeUndefined();
    expect(lines[1]).toEqual({ jsonrpc: '2.0', id: 2, result: {} });
  });

  it('supports profile, defaultScheduling, and defaultVariants in tabgrid_submit_job', async () => {
    const submitTool = MCP_TOOLS.find((t) => t.name === 'tabgrid_submit_job');
    const props = submitTool?.inputSchema.properties as Record<string, unknown>;
    expect(props.profile).toBeDefined();
    expect(props.defaultScheduling).toBeDefined();
    expect(props.defaultVariants).toBeDefined();

    const { fetchFn, requests } = createMockFetch(() => ({
      status: 201,
      body: { job: { id: 'job-sched', status: 'pending' }, tasks: [] }
    }));
    const server = new TabGridMcpServer({
      client: new TabGridHttpClient({ fetchFn })
    });

    // Shorthand profile maps to defaultScheduling.profile and merges with defaultScheduling
    const res1 = await server.handleMessage({
      jsonrpc: '2.0',
      id: 40,
      method: 'tools/call',
      params: {
        name: 'tabgrid_submit_job',
        arguments: {
          name: 'auto-sched-job',
          profile: '  gpu-infer  ',
          defaultScheduling: { preferGpu: true, cacheAffinityWeight: 1.5 },
          defaultVariants: [
            { id: 'cuda-v1', executor: 'command', payload: { command: 'python' } },
            { id: 'webgpu-v1', executor: 'webgpu-compute', payload: { shader: 'wgsl' } }
          ],
          tasks: [{ key: 'shard-0' }]
        }
      }
    });
    expect(parseToolText(res1).job).toEqual({ id: 'job-sched', status: 'pending' });
    expect(requests[0]?.body).toEqual({
      name: 'auto-sched-job',
      defaultScheduling: {
        preferGpu: true,
        cacheAffinityWeight: 1.5,
        profile: 'gpu-infer'
      },
      defaultVariants: [
        { id: 'cuda-v1', executor: 'command', payload: { command: 'python' } },
        { id: 'webgpu-v1', executor: 'webgpu-compute', payload: { shader: 'wgsl' } }
      ],
      tasks: [{ key: 'shard-0' }]
    });

    // Invalid profile, defaultScheduling, and defaultVariants return -32602
    for (const badArgs of [
      { name: 'bad', profile: '   ', tasks: [{ key: 'a' }] },
      { name: 'bad', profile: 42, tasks: [{ key: 'a' }] },
      { name: 'bad', defaultScheduling: 'nope', tasks: [{ key: 'a' }] },
      { name: 'bad', defaultVariants: [], tasks: [{ key: 'a' }] },
      { name: 'bad', defaultVariants: ['not-an-object'], tasks: [{ key: 'a' }] }
    ]) {
      const badRes = await server.handleMessage({
        jsonrpc: '2.0',
        id: 41,
        method: 'tools/call',
        params: { name: 'tabgrid_submit_job', arguments: badArgs }
      });
      expect(badRes?.error?.code).toBe(JSON_RPC_ERROR.INVALID_PARAMS);
    }
  });

  it('supports tabgrid_plan_job via top-level spec, shorthand profile+tasks, and nested job object', async () => {
    const { fetchFn, requests } = createMockFetch(() => ({
      body: {
        fifoMakespanMs: 2400,
        predictedMakespanMs: 600,
        speedupRatio: 4.0,
        scheduledTaskCount: 3,
        unschedulableTaskKeys: ['shard-heavy'],
        workerAssignments: [
          { taskKey: 'shard-0', workerId: 'w-1', startMs: 0, endMs: 300, durationMs: 300 }
        ],
        stragglerHolds: [],
        computeTimeMs: 2.1
      }
    }));
    const client = new TabGridHttpClient({ fetchFn });
    const server = new TabGridMcpServer({ client });

    // Direct client.planJob
    const directPlan = await client.planJob({
      name: 'direct-plan',
      defaultScheduling: { profile: 'onnx-web' },
      tasks: [{ key: 'k0' }]
    });
    expect(directPlan.speedupRatio).toBe(4.0);
    expect(requests[0]?.url).toBe('http://127.0.0.1:8765/api/scheduler/plan');
    expect(requests[0]?.method).toBe('POST');
    expect(requests[0]?.body).toEqual({
      job: {
        name: 'direct-plan',
        defaultScheduling: { profile: 'onnx-web' },
        tasks: [{ key: 'k0' }]
      }
    });

    // Nested job object via MCP tool
    const nestedRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 50,
      method: 'tools/call',
      params: {
        name: 'tabgrid_plan_job',
        arguments: {
          job: {
            name: 'nested-plan',
            defaultScheduling: { profile: 'python-ml', preferNative: true },
            defaultVariants: [{ id: 'py', executor: 'command', payload: { command: 'python3' } }],
            tasks: [{ key: 'shard-0' }, { key: 'shard-heavy' }]
          }
        }
      }
    });
    const parsedNested = parseToolText(nestedRes);
    expect(parsedNested.predictedMakespanMs).toBe(600);
    expect(parsedNested.fifoMakespanMs).toBe(2400);
    expect(parsedNested.unschedulableTaskKeys).toEqual(['shard-heavy']);
    expect(requests[1]?.body).toEqual({
      job: {
        name: 'nested-plan',
        defaultScheduling: { profile: 'python-ml', preferNative: true },
        defaultVariants: [{ id: 'py', executor: 'command', payload: { command: 'python3' } }],
        tasks: [{ key: 'shard-0' }, { key: 'shard-heavy' }]
      }
    });

    // Rejects missing tasks / mixed job+tasks / unknown nested job fields
    for (const badArgs of [
      {},
      { job: { name: 'x', tasks: [{ key: 'k' }] }, tasks: [{ key: 'k' }] },
      { job: { name: 'x', tasks: [{ key: 'k' }], unknownField: true } },
      { job: 'not-an-object' }
    ]) {
      const badRes = await server.handleMessage({
        jsonrpc: '2.0',
        id: 51,
        method: 'tools/call',
        params: { name: 'tabgrid_plan_job', arguments: badArgs }
      });
      expect(badRes?.error?.code).toBe(JSON_RPC_ERROR.INVALID_PARAMS);
    }
  });

  it('enforces profile enum, rejects conflicting profiles, and validates defaultAssets items', async () => {
    const expectedProfiles = [
      'auto',
      'cpu-light',
      'cpu-heavy',
      'gpu-infer',
      'gpu-train',
      'onnx-web',
      'wasm-cpu',
      'python-ml'
    ];
    for (const toolName of ['tabgrid_submit_job', 'tabgrid_plan_job']) {
      const tool = MCP_TOOLS.find((t) => t.name === toolName);
      const profileSchema = (
        tool?.inputSchema.properties as Record<string, Record<string, unknown>>
      ).profile;
      expect(profileSchema?.enum).toEqual(expectedProfiles);
    }

    const { fetchFn, requests } = createMockFetch(() => ({
      status: 201,
      body: { job: { id: 'job-valid', status: 'pending' }, tasks: [] }
    }));
    const server = new TabGridMcpServer({
      client: new TabGridHttpClient({ fetchFn })
    });

    // Trims defaultScheduling.profile and tasks[i].scheduling.profile
    const okRes = await server.handleMessage({
      jsonrpc: '2.0',
      id: 60,
      method: 'tools/call',
      params: {
        name: 'tabgrid_submit_job',
        arguments: {
          name: 'trimmed-profiles',
          profile: '  onnx-web  ',
          defaultScheduling: { profile: 'onnx-web' },
          defaultAssets: [{ id: 'model', url: 'https://example.com/m.onnx' }],
          tasks: [{ key: 't-0', scheduling: { profile: '  cpu-heavy  ' } }]
        }
      }
    });
    expect(okRes?.error).toBeUndefined();
    expect(requests[0]?.body).toEqual({
      name: 'trimmed-profiles',
      defaultScheduling: { profile: 'onnx-web' },
      defaultAssets: [{ id: 'model', url: 'https://example.com/m.onnx' }],
      tasks: [{ key: 't-0', scheduling: { profile: 'cpu-heavy' } }]
    });

    // Invalid profile enum across profile, defaultScheduling.profile, and tasks[i].scheduling.profile -> -32602
    for (const badSubmit of [
      { name: 'j', profile: 'not-a-profile', tasks: [{ key: 't' }] },
      {
        name: 'j',
        defaultScheduling: { profile: 'not-a-profile' },
        tasks: [{ key: 't' }]
      },
      {
        name: 'j',
        tasks: [{ key: 't', scheduling: { profile: 'not-a-profile' } }]
      },
      {
        name: 'j',
        tasks: [{ key: 't', scheduling: 'not-an-object' }]
      },
      // Conflicting raw.profile vs defaultScheduling.profile -> -32602
      {
        name: 'j',
        profile: 'gpu-infer',
        defaultScheduling: { profile: 'cpu-light' },
        tasks: [{ key: 't' }]
      },
      // Non-object defaultAssets elements -> -32602
      {
        name: 'j',
        defaultAssets: ['https://example.com/a.bin'],
        tasks: [{ key: 't' }]
      },
      {
        name: 'j',
        defaultAssets: [null],
        tasks: [{ key: 't' }]
      },
      {
        name: 'j',
        defaultAssets: [123],
        tasks: [{ key: 't' }]
      }
    ]) {
      const res = await server.handleMessage({
        jsonrpc: '2.0',
        id: 61,
        method: 'tools/call',
        params: { name: 'tabgrid_submit_job', arguments: badSubmit }
      });
      expect(res?.error?.code).toBe(JSON_RPC_ERROR.INVALID_PARAMS);
    }

    // Conflicting args.job + args.profile in tabgrid_plan_job -> -32602
    for (const badPlan of [
      {
        profile: 'gpu-infer',
        job: { name: 'p', profile: 'cpu-light', tasks: [{ key: 't' }] }
      },
      {
        profile: 'gpu-infer',
        job: {
          name: 'p',
          defaultScheduling: { profile: 'wasm-cpu' },
          tasks: [{ key: 't' }]
        }
      },
      {
        profile: 'bad-profile',
        tasks: [{ key: 't' }]
      }
    ]) {
      const res = await server.handleMessage({
        jsonrpc: '2.0',
        id: 62,
        method: 'tools/call',
        params: { name: 'tabgrid_plan_job', arguments: badPlan }
      });
      expect(res?.error?.code).toBe(JSON_RPC_ERROR.INVALID_PARAMS);
    }
  });
});
