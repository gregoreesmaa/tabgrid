import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { createCoordinatorServer, type CoordinatorServer } from '../src/server.js';
import { GridStore } from '../src/store.js';

interface TestHarness {
  store: GridStore;
  server: CoordinatorServer;
  url: string;
  cleanup(): Promise<void>;
}

const activeHarnesses: TestHarness[] = [];

async function createHarness(opts: { trustProxy?: boolean } = {}): Promise<TestHarness> {
  const store = new GridStore(':memory:');
  const server = createCoordinatorServer({
    store,
    reaperIntervalMs: 0,
    sseKeepaliveMs: 0,
    trustProxy: opts.trustProxy ?? false
  });
  const url = await server.start(0, '127.0.0.1');
  const harness: TestHarness = {
    store,
    server,
    url,
    async cleanup() {
      await server.stop();
      store.close();
    }
  };
  activeHarnesses.push(harness);
  return harness;
}

function findPosixSh(): string | null {
  if (process.platform === 'win32') {
    const gitSh = 'C:\\Program Files\\Git\\bin\\sh.exe';
    if (existsSync(gitSh)) {
      return gitSh;
    }
    return null;
  }
  return 'sh';
}

function runAsync(
  command: string,
  args: string[],
  opts: { env?: NodeJS.ProcessEnv; input?: string; timeoutMs?: number }
): Promise<{ status: number | null; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      env: opts.env,
      stdio: ['pipe', 'pipe', 'pipe']
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (chunk: Buffer) => {
      stdout += chunk.toString('utf8');
    });
    child.stderr.on('data', (chunk: Buffer) => {
      stderr += chunk.toString('utf8');
    });
    const timer = setTimeout(() => {
      child.kill('SIGKILL');
      reject(new Error(`Timed out waiting for ${command} (stdout=${stdout}, stderr=${stderr})`));
    }, opts.timeoutMs ?? 15_000);
    child.on('error', (err) => {
      clearTimeout(timer);
      reject(err);
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      resolve({ status: code, stdout, stderr });
    });
    if (opts.input !== undefined) {
      child.stdin.write(opts.input);
    }
    child.stdin.end();
  });
}

async function fetchWithHost(
  baseUrl: string,
  reqPath: string,
  headers: Record<string, string>
): Promise<{ status: number; body: string }> {
  const u = new URL(baseUrl);
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        hostname: u.hostname,
        port: Number(u.port),
        path: reqPath,
        headers
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (chunk) => chunks.push(Buffer.from(chunk)));
        res.on('end', () =>
          resolve({
            status: res.statusCode ?? 0,
            body: Buffer.concat(chunks).toString('utf8')
          })
        );
      }
    );
    req.on('error', reject);
    req.end();
  });
}

afterEach(async () => {
  while (activeHarnesses.length > 0) {
    const h = activeHarnesses.pop();
    if (h) {
      await h.cleanup();
    }
  }
});

describe('Join script self-update supervisor (/join.sh and /join.ps1)', () => {
  it('serves /join.sh with exit-75 self-update loop, cache-busted /join.mjs, CF Access headers, and valid POSIX sh syntax', async () => {
    const harness = await createHarness({ trustProxy: true });

    const publicShRes = await fetchWithHost(harness.url, '/join.sh', {
      Host: 'grid.example.com',
      'X-Forwarded-Proto': 'https'
    });
    expect(publicShRes.status).toBe(200);
    const publicSh = publicShRes.body;

    expect(publicSh).toMatch(/^#!\/usr\/bin\/env sh\n/);
    expect(publicSh).toContain('set -eu');
    expect(publicSh).toContain('while true; do');
    expect(publicSh).toContain('set +e');
    expect(publicSh).toContain('rc=$?');
    expect(publicSh).toContain('if [ "$rc" -eq 75 ]; then');
    expect(publicSh).toContain(
      '[tabgrid] Coordinator requested update/restart - fetching latest worker bundle...'
    );
    expect(publicSh).toContain('sleep 1');
    expect(publicSh).toContain('continue');
    expect(publicSh).toContain('exit "$rc"');
    expect(publicSh).toContain('?t=$(date +%s)');
    expect(publicSh).toContain('CF_ACCESS_CLIENT_ID');
    expect(publicSh).toContain('CF_ACCESS_CLIENT_SECRET');
    expect(publicSh).toContain('CF-Access-Client-Id: $CF_ACCESS_CLIENT_ID');
    expect(publicSh).toContain('CF-Access-Client-Secret: $CF_ACCESS_CLIENT_SECRET');
    expect(publicSh).toContain('TABGRID_AUTH_TOKEN');
    expect(publicSh).not.toContain('-kfsSL');
    expect(publicSh).not.toContain('--insecure');

    const localHttpsShRes = await fetchWithHost(harness.url, '/join.sh', {
      Host: '192.168.1.50:8443',
      'X-Forwarded-Proto': 'https'
    });
    expect(localHttpsShRes.status).toBe(200);
    const localSh = localHttpsShRes.body;
    expect(localSh).toContain('curl -kfsSL');
    expect(localSh).toContain('--insecure "$@"');
    expect(localSh).toContain('if [ "$rc" -eq 75 ]; then');
    expect(localSh).toContain('?t=$(date +%s)');

    const shBin = findPosixSh();
    if (shBin) {
      for (const script of [publicSh, localSh]) {
        const shCheck = spawnSync(shBin, ['-n'], {
          input: script,
          encoding: 'utf8'
        });
        expect(shCheck.error).toBeUndefined();
        expect(shCheck.stderr).toBe('');
        expect(shCheck.status).toBe(0);
      }
    }
  });

  it('serves /join.ps1 with exit-75 self-update loop, cache-busted /join.mjs, CF Access headers, Tls12, @authArgs @args, and valid PowerShell syntax', async () => {
    const harness = await createHarness({ trustProxy: true });

    const publicPsRes = await fetchWithHost(harness.url, '/join.ps1', {
      Host: 'grid.example.com',
      'X-Forwarded-Proto': 'https'
    });
    expect(publicPsRes.status).toBe(200);
    const publicPs1 = publicPsRes.body;

    expect(publicPs1).toContain('Tls12');
    expect(publicPs1).toContain('@authArgs @args');
    expect(publicPs1).toContain('while ($true)');
    expect(publicPs1).toContain('$rc = $LASTEXITCODE');
    expect(publicPs1).toContain('if ($rc -eq 0) { exit 0 }');
    expect(publicPs1).toContain('if ($rc -eq 75)');
    expect(publicPs1).toContain(
      '[tabgrid] Coordinator requested update/restart - fetching latest worker bundle...'
    );
    expect(publicPs1).toContain('Start-Sleep -Seconds 1');
    expect(publicPs1).toContain('continue');
    expect(publicPs1).toContain('Worker crashed (exit $rc) - auto-recovering');
    expect(publicPs1).toContain('?t=$cacheBust');
    expect(publicPs1).toContain('CF_ACCESS_CLIENT_ID');
    expect(publicPs1).toContain('CF_ACCESS_CLIENT_SECRET');
    expect(publicPs1).toContain('CF-Access-Client-Id');
    expect(publicPs1).toContain('CF-Access-Client-Secret');
    expect(publicPs1).toContain('Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpDir');
    expect(publicPs1).not.toContain('SkipCertificateCheck');
    expect(publicPs1).not.toContain('--insecure');

    const localPsRes = await fetchWithHost(harness.url, '/join.ps1', {
      Host: 'grid.home.arpa:8443',
      'X-Forwarded-Proto': 'https'
    });
    expect(localPsRes.status).toBe(200);
    const localPs1 = localPsRes.body;
    expect(localPs1).toContain('Tls12');
    expect(localPs1).toContain('@authArgs @args');
    expect(localPs1).toContain('while ($true)');
    expect(localPs1).toContain('$rc = $LASTEXITCODE');
    expect(localPs1).toContain('if ($rc -eq 0) { exit 0 }');
    expect(localPs1).toContain('if ($rc -eq 75)');
    expect(localPs1).toContain('?t=$cacheBust');
    expect(localPs1).toContain('CF_ACCESS_CLIENT_ID');
    expect(localPs1).toContain('CF_ACCESS_CLIENT_SECRET');
    expect(localPs1).toContain('SkipCertificateCheck');

    if (process.platform === 'win32') {
      for (const script of [publicPs1, localPs1]) {
        const psParse = spawnSync(
          'powershell.exe',
          [
            '-NoProfile',
            '-NonInteractive',
            '-Command',
            '$errors = $null; $null = [System.Management.Automation.Language.Parser]::ParseInput($env:TABGRID_TEST_PS1, [ref]$null, [ref]$errors); if ($errors -and $errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }'
          ],
          {
            env: { ...process.env, TABGRID_TEST_PS1: script },
            encoding: 'utf8'
          }
        );
        expect(psParse.error).toBeUndefined();
        expect(psParse.stderr).toBe('');
        expect(psParse.status).toBe(0);
      }
    }
  });

  it('re-downloads cache-busted /join.mjs on exit code 75 and passes CF Access + TabGrid env vars', async () => {
    const harness = await createHarness({ trustProxy: true });
    let requests: Array<{ url: string; cfId?: string; cfSecret?: string }> = [];

    const mockServer = http.createServer((req, res) => {
      if (req.url?.startsWith('/join.mjs')) {
        const attempt = requests.length + 1;
        requests.push({
          url: req.url,
          cfId: req.headers['cf-access-client-id'] as string | undefined,
          cfSecret: req.headers['cf-access-client-secret'] as string | undefined
        });
        const exitCode = attempt === 1 ? 75 : 0;
        const payload = [
          'const argv = process.argv.slice(2);',
          `process.stdout.write("ATTEMPT=" + ${attempt} + " ARGV=" + JSON.stringify(argv) + " TRUSTED=" + (process.env.TABGRID_ALLOW_TRUSTED_COMMANDS || "") + "\\n");`,
          `process.exit(${exitCode});`
        ].join('\n');
        res.writeHead(200, { 'Content-Type': 'text/javascript; charset=utf-8' });
        res.end(payload);
        return;
      }
      res.writeHead(404);
      res.end();
    });

    await new Promise<void>((resolve) => {
      mockServer.listen(0, '127.0.0.1', () => resolve());
    });
    const addr = mockServer.address();
    if (!addr || typeof addr === 'string') {
      mockServer.close();
      throw new Error('Expected numeric mock port');
    }

    const tmpScriptDir = mkdtempSync(path.join(os.tmpdir(), 'tabgrid-ps1-test-'));
    try {
      const mockHost = `127.0.0.1:${addr.port}`;
      const sharedEnv: NodeJS.ProcessEnv = {
        ...process.env,
        CF_ACCESS_CLIENT_ID: 'cf-id-test',
        CF_ACCESS_CLIENT_SECRET: 'cf-secret-test',
        TABGRID_AUTH_TOKEN: 'tok-test',
        TABGRID_ALLOW_TRUSTED_COMMANDS: '1'
      };

      if (process.platform === 'win32') {
        const psRes = await fetchWithHost(harness.url, '/join.ps1', {
          Host: mockHost
        });
        expect(psRes.status).toBe(200);

        const psFile = path.join(tmpScriptDir, 'join.ps1');
        writeFileSync(psFile, psRes.body, 'utf8');
        const run = await runAsync(
          'powershell.exe',
          ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', psFile, '--name', 'ci-ps'],
          { env: sharedEnv }
        );

        expect(run.stderr).toBe('');
        expect(run.status).toBe(0);
        expect(run.stdout).toContain(
          '[tabgrid] Coordinator requested update/restart - fetching latest worker bundle...'
        );
        expect(run.stdout).toContain('ATTEMPT=1');
        expect(run.stdout).toContain('ATTEMPT=2');
        expect(run.stdout).toContain('--auth-token');
        expect(run.stdout).toContain('tok-test');
        expect(run.stdout).toContain('--name');
        expect(run.stdout).toContain('ci-ps');
        expect(run.stdout).toContain('TRUSTED=1');
        expect(requests.length).toBe(2);
        expect(requests[0]!.url).toBe('/join.mjs');
        expect(requests[0]!.cfId).toBe('cf-id-test');
        expect(requests[0]!.cfSecret).toBe('cf-secret-test');
        expect(requests[1]!.url).toMatch(/^\/join\.mjs\?t=\d+$/);
        expect(requests[1]!.cfId).toBe('cf-id-test');
        expect(requests[1]!.cfSecret).toBe('cf-secret-test');
      }

      const shBin = findPosixSh();
      if (shBin) {
        requests = [];
        const shRes = await fetchWithHost(harness.url, '/join.sh', {
          Host: mockHost
        });
        expect(shRes.status).toBe(200);

        const shEnv =
          process.platform === 'win32'
            ? {
                ...sharedEnv,
                PATH: `C:\\Program Files\\Git\\usr\\bin;${sharedEnv.PATH ?? ''}`
              }
            : sharedEnv;

        const run = await runAsync(shBin, ['-s', '--', '--name', 'ci-sh'], {
          input: shRes.body,
          env: shEnv
        });
        expect(run.status).toBe(0);
        expect(run.stderr).toContain(
          '[tabgrid] Coordinator requested update/restart - fetching latest worker bundle...'
        );
        expect(run.stdout).toContain('ATTEMPT=1');
        expect(run.stdout).toContain('ATTEMPT=2');
        expect(run.stdout).toContain('--auth-token');
        expect(run.stdout).toContain('tok-test');
        expect(run.stdout).toContain('--name');
        expect(run.stdout).toContain('ci-sh');
        expect(run.stdout).toContain('TRUSTED=1');
        expect(requests.length).toBe(2);
        expect(requests[0]!.url).toBe('/join.mjs');
        expect(requests[0]!.cfId).toBe('cf-id-test');
        expect(requests[0]!.cfSecret).toBe('cf-secret-test');
        expect(requests[1]!.url).toMatch(/^\/join\.mjs\?t=\d+$/);
        expect(requests[1]!.cfId).toBe('cf-id-test');
        expect(requests[1]!.cfSecret).toBe('cf-secret-test');
      }
    } finally {
      rmSync(tmpScriptDir, { recursive: true, force: true });
      await new Promise<void>((resolve) => mockServer.close(() => resolve()));
    }
  });
});
