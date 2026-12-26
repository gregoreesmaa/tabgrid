# Security Policy

## Supported Versions

Security fixes are provided for the current minor release line:

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |
| `< 0.1.0` | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report them privately using one of the following channels:

1. **GitHub Security Advisories (preferred):** [Open a private security advisory](https://github.com/gregoreesmaa/tabgrid/security/advisories/new).
2. **Direct maintainer email:** `gregoreesmaa1@gmail.com` with `[TabGrid Security]` in the subject line.

Please include:
- A clear description of the vulnerability and its potential impact.
- Minimal reproduction steps or proof-of-concept.
- Affected component(s) and version (`tabgrid --version` / commit SHA).

We aim to acknowledge reports within 72 hours and coordinate a fix and disclosure timeline with you.

## Trust Model & Security Boundaries

TabGrid is designed as a lightweight, self-hosted distributed compute grid. Understand its security boundaries before deploying it:

### 1. Trusted LAN / VPN Default
- By default, the coordinator binds without authentication and assumes a **trusted private LAN or VPN** (such as home Wi-Fi, an office VLAN, WireGuard, or Tailscale).
- **Do not** expose an unauthenticated TabGrid coordinator directly to the public internet.

### 2. Optional Shared-Secret Authentication (`--auth-token`)
- Pass `--auth-token <secret>` (or set `TABGRID_AUTH_TOKEN`) to require `Authorization: Bearer <secret>` on protected coordinator API and worker endpoints.
- Generate high-entropy tokens (e.g., `openssl rand -hex 32`) and transmit them only over TLS.

### 3. Executor Code-Execution Privileges (`js-module`, `wasm-kernel`, `webgpu-compute`)
- **`js-module` in browser tabs:** Dynamically imported ES modules execute with full **page-origin privileges** inside the volunteer browser tab (including access to origin storage, OPFS cache, WebGPU, and network requests permitted by the browser).
- **`js-module` on Node.js CLI workers (`tabgrid join`):** Dynamically imported ES modules execute directly inside the Node.js process with **full host OS user privileges** (filesystem, environment variables, child processes, and network).
- Treat every enqueued job payload, module URL, and static asset as **trusted executable code**. Only allow trusted users and automation pipelines to enqueue jobs or upload assets.

### 4. Transport Security, Reverse Proxy & TLS Guidance
- Remote browser tabs require a **secure context (HTTPS)** to unlock WebGPU, OPFS, Screen Wake Lock, WebNN, and `crypto.subtle` SHA-256 asset verification.
- Use either:
  - Native dual HTTP + HTTPS via `--tls-cert <path> --tls-key <path> --https-port 8443`, or
  - A TLS-terminating reverse proxy (such as Caddy or Nginx) with SSE buffering disabled (`X-Accel-Buffering: no` / `proxy_buffering off` for `/api/events`) and network-level access controls (firewall rules, VPN, or mTLS).
- Keep the SQLite database (`--db`) and static assets directory (`--assets`) writable only by the coordinator service account.
