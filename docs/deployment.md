# Self-Hosting & Deployment Guide

This guide covers deploying TabGrid reliably on a home lab, office LAN, private VPN, or dedicated server using Docker Compose, native LAN HTTPS (`mkcert`), reverse proxies (Caddy, Nginx, Tailscale), Linux `systemd`, and Windows Task Scheduler.

> **Security Reminder:** TabGrid is designed for trusted private networks. If your coordinator is reachable beyond a strictly trusted LAN, always enable `--auth-token` (`TABGRID_AUTH_TOKEN`) and TLS. See [SECURITY.md](../SECURITY.md).

---

## 1. Docker Compose

The repository includes a multi-stage, non-root `node:24-alpine` [Dockerfile](../Dockerfile) and [docker-compose.yml](../docker-compose.yml) using a persistent `tabgrid_data` named volume for SQLite (`/data/tabgrid.db`) and static assets (`/data/assets`).

### Basic Coordinator

```bash
docker compose up -d
curl http://127.0.0.1:8765/api/health
```

### Coordinator + Optional Headless Worker

Start the bundled headless Node worker container alongside the coordinator using the `worker` profile:

```bash
docker compose --profile worker up -d
docker compose logs -f tabgrid-worker
```

### Enabling Auth & Native HTTPS in Docker Compose

Uncomment the TLS and token lines in `docker-compose.yml` (or override via a `docker-compose.override.yml`):

```yaml
services:
  tabgrid:
    ports:
      - "8765:8765"
      - "8443:8443"
    environment:
      TABGRID_AUTH_TOKEN: "${TABGRID_AUTH_TOKEN}"
      TABGRID_HTTPS_PORT: "8443"
      TABGRID_TLS_CERT: "/certs/cert.pem"
      TABGRID_TLS_KEY: "/certs/key.pem"
    volumes:
      - tabgrid_data:/data
      - ./certs:/certs:ro

  tabgrid-worker:
    environment:
      TABGRID_AUTH_TOKEN: "${TABGRID_AUTH_TOKEN}"
```

Inspect or back up the named volume:

```bash
docker volume inspect tabgrid_data
```

---

## 2. LAN HTTPS with `mkcert` (Unlocking Remote WebGPU & OPFS)

Remote browser tabs require a **secure context (`https://`)** to expose **WebGPU**, **OPFS**, **Screen Wake Lock**, **WebNN**, and **`crypto.subtle`** (SHA-256 asset verification). [`mkcert`](https://github.com/FiloSottile/mkcert) generates locally trusted certificates in seconds.

### Step 1: Install `mkcert` and Create a Local CA

```bash
# macOS (Homebrew)
brew install mkcert

# Windows (winget)
winget install FiloSottile.mkcert

# Linux (Debian/Ubuntu)
sudo apt install libnss3-tools mkcert
```

Initialize the local CA:

```bash
mkcert -install
```

### Step 2: Generate a Certificate for Your Coordinator Hostname & LAN IP

Replace `coordinator.local` and `192.0.2.10` with your host's actual mDNS name and LAN IP:

```bash
mkdir -p certs
mkcert -cert-file certs/cert.pem -key-file certs/key.pem \
  localhost 127.0.0.1 ::1 coordinator.local 192.0.2.10
```

### Step 3: Trust the Root CA on Other LAN Devices

Find the root CA file with `mkcert -CAROOT` (`rootCA.pem`):
- **macOS:** Double-click `rootCA.pem` -> Keychain Access -> Trust -> *Always Trust*.
- **iOS / iPadOS:** AirDrop or email `rootCA.pem` -> install profile in Settings -> *General -> About -> Certificate Trust Settings* -> enable full trust.
- **Windows:** Import `rootCA.pem` into *Trusted Root Certification Authorities* (`certutil -addstore -f ROOT rootCA.pem`).
- **Linux / Android:** Install into system/user certificate store (or Firefox NSS store).

### Step 4: Launch TabGrid with Dual HTTP + Native HTTPS

```bash
node packages/coordinator/dist/cli.js serve \
  --host 0.0.0.0 --port 8765 \
  --tls-cert ./certs/cert.pem --tls-key ./certs/key.pem --https-port 8443 \
  --assets ./assets --db ./tabgrid.db
```

---

## 3. Reverse Proxies & Private VPNs

When placing TabGrid behind a TLS-terminating reverse proxy:
1. Pass `--trust-proxy` (or `TABGRID_TRUST_PROXY=1`) to `tabgrid serve` so `/join.sh`, `/join.ps1`, and `/join.mjs` emit the external `https://` origin.
2. Disable response buffering on `/api/events` so SSE frames flush immediately.

### Caddy

`Caddyfile`:

```caddyfile
tabgrid.example.internal {
    tls internal

    @sse path /api/events
    reverse_proxy @sse 127.0.0.1:8765 {
        flush_interval -1
    }

    reverse_proxy 127.0.0.1:8765
}
```

### Nginx

```nginx
server {
    listen 443 ssl http2;
    server_name tabgrid.example.internal;

    ssl_certificate     /etc/nginx/certs/cert.pem;
    ssl_certificate_key /etc/nginx/certs/key.pem;

    # Allow larger job specs / task results (matches default 16 MiB limit)
    client_max_body_size 16m;

    # Server-Sent Events: disable buffering and extend idle timeout
    location = /api/events {
        proxy_pass http://127.0.0.1:8765;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header Connection "";
        proxy_buffering off;
        proxy_cache off;
        proxy_read_timeout 3600s;
        add_header X-Accel-Buffering no;
    }

    location / {
        proxy_pass http://127.0.0.1:8765;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
}
```

### Tailscale (`tailscale serve`)

If your fleet runs on a Tailscale tailnet with MagicDNS + HTTPS certificates enabled, you get valid public-CA TLS automatically with zero open LAN ports:

```bash
# 1. Bind TabGrid to loopback only with --trust-proxy
node packages/coordinator/dist/cli.js serve \
  --host 127.0.0.1 --port 8765 --trust-proxy \
  --assets ./assets --db ./tabgrid.db

# 2. Expose over your private tailnet via HTTPS
tailscale serve --bg http://127.0.0.1:8765
```

Every device on your tailnet can open `https://<machine>.<tailnet>.ts.net/` with full WebGPU, OPFS, and Wake Lock support.

### Cloudflare Access (Service Tokens for CLI Workers)

If you place TabGrid behind Cloudflare Zero Trust Access, create a Service Token and export `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` on headless worker hosts. `/join.sh`, `/join.ps1`, `tabgrid join`, and CLI diagnostics automatically attach `CF-Access-Client-Id` and `CF-Access-Client-Secret` headers on same-origin requests:

```bash
export CF_ACCESS_CLIENT_ID="your-access-client-id"
export CF_ACCESS_CLIENT_SECRET="your-access-client-secret"
curl -fsSL https://tabgrid.example.com/join.sh | sh
```

---

## 4. Linux `systemd` Service Units

Create a dedicated non-privileged user and data directory:

```bash
sudo useradd --system --create-home --shell /usr/sbin/nologin tabgrid
sudo mkdir -p /var/lib/tabgrid/assets /etc/tabgrid
sudo chown -R tabgrid:tabgrid /var/lib/tabgrid
```

Store secrets in `/etc/tabgrid/coordinator.env` (`chmod 600`, owned by `tabgrid`):

```dotenv
TABGRID_HOST=0.0.0.0
TABGRID_PORT=8765
TABGRID_DB=/var/lib/tabgrid/tabgrid.db
TABGRID_ASSETS=/var/lib/tabgrid/assets
TABGRID_UI=/opt/tabgrid/packages/ui/dist
TABGRID_AUTH_TOKEN=replace-with-openssl-rand-hex-32
```

### Coordinator Unit (`/etc/systemd/system/tabgrid-coordinator.service`)

```ini
[Unit]
Description=TabGrid Distributed Compute Coordinator
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=tabgrid
Group=tabgrid
WorkingDirectory=/opt/tabgrid
EnvironmentFile=/etc/tabgrid/coordinator.env
ExecStart=/usr/bin/node /opt/tabgrid/packages/coordinator/dist/cli.js serve
Restart=on-failure
RestartSec=3
TimeoutStopSec=15
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths=/var/lib/tabgrid

[Install]
WantedBy=multi-user.target
```

### Headless Worker Unit (`/etc/systemd/system/tabgrid-worker.service`)

```ini
[Unit]
Description=TabGrid Headless Terminal Worker
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=tabgrid
Group=tabgrid
WorkingDirectory=/opt/tabgrid
EnvironmentFile=/etc/tabgrid/worker.env
ExecStart=/usr/bin/node /opt/tabgrid/packages/coordinator/dist/cli.js join --concurrency 4 --gpu-concurrency 1
Restart=always
RestartSec=5
# Allow in-flight tasks to drain cleanly on SIGTERM
TimeoutStopSec=30

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now tabgrid-coordinator.service
sudo systemctl status tabgrid-coordinator.service
```

---

## 5. Windows Task Scheduler

Run TabGrid automatically at startup or logon on Windows using PowerShell `Register-ScheduledTask`.

### Coordinator Scheduled Task

```powershell
$action = New-ScheduledTaskAction `
  -Execute "node.exe" `
  -Argument "C:\opt\tabgrid\packages\coordinator\dist\cli.js serve --host 0.0.0.0 --port 8765 --db C:\ProgramData\TabGrid\tabgrid.db --assets C:\ProgramData\TabGrid\assets" `
  -WorkingDirectory "C:\opt\tabgrid"

$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask `
  -TaskName "TabGridCoordinator" `
  -Action $action `
  -Trigger $trigger `
  -Settings $settings `
  -User "SYSTEM" `
  -RunLevel Highest
```

### Headless Worker Scheduled Task

```powershell
$workerAction = New-ScheduledTaskAction `
  -Execute "node.exe" `
  -Argument "C:\opt\tabgrid\packages\coordinator\dist\cli.js join --url https://coordinator.local:8443 --concurrency 4 --gpu-concurrency 1" `
  -WorkingDirectory "C:\opt\tabgrid"

$workerTrigger = New-ScheduledTaskTrigger -AtLogOn
$workerSettings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Seconds 0)

Register-ScheduledTask `
  -TaskName "TabGridWorker" `
  -Action $workerAction `
  -Trigger $workerTrigger `
  -Settings $workerSettings
```

Open Windows Firewall only for private LAN profiles if hosting the coordinator:

```powershell
New-NetFirewallRule -DisplayName "TabGrid Coordinator (Private LAN)" `
  -Direction Inbound -Protocol TCP -LocalPort 8765,8443 -Profile Private -Action Allow
```

---

## 6. Production Hardening Checklist

- **Enable bearer auth:** Set `--auth-token` / `TABGRID_AUTH_TOKEN` with a 32-byte random hex secret (`openssl rand -hex 32`) whenever the network is shared.
- **Keep CORS strict:** Leave `--cors-origin` unset (same-origin default) unless a separate trusted frontend origin requires access.
- **Isolate Node workers:** Run `tabgrid join` under a dedicated low-privilege OS account and leave `--allow-remote-js-modules` disabled unless explicitly required on a trusted grid.
- **Back up SQLite safely:** Because TabGrid uses SQLite WAL mode, use SQLite's online backup API (`sqlite3 /var/lib/tabgrid/tabgrid.db ".backup /backups/tabgrid.db"`) rather than copying raw `.db` files while active.
- **Prune history periodically:** Run `tabgrid prune --older-than 14d` via cron or a systemd timer to keep SQLite database size bounded.
