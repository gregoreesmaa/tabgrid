# syntax=docker/dockerfile:1

# Stage 1: Install workspace dependencies and compile all packages.
FROM node:24-alpine AS build
WORKDIR /app

# Copy workspace manifests first for deterministic layer caching.
COPY package.json package-lock.json tsconfig.base.json ./
COPY packages/protocol/package.json packages/protocol/tsconfig.json ./packages/protocol/
COPY packages/coordinator/package.json ./packages/coordinator/
COPY packages/engine/package.json ./packages/engine/
COPY packages/ui/package.json ./packages/ui/

RUN npm ci

# Copy workspace sources and build protocol, engine, coordinator, and UI bundles.
COPY packages ./packages
RUN npm run build --workspace=@tabgrid/protocol && \
    npm run build --workspace=@tabgrid/engine && \
    npm run build --workspace=@tabgrid/coordinator && \
    npm run build --workspace=@tabgrid/ui

# Stage 2: Minimal non-root Node 24 runtime image (zero build toolchain).
FROM node:24-alpine AS runtime
WORKDIR /app

ENV NODE_ENV=production \
    TABGRID_HOST=0.0.0.0 \
    TABGRID_PORT=8765 \
    TABGRID_DB=/data/tabgrid.db \
    TABGRID_ASSETS=/data/assets \
    TABGRID_UI=/app/packages/ui/dist

# Copy only compiled dist outputs and workspace manifests.
COPY --chown=node:node package.json ./
COPY --chown=node:node packages/protocol/package.json ./packages/protocol/package.json
COPY --chown=node:node --from=build /app/packages/protocol/dist ./packages/protocol/dist
COPY --chown=node:node packages/engine/package.json ./packages/engine/package.json
COPY --chown=node:node --from=build /app/packages/engine/dist ./packages/engine/dist
COPY --chown=node:node packages/coordinator/package.json ./packages/coordinator/package.json
COPY --chown=node:node --from=build /app/packages/coordinator/dist ./packages/coordinator/dist
COPY --chown=node:node --from=build /app/packages/ui/dist ./packages/ui/dist

# Wire workspace package symlinks and writable /data volume for SQLite + assets.
RUN mkdir -p /data/assets /app/node_modules/@tabgrid && \
    ln -s ../../packages/protocol /app/node_modules/@tabgrid/protocol && \
    ln -s ../../packages/engine /app/node_modules/@tabgrid/engine && \
    chown node:node /app && \
    chown -hR node:node /app/node_modules && \
    chown -R node:node /data

USER node

VOLUME ["/data"]
# 8765: HTTP coordinator API + UI; 8443: optional HTTPS (for LAN WebGPU / secure contexts).
EXPOSE 8765 8443

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:' + (process.env.TABGRID_PORT || '8765') + '/api/health').then(r => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

CMD ["sh", "-c", "exec node packages/coordinator/dist/cli.js serve --host \"${TABGRID_HOST}\" --port \"${TABGRID_PORT}\" --db \"${TABGRID_DB}\" --assets \"${TABGRID_ASSETS}\" --ui \"${TABGRID_UI}\""]
