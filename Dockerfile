# syntax=docker/dockerfile:1

FROM node:24-alpine AS build
WORKDIR /app

# Copy workspace manifests first for layer caching.
COPY package.json package-lock.json tsconfig.base.json ./
COPY packages/protocol/package.json packages/protocol/tsconfig.json ./packages/protocol/
COPY packages/coordinator/package.json ./packages/coordinator/
COPY packages/engine/package.json ./packages/engine/
COPY packages/ui/package.json ./packages/ui/

RUN npm ci

# Copy full workspace sources and build protocol, coordinator, engine, and ui.
COPY packages ./packages
RUN npm run build

FROM node:24-alpine AS runtime
WORKDIR /app

ENV NODE_ENV=production \
    TABGRID_HOST=0.0.0.0 \
    TABGRID_PORT=8765 \
    TABGRID_DB=/data/tabgrid.db \
    TABGRID_ASSETS=/data/assets \
    TABGRID_UI=/app/packages/ui/dist

COPY package.json ./
COPY packages/protocol/package.json ./packages/protocol/package.json
COPY --from=build /app/packages/protocol/dist ./packages/protocol/dist
COPY packages/coordinator/package.json ./packages/coordinator/package.json
COPY --from=build /app/packages/coordinator/dist ./packages/coordinator/dist
COPY --from=build /app/packages/ui/dist ./packages/ui/dist

RUN mkdir -p /data/assets && \
    chown -R node:node /app /data

USER node

VOLUME ["/data"]
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:' + (process.env.TABGRID_PORT || '8765') + '/api/health').then(r => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

CMD ["sh", "-c", "exec node packages/coordinator/dist/cli.js serve --host \"${TABGRID_HOST}\" --port \"${TABGRID_PORT}\" --db \"${TABGRID_DB}\" --assets \"${TABGRID_ASSETS}\" --ui \"${TABGRID_UI}\""]
