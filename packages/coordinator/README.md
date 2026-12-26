# @tabgrid/coordinator

SQLite-backed HTTP/SSE task coordinator server, CLI, and headless Node worker for [TabGrid](https://github.com/gregoreesmaa/tabgrid).

## Overview

- **Coordinator Server**: HTTP/SSE coordinator and SQLite store (`createCoordinatorServer`, `GridStore`).
- **Terminal Worker**: Headless Node worker with native capability probing (`runTerminalWorker`).
- **CLI (`tabgrid`)**: Manage the coordinator, enqueue jobs, wait for completion, and join workers.

## Quick Commands

```bash
tabgrid serve --assets ./assets --db ./tabgrid.db
tabgrid join --url http://127.0.0.1:8765 --name local-cli
tabgrid enqueue job.json --json
```

## License

MIT – see [`LICENSE`](./LICENSE).
