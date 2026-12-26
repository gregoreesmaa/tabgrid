# @tabgrid/protocol

Shared TypeScript types, capability matching, and runtime validation for [TabGrid](https://github.com/gregoreesmaa/tabgrid).

## Overview

- **Types**: Job, task, device capability, lease, checkpoint, and telemetry schemas (`types.ts`).
- **Capability Matching**: Deterministic matching between task requirements and volunteer device capabilities (`matcher.ts`).
- **Validation**: Runtime payload and protocol input guards (`validation.ts`).

## Usage

```ts
import { matchesRequirements, type DeviceCapabilities, type TaskRequirements } from '@tabgrid/protocol';
```

## License

MIT – see [`LICENSE`](./LICENSE).
