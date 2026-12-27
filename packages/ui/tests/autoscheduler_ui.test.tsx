// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@solidjs/testing-library';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type {
  DeviceCapabilities,
  JobRecord,
  TaskRecord,
  WorkerRecord,
  WorkloadProfile
} from '@tabgrid/protocol';
import { FleetPanel } from '../src/components/FleetPanel';
import { JobsPanel } from '../src/components/JobsPanel';

afterEach(() => {
  cleanup();
});

function makeCaps(overrides: Partial<DeviceCapabilities> = {}): DeviceCapabilities {
  return {
    webgpu: false,
    shaderF16: false,
    maxBufferSize: 0,
    wasmSimd: true,
    cores: 8,
    memoryGb: 16,
    opfs: true,
    wakeLock: false,
    platform: 'macos',
    gpuVendor: '',
    gpuRenderer: '',
    npu: false,
    cpuGflops: 60,
    gpuGflops: 0,
    tags: [],
    ...overrides
  };
}

function makeWorker(
  id: string,
  name: string,
  capsOverrides: Partial<DeviceCapabilities> = {}
): WorkerRecord {
  const now = Date.now();
  return {
    id,
    name,
    status: 'online',
    capabilities: makeCaps(capsOverrides),
    completedTasks: 4,
    failedTasks: 0,
    lastHeartbeatAt: now - 1_500,
    connectedAt: now - 60_000
  };
}

function makeJob(overrides: Partial<JobRecord> = {}): JobRecord {
  const now = Date.now();
  return {
    id: 'job-auto-1',
    name: 'Auto-Scheduled Job',
    status: 'running',
    priority: 10,
    totalTasks: 4,
    pendingTasks: 1,
    leasedTasks: 1,
    completedTasks: 2,
    failedTasks: 0,
    cancelledTasks: 0,
    createdAt: now - 12_000,
    updatedAt: now - 500,
    ...overrides
  };
}

function makeTask(overrides: Partial<TaskRecord> = {}): TaskRecord {
  const now = Date.now();
  return {
    id: 'task-1',
    jobId: 'job-auto-1',
    key: 'shard-0',
    executor: 'webgpu-compute',
    payload: {},
    assets: [],
    status: 'completed',
    priority: 10,
    attempts: 1,
    maxAttempts: 2,
    timeoutMs: 60_000,
    progress: 1,
    createdAt: now - 10_000,
    updatedAt: now - 400,
    ...overrides
  };
}

describe('JobsPanel auto-scheduler profile & variant badges', () => {
  it('renders job-profile-badge from defaultScheduling.profile and omits when absent', () => {
    const gpuJob = makeJob({
      id: 'job-gpu',
      name: 'ONNX Inference',
      defaultScheduling: { profile: 'gpu-infer' }
    });
    const pyJob = makeJob({
      id: 'job-py',
      name: 'PyTorch Sweep',
      defaultScheduling: { profile: 'python-ml' }
    });
    const wasmJob = makeJob({
      id: 'job-wasm',
      name: 'WASM Kernel',
      defaultScheduling: { profile: 'wasm-cpu' }
    });
    const plainJob = makeJob({
      id: 'job-plain',
      name: 'Legacy Job'
    });

    const { container } = render(() => (
      <JobsPanel
        jobs={[gpuJob, pyJob, wasmJob, plainJob]}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => [])}
      />
    ));

    const gpuCard = container.querySelector('[data-job-id="job-gpu"]') as HTMLElement;
    expect(within(gpuCard).getByTestId('job-profile-badge')).toHaveTextContent('gpu-infer');

    const pyCard = container.querySelector('[data-job-id="job-py"]') as HTMLElement;
    expect(within(pyCard).getByTestId('job-profile-badge')).toHaveTextContent('python-ml');

    const wasmCard = container.querySelector('[data-job-id="job-wasm"]') as HTMLElement;
    expect(within(wasmCard).getByTestId('job-profile-badge')).toHaveTextContent('wasm-cpu');

    const plainCard = container.querySelector('[data-job-id="job-plain"]') as HTMLElement;
    expect(within(plainCard).queryByTestId('job-profile-badge')).not.toBeInTheDocument();
  });

  it('falls back to task scheduling.profile when job defaultScheduling.profile is absent', async () => {
    const jobWithoutDefault = makeJob({
      id: 'job-task-profile',
      name: 'Per-Task Profile Job'
    });
    const tasks: TaskRecord[] = [
      makeTask({
        id: 't-prof-1',
        jobId: 'job-task-profile',
        key: 'eval-0',
        scheduling: { profile: 'gpu-train' }
      })
    ];

    const { container } = render(() => (
      <JobsPanel
        jobs={[jobWithoutDefault]}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => tasks)}
      />
    ));

    const card = container.querySelector('[data-job-id="job-task-profile"]') as HTMLElement;
    expect(within(card).queryByTestId('job-profile-badge')).not.toBeInTheDocument();

    fireEvent.click(within(card).getByRole('button', { name: 'View Results' }));

    await waitFor(() => {
      expect(within(card).getByTestId('job-profile-badge')).toHaveTextContent('gpu-train');
    });
  });

  it('renders task-variant-badge alongside task status across completed, leased, and checkpointed tasks and omits when absent', async () => {
    const job = makeJob({
      id: 'job-hetero',
      name: 'Heterogeneous Inference',
      defaultScheduling: { profile: 'gpu-infer' }
    });

    const tasks: TaskRecord[] = [
      makeTask({
        id: 't-done-var',
        jobId: 'job-hetero',
        key: 'page-1',
        status: 'completed',
        selectedVariantId: 'webgpu-fp16'
      }),
      makeTask({
        id: 't-done-plain',
        jobId: 'job-hetero',
        key: 'page-2',
        status: 'completed'
      }),
      makeTask({
        id: 't-leased-var',
        jobId: 'job-hetero',
        key: 'page-3',
        status: 'leased',
        selectedVariantId: 'python-cuda'
      }),
      makeTask({
        id: 't-ckpt-var',
        jobId: 'job-hetero',
        key: 'page-4',
        status: 'leased',
        selectedVariantId: 'wasm-simd',
        checkpoint: {
          taskId: 't-ckpt-var',
          jobId: 'job-hetero',
          workerId: 'wrk-1',
          seq: 1,
          progress: 0.5,
          state: {},
          savedAt: Date.now()
        }
      }),
      makeTask({
        id: 't-pending-plain',
        jobId: 'job-hetero',
        key: 'page-5',
        status: 'pending'
      })
    ];

    const { container } = render(() => (
      <JobsPanel
        jobs={[job]}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => tasks)}
      />
    ));

    fireEvent.click(screen.getByRole('button', { name: 'View Results' }));

    await waitFor(() => {
      expect(container.querySelector('[data-task-id="t-done-var"]')).toBeInTheDocument();
    });

    const doneVarRow = container.querySelector('[data-task-id="t-done-var"]') as HTMLElement;
    expect(within(doneVarRow).getByText('completed')).toBeInTheDocument();
    expect(within(doneVarRow).getByTestId('task-variant-badge')).toHaveTextContent(
      'variant: webgpu-fp16'
    );

    // Completed task without selectedVariantId should remain omitted from task rows
    expect(container.querySelector('[data-task-id="t-done-plain"]')).toBeNull();

    const leasedVarRow = container.querySelector('[data-task-id="t-leased-var"]') as HTMLElement;
    expect(within(leasedVarRow).getByText('leased')).toBeInTheDocument();
    expect(within(leasedVarRow).getByTestId('task-variant-badge')).toHaveTextContent(
      'variant: python-cuda'
    );

    const ckptVarRow = container.querySelector('[data-task-id="t-ckpt-var"]') as HTMLElement;
    expect(within(ckptVarRow).getByTestId('task-variant-badge')).toHaveTextContent(
      'variant: wasm-simd'
    );

    const pendingPlainRow = container.querySelector(
      '[data-task-id="t-pending-plain"]'
    ) as HTMLElement;
    expect(within(pendingPlainRow).queryByTestId('task-variant-badge')).not.toBeInTheDocument();
  });

  it('guards non-string profile/selectedVariantId, strips unsafe control/bidi chars, and truncates long 128-char ids', async () => {
    const longVariantId = `variant-${'a'.repeat(120)}`;
    expect(longVariantId).toHaveLength(128);

    const jobNonStringProfile = makeJob({
      id: 'job-nonstring',
      name: 'Malformed Profile Job',
      defaultScheduling: { profile: 12345 as unknown as WorkloadProfile }
    });
    const jobDirtyProfile = makeJob({
      id: 'job-dirty',
      name: 'Sanitized Profile Job',
      defaultScheduling: { profile: `gpu\u0007\u202E-infer\u2066` as unknown as WorkloadProfile }
    });

    const tasksByJob: Record<string, TaskRecord[]> = {
      'job-nonstring': [
        makeTask({
          id: 't-nonstring-var',
          jobId: 'job-nonstring',
          key: 'k-0',
          status: 'pending',
          selectedVariantId: { bad: true } as unknown as string
        })
      ],
      'job-dirty': [
        makeTask({
          id: 't-long-var',
          jobId: 'job-dirty',
          key: 'k-1',
          status: 'completed',
          selectedVariantId: `\u0000\u202E${longVariantId}\u2069`
        })
      ]
    };

    const { container } = render(() => (
      <JobsPanel
        jobs={[jobNonStringProfile, jobDirtyProfile]}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async (jobId) => tasksByJob[jobId] ?? [])}
      />
    ));

    const nonStringCard = container.querySelector('[data-job-id="job-nonstring"]') as HTMLElement;
    expect(within(nonStringCard).queryByTestId('job-profile-badge')).not.toBeInTheDocument();

    const dirtyCard = container.querySelector('[data-job-id="job-dirty"]') as HTMLElement;
    const profileBadge = within(dirtyCard).getByTestId('job-profile-badge');
    expect(profileBadge).toHaveTextContent('gpu-infer');
    expect(profileBadge).toHaveAttribute('title', 'Workload profile: gpu-infer');
    expect(profileBadge.className).toContain('max-w-[12rem]');
    expect(profileBadge.className).toContain('truncate');

    fireEvent.click(within(nonStringCard).getByRole('button', { name: 'View Results' }));
    await waitFor(() => {
      expect(container.querySelector('[data-task-id="t-nonstring-var"]')).toBeInTheDocument();
    });
    const nonStringRow = container.querySelector('[data-task-id="t-nonstring-var"]') as HTMLElement;
    expect(within(nonStringRow).queryByTestId('task-variant-badge')).not.toBeInTheDocument();

    fireEvent.click(within(dirtyCard).getByRole('button', { name: 'View Results' }));
    await waitFor(() => {
      expect(container.querySelector('[data-task-id="t-long-var"]')).toBeInTheDocument();
    });
    const longRow = container.querySelector('[data-task-id="t-long-var"]') as HTMLElement;
    const variantBadge = within(longRow).getByTestId('task-variant-badge');
    expect(variantBadge).toHaveTextContent(`variant: ${longVariantId}`);
    expect(variantBadge).toHaveAttribute(
      'title',
      `Selected execution variant: ${longVariantId}`
    );
    expect(variantBadge.className).toContain('inline-block');
    expect(variantBadge.className).toContain('max-w-[14rem]');
    expect(variantBadge.className).toContain('truncate');
    expect(variantBadge.className).toContain('align-middle');
  });
});

describe('FleetPanel cachedAssetHashes warmth badge', () => {
  it('renders worker-cache-badge with count and hash prefix tooltip when cachedAssetHashes is non-empty, and omits when empty or absent', () => {
    const warmBrowser = makeWorker('wrk-warm-browser', 'iPad-Pro-M4', {
      opfs: true,
      webgpu: true,
      cachedAssetHashes: [
        'a1b2c3d4e5f67890',
        'deadbeefcafebabe',
        '0123456789abcdef'
      ]
    });

    const warmCli = makeWorker('wrk-warm-cli', 'Linux-CUDA-Box', {
      opfs: false,
      platform: 'linux',
      cachedAssetHashes: ['ffeeddccbbaa9988']
    });

    const coldEmpty = makeWorker('wrk-cold-empty', 'Cold-Empty', {
      cachedAssetHashes: []
    });

    const coldUndefined = makeWorker('wrk-cold-undef', 'Cold-Undef');

    const { container } = render(() => (
      <FleetPanel
        workers={[warmBrowser, warmCli, coldEmpty, coldUndefined]}
        localWorkerId={null}
        connected={true}
      />
    ));

    const warmBrowserRow = container.querySelector(
      'tr[data-worker-id="wrk-warm-browser"]'
    ) as HTMLElement;
    const browserBadge = within(warmBrowserRow).getByTestId('worker-cache-badge');
    expect(browserBadge).toHaveTextContent('3 cached');
    expect(browserBadge).toHaveAttribute(
      'title',
      'Cached asset hashes (3): a1b2c3d4e5f6, deadbeefcafe, 0123456789ab'
    );

    const warmCliRow = container.querySelector(
      'tr[data-worker-id="wrk-warm-cli"]'
    ) as HTMLElement;
    const cliBadge = within(warmCliRow).getByTestId('worker-cache-badge');
    expect(cliBadge).toHaveTextContent('1 cached');
    expect(cliBadge).toHaveAttribute('title', 'Cached asset hashes (1): ffeeddccbbaa');

    const coldEmptyRow = container.querySelector(
      'tr[data-worker-id="wrk-cold-empty"]'
    ) as HTMLElement;
    expect(within(coldEmptyRow).queryByTestId('worker-cache-badge')).not.toBeInTheDocument();

    const coldUndefRow = container.querySelector(
      'tr[data-worker-id="wrk-cold-undef"]'
    ) as HTMLElement;
    expect(within(coldUndefRow).queryByTestId('worker-cache-badge')).not.toBeInTheDocument();
  });

  it('guards malformed non-array cachedAssetHashes/tags and filters non-hex hash entries', () => {
    const malformedWorker = makeWorker('wrk-malformed', 'Malformed-Caps', {
      cachedAssetHashes: 'a1b2c3d4e5f67890' as unknown as string[],
      tags: null as unknown as string[]
    });

    const dirtyHashesWorker = makeWorker('wrk-dirty-hashes', 'Dirty-Hashes', {
      cachedAssetHashes: [
        'not-valid-hex!',
        '1234567',
        'z'.repeat(16),
        'a'.repeat(65),
        42 as unknown as string,
        null as unknown as string,
        '  AABBCCDDEEFF0011  ',
        'aabbccddeeff0011'
      ]
    });

    const allInvalidHashesWorker = makeWorker('wrk-all-invalid', 'All-Invalid', {
      cachedAssetHashes: ['short', 'ghijklmnop', '']
    });

    const { container } = render(() => (
      <FleetPanel
        workers={[malformedWorker, dirtyHashesWorker, allInvalidHashesWorker]}
        localWorkerId={null}
        connected={true}
      />
    ));

    const malformedRow = container.querySelector(
      'tr[data-worker-id="wrk-malformed"]'
    ) as HTMLElement;
    expect(within(malformedRow).queryByTestId('worker-cache-badge')).not.toBeInTheDocument();

    const dirtyRow = container.querySelector(
      'tr[data-worker-id="wrk-dirty-hashes"]'
    ) as HTMLElement;
    const dirtyBadge = within(dirtyRow).getByTestId('worker-cache-badge');
    expect(dirtyBadge).toHaveTextContent('1 cached');
    expect(dirtyBadge).toHaveAttribute('title', 'Cached asset hashes (1): aabbccddeeff');

    const invalidRow = container.querySelector(
      'tr[data-worker-id="wrk-all-invalid"]'
    ) as HTMLElement;
    expect(within(invalidRow).queryByTestId('worker-cache-badge')).not.toBeInTheDocument();
  });
});
