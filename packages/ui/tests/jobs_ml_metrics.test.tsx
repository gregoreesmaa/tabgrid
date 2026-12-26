// @vitest-environment jsdom
import '@testing-library/jest-dom/vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@solidjs/testing-library';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { JobRecord, TaskRecord } from '@tabgrid/protocol';
import { JobsPanel, extractMlTrainingSummary } from '../src/components/JobsPanel';

afterEach(() => {
  cleanup();
});

function makeJob(overrides: Partial<JobRecord> = {}): JobRecord {
  const now = Date.now();
  return {
    id: 'job-test-001',
    name: 'Test Job',
    status: 'running',
    priority: 10,
    totalTasks: 10,
    pendingTasks: 4,
    leasedTasks: 2,
    completedTasks: 4,
    failedTasks: 0,
    cancelledTasks: 0,
    createdAt: now - 10_000,
    updatedAt: now - 1_000,
    ...overrides
  };
}

function makeTask(overrides: Partial<TaskRecord> = {}): TaskRecord {
  const now = Date.now();
  return {
    id: 'task-ml-1',
    jobId: 'job-test-001',
    key: 'round-3',
    executor: 'js-module',
    payload: {},
    assets: [],
    status: 'completed',
    priority: 10,
    attempts: 1,
    maxAttempts: 2,
    timeoutMs: 60_000,
    progress: 1,
    createdAt: now - 5_000,
    updatedAt: now - 500,
    ...overrides
  };
}

describe('JobsPanel ML training telemetry pill', () => {
  it('renders zero ML metric pills for non-ML jobs (zero clutter)', () => {
    const mandelJob = makeJob({
      id: 'job-mandel-nonml',
      name: 'Mandelbrot Sweep',
      description: 'Non-ML fractal job'
    });
    const metadataOnlyJob = makeJob({
      id: 'job-meta-nonml',
      name: 'Matrix Multiply',
      metadata: { demo: 'matmul', tilesX: 4, tilesY: 4 }
    });
    const nonFiniteOnlyJob = makeJob({
      id: 'job-nan-only',
      name: 'Corrupt Metrics Job',
      metadata: {
        loss: Number.NaN,
        valLoss: Number.POSITIVE_INFINITY,
        valAcc: Number.NEGATIVE_INFINITY
      }
    });

    expect(extractMlTrainingSummary(mandelJob)).toBeNull();
    expect(extractMlTrainingSummary(metadataOnlyJob)).toBeNull();
    expect(extractMlTrainingSummary(nonFiniteOnlyJob)).toBeNull();

    const { container } = render(() => (
      <JobsPanel
        jobs={[mandelJob, metadataOnlyJob, nonFiniteOnlyJob]}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => [])}
      />
    ));

    expect(container.querySelectorAll('[data-testid="job-ml-metrics"]')).toHaveLength(0);
    expect(screen.queryByTestId('job-ml-metrics')).not.toBeInTheDocument();
  });

  it('renders formatted loss, acc, and round cleanly and ignores NaN/Infinity values', () => {
    const mlJob = makeJob({
      id: 'job-ml-train-1',
      name: 'FedAvg ResNet Training',
      metadata: {
        loss: 0.2412,
        valLoss: Number.NaN,
        valAcc: 0.962,
        round: 3,
        step: Number.POSITIVE_INFINITY
      }
    });

    const summary = extractMlTrainingSummary(mlJob);
    expect(summary).not.toBeNull();
    expect(summary?.label).toBe('loss 0.241 · acc 96.2% · r3');

    const { container } = render(() => (
      <JobsPanel
        jobs={[mlJob]}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async () => [])}
      />
    ));

    const badge = screen.getByTestId('job-ml-metrics');
    expect(badge).toBeInTheDocument();
    expect(badge).toHaveTextContent('loss 0.241 · acc 96.2% · r3');
    expect(badge.textContent).not.toContain('NaN');
    expect(badge.textContent).not.toContain('Infinity');
    expect(badge.className).toContain('font-mono');
    expect(container.querySelectorAll('[data-testid="job-ml-metrics"]')).toHaveLength(1);
  });

  it('supports trainLoss, valLoss, percentage acc, step, nested metrics, and fetched task results', async () => {
    const nestedJob = makeJob({
      id: 'job-ml-nested',
      name: 'LoRA Fine-Tune',
      metadata: {
        metrics: {
          trainLoss: 0.184,
          valLoss: 0.215,
          acc: 94.5,
          step: 420
        }
      }
    });

    const taskDrivenJob = makeJob({
      id: 'job-ml-from-tasks',
      name: 'WebGPU MLP Sweep'
    });

    const mlTasks: TaskRecord[] = [
      makeTask({
        id: 't-older',
        jobId: 'job-ml-from-tasks',
        updatedAt: Date.now() - 2_000,
        result: { loss: 0.55, valAcc: 0.81, round: 1 }
      }),
      makeTask({
        id: 't-latest',
        jobId: 'job-ml-from-tasks',
        updatedAt: Date.now() - 200,
        result: { loss: 0.123, valAcc: 0.978, round: 5, step: 80 }
      })
    ];

    const { container } = render(() => (
      <JobsPanel
        jobs={[nestedJob, taskDrivenJob]}
        onLaunchDemo={vi.fn()}
        onOpenEnqueueModal={vi.fn()}
        onCancelJob={vi.fn()}
        onFetchJobResults={vi.fn(async (jobId) => (jobId === 'job-ml-from-tasks' ? mlTasks : []))}
      />
    ));

    const nestedCard = container.querySelector('[data-job-id="job-ml-nested"]') as HTMLElement;
    const nestedBadge = within(nestedCard).getByTestId('job-ml-metrics');
    expect(nestedBadge).toHaveTextContent('loss 0.184 · valLoss 0.215 · acc 94.5% · step 420');

    const taskCard = container.querySelector('[data-job-id="job-ml-from-tasks"]') as HTMLElement;
    expect(within(taskCard).queryByTestId('job-ml-metrics')).not.toBeInTheDocument();

    fireEvent.click(within(taskCard).getByRole('button', { name: 'View Results' }));
    await waitFor(() => {
      expect(within(taskCard).getByTestId('job-ml-metrics')).toHaveTextContent(
        'loss 0.123 · acc 97.8% · r5 · step 80'
      );
    });
  });
});
