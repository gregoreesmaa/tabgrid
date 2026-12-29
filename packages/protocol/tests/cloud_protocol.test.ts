import { describe, expect, it } from 'vitest';
import {
  expandWorkloadProfile,
  matchesRequirements,
  selectBestTaskVariant,
  validateCapabilities,
  validateRequirements,
  validateTaskSpec,
  type DeviceCapabilities,
  type WorkloadProfile
} from '../src/index.js';

const baseCaps: DeviceCapabilities = {
  webgpu: true,
  shaderF16: true,
  maxBufferSize: 4 * 1024 * 1024 * 1024,
  wasmSimd: true,
  cores: 16,
  memoryGb: 64,
  opfs: false,
  wakeLock: false,
  platform: 'linux',
  gpuVendor: 'nvidia',
  gpuRenderer: 'NVIDIA H100 80GB HBM3',
  nativeGpuBackends: ['cuda'],
  mlFrameworks: ['pytorch-cuda'],
  commandExec: true,
  tags: ['cloud-bridge', 'cloud-gpu', 'colab', 'colab-h100', 'cuda']
};

const cloudBridgeWorker: DeviceCapabilities = {
  ...baseCaps,
  cloudBridge: true,
  cloudProvider: 'colab',
  bf16: true
};

const lanWorker: DeviceCapabilities = {
  ...baseCaps,
  tags: ['desktop', 'cuda']
};

describe('cloud protocol validation', () => {
  it('validates optional cloudBridge, cloudProvider, and bf16 fields on capabilities', () => {
    const valid = validateCapabilities({
      ...lanWorker,
      cloudBridge: true,
      cloudProvider: '  colab  ',
      bf16: true
    });
    expect(valid.ok).toBe(true);
    if (valid.ok) {
      expect(valid.value.cloudBridge).toBe(true);
      expect(valid.value.cloudProvider).toBe('colab');
      expect(valid.value.bf16).toBe(true);
    }

    const validFalse = validateCapabilities({
      ...lanWorker,
      cloudBridge: false,
      bf16: false
    });
    expect(validFalse.ok).toBe(true);
    if (validFalse.ok) {
      expect(validFalse.value.cloudBridge).toBe(false);
      expect(validFalse.value.cloudProvider).toBeUndefined();
      expect(validFalse.value.bf16).toBe(false);
    }

    // Backwards compatibility when omitted.
    const omitted = validateCapabilities(lanWorker);
    expect(omitted.ok).toBe(true);
    if (omitted.ok) {
      expect(omitted.value.cloudBridge).toBeUndefined();
      expect(omitted.value.cloudProvider).toBeUndefined();
      expect(omitted.value.bf16).toBeUndefined();
    }
  });

  it('rejects invalid cloudBridge, cloudProvider, and bf16 capability values', () => {
    expect(validateCapabilities({ ...lanWorker, cloudBridge: 'true' }).ok).toBe(false);
    expect(validateCapabilities({ ...lanWorker, bf16: 1 }).ok).toBe(false);
    expect(validateCapabilities({ ...lanWorker, cloudProvider: 123 }).ok).toBe(false);
    expect(validateCapabilities({ ...lanWorker, cloudProvider: '' }).ok).toBe(false);
    expect(validateCapabilities({ ...lanWorker, cloudProvider: '   ' }).ok).toBe(false);
    expect(validateCapabilities({ ...lanWorker, cloudProvider: 'a'.repeat(65) }).ok).toBe(
      false
    );
    expect(validateCapabilities({ ...lanWorker, cloudProvider: 'a'.repeat(64) }).ok).toBe(
      true
    );
  });

  it('validates optional allowCloudBurst on requirements', () => {
    const t = validateRequirements({ allowCloudBurst: true });
    expect(t.ok).toBe(true);
    if (t.ok) {
      expect(t.value.allowCloudBurst).toBe(true);
    }

    const f = validateRequirements({ allowCloudBurst: false });
    expect(f.ok).toBe(true);
    if (f.ok) {
      expect(f.value.allowCloudBurst).toBe(false);
    }

    const omitted = validateRequirements({ webgpu: true });
    expect(omitted.ok).toBe(true);
    if (omitted.ok) {
      expect(omitted.value.allowCloudBurst).toBeUndefined();
    }

    expect(validateRequirements({ allowCloudBurst: 'yes' }).ok).toBe(false);
    expect(validateRequirements({ allowCloudBurst: 1 }).ok).toBe(false);
  });

  it('validates optional ephemeralRamOnly and encryption fields on AssetRef', () => {
    const valid = validateTaskSpec({
      executor: 'command',
      payload: { command: 'python', args: ['run.py'] },
      assets: [
        {
          id: 'weights',
          url: 'https://example.com/weights.enc',
          ephemeralRamOnly: true,
          encryption: 'aes256gcm'
        }
      ]
    });
    expect(valid.ok).toBe(true);
    if (valid.ok) {
      expect(valid.value.assets?.[0]?.ephemeralRamOnly).toBe(true);
      expect(valid.value.assets?.[0]?.encryption).toBe('aes256gcm');
    }

    const validFalse = validateTaskSpec({
      executor: 'js-module',
      payload: {},
      assets: [
        {
          id: 'data',
          url: '/assets/data.bin',
          ephemeralRamOnly: false
        }
      ]
    });
    expect(validFalse.ok).toBe(true);
    if (validFalse.ok) {
      expect(validFalse.value.assets?.[0]?.ephemeralRamOnly).toBe(false);
      expect(validFalse.value.assets?.[0]?.encryption).toBeUndefined();
    }

    // Backwards compatibility when omitted.
    const omitted = validateTaskSpec({
      executor: 'js-module',
      payload: {},
      assets: [{ id: 'plain', url: '/assets/plain.bin' }]
    });
    expect(omitted.ok).toBe(true);

    const badEphemeral = validateTaskSpec({
      executor: 'js-module',
      payload: {},
      assets: [{ id: 'a', url: '/a.bin', ephemeralRamOnly: 'true' }]
    });
    expect(badEphemeral.ok).toBe(false);

    const badEncryption = validateTaskSpec({
      executor: 'js-module',
      payload: {},
      assets: [{ id: 'a', url: '/a.bin', encryption: 'chacha20poly1305' }]
    });
    expect(badEncryption.ok).toBe(false);
  });
});

describe('cloud bridge opt-in matching', () => {
  it('rejects cloud bridge workers for undefined, empty, and every standard LAN profile', () => {
    expect(matchesRequirements(cloudBridgeWorker, undefined).ok).toBe(false);
    expect(matchesRequirements(cloudBridgeWorker, {}).ok).toBe(false);

    const profiles: WorkloadProfile[] = [
      'wasm-cpu',
      'gpu-infer',
      'onnx-web',
      'cpu-heavy',
      'python-ml',
      'gpu-train',
      'auto'
    ];
    for (const profile of profiles) {
      const expanded = expandWorkloadProfile(profile);
      const res = matchesRequirements(cloudBridgeWorker, expanded.requirements);
      expect(res.ok, `profile ${profile} should not match cloud bridge worker`).toBe(
        false
      );
      expect(
        res.reasons.some((r) => r.includes('explicit opt-in'))
      ).toBe(true);
      // Sanity check that the same profile does match the equivalent LAN worker.
      expect(matchesRequirements(lanWorker, expanded.requirements).ok).toBe(true);
    }
  });

  it('matches cloud bridge workers when allowCloudBurst is true and other requirements pass', () => {
    const res = matchesRequirements(cloudBridgeWorker, {
      allowCloudBurst: true,
      requireNativeGpu: true,
      minCores: 8,
      minMemoryGb: 32
    });
    expect(res).toEqual({ ok: true, reasons: [] });

    const failingOther = matchesRequirements(cloudBridgeWorker, {
      allowCloudBurst: true,
      minCores: 128
    });
    expect(failingOther.ok).toBe(false);
  });

  it('matches cloud bridge workers via explicit cloud opt-in tags (case-insensitive)', () => {
    const optInTagCases = [
      { tag: 'colab', workerTags: ['cloud-bridge', 'colab'] },
      { tag: 'COLAB-H100', workerTags: ['cloud-bridge', 'colab-h100'] },
      { tag: 'kaggle', workerTags: ['cloud-bridge', 'kaggle'] },
      { tag: 'modal', workerTags: ['cloud-bridge', 'modal'] },
      { tag: 'cloud-gpu', workerTags: ['cloud-bridge', 'cloud-gpu'] }
    ];

    for (const { tag, workerTags } of optInTagCases) {
      const worker: DeviceCapabilities = {
        ...cloudBridgeWorker,
        tags: workerTags
      };
      expect(matchesRequirements(worker, { tags: [tag] }).ok, `tag ${tag}`).toBe(true);
    }

    const customProviderWorker: DeviceCapabilities = {
      ...cloudBridgeWorker,
      cloudProvider: 'RunPod-Custom',
      tags: ['cloud-bridge', 'runpod-custom']
    };
    expect(
      matchesRequirements(customProviderWorker, { tags: ['runpod-custom'] }).ok
    ).toBe(true);
    expect(
      matchesRequirements(customProviderWorker, { tags: ['RUNPOD-CUSTOM'] }).ok
    ).toBe(true);
  });

  it('rejects cloud bridge workers when allowCloudBurst is false even with cloud tags', () => {
    const res = matchesRequirements(cloudBridgeWorker, {
      allowCloudBurst: false,
      tags: ['colab', 'colab-h100', 'cloud-gpu']
    });
    expect(res.ok).toBe(false);
    expect(
      res.reasons.some((r) => r.includes('allowCloudBurst is false'))
    ).toBe(true);
  });

  it('enforces opt-in when workerTagsSet contains cloud-bridge or cloud-gpu even if caps.cloudBridge is undefined', () => {
    const plainWorker: DeviceCapabilities = {
      ...lanWorker,
      tags: []
    };
    expect(plainWorker.cloudBridge).toBeUndefined();

    const bridgeSet = new Set(['cloud-bridge']);
    const gpuSet = new Set(['cloud-gpu']);

    expect(matchesRequirements(plainWorker, undefined, bridgeSet).ok).toBe(false);
    expect(matchesRequirements(plainWorker, {}, bridgeSet).ok).toBe(false);
    expect(matchesRequirements(plainWorker, undefined, gpuSet).ok).toBe(false);
    expect(matchesRequirements(plainWorker, {}, gpuSet).ok).toBe(false);

    expect(
      matchesRequirements(plainWorker, { allowCloudBurst: true }, bridgeSet).ok
    ).toBe(true);
    expect(
      matchesRequirements(plainWorker, { allowCloudBurst: true }, gpuSet).ok
    ).toBe(true);
    expect(
      matchesRequirements(plainWorker, { allowCloudBurst: false, tags: ['cloud-gpu'] }, gpuSet).ok
    ).toBe(false);
  });

  it('propagates allowCloudBurst through expandWorkloadProfile and selectBestTaskVariant', () => {
    const expanded = expandWorkloadProfile('gpu-train', undefined, {
      allowCloudBurst: true
    });
    expect(expanded.requirements.allowCloudBurst).toBe(true);

    const selectedDisallowed = selectBestTaskVariant(
      cloudBridgeWorker,
      {
        executor: 'command',
        payload: { command: 'python', args: ['train.py'] },
        scheduling: { profile: 'gpu-train' }
      },
      undefined,
      undefined,
      { allowCloudBurst: true },
      undefined
    );
    expect(selectedDisallowed).not.toBeNull();

    const overriddenFalse = selectBestTaskVariant(
      cloudBridgeWorker,
      {
        executor: 'command',
        payload: { command: 'python', args: ['train.py'] },
        requirements: { allowCloudBurst: false },
        scheduling: { profile: 'gpu-train' }
      },
      undefined,
      undefined,
      { allowCloudBurst: true },
      undefined
    );
    expect(overriddenFalse).toBeNull();
  });
});
