import {
  ProviderFrozenError,
  type CloudProviderName,
  type ProviderFreezeRule
} from './types.js';

export const DEFAULT_COLAB_FREEZE_UNTIL = '2027-01-01T00:00:00+02:00';
export const DEFAULT_COLAB_FREEZE_REASON =
  'Default December 2026 Colab freeze guardrail';

const VALID_PROVIDERS: ReadonlySet<string> = new Set<CloudProviderName>([
  'colab',
  'kaggle',
  'modal'
]);

const UNFREEZE_TOKENS: ReadonlySet<string> = new Set([
  'none',
  'off',
  'clear',
  'unfrozen',
  '0'
]);

export function parseFreezeSpec(raw: string): ProviderFreezeRule[] {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return [];
  }

  const rules: ProviderFreezeRule[] = [];
  const entries = trimmed.split(/[;,]/);
  for (const entry of entries) {
    const part = entry.trim();
    if (part.length === 0) {
      continue;
    }
    const eqIdx = part.indexOf('=');
    if (eqIdx <= 0 || eqIdx === part.length - 1) {
      throw new Error(
        `Invalid freeze rule "${part}". Expected "<provider>=<ISO-8601-timestamp>".`
      );
    }
    const providerRaw = part.slice(0, eqIdx).trim().toLowerCase();
    const untilRaw = part.slice(eqIdx + 1).trim();
    if (!VALID_PROVIDERS.has(providerRaw)) {
      throw new Error(
        `Invalid cloud provider "${providerRaw}" in freeze rule "${part}". Expected one of: colab, kaggle, modal.`
      );
    }
    const provider = providerRaw as CloudProviderName;
    if (UNFREEZE_TOKENS.has(untilRaw.toLowerCase())) {
      rules.push({
        provider,
        until: '1970-01-01T00:00:00.000Z',
        untilMs: 0,
        reason: 'Explicitly cleared'
      });
      continue;
    }
    const untilMs = Date.parse(untilRaw);
    if (!Number.isFinite(untilMs)) {
      throw new Error(
        `Invalid timestamp "${untilRaw}" in freeze rule "${part}". Expected ISO-8601 date/time.`
      );
    }
    rules.push({
      provider,
      until: untilRaw,
      untilMs
    });
  }

  return rules;
}

export function createFreezeRule(
  provider: CloudProviderName,
  until: string,
  reason?: string
): ProviderFreezeRule {
  const untilMs = Date.parse(until);
  if (!Number.isFinite(untilMs)) {
    throw new Error(
      `Invalid freeze timestamp "${until}" for provider "${provider}".`
    );
  }
  return {
    provider,
    until,
    untilMs,
    ...(reason !== undefined ? { reason } : {})
  };
}

/**
 * Builds the effective provider freeze rule list.
 * Includes the default Dec 2026 Colab freeze unless `disableDefaultColabFreeze`
 * is true or a later rule for `colab` overrides it.
 */
export function buildFreezeRules(
  cliRules: ProviderFreezeRule[] = [],
  envRaw?: string,
  disableDefaultColabFreeze = false
): ProviderFreezeRule[] {
  const byProvider = new Map<CloudProviderName, ProviderFreezeRule>();

  if (!disableDefaultColabFreeze) {
    byProvider.set(
      'colab',
      createFreezeRule(
        'colab',
        DEFAULT_COLAB_FREEZE_UNTIL,
        DEFAULT_COLAB_FREEZE_REASON
      )
    );
  }

  if (envRaw !== undefined && envRaw.trim().length > 0) {
    for (const rule of parseFreezeSpec(envRaw)) {
      byProvider.set(rule.provider, rule);
    }
  }

  for (const rule of cliRules) {
    byProvider.set(rule.provider, rule);
  }

  return Array.from(byProvider.values()).filter((rule) => rule.untilMs > 0);
}

/**
 * Returns the active freeze rule for a provider at `nowMs`, if any.
 * If multiple rules exist for the same provider, the last one wins.
 */
export function getActiveFreezeRule(
  provider: CloudProviderName,
  rules: ProviderFreezeRule[],
  nowMs = Date.now()
): ProviderFreezeRule | undefined {
  let effective: ProviderFreezeRule | undefined;
  for (const rule of rules) {
    if (rule.provider === provider) {
      effective = rule;
    }
  }
  if (!effective || effective.untilMs <= 0) {
    return undefined;
  }
  return nowMs < effective.untilMs ? effective : undefined;
}

export function assertProviderNotFrozen(
  provider: CloudProviderName,
  rules: ProviderFreezeRule[],
  nowMs = Date.now()
): void {
  const active = getActiveFreezeRule(provider, rules, nowMs);
  if (active) {
    throw new ProviderFrozenError(active);
  }
}
