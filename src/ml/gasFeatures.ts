import type { EngineeredGasRow, GasTrialRow, SerialReading } from '../types';

export const GAS_FEATURE_NAMES = [
  'raw_adc',
  'rolling_mean',
  'rolling_std',
  'baseline_delta',
  'baseline_ratio',
  'slope_per_sec',
];

export function computeLiveFeatures(
  history: SerialReading[],
  newTimestampMs: number,
  newRawAdc: number,
  mode: string,
  baselineAdc: number,
  windowSize = 10
): SerialReading {
  const recent = [...history.slice(-(windowSize - 1)), { timestampMs: newTimestampMs, rawAdc: newRawAdc }];
  const values = recent.map((r) => r.rawAdc);
  const n = values.length;
  const mean = values.reduce((a, b) => a + b, 0) / n;
  const variance = values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / n;
  const std = Math.sqrt(variance);

  const safeBaseline = Math.max(1, baselineAdc);
  const delta = newRawAdc - safeBaseline;
  const ratio = newRawAdc / safeBaseline;

  let slope = 0;
  if (recent.length >= 2) {
    const first = recent[0];
    const last = recent[recent.length - 1];
    const dtSec = (last.timestampMs - first.timestampMs) / 1000;
    if (dtSec > 0.05) {
      slope = (last.rawAdc - first.rawAdc) / dtSec;
    }
  }

  return {
    id: (history[history.length - 1]?.id ?? 0) + 1,
    timestampMs: newTimestampMs,
    receivedAtIso: new Date().toISOString(),
    rawAdc: newRawAdc,
    mode,
    rollingMean: mean,
    rollingStd: std,
    baselineDelta: delta,
    baselineRatio: ratio,
    slopePerSec: slope,
  };
}

export function parseGasCsvText(
  csvText: string,
  defaultTrialId: string,
  defaultLabel: string
): GasTrialRow[] {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('#'));

  if (lines.length === 0) return [];

  const rows: GasTrialRow[] = [];
  const firstCols = lines[0].split(',').map((c) => c.trim().toLowerCase());
  const hasHeader = firstCols.some((c) => isNaN(Number(c)));

  let tsIdx = 0;
  let adcIdx = 1;
  let modeIdx = 2;
  let trialIdx = -1;
  let labelIdx = -1;

  if (hasHeader) {
    tsIdx = firstCols.findIndex((c) => c.includes('time') || c === 'ms');
    adcIdx = firstCols.findIndex((c) => c.includes('adc') || c.includes('gas') || c.includes('raw'));
    modeIdx = firstCols.findIndex((c) => c.includes('mode'));
    trialIdx = firstCols.findIndex((c) => c.includes('trial'));
    labelIdx = firstCols.findIndex((c) => c.includes('label') || c.includes('stage') || c.includes('class'));
    if (tsIdx === -1) tsIdx = 0;
    if (adcIdx === -1) adcIdx = firstCols.length > 1 ? 1 : 0;
  }

  const startIdx = hasHeader ? 1 : 0;
  for (let i = startIdx; i < lines.length; i++) {
    const parts = lines[i].split(',').map((p) => p.trim());
    if (parts.length === 1 && !isNaN(Number(parts[0]))) {
      rows.push({
        timestampMs: (rows.length + 1) * 1000,
        rawAdc: Number(parts[0]),
        mode: 'RAW',
        trialId: defaultTrialId,
        label: defaultLabel,
      });
      continue;
    }

    const rawAdc = Number(parts[adcIdx]);
    if (isNaN(rawAdc)) continue;

    const parsedTs = Number(parts[tsIdx]);
    const timestampMs = !isNaN(parsedTs) ? parsedTs : (rows.length + 1) * 1000;
    const mode = modeIdx >= 0 && parts[modeIdx] ? parts[modeIdx] : 'LOGGED';
    const trialId = trialIdx >= 0 && parts[trialIdx] ? parts[trialIdx] : defaultTrialId;
    const label = labelIdx >= 0 && parts[labelIdx] ? parts[labelIdx] : defaultLabel;

    // Exclude WARMUP rows from ML training unless user explicitly kept them
    rows.push({
      timestampMs,
      rawAdc,
      mode,
      trialId,
      label,
    });
  }

  return rows;
}

export function engineerGasDataset(
  rows: GasTrialRow[],
  baselineAdc: number,
  excludeWarmup = true,
  windowSize = 10
): EngineeredGasRow[] {
  const byTrial = new Map<string, GasTrialRow[]>();
  for (const r of rows) {
    if (excludeWarmup && r.mode.toUpperCase() === 'WARMUP') continue;
    const list = byTrial.get(r.trialId) || [];
    list.push(r);
    byTrial.set(r.trialId, list);
  }

  const engineered: EngineeredGasRow[] = [];
  const safeBaseline = Math.max(1, baselineAdc);

  for (const [trialId, trialRows] of byTrial.entries()) {
    const sorted = [...trialRows].sort((a, b) => a.timestampMs - b.timestampMs);
    for (let i = 0; i < sorted.length; i++) {
      const start = Math.max(0, i - windowSize + 1);
      const win = sorted.slice(start, i + 1);
      const vals = win.map((w) => w.rawAdc);
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      const variance = vals.reduce((s, v) => s + (v - mean) ** 2, 0) / vals.length;
      const std = Math.sqrt(variance);

      let slope = 0;
      if (win.length >= 2) {
        const dtSec = (win[win.length - 1].timestampMs - win[0].timestampMs) / 1000;
        if (dtSec > 0.05) {
          slope = (win[win.length - 1].rawAdc - win[0].rawAdc) / dtSec;
        }
      }

      const cur = sorted[i];
      engineered.push({
        trialId,
        label: cur.label,
        timestampMs: cur.timestampMs,
        rawAdc: cur.rawAdc,
        rollingMean: mean,
        rollingStd: std,
        baselineDelta: cur.rawAdc - safeBaseline,
        baselineRatio: cur.rawAdc / safeBaseline,
        slopePerSec: slope,
      });
    }
  }

  return engineered;
}

export function gasRowToVector(row: {
  rawAdc: number;
  rollingMean: number;
  rollingStd: number;
  baselineDelta: number;
  baselineRatio: number;
  slopePerSec: number;
}): number[] {
  return [
    row.rawAdc,
    row.rollingMean,
    row.rollingStd,
    row.baselineDelta,
    row.baselineRatio,
    row.slopePerSec,
  ];
}

export function splitGasDataTrialAware(
  rows: EngineeredGasRow[],
  testRatio = 0.25
): {
  train: EngineeredGasRow[];
  test: EngineeredGasRow[];
  strategy: string;
} {
  // Check if each class has >= 2 distinct trials so we can do true trial-level holdout
  const classTrials = new Map<string, Set<string>>();
  for (const r of rows) {
    const s = classTrials.get(r.label) || new Set<string>();
    s.add(r.trialId);
    classTrials.set(r.label, s);
  }

  const canTrialSplit = Array.from(classTrials.values()).every((s) => s.size >= 2);

  if (canTrialSplit) {
    const testTrialIds = new Set<string>();
    for (const [, trialSet] of classTrials.entries()) {
      const sortedIds = Array.from(trialSet).sort();
      const holdoutCount = Math.max(1, Math.round(sortedIds.length * testRatio));
      for (let i = sortedIds.length - holdoutCount; i < sortedIds.length; i++) {
        testTrialIds.add(sortedIds[i]);
      }
    }
    const train = rows.filter((r) => !testTrialIds.has(r.trialId));
    const test = rows.filter((r) => testTrialIds.has(r.trialId));
    if (train.length > 0 && test.length > 0) {
      return {
        train,
        test,
        strategy: 'Trial-grouped holdout (zero within-trial leakage)',
      };
    }
  }

  // Fallback: Chronological block split within each trial (tail block as test)
  const byTrial = new Map<string, EngineeredGasRow[]>();
  for (const r of rows) {
    const list = byTrial.get(r.trialId) || [];
    list.push(r);
    byTrial.set(r.trialId, list);
  }
  const train: EngineeredGasRow[] = [];
  const test: EngineeredGasRow[] = [];
  for (const [, list] of byTrial.entries()) {
    const splitIdx = Math.max(1, Math.floor(list.length * (1 - testRatio)));
    train.push(...list.slice(0, splitIdx));
    test.push(...list.slice(splitIdx));
  }
  return {
    train,
    test,
    strategy: 'Chronological tail-block split per trial (collect >=2 trials/class for full trial holdout)',
  };
}
