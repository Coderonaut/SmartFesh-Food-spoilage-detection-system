import React, { useMemo, useState } from 'react';
import { Cpu, FileSpreadsheet, Trash2, Upload } from 'lucide-react';
import {
  GAS_FEATURE_NAMES,
  engineerGasDataset,
  gasRowToVector,
  parseGasCsvText,
  splitGasDataTrialAware,
} from '../ml/gasFeatures';
import { trainClassifierBundle } from '../ml/treeClassifier';
import type { GasTrialRow, TrainedModelBundle } from '../types';
import { TimeSeriesChart } from './TimeSeriesChart';

interface GasMlTabProps {
  baselineAdc: number;
  onBaselineChange: (val: number) => void;
  gasModel: TrainedModelBundle | null;
  onGasModelTrained: (bundle: TrainedModelBundle) => void;
}

export const GasMlTab: React.FC<GasMlTabProps> = ({
  baselineAdc,
  onBaselineChange,
  gasModel,
  onGasModelTrained,
}) => {
  const [trialRows, setTrialRows] = useState<GasTrialRow[]>([]);
  const [pendingLabel, setPendingLabel] = useState('Fresh');
  const [algorithm, setAlgorithm] = useState<'decision_tree' | 'random_forest'>('random_forest');
  const [maxDepth, setMaxDepth] = useState(5);
  const [excludeWarmup, setExcludeWarmup] = useState(true);
  const [selectedTrialView, setSelectedTrialView] = useState<string>('ALL');
  const [errorMsg, setErrorMsg] = useState('');
  const [infoMsg, setInfoMsg] = useState('');

  const handleUploadFiles = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;

    const added: GasTrialRow[] = [];
    for (const file of Array.from(files)) {
      const text = await file.text();
      const baseName = file.name.replace(/\.csv$/i, '');
      // Infer stage from filename if present (e.g. trial_02_fresh.csv), else use selected pendingLabel
      let inferredLabel = pendingLabel;
      const lower = baseName.toLowerCase();
      if (lower.includes('baseline') || lower.includes('ambient')) inferredLabel = 'Baseline';
      else if (lower.includes('spoiled') || lower.includes('rotten')) inferredLabel = 'Spoiled';
      else if (lower.includes('overripe')) inferredLabel = 'Overripe';
      else if (lower.includes('ripe')) inferredLabel = 'Ripe';
      else if (lower.includes('fresh')) inferredLabel = 'Fresh';

      const rows = parseGasCsvText(text, baseName, inferredLabel);
      added.push(...rows);
    }

    if (added.length === 0) {
      setErrorMsg('No valid gas readings found in uploaded CSV file(s).');
      return;
    }

    const updated = [...trialRows, ...added];
    setTrialRows(updated);

    // If baseline rows were included, compute ambient baseline automatically
    const baselineVals = updated.filter((r) => r.label.toLowerCase() === 'baseline');
    if (baselineVals.length > 0) {
      const meanBase =
        baselineVals.reduce((s, r) => s + r.rawAdc, 0) / baselineVals.length;
      onBaselineChange(Number(meanBase.toFixed(1)));
    }

    setInfoMsg(`Added ${added.length} rows across ${files.length} file(s).`);
    setErrorMsg('');
    e.target.value = '';
  };

  const trialSummary = useMemo(() => {
    const map = new Map<
      string,
      { trialId: string; label: string; count: number; meanAdc: number; warmupCount: number }
    >();
    for (const r of trialRows) {
      const cur = map.get(r.trialId) || {
        trialId: r.trialId,
        label: r.label,
        count: 0,
        meanAdc: 0,
        warmupCount: 0,
      };
      cur.meanAdc = (cur.meanAdc * cur.count + r.rawAdc) / (cur.count + 1);
      cur.count += 1;
      if (r.mode.toUpperCase() === 'WARMUP') cur.warmupCount += 1;
      map.set(r.trialId, cur);
    }
    return Array.from(map.values());
  }, [trialRows]);

  const supervisedRows = useMemo(
    () => trialRows.filter((r) => r.label.toLowerCase() !== 'baseline'),
    [trialRows]
  );

  const engineeredRows = useMemo(
    () => engineerGasDataset(supervisedRows, baselineAdc, excludeWarmup, 10),
    [supervisedRows, baselineAdc, excludeWarmup]
  );

  const edaChartPoints = useMemo(() => {
    const filtered =
      selectedTrialView === 'ALL'
        ? engineeredRows
        : engineeredRows.filter((r) => r.trialId === selectedTrialView);
    return filtered.slice(0, 300).map((r, idx) => ({
      xLabel: `${r.trialId} · ${Math.round(r.timestampMs / 1000)}s (#${idx + 1})`,
      rawAdc: r.rawAdc,
      rollingMean: r.rollingMean,
      mode: r.label,
    }));
  }, [engineeredRows, selectedTrialView]);

  const handleTrain = () => {
    setErrorMsg('');
    const classes = Array.from(new Set(engineeredRows.map((r) => r.label)));
    if (classes.length < 2) {
      setErrorMsg(
        'Upload at least 2 distinct freshness stage classes (e.g., Fresh and Spoiled) to train a classifier.'
      );
      return;
    }

    const { train, test, strategy } = splitGasDataTrialAware(engineeredRows, 0.25);
    if (train.length < 4 || test.length < 2) {
      setErrorMsg('Need more samples across trials to split into train and test sets.');
      return;
    }

    const XTrain = train.map(gasRowToVector);
    const yTrain = train.map((r) => r.label);
    const XTest = test.map(gasRowToVector);
    const yTest = test.map((r) => r.label);

    const bundle = trainClassifierBundle({
      modality: 'gas',
      algorithm,
      featureNames: GAS_FEATURE_NAMES,
      XTrain,
      yTrain,
      XTest,
      yTest,
      splitStrategy: strategy,
      maxDepth,
      nEstimators: algorithm === 'random_forest' ? 30 : 1,
      baselineAdc,
    });

    onGasModelTrained(bundle);
    setInfoMsg(
      `Trained ${algorithm === 'random_forest' ? 'Random Forest' : 'Decision Tree'} on ${train.length} samples; evaluated on ${test.length} held-out samples.`
    );
  };

  return (
    <div className="space-y-6">
      {/* Top Dataset & Training Control Bar */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Phase 1 & 2: Real Gas Trial Dataset
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Upload real CSV files exported from the Monitor tab or <code className="font-mono">serial_logger.py</code>. Filename keywords like <code className="font-mono">fresh</code>, <code className="font-mono">ripe</code>, <code className="font-mono">spoiled</code>, or <code className="font-mono">baseline</code> auto-assign labels.
            </p>
          </div>

          <div className="flex flex-wrap items-end gap-3">
            <label className="block flex-1 min-w-[140px]">
              <span className="text-xs text-slate-500">Fallback Label for Next Upload</span>
              <select
                value={pendingLabel}
                onChange={(e) => setPendingLabel(e.target.value)}
                className="mt-1 w-full px-2.5 py-2 text-xs bg-slate-50 border border-slate-200 rounded focus:outline-none focus:border-cyan-600"
              >
                <option value="Baseline">Baseline (Empty Air)</option>
                <option value="Fresh">Fresh</option>
                <option value="Ripe">Ripe</option>
                <option value="Overripe">Overripe</option>
                <option value="Spoiled">Spoiled</option>
              </select>
            </label>

            <label className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md cursor-pointer transition-colors whitespace-nowrap">
              <Upload className="w-3.5 h-3.5" />
              Upload Trial CSVs
              <input
                type="file"
                multiple
                accept=".csv,.txt"
                onChange={handleUploadFiles}
                className="hidden"
              />
            </label>

            {trialRows.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setTrialRows([]);
                  setInfoMsg('');
                }}
                className="inline-flex items-center gap-1 px-3 py-2 text-xs text-slate-600 hover:text-rose-700 border border-slate-200 rounded-md"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Reset
              </button>
            )}
          </div>

          {/* Trial Inventory Table */}
          {trialSummary.length > 0 ? (
            <div className="border border-slate-200 rounded overflow-hidden">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                  <tr>
                    <th className="px-3 py-2 font-medium">Trial ID</th>
                    <th className="px-3 py-2 font-medium">Stage</th>
                    <th className="px-3 py-2 font-medium text-right">Rows</th>
                    <th className="px-3 py-2 font-medium text-right">Mean ADC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {trialSummary.map((t) => (
                    <tr key={t.trialId} className="hover:bg-slate-50">
                      <td className="px-3 py-2 text-slate-800 font-sans">{t.trialId}</td>
                      <td className="px-3 py-2 text-slate-700 font-sans">{t.label}</td>
                      <td className="px-3 py-2 text-right text-slate-600">{t.count}</td>
                      <td className="px-3 py-2 text-right text-slate-900">
                        {t.meanAdc.toFixed(1)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="border border-dashed border-slate-300 rounded p-4 text-xs text-slate-500 flex items-center gap-3">
              <FileSpreadsheet className="w-5 h-5 text-slate-400 shrink-0" />
              <span>
                No trial CSVs loaded. Record real trials in Monitor tab (e.g., ambient air, fresh banana, overripe banana) and upload them here.
              </span>
            </div>
          )}
        </section>

        {/* Feature Engineering & Training Controls */}
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900">
              Model Configuration & Leak-Free Split
            </h2>
            <span className="text-xs font-mono text-slate-500 tabular-nums">
              Engineered Samples: {engineeredRows.length}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <label className="block">
              <span className="text-xs text-slate-500">Algorithm</span>
              <select
                value={algorithm}
                onChange={(e) =>
                  setAlgorithm(e.target.value as 'decision_tree' | 'random_forest')
                }
                className="mt-1 w-full px-2.5 py-2 text-xs bg-slate-50 border border-slate-200 rounded focus:outline-none focus:border-cyan-600"
              >
                <option value="decision_tree">Decision Tree (Interpretable)</option>
                <option value="random_forest">Random Forest (Ensemble)</option>
              </select>
            </label>

            <label className="block">
              <span className="text-xs text-slate-500">Max Tree Depth ({maxDepth})</span>
              <input
                type="range"
                min={2}
                max={8}
                value={maxDepth}
                onChange={(e) => setMaxDepth(Number(e.target.value))}
                className="mt-2.5 w-full accent-cyan-700"
              />
            </label>

            <label className="flex items-center gap-2 pt-5 text-xs text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={excludeWarmup}
                onChange={(e) => setExcludeWarmup(e.target.checked)}
                className="rounded border-slate-300 text-cyan-700"
              />
              Exclude WARMUP rows
            </label>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded p-3 text-xs text-slate-600">
            <span className="font-semibold text-slate-800">Engineered Features:</span>{' '}
            <span className="font-mono">{GAS_FEATURE_NAMES.join(', ')}</span>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <p className="text-xs text-slate-500">
              Uses trial-grouped holdout when 2+ trials/class exist, otherwise chronological tail-block splitting to avoid time-series leakage.
            </p>
            <button
              type="button"
              onClick={handleTrain}
              disabled={engineeredRows.length < 6}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-cyan-700 hover:bg-cyan-800 disabled:bg-slate-300 disabled:cursor-not-allowed rounded-md transition-colors whitespace-nowrap"
            >
              <Cpu className="w-3.5 h-3.5" />
              Train Gas Classifier
            </button>
          </div>

          {infoMsg && (
            <p className="text-xs text-cyan-800 bg-cyan-50 border border-cyan-200 rounded px-3 py-2">
              {infoMsg}
            </p>
          )}
          {errorMsg && (
            <p className="text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded px-3 py-2">
              {errorMsg}
            </p>
          )}
        </section>
      </div>

      {/* Phase 1 EDA Plot */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-sm font-semibold text-slate-900">
            Phase 1 Exploratory Data Analysis (Gas Curves)
          </h3>
          {trialSummary.length > 0 && (
            <select
              value={selectedTrialView}
              onChange={(e) => setSelectedTrialView(e.target.value)}
              className="px-3 py-1.5 text-xs bg-white border border-slate-200 rounded focus:outline-none focus:border-cyan-600"
            >
              <option value="ALL">All Supervised Trials</option>
              {trialSummary
                .filter((t) => t.label.toLowerCase() !== 'baseline')
                .map((t) => (
                  <option key={t.trialId} value={t.trialId}>
                    {t.trialId} ({t.label})
                  </option>
                ))}
            </select>
          )}
        </div>
        <TimeSeriesChart
          points={edaChartPoints}
          baselineAdc={baselineAdc}
          title="Supervised Trial Gas Profile (Raw vs. 10-Sample Rolling Mean)"
        />
      </div>

      {/* Model Evaluation Results */}
      {gasModel && (
        <section className="bg-white border border-slate-200 rounded-md p-6 space-y-6">
          <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-slate-200 pb-4">
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                Gas Model Evaluation ({gasModel.algorithm === 'random_forest' ? 'Random Forest' : 'Decision Tree'})
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                {gasModel.evaluation.splitStrategy} · Train n={gasModel.evaluation.trainCount} · Test n={gasModel.evaluation.testCount}
              </p>
            </div>
            <div className="text-right">
              <div className="text-xs uppercase tracking-wider text-slate-400">Held-Out Accuracy</div>
              <div className="text-2xl font-mono font-bold text-slate-900 tabular-nums">
                {(gasModel.evaluation.accuracy * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Confusion Matrix */}
            <div className="space-y-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Confusion Matrix (Rows=True, Cols=Pred)
              </h4>
              <div className="overflow-x-auto border border-slate-200 rounded">
                <table className="w-full text-xs font-mono tabular-nums text-center">
                  <thead className="bg-slate-50 border-b border-slate-200">
                    <tr>
                      <th className="p-2 text-left text-slate-500 font-sans">True \ Pred</th>
                      {gasModel.evaluation.classes.map((c) => (
                        <th key={c} className="p-2 text-slate-700 font-sans">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {gasModel.evaluation.confusionMatrix.map((row, rIdx) => (
                      <tr key={gasModel.evaluation.classes[rIdx]}>
                        <td className="p-2 text-left font-medium text-slate-700 bg-slate-50 font-sans">
                          {gasModel.evaluation.classes[rIdx]}
                        </td>
                        {row.map((val, cIdx) => (
                          <td
                            key={cIdx}
                            className={`p-2 ${
                              rIdx === cIdx && val > 0
                                ? 'bg-cyan-50 text-cyan-900 font-semibold'
                                : val > 0
                                ? 'bg-rose-50 text-rose-800'
                                : 'text-slate-400'
                            }`}
                          >
                            {val}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Feature Importances */}
            <div className="space-y-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Feature Importances (Gini Reduction)
              </h4>
              <div className="space-y-2.5">
                {gasModel.evaluation.featureImportances.map((fi) => (
                  <div key={fi.feature} className="space-y-1">
                    <div className="flex justify-between text-xs font-mono tabular-nums">
                      <span className="text-slate-700">{fi.feature}</span>
                      <span className="text-slate-500">{(fi.importance * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-1.5 bg-slate-100 rounded overflow-hidden">
                      <div
                        className="h-full bg-cyan-600"
                        style={{ width: `${Math.max(2, fi.importance * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Explainable Rules */}
            <div className="space-y-2">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Extracted Decision Rules (Tree #1)
              </h4>
              <div className="bg-slate-50 border border-slate-200 rounded p-3 text-[11px] font-mono text-slate-700 space-y-1.5 max-h-56 overflow-y-auto">
                {gasModel.evaluation.rulesPreview.map((rule, i) => (
                  <div key={i} className="leading-relaxed">
                    {rule}
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
};
