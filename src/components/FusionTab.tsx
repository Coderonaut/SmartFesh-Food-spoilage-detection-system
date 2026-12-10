import React, { useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2, RotateCcw, Send } from 'lucide-react';
import type { PredictionResult, SerialReading, TrainedModelBundle } from '../types';

interface FusionTabProps {
  gasPrediction: PredictionResult | null;
  visionPrediction: PredictionResult | null;
  gasModel: TrainedModelBundle | null;
  visionModel: TrainedModelBundle | null;
  latestReading: SerialReading | null;
  baselineAdc: number;
  onBaselineChange: (val: number) => void;
  isConnected: boolean;
  serialWriterRef: React.MutableRefObject<WritableStreamDefaultWriter<Uint8Array> | null>;
}

const STAGE_TO_CMD: Record<string, string> = {
  Fresh: 'F',
  Ripe: 'R',
  Overripe: 'R',
  Spoiled: 'S',
};

export const FusionTab: React.FC<FusionTabProps> = ({
  gasPrediction,
  visionPrediction,
  gasModel,
  visionModel,
  latestReading,
  baselineAdc,
  onBaselineChange,
  isConnected,
  serialWriterRef,
}) => {
  const [gasWeight, setGasWeight] = useState(0.55);
  const [syncMessage, setSyncMessage] = useState('');

  const fusionResult = useMemo(() => {
    if (!gasPrediction && !visionPrediction) return null;

    const allClasses = Array.from(
      new Set([
        ...Object.keys(gasPrediction?.probabilities || {}),
        ...Object.keys(visionPrediction?.probabilities || {}),
      ])
    ).sort();

    const fusedProbs: Record<string, number> = {};
    const gw = gasPrediction && visionPrediction ? gasWeight : gasPrediction ? 1 : 0;
    const vw = 1 - gw;

    for (const cls of allClasses) {
      const gp = gasPrediction?.probabilities[cls] ?? 0;
      const vp = visionPrediction?.probabilities[cls] ?? 0;
      fusedProbs[cls] = gw * gp + vw * vp;
    }

    let bestClass = allClasses[0] || 'Unknown';
    let bestProb = -1;
    for (const cls of allClasses) {
      if (fusedProbs[cls] > bestProb) {
        bestProb = fusedProbs[cls];
        bestClass = cls;
      }
    }

    let conflictStatus: 'agree' | 'disagree' | 'single' = 'single';
    let diagnostic = 'Operating on a single active modality.';
    if (gasPrediction && visionPrediction) {
      if (gasPrediction.predictedClass === visionPrediction.predictedClass) {
        conflictStatus = 'agree';
        diagnostic = `Cross-modality agreement: both Gas and Vision indicate "${bestClass}".`;
      } else {
        conflictStatus = 'disagree';
        diagnostic = `Modality conflict: Gas predicts "${gasPrediction.predictedClass}" while Vision predicts "${visionPrediction.predictedClass}". Verify chamber clean-air baseline and lighting.`;
      }
    }

    return {
      predictedClass: bestClass,
      confidence: bestProb,
      probabilities: fusedProbs,
      conflictStatus,
      diagnostic,
    };
  }, [gasPrediction, visionPrediction, gasWeight]);

  const sendFusedToArduino = async () => {
    if (!fusionResult || !serialWriterRef.current) return;
    const cmd = STAGE_TO_CMD[fusionResult.predictedClass] || 'L';
    try {
      const encoder = new TextEncoder();
      await serialWriterRef.current.write(encoder.encode(`${cmd}\n`));
      setSyncMessage(
        `Transmitted fused command "${cmd}" (${fusionResult.predictedClass}) to Arduino LCD/LEDs/Buzzer.`
      );
    } catch (err) {
      setSyncMessage(err instanceof Error ? err.message : 'Failed to write to Serial.');
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Modality Inputs & Weights */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-md p-5 space-y-5">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Phase 4: Multimodal Fusion Configuration
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Late-fusion combines Gas ML and Vision ML probability distributions rather than relying on a single sensor.
            </p>
          </div>

          <div className="space-y-2">
            <div className="flex justify-between text-xs font-mono tabular-nums text-slate-700">
              <span>Gas Weight: {(gasWeight * 100).toFixed(0)}%</span>
              <span>Vision Weight: {((1 - gasWeight) * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={gasWeight}
              onChange={(e) => setGasWeight(Number(e.target.value))}
              className="w-full accent-cyan-700"
            />
          </div>

          <div className="space-y-3 border-t border-slate-100 pt-4">
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-500">Gas Modality Status</span>
              <span className="font-mono text-slate-900">
                {gasPrediction
                  ? `${gasPrediction.predictedClass} (${(gasPrediction.confidence * 100).toFixed(1)}%)`
                  : gasModel
                  ? 'Awaiting reading'
                  : 'Model not trained'}
              </span>
            </div>
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-500">Vision Modality Status</span>
              <span className="font-mono text-slate-900">
                {visionPrediction
                  ? `${visionPrediction.predictedClass} (${(visionPrediction.confidence * 100).toFixed(1)}%)`
                  : visionModel
                  ? 'Awaiting frame'
                  : 'Model not trained'}
              </span>
            </div>
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-500">Active Clean-Air Baseline</span>
              <span className="font-mono text-slate-900 tabular-nums">{baselineAdc} ADC</span>
            </div>
          </div>

          <div className="flex flex-wrap gap-2 pt-2 border-t border-slate-100">
            <button
              type="button"
              onClick={() => {
                if (latestReading) {
                  onBaselineChange(Number(latestReading.rawAdc.toFixed(1)));
                  setSyncMessage(
                    `Exhibition ambient recalibrated to current room reading (${latestReading.rawAdc} ADC).`
                  );
                }
              }}
              disabled={!latestReading}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Recalibrate Room Air
            </button>

            <button
              type="button"
              onClick={sendFusedToArduino}
              disabled={!isConnected || !fusionResult}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:bg-slate-300 rounded-md transition-colors whitespace-nowrap"
            >
              <Send className="w-3.5 h-3.5" />
              Push Result to Arduino
            </button>
          </div>

          {syncMessage && (
            <p className="text-xs text-cyan-800 bg-cyan-50 border border-cyan-200 rounded px-3 py-2">
              {syncMessage}
            </p>
          )}
        </section>

        {/* Right: Fused Decision Output */}
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-md p-6 space-y-5">
          <h3 className="text-sm font-semibold text-slate-900">
            Unified Multimodal Assessment
          </h3>

          {fusionResult ? (
            <div className="space-y-5">
              <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-slate-200 pb-4">
                <div>
                  <div className="text-xs uppercase tracking-wider text-slate-400">
                    Fused Classification
                  </div>
                  <div className="mt-1 text-3xl font-bold text-slate-900">
                    {fusionResult.predictedClass}
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-xs uppercase tracking-wider text-slate-400">
                    Combined Confidence
                  </div>
                  <div className="mt-1 text-3xl font-mono font-bold text-cyan-800 tabular-nums">
                    {(fusionResult.confidence * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              <div
                className={`flex items-start gap-2.5 p-3 rounded border text-xs ${
                  fusionResult.conflictStatus === 'disagree'
                    ? 'bg-amber-50 border-amber-200 text-amber-900'
                    : 'bg-slate-50 border-slate-200 text-slate-700'
                }`}
              >
                {fusionResult.conflictStatus === 'disagree' ? (
                  <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                ) : (
                  <CheckCircle2 className="w-4 h-4 text-cyan-700 shrink-0 mt-0.5" />
                )}
                <span>{fusionResult.diagnostic}</span>
              </div>

              <div className="space-y-2.5">
                <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Class Probability Distribution
                </div>
                {Object.entries(fusionResult.probabilities)
                  .sort(([, a], [, b]) => b - a)
                  .map(([cls, prob]) => (
                    <div key={cls} className="space-y-1">
                      <div className="flex justify-between text-xs font-mono tabular-nums">
                        <span className="text-slate-800">{cls}</span>
                        <span className="text-slate-600">{(prob * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-2 bg-slate-100 rounded overflow-hidden">
                        <div
                          className="h-full bg-cyan-600"
                          style={{ width: `${Math.max(1, prob * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
              </div>
            </div>
          ) : (
            <div className="border border-dashed border-slate-300 rounded p-8 text-center text-xs text-slate-500">
              Train and run at least one modality (Gas ML or Vision) to view fused predictions and cross-modality diagnostics.
            </div>
          )}
        </section>
      </div>

      {/* Exhibition & Scientific Guardrails */}
      <section className="bg-white border border-slate-200 rounded-md p-6 grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="space-y-2">
          <h3 className="text-sm font-semibold text-slate-900">
            Science Fest 2026 Theme Alignment
          </h3>
          <p className="text-xs text-slate-600 leading-relaxed">
            <strong>Eco-Sense & The Circular Blueprint:</strong> Early detection of ripening acceleration and spoilage onset enables households and food distributors to prioritize consumption, redirect surplus produce before total decay, and compost unavoidable organic waste rather than sending methane-producing food to landfills.
          </p>
        </div>

        <div className="space-y-2">
          <h3 className="text-sm font-semibold text-slate-900">
            Scientific & Ethical Guardrails
          </h3>
          <ul className="text-xs text-slate-600 space-y-1.5 list-disc pl-4">
            <li>
              The <strong>MQ135</strong> is a broad-spectrum metal-oxide sensor sensitive to multiple VOCs, ambient airflow, temperature, and humidity—not a pathogen or microbial safety detector.
            </li>
            <li>
              Visual peel browning or spots reflect surface oxidation and ripening, not guaranteed microbiological safety.
            </li>
            <li>
              All classifiers in this workbench train exclusively on real documented trial data provided by the user.
            </li>
          </ul>
        </div>
      </section>
    </div>
  );
};
