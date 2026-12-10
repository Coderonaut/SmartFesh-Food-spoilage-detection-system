import React, { useEffect, useRef, useState } from 'react';
import { FusionTab } from './components/FusionTab';
import { GasMlTab } from './components/GasMlTab';
import { MonitorTab } from './components/MonitorTab';
import { RepoTab } from './components/RepoTab';
import { VisionTab } from './components/VisionTab';
import type {
  NavTab,
  PredictionResult,
  SerialReading,
  TrainedModelBundle,
  VisualSample,
} from './types';

const STORAGE_KEYS = {
  baseline: 'smartfresh_baseline_adc',
  gasModel: 'smartfresh_gas_model_v1',
  visionModel: 'smartfresh_vision_model_v1',
  checklist: 'smartfresh_phase_checklist_v1',
};

function loadJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('monitor');
  const [isConnected, setIsConnected] = useState(false);
  const [readings, setReadings] = useState<SerialReading[]>([]);
  const [baselineAdc, setBaselineAdc] = useState<number>(() =>
    loadJson<number>(STORAGE_KEYS.baseline, 180)
  );
  const [gasModel, setGasModel] = useState<TrainedModelBundle | null>(() =>
    loadJson<TrainedModelBundle | null>(STORAGE_KEYS.gasModel, null)
  );
  const [visionModel, setVisionModel] = useState<TrainedModelBundle | null>(() =>
    loadJson<TrainedModelBundle | null>(STORAGE_KEYS.visionModel, null)
  );
  const [latestGasPrediction, setLatestGasPrediction] =
    useState<PredictionResult | null>(null);
  const [latestVisionPrediction, setLatestVisionPrediction] =
    useState<PredictionResult | null>(null);
  const [autoSendToArduino, setAutoSendToArduino] = useState(false);
  const [visualSamples, setVisualSamples] = useState<VisualSample[]>([]);
  const [latestInspectedSample, setLatestInspectedSample] =
    useState<VisualSample | null>(null);
  const [completedSteps, setCompletedSteps] = useState<string[]>(() =>
    loadJson<string[]>(STORAGE_KEYS.checklist, [])
  );

  const serialWriterRef = useRef<WritableStreamDefaultWriter<Uint8Array> | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEYS.baseline, JSON.stringify(baselineAdc));
    } catch {
      // Ignore storage quota errors
    }
  }, [baselineAdc]);

  useEffect(() => {
    try {
      if (gasModel) {
        localStorage.setItem(STORAGE_KEYS.gasModel, JSON.stringify(gasModel));
      }
    } catch {
      // Ignore storage quota errors
    }
  }, [gasModel]);

  useEffect(() => {
    try {
      if (visionModel) {
        localStorage.setItem(STORAGE_KEYS.visionModel, JSON.stringify(visionModel));
      }
    } catch {
      // Ignore storage quota errors
    }
  }, [visionModel]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEYS.checklist, JSON.stringify(completedSteps));
    } catch {
      // Ignore storage quota errors
    }
  }, [completedSteps]);

  const handleToggleChecklistStep = (id: string) => {
    setCompletedSteps((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const navItems: Array<{ id: NavTab; label: string }> = [
    { id: 'monitor', label: 'Monitor' },
    { id: 'gas-ml', label: 'Gas ML' },
    { id: 'vision', label: 'Vision' },
    { id: 'fusion', label: 'Fusion' },
    { id: 'repo', label: 'Repo' },
  ];

  const latestReading = readings[readings.length - 1] || null;

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-slate-900">
      {/* Three-Zone Single-Row Top Bar Contract */}
      <header className="bg-white border-b border-slate-200 px-6 py-3.5">
        <div className="max-w-[1360px] mx-auto flex items-center justify-between gap-8">
          <button
            type="button"
            onClick={() => setActiveTab('monitor')}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            SmartFresh
          </button>

          <nav className="flex items-center gap-6 overflow-x-auto" aria-label="Primary">
            {navItems.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`py-1 text-sm font-medium whitespace-nowrap shrink-0 border-b-2 transition-colors ${
                    active
                      ? 'text-slate-900 border-cyan-700'
                      : 'text-slate-600 border-transparent hover:text-slate-900 hover:border-slate-300'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => setActiveTab('repo')}
              className="px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              Export Repo Files
            </button>
          </div>
        </div>
      </header>

      {/* Main Content Workspace */}
      <main className="flex-1 max-w-[1360px] w-full mx-auto px-6 py-6 space-y-6">
        {/* Quiet Unboxed Telemetry & Scientific Context Ribbon */}
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
          <div>
            <h1 className="text-xl font-semibold text-slate-900">
              Multimodal Food Freshness Monitoring Workbench
            </h1>
            <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
              <span>Science Fest 2026 Experimental Prototype</span>
              <span aria-hidden="true">·</span>
              <span>Eco-Sense &amp; The Circular Blueprint</span>
              <span aria-hidden="true">·</span>
              <span className="font-mono tabular-nums">Baseline: {baselineAdc} ADC</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs font-mono tabular-nums text-slate-600">
            <span>
              Serial: {isConnected ? '● Connected' : '○ Disconnected'}
            </span>
            <span aria-hidden="true">·</span>
            <span>
              Gas ML: {gasModel ? `${(gasModel.evaluation.accuracy * 100).toFixed(0)}% Acc` : 'Untrained'}
            </span>
            <span aria-hidden="true">·</span>
            <span>
              Vision ML: {visionModel ? `${(visionModel.evaluation.accuracy * 100).toFixed(0)}% Acc` : 'Untrained'}
            </span>
          </div>
        </div>

        {activeTab === 'monitor' && (
          <MonitorTab
            isConnected={isConnected}
            onConnectionChange={setIsConnected}
            readings={readings}
            onAppendReading={(r) => setReadings((prev) => [...prev, r])}
            onReplaceReadings={setReadings}
            baselineAdc={baselineAdc}
            onBaselineChange={setBaselineAdc}
            gasModel={gasModel}
            latestGasPrediction={latestGasPrediction}
            onUpdateGasPrediction={setLatestGasPrediction}
            autoSendToArduino={autoSendToArduino}
            onToggleAutoSend={setAutoSendToArduino}
            serialWriterRef={serialWriterRef}
          />
        )}

        {activeTab === 'gas-ml' && (
          <GasMlTab
            baselineAdc={baselineAdc}
            onBaselineChange={setBaselineAdc}
            gasModel={gasModel}
            onGasModelTrained={setGasModel}
          />
        )}

        {activeTab === 'vision' && (
          <VisionTab
            samples={visualSamples}
            onAddSamples={(newS) => setVisualSamples((prev) => [...prev, ...newS])}
            onClearSamples={() => {
              setVisualSamples([]);
              setLatestInspectedSample(null);
              setLatestVisionPrediction(null);
            }}
            onRemoveSample={(id) =>
              setVisualSamples((prev) => prev.filter((s) => s.id !== id))
            }
            visionModel={visionModel}
            onVisionModelTrained={setVisionModel}
            latestVisionPrediction={latestVisionPrediction}
            onUpdateVisionPrediction={setLatestVisionPrediction}
            latestInspectedSample={latestInspectedSample}
            onSelectInspectedSample={setLatestInspectedSample}
          />
        )}

        {activeTab === 'fusion' && (
          <FusionTab
            gasPrediction={latestGasPrediction}
            visionPrediction={latestVisionPrediction}
            gasModel={gasModel}
            visionModel={visionModel}
            latestReading={latestReading}
            baselineAdc={baselineAdc}
            onBaselineChange={setBaselineAdc}
            isConnected={isConnected}
            serialWriterRef={serialWriterRef}
          />
        )}

        {activeTab === 'repo' && (
          <RepoTab
            completedSteps={completedSteps}
            onToggleStep={handleToggleChecklistStep}
          />
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white px-6 py-4 text-xs text-slate-500">
        <div className="max-w-[1360px] mx-auto flex flex-wrap items-center justify-between gap-3">
          <span>
            SmartFresh · Experimental academic prototype. MQ135 VOC readings and visual ripeness do not verify microbial safety.
          </span>
          <span className="font-mono">Target Exhibition: Dec 16, 2026</span>
        </div>
      </footer>
    </div>
  );
}
