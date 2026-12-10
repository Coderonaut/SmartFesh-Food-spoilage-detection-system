import React, { useMemo, useRef, useState } from 'react';
import {
  Activity,
  Download,
  Play,
  RotateCcw,
  Send,
  Square,
  Trash2,
  Upload,
  Usb,
} from 'lucide-react';
import { GAS_FEATURE_NAMES, computeLiveFeatures, gasRowToVector, parseGasCsvText } from '../ml/gasFeatures';
import { predictWithBundle } from '../ml/treeClassifier';
import type { PredictionResult, SerialReading, TrainedModelBundle } from '../types';
import { TimeSeriesChart } from './TimeSeriesChart';

interface WebSerialPort {
  open(options: { baudRate: number }): Promise<void>;
  close(): Promise<void>;
  readable: ReadableStream<Uint8Array> | null;
  writable: WritableStream<Uint8Array> | null;
}

interface MonitorTabProps {
  isConnected: boolean;
  onConnectionChange: (connected: boolean) => void;
  readings: SerialReading[];
  onAppendReading: (reading: SerialReading) => void;
  onReplaceReadings: (readings: SerialReading[]) => void;
  baselineAdc: number;
  onBaselineChange: (baseline: number) => void;
  gasModel: TrainedModelBundle | null;
  latestGasPrediction: PredictionResult | null;
  onUpdateGasPrediction: (pred: PredictionResult | null) => void;
  autoSendToArduino: boolean;
  onToggleAutoSend: (val: boolean) => void;
  serialWriterRef: React.MutableRefObject<WritableStreamDefaultWriter<Uint8Array> | null>;
}

const STAGE_TO_CMD: Record<string, string> = {
  Fresh: 'F',
  Ripe: 'R',
  Overripe: 'R',
  Spoiled: 'S',
};

export const MonitorTab: React.FC<MonitorTabProps> = ({
  isConnected,
  onConnectionChange,
  readings,
  onAppendReading,
  onReplaceReadings,
  baselineAdc,
  onBaselineChange,
  gasModel,
  latestGasPrediction,
  onUpdateGasPrediction,
  autoSendToArduino,
  onToggleAutoSend,
  serialWriterRef,
}) => {
  const [baudRate] = useState(9600);
  const [statusMessage, setStatusMessage] = useState<string>('');
  const [errorMessage, setErrorMessage] = useState<string>('');
  const [isRecording, setIsRecording] = useState(false);
  const [trialId, setTrialId] = useState('trial_01');
  const [trialLabel, setTrialLabel] = useState('Fresh');
  const [recordedRows, setRecordedRows] = useState<SerialReading[]>([]);
  const [serialLogLines, setSerialLogLines] = useState<string[]>([]);
  const [pasteInput, setPasteInput] = useState('');

  const portRef = useRef<WebSerialPort | null>(null);
  const readerRef = useRef<ReadableStreamDefaultReader<Uint8Array> | null>(null);
  const readingsRef = useRef<SerialReading[]>(readings);
  readingsRef.current = readings;
  const baselineRef = useRef<number>(baselineAdc);
  baselineRef.current = baselineAdc;
  const isRecordingRef = useRef<boolean>(isRecording);
  isRecordingRef.current = isRecording;

  const webSerialSupported =
    typeof navigator !== 'undefined' &&
    'serial' in navigator;

  const sendCommand = async (cmd: string) => {
    if (!serialWriterRef.current) {
      setErrorMessage('Arduino Serial write stream is not connected.');
      return;
    }
    try {
      const encoder = new TextEncoder();
      await serialWriterRef.current.write(encoder.encode(`${cmd}\n`));
      setStatusMessage(`Sent command "${cmd}" to Arduino UNO.`);
      setErrorMessage('');
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : 'Failed to send command over Serial.'
      );
    }
  };

  const processSerialLine = (line: string) => {
    const trimmed = line.trim();
    if (!trimmed) return;

    setSerialLogLines((prev) => [...prev.slice(-24), trimmed]);
    if (trimmed.toLowerCase().startsWith('timestamp_ms')) return;

    const parts = trimmed.split(',').map((p) => p.trim());
    let tsMs = Date.now();
    let rawAdc = NaN;
    let mode = 'SERIAL';

    if (parts.length === 1) {
      rawAdc = Number(parts[0]);
    } else if (parts.length >= 2) {
      const parsedTs = Number(parts[0]);
      if (!isNaN(parsedTs)) tsMs = parsedTs;
      rawAdc = Number(parts[1]);
      if (parts[2]) mode = parts[2];
    }

    if (isNaN(rawAdc) || rawAdc < 0 || rawAdc > 1023) return;

    const nextReading = computeLiveFeatures(
      readingsRef.current,
      tsMs,
      rawAdc,
      mode,
      baselineRef.current
    );
    onAppendReading(nextReading);

    if (isRecordingRef.current) {
      setRecordedRows((prev) => [...prev, nextReading]);
    }

    if (gasModel && mode.toUpperCase() !== 'WARMUP') {
      const vec = gasRowToVector(nextReading);
      const pred = predictWithBundle(gasModel, vec);
      onUpdateGasPrediction(pred);
      if (autoSendToArduino && serialWriterRef.current) {
        const cmd = STAGE_TO_CMD[pred.predictedClass] || 'L';
        const encoder = new TextEncoder();
        serialWriterRef.current.write(encoder.encode(`${cmd}\n`)).catch(() => {});
      }
    }
  };

  const connectSerial = async () => {
    setErrorMessage('');
    if (!webSerialSupported) {
      setErrorMessage(
        'Web Serial API requires Chrome or Edge on Desktop (Windows/macOS/Linux). Use CSV upload/paste below if viewing on mobile.'
      );
      return;
    }

    try {
      const serialNav = (
        navigator as unknown as {
          serial: { requestPort: () => Promise<WebSerialPort> };
        }
      ).serial;
      const port = await serialNav.requestPort();
      await port.open({ baudRate });
      portRef.current = port;

      if (port.writable) {
        serialWriterRef.current = port.writable.getWriter();
      }
      onConnectionChange(true);
      setStatusMessage(`Connected to Arduino UNO at ${baudRate} baud.`);

      if (port.readable) {
        const reader = port.readable.getReader();
        readerRef.current = reader;
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          if (value) {
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split(/\r?\n/);
            buffer = lines.pop() || '';
            for (const line of lines) {
              processSerialLine(line);
            }
          }
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to open Serial port.';
      if (!msg.toLowerCase().includes('no port selected')) {
        setErrorMessage(msg);
      }
      onConnectionChange(false);
    }
  };

  const disconnectSerial = async () => {
    try {
      if (readerRef.current) {
        await readerRef.current.cancel();
        readerRef.current.releaseLock();
        readerRef.current = null;
      }
      if (serialWriterRef.current) {
        serialWriterRef.current.releaseLock();
        serialWriterRef.current = null;
      }
      if (portRef.current) {
        await portRef.current.close();
        portRef.current = null;
      }
    } catch {
      // Ignore cleanup errors on physical unplug
    }
    onConnectionChange(false);
    setStatusMessage('Disconnected from Serial port.');
  };

  const calibrateFromRecent = () => {
    const nonWarmup = readings.filter((r) => r.mode.toUpperCase() !== 'WARMUP');
    const slice = (nonWarmup.length >= 5 ? nonWarmup : readings).slice(-15);
    if (slice.length === 0) {
      setErrorMessage('Collect at least 1 reading before calibrating ambient baseline.');
      return;
    }
    const mean = slice.reduce((s, r) => s + r.rawAdc, 0) / slice.length;
    onBaselineChange(Number(mean.toFixed(1)));
    setStatusMessage(`Ambient clean-air baseline calibrated to ${mean.toFixed(1)} ADC (n=${slice.length}).`);
    setErrorMessage('');
  };

  const handleLoadReplayCsv = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const parsed = parseGasCsvText(text, file.name.replace(/\.csv$/i, ''), 'Replay');
    if (parsed.length === 0) {
      setErrorMessage('No valid numeric gas rows found in the uploaded CSV.');
      return;
    }
    const built: SerialReading[] = [];
    for (const row of parsed) {
      built.push(
        computeLiveFeatures(built, row.timestampMs, row.rawAdc, row.mode, baselineAdc)
      );
    }
    onReplaceReadings(built);
    if (gasModel && built.length > 0) {
      const last = built[built.length - 1];
      onUpdateGasPrediction(predictWithBundle(gasModel, gasRowToVector(last)));
    }
    setStatusMessage(`Loaded ${built.length} real readings from ${file.name} for inspection/replay.`);
    setErrorMessage('');
    e.target.value = '';
  };

  const handleParsePastedMonitor = () => {
    const parsed = parseGasCsvText(pasteInput, trialId, trialLabel);
    if (parsed.length === 0) {
      setErrorMessage('Paste Arduino Serial Monitor CSV lines (timestamp_ms,raw_adc,mode).');
      return;
    }
    const built: SerialReading[] = [];
    for (const row of parsed) {
      built.push(
        computeLiveFeatures(built, row.timestampMs, row.rawAdc, row.mode, baselineAdc)
      );
    }
    onReplaceReadings(built);
    if (gasModel && built.length > 0) {
      const last = built[built.length - 1];
      onUpdateGasPrediction(predictWithBundle(gasModel, gasRowToVector(last)));
    }
    setStatusMessage(`Parsed ${built.length} Serial Monitor rows.`);
    setErrorMessage('');
  };

  const downloadRecordedCsv = () => {
    const sourceRows = recordedRows.length > 0 ? recordedRows : readings;
    if (sourceRows.length === 0) {
      setErrorMessage('No readings available to export.');
      return;
    }
    const header = 'iso_time,timestamp_ms,raw_adc,mode,trial_id,label\n';
    const body = sourceRows
      .map(
        (r) =>
          `${r.receivedAtIso},${r.timestampMs},${r.rawAdc},${r.mode},${trialId},${trialLabel}`
      )
      .join('\n');
    const blob = new Blob([header + body], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${trialId}_${trialLabel.toLowerCase()}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const latest = readings[readings.length - 1] || null;
  const chartPoints = useMemo(
    () =>
      readings.slice(-120).map((r, idx) => ({
        xLabel: `${Math.round(r.timestampMs / 1000)}s (#${idx + 1})`,
        rawAdc: r.rawAdc,
        rollingMean: r.rollingMean,
        mode: r.mode,
      })),
    [readings]
  );

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
      {/* Left Control & Telemetry Column */}
      <aside className="lg:col-span-4 space-y-5">
        <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              Hardware Serial Bridge
            </h2>
            <span className="text-xs font-mono text-slate-500">9600 baud</span>
          </div>

          <div className="flex flex-wrap gap-2">
            {!isConnected ? (
              <button
                type="button"
                onClick={connectSerial}
                className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap"
              >
                <Usb className="w-3.5 h-3.5" />
                Connect Arduino UNO
              </button>
            ) : (
              <button
                type="button"
                onClick={disconnectSerial}
                className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-rose-700 bg-rose-50 border border-rose-200 hover:bg-rose-100 rounded-md transition-colors whitespace-nowrap"
              >
                <Square className="w-3.5 h-3.5" />
                Disconnect Serial
              </button>
            )}

            <button
              type="button"
              onClick={calibrateFromRecent}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Calibrate Baseline
            </button>
          </div>

          <div className="grid grid-cols-2 gap-3 pt-2 border-t border-slate-100">
            <label className="block">
              <span className="text-xs text-slate-500">Clean-Air Baseline (ADC)</span>
              <input
                type="number"
                min={1}
                max={1023}
                step={1}
                value={baselineAdc}
                onChange={(e) => onBaselineChange(Math.max(1, Number(e.target.value) || 1))}
                className="mt-1 w-full px-3 py-1.5 text-sm font-mono tabular-nums bg-slate-50 border border-slate-200 rounded focus:outline-none focus:border-cyan-600"
              />
            </label>
            <div className="flex flex-col justify-end">
              <span className="text-xs text-slate-500">Web Serial Status</span>
              <span className="mt-1 py-1.5 text-xs font-mono text-slate-700">
                {webSerialSupported ? 'Browser Ready' : 'Unavailable (Use CSV)'}
              </span>
            </div>
          </div>

          {statusMessage && (
            <p className="text-xs text-cyan-800 bg-cyan-50 border border-cyan-200 rounded px-3 py-2">
              {statusMessage}
            </p>
          )}
          {errorMessage && (
            <p className="text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded px-3 py-2">
              {errorMessage}
            </p>
          )}
        </section>

        {/* Trial Recorder */}
        <section className="bg-white border border-slate-200 rounded-md p-5 space-y-3">
          <h2 className="text-sm font-semibold text-slate-900">Controlled Trial Logger</h2>
          <p className="text-xs text-slate-500">
            Tag your live session with a trial ID and ground-truth stage, then export CSV for Phase 1–2 ML training.
          </p>

          <div className="grid grid-cols-2 gap-3">
            <label className="block">
              <span className="text-xs text-slate-500">Trial ID</span>
              <input
                type="text"
                value={trialId}
                onChange={(e) => setTrialId(e.target.value)}
                className="mt-1 w-full px-2.5 py-1.5 text-xs font-mono bg-slate-50 border border-slate-200 rounded focus:outline-none focus:border-cyan-600"
              />
            </label>
            <label className="block">
              <span className="text-xs text-slate-500">Ground-Truth Stage</span>
              <select
                value={trialLabel}
                onChange={(e) => setTrialLabel(e.target.value)}
                className="mt-1 w-full px-2.5 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded focus:outline-none focus:border-cyan-600"
              >
                <option value="Baseline">Baseline (Empty Air)</option>
                <option value="Fresh">Fresh (Green / Firm)</option>
                <option value="Ripe">Ripe (Yellow)</option>
                <option value="Overripe">Overripe (Spotted)</option>
                <option value="Spoiled">Spoiled (Fermenting)</option>
              </select>
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-2 pt-1">
            {!isRecording ? (
              <button
                type="button"
                onClick={() => {
                  setRecordedRows([]);
                  setIsRecording(true);
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-cyan-700 hover:bg-cyan-800 rounded-md transition-colors whitespace-nowrap"
              >
                <Play className="w-3.5 h-3.5" />
                Start Recording
              </button>
            ) : (
              <button
                type="button"
                onClick={() => setIsRecording(false)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-amber-800 bg-amber-100 border border-amber-300 hover:bg-amber-200 rounded-md transition-colors whitespace-nowrap"
              >
                <Square className="w-3.5 h-3.5" />
                Stop ({recordedRows.length} rows)
              </button>
            )}

            <button
              type="button"
              onClick={downloadRecordedCsv}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              Export CSV
            </button>

            <button
              type="button"
              onClick={() => {
                onReplaceReadings([]);
                setRecordedRows([]);
                onUpdateGasPrediction(null);
              }}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs text-slate-600 hover:text-rose-700 rounded-md transition-colors whitespace-nowrap"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear
            </button>
          </div>
        </section>

        {/* Closed-Loop Hardware Commands */}
        <section className="bg-white border border-slate-200 rounded-md p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              Arduino Feedback Control
            </h2>
            <label className="inline-flex items-center gap-2 text-xs text-slate-600 cursor-pointer">
              <input
                type="checkbox"
                checked={autoSendToArduino}
                onChange={(e) => onToggleAutoSend(e.target.checked)}
                className="rounded border-slate-300 text-cyan-700 focus:ring-cyan-600"
              />
              Auto-sync ML
            </label>
          </div>
          <p className="text-xs text-slate-500">
            Transmit closed-loop commands over Serial to drive the LCD, Green/Red LEDs, and buzzer.
          </p>
          <div className="grid grid-cols-4 gap-2">
            {[
              { cmd: 'F', label: 'Fresh' },
              { cmd: 'R', label: 'Ripe' },
              { cmd: 'S', label: 'Spoiled' },
              { cmd: 'L', label: 'Local' },
            ].map((item) => (
              <button
                key={item.cmd}
                type="button"
                onClick={() => sendCommand(item.cmd)}
                className="inline-flex items-center justify-center gap-1 px-2 py-1.5 text-xs font-mono text-slate-700 bg-slate-50 border border-slate-200 hover:bg-slate-100 rounded transition-colors"
              >
                <Send className="w-3 h-3" />
                {item.cmd} · {item.label}
              </button>
            ))}
          </div>
        </section>
      </aside>

      {/* Main Telemetry Viewport */}
      <div className="lg:col-span-8 space-y-5">
        {/* Live Metric Strip */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="bg-white border border-slate-200 rounded-md p-4">
            <div className="text-xs uppercase tracking-wider text-slate-400">Raw MQ135</div>
            <div className="mt-1 text-2xl font-mono font-semibold text-slate-900 tabular-nums">
              {latest ? latest.rawAdc : '—'}
              <span className="text-xs font-normal text-slate-400 ml-1">ADC</span>
            </div>
            <div className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
              Mean10: {latest ? latest.rollingMean.toFixed(1) : '—'}
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-4">
            <div className="text-xs uppercase tracking-wider text-slate-400">Baseline Delta</div>
            <div className="mt-1 text-2xl font-mono font-semibold text-slate-900 tabular-nums">
              {latest ? `${latest.baselineDelta >= 0 ? '+' : ''}${latest.baselineDelta.toFixed(1)}` : '—'}
              <span className="text-xs font-normal text-slate-400 ml-1">ADC</span>
            </div>
            <div className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
              Ratio: {latest ? `${latest.baselineRatio.toFixed(2)}x` : '—'}
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-4">
            <div className="text-xs uppercase tracking-wider text-slate-400">Rate of Change</div>
            <div className="mt-1 text-2xl font-mono font-semibold text-slate-900 tabular-nums">
              {latest ? `${latest.slopePerSec >= 0 ? '+' : ''}${latest.slopePerSec.toFixed(2)}` : '—'}
              <span className="text-xs font-normal text-slate-400 ml-1">/s</span>
            </div>
            <div className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
              Std10: {latest ? latest.rollingStd.toFixed(2) : '—'}
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md p-4">
            <div className="text-xs uppercase tracking-wider text-slate-400">Gas ML State</div>
            <div className="mt-1 text-xl font-semibold text-slate-900 truncate">
              {latestGasPrediction ? latestGasPrediction.predictedClass : gasModel ? 'Waiting' : 'Untrained'}
            </div>
            <div className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
              {latestGasPrediction
                ? `Conf: ${(latestGasPrediction.confidence * 100).toFixed(1)}%`
                : 'Train model in Gas ML tab'}
            </div>
          </div>
        </div>

        {/* Time-Series Chart */}
        <TimeSeriesChart
          points={chartPoints}
          baselineAdc={baselineAdc}
          title="Live / Replayed MQ135 Gas Curve & Rolling Feature Stream"
        />

        {/* Replay / Serial Monitor Paste Fallback */}
        <section className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                CSV Replay & Serial Monitor Import
              </h3>
              <p className="text-xs text-slate-500">
                Load a recorded real trial CSV or paste lines copied from Arduino IDE Serial Monitor.
              </p>
            </div>
            <label className="inline-flex items-center gap-2 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md cursor-pointer transition-colors whitespace-nowrap">
              <Upload className="w-3.5 h-3.5" />
              Upload Replay CSV
              <input type="file" accept=".csv,.txt" onChange={handleLoadReplayCsv} className="hidden" />
            </label>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-2">
              <textarea
                rows={4}
                value={pasteInput}
                onChange={(e) => setPasteInput(e.target.value)}
                placeholder={'timestamp_ms,raw_adc,mode\n31000,184,LOCAL\n32000,186,LOCAL'}
                className="w-full p-2.5 text-xs font-mono bg-slate-50 border border-slate-200 rounded focus:outline-none focus:border-cyan-600"
              />
              <button
                type="button"
                onClick={handleParsePastedMonitor}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors"
              >
                <Activity className="w-3.5 h-3.5" />
                Load Pasted Readings
              </button>
            </div>

            <div className="bg-slate-950 text-slate-200 rounded p-3 font-mono text-[11px] h-32 overflow-y-auto tabular-nums">
              <div className="text-slate-400 mb-1">Serial Stream Log ({GAS_FEATURE_NAMES.length} engineered features active)</div>
              {serialLogLines.length === 0 ? (
                <div className="text-slate-500">Waiting for incoming lines...</div>
              ) : (
                serialLogLines.map((l, idx) => <div key={idx}>{l}</div>)
              )}
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
