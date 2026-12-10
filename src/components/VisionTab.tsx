import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Camera, Cpu, ImagePlus, Square, Trash2 } from 'lucide-react';
import { predictWithBundle, trainClassifierBundle } from '../ml/treeClassifier';
import {
  VISION_FEATURE_NAMES,
  analyzeCanvasSource,
  loadImageFile,
  visionFeaturesToVector,
} from '../ml/visionProcessor';
import type { PredictionResult, TrainedModelBundle, VisualSample } from '../types';

interface VisionTabProps {
  samples: VisualSample[];
  onAddSamples: (newSamples: VisualSample[]) => void;
  onClearSamples: () => void;
  onRemoveSample: (id: string) => void;
  visionModel: TrainedModelBundle | null;
  onVisionModelTrained: (bundle: TrainedModelBundle) => void;
  latestVisionPrediction: PredictionResult | null;
  onUpdateVisionPrediction: (pred: PredictionResult | null) => void;
  latestInspectedSample: VisualSample | null;
  onSelectInspectedSample: (sample: VisualSample | null) => void;
}

export const VisionTab: React.FC<VisionTabProps> = ({
  samples,
  onAddSamples,
  onClearSamples,
  onRemoveSample,
  visionModel,
  onVisionModelTrained,
  latestVisionPrediction,
  onUpdateVisionPrediction,
  latestInspectedSample,
  onSelectInspectedSample,
}) => {
  const [uploadLabel, setUploadLabel] = useState('Fresh');
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const [trainError, setTrainError] = useState('');
  const [trainInfo, setTrainInfo] = useState('');
  const [algorithm, setAlgorithm] = useState<'decision_tree' | 'random_forest'>('random_forest');

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  const startWebcam = async () => {
    setCameraError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraActive(true);
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? err.message
          : 'Could not access camera. Check browser permissions or upload images directly.'
      );
    }
  };

  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  };

  const captureFromWebcam = (addToDataset: boolean) => {
    if (!videoRef.current || !cameraActive) return;
    try {
      const res = analyzeCanvasSource(videoRef.current);
      const sample: VisualSample = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        name: `webcam_${new Date().toLocaleTimeString().replace(/:/g, '-')}.jpg`,
        label: uploadLabel,
        source: 'webcam',
        previewUrl: res.previewUrl,
        maskPreviewUrl: res.maskPreviewUrl,
        features: res.features,
        capturedAtIso: new Date().toISOString(),
      };
      onSelectInspectedSample(sample);

      if (addToDataset) {
        onAddSamples([sample]);
      }

      if (visionModel) {
        const pred = predictWithBundle(visionModel, visionFeaturesToVector(sample.features));
        onUpdateVisionPrediction(pred);
      }
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : 'Failed to process webcam frame.');
    }
  };

  const handleBatchUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;

    setTrainError('');
    const created: VisualSample[] = [];
    for (const file of Array.from(files)) {
      try {
        const img = await loadImageFile(file);
        const res = analyzeCanvasSource(img);
        created.push({
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          name: file.name,
          label: uploadLabel,
          source: 'upload',
          previewUrl: res.previewUrl,
          maskPreviewUrl: res.maskPreviewUrl,
          features: res.features,
          capturedAtIso: new Date().toISOString(),
        });
      } catch {
        // Skip unreadable image file
      }
    }

    if (created.length > 0) {
      onAddSamples(created);
      const last = created[created.length - 1];
      onSelectInspectedSample(last);
      if (visionModel) {
        onUpdateVisionPrediction(
          predictWithBundle(visionModel, visionFeaturesToVector(last.features))
        );
      }
      setTrainInfo(`Extracted HSV & texture features from ${created.length} image(s) under label "${uploadLabel}".`);
    }
    e.target.value = '';
  };

  const classCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const s of samples) {
      counts[s.label] = (counts[s.label] || 0) + 1;
    }
    return Object.entries(counts).sort(([a], [b]) => a.localeCompare(b));
  }, [samples]);

  const handleTrainVision = () => {
    setTrainError('');
    if (classCounts.length < 2) {
      setTrainError('Upload or capture labeled images for at least 2 distinct stages (e.g., Fresh and Spoiled).');
      return;
    }

    // Stratified 80/20 split
    const trainSamples: VisualSample[] = [];
    const testSamples: VisualSample[] = [];
    const byClass = new Map<string, VisualSample[]>();
    for (const s of samples) {
      const list = byClass.get(s.label) || [];
      list.push(s);
      byClass.set(s.label, list);
    }

    for (const [, list] of byClass.entries()) {
      if (list.length < 2) {
        setTrainError('Each class needs at least 2 images so both train and test splits receive samples.');
        return;
      }
      const testCount = Math.max(1, Math.round(list.length * 0.2));
      testSamples.push(...list.slice(0, testCount));
      trainSamples.push(...list.slice(testCount));
    }

    const bundle = trainClassifierBundle({
      modality: 'vision',
      algorithm,
      featureNames: VISION_FEATURE_NAMES,
      XTrain: trainSamples.map((s) => visionFeaturesToVector(s.features)),
      yTrain: trainSamples.map((s) => s.label),
      XTest: testSamples.map((s) => visionFeaturesToVector(s.features)),
      yTest: testSamples.map((s) => s.label),
      splitStrategy: 'Stratified 80/20 image split',
      maxDepth: 5,
      nEstimators: algorithm === 'random_forest' ? 35 : 1,
    });

    onVisionModelTrained(bundle);
    if (latestInspectedSample) {
      onUpdateVisionPrediction(
        predictWithBundle(bundle, visionFeaturesToVector(latestInspectedSample.features))
      );
    }
    setTrainInfo(
      `Trained Vision ${algorithm === 'random_forest' ? 'Random Forest' : 'Decision Tree'} (${trainSamples.length} train / ${testSamples.length} test).`
    );
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Webcam & Image Ingestion */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-md p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              Phase 3: Webcam & FreshGuard-AI Image Input
            </h2>
            <span className="text-xs font-mono text-slate-500">224×224 · Center 70%</span>
          </div>

          <div className="aspect-[4/3] bg-slate-950 rounded overflow-hidden border border-slate-200 flex items-center justify-center relative">
            <video
              ref={videoRef}
              playsInline
              muted
              className={`w-full h-full object-cover ${cameraActive ? 'block' : 'hidden'}`}
            />
            {!cameraActive && (
              <div className="text-center px-4 text-xs text-slate-400">
                Webcam inactive. Start camera for live inspection or upload banana photos from your <span className="font-mono text-slate-300">FreshGuard-AI</span> folder.
              </div>
            )}
            {cameraActive && (
              <div className="pointer-events-none absolute inset-[15%] border border-dashed border-cyan-400/80" />
            )}
          </div>

          <div className="grid grid-cols-2 gap-3">
            <label className="block">
              <span className="text-xs text-slate-500">Sample Stage Label</span>
              <select
                value={uploadLabel}
                onChange={(e) => setUploadLabel(e.target.value)}
                className="mt-1 w-full px-2.5 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded focus:outline-none focus:border-cyan-600"
              >
                <option value="Fresh">Fresh</option>
                <option value="Ripe">Ripe</option>
                <option value="Overripe">Overripe</option>
                <option value="Spoiled">Spoiled</option>
              </select>
            </label>

            <div className="flex items-end">
              <label className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md cursor-pointer transition-colors whitespace-nowrap">
                <ImagePlus className="w-3.5 h-3.5" />
                Upload Photos
                <input
                  type="file"
                  multiple
                  accept="image/*"
                  onChange={handleBatchUpload}
                  className="hidden"
                />
              </label>
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            {!cameraActive ? (
              <button
                type="button"
                onClick={startWebcam}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap"
              >
                <Camera className="w-3.5 h-3.5" />
                Start Webcam
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={() => captureFromWebcam(false)}
                  className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-white bg-cyan-700 hover:bg-cyan-800 rounded-md transition-colors whitespace-nowrap"
                >
                  <Camera className="w-3.5 h-3.5" />
                  Analyze Frame
                </button>
                <button
                  type="button"
                  onClick={() => captureFromWebcam(true)}
                  className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap"
                >
                  Save to Dataset
                </button>
                <button
                  type="button"
                  onClick={stopWebcam}
                  className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-rose-700 bg-rose-50 border border-rose-200 rounded-md transition-colors whitespace-nowrap"
                >
                  <Square className="w-3.5 h-3.5" />
                  Stop
                </button>
              </>
            )}
          </div>

          {cameraError && (
            <p className="text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded px-3 py-2">
              {cameraError}
            </p>
          )}
        </section>

        {/* Right: HSV Mask Inspection + Dataset & Training */}
        <section className="lg:col-span-7 space-y-5">
          {/* Active Frame Inspection */}
          <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-900">
                HSV Color Segmentation & Feature Extraction
              </h3>
              {latestVisionPrediction && (
                <div className="text-xs font-mono text-cyan-800 bg-cyan-50 border border-cyan-200 px-2.5 py-1 rounded tabular-nums">
                  Vision Pred: {latestVisionPrediction.predictedClass} ({(latestVisionPrediction.confidence * 100).toFixed(1)}%)
                </div>
              )}
            </div>

            {latestInspectedSample ? (
              <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
                <div className="md:col-span-3 space-y-1">
                  <img
                    src={latestInspectedSample.previewUrl}
                    alt={latestInspectedSample.name}
                    referrerPolicy="no-referrer"
                    className="w-full aspect-square object-cover rounded border border-slate-200"
                  />
                  <div className="text-[11px] font-mono text-slate-500 truncate">
                    Center Crop ({latestInspectedSample.label})
                  </div>
                </div>
                <div className="md:col-span-3 space-y-1">
                  <img
                    src={latestInspectedSample.maskPreviewUrl}
                    alt="HSV Segmentation Mask"
                    referrerPolicy="no-referrer"
                    className="w-full aspect-square object-cover rounded border border-slate-200"
                  />
                  <div className="text-[11px] font-mono text-slate-500 truncate">
                    HSV Mask (G/Y/Br/Dark)
                  </div>
                </div>
                <div className="md:col-span-6 grid grid-cols-2 gap-x-4 gap-y-2 text-xs font-mono tabular-nums bg-slate-50 border border-slate-200 rounded p-3">
                  <div>Green: {(latestInspectedSample.features.greenRatio * 100).toFixed(1)}%</div>
                  <div>Yellow: {(latestInspectedSample.features.yellowRatio * 100).toFixed(1)}%</div>
                  <div>Brown: {(latestInspectedSample.features.brownRatio * 100).toFixed(1)}%</div>
                  <div>Dark Spot: {(latestInspectedSample.features.darkRatio * 100).toFixed(1)}%</div>
                  <div>Mean H: {latestInspectedSample.features.meanH.toFixed(1)}</div>
                  <div>Mean S: {latestInspectedSample.features.meanS.toFixed(1)}</div>
                  <div>Mean V: {latestInspectedSample.features.meanV.toFixed(1)}</div>
                  <div>Texture Var: {latestInspectedSample.features.textureVar.toFixed(0)}</div>
                </div>
              </div>
            ) : (
              <div className="border border-dashed border-slate-300 rounded p-6 text-center text-xs text-slate-500">
                Upload images or analyze a webcam frame to inspect OpenCV-equivalent HSV color masks (Green, Yellow, Brown, Dark Spots) and Laplacian texture variance.
              </div>
            )}
          </div>

          {/* Dataset Summary & Classifier Trainer */}
          <div className="bg-white border border-slate-200 rounded-md p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Visual Classifier Training ({samples.length} images)
                </h3>
                <p className="text-xs text-slate-500">
                  {classCounts.length > 0
                    ? classCounts.map(([cls, cnt]) => `${cls}: ${cnt}`).join(' · ')
                    : 'No labeled images stored yet'}
                </p>
              </div>
              <div className="flex items-center gap-2">
                <select
                  value={algorithm}
                  onChange={(e) =>
                    setAlgorithm(e.target.value as 'decision_tree' | 'random_forest')
                  }
                  className="px-2.5 py-1.5 text-xs bg-slate-50 border border-slate-200 rounded"
                >
                  <option value="random_forest">Random Forest</option>
                  <option value="decision_tree">Decision Tree</option>
                </select>
                <button
                  type="button"
                  onClick={handleTrainVision}
                  disabled={samples.length < 4}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-cyan-700 hover:bg-cyan-800 disabled:bg-slate-300 disabled:cursor-not-allowed rounded-md transition-colors whitespace-nowrap"
                >
                  <Cpu className="w-3.5 h-3.5" />
                  Train Vision Model
                </button>
                {samples.length > 0 && (
                  <button
                    type="button"
                    onClick={onClearSamples}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs text-slate-600 hover:text-rose-700 border border-slate-200 rounded-md"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Clear
                  </button>
                )}
              </div>
            </div>

            {trainInfo && (
              <p className="text-xs text-cyan-800 bg-cyan-50 border border-cyan-200 rounded px-3 py-2">
                {trainInfo}
              </p>
            )}
            {trainError && (
              <p className="text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded px-3 py-2">
                {trainError}
              </p>
            )}

            {samples.length > 0 && (
              <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 max-h-44 overflow-y-auto pt-1">
                {samples.map((s) => (
                  <div
                    key={s.id}
                    className="group relative border border-slate-200 rounded overflow-hidden bg-slate-50 cursor-pointer"
                    onClick={() => {
                      onSelectInspectedSample(s);
                      if (visionModel) {
                        onUpdateVisionPrediction(
                          predictWithBundle(visionModel, visionFeaturesToVector(s.features))
                        );
                      }
                    }}
                  >
                    <img
                      src={s.previewUrl}
                      alt={s.name}
                      referrerPolicy="no-referrer"
                      className="w-full aspect-square object-cover"
                    />
                    <div className="px-1.5 py-1 text-[10px] font-mono text-slate-700 truncate">
                      {s.label}
                    </div>
                    <button
                      type="button"
                      onClick={(ev) => {
                        ev.stopPropagation();
                        onRemoveSample(s.id);
                      }}
                      className="hidden group-hover:flex absolute top-1 right-1 w-5 h-5 items-center justify-center bg-slate-900/80 text-white rounded text-[10px]"
                      aria-label={`Remove ${s.name}`}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Vision Model Evaluation */}
      {visionModel && (
        <section className="bg-white border border-slate-200 rounded-md p-6">
          <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-slate-200 pb-4 mb-4">
            <div>
              <h3 className="text-base font-semibold text-slate-900">
                Vision Model Evaluation ({visionModel.algorithm === 'random_forest' ? 'Random Forest' : 'Decision Tree'})
              </h3>
              <p className="text-xs text-slate-500">
                {visionModel.evaluation.splitStrategy} · Train n={visionModel.evaluation.trainCount} · Test n={visionModel.evaluation.testCount}
              </p>
            </div>
            <div className="text-right">
              <div className="text-xs uppercase tracking-wider text-slate-400">Held-Out Accuracy</div>
              <div className="text-2xl font-mono font-bold text-slate-900 tabular-nums">
                {(visionModel.evaluation.accuracy * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div>
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                Confusion Matrix
              </h4>
              <div className="overflow-x-auto border border-slate-200 rounded">
                <table className="w-full text-xs font-mono tabular-nums text-center">
                  <thead className="bg-slate-50 border-b border-slate-200">
                    <tr>
                      <th className="p-2 text-left text-slate-500 font-sans">True \ Pred</th>
                      {visionModel.evaluation.classes.map((c) => (
                        <th key={c} className="p-2 text-slate-700 font-sans">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {visionModel.evaluation.confusionMatrix.map((row, rIdx) => (
                      <tr key={visionModel.evaluation.classes[rIdx]}>
                        <td className="p-2 text-left font-medium text-slate-700 bg-slate-50 font-sans">
                          {visionModel.evaluation.classes[rIdx]}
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

            <div>
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                Top Visual Features
              </h4>
              <div className="space-y-2">
                {visionModel.evaluation.featureImportances.slice(0, 6).map((fi) => (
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
          </div>
        </section>
      )}
    </div>
  );
};
