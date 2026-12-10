export type FreshnessStage = 'Fresh' | 'Ripe' | 'Overripe' | 'Spoiled';

export type NavTab = 'monitor' | 'gas-ml' | 'vision' | 'fusion' | 'repo';

export interface SerialReading {
  id: number;
  timestampMs: number;
  receivedAtIso: string;
  rawAdc: number;
  mode: string;
  rollingMean: number;
  rollingStd: number;
  baselineDelta: number;
  baselineRatio: number;
  slopePerSec: number;
}

export interface GasTrialRow {
  timestampMs: number;
  rawAdc: number;
  mode: string;
  trialId: string;
  label: string;
}

export interface EngineeredGasRow {
  trialId: string;
  label: string;
  timestampMs: number;
  rawAdc: number;
  rollingMean: number;
  rollingStd: number;
  baselineDelta: number;
  baselineRatio: number;
  slopePerSec: number;
}

export interface TreeNode {
  isLeaf: boolean;
  prediction?: string;
  classCounts: Record<string, number>;
  featureIndex?: number;
  featureName?: string;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

export interface ClassMetrics {
  label: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ModelEvaluation {
  accuracy: number;
  trainCount: number;
  testCount: number;
  splitStrategy: string;
  classes: string[];
  confusionMatrix: number[][];
  perClass: ClassMetrics[];
  featureImportances: Array<{ feature: string; importance: number }>;
  rulesPreview: string[];
}

export interface TrainedModelBundle {
  modality: 'gas' | 'vision';
  algorithm: 'decision_tree' | 'random_forest';
  featureNames: string[];
  classes: string[];
  trees: TreeNode[];
  trainedAtIso: string;
  baselineAdc?: number;
  evaluation: ModelEvaluation;
}

export interface PredictionResult {
  predictedClass: string;
  probabilities: Record<string, number>;
  confidence: number;
}

export interface VisionFeatures {
  greenRatio: number;
  yellowRatio: number;
  brownRatio: number;
  darkRatio: number;
  meanH: number;
  meanS: number;
  meanV: number;
  stdH: number;
  stdS: number;
  stdV: number;
  textureVar: number;
}

export interface VisualSample {
  id: string;
  name: string;
  label: string;
  source: 'upload' | 'webcam';
  previewUrl: string;
  maskPreviewUrl: string;
  features: VisionFeatures;
  capturedAtIso: string;
}

export interface RepoFileSpec {
  path: string;
  phase: string;
  language: string;
  summary: string;
  content: string;
}
