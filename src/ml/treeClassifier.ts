import type {
  ClassMetrics,
  ModelEvaluation,
  PredictionResult,
  TrainedModelBundle,
  TreeNode,
} from '../types';

function giniImpurity(counts: Record<string, number>, total: number): number {
  if (total === 0) return 0;
  let sumSq = 0;
  for (const key in counts) {
    const p = counts[key] / total;
    sumSq += p * p;
  }
  return 1 - sumSq;
}

function countClasses(labels: string[]): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const l of labels) {
    counts[l] = (counts[l] || 0) + 1;
  }
  return counts;
}

function majorityClass(counts: Record<string, number>): string {
  let bestLabel = '';
  let bestCount = -1;
  for (const label of Object.keys(counts).sort()) {
    if (counts[label] > bestCount) {
      bestCount = counts[label];
      bestLabel = label;
    }
  }
  return bestLabel;
}

function createRng(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

interface BuildOptions {
  maxDepth: number;
  minSamplesLeaf: number;
  maxFeatures: number;
  rng: () => number;
  importanceAccum: number[];
  totalSamples: number;
}

function buildTree(
  X: number[][],
  y: string[],
  featureNames: string[],
  depth: number,
  opts: BuildOptions
): TreeNode {
  const n = y.length;
  const counts = countClasses(y);
  const currentGini = giniImpurity(counts, n);

  if (
    depth >= opts.maxDepth ||
    n < opts.minSamplesLeaf * 2 ||
    currentGini === 0
  ) {
    return {
      isLeaf: true,
      prediction: majorityClass(counts),
      classCounts: counts,
    };
  }

  const numFeatures = featureNames.length;
  const featureIndices = Array.from({ length: numFeatures }, (_, i) => i);
  if (opts.maxFeatures < numFeatures) {
    // Fisher-Yates shuffle for feature subsampling
    for (let i = featureIndices.length - 1; i > 0; i--) {
      const j = Math.floor(opts.rng() * (i + 1));
      [featureIndices[i], featureIndices[j]] = [featureIndices[j], featureIndices[i]];
    }
  }
  const candidateFeatures = featureIndices.slice(0, opts.maxFeatures);

  let bestGain = 0;
  let bestFeatureIdx = -1;
  let bestThreshold = 0;
  let bestLeftIndices: number[] = [];
  let bestRightIndices: number[] = [];

  for (const fIdx of candidateFeatures) {
    const pairs = X.map((row, idx) => ({ val: row[fIdx], idx })).sort(
      (a, b) => a.val - b.val
    );

    const rightCounts: Record<string, number> = { ...counts };
    const leftCounts: Record<string, number> = {};
    let leftTotal = 0;
    let rightTotal = n;

    for (let i = 0; i < n - 1; i++) {
      const sampleIdx = pairs[i].idx;
      const label = y[sampleIdx];
      leftCounts[label] = (leftCounts[label] || 0) + 1;
      leftTotal += 1;
      rightCounts[label] -= 1;
      rightTotal -= 1;

      const nextVal = pairs[i + 1].val;
      const curVal = pairs[i].val;
      if (curVal === nextVal) continue;
      if (leftTotal < opts.minSamplesLeaf || rightTotal < opts.minSamplesLeaf) {
        continue;
      }

      const leftGini = giniImpurity(leftCounts, leftTotal);
      const rightGini = giniImpurity(rightCounts, rightTotal);
      const weightedGini = (leftTotal / n) * leftGini + (rightTotal / n) * rightGini;
      const gain = currentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeatureIdx = fIdx;
        bestThreshold = (curVal + nextVal) / 2;
        bestLeftIndices = pairs.slice(0, i + 1).map((p) => p.idx);
        bestRightIndices = pairs.slice(i + 1).map((p) => p.idx);
      }
    }
  }

  if (bestFeatureIdx === -1 || bestGain <= 1e-9) {
    return {
      isLeaf: true,
      prediction: majorityClass(counts),
      classCounts: counts,
    };
  }

  opts.importanceAccum[bestFeatureIdx] += (n / opts.totalSamples) * bestGain;

  const leftX = bestLeftIndices.map((idx) => X[idx]);
  const leftY = bestLeftIndices.map((idx) => y[idx]);
  const rightX = bestRightIndices.map((idx) => X[idx]);
  const rightY = bestRightIndices.map((idx) => y[idx]);

  return {
    isLeaf: false,
    classCounts: counts,
    featureIndex: bestFeatureIdx,
    featureName: featureNames[bestFeatureIdx],
    threshold: bestThreshold,
    left: buildTree(leftX, leftY, featureNames, depth + 1, opts),
    right: buildTree(rightX, rightY, featureNames, depth + 1, opts),
  };
}

function predictTreeProba(
  node: TreeNode,
  row: number[],
  classes: string[]
): Record<string, number> {
  if (node.isLeaf || node.featureIndex === undefined || node.threshold === undefined) {
    const total = Object.values(node.classCounts).reduce((a, b) => a + b, 0) || 1;
    const proba: Record<string, number> = {};
    for (const cls of classes) {
      proba[cls] = (node.classCounts[cls] || 0) / total;
    }
    return proba;
  }

  if (row[node.featureIndex] <= node.threshold && node.left) {
    return predictTreeProba(node.left, row, classes);
  }
  if (node.right) {
    return predictTreeProba(node.right, row, classes);
  }
  const proba: Record<string, number> = {};
  for (const cls of classes) proba[cls] = 0;
  return proba;
}

export function predictWithBundle(
  bundle: TrainedModelBundle,
  featureRow: number[]
): PredictionResult {
  const avgProba: Record<string, number> = {};
  for (const cls of bundle.classes) avgProba[cls] = 0;

  for (const tree of bundle.trees) {
    const treeProba = predictTreeProba(tree, featureRow, bundle.classes);
    for (const cls of bundle.classes) {
      avgProba[cls] += treeProba[cls] / bundle.trees.length;
    }
  }

  let bestClass = bundle.classes[0] || 'Unknown';
  let bestProb = -1;
  for (const cls of bundle.classes) {
    if (avgProba[cls] > bestProb) {
      bestProb = avgProba[cls];
      bestClass = cls;
    }
  }

  return {
    predictedClass: bestClass,
    probabilities: avgProba,
    confidence: Math.max(0, Math.min(1, bestProb)),
  };
}

function extractTreeRules(
  node: TreeNode,
  prefix = '',
  rules: string[] = [],
  maxRules = 10
): string[] {
  if (rules.length >= maxRules) return rules;
  if (node.isLeaf || node.featureName === undefined || node.threshold === undefined) {
    const total = Object.values(node.classCounts).reduce((a, b) => a + b, 0);
    const cond = prefix || 'All samples';
    rules.push(`IF ${cond} -> ${node.prediction} (n=${total})`);
    return rules;
  }
  const leftCond = `${node.featureName} <= ${node.threshold.toFixed(2)}`;
  const rightCond = `${node.featureName} > ${node.threshold.toFixed(2)}`;
  if (node.left) {
    extractTreeRules(
      node.left,
      prefix ? `${prefix} AND ${leftCond}` : leftCond,
      rules,
      maxRules
    );
  }
  if (node.right) {
    extractTreeRules(
      node.right,
      prefix ? `${prefix} AND ${rightCond}` : rightCond,
      rules,
      maxRules
    );
  }
  return rules;
}

export function computeEvaluation(
  yTrue: string[],
  yPred: string[],
  classes: string[],
  trainCount: number,
  splitStrategy: string,
  featureNames: string[],
  importances: number[],
  firstTree: TreeNode
): ModelEvaluation {
  const n = yTrue.length;
  const idxMap: Record<string, number> = {};
  classes.forEach((c, idx) => {
    idxMap[c] = idx;
  });

  const cm: number[][] = classes.map(() => classes.map(() => 0));
  let correct = 0;

  for (let i = 0; i < n; i++) {
    const tIdx = idxMap[yTrue[i]];
    const pIdx = idxMap[yPred[i]];
    if (tIdx !== undefined && pIdx !== undefined) {
      cm[tIdx][pIdx] += 1;
    }
    if (yTrue[i] === yPred[i]) correct += 1;
  }

  const perClass: ClassMetrics[] = classes.map((cls, cIdx) => {
    const tp = cm[cIdx][cIdx];
    const fp = cm.reduce((sum, row, rIdx) => (rIdx !== cIdx ? sum + row[cIdx] : sum), 0);
    const fn = cm[cIdx].reduce((sum, val, colIdx) => (colIdx !== cIdx ? sum + val : sum), 0);
    const support = cm[cIdx].reduce((a, b) => a + b, 0);
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return { label: cls, precision, recall, f1, support };
  });

  const impSum = importances.reduce((a, b) => a + b, 0) || 1;
  const featureImportances = featureNames
    .map((feature, i) => ({
      feature,
      importance: importances[i] / impSum,
    }))
    .sort((a, b) => b.importance - a.importance);

  return {
    accuracy: n > 0 ? correct / n : 0,
    trainCount,
    testCount: n,
    splitStrategy,
    classes,
    confusionMatrix: cm,
    perClass,
    featureImportances,
    rulesPreview: extractTreeRules(firstTree),
  };
}

export interface TrainParams {
  modality: 'gas' | 'vision';
  algorithm: 'decision_tree' | 'random_forest';
  featureNames: string[];
  XTrain: number[][];
  yTrain: string[];
  XTest: number[][];
  yTest: string[];
  splitStrategy: string;
  maxDepth?: number;
  nEstimators?: number;
  baselineAdc?: number;
}

export function trainClassifierBundle(params: TrainParams): TrainedModelBundle {
  const {
    modality,
    algorithm,
    featureNames,
    XTrain,
    yTrain,
    XTest,
    yTest,
    splitStrategy,
    maxDepth = 5,
    nEstimators = 25,
    baselineAdc,
  } = params;

  const classes = Array.from(new Set([...yTrain, ...yTest])).sort();
  const minSamplesLeaf = XTrain.length < 16 ? 1 : 2;
  const importanceAccum = new Array(featureNames.length).fill(0);
  const trees: TreeNode[] = [];
  const rng = createRng(42);

  if (algorithm === 'decision_tree') {
    trees.push(
      buildTree(XTrain, yTrain, featureNames, 0, {
        maxDepth,
        minSamplesLeaf,
        maxFeatures: featureNames.length,
        rng,
        importanceAccum,
        totalSamples: XTrain.length,
      })
    );
  } else {
    const maxFeatures = Math.max(1, Math.round(Math.sqrt(featureNames.length)));
    for (let t = 0; t < nEstimators; t++) {
      const bootX: number[][] = [];
      const bootY: string[] = [];
      for (let i = 0; i < XTrain.length; i++) {
        const idx = Math.floor(rng() * XTrain.length);
        bootX.push(XTrain[idx]);
        bootY.push(yTrain[idx]);
      }
      trees.push(
        buildTree(bootX, bootY, featureNames, 0, {
          maxDepth,
          minSamplesLeaf,
          maxFeatures,
          rng,
          importanceAccum,
          totalSamples: bootX.length,
        })
      );
    }
  }

  const tempBundle: TrainedModelBundle = {
    modality,
    algorithm,
    featureNames,
    classes,
    trees,
    trainedAtIso: new Date().toISOString(),
    baselineAdc,
    evaluation: {
      accuracy: 0,
      trainCount: XTrain.length,
      testCount: XTest.length,
      splitStrategy,
      classes,
      confusionMatrix: [],
      perClass: [],
      featureImportances: [],
      rulesPreview: [],
    },
  };

  const yPred = XTest.map((row) => predictWithBundle(tempBundle, row).predictedClass);
  tempBundle.evaluation = computeEvaluation(
    yTest,
    yPred,
    classes,
    XTrain.length,
    splitStrategy,
    featureNames,
    importanceAccum,
    trees[0]
  );

  return tempBundle;
}
