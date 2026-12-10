import type { VisionFeatures } from '../types';

export const VISION_FEATURE_NAMES = [
  'green_ratio',
  'yellow_ratio',
  'brown_ratio',
  'dark_ratio',
  'mean_h',
  'mean_s',
  'mean_v',
  'std_h',
  'std_s',
  'std_v',
  'texture_var',
];

export function visionFeaturesToVector(f: VisionFeatures): number[] {
  return [
    f.greenRatio,
    f.yellowRatio,
    f.brownRatio,
    f.darkRatio,
    f.meanH,
    f.meanS,
    f.meanV,
    f.stdH,
    f.stdS,
    f.stdV,
    f.textureVar,
  ];
}

// Converts RGB [0..255] to OpenCV-scaled HSV (H: 0..179, S: 0..255, V: 0..255)
function rgbToOpenCvHsv(r: number, g: number, b: number): [number, number, number] {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;

  let hDeg = 0;
  if (d !== 0) {
    if (max === rn) {
      hDeg = 60 * (((gn - bn) / d) % 6);
    } else if (max === gn) {
      hDeg = 60 * ((bn - rn) / d + 2);
    } else {
      hDeg = 60 * ((rn - gn) / d + 4);
    }
  }
  if (hDeg < 0) hDeg += 360;

  const h = Math.round(hDeg / 2); // OpenCV H range [0, 179]
  const s = max === 0 ? 0 : Math.round((d / max) * 255);
  const v = Math.round(max * 255);
  return [h, s, v];
}

export interface ExtractedVisionResult {
  features: VisionFeatures;
  previewUrl: string;
  maskPreviewUrl: string;
}

export function analyzeCanvasSource(
  source: HTMLImageElement | HTMLVideoElement
): ExtractedVisionResult {
  const srcWidth =
    source instanceof HTMLVideoElement ? source.videoWidth : source.naturalWidth;
  const srcHeight =
    source instanceof HTMLVideoElement ? source.videoHeight : source.naturalHeight;

  const size = 224;
  // Center 70% crop matching OpenCV pipeline
  const cropX = Math.floor(srcWidth * 0.15);
  const cropY = Math.floor(srcHeight * 0.15);
  const cropW = Math.max(1, Math.floor(srcWidth * 0.7));
  const cropH = Math.max(1, Math.floor(srcHeight * 0.7));

  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('2D canvas context unavailable.');
  }

  ctx.drawImage(source, cropX, cropY, cropW, cropH, 0, 0, size, size);
  const previewUrl = canvas.toDataURL('image/jpeg', 0.88);
  const imgData = ctx.getImageData(0, 0, size, size);
  const pixels = imgData.data;
  const totalPixels = size * size;

  const maskCanvas = document.createElement('canvas');
  maskCanvas.width = size;
  maskCanvas.height = size;
  const maskCtx = maskCanvas.getContext('2d')!;
  const maskImg = maskCtx.createImageData(size, size);
  const maskPixels = maskImg.data;

  const gray = new Float32Array(totalPixels);
  let greenCount = 0;
  let yellowCount = 0;
  let brownCount = 0;
  let darkCount = 0;

  let sumH = 0;
  let sumS = 0;
  let sumV = 0;
  const hArr = new Float32Array(totalPixels);
  const sArr = new Float32Array(totalPixels);
  const vArr = new Float32Array(totalPixels);

  for (let i = 0; i < totalPixels; i++) {
    const p = i * 4;
    const r = pixels[p];
    const g = pixels[p + 1];
    const b = pixels[p + 2];

    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;

    const [h, s, v] = rgbToOpenCvHsv(r, g, b);
    hArr[i] = h;
    sArr[i] = s;
    vArr[i] = v;
    sumH += h;
    sumS += s;
    sumV += v;

    const isGreen = h >= 35 && h <= 85 && s >= 40 && v >= 40;
    const isYellow = h >= 18 && h <= 34 && s >= 50 && v >= 50;
    const isBrown = h >= 5 && h <= 22 && s >= 30 && v >= 20 && v <= 140;
    const isDark = v <= 55;

    if (isGreen) greenCount++;
    if (isYellow) yellowCount++;
    if (isBrown) brownCount++;
    if (isDark) darkCount++;

    // Render segmented overlay visualization
    if (isDark) {
      maskPixels[p] = 220;
      maskPixels[p + 1] = 38;
      maskPixels[p + 2] = 38; // Red highlight for dark necrotic spots
      maskPixels[p + 3] = 255;
    } else if (isBrown) {
      maskPixels[p] = 180;
      maskPixels[p + 1] = 83;
      maskPixels[p + 2] = 9; // Amber/brown highlight
      maskPixels[p + 3] = 255;
    } else if (isYellow) {
      maskPixels[p] = 234;
      maskPixels[p + 1] = 179;
      maskPixels[p + 2] = 8; // Yellow highlight
      maskPixels[p + 3] = 255;
    } else if (isGreen) {
      maskPixels[p] = 16;
      maskPixels[p + 1] = 185;
      maskPixels[p + 2] = 129; // Green highlight
      maskPixels[p + 3] = 255;
    } else {
      // Muted grayscale background for non-masked pixels
      const mg = Math.round(gray[i] * 0.45);
      maskPixels[p] = mg;
      maskPixels[p + 1] = mg;
      maskPixels[p + 2] = mg;
      maskPixels[p + 3] = 255;
    }
  }

  maskCtx.putImageData(maskImg, 0, 0);
  const maskPreviewUrl = maskCanvas.toDataURL('image/png');

  const meanH = sumH / totalPixels;
  const meanS = sumS / totalPixels;
  const meanV = sumV / totalPixels;

  let varH = 0;
  let varS = 0;
  let varV = 0;
  for (let i = 0; i < totalPixels; i++) {
    varH += (hArr[i] - meanH) ** 2;
    varS += (sArr[i] - meanS) ** 2;
    varV += (vArr[i] - meanV) ** 2;
  }

  // Discrete 4-neighbor Laplacian variance for surface spotting/texture sharpness
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const idx = y * size + x;
      const lap =
        gray[idx - size] +
        gray[idx + size] +
        gray[idx - 1] +
        gray[idx + 1] -
        4 * gray[idx];
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount++;
    }
  }
  const lapMean = lapSum / lapCount;
  const textureVar = lapSqSum / lapCount - lapMean * lapMean;

  return {
    features: {
      greenRatio: greenCount / totalPixels,
      yellowRatio: yellowCount / totalPixels,
      brownRatio: brownCount / totalPixels,
      darkRatio: darkCount / totalPixels,
      meanH,
      meanS,
      meanV,
      stdH: Math.sqrt(varH / totalPixels),
      stdS: Math.sqrt(varS / totalPixels),
      stdV: Math.sqrt(varV / totalPixels),
      textureVar,
    },
    previewUrl,
    maskPreviewUrl,
  };
}

export function loadImageFile(file: File): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error(`Could not decode image: ${file.name}`));
      img.src = String(reader.result);
    };
    reader.onerror = () => reject(new Error(`Failed to read file: ${file.name}`));
    reader.readAsDataURL(file);
  });
}
