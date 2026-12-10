"""Phase 3: OpenCV HSV + texture visual feature extractor."""
from typing import List, Optional
import cv2
import numpy as np

VISION_FEATURE_NAMES = [
    "green_ratio",
    "yellow_ratio",
    "brown_ratio",
    "dark_ratio",
    "mean_h",
    "mean_s",
    "mean_v",
    "std_h",
    "std_s",
    "std_v",
    "texture_var",
]


def extract_features_from_bgr(img: np.ndarray) -> Optional[List[float]]:
    if img is None or img.size == 0:
        return None
    resized = cv2.resize(img, (224, 224))
    h, w, _ = resized.shape
    crop = resized[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    green_mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    yellow_mask = cv2.inRange(hsv, (18, 50, 50), (34, 255, 255))
    brown_mask = cv2.inRange(hsv, (5, 30, 20), (22, 255, 140))
    dark_mask = cv2.inRange(hsv, (0, 0, 0), (179, 255, 55))

    total = float(crop.shape[0] * crop.shape[1])
    mean_h, mean_s, mean_v = hsv.mean(axis=(0, 1))
    std_h, std_s, std_v = hsv.std(axis=(0, 1))
    texture_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    return [
        cv2.countNonZero(green_mask) / total,
        cv2.countNonZero(yellow_mask) / total,
        cv2.countNonZero(brown_mask) / total,
        cv2.countNonZero(dark_mask) / total,
        float(mean_h),
        float(mean_s),
        float(mean_v),
        float(std_h),
        float(std_s),
        float(std_v),
        texture_var,
    ]
