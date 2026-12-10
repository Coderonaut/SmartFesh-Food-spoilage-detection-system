import type { RepoFileSpec } from '../types';

export const REPO_FILES: RepoFileSpec[] = [
  {
    path: '.gitignore',
    phase: 'Phase 0',
    language: 'gitignore',
    summary: 'Excludes virtual environments, caches, raw image folders, and local secrets.',
    content: `# Python environments & caches
.venv/
venv/
env/
__pycache__/
*.py[cod]
*.egg-info/

# Jupyter & Colab checkpoints
.ipynb_checkpoints/

# OS clutter
.DS_Store
Thumbs.db

# Keep raw image folders out of GitHub (store .gitkeep only)
data/raw_images/*
!data/raw_images/.gitkeep

# Local secrets
.env
`,
  },
  {
    path: 'requirements.txt',
    phase: 'Phase 0',
    language: 'text',
    summary: 'Pinned Python dependencies for serial logging, ML, OpenCV, and Streamlit.',
    content: `pyserial==3.5
numpy>=1.26.0
pandas>=2.1.0
scikit-learn>=1.4.0
matplotlib>=3.8.0
opencv-python>=4.9.0
streamlit>=1.32.0
joblib>=1.3.2
`,
  },
  {
    path: 'README.md',
    phase: 'Phase 0 / Phase 4',
    language: 'markdown',
    summary: 'Exhibition documentation, architecture overview, setup commands, and scientific disclaimers.',
    content: `# SmartFresh — Multimodal Food Freshness Monitoring System

An experimental Computer Science & IoT prototype built for **Science Fest 2026**
(*Eco-Sense: AI & Bio-Solutions for Climate Resilience* and *The Circular Blueprint: Turning Trash into Treasure*).

## System Architecture
1. **Hardware Bridge (Arduino UNO + MQ135 + 16x2 I2C LCD + LEDs + Buzzer):**
   Streams \`timestamp_ms,raw_adc,mode\` over USB Serial (9600 baud) and listens for closed-loop AI state commands (\`F\`, \`R\`, \`S\`, \`L\`).
2. **Gas ML Pipeline (Pandas + Scikit-learn):**
   Engineers rolling mean, rolling std, ambient baseline delta, baseline ratio, and rate-of-change slope from real trial logs, then trains interpretable Decision Tree and Random Forest classifiers using trial-aware splitting.
3. **Visual Modality (OpenCV + Scikit-learn):**
   Extracts HSV color ratios (green, yellow, brown, dark spot) and Laplacian texture variance from webcam or controlled banana photographs.
4. **Multimodal Fusion & Dashboard (Streamlit + Matplotlib):**
   Displays live sensor trends, visual segmentation features, confidence-weighted late fusion, modality disagreement warnings, and supports Replay Mode using recorded real CSVs.

## Quick Start (Windows / macOS / Linux)
\`\`\`bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
pip install -r requirements.txt

# Phase 0: Log real trials from Arduino
python -m src.serial_logger --port COM3 --trial trial_02_fresh --label Fresh

# Phase 2: Train Gas ML pipeline
python -m src.train_gas_model

# Phase 3: Train Vision ML pipeline
python -m src.train_vision_model

# Phase 4: Launch Streamlit dashboard
streamlit run app/dashboard.py
\`\`\`

## Scientific & Academic Disclaimers
- The **MQ135** is a broad-spectrum metal-oxide sensor sensitive to VOCs, ammonia, alcohol, smoke, temperature, and humidity—it is **not** a dedicated microbial food-safety sensor.
- Visual ripeness and skin browning do **not** establish microbiological safety.
- All models are trained solely on documented experimental trials and presented transparently as an experimental prototype.
`,
  },
  {
    path: 'hardware/mq135_serial_bridge/mq135_serial_bridge.ino',
    phase: 'Phase 0',
    language: 'cpp',
    summary: 'Non-blocking Arduino UNO bridge streaming MQ135 CSV lines and executing AI state feedback on LCD, LEDs, and buzzer.',
    content: `#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// 16x2 I2C LCD (Change 0x27 to 0x3F if needed)
LiquidCrystal_I2C lcd(0x27, 16, 2);

const int MQ135_PIN = A0;
const int BUZZER_PIN = 8;
const int RED_LED = 9;
const int GREEN_LED = 10;

const unsigned long SAMPLE_INTERVAL_MS = 1000;
const unsigned long WARMUP_DURATION_MS = 30000;
const unsigned long AI_TIMEOUT_MS = 15000;
const unsigned long BEEP_INTERVAL_MS = 5000;
const unsigned long BEEP_DURATION_MS = 150;
const int LOCAL_FALLBACK_THRESHOLD = 350;

unsigned long lastSampleMs = 0;
unsigned long lastAiCmdMs = 0;
unsigned long lastBeepMs = 0;

// States: 'W' = Warmup, 'L' = Local, 'F' = AI Fresh, 'R' = AI Ripe, 'S' = AI Spoiled
char currentState = 'W';
bool aiConnected = false;
char serialBuf[16];
byte serialIdx = 0;

void setup() {
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(RED_LED, OUTPUT);
  pinMode(GREEN_LED, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
  digitalWrite(RED_LED, LOW);
  digitalWrite(GREEN_LED, LOW);

  Serial.begin(9600);
  lcd.init();
  lcd.backlight();
  lcd.setCursor(0, 0);
  lcd.print("SmartFresh MQ135");
  lcd.setCursor(0, 1);
  lcd.print("Warming Up...   ");

  Serial.println("timestamp_ms,raw_adc,mode");
}

void applyOutputs(char state, unsigned long now) {
  if (state == 'W') {
    digitalWrite(GREEN_LED, LOW);
    digitalWrite(RED_LED, LOW);
    digitalWrite(BUZZER_PIN, LOW);
  } else if (state == 'F') {
    digitalWrite(GREEN_LED, HIGH);
    digitalWrite(RED_LED, LOW);
    digitalWrite(BUZZER_PIN, LOW);
  } else if (state == 'R') {
    digitalWrite(GREEN_LED, HIGH);
    digitalWrite(RED_LED, HIGH);
    digitalWrite(BUZZER_PIN, LOW);
  } else if (state == 'S') {
    digitalWrite(GREEN_LED, LOW);
    digitalWrite(RED_LED, HIGH);
    if (now - lastBeepMs >= BEEP_INTERVAL_MS) {
      lastBeepMs = now;
    }
    digitalWrite(BUZZER_PIN, (now - lastBeepMs < BEEP_DURATION_MS) ? HIGH : LOW);
  }
}

void updateLcd(int gasLevel, char state, unsigned long now) {
  char line1[17];
  snprintf(line1, sizeof(line1), "Gas:%-4d %-7s", gasLevel, aiConnected ? "[AI]" : "[LOCAL]");
  lcd.setCursor(0, 0);
  lcd.print(line1);

  lcd.setCursor(0, 1);
  if (state == 'W') {
    unsigned long rem = (WARMUP_DURATION_MS - now) / 1000;
    char line2[17];
    snprintf(line2, sizeof(line2), "Warming Up: %2lus ", rem);
    lcd.print(line2);
  } else if (state == 'F') {
    lcd.print(aiConnected ? "AI: FRESH       " : "Local: FRESH    ");
  } else if (state == 'R') {
    lcd.print(aiConnected ? "AI: RIPE/WATCH  " : "Local: WATCH    ");
  } else if (state == 'S') {
    lcd.print(aiConnected ? "AI: SPOILED!    " : "Local: HIGH GAS!");
  }
}

void handleSerialCommands(unsigned long now) {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if (c == '\\n' || c == '\\r') {
      if (serialIdx > 0) {
        serialBuf[serialIdx] = '\\0';
        char cmd = serialBuf[0];
        if (cmd == 'F' || cmd == 'R' || cmd == 'S') {
          currentState = cmd;
          aiConnected = true;
          lastAiCmdMs = now;
        } else if (cmd == 'L') {
          aiConnected = false;
        }
        serialIdx = 0;
      }
    } else if (serialIdx < sizeof(serialBuf) - 1) {
      serialBuf[serialIdx++] = c;
    }
  }
}

const char* modeLabel(char state) {
  if (state == 'W') return "WARMUP";
  if (aiConnected) {
    if (state == 'F') return "AI_FRESH";
    if (state == 'R') return "AI_RIPE";
    if (state == 'S') return "AI_SPOILED";
  }
  return "LOCAL";
}

void loop() {
  unsigned long now = millis();
  handleSerialCommands(now);

  if (aiConnected && (now - lastAiCmdMs > AI_TIMEOUT_MS)) {
    aiConnected = false;
  }

  if (now - lastSampleMs >= SAMPLE_INTERVAL_MS) {
    lastSampleMs = now;
    int gasLevel = analogRead(MQ135_PIN);

    if (now < WARMUP_DURATION_MS) {
      currentState = 'W';
    } else if (!aiConnected) {
      currentState = (gasLevel > LOCAL_FALLBACK_THRESHOLD) ? 'S' : 'F';
    }

    Serial.print(now);
    Serial.print(",");
    Serial.print(gasLevel);
    Serial.print(",");
    Serial.println(modeLabel(currentState));

    updateLcd(gasLevel, currentState, now);
  }

  applyOutputs(currentState, now);
}
`,
  },
  {
    path: 'config/settings.py',
    phase: 'Phase 0',
    language: 'python',
    summary: 'Centralized paths, serial configuration, and stage-to-command mapping.',
    content: `from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_GAS = BASE_DIR / "data" / "raw_gas"
DATA_RAW_IMAGES = BASE_DIR / "data" / "raw_images"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

DEFAULT_SERIAL_PORT = "COM3"
BAUD_RATE = 9600
ROLLING_WINDOW = 10

STAGE_TO_ARDUINO_CMD = {
    "Fresh": "F",
    "Ripe": "R",
    "Overripe": "R",
    "Spoiled": "S",
}
`,
  },
  {
    path: 'src/serial_logger.py',
    phase: 'Phase 0',
    language: 'python',
    summary: 'Reads live Arduino USB Serial stream via PySerial and writes labeled CSV trials.',
    content: `"""Phase 0: PySerial logger for controlled MQ135 banana trials."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import time
import serial
from config.settings import BAUD_RATE, DATA_RAW_GAS


def log_trial(port: str, trial_id: str, label: str, duration_sec: int = 300) -> Path:
    DATA_RAW_GAS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = DATA_RAW_GAS / f"{trial_id}_{label}_{stamp}.csv"

    print(f"[SmartFresh] Connecting to {port} at {BAUD_RATE} baud...")
    with serial.Serial(port, BAUD_RATE, timeout=2) as ser, out_path.open("w", newline="") as f:
        time.sleep(2.0)  # Wait for Arduino UNO auto-reset
        writer = csv.writer(f)
        writer.writerow(["iso_time", "timestamp_ms", "raw_adc", "mode", "trial_id", "label"])
        start = time.time()

        try:
            while (time.time() - start) < duration_sec:
                raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
                if not raw_line or raw_line.startswith("timestamp_ms"):
                    continue
                parts = raw_line.split(",")
                if len(parts) < 2:
                    continue
                ts_ms = parts[0].strip()
                adc = parts[1].strip()
                mode = parts[2].strip() if len(parts) > 2 else "RAW"
                if not adc.isdigit():
                    continue
                row = [datetime.now().isoformat(timespec="seconds"), ts_ms, int(adc), mode, trial_id, label]
                writer.writerow(row)
                f.flush()
                print(f"Logged -> {row}")
        except KeyboardInterrupt:
            print("\\n[SmartFresh] Logging stopped by user.")

    print(f"[SmartFresh] Saved trial CSV to {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Log MQ135 readings from Arduino Serial.")
    parser.add_argument("--port", default="COM3", help="Serial port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--trial", required=True, help="Unique trial ID (e.g. trial_02)")
    parser.add_argument("--label", required=True, help="Ground-truth stage (Fresh/Ripe/Overripe/Spoiled/Baseline)")
    parser.add_argument("--duration", type=int, default=300, help="Recording duration in seconds")
    args = parser.parse_args()
    log_trial(args.port, args.trial, args.label, args.duration)
`,
  },
  {
    path: 'src/features_gas.py',
    phase: 'Phase 1',
    language: 'python',
    summary: 'Computes rolling statistics, clean-air baseline delta/ratio, and temporal slope features.',
    content: `"""Phase 1: Gas time-series feature engineering."""
import numpy as np
import pandas as pd

GAS_FEATURE_COLUMNS = [
    "raw_adc",
    "rolling_mean",
    "rolling_std",
    "baseline_delta",
    "baseline_ratio",
    "slope_per_sec",
]


def engineer_gas_features(
    df: pd.DataFrame,
    baseline_adc: float,
    window: int = 10,
    exclude_warmup: bool = True,
) -> pd.DataFrame:
    work = df.copy()
    if exclude_warmup and "mode" in work.columns:
        work = work[work["mode"].astype(str).str.upper() != "WARMUP"]

    work = work.sort_values(["trial_id", "timestamp_ms"]).reset_index(drop=True)
    safe_baseline = max(1.0, float(baseline_adc))

    parts = []
    for _, grp in work.groupby("trial_id", sort=False):
        g = grp.copy()
        g["rolling_mean"] = g["raw_adc"].rolling(window, min_periods=1).mean()
        g["rolling_std"] = g["raw_adc"].rolling(window, min_periods=1).std().fillna(0.0)
        g["baseline_delta"] = g["raw_adc"] - safe_baseline
        g["baseline_ratio"] = g["raw_adc"] / safe_baseline

        dt_sec = (g["timestamp_ms"] - g["timestamp_ms"].shift(window - 1)) / 1000.0
        d_adc = g["raw_adc"] - g["raw_adc"].shift(window - 1)
        g["slope_per_sec"] = np.where(dt_sec > 0.05, d_adc / dt_sec, 0.0)
        g["slope_per_sec"] = g["slope_per_sec"].fillna(0.0)
        parts.append(g)

    return pd.concat(parts, ignore_index=True) if parts else work
`,
  },
  {
    path: 'src/train_gas_model.py',
    phase: 'Phase 2',
    language: 'python',
    summary: 'Trains Decision Tree & Random Forest on real trials using GroupShuffleSplit to prevent data leakage.',
    content: `"""Phase 2: Train and evaluate Decision Tree and Random Forest on gas trials."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier, export_text
from config.settings import DATA_RAW_GAS, MODELS_DIR
from src.features_gas import GAS_FEATURE_COLUMNS, engineer_gas_features


def load_all_trials(folder: Path) -> pd.DataFrame:
    csvs = sorted(folder.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No trial CSV files found in {folder}")
    frames = [pd.read_csv(p) for p in csvs]
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    df = load_all_trials(DATA_RAW_GAS)
    baseline_rows = df[df["label"].str.lower() == "baseline"]
    baseline_adc = float(baseline_rows["raw_adc"].mean()) if not baseline_rows.empty else float(df["raw_adc"].quantile(0.1))

    supervised = df[df["label"].str.lower() != "baseline"].copy()
    featured = engineer_gas_features(supervised, baseline_adc=baseline_adc)

    X = featured[GAS_FEATURE_COLUMNS]
    y = featured["label"]
    groups = featured["trial_id"]

    if groups.nunique() >= 2:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    else:
        raise ValueError("Collect at least 2 distinct trials to perform leak-free evaluation.")

    dt = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt.fit(X_train, y_train)
    print("\\n--- Decision Tree Rules ---")
    print(export_text(dt, feature_names=GAS_FEATURE_COLUMNS))
    print("Decision Tree Accuracy:", round(accuracy_score(y_test, dt.predict(X_test)), 4))

    rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    print("\\n--- Random Forest Report ---")
    print("Random Forest Accuracy:", round(accuracy_score(y_test, rf_preds), 4))
    print(classification_report(y_test, rf_preds))
    print("Confusion Matrix:\\n", confusion_matrix(y_test, rf_preds, labels=rf.classes_))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": rf,
        "feature_names": GAS_FEATURE_COLUMNS,
        "baseline_adc": baseline_adc,
        "classes": list(rf.classes_),
    }
    out = MODELS_DIR / "gas_rf_model.joblib"
    joblib.dump(bundle, out)
    print(f"Saved gas model bundle to {out}")


if __name__ == "__main__":
    main()
`,
  },
  {
    path: 'src/vision_features.py',
    phase: 'Phase 3',
    language: 'python',
    summary: 'OpenCV center-crop, HSV color masking, and Laplacian texture feature extraction.',
    content: `"""Phase 3: OpenCV HSV + texture visual feature extractor."""
from typing import Optional, List
import cv2
import numpy as np

VISION_FEATURE_NAMES = [
    "green_ratio", "yellow_ratio", "brown_ratio", "dark_ratio",
    "mean_h", "mean_s", "mean_v", "std_h", "std_s", "std_v", "texture_var",
]


def extract_features_from_bgr(img: np.ndarray) -> Optional[List[float]]:
    if img is None or img.size == 0:
        return None
    resized = cv2.resize(img, (224, 224))
    h, w, _ = resized.shape
    crop = resized[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)]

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
        float(mean_h), float(mean_s), float(mean_v),
        float(std_h), float(std_s), float(std_v),
        texture_var,
    ]
`,
  },
  {
    path: 'src/train_vision_model.py',
    phase: 'Phase 3',
    language: 'python',
    summary: 'Trains Random Forest visual classifier from folder-labeled images and exports joblib bundle.',
    content: `"""Phase 3: Train Vision Classifier from data/raw_images/<label>/."""
import cv2
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from config.settings import DATA_RAW_IMAGES, MODELS_DIR
from src.vision_features import VISION_FEATURE_NAMES, extract_features_from_bgr


def main() -> None:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    rows, labels = [], []
    for img_path in sorted(DATA_RAW_IMAGES.rglob("*")):
        if img_path.suffix.lower() not in exts:
            continue
        feats = extract_features_from_bgr(cv2.imread(str(img_path)))
        if feats is not None:
            rows.append(feats)
            labels.append(img_path.parent.name)

    if len(set(labels)) < 2:
        raise ValueError(f"Add images in at least 2 class folders under {DATA_RAW_IMAGES}")

    X = pd.DataFrame(rows, columns=VISION_FEATURE_NAMES)
    y = pd.Series(labels)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(n_estimators=120, random_state=42)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)
    print("Vision Random Forest Accuracy:", round(accuracy_score(y_test, preds), 4))
    print(classification_report(y_test, preds))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {"model": rf, "feature_names": VISION_FEATURE_NAMES, "classes": list(rf.classes_)}
    joblib.dump(bundle, MODELS_DIR / "vision_rf_model.joblib")
    print(f"Saved vision model to {MODELS_DIR / 'vision_rf_model.joblib'}")


if __name__ == "__main__":
    main()
`,
  },
  {
    path: 'src/fusion.py',
    phase: 'Phase 4',
    language: 'python',
    summary: 'Late-fusion confidence weighting and cross-modality disagreement diagnostic.',
    content: `"""Phase 4: Multimodal confidence-weighted fusion with conflict detection."""
from typing import Dict, Tuple


def fuse_modalities(
    gas_proba: Dict[str, float],
    vision_proba: Dict[str, float],
    gas_weight: float = 0.55,
) -> Tuple[str, Dict[str, float], str]:
    vision_weight = 1.0 - gas_weight
    all_classes = sorted(set(gas_proba.keys()) | set(vision_proba.keys()))
    fused = {}
    for cls in all_classes:
        fused[cls] = gas_weight * gas_proba.get(cls, 0.0) + vision_weight * vision_proba.get(cls, 0.0)

    gas_top = max(gas_proba, key=gas_proba.get)
    vis_top = max(vision_proba, key=vision_proba.get)
    fused_top = max(fused, key=fused.get)

    if gas_top == vis_top:
        status = f"Modalities agree: {fused_top}"
    else:
        status = f"Modality conflict (Gas={gas_top}, Vision={vis_top}) — verify ambient VOC baseline and lighting"
    return fused_top, fused, status
`,
  },
  {
    path: 'app/dashboard.py',
    phase: 'Phase 2 / Phase 4',
    language: 'python',
    summary: 'Local Streamlit + Matplotlib dashboard supporting live PySerial, CSV Replay Mode, webcam CV, and Arduino feedback.',
    content: `"""Phase 2 & 4: SmartFresh Streamlit + Matplotlib Exhibition Dashboard."""
import time
import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import serial
import streamlit as st
from config.settings import BAUD_RATE, DATA_RAW_GAS, DEFAULT_SERIAL_PORT, MODELS_DIR, STAGE_TO_ARDUINO_CMD
from src.features_gas import GAS_FEATURE_COLUMNS, engineer_gas_features
from src.fusion import fuse_modalities
from src.vision_features import VISION_FEATURE_NAMES, extract_features_from_bgr

st.set_page_config(page_title="SmartFresh Monitor", layout="wide")
st.title("SmartFresh — Multimodal Food Freshness Workbench")
st.caption("Experimental prototype for Science Fest 2026 (Eco-Sense & The Circular Blueprint)")

with st.sidebar:
    st.header("Operating Mode")
    mode = st.radio("Gas Input Source", ["Replay Recorded Trial CSV", "Live Arduino Serial"])
    serial_port = st.text_input("Serial Port", value=DEFAULT_SERIAL_PORT)
    gas_weight = st.slider("Gas Modality Weight", 0.0, 1.0, 0.55, 0.05)
    st.warning(
        "Scientific Guardrail: MQ135 is a broad VOC sensor influenced by ambient air, "
        "temperature, and humidity. Visual browning does not equal microbial food safety."
    )

gas_bundle = joblib.load(MODELS_DIR / "gas_rf_model.joblib") if (MODELS_DIR / "gas_rf_model.joblib").exists() else None
vis_bundle = joblib.load(MODELS_DIR / "vision_rf_model.joblib") if (MODELS_DIR / "vision_rf_model.joblib").exists() else None

col_gas, col_vis = st.columns(2)
gas_proba = None

with col_gas:
    st.subheader("1. Gas Modality (MQ135)")
    if mode == "Replay Recorded Trial CSV":
        csvs = sorted(DATA_RAW_GAS.glob("*.csv"))
        if not csvs:
            st.info("No trial CSVs found in data/raw_gas/. Run src/serial_logger.py first.")
        else:
            chosen = st.selectbox("Select recorded trial", csvs, format_func=lambda p: p.name)
            df = pd.read_csv(chosen)
            baseline = gas_bundle["baseline_adc"] if gas_bundle else float(df["raw_adc"].quantile(0.1))
            feat = engineer_gas_features(df, baseline_adc=baseline)
            fig, ax = plt.subplots(figsize=(7, 3.2))
            ax.plot(feat.index, feat["raw_adc"], label="Raw ADC", alpha=0.55)
            ax.plot(feat.index, feat["rolling_mean"], label="Rolling Mean", linewidth=2)
            ax.axhline(baseline, linestyle="--", label=f"Baseline ({baseline:.1f})")
            ax.set_ylabel("MQ135 ADC")
            ax.legend()
            st.pyplot(fig)
            if gas_bundle and not feat.empty:
                latest_x = feat[GAS_FEATURE_COLUMNS].iloc[[-1]]
                probs = gas_bundle["model"].predict_proba(latest_x)[0]
                gas_proba = dict(zip(gas_bundle["classes"], probs))
                st.metric("Gas Prediction", max(gas_proba, key=gas_proba.get))
    else:
        if st.button("Sample 12s Window from Arduino"):
            rows = []
            try:
                with serial.Serial(serial_port, BAUD_RATE, timeout=2) as ser:
                    time.sleep(2.0)
                    for _ in range(12):
                        line = ser.readline().decode("utf-8", errors="ignore").strip()
                        parts = line.split(",")
                        if len(parts) >= 2 and parts[1].strip().isdigit():
                            rows.append({
                                "timestamp_ms": int(parts[0].strip()),
                                "raw_adc": int(parts[1].strip()),
                                "mode": parts[2].strip() if len(parts) > 2 else "LOCAL",
                                "trial_id": "live_window",
                            })
                    if rows:
                        df_live = pd.DataFrame(rows)
                        baseline = gas_bundle["baseline_adc"] if gas_bundle else float(df_live["raw_adc"].min())
                        feat = engineer_gas_features(df_live, baseline_adc=baseline, exclude_warmup=False)
                        st.line_chart(feat[["raw_adc", "rolling_mean"]])
                        if gas_bundle and not feat.empty:
                            probs = gas_bundle["model"].predict_proba(feat[GAS_FEATURE_COLUMNS].iloc[[-1]])[0]
                            gas_proba = dict(zip(gas_bundle["classes"], probs))
                            pred_label = max(gas_proba, key=gas_proba.get)
                            st.metric("Live Gas Prediction", pred_label)
                            cmd = STAGE_TO_ARDUINO_CMD.get(pred_label, "L")
                            ser.write(f"{cmd}\\n".encode("utf-8"))
            except Exception as exc:
                st.error(f"Serial connection failed on {serial_port}: {exc}")

vis_proba = None
with col_vis:
    st.subheader("2. Visual Modality (Webcam / Photo)")
    snap = st.camera_input("Capture sample frame")
    if snap is not None:
        arr = np.frombuffer(snap.getvalue(), np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        feats = extract_features_from_bgr(bgr)
        if feats is not None and vis_bundle is not None:
            x_vis = pd.DataFrame([feats], columns=VISION_FEATURE_NAMES)
            probs = vis_bundle["model"].predict_proba(x_vis)[0]
            vis_proba = dict(zip(vis_bundle["classes"], probs))
            st.metric("Vision Prediction", max(vis_proba, key=vis_proba.get))

if gas_proba and vis_proba:
    st.divider()
    fused_label, fused_probs, diagnostic = fuse_modalities(gas_proba, vis_proba, gas_weight)
    st.subheader(f"3. Multimodal Fusion Result: {fused_label}")
    st.write(diagnostic)
    st.caption(f"Arduino closed-loop command ready: {STAGE_TO_ARDUINO_CMD.get(fused_label, 'L')}")
`,
  },
  {
    path: 'src/__init__.py',
    phase: 'Phase 0',
    language: 'python',
    summary: 'Marks src/ as a Python package so python -m src.<module> imports resolve cleanly.',
    content: `# Marks src as a Python package.\n`,
  },
  {
    path: 'config/__init__.py',
    phase: 'Phase 0',
    language: 'python',
    summary: 'Marks config/ as a Python package for clean relative imports.',
    content: `# Marks config as a Python package.\n`,
  },
];
