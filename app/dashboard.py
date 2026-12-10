"""Phase 2 & 4: SmartFresh Streamlit + Matplotlib Exhibition Dashboard."""
import time
import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import serial
import streamlit as st
from config.settings import (
    BAUD_RATE,
    DATA_RAW_GAS,
    DEFAULT_SERIAL_PORT,
    MODELS_DIR,
    STAGE_TO_ARDUINO_CMD,
)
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

gas_bundle = (
    joblib.load(MODELS_DIR / "gas_rf_model.joblib")
    if (MODELS_DIR / "gas_rf_model.joblib").exists()
    else None
)
vis_bundle = (
    joblib.load(MODELS_DIR / "vision_rf_model.joblib")
    if (MODELS_DIR / "vision_rf_model.joblib").exists()
    else None
)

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
            baseline = (
                gas_bundle["baseline_adc"] if gas_bundle else float(df["raw_adc"].quantile(0.1))
            )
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
                            rows.append(
                                {
                                    "timestamp_ms": int(parts[0].strip()),
                                    "raw_adc": int(parts[1].strip()),
                                    "mode": parts[2].strip() if len(parts) > 2 else "LOCAL",
                                    "trial_id": "live_window",
                                }
                            )
                    if rows:
                        df_live = pd.DataFrame(rows)
                        baseline = (
                            gas_bundle["baseline_adc"]
                            if gas_bundle
                            else float(df_live["raw_adc"].min())
                        )
                        feat = engineer_gas_features(
                            df_live, baseline_adc=baseline, exclude_warmup=False
                        )
                        st.line_chart(feat[["raw_adc", "rolling_mean"]])
                        if gas_bundle and not feat.empty:
                            probs = gas_bundle["model"].predict_proba(
                                feat[GAS_FEATURE_COLUMNS].iloc[[-1]]
                            )[0]
                            gas_proba = dict(zip(gas_bundle["classes"], probs))
                            pred_label = max(gas_proba, key=gas_proba.get)
                            st.metric("Live Gas Prediction", pred_label)
                            cmd = STAGE_TO_ARDUINO_CMD.get(pred_label, "L")
                            ser.write(f"{cmd}\n".encode("utf-8"))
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
