"""Phase 1: Gas time-series feature engineering."""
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
