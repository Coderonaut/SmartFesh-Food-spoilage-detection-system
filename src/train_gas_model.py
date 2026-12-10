"""Phase 2: Train and evaluate Decision Tree and Random Forest on gas trials."""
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
    baseline_adc = (
        float(baseline_rows["raw_adc"].mean())
        if not baseline_rows.empty
        else float(df["raw_adc"].quantile(0.1))
    )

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
    print("\n--- Decision Tree Rules ---")
    print(export_text(dt, feature_names=GAS_FEATURE_COLUMNS))
    print("Decision Tree Accuracy:", round(accuracy_score(y_test, dt.predict(X_test)), 4))

    rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    print("\n--- Random Forest Report ---")
    print("Random Forest Accuracy:", round(accuracy_score(y_test, rf_preds), 4))
    print(classification_report(y_test, rf_preds))
    print("Confusion Matrix:\n", confusion_matrix(y_test, rf_preds, labels=rf.classes_))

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
