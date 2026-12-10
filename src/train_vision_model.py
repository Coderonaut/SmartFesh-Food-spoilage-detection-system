"""Phase 3: Train Vision Classifier from data/raw_images/<label>/."""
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
