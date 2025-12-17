"""Export trained Linear SVM model for inference-time fusion.

This script:
- Loads `processed/all_trial_features_labeled.csv`
- Trains Linear SVM on the full dataset (same pipeline as train_supervised_baselines.py)
- Saves sklearn Pipeline (StandardScaler + LinearSVC) to `processed/models/gaze_svm.joblib`
- Saves class order to `processed/models/gaze_classes.json`

Hard constraints:
- Uses only `processed/all_trial_features_labeled.csv`
- Does not modify raw data or labels
- All randomness controlled via `random_state=42`
"""

from __future__ import annotations

import json
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


RANDOM_STATE = 42


def ensure_directories(base_dir: str = "processed") -> str:
    """Ensure models directory exists and return its path."""
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    return models_dir


def load_dataset(csv_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Load trial-level labeled dataset and return (X, y).

    - Uses only numeric feature columns
    - Excludes identifier / metadata and label columns
    - Target variable is `strategy_label`
    """
    df = pd.read_csv(csv_path)

    if "strategy_label" not in df.columns:
        raise ValueError("Column `strategy_label` not found in dataset.")

    y = df["strategy_label"].astype(str)

    # Keep only numeric columns as features
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Exclude obvious non-feature numeric columns
    exclude_cols: List[str] = []

    feature_cols = [c for c in numeric_cols if c not in exclude_cols]

    if not feature_cols:
        raise ValueError("No numeric feature columns found for modeling.")

    X = df[feature_cols].copy()
    return X, y


def get_class_order(y: pd.Series) -> List[str]:
    """Return deterministic class order (sorted alphabetically)."""
    classes = sorted(y.unique().tolist())
    return classes


def make_svm_pipeline() -> Pipeline:
    """Linear SVM (One-vs-Rest via LinearSVC, linear kernel)."""
    clf = LinearSVC(
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", clf),
        ]
    )


def main():
    """Train and export Linear SVM model."""
    print("=" * 80)
    print("Export Best Gaze Model (Linear SVM)")
    print("=" * 80)

    # Ensure directories exist
    models_dir = ensure_directories()
    model_path = os.path.join(models_dir, "gaze_svm.joblib")
    classes_path = os.path.join(models_dir, "gaze_classes.json")

    # Load dataset
    csv_path = "processed/all_trial_features_labeled.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Please ensure the dataset exists before running this script."
        )

    print(f"\nLoading dataset: {csv_path}")
    X, y = load_dataset(csv_path)
    print(f"Loaded {len(X)} trials with {len(X.columns)} features")

    # Get class order
    class_order = get_class_order(y)
    print(f"\nClass order: {class_order}")
    print(f"Class distribution:")
    print(y.value_counts().sort_index())

    # Train model on full dataset
    print("\nTraining Linear SVM on full dataset...")
    pipeline = make_svm_pipeline()
    pipeline.fit(X, y)
    print("Training complete.")

    # Save model
    print(f"\nSaving model to: {model_path}")
    joblib.dump(pipeline, model_path)
    print("Model saved.")

    # Save class order
    print(f"\nSaving class order to: {classes_path}")
    with open(classes_path, "w") as f:
        json.dump({"classes": class_order}, f, indent=2)
    print("Class order saved.")

    # Print summary
    print("\n" + "=" * 80)
    print("Export Summary")
    print("=" * 80)
    print(f"Model path: {model_path}")
    print(f"Class order: {class_order}")
    print(f"Feature columns ({len(X.columns)}): {list(X.columns)}")
    print("=" * 80)


if __name__ == "__main__":
    main()
