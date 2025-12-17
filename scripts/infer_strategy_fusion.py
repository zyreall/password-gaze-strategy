"""Inference-time fusion of gaze model and password-based strategy predictions.

This script supports two modes:
- Mode A: Single JSON input from command line
- Mode B: CSV batch processing (requires external_id in both files)

Hard constraints:
- Never writes plaintext passwords to any file
- Deterministic outputs (random seed 42)
- Fails clearly if model artifact does not exist
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import joblib

# Add src to path for password_features import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.password_features import abstract_password, password_strategy_soft_scores


RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def ensure_directories(base_dir: str = "processed") -> str:
    """Ensure inference directory exists and return its path."""
    inference_dir = os.path.join(base_dir, "inference")
    os.makedirs(inference_dir, exist_ok=True)
    return inference_dir


def load_model(model_path: str, classes_path: str) -> tuple:
    """Load trained model and class order.

    Returns:
        (pipeline, class_order)
    """
    if not os.path.exists(model_path):
        # Try alternative path
        alt_path = model_path.replace("gaze_svm.joblib", "gaze_logreg.joblib")
        if os.path.exists(alt_path):
            model_path = alt_path
            print(f"Using alternative model: {alt_path}")
        else:
            raise FileNotFoundError(
                f"Model artifact not found: {model_path}\n"
                f"Alternative path also not found: {alt_path}\n"
                "Please run scripts/export_best_gaze_model.py first to train and export the model."
            )

    pipeline = joblib.load(model_path)
    print(f"Loaded model from: {model_path}")

    # Load class order
    if os.path.exists(classes_path):
        with open(classes_path, "r") as f:
            classes_data = json.load(f)
            class_order = classes_data["classes"]
    else:
        # Try to get from model if available
        if hasattr(pipeline.named_steps["clf"], "classes_"):
            class_order = pipeline.named_steps["clf"].classes_.tolist()
        else:
            raise FileNotFoundError(
                f"Class order file not found: {classes_path}\n"
                "Please ensure gaze_classes.json exists or model has classes_ attribute."
            )

    print(f"Class order: {class_order}")
    return pipeline, class_order


def get_gaze_probabilities(
    pipeline, X_gaze: pd.DataFrame, class_order: List[str]
) -> np.ndarray:
    """Get gaze strategy probabilities from model.

    Prefers predict_proba if available, else uses decision_function with softmax.
    """
    clf = pipeline.named_steps["clf"]

    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_gaze)
    elif hasattr(clf, "decision_function"):
        # Use decision_function margins and apply softmax
        margins = clf.decision_function(X_gaze)
        # Stable softmax
        margins_shifted = margins - np.max(margins, axis=1, keepdims=True)
        exp_margins = np.exp(margins_shifted)
        probs = exp_margins / np.sum(exp_margins, axis=1, keepdims=True)
    else:
        raise ValueError("Model does not support predict_proba or decision_function")

    return probs


def compute_fusion_weight(gaze_validity_ratio: Optional[float]) -> float:
    """Compute fusion weight alpha.

    If gaze_validity_ratio provided:
        alpha = clip(4.0 * gaze_validity_ratio, 0.3, 0.9)
    Else:
        alpha = 0.7 (default)
    """
    if gaze_validity_ratio is not None:
        alpha = np.clip(4.0 * gaze_validity_ratio, 0.3, 0.9)
    else:
        alpha = 0.7
    return float(alpha)


def recommendation(final_strategy: str, pw_features: Dict) -> str:
    """Generate recommendation text based on strategy and password features.

    Deterministic policy:
    - focused: recommend adding character type diversity; avoid common suffixes
    - hesitant: recommend avoiding long numeric suffix runs; suggest mixing types earlier
    - exploratory: recommend avoiding predictable templates; ensure sufficient length
    - effortful: recommend balancing complexity and memorability; avoid over-complication
    """
    pw_len_total = pw_features["pw_len_total"]
    pw_char_type_count = pw_features["pw_char_type_count"]
    pw_max_run_digit = pw_features["pw_max_run_digit"]

    if final_strategy == "focused":
        if pw_char_type_count <= 2:
            return "Consider adding character type diversity (mix letters, digits, special characters)."
        else:
            return "Avoid common password patterns and suffixes."
    elif final_strategy == "hesitant":
        if pw_max_run_digit >= 3:
            return "Avoid long numeric suffix runs. Mix character types earlier in the password."
        else:
            return "Consider mixing character types throughout the password, not just at the end."
    elif final_strategy == "exploratory":
        if pw_len_total < 8:
            return "Ensure sufficient password length (at least 8 characters)."
        else:
            return "Avoid predictable password templates. Vary character placement patterns."
    elif final_strategy == "effortful":
        if pw_char_type_count == 4 and pw_len_total >= 10:
            return "Balance complexity with memorability. Avoid over-complication that reduces usability."
        else:
            return "Consider balancing password complexity with ease of recall."
    else:
        return "Review password creation strategy based on security requirements."


def infer_single(
    pipeline,
    class_order: List[str],
    gaze_features: Dict[str, float],
    password: str,
    gaze_validity_ratio: Optional[float] = None,
) -> Dict:
    """Run inference for a single trial.

    Returns dictionary with all inference results (NO password).
    """
    # Prepare gaze features as DataFrame
    X_gaze = pd.DataFrame([gaze_features])

    # Get gaze probabilities
    probs_gaze = get_gaze_probabilities(pipeline, X_gaze, class_order)
    probs_gaze_dict = {class_order[i]: float(probs_gaze[0, i]) for i in range(len(class_order))}

    # Abstract password and get password probabilities
    pw_features = abstract_password(password)
    pw_scores = password_strategy_soft_scores(pw_features)
    probs_password = {
        "focused": pw_scores["focused"],
        "exploratory": pw_scores["exploratory"],
        "hesitant": pw_scores["hesitant"],
        "effortful": pw_scores["effortful"],
    }

    # Compute fusion weight
    alpha = compute_fusion_weight(gaze_validity_ratio)

    # Fuse probabilities
    probs_final = {}
    for strategy in class_order:
        p_gaze = probs_gaze_dict.get(strategy, 0.0)
        p_pw = probs_password.get(strategy, 0.0)
        probs_final[strategy] = alpha * p_gaze + (1 - alpha) * p_pw

    # Get final strategy and confidence
    final_strategy = max(probs_final.items(), key=lambda x: x[1])[0]
    confidence = probs_final[final_strategy]

    # Generate recommendation
    rec_text = recommendation(final_strategy, pw_features)

    return {
        "final_strategy": final_strategy,
        "confidence": confidence,
        "p_gaze": probs_gaze_dict,
        "p_password": probs_password,
        "p_final": probs_final,
        "alpha": alpha,
        "password_features": pw_features,
        "recommendation": rec_text,
    }


def infer_batch(
    pipeline,
    class_order: List[str],
    gaze_csv: str,
    password_csv: str,
    external_id_col: str,
) -> pd.DataFrame:
    """Run batch inference on CSV files.

    Requires external_id column in both files.
    """
    df_gaze = pd.read_csv(gaze_csv)
    df_password = pd.read_csv(password_csv)

    if external_id_col not in df_gaze.columns:
        raise ValueError(f"Column '{external_id_col}' not found in gaze CSV: {gaze_csv}")
    if external_id_col not in df_password.columns:
        raise ValueError(f"Column '{external_id_col}' not found in password CSV: {password_csv}")

    if "password" not in df_password.columns:
        raise ValueError(f"Column 'password' not found in password CSV: {password_csv}")

    # Merge on external_id
    df_merged = df_gaze.merge(
        df_password[[external_id_col, "password"]],
        on=external_id_col,
        how="inner",
    )

    if len(df_merged) == 0:
        raise ValueError("No matching rows found after merging on external_id")

    # Get gaze feature columns (numeric columns excluding external_id)
    gaze_feature_cols = [
        c for c in df_gaze.columns
        if c != external_id_col and pd.api.types.is_numeric_dtype(df_gaze[c])
    ]

    results = []
    for _, row in df_merged.iterrows():
        gaze_features = {col: row[col] for col in gaze_feature_cols}
        password = str(row["password"])
        gaze_validity_ratio = row.get("gaze_validity_ratio", None)

        result = infer_single(
            pipeline, class_order, gaze_features, password, gaze_validity_ratio
        )
        result[external_id_col] = row[external_id_col]
        results.append(result)

    return pd.DataFrame(results)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Inference-time fusion of gaze and password strategy predictions"
    )
    parser.add_argument(
        "--input_json",
        type=str,
        help="Mode A: JSON string with gaze_features, password, optional gaze_validity_ratio",
    )
    parser.add_argument(
        "--gaze_csv",
        type=str,
        help="Mode B: CSV file with gaze trial-level features",
    )
    parser.add_argument(
        "--password_csv",
        type=str,
        help="Mode B: CSV file with passwords (must have 'password' column)",
    )
    parser.add_argument(
        "--external_id",
        type=str,
        default="external_id",
        help="Mode B: Column name for joining gaze and password CSVs",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="processed/models/gaze_svm.joblib",
        help="Path to trained model artifact",
    )
    parser.add_argument(
        "--classes_path",
        type=str,
        default="processed/models/gaze_classes.json",
        help="Path to class order JSON file",
    )

    args = parser.parse_args()

    # Determine mode
    mode_a = args.input_json is not None
    mode_b = args.gaze_csv is not None and args.password_csv is not None

    if not (mode_a or mode_b):
        parser.error("Must provide either --input_json (Mode A) or both --gaze_csv and --password_csv (Mode B)")

    if mode_a and mode_b:
        parser.error("Cannot use both Mode A and Mode B simultaneously")

    # Load model
    print("Loading model...")
    pipeline, class_order = load_model(args.model_path, args.classes_path)

    # Ensure output directory
    inference_dir = ensure_directories()

    if mode_a:
        # Mode A: Single JSON input
        print("\nMode A: Single JSON input")
        try:
            input_data = json.loads(args.input_json)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON input: {e}")

        gaze_features = input_data.get("gaze_features", {})
        password = input_data.get("password", "")
        gaze_validity_ratio = input_data.get("gaze_validity_ratio", None)

        if not gaze_features:
            raise ValueError("gaze_features must be provided in input JSON")

        if not password:
            raise ValueError("password must be provided in input JSON")

        result = infer_single(
            pipeline, class_order, gaze_features, password, gaze_validity_ratio
        )

        # Save to JSON (NO password)
        output_path = os.path.join(inference_dir, "inference_results.json")
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2)

        print(f"\nResults saved to: {output_path}")
        print(f"Final strategy: {result['final_strategy']}")
        print(f"Confidence: {result['confidence']:.3f}")

    else:
        # Mode B: CSV batch
        print("\nMode B: CSV batch processing")
        print(f"Gaze CSV: {args.gaze_csv}")
        print(f"Password CSV: {args.password_csv}")
        print(f"External ID column: {args.external_id}")

        df_results = infer_batch(
            pipeline,
            class_order,
            args.gaze_csv,
            args.password_csv,
            args.external_id,
        )

        # Save to CSV (NO password)
        output_path = os.path.join(inference_dir, "inference_results.csv")
        df_results.to_csv(output_path, index=False)

        print(f"\nResults saved to: {output_path}")
        print(f"Processed {len(df_results)} trials")

    print("\n" + "=" * 80)
    print("Inference Complete")
    print("=" * 80)
    print(f"Model path: {args.model_path}")
    print(f"Output path: {output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()



