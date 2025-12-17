"""Test fusion system stability, reliability, and privacy compliance.

This script:
- Generates 200 synthetic passwords in-memory (no persistence)
- Tests 3 gaze regimes (high-confidence, ambiguous with noise, low-quality)
- Runs fusion inference in-process
- Computes stability/reliability metrics
- Performs privacy compliance audit

Hard constraints:
- Never writes plaintext passwords to disk
- Deterministic (random seed 42)
- Fails loudly if plaintext detected in outputs
"""

from __future__ import annotations

import json
import os
import random
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import joblib

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.password_features import abstract_password, password_strategy_soft_scores
from scripts.infer_strategy_fusion import (
    load_model,
    get_gaze_probabilities,
    compute_fusion_weight,
    recommendation,
)


RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def generate_synthetic_passwords() -> List[str]:
    """Generate 200 synthetic passwords across 4 strategy-like categories.

    Returns list of passwords (in-memory only, never persisted).
    """
    passwords = []

    # Category 1: Simple lower-only (focused-like) - 50 passwords
    for i in range(50):
        length = random.randint(6, 10)
        pw = "".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=length))
        passwords.append(pw)

    # Category 2: Lower+digits suffix with long digit run (hesitant-like) - 50 passwords
    for i in range(50):
        alpha_part = "".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=random.randint(4, 8)))
        digit_run = random.randint(3, 6)
        digits = "".join(random.choices("0123456789", k=digit_run))
        passwords.append(alpha_part + digits)

    # Category 3: Mixed-case + digits + special (effortful-like) - 50 passwords
    for i in range(50):
        length = random.randint(10, 16)
        chars = []
        # Ensure at least one of each type
        chars.append(random.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
        chars.append(random.choice("abcdefghijklmnopqrstuvwxyz"))
        chars.append(random.choice("0123456789"))
        chars.append(random.choice("!@#$%^&*"))
        # Fill rest randomly
        all_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!@#$%^&*"
        chars.extend(random.choices(all_chars, k=length - 4))
        random.shuffle(chars)
        passwords.append("".join(chars))

    # Category 4: Multi-type but shorter/varied patterns (exploratory-like) - 50 passwords
    for i in range(50):
        length = random.randint(8, 12)
        pattern_type = random.choice(["mixed", "digits_middle", "special_end"])
        if pattern_type == "mixed":
            all_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
            pw = "".join(random.choices(all_chars, k=length))
        elif pattern_type == "digits_middle":
            alpha1 = "".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=length // 3))
            digits = "".join(random.choices("0123456789", k=length // 3))
            alpha2 = "".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=length - len(alpha1) - len(digits)))
            pw = alpha1 + digits + alpha2
        else:  # special_end
            alpha = "".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=length - 2))
            special = "".join(random.choices("!@#$%^&*", k=2))
            pw = alpha + special
        passwords.append(pw)

    return passwords


def get_gaze_feature_template(csv_path: str) -> Tuple[Dict[str, float], List[str]]:
    """Get gaze feature template from real data or create minimal template.

    Returns:
        (gaze_feature_dict, feature_column_names)
    """
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path, nrows=5)
        # Get numeric columns (excluding identifiers and labels)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude = ["n_rows"]  # Can exclude if needed, but keeping for now
        feature_cols = [c for c in numeric_cols if c not in exclude]

        # Use first row as template
        template = df.iloc[0][feature_cols].to_dict()
        return template, feature_cols
    else:
        # Create minimal template with zeros
        feature_cols = [
            "n_rows", "valid_left_ratio", "valid_right_ratio",
            "fixation_count", "saccade_count", "fixation_ratio", "saccade_ratio",
            "gaze_event_duration_mean", "gaze_event_duration_std",
            "gaze_dispersion", "fixation_dispersion",
            "pupil_mean", "pupil_std",
            "focused_score", "exploratory_score", "effortful_score", "hesitant_score",
        ]
        template = {col: 0.0 for col in feature_cols}
        return template, feature_cols


def add_gaze_noise(gaze_features: Dict[str, float], feature_cols: List[str], sigma: float) -> Dict[str, float]:
    """Add Gaussian noise to gaze features."""
    noisy = gaze_features.copy()
    for col in feature_cols:
        if col in noisy:
            noisy[col] += np.random.normal(0, sigma)
            # Keep ratios in [0, 1]
            if "ratio" in col.lower():
                noisy[col] = np.clip(noisy[col], 0.0, 1.0)
            # Keep counts non-negative
            elif "count" in col.lower():
                noisy[col] = max(0.0, noisy[col])
    return noisy


def compute_entropy(probs: Dict[str, float]) -> float:
    """Compute Shannon entropy of probability distribution."""
    probs_array = np.array([probs.get(c, 0.0) for c in sorted(probs.keys())])
    probs_array = probs_array[probs_array > 0]  # Remove zeros
    if len(probs_array) == 0:
        return 0.0
    return float(-np.sum(probs_array * np.log(probs_array)))


def run_fusion_inference(
    pipeline,
    class_order: List[str],
    gaze_features: Dict[str, float],
    password: str,
    gaze_validity_ratio: float | None = None,
) -> Dict:
    """Run fusion inference and return full results including raw margins."""
    # Prepare gaze features as DataFrame
    X_gaze = pd.DataFrame([gaze_features])

    # Get gaze probabilities and raw margins
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "decision_function"):
        margins = clf.decision_function(X_gaze)[0]
        margins_dict = {class_order[i]: float(margins[i]) for i in range(len(class_order))}
    else:
        margins_dict = {c: 0.0 for c in class_order}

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

    # Get gaze and password top strategies
    gaze_strategy = max(probs_gaze_dict.items(), key=lambda x: x[1])[0]
    password_strategy = max(probs_password.items(), key=lambda x: x[1])[0]

    return {
        "final_strategy": final_strategy,
        "confidence": confidence,
        "gaze_strategy": gaze_strategy,
        "password_strategy": password_strategy,
        "p_gaze": probs_gaze_dict,
        "p_password": probs_password,
        "p_final": probs_final,
        "alpha": alpha,
        "password_features": pw_features,
        "gaze_margins": margins_dict,
        "gaze_validity_ratio": gaze_validity_ratio,
    }


def privacy_audit(output_dir: str, synthetic_passwords: List[str]) -> bool:
    """Scan all files in output_dir for plaintext passwords.

    Returns True if no violations found, False otherwise.
    """
    violations = []
    output_dir = os.path.abspath(output_dir)

    for root, dirs, files in os.walk(output_dir):
        for filename in files:
            filepath = os.path.join(root, filename)
            try:
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                    lines = content.split("\n")

                # Check for synthetic passwords
                for pw in synthetic_passwords:
                    if pw in content:
                        violations.append((filepath, f"Contains password: {pw[:20]}..."))

                # Check for suspicious patterns (simple heuristic)
                for i, line in enumerate(lines, 1):
                    # Check for mixed alphanumeric patterns that look like passwords
                    if len(line) >= 6 and len(line) <= 20:
                        has_alpha = any(c.isalpha() for c in line)
                        has_digit = any(c.isdigit() for c in line)
                        has_special = any(c in "!@#$%^&*" for c in line)
                        if has_alpha and (has_digit or has_special):
                            # Could be a password, but check if it's in our synthetic list
                            if line.strip() not in synthetic_passwords:
                                # Might be false positive, but flag it
                                if "@" in line or "!" in line:
                                    violations.append((filepath, f"Line {i}: Suspicious pattern: {line[:50]}"))

            except Exception as e:
                # Skip binary files or unreadable files
                continue

    if violations:
        print("\n" + "=" * 80)
        print("PRIVACY VIOLATION DETECTED!")
        print("=" * 80)
        for filepath, reason in violations:
            print(f"File: {filepath}")
            print(f"Reason: {reason}")
            print()
        return False

    return True


def main():
    """Main test runner."""
    print("=" * 80)
    print("Fusion System Stability Test")
    print("=" * 80)

    # Set random seeds
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    # Ensure output directory
    inference_dir = os.path.join("processed", "inference")
    os.makedirs(inference_dir, exist_ok=True)

    # Load model
    model_path = "processed/models/gaze_svm.joblib"
    classes_path = "processed/models/gaze_classes.json"
    print("\nLoading model...")
    pipeline, class_order = load_model(model_path, classes_path)

    # Generate synthetic passwords (in-memory only)
    print("\nGenerating 200 synthetic passwords (in-memory only)...")
    synthetic_passwords = generate_synthetic_passwords()
    print(f"Generated {len(synthetic_passwords)} passwords")

    # Get gaze feature template
    csv_path = "processed/all_trial_features_labeled.csv"
    gaze_template, feature_cols = get_gaze_feature_template(csv_path)
    print(f"\nUsing gaze feature template with {len(feature_cols)} features")

    # Prepare test cases
    all_results = []
    flip_test_cases = []

    print("\nRunning fusion inference tests...")

    # Regime 1: High-confidence gaze (use template as-is)
    print("  Regime 1: High-confidence gaze...")
    for i, password in enumerate(synthetic_passwords[:67]):  # ~1/3 of cases
        result = run_fusion_inference(
            pipeline, class_order, gaze_template.copy(), password, gaze_validity_ratio=0.20
        )
        result["case_id"] = i
        result["regime"] = "high_confidence"
        result["gaze_validity_ratio"] = 0.20
        all_results.append(result)
        if i < 50:
            flip_test_cases.append((i, password, gaze_template.copy()))

    # Regime 2: Ambiguous gaze (add noise)
    print("  Regime 2: Ambiguous gaze (with noise)...")
    sigma = 0.01  # Small noise
    for i, password in enumerate(synthetic_passwords[67:134], start=67):  # ~1/3 of cases
        noisy_gaze = add_gaze_noise(gaze_template.copy(), feature_cols, sigma)
        result = run_fusion_inference(
            pipeline, class_order, noisy_gaze, password, gaze_validity_ratio=0.18
        )
        result["case_id"] = i
        result["regime"] = "ambiguous"
        result["gaze_validity_ratio"] = 0.18
        all_results.append(result)
        if len(flip_test_cases) < 50:
            flip_test_cases.append((i, password, noisy_gaze))

    # Regime 3: Low-quality gaze (varying validity)
    print("  Regime 3: Low-quality gaze (varying validity)...")
    validity_ratios = [0.08, 0.12, 0.18, 0.25, 0.30]
    for i, password in enumerate(synthetic_passwords[134:], start=134):  # Remaining cases
        validity = validity_ratios[i % len(validity_ratios)]
        result = run_fusion_inference(
            pipeline, class_order, gaze_template.copy(), password, gaze_validity_ratio=validity
        )
        result["case_id"] = i
        result["regime"] = "low_quality"
        result["gaze_validity_ratio"] = validity
        all_results.append(result)

    print(f"\nCompleted {len(all_results)} test cases")

    # Compute flip rate for subset
    print("\nComputing flip rate under noise...")
    flip_count = 0
    total_flips = 0
    K = min(50, len(flip_test_cases))
    n_perturbations = 20

    for case_id, password, base_gaze in flip_test_cases[:K]:
        base_result = run_fusion_inference(
            pipeline, class_order, base_gaze.copy(), password, gaze_validity_ratio=0.18
        )
        base_strategy = base_result["final_strategy"]

        flips = 0
        for _ in range(n_perturbations):
            noisy_gaze = add_gaze_noise(base_gaze.copy(), feature_cols, sigma=0.01)
            perturbed_result = run_fusion_inference(
                pipeline, class_order, noisy_gaze, password, gaze_validity_ratio=0.18
            )
            if perturbed_result["final_strategy"] != base_strategy:
                flips += 1

        flip_count += flips
        total_flips += n_perturbations

    flip_rate = flip_count / total_flips if total_flips > 0 else 0.0

    # Compute aggregate metrics
    print("\nComputing aggregate metrics...")
    alphas = [r["alpha"] for r in all_results]
    final_strategies = [r["final_strategy"] for r in all_results]
    confidences = [r["confidence"] for r in all_results]

    # Agreement rates
    gaze_agreement = sum(
        1 for r in all_results if r["final_strategy"] == r["gaze_strategy"]
    ) / len(all_results)
    password_agreement = sum(
        1 for r in all_results if r["final_strategy"] == r["password_strategy"]
    ) / len(all_results)

    # Entropy stats
    entropies_gaze = [compute_entropy(r["p_gaze"]) for r in all_results]
    entropies_password = [compute_entropy(r["p_password"]) for r in all_results]
    entropies_final = [compute_entropy(r["p_final"]) for r in all_results]

    # Strategy distribution
    strategy_counts = {}
    for s in class_order:
        strategy_counts[s] = final_strategies.count(s)

    # Save metrics CSV
    metrics_data = {
        "n_cases": [len(all_results)],
        "alpha_mean": [np.mean(alphas)],
        "alpha_std": [np.std(alphas)],
        "alpha_min": [np.min(alphas)],
        "alpha_max": [np.max(alphas)],
        "flip_rate_under_noise": [flip_rate],
        "agreement_gaze_vs_final": [gaze_agreement],
        "agreement_password_vs_final": [password_agreement],
        "mean_confidence": [np.mean(confidences)],
        "std_confidence": [np.std(confidences)],
        "confidence_q25": [np.percentile(confidences, 25)],
        "confidence_q50": [np.percentile(confidences, 50)],
        "confidence_q75": [np.percentile(confidences, 75)],
        "mean_entropy_gaze": [np.mean(entropies_gaze)],
        "mean_entropy_password": [np.mean(entropies_password)],
        "mean_entropy_final": [np.mean(entropies_final)],
    }
    for strategy in class_order:
        metrics_data[f"count_{strategy}"] = [strategy_counts.get(strategy, 0)]

    metrics_df = pd.DataFrame(metrics_data)
    metrics_path = os.path.join(inference_dir, "fusion_stability_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nSaved metrics to: {metrics_path}")

    # Save sample cases (first 50, no passwords)
    sample_results = []
    for r in all_results[:50]:
        sample = {
            "case_id": r["case_id"],
            "regime": r["regime"],
            "gaze_validity_ratio": r.get("gaze_validity_ratio", None),
            "alpha": r["alpha"],
            "final_strategy": r["final_strategy"],
            "confidence": r["confidence"],
            "p_final_focused": r["p_final"].get("focused", 0.0),
            "p_final_exploratory": r["p_final"].get("exploratory", 0.0),
            "p_final_hesitant": r["p_final"].get("hesitant", 0.0),
            "p_final_effortful": r["p_final"].get("effortful", 0.0),
            "gaze_margin_focused": r["gaze_margins"].get("focused", 0.0),
            "gaze_margin_exploratory": r["gaze_margins"].get("exploratory", 0.0),
            "gaze_margin_hesitant": r["gaze_margins"].get("hesitant", 0.0),
            "gaze_margin_effortful": r["gaze_margins"].get("effortful", 0.0),
        }
        # Add password features
        for key, value in r["password_features"].items():
            sample[key] = value
        sample_results.append(sample)

    samples_df = pd.DataFrame(sample_results)
    samples_path = os.path.join(inference_dir, "fusion_stability_samples.csv")
    samples_df.to_csv(samples_path, index=False)
    print(f"Saved samples to: {samples_path}")

    # Privacy audit
    print("\nRunning privacy audit...")
    audit_passed = privacy_audit(inference_dir, synthetic_passwords)
    if not audit_passed:
        print("\n❌ PRIVACY AUDIT FAILED - ABORTING")
        sys.exit(1)

    audit_path = os.path.join(inference_dir, "privacy_audit.txt")
    with open(audit_path, "w") as f:
        f.write("Privacy Audit Report\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Scanned directory: {inference_dir}\n")
        f.write(f"Number of synthetic passwords checked: {len(synthetic_passwords)}\n")
        f.write(f"Status: PASSED\n")
        f.write("\nNo plaintext passwords detected in output files.\n")
        f.write("All outputs contain only abstract features.\n")
    print(f"Privacy audit passed. Report saved to: {audit_path}")

    # Print summary
    print("\n" + "=" * 80)
    print("Summary Metrics")
    print("=" * 80)
    print(f"Total test cases: {len(all_results)}")
    print(f"Flip rate under noise: {flip_rate:.3f}")
    print(f"Mean confidence: {np.mean(confidences):.3f} ± {np.std(confidences):.3f}")
    print(f"Agreement (gaze vs final): {gaze_agreement:.3f}")
    print(f"Agreement (password vs final): {password_agreement:.3f}")
    print(f"Alpha range: [{np.min(alphas):.3f}, {np.max(alphas):.3f}]")
    print(f"Mean entropy (gaze): {np.mean(entropies_gaze):.3f}")
    print(f"Mean entropy (password): {np.mean(entropies_password):.3f}")
    print(f"Mean entropy (final): {np.mean(entropies_final):.3f}")
    print("\nStrategy distribution:")
    for strategy in class_order:
        count = strategy_counts.get(strategy, 0)
        print(f"  {strategy}: {count} ({count/len(all_results)*100:.1f}%)")
    print("\n" + "=" * 80)
    print("Output Files")
    print("=" * 80)
    print(f"Metrics CSV: {metrics_path}")
    print(f"Samples CSV: {samples_path}")
    print(f"Privacy audit: {audit_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()

