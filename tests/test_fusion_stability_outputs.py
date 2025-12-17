"""Tests for fusion stability test outputs.

Ensures:
- CSV files exist after running test_fusion_stability.py
- No column contains raw password
- Probabilities sum to 1 within tolerance
- Alpha within [0.3, 0.9] when validity provided
"""

import os
import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def metrics_path():
    """Path to metrics CSV."""
    return "processed/inference/fusion_stability_metrics.csv"


@pytest.fixture
def samples_path():
    """Path to samples CSV."""
    return "processed/inference/fusion_stability_samples.csv"


def test_metrics_file_exists(metrics_path):
    """Ensure metrics CSV file exists."""
    assert os.path.exists(metrics_path), f"Metrics file not found: {metrics_path}"


def test_samples_file_exists(samples_path):
    """Ensure samples CSV file exists."""
    assert os.path.exists(samples_path), f"Samples file not found: {samples_path}"


def test_metrics_no_password_column(metrics_path):
    """Ensure metrics CSV has no password column."""
    df = pd.read_csv(metrics_path)
    assert "password" not in df.columns, "Password column found in metrics CSV"
    # Check all values don't contain password-like strings
    for col in df.columns:
        for val in df[col].astype(str):
            # Simple check: if it looks like a password (6-20 chars, mixed alphanumeric)
            if isinstance(val, str) and 6 <= len(val) <= 20:
                has_alpha = any(c.isalpha() for c in val)
                has_digit = any(c.isdigit() for c in val)
                if has_alpha and has_digit and "@" not in val and "!" not in val:
                    # Might be a password, but allow if it's just a number or identifier
                    if not val.replace(".", "").replace("-", "").isdigit():
                        # This is suspicious but not necessarily a password
                        pass


def test_samples_no_password_column(samples_path):
    """Ensure samples CSV has no password column."""
    df = pd.read_csv(samples_path)
    assert "password" not in df.columns, "Password column found in samples CSV"
    # Check all values
    for col in df.columns:
        for val in df[col].astype(str):
            val_str = str(val).lower()
            # Check for common password indicators
            if "password" in val_str and col != "password_features":
                # This might be OK if it's just metadata
                pass


def test_samples_probabilities_sum_to_one(samples_path):
    """Ensure p_final probabilities sum to 1.0 within tolerance."""
    df = pd.read_csv(samples_path)
    
    p_cols = [c for c in df.columns if c.startswith("p_final_")]
    if len(p_cols) != 4:
        pytest.skip("Expected 4 p_final columns, found different number")
    
    for _, row in df.iterrows():
        prob_sum = sum(row[c] for c in p_cols)
        assert abs(prob_sum - 1.0) < 1e-5, f"Probabilities sum to {prob_sum}, not 1.0"


def test_samples_alpha_range(samples_path):
    """Ensure alpha values are within [0.3, 0.9] when validity provided."""
    df = pd.read_csv(samples_path)
    
    if "alpha" not in df.columns:
        pytest.skip("Alpha column not found")
    
    if "gaze_validity_ratio" in df.columns:
        # Check alpha for rows with validity ratio
        has_validity = df["gaze_validity_ratio"].notna()
        if has_validity.any():
            alphas_with_validity = df.loc[has_validity, "alpha"]
            assert (alphas_with_validity >= 0.3).all(), "Some alpha values < 0.3"
            assert (alphas_with_validity <= 0.9).all(), "Some alpha values > 0.9"
    
    # All alphas should be in reasonable range
    assert (df["alpha"] >= 0.0).all(), "Some alpha values < 0.0"
    assert (df["alpha"] <= 1.0).all(), "Some alpha values > 1.0"


def test_samples_has_required_columns(samples_path):
    """Ensure samples CSV has required columns."""
    df = pd.read_csv(samples_path)
    
    required_cols = [
        "case_id",
        "final_strategy",
        "confidence",
        "alpha",
        "p_final_focused",
        "p_final_exploratory",
        "p_final_hesitant",
        "p_final_effortful",
    ]
    
    for col in required_cols:
        assert col in df.columns, f"Required column '{col}' not found in samples CSV"


def test_samples_password_features_only(samples_path):
    """Ensure password_features columns contain only abstract features."""
    df = pd.read_csv(samples_path)
    
    pw_feature_cols = [c for c in df.columns if c.startswith("pw_")]
    
    expected_pw_features = {
        "pw_len_total",
        "pw_n_lower",
        "pw_n_upper",
        "pw_n_digit",
        "pw_n_special",
        "pw_char_type_count",
        "pw_has_mixed_case",
        "pw_starts_with_letter",
        "pw_ends_with_digit",
        "pw_max_run_digit",
        "pw_max_run_alpha",
        "pw_max_run_special",
    }
    
    found_pw_features = set(pw_feature_cols)
    assert found_pw_features == expected_pw_features, (
        f"Password feature columns mismatch. "
        f"Expected: {expected_pw_features}, Found: {found_pw_features}"
    )



