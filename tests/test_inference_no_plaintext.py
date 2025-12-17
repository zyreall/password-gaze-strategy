"""Tests to ensure inference outputs never contain plaintext passwords.

Ensures:
- Output JSON does not contain the password string
- Output CSV does not contain password column
"""

import json
import os
import tempfile
import pytest
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import sys

# Add scripts to path for import
scripts_dir = os.path.join(os.path.dirname(__file__), "..", "scripts")
sys.path.insert(0, scripts_dir)


@pytest.fixture
def dummy_model():
    """Create a dummy trained model for testing."""
    # Create minimal pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearSVC(random_state=42, class_weight="balanced")),
    ])

    # Create dummy training data
    import numpy as np
    X_dummy = np.random.randn(10, 5)
    y_dummy = np.array(["focused"] * 5 + ["exploratory"] * 5)

    pipeline.fit(X_dummy, y_dummy)

    return pipeline, ["exploratory", "focused"]  # sorted order


def test_inference_json_no_password(dummy_model):
    """Ensure inference JSON output does not contain password string."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("infer_strategy_fusion", os.path.join(scripts_dir, "infer_strategy_fusion.py"))
    infer_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(infer_module)

    pipeline, class_order = dummy_model

    test_password = "MySecretPassword123!!"
    gaze_features = {
        "valid_left_ratio": 0.18,
        "fixation_count": 5000,
        "gaze_dispersion": 200.0,
        "pupil_mean": 3.5,
    }

    result = infer_module.infer_single(
        pipeline,
        class_order,
        gaze_features,
        test_password,
        gaze_validity_ratio=0.18,
    )

    # Convert result to JSON string
    result_json = json.dumps(result)

    # Assert password is NOT in JSON
    assert test_password not in result_json, "Password found in output JSON"

    # Assert password is NOT in any value
    for key, value in result.items():
        value_str = str(value)
        assert test_password not in value_str, f"Password found in result['{key}']"

    # Assert password_features does not contain raw password
    pw_features = result["password_features"]
    for key, value in pw_features.items():
        value_str = str(value)
        assert test_password not in value_str, f"Password found in password_features['{key}']"


def test_inference_csv_no_password_column(dummy_model):
    """Ensure inference CSV output does not contain password column."""
    pipeline, class_order = dummy_model

    # Create dummy CSV files
    with tempfile.TemporaryDirectory() as tmpdir:
        gaze_csv = os.path.join(tmpdir, "gaze.csv")
        password_csv = os.path.join(tmpdir, "password.csv")

        # Create gaze CSV
        df_gaze = pd.DataFrame({
            "external_id": ["trial1", "trial2"],
            "valid_left_ratio": [0.18, 0.20],
            "fixation_count": [5000, 6000],
            "gaze_dispersion": [200.0, 250.0],
            "pupil_mean": [3.5, 3.8],
        })
        df_gaze.to_csv(gaze_csv, index=False)

        # Create password CSV
        df_password = pd.DataFrame({
            "external_id": ["trial1", "trial2"],
            "password": ["MySecret123!!", "AnotherPass456"],
        })
        df_password.to_csv(password_csv, index=False)

        # Run batch inference
        import importlib.util
        spec = importlib.util.spec_from_file_location("infer_strategy_fusion", os.path.join(scripts_dir, "infer_strategy_fusion.py"))
        infer_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(infer_module)

        df_results = infer_module.infer_batch(
            pipeline,
            class_order,
            gaze_csv,
            password_csv,
            "external_id",
        )

        # Assert password column is NOT in results
        assert "password" not in df_results.columns, "Password column found in output CSV"

        # Assert password strings are NOT in any column
        results_str = df_results.to_string()
        assert "MySecret123!!" not in results_str, "Password found in output CSV"
        assert "AnotherPass456" not in results_str, "Password found in output CSV"

