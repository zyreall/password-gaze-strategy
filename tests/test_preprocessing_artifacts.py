"""Tests for preprocessing pipeline artifacts."""

import pandas as pd
import pytest

from tests.conftest import read_csv_safe


def test_processed_csv_exists(processed_data_path):
    """Test that processed CSV file exists."""
    if not processed_data_path.exists():
        pytest.skip(
            f"Processed data file not found: {processed_data_path}\n"
            f"Please run the preprocessing pipeline first:\n"
            f"  python -m src.pipeline.preprocess_all \\\n"
            f"    --raw_dir data/raw \\\n"
            f"    --out_csv data/processed/trials_processed.csv \\\n"
            f"    --manifest outputs/reports/preprocess_manifest.json"
        )
    
    assert processed_data_path.exists()
    assert processed_data_path.stat().st_size > 0, "File is empty"


def test_processed_csv_loadable(processed_data_path):
    """Test that processed CSV can be loaded with pandas."""
    if not processed_data_path.exists():
        pytest.skip("Processed data file not found (see test_processed_csv_exists)")
    
    df = read_csv_safe(processed_data_path)
    assert df is not None
    assert len(df) > 0, "DataFrame is empty"


def test_processed_csv_required_columns(processed_data_path):
    """Test that processed CSV contains required columns."""
    if not processed_data_path.exists():
        pytest.skip("Processed data file not found")
    
    df = read_csv_safe(processed_data_path)
    if df is None:
        pytest.skip("Could not load CSV")
    
    required_columns = [
        'trial_id',
        'participant_id',
        'sample_count',
        'gaze_valid_ratio',
        'fixation_count',
        'saccade_count',
        'pupil_mean',
        'gaze_x_missing_rate',
        'gaze_y_missing_rate',
    ]
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    assert len(missing_columns) == 0, f"Missing required columns: {missing_columns}"


def test_processed_csv_numeric_columns(processed_data_path):
    """Test that numeric columns are actually numeric."""
    if not processed_data_path.exists():
        pytest.skip("Processed data file not found")
    
    df = read_csv_safe(processed_data_path)
    if df is None:
        pytest.skip("Could not load CSV")
    
    numeric_columns = [
        'sample_count',
        'gaze_valid_ratio',
        'fixation_count',
        'saccade_count',
        'pupil_mean',
        'gaze_x_missing_rate',
        'gaze_y_missing_rate',
    ]
    
    for col in numeric_columns:
        if col in df.columns:
            # Try to convert to numeric
            try:
                pd.to_numeric(df[col], errors='raise')
            except (ValueError, TypeError) as e:
                pytest.fail(f"Column '{col}' is not numeric: {e}")


def test_processed_csv_non_empty(processed_data_path):
    """Test that processed CSV has at least one row."""
    if not processed_data_path.exists():
        pytest.skip("Processed data file not found")
    
    df = read_csv_safe(processed_data_path)
    if df is None:
        pytest.skip("Could not load CSV")
    
    assert len(df) > 0, "DataFrame has no rows"


def test_processed_csv_identifiers_unique(processed_data_path):
    """Test that trial_id values are unique."""
    if not processed_data_path.exists():
        pytest.skip("Processed data file not found")
    
    df = read_csv_safe(processed_data_path)
    if df is None:
        pytest.skip("Could not load CSV")
    
    if 'trial_id' in df.columns:
        assert df['trial_id'].nunique() == len(df), "trial_id values are not unique"

