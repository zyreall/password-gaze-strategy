"""Tests for feature extraction pipeline."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil

from src.features.build_trials_features import identify_sensitive_columns, extract_trial_features


def test_sensitive_columns_detection():
    """Test that sensitive columns are correctly identified."""
    df = pd.DataFrame({
        'password': [1, 2, 3],
        'gaze_x': [100, 200, 300],
        'Please enter a password': ['a', 'b', 'c'],
        'input_string': ['x', 'y', 'z'],
        'Gaze point X': [10, 20, 30],
        'typed_text': ['p1', 'p2', 'p3'],
    })
    
    sensitive = identify_sensitive_columns(df)
    
    assert 'password' in sensitive
    assert 'Please enter a password' in sensitive
    assert 'input_string' in sensitive
    assert 'typed_text' in sensitive
    assert 'gaze_x' not in sensitive
    assert 'Gaze point X' not in sensitive


def test_trial_feature_extraction():
    """Test that trial features are extracted correctly."""
    # Create synthetic gaze data
    np.random.seed(42)
    n_samples = 100
    
    df = pd.DataFrame({
        'Participant name': [1] * 50 + [2] * 50,
        'Recording name': ['R1'] * 50 + ['R2'] * 50,
        'Eye movement type': ['Fixation'] * 30 + ['Saccade'] * 20 + ['Fixation'] * 30 + ['Saccade'] * 20,
        'Gaze event duration': np.random.randint(50, 500, n_samples),
        'Gaze point X': np.random.randn(n_samples) * 100 + 500,
        'Gaze point Y': np.random.randn(n_samples) * 100 + 500,
        'Fixation point X': np.random.randn(n_samples) * 50 + 500,
        'Fixation point Y': np.random.randn(n_samples) * 50 + 500,
        'Pupil diameter left': np.random.randn(n_samples) * 2 + 4,
        'Pupil diameter right': np.random.randn(n_samples) * 2 + 4,
        'Validity left': ['Valid'] * 40 + ['Invalid'] * 10 + ['Valid'] * 40 + ['Invalid'] * 10,
        'Validity right': ['Valid'] * 45 + ['Invalid'] * 5 + ['Valid'] * 45 + ['Invalid'] * 5,
        'passwordType': ['strong'] * 50 + ['weak'] * 50,
    })
    
    features_df = extract_trial_features(df)
    
    # Check structure
    assert len(features_df) == 2  # Two trials
    assert 'trial_id' in features_df.columns
    assert 'participant_id' in features_df.columns
    assert 'y_label' in features_df.columns
    
    # Check that features are computed
    assert 'fixation_count' in features_df.columns
    assert 'saccade_count' in features_df.columns
    assert 'gaze_valid_ratio' in features_df.columns
    
    # Check no NaNs in feature columns (except possibly y_label if passwordType missing)
    feature_cols = [c for c in features_df.columns if c not in ['trial_id', 'participant_id', 'y_label']]
    for col in feature_cols:
        assert not features_df[col].isna().any(), f"Column {col} contains NaNs"
    
    # Check labels
    assert features_df['y_label'].iloc[0] == 1  # strong
    assert features_df['y_label'].iloc[1] == 0  # weak


def test_sensitive_columns_not_in_output(tmp_path):
    """Test that processed output does not contain sensitive columns."""
    # Create a minimal test CSV
    test_data = {
        'Participant name': [1, 1, 2, 2],
        'Recording name': ['R1', 'R1', 'R2', 'R2'],
        'password': [123, 123, 456, 456],  # Sensitive
        'passwordType': ['strong', 'strong', 'weak', 'weak'],
        'Gaze point X': [100, 200, 300, 400],
        'Gaze point Y': [100, 200, 300, 400],
        'Eye movement type': ['Fixation', 'Saccade', 'Fixation', 'Saccade'],
        'Gaze event duration': [100, 50, 120, 60],
        'Validity left': ['Valid', 'Valid', 'Valid', 'Valid'],
    }
    
    input_file = tmp_path / 'test_input.csv'
    output_file = tmp_path / 'test_output.csv'
    
    pd.DataFrame(test_data).to_csv(input_file, index=False)
    
    # Import functions directly
    from src.features.build_trials_features import identify_sensitive_columns, extract_trial_features
    
    # Load and process
    df = pd.read_csv(input_file)
    sensitive_cols = identify_sensitive_columns(df)
    df_safe = df.drop(columns=sensitive_cols)
    features_df = extract_trial_features(df_safe)
    
    # Save output
    features_df.to_csv(output_file, index=False)
    
    # Check output
    output_df = pd.read_csv(output_file)
    
    # Ensure sensitive columns are not present
    assert 'password' not in output_df.columns
    assert 'trial_id' in output_df.columns
    assert 'participant_id' in output_df.columns
    assert 'y_label' in output_df.columns


def test_required_columns_present(tmp_path):
    """Test that processed dataset has required columns."""
    test_data = {
        'Participant name': [1, 1],
        'Recording name': ['R1', 'R1'],
        'passwordType': ['strong', 'strong'],
        'Gaze point X': [100, 200],
        'Gaze point Y': [100, 200],
        'Eye movement type': ['Fixation', 'Saccade'],
        'Gaze event duration': [100, 50],
    }
    
    input_file = tmp_path / 'test_input.csv'
    output_file = tmp_path / 'test_output.csv'
    
    pd.DataFrame(test_data).to_csv(input_file, index=False)
    
    # Import functions directly
    from src.features.build_trials_features import identify_sensitive_columns, extract_trial_features
    
    # Load and process
    df = pd.read_csv(input_file)
    sensitive_cols = identify_sensitive_columns(df)
    df_safe = df.drop(columns=sensitive_cols)
    features_df = extract_trial_features(df_safe)
    
    # Save output
    features_df.to_csv(output_file, index=False)
    
    output_df = pd.read_csv(output_file)
    
    # Check required columns
    assert 'trial_id' in output_df.columns
    assert 'participant_id' in output_df.columns
    assert 'y_label' in output_df.columns
    assert 'sample_count' in output_df.columns
    
    # Check no NaNs in feature columns
    feature_cols = [c for c in output_df.columns if c not in ['trial_id', 'participant_id', 'y_label']]
    for col in feature_cols:
        assert not output_df[col].isna().any(), f"Column {col} contains NaNs"

