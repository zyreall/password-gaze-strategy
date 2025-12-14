"""Tests for preprocessing pipeline."""

import json
import tempfile
from pathlib import Path

import pandas as pd

try:
    import pytest
except ImportError:
    pytest = None

from src.pipeline.preprocess_all import (
    compute_file_hash,
    discover_raw_files,
    generate_manifest,
    preprocess_pipeline
)


def test_compute_file_hash(tmp_path):
    """Test file hash computation."""
    test_file = tmp_path / "test.txt"
    test_file.write_text("test content")
    
    hash1 = compute_file_hash(test_file)
    hash2 = compute_file_hash(test_file)
    
    # Same file should produce same hash
    assert hash1 == hash2
    assert len(hash1) == 64  # SHA256 produces 64 hex characters


def test_manifest_generation(tmp_path):
    """Test manifest generation."""
    # Create dummy output CSV
    output_csv = tmp_path / "output.csv"
    df = pd.DataFrame({
        'trial_id': ['T1', 'T2'],
        'participant_id': [1, 2],
        'gaze_valid_ratio': [0.5, 0.6]
    })
    df.to_csv(output_csv, index=False)
    
    # Create manifest
    manifest_path = tmp_path / "manifest.json"
    raw_files = [{'path': 'data/raw/stage1csv.csv', 'bytes': 1000, 'sha256': 'abc123'}]
    
    manifest = generate_manifest(
        raw_dir=Path('data/raw'),
        raw_files=raw_files,
        output_csv=output_csv,
        features_df=df,
        manifest_path=manifest_path
    )
    
    # Verify manifest structure
    assert 'timestamp' in manifest
    assert 'raw_dir' in manifest
    assert 'inputs' in manifest
    assert 'output_csv' in manifest
    assert 'schema' in manifest
    
    # Verify output CSV info
    assert manifest['output_csv']['rows'] == 2
    assert manifest['output_csv']['cols'] == 3
    assert 'sha256' in manifest['output_csv']
    
    # Verify schema
    assert 'columns' in manifest['schema']
    assert 'trial_id' in manifest['schema']['columns']
    
    # Verify file was created
    assert manifest_path.exists()
    
    # Verify JSON is valid
    with open(manifest_path) as f:
        loaded = json.load(f)
    assert loaded == manifest


def test_deterministic_sorting(tmp_path):
    """Test that output is sorted deterministically."""
    # Create a minimal synthetic dataset
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    
    # Create minimal CSV with required columns
    raw_csv = raw_dir / "stage1csv.csv"
    df_raw = pd.DataFrame({
        'Participant name': ['P2', 'P1', 'P2', 'P1'],
        'Recording name': ['R2', 'R1', 'R1', 'R2'],
        'Validity left': ['Valid', 'Valid', 'Valid', 'Valid'],
        'Validity right': ['Valid', 'Valid', 'Valid', 'Valid'],
        'Eye movement type': ['Fixation', 'Fixation', 'Saccade', 'Fixation'],
        'Gaze event duration': [100, 200, 50, 150],
        'Gaze point X': [100, 200, 300, 400],
        'Gaze point Y': [100, 200, 300, 400],
        'Fixation point X': [100, 200, None, 400],
        'Fixation point Y': [100, 200, None, 400],
        'Pupil diameter left': [3.5, 4.0, 3.8, 4.2],
        'passwordType': ['strong', 'weak', 'strong', 'weak']
    })
    df_raw.to_csv(raw_csv, index=False)
    
    # Run pipeline twice
    output1 = tmp_path / "output1.csv"
    output2 = tmp_path / "output2.csv"
    
    df1 = preprocess_pipeline(raw_dir, output1)
    df2 = preprocess_pipeline(raw_dir, output2)
    
    # Verify outputs are identical (deterministic)
    pd.testing.assert_frame_equal(df1, df2)
    
    # Verify sorting: should be sorted by (participant_id, trial_id)
    if 'participant_id' in df1.columns and 'trial_id' in df1.columns:
        assert df1['participant_id'].is_monotonic_increasing
        # Within same participant, trial_id should be sorted
        for pid in df1['participant_id'].unique():
            subset = df1[df1['participant_id'] == pid]
            if len(subset) > 1:
                assert subset['trial_id'].is_monotonic_increasing


def test_required_columns_present(tmp_path):
    """Test that output contains required feature columns."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    
    # Create minimal CSV
    raw_csv = raw_dir / "stage1csv.csv"
    df_raw = pd.DataFrame({
        'Participant name': ['P1'],
        'Recording name': ['R1'],
        'Validity left': ['Valid'],
        'Validity right': ['Valid'],
        'Eye movement type': ['Fixation'],
        'Gaze event duration': [100],
        'Gaze point X': [100],
        'Gaze point Y': [100],
        'Fixation point X': [100],
        'Fixation point Y': [100],
        'Pupil diameter left': [3.5],
        'passwordType': ['strong']
    })
    df_raw.to_csv(raw_csv, index=False)
    
    output_csv = tmp_path / "output.csv"
    df = preprocess_pipeline(raw_dir, output_csv)
    
    # Required feature columns
    required_features = [
        'gaze_valid_ratio_left',
        'gaze_valid_ratio_right',
        'gaze_valid_ratio',
        'fixation_mean_duration',
        'fixation_median_duration',
        'fixation_std_duration',
        'fixation_dispersion',
        'saccade_mean_duration',
        'blink_count',
        'gaze_dispersion',
        'pupil_mean',
        'pupil_var',
        'gaze_x_missing_rate',
        'gaze_y_missing_rate',
        'event_duration_missing_rate'
    ]
    
    # Check all required features are present
    for feature in required_features:
        assert feature in df.columns, f"Required feature '{feature}' not found in output"
    
    # Check identifiers
    assert 'trial_id' in df.columns
    assert 'participant_id' in df.columns


def test_missing_raw_file_error(tmp_path):
    """Test that missing raw file produces clear error."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    
    # Don't create stage1csv.csv
    
    if pytest:
        with pytest.raises(FileNotFoundError) as exc_info:
            discover_raw_files(raw_dir)
        assert 'stage1csv.csv' in str(exc_info.value)
        assert 'not found' in str(exc_info.value).lower()
    else:
        # Fallback: just check that it raises FileNotFoundError
        try:
            discover_raw_files(raw_dir)
            assert False, "Expected FileNotFoundError"
        except FileNotFoundError as e:
            assert 'stage1csv.csv' in str(e)
            assert 'not found' in str(e).lower()


def test_manifest_includes_output_hash(tmp_path):
    """Test that manifest includes output file hash."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    
    # Create minimal CSV
    raw_csv = raw_dir / "stage1csv.csv"
    df_raw = pd.DataFrame({
        'Participant name': ['P1'],
        'Recording name': ['R1'],
        'Validity left': ['Valid'],
        'Validity right': ['Valid'],
        'Eye movement type': ['Fixation'],
        'Gaze event duration': [100],
        'Gaze point X': [100],
        'Gaze point Y': [100],
        'Fixation point X': [100],
        'Fixation point Y': [100],
        'Pupil diameter left': [3.5],
        'passwordType': ['strong']
    })
    df_raw.to_csv(raw_csv, index=False)
    
    output_csv = tmp_path / "output.csv"
    manifest_path = tmp_path / "manifest.json"
    
    df = preprocess_pipeline(raw_dir, output_csv)
    
    # Generate manifest
    raw_files = discover_raw_files(raw_dir)
    manifest = generate_manifest(
        raw_dir,
        raw_files,
        output_csv,
        df,
        manifest_path
    )
    
    # Verify output hash is present and matches file
    assert 'sha256' in manifest['output_csv']
    computed_hash = compute_file_hash(output_csv)
    assert manifest['output_csv']['sha256'] == computed_hash

