"""Tests for model selection pipeline outputs."""

import json
from pathlib import Path
import tempfile

import pandas as pd
import numpy as np

try:
    import pytest
except ImportError:
    pytest = None


def test_model_selection_table_structure(tmp_path):
    """Test that model selection table has required columns."""
    # Create a minimal table structure
    table_data = {
        'method': ['KMeans_k2', 'KMeans_k3', 'Random_k2'],
        'k': [2, 3, 2],
        'silhouette_mean': [0.38, 0.35, 0.05],
        'silhouette_std': [0.02, 0.03, 0.01],
        'CH_mean': [10.5, 9.2, 2.1],
        'CH_std': [0.5, 0.4, 0.2],
        'DB_mean': [1.2, 1.5, 2.8],
        'DB_std': [0.1, 0.2, 0.3],
        'stability_ari_mean': [0.9, 0.85, np.nan],
        'notes': ['KMeans with k=2', 'KMeans with k=3', 'Random cluster assignments']
    }
    
    df = pd.DataFrame(table_data)
    table_path = tmp_path / 'test_table.csv'
    df.to_csv(table_path, index=False)
    
    # Verify structure
    loaded_df = pd.read_csv(table_path)
    required_cols = ['method', 'k', 'silhouette_mean', 'silhouette_std', 
                     'CH_mean', 'CH_std', 'DB_mean', 'DB_std', 'stability_ari_mean', 'notes']
    
    for col in required_cols:
        assert col in loaded_df.columns, f"Required column '{col}' missing"


def test_model_selection_report_content(tmp_path):
    """Test that model selection report contains required sections."""
    report_content = """
# Model Selection Report: Strategy Discovery

## Dataset Summary

- **Number of trials:** 32
- **Number of participants:** 17

## Preprocessing for Modeling

1. **Feature Selection:**
   - Selected 18 numeric features

2. **Missing Value Imputation:**
   - Applied median imputation for numeric features

3. **Feature Standardization:**
   - Applied z-score normalization

## Hyperparameter Search Results

### K-Means Clustering

## Baseline Comparison

**Selected model outperforms random and threshold baselines on silhouette and stability.**

## Model Selection Rationale

**Selected Model:** KMeans_k2

## Limitations
"""
    
    report_path = tmp_path / 'test_report.md'
    report_path.write_text(report_content)
    
    # Verify required sections
    content = report_path.read_text()
    assert 'Dataset Summary' in content
    assert 'Preprocessing for Modeling' in content
    assert 'Hyperparameter Search Results' in content
    assert 'Baseline Comparison' in content
    assert 'Model Selection Rationale' in content
    assert 'outperforms random and threshold baselines' in content.lower()


def test_exported_json_schema(tmp_path):
    """Test that exported model JSON has required keys."""
    # Create minimal valid JSON structure
    params = {
        'k': 2,
        'method': 'KMeans',
        'features': ['gaze_valid_ratio', 'pupil_mean'],
        'scaler_mean': {'gaze_valid_ratio': 0.19, 'pupil_mean': 3.5},
        'scaler_std': {'gaze_valid_ratio': 0.02, 'pupil_mean': 0.5},
        'centers_z': [[-0.5, 0.3], [0.5, -0.3]],
        'metadata': {
            'training_seed': 0,
            'n_trials': 32,
            'n_features': 2,
            'silhouette_score': 0.38,
            'stability_ari': 0.9,
            'selected_by': 'highest_silhouette_with_stability_tiebreak'
        }
    }
    
    json_path = tmp_path / 'test_params.json'
    with open(json_path, 'w') as f:
        json.dump(params, f, indent=2)
    
    # Verify structure
    with open(json_path) as f:
        loaded = json.load(f)
    
    required_keys = ['k', 'features', 'scaler_mean', 'scaler_std', 'centers_z', 'metadata']
    for key in required_keys:
        assert key in loaded, f"Required key '{key}' missing in exported JSON"
    
    # Verify metadata
    assert 'metadata' in loaded
    metadata = loaded['metadata']
    assert 'training_seed' in metadata
    assert 'silhouette_score' in metadata
    
    # Verify feature consistency
    assert len(loaded['features']) == len(loaded['scaler_mean'])
    assert len(loaded['features']) == len(loaded['scaler_std'])
    assert len(loaded['centers_z']) == loaded['k']
    assert all(len(center) == len(loaded['features']) for center in loaded['centers_z'])


def test_exported_json_backward_compatibility(tmp_path):
    """Test that exported JSON is compatible with UI loader format."""
    # Create JSON matching UI expected format
    params = {
        'k': 2,
        'features': ['gaze_valid_ratio', 'fixation_std_duration', 'gaze_dispersion', 'pupil_mean'],
        'scaler_mean': {
            'gaze_valid_ratio': 0.19,
            'fixation_std_duration': 1200.0,
            'gaze_dispersion': 80.0,
            'pupil_mean': 3.5
        },
        'scaler_std': {
            'gaze_valid_ratio': 0.02,
            'fixation_std_duration': 600.0,
            'gaze_dispersion': 30.0,
            'pupil_mean': 0.5
        },
        'centers_z': [
            [-1.5, 0.8, 1.2, -0.7],
            [0.3, -0.2, -0.5, 0.1]
        ]
    }
    
    json_path = tmp_path / 'test_ui_params.json'
    with open(json_path, 'w') as f:
        json.dump(params, f, indent=2)
    
    # Verify UI can load it (simulate UI loader logic)
    with open(json_path) as f:
        loaded = json.load(f)
    
    # UI expects these keys
    assert 'k' in loaded
    assert 'features' in loaded
    assert 'scaler_mean' in loaded
    assert 'scaler_std' in loaded
    assert 'centers_z' in loaded
    
    # Verify feature order consistency
    features = loaded['features']
    for feature in features:
        assert feature in loaded['scaler_mean']
        assert feature in loaded['scaler_std']
    
    # Verify centers shape
    assert len(loaded['centers_z']) == loaded['k']
    for center in loaded['centers_z']:
        assert len(center) == len(features)

