"""Tests for baseline model v2."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.models.train_baseline_v2 import (
    prepare_features_and_labels,
    create_feature_sets
)


def test_prepare_features_and_labels():
    """Test feature and label preparation."""
    df = pd.DataFrame({
        'trial_id': ['T1', 'T2', 'T3'],
        'participant_id': [1, 1, 2],
        'strength_rating': [3.5, 4.0, 5.0],
        'feature1': [1.0, 2.0, 3.0],
        'feature2': [4.0, 5.0, 6.0],
        'block': [1, 1, 2],
    })
    
    X, y, groups = prepare_features_and_labels(df)
    
    assert len(X) == 3
    assert len(X.columns) == 2  # feature1, feature2
    assert 'feature1' in X.columns
    assert 'feature2' in X.columns
    assert len(y) == 3
    assert len(groups) == 3
    assert groups.iloc[0] == 1


def test_create_feature_sets():
    """Test feature set creation for ablation studies."""
    X = pd.DataFrame({
        'sample_count': [100, 200, 300],
        'fixation_count': [50, 100, 150],
        'saccade_count': [20, 40, 60],
        'gaze_valid_ratio': [0.8, 0.9, 0.85],
    })
    
    feature_sets = create_feature_sets(X)
    
    # Check that all expected feature sets are created
    assert 'all_features' in feature_sets
    assert 'no_sample_count' in feature_sets
    assert 'rate_normalized' in feature_sets
    
    # Check all_features
    assert len(feature_sets['all_features'].columns) == 4
    
    # Check no_sample_count
    assert 'sample_count' not in feature_sets['no_sample_count'].columns
    assert len(feature_sets['no_sample_count'].columns) == 3
    
    # Check rate_normalized
    assert 'fixation_count' not in feature_sets['rate_normalized'].columns
    assert 'fixation_count_rate' in feature_sets['rate_normalized'].columns


def test_no_sensitive_columns_in_features():
    """Test that feature sets contain no sensitive columns."""
    X = pd.DataFrame({
        'sample_count': [100, 200],
        'fixation_count': [50, 100],
        'password': [1, 2],  # Should be dropped by create_feature_sets
        'final_password': ['pwd1', 'pwd2'],  # Should be dropped
        'pwd': [3, 4],  # Should be dropped
        'passphrase': ['phrase1', 'phrase2'],  # Should be dropped
        'gaze_valid_ratio': [0.8, 0.9],  # Should be kept
    })
    
    feature_sets = create_feature_sets(X)
    
    # Verify sensitive columns are excluded from all feature sets
    sensitive_keywords = ['password', 'pwd', 'passphrase', 'secret', 'token', 'pin', 'please enter']
    
    for feature_set_name, X_set in feature_sets.items():
        for col in X_set.columns:
            col_lower = col.lower()
            for keyword in sensitive_keywords:
                assert keyword not in col_lower, \
                    f"Sensitive column '{col}' found in feature set '{feature_set_name}'"
        
        # Verify non-sensitive columns are still present
        assert 'gaze_valid_ratio' in X_set.columns, \
            f"Non-sensitive column 'gaze_valid_ratio' missing from '{feature_set_name}'"


def test_no_nans_in_features():
    """Test that features have no NaNs after preparation."""
    df = pd.DataFrame({
        'trial_id': ['T1', 'T2'],
        'participant_id': [1, 2],
        'strength_rating': [3.5, 4.0],
        'feature1': [1.0, np.nan],
        'feature2': [np.nan, 5.0],
    })
    
    X, y, groups = prepare_features_and_labels(df)
    
    # Check that NaNs are filled
    assert not X.isna().any().any()
    assert not y.isna().any()

