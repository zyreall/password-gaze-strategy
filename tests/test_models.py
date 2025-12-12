"""Tests for baseline model training."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile

from src.models.train_baseline import prepare_features_and_labels, train_regression_model, train_classification_model


def test_prepare_features_and_labels():
    """Test feature and label preparation."""
    df = pd.DataFrame({
        'trial_id': ['T1', 'T2', 'T3'],
        'participant_id': [1, 1, 2],
        'y_label': [1, 0, 1],
        'feature1': [1.0, 2.0, 3.0],
        'feature2': [4.0, 5.0, 6.0],
    })
    
    X, y, groups = prepare_features_and_labels(df)
    
    assert len(X) == 3
    assert len(X.columns) == 2
    assert 'feature1' in X.columns
    assert 'feature2' in X.columns
    assert len(y) == 3
    assert len(groups) == 3
    assert groups.iloc[0] == 1


def test_regression_model_training():
    """Test that regression model trains successfully."""
    # Create synthetic data
    np.random.seed(42)
    n_trials = 20
    
    df = pd.DataFrame({
        'trial_id': [f'T{i}' for i in range(n_trials)],
        'participant_id': np.random.randint(1, 5, n_trials),  # 4 participants
        'y_label': np.random.rand(n_trials),
        'feature1': np.random.randn(n_trials),
        'feature2': np.random.randn(n_trials),
        'feature3': np.random.randn(n_trials),
    })
    
    X, y, groups = prepare_features_and_labels(df)
    
    results = train_regression_model(X, y, groups)
    
    assert 'mae_mean' in results
    assert 'r2_mean' in results
    assert 'feature_importance' in results
    assert len(results['scores']['mae']) > 0
    assert len(results['scores']['r2']) > 0


def test_classification_model_training():
    """Test that classification model trains successfully."""
    # Create synthetic data
    np.random.seed(42)
    n_trials = 20
    
    df = pd.DataFrame({
        'trial_id': [f'T{i}' for i in range(n_trials)],
        'participant_id': np.random.randint(1, 5, n_trials),  # 4 participants
        'y_label': np.random.choice([0, 1], n_trials),
        'feature1': np.random.randn(n_trials),
        'feature2': np.random.randn(n_trials),
        'feature3': np.random.randn(n_trials),
    })
    
    X, y, groups = prepare_features_and_labels(df)
    
    results = train_classification_model(X, y, groups)
    
    assert 'accuracy_mean' in results
    assert 'f1_mean' in results
    assert 'feature_importance' in results
    assert len(results['scores']['accuracy']) > 0
    assert len(results['scores']['f1']) > 0


def test_baseline_training_smoke(tmp_path):
    """Smoke test: ensure training functions work on small dataset."""
    # Create minimal test dataset
    np.random.seed(42)
    n_trials = 15
    
    test_data = {
        'trial_id': [f'T{i}' for i in range(n_trials)],
        'participant_id': np.random.randint(1, 4, n_trials),  # 3 participants
        'y_label': np.random.choice([0, 1], n_trials),
        'sample_count': np.random.randint(50, 200, n_trials),
        'fixation_count': np.random.randint(10, 50, n_trials),
        'saccade_count': np.random.randint(5, 30, n_trials),
        'gaze_valid_ratio': np.random.rand(n_trials),
        'fixation_mean_duration': np.random.rand(n_trials) * 500,
        'pupil_mean': np.random.rand(n_trials) * 2 + 3,
    }
    
    df = pd.DataFrame(test_data)
    
    # Test that functions work
    from src.models.train_baseline import prepare_features_and_labels, train_regression_model, train_classification_model, generate_report
    
    X, y, groups = prepare_features_and_labels(df)
    
    # Train models
    regression_results = train_regression_model(X, y, groups)
    classification_results = train_classification_model(X, y, groups)
    
    # Generate report
    report_file = tmp_path / 'test_report.md'
    generate_report(df, regression_results, classification_results, report_file)
    
    # Check that report was generated
    assert report_file.exists()
    
    # Check report content
    report_content = report_file.read_text()
    assert 'Baseline Model Report' in report_content
    assert 'Privacy Note' in report_content
    assert 'No plaintext password fields' in report_content

