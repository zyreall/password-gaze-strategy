"""Tests for alignment module."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.align.align_trials_to_strength import (
    extract_participant_from_trial_id,
    compute_strength_label,
    align_trials_to_labels
)


def test_extract_participant_from_trial_id():
    """Test participant ID extraction from trial_id."""
    assert extract_participant_from_trial_id('10_Recording041') == 10
    assert extract_participant_from_trial_id('1_Recording002') == 1
    assert extract_participant_from_trial_id('15_Recording063') == 15


def test_compute_strength_label():
    """Test strength label computation from rating columns."""
    ratings_row = pd.Series({
        'Kindly rate the strength of the entered password': 3,
        'Kindly rate the strength of the entered password.1': 5,
        'Kindly rate the strength of the entered password.2': 4,
        'other_col': 'ignored',
    })
    
    strength = compute_strength_label(ratings_row)
    assert strength == 4.0  # Mean of 3, 5, 4
    
    # Test with missing values
    ratings_row_missing = pd.Series({
        'Kindly rate the strength of the entered password': 3,
        'Kindly rate the strength of the entered password.1': np.nan,
        'Kindly rate the strength of the entered password.2': 5,
    })
    
    strength_missing = compute_strength_label(ratings_row_missing)
    assert strength_missing == 4.0  # Mean of 3, 5


def test_align_trials_to_labels():
    """Test alignment of trials to labels."""
    # Create test trials
    trials_df = pd.DataFrame({
        'trial_id': ['1_Trial1', '1_Trial2', '2_Trial1', '3_Trial1'],
        'participant_id': [1, 1, 2, 3],
        'feature1': [1.0, 2.0, 3.0, 4.0],
        'feature2': [5.0, 6.0, 7.0, 8.0],
    })
    
    # Create test labels
    labels_df = pd.DataFrame({
        'participant_id': [1, 1, 2],
        'Kindly rate the strength of the entered password': [3, 5, 4],
        'Kindly rate the strength of the entered password.1': [4, 6, 5],
    })
    
    aligned_df, match_stats = align_trials_to_labels(trials_df, labels_df)
    
    # Check that aligned dataframe has strength_rating
    assert 'strength_rating' in aligned_df.columns
    
    # Check match stats
    assert match_stats['total_trials'] == 4
    assert match_stats['matched_trials'] == 3  # Participant 3 has no label
    assert match_stats['unmatched_participants'] == {3}
    
    # Check that matched trials have strength_rating
    assert aligned_df['strength_rating'].notna().sum() == 3


def test_no_sensitive_data_in_aligned_output(tmp_path):
    """Test that aligned output contains no sensitive columns."""
    trials_df = pd.DataFrame({
        'trial_id': ['1_Trial1'],
        'participant_id': [1],
        'feature1': [1.0],
    })
    
    labels_df = pd.DataFrame({
        'participant_id': [1],
        'Kindly rate the strength of the entered password': [3],
    })
    
    aligned_df, _ = align_trials_to_labels(trials_df, labels_df)
    
    # Ensure no sensitive columns
    for col in aligned_df.columns:
        assert 'password' not in col.lower() or 'strength_rating' in col.lower()
        assert 'please enter' not in col.lower()

