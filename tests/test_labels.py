"""Tests for label extraction module."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile

from src.labels.extract_form_strength import extract_ratings_from_block, identify_sensitive_columns


def test_extract_ratings_from_block(tmp_path):
    """Test rating extraction from a block CSV."""
    # Create a test CSV with form response structure
    test_data = {
        'Timestamp': ['9/9/2019 14:59:01', '9/10/2019 12:18:25'],
        'Participant ID': [1, 2],
        'Please enter a weak Password': ['1234', '01234'],  # Should be dropped
        'Kindly rate the strength of the entered password': [1, 1],
        'Please enter a Strong Password': ['AGorillaIn3Tree', '09se2k7bf)dl#7'],  # Should be dropped
        'Kindly rate the strength of the entered password.1': [4, 6],
    }
    
    test_file = tmp_path / 'test_block.csv'
    pd.DataFrame(test_data).to_csv(test_file, index=False)
    
    result_df = extract_ratings_from_block(test_file, block_num=1)
    
    # Check that sensitive columns are dropped
    assert 'Please enter a weak Password' not in result_df.columns
    assert 'Please enter a Strong Password' not in result_df.columns
    
    # Check that rating columns are kept
    assert 'Kindly rate the strength of the entered password' in result_df.columns
    assert 'Kindly rate the strength of the entered password.1' in result_df.columns
    
    # Check block identifier
    assert 'block' in result_df.columns
    assert (result_df['block'] == 1).all()
    
    # Check participant_id
    assert 'participant_id' in result_df.columns
    assert len(result_df) == 2


def test_no_sensitive_columns_in_output(tmp_path):
    """Test that output contains no sensitive columns."""
    test_data = {
        'Timestamp': ['9/9/2019 14:59:01'],
        'Participant ID': [1],
        'Please enter a weak Password': ['1234'],
        'Kindly rate the strength of the entered password': [1],
    }
    
    test_file = tmp_path / 'test_block.csv'
    pd.DataFrame(test_data).to_csv(test_file, index=False)
    
    result_df = extract_ratings_from_block(test_file, block_num=1)
    
    # Ensure no columns contain "Please enter"
    for col in result_df.columns:
        assert 'please enter' not in col.lower()


def test_handles_missing_participant_id(tmp_path):
    """Test that missing participant IDs are handled gracefully."""
    test_data = {
        'Timestamp': ['9/9/2019 14:59:01', '9/10/2019 12:18:25'],
        'Participant ID': [1, np.nan],  # One missing
        'Kindly rate the strength of the entered password': [1, 2],
    }
    
    test_file = tmp_path / 'test_block.csv'
    pd.DataFrame(test_data).to_csv(test_file, index=False)
    
    result_df = extract_ratings_from_block(test_file, block_num=1)
    
    # Should only have one row (with valid participant_id)
    assert len(result_df) == 1
    assert result_df['participant_id'].iloc[0] == 1

