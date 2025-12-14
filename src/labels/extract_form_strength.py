#!/usr/bin/env python3
"""
Extract strength ratings from Google Form responses.

This script reads Block 1 and Block 2 form response CSVs and extracts
only the strength rating columns, dropping all plaintext password fields.
"""

import argparse
import logging
from pathlib import Path
from typing import List

import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def identify_sensitive_columns(df: pd.DataFrame) -> List[str]:
    """
    Identify sensitive columns that should be excluded for GDPR/privacy compliance.
    
    This function detects columns that may contain sensitive information such as
    passwords, tokens, or other authentication credentials. It uses heuristics
    based on column names and data characteristics to identify potentially sensitive
    fields without inspecting actual content values.
    
    GDPR Rationale:
    - Password fields and authentication tokens are considered personal data
    - Free-text user input may contain personally identifiable information (PII)
    - Excluding these columns ensures privacy-by-design in data processing
    
    Args:
        df: DataFrame to analyze
        
    Returns:
        List of column names that are considered sensitive and should be excluded
    """
    sensitive_cols = []
    sensitive_keywords = [
        'password', 'pwd', 'passphrase', 'secret', 'token', 'pin'
    ]
    
    for col in df.columns:
        col_lower = col.lower()
        
        # Check for sensitive keywords in column name
        if any(keyword in col_lower for keyword in sensitive_keywords):
            sensitive_cols.append(col)
            continue
        
        # Optional: Check for free-text user input (object dtype with long strings)
        if df[col].dtype == 'object':
            # Compute average string length (safely, without inspecting content)
            try:
                non_null = df[col].dropna()
                if len(non_null) > 0:
                    # Get string lengths without reading actual content
                    str_lengths = non_null.astype(str).str.len()
                    avg_length = str_lengths.mean()
                    
                    # If average length > 20, likely free-text input
                    if avg_length > 20:
                        sensitive_cols.append(col)
            except Exception:
                # If we can't compute length safely, skip this check
                pass
    
    return sensitive_cols


def extract_ratings_from_block(block_path: Path, block_num: int) -> pd.DataFrame:
    """Extract strength ratings from a single block CSV."""
    logger.info(f"Reading {block_path}")
    
    # Read CSV
    df = pd.read_csv(block_path, low_memory=False)
    
    # Identify columns to keep and drop
    keep_cols = []
    drop_cols = []
    
    for col in df.columns:
        col_lower = col.lower()
        # Drop columns containing "Please enter" (plaintext passwords)
        if 'please enter' in col_lower:
            drop_cols.append(col)
        # Keep rating columns
        elif 'kindly rate' in col_lower or 'rate the strength' in col_lower:
            keep_cols.append(col)
        # Keep metadata columns
        elif col.lower() in ['timestamp', 'participant id', 'participant_id']:
            keep_cols.append(col)
    
    logger.info(f"Keeping {len(keep_cols)} columns, dropping {len(drop_cols)} sensitive columns")
    
    # Extract only safe columns
    safe_df = df[keep_cols].copy()
    
    # Standardize column names
    if 'Participant ID' in safe_df.columns:
        # Drop rows with missing participant_id first
        safe_df = safe_df.dropna(subset=['Participant ID'])
        # Convert to int, handling any remaining issues
        safe_df['participant_id'] = pd.to_numeric(safe_df['Participant ID'], errors='coerce').astype('Int64')
        safe_df = safe_df.drop(columns=['Participant ID'])
        # Drop rows where conversion failed
        safe_df = safe_df.dropna(subset=['participant_id'])
    elif 'participant_id' not in safe_df.columns:
        logger.warning("No participant ID column found")
        return pd.DataFrame()  # Return empty DataFrame
    
    if 'Timestamp' in safe_df.columns:
        safe_df['timestamp'] = pd.to_datetime(safe_df['Timestamp'], errors='coerce')
        safe_df = safe_df.drop(columns=['Timestamp'])
    
    # Add block identifier
    safe_df['block'] = block_num
    
    # Final check: drop rows with missing participant_id
    safe_df = safe_df.dropna(subset=['participant_id'])
    
    logger.info(f"Extracted {len(safe_df)} rows from block {block_num}")
    
    return safe_df


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Extract strength ratings from form response CSVs'
    )
    parser.add_argument(
        '--passwords-dir',
        type=str,
        required=True,
        help='Directory containing Block 1 and Block 2 CSV files'
    )
    parser.add_argument(
        '--out',
        type=str,
        required=True,
        help='Output CSV file path'
    )
    
    args = parser.parse_args()
    
    passwords_dir = Path(args.passwords_dir)
    output_path = Path(args.out)
    
    if not passwords_dir.exists():
        raise FileNotFoundError(f"Directory not found: {passwords_dir}")
    
    # Find Block 1 and Block 2 CSV files
    block1_files = list(passwords_dir.glob('*Block 1*.csv'))
    block2_files = list(passwords_dir.glob('*Block 2*.csv'))
    
    if not block1_files:
        raise FileNotFoundError(f"No Block 1 CSV found in {passwords_dir}")
    if not block2_files:
        raise FileNotFoundError(f"No Block 2 CSV found in {passwords_dir}")
    
    block1_path = block1_files[0]
    block2_path = block2_files[0]
    
    logger.info(f"Found Block 1: {block1_path}")
    logger.info(f"Found Block 2: {block2_path}")
    
    # Extract ratings from both blocks
    block1_df = extract_ratings_from_block(block1_path, block_num=1)
    block2_df = extract_ratings_from_block(block2_path, block_num=2)
    
    # Combine blocks
    combined_df = pd.concat([block1_df, block2_df], ignore_index=True)
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    combined_df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(combined_df)} rows to {output_path}")
    
    # Print summary (no sensitive data)
    print("\n" + "="*80)
    print("LABEL EXTRACTION SUMMARY")
    print("="*80)
    print(f"\nTotal rows: {len(combined_df)}")
    print(f"Participants: {combined_df['participant_id'].nunique()}")
    print(f"Block 1 rows: {len(block1_df)}")
    print(f"Block 2 rows: {len(block2_df)}")
    print(f"\nRating columns: {len([c for c in combined_df.columns if 'rate' in c.lower()])}")
    print(f"Output columns: {', '.join(combined_df.columns.tolist())}")
    print("\n" + "="*80)


if __name__ == '__main__':
    main()

