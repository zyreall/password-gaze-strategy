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

