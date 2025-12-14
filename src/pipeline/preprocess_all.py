#!/usr/bin/env python3
"""
Reproducible preprocessing pipeline.

This script provides a single entrypoint for preprocessing raw gaze data
into trial-level features. It discovers raw input files, runs preprocessing
deterministically, and generates a manifest for reproducibility.
"""

import argparse
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

# Import existing preprocessing functions
from src.features.build_trials_features import (
    extract_trial_features,
    identify_sensitive_columns
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Expected raw input file
EXPECTED_RAW_FILE = 'stage1csv.csv'


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for byte_block in iter(lambda: f.read(4096), b''):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def discover_raw_files(raw_dir: Path) -> List[Dict]:
    """Discover raw input files in the raw directory."""
    raw_files = []
    
    # Look for the main CSV file
    main_file = raw_dir / EXPECTED_RAW_FILE
    if main_file.exists():
        file_size = main_file.stat().st_size
        file_hash = compute_file_hash(main_file)
        raw_files.append({
            'path': str(main_file.relative_to(raw_dir.parent)),
            'bytes': file_size,
            'sha256': file_hash
        })
        logger.info(f"Found raw file: {main_file} ({file_size} bytes)")
    else:
        # Also check in subdirectories
        found = False
        for subdir in raw_dir.rglob('*'):
            if subdir.is_file() and subdir.name == EXPECTED_RAW_FILE:
                file_size = subdir.stat().st_size
                file_hash = compute_file_hash(subdir)
                raw_files.append({
                    'path': str(subdir.relative_to(raw_dir.parent)),
                    'bytes': file_size,
                    'sha256': file_hash
                })
                logger.info(f"Found raw file: {subdir} ({file_size} bytes)")
                found = True
                break
        
        if not found:
            raise FileNotFoundError(
                f"Expected raw file '{EXPECTED_RAW_FILE}' not found in {raw_dir} or subdirectories. "
                f"Please ensure the raw data file exists."
            )
    
    return raw_files


def preprocess_pipeline(raw_dir: Path, output_csv: Path) -> pd.DataFrame:
    """
    Run the complete preprocessing pipeline.
    
    Args:
        raw_dir: Directory containing raw data files
        output_csv: Path to output CSV file
        
    Returns:
        DataFrame with trial-level features
    """
    # Discover raw files
    raw_files = discover_raw_files(raw_dir)
    
    if not raw_files:
        raise FileNotFoundError(f"No raw input files found in {raw_dir}")
    
    # Find the main CSV file
    main_file = None
    for rf in raw_files:
        if rf['path'].endswith(EXPECTED_RAW_FILE):
            main_file = raw_dir.parent / rf['path']
            break
    
    if main_file is None:
        raise FileNotFoundError(f"Could not locate {EXPECTED_RAW_FILE}")
    
    logger.info(f"Loading raw data from {main_file}")
    df = pd.read_csv(main_file, low_memory=False)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Identify and drop sensitive columns
    sensitive_cols = identify_sensitive_columns(df)
    logger.info(f"Identified {len(sensitive_cols)} sensitive columns to drop: {sorted(sensitive_cols)}")
    
    df_safe = df.drop(columns=sensitive_cols)
    logger.info(f"After dropping sensitive columns: {len(df_safe.columns)} columns remaining")
    
    # Extract trial-level features
    logger.info("Extracting trial-level features...")
    features_df = extract_trial_features(df_safe)
    logger.info(f"Extracted features for {len(features_df)} trials")
    
    # Ensure deterministic output: sort by (participant_id, trial_id)
    logger.info("Sorting output for determinism...")
    if 'participant_id' in features_df.columns and 'trial_id' in features_df.columns:
        features_df = features_df.sort_values(['participant_id', 'trial_id']).reset_index(drop=True)
    elif 'trial_id' in features_df.columns:
        features_df = features_df.sort_values('trial_id').reset_index(drop=True)
    
    # Ensure output directory exists
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    features_df.to_csv(output_csv, index=False)
    logger.info(f"Saved features to {output_csv}")
    
    return features_df


def generate_manifest(
    raw_dir: Path,
    raw_files: List[Dict],
    output_csv: Path,
    features_df: pd.DataFrame,
    manifest_path: Path
) -> Dict:
    """
    Generate preprocessing manifest JSON.
    
    Args:
        raw_dir: Directory containing raw data
        raw_files: List of discovered raw files with metadata
        output_csv: Path to output CSV
        features_df: Output DataFrame
        manifest_path: Path to save manifest JSON
        
    Returns:
        Manifest dictionary
    """
    # Compute output file hash
    output_hash = compute_file_hash(output_csv)
    output_size = output_csv.stat().st_size
    
    # Get schema
    schema = {
        'columns': list(features_df.columns),
        'dtypes': {col: str(dtype) for col, dtype in features_df.dtypes.items()}
    }
    
    manifest = {
        'timestamp': datetime.now().isoformat(),
        'raw_dir': str(raw_dir),
        'inputs': raw_files,
        'output_csv': {
            'path': str(output_csv),
            'rows': len(features_df),
            'cols': len(features_df.columns),
            'sha256': output_hash,
            'bytes': output_size
        },
        'schema': schema
    }
    
    # Ensure manifest directory exists
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save manifest
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
    
    logger.info(f"Saved manifest to {manifest_path}")
    
    return manifest


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Reproducible preprocessing pipeline for gaze data'
    )
    parser.add_argument(
        '--raw_dir',
        type=str,
        required=True,
        help='Directory containing raw data files (e.g., data/raw)'
    )
    parser.add_argument(
        '--out_csv',
        type=str,
        required=True,
        help='Output CSV file path (e.g., data/processed/trials_processed.csv)'
    )
    parser.add_argument(
        '--manifest',
        type=str,
        required=True,
        help='Output manifest JSON path (e.g., outputs/reports/preprocess_manifest.json)'
    )
    
    args = parser.parse_args()
    
    raw_dir = Path(args.raw_dir)
    output_csv = Path(args.out_csv)
    manifest_path = Path(args.manifest)
    
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")
    
    # Discover raw files
    raw_files = discover_raw_files(raw_dir)
    
    # Run preprocessing pipeline
    features_df = preprocess_pipeline(raw_dir, output_csv)
    
    # Generate manifest
    manifest = generate_manifest(
        raw_dir,
        raw_files,
        output_csv,
        features_df,
        manifest_path
    )
    
    # Print summary
    print("\n" + "="*80)
    print("PREPROCESSING PIPELINE SUMMARY")
    print("="*80)
    print(f"\nInput files: {len(raw_files)}")
    print(f"Output trials: {len(features_df)}")
    print(f"Output participants: {features_df['participant_id'].nunique() if 'participant_id' in features_df.columns else 'N/A'}")
    print(f"Output features: {len(features_df.columns)}")
    print(f"\nOutput CSV: {output_csv}")
    print(f"Manifest: {manifest_path}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

