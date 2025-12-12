#!/usr/bin/env python3
"""
Export KMeans parameters for browser-based inference.

This script exports the KMeans model parameters (centers, scaler stats)
to JSON format for use in the browser UI.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Columns to EXCLUDE (metadata, labels, count-based features)
EXCLUDE_COLUMNS = {
    'trial_id', 'participant_id', 'block', 'match_method',
    'y_label', 'strength_rating', 'strategy_label', 'y_strategy',
    'sample_count', 'fixation_count', 'saccade_count'
}

# Columns to INCLUDE (gaze-only features)
INCLUDE_COLUMNS = [
    'gaze_valid_ratio_left', 'gaze_valid_ratio_right', 'gaze_valid_ratio',
    'fixation_mean_duration', 'fixation_median_duration', 'fixation_std_duration',
    'fixation_dispersion', 'saccade_mean_duration', 'blink_count',
    'gaze_dispersion', 'pupil_mean', 'pupil_var',
    'gaze_x_missing_rate', 'gaze_y_missing_rate', 'event_duration_missing_rate'
]


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select gaze-only features, excluding metadata and count-based features."""
    available_features = []
    missing_features = []
    
    for col in INCLUDE_COLUMNS:
        if col in df.columns:
            available_features.append(col)
        else:
            missing_features.append(col)
    
    if missing_features:
        logger.warning(f"Missing expected features: {missing_features}")
    
    # Exclude any columns in EXCLUDE_COLUMNS
    exclude_set = set(EXCLUDE_COLUMNS)
    for col in df.columns:
        if col in exclude_set and col in available_features:
            available_features.remove(col)
    
    feature_df = df[available_features].copy()
    
    logger.info(f"Selected {len(feature_df.columns)} gaze features")
    
    return feature_df


def preprocess_features(df: pd.DataFrame) -> tuple:
    """Preprocess features: drop zero-variance, impute NaNs, standardize."""
    df_processed = df.copy()
    
    # Drop zero-variance columns
    variances = df_processed.var()
    zero_var_cols = variances[variances == 0].index.tolist()
    if zero_var_cols:
        logger.info(f"Dropping {len(zero_var_cols)} zero-variance columns: {zero_var_cols}")
        df_processed = df_processed.drop(columns=zero_var_cols)
    
    # Median impute NaNs
    for col in df_processed.columns:
        if df_processed[col].isna().any():
            median_val = df_processed[col].median()
            n_missing = df_processed[col].isna().sum()
            logger.info(f"Imputing {n_missing} missing values in {col} with median {median_val:.4f}")
            df_processed[col] = df_processed[col].fillna(median_val)
    
    # Standardize (z-score)
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(
        scaler.fit_transform(df_processed),
        columns=df_processed.columns,
        index=df_processed.index
    )
    
    logger.info(f"Preprocessed features: {len(df_scaled.columns)} features, {len(df_scaled)} samples")
    
    return df_scaled, scaler, df_processed.columns.tolist()


def export_kmeans_params(
    data_path: Path,
    k: int,
    output_path: Path,
    random_state: int = 42,
    n_init: int = 50
) -> None:
    """Export KMeans parameters to JSON."""
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} trials")
    
    # Select features
    X_feature = select_features(df)
    
    # Preprocess
    X_scaled, scaler, feature_names = preprocess_features(X_feature)
    
    # Fit KMeans
    logger.info(f"Fitting KMeans with k={k}, random_state={random_state}, n_init={n_init}")
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
    kmeans.fit(X_scaled)
    
    logger.info(f"KMeans fitted. Cluster sizes: {np.bincount(kmeans.labels_)}")
    
    # Extract parameters
    params = {
        'k': k,
        'features': feature_names,
        'scaler_mean': {feat: float(scaler.mean_[i]) for i, feat in enumerate(feature_names)},
        'scaler_std': {feat: float(scaler.scale_[i]) for i, feat in enumerate(feature_names)},
        'centers_z': kmeans.cluster_centers_.tolist(),
    }
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(params, f, indent=2)
    
    logger.info(f"Exported KMeans parameters to {output_path}")
    logger.info(f"Features: {len(feature_names)}")
    logger.info(f"Cluster centers shape: {kmeans.cluster_centers_.shape}")
    
    # Print summary
    print("\n" + "="*80)
    print("KMEANS PARAMETERS EXPORT SUMMARY")
    print("="*80)
    print(f"\nFeatures exported: {len(feature_names)}")
    print(f"Cluster centers: {kmeans.cluster_centers_.shape}")
    print(f"Output file: {output_path}")
    print("="*80 + "\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Export KMeans parameters for browser inference'
    )
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Input CSV file path'
    )
    parser.add_argument(
        '--k',
        type=int,
        default=2,
        help='Number of clusters (default: 2)'
    )
    parser.add_argument(
        '--out',
        type=str,
        required=True,
        help='Output JSON file path'
    )
    parser.add_argument(
        '--random-state',
        type=int,
        default=42,
        help='Random state for reproducibility (default: 42)'
    )
    parser.add_argument(
        '--n-init',
        type=int,
        default=50,
        help='Number of KMeans initializations (default: 50)'
    )
    
    args = parser.parse_args()
    
    data_path = Path(args.data)
    output_path = Path(args.out)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    export_kmeans_params(
        data_path,
        k=args.k,
        output_path=output_path,
        random_state=args.random_state,
        n_init=args.n_init
    )


if __name__ == '__main__':
    main()

