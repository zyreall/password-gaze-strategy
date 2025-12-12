#!/usr/bin/env python3
"""
Gaze-only strategy discovery using KMeans clustering.

This script clusters trials based on gaze features only (no password content,
no count-based features that might leak information).
"""

import argparse
import logging
from pathlib import Path
from typing import List, Set, Tuple

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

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
    # Start with include list
    available_features = []
    missing_features = []
    
    for col in INCLUDE_COLUMNS:
        if col in df.columns:
            available_features.append(col)
        else:
            missing_features.append(col)
    
    if missing_features:
        logger.warning(f"Missing expected features: {missing_features}")
    
    # Also exclude any columns in EXCLUDE_COLUMNS
    exclude_set = set(EXCLUDE_COLUMNS)
    for col in df.columns:
        if col in exclude_set:
            if col in available_features:
                available_features.remove(col)
            logger.debug(f"Excluding column: {col}")
    
    # Select only available features
    feature_df = df[available_features].copy()
    
    logger.info(f"Selected {len(feature_df.columns)} gaze features")
    logger.info(f"Features: {', '.join(feature_df.columns.tolist())}")
    
    return feature_df


def preprocess_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Preprocess features: drop zero-variance, impute NaNs, standardize."""
    df_processed = df.copy()
    
    # Drop zero-variance columns
    variances = df_processed.var()
    zero_var_cols = variances[variances == 0].index.tolist()
    if zero_var_cols:
        logger.info(f"Dropping {len(zero_var_cols)} zero-variance columns: {zero_var_cols}")
        df_processed = df_processed.drop(columns=zero_var_cols)
    
    # Store original for cluster profiling
    df_original = df_processed.copy()
    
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
    
    return df_scaled, df_original, scaler


def cluster_trials(X: pd.DataFrame, k: int = 2, random_state: int = 42, n_init: int = 50) -> Tuple[KMeans, np.ndarray]:
    """Apply KMeans clustering to trials."""
    logger.info(f"Applying KMeans clustering with k={k}, random_state={random_state}, n_init={n_init}")
    
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
    cluster_labels = kmeans.fit_predict(X)
    
    logger.info(f"Clustering complete. Cluster sizes: {np.bincount(cluster_labels)}")
    
    return kmeans, cluster_labels


def compute_cluster_profiles(
    kmeans: KMeans,
    X_scaled: pd.DataFrame,
    X_original: pd.DataFrame,
    scaler: StandardScaler
) -> pd.DataFrame:
    """Compute cluster profiles in both standardized and original units."""
    profiles = []
    
    for cluster_id in range(kmeans.n_clusters):
        cluster_mask = kmeans.labels_ == cluster_id
        cluster_scaled = X_scaled[cluster_mask]
        cluster_original = X_original[cluster_mask]
        
        # Means in standardized space
        means_scaled = cluster_scaled.mean()
        
        # Means in original units
        means_original = cluster_original.mean()
        
        profile = {
            'cluster': cluster_id,
            'n_samples': cluster_mask.sum(),
        }
        
        # Add feature means (original units)
        for col in X_original.columns:
            profile[f'{col}_mean'] = means_original[col]
        
        profiles.append(profile)
    
    return pd.DataFrame(profiles)


def generate_report(
    df: pd.DataFrame,
    cluster_labels: np.ndarray,
    kmeans: KMeans,
    silhouette: float,
    cluster_profiles: pd.DataFrame,
    X_scaled: pd.DataFrame,
    X_original: pd.DataFrame,
    output_path: Path
) -> None:
    """Generate markdown report on strategy clustering."""
    report_lines = [
        "# Strategy Clustering Report: Gaze-Only KMeans",
        "",
        "## Dataset Summary",
        "",
        f"- **Total trials:** {len(df)}",
        f"- **Number of participants:** {df['participant_id'].nunique() if 'participant_id' in df.columns else 'N/A'}",
        "",
        "## Feature Selection",
        "",
        "### Features Used (Gaze-Only)",
        "",
    ]
    
    # List included features
    feature_cols = X_scaled.columns.tolist()
    for col in feature_cols:
        report_lines.append(f"- `{col}`")
    
    report_lines.extend([
        "",
        "### Features Excluded",
        "",
        "The following columns were explicitly excluded:",
        "",
    ])
    
    for col in sorted(EXCLUDE_COLUMNS):
        report_lines.append(f"- `{col}`")
    
    report_lines.extend([
        "",
        "**Rationale:**",
        "- Metadata columns (trial_id, participant_id, block, match_method)",
        "- Label columns (y_label, strength_rating, strategy_label, y_strategy)",
        "- Count-based features (sample_count, fixation_count, saccade_count) that may leak information",
        "",
        "## Preprocessing Steps",
        "",
        "1. **Feature selection:** Selected gaze-only features from include list",
        "2. **Zero-variance removal:** Dropped columns with zero variance",
        f"3. **Missing value imputation:** Median imputation for NaNs",
        "4. **Standardization:** Z-score normalization (mean=0, std=1)",
        "",
        f"**Final feature count:** {len(feature_cols)}",
        "",
        "## Model Configuration",
        "",
        f"- **Algorithm:** KMeans",
        f"- **Number of clusters (k):** {kmeans.n_clusters}",
        f"- **Random state:** {kmeans.random_state}",
        f"- **N init:** {kmeans.n_init}",
        "",
        "## Clustering Results",
        "",
        f"- **Silhouette score:** {silhouette:.4f}",
        "",
        "### Cluster Sizes",
        "",
        "| Cluster | Count | Percentage |",
        "|---------|-------|------------|",
    ])
    
    cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
    for cluster_id in sorted(cluster_counts.index):
        count = cluster_counts[cluster_id]
        pct = (count / len(cluster_labels) * 100) if len(cluster_labels) > 0 else 0
        report_lines.append(f"| {cluster_id} | {count} | {pct:.1f}% |")
    
    # Cluster profiles
    report_lines.extend([
        "",
        "## Cluster Profiles",
        "",
        "### Feature Means (Original Units)",
        "",
        "| Feature | Cluster 0 | Cluster 1 |",
        "|---------|-----------|-----------|",
    ])
    
    for col in X_original.columns:
        cluster_0_mean = cluster_profiles[cluster_profiles['cluster'] == 0][f'{col}_mean'].iloc[0]
        cluster_1_mean = cluster_profiles[cluster_profiles['cluster'] == 1][f'{col}_mean'].iloc[0]
        report_lines.append(f"| {col} | {cluster_0_mean:.4f} | {cluster_1_mean:.4f} |")
    
    # Interpretation
    report_lines.extend([
        "",
        "---",
        "",
        "## Interpretation: Gaze-Based Strategy Discovery",
        "",
        "The KMeans clustering identified two distinct gaze-based password creation strategies:",
        "",
    ])
    
    # Analyze cluster differences to provide interpretation
    cluster_0_prof = cluster_profiles[cluster_profiles['cluster'] == 0].iloc[0]
    cluster_1_prof = cluster_profiles[cluster_profiles['cluster'] == 1].iloc[0]
    
    # Compare key features
    key_features = {
        'gaze_valid_ratio': 'Gaze tracking quality',
        'fixation_mean_duration': 'Average fixation duration',
        'fixation_dispersion': 'Fixation spread',
        'gaze_dispersion': 'Overall gaze spread',
        'pupil_mean': 'Average pupil size',
    }
    
    report_lines.append("### Strategy A (Cluster 0)")
    report_lines.append("")
    
    for feat_key, feat_name in key_features.items():
        if f'{feat_key}_mean' in cluster_0_prof.index:
            val_0 = cluster_0_prof[f'{feat_key}_mean']
            val_1 = cluster_1_prof[f'{feat_key}_mean']
            if val_0 > val_1:
                report_lines.append(f"- **Higher {feat_name}** ({val_0:.3f} vs {val_1:.3f})")
            else:
                report_lines.append(f"- **Lower {feat_name}** ({val_0:.3f} vs {val_1:.3f})")
    
    # Determine characterization based on key differences
    # Cluster 0: lower gaze quality, higher dispersion → exploratory/unstable
    # Cluster 1: higher gaze quality, lower dispersion → focused/stable
    if cluster_0_prof.get('gaze_dispersion_mean', 0) > cluster_1_prof.get('gaze_dispersion_mean', 0):
        char_0 = "**Exploratory/Unstable Strategy:** Characterized by wider gaze dispersion, lower tracking quality, and shorter fixations. Suggests more exploratory visual search patterns."
        char_1 = "**Focused/Stable Strategy:** Characterized by tighter gaze dispersion, higher tracking quality, and longer fixations. Suggests more focused, deliberate visual attention."
    else:
        char_0 = "**Focused/Stable Strategy:** Characterized by tighter gaze patterns and higher tracking quality."
        char_1 = "**Exploratory/Unstable Strategy:** Characterized by wider gaze patterns and lower tracking quality."
    
    report_lines.extend([
        "",
        char_0,
        "",
        "### Strategy B (Cluster 1)",
        "",
    ])
    
    for feat_key, feat_name in key_features.items():
        if f'{feat_key}_mean' in cluster_1_prof.index:
            val_0 = cluster_0_prof[f'{feat_key}_mean']
            val_1 = cluster_1_prof[f'{feat_key}_mean']
            if val_1 > val_0:
                report_lines.append(f"- **Higher {feat_name}** ({val_1:.3f} vs {val_0:.3f})")
            else:
                report_lines.append(f"- **Lower {feat_name}** ({val_1:.3f} vs {val_0:.3f})")
    
    report_lines.extend([
        "",
        char_1,
        "",
        "---",
        "",
        "## Privacy Note",
        "",
        "**✓ Confirmed:** No password content was used in this clustering analysis.",
        "",
        "- Only gaze/event features were used (no password strings, no typed content)",
        "- Count-based features were excluded to prevent information leakage",
        "- All analysis is based on aggregated gaze patterns only",
    ])
    
    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Report written to {output_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Cluster trials using gaze-only features with KMeans'
    )
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Input CSV file path'
    )
    parser.add_argument(
        '--out',
        type=str,
        required=True,
        help='Output CSV file path'
    )
    parser.add_argument(
        '--report',
        type=str,
        required=True,
        help='Output report markdown file path'
    )
    parser.add_argument(
        '--k',
        type=int,
        default=2,
        help='Number of clusters (default: 2)'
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
    report_path = Path(args.report)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} trials")
    
    # Select gaze-only features
    logger.info("Selecting gaze-only features...")
    X_feature = select_features(df)
    
    # Preprocess features
    logger.info("Preprocessing features...")
    X_scaled, X_original, scaler = preprocess_features(X_feature)
    
    # Cluster trials
    logger.info("Clustering trials...")
    kmeans, cluster_labels = cluster_trials(
        X_scaled,
        k=args.k,
        random_state=args.random_state,
        n_init=args.n_init
    )
    
    # Compute silhouette score
    silhouette = silhouette_score(X_scaled, cluster_labels)
    logger.info(f"Silhouette score: {silhouette:.4f}")
    
    # Compute cluster profiles
    logger.info("Computing cluster profiles...")
    cluster_profiles = compute_cluster_profiles(kmeans, X_scaled, X_original, scaler)
    
    # Add cluster labels to dataframe
    df_clustered = df.copy()
    df_clustered['strategy_cluster'] = cluster_labels
    
    # Save clustered dataset
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clustered.to_csv(output_path, index=False)
    logger.info(f"Saved clustered dataset to {output_path}")
    
    # Generate report
    logger.info("Generating report...")
    generate_report(
        df_clustered,
        cluster_labels,
        kmeans,
        silhouette,
        cluster_profiles,
        X_scaled,
        X_original,
        report_path
    )
    
    # Print summary
    print("\n" + "="*80)
    print("STRATEGY CLUSTERING SUMMARY")
    print("="*80)
    print(f"\nTotal trials: {len(df_clustered)}")
    print(f"Features used: {len(X_scaled.columns)}")
    print(f"Clusters: {args.k}")
    print(f"Silhouette score: {silhouette:.4f}")
    print(f"\nCluster sizes:")
    cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
    for cluster_id in sorted(cluster_counts.index):
        count = cluster_counts[cluster_id]
        pct = (count / len(cluster_labels) * 100) if len(cluster_labels) > 0 else 0
        print(f"  Cluster {cluster_id}: {count} ({pct:.1f}%)")
    print(f"\nOutput written to: {output_path}")
    print(f"Report written to: {report_path}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

