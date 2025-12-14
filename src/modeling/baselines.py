"""Baseline clustering methods for comparison."""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

from src.modeling.metrics import compute_clustering_metrics


def random_baseline(X: np.ndarray, k: int, seeds: list) -> Dict:
    """
    Generate random cluster assignments as baseline.
    
    Args:
        X: Feature matrix
        k: Number of clusters
        seeds: List of random seeds
        
    Returns:
        Dictionary with metrics aggregated across seeds
    """
    all_metrics = []
    all_labels = []
    
    for seed in seeds:
        np.random.seed(seed)
        random_labels = np.random.randint(0, k, size=len(X))
        all_labels.append(random_labels)
        
        metrics = compute_clustering_metrics(X, random_labels)
        all_metrics.append(metrics)
    
    # Aggregate metrics
    silhouette_scores = [m['silhouette'] for m in all_metrics if not np.isnan(m['silhouette'])]
    ch_scores = [m['calinski_harabasz'] for m in all_metrics if not np.isnan(m['calinski_harabasz'])]
    db_scores = [m['davies_bouldin'] for m in all_metrics if not np.isnan(m['davies_bouldin'])]
    
    result = {
        'method': 'Random',
        'k': k,
        'silhouette_mean': float(np.mean(silhouette_scores)) if silhouette_scores else np.nan,
        'silhouette_std': float(np.std(silhouette_scores)) if silhouette_scores else np.nan,
        'calinski_harabasz_mean': float(np.mean(ch_scores)) if ch_scores else np.nan,
        'calinski_harabasz_std': float(np.std(ch_scores)) if ch_scores else np.nan,
        'davies_bouldin_mean': float(np.mean(db_scores)) if db_scores else np.nan,
        'davies_bouldin_std': float(np.std(db_scores)) if db_scores else np.nan,
        'stability_ari_mean': np.nan,  # Random assignments are not stable
        'notes': 'Random cluster assignments'
    }
    
    return result


def threshold_baseline(X: np.ndarray, feature_idx: int, feature_name: str) -> Dict:
    """
    Single-feature threshold baseline: split by median.
    
    Args:
        X: Feature matrix
        feature_idx: Index of feature to use for thresholding
        feature_name: Name of feature (for notes)
        
    Returns:
        Dictionary with metrics
    """
    feature_values = X[:, feature_idx]
    median_threshold = np.median(feature_values)
    labels = (feature_values >= median_threshold).astype(int)
    
    metrics = compute_clustering_metrics(X, labels)
    
    result = {
        'method': 'Threshold',
        'k': 2,
        'silhouette_mean': metrics['silhouette'],
        'silhouette_std': 0.0,  # Deterministic
        'calinski_harabasz_mean': metrics['calinski_harabasz'],
        'calinski_harabasz_std': 0.0,
        'davies_bouldin_mean': metrics['davies_bouldin'],
        'davies_bouldin_std': 0.0,
        'stability_ari_mean': 1.0,  # Deterministic, so perfectly stable
        'notes': f'Single-feature threshold on {feature_name} (median split)'
    }
    
    return result

