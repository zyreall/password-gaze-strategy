"""Clustering metrics for model evaluation."""

from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score
)


def compute_clustering_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """
    Compute clustering metrics.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        labels: Cluster assignments (n_samples,)
        
    Returns:
        Dictionary with metric names and values
    """
    if len(np.unique(labels)) < 2:
        # Need at least 2 clusters for most metrics
        return {
            'silhouette': np.nan,
            'calinski_harabasz': np.nan,
            'davies_bouldin': np.nan,
        }
    
    metrics = {}
    
    # Silhouette score
    try:
        metrics['silhouette'] = float(silhouette_score(X, labels))
    except Exception:
        metrics['silhouette'] = np.nan
    
    # Calinski-Harabasz index (higher is better)
    try:
        metrics['calinski_harabasz'] = float(calinski_harabasz_score(X, labels))
    except Exception:
        metrics['calinski_harabasz'] = np.nan
    
    # Davies-Bouldin index (lower is better)
    try:
        metrics['davies_bouldin'] = float(davies_bouldin_score(X, labels))
    except Exception:
        metrics['davies_bouldin'] = np.nan
    
    return metrics


def compute_stability_ari(labels_list: List[np.ndarray]) -> float:
    """
    Compute stability as mean pairwise Adjusted Rand Index.
    
    Args:
        labels_list: List of cluster assignment arrays from different seeds
        
    Returns:
        Mean pairwise ARI
    """
    if len(labels_list) < 2:
        return np.nan
    
    ari_scores = []
    for i in range(len(labels_list)):
        for j in range(i + 1, len(labels_list)):
            try:
                ari = adjusted_rand_score(labels_list[i], labels_list[j])
                ari_scores.append(ari)
            except Exception:
                continue
    
    if len(ari_scores) == 0:
        return np.nan
    
    return float(np.mean(ari_scores))


def compute_separation_metric(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute cluster separation as mean inter-cluster distance / mean intra-cluster distance.
    
    Higher values indicate better separation.
    """
    try:
        from scipy.spatial.distance import pdist
    except ImportError:
        # Fallback if scipy not available
        return np.nan
    
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return np.nan
    
    # Intra-cluster distances
    intra_distances = []
    for label in unique_labels:
        cluster_points = X[labels == label]
        if len(cluster_points) < 2:
            continue
        # Mean pairwise distance within cluster
        intra_dist = np.mean(pdist(cluster_points))
        intra_distances.append(intra_dist)
    
    if len(intra_distances) == 0:
        return np.nan
    
    mean_intra = np.mean(intra_distances)
    
    # Inter-cluster distances (centroid distances)
    centroids = []
    for label in unique_labels:
        cluster_points = X[labels == label]
        centroids.append(np.mean(cluster_points, axis=0))
    
    if len(centroids) < 2:
        return np.nan
    
    inter_distances = pdist(centroids)
    mean_inter = np.mean(inter_distances)
    
    if mean_intra == 0:
        return np.nan
    
    separation = mean_inter / mean_intra
    return float(separation)

