#!/usr/bin/env python3
"""
Diagnostic script to verify whether changing only 4 UI features can reach Cluster 1.

This script analyzes the contribution of each feature to the separation between
Cluster 0 and Cluster 1 in standardized space.
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Tuple


def load_model_params(model_path: Path) -> dict:
    """Load KMeans model parameters from JSON file."""
    with open(model_path, 'r') as f:
        return json.load(f)


def compute_feature_contributions(centers_z: np.ndarray, feature_names: List[str]) -> List[Tuple[str, float, int]]:
    """
    Compute the contribution of each feature to cluster separation.
    
    Args:
        centers_z: Array of shape (k, d) where centers are already in standardized space
        feature_names: List of feature names in order
        
    Returns:
        List of (feature_name, abs_delta, rank) tuples, sorted by abs_delta descending
    """
    if centers_z.shape[0] != 2:
        raise ValueError(f"Expected 2 clusters, got {centers_z.shape[0]}")
    
    # Compute delta = center1 - center0 in standardized space
    delta = centers_z[1] - centers_z[0]
    
    # Compute absolute contribution magnitude for each feature
    contributions = []
    for i, feat_name in enumerate(feature_names):
        abs_delta = abs(delta[i])
        contributions.append((feat_name, abs_delta, i))
    
    # Sort by absolute delta (descending)
    contributions.sort(key=lambda x: x[1], reverse=True)
    
    # Add ranks
    ranked_contributions = []
    for rank, (feat_name, abs_delta, orig_idx) in enumerate(contributions, start=1):
        ranked_contributions.append((feat_name, abs_delta, rank))
    
    return ranked_contributions


def main():
    """Main diagnostic function."""
    # Load model parameters
    model_path = Path("outputs/models/selected_kmeans_params.json")
    
    if not model_path.exists():
        # Try alternative paths
        alt_paths = [
            Path(__file__).parent.parent.parent / "outputs" / "models" / "selected_kmeans_params.json",
        ]
        for alt_path in alt_paths:
            if alt_path.exists():
                model_path = alt_path
                break
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    print(f"Loading model from: {model_path}")
    params = load_model_params(model_path)
    
    # Extract required data
    centers_z = np.array(params['centers_z'])
    feature_names = params['features']
    k = params['k']
    
    print(f"\nModel info:")
    print(f"  k (number of clusters): {k}")
    print(f"  n_features: {len(feature_names)}")
    print(f"  centers_z shape: {centers_z.shape}")
    
    # Verify centers are in standardized space (they should be)
    print(f"\nCluster centers (first 3 features, standardized space):")
    print(f"  Cluster 0: {centers_z[0][:3]}")
    print(f"  Cluster 1: {centers_z[1][:3]}")
    
    # Compute feature contributions
    contributions = compute_feature_contributions(centers_z, feature_names)
    
    # Print top 10 features
    print(f"\n{'='*80}")
    print("Top 10 features by contribution to cluster separation (|center1 - center0|)")
    print(f"{'='*80}")
    print(f"{'Rank':<6} {'Feature Name':<35} {'|Delta|':<15}")
    print("-" * 80)
    for feat_name, abs_delta, rank in contributions[:10]:
        print(f"{rank:<6} {feat_name:<35} {abs_delta:>14.6f}")
    
    # Identify UI features
    # Note: Check actual UI feature names from the code
    ui_features = [
        'gaze_valid_ratio',
        'fixation_std_duration',  # Note: UI uses fixation_std_duration, not fixation_mean_duration
        'gaze_dispersion',  # Note: UI uses gaze_dispersion, not fixation_dispersion
        'pupil_mean'
    ]
    
    print(f"\n{'='*80}")
    print("UI Features (4 features controlled by sliders)")
    print(f"{'='*80}")
    print(f"{'Feature Name':<35} {'Rank':<6} {'|Delta|':<15} {'Status'}")
    print("-" * 80)
    
    ui_feature_info = []
    for feat_name, abs_delta, rank in contributions:
        if feat_name in ui_features:
            ui_feature_info.append((feat_name, rank, abs_delta))
    
    # Sort by rank
    ui_feature_info.sort(key=lambda x: x[1])
    
    for feat_name, rank, abs_delta in ui_feature_info:
        status = "✓ High contribution" if rank <= 5 else "⚠ Medium" if rank <= 10 else "✗ Low contribution"
        print(f"{feat_name:<35} {rank:<6} {abs_delta:>14.6f} {status}")
    
    # Interpretation
    print(f"\n{'='*80}")
    print("Interpretation")
    print(f"{'='*80}")
    
    ranks = [rank for _, rank, _ in ui_feature_info]
    abs_deltas = [abs_delta for _, _, abs_delta in ui_feature_info]
    
    avg_rank = np.mean(ranks)
    min_rank = min(ranks)
    max_rank = max(ranks)
    avg_delta = np.mean(abs_deltas)
    min_delta = min(abs_deltas)
    max_delta = max(abs_deltas)
    
    print(f"UI features rank statistics:")
    print(f"  Average rank: {avg_rank:.1f}")
    print(f"  Min rank: {min_rank}")
    print(f"  Max rank: {max_rank}")
    print(f"  Rank range: {max_rank - min_rank}")
    
    print(f"\nUI features |Delta| statistics:")
    print(f"  Average |Delta|: {avg_delta:.6f}")
    print(f"  Min |Delta|: {min_delta:.6f}")
    print(f"  Max |Delta|: {max_delta:.6f}")
    
    # Determine if claim is supported
    print(f"\n{'='*80}")
    print("Conclusion")
    print(f"{'='*80}")
    
    if max_rank > 15 and max_delta < 0.1:
        print("✓ CLAIM SUPPORTED: All 4 UI features have low contribution (rank > 15, |delta| < 0.1)")
        print("  → Changing only 4 UI features is insufficient to reach Cluster 1")
        print("  → Other 14 features (fixed at dataset mean) dominate the distance calculation")
    elif min_rank <= 5 and min_delta > 0.5:
        print("✗ CLAIM FALSE: UI features have high contribution (rank <= 5, |delta| > 0.5)")
        print("  → Changing 4 UI features SHOULD be sufficient in principle")
        print("  → Need to investigate why it's not working in practice")
    else:
        print("⚠ MIXED: UI features have moderate contribution")
        print(f"  → Average rank: {avg_rank:.1f}, Average |Delta|: {avg_delta:.6f}")
        print("  → May need to adjust all 4 features significantly to reach Cluster 1")
    
    # Additional analysis: total contribution
    total_delta_norm = np.linalg.norm(centers_z[1] - centers_z[0])
    ui_delta_norm = 0.0
    ui_indices = [feature_names.index(f) for f in ui_features if f in feature_names]
    if ui_indices:
        ui_delta = centers_z[1][ui_indices] - centers_z[0][ui_indices]
        ui_delta_norm = np.linalg.norm(ui_delta)
    
    print(f"\nDistance metrics:")
    print(f"  Total distance between clusters: {total_delta_norm:.6f}")
    print(f"  Distance in UI feature subspace: {ui_delta_norm:.6f}")
    print(f"  UI feature contribution ratio: {ui_delta_norm / total_delta_norm * 100:.1f}%")
    
    if ui_delta_norm / total_delta_norm < 0.3:
        print("  → UI features contribute < 30% of total separation")
        print("  → Other features dominate, supporting the claim")
    elif ui_delta_norm / total_delta_norm > 0.7:
        print("  → UI features contribute > 70% of total separation")
        print("  → UI features should be sufficient, contradicting the claim")
    else:
        print("  → UI features contribute 30-70% of total separation")
        print("  → Moderate contribution, may need significant adjustment")


if __name__ == "__main__":
    main()

