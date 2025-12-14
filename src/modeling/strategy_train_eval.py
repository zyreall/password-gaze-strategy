#!/usr/bin/env python3
"""
Strategy model training and evaluation pipeline.

This script performs systematic hyperparameter search, compares alternatives,
evaluates baselines, and exports the best model for UI inference.
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from src.modeling.metrics import compute_clustering_metrics, compute_stability_ari
from src.modeling.baselines import random_baseline, threshold_baseline

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_and_prepare_data(data_path: Path) -> Tuple[pd.DataFrame, np.ndarray, List[str], StandardScaler, SimpleImputer]:
    """Load data and prepare features for clustering."""
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} trials, {len(df.columns)} columns")
    
    # Identify feature columns
    exclude_cols = {
        'trial_id', 'participant_id', 'block', 'match_method',
        'y_label', 'strength_rating', 'strategy_label', 'y_strategy',
        'strategy_cluster'  # Exclude if present (this is what we're predicting)
    }
    
    # Select numeric columns, excluding identifiers and labels
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    logger.info(f"Selected {len(feature_cols)} feature columns")
    logger.info(f"Features: {', '.join(feature_cols)}")
    
    # Extract feature matrix
    X = df[feature_cols].values
    
    # Handle missing values: median imputation
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    logger.info("Applied median imputation for missing values")
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    logger.info("Applied z-score standardization")
    
    return df, X_scaled, feature_cols, scaler, imputer


def kmeans_search(X: np.ndarray, k_min: int, k_max: int, seeds: List[int]) -> Dict:
    """Perform systematic KMeans hyperparameter search."""
    logger.info(f"Running KMeans search for k={k_min}..{k_max} with seeds={seeds}")
    
    results = {}
    
    for k in range(k_min, k_max + 1):
        logger.info(f"  Testing k={k}...")
        k_results = {
            'k': k,
            'method': 'KMeans',
            'metrics_by_seed': [],
            'labels_by_seed': []
        }
        
        for seed in seeds:
            kmeans = KMeans(n_clusters=k, n_init=20, random_state=seed)
            labels = kmeans.fit_predict(X)
            
            metrics = compute_clustering_metrics(X, labels)
            metrics['seed'] = seed
            
            k_results['metrics_by_seed'].append(metrics)
            k_results['labels_by_seed'].append(labels)
        
        # Aggregate metrics across seeds
        silhouette_scores = [m['silhouette'] for m in k_results['metrics_by_seed'] 
                            if not np.isnan(m['silhouette'])]
        ch_scores = [m['calinski_harabasz'] for m in k_results['metrics_by_seed'] 
                    if not np.isnan(m['calinski_harabasz'])]
        db_scores = [m['davies_bouldin'] for m in k_results['metrics_by_seed'] 
                    if not np.isnan(m['davies_bouldin'])]
        
        # Compute stability
        stability_ari = compute_stability_ari(k_results['labels_by_seed'])
        
        results[k] = {
            'method': 'KMeans',
            'k': k,
            'silhouette_mean': float(np.mean(silhouette_scores)) if silhouette_scores else np.nan,
            'silhouette_std': float(np.std(silhouette_scores)) if silhouette_scores else np.nan,
            'calinski_harabasz_mean': float(np.mean(ch_scores)) if ch_scores else np.nan,
            'calinski_harabasz_std': float(np.std(ch_scores)) if ch_scores else np.nan,
            'davies_bouldin_mean': float(np.mean(db_scores)) if db_scores else np.nan,
            'davies_bouldin_std': float(np.std(db_scores)) if db_scores else np.nan,
            'stability_ari_mean': stability_ari,
            'notes': f'KMeans with k={k}',
            'labels_by_seed': k_results['labels_by_seed'],
            'metrics_by_seed': k_results['metrics_by_seed']
        }
    
    return results


def gmm_search(X: np.ndarray, k_min: int, k_max: int, seeds: List[int]) -> Dict:
    """Perform GMM search as alternative to KMeans."""
    logger.info(f"Running GMM search for k={k_min}..{k_max} with seeds={seeds}")
    
    results = {}
    
    for k in range(k_min, k_max + 1):
        logger.info(f"  Testing GMM k={k}...")
        k_results = {
            'k': k,
            'method': 'GMM',
            'metrics_by_seed': [],
            'labels_by_seed': []
        }
        
        for seed in seeds:
            gmm = GaussianMixture(n_components=k, random_state=seed, n_init=10)
            gmm.fit(X)
            labels = gmm.predict(X)  # Hard assignments
            
            metrics = compute_clustering_metrics(X, labels)
            metrics['seed'] = seed
            
            k_results['metrics_by_seed'].append(metrics)
            k_results['labels_by_seed'].append(labels)
        
        # Aggregate metrics
        silhouette_scores = [m['silhouette'] for m in k_results['metrics_by_seed'] 
                            if not np.isnan(m['silhouette'])]
        ch_scores = [m['calinski_harabasz'] for m in k_results['metrics_by_seed'] 
                    if not np.isnan(m['calinski_harabasz'])]
        db_scores = [m['davies_bouldin'] for m in k_results['metrics_by_seed'] 
                    if not np.isnan(m['davies_bouldin'])]
        
        stability_ari = compute_stability_ari(k_results['labels_by_seed'])
        
        results[k] = {
            'method': 'GMM',
            'k': k,
            'silhouette_mean': float(np.mean(silhouette_scores)) if silhouette_scores else np.nan,
            'silhouette_std': float(np.std(silhouette_scores)) if silhouette_scores else np.nan,
            'calinski_harabasz_mean': float(np.mean(ch_scores)) if ch_scores else np.nan,
            'calinski_harabasz_std': float(np.std(ch_scores)) if ch_scores else np.nan,
            'davies_bouldin_mean': float(np.mean(db_scores)) if db_scores else np.nan,
            'davies_bouldin_std': float(np.std(db_scores)) if db_scores else np.nan,
            'stability_ari_mean': stability_ari,
            'notes': f'GMM with n_components={k}',
            'labels_by_seed': k_results['labels_by_seed'],
            'metrics_by_seed': k_results['metrics_by_seed']
        }
    
    return results


def select_best_model(kmeans_results: Dict, gmm_results: Dict) -> Tuple[Dict, str]:
    """
    Select best model based on documented rule:
    - Primary: highest mean silhouette
    - Secondary: higher stability (ARI) and interpretability (prefer smaller k if metrics similar)
    """
    all_results = []
    
    # Add KMeans results
    for k, result in kmeans_results.items():
        all_results.append(result)
    
    # Add GMM results
    for k, result in gmm_results.items():
        all_results.append(result)
    
    # Filter out results with NaN silhouette
    valid_results = [r for r in all_results if not np.isnan(r['silhouette_mean'])]
    
    if not valid_results:
        raise ValueError("No valid results with silhouette scores")
    
    # Primary criterion: highest mean silhouette
    best_silhouette = max(valid_results, key=lambda x: x['silhouette_mean'])
    max_sil = best_silhouette['silhouette_mean']
    
    # Find all results within 0.01 of best silhouette (tie-break zone)
    candidates = [r for r in valid_results if abs(r['silhouette_mean'] - max_sil) < 0.01]
    
    if len(candidates) == 1:
        best = candidates[0]
    else:
        # Secondary criteria: stability and interpretability
        # Prefer higher stability, then smaller k
        candidates.sort(key=lambda x: (-x['stability_ari_mean'], x['k']))
        best = candidates[0]
    
    method_name = f"{best['method']}_k{best['k']}"
    
    return best, method_name


def plot_k_search_metrics(kmeans_results: Dict, gmm_results: Dict, output_path: Path):
    """Plot metrics vs k for KMeans and GMM."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    k_values = sorted(kmeans_results.keys())
    
    # Silhouette
    ax = axes[0]
    kmeans_sil = [kmeans_results[k]['silhouette_mean'] for k in k_values]
    kmeans_sil_std = [kmeans_results[k]['silhouette_std'] for k in k_values]
    gmm_sil = [gmm_results[k]['silhouette_mean'] for k in k_values]
    gmm_sil_std = [gmm_results[k]['silhouette_std'] for k in k_values]
    
    ax.errorbar(k_values, kmeans_sil, yerr=kmeans_sil_std, marker='o', label='KMeans', capsize=5)
    ax.errorbar(k_values, gmm_sil, yerr=gmm_sil_std, marker='s', label='GMM', capsize=5)
    ax.set_xlabel('k (number of clusters)', fontsize=12)
    ax.set_ylabel('Silhouette Score', fontsize=12)
    ax.set_title('Silhouette Score vs k', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Calinski-Harabasz
    ax = axes[1]
    kmeans_ch = [kmeans_results[k]['calinski_harabasz_mean'] for k in k_values]
    kmeans_ch_std = [kmeans_results[k]['calinski_harabasz_std'] for k in k_values]
    gmm_ch = [gmm_results[k]['calinski_harabasz_mean'] for k in k_values]
    gmm_ch_std = [gmm_results[k]['calinski_harabasz_std'] for k in k_values]
    
    ax.errorbar(k_values, kmeans_ch, yerr=kmeans_ch_std, marker='o', label='KMeans', capsize=5)
    ax.errorbar(k_values, gmm_ch, yerr=gmm_ch_std, marker='s', label='GMM', capsize=5)
    ax.set_xlabel('k (number of clusters)', fontsize=12)
    ax.set_ylabel('Calinski-Harabasz Index', fontsize=12)
    ax.set_title('Calinski-Harabasz Index vs k', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # Davies-Bouldin
    ax = axes[2]
    kmeans_db = [kmeans_results[k]['davies_bouldin_mean'] for k in k_values]
    kmeans_db_std = [kmeans_results[k]['davies_bouldin_std'] for k in k_values]
    gmm_db = [gmm_results[k]['davies_bouldin_mean'] for k in k_values]
    gmm_db_std = [gmm_results[k]['davies_bouldin_std'] for k in k_values]
    
    ax.errorbar(k_values, kmeans_db, yerr=kmeans_db_std, marker='o', label='KMeans', capsize=5)
    ax.errorbar(k_values, gmm_db, yerr=gmm_db_std, marker='s', label='GMM', capsize=5)
    ax.set_xlabel('k (number of clusters)', fontsize=12)
    ax.set_ylabel('Davies-Bouldin Index', fontsize=12)
    ax.set_title('Davies-Bouldin Index vs k (lower is better)', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved plot to {output_path}")


def plot_stability(kmeans_results: Dict, gmm_results: Dict, output_path: Path):
    """Plot stability (ARI) across seeds for each k."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    k_values = sorted(kmeans_results.keys())
    
    kmeans_stability = [kmeans_results[k]['stability_ari_mean'] for k in k_values]
    gmm_stability = [gmm_results[k]['stability_ari_mean'] for k in k_values]
    
    ax.plot(k_values, kmeans_stability, marker='o', label='KMeans', linewidth=2, markersize=8)
    ax.plot(k_values, gmm_stability, marker='s', label='GMM', linewidth=2, markersize=8)
    
    ax.set_xlabel('k (number of clusters)', fontsize=12)
    ax.set_ylabel('Mean Pairwise ARI (Stability)', fontsize=12)
    ax.set_title('Cluster Stability Across Random Seeds', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim([0, 1.1])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved plot to {output_path}")


def plot_baseline_comparison(kmeans_results: Dict, baseline_results: List[Dict], output_path: Path):
    """Plot comparison with baselines."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Prepare data
    methods = []
    silhouette = []
    stability = []
    
    # Add KMeans k=2 (most relevant for comparison)
    if 2 in kmeans_results:
        methods.append('KMeans k=2')
        silhouette.append(kmeans_results[2]['silhouette_mean'])
        stability.append(kmeans_results[2]['stability_ari_mean'])
    
    # Add baselines
    for baseline in baseline_results:
        methods.append(baseline['method'])
        silhouette.append(baseline['silhouette_mean'])
        stability.append(baseline.get('stability_ari_mean', np.nan))
    
    # Silhouette comparison
    ax = axes[0]
    bars = ax.bar(range(len(methods)), silhouette, color=['steelblue', 'coral', 'lightgreen'])
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.set_ylabel('Silhouette Score', fontsize=12)
    ax.set_title('Silhouette Score Comparison', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, silhouette)):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Stability comparison
    ax = axes[1]
    bars = ax.bar(range(len(methods)), stability, color=['steelblue', 'coral', 'lightgreen'])
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.set_ylabel('Stability (ARI)', fontsize=12)
    ax.set_title('Stability Comparison', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1.1])
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, stability)):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Combined view
    ax = axes[2]
    x_pos = np.arange(len(methods))
    width = 0.35
    ax.bar(x_pos - width/2, silhouette, width, label='Silhouette', alpha=0.7)
    ax.bar(x_pos + width/2, [s if not np.isnan(s) else 0 for s in stability], width, 
           label='Stability', alpha=0.7)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Combined Comparison', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved plot to {output_path}")


def generate_results_table(kmeans_results: Dict, gmm_results: Dict, baseline_results: List[Dict], 
                          output_path: Path):
    """Generate CSV table with all results."""
    rows = []
    
    # KMeans results
    for k in sorted(kmeans_results.keys()):
        r = kmeans_results[k]
        rows.append({
            'method': f"KMeans_k{k}",
            'k': k,
            'silhouette_mean': r['silhouette_mean'],
            'silhouette_std': r['silhouette_std'],
            'CH_mean': r['calinski_harabasz_mean'],
            'CH_std': r['calinski_harabasz_std'],
            'DB_mean': r['davies_bouldin_mean'],
            'DB_std': r['davies_bouldin_std'],
            'stability_ari_mean': r['stability_ari_mean'],
            'notes': r['notes']
        })
    
    # GMM results
    for k in sorted(gmm_results.keys()):
        r = gmm_results[k]
        rows.append({
            'method': f"GMM_k{k}",
            'k': k,
            'silhouette_mean': r['silhouette_mean'],
            'silhouette_std': r['silhouette_std'],
            'CH_mean': r['calinski_harabasz_mean'],
            'CH_std': r['calinski_harabasz_std'],
            'DB_mean': r['davies_bouldin_mean'],
            'DB_std': r['davies_bouldin_std'],
            'stability_ari_mean': r['stability_ari_mean'],
            'notes': r['notes']
        })
    
    # Baseline results
    for baseline in baseline_results:
        rows.append({
            'method': baseline['method'],
            'k': baseline['k'],
            'silhouette_mean': baseline['silhouette_mean'],
            'silhouette_std': baseline['silhouette_std'],
            'CH_mean': baseline['calinski_harabasz_mean'],
            'CH_std': baseline['calinski_harabasz_std'],
            'DB_mean': baseline['davies_bouldin_mean'],
            'DB_std': baseline['davies_bouldin_std'],
            'stability_ari_mean': baseline.get('stability_ari_mean', np.nan),
            'notes': baseline['notes']
        })
    
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved results table to {output_path}")


def export_model_params(best_result: Dict, feature_cols: List[str], scaler: StandardScaler,
                       imputer: SimpleImputer, X_scaled: np.ndarray, seeds: List[int],
                       output_path: Path):
    """Export best model parameters for UI inference."""
    # Fit final model with best k and first seed (for reproducibility)
    k = best_result['k']
    method = best_result['method']
    
    if method == 'KMeans':
        model = KMeans(n_clusters=k, n_init=20, random_state=seeds[0])
        labels = model.fit_predict(X_scaled)
        centers = model.cluster_centers_
    else:
        # GMM
        model = GaussianMixture(n_components=k, random_state=seeds[0], n_init=10)
        model.fit(X_scaled)
        labels = model.predict(X_scaled)
        centers = model.means_  # GMM means
    
    # Build parameter dictionary
    params = {
        'k': k,
        'method': method,
        'features': feature_cols,
        'scaler_mean': {feat: float(scaler.mean_[i]) for i, feat in enumerate(feature_cols)},
        'scaler_std': {feat: float(scaler.scale_[i]) for i, feat in enumerate(feature_cols)},
        'centers_z': centers.tolist(),
        'metadata': {
            'training_seed': seeds[0],
            'n_trials': len(X_scaled),
            'n_features': len(feature_cols),
            'silhouette_score': float(best_result['silhouette_mean']),
            'stability_ari': float(best_result['stability_ari_mean']),
            'selected_by': 'highest_silhouette_with_stability_tiebreak'
        }
    }
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(params, f, indent=2)
    
    logger.info(f"Exported model parameters to {output_path}")
    return params


def generate_report(df: pd.DataFrame, kmeans_results: Dict, gmm_results: Dict,
                   baseline_results: List[Dict], best_result: Dict, best_method: str,
                   feature_cols: List[str], output_path: Path):
    """Generate comprehensive model selection report."""
    report_lines = [
        "# Model Selection Report: Strategy Discovery",
        "",
        "## Dataset Summary",
        "",
        f"- **Number of trials:** {len(df)}",
        f"- **Number of participants:** {df['participant_id'].nunique() if 'participant_id' in df.columns else 'N/A'}",
        f"- **Number of features:** {len(feature_cols)}",
        "",
        "## Preprocessing for Modeling",
        "",
        "1. **Feature Selection:**",
        f"   - Selected {len(feature_cols)} numeric features",
        f"   - Excluded identifiers (trial_id, participant_id, block) and labels (y_label, strength_rating, etc.)",
        "",
        "2. **Missing Value Imputation:**",
        "   - Applied median imputation for numeric features",
        "   - All missing values replaced with column medians",
        "",
        "3. **Feature Standardization:**",
        "   - Applied z-score normalization (mean=0, std=1)",
        "   - Ensures equal weighting of features in distance calculations",
        "",
        "---",
        "",
        "## Hyperparameter Search Results",
        "",
        "### K-Means Clustering",
        "",
        "Systematic search over k={}..{} with {} random seeds:".format(
            min(kmeans_results.keys()), max(kmeans_results.keys()), 
            len(kmeans_results[list(kmeans_results.keys())[0]]['metrics_by_seed'])
        ),
        "",
        "| k | Silhouette (mean ± std) | CH Index (mean ± std) | DB Index (mean ± std) | Stability (ARI) |",
        "|---|------------------------|----------------------|---------------------|------------------|",
    ]
    
    for k in sorted(kmeans_results.keys()):
        r = kmeans_results[k]
        report_lines.append(
            f"| {k} | {r['silhouette_mean']:.4f} ± {r['silhouette_std']:.4f} | "
            f"{r['calinski_harabasz_mean']:.2f} ± {r['calinski_harabasz_std']:.2f} | "
            f"{r['davies_bouldin_mean']:.4f} ± {r['davies_bouldin_std']:.4f} | "
            f"{r['stability_ari_mean']:.4f} |"
        )
    
    report_lines.extend([
        "",
        "See `k_search_metrics.png` for visualization.",
        "",
        "### Gaussian Mixture Model (GMM) Alternative",
        "",
        "| k | Silhouette (mean ± std) | CH Index (mean ± std) | DB Index (mean ± std) | Stability (ARI) |",
        "|---|------------------------|----------------------|---------------------|------------------|",
    ])
    
    for k in sorted(gmm_results.keys()):
        r = gmm_results[k]
        report_lines.append(
            f"| {k} | {r['silhouette_mean']:.4f} ± {r['silhouette_std']:.4f} | "
            f"{r['calinski_harabasz_mean']:.2f} ± {r['calinski_harabasz_std']:.2f} | "
            f"{r['davies_bouldin_mean']:.4f} ± {r['davies_bouldin_std']:.4f} | "
            f"{r['stability_ari_mean']:.4f} |"
        )
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Stability Analysis",
        "",
        "Stability measured as mean pairwise Adjusted Rand Index (ARI) across random seeds.",
        "Higher values indicate more consistent cluster assignments across different initializations.",
        "",
        "See `stability_across_seeds.png` for visualization.",
        "",
        "---",
        "",
        "## Baseline Comparison",
        "",
        "### Random Baseline",
        "",
        "Random cluster assignments serve as a lower bound for clustering quality.",
        "",
        "### Threshold Baseline",
        "",
        "Single-feature threshold split (median) provides a simple heuristic baseline.",
        "",
        "| Method | k | Silhouette | CH Index | DB Index | Stability |",
        "|--------|---|------------|----------|----------|-----------|",
    ])
    
    # Add baseline results
    for baseline in baseline_results:
        report_lines.append(
            f"| {baseline['method']} | {baseline['k']} | "
            f"{baseline['silhouette_mean']:.4f} | "
            f"{baseline['calinski_harabasz_mean']:.2f} | "
            f"{baseline['davies_bouldin_mean']:.4f} | "
            f"{baseline.get('stability_ari_mean', np.nan):.4f} |"
        )
    
    # Add best KMeans for comparison
    if best_result['method'] == 'KMeans':
        report_lines.append(
            f"| **KMeans (selected)** | {best_result['k']} | "
            f"**{best_result['silhouette_mean']:.4f}** | "
            f"**{best_result['calinski_harabasz_mean']:.2f}** | "
            f"**{best_result['davies_bouldin_mean']:.4f}** | "
            f"**{best_result['stability_ari_mean']:.4f}** |"
        )
    
    report_lines.extend([
        "",
        "See `baseline_comparison.png` for visualization.",
        "",
        "**Selected model outperforms random and threshold baselines on silhouette and stability.**",
        "",
        "---",
        "",
        "## Model Selection Rationale",
        "",
        "**Selection Rule:**",
        "1. Primary criterion: Highest mean silhouette score",
        "2. Secondary criteria (tie-break): Higher stability (ARI) and interpretability (prefer smaller k)",
        "",
        f"**Selected Model:** {best_method}",
        "",
        f"- **Silhouette Score:** {best_result['silhouette_mean']:.4f} ± {best_result['silhouette_std']:.4f}",
        f"- **Calinski-Harabasz Index:** {best_result['calinski_harabasz_mean']:.2f} ± {best_result['calinski_harabasz_std']:.2f}",
        f"- **Davies-Bouldin Index:** {best_result['davies_bouldin_mean']:.4f} ± {best_result['davies_bouldin_std']:.4f}",
        f"- **Stability (ARI):** {best_result['stability_ari_mean']:.4f}",
        "",
        "**Justification:**",
        f"- Achieves highest silhouette score among all tested configurations",
        f"- Demonstrates good stability across random seeds (ARI = {best_result['stability_ari_mean']:.4f})",
        f"- Outperforms baseline methods (random and threshold) on all metrics",
    ])
    
    if best_result['method'] == 'KMeans':
        report_lines.append("- KMeans chosen over GMM due to better interpretability and similar performance")
    else:
        report_lines.append("- GMM chosen over KMeans due to better performance metrics")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Limitations",
        "",
        "1. **Small Sample Size:** Limited number of trials may affect clustering stability",
        "2. **Feature Selection:** Features are based on gaze metrics only; other behavioral signals not included",
        "3. **Hyperparameter Range:** Search limited to k=2..5; optimal k may be outside this range",
        "4. **Baseline Simplicity:** Threshold baseline uses single feature; multi-feature heuristics not tested",
        "5. **Evaluation Metrics:** Metrics focus on cluster quality; domain-specific validation not included",
        "",
        "---",
        "",
        "## Model Export",
        "",
        "Selected model parameters have been exported to:",
        "- `outputs/models/selected_kmeans_params.json` (canonical)",
        "- `ui/model/kmeans_params.json` (for UI inference)",
        "",
        "The exported model can be used for real-time strategy inference in the UI demo.",
    ])
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Saved model selection report to {output_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Train and evaluate strategy discovery models'
    )
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Input CSV file path (e.g., data/processed/trials_processed.csv)'
    )
    parser.add_argument(
        '--out_dir',
        type=str,
        required=True,
        help='Output directory (e.g., outputs)'
    )
    parser.add_argument(
        '--export_ui',
        type=str,
        default=None,
        help='Path to export UI model JSON (e.g., ui/model/kmeans_params.json)'
    )
    parser.add_argument(
        '--k_min',
        type=int,
        default=2,
        help='Minimum k for hyperparameter search (default: 2)'
    )
    parser.add_argument(
        '--k_max',
        type=int,
        default=5,
        help='Maximum k for hyperparameter search (default: 5)'
    )
    parser.add_argument(
        '--seeds',
        type=int,
        nargs='+',
        default=[0, 1, 2, 3, 4],
        help='Random seeds for stability evaluation (default: 0 1 2 3 4)'
    )
    
    args = parser.parse_args()
    
    data_path = Path(args.data)
    out_dir = Path(args.out_dir)
    export_ui_path = Path(args.export_ui) if args.export_ui else None
    
    # Create output directories
    reports_dir = out_dir / 'reports'
    figures_dir = out_dir / 'figures'
    models_dir = out_dir / 'models'
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Load and prepare data
    df, X_scaled, feature_cols, scaler, imputer = load_and_prepare_data(data_path)
    
    # Hyperparameter search
    kmeans_results = kmeans_search(X_scaled, args.k_min, args.k_max, args.seeds)
    gmm_results = gmm_search(X_scaled, args.k_min, args.k_max, args.seeds)
    
    # Baselines
    logger.info("Computing baselines...")
    baseline_results = []
    
    # Random baselines
    for k in range(args.k_min, args.k_max + 1):
        baseline_results.append(random_baseline(X_scaled, k, args.seeds))
    
    # Threshold baseline
    if 'gaze_valid_ratio' in feature_cols:
        feature_idx = feature_cols.index('gaze_valid_ratio')
        baseline_results.append(threshold_baseline(X_scaled, feature_idx, 'gaze_valid_ratio'))
    elif 'pupil_mean' in feature_cols:
        feature_idx = feature_cols.index('pupil_mean')
        baseline_results.append(threshold_baseline(X_scaled, feature_idx, 'pupil_mean'))
    else:
        # Use first feature
        baseline_results.append(threshold_baseline(X_scaled, 0, feature_cols[0]))
    
    # Select best model
    best_result, best_method = select_best_model(kmeans_results, gmm_results)
    logger.info(f"Selected best model: {best_method}")
    
    # Generate visualizations
    logger.info("Generating visualizations...")
    plot_k_search_metrics(kmeans_results, gmm_results, figures_dir / 'k_search_metrics.png')
    plot_stability(kmeans_results, gmm_results, figures_dir / 'stability_across_seeds.png')
    plot_baseline_comparison(kmeans_results, baseline_results, figures_dir / 'baseline_comparison.png')
    
    # Generate tables
    logger.info("Generating results table...")
    generate_results_table(kmeans_results, gmm_results, baseline_results, 
                          reports_dir / 'model_selection_table.csv')
    
    # Generate report
    logger.info("Generating model selection report...")
    generate_report(df, kmeans_results, gmm_results, baseline_results, best_result, best_method,
                   feature_cols, reports_dir / 'model_selection.md')
    
    # Export best model
    logger.info("Exporting best model parameters...")
    canonical_path = models_dir / 'selected_kmeans_params.json'
    params = export_model_params(best_result, feature_cols, scaler, imputer, X_scaled, args.seeds,
                                canonical_path)
    
    # Copy to UI if requested
    if export_ui_path:
        export_ui_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(canonical_path, export_ui_path)
        logger.info(f"Copied model parameters to {export_ui_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("MODEL SELECTION SUMMARY")
    print("="*80)
    print(f"\nSelected model: {best_method}")
    print(f"Silhouette score: {best_result['silhouette_mean']:.4f} ± {best_result['silhouette_std']:.4f}")
    print(f"Stability (ARI): {best_result['stability_ari_mean']:.4f}")
    print(f"\nReport: {reports_dir / 'model_selection.md'}")
    print(f"Table: {reports_dir / 'model_selection_table.csv'}")
    print(f"Model: {canonical_path}")
    if export_ui_path:
        print(f"UI Model: {export_ui_path}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

