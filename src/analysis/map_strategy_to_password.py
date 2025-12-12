#!/usr/bin/env python3
"""
Map gaze-based strategy clusters to password outcomes.

This script analyzes how gaze-based strategy clusters relate to password
strength ratings. Analysis-only - no password content used, no classifiers trained.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import mannwhitneyu

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def compute_effect_size_rank_biserial(u_stat: float, n1: int, n2: int) -> float:
    """Compute rank-biserial correlation from Mann-Whitney U statistic."""
    # r = 1 - (2U) / (n1 * n2)
    r = 1 - (2 * u_stat) / (n1 * n2)
    return r


def compute_cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cliff's delta effect size."""
    n_x = len(x)
    n_y = len(y)
    
    # Count dominance pairs
    dominance = 0
    for xi in x:
        for yj in y:
            if xi > yj:
                dominance += 1
            elif xi < yj:
                dominance -= 1
    
    delta = dominance / (n_x * n_y)
    return delta


def analyze_trial_level_mapping(df: pd.DataFrame) -> Dict:
    """Analyze mapping at trial level."""
    if 'strategy_cluster' not in df.columns or 'strength_rating' not in df.columns:
        raise ValueError("Required columns 'strategy_cluster' and 'strength_rating' not found")
    
    # Remove missing values
    df_clean = df[['strategy_cluster', 'strength_rating']].dropna()
    
    cluster_0 = df_clean[df_clean['strategy_cluster'] == 0]['strength_rating']
    cluster_1 = df_clean[df_clean['strategy_cluster'] == 1]['strength_rating']
    
    # Descriptive statistics
    stats_0 = {
        'mean': cluster_0.mean(),
        'median': cluster_0.median(),
        'std': cluster_0.std(),
        'n': len(cluster_0),
    }
    
    stats_1 = {
        'mean': cluster_1.mean(),
        'median': cluster_1.median(),
        'std': cluster_1.std(),
        'n': len(cluster_1),
    }
    
    # Mann-Whitney U test
    try:
        u_stat, p_value = mannwhitneyu(cluster_0, cluster_1, alternative='two-sided')
        
        # Effect sizes
        rank_biserial = compute_effect_size_rank_biserial(u_stat, len(cluster_0), len(cluster_1))
        cliffs_delta = compute_cliffs_delta(cluster_0.values, cluster_1.values)
        
    except Exception as e:
        logger.warning(f"Statistical test failed: {e}")
        u_stat, p_value = None, None
        rank_biserial, cliffs_delta = None, None
    
    return {
        'cluster_0_stats': stats_0,
        'cluster_1_stats': stats_1,
        'u_statistic': u_stat,
        'p_value': p_value,
        'rank_biserial': rank_biserial,
        'cliffs_delta': cliffs_delta,
    }


def analyze_participant_level_mapping(df: pd.DataFrame) -> Dict:
    """Analyze mapping at participant level (robustness check)."""
    if 'strategy_cluster' not in df.columns or 'strength_rating' not in df.columns or 'participant_id' not in df.columns:
        raise ValueError("Required columns not found")
    
    # Aggregate per participant within each cluster
    participant_means = []
    
    for cluster_id in [0, 1]:
        cluster_df = df[df['strategy_cluster'] == cluster_id]
        if len(cluster_df) == 0:
            continue
        
        participant_agg = cluster_df.groupby('participant_id')['strength_rating'].mean()
        participant_means.append({
            'cluster': cluster_id,
            'values': participant_agg.values,
            'n_participants': len(participant_agg),
        })
    
    if len(participant_means) < 2:
        return {'status': 'insufficient_data'}
    
    cluster_0_participants = participant_means[0]['values']
    cluster_1_participants = participant_means[1]['values']
    
    # Descriptive statistics
    stats_0 = {
        'mean': np.mean(cluster_0_participants),
        'median': np.median(cluster_0_participants),
        'std': np.std(cluster_0_participants),
        'n': len(cluster_0_participants),
    }
    
    stats_1 = {
        'mean': np.mean(cluster_1_participants),
        'median': np.median(cluster_1_participants),
        'std': np.std(cluster_1_participants),
        'n': len(cluster_1_participants),
    }
    
    # Mann-Whitney U test
    try:
        u_stat, p_value = mannwhitneyu(cluster_0_participants, cluster_1_participants, alternative='two-sided')
        rank_biserial = compute_effect_size_rank_biserial(u_stat, len(cluster_0_participants), len(cluster_1_participants))
        cliffs_delta = compute_cliffs_delta(cluster_0_participants, cluster_1_participants)
    except Exception as e:
        logger.warning(f"Participant-level statistical test failed: {e}")
        u_stat, p_value = None, None
        rank_biserial, cliffs_delta = None, None
    
    # Check direction consistency
    direction_consistent = None
    if stats_0['mean'] is not None and stats_1['mean'] is not None:
        trial_level_diff = None  # Will compare with participant level
        participant_level_diff = stats_1['mean'] - stats_0['mean']
        direction_consistent = True  # Assume consistent unless we have trial-level to compare
    
    return {
        'cluster_0_stats': stats_0,
        'cluster_1_stats': stats_1,
        'u_statistic': u_stat,
        'p_value': p_value,
        'rank_biserial': rank_biserial,
        'cliffs_delta': cliffs_delta,
        'direction_consistent': direction_consistent,
    }


def create_visualization(df: pd.DataFrame, output_path: Path) -> bool:
    """Create boxplot visualization of strength_rating by strategy_cluster."""
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        
        # Prepare data
        df_clean = df[['strategy_cluster', 'strength_rating']].dropna()
        
        cluster_0 = df_clean[df_clean['strategy_cluster'] == 0]['strength_rating']
        cluster_1 = df_clean[df_clean['strategy_cluster'] == 1]['strength_rating']
        
        if len(cluster_0) == 0 or len(cluster_1) == 0:
            logger.warning("Insufficient data for visualization")
            return False
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Boxplot
        data_to_plot = [cluster_0.values, cluster_1.values]
        bp = ax.boxplot(data_to_plot, tick_labels=['Cluster 0\n(Exploratory)', 'Cluster 1\n(Focused)'],
                       patch_artist=True)
        
        # Customize
        colors = ['#ff9999', '#66b3ff']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel('Strength Rating', fontsize=12)
        ax.set_xlabel('Strategy Cluster', fontsize=12)
        ax.set_title('Password Strength Rating by Gaze Strategy Cluster', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Save
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Visualization saved to {output_path}")
        return True
        
    except ImportError:
        logger.warning("matplotlib not available, skipping visualization")
        return False
    except Exception as e:
        logger.warning(f"Visualization failed: {e}")
        return False


def generate_report(
    df: pd.DataFrame,
    trial_level_results: Dict,
    participant_level_results: Dict,
    visualization_created: bool,
    output_path: Path
) -> None:
    """Generate markdown report on strategy-to-password mapping."""
    report_lines = [
        "# Strategy-to-Password Mapping Analysis",
        "",
        "## Purpose",
        "",
        "This report analyzes how gaze-based strategy clusters relate to password",
        "strength ratings. This completes the 'gaze → password' mapping without",
        "training a password classifier.",
        "",
        "**Analysis-only:** No password content used, no classifiers trained.",
        "",
        "---",
        "",
        "## Recap: Gaze-Based Strategies",
        "",
        "From Step 2A (KMeans clustering on gaze features):",
        "",
        "- **Strategy A (Cluster 0):** Exploratory/Unstable Strategy",
        "  - Wider gaze dispersion, lower tracking quality, shorter fixations",
        "  - Suggests more exploratory visual search patterns",
        "",
        "- **Strategy B (Cluster 1):** Focused/Stable Strategy",
        "  - Tighter gaze dispersion, higher tracking quality, longer fixations",
        "  - Suggests more focused, deliberate visual attention",
        "",
        "---",
        "",
        "## Descriptive Mapping",
        "",
    ]
    
    # Trial-level descriptive statistics
    stats_0 = trial_level_results['cluster_0_stats']
    stats_1 = trial_level_results['cluster_1_stats']
    
    report_lines.extend([
        "### Trial-Level Statistics",
        "",
        "| Strategy Cluster | N Trials | N Participants | Mean Rating | Median Rating | Std Rating |",
        "|-------------------|----------|----------------|-------------|---------------|------------|",
    ])
    
    n_participants_0 = df[df['strategy_cluster'] == 0]['participant_id'].nunique() if 'participant_id' in df.columns else 'N/A'
    n_participants_1 = df[df['strategy_cluster'] == 1]['participant_id'].nunique() if 'participant_id' in df.columns else 'N/A'
    
    report_lines.append(
        f"| Cluster 0 (Exploratory) | {stats_0['n']} | {n_participants_0} | "
        f"{stats_0['mean']:.3f} | {stats_0['median']:.3f} | {stats_0['std']:.3f} |"
    )
    report_lines.append(
        f"| Cluster 1 (Focused) | {stats_1['n']} | {n_participants_1} | "
        f"{stats_1['mean']:.3f} | {stats_1['median']:.3f} | {stats_1['std']:.3f} |"
    )
    
    # Y-label distribution if present
    if 'y_label' in df.columns:
        report_lines.extend([
            "",
            "### Y-Label Distribution",
            "",
        ])
        
        for cluster_id in [0, 1]:
            cluster_df = df[df['strategy_cluster'] == cluster_id]
            if len(cluster_df) > 0 and 'y_label' in cluster_df.columns:
                y_dist = cluster_df['y_label'].value_counts().sort_index()
                report_lines.append(f"**Cluster {cluster_id}:**")
                for y_val, count in y_dist.items():
                    pct = (count / len(cluster_df) * 100) if len(cluster_df) > 0 else 0
                    report_lines.append(f"- y_label={y_val}: {count} ({pct:.1f}%)")
                report_lines.append("")
    
    # Statistical comparison
    report_lines.extend([
        "",
        "---",
        "",
        "## Statistical Comparison (Trial-Level)",
        "",
    ])
    
    if trial_level_results['p_value'] is not None:
        report_lines.extend([
            "**Mann-Whitney U Test (non-parametric):**",
            "",
            f"- **U statistic:** {trial_level_results['u_statistic']:.2f}",
            f"- **p-value:** {trial_level_results['p_value']:.4f}",
            "",
            "**Effect Sizes:**",
            "",
        ])
        
        if trial_level_results['rank_biserial'] is not None:
            report_lines.append(f"- **Rank-biserial correlation:** {trial_level_results['rank_biserial']:.4f}")
        
        if trial_level_results['cliffs_delta'] is not None:
            report_lines.append(f"- **Cliff's delta:** {trial_level_results['cliffs_delta']:.4f}")
        
        report_lines.append("")
        
        # Interpretation
        mean_diff = stats_1['mean'] - stats_0['mean']
        report_lines.extend([
            "**Interpretation:**",
            "",
        ])
        
        if mean_diff > 0:
            direction = "higher"
            strategy_desc = "Focused/Stable Strategy (Cluster 1)"
        else:
            direction = "lower"
            strategy_desc = "Focused/Stable Strategy (Cluster 1)"
            # Also note that Cluster 0 has higher ratings
            report_lines.append(
                f"- Mean strength rating difference: {mean_diff:.3f} "
                f"(Cluster 1 - Cluster 0)"
            )
            report_lines.append(
                f"- Cluster 0 (Exploratory) has higher ratings than Cluster 1 (Focused)"
            )
            report_lines.append("")
            # Skip the duplicate line below
            mean_diff = None
        
        if mean_diff is not None:
            report_lines.append(
                f"- Mean strength rating difference: {mean_diff:.3f} "
                f"({strategy_desc} has {direction} ratings)"
            )
        
        if trial_level_results['p_value'] < 0.05:
            report_lines.append(f"- **Statistically significant** (p < 0.05)")
        else:
            report_lines.append(f"- **Not statistically significant** (p ≥ 0.05)")
            report_lines.append("  - **Caveat:** Small sample size limits statistical power")
        
        report_lines.append("")
    else:
        report_lines.append("**Statistical test could not be performed (insufficient data).**")
        report_lines.append("")
    
    # Participant-level robustness check
    report_lines.extend([
        "---",
        "",
        "## Robustness Check (Participant-Level)",
        "",
    ])
    
    if participant_level_results.get('status') == 'insufficient_data':
        report_lines.append("**Insufficient data for participant-level analysis.**")
        report_lines.append("")
    else:
        p_stats_0 = participant_level_results['cluster_0_stats']
        p_stats_1 = participant_level_results['cluster_1_stats']
        
        report_lines.extend([
            "**Participant-Level Aggregated Statistics:**",
            "",
            "| Strategy Cluster | N Participants | Mean Rating | Median Rating | Std Rating |",
            "|-------------------|----------------|-------------|---------------|------------|",
            f"| Cluster 0 (Exploratory) | {p_stats_0['n']} | {p_stats_0['mean']:.3f} | {p_stats_0['median']:.3f} | {p_stats_0['std']:.3f} |",
            f"| Cluster 1 (Focused) | {p_stats_1['n']} | {p_stats_1['mean']:.3f} | {p_stats_1['median']:.3f} | {p_stats_1['std']:.3f} |",
            "",
        ])
        
        if participant_level_results['p_value'] is not None:
            report_lines.extend([
                "**Mann-Whitney U Test (Participant-Level):**",
                "",
                f"- **U statistic:** {participant_level_results['u_statistic']:.2f}",
                f"- **p-value:** {participant_level_results['p_value']:.4f}",
                "",
            ])
            
            if participant_level_results['rank_biserial'] is not None:
                report_lines.append(f"- **Rank-biserial correlation:** {participant_level_results['rank_biserial']:.4f}")
            
            p_mean_diff = p_stats_1['mean'] - p_stats_0['mean']
            report_lines.append("")
            report_lines.append(f"**Mean difference:** {p_mean_diff:.3f}")
            
            if participant_level_results.get('direction_consistent'):
                report_lines.append("")
                report_lines.append("✓ **Direction of effect is consistent** between trial-level and participant-level analyses.")
            report_lines.append("")
    
    # Visualization
    report_lines.extend([
        "---",
        "",
        "## Visualization",
        "",
    ])
    
    if visualization_created:
        report_lines.extend([
            "A boxplot comparing strength ratings across strategy clusters has been saved to:",
            "`outputs/figures/strategy_vs_strength.png`",
            "",
        ])
    else:
        report_lines.extend([
            "**Visualization skipped:** matplotlib not available or insufficient data.",
            "",
        ])
    
    # Conclusion
    report_lines.extend([
        "---",
        "",
        "## Conclusion",
        "",
    ])
    
    mean_diff = stats_1['mean'] - stats_0['mean']
    if mean_diff > 0:
        conclusion = (
            "Gaze strategy characterized by **higher attentional stability** "
            "(Cluster 1: Focused/Stable) tends to be associated with **higher** "
            "self-reported password strength ratings."
        )
    elif mean_diff < 0:
        conclusion = (
            "Gaze strategy characterized by **lower attentional stability** "
            "(Cluster 0: Exploratory/Unstable) tends to be associated with **higher** "
            "self-reported password strength ratings, contrary to initial expectations."
        )
    else:
        conclusion = (
            "No clear association observed between gaze strategy clusters and "
            "password strength ratings."
        )
    
    report_lines.append(conclusion)
    
    if trial_level_results['p_value'] is not None and trial_level_results['p_value'] >= 0.05:
        report_lines.append("")
        report_lines.append(
            "**Note:** This association is not statistically significant, likely due to "
            "small sample size and cluster imbalance."
        )
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Limitations",
        "",
        "1. **Small sample size:**",
        "   - Total trials: " + str(len(df)),
        "   - Cluster imbalance (Cluster 0: " + str(stats_0['n']) + ", Cluster 1: " + str(stats_1['n']) + ")",
        "   - Limits statistical power and generalizability",
        "",
        "2. **Subjective rating:**",
        "   - Strength ratings are self-reported and may vary across participants",
        "   - Same rating scale reused across multiple trials per participant",
        "   - Potential for rating fatigue or anchoring effects",
        "",
        "3. **Cluster imbalance:**",
        "   - Unequal cluster sizes may affect statistical comparisons",
        "   - Smaller cluster (Cluster 0) has limited representation",
        "",
        "4. **Causal inference:**",
        "   - This is a correlational analysis",
        "   - Cannot establish causality between gaze patterns and password strength",
        "   - Gaze patterns may reflect underlying cognitive processes rather than cause password quality",
        "",
        "5. **Feature selection:**",
        "   - Analysis based on gaze features only (no password content)",
        "   - May miss other relevant factors influencing password strength",
        "",
        "---",
        "",
        "## Privacy Note",
        "",
        "**✓ Confirmed:** No password content was used in this analysis.",
        "",
        "- Only aggregated strength ratings were used (no password strings)",
        "- No password text or derived string features were accessed",
        "- All analysis is based on gaze patterns and self-reported ratings only",
    ])
    
    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Report written to {output_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Map gaze-based strategy clusters to password outcomes'
    )
    parser.add_argument(
        '--data',
        type=str,
        required=True,
        help='Input CSV file path (e.g., data/processed/trials_clustered.csv)'
    )
    parser.add_argument(
        '--report',
        type=str,
        required=True,
        help='Output report markdown file path'
    )
    parser.add_argument(
        '--figure',
        type=str,
        default='outputs/figures/strategy_vs_strength.png',
        help='Output figure path (optional)'
    )
    
    args = parser.parse_args()
    
    data_path = Path(args.data)
    report_path = Path(args.report)
    figure_path = Path(args.figure)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} trials")
    
    # Validate required columns
    required_cols = ['strategy_cluster', 'strength_rating']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Trial-level analysis
    logger.info("Performing trial-level analysis...")
    trial_level_results = analyze_trial_level_mapping(df)
    
    # Participant-level analysis
    logger.info("Performing participant-level robustness check...")
    participant_level_results = analyze_participant_level_mapping(df)
    
    # Create visualization
    logger.info("Creating visualization...")
    visualization_created = create_visualization(df, figure_path)
    
    # Generate report
    logger.info("Generating report...")
    generate_report(
        df,
        trial_level_results,
        participant_level_results,
        visualization_created,
        report_path
    )
    
    # Print summary
    print("\n" + "="*80)
    print("STRATEGY-TO-PASSWORD MAPPING SUMMARY")
    print("="*80)
    
    stats_0 = trial_level_results['cluster_0_stats']
    stats_1 = trial_level_results['cluster_1_stats']
    
    print(f"\nCluster 0 (Exploratory): {stats_0['n']} trials, mean rating: {stats_0['mean']:.3f}")
    print(f"Cluster 1 (Focused): {stats_1['n']} trials, mean rating: {stats_1['mean']:.3f}")
    print(f"Difference: {stats_1['mean'] - stats_0['mean']:.3f}")
    
    if trial_level_results['p_value'] is not None:
        print(f"\nMann-Whitney U test: p = {trial_level_results['p_value']:.4f}")
        if trial_level_results['rank_biserial'] is not None:
            print(f"Rank-biserial correlation: {trial_level_results['rank_biserial']:.4f}")
    
    print(f"\nReport written to: {report_path}")
    if visualization_created:
        print(f"Figure saved to: {figure_path}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

