#!/usr/bin/env python3
"""
Exploratory Data Analysis (EDA) for trial-level gaze features.

This script produces comprehensive EDA statistics, visualizations, and reports
to surface key data issues relevant to modeling decisions.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Key quality columns for detailed statistics
QUALITY_COLUMNS = [
    'gaze_valid_ratio',
    'gaze_x_missing_rate',
    'gaze_y_missing_rate',
    'pupil_mean',
    'fixation_std_duration',
    'gaze_dispersion'
]


def load_data(data_path: Path) -> pd.DataFrame:
    """Load and validate input data."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {data_path}\n"
            f"Please run the preprocessing pipeline first:\n"
            f"  python -m src.pipeline.preprocess_all \\\n"
            f"    --raw_dir data/raw \\\n"
            f"    --out_csv data/processed/trials_processed.csv \\\n"
            f"    --manifest outputs/reports/preprocess_manifest.json"
        )
    
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} trials, {len(df.columns)} columns")
    
    return df


def compute_dataset_overview(df: pd.DataFrame) -> Dict:
    """Compute dataset overview statistics."""
    overview = {
        'n_trials': len(df),
        'n_participants': df['participant_id'].nunique() if 'participant_id' in df.columns else None,
        'n_columns': len(df.columns),
        'columns': list(df.columns),
    }
    
    # Missing data per column
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    overview['missing_pct'] = missing_pct.to_dict()
    
    # Descriptive statistics for quality columns
    quality_stats = {}
    for col in QUALITY_COLUMNS:
        if col in df.columns:
            quality_stats[col] = {
                'mean': float(df[col].mean()),
                'std': float(df[col].std()),
                'median': float(df[col].median()),
                'min': float(df[col].min()),
                'max': float(df[col].max()),
            }
    
    overview['quality_stats'] = quality_stats
    
    return overview


def identify_data_issues(df: pd.DataFrame) -> Dict:
    """Identify key data issues."""
    issues = {}
    
    # Low gaze validity
    if 'gaze_valid_ratio' in df.columns:
        issues['low_gaze_validity'] = {
            'median': float(df['gaze_valid_ratio'].median()),
            'mean': float(df['gaze_valid_ratio'].mean()),
            'min': float(df['gaze_valid_ratio'].min()),
            'max': float(df['gaze_valid_ratio'].max()),
        }
    
    # High missingness
    if 'gaze_x_missing_rate' in df.columns and 'gaze_y_missing_rate' in df.columns:
        avg_missing = (df['gaze_x_missing_rate'] + df['gaze_y_missing_rate']) / 2.0
        issues['high_missingness'] = {
            'gaze_x_missing_rate': {
                'median': float(df['gaze_x_missing_rate'].median()),
                'mean': float(df['gaze_x_missing_rate'].mean()),
            },
            'gaze_y_missing_rate': {
                'median': float(df['gaze_y_missing_rate'].median()),
                'mean': float(df['gaze_y_missing_rate'].mean()),
            },
            'avg_missing_rate': {
                'median': float(avg_missing.median()),
                'mean': float(avg_missing.mean()),
            }
        }
    
    # Imbalance: y_label
    if 'y_label' in df.columns:
        y_dist = df['y_label'].value_counts().sort_index()
        issues['y_label_imbalance'] = {
            'counts': y_dist.to_dict(),
            'percentages': (y_dist / len(df) * 100).to_dict(),
        }
    
    # Imbalance: strategy_cluster
    if 'strategy_cluster' in df.columns:
        cluster_dist = df['strategy_cluster'].value_counts().sort_index()
        issues['strategy_cluster_imbalance'] = {
            'counts': cluster_dist.to_dict(),
            'percentages': (cluster_dist / len(df) * 100).to_dict(),
        }
    
    return issues


def plot_gaze_valid_ratio_distribution(df: pd.DataFrame, output_path: Path):
    """Plot histogram of gaze_valid_ratio with median line."""
    if 'gaze_valid_ratio' not in df.columns:
        logger.warning("gaze_valid_ratio column not found, skipping plot")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    values = df['gaze_valid_ratio'].dropna()
    median_val = values.median()
    
    ax.hist(values, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(median_val, color='red', linestyle='--', linewidth=2, 
               label=f'Median: {median_val:.3f}')
    
    ax.set_xlabel('Gaze Valid Ratio', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Distribution of Gaze Valid Ratio', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved plot to {output_path}")


def plot_missingness_distribution(df: pd.DataFrame, output_path: Path):
    """Plot bar chart of missing rates for top 10 most-missing columns."""
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    top_10 = missing_pct.head(10)
    
    if len(top_10) == 0:
        logger.warning("No missing data found, skipping plot")
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars = ax.barh(range(len(top_10)), top_10.values, color='coral', alpha=0.7)
    ax.set_yticks(range(len(top_10)))
    ax.set_yticklabels(top_10.index, fontsize=10)
    ax.set_xlabel('Missing Rate (%)', fontsize=12)
    ax.set_title('Top 10 Columns by Missing Rate', fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels on bars
    for i, (idx, val) in enumerate(top_10.items()):
        ax.text(val + 0.5, i, f'{val:.1f}%', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved plot to {output_path}")


def plot_quality_scatter(df: pd.DataFrame, output_path: Path):
    """Scatter plot: gaze_valid_ratio vs average missing rate."""
    if 'gaze_valid_ratio' not in df.columns:
        logger.warning("gaze_valid_ratio column not found, skipping plot")
        return
    
    if 'gaze_x_missing_rate' not in df.columns or 'gaze_y_missing_rate' not in df.columns:
        logger.warning("Missing rate columns not found, skipping plot")
        return
    
    avg_missing = (df['gaze_x_missing_rate'] + df['gaze_y_missing_rate']) / 2.0
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    scatter = ax.scatter(df['gaze_valid_ratio'], avg_missing, 
                        alpha=0.6, s=50, color='steelblue', edgecolors='black', linewidth=0.5)
    
    ax.set_xlabel('Gaze Valid Ratio', fontsize=12)
    ax.set_ylabel('Average Missing Rate (Gaze X/Y)', fontsize=12)
    ax.set_title('Data Quality: Validity vs Missingness', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    
    # Identify potential outliers or patterns
    low_validity = df['gaze_valid_ratio'] < 0.1
    high_missing = avg_missing > 0.9
    
    if low_validity.sum() > 0:
        ax.text(0.02, 0.98, f'Low validity trials (<0.1): {low_validity.sum()}',
               transform=ax.transAxes, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
    
    if high_missing.sum() > 0:
        ax.text(0.02, 0.90, f'High missing trials (>0.9): {high_missing.sum()}',
               transform=ax.transAxes, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='orange', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved plot to {output_path}")


def plot_feature_correlation_heatmap(df: pd.DataFrame, output_path: Path):
    """Plot correlation heatmap for numeric features."""
    # Select numeric columns, excluding identifiers and labels
    exclude_cols = {'trial_id', 'participant_id', 'y_label', 'strategy_cluster', 
                    'block', 'match_method', 'strategy_label', 'y_strategy'}
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    if len(feature_cols) < 2:
        logger.warning("Insufficient numeric features for correlation heatmap")
        return
    
    # Compute correlation
    corr_matrix = df[feature_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    im = ax.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
    
    # Set ticks and labels
    ax.set_xticks(range(len(feature_cols)))
    ax.set_yticks(range(len(feature_cols)))
    ax.set_xticklabels(feature_cols, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(feature_cols, fontsize=8)
    
    # Adjust layout to prevent overlap
    plt.subplots_adjust(bottom=0.2, left=0.2)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Pearson Correlation', fontsize=10)
    
    # Add correlation values as text
    for i in range(len(feature_cols)):
        for j in range(len(feature_cols)):
            text = ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=7)
    
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved plot to {output_path}")


def plot_cluster_distribution(df: pd.DataFrame, output_path: Path):
    """Plot distribution of strategy_cluster if present."""
    if 'strategy_cluster' not in df.columns:
        logger.info("strategy_cluster column not found, skipping cluster distribution plot")
        return
    
    cluster_dist = df['strategy_cluster'].value_counts().sort_index()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    bars = ax.bar(cluster_dist.index.astype(str), cluster_dist.values, 
                  color=['#ff6b6b', '#4ecdc4'], alpha=0.7, edgecolor='black')
    
    ax.set_xlabel('Strategy Cluster', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Distribution of Strategy Clusters', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(height)}\n({height/len(df)*100:.1f}%)',
               ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved plot to {output_path}")


def generate_tables(df: pd.DataFrame, overview: Dict, issues: Dict, output_path: Path):
    """Generate CSV tables with EDA statistics."""
    tables = []
    
    # Table 1: Column missing rates
    missing_df = pd.DataFrame({
        'column': list(overview['missing_pct'].keys()),
        'missing_rate_pct': list(overview['missing_pct'].values())
    }).sort_values('missing_rate_pct', ascending=False)
    tables.append(('column_missing_rate', missing_df))
    
    # Table 2: y_label distribution (if present)
    if 'y_label_imbalance' in issues:
        y_dist = issues['y_label_imbalance']
        y_df = pd.DataFrame({
            'y_label': list(y_dist['counts'].keys()),
            'count': list(y_dist['counts'].values()),
            'percentage': list(y_dist['percentages'].values())
        })
        tables.append(('y_label_distribution', y_df))
    
    # Table 3: strategy_cluster distribution (if present)
    if 'strategy_cluster_imbalance' in issues:
        cluster_dist = issues['strategy_cluster_imbalance']
        cluster_df = pd.DataFrame({
            'strategy_cluster': list(cluster_dist['counts'].keys()),
            'count': list(cluster_dist['counts'].values()),
            'percentage': list(cluster_dist['percentages'].values())
        })
        tables.append(('strategy_cluster_distribution', cluster_df))
    
    # Table 4: Summary stats for quality columns
    quality_stats_list = []
    for col, stats in overview['quality_stats'].items():
        quality_stats_list.append({
            'column': col,
            'mean': stats['mean'],
            'std': stats['std'],
            'median': stats['median'],
            'min': stats['min'],
            'max': stats['max']
        })
    quality_df = pd.DataFrame(quality_stats_list)
    tables.append(('quality_summary_stats', quality_df))
    
    # Combine all tables into a single CSV with sheet-like structure
    # Use a simple format: each table separated by a header row
    with open(output_path, 'w', encoding='utf-8') as f:
        for table_name, table_df in tables:
            f.write(f"# {table_name}\n")
            table_df.to_csv(f, index=False)
            f.write("\n")
    
    logger.info(f"Saved tables to {output_path}")


def generate_report(overview: Dict, issues: Dict, output_path: Path):
    """Generate markdown EDA report."""
    report_lines = [
        "# Exploratory Data Analysis (EDA) Summary",
        "",
        "## Dataset Overview",
        "",
        f"- **Number of trials:** {overview['n_trials']}",
        f"- **Number of participants:** {overview['n_participants'] if overview['n_participants'] else 'N/A'}",
        f"- **Number of columns:** {overview['n_columns']}",
        "",
        "### Columns",
        "",
        "```",
        ", ".join(overview['columns']),
        "```",
        "",
        "### Missing Data per Column",
        "",
        "| Column | Missing Rate (%) |",
        "|--------|------------------|",
    ]
    
    # Add missing data table (top 20)
    missing_sorted = sorted(overview['missing_pct'].items(), key=lambda x: x[1], reverse=True)
    for col, pct in missing_sorted[:20]:
        report_lines.append(f"| {col} | {pct:.2f} |")
    
    if len(missing_sorted) > 20:
        report_lines.append(f"| ... | ... |")
        report_lines.append(f"| (showing top 20 of {len(missing_sorted)}) | |")
    
    report_lines.extend([
        "",
        "### Descriptive Statistics for Key Quality Columns",
        "",
        "| Column | Mean | Std | Median | Min | Max |",
        "|--------|------|-----|--------|-----|-----|",
    ])
    
    for col, stats in overview['quality_stats'].items():
        report_lines.append(
            f"| {col} | {stats['mean']:.4f} | {stats['std']:.4f} | "
            f"{stats['median']:.4f} | {stats['min']:.4f} | {stats['max']:.4f} |"
        )
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Key Data Issues",
        "",
    ])
    
    # Low gaze validity
    if 'low_gaze_validity' in issues:
        gv = issues['low_gaze_validity']
        report_lines.extend([
            "### Low Gaze Validity",
            "",
            f"- **Median gaze_valid_ratio:** {gv['median']:.4f}",
            f"- **Mean gaze_valid_ratio:** {gv['mean']:.4f}",
            f"- **Range:** [{gv['min']:.4f}, {gv['max']:.4f}]",
            "",
            f"**Interpretation:** {'Low' if gv['median'] < 0.2 else 'Moderate' if gv['median'] < 0.5 else 'Good'} gaze tracking quality. "
            f"Median validity of {gv['median']:.4f} indicates that on average, "
            f"{gv['median']*100:.1f}% of gaze samples are valid.",
            "",
        ])
    
    # High missingness
    if 'high_missingness' in issues:
        hm = issues['high_missingness']
        report_lines.extend([
            "### High Missingness",
            "",
            "**Gaze X Missing Rate:**",
            f"- Median: {hm['gaze_x_missing_rate']['median']:.4f}",
            f"- Mean: {hm['gaze_x_missing_rate']['mean']:.4f}",
            "",
            "**Gaze Y Missing Rate:**",
            f"- Median: {hm['gaze_y_missing_rate']['median']:.4f}",
            f"- Mean: {hm['gaze_y_missing_rate']['mean']:.4f}",
            "",
            "**Average Missing Rate (X+Y):**",
            f"- Median: {hm['avg_missing_rate']['median']:.4f}",
            f"- Mean: {hm['avg_missing_rate']['mean']:.4f}",
            "",
            f"**Interpretation:** {'High' if hm['avg_missing_rate']['median'] > 0.5 else 'Moderate' if hm['avg_missing_rate']['median'] > 0.2 else 'Low'} missing data rate. "
            f"Median missing rate of {hm['avg_missing_rate']['median']:.4f} indicates that on average, "
            f"{hm['avg_missing_rate']['median']*100:.1f}% of gaze coordinate data is missing.",
            "",
        ])
    
    # Imbalance: y_label
    if 'y_label_imbalance' in issues:
        y_dist = issues['y_label_imbalance']
        report_lines.extend([
            "### Label Imbalance (y_label)",
            "",
            "| y_label | Count | Percentage |",
            "|---------|-------|------------|",
        ])
        for label, count in sorted(y_dist['counts'].items()):
            pct = y_dist['percentages'][label]
            report_lines.append(f"| {label} | {count} | {pct:.1f}% |")
        
        max_pct = max(y_dist['percentages'].values())
        report_lines.append("")
        report_lines.append(
            f"**Interpretation:** {'Severe' if max_pct > 80 else 'Moderate' if max_pct > 70 else 'Mild'} class imbalance. "
            f"Largest class represents {max_pct:.1f}% of trials."
        )
        report_lines.append("")
    
    # Imbalance: strategy_cluster
    if 'strategy_cluster_imbalance' in issues:
        cluster_dist = issues['strategy_cluster_imbalance']
        report_lines.extend([
            "### Cluster Imbalance (strategy_cluster)",
            "",
            "| Cluster | Count | Percentage |",
            "|---------|-------|------------|",
        ])
        for cluster, count in sorted(cluster_dist['counts'].items()):
            pct = cluster_dist['percentages'][cluster]
            report_lines.append(f"| {cluster} | {count} | {pct:.1f}% |")
        
        max_pct = max(cluster_dist['percentages'].values())
        report_lines.append("")
        report_lines.append(
            f"**Interpretation:** {'Severe' if max_pct > 80 else 'Moderate' if max_pct > 70 else 'Mild'} cluster imbalance. "
            f"Largest cluster represents {max_pct:.1f}% of trials."
        )
        report_lines.append("")
    else:
        report_lines.extend([
            "### Cluster Distribution",
            "",
            "*Note: strategy_cluster column not present in dataset.*",
            "",
        ])
    
    report_lines.extend([
        "---",
        "",
        "## Visualizations",
        "",
        "The following visualizations have been generated:",
        "",
        "1. **gaze_valid_ratio_distribution.png**: Histogram of gaze validity ratios with median line",
        "2. **missingness_distribution.png**: Bar chart of missing rates for top 10 columns",
        "3. **quality_scatter_validity_vs_missingness.png**: Scatter plot showing relationship between validity and missingness",
    ])
    
    if 'strategy_cluster' in overview['columns']:
        report_lines.append("4. **cluster_distribution.png**: Distribution of strategy clusters")
    
    report_lines.extend([
        "",
        "5. **feature_correlation_heatmap.png**: Correlation matrix for numeric features (optional)",
        "",
        "---",
        "",
        "## Modeling Implications",
        "",
        "Based on the EDA findings:",
        "",
    ])
    
    # Add modeling implications based on issues found
    if 'low_gaze_validity' in issues:
        gv = issues['low_gaze_validity']
        if gv['median'] < 0.2:
            report_lines.append("- **Low gaze validity** may require filtering or weighting of low-quality trials")
    
    if 'high_missingness' in issues:
        hm = issues['high_missingness']
        if hm['avg_missing_rate']['median'] > 0.5:
            report_lines.append("- **High missingness** may require imputation or exclusion of highly missing features")
    
    if 'y_label_imbalance' in issues:
        y_dist = issues['y_label_imbalance']
        max_pct = max(y_dist['percentages'].values())
        if max_pct > 80:
            report_lines.append("- **Severe label imbalance** may require class weighting or resampling strategies")
    
    if 'strategy_cluster_imbalance' in issues:
        cluster_dist = issues['strategy_cluster_imbalance']
        max_pct = max(cluster_dist['percentages'].values())
        if max_pct > 80:
            report_lines.append("- **Severe cluster imbalance** may affect clustering quality and interpretation")
    
    report_lines.append("")
    
    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Saved EDA report to {output_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Run exploratory data analysis on trial-level features'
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
        help='Output directory for reports and figures (e.g., outputs)'
    )
    
    args = parser.parse_args()
    
    data_path = Path(args.data)
    out_dir = Path(args.out_dir)
    
    # Create output directories
    reports_dir = out_dir / 'reports'
    figures_dir = out_dir / 'figures'
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    df = load_data(data_path)
    
    # Compute statistics
    logger.info("Computing dataset overview...")
    overview = compute_dataset_overview(df)
    
    logger.info("Identifying data issues...")
    issues = identify_data_issues(df)
    
    # Generate visualizations
    logger.info("Generating visualizations...")
    plot_gaze_valid_ratio_distribution(df, figures_dir / 'gaze_valid_ratio_distribution.png')
    plot_missingness_distribution(df, figures_dir / 'missingness_distribution.png')
    plot_quality_scatter(df, figures_dir / 'quality_scatter_validity_vs_missingness.png')
    plot_feature_correlation_heatmap(df, figures_dir / 'feature_correlation_heatmap.png')
    plot_cluster_distribution(df, figures_dir / 'cluster_distribution.png')
    
    # Generate tables
    logger.info("Generating tables...")
    generate_tables(df, overview, issues, reports_dir / 'eda_tables.csv')
    
    # Generate report
    logger.info("Generating EDA report...")
    generate_report(overview, issues, reports_dir / 'eda_summary.md')
    
    # Print summary
    print("\n" + "="*80)
    print("EDA SUMMARY")
    print("="*80)
    print(f"\nTrials analyzed: {overview['n_trials']}")
    print(f"Participants: {overview['n_participants'] if overview['n_participants'] else 'N/A'}")
    print(f"\nReport: {reports_dir / 'eda_summary.md'}")
    print(f"Tables: {reports_dir / 'eda_tables.csv'}")
    print(f"Figures: {figures_dir}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

