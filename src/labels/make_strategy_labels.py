#!/usr/bin/env python3
"""
Create binary password strategy labels from strength ratings.

This script derives a binary strategy label per trial based on per-participant
median strength ratings. Labels are "high_effort" or "low_effort".
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Sensitive keywords - columns containing these will be dropped
SENSITIVE_KEYWORDS = [
    'password', 'typed', 'enter', 'input', 'text'
]


def identify_sensitive_columns(df: pd.DataFrame) -> Set[str]:
    """Identify columns that should be dropped for privacy."""
    sensitive_cols = set()
    
    for col in df.columns:
        col_lower = col.lower()
        # Check for sensitive keywords (but allow strength_rating which is safe)
        if col_lower == 'strength_rating':
            continue
        if any(keyword in col_lower for keyword in SENSITIVE_KEYWORDS):
            sensitive_cols.add(col)
    
    return sensitive_cols


def validate_required_columns(df: pd.DataFrame) -> List[str]:
    """Validate that required columns exist."""
    required = ['trial_id', 'participant_id', 'strength_rating']
    missing = [col for col in required if col not in df.columns]
    
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    return []


def compute_strategy_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute binary strategy labels based on per-participant median strength_rating.
    
    For each participant:
    - Compute median strength_rating across their trials
    - Label as "high_effort" if strength_rating >= participant_median
    - Label as "low_effort" otherwise
    """
    df = df.copy()
    
    # Validate required columns
    validate_required_columns(df)
    
    # Compute per-participant median
    participant_medians = df.groupby('participant_id')['strength_rating'].median()
    
    logger.info(f"Computed medians for {len(participant_medians)} participants")
    
    # Create strategy labels
    strategy_labels = []
    y_strategy_values = []
    
    for idx, row in df.iterrows():
        participant_id = row['participant_id']
        strength_rating = row['strength_rating']
        participant_median = participant_medians[participant_id]
        
        if pd.isna(strength_rating) or pd.isna(participant_median):
            strategy_labels.append('unknown')
            y_strategy_values.append(-1)
        elif strength_rating >= participant_median:
            strategy_labels.append('high_effort')
            y_strategy_values.append(1)
        else:
            strategy_labels.append('low_effort')
            y_strategy_values.append(0)
    
    df['strategy_label'] = strategy_labels
    df['y_strategy'] = y_strategy_values
    
    return df


def generate_report(df: pd.DataFrame, output_path: Path) -> None:
    """Generate markdown report on strategy labeling."""
    report_lines = [
        "# Strategy Labeling Report",
        "",
        "## Summary",
        "",
        f"- **Total trials:** {len(df)}",
        f"- **Number of participants:** {df['participant_id'].nunique()}",
        "",
        "## Label Distribution",
        "",
    ]
    
    # Overall label distribution
    label_counts = df['strategy_label'].value_counts()
    report_lines.append("### Overall Distribution")
    report_lines.append("")
    report_lines.append("| Strategy Label | Count | Percentage |")
    report_lines.append("|----------------|-------|------------|")
    
    for label in ['high_effort', 'low_effort']:
        count = label_counts.get(label, 0)
        pct = (count / len(df) * 100) if len(df) > 0 else 0
        report_lines.append(f"| {label} | {count} | {pct:.1f}% |")
    
    if 'unknown' in label_counts:
        count = label_counts['unknown']
        pct = (count / len(df) * 100) if len(df) > 0 else 0
        report_lines.append(f"| unknown | {count} | {pct:.1f}% |")
    
    # Trials per participant
    trials_per_participant = df.groupby('participant_id').size()
    report_lines.extend([
        "",
        "## Trials Per Participant",
        "",
        f"- **Min:** {trials_per_participant.min()}",
        f"- **Median:** {trials_per_participant.median():.1f}",
        f"- **Max:** {trials_per_participant.max()}",
        "",
    ])
    
    # Per-participant label distribution
    report_lines.extend([
        "## Per-Participant Label Distribution",
        "",
        "| Participant ID | Total Trials | High Effort | Low Effort | Median Strength Rating |",
        "|----------------|--------------|-------------|------------|----------------------|",
    ])
    
    participant_stats = []
    for participant_id in sorted(df['participant_id'].unique()):
        participant_df = df[df['participant_id'] == participant_id]
        total = len(participant_df)
        high_effort = (participant_df['strategy_label'] == 'high_effort').sum()
        low_effort = (participant_df['strategy_label'] == 'low_effort').sum()
        median_strength = participant_df['strength_rating'].median()
        
        participant_stats.append({
            'participant_id': participant_id,
            'total': total,
            'high_effort': high_effort,
            'low_effort': low_effort,
            'median_strength': median_strength,
        })
        
        report_lines.append(
            f"| {participant_id} | {total} | {high_effort} | {low_effort} | {median_strength:.2f} |"
        )
    
    # Participants with <2 trials
    low_trial_participants = [p for p in participant_stats if p['total'] < 2]
    
    report_lines.extend([
        "",
        "## Label Reliability Note",
        "",
    ])
    
    if low_trial_participants:
        report_lines.append(f"**Participants with <2 trials:** {len(low_trial_participants)}")
        report_lines.append("")
        report_lines.append("These participants cannot have reliable strategy labels because:")
        report_lines.append("- Strategy labels are computed relative to each participant's median")
        report_lines.append("- With <2 trials, the median is based on a single data point")
        report_lines.append("")
        report_lines.append("Participant IDs:")
        for p in low_trial_participants:
            report_lines.append(f"- Participant {p['participant_id']}: {p['total']} trial(s)")
    else:
        report_lines.append("**All participants have ≥2 trials** - strategy labels are reliable.")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Justification: Participant-Median Strategy",
        "",
        "Strategy labels are computed relative to each participant's median strength rating because:",
        "",
        "1. **Individual differences:** Different participants may have different baseline",
        "   password creation strategies. A 'strong' password for one participant might be",
        "   'weak' for another.",
        "",
        "2. **Relative effort:** The strategy label captures whether a participant put",
        "   relatively more or less effort into a particular password compared to their",
        "   own typical behavior.",
        "",
        "3. **Within-subject comparison:** This approach enables within-subject analysis",
        "   of gaze patterns associated with high vs low effort password creation.",
        "",
        "4. **Robust to rating scale:** Using participant-specific medians makes the",
        "   labels robust to differences in how participants interpret the strength",
        "   rating scale.",
        "",
        "**Label definition:**",
        "- `high_effort`: strength_rating >= participant's median strength_rating",
        "- `low_effort`: strength_rating < participant's median strength_rating",
        "",
        "**Numeric encoding:**",
        "- `y_strategy = 1`: high_effort",
        "- `y_strategy = 0`: low_effort",
        "- `y_strategy = -1`: unknown (missing data)",
    ])
    
    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Report written to {output_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Create binary strategy labels from strength ratings'
    )
    parser.add_argument(
        '--infile',
        type=str,
        required=True,
        help='Input CSV file path (e.g., data/processed/trials_strength_labeled.csv)'
    )
    parser.add_argument(
        '--outfile',
        type=str,
        required=True,
        help='Output CSV file path (e.g., data/processed/trials_strategy_labeled.csv)'
    )
    parser.add_argument(
        '--report',
        type=str,
        required=True,
        help='Output report markdown file path'
    )
    
    args = parser.parse_args()
    
    infile_path = Path(args.infile)
    outfile_path = Path(args.outfile)
    report_path = Path(args.report)
    
    if not infile_path.exists():
        raise FileNotFoundError(f"Input file not found: {infile_path}")
    
    logger.info(f"Loading data from {infile_path}")
    df = pd.read_csv(infile_path)
    logger.info(f"Loaded {len(df)} trials")
    
    # Validate required columns
    validate_required_columns(df)
    logger.info("Required columns validated")
    
    # Identify and drop sensitive columns
    sensitive_cols = identify_sensitive_columns(df)
    if sensitive_cols:
        logger.warning(f"Dropping {len(sensitive_cols)} sensitive columns: {sorted(sensitive_cols)}")
        df = df.drop(columns=sensitive_cols)
    else:
        logger.info("No sensitive columns detected")
    
    # Compute strategy labels
    logger.info("Computing strategy labels...")
    df_labeled = compute_strategy_labels(df)
    logger.info(f"Computed labels for {len(df_labeled)} trials")
    
    # Ensure output directory exists
    outfile_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save labeled dataset
    df_labeled.to_csv(outfile_path, index=False)
    logger.info(f"Saved labeled dataset to {outfile_path}")
    
    # Generate report
    logger.info("Generating report...")
    generate_report(df_labeled, report_path)
    
    # Print summary
    print("\n" + "="*80)
    print("STRATEGY LABELING SUMMARY")
    print("="*80)
    print(f"\nTotal trials: {len(df_labeled)}")
    print(f"Participants: {df_labeled['participant_id'].nunique()}")
    print(f"\nLabel distribution:")
    label_counts = df_labeled['strategy_label'].value_counts()
    for label in ['high_effort', 'low_effort']:
        count = label_counts.get(label, 0)
        pct = (count / len(df_labeled) * 100) if len(df_labeled) > 0 else 0
        print(f"  {label}: {count} ({pct:.1f}%)")
    
    trials_per_participant = df_labeled.groupby('participant_id').size()
    print(f"\nTrials per participant:")
    print(f"  Min: {trials_per_participant.min()}")
    print(f"  Median: {trials_per_participant.median():.1f}")
    print(f"  Max: {trials_per_participant.max()}")
    
    print(f"\nOutput columns: {', '.join(df_labeled.columns.tolist())}")
    print(f"\nReport written to: {report_path}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

