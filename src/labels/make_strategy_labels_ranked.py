#!/usr/bin/env python3
"""
Create binary password strategy labels using within-participant ranking.

This script derives strategy labels by ranking trials within each participant.
For participants with exactly 2 trials:
- Higher strength_rating → "high_effort" (y_strategy=1)
- Lower strength_rating → "low_effort" (y_strategy=0)
- Equal strength_rating → "tie" (y_strategy=-1, excluded)
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Set, Tuple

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


def validate_trials_per_participant(df: pd.DataFrame) -> bool:
    """Validate that each participant has exactly 2 trials."""
    trials_per_participant = df.groupby('participant_id').size()
    
    if not (trials_per_participant == 2).all():
        participants_with_wrong_count = trials_per_participant[trials_per_participant != 2]
        raise ValueError(
            f"Expected exactly 2 trials per participant, but found:\n{participants_with_wrong_count}"
        )
    
    return True


def compute_ranked_strategy_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Compute binary strategy labels using within-participant ranking.
    
    Returns:
        - Labeled dataframe (with ties excluded)
        - Statistics dictionary
    """
    df = df.copy()
    
    # Validate required columns
    validate_required_columns(df)
    
    # Validate that each participant has exactly 2 trials
    validate_trials_per_participant(df)
    logger.info("Validated: each participant has exactly 2 trials")
    
    # Compute labels for each participant
    strategy_labels = []
    y_strategy_values = []
    tie_indices = []
    
    for participant_id in sorted(df['participant_id'].unique()):
        participant_df = df[df['participant_id'] == participant_id].copy()
        
        if len(participant_df) != 2:
            raise ValueError(f"Participant {participant_id} has {len(participant_df)} trials, expected 2")
        
        # Sort by strength_rating
        participant_df = participant_df.sort_values('strength_rating', ascending=False)
        
        rating_1 = participant_df.iloc[0]['strength_rating']
        rating_2 = participant_df.iloc[1]['strength_rating']
        
        idx_1 = participant_df.index[0]
        idx_2 = participant_df.index[1]
        
        if pd.isna(rating_1) or pd.isna(rating_2):
            # Missing data - mark as tie
            strategy_labels.append(('tie', idx_1))
            strategy_labels.append(('tie', idx_2))
            y_strategy_values.append((-1, idx_1))
            y_strategy_values.append((-1, idx_2))
            tie_indices.extend([idx_1, idx_2])
        elif abs(rating_1 - rating_2) < 1e-10:  # Equal ratings (with floating point tolerance)
            # Tie - mark both as tie
            strategy_labels.append(('tie', idx_1))
            strategy_labels.append(('tie', idx_2))
            y_strategy_values.append((-1, idx_1))
            y_strategy_values.append((-1, idx_2))
            tie_indices.extend([idx_1, idx_2])
        else:
            # Higher rating → high_effort
            strategy_labels.append(('high_effort', idx_1))
            y_strategy_values.append((1, idx_1))
            
            # Lower rating → low_effort
            strategy_labels.append(('low_effort', idx_2))
            y_strategy_values.append((0, idx_2))
    
    # Assign labels to dataframe
    label_dict = {idx: label for label, idx in strategy_labels}
    y_dict = {idx: y_val for y_val, idx in y_strategy_values}
    
    df['strategy_label'] = df.index.map(label_dict)
    df['y_strategy'] = df.index.map(y_dict)
    
    # Exclude ties
    df_without_ties = df[df['strategy_label'] != 'tie'].copy()
    
    stats = {
        'total_trials': len(df),
        'trials_with_ties': len(tie_indices),
        'trials_excluded': len(tie_indices),
        'trials_included': len(df_without_ties),
        'n_participants': df['participant_id'].nunique(),
        'n_participants_with_ties': len(set(df.loc[tie_indices, 'participant_id'])) if tie_indices else 0,
    }
    
    logger.info(f"Excluded {stats['trials_excluded']} trials due to ties")
    logger.info(f"Included {stats['trials_included']} trials")
    
    return df_without_ties, stats


def generate_report(df: pd.DataFrame, stats: Dict, output_path: Path) -> None:
    """Generate markdown report on strategy labeling."""
    report_lines = [
        "# Strategy Labeling Report (Ranking-Based)",
        "",
        "## Summary",
        "",
        f"- **Total trials (input):** {stats['total_trials']}",
        f"- **Trials excluded (ties):** {stats['trials_excluded']}",
        f"- **Trials included (output):** {stats['trials_included']}",
        f"- **Number of participants:** {stats['n_participants']}",
        f"- **Participants with ties:** {stats['n_participants_with_ties']}",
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
    
    # Per-participant label distribution
    report_lines.extend([
        "",
        "## Per-Participant Label Distribution",
        "",
        "| Participant ID | High Effort | Low Effort | Status |",
        "|----------------|-------------|------------|--------|",
    ])
    
    participant_stats = []
    for participant_id in sorted(df['participant_id'].unique()):
        participant_df = df[df['participant_id'] == participant_id]
        high_effort = (participant_df['strategy_label'] == 'high_effort').sum()
        low_effort = (participant_df['strategy_label'] == 'low_effort').sum()
        
        if high_effort == 1 and low_effort == 1:
            status = "✓ Balanced"
        else:
            status = f"⚠ {high_effort}H/{low_effort}L"
        
        participant_stats.append({
            'participant_id': participant_id,
            'high_effort': high_effort,
            'low_effort': low_effort,
            'status': status,
        })
        
        report_lines.append(
            f"| {participant_id} | {high_effort} | {low_effort} | {status} |"
        )
    
    # Verify balance
    balanced_participants = sum(1 for p in participant_stats if p['high_effort'] == 1 and p['low_effort'] == 1)
    
    report_lines.extend([
        "",
        "## Label Balance Verification",
        "",
        f"- **Participants with balanced labels (1 high + 1 low):** {balanced_participants} / {len(participant_stats)}",
        "",
    ])
    
    if len(participant_stats) == 0:
        report_lines.append("⚠ **No participants included in output (all had ties).**")
        report_lines.append("")
        report_lines.append("**Explanation:** All participants have identical strength_rating values for their two trials.")
        report_lines.append("This likely occurs because:")
        report_lines.append("- Sequential label matching assigned the same form response to both trials")
        report_lines.append("- Or the strength_rating computation (mean of ratings) resulted in identical values")
        report_lines.append("")
        report_lines.append("**Implication:** Ranking-based strategy labels cannot be created from this data.")
        report_lines.append("Consider using alternative labeling approaches (e.g., absolute thresholds) or")
        report_lines.append("improving the label alignment process to distinguish between trials.")
    elif balanced_participants == len(participant_stats):
        report_lines.append("✓ **All participants contribute exactly one high_effort and one low_effort trial.**")
    else:
        report_lines.append("⚠ **Some participants have unbalanced labels (likely due to ties being excluded).**")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Justification: Ranking-Based Strategy",
        "",
        "Strategy labels are computed using within-participant ranking because:",
        "",
        "1. **Handles 2-trial case:** When each participant has exactly 2 trials,",
        "   median-based labeling degenerates (both trials ≥ median). Ranking provides",
        "   a clear distinction.",
        "",
        "2. **Relative effort:** The strategy label captures whether a participant put",
        "   relatively more or less effort into a particular password compared to their",
        "   other trial.",
        "",
        "3. **Within-subject comparison:** This approach enables within-subject analysis",
        "   of gaze patterns associated with high vs low effort password creation.",
        "",
        "4. **Balanced labels:** Each participant contributes exactly one high_effort",
        "   and one low_effort trial (except when ratings are equal, which are excluded).",
        "",
        "**Label definition:**",
        "- For each participant with 2 trials:",
        "  - Sort trials by strength_rating (descending)",
        "  - Higher rating → `high_effort` (y_strategy=1)",
        "  - Lower rating → `low_effort` (y_strategy=0)",
        "  - Equal ratings → `tie` (y_strategy=-1, excluded from output)",
        "",
        "**Numeric encoding:**",
        "- `y_strategy = 1`: high_effort",
        "- `y_strategy = 0`: low_effort",
        "- `y_strategy = -1`: tie (excluded from output)",
    ])
    
    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Report written to {output_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Create binary strategy labels using within-participant ranking'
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
    
    # Compute ranked strategy labels
    logger.info("Computing ranked strategy labels...")
    df_labeled, stats = compute_ranked_strategy_labels(df)
    logger.info(f"Computed labels for {len(df_labeled)} trials (excluded {stats['trials_excluded']} ties)")
    
    # Ensure output directory exists
    outfile_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save labeled dataset
    df_labeled.to_csv(outfile_path, index=False)
    logger.info(f"Saved labeled dataset to {outfile_path}")
    
    # Generate report
    logger.info("Generating report...")
    generate_report(df_labeled, stats, report_path)
    
    # Print summary
    print("\n" + "="*80)
    print("RANKING-BASED STRATEGY LABELING SUMMARY")
    print("="*80)
    print(f"\nTotal trials (input): {stats['total_trials']}")
    print(f"Trials excluded (ties): {stats['trials_excluded']}")
    print(f"Trials included (output): {stats['trials_included']}")
    print(f"Participants: {stats['n_participants']}")
    print(f"\nLabel distribution:")
    label_counts = df_labeled['strategy_label'].value_counts()
    for label in ['high_effort', 'low_effort']:
        count = label_counts.get(label, 0)
        pct = (count / len(df_labeled) * 100) if len(df_labeled) > 0 else 0
        print(f"  {label}: {count} ({pct:.1f}%)")
    
    # Verify balance
    balanced = sum(1 for p_id in df_labeled['participant_id'].unique() 
                   if (df_labeled[df_labeled['participant_id'] == p_id]['strategy_label'] == 'high_effort').sum() == 1
                   and (df_labeled[df_labeled['participant_id'] == p_id]['strategy_label'] == 'low_effort').sum() == 1)
    print(f"\nParticipants with balanced labels (1 high + 1 low): {balanced} / {stats['n_participants']}")
    
    print(f"\nOutput columns: {', '.join(df_labeled.columns.tolist())}")
    print(f"\nReport written to: {report_path}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

