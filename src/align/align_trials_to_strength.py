#!/usr/bin/env python3
"""
Align trial-level features with strength ratings from form responses.

This script matches trials to strength labels by participant_id, using
timestamp matching when available, or sequential matching otherwise.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def extract_participant_from_trial_id(trial_id: str) -> int:
    """Extract participant ID from trial_id format: 'participant_id_Recording_name'."""
    parts = trial_id.split('_')
    if len(parts) >= 1:
        try:
            return int(parts[0])
        except ValueError:
            logger.warning(f"Could not parse participant_id from trial_id: {trial_id}")
            return None
    return None


def compute_strength_label(ratings_row: pd.Series) -> float:
    """Compute a single strength label from multiple rating columns."""
    rating_cols = [c for c in ratings_row.index if 'rate' in c.lower() and 'strength' in c.lower()]
    
    if not rating_cols:
        return None
    
    # Extract numeric ratings
    ratings = []
    for col in rating_cols:
        val = ratings_row[col]
        if pd.notna(val):
            try:
                ratings.append(float(val))
            except (ValueError, TypeError):
                pass
    
    if not ratings:
        return None
    
    # Use mean of all ratings as the strength label
    return np.mean(ratings)


def align_trials_to_labels(
    trials_df: pd.DataFrame,
    labels_df: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict]:
    """Align trials with strength labels."""
    # Ensure participant_id is available
    if 'participant_id' not in trials_df.columns:
        logger.info("Extracting participant_id from trial_id")
        trials_df = trials_df.copy()
        trials_df['participant_id'] = trials_df['trial_id'].apply(extract_participant_from_trial_id)
    
    # Compute strength label for each label row
    logger.info("Computing strength labels from rating columns")
    labels_df = labels_df.copy()
    labels_df['strength_rating'] = labels_df.apply(compute_strength_label, axis=1)
    
    # Group labels by participant_id
    labels_by_participant = labels_df.groupby('participant_id')
    
    # Match trials to labels
    matched_trials = []
    match_stats = {
        'total_trials': len(trials_df),
        'matched_trials': 0,
        'unmatched_trials': 0,
        'unmatched_participants': set(),
        'duplicate_matches': 0,
        'match_method': {},
    }
    
    for trial_idx, trial_row in trials_df.iterrows():
        participant_id = trial_row['participant_id']
        
        if pd.isna(participant_id):
            match_stats['unmatched_trials'] += 1
            continue
        
        # Get labels for this participant
        participant_labels = labels_df[labels_df['participant_id'] == participant_id]
        
        if len(participant_labels) == 0:
            match_stats['unmatched_trials'] += 1
            match_stats['unmatched_participants'].add(int(participant_id))
            continue
        
        # Try timestamp matching if available
        matched_label = None
        match_method = None
        
        if 'timestamp' in participant_labels.columns and 'Recording start time' in trial_row.index:
            # Try to match by timestamp (nearest)
            trial_time = trial_row.get('Recording start time')
            if pd.notna(trial_time):
                try:
                    trial_timestamp = pd.to_datetime(trial_time, errors='coerce')
                    if pd.notna(trial_timestamp):
                        participant_labels_with_time = participant_labels[
                            participant_labels['timestamp'].notna()
                        ].copy()
                        
                        if len(participant_labels_with_time) > 0:
                            time_diffs = (participant_labels_with_time['timestamp'] - trial_timestamp).abs()
                            nearest_idx = time_diffs.idxmin()
                            matched_label = participant_labels_with_time.loc[nearest_idx]
                            match_method = 'timestamp'
                except Exception as e:
                    logger.debug(f"Timestamp matching failed: {e}")
        
        # Fall back to sequential matching
        if matched_label is None:
            # Use first available label for this participant
            # Assumption: trials are ordered and labels are ordered, so first trial matches first label
            matched_label = participant_labels.iloc[0]
            match_method = 'sequential'
        
        # Create matched trial row
        matched_trial = trial_row.copy()
        matched_trial['strength_rating'] = matched_label['strength_rating']
        matched_trial['block'] = matched_label.get('block', None)
        matched_trial['match_method'] = match_method
        
        matched_trials.append(matched_trial)
        match_stats['matched_trials'] += 1
        match_stats['match_method'][match_method] = match_stats['match_method'].get(match_method, 0) + 1
        
        # Check for duplicates (same participant, multiple labels)
        if len(participant_labels) > 1:
            match_stats['duplicate_matches'] += 1
    
    # Create output DataFrame
    output_df = pd.DataFrame(matched_trials)
    
    # Compute coverage
    match_stats['coverage_pct'] = (match_stats['matched_trials'] / match_stats['total_trials'] * 100) if match_stats['total_trials'] > 0 else 0.0
    
    return output_df, match_stats


def generate_alignment_report(match_stats: Dict, output_path: Path) -> None:
    """Generate markdown report on label alignment."""
    report_lines = [
        "# Label Alignment Report",
        "",
        "## Summary",
        "",
        f"- **Total trials:** {match_stats['total_trials']}",
        f"- **Matched trials:** {match_stats['matched_trials']}",
        f"- **Unmatched trials:** {match_stats['unmatched_trials']}",
        f"- **Coverage:** {match_stats['coverage_pct']:.1f}%",
        "",
        "## Match Method Distribution",
        "",
        "| Method | Count |",
        "|--------|-------|",
    ]
    
    for method, count in match_stats['match_method'].items():
        report_lines.append(f"| {method} | {count} |")
    
    report_lines.extend([
        "",
        "## Unmatched Participants",
        "",
    ])
    
    if match_stats['unmatched_participants']:
        unmatched_list = sorted(list(match_stats['unmatched_participants']))
        report_lines.append(f"Participants without labels: {', '.join(map(str, unmatched_list))}")
    else:
        report_lines.append("All participants have labels.")
    
    report_lines.extend([
        "",
        "## Duplicate Matches",
        "",
        f"Trials with multiple available labels per participant: {match_stats['duplicate_matches']}",
        "",
        "**Note:** When multiple labels exist for a participant, the first label (or nearest timestamp) was used.",
        "",
        "## Matching Assumptions",
        "",
        "- **Sequential matching:** When timestamp matching is not available, trials are matched to labels sequentially (first trial → first label).",
        "- **Participant ID matching:** Matching is based on participant_id extracted from trial_id.",
        "- **Strength rating:** Multiple rating columns are averaged to create a single strength_rating value.",
    ])
    
    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Alignment report written to {output_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Align trial-level features with strength ratings'
    )
    parser.add_argument(
        '--trials',
        type=str,
        required=True,
        help='Input trials features CSV file'
    )
    parser.add_argument(
        '--labels',
        type=str,
        required=True,
        help='Input strength labels CSV file'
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
        default='outputs/reports/label_alignment.md',
        help='Output alignment report path'
    )
    
    args = parser.parse_args()
    
    trials_path = Path(args.trials)
    labels_path = Path(args.labels)
    output_path = Path(args.out)
    report_path = Path(args.report)
    
    if not trials_path.exists():
        raise FileNotFoundError(f"Trials file not found: {trials_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    
    logger.info(f"Loading trials from {trials_path}")
    trials_df = pd.read_csv(trials_path)
    logger.info(f"Loaded {len(trials_df)} trials")
    
    logger.info(f"Loading labels from {labels_path}")
    labels_df = pd.read_csv(labels_path)
    logger.info(f"Loaded {len(labels_df)} label rows")
    
    # Align trials to labels
    logger.info("Aligning trials to labels...")
    aligned_df, match_stats = align_trials_to_labels(trials_df, labels_df)
    
    # Save aligned dataset
    output_path.parent.mkdir(parents=True, exist_ok=True)
    aligned_df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(aligned_df)} aligned trials to {output_path}")
    
    # Generate alignment report
    generate_alignment_report(match_stats, report_path)
    
    # Print summary
    print("\n" + "="*80)
    print("LABEL ALIGNMENT SUMMARY")
    print("="*80)
    print(f"\nTotal trials: {match_stats['total_trials']}")
    print(f"Matched trials: {match_stats['matched_trials']}")
    print(f"Coverage: {match_stats['coverage_pct']:.1f}%")
    print(f"\nMatch methods:")
    for method, count in match_stats['match_method'].items():
        print(f"  - {method}: {count}")
    if match_stats['unmatched_participants']:
        print(f"\nUnmatched participants: {sorted(list(match_stats['unmatched_participants']))}")
    print("\n" + "="*80)


if __name__ == '__main__':
    main()

