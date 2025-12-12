#!/usr/bin/env python3
"""
Build trial-level features from raw gaze data.

This script extracts privacy-preserving trial-level features from stage1csv.csv.
It groups gaze samples by (Participant name, Recording name) to define trials,
drops all sensitive columns, and aggregates gaze/event features per trial.
"""

import argparse
import logging
from pathlib import Path
from typing import List, Set

import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Sensitive keywords - columns containing these will be dropped
# Note: 'passwordType' is NOT sensitive (it's the label: strong/weak)
# Only actual password content columns should be dropped
SENSITIVE_KEYWORDS = [
    'password',  # But NOT 'passwordType'
    'typed', 'input_string', 'text', 'keystroke_char',
    'char', 'string', 'input', 'entry', 'please enter'
]


def identify_sensitive_columns(df: pd.DataFrame) -> Set[str]:
    """Identify columns that should be dropped for privacy."""
    sensitive_cols = set()
    
    for col in df.columns:
        col_lower = col.lower()
        # Special case: passwordType is NOT sensitive (it's the label)
        if col_lower == 'passwordtype':
            continue
        # Check for exact match or substring match
        if any(keyword in col_lower for keyword in SENSITIVE_KEYWORDS):
            sensitive_cols.add(col)
    
    return sensitive_cols


def extract_trial_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract trial-level features from gaze data.
    
    Groups by (Participant name, Recording name) to define trials.
    Aggregates gaze/event features per trial.
    """
    # Identify grouping columns
    if 'Participant name' not in df.columns or 'Recording name' not in df.columns:
        raise ValueError("Required grouping columns 'Participant name' and 'Recording name' not found")
    
    # Create trial identifier
    df = df.copy()
    df['trial_id'] = (
        df['Participant name'].astype(str) + '_' + 
        df['Recording name'].astype(str)
    )
    
    # Create anonymized participant ID (integer mapping)
    participant_map = {p: idx for idx, p in enumerate(df['Participant name'].unique(), start=1)}
    df['participant_id'] = df['Participant name'].map(participant_map)
    
    # Group by trial
    trial_groups = df.groupby('trial_id')
    
    features_list = []
    
    for trial_id, group in trial_groups:
        features = {
            'trial_id': trial_id,
            'participant_id': group['participant_id'].iloc[0],
        }
        
        # Sample count
        features['sample_count'] = len(group)
        
        # Validity statistics
        if 'Validity left' in group.columns:
            valid_left = group['Validity left'].notna() & (group['Validity left'] != 'Invalid')
            features['gaze_valid_ratio_left'] = valid_left.mean() if len(group) > 0 else 0.0
        else:
            features['gaze_valid_ratio_left'] = 0.0
            
        if 'Validity right' in group.columns:
            valid_right = group['Validity right'].notna() & (group['Validity right'] != 'Invalid')
            features['gaze_valid_ratio_right'] = valid_right.mean() if len(group) > 0 else 0.0
        else:
            features['gaze_valid_ratio_right'] = 0.0
        
        # Overall validity (average of left and right, or best available)
        if 'Validity left' in group.columns or 'Validity right' in group.columns:
            features['gaze_valid_ratio'] = (features['gaze_valid_ratio_left'] + features['gaze_valid_ratio_right']) / 2.0
        else:
            features['gaze_valid_ratio'] = 0.0
        
        # Eye movement type counts
        if 'Eye movement type' in group.columns:
            eye_movement = group['Eye movement type'].astype(str).str.lower()
            
            # Fixation counts and statistics
            fixation_mask = eye_movement.str.contains('fixation', case=False, na=False)
            features['fixation_count'] = fixation_mask.sum()
            
            if fixation_mask.sum() > 0:
                fixation_durations = group.loc[fixation_mask, 'Gaze event duration']
                if 'Gaze event duration' in group.columns and fixation_durations.notna().any():
                    features['fixation_mean_duration'] = fixation_durations.mean()
                    features['fixation_median_duration'] = fixation_durations.median()
                    features['fixation_std_duration'] = fixation_durations.std()
                else:
                    features['fixation_mean_duration'] = 0.0
                    features['fixation_median_duration'] = 0.0
                    features['fixation_std_duration'] = 0.0
                
                # Fixation dispersion (std of fixation point coordinates)
                if 'Fixation point X' in group.columns and 'Fixation point Y' in group.columns:
                    fix_x = group.loc[fixation_mask, 'Fixation point X'].dropna()
                    fix_y = group.loc[fixation_mask, 'Fixation point Y'].dropna()
                    if len(fix_x) > 0 and len(fix_y) > 0:
                        # Compute dispersion as std of distances from centroid
                        centroid_x = fix_x.mean()
                        centroid_y = fix_y.mean()
                        distances = np.sqrt((fix_x - centroid_x)**2 + (fix_y - centroid_y)**2)
                        features['fixation_dispersion'] = distances.std() if len(distances) > 0 else 0.0
                    else:
                        features['fixation_dispersion'] = 0.0
                else:
                    features['fixation_dispersion'] = 0.0
            else:
                features['fixation_count'] = 0
                features['fixation_mean_duration'] = 0.0
                features['fixation_median_duration'] = 0.0
                features['fixation_std_duration'] = 0.0
                features['fixation_dispersion'] = 0.0
            
            # Saccade counts and statistics
            saccade_mask = eye_movement.str.contains('saccade', case=False, na=False)
            features['saccade_count'] = saccade_mask.sum()
            
            if saccade_mask.sum() > 0:
                saccade_durations = group.loc[saccade_mask, 'Gaze event duration']
                if 'Gaze event duration' in group.columns and saccade_durations.notna().any():
                    features['saccade_mean_duration'] = saccade_durations.mean()
                else:
                    features['saccade_mean_duration'] = 0.0
            else:
                features['saccade_count'] = 0
                features['saccade_mean_duration'] = 0.0
            
            # Blink counts
            blink_mask = eye_movement.str.contains('blink', case=False, na=False)
            features['blink_count'] = blink_mask.sum()
        else:
            features['fixation_count'] = 0
            features['fixation_mean_duration'] = 0.0
            features['fixation_median_duration'] = 0.0
            features['fixation_std_duration'] = 0.0
            features['fixation_dispersion'] = 0.0
            features['saccade_count'] = 0
            features['saccade_mean_duration'] = 0.0
            features['blink_count'] = 0
        
        # Gaze dispersion (std of gaze point coordinates)
        if 'Gaze point X' in group.columns and 'Gaze point Y' in group.columns:
            gaze_x = group['Gaze point X'].dropna()
            gaze_y = group['Gaze point Y'].dropna()
            if len(gaze_x) > 0 and len(gaze_y) > 0:
                # Compute dispersion as std of distances from centroid
                centroid_x = gaze_x.mean()
                centroid_y = gaze_y.mean()
                distances = np.sqrt((gaze_x - centroid_x)**2 + (gaze_y - centroid_y)**2)
                features['gaze_dispersion'] = distances.std() if len(distances) > 0 else 0.0
            else:
                features['gaze_dispersion'] = 0.0
        else:
            features['gaze_dispersion'] = 0.0
        
        # Pupil statistics
        pupil_cols = [col for col in group.columns if 'Pupil diameter' in col]
        if pupil_cols:
            all_pupil_values = []
            for col in pupil_cols:
                all_pupil_values.extend(group[col].dropna().tolist())
            
            if len(all_pupil_values) > 0:
                features['pupil_mean'] = np.mean(all_pupil_values)
                features['pupil_var'] = np.var(all_pupil_values)
            else:
                features['pupil_mean'] = 0.0
                features['pupil_var'] = 0.0
        else:
            features['pupil_mean'] = 0.0
            features['pupil_var'] = 0.0
        
        # Missingness statistics for key signals
        if 'Gaze point X' in group.columns:
            features['gaze_x_missing_rate'] = group['Gaze point X'].isna().mean()
        else:
            features['gaze_x_missing_rate'] = 1.0
        
        if 'Gaze point Y' in group.columns:
            features['gaze_y_missing_rate'] = group['Gaze point Y'].isna().mean()
        else:
            features['gaze_y_missing_rate'] = 1.0
        
        if 'Gaze event duration' in group.columns:
            features['event_duration_missing_rate'] = group['Gaze event duration'].isna().mean()
        else:
            features['event_duration_missing_rate'] = 1.0
        
        # Label: use passwordType if available
        if 'passwordType' in group.columns:
            # Take the first non-null value (should be consistent within a trial)
            password_type = group['passwordType'].dropna()
            if len(password_type) > 0:
                # Map to binary: strong=1, weak=0, others=median split
                ptype_str = str(password_type.iloc[0]).lower()
                if 'strong' in ptype_str:
                    features['y_label'] = 1
                elif 'weak' in ptype_str:
                    features['y_label'] = 0
                else:
                    # For other values, use 0.5 as placeholder (will need to handle)
                    features['y_label'] = 0.5
            else:
                features['y_label'] = 0.5
        else:
            features['y_label'] = 0.5
        
        features_list.append(features)
    
    # Convert to DataFrame
    features_df = pd.DataFrame(features_list)
    
    # Fill any remaining NaNs with 0 (for numeric features)
    numeric_cols = features_df.select_dtypes(include=[np.number]).columns
    features_df[numeric_cols] = features_df[numeric_cols].fillna(0.0)
    
    return features_df


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Extract trial-level features from raw gaze data'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input CSV file path (e.g., data/raw/stage1csv.csv)'
    )
    parser.add_argument(
        '--out',
        type=str,
        required=True,
        help='Output CSV file path (e.g., data/processed/trials_features.csv)'
    )
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.out)
    
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    logger.info(f"Loading data from {input_path}")
    df = pd.read_csv(input_path, low_memory=False)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Identify and drop sensitive columns
    sensitive_cols = identify_sensitive_columns(df)
    logger.info(f"Identified {len(sensitive_cols)} sensitive columns to drop: {sorted(sensitive_cols)}")
    
    df_safe = df.drop(columns=sensitive_cols)
    logger.info(f"After dropping sensitive columns: {len(df_safe.columns)} columns remaining")
    
    # Extract trial-level features
    logger.info("Extracting trial-level features...")
    features_df = extract_trial_features(df_safe)
    logger.info(f"Extracted features for {len(features_df)} trials")
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    features_df.to_csv(output_path, index=False)
    logger.info(f"Saved features to {output_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("FEATURE EXTRACTION SUMMARY")
    print("="*80)
    print(f"\nTrials: {len(features_df)}")
    print(f"Participants: {features_df['participant_id'].nunique()}")
    print(f"Features: {len(features_df.columns) - 3}")  # Exclude trial_id, participant_id, y_label
    print(f"\nFeature columns: {', '.join([c for c in features_df.columns if c not in ['trial_id', 'participant_id', 'y_label']])}")
    print(f"\nLabel distribution:")
    print(features_df['y_label'].value_counts().sort_index())
    print("\n" + "="*80)


if __name__ == '__main__':
    main()

