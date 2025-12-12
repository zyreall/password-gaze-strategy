#!/usr/bin/env python3
"""
Inspect dataset granularity to determine unit of analysis.

This script analyzes stage1csv.csv and Raw Data P*.xlsx files to understand:
- What one row represents (per-sample, per-event, per-recording)
- What constitutes a "trial"
- Recommended grouping keys
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict

import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def sample_csv_for_schema(csv_path: Path, n_rows: int = 10000) -> pd.DataFrame:
    """Sample CSV file to get schema without loading entire file."""
    logger.info(f"Sampling {n_rows} rows from {csv_path} for schema inspection")
    try:
        # Read first chunk
        df_sample = pd.read_csv(csv_path, nrows=n_rows, low_memory=False)
        return df_sample
    except Exception as e:
        logger.error(f"Error sampling CSV: {e}")
        return pd.DataFrame()


def analyze_grouping_keys(df: pd.DataFrame, key_combinations: List[List[str]]) -> Dict:
    """Analyze grouping key combinations and their distributions."""
    results = {}
    
    for key_combo in key_combinations:
        # Check if all keys exist
        missing_keys = [k for k in key_combo if k not in df.columns]
        if missing_keys:
            results[str(key_combo)] = {
                'status': 'missing_keys',
                'missing': missing_keys
            }
            continue
        
        # Create grouping key
        if len(key_combo) == 1:
            groups = df[key_combo[0]]
        else:
            groups = df[key_combo].apply(lambda x: '_'.join(x.astype(str)), axis=1)
        
        # Compute statistics
        group_sizes = groups.value_counts()
        
        results[str(key_combo)] = {
            'status': 'success',
            'n_groups': len(group_sizes),
            'min_size': int(group_sizes.min()) if len(group_sizes) > 0 else 0,
            'median_size': float(group_sizes.median()) if len(group_sizes) > 0 else 0,
            'max_size': int(group_sizes.max()) if len(group_sizes) > 0 else 0,
            'mean_size': float(group_sizes.mean()) if len(group_sizes) > 0 else 0,
        }
    
    return results


def detect_time_columns(df: pd.DataFrame) -> List[str]:
    """Detect time/timestamp columns."""
    time_cols = []
    
    for col in df.columns:
        col_lower = col.lower()
        if any(kw in col_lower for kw in ['time', 'timestamp', 'date']):
            time_cols.append(col)
    
    return time_cols


def analyze_time_monotonicity(df: pd.DataFrame, time_col: str, group_cols: List[str]) -> Dict:
    """Analyze time column monotonicity within groups."""
    if time_col not in df.columns:
        return {'status': 'column_not_found'}
    
    if not group_cols or any(col not in df.columns for col in group_cols):
        return {'status': 'group_cols_invalid'}
    
    # Convert time column to numeric if possible
    time_series = pd.to_numeric(df[time_col], errors='coerce')
    
    if time_series.isna().all():
        return {'status': 'non_numeric'}
    
    # Group and check monotonicity
    if len(group_cols) == 1:
        groups = df[group_cols[0]]
    else:
        groups = df[group_cols].apply(lambda x: '_'.join(x.astype(str)), axis=1)
    
    monotonic_stats = []
    for group_val in groups.unique():
        group_mask = groups == group_val
        group_times = time_series[group_mask].dropna()
        
        if len(group_times) < 2:
            continue
        
        is_monotonic = (group_times.diff().dropna() >= 0).all() or (group_times.diff().dropna() <= 0).all()
        monotonic_stats.append({
            'group': group_val,
            'is_monotonic': is_monotonic,
            'min': float(group_times.min()),
            'max': float(group_times.max()),
            'n_samples': len(group_times)
        })
    
    monotonic_pct = sum(s['is_monotonic'] for s in monotonic_stats) / len(monotonic_stats) * 100 if monotonic_stats else 0
    
    return {
        'status': 'success',
        'n_groups_analyzed': len(monotonic_stats),
        'monotonic_pct': monotonic_pct,
        'min_time': float(time_series.min()),
        'max_time': float(time_series.max()),
        'sample_stats': monotonic_stats[:5]  # First 5 groups
    }


def inspect_stage1csv(csv_path: Path) -> Dict:
    """Inspect stage1csv.csv structure."""
    logger.info(f"Inspecting {csv_path}")
    
    # Sample the CSV
    df_sample = sample_csv_for_schema(csv_path, n_rows=50000)
    
    if df_sample.empty:
        return {'status': 'error', 'message': 'Could not read CSV'}
    
    logger.info(f"Sampled {len(df_sample)} rows, {len(df_sample.columns)} columns")
    
    # Identify candidate identifier columns
    candidate_keys = []
    for col in df_sample.columns:
        col_lower = col.lower()
        if any(kw in col_lower for kw in ['participant', 'recording', 'event', 'trial', 'session', 'block']):
            candidate_keys.append(col)
    
    logger.info(f"Found candidate identifier columns: {candidate_keys}")
    
    # Define key combinations to test
    key_combinations = []
    
    # Single keys
    if 'Participant name' in df_sample.columns:
        key_combinations.append(['Participant name'])
    
    # Two-key combinations
    if 'Participant name' in df_sample.columns and 'Recording name' in df_sample.columns:
        key_combinations.append(['Participant name', 'Recording name'])
    
    if 'Participant name' in df_sample.columns and 'Recording timestamp' in df_sample.columns:
        key_combinations.append(['Participant name', 'Recording timestamp'])
    
    # Three-key combinations
    if all(c in df_sample.columns for c in ['Participant name', 'Recording name', 'Eye movement type']):
        key_combinations.append(['Participant name', 'Recording name', 'Eye movement type'])
    
    # Time-rounded grouping
    if 'Recording timestamp' in df_sample.columns:
        df_sample['timestamp_rounded'] = pd.to_numeric(df_sample['Recording timestamp'], errors='coerce')
        if df_sample['timestamp_rounded'].notna().any():
            df_sample['timestamp_rounded'] = (df_sample['timestamp_rounded'] / 1000).astype(int)  # Round to seconds
            if 'Participant name' in df_sample.columns:
                key_combinations.append(['Participant name', 'timestamp_rounded'])
    
    # Analyze grouping keys
    grouping_results = analyze_grouping_keys(df_sample, key_combinations)
    
    # Detect time columns
    time_cols = detect_time_columns(df_sample)
    
    # Analyze time monotonicity
    time_analysis = {}
    if time_cols and 'Participant name' in df_sample.columns and 'Recording name' in df_sample.columns:
        for time_col in time_cols[:2]:  # Analyze first 2 time columns
            time_analysis[time_col] = analyze_time_monotonicity(
                df_sample, time_col, ['Participant name', 'Recording name']
            )
    
    return {
        'status': 'success',
        'n_rows_sampled': len(df_sample),
        'n_columns': len(df_sample.columns),
        'candidate_keys': candidate_keys,
        'grouping_results': grouping_results,
        'time_columns': time_cols,
        'time_analysis': time_analysis,
        'column_names': list(df_sample.columns)
    }


def inspect_excel_file(excel_path: Path, max_sheets: int = 10) -> Dict:
    """Inspect an Excel file structure."""
    logger.info(f"Inspecting {excel_path}")
    
    try:
        # Try to read Excel file
        excel_file = pd.ExcelFile(excel_path, engine='openpyxl')
    except ImportError:
        logger.warning("openpyxl not installed, skipping Excel file")
        return {'status': 'error', 'message': 'openpyxl not installed'}
    except Exception as e:
        logger.warning(f"Could not read Excel file: {e}")
        return {'status': 'error', 'message': str(e)}
    
    sheet_info = {}
    
    for sheet_name in excel_file.sheet_names[:max_sheets]:
        try:
            # Read first few rows to get schema
            df_sample = pd.read_excel(excel_path, sheet_name=sheet_name, nrows=1000, engine='openpyxl')
            
            # Detect column types
            time_cols = detect_time_columns(df_sample)
            gaze_cols = [c for c in df_sample.columns if any(kw in c.lower() for kw in ['gaze', 'x', 'y', 'pupil', 'validity'])]
            trial_marker_cols = [c for c in df_sample.columns if any(kw in c.lower() for kw in ['trial', 'stimulus', 'password', 'attempt', 'segment', 'event', 'block'])]
            
            sheet_info[sheet_name] = {
                'n_rows_sampled': len(df_sample),
                'n_columns': len(df_sample.columns),
                'columns': list(df_sample.columns),
                'time_columns': time_cols,
                'gaze_columns': gaze_cols,
                'trial_marker_columns': trial_marker_cols,
            }
        except Exception as e:
            logger.warning(f"Error reading sheet {sheet_name}: {e}")
            sheet_info[sheet_name] = {'status': 'error', 'message': str(e)}
    
    return {
        'status': 'success',
        'file_path': str(excel_path),
        'n_sheets': len(excel_file.sheet_names),
        'sheet_names': excel_file.sheet_names,
        'sheet_info': sheet_info
    }


def generate_report(stage1_results: Dict, excel_results: List[Dict], output_path: Path) -> None:
    """Generate markdown report."""
    report_lines = [
        "# Dataset Granularity Inspection Report",
        "",
        "## Purpose",
        "",
        "This report analyzes the dataset structure to determine:",
        "- What one row represents (per-sample, per-event, per-recording)",
        "- What constitutes a 'trial'",
        "- Recommended grouping keys for analysis",
        "",
        "---",
        "",
        "## stage1csv.csv Analysis",
        "",
    ]
    
    if stage1_results.get('status') == 'success':
        report_lines.extend([
            f"- **Rows sampled:** {stage1_results['n_rows_sampled']:,}",
            f"- **Total columns:** {stage1_results['n_columns']}",
            "",
            "### Candidate Identifier Columns",
            "",
        ])
        
        for key in stage1_results['candidate_keys']:
            report_lines.append(f"- `{key}`")
        
        report_lines.extend([
            "",
            "### Grouping Key Analysis",
            "",
            "| Key Combination | N Groups | Min Size | Median Size | Max Size | Mean Size |",
            "|-----------------|----------|----------|-------------|----------|-----------|",
        ])
        
        for key_combo_str, result in stage1_results['grouping_results'].items():
            if result.get('status') == 'success':
                report_lines.append(
                    f"| {key_combo_str} | {result['n_groups']} | {result['min_size']} | "
                    f"{result['median_size']:.1f} | {result['max_size']} | {result['mean_size']:.1f} |"
                )
            else:
                report_lines.append(f"| {key_combo_str} | {result.get('status', 'N/A')} | - | - | - | - |")
        
        report_lines.extend([
            "",
            "### Time Column Analysis",
            "",
        ])
        
        if stage1_results['time_columns']:
            report_lines.append("**Detected time columns:**")
            for time_col in stage1_results['time_columns']:
                report_lines.append(f"- `{time_col}`")
            
            report_lines.append("")
            
            # Time monotonicity analysis
            for time_col, analysis in stage1_results.get('time_analysis', {}).items():
                if analysis.get('status') == 'success':
                    report_lines.extend([
                        f"#### {time_col}",
                        "",
                        f"- **Time range:** {analysis['min_time']:.2f} - {analysis['max_time']:.2f}",
                        f"- **Groups analyzed:** {analysis['n_groups_analyzed']}",
                        f"- **Monotonic groups:** {analysis['monotonic_pct']:.1f}%",
                        "",
                    ])
        else:
            report_lines.append("No time columns detected.")
    else:
        report_lines.append(f"**Error:** {stage1_results.get('message', 'Unknown error')}")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Raw Data P*.xlsx Analysis",
        "",
    ])
    
    if excel_results:
        report_lines.append(f"**Files analyzed:** {len(excel_results)}")
        report_lines.append("")
        
        for excel_result in excel_results[:3]:  # Report first 3 files
            if excel_result.get('status') == 'success':
                file_name = Path(excel_result['file_path']).name
                report_lines.extend([
                    f"### {file_name}",
                    "",
                    f"- **Sheets:** {excel_result['n_sheets']}",
                    f"- **Sheet names:** {', '.join(excel_result['sheet_names'][:5])}",
                    "",
                ])
                
                for sheet_name, sheet_info in excel_result['sheet_info'].items():
                    if isinstance(sheet_info, dict) and 'n_columns' in sheet_info:
                        report_lines.extend([
                            f"#### Sheet: {sheet_name}",
                            "",
                            f"- **Rows sampled:** {sheet_info['n_rows_sampled']:,}",
                            f"- **Columns:** {sheet_info['n_columns']}",
                            "",
                            "**Column categories:**",
                            "",
                        ])
                        
                        if sheet_info['time_columns']:
                            report_lines.append(f"- **Time columns:** {', '.join(sheet_info['time_columns'])}")
                        if sheet_info['gaze_columns']:
                            report_lines.append(f"- **Gaze columns:** {len(sheet_info['gaze_columns'])} found")
                        if sheet_info['trial_marker_columns']:
                            report_lines.append(f"- **Trial marker columns:** {', '.join(sheet_info['trial_marker_columns'])}")
                        
                        report_lines.append("")
            else:
                file_name = Path(excel_result.get('file_path', 'unknown')).name
                report_lines.append(f"### {file_name}")
                report_lines.append(f"**Error:** {excel_result.get('message', 'Unknown error')}")
                report_lines.append("")
    else:
        report_lines.append("No Excel files analyzed.")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Recommendations",
        "",
        "### Unit of Analysis",
        "",
    ])
    
    # Make recommendations based on analysis
    if stage1_results.get('status') == 'success':
        grouping_results = stage1_results.get('grouping_results', {})
        
        # Check if per-recording grouping makes sense
        recording_key = "['Participant name', 'Recording name']"
        if recording_key in grouping_results:
            rec_result = grouping_results[recording_key]
            if rec_result.get('status') == 'success':
                median_size = rec_result.get('median_size', 0)
                if median_size > 1000:
                    report_lines.append(
                        f"**Recommended: Per-Recording** (median {median_size:.0f} samples per recording)"
                    )
                    report_lines.append("- One row in stage1csv.csv represents a **gaze sample** (individual gaze point)")
                    report_lines.append("- A **trial** should be defined as one recording session")
                    report_lines.append("- Grouping key: `(Participant name, Recording name)`")
                elif median_size > 100:
                    report_lines.append(
                        f"**Recommended: Per-Recording** (median {median_size:.0f} samples per recording)"
                    )
                    report_lines.append("- One row represents a **gaze sample**")
                    report_lines.append("- Grouping key: `(Participant name, Recording name)`")
                else:
                    report_lines.append(
                        f"**Note:** Small group sizes (median {median_size:.0f}) suggest per-event or per-sample granularity"
                    )
        
        # Check event-level grouping
        event_key = "['Participant name', 'Recording name', 'Eye movement type']"
        if event_key in grouping_results:
            event_result = grouping_results[event_key]
            if event_result.get('status') == 'success':
                median_size = event_result.get('median_size', 0)
                report_lines.append("")
                report_lines.append(f"- **Per-event grouping:** Median {median_size:.0f} samples per event type")
    
    report_lines.extend([
        "",
        "### Grouping Keys for Trials",
        "",
        "Based on the analysis above:",
        "",
        "1. **Primary recommendation:** `(Participant name, Recording name)`",
        "   - Each recording represents one password entry attempt",
        "   - Provides sufficient samples per trial for feature extraction",
        "",
        "2. **Alternative:** `(Participant name, Recording timestamp rounded)`",
        "   - Use if timestamps provide better trial boundaries",
        "",
        "3. **Event-level:** `(Participant name, Recording name, Eye movement type)`",
        "   - Use for event-specific analysis (fixations, saccades)",
        "",
    ])
    
    report_lines.extend([
        "",
        "### Comparison: stage1csv.csv vs P*.xlsx",
        "",
    ])
    
    if excel_results:
        has_trial_markers = any(
            any('trial_marker_columns' in sheet_info and sheet_info['trial_marker_columns']
                for sheet_info in excel_result.get('sheet_info', {}).values())
            for excel_result in excel_results
        )
        
        if has_trial_markers:
            report_lines.append(
                "**P*.xlsx files may provide more granular trial segmentation** "
                "(trial markers detected in Excel files)"
            )
        else:
            report_lines.append(
                "**stage1csv.csv appears sufficient** for trial-level analysis "
                "(no additional trial markers found in Excel files)"
            )
    else:
        report_lines.append("**Could not compare** (Excel files not analyzed)")
    
    report_lines.append("")
    
    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Report written to {output_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Inspect dataset granularity to determine unit of analysis'
    )
    parser.add_argument(
        '--root',
        type=str,
        default='data/raw',
        help='Root directory containing raw data'
    )
    parser.add_argument(
        '--out',
        type=str,
        default='outputs/reports/granularity_check.md',
        help='Output report markdown file path'
    )
    
    args = parser.parse_args()
    
    root_path = Path(args.root)
    output_path = Path(args.out)
    
    if not root_path.exists():
        raise FileNotFoundError(f"Root directory not found: {root_path}")
    
    # Inspect stage1csv.csv
    stage1_path = root_path / 'stage1csv.csv'
    if stage1_path.exists():
        stage1_results = inspect_stage1csv(stage1_path)
    else:
        logger.warning(f"stage1csv.csv not found at {stage1_path}")
        stage1_results = {'status': 'not_found'}
    
    # Inspect Raw Data P*.xlsx files
    raw_data_dir = root_path / 'Raw Data'
    excel_results = []
    
    if raw_data_dir.exists():
        excel_files = sorted(raw_data_dir.glob('P*.xlsx'))[:5]  # Analyze first 5 files
        
        for excel_file in excel_files:
            excel_result = inspect_excel_file(excel_file)
            excel_results.append(excel_result)
    else:
        logger.warning(f"Raw Data directory not found at {raw_data_dir}")
    
    # Generate report
    logger.info("Generating report...")
    generate_report(stage1_results, excel_results, output_path)
    
    print("\n" + "="*80)
    print("GRANULARITY INSPECTION SUMMARY")
    print("="*80)
    if stage1_results.get('status') == 'success':
        print(f"\nstage1csv.csv: {stage1_results['n_rows_sampled']:,} rows sampled")
        print(f"Candidate keys: {len(stage1_results['candidate_keys'])}")
    print(f"\nExcel files analyzed: {len(excel_results)}")
    print(f"\nReport written to: {output_path}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

