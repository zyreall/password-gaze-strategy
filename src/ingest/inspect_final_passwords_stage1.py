#!/usr/bin/env python3
"""
Inspect final_passwords_stage1 files for trial alignment metadata.

This script checks whether final_passwords_stage1 files contain metadata
that can help align trials with stage1csv.csv recordings.

INSPECTION ONLY - no training, no password printing.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Set, Optional, Tuple

import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def find_final_passwords_files(root_dir: Path) -> List[Path]:
    """Find files matching final_passwords_stage1 pattern."""
    files = []
    
    # Search for files matching pattern (case-insensitive)
    patterns = [
        '**/*final_passwords*stage*1*',
        '**/*final*passwords*stage*1*',
    ]
    
    for pattern in patterns:
        for ext in ['.csv', '.xlsx', '.xls', '.tsv']:
            found = list(root_dir.glob(f'{pattern}{ext}'))
            found.extend(root_dir.glob(f'{pattern.upper()}{ext}'))
            files.extend(found)
    
    # Remove duplicates and sort
    files = sorted(set(files))
    
    return files


def detect_column_categories(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Detect different categories of columns."""
    categories = {
        'participant_id': [],
        'trial_index': [],
        'block_condition': [],
        'timestamp': [],
        'recording_id': [],
        'password_like': [],
    }
    
    for col in df.columns:
        col_lower = col.lower()
        
        # Participant identifier
        if any(kw in col_lower for kw in ['participant', 'subject', 'user', 'id']):
            if 'participant' in col_lower or 'subject' in col_lower:
                categories['participant_id'].append(col)
        
        # Trial index / attempt number
        if any(kw in col_lower for kw in ['trial', 'attempt', 'entry', 'password_num', 'password_number', 'index']):
            if not 'password' in col_lower or 'num' in col_lower or 'number' in col_lower:
                categories['trial_index'].append(col)
        
        # Block / condition
        if any(kw in col_lower for kw in ['block', 'condition', 'session', 'phase']):
            categories['block_condition'].append(col)
        
        # Timestamp
        if any(kw in col_lower for kw in ['time', 'timestamp', 'date']):
            categories['timestamp'].append(col)
        
        # Recording name/id
        if any(kw in col_lower for kw in ['recording', 'record', 'session_id', 'session_name']):
            categories['recording_id'].append(col)
        
        # Password plaintext-like columns (detect but don't print values)
        if any(kw in col_lower for kw in ['password', 'typed', 'input', 'text', 'string', 'entry']):
            if 'password' in col_lower and ('type' not in col_lower and 'strength' not in col_lower):
                categories['password_like'].append(col)
    
    return categories


def inspect_file(file_path: Path) -> Dict:
    """Inspect a single file."""
    logger.info(f"Inspecting {file_path}")
    
    file_info = {
        'file_path': str(file_path),
        'file_type': file_path.suffix.lower(),
        'status': 'unknown',
        'n_rows': 0,
        'n_columns': 0,
        'columns': [],
        'column_categories': {},
        'sheets': {},
    }
    
    try:
        if file_path.suffix.lower() == '.csv':
            # Read CSV
            df = pd.read_csv(file_path, nrows=1000, low_memory=False)  # Sample for schema
            file_info['n_rows'] = len(df)
            file_info['n_columns'] = len(df.columns)
            file_info['columns'] = list(df.columns)
            file_info['column_categories'] = detect_column_categories(df)
            file_info['status'] = 'success'
            
        elif file_path.suffix.lower() in ['.xlsx', '.xls']:
            # Read Excel
            try:
                excel_file = pd.ExcelFile(file_path, engine='openpyxl')
                
                for sheet_name in excel_file.sheet_names:
                    try:
                        df = pd.read_excel(file_path, sheet_name=sheet_name, nrows=1000, engine='openpyxl')
                        
                        sheet_info = {
                            'n_rows_sampled': len(df),
                            'n_columns': len(df.columns),
                            'columns': list(df.columns),
                            'column_categories': detect_column_categories(df),
                        }
                        
                        file_info['sheets'][sheet_name] = sheet_info
                        
                    except Exception as e:
                        logger.warning(f"Error reading sheet {sheet_name}: {e}")
                        file_info['sheets'][sheet_name] = {'status': 'error', 'message': str(e)}
                
                # Aggregate info from all sheets
                if file_info['sheets']:
                    first_sheet = list(file_info['sheets'].values())[0]
                    if isinstance(first_sheet, dict) and 'n_columns' in first_sheet:
                        file_info['n_columns'] = first_sheet['n_columns']
                        file_info['columns'] = first_sheet['columns']
                        file_info['column_categories'] = first_sheet['column_categories']
                
                file_info['status'] = 'success'
                
            except ImportError:
                file_info['status'] = 'error'
                file_info['error'] = 'openpyxl not installed'
            except Exception as e:
                file_info['status'] = 'error'
                file_info['error'] = str(e)
        
        elif file_path.suffix.lower() == '.tsv':
            # Read TSV
            df = pd.read_csv(file_path, sep='\t', nrows=1000, low_memory=False)
            file_info['n_rows'] = len(df)
            file_info['n_columns'] = len(df.columns)
            file_info['columns'] = list(df.columns)
            file_info['column_categories'] = detect_column_categories(df)
            file_info['status'] = 'success'
        
    except Exception as e:
        logger.error(f"Error inspecting {file_path}: {e}")
        file_info['status'] = 'error'
        file_info['error'] = str(e)
    
    return file_info


def get_stage1csv_keys(root_dir: Path) -> Dict:
    """Get key columns from stage1csv.csv for comparison."""
    stage1_path = root_dir / 'stage1csv.csv'
    
    if not stage1_path.exists():
        return {'status': 'not_found'}
    
    try:
        # Sample stage1csv.csv
        df_sample = pd.read_csv(stage1_path, nrows=1000, low_memory=False)
        
        # Identify key columns
        key_columns = {
            'participant_id': [],
            'recording_id': [],
            'timestamp': [],
            'block_condition': [],
        }
        
        for col in df_sample.columns:
            col_lower = col.lower()
            
            if 'participant' in col_lower and 'name' in col_lower:
                key_columns['participant_id'].append(col)
            
            if 'recording' in col_lower and 'name' in col_lower:
                key_columns['recording_id'].append(col)
            
            if 'timestamp' in col_lower or ('time' in col_lower and 'start' in col_lower):
                key_columns['timestamp'].append(col)
            
            if 'module' in col_lower or 'block' in col_lower:
                key_columns['block_condition'].append(col)
        
        return {
            'status': 'success',
            'columns': list(df_sample.columns),
            'key_columns': key_columns,
        }
    except Exception as e:
        return {'status': 'error', 'error': str(e)}


def find_join_keys(final_passwords_info: Dict, stage1csv_info: Dict) -> Dict:
    """Find potential join keys between final_passwords and stage1csv."""
    join_keys = {
        'participant_id': [],
        'recording_id': [],
        'timestamp': [],
        'block_condition': [],
        'other': [],
    }
    
    if final_passwords_info.get('status') != 'success':
        return join_keys
    
    if stage1csv_info.get('status') != 'success':
        return join_keys
    
    # Get column categories from final_passwords
    final_cols = final_passwords_info.get('column_categories', {})
    stage1_keys = stage1csv_info.get('key_columns', {})
    
    # Match participant IDs
    for final_col in final_cols.get('participant_id', []):
        for stage1_col in stage1_keys.get('participant_id', []):
            join_keys['participant_id'].append((final_col, stage1_col))
    
    # Match recording IDs
    for final_col in final_cols.get('recording_id', []):
        for stage1_col in stage1_keys.get('recording_id', []):
            join_keys['recording_id'].append((final_col, stage1_col))
    
    # Match timestamps
    for final_col in final_cols.get('timestamp', []):
        for stage1_col in stage1_keys.get('timestamp', []):
            join_keys['timestamp'].append((final_col, stage1_col))
    
    # Match block/condition
    for final_col in final_cols.get('block_condition', []):
        for stage1_col in stage1_keys.get('block_condition', []):
            join_keys['block_condition'].append((final_col, stage1_col))
    
    return join_keys


def determine_mapping_type(final_passwords_info: Dict, stage1csv_info: Dict, join_keys: Dict) -> str:
    """Determine if mapping is 1:1, 1:N, or N:1."""
    # This is a simplified check - would need actual data comparison for definitive answer
    # For now, provide guidance based on available keys
    
    has_participant = len(join_keys['participant_id']) > 0
    has_recording = len(join_keys['recording_id']) > 0
    has_trial_index = len(final_passwords_info.get('column_categories', {}).get('trial_index', [])) > 0
    
    if has_participant and has_recording:
        return "1:1 (one row per participant+recording)"
    elif has_participant and has_trial_index:
        return "1:N (multiple trials per participant)"
    elif has_participant:
        return "N:1 (multiple final_passwords rows per stage1csv recording)"
    else:
        return "Unknown (insufficient join keys)"


def generate_report(file_infos: List[Dict], stage1csv_info: Dict, output_path: Path) -> None:
    """Generate markdown report."""
    report_lines = [
        "# Final Passwords Stage 1 Inspection Report",
        "",
        "## Purpose",
        "",
        "This report inspects final_passwords_stage1 files to determine whether they",
        "contain trial-level metadata that can help align trials with stage1csv.csv recordings.",
        "",
        "**IMPORTANT:** This is INSPECTION ONLY - no training, no password printing.",
        "",
        "---",
        "",
        "## Files Found",
        "",
    ]
    
    if file_infos:
        report_lines.append(f"**Number of files:** {len(file_infos)}")
        report_lines.append("")
        
        for file_info in file_infos:
            report_lines.extend([
                f"### {Path(file_info['file_path']).name}",
                "",
                f"- **Path:** `{file_info['file_path']}`",
                f"- **Type:** {file_info['file_type']}",
                f"- **Status:** {file_info['status']}",
                "",
            ])
            
            if file_info['status'] == 'success':
                if file_info.get('sheets'):
                    report_lines.append(f"- **Sheets:** {len(file_info['sheets'])}")
                    report_lines.append("")
                    
                    for sheet_name, sheet_info in file_info['sheets'].items():
                        if isinstance(sheet_info, dict) and 'n_columns' in sheet_info:
                            report_lines.extend([
                                f"#### Sheet: {sheet_name}",
                                "",
                                f"- **Rows sampled:** {sheet_info['n_rows_sampled']:,}",
                                f"- **Columns:** {sheet_info['n_columns']}",
                                "",
                                "**Columns:**",
                                "",
                            ])
                            
                            for col in sheet_info['columns']:
                                report_lines.append(f"- `{col}`")
                            
                            report_lines.append("")
                            
                            # Column categories
                            categories = sheet_info.get('column_categories', {})
                            report_lines.extend([
                                "**Detected column categories:**",
                                "",
                            ])
                            
                            if categories.get('participant_id'):
                                report_lines.append(f"- **Participant ID:** {', '.join(categories['participant_id'])}")
                            if categories.get('trial_index'):
                                report_lines.append(f"- **Trial index/attempt:** {', '.join(categories['trial_index'])}")
                            if categories.get('block_condition'):
                                report_lines.append(f"- **Block/condition:** {', '.join(categories['block_condition'])}")
                            if categories.get('timestamp'):
                                report_lines.append(f"- **Timestamp:** {', '.join(categories['timestamp'])}")
                            if categories.get('recording_id'):
                                report_lines.append(f"- **Recording ID/name:** {', '.join(categories['recording_id'])}")
                            if categories.get('password_like'):
                                report_lines.append(f"- **Password-like columns (names only):** {', '.join(categories['password_like'])}")
                            
                            report_lines.append("")
                else:
                    report_lines.extend([
                        f"- **Rows sampled:** {file_info['n_rows']:,}",
                        f"- **Columns:** {file_info['n_columns']}",
                        "",
                        "**Columns:**",
                        "",
                    ])
                    
                    for col in file_info['columns']:
                        report_lines.append(f"- `{col}`")
                    
                    report_lines.append("")
                    
                    # Column categories
                    categories = file_info.get('column_categories', {})
                    report_lines.extend([
                        "**Detected column categories:**",
                        "",
                    ])
                    
                    if categories.get('participant_id'):
                        report_lines.append(f"- **Participant ID:** {', '.join(categories['participant_id'])}")
                    if categories.get('trial_index'):
                        report_lines.append(f"- **Trial index/attempt:** {', '.join(categories['trial_index'])}")
                    if categories.get('block_condition'):
                        report_lines.append(f"- **Block/condition:** {', '.join(categories['block_condition'])}")
                    if categories.get('timestamp'):
                        report_lines.append(f"- **Timestamp:** {', '.join(categories['timestamp'])}")
                    if categories.get('recording_id'):
                        report_lines.append(f"- **Recording ID/name:** {', '.join(categories['recording_id'])}")
                    if categories.get('password_like'):
                        report_lines.append(f"- **Password-like columns (names only):** {', '.join(categories['password_like'])}")
                    
                    report_lines.append("")
            else:
                report_lines.append(f"- **Error:** {file_info.get('error', 'Unknown error')}")
                report_lines.append("")
    else:
        report_lines.append("**No files found matching final_passwords_stage1 pattern.**")
        report_lines.append("")
    
    report_lines.extend([
        "---",
        "",
        "## Comparison with stage1csv.csv",
        "",
    ])
    
    if stage1csv_info.get('status') == 'success':
        report_lines.extend([
            "### stage1csv.csv Key Columns",
            "",
        ])
        
        key_cols = stage1csv_info.get('key_columns', {})
        if key_cols.get('participant_id'):
            report_lines.append(f"- **Participant ID:** {', '.join(key_cols['participant_id'])}")
        if key_cols.get('recording_id'):
            report_lines.append(f"- **Recording ID:** {', '.join(key_cols['recording_id'])}")
        if key_cols.get('timestamp'):
            report_lines.append(f"- **Timestamp:** {', '.join(key_cols['timestamp'])}")
        if key_cols.get('block_condition'):
            report_lines.append(f"- **Block/condition:** {', '.join(key_cols['block_condition'])}")
        
        report_lines.append("")
        
        # Find join keys for each file
        for file_info in file_infos:
            if file_info['status'] == 'success':
                join_keys = find_join_keys(file_info, stage1csv_info)
                
                report_lines.extend([
                    f"### Join Keys: {Path(file_info['file_path']).name}",
                    "",
                ])
                
                if any(join_keys.values()):
                    if join_keys['participant_id']:
                        report_lines.append("**Participant ID matches:**")
                        for final_col, stage1_col in join_keys['participant_id']:
                            report_lines.append(f"- `{final_col}` ↔ `{stage1_col}`")
                        report_lines.append("")
                    
                    if join_keys['recording_id']:
                        report_lines.append("**Recording ID matches:**")
                        for final_col, stage1_col in join_keys['recording_id']:
                            report_lines.append(f"- `{final_col}` ↔ `{stage1_col}`")
                        report_lines.append("")
                    
                    if join_keys['timestamp']:
                        report_lines.append("**Timestamp matches:**")
                        for final_col, stage1_col in join_keys['timestamp']:
                            report_lines.append(f"- `{final_col}` ↔ `{stage1_col}`")
                        report_lines.append("")
                    
                    if join_keys['block_condition']:
                        report_lines.append("**Block/condition matches:**")
                        for final_col, stage1_col in join_keys['block_condition']:
                            report_lines.append(f"- `{final_col}` ↔ `{stage1_col}`")
                        report_lines.append("")
                    
                    # Determine mapping type
                    mapping_type = determine_mapping_type(file_info, stage1csv_info, join_keys)
                    report_lines.extend([
                        "**Mapping type:**",
                        f"- {mapping_type}",
                        "",
                    ])
                else:
                    report_lines.append("**No join keys found.**")
                    report_lines.append("")
    else:
        report_lines.append(f"**Could not read stage1csv.csv:** {stage1csv_info.get('error', 'Unknown error')}")
        report_lines.append("")
    
    report_lines.extend([
        "---",
        "",
        "## Conclusion",
        "",
    ])
    
    # Determine conclusion
    can_refine = False
    reasons = []
    
    for file_info in file_infos:
        if file_info['status'] == 'success':
            join_keys = find_join_keys(file_info, stage1csv_info)
            
            has_participant = len(join_keys['participant_id']) > 0
            has_recording = len(join_keys['recording_id']) > 0
            has_trial_index = len(file_info.get('column_categories', {}).get('trial_index', [])) > 0
            
            if has_participant and has_recording:
                can_refine = True
                reasons.append(f"{Path(file_info['file_path']).name}: Has participant_id and recording_id join keys")
            elif has_participant and has_trial_index:
                can_refine = True
                reasons.append(f"{Path(file_info['file_path']).name}: Has participant_id and trial_index (can distinguish multiple trials per participant)")
            elif has_participant:
                reasons.append(f"{Path(file_info['file_path']).name}: Only has participant_id (insufficient for unique trial matching)")
            else:
                reasons.append(f"{Path(file_info['file_path']).name}: Missing participant_id join key")
    
    if can_refine:
        report_lines.extend([
            "### Can this file refine trial definitions? **YES**",
            "",
            "**How:**",
            "",
        ])
        for reason in reasons:
            report_lines.append(f"- {reason}")
    else:
        report_lines.extend([
            "### Can this file refine trial definitions? **NO**",
            "",
            "**Why not:**",
            "",
        ])
        if reasons:
            for reason in reasons:
                report_lines.append(f"- {reason}")
        else:
            report_lines.append("- No matching files found or files could not be read")
    
    report_lines.append("")
    
    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Report written to {output_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Inspect final_passwords_stage1 files for trial alignment'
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
        default='outputs/reports/final_passwords_stage1_check.md',
        help='Output report markdown file path'
    )
    
    args = parser.parse_args()
    
    root_path = Path(args.root)
    output_path = Path(args.out)
    
    if not root_path.exists():
        raise FileNotFoundError(f"Root directory not found: {root_path}")
    
    # Find final_passwords_stage1 files
    logger.info(f"Searching for final_passwords_stage1 files in {root_path}")
    files = find_final_passwords_files(root_path)
    
    if not files:
        logger.warning("No files found matching final_passwords_stage1 pattern")
    else:
        logger.info(f"Found {len(files)} file(s)")
    
    # Inspect each file
    file_infos = []
    for file_path in files:
        file_info = inspect_file(file_path)
        file_infos.append(file_info)
    
    # Get stage1csv.csv structure
    logger.info("Analyzing stage1csv.csv structure")
    stage1csv_info = get_stage1csv_keys(root_path)
    
    # Generate report
    logger.info("Generating report...")
    generate_report(file_infos, stage1csv_info, output_path)
    
    print("\n" + "="*80)
    print("FINAL PASSWORDS STAGE 1 INSPECTION SUMMARY")
    print("="*80)
    print(f"\nFiles found: {len(files)}")
    for file_path in files:
        print(f"  - {file_path}")
    print(f"\nReport written to: {output_path}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

