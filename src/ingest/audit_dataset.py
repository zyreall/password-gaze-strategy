#!/usr/bin/env python3
"""
Dataset audit script for gaze-password project.

This script performs a privacy-preserving audit of the dataset to determine:
1. Whether fixation/saccade/dwell features are already present
2. Whether labels suitable for training exist
3. Presence of sensitive plaintext-like columns (without printing their contents)
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from collections import defaultdict

import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Keywords for feature detection
GAZE_FEATURE_KEYWORDS = {
    'fixation': ['fixation', 'fix'],
    'saccade': ['saccade', 'sacc'],
    'dwell': ['dwell', 'dwell_time'],
    'aoi': ['aoi', 'area_of_interest'],
    'event': ['event', 'event_type'],
    'blink': ['blink'],
    'pupil': ['pupil', 'pupil_size', 'pupil_diameter'],
    'velocity': ['velocity', 'vel'],
}

# Keywords for label detection
LABEL_KEYWORDS = [
    'label', 'class', 'strategy', 'condition', 'prompt', 'task',
    'score', 'strength', 'entropy', 'difficulty', 'category', 'type'
]

# Keywords for sensitive fields (password-like)
SENSITIVE_KEYWORDS = [
    'password', 'typed', 'input_string', 'text', 'keystroke_char',
    'char', 'string', 'input', 'entry'
]


def detect_file_type(file_path: Path) -> Optional[str]:
    """Detect file type from extension."""
    ext = file_path.suffix.lower()
    if ext in ['.csv', '.tsv']:
        return 'csv'
    elif ext == '.xlsx':
        return 'xlsx'
    elif ext == '.xls':
        return 'xls'
    elif ext == '.parquet':
        return 'parquet'
    elif ext == '.json':
        return 'json'
    elif ext == '.txt':
        return 'txt'
    elif ext == '.edf':
        return 'edf'
    return None


def infer_delimiter(file_path: Path, sample_lines: int = 5) -> str:
    """Infer delimiter for CSV/TSV files."""
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            sample = ''.join(f.readline() for _ in range(sample_lines))
        
        # Common delimiters
        delimiters = [',', '\t', ';', '|']
        counts = {d: sample.count(d) for d in delimiters}
        
        if counts['\t'] > counts[',']:
            return '\t'
        elif counts[';'] > counts[',']:
            return ';'
        elif counts['|'] > counts[',']:
            return '|'
        return ','
    except Exception:
        return ','


def detect_column_type(column_name: str, dtype: str, sample_values: pd.Series) -> Dict[str, bool]:
    """Detect column characteristics."""
    col_lower = column_name.lower()
    results = {
        'is_timestamp': False,
        'is_gaze_x': False,
        'is_gaze_y': False,
        'is_pupil': False,
        'is_validity': False,
        'has_gaze_feature': False,
        'is_label_candidate': False,
        'is_sensitive': False,
    }
    
    # Timestamp detection
    if any(kw in col_lower for kw in ['time', 'timestamp', 'trial_time', 'event_time']):
        if dtype in ['datetime64[ns]', 'object']:
            results['is_timestamp'] = True
    
    # Gaze coordinate detection
    if any(kw in col_lower for kw in ['gaze_x', 'x_pos', 'x_coord', 'x_position', 'gaze point x', 'gaze x']):
        results['is_gaze_x'] = True
    if any(kw in col_lower for kw in ['gaze_y', 'y_pos', 'y_coord', 'y_position', 'gaze point y', 'gaze y']):
        results['is_gaze_y'] = True
    
    # Pupil detection
    if any(kw in col_lower for kw in ['pupil', 'pupil_size', 'pupil_diameter']):
        results['is_pupil'] = True
    
    # Validity detection
    if any(kw in col_lower for kw in ['validity', 'valid', 'quality']):
        results['is_validity'] = True
    
    # Gaze feature detection
    for feature_type, keywords in GAZE_FEATURE_KEYWORDS.items():
        if any(kw in col_lower for kw in keywords):
            results['has_gaze_feature'] = True
            break
    
    # Label candidate detection
    if any(kw in col_lower for kw in LABEL_KEYWORDS):
        results['is_label_candidate'] = True
    
    # Sensitive field detection
    if any(kw in col_lower for kw in SENSITIVE_KEYWORDS):
        results['is_sensitive'] = True
    
    return results


def analyze_tabular_file(file_path: Path, root_path: Path, max_rows: int = 1000) -> Optional[Dict]:
    """Analyze a tabular file and return metadata."""
    file_type = detect_file_type(file_path)
    
    if file_type not in ['csv', 'xlsx', 'xls', 'parquet']:
        return None
    
    delimiter = None
    try:
        # Read file based on type
        if file_type == 'csv':
            delimiter = infer_delimiter(file_path)
            df = pd.read_csv(file_path, delimiter=delimiter, nrows=max_rows, low_memory=False)
        elif file_type == 'xlsx':
            # Try reading first sheet
            try:
                df = pd.read_excel(file_path, nrows=max_rows, engine='openpyxl')
            except ImportError:
                logger.warning(f"openpyxl not installed, skipping {file_path}")
                return None
            except Exception as e:
                logger.warning(f"Could not read {file_path}: {e}")
                return None
        elif file_type == 'xls':
            try:
                df = pd.read_excel(file_path, nrows=max_rows, engine='xlrd')
            except Exception as e:
                logger.warning(f"Could not read {file_path}: {e}")
                return None
        elif file_type == 'parquet':
            df = pd.read_parquet(file_path)
            if len(df) > max_rows:
                df = df.head(max_rows)
        
        # Basic info
        info = {
            'file_path': str(file_path.relative_to(root_path)),
            'num_rows': len(df),
            'num_cols': len(df.columns),
            'columns': [],
            'has_timestamp': False,
            'has_gaze_coords': False,
            'has_pupil': False,
            'has_validity': False,
            'has_gaze_features': False,
            'has_label_candidates': False,
            'has_sensitive_fields': False,
            'delimiter': delimiter,
        }
        
        # Analyze each column
        for col in df.columns:
            col_info = {
                'name': col,
                'dtype': str(df[col].dtype),
                'missing_rate': df[col].isna().sum() / len(df) if len(df) > 0 else 0.0,
            }
            
            # Get sample values (non-null)
            sample = df[col].dropna().head(10)
            
            # Detect column characteristics
            col_type = detect_column_type(col, col_info['dtype'], sample)
            col_info.update(col_type)
            
            # Update file-level flags
            if col_type['is_timestamp']:
                info['has_timestamp'] = True
            if col_type['is_gaze_x'] or col_type['is_gaze_y']:
                info['has_gaze_coords'] = True
            if col_type['is_pupil']:
                info['has_pupil'] = True
            if col_type['is_validity']:
                info['has_validity'] = True
            if col_type['has_gaze_feature']:
                info['has_gaze_features'] = True
            if col_type['is_label_candidate']:
                info['has_label_candidates'] = True
            if col_type['is_sensitive']:
                info['has_sensitive_fields'] = True
            
            info['columns'].append(col_info)
        
        return info
        
    except Exception as e:
        logger.error(f"Error analyzing {file_path}: {e}")
        return None


def walk_dataset(root: Path, max_files: int = 200) -> Dict:
    """Walk the dataset directory and collect information."""
    results = {
        'top_level_folders': [],
        'file_types': defaultdict(int),
        'file_paths': [],
        'tabular_files': [],
        'errors': [],
    }
    
    root = Path(root)
    if not root.exists():
        logger.error(f"Root directory does not exist: {root}")
        return results
    
    # Collect top-level folders
    for item in root.iterdir():
        if item.is_dir():
            results['top_level_folders'].append(item.name)
    
    # Walk and collect files
    file_count = 0
    for file_path in root.rglob('*'):
        if file_path.is_file() and file_count < max_files:
            file_count += 1
            rel_path = file_path.relative_to(root)
            results['file_paths'].append(str(rel_path))
            
            file_type = detect_file_type(file_path)
            if file_type:
                results['file_types'][file_type] += 1
                
                # Analyze tabular files
                if file_type in ['csv', 'xlsx', 'xls', 'parquet']:
                    analysis = analyze_tabular_file(file_path, root)
                    if analysis:
                        results['tabular_files'].append(analysis)
    
    return results


def generate_report(results: Dict, output_path: Path) -> None:
    """Generate markdown report from audit results."""
    report_lines = [
        "# Dataset Audit Report",
        "",
        "## Dataset Overview",
        "",
        f"**Top-level folders:** {', '.join(results['top_level_folders'])}",
        "",
        "### File Type Distribution",
        "",
        "| File Type | Count |",
        "|-----------|-------|",
    ]
    
    for file_type, count in sorted(results['file_types'].items()):
        report_lines.append(f"| {file_type} | {count} |")
    
    report_lines.extend([
        "",
        f"**Total files scanned:** {len(results['file_paths'])}",
        "",
        "### Sample File Paths (first 40)",
        "",
    ])
    
    for path in results['file_paths'][:40]:
        report_lines.append(f"- `{path}`")
    
    if len(results['file_paths']) > 40:
        report_lines.append(f"\n*... and {len(results['file_paths']) - 40} more files*")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Per-File Schema Summary",
        "",
        "| File | Rows | Cols | Timestamp | Gaze Coords | Pupil | Validity | Gaze Features | Labels | Sensitive |",
        "|------|------|------|-----------|-------------|-------|----------|---------------|--------|-----------|",
    ])
    
    for file_info in results['tabular_files']:
        file_name = Path(file_info['file_path']).name
        report_lines.append(
            f"| {file_name} | {file_info['num_rows']} | {file_info['num_cols']} | "
            f"{'✓' if file_info['has_timestamp'] else '✗'} | "
            f"{'✓' if file_info['has_gaze_coords'] else '✗'} | "
            f"{'✓' if file_info['has_pupil'] else '✗'} | "
            f"{'✓' if file_info['has_validity'] else '✗'} | "
            f"{'✓' if file_info['has_gaze_features'] else '✗'} | "
            f"{'✓' if file_info['has_label_candidates'] else '✗'} | "
            f"{'✓' if file_info['has_sensitive_fields'] else '✗'} |"
        )
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Detailed Column Analysis",
        "",
    ])
    
    for file_info in results['tabular_files']:
        report_lines.extend([
            f"### {file_info['file_path']}",
            "",
            f"- **Rows:** {file_info['num_rows']}",
            f"- **Columns:** {file_info['num_cols']}",
            "",
            "| Column | Type | Missing % | Timestamp | Gaze X | Gaze Y | Pupil | Validity | Feature | Label | Sensitive |",
            "|--------|------|-----------|-----------|--------|--------|-------|----------|---------|-------|-----------|",
        ])
        
        for col in file_info['columns']:
            report_lines.append(
                f"| {col['name']} | {col['dtype']} | {col['missing_rate']:.1%} | "
                f"{'✓' if col['is_timestamp'] else ''} | "
                f"{'✓' if col['is_gaze_x'] else ''} | "
                f"{'✓' if col['is_gaze_y'] else ''} | "
                f"{'✓' if col['is_pupil'] else ''} | "
                f"{'✓' if col['is_validity'] else ''} | "
                f"{'✓' if col['has_gaze_feature'] else ''} | "
                f"{'✓' if col['is_label_candidate'] else ''} | "
                f"{'✓' if col['is_sensitive'] else ''} |"
            )
        
        report_lines.append("")
    
    # Summary sections
    report_lines.extend([
        "---",
        "",
        "## Features Present?",
        "",
    ])
    
    has_gaze_features = any(f['has_gaze_features'] for f in results['tabular_files'])
    has_raw_gaze = any(f['has_gaze_coords'] for f in results['tabular_files'])
    has_timestamps = any(f['has_timestamp'] for f in results['tabular_files'])
    
    if has_gaze_features:
        report_lines.append("**✓ YES:** Dataset contains derived gaze features (fixation/saccade/dwell).")
    else:
        report_lines.append("**✗ NO:** Dataset does not contain derived gaze features.")
    
    if has_raw_gaze and has_timestamps:
        report_lines.append(
            f"\n**✓ YES:** Dataset contains raw gaze coordinates and timestamps. "
            f"Can compute fixation/saccade/dwell features."
        )
    elif has_raw_gaze:
        report_lines.append(
            "\n**⚠ PARTIAL:** Dataset contains gaze coordinates but may lack timestamps."
        )
    else:
        report_lines.append("\n**✗ NO:** Dataset does not contain raw gaze coordinates.")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Label Availability?",
        "",
    ])
    
    has_labels = any(f['has_label_candidates'] for f in results['tabular_files'])
    
    if has_labels:
        label_files = [f['file_path'] for f in results['tabular_files'] if f['has_label_candidates']]
        label_cols = []
        for f in results['tabular_files']:
            if f['has_label_candidates']:
                label_cols.extend([c['name'] for c in f['columns'] if c['is_label_candidate']])
        
        report_lines.append("**✓ YES:** Dataset contains potential label columns.")
        report_lines.append(f"\n**Files with labels:** {', '.join(label_files[:5])}")
        report_lines.append(f"\n**Label column names:** {', '.join(list(set(label_cols))[:10])}")
    else:
        report_lines.append("**✗ NO:** Dataset does not contain obvious label columns.")
    
    report_lines.extend([
        "",
        "---",
        "",
        "## Risk Fields?",
        "",
    ])
    
    has_sensitive = any(f['has_sensitive_fields'] for f in results['tabular_files'])
    
    if has_sensitive:
        sensitive_files = [f['file_path'] for f in results['tabular_files'] if f['has_sensitive_fields']]
        sensitive_cols = []
        for f in results['tabular_files']:
            if f['has_sensitive_fields']:
                sensitive_cols.extend([c['name'] for c in f['columns'] if c['is_sensitive']])
        
        report_lines.append("**⚠ WARNING:** Dataset contains columns that may contain sensitive data.")
        report_lines.append(f"\n**Files with sensitive columns:** {', '.join(sensitive_files[:5])}")
        report_lines.append(f"\n**Sensitive column names:** {', '.join(set(sensitive_cols))}")
        report_lines.append("\n**Note:** These columns were detected but their contents were NOT printed.")
    else:
        report_lines.append("**✓ NO:** No obvious sensitive columns detected.")
    
    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Report written to {output_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Audit dataset for gaze-password project (privacy-preserving)'
    )
    parser.add_argument(
        '--root',
        type=str,
        default='data/raw',
        help='Root directory of the dataset'
    )
    parser.add_argument(
        '--max-files',
        type=int,
        default=200,
        help='Maximum number of files to process'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='outputs/reports/dataset_audit.md',
        help='Output path for the report'
    )
    
    args = parser.parse_args()
    
    root_path = Path(args.root)
    output_path = Path(args.output)
    
    logger.info(f"Starting dataset audit of {root_path}")
    logger.info(f"Maximum files to process: {args.max_files}")
    
    # Walk dataset
    results = walk_dataset(root_path, max_files=args.max_files)
    
    # Generate report
    generate_report(results, output_path)
    
    # Print console summary
    print("\n" + "="*80)
    print("DATASET AUDIT SUMMARY")
    print("="*80)
    print(f"\nTop-level folders: {', '.join(results['top_level_folders'])}")
    print(f"\nFile types found:")
    for file_type, count in sorted(results['file_types'].items()):
        print(f"  - {file_type}: {count}")
    print(f"\nTotal files scanned: {len(results['file_paths'])}")
    print(f"Tabular files analyzed: {len(results['tabular_files'])}")
    
    # Answer key questions
    has_gaze_features = any(f['has_gaze_features'] for f in results['tabular_files'])
    has_raw_gaze = any(f['has_gaze_coords'] for f in results['tabular_files'])
    has_timestamps = any(f['has_timestamp'] for f in results['tabular_files'])
    has_labels = any(f['has_label_candidates'] for f in results['tabular_files'])
    has_sensitive = any(f['has_sensitive_fields'] for f in results['tabular_files'])
    
    print("\n" + "-"*80)
    print("KEY FINDINGS:")
    print("-"*80)
    print(f"1. Fixation/saccade/dwell features present? {'YES' if has_gaze_features else 'NO'}")
    print(f"2. Raw gaze + timestamps available? {'YES' if (has_raw_gaze and has_timestamps) else 'NO'}")
    print(f"3. Labels suitable for training? {'YES' if has_labels else 'NO'}")
    print(f"4. Sensitive plaintext-like columns? {'YES (see report)' if has_sensitive else 'NO'}")
    print("\n" + "="*80)
    print(f"Full report written to: {output_path}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

