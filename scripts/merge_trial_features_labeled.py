#!/usr/bin/env python3
"""
Merge per-participant trial_features_labeled CSVs into a single combined table.

Requirements from user:
- Input files: processed/P1_trial_features_labeled.csv ... processed/P15_trial_features_labeled.csv
  (i.e. all P*_trial_features_labeled.csv in processed/).
- Do NOT modify any existing source CSVs in processed/ or anything under processed/reports/.
- Output a new aggregated table in processed/, e.g. processed/all_trial_features_labeled.csv.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def find_trial_feature_files(processed_dir: Path) -> List[Path]:
    """
    Find all P*_trial_features_labeled.csv files in the given processed directory.
    """
    files = sorted(processed_dir.glob("P*_trial_features_labeled.csv"))
    return files


def merge_trial_features(files: List[Path]) -> pd.DataFrame:
    """
    Read and vertically concatenate all trial_features_labeled CSV files.
    """
    frames: List[pd.DataFrame] = []
    for path in files:
        logger.info("Reading %s", path)
        df = pd.read_csv(path)
        frames.append(df)

    if not frames:
        logger.warning("No trial_features_labeled CSV files found to merge.")
        return pd.DataFrame()

    merged = pd.concat(frames, axis=0, ignore_index=True)
    return merged


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "processed"
    output_path = processed_dir / "all_trial_features_labeled.csv"

    logger.info("Project root: %s", project_root)
    logger.info("Processed dir: %s", processed_dir)

    files = find_trial_feature_files(processed_dir)
    if not files:
        logger.error("No P*_trial_features_labeled.csv files found under %s", processed_dir)
        return

    logger.info("Found %d files to merge.", len(files))
    for f in files:
        logger.info(" - %s", f.name)

    merged = merge_trial_features(files)
    if merged.empty:
        logger.error("Merged DataFrame is empty; no output written.")
        return

    logger.info("Merged rows: %d, columns: %d", len(merged), len(merged.columns))

    # Write combined table; this does NOT touch any input files.
    merged.to_csv(output_path, index=False)
    logger.info("Wrote merged trial features to %s", output_path)


if __name__ == "__main__":
    main()


