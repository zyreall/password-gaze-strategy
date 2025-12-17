#!/usr/bin/env python3
"""
EDA for all_trial_features_labeled.csv

Constraints:
- Read only processed/all_trial_features_labeled.csv.
- Do NOT modify raw data or labels; only compute summaries and plots.
- Use matplotlib only (no seaborn), deterministic output.
- Save PNGs under processed/reports/img/ with fixed filenames.
- If required columns are missing, fail with a clear error.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


REQUIRED_COLUMNS = [
    "strategy_label",
    "fixation_ratio",
    "saccade_ratio",
    "gaze_dispersion",
    "gaze_event_duration_mean",
]

VALIDITY_COLUMNS = ["valid_left_ratio", "valid_right_ratio"]


def validate_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Required columns missing from all_trial_features_labeled.csv: {missing}"
        )


def plot_strategy_label_distribution(
    df: pd.DataFrame, out_path: Path
) -> None:
    counts = df["strategy_label"].value_counts().sort_index()
    labels = counts.index.tolist()
    values = counts.values.tolist()

    plt.figure(figsize=(6, 4))
    x = np.arange(len(labels))
    plt.bar(x, values)
    plt.xticks(x, labels, rotation=0)
    plt.ylabel("Count")
    plt.title("Strategy Label Distribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _boxplot_by_strategy(
    df: pd.DataFrame, col: str, out_path: Path
) -> None:
    labels = sorted(df["strategy_label"].unique())
    data = [df[df["strategy_label"] == lab][col].dropna().values for lab in labels]

    plt.figure(figsize=(7, 4))
    plt.boxplot(data, labels=labels)
    plt.ylabel(col)
    plt.title(f"{col} by Strategy Label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_boxplots(df: pd.DataFrame, img_dir: Path) -> List[Path]:
    col_names = [
        "fixation_ratio",
        "saccade_ratio",
        "gaze_dispersion",
        "gaze_event_duration_mean",
    ]
    paths: List[Path] = []
    file_names = {
        "fixation_ratio": "box_fixation_ratio_by_strategy.png",
        "saccade_ratio": "box_saccade_ratio_by_strategy.png",
        "gaze_dispersion": "box_gaze_dispersion_by_strategy.png",
        "gaze_event_duration_mean": "box_gaze_event_duration_mean_by_strategy.png",
    }
    for col in col_names:
        out_path = img_dir / file_names[col]
        _boxplot_by_strategy(df, col, out_path)
        paths.append(out_path)
    return paths


def plot_corr_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    # Select numeric columns, excluding *_score and identifiers
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    exclude_cols = []
    for c in numeric_df.columns:
        if c.endswith("_score"):
            exclude_cols.append(c)
    identifier_like = {"trial_id", "participant_name", "recording_name", "source_file"}
    exclude_cols.extend([c for c in numeric_df.columns if c in identifier_like])

    numeric_df = numeric_df.drop(columns=list(set(exclude_cols)), errors="ignore")

    if numeric_df.empty or numeric_df.shape[1] < 2:
        logger.warning(
            "Not enough numeric columns for correlation heatmap; skipping."
        )
        return

    corr = numeric_df.corr()
    cols = list(numeric_df.columns)

    plt.figure(figsize=(8, 6))
    im = plt.imshow(corr, cmap="viridis", interpolation="nearest")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(cols)), cols, rotation=45, ha="right")
    plt.yticks(range(len(cols)), cols)
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_validity_histogram(df: pd.DataFrame, out_path: Path) -> bool:
    if not all(c in df.columns for c in VALIDITY_COLUMNS):
        return False
    vals_left = pd.to_numeric(df["valid_left_ratio"], errors="coerce")
    vals_right = pd.to_numeric(df["valid_right_ratio"], errors="coerce")
    mean_valid = (vals_left + vals_right) / 2.0
    mean_valid = mean_valid.dropna()
    if mean_valid.empty:
        logger.warning("No valid values for validity_ratio_hist; skipping.")
        return False

    plt.figure(figsize=(6, 4))
    plt.hist(mean_valid.values, bins=20)
    plt.xlabel("Mean Validity Ratio ((left + right) / 2)")
    plt.ylabel("Count")
    plt.title("Histogram of Mean Validity Ratio")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return True


def write_markdown_summary(
    df: pd.DataFrame,
    label_counts: pd.Series,
    fig_paths: Dict[str, Path],
    md_path: Path,
) -> None:
    md_path.parent.mkdir(parents=True, exist_ok=True)
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# EDA summary for all_trial_features_labeled\n\n")
        f.write(f"- Number of trials (rows): **{len(df)}**\n\n")

        f.write("## Strategy label counts\n\n")
        f.write("label,count\n")
        for label, cnt in label_counts.sort_index().items():
            f.write(f"{label},{cnt}\n")
        f.write("\n")

        f.write("## Generated figures\n\n")
        for name, path in fig_paths.items():
            rel = path.relative_to(md_path.parent)
            f.write(f"- {name}: `{rel}`\n")
        f.write("\n")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "processed"
    reports_dir = processed_dir / "reports"
    img_dir = reports_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)

    csv_path = processed_dir / "all_trial_features_labeled.csv"
    logger.info("Loading %s", csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"File not found: {csv_path}")

    df = pd.read_csv(csv_path)
    validate_columns(df)

    # Strategy label distribution
    strat_dist_path = img_dir / "strategy_label_distribution.png"
    plot_strategy_label_distribution(df, strat_dist_path)

    # Boxplots
    box_paths = plot_boxplots(df, img_dir)

    # Correlation heatmap
    corr_path = img_dir / "corr_heatmap_features.png"
    plot_corr_heatmap(df, corr_path)

    # Validity histogram (optional)
    validity_path = img_dir / "validity_ratio_hist.png"
    has_validity = plot_validity_histogram(df, validity_path)

    # Label counts
    label_counts = df["strategy_label"].value_counts()

    # Collect figure paths
    fig_paths: Dict[str, Path] = {
        "strategy_label_distribution": strat_dist_path,
        "box_fixation_ratio_by_strategy": img_dir / "box_fixation_ratio_by_strategy.png",
        "box_saccade_ratio_by_strategy": img_dir / "box_saccade_ratio_by_strategy.png",
        "box_gaze_dispersion_by_strategy": img_dir / "box_gaze_dispersion_by_strategy.png",
        "box_gaze_event_duration_mean_by_strategy": img_dir
        / "box_gaze_event_duration_mean_by_strategy.png",
        "corr_heatmap_features": corr_path,
    }
    if has_validity:
        fig_paths["validity_ratio_hist"] = validity_path

    # Markdown summary
    md_path = reports_dir / "eda_all_trials.md"
    write_markdown_summary(df, label_counts, fig_paths, md_path)

    # For convenience when run from CLI, print outputs requested by user
    print("Generated figures:")
    for name, p in fig_paths.items():
        print(f"- {name}: {p}")

    print("\nStrategy label counts:")
    for label, cnt in label_counts.sort_index().items():
        print(f"{label}: {cnt}")


if __name__ == "__main__":
    main()


