#!/usr/bin/env python3
"""
Process raw gaze Excel files into trial-level features with rule-based strategy labels.

Constraints (from specification):
- Never modify files under any raw/ directory.
- Enumerate raw P*.xlsx files and write outputs under processed/ and processed/reports/.
- Trial definition: trial_id = (Participant name, Recording name);
  if Participant name missing/empty, fall back to Recording name only.
- Use column *whitelist* (keep-only) for raw sample-level data.
- Labels must be transparent, rule-based (no model training).
- Pipeline must be deterministic and reproducible.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Whitelist of columns to keep from raw Excel sheets
KEEP_COLUMNS: List[str] = [
    "Recording timestamp",
    "Participant name",
    "Recording name",
    "Event",
    "Event value",
    "Eye movement type",
    "Eye movement type index",
    "Gaze event duration",
    "Gaze point X",
    "Gaze point Y",
    "Fixation point X",
    "Fixation point Y",
    "Validity left",
    "Validity right",
    "Pupil diameter left",
    "Pupil diameter right",
]


def find_raw_files(project_root: Path) -> List[Path]:
    """
    Enumerate raw P*.xlsx files.

    Primary pattern is `raw/P*.xlsx` relative to project root, as specified.
    For this repository, gaze files live under `data/raw/Raw Data/P*.xlsx`,
    so we fall back to that path if the primary pattern is empty.
    """
    candidates: List[Path] = []

    raw_dir = project_root / "raw"
    if raw_dir.is_dir():
        candidates = sorted(raw_dir.glob("P*.xlsx"))

    if not candidates:
        # Repository-specific fallback (does NOT modify raw data)
        fallback_dir = project_root / "data" / "raw" / "Raw Data"
        if fallback_dir.is_dir():
            candidates = sorted(fallback_dir.glob("P*.xlsx"))

    return candidates


def load_raw_file(path: Path) -> pd.DataFrame:
    """
    Load a raw Excel file, concatenating all sheets and adding `source_sheet`.
    """
    logger.info("Loading raw Excel file: %s", path)
    # Read all sheets
    xls = pd.ExcelFile(path)
    all_frames: List[pd.DataFrame] = []

    for sheet_name in xls.sheet_names:
        df_sheet = xls.parse(sheet_name=sheet_name)
        df_sheet["source_sheet"] = sheet_name
        all_frames.append(df_sheet)

    if not all_frames:
        return pd.DataFrame()

    df = pd.concat(all_frames, axis=0, ignore_index=True)

    # Whitelist keep columns; create missing ones as empty
    for col in KEEP_COLUMNS:
        if col not in df.columns:
            # Create empty column (NaN) with float dtype by default
            df[col] = np.nan

    keep_cols_with_source = KEEP_COLUMNS + ["source_sheet"]
    df = df[keep_cols_with_source].copy()

    logger.info(
        "Loaded %d rows, %d columns from %s", len(df), len(df.columns), path.name
    )
    return df


def build_trial_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add trial identifier column based on Participant name and Recording name.

    trial_id:
        - if Participant name present and non-empty:
              f"{Participant name}||{Recording name}"
        - else:
              f"{Recording name}"
    """
    df = df.copy()

    # Ensure columns exist (they should, due to KEEP_COLUMNS)
    for col in ["Participant name", "Recording name"]:
        if col not in df.columns:
            df[col] = np.nan

    participant = df["Participant name"].astype("string")
    recording = df["Recording name"].astype("string")
    has_participant = participant.notna() & (participant.str.len() > 0)

    trial_id = np.where(
        has_participant,
        participant + "||" + recording,
        recording,
    )
    df["trial_id"] = trial_id

    return df


def compute_trial_level_features(df: pd.DataFrame, source_file: str) -> pd.DataFrame:
    """
    Aggregate sample-level gaze data into trial-level features for a single file.
    """
    if df.empty:
        return pd.DataFrame()

    df = build_trial_id_columns(df)

    groups = df.groupby("trial_id", dropna=False)
    records: List[Dict] = []

    for trial_id, g in groups:
        rec: Dict = {
            "trial_id": trial_id,
            "source_file": source_file,
        }

        # Use first non-null participant / recording as reference (auditable)
        participant_name = g["Participant name"].dropna().astype(str)
        recording_name = g["Recording name"].dropna().astype(str)
        rec["participant_name"] = participant_name.iloc[0] if len(participant_name) else ""
        rec["recording_name"] = recording_name.iloc[0] if len(recording_name) else ""

        n_rows = len(g)
        rec["n_rows"] = int(n_rows)

        # Validity ratios
        if "Validity left" in g.columns:
            valid_left = g["Validity left"].astype(str).str.lower() == "valid"
            rec["valid_left_ratio"] = float(valid_left.mean()) if n_rows > 0 else 0.0
        else:
            rec["valid_left_ratio"] = 0.0

        if "Validity right" in g.columns:
            valid_right = g["Validity right"].astype(str).str.lower() == "valid"
            rec["valid_right_ratio"] = float(valid_right.mean()) if n_rows > 0 else 0.0
        else:
            rec["valid_right_ratio"] = 0.0

        # Eye movement type based counts / ratios
        if "Eye movement type" in g.columns:
            em = g["Eye movement type"].astype(str).str.lower()
            fix_mask = em.str.contains("fixation", na=False)
            sac_mask = em.str.contains("saccade", na=False)

            fixation_count = int(fix_mask.sum())
            saccade_count = int(sac_mask.sum())

            rec["fixation_count"] = fixation_count
            rec["saccade_count"] = saccade_count
            rec["fixation_ratio"] = float(fixation_count / n_rows) if n_rows > 0 else 0.0
            rec["saccade_ratio"] = float(saccade_count / n_rows) if n_rows > 0 else 0.0
        else:
            rec["fixation_count"] = 0
            rec["saccade_count"] = 0
            rec["fixation_ratio"] = 0.0
            rec["saccade_ratio"] = 0.0

        # Gaze event duration statistics
        if "Gaze event duration" in g.columns:
            ged = pd.to_numeric(g["Gaze event duration"], errors="coerce")
            rec["gaze_event_duration_mean"] = float(ged.mean()) if ged.notna().any() else 0.0
            rec["gaze_event_duration_std"] = float(ged.std()) if ged.notna().any() else 0.0
        else:
            rec["gaze_event_duration_mean"] = 0.0
            rec["gaze_event_duration_std"] = 0.0

        # Gaze dispersion: std(Gaze point X) + std(Gaze point Y)
        if "Gaze point X" in g.columns and "Gaze point Y" in g.columns:
            gx = pd.to_numeric(g["Gaze point X"], errors="coerce")
            gy = pd.to_numeric(g["Gaze point Y"], errors="coerce")
            std_gx = float(gx.std()) if gx.notna().any() else 0.0
            std_gy = float(gy.std()) if gy.notna().any() else 0.0
            rec["gaze_dispersion"] = std_gx + std_gy
        else:
            rec["gaze_dispersion"] = 0.0

        # Fixation dispersion: std(Fixation point X) + std(Fixation point Y)
        if "Fixation point X" in g.columns and "Fixation point Y" in g.columns:
            fx = pd.to_numeric(g["Fixation point X"], errors="coerce")
            fy = pd.to_numeric(g["Fixation point Y"], errors="coerce")
            std_fx = float(fx.std()) if fx.notna().any() else 0.0
            std_fy = float(fy.std()) if fy.notna().any() else 0.0
            rec["fixation_dispersion"] = std_fx + std_fy
        else:
            rec["fixation_dispersion"] = 0.0

        # Pupil metrics: per-row mean of available eyes, then trial-level mean/std
        pupil_cols: List[pd.Series] = []
        if "Pupil diameter left" in g.columns:
            pupil_cols.append(pd.to_numeric(g["Pupil diameter left"], errors="coerce"))
        if "Pupil diameter right" in g.columns:
            pupil_cols.append(pd.to_numeric(g["Pupil diameter right"], errors="coerce"))

        if pupil_cols:
            pupil_mat = pd.concat(pupil_cols, axis=1)
            row_means = pupil_mat.mean(axis=1, skipna=True)
            row_means = row_means.dropna()
            if not row_means.empty:
                rec["pupil_mean"] = float(row_means.mean())
                rec["pupil_std"] = float(row_means.std())
            else:
                rec["pupil_mean"] = 0.0
                rec["pupil_std"] = 0.0
        else:
            rec["pupil_mean"] = 0.0
            rec["pupil_std"] = 0.0

        records.append(rec)

    trials_df = pd.DataFrame.from_records(records)
    return trials_df


def add_rule_based_labels(trials_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 4 rule-based strategy scores (z-scored features) and derive label via argmax.

    focused_score     = -z(gaze_dispersion) - z(saccade_ratio) + z(gaze_event_duration_mean)
    exploratory_score =  z(gaze_dispersion) + z(saccade_ratio) - z(gaze_event_duration_mean)
    effortful_score   =  z(gaze_event_duration_mean) + z(pupil_mean)
    hesitant_score    =  z(gaze_event_duration_std) + z(pupil_std)
    """
    if trials_df.empty:
        return trials_df

    df = trials_df.copy()

    def zscore(series: pd.Series) -> pd.Series:
        s = pd.to_numeric(series, errors="coerce")
        mean = s.mean()
        std = s.std()
        if std == 0 or np.isnan(std):
            return pd.Series(0.0, index=s.index)
        return (s - mean) / std

    z_gaze_disp = zscore(df["gaze_dispersion"])
    z_saccade_ratio = zscore(df["saccade_ratio"])
    z_gaze_dur_mean = zscore(df["gaze_event_duration_mean"])
    z_gaze_dur_std = zscore(df["gaze_event_duration_std"])
    z_pupil_mean = zscore(df["pupil_mean"])
    z_pupil_std = zscore(df["pupil_std"])

    df["focused_score"] = -z_gaze_disp - z_saccade_ratio + z_gaze_dur_mean
    df["exploratory_score"] = z_gaze_disp + z_saccade_ratio - z_gaze_dur_mean
    df["effortful_score"] = z_gaze_dur_mean + z_pupil_mean
    df["hesitant_score"] = z_gaze_dur_std + z_pupil_std

    score_cols = [
        "focused_score",
        "exploratory_score",
        "effortful_score",
        "hesitant_score",
    ]
    scores = df[score_cols].to_numpy()
    label_names = np.array(
        ["focused", "exploratory", "effortful", "hesitant"], dtype=object
    )
    argmax_idx = np.argmax(scores, axis=1)
    df["strategy_label"] = label_names[argmax_idx]

    return df


def compute_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute missingness statistics for kept columns.
    """
    rows = []
    n = len(df)
    for col in KEEP_COLUMNS:
        if col in df.columns:
            missing_rate = float(df[col].isna().mean()) if n > 0 else 0.0
            dtype_str = str(df[col].dtype)
        else:
            missing_rate = 1.0
            dtype_str = "missing"
        rows.append(
            {
                "column": col,
                "dtype": dtype_str,
                "missing_rate": missing_rate,
            }
        )
    return pd.DataFrame(rows)


def write_reports_for_file(
    project_root: Path,
    stem: str,
    raw_df: pd.DataFrame,
    trials_df_labeled: pd.DataFrame,
) -> Tuple[Path, Path, Path, Path]:
    """
    Write all required outputs for a single raw file.
    """
    processed_dir = project_root / "processed"
    reports_dir = processed_dir / "reports"
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    trial_csv = processed_dir / f"{stem}_trial_features_labeled.csv"
    audit_md = reports_dir / f"{stem}_audit.md"
    columns_csv = reports_dir / f"{stem}_columns.csv"
    label_counts_csv = reports_dir / f"{stem}_label_counts.csv"

    # Trial-level features with labels
    trials_df_labeled.to_csv(trial_csv, index=False)

    # Column summary (whitelist-based)
    cols_df = compute_missingness(raw_df)
    cols_df.to_csv(columns_csv, index=False)

    # Label distribution
    label_counts = (
        trials_df_labeled["strategy_label"].value_counts().reset_index()
        if not trials_df_labeled.empty
        else pd.DataFrame(columns=["strategy_label", "count"])
    )
    if not label_counts.empty:
        label_counts.columns = ["strategy_label", "count"]
    label_counts.to_csv(label_counts_csv, index=False)

    # Audit markdown
    with audit_md.open("w", encoding="utf-8") as f:
        f.write(f"# Audit report for {stem}\n\n")
        f.write("## Source\n\n")
        f.write(f"- Raw file stem: `{stem}`\n")
        f.write(f"- Raw rows: {len(raw_df)}\n")
        f.write(f"- Trials (unique `trial_id`): {trials_df_labeled['trial_id'].nunique()}\n\n")

        f.write("## Kept columns (whitelist)\n\n")
        f.write(", ".join(KEEP_COLUMNS) + "\n\n")

        f.write("## Missingness (per kept column)\n\n")
        f.write(cols_df.to_markdown(index=False) + "\n\n")

        f.write("## Strategy label distribution\n\n")
        if label_counts.empty:
            f.write("_No trials / labels generated._\n\n")
        else:
            f.write(label_counts.to_markdown(index=False) + "\n\n")

        f.write("## Trial-level feature schema\n\n")
        feature_cols = list(trials_df_labeled.columns)
        f.write("Columns in trial-level CSV:\n\n")
        for col in feature_cols:
            f.write(f"- {col}\n")
        f.write("\n")

        f.write(
            "Labels are derived **purely by rule-based z-scored combinations** of\n"
            "`gaze_dispersion`, `saccade_ratio`, `gaze_event_duration_mean`,\n"
            "`gaze_event_duration_std`, `pupil_mean`, and `pupil_std`.\n"
        )

    return trial_csv, audit_md, columns_csv, label_counts_csv


def process_single_file(project_root: Path, path: Path) -> Dict[str, Path]:
    """
    Process a single raw P*.xlsx file end-to-end.
    """
    raw_df = load_raw_file(path)
    trials_df = compute_trial_level_features(raw_df, source_file=path.name)
    trials_df_labeled = add_rule_based_labels(trials_df)

    stem = path.stem  # e.g., "P1"
    trial_csv, audit_md, columns_csv, label_counts_csv = write_reports_for_file(
        project_root, stem, raw_df, trials_df_labeled
    )

    logger.info(
        "Finished %s: %d trials -> %s",
        path.name,
        len(trials_df_labeled),
        trial_csv,
    )

    return {
        "trial_csv": trial_csv,
        "audit_md": audit_md,
        "columns_csv": columns_csv,
        "label_counts_csv": label_counts_csv,
    }


def main() -> None:
    """
    Entry point: process all available P*.xlsx files.
    """
    project_root = Path(__file__).resolve().parents[1]
    logger.info("Project root: %s", project_root)

    raw_files = find_raw_files(project_root)
    if not raw_files:
        logger.error("No raw P*.xlsx files found under raw/ or data/raw/Raw Data/")
        return

    logger.info("Found %d raw files", len(raw_files))

    all_outputs: Dict[str, Dict[str, Path]] = {}
    for path in raw_files:
        outputs = process_single_file(project_root, path)
        all_outputs[path.stem] = outputs

    # Log feature schema for reproducibility (take from first processed file)
    any_trial_csv = next(iter(all_outputs.values()))["trial_csv"]
    trials_df = pd.read_csv(any_trial_csv)
    logger.info("Trial-level feature schema (columns):")
    for col in trials_df.columns:
        logger.info(" - %s", col)

    print("\n" + "=" * 80)
    print("PROCESSING SUMMARY")
    print("=" * 80)
    for stem, paths in all_outputs.items():
        print(f"\nFile: {stem}")
        print(f"  Trial features: {paths['trial_csv']}")
        print(f"  Audit report:   {paths['audit_md']}")
        print(f"  Columns report: {paths['columns_csv']}")
        print(f"  Label counts:   {paths['label_counts_csv']}")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()


