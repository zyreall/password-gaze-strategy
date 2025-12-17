"""Diagnostics for joining password data with gaze-based trial features.

Goal
-----
Determine whether password datasets can be reliably joined to
`processed/all_trial_features_labeled.csv` at the trial level.

Hard rules:
- Do NOT modify any raw data or labels.
- Use only `processed/all_trial_features_labeled.csv` for gaze features.
- Do not guess join keys. If no one-to-one mapping with an acceptable
  (here: perfect) match rate is found, stop and report the diagnostics.

Datasets
--------
- Gaze features:
    - processed/all_trial_features_labeled.csv

- Password-related:
    - data/raw/Passwords/final_passwords stage 1.xlsx
    - data/raw/Passwords/Block 1 Password Strength Detection (Responses) - Form Responses 1.csv
    - data/raw/Passwords/Block 2 Password Strength Detection (Responses) - Form Responses 1.csv

Outputs
-------
- processed/password_features/join_diagnostics.md
- processed/password_features/join_key_candidates.csv
- processed/password_features/join_preview.csv  (only if a one-to-one
  join is successful; never includes raw password columns)
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


RANDOM_STATE = 42


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GAZE_PATH = os.path.join(BASE_DIR, "processed", "all_trial_features_labeled.csv")
PASSWORD_DIR = os.path.join(BASE_DIR, "data", "raw", "Passwords")

PASSWORD_FILES: Dict[str, str] = {
    "final_passwords": "final_passwords stage 1.xlsx",
    "block1_form": "Block 1 Password Strength Detection (Responses) - Form Responses 1.csv",
    "block2_form": "Block 2 Password Strength Detection (Responses) - Form Responses 1.csv",
}


def ensure_output_dirs() -> str:
    """Ensure `processed/password_features/` exists and return its path."""
    out_dir = os.path.join(BASE_DIR, "processed", "password_features")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def load_gaze_dataset() -> pd.DataFrame:
    """Load trial-level gaze features dataset."""
    if not os.path.exists(GAZE_PATH):
        raise FileNotFoundError(f"Gaze dataset not found at: {GAZE_PATH}")
    df = pd.read_csv(GAZE_PATH)
    return df


def load_password_dataset(short_name: str) -> Optional[pd.DataFrame]:
    """Load a password-related dataset by its short name."""
    filename = PASSWORD_FILES[short_name]
    path = os.path.join(PASSWORD_DIR, filename)
    if not os.path.exists(path):
        return None

    if filename.lower().endswith(".xlsx"):
        # Avoid pandas' strict openpyxl version requirement by reading
        # the workbook via openpyxl directly.
        try:
            import openpyxl  # type: ignore
        except ImportError as exc:  # pragma: no cover - environment specific
            raise ImportError(
                "openpyxl is required to read Excel password file "
                f"but could not be imported: {exc}"
            )

        wb = openpyxl.load_workbook(path, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            return pd.DataFrame()
        header = rows[0]
        data_rows = rows[1:]
        df = pd.DataFrame(data_rows, columns=header)
    else:
        df = pd.read_csv(path)
    return df


def normalize_column_name(col: str) -> str:
    """Normalize column name for fuzzy matching."""
    return col.replace("_", " ").strip().lower()


def find_candidate_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Identify candidate key columns in a dataset.

    Candidate roles (case-insensitive, allow spaces/underscores):
    - participant: participant, participant name, user, subject, id
    - recording: recording name, recording, session, trial
    - module/block: module, block, project name
    - time: timestamp, date, start time, submit time
    """
    roles: Dict[str, List[str]] = {
        "participant": [],
        "recording": [],
        "module": [],
        "time": [],
        "trial_id": [],
    }

    participant_tokens = ["participant", "participant name", "user", "subject", "id"]
    recording_tokens = ["recording name", "recording", "session", "trial"]
    module_tokens = ["module", "block", "project name"]
    time_tokens = ["timestamp", "date", "start time", "submit time"]

    for col in df.columns:
        norm = normalize_column_name(col)
        if norm == "trial id" or norm == "trial_id":
            roles["trial_id"].append(col)
        if any(tok in norm for tok in participant_tokens):
            roles["participant"].append(col)
        if any(tok in norm for tok in recording_tokens):
            roles["recording"].append(col)
        if any(tok in norm for tok in module_tokens):
            roles["module"].append(col)
        if any(tok in norm for tok in time_tokens):
            roles["time"].append(col)

    return roles


def choose_best_candidate(df: pd.DataFrame, cols: List[str]) -> Optional[str]:
    """Choose the candidate column with the fewest missing values."""
    if not cols:
        return None
    best_col = None
    best_non_null = -1
    for col in cols:
        non_null = df[col].notna().sum()
        if non_null > best_non_null:
            best_non_null = non_null
            best_col = col
    return best_col


def build_trial_id_from_parts(
    df: pd.DataFrame,
    participant_col: str,
    recording_col: str,
) -> pd.Series:
    """Build a composite trial_id: participant + '__' + recording."""
    part = df[participant_col].astype(str).str.strip()
    rec = df[recording_col].astype(str).str.strip()
    return part + "__" + rec


def diagnostics_for_join(
    gaze_keys: pd.Series,
    pwd_keys: pd.Series,
) -> Dict[str, object]:
    """Compute join diagnostics for a pair of key series."""
    gaze_unique = gaze_keys.dropna().astype(str)
    pwd_unique = pwd_keys.dropna().astype(str)

    gaze_counts = gaze_unique.value_counts()
    pwd_counts = pwd_unique.value_counts()

    gaze_ids = set(gaze_counts.index)
    pwd_ids = set(pwd_counts.index)

    matched = gaze_ids & pwd_ids
    unmatched_gaze = gaze_ids - pwd_ids
    unmatched_pwd = pwd_ids - gaze_ids

    dup_gaze = gaze_counts[gaze_counts > 1]
    dup_pwd = pwd_counts[pwd_counts > 1]

    diagnostics = {
        "n_gaze_unique": len(gaze_ids),
        "n_pwd_unique": len(pwd_ids),
        "n_matched": len(matched),
        "n_unmatched_gaze": len(unmatched_gaze),
        "n_unmatched_pwd": len(unmatched_pwd),
        "duplicate_gaze_keys": dup_gaze.to_dict(),
        "duplicate_pwd_keys": dup_pwd.to_dict(),
        "all_gaze_matched": len(unmatched_gaze) == 0,
        "one_to_one": dup_gaze.empty and dup_pwd.empty,
    }
    return diagnostics


def attempt_join_option_1(
    gaze_df: pd.DataFrame,
    pwd_df: pd.DataFrame,
    gaze_roles: Dict[str, List[str]],
    pwd_roles: Dict[str, List[str]],
) -> Tuple[Optional[pd.DataFrame], Dict[str, object], Optional[str], Optional[str]]:
    """Join option 1: common `trial_id` if present in both."""
    gaze_trial_cols = gaze_roles.get("trial_id", [])
    pwd_trial_cols = pwd_roles.get("trial_id", [])

    if not gaze_trial_cols or not pwd_trial_cols:
        return None, {"used": False, "reason": "No trial_id column in one or both datasets"}, None, None

    gaze_key_col = gaze_trial_cols[0]
    pwd_key_col = pwd_trial_cols[0]

    gaze_keys = gaze_df[gaze_key_col]
    pwd_keys = pwd_df[pwd_key_col]

    diag = diagnostics_for_join(gaze_keys, pwd_keys)
    diag.update(
        {
            "used": True,
            "key_name": "trial_id",
            "gaze_key_col": gaze_key_col,
            "pwd_key_col": pwd_key_col,
        }
    )

    # Require perfect one-to-one mapping across all gaze trials
    success = diag["all_gaze_matched"] and diag["one_to_one"]
    if not success:
        return None, diag, gaze_key_col, pwd_key_col

    merged = gaze_df.merge(
        pwd_df,
        left_on=gaze_key_col,
        right_on=pwd_key_col,
        how="inner",
        suffixes=("_gaze", "_pwd"),
    )
    return merged, diag, gaze_key_col, pwd_key_col


def attempt_join_option_2(
    gaze_df: pd.DataFrame,
    pwd_df: pd.DataFrame,
    gaze_roles: Dict[str, List[str]],
    pwd_roles: Dict[str, List[str]],
) -> Tuple[Optional[pd.DataFrame], Dict[str, object], Optional[str], Optional[str]]:
    """Join option 2: composite key participant + '__' + recording."""
    gaze_part_col = choose_best_candidate(gaze_df, gaze_roles.get("participant", []))
    gaze_rec_col = choose_best_candidate(gaze_df, gaze_roles.get("recording", []))
    pwd_part_col = choose_best_candidate(pwd_df, pwd_roles.get("participant", []))
    pwd_rec_col = choose_best_candidate(pwd_df, pwd_roles.get("recording", []))

    if not all([gaze_part_col, gaze_rec_col, pwd_part_col, pwd_rec_col]):
        return None, {
            "used": False,
            "reason": "Missing participant/recording columns in one or both datasets",
        }, None, None

    gaze_keys = build_trial_id_from_parts(gaze_df, gaze_part_col, gaze_rec_col)
    pwd_keys = build_trial_id_from_parts(pwd_df, pwd_part_col, pwd_rec_col)

    diag = diagnostics_for_join(gaze_keys, pwd_keys)
    diag.update(
        {
            "used": True,
            "key_name": "participant__recording",
            "gaze_participant_col": gaze_part_col,
            "gaze_recording_col": gaze_rec_col,
            "pwd_participant_col": pwd_part_col,
            "pwd_recording_col": pwd_rec_col,
        }
    )

    success = diag["all_gaze_matched"] and diag["one_to_one"]
    if not success:
        return None, diag, gaze_part_col, pwd_part_col

    gaze_tmp = gaze_df.copy()
    pwd_tmp = pwd_df.copy()
    gaze_tmp["_trial_id_join"] = gaze_keys
    pwd_tmp["_trial_id_join"] = pwd_keys

    merged = gaze_tmp.merge(
        pwd_tmp,
        on="_trial_id_join",
        how="inner",
        suffixes=("_gaze", "_pwd"),
    )
    return merged, diag, "_trial_id_join", "_trial_id_join"


def build_join_preview(
    merged: pd.DataFrame,
    key_col: str,
) -> pd.DataFrame:
    """Build a minimal join preview without raw password content.

    Rules:
    - Include `trial_id` column (using provided key_col name).
    - Include gaze label column `strategy_label` if present.
    - Include a small number of non-password metadata columns from the
      password dataset (excluding any column containing 'password').
    """
    cols: List[str] = []
    if key_col in merged.columns:
        cols.append(key_col)
    elif "trial_id" in merged.columns:
        key_col = "trial_id"
        cols.append("trial_id")

    # Strategy label (from gaze)
    for c in merged.columns:
        if c.endswith("strategy_label") or c == "strategy_label":
            if c not in cols:
                cols.append(c)

    # Add a few non-password columns from password side
    pwd_meta_cols: List[str] = []
    for c in merged.columns:
        lc = c.lower()
        if "password" in lc:
            continue
        # Heuristic: columns from password tables often end with '_pwd' or live after merge
        if lc.endswith("_pwd") or ("form" in lc or "response" in lc or "strength" in lc):
            pwd_meta_cols.append(c)

    # Limit to a reasonable number
    pwd_meta_cols = pwd_meta_cols[:5]

    for c in pwd_meta_cols:
        if c not in cols:
            cols.append(c)

    preview = merged[cols].copy()
    # Rename key col to `trial_id` for downstream consistency
    if key_col in preview.columns and key_col != "trial_id":
        preview = preview.rename(columns={key_col: "trial_id"})
    return preview


def main() -> None:
    out_dir = ensure_output_dirs()
    tables_dir = out_dir

    gaze_df = load_gaze_dataset()
    gaze_roles = find_candidate_columns(gaze_df)

    # Collect join key candidate information
    key_rows: List[Dict[str, str]] = []

    def add_key_rows(dataset_name: str, roles: Dict[str, List[str]]) -> None:
        for role, cols in roles.items():
            for col in cols:
                key_rows.append(
                    {
                        "dataset": dataset_name,
                        "role": role,
                        "column_name": col,
                    }
                )

    add_key_rows("gaze_all_trial_features_labeled", gaze_roles)

    diagnostics_lines: List[str] = []
    diagnostics_lines.append("# Join Diagnostics: Gaze ↔ Password Data")
    diagnostics_lines.append("")

    # Summary for gaze dataset
    diagnostics_lines.append("## Gaze dataset: all_trial_features_labeled.csv")
    diagnostics_lines.append(f"- Rows: {len(gaze_df)}")
    diagnostics_lines.append(f"- Columns ({len(gaze_df.columns)}):")
    diagnostics_lines.append(", ".join(f"`{c}`" for c in gaze_df.columns))
    diagnostics_lines.append("")
    diagnostics_lines.append("### Candidate key columns (gaze)")
    for role, cols in gaze_roles.items():
        if cols:
            diagnostics_lines.append(f"- **{role}**: {', '.join(f'`{c}`' for c in cols)}")
    diagnostics_lines.append("")

    # Load password datasets and attempt joins
    merged_success: Optional[pd.DataFrame] = None
    key_used: Optional[str] = None

    for short_name, filename in PASSWORD_FILES.items():
        df = load_password_dataset(short_name)
        if df is None:
            diagnostics_lines.append(f"## Password dataset `{short_name}`: file not found")
            continue

        roles = find_candidate_columns(df)
        add_key_rows(short_name, roles)

        diagnostics_lines.append(f"## Password dataset `{short_name}`")
        diagnostics_lines.append(f"- File: `{filename}`")
        diagnostics_lines.append(f"- Rows: {len(df)}")
        diagnostics_lines.append(f"- Columns ({len(df.columns)}):")
        diagnostics_lines.append(", ".join(f"`{c}`" for c in df.columns))
        diagnostics_lines.append("")

        diagnostics_lines.append(f"### Candidate key columns (`{short_name}`)")
        for role, cols in roles.items():
            if cols:
                diagnostics_lines.append(f"- **{role}**: {', '.join(f'`{c}`' for c in cols)}")
        diagnostics_lines.append("")

        # Show first 5 rows for candidate key columns
        candidate_cols_preview: List[str] = []
        for role, cols in roles.items():
            candidate_cols_preview.extend(cols)
        candidate_cols_preview = list(dict.fromkeys(candidate_cols_preview))  # deduplicate
        if candidate_cols_preview:
            diagnostics_lines.append("#### First 5 rows of candidate key columns")
            diagnostics_lines.append("")
            # Use plain-text table to avoid optional markdown dependencies
            preview_df = df[candidate_cols_preview].head()
            diagnostics_lines.append(preview_df.to_string(index=False))
            diagnostics_lines.append("")

        # Attempt join option 1
        diagnostics_lines.append("### Join Option 1: common `trial_id`")
        merged1, diag1, _, _ = attempt_join_option_1(gaze_df, df, gaze_roles, roles)
        diagnostics_lines.append(f"- Used: {diag1.get('used', False)}")
        if diag1.get("used", False):
            diagnostics_lines.append(
                f"- Gaze key column: `{diag1['gaze_key_col']}`, Password key column: `{diag1['pwd_key_col']}`"
            )
            diagnostics_lines.append(
                f"- Unique trial IDs (gaze/password): {diag1['n_gaze_unique']} / {diag1['n_pwd_unique']}"
            )
            diagnostics_lines.append(f"- Matched trials: {diag1['n_matched']}")
            diagnostics_lines.append(f"- Unmatched gaze trials: {diag1['n_unmatched_gaze']}")
            diagnostics_lines.append(f"- Unmatched password trials: {diag1['n_unmatched_pwd']}")
            diagnostics_lines.append(f"- One-to-one mapping: {diag1['one_to_one']}")
            diagnostics_lines.append(f"- All gaze trials matched: {diag1['all_gaze_matched']}")
        else:
            diagnostics_lines.append(f"- Reason: {diag1.get('reason', 'N/A')}")
        diagnostics_lines.append("")

        if merged1 is not None and merged_success is None:
            merged_success = merged1
            key_used = diag1["gaze_key_col"]

        # Attempt join option 2 (only if option 1 did not already succeed)
        diagnostics_lines.append("### Join Option 2: participant + '__' + recording")
        merged2, diag2, _, _ = attempt_join_option_2(gaze_df, df, gaze_roles, roles)
        diagnostics_lines.append(f"- Used: {diag2.get('used', False)}")
        if diag2.get("used", False):
            diagnostics_lines.append(
                f"- Gaze participant/recording: `{diag2['gaze_participant_col']}` / `{diag2['gaze_recording_col']}`"
            )
            diagnostics_lines.append(
                f"- Password participant/recording: `{diag2['pwd_participant_col']}` / `{diag2['pwd_recording_col']}`"
            )
            diagnostics_lines.append(
                f"- Unique composite IDs (gaze/password): {diag2['n_gaze_unique']} / {diag2['n_pwd_unique']}"
            )
            diagnostics_lines.append(f"- Matched trials: {diag2['n_matched']}")
            diagnostics_lines.append(f"- Unmatched gaze trials: {diag2['n_unmatched_gaze']}")
            diagnostics_lines.append(f"- Unmatched password trials: {diag2['n_unmatched_pwd']}")
            diagnostics_lines.append(f"- One-to-one mapping: {diag2['one_to_one']}")
            diagnostics_lines.append(f"- All gaze trials matched: {diag2['all_gaze_matched']}")
        else:
            diagnostics_lines.append(f"- Reason: {diag2.get('reason', 'N/A')}")
        diagnostics_lines.append("")

        if merged2 is not None and merged_success is None:
            merged_success = merged2
            key_used = "_trial_id_join"

        # Join option 3 (participant + module + time) is intentionally
        # NOT attempted here to avoid overfitting join rules; if needed,
        # this can be implemented explicitly with a clear tolerance policy.
        diagnostics_lines.append(
            "### Join Option 3: participant + module + nearest timestamp (NOT attempted)"
        )
        diagnostics_lines.append(
            "- Skipped by design to avoid introducing heuristic joins without explicit specification."
        )
        diagnostics_lines.append("")

    # Save join key candidates
    if key_rows:
        key_df = pd.DataFrame(key_rows, columns=["dataset", "role", "column_name"])
        key_path = os.path.join(tables_dir, "join_key_candidates.csv")
        key_df.to_csv(key_path, index=False)
    else:
        key_path = None

    # Save diagnostics markdown
    diag_path = os.path.join(out_dir, "join_diagnostics.md")
    with open(diag_path, "w", encoding="utf-8") as f:
        f.write("\n".join(diagnostics_lines))

    # Join preview (only if we have a successful, one-to-one join that matches all gaze trials)
    preview_path = None
    if merged_success is not None and key_used is not None:
        preview_df = build_join_preview(merged_success, key_used)
        preview_path = os.path.join(out_dir, "join_preview.csv")
        preview_df.to_csv(preview_path, index=False)

    # Console summary
    print("Join diagnostics written to:", diag_path)
    if key_path:
        print("Join key candidates CSV:", key_path)
    else:
        print("Join key candidates CSV: not created (no candidates found)")
    if preview_path:
        print("Join preview CSV (one-to-one join succeeded):", preview_path)
    else:
        print("Join preview CSV: not created (no acceptable one-to-one join found)")


if __name__ == "__main__":
    main()


