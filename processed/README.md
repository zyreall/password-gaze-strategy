Rule-based gaze strategy labels
================================

This directory contains **trial-level gaze features** and **rule-based strategy labels**
derived from the raw P*.xlsx gaze recordings.

Key properties:

- All labels are computed by **transparent, deterministic rules** using z-scored
  combinations of dispersion, saccade ratios, gaze event durations, and pupil signals.
- No machine-learning model is trained for these labels; they are fully
  auditable from the formulas described in the corresponding `*_audit.md` reports
  under `processed/reports/`.
- Raw Excel files under `data/raw/Raw Data/` (and any `raw/` directory) are never
  modified; this pipeline only **reads** them and writes new artifacts here.


