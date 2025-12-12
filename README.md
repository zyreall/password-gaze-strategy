# Password Gaze Strategy

Inferring password creation strategies from eye gaze data and providing real-time,
privacy-preserving feedback to help users create stronger passwords.

## Key Idea
We do **not** store real password strings. We infer *strategy signals* from:
- gaze dynamics (fixations, saccades, dwell time, AOI transitions)
- process metadata (timing, backspace counts, character-type stats)

## Repository Structure
- `docs/` experiment protocol, data dictionary, ethics & GDPR
- `data/raw/` (ignored) raw gaze/event logs (NEVER commit)
- `data/interim/` intermediate tables (ignored by default)
- `data/processed/` model-ready datasets (ignored by default)
- `src/` ingestion, feature extraction, modeling, realtime inference
- `tests/` automated tests
- `notebooks/` exploratory analysis

## Setup
### Option A: pip
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
pip install pytest
