# Password Creation Strategy Inference from Gaze Behavior

**Version 1.0** — System Freeze for User Study Preparation

---

## 1. Project Overview

This project investigates whether password creation strategies can be inferred from gaze behavior patterns during password entry, without analyzing password content. The system employs unsupervised machine learning (KMeans clustering) on gaze-derived features to discover distinct behavioral strategies, then maps these strategies to self-reported password strength outcomes. **The system does not analyze, store, or process plaintext password content.** All inference is based exclusively on aggregated gaze metrics (fixation patterns, saccade characteristics, pupil measurements, and gaze dispersion), ensuring privacy-by-design through behavioral inference rather than content analysis. The goal is to enable real-time, privacy-preserving feedback about password creation strategies that may correlate with password strength, potentially informing future interventions for improving password security practices.

---

## 2. System Pipeline

The system follows a four-stage pipeline:

1. **Gaze Signal Collection**: Raw eye-tracking data is collected during password creation sessions, capturing fixations, saccades, pupil size, and gaze validity.

2. **Feature Extraction**: Trial-level features are aggregated from raw gaze samples, including:
   - Fixation metrics (mean/median/std duration, dispersion)
   - Saccade characteristics (mean duration)
   - Gaze dispersion and validity ratios
   - Pupil measurements (mean, variance)
   - Missing data rates

3. **Strategy Discovery**: Unsupervised KMeans clustering (k=2) identifies distinct gaze-based behavioral strategies. The term "strategy" here refers to attentional and behavioral patterns—specifically, how users visually explore and attend to the password creation interface, rather than the semantic content of passwords themselves.

4. **Strategy-to-Outcome Mapping**: Statistical analysis (non-parametric tests) examines associations between discovered strategies and self-reported password strength ratings.

5. **Real-Time UI Feedback**: A browser-based demo allows simulated gaze input and provides real-time strategy predictions using pre-trained KMeans parameters.

```
Gaze Signals → Feature Extraction → KMeans Clustering → Strategy Discovery
                                                              ↓
                                                      Outcome Mapping
                                                              ↓
                                                      UI Feedback
```

## Reproducible Preprocessing Pipeline

Raw gaze recordings are stored locally under `data/raw/` and are not committed
to the repository due to privacy considerations.

All preprocessing steps—from sample-level gaze signals to trial-level
aggregated features—are implemented as a fully reproducible, end-to-end
pipeline.

The complete preprocessing pipeline can be executed with a single command:

```bash
python -m src.pipeline.preprocess_all \
  --raw_dir data/raw \
  --out_csv data/processed/trials_processed.csv \
  --manifest outputs/reports/preprocess_manifest.json


---

## 3. Data Description

### 3.1 Gaze Data

The system uses trial-level gaze features aggregated from raw eye-tracking samples. Each trial corresponds to one password creation session. Features include:

- **Fixation metrics**: Mean, median, and standard deviation of fixation durations; fixation dispersion (spatial spread)
- **Saccade metrics**: Mean saccade duration
- **Gaze dispersion**: Overall spatial spread of gaze points
- **Pupil measurements**: Mean and variance of pupil size
- **Validity ratios**: Proportion of valid gaze samples (left eye, right eye, combined)
- **Missing data rates**: Rates of missing data for gaze x/y coordinates and event durations

All features are aggregated at the trial level, meaning each row in the processed dataset represents one complete password creation session. Participant identifiers are preserved for within-participant analysis but are excluded from clustering features.

### 3.2 Password-Related Data (Outcome Only)

The system uses self-reported password strength ratings as outcome variables for mapping strategies to password quality. These ratings are collected via post-creation surveys and represent participants' subjective assessments of password strength.

**Critical privacy constraint**: No plaintext passwords are used, stored, or processed at any stage of the pipeline. The system operates entirely on:
- Aggregated gaze features (behavioral signals)
- Self-reported strength ratings (outcome labels)
- Participant metadata (IDs, block numbers, match methods)

Password strings themselves are never accessed, analyzed, or transmitted. The password input field in the UI demo is included only for user context and is not read or processed by the inference model.

---

## 4. Models and Methods

### 4.1 Strategy Discovery

**Unsupervised Learning Rationale**: KMeans clustering is used because password creation strategies are not directly observable or labeled. Unsupervised discovery allows the system to identify naturally occurring patterns in gaze behavior without requiring predefined strategy categories or labeled training data.

**Feature Preprocessing**:
1. **Feature Selection**: Only gaze-derived features are included. Metadata columns (trial_id, participant_id, block, match_method) and label columns (strength_rating, y_label) are explicitly excluded to prevent information leakage.
2. **Zero-Variance Removal**: Features with zero variance across trials are dropped.
3. **Missing Value Imputation**: Missing values are imputed using median imputation per feature.
4. **Standardization**: Features are z-score normalized (mean=0, std=1) to ensure equal weighting in distance calculations.

**Clustering Configuration**:
- Algorithm: KMeans
- Number of clusters: k=2
- Random state: 42 (for reproducibility)
- Initializations: n_init=50

**Discovered Strategies**:
The clustering identifies two distinct gaze-based strategies:

- **Focused/Stable Strategy (Cluster 1)**: Characterized by higher gaze tracking quality, longer fixation durations, tighter gaze dispersion, and larger pupil size. Suggests more focused, deliberate visual attention during password creation.

- **Exploratory/Unstable Strategy (Cluster 0)**: Characterized by wider gaze dispersion, lower tracking quality, shorter fixations, and smaller pupil size. Suggests more exploratory visual search patterns.

These strategies are interpreted as behavioral/attentional patterns rather than content-based categories.

### 4.2 Strategy-to-Outcome Mapping

The relationship between discovered strategies and password strength outcomes is analyzed using statistical methods, not machine learning training:

- **Descriptive Statistics**: Mean, median, and standard deviation of strength ratings per strategy cluster
- **Non-Parametric Testing**: Mann-Whitney U test (two-sided) for comparing strength ratings between clusters
- **Effect Size**: Rank-biserial correlation and Cliff's delta are computed to quantify effect magnitude
- **Robustness Checks**: Participant-level aggregation is used to verify consistency of effects
- **Visualization**: Boxplots compare strength rating distributions across clusters

This analysis is correlational and does not establish causality. Results are interpreted with appropriate caveats regarding small sample sizes and cluster imbalance.

---

## 5. Real-Time UI Demo

**Location**: `ui/index.html`

The UI demo provides a browser-based interface for exploring gaze-based strategy inference in real time. The demo simulates gaze input via interactive sliders and performs client-side inference using pre-trained KMeans parameters.

**Input Controls**:
- **Gaze Valid Ratio** (0.0 to 1.0): Simulates the proportion of valid gaze samples
- **Fixation Std Duration** (0 to 1500 ms): Simulates variability in fixation durations
- **Gaze Dispersion** (0 to 150): Simulates spatial spread of gaze points
- **Pupil Mean** (2.0 to 5.0): Simulates average pupil size

For features not exposed via sliders, default values are set to the dataset mean (z=0 after standardization).

**Model Loading**:
KMeans parameters are loaded from `ui/model/kmeans_params.json`, which contains:
- Feature names and order
- Scaler mean and standard deviation for each feature
- Cluster centers in standardized space

**Output**:
- **Strategy Label**: "Focused / Stable" or "Exploratory / Unstable"
- **Cluster ID**: Numeric cluster assignment (0 or 1)
- **Feedback Suggestions**: 2-3 bullet points with recommendations based on the predicted strategy

**Usage Instructions**:

1. **Option A (Recommended)**: Use a local HTTP server:
   ```bash
   cd ui
   python3 -m http.server 8000
   # Open http://localhost:8000 in your browser
   ```

2. **Option B**: Open `ui/index.html` directly in a browser (some browsers may block JSON loading due to CORS; use Option A if this occurs)

The demo performs all inference client-side using JavaScript. No backend server or network requests are required for prediction (only for initial model loading).

**Privacy Note**: The password input field in the UI is for user context only. The password value is never read, stored, or transmitted. All inference is based solely on the simulated gaze slider values.

---

## 6. Privacy, Ethics, and GDPR Considerations (Technical)

This section describes the technical privacy measures implemented in the system. It is a technical description of implemented safeguards, not a statement of final ethics approval or GDPR compliance certification.

**Privacy Safeguards**:

- **No Password Content Processing**: The system never accesses, stores, or analyzes plaintext passwords. Password strings are excluded from all data processing pipelines.

- **Gaze Data Anonymization**: Participant identifiers are preserved only for within-participant analysis but are excluded from clustering features. Raw gaze data is aggregated to trial-level features before analysis.

- **Local Inference**: The UI demo performs all inference client-side in the browser. No password or gaze data is transmitted to external servers or cloud services.

- **Input Field Safety**: The password input field in the UI demo is not read by the JavaScript inference code. Users can type passwords safely without risk of content analysis.

- **Feature-Level Analysis Only**: All analysis operates on aggregated behavioral features (fixation durations, dispersion, etc.), not on raw gaze coordinates or password content.

- **No Persistent Storage**: The UI demo does not store predictions, passwords, or gaze values in browser storage or cookies.

**Limitations and Caveats**:

- This system is designed for research purposes and is not intended for production deployment without additional security and privacy audits.

- The privacy measures described here are technical safeguards, not legal or ethical compliance guarantees. Formal ethics review and GDPR compliance assessment are separate processes that must be completed before any user study.

- The system does not guarantee that gaze patterns cannot be reverse-engineered to infer password characteristics; it is designed to avoid such inference, but this is not a security guarantee.

---

## 7. Project Status and Next Steps

**Current Status**: Version 1.0 — System Freeze

The system is frozen at version 1.0 as a stable baseline for user study preparation. All components are functional:
- Gaze feature extraction pipeline
- KMeans clustering for strategy discovery
- Strategy-to-outcome mapping analysis
- Real-time UI demo with client-side inference

**Next Planned Phases**:

1. **Sensor Feasibility Assessment**: Evaluate the practical feasibility of collecting gaze data during password creation in real-world or controlled settings, including hardware requirements, calibration procedures, and data quality considerations.

2. **Controlled User Study**: Design and conduct a controlled experiment comparing:
   - **Intervention condition**: Real-time gaze-based strategy feedback with AI-generated nudges
   - **Control condition**: Standard password creation without feedback
   
   Primary outcomes may include password strength, user satisfaction, and behavioral change measures.

3. **Formal Ethics Reflection**: Complete comprehensive ethics review addressing:
   - Informed consent procedures
   - Data retention and deletion policies
   - Participant rights and data access requests
   - Risk assessment and mitigation strategies
   - GDPR compliance verification (if applicable)

**Repository Structure**:

```
password-gaze-strategy/
├── data/
│   ├── raw/              # Raw gaze data (anonymized, not committed)
│   └── processed/        # Aggregated trial-level features
├── src/
│   ├── ingest/           # Data ingestion scripts
│   ├── features/         # Feature extraction functions
│   ├── pipeline/         # Reproducible preprocessing pipeline
│   ├── labels/           # Label generation scripts
│   ├── models/           # Clustering models
│   ├── analysis/         # Statistical analysis scripts
│   └── ui/               # UI utilities (model export)
├── ui/
│   ├── index.html        # Real-time UI demo
│   └── model/            # Pre-trained KMeans parameters
└── outputs/
    ├── reports/          # Analysis reports (Markdown) and manifests
    └── figures/          # Visualizations
```

---

## 8. Reproducible Preprocessing Pipeline

The preprocessing pipeline provides a single entrypoint for converting raw gaze data into trial-level features. This ensures reproducibility and traceability of data processing steps.

**What it does**:
- Discovers raw input files in `data/raw/` (primarily `stage1csv.csv`)
- Extracts trial-level features from raw gaze samples
- Drops sensitive columns (password content)
- Produces a deterministic, sorted output CSV
- Generates a manifest JSON with file hashes and schema for reproducibility

**Usage**:

```bash
python -m src.pipeline.preprocess_all \
  --raw_dir data/raw \
  --out_csv data/processed/trials_processed.csv \
  --manifest outputs/reports/preprocess_manifest.json
```

**Outputs**:

- **`data/processed/trials_processed.csv`**: Trial-level features with the following schema:
  - Identifiers: `trial_id`, `participant_id`
  - Gaze features: `gaze_valid_ratio_left`, `gaze_valid_ratio_right`, `gaze_valid_ratio`, `fixation_mean_duration`, `fixation_median_duration`, `fixation_std_duration`, `fixation_dispersion`, `saccade_mean_duration`, `blink_count`, `gaze_dispersion`, `pupil_mean`, `pupil_var`, `gaze_x_missing_rate`, `gaze_y_missing_rate`, `event_duration_missing_rate`
  - Metadata: `sample_count`, `fixation_count`, `saccade_count`, `y_label` (if available)

- **`outputs/reports/preprocess_manifest.json`**: Manifest containing:
  - Timestamp of processing
  - Input file paths, sizes, and SHA256 hashes
  - Output CSV metadata (rows, columns, hash)
  - Complete schema (column names and data types)

**Data Policy**:
- Raw data files are stored locally in `data/raw/` but are **not committed to version control** for privacy and size reasons.
- The pipeline will fail with a clear error message if expected raw files are missing.
- The manifest JSON provides a complete record of what files were processed, enabling reproducibility when raw data is available.

**Determinism**:
- Output rows are sorted by `(participant_id, trial_id)` before saving
- All random operations use `random_state=42` where applicable
- File hashes in the manifest enable verification of input/output integrity

**Dependencies**:

- Python 3.7+
- pandas, numpy, scikit-learn, scipy
- matplotlib (for visualizations)
- Modern web browser with JavaScript enabled (for UI demo)

**Development Dependencies**:

- pytest (for testing)
- jsonschema (optional, for schema validation)

---

## Testing

The project includes a comprehensive test suite for validating preprocessing artifacts, model selection outputs, and end-to-end pipeline functionality.

### Installing Development Dependencies

```bash
# Install dev dependencies (pytest, jsonschema)
python -m pip install -e ".[dev]"

# Or if using requirements file:
python -m pip install -r requirements-dev.txt
```

### Running Tests

**Unit Tests** (fast, <30s):
```bash
python -m pytest -q
```

**Integration Tests** (requires dataset):
```bash
# Enable integration tests (runs end-to-end pipeline)
RUN_INTEGRATION=1 python -m pytest -q tests/test_end_to_end_pipeline.py
```

### Test Coverage

The test suite includes:

1. **Preprocessing Artifacts** (`tests/test_preprocessing_artifacts.py`):
   - Validates `data/processed/trials_processed.csv` exists and has required columns
   - Checks data types and non-empty rows
   - Tests skip gracefully if preprocessing hasn't been run

2. **Model Selection Artifacts** (`tests/test_model_selection_artifacts.py`):
   - Validates model selection report and table exist
   - Checks figure files (PNG) are generated
   - Validates JSON schema for exported models
   - Verifies UI model compatibility

3. **End-to-End Pipeline** (`tests/test_end_to_end_pipeline.py`):
   - Runs full modeling pipeline with minimal config
   - Validates all outputs are created
   - Tests determinism (same inputs → same outputs)
   - Requires `RUN_INTEGRATION=1` environment variable

### Test Behavior

- **Graceful Skipping**: Tests automatically skip if required data files are missing, with clear instructions on how to generate them
- **Fast Execution**: Unit tests complete in <30 seconds
- **No External Dependencies**: Tests do not require web browsers or UI automation
- **Deterministic**: All tests produce consistent results

### Dataset Requirements

Most tests require the processed dataset (`data/processed/trials_processed.csv`). If this file is missing:
- Unit tests will skip with helpful error messages
- Integration tests will skip unless `RUN_INTEGRATION=1` is set
- Instructions are provided for running the preprocessing pipeline

To generate the required dataset:
```bash
python -m src.pipeline.preprocess_all \
  --raw_dir data/raw \
  --out_csv data/processed/trials_processed.csv \
  --manifest outputs/reports/preprocess_manifest.json
```

---

**Contact and Citation**:

This project is part of a research investigation into privacy-preserving behavioral inference for password security. For questions about the technical implementation, please refer to the code comments and inline documentation. For questions about research methodology or ethics, please contact the project investigators.

**Version**: 1.0  
**Last Updated**: December 2024  
**Status**: System Freeze — Ready for User Study Preparation
