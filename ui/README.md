# Password Gaze Strategy Predictor - UI Demo

A frontend demo for predicting password creation strategies based on simulated gaze signals, with full control over all 18 model features.

## How to Use

1. **Start the backend API:**
   ```bash
   uvicorn src.api.main:app --reload --port 8000
   ```

2. **Start the UI server:**
   ```bash
   cd ui
   python3 -m http.server 8080
   ```
   Then open http://localhost:8080 in your browser

3. **Enter a password:**
   - Type a password in the input box (it will be masked)
   - **Note:** The password is never stored or transmitted - it's only used locally in the browser

4. **Adjust gaze features:**
   - **Basic Features (always visible):** 4 key features controlled by sliders
   - **Advanced Features (collapsible):** 14 additional features for full model exploration
   - Use preset buttons to quickly load Cluster 0 or Cluster 1 center values

5. **Predict strategy:**
   - Click the "Predict Strategy" button
   - View the predicted strategy label, cluster ID, and feedback suggestions

## Basic vs Advanced Features

### Basic Features (4 sliders)
The UI always shows these 4 key features for quick exploration:
- **Gaze Valid Ratio**: Proportion of valid gaze samples
- **Fixation Std Duration**: Standard deviation of fixation durations (ms)
- **Gaze Dispersion**: Overall spatial spread of gaze points
- **Pupil Mean**: Mean pupil size

### Advanced Features (14 additional sliders)
Click "Advanced Features" to expand a collapsible panel with the remaining 14 features:
- Sample count, fixation count, saccade count
- Gaze valid ratio (left/right eyes separately)
- Fixation mean/median duration
- Fixation dispersion
- Saccade mean duration
- Blink count
- Pupil variance
- Missing data rates (gaze x/y, event duration)

**Why 18 features are needed:** The KMeans model was trained on all 18 features. While the 4 basic features have high individual importance, the full 18-dimensional feature space is required to accurately explore the model's behavior and achieve different cluster predictions.

## Preset Buttons

Two preset buttons allow you to quickly load feature values corresponding to each cluster center:

- **Preset: Cluster 0 (Exploratory)**: Loads all 18 features to Cluster 0's center values
- **Preset: Cluster 1 (Focused)**: Loads all 18 features to Cluster 1's center values

After clicking a preset, click "Predict Strategy" to verify the prediction matches the selected cluster.

## Prediction Logic

The demo uses **real KMeans inference** from the trained clustering model:

1. **Feature Construction:**
   - All 18 features are collected from sliders (basic + advanced)
   - Features are sent to the API in the exact order defined by the model

2. **Standardization:**
   - Backend applies z-score normalization: `(value - mean) / std`
   - Uses mean/std from the training dataset

3. **Cluster Assignment:**
   - Computes Euclidean distance to each cluster center in standardized space
   - Assigns to nearest cluster (Cluster 0 or 1)

4. **Label Mapping:**
   - **Cluster 1:** Focused / Stable (green)
   - **Cluster 0:** Exploratory / Unstable (red)

## Privacy Note

🔒 **Important:** This is a local demo only. Your password is:
- Never stored on disk
- Never transmitted over the network
- Never sent to any server
- Only exists temporarily in your browser's memory

All processing happens via API calls to the local backend server.

## Gaze Simulation

The gaze signals are **simulated** using sliders. In a real implementation, these would come from:
- Eye-tracking hardware (e.g., Tobii, SMI)
- Real-time gaze data processing
- Calibrated gaze tracking systems

This demo allows you to explore how different gaze patterns map to password creation strategies without requiring actual eye-tracking equipment.

## Technical Details

- **HTML/CSS/JavaScript** - no external dependencies
- **Responsive design** - works on desktop and mobile
- **Backend API integration** - requires FastAPI server running
- **Dynamic UI generation** - sliders created from model metadata
- **Data-driven ranges** - slider min/max set to mean ± 3*std from training data

## Model Metadata Loading

The UI loads model metadata from:
1. **API endpoint** (preferred): `GET http://localhost:8000/model/metadata`
2. **Local file** (fallback): `ui/model/kmeans_params.json`

The metadata includes:
- Feature names and order
- Scaler mean/std for each feature
- Cluster centers in standardized space
- Model metadata (k, n_features, etc.)

## Troubleshooting

**"Backend API not running" error:**
- Ensure the API server is running: `uvicorn src.api.main:app --reload --port 8000`
- Check that port 8000 is not blocked by firewall

**"Failed to load model metadata" error:**
- Ensure `outputs/models/selected_kmeans_params.json` exists
- Or ensure `ui/model/kmeans_params.json` exists as fallback

**Predictions always return Cluster 0:**
- Try using the "Preset: Cluster 1" button to verify the model works
- Ensure all 18 features are being sent (check browser console)
- Advanced features may need adjustment to shift predictions
