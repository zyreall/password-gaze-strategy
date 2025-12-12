# Password Gaze Strategy Predictor - UI Demo

A minimal frontend demo for predicting password creation strategies based on simulated gaze signals.

## How to Use

1. **Open the demo:**
   - **Option A (Recommended):** Use a local HTTP server:
     ```bash
     cd ui
     python3 -m http.server 8000
     # Then open http://localhost:8000 in your browser
     ```
   - **Option B:** Open `index.html` directly in your browser
     - Note: Some browsers may block loading the model JSON file due to CORS
     - If the model doesn't load, use Option A instead
   - No backend required - it's a standalone HTML file with client-side inference

2. **Enter a password:**
   - Type a password in the input box (it will be masked)
   - **Note:** The password is never stored or transmitted - it's only used locally in the browser

3. **Adjust gaze signals:**
   - Use the sliders to simulate gaze tracking signals:
     - **Gaze Valid Ratio:** Proportion of valid gaze samples (0.0 to 1.0)
     - **Fixation Std Duration:** Standard deviation of fixation durations in milliseconds (0 to 1500 ms)

4. **Predict strategy:**
   - Click the "Predict Strategy" button
   - View the predicted strategy label and feedback suggestions

## Prediction Logic

The demo uses **real KMeans inference** from the trained clustering model:

1. **Feature Construction:**
   - Uses 4 UI-controlled features: `gaze_valid_ratio`, `fixation_std_duration`, `gaze_dispersion`, `pupil_mean`
   - Sets other features to dataset means (z=0 after standardization)

2. **Standardization:**
   - Applies z-score normalization: `(value - mean) / std`
   - Uses mean/std from the training dataset

3. **Cluster Assignment:**
   - Computes Euclidean distance to each cluster center in standardized space
   - Assigns to nearest cluster (Cluster 0 or 1)

4. **Label Mapping:**
   - **Cluster 1:** Focused / Stable (higher gaze_valid_ratio, higher pupil_mean)
   - **Cluster 0:** Exploratory / Unstable (lower gaze_valid_ratio, lower pupil_mean)

## Privacy Note

🔒 **Important:** This is a local demo only. Your password is:
- Never stored on disk
- Never transmitted over the network
- Never sent to any server
- Only exists temporarily in your browser's memory

All processing happens entirely in your browser using JavaScript.

## Gaze Simulation

The gaze signals are **simulated** using sliders. In a real implementation, these would come from:
- Eye-tracking hardware (e.g., Tobii, SMI)
- Real-time gaze data processing
- Calibrated gaze tracking systems

This demo allows you to explore how different gaze patterns map to password creation strategies without requiring actual eye-tracking equipment.

## Technical Details

- **Pure HTML/CSS/JavaScript** - no dependencies
- **Responsive design** - works on desktop and mobile
- **Client-side only** - no backend required
- **Heuristic-based prediction** - simple rule-based logic for demonstration

## Future Enhancements

In a production system, this would be replaced with:
- Real-time gaze data collection from eye-trackers
- Trained machine learning models (e.g., from `trials_clustered.csv`)
- Backend API for model inference
- Real-time feedback during password creation

