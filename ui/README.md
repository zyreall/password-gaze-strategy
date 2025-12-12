# Password Gaze Strategy Predictor - UI Demo

A minimal frontend demo for predicting password creation strategies based on simulated gaze signals.

## How to Use

1. **Open the demo:**
   - Simply open `index.html` in any modern web browser
   - No server or backend required - it's a standalone HTML file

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

The demo uses a simple heuristic-based prediction (not a trained model):

- **Focused / Stable Strategy (Cluster 1):**
  - If `gaze_valid_ratio >= 0.25` AND `fixation_std_duration <= 700`
  
- **Exploratory / Unstable Strategy (Cluster 0):**
  - Otherwise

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

