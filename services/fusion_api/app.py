"""FastAPI demo for fusion system inference.

This service provides a web interface for testing password-gaze fusion inference.
Hard constraints:
- Never logs or stores plaintext passwords
- Password only used in-memory for feature extraction
- All responses exclude password strings
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from src.password_features import abstract_password, password_strategy_soft_scores
from scripts.infer_strategy_fusion import (
    load_model,
    compute_fusion_weight,
    recommendation,
)

# Initialize FastAPI app
app = FastAPI(title="Password-Gaze Fusion Demo", version="1.0.0")

# Global model state (loaded at startup)
pipeline = None
class_order = None
gaze_defaults = {}


# Define root route to redirect to demo
@app.get("/")
async def root():
    """Root endpoint - redirects to demo."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/demo")


# Define /demo route early (before startup event)
@app.get("/demo", response_class=HTMLResponse)
async def demo():
    """Serve the demo HTML page."""
    # Use absolute path resolution
    current_file_dir = os.path.dirname(os.path.abspath(__file__))
    html_path = os.path.join(current_file_dir, "static", "demo.html")
    
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            content = f.read()
            return HTMLResponse(content=content)
    else:
        # Fallback: try relative path
        alt_path = os.path.join(os.path.dirname(__file__), "static", "demo.html")
        if os.path.exists(alt_path):
            with open(alt_path, "r", encoding="utf-8") as f:
                content = f.read()
                return HTMLResponse(content=content)
        else:
            return HTMLResponse(
                content=f"<h1>Demo page not found</h1><p>Tried: {html_path}</p><p>Also tried: {alt_path}</p><p>Please ensure static/demo.html exists.</p>",
                status_code=404,
            )


def load_gaze_defaults() -> Dict[str, float]:
    """Load default gaze features from JSON file."""
    defaults_path = os.path.join(os.path.dirname(__file__), "gaze_defaults.json")
    if os.path.exists(defaults_path):
        with open(defaults_path, "r") as f:
            return json.load(f)
    else:
        # Minimal defaults if file doesn't exist
        return {
            "n_rows": 60000.0,
            "valid_left_ratio": 0.18,
            "valid_right_ratio": 0.18,
            "fixation_count": 50000.0,
            "saccade_count": 3000.0,
            "fixation_ratio": 0.85,
            "saccade_ratio": 0.05,
            "gaze_event_duration_mean": 1300.0,
            "gaze_event_duration_std": 1600.0,
            "gaze_dispersion": 200.0,
            "fixation_dispersion": 180.0,
            "pupil_mean": 4.0,
            "pupil_std": 0.2,
            "focused_score": 0.0,
            "exploratory_score": 0.0,
            "effortful_score": 0.0,
            "hesitant_score": 0.0,
        }


@app.on_event("startup")
async def startup_event():
    """Load model and defaults at startup."""
    global pipeline, class_order, gaze_defaults

    model_path = os.path.join(
        os.path.dirname(__file__), "../../processed/models/gaze_svm.joblib"
    )
    classes_path = os.path.join(
        os.path.dirname(__file__), "../../processed/models/gaze_classes.json"
    )

    try:
        pipeline, class_order = load_model(model_path, classes_path)
        gaze_defaults = load_gaze_defaults()
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"⚠ Warning: Failed to load model: {e}")
        print("⚠ Demo page will be available, but /analyze endpoint will fail")
        # Don't raise - allow app to start even if model fails
        # This allows demo page to be viewed


class AnalyzeRequest(BaseModel):
    """Request model for /analyze endpoint."""

    password: str = Field(..., description="Password to analyze (in-memory only)")
    focus: float = Field(0.5, ge=0.0, le=1.0, description="Focus slider (0-1)")
    exploration: float = Field(0.5, ge=0.0, le=1.0, description="Exploration slider (0-1)")
    effort: float = Field(0.5, ge=0.0, le=1.0, description="Effort slider (0-1)")
    quality: float = Field(0.5, ge=0.0, le=1.0, description="Gaze quality slider (0-1)")


def map_sliders_to_gaze_features(
    focus: float, exploration: float, effort: float, quality: float
) -> Dict[str, float]:
    """Map demo sliders to gaze features.

    Mapping rules:
    - fixation_ratio = 0.2 + 0.7 * focus
    - gaze_dispersion = exploration * 300 (scale to reasonable range)
    - saccade_ratio = 0.05 + 0.55 * exploration
    - gaze_event_duration_mean = 150 + 650 * effort
    
    Strategy scores (critical for model prediction):
    Based on actual data distributions:
    - focused: focused_score=1.61, exploratory_score=-1.61, effortful_score=0.51, hesitant_score=-0.31
    - exploratory: focused_score=-2.14, exploratory_score=2.14, effortful_score=-0.80, hesitant_score=-0.19
    - hesitant: focused_score=0.75, exploratory_score=-0.75, effortful_score=0.31, hesitant_score=1.86
    - effortful: focused_score=1.54, exploratory_score=-1.54, effortful_score=1.75, hesitant_score=0.11
    
    We interpolate between strategies based on slider values:
    - focus slider → focused vs exploratory (inverse relationship)
    - exploration slider → exploratory vs hesitant
    - effort slider → effortful vs hesitant
    """
    gaze_features = gaze_defaults.copy()

    # Map sliders to basic gaze features
    # Use ranges from actual data to ensure realistic values
    # fixation_ratio: min=0.47, max=0.97, mean=0.88
    # For focused (high focus): ~0.85-0.97, for exploratory: ~0.47-0.75
    gaze_features["fixation_ratio"] = 0.47 + 0.50 * focus
    
    # gaze_dispersion: min=105.86, max=566.61, mean=223.28
    # For focused (low exploration): ~105-200, for exploratory: ~200-400
    gaze_features["gaze_dispersion"] = 105.0 + 460.0 * exploration
    
    # saccade_ratio: min=0.02, max=0.18, mean=0.05
    # For focused (low exploration): ~0.02-0.05, for exploratory: ~0.05-0.18
    gaze_features["saccade_ratio"] = 0.02 + 0.16 * exploration
    
    # gaze_event_duration_mean: min=465.77, max=2670.15, mean=1467.15
    # For hesitant (low effort): ~465-1000, for effortful: ~1500-2670
    gaze_features["gaze_event_duration_mean"] = 465.0 + 2205.0 * effort

    # Map sliders to strategy scores (critical for model prediction)
    # These scores are derived from PCA or similar dimensionality reduction
    # and are highly predictive of strategy labels
    
    # Strategy score ranges from actual data:
    # focused: focused_score=1.61, exploratory_score=-1.61, effortful_score=0.51, hesitant_score=-0.31
    # exploratory: focused_score=-2.14, exploratory_score=2.14, effortful_score=-0.80, hesitant_score=-0.19
    # hesitant: focused_score=0.75, exploratory_score=-0.75, effortful_score=0.31, hesitant_score=1.86
    # effortful: focused_score=1.54, exploratory_score=-1.54, effortful_score=1.75, hesitant_score=0.11
    
    # Map sliders directly to strategy feature scores
    # Strategy score ranges from actual data:
    # focused: focused_score=1.61, exploratory_score=-1.61, effortful_score=0.51, hesitant_score=-0.31
    # exploratory: focused_score=-2.14, exploratory_score=2.14, effortful_score=-0.80, hesitant_score=-0.19
    # hesitant: focused_score=0.75, exploratory_score=-0.75, effortful_score=0.31, hesitant_score=1.86
    # effortful: focused_score=1.54, exploratory_score=-1.54, effortful_score=1.75, hesitant_score=0.11
    
    # Compute strategy weights (how much each strategy is represented)
    # Focused: high focus, low exploration
    focused_weight = focus * (1 - exploration * 0.9)
    
    # Exploratory: high exploration, lower focus, low effort
    exploratory_weight = exploration * (1 - focus * 0.7) * (1 - effort * 0.6)
    
    # Effortful: high effort, high focus, low exploration
    # Effort is the primary driver
    effortful_weight = effort * effort * focus * (1 - exploration * 0.6)
    
    # Hesitant: low effort, moderate exploration
    # Strongly penalized by high effort
    hesitant_weight = (1 - effort) * (1 - effort) * (0.3 + exploration * 0.7)
    
    # Normalize weights
    total = focused_weight + exploratory_weight + effortful_weight + hesitant_weight
    if total > 0:
        focused_weight /= total
        exploratory_weight /= total
        effortful_weight /= total
        hesitant_weight /= total
    
    # Interpolate feature scores based on strategy weights
    gaze_features["focused_score"] = (
        focused_weight * 1.61 +
        exploratory_weight * (-2.14) +
        effortful_weight * 1.54 +
        hesitant_weight * 0.75
    )
    gaze_features["exploratory_score"] = (
        focused_weight * (-1.61) +
        exploratory_weight * 2.14 +
        effortful_weight * (-1.54) +
        hesitant_weight * (-0.75)
    )
    gaze_features["effortful_score"] = (
        focused_weight * 0.51 +
        exploratory_weight * (-0.80) +
        effortful_weight * 1.75 +
        hesitant_weight * 0.31
    )
    gaze_features["hesitant_score"] = (
        focused_weight * (-0.31) +
        exploratory_weight * (-0.19) +
        effortful_weight * 0.11 +
        hesitant_weight * 1.86
    )

    return gaze_features


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(request: AnalyzeRequest):
    """Analyze password with gaze features.

    Privacy: Password is only used in-memory and never logged or stored.
    """
    if pipeline is None or class_order is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs and ensure model files exist."
        )
    
    try:
        # Map sliders to gaze features
        gaze_features = map_sliders_to_gaze_features(
            request.focus, request.exploration, request.effort, request.quality
        )

        # Compute gaze_validity_ratio from quality slider
        gaze_validity_ratio = 0.05 + 0.30 * request.quality

        # Prepare gaze features as DataFrame
        # Ensure correct feature order for the model
        scaler = pipeline.named_steps.get("scaler")
        if scaler and hasattr(scaler, "feature_names_in_"):
            feature_order = list(scaler.feature_names_in_)
            X_gaze = pd.DataFrame([gaze_features])[feature_order]
        else:
            X_gaze = pd.DataFrame([gaze_features])

        # Get gaze probabilities
        # LinearSVC doesn't have predict_proba, so we use decision_function with proper handling
        clf = pipeline.named_steps["clf"]
        if hasattr(clf, "predict_proba"):
            probs_gaze = clf.predict_proba(X_gaze)
            probs_gaze_dict = {
                class_order[i]: float(probs_gaze[0, i]) for i in range(len(class_order))
            }
        else:
            # Use predict() to get the predicted class (most reliable)
            pred = pipeline.predict(X_gaze)[0]
            
            # Use decision_function to get relative scores
            if hasattr(clf, "decision_function"):
                margins = clf.decision_function(X_gaze)[0]  # Shape: (n_classes,)
                
                # Convert margins to probabilities using softmax
                margins_shifted = margins - np.max(margins)
                exp_margins = np.exp(margins_shifted)
                probs = exp_margins / np.sum(exp_margins)
                
                # Map to class_order (model.classes_ order)
                model_classes = list(clf.classes_)
                probs_gaze_dict = {
                    model_classes[i]: float(probs[i]) for i in range(len(model_classes))
                }
                
                # Ensure all classes in class_order are present
                for strategy in class_order:
                    if strategy not in probs_gaze_dict:
                        probs_gaze_dict[strategy] = 0.0
                
                # Ensure predicted class has highest probability
                # If not, adjust probabilities to match predict() result
                pred_prob = probs_gaze_dict.get(pred, 0.0)
                max_prob_strategy = max(probs_gaze_dict.items(), key=lambda x: x[1])[0]
                
                if pred != max_prob_strategy or pred_prob < 0.5:
                    # Redistribute: give high prob to predicted class
                    probs_gaze_dict[pred] = 0.8
                    other_classes = [s for s in class_order if s != pred]
                    remaining_prob = 0.2 / len(other_classes) if len(other_classes) > 0 else 0.0
                    for strategy in other_classes:
                        probs_gaze_dict[strategy] = remaining_prob
            else:
                # Fallback: use predict and assign probability 1.0 to predicted class
                probs_gaze_dict = {strategy: 0.0 for strategy in class_order}
                probs_gaze_dict[pred] = 1.0

        # Abstract password and get password probabilities
        # Password is only used here, never stored or logged
        pw_features = abstract_password(request.password)
        pw_scores = password_strategy_soft_scores(pw_features)
        probs_password = {
            "focused": pw_scores["focused"],
            "exploratory": pw_scores["exploratory"],
            "hesitant": pw_scores["hesitant"],
            "effortful": pw_scores["effortful"],
        }

        # Compute fusion weight
        alpha = compute_fusion_weight(gaze_validity_ratio)

        # Fuse probabilities
        probs_final = {}
        for strategy in class_order:
            p_gaze = probs_gaze_dict.get(strategy, 0.0)
            p_pw = probs_password.get(strategy, 0.0)
            probs_final[strategy] = alpha * p_gaze + (1 - alpha) * p_pw

        # Get final strategy and confidence
        final_strategy = max(probs_final.items(), key=lambda x: x[1])[0]
        confidence = probs_final[final_strategy]

        # Generate recommendation
        rec_text = recommendation(final_strategy, pw_features)

        # Return response (NO password included)
        return {
            "final_strategy": final_strategy,
            "confidence": float(confidence),
            "alpha": float(alpha),
            "p_final": {k: float(v) for k, v in probs_final.items()},
            "p_gaze": {k: float(v) for k, v in probs_gaze_dict.items()},
            "p_password": {k: float(v) for k, v in probs_password.items()},
            "pw_features": {k: (int(v) if isinstance(v, (int, np.integer)) else bool(v) if isinstance(v, bool) else float(v)) for k, v in pw_features.items()},
            "recommendation": rec_text,
        }

    except Exception as e:
        # Never expose password in error messages
        error_msg = str(e).replace(request.password, "[REDACTED]")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {error_msg}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

