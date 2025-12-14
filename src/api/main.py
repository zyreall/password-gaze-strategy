#!/usr/bin/env python3
"""
FastAPI backend for gaze strategy prediction.

Loads KMeans model parameters on startup and provides a /predict endpoint
for real-time strategy inference from gaze features.
"""

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Initialize FastAPI app
app = FastAPI(
    title="Gaze Strategy Prediction API",
    description="API for predicting password creation strategy from gaze features",
    version="1.0.0"
)

# Enable CORS for localhost
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000", "http://localhost:8080", "http://127.0.0.1:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state for model parameters
MODEL_PARAMS = None


class PredictionRequest(BaseModel):
    """Request schema for prediction endpoint."""
    features: Dict[str, float] = Field(
        ...,
        description="Dictionary of feature names to values"
    )


class PredictionResponse(BaseModel):
    """Response schema for prediction endpoint."""
    cluster: int = Field(..., description="Predicted cluster ID (0 or 1)")
    label: str = Field(..., description="Human-readable strategy label")
    latency_ms: float = Field(..., description="Prediction latency in milliseconds")


def load_model_params(model_path: Path) -> Dict:
    """
    Load and validate KMeans model parameters from JSON file.
    
    Args:
        model_path: Path to selected_kmeans_params.json
        
    Returns:
        Dictionary with model parameters
        
    Raises:
        FileNotFoundError: If model file doesn't exist
        ValueError: If required keys are missing or invalid
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    with open(model_path, 'r') as f:
        params = json.load(f)
    
    # Validate required keys
    required_keys = ['k', 'features', 'centers_z', 'scaler_mean', 'scaler_std']
    missing_keys = [key for key in required_keys if key not in params]
    if missing_keys:
        raise ValueError(f"Missing required keys in model file: {missing_keys}")
    
    # Validate data types and shapes
    k = params['k']
    features = params['features']
    centers_z = params['centers_z']
    scaler_mean = params['scaler_mean']
    scaler_std = params['scaler_std']
    
    if not isinstance(features, list) or len(features) == 0:
        raise ValueError("'features' must be a non-empty list")
    
    if not isinstance(centers_z, list) or len(centers_z) != k:
        raise ValueError(f"'centers_z' must be a list of length {k}")
    
    if not isinstance(scaler_mean, dict) or not isinstance(scaler_std, dict):
        raise ValueError("'scaler_mean' and 'scaler_std' must be dictionaries")
    
    # Ensure feature order consistency
    if set(features) != set(scaler_mean.keys()) or set(features) != set(scaler_std.keys()):
        raise ValueError("Feature names in 'features', 'scaler_mean', and 'scaler_std' must match")
    
    # Validate center dimensions
    n_features = len(features)
    for i, center in enumerate(centers_z):
        if not isinstance(center, list) or len(center) != n_features:
            raise ValueError(f"Center {i} has incorrect dimension: expected {n_features}, got {len(center)}")
    
    return params


@app.on_event("startup")
async def startup_event():
    """Load model parameters on application startup."""
    global MODEL_PARAMS
    
    # Default model path
    model_path = Path("outputs/models/selected_kmeans_params.json")
    
    # Try alternative paths if default doesn't exist
    if not model_path.exists():
        alt_paths = [
            Path(__file__).parent.parent.parent / "outputs" / "models" / "selected_kmeans_params.json",
            Path("ui/model/kmeans_params.json"),
        ]
        for alt_path in alt_paths:
            if alt_path.exists():
                model_path = alt_path
                break
    
    try:
        MODEL_PARAMS = load_model_params(model_path)
        print(f"✓ Model loaded successfully from {model_path}")
        print(f"  - k={MODEL_PARAMS['k']}")
        print(f"  - n_features={len(MODEL_PARAMS['features'])}")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        raise


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "ok",
        "service": "Gaze Strategy Prediction API",
        "model_loaded": MODEL_PARAMS is not None
    }


@app.get("/health")
async def health():
    """Health check endpoint with model status."""
    if MODEL_PARAMS is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "healthy",
        "model_loaded": True,
        "k": MODEL_PARAMS['k'],
        "n_features": len(MODEL_PARAMS['features'])
    }


@app.get("/model/metadata")
async def get_model_metadata():
    """
    Get model metadata for UI initialization.
    
    Returns:
        Dictionary with features, scaler stats, and cluster centers
    """
    if MODEL_PARAMS is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "features": MODEL_PARAMS['features'],
        "scaler_mean": MODEL_PARAMS['scaler_mean'],
        "scaler_std": MODEL_PARAMS['scaler_std'],
        "centers_z": MODEL_PARAMS['centers_z'],
        "k": MODEL_PARAMS['k'],
        "metadata": MODEL_PARAMS.get('metadata', {})
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict gaze strategy from feature values.
    
    Args:
        request: PredictionRequest with feature dictionary
        
    Returns:
        PredictionResponse with cluster ID, label, and latency
        
    Raises:
        HTTPException: If validation fails or prediction error occurs
    """
    if MODEL_PARAMS is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please check server logs."
        )
    
    start_time = time.perf_counter()
    
    try:
        # Validate all required features are present
        required_features = set(MODEL_PARAMS['features'])
        provided_features = set(request.features.keys())
        missing_features = required_features - provided_features
        
        if missing_features:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required features: {sorted(missing_features)}. "
                       f"Required: {sorted(required_features)}"
            )
        
        # Build feature vector in exact order
        feature_vector = []
        for feature_name in MODEL_PARAMS['features']:
            value = request.features[feature_name]
            if not isinstance(value, (int, float)):
                raise HTTPException(
                    status_code=400,
                    detail=f"Feature '{feature_name}' must be a number, got {type(value).__name__}"
                )
            feature_vector.append(float(value))
        
        # Convert to numpy array
        feature_array = np.array(feature_vector)
        
        # Apply standardization: (x - mean) / std
        scaler_mean = np.array([MODEL_PARAMS['scaler_mean'][f] for f in MODEL_PARAMS['features']])
        scaler_std = np.array([MODEL_PARAMS['scaler_std'][f] for f in MODEL_PARAMS['features']])
        
        # Avoid division by zero
        scaler_std = np.where(scaler_std == 0, 1.0, scaler_std)
        
        feature_vector_z = (feature_array - scaler_mean) / scaler_std
        
        # Compute Euclidean distance to each cluster center
        centers_z = np.array(MODEL_PARAMS['centers_z'])
        distances = []
        for center in centers_z:
            dist = np.linalg.norm(feature_vector_z - center)
            distances.append(dist)
        
        # Select cluster with minimum distance
        cluster_id = int(np.argmin(distances))
        
        # Map cluster to label
        # Cluster 1: Focused / Stable (higher gaze_valid_ratio, higher pupil_mean)
        # Cluster 0: Exploratory / Unstable
        label = "Focused / Stable" if cluster_id == 1 else "Exploratory / Unstable"
        
        # Calculate latency
        latency_ms = (time.perf_counter() - start_time) * 1000
        
        return PredictionResponse(
            cluster=cluster_id,
            label=label,
            latency_ms=round(latency_ms, 2)
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        # Catch any other errors and return safe error message
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)

