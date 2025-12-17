#!/bin/bash
# Quick start script for the demo

echo "Starting Password-Gaze Fusion Demo..."
echo ""

# Check if we're in the right directory
if [ ! -f "app.py" ]; then
    echo "Error: app.py not found. Please run this script from services/fusion_api directory"
    exit 1
fi

# Check if FastAPI is installed
python3 -c "import fastapi" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "FastAPI not found. Installing..."
    pip install fastapi uvicorn
fi

# Check if model files exist
if [ ! -f "../../processed/models/gaze_svm.joblib" ]; then
    echo "⚠ Warning: Model file not found: processed/models/gaze_svm.joblib"
    echo "   Demo page will work, but /analyze endpoint will fail"
fi

echo ""
echo "Starting server on http://localhost:8000"
echo "Demo page: http://localhost:8000/demo"
echo "Health check: http://localhost:8000/health"
echo ""
echo "Press Ctrl+C to stop"
echo ""

python3 app.py
