"""Quick test to verify routes are registered correctly."""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

# Try to import app (will fail if FastAPI not installed, but that's OK)
try:
    from app import app
    
    print("=" * 80)
    print("Registered Routes:")
    print("=" * 80)
    
    for route in app.routes:
        if hasattr(route, 'path') and hasattr(route, 'methods'):
            methods = list(route.methods)
            print(f"  {methods} {route.path}")
        elif hasattr(route, 'path'):
            print(f"  {route.path}")
    
    print("\n" + "=" * 80)
    print("Expected routes:")
    print("  ['GET'] /health")
    print("  ['GET'] /demo")
    print("  ['POST'] /analyze")
    print("=" * 80)
    
except ImportError as e:
    print(f"Note: FastAPI not installed. Install with: pip install fastapi uvicorn")
    print(f"Error: {e}")

