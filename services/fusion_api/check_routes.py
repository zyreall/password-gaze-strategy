#!/usr/bin/env python3
"""Quick check to verify routes are registered correctly."""
import sys
import os

# Check if FastAPI is installed
try:
    from fastapi import FastAPI
    print("✓ FastAPI is installed")
except ImportError:
    print("✗ FastAPI is not installed. Please run: pip install fastapi uvicorn")
    sys.exit(1)

# Try to import app
try:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
    from services.fusion_api.app import app
    print("✓ App imported successfully")
    
    # List routes
    print("\nRegistered routes:")
    for route in app.routes:
        if hasattr(route, 'path'):
            methods = getattr(route, 'methods', set())
            if methods:
                print(f"  {list(methods)} {route.path}")
            else:
                print(f"  {route.path}")
    
    # Check if /demo route exists
    demo_routes = [r for r in app.routes if hasattr(r, 'path') and r.path == '/demo']
    if demo_routes:
        print("\n✓ /demo route is registered")
    else:
        print("\n✗ /demo route NOT found!")
        
except Exception as e:
    print(f"✗ Error importing app: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
