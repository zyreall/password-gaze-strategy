"""Test that demo API never returns plaintext passwords."""

import pytest
from fastapi.testclient import TestClient
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from app import app

client = TestClient(app)


def test_analyze_no_plaintext_in_response():
    """Test that /analyze endpoint never returns plaintext password."""
    test_password = "Abc123!!"
    
    response = client.post(
        "/analyze",
        json={
            "password": test_password,
            "focus": 0.5,
            "exploration": 0.5,
            "effort": 0.5,
            "quality": 0.5,
        },
    )
    
    assert response.status_code == 200
    data = response.json()
    
    # Check response does not contain password string
    response_text = str(data)
    assert test_password not in response_text, "Password found in response!"
    
    # Check response has required fields
    assert "final_strategy" in data
    assert "confidence" in data
    assert "alpha" in data
    assert "p_final" in data
    assert "pw_features" in data
    assert "recommendation" in data
    
    # Check password field is NOT in response
    assert "password" not in data, "Password field found in response!"
    
    # Check pw_features exists and contains abstract features
    assert isinstance(data["pw_features"], dict)
    assert "pw_len_total" in data["pw_features"]
    assert "pw_n_lower" in data["pw_features"]
    # Should not contain actual password string
    pw_features_str = str(data["pw_features"])
    assert test_password not in pw_features_str, "Password found in pw_features!"


def test_health_endpoint():
    """Test health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_demo_page_loads():
    """Test demo page endpoint."""
    response = client.get("/demo")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    html_content = response.text
    assert "Password-Gaze Fusion Demo" in html_content
    assert "password" in html_content.lower()  # Should mention password input
    # But should not contain any actual password values
    assert "Abc123!!" not in html_content  # Our test password shouldn't be hardcoded



