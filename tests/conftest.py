"""Pytest configuration and shared fixtures."""

import os
from pathlib import Path

import pandas as pd
import pytest


# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent


@pytest.fixture
def project_root():
    """Return project root directory."""
    return PROJECT_ROOT


@pytest.fixture
def data_dir(project_root):
    """Return data directory path."""
    return project_root / "data"


@pytest.fixture
def processed_data_path(data_dir):
    """Return path to processed trials CSV."""
    return data_dir / "processed" / "trials_processed.csv"


@pytest.fixture
def outputs_dir(project_root):
    """Return outputs directory path."""
    return project_root / "outputs"


@pytest.fixture
def models_dir(outputs_dir):
    """Return models directory path."""
    return outputs_dir / "models"


@pytest.fixture
def reports_dir(outputs_dir):
    """Return reports directory path."""
    return outputs_dir / "reports"


@pytest.fixture
def figures_dir(outputs_dir):
    """Return figures directory path."""
    return outputs_dir / "figures"


@pytest.fixture
def ui_model_path(project_root):
    """Return path to UI model JSON."""
    return project_root / "ui" / "model" / "kmeans_params.json"


def read_csv_safe(path: Path):
    """Safely read CSV file."""
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        pytest.skip(f"Could not read CSV {path}: {e}")


def read_json_safe(path: Path):
    """Safely read JSON file."""
    import json
    if not path.exists():
        return None
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except Exception as e:
        pytest.skip(f"Could not read JSON {path}: {e}")


@pytest.fixture
def run_integration():
    """Check if integration tests should run."""
    return os.getenv("RUN_INTEGRATION", "0") == "1"

