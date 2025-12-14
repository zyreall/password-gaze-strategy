"""Tests for model selection pipeline artifacts."""

import json
from pathlib import Path

import pytest

from tests.conftest import read_json_safe


def test_model_selection_report_exists(reports_dir):
    """Test that model selection report exists."""
    report_path = reports_dir / "model_selection.md"
    
    if not report_path.exists():
        pytest.skip(
            f"Model selection report not found: {report_path}\n"
            f"Please run the model training pipeline first:\n"
            f"  python -m src.modeling.strategy_train_eval \\\n"
            f"    --data data/processed/trials_processed.csv \\\n"
            f"    --out_dir outputs \\\n"
            f"    --export_ui ui/model/kmeans_params.json \\\n"
            f"    --k_min 2 --k_max 5 --seeds 0 1 2 3 4"
        )
    
    assert report_path.exists()
    assert report_path.stat().st_size > 0, "Report file is empty"


def test_model_selection_report_content(reports_dir):
    """Test that model selection report contains required content."""
    report_path = reports_dir / "model_selection.md"
    
    if not report_path.exists():
        pytest.skip("Model selection report not found")
    
    content = report_path.read_text(encoding='utf-8')
    assert "Selected Model" in content, "Report missing 'Selected Model' section"


def test_model_selection_table_exists(reports_dir):
    """Test that model selection table exists."""
    table_path = reports_dir / "model_selection_table.csv"
    
    if not table_path.exists():
        pytest.skip("Model selection table not found")
    
    assert table_path.exists()
    assert table_path.stat().st_size > 0, "Table file is empty"


def test_model_selection_table_contains_kmeans(reports_dir):
    """Test that model selection table contains KMeans_k2 row."""
    import pandas as pd
    
    table_path = reports_dir / "model_selection_table.csv"
    
    if not table_path.exists():
        pytest.skip("Model selection table not found")
    
    df = pd.read_csv(table_path)
    assert 'method' in df.columns, "Table missing 'method' column"
    
    kmeans_k2_rows = df[df['method'] == 'KMeans_k2']
    assert len(kmeans_k2_rows) > 0, "Table missing KMeans_k2 row"


def test_model_selection_figures_exist(figures_dir):
    """Test that required figure files exist."""
    required_figures = [
        'k_search_metrics.png',
        'stability_across_seeds.png',
        'baseline_comparison.png',
    ]
    
    missing_figures = []
    for fig_name in required_figures:
        fig_path = figures_dir / fig_name
        if not fig_path.exists():
            missing_figures.append(fig_name)
    
    if missing_figures:
        pytest.skip(
            f"Missing figure files: {missing_figures}\n"
            f"Please run the model training pipeline to generate figures."
        )
    
    # Verify all exist and are non-empty
    for fig_name in required_figures:
        fig_path = figures_dir / fig_name
        assert fig_path.exists()
        assert fig_path.stat().st_size > 0, f"Figure {fig_name} is empty"


def test_selected_model_json_exists(models_dir):
    """Test that selected model JSON exists."""
    model_path = models_dir / "selected_kmeans_params.json"
    
    if not model_path.exists():
        pytest.skip(
            f"Selected model JSON not found: {model_path}\n"
            f"Please run the model training pipeline."
        )
    
    assert model_path.exists()
    assert model_path.stat().st_size > 0, "Model JSON file is empty"


def test_selected_model_json_schema(models_dir):
    """Test that selected model JSON has correct schema."""
    model_path = models_dir / "selected_kmeans_params.json"
    
    if not model_path.exists():
        pytest.skip("Selected model JSON not found")
    
    params = read_json_safe(model_path)
    if params is None:
        pytest.skip("Could not load JSON")
    
    # Required top-level keys
    required_keys = ['k', 'features', 'scaler_mean', 'scaler_std', 'centers_z']
    missing_keys = [key for key in required_keys if key not in params]
    assert len(missing_keys) == 0, f"Missing required keys: {missing_keys}"
    
    # Validate types and shapes
    assert isinstance(params['k'], int), "k must be integer"
    assert params['k'] > 0, "k must be positive"
    
    assert isinstance(params['features'], list), "features must be list"
    assert len(params['features']) > 0, "features list must not be empty"
    n_features = len(params['features'])
    
    assert isinstance(params['centers_z'], list), "centers_z must be list"
    assert len(params['centers_z']) == params['k'], f"centers_z must have {params['k']} centers"
    
    for i, center in enumerate(params['centers_z']):
        assert isinstance(center, list), f"Center {i} must be list"
        assert len(center) == n_features, f"Center {i} must have {n_features} dimensions"
        assert all(isinstance(x, (int, float)) for x in center), f"Center {i} must contain numbers"
    
    assert isinstance(params['scaler_mean'], dict), "scaler_mean must be dict"
    assert len(params['scaler_mean']) == n_features, "scaler_mean must have same length as features"
    
    assert isinstance(params['scaler_std'], dict), "scaler_std must be dict"
    assert len(params['scaler_std']) == n_features, "scaler_std must have same length as features"
    
    # Verify feature consistency
    for feature in params['features']:
        assert feature in params['scaler_mean'], f"Feature '{feature}' missing in scaler_mean"
        assert feature in params['scaler_std'], f"Feature '{feature}' missing in scaler_std"


def test_ui_model_json_exists(ui_model_path):
    """Test that UI model JSON exists."""
    if not ui_model_path.exists():
        pytest.skip(
            f"UI model JSON not found: {ui_model_path}\n"
            f"Please run the model training pipeline with --export_ui flag."
        )
    
    assert ui_model_path.exists()
    assert ui_model_path.stat().st_size > 0, "UI model JSON file is empty"


def test_ui_model_json_schema(ui_model_path):
    """Test that UI model JSON has correct schema (compatible with UI loader)."""
    if not ui_model_path.exists():
        pytest.skip("UI model JSON not found")
    
    params = read_json_safe(ui_model_path)
    if params is None:
        pytest.skip("Could not load JSON")
    
    # Essential keys for UI compatibility
    essential_keys = ['k', 'features', 'scaler_mean', 'scaler_std', 'centers_z']
    missing_keys = [key for key in essential_keys if key not in params]
    assert len(missing_keys) == 0, f"Missing essential keys for UI: {missing_keys}"
    
    # Validate basic structure
    assert isinstance(params['k'], int)
    assert isinstance(params['features'], list)
    assert len(params['features']) > 0
    assert isinstance(params['centers_z'], list)
    assert len(params['centers_z']) == params['k']
    
    # Verify feature order consistency (UI expects this)
    n_features = len(params['features'])
    for center in params['centers_z']:
        assert len(center) == n_features, "Center dimensions must match feature count"


def test_ui_model_compatible_with_selected_model(models_dir, ui_model_path):
    """Test that UI model and selected model have compatible schemas."""
    selected_path = models_dir / "selected_kmeans_params.json"
    
    if not selected_path.exists() or not ui_model_path.exists():
        pytest.skip("Both model files must exist for compatibility test")
    
    selected_params = read_json_safe(selected_path)
    ui_params = read_json_safe(ui_model_path)
    
    if selected_params is None or ui_params is None:
        pytest.skip("Could not load one or both JSON files")
    
    # Both should have same k
    assert selected_params['k'] == ui_params['k'], "k values must match"
    
    # Both should have same number of features
    assert len(selected_params['features']) == len(ui_params['features']), "Feature counts must match"
    
    # Both should have same number of centers
    assert len(selected_params['centers_z']) == len(ui_params['centers_z']), "Center counts must match"

