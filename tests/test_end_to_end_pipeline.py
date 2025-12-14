"""Integration tests for end-to-end pipeline."""

import os
import subprocess
import sys
from pathlib import Path
import tempfile

import pytest

from tests.conftest import read_csv_safe, read_json_safe


def test_modeling_module_available():
    """Test that modeling module can be imported."""
    try:
        import src.modeling.strategy_train_eval
    except ImportError as e:
        pytest.fail(f"Modeling module not available: {e}")


@pytest.mark.integration
def test_end_to_end_modeling_pipeline(processed_data_path, run_integration, project_root):
    """Test end-to-end modeling pipeline with minimal configuration."""
    if not run_integration:
        pytest.skip(
            "Integration tests disabled. Set RUN_INTEGRATION=1 to enable.\n"
            "Example: RUN_INTEGRATION=1 python -m pytest tests/test_end_to_end_pipeline.py"
        )
    
    if not processed_data_path.exists():
        pytest.skip(
            f"Processed data file not found: {processed_data_path}\n"
            f"Integration test requires data/processed/trials_processed.csv"
        )
    
    # Create temporary output directory
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        out_dir = tmp_path / "outputs"
        models_dir = out_dir / "models"
        reports_dir = out_dir / "reports"
        figures_dir = out_dir / "figures"
        ui_model_path = tmp_path / "ui" / "model" / "kmeans_params.json"
        
        # Run modeling pipeline with minimal config for speed
        cmd = [
            sys.executable,
            "-m", "src.modeling.strategy_train_eval",
            "--data", str(processed_data_path),
            "--out_dir", str(out_dir),
            "--export_ui", str(ui_model_path),
            "--k_min", "2",
            "--k_max", "2",  # Only test k=2 for speed
            "--seeds", "0", "1",  # Only 2 seeds for speed
        ]
        
        try:
            result = subprocess.run(
                cmd,
                cwd=project_root,
                capture_output=True,
                text=True,
                timeout=60,  # 60 second timeout
                check=True
            )
        except subprocess.TimeoutExpired:
            pytest.fail("Modeling pipeline timed out (>60s)")
        except subprocess.CalledProcessError as e:
            pytest.fail(
                f"Modeling pipeline failed with exit code {e.returncode}\n"
                f"stdout: {e.stdout}\n"
                f"stderr: {e.stderr}"
            )
        
        # Verify key outputs were created
        assert (reports_dir / "model_selection.md").exists(), "Report not created"
        assert (reports_dir / "model_selection_table.csv").exists(), "Table not created"
        assert (models_dir / "selected_kmeans_params.json").exists(), "Model JSON not created"
        assert ui_model_path.exists(), "UI model JSON not created"
        
        # Verify report content
        report_content = (reports_dir / "model_selection.md").read_text(encoding='utf-8')
        assert "Selected Model" in report_content, "Report missing selection"
        
        # Verify table has data
        import pandas as pd
        table_df = pd.read_csv(reports_dir / "model_selection_table.csv")
        assert len(table_df) > 0, "Table is empty"
        assert 'method' in table_df.columns, "Table missing method column"
        
        # Verify model JSON schema
        model_params = read_json_safe(models_dir / "selected_kmeans_params.json")
        assert model_params is not None, "Could not load model JSON"
        assert 'k' in model_params, "Model JSON missing k"
        assert 'features' in model_params, "Model JSON missing features"
        assert 'centers_z' in model_params, "Model JSON missing centers_z"
        
        # Verify UI model JSON
        ui_params = read_json_safe(ui_model_path)
        assert ui_params is not None, "Could not load UI model JSON"
        assert ui_params['k'] == model_params['k'], "UI model k mismatch"


@pytest.mark.integration
def test_pipeline_determinism(processed_data_path, run_integration, project_root):
    """Test that pipeline produces deterministic outputs."""
    if not run_integration:
        pytest.skip("Integration tests disabled (set RUN_INTEGRATION=1)")
    
    if not processed_data_path.exists():
        pytest.skip("Processed data file not found")
    
    # Run pipeline twice with same seeds
    with tempfile.TemporaryDirectory() as tmpdir1, tempfile.TemporaryDirectory() as tmpdir2:
        tmp_path1 = Path(tmpdir1)
        tmp_path2 = Path(tmpdir2)
        
        for i, tmp_path in enumerate([tmp_path1, tmp_path2]):
            out_dir = tmp_path / "outputs"
            models_dir = out_dir / "models"
            ui_model_path = tmp_path / "ui" / "model" / "kmeans_params.json"
            
            cmd = [
                sys.executable,
                "-m", "src.modeling.strategy_train_eval",
                "--data", str(processed_data_path),
                "--out_dir", str(out_dir),
                "--export_ui", str(ui_model_path),
                "--k_min", "2",
                "--k_max", "2",
                "--seeds", "42",  # Single seed for determinism test
            ]
            
            subprocess.run(
                cmd,
                cwd=project_root,
                capture_output=True,
                text=True,
                timeout=60,
                check=True
            )
        
        # Compare model outputs
        model1 = read_json_safe(tmp_path1 / "outputs" / "models" / "selected_kmeans_params.json")
        model2 = read_json_safe(tmp_path2 / "outputs" / "models" / "selected_kmeans_params.json")
        
        if model1 is None or model2 is None:
            pytest.skip("Could not load model JSONs for comparison")
        
        # Should have same k
        assert model1['k'] == model2['k'], "k values differ between runs"
        
        # Centers should be identical (within floating point precision)
        import numpy as np
        centers1 = np.array(model1['centers_z'])
        centers2 = np.array(model2['centers_z'])
        np.testing.assert_allclose(centers1, centers2, rtol=1e-5, 
                                  err_msg="Centers differ between runs (non-deterministic)")

