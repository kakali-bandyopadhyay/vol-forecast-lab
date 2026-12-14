"""Numerical comparison gates for rebuilt, synthetic-only HF artifacts."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.verify_hf_artifact_rebuild import _compare_manifest, _compare_table


def test_manifest_comparison_allows_only_generated_scalar_tolerance() -> None:
    approved = {
        "f_min": 0.0009,
        "data_generating_process": {"alpha": 0.08},
        "model_config": {"m4_validation_mean_qlike": 0.05, "m4_config_id": "h32_l1_wd0.001"},
        "files": {"forecasts.parquet": "a" * 64},
    }
    rebuilt = {
        "f_min": 0.0009 + 5e-10,
        "data_generating_process": {"alpha": 0.08},
        "model_config": {"m4_validation_mean_qlike": 0.05 - 5e-10, "m4_config_id": "h32_l1_wd0.001"},
        "files": {"forecasts.parquet": "b" * 64},
    }

    _compare_manifest(approved, rebuilt)
    rebuilt["data_generating_process"]["alpha"] = 0.08000000001
    with pytest.raises(ValueError, match="data_generating_process.alpha"):
        _compare_manifest(approved, rebuilt)


def test_parquet_comparison_accepts_drift_within_tolerance_and_rejects_larger_drift(tmp_path) -> None:
    approved_path = tmp_path / "approved.parquet"
    rebuilt_path = tmp_path / "rebuilt.parquet"
    pd.DataFrame({"model": ["M0", "M1"], "value": [0.01, 0.02]}).to_parquet(approved_path)
    pd.DataFrame({"model": ["M0", "M1"], "value": [0.01 + 5e-10, 0.02]}).to_parquet(rebuilt_path)

    _compare_table(approved_path, rebuilt_path)

    pd.DataFrame({"model": ["M0", "M1"], "value": [0.01 + 2e-9, 0.02]}).to_parquet(rebuilt_path)
    with pytest.raises(ValueError, match="numeric values exceed"):
        _compare_table(approved_path, rebuilt_path)
