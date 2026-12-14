"""Numerical comparison gates for rebuilt, synthetic-only HF artifacts."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.verify_hf_artifact_rebuild import (
    _compare_loss_table,
    _compare_manifest,
    _compare_table,
    _validate_loss_consistency,
)
from volab.losses import qlike, squared_error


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


def test_loss_rebuild_allows_derived_qlike_drift_but_checks_each_table_against_forecasts(tmp_path) -> None:
    approved_dir = tmp_path / "approved"
    rebuilt_dir = tmp_path / "rebuilt"
    approved_dir.mkdir()
    rebuilt_dir.mkdir()
    realized = [0.002]
    approved_forecast = [0.001]
    rebuilt_forecast = [0.001 + 1.14e-10]

    def write_pair(directory, forecast):
        forecasts = pd.DataFrame({
            "date": pd.to_datetime(["2020-01-02"]),
            "model": ["M0"],
            "model_label": ["GARCH(1,1)"],
            "realised_30d": realized,
            "raw_30d": forecast,
            "floored_30d": forecast,
            "floored": [False],
        })
        forecasts.to_parquet(directory / "forecasts.parquet", index=False)
        losses = pd.DataFrame({
            "model": ["M0"],
            "date": pd.to_datetime(["2020-01-02"]),
            "qlike": qlike(realized, forecast),
            "squared_error": squared_error(realized, forecast),
            "model_label": ["GARCH(1,1)"],
        })
        losses.to_parquet(directory / "losses.parquet", index=False)

    write_pair(approved_dir, approved_forecast)
    write_pair(rebuilt_dir, rebuilt_forecast)
    approved_qlike = pd.read_parquet(approved_dir / "losses.parquet").qlike.iloc[0]
    rebuilt_qlike = pd.read_parquet(rebuilt_dir / "losses.parquet").qlike.iloc[0]
    assert abs(approved_qlike - rebuilt_qlike) > 1e-9

    _compare_table(approved_dir / "forecasts.parquet", rebuilt_dir / "forecasts.parquet")
    _compare_loss_table(approved_dir / "losses.parquet", rebuilt_dir / "losses.parquet")
    _validate_loss_consistency(approved_dir)
    _validate_loss_consistency(rebuilt_dir)

    corrupted = pd.read_parquet(rebuilt_dir / "losses.parquet")
    corrupted.loc[0, "qlike"] += 1e-5
    corrupted.to_parquet(rebuilt_dir / "losses.parquet", index=False)
    with pytest.raises(ValueError, match="losses.parquet is inconsistent"):
        _validate_loss_consistency(rebuilt_dir)
