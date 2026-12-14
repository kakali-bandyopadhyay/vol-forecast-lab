"""Build the public synthetic-only Hugging Face artifact.

This entry point intentionally has no dependency on the real snapshot or result files.  The
container receives only committed source, the synthetic fixture, and public event calendars.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIXTURE_ID = "20240101T000000Z"
CLASSIFICATION = "SYNTHETIC – not market data"
MODELS = ("M0", "M1", "M2", "M3", "M4")
MODEL_LABELS = {
    "M0": "21-session persistence", "M1": "HAR", "M2": "HAR-X (VIX proxy)",
    "M3": "GARCH(1,1)", "M4": "MLP challenger (3-seed mean)",
}
SOURCE_REPO_PATHS = ("src", "scripts", "data/events")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_fixture(fixture_data: Path) -> dict:
    manifest_path = fixture_data / "snapshot_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("data_classification") != CLASSIFICATION:
        raise ValueError("fixture classification is not the approved synthetic value")
    generator = manifest.get("generator", {})
    dgp = manifest.get("data_generating_process", {})
    if not all((generator.get("name"), generator.get("version"), generator.get("seed"), dgp.get("interpretation"))):
        raise ValueError("fixture manifest lacks generator provenance")

    nested = manifest
    if nested.get("data_classification") != CLASSIFICATION:
        raise ValueError("nested fixture classification does not match the approved value")
    source_manifest = json.loads(
        (fixture_data / "snapshots" / FIXTURE_ID / "manifest.json").read_text(encoding="utf-8")
    )
    if source_manifest.get("snapshot_id") != FIXTURE_ID or source_manifest.get("data_classification") != CLASSIFICATION:
        raise ValueError("snapshot manifest identity/classification does not match the approved fixture")
    expected = {}
    for source in nested["snapshots"][FIXTURE_ID]["sources"].values():
        for item in source["files"]:
            expected[f"snapshots/{FIXTURE_ID}/{item['file_name']}"] = item["sha256"]
    allowed_manifests = {
        "snapshot_manifest.json", f"snapshots/{FIXTURE_ID}/manifest.json",
    }
    actual_names = {
        p.relative_to(fixture_data).as_posix()
        for p in fixture_data.rglob("*") if p.is_file()
        and p.relative_to(fixture_data).as_posix() not in allowed_manifests
    }
    if actual_names != set(expected):
        raise ValueError(f"fixture file set changed: expected {sorted(expected)}, found {sorted(actual_names)}")
    for source in source_manifest.get("sources", {}).values():
        for item in source.get("files", []):
            relative = f"snapshots/{FIXTURE_ID}/{item['file_name']}"
            if expected.get(relative) != item.get("sha256"):
                raise ValueError(f"source manifest hash differs from fixture root manifest: {relative}")
    for relative, expected_hash in expected.items():
        if sha256(fixture_data / relative) != expected_hash:
            raise ValueError(f"fixture hash mismatch: {relative}")
    return {"manifest": manifest, "files": expected}


def _make_isolated_panel(source_root: Path, fixture_data: Path, work: Path) -> tuple[pd.DataFrame, dict]:
    repo = work / "repo"
    repo.mkdir()
    for relative in SOURCE_REPO_PATHS:
        shutil.copytree(source_root / relative, repo / relative)
    shutil.copytree(fixture_data, repo / "data", dirs_exist_ok=True)
    panel_output = work / "panel"
    panel_output.mkdir()
    audit = subprocess.run(
        [sys.executable, "scripts/audit_snapshot.py", "--snapshot", FIXTURE_ID,
         "--out", str(work / "audit.json")], cwd=repo, capture_output=True, text=True,
    )
    if audit.returncode:
        raise RuntimeError(f"synthetic snapshot audit failed:\n{audit.stdout}\n{audit.stderr}")
    audit_result = json.loads((work / "audit.json").read_text(encoding="utf-8"))
    checks = audit_result.get("checks", {})
    window = audit_result["window"]
    first_session, last_session = window["first_session"], window["last_session"]
    event_rows_valid = all(
        value.get("role") != "event_set"
        or (
            value.get("all_urls_present")
            and not any(
                first_session <= date <= last_session
                for date in value.get("non_session_dates", [])
            )
        )
        for value in checks.get("event_rows", {}).values()
    )
    audit_ok = (
        audit_result.get("snapshot_id") == FIXTURE_ID
        and checks.get("missing_sessions", {}).get("missing_count") == 0
        and checks.get("excluded_dates", {}).get("excluded_count") == 0
        and checks.get("ohlc_consistency", {}).get("violations") == 0
        and checks.get("ohlc_consistency", {}).get("raw_violations") == 0
        and checks.get("vix_cboe_vs_fred", {}).get("mismatches") == 0
        and event_rows_valid
    )
    if not audit_ok:
        raise RuntimeError("synthetic snapshot audit completed with a failed integrity check")
    build = subprocess.run(
        [sys.executable, "scripts/build_panel.py", "--snapshot", FIXTURE_ID,
         "--out-dir", str(panel_output)], cwd=repo, capture_output=True, text=True,
    )
    if build.returncode:
        raise RuntimeError(f"synthetic panel build failed:\n{build.stdout}\n{build.stderr}")
    metadata = json.loads((panel_output / "panel_manifest.json").read_text(encoding="utf-8"))
    return pd.read_parquet(panel_output / "panel.parquet"), metadata


def _model_forecasts(panel: pd.DataFrame, f_min: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    import torch
    from volab import losses, splits
    from volab.models import apply_floor, to_total
    from volab.models import baselines, garch, har, mlp

    torch.set_num_threads(1)
    target_ok = panel["rv_30d"].notna()
    test_start = pd.Timestamp("2020-01-01")
    folds = splits.walk_forward(panel.index, target_ok, test_start)
    if not folds:
        raise ValueError("synthetic panel produced no complete test folds")
    positions = np.concatenate([fold.forecast_idx for fold in folds])
    dates = pd.DatetimeIndex(panel.index[positions])
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("forecast origins are not unique and ordered")
    realised = panel["rv_30d"].to_numpy(dtype=float)[positions]
    n_sessions = panel["n_sessions"].to_numpy(dtype=float)
    features = har.har_features(panel["rv"])
    per_session_iv = (baselines.implied_variance(panel["vix"]) / panel["n_sessions"]).to_numpy()
    target = panel["rv_30d_per_session"].to_numpy(dtype=float)
    m0_per_session = baselines.rolling_mean_rv(panel["rv"]).to_numpy(dtype=float)
    returns = garch.pct_returns(panel["r_on"], panel["r_oc"])
    garch_model = garch.build_model(returns)

    records: list[dict] = []
    for model in ("M0", "M1", "M2", "M3"):
        chunks = []
        for fold in folds:
            idx = fold.forecast_idx
            if model == "M0":
                raw = to_total(m0_per_session[idx], n_sessions[idx])
            elif model == "M3":
                fitted, _ = garch.fit_fold(garch_model, fold.refit_date)
                raw = garch.forecast_fold(fitted, panel.index[idx], n_sessions[idx])
            else:
                extra = per_session_iv if model == "M2" else None
                beta = har.fit_fold(features, target, fold.train_idx, extra)
                raw = to_total(har.forecast_fold(beta, features, idx, extra), n_sessions[idx])
            result = apply_floor(raw, f_min)
            chunks.append(pd.DataFrame({
                "date": panel.index[idx], "model": model,
                "realised_30d": panel["rv_30d"].to_numpy(dtype=float)[idx],
                "raw_30d": result.raw, "floored_30d": result.total, "floored": result.floored,
            }))
        records.extend(pd.concat(chunks, ignore_index=True).to_dict("records"))

    # M4 uses only synthetic validation outcomes for its frozen grid selection.
    validation_folds = splits.annual_walk_forward(
        panel.index, target_ok, pd.Timestamp("2016-01-01"), pd.Timestamp("2019-11-29")
    )
    X = mlp.log_inputs(features, per_session_iv)
    y_log = np.log(target)
    configs = {mlp.config_id(cfg): cfg for cfg in mlp.GRID}
    validation_losses: dict[tuple[str, int], list[np.ndarray]] = {
        (config_id, seed): [] for config_id in configs for seed in mlp.SEEDS
    }
    for config_id, cfg in configs.items():
        for fold in validation_folds:
            fitted = mlp.fit_fold(X, y_log, fold.train_idx, cfg)
            _, per_seed = mlp.forecast_fold(fitted, X, fold.forecast_idx)
            for seed_i, seed in enumerate(mlp.SEEDS):
                total = per_seed[seed_i] * n_sessions[fold.forecast_idx]
                validation_losses[(config_id, seed)].append(losses.qlike(
                    panel["rv_30d"].to_numpy(dtype=float)[fold.forecast_idx],
                    apply_floor(total, f_min).total,
                ))
    selection_rows = []
    for config_id, cfg in configs.items():
        for seed in mlp.SEEDS:
            selection_rows.append({
                "config": config_id, "seed": seed,
                "mean_qlike": float(np.concatenate(validation_losses[(config_id, seed)]).mean()),
            })
    selection = pd.DataFrame(selection_rows)
    chosen, validation_score = mlp.select_config(selection.groupby("config")["mean_qlike"].mean(), configs)
    m4_folds = splits.annual_walk_forward(panel.index, target_ok, test_start)
    seed_records = []
    m4_records = []
    for fold in m4_folds:
        fitted = mlp.fit_fold(X, y_log, fold.train_idx, configs[chosen])
        mean_level, per_seed = mlp.forecast_fold(fitted, X, fold.forecast_idx)
        totals_by_seed = per_seed * n_sessions[fold.forecast_idx][None, :]
        result = apply_floor(mean_level * n_sessions[fold.forecast_idx], f_min)
        for i, idx in enumerate(fold.forecast_idx):
            seed_records.append({
                "date": panel.index[idx], "seed_0": totals_by_seed[0, i],
                "seed_1": totals_by_seed[1, i], "seed_2": totals_by_seed[2, i],
            })
            m4_records.append({
                "date": panel.index[idx], "model": "M4",
                "realised_30d": float(panel["rv_30d"].iloc[idx]),
                "raw_30d": float(result.raw[i]), "floored_30d": float(result.total[i]),
                "floored": bool(result.floored[i]),
            })
    records.extend(m4_records)
    forecasts = pd.DataFrame(records).sort_values(["date", "model"], kind="mergesort").reset_index(drop=True)
    seeds = pd.DataFrame(seed_records).sort_values("date", kind="mergesort").reset_index(drop=True)
    seeds["seed_mean"] = seeds[["seed_0", "seed_1", "seed_2"]].mean(axis=1)
    if forecasts.groupby("model").size().to_dict() != {name: len(dates) for name in MODELS}:
        raise ValueError("model forecast tables do not cover the same complete origins")
    if not forecasts["realised_30d"].map(np.isfinite).all():
        raise ValueError("artifact contains a non-finite realised target")

    loss_records = []
    for model, group in forecasts.groupby("model", sort=True):
        group = group.sort_values("date")
        qlike = losses.qlike(group["realised_30d"], group["floored_30d"])
        mse = losses.squared_error(group["realised_30d"], group["raw_30d"])
        loss_records.extend({"date": row.date, "model": model, "qlike": float(q), "squared_error": float(e)}
                            for row, q, e in zip(group.itertuples(), qlike, mse))
    model_config = {
        "test_folds": len(folds), "test_origins": len(dates),
        "first_origin": dates[0].date().isoformat(), "last_origin": dates[-1].date().isoformat(),
        "m4_config_id": chosen, "m4_validation_mean_qlike": validation_score,
        "m4_validation_folds": len(validation_folds), "m4_validation_origins": sum(len(f.forecast_idx) for f in validation_folds),
        "m4_seeds": list(mlp.SEEDS),
    }
    return forecasts, seeds, {"losses": pd.DataFrame(loss_records), "model_config": model_config}


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    frame.to_parquet(path, index=False, engine="pyarrow", compression="zstd", version="2.6")


def build(output_dir: Path, source_commit: str) -> None:
    if len(source_commit) != 40 or any(ch not in "0123456789abcdef" for ch in source_commit):
        raise ValueError("SOURCE_COMMIT must be a full 40-character lowercase hexadecimal SHA")
    fixture = ROOT / "fixtures" / "synthetic" / "data"
    provenance = _assert_fixture(fixture)
    with tempfile.TemporaryDirectory(prefix="volab-hf-panel-") as name:
        panel, panel_meta = _make_isolated_panel(ROOT, fixture, Path(name))
    f_min = float(panel_meta["training"]["f_min"])
    forecasts, seeds, result = _model_forecasts(panel, f_min)
    output_dir.mkdir(parents=True, exist_ok=True)
    forecasts = forecasts.sort_values(["model", "date"], kind="mergesort").reset_index(drop=True)
    forecasts["model_label"] = forecasts["model"].map(MODEL_LABELS)
    forecasts = forecasts[["date", "model", "model_label", "realised_30d", "raw_30d", "floored_30d", "floored"]]
    _write_parquet(forecasts, output_dir / "forecasts.parquet")
    _write_parquet(seeds[["date", "seed_0", "seed_1", "seed_2", "seed_mean"]], output_dir / "m4_seeds.parquet")
    losses = result["losses"].sort_values(["model", "date"], kind="mergesort").reset_index(drop=True)
    losses["model_label"] = losses["model"].map(MODEL_LABELS)
    losses = losses[["model", "date", "qlike", "squared_error", "model_label"]]
    _write_parquet(losses, output_dir / "losses.parquet")
    files = ["forecasts.parquet", "m4_seeds.parquet", "losses.parquet"]
    fixture_root = fixture.parent
    manifest = {
        "schema_version": 1, "data_classification": CLASSIFICATION,
        "fixture_id": FIXTURE_ID, "fixture_generator": provenance["manifest"]["generator"],
        "data_generating_process": provenance["manifest"]["data_generating_process"],
        "fixture_files": provenance["files"], "horizon_days": 30,
        "f_min": f_min, "f_min_rule": "1st percentile of synthetic training-window rv_30d through 2015-12-31",
        "source_commit": source_commit, "models": list(MODELS),
        "forecast_origins": {k: result["model_config"][k] for k in
                              ("test_origins", "first_origin", "last_origin")},
        "model_config": result["model_config"],
        "metric_rules": {"qlike_forecast": "floored_30d", "squared_error_forecast": "raw_30d"},
        "package_versions": _package_versions(),
        "files": {filename: sha256(output_dir / filename) for filename in files},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _package_versions() -> dict[str, str]:
    packages = ("numpy", "pandas", "pyarrow", "scipy", "arch", "exchange-calendars", "torch")
    found = {}
    for package in packages:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = "not-installed"
    found["python"] = sys.version.split()[0]
    return found


def verify_real_parity() -> None:
    """Read-only check of ignored local results; never called inside the publish container."""
    from volab import losses
    from volab.models import mlp

    results = ROOT / "results"
    required = (results / "losses.parquet", results / "mlp_selection.parquet",
                results / "mlp_select_manifest.json", results / "mlp_forecasts.parquet",
                ROOT / "data/panel/panel.parquet", ROOT / "data/panel/panel_manifest.json",
                results / "forecasts.parquet")
    if not all(path.is_file() for path in required):
        print("real parity skipped: ignored real result files are not all present")
        return
    from volab.models import apply_floor, to_total
    from volab.models import baselines, garch, har
    from volab.splits import walk_forward

    real_losses = pd.read_parquet(required[0])
    real_panel = pd.read_parquet(required[4])
    if "date" in real_panel.columns:
        real_panel = real_panel.set_index("date")
    real_panel.index = pd.DatetimeIndex(pd.to_datetime(real_panel.index))
    real_meta = json.loads(required[5].read_text(encoding="utf-8"))
    floor = float(real_meta["training"]["f_min"])
    folds = walk_forward(real_panel.index, real_panel["rv_30d"].notna(), pd.Timestamp("2020-01-01"))
    features = har.har_features(real_panel["rv"])
    target = real_panel["rv_30d_per_session"].to_numpy(dtype=float)
    n_sessions = real_panel["n_sessions"].to_numpy(dtype=float)
    iv_per_session = (baselines.implied_variance(real_panel["vix"]) / real_panel["n_sessions"]).to_numpy()
    m0 = baselines.rolling_mean_rv(real_panel["rv"]).to_numpy(dtype=float)
    garch_model = garch.build_model(garch.pct_returns(real_panel["r_on"], real_panel["r_oc"]))
    recomputed = {model: [] for model in ("M0", "M1", "M2", "M3")}
    for fold in folds:
        idx = fold.forecast_idx
        for model in recomputed:
            if model == "M0":
                raw = to_total(m0[idx], n_sessions[idx])
            elif model == "M3":
                fitted, _ = garch.fit_fold(garch_model, fold.refit_date)
                raw = garch.forecast_fold(fitted, real_panel.index[idx], n_sessions[idx])
            else:
                extra = iv_per_session if model == "M2" else None
                beta = har.fit_fold(features, target, fold.train_idx, extra)
                raw = to_total(har.forecast_fold(beta, features, idx, extra), n_sessions[idx])
            result = apply_floor(raw, floor)
            recomputed[model].append(losses.qlike(real_panel["rv_30d"].to_numpy(dtype=float)[idx], result.total))
    for model, chunks in recomputed.items():
        actual = float(np.concatenate(chunks).mean())
        expected = float(real_losses.loc[real_losses["model"] == model, "qlike"].mean())
        if not np.isclose(actual, expected, rtol=0.0, atol=1e-12):
            raise ValueError(f"real QLIKE parity failed for {model}: {actual} vs {expected}")

    selection = pd.read_parquet(required[1])
    selection_manifest = json.loads(required[2].read_text(encoding="utf-8"))
    configs = {mlp.config_id(cfg): cfg for cfg in mlp.GRID}
    scores = selection.groupby("config")["mean_qlike"].mean()
    chosen, score = mlp.select_config(scores, configs)
    if chosen != selection_manifest.get("config_id") or not np.isclose(
        score, float(selection_manifest.get("validation_mean_qlike", np.nan)), rtol=0.0, atol=1e-12
    ):
        raise ValueError("real M4 selection parity failed")

    m4 = pd.read_parquet(required[3]).sort_values("date").reset_index(drop=True)
    expected_dates = [pd.Timestamp(value) for value in ("2020-01-02", "2020-06-01", "2020-11-27")]
    found = m4.set_index(pd.to_datetime(m4["date"]))
    sampled = 0
    for date in expected_dates:
        if date not in found.index:
            continue
        row = found.loc[date]
        seeds = np.asarray([row.get("seed_0"), row.get("seed_1"), row.get("seed_2")], dtype=float)
        if not np.isfinite(seeds).all() or not np.isclose(float(row["raw_30d"]), float(seeds.mean()), rtol=1e-12, atol=1e-15):
            raise ValueError(f"real M4 seed-mean spot check failed for {date.date()}")
        real_forecasts = pd.read_parquet(required[6])
        m1_realised = real_forecasts.loc[(real_forecasts["model"] == "M1") &
                                          (pd.to_datetime(real_forecasts["date"]) == date), "realised_30d"]
        if len(m1_realised) != 1 or not np.isclose(float(row["realised_30d"]), float(m1_realised.iloc[0]), rtol=0.0, atol=1e-15):
            raise ValueError(f"real M4 realised-target spot check failed for {date.date()}")
        q = float(losses.qlike([row["realised_30d"]], [row["floored_30d"]])[0])
        if not np.isfinite(q):
            raise ValueError(f"real M4 QLIKE spot check failed for {date.date()}")
        sampled += 1
    if sampled < 1:
        raise ValueError("no fixed M4 parity spot-check dates are available")
    print(f"real parity passed: M0–M3 means, M4 {chosen} selection, {sampled} M4 spot dates")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "hf_space" / "data")
    parser.add_argument("--verify-real-parity", action="store_true",
                        help="read-only local comparison against ignored real results; does not build or publish")
    args = parser.parse_args()
    if args.verify_real_parity:
        verify_real_parity()
        return 0
    source_commit = os.environ.get("SOURCE_COMMIT", "")
    build(args.output_dir.resolve(), source_commit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
