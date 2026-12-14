"""Verify a synthetic HF rebuild against the reviewed payload across CPU variants."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_float_dtype

ATOL = 1e-9
ARTIFACT_FILES = {
    "forecasts.parquet",
    "m4_seeds.parquet",
    "losses.parquet",
    "manifest.json",
}
TOLERANT_MANIFEST_FIELDS = {
    "f_min",
    "model_config.m4_validation_mean_qlike",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_payload(root: Path) -> dict:
    actual_files = {path.name for path in root.iterdir() if path.is_file()}
    if actual_files != ARTIFACT_FILES:
        raise ValueError(f"unexpected artifact file set in {root}: {sorted(actual_files)}")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    hashes = manifest.get("files")
    expected_tables = ARTIFACT_FILES - {"manifest.json"}
    if not isinstance(hashes, dict) or set(hashes) != expected_tables:
        raise ValueError(f"manifest table hash set is invalid in {root}")
    for name, expected_hash in hashes.items():
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            raise ValueError(f"invalid SHA-256 for {name} in {root}/manifest.json")
        if _sha256(root / name) != expected_hash:
            raise ValueError(f"manifest SHA-256 mismatch for {root / name}")
    return manifest


def _compare_manifest(expected, rebuilt, path: str = "") -> None:
    if isinstance(expected, dict):
        if not isinstance(rebuilt, dict) or set(expected) != set(rebuilt):
            raise ValueError(f"manifest keys differ at {path or '<root>'}")
        if path == "files":
            return  # Each manifest's own table hashes were verified against its files above.
        for key in expected:
            child = f"{path}.{key}" if path else key
            _compare_manifest(expected[key], rebuilt[key], child)
        return
    if type(expected) is float and path in TOLERANT_MANIFEST_FIELDS:
        if type(rebuilt) is not float or not math.isclose(expected, rebuilt, rel_tol=0.0, abs_tol=ATOL):
            raise ValueError(f"manifest value differs at {path}: {expected} vs {rebuilt}")
        return
    if type(expected) is not type(rebuilt) or expected != rebuilt:
        raise ValueError(f"manifest value differs at {path}: {expected!r} vs {rebuilt!r}")


def _compare_table(expected_path: Path, rebuilt_path: Path) -> None:
    expected = pd.read_parquet(expected_path)
    rebuilt = pd.read_parquet(rebuilt_path)
    if list(expected.columns) != list(rebuilt.columns):
        raise ValueError(f"column order differs for {expected_path.name}")
    if len(expected) != len(rebuilt):
        raise ValueError(f"row count differs for {expected_path.name}: {len(expected)} vs {len(rebuilt)}")

    max_abs = 0.0
    for column in expected.columns:
        left, right = expected[column], rebuilt[column]
        if left.dtype != right.dtype:
            raise ValueError(f"dtype differs for {expected_path.name}.{column}: {left.dtype} vs {right.dtype}")
        if is_float_dtype(left.dtype) and not is_bool_dtype(left.dtype):
            left_values = left.to_numpy(dtype=np.float64)
            right_values = right.to_numpy(dtype=np.float64)
            if not np.isfinite(left_values).all() or not np.isfinite(right_values).all():
                raise ValueError(f"non-finite values in {expected_path.name}.{column}")
            delta = np.abs(left_values - right_values)
            column_max = float(delta.max(initial=0.0))
            max_abs = max(max_abs, column_max)
            if np.any(delta > ATOL):
                raise ValueError(
                    f"numeric values exceed {ATOL:g} tolerance in {expected_path.name}.{column}; "
                    f"max_abs_diff={column_max:.3g}"
                )
        elif not left.equals(right):
            raise ValueError(f"values differ in {expected_path.name}.{column}")
    print(f"{expected_path.name}: {len(expected)} rows; max_abs_numeric_diff={max_abs:.3g}")


def verify(approved_dir: Path, rebuilt_dir: Path) -> None:
    approved = approved_dir.resolve()
    rebuilt = rebuilt_dir.resolve()
    approved_manifest = _check_payload(approved)
    rebuilt_manifest = _check_payload(rebuilt)
    _compare_manifest(approved_manifest, rebuilt_manifest)
    for name in sorted(ARTIFACT_FILES - {"manifest.json"}):
        _compare_table(approved / name, rebuilt / name)
    print(f"artifact rebuild matches reviewed payload within absolute tolerance {ATOL:g}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-dir", type=Path, required=True)
    parser.add_argument("--rebuilt-dir", type=Path, required=True)
    args = parser.parse_args()
    verify(args.approved_dir, args.rebuilt_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
