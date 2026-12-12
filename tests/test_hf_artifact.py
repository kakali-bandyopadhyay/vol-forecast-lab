"""Repository-byte safeguards for the proposed hash-approved HF data artifact."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_hashed_fixture_and_space_data_paths_disable_text_normalization() -> None:
    paths = (
        "fixtures/synthetic/data/snapshot_manifest.json",
        "hf_space/data/manifest.json",
        "hf_space/approved.sha256",
    )
    result = subprocess.run(
        ["git", "check-attr", "text", "--", *paths],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    for path in paths:
        assert f"{path}: text: unset" in result.stdout


def test_unapproved_space_data_remains_git_ignored_until_adr_acceptance() -> None:
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "hf_space/data/forecasts.parquet"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "hf_space/data/forecasts.parquet" in result.stdout
