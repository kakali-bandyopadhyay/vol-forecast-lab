"""Repository-byte safeguards for the proposed hash-approved HF data artifact."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _inside_git_worktree() -> bool:
    result = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and result.stdout.strip() == "true"


def _is_tracked(path: str) -> bool:
    result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", path],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def test_hashed_fixture_and_space_data_paths_disable_text_normalization() -> None:
    if not _inside_git_worktree():
        import pytest

        pytest.skip("Git attributes can only be checked inside a Git work tree")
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


def test_space_data_is_ignored_or_matches_approved_hashes() -> None:
    if not _inside_git_worktree():
        import pytest

        pytest.skip("artifact publication gate requires a Git work tree")
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "hf_space/data/forecasts.parquet"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode == 0:
        assert "hf_space/data/forecasts.parquet" in result.stdout
        approval_ignored = subprocess.run(
            ["git", "check-ignore", "--no-index", "hf_space/approved.sha256"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert approval_ignored.returncode == 0
        tracked_data = subprocess.run(
            ["git", "ls-files", "--", "hf_space/data"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert not tracked_data.stdout.strip()
        assert not _is_tracked("hf_space/data/forecasts.parquet")
        assert not _is_tracked("hf_space/approved.sha256")
        return

    # After ADR acceptance, the ignore gate is removed and committed artifact files
    # must all be present in the repo-side SHA-256 approval list.
    approval_ignored = subprocess.run(
        ["git", "check-ignore", "--no-index", "hf_space/approved.sha256"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert approval_ignored.returncode != 0
    assert _is_tracked("hf_space/data/forecasts.parquet")
    assert _is_tracked("hf_space/approved.sha256")
    data_dir = REPO_ROOT / "hf_space" / "data"
    approval_file = REPO_ROOT / "hf_space" / "approved.sha256"
    assert data_dir.is_dir()
    assert approval_file.is_file()
    approved = {}
    for line in approval_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative_path = line.split(None, 1)
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        approved[relative_path.lstrip("* ")] = digest.lower()
    actual_files = {path.relative_to(REPO_ROOT).as_posix(): path for path in data_dir.rglob("*") if path.is_file()}
    tracked_data = subprocess.run(
        ["git", "ls-files", "--", "hf_space/data"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert set(tracked_data.stdout.splitlines()) == set(actual_files)
    assert actual_files
    assert set(actual_files) == set(approved)
    for relative_path, path in actual_files.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == approved[relative_path]
