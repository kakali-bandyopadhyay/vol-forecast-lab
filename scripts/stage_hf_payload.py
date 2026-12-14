"""Validate the approved Hugging Face release set and assemble a clean Space tree."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "hf_space"
DEFAULT_STAGE = SPACE / "staging"
CLASSIFICATION = "SYNTHETIC – not market data"
RELEASE_FILES = {
    "README.md", "app.py", "requirements.txt", "LICENSE",
    "data/forecasts.parquet", "data/m4_seeds.parquet", "data/losses.parquet", "data/manifest.json",
}
APPROVED_PATHS = {
    "hf_space/data/forecasts.parquet", "hf_space/data/m4_seeds.parquet",
    "hf_space/data/losses.parquet", "hf_space/data/manifest.json",
}
APPROVAL_ORDER = [
    "hf_space/data/forecasts.parquet", "hf_space/data/m4_seeds.parquet",
    "hf_space/data/losses.parquet", "hf_space/data/manifest.json",
]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _approved_hashes() -> dict[str, str]:
    path = SPACE / "approved.sha256"
    if not path.is_file():
        raise ValueError("Missing repo-side hf_space/approved.sha256")
    approved: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-f]{64})  (hf_space/data/[A-Za-z0-9_.-]+)", line)
        if not match:
            raise ValueError("Approval file must use ordered sha256sum lines for hf_space/data files")
        digest, relative = match.groups()
        if relative in approved:
            raise ValueError(f"Duplicate approval entry: {relative}")
        approved[relative] = digest
    if set(approved) != APPROVED_PATHS or list(approved) != APPROVAL_ORDER:
        raise ValueError("Approval file must contain the four expected files in the reviewed order")
    return approved


def _assert_adr_accepted() -> None:
    adr = (ROOT / "docs/adr/0013-synthetic-demo-publication.md").read_text(encoding="utf-8")
    status = re.search(r"^\*\*Status:\*\*\s*([^·\n]+)", adr, flags=re.MULTILINE)
    if not status or status.group(1).strip().lower() != "accepted":
        raise ValueError("Publication blocked: ADR 0013 must be Accepted before staging")


def _check_tracked(paths: set[str]) -> None:
    result = subprocess.run(["git", "ls-files", "--error-unmatch", *sorted(paths)], cwd=ROOT,
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise ValueError("Artifact and approval files must be committed before release staging")
    tracked_space = subprocess.run(["git", "ls-files", "--", "hf_space"], cwd=ROOT,
                                   capture_output=True, text=True, check=True).stdout.splitlines()
    allowed_tracked = {f"hf_space/{name}" for name in RELEASE_FILES} | {"hf_space/approved.sha256"}
    if set(tracked_space) != allowed_tracked:
        raise ValueError(f"Tracked Space source set differs from release allowlist: {sorted(set(tracked_space) ^ allowed_tracked)}")
    for path in ("hf_space/data/", "hf_space/approved.sha256"):
        ignored = subprocess.run(["git", "check-ignore", "--no-index", path], cwd=ROOT,
                                 capture_output=True, text=True, check=False)
        if ignored.returncode == 0:
            raise ValueError(f"Remove the pre-acceptance .gitignore rule before publishing: {path}")


def validate() -> dict:
    _assert_adr_accepted()
    approved = _approved_hashes()
    _check_tracked(set(approved) | {"hf_space/approved.sha256"})
    actual_data = {path.relative_to(ROOT).as_posix() for path in (SPACE / "data").rglob("*") if path.is_file()}
    if actual_data != APPROVED_PATHS:
        raise ValueError(f"Artifact data directory has extra or missing files: {sorted(actual_data ^ APPROVED_PATHS)}")
    for relative, expected in approved.items():
        path = ROOT / relative
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(f"Artifact approval mismatch: {relative}")

    manifest_path = SPACE / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Unsupported artifact schema")
    if manifest.get("data_classification") != CLASSIFICATION:
        raise ValueError("Artifact classification does not exactly match fixture metadata")
    fixture = json.loads((ROOT / "fixtures/synthetic/data/snapshot_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("fixture_generator") != fixture.get("generator") or manifest.get("data_generating_process") != fixture.get("data_generating_process"):
        raise ValueError("Artifact generator provenance differs from the committed fixture manifest")
    if manifest.get("fixture_id") not in fixture.get("snapshots", {}):
        raise ValueError("Artifact fixture id is not in the committed synthetic manifest")
    expected_fixture_hashes = {}
    for source in fixture["snapshots"][manifest["fixture_id"]]["sources"].values():
        for item in source["files"]:
            expected_fixture_hashes[f"snapshots/{manifest['fixture_id']}/{item['file_name']}"] = item["sha256"]
    if manifest.get("fixture_files") != expected_fixture_hashes:
        raise ValueError("Artifact fixture hash list differs from committed fixture truth")
    if manifest.get("files") != {name.removeprefix("hf_space/data/"): digest for name, digest in approved.items()
                                if name != "hf_space/data/manifest.json"}:
        raise ValueError("Manifest table hashes do not agree with approved table hashes")

    # Deny-list comes from repository truth, not timestamp shape or hand-maintained ID guesses.
    real_manifest_path = ROOT / "data/snapshot_manifest.json"
    real_manifest = json.loads(real_manifest_path.read_text(encoding="utf-8"))
    deny_strings = set(real_manifest.get("snapshots", {}))
    for snapshot in real_manifest.get("snapshots", {}).values():
        for source in snapshot.get("sources", {}).values():
            if source.get("url", "").startswith(("http://", "https://")):
                deny_strings.add(source["url"])
    protected_names = (
        ".env", "mlruns/", "data/snapshots/", "data/panel/", "results/forecasts.parquet",
        "results/mlp_forecasts.parquet", "results/har_inputs.parquet", "results/losses.parquet",
    )
    text_files = ("README.md", "app.py", "requirements.txt", "LICENSE", "data/manifest.json")
    for relative in text_files:
        content = (SPACE / relative).read_text(encoding="utf-8")
        for forbidden in deny_strings:
            if forbidden and forbidden in content:
                raise ValueError(f"Protected real-data identifier/source found in {relative}")
        for forbidden in protected_names:
            if forbidden in content:
                raise ValueError(f"Protected path reference found in {relative}")
        if re.search(r"(?:hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{24,})", content):
            raise ValueError(f"Credential-shaped value found in {relative}")
    import sys
    sys.path.insert(0, str(SPACE))
    from app import load_artifact
    load_artifact(SPACE / "data")
    return {"manifest": manifest, "approved": approved}


def stage(destination: Path = DEFAULT_STAGE) -> None:
    validated = validate()
    destination = destination.resolve()
    if destination == ROOT or ROOT not in destination.parents:
        raise ValueError("Staging directory must be inside this repository")
    if destination == SPACE or destination == SPACE / "data":
        raise ValueError("Refusing to replace the Space source or data directory")
    if destination.exists():
        shutil.rmtree(destination)
    for relative in sorted(RELEASE_FILES):
        source = SPACE / relative
        target = destination / relative
        if not source.is_file():
            raise ValueError(f"Missing allowlisted release file: {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    actual = {path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()}
    if actual != RELEASE_FILES:
        raise ValueError(f"Staged file set differs from allowlist: {sorted(actual ^ RELEASE_FILES)}")
    for relative, expected in validated["approved"].items():
        if relative.startswith("hf_space/data/"):
            staged = destination / relative.removeprefix("hf_space/")
            if _sha(staged) != expected:
                raise ValueError(f"Staged artifact changed during copy: {relative}")
    print(f"Validated and staged {len(actual)} allowlisted files to {destination}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        validate()
        print("Publication payload validated")
    else:
        stage(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
