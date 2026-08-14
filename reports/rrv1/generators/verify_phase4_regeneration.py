#!/usr/bin/env python3
"""Recompute Phase 4 copy and regenerated-bundle verification evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import locale
import subprocess
from pathlib import Path
from typing import Any


EXPECTED_COPIED_MANIFEST = "b0be8f123e9c11a20a71daa576783e58a79a9a200734fe743bd72839b48d84c7"
EXPECTED_SOURCE_SHA = "16c0e984bf41e0e99c499dc2e87ab7d9bedf0b6d"
EXPECTED_PROTECTED_HEAD = "d2c91de30d84187f102579fdb324f069702f0bec"
EXPECTED_DIRTY_PATHS = {
    "README.md",
    "docker/Dockerfile",
    "docker/README.md",
    "docs/environment.md",
    "scripts/campaign_ctl.py",
    "scripts/ci/emit_receipt.py",
    "src/offshore_dl/campaigns/__init__.py",
    "src/offshore_dl/campaigns/manifest.py",
    "src/offshore_dl/utils/results.py",
    "tests/test_campaign_manifest.py",
    "tests/test_emit_receipt.py",
}
MANDATORY = {
    "raw_input_checksums.sha256",
    "source_module_checksums.sha256",
    "source.json",
    "configuration.json",
    "preprocessing_manifest.json",
    "output_checksums.sha256",
    "counts.json",
    "feature_schema.json",
    "target.json",
    "missingness.json",
    "unobserved_targets.json",
    "processed_dataset_fingerprint.txt",
    "preprocess_stats.json",
    "historical_comparison.json",
    "raw_input_exclusions.json",
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def digest_value(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def digest_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def git(repo: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def copied_manifest_entries(data_root: Path) -> list[tuple[str, str]]:
    locale.setlocale(locale.LC_COLLATE, "")
    roots = [
        data_root / "processed" / "3w",
        data_root / "processed" / "ganymede",
        data_root / "processed" / "volve",
        data_root / "processed" / "cdf",
        data_root / "raw",
    ]
    files = sorted(
        (path for root in roots for path in root.rglob("*") if path.is_file()),
        key=lambda path: locale.strxfrm(path.relative_to(data_root).as_posix()),
    )
    return [
        (digest_path(path), path.relative_to(data_root).as_posix()) for path in files
    ]


def verify_copied(data_root: Path, evidence_root: Path) -> dict[str, Any]:
    entries = copied_manifest_entries(data_root)
    text = "".join(f"{sha256}  {relative}\n" for sha256, relative in entries)
    output = evidence_root / "historical-copied.recomputed.manifest"
    output.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if digest != EXPECTED_COPIED_MANIFEST:
        raise RuntimeError(f"copied manifest mismatch: {digest}")
    return {
        "manifest_path": str(output),
        "manifest_sha256": digest,
        "file_count": len(entries),
        "total_bytes": sum((data_root / relative).stat().st_size for _, relative in entries),
    }


def protected_state(protected: Path) -> dict[str, Any]:
    branch = git(protected, "rev-parse", "--abbrev-ref", "HEAD")
    head = git(protected, "rev-parse", "HEAD")
    dirty = len(git(protected, "status", "--porcelain").splitlines())
    if (branch, head, dirty) != ("fkmad-improvement", EXPECTED_PROTECTED_HEAD, 1114):
        raise RuntimeError(f"protected tree changed: branch={branch} head={head} dirty={dirty}")
    return {"branch": branch, "head": head, "status_porcelain_count": dirty}


def parse_checksum_manifest(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        sha256, byte_count, logical_path = line.split("  ", 2)
        entries.append(
            {
                "sha256": sha256,
                "byte_count": int(byte_count),
                "logical_path": logical_path,
            }
        )
    if [entry["logical_path"] for entry in entries] != sorted(
        entry["logical_path"] for entry in entries
    ):
        raise RuntimeError(f"checksum manifest is not sorted: {path}")
    return entries


def verify_entries(root: Path, entries: list[dict[str, Any]]) -> None:
    for entry in entries:
        path = root / entry["logical_path"]
        if not path.is_file():
            raise RuntimeError(f"manifest path absent: {path}")
        if path.stat().st_size != entry["byte_count"]:
            raise RuntimeError(f"manifest byte count mismatch: {path}")
        if digest_path(path) != entry["sha256"]:
            raise RuntimeError(f"manifest SHA256 mismatch: {path}")


def verify_source_modules(repo: Path, root: Path) -> None:
    entries = parse_checksum_manifest(root / "source_module_checksums.sha256")
    verify_entries(repo, entries)


def verify_raw_inputs(raw_root: Path, root: Path) -> list[dict[str, Any]]:
    entries = parse_checksum_manifest(root / "raw_input_checksums.sha256")
    verify_entries(raw_root, entries)
    return entries


def verify_dataset(repo: Path, raw_root: Path, dataset_root: Path) -> dict[str, Any]:
    versions = [path for path in dataset_root.iterdir() if path.is_dir()]
    if len(versions) != 1:
        raise RuntimeError(f"expected exactly one version root under {dataset_root}: {versions}")
    root = versions[0]
    absent = sorted(name for name in MANDATORY if not (root / name).is_file())
    if absent:
        raise RuntimeError(f"mandatory artifacts absent under {root}: {absent}")
    manifest = json.loads((root / "preprocessing_manifest.json").read_text(encoding="utf-8"))
    manifest_hash = manifest.pop("manifest_hash")
    if root.name != manifest_hash or digest_value(manifest) != manifest_hash:
        raise RuntimeError(f"preprocessing manifest identity mismatch: {root}")
    source = json.loads((root / "source.json").read_text(encoding="utf-8"))
    if source["source_commit"] != EXPECTED_SOURCE_SHA:
        raise RuntimeError(f"unexpected source commit: {root}")
    verify_source_modules(repo, root)
    raw_entries = verify_raw_inputs(raw_root, root)
    output_entries = parse_checksum_manifest(root / "output_checksums.sha256")
    verify_entries(root, output_entries)
    configuration = json.loads((root / "configuration.json").read_text(encoding="utf-8"))
    configuration_payload = dict(configuration)
    configuration_hash = configuration_payload.pop("configuration_hash")
    if digest_value(configuration_payload) != configuration_hash:
        raise RuntimeError(f"configuration hash mismatch: {root}")
    for key in ("base_config", "data_config"):
        config_path = repo / configuration[key]["logical_path"]
        if digest_path(config_path) != configuration[key]["sha256"]:
            raise RuntimeError(f"configuration input changed: {config_path}")
    feature_schema = json.loads((root / "feature_schema.json").read_text(encoding="utf-8"))
    target = json.loads((root / "target.json").read_text(encoding="utf-8"))
    missingness = json.loads((root / "missingness.json").read_text(encoding="utf-8"))
    counts = json.loads((root / "counts.json").read_text(encoding="utf-8"))
    fingerprint_payload = {
        "fingerprint_schema": "offshore_dl.rrv1_processed_dataset.fingerprint",
        "fingerprint_schema_version": 1,
        "source_commit": source["source_commit"],
        "source_module_manifest_sha256": source[
            "preprocessing_source_module_manifest_sha256"
        ],
        "configuration_hash": configuration_hash,
        "preprocessing_manifest_hash": manifest_hash,
        "raw_inputs": raw_entries,
        "outputs": output_entries,
        "ordered_feature_schema_hash": feature_schema["ordered_feature_schema_hash"],
        "target": target,
        "missingness_aggregate": missingness["aggregate"],
        "counts": counts,
    }
    fingerprint = digest_value(fingerprint_payload)
    recorded_fingerprint = (root / "processed_dataset_fingerprint.txt").read_text(
        encoding="utf-8"
    ).strip()
    if fingerprint != recorded_fingerprint:
        raise RuntimeError(f"processed dataset fingerprint mismatch: {root}")
    files = [path for path in root.rglob("*") if path.is_file()]
    if any(path.stat().st_mode & 0o222 for path in [root, *root.rglob("*")]):
        raise RuntimeError(f"published dataset is writable: {root}")
    return {
        "destination": str(root),
        "file_count": len(files),
        "total_bytes": sum(path.stat().st_size for path in files),
        "output_manifest_sha256": digest_path(root / "output_checksums.sha256"),
        "dataset_fingerprint": fingerprint,
        "rows": counts["total_rows"],
        "well_count": counts.get(
            "well_count", counts.get("unique_physical_well_count", counts.get("asset_count"))
        ),
        "historical": json.loads(
            (root / "historical_comparison.json").read_text(encoding="utf-8")
        ),
    }


def source_worktree_state(repo: Path) -> dict[str, Any]:
    head = git(repo, "rev-parse", "HEAD")
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    paths = {line[3:] for line in status}
    missing_original_paths = EXPECTED_DIRTY_PATHS - paths
    if head != EXPECTED_SOURCE_SHA or missing_original_paths:
        raise RuntimeError(f"source worktree changed: head={head} paths={sorted(paths)}")
    return {
        "head": head,
        "dirty_entry_count": len(status),
        "dirty_paths": sorted(paths),
        "original_11_dirty_paths_still_present": True,
        "additional_concurrent_dirty_paths": sorted(paths - EXPECTED_DIRTY_PATHS),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("copied", "all"), default="all")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--rrv1-root", type=Path, required=True)
    parser.add_argument("--protected", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    rrv1 = args.rrv1_root.resolve()
    evidence = rrv1 / "campaigns" / "evidence" / "phase4-regeneration"
    result: dict[str, Any] = {
        "copied_processed_and_raw": verify_copied(repo / "data", evidence),
        "protected_tree": protected_state(args.protected.resolve()),
    }
    if args.scope == "all":
        result["source_worktree"] = source_worktree_state(repo)
        result["datasets"] = {
            dataset: verify_dataset(
                repo, repo / "data" / "raw", rrv1 / "datasets" / dataset
            )
            for dataset in ("3w", "ganymede", "volve", "cdf")
        }
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
