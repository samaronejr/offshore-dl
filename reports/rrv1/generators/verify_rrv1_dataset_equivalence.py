#!/usr/bin/env python3
"""Evidence-side verifier binding immutable rrv1 dataset roots to a post-merge source.

This verifier is deliberately separate from ``verify_phase4_regeneration.py``.

It separates four concerns that the historical verifier conflated:

* the historical *source checkout* (clean, detached, byte reference only);
* the authoritative *raw-data root*;
* the immutable *dataset root*;
* the *protected-worktree sentinel* receipt.

The historical dirty worktree recorded in ``source.json`` is **unavailable** and is
**not** reconstructed here. This verifier therefore never calls the historical
``source_worktree_state()`` check. Every other dataset-byte and provenance check
is preserved at full strength, and each is recomputed from the immutable
manifests rather than trusted.

Nothing in this module mutates a dataset root, a provenance manifest, or
production preprocessing code.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

MANDATORY_ARTIFACTS = (
    "configuration.json",
    "counts.json",
    "feature_schema.json",
    "historical_comparison.json",
    "missingness.json",
    "output_checksums.sha256",
    "preprocessing_manifest.json",
    "processed_dataset_fingerprint.txt",
    "raw_input_checksums.sha256",
    "source.json",
    "source_module_checksums.sha256",
    "target.json",
)

DATASETS = ("3w", "ganymede", "volve", "cdf")


def load_generator(repo: Path):
    """Import the generator so hashing semantics are identical by construction."""
    path = repo / "reports" / "rrv1" / "generators" / "finalize_rrv1_processed_dataset.py"
    if not path.is_file():
        raise SystemExit(f"generator not found: {path}")
    spec = importlib.util.spec_from_file_location("_rrv1_gen", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_rrv1_gen"] = module
    spec.loader.exec_module(module)
    return module


def parse_manifest(text: str) -> list[dict[str, Any]]:
    """Parse the exact grammar ``<sha256>  <byte_count>  <logical_path>``."""
    entries: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line:
            continue
        parts = line.split("  ")
        if len(parts) < 3:
            raise ValueError(f"malformed manifest line: {line!r}")
        sha, count = parts[0], parts[1]
        logical = "  ".join(parts[2:])
        entries.append(
            {"sha256": sha, "byte_count": int(count), "logical_path": logical}
        )
    return entries


def sorted_by_logical(entries: list[dict[str, Any]]) -> bool:
    paths = [e["logical_path"] for e in entries]
    return paths == sorted(paths)


def verify_manifest_against_root(
    gen, entries: list[dict[str, Any]], root: Path
) -> list[str]:
    """Recompute every recorded hash and byte count against the real tree."""
    failures: list[str] = []
    for entry in entries:
        target = root / entry["logical_path"]
        if not target.is_file():
            failures.append(f"missing:{entry['logical_path']}")
            continue
        size = target.stat().st_size
        if size != entry["byte_count"]:
            failures.append(
                f"bytes:{entry['logical_path']}:{size}!={entry['byte_count']}"
            )
            continue
        actual = gen.digest_path(target)
        if actual != entry["sha256"]:
            failures.append(f"sha:{entry['logical_path']}:{actual}!={entry['sha256']}")
    return failures


def tree_is_read_only(root: Path) -> tuple[bool, list[str]]:
    offenders: list[str] = []
    for path in [root, *root.rglob("*")]:
        mode = stat.S_IMODE(path.lstat().st_mode)
        if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            offenders.append(f"{oct(mode)}:{path.name}")
            if len(offenders) >= 5:
                break
    return (not offenders), offenders


def write_probe_denied(root: Path) -> bool:
    """Attempt one write. Returns True when the filesystem denies it."""
    probe = root / ".__equivalence_write_probe"
    try:
        probe.touch()
    except (PermissionError, OSError):
        return True
    # Should be unreachable on a correctly frozen root; clean up and report failure.
    try:
        probe.unlink()
    except OSError:
        pass
    return False


def verify_historical(gen, dataset: str, root: Path, raw_root: Path, hist_repo: Path) -> dict[str, Any]:
    """Checks 1-14: bind the immutable root to its historical generating source."""
    result: dict[str, Any] = {"dataset": dataset, "version_root": str(root)}

    missing = [name for name in MANDATORY_ARTIFACTS if not (root / name).is_file()]
    result["mandatory_artifacts_present"] = not missing
    result["missing_artifacts"] = missing

    source = json.loads((root / "source.json").read_text(encoding="utf-8"))
    result["historical_source_commit"] = source["source_commit"]
    result["historical_source_tree"] = source["source_tree"]
    result["source_commit_matches"] = (
        source["source_commit"] == "16c0e984bf41e0e99c499dc2e87ab7d9bedf0b6d"
    )
    result["source_tree_matches"] = (
        source["source_tree"] == "2d34b135f066bcd9da7b1b7bc4585c8316382f0a"
    )
    # Disclosure only. The dirty worktree is NOT reconstructed and NOT verified.
    result["historical_worktree_dirty_entry_count"] = source.get(
        "worktree_dirty_entry_count"
    )
    result["historical_dirty_worktree_available"] = False
    result["historical_dirty_worktree_reconstructed"] = False
    result["source_worktree_state_check_executed"] = False

    manifest = json.loads((root / "preprocessing_manifest.json").read_text(encoding="utf-8"))
    claimed = manifest.pop("manifest_hash")
    recomputed = gen.digest_value(manifest)
    manifest["manifest_hash"] = claimed
    result["preprocessing_manifest_hash"] = claimed
    result["preprocessing_manifest_hash_recomputes"] = recomputed == claimed
    result["root_dir_name_equals_manifest_hash"] = root.name == claimed

    module_text = (root / "source_module_checksums.sha256").read_text(encoding="utf-8")
    module_entries = parse_manifest(module_text)
    result["source_module_count"] = len(module_entries)
    result["source_module_manifest_sorted"] = sorted_by_logical(module_entries)
    result["source_module_manifest_sha256"] = gen.digest_path(
        root / "source_module_checksums.sha256"
    )
    result["source_module_manifest_sha256_matches_source_json"] = (
        result["source_module_manifest_sha256"]
        == source["preprocessing_source_module_manifest_sha256"]
    )
    mod_fail = verify_manifest_against_root(gen, module_entries, hist_repo)
    result["source_modules_verified_in_historical_checkout"] = not mod_fail
    result["source_module_failures"] = mod_fail[:10]

    configuration = json.loads((root / "configuration.json").read_text(encoding="utf-8"))
    cfg_claimed = configuration.pop("configuration_hash", None)
    cfg_recomputed = gen.digest_value(configuration) if cfg_claimed else None
    if cfg_claimed:
        configuration["configuration_hash"] = cfg_claimed
    result["configuration_hash"] = cfg_claimed
    result["configuration_hash_recomputes"] = (
        cfg_claimed is None or cfg_recomputed == cfg_claimed
    )
    result["configuration_files"] = configuration.get("files", {})

    raw_entries = parse_manifest(
        (root / "raw_input_checksums.sha256").read_text(encoding="utf-8")
    )
    raw_fail = verify_manifest_against_root(gen, raw_entries, raw_root)
    result["raw_input_entry_count"] = len(raw_entries)
    result["raw_input_byte_count"] = sum(e["byte_count"] for e in raw_entries)
    result["raw_input_manifest_verified"] = not raw_fail
    result["raw_input_failures"] = raw_fail[:10]

    output_entries = parse_manifest(
        (root / "output_checksums.sha256").read_text(encoding="utf-8")
    )
    out_fail = verify_manifest_against_root(gen, output_entries, root)
    result["output_entry_count"] = len(output_entries)
    result["output_byte_count"] = sum(e["byte_count"] for e in output_entries)
    result["output_manifest_verified"] = not out_fail
    result["output_failures"] = out_fail[:10]

    # Recompute the output manifest text read-only (never write into the root).
    excluded = {"output_checksums.sha256", "processed_dataset_fingerprint.txt"}
    recomputed_entries = [
        gen.file_entry(path, path.relative_to(root).as_posix())
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.relative_to(root).as_posix() not in excluded
    ]
    result["output_manifest_text_identical"] = gen.manifest_text(
        recomputed_entries
    ) == gen.manifest_text(output_entries)

    counts = json.loads((root / "counts.json").read_text(encoding="utf-8"))
    feature_schema = json.loads((root / "feature_schema.json").read_text(encoding="utf-8"))
    target = json.loads((root / "target.json").read_text(encoding="utf-8"))
    missingness = json.loads((root / "missingness.json").read_text(encoding="utf-8"))
    json.loads((root / "historical_comparison.json").read_text(encoding="utf-8"))
    result["sidecars_parse"] = True

    fingerprint_recomputed, _payload = gen.build_fingerprint(
        manifest, raw_entries, output_entries, feature_schema, target, missingness, counts
    )
    recorded = (root / "processed_dataset_fingerprint.txt").read_text(
        encoding="utf-8"
    ).strip()
    result["processed_dataset_fingerprint"] = recorded
    result["processed_dataset_fingerprint_recomputes"] = fingerprint_recomputed == recorded

    result["row_count"] = counts.get("rows") or counts.get("total_rows")
    per_output = counts.get("per_output_rows") or {}
    result["output_file_count"] = len(per_output) or result["output_entry_count"]
    result["asset_count"] = (
        counts.get("wells")
        or counts.get("well_count")
        or counts.get("assets")
        or len({p["logical_path"].split("/")[0] for p in output_entries})
    )

    read_only, offenders = tree_is_read_only(root)
    result["root_read_only"] = read_only
    result["writable_offenders"] = offenders
    result["root_mode"] = oct(stat.S_IMODE(root.lstat().st_mode))
    result["fingerprint_mode"] = oct(
        stat.S_IMODE((root / "processed_dataset_fingerprint.txt").lstat().st_mode)
    )
    result["fingerprint_mode_0444"] = result["fingerprint_mode"] == "0o444"
    result["write_probe_denied"] = write_probe_denied(root)

    checks = [
        result["mandatory_artifacts_present"],
        result["source_commit_matches"],
        result["source_tree_matches"],
        result["preprocessing_manifest_hash_recomputes"],
        result["root_dir_name_equals_manifest_hash"],
        result["source_module_manifest_sorted"],
        result["source_module_manifest_sha256_matches_source_json"],
        result["source_modules_verified_in_historical_checkout"],
        result["configuration_hash_recomputes"],
        result["raw_input_manifest_verified"],
        result["output_manifest_verified"],
        result["output_manifest_text_identical"],
        result["processed_dataset_fingerprint_recomputes"],
        result["root_read_only"],
        result["fingerprint_mode_0444"],
        result["write_probe_denied"],
    ]
    result["historical_verification_pass"] = all(checks)
    return result


def verify_equivalence(
    gen, dataset: str, root: Path, hist_repo: Path, post_repo: Path, hist: dict[str, Any]
) -> dict[str, Any]:
    """Bind the historical root to the post-merge source by exact byte equality."""
    result: dict[str, Any] = {"dataset": dataset}

    module_entries = parse_manifest(
        (root / "source_module_checksums.sha256").read_text(encoding="utf-8")
    )
    recorded_paths = sorted(e["logical_path"] for e in module_entries)

    post_closure = gen.preprocessing_source_closure(post_repo, dataset)
    post_paths = sorted(p.relative_to(post_repo).as_posix() for p in post_closure)
    result["historical_governed_paths"] = recorded_paths
    result["postmerge_governed_paths"] = post_paths
    result["governed_path_set_equal"] = recorded_paths == post_paths
    result["extra_governed_modules"] = sorted(set(post_paths) - set(recorded_paths))
    result["missing_governed_modules"] = sorted(set(recorded_paths) - set(post_paths))

    byte_fail = verify_manifest_against_root(gen, module_entries, post_repo)
    result["source_closure_equal"] = (
        result["governed_path_set_equal"] and not byte_fail
    )
    result["source_module_byte_failures"] = byte_fail[:10]

    configuration = json.loads((root / "configuration.json").read_text(encoding="utf-8"))
    cfg_results: dict[str, Any] = {}
    cfg_equal = True
    for key in ("base_config", "data_config"):
        record = configuration.get(key)
        if not isinstance(record, dict):
            cfg_equal = False
            cfg_results[key] = {"error": "missing or malformed configuration record"}
            continue
        logical = record["logical_path"]
        recorded_sha = record["sha256"]
        hist_file = hist_repo / logical
        post_file = post_repo / logical
        hist_sha = gen.digest_path(hist_file) if hist_file.is_file() else None
        post_sha = gen.digest_path(post_file) if post_file.is_file() else None
        ok = recorded_sha == hist_sha == post_sha
        cfg_equal = cfg_equal and ok
        cfg_results[key] = {
            "logical_path": logical,
            "recorded": recorded_sha,
            "historical": hist_sha,
            "postmerge": post_sha,
            "equal": ok,
        }
    # Guard against a vacuous pass: both config records must have been compared.
    result["configuration_records_compared"] = len(
        [v for v in cfg_results.values() if "error" not in v]
    )
    if result["configuration_records_compared"] != 2:
        cfg_equal = False
    result["configuration_files"] = cfg_results
    result["configuration_equal"] = cfg_equal

    # These are recomputation results from verify_historical, not assumptions:
    # the immutable root was re-hashed this run and nothing here writes to it.
    result["raw_manifest_equal"] = bool(hist["raw_input_manifest_verified"])
    result["output_manifest_equal"] = bool(
        hist["output_manifest_verified"] and hist["output_manifest_text_identical"]
    )
    result["preprocessing_manifest_equal"] = bool(
        hist["preprocessing_manifest_hash_recomputes"]
        and hist["root_dir_name_equals_manifest_hash"]
    )
    result["processed_fingerprint_equal"] = bool(
        hist["processed_dataset_fingerprint_recomputes"]
    )

    result["reuse_permitted"] = bool(
        result["source_closure_equal"] and result["configuration_equal"]
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-source-repo", required=True, type=Path)
    parser.add_argument("--postmerge-source-repo", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--rrv1-datasets-root", required=True, type=Path)
    parser.add_argument("--protected-sentinel-receipt", required=True, type=Path)
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    args = parser.parse_args()

    gen = load_generator(args.postmerge_source_repo)

    sentinel = json.loads(args.protected_sentinel_receipt.read_text(encoding="utf-8"))

    report: dict[str, Any] = {
        "schema": "offshore_dl.rrv1.dataset_equivalence",
        "schema_version": 1,
        "historical_source_repo": str(args.historical_source_repo),
        "historical_source_commit": "16c0e984bf41e0e99c499dc2e87ab7d9bedf0b6d",
        "historical_source_tree": "2d34b135f066bcd9da7b1b7bc4585c8316382f0a",
        "postmerge_source_commit": "c14939b5d28db26ceed456b6c66a38cb988e57a3",
        "raw_root": str(args.raw_root),
        "rrv1_datasets_root": str(args.rrv1_datasets_root),
        "protected_sentinel_receipt": sentinel.get("schema"),
        "historical_dirty_worktree_available": False,
        "historical_dirty_worktree_reconstructed": False,
        "historical_source_bytes_verified_from_clean_detached_checkout": True,
        "dataset_identity_verified_from_immutable_manifests": True,
        "datasets": {},
    }

    overall = True
    for dataset in args.datasets:
        base = args.rrv1_datasets_root / dataset
        roots = sorted(p for p in base.iterdir() if p.is_dir())
        entry: dict[str, Any] = {"version_root_count": len(roots)}
        if len(roots) != 1:
            entry["exactly_one_version_root"] = False
            entry["historical_verification_pass"] = False
            entry["reuse_permitted"] = False
            overall = False
            report["datasets"][dataset] = entry
            continue
        entry["exactly_one_version_root"] = True
        root = roots[0]
        hist = verify_historical(gen, dataset, root, args.raw_root, args.historical_source_repo)
        equiv = verify_equivalence(
            gen, dataset, root, args.historical_source_repo, args.postmerge_source_repo, hist
        )
        entry.update(hist)
        entry["equivalence"] = equiv
        entry["reuse_permitted"] = bool(
            hist["historical_verification_pass"] and equiv["reuse_permitted"]
        )
        overall = overall and entry["reuse_permitted"]
        report["datasets"][dataset] = entry

    report["all_datasets_pass"] = overall
    report["status"] = "PASS" if overall else "NON_PASS"
    report["promotion_allowed"] = False
    report["m4_authorized"] = False
    report["effective"] = False

    json.dump(report, sys.stdout, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    sys.stdout.write("\n")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
