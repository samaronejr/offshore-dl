#!/usr/bin/env python3
"""Compare a hosted CPU measurement against the committed hosted baseline.

The manual post-merge lane measures an exact source SHA. Proving the measurement
was internally consistent is not the same as proving it matches the baseline the
repository claims, so this performs the exact set comparison and fails when the
sets differ.

The manual lane carries no pull-request body, so no resolved-node declaration can
exist. Every node that disappears from the baseline is therefore undeclared by
construction and is reported as such rather than silently accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

SCHEMA_VERSION: Final = 1


def read_nodes(path: Path, description: str) -> tuple[set[str], list[str]]:
    """Return node IDs and any read errors, ignoring comments and blank lines."""

    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return set(), [f"{description} does not exist: {path}"]
    except OSError as error:
        return set(), [f"cannot read {description} {path}: {error}"]
    return {
        line
        for raw in text.splitlines()
        if (line := raw.strip()) and not line.startswith("#")
    }, []


def read_summary(path: Path) -> tuple[dict[str, Any], list[str]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, [f"collection summary does not exist: {path}"]
    except (OSError, json.JSONDecodeError) as error:
        return {}, [f"cannot read collection summary {path}: {error}"]
    if not isinstance(payload, dict):
        return {}, ["collection summary must contain a JSON object"]
    return payload, []


def _optional_int(payload: dict[str, Any], key: str) -> int | None:
    value = payload.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def compare_sets(
    measured: set[str], committed: set[str], summary: dict[str, Any]
) -> dict[str, object]:
    """Pure comparison so the rule is testable without a runner or git."""

    errors: list[str] = []
    new_nodes = sorted(measured - committed)
    resolved_nodes = sorted(committed - measured)
    collection_errors = _optional_int(summary, "collection_errors")
    pytest_exit_code = _optional_int(summary, "pytest_exit_code")
    selected = _optional_int(summary, "selected")
    failed = _optional_int(summary, "failed")

    if summary.get("infrastructure_error"):
        errors.append(f"pytest infrastructure error: {summary['infrastructure_error']}")
    if collection_errors != 0:
        errors.append("collection_errors must equal 0")
    if pytest_exit_code not in {0, 1}:
        errors.append("pytest exit code must be 0 or 1 for a valid measurement")
    if selected is None or selected <= 0:
        errors.append("selected test count must be a positive integer")
    if failed is None or failed != len(measured):
        errors.append("failed count must equal the exact measured failed-node set")
    if new_nodes:
        errors.append(
            "measurement introduced hosted failed-node IDs absent from the baseline: "
            + ", ".join(new_nodes)
        )
    if resolved_nodes:
        errors.append(
            "baseline node IDs did not fail and no declaration can exist on a manual "
            "run: " + ", ".join(resolved_nodes)
        )
    if measured != committed:
        errors.append(
            "measured hosted failed-node set must exactly equal the committed baseline"
        )

    return {
        "measured_failed_node_ids": sorted(measured),
        "committed_failed_node_ids": sorted(committed),
        "new_failure_node_ids": new_nodes,
        "resolved_node_ids": resolved_nodes,
        "undeclared_resolved_node_ids": resolved_nodes,
        "collection_errors": collection_errors,
        "pytest_exit_code": pytest_exit_code,
        "selected": selected,
        "failed": failed,
        "verdict": "fail" if errors else "pass",
        "errors": errors,
    }


def _command(*arguments: str) -> str | None:
    try:
        result = subprocess.run(
            arguments, check=False, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def build_comparison(args: argparse.Namespace) -> dict[str, object]:
    summary, summary_errors = read_summary(args.summary)
    measured, measured_errors = read_nodes(args.failed_nodes, "measured failed-node set")
    committed, committed_errors = read_nodes(args.baseline, "committed hosted baseline")

    result = compare_sets(measured, committed, summary)
    errors = [
        *summary_errors,
        *measured_errors,
        *committed_errors,
        *list(result["errors"]),
    ]
    result["errors"] = errors
    result["verdict"] = "fail" if errors else "pass"

    return {
        "schema_version": SCHEMA_VERSION,
        "gate": "hosted-cpu-baseline-comparison",
        "source_sha": _command("git", "rev-parse", "HEAD"),
        "repository_tree_hash": _command("git", "rev-parse", "HEAD^{tree}"),
        "github_sha": os.environ.get("GITHUB_SHA"),
        "runner_image_name": os.environ.get("RUNNER_IMAGE_NAME"),
        "runner_image_os": os.environ.get("ImageOS"),
        "runner_image_version": os.environ.get("ImageVersion"),
        "runner_arch": os.environ.get("RUNNER_ARCH"),
        "python_version": platform.python_version(),
        "python_full_version": sys.version,
        "cpu_lock_sha256": _sha256(args.cpu_lock),
        "verification_lock_sha256": _sha256(args.verification_lock),
        "cpu_verification_lockset": {
            "base": _sha256(args.cpu_lock),
            "verification": _sha256(args.verification_lock),
        },
        "partition_manifest_sha256": _sha256(args.partition_manifest),
        **result,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--failed-nodes", type=Path, required=True)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("tests/baselines/inherited_failures_hosted_cpu_py311.txt"),
    )
    parser.add_argument("--cpu-lock", type=Path, required=True)
    parser.add_argument("--verification-lock", type=Path, required=True)
    parser.add_argument("--partition-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    comparison = build_comparison(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(comparison, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(comparison, indent=2, sort_keys=True))
    for error in comparison["errors"]:
        print(f"::error::{error}")
    return 0 if comparison["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
