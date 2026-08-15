#!/usr/bin/env python3
"""Fail on Ruff diagnostics introduced by a pull request.

The repository has never been Ruff-clean and ships no Ruff configuration, so a
whole-repository gate could only be satisfied by weakening rules or by baselining
existing debt. Both hide the thing worth knowing: whether this change made it
worse.

This compares the same changed-path set at base and at head and fails only on
diagnostics the head introduced. Inherited and resolved diagnostics are reported
separately and never silently netted against each other, so fixing one old
finding cannot pay for adding a new one.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Final

SCHEMA_VERSION: Final = 1


class RuffDeltaError(RuntimeError):
    """Raised when the comparison cannot be performed at all."""


def diagnostic_key(diagnostic: dict[str, Any], root: Path) -> tuple[str, str, str]:
    """Identity that survives line movement.

    Row and column are deliberately excluded: unrelated edits shift them, and a
    diagnostic that merely moved is not a new diagnostic.
    """

    filename = str(diagnostic.get("filename", ""))
    try:
        relative = Path(filename).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        relative = filename
    code = str(diagnostic.get("code") or "")
    message = str(diagnostic.get("message") or "")
    return relative, code, message


def load_diagnostics(payload: str) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(payload or "[]")
    except json.JSONDecodeError as error:
        raise RuffDeltaError(f"ruff did not emit valid JSON: {error}") from error
    if not isinstance(parsed, list):
        raise RuffDeltaError("ruff JSON output must be a list of diagnostics")
    return [item for item in parsed if isinstance(item, dict)]


def compare_diagnostics(
    base: Counter[tuple[str, str, str]], head: Counter[tuple[str, str, str]]
) -> dict[str, object]:
    introduced = head - base
    resolved = base - head
    inherited = head & base

    def render(counter: Counter[tuple[str, str, str]]) -> list[dict[str, object]]:
        return [
            {"file": key[0], "code": key[1], "message": key[2], "count": count}
            for key, count in sorted(counter.items())
        ]

    errors: list[str] = []
    if introduced:
        total = sum(introduced.values())
        errors.append(f"this change introduces {total} new ruff diagnostic(s)")

    return {
        "head_is_clean": not head,
        "inherited_count": sum(inherited.values()),
        "resolved_count": sum(resolved.values()),
        "introduced_count": sum(introduced.values()),
        "inherited": render(inherited),
        "resolved": render(resolved),
        "introduced": render(introduced),
        "status": "fail" if errors else "pass",
        "errors": errors,
    }


def _run(arguments: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            arguments, cwd=cwd, check=False, capture_output=True, text=True, timeout=600
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuffDeltaError(f"{' '.join(arguments)} failed: {error}") from error


def changed_python_paths(repo: Path, base_sha: str, head_sha: str) -> list[str]:
    result = _run(
        [
            "git",
            "diff",
            "--name-only",
            "--diff-filter=d",
            base_sha,
            head_sha,
            "--",
            "*.py",
        ],
        repo,
    )
    if result.returncode != 0:
        raise RuffDeltaError(
            f"cannot list changed python paths: {result.stderr.strip() or 'git failed'}"
        )
    return sorted(line.strip() for line in result.stdout.splitlines() if line.strip())


def run_ruff(ruff: str, root: Path, paths: list[str]) -> Counter[tuple[str, str, str]]:
    existing = [path for path in paths if (root / path).is_file()]
    if not existing:
        return Counter()
    result = _run([ruff, "check", "--output-format=json", "--", *existing], root)
    if result.returncode not in {0, 1}:
        raise RuffDeltaError(
            f"ruff exited {result.returncode}: {result.stderr.strip()[:400]}"
        )
    return Counter(
        diagnostic_key(diagnostic, root)
        for diagnostic in load_diagnostics(result.stdout)
    )


def build_report(args: argparse.Namespace) -> dict[str, object]:
    repo = args.repo.resolve()
    paths = changed_python_paths(repo, args.base_sha, args.head_sha)
    if not paths:
        return {
            "schema_version": SCHEMA_VERSION,
            "gate": "ruff-delta",
            "ruff_version": _run([args.ruff, "--version"], repo).stdout.strip(),
            "base_sha": args.base_sha,
            "head_sha": args.head_sha,
            "changed_python_paths": [],
            "head_is_clean": True,
            "inherited_count": 0,
            "resolved_count": 0,
            "introduced_count": 0,
            "inherited": [],
            "resolved": [],
            "introduced": [],
            "status": "pass",
            "errors": [],
        }

    head_counts = run_ruff(args.ruff, repo, paths)
    with tempfile.TemporaryDirectory() as scratch:
        base_tree = Path(scratch) / "base"
        added = _run(
            ["git", "worktree", "add", "--detach", str(base_tree), args.base_sha], repo
        )
        if added.returncode != 0:
            raise RuffDeltaError(
                "cannot materialize the comparison base: "
                f"{added.stderr.strip() or 'git worktree failed'}"
            )
        try:
            base_counts = run_ruff(args.ruff, base_tree, paths)
        finally:
            _run(["git", "worktree", "remove", "--force", str(base_tree)], repo)

    report = compare_diagnostics(base_counts, head_counts)
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": "ruff-delta",
        "ruff_version": _run([args.ruff, "--version"], repo).stdout.strip(),
        "base_sha": args.base_sha,
        "head_sha": args.head_sha,
        "changed_python_paths": paths,
        **report,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--repo", type=Path, default=Path())
    parser.add_argument("--ruff", default="ruff")
    parser.add_argument("--output", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        report = build_report(args)
    except RuffDeltaError as error:
        print(f"::error::ruff delta comparison could not be performed: {error}")
        return 2
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    for entry in report["introduced"]:
        assert isinstance(entry, dict)
        print(
            f"::error file={entry['file']}::{entry['code']} "
            f"{entry['message']} (x{entry['count']})"
        )
    for error in report["errors"]:
        print(f"::error::{error}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
