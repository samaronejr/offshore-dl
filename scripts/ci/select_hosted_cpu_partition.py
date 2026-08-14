#!/usr/bin/env python3
"""Validate and execute the manifest-defined hosted CPU pytest partition."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
from typing import Final, Literal, Sequence
import xml.etree.ElementTree as ET


ROOT: Final = Path(__file__).resolve().parents[2]
PARTITION_ID: Final = "hosted-cpu-py311"
SUMMARY_ENV: Final = "HOSTED_CPU_PYTEST_SUMMARY"
FAILED_NODES_ENV: Final = "HOSTED_CPU_FAILED_NODES"
MANIFEST_SHA_ENV: Final = "HOSTED_CPU_MANIFEST_SHA256"
COMMAND_ENV: Final = "HOSTED_CPU_EXACT_PYTEST_COMMAND"


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class ManifestEntry:
    action: Literal["ignore", "deselect"]
    target: str
    line_number: int

    @property
    def test_path(self) -> str:
        return self.target.split("::", 1)[0]

    @property
    def pytest_argument(self) -> str:
        option = "--ignore" if self.action == "ignore" else "--deselect"
        return f"{option}={self.target}"


def _manifest_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validated_test_path(entry: ManifestEntry) -> Path:
    relative = PurePosixPath(entry.test_path)
    if (
        relative.is_absolute()
        or not relative.parts
        or relative.parts[0] != "tests"
        or ".." in relative.parts
    ):
        raise ManifestError(
            f"line {entry.line_number}: target must be a repository-relative tests/ path"
        )
    path = ROOT.joinpath(*relative.parts)
    if not path.is_file():
        raise ManifestError(
            f"line {entry.line_number}: referenced test path does not exist: "
            f"{entry.test_path}"
        )
    return path


def read_manifest(path: Path) -> list[ManifestEntry]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ManifestError(f"cannot read partition manifest {path}: {error}") from error

    entries: list[ManifestEntry] = []
    seen: set[tuple[str, str]] = set()
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or fields[0] not in {"ignore", "deselect"}:
            raise ManifestError(
                f"line {line_number}: expected 'ignore PATH' or "
                "'deselect PYTEST_NODE_PREFIX'"
            )
        action, target = fields
        if not target or any(character.isspace() for character in target):
            raise ManifestError(
                f"line {line_number}: targets must be non-empty and contain no whitespace"
            )
        if action == "ignore" and "::" in target:
            raise ManifestError(
                f"line {line_number}: ignore applies to a complete test module path"
            )
        key = (action, target)
        if key in seen:
            raise ManifestError(f"line {line_number}: duplicate manifest entry: {line}")
        seen.add(key)
        entry = ManifestEntry(action=action, target=target, line_number=line_number)
        _validated_test_path(entry)
        entries.append(entry)

    if not entries:
        raise ManifestError("partition manifest contains no selection entries")
    return entries


def build_pytest_arguments(entries: Sequence[ManifestEntry]) -> list[str]:
    return [entry.pytest_argument for entry in entries]


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_lines(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


_deselected_nodes: set[str] = set()
_collection_error_nodes: set[str] = set()
_passed_nodes: set[str] = set()
_failed_nodes: set[str] = set()
_skipped_nodes: set[str] = set()
_xfailed_nodes: set[str] = set()
_xpassed_nodes: set[str] = set()
_selected_count: int | None = None


def pytest_deselected(items: Sequence[object]) -> None:
    _deselected_nodes.update(str(getattr(item, "nodeid")) for item in items)


def pytest_collectreport(report: object) -> None:
    if bool(getattr(report, "failed", False)):
        _collection_error_nodes.add(str(getattr(report, "nodeid", "<unknown>")))


def pytest_collection_finish(session: object) -> None:
    global _selected_count
    _selected_count = len(getattr(session, "items"))


def pytest_runtest_logreport(report: object) -> None:
    node_id = str(getattr(report, "nodeid"))
    when = str(getattr(report, "when"))
    was_xfail = hasattr(report, "wasxfail")

    if bool(getattr(report, "failed", False)):
        _failed_nodes.add(node_id)
        return
    if when == "setup" and bool(getattr(report, "skipped", False)):
        if was_xfail:
            _xfailed_nodes.add(node_id)
        else:
            _skipped_nodes.add(node_id)
        return
    if when != "call":
        return
    if was_xfail:
        if bool(getattr(report, "skipped", False)):
            _xfailed_nodes.add(node_id)
        elif bool(getattr(report, "passed", False)):
            _xpassed_nodes.add(node_id)
        return
    if bool(getattr(report, "passed", False)):
        _passed_nodes.add(node_id)
    elif bool(getattr(report, "skipped", False)):
        _skipped_nodes.add(node_id)


def pytest_sessionfinish(session: object, exitstatus: int) -> None:
    del session
    summary_destination = os.environ.get(SUMMARY_ENV)
    failed_destination = os.environ.get(FAILED_NODES_ENV)
    if not summary_destination or not failed_destination:
        return

    failed = set(_failed_nodes)
    xfailed = _xfailed_nodes - failed
    skipped = _skipped_nodes - failed - xfailed
    xpassed = _xpassed_nodes - failed - xfailed - skipped
    passed = _passed_nodes - failed - xfailed - skipped - xpassed
    selected = _selected_count if _selected_count is not None else 0
    deselected = len(_deselected_nodes)
    payload = {
        "schema_version": 1,
        "partition": PARTITION_ID,
        "manifest_sha256": os.environ.get(MANIFEST_SHA_ENV),
        "exact_pytest_command": os.environ.get(COMMAND_ENV),
        "collected": selected + deselected,
        "selected": selected,
        "deselected": deselected,
        "passed": len(passed),
        "failed": len(failed),
        "skipped": len(skipped),
        "xfailed": len(xfailed),
        "xpassed": len(xpassed),
        "collection_errors": len(_collection_error_nodes),
        "collection_error_nodes": sorted(_collection_error_nodes),
        "pytest_exit_code": int(exitstatus),
    }
    _write_json(Path(summary_destination), payload)
    _write_lines(Path(failed_destination), sorted(failed))


def _placeholder_junit(path: Path, message: str) -> None:
    suite = ET.Element(
        "testsuite",
        name=PARTITION_ID,
        tests="1",
        failures="0",
        errors="1",
        skipped="0",
    )
    case = ET.SubElement(
        suite,
        "testcase",
        classname="hosted_cpu.infrastructure",
        name="pytest-did-not-produce-junit",
    )
    error = ET.SubElement(case, "error", message=message)
    error.text = message
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)


def _run_partition(
    *, manifest: Path, artifacts_dir: Path, collect_only: bool
) -> int:
    entries = read_manifest(manifest)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    junit_path = artifacts_dir / "junit.xml"
    log_path = artifacts_dir / "pytest.log"
    summary_path = artifacts_dir / "collection-summary.json"
    failed_path = artifacts_dir / "failed-node-ids.txt"
    command_path = artifacts_dir / "exact-pytest-command.txt"
    for path in (junit_path, log_path, summary_path, failed_path, command_path):
        path.unlink(missing_ok=True)

    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-ra",
        "-p",
        "no:cacheprovider",
        "-p",
        "scripts.ci.select_hosted_cpu_partition",
        "--continue-on-collection-errors",
        f"--junitxml={junit_path}",
    ]
    if collect_only:
        command.append("--collect-only")
    command.extend(build_pytest_arguments(entries))
    command.append("tests")
    exact_command = shlex.join(command)
    _write_lines(command_path, [exact_command])

    environment = os.environ.copy()
    environment.update(
        {
            SUMMARY_ENV: str(summary_path.resolve()),
            FAILED_NODES_ENV: str(failed_path.resolve()),
            MANIFEST_SHA_ENV: _manifest_sha256(manifest),
            COMMAND_ENV: exact_command,
        }
    )
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if process.stdout is None:
            raise RuntimeError("pytest stdout pipe was not created")
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        return_code = process.wait()

    if not failed_path.exists():
        _write_lines(failed_path, [])
    if not summary_path.exists():
        _write_json(
            summary_path,
            {
                "schema_version": 1,
                "partition": PARTITION_ID,
                "manifest_sha256": _manifest_sha256(manifest),
                "exact_pytest_command": exact_command,
                "collected": None,
                "selected": None,
                "deselected": None,
                "passed": None,
                "failed": None,
                "skipped": None,
                "xfailed": None,
                "xpassed": None,
                "collection_errors": None,
                "collection_error_nodes": [],
                "pytest_exit_code": return_code,
                "infrastructure_error": "pytest plugin did not emit a summary",
            },
        )
    if not junit_path.exists():
        _placeholder_junit(junit_path, "pytest did not produce JUnit XML")
    return return_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser(
        "validate", help="validate paths and print the expanded pytest selection"
    )
    validate.add_argument("--manifest", type=Path, required=True)

    run = subparsers.add_parser("run", help="execute pytest with the manifest")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--artifacts-dir", type=Path, required=True)
    run.add_argument(
        "--collect-only",
        action="store_true",
        help="collect the selected partition without executing tests",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    try:
        if args.command == "validate":
            entries = read_manifest(manifest)
            print(f"manifest={manifest}")
            print(f"manifest_sha256={_manifest_sha256(manifest)}")
            print(f"ignored_modules={sum(entry.action == 'ignore' for entry in entries)}")
            print(f"deselected_scopes={sum(entry.action == 'deselect' for entry in entries)}")
            for argument in build_pytest_arguments(entries):
                print(argument)
            return 0
        return _run_partition(
            manifest=manifest,
            artifacts_dir=args.artifacts_dir.resolve(),
            collect_only=bool(args.collect_only),
        )
    except (ManifestError, OSError, RuntimeError) as error:
        print(f"partition error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
