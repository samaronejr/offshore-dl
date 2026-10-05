#!/usr/bin/env python3
"""Authorize and evaluate the hosted CPU inherited-failure baseline gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[2]
BASELINE_TXT: Final = Path(
    "tests/baselines/inherited_failures_hosted_cpu_py311.txt"
)
BASELINE_MD: Final = Path(
    "tests/baselines/inherited_failures_hosted_cpu_py311.md"
)
BOOTSTRAP_DECLARATION: Final = "baseline-bootstrap: yes"
BASELINE_CHANGE_DECLARATION: Final = "baseline-change: yes"
RESOLVED_HEADER: Final = "resolved-nodes:"


class PolicyError(ValueError):
    pass


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path, description: str) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PolicyError(f"{description} does not exist: {path}") from None
    except (OSError, json.JSONDecodeError) as error:
        raise PolicyError(f"cannot read {description} {path}: {error}") from error
    if not isinstance(payload, dict):
        raise PolicyError(f"{description} must contain a JSON object")
    return payload


def _git(*arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PolicyError(f"git {' '.join(arguments)} failed: {error}") from error
    if check and result.returncode != 0:
        reason = result.stderr.strip() or f"exit code {result.returncode}"
        raise PolicyError(f"git {' '.join(arguments)} failed: {reason}")
    return result


def _git_text(*arguments: str) -> str:
    return _git(*arguments).stdout.strip()


def _git_object_exists(commit: str | None, path: Path) -> bool:
    if not commit or set(commit) == {"0"}:
        return False
    _git("cat-file", "-e", f"{commit}^{{commit}}")
    result = _git("cat-file", "-e", f"{commit}:{path.as_posix()}", check=False)
    return result.returncode == 0


def _git_file_text(commit: str, path: Path) -> str:
    return _git("show", f"{commit}:{path.as_posix()}").stdout


def _change_statuses(base_sha: str, head_sha: str) -> dict[str, str | None]:
    result = _git(
        "diff",
        "--name-status",
        "--no-renames",
        base_sha,
        head_sha,
        "--",
        BASELINE_TXT.as_posix(),
        BASELINE_MD.as_posix(),
    )
    statuses: dict[str, str | None] = {
        BASELINE_TXT.as_posix(): None,
        BASELINE_MD.as_posix(): None,
    }
    for line in result.stdout.splitlines():
        fields = line.split("\t")
        if len(fields) == 2 and fields[1] in statuses:
            statuses[fields[1]] = fields[0]
    return statuses


def _read_nodes_text(text: str) -> set[str]:
    return {
        line
        for raw_line in text.splitlines()
        if (line := raw_line.strip()) and not line.startswith("#")
    }


def _read_nodes_file(path: Path, description: str) -> set[str]:
    try:
        return _read_nodes_text(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PolicyError(f"{description} does not exist: {path}") from None
    except OSError as error:
        raise PolicyError(f"cannot read {description} {path}: {error}") from error


def _parse_resolved_nodes(body: str) -> tuple[bool, list[str]]:
    header_present = False
    active = False
    nodes: list[str] = []
    for raw_line in body.splitlines():
        stripped = raw_line.strip()
        if stripped.lower() == RESOLVED_HEADER:
            header_present = True
            active = True
            continue
        if not active:
            continue
        if not stripped:
            continue
        candidate = stripped[2:].strip() if stripped.startswith("- ") else stripped
        candidate = candidate.strip("`")
        if candidate.startswith("tests/") and "::" in candidate:
            nodes.append(candidate)
            continue
        break
    if len(nodes) != len(set(nodes)):
        raise PolicyError("resolved-nodes contains duplicate node IDs")
    return header_present, sorted(nodes)


def _exact_line_count(body: str, declaration: str) -> int:
    return sum(line == declaration for line in body.splitlines())


def _event_values(
    event_name: str, event: dict[str, object]
) -> tuple[str, str | None, str, str]:
    if event_name == "pull_request":
        pull_request = event.get("pull_request")
        if not isinstance(pull_request, dict):
            raise PolicyError("pull_request event payload is missing pull_request")
        base = pull_request.get("base")
        head = pull_request.get("head")
        if not isinstance(base, dict) or not isinstance(head, dict):
            raise PolicyError("pull_request event payload is missing base/head")
        base_sha = base.get("sha")
        head_sha = head.get("sha")
        if not isinstance(base_sha, str) or not isinstance(head_sha, str):
            raise PolicyError("pull_request base/head SHA is missing")
        body = pull_request.get("body")
        return event_name, base_sha, head_sha, body if isinstance(body, str) else ""

    head_sha = _git_text("rev-parse", "HEAD")
    before = event.get("before")
    base_sha = before if isinstance(before, str) and set(before) != {"0"} else None
    return event_name, base_sha, head_sha, ""


def _append_output(path: Path | None, name: str, value: object) -> None:
    if path is None:
        return
    rendered = str(value).lower() if isinstance(value, bool) else str(value)
    with path.open("a", encoding="utf-8") as output:
        output.write(f"{name}={rendered}\n")


def _prepare(args: argparse.Namespace) -> int:
    errors: list[str] = []
    report: dict[str, object] = {
        "schema_version": 1,
        "event_name": args.event_name,
        "baseline_txt": BASELINE_TXT.as_posix(),
        "baseline_md": BASELINE_MD.as_posix(),
        "bootstrap_mode": False,
        "base_baseline_present": False,
        "base_rationale_present": False,
        "head_baseline_present": BASELINE_TXT.is_file(),
        "head_rationale_present": BASELINE_MD.is_file(),
        "base_sha": None,
        "head_sha": None,
        "txt_change_status": None,
        "md_change_status": None,
        "bootstrap_declaration_count": 0,
        "baseline_change_declaration_count": 0,
        "resolved_nodes_declared": False,
        "declared_resolved_node_ids": [],
        "base_failed_node_ids": [],
        "head_baseline_node_ids": [],
    }

    try:
        event = _read_json(args.event_json, "GitHub event payload")
        event_name, base_sha, head_sha, body = _event_values(args.event_name, event)
        report["event_name"] = event_name
        report["base_sha"] = base_sha
        report["head_sha"] = head_sha

        base_txt_present = _git_object_exists(base_sha, BASELINE_TXT)
        base_md_present = _git_object_exists(base_sha, BASELINE_MD)
        report["base_baseline_present"] = base_txt_present
        report["base_rationale_present"] = base_md_present

        bootstrap_count = _exact_line_count(body, BOOTSTRAP_DECLARATION)
        baseline_change_count = _exact_line_count(body, BASELINE_CHANGE_DECLARATION)
        resolved_declared, resolved_nodes = _parse_resolved_nodes(body)
        report["bootstrap_declaration_count"] = bootstrap_count
        report["baseline_change_declaration_count"] = baseline_change_count
        report["resolved_nodes_declared"] = resolved_declared
        report["declared_resolved_node_ids"] = resolved_nodes

        if base_sha is not None:
            statuses = _change_statuses(base_sha, head_sha)
            report["txt_change_status"] = statuses[BASELINE_TXT.as_posix()]
            report["md_change_status"] = statuses[BASELINE_MD.as_posix()]

        if event_name != "pull_request":
            if bootstrap_count:
                errors.append("baseline bootstrap is legal only on a pull_request event")
            if not base_txt_present:
                errors.append(
                    "hosted baseline is absent at the comparison base; a direct push "
                    "cannot bootstrap it"
                )
            if not base_md_present:
                errors.append("hosted baseline rationale is absent at the comparison base")
            if not BASELINE_TXT.is_file() or not BASELINE_MD.is_file():
                errors.append("hosted baseline and rationale must both exist at HEAD")
            if base_txt_present and base_md_present:
                if base_sha is None:
                    raise PolicyError("comparison base SHA is unavailable")
                base_nodes = _read_nodes_text(_git_file_text(base_sha, BASELINE_TXT))
                head_nodes = _read_nodes_file(BASELINE_TXT, "HEAD hosted baseline")
                report["base_failed_node_ids"] = sorted(base_nodes)
                report["head_baseline_node_ids"] = sorted(head_nodes)
                if head_nodes != base_nodes:
                    errors.append(
                        "direct pushes may not change the hosted baseline; use a reviewed PR"
                    )
        elif not base_txt_present:
            report["bootstrap_mode"] = bootstrap_count == 1
            if base_md_present:
                errors.append(
                    "hosted baseline rationale exists at the base while the .txt baseline does not"
                )
            if bootstrap_count != 1:
                errors.append(
                    "the first hosted baseline requires exactly one exact "
                    "'baseline-bootstrap: yes' line in the PR body"
                )
            if report["txt_change_status"] != "A" or report["md_change_status"] != "A":
                errors.append(
                    "bootstrap requires the hosted .txt baseline and .md rationale "
                    "to be newly added together in the PR"
                )
            if not BASELINE_TXT.is_file() or not BASELINE_MD.is_file():
                errors.append("bootstrap requires both hosted baseline files at HEAD")
            if resolved_declared:
                errors.append(
                    "bootstrap PR must not contain a resolved-nodes declaration "
                    "against a nonexistent base baseline"
                )
            if BASELINE_TXT.is_file():
                report["head_baseline_node_ids"] = sorted(
                    _read_nodes_file(BASELINE_TXT, "HEAD hosted baseline")
                )
        else:
            if not base_md_present:
                errors.append("hosted baseline rationale is absent at the comparison base")
            if bootstrap_count:
                errors.append(
                    "baseline-bootstrap: yes is illegal after the hosted baseline exists"
                )
            if not BASELINE_TXT.is_file() or not BASELINE_MD.is_file():
                errors.append("hosted baseline and rationale must both exist at HEAD")

            txt_changed = report["txt_change_status"] is not None
            md_changed = report["md_change_status"] is not None
            if txt_changed != md_changed:
                errors.append("hosted baseline .txt and .md files must change together")
            if int(txt_changed) != baseline_change_count:
                errors.append(
                    "hosted baseline files may change only with exactly one exact "
                    "'baseline-change: yes' line in the PR body"
                )

            if base_sha is None:
                raise PolicyError("pull_request base SHA is unavailable")
            base_nodes = _read_nodes_text(_git_file_text(base_sha, BASELINE_TXT))
            report["base_failed_node_ids"] = sorted(base_nodes)
            if BASELINE_TXT.is_file():
                head_nodes = _read_nodes_file(BASELINE_TXT, "HEAD hosted baseline")
                report["head_baseline_node_ids"] = sorted(head_nodes)
                added = sorted(head_nodes - base_nodes)
                removed = sorted(base_nodes - head_nodes)
                if added:
                    errors.append(
                        "the hosted baseline may never grow; added node IDs: "
                        + ", ".join(added)
                    )
                if set(resolved_nodes) != set(removed):
                    errors.append(
                        "resolved-nodes must exactly equal the node IDs removed "
                        "from the hosted baseline"
                    )
                if resolved_declared and not removed:
                    errors.append(
                        "resolved-nodes is legal only when the hosted baseline shrinks"
                    )
    except PolicyError as error:
        errors.append(str(error))

    report["policy_status"] = "fail" if errors else "pass"
    report["errors"] = errors
    _write_json(args.output, report)

    github_output = args.github_output
    _append_output(github_output, "bootstrap_mode", report["bootstrap_mode"])
    _append_output(
        github_output, "base_baseline_present", report["base_baseline_present"]
    )
    _append_output(
        github_output, "head_baseline_present", report["head_baseline_present"]
    )
    _append_output(github_output, "policy_status", report["policy_status"])

    print(json.dumps(report, indent=2, sort_keys=True))
    for error in errors:
        print(f"::error::{error}")
    return 1 if errors else 0


def _optional_int(payload: dict[str, object], key: str) -> int | None:
    value = payload.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def compare_node_sets(
    measured: set[str], head_baseline: set[str], base_nodes: set[str],
    declared_resolved: set[str], *, bootstrap_mode: bool = False,
    base_present: bool = True, head_present: bool = True,
) -> dict[str, list[str]]:
    errors: list[str] = []
    unexpected = measured - head_baseline
    missing = head_baseline - measured
    if unexpected or missing:
        errors.append(
            "measured hosted failed-node set must exactly equal the committed HEAD baseline"
        )
    new_nodes: set[str] = set()
    resolved_nodes: set[str] = set()
    still_nodes: set[str] = set()
    if bootstrap_mode:
        if base_present:
            errors.append("bootstrap mode requires base_baseline_present=false")
        if not head_present:
            errors.append("bootstrap mode requires head_baseline_present=true")
        if declared_resolved:
            errors.append("bootstrap mode cannot declare resolved nodes")
    else:
        if not base_present:
            errors.append("normal comparison requires an existing base baseline")
        new_nodes = measured - base_nodes
        resolved_nodes = base_nodes - measured
        still_nodes = base_nodes & measured
        if new_nodes:
            errors.append("normal comparison found new hosted failed-node IDs")
        if declared_resolved != resolved_nodes:
            errors.append(
                "resolved-nodes must exactly equal every measured shrink from the base baseline"
            )
    return {
        "measured_failed_node_ids": sorted(measured),
        "head_baseline_failed_node_ids": sorted(head_baseline),
        "unexpected_measured_node_ids": sorted(unexpected),
        "missing_measured_node_ids": sorted(missing),
        "new_failure_node_ids": sorted(new_nodes),
        "resolved_node_ids": sorted(resolved_nodes),
        "still_inherited_node_ids": sorted(still_nodes),
        "declared_resolved_node_ids": sorted(declared_resolved),
        "errors": errors,
    }


def _evaluate(args: argparse.Namespace) -> int:
    errors: list[str] = []
    try:
        policy = _read_json(args.policy, "baseline preparation policy")
    except PolicyError as error:
        policy = {}
        errors.append(str(error))
    try:
        summary = _read_json(args.summary, "hosted pytest collection summary")
    except PolicyError as error:
        summary = {}
        errors.append(str(error))
    try:
        measured = _read_nodes_file(args.failed_nodes, "hosted failed-node set")
    except PolicyError as error:
        measured = set()
        errors.append(str(error))
    try:
        head_baseline = _read_nodes_file(args.head_baseline, "HEAD hosted baseline")
    except PolicyError as error:
        head_baseline = set()
        errors.append(str(error))

    bootstrap_mode = policy.get("bootstrap_mode") is True
    base_present = policy.get("base_baseline_present") is True
    head_present = policy.get("head_baseline_present") is True
    base_node_values = policy.get("base_failed_node_ids")
    if not isinstance(base_node_values, list) or not all(
        isinstance(value, str) for value in base_node_values
    ):
        errors.append("baseline policy contains an invalid base failed-node list")
        base_nodes: set[str] = set()
    else:
        base_nodes = set(base_node_values)
    declared_values = policy.get("declared_resolved_node_ids")
    if not isinstance(declared_values, list) or not all(
        isinstance(value, str) for value in declared_values
    ):
        errors.append("baseline policy contains an invalid resolved-node declaration list")
        declared_resolved: set[str] = set()
    else:
        declared_resolved = set(declared_values)
    collection_errors = _optional_int(summary, "collection_errors")
    pytest_exit_code = _optional_int(summary, "pytest_exit_code")
    failed_count = _optional_int(summary, "failed")
    selected = _optional_int(summary, "selected")

    if policy.get("policy_status") != "pass":
        errors.append("baseline preparation policy did not pass")
    if summary.get("infrastructure_error"):
        errors.append(f"pytest infrastructure error: {summary['infrastructure_error']}")
    if collection_errors != 0:
        errors.append("hosted partition must complete with exactly zero collection errors")
    if pytest_exit_code not in {0, 1}:
        errors.append(
            "hosted pytest must exit 0 or 1 so the node-set policy can decide the verdict"
        )
    if selected is None or selected <= 0:
        errors.append("hosted partition did not report a positive selected-test count")
    if failed_count is None or failed_count != len(measured):
        errors.append("reported failed count does not equal the measured failed-node set")

    comparison = compare_node_sets(
        measured, head_baseline, base_nodes, declared_resolved,
        bootstrap_mode=bootstrap_mode, base_present=base_present,
        head_present=head_present,
    )
    errors.extend(comparison["errors"])

    label = "baseline bootstrap" if bootstrap_mode else "normal three-set comparison"
    verdict = {
        "schema_version": 1,
        "label": label,
        "status": "fail" if errors else "pass",
        "bootstrap_mode": bootstrap_mode,
        "base_baseline_present": base_present,
        "head_baseline_present": head_present,
        "collection_errors": collection_errors,
        "pytest_exit_code": pytest_exit_code,
        **comparison,
        "errors": errors,
    }
    _write_json(args.verdict, verdict)

    receipt = {
        "receipt_schema_version": 1,
        "gate": "hosted-cpu-baseline",
        "label": label,
        "verdict": verdict["status"],
        "bootstrap_mode": bootstrap_mode,
        "base_baseline_present": base_present,
        "head_baseline_present": head_present,
        "source_sha": _git_text("rev-parse", "HEAD"),
        "repository_tree_hash": _git_text("rev-parse", "HEAD^{tree}"),
        "github_sha": os.environ.get("GITHUB_SHA"),
        "runner_image_name": os.environ.get("RUNNER_IMAGE_NAME"),
        "runner_image_os": os.environ.get("ImageOS"),
        "runner_image_version": os.environ.get("ImageVersion"),
        "runner_os": os.environ.get("RUNNER_OS"),
        "runner_arch": os.environ.get("RUNNER_ARCH"),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "python_full_version": sys.version,
        "cpu_lock_sha256": _sha256(args.cpu_lock),
        "verification_lock_sha256": _sha256(args.verification_lock),
        "cpu_verification_lockset": {
            "base": _sha256(args.cpu_lock),
            "verification": _sha256(args.verification_lock),
        },
        "partition_manifest_sha256": _sha256(args.partition_manifest),
        "exact_pytest_command": summary.get("exact_pytest_command"),
        "collected": _optional_int(summary, "collected"),
        "selected": selected,
        "deselected": _optional_int(summary, "deselected"),
        "passed": _optional_int(summary, "passed"),
        "failed": failed_count,
        "skipped": _optional_int(summary, "skipped"),
        "xfailed": _optional_int(summary, "xfailed"),
        "xpassed": _optional_int(summary, "xpassed"),
        "collection_errors": collection_errors,
        "pytest_exit_code": pytest_exit_code,
        "sorted_failed_node_ids": sorted(measured),
        "policy_errors": errors,
    }
    _write_json(args.receipt, receipt)

    print(f"Hosted CPU policy result: {label}: {verdict['status']}")
    print(json.dumps(verdict, indent=2, sort_keys=True))
    for error in errors:
        print(f"::error::{error}")
    return 1 if errors else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare", help="authorize bootstrap or normal baseline comparison before pytest"
    )
    prepare.add_argument("--event-name", required=True)
    prepare.add_argument("--event-json", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--github-output", type=Path)

    evaluate = subparsers.add_parser(
        "evaluate", help="enforce the hosted measurement against the authorized baseline"
    )
    evaluate.add_argument("--policy", type=Path, required=True)
    evaluate.add_argument("--summary", type=Path, required=True)
    evaluate.add_argument("--failed-nodes", type=Path, required=True)
    evaluate.add_argument("--head-baseline", type=Path, default=BASELINE_TXT)
    evaluate.add_argument("--cpu-lock", type=Path, required=True)
    evaluate.add_argument("--verification-lock", type=Path, required=True)
    evaluate.add_argument("--partition-manifest", type=Path, required=True)
    evaluate.add_argument("--verdict", type=Path, required=True)
    evaluate.add_argument("--receipt", type=Path, required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            return _prepare(args)
        return _evaluate(args)
    except (OSError, PolicyError) as error:
        print(f"hosted baseline policy error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
