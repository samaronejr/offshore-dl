#!/usr/bin/env python3
"""Verify locked test environments and narrowly bounded report-only jobs.

A lane that resolves its own dependencies can pass against an environment the
hosted baseline was never measured in, so this check is structural rather than
advisory: it reads the workflow and fails when a test job deviates. The named
ownership reporter only retrieves evidence and invokes the stdlib evaluator.
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any, Final

import yaml

ROOT: Final = Path(__file__).resolve().parents[2]
BLOCKING_WORKFLOW: Final = Path(".github/workflows/ci.yml")
INSTALLER: Final = "scripts/ci/install_locked_cpu_environment.sh"
REQUIRED_CACHE_PATH: Final = (
    "requirements/cpu.lock.txt\nrequirements/verification-jsonschema.lock.txt"
)

PINNED_CHECKOUT: Final = "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"
PINNED_SETUP_PYTHON: Final = (
    "actions/setup-python@5fda3b95a4ea91299a34e894583c3862153e4b97"
)

FORBIDDEN_SUBSTRINGS: Final = (
    'pip install -e ".[dev,stats]"',
    "pip install --upgrade pip",
    "openpyxl==3.1.5",
    "actions/checkout@v4",
    "actions/setup-python@v5",
)

# Exempt from the locked install because they never import the project. Kept safe
# by forbidding pytest here, so such a job cannot become an unlocked test lane.
LINT_ONLY_JOBS: Final = ("ruff-delta",)
REPORT_ONLY_JOBS: Final = ("ownership-verdicts",)


def _report_commands_are_bounded(steps: list[dict[str, Any]]) -> bool:
    allowed = (("mkdir", "-p"), ("gh", "api"), ("gh", "run", "download"),
               ("python", "-m", "scripts.ci.hosted_ci_ownership", "evaluate"))
    commands = [command for step in steps
                for command in str(step.get("run", "")).replace("\\\n", " ").splitlines()
                if command.strip()]
    if not commands:
        return False
    allowed_actions = {
        PINNED_CHECKOUT, PINNED_SETUP_PYTHON,
        "actions/upload-artifact@043fb46d1a93c77aae656e7c1c64a875d1fc6a0a",
    }
    if any(step.get("uses") and step["uses"] not in allowed_actions for step in steps):
        return False
    for command in commands:
        if any(token in command for token in (";", "&&", "|", "$(", "`")):
            return False
        try:
            tokens = tuple(shlex.split(command))
        except ValueError:
            return False
        if not any(tokens[:len(prefix)] == prefix for prefix in allowed):
            return False
    return any("python -m scripts.ci.hosted_ci_ownership evaluate" in command for command in commands)


def _load_workflow(path: Path) -> dict[str, Any]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise TypeError(f"{path} does not contain a YAML mapping")
    return document


def _steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    steps = job.get("steps")
    return [step for step in steps if isinstance(step, dict)] if isinstance(steps, list) else []


def _job_text(job: dict[str, Any]) -> str:
    return yaml.safe_dump(job, sort_keys=True)


def build_report(workflow_path: Path | None = None) -> dict[str, object]:
    path = workflow_path or (ROOT / BLOCKING_WORKFLOW)
    errors: list[str] = []
    workflow = _load_workflow(path)
    jobs = workflow.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        raise ValueError(f"{path} declares no jobs")

    installs_locked: dict[str, bool] = {}
    for name, job in jobs.items():
        if not isinstance(job, dict):
            errors.append(f"job {name} is not a mapping")
            continue
        steps = _steps(job)
        text = _job_text(job)
        lint_only = name in LINT_ONLY_JOBS
        report_only = name in REPORT_ONLY_JOBS

        uses_installer = any(INSTALLER in str(step.get("run", "")) for step in steps)
        installs_locked[name] = uses_installer
        if not uses_installer and not lint_only and not report_only:
            errors.append(f"job {name} does not install through {INSTALLER}")
        if lint_only and "pytest" in text:
            errors.append(
                f"lint-only job {name} runs pytest and must install the locked environment"
            )
        if report_only and ("pytest" in text or "pip install" in text
                            or not _report_commands_are_bounded(steps)):
            errors.append(f"report-only job {name} must only retrieve and evaluate retained evidence")

        for forbidden in FORBIDDEN_SUBSTRINGS:
            if forbidden in text:
                errors.append(f"job {name} contains the forbidden pattern {forbidden!r}")

        for step in steps:
            uses = str(step.get("uses", ""))
            if uses.startswith("actions/checkout@") and uses != PINNED_CHECKOUT:
                errors.append(f"job {name} does not pin actions/checkout to the reviewed SHA")
            if uses.startswith("actions/setup-python@"):
                if uses != PINNED_SETUP_PYTHON:
                    errors.append(
                        f"job {name} does not pin actions/setup-python to the reviewed SHA"
                    )
                cache_path = str((step.get("with") or {}).get("cache-dependency-path", ""))
                if cache_path.strip() != REQUIRED_CACHE_PATH and not lint_only and not report_only:
                    errors.append(
                        f"job {name} caches on {cache_path!r} instead of {REQUIRED_CACHE_PATH!r}"
                    )

    return {
        "status": "fail" if errors else "pass",
        "workflow": BLOCKING_WORKFLOW.as_posix(),
        "installer": INSTALLER,
        "jobs": sorted(jobs),
        "job_count": len(jobs),
        "jobs_installing_locked_environment": sorted(
            name for name, ok in installs_locked.items() if ok
        ),
        "jobs_not_installing_locked_environment": sorted(
            name
            for name, ok in installs_locked.items()
            if not ok and name not in LINT_ONLY_JOBS and name not in REPORT_ONLY_JOBS
        ),
        "lint_only_jobs": sorted(set(LINT_ONLY_JOBS) & set(jobs)),
        "report_only_jobs": sorted(set(REPORT_ONLY_JOBS) & set(jobs)),
        "forbidden_substrings": list(FORBIDDEN_SUBSTRINGS),
        "errors": errors,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("json", "human"), default="json")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = build_report()
    if args.format == "json":
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"status={report['status']}")
        print(f"job_count={report['job_count']}")
        print(
            "jobs_not_installing_locked_environment="
            f"{json.dumps(report['jobs_not_installing_locked_environment'])}"
        )
    for error in report["errors"]:
        print(f"::error::{error}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
