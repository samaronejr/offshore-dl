"""Prove the locked-CPU-environment verifier actually rejects drift.

The verifier is what stops a blocking lane from resolving its own dependencies,
so it needs coverage of its rejection paths and not only of the happy case.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import pytest
import yaml

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
VERIFIER_PATH: Final = REPO_ROOT / "scripts" / "ci" / "verify_locked_cpu_jobs.py"
CI_WORKFLOW: Final = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _load_verifier() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "verify_locked_cpu_jobs_under_test", VERIFIER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load verifier from {VERIFIER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


verifier = _load_verifier()


def compliant_job() -> dict[str, Any]:
    return {
        "runs-on": "ubuntu-latest",
        "steps": [
            {
                "name": "Check out the tested revision",
                "uses": verifier.PINNED_CHECKOUT,
                "with": {"persist-credentials": False},
            },
            {
                "name": "Set up Python 3.11 with pip cache",
                "uses": verifier.PINNED_SETUP_PYTHON,
                "with": {
                    "python-version": "3.11",
                    "cache": "pip",
                    "cache-dependency-path": verifier.REQUIRED_CACHE_PATH,
                },
            },
            {
                "name": "Install the locked CPU environment",
                "run": f"bash {verifier.INSTALLER}",
            },
            {"name": "Run something", "run": "python -m pytest -q tests"},
        ],
    }


def write_workflow(tmp_path: Path, jobs: dict[str, Any]) -> Path:
    path = tmp_path / "ci.yml"
    path.write_text(yaml.safe_dump({"name": "x", "jobs": jobs}), encoding="utf-8")
    return path


def test_compliant_workflow_passes(tmp_path: Path) -> None:
    report = verifier.build_report(write_workflow(tmp_path, {"lane": compliant_job()}))

    assert report["status"] == "pass"
    assert report["errors"] == []
    assert report["jobs_not_installing_locked_environment"] == []


def test_job_without_the_shared_installer_is_rejected(tmp_path: Path) -> None:
    job = compliant_job()
    job["steps"][2]["run"] = "python -m pip install -e ."
    report = verifier.build_report(write_workflow(tmp_path, {"lane": job}))

    assert report["status"] == "fail"
    assert report["jobs_not_installing_locked_environment"] == ["lane"]
    assert any("does not install through" in error for error in report["errors"])


@pytest.mark.parametrize(
    "forbidden",
    [
        'pip install -e ".[dev,stats]"',
        "pip install --upgrade pip",
        "openpyxl==3.1.5",
    ],
)
def test_forbidden_install_patterns_are_rejected(tmp_path: Path, forbidden: str) -> None:
    job = compliant_job()
    job["steps"].append({"name": "drift", "run": f"python -m {forbidden}"})
    report = verifier.build_report(write_workflow(tmp_path, {"lane": job}))

    assert report["status"] == "fail"
    assert any(forbidden in error for error in report["errors"])


def test_floating_checkout_tag_is_rejected(tmp_path: Path) -> None:
    job = compliant_job()
    job["steps"][0]["uses"] = "actions/checkout@v4"
    report = verifier.build_report(write_workflow(tmp_path, {"lane": job}))

    assert report["status"] == "fail"
    assert any("actions/checkout" in error for error in report["errors"])


def test_floating_setup_python_tag_is_rejected(tmp_path: Path) -> None:
    job = compliant_job()
    job["steps"][1]["uses"] = "actions/setup-python@v5"
    report = verifier.build_report(write_workflow(tmp_path, {"lane": job}))

    assert report["status"] == "fail"
    assert any("actions/setup-python" in error for error in report["errors"])


def test_caching_on_pyproject_is_rejected(tmp_path: Path) -> None:
    job = compliant_job()
    job["steps"][1]["with"]["cache-dependency-path"] = "pyproject.toml"
    report = verifier.build_report(write_workflow(tmp_path, {"lane": job}))

    assert report["status"] == "fail"
    assert any("caches on" in error for error in report["errors"])


def test_caching_on_only_the_historical_lock_is_rejected(tmp_path: Path) -> None:
    job = compliant_job()
    job["steps"][1]["with"]["cache-dependency-path"] = "requirements/cpu.lock.txt"
    report = verifier.build_report(write_workflow(tmp_path, {"lane": job}))

    assert report["status"] == "fail"
    assert any("caches on" in error for error in report["errors"])


def test_manual_cpu_measurement_uses_the_same_base_plus_extension() -> None:
    report = verifier.build_report(REPO_ROOT / ".github/workflows/hosted-cpu-baseline.yml")

    assert report["status"] == "pass", report["errors"]
    assert report["job_count"] == 1
    assert report["jobs_not_installing_locked_environment"] == []


def test_workflow_without_jobs_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "ci.yml"
    path.write_text(yaml.safe_dump({"name": "x", "jobs": {}}), encoding="utf-8")

    with pytest.raises(ValueError, match="declares no jobs"):
        verifier.build_report(path)


def test_checked_in_blocking_workflow_is_compliant() -> None:
    report = verifier.build_report(CI_WORKFLOW)

    assert report["status"] == "pass", report["errors"]
    assert report["jobs_not_installing_locked_environment"] == []
    assert report["job_count"] >= 8


def test_every_checked_in_blocking_job_pins_both_actions() -> None:
    document = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    used = {
        str(step.get("uses"))
        for job in document["jobs"].values()
        for step in job.get("steps", [])
        if isinstance(step, dict) and step.get("uses")
    }
    floating = {ref for ref in used if "@v" in ref}

    assert floating == set(), f"floating action refs remain: {sorted(floating)}"


def test_non_mapping_workflow_document_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "ci.yml"
    path.write_text(yaml.safe_dump(["not", "a", "mapping"]), encoding="utf-8")

    with pytest.raises(TypeError, match="does not contain a YAML mapping"):
        verifier.build_report(path)


def test_lint_only_job_may_skip_the_locked_install(tmp_path: Path) -> None:
    job = compliant_job()
    job["steps"][2]["run"] = "python -m pip install ruff==0.16.3"
    job["steps"][3]["run"] = "python scripts/ci/ruff_delta.py --base-sha a --head-sha b"
    del job["steps"][1]["with"]["cache-dependency-path"]
    report = verifier.build_report(write_workflow(tmp_path, {"ruff-delta": job}))

    assert report["status"] == "pass", report["errors"]
    assert report["lint_only_jobs"] == ["ruff-delta"]


def test_lint_only_job_running_pytest_is_rejected(tmp_path: Path) -> None:
    job = compliant_job()
    job["steps"][2]["run"] = "python -m pip install ruff==0.16.3"
    report = verifier.build_report(write_workflow(tmp_path, {"ruff-delta": job}))

    assert report["status"] == "fail"
    assert any("runs pytest" in error for error in report["errors"])


def test_checked_in_ruff_delta_job_is_declared_lint_only() -> None:
    report = verifier.build_report(CI_WORKFLOW)

    assert "ruff-delta" in report["lint_only_jobs"]
    assert report["status"] == "pass", report["errors"]


def test_ownership_job_only_retrieves_and_evaluates_evidence() -> None:
    report = verifier.build_report(CI_WORKFLOW)
    assert report["status"] == "pass", report["errors"]
    assert report["report_only_jobs"] == ["ownership-verdicts"]


@pytest.mark.parametrize("command", [
    "python -m pytest -q tests", "python -m pip install torch",
    "python -c 'import offshore_dl'", "bash scripts/train.sh",
    "python -m scripts.ci.hosted_ci_ownership evaluate; python -m pytest tests",
])
def test_report_only_identity_cannot_hide_an_unlocked_execution(tmp_path: Path, command: str) -> None:
    document = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    job = document["jobs"]["ownership-verdicts"]
    job["steps"].append({"name": "unapproved execution", "run": command})
    report = verifier.build_report(write_workflow(tmp_path, {"ownership-verdicts": job}))
    assert report["status"] == "fail"
    assert any("report-only" in error for error in report["errors"])
