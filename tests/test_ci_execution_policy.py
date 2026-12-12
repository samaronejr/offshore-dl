from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Final

import pytest

from scripts.ci import compare_hosted_baseline
from tests.ci_execution_policy_support import ROOT, measure, workflow_environment

REFUSALS: Final = frozenset(
    {
        "tests/test_probe.py::test_marked[7]",
        "tests/test_probe.py::test_marked[90]",
        "tests/test_probe.py::test_transitive",
        "tests/test_probe.py::test_direct",
        "tests/test_probe.py::test_dynamic",
    }
)


@pytest.mark.parametrize("cached", [False, True], ids=["empty-cache", "populated-cache"])
@pytest.mark.parametrize("github_actions", [False, True], ids=["local-policy", "actions"])
def test_selected_weights_refused_before_fixtures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: bool, github_actions: bool
) -> None:
    result = measure(tmp_path, monkeypatch, cached=cached, github_actions=github_actions)
    assert result.code == 1
    assert result.summary["selected"] == 6
    assert result.summary["deselected"] == 0
    assert result.summary["passed"] == 1
    assert result.summary["failed"] == 5
    assert result.summary["collection_errors"] == 0
    assert result.summary["skipped"] == result.summary["xfailed"] == 0
    assert result.failed_nodes == REFUSALS
    assert not (tmp_path / "loader-called").exists()
    junit = ET.parse(result.artifacts / "junit.xml")
    refusals = [*junit.iter("error"), *junit.iter("failure")]
    assert len(list(junit.iter("error"))) == 4
    assert len(list(junit.iter("failure"))) == 1
    assert all("ExecutionPolicyRefusal" in (refusal.text or "") for refusal in refusals)
    assert all("execution_policy_refusal" in (refusal.text or "") for refusal in refusals)
    verdict = compare_hosted_baseline.compare_sets(
        set(result.failed_nodes), set(), dict(result.summary)
    )
    assert verdict["verdict"] == "fail"
    assert verdict["new_failure_node_ids"] == sorted(REFUSALS)


def test_collection_errors_and_refusals_both_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = measure(tmp_path, monkeypatch, collection_error=True)
    assert result.code == 1
    assert result.summary["selected"] == 6
    assert result.summary["passed"] == 1
    assert result.summary["failed"] == 5
    assert result.failed_nodes == REFUSALS
    assert result.summary["collection_error_nodes"] == ["tests/test_broken.py"]
    assert result.summary["collection_errors"] == 1
    assert result.summary["skipped"] == result.summary["xfailed"] == 0
    assert not (tmp_path / "loader-called").exists()
    command = (result.artifacts / "exact-pytest-command.txt").read_text()
    assert "--continue-on-collection-errors" in command
    errors = list(ET.parse(result.artifacts / "junit.xml").iter("error"))
    assert len(errors) == 5
    assert any("unrelated_collection_sentinel" in (error.text or "") for error in errors)
    verdict = compare_hosted_baseline.compare_sets(
        set(result.failed_nodes), set(), dict(result.summary)
    )
    assert verdict["verdict"] == "fail"
    assert verdict["collection_errors"] == 1


def test_collection_is_offline_and_does_not_load_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = measure(tmp_path, monkeypatch, collect_only=True)
    assert result.code == 0
    assert result.summary["selected"] == 6
    assert not result.failed_nodes
    assert not (tmp_path / "loader-called").exists()
    probe = json.loads((tmp_path / "collection.json").read_text())
    assert probe == {
        "hub_offline": True,
        "transformers_offline": "1",
        "cuda_visible": "",
        "interpreter": sys.executable,
    }


def test_child_pytest_inherits_policy_outside_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = measure(tmp_path, monkeypatch, child=True)
    assert result.code == 1
    assert result.summary["selected"] == 7
    assert result.summary["passed"] == 2
    assert result.failed_nodes == REFUSALS
    assert not (tmp_path / "loader-called").exists()
    assert "ExecutionPolicyRefusal" in (tmp_path / "child/pytest.log").read_text()


def test_workflow_controls_cover_pytest_children() -> None:
    environment = workflow_environment()
    assert environment["HF_HUB_OFFLINE"] == environment["TRANSFORMERS_OFFLINE"] == "1"
    assert environment["CUDA_VISIBLE_DEVICES"] == ""
    assert environment["OFFSHORE_DL_TEST_EXECUTION_POLICY"] == "synthetic-cpu"
    assert environment["PYTEST_PLUGINS"] == "scripts.ci.pytest_execution_policy"
    assert all(Path(part).is_absolute() for part in environment["PYTHONPATH"].split(":"))


def test_actions_policy_does_not_require_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = measure(tmp_path, monkeypatch, explicit_policy=False)
    assert result.failed_nodes == REFUSALS
    assert not (tmp_path / "loader-called").exists()
    assert "ExecutionPolicyRefusal" in (result.artifacts / "pytest.log").read_text()


def test_loader_sentinel_detects_unrestricted_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = measure(tmp_path, monkeypatch, github_actions=False, explicit_policy=False)
    assert result.failed_nodes == REFUSALS
    assert (tmp_path / "loader-called").read_text() == "loader called"
    log = (result.artifacts / "pytest.log").read_text()
    assert "synthetic loader reached" in log
    assert "ExecutionPolicyRefusal" not in log


@pytest.mark.parametrize("collection_error", [False, True])
def test_automatic_verdict_refuses_full_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, collection_error: bool
) -> None:
    result = measure(tmp_path, monkeypatch, collection_error=collection_error)
    policy = tmp_path / "policy.json"
    _ = policy.write_text(json.dumps({
        "policy_status": "pass", "bootstrap_mode": False,
        "base_baseline_present": True, "head_baseline_present": True,
        "base_failed_node_ids": [], "declared_resolved_node_ids": [],
    }), encoding="utf-8")
    baseline = tmp_path / "baseline.txt"
    _ = baseline.write_text("", encoding="utf-8")
    verdict_path = tmp_path / "verdict.json"
    receipt_path = tmp_path / "receipt.json"
    process = subprocess.run([
        sys.executable, str(ROOT / "scripts/ci/hosted_baseline_policy.py"), "evaluate",
        "--policy", str(policy), "--summary", str(result.artifacts / "collection-summary.json"),
        "--failed-nodes", str(result.artifacts / "failed-node-ids.txt"),
        "--head-baseline", str(baseline), "--cpu-lock", str(ROOT / "requirements/cpu.lock.txt"),
        "--verification-lock", str(ROOT / "requirements/verification-jsonschema.lock.txt"),
        "--partition-manifest", str(tmp_path / "checkout/partition.txt"),
        "--verdict", str(verdict_path), "--receipt", str(receipt_path),
    ], capture_output=True, text=True, check=False, timeout=30)
    assert process.returncode == 1, process.stdout + process.stderr
    verdict = json.loads(verdict_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    assert verdict["status"] == receipt["verdict"] == "fail"
    assert verdict["new_failure_node_ids"] == sorted(REFUSALS)
    assert verdict["collection_errors"] == int(collection_error)
