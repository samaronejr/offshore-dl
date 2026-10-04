"""Coverage for the manual post-merge hosted baseline comparison."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import pytest

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
SCRIPT_PATH: Final = REPO_ROOT / "scripts" / "ci" / "compare_hosted_baseline.py"

NODE_A: Final = "tests/test_alpha.py::test_one"
NODE_B: Final = "tests/test_beta.py::test_two"
NODE_C: Final = "tests/test_gamma.py::test_three"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "compare_hosted_baseline_under_test", SCRIPT_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


comparator = _load()


def summary(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "collection_errors": 0,
        "pytest_exit_code": 1,
        "selected": 100,
        "failed": 2,
    }
    payload.update(overrides)
    return payload


def test_identical_sets_pass() -> None:
    result = comparator.compare_sets({NODE_A, NODE_B}, {NODE_A, NODE_B}, summary())

    assert result["verdict"] == "pass"
    assert result["errors"] == []
    assert result["new_failure_node_ids"] == []
    assert result["resolved_node_ids"] == []
    assert result["undeclared_resolved_node_ids"] == []


def test_new_failure_is_rejected() -> None:
    result = comparator.compare_sets(
        {NODE_A, NODE_B, NODE_C}, {NODE_A, NODE_B}, summary(failed=3)
    )

    assert result["verdict"] == "fail"
    assert result["new_failure_node_ids"] == [NODE_C]
    assert any("introduced hosted failed-node IDs" in e for e in result["errors"])


def test_disappearing_baseline_node_is_reported_as_undeclared() -> None:
    result = comparator.compare_sets({NODE_A}, {NODE_A, NODE_B}, summary(failed=1))

    assert result["verdict"] == "fail"
    assert result["resolved_node_ids"] == [NODE_B]
    assert result["undeclared_resolved_node_ids"] == [NODE_B]
    assert any("no declaration can exist" in e for e in result["errors"])


def test_nonzero_collection_errors_are_rejected() -> None:
    result = comparator.compare_sets(
        {NODE_A, NODE_B}, {NODE_A, NODE_B}, summary(collection_errors=2)
    )

    assert result["verdict"] == "fail"
    assert any("collection_errors must equal 0" in e for e in result["errors"])


def test_invalid_pytest_exit_code_is_rejected() -> None:
    result = comparator.compare_sets(
        {NODE_A, NODE_B}, {NODE_A, NODE_B}, summary(pytest_exit_code=2)
    )

    assert result["verdict"] == "fail"
    assert any("exit code must be 0 or 1" in e for e in result["errors"])


def test_zero_selected_is_rejected() -> None:
    result = comparator.compare_sets(
        {NODE_A, NODE_B}, {NODE_A, NODE_B}, summary(selected=0)
    )

    assert result["verdict"] == "fail"
    assert any("positive integer" in e for e in result["errors"])


def test_failed_count_mismatch_is_rejected() -> None:
    result = comparator.compare_sets(
        {NODE_A, NODE_B}, {NODE_A, NODE_B}, summary(failed=9)
    )

    assert result["verdict"] == "fail"
    assert any("failed count must equal" in e for e in result["errors"])


def test_infrastructure_error_is_surfaced() -> None:
    result = comparator.compare_sets(
        {NODE_A, NODE_B},
        {NODE_A, NODE_B},
        summary(infrastructure_error="measurement not started"),
    )

    assert result["verdict"] == "fail"
    assert any("infrastructure error" in e for e in result["errors"])


def test_node_reader_ignores_comments_and_blanks(tmp_path: Path) -> None:
    path = tmp_path / "nodes.txt"
    path.write_text(f"# header\n\n{NODE_A}\n  \n{NODE_B}\n", encoding="utf-8")
    nodes, errors = comparator.read_nodes(path, "set")

    assert errors == []
    assert nodes == {NODE_A, NODE_B}


def test_missing_node_file_is_reported(tmp_path: Path) -> None:
    nodes, errors = comparator.read_nodes(tmp_path / "absent.txt", "measured set")

    assert nodes == set()
    assert any("does not exist" in error for error in errors)


def test_malformed_summary_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "summary.json"
    path.write_text("{not json", encoding="utf-8")
    payload, errors = comparator.read_summary(path)

    assert payload == {}
    assert any("cannot read collection summary" in error for error in errors)


def test_non_object_summary_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "summary.json"
    path.write_text("[]", encoding="utf-8")
    payload, errors = comparator.read_summary(path)

    assert payload == {}
    assert any("must contain a JSON object" in error for error in errors)


def _write_case(tmp_path: Path, measured: list[str], committed: list[str]) -> Path:
    (tmp_path / "summary.json").write_text(
        json.dumps(summary(failed=len(measured))), encoding="utf-8"
    )
    (tmp_path / "failed.txt").write_text(
        "".join(f"{node}\n" for node in measured), encoding="utf-8"
    )
    (tmp_path / "baseline.txt").write_text(
        "# committed baseline\n" + "".join(f"{node}\n" for node in committed),
        encoding="utf-8",
    )
    (tmp_path / "cpu.lock.txt").write_text("torch==2.5.1+cpu\n", encoding="utf-8")
    (tmp_path / "verification.lock.txt").write_text("jsonschema==4.26.0\n", encoding="utf-8")
    (tmp_path / "manifest.txt").write_text("tests\n", encoding="utf-8")
    return tmp_path / "comparison.json"


def _run(tmp_path: Path, output: Path) -> int:
    args = comparator.build_parser().parse_args(
        [
            "--summary",
            str(tmp_path / "summary.json"),
            "--failed-nodes",
            str(tmp_path / "failed.txt"),
            "--baseline",
            str(tmp_path / "baseline.txt"),
            "--cpu-lock",
            str(tmp_path / "cpu.lock.txt"),
            "--verification-lock",
            str(tmp_path / "verification.lock.txt"),
            "--partition-manifest",
            str(tmp_path / "manifest.txt"),
            "--output",
            str(output),
        ]
    )
    comparison = comparator.build_comparison(args)
    output.write_text(json.dumps(comparison, indent=2, sort_keys=True), encoding="utf-8")
    return 0 if comparison["verdict"] == "pass" else 1


def test_end_to_end_matching_measurement_emits_full_provenance(tmp_path: Path) -> None:
    output = _write_case(tmp_path, [NODE_A, NODE_B], [NODE_A, NODE_B])
    code = _run(tmp_path, output)
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert code == 0
    assert payload["verdict"] == "pass"
    assert payload["errors"] == []
    for field in (
        "source_sha",
        "repository_tree_hash",
        "runner_image_name",
        "runner_image_version",
        "python_version",
        "cpu_lock_sha256",
        "verification_lock_sha256",
        "cpu_verification_lockset",
        "partition_manifest_sha256",
        "measured_failed_node_ids",
        "committed_failed_node_ids",
        "new_failure_node_ids",
        "resolved_node_ids",
        "verdict",
        "errors",
    ):
        assert field in payload, f"missing required field {field}"
    assert len(payload["cpu_lock_sha256"]) == 64
    assert len(payload["verification_lock_sha256"]) == 64
    assert payload["cpu_verification_lockset"] == {
        "base": payload["cpu_lock_sha256"],
        "verification": payload["verification_lock_sha256"],
    }
    assert len(payload["partition_manifest_sha256"]) == 64


def test_end_to_end_divergent_measurement_fails(tmp_path: Path) -> None:
    output = _write_case(tmp_path, [NODE_A, NODE_C], [NODE_A, NODE_B])
    code = _run(tmp_path, output)
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert code == 1
    assert payload["verdict"] == "fail"
    assert payload["new_failure_node_ids"] == [NODE_C]
    assert payload["undeclared_resolved_node_ids"] == [NODE_B]


def test_committed_hosted_baseline_is_readable_and_nonempty() -> None:
    nodes, errors = comparator.read_nodes(
        REPO_ROOT / "tests" / "baselines" / "inherited_failures_hosted_cpu_py311.txt",
        "committed hosted baseline",
    )

    assert errors == []
    assert len(nodes) == 27
    assert "tests/test_sweep_utils.py::test_zero_shot_evaluate_uses_train_mase_context" not in nodes


@pytest.mark.parametrize("value", [None, True, "3"])
def test_optional_int_rejects_non_integers(value: Any) -> None:
    assert comparator._optional_int({"selected": value}, "selected") is None
