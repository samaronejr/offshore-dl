from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ci" / "compare_failed_nodes.py"


def write_junit_xml(
    path: Path,
    failed_tests: list[tuple[str, str]],
    *,
    outcome: str = "failure",
) -> None:
    testcases = "\n".join(
        f'<testcase classname="{classname}" name="{name}"><{outcome}>boom</{outcome}></testcase>'
        for classname, name in failed_tests
    )
    path.write_text(
        f'<?xml version="1.0" encoding="utf-8"?>\n'
        f'<testsuites><testsuite>{testcases}</testsuite></testsuites>\n'
    )


def run_compare(junit_xml: Path, baseline: Path, *extra_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--junitxml",
            str(junit_xml),
            "--baseline",
            str(baseline),
            *extra_args,
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_clean_run_with_identical_failed_node_sets_exits_zero(tmp_path: Path) -> None:
    node_id = "tests/test_alpha.py::test_inherited"
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "baseline.txt"
    write_junit_xml(junit_xml, [("tests.test_alpha", "test_inherited")])
    baseline.write_text(f"{node_id}\n")

    result = run_compare(junit_xml, baseline)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Still inherited failures: 1" in result.stdout


def test_new_failure_cannot_be_netted_against_resolved_inherited_failure(
    tmp_path: Path,
) -> None:
    resolved_node = "tests/test_alpha.py::test_inherited"
    new_node = "tests/test_beta.py::test_regression"
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "baseline.txt"
    write_junit_xml(junit_xml, [("tests.test_beta", "test_regression")])
    baseline.write_text(f"{resolved_node}\n")

    result = run_compare(junit_xml, baseline)

    assert result.returncode == 1, result.stdout + result.stderr
    assert new_node in result.stdout
    assert resolved_node in result.stdout


def test_new_failure_exits_one_and_names_the_required_action(tmp_path: Path) -> None:
    inherited_node = "tests/test_alpha.py::test_inherited"
    new_node = "tests/test_beta.py::test_regression"
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "baseline.txt"
    write_junit_xml(
        junit_xml,
        [
            ("tests.test_alpha", "test_inherited"),
            ("tests.test_beta", "test_regression"),
        ],
    )
    baseline.write_text(f"{inherited_node}\n")

    result = run_compare(junit_xml, baseline)

    assert result.returncode == 1, result.stdout + result.stderr
    assert new_node in result.stdout
    assert "Fix the new failures before merging" in result.stdout


def test_undeclared_resolved_failure_exits_one_with_declaration_guidance(
    tmp_path: Path,
) -> None:
    resolved_node = "tests/test_alpha.py::test_inherited"
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "baseline.txt"
    write_junit_xml(junit_xml, [])
    baseline.write_text(f"{resolved_node}\n")

    result = run_compare(junit_xml, baseline)

    assert result.returncode == 1, result.stdout + result.stderr
    assert resolved_node in result.stdout
    assert "Declare intentional resolutions with --allow-resolved or --declare-resolved" in result.stdout
    assert "resolved-nodes:" in result.stdout


def test_all_resolved_failures_declared_by_repeatable_argument_exit_zero(
    tmp_path: Path,
) -> None:
    first_node = "tests/test_alpha.py::test_inherited"
    second_node = "tests/test_beta.py::TestLegacy::test_other"
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "baseline.txt"
    write_junit_xml(junit_xml, [])
    baseline.write_text(f"{first_node}\n{second_node}\n")

    result = run_compare(
        junit_xml,
        baseline,
        "--allow-resolved",
        second_node,
        "--allow-resolved",
        first_node,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert first_node in result.stdout
    assert second_node in result.stdout


def test_declaration_file_merges_with_allow_resolved_arguments(tmp_path: Path) -> None:
    file_declared_node = "tests/test_alpha.py::test_inherited"
    argument_declared_node = "tests/test_beta.py::TestLegacy::test_other"
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "baseline.txt"
    declarations = tmp_path / "resolved.txt"
    write_junit_xml(junit_xml, [])
    baseline.write_text(f"{file_declared_node}\n{argument_declared_node}\n")
    declarations.write_text(f"# copied from resolved-nodes:\n\n{file_declared_node}\n")

    result = run_compare(
        junit_xml,
        baseline,
        "--declare-resolved",
        str(declarations),
        "--allow-resolved",
        argument_declared_node,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Declared resolved failures: 2" in result.stdout


def test_error_element_counts_as_a_failed_node(tmp_path: Path) -> None:
    error_node = "tests/test_setup.py::test_collection_error"
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "baseline.txt"
    write_junit_xml(
        junit_xml,
        [("tests.test_setup", "test_collection_error")],
        outcome="error",
    )
    baseline.write_text("")

    result = run_compare(junit_xml, baseline)

    assert result.returncode == 1, result.stdout + result.stderr
    assert error_node in result.stdout


def test_baseline_ignores_comments_and_blank_lines(tmp_path: Path) -> None:
    node_id = "tests/test_alpha.py::test_inherited"
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "baseline.txt"
    write_junit_xml(junit_xml, [("tests.test_alpha", "test_inherited")])
    baseline.write_text(f"# inherited failures\n\n  {node_id}  \n# end\n")

    result = run_compare(junit_xml, baseline)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Baseline failed nodes: 1" in result.stdout


def test_empty_baseline_and_no_head_failures_exit_zero(tmp_path: Path) -> None:
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "baseline.txt"
    write_junit_xml(junit_xml, [])
    baseline.write_text("")

    result = run_compare(junit_xml, baseline)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Baseline failed nodes: 0" in result.stdout
    assert "HEAD failed nodes: 0" in result.stdout


def test_classname_and_name_reconstruct_class_based_pytest_node_id(
    tmp_path: Path,
) -> None:
    node_id = "tests/unit/test_widget.py::TestWidget::test_builds"
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "baseline.txt"
    write_junit_xml(
        junit_xml,
        [("tests.unit.test_widget.TestWidget", "test_builds")],
    )
    baseline.write_text(f"{node_id}\n")

    result = run_compare(junit_xml, baseline)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Still inherited failures: 1" in result.stdout


def test_malformed_junit_xml_exits_two_without_traceback(tmp_path: Path) -> None:
    junit_xml = tmp_path / "broken.xml"
    baseline = tmp_path / "baseline.txt"
    junit_xml.write_text("<testsuites><testsuite>")
    baseline.write_text("")

    result = run_compare(junit_xml, baseline)

    assert result.returncode == 2
    assert f"Could not parse JUnit XML {junit_xml}" in result.stderr
    assert "Traceback" not in result.stderr


def test_missing_junit_xml_exits_two_without_traceback(tmp_path: Path) -> None:
    junit_xml = tmp_path / "missing.xml"
    baseline = tmp_path / "baseline.txt"
    baseline.write_text("")

    result = run_compare(junit_xml, baseline)

    assert result.returncode == 2
    assert f"JUnit XML file does not exist: {junit_xml}" in result.stderr
    assert "Traceback" not in result.stderr


def test_missing_baseline_exits_two_with_specific_setup_error(tmp_path: Path) -> None:
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "missing-baseline.txt"
    write_junit_xml(junit_xml, [])

    result = run_compare(junit_xml, baseline)

    assert result.returncode == 2
    assert f"Baseline file does not exist: {baseline}" in result.stderr
    assert "Create the committed inherited-failure baseline" in result.stderr
    assert "Traceback" not in result.stderr


def test_missing_resolved_declaration_file_exits_two_without_traceback(
    tmp_path: Path,
) -> None:
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "baseline.txt"
    declarations = tmp_path / "missing-resolved.txt"
    write_junit_xml(junit_xml, [])
    baseline.write_text("")

    result = run_compare(
        junit_xml,
        baseline,
        "--declare-resolved",
        str(declarations),
    )

    assert result.returncode == 2
    assert f"Resolved declaration file does not exist: {declarations}" in result.stderr
    assert "Traceback" not in result.stderr


def test_json_output_contains_sorted_untruncated_set_report(tmp_path: Path) -> None:
    still_node = "tests/test_still.py::test_inherited"
    resolved_node = "tests/test_old.py::test_resolved"
    new_nodes = [
        "tests/test_zeta.py::test_new_z",
        "tests/test_alpha.py::test_new_a",
        "tests/test_middle.py::TestNew::test_new_m",
    ]
    junit_xml = tmp_path / "junit.xml"
    baseline = tmp_path / "baseline.txt"
    write_junit_xml(
        junit_xml,
        [
            ("tests.test_still", "test_inherited"),
            ("tests.test_zeta", "test_new_z"),
            ("tests.test_alpha", "test_new_a"),
            ("tests.test_middle.TestNew", "test_new_m"),
        ],
    )
    baseline.write_text(f"{resolved_node}\n{still_node}\n")

    result = run_compare(
        junit_xml,
        baseline,
        "--allow-resolved",
        resolved_node,
        "--format",
        "json",
    )

    assert result.returncode == 1, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "fail"
    assert payload["counts"] == {
        "baseline": 2,
        "declared_resolved": 1,
        "head": 4,
        "new": 3,
        "resolved": 1,
        "still": 1,
        "undeclared_resolved": 0,
    }
    assert payload["new"] == sorted(new_nodes)
    assert payload["resolved"] == [resolved_node]
    assert payload["still"] == [still_node]
    assert payload["declared_resolved"] == [resolved_node]
    assert payload["undeclared_resolved"] == []


def test_help_documents_set_rule_exit_codes_and_pr_declarations() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "new = head_failed - baseline" in result.stdout
    assert "resolved = baseline - head_failed" in result.stdout
    assert "still = baseline & head_failed" in result.stdout
    assert "Total counts are never compared" in result.stdout
    assert "Exit codes:" in result.stdout
    assert "0: no new failures and every resolved node is declared" in result.stdout
    assert "1: any new node, or any resolved node not explicitly declared" in result.stdout
    assert "2: invalid CLI usage or unreadable/malformed input" in result.stdout
    assert "resolved-nodes:" in result.stdout
