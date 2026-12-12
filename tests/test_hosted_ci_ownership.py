from __future__ import annotations

import copy
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.ci import hosted_ci_ownership

ENG = "tests/test_synthetic.py::test_engineering"
REPLAY = "tests/test_synthetic.py::test_replay"
KNOWN = "tests/test_synthetic.py::test_known"
RESOLVED = "tests/test_synthetic.py::test_resolved"
REFERENCE = "tests/test_synthetic.py::test_reference"
ASSET = "tests/test_synthetic.py::test_asset"
MODEL = "tests/test_synthetic.py::test_model"
SKIP = "tests/test_synthetic.py::test_coverage_gap"
DESELECTED = "tests/test_synthetic.py::test_deselected"


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def packet(tmp_path: Path) -> dict[str, Any]:
    result = {
        ENG: "passed", REPLAY: "passed", KNOWN: "failure", RESOLVED: "passed",
        REFERENCE: "failure", ASSET: "failure", MODEL: "error", SKIP: "skipped",
    }
    manifest_path = tmp_path / "manifest.json"
    collection_path = tmp_path / "collection.json"
    index_path = tmp_path / "index.json"
    groups = []
    for owner, kind, node in (("reference", "historical_bytes", REFERENCE),
                              ("scientific", "artifact", ASSET), ("scientific", "model", MODEL)):
        groups.append({"id": kind, "owner": owner, "kind": kind, "node_ids": [node],
                       "capabilities": ["cpu"], "prerequisites": ["controlled fixture"],
                       "basis": ["independent synthetic specification"],
                       "satisfying_evidence": "Exact assertion and authenticated inputs."})
    manifest = {"schema_version": 1, "default_owner": "engineering", "groups": groups,
                "engineering_required_node_ids": [REPLAY], "reviewed_skip_node_ids": [SKIP]}
    write_json(manifest_path, manifest)
    expected = {
        "source_sha": "a" * 40, "tree": "b" * 40, "base_sha": "c" * 40,
        "run_id": 123, "attempt": 1,
        "cpu_lock_sha256": "d" * 64, "verification_lock_sha256": "e" * 64,
        "partition_manifest_sha256": "f" * 64,
        "ownership_manifest_sha256": hosted_ci_ownership.sha256(manifest_path),
        "head_baseline_node_ids": [KNOWN], "base_failed_node_ids": [KNOWN, RESOLVED],
        "declared_resolved_node_ids": [RESOLVED],
    }
    collection = {"schema_version": 1, "origin": "same-measurement", "source_sha": expected["source_sha"],
                  "source_tree": expected["tree"], "selection_manifest_sha256": "f" * 64,
                  "selected_node_ids": sorted(result), "deselected_node_ids": [DESELECTED],
                  "collection_error_nodes": [], "model_required_node_ids": [MODEL],
                  "collection_errors": 0, "binding_errors": [], "collection_finished": True,
                  "pytest_exit_code": 1}
    write_json(collection_path, collection)
    failed = sorted([KNOWN, REFERENCE, ASSET, MODEL])
    unexpected = sorted([REFERENCE, ASSET, MODEL])
    errors = ["measured hosted failed-node set must exactly equal the committed HEAD baseline",
              "normal comparison found new hosted failed-node IDs"]
    verdict = {"schema_version": 1, "status": "fail", "errors": errors,
               "bootstrap_mode": False, "base_baseline_present": True,
               "head_baseline_present": True, "collection_errors": 0, "pytest_exit_code": 1,
               "measured_failed_node_ids": failed, "head_baseline_failed_node_ids": [KNOWN],
               "unexpected_measured_node_ids": unexpected, "missing_measured_node_ids": [],
               "new_failure_node_ids": unexpected, "resolved_node_ids": [RESOLVED],
               "still_inherited_node_ids": [KNOWN], "declared_resolved_node_ids": [RESOLVED]}
    counts = {"selected": 8, "collected": 9, "deselected": 1, "passed": 3, "failed": 4,
              "skipped": 1, "collection_errors": 0, "xfailed": 0, "xpassed": 0, "pytest_exit_code": 1}
    command = "python -m pytest controlled-fixture"
    receipt = {**counts, "receipt_schema_version": 1, "source_sha": expected["source_sha"], "repository_tree_hash": expected["tree"],
               "verdict": "fail", "sorted_failed_node_ids": failed, "exact_pytest_command": command,
               **{key: expected[key] for key in ("cpu_lock_sha256", "verification_lock_sha256", "partition_manifest_sha256")}}
    policy = {"schema_version": 1, "policy_status": "pass", "errors": [], "bootstrap_mode": False,
              "base_baseline_present": True, "head_baseline_present": True,
              "head_sha": expected["source_sha"], "base_sha": expected["base_sha"],
              **{key: expected[key] for key in ("head_baseline_node_ids", "base_failed_node_ids", "declared_resolved_node_ids")}}
    for name, value in (("baseline-policy.json", policy), ("baseline-receipt.json", receipt),
                        ("baseline-verdict.json", verdict), ("collection-summary.json",
                         {**counts, "schema_version": 1, "exact_pytest_command": command, "collection_error_nodes": []})):
        write_json(tmp_path / name, value)
    (tmp_path / "failed-node-ids.txt").write_text("\n".join(failed) + "\n", encoding="utf-8")
    (tmp_path / "raw-pytest-exit-code.txt").write_text("1\n", encoding="utf-8")
    (tmp_path / "exact-pytest-command.txt").write_text(command + "\n", encoding="utf-8")
    (tmp_path / "pytest.log").write_text("synthetic log\n", encoding="utf-8")
    suite = ET.Element("testsuite", tests="8", failures="3", errors="1", skipped="1")
    for node, status in result.items():
        case = ET.SubElement(suite, "testcase", classname="tests.test_synthetic", name=node.split("::")[1])
        if status != "passed":
            ET.SubElement(case, status)
        if node == MODEL:
            properties = ET.SubElement(case, "properties")
            ET.SubElement(properties, "property", name="execution_policy_refusal", value="real_weights")
    ET.ElementTree(suite).write(tmp_path / "junit.xml", encoding="utf-8")
    producer = {"name": "baseline-vs-head", "status": "completed", "conclusion": "failure",
                "head_sha": expected["source_sha"], "run_id": 123, "run_attempt": 1,
                "steps": [{"name": name, "status": "completed", "conclusion": "success"}
                          for name in hosted_ci_ownership.REQUIRED_STEPS] +
                         [{"name": hosted_ci_ownership.FULL_STEP, "status": "completed", "conclusion": "failure"}]}
    return {"bundle": tmp_path, "collection": collection_path, "index": index_path,
            "manifest": manifest_path, "expected": expected, "producer": producer}


def reseal(packet: dict[str, Any]) -> None:
    write_json(packet["index"], hosted_ci_ownership.seal(packet["bundle"], packet["collection"],
               packet["manifest"], 123, 1))


def evaluate(packet: dict[str, Any]) -> dict[str, Any]:
    return hosted_ci_ownership.evaluate(packet["bundle"], packet["collection"], packet["index"],
                                        packet["manifest"], packet["producer"], packet["expected"])


def test_engineering_debt_does_not_promote_reference_or_asset_acceptance(packet: dict[str, Any]) -> None:
    reseal(packet)
    report = evaluate(packet)
    assert report["input_status"] == "valid", report
    engineering = report["outcomes"]["engineering-verification"]
    assert engineering["status"] == "pass"
    assert engineering["passed"] == 3
    assert engineering["known_maintained_failure_node_ids"] == [KNOWN]
    assert engineering["skipped_node_ids"] == [SKIP]
    assert engineering["coverage_complete"] is False
    assert report["outcomes"]["frozen-reference-agreement"]["status"] == "fail"
    assert report["outcomes"]["asset-backed-scientific-acceptance"]["status"] == "unmet"
    assert report["full_acceptance"] is False
    assert report["original_full_comparator"]["status"] == "fail"
    assert report["coverage"]["union_equal"] is True
    assert report["coverage"]["deselected_node_ids"] == [DESELECTED]


def test_absent_measurement_cannot_produce_success(tmp_path: Path) -> None:
    report = hosted_ci_ownership.evaluate(
        tmp_path, tmp_path / "collection.json", tmp_path / "index.json",
        tmp_path / "manifest.json", {}, {},
    )
    assert report["input_status"] == "invalid"
    assert report["full_acceptance"] is False
    assert all(result["status"] == "invalid" for result in report["outcomes"].values())


@pytest.mark.parametrize("defect", [
    "missing-selected", "duplicate-selected", "unexpected-selected", "overlap",
    "collection-error", "incomplete-collection", "wrong-source", "wrong-tree",
    "wrong-selection-hash", "unknown-model", "model-not-declared", "binding-error",
])
def test_collection_defects_fail_closed(packet: dict[str, Any], defect: str) -> None:
    collection = hosted_ci_ownership.read_object(packet["collection"])
    if defect == "missing-selected":
        collection["selected_node_ids"].remove(ENG)
    elif defect == "duplicate-selected":
        collection["selected_node_ids"].append(ENG)
    elif defect == "unexpected-selected":
        collection["selected_node_ids"].append("tests/test_synthetic.py::test_new")
    elif defect == "overlap":
        collection["deselected_node_ids"].append(ENG)
    elif defect == "collection-error":
        collection["collection_error_nodes"] = ["tests/test_broken.py"]
    elif defect == "incomplete-collection":
        collection["collection_finished"] = False
    elif defect == "wrong-source":
        collection["source_sha"] = "9" * 40
    elif defect == "wrong-tree":
        collection["source_tree"] = "9" * 40
    elif defect == "wrong-selection-hash":
        collection["selection_manifest_sha256"] = "9" * 64
    elif defect == "unknown-model":
        collection["model_required_node_ids"].append(ENG)
    elif defect == "model-not-declared":
        collection["model_required_node_ids"] = []
    else:
        collection["binding_errors"] = ["cannot read manifest"]
    write_json(packet["collection"], collection)
    reseal(packet)
    assert evaluate(packet)["input_status"] == "invalid"


@pytest.mark.parametrize("defect", [
    "duplicate", "ambiguous", "wildcard", "module", "absent-node", "unknown-owner",
    "unknown-capability", "missing-prerequisite", "missing-proof", "baseline-as-asset", "replay-as-asset",
])
def test_invalid_ownership_rejected_even_with_matching_manifest_hash(packet: dict[str, Any], defect: str) -> None:
    manifest = hosted_ci_ownership.read_object(packet["manifest"])
    group = manifest["groups"][1]
    if defect == "duplicate":
        group["node_ids"].append(ASSET)
    elif defect == "ambiguous":
        manifest["groups"][0]["node_ids"].append(ASSET)
    elif defect == "wildcard":
        group["node_ids"] = ["tests/test_synthetic.py::test_*"]
    elif defect == "module":
        group["node_ids"] = ["tests/test_synthetic.py"]
    elif defect == "absent-node":
        group["node_ids"] = ["tests/test_synthetic.py::test_unknown"]
    elif defect == "unknown-owner":
        group["owner"] = "ignored"
    elif defect == "unknown-capability":
        group["capabilities"] = ["unknown"]
    elif defect == "missing-prerequisite":
        group["prerequisites"] = []
    elif defect == "missing-proof":
        group.pop("satisfying_evidence")
    elif defect == "baseline-as-asset":
        group["node_ids"] = [KNOWN]
    else:
        group["node_ids"] = [REPLAY]
    write_json(packet["manifest"], manifest)
    packet["expected"]["ownership_manifest_sha256"] = hosted_ci_ownership.sha256(packet["manifest"])
    reseal(packet)
    assert evaluate(packet)["input_status"] == "invalid"


def test_unapproved_engineering_asset_reassignment_breaks_source_manifest_binding(packet: dict[str, Any]) -> None:
    manifest = hosted_ci_ownership.read_object(packet["manifest"])
    manifest["groups"][1]["node_ids"].append(ENG)
    write_json(packet["manifest"], manifest)
    reseal(packet)
    report = evaluate(packet)
    assert report["input_status"] == "invalid"
    assert "ownership_manifest_sha256" in report["errors"][0]


@pytest.mark.parametrize("defect", ["missing-index", "missing-binding", "wrong-binding", "changed-raw", "truncated-junit", "duplicate-junit", "wrong-totals", "missing-result", "wrong-lock", "wrong-full-verdict"])
def test_input_integrity_errors_prevent_all_success(packet: dict[str, Any], defect: str) -> None:
    if defect == "missing-binding":
        packet["expected"].pop("source_sha")
    elif defect == "wrong-binding":
        packet["expected"]["attempt"] = 2
    elif defect == "wrong-lock":
        packet["expected"]["cpu_lock_sha256"] = "9" * 64
    elif defect in {"truncated-junit", "duplicate-junit", "missing-result"}:
        path = packet["bundle"] / "junit.xml"
        suite = ET.parse(path).getroot()
        if defect == "truncated-junit":
            path.write_text("<testsuite>", encoding="utf-8")
        else:
            if defect == "duplicate-junit":
                suite.append(copy.deepcopy(suite[0]))
                suite.set("tests", "9")
            else:
                suite.remove(suite[0])
                suite.set("tests", "7")
            ET.ElementTree(suite).write(path, encoding="utf-8")
    elif defect == "wrong-totals":
        path = packet["bundle"] / "collection-summary.json"
        value = hosted_ci_ownership.read_object(path)
        value["passed"] += 1
        write_json(path, value)
    elif defect == "wrong-full-verdict":
        path = packet["bundle"] / "baseline-verdict.json"
        value = hosted_ci_ownership.read_object(path)
        value["status"] = "pass"
        write_json(path, value)
    reseal(packet)
    if defect == "missing-index":
        packet["index"].unlink()
    elif defect == "changed-raw":
        (packet["bundle"] / "pytest.log").write_text("changed after sealing", encoding="utf-8")
    report = evaluate(packet)
    assert report["input_status"] == "invalid"
    assert all(value["status"] == "invalid" for value in report["outcomes"].values())


@pytest.mark.parametrize("defect", ["cancelled", "active", "unrelated-failure", "measurement-skipped", "upload-failure", "missing-steps", "wrong-run", "wrong-attempt", "wrong-head"])
def test_failed_or_absent_producer_cannot_make_green_check(packet: dict[str, Any], defect: str) -> None:
    producer = packet["producer"]
    if defect == "cancelled":
        producer["conclusion"] = "cancelled"
    elif defect == "active":
        producer["status"] = "in_progress"
    elif defect == "unrelated-failure":
        producer["steps"].append({"name": "Unexpected failing setup", "status": "completed", "conclusion": "failure"})
    elif defect in {"measurement-skipped", "upload-failure"}:
        name = hosted_ci_ownership.REQUIRED_STEPS[-2 if defect == "measurement-skipped" else -1]
        next(step for step in producer["steps"] if step["name"] == name)["conclusion"] = (
            "skipped" if defect == "measurement-skipped" else "failure"
        )
    elif defect == "missing-steps":
        producer["steps"] = []
    else:
        producer[{"wrong-run": "run_id", "wrong-attempt": "run_attempt", "wrong-head": "head_sha"}[defect]] = "wrong"
    reseal(packet)
    assert evaluate(packet)["input_status"] == "invalid"


def change_outcome(packet: dict[str, Any], node: str, status: str) -> None:
    path = packet["bundle"] / "junit.xml"
    suite = ET.parse(path).getroot()
    case = next(case for case in suite if case.get("name") == node.split("::")[1])
    case[:] = []
    if status != "passed":
        ET.SubElement(case, status)
    results = {item: sum(case.find(item) is not None for case in suite)
               for item in ("failure", "error", "skipped")}
    suite.set("failures", str(results["failure"]))
    suite.set("errors", str(results["error"]))
    suite.set("skipped", str(results["skipped"]))
    ET.ElementTree(suite).write(path, encoding="utf-8")
    outcomes, _ = hosted_ci_ownership.junit_outcomes(path)
    failed = {node for node, value in outcomes.items() if value in {"failure", "error"}}
    (packet["bundle"] / "failed-node-ids.txt").write_text("\n".join(sorted(failed)) + "\n", encoding="utf-8")
    for name in ("collection-summary.json", "baseline-receipt.json"):
        path = packet["bundle"] / name
        payload = hosted_ci_ownership.read_object(path)
        payload.update({"passed": 8 - len(failed) - results["skipped"], "failed": len(failed), "skipped": results["skipped"]})
        if name.startswith("baseline-receipt"):
            payload["sorted_failed_node_ids"] = sorted(failed)
        write_json(path, payload)
    verdict = hosted_ci_ownership.read_object(packet["bundle"] / "baseline-verdict.json")
    verdict.update(hosted_ci_ownership.compare_node_sets(failed, {KNOWN}, {KNOWN, RESOLVED}, {RESOLVED}))
    write_json(packet["bundle"] / "baseline-verdict.json", verdict)


def test_new_engineering_failure_is_not_hidden_by_scientific_families(packet: dict[str, Any]) -> None:
    change_outcome(packet, ENG, "failure")
    reseal(packet)
    report = evaluate(packet)
    assert report["input_status"] == "valid", report
    engineering = report["outcomes"]["engineering-verification"]
    assert engineering["status"] == "fail"
    assert engineering["unexpected_failure_node_ids"] == [ENG]


@pytest.mark.parametrize("node", [KNOWN, RESOLVED, REPLAY])
def test_skipped_baseline_resolution_or_replay_cannot_pass(packet: dict[str, Any], node: str) -> None:
    change_outcome(packet, node, "skipped")
    manifest = hosted_ci_ownership.read_object(packet["manifest"])
    manifest["reviewed_skip_node_ids"].append(node)
    write_json(packet["manifest"], manifest)
    packet["expected"]["ownership_manifest_sha256"] = hosted_ci_ownership.sha256(packet["manifest"])
    reseal(packet)
    assert evaluate(packet)["outcomes"]["engineering-verification"]["status"] == "fail"


def test_new_engineering_skip_requires_review(packet: dict[str, Any]) -> None:
    change_outcome(packet, ENG, "skipped")
    reseal(packet)
    result = evaluate(packet)["outcomes"]["engineering-verification"]
    assert result["status"] == "fail"
    assert "unreviewed engineering skips" in result["errors"]


def test_passing_raw_asset_tests_do_not_authenticate_missing_inputs_or_resources(packet: dict[str, Any]) -> None:
    change_outcome(packet, ASSET, "passed")
    change_outcome(packet, MODEL, "passed")
    reseal(packet)
    report = evaluate(packet)
    assert report["input_status"] == "valid", report
    scientific = report["outcomes"]["asset-backed-scientific-acceptance"]
    assert scientific["passed"] == 2
    assert scientific["status"] == "unmet"
    assert len(scientific["unmet_evidence"]) == 2
    assert report["full_acceptance"] is False


def test_passing_reference_is_byte_agreement_only(packet: dict[str, Any]) -> None:
    change_outcome(packet, REFERENCE, "passed")
    reseal(packet)
    report = evaluate(packet)
    assert report["outcomes"]["frozen-reference-agreement"]["status"] == "pass"
    assert "metadata is not recovered" in report["outcomes"]["frozen-reference-agreement"]["claim"]
    assert report["full_acceptance"] is False


@pytest.mark.parametrize("scope,expected_exit", [("engineering-verification", 0), ("frozen-reference-agreement", 1), ("asset-backed-scientific-acceptance", 1)])
def test_cli_enforces_distinct_named_outcomes(packet: dict[str, Any], monkeypatch: pytest.MonkeyPatch, scope: str, expected_exit: int) -> None:
    reseal(packet)
    producer_path = packet["bundle"] / "producer.json"
    write_json(producer_path, packet["producer"])
    output = packet["bundle"] / "derived-report.json"
    monkeypatch.setattr(hosted_ci_ownership, "trusted_bindings", lambda *_: packet["expected"])
    monkeypatch.setattr(hosted_ci_ownership, "git_text", lambda *_: "fixture-evaluator")
    monkeypatch.setattr(sys, "argv", ["ownership", "evaluate", "--bundle", str(packet["bundle"]),
        "--collection", str(packet["collection"]), "--index", str(packet["index"]),
        "--manifest", str(packet["manifest"]), "--producer", str(producer_path),
        "--source-sha", "a" * 40, "--base-sha", "c" * 40, "--run-id", "123", "--attempt", "1",
        "--scope", scope, "--output", str(output)])
    assert hosted_ci_ownership.main() == expected_exit
    assert json.loads(output.read_text())["full_acceptance"] is False


@pytest.mark.parametrize("defect", ["absent", "duplicate", "truncated"])
def test_producer_inventory_requires_one_complete_baseline_job(packet: dict[str, Any], defect: str) -> None:
    jobs = [packet["producer"]]
    total = 1
    if defect == "absent":
        jobs = []
        total = 0
    elif defect == "duplicate":
        jobs *= 2
        total = 2
    else:
        total = 100
    path = packet["bundle"] / "jobs.json"
    write_json(path, {"total_count": total, "jobs": jobs})
    with pytest.raises(hosted_ci_ownership.EvidenceError):
        hosted_ci_ownership.producer_job(path)


def test_derived_jobs_do_not_replace_or_repeat_the_full_measurement() -> None:
    root = Path(__file__).resolve().parents[1]
    workflow = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())
    jobs = workflow["jobs"]
    derived = jobs["ownership-verdicts"]
    assert derived["name"] == "${{ matrix.scope }}"
    assert derived["needs"] == "baseline-vs-head"
    assert derived["if"] == "always() && github.event_name == 'pull_request'"
    assert derived["strategy"]["fail-fast"] is False
    assert set(derived["strategy"]["matrix"]["scope"]) == set(hosted_ci_ownership.SCOPES)
    assert derived["runs-on"] == "ubuntu-24.04"
    assert derived["permissions"] == {"contents": "read", "actions": "read"}
    checkout = derived["steps"][0]
    assert checkout["with"]["ref"] == "${{ github.event.pull_request.head.sha }}"
    derived_commands = "\n".join(step.get("run", "") for step in derived["steps"])
    assert "pytest" not in derived_commands
    assert "pip install" not in derived_commands
    assert "--event-json" in derived_commands
    assert "--source-sha" in derived_commands and "--base-sha" in derived_commands
    assert "--scope" in derived_commands
    baseline = jobs["baseline-vs-head"]
    measurement = next(step for step in baseline["steps"] if step.get("id") == "pytest-measurement")
    assert measurement["if"] == "steps.install.outcome == 'success' && steps.preflight.outcome == 'success'"
    assert "scripts/ci/select_hosted_cpu_partition.py run" in measurement["run"]
    assert measurement["env"]["PYTEST_PLUGINS"] == "scripts.ci.pytest_execution_policy,scripts.ci.hosted_ci_collection"
    assert "OFFSHORE_DL_OWNERSHIP_COLLECTION_PID" not in measurement["env"]
    full = next(step for step in baseline["steps"] if step["name"] == hosted_ci_ownership.FULL_STEP)
    assert full["if"] == "always()"
    assert "exit \"$verdict_status\"" in full["run"]
    assert "continue-on-error" not in full
    assert sum(step.get("continue-on-error", False) for step in baseline["steps"]) == 1
    uploads = [step for step in baseline["steps"] if step["name"] == "Upload hosted baseline evidence"]
    assert len(uploads) == 1 and uploads[0]["if"] == "always()"
    assert workflow["env"]["PYTEST_PLUGINS"] == "scripts.ci.pytest_execution_policy"
    assert workflow["env"]["OFFSHORE_DL_TEST_EXECUTION_POLICY"] == "synthetic-cpu"
    assert workflow["env"]["HF_HUB_OFFLINE"] == workflow["env"]["TRANSFORMERS_OFFLINE"] == "1"
    assert workflow["env"]["CUDA_VISIBLE_DEVICES"] == ""
