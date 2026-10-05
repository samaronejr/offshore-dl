from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from scripts.ci.compare_failed_nodes import node_id_from_testcase
from scripts.ci.hosted_baseline_policy import compare_node_sets
from scripts.ci.verify_artifact_schema_shards import partition_facts

RAW_FILES = (
    "baseline-policy.json", "baseline-receipt.json", "baseline-verdict.json",
    "collection-summary.json", "failed-node-ids.txt", "junit.xml",
    "raw-pytest-exit-code.txt", "exact-pytest-command.txt", "pytest.log",
)
SCOPES = ("engineering-verification", "frozen-reference-agreement",
          "asset-backed-scientific-acceptance")
REQUIRED_STEPS = (
    "Check out the tested revision",
    "Authorize bootstrap or normal hosted baseline comparison",
    "Install the locked CPU environment", "Prove the hosted CPU execution class",
    "Measure the manifest-defined hosted partition", "Upload hosted baseline evidence",
)
FULL_STEP = "Record and enforce the hosted baseline verdict"
DIAGNOSTIC_STEP = "Observe Stage-1 sampler arithmetic without models"


class EvidenceError(ValueError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise EvidenceError(f"JSON object required: {path.name}")
    return value


def write_object(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def nodes(value: object, label: str) -> set[str]:
    if not isinstance(value, list) or not all(isinstance(node, str) for node in value):
        raise EvidenceError(f"invalid node list: {label}")
    if len(set(value)) != len(value):
        raise EvidenceError(f"duplicate nodes: {label}")
    if any(not node.startswith("tests/") or "::" not in node for node in value):
        raise EvidenceError(f"non-test identity: {label}")
    return set(value)


def seal(bundle: Path, collection: Path, manifest: Path, run_id: int, attempt: int) -> dict[str, Any]:
    receipt = read_object(bundle / "baseline-receipt.json")
    return {
        "schema_version": 1, "source_sha": receipt["source_sha"],
        "tree": receipt["repository_tree_hash"], "run_id": run_id, "attempt": attempt,
        "ownership_manifest_sha256": sha256(manifest),
        "collection_sha256": sha256(collection),
        "raw_file_sha256": {name: sha256(bundle / name) for name in RAW_FILES},
    }


def ownership(manifest: dict[str, Any], selected: set[str], protected: set[str]) -> dict[str, str]:
    if manifest.get("schema_version") != 1 or manifest.get("default_owner") != "engineering":
        raise EvidenceError("unsupported ownership manifest")
    groups = manifest.get("groups")
    if not isinstance(groups, list) or not groups:
        raise EvidenceError("missing explicit ownership groups")
    assigned: dict[str, str] = {}
    group_ids: set[str] = set()
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("id"), str):
            raise EvidenceError("invalid ownership group")
        if group["id"] in group_ids:
            raise EvidenceError("duplicate ownership group")
        group_ids.add(group["id"])
        owner, kind = group.get("owner"), group.get("kind")
        if not isinstance(owner, str) or not isinstance(kind, str):
            raise EvidenceError("missing owner or kind")
        if (owner, kind) not in {("reference", "historical_bytes"),
                                ("scientific", "model"), ("scientific", "data"),
                                ("scientific", "artifact")}:
            raise EvidenceError("unknown ownership capability")
        capabilities = group.get("capabilities")
        if (not isinstance(capabilities, list) or not capabilities
                or not set(capabilities) <= {"cpu", "cuda", "real_weights", "original_data",
                                             "original_artifacts", "git_objects", "owned_fake_boundary"}):
            raise EvidenceError("unknown resource capability")
        for key in ("prerequisites", "basis"):
            if not isinstance(group.get(key), list) or not group[key] or not all(
                isinstance(value, str) and value for value in group[key]
            ):
                raise EvidenceError(f"missing ownership {key}")
        if not isinstance(group.get("satisfying_evidence"), str) or not group["satisfying_evidence"]:
            raise EvidenceError("missing obligation evidence definition")
        exact = nodes(group.get("node_ids"), group["id"])
        if not exact or any("*" in node or "?" in node for node in exact):
            raise EvidenceError("ownership must use exact reviewed identities")
        if exact - selected:
            raise EvidenceError("owned node absent from selected measurement")
        if exact & protected:
            raise EvidenceError("engineering baseline/replay node cannot move ownership")
        if exact & assigned.keys():
            raise EvidenceError("ambiguous ownership")
        assigned.update(dict.fromkeys(exact, owner))
    return {node: assigned.get(node, "engineering") for node in selected}


def junit_outcomes(path: Path, additional_passed_subtests: int = 0) -> tuple[dict[str, str], set[str]]:
    root = ET.parse(path).getroot()
    if root.tag not in {"testsuites", "testsuite"}:
        raise EvidenceError("invalid JUnit root")
    suites = [root] if root.tag == "testsuite" else list(root)
    if additional_passed_subtests and len(suites) != 1:
        raise EvidenceError("subtest accounting requires one measurement suite")
    outcomes: dict[str, str] = {}
    refused: set[str] = set()
    for suite in suites:
        cases = suite.findall("testcase")
        if suite.tag != "testsuite" or int(suite.get("tests", "-1")) != len(cases) + additional_passed_subtests:
            raise EvidenceError("truncated or invalid JUnit suite")
        counts = {"failure": 0, "error": 0, "skipped": 0}
        for case in cases:
            node = node_id_from_testcase(case)
            if node in outcomes:
                raise EvidenceError("duplicate JUnit node")
            statuses = [status for status in counts if case.find(status) is not None]
            if len(statuses) > 1:
                raise EvidenceError("ambiguous JUnit outcome")
            status = statuses[0] if statuses else "passed"
            outcomes[node] = status
            if statuses:
                counts[status] += 1
            properties = case.findall("./properties/property")
            if any(prop.get("name") == "execution_policy_refusal" for prop in properties):
                if status != "error":
                    raise EvidenceError("policy refusal cannot be a passing result")
                refused.add(node)
        for xml_key, status in (("failures", "failure"), ("errors", "error"), ("skipped", "skipped")):
            if int(suite.get(xml_key, "-1")) != counts[status]:
                raise EvidenceError("inconsistent JUnit totals")
    return outcomes, refused


def validate_producer(producer: dict[str, Any], expected: dict[str, Any], full_status: str) -> None:
    for key, expected_key in (("head_sha", "source_sha"), ("run_id", "run_id"),
                              ("run_attempt", "attempt")):
        if producer.get(key) != expected.get(expected_key):
            raise EvidenceError(f"wrong producer {key}")
    if producer.get("name") != "baseline-vs-head" or producer.get("status") != "completed":
        raise EvidenceError("upstream measurement is not completed")
    if producer.get("conclusion") != ("success" if full_status == "pass" else "failure"):
        raise EvidenceError("unexpected upstream failure/cancellation")
    steps = producer.get("steps")
    if not isinstance(steps, list) or not all(isinstance(step, dict) for step in steps):
        raise EvidenceError("missing producer step evidence")
    by_name = {step.get("name"): step for step in steps}
    if len(by_name) != len(steps):
        raise EvidenceError("duplicate producer step")
    for name in REQUIRED_STEPS:
        step = by_name.get(name, {})
        if step.get("status") != "completed" or step.get("conclusion") != "success":
            raise EvidenceError(f"upstream required step did not succeed: {name}")
    full = by_name.get(FULL_STEP, {})
    if full.get("status") != "completed" or full.get("conclusion") != (
        "success" if full_status == "pass" else "failure"
    ):
        raise EvidenceError("full verdict step disagrees with retained verdict")
    for step in steps:
        if step.get("conclusion") not in {"success", "skipped"} and step.get("name") not in {
            FULL_STEP, DIAGNOSTIC_STEP
        }:
            raise EvidenceError(f"unexpected upstream step failure: {step.get('name')}")


def _evaluate(bundle: Path, collection_path: Path, index_path: Path, manifest_path: Path,
              producer: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    index = read_object(index_path)
    if type(index.get("schema_version")) is not int or index["schema_version"] != 1:
        raise EvidenceError("unsupported input index")
    for key in ("source_sha", "tree", "run_id", "attempt", "ownership_manifest_sha256"):
        if not expected.get(key) or index.get(key) != expected[key]:
            raise EvidenceError(f"missing or wrong input binding: {key}")
    if index["ownership_manifest_sha256"] != sha256(manifest_path):
        raise EvidenceError("ownership manifest hash mismatch")
    if index.get("collection_sha256") != sha256(collection_path):
        raise EvidenceError("collection sidecar hash mismatch")
    if index.get("raw_file_sha256") != {name: sha256(bundle / name) for name in RAW_FILES}:
        raise EvidenceError("raw evidence hash mismatch")
    receipt = read_object(bundle / "baseline-receipt.json")
    summary = read_object(bundle / "collection-summary.json")
    verdict = read_object(bundle / "baseline-verdict.json")
    policy = read_object(bundle / "baseline-policy.json")
    collection = read_object(collection_path)
    manifest = read_object(manifest_path)
    for payload, key in ((policy, "schema_version"), (verdict, "schema_version"),
                         (summary, "schema_version"), (receipt, "receipt_schema_version")):
        if type(payload.get(key)) is not int or payload[key] != 1:
            raise EvidenceError("missing or unsupported raw evidence schema")
    for key, actual in (("source_sha", receipt.get("source_sha")),
                        ("tree", receipt.get("repository_tree_hash")),
                        ("source_sha", policy.get("head_sha")), ("base_sha", policy.get("base_sha")),
                        ("source_sha", collection.get("source_sha")), ("tree", collection.get("source_tree"))):
        if not expected.get(key) or actual != expected[key]:
            raise EvidenceError(f"source evidence disagreement: {key}")
    for key in ("cpu_lock_sha256", "verification_lock_sha256", "partition_manifest_sha256"):
        if not expected.get(key) or receipt.get(key) != expected[key]:
            raise EvidenceError(f"environment/selection binding mismatch: {key}")
    if (collection.get("schema_version") != 1 or collection.get("collection_error_nodes") != []
            or collection.get("binding_errors") != [] or collection.get("collection_finished") is not True
            or collection.get("collection_errors") != 0
            or collection.get("selection_manifest_sha256") != expected["partition_manifest_sha256"]
            or collection.get("origin") not in {"same-measurement", "retained-source-collection"}):
        raise EvidenceError("invalid collection provenance or collection errors")
    selected = nodes(collection.get("selected_node_ids"), "selected")
    deselected = nodes(collection.get("deselected_node_ids"), "deselected")
    if selected & deselected:
        raise EvidenceError("selected/deselected overlap")
    subtests = collection.get("subtest_reports", [])
    if not isinstance(subtests, list) or any(
        not isinstance(report, dict) or report.get("outcome") != "passed"
        or report.get("node_id") not in selected for report in subtests
    ):
        raise EvidenceError("non-successful or invalid subtest evidence")
    extra_passes = len(subtests)
    if collection["origin"] == "retained-source-collection":
        anchor = manifest.get("reviewed_measurement", {})
        if any(anchor.get(key) != expected[key] for key in ("source_sha", "tree", "run_id", "attempt")):
            raise EvidenceError("retrospective collection does not match reviewed measurement")
        extra_passes = collection.get("derived_additional_passed_subtests")
        if type(extra_passes) is not int or extra_passes < 0:
            raise EvidenceError("missing retrospective subtest accounting")
    outcomes, refused = junit_outcomes(bundle / "junit.xml", extra_passes)
    if set(outcomes) != selected:
        raise EvidenceError("missing or unexpected JUnit identity")
    failed = {node for node, status in outcomes.items() if status in {"failure", "error"}}
    skipped = {node for node, status in outcomes.items() if status == "skipped"}
    measured_lines = (bundle / "failed-node-ids.txt").read_text(encoding="utf-8").splitlines()
    measured = nodes([line for line in measured_lines if line.strip()], "failed file")
    if failed != measured or sorted(failed) != receipt.get("sorted_failed_node_ids"):
        raise EvidenceError("failure identities disagree")
    counts = {"selected": len(selected), "deselected": len(deselected),
              "collected": len(selected) + len(deselected), "failed": len(failed),
              "skipped": len(skipped), "passed": len(selected) - len(failed) - len(skipped),
              "collection_errors": 0, "xfailed": 0, "xpassed": 0}
    for key, value in counts.items():
        if (type(summary.get(key)) is not int or summary[key] != value
                or type(receipt.get(key)) is not int or receipt[key] != value):
            raise EvidenceError(f"measurement count disagreement: {key}")
    if summary.get("infrastructure_error") or summary.get("collection_error_nodes") != []:
        raise EvidenceError("collection/infrastructure error")
    raw_exit = int((bundle / "raw-pytest-exit-code.txt").read_text(encoding="utf-8").strip())
    if raw_exit != (1 if failed else 0) or summary.get("pytest_exit_code") != raw_exit or receipt.get("pytest_exit_code") != raw_exit:
        raise EvidenceError("raw execution status inconsistent or incomplete")
    if collection.get("origin") == "same-measurement" and collection.get("pytest_exit_code") != raw_exit:
        raise EvidenceError("collection observer execution status disagreement")
    command = (bundle / "exact-pytest-command.txt").read_text(encoding="utf-8").strip()
    if command != summary.get("exact_pytest_command") or command != receipt.get("exact_pytest_command") or command == "not-run":
        raise EvidenceError("execution command mismatch")
    head = nodes(expected.get("head_baseline_node_ids"), "trusted head baseline")
    base = nodes(expected.get("base_failed_node_ids"), "trusted base baseline")
    declared = nodes(expected.get("declared_resolved_node_ids"), "trusted resolved declaration")
    if (policy.get("policy_status") != "pass" or policy.get("errors") != []
            or policy.get("bootstrap_mode") is not False
            or policy.get("base_baseline_present") is not True
            or policy.get("head_baseline_present") is not True
            or nodes(policy.get("head_baseline_node_ids"), "policy head baseline") != head
            or nodes(policy.get("base_failed_node_ids"), "policy base baseline") != base
            or nodes(policy.get("declared_resolved_node_ids"), "policy resolution") != declared):
        raise EvidenceError("baseline policy binding disagreement")
    comparison = compare_node_sets(failed, head, base, declared)
    for key, value in comparison.items():
        if verdict.get(key) != value:
            raise EvidenceError(f"full comparator disagreement: {key}")
    full_status = "fail" if comparison["errors"] else "pass"
    if verdict.get("status") != full_status or receipt.get("verdict") != full_status:
        raise EvidenceError("full comparator status disagreement")
    if (verdict.get("bootstrap_mode") is not False
            or verdict.get("base_baseline_present") is not True
            or verdict.get("head_baseline_present") is not True
            or verdict.get("collection_errors") != 0 or verdict.get("pytest_exit_code") != raw_exit):
        raise EvidenceError("full comparator execution metadata disagreement")
    validate_producer(producer, expected, full_status)
    required = nodes(manifest.get("engineering_required_node_ids"), "required replay")
    if not required <= selected or not base <= selected:
        raise EvidenceError("required replay/baseline identity missing")
    owners = ownership(manifest, selected, base | required)
    model_nodes = set().union(*(nodes(group["node_ids"], group["id"])
                               for group in manifest["groups"] if group["kind"] == "model"))
    capabilities = nodes(collection.get("model_required_node_ids"), "model capabilities")
    if capabilities != model_nodes or not refused <= model_nodes:
        raise EvidenceError("unreviewed model capability/ownership conflict")
    engineering = {node for node, owner in owners.items() if owner == "engineering"}
    engineering_failures = failed & engineering
    engineering_skips = skipped & engineering
    known_skips = nodes(manifest.get("reviewed_skip_node_ids"), "reviewed coverage gaps")
    engineering_comparison = compare_node_sets(engineering_failures, head, base, declared)
    engineering_errors = list(engineering_comparison["errors"])
    if engineering_skips - known_skips:
        engineering_errors.append("unreviewed engineering skips")
    if any(outcomes[node] != "passed" for node in declared | required):
        engineering_errors.append("resolved/replay nodes did not execute and pass")
    if any(outcomes[node] not in {"failure", "error"} for node in head):
        engineering_errors.append("maintained baseline nodes were not executed failures")
    scope_nodes = {
        "engineering-verification": engineering,
        "frozen-reference-agreement": {node for node, owner in owners.items() if owner == "reference"},
        "asset-backed-scientific-acceptance": {node for node, owner in owners.items() if owner == "scientific"},
    }
    proof = partition_facts(sorted(selected), {name: sorted(values) for name, values in scope_nodes.items()})
    if not all(proof[key] for key in ("union_equals_original", "all_pairwise_intersections_empty",
                                      "no_duplicate_assignment", "no_test_missing")):
        raise EvidenceError("ownership coverage proof failed")
    results = {}
    for scope, identities in scope_nodes.items():
        results[scope] = {
            "status": "unmet", "selected": len(identities),
            "passed": len(identities - failed - skipped),
            "non_successful_node_ids": sorted(identities & failed),
            "skipped_node_ids": sorted(identities & skipped),
            "node_results": {node: outcomes[node] for node in sorted(identities)},
        }
    results[SCOPES[0]].update({
        "status": "fail" if engineering_errors else "pass", "errors": engineering_errors,
        "known_maintained_failure_node_ids": sorted(engineering_failures & head),
        "unexpected_failure_node_ids": sorted(engineering_failures - head),
        "coverage_complete": not engineering_skips and not deselected,
        "baseline_comparison": engineering_comparison,
    })
    reference = results[SCOPES[1]]
    reference["status"] = (
        "fail" if reference["non_successful_node_ids"] else
        "pass" if reference["passed"] == reference["selected"] else "unmet"
    )
    reference["claim"] = "Byte agreement only; original execution runtime metadata is not recovered."
    scientific = results[SCOPES[2]]
    scientific["policy_refusal_node_ids"] = sorted(refused)
    scientific["unmet_evidence"] = [
        {"group_id": group["id"], "required": group["prerequisites"],
         "satisfying_evidence": group["satisfying_evidence"]}
        for group in manifest["groups"] if group["owner"] == "scientific"
    ]
    scientific["claim"] = "This CPU measurement supplies no authenticated asset/resource acceptance evidence."
    return {
        "schema_version": 1, "input_status": "valid", "full_acceptance": False,
        "measurement": index, "collection_origin": collection["origin"],
        "original_full_comparator": verdict, "outcomes": results,
        "coverage": {"counts": counts, "partition_proof": proof,
                     "union_equal": proof["union_equals_original"],
                     "pairwise_disjoint": proof["all_pairwise_intersections_empty"],
                     "unique_assignment": proof["no_duplicate_assignment"],
                     "additional_passed_subtests": extra_passes,
                     "deselected_node_ids": sorted(deselected), "owners": owners},
    }


def evaluate(bundle: Path, collection: Path, index: Path, manifest: Path,
             producer: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    try:
        return _evaluate(bundle, collection, index, manifest, producer, expected)
    except (OSError, ValueError, KeyError, TypeError, StopIteration, ET.ParseError) as error:
        return {
            "schema_version": 1, "input_status": "invalid", "full_acceptance": False,
            "errors": [str(error)],
            "outcomes": {scope: {"status": "invalid"} for scope in SCOPES},
        }


def git_text(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], check=True, capture_output=True,
                          text=True, timeout=30).stdout.strip()


def trusted_bindings(source: str, base: str, manifest: Path, run_id: int, attempt: int,
                     resolved: set[str]) -> dict[str, Any]:
    paths = {
        "cpu_lock_sha256": "requirements/cpu.lock.txt",
        "verification_lock_sha256": "requirements/verification-jsonschema.lock.txt",
        "partition_manifest_sha256": "tests/partitions/hosted_cpu_py311.txt",
    }
    result: dict[str, Any] = {
        "source_sha": source, "tree": git_text("rev-parse", f"{source}^{{tree}}"),
        "base_sha": base, "run_id": run_id, "attempt": attempt,
        "ownership_manifest_sha256": sha256(manifest),
        "declared_resolved_node_ids": sorted(resolved),
    }
    for key, path in paths.items():
        raw = subprocess.run(["git", "show", f"{source}:{path}"], check=True,
                             capture_output=True, timeout=30).stdout
        result[key] = hashlib.sha256(raw).hexdigest()
    baseline = "tests/baselines/inherited_failures_hosted_cpu_py311.txt"
    for key, commit in (("head_baseline_node_ids", source), ("base_failed_node_ids", base)):
        result[key] = sorted(line for raw in git_text("show", f"{commit}:{baseline}").splitlines()
                             if (line := raw.strip()) and not line.startswith("#"))
    return result


def producer_job(path: Path) -> dict[str, Any]:
    payload = read_object(path)
    if "jobs" not in payload:
        return payload
    jobs = payload["jobs"]
    if not isinstance(jobs, list):
        raise EvidenceError("invalid producer job inventory")
    candidates = [job for job in jobs if isinstance(job, dict) and job.get("name") == "baseline-vs-head"]
    if len(candidates) != 1 or payload.get("total_count") != len(jobs):
        raise EvidenceError("missing, ambiguous or truncated producer job inventory")
    return candidates[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("seal", "evaluate"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--producer", type=Path)
    parser.add_argument("--source-sha")
    parser.add_argument("--base-sha")
    parser.add_argument("--resolved-node", action="append", default=[])
    parser.add_argument("--event-json", type=Path)
    parser.add_argument("--scope", choices=SCOPES)
    args = parser.parse_args()
    try:
        if args.command == "seal":
            write_object(args.output, seal(args.bundle, args.collection, args.manifest, args.run_id, args.attempt))
            return 0
        if not all((args.index, args.producer, args.source_sha, args.base_sha, args.scope)):
            raise EvidenceError("evaluate requires index, producer, source, base and scope")
        resolved = set(args.resolved_node)
        if args.event_json:
            from scripts.ci.hosted_baseline_policy import (
                _event_values,
                _parse_resolved_nodes,
            )

            _, event_base, event_head, body = _event_values("pull_request", read_object(args.event_json))
            if (event_base, event_head) != (args.base_sha, args.source_sha):
                raise EvidenceError("event and expected source identities disagree")
            if git_text("rev-parse", "HEAD") != args.source_sha:
                raise EvidenceError("evaluator checkout is not the event head")
            relative_manifest = args.manifest.resolve().relative_to(Path.cwd()).as_posix()
            committed = subprocess.run(["git", "show", f"{args.source_sha}:{relative_manifest}"],
                                       check=True, capture_output=True, timeout=30).stdout
            if hashlib.sha256(committed).hexdigest() != sha256(args.manifest):
                raise EvidenceError("ownership manifest is not bound to event source")
            _, declared = _parse_resolved_nodes(body)
            if resolved and resolved != set(declared):
                raise EvidenceError("resolved declaration differs from PR event")
            resolved = set(declared)
        expected = trusted_bindings(args.source_sha, args.base_sha, args.manifest,
                                    args.run_id, args.attempt, resolved)
        report = evaluate(args.bundle, args.collection, args.index, args.manifest,
                          producer_job(args.producer), expected)
        report["evaluator_source_sha"] = git_text("rev-parse", "HEAD")
        report["evaluator_tree"] = git_text("rev-parse", "HEAD^{tree}")
        write_object(args.output, report)
        print(json.dumps({"input_status": report["input_status"],
                          "outcomes": {scope: value["status"] for scope, value in report["outcomes"].items()},
                          "errors": report.get("errors", [])}, sort_keys=True))
        return 0 if report["outcomes"][args.scope]["status"] == "pass" else 1
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"ownership evidence error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
