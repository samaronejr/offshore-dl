"""Enforce the schema-v3 acceptance ledger.

The ledger maps every one of the 90 merged-policy acceptance checks to
executable test node ids. These tests fail if a check becomes unmapped, if a
mapped node id stops existing, or if the ledger drifts from the proposal.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = REPO_ROOT / "tests" / "fixtures" / "rrv1_acceptance_ledger.json"
PROPOSAL_PATH = (
    REPO_ROOT / "reports" / "rrv1" / "gcp-authoritative-execution-contract-proposal.json"
)


def _ledger() -> dict:
    return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))


def _proposal_checks() -> list[dict]:
    payload = json.loads(PROPOSAL_PATH.read_text(encoding="utf-8"))
    return payload["implementation_acceptance_checks"]


def test_ledger_exists_and_is_strict_json() -> None:
    ledger = _ledger()
    assert ledger["gate"] == "rrv1-schema-v3-acceptance-ledger"
    assert ledger["total_checks"] == 90


def test_ledger_covers_every_proposal_check_exactly_once() -> None:
    proposal_ids = [check["id"] for check in _proposal_checks()]
    ledger_ids = [check["id"] for check in _ledger()["checks"]]
    assert len(proposal_ids) == 90
    assert ledger_ids == proposal_ids


def test_ledger_has_no_unmapped_checks() -> None:
    ledger = _ledger()
    assert ledger["unmapped_checks"] == []
    for check in ledger["checks"]:
        assert check["test_node_ids"], check["id"]


def test_ledger_preserves_each_declared_expectation() -> None:
    expectations = {c["id"]: c["expectation"] for c in _proposal_checks()}
    for check in _ledger()["checks"]:
        assert check["expectation"] == expectations[check["id"]]


def test_supplementary_checks_cover_the_correction_findings() -> None:
    ledger = _ledger()
    supplementary = {c["id"] for c in ledger["supplementary_checks"]}
    for required in (
        "production_v3_emitter_reachable",
        "expected_observed_identity_mismatch_fails",
        "fresh_finish_signed_identity_required",
        "environment_finish_hash_mismatch_fails",
        "schema_v3_state_version_correct",
        "capability_gated_activation",
        "standalone_script_v3_core_reachable",
        "campaign_ctl_direct_mode_core_reachable",
        "runtime_cli_contract_path_mismatch_fails",
        "runtime_package_hash_mismatch_fails",
        "validator_passed_must_be_boolean",
        "duplicate_validator_check_id_fails",
        "strict_validator_json_fails_on_duplicate_or_nan",
        "finish_signed_claim_mismatch_fails",
        "sif_runtime_surface_is_measured_inside_container",
        "host_runtime_facts_cannot_satisfy_v3_receipt",
        "sif_probe_is_hermetic",
        "sif_runtime_surface_drift_fails",
        "dirty_worktree_start_fails",
        "dirty_worktree_finish_fails",
        "git_commit_or_tree_drift_fails",
        "promotion_requires_clean_worktree",
        "single_hermetic_sif_runtime_probe",
        "legacy_nonhermetic_pip_freeze_is_not_used",
        "campaign_authority_binds_source_commit",
        "campaign_authority_binds_repository_tree",
        "pip_freeze_identity_matches_publication_semantics",
    ):
        assert required in supplementary, required


def test_validator_semantic_check_is_not_mapped_to_a_manifest_hash_test() -> None:
    """Finding 12: this check must exercise real validator content."""
    checks = {c["id"]: c["test_node_ids"] for c in _ledger()["checks"]}
    nodes = checks["technical_validator_contract_binding_mismatch_fails"]
    assert any(
        "validator_content_mutation" in n or "validator_semantics" in n for n in nodes
    ), nodes


def test_measurement_rule_check_compares_against_the_manifest_contract() -> None:
    checks = {c["id"]: c["test_node_ids"] for c in _ledger()["checks"]}
    nodes = checks["every_contract_field_has_exactly_one_measurement_rule"]
    assert any("covers_every_measured_contract_field" in n for n in nodes), nodes


def test_every_mapped_node_id_exists() -> None:
    """Collect the referenced suites and prove every mapped node id is real."""
    ledger = _ledger()
    nodes = {n for c in ledger["checks"] for n in c["test_node_ids"]}
    nodes |= {n for c in ledger["supplementary_checks"] for n in c["test_node_ids"]}
    files = sorted({n.split("::", 1)[0] for n in nodes})
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-o", "addopts=", *files],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(f"collection failed:\n{result.stdout[-2000:]}")
    available = {line.split("[")[0] for line in result.stdout.splitlines() if "::" in line}
    missing = sorted(nodes - available)
    assert not missing, f"ledger references {len(missing)} unknown nodes: {missing[:5]}"


def test_fail_closed_checks_are_mapped_to_negative_tests() -> None:
    """Every reject/invariant check must cite at least one test."""
    negative = [
        c for c in _ledger()["checks"]
        if c["expectation"] in {"reject", "invariant", "reject_without_revision"}
    ]
    assert len(negative) >= 55
    for check in negative:
        assert check["test_node_ids"], check["id"]
