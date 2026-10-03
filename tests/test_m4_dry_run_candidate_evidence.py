"""Independently recompute the candidate M4 dry-run identities from committed evidence.

This suite deliberately re-derives every hash with a local implementation of the
ratified canonical algorithm rather than importing the generator, so a defect in
the generator cannot validate itself.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tests.m4_historical_source import CANDIDATE, assert_source_hash, source_bytes

EVIDENCE = Path("reports/rrv1/m4-schema-v3-dry-run-candidate.json")
PLAN = Path("reports/rrv1/m4-authoritative-six-cell-plan-c14939b5.json")
BASE = "c14939b5d28db26ceed456b6c66a38cb988e57a3"
CELL_REFS = ("3W-1", "3W-2", "CDF-1", "FC-1", "FC-2", "FC-3")


def canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def identity(value: object) -> str:
    return "sha256:" + hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_evidence_and_plan_parse_strictly(evidence: dict) -> None:
    canonical(evidence)
    canonical(json.loads(PLAN.read_text(encoding="utf-8")))


def test_candidate_identity_is_not_the_base_commit(evidence: dict) -> None:
    assert evidence["base_post_schema_v3_commit"] == BASE
    assert evidence["candidate_implementation_commit"] != BASE
    assert evidence["candidate_implementation_commit"] == CANDIDATE
    assert evidence["final_binding_deferred_until_pr30_merge"] is True


@pytest.mark.parametrize("ref", CELL_REFS)
def test_param_identity_recomputes(evidence: dict, ref: str) -> None:
    cell = evidence["cells"][ref]
    assert identity(cell["param_payload"]) == cell["param_identity"]


@pytest.mark.parametrize("ref", CELL_REFS)
def test_config_hash_recomputes(evidence: dict, ref: str) -> None:
    cell = evidence["cells"][ref]
    assert identity(cell["config_payload"]) == cell["config_hash"]


@pytest.mark.parametrize("ref", CELL_REFS)
def test_config_payload_file_hashes_match_historical_candidate(evidence: dict, ref: str) -> None:
    payload = evidence["cells"][ref]["config_payload"]
    records = [payload["launcher"], *payload["config_files"]]
    for record in records:
        content = source_bytes(
            payload["source_commit"],
            record["logical_path"],
            expected_revision=CANDIDATE,
        )
        assert_source_hash(content, record["sha256"])


@pytest.mark.parametrize("ref", CELL_REFS)
def test_param_payload_binds_candidate_commit(evidence: dict, ref: str) -> None:
    commit = evidence["candidate_implementation_commit"]
    assert evidence["cells"][ref]["param_payload"]["source_commit"] == commit
    assert evidence["cells"][ref]["config_payload"]["source_commit"] == commit


def test_config_files_sorted_by_logical_path(evidence: dict) -> None:
    for ref in CELL_REFS:
        paths = [f["logical_path"] for f in evidence["cells"][ref]["config_payload"]["config_files"]]
        assert paths == sorted(paths), ref


def test_exactly_six_cells_and_three_campaigns(evidence: dict) -> None:
    assert sorted(evidence["cells"]) == sorted(CELL_REFS)
    assert sorted(c["family"] for c in evidence["campaigns"]) == [
        "canary_3w",
        "canary_cdf",
        "canary_fc",
    ]
    assert sum(len(c["cell_ids"]) for c in evidence["campaigns"]) == 6


def test_cell_ids_are_unique_and_well_formed(evidence: dict) -> None:
    cell_ids = [cid for c in evidence["campaigns"] for cid in c["cell_ids"]]
    assert len(set(cell_ids)) == 6
    for cid in cell_ids:
        assert len(cid.split("/")) == 8, cid
        assert cid.endswith("/42"), cid


def test_results_roots_are_absolute_and_not_quarantined(evidence: dict) -> None:
    for campaign in evidence["campaigns"]:
        root = campaign["results_root"]
        assert root.startswith("/"), root
        for quarantined in ("results/pre_fix", "results/post_fix", "results/hpo"):
            assert quarantined not in root, root


def test_manifest_content_hashes_are_distinct_sha256(evidence: dict) -> None:
    hashes = [c["content_hash"] for c in evidence["campaigns"]]
    assert len(set(hashes)) == 3
    for value in hashes:
        assert value.startswith("sha256:") and len(value) == 71, value


def test_all_eight_negative_probes_rejected(evidence: dict) -> None:
    probes = evidence["negative_probes"]
    assert len(probes) == 8
    unrejected = [name for name, row in probes.items() if not row["rejected"]]
    assert not unrejected, unrejected
    assert evidence["all_probes_reject"] is True


def test_probe_details_are_real_boundary_errors(evidence: dict) -> None:
    """A probe that 'passes' via AttributeError is a false pass, not a rejection."""
    for name, row in evidence["negative_probes"].items():
        assert "AttributeError" not in row["detail"], name
        assert "NotImplementedError" not in row["detail"], name


def test_validator_source_hashes_match_historical_candidate(evidence: dict) -> None:
    for record in evidence["validators"].values():
        content = source_bytes(
            evidence["candidate_implementation_commit"],
            record["source_logical_path"],
            expected_revision=CANDIDATE,
        )
        assert_source_hash(content, record["source_sha256"])


def test_authorities_created_and_deleted(evidence: dict) -> None:
    assert evidence["authorities_created"] is True
    assert evidence["authorities_deleted"] is True
    for campaign in evidence["campaigns"]:
        assert campaign["authority_created"] is True
        assert campaign["authority_deleted"] is True


def test_policy_flags_remain_false(evidence: dict) -> None:
    for flag in ("m4_launch_authorized", "promotion_allowed", "effective", "m4_authorized"):
        assert evidence[flag] is False, flag
