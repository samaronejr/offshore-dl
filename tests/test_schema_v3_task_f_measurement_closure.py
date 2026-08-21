"""Consistency between the Task F evidence, the closure receipt and the policy."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from offshore_dl.campaigns.receipt_v3 import environment_contract_sha256

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports" / "rrv1"
T = "20260820T235023Z"
CLOSURE = R / f"schema-v3-task-f-measurement-closure-{T}.json"
RECEIPT = R / f"schema-v3-task-f-receipt-{T}.json"
START = R / f"schema-v3-task-f-start-{T}.json"
FINISH = R / f"schema-v3-task-f-finish-{T}.json"
PROPOSAL = R / "gcp-authoritative-execution-contract-proposal.json"

ENV_HASH = "sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07"
EXEC_HASH = "sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520"
RUNTIME_SHA = "sha256:2cbfdcbc53a0a1eb56a1327cc42c4cfbdb48beaa03b9a26547df9e4556d3b673"
START_SHA = "sha256:efedbed94630d1386f824a8ec56b073b0a0db99c6fcac7f0b6416a1b02cb4019"
FINISH_SHA = "sha256:fd71673207aad3a293350ddd90dce37ee83f84a38e07a644b75c306affcf19e8"
RECEIPT_SHA = "sha256:91175468078985245039ed0272f5bfdfd8fbffd488fa8bed32f4435ca79cb2e0"


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _closure() -> dict:
    return json.loads(CLOSURE.read_text(encoding="utf-8"))


def _proposal() -> dict:
    return json.loads(PROPOSAL.read_text(encoding="utf-8"))


def test_closure_receipt_is_strict_canonical_json() -> None:
    payload = _closure()
    assert json.loads(json.dumps(payload, indent=2, sort_keys=True) + "\n") == payload
    assert payload["gate"] == "schema-v3-task-f-measurement-closure"
    assert payload["status"] == "GCP_SCHEMA_V3_MEASUREMENT_COMPLETE"


def test_task_f_status_is_pass() -> None:
    assert _closure()["task_f_status"] == "GCP_SCHEMA_V3_TASK_F_PASS"
    assert json.loads(RECEIPT.read_text(encoding="utf-8"))["status"] == (
        "GCP_SCHEMA_V3_TASK_F_PASS"
    )


def test_environment_contracts_are_identical_everywhere() -> None:
    closure = _closure()["environment_contract"]
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))["environment_contract"]
    assert closure == receipt


def test_execution_contracts_are_identical_everywhere() -> None:
    closure = _closure()["complete_execution_contract"]
    receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))["execution_contract"]
    assert closure == receipt
    assert _proposal()["proposed_execution_contract"] == closure


def test_both_hashes_recompute_through_canonical_json() -> None:
    closure = _closure()
    assert environment_contract_sha256(closure["environment_contract"]) == ENV_HASH
    recomputed = "sha256:" + hashlib.sha256(
        _canonical(closure["complete_execution_contract"]).encode("utf-8")
    ).hexdigest()
    assert recomputed == EXEC_HASH
    assert closure["environment_contract_sha256"] == ENV_HASH
    assert closure["complete_execution_contract_sha256"] == EXEC_HASH
    assert _proposal()["proposed_execution_contract_sha256"] == EXEC_HASH


def test_runtime_binary_fields_are_measured_and_exact() -> None:
    contract = _closure()["complete_execution_contract"]
    assert contract["container_runtime_binary_path"] == "/usr/bin/apptainer"
    assert contract["container_runtime_binary_sha256"] == RUNTIME_SHA
    assert contract["container_runtime_version"] == "1.5.3"


@pytest.mark.parametrize("source", ["closure", "proposal"])
def test_measurement_gate_is_closed(source: str) -> None:
    payload = _closure() if source == "closure" else _proposal()
    assert payload["all_execution_contract_fields_measured"] is True
    assert payload["activation_blocked_by_unmeasured_fields"] is False
    assert payload["unmeasured_execution_contract_fields"] == []


@pytest.mark.parametrize("source", ["closure", "proposal"])
def test_governance_gates_remain_closed(source: str) -> None:
    payload = _closure() if source == "closure" else _proposal()
    assert payload["effective"] is False
    assert payload["m4_authorized"] is False
    assert payload["promotion_allowed"] is False


def test_lifecycle_limitation_is_disclosed() -> None:
    closure = _closure()
    assert closure["final_execution_state"] == "running"
    assert closure["completed_unvalidated_transition_exercised"] is False
    assert _proposal()["task_f_evidence"][
        "completed_unvalidated_transition_exercised"] is False


def test_original_task_f_receipts_remain_byte_identical() -> None:
    for path, expected in ((START, START_SHA), (FINISH, FINISH_SHA),
                           (RECEIPT, RECEIPT_SHA)):
        actual = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, path.name


def test_no_scientific_execution_is_claimed() -> None:
    closure = _closure()
    for field in ("dataset_read", "model_executed", "checkpoint_written",
                  "benchmark_performed", "scientific_training_performed",
                  "m4_executed"):
        assert closure[field] is False, field
    assert closure["campaign_status"] == "M4_HOLD"
    assert closure["current_contractual_status"] == "SIF_SLURM_HOLD"


# --------------- proposal / documentation consistency (no stale state)


def test_every_measurement_matrix_row_is_measured() -> None:
    matrix = _proposal()["execution_identity_measurement_matrix"]
    assert len(matrix) == 21
    unmeasured = [r["field"] for r in matrix if r.get("measured") is not True]
    assert unmeasured == [], unmeasured


def test_no_matrix_row_still_blocks_activation() -> None:
    """`x not in row` tests KEYS, so a stale *value* must be checked explicitly."""
    for row in _proposal()["execution_identity_measurement_matrix"]:
        assert "blocks_activation" not in row, row["field"]
        assert "status" not in row, row["field"]
        assert row.get("status") != "unavailable_pending_measurement", row["field"]
        assert "unavailable_pending_measurement" not in json.dumps(row), row["field"]


def test_proposal_current_state_has_no_pending_measurement_marker() -> None:
    payload = _proposal()
    payload.pop("historical_pre_task_f_limitations", None)
    assert "unavailable_pending_measurement" not in json.dumps(payload, sort_keys=True)


@pytest.mark.parametrize("doc", [
    "reports/rrv1/gcp-authoritative-execution-contract-proposal.md",
    "docs/environment.md",
])
def test_documentation_has_no_pre_task_f_statements(doc: str) -> None:
    text = (ROOT / doc).read_text(encoding="utf-8")
    current = "\n".join(
        line for line in text.splitlines()
        if not line.lstrip().startswith("<!-- superseded")
    )
    for stale in (
        "Implementation is required and is not done here",
        "Until the v3 emitter is built",
        "both null",
        "unavailable, blocks activation",
        "activation_blocked_by_unmeasured_fields=true",
    ):
        assert stale not in current, f"{doc}: stale {stale!r}"


def test_current_limitations_describe_the_post_task_f_reality() -> None:
    joined = " ".join(_proposal()["limitations"]).lower()
    assert "completed_unvalidated" in joined
    assert "full campaign lifecycle is not proven" in joined
    assert "dataset capacity" in joined
    for stale in ("until the v3 emitter exists", "are specified but not implemented"):
        assert stale not in joined, stale


def test_referenced_environment_contract_hash_is_current() -> None:
    proposal = _proposal()
    assert proposal["referenced_environment_contract_sha256"] == ENV_HASH
    assert environment_contract_sha256(
        proposal["referenced_environment_contract"]) == ENV_HASH


def test_superseded_pip_freeze_is_not_the_active_identity() -> None:
    proposal = _proposal()
    assert proposal["referenced_environment_contract"]["pip_freeze_sha256"] == (
        "sha256:f0613068a56e7d6a408d2ce7c67ba39cf3926e177c428a0c61443537e621c9d5"
    )
    assert proposal["proposed_execution_contract"][
        "environment_contract_sha256"] == ENV_HASH


@pytest.mark.parametrize("doc", [
    "reports/rrv1/gcp-authoritative-execution-contract-proposal.md",
    "docs/environment.md",
])
def test_documentation_states_the_post_task_f_reality(doc: str) -> None:
    text = (ROOT / doc).read_text(encoding="utf-8")
    for required in (
        "draft PR #29",
        "a2f2a3cc5af1b45720518ea1e8b4e1af6b8f5a2c",
        "All 21 execution-contract fields are measured",
        "da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520",
        "measurement gate is closed",
        "M4_HOLD",
        "completed_unvalidated",
    ):
        assert required in text, f"{doc}: missing {required!r}"


@pytest.mark.parametrize("doc", [
    "reports/rrv1/gcp-authoritative-execution-contract-proposal.md",
    "docs/environment.md",
])
def test_documentation_contains_no_contradictory_claim(doc: str) -> None:
    text = (ROOT / doc).read_text(encoding="utf-8")
    lowered = text.lower()
    for stale in (
        "runtime binary fields are still null",
        "no implementation exists",
        "gcp has not been measured",
        "measurement is still the activation blocker",
        "m4 ready",
        "m4-ready",
    ):
        assert stale not in lowered, f"{doc}: stale claim {stale!r}"
    assert "effective=false" in lowered or "`effective` remains **false**" in text
