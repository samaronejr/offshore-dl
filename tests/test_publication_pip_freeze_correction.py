"""Consistency of the publication pip-freeze evidence correction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from offshore_dl.campaigns.receipt_v3 import environment_contract_sha256

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "reports/rrv1/publication-pip-freeze-correction-32075597637.json"
PROPOSAL = ROOT / "reports/rrv1/gcp-authoritative-execution-contract-proposal.json"
VALIDATOR = ROOT / "reports/rrv1/gcp-sif-gpu-receipt-20260818T191513Z.json"

D58 = "sha256:d58ddbae11bfb2467e71e66ad38f64776b3d448ae98fc03a8efdcb2bce71668d"
F061 = "sha256:f0613068a56e7d6a408d2ce7c67ba39cf3926e177c428a0c61443537e621c9d5"
ENV_HASH = "sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07"
PROP_HASH = "sha256:ed267e1b12ddb7aa6c663f0c2fcffe849312bb32746484a1c7ffe360d591ce98"


def _receipt() -> dict:
    return json.loads(RECEIPT.read_text(encoding="utf-8"))


def _proposal() -> dict:
    return json.loads(PROPOSAL.read_text(encoding="utf-8"))


def test_receipt_is_strict_json_and_canonical() -> None:
    raw = RECEIPT.read_text(encoding="utf-8")
    payload = json.loads(raw)
    assert json.loads(json.dumps(payload, indent=2, sort_keys=True) + "\n") == payload
    assert payload["gate"] == "publication-pip-freeze-evidence-correction"


def test_original_and_corrected_hashes_are_distinct() -> None:
    r = _receipt()
    assert r["original_recorded_pip_freeze_sha256"] == D58
    assert r["corrected_pip_freeze_sha256"] == F061
    assert r["original_recorded_pip_freeze_sha256"] != r["corrected_pip_freeze_sha256"]


def test_oci_and_sif_raw_hashes_are_identical() -> None:
    r = _receipt()
    assert r["oci_raw_freeze_sha256"] == r["sif_raw_freeze_sha256"]
    assert r["raw_outputs_byte_identical"] is True


def test_oci_and_sif_normalized_hashes_are_identical() -> None:
    r = _receipt()
    assert r["normalized_outputs_identical"] is True
    assert r["corrected_pip_freeze_sha256"] == F061


def test_entry_counts_are_both_161() -> None:
    r = _receipt()
    assert r["oci_entry_count"] == 161
    assert r["sif_entry_count"] == 161


def test_no_package_difference_is_recorded() -> None:
    r = _receipt()
    assert r["oci_only_lines"] == []
    assert r["sif_only_lines"] == []
    assert r["semantic_package_differences"] == []
    assert r["oci_to_sif_drift"] is False


def test_classification_is_publication_hash_unreproducible() -> None:
    assert _receipt()["classification"] == "PUBLICATION_HASH_UNREPRODUCIBLE"


def test_original_failure_mechanism_remains_unknown() -> None:
    r = _receipt()
    assert r["original_artifact_contains_freeze_listing"] is False
    assert r["exact_original_hash_failure_mechanism_known"] is False


def test_proposal_environment_contract_uses_the_corrected_identity() -> None:
    text = PROPOSAL.read_text(encoding="utf-8")
    payload = _proposal()
    assert F061 in text
    provenance = payload["pip_freeze_evidence_correction"]
    assert provenance["superseded_pip_freeze_sha256"] == D58
    assert provenance["corrected_pip_freeze_sha256"] == F061
    assert text.count(D58) == 1, "d58 may only survive as explicit provenance"


def test_corrected_environment_contract_hash_recomputes() -> None:
    contract = _receipt()["corrected_environment_contract"]
    assert environment_contract_sha256(contract) == ENV_HASH
    assert _receipt()["corrected_environment_contract_sha256"] == ENV_HASH


def test_corrected_proposal_execution_contract_hash_recomputes() -> None:
    assert _receipt()["corrected_proposal_execution_contract_sha256"] == PROP_HASH
    assert _proposal()["execution_contract_sha256_corrected"] == PROP_HASH


@pytest.mark.parametrize("source", ["receipt", "proposal"])
def test_governance_gates_remain_closed(source: str) -> None:
    """effective/m4/promotion stay false in both artifacts, before and after Task F."""
    payload = _receipt() if source == "receipt" else _proposal()
    assert payload["effective"] is False
    assert payload["m4_authorized"] is False
    assert payload["promotion_allowed"] is False


def test_correction_receipt_records_the_pre_task_f_state() -> None:
    """This receipt is an immutable snapshot from before Task F measured the host."""
    payload = _receipt()
    assert payload["activation_blocked_by_unmeasured_fields"] is True
    assert payload["all_execution_contract_fields_measured"] is False
    assert payload["container_runtime_binary_path"] is None
    assert payload["container_runtime_binary_sha256"] is None


def test_proposal_records_the_post_task_f_measured_state() -> None:
    """The proposal was reconciled after Task F measured the runtime binary."""
    payload = _proposal()
    assert payload["activation_blocked_by_unmeasured_fields"] is False
    assert payload["all_execution_contract_fields_measured"] is True
    assert payload["unmeasured_execution_contract_fields"] == []
    contract = payload["proposed_execution_contract"]
    assert contract["container_runtime_binary_path"] == "/usr/bin/apptainer"
    assert contract["container_runtime_binary_sha256"] == (
        "sha256:2cbfdcbc53a0a1eb56a1327cc42c4cfbdb48beaa03b9a26547df9e4556d3b673"
    )
    assert payload["proposed_execution_contract_sha256"] == (
        "sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520"
    )


def test_historical_superseded_hash_is_preserved() -> None:
    """ed267e1b is the proposal hash from when the runtime fields were null."""
    assert _proposal()["execution_contract_sha256_corrected"] == PROP_HASH


def test_runtime_binary_fields_remain_unmeasured_in_the_proposal() -> None:
    r = _receipt()
    assert r["container_runtime_binary_path"] is None
    assert r["container_runtime_binary_sha256"] is None
    assert r["all_execution_contract_fields_measured"] is False


def test_no_mutation_was_performed() -> None:
    r = _receipt()
    for field in ("registry_mutation_performed", "sif_mutation_performed",
                  "publisher_rerun_performed", "task_f_public_start_performed",
                  "task_f_public_finish_performed"):
        assert r[field] is False, field
    assert r["original_artifact_immutable"] is True


def test_original_validator_evidence_is_unmodified() -> None:
    """The reviewed GPU validator must still carry its original identity."""
    payload = json.loads(VALIDATOR.read_text(encoding="utf-8"))
    assert payload["verdict"] == "GCP_SIF_GPU_PASS"
    assert payload["errors"] == []
    assert payload["promotion_allowed"] is False
