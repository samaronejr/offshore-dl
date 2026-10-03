"""Additive lineage contract and production publication integration."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import cast

import pytest

from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.training import hpo_result_schema as schema
from tests.stage1_hpo_federation_fixtures import _ordinary_claim


def lineage() -> JsonObject:
    return {
        "execution_kind": "segmented", "campaign_id": "fixture",
        "segments": [{"sequence": 0, "segment_id": "first", "scheduler_job_id": "local",
                      "disposition": "COMPLETE", "checkpoint_before": None,
                      "checkpoint_after": 0, "start_utc": "2026-09-09T00:00:00+00:00",
                      "end_utc": None, "elapsed_seconds": None}],
        "checkpoints": [{"sequence": 0, "kind": "PREDICTED", "manifest_sha256": "a" * 64}],
        "final_checkpoint_sequence": 0, "terminal_trial_count": 30,
    }


def test_old_effective_execution_remains_optional() -> None:
    payload = _ordinary_claim("lstm")
    payload["effective_execution"] = {"model_shape_metadata": {"n_vars": 81}}
    assert isinstance(schema.assess_hpo_model_result(payload, dataset="3w"), schema.ClaimGradeHpoResult)


def test_shape_metadata_and_segmentation_coexist() -> None:
    payload = _ordinary_claim("lstm")
    payload["effective_execution"] = {"model_shape_metadata": {"n_vars": 81}, "segmentation": lineage()}
    assert isinstance(schema.assess_hpo_model_result(payload, dataset="3w"), schema.ClaimGradeHpoResult)


@pytest.mark.parametrize("mutation,code", [
    ("unknown", "segmentation_fields"), ("sequence", "segmentation_sequence"),
    ("paused", "segmentation_final_disposition"), ("29", "segmentation_terminal_trials"),
    ("null", "segmentation_type"), ("nested_unknown", "segmentation_fields"),
])
def test_strictness_only_inside_lineage(mutation: str, code: str) -> None:
    block = lineage()
    if mutation == "unknown":
        block["extra"] = True
    elif mutation == "29":
        block["terminal_trial_count"] = 29
    elif mutation == "null":
        block = None  # type boundary is deliberately invalid JSON null
    else:
        segments = cast(list[JsonObject], block["segments"])
        if mutation == "sequence":
            segments[0]["sequence"] = 1
        elif mutation == "paused":
            segments[0]["disposition"] = "PAUSED"
        else:
            segments[0]["extra"] = True
    payload = _ordinary_claim("lstm")
    payload["effective_execution"] = {"segmentation": block}
    result = schema.assess_hpo_model_result(payload, dataset="3w")
    assert isinstance(result, schema.IncompleteHpoResult)
    assert result.issues[0].code == code


def test_execution_snapshot_digest_excludes_operational_lineage() -> None:
    from offshore_dl.evaluation.three_w_effective_execution import (
        effective_execution_payload,
        parse_effective_execution,
        registered_execution_identity,
    )
    snapshot = registered_execution_identity("configs/models/lstm.yaml", Path(__file__).resolve().parents[1])
    payload = effective_execution_payload(snapshot)
    original = copy.deepcopy(payload)
    payload["segmentation"] = lineage()
    assert parse_effective_execution(payload) == parse_effective_execution(original)


@pytest.mark.parametrize("mismatch", [False, True])
def test_campaign_receipts_retain_and_bind_same_lineage(tmp_path: Path, mismatch: bool) -> None:
    from offshore_dl.campaigns.stage1_hpo_authority import (
        Stage1AuthorityError,
        load_federated_campaign,
    )
    from tests.stage1_hpo_federation_fixtures import (
        build_federated_fixture,
        rewrite_manifest,
    )
    manifest_path, manifest = build_federated_fixture(tmp_path)
    rows = cast(list[JsonObject], manifest["artifacts"])
    row = next(row for row in rows if row["model"] == "lstm")
    artifact_ref = cast(JsonObject, row["artifact"])
    artifact = Path(cast(str, artifact_ref["path"]))
    payload = json.loads(artifact.read_text())
    block = lineage()
    block["campaign_id"] = manifest["campaign_id"]
    payload["effective_execution"] = {"segmentation": block}
    artifact.write_text(json.dumps(payload))
    artifact_ref["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    for reference in cast(dict[str, JsonObject], row["receipts"]).values():
        path = Path(cast(str, reference["path"]))
        receipt = json.loads(path.read_text())
        receipt["artifact"] = artifact_ref
        receipt["segmentation"] = copy.deepcopy(block)
        if mismatch:
            receipt["segmentation"]["segments"][0]["scheduler_job_id"] = "another-job"
        path.write_text(json.dumps(receipt))
        reference["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    rewrite_manifest(manifest_path, manifest)
    if mismatch:
        with pytest.raises(Stage1AuthorityError, match="receipt_segmentation_binding"):
            load_federated_campaign(manifest_path)
    else:
        campaign = load_federated_campaign(manifest_path)
        member = next(member for member in campaign.artifacts if member.model == "lstm")
        assert all(receipt.segmentation == block for receipt in member.receipts)


@pytest.mark.parametrize("sequences,valid", [([0, 2, 5], True), ([0, 2, 2], False), ([0, 2, 1], False)])
def test_checkpoint_gaps_not_duplicates_or_decreases(sequences: list[int], valid: bool) -> None:
    block = lineage()
    block["checkpoints"] = [
        {"sequence": seq, "kind": "PREDICTED" if index == 2 else "FOLD_DONE", "manifest_sha256": "a" * 64}
        for index, seq in enumerate(sequences)
    ]
    block["final_checkpoint_sequence"] = sequences[-1]
    cast(list[JsonObject], block["segments"])[0]["checkpoint_after"] = sequences[-1]
    payload = _ordinary_claim("lstm")
    payload["effective_execution"] = {"segmentation": block}
    result = schema.assess_hpo_model_result(payload, dataset="3w")
    if valid:
        assert isinstance(result, schema.ClaimGradeHpoResult)
    else:
        assert isinstance(result, schema.IncompleteHpoResult)
        assert result.issues[0].code == "segmentation_checkpoint_sequence"


def test_end_to_end_lineage_and_seven_rejections(tmp_path: Path) -> None:
    from tests.stage1_segment_provenance_qa import exercise
    report = exercise(tmp_path / "campaign")
    assert report["passed"] is True
    assert not (tmp_path / "campaign").exists()
