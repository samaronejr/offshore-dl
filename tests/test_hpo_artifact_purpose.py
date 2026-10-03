from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.validate_hpo_3w_results as validator
from offshore_dl.evaluation import three_w_hpo_publication as publication
from offshore_dl.evaluation.artifact_purpose_guard import (
    ArtifactProvenance,
    ArtifactPurposeError,
    reject_non_claim_artifact,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_json_value,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    CLASS_LABELS,
    PredictionArtifactReceipt,
    ThreeWEnsembleProtocol,
)
from offshore_dl.training import hpo_artifact_writer as writer
from offshore_dl.training.hpo_result_schema import ResultContractError
from tests.fkmad_canonical_fixtures import canonical_hpo_result

BENCHMARK_PURPOSE = "benchmark_evaluation"
SMOKE_PURPOSE = "functional_smoke_test_only"


def _claim_input(*, modern: bool = False) -> JsonObject:
    payload = canonical_hpo_result(
        "f1_macro",
        trial_values=(0.71, 0.73),
        final_cv_values=(0.72, 0.74),
        best_params={"learning_rate": 0.001},
        test_metrics={"f1_macro": 0.74, "accuracy": 0.81},
        n_train=80,
        n_test=20,
    )
    if modern:
        payload["retrain_history"] = {}
    return payload


def _claim_path(tmp_path: Path) -> Path:
    return tmp_path / "results" / "hpo" / "3w" / "campaign" / "fkmad.json"


def test_claim_grade_payload_adds_benchmark_evaluation_purpose() -> None:
    original = _claim_input()

    emitted = writer.claim_grade_payload(original, "3w")

    assert emitted == {**original, "artifact_purpose": BENCHMARK_PURPOSE}


def test_smoke_purpose_conflict_is_rejected_before_assessment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _claim_input()
    payload["artifact_purpose"] = SMOKE_PURPOSE

    def assessment_forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("conflict reached claim assessment")

    monkeypatch.setattr(writer, "assess_hpo_model_result", assessment_forbidden)

    with pytest.raises(ResultContractError) as raised:
        _ = writer.claim_grade_payload(payload, "3w")

    assert raised.value.code == "conflicting_reserved_metadata"
    assert raised.value.field == "artifact_purpose"


def test_arbitrary_purpose_conflict_is_rejected_by_reserved_envelope() -> None:
    payload = _claim_input()
    payload["artifact_purpose"] = "ad_hoc_diagnostic"

    with pytest.raises(ResultContractError) as raised:
        _ = writer.claim_grade_payload(payload, "3w")

    assert raised.value.code == "conflicting_reserved_metadata"
    assert raised.value.field == "artifact_purpose"


def test_emitted_modern_payload_passes_guard_without_legacy_fallback() -> None:
    emitted = writer.claim_grade_payload(_claim_input(modern=True), "3w")

    reject_non_claim_artifact(
        emitted,
        "hpo_summary",
        {"source_path": "outside/modern.json", "campaign_id": None},
        legacy_pre_smoke=False,
    )


def test_absent_purpose_legacy_requires_opt_in_and_approved_path() -> None:
    payload = _claim_input()
    approved: ArtifactProvenance = {
        "source_path": "results/hpo/3w/legacy/model.json",
        "campaign_id": None,
    }

    reject_non_claim_artifact(
        payload,
        "hpo_summary",
        approved,
        legacy_pre_smoke=True,
    )
    with pytest.raises(ArtifactPurposeError):
        reject_non_claim_artifact(payload, "hpo_summary", approved)
    with pytest.raises(ArtifactPurposeError):
        reject_non_claim_artifact(
            payload,
            "hpo_summary",
            {"source_path": "scratch/model.json", "campaign_id": None},
            legacy_pre_smoke=True,
        )


def test_modern_absent_purpose_artifact_remains_rejected() -> None:
    with pytest.raises(ArtifactPurposeError, match="closed legacy schema"):
        reject_non_claim_artifact(
            _claim_input(modern=True),
            "hpo_summary",
            {"source_path": "results/hpo/3w/current/model.json", "campaign_id": None},
            legacy_pre_smoke=True,
        )


def test_functional_smoke_artifact_remains_rejected() -> None:
    payload = _claim_input()
    payload["artifact_purpose"] = SMOKE_PURPOSE

    with pytest.raises(ArtifactPurposeError, match="not claim eligible"):
        reject_non_claim_artifact(
            payload,
            "hpo_summary",
            {"source_path": "results/hpo/3w/current/model.json", "campaign_id": None},
        )


def test_validator_accepts_newly_emitted_benchmark_result(tmp_path: Path) -> None:
    source = _claim_path(tmp_path)
    source.parent.mkdir(parents=True)
    emitted = writer.claim_grade_payload(_claim_input(modern=True), "3w")
    _ = source.write_text(json.dumps(emitted, allow_nan=False), encoding="utf-8")

    summary, all_valid = validator.build_summary(
        output_dir=tmp_path / "results" / "hpo",
        campaign_id="campaign",
        models=["fkmad"],
        allow_incomplete=False,
    )

    assert all_valid is True
    assert summary["fkmad"]["status"] == "ok"


def test_prediction_receipt_accepts_same_emitted_benchmark_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _claim_path(tmp_path)
    source.parent.mkdir(parents=True)
    emitted = writer.claim_grade_payload(_claim_input(modern=True), "3w")
    _ = source.write_text(json.dumps(emitted, allow_nan=False), encoding="utf-8")
    protocol = ThreeWEnsembleProtocol(
        1,
        1,
        1,
        "actual",
        True,
        42,
        0.2,
        "stratified_group",
        5,
        "stratified_group",
        CLASS_LABELS,
        "full_training_pool",
        "f1_macro",
        "summary.json",
        "witness.json",
        (),
    )
    expected = PredictionArtifactReceipt(
        "sidecar.json",
        "three_w_prediction",
        1,
        "1" * 64,
        "witness.json",
        "2" * 64,
        "source.json",
        "3" * 64,
    )
    monkeypatch.setattr(publication, "build_selection_receipt", lambda _artifact: None)
    monkeypatch.setattr(publication, "resolve_relative", lambda *_args: tmp_path / "unused")
    monkeypatch.setattr(publication, "load_benchmark_witness", lambda _path: (None, "2" * 64))
    monkeypatch.setattr(publication, "_member_path", lambda *_args: "sidecar.json")
    monkeypatch.setattr(publication, "load_prediction_artifact", lambda _path: (None, "1" * 64))
    monkeypatch.setattr(publication, "validate_prediction_evidence_binding", lambda *_args: None)
    monkeypatch.setattr(publication, "prediction_artifact_receipt", lambda *_args: expected)

    observed = publication.recompute_prediction_receipt(
        tmp_path,
        protocol,
        "fkmad",
        source,
    )

    assert observed == expected


def test_writer_correction_does_not_rewrite_historical_artifact_bytes(
    tmp_path: Path,
) -> None:
    source = _claim_path(tmp_path)
    source.parent.mkdir(parents=True)
    original = json.dumps(_claim_input(), separators=(",", ":"), sort_keys=True).encode() + b"\n"
    _ = source.write_bytes(original)
    loaded = parse_json_value(source.read_text(encoding="utf-8"))
    assert is_json_object(loaded)

    corrected = writer.claim_grade_payload(loaded, "3w")

    assert corrected == {**loaded, "artifact_purpose": BENCHMARK_PURPOSE}
    assert source.read_bytes() == original
