from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import scripts.run_optuna_hpo as producer
import scripts.validate_hpo_3w_results as validator
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
)
from offshore_dl.training import hpo_result_schema as contract
from offshore_dl.training.hpo_artifact_writer import claim_grade_payload
from tests.fkmad_canonical_fixtures import (
    canonical_cv,
    canonical_hpo_result,
    merged_summary_row,
)

def _primary_metric_provenance(
    metric: str = "f1_macro",
    *,
    observed_fold_count: int = 2,
) -> JsonObject:
    return {
        "cv_metric_provenance_schema_version": 1,
        "primary_metric_values": [metric],
        "primary_metric_consistent": True,
        "primary_metric_present_count": observed_fold_count,
        "observed_fold_count": observed_fold_count,
        "consistent_across_folds": True,
    }


def valid_v2_artifact() -> JsonObject:
    return canonical_hpo_result(
        "f1_macro",
        trial_values=(0.71, 0.73),
        final_cv_values=(0.72, 0.74),
        best_params={"learning_rate": 0.001},
        test_metrics={"f1_macro": 0.74, "accuracy": 0.81},
        n_train=80,
        n_test=20,
    )


def test_valid_v2_artifact_passes_producer_and_real_validator(
    tmp_path: Path,
) -> None:
    # Given: a strict-JSON, producer-shaped v2 artifact with full fold coverage.
    output_dir = tmp_path / "hpo"
    result = validator.result_path(output_dir, "campaign", "fkmad")
    result.parent.mkdir(parents=True)
    _ = result.write_text(json.dumps(valid_v2_artifact(), allow_nan=False))

    # When: both the producer gate and real 3W validator inspect the artifact.
    loaded = parse_json_value(result.read_text())
    assert is_json_object(loaded)
    producer_complete = producer.is_complete_hpo_result(loaded, dataset="3w")
    summary, all_valid = validator.build_summary(
        output_dir=output_dir,
        campaign_id="campaign",
        models=["fkmad"],
        allow_incomplete=False,
    )

    # Then: both surfaces accept the same complete v2 result.
    assert producer_complete is True
    assert all_valid is True
    assert summary["fkmad"]["status"] == "ok"


def test_existing_artifact_inspection_preserves_historical_bytes(
    tmp_path: Path,
) -> None:
    # Given: a byte-sensitive legacy result at the producer skip boundary.
    artifact = tmp_path / "legacy.json"
    original = b"".join(
        (
            b'{"hpo":{"best_params":{"lr":0.1},"best_value":0.7,"n_trials":1},',
            b'"test_metrics":{"f1_macro":0.7},"cv_aggregate":',
            json.dumps(canonical_cv({"f1_macro": [0.7, 0.7]})).encode(),
            b',"split_metadata":{"n_train":8,"n_test":2,"n_cv_folds":2}}\n',
        )
    )
    _ = artifact.write_bytes(original)

    # When: the existing-artifact gate performs its read-only inspection.
    _ = producer.should_skip_existing(artifact, "3w", skip_existing=True)

    # Then: the historical artifact remains byte-for-byte unchanged.
    assert artifact.read_bytes() == original


def test_claim_grade_assessment_returns_typed_complete_state() -> None:
    # Given: a full v2 artifact with one fully covered COMPLETE trial.
    payload = valid_v2_artifact()

    # When: the shared completeness boundary assesses the artifact.
    assessment = contract.assess_hpo_model_result(payload, dataset="3w")

    # Then: consumers receive a typed claim-grade result.
    assert isinstance(assessment, contract.ClaimGradeHpoResult)
    assert assessment.complete_trial_count == 1
    assert assessment.primary_metric == "f1_macro"


def test_claim_grade_assessment_returns_typed_error_state() -> None:
    # Given: an untrusted non-object JSON root.
    payload: JsonValue = []

    # When: the shared completeness boundary assesses the malformed root.
    assessment = contract.assess_hpo_model_result(payload, dataset="3w")

    # Then: consumers receive structured diagnostic issues, never a claim.
    assert isinstance(assessment, contract.IncompleteHpoResult)
    assert assessment.issues[0].code == "invalid_json_root"


def test_claim_grade_writer_stamps_only_missing_reserved_metadata() -> None:
    payload = valid_v2_artifact()
    for field in (
        "artifact_kind",
        "hpo_schema_version",
        "trial_metric_schema_version",
        "validation_status",
        "claim_grade",
    ):
        _ = payload.pop(field)

    claim = claim_grade_payload(payload, "3w")

    assert claim["artifact_kind"] == "hpo_model_result"
    assert claim["hpo_schema_version"] == contract.HPO_SCHEMA_VERSION
    assert claim["trial_metric_schema_version"] == contract.TRIAL_METRIC_SCHEMA_VERSION
    assert claim["validation_status"] == "complete"
    assert claim["claim_grade"] is True


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("artifact_kind", "fixed_parameter_result"),
        ("hpo_schema_version", 999),
        ("trial_metric_schema_version", 999),
        ("validation_status", "invalid"),
        ("claim_grade", False),
    ],
    ids=["kind", "hpo_version", "trial_version", "status", "claim_grade"],
)
def test_claim_grade_writer_rejects_explicit_conflicting_reserved_metadata(
    field: str,
    value: JsonValue,
) -> None:
    payload = valid_v2_artifact()
    payload[field] = value

    with pytest.raises(contract.ResultContractError) as raised:
        _ = claim_grade_payload(payload, "3w")

    assert raised.value.code == "conflicting_reserved_metadata"
    assert raised.value.field == field


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("planned_fold_count", True),
        ("planned_fold_count", {"count": 2}),
        ("planned_fold_count", None),
        ("observed_fold_count", "2"),
        ("observed_fold_count", 1),
        ("cv_aggregate", {}),
        ("cv_metric_names", []),
        (
            "cv_metric_provenance",
            {
                "cv_metric_provenance_schema_version": 1, "status": "invalid",
                "reason_code": "mixed_provenance", "reason_field": "f1_macro",
                "reason_detail": "fold semantics differ", "planned_fold_count": 2,
                "observed_fold_count": 2, "aggregate_stage": "invalid_provenance",
                "consistent_across_folds": False,
            },
        ),
        ("f1_macro_valid_count", 1),
        ("f1_macro_missing_count", 1),
        ("f1_macro_invalid_count", 1),
        ("f1_macro_coverage", 0.5),
        ("f1_macro_mean", float("nan")),
    ],
    ids=[
        "boolean_planned",
        "nested_planned",
        "missing_planned",
        "string_observed",
        "partial_observed",
        "empty_aggregate",
        "missing_primary_name",
        "mixed_provenance",
        "partial_valid",
        "missing_primary",
        "invalid_primary",
        "partial_coverage",
        "nonfinite_mean",
    ],
)
def test_complete_trial_contract_rejects_malformed_or_partial_coverage(
    field: str,
    value: JsonValue,
) -> None:
    # Given: one producer-shaped COMPLETE trial with a malformed proof field.
    payload = copy.deepcopy(valid_v2_artifact())
    hpo = payload["hpo"]
    assert isinstance(hpo, dict)
    trials = hpo["trials"]
    assert isinstance(trials, list)
    trial = trials[0]
    assert isinstance(trial, dict)
    if field.startswith("f1_macro_"):
        aggregate = trial["cv_aggregate"]
        assert isinstance(aggregate, dict)
        aggregate[field] = value
    else:
        trial[field] = value

    # When: the canonical producer completeness surface inspects the artifact.
    complete = producer.is_complete_hpo_result(payload, dataset="3w")

    # Then: malformed or partial COMPLETE evidence is never claim-grade.
    assert complete is False


@pytest.mark.parametrize(
    "provenance_case",
    ["missing", "empty", "empty_primary", "mismatched_primary", "inconsistent"],
)
def test_complete_classification_trial_requires_consistent_primary_provenance(
    provenance_case: str,
) -> None:
    payload = copy.deepcopy(valid_v2_artifact())
    hpo = payload["hpo"]
    assert isinstance(hpo, dict)
    trials = hpo["trials"]
    assert isinstance(trials, list)
    trial = trials[0]
    assert isinstance(trial, dict)
    if provenance_case == "missing":
        _ = trial.pop("cv_metric_provenance", None)
    elif provenance_case == "empty":
        trial["cv_metric_provenance"] = {}
    else:
        provenance = _primary_metric_provenance()
        if provenance_case == "empty_primary":
            provenance["primary_metric_values"] = []
        elif provenance_case == "mismatched_primary":
            provenance["primary_metric_values"] = ["accuracy"]
        else:
            provenance["primary_metric_consistent"] = False
            provenance["consistent_across_folds"] = False
        trial["cv_metric_provenance"] = provenance

    assessment = contract.assess_hpo_model_result(payload, dataset="3w")

    assert isinstance(assessment, contract.IncompleteHpoResult)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("artifact_kind", "fixed_parameter_result"),
        ("hpo_schema_version", 1),
        ("trial_metric_schema_version", 2),
        ("validation_status", "incomplete"),
        ("claim_grade", False),
    ],
    ids=["wrong_kind", "legacy_hpo", "future_trial", "incomplete", "diagnostic"],
)
def test_versioned_claim_contract_rejects_wrong_envelope(
    field: str,
    value: JsonValue,
) -> None:
    # Given: a producer-shaped payload with one noncanonical envelope field.
    payload = valid_v2_artifact()
    payload[field] = value

    # When: the producer completeness surface inspects the payload.
    complete = producer.is_complete_hpo_result(payload, dataset="3w")

    # Then: envelope drift cannot remain claim-grade.
    assert complete is False


def test_incomplete_merge_row_keeps_trial_evidence_compact(tmp_path: Path) -> None:
    # Given: a v2-shaped source explicitly marked incomplete and non-claim-grade.
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    artifact.parent.mkdir(parents=True)
    payload = valid_v2_artifact()
    payload["validation_status"] = "incomplete"
    payload["claim_grade"] = False
    _ = artifact.write_text(json.dumps(payload, allow_nan=False))

    # When: the producer builds its summary-only model row.
    row = merged_summary_row(tmp_path)

    # Then: diagnostics remain visible without copied trial rows or claim promotion.
    observed_status = (row["status"], row["validation_status"], row["claim_grade"])
    assert observed_status == ("incomplete", "incomplete", False)
    assert is_json_object(row["trial_metrics"])
    assert "hpo" not in row
    assert "trials" not in row["trial_metrics"]
