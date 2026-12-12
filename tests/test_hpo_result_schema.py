"""Strict result-envelope and metric-availability contract tests."""

from __future__ import annotations

import copy
import importlib
import json
from types import ModuleType
from typing import TypeAlias

import pytest

from offshore_dl.utils.serialization import make_serializable

Jsonish: TypeAlias = (
    str | int | float | bool | None | list["Jsonish"] | dict[str, "Jsonish"]
)


def _schema_contract() -> ModuleType:
    try:
        return importlib.import_module("offshore_dl.training.hpo_result_schema")
    except ModuleNotFoundError as error:
        pytest.fail("Todo 2 HPO result schema module is absent", pytrace=False)
        raise AssertionError from error


def _cv_aggregate() -> dict[str, Jsonish]:
    return {
        "cv_aggregate_schema_version": 2,
        "cv_dispersion_definition": {
            "statistic": "population_standard_deviation",
            "ddof": 0,
            "unit": "fold_scores",
            "interpretation": "fold-score population dispersion; not standard error or confidence interval",
        },
        "f1_macro_mean": 0.75,
        "f1_macro_std": 0.05,
        "f1_macro_valid_count": 2,
        "f1_macro_invalid_count": 0,
        "f1_macro_missing_count": 0,
        "f1_macro_expected_count": 2,
        "f1_macro_coverage": 1.0,
        "f1_macro_std_valid": True,
        "f1_macro_unavailable_reason": None,
    }


def _valid_hpo_payload() -> dict[str, Jsonish]:
    return {
        "artifact_kind": "hpo_model_result",
        "hpo_schema_version": 2,
        "trial_metric_schema_version": 1,
        "validation_status": "complete",
        "claim_grade": True,
        "cv_aggregate": _cv_aggregate(),
    }


def test_hpo_result_contract_round_trips_claim_grade_with_strict_json() -> None:
    contract = _schema_contract()
    payload = _valid_hpo_payload()

    parsed = contract.parse_result_artifact(
        payload,
        expected_kind=contract.ArtifactKind.HPO_MODEL_RESULT,
    )
    encoded = json.dumps(make_serializable(parsed.to_payload()), allow_nan=False)
    reparsed = contract.parse_result_artifact(
        json.loads(encoded),
        expected_kind=contract.ArtifactKind.HPO_MODEL_RESULT,
    )

    assert reparsed == parsed


def test_fixed_parameter_result_contract_requires_no_hpo_trial_schema() -> None:
    contract = _schema_contract()
    payload = {
        "artifact_kind": "fixed_parameter_result",
        "validation_status": "complete",
        "claim_grade": True,
        "cv_aggregate": _cv_aggregate(),
    }

    parsed = contract.parse_result_artifact(
        payload,
        expected_kind=contract.ArtifactKind.FIXED_PARAMETER_RESULT,
    )

    assert parsed.artifact_kind is contract.ArtifactKind.FIXED_PARAMETER_RESULT


def test_hpo_result_contract_pins_exact_kinds_statuses_and_versions() -> None:
    contract = _schema_contract()

    assert {kind.value for kind in contract.ArtifactKind} == {
        "hpo_model_result",
        "hpo_campaign_summary",
        "hpo_error",
        "fixed_parameter_result",
        "prediction_model_result",
        "ensemble_result",
    }
    assert {status.value for status in contract.ValidationStatus} == {
        "complete",
        "incomplete",
        "invalid",
        "waiting",
    }
    assert contract.CV_AGGREGATE_SCHEMA_VERSION == 2
    assert contract.HPO_SCHEMA_VERSION == 2
    assert contract.TRIAL_METRIC_SCHEMA_VERSION == 1


@pytest.mark.parametrize(
    ("payload", "expected_kind"),
    [
        (
            {
                "artifact_kind": "hpo_model_result",
                "hpo_schema_version": 2,
                "trial_metric_schema_version": 1,
                "validation_status": "waiting",
                "claim_grade": False,
            },
            "hpo_model_result",
        ),
        (
            {
                "artifact_kind": "hpo_campaign_summary",
                "hpo_schema_version": 2,
                "validation_status": "waiting",
                "claim_grade": False,
            },
            "hpo_campaign_summary",
        ),
        (
            {
                "artifact_kind": "hpo_error",
                "hpo_schema_version": 2,
                "validation_status": "invalid",
                "claim_grade": False,
            },
            "hpo_error",
        ),
        (
            {
                "artifact_kind": "fixed_parameter_result",
                "validation_status": "incomplete",
                "claim_grade": False,
            },
            "fixed_parameter_result",
        ),
    ],
    ids=["waiting_model", "waiting_campaign", "hpo_error", "incomplete_fixed"],
)
def test_nonclaim_result_contract_does_not_require_cv_or_trial_completeness(
    payload: dict[str, Jsonish],
    expected_kind: str,
) -> None:
    contract = _schema_contract()

    parsed = contract.parse_result_artifact(
        payload,
        expected_kind=contract.ArtifactKind(expected_kind),
    )

    assert parsed.cv_aggregate is None


@pytest.mark.parametrize(
    ("mutation", "expected_kind"),
    [
        ({"artifact_kind": "ensemble_result"}, "hpo_model_result"),
        ({"hpo_schema_version": 3}, "hpo_model_result"),
        ({"validation_status": "complete-ish"}, "hpo_model_result"),
        (
            {"validation_status": "incomplete", "claim_grade": True},
            "hpo_model_result",
        ),
    ],
    ids=[
        "wrong_kind",
        "future_version",
        "unknown_status",
        "inconsistent_claim_status",
    ],
)
def test_hpo_result_contract_rejects_invalid_envelope(
    mutation: dict[str, Jsonish],
    expected_kind: str,
) -> None:
    contract = _schema_contract()
    payload = _valid_hpo_payload()
    payload.update(mutation)

    with pytest.raises(contract.ResultContractError):
        contract.parse_result_artifact(
            payload,
            expected_kind=contract.ArtifactKind(expected_kind),
        )


@pytest.mark.parametrize(
    ("metric_value", "case_id"),
    [
        (float("nan"), "nan"),
        (float("inf"), "inf"),
        (True, "boolean_metric"),
        ({"value": 0.75, "valid": True}, "nested_metric_payload"),
    ],
    ids=["nan", "inf", "boolean_metric", "nested_metric_payload"],
)
def test_hpo_result_contract_rejects_malformed_metric_values(
    metric_value: float | bool | dict[str, float | bool],
    case_id: str,
) -> None:
    contract = _schema_contract()
    payload = _valid_hpo_payload()
    aggregate = payload["cv_aggregate"]
    assert isinstance(aggregate, dict)
    aggregate["f1_macro_mean"] = metric_value

    with pytest.raises(contract.ResultContractError, match=case_id):
        contract.parse_result_artifact(
            payload,
            expected_kind=contract.ArtifactKind.HPO_MODEL_RESULT,
        )


def test_hpo_result_contract_rejects_missing_metric_sibling() -> None:
    contract = _schema_contract()
    payload = _valid_hpo_payload()
    aggregate = payload["cv_aggregate"]
    assert isinstance(aggregate, dict)
    del aggregate["f1_macro_std_valid"]

    with pytest.raises(contract.ResultContractError, match="missing_sibling_fields"):
        contract.parse_result_artifact(
            payload,
            expected_kind=contract.ArtifactKind.HPO_MODEL_RESULT,
        )


def test_hpo_result_contract_rejects_unknown_additional_boundary_field() -> None:
    contract = _schema_contract()
    payload = _valid_hpo_payload()
    payload["unexpected"] = "unsafe"

    with pytest.raises(contract.ResultContractError, match="additional_fields"):
        contract.parse_result_artifact(
            payload,
            expected_kind=contract.ArtifactKind.HPO_MODEL_RESULT,
        )


def test_hpo_error_cannot_be_claim_grade_complete() -> None:
    contract = _schema_contract()
    payload = {
        "artifact_kind": "hpo_error",
        "hpo_schema_version": 2,
        "validation_status": "complete",
        "claim_grade": True,
    }

    with pytest.raises(contract.ResultContractError):
        contract.parse_result_artifact(
            payload,
            expected_kind=contract.ArtifactKind.HPO_ERROR,
        )


def test_hpo_result_contract_revalidates_mutated_payload_without_cached_pass() -> None:
    contract = _schema_contract()
    payload = _valid_hpo_payload()
    contract.parse_result_artifact(
        payload,
        expected_kind=contract.ArtifactKind.HPO_MODEL_RESULT,
    )
    stale_payload = copy.deepcopy(payload)
    stale_payload["validation_status"] = "waiting"

    with pytest.raises(contract.ResultContractError):
        contract.parse_result_artifact(
            stale_payload,
            expected_kind=contract.ArtifactKind.HPO_MODEL_RESULT,
        )


def _valid_segmentation() -> dict[str, Jsonish]:
    return {
        "execution_kind": "segmented", "campaign_id": "synthetic-campaign",
        "terminal_trial_count": 30, "final_checkpoint_sequence": 0,
        "checkpoints": [{"sequence": 0, "kind": "PREDICTED", "manifest_sha256": "a" * 64}],
        "segments": [{
            "sequence": 0, "segment_id": "final", "scheduler_job_id": "synthetic-job",
            "disposition": "COMPLETE", "checkpoint_before": None, "checkpoint_after": 0,
            "start_utc": "2026-09-09T00:00:00+00:00", "end_utc": None,
            "elapsed_seconds": None,
        }],
    }


def test_segmented_publication_accepts_complete_operational_lineage() -> None:
    # Given: a completed synthetic campaign at the publication checkpoint.
    from offshore_dl.training.hpo_result_schema import parse_segmentation

    lineage = _valid_segmentation()
    # When / Then: the strict parser preserves the accepted lineage.
    assert parse_segmentation(lineage) == lineage


@pytest.mark.parametrize(("field", "value", "code"), [
    ("terminal_trial_count", 29, "segmentation_terminal_trials"),
    ("final_checkpoint_sequence", 1, "segmentation_final_checkpoint"),
    ("checkpoints", [], "segmentation_type"),
    ("segments", [], "segmentation_type"),
    ("execution_kind", "single-shot", "segmentation_execution_kind"),
])
def test_hpo_assessment_refuses_malformed_segmented_lineage(
    field: str, value: Jsonish, code: str,
) -> None:
    # Given: a valid envelope whose operational lineage has one invalid field.
    from offshore_dl.training.hpo_result_schema import (
        IncompleteHpoResult,
        assess_hpo_model_result,
    )

    lineage = _valid_segmentation()
    lineage[field] = value
    payload = _valid_hpo_payload()
    payload["effective_execution"] = {"segmentation": lineage}
    # When: the normal claim boundary assesses the complete payload.
    assessment = assess_hpo_model_result(payload, dataset="3w")
    # Then: it refuses on the lineage defect before missing scientific fields.
    assert isinstance(assessment, IncompleteHpoResult)
    assert assessment.issues[0].code == code


def test_segmented_publication_refuses_unauthenticated_repair_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: embedded approval without externally authenticated authority.
    from offshore_dl.training.hpo_result_schema import (
        ResultContractError,
        parse_segmentation,
    )

    monkeypatch.delenv("FINALIZATION_REPAIR_PATH", raising=False)
    monkeypatch.delenv("FINALIZATION_REPAIR_SHA256", raising=False)
    # When / Then: an approval-shaped object cannot authorize lineage repair.
    with pytest.raises(ResultContractError, match="segmentation_repair"):
        parse_segmentation(_valid_segmentation(), finalization_repair={"approved": True})
