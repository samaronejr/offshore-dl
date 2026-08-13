from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Never, final

from offshore_dl.evaluation.aggregation import AggregationContractError, MetricUnavailableContractError, direct_metric_summary, parse_cv_aggregate
from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, is_json_object, json_values_equal
from offshore_dl.evaluation.three_w_prediction_contract import (
    REQUIRED_MEMBER_NAMES,
    PredictionArtifactReceipt,
)
from offshore_dl.evaluation.three_w_effective_execution import (
    effective_execution_payload,
    parse_effective_execution,
)
from offshore_dl.evaluation.three_w_summary_receipt import (
    build_selection_receipt,
    parse_prediction_artifact_receipt,
)
from offshore_dl.evaluation.three_w_wire_payload import (
    prediction_receipt_payload,
)
from offshore_dl.training.hpo_artifact_writer import atomic_write_json
from offshore_dl.training.hpo_result_schema import HPO_SCHEMA_VERSION, TRIAL_METRIC_SCHEMA_VERSION, ResultContractError, ValidationStatus
from offshore_dl.training.hpo_summary_integrity import (
    TRIAL_METRICS_FIELDS, TRIAL_METRICS_POINTER, TRIAL_STATE_FIELDS, ResolvedTrialMetrics, SummaryArtifact, build_trial_metrics_reference,
)
from offshore_dl.training.hpo_summary_identity import summary_artifact_paths, validate_summary_artifact_identity
from offshore_dl.training.trial_metric_provenance import MetricProvenanceContractError
from offshore_dl.training.trial_metric_provenance_schema import parse_cv_metric_provenance

_COMPLETE_FIELDS: Final = frozenset({"status", "validation_status", "claim_grade", "path", "best_params", "best_value", "n_trials", "test_metrics", "cv_aggregate", "trial_metrics"})
_PREDICTION_FIELDS: Final = frozenset(
    {"prediction_artifact", "effective_execution"}
)
_DIAGNOSTIC_FIELDS: Final = frozenset({"status", "validation_status", "claim_grade", "path", "trial_metrics"})
_OPERATIONAL_FIELDS: Final = frozenset({"elapsed", "error", "reasons", "skipped"})
_DIAGNOSTIC_STATUSES: Final = {
    "waiting": ValidationStatus.WAITING,
    "incomplete": ValidationStatus.INCOMPLETE,
    "invalid": ValidationStatus.INVALID,
    "error": ValidationStatus.INVALID,
}


@final
@dataclass(frozen=True, slots=True)
class SummaryPublication:
    summary_path: Path
    dataset: str
    expected_sources: Mapping[str, Path]


def _fail(code: str, field: str, detail: str) -> Never:
    raise ResultContractError(code, field, detail)


def _object(value: JsonValue | None, field: str) -> JsonObject:
    if not is_json_object(value):
        _fail("invalid_type", field, "expected object")
    return value


def _string(value: JsonValue | None, field: str) -> str:
    if not isinstance(value, str) or not value:
        _fail("invalid_type", field, "expected non-empty string")
    return value


def _integer(value: JsonValue | None, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail("invalid_type", field, "expected integer")
    if value < 0:
        _fail("invalid_value", field, "expected non-negative integer")
    return value


def _float(value: JsonValue | None, field: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        _fail("invalid_type", field, "expected finite float")
    return value


def _keys(value: JsonObject, required: frozenset[str], allowed: frozenset[str]) -> None:
    missing = required - value.keys()
    additional = value.keys() - allowed
    if missing:
        _fail("missing_fields", "summary_row", ",".join(sorted(missing)))
    if additional:
        _fail("additional_fields", "summary_row", ",".join(sorted(additional)))


def _parse_nested(reference: JsonObject) -> None:
    raw_provenance = reference.get("best_trial_cv_metric_provenance")
    try:
        provenance = parse_cv_metric_provenance(raw_provenance)
    except MetricProvenanceContractError as error:
        _fail("invalid_type", f"trial_metrics.{error.field}", error.detail)
    if not json_values_equal(
        _object(raw_provenance, "trial_metrics.best_trial_cv_metric_provenance"),
        provenance,
    ):
        _fail("invalid_type", "trial_metrics.best_trial_cv_metric_provenance", "numeric type alias")
    observed = _integer(provenance.get("observed_fold_count"), "trial_metrics.provenance.observed_fold_count")
    raw_aggregate = reference.get("best_trial_cv_aggregate")
    try:
        aggregate = parse_cv_aggregate(raw_aggregate, observed_fold_count=observed)
    except (AggregationContractError, MetricUnavailableContractError) as error:
        _fail("invalid_type", f"trial_metrics.{error.field}", error.detail)
    if aggregate is None or not json_values_equal(
        _object(raw_aggregate, "trial_metrics.best_trial_cv_aggregate"),
        aggregate,
    ):
        _fail("invalid_type", "trial_metrics.best_trial_cv_aggregate", "numeric type alias")


def _reference(value: JsonValue | None) -> JsonObject:
    source = _object(value, "trial_metrics")
    _keys(source, frozenset(TRIAL_METRICS_FIELDS), frozenset(TRIAL_METRICS_FIELDS))
    _ = _string(source.get("artifact_path"), "trial_metrics.artifact_path")
    if _string(source.get("artifact_kind"), "trial_metrics.artifact_kind") != "hpo_model_result":
        _fail("invalid_value", "trial_metrics.artifact_kind", "expected hpo_model_result")
    if _integer(source.get("hpo_schema_version"), "trial_metrics.hpo_schema_version") != HPO_SCHEMA_VERSION:
        _fail("unsupported_schema_version", "trial_metrics.hpo_schema_version", str(source.get("hpo_schema_version")))
    if _integer(source.get("trial_metric_schema_version"), "trial_metrics.trial_metric_schema_version") != TRIAL_METRIC_SCHEMA_VERSION:
        _fail("unsupported_schema_version", "trial_metrics.trial_metric_schema_version", str(source.get("trial_metric_schema_version")))
    digest = _string(source.get("sha256"), "trial_metrics.sha256")
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        _fail("invalid_value", "trial_metrics.sha256", digest)
    if _string(source.get("json_pointer"), "trial_metrics.json_pointer") != TRIAL_METRICS_POINTER:
        _fail("unresolved_json_pointer", "trial_metrics.json_pointer", str(source.get("json_pointer")))
    for field in (
        "best_trial_number", "trial_count", "complete_trial_count",
        "complete_trials_with_cv_aggregate",
    ):
        _ = _integer(source.get(field), f"trial_metrics.{field}")
    raw_counts = _object(source.get("state_counts"), "trial_metrics.state_counts")
    if raw_counts.keys() != frozenset(TRIAL_STATE_FIELDS):
        _fail("invalid_fields", "trial_metrics.state_counts", "unexpected state keys")
    for field in TRIAL_STATE_FIELDS:
        _ = _integer(raw_counts.get(field), f"trial_metrics.state_counts.{field}")
    _ = _float(source.get("coverage"), "trial_metrics.coverage")
    _parse_nested(source)
    return dict(source)


def resolve_trial_metrics_reference(
    artifact: SummaryArtifact,
    value: JsonValue | None,
) -> ResolvedTrialMetrics:
    reference = _reference(value)
    relative = _string(reference.get("artifact_path"), "trial_metrics.artifact_path")
    validate_summary_artifact_identity(artifact, relative)
    resolved = build_trial_metrics_reference(artifact)
    if reference["sha256"] != resolved.reference["sha256"]:
        _fail("source_digest_mismatch", "trial_metrics.sha256", str(resolved.reference["sha256"]))
    for field in TRIAL_METRICS_FIELDS:
        if not json_values_equal(reference[field], resolved.reference[field]):
            _fail("summary_reference_mismatch", f"trial_metrics.{field}", "recomputed value differs")
    return resolved


def _metric_names(dataset: str) -> tuple[str, ...]:
    if dataset == "3w":
        return ("accuracy", "f1_macro", "f1_weighted", "auc_pr", "edr")
    return ("mae", "rmse", "mase", "r2", "r2_prod")


def _test_metrics(payload: JsonObject, dataset: str) -> JsonObject:
    value = payload.get("test_metrics")
    metrics = value if is_json_object(value) else None
    return direct_metric_summary(metrics, _metric_names(dataset))


def complete_summary_row(
    artifact: SummaryArtifact,
    prediction_artifact: PredictionArtifactReceipt | None = None,
) -> JsonObject:
    validate_summary_artifact_identity(artifact)
    resolved = build_trial_metrics_reference(artifact)
    row: JsonObject = {
        "status": "ok", "validation_status": "complete", "claim_grade": True,
        "path": str(artifact.source_path), "best_params": resolved.best_params,
        "best_value": resolved.best_value, "n_trials": resolved.trial_count,
        "test_metrics": _test_metrics(resolved.payload, artifact.dataset),
        "cv_aggregate": resolved.cv_aggregate, "trial_metrics": resolved.reference,
    }
    if prediction_artifact is not None:
        row["prediction_artifact"] = prediction_receipt_payload(prediction_artifact)
        row["effective_execution"] = effective_execution_payload(
            build_selection_receipt(artifact).effective_execution
        )
    return row


def skipped_summary_row(artifact: SummaryArtifact) -> JsonObject:
    row = complete_summary_row(artifact)
    row.update({"status": "skipped", "claim_grade": False, "skipped": True})
    return row


def diagnostic_summary_row(artifact: SummaryArtifact, status: ValidationStatus) -> JsonObject:
    root, _, expected = summary_artifact_paths(artifact)
    relative = expected.relative_to(root).as_posix()
    return {
        "status": status.value, "validation_status": status.value,
        "claim_grade": False, "path": str(artifact.source_path),
        "trial_metrics": {
            "artifact_path": relative, "json_pointer": TRIAL_METRICS_POINTER,
            "validation_status": status.value, "claim_grade": False,
        },
    }


def _resolved_complete_row(artifact: SummaryArtifact, row: JsonObject) -> JsonObject:
    if "elapsed" in row:
        _ = _float(row.get("elapsed"), "elapsed")
    resolved = resolve_trial_metrics_reference(artifact, row.get("trial_metrics"))
    expected: JsonObject = {
        "path": str(artifact.source_path), "best_params": resolved.best_params,
        "best_value": resolved.best_value, "n_trials": resolved.trial_count,
        "test_metrics": _test_metrics(resolved.payload, artifact.dataset),
        "cv_aggregate": resolved.cv_aggregate,
    }
    for field, expected_value in expected.items():
        observed = row.get(field)
        if observed is None or not json_values_equal(observed, expected_value):
            _fail("summary_row_mismatch", field, "recomputed source value differs")
    has_prediction = "prediction_artifact" in row
    if has_prediction != ("effective_execution" in row):
        _fail(
            "missing_fields",
            "summary_row",
            "prediction_artifact and effective_execution must be paired",
        )
    if has_prediction:
        _ = parse_prediction_artifact_receipt(row.get("prediction_artifact"))
        observed_execution = parse_effective_execution(
            row.get("effective_execution")
        )
        expected_execution = build_selection_receipt(artifact).effective_execution
        if observed_execution != expected_execution:
            _fail(
                "summary_row_mismatch",
                "effective_execution",
                "recomputed source value differs",
            )
    return resolved.payload


def validate_complete_summary_row(
    artifact: SummaryArtifact,
    value: JsonValue,
    *,
    require_prediction_artifact: bool = False,
) -> JsonObject:
    row = _object(value, "summary_row")
    required = (
        _COMPLETE_FIELDS | _PREDICTION_FIELDS
        if require_prediction_artifact
        else _COMPLETE_FIELDS
    )
    _keys(
        row,
        required,
        _COMPLETE_FIELDS | _PREDICTION_FIELDS | {"elapsed", "skipped"},
    )
    if row.get("status") != "ok" or row.get("validation_status") != "complete":
        _fail("noncomplete_summary_row", "status", str(row.get("status")))
    if row.get("claim_grade") is not True:
        _fail("nonclaim_summary_row", "claim_grade", str(row.get("claim_grade")))
    if "skipped" in row and type(row.get("skipped")) is not bool:
        _fail("invalid_type", "skipped", "expected boolean")
    if row.get("skipped") is True:
        _fail("inconsistent_claim_status", "skipped", "ok row cannot be skipped")
    return _resolved_complete_row(artifact, row)


def _validate_skipped_summary_row(artifact: SummaryArtifact, value: JsonValue) -> None:
    row = _object(value, "summary_row")
    _keys(row, _COMPLETE_FIELDS | {"skipped"}, _COMPLETE_FIELDS | {"elapsed", "skipped"})
    if row.get("status") != "skipped" or row.get("validation_status") != "complete":
        _fail("inconsistent_claim_status", "status", str(row.get("status")))
    if row.get("claim_grade") is not False or row.get("skipped") is not True:
        _fail("inconsistent_claim_status", "skipped", str(row.get("skipped")))
    _ = _resolved_complete_row(artifact, row)


def _validate_diagnostic_row(artifact: SummaryArtifact, value: JsonValue) -> None:
    row = _object(value, "summary_row")
    _keys(row, _DIAGNOSTIC_FIELDS, _DIAGNOSTIC_FIELDS | _OPERATIONAL_FIELDS)
    if row.get("claim_grade") is not False:
        _fail("nonclaim_summary_row", "claim_grade", str(row.get("claim_grade")))
    status = _string(row.get("status"), "status")
    validation_status = _DIAGNOSTIC_STATUSES.get(status)
    if validation_status is None:
        _fail("invalid_value", "status", status)
    observed_validation = _string(row.get("validation_status"), "validation_status")
    if observed_validation != validation_status.value:
        _fail("inconsistent_claim_status", "validation_status", observed_validation)
    if "skipped" in row and type(row.get("skipped")) is not bool:
        _fail("invalid_type", "skipped", "expected boolean")
    if row.get("skipped") is True:
        _fail("inconsistent_claim_status", "skipped", status)
    if row.get("path") != str(artifact.source_path):
        _fail("summary_row_mismatch", "path", "expected artifact differs")
    reference = _object(row.get("trial_metrics"), "trial_metrics")
    validate_summary_artifact_identity(artifact, _string(reference.get("artifact_path"), "trial_metrics.artifact_path"), source_required=False)
    expected_reference = diagnostic_summary_row(artifact, validation_status)["trial_metrics"]
    if not is_json_object(expected_reference) or not json_values_equal(
        reference,
        expected_reference,
    ):
        _fail("summary_row_mismatch", "trial_metrics", "diagnostic reference differs")
    reasons = row.get("reasons")
    if reasons is not None and (
        not isinstance(reasons, list)
        or any(not isinstance(reason, str) for reason in reasons)
    ):
        _fail("invalid_type", "reasons", "expected string array")
    if "elapsed" in row:
        _ = _float(row.get("elapsed"), "elapsed")
    if "error" in row:
        _ = _string(row.get("error"), "error")


def validated_summary_payload(
    publication: SummaryPublication,
    summary: Mapping[str, JsonValue],
) -> JsonObject:
    expected_models = frozenset(publication.expected_sources)
    if frozenset(summary) != expected_models:
        _fail("summary_model_mismatch", "summary", "model keys differ")
    exact_three_w = (
        publication.dataset == "3w"
        and expected_models == frozenset(REQUIRED_MEMBER_NAMES)
    )
    if exact_three_w and (
        tuple(publication.expected_sources) != REQUIRED_MEMBER_NAMES
        or tuple(summary) != REQUIRED_MEMBER_NAMES
    ):
        _fail("summary_model_mismatch", "summary", "member order differs")
    for model, source_path in publication.expected_sources.items():
        artifact = SummaryArtifact(model, publication.dataset, publication.summary_path, source_path)
        row = _object(summary.get(model), f"summary.{model}")
        status = row.get("status")
        if status == "ok":
            _ = validate_complete_summary_row(
                artifact,
                row,
                require_prediction_artifact=exact_three_w,
            )
        elif status == "skipped":
            _validate_skipped_summary_row(artifact, row)
        else:
            _validate_diagnostic_row(artifact, row)
    return dict(summary)


def publish_summary(
    publication: SummaryPublication,
    summary: Mapping[str, JsonValue],
) -> None:
    atomic_write_json(publication.summary_path, validated_summary_payload(publication, summary))
