from __future__ import annotations

from collections.abc import Callable, Mapping

from offshore_dl.evaluation.aggregation import JsonValue, MetricContainerInput
from offshore_dl.training.trial_metric_provenance import (
    AUC_PR_VALIDITY_PROVENANCE_KEYS,
    CV_METRIC_PROVENANCE_SCHEMA_VERSION,
    MASE_PROVENANCE_KEYS,
    MASE_SCORE_KEYS,
    CvMetricProvenance,
    MetricProvenanceContractError,
    ProvenanceValue,
    distinct_provenance_values,
    mase_provenance_value,
    provenance_fail,
    provenance_int,
)


def _require_exact_fields(
    source: Mapping[str, JsonValue],
    expected: set[str],
) -> None:
    missing = expected - source.keys()
    additional = source.keys() - expected
    if missing:
        provenance_fail("missing_fields", "cv_metric_provenance", ",".join(sorted(missing)))
    if additional:
        provenance_fail("additional_fields", "cv_metric_provenance", ",".join(sorted(additional)))


def _schema_version(source: Mapping[str, JsonValue]) -> int:
    field = "cv_metric_provenance_schema_version"
    version = provenance_int(source[field], field, minimum=1)
    if version != CV_METRIC_PROVENANCE_SCHEMA_VERSION:
        provenance_fail("unsupported_schema_version", field, str(version))
    return version


def _count(source: Mapping[str, JsonValue], field: str) -> int:
    return provenance_int(source[field], field, minimum=0)


def _boolean(value: MetricContainerInput, field: str) -> bool:
    if not isinstance(value, bool):
        provenance_fail("invalid_type", field, "expected boolean")
    return value


def _nonempty_string(value: MetricContainerInput, field: str) -> str:
    if not isinstance(value, str) or not value:
        provenance_fail("invalid_type", field, "expected non-empty string")
    return value


def _canonical_values(
    source: Mapping[str, JsonValue],
    field: str,
    parser: Callable[[MetricContainerInput], ProvenanceValue],
) -> list[JsonValue]:
    raw_values = source[field]
    if not isinstance(raw_values, list):
        provenance_fail("invalid_type", field, "expected array")
    values = [parser(value) for value in raw_values]
    canonical = distinct_provenance_values(values)
    if values != canonical:
        provenance_fail("noncanonical_values", field, "expected sorted unique values")
    return canonical


def _parse_invalid_cv_metric_provenance(source: Mapping[str, JsonValue]) -> CvMetricProvenance:
    expected = {
        "cv_metric_provenance_schema_version",
        "status",
        "reason_code",
        "reason_field",
        "reason_detail",
        "planned_fold_count",
        "observed_fold_count",
        "aggregate_stage",
        "consistent_across_folds",
    }
    _require_exact_fields(source, expected)
    version = _schema_version(source)
    reasons = {
        field: _nonempty_string(source[field], field)
        for field in ("reason_code", "reason_field", "reason_detail")
    }
    planned = _count(source, "planned_fold_count")
    observed = _count(source, "observed_fold_count")
    if observed > planned:
        provenance_fail("inconsistent_counts", "observed_fold_count", "exceeds planned folds")
    if source["aggregate_stage"] != "invalid_provenance":
        provenance_fail("invalid_value", "aggregate_stage", "expected invalid_provenance")
    if source["consistent_across_folds"] is not False:
        provenance_fail("inconsistent_flag", "consistent_across_folds", "invalid provenance")
    return {
        "cv_metric_provenance_schema_version": version,
        "status": "invalid",
        **reasons,
        "planned_fold_count": planned,
        "observed_fold_count": observed,
        "aggregate_stage": "invalid_provenance",
        "consistent_across_folds": False,
    }


def parse_cv_metric_provenance(value: JsonValue) -> CvMetricProvenance:
    if not isinstance(value, Mapping):
        provenance_fail("invalid_type", "cv_metric_provenance", "expected object")
    source = dict(value)
    status = source.get("status")
    if status == "invalid":
        return _parse_invalid_cv_metric_provenance(source)
    if status is not None:
        provenance_fail("invalid_value", "status", "expected invalid or absent")
    expected = {
        "cv_metric_provenance_schema_version",
        "primary_metric_values",
        "primary_metric_consistent",
        "primary_metric_present_count",
        "observed_fold_count",
        "consistent_across_folds",
    }
    mase_expected = {
        key
        for field in MASE_PROVENANCE_KEYS
        for key in (f"{field}_values", f"{field}_consistent")
    }
    present_auc_pr_fields = not source.keys().isdisjoint(AUC_PR_VALIDITY_PROVENANCE_KEYS)
    if present_auc_pr_fields:
        expected.update(AUC_PR_VALIDITY_PROVENANCE_KEYS)
    present_mase_fields = source.keys() & mase_expected
    if present_mase_fields:
        expected.update(mase_expected)
    _require_exact_fields(source, expected)
    version = _schema_version(source)
    primary_values = _canonical_values(
        source,
        "primary_metric_values",
        lambda value: _nonempty_string(value, "primary_metric_values"),
    )
    primary_consistent = _boolean(
        source["primary_metric_consistent"], "primary_metric_consistent"
    )
    primary_present = _count(source, "primary_metric_present_count")
    observed = _count(source, "observed_fold_count")
    expected_primary_consistency = primary_present == observed and len(primary_values) == 1
    if primary_consistent != expected_primary_consistency:
        provenance_fail(
            "inconsistent_flag",
            "primary_metric_consistent",
            "does not match primary metric coverage",
        )
    parsed: CvMetricProvenance = {
        "cv_metric_provenance_schema_version": version,
        "primary_metric_values": primary_values,
        "primary_metric_consistent": primary_consistent,
        "primary_metric_present_count": primary_present,
        "observed_fold_count": observed,
    }
    consistency: list[bool] = [primary_consistent]
    if present_auc_pr_fields:
        validity_values = _canonical_values(
            source,
            "auc_pr_valid_values",
            lambda value: _boolean(value, "auc_pr_valid_values"),
        )
        validity_present = _count(source, "auc_pr_valid_present_count")
        validity_consistent = _boolean(
            source["auc_pr_valid_consistent"], "auc_pr_valid_consistent"
        )
        expected_validity_consistency = (
            validity_present == observed and len(validity_values) == 1
        )
        if validity_consistent is not expected_validity_consistency:
            provenance_fail(
                "inconsistent_flag",
                "auc_pr_valid_consistent",
                "does not match AUC-PR validity coverage",
            )
        parsed.update(
            {
                "auc_pr_valid_values": validity_values,
                "auc_pr_valid_present_count": validity_present,
                "auc_pr_valid_consistent": validity_consistent,
            }
        )
        consistency.append(validity_consistent)
    if present_mase_fields:
        for field in MASE_PROVENANCE_KEYS:
            values_field = f"{field}_values"
            values = _canonical_values(
                source,
                values_field,
                lambda value, field=field: mase_provenance_value(value, field),
            )
            consistent_field = f"{field}_consistent"
            consistent = _boolean(source[consistent_field], consistent_field)
            if consistent and len(values) != 1:
                provenance_fail(
                    "inconsistent_flag", field, "consistent field needs one value"
                )
            parsed[values_field] = values
            parsed[consistent_field] = consistent
            consistency.append(consistent)
    overall = _boolean(source["consistent_across_folds"], "consistent_across_folds")
    if overall != all(consistency):
        provenance_fail(
            "inconsistent_flag", "consistent_across_folds", "does not match fields"
        )
    parsed["consistent_across_folds"] = overall
    return parsed


def require_primary_metric_provenance(
    primary_metric: str,
    provenance: CvMetricProvenance | None,
    *,
    observed_fold_count: int,
) -> None:
    if provenance is None:
        raise MetricProvenanceContractError(
            "missing_provenance", primary_metric, "primary metric provenance is required"
        )
    provenance = parse_cv_metric_provenance(provenance)
    if provenance.get("status") == "invalid":
        raise MetricProvenanceContractError(
            "invalid_provenance",
            primary_metric,
            f"{provenance.get('reason_code')}:{provenance.get('reason_field')}",
        )
    required_values: tuple[tuple[str, JsonValue], ...] = (
        ("observed_fold_count", observed_fold_count),
        ("primary_metric_present_count", observed_fold_count),
        ("primary_metric_values", [primary_metric]),
        ("primary_metric_consistent", True),
    )
    for field, expected in required_values:
        if provenance.get(field) != expected:
            raise MetricProvenanceContractError(
                "inconsistent_provenance", primary_metric, field
            )
    if primary_metric in MASE_SCORE_KEYS:
        inconsistent = [
            field
            for field in MASE_PROVENANCE_KEYS
            if provenance[f"{field}_consistent"] is not True
        ]
        if inconsistent:
            raise MetricProvenanceContractError(
                "inconsistent_provenance", primary_metric, ",".join(inconsistent)
            )
    if primary_metric == "auc_pr":
        required_auc_pr: tuple[tuple[str, JsonValue], ...] = (
            ("auc_pr_valid_values", [True]),
            ("auc_pr_valid_present_count", observed_fold_count),
            ("auc_pr_valid_consistent", True),
        )
        for field, expected in required_auc_pr:
            if provenance.get(field) != expected:
                raise MetricProvenanceContractError(
                    "invalid_auc_pr_validity",
                    field,
                    "all contributing folds must have auc_pr_valid=true",
                )
