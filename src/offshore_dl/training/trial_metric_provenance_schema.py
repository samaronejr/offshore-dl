from __future__ import annotations

from collections.abc import Mapping

from offshore_dl.evaluation.aggregation import JsonValue
from offshore_dl.training.trial_metric_provenance import (
    CV_METRIC_PROVENANCE_SCHEMA_VERSION,
    MASE_PROVENANCE_KEYS,
    MASE_SCORE_KEYS,
    CvMetricProvenance,
    MetricProvenanceContractError,
    distinct_provenance_values,
    mase_provenance_value,
    provenance_fail,
    provenance_int,
)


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
    missing = expected - source.keys()
    additional = source.keys() - expected
    if missing:
        provenance_fail("missing_fields", "cv_metric_provenance", ",".join(sorted(missing)))
    if additional:
        provenance_fail("additional_fields", "cv_metric_provenance", ",".join(sorted(additional)))
    version = provenance_int(
        source["cv_metric_provenance_schema_version"], "cv_metric_provenance_schema_version", minimum=1
    )
    if version != CV_METRIC_PROVENANCE_SCHEMA_VERSION:
        provenance_fail(
            "unsupported_schema_version",
            "cv_metric_provenance_schema_version",
            str(version),
        )
    reason_fields = ("reason_code", "reason_field", "reason_detail")
    reasons: dict[str, str] = {}
    for field in reason_fields:
        value = source[field]
        if not isinstance(value, str) or not value:
            provenance_fail("invalid_type", field, "expected non-empty string")
        reasons[field] = value
    planned = provenance_int(source["planned_fold_count"], "planned_fold_count", minimum=0)
    observed = provenance_int(source["observed_fold_count"], "observed_fold_count", minimum=0)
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
        provenance_fail(
            "invalid_type", "cv_metric_provenance", "expected object"
        )
    source = dict(value)
    status = source.get("status")
    if status == "invalid":
        return _parse_invalid_cv_metric_provenance(source)
    if status is not None:
        provenance_fail(
            "invalid_value", "status", "expected invalid or absent"
        )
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
    present_mase_fields = source.keys() & mase_expected
    if present_mase_fields:
        expected.update(mase_expected)
    missing = expected - source.keys()
    additional = source.keys() - expected
    if missing:
        provenance_fail(
            "missing_fields", "cv_metric_provenance", ",".join(sorted(missing))
        )
    if additional:
        provenance_fail(
            "additional_fields", "cv_metric_provenance", ",".join(sorted(additional))
        )
    version = provenance_int(
        source["cv_metric_provenance_schema_version"],
        "cv_metric_provenance_schema_version",
        minimum=1,
    )
    if version != CV_METRIC_PROVENANCE_SCHEMA_VERSION:
        provenance_fail(
            "unsupported_schema_version",
            "cv_metric_provenance_schema_version",
            str(version),
        )
    raw_primary_values = source["primary_metric_values"]
    if not isinstance(raw_primary_values, list):
        provenance_fail(
            "invalid_type", "primary_metric_values", "expected string array"
        )
    primary_values: list[str] = []
    for item in raw_primary_values:
        if not isinstance(item, str) or not item:
            provenance_fail(
                "invalid_type",
                "primary_metric_values",
                "expected non-empty strings",
            )
        primary_values.append(item)
    if primary_values != sorted(set(primary_values)):
        provenance_fail(
            "noncanonical_values",
            "primary_metric_values",
            "expected sorted unique values",
        )
    primary_consistent = source["primary_metric_consistent"]
    if not isinstance(primary_consistent, bool):
        provenance_fail(
            "invalid_type", "primary_metric_consistent", "expected boolean"
        )
    primary_present = provenance_int(
        source["primary_metric_present_count"],
        "primary_metric_present_count",
        minimum=0,
    )
    observed = provenance_int(
        source["observed_fold_count"],
        "observed_fold_count",
        minimum=0,
    )
    expected_primary_consistency = (
        primary_present == observed and len(primary_values) == 1
    )
    if primary_consistent != expected_primary_consistency:
        provenance_fail(
            "inconsistent_flag",
            "primary_metric_consistent",
            "does not match primary metric coverage",
        )
    serialized_primary_values: list[JsonValue] = [
        item for item in primary_values
    ]
    parsed: CvMetricProvenance = {
        "cv_metric_provenance_schema_version": version,
        "primary_metric_values": serialized_primary_values,
        "primary_metric_consistent": primary_consistent,
        "primary_metric_present_count": primary_present,
        "observed_fold_count": observed,
    }
    consistency: list[bool] = [primary_consistent]
    if present_mase_fields:
        for field in MASE_PROVENANCE_KEYS:
            raw_values = source[f"{field}_values"]
            if not isinstance(raw_values, list):
                provenance_fail(
                    "invalid_type", f"{field}_values", "expected array"
                )
            values = [
                mase_provenance_value(item, field) for item in raw_values
            ]
            distinct = distinct_provenance_values(values)
            if values != distinct:
                provenance_fail(
                    "noncanonical_values",
                    f"{field}_values",
                    "expected sorted unique values",
                )
            consistent = source[f"{field}_consistent"]
            if not isinstance(consistent, bool):
                provenance_fail(
                    "invalid_type", f"{field}_consistent", "expected boolean"
                )
            if consistent and len(values) != 1:
                provenance_fail(
                    "inconsistent_flag", field, "consistent field needs one value"
                )
            parsed[f"{field}_values"] = distinct
            parsed[f"{field}_consistent"] = consistent
            consistency.append(consistent)
    overall = source["consistent_across_folds"]
    if not isinstance(overall, bool) or overall != all(consistency):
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
    if provenance.get("consistent_across_folds") is not True:
        raise MetricProvenanceContractError(
            "inconsistent_provenance", primary_metric, "consistent_across_folds"
        )
