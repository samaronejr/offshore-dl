from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Final, Literal, Never, TypeAlias, final

from offshore_dl.evaluation.aggregation import (
    FoldResult,
    JsonValue,
    MetricContainerInput,
    fold_metrics,
)
from offshore_dl.evaluation.metrics import MASE_DEFINITION_SCHEMA_VERSION

CV_METRIC_PROVENANCE_SCHEMA_VERSION: Final = 1

MaseProvenanceKey: TypeAlias = Literal[
    "mase_aggregation", "mase_denominator_source", "mase_valid", "mase_warning",
    "mase_seasonal_period", "mase_uses_y_train",
    "mase_denominator_sample_size", "mase_scale_n",
    "mase_definition_schema_version", "mase_unavailable_reason",
]
ProvenanceValue: TypeAlias = str | int | bool
CvMetricProvenance: TypeAlias = dict[str, JsonValue]

MASE_PROVENANCE_KEYS: Final[tuple[MaseProvenanceKey, ...]] = (
    "mase_aggregation", "mase_denominator_source", "mase_valid", "mase_warning",
    "mase_seasonal_period", "mase_uses_y_train",
    "mase_denominator_sample_size", "mase_scale_n",
    "mase_definition_schema_version", "mase_unavailable_reason",
)
MASE_SCORE_KEYS: Final = frozenset(
    {"mase", "mase_flat", "mase_group_macro", "mase_group_weighted"}
)
AUC_PR_VALIDITY_PROVENANCE_KEYS: Final = (
    "auc_pr_valid_values",
    "auc_pr_valid_present_count",
    "auc_pr_valid_consistent",
)
_MASE_DIAGNOSTIC_KEYS: Final = frozenset(
    {
        "mase_flat_naive_mae", "mase_flat_scale_n",
        "mase_group_macro_naive_mae", "mase_group_scale_n",
        "mase_group_weighted_naive_mae", "mase_naive_mae",
    }
)
_KNOWN_MASE_KEYS: Final = MASE_SCORE_KEYS | _MASE_DIAGNOSTIC_KEYS | frozenset(
    MASE_PROVENANCE_KEYS
)
_MASE_AGGREGATIONS: Final = frozenset(
    {"flat", "flat_fallback", "group_macro", "group_weighted", "unavailable"}
)
_MASE_DENOMINATOR_SOURCES: Final = frozenset(
    {
        "eval_flat", "grouped_eval", "grouped_train", "train_flat",
        "missing_group", "missing_order", "multi_group_flat_unavailable",
    }
)
_MASE_WARNINGS: Final = frozenset(
    {"", "mase_nonfinite_or_unavailable", "using_evaluation_denominator"}
)
# metrics.py emits None or this reason. "" is the canonical no-reason sentinel,
# also accepted on provenance reload; a missing field remains distinct (no values).
_MASE_UNAVAILABLE_REASONS: Final = frozenset({"", "mase_nonfinite_or_unavailable"})


@final
class MetricProvenanceContractError(Exception):
    __slots__ = ("code", "field", "detail")

    code: str
    field: str
    detail: str

    def __init__(self, code: str, field: str, detail: str) -> None:
        super().__init__(f"{code}: {field}: {detail}")
        self.code = code
        self.field = field
        self.detail = detail


def provenance_fail(code: str, field: str, detail: str) -> Never:
    raise MetricProvenanceContractError(code=code, field=field, detail=detail)


def _allowed_string(
    value: MetricContainerInput,
    field: str,
    allowed: frozenset[str],
) -> str:
    match value:
        case str() if value in allowed:
            return value
        case str():
            provenance_fail("unknown_value", field, value)
        case _:
            provenance_fail("invalid_type", field, "expected string")


def provenance_int(
    value: MetricContainerInput,
    field: str,
    *,
    minimum: int,
) -> int:
    match value:
        case bool():
            provenance_fail(
                "invalid_type", field, "boolean is not an integer"
            )
        case int() if value >= minimum:
            return value
        case int():
            provenance_fail(
                "invalid_value", field, f"expected integer >= {minimum}"
            )
        case _:
            provenance_fail("invalid_type", field, "expected integer")


def mase_provenance_value(
    value: MetricContainerInput,
    field: MaseProvenanceKey,
) -> ProvenanceValue:
    match field:
        case "mase_aggregation":
            return _allowed_string(value, field, _MASE_AGGREGATIONS)
        case "mase_denominator_source":
            return _allowed_string(value, field, _MASE_DENOMINATOR_SOURCES)
        case "mase_warning":
            return _allowed_string(value, field, _MASE_WARNINGS)
        case "mase_unavailable_reason":
            return _allowed_string(
                "" if value is None else value, field, _MASE_UNAVAILABLE_REASONS
            )
        case "mase_valid" | "mase_uses_y_train":
            match value:
                case bool():
                    return value
                case _:
                    provenance_fail(
                        "invalid_type", field, "expected boolean"
                    )
        case "mase_seasonal_period":
            return provenance_int(value, field, minimum=1)
        case "mase_denominator_sample_size" | "mase_scale_n":
            return provenance_int(value, field, minimum=0)
        case "mase_definition_schema_version":
            version = provenance_int(value, field, minimum=1)
            if version != MASE_DEFINITION_SCHEMA_VERSION:
                provenance_fail(
                    "unsupported_schema_version",
                    field,
                    f"expected {MASE_DEFINITION_SCHEMA_VERSION}, got {version}",
                )
            return version


def distinct_provenance_values(
    values: Sequence[ProvenanceValue],
) -> list[JsonValue]:
    return list(
        sorted(set(values), key=lambda value: json.dumps(value, allow_nan=False))
    )


def _primary_metric_provenance(
    folds: Sequence[FoldResult],
    primary_metric: str,
) -> CvMetricProvenance:
    observed_count = len(folds)
    present_count = sum(
        primary_metric in fold_metrics(fold)
        for fold in folds
    )
    values: list[JsonValue] = [primary_metric] if present_count else []
    consistent = present_count == observed_count and len(values) == 1
    return {
        "cv_metric_provenance_schema_version": CV_METRIC_PROVENANCE_SCHEMA_VERSION,
        "primary_metric_values": values,
        "primary_metric_consistent": consistent,
        "primary_metric_present_count": present_count,
        "observed_fold_count": observed_count,
    }


def build_cv_metric_provenance(
    folds: Sequence[FoldResult],
    primary_metric: str,
) -> CvMetricProvenance:
    values_by_field: dict[MaseProvenanceKey, list[ProvenanceValue]] = {
        field: [] for field in MASE_PROVENANCE_KEYS
    }
    present_by_field = {field: 0 for field in MASE_PROVENANCE_KEYS}
    mase_present = False
    for fold in folds:
        metrics = fold_metrics(fold)
        for key in metrics:
            if (key == "mase" or key.startswith("mase_")) and key not in _KNOWN_MASE_KEYS:
                provenance_fail(
                    "unknown_provenance_field", key, "unclassified MASE field"
                )
            if key in _KNOWN_MASE_KEYS:
                mase_present = True
        for field in MASE_PROVENANCE_KEYS:
            if field in metrics:
                values_by_field[field].append(
                    mase_provenance_value(metrics[field], field)
                )
                present_by_field[field] += 1
    observed_count = len(folds)
    payload = _primary_metric_provenance(folds, primary_metric)
    consistency = [payload["primary_metric_consistent"] is True]
    if primary_metric == "auc_pr":
        validity_values: list[ProvenanceValue] = []
        for fold in folds:
            validity = fold_metrics(fold).get("auc_pr_valid")
            if isinstance(validity, bool):
                validity_values.append(validity)
        distinct_validity = distinct_provenance_values(validity_values)
        validity_present_count = len(validity_values)
        validity_consistent = (
            validity_present_count == observed_count
            and len(distinct_validity) == 1
        )
        payload["auc_pr_valid_values"] = distinct_validity
        payload["auc_pr_valid_present_count"] = validity_present_count
        payload["auc_pr_valid_consistent"] = validity_consistent
        consistency.append(validity_consistent)
    if mase_present or primary_metric in MASE_SCORE_KEYS:
        for field in MASE_PROVENANCE_KEYS:
            distinct = distinct_provenance_values(values_by_field[field])
            field_consistent = (
                present_by_field[field] == observed_count and len(distinct) == 1
            )
            payload[f"{field}_values"] = distinct
            payload[f"{field}_consistent"] = field_consistent
            consistency.append(field_consistent)
    payload["consistent_across_folds"] = all(consistency)
    return payload
