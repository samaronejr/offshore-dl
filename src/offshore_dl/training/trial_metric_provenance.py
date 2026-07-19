from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Final, Literal, Never, TypeAlias, final

from offshore_dl.evaluation.aggregation import FoldMetrics, FoldResult, JsonValue, MetricInputValue
from offshore_dl.evaluation.metrics import MASE_DEFINITION_SCHEMA_VERSION

CV_METRIC_PROVENANCE_SCHEMA_VERSION: Final = 1

MaseProvenanceKey: TypeAlias = Literal[
    "mase_aggregation", "mase_denominator_source", "mase_valid", "mase_warning",
    "mase_seasonal_period", "mase_uses_y_train",
    "mase_denominator_sample_size", "mase_scale_n",
    "mase_definition_schema_version",
]
ProvenanceValue: TypeAlias = str | int | bool
CvMetricProvenance: TypeAlias = dict[str, JsonValue]

MASE_PROVENANCE_KEYS: Final[tuple[MaseProvenanceKey, ...]] = (
    "mase_aggregation", "mase_denominator_source", "mase_valid", "mase_warning",
    "mase_seasonal_period", "mase_uses_y_train",
    "mase_denominator_sample_size", "mase_scale_n",
    "mase_definition_schema_version",
)
MASE_SCORE_KEYS: Final = frozenset(
    {"mase", "mase_flat", "mase_group_macro", "mase_group_weighted"}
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


def _fail(code: str, field: str, detail: str) -> Never:
    raise MetricProvenanceContractError(code=code, field=field, detail=detail)


def _fold_metrics(fold: FoldResult) -> FoldMetrics:
    metrics = fold.get("metrics")
    return {} if metrics is None else metrics


def _allowed_string(value: MetricInputValue, field: str, allowed: frozenset[str]) -> str:
    match value:
        case str() if value in allowed:
            return value
        case str():
            _fail("unknown_value", field, value)
        case _:
            _fail("invalid_type", field, "expected string")


def _integer(value: MetricInputValue, field: str, *, minimum: int) -> int:
    match value:
        case bool():
            _fail("invalid_type", field, "boolean is not an integer")
        case int() if value >= minimum:
            return value
        case int():
            _fail("invalid_value", field, f"expected integer >= {minimum}")
        case _:
            _fail("invalid_type", field, "expected integer")


def _provenance_value(value: MetricInputValue, field: MaseProvenanceKey) -> ProvenanceValue:
    match field:
        case "mase_aggregation":
            return _allowed_string(value, field, _MASE_AGGREGATIONS)
        case "mase_denominator_source":
            return _allowed_string(value, field, _MASE_DENOMINATOR_SOURCES)
        case "mase_warning":
            return _allowed_string(value, field, _MASE_WARNINGS)
        case "mase_valid" | "mase_uses_y_train":
            match value:
                case bool():
                    return value
                case _:
                    _fail("invalid_type", field, "expected boolean")
        case "mase_seasonal_period":
            return _integer(value, field, minimum=1)
        case "mase_denominator_sample_size" | "mase_scale_n":
            return _integer(value, field, minimum=0)
        case "mase_definition_schema_version":
            version = _integer(value, field, minimum=1)
            if version != MASE_DEFINITION_SCHEMA_VERSION:
                _fail(
                    "unsupported_schema_version",
                    field,
                    f"expected {MASE_DEFINITION_SCHEMA_VERSION}, got {version}",
                )
            return version


def _distinct(values: Sequence[ProvenanceValue]) -> list[JsonValue]:
    return list(
        sorted(set(values), key=lambda value: json.dumps(value, allow_nan=False))
    )


def build_cv_metric_provenance(folds: Sequence[FoldResult]) -> CvMetricProvenance | None:
    values_by_field: dict[MaseProvenanceKey, list[ProvenanceValue]] = {
        field: [] for field in MASE_PROVENANCE_KEYS
    }
    present_by_field = {field: 0 for field in MASE_PROVENANCE_KEYS}
    mase_present = False
    for fold in folds:
        metrics = _fold_metrics(fold)
        for key in metrics:
            if (key == "mase" or key.startswith("mase_")) and key not in _KNOWN_MASE_KEYS:
                _fail("unknown_provenance_field", key, "unclassified MASE field")
            if key in _KNOWN_MASE_KEYS:
                mase_present = True
        for field in MASE_PROVENANCE_KEYS:
            if field in metrics:
                values_by_field[field].append(_provenance_value(metrics[field], field))
                present_by_field[field] += 1
    if not mase_present:
        return None

    observed_count = len(folds)
    payload: CvMetricProvenance = {
        "cv_metric_provenance_schema_version": CV_METRIC_PROVENANCE_SCHEMA_VERSION
    }
    consistency: list[bool] = []
    for field in MASE_PROVENANCE_KEYS:
        distinct = _distinct(values_by_field[field])
        field_consistent = present_by_field[field] == observed_count and len(distinct) == 1
        payload[f"{field}_values"] = distinct
        payload[f"{field}_consistent"] = field_consistent
        consistency.append(field_consistent)
    payload["consistent_across_folds"] = all(consistency)
    return payload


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
        _fail("missing_fields", "cv_metric_provenance", ",".join(sorted(missing)))
    if additional:
        _fail("additional_fields", "cv_metric_provenance", ",".join(sorted(additional)))
    version = _integer(source["cv_metric_provenance_schema_version"], "cv_metric_provenance_schema_version", minimum=1)
    if version != CV_METRIC_PROVENANCE_SCHEMA_VERSION:
        _fail(
            "unsupported_schema_version",
            "cv_metric_provenance_schema_version",
            str(version),
        )
    reason_fields = ("reason_code", "reason_field", "reason_detail")
    reasons: dict[str, str] = {}
    for field in reason_fields:
        value = source[field]
        if not isinstance(value, str) or not value:
            _fail("invalid_type", field, "expected non-empty string")
        reasons[field] = value
    planned = _integer(source["planned_fold_count"], "planned_fold_count", minimum=0)
    observed = _integer(source["observed_fold_count"], "observed_fold_count", minimum=0)
    if observed > planned:
        _fail("inconsistent_counts", "observed_fold_count", "exceeds planned folds")
    if source["aggregate_stage"] != "invalid_provenance":
        _fail("invalid_value", "aggregate_stage", "expected invalid_provenance")
    if source["consistent_across_folds"] is not False:
        _fail("inconsistent_flag", "consistent_across_folds", "invalid provenance")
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
    match value:
        case Mapping():
            source = dict(value)
        case _:
            _fail("invalid_type", "cv_metric_provenance", "expected object")
    match source.get("status"):
        case "invalid":
            return _parse_invalid_cv_metric_provenance(source)
        case None:
            pass
        case _:
            _fail("invalid_value", "status", "expected invalid or absent")
    expected = {"cv_metric_provenance_schema_version", "consistent_across_folds"}
    for field in MASE_PROVENANCE_KEYS:
        expected.update({f"{field}_values", f"{field}_consistent"})
    missing = expected - source.keys()
    additional = source.keys() - expected
    if missing:
        _fail("missing_fields", "cv_metric_provenance", ",".join(sorted(missing)))
    if additional:
        _fail("additional_fields", "cv_metric_provenance", ",".join(sorted(additional)))
    version = _integer(source["cv_metric_provenance_schema_version"], "cv_metric_provenance_schema_version", minimum=1)
    if version != CV_METRIC_PROVENANCE_SCHEMA_VERSION:
        _fail(
            "unsupported_schema_version",
            "cv_metric_provenance_schema_version",
            str(version),
        )
    parsed: CvMetricProvenance = {"cv_metric_provenance_schema_version": version}
    consistency: list[bool] = []
    for field in MASE_PROVENANCE_KEYS:
        raw_values = source[f"{field}_values"]
        if not isinstance(raw_values, list):
            _fail("invalid_type", f"{field}_values", "expected array")
        values = [_provenance_value(item, field) for item in raw_values]
        distinct = _distinct(values)
        if values != distinct:
            _fail("noncanonical_values", f"{field}_values", "expected sorted unique values")
        consistent = source[f"{field}_consistent"]
        if not isinstance(consistent, bool):
            _fail("invalid_type", f"{field}_consistent", "expected boolean")
        if consistent and len(values) != 1:
            _fail("inconsistent_flag", field, "consistent field needs one value")
        parsed[f"{field}_values"] = distinct
        parsed[f"{field}_consistent"] = consistent
        consistency.append(consistent)
    overall = source["consistent_across_folds"]
    if not isinstance(overall, bool) or overall != all(consistency):
        _fail("inconsistent_flag", "consistent_across_folds", "does not match fields")
    parsed["consistent_across_folds"] = overall
    return parsed
