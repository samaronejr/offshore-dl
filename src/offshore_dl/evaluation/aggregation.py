"""Typed scalar fold aggregation with explicit metric availability."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Final, Never, TypeAlias, TypedDict, assert_never, final

import numpy as np

CV_AGGREGATE_SCHEMA_VERSION: Final = 2


class CvDispersionDefinition(TypedDict):
    statistic: str
    ddof: int
    unit: str
    interpretation: str


CV_DISPERSION_DEFINITION: Final[CvDispersionDefinition] = {
    "statistic": "population_standard_deviation",
    "ddof": 0,
    "unit": "fold_scores",
    "interpretation": "fold-score population dispersion; not standard error or confidence interval",
}

JsonPrimitive: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = (
    JsonPrimitive | list["JsonValue"] | dict[str, "JsonValue"]
)
MetricInputValue: TypeAlias = (
    JsonValue | numbers.Real | np.integer | np.floating | np.bool_
)
FoldMetrics: TypeAlias = Mapping[str, MetricInputValue]
FoldMetricContainer: TypeAlias = FoldMetrics | None
FoldResult: TypeAlias = Mapping[str, FoldMetricContainer]
CvAggregate: TypeAlias = dict[str, JsonValue]


@final
class AggregationContractError(Exception):
    """Typed aggregate-boundary failure."""

    __slots__ = ("code", "field", "detail")

    code: str
    field: str
    detail: str

    def __init__(self, code: str, field: str, detail: str) -> None:
        super().__init__(f"{code}: {field}: {detail}")
        self.code = code
        self.field = field
        self.detail = detail


_METRIC_SUFFIXES: Final = (
    "_unavailable_reason",
    "_expected_count",
    "_invalid_count",
    "_missing_count",
    "_valid_count",
    "_std_valid",
    "_coverage",
    "_mean",
    "_std",
)
_REQUIRED_METRIC_SUFFIXES: Final = frozenset(_METRIC_SUFFIXES)


def _fail(code: str, field: str, detail: str) -> Never:
    raise AggregationContractError(code=code, field=field, detail=detail)


def _fold_metrics(fold: FoldResult, metrics_key: str) -> FoldMetrics:
    metrics = fold.get(metrics_key)
    match metrics:
        case None:
            return {}
        case Mapping():
            return metrics
        case unreachable:
            assert_never(unreachable)


def _is_metric_candidate(value: MetricInputValue) -> bool:
    match value:
        case bool() | np.bool_():
            return False
        case int() | float() | np.integer() | np.floating() | numbers.Real():
            return True
        case str() | list() | dict() | None:
            return False
        case _:
            return False


def _finite_metric(value: MetricInputValue) -> float | None:
    match value:
        case bool() | np.bool_():
            return None
        case int() | float() | np.integer() | np.floating() | numbers.Real():
            numeric = float(value)
            return numeric if math.isfinite(numeric) else None
        case str() | list() | dict() | None:
            return None
        case _:
            return None


def _metric_names(folds: Sequence[FoldResult], metrics_key: str) -> list[str]:
    names: set[str] = set()
    for fold in folds:
        for name, value in _fold_metrics(fold, metrics_key).items():
            if _is_metric_candidate(value):
                names.add(name)
    return sorted(names)


def _metric_family(
    folds: Sequence[FoldResult],
    metrics_key: str,
    metric_name: str,
) -> CvAggregate:
    values: list[float] = []
    invalid_count = 0
    missing_count = 0
    for fold in folds:
        metrics = _fold_metrics(fold, metrics_key)
        if metric_name not in metrics:
            missing_count += 1
            continue
        value = _finite_metric(metrics[metric_name])
        if value is None:
            invalid_count += 1
        else:
            values.append(value)

    valid_count = len(values)
    expected_count = len(folds)
    mean = sum(values) / valid_count if values else None
    std_valid = valid_count >= 2
    std = None
    if std_valid and mean is not None:
        variance = sum((value - mean) ** 2 for value in values) / valid_count
        std = math.sqrt(variance)
    reason = None
    if valid_count == 0:
        reason = "no_valid_fold_values"
    elif not std_valid:
        reason = "insufficient_valid_folds_for_dispersion"

    coverage = valid_count / expected_count if expected_count else 0.0
    return {
        f"{metric_name}_mean": mean,
        f"{metric_name}_std": std,
        f"{metric_name}_valid_count": valid_count,
        f"{metric_name}_invalid_count": invalid_count,
        f"{metric_name}_missing_count": missing_count,
        f"{metric_name}_expected_count": expected_count,
        f"{metric_name}_coverage": coverage,
        f"{metric_name}_std_valid": std_valid,
        f"{metric_name}_unavailable_reason": reason,
    }


def aggregate_scalar_fold_metrics(
    fold_results: Sequence[FoldResult],
    *,
    metrics_key: str = "metrics",
) -> CvAggregate:
    """Aggregate scalar fold metrics into deterministic flat families."""
    dispersion: dict[str, JsonValue] = {
        "statistic": "population_standard_deviation",
        "ddof": 0,
        "unit": "fold_scores",
        "interpretation": "fold-score population dispersion; not standard error or confidence interval",
    }
    aggregate: CvAggregate = {
        "cv_aggregate_schema_version": CV_AGGREGATE_SCHEMA_VERSION,
        "cv_dispersion_definition": dispersion,
    }
    for metric_name in _metric_names(fold_results, metrics_key):
        aggregate.update(_metric_family(fold_results, metrics_key, metric_name))
    return aggregate


def _metric_key(key: str) -> tuple[str, str] | None:
    for suffix in _METRIC_SUFFIXES:
        if key.endswith(suffix) and len(key) > len(suffix):
            return key[: -len(suffix)], suffix
    return None


def _finite_number(value: JsonValue, field: str, *, nullable: bool) -> float | None:
    match value:
        case None if nullable:
            return None
        case bool():
            _fail("boolean_metric", field, "boolean is not numeric")
        case int() | float():
            numeric = float(value)
            if math.isnan(numeric):
                _fail("nan", field, "NaN is unavailable, not a metric")
            if math.isinf(numeric):
                _fail("inf", field, "Infinity is unavailable, not a metric")
            return numeric
        case dict() | list():
            _fail("nested_metric_payload", field, "metrics must be flat scalar fields")
        case _:
            _fail("invalid_metric", field, "expected finite number")


def _count(value: JsonValue, field: str) -> int:
    match value:
        case bool():
            _fail("boolean_metric", field, "boolean is not a count")
        case int() if value >= 0:
            return value
        case _:
            _fail("invalid_count", field, "expected non-negative integer")


def _validate_metric_family(aggregate: Mapping[str, JsonValue], name: str) -> None:
    mean = _finite_number(aggregate[f"{name}_mean"], f"{name}_mean", nullable=True)
    std = _finite_number(aggregate[f"{name}_std"], f"{name}_std", nullable=True)
    valid = _count(aggregate[f"{name}_valid_count"], f"{name}_valid_count")
    invalid = _count(aggregate[f"{name}_invalid_count"], f"{name}_invalid_count")
    missing = _count(aggregate[f"{name}_missing_count"], f"{name}_missing_count")
    expected = _count(aggregate[f"{name}_expected_count"], f"{name}_expected_count")
    coverage = _finite_number(aggregate[f"{name}_coverage"], f"{name}_coverage", nullable=False)
    std_valid = aggregate[f"{name}_std_valid"]
    reason = aggregate[f"{name}_unavailable_reason"]
    if not isinstance(std_valid, bool):
        _fail("invalid_type", f"{name}_std_valid", "expected boolean")
    if valid + invalid + missing != expected:
        _fail("inconsistent_counts", name, "counts must sum to expected_count")
    expected_coverage = valid / expected if expected else 0.0
    if coverage is None or not math.isclose(coverage, expected_coverage):
        _fail("inconsistent_coverage", name, "coverage does not match counts")
    if (mean is None) != (valid == 0):
        _fail("inconsistent_mean", name, "mean availability does not match valid_count")
    if std_valid != (valid >= 2) or (std is None) == std_valid:
        _fail("inconsistent_std", name, "std availability does not match valid_count")
    if (reason is None) != std_valid or (reason is not None and not isinstance(reason, str)):
        _fail("invalid_unavailable_reason", name, "reason must match std availability")


def parse_cv_aggregate(value: JsonValue | None) -> CvAggregate | None:
    """Parse and validate a flat scalar metric-family aggregate."""
    match value:
        case None:
            return None
        case Mapping():
            aggregate = dict(value)
        case _:
            _fail("invalid_type", "cv_aggregate", "expected object or null")
    version = aggregate.get("cv_aggregate_schema_version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != CV_AGGREGATE_SCHEMA_VERSION
    ):
        _fail("unsupported_schema_version", "cv_aggregate_schema_version", str(version))
    dispersion = aggregate.get("cv_dispersion_definition")
    if not isinstance(dispersion, dict):
        _fail("invalid_dispersion_definition", "cv_dispersion_definition", "expected object")
    ddof = dispersion.get("ddof")
    if isinstance(ddof, bool) or not isinstance(ddof, int):
        _fail("invalid_dispersion_definition", "cv_dispersion_definition.ddof", "expected integer")
    if dispersion != CV_DISPERSION_DEFINITION:
        _fail("invalid_dispersion_definition", "cv_dispersion_definition", "unexpected definition")
    families: dict[str, set[str]] = {}
    for key in aggregate:
        if key in {"cv_aggregate_schema_version", "cv_dispersion_definition"}:
            continue
        metric_key = _metric_key(key)
        if metric_key is None:
            _fail("additional_fields", "cv_aggregate", key)
        name, suffix = metric_key
        families.setdefault(name, set()).add(suffix)
    for name, suffixes in families.items():
        missing = _REQUIRED_METRIC_SUFFIXES - suffixes
        if missing:
            _fail("missing_sibling_fields", name, ",".join(sorted(missing)))
        _validate_metric_family(aggregate, name)
    return aggregate
