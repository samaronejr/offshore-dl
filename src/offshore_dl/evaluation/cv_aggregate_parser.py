"""Two-phase parser for canonical scalar CV aggregates."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import Final, Never, TypeAlias, final

from offshore_dl.evaluation.scalar_metric import (
    JsonValue,
    ScalarMetric,
    ScalarMetricKind,
    classify_scalar_metric,
)

CV_AGGREGATE_SCHEMA_VERSION: Final = 2
CV_DISPERSION_DEFINITION: Final[Mapping[str, JsonValue]] = {
    "statistic": "population_standard_deviation",
    "ddof": 0,
    "unit": "fold_scores",
    "interpretation": "fold-score population dispersion; not standard error or confidence interval",
}
CvAggregate: TypeAlias = dict[str, JsonValue]
CvAggregateInput: TypeAlias = JsonValue | Mapping[Hashable, JsonValue] | None


@final
class AggregationContractError(Exception):
    """Typed aggregate-boundary failure."""

    __slots__ = ("code", "field", "detail")

    def __init__(self, code: str, field: str, detail: str) -> None:
        super().__init__(f"{code}: {field}: {detail}")
        self.code = code
        self.field = field
        self.detail = detail


@final
class MetricUnavailableContractError(Exception):
    """A scalar Real exists but has no finite JSON-float representation."""

    __slots__ = ("code", "field", "detail")

    def __init__(self, code: str, field: str, detail: str) -> None:
        super().__init__(f"{code}: {field}: {detail}")
        self.code = code
        self.field = field
        self.detail = detail


CvAggregateParseState: TypeAlias = tuple[
    CvAggregate, tuple[MetricUnavailableContractError, ...]
]
_METRIC_SUFFIXES: Final = (
    "_mean",
    "_std",
    "_valid_count",
    "_invalid_count",
    "_missing_count",
    "_expected_count",
    "_coverage",
    "_std_valid",
    "_unavailable_reason",
)
_REQUIRED_METRIC_SUFFIXES: Final = frozenset(_METRIC_SUFFIXES)
_STD_UNAVAILABLE_REASONS: Final[tuple[str, str]] = (
    "no_valid_fold_values",
    "insufficient_valid_folds_for_dispersion",
)


def _fail(code: str, field: str, detail: str) -> Never:
    raise AggregationContractError(code=code, field=field, detail=detail)


def _metric_key(key: str) -> tuple[str, str] | None:
    for suffix in _METRIC_SUFFIXES:
        if key.endswith(suffix) and len(key) > len(suffix):
            return key[: -len(suffix)], suffix
    return None


def _numeric_leaf(
    value: JsonValue,
    field: str,
    *,
    nullable: bool,
) -> ScalarMetric | None:
    if value is None and nullable:
        return None
    classified = classify_scalar_metric(value)
    if classified.kind is ScalarMetricKind.BOOLEAN:
        _fail("boolean_metric", field, "boolean is not numeric")
    if classified.kind is ScalarMetricKind.NON_REAL:
        if isinstance(value, (dict, list)):
            _fail("nested_metric_payload", field, "metrics must be flat scalar fields")
        _fail("invalid_metric", field, "expected finite number")
    return classified


def _normalized_number(
    value: JsonValue,
    field: str,
    *,
    nullable: bool,
) -> tuple[float | None, MetricUnavailableContractError | None]:
    classified = _numeric_leaf(value, field, nullable=nullable)
    if classified is None:
        return None, None
    if classified.kind is ScalarMetricKind.FINITE:
        if classified.value is None:
            _fail("invalid_metric", field, "finite classifier omitted its value")
        return classified.value, None
    if classified.kind is ScalarMetricKind.NAN:
        return None, MetricUnavailableContractError("nan", field, "NaN is unavailable")
    if classified.kind is ScalarMetricKind.INFINITY:
        return None, MetricUnavailableContractError("inf", field, "Infinity is unavailable")
    if classified.kind is ScalarMetricKind.UNREPRESENTABLE:
        return None, MetricUnavailableContractError(
            "unrepresentable_metric",
            field,
            "Real is not representable as a finite JSON number",
        )
    if classified.kind is ScalarMetricKind.BOOLEAN:
        _fail("boolean_metric", field, "boolean is not numeric")
    _fail("invalid_metric", field, "expected finite number")


def _count(value: JsonValue, field: str) -> int:
    if isinstance(value, bool):
        _fail("boolean_metric", field, "boolean is not a count")
    if isinstance(value, int) and value >= 0:
        return value
    _fail("invalid_count", field, "expected non-negative integer")


def _validate_metric_family(
    aggregate: CvAggregate, name: str, observed_fold_count: int | None
) -> None:
    mean = aggregate[f"{name}_mean"]
    std = aggregate[f"{name}_std"]
    _ = _numeric_leaf(mean, f"{name}_mean", nullable=True)
    std_metric = _numeric_leaf(std, f"{name}_std", nullable=True)
    valid = _count(aggregate[f"{name}_valid_count"], f"{name}_valid_count")
    invalid = _count(aggregate[f"{name}_invalid_count"], f"{name}_invalid_count")
    missing = _count(aggregate[f"{name}_missing_count"], f"{name}_missing_count")
    expected = _count(aggregate[f"{name}_expected_count"], f"{name}_expected_count")
    coverage = aggregate[f"{name}_coverage"]
    coverage_metric = _numeric_leaf(coverage, f"{name}_coverage", nullable=False)
    std_valid = aggregate[f"{name}_std_valid"]
    reason = aggregate[f"{name}_unavailable_reason"]
    if not isinstance(std_valid, bool):
        _fail("invalid_type", f"{name}_std_valid", "expected boolean")
    if valid + invalid + missing != expected:
        _fail("inconsistent_counts", name, "counts must sum to expected_count")
    if observed_fold_count is not None and expected != observed_fold_count:
        _fail(
            "inconsistent_fold_population",
            f"{name}_expected_count",
            f"aggregate/observed={expected}/{observed_fold_count}",
        )
    expected_coverage = valid / expected if expected else 0.0
    if (
        coverage_metric is not None
        and coverage_metric.kind is ScalarMetricKind.FINITE
        and (
            coverage_metric.value is None or coverage_metric.value != expected_coverage
        )
    ):
        _fail("inconsistent_coverage", name, "coverage does not match counts")
    if (mean is None) != (valid == 0):
        _fail("inconsistent_mean", name, "mean availability does not match valid_count")
    population = valid >= 2
    if std_valid != population or (std is None) == population:
        _fail("inconsistent_std", name, "std availability does not match valid_count")
    expected_reason = None if population else _STD_UNAVAILABLE_REASONS[valid]
    if reason != expected_reason:
        _fail("invalid_unavailable_reason", name, "reason is not canonical for valid_count")
    if (
        std_metric is not None
        and std_metric.kind is ScalarMetricKind.FINITE
        and std_metric.value is not None
        and std_metric.value < 0
    ):
        _fail("negative_std", f"{name}_std", "population std must be non-negative")


def _normalized_metric_family(
    aggregate: CvAggregate,
    name: str,
) -> tuple[CvAggregate, tuple[MetricUnavailableContractError, ...]]:
    family: CvAggregate = {}
    errors: list[MetricUnavailableContractError] = []
    for suffix in _METRIC_SUFFIXES:
        key = f"{name}{suffix}"
        if suffix in {"_mean", "_std", "_coverage"}:
            numeric, error = _normalized_number(
                aggregate[key], key, nullable=suffix != "_coverage"
            )
            family[key] = numeric
            if error is not None:
                errors.append(error)
        else:
            family[key] = aggregate[key]
    return family, tuple(errors)


def parse_cv_aggregate_state(
    value: CvAggregateInput,
    *,
    observed_fold_count: int | None = None,
) -> CvAggregateParseState | None:
    """Parse all structure before retaining unavailable numeric field metadata."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        _fail("invalid_type", "cv_aggregate", "expected object or null")
    source: CvAggregate = {}
    for key, item in value.items():
        if not isinstance(key, str):
            _fail("invalid_type", "cv_aggregate", "expected string keys")
        source[key] = item
    version = source.get("cv_aggregate_schema_version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != CV_AGGREGATE_SCHEMA_VERSION
    ):
        _fail("unsupported_schema_version", "cv_aggregate_schema_version", str(version))
    dispersion = source.get("cv_dispersion_definition")
    if not isinstance(dispersion, dict):
        _fail("invalid_dispersion_definition", "cv_dispersion_definition", "expected object")
    ddof = dispersion.get("ddof")
    if isinstance(ddof, bool) or not isinstance(ddof, int):
        _fail("invalid_dispersion_definition", "cv_dispersion_definition.ddof", "expected integer")
    if dispersion != CV_DISPERSION_DEFINITION:
        _fail("invalid_dispersion_definition", "cv_dispersion_definition", "unexpected definition")
    families: dict[str, set[str]] = {}
    for key in sorted(source):
        if key in {"cv_aggregate_schema_version", "cv_dispersion_definition"}:
            continue
        metric_key = _metric_key(key)
        if metric_key is None:
            _fail("additional_fields", "cv_aggregate", key)
        name, suffix = metric_key
        families.setdefault(name, set()).add(suffix)
    for name in sorted(families):
        missing = _REQUIRED_METRIC_SUFFIXES - families[name]
        if missing:
            _fail("missing_sibling_fields", name, ",".join(sorted(missing)))
        _validate_metric_family(source, name, observed_fold_count)
    parsed: CvAggregate = {
        "cv_aggregate_schema_version": CV_AGGREGATE_SCHEMA_VERSION,
        "cv_dispersion_definition": dict(CV_DISPERSION_DEFINITION),
    }
    unavailable: list[MetricUnavailableContractError] = []
    for name in sorted(families):
        family, errors = _normalized_metric_family(source, name)
        if errors:
            unavailable.extend(errors)
        else:
            parsed.update(family)
    return parsed, tuple(unavailable)


def parse_cv_aggregate(
    value: CvAggregateInput, *, observed_fold_count: int | None = None
) -> CvAggregate | None:
    """Parse and validate a flat scalar metric-family aggregate."""
    state = parse_cv_aggregate_state(value, observed_fold_count=observed_fold_count)
    if state is None:
        return None
    aggregate, unavailable = state
    if unavailable:
        error = unavailable[0]
        if error.code in {"nan", "inf"}:
            _fail(error.code, error.field, error.detail)
        raise error
    return aggregate
