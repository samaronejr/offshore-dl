"""Typed scalar fold aggregation with explicit metric availability."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias, assert_never

from offshore_dl.evaluation.cv_aggregate_parser import (
    CV_AGGREGATE_SCHEMA_VERSION as CV_AGGREGATE_SCHEMA_VERSION,
    CV_DISPERSION_DEFINITION as CV_DISPERSION_DEFINITION,
    AggregationContractError as AggregationContractError,
    CvAggregate as CvAggregate,
    CvAggregateParseState as CvAggregateParseState,
    MetricUnavailableContractError as MetricUnavailableContractError,
    parse_cv_aggregate as parse_cv_aggregate,
    parse_cv_aggregate_state as parse_cv_aggregate_state,
)

from offshore_dl.evaluation.scalar_metric import (
    JsonValue as JsonValue,
    MetricInputValue as MetricInputValue,
    finite_json_float,
    is_scalar_metric_candidate,
    stable_scalar_summary,
)

FoldMetrics: TypeAlias = Mapping[str, MetricInputValue]
FoldMetricContainer: TypeAlias = FoldMetrics | None
FoldResult: TypeAlias = Mapping[str, FoldMetricContainer]


def _fold_metrics(fold: FoldResult, metrics_key: str) -> FoldMetrics:
    metrics = fold.get(metrics_key)
    match metrics:
        case None:
            return {}
        case Mapping():
            return metrics
        case unreachable:
            assert_never(unreachable)


def _metric_names(folds: Sequence[FoldResult], metrics_key: str) -> list[str]:
    names: set[str] = set()
    for fold in folds:
        for name, value in _fold_metrics(fold, metrics_key).items():
            if is_scalar_metric_candidate(value):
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
        value = finite_json_float(metrics[metric_name])
        if value is None:
            invalid_count += 1
        else:
            values.append(value)

    valid_count = len(values)
    expected_count = len(folds)
    summary = stable_scalar_summary(values)
    mean = summary.mean
    std = summary.std
    std_valid = std is not None
    reason = summary.unavailable_reason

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
    dispersion: dict[str, JsonValue] = dict(CV_DISPERSION_DEFINITION)
    aggregate: CvAggregate = {
        "cv_aggregate_schema_version": CV_AGGREGATE_SCHEMA_VERSION,
        "cv_dispersion_definition": dispersion,
    }
    for metric_name in _metric_names(fold_results, metrics_key):
        aggregate.update(_metric_family(fold_results, metrics_key, metric_name))
    return aggregate
