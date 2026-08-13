from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias, TypeGuard, final

from offshore_dl.evaluation.cv_aggregate_parser import (
    CV_AGGREGATE_SCHEMA_VERSION as CV_AGGREGATE_SCHEMA_VERSION,
    CV_DISPERSION_DEFINITION as CV_DISPERSION_DEFINITION,
    AggregationContractError as AggregationContractError,
    CvAggregate as CvAggregate,
    CvAggregateInput as CvAggregateInput,
    CvAggregateParseState as CvAggregateParseState,
    MetricUnavailableContractError as MetricUnavailableContractError,
    parse_cv_aggregate as parse_cv_aggregate,
    parse_cv_aggregate_state as parse_cv_aggregate_state,
)

from offshore_dl.evaluation.scalar_metric import (
    JsonValue as JsonValue,
    MetricContainerInput as MetricContainerInput,
    MetricInputValue as MetricInputValue,
    ScalarMetricKind,
    classify_scalar_metric,
    finite_json_float,
    is_scalar_metric_candidate,
    stable_scalar_summary,
)

FoldMetrics: TypeAlias = Mapping[str, MetricContainerInput]
FoldMetricContainer: TypeAlias = FoldMetrics | None
FoldResult: TypeAlias = Mapping[str, MetricContainerInput]
DirectMetricInput: TypeAlias = Mapping[str, MetricContainerInput] | None
MetricStatistic: TypeAlias = Literal["mean", "std"]
FORECASTING_METRIC_NAMES: Final[tuple[str, ...]] = (
    "mae",
    "rmse",
    "mase",
    "r2",
    "r2_prod",
)


@final
@dataclass(frozen=True, slots=True)
class MetricAvailability:
    value: float | None
    unavailable_reason: str | None

    @property
    def available(self) -> bool:
        return self.value is not None and self.unavailable_reason is None


def _unavailable(reason: str) -> MetricAvailability:
    return MetricAvailability(value=None, unavailable_reason=reason)


def _classified_metric(value: MetricContainerInput) -> MetricAvailability:
    if value is None:
        return _unavailable("null_metric")
    classified = classify_scalar_metric(value)
    if classified.kind is ScalarMetricKind.FINITE:
        if classified.value is None:
            return _unavailable("invalid_metric")
        return MetricAvailability(classified.value, None)
    if classified.kind is ScalarMetricKind.BOOLEAN:
        return _unavailable("boolean_metric")
    if classified.kind is ScalarMetricKind.NON_REAL:
        if isinstance(value, (dict, list)):
            return _unavailable("nested_metric_payload")
        return _unavailable("invalid_metric")
    if classified.kind is ScalarMetricKind.NAN:
        return _unavailable("nan")
    if classified.kind is ScalarMetricKind.UNREPRESENTABLE:
        return _unavailable("unrepresentable_metric")
    return _unavailable("inf")


def read_direct_metric(
    metrics: DirectMetricInput,
    metric_name: str,
    *,
    require_validity_flag: bool = False,
) -> MetricAvailability:
    if metrics is None:
        return _unavailable("missing_metric_container")
    if metric_name not in metrics:
        return _unavailable("missing_metric")

    value = metrics[metric_name]
    valid_key = f"{metric_name}_valid"
    reason_key = f"{metric_name}_unavailable_reason"
    valid = metrics.get(valid_key)
    reason = metrics.get(reason_key)
    requires_validity = require_validity_flag or metric_name == "auc_pr"
    if requires_validity and valid_key not in metrics:
        return _unavailable("missing_validity_flag")
    if valid_key in metrics:
        if not isinstance(valid, bool):
            return _unavailable("invalid_validity_flag")
        if not valid:
            if not isinstance(reason, str) or not reason.strip():
                return _unavailable("missing_unavailable_reason")
            if value is not None:
                return _unavailable("inconsistent_metric_validity")
            return _unavailable(reason)
        if reason is not None:
            return _unavailable("inconsistent_metric_validity")
    elif reason_key in metrics and reason is not None:
        return _unavailable("orphan_unavailable_reason")

    return _classified_metric(value)


def _contract_reason(error: AggregationContractError) -> str:
    return f"{error.code}:{error.field}"


def _is_family_counts(fields: tuple[JsonValue | None, ...]) -> TypeGuard[tuple[int, int, int, int]]:
    return len(fields) == 4 and all(not isinstance(value, bool) and isinstance(value, int) for value in fields)


def _family_counts(aggregate: CvAggregate, metric_name: str) -> tuple[int, int, int, int] | None:
    fields = tuple(
        aggregate.get(f"{metric_name}_{suffix}_count")
        for suffix in ("valid", "invalid", "missing", "expected")
    )
    if not _is_family_counts(fields):
        return None
    valid, invalid, missing, expected = fields
    return valid, invalid, missing, expected


def read_cv_metric(
    aggregate: CvAggregateInput,
    metric_name: str,
    *,
    statistic: MetricStatistic = "mean",
    observed_fold_count: int | None = None,
) -> MetricAvailability:
    try:
        state = parse_cv_aggregate_state(
            aggregate,
            observed_fold_count=observed_fold_count,
        )
    except AggregationContractError as error:
        return _unavailable(_contract_reason(error))
    if state is None:
        return _unavailable("missing_cv_aggregate")

    parsed, numeric_errors = state
    if metric_name == "auc_pr":
        validity = read_cv_metric(
            parsed,
            "auc_pr_valid",
            observed_fold_count=observed_fold_count,
        )
        if not validity.available:
            reason = validity.unavailable_reason or "metric_unavailable"
            return _unavailable(f"auc_pr_validity:{reason}")
        if validity.value != 1.0:
            return _unavailable("auc_pr_validity:not_authoritative")

    prefix = f"{metric_name}_"
    target_errors = [error for error in numeric_errors if error.field.startswith(prefix)]
    if target_errors:
        return _unavailable(target_errors[0].code)
    mean_key = f"{metric_name}_mean"
    if mean_key not in parsed:
        return _unavailable("missing_metric_family")

    counts = _family_counts(parsed, metric_name)
    if counts is None:
        return _unavailable("invalid_metric_family_counts")
    valid, invalid, missing, expected = counts
    coverage = finite_json_float(parsed.get(f"{metric_name}_coverage"))
    if expected == 0:
        return _unavailable("no_expected_values")
    if invalid:
        return _unavailable(f"invalid_fold_values:{invalid}")
    if missing:
        return _unavailable(f"missing_fold_values:{missing}")
    if valid != expected or coverage != 1.0:
        return _unavailable(f"partial_coverage:{valid}/{expected}")

    if statistic == "std":
        std_valid = parsed.get(f"{metric_name}_std_valid")
        if std_valid is not True:
            reason = parsed.get(f"{metric_name}_unavailable_reason")
            if isinstance(reason, str) and reason:
                return _unavailable(reason)
            return _unavailable("std_unavailable")
    key = f"{metric_name}_{statistic}"
    if key not in parsed:
        return _unavailable("missing_metric_statistic")
    return _classified_metric(parsed[key])


def format_metric(result: MetricAvailability, *, precision: int = 6) -> str:
    if result.available and result.value is not None:
        return f"{result.value:.{precision}f}"
    reason = result.unavailable_reason or "metric_unavailable"
    return f"N/A ({reason})"


def format_direct_metrics(
    metrics: DirectMetricInput,
    metric_names: Sequence[str],
    *, precision: int = 6,
) -> str:
    return ", ".join(
        f"{name}={format_metric(read_direct_metric(metrics, name), precision=precision)}"
        for name in metric_names
    )


def direct_metric_summary(metrics: DirectMetricInput, metric_names: Sequence[str]) -> dict[str, JsonValue]:
    summary: dict[str, JsonValue] = {}
    for name in metric_names:
        result = read_direct_metric(metrics, name)
        summary[name] = result.value
        summary[f"{name}_valid"] = result.available
        summary[f"{name}_unavailable_reason"] = result.unavailable_reason
    return summary


def format_cv_metrics(
    aggregate: CvAggregateInput,
    metric_names: Sequence[str],
    *, statistic: MetricStatistic = "mean",
    precision: int = 6,
) -> str:
    return ", ".join(
        f"{name}_{statistic}={format_metric(read_cv_metric(aggregate, name, statistic=statistic), precision=precision)}"
        for name in metric_names
    )


def fold_metrics(fold: FoldResult, metrics_key: str = "metrics") -> FoldMetrics:
    metrics = fold.get(metrics_key)
    if not isinstance(metrics, Mapping):
        return {}
    if any(not isinstance(name, str) for name in metrics):
        return {}
    return {
        name: value
        for name, value in metrics.items()
        if isinstance(name, str)
    }


def _metric_names(folds: Sequence[FoldResult], metrics_key: str) -> list[str]:
    names: set[str] = set()
    for fold in folds:
        for name, value in fold_metrics(fold, metrics_key).items():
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
        metrics = fold_metrics(fold, metrics_key)
        if metric_name == "auc_pr_valid":
            if metrics.get(metric_name) is True:
                values.append(1.0)
            else:
                missing_count += 1
            continue
        if metric_name == "auc_pr":
            result = read_direct_metric(metrics, metric_name)
            if result.available and result.value is not None:
                values.append(result.value)
            elif metric_name not in metrics:
                missing_count += 1
            else:
                invalid_count += 1
            continue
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
    metric_names: Sequence[str] | None = None,
) -> CvAggregate:
    """Aggregate scalar fold metrics into deterministic flat families."""
    dispersion: dict[str, JsonValue] = dict(CV_DISPERSION_DEFINITION)
    aggregate: CvAggregate = {
        "cv_aggregate_schema_version": CV_AGGREGATE_SCHEMA_VERSION,
        "cv_dispersion_definition": dispersion,
    }
    names = (
        _metric_names(fold_results, metrics_key)
        if metric_names is None
        else sorted(set(metric_names))
    )
    for metric_name in names:
        if metric_name == "auc_pr_valid" and "auc_pr" in names:
            continue
        aggregate.update(_metric_family(fold_results, metrics_key, metric_name))
        if metric_name == "auc_pr":
            aggregate.update(_metric_family(fold_results, metrics_key, "auc_pr_valid"))
    return aggregate
