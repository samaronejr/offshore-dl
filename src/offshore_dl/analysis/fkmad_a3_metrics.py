from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from offshore_dl.analysis.fkmad_a1_common import (
    DecisionInputError,
    JsonMapping,
    JsonObject,
    JsonValue,
    load_json_object,
)
from offshore_dl.analysis.fkmad_confirmatory_evidence import (
    normal_hydrate_errors,
    per_class_from_confusion,
)
from offshore_dl.evaluation.aggregation import (
    AggregationContractError,
    MetricAvailability,
    MetricUnavailableContractError,
    parse_cv_aggregate,
    read_cv_metric,
    read_direct_metric,
)


@dataclass(frozen=True, slots=True)
class A0Comparator:
    f1_mean: float
    f1_std: float
    f1_median: float
    auc_pr_mean: float
    normal_hydrate_mean: float
    baseline_cv_f1_macro_mean: float

    @property
    def promotion_floor_f1_macro(self) -> float:
        return self.f1_mean + 2 * self.f1_std


def mapping(value: JsonValue | None) -> JsonMapping | None:
    return value if isinstance(value, Mapping) else None


def _required(result: MetricAvailability, field: str) -> float:
    if not result.available or result.value is None:
        raise DecisionInputError(
            f"required A0 metric is unavailable: {field}:{result.unavailable_reason}"
        )
    return result.value


def load_a0_comparator(path: str | Path) -> A0Comparator:
    data = load_json_object(path)
    aggregate = data.get("aggregate")
    baseline_cv = data.get("baseline_cv_aggregate")
    normal_hydrate = mapping(data.get("normal_hydrate_errors"))
    return A0Comparator(
        f1_mean=_required(read_cv_metric(aggregate, "f1_macro"), "f1_macro_mean"),
        f1_std=_required(
            read_cv_metric(aggregate, "f1_macro", statistic="std"),
            "f1_macro_std",
        ),
        f1_median=_required(
            read_direct_metric(data, "f1_macro_median"), "f1_macro_median"
        ),
        auc_pr_mean=_required(read_cv_metric(aggregate, "auc_pr"), "auc_pr_mean"),
        normal_hydrate_mean=_required(
            read_direct_metric(normal_hydrate, "mean"),
            "normal_hydrate_errors.mean",
        ),
        baseline_cv_f1_macro_mean=_required(
            read_cv_metric(baseline_cv, "f1_macro"),
            "baseline_cv_f1_macro_mean",
        ),
    )


def source_metrics(source: JsonMapping) -> JsonObject:
    test_metrics = mapping(source.get("test_metrics")) or {}
    metrics: JsonObject = {}
    for name in ("accuracy", "auc_pr", "edr", "f1_macro", "f1_weighted"):
        result = read_direct_metric(test_metrics, name)
        metrics[name] = result.value
        metrics[f"{name}_valid"] = result.available
        metrics[f"{name}_unavailable_reason"] = result.unavailable_reason
    return metrics


def source_cv_aggregate_state(
    source: JsonMapping,
    *,
    field: Literal["aggregate", "cv_aggregate"] = "cv_aggregate",
) -> tuple[JsonObject, str | None]:
    try:
        parsed = parse_cv_aggregate(source.get(field))
    except (AggregationContractError, MetricUnavailableContractError) as error:
        return {}, f"{error.code}:{error.field}"
    if parsed is None:
        return {}, f"missing_{field}"
    return dict(parsed), None


def source_cv_aggregate(source: JsonMapping) -> JsonObject:
    aggregate, _ = source_cv_aggregate_state(source)
    return aggregate


def source_normal_hydrate(source: JsonMapping) -> JsonObject | None:
    direct = mapping(source.get("normal_hydrate_errors"))
    if direct is not None:
        return dict(direct)
    test_metrics = mapping(source.get("test_metrics"))
    if test_metrics is None:
        return None
    derived = normal_hydrate_errors(dict(test_metrics))
    if derived.get("bidirectional_errors") is None:
        return None
    return derived


def normal_hydrate_value(nh: JsonMapping | None) -> float | None:
    if nh is None:
        return None
    key = "bidirectional_errors" if "bidirectional_errors" in nh else "mean"
    return read_direct_metric(nh, key).value


def source_per_class(source: JsonMapping) -> list[JsonObject]:
    test_metrics = mapping(source.get("test_metrics"))
    if test_metrics is None or test_metrics.get("confusion_matrix") is None:
        return []
    rows = per_class_from_confusion(dict(test_metrics))
    return [dict(row) for row in rows]


def aggregate_metric(report: JsonMapping, metric_name: str) -> float | None:
    return read_cv_metric(report.get("aggregate"), metric_name).value


def seed_f1_values(report: JsonMapping) -> list[float]:
    seeds = report.get("seeds")
    if not isinstance(seeds, list):
        return []
    values: list[float] = []
    for row in seeds:
        row_mapping = mapping(row) if isinstance(row, dict) else None
        metrics = mapping(row_mapping.get("test_metrics")) if row_mapping else None
        f1 = (
            read_direct_metric(metrics, "f1_macro").value
            if metrics is not None
            else None
        )
        if row_mapping is not None and row_mapping.get("status") != "invalid" and f1 is not None:
            values.append(f1)
    return values
