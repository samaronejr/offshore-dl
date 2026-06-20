from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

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


def metric(data: JsonMapping, key: str) -> float | None:
    value = data.get(key)
    return float(value) if isinstance(value, int | float) else None


def _aggregate_stat(values: JsonMapping | None, key: str) -> float | None:
    return metric(values, key) if values is not None else None


def _required_number(data: JsonMapping, keys: tuple[str, ...]) -> float:
    current: JsonValue = dict(data)
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            raise DecisionInputError(f"missing required A0 key: {'.'.join(keys)}")
        current = current[key]
    if not isinstance(current, int | float):
        raise DecisionInputError(
            f"required numeric A0 key is not numeric: {'.'.join(keys)}"
        )
    return float(current)


def load_a0_comparator(path: str | Path) -> A0Comparator:
    data = load_json_object(path)
    return A0Comparator(
        f1_mean=_required_number(data, ("aggregate", "f1_macro", "mean")),
        f1_std=_required_number(data, ("aggregate", "f1_macro", "std")),
        f1_median=_required_number(data, ("aggregate", "f1_macro", "median")),
        auc_pr_mean=_required_number(data, ("aggregate", "auc_pr", "mean")),
        normal_hydrate_mean=_required_number(
            data, ("normal_hydrate_errors", "mean")
        ),
        baseline_cv_f1_macro_mean=_required_number(
            data, ("baseline", "cv_f1_macro_mean")
        ),
    )


def source_metrics(source: JsonMapping) -> JsonObject:
    test_metrics = mapping(source.get("test_metrics")) or {}
    accuracy = metric(test_metrics, "accuracy")
    auc_pr = metric(test_metrics, "auc_pr")
    f1_macro = metric(test_metrics, "f1_macro")
    f1_weighted = metric(test_metrics, "f1_weighted")
    return {
        "accuracy": accuracy
        if accuracy is not None
        else aggregate_metric(source, "accuracy"),
        "auc_pr": auc_pr if auc_pr is not None else aggregate_metric(source, "auc_pr"),
        "edr": metric(test_metrics, "edr"),
        "f1_macro": f1_macro
        if f1_macro is not None
        else aggregate_metric(source, "f1_macro"),
        "f1_weighted": f1_weighted
        if f1_weighted is not None
        else aggregate_metric(source, "f1_weighted"),
    }


def source_cv_aggregate(source: JsonMapping) -> JsonObject:
    cv = mapping(source.get("cv_aggregate")) or {}
    aggregate = mapping(source.get("aggregate")) or {}
    accuracy = mapping(aggregate.get("accuracy"))
    auc_pr = mapping(aggregate.get("auc_pr"))
    f1_macro = mapping(aggregate.get("f1_macro"))
    f1_weighted = mapping(aggregate.get("f1_weighted"))
    accuracy_mean = metric(cv, "accuracy_mean")
    accuracy_std = metric(cv, "accuracy_std")
    auc_pr_mean = metric(cv, "auc_pr_mean")
    auc_pr_std = metric(cv, "auc_pr_std")
    f1_macro_mean = metric(cv, "f1_macro_mean")
    f1_macro_std = metric(cv, "f1_macro_std")
    f1_weighted_mean = metric(cv, "f1_weighted_mean")
    f1_weighted_std = metric(cv, "f1_weighted_std")
    return {
        "accuracy_mean": accuracy_mean
        if accuracy_mean is not None
        else _aggregate_stat(accuracy, "mean"),
        "accuracy_std": accuracy_std
        if accuracy_std is not None
        else _aggregate_stat(accuracy, "std"),
        "auc_pr_mean": auc_pr_mean
        if auc_pr_mean is not None
        else _aggregate_stat(auc_pr, "mean"),
        "auc_pr_std": auc_pr_std
        if auc_pr_std is not None
        else _aggregate_stat(auc_pr, "std"),
        "f1_macro_mean": f1_macro_mean
        if f1_macro_mean is not None
        else _aggregate_stat(f1_macro, "mean"),
        "f1_macro_std": f1_macro_std
        if f1_macro_std is not None
        else _aggregate_stat(f1_macro, "std"),
        "f1_weighted_mean": f1_weighted_mean
        if f1_weighted_mean is not None
        else _aggregate_stat(f1_weighted, "mean"),
        "f1_weighted_std": f1_weighted_std
        if f1_weighted_std is not None
        else _aggregate_stat(f1_weighted, "std"),
    }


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
    value = nh.get("bidirectional_errors", nh.get("mean"))
    return float(value) if isinstance(value, int | float) else None


def source_per_class(source: JsonMapping) -> list[JsonObject]:
    test_metrics = mapping(source.get("test_metrics"))
    if test_metrics is None or test_metrics.get("confusion_matrix") is None:
        return []
    rows = per_class_from_confusion(dict(test_metrics))
    return [dict(row) for row in rows]


def aggregate_metric(report: JsonMapping, metric_name: str) -> float | None:
    aggregate = mapping(report.get("aggregate"))
    values = mapping(aggregate.get(metric_name)) if aggregate is not None else None
    return metric(values, "mean") if values is not None else None


def seed_f1_values(report: JsonMapping) -> list[float]:
    seeds = report.get("seeds")
    if not isinstance(seeds, list):
        return []
    values: list[float] = []
    for row in seeds:
        row_mapping = mapping(row) if isinstance(row, dict) else None
        metrics = mapping(row_mapping.get("test_metrics")) if row_mapping else None
        f1 = metric(metrics, "f1_macro") if metrics is not None else None
        if row_mapping is not None and row_mapping.get("status") != "invalid" and f1:
            values.append(f1)
    return values
