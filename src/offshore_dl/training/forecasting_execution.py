"""Leakage-safe execution for governed generic forecasting runs."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sized
from typing import Protocol, TypeGuard, cast

import numpy as np
from numpy.typing import NDArray

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.evaluation.aggregation import (
    direct_metric_summary,
    format_metric,
    read_cv_metric,
)
from offshore_dl.evaluation.cv import (
    GroupedExpandingWindowCV,
    GroupedTemporalHoldoutSplitter,
)
from offshore_dl.evaluation.scalar_metric import parse_metric_json_object
from offshore_dl.training.experiment import NestedRunResult
from offshore_dl.utils.serialization import SerializableInput


_FORECAST_METRICS = ("mae", "rmse", "mase", "r2", "r2_prod")


class _NestedForecastingRunner(Protocol):
    @property
    def dataset(self) -> Sized: ...

    @property
    def cv_strategy(self) -> object: ...

    def run_nested(
        self,
        train_pool: NDArray[np.int64],
        test_indices: NDArray[np.int64],
        *,
        use_mlflow: bool,
    ) -> NestedRunResult: ...


class _GroupedForecastingCv(Protocol):
    @property
    def groups(self) -> NDArray[np.generic]: ...

    @property
    def gap(self) -> int: ...


class _GroupedForecastingHoldout(Protocol):
    def split(
        self,
        n_samples: int,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]: ...


def _is_object_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _is_string_object_dict(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def _is_object_mapping(value: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(value, Mapping)


def _is_grouped_forecasting_cv(
    value: object,
) -> TypeGuard[_GroupedForecastingCv]:
    return isinstance(value, GroupedExpandingWindowCV)


def _split_grouped_forecasting_holdout(
    holdout: _GroupedForecastingHoldout,
    sample_count: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    return holdout.split(sample_count)


def _canonical_cv_metrics(result: NestedRunResult) -> None:
    folds = result["cv_fold_results"]
    if not _is_object_list(folds):
        raise FeatureSchemaContractError(
            "invalid_forecasting_result",
            "generic_cli.cv_fold_results",
            "nested forecasting must return a fold list",
        )
    for fold in folds:
        if not _is_string_object_dict(fold):
            raise FeatureSchemaContractError(
                "invalid_forecasting_result",
                "generic_cli.cv_fold_results",
                "nested forecasting folds must be mappings",
            )
        metrics = fold.get("metrics")
        if not _is_string_object_dict(metrics):
            raise FeatureSchemaContractError(
                "invalid_forecasting_result",
                "generic_cli.cv_fold_results.metrics",
                "nested forecasting folds must contain metric mappings",
            )
        metric_payload = parse_metric_json_object(json.dumps(metrics))
        fold["metrics"] = direct_metric_summary(metric_payload, _FORECAST_METRICS)


def run_governed_forecasting(
    runner: _NestedForecastingRunner,
    *,
    use_mlflow: bool,
) -> dict[str, SerializableInput]:
    """Run nested forecasting with the configured groups and embargo gap."""
    cv_strategy = runner.cv_strategy
    if not _is_grouped_forecasting_cv(cv_strategy):
        raise FeatureSchemaContractError(
            "invalid_forecasting_split",
            "generic_cli.cv_strategy",
            "governed forecasting requires GroupedExpandingWindowCV",
        )
    groups: NDArray[np.int64] = np.asarray(cv_strategy.groups, dtype=np.int64)
    sample_count = len(runner.dataset)
    if len(groups) != sample_count:
        raise FeatureSchemaContractError(
            "invalid_forecasting_split",
            "generic_cli.groups",
            f"group count {len(groups)} differs from {sample_count} samples",
        )
    raw_holdout = GroupedTemporalHoldoutSplitter(
        test_ratio=0.2,
        groups=groups,
        gap=cv_strategy.gap,
    )
    raw_train_pool, raw_test_indices = _split_grouped_forecasting_holdout(
        raw_holdout,
        sample_count,
    )
    train_pool: NDArray[np.int64] = np.asarray(raw_train_pool, dtype=np.int64)
    test_indices: NDArray[np.int64] = np.asarray(raw_test_indices, dtype=np.int64)
    if train_pool.size == 0 or test_indices.size == 0:
        raise FeatureSchemaContractError(
            "invalid_forecasting_split",
            "generic_cli.outer_holdout",
            "grouped temporal holdout must yield nonempty train and test sets",
        )
    if np.intersect1d(train_pool, test_indices).size:
        raise FeatureSchemaContractError(
            "invalid_forecasting_split",
            "generic_cli.outer_holdout",
            "grouped temporal train and held-out indices overlap",
        )
    result = runner.run_nested(
        train_pool=train_pool,
        test_indices=test_indices,
        use_mlflow=use_mlflow,
    )
    _canonical_cv_metrics(result)
    payload = cast(dict[str, SerializableInput], dict(result))
    payload["status"] = "ok"
    return payload


def summarize_experiment_result(
    result: Mapping[str, SerializableInput],
) -> tuple[SerializableInput, tuple[str, ...], bool, tuple[str, ...]]:
    fold_count = result.get("n_folds", result.get("n_cv_folds", 0))
    aggregate = parse_metric_json_object(
        json.dumps(result.get("aggregate", result.get("cv_aggregate", {})))
    )
    metric_lines: list[str] = []
    for key in sorted(aggregate):
        if not key.endswith("_mean"):
            continue
        metric_name = key.removesuffix("_mean")
        mean_text = format_metric(read_cv_metric(aggregate, metric_name))
        std_text = format_metric(
            read_cv_metric(aggregate, metric_name, statistic="std")
        )
        metric_lines.append(f"    {metric_name}: {mean_text} ± {std_text}")

    cost: object = result.get("cost")
    has_cost = _is_object_mapping(cost) and bool(cost)
    cost_lines: list[str] = []
    if _is_object_mapping(cost):
        for key, value in sorted(cost.items()):
            if isinstance(key, str) and isinstance(value, (int, float)):
                cost_lines.append(f"    {key}: {value:.4f}")
    return fold_count, tuple(metric_lines), has_cost, tuple(cost_lines)
