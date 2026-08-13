from __future__ import annotations

import math
from typing import Literal, TypedDict

from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.training.hpo_result_schema import ResultContractError


class RandomForestKwargs(TypedDict):
    n_estimators: int
    max_depth: int | None
    min_samples_split: int
    min_samples_leaf: int
    max_features: Literal["sqrt", "log2"] | int | float | None
    class_weight: Literal["balanced", "balanced_subsample"] | None
    n_jobs: int | None
    random_state: int | None


def _required_random_forest_int(payload: JsonObject, name: str) -> int:
    value = payload.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ResultContractError(
            "invalid_random_forest_parameter",
            f"model.architecture.{name}",
            "expected integer",
        )
    return value


def _optional_random_forest_int(payload: JsonObject, name: str) -> int | None:
    value = payload.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ResultContractError(
            "invalid_random_forest_parameter",
            f"model.architecture.{name}",
            "expected integer or null",
        )
    return value


def random_forest_kwargs(payload: JsonObject) -> RandomForestKwargs:
    max_features_value = payload.get("max_features")
    if isinstance(max_features_value, str):
        if max_features_value not in ("sqrt", "log2"):
            raise ResultContractError(
                "invalid_random_forest_parameter",
                "model.architecture.max_features",
                "expected sqrt, log2, finite number, or null",
            )
        max_features: Literal["sqrt", "log2"] | int | float | None = (
            max_features_value
        )
    elif max_features_value is None:
        max_features = None
    elif (
        isinstance(max_features_value, bool)
        or not isinstance(max_features_value, (int, float))
        or not math.isfinite(max_features_value)
    ):
        raise ResultContractError(
            "invalid_random_forest_parameter",
            "model.architecture.max_features",
            "expected sqrt, log2, finite number, or null",
        )
    else:
        max_features = max_features_value

    class_weight_value = payload.get("class_weight")
    if class_weight_value not in (None, "balanced", "balanced_subsample"):
        raise ResultContractError(
            "invalid_random_forest_parameter",
            "model.architecture.class_weight",
            "expected balanced, balanced_subsample, or null",
        )
    class_weight: Literal["balanced", "balanced_subsample"] | None = (
        class_weight_value
    )

    return {
        "n_estimators": _required_random_forest_int(payload, "n_estimators"),
        "max_depth": _optional_random_forest_int(payload, "max_depth"),
        "min_samples_split": _required_random_forest_int(
            payload, "min_samples_split"
        ),
        "min_samples_leaf": _required_random_forest_int(
            payload, "min_samples_leaf"
        ),
        "max_features": max_features,
        "class_weight": class_weight,
        "n_jobs": _optional_random_forest_int(payload, "n_jobs"),
        "random_state": _optional_random_forest_int(payload, "random_state"),
    }
