"""Artifact payload assembly for the Ganymede LightGBM diagnostic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from offshore_dl.analysis.forecasting_repair_lightgbm import (
    DEFAULT_PARAMS,
    ENHANCED_FEATURE_COLUMNS,
    SupervisedData,
    _aggregate,
)
from offshore_dl.data.forecasting_artifact_consumer import direct_evaluation_claim
from offshore_dl.data.forecasting_artifact_contract import ForecastingSplitIdentity
from offshore_dl.data.forecasting_selection_identity import ForecastingWellSelection
from offshore_dl.data.ganymede_lightgbm_artifact import (
    ScalarFoldResult,
    canonical_lightgbm_cv_folds,
)
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.utils.serialization import SerializableInput, make_serializable

TOP_FEATURE_COUNT = 20


@dataclass(frozen=True, slots=True)
class HorizonRunSpec:
    """Config-derived identity of a single LightGBM horizon run."""

    selection: ForecastingWellSelection
    split_identity: ForecastingSplitIdentity
    horizon: int
    input_window: int
    gap: int
    mase_seasonal_period: int
    max_samples: int | None


@dataclass(frozen=True, slots=True)
class HorizonRunOutcome:
    """Fitted-model outputs for a single LightGBM horizon run."""

    dataset: SupervisedData
    train_pool: NDArray[np.int64]
    test_idx: NDArray[np.int64]
    test_predictions: NDArray[np.float32]
    test_metric_payload: JsonObject
    cv_fold_results: list[ScalarFoldResult]
    n_cv_folds: int
    models: list


def top_feature_importance(
    dataset: SupervisedData, models: list,
) -> list[dict[str, SerializableInput]]:
    try:
        importance = np.mean(
            np.stack([model.feature_importances_ for model in models], axis=0),
            axis=0,
        )
        top_indices = cast(
            list[int], np.argsort(importance)[-TOP_FEATURE_COUNT:][::-1].tolist()
        )
    except AttributeError:
        importance = np.zeros(dataset.X.shape[1])
        top_indices = list(range(min(TOP_FEATURE_COUNT, dataset.X.shape[1])))
    return [
        {
            "feature": dataset.feature_names[feature_index],
            "importance": float(importance[feature_index]),
        }
        for feature_index in top_indices
    ]


def build_lightgbm_payload(
    spec: HorizonRunSpec, outcome: HorizonRunOutcome,
) -> dict[str, SerializableInput]:
    """Assemble the benchmark-compatible LightGBM artifact payload."""
    dataset = outcome.dataset
    claim = direct_evaluation_claim(spec.max_samples)
    return {
        "status": claim["status"],
        "claim_grade": claim["claim_grade"],
        "nonclaim_reason": claim["nonclaim_reason"],
        "max_samples": claim["max_samples"],
        "test_metrics": outcome.test_metric_payload,
        "test_indices": make_serializable(outcome.test_idx),
        "test_predictions": make_serializable(outcome.test_predictions),
        "test_targets": make_serializable(dataset.y[outcome.test_idx]),
        "cv_aggregate": _aggregate(outcome.cv_fold_results),
        "cv_fold_results": canonical_lightgbm_cv_folds(outcome.cv_fold_results),
        "n_train": len(outcome.train_pool),
        "n_test": len(outcome.test_idx),
        "n_cv_folds": outcome.n_cv_folds,
        "model_name": "lightgbm",
        "dataset": "ganymede",
        "mode": spec.selection.well_mode,
        "preprocessing_profile": "lightgbm_native",
        **spec.selection.metadata(),
        **spec.split_identity.metadata(),
        "horizon": spec.horizon,
        "input_window": spec.input_window,
        "gap": spec.gap,
        "mase_seasonal_period": spec.mase_seasonal_period,
        "feature_count": len(dataset.feature_names),
        "enhanced_feature_columns": list(ENHANCED_FEATURE_COLUMNS),
        "params": DEFAULT_PARAMS,
        "top_feature_importance": top_feature_importance(dataset, outcome.models),
    }
