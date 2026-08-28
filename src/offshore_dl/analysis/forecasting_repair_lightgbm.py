"""Supervised-window preparation and fold evaluation for the LightGBM diagnostic."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd  # noqa: PANDAS_OK - per-well parquet frames are pandas.
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None

from offshore_dl.data.forecasting_well_selection import (
    ForecastingWellSelection,
    selected_well_paths,
)
from offshore_dl.data.ganymede_lightgbm_artifact import ScalarFoldResult
from offshore_dl.evaluation.aggregation import (
    CvAggregate,
    FoldResult,
    aggregate_scalar_fold_metrics,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import JsonValue

DEFAULT_PARAMS = {
    "objective": "regression", "metric": "rmse", "num_leaves": 31,
    "learning_rate": 0.05, "feature_fraction": 0.8, "bagging_fraction": 0.8,
    "max_depth": 7, "min_data_in_leaf": 20, "lambda_l1": 0.1,
    "lambda_l2": 0.1, "verbose": -1, "n_estimators": 200,
    "random_state": 42, "n_jobs": -1,
}
ENHANCED_FEATURE_COLUMNS = (
    "target_lag_1", "target_lag_3", "target_lag_7", "target_lag_14",
    "target_lag_30", "roll_mean_7", "roll_std_7", "roll_mean_14",
    "roll_std_14", "roll_mean_30", "roll_std_30", "target_pct_change_7",
    "target_pct_change_30", "month_sin", "month_cos",
)


class SampleMeta(TypedDict):
    well_name: str
    well_idx: int
    start_idx: int
    input_end: int
    target_start: int
    target_end: int


@dataclass(frozen=True, slots=True)
class SupervisedData:
    X: NDArray[np.float32]
    y: NDArray[np.float32]
    groups: NDArray[np.int32]
    feature_names: list[str]
    sample_meta: list[SampleMeta]


LightgbmResult = dict[str, JsonValue]


def load_selected_well_frames(
    processed_dir: Path, selection: ForecastingWellSelection,
) -> list[tuple[str, pd.DataFrame]]:
    wells: list[tuple[str, pd.DataFrame]] = []
    for well_name, path in selected_well_paths(processed_dir, selection):
        frame = pd.read_parquet(path)
        if not isinstance(frame.index, pd.DatetimeIndex):
            if "DAYTIME" in frame.columns:
                frame["DAYTIME"] = pd.to_datetime(frame["DAYTIME"])
                frame = frame.set_index("DAYTIME")
            else:
                frame.index = pd.to_datetime(frame.index)
        wells.append((well_name, frame.sort_index()))
    if not wells:
        raise FileNotFoundError(f"No parquet files found in {processed_dir}")
    return wells


def _engineer_features(frame: pd.DataFrame, target_col: str) -> pd.DataFrame:
    frame = frame.copy()
    for lag in (1, 3, 7, 14, 30):
        frame[f"target_lag_{lag}"] = frame[target_col].shift(lag)
    shifted = frame[target_col].shift(1)
    for window in (7, 14, 30):
        frame[f"roll_mean_{window}"] = shifted.rolling(window).mean()
        frame[f"roll_std_{window}"] = shifted.rolling(window).std()
    frame["target_pct_change_7"] = frame[target_col].pct_change(7)
    frame["target_pct_change_30"] = frame[target_col].pct_change(30)
    frame["month_sin"] = np.sin(2 * np.pi * frame.index.month / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame.index.month / 12)
    return frame.replace([np.inf, -np.inf], np.nan)


def _completed_data(
    rows: list[NDArray[np.float32]], targets: list[NDArray[np.float32]],
    groups: list[int], names: list[str], metadata: list[SampleMeta],
) -> SupervisedData:
    return SupervisedData(
        X=np.asarray(rows, dtype=np.float32), y=np.asarray(targets, dtype=np.float32),
        groups=np.asarray(groups, dtype=np.int32), feature_names=names,
        sample_meta=metadata,
    )


def _build_supervised_data(
    wells: list[tuple[str, pd.DataFrame]], *, target_col: str,
    input_window: int, horizon: int, gap: int, max_samples: int | None,
) -> SupervisedData:
    engineered = [(name, _engineer_features(frame, target_col)) for name, frame in wells]
    columns = sorted(set.union(*(set(frame.columns) for _, frame in engineered)))
    needed = input_window + gap + horizon
    rows: list[NDArray[np.float32]] = []
    targets: list[NDArray[np.float32]] = []
    groups: list[int] = []
    metadata: list[SampleMeta] = []
    names = [
        f"t-{input_window - 1 - step:02d}__{column}"
        for step in range(input_window) for column in columns
    ]
    for well_idx, (well_name, frame) in enumerate(engineered):
        aligned = frame.reindex(columns=columns, fill_value=0.0)
        values = aligned.to_numpy(dtype=np.float32)
        target = aligned[target_col].to_numpy(dtype=np.float32)
        for start in range(max(0, len(aligned) - needed + 1)):
            input_end = start + input_window
            target_start = input_end + gap
            target_end = target_start + horizon
            rows.append(values[start:input_end].reshape(-1).astype(np.float32, copy=False))
            targets.append(target[target_start:target_end].copy())
            groups.append(well_idx)
            metadata.append({
                "well_name": well_name, "well_idx": well_idx, "start_idx": start,
                "input_end": input_end, "target_start": target_start,
                "target_end": target_end,
            })
            if max_samples is not None and len(rows) >= max_samples:
                return _completed_data(rows, targets, groups, names, metadata)
    return _completed_data(rows, targets, groups, names, metadata)


def _make_regressor(params: dict):
    if LGBMRegressor is not None:
        return LGBMRegressor(**params)
    return HistGradientBoostingRegressor(
        max_iter=params.get("n_estimators", 1000),
        max_leaf_nodes=params.get("num_leaves", 31),
        learning_rate=params.get("learning_rate", 0.05),
        max_depth=params.get("max_depth", 7),
        min_samples_leaf=params.get("min_child_samples", 20),
        l2_regularization=params.get("reg_lambda", 0.1), early_stopping=True,
        n_iter_no_change=50, validation_fraction=0.1, random_state=42,
    )


def _fit_multioutput_lgbm(
    features: NDArray[np.float32], targets: NDArray[np.float32], params: dict,
) -> list:
    models = []
    for step in range(targets.shape[1]):
        model = _make_regressor(params)
        model.fit(features, targets[:, step])
        models.append(model)
    return models


def _predict_multioutput(models: list, features: NDArray[np.float32]) -> NDArray[np.float32]:
    return np.stack([model.predict(features) for model in models], axis=1).astype(
        np.float32, copy=False,
    )


def _aggregate(folds: list[ScalarFoldResult]) -> CvAggregate:
    scalar_folds: list[FoldResult] = [{"metrics": fold["metrics"]} for fold in folds]
    return aggregate_scalar_fold_metrics(scalar_folds)


def _sample_order(data: SupervisedData, indices: NDArray[np.int64]) -> NDArray[np.int64]:
    return np.asarray(
        [data.sample_meta[int(index)]["target_start"] for index in indices],
        dtype=np.int64,
    )


def _evaluate_split(
    data: SupervisedData, train_idx: NDArray[np.int64], eval_idx: NDArray[np.int64],
    params: dict, mase_seasonal_period: int,
) -> tuple[dict, list]:
    models = _fit_multioutput_lgbm(data.X[train_idx], data.y[train_idx], params)
    predictions = _predict_multioutput(models, data.X[eval_idx])
    metrics = MetricRegistry.compute(
        "forecasting", predictions, data.y[eval_idx],
        seasonal_period=mase_seasonal_period, y_train=data.y[train_idx],
        groups=data.groups[eval_idx], order=_sample_order(data, eval_idx),
        y_train_groups=data.groups[train_idx],
        y_train_order=_sample_order(data, train_idx),
    )
    return metrics, models
