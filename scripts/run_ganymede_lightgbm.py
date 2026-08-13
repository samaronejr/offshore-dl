"""Standalone LightGBM baseline for Ganymede forecasting.

Loads preprocessed per-well parquet files, adds enhanced autoregressive /
seasonal features, reproduces the benchmark's grouped temporal holdout + inner
GroupedExpandingWindowCV protocol, and writes benchmark-compatible JSON files.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None

from sklearn.ensemble import HistGradientBoostingRegressor

from offshore_dl.evaluation.aggregation import (
    CvAggregate,
    FoldResult,
    aggregate_scalar_fold_metrics,
    format_metric,
    read_direct_metric,
)
from offshore_dl.data.forecasting_well_selection import (
    ForecastingWellSelection,
    build_forecasting_dataset_split_identity,
    resolve_forecasting_well_selection,
    selected_well_paths,
)
from offshore_dl.data.forecasting_artifact_consumer import (
    direct_evaluation_claim as _direct_evaluation_claim,
)
from offshore_dl.data.ganymede_lightgbm_artifact import (
    LightgbmArtifactPublication,
    ScalarFoldResult,
    canonical_lightgbm_cv_folds,
    complete_and_persist_lightgbm_result,
)
from offshore_dl.evaluation.cv import (
    GroupedExpandingWindowCV,
    GroupedTemporalHoldoutSplitter,
    resolve_cv_gap,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import parse_metric_json_object
from offshore_dl.utils.config import load_merged_config
from offshore_dl.utils.reproducibility import set_global_seed
from offshore_dl.utils.results import resolve_results_dir
from offshore_dl.utils.serialization import SerializableInput, make_serializable

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = resolve_results_dir(for_write=True) / "lightgbm"
DEFAULT_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "max_depth": 7,
    "min_data_in_leaf": 20,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "verbose": -1,
    "n_estimators": 200,
    "random_state": 42,
    "n_jobs": -1,
}


class SampleMeta(TypedDict):
    well_name: str
    well_idx: int
    start_idx: int
    input_end: int
    target_start: int
    target_end: int


@dataclass
class SupervisedData:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    feature_names: list[str]
    sample_meta: list[SampleMeta]

def load_selected_well_frames(
    processed_dir: Path,
    selection: ForecastingWellSelection,
) -> list[tuple[str, pd.DataFrame]]:
    wells: list[tuple[str, pd.DataFrame]] = []
    for well_name, path in selected_well_paths(processed_dir, selection):
        df = pd.read_parquet(path)
        if not isinstance(df.index, pd.DatetimeIndex):
            if "DAYTIME" in df.columns:
                df["DAYTIME"] = pd.to_datetime(df["DAYTIME"])
                df = df.set_index("DAYTIME")
            else:
                df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        wells.append((well_name, df))
    if not wells:
        raise FileNotFoundError(f"No parquet files found in {processed_dir}")
    return wells


def _engineer_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    df = df.copy()

    for lag in [1, 3, 7, 14, 30]:
        df[f"target_lag_{lag}"] = df[target_col].shift(lag)

    shifted = df[target_col].shift(1)
    for window in [7, 14, 30]:
        df[f"roll_mean_{window}"] = shifted.rolling(window).mean()
        df[f"roll_std_{window}"] = shifted.rolling(window).std()

    df["target_pct_change_7"] = df[target_col].pct_change(7)
    df["target_pct_change_30"] = df[target_col].pct_change(30)
    df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def _flatten_window(window: np.ndarray) -> np.ndarray:
    return window.reshape(-1).astype(np.float32, copy=False)


def _build_supervised_data(
    wells: list[tuple[str, pd.DataFrame]],
    *,
    target_col: str,
    input_window: int,
    horizon: int,
    gap: int,
    max_samples: int | None,
) -> SupervisedData:
    engineered = [(name, _engineer_features(df, target_col)) for name, df in wells]
    all_columns = sorted(set.union(*(set(df.columns) for _, df in engineered)))
    total_needed = input_window + gap + horizon

    X_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    groups: list[int] = []
    sample_meta: list[dict] = []

    feature_names = [
        f"t-{input_window - 1 - step:02d}__{col}"
        for step in range(input_window)
        for col in all_columns
    ]

    for well_idx, (well_name, df) in enumerate(engineered):
        aligned = df.reindex(columns=all_columns, fill_value=0.0)
        arr = aligned.to_numpy(dtype=np.float32)
        target = aligned[target_col].to_numpy(dtype=np.float32)

        for start in range(0, max(0, len(aligned) - total_needed + 1)):
            input_end = start + input_window
            target_start = input_end + gap
            target_end = target_start + horizon

            X_rows.append(_flatten_window(arr[start:input_end]))
            y_rows.append(target[target_start:target_end].copy())
            groups.append(well_idx)
            sample_meta.append(
                {
                    "well_name": well_name,
                    "well_idx": well_idx,
                    "start_idx": start,
                    "input_end": input_end,
                    "target_start": target_start,
                    "target_end": target_end,
                }
            )

            if max_samples is not None and len(X_rows) >= max_samples:
                return SupervisedData(
                    X=np.asarray(X_rows, dtype=np.float32),
                    y=np.asarray(y_rows, dtype=np.float32),
                    groups=np.asarray(groups, dtype=np.int32),
                    feature_names=feature_names,
                    sample_meta=sample_meta,
                )

    return SupervisedData(
        X=np.asarray(X_rows, dtype=np.float32),
        y=np.asarray(y_rows, dtype=np.float32),
        groups=np.asarray(groups, dtype=np.int32),
        feature_names=feature_names,
        sample_meta=sample_meta,
    )


def _make_regressor(params: dict):
    """Create LGBMRegressor if available, else HistGradientBoostingRegressor."""
    if LGBMRegressor is not None:
        return LGBMRegressor(**params)
    hgb_params = {
        "max_iter": params.get("n_estimators", 1000),
        "max_leaf_nodes": params.get("num_leaves", 31),
        "learning_rate": params.get("learning_rate", 0.05),
        "max_depth": params.get("max_depth", 7),
        "min_samples_leaf": params.get("min_child_samples", 20),
        "l2_regularization": params.get("reg_lambda", 0.1),
        "early_stopping": True,
        "n_iter_no_change": 50,
        "validation_fraction": 0.1,
        "random_state": 42,
    }
    return HistGradientBoostingRegressor(**hgb_params)


def _fit_multioutput_lgbm(
    X: np.ndarray,
    y: np.ndarray,
    params: dict,
) -> list:
    models = []
    for step in range(y.shape[1]):
        model = _make_regressor(params)
        model.fit(X, y[:, step])
        models.append(model)
    return models


def _predict_multioutput(models: list, X: np.ndarray) -> np.ndarray:
    preds = [model.predict(X) for model in models]
    return np.stack(preds, axis=1).astype(np.float32, copy=False)


def _aggregate(fold_results: list[ScalarFoldResult]) -> CvAggregate:
    scalar_folds: list[FoldResult] = [
        {"metrics": fold["metrics"]} for fold in fold_results
    ]
    return aggregate_scalar_fold_metrics(scalar_folds)


def _sample_order(data: SupervisedData, indices: np.ndarray) -> np.ndarray:
    return np.asarray(
        [int(data.sample_meta[int(index)]["target_start"]) for index in indices],
        dtype=np.int64,
    )


def _evaluate_split(
    data: SupervisedData,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    params: dict,
    mase_seasonal_period: int,
) -> tuple[dict, list[LGBMRegressor]]:
    models = _fit_multioutput_lgbm(data.X[train_idx], data.y[train_idx], params)
    preds = _predict_multioutput(models, data.X[eval_idx])
    metrics = MetricRegistry.compute(
        "forecasting",
        preds,
        data.y[eval_idx],
        seasonal_period=mase_seasonal_period,
        y_train=data.y[train_idx],
        groups=data.groups[eval_idx],
        order=_sample_order(data, eval_idx),
        y_train_groups=data.groups[train_idx],
        y_train_order=_sample_order(data, train_idx),
    )
    return metrics, models


def run_horizon(
    cfg_path: str,
    horizon: int,
    max_samples: int | None,
    output_dir: Path,
) -> dict:
    cfg = load_merged_config("configs/base.yaml", cfg_path)
    mase_seasonal_period = int(cfg.data.forecasting.get("mase_seasonal_period", 1))
    input_window = int(cfg.data.forecasting.input_window)
    dataset_gap = int(cfg.data.forecasting.get("gap", 0))
    processed_dir = Path(cfg.data.paths.processed)
    selection = resolve_forecasting_well_selection(cfg, "multi_well", None)
    wells = load_selected_well_frames(processed_dir, selection)
    split_identity = build_forecasting_dataset_split_identity(
        cfg,
        processed_dir,
        selection,
        input_window=input_window,
        horizon=horizon,
        gap=dataset_gap,
        filter_shutdowns=False,
    )
    dataset = _build_supervised_data(
        wells,
        target_col=cfg.data.target_column,
        input_window=input_window,
        horizon=horizon,
        gap=dataset_gap,
        max_samples=max_samples,
    )

    if len(dataset.X) < 2:
        raise ValueError("Not enough samples to run LightGBM baseline")

    cv_gap = resolve_cv_gap(
        cfg.data.get("cv_gap_policy", "causal_horizon"),
        task="forecasting",
        input_window=input_window,
        horizon=int(horizon),
        dataset_gap=dataset_gap,
        explicit_gap=cfg.data.get("cv_gap", None),
    )
    holdout = GroupedTemporalHoldoutSplitter(test_ratio=0.2, groups=dataset.groups, gap=cv_gap)
    train_pool, test_idx = holdout.split(len(dataset.X))

    cv = GroupedExpandingWindowCV(
        groups=dataset.groups[train_pool], n_splits=3, min_train_ratio=0.5, gap=cv_gap
    )
    inner_splits = cv.get_splits(len(train_pool))

    cv_fold_results: list[ScalarFoldResult] = []
    for fold_idx, (local_train, local_val) in enumerate(inner_splits):
        global_train = train_pool[local_train]
        global_val = train_pool[local_val]
        metrics, _ = _evaluate_split(
            dataset,
            global_train,
            global_val,
            DEFAULT_PARAMS,
            mase_seasonal_period,
        )
        cv_fold_results.append(
            {
                "fold_idx": fold_idx,
                "metrics": metrics,
                "n_train": len(global_train),
                "n_val": len(global_val),
            }
        )

    test_metrics, models = _evaluate_split(
        dataset,
        train_pool,
        test_idx,
        DEFAULT_PARAMS,
        mase_seasonal_period,
    )
    test_predictions = _predict_multioutput(models, dataset.X[test_idx])
    test_metric_payload = parse_metric_json_object(json.dumps(test_metrics))
    try:
        feature_importance = np.mean(
            np.stack([model.feature_importances_ for model in models], axis=0),
            axis=0,
        )
        top_feature_indices = cast(
            list[int], np.argsort(feature_importance)[-20:][::-1].tolist()
        )
    except AttributeError:
        feature_importance = np.zeros(dataset.X.shape[1])
        top_feature_indices = list(range(min(20, dataset.X.shape[1])))

    stored_cv_folds = canonical_lightgbm_cv_folds(cv_fold_results)
    claim = _direct_evaluation_claim(max_samples)
    result: dict[str, SerializableInput] = {
        "status": claim["status"],
        "claim_grade": claim["claim_grade"],
        "nonclaim_reason": claim["nonclaim_reason"],
        "max_samples": claim["max_samples"],
        "test_metrics": test_metric_payload,
        "test_indices": make_serializable(test_idx),
        "test_predictions": make_serializable(test_predictions),
        "test_targets": make_serializable(dataset.y[test_idx]),
        "cv_aggregate": _aggregate(cv_fold_results),
        "cv_fold_results": stored_cv_folds,
        "n_train": len(train_pool),
        "n_test": len(test_idx),
        "n_cv_folds": len(inner_splits),
        "model_name": "lightgbm",
        "dataset": "ganymede",
        "mode": "multi_well",
        **selection.metadata(),
        **split_identity.metadata(),
        "horizon": horizon,
        "input_window": input_window,
        "mase_seasonal_period": mase_seasonal_period,
        "feature_count": len(dataset.feature_names),
        "enhanced_feature_columns": [
            "target_lag_1",
            "target_lag_3",
            "target_lag_7",
            "target_lag_14",
            "target_lag_30",
            "roll_mean_7",
            "roll_std_7",
            "roll_mean_14",
            "roll_std_14",
            "roll_mean_30",
            "roll_std_30",
            "target_pct_change_7",
            "target_pct_change_30",
            "month_sin",
            "month_cos",
        ],
        "params": DEFAULT_PARAMS,
        "top_feature_importance": [
            {
                "feature": dataset.feature_names[feature_index],
                "importance": float(feature_importance[feature_index]),
            }
            for feature_index in top_feature_indices
        ],
    }

    complete_result, out_path = complete_and_persist_lightgbm_result(
        result,
        LightgbmArtifactPublication(
            selection=selection,
            split_identity=split_identity,
            horizon=horizon,
            sample_well_names=tuple(item["well_name"] for item in dataset.sample_meta),
            output_dir=output_dir,
        ),
    )
    logger.info("Saved %s", out_path)
    logger.info(
        "h=%d test metrics: mae=%s rmse=%s r2=%s",
        horizon,
        format_metric(read_direct_metric(test_metric_payload, "mae"), precision=4),
        format_metric(read_direct_metric(test_metric_payload, "rmse"), precision=4),
        format_metric(read_direct_metric(test_metric_payload, "r2"), precision=4),
    )
    return complete_result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[7, 14, 30, 90],
        help="Forecast horizons to evaluate.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on total supervised samples for smoke tests.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Accepted for compatibility; LightGBM runs on CPU in this script.",
    )
    parser.add_argument(
        "--config",
        default="configs/data/ganymede.yaml",
        help="Dataset config path.",
    )
    parser.add_argument(
        "--results-dir",
        default=str(RESULTS_DIR),
        help="Output root for repaired LightGBM artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(42)
    output_dir = resolve_results_dir(args.results_dir, for_write=True)
    logger.info("Running Ganymede LightGBM baseline on device=%s", args.device)
    for horizon in args.horizons:
        run_horizon(
            cfg_path=args.config,
            horizon=horizon,
            max_samples=args.max_samples,
            output_dir=output_dir,
        )


if __name__ == "__main__":
    main()
