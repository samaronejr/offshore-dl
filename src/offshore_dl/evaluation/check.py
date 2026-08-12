from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, Sequence, TypeAlias, TypeVar, cast

import numpy as np
from numpy.typing import NDArray

from offshore_dl.evaluation.aggregation import (
    CvAggregate, FoldMetrics, MetricContainerInput,
    aggregate_scalar_fold_metrics,
    format_metric,
    read_cv_metric,
    read_direct_metric,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    parse_metric_json_object,
)
from offshore_dl.utils.serialization import SerializableInput, make_serializable

logger = logging.getLogger(__name__)

_FALLBACK_FORECAST_GROUP = "__single_series__"
_FORECAST_GROUP_KEYS = ("well_id", "well_name", "well_idx")
_FORECAST_ORDER_KEYS = ("target_start", "start_idx")
_MetadataValue: TypeAlias = str | int
_SampleMetadata: TypeAlias = Mapping[str, _MetadataValue]
_FeatureT = TypeVar("_FeatureT", covariant=True)
_TargetT = TypeVar("_TargetT", covariant=True)


class _ForecastSampleDataset(Protocol[_FeatureT, _TargetT]):
    def __getitem__(
        self,
        index: int,
    ) -> tuple[_FeatureT, _TargetT, _SampleMetadata]: ...


class _DataFrameColumn(Protocol):
    @property
    def values(self) -> NDArray[np.generic]: ...


class _FoldFrame(Protocol):
    def __getitem__(self, name: str) -> _DataFrameColumn: ...


def run_3w_baseline(results_dir: Path) -> JsonObject:
    """Run majority class baseline on 3W through stratified group K-fold.

    Uses instance-level classification (one prediction per instance) rather
    than per-window, which is faster and more aligned with the benchmark.
    """
    import pandas as pd

    from offshore_dl.evaluation.baselines import MajorityClassBaseline
    from offshore_dl.evaluation.metrics import MetricRegistry
    from offshore_dl.evaluation.three_w_prediction_contract import CLASS_LABELS

    print("\n" + "=" * 60)
    print("  3W: Majority Class Baseline")
    print("=" * 60)

    t0 = time.time()

    # Load folds directly — no need to instantiate the full dataset for majority class
    folds_df = pd.read_csv("data/raw/3w/folds/folds_clf_02.csv")
    folds_df["class_id"] = folds_df["instancia"].str.split("/").str[0].astype(int)

    # Filter out holdout (fold=-1)
    fold_frame = cast(_FoldFrame, cast(object, folds_df))
    fold_values = np.asarray(fold_frame["fold"].values, dtype=np.int64)
    class_values = np.asarray(
        fold_frame["class_id"].values,
        dtype=np.int64,
    )
    identity_values = np.asarray(
        fold_frame["instancia"].values,
        dtype=object,
    )
    cv_mask = fold_values >= 0
    fold_values = fold_values[cv_mask]
    class_values = class_values[cv_mask]
    identity_values = identity_values[cv_mask]
    n_folds = 5

    fold_results: list[FoldMetrics] = []
    for fold_id in range(n_folds):
        val_mask = cast(NDArray[np.bool_], fold_values == fold_id)
        train_mask = cast(NDArray[np.bool_], fold_values != fold_id)

        y_train = class_values[train_mask]
        y_val = class_values[val_mask]
        instance_ids = identity_values[val_mask]

        if len(y_val) == 0 or len(y_train) == 0:
            continue

        baseline = MajorityClassBaseline()
        baseline.fit(np.zeros(len(y_train)), y_train)
        preds = baseline.predict(np.zeros(len(y_val)))

        metrics = MetricRegistry.compute_classification(
            preds,
            y_val,
            class_labels=CLASS_LABELS,
            instance_ids=instance_ids,
        )
        metric_payload = parse_metric_json_object(
            json.dumps(metrics, allow_nan=False)
        )
        fold_results.append(metric_payload)
        f1_text = format_metric(read_direct_metric(metric_payload, "f1_macro"), precision=4)
        accuracy_text = format_metric(
            read_direct_metric(metric_payload, "accuracy"), precision=4
        )
        print(f"  Fold {fold_id}: F1-macro={f1_text}, acc={accuracy_text}")

    # Aggregate
    agg = _aggregate_folds(fold_results)
    f1_mean = format_metric(read_cv_metric(agg, "f1_macro"), precision=4)
    f1_std = format_metric(
        read_cv_metric(agg, "f1_macro", statistic="std"), precision=4
    )
    print(f"  Mean±Std: F1-macro={f1_mean}±{f1_std}")

    elapsed = time.time() - t0
    print(f"  Time: {elapsed:.1f}s")

    result = parse_metric_json_object(
        json.dumps(
            {"folds": fold_results, "aggregate": agg, "elapsed": elapsed},
            allow_nan=False,
        )
    )
    _save_json(result, results_dir / "3w_majority_baseline.json")
    return result


def _run_ganymede_baseline(results_dir: Path) -> object:
    """Run seasonal naive baseline on Ganymede through expanding window CV."""
    from offshore_dl.data.datasets import GanymedeDataset
    from offshore_dl.evaluation.baselines import SeasonalNaiveBaseline
    from offshore_dl.evaluation.cv import ExpandingWindowCV
    from offshore_dl.evaluation.metrics import MetricRegistry

    ds = GanymedeDataset(
        "configs/data/ganymede.yaml",
        mode="multi_well",
        horizon=30,
        input_window=90,
    )
    mase_seasonal_period = int(ds.cfg.data.forecasting.get("mase_seasonal_period", 1))

    print("\n" + "=" * 60)
    print(f"  Ganymede: Seasonal Naive Baseline (period={mase_seasonal_period})")
    print("=" * 60)

    t0 = time.time()

    cv = ExpandingWindowCV(n_splits=5, min_train_ratio=0.5)
    splits = cv.get_splits(len(ds))
    target_channel = getattr(ds, "target_col_idx", None)
    if target_channel is None:
        target_channel = ds._target_col_idx
    target_channel_index = int(target_channel)
    horizon = int(ds.horizon)

    fold_results: list[FoldMetrics] = []
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        train_subset = np.asarray(train_idx[:500], dtype=np.int64)
        val_subset = np.asarray(val_idx[:200], dtype=np.int64)
        X_val = np.stack([ds[i][0].numpy() for i in val_subset])
        y_train = np.array([ds[i][1].numpy() for i in train_subset])  # subsample for speed
        y_val = np.array([ds[i][1].numpy() for i in val_subset])
        train_groups, train_order = _forecasting_sample_context(ds, train_subset)
        val_groups, val_order = _forecasting_sample_context(ds, val_subset)

        baseline = SeasonalNaiveBaseline(period=mase_seasonal_period)
        baseline.fit(np.zeros(len(y_train)), y_train)
        preds = baseline.predict(
            X_val,
            horizon=horizon,
            target_channel_index=target_channel_index,
        )

        metrics = MetricRegistry.compute(
            "forecasting",
            preds,
            y_val,
            seasonal_period=mase_seasonal_period,
            y_train=y_train,
            groups=val_groups,
            order=val_order,
            y_train_groups=train_groups,
            y_train_order=train_order,
        )
        metric_payload = parse_metric_json_object(
            json.dumps(metrics, allow_nan=False)
        )
        fold_results.append(metric_payload)
        mae_text = format_metric(read_direct_metric(metric_payload, "mae"), precision=4)
        r2_text = format_metric(read_direct_metric(metric_payload, "r2"), precision=4)
        mase_text = format_metric(read_direct_metric(metric_payload, "mase"), precision=4)
        print(f"  Fold {fold_idx}: MAE={mae_text}, R²={r2_text}, MASE={mase_text}")

    agg = _aggregate_folds(fold_results)
    elapsed = time.time() - t0
    mae_mean = format_metric(read_cv_metric(agg, "mae"), precision=4)
    mae_std = format_metric(read_cv_metric(agg, "mae", statistic="std"), precision=4)
    print(f"  Mean±Std: MAE={mae_mean}±{mae_std}")
    print(f"  Time: {elapsed:.1f}s")

    result = {"folds": fold_results, "aggregate": agg, "elapsed": elapsed}
    _save_json(result, results_dir / "ganymede_seasonal_naive_baseline.json")
    return result


def _metadata_value(metadata: _SampleMetadata | None, keys: Sequence[str]) -> _MetadataValue | None:
    if not isinstance(metadata, Mapping):
        return None
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (str, int)):
            return value
    return None


def _forecasting_sample_context(
    dataset: _ForecastSampleDataset[_FeatureT, _TargetT],
    indices: Sequence[int] | NDArray[np.integer],
) -> tuple[np.ndarray, np.ndarray]:
    groups: list[_MetadataValue] = []
    order: list[int] = []
    for index in indices:
        sample_index = int(index)
        _features, _target, metadata = dataset[sample_index]
        group = _metadata_value(metadata, _FORECAST_GROUP_KEYS)
        position = _metadata_value(metadata, _FORECAST_ORDER_KEYS)
        groups.append(group if group is not None else _FALLBACK_FORECAST_GROUP)
        order.append(int(position) if position is not None else sample_index)
    return np.asarray(groups, dtype=object), np.asarray(order, dtype=np.int64)


def _run_cdf_baseline(results_dir: Path) -> object:
    """Run mean reconstruction baseline on CDF through temporal split."""
    from offshore_dl.data.datasets import CDFDataset
    from offshore_dl.evaluation.baselines import MeanReconstructionBaseline
    from offshore_dl.evaluation.cv import TemporalSplitCV
    from offshore_dl.evaluation.metrics import MetricRegistry

    print("\n" + "=" * 60)
    print("  CDF: Mean Reconstruction Baseline")
    print("=" * 60)

    t0 = time.time()

    ds = CDFDataset(
        "configs/data/cdf.yaml",
        mode="reconstruction",
        window_stride=1,
    )

    cv = TemporalSplitCV(train_ratio=0.8)
    splits = cv.get_splits(len(ds))

    fold_results: list[FoldMetrics] = []
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        # Extract windows
        X_train = np.stack([ds[i][0].numpy() for i in train_idx])
        X_val = np.stack([ds[i][0].numpy() for i in val_idx])

        baseline = MeanReconstructionBaseline()
        baseline.fit(X_train)
        preds = baseline.predict(X_val)

        metrics = MetricRegistry.compute("anomaly", preds, X_val)
        metric_payload = parse_metric_json_object(
            json.dumps(metrics, allow_nan=False)
        )
        fold_results.append(metric_payload)
        error_mean = format_metric(
            read_direct_metric(metric_payload, "error_mean"), precision=4
        )
        error_p95 = format_metric(
            read_direct_metric(metric_payload, "error_p95"), precision=4
        )
        print(f"  Split {fold_idx}: error_mean={error_mean}, p95={error_p95}")

    agg = _aggregate_folds(fold_results)
    elapsed = time.time() - t0
    error_mean_mean = format_metric(read_cv_metric(agg, "error_mean"), precision=4)
    error_mean_std = format_metric(
        read_cv_metric(agg, "error_mean", statistic="std"), precision=4
    )
    print(f"  Mean±Std: error_mean={error_mean_mean}±{error_mean_std}")
    print(f"  Time: {elapsed:.1f}s")

    result = {"folds": fold_results, "aggregate": agg, "elapsed": elapsed}
    _save_json(result, results_dir / "cdf_mean_reconstruction_baseline.json")
    return result


def _aggregate_folds(
    fold_results: list[FoldMetrics],
) -> CvAggregate:
    return aggregate_scalar_fold_metrics(
        [{"metrics": fold_metrics} for fold_metrics in fold_results]
    )


def _save_json(data: MetricContainerInput, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(
            make_serializable(cast(SerializableInput, data)),
            f,
            indent=2,
            allow_nan=False,
        )
    print(f"  Saved: {path}")


def main() -> int:
    """Run all baseline evaluations."""
    results_dir = Path("results/baselines")
    results_dir.mkdir(parents=True, exist_ok=True)

    success = True
    runners: tuple[tuple[str, Callable[[Path], object]], ...] = (
        ("3W", run_3w_baseline),
        ("Ganymede", _run_ganymede_baseline),
        ("CDF", _run_cdf_baseline),
    )
    for runner_name, runner in runners:
        try:
            _ = runner(results_dir)
        except Exception as e:
            print(f"\n  ✗ {runner_name} FAILED: {e}")
            logger.exception("Baseline failed: %s", runner_name)
            success = False

    print("\n" + "=" * 60)
    if success:
        print("  All 3 baselines complete ✓")
        return 0
    else:
        print("  Some baselines FAILED ✗")
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
