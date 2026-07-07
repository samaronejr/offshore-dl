"""Diagnostic script to run naive baselines through CV and print results.

Usage::

    python -m offshore_dl.evaluation.check

Runs all 3 naive baselines, computes per-fold metrics, saves JSON results,
and prints formatted summary tables.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Sequence, TypeAlias

import numpy as np

logger = logging.getLogger(__name__)

_FALLBACK_FORECAST_GROUP = "__single_series__"
_FORECAST_GROUP_KEYS = ("well_id", "well_name", "well_idx")
_FORECAST_ORDER_KEYS = ("target_start", "start_idx")
_MetadataValue: TypeAlias = str | int
_SampleMetadata: TypeAlias = Mapping[str, _MetadataValue]


def _run_3w_baseline(results_dir: Path) -> dict:
    """Run majority class baseline on 3W through stratified group K-fold.

    Uses instance-level classification (one prediction per instance) rather
    than per-window, which is faster and more aligned with the benchmark.
    """
    import pandas as pd

    from offshore_dl.evaluation.baselines import MajorityClassBaseline
    from offshore_dl.evaluation.metrics import MetricRegistry

    print("\n" + "=" * 60)
    print("  3W: Majority Class Baseline")
    print("=" * 60)

    t0 = time.time()

    # Load folds directly — no need to instantiate the full dataset for majority class
    folds_df = pd.read_csv("data/raw/3w/folds/folds_clf_02.csv")
    folds_df["class_id"] = folds_df["instancia"].str.split("/").str[0].astype(int)

    # Filter out holdout (fold=-1)
    cv_df = folds_df[folds_df["fold"] >= 0].copy()
    n_folds = 5

    fold_results = []
    for fold_id in range(n_folds):
        val_mask = cv_df["fold"] == fold_id
        train_mask = cv_df["fold"] != fold_id

        y_train = cv_df.loc[train_mask, "class_id"].values
        y_val = cv_df.loc[val_mask, "class_id"].values

        if len(y_val) == 0 or len(y_train) == 0:
            continue

        baseline = MajorityClassBaseline()
        baseline.fit(np.zeros(len(y_train)), y_train)
        preds = baseline.predict(np.zeros(len(y_val)))

        metrics = MetricRegistry.compute("classification", preds, y_val)
        fold_results.append(metrics)
        print(f"  Fold {fold_id}: F1-macro={metrics['f1_macro']:.4f}, acc={metrics['accuracy']:.4f}")

    # Aggregate
    agg = _aggregate_folds(fold_results)
    print(f"  Mean±Std: F1-macro={agg['f1_macro_mean']:.4f}±{agg['f1_macro_std']:.4f}")

    elapsed = time.time() - t0
    print(f"  Time: {elapsed:.1f}s")

    result = {"folds": fold_results, "aggregate": agg, "elapsed": elapsed}
    _save_json(result, results_dir / "3w_majority_baseline.json")
    return result


def _run_ganymede_baseline(results_dir: Path) -> dict:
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

    fold_results = []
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
        fold_results.append(metrics)
        print(f"  Fold {fold_idx}: MAE={metrics['mae']:.4f}, R²={metrics['r2']:.4f}, MASE={metrics['mase']:.4f}")

    agg = _aggregate_folds(fold_results)
    elapsed = time.time() - t0
    print(f"  Mean±Std: MAE={agg['mae_mean']:.4f}±{agg['mae_std']:.4f}")
    print(f"  Time: {elapsed:.1f}s")

    result = {"folds": fold_results, "aggregate": agg, "elapsed": elapsed}
    _save_json(result, results_dir / "ganymede_seasonal_naive_baseline.json")
    return result


def _metadata_value(metadata: _SampleMetadata | None, keys: Sequence[str]) -> _MetadataValue | None:
    if not isinstance(metadata, Mapping):
        return None
    for key in keys:
        value = metadata.get(key)
        if value is not None:
            return value
    return None


def _forecasting_sample_context(dataset, indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    groups = []
    order: list[int] = []
    for index in indices:
        sample_index = int(index)
        _features, _target, metadata = dataset[sample_index]
        group = _metadata_value(metadata, _FORECAST_GROUP_KEYS)
        position = _metadata_value(metadata, _FORECAST_ORDER_KEYS)
        groups.append(group if group is not None else _FALLBACK_FORECAST_GROUP)
        order.append(int(position) if position is not None else sample_index)
    return np.asarray(groups, dtype=object), np.asarray(order, dtype=np.int64)


def _run_cdf_baseline(results_dir: Path) -> dict:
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

    fold_results = []
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        # Extract windows
        X_train = np.stack([ds[i][0].numpy() for i in train_idx])
        X_val = np.stack([ds[i][0].numpy() for i in val_idx])

        baseline = MeanReconstructionBaseline()
        baseline.fit(X_train)
        preds = baseline.predict(X_val)

        metrics = MetricRegistry.compute("anomaly", preds, X_val)
        fold_results.append(metrics)
        print(f"  Split {fold_idx}: error_mean={metrics['error_mean']:.4f}, p95={metrics['error_p95']:.4f}")

    agg = _aggregate_folds(fold_results)
    elapsed = time.time() - t0
    print(f"  Mean±Std: error_mean={agg['error_mean_mean']:.4f}±{agg['error_mean_std']:.4f}")
    print(f"  Time: {elapsed:.1f}s")

    result = {"folds": fold_results, "aggregate": agg, "elapsed": elapsed}
    _save_json(result, results_dir / "cdf_mean_reconstruction_baseline.json")
    return result


def _aggregate_folds(fold_results: list[dict]) -> dict:
    """Aggregate per-fold metrics into mean±std."""
    if not fold_results:
        return {}

    keys = set()
    for fold in fold_results:
        keys.update(fold.keys())
    agg = {}
    for key in sorted(keys):
        values = [
            f.get(key)
            for f in fold_results
            if isinstance(f.get(key), (int, float))
            and not isinstance(f.get(key), bool)
            and np.isfinite(f.get(key))
        ]
        if values:
            agg[f"{key}_mean"] = float(np.mean(values))
            agg[f"{key}_std"] = float(np.std(values))
    return agg


def _save_json(data: dict, path: Path) -> None:
    """Save results dict as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  Saved: {path}")


def main() -> int:
    """Run all baseline evaluations."""
    results_dir = Path("results/baselines")
    results_dir.mkdir(parents=True, exist_ok=True)

    success = True
    for runner_name, runner in [
        ("3W", _run_3w_baseline),
        ("Ganymede", _run_ganymede_baseline),
        ("CDF", _run_cdf_baseline),
    ]:
        try:
            runner(results_dir)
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
