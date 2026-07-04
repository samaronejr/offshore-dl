from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from offshore_dl.evaluation.cv import GroupedExpandingWindowCV, GroupedTemporalHoldoutSplitter
from offshore_dl.evaluation.metrics import MetricRegistry

FM_WRAPPER_MAP = {
    "chronos": "offshore_dl.models.chronos_wrapper.ChronosWrapper",
    "timesfm": "offshore_dl.models.timesfm_wrapper.TimesFMWrapper",
    "tirex": "offshore_dl.models.tirex_wrapper.TiRexWrapper",
}


def _cfg_select(cfg: Any, key: str, default: Any) -> Any:
    if cfg is None:
        return default
    if OmegaConf.is_config(cfg):
        return OmegaConf.select(cfg, key, default=default)
    current = cfg
    for part in key.split("."):
        if isinstance(current, dict):
            current = current.get(part, default)
        else:
            current = getattr(current, part, default)
        if current is default:
            return default
    return current


def resolve_dataset_mase_seasonal_period(dataset: Any) -> int:
    period = _cfg_select(
        getattr(dataset, "cfg", None),
        "data.forecasting.mase_seasonal_period",
        1,
    )
    period_int = int(period)
    if period_int < 1:
        msg = "data.forecasting.mase_seasonal_period must be >= 1"
        raise ValueError(msg)
    return period_int


def resolve_dataset_cv_gap(dataset: Any) -> int:
    cfg = getattr(dataset, "cfg", None)
    policy = _cfg_select(cfg, "data.cv_gap_policy", "explicit")
    explicit_gap = _cfg_select(cfg, "data.cv_gap", None)
    if policy == "causal_horizon":
        return int(getattr(dataset, "horizon", _cfg_select(cfg, "data.forecasting.default_horizon", 0)))
    return int(explicit_gap or 0)


def split_metadata(
    dataset: Any,
    *,
    n_train: int,
    n_test: int,
    n_cv_folds: int,
) -> dict[str, Any]:
    gap = resolve_dataset_cv_gap(dataset)
    return {
        "n_train": int(n_train),
        "n_test": int(n_test),
        "n_cv_folds": int(n_cv_folds),
        "cv_gap_policy": _cfg_select(getattr(dataset, "cfg", None), "data.cv_gap_policy", "explicit"),
        "cv_gap": gap,
        "outer_gap": gap,
        "inner_gap": gap,
        "raw_row_embargo_mode": "target_rows_only",
        "mase_seasonal_period": resolve_dataset_mase_seasonal_period(dataset),
    }


def safe_well(well: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", well).strip("_")


def sample_groups(dataset: Any, indices: Sequence[int]) -> np.ndarray:
    return np.asarray([dataset._samples[int(i)][0] for i in indices], dtype=np.int32)


def make_holdout(dataset: Any) -> GroupedTemporalHoldoutSplitter:
    return GroupedTemporalHoldoutSplitter(
        test_ratio=0.2,
        groups=sample_groups(dataset, range(len(dataset))),
        gap=resolve_dataset_cv_gap(dataset),
    )


def make_inner_cv(dataset: Any, train_pool: Sequence[int]) -> GroupedExpandingWindowCV:
    return GroupedExpandingWindowCV(
        groups=sample_groups(dataset, train_pool),
        n_splits=3,
        min_train_ratio=0.5,
        gap=resolve_dataset_cv_gap(dataset),
    )


def aggregate(fold_results: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not fold_results:
        return {}
    aggregate_metrics: dict[str, float] = {}
    for key in fold_results[0]["metrics"]:
        values = [
            fold["metrics"][key]
            for fold in fold_results
            if isinstance(fold["metrics"].get(key), (int, float))
            and np.isfinite(fold["metrics"][key])
        ]
        if values:
            aggregate_metrics[f"{key}_mean"] = float(np.mean(values))
            aggregate_metrics[f"{key}_std"] = float(np.std(values))
    return aggregate_metrics


def _unwrap_eval_result(eval_result: dict[str, Any], fold_idx: int) -> dict[str, Any]:
    return {
        "fold_idx": int(fold_idx),
        "metrics": dict(eval_result["metrics"]),
        "sample_indices": np.asarray(eval_result["sample_indices"]),
    }


def _extract_metadata_arrays(metadata: list[dict[str, Any]]) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not metadata:
        return None, None
    groups = [item.get("well_id", item.get("well_name", item.get("well_idx"))) for item in metadata]
    order = [item.get("target_start", item.get("start_idx")) for item in metadata]
    return np.asarray(groups, dtype=object), np.asarray(order, dtype=object)


def _collect_mase_context(
    dataset: Any,
    train_idx: Sequence[int] | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    if train_idx is None:
        return None, None, None
    targets = []
    metadata_rows = []
    for idx in train_idx:
        _features, target, metadata = dataset[int(idx)]
        targets.append(torch.as_tensor(target).detach().cpu().numpy())
        metadata_rows.append(metadata)
    if not targets:
        return None, None, None
    groups, order = _extract_metadata_arrays(metadata_rows)
    return np.stack(targets), groups, order


def zero_shot_evaluate(
    model: Any,
    dataset: Any,
    indices: Sequence[int],
    *,
    max_samples: int | None = None,
    train_idx: Sequence[int] | None = None,
    batch_size: int = 64,
) -> dict[str, Any]:
    eval_indices = np.asarray(indices, dtype=np.int64)
    if max_samples is not None:
        eval_indices = eval_indices[:max_samples]

    predictions = []
    targets = []
    metadata_rows = []
    for start in range(0, len(eval_indices), batch_size):
        batch_idx = eval_indices[start : start + batch_size]
        features = []
        batch_targets = []
        batch_metadata = []
        for idx in batch_idx:
            feature, target, metadata = dataset[int(idx)]
            features.append(feature)
            batch_targets.append(target)
            batch_metadata.append(metadata)
        batch = (
            torch.stack([torch.as_tensor(feature) for feature in features]),
            torch.stack([torch.as_tensor(target) for target in batch_targets]),
            batch_metadata,
        )
        pred = model.predict(batch)
        predictions.append(torch.as_tensor(pred).detach().cpu().numpy())
        targets.append(batch[1].detach().cpu().numpy())
        metadata_rows.extend(batch_metadata)

    prediction_array = np.concatenate(predictions, axis=0)
    target_array = np.concatenate(targets, axis=0)
    groups, order = _extract_metadata_arrays(metadata_rows)
    y_train, y_train_groups, y_train_order = _collect_mase_context(dataset, train_idx)
    mase_seasonal_period = resolve_dataset_mase_seasonal_period(dataset)

    metrics = MetricRegistry.compute(
        "forecasting",
        prediction_array,
        target_array,
        seasonal_period=mase_seasonal_period,
        y_train=y_train,
        groups=groups,
        y_train_groups=y_train_groups,
        order=order,
        y_train_order=y_train_order,
    )
    return {
        "metrics": metrics,
        "sample_indices": eval_indices,
        "predictions": prediction_array,
        "targets": target_array,
        "mase_seasonal_period": mase_seasonal_period,
    }


def load_fm_class(model_name: str) -> type:
    import importlib

    target = FM_WRAPPER_MAP[model_name]
    module_name, class_name = target.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def _parse_requested(values: str | None, default: Iterable[str]) -> list[str]:
    if values is None or values == "all":
        return list(default)
    return [value.strip() for value in values.split(",") if value.strip()]


def parse_horizons(values: str | None, default: Iterable[int]) -> list[int]:
    if values is None or values == "all":
        return [int(value) for value in default]
    return [int(value.strip()) for value in values.split(",") if value.strip()]


def parse_modes(values: str | None, default: Iterable[str]) -> list[str]:
    return _parse_requested(values, default)


def parse_wells(values: str | None, default: Iterable[str]) -> list[str]:
    return _parse_requested(values, default)
