from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Protocol, TypeAlias, TypedDict

import numpy as np
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf

from offshore_dl.evaluation.aggregation import (
    CvAggregate,
    FoldResult,
    aggregate_scalar_fold_metrics,
)
from offshore_dl.evaluation.cv import (
    GroupedExpandingWindowCV,
    GroupedTemporalHoldoutSplitter,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import JsonValue
from offshore_dl.models.zero_shot_forecasting import (
    RawForecastDataset,
    RawZeroShotModel,
    raw_target_history,
)

FM_WRAPPER_MAP = {
    "chronos": "offshore_dl.models.chronos_wrapper.ChronosWrapper",
    "timesfm": "offshore_dl.models.timesfm_wrapper.TimesFMWrapper",
    "tirex": "offshore_dl.models.tirex_wrapper.TiRexWrapper",
}

ConfigScalar: TypeAlias = str | int | float | bool | None
ConfigValue: TypeAlias = ConfigScalar | Mapping[str, "ConfigValue"]
MetadataValue: TypeAlias = str | int | float | bool | None
SampleMetadata: TypeAlias = Mapping[str, MetadataValue]
MetricValue: TypeAlias = float | int | str | bool | None
ForecastSample: TypeAlias = tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray, SampleMetadata]
ForecastBatch: TypeAlias = tuple[torch.Tensor, torch.Tensor, list[SampleMetadata]]


class AttrConfig(Protocol):
    def __getattr__(self, name: str) -> ConfigValue: ...


ConfigSource: TypeAlias = Mapping[str, ConfigValue] | DictConfig | ListConfig | AttrConfig | None


class ForecastDataset(Protocol):
    @property
    def cfg(self) -> ConfigSource: ...

    @property
    def horizon(self) -> int: ...

    @property
    def _samples(self) -> Sequence[tuple[int, int]]: ...

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> ForecastSample: ...


class ForecastModel(Protocol):
    def predict(self, batch: ForecastBatch) -> torch.Tensor | np.ndarray: ...


class SplitMetadata(TypedDict):
    n_train: int
    n_test: int
    n_cv_folds: int
    cv_gap_policy: ConfigValue
    cv_gap: int
    outer_gap: int
    inner_gap: int
    raw_row_embargo_mode: str
    mase_seasonal_period: int


class StoredFoldResult(TypedDict):
    fold_idx: int
    metrics: dict[str, MetricValue]
    sample_indices: np.ndarray


class EvalResult(TypedDict):
    metrics: dict[str, MetricValue]
    sample_indices: np.ndarray
    predictions: np.ndarray
    targets: np.ndarray
    mase_seasonal_period: int


def _cfg_select(cfg: ConfigSource, key: str, default: ConfigValue) -> ConfigValue:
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


def resolve_dataset_mase_seasonal_period(dataset: ForecastDataset) -> int:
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


def resolve_dataset_cv_gap(dataset: ForecastDataset) -> int:
    cfg = getattr(dataset, "cfg", None)
    policy = _cfg_select(cfg, "data.cv_gap_policy", "explicit")
    explicit_gap = _cfg_select(cfg, "data.cv_gap", None)
    if policy == "causal_horizon":
        return int(getattr(dataset, "horizon", _cfg_select(cfg, "data.forecasting.default_horizon", 0)))
    return int(explicit_gap or 0)


def split_metadata(
    dataset: ForecastDataset,
    *,
    n_train: int,
    n_test: int,
    n_cv_folds: int,
) -> SplitMetadata:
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


def sample_groups(dataset: ForecastDataset, indices: Sequence[int]) -> np.ndarray:
    return np.asarray([dataset._samples[int(i)][0] for i in indices], dtype=np.int32)


def make_holdout(dataset: ForecastDataset) -> GroupedTemporalHoldoutSplitter:
    return GroupedTemporalHoldoutSplitter(
        test_ratio=0.2,
        groups=sample_groups(dataset, range(len(dataset))),
        gap=resolve_dataset_cv_gap(dataset),
    )


def make_inner_cv(dataset: ForecastDataset, train_pool: Sequence[int]) -> GroupedExpandingWindowCV:
    return GroupedExpandingWindowCV(
        groups=sample_groups(dataset, train_pool),
        n_splits=3,
        min_train_ratio=0.5,
        gap=resolve_dataset_cv_gap(dataset),
    )


def aggregate(fold_results: Sequence[StoredFoldResult | EvalResult]) -> CvAggregate:
    scalar_folds: list[FoldResult] = [
        {"metrics": fold["metrics"]} for fold in fold_results
    ]
    return aggregate_scalar_fold_metrics(scalar_folds)


def _scalar_metrics(metrics: Mapping[str, JsonValue]) -> dict[str, MetricValue]:
    scalar_metrics: dict[str, MetricValue] = {}
    for key, value in metrics.items():
        # The registry carries a nested audit witness alongside nullable scalar
        # values/reasons. It is not a fold metric; do not reject valid payloads.
        if key == "forecasting_metric_evidence":
            continue
        if value is not None and not isinstance(value, (str, int, float, bool)):
            raise ValueError(f"forecasting metric {key!r} must be scalar")
        scalar_metrics[key] = value
    return scalar_metrics


def _unwrap_eval_result(eval_result: EvalResult, fold_idx: int) -> StoredFoldResult:
    return {
        "fold_idx": int(fold_idx),
        "metrics": _scalar_metrics(eval_result["metrics"]),
        "sample_indices": np.asarray(eval_result["sample_indices"]),
    }


def extract_metadata_arrays(metadata: Sequence[SampleMetadata]) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not metadata:
        return None, None
    groups = [item.get("well_id", item.get("well_name", item.get("well_idx"))) for item in metadata]
    order = [item.get("target_start", item.get("start_idx")) for item in metadata]
    return np.asarray(groups, dtype=object), np.asarray(order, dtype=object)


def collect_mase_context(
    dataset: ForecastDataset,
    train_idx: Sequence[int] | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    if train_idx is None:
        return None, None, None
    targets = []
    metadata_rows: list[SampleMetadata] = []
    for idx in train_idx:
        _features, target, metadata = dataset[int(idx)]
        targets.append(torch.as_tensor(target).detach().cpu().numpy())
        metadata_rows.append(metadata)
    if not targets:
        return None, None, None
    groups, order = extract_metadata_arrays(metadata_rows)
    return np.stack(targets), groups, order


def zero_shot_evaluate(
    model: ForecastModel,
    dataset: ForecastDataset,
    indices: Sequence[int],
    *,
    max_samples: int | None = None,
    train_idx: Sequence[int] | None = None,
    batch_size: int = 64,
) -> EvalResult:
    eval_indices = np.asarray(indices, dtype=np.int64)
    if max_samples is not None:
        eval_indices = eval_indices[:max_samples]

    predictions = []
    targets = []
    metadata_rows: list[SampleMetadata] = []
    for start in range(0, len(eval_indices), batch_size):
        batch_idx = eval_indices[start : start + batch_size]
        features = []
        batch_targets = []
        batch_metadata = []
        for idx in batch_idx:
            feature, target, metadata = dataset[int(idx)]
            if isinstance(model, RawZeroShotModel):
                if not isinstance(dataset, RawForecastDataset):
                    raise ValueError("zero-shot adapters require a dataset with preserved raw target history")
                feature = torch.from_numpy(raw_target_history(dataset, int(idx)))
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
    groups, order = extract_metadata_arrays(metadata_rows)
    y_train, y_train_groups, y_train_order = collect_mase_context(dataset, train_idx)
    mase_seasonal_period = resolve_dataset_mase_seasonal_period(dataset)

    raw_metrics = MetricRegistry.compute(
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
    metrics = _scalar_metrics(raw_metrics)
    return {
        "metrics": metrics,
        "sample_indices": eval_indices,
        "predictions": prediction_array,
        "targets": target_array,
        "mase_seasonal_period": mase_seasonal_period,
    }


def load_fm_class(model_name: str) -> type[ForecastModel]:
    import importlib

    target = FM_WRAPPER_MAP[model_name]
    module_name, class_name = target.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def parse_horizons(
    values: str | Sequence[int] | None, default: Iterable[int]
) -> list[int]:
    if values is None or values == "all":
        return [int(value) for value in default]
    if isinstance(values, str):
        requested: Sequence[str | int] = values.split(",")
    else:
        requested = values
    return [int(value) for value in requested]
