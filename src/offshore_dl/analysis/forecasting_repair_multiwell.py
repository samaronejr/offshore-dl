"""Real-batch audit of multi-well identity representation and scaling scope."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeAlias

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader

from offshore_dl.evaluation.cv import (
    GroupedExpandingWindowCV,
    GroupedTemporalHoldoutSplitter,
)

JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]
from offshore_dl.models.deeponet import DeepONetModel
from offshore_dl.models.lstm import LSTMModel
from offshore_dl.models.patchtst import PatchTSTModel
from offshore_dl.models.tcn import TCNModel
from offshore_dl.run_experiment import build_experiment
from offshore_dl.training.experiment import NormalizedSubset

MetadataValue: TypeAlias = str | int | float | bool | torch.Tensor | list[str]
SampleMetadata: TypeAlias = Mapping[str, MetadataValue]
ModelConstructors: TypeAlias = Mapping[str, type]


class MultiwellSelection(Protocol):
    dataset_name: str
    selected_wells: tuple[str, ...]


class AuditableDataset(Protocol):
    selection: MultiwellSelection
    mode: str
    input_window: int
    horizon: int
    gap: int
    feature_columns: list[str]
    imputation_metadata: list[dict[str, str | int | float]]
    _samples: list[tuple[int, int]]
    _raw_targets: list[NDArray[np.floating]]

    def __len__(self) -> int: ...

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, SampleMetadata]: ...

    def fit_input_imputer_for_samples(self, sample_indices: list[int]) -> None: ...


class TensorProjector(Protocol):
    def __call__(
        self,
        features: torch.Tensor,
        metadata: SampleMetadata,
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> torch.Tensor: ...


def _normalized_tensor(
    features: torch.Tensor,
    metadata: SampleMetadata,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    del metadata
    return (features - mean) / std


def _well_name(metadata: SampleMetadata) -> str:
    value = metadata["well_name"]
    if not isinstance(value, str):
        msg = "sample metadata well_name must be a string"
        raise TypeError(msg)
    return value


def _json(values: Mapping[str, JsonValue]) -> JsonObject:
    return dict(values)


def _strings(values: Sequence[str]) -> list[JsonValue]:
    return [value for value in values]


@dataclass(frozen=True, slots=True)
class AuditInstrumentation:
    model_constructors: ModelConstructors
    tensor_projector: TensorProjector | None = None


def _model_support(constructors: ModelConstructors) -> tuple[JsonObject, bool]:
    identity_names = {
        "well",
        "well_id",
        "well_idx",
        "well_embedding",
        "static_covariates",
        "static_features",
    }
    support: JsonObject = {}
    for name, constructor in constructors.items():
        parameters = list(inspect.signature(constructor.__init__).parameters)
        well_parameters = sorted(identity_names.intersection(parameters))
        support[name] = _json({
            "constructor_parameters": _strings(parameters),
            "well_identity_parameters": _strings(well_parameters),
            "supports_well_identity": bool(well_parameters),
        })
    return support, any(bool(identity_names.intersection(
        inspect.signature(constructor.__init__).parameters
    )) for constructor in constructors.values())


def _target_statistics(
    dataset: AuditableDataset,
    train_indices: Sequence[int],
) -> tuple[JsonObject, JsonObject, bool]:
    rows_by_well: dict[int, set[int]] = {}
    for sample_index in train_indices:
        well_idx, start = dataset._samples[sample_index]
        target_start = start + dataset.input_window + dataset.gap
        rows_by_well.setdefault(well_idx, set()).update(
            range(target_start, target_start + dataset.horizon)
        )
    statistics: JsonObject = {}
    medians: list[float] = []
    iqrs: list[float] = []
    for well_idx, well_name in enumerate(dataset.selection.selected_wells):
        rows = sorted(rows_by_well.get(well_idx, set()))
        values = dataset._raw_targets[well_idx][rows]
        finite = values[np.isfinite(values)].astype(np.float64, copy=False)
        median = float(np.median(finite))
        median_absolute = float(np.median(np.abs(finite)))
        iqr = float(np.quantile(finite, 0.75) - np.quantile(finite, 0.25))
        statistics[well_name] = _json({
            "count": int(finite.size), "median": median,
            "median_absolute": median_absolute, "iqr": iqr,
            "minimum": float(finite.min()), "maximum": float(finite.max()),
        })
        medians.append(median_absolute)
        iqrs.append(iqr)
    median_ratio = max(medians) / max(min(medians), 1e-12)
    iqr_ratio = max(iqrs) / max(min(iqrs), 1e-12)
    ratios = _json({
        "median_absolute_max_min": float(median_ratio),
        "iqr_max_min": float(iqr_ratio), "threshold": 10.0,
        "training_rows_only": True,
    })
    return statistics, ratios, median_ratio >= 10.0 or iqr_ratio >= 10.0


def _one_hot_present(
    first: torch.Tensor,
    second: torch.Tensor,
    base_width: int,
) -> bool:
    if first.shape[-1] <= base_width or first.shape != second.shape:
        return False
    first_tail, second_tail = first[..., base_width:], second[..., base_width:]
    binary = torch.logical_or(first_tail == 0, first_tail == 1).all()
    constant = torch.equal(first_tail, first_tail[0].expand_as(first_tail))
    return bool(binary and constant and not torch.equal(first_tail, second_tail))


def audit_training_dataset(
    dataset: AuditableDataset,
    train_indices: NDArray[np.int64],
    instrumentation: AuditInstrumentation,
) -> JsonObject:
    """Audit one dataset without training, using its governed training pool."""
    train_list = [int(value) for value in train_indices]
    dataset.fit_input_imputer_for_samples(train_list)
    mean, std = NormalizedSubset.compute_stats(dataset, train_list, max_samples=10000)
    subset = NormalizedSubset(dataset, train_list, mean, std)
    generator = torch.Generator().manual_seed(42)
    loader = DataLoader(
        subset, batch_size=min(64, len(train_list)), shuffle=True, num_workers=0,
        generator=generator,
    )
    batch: tuple[torch.Tensor, torch.Tensor, dict[str, Sequence[str] | torch.Tensor]]
    batch = next(iter(loader))
    features, _targets, metadata = batch
    projector = instrumentation.tensor_projector or _normalized_tensor
    first_by_well: dict[str, int] = {}
    for sample_index in train_list:
        _sample_features, _sample_target, sample_metadata = dataset[sample_index]
        first_by_well.setdefault(_well_name(sample_metadata), sample_index)
    first_well, second_well = tuple(first_by_well)[:2]
    first_index, second_index = first_by_well[first_well], first_by_well[second_well]
    measured_window, first_target, first_metadata = dataset[first_index]
    _second_window, second_target, second_metadata = dataset[second_index]
    first_tensor = projector(measured_window.clone(), first_metadata, mean, std)
    second_tensor = projector(measured_window.clone(), second_metadata, mean, std)
    max_difference = float(torch.max(torch.abs(first_tensor - second_tensor)).item())
    identical = torch.equal(first_tensor, second_tensor)
    one_hot = _one_hot_present(first_tensor, second_tensor, measured_window.shape[-1])
    metadata_keys = sorted(key for key in metadata if key in {"well_name", "well_idx"})
    batch_wells = sorted({str(value) for value in metadata["well_name"]})
    statistics, ratios, scale_mismatch = _target_statistics(dataset, train_list)
    target_unchanged = torch.equal(first_target, dataset[first_index][1]) and torch.equal(
        second_target, dataset[second_index][1]
    )
    model_support, embedding = _model_support(instrumentation.model_constructors)
    return _json({
        "dataset": dataset.selection.dataset_name,
        "status": "audited",
        "training_batch": _json({
            "path": "GroupedTemporalHoldoutSplitter -> input imputer fit -> NormalizedSubset -> DataLoader",
            "actual_first_batch": True,
            "shape": list(features.shape),
            "well_names": _strings(batch_wells),
            "train_sample_count": len(train_list),
        }),
        "metadata_well_identity": _json({"present": bool(metadata_keys), "key_names": _strings(metadata_keys)}),
        "tensor_well_identity": _json({"present": not identical, "proof": "positive_control"}),
        "one_hot_identity": _json({"present": one_hot, "appended_channel_count": first_tensor.shape[-1] - measured_window.shape[-1]}),
        "embedding_identity": _json({"present": embedding, "source": "explicit_model_constructor_parameters"}),
        "model_constructor_support": model_support,
        "input_scaling_scope": _json({"scope": "global_across_training_wells", "fit_wells": _strings(tuple(first_by_well)), "mean_shape": list(mean.shape), "std_shape": list(std.shape)}),
        "target_scaling_scope": _json({"scope": "none_raw_physical_target", "targets_unchanged": target_unchanged}),
        "input_imputation_scope": _json({"scope": "global_across_training_wells", "fit_wells": _strings(tuple(first_by_well)), "metadata": [_json(dict(value)) for value in dataset.imputation_metadata]}),
        "per_well_target_statistics": statistics,
        "cross_well_target_ratios": ratios,
        "positive_control": _json({
            "different_wells": _strings((first_well, second_well)),
            "base_window_source": "measured_first_training_sample",
            "second_window_source": "synthetic_copy_of_first_window",
            "metadata_preserved_from_real_samples": True,
            "tensors_identical": identical,
            "max_absolute_difference": max_difference,
        }),
        "MULTIWELL_IDENTITY_UNREPRESENTED": identical,
        "MULTIWELL_GLOBAL_SCALE_MISMATCH": scale_mismatch,
    })


def audit_real_dataset(dataset_name: str) -> JsonObject:
    """Construct a production dataset and audit its governed training pool."""
    runner, _cfg = build_experiment(
        "lstm",
        dataset_name,
        device="cpu",
        dataset_kwargs={"mode": "multi_well", "horizon": 7},
    )
    cv = runner.cv_strategy
    if not isinstance(cv, GroupedExpandingWindowCV):
        msg = f"{dataset_name} did not construct grouped forecasting CV"
        raise TypeError(msg)
    raw_train_indices, _test_indices = GroupedTemporalHoldoutSplitter(
        test_ratio=0.2,
        groups=cv.groups,
        gap=cv.gap,
    ).split(len(runner.dataset))
    train_indices: NDArray[np.int64] = np.asarray(raw_train_indices, dtype=np.int64)
    dataset: AuditableDataset = runner.dataset
    return audit_training_dataset(
        dataset,
        train_indices,
        AuditInstrumentation(model_constructors={
            "lstm": LSTMModel, "patchtst": PatchTSTModel,
            "tcn": TCNModel, "deeponet": DeepONetModel,
        }),
    )
