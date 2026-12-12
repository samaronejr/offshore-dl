from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from offshore_dl.data import forecasting_transforms
from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_transforms import (
    fit_forecasting_window_transform,
    normalize_window_profile,
)
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.training.experiment import ExperimentRunner, NormalizedSubset

TRAIN_INDICES = [0, 1, 2, 8, 9, 10]
VAL_INDICES = [3, 4, 11, 12]
TEST_INDICES = [5, 6, 7, 13, 14, 15]
FEATURE_NAMES = (
    "rate",
    "pressure",
    "rate__was_missing",
    "pressure__was_missing",
    "rate__was_absent",
    "pressure__was_absent",
)


@dataclass(frozen=True, slots=True)
class _Selection:
    selected_wells: tuple[str, ...]
    well_mode: str


class _TwoWellDataset(
    torch.utils.data.Dataset[tuple[torch.Tensor, torch.Tensor, dict[str, str | int]]]
):
    n_vars = 6
    horizon = 2
    input_window = 4

    def __init__(self, *, mode: str = "multi_well") -> None:
        self.feature_columns: list[str] = list(FEATURE_NAMES)
        selected = ("well-a", "well-b") if mode == "multi_well" else ("well-a",)
        self.selection = _Selection(selected_wells=selected, well_mode=mode)
        self.mode = mode
        self._features = [
            self._window(well_index, local_index)
            for well_index in range(len(selected))
            for local_index in range(8)
        ]

    @staticmethod
    def _window(well_index: int, local_index: int) -> torch.Tensor:
        base = float(well_index * 1000 + local_index * 10)
        step = torch.arange(4, dtype=torch.float32)
        missing_rate = torch.tensor([0.0, 1.0, 0.0, 1.0])
        missing_pressure = torch.tensor([1.0, 0.0, 1.0, 0.0])
        absent_rate = torch.tensor([0.0, 0.0, 1.0, 1.0])
        absent_pressure = torch.tensor([1.0, 1.0, 0.0, 0.0])
        return torch.stack(
            (
                base + step,
                base + 100.0 + step,
                missing_rate,
                missing_pressure,
                absent_rate,
                absent_pressure,
            ),
            dim=1,
        )

    def __len__(self) -> int:
        return len(self._features)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, str | int]]:
        well_index = index // 8
        local_index = index % 8
        return (
            self._features[index].clone(),
            torch.tensor([float(local_index), float(local_index + 1)]),
            {
                "well_name": self.selection.selected_wells[well_index],
                "well_idx": 99 - well_index,
                "start_idx": local_index,
            },
        )

    def add_to_samples(self, indices: list[int], amount: float) -> None:
        for index in indices:
            changed = self._features[index].clone()
            changed[:, :2] += amount
            self._features[index] = changed


def _fit(
    dataset: _TwoWellDataset,
    indices: list[int] = TRAIN_INDICES,
    *,
    max_samples: int = 10_000,
):
    transform = fit_forecasting_window_transform(
        dataset,
        indices,
        profile="A2_per_well_robust",
        max_samples=max_samples,
    )
    assert transform is not None
    return transform


def _metadata_digest(metadata: JsonObject) -> str:
    canonical = json.dumps(metadata, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _runner(dataset: _TwoWellDataset) -> ExperimentRunner:
    return ExperimentRunner(
        model_class=object,
        dataset=dataset,
        cv_strategy=object(),
        cfg=OmegaConf.create({"training": {"batch_size": 2, "max_epochs": 1}}),
        model_kwargs={
            "task": "forecasting",
            "n_vars": 6,
            "horizon": 2,
            "window_size": 4,
        },
        forecasting_preprocessing_profile="A2_per_well_robust",
    )


def test_profile_registry_preserves_a0_a1_and_registers_a2() -> None:
    assert normalize_window_profile("A2_per_well_robust") == "A2_per_well_robust"
    assert normalize_window_profile("A1_missing_robust") == "A1_missing_robust"
    assert fit_forecasting_window_transform(
        _TwoWellDataset(), TRAIN_INDICES, profile="A0_current_baseline"
    ) is None
    spec = forecasting_transforms.ForecastingProfileSpec.for_name(
        "A2_per_well_robust"
    )
    assert spec.per_well_scaling is True
    assert spec.append_well_identity_multi_well is True
    assert spec.handles_feature_scaling is True


def test_per_well_statistics_use_only_that_wells_training_values() -> None:
    dataset = _TwoWellDataset()
    transform = _fit(dataset)

    for well_name, indices in (("well-a", [0, 1, 2]), ("well-b", [8, 9, 10])):
        expected = torch.cat([dataset[index][0][:, 0] for index in indices]).numpy()
        stats = transform.scalers_by_well[well_name].stats_["rate"]
        assert stats.median == pytest.approx(float(np.median(expected)))
        assert stats.iqr == pytest.approx(
            float(np.percentile(expected, 75) - np.percentile(expected, 25))
        )


def test_heldout_mutation_leaves_fit_metadata_and_hash_unchanged() -> None:
    dataset = _TwoWellDataset()
    before = _fit(dataset).metadata()

    dataset.add_to_samples(VAL_INDICES + TEST_INDICES, 1e9)
    after = _fit(dataset).metadata()

    assert after == before
    assert _metadata_digest(after) == _metadata_digest(before)


def test_transforming_heldout_samples_does_not_mutate_fitted_statistics() -> None:
    dataset = _TwoWellDataset()
    transform = _fit(dataset)
    before = transform.metadata()
    features, _target, metadata = dataset[5]
    original = features.clone()

    first = transform.transform_tensor(features, metadata)
    second = transform.transform_tensor(features, metadata)

    assert torch.equal(first, second)
    assert torch.equal(features, original)
    assert transform.metadata() == before


def test_two_fits_produce_byte_identical_metadata() -> None:
    dataset = _TwoWellDataset()

    first = json.dumps(_fit(dataset).metadata(), sort_keys=True).encode()
    second = json.dumps(_fit(dataset).metadata(), sort_keys=True).encode()

    assert first == second


def test_missing_and_absent_indicators_are_bitwise_unchanged() -> None:
    dataset = _TwoWellDataset()
    transform = _fit(dataset)
    features, _target, metadata = dataset[11]

    transformed = transform.transform_tensor(features, metadata)

    assert torch.equal(transformed[:, 2:6], features[:, 2:6])


def test_changing_well_b_training_data_cannot_change_well_a() -> None:
    dataset = _TwoWellDataset()
    before = _fit(dataset)
    features, _target, metadata = dataset[3]
    before_output = before.transform_tensor(features, metadata)
    before_stats = before.scalers_by_well["well-a"].metadata()

    dataset.add_to_samples([8, 9, 10], 1e6)
    after = _fit(dataset)

    assert after.scalers_by_well["well-a"].metadata() == before_stats
    assert torch.equal(after.transform_tensor(features, metadata), before_output)


def test_unseen_well_and_missing_metadata_fail_closed() -> None:
    dataset = _TwoWellDataset()
    transform = _fit(dataset)
    features, _target, _metadata = dataset[3]

    with pytest.raises(FeatureSchemaContractError) as unseen:
        transform.transform_tensor(features, {"well_name": "well-c", "well_idx": 0})
    with pytest.raises(FeatureSchemaContractError) as missing:
        transform.transform_tensor(features)

    assert unseen.value.code == "unseen_well"
    assert missing.value.code == "missing_well_metadata"


def test_multi_well_one_hot_shape_order_and_hash_binding() -> None:
    dataset = _TwoWellDataset()
    transform = _fit(dataset)
    features, _target, metadata = dataset[8]

    transformed = transform.transform_tensor(features, metadata)
    fit_metadata = transform.metadata()

    assert transformed.shape == (4, 8)
    assert torch.equal(transformed[:, 6:], torch.tensor([[0.0, 1.0]]).expand(4, -1))
    assert fit_metadata["well_order"] == ["well-a", "well-b"]
    assert fit_metadata["output_n_vars"] == 8
    assert fit_metadata["fit_indices_fingerprint"] == transform.fit_indices_fingerprint
    changed = dict(fit_metadata)
    changed["well_order"] = ["well-b", "well-a"]
    assert _metadata_digest(changed) != _metadata_digest(fit_metadata)


def test_per_well_mode_appends_no_identity_channels() -> None:
    dataset = _TwoWellDataset(mode="per_well")
    transform = _fit(dataset, [0, 1, 2])
    features, _target, metadata = dataset[3]

    transformed = transform.transform_tensor(features, metadata)

    assert transformed.shape == features.shape
    assert transform.append_well_identity is False
    assert transform.output_n_vars == 6


def test_identity_channels_are_appended_after_scaling_and_untouched() -> None:
    dataset = _TwoWellDataset()
    transform = _fit(dataset)
    features, _target, metadata = dataset[3]

    transformed = transform.transform_tensor(features, metadata)

    assert transform.scaled_feature_names == ("rate", "pressure")
    assert transform.indicator_feature_names == FEATURE_NAMES[2:]
    assert torch.equal(transformed[:, -2:], torch.tensor([[1.0, 0.0]]).expand(4, -1))
    assert all("well_identity" not in name for name in transform.indicator_feature_names)


def test_stats_and_normalized_subset_paths_pass_two_well_metadata() -> None:
    dataset = _TwoWellDataset()
    runner = _runner(dataset)
    transform = runner._fit_feature_transform(TRAIN_INDICES, task="forecasting")
    assert transform is not None

    mean, std = runner._feature_stats(TRAIN_INDICES, transform)
    subset = NormalizedSubset(dataset, [3, 11], mean, std, feature_transform=transform)
    well_a, _target_a, metadata_a = subset[0]
    well_b, _target_b, metadata_b = subset[1]

    assert mean.shape == std.shape == (4, 8)
    assert metadata_a["well_name"] == "well-a"
    assert metadata_b["well_name"] == "well-b"
    assert torch.equal(well_a[:, -2:], torch.tensor([[1.0, 0.0]]).expand(4, -1))
    assert torch.equal(well_b[:, -2:], torch.tensor([[0.0, 1.0]]).expand(4, -1))


def test_model_shape_metadata_path_passes_well_metadata() -> None:
    dataset = _TwoWellDataset()
    runner = _runner(dataset)
    transform = runner._fit_feature_transform(TRAIN_INDICES, task="forecasting")

    metadata = runner._model_shape_metadata(transform)

    assert metadata["input_n_vars"] == 6
    assert metadata["output_n_vars"] == 8
    assert metadata["n_vars"] == 8


def test_per_well_subsampling_is_deterministic_and_does_not_starve_wells() -> None:
    dataset = _TwoWellDataset()

    first = _fit(dataset, max_samples=2)
    second = _fit(dataset, max_samples=2)

    assert first.well_order == ("well-a", "well-b")
    assert set(first.scalers_by_well) == {"well-a", "well-b"}
    assert first.fit_indices_count == 2
    assert first.supplied_fit_indices_count == 6
    assert first.metadata() == second.metadata()
