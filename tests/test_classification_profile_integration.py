from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from omegaconf import OmegaConf

from offshore_dl.data.classification_transforms import (
    FittedClassificationWindowTransform,
)
from offshore_dl.run_experiment import task_scoped_preprocessing_profiles
from offshore_dl.training.experiment import ExperimentRunner, NormalizedSubset


@dataclass(frozen=True, slots=True)
class TinyClassificationDataset:
    windows: list[np.ndarray]

    n_vars: int = 3
    window_size: int = 32

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int):
        features = torch.as_tensor(self.windows[index], dtype=torch.float32)
        target = int(index % 2)
        metadata = {"instance_id": index}
        return features, target, metadata


@dataclass(frozen=True, slots=True)
class TinyFeatureMatrixDataset:
    matrices: list[np.ndarray]

    n_vars: int = 3
    window_size: int = 14

    def __len__(self) -> int:
        return len(self.matrices)

    def __getitem__(self, index: int):
        features = torch.as_tensor(self.matrices[index], dtype=torch.float32)
        target = int(index % 2)
        metadata = {"instance_id": index}
        return features, target, metadata


def _window(level: float) -> np.ndarray:
    time = np.arange(32, dtype=np.float32)
    return np.column_stack(
        [
            level + time,
            (time % 2).astype(np.float32),
            10.0 * level + 2.0 * time,
        ]
    )


def _runner(profile: str | None) -> ExperimentRunner:
    dataset = TinyClassificationDataset([_window(0.0), _window(2.0), _window(1000.0)])
    cfg = OmegaConf.create(
        {
            "data": {
                "task": "classification",
                "sensor_columns": ["P-PDG", "ESTADO-M1", "QGL"],
            },
            "training": {"batch_size": 2, "max_epochs": 1},
            "device": "cpu",
        }
    )
    return ExperimentRunner(
        model_class=object,
        dataset=dataset,
        cv_strategy=object(),
        cfg=cfg,
        model_kwargs={
            "task": "classification",
            "n_vars": 3,
            "n_classes": 2,
            "window_size": 32,
        },
        classification_preprocessing_profile=profile,
    )


def _feature_matrix_runner(profile: str | None) -> ExperimentRunner:
    rows = np.arange(14, dtype=np.float32)
    dataset = TinyFeatureMatrixDataset(
        [
            np.column_stack([level + rows, rows % 2, 10.0 * level + rows])
            for level in (0.0, 2.0, 1000.0)
        ]
    )
    cfg = OmegaConf.create(
        {
            "data": {
                "task": "classification",
                "sensor_columns": ["P-PDG", "ESTADO-M1", "QGL"],
            },
            "training": {"batch_size": 2, "max_epochs": 1},
            "device": "cpu",
        }
    )
    return ExperimentRunner(
        model_class=object,
        dataset=dataset,
        cv_strategy=object(),
        cfg=cfg,
        model_kwargs={
            "task": "classification",
            "n_vars": 3,
            "n_classes": 2,
            "window_size": 14,
        },
        classification_preprocessing_profile=profile,
    )


def test_classification_profile_fit_uses_only_supplied_train_indices() -> None:
    runner = _runner("robust_clip_scale")

    transform = runner._fit_feature_transform([0, 1], task="classification")

    assert transform is not None
    assert transform.metadata()["fit_indices_count"] == 2
    assert transform.metadata()["transform_fit_scope"] == "train_only"
    assert transform.channel_policy.state_indices == (1,)
    # Held-out level=1000 is not part of train-fitted robust statistics.
    assert transform.robust_stats is not None
    assert transform.robust_stats.median[0] < 20.0


def test_normalized_subset_applies_classification_profile_without_refitting() -> None:
    runner = _runner("robust_clip_scale")
    transform = runner._fit_feature_transform([0, 1], task="classification")
    mean, std = runner._feature_stats([0, 1], transform)
    subset = NormalizedSubset(
        runner.dataset,
        [2],
        mean,
        std,
        feature_transform=transform,
    )

    features, _target, metadata = subset[0]

    assert features.shape == (32, 3)
    assert metadata["instance_id"] == 2
    # The held-out outlier is clipped/scaled with train-only statistics and not
    # z-scored a second time because robust classification profiles handle scale.
    assert float(features[:, 0].max()) < 10.0
    assert torch.equal(features[:, 1], torch.as_tensor(_window(1000.0)[:, 1]))


def test_delta_rolling_profile_updates_model_n_vars_for_shape_change() -> None:
    runner = _runner("delta_rolling")

    transform = runner._fit_feature_transform([0, 1], task="classification")
    model_kwargs = runner._model_kwargs_for_feature_transform(transform)
    shape_metadata = runner._model_shape_metadata(transform)

    assert transform is not None
    assert transform.output_n_vars == 9
    assert model_kwargs["n_vars"] == 9
    assert shape_metadata["input_n_vars"] == 3
    assert shape_metadata["output_n_vars"] == 9
    assert shape_metadata["n_vars"] == 9


def test_a2_dual_branch_profile_records_split_safe_branch_metadata() -> None:
    runner = _feature_matrix_runner("a2_dual_branch_raw_plus_preprocessed")

    transform = runner._fit_feature_transform([0, 1], task="classification")
    assert isinstance(transform, FittedClassificationWindowTransform)
    features, _target, _metadata = runner.dataset[2]
    transformed = transform.transform_tensor(features)
    model_kwargs = runner._model_kwargs_for_feature_transform(transform)
    shape_metadata = runner._model_shape_metadata(transform)
    metadata = transform.metadata()

    assert transformed.shape == (14, 6)
    torch.testing.assert_close(transformed[:, :3], features)
    assert transform.input_n_vars == 3
    assert transform.output_n_vars == 6
    assert transform.raw_n_vars == 3
    assert transform.profile_n_vars == 3
    assert transform.profile_name == "robust_clip_scale"
    assert transform.branch_mode == "raw_plus_preprocessed"
    assert metadata["raw_n_vars"] == 3
    assert metadata["profile_n_vars"] == 3
    assert metadata["profile_name"] == "robust_clip_scale"
    assert metadata["branch_mode"] == "raw_plus_preprocessed"
    assert model_kwargs["n_vars"] == 6
    assert model_kwargs["raw_n_vars"] == 3
    assert model_kwargs["profile_n_vars"] == 3
    assert model_kwargs["profile_name"] == "robust_clip_scale"
    assert model_kwargs["branch_mode"] == "raw_plus_preprocessed"
    assert shape_metadata["n_vars"] == 6
    assert shape_metadata["raw_n_vars"] == 3
    assert shape_metadata["profile_n_vars"] == 3
    assert shape_metadata["profile_name"] == "robust_clip_scale"
    assert shape_metadata["branch_mode"] == "raw_plus_preprocessed"


def test_robust_profile_feature_matrices_do_not_enable_augmentation() -> None:
    runner = _feature_matrix_runner("robust_clip_scale")

    transform = runner._fit_feature_transform([0, 1], task="classification")
    mean, std = runner._feature_stats([0, 1], transform)

    assert mean.shape == (14, 3)
    assert std.shape == (14, 3)
    assert runner._classification_augmentation_enabled("classification", mean) is False


def test_shared_preprocessing_flag_routes_to_exactly_one_task_family() -> None:
    assert task_scoped_preprocessing_profiles(
        "classification", "robust_clip_scale"
    ) == (
        None,
        "robust_clip_scale",
    )
    assert task_scoped_preprocessing_profiles("forecasting", "robust_scale") == (
        "robust_scale",
        None,
    )
    assert task_scoped_preprocessing_profiles("anomaly", "robust_clip_scale") == (
        None,
        None,
    )
