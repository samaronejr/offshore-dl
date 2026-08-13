from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from offshore_dl.data.feature_schema import (
    CheckpointMetadata,
    FeatureSchemaContractError,
    FeatureSchemaSpec,
    build_feature_schema,
)
from offshore_dl.models.base import BaseModel
from offshore_dl.training import trainer as trainer_module
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.trainer import Trainer
from offshore_dl.utils import serialization
from offshore_dl.utils.serialization import make_serializable


def _checkpoint_metadata(
    *,
    feature_names: tuple[str, ...] = ("pressure", "flow"),
    profile: str = "causal_daily",
) -> CheckpointMetadata:
    schema = build_feature_schema(
        FeatureSchemaSpec(
            base_feature_names=feature_names,
            missing_indicator_features=("pressure",),
            absent_indicator_features=(),
            target_identity="daily_rate",
            target_unit="unit/day",
            preprocessing_schema_version=1,
            preprocessing_profile=profile,
            preprocessing_profile_version=1,
            missingness_profile="explicit_states",
            missingness_profile_version=1,
            imputation_policy="median_finite_observed_training_only",
            model_input_shape=(4, 3),
        )
    )
    return schema.checkpoint_metadata()


def _model_state_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class _ObservedForecastDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor | str | int]]]
):
    def __init__(self) -> None:
        self.features = torch.ones(4, 2, 2)
        self.targets = torch.tensor(
            [[1.0, float("nan")], [2.0, 3.0], [float("nan"), 4.0], [5.0, 6.0]]
        )
        self.masks = torch.isfinite(self.targets)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor | str | int]]:
        return self.features[index], self.targets[index], {
            "observed_target_mask": self.masks[index],
            "well_id": "synthetic-well",
            "target_start": index * 2,
        }


class _ConstantForecastModel(BaseModel):
    is_zero_shot = True

    def __init__(self, task: str = "forecasting", n_vars: int = 2, horizon: int = 2) -> None:
        super().__init__(task=task, n_vars=n_vars)
        self.horizon = horizon
        self.level = torch.nn.Parameter(torch.tensor(0.0))
        self.lr = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ones(x.shape[0], self.horizon, device=x.device) * self.level


class _SingleSplit:
    @staticmethod
    def get_splits(_n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(np.asarray([0, 1]), np.asarray([2, 3]))]


def test_matching_checkpoint_load_characterization(tmp_path: Path) -> None:
    # Given
    metadata = _checkpoint_metadata()
    model = torch.nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    expected_weight = model.weight.detach().clone()
    checkpoint = Trainer.save_checkpoint(
        model,
        optimizer,
        epoch=7,
        path=tmp_path,
        metadata=metadata,
    )
    with torch.no_grad():
        model.weight.add_(5.0)

    # When
    epoch = Trainer.load_checkpoint(
        model,
        optimizer,
        checkpoint,
        expected_metadata=metadata,
    )

    # Then
    assert epoch == 7
    torch.testing.assert_close(model.weight, expected_weight)


def test_active_training_checkpoint_carries_feature_schema_metadata(
    tmp_path: Path,
) -> None:
    metadata = _checkpoint_metadata()
    loader = DataLoader(_ObservedForecastDataset(), batch_size=4, shuffle=False)

    _ = Trainer(device="cpu").fit(
        _ConstantForecastModel(),
        loader,
        loader,
        max_epochs=1,
        gradient_clip_val=0.0,
        checkpoint_dir=tmp_path,
        feature_schema_metadata=metadata,
    )

    checkpoint = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    assert checkpoint["metadata"] == metadata


def test_observed_target_mask_device_transfer_characterization() -> None:
    # Given
    targets = torch.tensor([[1.0, float("nan")]])
    metadata = {"observed_target_mask": torch.tensor([[True, False]])}

    # When
    _features, transferred_targets, transferred_metadata = Trainer(
        device="cpu"
    )._to_device((torch.ones(1, 2, 3), targets, metadata))

    # Then
    assert transferred_metadata["observed_target_mask"].tolist() == [[True, False]]
    assert transferred_targets[0, 0].item() == 1.0
    assert torch.isnan(transferred_targets[0, 1])


def test_checkpoint_model_input_width_is_derived_from_ordered_feature_schema() -> None:
    # Given
    from offshore_dl import run_experiment

    schema = build_feature_schema(
        FeatureSchemaSpec(
            base_feature_names=("a", "b"),
            missing_indicator_features=("a", "b"),
            absent_indicator_features=("a",),
            target_identity="target",
            target_unit=None,
            preprocessing_schema_version=1,
            preprocessing_profile="synthetic",
            preprocessing_profile_version=1,
            missingness_profile="explicit",
            missingness_profile_version=1,
            imputation_policy="median_finite_observed_training_only",
            model_input_shape=(4, 5),
        )
    )

    class SchemaDataset:
        feature_schema = schema
        horizon = 2
        _target_col_idx = 0

        @staticmethod
        def __getitem__(
            _index: int,
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
            return torch.ones(4, 2), torch.ones(2), {}

    # When
    kwargs = run_experiment.DATASET_REGISTRY["ganymede"]["model_kwargs"](
        SchemaDataset(),
        None,
    )

    # Then
    assert kwargs["n_vars"] == len(schema.ordered_feature_names) == 5


def test_feature_prediction_serialization_is_strict_and_schema_bound() -> None:
    schema = build_feature_schema(
        FeatureSchemaSpec(
            base_feature_names=("pressure", "flow"),
            missing_indicator_features=("pressure",),
            absent_indicator_features=("flow",),
            target_identity="daily_rate",
            target_unit="unit/day",
            preprocessing_schema_version=1,
            preprocessing_profile="synthetic",
            preprocessing_profile_version=1,
            missingness_profile="explicit_states",
            missingness_profile_version=1,
            imputation_policy="median_finite_observed_training_only",
            model_input_shape=(4, 4),
        )
    )

    payload = serialization.serialize_feature_predictions(
        schema,
        torch.tensor([1.25, 2.5]),
    )

    assert payload["feature_schema_hash"] == schema.feature_schema_hash
    assert payload["ordered_feature_names"] == list(schema.ordered_feature_names)
    assert payload["predictions"] == [1.25, 2.5]
    _ = json.dumps(payload, allow_nan=False)


def test_feature_prediction_serialization_rejects_stale_schema_hash() -> None:
    schema = build_feature_schema(
        FeatureSchemaSpec(
            base_feature_names=("pressure",),
            missing_indicator_features=("pressure",),
            absent_indicator_features=("pressure",),
            target_identity="daily_rate",
            target_unit=None,
            preprocessing_schema_version=1,
            preprocessing_profile="synthetic",
            preprocessing_profile_version=1,
            missingness_profile="explicit_states",
            missingness_profile_version=1,
            imputation_policy="median_finite_observed_training_only",
            model_input_shape=(4, 3),
        )
    )
    stale = replace(schema, preprocessing_profile="tampered")

    with pytest.raises(FeatureSchemaContractError) as error:
        _ = serialization.serialize_feature_predictions(stale, [1.0])
    assert error.value.field == "feature_schema_hash"


@pytest.mark.parametrize(
    ("drift", "expected_field"),
    [
        ("order", "ordered_feature_names"),
        ("profile", "preprocessing_profile"),
        ("stale_hash", "feature_schema_hash"),
        ("missing", "metadata"),
    ],
)
def test_checkpoint_schema_drift_rejects_before_state_mutation(
    tmp_path: Path,
    drift: str,
    expected_field: str,
) -> None:
    # Given
    stored_metadata = _checkpoint_metadata()
    source_model = torch.nn.Linear(3, 1)
    source_optimizer = torch.optim.SGD(source_model.parameters(), lr=0.1)
    checkpoint = Trainer.save_checkpoint(
        source_model,
        source_optimizer,
        epoch=3,
        path=tmp_path,
        metadata=None if drift == "missing" else stored_metadata,
    )
    expected_metadata = _checkpoint_metadata()
    if drift == "order":
        expected_metadata = _checkpoint_metadata(feature_names=("flow", "pressure"))
    elif drift == "profile":
        expected_metadata = _checkpoint_metadata(profile="stale_profile")
    elif drift == "stale_hash":
        expected_metadata = copy.deepcopy(expected_metadata)
        expected_metadata["feature_schema_hash"] = "0" * 64

    destination_model = torch.nn.Linear(3, 1)
    destination_optimizer = torch.optim.SGD(
        destination_model.parameters(),
        lr=0.2,
        momentum=0.9,
    )
    destination_model.weight.sum().backward()
    destination_optimizer.step()
    state_hash = _model_state_hash(destination_model)
    optimizer_state_count = len(destination_optimizer.state)

    # When / Then
    with pytest.raises(FeatureSchemaContractError) as error:
        Trainer.load_checkpoint(
            destination_model,
            destination_optimizer,
            checkpoint,
            expected_metadata=expected_metadata,
        )
    assert error.value.field == expected_field
    assert _model_state_hash(destination_model) == state_hash
    assert len(destination_optimizer.state) == optimizer_state_count
    assert optimizer_state_count > 0


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"observed_target_mask": torch.tensor([[1, 0]])},
        {"observed_target_mask": torch.tensor([True])},
    ],
)
def test_missing_or_invalid_observed_target_mask_is_typed_rejection(
    metadata: dict[str, torch.Tensor],
) -> None:
    # Given
    targets = torch.tensor([[1.0, float("nan")]])

    # When / Then
    with pytest.raises(FeatureSchemaContractError):
        trainer_module.observed_target_values(torch.zeros_like(targets), targets, metadata)


def test_observed_target_mask_excludes_unobserved_values_from_training_loss() -> None:
    # Given
    loader = DataLoader(_ObservedForecastDataset(), batch_size=4, shuffle=False)

    # When
    history = Trainer(device="cpu").fit(
        _ConstantForecastModel(),
        loader,
        loader,
        max_epochs=1,
        gradient_clip_val=0.0,
    )

    # Then
    assert history["train_loss"] == pytest.approx([91 / 6])
    assert history["val_loss"] == pytest.approx([91 / 6])


def test_observed_target_mask_excludes_unobserved_evaluation_serialization() -> None:
    # Given
    runner = ExperimentRunner(
        model_class=_ConstantForecastModel,
        dataset=_ObservedForecastDataset(),
        cv_strategy=_SingleSplit(),
        cfg=OmegaConf.create(
            {
                "data": {"task": "forecasting"},
                "training": {"batch_size": 2, "max_epochs": 1},
            }
        ),
        model_kwargs={"task": "forecasting", "n_vars": 2, "horizon": 2},
    )

    # When
    fold = runner.run(use_mlflow=False)["fold_results"][0]
    serialized = make_serializable(fold)

    # Then
    np.testing.assert_array_equal(fold["targets"], np.asarray([4.0, 5.0, 6.0]))
    np.testing.assert_array_equal(fold["predictions"], np.zeros(3))
    assert fold["metrics"]["mae"] == pytest.approx(5.0)
    assert fold["target_observation_count"] == 3
    assert fold["target_exclusion_count"] == 1
    assert fold["observed_target_mask"].tolist() == [[False, True], [True, True]]
    json.dumps(serialized, allow_nan=False)
