from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from typing import TypeVar
from omegaconf import OmegaConf

from offshore_dl.data.classification_transforms import (
    fit_classification_window_transform,
    infer_channel_policy,
)
from offshore_dl.evaluation.cv import TemporalSplitCV
from offshore_dl.evaluation.scalar_metric import is_json_object
from offshore_dl.models.base import (
    BaseModel,
    FixedFitBatch,
    OptimizerConfiguration,
    ValidationStepResult,
)
from offshore_dl.training.experiment import ExperimentRunner

MetadataT = TypeVar("MetadataT")


class TinyDataset:
    def __init__(self, windows):
        self.windows = [torch.as_tensor(w, dtype=torch.float32) for w in windows]

    def __getitem__(self, idx):
        return self.windows[idx], int(idx % 2), {
            "idx": idx,
            "instance_id": f"event-{idx}",
        }

    def __len__(self):
        return len(self.windows)


class _RecordingClassificationModel(BaseModel):
    instances: list[_RecordingClassificationModel] = []

    def __init__(self, task: str, n_vars: int, n_classes: int) -> None:
        super().__init__(
            task=task,
            n_vars=n_vars,
        )
        self.n_classes = n_classes
        self.weight = nn.Parameter(torch.tensor(0.0))
        self.seen_indices: list[int] = []
        self.validation_calls = 0
        type(self).instances.append(self)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        score = features.mean(dim=(1, 2)) * 0.0 + self.weight
        return torch.stack((-score, score), dim=1)

    def training_step(self, batch: FixedFitBatch) -> torch.Tensor:
        indices = batch[2]["idx"]
        if not isinstance(indices, torch.Tensor):
            raise TypeError("collated index metadata must be a tensor")
        self.seen_indices.extend(int(index) for index in indices.unbind())
        return super().training_step(batch)

    def validation_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor, MetadataT],
    ) -> ValidationStepResult[MetadataT]:
        self.validation_calls += 1
        return super().validation_step(batch)

    def configure_optimizers(
        self,
        cfg: OptimizerConfiguration | None = None,
    ) -> torch.optim.Optimizer:
        del cfg
        return torch.optim.SGD(self.parameters(), lr=0.05)


def test_infer_channel_policy_keeps_estado_channels_as_state():
    policy = infer_channel_policy(
        4,
        ["P-PDG", "ESTADO-M1", "QGL", "ESTADO-XO"],
    )

    assert policy.continuous_indices == (0, 2)
    assert policy.state_indices == (1, 3)


def test_robust_transform_fits_train_indices_only_and_preserves_state_channel():
    train = np.array([[1.0, 0.0], [2.0, 1.0], [100.0, 0.0]])
    heldout = np.array([[1000.0, 1.0], [2000.0, 0.0], [3000.0, 1.0]])
    dataset = TinyDataset([train, heldout])

    transform = fit_classification_window_transform(
        dataset,
        [0],
        profile="robust_clip_scale",
        sensor_columns=["P-PDG", "ESTADO-M1"],
        clip_quantiles=(0.0, 100.0),
    )
    out = transform.transform_tensor(torch.as_tensor(heldout, dtype=torch.float32))

    # Continuous channel uses train median/IQR; heldout values are clipped to the
    # train max and therefore do not reveal heldout magnitudes to fit stats.
    assert torch.isfinite(out).all()
    assert out[:, 0].max().item() <= (100.0 - 2.0) / 49.5 + 1e-6
    # State channel passes through unchanged by explicit policy.
    assert torch.equal(out[:, 1], torch.as_tensor([1.0, 0.0, 1.0]))
    assert transform.metadata()["transform_fit_scope"] == "train_only"


def test_delta_rolling_profile_appends_only_continuous_auxiliary_channels():
    time = np.arange(32, dtype=np.float32)
    window = np.column_stack(
        [
            1.0 + 2.0 * time,
            (time % 2).astype(np.float32),
            10.0 + 10.0 * time,
        ]
    )
    dataset = TinyDataset([window])

    transform = fit_classification_window_transform(
        dataset,
        [0],
        profile="delta_rolling",
        sensor_columns=["P-PDG", "ESTADO-M1", "QGL"],
        rolling_window=2,
    )
    out = transform.transform_tensor(torch.as_tensor(window, dtype=torch.float32))

    # Original 3 vars + delta/rolling mean/rolling std for 2 continuous vars.
    assert out.shape == (32, 9)
    # First causal delta is zero; second delta uses only t and t-1.
    assert torch.equal(out[0, 3:5], torch.zeros(2))
    assert torch.equal(out[1, 3:5], torch.as_tensor([2.0, 10.0]))
    assert transform.output_n_vars == 9


def test_delta_rolling_rejects_short_feature_matrices():
    dataset = TinyDataset([np.ones((14, 3), dtype=np.float32)])

    with pytest.raises(ValueError, match="raw temporal windows"):
        fit_classification_window_transform(dataset, [0], profile="delta_rolling")


def test_final_retrain_fits_classification_transform_and_weights_on_full_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    dataset = TinyDataset(
        [np.full((4, 1), value, dtype=np.float32) for value in (1, 2, 3, 4, 5, 6, 1000, 2000)]
    )
    cfg = OmegaConf.create(
        {
            "training": {
                "batch_size": 3,
                "max_epochs": 1,
                "gradient_clip_val": 0.0,
                "scheduler": None,
            }
        }
    )
    runner = ExperimentRunner(
        model_class=_RecordingClassificationModel,
        dataset=dataset,
        cv_strategy=TemporalSplitCV(train_ratio=0.7),
        cfg=cfg,
        model_kwargs={"task": "classification", "n_vars": 1, "n_classes": 2},
        classification_preprocessing_profile="robust_clip_scale",
    )
    monkeypatch.setattr(
        runner,
        "_run_fold",
        lambda fold_idx, *args, **kwargs: {
            "fold_idx": fold_idx,
            "metrics": {"accuracy": 0.5},
            "history": {"best_epoch": 1},
        },
    )
    class_weight_indices: list[int] = []
    compute_class_weights = runner._compute_class_weights

    def record_class_weights(dataset_arg, train_indices, **kwargs):
        class_weight_indices.extend(train_indices)
        return compute_class_weights(dataset_arg, train_indices, **kwargs)

    monkeypatch.setattr(runner, "_compute_class_weights", record_class_weights)
    _RecordingClassificationModel.instances.clear()

    # When
    result = runner.run_nested(np.arange(6), np.arange(6, 8), use_mlflow=False)

    # Then
    model = _RecordingClassificationModel.instances[-1]
    assert class_weight_indices == list(range(6))
    assert len(model.seen_indices) == 12
    assert all(
        sorted(model.seen_indices[offset : offset + 6]) == list(range(6))
        for offset in (0, 6)
    )
    assert model.validation_calls == 0
    assert result["retrain_history"]["epoch_budget"] == 2
    metadata = result["preprocessing_metadata"]
    assert is_json_object(metadata)
    assert metadata["fit_indices_count"] == 6
    robust_stats = metadata["robust_stats"]
    assert is_json_object(robust_stats)
    assert robust_stats["median"] == pytest.approx([3.5])
