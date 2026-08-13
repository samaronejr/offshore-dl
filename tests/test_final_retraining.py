from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from typing import ClassVar, TypeVar
from typing_extensions import override

from offshore_dl.evaluation.cv import TemporalSplitCV
from offshore_dl.models.base import (
    BaseModel,
    FixedFitBatch,
    OptimizerConfiguration,
    ValidationStepResult,
)
from offshore_dl.training import experiment as experiment_module
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.trainer import Trainer


MetadataT = TypeVar("MetadataT")


class _SingleBatchDataset(Dataset):
    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int):
        return torch.tensor([[float(index)]]), torch.tensor([0.0]), {"index": index}


class _BestStateRestoreModel(BaseModel):
    def __init__(self) -> None:
        super().__init__(task="forecasting", n_vars=1)
        self.weight = nn.Parameter(torch.tensor(0.0))
        self.validation_calls = 0

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, -1] * self.weight

    @override
    def configure_optimizers(
        self,
        cfg: OptimizerConfiguration | None = None,
    ) -> torch.optim.Optimizer:
        del cfg
        return torch.optim.SGD(self.parameters(), lr=1.0)

    @override
    def training_step(self, batch: FixedFitBatch) -> torch.Tensor:
        del batch
        return -self.weight

    @override
    def validation_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor, MetadataT],
    ) -> ValidationStepResult[MetadataT]:
        losses = (0.1, 1.0, 2.0)
        loss = torch.tensor(losses[self.validation_calls])
        self.validation_calls += 1
        return {
            "loss": loss,
            "predictions": torch.zeros(1),
            "targets": torch.zeros(1),
            "metadata": batch[2],
        }


class _ForecastDataset(Dataset):
    def __len__(self) -> int:
        return 12

    def __getitem__(self, index: int):
        value = float(index + 1)
        return (
            torch.full((2, 1), value),
            torch.tensor([value]),
            {"target_start": index, "well_id": "well-a"},
        )


class _ForecastModel(BaseModel):
    def __init__(
        self,
        task: str = "forecasting",
        n_vars: int = 1,
        horizon: int = 1,
    ) -> None:
        super().__init__(task=task, n_vars=n_vars)
        self.horizon = horizon
        self.weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features[:, -1, : self.horizon] * self.weight

    def configure_optimizers(self, _cfg=None) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.01)


class _ObservedForecastDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor | int | str]]]
):
    def __len__(self) -> int:
        return 12

    @override
    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor | int | str]]:
        first = float(index * 2 + 1)
        second = float(index * 2 + 2)
        if index == 2:
            second = float("nan")
        elif index == 5:
            first = float("nan")
            second = float("nan")
        targets = torch.tensor([first, second])
        return (
            torch.full((2, 1), float(index + 1)),
            targets,
            {
                "observed_target_mask": torch.isfinite(targets),
                "target_start": index,
                "well_id": "well-a",
            },
        )


class _TargetRecordingForecastModel(BaseModel):
    instances: ClassVar[list[_TargetRecordingForecastModel]] = []

    def __init__(
        self,
        task: str = "forecasting",
        n_vars: int = 1,
        horizon: int = 2,
    ) -> None:
        super().__init__(task=task, n_vars=n_vars)
        self.horizon: int = horizon
        self.weight: nn.Parameter = nn.Parameter(torch.tensor(0.0))
        self.loss_targets: list[torch.Tensor] = []
        type(self).instances.append(self)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = x[:, -1, :1] * self.weight
        return values.repeat(1, self.horizon)

    @override
    def configure_optimizers(
        self,
        cfg: OptimizerConfiguration | None = None,
    ) -> torch.optim.Optimizer:
        del cfg
        return torch.optim.SGD(self.parameters(), lr=0.01)

    @override
    def _compute_loss(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        self.loss_targets.append(targets.detach().cpu().clone())
        return super()._compute_loss(outputs, targets)


class _ZeroShotForecastModel(_ForecastModel):
    is_zero_shot = True

    def training_step(self, _batch: tuple) -> torch.Tensor:
        raise AssertionError("zero-shot final evaluation must not train")

    def configure_optimizers(self, _cfg=None) -> torch.optim.Optimizer:
        raise AssertionError("zero-shot final evaluation must not build an optimizer")


def _training_config():
    return OmegaConf.create(
        {
            "training": {
                "batch_size": 4,
                "max_epochs": 1,
                "early_stopping_patience": 5,
                "gradient_clip_val": 0.0,
                "scheduler": None,
            },
        }
    )


def test_baseline_characterization_inner_fit_restores_best_state() -> None:
    # Given
    model = _BestStateRestoreModel()
    loader = DataLoader(_SingleBatchDataset(), batch_size=1)

    # When
    history = Trainer(device="cpu").fit(
        model,
        loader,
        loader,
        max_epochs=3,
        patience=5,
        gradient_clip_val=0.0,
    )

    # Then
    assert history["best_epoch"] == 0
    assert history["epochs_run"] == 3
    torch.testing.assert_close(model.weight.detach(), torch.tensor(1.0))


@pytest.mark.parametrize(
    ("best_epochs", "expected_budget"),
    [
        ([8, 0, 4], 5),
        ([11, 0, 8, 3], 4),
        ([8.0, 0.0, 4.0], 5),
    ],
)
def test_fixed_epoch_budget_uses_lower_median_best_epoch_plus_one(
    best_epochs: list[int],
    expected_budget: int,
) -> None:
    # Given / When
    budget = Trainer.fixed_epoch_budget(best_epochs)

    # Then
    assert budget == expected_budget


@pytest.mark.parametrize(
    "best_epochs",
    [
        [],
        [True],
        [np.bool_(False)],
        [np.nan],
        [np.inf],
        [-np.inf],
        [-1],
        [1.5],
    ],
)
def test_fixed_epoch_budget_rejects_malformed_fold_history(best_epochs: list) -> None:
    # Given / When / Then
    with pytest.raises(ValueError):
        Trainer.fixed_epoch_budget(best_epochs)


def test_final_retrain_replaces_split_metadata_with_fixed_budget_contract() -> None:
    # Given
    runner = ExperimentRunner(
        model_class=_ForecastModel,
        dataset=_ForecastDataset(),
        cv_strategy=TemporalSplitCV(train_ratio=0.7),
        cfg=_training_config(),
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 1},
    )

    # When
    result = runner.run_nested(
        train_pool=np.arange(10),
        test_indices=np.arange(10, 12),
        use_mlflow=False,
    )

    # Then
    assert "n_retrain_train" not in result
    assert "n_retrain_val" not in result
    assert set(result["retrain_history"]) == {
        "final_fit_metadata_version",
        "fit_mode",
        "train_pool_size",
        "epoch_budget",
        "epoch_reducer",
        "state_selection",
        "scheduler_identity",
        "scheduler_policy",
        "validation_used",
        "epochs_run",
        "final_train_loss",
    }
    assert result["retrain_history"] == {
        "final_fit_metadata_version": 1,
        "fit_mode": "full_pool_fixed_budget",
        "train_pool_size": 10,
        "epoch_budget": 1,
        "epoch_reducer": "lower_median_best_epoch_plus_one",
        "state_selection": "last_epoch",
        "scheduler_identity": "none",
        "scheduler_policy": "no_scheduler",
        "validation_used": False,
        "epochs_run": 1,
        "final_train_loss": result["retrain_history"]["final_train_loss"],
    }
    assert result["retrain_history"]["final_train_loss"] is not None


def test_final_retrain_uses_every_observed_full_pool_target_and_skips_unobserved() -> None:
    # Given
    torch.manual_seed(0)
    _TargetRecordingForecastModel.instances = []
    cfg = _training_config()
    cfg.training.batch_size = 1
    runner = ExperimentRunner(
        model_class=_TargetRecordingForecastModel,
        dataset=_ObservedForecastDataset(),
        cv_strategy=TemporalSplitCV(train_ratio=0.7),
        cfg=cfg,
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 2},
    )

    # When
    result = runner.run_nested(
        train_pool=np.arange(10),
        test_indices=np.arange(10, 12),
        use_mlflow=False,
    )

    # Then
    final_model = _TargetRecordingForecastModel.instances[-1]
    loss_targets = torch.cat(
        [targets.reshape(-1) for targets in final_model.loss_targets]
    )
    expected_observed = torch.tensor(
        [1, 2, 3, 4, 5, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 19, 20],
        dtype=torch.float32,
    )
    torch.testing.assert_close(loss_targets.sort().values, expected_observed)
    assert torch.isfinite(loss_targets).all()
    assert loss_targets.numel() == 17
    assert len(final_model.loss_targets) == 9
    assert result["retrain_history"]["fit_mode"] == "full_pool_fixed_budget"
    assert result["retrain_history"]["train_pool_size"] == 10
    assert result["retrain_history"]["epoch_budget"] == 1
    assert result["retrain_history"]["final_fit_metadata_version"] == 1


def test_final_retrain_rejects_validation_scheduler_before_final_fit_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    cfg = _training_config()
    cfg.training.scheduler = "reduce_on_plateau"
    runner = ExperimentRunner(
        model_class=_ForecastModel,
        dataset=_ForecastDataset(),
        cv_strategy=TemporalSplitCV(train_ratio=0.7),
        cfg=cfg,
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 1},
        forecasting_preprocessing_profile="A1_missing_robust",
    )
    monkeypatch.setattr(
        runner,
        "_run_fold",
        lambda *args, **kwargs: {"metrics": {}, "history": {"best_epoch": 0}},
    )
    monkeypatch.setattr(
        runner,
        "_fit_feature_transform",
        lambda *_args, **_kwargs: pytest.fail("transform fitting mutated final state"),
    )

    # When / Then
    with pytest.raises(ValueError, match="validation-dependent"):
        runner.run_nested(np.arange(10), np.arange(10, 12), use_mlflow=False)


def test_zero_shot_final_retrain_builds_only_test_loader_and_reports_no_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    runner = ExperimentRunner(
        model_class=_ZeroShotForecastModel,
        dataset=_ForecastDataset(),
        cv_strategy=TemporalSplitCV(train_ratio=0.7),
        cfg=_training_config(),
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 1},
        forecasting_preprocessing_profile="A1_missing_robust",
    )
    monkeypatch.setattr(
        runner,
        "_run_fold",
        lambda *args, **kwargs: {"metrics": {}, "history": {"best_epoch": None}},
    )
    loader_indices: list[list[int] | None] = []
    real_data_loader = experiment_module.DataLoader

    def record_loader(dataset, *args, **kwargs):
        indices = getattr(dataset, "indices", None)
        loader_indices.append(list(indices) if indices is not None else None)
        return real_data_loader(dataset, *args, **kwargs)

    monkeypatch.setattr(experiment_module, "DataLoader", record_loader)

    # When
    result = runner.run_nested(
        train_pool=np.arange(10),
        test_indices=np.arange(10, 12),
        use_mlflow=False,
    )

    # Then
    assert loader_indices == [[10, 11]]
    assert result["retrain_history"] == {
        "final_fit_metadata_version": 1,
        "fit_mode": "zero_shot_no_fit",
        "train_pool_size": 10,
        "epoch_budget": None,
        "epoch_reducer": None,
        "state_selection": None,
        "scheduler_identity": None,
        "scheduler_policy": None,
        "validation_used": False,
        "epochs_run": 0,
        "final_train_loss": None,
    }
    assert "n_retrain_train" not in result
    assert "n_retrain_val" not in result
