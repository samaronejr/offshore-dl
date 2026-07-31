from __future__ import annotations

from typing import Protocol, TypeAlias, TypedDict, final
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset
from typing_extensions import override

from offshore_dl.evaluation.cv import TemporalSplitCV
from offshore_dl.evaluation.aggregation import MetricContainerInput
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.models.dummy import DummyModel
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.trainer import FinalFitConfigurationError, Trainer

BatchMetadata: TypeAlias = dict[str, int | str]
Batch: TypeAlias = tuple[torch.Tensor, torch.Tensor, BatchMetadata]


class _ForecastDataset(Dataset[Batch]):
    def __len__(self) -> int:
        return 12

    @override
    def __getitem__(self, index: int) -> Batch:
        value = float(index + 1)
        return (
            torch.full((2, 1), value),
            torch.tensor([value]),
            {"target_start": index, "well_id": "well-a"},
        )


class _CheckpointHistory(TypedDict):
    best_metric: float | None
    best_epoch: int | None


class _FittingTrainer(Protocol):
    def fit(
        self,
        model: nn.Module,
        train_loader: DataLoader[Batch],
        val_loader: DataLoader[Batch],
    ) -> _CheckpointHistory: ...


class _NestedRunner(Protocol):
    def run_nested(
        self,
        train_pool: npt.NDArray[np.int_],
        test_indices: npt.NDArray[np.int_],
        experiment_name: str | None = None,
        use_mlflow: bool = False,
    ) -> JsonObject: ...


@final
class _MetricTrainer(Trainer):
    def __init__(self, cfg: DictConfig, metric: bool | float) -> None:
        super().__init__(cfg=cfg, device="cpu")
        self.metric: bool | float = metric

    @override
    def _compute_validation_metrics(
        self,
        model: nn.Module,
        checkpoint_metric: str,
        predictions: list[torch.Tensor],
        targets: list[torch.Tensor],
        instance_ids: list[object | None] | None = None,
    ) -> dict[str, MetricContainerInput]:
        _ = model, checkpoint_metric, predictions, targets, instance_ids
        return {"f1_macro": self.metric}


def _training_config() -> DictConfig:
    return OmegaConf.create(
        {
            "training": {
                "batch_size": 4,
                "max_epochs": 1,
                "early_stopping_patience": 5,
                "gradient_clip_val": 0.0,
                "scheduler": None,
                "checkpoint_metric": "f1_macro",
                "checkpoint_mode": "max",
            },
        }
    )


def _unavailable_metrics(
    trainer: Trainer,
    model: nn.Module,
    checkpoint_metric: str,
    predictions: list[torch.Tensor],
    targets: list[torch.Tensor],
    instance_ids: list[object | None] | None = None,
) -> dict[str, MetricContainerInput]:
    _ = trainer, model, checkpoint_metric, predictions, targets, instance_ids
    return {"f1_macro": True}


def _run_nested(
    runner: _NestedRunner,
    train_pool: npt.NDArray[np.int_],
    test_indices: npt.NDArray[np.int_],
) -> JsonObject:
    return runner.run_nested(train_pool, test_indices, use_mlflow=False)


def test_trainer_leaves_all_unavailable_checkpoint_history_unselected() -> None:
    dataset = _ForecastDataset()
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    trainer: _FittingTrainer = _MetricTrainer(_training_config(), True)
    history = trainer.fit(
        DummyModel(task="forecasting", n_vars=1, horizon=1),
        loader,
        loader,
    )

    assert history["best_metric"] is None
    assert history["best_epoch"] is None


@pytest.mark.parametrize("metric", [0.0, -0.25])
def test_trainer_preserves_finite_nonpositive_checkpoint_metrics(metric: float) -> None:
    dataset = _ForecastDataset()
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    trainer: _FittingTrainer = _MetricTrainer(_training_config(), metric)
    history = trainer.fit(
        DummyModel(task="forecasting", n_vars=1, horizon=1),
        loader,
        loader,
    )

    assert history["best_metric"] == metric
    assert history["best_epoch"] == 0


def test_fixed_epoch_budget_ignores_unavailable_when_valid_history_exists() -> None:
    assert Trainer.fixed_epoch_budget([None, 4, None, 2]) == 3


def test_fixed_epoch_budget_rejects_all_unavailable_history() -> None:
    with pytest.raises(FinalFitConfigurationError, match="valid checkpoint epoch"):
        _ = Trainer.fixed_epoch_budget([None, None])


def test_experiment_runner_never_starts_final_fit_from_unavailable_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner: _NestedRunner = ExperimentRunner(
        model_class=DummyModel,
        dataset=_ForecastDataset(),
        cv_strategy=TemporalSplitCV(train_ratio=0.7),
        cfg=_training_config(),
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 1},
    )
    final_fit = Mock(side_effect=AssertionError("final fit must not start"))
    monkeypatch.setattr(Trainer, "_compute_validation_metrics", _unavailable_metrics)
    monkeypatch.setattr(Trainer, "fit_fixed_epochs", final_fit)

    with pytest.raises(FinalFitConfigurationError, match="valid checkpoint epoch"):
        _ = _run_nested(runner, np.arange(10), np.arange(10, 12))

    final_fit.assert_not_called()
