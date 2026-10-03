from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from typing_extensions import override

from offshore_dl.models.base import BaseModel, FixedFitBatch, OptimizerConfiguration
from offshore_dl.training.trainer import Trainer


class _NumericCompatibilityDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]]
):
    def __len__(self) -> int:
        return 4

    @override
    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        return torch.tensor([[float(index + 1)]]), torch.tensor(index % 2), {}


class _FiniteClassificationModel(BaseModel):
    def __init__(self) -> None:
        super().__init__(task="classification", n_vars=1, class_labels=(0, 1))
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.training_calls = 0

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = x[:, 0, 0] * self.weight
        return torch.stack((-values, values), dim=1)

    @override
    def configure_optimizers(
        self,
        cfg: OptimizerConfiguration | None = None,
    ) -> torch.optim.Optimizer:
        del cfg
        return torch.optim.SGD(self.parameters(), lr=0.1)


class _DetachedNaNFirstLossModel(_FiniteClassificationModel):
    @override
    def training_step(self, batch: FixedFitBatch) -> torch.Tensor:
        self.training_calls += 1
        if self.training_calls == 1:
            return torch.tensor(float("nan"), requires_grad=True)
        return super().training_step(batch)


class _ConnectedNaNFirstLossModel(_FiniteClassificationModel):
    @override
    def training_step(self, batch: FixedFitBatch) -> torch.Tensor:
        self.training_calls += 1
        loss = super().training_step(batch)
        if self.training_calls == 1:
            return loss * float("nan")
        return loss


def _fit_non_opted_model(model: _FiniteClassificationModel) -> tuple[float, float]:
    loader = DataLoader(
        _NumericCompatibilityDataset(),
        batch_size=2,
        shuffle=False,
    )
    history = Trainer(device="cpu").fit(
        model,
        loader,
        loader,
        max_epochs=1,
        gradient_clip_val=0.0,
        classification_class_labels=(0, 1),
    )
    return history["train_loss"][0], float(model.weight.detach())


def test_non_opted_model_skips_detached_nan_loss_without_accumulating_it() -> None:
    # Given: a default model emits a detached NaN only for its first batch.
    model = _DetachedNaNFirstLossModel()

    # When: the parent trainer executes both batches.
    train_loss, weight = _fit_non_opted_model(model)

    # Then: the bad batch is excluded and the remaining update stays finite.
    assert np.isfinite(train_loss)
    assert np.isfinite(weight)
    assert model.training_calls == 2


def test_non_opted_model_skips_connected_nan_loss_without_parameter_corruption() -> (
    None
):
    # Given: a default model emits a graph-connected NaN only for its first batch.
    model = _ConnectedNaNFirstLossModel()

    # When: the parent trainer executes both batches.
    train_loss, weight = _fit_non_opted_model(model)

    # Then: backward never consumes the bad graph and parameters remain finite.
    assert np.isfinite(train_loss)
    assert np.isfinite(weight)
    assert model.training_calls == 2
