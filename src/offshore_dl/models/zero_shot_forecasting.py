"""Raw-history contract shared by the three zero-shot forecasting adapters.

Callers must supply physical-scale histories. Remaining NaNs are model inputs,
not A1-scaled features. Stored data can already contain legacy fills; this module
cannot recover their missingness. No forecast target is read here.
"""
from __future__ import annotations

import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict, runtime_checkable

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from offshore_dl.models.base import BaseModel, ModelBatch, OptimizerConfiguration


class AdapterOptions(TypedDict, total=False):
    horizon: int
    window_size: int
    context_length: int
    target_channel: int | None
    device: str
    lr: float
    n_samples: int  # legacy Chronos callers; not used by quantile inference


ForecastSample = tuple[torch.Tensor | NDArray[np.generic], torch.Tensor | NDArray[np.generic], Mapping[str, object]]


@dataclass(frozen=True)
class ForecastResult:
    predictions: NDArray[np.float32]
    metadata: dict[str, str | int | float]


class LegacyTargetScaleError(ValueError):
    """A legacy dataset path cannot establish physical target units."""


@runtime_checkable
class RawForecastDataset(Protocol):
    @property
    def _samples(self) -> Sequence[tuple[int, int]]: ...
    @property
    def _raw_targets(self) -> Sequence[NDArray[np.generic]]: ...
    @property
    def input_window(self) -> int: ...

    def __getitem__(self, index: int) -> ForecastSample: ...


def raw_target_history(dataset: RawForecastDataset, index: int) -> NDArray[np.float32]:
    """Read only the input window from the dataset's preserved raw target.

    Include up to seven preceding rows solely to seed bounded causal fill at
    the left edge. Never fill a gap for more than seven consecutive days and
    never read the target horizon (or a configured gap after the input).
    """
    if getattr(dataset, "target_col", None) == "BORE_OIL_VOL":
        raise LegacyTargetScaleError(
            "Legacy Volve target history has a logged/unsupported scale; "
            "use scripts.run_zero_shot_evaluation's explicit physical-scale path"
        )
    well, start = dataset._samples[index]
    left = max(0, start - 7)
    values = np.array(dataset._raw_targets[well][left : start + dataset.input_window], dtype=np.float32, copy=True)
    last = np.nan
    missing = 0
    for i, value in enumerate(values):
        if np.isnan(value):
            missing += 1
            if missing <= 7:
                values[i] = last
        else:
            last = value
            missing = 0
    return values[start - left :]


class RawTargetSubset(Dataset[ForecastSample]):
    """BaseModel runner compatibility without sending transformed features."""

    def __init__(self, dataset: RawForecastDataset, indices: Sequence[int]):
        self.dataset = dataset
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, offset: int) -> ForecastSample:
        index = int(self.indices[offset])
        _features, target, metadata = self.dataset[index]
        return torch.from_numpy(raw_target_history(self.dataset, index)), target, metadata


def raw_histories(histories: object) -> list[NDArray[np.float32]]:
    """Validate/copy boundary input; never interpolate or mutate caller data."""
    if not isinstance(histories, (Sequence, np.ndarray)) or isinstance(histories, (str, bytes)):
        raise ValueError("raw target histories must be 1-D arrays or a sequence of them")
    if isinstance(histories, np.ndarray) and histories.ndim == 1:
        histories = [histories]
    rows = [np.array(row, dtype=np.float32, copy=True) for row in histories]
    if not rows:
        raise ValueError("raw target histories must not be empty")
    for row in rows:
        if row.ndim != 1 or not row.size:
            raise ValueError("each raw target history must be a nonempty 1-D array")
        if np.isinf(row).any() or not np.isfinite(row).any():
            raise ValueError("raw target history must have finite observations and no infinity")
    return rows


class RawZeroShotModel(BaseModel):
    """BaseModel bridge. Forecasting tensors are (batch, raw_history), not A1.

    For legacy (batch, time, features) batches, predict requires a separate
    raw_target_history in each metadata row. target_channel is retained for
    caller compatibility but is NEVER used to read transformed feature data.
    """

    is_zero_shot = True
    nan_policy: str

    def __init__(self, task: str, n_vars: int, *, model_name: str, revision: str,
                 horizon: int = 30, window_size: int = 90, context_length: int = 512,
                 target_channel: int | None = None, device: str = "cpu", lr: float = 0.001,
                 **kwargs: object):
        if task == "classification":
            raise ValueError("Zero-shot forecasting adapters do not support classification")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("revision must be a pinned 40-character Hugging Face commit SHA")
        if horizon < 1 or window_size < 1 or context_length < 1:
            raise ValueError("horizon, window_size and context_length must be positive")
        super().__init__(task=task, n_vars=n_vars)
        self.model_name = model_name
        self.revision = revision
        self.horizon = horizon
        self.window_size = window_size
        self.context_length = context_length
        self.target_channel = target_channel
        self.inference_device = str(torch.device(device))
        self.lr = lr
        self._dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.last_forecast_metadata: dict[str, str | int | float] | None = None

    def _result(self, predictions: NDArray[np.generic], n: int, horizon: int,
                **extra: str | int | float) -> ForecastResult:
        values = np.asarray(predictions, dtype=np.float32)
        if values.shape != (n, horizon) or not np.isfinite(values).all():
            raise ValueError(f"invalid forecast output: expected finite {(n, horizon)}, got {values.shape}")
        metadata = {
            "model_id": self.model_name, "weight_revision": self.revision,
            "input_scale": "raw", "point_quantile": 0.5,
            "nan_policy": self.nan_policy, "device": self.inference_device,
            **extra,
        }
        self.last_forecast_metadata = metadata
        return ForecastResult(values, metadata)

    def forecast(self, histories: object, *, horizon: int | None = None) -> ForecastResult:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.task == "anomaly":
            # Preserve the legacy per-channel NEXT-window forecast interface;
            # this is not reconstruction and is not Wave 9 evaluation.
            predictions = [self.forecast(x[:, :, ch].detach().cpu().numpy(), horizon=self.window_size).predictions
                           for ch in range(self.n_vars)]
            return torch.as_tensor(np.stack(predictions, axis=-1), device=x.device)
        if x.ndim != 2:
            raise ValueError("forecasting requires raw target history, not a feature tensor")
        result = self.forecast(x.detach().cpu().numpy())
        return torch.as_tensor(result.predictions, device=x.device)

    def predict(self, batch: ModelBatch) -> torch.Tensor:
        features, _targets, metadata = batch
        if self.task == "anomaly" or features.ndim == 2:
            return self.forward(features)
        if isinstance(metadata, Mapping):
            histories = metadata.get("raw_target_history")
            if isinstance(histories, torch.Tensor):
                histories = histories.detach().cpu().numpy()
        else:
            histories = [row.get("raw_target_history") for row in metadata]
            if any(row is None for row in histories):
                histories = None
        if histories is None:
            raise ValueError("forecasting feature batches require separate raw_target_history metadata")
        result = self.forecast(histories)
        return torch.as_tensor(result.predictions, device=features.device)

    def training_step(self, batch: ModelBatch) -> torch.Tensor:
        warnings.warn("Foundation model is zero-shot - training_step is a no-op", stacklevel=2)
        return torch.zeros((), device=batch[0].device, requires_grad=True)

    def configure_optimizers(self, cfg: OptimizerConfiguration | None = None) -> torch.optim.Optimizer:
        return torch.optim.SGD([self._dummy], lr=self.lr)
