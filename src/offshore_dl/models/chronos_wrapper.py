"""Chronos-2 raw-scale, median forecasting with optional past-only covariates."""
from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import NotRequired, Protocol, TypedDict, Unpack, runtime_checkable

import numpy as np
import torch
from numpy.typing import NDArray

from offshore_dl.models.zero_shot_forecasting import (
    AdapterOptions,
    ForecastResult,
    RawZeroShotModel,
    raw_histories,
)


class ChronosInput(TypedDict):
    target: NDArray[np.float32]
    past_covariates: NotRequired[dict[str, NDArray[np.float32]]]


@runtime_checkable
class ChronosBackend(Protocol):
    def predict_quantiles(self, inputs: list[ChronosInput], prediction_length: int,
                          quantile_levels: list[float], *, context_length: int
                          ) -> tuple[list[torch.Tensor], list[torch.Tensor]]: ...

MODEL_ID = "amazon/chronos-2"
WEIGHT_REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"


class ChronosWrapper(RawZeroShotModel):
    nan_policy = "native_nan_mask; preserve remaining gaps; reject all-missing history"

    def __init__(self, task: str, n_vars: int, model_name: str = MODEL_ID,
                 revision: str = WEIGHT_REVISION, **kwargs: Unpack[AdapterOptions]):
        super().__init__(task, n_vars, model_name=model_name, revision=revision, **kwargs)
        self._pipeline: ChronosBackend | None = None

    def _load_pipeline(self) -> ChronosBackend:
        if self._pipeline is None:
            chronos = importlib.import_module("chronos")

            pipeline = chronos.Chronos2Pipeline.from_pretrained(
                self.model_name, revision=self.revision,
                device_map=self.inference_device, dtype=torch.float32,
            )
            if not isinstance(pipeline, ChronosBackend):
                raise TypeError("Chronos loaded pipeline does not implement predict_quantiles")
            self._pipeline = pipeline
        return self._pipeline

    def forecast(self, histories: object, *,
                 past_covariates: Sequence[Mapping[str, NDArray[np.generic]]] | None = None,
                 horizon: int | None = None) -> ForecastResult:
        """Return raw-scale q=0.5 forecasts and provenance.

        There is intentionally no future_covariates parameter or **kwargs:
        even future_covariates=None is rejected before inference.
        """
        rows = raw_histories(histories)
        length = self.horizon if horizon is None else horizon
        inputs: list[ChronosInput] = [{"target": row} for row in rows]
        if past_covariates is not None:
            if len(past_covariates) != len(rows):
                raise ValueError("past covariate batch length must match target histories")
            for item, row, covariates in zip(inputs, rows, past_covariates, strict=True):
                past = {}
                for name, values in covariates.items():
                    values = np.array(values, dtype=np.float32, copy=True)
                    if values.ndim != 1 or len(values) != len(row):
                        raise ValueError("past covariate length must equal the target history length")
                    if np.isinf(values).any():
                        raise ValueError("past covariates cannot contain infinity")
                    past[name] = values
                item["past_covariates"] = past
        pipeline = self._load_pipeline()
        with torch.inference_mode():
            quantiles, _mean = pipeline.predict_quantiles(
                inputs, prediction_length=length, quantile_levels=[0.5],
                context_length=self.context_length,
            )
        predictions = np.stack([q[0, :, 0].detach().cpu().numpy() for q in quantiles])
        return self._result(predictions, len(rows), length, point_output_index=0,
                            inputs="past_only_covariates" if past_covariates is not None else "univariate")
