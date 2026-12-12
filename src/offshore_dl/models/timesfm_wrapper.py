"""TimesFM 2.5 PyTorch raw-history adapter (timesfm 2.0.2; no JAX needed)."""
from __future__ import annotations

from typing import Protocol, Unpack

import numpy as np
import torch
from numpy.typing import NDArray

from offshore_dl.models.zero_shot_forecasting import (
    AdapterOptions,
    ForecastResult,
    RawZeroShotModel,
    raw_histories,
)


class TimesFMBackend(Protocol):
    def forecast(self, horizon: int, inputs: list[NDArray[np.float32]]) -> tuple[NDArray[np.float32], NDArray[np.float32]]: ...

try:
    import timesfm as _timesfm_lib
except ImportError:
    _timesfm_lib = None

_TIMESFM_AVAILABLE = _timesfm_lib is not None

MODEL_ID = "google/timesfm-2.5-200m-pytorch"
WEIGHT_REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"


def is_available() -> bool:
    return _TIMESFM_AVAILABLE


class TimesFMWrapper(RawZeroShotModel):
    # The upstream public forecast API performs this preprocessing. Interpolation
    # uses only the supplied causal history, never values in the forecast horizon.
    nan_policy = "upstream_strip_leading_nans_then_linear_interpolation_with_endpoint_fill; reject all-missing history"

    def __init__(self, task: str, n_vars: int, model_name: str = MODEL_ID,
                 revision: str = WEIGHT_REVISION, **kwargs: Unpack[AdapterOptions]):
        super().__init__(task, n_vars, model_name=model_name, revision=revision, **kwargs)
        if not is_available():
            raise ImportError("TimesFM is not installed; install timesfm[torch]==2.0.2")
        self._model: TimesFMBackend | None = None

    def _load_model(self) -> TimesFMBackend:
        if self._model is None:
            if _timesfm_lib is None:
                raise ImportError("TimesFM is not installed; install timesfm[torch]==2.0.2")
            device = self.inference_device

            class ConfiguredTimesFM(_timesfm_lib.TimesFM_2p5_200M_torch):
                def __init__(self, **kwargs):
                    super().__init__(**kwargs)
                    # Upstream auto-selects cuda:0. Set the device BEFORE its
                    # load_checkpoint moves weights, including on CPU-only runs.
                    self.model.device = torch.device(device)
                    self.model.device_count = 1

            model = ConfiguredTimesFM.from_pretrained(
                self.model_name, revision=self.revision,
                force_download=False, torch_compile=False,
            )
            model.compile(_timesfm_lib.ForecastConfig(
                max_context=max(512, self.context_length),
                max_horizon=max(96, self.horizon, self.window_size),
                per_core_batch_size=1,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            ))
            self._model = model
        return self._model

    def forecast(self, histories: object, *, horizon: int | None = None) -> ForecastResult:
        rows = raw_histories(histories)
        n = len(rows)  # upstream pads its input list in place
        length = self.horizon if horizon is None else horizon
        model = self._load_model()
        with torch.inference_mode():
            _point, full = model.forecast(horizon=length, inputs=rows)
        # full[..., 0] is the separate point head. Quantiles 0.1..0.9
        # occupy indices 1..9; q=0.5 is therefore index FIVE, not four.
        return self._result(full[..., 5], n, length, point_output_index=5, backend="torch")
