"""TiRex median forecasting (tirex-ts 1.4.2, NXAI Community License)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Protocol, Unpack, runtime_checkable

import torch

from offshore_dl.models.zero_shot_forecasting import (
    AdapterOptions,
    ForecastResult,
    RawZeroShotModel,
    raw_histories,
)


class TiRexConfig(Protocol):
    @property
    def quantiles(self) -> Sequence[float]: ...


@runtime_checkable
class TiRexBackend(Protocol):
    @property
    def config(self) -> TiRexConfig: ...
    def forecast(self, context: list[torch.Tensor], prediction_length: int) -> tuple[torch.Tensor, torch.Tensor]: ...

try:
    from tirex import load_model as _tirex_load_model
except ImportError:
    _tirex_load_model = None

_TIREX_AVAILABLE = _tirex_load_model is not None

MODEL_ID = "NX-AI/TiRex"
WEIGHT_REVISION = "63c740922493f5fbe60b277609ec62babfba2762"


def is_available() -> bool:
    return _TIREX_AVAILABLE


class TiRexWrapper(RawZeroShotModel):
    nan_policy = "native_nan_mask; preserve remaining gaps; reject all-missing history"

    def __init__(self, task: str, n_vars: int, model_name: str = MODEL_ID,
                 revision: str = WEIGHT_REVISION, backend: Literal["cuda", "torch"] = "cuda",
                 **kwargs: Unpack[AdapterOptions]):
        super().__init__(task, n_vars, model_name=model_name, revision=revision, **kwargs)
        if not is_available():
            raise ImportError("TiRex is not installed; install tirex-ts==1.4.2")
        if backend not in {"torch", "cuda"}:
            raise ValueError("TiRex backend must be torch or cuda")
        self.requested_backend = backend
        self.backend: Literal["cuda", "torch"] = backend
        self.backend_fallback_reason = "none"
        if backend == "cuda":
            from tirex.base import xlstm_available
            if not self.inference_device.startswith("cuda"):
                self.backend = "torch"
                self.backend_fallback_reason = "cpu_device"
            elif not xlstm_available():
                self.backend = "torch"
                self.backend_fallback_reason = "xlstm_not_installed"
        self._model: TiRexBackend | None = None

    def _load_model(self) -> TiRexBackend:
        if self._model is None:
            if _tirex_load_model is None:
                raise ImportError("TiRex is not installed; install tirex-ts==1.4.2")
            model = _tirex_load_model(
                self.model_name, backend=self.backend, device=self.inference_device,
                hf_kwargs={"revision": self.revision},
            )
            if not isinstance(model, TiRexBackend):
                raise TypeError("TiRex loaded model does not implement the forecast/config API")
            self._model = model
        return self._model

    def forecast(self, histories: object, *, horizon: int | None = None) -> ForecastResult:
        rows = raw_histories(histories)
        length = self.horizon if horizon is None else horizon
        model = self._load_model()
        context = [torch.from_numpy(row[-self.context_length:]) for row in rows]
        with torch.inference_mode():
            quantiles, _mean = model.forecast(context=context, prediction_length=length)
        index = model.config.quantiles.index(0.5)
        predictions = quantiles[..., index].detach().cpu().numpy()
        return self._result(predictions, len(rows), length, point_output_index=index,
                            backend=self.backend, requested_backend=self.requested_backend,
                            backend_fallback_reason=self.backend_fallback_reason,
                            license="NXAI Community License (other)")
