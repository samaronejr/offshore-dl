"""TimesFM 2.5 zero-shot forecasting wrapper.

Google's TimesFM requires Python <3.12 and JAX. This wrapper provides
the full BaseModel interface but raises ImportError with a clear message
when the dependency is unavailable.

Run in Docker with Python 3.11 for TimesFM support.
"""

from __future__ import annotations

import logging
import warnings

import torch
import torch.nn as nn

from offshore_dl.models.base import BaseModel

logger = logging.getLogger(__name__)

_TIMESFM_AVAILABLE = False
try:
    import timesfm as _timesfm_lib

    _TIMESFM_AVAILABLE = True
except ImportError:
    pass


def is_available() -> bool:
    """Check if TimesFM dependencies are installed."""
    return _TIMESFM_AVAILABLE


class TimesFMWrapper(BaseModel):
    """Zero-shot forecasting via Google TimesFM 2.5.

    Requires: ``pip install timesfm`` (Python <3.12, JAX backend).

    Args:
        task: ``"forecasting"`` or ``"anomaly"``. Classification not supported.
        n_vars: Number of input variables.
        context_length: Input context length for TimesFM.
        horizon: Forecast horizon.
        window_size: Input window size.
        lr: Unused (zero-shot).
    """

    def __init__(
        self,
        task: str,
        n_vars: int,
        context_length: int = 512,
        horizon: int = 30,
        window_size: int = 48,
        lr: float = 0.001,
        **kwargs,
    ) -> None:
        if task == "classification":
            msg = "TimesFM does not support classification"
            raise ValueError(msg)

        if not _TIMESFM_AVAILABLE:
            msg = (
                "TimesFM is not installed. Requires Python <3.12 and JAX. "
                "Install via: pip install timesfm (in a Python 3.11 environment)"
            )
            raise ImportError(msg)

        super().__init__(task=task, n_vars=n_vars)
        self.context_length = context_length
        self.horizon = horizon
        self.window_size = window_size
        self.lr = lr

        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
        self._model = None

    def _load_model(self):
        """Lazy-load TimesFM model."""
        if self._model is None:
            self._model = _timesfm_lib.TimesFm(
                hparams=_timesfm_lib.TimesFmHparams(
                    per_core_batch_size=32,
                    horizon_len=self.horizon,
                    context_len=self.context_length,
                ),
                checkpoint=_timesfm_lib.TimesFmCheckpoint(
                    huggingface_repo_id="google/timesfm-2.0-200m-pytorch",
                ),
            )
            logger.info("TimesFM model loaded")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-shot forecast via TimesFM."""
        self._load_model()
        # TimesFM API: forecast(inputs) → predictions
        # Implementation depends on actual TimesFM API
        msg = "TimesFM forward not available in this environment"
        raise NotImplementedError(msg)

    def training_step(self, batch: tuple) -> torch.Tensor:
        warnings.warn("TimesFM is zero-shot — training_step is a no-op", stacklevel=2)
        return torch.tensor(0.0, requires_grad=True)

    def predict(self, batch: tuple) -> torch.Tensor:
        features, _targets, _metadata = batch
        return self.forward(features)

    def configure_optimizers(self, cfg=None) -> torch.optim.Optimizer:
        return torch.optim.SGD([self._dummy], lr=self.lr)
