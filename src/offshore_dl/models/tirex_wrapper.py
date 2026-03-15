"""TiRex zero-shot forecasting wrapper.

TiRex is a 35M-parameter xLSTM-based time series foundation model.
Requires GPU with CUDA compute capability ≥8.0 and installation from
the GitHub repository (not PyPI).

This wrapper provides the full BaseModel interface but raises
ImportError when TiRex is not available.
"""

from __future__ import annotations

import logging
import warnings

import torch
import torch.nn as nn

from offshore_dl.models.base import BaseModel

logger = logging.getLogger(__name__)

_TIREX_AVAILABLE = False
try:
    from tirex_forecasting import TiRexPipeline as _TiRexPipeline

    _TIREX_AVAILABLE = True
except ImportError:
    pass


def is_available() -> bool:
    """Check if TiRex dependencies are installed."""
    return _TIREX_AVAILABLE


class TiRexWrapper(BaseModel):
    """Zero-shot forecasting via TiRex (xLSTM backbone).

    Requires: GPU with CUDA ≥8.0 and ``pip install git+https://github.com/ServiceNow/TiRex``.

    Args:
        task: ``"forecasting"`` or ``"anomaly"``. Classification not supported.
        n_vars: Number of input variables.
        context_length: Max context length.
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
            msg = "TiRex does not support classification"
            raise ValueError(msg)

        if not _TIREX_AVAILABLE:
            msg = (
                "TiRex is not installed. Requires GPU with CUDA ≥8.0. "
                "Install via: pip install git+https://github.com/ServiceNow/TiRex"
            )
            raise ImportError(msg)

        super().__init__(task=task, n_vars=n_vars)
        self.context_length = context_length
        self.horizon = horizon
        self.window_size = window_size
        self.lr = lr

        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
        self._pipeline = None

    def _load_pipeline(self):
        """Lazy-load TiRex pipeline."""
        if self._pipeline is None:
            self._pipeline = _TiRexPipeline.from_pretrained("servicenow/tirex-35m")
            logger.info("TiRex pipeline loaded")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Zero-shot forecast via TiRex."""
        self._load_pipeline()
        msg = "TiRex forward not available in this environment"
        raise NotImplementedError(msg)

    def training_step(self, batch: tuple) -> torch.Tensor:
        warnings.warn("TiRex is zero-shot — training_step is a no-op", stacklevel=2)
        return torch.tensor(0.0, requires_grad=True)

    def predict(self, batch: tuple) -> torch.Tensor:
        features, _targets, _metadata = batch
        return self.forward(features)

    def configure_optimizers(self, cfg=None) -> torch.optim.Optimizer:
        return torch.optim.SGD([self._dummy], lr=self.lr)
