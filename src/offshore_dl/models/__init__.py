"""Model implementations — all inherit from BaseModel."""

from offshore_dl.models.base import BaseModel, model_summary
from offshore_dl.models.deeponet import DeepONetModel
from offshore_dl.models.dummy import DummyModel
from offshore_dl.models.lstm import LSTMModel
from offshore_dl.models.patchtst import PatchTSTModel

__all__ = [
    "BaseModel",
    "DeepONetModel",
    "DummyModel",
    "LSTMModel",
    "PatchTSTModel",
    "model_summary",
]
