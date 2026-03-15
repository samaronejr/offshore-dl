"""Model implementations — all inherit from BaseModel."""

from offshore_dl.models.base import BaseModel, model_summary
from offshore_dl.models.dummy import DummyModel

__all__ = ["BaseModel", "DummyModel", "model_summary"]
