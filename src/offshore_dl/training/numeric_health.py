"""Typed fail-closed evidence for model numeric corruption."""

from __future__ import annotations

from enum import StrEnum

from typing_extensions import override


class NumericBoundary(StrEnum):
    NORMALIZED_INPUT = "normalized_input"
    INITIALIZED_LOGITS = "initialized_logits"
    INITIALIZED_LOSS = "initialized_loss"
    GRADIENTS = "gradients"
    POST_STEP_PARAMETERS = "post_step_parameters"
    OPTIMIZER_STATE = "optimizer_state"
    FOLD_LOGITS = "fold_logits"
    HELDOUT_LOGITS = "heldout_logits"


class NumericHealthError(RuntimeError):
    """A named producer boundary emitted NaN or infinity."""

    boundary: NumericBoundary
    tensor_name: str

    def __init__(self, boundary: NumericBoundary, tensor_name: str) -> None:
        super().__init__()
        self.boundary = boundary
        self.tensor_name = tensor_name

    @override
    def __str__(self) -> str:
        return f"non-finite tensor at {self.boundary.value}: {self.tensor_name}"
