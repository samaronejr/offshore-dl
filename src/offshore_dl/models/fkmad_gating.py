"""Gating and input-normalization mechanics for FKMADModel."""

from __future__ import annotations

from typing import Final, Literal, assert_never

import torch
import torch.nn as nn

from offshore_dl.models.base import (
    INSTANCE_NORM_CLAMP_VALUE,
    normalize_raw_sequence_or_keep_features,
)

InputNormMode = Literal["instance", "off", "gated"]
INPUT_NORM_MODES: Final = ("instance", "off", "gated")
GATED_INPUT_NORM_LOGIT_INIT: Final = 2.944439


def register_input_norm_gate(module: nn.Module, mode: InputNormMode) -> None:
    """Attach the trainable scalar gate parameter when gated mode is active."""
    match mode:
        case "gated":
            module.register_parameter(
                "input_norm_gate_logit",
                nn.Parameter(torch.tensor(GATED_INPUT_NORM_LOGIT_INIT)),
            )
        case "instance" | "off":
            return
        case unreachable:
            assert_never(unreachable)


def apply_input_norm_mode(
    x: torch.Tensor,
    mode: InputNormMode,
    gate_logit: torch.Tensor | None,
) -> torch.Tensor:
    """Apply the selected FK-MAD input-normalization mode."""
    match mode:
        case "instance":
            return normalize_raw_sequence_or_keep_features(x)
        case "off":
            return x
        case "gated":
            assert gate_logit is not None, "gated mode requires input_norm_gate_logit"
            alpha = torch.sigmoid(gate_logit)
            normalized = normalize_raw_sequence_or_keep_features(x)
            bypass = x.clamp(-INSTANCE_NORM_CLAMP_VALUE, INSTANCE_NORM_CLAMP_VALUE)
            return (alpha * normalized + (1 - alpha) * bypass).clamp(
                -INSTANCE_NORM_CLAMP_VALUE,
                INSTANCE_NORM_CLAMP_VALUE,
            )
        case unreachable:
            assert_never(unreachable)


class GatedSharpeningTemperature(nn.Module):
    """Element-wise gating that sharpens temporal contrast (Wang et al. Eq. 7)."""

    def __init__(self, d_model: int, gamma_z_init: float = 1.0) -> None:
        super().__init__()
        self.gamma_z = nn.Parameter(torch.tensor(gamma_z_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply gated sharpening to a ``(B, L, d_model)`` tensor."""
        mean_t = x.mean(dim=1, keepdim=True).detach()
        z_prime = self.gamma_z * (x - mean_t)
        return x * torch.sigmoid(z_prime)
