"""Gating and input-normalization mechanics for FKMADModel."""

from __future__ import annotations

from typing import Final, Literal, assert_never

import torch
import torch.nn as nn

from offshore_dl.models.base import instance_normalize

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
            return instance_normalize(x)
        case "off":
            return x
        case "gated":
            assert gate_logit is not None, "gated mode requires input_norm_gate_logit"
            alpha = torch.sigmoid(gate_logit)
            return alpha * instance_normalize(x) + (1 - alpha) * x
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
