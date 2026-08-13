"""FKM-AD supervised fault-classification adaptation.

This implementation retains the Wang et al. (2025, arXiv:2511.15083)
Fourier-KAN, Mamba, gated-sharpening, and attention-pooling blocks, but
replaces the original energy-anomaly objective with a supervised
cross-entropy/focal-loss classification head for 10 offshore fault classes.

**CUDA required** — Mamba (mamba_ssm) has no CPU backend.

Sub-modules:
    - FourierKANProjection: learnable Fourier basis expansion with low-rank projection
    - GatedSharpeningTemperature: element-wise gating that sharpens temporal contrast
    - FKMADModel: full pipeline inheriting BaseModel
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

try:
    from mamba_ssm import Mamba
except ImportError:
    from mamba_ssm.modules.mamba_simple import Mamba  # older mamba_ssm

from offshore_dl.models.base import BaseModel
from offshore_dl.models.fkmad_gating import (
    INPUT_NORM_MODES,
    GatedSharpeningTemperature,
    InputNormMode,
    apply_input_norm_mode,
    register_input_norm_gate,
)
from offshore_dl.models.fkmad_projection import (
    BranchMode,
    FKMADInputProjection,
    FourierKANProjection,
    normalize_branch_mode,
)

logger = logging.getLogger(__name__)
__all__ = ["FKMADModel", "FourierKANProjection", "GatedSharpeningTemperature"]
# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------


class FKMADModel(BaseModel):
    """FKM-AD supervised adaptation for 3W fault classification.

    Full pipeline:
        Input (B, L, n_vars)
          → FourierKANProjection → (B, L, d_model)
          → LayerNorm
          → n_mamba_layers × (LayerNorm → Mamba → residual)
          → GatedSharpeningTemperature
          → LayerNorm
          → AttentionPooling → (B, d_model)
          → ClassificationHead → (B, n_classes)

    **CUDA required** — Mamba has no CPU backend.

    Args:
        task: Must be ``"classification"``.
        n_vars: Number of input sensor variables.
        d_model: Model hidden dimension.
        d_state: Mamba SSM state dimension.
        d_conv: Mamba local convolution width.
        expand: Mamba expansion factor.
        n_fourier_freqs: Fourier frequency count.
        fourier_rank: Low-rank bottleneck for Fourier features.
        fourier_scale: Input normalisation divisor for Fourier basis.
        gamma_z_init: Initial sharpening coefficient.
        n_classes: Number of output classes.
        n_mamba_layers: Number of stacked Mamba blocks.
        dropout: Dropout probability.
        window_size: Input window length (accepted for compatibility with
            production scripts, see K001).
        lr: Learning rate for AdamW.
        weight_decay: Weight decay for AdamW.
        loss_type: ``"ce"`` or ``"focal"``.
        focal_gamma: Focusing exponent for focal loss.
    """

    def __init__(
        self,
        task: str,
        n_vars: int,
        d_model: int = 128,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        n_fourier_freqs: int = 8,
        fourier_rank: int = 32,
        fourier_scale: float = 1.0,
        gamma_z_init: float = 1.0,
        n_classes: int = 10,
        n_mamba_layers: int = 2,
        dropout: float = 0.2,
        window_size: int = 720,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        loss_type: str = "ce",
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.0,
        class_weights: torch.Tensor | None = None,
        input_norm_mode: InputNormMode = "instance",
        branch_mode: BranchMode = "single",
        raw_n_vars: int | None = None,
        profile_n_vars: int | None = None,
        profile_name: str | None = None,
        **_kwargs,
    ) -> None:
        if task != "classification":
            msg = (
                f"FKMADModel supports classification only, got task={task!r}. "
                "The Mamba+AttentionPooling pipeline is designed for sequence "
                "classification — forecasting and anomaly tasks are not supported."
            )
            raise ValueError(msg)
        if input_norm_mode not in INPUT_NORM_MODES:
            msg = (
                "FKMADModel input_norm_mode must be one of "
                f"{INPUT_NORM_MODES}, got {input_norm_mode!r}."
            )
            raise ValueError(msg)
        normalized_branch_mode = normalize_branch_mode(branch_mode)

        super().__init__(
            task=task,
            n_vars=n_vars,
            loss_type=loss_type,
            focal_gamma=focal_gamma,
            label_smoothing=label_smoothing,
            class_weights=class_weights,
            class_labels=tuple(range(n_classes)),
        )

        # Store all hyperparams for checkpoint / HPO
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.n_fourier_freqs = n_fourier_freqs
        self.fourier_rank = fourier_rank
        self.fourier_scale = fourier_scale
        self.gamma_z_init = gamma_z_init
        self.n_classes = n_classes
        self.n_mamba_layers = n_mamba_layers
        self.dropout_p = dropout
        self.window_size = window_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.input_norm_mode = input_norm_mode
        self.branch_mode = normalized_branch_mode
        self.raw_n_vars = raw_n_vars
        self.profile_n_vars = profile_n_vars
        self.profile_name = profile_name

        register_input_norm_gate(self, self.input_norm_mode)

        # ── Input projection ──
        self.input_projection = FKMADInputProjection(
            n_vars=n_vars,
            d_model=d_model,
            n_fourier_freqs=n_fourier_freqs,
            fourier_rank=fourier_rank,
            fourier_scale=fourier_scale,
            branch_mode=self.branch_mode,
            raw_n_vars=raw_n_vars,
            profile_n_vars=profile_n_vars,
            dropout=dropout,
        )
        self.projection = self.input_projection.projection
        self.post_proj_norm = nn.LayerNorm(d_model)

        # ── Mamba encoder (pre-norm residual blocks) ──
        self.mamba_norms = nn.ModuleList(
            [nn.LayerNorm(d_model) for _ in range(n_mamba_layers)]
        )
        self.mamba_layers = nn.ModuleList(
            [
                Mamba(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                )
                for _ in range(n_mamba_layers)
            ]
        )

        # ── Gated sharpening ──
        self.sharpening = GatedSharpeningTemperature(
            d_model=d_model,
            gamma_z_init=gamma_z_init,
        )
        self.pre_pool_norm = nn.LayerNorm(d_model)

        # ── Attention pooling ──
        self.attn_w = nn.Linear(d_model, 1)

        # ── Classification head ──
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: ``(B, L, n_vars)`` input tensor.

        Returns:
            ``(B, n_classes)`` classification logits.
        """
        x = apply_input_norm_mode(
            x,
            self.input_norm_mode,
            getattr(self, "input_norm_gate_logit", None),
        )

        # Input projection (linear + Fourier)
        h = self.input_projection(x)  # (B, L, d_model)
        h = self.post_proj_norm(h)

        # Mamba encoder with pre-norm residual
        for norm, mamba in zip(self.mamba_norms, self.mamba_layers):
            residual = h
            h = norm(h)
            h = mamba(h)
            h = h + residual

        # Gated sharpening
        h = self.sharpening(h)  # (B, L, d_model)
        h = self.pre_pool_norm(h)

        # Attention pooling: learn which timesteps matter
        attn_scores = self.attn_w(h).squeeze(-1)  # (B, L)
        attn_weights = torch.softmax(attn_scores, dim=-1)  # (B, L)
        pooled = torch.bmm(
            attn_weights.unsqueeze(1),
            h,
        ).squeeze(1)  # (B, d_model)
        pooled = self.dropout(pooled)

        # Classification head
        return self.head(pooled)  # (B, n_classes)
