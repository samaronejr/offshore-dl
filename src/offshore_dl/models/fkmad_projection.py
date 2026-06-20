from __future__ import annotations

import math
from typing import Final, Literal, assert_never

import torch
import torch.nn as nn

BranchMode = Literal["single", "raw_plus_preprocessed"]
BRANCH_MODES: tuple[BranchMode, ...] = ("single", "raw_plus_preprocessed")
BRANCH_MODE_BY_NAME: Final[dict[str, BranchMode]] = {
    "single": "single",
    "raw_plus_preprocessed": "raw_plus_preprocessed",
}


def normalize_branch_mode(value: str) -> BranchMode:
    branch_mode = BRANCH_MODE_BY_NAME.get(value)
    if branch_mode is not None:
        return branch_mode
    msg = f"FKMADModel branch_mode must be one of {BRANCH_MODES}, got {value!r}."
    raise ValueError(msg)


class FourierKANProjection(nn.Module):
    def __init__(
        self,
        n_vars: int,
        d_model: int,
        n_fourier_freqs: int = 8,
        fourier_rank: int = 32,
        fourier_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model
        self.n_fourier_freqs = n_fourier_freqs
        self.fourier_scale = fourier_scale
        self.linear_branch = nn.Linear(n_vars, d_model)
        self.fourier_freqs = nn.Parameter(
            torch.arange(1, n_fourier_freqs + 1, dtype=torch.float32)
        )
        fourier_dim = 2 * n_fourier_freqs * n_vars
        self.fourier_to_rank = nn.Linear(fourier_dim, fourier_rank, bias=False)
        self.rank_to_model = nn.Linear(fourier_rank, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_linear = self.linear_branch(x)
        x_scaled = x / self.fourier_scale
        freqs = self.fourier_freqs.view(1, 1, 1, -1)
        phase = 2.0 * math.pi * freqs * x_scaled.unsqueeze(-1)
        fourier_feat = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)
        batch_size, seq_len = fourier_feat.shape[:2]
        fourier_flat = fourier_feat.reshape(batch_size, seq_len, -1)
        h_fourier = self.rank_to_model(self.fourier_to_rank(fourier_flat))
        return h_linear + h_fourier


class FKMADInputProjection(nn.Module):
    def __init__(
        self,
        n_vars: int,
        d_model: int,
        n_fourier_freqs: int = 8,
        fourier_rank: int = 32,
        fourier_scale: float = 1.0,
        branch_mode: BranchMode = "single",
        raw_n_vars: int | None = None,
        profile_n_vars: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model
        self.branch_mode = normalize_branch_mode(branch_mode)
        self.raw_n_vars = raw_n_vars
        self.profile_n_vars = profile_n_vars

        match self.branch_mode:
            case "single":
                self.projection = FourierKANProjection(
                    n_vars=n_vars,
                    d_model=d_model,
                    n_fourier_freqs=n_fourier_freqs,
                    fourier_rank=fourier_rank,
                    fourier_scale=fourier_scale,
                )
                self.raw_projection = None
                self.profile_projection = None
                self.fusion = None
            case "raw_plus_preprocessed":
                raw_vars, profile_vars = self._validate_dual_branch_split(
                    n_vars=n_vars,
                    raw_n_vars=raw_n_vars,
                    profile_n_vars=profile_n_vars,
                )
                self.raw_n_vars = raw_vars
                self.profile_n_vars = profile_vars
                self.projection = nn.Identity()
                self.raw_projection = FourierKANProjection(
                    n_vars=raw_vars,
                    d_model=d_model,
                    n_fourier_freqs=n_fourier_freqs,
                    fourier_rank=fourier_rank,
                    fourier_scale=fourier_scale,
                )
                self.profile_projection = FourierKANProjection(
                    n_vars=profile_vars,
                    d_model=d_model,
                    n_fourier_freqs=n_fourier_freqs,
                    fourier_rank=fourier_rank,
                    fourier_scale=fourier_scale,
                )
                self.fusion = nn.Sequential(
                    nn.Linear(2 * d_model, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            case unreachable:
                assert_never(unreachable)

    @staticmethod
    def _validate_dual_branch_split(
        *,
        n_vars: int,
        raw_n_vars: int | None,
        profile_n_vars: int | None,
    ) -> tuple[int, int]:
        if raw_n_vars is None or profile_n_vars is None:
            msg = (
                "FKMADModel raw_plus_preprocessed branch_mode requires "
                "raw_n_vars and profile_n_vars."
            )
            raise ValueError(msg)
        if raw_n_vars <= 0 or profile_n_vars <= 0:
            msg = "FKMADModel raw_n_vars and profile_n_vars must be positive."
            raise ValueError(msg)
        if raw_n_vars + profile_n_vars != n_vars:
            msg = (
                "FKMADModel raw_plus_preprocessed split mismatch: "
                f"raw_n_vars + profile_n_vars = {raw_n_vars + profile_n_vars}, "
                f"but n_vars = {n_vars}."
            )
            raise ValueError(msg)
        return raw_n_vars, profile_n_vars

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        match self.branch_mode:
            case "single":
                return self.projection(x)
            case "raw_plus_preprocessed":
                return self._forward_dual_branch(x)
            case unreachable:
                assert_never(unreachable)

    def _forward_dual_branch(self, x: torch.Tensor) -> torch.Tensor:
        raw_n_vars = self.raw_n_vars
        raw_projection = self.raw_projection
        profile_projection = self.profile_projection
        fusion = self.fusion
        if (
            raw_n_vars is None
            or raw_projection is None
            or profile_projection is None
            or fusion is None
        ):
            msg = "FKMAD dual-branch projection is not initialized."
            raise RuntimeError(msg)
        if x.shape[-1] != self.n_vars:
            msg = f"Expected {self.n_vars} variables, got {x.shape[-1]}."
            raise ValueError(msg)
        raw = x[..., :raw_n_vars]
        profile = x[..., raw_n_vars:]
        raw_h = raw_projection(raw)
        profile_h = profile_projection(profile)
        return fusion(torch.cat([raw_h, profile_h], dim=-1))
