"""Leakage-safe preprocessing primitives for 3W classification ablations.

The primitives are deliberately split-fitted: callers pass explicit training
indices after the classification holdout/CV split is known. Stateful transforms
never inspect validation/test samples during ``transform_tensor``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, TypedDict

import numpy as np
import torch

from offshore_dl.data.classification_profile_names import (
    ClassificationProfile,
    normalize_classification_profile,
)
from offshore_dl.data.classification_window_ops import (
    RobustStatsMetadata,
    RobustWindowStats,
    causal_first_difference,
    causal_rolling_mean,
    causal_rolling_std,
    fit_robust_stats,
)

STATE_PREFIX: Final = "ESTADO-"


class ChannelPolicyMetadata(TypedDict):
    sensor_columns: list[str]
    continuous_indices: list[int]
    state_indices: list[int]
    state_prefix: str


class TransformMetadata(TypedDict):
    preprocessing_profile: str
    transform_fit_scope: str
    input_n_vars: int
    output_n_vars: int
    fit_indices_count: int
    append_delta: bool
    append_rolling: bool
    rolling_window: int
    handles_feature_scaling: bool
    raw_n_vars: int | None
    profile_n_vars: int | None
    profile_name: str | None
    branch_mode: str
    channel_policy: ChannelPolicyMetadata
    robust_stats: RobustStatsMetadata | None


@dataclass(frozen=True, slots=True)
class ChannelPolicy:
    """Explicit continuous/state channel policy for 3W-like sensors."""

    sensor_columns: tuple[str, ...]
    continuous_mask: tuple[bool, ...]
    state_prefix: str = STATE_PREFIX

    @property
    def continuous_indices(self) -> tuple[int, ...]:
        return tuple(i for i, keep in enumerate(self.continuous_mask) if keep)

    @property
    def state_indices(self) -> tuple[int, ...]:
        return tuple(i for i, keep in enumerate(self.continuous_mask) if not keep)

    def metadata(self) -> ChannelPolicyMetadata:
        return {
            "sensor_columns": list(self.sensor_columns),
            "continuous_indices": list(self.continuous_indices),
            "state_indices": list(self.state_indices),
            "state_prefix": self.state_prefix,
        }


@dataclass(frozen=True, slots=True)
class FittedClassificationWindowTransform:
    """Split-fitted transform for classification windows.

    Profiles can either keep the original variable count and robust-scale only
    continuous channels, or append causal auxiliary channels for continuous
    variables: first difference, rolling mean, and rolling standard deviation.
    State/binary channels pass through unchanged by policy.
    """

    profile: ClassificationProfile
    channel_policy: ChannelPolicy
    robust_stats: RobustWindowStats | None = None
    append_delta: bool = False
    append_rolling: bool = False
    rolling_window: int = 12
    input_n_vars: int = 0
    output_n_vars: int = 0
    fit_indices_count: int = 0
    transform_fit_scope: str = "train_only"
    handles_feature_scaling: bool = False
    raw_n_vars: int | None = None
    profile_n_vars: int | None = None
    profile_name: str | None = None
    branch_mode: str = "single"

    def transform_tensor(self, features: torch.Tensor) -> torch.Tensor:
        dtype = features.dtype
        arr = features.detach().cpu().numpy().astype(np.float64, copy=True)
        if arr.ndim != 2:
            msg = f"Expected 2D classification window, got shape {arr.shape}."
            raise ValueError(msg)
        if arr.shape[-1] != self.input_n_vars:
            msg = f"Expected {self.input_n_vars} variables, got {arr.shape[-1]}."
            raise ValueError(msg)

        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        base = self._apply_robust(arr) if self.robust_stats is not None else arr
        if self.branch_mode == "raw_plus_preprocessed":
            out = np.concatenate([arr, base], axis=1).astype(np.float32, copy=False)
            np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            return torch.as_tensor(out, dtype=dtype)
        blocks = [base]
        continuous = base[:, self.channel_policy.continuous_indices]
        if self.append_delta:
            blocks.append(causal_first_difference(continuous))
        if self.append_rolling:
            blocks.append(causal_rolling_mean(continuous, self.rolling_window))
            blocks.append(causal_rolling_std(continuous, self.rolling_window))
        out = np.concatenate(blocks, axis=1).astype(np.float32, copy=False)
        np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.as_tensor(out, dtype=dtype)

    def _apply_robust(self, arr: np.ndarray) -> np.ndarray:
        if self.robust_stats is None:
            return arr
        out = arr.copy()
        for idx in self.channel_policy.continuous_indices:
            lower = self.robust_stats.lower[idx]
            upper = self.robust_stats.upper[idx]
            median = self.robust_stats.median[idx]
            iqr = self.robust_stats.iqr[idx]
            scale = iqr if abs(iqr) > self.robust_stats.epsilon else 1.0
            out[:, idx] = (np.clip(out[:, idx], lower, upper) - median) / scale
        return out

    def metadata(self) -> TransformMetadata:
        return {
            "preprocessing_profile": self.profile,
            "transform_fit_scope": self.transform_fit_scope,
            "input_n_vars": self.input_n_vars,
            "output_n_vars": self.output_n_vars,
            "fit_indices_count": self.fit_indices_count,
            "append_delta": self.append_delta,
            "append_rolling": self.append_rolling,
            "rolling_window": self.rolling_window,
            "handles_feature_scaling": self.handles_feature_scaling,
            "raw_n_vars": self.raw_n_vars,
            "profile_n_vars": self.profile_n_vars,
            "profile_name": self.profile_name,
            "branch_mode": self.branch_mode,
            "channel_policy": self.channel_policy.metadata(),
            "robust_stats": self.robust_stats.metadata() if self.robust_stats else None,
        }


def infer_channel_policy(
    n_vars: int,
    sensor_columns: list[str] | tuple[str, ...] | None = None,
) -> ChannelPolicy:
    if sensor_columns is None:
        columns = tuple(f"v{i}" for i in range(n_vars))
    else:
        columns = tuple(sensor_columns)
        if len(columns) != n_vars:
            msg = f"Expected {n_vars} sensor columns, got {len(columns)}."
            raise ValueError(msg)
    mask = tuple(not col.upper().startswith(STATE_PREFIX) for col in columns)
    return ChannelPolicy(sensor_columns=columns, continuous_mask=mask)


def fit_classification_window_transform(
    dataset,
    indices: list[int] | np.ndarray,
    *,
    profile: str | None,
    sensor_columns: list[str] | tuple[str, ...] | None = None,
    clip_quantiles: tuple[float, float] = (1.0, 99.0),
    rolling_window: int = 12,
    max_samples: int = 10000,
) -> FittedClassificationWindowTransform | None:
    canonical = normalize_classification_profile(profile)
    if canonical == "A0_current_baseline":
        return None

    selected = np.asarray(indices, dtype=np.int64)
    if selected.size == 0:
        msg = (
            "Cannot fit classification preprocessing transform with zero train indices."
        )
        raise ValueError(msg)
    if selected.size > max_samples:
        rng = np.random.RandomState(42)
        selected = selected[rng.choice(selected.size, max_samples, replace=False)]

    windows = []
    for idx in selected:
        features, _target, _metadata = dataset[int(idx)]
        tensor = (
            features.detach().cpu()
            if isinstance(features, torch.Tensor)
            else torch.as_tensor(features)
        )
        windows.append(tensor.to(torch.float32).numpy())
    stacked = np.stack(windows).astype(np.float64, copy=False)
    if stacked.ndim != 3:
        msg = f"Expected stacked windows with 3 dimensions, got {stacked.shape}."
        raise ValueError(msg)
    _n_samples, seq_len, n_vars = stacked.shape
    append_delta = canonical in {"delta_rolling", "robust_delta_rolling"}
    append_rolling = append_delta
    if append_delta and seq_len <= 30:
        msg = "delta/rolling classification profiles require raw temporal windows, not short feature matrices."
        raise ValueError(msg)

    channel_policy = infer_channel_policy(n_vars, sensor_columns)
    robust_stats = None
    handles_feature_scaling = False
    if canonical in {
        "robust_clip_scale",
        "robust_delta_rolling",
        "a2_dual_branch_raw_plus_preprocessed",
    }:
        robust_stats = fit_robust_stats(
            stacked,
            channel_policy,
            clip_quantiles=clip_quantiles,
        )
        handles_feature_scaling = True

    output_n_vars = n_vars
    if append_delta:
        output_n_vars += len(channel_policy.continuous_indices)
    if append_rolling:
        output_n_vars += 2 * len(channel_policy.continuous_indices)
    raw_n_vars = None
    profile_n_vars = None
    profile_name = None
    branch_mode = "single"
    if canonical == "a2_dual_branch_raw_plus_preprocessed":
        raw_n_vars = n_vars
        profile_n_vars = n_vars
        profile_name = "robust_clip_scale"
        branch_mode = "raw_plus_preprocessed"
        output_n_vars = raw_n_vars + profile_n_vars

    return FittedClassificationWindowTransform(
        profile=canonical,
        channel_policy=channel_policy,
        robust_stats=robust_stats,
        append_delta=append_delta,
        append_rolling=append_rolling,
        rolling_window=rolling_window,
        input_n_vars=n_vars,
        output_n_vars=output_n_vars,
        fit_indices_count=int(selected.size),
        handles_feature_scaling=handles_feature_scaling,
        raw_n_vars=raw_n_vars,
        profile_n_vars=profile_n_vars,
        profile_name=profile_name,
        branch_mode=branch_mode,
    )
