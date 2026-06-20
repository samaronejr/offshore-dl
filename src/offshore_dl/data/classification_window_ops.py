"""Numerical operations for split-fitted 3W classification transforms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict

import numpy as np


class RobustStatsMetadata(TypedDict):
    median: list[float]
    iqr: list[float]
    lower: list[float]
    upper: list[float]
    clip_quantiles: list[float]
    epsilon: float


class ContinuousIndexPolicy(Protocol):
    @property
    def continuous_indices(self) -> tuple[int, ...]: ...


@dataclass(frozen=True, slots=True)
class RobustWindowStats:
    """Per-channel train-fitted robust clipping/scaling arrays."""

    median: tuple[float, ...]
    iqr: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    clip_quantiles: tuple[float, float]
    epsilon: float = 1e-6

    def metadata(self) -> RobustStatsMetadata:
        return {
            "median": list(self.median),
            "iqr": list(self.iqr),
            "lower": list(self.lower),
            "upper": list(self.upper),
            "clip_quantiles": list(self.clip_quantiles),
            "epsilon": self.epsilon,
        }


def fit_robust_stats(
    stacked: np.ndarray,
    policy: ContinuousIndexPolicy,
    *,
    clip_quantiles: tuple[float, float],
    epsilon: float = 1e-6,
) -> RobustWindowStats:
    n_vars = stacked.shape[-1]
    median = np.zeros(n_vars, dtype=np.float64)
    iqr = np.ones(n_vars, dtype=np.float64)
    lower = np.full(n_vars, -np.inf, dtype=np.float64)
    upper = np.full(n_vars, np.inf, dtype=np.float64)
    for idx in policy.continuous_indices:
        values = stacked[:, :, idx].reshape(-1)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue
        q_low, q_high = np.percentile(finite, clip_quantiles)
        q1, q3 = np.percentile(finite, [25, 75])
        med = float(np.median(finite))
        spread = float(q3 - q1)
        if not np.isfinite(spread) or abs(spread) <= epsilon:
            spread = 1.0
        median[idx] = med
        iqr[idx] = spread
        lower[idx] = float(q_low)
        upper[idx] = float(q_high)
    return RobustWindowStats(
        median=tuple(float(v) for v in median),
        iqr=tuple(float(v) for v in iqr),
        lower=tuple(float(v) for v in lower),
        upper=tuple(float(v) for v in upper),
        clip_quantiles=tuple(float(v) for v in clip_quantiles),
        epsilon=epsilon,
    )


def causal_first_difference(values: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float64)
    if values.shape[0] > 1:
        out[1:] = values[1:] - values[:-1]
    return out


def causal_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    return _causal_rolling_stat(values, window, stat="mean")


def causal_rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    return _causal_rolling_stat(values, window, stat="std")


def _causal_rolling_stat(values: np.ndarray, window: int, *, stat: Literal["mean", "std"]) -> np.ndarray:
    if window <= 0:
        msg = f"rolling_window must be positive, got {window}."
        raise ValueError(msg)
    out = np.zeros_like(values, dtype=np.float64)
    for t in range(values.shape[0]):
        start = max(0, t - window + 1)
        segment = values[start : t + 1]
        if stat == "mean":
            out[t] = segment.mean(axis=0)
        else:
            out[t] = segment.std(axis=0)
    return out
