"""Leakage-safe preprocessing primitives for forecasting campaigns.

This module intentionally contains small, composable utilities rather than a
runner-integrated pipeline. Stateful transforms expose an explicit ``fit`` /
``transform`` boundary so callers can fit only on the training split after a
forecasting holdout/CV split is known.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
import torch

ScaleMode = Literal["none", "standard", "robust"]
BASELINE_PROFILE_NAMES = {"", "none", "current", "A0_current_baseline"}
SUPPORTED_WINDOW_PROFILES = BASELINE_PROFILE_NAMES | {
    "A1_missing_robust",
    "robust_clip_scale",
}


@dataclass(frozen=True)
class FittedColumnStats:
    """Train-fitted statistics for one numeric column."""

    center: float
    scale: float
    lower: float
    upper: float
    mean: float
    std: float
    median: float
    iqr: float


@dataclass
class RobustClipScaler:
    """Train-fitted clipping plus optional standard/robust scaling.

    ``fit`` must receive training data only. ``transform`` never updates fitted
    statistics, making the train/eval boundary explicit and testable.
    """

    columns: list[str] | None = None
    scale_mode: ScaleMode = "robust"
    clip_iqr: float | None = 6.0
    epsilon: float = 1e-6
    stats_: dict[str, FittedColumnStats] = field(default_factory=dict, init=False)

    def fit(self, frame: pd.DataFrame) -> "RobustClipScaler":
        columns = self.columns or _numeric_columns(frame)
        stats: dict[str, FittedColumnStats] = {}
        for col in columns:
            if col not in frame.columns:
                continue
            values = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                mean = median = 0.0
                std = iqr = 1.0
            else:
                mean = float(np.mean(finite))
                std = float(np.std(finite, ddof=0))
                median = float(np.median(finite))
                q1, q3 = np.percentile(finite, [25, 75])
                iqr = float(q3 - q1)
                if std <= self.epsilon or not np.isfinite(std):
                    std = 1.0
                if iqr <= self.epsilon or not np.isfinite(iqr):
                    iqr = 1.0
            if self.clip_iqr is None:
                lower = float("-inf")
                upper = float("inf")
            else:
                lower = median - self.clip_iqr * iqr
                upper = median + self.clip_iqr * iqr
            if self.scale_mode == "standard":
                center, scale = mean, std
            elif self.scale_mode == "robust":
                center, scale = median, iqr
            else:
                center, scale = 0.0, 1.0
            stats[col] = FittedColumnStats(
                center=float(center),
                scale=float(scale if abs(scale) > self.epsilon else 1.0),
                lower=float(lower),
                upper=float(upper),
                mean=mean,
                std=std,
                median=median,
                iqr=iqr,
            )
        self.stats_ = stats
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.stats_:
            msg = "RobustClipScaler must be fit before transform"
            raise RuntimeError(msg)
        out = frame.copy()
        for col, stats in self.stats_.items():
            if col not in out.columns:
                continue
            values = pd.to_numeric(out[col], errors="coerce").astype(float)
            values = values.clip(lower=stats.lower, upper=stats.upper)
            if self.scale_mode != "none":
                values = (values - stats.center) / stats.scale
            out[col] = values
        return out

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.fit(frame).transform(frame)

    def metadata(self) -> dict[str, dict[str, float] | str | float | None]:
        """Return serializable fit metadata for result manifests."""
        return {
            "scale_mode": self.scale_mode,
            "clip_iqr": self.clip_iqr,
            "columns": {
                col: {
                    "center": stats.center,
                    "scale": stats.scale,
                    "lower": stats.lower,
                    "upper": stats.upper,
                    "mean": stats.mean,
                    "std": stats.std,
                    "median": stats.median,
                    "iqr": stats.iqr,
                }
                for col, stats in self.stats_.items()
            },
        }


@dataclass
class FittedForecastingWindowTransform:
    """Split-fitted transform for tensor forecasting windows.

    The transform is intentionally narrow: it applies train-fitted robust
    clipping/scaling to each variable without changing the sequence length or
    variable count. Shape-changing feature-bank profiles are kept out of this
    runner path until their model-kwargs implications are explicitly tested.
    """

    profile: str
    scaler: RobustClipScaler | None = None
    input_n_vars: int = 0
    output_n_vars: int = 0
    fit_indices_count: int = 0
    scaler_profile: str = "none"
    feature_bank_version: str = "none"
    transform_fit_scope: str = "none"
    handles_feature_scaling: bool = False

    def transform_tensor(self, features: torch.Tensor) -> torch.Tensor:
        """Transform one ``(window, n_vars)`` feature tensor."""
        if self.scaler is None:
            return features
        dtype = features.dtype
        columns = [f"v{i}" for i in range(features.shape[-1])]
        frame = pd.DataFrame(features.detach().cpu().numpy(), columns=columns)
        transformed = self.scaler.transform(frame)
        return torch.as_tensor(transformed.to_numpy(dtype=np.float32), dtype=dtype)

    def metadata(self) -> dict[str, object]:
        """Return JSON-serializable transform metadata for result artifacts."""
        return {
            "preprocessing_profile": self.profile,
            "scaler_profile": self.scaler_profile,
            "feature_bank_version": self.feature_bank_version,
            "transform_fit_scope": self.transform_fit_scope,
            "input_n_vars": int(self.input_n_vars),
            "output_n_vars": int(self.output_n_vars),
            "fit_indices_count": int(self.fit_indices_count),
            "handles_feature_scaling": bool(self.handles_feature_scaling),
            "scaler": self.scaler.metadata() if self.scaler is not None else None,
        }


def normalize_window_profile(profile: str | None) -> str:
    """Return a supported canonical forecasting window profile name."""
    value = "" if profile is None else str(profile)
    if value not in SUPPORTED_WINDOW_PROFILES:
        msg = (
            f"Unsupported forecasting preprocessing profile {value!r}. "
            f"Supported profiles: {sorted(SUPPORTED_WINDOW_PROFILES)}"
        )
        raise ValueError(msg)
    return "A0_current_baseline" if value in BASELINE_PROFILE_NAMES else value


def fit_forecasting_window_transform(
    dataset,
    indices: list[int] | np.ndarray,
    *,
    profile: str | None,
    max_samples: int = 10000,
) -> FittedForecastingWindowTransform | None:
    """Fit a forecasting window transform from explicit training indices only.

    ``None``/baseline profiles return ``None`` so legacy runner behavior remains
    unchanged. Non-baseline profiles consume only the supplied indices; callers
    must pass train-fold or retrain-train indices after temporal splitting.
    """
    canonical = normalize_window_profile(profile)
    if canonical == "A0_current_baseline":
        return None

    selected = np.asarray(indices, dtype=np.int64)
    if selected.size == 0:
        msg = "Cannot fit forecasting preprocessing transform with zero train indices"
        raise ValueError(msg)
    if selected.size > max_samples:
        rng = np.random.RandomState(42)
        selected = selected[rng.choice(selected.size, max_samples, replace=False)]

    frames: list[np.ndarray] = []
    input_n_vars = output_n_vars = 0
    for idx in selected:
        features, _target, _metadata = dataset[int(idx)]
        arr = features.detach().cpu().numpy() if isinstance(features, torch.Tensor) else np.asarray(features)
        if arr.ndim != 2:
            msg = f"Expected 2D forecasting features, got shape {arr.shape}"
            raise ValueError(msg)
        input_n_vars = int(arr.shape[-1])
        output_n_vars = input_n_vars
        frames.append(arr.reshape(-1, input_n_vars))

    stacked = np.concatenate(frames, axis=0)
    columns = [f"v{i}" for i in range(stacked.shape[-1])]
    train_frame = pd.DataFrame(stacked, columns=columns)

    scaler = RobustClipScaler(columns=columns, scale_mode="robust", clip_iqr=6.0)
    scaler.fit(train_frame)
    return FittedForecastingWindowTransform(
        profile=canonical,
        scaler=scaler,
        input_n_vars=input_n_vars,
        output_n_vars=output_n_vars,
        fit_indices_count=int(len(selected)),
        scaler_profile="iqr_clip_6_robust_scale",
        feature_bank_version="none",
        transform_fit_scope="train_only",
        handles_feature_scaling=True,
    )


def add_missingness_indicators(
    frame: pd.DataFrame,
    *,
    expected_columns: list[str] | None = None,
    columns: list[str] | None = None,
    missing_suffix: str = "__was_missing",
    absent_suffix: str = "__was_absent",
) -> pd.DataFrame:
    """Add masks that separate temporary missingness from absent sensors.

    Missingness is captured before any imputation/fill. If an expected column is
    not present, the column is added with NaN values and an all-one absent mask.
    Existing zeros are left unchanged so true zero remains distinguishable from
    missing/absent values through the masks.
    """
    out = frame.copy()
    selected = list(expected_columns or columns or frame.columns)
    for col in selected:
        absent = col not in out.columns
        if absent:
            out[col] = np.nan
        missing = out[col].isna().astype(np.float32)
        out[f"{col}{missing_suffix}"] = missing
        out[f"{col}{absent_suffix}"] = np.float32(1.0 if absent else 0.0)
    return out


def build_causal_feature_bank(
    frame: pd.DataFrame,
    *,
    target_col: str,
    lags: tuple[int, ...] = (1, 3, 7, 14, 30),
    rolling_windows: tuple[int, ...] = (7, 14, 30),
    pct_change_periods: tuple[int, ...] = (7, 30),
    fourier_periods: tuple[int, ...] = (7, 30, 365),
    include_target: bool = False,
) -> pd.DataFrame:
    """Build causal target-history and calendar features.

    Target-dependent rolling and percent-change features are based on
    ``target.shift(1)`` so the current target and future targets are never used
    for row ``t`` features. By default the current target column is dropped
    from the returned frame so using the output as model features cannot leak
    the label for the same row. Set ``include_target=True`` only for diagnostics
    or explicitly supervised downstream assembly.
    """
    if target_col not in frame.columns:
        msg = f"target column {target_col!r} not found"
        raise KeyError(msg)
    out = frame.copy()
    target = pd.to_numeric(frame[target_col], errors="coerce")
    shifted = target.shift(1)

    for lag in lags:
        _validate_positive(lag, "lag")
        out[f"{target_col}__lag_{lag}"] = target.shift(lag)

    for window in rolling_windows:
        _validate_positive(window, "rolling window")
        rolling = shifted.rolling(window=window, min_periods=1)
        out[f"{target_col}__roll_mean_{window}"] = rolling.mean()
        out[f"{target_col}__roll_std_{window}"] = rolling.std(ddof=0)
        out[f"{target_col}__roll_min_{window}"] = rolling.min()
        out[f"{target_col}__roll_max_{window}"] = rolling.max()

    for period in pct_change_periods:
        _validate_positive(period, "pct-change period")
        out[f"{target_col}__pct_change_{period}"] = shifted.pct_change(periods=period)

    steps = _time_steps(frame.index, len(frame))
    for period in fourier_periods:
        _validate_positive(period, "Fourier period")
        angle = 2.0 * np.pi * steps / float(period)
        out[f"fourier_sin_{period}"] = np.sin(angle).astype(np.float32)
        out[f"fourier_cos_{period}"] = np.cos(angle).astype(np.float32)

    if not include_target:
        out = out.drop(columns=[target_col])
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def dct_window_features(window: np.ndarray, n_coeffs: int = 4) -> np.ndarray:
    """Return low-order DCT-II coefficients for a time × variable window.

    Implemented directly with NumPy to avoid adding a dependency. The output is
    flattened as ``variable_0_coeffs, variable_1_coeffs, ...``.
    """
    if n_coeffs < 1:
        msg = "n_coeffs must be >= 1"
        raise ValueError(msg)
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        msg = "window must be 1D or 2D (time[, variables])"
        raise ValueError(msg)
    n_time = arr.shape[0]
    if n_time == 0:
        return np.asarray([], dtype=np.float32)
    coeff_count = min(int(n_coeffs), n_time)
    n = np.arange(n_time, dtype=np.float64)
    k = np.arange(coeff_count, dtype=np.float64)[:, None]
    basis = np.cos(np.pi / n_time * (n + 0.5) * k)
    coeffs = basis @ arr
    coeffs[0, :] *= np.sqrt(1.0 / n_time)
    if coeff_count > 1:
        coeffs[1:, :] *= np.sqrt(2.0 / n_time)
    return coeffs.T.reshape(-1).astype(np.float32, copy=False)


def _numeric_columns(frame: pd.DataFrame) -> list[str]:
    return frame.select_dtypes(include=[np.number]).columns.astype(str).tolist()


def _validate_positive(value: int, label: str) -> None:
    if value < 1:
        msg = f"{label} must be >= 1"
        raise ValueError(msg)


def _time_steps(index: pd.Index, length: int) -> np.ndarray:
    if isinstance(index, pd.DatetimeIndex) and length:
        delta = index - index[0]
        return (delta.total_seconds() / 86400.0).to_numpy(dtype=np.float64)
    return np.arange(length, dtype=np.float64)


__all__ = [
    "BASELINE_PROFILE_NAMES",
    "FittedColumnStats",
    "FittedForecastingWindowTransform",
    "RobustClipScaler",
    "SUPPORTED_WINDOW_PROFILES",
    "add_missingness_indicators",
    "build_causal_feature_bank",
    "dct_window_features",
    "fit_forecasting_window_transform",
    "normalize_window_profile",
]
