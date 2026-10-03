"""Leakage-safe preprocessing primitives for forecasting campaigns.

This module intentionally contains small, composable utilities rather than a
runner-integrated pipeline. Stateful transforms expose an explicit ``fit`` /
``transform`` boundary so callers can fit only on the training split after a
forecasting holdout/CV split is known.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import ClassVar, Literal, Protocol, TypeAlias

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_target_scale import LOG1P_FORMULA
from offshore_dl.data.missingness import add_missingness_indicators

ScaleMode = Literal["none", "standard", "robust"]
SampleMetadata = Mapping[str, str | int | float | bool | torch.Tensor]
JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]


class ForecastingSelectionMetadata(Protocol):
    @property
    def selected_wells(self) -> tuple[str, ...]: ...

    @property
    def well_mode(self) -> str: ...


class ForecastingTransformDataset(Protocol):
    @property
    def selection(self) -> ForecastingSelectionMetadata: ...

    @property
    def feature_columns(self) -> list[str]: ...

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, SampleMetadata]: ...


BASELINE_PROFILE_NAMES = {"", "none", "current", "A0_current_baseline"}
SUPPORTED_WINDOW_PROFILES = BASELINE_PROFILE_NAMES | {
    "A1_missing_robust",
    "A2_per_well_robust",
    "A3_log_target",
    "robust_clip_scale",
}


@dataclass(frozen=True, slots=True)
class ForecastingProfileSpec:
    """Behavioral contract for one forecasting preprocessing profile."""

    name: str
    version: int
    scaler_profile: str
    target_transform_profile: str
    transform_fit_scope: str
    per_well_scaling: bool
    append_well_identity_multi_well: bool
    handles_feature_scaling: bool

    REGISTRY: ClassVar[Mapping[str, ForecastingProfileSpec]]

    @classmethod
    def for_name(cls, name: str) -> ForecastingProfileSpec:
        return cls.REGISTRY[name]


ForecastingProfileSpec.REGISTRY = MappingProxyType({
    "A0_current_baseline": ForecastingProfileSpec(
        "A0_current_baseline", 1, "none", "none", "none", False, False, False
    ),
    "A1_missing_robust": ForecastingProfileSpec(
        "A1_missing_robust",
        1,
        "iqr_clip_6_robust_scale",
        "none",
        "train_only",
        False,
        False,
        True,
    ),
    "A2_per_well_robust": ForecastingProfileSpec(
        "A2_per_well_robust",
        1,
        "per_well_iqr_clip_6_robust_scale",
        "none",
        "train_only",
        True,
        True,
        True,
    ),
    "A3_log_target": ForecastingProfileSpec(
        "A3_log_target",
        1,
        "none",
        "log1p_nonnegative",
        "train_only",
        False,
        False,
        False,
    ),
    "robust_clip_scale": ForecastingProfileSpec(
        "robust_clip_scale",
        1,
        "iqr_clip_6_robust_scale",
        "none",
        "train_only",
        False,
        False,
        True,
    ),
})


@dataclass(frozen=True, slots=True)
class InverseTargetResult:
    """Governed raw-scale predictions produced by one inverse operation."""

    values: torch.Tensor
    negative_before_policy_count: int

    @property
    def prediction_governance(self) -> JsonObject:
        return {
            "negative_before_policy_count": self.negative_before_policy_count,
        }


@dataclass(frozen=True, slots=True)
class FittedLog1pTargetTransform:
    """Train-bound nonnegative log target transform with governed inversion."""

    raw_negative_target_count: int
    fit_indices_count: int
    fit_indices_fingerprint: str
    formula: str = LOG1P_FORMULA
    inverse_formula: str = "expm1(log_prediction)"
    negative_reconstruction_policy: str = "clamp_zero"
    nonfinite_reconstruction_policy: str = "reject"
    transform_fit_scope: str = "train_only"

    @classmethod
    def fit(
        cls,
        raw_targets: torch.Tensor,
        fit_indices: list[int],
    ) -> FittedLog1pTargetTransform:
        values = raw_targets.detach().cpu().to(dtype=torch.float32).contiguous()
        fingerprint = hashlib.sha256()
        fingerprint.update(
            json.dumps(fit_indices, separators=(",", ":")).encode()
        )
        fingerprint.update(values.numpy().tobytes())
        return cls(
            raw_negative_target_count=int((values < 0.0).sum().item()),
            fit_indices_count=len(fit_indices),
            fit_indices_fingerprint=fingerprint.hexdigest(),
        )

    def forward_tensor(self, raw_targets: torch.Tensor) -> torch.Tensor:
        """Map raw targets to the nonnegative log training space."""
        return torch.log1p(torch.clamp(raw_targets, min=0.0))

    def inverse_tensor(self, predictions: torch.Tensor) -> InverseTargetResult:
        """Return finite float32-safe raw predictions under inverse policy."""
        if not torch.isfinite(predictions).all():
            raise FeatureSchemaContractError(
                "nonfinite_reconstruction",
                "prediction_governance.nonfinite_reconstruction_policy",
                "A3 inverse predictions must be finite",
            )
        reconstructed = torch.expm1(predictions.to(dtype=torch.float64))
        if not torch.isfinite(reconstructed).all():
            raise FeatureSchemaContractError(
                "nonfinite_reconstruction",
                "prediction_governance.nonfinite_reconstruction_policy",
                "A3 inverse predictions must be finite",
            )
        if torch.any(reconstructed > np.finfo(np.float32).max):
            raise FeatureSchemaContractError(
                "overflow_reconstruction",
                "prediction_governance.nonfinite_reconstruction_policy",
                "A3 inverse predictions must fit float32 raw-target storage",
            )
        negative_count = int((reconstructed < 0.0).sum().item())
        governed = torch.clamp(reconstructed, min=0.0).to(dtype=predictions.dtype)
        return InverseTargetResult(governed, negative_count)

    def metadata(self) -> JsonObject:
        return {
            "formula": self.formula,
            "inverse_formula": self.inverse_formula,
            "negative_reconstruction_policy": self.negative_reconstruction_policy,
            "nonfinite_reconstruction_policy": self.nonfinite_reconstruction_policy,
            "raw_negative_target_count": self.raw_negative_target_count,
            "fit_indices_count": self.fit_indices_count,
            "fit_indices_fingerprint": self.fit_indices_fingerprint,
            "transform_fit_scope": self.transform_fit_scope,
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

    def fit(self, frame: pd.DataFrame) -> RobustClipScaler:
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

    def metadata(self) -> JsonObject:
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
    scalers_by_well: dict[str, RobustClipScaler] = field(default_factory=dict)
    well_order: tuple[str, ...] = ()
    well_id_source: str = "none"
    append_well_identity: bool = False
    unseen_well_policy: str = "none"
    input_feature_names: tuple[str, ...] = ()
    scaled_feature_names: tuple[str, ...] = ()
    indicator_feature_names: tuple[str, ...] = ()
    supplied_fit_indices_count: int = 0
    fit_indices_fingerprint: str = ""
    target_transform: FittedLog1pTargetTransform | None = None

    def transform_tensor(
        self,
        features: torch.Tensor,
        metadata: SampleMetadata | None = None,
    ) -> torch.Tensor:
        """Transform one ``(window, n_vars)`` feature tensor."""
        if self.profile != "A2_per_well_robust":
            if self.scaler is None:
                return features
            dtype = features.dtype
            columns = [f"v{i}" for i in range(features.shape[-1])]
            frame = pd.DataFrame(features.detach().cpu().numpy(), columns=columns)
            transformed = self.scaler.transform(frame)
            return torch.as_tensor(
                transformed.to_numpy(dtype=np.float32), dtype=dtype
            )

        well_value = None if metadata is None else metadata.get("well_name")
        if type(well_value) is not str:
            raise FeatureSchemaContractError(
                "missing_well_metadata",
                "sample_metadata.well_name",
                "A2 requires the stable well_name for every sample",
            )
        well_name = well_value
        scaler = self.scalers_by_well.get(well_name)
        if scaler is None:
            raise FeatureSchemaContractError(
                "unseen_well",
                "sample_metadata.well_name",
                f"well {well_name!r} was not present in the fitted training wells",
            )
        dtype = features.dtype
        values = features.detach().cpu().numpy().astype(np.float64, copy=True)
        scaled_indices = tuple(
            index
            for index, name in enumerate(self.input_feature_names)
            if name in self.scaled_feature_names
        )
        frame = pd.DataFrame(
            values[:, scaled_indices], columns=pd.Index(self.scaled_feature_names)
        )
        values[:, scaled_indices] = scaler.transform(frame).to_numpy(dtype=np.float64)
        transformed = torch.as_tensor(values.astype(np.float32, copy=False), dtype=dtype)
        if not self.append_well_identity:
            return transformed
        identity = torch.tensor(
            [float(name == well_name) for name in self.well_order], dtype=dtype
        ).expand(features.shape[0], -1)
        return torch.cat((transformed, identity), dim=-1)

    def metadata(self) -> JsonObject:
        """Return JSON-serializable transform metadata for result artifacts."""
        payload: JsonObject = {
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
        if self.profile == "A2_per_well_robust":
            payload.update(
                {
                    "scalers_by_well": {
                        well: self.scalers_by_well[well].metadata()
                        for well in self.well_order
                    },
                    "well_order": list(self.well_order),
                    "well_id_source": self.well_id_source,
                    "append_well_identity": self.append_well_identity,
                    "unseen_well_policy": self.unseen_well_policy,
                    "input_feature_names": list(self.input_feature_names),
                    "scaled_feature_names": list(self.scaled_feature_names),
                    "indicator_feature_names": list(self.indicator_feature_names),
                    "supplied_fit_indices_count": self.supplied_fit_indices_count,
                    "fit_indices_fingerprint": self.fit_indices_fingerprint,
                }
            )
        if self.target_transform is not None:
            payload["target_transform"] = self.target_transform.metadata()
        return payload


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
    dataset: ForecastingTransformDataset,
    indices: list[int] | NDArray[np.int64],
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
    if canonical == "A2_per_well_robust":
        return _fit_per_well_transform(dataset, selected, max_samples=max_samples)
    if canonical == "A3_log_target":
        features, first_target, _metadata = dataset[int(selected[0])]
        targets = [first_target]
        for index in selected[1:]:
            _features, target, _metadata = dataset[int(index)]
            targets.append(target)
        return FittedForecastingWindowTransform(
            profile=canonical,
            input_n_vars=int(features.shape[-1]),
            output_n_vars=int(features.shape[-1]),
            fit_indices_count=int(selected.size),
            scaler_profile="none",
            feature_bank_version="none",
            transform_fit_scope="train_only",
            handles_feature_scaling=False,
            target_transform=FittedLog1pTargetTransform.fit(
                torch.stack(targets),
                [int(index) for index in selected],
            ),
        )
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
        fit_indices_count=len(selected),
        scaler_profile="iqr_clip_6_robust_scale",
        feature_bank_version="none",
        transform_fit_scope="train_only",
        handles_feature_scaling=True,
    )


def _fit_per_well_transform(
    dataset: ForecastingTransformDataset,
    supplied: NDArray[np.int64],
    *,
    max_samples: int,
) -> FittedForecastingWindowTransform:
    samples_by_well: dict[str, list[int]] = {}
    first_features: torch.Tensor | None = None
    for raw_index in supplied:
        features, _target, metadata = dataset[int(raw_index)]
        well_value = metadata.get("well_name")
        if type(well_value) is not str:
            raise FeatureSchemaContractError(
                "missing_well_metadata",
                "sample_metadata.well_name",
                "A2 fitting requires stable well_name metadata",
            )
        well_name = well_value
        samples_by_well.setdefault(well_name, []).append(int(raw_index))
        if first_features is None:
            first_features = features
    if first_features is None or first_features.ndim != 2:
        shape = None if first_features is None else tuple(first_features.shape)
        msg = f"Expected 2D forecasting features, got shape {shape}"
        raise ValueError(msg)

    configured_order = tuple(dataset.selection.selected_wells)
    well_order = tuple(well for well in configured_order if well in samples_by_well)
    if set(well_order) != set(samples_by_well):
        raise FeatureSchemaContractError(
            "unseen_well",
            "training_sample.well_name",
            "training metadata contains a well outside selection.selected_wells",
        )
    if max_samples < len(well_order):
        msg = "max_samples must permit at least one A2 sample per training well"
        raise ValueError(msg)

    q, r = divmod(max_samples, len(well_order))
    rng = np.random.RandomState(42)
    selected_by_well: dict[str, list[int]] = {}
    for position, well_name in enumerate(well_order):
        available = samples_by_well[well_name]
        quota = min(len(available), q + int(position < r))
        choices = rng.choice(len(available), quota, replace=False)
        selected_by_well[well_name] = [available[int(choice)] for choice in choices]

    input_n_vars = int(first_features.shape[-1])
    input_feature_names = tuple(dataset.feature_columns)
    if len(input_feature_names) != input_n_vars:
        msg = "feature_columns must match the forecasting tensor width"
        raise ValueError(msg)
    indicator_feature_names = tuple(
        name
        for name in input_feature_names
        if name.endswith(("__was_missing", "__was_absent"))
    )
    scaled_feature_names = tuple(
        name for name in input_feature_names if name not in indicator_feature_names
    )
    scaled_indices = tuple(
        index
        for index, name in enumerate(input_feature_names)
        if name in scaled_feature_names
    )
    scalers_by_well: dict[str, RobustClipScaler] = {}
    for well_name in well_order:
        frames = [
            dataset[index][0].detach().cpu().numpy()[:, scaled_indices]
            for index in selected_by_well[well_name]
        ]
        train_frame = pd.DataFrame(
            np.concatenate(frames, axis=0), columns=pd.Index(scaled_feature_names)
        )
        scalers_by_well[well_name] = RobustClipScaler(
            columns=list(scaled_feature_names), scale_mode="robust", clip_iqr=6.0
        ).fit(train_frame)

    append_well_identity = dataset.selection.well_mode == "multi_well"
    fingerprint_payload = {
        "supplied_fit_indices": [int(index) for index in supplied],
        "well_order": list(well_order),
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            fingerprint_payload, separators=(",", ":"), sort_keys=True
        ).encode()
    ).hexdigest()
    fit_count = sum(len(values) for values in selected_by_well.values())
    return FittedForecastingWindowTransform(
        profile="A2_per_well_robust",
        input_n_vars=input_n_vars,
        output_n_vars=input_n_vars + (len(well_order) if append_well_identity else 0),
        fit_indices_count=fit_count,
        scaler_profile="per_well_iqr_clip_6_robust_scale",
        feature_bank_version="none",
        transform_fit_scope="train_only",
        handles_feature_scaling=True,
        scalers_by_well=scalers_by_well,
        well_order=well_order,
        well_id_source="sample_metadata.well_name",
        append_well_identity=append_well_identity,
        unseen_well_policy="raise",
        input_feature_names=input_feature_names,
        scaled_feature_names=scaled_feature_names,
        indicator_feature_names=indicator_feature_names,
        supplied_fit_indices_count=int(supplied.size),
        fit_indices_fingerprint=fingerprint,
    )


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
    "SUPPORTED_WINDOW_PROFILES",
    "FittedColumnStats",
    "FittedForecastingWindowTransform",
    "FittedLog1pTargetTransform",
    "ForecastingProfileSpec",
    "InverseTargetResult",
    "RobustClipScaler",
    "add_missingness_indicators",
    "build_causal_feature_bank",
    "dct_window_features",
    "fit_forecasting_window_transform",
    "normalize_window_profile",
]
