from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Never, Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

from offshore_dl.data.feature_schema import FeatureSchemaContractError

LOG1P_FORMULA: Final = "log1p(max(raw,0))"


class TargetScalePolicy(Protocol):
    @property
    def separate_log1p_enabled(self) -> bool: ...

    @property
    def separate_log1p_source(self) -> str | None: ...

    @property
    def separate_log1p_output(self) -> str | None: ...


@dataclass(frozen=True, slots=True)
class TargetLogPolicySpec:
    target_column: str
    legacy_columns: tuple[str, ...]
    enabled: bool
    source: str | None
    output: str | None


@dataclass(frozen=True, slots=True)
class RawTargetSnapshot:
    column: str
    values: pd.Series
    observation_count: int


@dataclass(frozen=True, slots=True)
class TargetScaleResult:
    frame: pd.DataFrame
    clipping_count: int


@dataclass(frozen=True, slots=True)
class TargetScaleCounts:
    row_count: int
    observation_count: int
    clipping_count: int


@dataclass(frozen=True, slots=True)
class ForecastWindowSpec:
    input_window: int
    gap: int
    horizon: int

    def target_slice(self, start: int) -> slice:
        target_start = start + self.input_window + self.gap
        return slice(target_start, target_start + self.horizon)


@dataclass(frozen=True, slots=True)
class ForecastingTargetContractError(ValueError):
    dataset_name: str
    well_name: str
    target_column: str
    available_columns: tuple[str, ...]

    def __str__(self) -> str:
        return (
            f"{self.dataset_name}: well {self.well_name!r} is missing configured "
            f"target {self.target_column!r}; "
            f"available columns={list(self.available_columns)!r}"
        )


def snapshot_dataset_raw_targets(
    dataset_name: str,
    well_data: list[tuple[str, pd.DataFrame]],
    target_column: str,
) -> list[npt.NDArray[np.float32]]:
    raw_targets: list[npt.NDArray[np.float32]] = []
    for well_name, frame in well_data:
        if target_column not in frame.columns:
            raise ForecastingTargetContractError(
                dataset_name,
                well_name,
                target_column,
                tuple(sorted(str(column) for column in frame.columns)),
            )
        values = frame[target_column]
        if not isinstance(values, pd.Series):
            raise ValueError(
                f"target column {target_column!r} is duplicated for well {well_name!r}"
            )
        raw_targets.append(
            values.to_numpy(dtype=np.float32, copy=True, na_value=np.nan)
        )
    return raw_targets


def complete_target_samples(
    samples: list[tuple[int, int]],
    raw_targets: list[npt.NDArray[np.float32]],
    window: ForecastWindowSpec,
) -> list[tuple[int, int]]:
    return [
        sample
        for sample in samples
        if np.isfinite(
            raw_targets[sample[0]][window.target_slice(sample[1])]
        ).all()
    ]


def non_shutdown_target_samples(
    samples: list[tuple[int, int]],
    raw_targets: list[npt.NDArray[np.float32]],
    window: ForecastWindowSpec,
    shutdown_threshold: float,
) -> list[tuple[int, int]]:
    return [
        sample
        for sample in samples
        if not np.equal(
            raw_targets[sample[0]][window.target_slice(sample[1])],
            shutdown_threshold,
        ).all()
    ]


def validate_target_log_policy(
    spec: TargetLogPolicySpec,
    fail: Callable[[str, str, str], Never],
) -> None:
    if spec.target_column in spec.legacy_columns:
        fail(
            "target_alias",
            "legacy_in_place_log.columns",
            "raw target cannot use an in-place transform",
        )
    if spec.enabled and spec.source != spec.target_column:
        fail(
            "target_source",
            "separate_log1p_feature.source_column",
            "must equal the configured raw target column",
        )
    if spec.enabled and spec.output == spec.target_column:
        fail(
            "target_alias",
            "separate_log1p_feature.output_column",
            "derived feature cannot alias the raw target",
        )
    if spec.enabled and (
        spec.source is None or spec.output != f"{spec.source}__log1p"
    ):
        fail(
            "log1p_identity",
            "separate_log1p_feature.output_column",
            "expected <source>__log1p",
        )
    if not spec.enabled and (spec.source is not None or spec.output is not None):
        fail(
            "invalid_policy",
            "separate_log1p_feature",
            "disabled policy requires null columns",
        )


def validate_target_scale_counts(
    policy: TargetScalePolicy,
    counts: TargetScaleCounts,
) -> int:
    if counts.row_count < 1:
        raise FeatureSchemaContractError(
            "row_count",
            "outputs.row_count",
            "expected at least one output row",
        )
    if not 0 <= counts.observation_count <= counts.row_count:
        raise FeatureSchemaContractError(
            "target_count",
            "outputs.target_observation_count",
            "expected count within output rows",
        )
    if counts.clipping_count < 0:
        raise FeatureSchemaContractError(
            "clipping_count",
            "outputs.target_log1p_clipping_count",
            "expected a nonnegative count",
        )
    if not policy.separate_log1p_enabled and counts.clipping_count != 0:
        raise FeatureSchemaContractError(
            "clipping_count",
            "outputs.target_log1p_clipping_count",
            "disabled log feature cannot report clipping",
        )
    return counts.row_count - counts.observation_count


def snapshot_raw_target(
    frame: pd.DataFrame,
    target_column: str,
) -> RawTargetSnapshot:
    values = frame[target_column]
    if not isinstance(values, pd.Series):
        raise FeatureSchemaContractError(
            "target_identity",
            "target_column",
            "raw schema must contain exactly one target column",
        )
    numeric_values = values.to_numpy(dtype=np.float64, na_value=np.nan)
    observation_count = int(np.count_nonzero(np.isfinite(numeric_values)))
    return RawTargetSnapshot(
        target_column,
        values.copy(deep=True),
        observation_count,
    )


def restore_raw_target_and_add_log1p(
    frame: pd.DataFrame,
    snapshot: RawTargetSnapshot,
    policy: TargetScalePolicy,
) -> TargetScaleResult:
    result = frame.copy()
    result[snapshot.column] = snapshot.values.copy(deep=True)
    if not policy.separate_log1p_enabled:
        return TargetScaleResult(result, 0)

    output = policy.separate_log1p_output
    if output is None:
        raise FeatureSchemaContractError(
            "log1p_identity",
            "separate_log1p_feature.output_column",
            "enabled policy requires an output column",
        )
    if output in frame.columns:
        raise FeatureSchemaContractError(
            "feature_collision",
            "separate_log1p_feature.output_column",
            "derived feature already exists in the raw schema",
        )
    feature_source = snapshot.values.copy(deep=True)
    clipping_count = int((feature_source < 0.0).sum())
    result[output] = np.log1p(feature_source.clip(lower=0.0))
    return TargetScaleResult(result, clipping_count)
