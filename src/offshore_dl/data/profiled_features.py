"""Compact 3W profiled-feature storage and model-input assembly."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Never, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd

from offshore_dl.data.feature_schema import (
    ALL_MISSING_REASON,
    ChannelImputation,
    FeatureSchemaContractError,
    FittedInputImputer,
    ImputationBatch,
)
from offshore_dl.data.missingness import MissingnessLayout

FloatMatrix = npt.NDArray[np.float64]
Float32Matrix = npt.NDArray[np.float32]
BoolMatrix = npt.NDArray[np.bool_]
IntVector = npt.NDArray[np.int64]
CoverageVector = npt.NDArray[np.int8]
WeightVector = npt.NDArray[np.int32]
FLOAT32_MAX: Final = float(np.finfo(np.float32).max)
WEIGHT_DTYPE: Final = np.dtype(np.int32)
WEIGHT_LIMIT: Final = int(np.iinfo(WEIGHT_DTYPE).max)
COVERAGE_DTYPE: Final = np.dtype(np.int8)
COVERAGE_LIMIT: Final = int(np.iinfo(COVERAGE_DTYPE).max)
# Declared unaligned on purpose: the packed layout is 12 bytes, whereas
# align=True pads back to 16 and erases the saving entirely.
WEIGHTED_OBSERVATION_DTYPE: Final = np.dtype(
    [("value", np.float64), ("weight", WEIGHT_DTYPE)]
)


def _fail(code: str, field: str, detail: str) -> Never:
    raise FeatureSchemaContractError(code, field, detail)


@dataclass(frozen=True, slots=True)
class ProfiledFeatureBlock:
    """Compact immutable physical values and governed missingness state."""

    values: FloatMatrix
    missing_mask: BoolMatrix
    absent_mask: BoolMatrix
    overflow_imputed_count: int

    def __post_init__(self) -> None:
        if self.values.dtype != np.float64:
            _fail("invalid_type", "values", "expected float64 physical values")
        if self.missing_mask.dtype != np.bool_ or self.absent_mask.dtype != np.bool_:
            _fail("invalid_type", "indicators", "expected boolean arrays")
        if (
            self.values.ndim != 2
            or self.missing_mask.shape != self.values.shape
            or self.absent_mask.shape != self.values.shape
        ):
            _fail("shape", "profiled_feature_block", "indicator shapes must match values")
        if self.overflow_imputed_count < 0:
            _fail("invalid_count", "overflow_imputed_count", "expected non-negative count")
        if np.any(self.missing_mask & self.absent_mask):
            _fail("overlap", "profiled_feature_block", "missing and absent states are distinct")
        marked = self.missing_mask | self.absent_mask
        if np.any(np.isfinite(self.values) & marked) or np.any(
            ~np.isfinite(self.values) & ~marked
        ):
            _fail(
                "state",
                "profiled_feature_block",
                "every nonfinite value needs exactly one indicator",
            )
        self.values.setflags(write=False)
        self.missing_mask.setflags(write=False)
        self.absent_mask.setflags(write=False)


ProfiledFeatureRange: TypeAlias = tuple[ProfiledFeatureBlock, int, int]
_CoveredFeatureBlock: TypeAlias = tuple[ProfiledFeatureBlock, CoverageVector]


def _binary_indicator_matrix(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    field: str,
) -> BoolMatrix:
    raw = np.asarray(frame.loc[:, columns])
    if raw.ndim != 2 or not np.isin(raw, (0.0, 1.0)).all():
        _fail("invalid_indicator", field, "indicators must be binary")
    return np.array(raw, dtype=np.bool_, copy=True)


def profiled_feature_block(
    frame: pd.DataFrame,
    layout: MissingnessLayout,
) -> ProfiledFeatureBlock:
    """Build compact state while governing values unsafe for float32 inputs."""
    values = np.array(
        frame.loc[:, layout.base_columns],
        dtype=np.float64,
        copy=True,
    )
    missing = _binary_indicator_matrix(frame, layout.missing_columns, "missing_mask")
    absent = _binary_indicator_matrix(frame, layout.absent_columns, "absent_mask")
    if values.ndim != 2 or values.shape[1] != len(layout.base_columns):
        _fail("shape", "values", "expected samples by declared base features")
    if missing.shape != values.shape or absent.shape != values.shape:
        _fail("shape", "indicators", "indicator shapes must match values")

    overflow = np.isfinite(values) & (np.abs(values) > FLOAT32_MAX)
    overflow_count = int(np.count_nonzero(overflow))
    values[overflow] = np.nan
    missing[overflow] = True
    absent[overflow] = False

    if np.any(missing & absent):
        _fail("overlap", "profiled_feature_block", "missing and absent states are distinct")
    marked = missing | absent
    if np.any(~np.isfinite(values) & ~marked):
        _fail("state", "profiled_feature_block", "every nonfinite value needs one indicator")
    values[marked] = np.nan
    return ProfiledFeatureBlock(values, missing, absent, overflow_count)


def _covered_feature_blocks(
    ranges: Sequence[ProfiledFeatureRange],
    width: int,
) -> tuple[_CoveredFeatureBlock, ...]:
    differences: dict[int, _CoveredFeatureBlock] = {}
    for block, start, end in ranges:
        if block.values.shape[1] != width:
            _fail("shape", "ranges", "profiled width differs from layout")
        if start < 0 or end <= start or end > block.values.shape[0]:
            _fail("range", "ranges", "window lies outside profiled rows")
        key = id(block)
        covered = differences.get(key)
        if covered is None:
            difference = np.zeros(block.values.shape[0] + 1, dtype=COVERAGE_DTYPE)
            differences[key] = (block, difference)
        else:
            difference = covered[1]
        opened = int(difference[start]) + 1
        closed = int(difference[end]) - 1
        if opened > COVERAGE_LIMIT or closed < -COVERAGE_LIMIT:
            _fail(
                "coverage_overflow",
                "ranges",
                "window boundary count exceeds the coverage dtype",
            )
        difference[start] = opened
        difference[end] = closed

    blocks: list[_CoveredFeatureBlock] = []
    for block, difference in differences.values():
        running = np.cumsum(difference[:-1], dtype=np.int64)
        if running.size and int(running.max()) > COVERAGE_LIMIT:
            _fail(
                "coverage_overflow",
                "ranges",
                "overlapping window coverage exceeds the coverage dtype",
            )
        difference[:-1] = running.astype(COVERAGE_DTYPE)
        blocks.append((block, difference[:-1]))
    return tuple(blocks)


def _weighted_rank_index(cumulative_weights: WeightVector, rank: int) -> int:
    lower = 0
    upper = len(cumulative_weights)
    target = rank + 1
    while lower < upper:
        middle = (lower + upper) // 2
        if cumulative_weights[middle] < target:
            lower = middle + 1
        else:
            upper = middle
    return lower


def _fit_covered_channel(
    blocks: tuple[_CoveredFeatureBlock, ...],
    feature_index: int,
    feature_name: str,
) -> ChannelImputation:
    unique_observation_count = 0
    observation_count = 0
    for block, coverage in blocks:
        selected = (coverage > 0) & np.isfinite(block.values[:, feature_index])
        unique_observation_count += int(np.count_nonzero(selected))
        observation_count += int(np.sum(coverage[selected], dtype=np.int64))
    if unique_observation_count == 0:
        return ChannelImputation(feature_name, 0.0, 0, ALL_MISSING_REASON)
    if observation_count > WEIGHT_LIMIT:
        _fail(
            "weight_overflow",
            feature_name,
            "coverage-weighted observation count exceeds the weight dtype",
        )

    observations = np.empty(
        unique_observation_count,
        dtype=WEIGHTED_OBSERVATION_DTYPE,
    )
    offset = 0
    for block, coverage in blocks:
        values = block.values[:, feature_index]
        selected = (coverage > 0) & np.isfinite(values)
        selected_count = int(np.count_nonzero(selected))
        observed = observations[offset : offset + selected_count]
        observed["value"] = values[selected]
        observed["weight"] = coverage[selected]
        offset += selected_count

    observations.sort(order="value", kind="quicksort")
    sorted_values = observations["value"]
    cumulative_weights = observations["weight"]
    _ = np.cumsum(cumulative_weights, dtype=WEIGHT_DTYPE, out=cumulative_weights)
    upper_rank = observation_count // 2
    upper_index = _weighted_rank_index(cumulative_weights, upper_rank)
    if observation_count % 2:
        fill_value = float(sorted_values[upper_index])
    else:
        lower_index = _weighted_rank_index(cumulative_weights, upper_rank - 1)
        fill_value = float(
            (sorted_values[lower_index] + sorted_values[upper_index]) / 2.0
        )
    return ChannelImputation(feature_name, fill_value, observation_count, None)


def fit_profiled_feature_ranges(
    ranges: Sequence[ProfiledFeatureRange],
    layout: MissingnessLayout,
) -> FittedInputImputer:
    """Fit exact coverage-weighted medians without repeating physical rows."""
    if not ranges:
        _fail("empty_training_rows", "ranges", "expected training windows only")
    blocks = _covered_feature_blocks(ranges, len(layout.base_columns))

    channels = tuple(
        _fit_covered_channel(blocks, feature_index, feature_name)
        for feature_index, feature_name in enumerate(layout.base_columns)
    )
    return FittedInputImputer(layout.base_columns, channels)


def transform_profiled_feature_block(
    block: ProfiledFeatureBlock,
    layout: MissingnessLayout,
    imputer: FittedInputImputer,
) -> Float32Matrix:
    """Assemble finite float32 model input in canonical public feature order."""
    width = len(layout.base_columns)
    if block.values.shape[1] != width:
        _fail("shape", "profiled_feature_block", "profiled width differs from layout")
    transformed = imputer.transform(
        ImputationBatch(block.values, block.missing_mask, block.absent_mask)
    )
    if np.any(~np.isfinite(transformed.values)) or np.any(
        np.abs(transformed.values) > FLOAT32_MAX
    ):
        _fail(
            "nonfinite_model_input",
            "profiled_feature_block",
            "imputed base values must be finite float32-compatible values",
        )
    assembled = np.empty((block.values.shape[0], width * 3), dtype=np.float32)
    assembled[:, :width] = transformed.values
    assembled[:, width : 2 * width] = transformed.missing_indicators
    assembled[:, 2 * width :] = transformed.absent_indicators
    if np.any(~np.isfinite(assembled)):
        _fail("nonfinite_model_input", "assembled", "model input must be finite")
    return assembled
