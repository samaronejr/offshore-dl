"""Exclusive missing/absent feature-state handling for data pipelines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Never

import numpy as np
import numpy.typing as npt
import pandas as pd

from offshore_dl.data.feature_schema import (
    ABSENT_INDICATOR_SUFFIX,
    MISSING_INDICATOR_SUFFIX,
    FeatureSchemaContractError,
    FittedInputImputer,
    ImputationBatch,
    ImputationFitSpec,
    fit_train_input_imputer,
)

FloatMatrix = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class MissingnessLayout:
    """Canonical base, missing-indicator, absent-indicator feature order."""

    base_columns: tuple[str, ...]

    @property
    def missing_columns(self) -> tuple[str, ...]:
        return tuple(f"{column}{MISSING_INDICATOR_SUFFIX}" for column in self.base_columns)

    @property
    def absent_columns(self) -> tuple[str, ...]:
        return tuple(f"{column}{ABSENT_INDICATOR_SUFFIX}" for column in self.base_columns)

    @property
    def ordered_columns(self) -> tuple[str, ...]:
        return self.base_columns + self.missing_columns + self.absent_columns


@dataclass(frozen=True, slots=True)
class AlignedMissingnessArrays:
    layout: MissingnessLayout
    profiled_arrays: tuple[FloatMatrix, ...]


def _fail(code: str, field: str, detail: str) -> Never:
    raise FeatureSchemaContractError(code, field, detail)


def _canonical_columns(columns: Sequence[str], field: str) -> tuple[str, ...]:
    values = tuple(columns)
    if not values or len(set(values)) != len(values):
        _fail("invalid_feature_names", field, "expected unique non-empty names")
    if any(not value or value.strip() != value for value in values):
        _fail("invalid_feature_names", field, "names must be canonical text")
    if any(value.endswith((MISSING_INDICATOR_SUFFIX, ABSENT_INDICATOR_SUFFIX)) for value in values):
        _fail("invalid_feature_names", field, "expected base feature names")
    return values


def missingness_layout(columns: Sequence[str]) -> MissingnessLayout | None:
    """Parse canonical profiled columns or reject partial/reordered indicators."""
    ordered = tuple(columns)
    has_indicators = any(
        column.endswith((MISSING_INDICATOR_SUFFIX, ABSENT_INDICATOR_SUFFIX))
        for column in ordered
    )
    if not has_indicators:
        return None
    base = tuple(
        column
        for column in ordered
        if not column.endswith((MISSING_INDICATOR_SUFFIX, ABSENT_INDICATOR_SUFFIX))
    )
    layout = MissingnessLayout(_canonical_columns(base, "ordered_columns"))
    if ordered != layout.ordered_columns:
        _fail(
            "indicator_order",
            "ordered_columns",
            "expected base then missing then absent indicators",
        )
    return layout


def add_missingness_indicators(
    frame: pd.DataFrame,
    *,
    expected_columns: list[str] | None = None,
    columns: list[str] | None = None,
    missing_suffix: str = MISSING_INDICATOR_SUFFIX,
    absent_suffix: str = ABSENT_INDICATOR_SUFFIX,
) -> pd.DataFrame:
    """Capture exclusive missing/absent state before any fill or imputation."""
    selected = _canonical_columns(
        expected_columns or columns or tuple(str(column) for column in frame.columns),
        "expected_columns",
    )
    if missing_suffix != MISSING_INDICATOR_SUFFIX or absent_suffix != ABSENT_INDICATOR_SUFFIX:
        _fail("indicator_suffix", "suffix", "expected canonical missingness suffixes")
    absent_by_column = {column: column not in frame.columns for column in selected}
    values: dict[str, npt.NDArray[np.float64]] = {}
    missing: dict[str, npt.NDArray[np.float32]] = {}
    absent: dict[str, npt.NDArray[np.float32]] = {}
    for column in selected:
        if absent_by_column[column]:
            numeric = np.full(len(frame), np.nan, dtype=np.float64)
        else:
            numeric = np.array(
                pd.to_numeric(frame.loc[:, column], errors="coerce"),
                dtype=np.float64,
                copy=True,
            )
            numeric[~np.isfinite(numeric)] = np.nan
        values[column] = numeric
        missing[f"{column}{MISSING_INDICATOR_SUFFIX}"] = (
            np.zeros(len(frame), dtype=np.float32)
            if absent_by_column[column]
            else np.asarray(~np.isfinite(numeric), dtype=np.float32)
        )
        absent[f"{column}{ABSENT_INDICATOR_SUFFIX}"] = np.full(
            len(frame),
            float(absent_by_column[column]),
            dtype=np.float32,
        )
    return pd.DataFrame({**values, **missing, **absent}, index=frame.index)


def align_missingness_frame(
    frame: pd.DataFrame,
    expected_columns: Sequence[str],
) -> pd.DataFrame:
    """Align one raw or already-profiled frame to a shared feature layout."""
    expected = _canonical_columns(expected_columns, "expected_columns")
    present = tuple(str(column) for column in frame.columns)
    existing = missingness_layout(present)
    if existing is None:
        return add_missingness_indicators(frame, expected_columns=list(expected))
    if not set(existing.base_columns) <= set(expected):
        _fail("unexpected_feature", "expected_columns", "profile contains unknown base feature")

    data: dict[str, npt.NDArray[np.float64] | npt.NDArray[np.float32]] = {}
    for column in expected:
        if column in existing.base_columns:
            data[column] = np.asarray(frame.loc[:, column], dtype=np.float64)
        else:
            data[column] = np.full(len(frame), np.nan, dtype=np.float64)
    for column in expected:
        if column in existing.base_columns:
            data[f"{column}{MISSING_INDICATOR_SUFFIX}"] = np.asarray(
                frame.loc[:, f"{column}{MISSING_INDICATOR_SUFFIX}"],
                dtype=np.float32,
            )
        else:
            data[f"{column}{MISSING_INDICATOR_SUFFIX}"] = np.zeros(
                len(frame), dtype=np.float32
            )
    for column in expected:
        if column in existing.base_columns:
            data[f"{column}{ABSENT_INDICATOR_SUFFIX}"] = np.asarray(
                frame.loc[:, f"{column}{ABSENT_INDICATOR_SUFFIX}"],
                dtype=np.float32,
            )
        else:
            data[f"{column}{ABSENT_INDICATOR_SUFFIX}"] = np.ones(
                len(frame), dtype=np.float32
            )
    aligned = pd.DataFrame(data, index=frame.index)
    _ = profiled_imputation_batch(
        np.asarray(aligned.loc[:, MissingnessLayout(expected).ordered_columns], dtype=np.float64),
        MissingnessLayout(expected),
    )
    return aligned


def preserve_missingness_before_fill(
    frame: pd.DataFrame,
    target_columns: Sequence[str],
    fill_limit: int,
) -> pd.DataFrame:
    """Capture state, then apply only bounded causal fill to non-target bases."""
    base_columns = tuple(str(column) for column in frame.columns)
    profiled = add_missingness_indicators(frame, columns=list(base_columns))
    targets = frozenset(target_columns)
    fill_columns = [column for column in base_columns if column not in targets]
    profiled.loc[:, fill_columns] = profiled.loc[:, fill_columns].ffill(
        limit=fill_limit
    )
    for column in targets:
        if column in frame.columns:
            profiled.loc[:, column] = frame.loc[:, column]
    return profiled


def profiled_imputation_batch(
    values: npt.NDArray[np.float64],
    layout: MissingnessLayout,
) -> ImputationBatch:
    """Parse ordered profiled values into the existing typed imputation batch."""
    width = len(layout.base_columns)
    if values.ndim != 2 or values.shape[1] != width * 3:
        _fail("shape", "profiled_values", "expected samples by ordered feature width")
    base = values[:, :width].astype(np.float64, copy=True)
    missing_values = values[:, width : 2 * width]
    absent_values = values[:, 2 * width :]
    if not np.isin(missing_values, (0.0, 1.0)).all() or not np.isin(
        absent_values, (0.0, 1.0)
    ).all():
        _fail("invalid_indicator", "profiled_values", "indicators must be binary")
    missing = missing_values.astype(np.bool_)
    absent = absent_values.astype(np.bool_)
    marked = missing | absent
    if np.any(missing & absent):
        _fail("overlap", "profiled_values", "missing and absent states are distinct")
    if np.any(~np.isfinite(base) & ~marked):
        _fail("state", "profiled_values", "every nonfinite value needs one indicator")
    base[marked] = np.nan
    return ImputationBatch(base, missing, absent)


def finite_profiled_array(
    frame: pd.DataFrame,
    expected_columns: Sequence[str],
) -> tuple[npt.NDArray[np.float32], MissingnessLayout]:
    """Return a finite model array while retaining both indicator families."""
    aligned = align_missingness_frame(frame, expected_columns)
    layout = MissingnessLayout(tuple(expected_columns))
    values = np.asarray(aligned.loc[:, layout.ordered_columns], dtype=np.float64)
    batch = profiled_imputation_batch(values, layout)
    finite = np.concatenate(
        (
            np.nan_to_num(
                batch.values,
                copy=True,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
            batch.missing_mask.astype(np.float64),
            batch.absent_mask.astype(np.float64),
        ),
        axis=1,
    )
    return finite.astype(np.float32, copy=False), layout


def align_well_missingness(
    well_data: Sequence[tuple[str, pd.DataFrame]],
    expected_columns: Sequence[str],
) -> AlignedMissingnessArrays:
    """Align every well to one profile-declared canonical feature schema."""
    base_columns = _canonical_columns(expected_columns, "expected_columns")
    if not well_data:
        _fail("empty_features", "well_data", "expected at least one feature")
    layout = MissingnessLayout(base_columns)
    profiled_arrays = tuple(
        np.asarray(
            align_missingness_frame(frame, base_columns).loc[:, layout.ordered_columns],
            dtype=np.float64,
        )
        for _well_name, frame in well_data
    )
    return AlignedMissingnessArrays(layout, profiled_arrays)


def fit_profiled_input_imputer(
    values: npt.NDArray[np.float64],
    layout: MissingnessLayout,
) -> FittedInputImputer:
    """Fit existing finite-observed medians from profiled training rows only."""
    batch = profiled_imputation_batch(values, layout)
    return fit_train_input_imputer(
        ImputationFitSpec(batch, tuple(range(len(values))), layout.base_columns)
    )


def transform_profiled_values(
    values: npt.NDArray[np.float64],
    layout: MissingnessLayout,
    imputer: FittedInputImputer,
) -> FloatMatrix:
    """Impute base values and preserve ordered indicator channels unchanged."""
    batch = profiled_imputation_batch(values, layout)
    transformed = imputer.transform(batch)
    return np.concatenate(
        (
            transformed.values,
            transformed.missing_indicators.astype(np.float64),
            transformed.absent_indicators.astype(np.float64),
        ),
        axis=1,
    )
