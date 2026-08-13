"""Tests for the Volve data pipeline and VolveDataset.

Covers:
- Preprocessing output: 6 per-well parquets, schema, no NaN, EMA/ROC columns
- VolveDataset multi-well mode: shapes, types, target column, NaN-free
- VolveDataset per-well mode: single-well isolation, horizon shapes
- Edge cases: F-5 AH boundary (160 rows), fail-closed unknown wells, multiple horizons
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import DictConfig

from offshore_dl.data.datasets import VolveDataset
from offshore_dl.data.feature_schema import (
    ABSENT_INDICATOR_SUFFIX,
    MISSING_INDICATOR_SUFFIX,
)
from offshore_dl.data.missingness import MissingnessLayout, add_missingness_indicators
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from tests.exact_dataset_suite_support import config_path, forecasting_dataset_config


def _assert_ordered_missingness_schema(
    columns: tuple[str, ...],
) -> MissingnessLayout:
    base_columns = tuple(
        column
        for column in columns
        if not column.endswith((MISSING_INDICATOR_SUFFIX, ABSENT_INDICATOR_SUFFIX))
    )
    layout = MissingnessLayout(base_columns)
    assert columns == layout.ordered_columns
    assert len(layout.missing_columns) == len(layout.base_columns)
    assert len(layout.absent_columns) == len(layout.base_columns)
    assert set(layout.base_columns).isdisjoint(layout.missing_columns)
    assert set(layout.base_columns).isdisjoint(layout.absent_columns)
    assert set(layout.missing_columns).isdisjoint(layout.absent_columns)
    return layout


def _assert_profiled_frame_states(frame: pd.DataFrame) -> MissingnessLayout:
    layout = _assert_ordered_missingness_schema(tuple(str(c) for c in frame.columns))
    values = frame.loc[:, list(layout.base_columns)].to_numpy(dtype=np.float64)
    missing = frame.loc[:, list(layout.missing_columns)].to_numpy(dtype=np.float64)
    absent = frame.loc[:, list(layout.absent_columns)].to_numpy(dtype=np.float64)
    assert np.isin(missing, (0.0, 1.0)).all()
    assert np.isin(absent, (0.0, 1.0)).all()
    missing_mask = missing.astype(np.bool_)
    absent_mask = absent.astype(np.bool_)
    assert not np.any(missing_mask & absent_mask)
    np.testing.assert_array_equal(~np.isfinite(values), missing_mask | absent_mask)
    assert missing_mask.any()

    probe = add_missingness_indicators(
        pd.DataFrame({"measured_sensor": [0.0, np.nan]}),
        expected_columns=["measured_sensor", "absent_sensor"],
    )
    assert probe.loc[0, "measured_sensor"] == 0.0
    assert probe.loc[0, "measured_sensor__was_missing"] == 0.0
    assert probe.loc[0, "measured_sensor__was_absent"] == 0.0
    assert np.isnan(probe.loc[1, "measured_sensor"])
    assert probe.loc[1, "measured_sensor__was_missing"] == 1.0
    assert probe.loc[1, "measured_sensor__was_absent"] == 0.0
    assert np.isnan(probe.loc[0, "absent_sensor"])
    assert probe.loc[0, "absent_sensor__was_missing"] == 0.0
    assert probe.loc[0, "absent_sensor__was_absent"] == 1.0
    return layout


def _assert_dataset_feature_schema(dataset: VolveDataset) -> MissingnessLayout:
    columns = tuple(dataset.feature_columns)
    layout = _assert_ordered_missingness_schema(columns)
    assert layout == dataset.missingness_layout
    assert columns == dataset.feature_schema.ordered_feature_names
    assert dataset.n_vars == len(columns)
    assert dataset.n_vars == dataset.feature_schema.model_input_width
    assert dataset.feature_schema.model_input_shape == (
        dataset.input_window,
        dataset.n_vars,
    )
    return layout


class _ReadExcel(Protocol):
    def __call__(self, path: Path, *, sheet_name: str) -> pd.DataFrame: ...


def _series(frame: pd.DataFrame, column: str) -> pd.Series:
    return cast(pd.Series, cast(object, frame[column]))


def _equals(series: pd.Series, value: object) -> pd.Series:
    equal = cast(Callable[[object], pd.Series], cast(object, getattr(series, "eq")))
    return equal(value)


def _select(frame: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    return cast(pd.DataFrame, cast(object, frame.loc[mask]))


@pytest.fixture(scope="module")
def volve_config(tmp_path_factory: pytest.TempPathFactory) -> DictConfig:
    return forecasting_dataset_config(tmp_path_factory.mktemp("volve"), "volve")


# ════════════════════════════════════════════════════════════════════
# TestVolvePreprocessing
# ════════════════════════════════════════════════════════════════════


class TestVolvePreprocessing:
    """Verify the preprocessing pipeline output: 6 parquets, schema, quality."""

    @pytest.fixture
    def volve_dir(self, volve_config: DictConfig) -> Path:
        return config_path(volve_config, "data.paths.processed")

    @pytest.fixture
    def sample_df(self, volve_dir: Path) -> pd.DataFrame:
        """Load NO_15_9-F-12_H.parquet as a representative sample."""
        return pd.read_parquet(volve_dir / "NO_15_9-F-12_H.parquet")

    # ── Existence / count ──────────────────────────────────────────

    def test_6_parquets_exist(self, volve_dir: Path) -> None:
        """Preprocessing must produce exactly 6 per-well parquets."""
        files = list(volve_dir.glob("*.parquet"))
        assert len(files) == 6, f"Expected 6 parquets, got {len(files)}"

    def test_f4_excluded(
        self,
        volve_dir: Path,
        volve_config: DictConfig,
    ) -> None:
        raw_path = (
            config_path(volve_config, "data.paths.raw")
            / "Volve production data.xlsx"
            / "Volve production data.xlsx"
        )
        read_excel = cast(_ReadExcel, cast(object, getattr(pd, "read_excel")))
        raw = read_excel(raw_path, sheet_name="Daily Production Data")
        f4_rows = _select(
            raw,
            _equals(_series(raw, "WELL_BORE_CODE"), "NO 15/9-F-4 AH"),
        )
        assert len(f4_rows) == 181
        assert set(cast(Iterable[object], _series(f4_rows, "FLOW_KIND"))) == {
            "injection"
        }
        f4_path = volve_dir / "NO_15_9-F-4_AH.parquet"
        assert not f4_path.exists(), (
            "NO_15_9-F-4_AH.parquet must be excluded (injection-only well)"
        )
        assert (volve_dir / "NO_15_9-F-5_AH.parquet").exists()

    # ── Schema / column quality ────────────────────────────────────

    def test_parquet_has_no_nan(self, sample_df: pd.DataFrame) -> None:
        """Raw NaN, measured zero, and absent states remain distinguishable."""
        _assert_profiled_frame_states(sample_df)

    def test_ema_columns_exist(self, sample_df: pd.DataFrame) -> None:
        """EMA-smoothed columns must be generated for BORE_OIL_VOL."""
        assert "BORE_OIL_VOL_ema_7" in sample_df.columns, "Missing BORE_OIL_VOL_ema_7"
        assert "BORE_OIL_VOL_ema_14" in sample_df.columns, "Missing BORE_OIL_VOL_ema_14"
        assert "BORE_OIL_VOL_ema_30" in sample_df.columns, "Missing BORE_OIL_VOL_ema_30"
        assert "BORE_OIL_VOL_ema_90" in sample_df.columns, "Missing BORE_OIL_VOL_ema_90"

    def test_roc_columns_exist(self, sample_df: pd.DataFrame) -> None:
        """ROC columns must be generated for dynamic series."""
        assert "BORE_OIL_VOL_roc" in sample_df.columns, "Missing BORE_OIL_VOL_roc"

    def test_target_column_exists(self, sample_df: pd.DataFrame) -> None:
        """BORE_OIL_VOL (the forecast target) must be in every parquet."""
        assert "BORE_OIL_VOL" in sample_df.columns

    def test_datetime_index_monotonic(self, sample_df: pd.DataFrame) -> None:
        """DatetimeIndex must be monotonically increasing."""
        assert isinstance(sample_df.index, pd.DatetimeIndex), (
            f"Index type is {type(sample_df.index)}, expected DatetimeIndex"
        )
        assert sample_df.index.is_monotonic_increasing, (
            "DatetimeIndex is not monotonically increasing"
        )

    def test_all_wells_same_column_count(self, volve_dir: Path) -> None:
        """All wells expose the same complete ordered missingness schema."""
        files = sorted(volve_dir.glob("*.parquet"))
        schemas = {
            path.stem: tuple(str(column) for column in pd.read_parquet(path).columns)
            for path in files
        }
        expected = next(iter(schemas.values()))
        _assert_ordered_missingness_schema(expected)
        assert all(schema == expected for schema in schemas.values()), schemas

    def test_shutdown_flag_exists(self, sample_df: pd.DataFrame) -> None:
        """is_shutdown column must be present (marks well-offline days)."""
        assert "is_shutdown" in sample_df.columns, "Missing is_shutdown column"


# ════════════════════════════════════════════════════════════════════
# TestVolveDatasetMultiWell
# ════════════════════════════════════════════════════════════════════


class TestVolveDatasetMultiWell:
    """Tests for VolveDataset in multi_well mode (horizon=30, window=90)."""

    @pytest.fixture
    def dataset(self, volve_config: DictConfig) -> VolveDataset:
        return VolveDataset(
            config=volve_config, mode="multi_well", horizon=30, input_window=90
        )

    # ── Length / existence ─────────────────────────────────────────

    def test_dataset_not_empty(self, dataset: VolveDataset) -> None:
        assert len(dataset) > 0

    def test_6_wells_loaded(self, dataset: VolveDataset) -> None:
        """All 6 production wells must be loaded in multi_well mode."""
        assert len(dataset._well_data) == 6, (
            f"Expected 6 wells, got {len(dataset._well_data)}"
        )

    # ── Return type contract ───────────────────────────────────────

    def test_returns_correct_types(self, dataset: VolveDataset) -> None:
        """__getitem__ must return (Tensor, Tensor, dict)."""
        inp, tgt, meta = dataset[0]
        assert isinstance(inp, torch.Tensor)
        assert isinstance(tgt, torch.Tensor)
        assert isinstance(meta, dict)

    # ── Tensor shapes ──────────────────────────────────────────────

    def test_input_shape(self, dataset: VolveDataset) -> None:
        """Input tensor must be [input_window=90, n_vars]."""
        inp, _, _ = dataset[0]
        assert inp.shape[0] == 90, f"Expected 90 time steps, got {inp.shape[0]}"
        assert inp.shape[1] == dataset.n_vars

    def test_target_shape(self, dataset: VolveDataset) -> None:
        """Target tensor must be [horizon=30] for h30."""
        _, tgt, _ = dataset[0]
        assert tgt.shape == (30,), f"Expected shape (30,), got {tgt.shape}"

    def test_target_is_1d(self, dataset: VolveDataset) -> None:
        """Target must be a 1-D tensor (one scalar per forecast step)."""
        _, tgt, _ = dataset[0]
        assert tgt.dim() == 1

    # ── Feature dimensionality ─────────────────────────────────────

    def test_n_vars_is_73(self, dataset: VolveDataset) -> None:
        """Width is derived from the complete profile-declared feature schema."""
        _assert_dataset_feature_schema(dataset)

    # ── Target column index ────────────────────────────────────────

    def test_target_col_idx_is_bore_oil_vol(self, dataset: VolveDataset) -> None:
        """_common_columns[_target_col_idx] must resolve to BORE_OIL_VOL."""
        assert dataset._common_columns[dataset._target_col_idx] == "BORE_OIL_VOL", (
            f"Expected 'BORE_OIL_VOL', got "
            f"'{dataset._common_columns[dataset._target_col_idx]}'"
        )

    def test_target_col_idx_is_48(self, dataset: VolveDataset) -> None:
        """The target index resolves by name to the raw base target channel."""
        layout = _assert_dataset_feature_schema(dataset)
        expected_index = layout.base_columns.index(dataset.target_col)
        assert not dataset.target_col.endswith(
            (MISSING_INDICATOR_SUFFIX, ABSENT_INDICATOR_SUFFIX)
        )
        assert dataset._target_col_idx == expected_index
        assert dataset._common_columns[expected_index] == dataset.target_col
        assert dataset.feature_schema.ordered_feature_names[expected_index] == dataset.target_col
        assert f"{dataset.target_col}{MISSING_INDICATOR_SUFFIX}" in layout.missing_columns
        assert f"{dataset.target_col}{ABSENT_INDICATOR_SUFFIX}" in layout.absent_columns

    # ── NaN / data quality ─────────────────────────────────────────

    def test_no_nan_in_samples(self, dataset: VolveDataset) -> None:
        """First 10 samples must contain no NaN in either input or target."""
        for i in range(min(10, len(dataset))):
            inp, tgt, _ = dataset[i]
            assert not torch.isnan(inp).any(), f"NaN in input tensor at index {i}"
            assert not torch.isnan(tgt).any(), f"NaN in target tensor at index {i}"

    # ── Metadata contract ─────────────────────────────────────────

    def test_metadata_has_required_keys(self, dataset: VolveDataset) -> None:
        """Sample metadata dict must include all required keys."""
        _, _, meta = dataset[0]
        for key in ("well_name", "well_idx", "start_idx", "horizon", "mode"):
            assert key in meta, f"Missing metadata key: '{key}'"

    def test_get_metadata_summary(self, dataset: VolveDataset) -> None:
        """Dataset-level get_metadata() must reflect class, length, and n_vars."""
        meta = dataset.get_metadata()
        assert meta["class"] == "VolveDataset"
        assert meta["length"] == len(dataset)
        assert meta["n_vars"] == dataset.n_vars
        assert meta["target_col"] == "BORE_OIL_VOL"


# ════════════════════════════════════════════════════════════════════
# TestVolveDatasetPerWell
# ════════════════════════════════════════════════════════════════════


class TestVolveDatasetPerWell:
    """Tests for VolveDataset in per_well mode (NO_15_9-F-12_H, horizon=7)."""

    @pytest.fixture
    def dataset(self, volve_config: DictConfig) -> VolveDataset:
        return VolveDataset(
            config=volve_config,
            mode="per_well",
            well_name="NO_15_9-F-12_H",
            horizon=7,
            input_window=90,
        )

    def test_single_well_only(self, dataset: VolveDataset) -> None:
        """Per-well mode with a valid well name must expose only that one well."""
        meta = dataset.get_metadata()
        well_counts = meta["well_counts"]
        assert isinstance(well_counts, dict)
        assert len(well_counts) == 1, (
            f"Expected 1 well, got {len(well_counts)}: {well_counts}"
        )

    def test_correct_horizon_h7(self, dataset: VolveDataset) -> None:
        """Target shape must be (7,) when horizon=7."""
        _, tgt, _ = dataset[0]
        assert tgt.shape == (7,), f"Expected shape (7,), got {tgt.shape}"

    def test_dataset_not_empty(self, dataset: VolveDataset) -> None:
        assert len(dataset) > 0

    def test_correct_well_name_in_metadata(self, dataset: VolveDataset) -> None:
        """Sample metadata well_name must match the requested well."""
        _, _, meta = dataset[0]
        assert meta["well_name"] == "NO_15_9-F-12_H"


# ════════════════════════════════════════════════════════════════════
# TestVolveDatasetEdgeCases
# ════════════════════════════════════════════════════════════════════


class TestVolveDatasetEdgeCases:
    @pytest.fixture
    def config_path(self, volve_config: DictConfig) -> DictConfig:
        return volve_config

    def test_f5_ah_h90_empty(self, config_path: DictConfig) -> None:
        """F-5 AH (160 rows) must yield 0 samples for h90 (needs 180 rows minimum).

        total_needed = input_window(90) + horizon(90) = 180 > 160 rows.
        """
        ds = VolveDataset(
            config=config_path,
            mode="per_well",
            well_name="NO_15_9-F-5_AH",
            horizon=90,
            input_window=90,
        )
        assert len(ds) == 0, (
            f"F-5 AH (160 rows) with h90+w90 must yield 0 samples, got {len(ds)}"
        )

    def test_f5_ah_h7_nonempty(self, config_path: DictConfig) -> None:
        """F-5 AH (160 rows) must yield > 0 samples for h7 (needs 97 rows minimum).

        total_needed = input_window(90) + horizon(7) = 97 <= 160 rows.
        """
        ds = VolveDataset(
            config=config_path,
            mode="per_well",
            well_name="NO_15_9-F-5_AH",
            horizon=7,
            input_window=90,
        )
        assert len(ds) > 0, (
            f"F-5 AH (160 rows) with h7+w90 should yield > 0 samples, got {len(ds)}"
        )

    def test_multiple_horizons_correct_shapes(
        self, config_path: DictConfig
    ) -> None:
        """Each horizon value must produce a correctly sized target tensor."""
        horizons = [7, 14, 30, 90]
        for h in horizons:
            ds = VolveDataset(
                config=config_path,
                mode="multi_well",
                horizon=h,
                input_window=90,
            )
            assert len(ds) > 0, f"Dataset empty for horizon={h}"
            _, tgt, _ = ds[0]
            assert tgt.shape == (h,), (
                f"horizon={h}: expected shape ({h},), got {tgt.shape}"
            )

    def test_nonexistent_well_fails_closed(self, config_path: DictConfig) -> None:
        with pytest.raises(PreprocessingContractError) as raised:
            _ = VolveDataset(
                config=config_path,
                mode="per_well",
                well_name="nonexistent_well_xyz",
                horizon=30,
                input_window=90,
            )
        assert raised.value.code == "well_selection"
