"""Tests for dataset implementations.

Tests are organized by dataset class. Each section runs against real data
to verify the full pipeline from raw parquet to PyTorch tensor.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from omegaconf import DictConfig

from offshore_dl.data.datasets import (
    CDFDataset,
    GanymedeDataset,
    InnerMongoliaDataset,
    SPEBergDataset,
    ThreeWDataset,
    VolveDataset,
)
from offshore_dl.data.forecasting_well_selection import (
    ForecastingSplitIdentity,
    ForecastingWellSelection,
)
from tests.exact_dataset_suite_support import (
    cdf_config,
    forecasting_dataset_config,
    threew_config,
)

# ═══════════════════════════════════════════════════════════════════
# 3W Dataset Tests
# ═══════════════════════════════════════════════════════════════════


@pytest.fixture(scope="module")
def threew_fixture(tmp_path_factory: pytest.TempPathFactory) -> DictConfig:
    return threew_config(tmp_path_factory.mktemp("threew"))


@pytest.fixture(scope="module")
def cdf_fixture(tmp_path_factory: pytest.TempPathFactory) -> DictConfig:
    return cdf_config(tmp_path_factory.mktemp("cdf"))


@pytest.fixture(scope="module")
def ganymede_fixture(tmp_path_factory: pytest.TempPathFactory) -> DictConfig:
    return forecasting_dataset_config(tmp_path_factory.mktemp("ganymede"), "ganymede")


class TestThreeWDataset:
    """Tests for the 3W anomaly classification dataset."""

    @pytest.fixture
    def dataset(self, threew_fixture: DictConfig) -> ThreeWDataset:
        return ThreeWDataset(
            config=threew_fixture,
            window_size=100,
            window_stride=5000,
            cache_in_memory=False,
            class_ids=[0, 1, 7],
            max_instances_per_class=3,
        )

    def test_dataset_not_empty(self, dataset: ThreeWDataset) -> None:
        """Dataset should have > 0 samples."""
        assert len(dataset) > 0

    def test_getitem_returns_correct_types(self, dataset: ThreeWDataset) -> None:
        """__getitem__ should return (Tensor, int, dict)."""
        tensor, label, metadata = dataset[0]
        assert isinstance(tensor, torch.Tensor)
        assert isinstance(label, int)
        assert isinstance(metadata, dict)

    def test_tensor_shape(self, dataset: ThreeWDataset) -> None:
        """Feature tensor should be [window_size, n_vars]."""
        tensor, _, _ = dataset[0]
        assert tensor.shape == (100, 81)
        assert tensor.shape[-1] == len(dataset.feature_schema.ordered_feature_names)

    def test_tensor_dtype(self, dataset: ThreeWDataset) -> None:
        """Feature tensor should be float32."""
        tensor, _, _ = dataset[0]
        assert tensor.dtype == torch.float32

    def test_label_in_valid_range(self, dataset: ThreeWDataset) -> None:
        """Labels should be integers in [0, 9]."""
        for i in range(min(50, len(dataset))):
            _, label, _ = dataset[i]
            assert 0 <= label <= 9, f"Label {label} out of range at index {i}"

    def test_no_nan_in_tensor(self, dataset: ThreeWDataset) -> None:
        """Output tensors should have no NaN values."""
        for i in range(min(20, len(dataset))):
            tensor, _, _ = dataset[i]
            assert not torch.isnan(tensor).any(), f"NaN found at index {i}"

    def test_metadata_has_required_keys(self, dataset: ThreeWDataset) -> None:
        """Metadata should include well_id, class_id, source_type."""
        _, _, metadata = dataset[0]
        assert "well_id" in metadata
        assert "class_id" in metadata
        assert "source_type" in metadata
        assert "instance_id" in metadata

    def test_get_metadata_returns_summary(self, dataset: ThreeWDataset) -> None:
        """Dataset-level metadata should include class counts."""
        meta = dataset.get_metadata()
        assert meta["class"] == "ThreeWDataset"
        assert meta["length"] == len(dataset)
        assert meta["n_vars"] == 81
        assert "class_counts" in meta


# ═══════════════════════════════════════════════════════════════════
# CDF Dataset Tests
# ═══════════════════════════════════════════════════════════════════


class TestCDFDatasetReconstruction:
    """Tests for CDF dataset in reconstruction mode."""

    @pytest.fixture
    def dataset(self, cdf_fixture: DictConfig) -> CDFDataset:
        return CDFDataset(
            config=cdf_fixture,
            mode="reconstruction",
            window_stride=100,  # fast testing
        )

    def test_dataset_not_empty(self, dataset: CDFDataset) -> None:
        assert len(dataset) > 0

    def test_returns_two_tensors_and_dict(self, dataset: CDFDataset) -> None:
        inp, target, meta = dataset[0]
        assert isinstance(inp, torch.Tensor)
        assert isinstance(target, torch.Tensor)
        assert isinstance(meta, dict)

    def test_reconstruction_input_equals_target(self, dataset: CDFDataset) -> None:
        inp, target, _ = dataset[0]
        assert torch.equal(inp, target)

    def test_tensor_shape(self, dataset: CDFDataset) -> None:
        inp, target, _ = dataset[0]
        assert inp.shape[0] == 48  # window_size from config
        assert inp.shape[1] == 11  # 11 sensor columns (dropped 1 all-NaN)
        assert inp.shape == target.shape

    def test_no_nan_in_tensors(self, dataset: CDFDataset) -> None:
        for i in range(min(10, len(dataset))):
            inp, target, _ = dataset[i]
            assert not torch.isnan(inp).any()
            assert not torch.isnan(target).any()

    def test_dropped_column_absent(self, dataset: CDFDataset) -> None:
        meta = dataset.get_metadata()
        # The 100%-missing column should not appear
        for col in meta["columns"]:
            assert "Poly Eff Dev" not in col


class TestCDFDatasetPrediction:
    """Tests for CDF dataset in prediction mode."""

    @pytest.fixture
    def dataset(self, cdf_fixture: DictConfig) -> CDFDataset:
        return CDFDataset(
            config=cdf_fixture,
            mode="prediction",
            window_stride=100,
        )

    def test_prediction_shapes(self, dataset: CDFDataset) -> None:
        inp, target, _ = dataset[0]
        assert inp.shape[0] == 48  # window_size
        assert target.shape[0] == 12  # prediction_horizon
        assert inp.shape[1] == target.shape[1]  # same n_vars

    def test_input_target_not_equal(self, dataset: CDFDataset) -> None:
        inp, target, _ = dataset[0]
        # Different sizes means they can't be equal
        assert inp.shape[0] != target.shape[0]


# ═══════════════════════════════════════════════════════════════════
# Ganymede Dataset Tests
# ═══════════════════════════════════════════════════════════════════


class TestGanymedeDatasetMultiWell:
    """Tests for Ganymede multi-well forecasting dataset."""

    @pytest.fixture
    def dataset(self, ganymede_fixture: DictConfig) -> GanymedeDataset:
        return GanymedeDataset(
            config=ganymede_fixture,
            mode="multi_well",
            horizon=30,
            input_window=90,
        )

    def test_dataset_not_empty(self, dataset: GanymedeDataset) -> None:
        assert len(dataset) > 0

    def test_returns_correct_types(self, dataset: GanymedeDataset) -> None:
        inp, target, meta = dataset[0]
        assert isinstance(inp, torch.Tensor)
        assert isinstance(target, torch.Tensor)
        assert isinstance(meta, dict)

    def test_input_shape(self, dataset: GanymedeDataset) -> None:
        inp, _, _ = dataset[0]
        assert inp.shape[0] == 90  # input_window

    def test_target_shape(self, dataset: GanymedeDataset) -> None:
        _, target, _ = dataset[0]
        assert target.shape[0] == 30  # horizon

    def test_target_is_1d(self, dataset: GanymedeDataset) -> None:
        _, target, _ = dataset[0]
        assert target.dim() == 1  # scalar target per timestep

    def test_no_temporal_overlap(self, dataset: GanymedeDataset) -> None:
        """Input window must end strictly before target window starts."""
        _, _, meta = dataset[0]
        assert meta["input_end"] <= meta["target_end"] - meta["horizon"]

    def test_multiple_wells_in_multi_mode(self, dataset: GanymedeDataset) -> None:
        meta = dataset.get_metadata()
        well_counts = meta["well_counts"]
        assert isinstance(well_counts, dict)
        assert len(well_counts) > 1  # multiple wells

    def test_no_nan(self, dataset: GanymedeDataset) -> None:
        for i in range(min(10, len(dataset))):
            inp, target, _ = dataset[i]
            assert not torch.isnan(inp).any()
            assert not torch.isnan(target).any()


@pytest.mark.parametrize(
    ("dataset_name", "dataset_cls", "well_name"),
    [
        ("ganymede", GanymedeDataset, "well-a"),
        ("spe_berg", SPEBergDataset, "well_1"),
        ("volve", VolveDataset, "NO_15_9-F-1_C"),
        ("inner_mongolia", InnerMongoliaDataset, "58-25"),
    ],
)
def test_forecasting_datasets_honor_gap(
    dataset_name: str, dataset_cls, well_name: str
) -> None:
    dataset = dataset_cls.__new__(dataset_cls)
    predictor_array = np.arange(30, dtype=np.float32).reshape(10, 3)
    raw_target = predictor_array[:, 1].copy()
    dataset._samples = [(0, 0)]
    dataset._well_data = [(well_name, None)]
    dataset._arrays = [predictor_array]
    dataset._raw_targets = [raw_target]
    dataset.input_window = 3
    dataset.gap = 1
    dataset.horizon = 2
    dataset._target_col_idx = 1
    dataset.mode = "multi_well"
    dataset.selection = ForecastingWellSelection(
        dataset_name, "multi_well", (well_name,)
    )
    dataset.split_identity = ForecastingSplitIdentity(
        dataset_name,
        dataset.selection.selection_fingerprint,
        dataset.selection.well_mode,
        dataset.selection.selected_wells,
        "a" * 64,
        "b" * 64,
        ((well_name, "c" * 64),),
        dataset.input_window,
        dataset.horizon,
        dataset.gap,
        False,
    )
    predictor_array[4:6, 1] = -999.0

    inp, target, meta = dataset[0]

    assert torch.equal(
        inp,
        torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=torch.float32),
    )
    assert torch.equal(target, torch.from_numpy(raw_target[4:6].copy()))
    assert meta["target_start"] == 4
    assert meta["target_end"] == 6
    assert meta["gap"] == 1


class TestGanymedeDatasetPerWell:
    """Tests for Ganymede per-well mode."""

    @pytest.fixture
    def dataset(self, ganymede_fixture: DictConfig) -> GanymedeDataset:
        return GanymedeDataset(
            config=ganymede_fixture,
            mode="per_well",
            well_name="49/22-Z01Z",
            horizon=7,
            input_window=30,
        )

    def test_single_well_only(self, dataset: GanymedeDataset) -> None:
        meta = dataset.get_metadata()
        well_counts = meta["well_counts"]
        assert isinstance(well_counts, dict)
        assert len(well_counts) == 1

    def test_correct_horizon(self, dataset: GanymedeDataset) -> None:
        _, target, _ = dataset[0]
        assert target.shape[0] == 7
