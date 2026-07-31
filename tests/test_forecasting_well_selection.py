from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import pytest

from offshore_dl.data.forecasting_well_selection import (
    RequestedWells,
    resolve_forecasting_well_selection,
    selected_well_paths,
)
from offshore_dl.data.preprocessing_schema import (
    PreprocessingContractError,
)
from tests.forecasting_fixture_files import DatasetName
from tests.exact_dataset_suite_support import config_path, config_string
from tests.forecasting_well_selection_r2_support import (
    DATASET_CASES,
    DatasetFactory,
    configured_fixture,
)


if TYPE_CHECKING:
    class _ParquetFrame(Protocol):
        def __setitem__(self, key: str, value: float, /) -> None: ...

        def to_parquet(self, path: Path, /) -> None: ...

    class _ReadParquet(Protocol):
        def __call__(self, path: Path, /) -> _ParquetFrame: ...

    _read_parquet: _ReadParquet
else:
    import pandas as _pandas

    _read_parquet = _pandas.read_parquet


@pytest.mark.parametrize(
    ("dataset_name", "dataset_class", "eligible_wells"), DATASET_CASES
)
def test_multi_well_preserves_declared_population_on_valid_fixture(
    tmp_path: Path,
    dataset_name: DatasetName,
    dataset_class: DatasetFactory,
    eligible_wells: tuple[str, ...],
) -> None:
    # Given: a valid forecasting config and one processed parquet per declared well.
    cfg = configured_fixture(tmp_path, dataset_name, eligible_wells)

    # When: the real dataset builds windows in explicit multi-well mode.
    dataset = dataset_class(cfg, mode="multi_well", input_window=2, horizon=1)

    # Then: only the declared population contributes windows and metadata.
    well_counts = dataset.get_metadata()["well_counts"]
    assert isinstance(well_counts, dict)
    assert tuple(well_counts) == eligible_wells


@pytest.mark.parametrize(
    ("dataset_name", "dataset_class", "eligible_wells"), DATASET_CASES
)
@pytest.mark.parametrize(
    "invalid_well", (None, "", " ", "misspelled", ("first", "second"))
)
def test_per_well_rejects_malformed_or_unknown_selection_before_windows(
    tmp_path: Path,
    dataset_name: DatasetName,
    dataset_class: DatasetFactory,
    eligible_wells: tuple[str, ...],
    invalid_well: RequestedWells,
) -> None:
    # Given: eligible processed wells and an invalid exact per-well request.
    cfg = configured_fixture(tmp_path, dataset_name, eligible_wells)

    # When: the real dataset parses the request before generating windows.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = dataset_class(
            cfg,
            mode="per_well",
            well_name=invalid_well,
            input_window=2,
            horizon=1,
        )

    # Then: the typed deterministic diagnostic identifies every available ID.
    assert raised.value.code == "well_selection"
    assert all(well in str(raised.value) for well in eligible_wells)


@pytest.mark.parametrize(
    ("dataset_name", "dataset_class", "eligible_wells"), DATASET_CASES
)
def test_per_well_rejects_configured_excluded_well(
    tmp_path: Path,
    dataset_name: DatasetName,
    dataset_class: DatasetFactory,
    eligible_wells: tuple[str, ...],
) -> None:
    # Given: an excluded parquet exists beside two eligible wells.
    excluded_well = "excluded-well"
    cfg = configured_fixture(tmp_path, dataset_name, eligible_wells, (excluded_well,))

    # When: per-well mode requests the excluded identifier exactly.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = dataset_class(
            cfg,
            mode="per_well",
            well_name=excluded_well,
            input_window=2,
            horizon=1,
        )

    # Then: selection fails closed and lists only eligible IDs.
    assert raised.value.code == "well_selection"
    assert excluded_well not in raised.value.detail.split("available=")[-1]


@pytest.mark.parametrize(
    ("dataset_name", "dataset_class", "eligible_wells"), DATASET_CASES
)
def test_multi_well_excludes_unconfigured_processed_population(
    tmp_path: Path,
    dataset_name: DatasetName,
    dataset_class: DatasetFactory,
    eligible_wells: tuple[str, ...],
) -> None:
    # Given: a stale unconfigured parquet exists beside eligible wells.
    cfg = configured_fixture(tmp_path, dataset_name, eligible_wells, ("stale-well",))

    # When: the real dataset loads explicit multi-well mode.
    dataset = dataset_class(cfg, mode="multi_well", input_window=2, horizon=1)

    # Then: the stale population never contributes windows.
    well_counts = dataset.get_metadata()["well_counts"]
    assert isinstance(well_counts, dict)
    assert tuple(well_counts) == eligible_wells


@pytest.mark.parametrize(
    ("dataset_name", "dataset_class", "eligible_wells"), DATASET_CASES
)
def test_shutdown_only_per_well_fails_before_candidate_windows(
    tmp_path: Path,
    dataset_name: DatasetName,
    dataset_class: DatasetFactory,
    eligible_wells: tuple[str, ...],
) -> None:
    # Given: one exact selected well whose complete target history is shutdown-only.
    cfg = configured_fixture(tmp_path, dataset_name, eligible_wells)
    selection = resolve_forecasting_well_selection(
        cfg, "per_well", eligible_wells[0]
    )
    selected_path = selected_well_paths(
        config_path(cfg, "data.paths.processed"), selection
    )[0][1]
    frame = _read_parquet(selected_path)
    frame[config_string(cfg, "data.target_column")] = 0.0
    frame.to_parquet(selected_path)

    # When: the real dataset applies productive-window filtering.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = dataset_class(
            cfg,
            mode="per_well",
            well_name=eligible_wells[0],
            input_window=2,
            horizon=1,
            filter_shutdowns=True,
        )

    # Then: a typed diagnostic identifies the selected well and shutdown reason.
    assert raised.value.code == "shutdown_only_population"
    assert eligible_wells[0] in str(raised.value)
    assert "shutdown" in str(raised.value)
