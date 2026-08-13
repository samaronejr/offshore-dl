from __future__ import annotations

import importlib
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import pytest
from omegaconf import OmegaConf

from offshore_dl.data.forecasting_well_selection import (
    ForecastingWellSelection,
    RequestedWells,
    build_forecasting_artifact_contract,
    resolve_forecasting_well_selection,
    selected_well_paths,
)
from offshore_dl.data.forecasting_launcher_selection import ForecastingRunSpec
from offshore_dl.data.forecasting_preprocessing_policy import JsonValue
from offshore_dl.data.preprocessing_schema import (
    PreprocessingContractError,
    validate_preprocessing_config,
)
from tests.forecasting_well_selection_r2_support import (
    DATASETS,
    LAUNCHERS,
    config,
    well_policy,
)
from tests.forecasting_fixture_files import DatasetName


@runtime_checkable
class LauncherModule(Protocol):
    def build_plan(
        self,
        models: list[str],
        horizons: list[int] | None = None,
        modes: Sequence[str] | None = None,
        wells: RequestedWells = None,
    ) -> list[ForecastingRunSpec]: ...


def _launcher_module(dataset_name: DatasetName) -> LauncherModule:
    module: object = importlib.import_module(
        f"scripts.run_production_{dataset_name}"
    )
    assert isinstance(module, LauncherModule)
    return module


@pytest.mark.parametrize(("dataset_name", "_script"), LAUNCHERS)
def test_launcher_plan_rejects_explicit_empty_wells(
    dataset_name: DatasetName,
    _script: str,
) -> None:
    # Given: the public helper receives an explicitly empty selection.
    launcher = _launcher_module(dataset_name)

    # When: it builds a per-well production plan.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = launcher.build_plan(
            ["lstm"], horizons=[7], modes=["per_well"], wells=[]
        )

    # Then: empty is not reinterpreted as omitted/all.
    assert raised.value.code == "well_selection"


@pytest.mark.parametrize("dataset_name", DATASETS)
@pytest.mark.parametrize(
    "selection_shape",
    ("subset", "reordered"),
)
def test_multi_well_config_rejects_subset_or_reordered_population_before_io(
    dataset_name: DatasetName,
    selection_shape: Literal["subset", "reordered"],
) -> None:
    # Given: a multi-well declaration that differs from its eligible population.
    cfg = config(dataset_name)
    eligible, _excluded = well_policy(cfg)
    selected = (
        [eligible[0]]
        if selection_shape == "subset"
        else [eligible[1], eligible[0]]
    )
    OmegaConf.update(
        cfg, "data.preprocessing_contract.well_policy.mode", "multi_well"
    )
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy.selected_wells",
        selected,
    )

    # When: the public config boundary parses it without touching raw data.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = validate_preprocessing_config(cfg)

    # Then: population identity fails closed.
    assert raised.value.code == "well_count"


@pytest.mark.parametrize(
    ("field", "stale"),
    (
        ("well_mode", "multi_well"),
        ("selected_wells", ["stale-well"]),
        ("split_fingerprint", "0" * 64),
    ),
)
def test_artifact_contract_rejects_dataset_owned_selection_mismatch(
    tmp_path: Path,
    field: str,
    stale: str | list[str],
) -> None:
    # Given: result metadata is current but dataset-owned metadata is stale.
    cfg = config("ganymede")
    eligible, _excluded = well_policy(cfg)
    selection = resolve_forecasting_well_selection(cfg, "per_well", eligible[0])
    contract = build_forecasting_artifact_contract(selection, 7)
    well_counts: dict[str, JsonValue] = {eligible[0]: 3}
    stale_value: JsonValue = (
        stale if isinstance(stale, str) else [value for value in stale]
    )
    dataset_metadata: dict[str, JsonValue] = {
        **contract.metadata(),
        "well_counts": well_counts,
        "length": 3,
        field: stale_value,
    }

    # When: the producer validates before output.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = contract.validate(
            dataset_metadata,
            contract.metadata(),
            tmp_path / contract.filename,
        )

    # Then: fresh result metadata cannot mask stale dataset metadata.
    assert raised.value.code == "well_selection_mismatch"


@pytest.mark.parametrize(
    "metadata_override",
    (
        {"well_counts": {"stale-well": 3}},
        {"well_counts": {"49/22-Z01Z": 0}},
        {"length": 4},
    ),
)
def test_artifact_contract_independently_rejects_loaded_population_mismatch(
    tmp_path: Path,
    metadata_override: dict[str, JsonValue],
) -> None:
    # Given: selection metadata is current but loaded counts are inconsistent.
    cfg = config("ganymede")
    eligible, _excluded = well_policy(cfg)
    selection = resolve_forecasting_well_selection(cfg, "per_well", eligible[0])
    contract = build_forecasting_artifact_contract(selection, 7)
    well_counts: dict[str, JsonValue] = {eligible[0]: 3}
    dataset_metadata: dict[str, JsonValue] = {
        **contract.metadata(),
        "well_counts": well_counts,
        "length": 3,
    }
    dataset_metadata.update(metadata_override)

    # When: the producer validates the loaded population independently.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = contract.validate(
            dataset_metadata,
            contract.metadata(),
            tmp_path / contract.filename,
        )

    # Then: matching labels cannot conceal invalid loaded counts.
    assert raised.value.code == "well_selection_mismatch"


@pytest.mark.parametrize("dataset_name", DATASETS)
def test_selection_rejects_traversal_before_processed_path_construction(
    tmp_path: Path,
    dataset_name: DatasetName,
) -> None:
    # Given: a traversal-shaped manually constructed population.
    with pytest.raises(PreprocessingContractError) as raised:
        selection = ForecastingWellSelection(
            dataset_name, "per_well", ("../escape",)
        )
        _ = selected_well_paths(tmp_path, selection)

    # Then: path construction is never reached.
    assert raised.value.code == "well_selection"
