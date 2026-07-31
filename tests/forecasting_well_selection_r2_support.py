from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import subprocess
import sys
from typing import Final, Protocol, runtime_checkable

from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.datasets import (
    GanymedeDataset,
    InnerMongoliaDataset,
    SPEBergDataset,
    VolveDataset,
)
from offshore_dl.data.preprocessing_schema import validate_preprocessing_config
from offshore_dl.utils.config import load_merged_config
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_target_scale_support import write_minimal_processed_wells


DATASETS: Final[tuple[DatasetName, ...]] = (
    "ganymede",
    "spe_berg",
    "volve",
    "inner_mongolia",
)
LAUNCHERS: Final[tuple[tuple[DatasetName, str], ...]] = tuple(
    (name, f"scripts/run_production_{name}.py") for name in DATASETS
)
ForecastingDataset = (
    GanymedeDataset | SPEBergDataset | VolveDataset | InnerMongoliaDataset
)
DatasetFactory = Callable[..., ForecastingDataset]
DATASET_CASES: Final[
    tuple[tuple[DatasetName, DatasetFactory, tuple[str, ...]], ...]
] = (
    ("ganymede", GanymedeDataset, ("49/22-Z01Z", "49/22-Z02Z")),
    ("spe_berg", SPEBergDataset, ("well_1", "well_2")),
    ("volve", VolveDataset, ("NO_15_9-F-1_C", "NO_15_9-F-5_AH")),
    ("inner_mongolia", InnerMongoliaDataset, ("54-16X", "54-21X")),
)
FORECASTING_DATASET_CLASSES: Final = (
    GanymedeDataset,
    SPEBergDataset,
    VolveDataset,
    InnerMongoliaDataset,
)
MANIFEST_CASES: Final[tuple[tuple[DatasetName, str], ...]] = tuple(
    (name, wells[0]) for name, _, wells in DATASET_CASES
)


@runtime_checkable
class RunnerWithDataset(Protocol):
    @property
    def dataset(self) -> object: ...


@runtime_checkable
class ObjectMapping(Protocol):
    def get(self, key: object, default: object = None) -> object: ...

    def __setitem__(self, key: str, value: object) -> None: ...


@runtime_checkable
class RegistryModule(Protocol):
    @property
    def DATASET_REGISTRY(self) -> object: ...


def config(dataset_name: DatasetName) -> DictConfig:
    return load_merged_config(
        "configs/base.yaml",
        f"configs/data/{dataset_name}.yaml",
    )


def well_policy(cfg: DictConfig) -> tuple[tuple[str, ...], tuple[str, ...]]:
    policy = validate_preprocessing_config(cfg).forecasting_policy
    assert policy is not None
    return policy.eligible_wells, policy.excluded_wells


def configured_fixture(
    tmp_path: Path,
    dataset_name: DatasetName,
    eligible_wells: tuple[str, ...],
    extra_wells: tuple[str, ...] = (),
) -> DictConfig:
    cfg = config(dataset_name)
    OmegaConf.update(cfg, "data.paths.processed", str(tmp_path / "processed"))
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy.eligible_wells",
        list(eligible_wells),
    )
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy.selected_wells",
        list(eligible_wells),
    )
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy.excluded_wells",
        list(extra_wells),
    )
    contract = validate_preprocessing_config(cfg)
    write_minimal_processed_wells(
        dataset_name,
        cfg,
        contract.target.column,
        (*eligible_wells, *extra_wells),
    )
    return cfg


def runner_dataset(runner: object) -> object:
    assert isinstance(runner, RunnerWithDataset)
    return runner.dataset


def registry_entry(module: object, dataset_name: DatasetName) -> ObjectMapping:
    assert isinstance(module, RegistryModule)
    registry = module.DATASET_REGISTRY
    assert isinstance(registry, ObjectMapping)
    entry = registry.get(dataset_name)
    assert isinstance(entry, ObjectMapping)
    return entry


def run_launcher(
    script: str,
    results_dir: Path,
    wells: tuple[str, ...],
    *extra: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            script,
            "--models",
            "lstm",
            "--horizons",
            "7",
            "--modes",
            "per_well",
            "--wells",
            *wells,
            "--results-dir",
            str(results_dir),
            *extra,
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )


def invalid_requests(cfg: DictConfig) -> tuple[tuple[str, ...], ...]:
    eligible, excluded = well_policy(cfg)
    requests = (
        ("NOT_A_REAL_WELL",),
        ("",),
        (eligible[0], eligible[0]),
        ("../escape",),
        (f"{eligible[0]},{eligible[1]}",),
    )
    return requests + (((excluded[0],),) if excluded else ())
