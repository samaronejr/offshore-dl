from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.datasets import (
    GanymedeDataset,
    InnerMongoliaDataset,
    SPEBergDataset,
    VolveDataset,
)
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_preprocessing_support import SELECTED_WELLS, config

RAW_TARGET: Final = np.asarray([2.0, 0.0, 0.0, -3.0], dtype=np.float64)
SOURCE_COMMIT: Final = "c" * 40
DATASET_CLASS_NAMES: Final = {
    "ganymede": "GanymedeDataset",
    "spe_berg": "SPEBergDataset",
    "volve": "VolveDataset",
    "inner_mongolia": "InnerMongoliaDataset",
}


def _write_input(
    dataset: DatasetName,
    path: Path,
    raw_target: npt.NDArray[np.float64],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row_count = len(raw_target)
    dates = pd.date_range("2020-01-01", periods=row_count)
    match dataset:
        case "ganymede":
            pd.DataFrame(
                {
                    "DAYTIME": dates,
                    "WELLNAME": ["49/22-Z01Z"] * row_count,
                    "ALLOC_GAS_VOL_MMSCF": raw_target,
                    "ALLOC_GAS_VOL_SM3": np.arange(row_count, dtype=np.float64),
                    "BHP_BARG": np.arange(row_count, dtype=np.float64) + 10.0,
                    "WHP_BARG": np.arange(row_count, dtype=np.float64) + 5.0,
                }
            ).to_csv(path, index=False)
        case "spe_berg":
            production = pd.DataFrame(
                {
                    "Time (Days)": ["days", *range(row_count)],
                    "Gas Volume": ["MMscf", *raw_target],
                    "Oil Volume": [
                        "stb",
                        *(np.arange(row_count, dtype=np.float64) + 2.0),
                    ],
                }
            )
            static = pd.DataFrame({"Value": [5.0]}, index=["# Stages"])
            with pd.ExcelWriter(path) as writer:
                production.to_excel(writer, sheet_name="Production Data", index=False)
                static.to_excel(writer, sheet_name="Well Data")
        case "volve":
            production = pd.DataFrame(
                {
                    "DATEPRD": dates,
                    "FLOW_KIND": ["production"] * row_count,
                    "WELL_BORE_CODE": ["NO 15/9-F-1 C"] * row_count,
                    "BORE_OIL_VOL": raw_target,
                    "ON_STREAM_HRS": np.arange(row_count, dtype=np.float64),
                }
            )
            with pd.ExcelWriter(path) as writer:
                production.to_excel(
                    writer,
                    sheet_name="Daily Production Data",
                    index=False,
                )
        case "inner_mongolia":
            rows = [[np.nan] * 24 for _ in range(row_count)]
            for index, row in enumerate(rows):
                row[0] = pd.Timestamp("2020-01-01") + pd.Timedelta(days=index)
                row[7] = 2.0 + index
                row[13] = raw_target[index]
            production = pd.DataFrame(rows)
            liquid = pd.DataFrame(
                {
                    0: dates,
                    1: ["携液生产"] * row_count,
                }
            )
            with pd.ExcelWriter(path) as writer:
                production.to_excel(
                    writer,
                    sheet_name="production",
                    index=False,
                    header=False,
                    startrow=2,
                )
                liquid.to_excel(
                    writer,
                    sheet_name="liquid",
                    index=False,
                    header=False,
                    startrow=1,
                )


def write_target_input(
    dataset: DatasetName,
    cfg: DictConfig,
    raw_target: npt.NDArray[np.float64],
) -> None:
    well = SELECTED_WELLS[dataset]
    raw = Path(cfg.data.paths.raw)
    input_path = (
        raw
        if dataset == "ganymede"
        else raw
        / str(cfg.data.preprocessing_contract.input_policy.path_template).format(
            well=well
        )
    )
    _write_input(dataset, input_path, raw_target)


def target_config(
    configs_dir: Path,
    dataset: DatasetName,
    parent: Path,
) -> DictConfig:
    cfg = config(configs_dir, dataset, parent)
    well = SELECTED_WELLS[dataset]
    target = str(cfg.data.target_column)
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy",
        {
            "allowed_modes": ["multi_well", "per_well"],
            "mode": "multi_well",
            "eligible_wells": [well],
            "selected_wells": [well],
            "excluded_wells": [],
        },
    )
    OmegaConf.update(cfg, "data.preprocessing_contract.minimum_rows_per_well", 1)
    legacy = list(cfg.data.preprocessing_contract.legacy_in_place_log.columns)
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.legacy_in_place_log.columns",
        [column for column in legacy if column != target],
    )
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.separate_log1p_feature",
        {
            "enabled": True,
            "source_column": target,
            "output_column": f"{target}__log1p",
            "epsilon": 1.0e-8,
        },
    )
    write_target_input(dataset, cfg, RAW_TARGET)
    return cfg


def forecasting_dataset(
    dataset: DatasetName,
    cfg: DictConfig,
    horizon: int,
    *,
    mode: str = "per_well",
    well_name: str | None = None,
    input_window: int = 1,
    filter_shutdowns: bool = False,
) -> GanymedeDataset | SPEBergDataset | VolveDataset | InnerMongoliaDataset:
    well = well_name or SELECTED_WELLS[dataset]
    match dataset:
        case "ganymede":
            return GanymedeDataset(
                cfg,
                mode=mode,
                well_name=well,
                input_window=input_window,
                horizon=horizon,
                filter_shutdowns=filter_shutdowns,
            )
        case "spe_berg":
            return SPEBergDataset(
                cfg,
                mode=mode,
                well_name=well,
                input_window=input_window,
                horizon=horizon,
                filter_shutdowns=filter_shutdowns,
            )
        case "volve":
            return VolveDataset(
                cfg,
                mode=mode,
                well_name=well,
                input_window=input_window,
                horizon=horizon,
                filter_shutdowns=filter_shutdowns,
            )
        case "inner_mongolia":
            return InnerMongoliaDataset(
                cfg,
                mode=mode,
                well_name=well,
                input_window=input_window,
                horizon=horizon,
                filter_shutdowns=filter_shutdowns,
            )


def write_processed_well(
    dataset: DatasetName,
    cfg: DictConfig,
    well_name: str,
    frame: pd.DataFrame,
) -> Path:
    processed_dir = Path(cfg.data.paths.processed)
    processed_dir.mkdir(parents=True, exist_ok=True)
    safe_name = well_name.replace("/", "_") if dataset == "ganymede" else well_name
    path = processed_dir / f"{safe_name}.parquet"
    frame.to_parquet(path, index=False)
    return path


def write_minimal_processed_wells(
    dataset: DatasetName,
    cfg: DictConfig,
    target_column: str,
    wells: tuple[str, ...],
) -> None:
    frame = pd.DataFrame(
        {target_column: [1.0, 2.0, 3.0], "feature": [4.0, 5.0, 6.0]}
    )
    for well in wells:
        _ = write_processed_well(dataset, cfg, well, frame)


def dataset_sample(
    dataset: DatasetName,
    cfg: DictConfig,
) -> tuple[torch.Tensor, torch.Tensor, tuple[str, ...]]:
    instance = forecasting_dataset(dataset, cfg, 3)
    features, targets, _metadata = instance[0]
    return features, targets, tuple(instance._common_columns)
