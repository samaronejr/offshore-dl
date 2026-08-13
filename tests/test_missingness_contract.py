from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from offshore_dl.data.datasets import (
    GanymedeDataset,
    InnerMongoliaDataset,
    SPEBergDataset,
    VolveDataset,
)
from offshore_dl.data.feature_schema import (
    ALL_MISSING_REASON,
)
from offshore_dl.data.forecasting_transforms import add_missingness_indicators
from offshore_dl.data.missingness import (
    MissingnessLayout,
    fit_profiled_input_imputer,
    transform_profiled_values,
)
from offshore_dl.data.preprocessing_schema import build_target_observation_metadata
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_preprocessing_support import (
    DATASETS,
    config,
    output_path,
    run_synthetic,
)
from tests.forecasting_target_scale_support import write_processed_well

ForecastDataset: TypeAlias = (
    GanymedeDataset | SPEBergDataset | VolveDataset | InnerMongoliaDataset
)
FORECAST_DATASET_CLASSES: dict[DatasetName, type[ForecastDataset]] = {
    "ganymede": GanymedeDataset,
    "spe_berg": SPEBergDataset,
    "volve": VolveDataset,
    "inner_mongolia": InnerMongoliaDataset,
}


def test_missingness_profile_preserves_feature_states_and_target_exclusions(
    tmp_path: Path,
) -> None:
    # Given: measured zero, explicit NaN, an absent sensor, and held-out sentinels.
    base_columns = ("measured_flow", "optional_sensor", "absent_sensor")
    input_path = tmp_path / "synthetic-features.csv"
    pd.DataFrame(
        {
            "measured_flow": [0.0, np.nan, 4.0, 1000.0],
            "optional_sensor": [np.nan, np.nan, np.nan, 500.0],
        }
    ).to_csv(input_path, index=False)
    frame = pd.read_csv(input_path)

    # When: feature state is captured before train-only finite-median fitting.
    profiled = add_missingness_indicators(
        frame,
        expected_columns=list(base_columns),
    )
    missing_columns = tuple(f"{name}__was_missing" for name in base_columns)
    absent_columns = tuple(f"{name}__was_absent" for name in base_columns)
    layout = MissingnessLayout(base_columns)
    training_values = profiled.loc[
        [0, 1, 2], layout.ordered_columns
    ].to_numpy(dtype=np.float64)
    imputer = fit_profiled_input_imputer(
        training_values,
        layout,
    )
    transformed = transform_profiled_values(
        profiled.loc[:, layout.ordered_columns].to_numpy(dtype=np.float64),
        layout,
        imputer,
    )
    target_metadata = build_target_observation_metadata(
        np.asarray([0.0, np.nan, np.inf, 3.0], dtype=np.float64)
    )

    # Then: all feature states, fallback reasons, and exclusions stay distinct.
    assert tuple(profiled.columns) == base_columns + missing_columns + absent_columns
    width = len(base_columns)
    assert transformed[0, 0] == 0.0
    assert transformed[0, width] == 0.0
    assert transformed[0, 2 * width] == 0.0
    assert transformed[1, width] == 1.0
    assert transformed[1, 2 * width] == 0.0
    assert transformed[0, width + 2] == 0.0
    assert transformed[0, 2 * width + 2] == 1.0
    assert imputer.channels[0].fill_value == 2.0
    assert imputer.channels[1].fill_value == 0.0
    assert imputer.channels[1].reason == ALL_MISSING_REASON
    assert imputer.channels[2].fill_value == 0.0
    assert imputer.channels[2].reason == ALL_MISSING_REASON
    assert target_metadata.observed_target_mask == (True, False, False, True)
    assert target_metadata.observed_count == 2
    assert target_metadata.excluded_count == 2


@pytest.mark.parametrize("dataset_name", DATASETS)
def test_forecasting_preprocessor_preserves_state_before_fill(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset_name: DatasetName,
) -> None:
    # Given: a synthetic source with an observed target, explicit NaN, and zero.
    parent = tmp_path / dataset_name

    # When: the governed preprocessor writes its synthetic parquet.
    run_synthetic(configs_dir, parent, monkeypatch, dataset_name)
    cfg = config(configs_dir, dataset_name, parent)
    frame = pd.read_parquet(output_path(parent, dataset_name))
    target = str(cfg.data.target_column)
    base_columns = tuple(
        str(column)
        for column in frame.columns
        if not str(column).endswith(("__was_missing", "__was_absent"))
    )
    missing_columns = tuple(f"{column}__was_missing" for column in base_columns)
    absent_columns = tuple(f"{column}__was_absent" for column in base_columns)

    # Then: raw target states and canonical indicator order survive the fill stage.
    assert tuple(frame.columns) == base_columns + missing_columns + absent_columns
    assert frame[target].iloc[0] == 1.0
    assert np.isnan(frame[target].iloc[1])
    assert frame[target].iloc[2] == 0.0
    assert frame[f"{target}__was_missing"].tolist() == [0.0, 1.0, 0.0]
    assert frame[f"{target}__was_absent"].tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("dataset_name", DATASETS)
def test_forecasting_dataset_preserves_states_and_target_exclusion_counts(
    configs_dir: Path,
    tmp_path: Path,
    dataset_name: DatasetName,
) -> None:
    # Given: two wells with zero, explicit NaN, all-missing, and absent channels.
    parent = tmp_path / dataset_name
    cfg = config(configs_dir, dataset_name, parent)
    eligible_wells = tuple(
        str(well)
        for well in cfg.data.preprocessing_contract.well_policy.eligible_wells[:2]
    )
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy",
        {
            "allowed_modes": ["multi_well", "per_well"],
            "mode": "multi_well",
            "eligible_wells": list(eligible_wells),
            "selected_wells": list(eligible_wells),
            "excluded_wells": [],
        },
    )
    OmegaConf.update(cfg, "data.preprocessing_contract.minimum_rows_per_well", 1)
    target = str(cfg.data.target_column)
    first = pd.DataFrame(
        {
            target: [1.0, 2.0, 3.0, 4.0, 5.0],
            "measured_sensor": [0.0, np.nan, 2.0, 3.0, 4.0],
            "all_missing_sensor": [np.nan] * 5,
            "optional_sensor": [10.0, 11.0, 12.0, 13.0, 14.0],
        }
    )
    second = pd.DataFrame(
        {
            target: [1.0, 2.0, np.nan, 4.0, 5.0],
            "measured_sensor": [5.0, 6.0, 7.0, 8.0, 9.0],
        }
    )
    write_processed_well(dataset_name, cfg, eligible_wells[0], first)
    write_processed_well(dataset_name, cfg, eligible_wells[1], second)

    # When: the governed dataset aligns both wells into model input arrays.
    dataset_class = FORECAST_DATASET_CLASSES[dataset_name]
    dataset = dataset_class(
        cfg,
        mode="multi_well",
        input_window=2,
        horizon=1,
    )
    metadata = dataset.get_metadata()
    columns = tuple(dataset.feature_columns)
    first_values, second_values = dataset._arrays

    # Then: feature states and the excluded unobserved target remain countable.
    base_columns = tuple(column for column in columns if "__was_" not in column)
    assert columns == (
        base_columns
        + tuple(f"{column}__was_missing" for column in base_columns)
        + tuple(f"{column}__was_absent" for column in base_columns)
    )
    measured = base_columns.index("measured_sensor")
    all_missing = base_columns.index("all_missing_sensor")
    optional = base_columns.index("optional_sensor")
    width = len(base_columns)
    assert first_values[0, measured] == 0.0
    assert first_values[0, measured + width] == 0.0
    assert first_values[0, measured + 2 * width] == 0.0
    assert first_values[1, measured] == 0.0
    assert first_values[1, measured + width] == 1.0
    assert first_values[1, measured + 2 * width] == 0.0
    assert first_values[0, all_missing + width] == 1.0
    assert first_values[0, all_missing + 2 * width] == 0.0
    assert second_values[0, optional + width] == 0.0
    assert second_values[0, optional + 2 * width] == 1.0
    assert metadata["target_observation_count"] == 9
    assert metadata["target_unobserved_count"] == 1
    assert metadata["excluded_unobserved_target_windows"] == 1
    masked_index = next(
        index
        for index in range(len(dataset))
        if not bool(dataset[index][2]["observed_target_mask"].all())
    )
    assert dataset[masked_index][2]["observed_target_mask"].tolist() == [False]


def test_profiled_input_imputer_fits_only_explicit_training_rows(
    configs_dir: Path,
    tmp_path: Path,
) -> None:
    parent = tmp_path / "ganymede"
    cfg = config(configs_dir, "ganymede", parent)
    well = str(cfg.data.preprocessing_contract.well_policy.eligible_wells[0])
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy",
        {
            "allowed_modes": ["multi_well", "per_well"],
            "mode": "per_well",
            "eligible_wells": [well],
            "selected_wells": [well],
            "excluded_wells": [],
        },
    )
    write_processed_well(
        "ganymede",
        cfg,
        well,
        pd.DataFrame(
            {
                str(cfg.data.target_column): [1.0, 2.0, 3.0, 4.0],
                "sensor": [1.0, np.nan, 1000.0, np.nan],
            }
        ),
    )
    dataset = GanymedeDataset(
        cfg,
        mode="per_well",
        well_name=well,
        input_window=1,
        horizon=1,
    )

    dataset.fit_input_imputer([(0, 0), (0, 1)])

    sensor = dataset.missingness_layout.base_columns.index("sensor")
    assert dataset._arrays[0][1, sensor] == pytest.approx(1.0)
    assert dataset._arrays[0][3, sensor] == pytest.approx(1.0)
    channel = dataset.imputation_metadata[sensor]
    assert channel["fill_value"] == pytest.approx(1.0)
    assert channel["training_observation_count"] == 1
