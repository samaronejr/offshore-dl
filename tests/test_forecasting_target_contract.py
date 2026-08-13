from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from offshore_dl.data.forecasting_target_scale import ForecastingTargetContractError
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_preprocessing_support import DATASETS
from tests.forecasting_target_scale_support import (
    DATASET_CLASS_NAMES,
    forecasting_dataset,
    target_config,
    write_processed_well,
)


@pytest.mark.parametrize("dataset", DATASETS)
def test_missing_target_in_one_loaded_well_fails_closed_when_non_strict(
    configs_dir: Path,
    tmp_path: Path,
    dataset: DatasetName,
) -> None:
    cfg = target_config(configs_dir, dataset, tmp_path / dataset)
    OmegaConf.update(cfg, "data.strict_target_column", False)
    target = str(cfg.data.target_column)
    write_processed_well(
        dataset,
        cfg,
        "a",
        pd.DataFrame({target: [1.0, 2.0, 3.0], "predictor": [4.0, 5.0, 6.0]}),
    )
    write_processed_well(
        dataset,
        cfg,
        "b",
        pd.DataFrame(
            {
                "zeta_feature": [1.0, 2.0, 3.0],
                "alpha_feature": [4.0, 5.0, 6.0],
            }
        ),
    )

    with pytest.raises(ForecastingTargetContractError) as error:
        _ = forecasting_dataset(dataset, cfg, 1, mode="multi_well")

    assert str(error.value) == (
        f"{DATASET_CLASS_NAMES[dataset]}: well 'b' is missing configured target "
        f"{target!r}; available columns=['alpha_feature', 'zeta_feature']"
    )


@pytest.mark.parametrize("dataset", DATASETS)
def test_globally_missing_target_fails_closed_when_non_strict(
    configs_dir: Path,
    tmp_path: Path,
    dataset: DatasetName,
) -> None:
    cfg = target_config(configs_dir, dataset, tmp_path / dataset)
    OmegaConf.update(cfg, "data.strict_target_column", False)
    target = str(cfg.data.target_column)
    write_processed_well(
        dataset,
        cfg,
        "a",
        pd.DataFrame(
            {
                "zeta_feature": [1.0, 2.0, 3.0],
                "alpha_feature": [4.0, 5.0, 6.0],
            }
        ),
    )

    with pytest.raises(ForecastingTargetContractError) as error:
        _ = forecasting_dataset(dataset, cfg, 1, mode="multi_well")

    assert str(error.value) == (
        f"{DATASET_CLASS_NAMES[dataset]}: well 'a' is missing configured target "
        f"{target!r}; available columns=['alpha_feature', 'zeta_feature']"
    )
