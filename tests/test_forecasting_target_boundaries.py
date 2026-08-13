from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from offshore_dl.data.forecasting_target_scale import ForecastingTargetContractError
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_preprocessing_support import (
    DATASETS,
    SELECTED_WELLS,
    invoke_preprocessor,
    output_path,
)
from tests.forecasting_target_scale_support import (
    DATASET_CLASS_NAMES,
    SOURCE_COMMIT,
    forecasting_dataset,
    target_config,
    write_processed_well,
    write_target_input,
)

NONFINITE_TARGETS: Final = np.asarray(
    [8.0, 0.0, -3.0, np.nan, 4.0, np.inf, 5.0, -np.inf, 6.0],
    dtype=np.float64,
)


@pytest.mark.parametrize("dataset", DATASETS)
def test_shutdown_filter_uses_exact_nonzero_configured_threshold(
    configs_dir: Path,
    tmp_path: Path,
    dataset: DatasetName,
) -> None:
    # Given: finite negative horizons around a nonzero physical shutdown threshold.
    cfg = target_config(configs_dir, dataset, tmp_path / dataset)
    target = str(cfg.data.target_column)
    threshold = 2.5
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.shutdown.threshold",
        threshold,
    )
    write_processed_well(
        dataset,
        cfg,
        SELECTED_WELLS[dataset],
        pd.DataFrame(
            {
                target: [9.0, threshold, -3.0, threshold, threshold],
                "predictor": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        ),
    )

    # When: shutdown filtering is enabled for a two-step horizon.
    instance = forecasting_dataset(
        dataset,
        cfg,
        2,
        filter_shutdowns=True,
    )
    returned = [
        (int(instance[index][2]["start_idx"]), instance[index][1].tolist())
        for index in range(len(instance))
    ]

    # Then: mixed finite-negative horizons stay and only all-threshold y is removed.
    assert returned == [
        (0, [threshold, -3.0]),
        (1, [-3.0, threshold]),
    ]


@pytest.mark.parametrize("dataset", DATASETS)
def test_positive_gap_multi_horizon_two_well_boundaries_are_disjoint(
    configs_dir: Path,
    tmp_path: Path,
    dataset: DatasetName,
) -> None:
    # Given: two wells, a positive gap, a two-step horizon, and one incomplete y.
    cfg = target_config(configs_dir, dataset, tmp_path / dataset)
    OmegaConf.update(cfg, "data.forecasting.gap", 2)
    target = str(cfg.data.target_column)
    finite = np.arange(10, dtype=np.float64)
    incomplete = finite.copy()
    incomplete[6] = np.nan
    for well_name, values in (("a", finite), ("b", incomplete)):
        write_processed_well(
            dataset,
            cfg,
            well_name,
            pd.DataFrame(
                {
                    target: values,
                    "predictor": np.arange(10, dtype=np.float64) + 20.0,
                }
            ),
        )

    # When: the public multi-well loader builds complete target windows.
    instance = forecasting_dataset(
        dataset,
        cfg,
        2,
        mode="multi_well",
        input_window=2,
    )
    starts_by_well: dict[str, list[int]] = {"a": [], "b": []}
    for index in range(len(instance)):
        _features, targets, metadata = instance[index]
        well_name = str(metadata["well_name"])
        starts_by_well[well_name].append(int(metadata["start_idx"]))
        assert int(metadata["input_end"]) + 2 == int(metadata["target_start"])
        assert set(
            range(int(metadata["start_idx"]), int(metadata["input_end"]))
        ).isdisjoint(
            range(int(metadata["target_start"]), int(metadata["target_end"]))
        )
        assert np.isfinite(targets.numpy()).all()

    # Then: admission remains per-well and incomplete horizons alone are excluded.
    assert starts_by_well == {
        "a": [0, 1, 2, 3, 4],
        "b": [0, 3, 4],
    }


@pytest.mark.parametrize("dataset", DATASETS)
def test_nonfinite_target_horizons_are_excluded_without_altering_finite_targets(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
) -> None:
    cfg = target_config(configs_dir, dataset, tmp_path / dataset)
    write_target_input(dataset, cfg, NONFINITE_TARGETS)
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", SOURCE_COMMIT)

    _ = invoke_preprocessor(dataset, cfg)
    frame = pd.read_parquet(output_path(tmp_path / dataset, dataset))
    target = str(cfg.data.target_column)
    np.testing.assert_array_equal(frame[target].to_numpy(), NONFINITE_TARGETS)

    instance = forecasting_dataset(dataset, cfg, 1)
    returned: dict[int, float] = {}
    for index in range(len(instance)):
        _features, targets, metadata = instance[index]
        assert np.isfinite(targets.numpy()).all()
        returned[int(metadata["target_start"])] = float(targets[0])

    assert returned == {1: 0.0, 2: -3.0, 4: 4.0, 6: 5.0, 8: 6.0}


@pytest.mark.parametrize("dataset", DATASETS)
def test_raw_autoregressive_lag_precedes_a_disjoint_forecast_horizon(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
) -> None:
    cfg = target_config(configs_dir, dataset, tmp_path / dataset)
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", SOURCE_COMMIT)
    _ = invoke_preprocessor(dataset, cfg)
    frame = pd.read_parquet(output_path(tmp_path / dataset, dataset))
    target = str(cfg.data.target_column)
    log_feature = f"{target}__log1p"
    raw = frame[target].to_numpy(dtype=np.float32)
    logged = frame[log_feature].to_numpy(dtype=np.float32)
    instance = forecasting_dataset(dataset, cfg, 1)
    columns = tuple(instance._common_columns)
    raw_index = columns.index(target)
    log_index = columns.index(log_feature)

    for index in range(len(instance)):
        features, targets, metadata = instance[index]
        start = int(metadata["start_idx"])
        input_end = int(metadata["input_end"])
        target_start = int(metadata["target_start"])
        target_end = int(metadata["target_end"])
        assert input_end <= target_start
        assert set(range(start, input_end)).isdisjoint(
            range(target_start, target_end)
        )
        assert features[0, raw_index].item() == raw[start]
        assert features[0, log_index].item() == logged[start]
        assert targets[0].item() == raw[target_start]


@pytest.mark.parametrize("dataset", DATASETS)
def test_processed_output_without_target_fails_closed(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
) -> None:
    cfg = target_config(configs_dir, dataset, tmp_path / dataset)
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", SOURCE_COMMIT)
    _ = invoke_preprocessor(dataset, cfg)
    path = output_path(tmp_path / dataset, dataset)
    target = str(cfg.data.target_column)
    processed = pd.read_parquet(path).drop(columns=target)
    processed.to_parquet(path, index=False)

    with pytest.raises(ForecastingTargetContractError) as error:
        _ = forecasting_dataset(dataset, cfg, 1)

    assert error.value.dataset_name == DATASET_CLASS_NAMES[dataset]
    assert error.value.well_name == SELECTED_WELLS[dataset]
    assert error.value.target_column == target
    assert error.value.available_columns == tuple(sorted(processed.columns))


@pytest.mark.parametrize("dataset", DATASETS)
def test_preprocessor_uses_configured_shutdown_threshold(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
) -> None:
    cfg = target_config(configs_dir, dataset, tmp_path / dataset)
    raw = np.asarray([5.0, -2.0, -2.0, 5.0], dtype=np.float64)
    write_target_input(dataset, cfg, raw)
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.shutdown.threshold",
        -2.0,
    )
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", SOURCE_COMMIT)

    _ = invoke_preprocessor(dataset, cfg)
    frame = pd.read_parquet(output_path(tmp_path / dataset, dataset))
    assert frame["is_shutdown"].tolist() == [False, False, True, False]


def test_volve_shutdown_detection_precedes_calendar_forward_fill(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset: DatasetName = "volve"
    cfg = target_config(configs_dir, dataset, tmp_path / dataset)
    well = SELECTED_WELLS[dataset]
    raw_dir = Path(cfg.data.paths.raw)
    input_path = raw_dir / str(
        cfg.data.preprocessing_contract.input_policy.path_template
    ).format(well=well)
    production = pd.DataFrame(
        {
            "DATEPRD": pd.to_datetime(["2020-01-01", "2020-01-03"]),
            "FLOW_KIND": ["production", "production"],
            "WELL_BORE_CODE": ["NO 15/9-F-1 C", "NO 15/9-F-1 C"],
            "BORE_OIL_VOL": [0.0, 0.0],
            "ON_STREAM_HRS": [24.0, 24.0],
        }
    )
    with pd.ExcelWriter(input_path) as writer:
        production.to_excel(
            writer,
            sheet_name="Daily Production Data",
            index=False,
        )
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", SOURCE_COMMIT)

    _ = invoke_preprocessor(dataset, cfg)
    frame = pd.read_parquet(output_path(tmp_path / dataset, dataset))
    np.testing.assert_array_equal(
        frame["BORE_OIL_VOL"].to_numpy(),
        np.asarray([0.0, np.nan, 0.0]),
    )
    assert frame["is_shutdown"].tolist() == [False, False, False]
