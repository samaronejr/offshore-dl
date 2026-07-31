from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf
import pytest

import offshore_dl.run_experiment as experiment_module
from offshore_dl.data.forecasting_well_selection import (
    ExperimentDatasetOptions,
    resolve_forecasting_well_selection,
)
from offshore_dl.data.preprocessing_schema import (
    validate_preprocessing_config,
)
from offshore_dl.evaluation.scalar_metric import parse_json_value
from offshore_dl.run_experiment import build_experiment
from tests.forecasting_fixture_files import DatasetName, write_synthetic_input
from tests.forecasting_preprocessing_support import (
    INPUT_PATHS,
    config as preprocessing_config,
    invoke_preprocessor,
)
from tests.forecasting_well_selection_r2_support import (
    DATASET_CASES,
    FORECASTING_DATASET_CLASSES,
    MANIFEST_CASES,
    DatasetFactory,
    configured_fixture,
    registry_entry,
    runner_dataset,
)


@pytest.mark.parametrize(("dataset_name", "selected_well"), MANIFEST_CASES)
def test_preprocessing_manifest_records_exact_per_well_population(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset_name: DatasetName,
    selected_well: str,
) -> None:
    # Given: a producer-shaped raw fixture and exact per-well preprocessing policy.
    parent = tmp_path / dataset_name
    cfg = preprocessing_config(configs_dir, dataset_name, parent)
    OmegaConf.update(cfg, "data.preprocessing_contract.well_policy.mode", "per_well")
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy.eligible_wells",
        [selected_well],
    )
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy.selected_wells",
        [selected_well],
    )
    OmegaConf.update(cfg, "data.preprocessing_contract.well_policy.excluded_wells", [])
    OmegaConf.update(cfg, "data.preprocessing_contract.minimum_rows_per_well", 1)
    _ = write_synthetic_input(
        dataset_name,
        parent / "raw" / INPUT_PATHS[dataset_name],
        b"",
    )
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", "a" * 40)

    # When: the real preprocessor writes its deterministic manifest.
    _ = invoke_preprocessor(dataset_name, cfg)
    manifest = parse_json_value(
        (parent / "processed" / "preprocessing_manifest.json").read_text()
    )
    assert isinstance(manifest, dict)

    # Then: manifest mode and selected population exactly match the request.
    assert manifest["mode"] == "per_well"
    assert manifest["selected_wells"] == [selected_well]
    selection = resolve_forecasting_well_selection(cfg, "per_well", selected_well)
    assert manifest["selection_fingerprint"] == selection.selection_fingerprint


@pytest.mark.parametrize(
    ("dataset_name", "_dataset_class", "eligible_wells"), DATASET_CASES
)
def test_build_experiment_preserves_exact_selection_contract(
    tmp_path: Path,
    dataset_name: DatasetName,
    _dataset_class: DatasetFactory,
    eligible_wells: tuple[str, ...],
) -> None:
    # Given: the registry points to a complete synthetic forecasting config.
    cfg = configured_fixture(tmp_path, dataset_name, eligible_wells)
    config_path = tmp_path / f"{dataset_name}.yaml"
    OmegaConf.save(cfg, config_path)
    registry_record = registry_entry(experiment_module, dataset_name)
    previous_config = registry_record.get("config")
    assert isinstance(previous_config, str)
    registry_record["config"] = str(config_path)

    # When: the public experiment builder constructs one exact per-well run.
    options: ExperimentDatasetOptions = {
        "mode": "per_well",
        "well_name": eligible_wells[0],
        "input_window": 2,
        "horizon": 1,
    }
    try:
        runner, experiment_cfg = build_experiment(
            "random_forest",
            dataset_name,
            dataset_kwargs=options,
        )
    finally:
        registry_record["config"] = previous_config

    # Then: runner population and experiment config expose the same selection.
    dataset = runner_dataset(runner)
    assert isinstance(dataset, FORECASTING_DATASET_CLASSES)
    assert dataset.get_metadata()["selected_wells"] == [eligible_wells[0]]
    experiment_contract = validate_preprocessing_config(experiment_cfg)
    policy = experiment_contract.forecasting_policy
    assert policy is not None
    assert policy.mode == "per_well"
    assert policy.selected_wells == (eligible_wells[0],)
