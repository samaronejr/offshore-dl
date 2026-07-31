from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Never, Protocol

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

import offshore_dl.run_experiment as run_experiment

from offshore_dl.data.forecasting_well_selection import (
    ExperimentDatasetOptions,
    build_forecasting_artifact_contract,
)
from offshore_dl.evaluation.scalar_metric import parse_json_value
from offshore_dl.evaluation.cv import (
    GroupedExpandingWindowCV,
    GroupedTemporalHoldoutSplitter,
)
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.forecasting_execution import run_governed_forecasting
from offshore_dl.utils.serialization import (
    JsonValue,
    SerializableInput,
    make_serializable,
)
from tests.forecasting_r14_support import (
    GovernedForecastDataset,
    RecordingForecastModel,
)
from tests.forecasting_well_selection_r2_support import config


class _RunAndSave(Protocol):
    def __call__(
        self,
        model_name: str,
        dataset_name: str,
        *,
        use_mlflow: bool,
        output_dir: Path,
        dataset_kwargs: ExperimentDatasetOptions | None = None,
    ) -> dict[str, JsonValue]: ...


class _ManualSeed(Protocol):
    def __call__(self, seed: int, /) -> torch.Generator: ...


if TYPE_CHECKING:
    run_and_save: _RunAndSave
    manual_seed: _ManualSeed
else:
    run_and_save = getattr(run_experiment, "run_and_save")
    manual_seed = getattr(torch, "manual_seed")


def _claim_critical_fold_snapshot(
    value: SerializableInput,
) -> tuple[JsonValue, tuple[float, ...]]:
    serialized = make_serializable(value)
    if not isinstance(serialized, list):
        raise AssertionError("forecasting folds must serialize as a list")
    semantic_folds: list[JsonValue] = []
    timings: list[float] = []
    for fold_index, item in enumerate(serialized):
        if not isinstance(item, dict):
            raise AssertionError(f"fold {fold_index} must serialize as an object")
        fold = dict(item)
        cost = fold.get("cost")
        if not isinstance(cost, dict):
            raise AssertionError(f"fold {fold_index} cost must serialize as an object")
        semantic_cost = dict(cost)
        wall_time = semantic_cost.pop("wall_time_seconds", None)
        if isinstance(wall_time, bool) or not isinstance(wall_time, (int, float)):
            raise AssertionError(
                f"fold {fold_index} wall_time_seconds must be numeric"
            )
        timings.append(float(wall_time))
        fold["cost"] = semantic_cost
        semantic_folds.append(fold)
    return semantic_folds, tuple(timings)


class _ClassificationRunner:
    def __init__(self) -> None:
        self.run_count: int = 0

    def run(self, *, use_mlflow: bool) -> dict[str, JsonValue]:
        assert not use_mlflow
        self.run_count += 1
        return {
            "fold_results": [],
            "aggregate": {},
            "cost": {},
            "experiment_name": "classification-baseline",
            "n_folds": 1,
        }

    def run_nested(
        self,
        *,
        train_pool: NDArray[np.int64],
        test_indices: NDArray[np.int64],
        use_mlflow: bool,
    ) -> Never:
        _ = (train_pool, test_indices, use_mlflow)
        raise AssertionError("classification must not use nested forecasting dispatch")


def test_generic_classification_run_and_save_keeps_standard_run_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a valid non-forecasting generic runner.
    runner = _ClassificationRunner()
    cfg = config("ganymede")
    OmegaConf.update(cfg, "data.task", "classification")
    def build_classification_experiment(
        model_name: str,
        dataset_name: str,
        max_epochs: int | None = None,
        batch_size: int | None = None,
        device: str = "cpu",
        dataset_kwargs: ExperimentDatasetOptions | None = None,
        preprocessing_profile: str | None = None,
    ) -> tuple[_ClassificationRunner, DictConfig]:
        _ = (
            model_name,
            dataset_name,
            max_epochs,
            batch_size,
            device,
            dataset_kwargs,
            preprocessing_profile,
        )
        return runner, cfg

    monkeypatch.setattr(
        "offshore_dl.run_experiment.build_experiment",
        build_classification_experiment,
    )

    # When: the generic writer executes a classification experiment.
    result = run_and_save(
        "lstm", "3w", use_mlflow=False, output_dir=tmp_path
    )

    # Then: the standard CV dispatch remains active and persists its result.
    assert runner.run_count == 1
    assert result["experiment_name"] == "classification-baseline"
    assert json.loads((tmp_path / "lstm" / "3w.json").read_text()) == result


def test_generic_governed_forecasting_run_and_save_uses_real_nested_holdout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: an actual generic runner over an exact grouped forecasting population.
    dataset = GovernedForecastDataset()
    groups = np.repeat(
        np.arange(len(dataset.selection.selected_wells)),
        dataset.samples_per_well,
    )
    cv = GroupedExpandingWindowCV(
        groups=groups,
        n_splits=1,
        min_train_ratio=0.5,
        gap=1,
    )
    runner_cfg = config("ganymede")
    OmegaConf.update(
        runner_cfg,
        "training",
        {
            "batch_size": 8,
            "max_epochs": 1,
            "early_stopping_patience": 1,
            "gradient_clip_val": 0.0,
            "scheduler": None,
        },
        merge=True,
    )
    runner = ExperimentRunner(
        model_class=RecordingForecastModel,
        dataset=dataset,
        cv_strategy=cv,
        cfg=runner_cfg,
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 1},
    )
    expected_train, expected_test = GroupedTemporalHoldoutSplitter(
        test_ratio=0.2,
        groups=groups,
        gap=cv.gap,
    ).split(len(dataset))
    RecordingForecastModel.instances.clear()
    def build_forecasting_experiment(
        model_name: str,
        dataset_name: str,
        max_epochs: int | None = None,
        batch_size: int | None = None,
        device: str = "cpu",
        dataset_kwargs: ExperimentDatasetOptions | None = None,
        preprocessing_profile: str | None = None,
    ) -> tuple[ExperimentRunner, DictConfig]:
        _ = (
            model_name,
            dataset_name,
            max_epochs,
            batch_size,
            device,
            dataset_kwargs,
            preprocessing_profile,
        )
        return runner, runner.cfg

    monkeypatch.setattr(
        run_experiment,
        "build_experiment",
        build_forecasting_experiment,
    )

    # When: the real generic forecasting writer executes end to end.
    result = run_and_save(
        "lstm",
        "ganymede",
        use_mlflow=False,
        output_dir=tmp_path,
        dataset_kwargs={"horizon": 1, "mode": "multi_well"},
    )

    # Then: held-out evidence is strict-reusable and never entered model fitting.
    artifact = build_forecasting_artifact_contract(dataset.selection, 1)
    artifact_path = tmp_path / "lstm" / artifact.filename
    stored = parse_json_value(artifact_path.read_text())
    assert isinstance(stored, dict)
    assert result["test_metrics"]
    assert result["n_train"] == len(expected_train)
    assert result["n_test"] == len(expected_test)
    cv_fold_results = result["cv_fold_results"]
    assert isinstance(cv_fold_results, list)
    assert result["n_cv_folds"] == len(cv_fold_results) == 1
    for fold in cv_fold_results:
        assert isinstance(fold, dict)
        sample_indices = fold.get("sample_indices")
        instance_ids = fold.get("instance_ids")
        assert isinstance(sample_indices, list)
        assert isinstance(instance_ids, list)
        assert instance_ids == sample_indices
    assert artifact.validate_existing(stored, artifact_path) == artifact.metadata()
    assert set(expected_train).isdisjoint(expected_test)
    assert all(
        set(model.fit_indices).isdisjoint(expected_test)
        for model in RecordingForecastModel.instances
    )


def test_governed_forecasting_selection_is_independent_of_heldout_labels() -> None:
    # Given: paired real runners that differ only in outer-heldout target labels.
    def execute(
        offset: float,
    ) -> tuple[dict[str, SerializableInput], list[tuple[list[int], float]]]:
        dataset = GovernedForecastDataset(heldout_target_offset=offset)
        groups = np.repeat(
            np.arange(len(dataset.selection.selected_wells)),
            dataset.samples_per_well,
        )
        runner = ExperimentRunner(
            model_class=RecordingForecastModel,
            dataset=dataset,
            cv_strategy=GroupedExpandingWindowCV(
                groups=groups,
                n_splits=1,
                min_train_ratio=0.5,
                gap=1,
            ),
            cfg=OmegaConf.create(
                {
                    "training": {
                        "batch_size": 8,
                        "max_epochs": 1,
                        "early_stopping_patience": 1,
                        "gradient_clip_val": 0.0,
                        "scheduler": None,
                    }
                }
            ),
            model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 1},
        )
        _ = manual_seed(41)
        RecordingForecastModel.instances.clear()
        result = run_governed_forecasting(runner, use_mlflow=False)
        fitted = [
            (model.fit_indices.copy(), float(model.weight.detach()))
            for model in RecordingForecastModel.instances
        ]
        return result, fitted

    # When: both governed executions complete.
    baseline, shifted = execute(0.0), execute(10_000.0)

    # Then: fitting/model selection is identical while held-out metrics respond.
    baseline_result, baseline_fitted = baseline
    shifted_result, shifted_fitted = shifted
    assert baseline_fitted == shifted_fitted
    baseline_folds, baseline_timings = _claim_critical_fold_snapshot(
        baseline_result["cv_fold_results"]
    )
    shifted_folds, shifted_timings = _claim_critical_fold_snapshot(
        shifted_result["cv_fold_results"]
    )
    timings = baseline_timings + shifted_timings
    assert timings
    assert all(math.isfinite(seconds) and seconds >= 0.0 for seconds in timings)
    assert baseline_folds == shifted_folds
    assert baseline_result["test_metrics"] != shifted_result["test_metrics"]
