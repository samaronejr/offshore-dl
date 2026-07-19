"""Tests for forecasting HPO shape/gap helpers."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Never

import numpy as np
import optuna
import pytest
import torch
from numpy.typing import NDArray
from omegaconf import OmegaConf

from offshore_dl.evaluation.aggregation import FoldResult, JsonValue
from offshore_dl.training.optuna_objective import OptunaObjective
from scripts.run_optuna_hpo import (
    _forecast_cv_gap,
    _forecast_model_kwargs,
    _forecast_split_metadata,
)


class TinyForecastDataset:
    horizon = 14
    input_window = 90
    gap = 0
    _target_col_idx = 5

    def __init__(self) -> None:
        self.cfg = OmegaConf.create(
            {
                "data": {
                    "task": "forecasting",
                    "cv_gap_policy": "causal_horizon",
                    "cv_gap": None,
                    "forecasting": {
                        "input_window": 90,
                        "default_horizon": 30,
                        "gap": 0,
                    },
                }
            }
        )

    def __getitem__(self, _idx: int):
        return torch.zeros(90, 17), torch.zeros(self.horizon), {"well_idx": 0, "target_start": 90}



def test_forecast_hpo_kwargs_use_actual_dataset_shape() -> None:
    dataset = TinyForecastDataset()
    entry = {
        "kwargs": {
            "task": "forecasting",
            "n_vars": 999,
            "window_size": 30,
            "horizon": 30,
        }
    }

    kwargs = _forecast_model_kwargs(entry, dataset, horizon_days=dataset.horizon)

    assert kwargs["n_vars"] == 17
    assert kwargs["window_size"] == 90
    assert kwargs["horizon"] == 14
    assert kwargs["target_channel"] == 5



def test_forecast_hpo_gap_uses_active_horizon_not_config_default() -> None:
    dataset = TinyForecastDataset()

    assert _forecast_cv_gap(dataset.cfg, dataset) == 14

    meta = _forecast_split_metadata(
        dataset.cfg,
        dataset,
        n_train=100,
        n_test=20,
        n_cv_folds=3,
        n_trial_folds=2,
    )
    assert meta["cv_gap"] == 14
    assert meta["outer_gap"] == 14
    assert meta["inner_gap"] == 14
    assert meta["horizon"] == 14
    assert meta["n_trial_folds"] == 2


def test_pruned_mase_trial_preserves_partial_provenance_and_fold_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a real Optuna trial that prunes after one producer-shaped MASE fold.
    metrics: dict[str, JsonValue] = {
        "mae": 1.5,
        "rmse": 3.0**0.5,
        "r2": 0.7647058823529411,
        "r2_prod": 0.7647058823529411,
        "mase": 1.0,
        "mase_flat": float("nan"),
        "mase_group_macro": 1.0,
        "mase_group_weighted": 1.0,
        "mase_flat_naive_mae": float("nan"),
        "mase_flat_scale_n": 0,
        "mase_group_macro_naive_mae": 1.5,
        "mase_group_weighted_naive_mae": 1.5,
        "mase_group_scale_n": 8,
        "mase_naive_mae": 1.5,
        "mase_aggregation": "group_weighted",
        "mase_denominator_source": "grouped_train",
        "mase_valid": True,
        "mase_warning": "",
        "mase_seasonal_period": 1,
        "mase_uses_y_train": True,
        "mase_denominator_sample_size": 8,
        "mase_scale_n": 8,
        "mase_definition_schema_version": 1,
    }

    class ReplayOneFoldRunner:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def run(
            self,
            use_mlflow: bool = False,
            fold_callback: Callable[[int, list[FoldResult]], None] | None = None,
        ) -> Never:
            del use_mlflow
            fold_results: list[FoldResult] = [
                {"metrics": metrics, "history": {}}
            ]
            assert fold_callback is not None
            fold_callback(0, fold_results)
            raise AssertionError("the threshold pruner must stop after the callback")

    class ThreeFoldCv:
        @staticmethod
        def get_splits(
            _n_samples: int,
        ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
            split = (np.array([0, 1]), np.array([2]))
            return [split, split, split]

    monkeypatch.setattr(
        "offshore_dl.training.experiment.ExperimentRunner",
        ReplayOneFoldRunner,
    )
    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.ThresholdPruner(upper=0.5),
    )
    objective = OptunaObjective(
        model_class=type("NoTrainingModel", (), {}),
        dataset=list(range(12)),
        cv_strategy=ThreeFoldCv(),
        base_cfg=OmegaConf.create({}),
        model_kwargs={"task": "forecasting"},
        primary_metric="mase",
    )

    # When: study.optimize drives the genuine TrialPruned path.
    study.optimize(objective, n_trials=1)

    # Then: the FrozenTrial remains pruned with honest partial provenance.
    trial = study.trials[0]
    assert trial.state is optuna.trial.TrialState.PRUNED
    assert trial.user_attrs["planned_fold_count"] == 3
    assert trial.user_attrs["observed_fold_count"] == 1
    assert trial.user_attrs["aggregate_stage"] == "pruned"
    assert trial.user_attrs["cv_metric_provenance"][
        "mase_denominator_source_values"
    ] == ["grouped_train"]
    assert trial.user_attrs["cv_aggregate"]["mase_expected_count"] == 1
    _ = json.dumps(trial.user_attrs, allow_nan=False)
