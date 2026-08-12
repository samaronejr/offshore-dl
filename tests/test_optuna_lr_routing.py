"""Regression tests for Optuna optimizer/trainer parameter routing."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, TypedDict
from uuid import UUID

import numpy as np
import optuna
import pytest
import torch
from numpy.typing import NDArray
from omegaconf import OmegaConf

import scripts.run_optuna_hpo as hpo_script
from offshore_dl.models.lstm import LSTMModel
from offshore_dl.models import tirex_classifier
from offshore_dl.training.optuna_invocation import HpoTrialStateFields
from offshore_dl.training.optuna_trial_metrics import (
    TrialAttributeValue,
    TrialMetricSummary,
)
import offshore_dl.training.optuna_utils as optuna_utils
from offshore_dl.training.optuna_utils import OptunaObjective, aggregate_cv_fold_metrics


RF_ACCOUNTING_FIELDS: Final = frozenset(
    {
        "invocation_id",
        "n_trials",
        "n_trials_total",
        "n_trials_complete",
        "n_trials_pruned",
        "n_trials_failed",
        "n_trials_running",
        "n_trials_waiting",
        "n_trials_existing_before_run",
        "n_trials_started_this_run",
        "n_trials_foreign_started_during_run",
        "n_trials_complete_this_run",
        "n_trials_pruned_this_run",
        "n_trials_failed_this_run",
        "n_trials_running_this_run",
        "n_trials_waiting_this_run",
    }
)


class _RandomForestHpoSummary(HpoTrialStateFields):
    best_params: dict[str, object]
    best_value: float
    trials: list[TrialMetricSummary]


class _RandomForestHpoResult(TypedDict):
    hpo: _RandomForestHpoSummary


if TYPE_CHECKING:

    class _TypedHpoScript:
        @staticmethod
        def run_3w_rf_hpo(
            n_trials: int,
            device: str,
            *,
            trial_folds: int | None = None,
            final_eval: bool = True,
        ) -> _RandomForestHpoResult:
            del n_trials, device, trial_folds, final_eval
            raise AssertionError("typing-only test facade")

    typed_hpo_script = _TypedHpoScript()
else:
    typed_hpo_script = hpo_script


class _FixedTrial:
    def __init__(self) -> None:
        self.user_attrs: dict[str, TrialAttributeValue] = {}

    def suggest_float(self, name, low, high, log=False):
        values = {"lr": 0.0042, "weight_decay": 0.0123, "label_smoothing": 0.05}
        return values[name]

    def suggest_categorical(self, name, choices):
        values = {"scheduler": "cosine", "batch_size": 16, "gradient_clip_val": 0.5}
        return values[name]

    def suggest_int(self, name, low, high):
        return low

    def set_user_attr(self, key: str, value: TrialAttributeValue) -> None:
        self.user_attrs[key] = value


class _TinyDataset:
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict[str, str]]:
        return torch.zeros((2, 2)), index % 2, {"instance_id": f"event-{index}"}


class _TinyHoldout:
    def __init__(self, **_kwargs: str | float | NDArray[np.generic]) -> None:
        pass

    def split(
        self,
        _n_samples: int,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        return np.array([0, 1, 2]), np.array([3])


class _TinyCv:
    def __init__(self, **_kwargs: int | NDArray[np.generic]) -> None:
        pass

    def get_splits(
        self,
        _n_samples: int,
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        return [(np.array([0, 1]), np.array([2]))]


class _NoTrainRandomForest:
    classes_: NDArray[np.int64]
    max_features: Literal["sqrt", "log2"] | int | float | None

    def __init__(self, **_kwargs: str | int | float | bool | None) -> None:
        self.classes_ = np.asarray([0, 1], dtype=np.int64)
        self.max_features = "sqrt"

    def set_params(
        self,
        *,
        max_features: Literal["sqrt", "log2"] | int | float | None,
    ) -> _NoTrainRandomForest:
        self.max_features = max_features
        return self

    def fit(
        self,
        _features: NDArray[np.generic],
        _labels: NDArray[np.generic],
    ) -> _NoTrainRandomForest:
        return self

    def predict(self, features: NDArray[np.generic]) -> NDArray[np.int64]:
        return np.zeros(len(features), dtype=np.int64)

    def predict_proba(self, features: NDArray[np.generic]) -> NDArray[np.float64]:
        return np.tile(np.array([[0.75, 0.25]]), (len(features), 1))


def _rf_state_sum(
    fields: HpoTrialStateFields,
    suffix: Literal["", "_this_run"] = "",
) -> int:
    if suffix == "_this_run":
        return (
            fields["n_trials_complete_this_run"]
            + fields["n_trials_pruned_this_run"]
            + fields["n_trials_failed_this_run"]
            + fields["n_trials_running_this_run"]
            + fields["n_trials_waiting_this_run"]
        )
    return (
        fields["n_trials_complete"]
        + fields["n_trials_pruned"]
        + fields["n_trials_failed"]
        + fields["n_trials_running"]
        + fields["n_trials_waiting"]
    )


def test_optuna_optimizer_params_reach_kwargs_and_both_config_paths(
    monkeypatch,
) -> None:
    captured: dict = {}

    class _Runner:
        def __init__(
            self, model_class, dataset, cv_strategy, cfg, model_kwargs, **kwargs
        ):
            captured["model_class"] = model_class
            captured["cfg"] = cfg
            captured["model_kwargs"] = model_kwargs
            captured["runner_kwargs"] = kwargs

        def run(self, use_mlflow=False):
            return {
                "aggregate": aggregate_cv_fold_metrics([{"metrics": {"val_loss": 0.5}}]),
                "planned_fold_count": 1,
                "observed_fold_count": 1,
            }

    monkeypatch.setattr("offshore_dl.training.experiment.ExperimentRunner", _Runner)

    cfg = OmegaConf.create(
        {
            "training": {"lr": 0.001, "weight_decay": 0.0001, "batch_size": 64},
            "model": {"training": {"lr": 0.001, "weight_decay": 0.0001}},
        }
    )
    objective = OptunaObjective(
        model_class=LSTMModel,
        dataset=object(),
        cv_strategy=object(),
        base_cfg=cfg,
        model_kwargs={"task": "classification", "n_vars": 3},
        search_space={
            "lr": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
            "weight_decay": {"type": "float", "low": 0.0, "high": 0.1},
            "label_smoothing": {"type": "float", "low": 0.0, "high": 0.1},
            "scheduler": {"type": "categorical", "choices": ["cosine"]},
            "batch_size": {"type": "categorical", "choices": [16]},
            "gradient_clip_val": {"type": "categorical", "choices": [0.5, 1.0]},
        },
        classification_preprocessing_profile="robust_clip_scale",
    )

    assert objective(_FixedTrial()) == 0.5

    assert captured["model_kwargs"]["lr"] == 0.0042
    assert captured["model_kwargs"]["weight_decay"] == 0.0123
    assert captured["model_kwargs"]["label_smoothing"] == 0.05
    assert captured["cfg"].training.lr == 0.0042
    assert captured["cfg"].training.weight_decay == 0.0123
    assert captured["cfg"].model.training.lr == 0.0042
    assert captured["cfg"].model.training.weight_decay == 0.0123
    assert captured["cfg"].training.scheduler == "cosine"
    assert captured["cfg"].model.training.scheduler == "cosine"
    assert captured["cfg"].training.batch_size == 16
    assert captured["cfg"].training.gradient_clip_val == 0.5
    assert (
        captured["runner_kwargs"]["classification_preprocessing_profile"]
        == "robust_clip_scale"
    )


def test_final_eval_best_params_reach_kwargs_and_both_config_paths() -> None:
    from scripts.run_optuna_hpo import _apply_best_params_to_final_eval

    cfg = OmegaConf.create(
        {
            "training": {"lr": 0.001, "weight_decay": 0.0001, "batch_size": 64},
            "model": {"training": {"lr": 0.001, "weight_decay": 0.0001}},
        }
    )

    kwargs = _apply_best_params_to_final_eval(
        best_params={
            "lr": 0.0042,
            "weight_decay": 0.0123,
            "scheduler": "reduce_on_plateau",
            "batch_size": 16,
            "gradient_clip_val": 0.5,
            "branch_width": 128,
            "dropout": 0.25,
            "label_smoothing": 0.05,
        },
        base_kwargs={"task": "classification", "n_vars": 3},
        cfg=cfg,
    )

    assert kwargs["lr"] == 0.0042
    assert kwargs["weight_decay"] == 0.0123
    assert kwargs["branch_hidden"] == [128, 128]
    assert "branch_width" not in kwargs
    assert kwargs["dropout"] == 0.25
    assert kwargs["label_smoothing"] == 0.05

    assert cfg.training.lr == 0.0042
    assert cfg.training.weight_decay == 0.0123
    assert cfg.model.training.lr == 0.0042
    assert cfg.model.training.weight_decay == 0.0123
    assert cfg.training.scheduler == "reduce_on_plateau"
    assert cfg.model.training.scheduler == "reduce_on_plateau"
    assert cfg.training.batch_size == 16
    assert cfg.training.gradient_clip_val == 0.5


def test_random_forest_invocation_serializes_generic_accounting_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def ignore_storage(
        _cfg: object,
        _storage_dir: str | Path | None,
        _storage_key: str,
        *,
        resume: bool,
        force: bool,
    ) -> None:
        del resume, force

    # Given: an RF path with training replaced by a deterministic classifier.
    monkeypatch.setattr(hpo_script, "_load_3w_feature_dataset_for_hpo", _TinyDataset)
    monkeypatch.setattr(hpo_script, "HoldoutSplitter", _TinyHoldout)
    monkeypatch.setattr(hpo_script, "StratifiedGroupKFoldSKLearn", _TinyCv)
    monkeypatch.setattr(hpo_script, "_configure_optuna_storage", ignore_storage)
    rf_study = optuna.create_study(direction="maximize")

    def return_study(
        _cfg: object,
        study_name: str,
        direction: str = "minimize",
        load_if_exists: bool = True,
    ) -> optuna.Study:
        del study_name, direction, load_if_exists
        return rf_study

    monkeypatch.setattr(
        optuna_utils,
        "create_study",
        return_study,
    )
    monkeypatch.setattr(
        tirex_classifier,
        "_RANDOM_FOREST_CONSTRUCTOR",
        _NoTrainRandomForest,
    )

    # When: the real RF study.optimize consumer runs one bounded trial.
    result = typed_hpo_script.run_3w_rf_hpo(
        n_trials=1,
        device="cpu",
        trial_folds=1,
        final_eval=False,
    )

    # Then: RF exposes the generic accounting keys and UUID semantics.
    hpo = result["hpo"]
    assert RF_ACCOUNTING_FIELDS <= set(hpo)
    assert hpo["n_trials"] == hpo["n_trials_total"] == 1
    assert hpo["n_trials_complete"] == 1
    assert hpo["n_trials_started_this_run"] == 1
    assert hpo["n_trials_existing_before_run"] == 0
    assert hpo["n_trials_foreign_started_during_run"] == 0
    assert UUID(hpo["invocation_id"]).version == 4
    assert _rf_state_sum(hpo) == hpo["n_trials_total"]
    assert _rf_state_sum(hpo, "_this_run") == hpo["n_trials_started_this_run"]
    assert rf_study.trials[0].user_attrs["invocation_id"] == hpo["invocation_id"]
