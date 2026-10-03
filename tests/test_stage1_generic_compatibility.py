from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import optuna
import pytest
from omegaconf import OmegaConf

from offshore_dl.evaluation.scalar_metric import JsonValue
from offshore_dl.training import optuna_utils
from offshore_dl.training.optuna_trial_metrics import (
    AggregateStage,
    TrialMetricContext,
    store_trial_metric_snapshot,
)


class _TinyModel:
    pass


def _objective(trial: optuna.Trial) -> float:
    value = trial.suggest_float("value", 0.0, 1.0)
    _ = store_trial_metric_snapshot(
        trial,
        [{"metrics": {"val_loss": value}}],
        TrialMetricContext(
            primary_metric="val_loss",
            planned_fold_count=1,
            aggregate_stage=AggregateStage.COMPLETE,
        ),
    )
    return value


def _objective_factory(
    **_kwargs: JsonValue,
) -> Callable[[optuna.Trial], float]:
    return _objective


def test_generic_hpo_retains_additional_budget_and_convergence_callback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: generic HPO configured to converge after two bounded trials.
    cfg = OmegaConf.create(
        {
            "optuna": {
                "storage": f"sqlite:///{tmp_path / 'generic.db'}",
                "pruner": "nop",
                "convergence_patience": 2,
                "convergence_threshold": 2.0,
            }
        }
    )
    monkeypatch.setattr(optuna_utils, "OptunaObjective", _objective_factory)

    # When: the existing generic mode requests a larger per-invocation budget.
    result = optuna_utils.run_hpo(
        model_class=_TinyModel,
        dataset=(),
        cv_strategy=(),
        cfg=cfg,
        model_kwargs={},
        n_trials=30,
        study_name="generic-compatible",
        resume=False,
    )

    # Then: generic convergence semantics remain distinct from Stage-1 mode.
    assert result["n_trials_total"] == 2
    assert result["n_trials_started_this_run"] == 2
    assert len(result["trials"]) == 2
