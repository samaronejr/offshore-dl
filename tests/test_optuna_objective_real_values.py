from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

import optuna
import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.evaluation.aggregation import FoldResult, JsonValue
from offshore_dl.training.optuna_objective import ObjectiveRunResult, OptunaObjective
from offshore_dl.training.optuna_trial_metrics import (
    TrialAttributeValue,
    trial_metric_summaries,
)


@dataclass(frozen=True, slots=True)
class _OneFoldCv:
    def get_splits(self, _n_samples: int) -> list[None]:
        return [None]


def _install_replay(monkeypatch: pytest.MonkeyPatch, fold: FoldResult) -> None:
    class ReplayRunner:
        def __init__(
            self,
            model_class: type,
            dataset: list[int],
            cv_strategy: _OneFoldCv,
            cfg: DictConfig,
            model_kwargs: dict[str, JsonValue],
            forecasting_preprocessing_profile: str | None,
            classification_preprocessing_profile: str | None,
        ) -> None:
            del model_class, dataset, cv_strategy, cfg, model_kwargs
            del forecasting_preprocessing_profile, classification_preprocessing_profile

        def run(
            self,
            experiment_name: str | None = None,
            use_mlflow: bool = True,
            fold_callback: Callable[[int, list[FoldResult]], None] | None = None,
        ) -> ObjectiveRunResult:
            del experiment_name, use_mlflow
            if fold_callback is not None:
                fold_callback(0, [fold])
            return {"fold_results": [fold], "n_folds": 1}

    monkeypatch.setattr("offshore_dl.training.experiment.ExperimentRunner", ReplayRunner)


def _objective(primary_metric: str) -> OptunaObjective:
    return OptunaObjective(
        model_class=type("NoTrainingModel", (), {}),
        dataset=list(range(8)),
        cv_strategy=_OneFoldCv(),
        base_cfg=OmegaConf.create({}),
        model_kwargs={"task": "forecasting"},
        primary_metric=primary_metric,
    )


class _SpyTrial:
    def __init__(self) -> None:
        self.calls: list[tuple[str] | tuple[str, float, int]] = []
        self.user_attrs: dict[str, TrialAttributeValue] = {}

    def report(self, value: float, step: int) -> None:
        self.calls.append(("report", value, step))

    def should_prune(self) -> bool:
        self.calls.append(("should_prune",))
        return False

    def set_user_attr(self, key: str, value: TrialAttributeValue) -> None:
        self.user_attrs[key] = value


def test_fraction_val_loss_completes_and_persists_json_float(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the declared fold history contains a representable Fraction.
    _install_replay(
        monkeypatch,
        {"metrics": {"mae": 9.0}, "history": {"final_val_loss": Fraction(1, 2)}},
    )
    study = optuna.create_study(direction="minimize")

    # When: a real study evaluates the fully covered objective.
    study.optimize(_objective("val_loss"), n_trials=1)

    # Then: every reported and stored representation is float 0.5.
    trial = study.trials[0]
    aggregate = trial_metric_summaries(study)[0].get("cv_aggregate")
    assert aggregate is not None
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert trial.state is optuna.trial.TrialState.COMPLETE
    assert trial.value == 0.5
    assert trial.intermediate_values == {0: 0.5}
    assert isinstance(aggregate, dict)
    assert aggregate["val_loss_mean"] == 0.5
    assert isinstance(aggregate["val_loss_mean"], float)


@pytest.mark.parametrize(
    "value",
    [Fraction(10**400, 1), 10**400],
    ids=["fraction", "integer"],
)
def test_unrepresentable_real_value_prunes_with_json_safe_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
    value: Fraction | int,
) -> None:
    # Given: the declared metric is mathematically finite but not float-representable.
    _install_replay(monkeypatch, {"metrics": {"mae": value}})
    study = optuna.create_study(direction="minimize")

    # When: a real study evaluates that model outcome.
    study.optimize(_objective("mae"), n_trials=1)

    # Then: normal model unavailability prunes without a numeric report.
    trial = study.trials[0]
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert trial.state is optuna.trial.TrialState.PRUNED
    assert trial.value is None
    assert trial.intermediate_values == {}
    assert trial.user_attrs["aggregate_stage"] == "pruned"
    assert "Primary metric 'mae' is unavailable" in trial.user_attrs[
        "objective_unavailable_reason"
    ]


def test_huge_real_callback_prunes_before_pruner_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a callback sees an unrepresentable declared Real with a proved plan.
    trial = _SpyTrial()
    _install_replay(monkeypatch, {"metrics": {"mae": Fraction(10**400, 1)}})

    # When: the fold reaches objective normalization.
    with pytest.raises(optuna.TrialPruned):
        _ = _objective("mae")(trial)

    # Then: neither report nor should_prune runs and attrs remain strict JSON.
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert trial.calls == []
    assert trial.user_attrs["aggregate_stage"] == "pruned"
