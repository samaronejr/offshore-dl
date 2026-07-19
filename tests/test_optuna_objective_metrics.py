from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass

import optuna
import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.evaluation.aggregation import CvAggregate, FoldResult, JsonValue
from offshore_dl.training.optuna_objective import ObjectiveRunResult, OptunaObjective
from offshore_dl.training.optuna_trial_metrics import trial_metric_summaries
from offshore_dl.training.trial_metric_provenance import MetricProvenanceContractError


@dataclass(frozen=True, slots=True)
class _PlannedCv:
    fold_count: int

    def get_splits(self, _n_samples: int) -> list[None]:
        return [None] * self.fold_count


def _install_replay(
    monkeypatch: pytest.MonkeyPatch,
    folds: list[FoldResult],
) -> None:
    class ReplayRunner:
        def __init__(
            self,
            model_class: type,
            dataset: list[int],
            cv_strategy: _PlannedCv,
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
            observed: list[FoldResult] = []
            for fold_index, fold in enumerate(folds):
                observed.append(fold)
                if fold_callback is not None:
                    fold_callback(fold_index, observed.copy())
            return {"fold_results": observed, "n_folds": len(observed)}

    monkeypatch.setattr("offshore_dl.training.experiment.ExperimentRunner", ReplayRunner)


def _objective(primary_metric: str, planned: int) -> OptunaObjective:
    return OptunaObjective(
        model_class=type("NoTrainingModel", (), {}),
        dataset=list(range(8)),
        cv_strategy=_PlannedCv(planned),
        base_cfg=OmegaConf.create({}),
        model_kwargs={"task": "forecasting"},
        primary_metric=primary_metric,
    )


def _aggregate(study: optuna.Study) -> CvAggregate:
    value = trial_metric_summaries(study)[0].get("cv_aggregate")
    assert value is not None
    return value


def test_f1_objective_returns_and_reports_only_declared_mean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: F1 and validation loss deliberately have different fold means.
    folds: list[FoldResult] = [
        {"metrics": {"f1_macro": 0.4}, "history": {"final_val_loss": 0.01}},
        {"metrics": {"f1_macro": 0.8}, "history": {"final_val_loss": 0.03}},
    ]
    _install_replay(monkeypatch, folds)
    study = optuna.create_study(direction="maximize")

    # When: a real maximizing study completes the replayed folds.
    study.optimize(_objective("f1_macro", 2), n_trials=1)

    # Then: only F1 drives the objective and intermediate reports.
    trial = study.trials[0]
    assert trial.state is optuna.trial.TrialState.COMPLETE
    assert trial.value is not None and math.isclose(trial.value, 0.6)
    assert math.isclose(trial.intermediate_values[0], 0.4)
    assert math.isclose(trial.intermediate_values[1], 0.6)
    assert _aggregate(study)["f1_macro_mean"] == 0.6000000000000001
    assert _aggregate(study)["val_loss_mean"] == 0.02


def test_val_loss_objective_returns_and_reports_canonical_history_mean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: histories and an unrelated MAE have deliberately different means.
    folds: list[FoldResult] = [
        {"metrics": {"mae": 9.0}, "history": {"final_val_loss": 0.2}},
        {"metrics": {"mae": 7.0}, "history": {"final_val_loss": 0.4}},
    ]
    _install_replay(monkeypatch, folds)
    study = optuna.create_study(direction="minimize")

    # When: the study optimizes explicit validation loss.
    study.optimize(_objective("val_loss", 2), n_trials=1)

    # Then: only canonical history loss drives the objective.
    trial = study.trials[0]
    aggregate = _aggregate(study)
    assert trial.state is optuna.trial.TrialState.COMPLETE
    assert trial.value is not None and math.isclose(trial.value, 0.3)
    assert trial.intermediate_values == {0: 0.2, 1: 0.30000000000000004}
    assert aggregate["val_loss_mean"] == 0.30000000000000004
    assert aggregate["val_loss_valid_count"] == 2
    assert aggregate["val_loss_coverage"] == 1.0


def test_extreme_equal_folds_complete_at_finite_canonical_mean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folds: list[FoldResult] = [
        {"metrics": {"mae": 1e308}},
        {"metrics": {"mae": 1e308}},
    ]
    _install_replay(monkeypatch, folds)
    study = optuna.create_study(direction="minimize")

    study.optimize(_objective("mae", 2), n_trials=1)

    trial = study.trials[0]
    aggregate = _aggregate(study)
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert trial.state is optuna.trial.TrialState.COMPLETE
    assert trial.value == 1e308
    assert trial.intermediate_values == {0: 1e308, 1: 1e308}
    assert aggregate["mae_mean"] == 1e308
    assert aggregate["mae_std"] == 0.0
    assert aggregate["mae_valid_count"] == 2
    assert aggregate["mae_invalid_count"] == 0
    assert aggregate["mae_missing_count"] == 0
    assert aggregate["mae_coverage"] == 1.0


def test_missing_mae_objective_prunes_without_val_loss_substitution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: only RMSE and finite validation loss exist.
    _install_replay(
        monkeypatch,
        [{"metrics": {"rmse": 2.0}, "history": {"final_val_loss": 0.1}}],
    )
    study = optuna.create_study(direction="minimize")

    # When: the model never measures declared MAE.
    study.optimize(_objective("mae", 1), n_trials=1)

    # Then: model-value unavailability prunes without a report.
    trial = study.trials[0]
    assert trial.state is optuna.trial.TrialState.PRUNED
    assert trial.value is None
    assert trial.intermediate_values == {}
    assert trial.user_attrs["aggregate_stage"] == "pruned"


def test_val_loss_objective_prunes_when_history_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the completed fold has no validation history.
    _install_replay(monkeypatch, [{"metrics": {"mae": 1.0}, "history": {}}])
    study = optuna.create_study(direction="minimize")

    # When: validation loss is the declared objective.
    study.optimize(_objective("val_loss", 1), n_trials=1)

    # Then: neither zero nor MAE is substituted.
    trial = study.trials[0]
    assert trial.state is optuna.trial.TrialState.PRUNED
    assert trial.value is None
    assert trial.intermediate_values == {}


def test_partial_fold_coverage_prunes_complete_objective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one valid observed MAE fold out of two planned folds.
    _install_replay(monkeypatch, [{"metrics": {"mae": 0.5}}])
    study = optuna.create_study(direction="minimize")

    # When: the runner returns before planned coverage is complete.
    study.optimize(_objective("mae", 2), n_trials=1)

    # Then: the partial report survives but no complete value is awarded.
    trial = study.trials[0]
    assert trial.state is optuna.trial.TrialState.PRUNED
    assert trial.value == 0.5
    assert trial.intermediate_values == {0: 0.5}


def test_zero_fold_coverage_prunes_objective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: two folds are planned and none are observed.
    _install_replay(monkeypatch, [])
    study = optuna.create_study(direction="minimize")

    # When: the empty model outcome reaches completion.
    study.optimize(_objective("mae", 2), n_trials=1)

    # Then: zero coverage is unavailable, not numeric zero.
    trial = study.trials[0]
    assert trial.state is optuna.trial.TrialState.PRUNED
    assert trial.value is None
    assert trial.intermediate_values == {}


def test_fold_missing_primary_prunes_before_next_intermediate_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: fold one measures MAE and fold two omits it.
    _install_replay(
        monkeypatch,
        [{"metrics": {"mae": 0.4}}, {"metrics": {"rmse": 0.8}}],
    )
    study = optuna.create_study(direction="minimize")

    # When: the missing second-fold primary reaches the callback.
    study.optimize(_objective("mae", 2), n_trials=1)

    # Then: only the first fully valid intermediate was reported.
    trial = study.trials[0]
    assert trial.state is optuna.trial.TrialState.PRUNED
    assert trial.value == 0.4
    assert trial.intermediate_values == {0: 0.4}


def test_mase_objective_provenance_mismatch_is_fail_not_pruned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: MASE is declared without required definition provenance.
    _install_replay(monkeypatch, [{"metrics": {"mase": 1.0}}])
    study = optuna.create_study(direction="minimize")

    # When: the structural mismatch crosses the trial boundary.
    with pytest.raises(MetricProvenanceContractError) as raised:
        study.optimize(_objective("mase", 1), n_trials=1)

    # Then: Optuna records FAIL and the ordinary error remains visible.
    trial = study.trials[0]
    assert not isinstance(raised.value, optuna.TrialPruned)
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.value is None
    assert trial.intermediate_values == {}
