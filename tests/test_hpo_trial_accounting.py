"""Invocation budgets retain the producer's existing five-state accounting."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import optuna
import pytest
from omegaconf import OmegaConf

from offshore_dl.training import experiment, optuna_utils
from offshore_dl.training.optuna_invocation import copy_trial_state_fields
from scripts import run_optuna_hpo
from tests.test_forecasting_hpo_flags import _install_spies
from tests.test_optuna_state_accounting import _store_complete_trial


def _cfg(patience: int = 20):
    return OmegaConf.create({"optuna": {
        "storage": None, "pruner": "median", "convergence_patience": patience,
        "convergence_threshold": 0.005, "n_trials_min": 3,
    }})


def _run(monkeypatch, objective, *, study=None, **kwargs):
    if study is not None:
        monkeypatch.setattr(optuna_utils, "create_study", lambda *a, **k: study)
    monkeypatch.setattr(optuna_utils, "OptunaObjective", lambda **kw: objective)
    return optuna_utils.run_hpo(
        model_class=object, dataset=[], cv_strategy=object(), cfg=_cfg(2),
        model_kwargs={}, **kwargs,
    )


@pytest.mark.parametrize("disabled", [False, True])
def test_optimize_callbacks_and_narrow_catch(monkeypatch, disabled):
    optimize = optuna.Study.optimize
    calls = []

    def spy(self, objective, **kwargs):
        calls.append(kwargs)
        return optimize(self, objective, **kwargs)

    monkeypatch.setattr(optuna.Study, "optimize", spy)
    kwargs = {"convergence_stop": False} if disabled else {}
    result = _run(monkeypatch, lambda t: _store_complete_trial(t, 1.0),
                  n_trials=4, **kwargs)
    assert len(calls[0]["callbacks"]) == (0 if disabled else 1)
    assert isinstance(calls[0]["catch"], tuple)
    assert RuntimeError in calls[0]["catch"]
    assert Exception not in calls[0]["catch"]
    assert isinstance(result["study"].pruner, optuna.pruners.MedianPruner)
    assert result["n_trials_requested"] == 4
    assert result["n_trials_total"] == (4 if disabled else 2)
    assert result["converged_early"] is (not disabled)


def test_payload_copies_existing_accounting_without_recounting(monkeypatch):
    study = optuna.create_study()
    study.optimize(lambda t: _store_complete_trial(t, 5.0), n_trials=1)
    study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.PRUNED))
    study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.FAIL))
    study.ask()  # Existing stale RUNNING remains an attempted trial.
    original = optuna_utils.trial_state_accounting
    copied = []

    def accounting_spy(study, invocation):
        accounting = original(study, invocation)
        copied.append(copy_trial_state_fields(accounting.serialized_fields()))
        return accounting

    monkeypatch.setattr(optuna_utils, "trial_state_accounting", accounting_spy)

    def objective(trial):
        study.enqueue_trial({})  # A foreign WAITING trial, not another local attempt.
        return _store_complete_trial(trial, 1.0)

    result = _run(monkeypatch, objective, study=study, n_trials=1, convergence_stop=False)
    assert copy_trial_state_fields(result) == copied[0]
    assert {key: result[key] for key in copied[0]} == copied[0]
    assert (result["n_trials_total"], result["n_trials_complete"], result["n_trials_pruned"],
            result["n_trials_failed"], result["n_trials_running"], result["n_trials_waiting"]) == (6, 2, 1, 1, 1, 1)
    assert result["n_trials_requested"] == 1
    assert result["converged_early"] is False


@pytest.mark.parametrize("requested", [0, 2])
def test_resume_request_is_not_cumulative_total(monkeypatch, requested):
    study = optuna.create_study()
    study.optimize(lambda t: _store_complete_trial(t, 1.0), n_trials=3)
    result = _run(monkeypatch, lambda t: _store_complete_trial(t, 1.0),
                  study=study, n_trials=requested, convergence_stop=False)
    assert result["n_trials_requested"] == requested
    assert result["n_trials_total"] == 3 + requested
    assert result["converged_early"] is False


@pytest.mark.parametrize("prune", [False, True])
def test_pruning_or_failure_does_not_masquerade_as_convergence(monkeypatch, prune):
    def objective(trial):
        if trial.number == 0:
            return _store_complete_trial(trial, 1.0)
        if prune:
            raise optuna.TrialPruned()
        raise RuntimeError("synthetic bad draw")

    result = _run(monkeypatch, objective, n_trials=3)
    assert result["n_trials_total"] == result["n_trials_requested"] == 3
    assert result["n_trials_complete"] == 1
    assert result["n_trials_pruned" if prune else "n_trials_failed"] == 2
    assert result["converged_early"] is False


def test_runtime_error_records_failed_trial_and_continues(monkeypatch):
    def objective(trial):
        if trial.number == 0:
            raise RuntimeError("synthetic bad draw")
        return _store_complete_trial(trial, 1.0)

    result = _run(monkeypatch, objective, n_trials=2)
    assert result["n_trials_failed"] == 1
    assert result["n_trials_complete"] == 1
    assert result["n_trials_total"] == 2
    assert result["converged_early"] is False


def test_unexpected_bug_is_not_caught(monkeypatch):
    def objective(trial):
        raise ValueError("unexpected bug")

    with pytest.raises(ValueError, match="unexpected bug"):
        _run(monkeypatch, objective, n_trials=2)


def test_default_request_uses_config(monkeypatch):
    result = _run(monkeypatch, lambda t: _store_complete_trial(t, float(t.number)),
                  convergence_stop=False)
    assert result["n_trials_requested"] == 3


def test_timing_measures_each_fold_without_sleep(monkeypatch):
    class CV:
        def get_splits(self, n_samples):
            return [0, 1]

    class Runner:
        def __init__(self, **kwargs):
            pass

        def run(self, experiment_name=None, use_mlflow=True, fold_callback=None):
            assert callable(fold_callback)
            folds = []
            for index in range(2):
                folds.append({"metrics": {"mae": 1.0}})
                fold_callback(index, folds)
            return {"fold_results": folds}

    from offshore_dl.training import optuna_objective
    ticks = iter([10.0, 12.0, 13.0, 16.0, 17.0])
    monkeypatch.setattr(optuna_objective, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(experiment, "ExperimentRunner", Runner)
    result = optuna_utils.run_hpo(
        model_class=object, dataset=[0], cv_strategy=CV(), cfg=_cfg(),
        model_kwargs={}, n_trials=1, primary_metric="mae",
    )
    timing = result["timing"]
    assert timing["trial_fit_s"] == [2.0, 3.0]
    assert set(timing) == {"setup_s", "dataset_build_s", "trial_fit_s", "final_eval_s", "total_s"}
    assert timing["total_s"] >= timing["setup_s"] >= 0.0
    assert timing["dataset_build_s"] == timing["final_eval_s"] == 0.0


@pytest.mark.parametrize("dataset_name", ["ganymede", "volve", "spe_berg"])
@pytest.mark.parametrize("disabled", [False, True])
def test_cli_threads_flag_and_publishes_metadata(monkeypatch, tmp_path: Path, dataset_name, disabled):
    calls = _install_spies(monkeypatch, dataset_name)
    fake_hpo = optuna_utils.run_hpo
    source: list[optuna_utils.HpoTrialStateFields] = []

    def hpo(**kwargs):
        result = fake_hpo(**kwargs)
        result.update(n_trials_requested=kwargs["n_trials"], converged_early=False,
                      timing={"setup_s": 0.0, "trial_fit_s": [2.0, 3.0],
                              "dataset_build_s": 0.0, "final_eval_s": 0.0, "total_s": 5.0})
        source.append(copy_trial_state_fields(result))
        return result

    monkeypatch.setattr(optuna_utils, "run_hpo", hpo)
    monkeypatch.setattr(sys, "argv", [
        "run_optuna_hpo.py", "--dataset", dataset_name, "--models", "lstm",
        "--horizon", "h7", "--n-trials", "2", "--device", "cpu", "--no-final-eval",
        "--no-summary", "--output-dir", str(tmp_path),
        *(["--no-convergence-stop"] if disabled else []),
    ])
    run_optuna_hpo.main()
    assert calls["hpo"][0]["convergence_stop"] is (not disabled)
    payload = json.loads((tmp_path / dataset_name / "lstm_h7.json").read_text())
    assert copy_trial_state_fields(payload["hpo"]) == source[0]
    assert payload["hpo"]["n_trials_requested"] == 2
    assert payload["hpo"]["converged_early"] is False
    assert payload["timing"]["trial_fit_s"] == [2.0, 3.0]
    assert payload["timing"]["final_eval_s"] == 0.0
    assert payload["timing"]["dataset_build_s"] >= 0.0
    assert payload["claim_grade"] is False
