"""Real CPU training at the opt-in completed-fold boundary."""
from __future__ import annotations

import inspect
from copy import deepcopy
from unittest.mock import Mock

import optuna
import pytest
import torch

import offshore_dl.training.optuna_objective as objective_module
from offshore_dl.evaluation.cv import StratifiedGroupKFoldSKLearn
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.stage1_rng_state import (
    capture_rng_state,
    reconstruct_running_trial,
    restore_rng_state,
)
from offshore_dl.utils.reproducibility import set_global_seed
from offshore_dl.utils.serialization import make_serializable_mapping
from tests.stage1_fixture.fixture import (
    SEARCH_SPACE,
    RunnerDataset,
    TinyClassificationDataset,
    TinyModel,
    make_cfg,
)


class BoundaryStop(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def deterministic_cpu():
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    state = capture_rng_state()
    torch.set_num_threads(1)
    set_global_seed(42, strict=True)
    yield
    restore_rng_state(state)
    torch.use_deterministic_algorithms(previous_determinism)
    torch.set_num_threads(previous_threads)


def make_runner():
    raw = TinyClassificationDataset()
    return ExperimentRunner(
        model_class=TinyModel, dataset=RunnerDataset(raw),
        cv_strategy=StratifiedGroupKFoldSKLearn(5, raw.labels, raw.groups, seed=42),
        cfg=make_cfg(), model_kwargs={"n_vars": 4, "n_classes": 3},
    )


def make_objective():
    runner = make_runner()
    return objective_module.OptunaObjective(
        model_class=TinyModel, dataset=runner.dataset, cv_strategy=runner.cv_strategy,
        base_cfg=runner.cfg, model_kwargs=runner.model_kwargs,
        primary_metric="f1_macro", search_space=SEARCH_SPACE,
    )


def scientific_folds(folds):
    return [{"fold_idx": fold["fold_idx"], "metrics": fold["metrics"],
             "history": fold["history"]} for fold in folds]


def test_plain_five_folds_and_callback_signature():
    result = make_runner().run(use_mlflow=False)
    assert result["n_folds"] == 5
    assert [fold["fold_idx"] for fold in result["fold_results"]] == list(range(5))
    assert all(fold["history"]["best_epoch"] is not None for fold in result["fold_results"])
    assert "fold_callback" in inspect.signature(ExperimentRunner.run).parameters


def test_resume_rng_metrics_callbacks_and_costs(monkeypatch):
    initial = capture_rng_state()
    plain = make_runner().run(use_mlflow=False)
    restore_rng_state(initial)
    checkpoint = {}
    events = []
    stop = BoundaryStop("saved fold one")

    def save(index, folds):
        events.append(("checkpoint", index))
        if index == 1:
            checkpoint.update(folds=deepcopy(folds), rng=capture_rng_state())
            raise stop

    with pytest.raises(BoundaryStop) as caught:
        make_runner().run(
            use_mlflow=False, fold_callback=lambda i, _: events.append(("callback", i)),
            fold_checkpoint=save,
        )
    assert caught.value is stop
    assert str(caught.value) == "saved fold one"
    assert events == [("callback", 0), ("checkpoint", 0), ("callback", 1), ("checkpoint", 1)]
    assert scientific_folds(checkpoint["folds"]) == scientific_folds(plain["fold_results"][:2])
    runner = make_runner()
    run_fold = Mock(wraps=runner._run_fold)
    monkeypatch.setattr(runner, "_run_fold", run_fold)
    callbacks = []
    checkpoints = []
    # The persisted prefix is a copy, never a mutable accumulator owned by run.
    completed = checkpoint["folds"]
    restore_rng_state(checkpoint["rng"])
    resumed = runner.run(
        use_mlflow=False, completed_fold_results=completed,
        fold_callback=lambda i, folds: callbacks.append((i, len(folds))),
        fold_checkpoint=lambda i, folds: checkpoints.append((i, len(folds))),
    )
    assert callbacks == [(2, 3), (3, 4), (4, 5)]
    assert checkpoints == callbacks
    assert run_fold.call_count == 3
    assert [call.args[0] for call in run_fold.call_args_list] == [2, 3, 4]
    assert len(completed) == 2
    assert scientific_folds(resumed["fold_results"]) == scientific_folds(plain["fold_results"])
    assert resumed["aggregate"] == plain["aggregate"]
    # Compare the actual five measured cost records, not wall clocks from two runs.
    costs = [fold["cost"] for fold in resumed["fold_results"]]
    expected = runner._aggregate_costs(costs)
    assert expected != runner._aggregate_costs(costs[2:])
    assert resumed["cost"] == expected


def test_pruning_callback_precedes_checkpoint_and_propagates():
    checkpoint = Mock()
    stop = optuna.TrialPruned("reject this fold")

    def prune(index, folds):
        raise stop

    with pytest.raises(optuna.TrialPruned) as caught:
        make_runner().run(use_mlflow=False, fold_callback=prune, fold_checkpoint=checkpoint)
    assert caught.value is stop
    assert str(caught.value) == "reject this fold"
    checkpoint.assert_not_called()


def test_restore_all_folds_aggregates_without_running_or_reporting(monkeypatch):
    plain = make_runner().run(use_mlflow=False)
    runner = make_runner()
    run_fold = Mock(side_effect=AssertionError("completed fold rerun"))
    monkeypatch.setattr(runner, "_run_fold", run_fold)
    callback, checkpoint = Mock(), Mock()
    resumed = runner.run(
        use_mlflow=False, completed_fold_results=tuple(plain["fold_results"]),
        fold_callback=callback, fold_checkpoint=checkpoint,
    )
    run_fold.assert_not_called()
    callback.assert_not_called()
    checkpoint.assert_not_called()
    assert resumed["aggregate"] == plain["aggregate"]
    assert resumed["cost"] == plain["cost"]


def test_too_many_completed_folds_rejected_before_training(monkeypatch):
    runner = make_runner()
    completed = runner.run(use_mlflow=False)["fold_results"]
    run_fold = Mock(side_effect=AssertionError("invalid resume trained"))
    monkeypatch.setattr(runner, "_run_fold", run_fold)
    with pytest.raises(ValueError):
        runner.run(use_mlflow=False, completed_fold_results=completed + completed[:1])
    run_fold.assert_not_called()


@pytest.mark.parametrize("count_field", ["n_folds", "n_splits"])
def test_declared_fold_count_must_match_generated_splits(monkeypatch, count_field):
    runner = make_runner()
    splits = runner.cv_strategy.get_splits(len(runner.dataset))
    cv = type("MismatchedCv", (), {count_field: 5, "get_splits": lambda self, n: splits[:4]})()
    runner.cv_strategy = cv
    run_fold = Mock(side_effect=AssertionError("invalid plan trained"))
    monkeypatch.setattr(runner, "_run_fold", run_fold)
    with pytest.raises(ValueError):
        runner.run(use_mlflow=False, completed_fold_results=[])
    run_fold.assert_not_called()


def test_reconstructed_running_objective_preserves_params_and_attrs(tmp_path, monkeypatch):
    study = optuna.create_study(
        storage=f"sqlite:///{tmp_path / 'study.db'}", study_name="resume",
        sampler=optuna.samplers.TPESampler(seed=42), direction="maximize",
        pruner=optuna.pruners.MedianPruner(),
    )
    trial = study.ask()
    objective = make_objective()
    value = objective(trial)
    # A real RUNNING row with a complete snapshot models restore at the last fold.
    assert study.trials[0].state is optuna.trial.TrialState.RUNNING
    captured = []
    # Replay identical suggestions and RNG to obtain the exact plain fold payload.
    set_global_seed(42, strict=True)
    initial_runner = make_runner()
    for key, val in trial.params.items():
        initial_runner.model_kwargs[key] = val
        if key == "lr":
            initial_runner.cfg.training.lr = val
            initial_runner.cfg.model.training.lr = val
    folds = initial_runner.run(use_mlflow=False)["fold_results"]
    reopened = optuna.load_study(study_name="resume", storage=f"sqlite:///{tmp_path / 'study.db'}")
    restored = reconstruct_running_trial(reopened, reopened.trials[0]._trial_id)
    params, attrs = deepcopy(restored.params), deepcopy(restored.user_attrs)
    reset = Mock(side_effect=AssertionError("restored attrs reset"))
    monkeypatch.setattr(objective_module, "reset_trial_metric_attrs", reset)
    monkeypatch.setattr(ExperimentRunner, "_run_fold", Mock(side_effect=AssertionError("fold rerun")))
    # The driver's durable cursor stores JSON fold payloads, including costs.
    saved_folds = [make_serializable_mapping(fold) for fold in folds]
    context = objective_module.TrialResumeContext(saved_folds, lambda i, f: captured.append(i))
    assert objective(restored, resume=context) == value
    assert restored.params == params
    assert restored.user_attrs == attrs
    assert captured == []
    reset.assert_not_called()


def test_resumed_objective_rejects_saved_plan_mismatch(monkeypatch):
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    trial.set_user_attr("planned_fold_count", 4)
    run_fold = Mock(side_effect=AssertionError("invalid plan trained"))
    monkeypatch.setattr(ExperimentRunner, "_run_fold", run_fold)
    with pytest.raises(ValueError):
        make_objective()(trial, resume=objective_module.TrialResumeContext([], None))
    run_fold.assert_not_called()
