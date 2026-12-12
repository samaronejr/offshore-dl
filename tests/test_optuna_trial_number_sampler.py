"""Regression coverage for one-trial process restarts and concurrent sampling."""
from __future__ import annotations

import json
import multiprocessing
import sys
from multiprocessing.synchronize import Barrier
from pathlib import Path

import optuna
import pytest
from omegaconf import OmegaConf
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.trial import TrialState

from offshore_dl.training.optuna_sampler import TrialNumberTPESampler
from offshore_dl.training.optuna_utils import create_study


def _study(storage: str) -> optuna.Study:
    cfg = OmegaConf.create({"optuna": {"storage": storage, "pruner": "nop"}})
    return create_study(cfg, "sampler-regression", sampler=TrialNumberTPESampler(seed=42))


def _objective(trial: optuna.Trial) -> float:
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.0, 0.5)
    width = trial.suggest_categorical("width", [32, 64, 128])
    depth = trial.suggest_int("depth", 1, 6)
    return lr + dropout + width / 128 + depth / 6


def _history(study: optuna.Study, count: int) -> None:
    for index in range(count):
        study.add_trial(optuna.trial.create_trial(
            value=float(index),
            params={"lr": 1e-5 * (index + 1), "dropout": index / 30,
                    "width": [32, 64, 128][index % 3], "depth": index % 6 + 1},
            distributions={"lr": FloatDistribution(1e-5, 1e-2, log=True),
                           "dropout": FloatDistribution(0.0, 0.5),
                           "width": CategoricalDistribution([32, 64, 128]),
                           "depth": IntDistribution(1, 6)},
        ))


def test_separate_one_trial_invocations_are_distinct(tmp_path: Path) -> None:
    storage = f"sqlite:///{tmp_path / 'resumed.db'}"
    count = 7  # Entirely inside TPE's default ten-trial random startup phase.
    for _ in range(count):
        # The launcher constructs a new sampler for every one-trial invocation.
        study = _study(storage)
        study.optimize(_objective, n_trials=1)
    trials = optuna.load_study(storage=storage, study_name="sampler-regression").trials
    assert len(trials) == count
    assert len({json.dumps(trial.params, sort_keys=True) for trial in trials}) == count


def _concurrent_worker(storage: str, start: Barrier, sampled: Barrier, interpreter: str) -> None:
    from offshore_dl.training import optuna_utils

    assert sys.executable == interpreter
    assert Path(optuna_utils.__file__).resolve() == Path(__file__).resolve().parents[1] / "src/offshore_dl/training/optuna_utils.py"
    print(json.dumps({"child_interpreter": sys.executable, "child_source": optuna_utils.__file__}), flush=True)
    _ = start.wait(timeout=60)
    study = _study(storage)

    def objective(trial: optuna.Trial) -> float:
        value = _objective(trial)
        # None may complete until all three have proposed a configuration.
        _ = sampled.wait(timeout=60)
        return value

    study.optimize(objective, n_trials=1)


@pytest.mark.parametrize("history_count", [0, 12])
def test_three_simultaneous_processes_are_distinct(
    tmp_path: Path, history_count: int,
) -> None:
    storage = f"sqlite:///{tmp_path / 'concurrent.db'}"
    # Initialize the schema once, just as a coordinator must before launching workers.
    study = _study(storage)
    _history(study, history_count)
    context = multiprocessing.get_context("spawn")
    start = context.Barrier(4)
    sampled = context.Barrier(3)
    workers = [context.Process(target=_concurrent_worker, args=(storage, start, sampled, sys.executable))
               for _ in range(3)]
    try:
        for worker in workers:
            worker.start()
        _ = start.wait(timeout=60)
        for worker in workers:
            worker.join(timeout=90)
        assert [worker.exitcode for worker in workers] == [0, 0, 0]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=10)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=10)
    trials = study.get_trials()[history_count:]
    assert len(trials) == 3
    assert {trial.number for trial in trials} == set(range(history_count, history_count + 3))
    assert all(trial.state == TrialState.COMPLETE for trial in trials)
    assert len({json.dumps(trial.params, sort_keys=True) for trial in trials}) == 3
    assert {trial.user_attrs["sampler_provenance"]["seed"] for trial in trials} == {
        42 + number for number in range(history_count, history_count + 3)
    }


def test_chunk_boundaries_do_not_change_sequential_proposals(tmp_path: Path) -> None:
    uninterrupted = _study(f"sqlite:///{tmp_path / 'uninterrupted.db'}")
    uninterrupted.optimize(_objective, n_trials=14)
    storage = f"sqlite:///{tmp_path / 'chunked.db'}"
    for _ in range(14):
        resumed = _study(storage)
        resumed.optimize(_objective, n_trials=1)
    reloaded = optuna.load_study(storage=storage, study_name="sampler-regression")
    assert [trial.params for trial in uninterrupted.trials] == [
        trial.params for trial in reloaded.trials
    ]


def test_fresh_invocation_can_tell_an_existing_trial(tmp_path: Path) -> None:
    storage = f"sqlite:///{tmp_path / 'ask-tell.db'}"
    original = _study(storage)
    trial = original.ask()
    value = _objective(trial)
    provenance: dict[str, object] = original.trials[0].user_attrs["sampler_provenance"]
    resumed = _study(storage)
    _ = resumed.tell(trial.number, value)
    assert resumed.trials[0].state == TrialState.COMPLETE
    assert resumed.trials[0].params == trial.params
    assert resumed.trials[0].user_attrs["sampler_provenance"] == provenance


@pytest.mark.parametrize("history_count", [0, 7, 12])
def test_same_history_and_number_reproduce_proposal(
    tmp_path: Path, history_count: int,
) -> None:
    proposals: list[dict[str, object]] = []
    for name in ("first", "replay"):
        storage = f"sqlite:///{tmp_path / (name + '.db')}"
        study = _study(storage)
        _history(study, history_count)
        # A failed attempt also consumes a number, not only COMPLETE trials.
        study.add_trial(optuna.trial.create_trial(state=TrialState.FAIL))
        study = _study(storage)
        study.optimize(_objective, n_trials=1)
        assert study.trials[-1].number == history_count + 1
        proposals.append(study.trials[-1].params)
    assert proposals[0] == proposals[1]


@pytest.mark.parametrize("history_count", [0, 12])
def test_matches_default_tpe_with_trial_seed(tmp_path: Path, history_count: int) -> None:
    study = _study(f"sqlite:///{tmp_path / 'actual.db'}")
    reference = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=42 + history_count, constant_liar=True),
    )
    for candidate in (study, reference):
        _history(candidate, history_count)
        candidate.optimize(_objective, n_trials=1)
    assert study.trials[-1].params == reference.trials[-1].params


def test_interleaved_trials_keep_their_delegate(tmp_path: Path) -> None:
    study = _study(f"sqlite:///{tmp_path / 'interleaved.db'}")
    first = study.ask()
    first_lr = first.suggest_float("lr", 1e-5, 1e-2, log=True)
    second = study.ask()
    _ = _objective(second)
    _ = _objective(first)
    _ = study.tell(second, 1.0)
    _ = study.tell(first, 2.0)
    for trial in study.trials:
        reference = optuna.create_study(
            sampler=optuna.samplers.TPESampler(seed=42 + trial.number, constant_liar=True),
        )
        reference.optimize(_objective, n_trials=1)
        assert trial.params == reference.trials[0].params
    assert study.trials[0].params["lr"] == first_lr


def test_running_trials_influence_tpe_proposal(tmp_path: Path) -> None:
    proposals: list[dict[str, object]] = []
    for state in (TrialState.RUNNING, TrialState.FAIL):
        study = _study(f"sqlite:///{tmp_path / (state.name + '.db')}")
        _history(study, 12)
        running = study.trials[0]
        study.add_trial(optuna.trial.create_trial(
            state=state, params=running.params, distributions=running.distributions,
        ))
        study.optimize(_objective, n_trials=1)
        proposals.append(study.trials[-1].params)
    assert proposals[0] != proposals[1]


@pytest.mark.parametrize("state", [TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL])
def test_sampler_provenance_is_persisted_before_suggestions(tmp_path: Path, state: TrialState) -> None:
    storage = f"sqlite:///{tmp_path / 'provenance.db'}"
    study = _study(storage)
    trial = study.ask()
    recorded: dict[str, object] = study.trials[0].user_attrs["sampler_provenance"]
    assert not study.trials[0].params
    assert recorded == {
        **study.user_attrs["sampler_provenance"], "trial_number": 0, "seed": 42,
    }
    assert recorded["scheme"] == "tpe-trial-number-v1"
    assert recorded["base_seed"] == 42
    assert recorded["constant_liar"] is True
    assert recorded["optuna_version"] == optuna.__version__
    _ = _objective(trial)
    _ = study.tell(trial, 1.0 if state == TrialState.COMPLETE else None, state=state)
    reloaded = optuna.load_study(storage=storage, study_name="sampler-regression")
    assert reloaded.trials[0].user_attrs["sampler_provenance"] == recorded
    assert reloaded.user_attrs["sampler_provenance"] == study.user_attrs["sampler_provenance"]


@pytest.mark.parametrize(("forecasting", "governed"), [(False, False), (True, False), (False, True), (True, True)])
def test_run_hpo_selects_trial_number_sampling_only_for_ungoverned_forecasting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forecasting: bool, governed: bool,
) -> None:
    # Given: the actual run_hpo route with an arithmetic objective and recorded folds.
    from offshore_dl.training import optuna_utils
    from offshore_dl.training.forecasting_hpo_subset import ForecastingTrainPoolSubset
    from offshore_dl.training.stage1_claim_contract import STAGE1_CONTRACT_ATTR
    from offshore_dl.training.stage1_trial_accounting import Stage1OptimizationRequest
    from tests.test_forecasting_hpo_subset import _RecordingDataset
    from tests.test_stage1_trial_accounting import _objective_factory, _TinyModel

    storage = f"sqlite:///{tmp_path / 'route.db'}"
    cfg = OmegaConf.create({"optuna": {"storage": storage, "pruner": "nop",
                                      "convergence_patience": 2, "convergence_threshold": 2.0}})
    dataset = ForecastingTrainPoolSubset(_RecordingDataset(), [10, 20, 30]) if forecasting else ()
    request = Stage1OptimizationRequest(
        storage, OmegaConf.to_yaml(cfg, resolve=True, sort_keys=True), 30, False,
    ) if governed else None
    monkeypatch.setattr(optuna_utils, "OptunaObjective", _objective_factory)
    # When: normal workflow routing allocates a temporary study and its bounded trials.
    result = optuna_utils.run_hpo(
        _TinyModel, dataset, (), cfg, {}, n_trials=30 if governed else 2,
        study_name="routing", stage1_claim=request, resume=False, convergence_stop=False,
    )
    study = result["study"]
    # Then: forecasting provenance never replaces the governed/default sampler contract.
    if forecasting and not governed:
        assert isinstance(study.sampler, TrialNumberTPESampler)
        assert [trial.user_attrs["sampler_provenance"]["seed"] for trial in study.trials] == [42, 43]
    else:
        assert type(study.sampler) is optuna.samplers.TPESampler
        assert "sampler_provenance" not in study.user_attrs
        assert all("sampler_provenance" not in trial.user_attrs for trial in study.trials)
    assert result["n_trials_started_this_run"] == (30 if governed else 2)
    assert result["n_trials_foreign_started_during_run"] == 0
    if governed:
        assert study.user_attrs[STAGE1_CONTRACT_ATTR]["seed"] == 42


def test_default_and_restored_stage1_tpe_keep_their_subsequent_proposals() -> None:
    # Given: a default study with mature TPE history and an authenticated sampler snapshot.
    from offshore_dl.training.stage1_rng_state import pickle_sampler, unpickle_sampler

    cfg = OmegaConf.create({"optuna": {"storage": None, "pruner": "nop"}})
    original = create_study(cfg, "ordinary")
    original.optimize(_objective, n_trials=12)
    restored_sampler = unpickle_sampler(pickle_sampler(original.sampler))
    replay = create_study(cfg, "replay", sampler=restored_sampler)
    replay.add_trials(original.get_trials())
    # When: both the retained and restored TPE propose their next parameters.
    original.optimize(_objective, n_trials=1)
    replay.optimize(_objective, n_trials=1)
    # Then: the forecast-only sampler has not changed the governed RNG continuation.
    assert original.trials[-1].params == replay.trials[-1].params
    assert "sampler_provenance" not in replay.user_attrs


def test_forecasting_proposals_do_not_reset_global_training_rngs(tmp_path: Path) -> None:
    # Given: global training generators whose states are independent of sampler delegates.
    import random

    import numpy as np
    import torch

    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(legacy=True), torch.get_rng_state()
    assert isinstance(numpy_state, tuple)
    # When: a trial-number sampler produces a proposal.
    study = _study(f"sqlite:///{tmp_path / 'global-state.db'}")
    study.optimize(_objective, n_trials=1)
    # Then: Python, NumPy and Torch streams retain their exact states.
    assert random.getstate() == python_state
    observed = np.random.get_state(legacy=True)
    assert isinstance(observed, tuple)
    assert observed[0] == numpy_state[0]
    np.testing.assert_array_equal(observed[1], numpy_state[1])
    assert observed[2:] == numpy_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)
