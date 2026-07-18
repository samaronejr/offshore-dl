from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Final
from uuid import UUID, uuid4

import optuna
import pytest
from omegaconf import DictConfig, OmegaConf

import offshore_dl.training.optuna_utils as optuna_utils


if TYPE_CHECKING:

    class _TypedOptunaUtils:
        @staticmethod
        def run_hpo(
            *,
            model_class: type,
            dataset: object,
            cv_strategy: object,
            cfg: DictConfig,
            model_kwargs: dict[str, object],
            n_trials: int,
            study_name: str,
            resume: bool,
        ) -> optuna_utils.HpoResult:
            del (
                model_class,
                dataset,
                cv_strategy,
                cfg,
                model_kwargs,
                n_trials,
                study_name,
                resume,
            )
            raise AssertionError("typing-only test facade")

    typed_optuna_utils = _TypedOptunaUtils()
else:
    typed_optuna_utils = optuna_utils


ACCOUNTING_FIELDS: Final = frozenset(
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


class _ExpectedTrialFailure(RuntimeError):
    pass


class _TinyModel:
    pass


class _SpyTrial:
    def __init__(self) -> None:
        self.operations: list[str] = []
        self.user_attrs: dict[str, str] = {}

    def set_user_attr(self, key: str, value: str) -> None:
        self.operations.append(f"set:{key}:{value}")
        self.user_attrs[key] = value


def _constant_objective(_trial: optuna.Trial) -> float:
    return 0.5


def _constant_objective_factory(
    **_kwargs: object,
) -> Callable[[optuna.Trial], float]:
    return _constant_objective


def _prior_objective(_trial: optuna.Trial) -> float:
    return 1.0


def _state_sum(
    fields: optuna_utils.HpoTrialStateFields,
    *,
    current_invocation: bool = False,
) -> int:
    if current_invocation:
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


def test_generic_hpo_baseline_preserves_trial_summary_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: unchanged generic HPO production with a bounded in-memory study.
    cfg = OmegaConf.create(
        {
            "optuna": {
                "storage": None,
                "pruner": "nop",
                "convergence_patience": 20,
                "convergence_threshold": 0.005,
            }
        }
    )
    monkeypatch.setattr(
        optuna_utils,
        "OptunaObjective",
        _constant_objective_factory,
    )

    # When: two trials complete through the existing run_hpo path.
    result = typed_optuna_utils.run_hpo(
        model_class=_TinyModel,
        dataset=object(),
        cv_strategy=object(),
        cfg=cfg,
        model_kwargs={},
        n_trials=2,
        study_name="baseline-generic-accounting",
        resume=False,
    )

    # Then: every completed study trial still has one serialized trial summary.
    assert len(result["trials"]) == 2
    assert [trial["number"] for trial in result["trials"]] == [0, 1]


def test_invocation_stamps_uuid_before_objective_operation() -> None:
    # Given: an empty study and an objective that records its first operation.
    invocation = optuna_utils.start_optuna_invocation(optuna.create_study())
    trial = _SpyTrial()

    def objective(spy_trial: _SpyTrial) -> float:
        spy_trial.operations.append("objective")
        return 0.75

    wrapped = optuna_utils.attribute_objective_to_invocation(objective, invocation)

    # When: the attributed objective is invoked.
    value = wrapped(trial)

    # Then: the UUID stamp precedes every underlying objective operation.
    assert value == 0.75
    assert UUID(invocation.invocation_id).version == 4
    assert trial.operations == [
        f"set:invocation_id:{invocation.invocation_id}",
        "objective",
    ]


def test_resumed_generic_hpo_counts_only_current_invocation_as_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one COMPLETE trial stored before a resumed generic HPO call.
    storage = f"sqlite:///{tmp_path / 'resumed.db'}"
    cfg = OmegaConf.create(
        {
            "optuna": {
                "storage": storage,
                "pruner": "nop",
                "convergence_patience": 20,
                "convergence_threshold": 0.005,
            }
        }
    )
    prior = optuna.create_study(
        storage=storage,
        study_name="resumed-generic",
        direction="minimize",
        load_if_exists=True,
    )
    prior.optimize(_prior_objective, n_trials=1)
    monkeypatch.setattr(
        optuna_utils,
        "OptunaObjective",
        _constant_objective_factory,
    )

    # When: two more trials run through the real generic optimize path.
    result = typed_optuna_utils.run_hpo(
        model_class=_TinyModel,
        dataset=object(),
        cv_strategy=object(),
        cfg=cfg,
        model_kwargs={},
        n_trials=2,
        study_name="resumed-generic",
        resume=True,
    )

    # Then: total, prior, and this-invocation counts remain distinct.
    assert ACCOUNTING_FIELDS <= set(result)
    assert result["n_trials"] == result["n_trials_total"] == 3
    assert result["n_trials_complete"] == 3
    assert result["n_trials_existing_before_run"] == 1
    assert result["n_trials_started_this_run"] == 2
    assert result["n_trials_foreign_started_during_run"] == 0
    assert result["n_trials_complete_this_run"] == 2
    assert _state_sum(result) == result["n_trials_total"]
    assert _state_sum(result, current_invocation=True) == result[
        "n_trials_started_this_run"
    ]
    current = {
        trial.number: trial
        for trial in prior.get_trials(deepcopy=False)
        if trial.number not in {0}
    }
    assert {trial.user_attrs["invocation_id"] for trial in current.values()} == {
        result["invocation_id"]
    }
    assert UUID(result["invocation_id"]).version == 4


def test_trial_state_accounting_partitions_all_states_and_foreign_trials(
    tmp_path: Path,
) -> None:
    # Given: a resumed SQLite study and one invocation producing every trial state.
    study = optuna.create_study(
        storage=f"sqlite:///{tmp_path / 'states.db'}",
        study_name="all-states",
        direction="minimize",
    )
    study.optimize(lambda _trial: 1.0, n_trials=1)
    invocation = optuna_utils.start_optuna_invocation(study)

    def objective(trial: optuna.Trial) -> float:
        if trial.number == 1:
            return 0.5
        if trial.number == 2:
            raise optuna.TrialPruned
        raise _ExpectedTrialFailure

    study.optimize(
        optuna_utils.attribute_objective_to_invocation(objective, invocation),
        n_trials=3,
        catch=(_ExpectedTrialFailure,),
    )
    current_running = study.ask()
    current_running.set_user_attr("invocation_id", invocation.invocation_id)
    foreign_running = study.ask()
    foreign_running.set_user_attr("invocation_id", str(uuid4()))
    study.enqueue_trial({}, user_attrs={"invocation_id": invocation.invocation_id})
    study.enqueue_trial({})

    # When: storage is reread and partitioned by exact number plus UUID.
    accounting = optuna_utils.trial_state_accounting(study, invocation)
    fields = accounting.serialized_fields()

    # Then: all five states and all three disjoint partitions are exact.
    assert accounting.trial_numbers_existing_before_run == frozenset({0})
    assert accounting.trial_numbers_started_this_run == frozenset({1, 2, 3, 4, 6})
    assert accounting.trial_numbers_foreign_started_during_run == frozenset({5, 7})
    assert fields["n_trials"] == fields["n_trials_total"] == 8
    assert (
        fields["n_trials_complete"],
        fields["n_trials_pruned"],
        fields["n_trials_failed"],
        fields["n_trials_running"],
        fields["n_trials_waiting"],
    ) == (2, 1, 1, 2, 2)
    assert (
        fields["n_trials_complete_this_run"],
        fields["n_trials_pruned_this_run"],
        fields["n_trials_failed_this_run"],
        fields["n_trials_running_this_run"],
        fields["n_trials_waiting_this_run"],
    ) == (1, 1, 1, 1, 1)
    assert _state_sum(fields) == fields["n_trials_total"]
    assert _state_sum(fields, current_invocation=True) == fields[
        "n_trials_started_this_run"
    ]
    assert fields["n_trials_existing_before_run"] == 1
    assert fields["n_trials_started_this_run"] == 5
    assert fields["n_trials_foreign_started_during_run"] == 2
    assert (
        accounting.trial_numbers_existing_before_run
        | accounting.trial_numbers_started_this_run
        | accounting.trial_numbers_foreign_started_during_run
    ) == frozenset(range(8))
