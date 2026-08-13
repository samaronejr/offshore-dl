from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, NewType, Protocol, TypedDict
from uuid import uuid4

from optuna import Study
from optuna.trial import FrozenTrial, TrialState

INVOCATION_ID_ATTR: Final = "invocation_id"
InvocationId = NewType("InvocationId", str)


class HpoTrialStateFields(TypedDict):
    invocation_id: str
    n_trials: int
    n_trials_total: int
    n_trials_complete: int
    n_trials_pruned: int
    n_trials_failed: int
    n_trials_running: int
    n_trials_waiting: int
    n_trials_existing_before_run: int
    n_trials_started_this_run: int
    n_trials_foreign_started_during_run: int
    n_trials_complete_this_run: int
    n_trials_pruned_this_run: int
    n_trials_failed_this_run: int
    n_trials_running_this_run: int
    n_trials_waiting_this_run: int


class _TrialWithUserAttrs(Protocol):
    def set_user_attr(self, key: str, value: str) -> None: ...


@dataclass(frozen=True, slots=True)
class OptunaInvocation:
    invocation_id: InvocationId
    trial_numbers_before: frozenset[int]


@dataclass(frozen=True, slots=True)
class TrialStateCounts:
    total: int
    complete: int
    pruned: int
    failed: int
    running: int
    waiting: int

    def __post_init__(self) -> None:
        assert self.total == (
            self.complete + self.pruned + self.failed + self.running + self.waiting
        )


@dataclass(frozen=True, slots=True)
class TrialStateAccounting:
    invocation_id: InvocationId
    trial_numbers_existing_before_run: frozenset[int]
    trial_numbers_started_this_run: frozenset[int]
    trial_numbers_foreign_started_during_run: frozenset[int]
    global_states: TrialStateCounts
    current_invocation_states: TrialStateCounts

    def __post_init__(self) -> None:
        existing = self.trial_numbers_existing_before_run
        current = self.trial_numbers_started_this_run
        foreign = self.trial_numbers_foreign_started_during_run
        assert existing.isdisjoint(current)
        assert existing.isdisjoint(foreign)
        assert current.isdisjoint(foreign)
        assert len(existing | current | foreign) == self.global_states.total
        assert len(current) == self.current_invocation_states.total

    def serialized_fields(self) -> HpoTrialStateFields:
        return {
            "invocation_id": self.invocation_id,
            "n_trials": self.global_states.total,
            "n_trials_total": self.global_states.total,
            "n_trials_complete": self.global_states.complete,
            "n_trials_pruned": self.global_states.pruned,
            "n_trials_failed": self.global_states.failed,
            "n_trials_running": self.global_states.running,
            "n_trials_waiting": self.global_states.waiting,
            "n_trials_existing_before_run": len(self.trial_numbers_existing_before_run),
            "n_trials_started_this_run": len(self.trial_numbers_started_this_run),
            "n_trials_foreign_started_during_run": len(
                self.trial_numbers_foreign_started_during_run
            ),
            "n_trials_complete_this_run": self.current_invocation_states.complete,
            "n_trials_pruned_this_run": self.current_invocation_states.pruned,
            "n_trials_failed_this_run": self.current_invocation_states.failed,
            "n_trials_running_this_run": self.current_invocation_states.running,
            "n_trials_waiting_this_run": self.current_invocation_states.waiting,
        }


def copy_trial_state_fields(fields: HpoTrialStateFields) -> HpoTrialStateFields:
    return {
        "invocation_id": fields["invocation_id"],
        "n_trials": fields["n_trials"],
        "n_trials_total": fields["n_trials_total"],
        "n_trials_complete": fields["n_trials_complete"],
        "n_trials_pruned": fields["n_trials_pruned"],
        "n_trials_failed": fields["n_trials_failed"],
        "n_trials_running": fields["n_trials_running"],
        "n_trials_waiting": fields["n_trials_waiting"],
        "n_trials_existing_before_run": fields["n_trials_existing_before_run"],
        "n_trials_started_this_run": fields["n_trials_started_this_run"],
        "n_trials_foreign_started_during_run": fields[
            "n_trials_foreign_started_during_run"
        ],
        "n_trials_complete_this_run": fields["n_trials_complete_this_run"],
        "n_trials_pruned_this_run": fields["n_trials_pruned_this_run"],
        "n_trials_failed_this_run": fields["n_trials_failed_this_run"],
        "n_trials_running_this_run": fields["n_trials_running_this_run"],
        "n_trials_waiting_this_run": fields["n_trials_waiting_this_run"],
    }


def start_optuna_invocation(study: Study) -> OptunaInvocation:
    return OptunaInvocation(
        invocation_id=InvocationId(str(uuid4())),
        trial_numbers_before=frozenset(
            trial.number for trial in study.get_trials(deepcopy=False)
        ),
    )


def attribute_objective_to_invocation(
    objective: Callable[..., float],
    invocation: OptunaInvocation,
) -> Callable[[_TrialWithUserAttrs], float]:
    def attributed_objective(trial: _TrialWithUserAttrs) -> float:
        trial.set_user_attr(INVOCATION_ID_ATTR, invocation.invocation_id)
        return objective(trial)

    return attributed_objective


def _trial_state_counts(trials: Sequence[FrozenTrial]) -> TrialStateCounts:
    counts: dict[TrialState, int] = {
        TrialState.COMPLETE: 0,
        TrialState.PRUNED: 0,
        TrialState.FAIL: 0,
        TrialState.RUNNING: 0,
        TrialState.WAITING: 0,
    }
    for trial in trials:
        counts[trial.state] += 1
    return TrialStateCounts(
        total=len(trials),
        complete=counts[TrialState.COMPLETE],
        pruned=counts[TrialState.PRUNED],
        failed=counts[TrialState.FAIL],
        running=counts[TrialState.RUNNING],
        waiting=counts[TrialState.WAITING],
    )


def trial_state_accounting(
    study: Study,
    invocation: OptunaInvocation,
) -> TrialStateAccounting:
    trials = study.get_trials(deepcopy=False)
    observed_numbers = [trial.number for trial in trials]
    numbers_after = frozenset(observed_numbers)
    numbers_before = invocation.trial_numbers_before
    assert len(numbers_after) == len(observed_numbers)
    assert numbers_before <= numbers_after

    newly_observed = numbers_after - numbers_before
    numbers_current = frozenset(
        trial.number
        for trial in trials
        if trial.number in newly_observed
        and trial.user_attrs.get(INVOCATION_ID_ATTR) == invocation.invocation_id
    )
    numbers_foreign = newly_observed - numbers_current
    assert numbers_before | numbers_current | numbers_foreign == numbers_after

    return TrialStateAccounting(
        invocation_id=invocation.invocation_id,
        trial_numbers_existing_before_run=numbers_before,
        trial_numbers_started_this_run=numbers_current,
        trial_numbers_foreign_started_during_run=numbers_foreign,
        global_states=_trial_state_counts(trials),
        current_invocation_states=_trial_state_counts(
            [trial for trial in trials if trial.number in numbers_current]
        ),
    )
