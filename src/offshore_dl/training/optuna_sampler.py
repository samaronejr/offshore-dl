"""Restart-safe TPE sampling keyed by the storage-allocated trial number."""
from __future__ import annotations

from collections.abc import Sequence

import optuna
from optuna.distributions import BaseDistribution
from optuna.samplers import BaseSampler, TPESampler
from optuna.trial import FrozenTrial, TrialState
from typing_extensions import override


class TrialNumberTPESampler(BaseSampler):
    """Give each trial its own reproducible RNG, including across processes.

    One instance belongs to one study. Optuna allocates the trial number before
    calling ``before_trial``; all suggestions in that trial share one delegate.
    Default (univariate) TPE reconstructs its model from stored trial history.
    Only the seed and constant_liar differ from TPESampler's defaults.

    Seeds are distinct for any span of fewer than 2**32 trial numbers. This
    prevents seed-reset duplicates, not legitimate repeats in a finite search
    space. Reproduction requires the same visible history and suggestion order;
    concurrent completion order can change the history seen by TPE.
    """

    def __init__(self, seed: int = 42) -> None:
        self._seed: int = seed
        self._delegates: dict[int, TPESampler] = {}

    @property
    def provenance(self) -> dict[str, str | int | bool]:
        return {
            "scheme": "tpe-trial-number-v1",
            "base_seed": self._seed,
            "seed_derivation": "(base_seed + trial_number) % 2**32",
            "constant_liar": True,
            "optuna_version": optuna.__version__,
        }

    def _trial_seed(self, trial: FrozenTrial) -> int:
        return (self._seed + trial.number) % (2**32)

    def _delegate(self, trial: FrozenTrial) -> TPESampler:
        if trial.number not in self._delegates:
            self._delegates[trial.number] = TPESampler(
                seed=self._trial_seed(trial), constant_liar=True,
            )
        return self._delegates[trial.number]

    @override
    def before_trial(self, study: optuna.Study, trial: FrozenTrial) -> None:
        delegate = self._delegate(trial)
        # FrozenTrial has no persistent setter; constructing a Trial here would
        # recurse into before_trial. Use the same storage API as Optuna's samplers.
        study._storage.set_trial_user_attr(
            trial._trial_id, "sampler_provenance",
            {**self.provenance, "trial_number": trial.number, "seed": self._trial_seed(trial)},
        )
        delegate.before_trial(study, trial)

    @override
    def infer_relative_search_space(
        self, study: optuna.Study, trial: FrozenTrial,
    ) -> dict[str, BaseDistribution]:
        return self._delegate(trial).infer_relative_search_space(study, trial)

    @override
    def sample_relative(
        self, study: optuna.Study, trial: FrozenTrial,
        search_space: dict[str, BaseDistribution],
    ) -> dict[str, object]:
        return self._delegate(trial).sample_relative(study, trial, search_space)

    @override
    def sample_independent(
        self, study: optuna.Study, trial: FrozenTrial,
        param_name: str, param_distribution: BaseDistribution,
    ) -> object:
        value: object = self._delegate(trial).sample_independent(
            study, trial, param_name, param_distribution,
        )
        return value

    @override
    def after_trial(
        self, study: optuna.Study, trial: FrozenTrial,
        state: TrialState, values: Sequence[float] | None,
    ) -> None:
        # A fresh process may tell() a trial asked by a different process.
        delegate = self._delegate(trial)
        try:
            delegate.after_trial(study, trial, state, values)
        finally:
            del self._delegates[trial.number]

    # BaseSampler.reseed_rng is intentionally a no-op: even threaded optimize()
    # must use trial-number seeds rather than process entropy.
