"""Train-pool indexing and fold-local imputer evidence for forecasting HPO."""

from __future__ import annotations

import hashlib
import json
import operator
from collections.abc import Iterable, Sequence
from typing import (
    TYPE_CHECKING,
    Protocol,
    SupportsIndex,
    TypeVar,
    final,
    runtime_checkable,
)

from torch.utils.data import Dataset
from typing_extensions import override

if TYPE_CHECKING:
    from optuna import Study


_SampleT_co = TypeVar("_SampleT_co", covariant=True)


@runtime_checkable
class _FitTrial(Protocol):
    def set_user_attr(self, key: str, value: object) -> None: ...


def cumulative_imputer_fits(study: Study) -> int:
    """Trial-owned evidence is authoritative; the study counter is a mirror."""
    values: list[object] = [study.user_attrs.get("imputer_fit_legacy_baseline", 0)]
    values.extend(t.user_attrs.get("imputer_fit_calls", 0) for t in study.get_trials())
    counts: list[int] = []
    for value in values:
        if type(value) is not int or value < 0:
            raise ValueError("invalid persisted imputer fit count")
        counts.append(value)
    return sum(counts)


@runtime_checkable
class _InputImputer(Protocol):
    def fit_input_imputer_for_samples(self, sample_indices: list[int]) -> None: ...


@final
class ForecastingTrainPoolSubset(Dataset[_SampleT_co]):
    """A Subset-compatible view that maps imputer fits to source samples.

    Item access follows torch's Subset, including list and negative indexing.
    Fit indices must be nonnegative subset-relative indices. The original
    train-pool set is frozen so mutating ``indices`` cannot admit held-out rows.

    The invocation scope digest hashes one canonical JSON source-index set
    (sorted, deduplicated, compact separators), followed by a newline, per
    successful fit, in fit order. No fit or dataset-wide pre-fit occurs here
    until the experiment runner requests one for its training fold.
    """

    def __init__(self, dataset: Dataset[_SampleT_co], indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = indices
        self._train_pool = frozenset(indices)
        self.imputer_fit_calls = 0
        self.imputer_fit_calls_cumulative = 0
        self._fit_scope = hashlib.sha256()
        self._study: Study | None = None
        self._trial: _FitTrial | None = None
        self._trial_fits = 0
        self._trial_scope = hashlib.sha256()

    def __len__(self) -> int:
        return len(self.indices)

    @override
    def __getitem__(self, index: int | list[int] | slice) -> _SampleT_co:
        if isinstance(index, list):
            return self.dataset[[self.indices[i] for i in index]]
        return self.dataset[self.indices[index]]

    def begin_hpo_invocation(self, study: Study) -> None:
        """Restore trial-owned counts, including successful fits in failed trials.

        Legacy migration is done once, before concurrent batch workers start.
        Only the single-writer post-pass refreshes the batch study-level mirror.
        """
        cumulative: object = study.user_attrs.get("imputer_fit_calls_cumulative", 0)
        if type(cumulative) is not int or cumulative < 0:
            raise ValueError("invalid study imputer_fit_calls_cumulative")
        if "imputer_fit_legacy_baseline" not in study.user_attrs:
            study.set_user_attr("imputer_fit_legacy_baseline", cumulative)
        self.imputer_fit_calls = 0
        self.imputer_fit_calls_cumulative = cumulative_imputer_fits(study)
        self._fit_scope = hashlib.sha256()
        self._study = study
        self._trial = None

    def begin_hpo_trial(self, trial: object) -> None:
        if not isinstance(trial, _FitTrial):
            raise TypeError("HPO imputer trial must support user attributes")
        self._trial = trial
        self._trial_fits = 0
        self._trial_scope = hashlib.sha256()

    @property
    def imputer_fit_scope_sha256(self) -> str:
        return self._fit_scope.hexdigest()

    def imputer_fit_metadata(self) -> dict[str, int | str]:
        if self._study is not None:
            self.imputer_fit_calls_cumulative = cumulative_imputer_fits(self._study)
        return {
            "imputer_fit_calls": self.imputer_fit_calls,
            "imputer_fit_calls_cumulative": self.imputer_fit_calls_cumulative,
            "imputer_fit_scope_sha256": self.imputer_fit_scope_sha256,
        }

    def fit_input_imputer_for_samples(
        self, subset_indices: Iterable[SupportsIndex]
    ) -> None:
        source_indices: list[int] = []
        for index in subset_indices:
            relative_index = operator.index(index)
            if relative_index < 0 or relative_index >= len(self.indices):
                raise IndexError("imputer fit index outside the train-pool subset")
            source_indices.append(operator.index(self.indices[relative_index]))
        if not self._train_pool.issuperset(source_indices):
            raise ValueError("imputer fit source index outside the original train pool")

        if not isinstance(self.dataset, _InputImputer):
            raise TypeError("wrapped dataset must support input imputer fitting")
        scope = json.dumps(sorted(set(source_indices)), separators=(",", ":"))
        self.dataset.fit_input_imputer_for_samples(source_indices)
        self.imputer_fit_calls += 1
        self.imputer_fit_calls_cumulative += 1
        self._fit_scope.update((scope + "\n").encode("ascii"))
        if self._trial is not None:
            self._trial_fits += 1
            self._trial_scope.update((scope + "\n").encode("ascii"))
            self._trial.set_user_attr("imputer_fit_calls", self._trial_fits)
            self._trial.set_user_attr("imputer_fit_scope_sha256", self._trial_scope.hexdigest())
        if self._study is not None:
            if self._trial is None:
                raise RuntimeError("HPO imputer fit requires a trial owner")
            self.imputer_fit_calls_cumulative = cumulative_imputer_fits(self._study)
            if not self._study.user_attrs.get("batch_storage"):
                self._study.set_user_attr(
                    "imputer_fit_calls_cumulative", self.imputer_fit_calls_cumulative
                )
