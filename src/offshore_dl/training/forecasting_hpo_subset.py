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

    def __len__(self) -> int:
        return len(self.indices)

    @override
    def __getitem__(self, index: int | list[int] | slice) -> _SampleT_co:
        if isinstance(index, list):
            return self.dataset[[self.indices[i] for i in index]]
        return self.dataset[self.indices[index]]

    def begin_hpo_invocation(self, study: Study) -> None:
        """Restore study-wide evidence and reset this invocation's counters.

        HPO runs one writer per study. Persist each completed imputer fit, not
        just completed trials, so pruning or a later training error cannot
        discard evidence and a zero-trial finalize can recover the count.
        """
        cumulative: object = study.user_attrs.get("imputer_fit_calls_cumulative", 0)
        if type(cumulative) is not int or cumulative < 0:
            raise ValueError("invalid study imputer_fit_calls_cumulative")
        self.imputer_fit_calls = 0
        self.imputer_fit_calls_cumulative = cumulative
        self._fit_scope = hashlib.sha256()
        self._study = study

    @property
    def imputer_fit_scope_sha256(self) -> str:
        return self._fit_scope.hexdigest()

    def imputer_fit_metadata(self) -> dict[str, int | str]:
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
        if self._study is not None:
            self._study.set_user_attr(
                "imputer_fit_calls_cumulative", self.imputer_fit_calls_cumulative
            )
