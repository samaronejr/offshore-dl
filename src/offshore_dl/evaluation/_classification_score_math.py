"""Package-internal numerical statistics for classification scores."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from importlib import import_module
from typing import Final, Protocol, final, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from offshore_dl.evaluation.classification_scores import (
    AucPrInputError,
    canonical_auc_pr_labels,
    validated_score_matrix,
)
from offshore_dl.evaluation.event_detection import canonical_class_label_array


@runtime_checkable
class _SklearnMetrics(Protocol):
    def average_precision_score(
        self,
        y_true: NDArray[np.bool_],
        y_score: NDArray[np.float64],
    ) -> float: ...


def _load_sklearn_metrics() -> _SklearnMetrics:
    module = import_module("sklearn.metrics")
    if not isinstance(module, _SklearnMetrics):
        raise ImportError("sklearn.metrics.average_precision_score is unavailable")
    return module


_SKLEARN_METRICS: Final[_SklearnMetrics] = _load_sklearn_metrics()


@final
@dataclass(frozen=True, slots=True)
class MacroAveragePrecisionStatistics:
    value: float | None
    expected_count: int
    valid_count: int
    coverage: float
    reason: str | None


def macro_average_precision_statistics(
    targets: NDArray[np.generic],
    class_labels: tuple[int, ...],
    scores: NDArray[np.generic],
    score_column_labels: tuple[int, ...],
) -> MacroAveragePrecisionStatistics:
    declared_labels = canonical_auc_pr_labels(class_labels, "class_labels")
    columns_labels = canonical_auc_pr_labels(
        score_column_labels,
        "score_column_labels",
    )
    target_values = canonical_class_label_array(targets, "targets")
    float_values = validated_score_matrix(scores)
    if len(float_values.T) != len(columns_labels):
        raise AucPrInputError("prediction_scores", "score column count mismatch")
    if len(float_values) != len(target_values):
        raise AucPrInputError("prediction_scores", "target count mismatch")
    if set(columns_labels).difference(declared_labels):
        raise AucPrInputError(
            "score_column_labels",
            "values outside declared class labels",
        )
    expected_count = len(declared_labels)
    if target_values.size == 0:
        return MacroAveragePrecisionStatistics(
            None,
            expected_count,
            0,
            0.0,
            "no_observations",
        )
    columns = {label: column for column, label in enumerate(columns_labels)}
    target_items = tuple(array("q", target_values.tobytes()))
    eligible = tuple(
        label
        for label in declared_labels
        if 0 < sum(target == label for target in target_items) < target_values.size
    )
    valid_count = sum(label in columns for label in eligible)
    if not eligible or valid_count != len(eligible):
        return MacroAveragePrecisionStatistics(
            None,
            expected_count,
            valid_count,
            float(valid_count / expected_count),
            (
                "no_eligible_classes"
                if not eligible
                else "eligible_score_columns_missing"
            ),
        )
    return MacroAveragePrecisionStatistics(
        float(
            sum(
                _SKLEARN_METRICS.average_precision_score(
                    np.fromiter(
                        (target == label for target in target_items),
                        dtype=np.bool_,
                        count=len(target_items),
                    ),
                    float_values[:, columns[label]],
                )
                for label in eligible
            )
            / len(eligible)
        ),
        expected_count,
        valid_count,
        float(valid_count / expected_count),
        None,
    )
