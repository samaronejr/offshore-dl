from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from typing import Final, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from offshore_dl.evaluation.classification_scores import (
    AucPrInputError,
    ClassificationScoreArtifact,
    ClassificationScoreKind,
)
from offshore_dl.evaluation.classification_evaluation import (
    ClassificationInference,
)


@runtime_checkable
class SklearnMetrics(Protocol):
    def average_precision_score(
        self,
        y_true: NDArray[np.bool_],
        y_score: NDArray[np.float64],
    ) -> float: ...


def _load_sklearn_metrics() -> SklearnMetrics:
    module = import_module("sklearn.metrics")
    if not isinstance(module, SklearnMetrics):
        raise ImportError("sklearn.metrics.average_precision_score is unavailable")
    return module


sklearn_metrics_module: Final[SklearnMetrics] = _load_sklearn_metrics()


def score_artifact(
    values: NDArray[np.generic],
    labels: NDArray[np.generic] | Sequence[int],
    source_kind: ClassificationScoreKind,
) -> ClassificationScoreArtifact:
    return ClassificationScoreArtifact.from_values(
        values,
        labels,
        source_kind,
    )


def probability_score_artifact(
    values: NDArray[np.generic],
    labels: NDArray[np.generic] | Sequence[int],
) -> ClassificationScoreArtifact:
    return score_artifact(
        values,
        labels,
        ClassificationScoreKind.PROBABILITIES,
    )


def logit_score_artifact(
    values: NDArray[np.generic],
    labels: NDArray[np.generic] | Sequence[int],
) -> ClassificationScoreArtifact:
    return score_artifact(
        values,
        labels,
        ClassificationScoreKind.LOGITS,
    )


def probability_inference(
    values: NDArray[np.generic] | list[NDArray[np.generic]],
    labels: NDArray[np.generic] | list[NDArray[np.generic]] | Sequence[int],
) -> ClassificationInference:
    if isinstance(values, list):
        raise AucPrInputError(
            "prediction_scores",
            "single-output classifier probabilities required",
        )
    if isinstance(labels, list):
        raise AucPrInputError(
            "score_column_labels",
            "single-output classifier classes required",
        )
    artifact = probability_score_artifact(values, labels)
    predictions = np.asarray(artifact.column_labels, dtype=np.int64)[
        np.argmax(artifact.values, axis=1)
    ]
    predictions.setflags(write=False)
    return ClassificationInference(predictions, artifact)

def logit_inference(
    values: NDArray[np.generic],
    labels: NDArray[np.generic] | Sequence[int],
) -> ClassificationInference:
    artifact = logit_score_artifact(values, labels)
    predictions = np.asarray(artifact.column_labels, dtype=np.int64)[
        np.argmax(artifact.values, axis=1)
    ]
    predictions.setflags(write=False)
    return ClassificationInference(predictions, artifact)
