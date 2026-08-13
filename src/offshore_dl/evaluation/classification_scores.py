"""Immutable transport for classification scores.

Score artifacts are inert values.  They describe score bytes and their explicit
column binding, but they do not prove who produced those values.  Only private
producer-owned evaluation functions may turn an artifact into AUC-PR.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum, unique
from io import BytesIO
from typing import TypeAlias, final

import numpy as np
from numpy.typing import NDArray
from offshore_dl.evaluation.event_detection import (
    EventDetectionInputError,
    canonical_class_label_array,
)
@final
class AucPrInputError(ValueError):
    __slots__ = ("field", "reason")

    field: str
    reason: str

    def __init__(self, field: str, reason: str) -> None:
        self.field = field
        self.reason = reason
        super().__init__(f"{field}: {reason}")


@unique
class ClassificationScoreKind(StrEnum):
    LOGITS = "logits"
    PROBABILITIES = "probabilities"
    DECISION_SCORES = "decision_scores"
    RECONSTRUCTION_SCORES = "reconstruction_scores"


ScoreLabelInput: TypeAlias = NDArray[np.generic] | Sequence[int]
def canonical_auc_pr_labels(values: ScoreLabelInput, field: str) -> tuple[int, ...]:
    if np.asarray(values).size == 0:
        reason = (
            "nonempty score columns required"
            if field == "score_column_labels"
            else "nonempty class labels required"
        )
        raise AucPrInputError(field, reason)
    try:
        vector = canonical_class_label_array(values, field)
    except EventDetectionInputError as error:
        raise AucPrInputError(error.field, error.reason) from error
    labels = tuple(array("q", vector.tobytes()))
    if len(set(labels)) != len(labels):
        reason = (
            "unique score columns required"
            if field == "score_column_labels"
            else "unique class labels required"
        )
        raise AucPrInputError(field, reason)
    return labels


@final
@dataclass(frozen=True, slots=True)
class ClassificationScoreArtifact:
    """Non-authoritative immutable score transport."""

    value_bytes: bytes
    shape: tuple[int, int]
    column_labels: tuple[int, ...]
    source_kind: ClassificationScoreKind

    @classmethod
    def from_values(
        cls,
        values: NDArray[np.generic],
        column_labels: ScoreLabelInput,
        source_kind: ClassificationScoreKind,
    ) -> ClassificationScoreArtifact:
        matrix = validated_score_matrix(values)
        labels = canonical_auc_pr_labels(column_labels, "score_column_labels")
        if matrix.shape[1] != len(labels):
            raise AucPrInputError(
                "prediction_scores",
                "score column count mismatch",
            )
        stream = BytesIO()
        np.lib.format.write_array(stream, matrix, allow_pickle=False)
        return cls(
            stream.getvalue(),
            (len(matrix), len(matrix.T)),
            labels,
            source_kind,
        )

    @property
    def values(self) -> NDArray[np.float64]:
        return _artifact_values(self)


def _artifact_values(
    artifact: ClassificationScoreArtifact,
) -> NDArray[np.float64]:
    if (
        type(artifact.value_bytes) is not bytes
        or type(artifact.shape) is not tuple
        or len(artifact.shape) != 2
        or any(type(size) is not int or size < 0 for size in artifact.shape)
        or type(artifact.column_labels) is not tuple
        or not artifact.column_labels
        or any(type(label) is not int for label in artifact.column_labels)
        or len(set(artifact.column_labels)) != len(artifact.column_labels)
        or len(artifact.column_labels) != artifact.shape[1]
        or type(artifact.source_kind) is not ClassificationScoreKind
    ):
        raise AucPrInputError("prediction_scores", "invalid score artifact")
    try:
        stream = BytesIO(artifact.value_bytes)
        raw_values: NDArray[np.generic] = np.lib.format.read_array(
            stream,
            allow_pickle=False,
        )
        if stream.read(1) or raw_values.shape != artifact.shape:
            raise AucPrInputError("prediction_scores", "invalid score artifact")
        values = validated_score_matrix(raw_values)
    except (TypeError, ValueError, OverflowError) as error:
        raise AucPrInputError(
            "prediction_scores",
            "invalid score artifact",
        ) from error
    immutable_values = np.frombuffer(
        values.tobytes(order="C"),
        dtype=np.float64,
    ).reshape(values.shape)
    return immutable_values


def require_classification_score_artifact(
    value: ClassificationScoreArtifact | None,
) -> ClassificationScoreArtifact | None:
    """Validate inert artifact syntax without computing or certifying AUC-PR."""
    if value is None:
        return None
    _ = _artifact_values(value)
    return value


def validated_score_matrix(
    scores: NDArray[np.generic],
    field: str = "prediction_scores",
) -> NDArray[np.float64]:
    values = np.asarray(scores)
    if values.ndim != 2:
        raise AucPrInputError(
            field,
            "two-dimensional matrix required",
        )
    if values.dtype.kind != "f" or not bool(np.all(np.isfinite(values))):
        raise AucPrInputError(
            field,
            "finite real scores required",
        )
    return values.astype(np.float64, copy=False)
