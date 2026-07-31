from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, Self, cast

import numpy as np
from numpy.typing import NDArray

from offshore_dl.evaluation.event_detection import (
    EventDetectionInputError,
    canonical_class_label_array,
    canonical_instance_id_array,
    require_canonical_instance_id_values,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import JsonObject, parse_metric_json_object


@dataclass(frozen=True, slots=True)
class ClassificationEvaluationBatch:
    predictions: NDArray[np.generic]
    targets: NDArray[np.generic]
    instance_ids: NDArray[np.generic] | None
    prediction_scores: NDArray[np.generic] | None = None
    class_labels: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class TiRexCachePaths:
    embeddings: Path
    labels: Path
    instance_ids: Path


@dataclass(frozen=True, slots=True)
class TiRexClassificationCache:
    embeddings: NDArray[np.float32]
    labels: NDArray[np.int64]
    instance_ids: NDArray[np.str_]


@dataclass(frozen=True, slots=True)
class TiRexFoldEvaluation:
    embeddings: NDArray[np.generic]
    labels: NDArray[np.generic]
    instance_ids: NDArray[np.generic]
    training_indices: NDArray[np.int64]
    validation_indices: NDArray[np.int64]


class TiRexClassificationEstimator(Protocol):
    def fit(
        self,
        features: NDArray[np.generic],
        targets: NDArray[np.generic],
    ) -> Self: ...

    def predict(self, features: NDArray[np.generic]) -> NDArray[np.generic]: ...

    def predict_proba(self, features: NDArray[np.generic]) -> NDArray[np.generic]: ...


class _ClassificationMetricCompute(Protocol):
    def __call__(
        self,
        task: Literal["classification"],
        predictions: NDArray[np.generic],
        targets: NDArray[np.generic],
        *,
        class_labels: tuple[int, ...] | None,
        instance_ids: NDArray[np.generic] | None,
        prediction_scores: NDArray[np.generic] | None,
    ) -> JsonObject: ...


class _ArrayLoad(Protocol):
    def __call__(
        self,
        path: Path,
        *,
        allow_pickle: Literal[False],
    ) -> NDArray[np.generic]: ...


_compute_classification_metrics = cast(
    _ClassificationMetricCompute,
    MetricRegistry.compute,
)


def _load_array(path: Path) -> NDArray[np.generic]:
    loader = cast(_ArrayLoad, np.load)
    return loader(path, allow_pickle=False)


def classification_metric_payload(batch: ClassificationEvaluationBatch) -> JsonObject:
    metrics = _compute_classification_metrics(
        "classification",
        batch.predictions,
        batch.targets,
        class_labels=batch.class_labels,
        instance_ids=batch.instance_ids,
        prediction_scores=batch.prediction_scores,
    )
    return parse_metric_json_object(json.dumps(metrics, allow_nan=False))


def load_tirex_classification_cache(
    paths: TiRexCachePaths,
    embedding_dimension: int,
) -> TiRexClassificationCache:
    try:
        raw_labels = _load_array(paths.labels)
    except ValueError as error:
        raise EventDetectionInputError(
            "targets",
            "integer class labels required",
        ) from error
    try:
        raw_instance_ids = _load_array(paths.instance_ids)
    except ValueError as error:
        raise EventDetectionInputError(
            "instance_ids",
            "nonblank string instance IDs required",
        ) from error

    labels = canonical_class_label_array(raw_labels, "targets")
    instance_ids = canonical_instance_id_array(raw_instance_ids)
    if instance_ids.size != labels.size:
        raise EventDetectionInputError("instance_ids", "target count mismatch")
    embeddings = np.memmap(
        paths.embeddings,
        dtype=np.float32,
        mode="r",
        shape=(labels.size, embedding_dimension),
    )
    return TiRexClassificationCache(embeddings, labels, instance_ids)


def evaluate_tirex_inner_fold(
    estimator: TiRexClassificationEstimator,
    fold: TiRexFoldEvaluation,
) -> JsonObject:
    labels = canonical_class_label_array(fold.labels, "targets")
    instance_ids = canonical_instance_id_array(fold.instance_ids)
    embeddings = np.asarray(fold.embeddings)
    if labels.size != embeddings.shape[0]:
        raise EventDetectionInputError("targets", "embedding count mismatch")
    if instance_ids.size != labels.size:
        raise EventDetectionInputError("instance_ids", "target count mismatch")

    training_features = embeddings[fold.training_indices]
    training_targets = labels[fold.training_indices]
    validation_features = embeddings[fold.validation_indices]
    _ = estimator.fit(training_features, training_targets)
    predictions = np.asarray(estimator.predict(validation_features))
    prediction_scores = np.asarray(estimator.predict_proba(validation_features))
    classes: NDArray[np.int64] = np.unique(labels)
    class_labels = tuple(
        int(cast(np.int64, classes[index])) for index in range(classes.size)
    )
    return classification_metric_payload(
        ClassificationEvaluationBatch(
            predictions=predictions,
            targets=labels[fold.validation_indices],
            instance_ids=instance_ids[fold.validation_indices],
            prediction_scores=prediction_scores,
            class_labels=class_labels,
        )
    )


def batch_instance_id_values(
    metadata: object,
    observation_count: int,
) -> tuple[object | None, ...]:
    if not isinstance(metadata, Mapping):
        return (None,) * observation_count
    raw_mapping = cast(Mapping[object, object], metadata)
    if "instance_id" not in raw_mapping:
        return (None,) * observation_count
    raw_values = raw_mapping["instance_id"]
    raw_vector: NDArray[np.generic] | tuple[object, ...]
    if isinstance(raw_values, str):
        raw_vector = (raw_values,)
    elif isinstance(raw_values, np.ndarray):
        raw_vector = raw_values
    elif isinstance(raw_values, Sequence):
        raw_vector = tuple(raw_values)
    else:
        raw_vector = np.asarray(raw_values)
        if raw_vector.ndim == 0:
            raw_vector = raw_vector.reshape(1)
    canonical_values = require_canonical_instance_id_values(raw_vector)
    if len(canonical_values) != observation_count:
        raise EventDetectionInputError("instance_ids", "observation count mismatch")
    return canonical_values


def instance_id_array(
    values: Sequence[object | None],
) -> NDArray[np.str_] | None:
    if values and all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise EventDetectionInputError("instance_ids", "partial_instance_ids")
    return np.asarray(
        require_canonical_instance_id_values(values),
        dtype=np.str_,
    )
