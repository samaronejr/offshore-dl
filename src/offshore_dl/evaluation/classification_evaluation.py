from __future__ import annotations

import json
import random
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias, TypedDict, final

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from offshore_dl.evaluation.aggregation import CvAggregate
from offshore_dl.evaluation.event_detection import (
    EventDetectionInputError,
    canonical_class_label_array,
    canonical_instance_id_array,
    require_canonical_instance_id_values,
)
from offshore_dl.evaluation.classification_scores import (
    ClassificationScoreArtifact,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    MetricPayload,
)
from offshore_dl.utils.serialization import make_serializable_mapping


@dataclass(frozen=True, slots=True)
class ClassificationEvaluationBatch:
    predictions: NDArray[np.generic]
    targets: NDArray[np.generic]
    instance_ids: NDArray[np.generic] | None
    class_labels: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class ClassificationObservations:
    targets: NDArray[np.generic]
    class_labels: tuple[int, ...]
    instance_ids: NDArray[np.generic] | None


@dataclass(frozen=True, slots=True)
class ClassificationInference:
    predictions: NDArray[np.int64]
    scores: ClassificationScoreArtifact


@dataclass(frozen=True, slots=True)
class ClassificationEvaluation:
    observations: ClassificationObservations
    inference: ClassificationInference
    metrics: MetricPayload


class StandaloneClassificationResult(TypedDict):
    metrics: JsonObject
    aggregate: CvAggregate
    n_folds: int
    embedding_dim: int | None
    n_estimators: int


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


def _load_array(path: Path) -> NDArray[np.generic]:
    with path.open("rb") as stream:
        return np.lib.format.read_array(stream, allow_pickle=False)


def classification_metric_payload(batch: ClassificationEvaluationBatch) -> JsonObject:
    metrics = MetricRegistry.compute_classification(
        batch.predictions,
        batch.targets,
        class_labels=batch.class_labels,
        instance_ids=batch.instance_ids,
    )
    payload = make_serializable_mapping(metrics)
    _ = json.dumps(payload, allow_nan=False)
    return payload


def classification_evaluation_payload(
    inference: ClassificationInference,
    observations: ClassificationObservations,
) -> JsonObject:
    return classification_metric_payload(
        ClassificationEvaluationBatch(
            predictions=inference.predictions,
            targets=observations.targets,
            class_labels=observations.class_labels,
            instance_ids=observations.instance_ids,
        )
    )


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


BatchMetadataScalar: TypeAlias = str | bytes | int | float | bool | None
BatchMetadataValue: TypeAlias = (
    BatchMetadataScalar
    | torch.Tensor
    | NDArray[np.generic]
    | Sequence["BatchMetadataValue"]
    | Mapping[str, "BatchMetadataValue"]
)
BatchMetadata: TypeAlias = Mapping[str, BatchMetadataValue]
ClassificationSample: TypeAlias = tuple[torch.Tensor, int, BatchMetadata]
CollatedClassificationMetadata: TypeAlias = dict[
    str,
    list[BatchMetadataValue],
]
ClassificationBatch: TypeAlias = tuple[
    torch.Tensor,
    torch.Tensor,
    CollatedClassificationMetadata,
]


def _collate_classification_batch(
    samples: list[ClassificationSample],
) -> ClassificationBatch:
    if not samples:
        raise EventDetectionInputError("batch", "nonempty batch required")
    features = torch.stack([sample[0] for sample in samples])
    targets = torch.tensor([sample[1] for sample in samples], dtype=torch.int64)
    metadata = {
        name: [sample[2][name] for sample in samples]
        for name in samples[0][2]
    }
    return features, targets, metadata


@final
class ClassificationBatchLoader:
    def __init__(
        self,
        dataset: Dataset[ClassificationSample],
        sample_count: int,
        batch_size: int,
        shuffle: bool,
    ) -> None:
        self._dataset = dataset
        self._sample_count = sample_count
        self._batch_size = batch_size
        self._shuffle = shuffle

    def __iter__(self) -> Iterator[ClassificationBatch]:
        indices: list[int] = (
            random.sample(range(self._sample_count), self._sample_count)
            if self._shuffle
            else list(range(self._sample_count))
        )
        for start in range(0, len(indices), self._batch_size):
            yield _collate_classification_batch(
                [
                    self._dataset[index]
                    for index in indices[start : start + self._batch_size]
                ]
            )

    def __len__(self) -> int:
        return (self._sample_count + self._batch_size - 1) // self._batch_size


def collated_classification_loader(
    dataset: Dataset[ClassificationSample],
    sample_count: int,
    batch_size: int,
    shuffle: bool,
) -> ClassificationBatchLoader:
    return ClassificationBatchLoader(dataset, sample_count, batch_size, shuffle)


def batch_instance_id_values(
    metadata: BatchMetadata | torch.Tensor,
    observation_count: int,
) -> tuple[str | None, ...]:
    if not isinstance(metadata, Mapping):
        return (None,) * observation_count
    if "instance_id" not in metadata:
        return (None,) * observation_count
    raw_values = metadata["instance_id"]
    raw_vector: NDArray[np.generic] | tuple[BatchMetadataValue, ...]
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
