from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, final

import numpy as np
import torch
from torch.utils.data import Dataset
from typing_extensions import override

from offshore_dl.evaluation.cv import (
    HoldoutSplitter,
    StratifiedGroupKFoldSKLearn,
    cv_index_tuples,
    holdout_index_tuples,
)
from offshore_dl.evaluation.event_detection import (
    canonical_class_label_array,
    require_canonical_instance_id_values,
)
from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue
from offshore_dl.evaluation.three_w_identity import (
    ThreeWPrivateLocator,
    build_sample_identity_records,
    canonical_json_bytes,
    dataset_fingerprint,
    split_fingerprint_from_payload,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    BENCHMARK_WITNESS_SCHEMA_VERSION,
    ThreeWBenchmarkWitness,
    ThreeWEnsembleProtocol,
    ThreeWFoldWitness,
    SourceTreeKind,
    fail_contract,
)


class ThreeWIdentityDataset(Protocol):
    source_tree_kind: SourceTreeKind

    def __len__(self) -> int: ...

    def prediction_item(self, index: int) -> tuple[torch.Tensor, Mapping[str, object]]: ...

    def target_item(self, index: int) -> int: ...

    def sample_locator(self, index: int) -> ThreeWPrivateLocator: ...


@dataclass(frozen=True, slots=True)
class FoldIndices:
    fold_index: int
    training_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ThreeWProducerPlan:
    witness: ThreeWBenchmarkWitness
    sample_ids_by_index: tuple[int, ...]
    instance_ids_by_index: tuple[str, ...]
    training_indices: tuple[int, ...]
    training_targets: tuple[int, ...]
    heldout_indices: tuple[int, ...]
    folds: tuple[FoldIndices, ...]


@dataclass(frozen=True, slots=True)
class ThreeWEvaluationAuthority:
    identities: tuple[int, ...]
    targets: tuple[int, ...]

    def targets_canonical_json(self) -> str:
        return canonical_json_bytes(list(self.targets)).decode("utf-8")


@dataclass(frozen=True, slots=True)
class PreparedThreeWSplit:
    producer: ThreeWProducerPlan
    evaluator: ThreeWEvaluationAuthority


@final
class ThreeWPredictionOnlyView(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        dataset: ThreeWIdentityDataset,
        indices: tuple[int, ...],
        sample_ids_by_index: tuple[int, ...],
    ) -> None:
        self._dataset = dataset
        self._indices = indices
        self._sample_ids_by_index = sample_ids_by_index

    def __len__(self) -> int:
        return len(self._indices)

    @override
    def __getitem__(self, offset: int) -> tuple[torch.Tensor, int]:
        index = self._indices[offset]
        features, _metadata = self._dataset.prediction_item(index)
        return features, self._sample_ids_by_index[index]


def _sorted_pairs(
    identities: tuple[int, ...],
    values: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if len(identities) != len(values):
        fail_contract("alignment", "identity_targets", "length mismatch")
    ordered = sorted(zip(identities, values, strict=True))
    return (
        tuple(identifier for identifier, _value in ordered),
        tuple(value for _identifier, value in ordered),
    )


def _split_payload(
    protocol: ThreeWEnsembleProtocol,
    dataset_digest: str,
    training_ids: tuple[int, ...],
    heldout_ids: tuple[int, ...],
    folds: tuple[ThreeWFoldWitness, ...],
) -> JsonObject:
    fold_payloads: list[JsonValue] = [
        {
            "fold_index": fold.fold_index,
            "training_ids": list(fold.training_ids),
            "validation_ids": list(fold.validation_ids),
        }
        for fold in folds
    ]
    return {
        "schema_version": 1,
        "dataset_fingerprint": dataset_digest,
        "seed": protocol.seed,
        "holdout": {
            "fraction": protocol.holdout_fraction,
            "mode": protocol.holdout_mode,
        },
        "oof": {"folds": protocol.oof_folds, "mode": protocol.oof_mode},
        "class_labels": list(protocol.class_labels),
        "training_ids": list(training_ids),
        "heldout_ids": list(heldout_ids),
        "fold_assignments": fold_payloads,
    }


def build_three_w_split_authority(
    dataset: ThreeWIdentityDataset,
    protocol: ThreeWEnsembleProtocol,
    dataset_config_sha256: str,
) -> PreparedThreeWSplit:
    locators = tuple(dataset.sample_locator(index) for index in range(len(dataset)))
    if not locators:
        fail_contract("dataset", "samples", "nonempty 3W dataset required")
    if any(
        locator.source_tree_kind != dataset.source_tree_kind
        for locator in locators
    ):
        fail_contract("source_tree", "samples", "mixed source trees")
    records = build_sample_identity_records(locators)
    locator_to_id = {record.locator: record.sample_id for record in records}
    sample_ids = tuple(locator_to_id[locator] for locator in locators)
    instance_ids = require_canonical_instance_id_values(
        tuple(locator.instance_id for locator in locators)
    )
    target_labels = tuple(
        dataset.target_item(index) for index in range(len(dataset))
    )
    labels = canonical_class_label_array(
        target_labels,
        "targets",
    )
    if any(target not in protocol.class_labels for target in target_labels):
        fail_contract("class", "targets", "undeclared 3W target")
    groups = np.asarray(
        [
            f"{locator.source_tree_kind}:{locator.source_relative_path}"
            for locator in locators
        ],
        dtype=object,
    )
    dataset_digest = dataset_fingerprint(
        dataset.source_tree_kind,
        dataset_config_sha256,
        records,
    )
    holdout = HoldoutSplitter(
        test_ratio=protocol.holdout_fraction,
        mode=protocol.holdout_mode,
        labels=labels,
        groups=groups,
        seed=protocol.seed,
    )
    train_indices, heldout_indices = holdout_index_tuples(holdout, len(dataset))
    pool_labels = labels[np.asarray(train_indices, dtype=np.int64)]
    pool_groups = groups[np.asarray(train_indices, dtype=np.int64)]
    splitter = StratifiedGroupKFoldSKLearn(
        n_folds=protocol.oof_folds,
        labels=pool_labels,
        groups=pool_groups,
        seed=protocol.seed,
    )
    raw_folds = cv_index_tuples(splitter, len(train_indices))
    folds: list[FoldIndices] = []
    fold_witnesses: list[ThreeWFoldWitness] = []
    for fold_index, (local_training, local_validation) in enumerate(raw_folds):
        training = tuple(train_indices[offset] for offset in local_training)
        validation = tuple(train_indices[offset] for offset in local_validation)
        folds.append(FoldIndices(fold_index, training, validation))
        fold_witnesses.append(
            ThreeWFoldWitness(
                fold_index,
                tuple(sorted(sample_ids[index] for index in training)),
                tuple(sorted(sample_ids[index] for index in validation)),
            )
        )
    training_ids = tuple(sorted(sample_ids[index] for index in train_indices))
    heldout_ids = tuple(sorted(sample_ids[index] for index in heldout_indices))
    split_payload = _split_payload(
        protocol,
        dataset_digest,
        training_ids,
        heldout_ids,
        tuple(fold_witnesses),
    )
    split_digest = split_fingerprint_from_payload(split_payload)
    witness = ThreeWBenchmarkWitness(
        BENCHMARK_WITNESS_SCHEMA_VERSION,
        dataset_config_sha256,
        dataset_digest,
        split_digest,
        protocol.seed,
        protocol.holdout_fraction,
        protocol.holdout_mode,
        protocol.oof_folds,
        protocol.oof_mode,
        protocol.class_labels,
        training_ids,
        heldout_ids,
        tuple(fold_witnesses),
    )
    training_targets = tuple(target_labels[index] for index in train_indices)
    raw_heldout_targets = tuple(target_labels[index] for index in heldout_indices)
    evaluator_ids, evaluator_targets = _sorted_pairs(
        tuple(sample_ids[index] for index in heldout_indices),
        raw_heldout_targets,
    )
    return PreparedThreeWSplit(
        ThreeWProducerPlan(
            witness,
            sample_ids,
            instance_ids,
            train_indices,
            training_targets,
            heldout_indices,
            tuple(folds),
        ),
        ThreeWEvaluationAuthority(evaluator_ids, evaluator_targets),
    )
