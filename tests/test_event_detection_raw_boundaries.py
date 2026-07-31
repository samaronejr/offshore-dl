from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol, cast

import pytest
import torch

from offshore_dl.evaluation.event_detection import EventDetectionInputError
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.evaluation.three_w_identity import ThreeWPrivateLocator
from offshore_dl.evaluation.three_w_prediction_contract import (
    CLASS_LABELS,
    ProtocolMember,
    SourceTreeKind,
    ThreeWBenchmarkWitness,
    ThreeWEnsembleProtocol,
    ThreeWFoldWitness,
    ThreeWPredictionMaterial,
)
from offshore_dl.evaluation.three_w_split_authority import (
    FoldIndices,
    ThreeWProducerPlan,
    build_three_w_split_authority,
)
from offshore_dl.training.experiment import ExperimentRunner


class _MetricCompute(Protocol):
    def __call__(
        self,
        task: str,
        predictions: Sequence[object],
        targets: Sequence[object],
        *,
        class_labels: Sequence[int] | None = None,
        instance_ids: Sequence[object] | None = None,
    ) -> JsonObject: ...


_compute_metrics = cast(_MetricCompute, MetricRegistry.compute)


class _PredictionMaterialProbe(ExperimentRunner):
    @classmethod
    def prediction_material(
        cls,
        plan: ThreeWProducerPlan,
        fold_results: list[dict[str, object]],
        heldout_indices: list[int],
        heldout_probabilities: Sequence[Sequence[float]],
        heldout_targets: Sequence[object],
    ) -> ThreeWPredictionMaterial:
        return cls._three_w_prediction_material(
            plan,
            fold_results,
            heldout_indices,
            heldout_probabilities,
            heldout_targets,
        )


def _one_hot(label: int) -> tuple[float, ...]:
    return tuple(1.0 if column == label else 0.0 for column in CLASS_LABELS)


def _prediction_plan() -> ThreeWProducerPlan:
    witness = ThreeWBenchmarkWitness(
        1,
        "0123456789abcdef" * 4,
        "1" * 64,
        "2" * 64,
        42,
        0.5,
        "stratified_group",
        1,
        "stratified_group",
        CLASS_LABELS,
        (10, 11),
        (12, 13),
        (ThreeWFoldWitness(0, (), (10, 11)),),
    )
    return ThreeWProducerPlan(
        witness,
        (10, 11, 12, 13),
        ("event-a", "101", "heldout-a", "heldout-b"),
        (0, 1),
        (1, 1),
        (2, 3),
        (FoldIndices(0, (), (0, 1)),),
    )


def _fold_results(
    targets: list[bool | int],
    instance_ids: list[str | int],
) -> list[dict[str, object]]:
    return [
        {
            "validation_indices": [0, 1],
            "validation_targets": targets,
            "validation_probabilities": [_one_hot(1), _one_hot(1)],
            "instance_ids": instance_ids,
        }
    ]


@pytest.mark.parametrize(
    ("predictions", "targets", "instance_ids", "field"),
    (
        ([1, 0], [1, 1], ["event-a", 101], "instance_ids"),
        ([1, 0], [True, 1], ["event-a", "event-b"], "targets"),
        ([True, 1], [1, 1], ["event-a", "event-b"], "predictions"),
    ),
)
def test_metric_registry_rejects_raw_mixed_classification_lists_before_emission(
    predictions: list[bool | int],
    targets: list[bool | int],
    instance_ids: list[str | int],
    field: str,
) -> None:
    with pytest.raises(EventDetectionInputError) as raised:
        _ = _compute_metrics(
            "classification",
            predictions,
            targets,
            class_labels=(0, 1),
            instance_ids=instance_ids,
        )

    assert raised.value.field == field


@pytest.mark.parametrize(
    "targets",
    ([1.0, 1], [float("nan"), 1], [object(), 1]),
    ids=("fractional", "nonfinite", "object"),
)
def test_metric_registry_rejects_malformed_raw_label_lists(
    targets: list[object],
) -> None:
    with pytest.raises(EventDetectionInputError) as raised:
        _ = _compute_metrics(
            "classification",
            [1, 1],
            targets,
            instance_ids=["event-a", "event-b"],
        )

    assert raised.value.field == "targets"


def test_metric_registry_rejects_scalar_string_labels() -> None:
    with pytest.raises(EventDetectionInputError) as raised:
        _ = _compute_metrics(
            "classification",
            "11",
            [1, 1],
            instance_ids=["event-a", "event-b"],
        )

    assert raised.value.field == "predictions"
    assert raised.value.reason == "one-dimensional values required"


def test_metric_registry_rejects_raw_identity_length_mismatch() -> None:
    with pytest.raises(EventDetectionInputError) as raised:
        _ = _compute_metrics(
            "classification",
            [1, 1],
            [1, 1],
            instance_ids=["event-a"],
        )

    assert raised.value.field == "instance_ids"
    assert raised.value.reason == "target count mismatch"


def test_prediction_material_rejects_raw_mixed_fold_targets_and_ids() -> None:
    with pytest.raises(EventDetectionInputError):
        _ = _PredictionMaterialProbe.prediction_material(
            _prediction_plan(),
            _fold_results([True, 1], ["event-a", 101]),
            [2, 3],
            [_one_hot(1), _one_hot(1)],
            [1, 1],
        )


@pytest.mark.parametrize("field", ("targets", "instance_ids"))
def test_prediction_material_rejects_raw_mixed_heldout_material(field: str) -> None:
    plan = _prediction_plan()
    heldout_targets: list[bool | int] = [1, 1]
    if field == "targets":
        heldout_targets = [True, 1]
    else:
        plan = replace(
            plan,
            instance_ids_by_index=cast(
                tuple[str, ...],
                ("event-a", "101", "heldout-a", 101),
            ),
        )

    with pytest.raises(EventDetectionInputError) as raised:
        _ = _PredictionMaterialProbe.prediction_material(
            plan,
            _fold_results([1, 1], ["event-a", "101"]),
            [2, 3],
            [_one_hot(1), _one_hot(1)],
            heldout_targets,
        )

    assert raised.value.field == field


class _ListDerivedDataset:
    source_tree_kind: SourceTreeKind = "processed"

    def __len__(self) -> int:
        return 10

    def target_item(self, index: int) -> int:
        return (True, 1)[index % 2]

    def prediction_item(self, index: int) -> tuple[torch.Tensor, dict[str, object]]:
        return torch.zeros((1, 1)), {"instance_id": f"event-{index}"}

    def sample_locator(self, index: int) -> ThreeWPrivateLocator:
        return ThreeWPrivateLocator(
            "processed",
            f"1/WELL-{index:04d}.csv",
            "real",
            f"WELL-{index:04d}",
            0,
            720,
        )


def test_three_w_list_derived_producer_rejects_bool_labels() -> None:
    with pytest.raises(EventDetectionInputError) as raised:
        _ = build_three_w_split_authority(
            _ListDerivedDataset(),
            ThreeWEnsembleProtocol(
                1,
                1,
                3,
                "actual",
                True,
                42,
                0.2,
                "stratified_group",
                2,
                "stratified_group",
                CLASS_LABELS,
                "full_pool",
                "f1_macro",
                "receipt.json",
                "witness.json",
                (ProtocolMember("random_forest", "rf.json"),),
            ),
            "3" * 64,
        )

    assert raised.value.field == "targets"


def test_metric_registry_preserves_homogeneous_raw_lists_and_edr() -> None:
    metrics = _compute_metrics(
        "classification",
        [0, 1, 0],
        [0, 1, 2],
        class_labels=(0, 1, 2),
        instance_ids=["normal", "event-a", "event-b"],
    )

    assert metrics["edr"] == 0.5
    assert metrics["edr_event_count"] == 2
    assert metrics["edr_detected_event_count"] == 1
