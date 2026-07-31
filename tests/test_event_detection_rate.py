from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from offshore_dl.evaluation.classification_evaluation import (
    batch_instance_id_values,
)
from offshore_dl.evaluation.event_detection import EventDetectionInputError
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_json_value,
)


class _MetricCompute(Protocol):
    def __call__(
        self,
        task: str,
        predictions: NDArray[np.generic],
        targets: NDArray[np.generic],
        *,
        class_labels: Sequence[int] | None = None,
        instance_ids: NDArray[np.generic] | None = None,
    ) -> JsonObject: ...


_compute_metrics = cast(_MetricCompute, MetricRegistry.compute)


def _classification_metrics(
    predictions: list[int],
    targets: list[int],
    instance_ids: list[str | None] | None,
) -> JsonObject:
    metrics = _compute_metrics(
        "classification",
        np.asarray(predictions),
        np.asarray(targets),
        class_labels=(0, 1, 2, 3),
        instance_ids=(
            None if instance_ids is None else np.asarray(instance_ids, dtype=object)
        ),
    )
    return metrics


def _metric_float(metrics: JsonObject, key: str) -> float:
    value = metrics[key]
    assert isinstance(value, (int, float)) and not isinstance(value, bool)
    return float(value)


def test_edr_counts_repeated_windows_for_one_event_once() -> None:
    metrics = _classification_metrics(
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 2],
        ["normal", "event-a", "event-a", "event-a", "event-b"],
    )

    assert math.isclose(_metric_float(metrics, "edr"), 0.5)
    assert metrics["edr_valid"] is True
    assert metrics["edr_event_count"] == 2
    assert metrics["edr_detected_event_count"] == 1
    assert metrics["edr_unavailable_reason"] is None


def test_edr_distinguishes_same_instance_with_different_fault_classes() -> None:
    metrics = _classification_metrics(
        [1, 0, 2],
        [1, 2, 2],
        ["shared", "shared", "shared"],
    )

    assert math.isclose(_metric_float(metrics, "edr"), 1.0)
    assert metrics["edr_event_count"] == 2
    assert metrics["edr_detected_event_count"] == 2


def test_edr_requires_exact_fault_class_prediction() -> None:
    metrics = _classification_metrics([2, 3], [1, 1], ["event-a", "event-a"])

    assert math.isclose(_metric_float(metrics, "edr"), 0.0)
    assert metrics["edr_event_count"] == 1
    assert metrics["edr_detected_event_count"] == 0


def test_edr_excludes_normal_windows() -> None:
    metrics = _classification_metrics([0, 1, 0], [0, 0, 2], ["n1", "n2", "e1"])

    assert math.isclose(_metric_float(metrics, "edr"), 0.0)
    assert metrics["edr_event_count"] == 1
    assert metrics["edr_detected_event_count"] == 0


def test_edr_is_stable_under_reordering_and_duplicate_windows() -> None:
    original = _classification_metrics(
        [0, 1, 0, 2],
        [1, 1, 2, 2],
        ["a", "a", "b", "b"],
    )
    reordered = _classification_metrics(
        [2, 0, 1, 1, 0, 0],
        [2, 2, 1, 1, 1, 2],
        ["b", "b", "a", "a", "a", "b"],
    )

    assert math.isclose(_metric_float(reordered, "edr"), 1.0)
    assert reordered["edr"] == original["edr"]
    assert reordered["edr_event_count"] == original["edr_event_count"] == 2
    assert reordered["edr_detected_event_count"] == 2


def test_edr_is_unavailable_without_instance_ids() -> None:
    metrics = _classification_metrics([0, 1, 0], [0, 1, 2], None)

    assert metrics["edr"] is None
    assert metrics["edr_valid"] is False
    assert metrics["edr_event_count"] is None
    assert metrics["edr_detected_event_count"] is None
    assert metrics["edr_unavailable_reason"] == "missing_instance_ids"


def test_edr_is_unavailable_with_partial_instance_ids() -> None:
    metrics = _classification_metrics([1, 0], [1, 2], ["event-a", None])

    assert metrics["edr"] is None
    assert metrics["edr_valid"] is False
    assert metrics["edr_unavailable_reason"] == "partial_instance_ids"


def test_edr_rejects_misaligned_instance_ids_at_the_typed_boundary() -> None:
    try:
        _ = _classification_metrics([1, 0], [1, 2], ["event-a"])
    except EventDetectionInputError as error:
        assert error.field == "instance_ids"
        assert error.reason == "target count mismatch"
    else:
        raise AssertionError("misaligned instance identities were accepted")


def test_edr_rejects_malformed_prediction_shape() -> None:
    try:
        _ = _classification_metrics([1, 0], [1], ["event-a"])
    except EventDetectionInputError as error:
        assert error.field == "predictions"
        assert error.reason == "target count mismatch"
    else:
        raise AssertionError("malformed prediction shape was accepted")


def test_edr_is_unavailable_with_malformed_instance_identity() -> None:
    for identity in ("", "   ", np.nan, True):
        metrics = _compute_metrics(
            "classification",
            np.asarray([1]),
            np.asarray([1]),
            instance_ids=np.asarray([identity], dtype=object),
        )

        assert metrics["edr"] is None
        assert metrics["edr_valid"] is False
        assert metrics["edr_unavailable_reason"] == "malformed_instance_ids"


def test_edr_rejects_numeric_and_boolean_identity_arrays() -> None:
    for instance_ids in (np.arange(1), np.asarray([True])):
        metrics = _compute_metrics(
            "classification",
            np.asarray([1]),
            np.asarray([1]),
            instance_ids=instance_ids,
        )

        assert metrics["edr"] is None
        assert metrics["edr_valid"] is False
        assert metrics["edr_unavailable_reason"] == "malformed_instance_ids"


def test_collated_identity_boundary_preserves_canonical_string_sequences() -> None:
    values = batch_instance_id_values(
        {"instance_id": ["event-a", "event-b"]},
        2,
    )

    assert values == ("event-a", "event-b")


def test_collated_identity_boundary_rejects_mixed_values_before_inference() -> None:
    malformed_values = (
        ["event-a", 101],
        ["event-a", True],
        ["event-a", b"event-b"],
        ["event-a", None],
        ["event-a", ["nested"]],
        np.asarray(["event-a", 101], dtype=object),
    )

    for values in malformed_values:
        try:
            _ = batch_instance_id_values({"instance_id": values}, 2)
        except EventDetectionInputError as error:
            assert error.field == "instance_ids"
            assert error.reason == "nonblank string instance IDs required"
        else:
            raise AssertionError(f"mixed instance identities were accepted: {values!r}")


def test_edr_rejects_non_integer_prediction_and_target_labels() -> None:
    malformed = (
        np.asarray([1.9]),
        np.asarray([1.0]),
        np.asarray([True]),
        np.asarray([np.nan]),
        np.asarray([np.inf]),
        np.asarray(["1"]),
        np.asarray([1], dtype=object),
    )
    for field in ("predictions", "targets"):
        for values in malformed:
            predictions = values if field == "predictions" else np.asarray([1])
            targets = values if field == "targets" else np.asarray([1])
            try:
                _ = _compute_metrics(
                    "classification",
                    predictions,
                    targets,
                    instance_ids=np.asarray(["event-a"]),
                )
            except EventDetectionInputError as error:
                assert error.field == field
                assert error.reason == "integer class labels required"
            else:
                raise AssertionError(f"malformed {field} labels were accepted")


def test_edr_is_unavailable_when_no_non_normal_events_exist() -> None:
    metrics = _classification_metrics([0, 1], [0, 0], ["normal-a", "normal-b"])

    assert metrics["edr"] is None
    assert metrics["edr_valid"] is False
    assert metrics["edr_event_count"] == 0
    assert metrics["edr_detected_event_count"] == 0
    assert metrics["edr_unavailable_reason"] == "no_eligible_non_normal_events"


def test_class_detection_rate_is_separate_and_counted_without_ids() -> None:
    metrics = _classification_metrics([0, 0, 2, 2], [0, 1, 2, 2], None)

    assert metrics["edr"] is None
    assert math.isclose(_metric_float(metrics, "class_detection_rate"), 2 / 3)
    assert metrics["class_detection_rate_valid"] is True
    assert metrics["class_detection_rate_expected_class_count"] == 4
    assert metrics["class_detection_rate_eligible_class_count"] == 3
    assert metrics["class_detection_rate_detected_class_count"] == 2
    assert metrics["class_detection_rate_unavailable_reason"] is None


def test_event_detection_empty_registry_result_is_fully_nullable() -> None:
    metrics = _compute_metrics(
        "classification",
        np.asarray([], dtype=np.int64),
        np.asarray([], dtype=np.int64),
        class_labels=(0, 1, 2),
        instance_ids=np.asarray([], dtype=np.str_),
    )

    for name in ("f1_macro", "f1_weighted", "accuracy", "auc_pr"):
        assert metrics[name] is None
        assert metrics[f"{name}_valid"] is False
        assert metrics[f"{name}_unavailable_reason"] == "no_observations"
    assert metrics["edr"] is None
    assert metrics["edr_valid"] is False
    assert metrics["edr_event_count"] == 0
    assert metrics["edr_detected_event_count"] == 0
    assert metrics["edr_unavailable_reason"] == "no_eligible_non_normal_events"
    assert metrics["class_detection_rate"] is None
    assert metrics["class_detection_rate_valid"] is False
    assert metrics["class_detection_rate_expected_class_count"] == 3
    assert metrics["class_detection_rate_eligible_class_count"] == 0
    assert metrics["class_detection_rate_detected_class_count"] == 0
    assert metrics["class_detection_rate_unavailable_reason"] == "no_eligible_classes"
    _ = json.dumps(metrics, allow_nan=False)


def test_edr_family_round_trips_through_strict_json() -> None:
    metrics = _classification_metrics([0, 0], [0, 1], None)

    encoded = json.dumps(metrics, allow_nan=False)
    decoded_value = parse_json_value(encoded)
    assert is_json_object(decoded_value)
    decoded = decoded_value

    assert decoded["edr"] is None
    assert decoded["edr_unavailable_reason"] == "missing_instance_ids"
