from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, TypeGuard, TypedDict, cast

import numpy as np
from numpy.typing import NDArray
from typing_extensions import override

NORMAL_CLASS_LABEL: Final = 0


class EventDetectionFields(TypedDict):
    edr: float | None
    edr_valid: bool
    edr_event_count: int | None
    edr_detected_event_count: int | None
    edr_unavailable_reason: str | None


class ClassDetectionFields(TypedDict):
    class_detection_rate: float | None
    class_detection_rate_valid: bool
    class_detection_rate_expected_class_count: int
    class_detection_rate_eligible_class_count: int
    class_detection_rate_detected_class_count: int
    class_detection_rate_unavailable_reason: str | None


@dataclass(frozen=True, slots=True)
class EventDetectionInputError(ValueError):
    field: str
    reason: str

    @override
    def __str__(self) -> str:
        return f"{self.field}: {self.reason}"


def _unavailable_edr(
    reason: str,
    *,
    event_count: int | None = None,
    detected_count: int | None = None,
) -> EventDetectionFields:
    return {
        "edr": None,
        "edr_valid": False,
        "edr_event_count": event_count,
        "edr_detected_event_count": detected_count,
        "edr_unavailable_reason": reason,
    }


def _aligned_vector(
    values: NDArray[np.generic],
    field: str,
) -> NDArray[np.generic]:
    vector = np.asarray(values)
    if vector.ndim != 1:
        raise EventDetectionInputError(field, "one-dimensional values required")
    return vector


def _valid_identity(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _canonical_instance_id_items(
    values: tuple[object, ...],
) -> tuple[str, ...] | None:
    identities: list[str] = []
    for value in values:
        if not _valid_identity(value):
            return None
        identities.append(value)
    return tuple(identities)


def canonical_instance_id_values(
    values: NDArray[np.generic] | Sequence[object],
) -> tuple[str, ...] | None:
    if isinstance(values, np.ndarray):
        vector = _aligned_vector(values, "instance_ids")
        items = tuple(cast(object, vector[index]) for index in range(vector.size))
    else:
        if isinstance(values, (str, bytes)):
            raise EventDetectionInputError(
                "instance_ids",
                "one-dimensional values required",
            )
        items = tuple(values)
    return _canonical_instance_id_items(items)


def require_canonical_instance_id_values(
    values: NDArray[np.generic] | Sequence[object],
) -> tuple[str, ...]:
    canonical_values = canonical_instance_id_values(values)
    if canonical_values is None:
        raise EventDetectionInputError(
            "instance_ids",
            "nonblank string instance IDs required",
        )
    return canonical_values


def canonical_instance_id_array(
    values: NDArray[np.generic] | Sequence[object],
) -> NDArray[np.str_]:
    return np.asarray(require_canonical_instance_id_values(values), dtype=np.str_)


def _integer_vector(
    values: NDArray[np.generic],
    field: str,
) -> NDArray[np.int64]:
    vector = _aligned_vector(values, field)
    if vector.dtype.kind not in {"i", "u"}:
        raise EventDetectionInputError(field, "integer class labels required")
    if vector.dtype.kind == "u":
        unsigned_values = vector.astype(np.uint64, copy=False)
        if bool(
            np.any(unsigned_values > np.uint64(np.iinfo(np.int64).max))
        ):
            raise EventDetectionInputError(field, "integer class labels required")
    return vector.astype(np.int64, copy=False)


def canonical_class_label_array(
    values: NDArray[np.generic] | Sequence[object],
    field: str,
) -> NDArray[np.int64]:
    if isinstance(values, np.ndarray):
        return _integer_vector(values, field)
    if isinstance(values, (str, bytes)):
        raise EventDetectionInputError(field, "one-dimensional values required")
    items = tuple(values)
    for value in items:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value,
            (int, np.integer),
        ):
            raise EventDetectionInputError(field, "integer class labels required")
    return _integer_vector(np.asarray(items), field)


def _identity_vector(
    values: NDArray[np.generic],
) -> tuple[list[str], str | None]:
    vector = _aligned_vector(values, "instance_ids")
    raw_values = [cast(object, vector[index]) for index in range(vector.size)]
    if any(value is None for value in raw_values):
        return [], "partial_instance_ids"
    canonical_values = canonical_instance_id_values(vector)
    if canonical_values is None:
        return [], "malformed_instance_ids"
    return list(canonical_values), None


def event_detection_fields(
    predictions: NDArray[np.generic],
    targets: NDArray[np.generic],
    instance_ids: NDArray[np.generic] | None,
) -> EventDetectionFields:
    prediction_values = _integer_vector(predictions, "predictions")
    target_values = _integer_vector(targets, "targets")
    if prediction_values.size != target_values.size:
        raise EventDetectionInputError("predictions", "target count mismatch")
    if instance_ids is None:
        if target_values.size == 0:
            return _unavailable_edr(
                "no_eligible_non_normal_events",
                event_count=0,
                detected_count=0,
            )
        return _unavailable_edr("missing_instance_ids")

    identity_vector = _aligned_vector(instance_ids, "instance_ids")
    if identity_vector.size != target_values.size:
        raise EventDetectionInputError("instance_ids", "target count mismatch")
    identity_values, identity_error = _identity_vector(identity_vector)
    if identity_error is not None:
        return _unavailable_edr(identity_error)

    events: dict[tuple[str, int], bool] = {}
    for index, identity in enumerate(identity_values):
        prediction = int(cast(np.int64, prediction_values[index]))
        target = cast(np.int64, target_values[index])
        true_class = int(target)
        if true_class == NORMAL_CLASS_LABEL:
            continue
        event_key = (identity, true_class)
        events[event_key] = events.get(event_key, False) or prediction == true_class

    event_count = len(events)
    detected_count = sum(events.values())
    if event_count == 0:
        return _unavailable_edr(
            "no_eligible_non_normal_events",
            event_count=0,
            detected_count=0,
        )
    return {
        "edr": float(detected_count / event_count),
        "edr_valid": True,
        "edr_event_count": event_count,
        "edr_detected_event_count": detected_count,
        "edr_unavailable_reason": None,
    }


def class_detection_fields(
    predictions: NDArray[np.generic],
    targets: NDArray[np.generic],
    class_labels: tuple[int, ...],
) -> ClassDetectionFields:
    prediction_values = _integer_vector(predictions, "predictions")
    target_values = _integer_vector(targets, "targets")
    if prediction_values.size != target_values.size:
        raise EventDetectionInputError("predictions", "target count mismatch")

    eligible_classes: list[int] = []
    detected_count = 0
    for label in class_labels:
        label_mask = cast(NDArray[np.bool_], target_values == label)
        if not bool(np.any(label_mask)):
            continue
        eligible_classes.append(label)
        matching_predictions = cast(
            NDArray[np.bool_], prediction_values[label_mask] == label
        )
        detected_count += bool(np.any(matching_predictions))
    eligible_count = len(eligible_classes)
    if eligible_count == 0:
        return {
            "class_detection_rate": None,
            "class_detection_rate_valid": False,
            "class_detection_rate_expected_class_count": len(class_labels),
            "class_detection_rate_eligible_class_count": 0,
            "class_detection_rate_detected_class_count": 0,
            "class_detection_rate_unavailable_reason": "no_eligible_classes",
        }
    return {
        "class_detection_rate": float(detected_count / eligible_count),
        "class_detection_rate_valid": True,
        "class_detection_rate_expected_class_count": len(class_labels),
        "class_detection_rate_eligible_class_count": eligible_count,
        "class_detection_rate_detected_class_count": detected_count,
        "class_detection_rate_unavailable_reason": None,
    }
