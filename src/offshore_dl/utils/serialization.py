"""JSON serialization helpers for experiment results."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Callable, TypeAlias, TypeGuard, TypedDict

import numpy as np
import torch

if TYPE_CHECKING:
    from offshore_dl.data.feature_schema import FeatureSchema

JsonPrimitive: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonPrimitive | list["JsonValue"] | dict[str, "JsonValue"]
SerializableInput: TypeAlias = (
    JsonValue
    | np.integer
    | np.floating
    | np.bool_
    | np.ndarray[tuple[int, ...], np.dtype[np.generic]]
    | torch.Tensor
    | list["SerializableInput"]
    | tuple["SerializableInput", ...]
    | Mapping[str, "SerializableInput"]
)


class FeaturePredictionPayload(TypedDict):
    feature_schema_hash: str
    preprocessing_profile: str
    preprocessing_profile_version: int
    ordered_feature_names: list[str]
    predictions: JsonValue


def _is_mapping(value: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(value, Mapping)


def _is_sequence(value: object) -> TypeGuard[list[object] | tuple[object, ...]]:
    return isinstance(value, (list, tuple))


def _serialize_object(value: object) -> JsonValue:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return _serialize_object(value.item())
    if isinstance(value, np.ndarray):
        return _serialize_ndarray(value)
    if isinstance(value, torch.Tensor):
        return _serialize_tensor(value)

    if _is_mapping(value):
        return _serialize_mapping(value)

    if _is_sequence(value):
        return _serialize_sequence(value)

    raise TypeError(f"unsupported serializable value: {type(value).__name__}")


def _serialize_ndarray(
    value: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
) -> JsonValue:
    to_builtin: Callable[[], object] = value.tolist
    return _serialize_object(to_builtin())


def _serialize_tensor(value: torch.Tensor) -> JsonValue:
    to_builtin = value.tolist()
    if not isinstance(to_builtin, (bool, int, float, list)):
        raise TypeError(
            f"tensor converted to unsupported value: {type(to_builtin).__name__}"
        )
    return _serialize_object(to_builtin)


def _serialize_mapping(value: Mapping[object, object]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError("mapping keys must be strings")
        if key != "study":
            result[key] = _serialize_object(item)
    return result


def _serialize_sequence(value: list[object] | tuple[object, ...]) -> list[JsonValue]:
    return [_serialize_object(item) for item in value]


def make_serializable(value: object) -> JsonValue:
    """Convert a result payload to strict JSON values.

    Recursively converts NumPy/PyTorch values, rejects unsupported objects,
    and filters ``"study"`` keys (Optuna study objects are not serializable).
    """
    return _serialize_object(value)


def make_serializable_mapping(value: object) -> dict[str, JsonValue]:
    serialized = _serialize_object(value)
    if not isinstance(serialized, dict):
        raise TypeError("result payload must serialize to an object")
    return serialized


def serialize_feature_predictions(
    schema: FeatureSchema,
    predictions: SerializableInput,
) -> FeaturePredictionPayload:
    from offshore_dl.data.feature_schema import normalize_checkpoint_metadata

    _ = normalize_checkpoint_metadata(schema.checkpoint_metadata())
    payload: FeaturePredictionPayload = {
        "feature_schema_hash": schema.feature_schema_hash,
        "preprocessing_profile": schema.preprocessing_profile,
        "preprocessing_profile_version": schema.preprocessing_profile_version,
        "ordered_feature_names": list(schema.ordered_feature_names),
        "predictions": make_serializable(predictions),
    }
    _ = json.dumps(payload, allow_nan=False)
    return payload
