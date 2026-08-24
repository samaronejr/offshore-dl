"""JSON serialization helpers for experiment results."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, TypeAlias, TypedDict, TypeGuard

if TYPE_CHECKING:
    import numpy as np
    import torch

    from offshore_dl.data.feature_schema import FeatureSchema

JsonPrimitive: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonPrimitive | list["JsonValue"] | dict[str, "JsonValue"]
if TYPE_CHECKING:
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
else:
    SerializableInput: TypeAlias = object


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


def _loaded_types(module_name: str, type_names: tuple[str, ...]) -> tuple[type[object], ...]:
    module = sys.modules.get(module_name)
    if module is None:
        return ()
    candidates = (getattr(module, name, None) for name in type_names)
    return tuple(candidate for candidate in candidates if isinstance(candidate, type))


def _serialize_object(value: object) -> JsonValue:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    numpy_scalars = _loaded_types("numpy", ("integer", "floating", "bool_"))
    if numpy_scalars and isinstance(value, numpy_scalars):
        return _serialize_numpy_scalar(value)
    numpy_arrays = _loaded_types("numpy", ("ndarray",))
    if numpy_arrays and isinstance(value, numpy_arrays):
        return _serialize_ndarray(value)
    torch_tensors = _loaded_types("torch", ("Tensor",))
    if torch_tensors and isinstance(value, torch_tensors):
        return _serialize_tensor(value)

    if _is_mapping(value):
        return _serialize_mapping(value)

    if _is_sequence(value):
        return _serialize_sequence(value)

    raise TypeError(f"unsupported serializable value: {type(value).__name__}")


def _serialize_ndarray(
    value: object,
) -> JsonValue:
    to_builtin = getattr(value, "tolist", None)
    if not callable(to_builtin):
        raise TypeError("NumPy array has no callable tolist")
    return _serialize_object(to_builtin())


def _serialize_numpy_scalar(value: object) -> JsonValue:
    to_builtin = getattr(value, "item", None)
    if not callable(to_builtin):
        raise TypeError("NumPy scalar has no callable item")
    return _serialize_object(to_builtin())


def _serialize_tensor(value: object) -> JsonValue:
    to_list = getattr(value, "tolist", None)
    if not callable(to_list):
        raise TypeError("tensor has no callable tolist")
    to_builtin = to_list()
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
