"""JSON serialization helpers for experiment results."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TypeAlias, assert_never

import numpy as np
import torch

JsonPrimitive: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = (
    JsonPrimitive | list["JsonValue"] | dict[str, "JsonValue"]
)
SerializableInput: TypeAlias = (
    JsonValue
    | np.integer
    | np.floating
    | np.bool_
    | np.ndarray[tuple[int, ...], np.dtype[np.generic]]
    | torch.Tensor
    | list["SerializableInput"]
    | tuple["SerializableInput", ...]
    | dict[str, "SerializableInput"]
)


def _nest_array(values: Sequence[JsonValue], shape: tuple[int, ...]) -> JsonValue:
    if not shape:
        return values[0]
    width = math.prod(shape[1:])
    return [
        _nest_array(values[index * width : (index + 1) * width], shape[1:])
        for index in range(shape[0])
    ]


def _serialize_ndarray(
    value: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
) -> JsonValue:
    flat = value.reshape(-1)
    serialized: list[JsonValue] = []
    for index in range(flat.size):
        scalar = flat[index]
        match scalar:
            case np.bool_():
                serialized.append(bool(scalar))
            case np.integer():
                serialized.append(int(scalar))
            case np.floating():
                numeric = float(scalar)
                serialized.append(numeric if math.isfinite(numeric) else None)
            case np.str_():
                serialized.append(str(scalar))
            case bool() | str() | None:
                serialized.append(scalar)
            case int():
                serialized.append(scalar)
            case float():
                serialized.append(scalar if math.isfinite(scalar) else None)
            case list() | tuple() | dict() | np.ndarray():
                serialized.append(make_serializable(scalar))
            case _:
                serialized.append(None)
    return _nest_array(serialized, tuple(value.shape))


def make_serializable(value: SerializableInput) -> JsonValue:
    """Convert non-serializable types for JSON output.

    Recursively walks dicts/lists and converts NumPy/PyTorch types
    to native Python types.  Filters out ``"study"`` keys (Optuna
    study objects are not serializable).
    """
    match value:
        case dict():
            return {
                key: make_serializable(item)
                for key, item in value.items()
                if key != "study"
            }
        case list() | tuple():
            return [make_serializable(item) for item in value]
        case np.ndarray():
            return _serialize_ndarray(value)
        case torch.Tensor():
            return _serialize_ndarray(value.detach().cpu().numpy())
        case np.bool_():
            return bool(value)
        case bool() | str() | None:
            return value
        case np.integer():
            return int(value)
        case np.floating() | float():
            numeric = float(value)
            return numeric if math.isfinite(numeric) else None
        case int():
            return value
        case unreachable:
            assert_never(unreachable)
