from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Never, Protocol, TypeAlias

import numpy as np
import pytest
import torch
from typing_extensions import override

from offshore_dl.utils.serialization import (
    JsonValue,
    SerializableInput,
    make_serializable,
)

ROOT = Path(__file__).resolve().parents[1]


SerializationProbeInput: TypeAlias = (
    SerializableInput | dict[str | int, str] | range
)


class _RuntimeSerializerProbe(Protocol):
    def __call__(self, value: SerializationProbeInput, /) -> JsonValue: ...


class _TensorToList(Protocol):
    def __call__(self, value: torch.Tensor, /) -> list[list[int]]: ...


if TYPE_CHECKING:
    serialize_at_runtime_boundary: _RuntimeSerializerProbe
    tensor_to_list: _TensorToList
else:
    serialize_at_runtime_boundary = make_serializable
    tensor_to_list = torch.Tensor.tolist


@pytest.mark.parametrize(
    "payload",
    ({1: "integer-key"}, {1: "integer-key", "1": "string-key"}),
    ids=("integer", "mixed-collision"),
)
def test_serializer_rejects_every_non_string_mapping_key(
    payload: dict[str | int, str],
) -> None:
    # Given: a mapping whose key cannot be represented uniquely in JSON.

    # When / Then: the public serializer rejects before JSON insertion/coercion.
    with pytest.raises(TypeError, match="mapping keys must be strings"):
        _ = serialize_at_runtime_boundary(payload)


def test_serializer_rejects_unadvertised_non_container_sequence() -> None:
    # Given: a Sequence implementation outside the public list/tuple contract.
    payload = range(3)

    # When / Then: runtime behavior remains strict and matches the narrowed type.
    with pytest.raises(TypeError, match="unsupported serializable value: range"):
        _ = serialize_at_runtime_boundary(payload)


def test_serializer_converts_ndarray_and_tensor_once_before_recursive_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: concrete arrays that record scalar indexing and tolist conversion.
    class TrackingArray(
        np.ndarray[tuple[int, int], np.dtype[np.int64]],
    ):
        tolist_calls: int = 0
        getitem_calls: int = 0

        @override
        def __array_finalize__(
            self,
            source: np.ndarray[tuple[int, ...], np.dtype[np.generic]] | None,
        ) -> None:
            self.tolist_calls = getattr(source, "tolist_calls", 0)
            self.getitem_calls = getattr(source, "getitem_calls", 0)

    original_array_tolist = TrackingArray.tolist

    def tracked_array_tolist(value: TrackingArray) -> list[list[int]]:
        value.tolist_calls += 1
        return original_array_tolist(value)

    def reject_array_getitem(
        value: TrackingArray,
        _key: int | tuple[int, ...],
    ) -> Never:
        value.getitem_calls += 1
        raise AssertionError("ndarray scalar indexing bypassed bulk conversion")

    array = np.arange(4).reshape(2, 2).view(TrackingArray)
    class TrackingTensor(torch.Tensor):
        pass

    tensor = torch.arange(4).reshape(2, 2).as_subclass(TrackingTensor)
    tensor_calls = {"tolist": 0, "getitem": 0}
    def tracked_tolist(value: torch.Tensor) -> list[list[int]]:
        tensor_calls["tolist"] += 1
        return tensor_to_list(value)

    def reject_tensor_getitem(
        _value: torch.Tensor,
        _key: int | tuple[int, ...],
    ) -> Never:
        tensor_calls["getitem"] += 1
        raise AssertionError("tensor scalar indexing bypassed bulk conversion")

    with monkeypatch.context() as tracking:
        tracking.setattr(TrackingArray, "tolist", tracked_array_tolist)
        tracking.setattr(TrackingArray, "__getitem__", reject_array_getitem)
        tracking.setattr(TrackingTensor, "tolist", tracked_tolist)
        tracking.setattr(TrackingTensor, "__getitem__", reject_tensor_getitem)

        # When: both values cross the serializer boundary once.
        serializable = make_serializable({"array": array, "tensor": tensor})

        # Then: each bulk conversion occurs once and scalar indexing never occurs.
        assert serializable == {
            "array": [[0, 1], [2, 3]],
            "tensor": [[0, 1], [2, 3]],
        }
        assert (array.tolist_calls, array.getitem_calls) == (1, 0)
        assert tensor_calls == {"tolist": 1, "getitem": 0}

    # Teardown must also preserve the native scalar packing used by fake backends.
    assert torch.tensor([torch.tensor(1.0), torch.tensor(2.0)]).tolist() == [1.0, 2.0]


def test_plain_serialization_never_imports_optional_ml_dependencies() -> None:
    source = """
import builtins
import sys

blocked = {"numpy", "torch"}
real_import = builtins.__import__

def reject_optional(name, *args, **kwargs):
    if name.partition(".")[0] in blocked:
        raise AssertionError(f"optional dependency imported: {name}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = reject_optional
from offshore_dl.utils.serialization import make_serializable

assert make_serializable({"plain": [1, 2.5, True, None], "study": object()}) == {
    "plain": [1, 2.5, True, None]
}
assert blocked.isdisjoint(sys.modules)
"""
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT))),
    }

    completed = subprocess.run(
        [sys.executable, "-c", source],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr


def test_loaded_numpy_and_torch_values_keep_the_existing_serialization_contract() -> None:
    payload = {
        "scalars": [np.int64(7), np.float64(float("nan")), np.bool_(True)],
        "array": np.array([[1.0, float("inf")]], dtype=np.float64),
        "tensor": torch.tensor([[2.0, 3.0]]),
        "nested": ({"value": np.float32(4.5)},),
    }

    assert make_serializable(payload) == {
        "scalars": [7, None, True],
        "array": [[1.0, None]],
        "tensor": [[2.0, 3.0]],
        "nested": [{"value": 4.5}],
    }
