from __future__ import annotations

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
    tensor_to_list = getattr(torch.Tensor, "tolist")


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
    tensor = torch.arange(4).reshape(2, 2)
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

    monkeypatch.setattr(TrackingArray, "tolist", tracked_array_tolist)
    monkeypatch.setattr(TrackingArray, "__getitem__", reject_array_getitem)
    monkeypatch.setattr(torch.Tensor, "tolist", tracked_tolist)
    monkeypatch.setattr(torch.Tensor, "__getitem__", reject_tensor_getitem)

    # When: both values cross the serializer boundary once.
    serializable = make_serializable({"array": array, "tensor": tensor})

    # Then: each bulk conversion occurs once and scalar indexing never occurs.
    assert serializable == {
        "array": [[0, 1], [2, 3]],
        "tensor": [[0, 1], [2, 3]],
    }
    assert (array.tolist_calls, array.getitem_calls) == (1, 0)
    assert tensor_calls == {"tolist": 1, "getitem": 0}
