"""JSON-safe scalar metric classification and overflow-resistant reduction."""

from __future__ import annotations

import json
import math
import numbers
import statistics
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Protocol, TypeAlias, TypeGuard, final

import numpy as np

JsonPrimitive: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonPrimitive | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]
MetricPrimitive: TypeAlias = str | int | float | bool | None
MetricValue: TypeAlias = (
    MetricPrimitive | list["MetricValue"] | dict[str, "MetricValue"]
)
MetricPayload: TypeAlias = dict[str, MetricValue]


def metric_payload(values: Mapping[str, MetricValue]) -> MetricPayload:
    return dict(values)


class MetricJsonObjectError(ValueError):
    pass


MetricInputValue: TypeAlias = (
    JsonValue | numbers.Real | np.integer | np.floating | np.bool_
)
MetricContainerInput: TypeAlias = (
    MetricInputValue
    | Sequence["MetricContainerInput"]
    | Mapping[str, "MetricContainerInput"]
    | Mapping[Hashable, JsonValue]
)


class _JsonLoader(Protocol):
    def __call__(
        self,
        document: str,
        /,
        *,
        parse_constant: Callable[[str], None],
        object_pairs_hook: Callable[[list[tuple[str, JsonValue]]], JsonObject],
    ) -> JsonValue: ...


class _MetricJsonLoader(Protocol):
    def __call__(
        self,
        document: str,
        /,
        *,
        parse_constant: Callable[[str], None],
    ) -> JsonValue: ...


_json_loader: _JsonLoader = json.loads
_metric_json_loader: _MetricJsonLoader = json.loads


def is_json_value(value: MetricContainerInput) -> TypeGuard[JsonValue]:
    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, list):
        return all(is_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and is_json_value(item) for key, item in value.items()
        )
    return False


def is_json_object(value: MetricContainerInput) -> TypeGuard[JsonObject]:
    if not isinstance(value, dict):
        return False
    return all(
        isinstance(key, str) and is_json_value(item) for key, item in value.items()
    )


def parse_json_value(document: str) -> JsonValue:
    def reject_constant(constant: str) -> None:
        raise json.JSONDecodeError(
            f"non-finite JSON constant {constant!r}",
            document,
            0,
        )

    def reject_duplicate_members(
        pairs: list[tuple[str, JsonValue]],
    ) -> JsonObject:
        names: set[str] = set()
        for name, _value in pairs:
            if name in names:
                raise json.JSONDecodeError(
                    f"duplicate JSON object member {name!r}",
                    document,
                    0,
                )
            names.add(name)
        return dict(pairs)

    value = _json_loader(
        document,
        parse_constant=reject_constant,
        object_pairs_hook=reject_duplicate_members,
    )

    def require_finite(item: JsonValue) -> None:
        if isinstance(item, float) and not math.isfinite(item):
            raise json.JSONDecodeError("non-finite JSON number", document, 0)
        if isinstance(item, list):
            for child in item:
                require_finite(child)
        elif isinstance(item, dict):
            for child in item.values():
                require_finite(child)

    require_finite(value)
    return value


def json_values_equal(left: JsonValue, right: JsonValue) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            json_values_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_values_equal(item, right[index]) for index, item in enumerate(left)
        )
    return left == right


def parse_metric_json_object(document: str) -> JsonObject:
    """Normalize producer non-finite constants to null at the JSON boundary."""
    value = _metric_json_loader(document, parse_constant=lambda _constant: None)
    if not is_json_object(value):
        raise MetricJsonObjectError("metric payload must be a JSON object")
    return value


class ScalarMetricKind(Enum):
    FINITE = "finite"
    BOOLEAN = "boolean"
    NON_REAL = "non_real"
    NAN = "nan"
    INFINITY = "infinity"
    UNREPRESENTABLE = "unrepresentable"


@final
@dataclass(frozen=True, slots=True)
class ScalarMetric:
    kind: ScalarMetricKind
    value: float | None = None


@final
@dataclass(frozen=True, slots=True)
class ScalarMetricSummary:
    mean: float | None
    std: float | None
    unavailable_reason: str | None


def classify_scalar_metric(value: MetricContainerInput) -> ScalarMetric:
    """Classify a possible metric without leaking Real conversion overflow."""
    if isinstance(value, (bool, np.bool_)):
        return ScalarMetric(ScalarMetricKind.BOOLEAN)
    if not isinstance(value, (numbers.Real, np.integer, np.floating)):
        return ScalarMetric(ScalarMetricKind.NON_REAL)
    try:
        numeric = value.__float__()
    except OverflowError:
        return ScalarMetric(ScalarMetricKind.UNREPRESENTABLE)
    if math.isnan(numeric):
        return ScalarMetric(ScalarMetricKind.NAN)
    if math.isinf(numeric):
        return ScalarMetric(ScalarMetricKind.INFINITY)
    return ScalarMetric(ScalarMetricKind.FINITE, numeric)


def finite_json_float(value: MetricContainerInput) -> float | None:
    """Normalize a finite non-boolean Real to a plain float."""
    classified = classify_scalar_metric(value)
    return classified.value if classified.kind is ScalarMetricKind.FINITE else None


def is_scalar_metric_candidate(value: MetricContainerInput) -> bool:
    """Return whether a value belongs to the scalar Real metric domain."""
    kind = classify_scalar_metric(value).kind
    return kind not in {ScalarMetricKind.BOOLEAN, ScalarMetricKind.NON_REAL}


def stable_scalar_summary(values: Sequence[float]) -> ScalarMetricSummary:
    """Compute population mean/std without materializing overflowing sums or variance."""
    if not values:
        return ScalarMetricSummary(None, None, "no_valid_fold_values")
    mean = statistics.mean(values)
    if len(values) == 1:
        return ScalarMetricSummary(
            mean, None, "insufficient_valid_folds_for_dispersion"
        )
    return ScalarMetricSummary(mean, statistics.pstdev(values), None)
