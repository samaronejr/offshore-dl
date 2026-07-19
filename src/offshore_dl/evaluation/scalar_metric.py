"""JSON-safe scalar metric classification and overflow-resistant reduction."""

from __future__ import annotations

import math
import numbers
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias, final

import numpy as np

JsonPrimitive: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonPrimitive | list["JsonValue"] | dict[str, "JsonValue"]
MetricInputValue: TypeAlias = (
    JsonValue | numbers.Real | np.integer | np.floating | np.bool_
)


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


def classify_scalar_metric(value: MetricInputValue) -> ScalarMetric:
    """Classify a possible metric without leaking Real conversion overflow."""
    if isinstance(value, (bool, np.bool_)):
        return ScalarMetric(ScalarMetricKind.BOOLEAN)
    if not isinstance(value, (numbers.Real, np.integer, np.floating)):
        return ScalarMetric(ScalarMetricKind.NON_REAL)
    try:
        numeric = float(value)
    except OverflowError:
        return ScalarMetric(ScalarMetricKind.UNREPRESENTABLE)
    if math.isnan(numeric):
        return ScalarMetric(ScalarMetricKind.NAN)
    if math.isinf(numeric):
        return ScalarMetric(ScalarMetricKind.INFINITY)
    return ScalarMetric(ScalarMetricKind.FINITE, numeric)


def finite_json_float(value: MetricInputValue) -> float | None:
    """Normalize a finite non-boolean Real to a plain float."""
    classified = classify_scalar_metric(value)
    return classified.value if classified.kind is ScalarMetricKind.FINITE else None


def is_scalar_metric_candidate(value: MetricInputValue) -> bool:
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
