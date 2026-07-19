"""Extreme-value behavior for canonical scalar fold reduction."""

from __future__ import annotations

import json
import math
import random
import sys
from fractions import Fraction

import pytest

from offshore_dl.evaluation.aggregation import (
    FoldResult,
    aggregate_scalar_fold_metrics,
    parse_cv_aggregate,
)


def _exact_pair_population_std(left: float, right: float) -> float:
    distance = abs(Fraction.from_float(left) - Fraction.from_float(right))
    return float(distance / 2)


@pytest.mark.parametrize(
    ("values", "expected_mean", "expected_std", "reason"),
    [
        ([1.0, 2.0, 3.0], 2.0, math.sqrt(2.0 / 3.0), None),
        ([1e308, 1e308], 1e308, 0.0, None),
        ([-1e308, -1e308], -1e308, 0.0, None),
        ([1e308, -1e308], 0.0, 1e308, None),
        ([1e308], 1e308, None, "insufficient_valid_folds_for_dispersion"),
    ],
    ids=["ordinary", "huge-positive", "huge-negative", "mixed-sign", "singleton"],
)
def test_scalar_reduction_preserves_representable_statistics(
    values: list[float],
    expected_mean: float,
    expected_std: float | None,
    reason: str | None,
) -> None:
    folds: list[FoldResult] = [
        {"metrics": {"mae": value}} for value in values
    ]

    aggregate = aggregate_scalar_fold_metrics(folds)

    actual_mean = aggregate["mae_mean"]
    assert isinstance(actual_mean, float)
    assert math.isclose(actual_mean, expected_mean, rel_tol=1e-15)
    if expected_std is None:
        assert aggregate["mae_std"] is None
    else:
        actual_std = aggregate["mae_std"]
        assert isinstance(actual_std, float)
        assert math.isclose(actual_std, expected_std, rel_tol=1e-15)
    assert aggregate["mae_unavailable_reason"] == reason
    assert aggregate["mae_valid_count"] == len(values)
    assert aggregate["mae_invalid_count"] == 0
    assert aggregate["mae_missing_count"] == 0
    assert aggregate["mae_expected_count"] == len(values)
    assert aggregate["mae_coverage"] == 1.0
    assert parse_cv_aggregate(aggregate) == aggregate
    _ = json.dumps(aggregate, allow_nan=False)


def test_mixed_sign_extremes_have_finite_population_std() -> None:
    folds: list[FoldResult] = [
        {"metrics": {"mae": 1e308}},
        {"metrics": {"mae": -1e308}},
        {"metrics": {"mae": 0.0}},
    ]

    aggregate = aggregate_scalar_fold_metrics(folds)

    assert aggregate["mae_mean"] == 0.0
    std = aggregate["mae_std"]
    assert isinstance(std, float)
    assert math.isclose(std, math.sqrt(2.0 / 3.0) * 1e308, rel_tol=1e-15)
    assert aggregate["mae_std_valid"] is True
    assert aggregate["mae_unavailable_reason"] is None
    _ = json.dumps(aggregate, allow_nan=False)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (1e308, math.nextafter(1e308, math.inf)),
        (math.nextafter(sys.float_info.max, -math.inf), sys.float_info.max),
        (-1e308, math.nextafter(-1e308, -math.inf)),
        (-math.nextafter(sys.float_info.max, -math.inf), -sys.float_info.max),
    ],
    ids=["positive", "dbl-max", "negative", "negative-dbl-max"],
)
def test_adjacent_extreme_population_std_matches_exact_float_oracle(
    left: float,
    right: float,
) -> None:
    folds: list[FoldResult] = [
        {"metrics": {"mae": left}},
        {"metrics": {"mae": right}},
    ]

    aggregate = aggregate_scalar_fold_metrics(folds)

    assert aggregate["mae_std"] == _exact_pair_population_std(left, right)
    assert aggregate["mae_std_valid"] is True
    assert aggregate["mae_unavailable_reason"] is None


def test_fixed_seed_ulp_neighbor_scan_matches_exact_float_oracle() -> None:
    randomizer = random.Random(0x7A6)

    for _ in range(256):
        significand = randomizer.randrange(1 << 52, 1 << 53)
        exponent = randomizer.randrange(-1022, 1024)
        magnitude = math.ldexp(float(significand), exponent - 52)
        left = magnitude if randomizer.randrange(2) else -magnitude
        right = math.nextafter(left, 0.0)
        folds: list[FoldResult] = [
            {"metrics": {"mae": left}},
            {"metrics": {"mae": right}},
        ]

        aggregate = aggregate_scalar_fold_metrics(folds)

        assert aggregate["mae_std"] == _exact_pair_population_std(left, right)


def test_subnormal_population_std_remains_representable() -> None:
    minimum_subnormal = math.ulp(0.0)
    folds: list[FoldResult] = [
        {"metrics": {"mae": 0.0}},
        {"metrics": {"mae": minimum_subnormal}},
        {"metrics": {"mae": 2 * minimum_subnormal}},
    ]

    aggregate = aggregate_scalar_fold_metrics(folds)

    assert aggregate["mae_mean"] == minimum_subnormal
    assert aggregate["mae_std"] == minimum_subnormal
    assert aggregate["mae_std_valid"] is True
    assert aggregate["mae_unavailable_reason"] is None
