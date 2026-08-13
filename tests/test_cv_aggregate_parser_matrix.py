from __future__ import annotations

import math

import pytest

from offshore_dl.evaluation.aggregation import (
    AggregationContractError,
    CvAggregate,
    FoldResult,
    JsonValue,
    aggregate_scalar_fold_metrics,
    parse_cv_aggregate,
)


def _aggregate(values: list[float]) -> CvAggregate:
    folds: list[FoldResult] = [
        {"metrics": {"mae": value}} for value in values
    ]
    return aggregate_scalar_fold_metrics(folds)


@pytest.mark.parametrize(
    ("values", "mean", "std", "std_valid", "reason"),
    [
        ([math.nan], None, None, False, "no_valid_fold_values"),
        ([1.0], 1.0, None, False, "insufficient_valid_folds_for_dispersion"),
        ([1.0, 2.0], 1.5, 0.5, True, None),
    ],
    ids=["zero-valid", "singleton", "population"],
)
def test_parser_accepts_only_canonical_count_states(
    values: list[float],
    mean: float | None,
    std: float | None,
    std_valid: bool,
    reason: str | None,
) -> None:
    aggregate = _aggregate(values)

    parsed = parse_cv_aggregate(aggregate)

    assert parsed is not None
    assert parsed["mae_mean"] == mean
    assert parsed["mae_std"] == std
    assert parsed["mae_std_valid"] is std_valid
    assert parsed["mae_unavailable_reason"] == reason


@pytest.mark.parametrize(
    ("values", "mutations", "error_code"),
    [
        (
            [1.0, 2.0],
            {
                "mae_std": None,
                "mae_std_valid": False,
                "mae_unavailable_reason": "unrepresentable_fold_dispersion",
            },
            "inconsistent_std",
        ),
        (
            [math.nan],
            {"mae_unavailable_reason": "fabricated_no_values"},
            "invalid_unavailable_reason",
        ),
        (
            [1.0],
            {"mae_unavailable_reason": "fabricated_singleton"},
            "invalid_unavailable_reason",
        ),
        ([1.0, 2.0], {"mae_std": -0.5}, "negative_std"),
        (
            [math.nan],
            {
                "mae_std": 0.0,
                "mae_std_valid": True,
                "mae_unavailable_reason": None,
            },
            "inconsistent_std",
        ),
        (
            [1.0],
            {
                "mae_std": 0.0,
                "mae_std_valid": True,
                "mae_unavailable_reason": None,
            },
            "inconsistent_std",
        ),
        (
            [1.0, 2.0],
            {"mae_unavailable_reason": "fabricated_with_valid_std"},
            "invalid_unavailable_reason",
        ),
        (
            [1.0, 2.0],
            {
                "mae_std_valid": False,
                "mae_unavailable_reason": "fabricated_flag",
            },
            "inconsistent_std",
        ),
    ],
    ids=[
        "null-population-std",
        "wrong-empty-reason",
        "wrong-singleton-reason",
        "negative-std",
        "numeric-empty-std",
        "numeric-singleton-std",
        "reason-with-valid-std",
        "false-flag-with-numeric-std",
    ],
)
def test_parser_rejects_noncanonical_dispersion_states(
    values: list[float],
    mutations: dict[str, JsonValue],
    error_code: str,
) -> None:
    aggregate = _aggregate(values)
    aggregate.update(mutations)

    with pytest.raises(AggregationContractError) as raised:
        _ = parse_cv_aggregate(aggregate)

    assert raised.value.code == error_code


def test_parser_does_not_claim_to_recompute_std_without_raw_folds() -> None:
    aggregate = _aggregate([1.0, 2.0])
    aggregate["mae_std"] = 0.75

    parsed = parse_cv_aggregate(aggregate)

    assert parsed is not None
    assert parsed["mae_std"] == 0.75
