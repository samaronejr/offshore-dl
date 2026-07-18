"""Contract tests for scalar cross-validation fold aggregation."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import TypeAlias

import numpy as np
import pytest

Jsonish: TypeAlias = (
    str | int | float | bool | None | list["Jsonish"] | dict[str, "Jsonish"]
)


def _aggregation_contract() -> ModuleType:
    try:
        return importlib.import_module("offshore_dl.evaluation.aggregation")
    except ModuleNotFoundError as error:
        pytest.fail(
            "Todo 2 aggregation contract module is absent",
            pytrace=False,
        )
        raise AssertionError from error


def _cv_aggregate() -> dict[str, Jsonish]:
    return {
        "cv_aggregate_schema_version": 2,
        "cv_dispersion_definition": {
            "statistic": "population_standard_deviation",
            "ddof": 0,
            "unit": "fold_scores",
            "interpretation": "descriptive fold dispersion; not a confidence interval",
        },
        "f1_macro_mean": 0.75,
        "f1_macro_std": 0.05,
        "f1_macro_valid_count": 2,
        "f1_macro_invalid_count": 0,
        "f1_macro_missing_count": 0,
        "f1_macro_expected_count": 2,
        "f1_macro_coverage": 1.0,
        "f1_macro_std_valid": True,
        "f1_macro_unavailable_reason": None,
    }


def test_fold_aggregation_contract_emits_flat_complete_metric_family() -> None:
    contract = _aggregation_contract()
    folds = [
        {"metrics": {"f1_macro": 0.4}},
        {"metrics": {"f1_macro": np.float64(0.6)}},
    ]

    aggregate = contract.aggregate_scalar_fold_metrics(folds)

    assert aggregate == {
        "cv_aggregate_schema_version": 2,
        "cv_dispersion_definition": {
            "statistic": "population_standard_deviation",
            "ddof": 0,
            "unit": "fold_scores",
            "interpretation": "descriptive fold dispersion; not a confidence interval",
        },
        "f1_macro_mean": 0.5,
        "f1_macro_std": pytest.approx(0.1),
        "f1_macro_valid_count": 2,
        "f1_macro_invalid_count": 0,
        "f1_macro_missing_count": 0,
        "f1_macro_expected_count": 2,
        "f1_macro_coverage": 1.0,
        "f1_macro_std_valid": True,
        "f1_macro_unavailable_reason": None,
    }


def test_fold_aggregation_contract_counts_missing_invalid_and_single_value() -> None:
    contract = _aggregation_contract()
    folds = [
        {"metrics": {}},
        {"metrics": {"rmse": np.nan}},
        {"metrics": {"rmse": 2}},
    ]

    aggregate = contract.aggregate_scalar_fold_metrics(folds)

    assert aggregate["rmse_mean"] == 2.0
    assert aggregate["rmse_std"] is None
    assert aggregate["rmse_valid_count"] == 1
    assert aggregate["rmse_invalid_count"] == 1
    assert aggregate["rmse_missing_count"] == 1
    assert aggregate["rmse_expected_count"] == 3
    assert aggregate["rmse_coverage"] == pytest.approx(1 / 3)
    assert aggregate["rmse_std_valid"] is False
    assert aggregate["rmse_unavailable_reason"] == (
        "insufficient_valid_folds_for_dispersion"
    )


def test_fold_aggregation_contract_discovers_metric_after_first_fold() -> None:
    contract = _aggregation_contract()
    folds = [{"metrics": {}}, {"metrics": {"mae": 3.0}}]

    aggregate = contract.aggregate_scalar_fold_metrics(folds)

    assert aggregate["mae_mean"] == 3.0
    assert aggregate["mae_missing_count"] == 1


def test_fold_aggregation_contract_excludes_boolean_only_metric() -> None:
    contract = _aggregation_contract()
    folds = [
        {"metrics": {"enabled": True}},
        {"metrics": {"enabled": False}},
    ]

    aggregate = contract.aggregate_scalar_fold_metrics(folds)

    assert "enabled_mean" not in aggregate


def test_fold_aggregation_contract_orders_metric_families_deterministically() -> None:
    contract = _aggregation_contract()
    folds = [{"metrics": {"zeta": 1.0, "alpha": 2.0}}]

    aggregate = contract.aggregate_scalar_fold_metrics(folds)
    keys = list(aggregate)

    assert keys.index("alpha_mean") < keys.index("zeta_mean")


@pytest.mark.parametrize(
    "version",
    [2.0, True],
    ids=["float", "boolean"],
)
def test_cv_aggregate_schema_version_requires_actual_integer(
    version: float | bool,
) -> None:
    contract = _aggregation_contract()
    aggregate = _cv_aggregate()
    aggregate["cv_aggregate_schema_version"] = version

    with pytest.raises(contract.AggregationContractError):
        contract.parse_cv_aggregate(aggregate)


@pytest.mark.parametrize(
    "ddof",
    [False, 0.0],
    ids=["boolean", "float"],
)
def test_cv_dispersion_ddof_requires_actual_integer(ddof: float | bool) -> None:
    contract = _aggregation_contract()
    aggregate = _cv_aggregate()
    dispersion = aggregate["cv_dispersion_definition"]
    assert isinstance(dispersion, dict)
    dispersion["ddof"] = ddof

    with pytest.raises(contract.AggregationContractError):
        contract.parse_cv_aggregate(aggregate)
