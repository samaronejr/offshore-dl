"""Contract tests for scalar cross-validation fold aggregation."""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Mapping, Sequence
from decimal import Decimal
from fractions import Fraction
from types import ModuleType
from typing import TypeAlias

import numpy as np
import pytest

from offshore_dl.evaluation.aggregation import FoldResult, JsonValue
from offshore_dl.training import optuna_trial_metrics

Jsonish: TypeAlias = (
    str | int | float | bool | None | list["Jsonish"] | dict[str, "Jsonish"]
)
DISPERSION_INTERPRETATION = (
    "fold-score population dispersion; not standard error or confidence interval"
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
    return _aggregation_contract().aggregate_scalar_fold_metrics(
        [{"metrics": {"f1_macro": 0.7}}, {"metrics": {"f1_macro": 0.8}}]
    )


def test_fold_aggregation_contract_emits_flat_complete_metric_family() -> None:
    contract = _aggregation_contract()
    folds = [
        {"metrics": {"f1_macro": np.float64(0.4)}},
        {"metrics": {"f1_macro": Fraction(3, 5)}},
    ]

    aggregate = contract.aggregate_scalar_fold_metrics(folds)

    assert aggregate == {
        "cv_aggregate_schema_version": 2,
        "cv_dispersion_definition": {
            "statistic": "population_standard_deviation",
            "ddof": 0,
            "unit": "fold_scores",
            "interpretation": DISPERSION_INTERPRETATION,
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
        {"metrics": {"rmse": np.inf}},
        {"metrics": {"rmse": "unavailable"}},
        {"metrics": {"rmse": True}},
        {"metrics": {"rmse": 2}},
    ]

    aggregate = contract.aggregate_scalar_fold_metrics(folds)

    assert aggregate["rmse_mean"] == 2.0
    assert aggregate["rmse_std"] is None
    assert aggregate["rmse_valid_count"] == 1
    assert aggregate["rmse_invalid_count"] == 4
    assert aggregate["rmse_missing_count"] == 1
    assert aggregate["rmse_expected_count"] == 6
    assert aggregate["rmse_coverage"] == pytest.approx(1 / 6)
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


def test_fold_aggregation_contract_classifies_decimal_as_invalid() -> None:
    folds = [{"metrics": {"score": 1.0}}, {"metrics": {"score": Decimal("2")}}]

    aggregate = _aggregation_contract().aggregate_scalar_fold_metrics(folds)

    assert tuple(
        aggregate[f"score_{kind}_count"]
        for kind in ("valid", "invalid", "missing", "expected")
    ) == (1, 1, 0, 2)


@pytest.mark.parametrize(
    "values",
    [
        [True, False],
        [Decimal("1"), Decimal("2")],
        [Decimal("NaN"), Decimal("Infinity"), ModuleType("unsupported")],
    ],
    ids=["boolean", "decimal", "nonfinite-and-arbitrary"],
)
def test_fold_aggregation_contract_excludes_unsupported_only_metric(
    values: list[bool | Decimal | ModuleType],
) -> None:
    folds = [{"metrics": {"unsupported": value}} for value in values]

    aggregate = _aggregation_contract().aggregate_scalar_fold_metrics(folds)

    assert "unsupported_mean" not in aggregate


def test_fold_aggregation_contract_orders_metric_families_deterministically() -> None:
    contract = _aggregation_contract()
    folds = [{"metrics": {"zeta": 1.0, "alpha": 2.0}}]

    aggregate = contract.aggregate_scalar_fold_metrics(folds)
    keys = list(aggregate)

    assert keys.index("alpha_mean") < keys.index("zeta_mean")
    assert json.dumps(aggregate, allow_nan=False).encode() == json.dumps(
        contract.aggregate_scalar_fold_metrics(
            [{"metrics": {"alpha": 2.0, "zeta": 1.0}}]
        ),
        allow_nan=False,
    ).encode()


def test_fold_aggregation_contract_keeps_zero_fold_metadata_only() -> None:
    contract = _aggregation_contract()

    aggregate = contract.aggregate_scalar_fold_metrics([])

    assert list(aggregate) == [
        "cv_aggregate_schema_version",
        "cv_dispersion_definition",
    ]
    json.dumps(aggregate, allow_nan=False)


def test_fold_aggregation_contract_does_not_absorb_provenance_fields() -> None:
    contract = _aggregation_contract()
    folds = [
        {
            "fold_idx": 0,
            "planned_fold_count": 5,
            "metrics": {
                "score": 1.0,
                "class_labels": [0, 1],
                "confusion_matrix": [[1, 0], [0, 1]],
                "source": "held_out",
            },
        }
    ]

    aggregate = contract.aggregate_scalar_fold_metrics(folds)

    assert aggregate["score_expected_count"] == 1
    assert aggregate["score_std"] is None
    assert not any(
        field in key
        for key in aggregate
        for field in ("class_labels", "confusion_matrix", "source", "planned")
    )
    json.dumps(aggregate, allow_nan=False)


def test_optuna_partial_trial_preserves_full_aggregate_and_fold_counts() -> None:
    class FakeTrial:
        number: int = 7
        value: float | None = None
        params: Mapping[str, JsonValue] = {"lr": 0.01}
        state: optuna_trial_metrics.TrialStateWithName | optuna_trial_metrics.JsonPrimitive = "PRUNED"
        user_attrs: Mapping[str, optuna_trial_metrics.TrialAttributeValue]

        def __init__(self) -> None:
            self._user_attrs: dict[str, optuna_trial_metrics.TrialAttributeValue] = {"planned_fold_count": 5, "observed_fold_count": 1}
            self.user_attrs = self._user_attrs

        def set_user_attr(self, key: str, value: optuna_trial_metrics.TrialAttributeValue) -> None:
            self._user_attrs[key] = value

    contract = _aggregation_contract()
    aggregate = contract.aggregate_scalar_fold_metrics(
        [{"metrics": {"f1_macro": 0.75}}]
    )
    trial = FakeTrial()

    class FakeStudy:
        trials: Sequence[optuna_trial_metrics.TrialWithCvAttrsRead] = (trial,)

    optuna_trial_metrics.store_trial_cv_aggregate(trial, aggregate)
    summary = optuna_trial_metrics.trial_metric_summaries(FakeStudy())[0]

    assert "cv_aggregate" in summary
    assert trial.user_attrs["cv_aggregate"] == aggregate
    assert summary["cv_aggregate"] == aggregate
    assert summary.get("planned_fold_count") == 5
    assert summary.get("observed_fold_count") == 1
    assert summary["cv_aggregate"]["f1_macro_expected_count"] == 1
    assert summary["cv_aggregate"]["f1_macro_std"] is None
    json.dumps(summary, allow_nan=False)


def test_optuna_adapter_uses_explicit_scores_while_other_adapters_remain_stable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folds: list[FoldResult] = [
        {"metrics": {"mae": 1.0}},
        {"metrics": {"mae": 3.0, "late_metric": 2.0}},
    ]
    expected = json.dumps(
        _aggregation_contract().aggregate_scalar_fold_metrics(folds),
        allow_nan=False,
    ).encode()

    from offshore_dl.training.experiment import ExperimentRunner
    from offshore_dl.training.optuna_trial_metrics import aggregate_cv_fold_metrics
    from scripts.run_ganymede_lightgbm import _aggregate as lightgbm_aggregate
    from scripts.sweep_utils import aggregate as sweep_aggregate

    optuna_output = aggregate_cv_fold_metrics(folds)
    outputs = [
        ExperimentRunner._aggregate_folds([{"metrics": {"mae": 1.0}}, {"metrics": {"mae": 3.0, "late_metric": 2.0}}]),
        lightgbm_aggregate([{"fold_idx": 0, "metrics": {"mae": 1.0}, "n_train": 2, "n_val": 1}, {"fold_idx": 1, "metrics": {"mae": 3.0, "late_metric": 2.0}, "n_train": 2, "n_val": 1}]),
        sweep_aggregate([{"fold_idx": 0, "metrics": {"mae": 1.0}, "sample_indices": np.array([0])}, {"fold_idx": 1, "metrics": {"mae": 3.0, "late_metric": 2.0}, "sample_indices": np.array([1])}]),
    ]
    assert all(json.dumps(output, allow_nan=False).encode() == expected for output in outputs)
    assert optuna_output["mae_mean"] == 2.0
    assert optuna_output["mae_expected_count"] == 2
    assert "late_metric_mean" not in optuna_output

    evaluation_check = importlib.import_module("offshore_dl.evaluation.check")
    root_metrics = [fold["metrics"] for fold in folds]
    assert json.dumps(
        evaluation_check._aggregate_folds(root_metrics),
        allow_nan=False,
    ).encode() == expected

    patchtst_module = ModuleType("offshore_dl.models.patchtst")
    setattr(patchtst_module, "PatchTSTModel", type("PatchTSTModel", (), {}))
    monkeypatch.setitem(sys.modules, "offshore_dl.models.patchtst", patchtst_module)
    for module_name in (
        "scripts.run_production_cdf",
        "scripts.run_production_3w_features",
        "scripts.run_tirex_rf_folds",
        "scripts.run_tirex_rf_nested",
        "offshore_dl.models.mantis_wrapper",
        "offshore_dl.models.tirex_classifier",
    ):
        module = importlib.import_module(module_name)
        adapter = getattr(module, "aggregate_scalar_fold_metrics", None)
        assert callable(adapter), module_name
        assert json.dumps(adapter(folds), allow_nan=False).encode() == expected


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
