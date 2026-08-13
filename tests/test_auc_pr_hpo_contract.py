from __future__ import annotations

import optuna
import pytest

from offshore_dl.evaluation.aggregation import (
    FoldResult,
    aggregate_scalar_fold_metrics,
    read_cv_metric,
    read_direct_metric,
)
from offshore_dl.training.optuna_objective_metric import (
    AggregateObjectiveInput,
    ObjectiveMetricCoverage,
    aggregate_objective_snapshot,
    declared_objective_value,
)
from offshore_dl.training.optuna_trial_metrics import (
    AggregateStage,
    TrialMetricContext,
    aggregate_cv_fold_metrics,
    store_trial_metric_snapshot,
)
from offshore_dl.training.trial_metric_provenance import (
    MetricProvenanceContractError,
    build_cv_metric_provenance,
)
from tests.fkmad_canonical_fixtures import canonical_cv, canonical_hpo_result


def test_incomplete_canonical_fixture_auc_pr_stays_unavailable() -> None:
    aggregate = canonical_cv({"auc_pr": (0.4, 0.6)})
    result = canonical_hpo_result(
        "f1_macro",
        trial_values=(0.7, 0.8),
        final_cv_values=(0.7, 0.8),
        best_params={"learning_rate": 0.1},
        test_metrics={"auc_pr": 0.5},
        n_train=8,
        n_test=2,
    )

    assert aggregate["auc_pr_mean"] is None
    assert aggregate["auc_pr_valid_count"] == 0
    assert aggregate["auc_pr_coverage"] == 0.0
    assert aggregate["auc_pr_valid_mean"] is None
    assert aggregate["auc_pr_valid_valid_count"] == 0
    test_metrics = result["test_metrics"]
    assert isinstance(test_metrics, dict)
    assert test_metrics["auc_pr"] is None
    assert test_metrics["auc_pr_valid"] is False
    assert test_metrics["auc_pr_expected_class_count"] is None
    assert test_metrics["auc_pr_valid_class_count"] is None
    assert test_metrics["auc_pr_coverage"] is None
    assert test_metrics["auc_pr_unavailable_reason"] == (
        "incomplete_fixture_contract"
    )


def test_false_valid_auc_pr_folds_are_unavailable_to_objective_resolution() -> None:
    folds: list[FoldResult] = [
        {
            "metrics": {
                "auc_pr": value,
                "auc_pr_valid": False,
                "auc_pr_unavailable_reason": "eligible_score_columns_missing",
            }
        }
        for value in (0.8, 0.8)
    ]

    aggregate = aggregate_cv_fold_metrics(folds)

    assert aggregate["auc_pr_mean"] is None
    assert aggregate["auc_pr_valid_count"] == 0
    assert aggregate["auc_pr_invalid_count"] == 2
    with pytest.raises(optuna.TrialPruned):
        _ = declared_objective_value(
            "auc_pr",
            aggregate,
            ObjectiveMetricCoverage(2, 2, True),
        )


def test_auc_pr_without_validity_flags_is_unavailable_to_objective_resolution() -> None:
    folds: list[FoldResult] = [
        {"metrics": {"auc_pr": value}}
        for value in (0.8, 0.8)
    ]

    aggregate = aggregate_cv_fold_metrics(folds)

    assert aggregate["auc_pr_mean"] is None
    assert aggregate["auc_pr_valid_count"] == 0
    assert aggregate["auc_pr_invalid_count"] == 2
    with pytest.raises(optuna.TrialPruned):
        _ = declared_objective_value(
            "auc_pr",
            aggregate,
            ObjectiveMetricCoverage(2, 2, True),
        )


def test_true_valid_zero_auc_pr_remains_a_rankable_objective() -> None:
    folds: list[FoldResult] = [
        {
            "metrics": {
                "auc_pr": 0.0,
                "auc_pr_valid": True,
                "auc_pr_unavailable_reason": None,
            }
        },
        {
            "metrics": {
                "auc_pr": 0.0,
                "auc_pr_valid": True,
                "auc_pr_unavailable_reason": None,
            }
        },
    ]

    aggregate = aggregate_cv_fold_metrics(folds)
    value = declared_objective_value(
        "auc_pr",
        aggregate,
        ObjectiveMetricCoverage(2, 2, True),
    )

    assert value == 0.0


def test_aggregate_only_auc_pr_requires_per_fold_validity_provenance() -> None:
    folds: list[FoldResult] = [
        {"metrics": {"auc_pr": value}}
        for value in (0.8, 0.6)
    ]
    aggregate = aggregate_scalar_fold_metrics(folds)

    with pytest.raises(MetricProvenanceContractError, match="missing_provenance"):
        _ = aggregate_objective_snapshot(
            AggregateObjectiveInput(aggregate, 2, 2, None),
            "auc_pr",
        )


def test_generic_auc_pr_reader_rejects_missing_fold_validity() -> None:
    folds: list[FoldResult] = [
        {"metrics": {"auc_pr": value}}
        for value in (0.8, 0.6)
    ]

    aggregate = aggregate_scalar_fold_metrics(folds)
    metric = read_cv_metric(aggregate, "auc_pr", observed_fold_count=2)

    assert aggregate["auc_pr_mean"] is None
    assert metric.available is False
    assert metric.value is None
    assert metric.unavailable_reason == "auc_pr_validity:missing_fold_values:2"


def test_declared_auc_pr_objective_rejects_missing_fold_validity() -> None:
    folds: list[FoldResult] = [
        {"metrics": {"auc_pr": value}}
        for value in (0.8, 0.6)
    ]
    aggregate = aggregate_scalar_fold_metrics(folds)

    with pytest.raises(optuna.TrialPruned, match="auc_pr_validity"):
        _ = declared_objective_value(
            "auc_pr",
            aggregate,
            ObjectiveMetricCoverage(2, 2, True),
        )


def test_direct_auc_pr_reader_requires_validity_without_caller_opt_in() -> None:
    metric = read_direct_metric({"auc_pr": 0.91}, "auc_pr")

    assert metric.available is False
    assert metric.unavailable_reason == "missing_validity_flag"


def test_aggregate_only_auc_pr_rejects_false_validity_provenance() -> None:
    folds: list[FoldResult] = [
        {"metrics": {"auc_pr": 0.8, "auc_pr_valid": False}},
        {"metrics": {"auc_pr": 0.6, "auc_pr_valid": False}},
    ]
    aggregate = aggregate_scalar_fold_metrics(folds, metric_names=("auc_pr",))
    provenance = build_cv_metric_provenance(folds, "auc_pr")

    with pytest.raises(MetricProvenanceContractError, match="auc_pr_valid"):
        _ = aggregate_objective_snapshot(
            AggregateObjectiveInput(aggregate, 2, 2, provenance),
            "auc_pr",
        )


def test_aggregate_only_true_valid_zero_auc_pr_remains_rankable() -> None:
    folds: list[FoldResult] = [
        {"metrics": {"auc_pr": 0.0, "auc_pr_valid": True}},
        {"metrics": {"auc_pr": 0.0, "auc_pr_valid": True}},
    ]
    aggregate = aggregate_scalar_fold_metrics(folds, metric_names=("auc_pr",))
    provenance = build_cv_metric_provenance(folds, "auc_pr")
    snapshot = aggregate_objective_snapshot(
        AggregateObjectiveInput(aggregate, 2, 2, provenance),
        "auc_pr",
    )

    assert declared_objective_value(
        "auc_pr",
        snapshot.aggregate,
        snapshot.coverage,
    ) == 0.0


def test_f1_hpo_snapshot_ignores_mixed_auxiliary_auc_pr_validity() -> None:
    folds: list[FoldResult] = [
        {
            "metrics": {
                "f1_macro": 0.5,
                "auc_pr": 0.8,
                "auc_pr_valid": True,
                "auc_pr_unavailable_reason": None,
            }
        },
        {
            "metrics": {
                "f1_macro": 0.6,
                "auc_pr": None,
                "auc_pr_valid": False,
                "auc_pr_unavailable_reason": "no_eligible_classes",
            }
        },
    ]
    trial = optuna.create_study(direction="maximize").ask()

    aggregate = store_trial_metric_snapshot(
        trial,
        folds,
        TrialMetricContext(
            primary_metric="f1_macro",
            planned_fold_count=2,
            aggregate_stage=AggregateStage.COMPLETE,
        ),
    )
    value = declared_objective_value(
        "f1_macro",
        aggregate,
        ObjectiveMetricCoverage(2, 2, True),
    )

    assert value == 0.55
    assert trial.user_attrs["aggregate_stage"] == "complete"
