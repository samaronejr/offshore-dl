from __future__ import annotations

import json
from collections.abc import Mapping
from itertools import permutations
from pathlib import Path

import optuna
import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.evaluation.aggregation import (
    AggregationContractError,
    CvAggregate,
    JsonValue,
    aggregate_scalar_fold_metrics,
)
from offshore_dl.training.optuna_objective import ObjectiveRunResult, OptunaObjective
from offshore_dl.training.trial_metric_provenance import (
    build_cv_metric_provenance,
    MetricProvenanceContractError,
)


class _NoPlannedCv:
    pass


def _ordered_aggregate(
    order: tuple[str, ...],
    means: Mapping[str, JsonValue],
    mutations: Mapping[str, JsonValue] | None = None,
) -> CvAggregate:
    aggregate = aggregate_scalar_fold_metrics([])
    for metric in order:
        family = aggregate_scalar_fold_metrics([{"metrics": {metric: 1.0}}])
        for key, value in family.items():
            if key.startswith(f"{metric}_"):
                aggregate[key] = means[metric] if key == f"{metric}_mean" else value
    aggregate.update(mutations or {})
    return aggregate


def _install_runner(
    monkeypatch: pytest.MonkeyPatch,
    result: ObjectiveRunResult,
) -> None:
    if "cv_metric_provenance" not in result:
        result["cv_metric_provenance"] = build_cv_metric_provenance(
            [{"metrics": {"mae": 1.0}}],
            "mae",
        )

    class AggregateRunner:
        def __init__(
            self,
            model_class: type,
            dataset: list[int],
            cv_strategy: _NoPlannedCv,
            cfg: DictConfig,
            model_kwargs: dict[str, JsonValue],
            forecasting_preprocessing_profile: str | None,
            classification_preprocessing_profile: str | None,
        ) -> None:
            del model_class, dataset, cv_strategy, cfg, model_kwargs
            del forecasting_preprocessing_profile, classification_preprocessing_profile

        def run(self, use_mlflow: bool = False) -> ObjectiveRunResult:
            del use_mlflow
            return result

    monkeypatch.setattr("offshore_dl.training.experiment.ExperimentRunner", AggregateRunner)


def _objective() -> OptunaObjective:
    return OptunaObjective(
        model_class=type("NoTrainingModel", (), {}),
        dataset=list(range(8)),
        cv_strategy=_NoPlannedCv(),
        base_cfg=OmegaConf.create({}),
        model_kwargs={"task": "forecasting"},
        primary_metric="mae",
    )


def _study(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    result: ObjectiveRunResult,
) -> optuna.Study:
    _install_runner(monkeypatch, result)
    study = optuna.create_study(direction="minimize", storage=f"sqlite:///{path}")
    study.optimize(_objective(), n_trials=1)
    return study


_ORDERS = tuple(permutations(("mae", "rmse")))
_STRUCTURAL_MUTATIONS: tuple[tuple[dict[str, JsonValue], str, str], ...] = (
    ({"rmse_mean": True}, "boolean_metric", "rmse_mean"),
    ({"rmse_mean": "bad"}, "invalid_metric", "rmse_mean"),
    ({"rmse_mean": {"nested": 1}}, "nested_metric_payload", "rmse_mean"),
    ({"rmse_valid_count": -1}, "invalid_count", "rmse_valid_count"),
    (
        {"rmse_std": 0.0, "rmse_std_valid": True, "rmse_unavailable_reason": None},
        "inconsistent_std",
        "rmse",
    ),
    ({"rmse_unavailable_reason": "fabricated"}, "invalid_unavailable_reason", "rmse"),
)


@pytest.mark.parametrize("order", _ORDERS)
def test_sqlite_huge_primary_with_valid_sibling_prunes_in_every_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    order: tuple[str, ...],
) -> None:
    # Given: every sibling is valid and only declared MAE is unrepresentable.
    aggregate = _ordered_aggregate(order, {"mae": 10**400, "rmse": 2.0})
    result: ObjectiveRunResult = {
        "aggregate": aggregate,
        "planned_fold_count": 1,
        "observed_fold_count": 1,
    }

    # When: a fresh SQLite study evaluates the aggregate-only outcome.
    study = _study(monkeypatch, tmp_path / "study.db", result)

    # Then: both family orders persist truthful PRUNED/null diagnostics.
    trial = study.trials[0]
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert trial.state is optuna.trial.TrialState.PRUNED
    assert trial.value is None
    assert trial.user_attrs["planned_fold_count"] == 1
    assert trial.user_attrs["observed_fold_count"] == 1


@pytest.mark.parametrize("order", _ORDERS)
@pytest.mark.parametrize(("mutations", "code", "field"), _STRUCTURAL_MUTATIONS)
def test_sqlite_structural_sibling_failure_is_order_independent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    order: tuple[str, ...],
    mutations: dict[str, JsonValue],
    code: str,
    field: str,
) -> None:
    # Given: valid MAE is paired with one malformed RMSE sibling field.
    aggregate = _ordered_aggregate(order, {"mae": 0.25, "rmse": 2.0}, mutations)
    result: ObjectiveRunResult = {
        "aggregate": aggregate,
        "planned_fold_count": 1,
        "observed_fold_count": 1,
    }
    _install_runner(monkeypatch, result)
    study = optuna.create_study(
        direction="minimize", storage=f"sqlite:///{tmp_path / 'study.db'}"
    )

    # When: the malformed payload crosses the real objective boundary.
    with pytest.raises(AggregationContractError) as raised:
        study.optimize(_objective(), n_trials=1)

    # Then: the same typed failure persists as FAIL/null for every order.
    trial = study.trials[0]
    assert (raised.value.code, raised.value.field) == (code, field)
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.value is None


@pytest.mark.parametrize(
    "order",
    tuple(permutations(("rmse", "f1_macro", "val_loss"))),
)
def test_sqlite_multiple_malformed_families_have_deterministic_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    order: tuple[str, ...],
) -> None:
    # Given: three malformed family means arrive in a bounded permutation.
    aggregate = _ordered_aggregate(
        order,
        {"rmse": "bad", "f1_macro": {"nested": 1}, "val_loss": True},
    )
    result: ObjectiveRunResult = {
        "aggregate": aggregate,
        "planned_fold_count": 1,
        "observed_fold_count": 1,
    }
    _install_runner(monkeypatch, result)
    study = optuna.create_study(
        direction="minimize", storage=f"sqlite:///{tmp_path / 'study.db'}"
    )

    # When: Optuna evaluates the structurally malformed payload.
    with pytest.raises(AggregationContractError) as raised:
        study.optimize(_objective(), n_trials=1)

    # Then: every permutation records the same first sorted error and FAIL state.
    assert (raised.value.code, raised.value.field) == (
        "nested_metric_payload",
        "f1_macro_mean",
    )
    assert study.trials[0].state is optuna.trial.TrialState.FAIL


def test_sqlite_all_valid_family_orders_persist_identical_objective_attrs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: two equivalent all-valid payloads differ only in family insertion order.
    results: list[ObjectiveRunResult] = [
        {
            "aggregate": _ordered_aggregate(order, {"mae": 0.25, "rmse": 2.0}),
            "planned_fold_count": 1,
            "observed_fold_count": 1,
        }
        for order in _ORDERS
    ]

    # When: independent SQLite studies evaluate each payload.
    trials = [
        _study(monkeypatch, tmp_path / f"study-{index}.db", result).trials[0]
        for index, result in enumerate(results)
    ]

    # Then: objective values and canonical user attrs are identical.
    assert [trial.state for trial in trials] == [optuna.trial.TrialState.COMPLETE] * 2
    assert [trial.value for trial in trials] == [0.25, 0.25]
    assert trials[0].user_attrs == trials[1].user_attrs


@pytest.mark.parametrize("order", _ORDERS)
@pytest.mark.parametrize("provenance", ("invalid", "malformed"))
def test_sqlite_provenance_failure_dominates_huge_primary_in_every_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    order: tuple[str, ...],
    provenance: str,
) -> None:
    # Given: huge MAE is paired with invalid or malformed provenance structure.
    envelope: dict[str, JsonValue] = {"cv_metric_provenance_schema_version": 1}
    if provenance == "invalid":
        envelope.update(
            {
                "status": "invalid",
                "reason_code": "bad_definition",
                "reason_field": "mase_denominator_source",
                "reason_detail": "inconsistent folds",
                "planned_fold_count": 1,
                "observed_fold_count": 1,
                "aggregate_stage": "invalid_provenance",
                "consistent_across_folds": False,
            }
        )
    result: ObjectiveRunResult = {
        "aggregate": _ordered_aggregate(order, {"mae": 10**400, "rmse": 2.0}),
        "planned_fold_count": 1,
        "observed_fold_count": 1,
        "cv_metric_provenance": envelope,
    }
    _install_runner(monkeypatch, result)
    study = optuna.create_study(
        direction="minimize", storage=f"sqlite:///{tmp_path / 'study.db'}"
    )

    # When: the complete structural context reaches the objective resolver.
    with pytest.raises(MetricProvenanceContractError):
        study.optimize(_objective(), n_trials=1)

    # Then: provenance remains an ordinary FAIL and cannot become PRUNED.
    assert study.trials[0].state is optuna.trial.TrialState.FAIL
    assert study.trials[0].value is None
