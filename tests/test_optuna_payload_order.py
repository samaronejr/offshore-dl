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
from offshore_dl.training.optuna_objective_metric import (
    AggregateObjectiveInput,
    ObjectiveMetricUnavailable,
    aggregate_objective_snapshot,
    declared_objective_value,
)
from offshore_dl.training.optuna_trial_metrics import trial_metric_summaries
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


def _source(
    aggregate: CvAggregate,
    provenance: JsonValue | None = None,
) -> AggregateObjectiveInput:
    metric_provenance = (
        build_cv_metric_provenance(
            [{"metrics": {"mae": 1.0}}],
            "mae",
        )
        if provenance is None
        else provenance
    )
    return AggregateObjectiveInput(aggregate, 1, 1, metric_provenance)


def _resolved_value(
    aggregate: CvAggregate,
) -> tuple[float, CvAggregate, tuple[str, ...]]:
    snapshot = aggregate_objective_snapshot(_source(aggregate), "mae")
    value = declared_objective_value("mae", snapshot.aggregate, snapshot.coverage)
    return value, snapshot.aggregate, snapshot.unavailable_metric_fields


def _install_runner(
    monkeypatch: pytest.MonkeyPatch,
    aggregate: CvAggregate,
    provenance: JsonValue | None = None,
) -> None:
    result: ObjectiveRunResult = {
        "aggregate": aggregate,
        "planned_fold_count": 1,
        "observed_fold_count": 1,
        "cv_metric_provenance": build_cv_metric_provenance(
            [{"metrics": {"mae": 1.0}}],
            "mae",
        ),
    }
    if isinstance(provenance, dict):
        result["cv_metric_provenance"] = provenance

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


_TWO_ORDERS = tuple(permutations(("mae", "rmse")))
_MALFORMED_MEANS: tuple[tuple[JsonValue, str], ...] = (
    ("not-a-number", "invalid_metric"),
    ({"nested": 1}, "nested_metric_payload"),
)
_UNAVAILABLE_SECONDARY: tuple[JsonValue, ...] = (10**400, float("nan"), float("inf"))
_MALFORMED_SECONDARY: tuple[tuple[dict[str, JsonValue], str, str], ...] = (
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


@pytest.mark.parametrize("order", _TWO_ORDERS)
def test_huge_declared_mean_with_valid_sibling_is_unavailable_in_every_order(
    order: tuple[str, ...],
) -> None:
    # Given: only the declared MAE mean is unrepresentable.
    aggregate = _ordered_aggregate(order, {"mae": 10**400, "rmse": 2.0})

    # When: the shared boundary resolves the declared objective.
    with pytest.raises(ObjectiveMetricUnavailable):
        _ = aggregate_objective_snapshot(_source(aggregate), "mae")


@pytest.mark.parametrize("order", _TWO_ORDERS)
@pytest.mark.parametrize(("bad_mean", "code"), _MALFORMED_MEANS)
def test_malformed_sibling_dominates_huge_primary_in_every_order(
    order: tuple[str, ...],
    bad_mean: JsonValue,
    code: str,
) -> None:
    # Given: an unavailable primary is paired with a malformed sibling mean.
    aggregate = _ordered_aggregate(order, {"mae": 10**400, "rmse": bad_mean})

    # When: the payload-wide structural phase inspects the aggregate.
    with pytest.raises(AggregationContractError) as raised:
        _ = aggregate_objective_snapshot(_source(aggregate), "mae")

    # Then: mapping order cannot change the typed structural failure.
    assert (raised.value.code, raised.value.field) == (code, "rmse_mean")


@pytest.mark.parametrize("order", _TWO_ORDERS)
@pytest.mark.parametrize("secondary", _UNAVAILABLE_SECONDARY, ids=("huge", "nan", "inf"))
def test_unavailable_nonprimary_never_preempts_valid_declared_mean(
    order: tuple[str, ...],
    secondary: JsonValue,
) -> None:
    # Given: MAE is valid while an undeclared RMSE representation is unavailable.
    aggregate = _ordered_aggregate(order, {"mae": 0.25, "rmse": secondary})

    # When: the declared-only objective is resolved.
    value, parsed, unavailable_fields = _resolved_value(aggregate)

    # Then: MAE completes without a numeric substitute for unavailable RMSE.
    assert value == 0.25
    assert parsed.get("rmse_mean") is None
    assert unavailable_fields == ("rmse_mean",)


@pytest.mark.parametrize("order", _TWO_ORDERS)
@pytest.mark.parametrize(("mutations", "code", "field"), _MALFORMED_SECONDARY)
def test_every_malformed_secondary_shape_fails_independent_of_order(
    order: tuple[str, ...],
    mutations: dict[str, JsonValue],
    code: str,
    field: str,
) -> None:
    # Given: a valid declared MAE is paired with malformed RMSE structure.
    aggregate = _ordered_aggregate(order, {"mae": 0.25, "rmse": 2.0}, mutations)

    # When: the shared payload boundary parses all families.
    with pytest.raises(AggregationContractError) as raised:
        _ = aggregate_objective_snapshot(_source(aggregate), "mae")

    # Then: the same structural code and field win in every order.
    assert (raised.value.code, raised.value.field) == (code, field)


@pytest.mark.parametrize(
    "order",
    tuple(permutations(("rmse", "f1_macro", "val_loss"))),
)
def test_multiple_malformed_families_select_one_deterministic_error(
    order: tuple[str, ...],
) -> None:
    # Given: three family means are independently malformed.
    aggregate = _ordered_aggregate(
        order,
        {"rmse": "bad", "f1_macro": {"nested": 1}, "val_loss": True},
    )

    # When: structural validation considers the entire payload.
    with pytest.raises(AggregationContractError) as raised:
        _ = aggregate_objective_snapshot(_source(aggregate), "mae")

    # Then: sorted family/field precedence is stable across permutations.
    assert (raised.value.code, raised.value.field) == (
        "nested_metric_payload",
        "f1_macro_mean",
    )


@pytest.mark.parametrize("order", _TWO_ORDERS)
@pytest.mark.parametrize(
    "provenance",
    (
        {
            "cv_metric_provenance_schema_version": 1,
            "status": "invalid",
            "reason_code": "bad_definition",
            "reason_field": "mase_denominator_source",
            "reason_detail": "inconsistent folds",
            "planned_fold_count": 1,
            "observed_fold_count": 1,
            "aggregate_stage": "invalid_provenance",
            "consistent_across_folds": False,
        },
        {"cv_metric_provenance_schema_version": 1},
    ),
    ids=("invalid", "malformed"),
)
def test_provenance_structure_dominates_huge_primary_in_every_order(
    order: tuple[str, ...],
    provenance: dict[str, JsonValue],
) -> None:
    # Given: a huge primary is paired with invalid or malformed provenance.
    aggregate = _ordered_aggregate(order, {"mae": 10**400, "rmse": 2.0})

    # When: the objective snapshot validates its complete structural context.
    with pytest.raises(MetricProvenanceContractError):
        _ = aggregate_objective_snapshot(_source(aggregate, provenance), "mae")


@pytest.mark.parametrize("order", _TWO_ORDERS)
@pytest.mark.parametrize("secondary", _UNAVAILABLE_SECONDARY, ids=("huge", "nan", "inf"))
def test_sqlite_complete_ignores_unavailable_nonprimary_without_storing_number(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    order: tuple[str, ...],
    secondary: JsonValue,
) -> None:
    # Given: a fresh study receives valid MAE and unavailable undeclared RMSE.
    aggregate = _ordered_aggregate(order, {"mae": 0.25, "rmse": secondary})
    _install_runner(monkeypatch, aggregate)
    study = optuna.create_study(
        direction="minimize",
        storage=f"sqlite:///{tmp_path / f'{order[0]}-{type(secondary).__name__}.db'}",
    )

    # When: the real aggregate-only objective runs.
    study.optimize(_objective(), n_trials=1)

    # Then: persisted state ranks MAE only and remains strict JSON.
    trial = study.trials[0]
    stored = trial_metric_summaries(study)[0].get("cv_aggregate")
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert trial.state is optuna.trial.TrialState.COMPLETE
    assert trial.value == 0.25
    assert trial.intermediate_values == {}
    assert isinstance(stored, dict) and stored.get("rmse_mean") is None
    assert trial.user_attrs["cv_metric_names"] == ["mae"]


@pytest.mark.parametrize("order", _TWO_ORDERS)
@pytest.mark.parametrize(("bad_mean", "code"), _MALFORMED_MEANS)
def test_sqlite_malformed_sibling_is_fail_in_every_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    order: tuple[str, ...],
    bad_mean: JsonValue,
    code: str,
) -> None:
    # Given: a fresh study receives huge MAE plus malformed RMSE.
    aggregate = _ordered_aggregate(order, {"mae": 10**400, "rmse": bad_mean})
    _install_runner(monkeypatch, aggregate)
    study = optuna.create_study(
        direction="minimize",
        storage=f"sqlite:///{tmp_path / f'{order[0]}-{code}.db'}",
    )

    # When: the real objective crosses the structural boundary.
    with pytest.raises(AggregationContractError) as raised:
        study.optimize(_objective(), n_trials=1)

    # Then: Optuna records ordinary FAIL with deterministic identity.
    trial = study.trials[0]
    assert (raised.value.code, raised.value.field) == (code, "rmse_mean")
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.value is None
    assert trial.intermediate_values == {}
