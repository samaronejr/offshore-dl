from __future__ import annotations

import json
from collections.abc import Hashable, Mapping
from itertools import permutations
from pathlib import Path
from typing import TypeAlias, TypedDict

import optuna
import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.evaluation.aggregation import (
    AggregationContractError,
    CvAggregate,
    JsonValue,
    aggregate_scalar_fold_metrics,
    parse_cv_aggregate,
)
from offshore_dl.training.optuna_objective import ObjectiveRunResult, OptunaObjective
from offshore_dl.training.optuna_objective_metric import (
    AggregateObjectiveInput,
    aggregate_objective_snapshot,
)


class _NoPlannedCv:
    pass


class _MalformedRunResult(TypedDict):
    aggregate: Mapping[Hashable, JsonValue]
    planned_fold_count: int
    observed_fold_count: int


_RunResult: TypeAlias = ObjectiveRunResult | _MalformedRunResult
_FAMILY_ORDERS = tuple(permutations(("mae", "rmse")))


def _ordered_population(
    order: tuple[str, ...],
    mae_mean: JsonValue,
) -> CvAggregate:
    aggregate = aggregate_scalar_fold_metrics([])
    families = {
        "mae": aggregate_scalar_fold_metrics(
            [{"metrics": {"mae": 1.0}}, {"metrics": {"mae": 2.0}}]
        ),
        "rmse": aggregate_scalar_fold_metrics([{"metrics": {"rmse": 3.0}}]),
    }
    for metric in order:
        aggregate.update(
            (key, value)
            for key, value in families[metric].items()
            if key.startswith(f"{metric}_")
        )
    aggregate["mae_mean"] = mae_mean
    return aggregate


def _near_coverage() -> CvAggregate:
    aggregate = aggregate_scalar_fold_metrics(
        [{"metrics": {"mae": 1.0}}, {"metrics": {}}]
    )
    aggregate["mae_coverage"] = 0.5000000004
    return aggregate


def _mixed_keys(non_string_first: bool) -> Mapping[Hashable, JsonValue]:
    aggregate = aggregate_scalar_fold_metrics([{"metrics": {"mae": 1.0}}])
    malformed: dict[Hashable, JsonValue] = {}
    if non_string_first:
        malformed[7] = "unexpected"
    malformed.update(aggregate)
    if not non_string_first:
        malformed[7] = "unexpected"
    return malformed


def _install_runner(monkeypatch: pytest.MonkeyPatch, result: _RunResult) -> None:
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

        def run(self, use_mlflow: bool = False) -> _RunResult:
            del use_mlflow
            return result

    monkeypatch.setattr(
        "offshore_dl.training.experiment.ExperimentRunner", AggregateRunner
    )


def _objective() -> OptunaObjective:
    return OptunaObjective(
        model_class=type("NoTrainingModel", (), {}),
        dataset=list(range(8)),
        cv_strategy=_NoPlannedCv(),
        base_cfg=OmegaConf.create({}),
        model_kwargs={"task": "forecasting"},
        primary_metric="mae",
    )


def _sqlite_trial(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    result: _RunResult,
) -> tuple[optuna.Study, AggregationContractError]:
    _install_runner(monkeypatch, result)
    study = optuna.create_study(direction="minimize", storage=f"sqlite:///{path}")
    with pytest.raises(AggregationContractError) as raised:
        study.optimize(_objective(), n_trials=1)
    return study, raised.value


@pytest.mark.parametrize("order", _FAMILY_ORDERS)
@pytest.mark.parametrize("mae_mean", (1.5, 10**400), ids=("finite", "unavailable"))
def test_every_family_expected_count_must_match_observed_envelope(
    order: tuple[str, ...],
    mae_mean: JsonValue,
) -> None:
    aggregate = _ordered_population(order, mae_mean)
    source = AggregateObjectiveInput(aggregate, 2, 2, None)

    with pytest.raises(AggregationContractError) as raised:
        _ = aggregate_objective_snapshot(source, "mae")

    assert (raised.value.code, raised.value.field) == (
        "inconsistent_fold_population",
        "rmse_expected_count",
    )


def test_coverage_must_equal_the_exact_count_ratio() -> None:
    with pytest.raises(AggregationContractError) as raised:
        _ = parse_cv_aggregate(_near_coverage())

    assert (raised.value.code, raised.value.field) == (
        "inconsistent_coverage",
        "mae",
    )


@pytest.mark.parametrize("non_string_first", (False, True), ids=("last", "first"))
def test_non_string_aggregate_keys_are_typed_failures_before_sorting(
    non_string_first: bool,
) -> None:
    with pytest.raises(AggregationContractError) as raised:
        _ = parse_cv_aggregate(_mixed_keys(non_string_first))

    assert (raised.value.code, raised.value.field) == (
        "invalid_type",
        "cv_aggregate",
    )


@pytest.mark.parametrize("order", _FAMILY_ORDERS)
@pytest.mark.parametrize("mae_mean", (1.5, 10**400), ids=("finite", "unavailable"))
def test_sqlite_family_population_mismatch_is_fail_in_every_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    order: tuple[str, ...],
    mae_mean: JsonValue,
) -> None:
    result: ObjectiveRunResult = {
        "aggregate": _ordered_population(order, mae_mean),
        "planned_fold_count": 2,
        "observed_fold_count": 2,
    }

    study, error = _sqlite_trial(
        monkeypatch,
        tmp_path / f"population-{order[0]}-{type(mae_mean).__name__}.db",
        result,
    )

    trial = study.trials[0]
    assert (error.code, error.field) == (
        "inconsistent_fold_population",
        "rmse_expected_count",
    )
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.value is None
    assert trial.intermediate_values == {}


def test_sqlite_near_coverage_is_structural_fail_not_pruned(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    result: ObjectiveRunResult = {
        "aggregate": _near_coverage(),
        "planned_fold_count": 2,
        "observed_fold_count": 2,
    }

    study, error = _sqlite_trial(monkeypatch, tmp_path / "coverage.db", result)

    trial = study.trials[0]
    assert (error.code, error.field) == ("inconsistent_coverage", "mae")
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.value is None
    assert trial.intermediate_values == {}


@pytest.mark.parametrize("non_string_first", (False, True), ids=("last", "first"))
def test_sqlite_mixed_keys_fail_with_one_typed_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    non_string_first: bool,
) -> None:
    result = _MalformedRunResult(
        aggregate=_mixed_keys(non_string_first),
        planned_fold_count=1,
        observed_fold_count=1,
    )

    study, error = _sqlite_trial(
        monkeypatch,
        tmp_path / f"keys-{non_string_first}.db",
        result,
    )

    trial = study.trials[0]
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert (error.code, error.field) == ("invalid_type", "cv_aggregate")
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.value is None
    assert trial.intermediate_values == {}
