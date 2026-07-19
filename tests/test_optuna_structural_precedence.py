from __future__ import annotations

import json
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
)


class _NoPlannedCv:
    pass


def _install_runner(
    monkeypatch: pytest.MonkeyPatch,
    result: ObjectiveRunResult,
) -> None:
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


def _objective(primary_metric: str) -> OptunaObjective:
    return OptunaObjective(
        model_class=type("NoTrainingModel", (), {}),
        dataset=list(range(8)),
        cv_strategy=_NoPlannedCv(),
        base_cfg=OmegaConf.create({}),
        model_kwargs={"task": "forecasting"},
        primary_metric=primary_metric,
    )


_MALFORMED_SIBLINGS: tuple[tuple[dict[str, JsonValue], str], ...] = (
    ({"mae_valid_count": -1}, "invalid_count"),
    ({"mae_invalid_count": 1}, "inconsistent_counts"),
    (
        {
            "mae_std": 0.0,
            "mae_std_valid": True,
            "mae_unavailable_reason": None,
        },
        "inconsistent_std",
    ),
    (
        {"mae_unavailable_reason": "fabricated_singleton_reason"},
        "invalid_unavailable_reason",
    ),
)


def _huge_singleton(mutations: dict[str, JsonValue]) -> CvAggregate:
    aggregate = aggregate_scalar_fold_metrics([{"metrics": {"mae": 7.0}}])
    aggregate["mae_mean"] = 10**400
    aggregate.update(mutations)
    return aggregate


def _input(aggregate: CvAggregate) -> AggregateObjectiveInput:
    return AggregateObjectiveInput(
        aggregate=aggregate,
        planned_fold_count=1,
        observed_fold_count=1,
        metric_provenance=None,
    )


@pytest.mark.parametrize(("mutations", "expected_code"), _MALFORMED_SIBLINGS)
def test_malformed_sibling_precedes_unrepresentable_declared_mean(
    mutations: dict[str, JsonValue],
    expected_code: str,
) -> None:
    # Given: an unrepresentable MAE mean is paired with malformed sibling state.
    source = _input(_huge_singleton(mutations))

    # When: the shared objective snapshot boundary parses the aggregate.
    with pytest.raises(AggregationContractError) as raised:
        _ = aggregate_objective_snapshot(source, "mae")

    # Then: the structural error wins over model-value unavailability.
    assert raised.value.code == expected_code


@pytest.mark.parametrize(("mutations", "expected_code"), _MALFORMED_SIBLINGS)
def test_malformed_sibling_persists_optuna_fail_before_huge_mean_prune(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mutations: dict[str, JsonValue],
    expected_code: str,
) -> None:
    # Given: a fresh SQLite study receives the same malformed aggregate-only result.
    aggregate = _huge_singleton(mutations)
    _install_runner(
        monkeypatch,
        {"aggregate": aggregate, "planned_fold_count": 1, "observed_fold_count": 1},
    )
    study = optuna.create_study(
        direction="minimize",
        storage=f"sqlite:///{tmp_path / f'{expected_code}.db'}",
    )

    # When: the aggregate crosses the real Optuna objective boundary.
    with pytest.raises(AggregationContractError) as raised:
        study.optimize(_objective("mae"), n_trials=1)

    # Then: Optuna persists ordinary FAIL with no rankable or intermediate value.
    trial = study.trials[0]
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert raised.value.code == expected_code
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.value is None
    assert trial.intermediate_values == {}
    assert trial.user_attrs.get("aggregate_stage") is None


def test_structurally_valid_unrepresentable_mean_remains_unavailable() -> None:
    # Given: every singleton sibling is canonical and only MAE is unrepresentable.
    source = _input(_huge_singleton({}))

    # When: the shared boundary classifies the declared mean.
    with pytest.raises(ObjectiveMetricUnavailable) as raised:
        _ = aggregate_objective_snapshot(source, "mae")

    # Then: model-value unavailability retains truthful coverage diagnostics.
    assert raised.value.coverage.planned_fold_count == 1
    assert raised.value.coverage.observed_fold_count == 1
    assert "mae_mean" in str(raised.value)


def test_structurally_valid_unrepresentable_mean_persists_pruned_null(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a fresh SQLite study receives an otherwise canonical huge MAE mean.
    aggregate = _huge_singleton({})
    _install_runner(
        monkeypatch,
        {"aggregate": aggregate, "planned_fold_count": 1, "observed_fold_count": 1},
    )
    study = optuna.create_study(
        direction="minimize",
        storage=f"sqlite:///{tmp_path / 'valid-huge.db'}",
    )

    # When: the model-value-only outcome reaches Optuna.
    study.optimize(_objective("mae"), n_trials=1)

    # Then: it remains PRUNED/null with truthful metric and coverage diagnostics.
    trial = study.trials[0]
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    reason = f"{trial.user_attrs['objective_unavailable_reason']}"
    assert trial.state is optuna.trial.TrialState.PRUNED
    assert trial.value is None
    assert trial.intermediate_values == {}
    assert trial.user_attrs["planned_fold_count"] == 1
    assert trial.user_attrs["observed_fold_count"] == 1
    assert trial.user_attrs["aggregate_stage"] == "pruned"
    assert "Primary metric 'mae' is unavailable" in reason
    assert "observed/planned fold coverage=1/1" in reason
    assert "mae_mean" in reason
    assert "finite JSON number" in reason
