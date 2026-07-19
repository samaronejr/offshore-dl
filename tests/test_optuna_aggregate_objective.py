from __future__ import annotations

import json
from typing import final, override

import optuna
import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.evaluation.aggregation import (
    AggregationContractError, FoldResult, JsonValue, aggregate_scalar_fold_metrics,
)
from offshore_dl.training.optuna_objective import ObjectiveRunResult, OptunaObjective
from offshore_dl.training.optuna_trial_metrics import require_primary_metric_provenance
from offshore_dl.training.trial_metric_provenance import (
    CvMetricProvenance, MetricProvenanceContractError, build_cv_metric_provenance,
)


class _NoPlannedCv:
    pass


@final
class _CountingPruner(optuna.pruners.BasePruner):
    calls: int = 0

    @override
    def prune(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> bool:
        del study, trial
        self.calls += 1
        return False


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


def _mase_fold(value: float, denominator_source: str) -> FoldResult:
    return {
        "metrics": {
            "mase": value,
            "mase_aggregation": "group_weighted",
            "mase_denominator_source": denominator_source,
            "mase_valid": True,
            "mase_warning": "",
            "mase_seasonal_period": 1,
            "mase_uses_y_train": True,
            "mase_denominator_sample_size": 8,
            "mase_scale_n": 8,
            "mase_definition_schema_version": 1,
        }
    }


def _provenance(*sources: str) -> CvMetricProvenance:
    value = build_cv_metric_provenance(
        [_mase_fold(float(index + 1), source) for index, source in enumerate(sources)]
    )
    assert value is not None
    return value


def _invalid_provenance() -> CvMetricProvenance:
    return {
        "cv_metric_provenance_schema_version": 1,
        "status": "invalid",
        "reason_code": "inconsistent_provenance",
        "reason_field": "mase_denominator_source",
        "reason_detail": "current folds disagree",
        "planned_fold_count": 1,
        "observed_fold_count": 1,
        "aggregate_stage": "invalid_provenance",
        "consistent_across_folds": False,
    }


def test_aggregate_only_unrepresentable_declared_mean_prunes_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aggregate = aggregate_scalar_fold_metrics([{"metrics": {"mae": 7.0}}])
    aggregate["mae_mean"] = 10**400
    _install_runner(
        monkeypatch,
        {"aggregate": aggregate, "planned_fold_count": 1, "observed_fold_count": 1},
    )
    pruner = _CountingPruner()
    study = optuna.create_study(direction="minimize", pruner=pruner)

    study.optimize(_objective("mae"), n_trials=1)

    trial = study.trials[0]
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert trial.state is optuna.trial.TrialState.PRUNED and trial.value is None
    assert trial.intermediate_values == {}
    assert pruner.calls == 0
    assert trial.user_attrs["planned_fold_count"] == 1
    assert trial.user_attrs["observed_fold_count"] == 1
    assert trial.user_attrs["aggregate_stage"] == "pruned"
    assert trial.user_attrs["cv_aggregate"] is None
    reason = f"{trial.user_attrs['objective_unavailable_reason']}"
    assert "Primary metric 'mae' is unavailable" in reason
    assert "observed/planned fold coverage=1/1" in reason
    assert "mae_mean" in reason and "not representable as a finite JSON number" in reason


@pytest.mark.parametrize("primary_metric", ["mae", "mase"])
def test_aggregate_only_invalid_provenance_is_structural_fail(
    monkeypatch: pytest.MonkeyPatch,
    primary_metric: str,
) -> None:
    aggregate = aggregate_scalar_fold_metrics(
        [{"metrics": {primary_metric: 2.5}}]
    )
    _install_runner(
        monkeypatch,
        {
            "aggregate": aggregate,
            "planned_fold_count": 1,
            "observed_fold_count": 1,
            "cv_metric_provenance": _invalid_provenance(),
        },
    )
    study = optuna.create_study(direction="minimize")

    with pytest.raises(MetricProvenanceContractError) as raised:
        study.optimize(_objective(primary_metric), n_trials=1)

    assert raised.value.code == "invalid_provenance"
    trial = study.trials[0]
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.value is None
    assert trial.intermediate_values == {}


def test_malformed_complete_mase_provenance_never_leaks_key_error() -> None:
    malformed: CvMetricProvenance = {
        "cv_metric_provenance_schema_version": 1,
        "consistent_across_folds": True,
    }

    with pytest.raises(MetricProvenanceContractError) as raised:
        require_primary_metric_provenance("mase", malformed)

    assert raised.value.code == "missing_fields"


def test_aggregate_only_objective_prunes_partial_coverage_as_one_of_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one observed aggregate out of two explicitly planned folds.
    aggregate = aggregate_scalar_fold_metrics([{"metrics": {"mae": 7.0}}])
    _install_runner(
        monkeypatch,
        {"aggregate": aggregate, "planned_fold_count": 2, "observed_fold_count": 1},
    )
    study = optuna.create_study(direction="minimize")

    # When: the partial aggregate reaches completion.
    study.optimize(_objective("mae"), n_trials=1)

    # Then: it is PRUNED with truthful 1/2 diagnostics.
    trial = study.trials[0]
    assert trial.state is optuna.trial.TrialState.PRUNED
    assert trial.user_attrs["planned_fold_count"] == 2
    assert trial.user_attrs["observed_fold_count"] == 1
    assert "observed/planned fold coverage=1/2" in trial.user_attrs[
        "objective_unavailable_reason"
    ]


def test_aggregate_only_objective_rejects_unprovable_planned_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one observed aggregate exists without a planned count.
    aggregate = aggregate_scalar_fold_metrics([{"metrics": {"mae": 7.0}}])
    _install_runner(monkeypatch, {"aggregate": aggregate, "observed_fold_count": 1})
    study = optuna.create_study(direction="minimize")

    # When: unknown planned coverage reaches the structural boundary.
    with pytest.raises(AggregationContractError) as raised:
        study.optimize(_objective("mae"), n_trials=1)

    # Then: no complete 1/1 trial is invented.
    assert raised.value.field == "planned_fold_count"
    assert study.trials[0].state is optuna.trial.TrialState.FAIL
    assert study.trials[0].value is None


def test_aggregate_only_mase_rejects_inconsistent_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: complete MASE carries inconsistent definition provenance.
    aggregate = aggregate_scalar_fold_metrics([{"metrics": {"mase": 1.25}}])
    _install_runner(
        monkeypatch,
        {
            "aggregate": aggregate,
            "planned_fold_count": 1,
            "observed_fold_count": 1,
            "cv_metric_provenance": _provenance("grouped_train", "train_flat"),
        },
    )
    study = optuna.create_study(direction="minimize")

    # When: the inconsistent definition reaches the shared boundary.
    with pytest.raises(MetricProvenanceContractError):
        study.optimize(_objective("mase"), n_trials=1)

    # Then: the structural defect is FAIL, not a score or prune.
    assert study.trials[0].state is optuna.trial.TrialState.FAIL
    assert study.trials[0].value is None


def test_aggregate_only_mase_rejects_missing_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: complete MASE omits required definition provenance.
    aggregate = aggregate_scalar_fold_metrics([{"metrics": {"mase": 1.25}}])
    _install_runner(
        monkeypatch,
        {"aggregate": aggregate, "planned_fold_count": 1, "observed_fold_count": 1},
    )
    study = optuna.create_study(direction="minimize")

    # When: the missing definition reaches the shared boundary.
    with pytest.raises(MetricProvenanceContractError):
        study.optimize(_objective("mase"), n_trials=1)

    # Then: the structural defect is FAIL, not model unavailability.
    assert study.trials[0].state is optuna.trial.TrialState.FAIL
    assert study.trials[0].value is None


def test_aggregate_only_objective_completes_with_consistent_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: MASE has explicit full coverage and consistent provenance.
    aggregate = aggregate_scalar_fold_metrics([{"metrics": {"mase": 1.25}}])
    provenance = _provenance("grouped_train")
    _install_runner(
        monkeypatch,
        {
            "aggregate": aggregate,
            "planned_fold_count": 1,
            "observed_fold_count": 1,
            "cv_metric_provenance": provenance,
        },
    )
    study = optuna.create_study(direction="minimize")

    # When: the complete aggregate crosses the strict boundary.
    study.optimize(_objective("mase"), n_trials=1)

    # Then: only the declared canonical mean completes.
    trial = study.trials[0]
    assert trial.state is optuna.trial.TrialState.COMPLETE
    assert trial.value == 1.25
    assert trial.user_attrs["planned_fold_count"] == 1
    assert trial.user_attrs["observed_fold_count"] == 1
    assert trial.user_attrs["cv_metric_provenance"] == provenance


def test_aggregate_only_objective_does_not_reuse_stale_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: queued attrs claim prior proof but the current result omits it.
    aggregate = aggregate_scalar_fold_metrics([{"metrics": {"mase": 1.25}}])
    provenance = _provenance("grouped_train")
    _install_runner(monkeypatch, {"aggregate": aggregate, "observed_fold_count": 1})
    study = optuna.create_study(direction="minimize")
    study.enqueue_trial(
        {},
        user_attrs={
            "planned_fold_count": 1,
            "observed_fold_count": 1,
            "aggregate_stage": "complete",
            "cv_aggregate": aggregate,
            "cv_metric_provenance": provenance,
        },
    )

    # When: the current result reaches the structural boundary.
    with pytest.raises(AggregationContractError):
        study.optimize(_objective("mase"), n_trials=1)

    # Then: stale proof cannot become a scored outcome.
    trial = study.trials[0]
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.value is None
    assert trial.user_attrs.get("planned_fold_count") is None
    assert trial.user_attrs.get("cv_metric_provenance") is None
