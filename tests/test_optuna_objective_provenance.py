from __future__ import annotations

import optuna
import pytest

from offshore_dl.evaluation.aggregation import aggregate_scalar_fold_metrics
from offshore_dl.training.trial_metric_provenance import (
    CvMetricProvenance,
    MetricProvenanceContractError,
)
from offshore_dl.training.trial_metric_provenance_schema import (
    require_primary_metric_provenance,
)
from tests.test_optuna_aggregate_objective import install_runner, objective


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


@pytest.mark.parametrize("primary_metric", ["mae", "mase"])
def test_aggregate_only_invalid_provenance_is_structural_fail(
    monkeypatch: pytest.MonkeyPatch,
    primary_metric: str,
) -> None:
    aggregate = aggregate_scalar_fold_metrics([{"metrics": {primary_metric: 2.5}}])
    install_runner(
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
        study.optimize(objective(primary_metric), n_trials=1)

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
        require_primary_metric_provenance(
            "mase",
            malformed,
            observed_fold_count=1,
        )

    assert raised.value.code == "missing_fields"
