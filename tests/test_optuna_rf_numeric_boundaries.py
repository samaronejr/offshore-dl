"""RandomForest objective coverage for repaired scalar numeric boundaries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import optuna
import pytest
from numpy.typing import NDArray

from offshore_dl.evaluation.aggregation import MetricInputValue
from offshore_dl.training.optuna_trial_metrics import trial_metric_summaries
from tests.test_optuna_rf_objective import (
    install_rf_seams,
    load_rf_study,
    run_rf_trial,
)


def test_rf_extreme_equal_folds_complete_at_finite_canonical_mean(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def metric(
        _task: str,
        _predictions: NDArray[np.generic],
        _targets: NDArray[np.generic],
        *,
        prediction_scores: NDArray[np.generic],
    ) -> dict[str, MetricInputValue]:
        del prediction_scores
        return {"f1_macro": 1e308}

    install_rf_seams(monkeypatch, 2, metric)

    run_rf_trial(tmp_path)

    study = load_rf_study(tmp_path)
    trial = study.trials[0]
    aggregate = trial_metric_summaries(study)[0].get("cv_aggregate")
    assert aggregate is not None
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert trial.state is optuna.trial.TrialState.COMPLETE
    assert trial.value == 1e308
    assert trial.intermediate_values == {1: 1e308}
    assert aggregate["f1_macro_mean"] == 1e308
    assert aggregate["f1_macro_std"] == 0.0
    assert aggregate["f1_macro_valid_count"] == 2
    assert aggregate["f1_macro_coverage"] == 1.0
