"""RandomForest objective coverage for repaired scalar numeric boundaries."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import FrameType
from typing import Literal, Protocol, TypeAlias, runtime_checkable

import optuna
import pytest

from offshore_dl.evaluation.classification_evaluation import (
    ClassificationInference,
    ClassificationObservations,
)
from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, MetricPayload
from offshore_dl.training.optuna_trial_metrics import trial_metric_summaries
from tests.test_optuna_rf_objective import (
    install_rf_seams,
    load_rf_study,
    run_rf_trial,
)


MaxFeatures: TypeAlias = Literal["sqrt", "log2"] | int | float | None


@runtime_checkable
class _RandomForestConfiguration(Protocol):
    max_features: MaxFeatures


@pytest.mark.parametrize(
    "max_features",
    [1, 0.5, "sqrt", "log2", None],
    ids=["integer", "fraction", "sqrt", "log2", "all-features"],
)
def test_rf_validated_max_features_reaches_exact_estimator_unchanged_before_fit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    max_features: MaxFeatures,
) -> None:
    def metric(
        inference: ClassificationInference,
        observations: ClassificationObservations,
    ) -> MetricPayload:
        del inference, observations
        return {"f1_macro": 0.5}

    fixed_params: JsonObject = {
        "n_estimators": 10,
        "max_depth": 5,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": max_features,
    }

    def fixed_param(
        _trial: optuna.Trial,
        name: str,
        _spec: JsonObject,
    ) -> JsonValue:
        return fixed_params[name]

    install_rf_seams(monkeypatch, 2, metric)
    monkeypatch.setattr("scripts.run_optuna_hpo._suggest_param", fixed_param)
    fitted_max_features: list[MaxFeatures] = []

    def capture_fit(
        frame: FrameType,
        event: str,
        _argument: None,
    ) -> None:
        if event != "call" or frame.f_code.co_name != "fit":
            return
        classifier = frame.f_locals.get("self")
        if not isinstance(classifier, _RandomForestConfiguration):
            return
        fitted_max_features.append(classifier.max_features)

    sys.setprofile(capture_fit)
    try:
        run_rf_trial(tmp_path)
    finally:
        sys.setprofile(None)

    assert fitted_max_features == [max_features, max_features]


def test_rf_extreme_equal_folds_complete_at_finite_canonical_mean(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def metric(
        inference: ClassificationInference,
        observations: ClassificationObservations,
    ) -> MetricPayload:
        del inference, observations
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
