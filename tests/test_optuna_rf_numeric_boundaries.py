"""RandomForest objective coverage for repaired scalar numeric boundaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar, Literal, Self, Unpack

import numpy as np
import optuna
import pytest
from numpy.typing import NDArray

from offshore_dl.evaluation.aggregation import MetricInputValue
from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue
from offshore_dl.training.hpo_random_forest_schema import RandomForestKwargs
from offshore_dl.training.optuna_trial_metrics import trial_metric_summaries
from tests.test_optuna_rf_objective import (
    install_rf_seams,
    load_rf_study,
    run_rf_trial,
)


class _ConstructorSpy:
    received_max_features: ClassVar[
        list[Literal["sqrt", "log2"] | int | float | None]
    ] = []
    received_instance_types: ClassVar[list[type[_ConstructorSpy]]] = []

    def __init__(self, **kwargs: Unpack[RandomForestKwargs]) -> None:
        self.received_max_features.append(kwargs["max_features"])
        self.received_instance_types.append(type(self))

    def fit(
        self,
        _features: NDArray[np.generic],
        _labels: NDArray[np.generic],
    ) -> Self:
        return self

    def predict(self, features: NDArray[np.generic]) -> NDArray[np.int64]:
        return np.zeros(len(features), dtype=np.int64)

    def predict_proba(self, features: NDArray[np.generic]) -> NDArray[np.float64]:
        return np.tile(np.array([[0.75, 0.25]]), (len(features), 1))


@pytest.mark.parametrize(
    "max_features",
    [1, 0.5, None],
    ids=["integer", "fraction", "all-features"],
)
def test_rf_validated_max_features_reaches_ordinary_constructor_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    max_features: int | float | None,
) -> None:
    def metric(
        _task: str,
        _predictions: NDArray[np.generic],
        _targets: NDArray[np.generic],
        *,
        instance_ids: NDArray[np.generic],
        prediction_scores: NDArray[np.generic],
    ) -> dict[str, MetricInputValue]:
        del instance_ids, prediction_scores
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
    _ConstructorSpy.received_max_features = []
    _ConstructorSpy.received_instance_types = []
    monkeypatch.setattr("sklearn.ensemble.RandomForestClassifier", _ConstructorSpy)
    monkeypatch.setattr("scripts.run_optuna_hpo._suggest_param", fixed_param)

    run_rf_trial(tmp_path)

    assert _ConstructorSpy.received_max_features == [max_features, max_features]
    assert _ConstructorSpy.received_instance_types == [
        _ConstructorSpy,
        _ConstructorSpy,
    ]


def test_rf_extreme_equal_folds_complete_at_finite_canonical_mean(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def metric(
        _task: str,
        _predictions: NDArray[np.generic],
        _targets: NDArray[np.generic],
        *,
        instance_ids: NDArray[np.generic],
        prediction_scores: NDArray[np.generic],
    ) -> dict[str, MetricInputValue]:
        del instance_ids, prediction_scores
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
