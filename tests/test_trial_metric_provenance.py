from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from copy import deepcopy
from pathlib import Path
from typing import TypedDict

import numpy as np
import optuna
import pytest
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from offshore_dl.evaluation.aggregation import CvAggregate, FoldResult, JsonValue
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.training.optuna_objective import OptunaObjective
from offshore_dl.training.optuna_trial_metrics import (
    aggregate_cv_fold_metrics,
    trial_metric_summaries,
)
from offshore_dl.training.trial_metric_provenance import (
    MetricProvenanceContractError,
    build_cv_metric_provenance,
)
from offshore_dl.training.trial_metric_provenance_schema import (
    parse_cv_metric_provenance,
)

EXPECTED_GROUPED_TRAIN_PROVENANCE = {
    "cv_metric_provenance_schema_version": 1,
    "primary_metric_values": ["mase"], "primary_metric_consistent": True,
    "primary_metric_present_count": 2,
    "observed_fold_count": 2,
    "mase_aggregation_values": ["group_weighted"],
    "mase_aggregation_consistent": True,
    "mase_denominator_source_values": ["grouped_train"],
    "mase_denominator_source_consistent": True,
    "mase_valid_values": [True],
    "mase_valid_consistent": True,
    "mase_warning_values": [""],
    "mase_warning_consistent": True,
    "mase_seasonal_period_values": [1],
    "mase_seasonal_period_consistent": True,
    "mase_uses_y_train_values": [True],
    "mase_uses_y_train_consistent": True,
    "mase_denominator_sample_size_values": [8],
    "mase_denominator_sample_size_consistent": True,
    "mase_scale_n_values": [8],
    "mase_scale_n_consistent": True,
    "mase_definition_schema_version_values": [1],
    "mase_definition_schema_version_consistent": True,
    "mase_unavailable_reason_values": [""],
    "mase_unavailable_reason_consistent": True,
    "consistent_across_folds": True,
}


def _grouped_train_mase_metrics(error_scale: float) -> dict[str, JsonValue]:
    r2 = 1.0 - (12.0 * error_scale**2) / 51.0
    return {
        "mae": 1.5 * error_scale,
        "rmse": 3.0**0.5 * error_scale,
        "r2": r2,
        "r2_prod": r2,
        "mase": error_scale,
        "mase_flat": float("nan"),
        "mase_group_macro": error_scale,
        "mase_group_weighted": error_scale,
        "mase_flat_naive_mae": float("nan"),
        "mase_flat_scale_n": 0,
        "mase_group_macro_naive_mae": 1.5,
        "mase_group_weighted_naive_mae": 1.5,
        "mase_group_scale_n": 8,
        "mase_naive_mae": 1.5,
        "mase_aggregation": "group_weighted",
        "mase_denominator_source": "grouped_train",
        "mase_valid": True,
        "mase_unavailable_reason": None,
        "mase_warning": "",
        "mase_seasonal_period": 1,
        "mase_uses_y_train": True,
        "mase_denominator_sample_size": 8,
        "mase_scale_n": 8,
        "mase_definition_schema_version": 1,
    }


@pytest.mark.parametrize("reason", [None, "mase_nonfinite_or_unavailable"])
def test_mase_unavailable_reason_builds_and_reloads_provenance(
    reason: str | None,
) -> None:
    metrics = _grouped_train_mase_metrics(1.0)
    metrics["mase_valid"] = reason is None
    metrics["mase_unavailable_reason"] = reason
    if reason is not None:
        metrics["mase"] = None
        metrics["mase_warning"] = reason

    provenance = build_cv_metric_provenance([{"metrics": metrics}], "mae")

    assert provenance["mase_unavailable_reason_values"] == [reason or ""]
    assert provenance["mase_unavailable_reason_consistent"] is True
    assert provenance["consistent_across_folds"] is True
    assert parse_cv_metric_provenance(provenance) == provenance
    json.dumps(provenance, allow_nan=False)


@pytest.mark.parametrize(
    ("value", "code"),
    [("future_reason", "unknown_value"), (True, "invalid_type"), (1, "invalid_type")],
)
def test_mase_unavailable_reason_rejects_unrecognized_values(
    value: JsonValue, code: str,
) -> None:
    metrics = _grouped_train_mase_metrics(1.0)
    metrics["mase_unavailable_reason"] = value

    with pytest.raises(MetricProvenanceContractError) as raised:
        build_cv_metric_provenance([{"metrics": metrics}], "mae")

    assert raised.value.code == code
    assert raised.value.field == "mase_unavailable_reason"


def test_other_unknown_mase_fields_still_fail_closed() -> None:
    metrics = _grouped_train_mase_metrics(1.0)
    metrics["mase_future_reason"] = None

    with pytest.raises(MetricProvenanceContractError) as raised:
        build_cv_metric_provenance([{"metrics": metrics}], "mae")

    assert raised.value.code == "unknown_provenance_field"
    assert raised.value.field == "mase_future_reason"


def test_missing_mase_reason_is_not_normalized_as_present_none() -> None:
    first = _grouped_train_mase_metrics(1.0)
    second = _grouped_train_mase_metrics(2.0)
    del second["mase_unavailable_reason"]

    provenance = build_cv_metric_provenance(
        [{"metrics": first}, {"metrics": second}], "mae",
    )

    assert provenance["mase_unavailable_reason_values"] == [""]
    assert provenance["mase_unavailable_reason_consistent"] is False
    assert provenance["consistent_across_folds"] is False


@pytest.mark.parametrize("valid_mase", [True, False])
def test_real_forecasting_metrics_complete_first_optuna_fold_callback(
    monkeypatch: pytest.MonkeyPatch, valid_mase: bool,
) -> None:
    targets = np.array([1.0, 2.0, 3.0, 4.0])
    metrics = MetricRegistry.compute_forecasting(
        targets + 0.5,
        targets,
        seasonal_period=1,
        order=np.arange(targets.size) if valid_mase else None,
    )
    reason = None if valid_mase else "mase_nonfinite_or_unavailable"
    assert metrics["mase_valid"] is valid_mase
    assert metrics["mase_unavailable_reason"] == reason
    _install_replay_runner(monkeypatch, [{"metrics": metrics}])
    objective = OptunaObjective(
        model_class=type("NoTrainingModel", (), {}),
        dataset=_SizedDataset(),
        cv_strategy=_PlannedCv(1),
        base_cfg=OmegaConf.create({}),
        model_kwargs={"task": "forecasting"},
        primary_metric="mae",
    )
    study = optuna.create_study(direction="minimize")

    study.optimize(objective, n_trials=1)

    trial = study.trials[0]
    assert trial.state is optuna.trial.TrialState.COMPLETE
    assert trial.value == 0.5
    assert trial.intermediate_values == {0: 0.5}
    assert trial.user_attrs["cv_metric_provenance"]["mase_unavailable_reason_values"] == [
        reason or "",
    ]
    summary = trial_metric_summaries(study)[0]
    assert "cv_metric_provenance" in summary
    assert summary["cv_metric_provenance"] == (
        trial.user_attrs["cv_metric_provenance"]
    )


def test_mase_score_characterization_uses_producer_shaped_fold_payload() -> None:
    # Given: two real producer payloads with distinct grouped-train MASE scores.
    fold_results = [
        {"metrics": _grouped_train_mase_metrics(1.0)},
        {"metrics": _grouped_train_mase_metrics(2.0)},
    ]

    # When: the current Optuna fold adapter aggregates the observed folds.
    aggregate = aggregate_cv_fold_metrics(fold_results)

    # Then: the observable MASE score family retains its current mean/dispersion.
    assert aggregate["mase_mean"] == 1.5
    assert aggregate["mase_std"] == 0.5
    assert aggregate["mase_valid_count"] == 2
    assert aggregate["mase_expected_count"] == 2


def test_declared_score_keys_keep_all_mase_provenance_out_of_cv_aggregate() -> None:
    # Given: producer metrics containing string, boolean, and numeric provenance.
    first = _grouped_train_mase_metrics(1.0)
    second = _grouped_train_mase_metrics(2.0)
    first["mase"] = True
    first["undeclared_numeric_diagnostic"] = 999.0
    second["undeclared_numeric_diagnostic"] = 1000.0

    # When: the Optuna adapter aggregates declared score keys.
    aggregate = aggregate_cv_fold_metrics(
        [{"metrics": first}, {"metrics": second}]
    )

    # Then: bool scores are invalid and no definition field becomes a score family.
    assert aggregate["mase_mean"] == 2.0
    assert aggregate["mase_invalid_count"] == 1
    assert "undeclared_numeric_diagnostic_mean" not in aggregate
    for field in EXPECTED_GROUPED_TRAIN_PROVENANCE:
        source_field = field.removesuffix("_values").removesuffix("_consistent")
        assert f"{source_field}_mean" not in aggregate


def test_supported_non_mase_score_keys_remain_aggregated() -> None:
    # Given: supported forecasting scores and an undeclared numeric diagnostic.
    folds = [
        {"metrics": {"mae": 1.0, "rmse": 2.0, "diagnostic": 7.0}},
        {"metrics": {"mae": 3.0, "rmse": 4.0, "diagnostic": 9.0}},
    ]

    # When: the trial score adapter aggregates the folds.
    aggregate = aggregate_cv_fold_metrics(folds)

    # Then: supported scores are unchanged and undeclared numerics are excluded.
    assert aggregate["mae_mean"] == 2.0
    assert aggregate["rmse_mean"] == 3.0
    assert "diagnostic_mean" not in aggregate


class _SizedDataset:
    def __len__(self) -> int:
        return 12


class _PlannedCv:
    def __init__(self, planned_fold_count: int) -> None:
        self.planned_fold_count: int = planned_fold_count

    def get_splits(
        self,
        _n_samples: int,
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        return [
            (np.array([0, 1]), np.array([2]))
            for _ in range(self.planned_fold_count)
        ]


def _install_replay_runner(
    monkeypatch: pytest.MonkeyPatch,
    folds: Sequence[FoldResult],
) -> None:
    class _ReplayResult(TypedDict):
        aggregate: CvAggregate
        fold_results: list[FoldResult]
        n_folds: int

    class _ReplayRunner:
        def __init__(
            self,
            model_class: type,
            dataset: _SizedDataset,
            cv_strategy: _PlannedCv,
            cfg: DictConfig,
            model_kwargs: dict[str, JsonValue],
            forecasting_preprocessing_profile: str | None,
            classification_preprocessing_profile: str | None,
        ) -> None:
            del model_class, dataset, cv_strategy, cfg, model_kwargs
            del forecasting_preprocessing_profile, classification_preprocessing_profile

        def run(
            self,
            use_mlflow: bool,
            fold_callback: Callable[[int, list[FoldResult]], None] | None = None,
        ) -> _ReplayResult:
            del use_mlflow
            observed: list[FoldResult] = []
            for fold_index, fold in enumerate(deepcopy(folds)):
                observed.append(fold)
                if fold_callback is not None:
                    fold_callback(fold_index, observed)
            return {
                "aggregate": aggregate_cv_fold_metrics(observed),
                "fold_results": observed.copy(),
                "n_folds": len(observed),
            }

    monkeypatch.setattr(
        "offshore_dl.training.experiment.ExperimentRunner",
        _ReplayRunner,
    )


def _mase_objective(planned_fold_count: int) -> OptunaObjective:
    return OptunaObjective(
        model_class=type("NoTrainingModel", (), {}),
        dataset=_SizedDataset(),
        cv_strategy=_PlannedCv(planned_fold_count),
        base_cfg=OmegaConf.create({}),
        model_kwargs={"task": "forecasting"},
        primary_metric="mase",
    )


def test_consistent_mase_provenance_survives_sqlite_reload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a real SQLite-backed study and two producer-shaped MASE folds.
    folds = [
        {"metrics": _grouped_train_mase_metrics(1.0)},
        {"metrics": _grouped_train_mase_metrics(2.0)},
    ]
    _install_replay_runner(monkeypatch, folds)
    storage = f"sqlite:///{tmp_path}/provenance.db"
    study = optuna.create_study(
        study_name="provenance-roundtrip",
        storage=storage,
        direction="minimize",
    )

    # When: Optuna completes one trial and reloads it from fresh storage state.
    study.optimize(_mase_objective(planned_fold_count=2), n_trials=1)
    reloaded = optuna.load_study(
        study_name="provenance-roundtrip",
        storage=storage,
    )

    # Then: canonical provenance remains separate, ordered, and strict-JSON safe.
    trial = reloaded.trials[0]
    summary = trial_metric_summaries(reloaded)[0]
    provenance = summary.get("cv_metric_provenance")
    assert provenance is not None
    assert provenance == EXPECTED_GROUPED_TRAIN_PROVENANCE
    assert list(provenance) == list(EXPECTED_GROUPED_TRAIN_PROVENANCE)
    assert trial.user_attrs["planned_fold_count"] == 2
    assert trial.user_attrs["observed_fold_count"] == 2
    assert trial.user_attrs["aggregate_stage"] == "complete"
    aggregate = summary.get("cv_aggregate")
    assert aggregate is not None
    assert not any(key.endswith("_values") for key in aggregate)
    _ = json.dumps(trial.user_attrs, allow_nan=False)


@pytest.mark.parametrize(
    ("field", "second_value", "reason_code", "reason_field", "reason_detail"),
    [
        ("mase_aggregation", "group_macro", "inconsistent_provenance", "mase", "mase_aggregation"),
        ("mase_denominator_source", "train_flat", "inconsistent_provenance", "mase", "mase_denominator_source"),
        ("mase_valid", False, "inconsistent_provenance", "mase", "mase_valid"),
        ("mase_warning", "using_evaluation_denominator", "inconsistent_provenance", "mase", "mase_warning"),
        ("mase_seasonal_period", 2, "inconsistent_provenance", "mase", "mase_seasonal_period"),
        ("mase_uses_y_train", False, "inconsistent_provenance", "mase", "mase_uses_y_train"),
        ("mase_denominator_sample_size", 7, "inconsistent_provenance", "mase", "mase_denominator_sample_size"),
        ("mase_scale_n", 7, "inconsistent_provenance", "mase", "mase_scale_n"),
        (
            "mase_unavailable_reason", "mase_nonfinite_or_unavailable",
            "inconsistent_provenance", "mase", "mase_unavailable_reason",
        ),
        (
            "mase_definition_schema_version",
            2,
            "unsupported_schema_version",
            "mase_definition_schema_version",
            "expected 1, got 2",
        ),
    ],
)
def test_failed_two_fold_mase_reload_replaces_partial_provenance_with_invalid_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    field: str,
    second_value: JsonValue,
    reason_code: str,
    reason_field: str,
    reason_detail: str,
) -> None:
    # Given: fold one persists valid partial provenance before fold two disagrees.
    first = _grouped_train_mase_metrics(1.0)
    second = _grouped_train_mase_metrics(2.0)
    second[field] = second_value
    _install_replay_runner(
        monkeypatch,
        [{"metrics": first}, {"metrics": second}],
    )
    storage = f"sqlite:///{tmp_path}/invalid-provenance.db"
    study = optuna.create_study(
        study_name="invalid-provenance-reload",
        storage=storage,
        direction="minimize",
    )

    # When: the second observed fold fails the primary-MASE provenance contract.
    with pytest.raises(MetricProvenanceContractError):
        study.optimize(_mase_objective(planned_fold_count=2), n_trials=1)
    reloaded = optuna.load_study(
        study_name="invalid-provenance-reload",
        storage=storage,
    )

    # Then: reload exposes an explicit invalid snapshot, never stale fold-one values.
    trial = reloaded.trials[0]
    expected_invalid = {
        "cv_metric_provenance_schema_version": 1,
        "status": "invalid",
        "reason_code": reason_code,
        "reason_field": reason_field,
        "reason_detail": reason_detail,
        "planned_fold_count": 2,
        "observed_fold_count": 2,
        "aggregate_stage": "invalid_provenance",
        "consistent_across_folds": False,
    }
    assert trial.user_attrs["cv_metric_provenance"] == expected_invalid
    assert trial.user_attrs["planned_fold_count"] == 2
    assert trial.user_attrs["observed_fold_count"] == 2
    assert trial.user_attrs["aggregate_stage"] == "invalid_provenance"
    assert "mase_mean" not in trial.user_attrs["cv_aggregate"]
    assert (
        trial_metric_summaries(reloaded)[0].get("cv_metric_provenance")
        == expected_invalid
    )
    _ = json.dumps(trial.user_attrs, allow_nan=False)


@pytest.mark.parametrize(
    ("field", "second_value"),
    [
        ("mase_aggregation", "group_macro"),
        ("mase_denominator_source", "train_flat"),
        ("mase_valid", False),
        ("mase_warning", "using_evaluation_denominator"),
        ("mase_seasonal_period", 2),
        ("mase_uses_y_train", False),
        ("mase_denominator_sample_size", 7),
        ("mase_scale_n", 7),
        ("mase_unavailable_reason", "mase_nonfinite_or_unavailable"),
        ("mase_definition_schema_version", 2),
    ],
)
def test_primary_mase_rejects_each_inconsistent_provenance_dimension(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    second_value: JsonValue,
) -> None:
    # Given: two observed MASE folds that disagree in one required dimension.
    first = _grouped_train_mase_metrics(1.0)
    second = _grouped_train_mase_metrics(2.0)
    second[field] = second_value
    _install_replay_runner(
        monkeypatch,
        [{"metrics": first}, {"metrics": second}],
    )
    study = optuna.create_study(direction="minimize")

    # When: the primary-MASE objective processes the inconsistent folds.
    with pytest.raises(Exception) as raised:
        study.optimize(_mase_objective(planned_fold_count=2), n_trials=1)

    # Then: a schema error, never ordinary performance pruning, prevents a score.
    assert type(raised.value).__name__ == "MetricProvenanceContractError"
    assert not isinstance(raised.value, optuna.TrialPruned)
    assert study.trials[0].value is None
    assert "mase_mean" not in study.trials[0].user_attrs.get("cv_aggregate", {})


@pytest.mark.parametrize(
    ("expected_field", "malformed_value"),
    [
        ("mase_denominator_source", None),
        ("mase_unknown_definition", "future"),
        ("mase_seasonal_period", True),
        ("mase_scale_n", float("inf")),
    ],
    ids=["missing", "unknown", "wrong-type", "nonfinite"],
)
def test_primary_mase_rejects_malformed_provenance(
    monkeypatch: pytest.MonkeyPatch,
    expected_field: str,
    malformed_value: JsonValue,
) -> None:
    # Given: a producer payload with one malformed provenance field.
    metrics = _grouped_train_mase_metrics(1.0)
    if malformed_value is None:
        _ = metrics.pop(expected_field)
    else:
        metrics[expected_field] = malformed_value
    _install_replay_runner(monkeypatch, [{"metrics": metrics}])
    study = optuna.create_study(direction="minimize")

    # When: the malformed payload reaches the primary-MASE trial boundary.
    with pytest.raises(Exception) as raised:
        study.optimize(_mase_objective(planned_fold_count=1), n_trials=1)

    # Then: provenance failure is ordinary, field-specific, and scoreless.
    assert type(raised.value).__name__ == "MetricProvenanceContractError"
    assert expected_field in str(raised.value)
    assert not isinstance(raised.value, optuna.TrialPruned)
    assert "mase_mean" not in study.trials[0].user_attrs.get("cv_aggregate", {})
