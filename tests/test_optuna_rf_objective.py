from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, ClassVar, Never, Protocol, TypedDict

import numpy as np
import optuna
import pytest
import torch
from numpy.typing import NDArray

import scripts.run_optuna_hpo as hpo_script
from offshore_dl.evaluation.aggregation import MetricInputValue
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import is_json_object, parse_json_value
from offshore_dl.training.hpo_claim_parser import HpoClaimContractError
from offshore_dl.training.optuna_trial_metrics import trial_metric_summaries
from offshore_dl.training.trial_metric_provenance import MetricProvenanceContractError


class _MetricComputer(Protocol):
    def __call__(
        self,
        _task: str,
        _predictions: NDArray[np.generic],
        _targets: NDArray[np.generic],
        *,
        instance_ids: NDArray[np.generic],
        prediction_scores: NDArray[np.generic],
    ) -> dict[str, MetricInputValue]: ...


class _RfHpoResult(TypedDict):
    hpo: dict[str, MetricInputValue]


class _MalformedSearchConfigurationError(ValueError):
    pass


class _MlflowStub(ModuleType):
    def set_tracking_uri(self, _uri: str) -> None:
        pass

    def set_experiment(self, _name: str) -> None:
        pass

    def start_run(self, *, run_name: str) -> None:
        del run_name

    def log_params(
        self,
        _params: dict[str, str | int | float | bool | None],
    ) -> None:
        pass

    def log_metric(self, _name: str, _value: float) -> None:
        pass

    def end_run(self) -> None:
        pass


if TYPE_CHECKING:

    class _TypedHpoScript:
        @staticmethod
        def run_3w_rf_hpo(
            n_trials: int,
            device: str,
            *,
            storage_dir: str | Path | None = None,
            resume: bool = False,
            trial_folds: int | None = None,
            final_eval: bool = True,
        ) -> _RfHpoResult:
            del n_trials, device, storage_dir, resume, trial_folds, final_eval
            raise AssertionError("typing-only test facade")

    typed_hpo_script = _TypedHpoScript()
else:
    typed_hpo_script = hpo_script


class _TinyDataset:
    INSTANCE_IDS: ClassVar[tuple[str, ...]] = (
        "event-a",
        "event-b",
        "event-c",
        "event-d",
    )

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict[str, str]]:
        return (
            torch.zeros((2, 2)),
            index % 2,
            {"instance_id": self.INSTANCE_IDS[index]},
        )


class _TinyHoldout:
    def __init__(
        self,
        test_ratio: float,
        mode: str,
        labels: NDArray[np.generic],
        groups: NDArray[np.generic],
    ) -> None:
        del test_ratio, mode, labels, groups

    def split(self, _n_samples: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        return np.array([0, 1, 2]), np.array([3])


class _ControlledCv:
    observed_inner_fold_count: ClassVar[int] = 2

    def __init__(
        self,
        n_folds: int,
        labels: NDArray[np.generic],
        groups: NDArray[np.generic],
        seed: int,
    ) -> None:
        del labels, groups, seed
        self.n_folds: int = n_folds

    def get_splits(
        self,
        _n_samples: int,
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        splits = [
            (np.array([0, 1]), np.array([2])),
            (np.array([1, 2]), np.array([0])),
        ]
        if self.n_folds == 2:
            return splits[: self.observed_inner_fold_count]
        return splits


class _NoTrainRandomForest:
    def __init__(self, **_kwargs: str | int | float | bool | None) -> None:
        pass

    def fit(
        self,
        _features: NDArray[np.generic],
        _labels: NDArray[np.generic],
    ) -> _NoTrainRandomForest:
        return self

    def predict(self, features: NDArray[np.generic]) -> NDArray[np.int64]:
        return np.zeros(len(features), dtype=np.int64)

    def predict_proba(self, features: NDArray[np.generic]) -> NDArray[np.float64]:
        return np.tile(np.array([[0.75, 0.25]]), (len(features), 1))


def install_rf_seams(
    monkeypatch: pytest.MonkeyPatch,
    observed_folds: int,
    metric_computer: _MetricComputer | None,
) -> None:
    _ControlledCv.observed_inner_fold_count = observed_folds
    monkeypatch.setattr(hpo_script, "_load_3w_feature_dataset_for_hpo", _TinyDataset)
    monkeypatch.setattr(hpo_script, "HoldoutSplitter", _TinyHoldout)
    monkeypatch.setattr(hpo_script, "StratifiedGroupKFoldSKLearn", _ControlledCv)
    monkeypatch.setattr("sklearn.ensemble.RandomForestClassifier", _NoTrainRandomForest)
    if metric_computer is not None:
        monkeypatch.setattr(MetricRegistry, "compute", metric_computer)


def load_rf_study(storage_dir: Path) -> optuna.Study:
    return optuna.load_study(
        study_name="3w_random_forest",
        storage=f"sqlite:///{storage_dir / '3w_random_forest.db'}",
    )


def run_rf_trial(storage_dir: Path) -> None:
    _ = typed_hpo_script.run_3w_rf_hpo(
        n_trials=1, device="cpu", storage_dir=storage_dir, trial_folds=2,
        final_eval=False,
    )


def test_rf_hpo_nonfinite_final_metric_fails_before_result_publication(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def metric(
        _task: str,
        _predictions: NDArray[np.generic],
        _targets: NDArray[np.generic],
        *,
        class_labels: Sequence[int] | None = None,
        instance_ids: NDArray[np.str_],
        prediction_scores: NDArray[np.generic],
    ) -> dict[str, MetricInputValue]:
        del class_labels, prediction_scores
        return {
            "f1_macro": 0.5,
            "edr": (
                float("nan")
                if (
                    instance_ids.size == 1
                    and instance_ids[0] == _TinyDataset.INSTANCE_IDS[3]
                )
                else 0.5
            ),
        }

    install_rf_seams(monkeypatch, 2, None)
    monkeypatch.setattr(MetricRegistry, "compute", metric)
    monkeypatch.setitem(sys.modules, "mlflow", _MlflowStub("mlflow"))

    with pytest.raises(ValueError, match="Out of range float values"):
        _ = typed_hpo_script.run_3w_rf_hpo(
            n_trials=1,
            device="cpu",
            storage_dir=tmp_path / "storage",
            trial_folds=2,
            final_eval=True,
        )

    assert not tuple(tmp_path.rglob("*.json"))


def test_rf_hpo_finite_final_metrics_strictly_round_trip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def metric(
        _task: str,
        _predictions: NDArray[np.generic],
        _targets: NDArray[np.generic],
        *,
        class_labels: Sequence[int] | None = None,
        instance_ids: NDArray[np.str_],
        prediction_scores: NDArray[np.generic],
    ) -> dict[str, MetricInputValue]:
        del class_labels, instance_ids, prediction_scores
        return {"f1_macro": 0.5, "edr": 0.25}

    install_rf_seams(monkeypatch, 2, None)
    monkeypatch.setattr(MetricRegistry, "compute", metric)
    monkeypatch.setitem(sys.modules, "mlflow", _MlflowStub("mlflow"))

    result = typed_hpo_script.run_3w_rf_hpo(
        n_trials=1,
        device="cpu",
        storage_dir=tmp_path / "storage",
        trial_folds=2,
        final_eval=True,
    )

    decoded = parse_json_value(json.dumps(result, allow_nan=False))
    assert is_json_object(decoded)
    hpo = decoded.get("hpo")
    assert is_json_object(hpo)
    assert hpo["best_value"] == 0.5


def test_rf_partial_one_of_two_prunes_without_a_rankable_value(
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
        return {"f1_macro": 0.5}

    install_rf_seams(monkeypatch, 1, metric)

    with pytest.raises(HpoClaimContractError, match="no_complete_trials"):
        run_rf_trial(tmp_path)

    study = load_rf_study(tmp_path)
    trial = study.trials[0]
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert trial.state is optuna.trial.TrialState.PRUNED
    assert trial.value is None
    assert trial.intermediate_values == {}
    assert trial.user_attrs["planned_fold_count"] == 2
    assert trial.user_attrs["observed_fold_count"] == 1
    assert trial.user_attrs["aggregate_stage"] == "partial"
    aggregate = trial_metric_summaries(study)[0].get("cv_aggregate")
    assert aggregate is not None
    assert aggregate["f1_macro_coverage"] == 1.0
    assert "observed/planned fold coverage=1/2" in trial.user_attrs[
        "objective_unavailable_reason"
    ]
    with pytest.raises(ValueError):
        _ = study.best_trial


def test_rf_full_two_of_two_completes_at_declared_canonical_mean(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    values = iter((0.25, 0.75))

    def metric(
        _task: str,
        _predictions: NDArray[np.generic],
        _targets: NDArray[np.generic],
        *,
        instance_ids: NDArray[np.generic],
        prediction_scores: NDArray[np.generic],
    ) -> dict[str, MetricInputValue]:
        del instance_ids, prediction_scores
        return {"f1_macro": next(values)}

    install_rf_seams(monkeypatch, 2, metric)

    run_rf_trial(tmp_path)

    study = load_rf_study(tmp_path)
    trial = study.trials[0]
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert study.best_value == 0.5
    assert trial.state is optuna.trial.TrialState.COMPLETE
    assert trial.value == 0.5
    assert trial.intermediate_values == {1: 0.5}
    assert trial.user_attrs["planned_fold_count"] == 2
    assert trial.user_attrs["observed_fold_count"] == 2
    assert trial.user_attrs["aggregate_stage"] == "complete"
    aggregate = trial_metric_summaries(study)[0].get("cv_aggregate")
    assert aggregate is not None
    assert aggregate["f1_macro_mean"] == 0.5


@pytest.mark.parametrize(
    "value",
    [None, float("nan"), float("inf"), True],
    ids=["missing", "nan", "inf", "bool"],
)
def test_rf_unavailable_declared_values_prune_without_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    value: MetricInputValue,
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
        return {} if value is None else {"f1_macro": value}

    install_rf_seams(monkeypatch, 2, metric)

    with pytest.raises(HpoClaimContractError, match="no_complete_trials"):
        run_rf_trial(tmp_path)

    trial = load_rf_study(tmp_path).trials[0]
    _ = json.dumps(trial.user_attrs, allow_nan=False)
    assert trial.state is optuna.trial.TrialState.PRUNED
    assert trial.value is None
    assert trial.intermediate_values == {}
    assert trial.user_attrs["planned_fold_count"] == 2
    assert trial.user_attrs["observed_fold_count"] == 2
    assert trial.user_attrs["aggregate_stage"] == "pruned"


def test_rf_malformed_search_configuration_is_structural_fail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def reject_search_spec(
        _trial: optuna.Trial,
        _name: str,
        _spec: dict[str, MetricInputValue],
    ) -> Never:
        raise _MalformedSearchConfigurationError("malformed RF search configuration")

    install_rf_seams(monkeypatch, 2, None)
    monkeypatch.setattr(hpo_script, "_suggest_param", reject_search_spec)

    with pytest.raises(_MalformedSearchConfigurationError):
        run_rf_trial(tmp_path)

    trial = load_rf_study(tmp_path).trials[0]
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.value is None
    assert trial.intermediate_values == {}


def test_rf_malformed_mase_provenance_is_structural_fail(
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
        return {"f1_macro": 0.5, "mase_unclassified": 1.0}

    install_rf_seams(monkeypatch, 2, metric)

    with pytest.raises(MetricProvenanceContractError):
        run_rf_trial(tmp_path)

    trial = load_rf_study(tmp_path).trials[0]
    assert trial.state is optuna.trial.TrialState.FAIL
    assert trial.value is None
    assert trial.intermediate_values == {}
    assert trial.user_attrs["aggregate_stage"] == "invalid_provenance"
