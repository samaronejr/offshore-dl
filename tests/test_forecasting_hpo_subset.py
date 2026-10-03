from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset, Subset

from offshore_dl.evaluation.cv import (
    GroupedExpandingWindowCV,
    GroupedTemporalHoldoutSplitter,
)
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.models.dummy import DummyModel
from offshore_dl.training import experiment, optuna_utils
from offshore_dl.training.forecasting_hpo_subset import (
    ForecastingTrainPoolSubset,
    cumulative_imputer_fits,
)
from scripts import run_optuna_hpo


class _RecordingDataset(Dataset[int | list[int]]):
    def __init__(self) -> None:
        self.values = list(range(50))
        self.fit_scopes: list[list[int]] = []

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, (list, tuple)):
            return [self.values[i] for i in index]
        return self.values[index]

    def fit_input_imputer_for_samples(self, sample_indices: list[int]) -> None:
        self.fit_scopes.append(list(sample_indices))


def _scope_digest(scopes: Sequence[Sequence[int]]) -> str:
    content = "".join(
        json.dumps(sorted(set(scope)), separators=(",", ":")) + "\n"
        for scope in scopes
    )
    return hashlib.sha256(content.encode("ascii")).hexdigest()


@pytest.mark.parametrize("indices", [[], [10, 20, 30], [30, 10, 30], (4, 2, 0)])
def test_item_access_matches_torch_subset(indices: Sequence[int]) -> None:
    source = _RecordingDataset()
    actual = ForecastingTrainPoolSubset(source, indices)
    expected = Subset(source, indices)
    assert len(actual) == len(expected)
    for index in range(-len(expected), len(expected)):
        assert actual[index] == expected[index]
    assert actual[list(range(len(actual)))] == expected[list(range(len(expected)))]
    assert actual[:] == expected[:]
    assert actual[::-1] == expected[::-1]
    assert [batch.tolist() for batch in DataLoader(actual, batch_size=2)] == [
        batch.tolist() for batch in DataLoader(expected, batch_size=2)
    ]
    with pytest.raises(IndexError):
        _ = actual[len(actual)]
    assert source.fit_scopes == []
    assert actual.imputer_fit_calls == 0


def test_fit_maps_subset_indices_to_source_indices() -> None:
    source = _RecordingDataset()
    subset = ForecastingTrainPoolSubset(source, [10, 20, 30])
    subset.fit_input_imputer_for_samples([0, 1, 2])
    assert source.fit_scopes == [[10, 20, 30]]
    assert subset.imputer_fit_metadata() == {
        "imputer_fit_calls": 1,
        "imputer_fit_calls_cumulative": 1,
        "imputer_fit_scope_sha256": _scope_digest([[10, 20, 30]]),
    }
    assert not callable(getattr(Subset(source, [10, 20, 30]),
                                "fit_input_imputer_for_samples", None))


def test_fit_preserves_order_duplicates_and_numpy_indices() -> None:
    source = _RecordingDataset()
    subset = ForecastingTrainPoolSubset(source, [10, 20, 30])
    subset.fit_input_imputer_for_samples(np.array([2, 0, 2], dtype=np.int64))
    assert source.fit_scopes == [[30, 10, 30]]
    assert subset.imputer_fit_scope_sha256 == _scope_digest([[10, 30]])
    subset.fit_input_imputer_for_samples([1])
    assert subset.imputer_fit_calls == 2
    assert subset.imputer_fit_scope_sha256 == _scope_digest([[10, 30], [20]])
    assert subset.imputer_fit_scope_sha256 != _scope_digest([[10, 20, 30]])


@pytest.mark.parametrize("bad_index", [3, 10, -1, -4])
def test_out_of_subset_fit_index_raises_before_fitting(bad_index: int) -> None:
    source = _RecordingDataset()
    subset = ForecastingTrainPoolSubset(source, [10, 20, 30])
    with pytest.raises(IndexError):
        subset.fit_input_imputer_for_samples([0, bad_index])
    assert source.fit_scopes == []
    assert subset.imputer_fit_calls == 0
    assert subset.imputer_fit_scope_sha256 == _scope_digest([])


@pytest.mark.parametrize("bad_index", [1.5])
def test_nonintegral_fit_index_is_not_truncated(bad_index: Any) -> None:
    source = _RecordingDataset()
    subset = ForecastingTrainPoolSubset(source, [10, 20, 30])
    with pytest.raises(TypeError):
        subset.fit_input_imputer_for_samples([0, bad_index])
    assert source.fit_scopes == []


def test_mutated_mapping_cannot_admit_a_heldout_source_index() -> None:
    source = _RecordingDataset()
    indices = [10, 20, 30]
    subset = ForecastingTrainPoolSubset(source, indices)
    indices[1] = 40
    with pytest.raises(ValueError):
        subset.fit_input_imputer_for_samples([0, 1])
    assert source.fit_scopes == []
    assert subset.imputer_fit_calls == 0


def test_underlying_fit_failure_is_propagated_and_not_counted() -> None:
    class FailingDataset(_RecordingDataset):
        def fit_input_imputer_for_samples(self, sample_indices: list[int]) -> None:
            raise RuntimeError("imputer failure")

    subset = ForecastingTrainPoolSubset(FailingDataset(), [10, 20, 30])
    study = optuna.create_study()
    subset.begin_hpo_invocation(study)
    with pytest.raises(RuntimeError):
        subset.fit_input_imputer_for_samples([0])
    assert subset.imputer_fit_calls == subset.imputer_fit_calls_cumulative == 0
    assert subset.imputer_fit_scope_sha256 == _scope_digest([])
    assert "imputer_fit_calls_cumulative" not in study.user_attrs


@pytest.mark.parametrize("bad_count", [True, -1, 1.5, "3"])
def test_corrupt_persisted_count_fails_closed(bad_count: Any) -> None:
    study = optuna.create_study()
    study.set_user_attr("imputer_fit_calls_cumulative", bad_count)
    subset = ForecastingTrainPoolSubset(_RecordingDataset(), [10, 20, 30])
    with pytest.raises(ValueError):
        subset.begin_hpo_invocation(study)


@pytest.mark.parametrize("batch", [False, True])
def test_trial_counts_preserve_legacy_baseline_and_failed_fits(batch: bool) -> None:
    study = optuna.create_study()
    study.set_user_attr("imputer_fit_calls_cumulative", 4)
    study.set_user_attr("batch_storage", batch)
    subset = ForecastingTrainPoolSubset(_RecordingDataset(), [10, 20, 30])
    subset.begin_hpo_invocation(study)
    trial = study.ask()
    subset.begin_hpo_trial(trial)
    subset.fit_input_imputer_for_samples([2, 0, 2])
    subset.fit_input_imputer_for_samples([1])
    _ = study.tell(trial, state=optuna.trial.TrialState.FAIL)
    assert trial.user_attrs["imputer_fit_calls"] == 2
    assert trial.user_attrs["imputer_fit_scope_sha256"] == _scope_digest([[10, 30], [20]])
    assert study.user_attrs["imputer_fit_calls_cumulative"] == (4 if batch else 6)
    assert cumulative_imputer_fits(study) == 6
    subset.begin_hpo_invocation(study)
    assert study.user_attrs["imputer_fit_legacy_baseline"] == 4
    assert subset.imputer_fit_metadata() == {
        "imputer_fit_calls": 0,
        "imputer_fit_calls_cumulative": 6,
        "imputer_fit_scope_sha256": _scope_digest([]),
    }
    next_trial = study.ask()
    subset.begin_hpo_trial(next_trial)
    subset.fit_input_imputer_for_samples([0])
    assert next_trial.user_attrs["imputer_fit_calls"] == 1
    assert next_trial.user_attrs["imputer_fit_scope_sha256"] == _scope_digest([[10]])
    assert cumulative_imputer_fits(study) == 7


@pytest.mark.parametrize("bad_count", [True, -1, 1.5, "3"])
@pytest.mark.parametrize("location", ["legacy", "trial"])
def test_corrupt_trial_owned_count_fails_closed(bad_count: object, location: str) -> None:
    study = optuna.create_study()
    if location == "legacy":
        study.set_user_attr("imputer_fit_legacy_baseline", bad_count)
    else:
        study.ask().set_user_attr("imputer_fit_calls", bad_count)
    with pytest.raises(ValueError, match="^invalid persisted imputer fit count$"):
        _ = cumulative_imputer_fits(study)


def test_missing_trial_owner_refuses_after_successful_underlying_fit() -> None:
    source = _RecordingDataset()
    study = optuna.create_study()
    subset = ForecastingTrainPoolSubset(source, [10, 20, 30])
    subset.begin_hpo_invocation(study)
    with pytest.raises(RuntimeError, match="^HPO imputer fit requires a trial owner$"):
        subset.fit_input_imputer_for_samples([0])
    assert source.fit_scopes == [[10]]
    assert subset.imputer_fit_calls == 1
    assert subset.imputer_fit_scope_sha256 == _scope_digest([[10]])
    assert "imputer_fit_calls_cumulative" not in study.user_attrs
    assert cumulative_imputer_fits(study) == 0


def test_trial_owner_requires_only_structural_attribute_writer() -> None:
    attrs: dict[str, object] = {}

    class TrialWriter:
        def set_user_attr(self, key: str, value: object) -> None:
            attrs[key] = value

    subset = ForecastingTrainPoolSubset(_RecordingDataset(), [10, 20, 30])
    with pytest.raises(TypeError, match="HPO imputer trial must support user attributes"):
        subset.begin_hpo_trial(object())
    subset.begin_hpo_trial(TrialWriter())
    subset.fit_input_imputer_for_samples([0])
    assert attrs == {
        "imputer_fit_calls": 1,
        "imputer_fit_scope_sha256": _scope_digest([[10]]),
    }


class _ForecastDataset(Dataset[tuple[torch.Tensor, torch.Tensor, dict[str, int]]]):
    """Small deterministic multiwell data with genuine train-only median fits."""

    input_window = 4
    gap = 0
    _target_col_idx = 0

    def __init__(self, _config: str, *, horizon: int, **_kwargs: Any) -> None:
        self.horizon = horizon
        self._samples = [(well, start) for well in range(2) for start in range(40)]
        self.fit_scopes: list[list[int]] = []
        values = np.arange(len(self) * self.input_window, dtype=np.float32)
        self._raw_features = values.reshape(len(self), self.input_window, 1) / 100
        self._raw_features[:, 0, 0] = np.nan
        self._features = self._raw_features.copy()

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int):
        well, start = self._samples[index]
        return (
            torch.from_numpy(self._features[index].copy()),
            torch.arange(self.horizon, dtype=torch.float32) + index + 1,
            {"well_idx": well, "target_start": start + self.input_window},
        )

    def fit_input_imputer_for_samples(self, sample_indices: list[int]) -> None:
        fill = float(np.nanmedian(self._raw_features[sample_indices]))
        self._features = np.where(np.isnan(self._raw_features), fill, self._raw_features)
        self.fit_scopes.append(list(sample_indices))


class _TinyForecastModel(DummyModel):
    def __init__(
        self, *, task: str, n_vars: int, horizon: int, window_size: int,
        lr: float = 0.01, **_kwargs: Any,
    ) -> None:
        super().__init__(task=task, n_vars=n_vars, horizon=horizon,
                         window_size=window_size, lr=lr)


class _OneEpochRunner(experiment.ExperimentRunner):
    def __init__(self, *, cfg: DictConfig, **kwargs: Any) -> None:
        cfg = deepcopy(cfg)
        cfg.training.max_epochs = 1
        super().__init__(cfg=cfg, **kwargs)


@pytest.mark.parametrize("dataset_name,dataset_attr", [
    ("ganymede", "GanymedeDataset"),
    ("spe_berg", "SPEBergDataset"),
    ("volve", "VolveDataset"),
])
def test_flows_record_real_fold_fits_through_resume_and_zero_trial_finalize(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    dataset_name: str, dataset_attr: str,
) -> None:
    sources: list[_ForecastDataset] = []

    def make_dataset(*args: Any, **kwargs: Any) -> _ForecastDataset:
        source = _ForecastDataset(*args, **kwargs)
        sources.append(source)
        return source

    monkeypatch.setattr(run_optuna_hpo, dataset_attr, make_dataset)
    monkeypatch.setattr(run_optuna_hpo, f"_get_{dataset_name}_models", lambda: {
        "lstm": {"class": _TinyForecastModel, "config": "configs/models/lstm.yaml",
                 "kwargs": {"task": "forecasting", "n_vars": 1,
                            "horizon": 7, "window_size": 4}},
    })
    monkeypatch.setattr(experiment, "ExperimentRunner", _OneEpochRunner)
    monkeypatch.setattr(experiment, "_setup_mlflow", lambda _cfg: False)

    def measured_mae(predictions: np.ndarray, targets: np.ndarray, **_kwargs: Any):
        # Keep real model predictions and training. The unrelated production
        # MASE payload currently emits fields its Optuna parser rejects; this
        # test targets subset/fold/study wiring, not that metric schema.
        return {"mae": float(np.mean(np.abs(predictions - targets)))}

    monkeypatch.setattr(MetricRegistry, "compute_forecasting", measured_mae)
    flow = getattr(run_optuna_hpo, f"run_{dataset_name}_hpo")
    cumulative = 0
    for invocation, requested in enumerate([1, 1, 0]):
        result = flow("lstm", "h7", requested, "cpu", storage_dir=tmp_path,
                      resume=invocation > 0, preprocessing_profile="A1_missing_robust")
        hpo = result["hpo"]
        source = sources[-1]
        groups = np.array([well for well, _ in source._samples])
        pool, heldout = GroupedTemporalHoldoutSplitter(
            test_ratio=0.2, groups=groups, gap=7,
        ).split(len(source))
        splits = GroupedExpandingWindowCV(
            groups=groups[pool], n_splits=3, gap=7,
        ).get_splits(len(pool))
        expected_scopes = [pool[train].tolist() for train, _ in splits]
        hpo_scopes = expected_scopes if requested else []
        fit_calls = len(hpo_scopes)
        cumulative += fit_calls
        # The real nested runner fits its three folds then the full pool.
        # Neither nested fits nor a pre-fit may inflate the HPO counter.
        assert source.fit_scopes == hpo_scopes + expected_scopes + [pool.tolist()]
        assert hpo["imputer_fit_calls"] == fit_calls
        assert (fit_calls > 0) is bool(requested)
        assert hpo["imputer_fit_scope_sha256"] == _scope_digest(hpo_scopes)
        assert hpo["imputer_fit_calls_cumulative"] == cumulative > 0
        assert all(set(scope).isdisjoint(heldout) for scope in source.fit_scopes)
        for scope, (_, validation) in zip(hpo_scopes, splits):
            assert set(scope).isdisjoint(pool[validation])
            assert set(scope) < set(pool)
        assert np.isfinite(result["test_metrics"]["mae"])
        assert np.isfinite(result["cv_aggregate"]["mae_mean"])
        db_path, = tmp_path.glob("*.db")
        study, = optuna.get_all_study_summaries(storage=f"sqlite:///{db_path}")
        loaded = optuna.load_study(study_name=study.study_name,
                                   storage=f"sqlite:///{db_path}")
        assert loaded.user_attrs["imputer_fit_calls_cumulative"] == cumulative
        assert hpo["n_trials_total"] == len(loaded.trials) == min(invocation + 1, 2)
        if requested:
            assert loaded.trials[-1].user_attrs["observed_fold_count"] == fit_calls


def test_pruned_trial_retains_only_fits_actually_performed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _ForecastDataset("unused", horizon=1)
    subset = ForecastingTrainPoolSubset(source, [10, 20, 30])
    study = optuna.create_study(pruner=optuna.pruners.ThresholdPruner(upper=0))
    monkeypatch.setattr(optuna_utils, "create_study", lambda *args, **kwargs: study)

    class PruningRunner:
        def __init__(self, *, dataset: ForecastingTrainPoolSubset[object], **_kwargs: Any):
            self.dataset = dataset

        def run(self, *, use_mlflow: bool, fold_callback: Any) -> None:
            self.dataset.fit_input_imputer_for_samples([0])
            fold_callback(0, [{"metrics": {"mae": 1.0}}])
            raise AssertionError("pruning must stop before the next fold")

    monkeypatch.setattr(experiment, "ExperimentRunner", PruningRunner)
    cv = GroupedExpandingWindowCV(groups=[0, 0, 0], n_splits=2)
    with pytest.raises(optuna_utils.HpoClaimContractError) as raised:
        optuna_utils.run_hpo(model_class=_TinyForecastModel, dataset=subset,
                             cv_strategy=cv, cfg=OmegaConf.create({}),
                             model_kwargs={}, primary_metric="mae", n_trials=1)
    assert raised.value.code == "no_complete_trials"
    assert study.trials[0].state is optuna.trial.TrialState.PRUNED
    assert source.fit_scopes == [[10]]
    assert subset.imputer_fit_calls == 1
    assert study.user_attrs["imputer_fit_calls_cumulative"] == 1
    subset.begin_hpo_invocation(study)
    assert subset.imputer_fit_calls == 0
    assert subset.imputer_fit_calls_cumulative == 1
    assert subset.imputer_fit_scope_sha256 == _scope_digest([])
