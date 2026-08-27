from __future__ import annotations

from dataclasses import dataclass

import torch
from omegaconf import OmegaConf

from offshore_dl.training.experiment import ExperimentRunner, NormalizedSubset


@dataclass
class TinyForecastingDataset:
    values: list[float]

    n_vars: int = 1
    horizon: int = 1
    input_window: int = 2
    gap: int = 0
    _target_col_idx: int = 0

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int):
        value = float(self.values[index])
        features = torch.tensor([[value], [value]], dtype=torch.float32)
        target = torch.tensor([value], dtype=torch.float32)
        metadata = {"well_idx": 0, "target_start": index, "start_idx": index}
        return features, target, metadata


def _runner(profile: str | None) -> ExperimentRunner:
    dataset = TinyForecastingDataset([0.0, 1.0, 2.0, 1000.0])
    cfg = OmegaConf.create({"training": {"batch_size": 2, "max_epochs": 1}, "device": "cpu"})
    return ExperimentRunner(
        model_class=object,
        dataset=dataset,
        cv_strategy=object(),
        cfg=cfg,
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 1, "window_size": 2},
        forecasting_preprocessing_profile=profile,
    )


def test_forecasting_profile_fit_uses_only_supplied_train_indices() -> None:
    runner = _runner("A1_missing_robust")

    transform = runner._fit_feature_transform([0, 1, 2], task="forecasting")

    assert transform is not None
    assert transform.metadata()["fit_indices_count"] == 3
    assert transform.metadata()["transform_fit_scope"] == "train_only"
    # The held-out outlier (1000) is not part of fit statistics.
    assert transform.scaler is not None
    assert transform.scaler.stats_["v0"].median == 1.0


def test_normalized_subset_applies_prefit_transform_without_refitting() -> None:
    runner = _runner("A1_missing_robust")
    transform = runner._fit_feature_transform([0, 1, 2], task="forecasting")
    mean, std = runner._feature_stats([0, 1, 2], transform)
    subset = NormalizedSubset(
        runner.dataset,
        [3],
        mean,
        std,
        feature_transform=transform,
    )

    features, _target, metadata = subset[0]

    assert features.shape[-1] == 1
    assert metadata["target_start"] == 3
    # 1000 is clipped and robust-scaled by train-only statistics, then not
    # standardized a second time because the profile handles feature scaling.
    assert float(features.max()) < 10.0


def test_optuna_objective_threads_forecasting_preprocessing_profile(monkeypatch) -> None:
    from offshore_dl.training.optuna_utils import OptunaObjective

    captured = {}

    class FakeTrial:
        def set_user_attr(self, key, value) -> None:
            del key, value

    class FakeRunner:
        def __init__(self, *args, **kwargs):
            captured["runner_kwargs"] = kwargs

        def run(self, **_kwargs):
            return {
                "fold_results": [{"metrics": {"mae": 1.23}}],
                "planned_fold_count": 1,
            }

    monkeypatch.setattr("offshore_dl.training.experiment.ExperimentRunner", FakeRunner)

    objective = OptunaObjective(
        model_class=object,
        dataset=TinyForecastingDataset([0.0, 1.0]),
        cv_strategy=object(),
        base_cfg=OmegaConf.create({"training": {"max_epochs": 1}}),
        model_kwargs={"task": "forecasting", "n_vars": 1},
        primary_metric="mae",
        forecasting_preprocessing_profile="A1_missing_robust",
    )

    value = objective(trial=FakeTrial())

    assert value == 1.23
    assert (
        captured["runner_kwargs"]["forecasting_preprocessing_profile"]
        == "A1_missing_robust"
    )
