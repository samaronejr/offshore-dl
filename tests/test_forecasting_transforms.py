from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from offshore_dl.data.forecasting_transforms import (
    RobustClipScaler,
    add_missingness_indicators,
    dct_window_features,
)
from offshore_dl.evaluation.cv import TemporalSplitCV
from offshore_dl.models.base import BaseModel
from offshore_dl.training.experiment import ExperimentRunner, NormalizedSubset


class _FinalForecastDataset(torch.utils.data.Dataset):
    def __len__(self) -> int:
        return 12

    def __getitem__(self, index: int):
        value = float(index + 1) if index < 10 else float((index - 9) * 1000)
        return (
            torch.full((2, 1), value),
            torch.tensor([float(index + 1)]),
            {"index": index, "target_start": index, "well_id": "well-a"},
        )


class _RecordingForecastModel(BaseModel):
    instances: list[_RecordingForecastModel] = []

    def __init__(self, task: str, n_vars: int, horizon: int) -> None:
        super().__init__(task=task, n_vars=n_vars)
        self.horizon = horizon
        self.weight = nn.Parameter(torch.tensor(0.0))
        self.seen_indices: list[int] = []
        self.validation_calls = 0
        type(self).instances.append(self)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features[:, -1, : self.horizon] * self.weight

    def training_step(self, batch: tuple) -> torch.Tensor:
        self.seen_indices.extend(int(index) for index in batch[2]["index"].tolist())
        return super().training_step(batch)

    def validation_step(self, batch: tuple) -> dict:
        self.validation_calls += 1
        return super().validation_step(batch)

    def configure_optimizers(self, _cfg=None) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.001)


def test_missingness_indicators_distinguish_missing_absent_and_true_zero() -> None:
    frame = pd.DataFrame({"installed": [0.0, np.nan, 2.0]})

    transformed = add_missingness_indicators(
        frame,
        expected_columns=["installed", "absent_sensor"],
    )

    assert transformed["installed"].tolist()[0] == 0.0
    assert transformed["installed__was_missing"].tolist() == [0.0, 1.0, 0.0]
    assert transformed["installed__was_absent"].tolist() == [0.0, 0.0, 0.0]
    assert transformed["absent_sensor__was_missing"].tolist() == [1.0, 1.0, 1.0]
    assert transformed["absent_sensor__was_absent"].tolist() == [1.0, 1.0, 1.0]
    assert transformed["absent_sensor"].isna().all()


def test_robust_clip_scaler_fits_train_only_and_does_not_update_on_eval() -> None:
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    eval_frame = pd.DataFrame({"x": [1000.0, -1000.0]})

    scaler = RobustClipScaler(columns=["x"], scale_mode="robust", clip_iqr=1.0).fit(train)
    before = scaler.metadata()
    transformed = scaler.transform(eval_frame)
    after = scaler.metadata()

    assert before == after
    stats = scaler.stats_["x"]
    expected_high = (stats.upper - stats.center) / stats.scale
    expected_low = (stats.lower - stats.center) / stats.scale
    assert transformed["x"].iloc[0] == pytest.approx(expected_high)
    assert transformed["x"].iloc[1] == pytest.approx(expected_low)
    assert stats.median == pytest.approx(1.5)


def test_standard_scaler_uses_train_statistics_only() -> None:
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    eval_frame = pd.DataFrame({"x": [2.0]})

    scaler = RobustClipScaler(columns=["x"], scale_mode="standard", clip_iqr=None).fit(train)
    transformed = scaler.transform(eval_frame)

    assert scaler.stats_["x"].mean == pytest.approx(2.0)
    assert transformed["x"].iloc[0] == pytest.approx(0.0)


def test_transform_before_fit_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="fit before transform"):
        RobustClipScaler(columns=["x"]).transform(pd.DataFrame({"x": [1.0]}))


def test_dct_window_features_shape_and_constant_signal_energy() -> None:
    window = np.ones((8, 2), dtype=np.float32)

    coeffs = dct_window_features(window, n_coeffs=3)

    assert coeffs.shape == (6,)
    # Constant signals should have near-zero non-DC coefficients per variable.
    assert coeffs[1] == pytest.approx(0.0, abs=1e-6)
    assert coeffs[2] == pytest.approx(0.0, abs=1e-6)
    assert coeffs[4] == pytest.approx(0.0, abs=1e-6)
    assert coeffs[5] == pytest.approx(0.0, abs=1e-6)


def test_final_retrain_fits_forecasting_transform_and_targets_on_full_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    cfg = OmegaConf.create(
        {
            "training": {
                "batch_size": 4,
                "max_epochs": 1,
                "gradient_clip_val": 0.0,
                "scheduler": None,
            }
        }
    )
    runner = ExperimentRunner(
        model_class=_RecordingForecastModel,
        dataset=_FinalForecastDataset(),
        cv_strategy=TemporalSplitCV(train_ratio=0.7),
        cfg=cfg,
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 1},
        forecasting_preprocessing_profile="A1_missing_robust",
    )
    monkeypatch.setattr(
        runner,
        "_run_fold",
        lambda fold_idx, *args, **kwargs: {
            "fold_idx": fold_idx,
            "metrics": {"mae": 1.0},
            "history": {"best_epoch": 0},
        },
    )
    target_stat_indices: list[int] = []
    compute_target_stats = NormalizedSubset.compute_target_stats_with_metadata

    def record_target_stats(dataset, indices, max_samples=10000):
        target_stat_indices.extend(indices)
        return compute_target_stats(dataset, indices, max_samples=max_samples)

    monkeypatch.setattr(
        NormalizedSubset,
        "compute_target_stats_with_metadata",
        staticmethod(record_target_stats),
    )
    _RecordingForecastModel.instances.clear()

    # When
    result = runner.run_nested(np.arange(10), np.arange(10, 12), use_mlflow=False)

    # Then
    model = _RecordingForecastModel.instances[-1]
    assert sorted(model.seen_indices) == list(range(10))
    assert model.seen_indices.count(9) == 1
    assert model.validation_calls == 0
    assert target_stat_indices == list(range(10))
    assert result["retrain_history"]["epoch_budget"] == 1
    assert result["target_normalization_metadata"]["target_stats_sampled_horizons"] == 10
    metadata = result["preprocessing_metadata"]
    assert metadata["fit_indices_count"] == 10
    assert metadata["scaler"]["columns"]["v0"]["median"] == pytest.approx(5.5)
