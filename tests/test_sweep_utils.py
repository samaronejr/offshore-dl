"""Tests for shared production sweep helpers."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from scripts.sweep_utils import (
    _unwrap_eval_result,
    aggregate,
    resolve_dataset_cv_gap,
    split_metadata,
    zero_shot_evaluate,
)


class FakeForecastDataset:
    horizon = 7
    input_window = 90
    gap = 0
    window_size = 90
    _samples = [(0, i) for i in range(100)]

    def __init__(self) -> None:
        self.cfg = OmegaConf.create(
            {
                "data": {
                    "task": "forecasting",
                    "cv_gap_policy": "causal_horizon",
                    "cv_gap": None,
                    "forecasting": {
                        "input_window": 90,
                        "default_horizon": 30,
                        "gap": 0,
                    },
                }
            }
        )



def test_unwrap_eval_result_keeps_metrics_scalar_schema() -> None:
    eval_result = {
        "metrics": {"mae": 1.0, "mase_valid": True},
        "sample_indices": np.array([1, 2]),
        "predictions": np.array([[1.0], [2.0]]),
        "targets": np.array([[1.5], [2.5]]),
    }

    stored = _unwrap_eval_result(eval_result, fold_idx=3)

    assert stored["fold_idx"] == 3
    assert stored["metrics"] == {"mae": 1.0, "mase_valid": True}
    assert "predictions" not in stored["metrics"]
    assert "targets" not in stored["metrics"]
    assert stored["sample_indices"].tolist() == [1, 2]


def test_aggregate_keeps_metric_that_first_appears_after_fold_zero() -> None:
    fold_results = [
        {"fold_idx": 0, "metrics": {"mae": 1.0}, "sample_indices": np.array([0])},
        {
            "fold_idx": 1,
            "metrics": {"mae": 3.0, "r2": 0.5, "mase_valid": True},
            "sample_indices": np.array([1]),
        },
    ]

    metrics = aggregate(fold_results)

    assert metrics["mae_mean"] == pytest.approx(2.0)
    assert metrics["mae_std"] == pytest.approx(1.0)
    assert metrics["r2_mean"] == pytest.approx(0.5)
    assert metrics["r2_std"] is None
    assert metrics["r2_valid_count"] == 1
    assert metrics["r2_missing_count"] == 1
    assert metrics["r2_expected_count"] == 2
    assert metrics["r2_std_valid"] is False
    assert "mase_valid_mean" not in metrics



def test_split_metadata_records_active_forecasting_gap() -> None:
    dataset = FakeForecastDataset()

    assert resolve_dataset_cv_gap(dataset) == 7
    meta = split_metadata(dataset, n_train=80, n_test=20, n_cv_folds=3)

    assert meta["cv_gap_policy"] == "causal_horizon"
    assert meta["cv_gap"] == 7
    assert meta["outer_gap"] == 7
    assert meta["inner_gap"] == 7
    assert meta["raw_row_embargo_mode"] == "target_rows_only"


class FakeTrainContextDataset(FakeForecastDataset):
    _samples = [(0, i) for i in range(4)]

    def __init__(self) -> None:
        super().__init__()
        self.cfg.data.forecasting.mase_seasonal_period = 1
        self.targets = [10.0, 12.0, 14.0, 16.0]

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        target = torch.tensor([self.targets[index]], dtype=torch.float32)
        metadata = {"well_idx": 0, "target_start": index}
        return torch.zeros(1, dtype=torch.float32), target, metadata


class OffsetForecastModel:
    def predict(self, batch):
        _features, targets, _metadata = batch
        return targets + 1.0


def test_zero_shot_evaluate_uses_train_mase_context() -> None:
    dataset = FakeTrainContextDataset()

    result = zero_shot_evaluate(
        OffsetForecastModel(),
        dataset,
        indices=[2, 3],
        train_idx=[0, 1],
        batch_size=2,
    )

    metrics = result["metrics"]
    assert metrics["mase_denominator_source"] == "grouped_train"
    assert metrics["mase_uses_y_train"] is True
    assert metrics["mase"] == 0.5
