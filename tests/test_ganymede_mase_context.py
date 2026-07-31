from __future__ import annotations

from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from tests.exact_dataset_suite_support import config_path
from tests.forecasting_well_selection_r2_support import configured_fixture


def test_check_ganymede_baseline_passes_subsampled_mase_context(
    monkeypatch,
    tmp_path: Path,
) -> None:
    from offshore_dl.evaluation import check
    from offshore_dl.evaluation import baselines
    from offshore_dl.evaluation import cv
    from offshore_dl.evaluation import metrics as metrics_module

    captured: list[dict] = []

    class FakeGanymedeDataset:
        cfg = OmegaConf.create({"data": {"forecasting": {"mase_seasonal_period": 2}}})
        horizon = 3
        target_col_idx = 0
        _target_col_idx = 0

        def __len__(self) -> int:
            return 900

        def __getitem__(self, index: int):
            features = np.full((4, 1), index, dtype=np.float32)
            target = np.array([index, index + 1, index + 2], dtype=np.float32)
            metadata = {"well_idx": index % 2, "target_start": index * 10}
            return _FakeTensor(features), _FakeTensor(target), metadata

    class FakeCV:
        def __init__(self, n_splits: int, min_train_ratio: float) -> None:
            self.n_splits = n_splits
            self.min_train_ratio = min_train_ratio

        def get_splits(self, n_samples: int):
            return [(np.arange(600), np.arange(600, 850))]

    class FakeBaseline:
        def __init__(self, period: int) -> None:
            self.period = period

        def fit(self, _x_train, _y_train) -> None:
            return None

        def predict(self, x_val, *, horizon: int, target_channel_index: int) -> np.ndarray:
            return np.zeros((len(x_val), horizon), dtype=np.float32)

    def fake_compute(task: str, predictions, targets, **kwargs) -> dict:
        captured.append(kwargs)
        return {"mae": 1.0, "rmse": 1.0, "r2": 0.0, "mase": 1.0}

    monkeypatch.setattr(
        "offshore_dl.data.datasets.GanymedeDataset",
        lambda *_args, **_kwargs: FakeGanymedeDataset(),
    )
    monkeypatch.setattr(cv, "ExpandingWindowCV", FakeCV)
    monkeypatch.setattr(baselines, "SeasonalNaiveBaseline", FakeBaseline)
    monkeypatch.setattr(metrics_module.MetricRegistry, "compute", staticmethod(fake_compute))

    check._run_ganymede_baseline(tmp_path)

    assert len(captured) == 1
    kwargs = captured[0]
    np.testing.assert_array_equal(kwargs["groups"], np.arange(600, 800) % 2)
    np.testing.assert_array_equal(kwargs["order"], np.arange(600, 800) * 10)
    np.testing.assert_array_equal(kwargs["y_train_groups"], np.arange(500) % 2)
    np.testing.assert_array_equal(kwargs["y_train_order"], np.arange(500) * 10)


def test_lightgbm_evaluate_split_passes_supervised_mase_context(monkeypatch) -> None:
    from scripts import run_ganymede_lightgbm as lightgbm

    captured: list[dict] = []
    data = lightgbm.SupervisedData(
        X=np.arange(24, dtype=np.float32).reshape(6, 4),
        y=np.arange(12, dtype=np.float32).reshape(6, 2),
        groups=np.array([0, 0, 1, 1, 1, 0], dtype=np.int32),
        feature_names=["a", "b", "c", "d"],
        sample_meta=[
            {"well_name": "a", "well_idx": 0, "target_start": 20},
            {"well_name": "a", "well_idx": 0, "target_start": 10},
            {"well_name": "b", "well_idx": 1, "target_start": 50},
            {"well_name": "b", "well_idx": 1, "target_start": 40},
            {"well_name": "b", "well_idx": 1, "target_start": 30},
            {"well_name": "a", "well_idx": 0, "target_start": 0},
        ],
    )

    def fake_fit_multioutput(_x, y, _params):
        return [object() for _ in range(y.shape[1])]

    def fake_predict_multioutput(_models, x) -> np.ndarray:
        return np.zeros((len(x), 2), dtype=np.float32)

    def fake_compute(task: str, predictions, targets, **kwargs) -> dict:
        captured.append(kwargs)
        return {"mae": 1.0, "rmse": 1.0, "r2": 0.0, "mase": 1.0}

    monkeypatch.setattr(lightgbm, "_fit_multioutput_lgbm", fake_fit_multioutput)
    monkeypatch.setattr(lightgbm, "_predict_multioutput", fake_predict_multioutput)
    monkeypatch.setattr(lightgbm.MetricRegistry, "compute", staticmethod(fake_compute))

    train_idx = np.array([1, 2, 5], dtype=np.int64)
    eval_idx = np.array([3, 4], dtype=np.int64)
    lightgbm._evaluate_split(data, train_idx, eval_idx, {}, 2)

    assert len(captured) == 1
    kwargs = captured[0]
    np.testing.assert_array_equal(kwargs["groups"], np.array([1, 1], dtype=np.int32))
    np.testing.assert_array_equal(kwargs["order"], np.array([40, 30]))
    np.testing.assert_array_equal(kwargs["y_train_groups"], np.array([0, 1, 0], dtype=np.int32))
    np.testing.assert_array_equal(kwargs["y_train_order"], np.array([10, 50, 0]))


def test_lightgbm_loads_exact_selected_paths_and_preserves_slash_ids(
    tmp_path: Path,
) -> None:
    from scripts import run_ganymede_lightgbm as lightgbm
    from offshore_dl.data.forecasting_well_selection import (
        resolve_forecasting_well_selection,
    )

    eligible = ("49/22-Z01Z", "49/22-Z02Z")
    cfg = configured_fixture(tmp_path, "ganymede", eligible, ("stale-well",))
    selection = resolve_forecasting_well_selection(cfg, "multi_well", None)

    frames = lightgbm.load_selected_well_frames(
        config_path(cfg, "data.paths.processed"), selection
    )

    assert tuple(name for name, _frame in frames) == eligible


class _FakeTensor:
    def __init__(self, value: np.ndarray) -> None:
        self._value = value

    def numpy(self) -> np.ndarray:
        return self._value
