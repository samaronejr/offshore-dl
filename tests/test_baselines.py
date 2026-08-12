"""Tests for naive baseline models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset
from typing_extensions import override

from offshore_dl.evaluation import check
from offshore_dl.evaluation.baselines import (
    MajorityClassBaseline,
    MeanReconstructionBaseline,
    SeasonalNaiveBaseline,
)
from offshore_dl.evaluation.classification_scores import AucPrInputError


# ═══════════════════════════════════════════════════════════════════
# MajorityClassBaseline Tests
# ═══════════════════════════════════════════════════════════════════


class TestMajorityClassBaseline:
    """Tests for majority class prediction."""

    def test_predicts_majority_class(self) -> None:
        y_train = np.array([0, 0, 0, 1, 1, 2])  # 0 is majority
        baseline = MajorityClassBaseline()
        baseline.fit(np.zeros(len(y_train)), y_train)
        preds = baseline.predict(np.zeros(5))
        assert np.all(preds == 0)

    def test_all_same_class(self) -> None:
        y_train = np.array([3, 3, 3, 3])
        baseline = MajorityClassBaseline()
        baseline.fit(np.zeros(4), y_train)
        preds = baseline.predict(np.zeros(10))
        assert np.all(preds == 3)

    def test_predict_before_fit_raises(self) -> None:
        baseline = MajorityClassBaseline()
        with pytest.raises(RuntimeError):
            baseline.predict(np.zeros(5))

    def test_output_shape(self) -> None:
        baseline = MajorityClassBaseline()
        baseline.fit(np.zeros(10), np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 0]))
        preds = baseline.predict(np.zeros(7))
        assert preds.shape == (7,)

    def test_3w_majority_producer_uses_instancia_for_edr(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        rows = [
            f"{fold},{class_id}/instance-{fold}-{class_id}"
            for fold in range(5)
            for class_id in (0, 1)
        ]
        fold_path = tmp_path / "data/raw/3w/folds/folds_clf_02.csv"
        fold_path.parent.mkdir(parents=True)
        _ = fold_path.write_text(
            "fold,instancia\n" + "\n".join(rows) + "\n"
        )
        monkeypatch.chdir(tmp_path)

        result = check.run_3w_baseline(tmp_path)

        folds = result["folds"]
        assert isinstance(folds, list)
        for fold in folds:
            assert isinstance(fold, dict)
            assert fold["edr_valid"] is True
            assert fold["edr_event_count"] == 1
            assert fold["edr_detected_event_count"] == 0
        encoded = (tmp_path / "3w_majority_baseline.json").read_text()
        assert json.loads(encoded)["folds"] == folds


class _MomentDataset(Dataset[tuple[torch.Tensor, int, dict[str, str]]]):
    _labels: tuple[int, ...] = (0, 1, 0, 1)

    def __len__(self) -> int:
        return len(self._labels)

    @override
    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict[str, str]]:
        label = self._labels[index]
        signal = -1.0 if label == 0 else 1.0
        return (
            torch.full((1, 2), signal),
            label,
            {"instance_id": f"moment-{index}"},
        )


@dataclass(frozen=True, slots=True)
class _MomentOutput:
    logits: torch.Tensor


class _MomentModel(torch.nn.Module):
    head: torch.nn.Parameter

    def __init__(self) -> None:
        super().__init__()
        self.head = torch.nn.Parameter(torch.zeros(2))

    def init(self) -> None:
        pass

    @override
    def forward(self, features: torch.Tensor) -> _MomentOutput:
        signal = features[:, 0, 0]
        logits = torch.stack((-signal, signal), dim=1) + self.head
        return _MomentOutput(logits)


class _MomentPipeline:
    @staticmethod
    def from_pretrained(
        _model_name: str,
        *,
        model_kwargs: dict[str, str | int],
    ) -> _MomentModel:
        assert model_kwargs["task_name"] == "classification"
        return _MomentModel()


class _NonfiniteMomentModel(_MomentModel):
    @override
    def forward(self, features: torch.Tensor) -> _MomentOutput:
        output = super().forward(features)
        return _MomentOutput(output.logits * float("nan"))


class _NonfiniteMomentPipeline:
    @staticmethod
    def from_pretrained(
        _model_name: str,
        *,
        model_kwargs: dict[str, str | int],
    ) -> _NonfiniteMomentModel:
        assert model_kwargs["task_name"] == "classification"
        return _NonfiniteMomentModel()


def test_moment_run_publishes_auc_pr_from_local_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from offshore_dl.models import moment_wrapper

    # Given
    monkeypatch.setattr(moment_wrapper, "_MOMENT_AVAILABLE", True)
    monkeypatch.setattr(moment_wrapper, "MOMENTPipeline", _MomentPipeline, raising=False)
    classifier = moment_wrapper.MomentClassifier(
        n_classes=2,
        n_vars=1,
        window_size=2,
    )

    # When
    result = classifier.run(
        _MomentDataset(),
        (0, 1),
        (2, 3),
        epochs=1,
        batch_size=2,
    )

    # Then
    metrics = result["metrics"]
    assert metrics["auc_pr"] == 1.0
    assert metrics["auc_pr_valid"] is True
    assert metrics["auc_pr_expected_class_count"] == 2
    assert metrics["auc_pr_valid_class_count"] == 2
    assert metrics["auc_pr_coverage"] == 1.0
    assert metrics["auc_pr_unavailable_reason"] is None


def test_moment_run_rejects_nonfinite_local_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from offshore_dl.models import moment_wrapper

    # Given
    monkeypatch.setattr(moment_wrapper, "_MOMENT_AVAILABLE", True)
    monkeypatch.setattr(
        moment_wrapper,
        "MOMENTPipeline",
        _NonfiniteMomentPipeline,
        raising=False,
    )
    classifier = moment_wrapper.MomentClassifier(
        n_classes=2,
        n_vars=1,
        window_size=2,
    )

    # When / Then
    with pytest.raises(AucPrInputError, match="finite real scores required"):
        _ = classifier.run(
            _MomentDataset(),
            (0, 1),
            (2, 3),
            epochs=1,
            batch_size=2,
        )


# ═══════════════════════════════════════════════════════════════════
# SeasonalNaiveBaseline Tests
# ═══════════════════════════════════════════════════════════════════


class TestSeasonalNaiveBaseline:
    """Tests for seasonal naive forecasting."""

    def test_seasonal_naive_period_one_predicts_persistence_from_sample_context(self) -> None:
        baseline = SeasonalNaiveBaseline(period=1)
        X_val = np.array([[[10.0], [11.0], [12.0]]])
        preds = baseline.predict(X_val, horizon=3, target_channel_index=0)
        np.testing.assert_array_equal(preds, np.array([[12.0, 12.0, 12.0]]))

    def test_seasonal_naive_period_two_repeats_lagged_context_across_horizon(self) -> None:
        baseline = SeasonalNaiveBaseline(period=2)
        X_val = np.array([[[10.0], [11.0], [12.0]]])
        preds = baseline.predict(X_val, horizon=3, target_channel_index=0)
        np.testing.assert_array_equal(preds, np.array([[11.0, 12.0, 11.0]]))

    def test_seasonal_naive_raises_when_period_exceeds_context(self) -> None:
        baseline = SeasonalNaiveBaseline(period=4)
        X_val = np.array([[[10.0], [11.0], [12.0]]])
        with pytest.raises(ValueError, match="period"):
            baseline.predict(X_val, horizon=3, target_channel_index=0)

    def test_repeats_period(self) -> None:
        y_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        baseline = SeasonalNaiveBaseline(period=7)
        baseline.fit(np.zeros(7), y_train)
        preds = baseline.predict(np.zeros(14))
        expected = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        np.testing.assert_array_almost_equal(preds, expected)

    def test_uses_last_period(self) -> None:
        y_train = np.array([10.0, 20.0, 30.0, 1.0, 2.0, 3.0])
        baseline = SeasonalNaiveBaseline(period=3)
        baseline.fit(np.zeros(6), y_train)
        preds = baseline.predict(np.zeros(3))
        np.testing.assert_array_almost_equal(preds, [1.0, 2.0, 3.0])

    def test_predict_before_fit_raises(self) -> None:
        baseline = SeasonalNaiveBaseline()
        with pytest.raises(RuntimeError):
            baseline.predict(np.zeros(5))

    def test_output_length(self) -> None:
        baseline = SeasonalNaiveBaseline(period=7)
        baseline.fit(np.zeros(30), np.arange(30, dtype=float))
        preds = baseline.predict(np.zeros(15))
        assert len(preds) == 15

    def test_forecasting_sample_context_uses_metadata_keys_before_fallbacks(self) -> None:
        class FakeDataset:
            def __init__(self) -> None:
                self.metadata: list[dict[str, str | int]] = [
                    {"well_id": "well-a", "well_idx": 99, "target_start": 10},
                    {"well_name": "well-b", "well_idx": 98, "start_idx": 20},
                    {"well_idx": 3, "target_start": 30},
                ]

            def __getitem__(
                self,
                index: int,
            ) -> tuple[None, None, dict[str, str | int]]:
                return None, None, self.metadata[index]

        groups, order = check._forecasting_sample_context(
            FakeDataset(), np.array([0, 1, 2])
        )

        np.testing.assert_array_equal(groups, np.array(["well-a", "well-b", 3], dtype=object))
        np.testing.assert_array_equal(order, np.array([10, 20, 30]))

    def test_seasonal_naive_ganymede_check_passes_validation_context_to_baseline(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        tmp_path,
    ) -> None:
        calls = {}

        class FakeConfig:
            data = type("DataConfig", (), {"forecasting": {"mase_seasonal_period": 2}})()

        class FakeDataset:
            cfg = FakeConfig()
            horizon = 2
            target_col_idx = 0

            def __init__(self, *_args, **_kwargs) -> None:
                self.samples = [
                    (np.array([[1.0], [2.0], [3.0]]), np.array([4.0, 5.0])),
                    (np.array([[10.0], [11.0], [12.0]]), np.array([13.0, 14.0])),
                    (np.array([[20.0], [21.0], [22.0]]), np.array([23.0, 24.0])),
                    (np.array([[30.0], [31.0], [32.0]]), np.array([33.0, 34.0])),
                ]

            def __len__(self) -> int:
                return len(self.samples)

            def __getitem__(self, idx):
                import torch

                x, y = self.samples[idx]
                return torch.from_numpy(x), torch.from_numpy(y), {}

        class FakeCV:
            def __init__(self, *_args, **_kwargs) -> None:
                pass

            def get_splits(self, _n_samples: int):
                return [(np.array([0, 1]), np.array([2, 3]))]

        class CapturingBaseline:
            def __init__(self, period: int) -> None:
                calls["period"] = period

            def fit(self, X_train, y_train) -> None:
                calls["fit_X_shape"] = np.asarray(X_train).shape
                calls["fit_y_shape"] = np.asarray(y_train).shape

            def predict(self, X_val, *, horizon: int, target_channel_index: int):
                calls["predict_X"] = np.asarray(X_val)
                calls["horizon"] = horizon
                calls["target_channel_index"] = target_channel_index
                return np.zeros((len(X_val), horizon))

        def fake_compute(
            _task: str,
            y_pred,
            y_true,
            *,
            seasonal_period: int,
            y_train,
            groups,
            order,
            y_train_groups,
            y_train_order,
        ):
            calls["metric_pred_shape"] = np.asarray(y_pred).shape
            calls["metric_true_shape"] = np.asarray(y_true).shape
            calls["metric_train_shape"] = np.asarray(y_train).shape
            calls["groups"] = np.asarray(groups)
            calls["order"] = np.asarray(order)
            calls["y_train_groups"] = np.asarray(y_train_groups)
            calls["y_train_order"] = np.asarray(y_train_order)
            calls["seasonal_period"] = seasonal_period
            return {"mae": 0.0, "r2": 1.0, "mase": 0.0}

        monkeypatch.setattr("offshore_dl.data.datasets.GanymedeDataset", FakeDataset)
        monkeypatch.setattr("offshore_dl.evaluation.cv.ExpandingWindowCV", FakeCV)
        monkeypatch.setattr("offshore_dl.evaluation.baselines.SeasonalNaiveBaseline", CapturingBaseline)
        monkeypatch.setattr("offshore_dl.evaluation.metrics.MetricRegistry.compute", fake_compute)

        _ = check._run_ganymede_baseline(tmp_path)
        output = capsys.readouterr().out

        np.testing.assert_array_equal(
            calls["predict_X"],
            np.array([[[20.0], [21.0], [22.0]], [[30.0], [31.0], [32.0]]]),
        )
        assert "Ganymede: Seasonal Naive Baseline (period=2)" in output
        assert calls["horizon"] == 2
        assert calls["target_channel_index"] == 0
        assert calls["metric_pred_shape"] == (2, 2)
        assert calls["metric_true_shape"] == (2, 2)
        assert calls["metric_train_shape"] == (2, 2)
        np.testing.assert_array_equal(calls["groups"], np.array(["__single_series__", "__single_series__"], dtype=object))
        np.testing.assert_array_equal(calls["order"], np.array([2, 3]))
        np.testing.assert_array_equal(
            calls["y_train_groups"],
            np.array(["__single_series__", "__single_series__"], dtype=object),
        )
        np.testing.assert_array_equal(calls["y_train_order"], np.array([0, 1]))
        assert calls["seasonal_period"] == 2


# ═══════════════════════════════════════════════════════════════════
# MeanReconstructionBaseline Tests
# ═══════════════════════════════════════════════════════════════════


class TestMeanReconstructionBaseline:
    """Tests for mean reconstruction anomaly baseline."""

    def test_predicts_mean(self) -> None:
        X_train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        baseline = MeanReconstructionBaseline()
        baseline.fit(X_train)
        preds = baseline.predict(np.zeros((2, 2)))
        expected_mean = np.array([3.0, 4.0])
        np.testing.assert_array_almost_equal(preds[0], expected_mean)
        np.testing.assert_array_almost_equal(preds[1], expected_mean)

    def test_predict_before_fit_raises(self) -> None:
        baseline = MeanReconstructionBaseline()
        with pytest.raises(RuntimeError):
            baseline.predict(np.zeros((5, 3)))

    def test_output_shape(self) -> None:
        X_train = np.random.randn(100, 48, 11)  # (n_samples, window, n_vars)
        baseline = MeanReconstructionBaseline()
        baseline.fit(X_train)
        X_val = np.random.randn(20, 48, 11)
        preds = baseline.predict(X_val)
        assert preds.shape == X_val.shape

    def test_3d_input(self) -> None:
        """CDF-like 3D input (n_samples, window_size, n_vars)."""
        X_train = np.ones((50, 48, 11)) * 5.0
        baseline = MeanReconstructionBaseline()
        baseline.fit(X_train)
        preds = baseline.predict(np.zeros((10, 48, 11)))
        assert preds.shape == (10, 48, 11)
        # Mean over all samples and timesteps, per var → 5.0
        np.testing.assert_array_almost_equal(preds[0, 0, :], np.full(11, 5.0))
