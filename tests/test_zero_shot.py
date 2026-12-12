"""Tests for zero-shot foundation model wrappers."""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from collections.abc import Sequence

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from omegaconf import OmegaConf
from torch.utils.data import Dataset
from typing_extensions import override

from offshore_dl.evaluation.classification_evaluation import ClassificationSample
from offshore_dl.evaluation.cv import TemporalSplitCV
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import MetricPayload
from offshore_dl.models import mantis_wrapper, tirex_classifier
from offshore_dl.models.base import BaseModel
from offshore_dl.models.chronos_wrapper import ChronosWrapper
from offshore_dl.models.mantis_wrapper import MantisClassifier
from offshore_dl.models.timesfm_wrapper import TimesFMWrapper
from offshore_dl.models.timesfm_wrapper import is_available as timesfm_available
from offshore_dl.models.tirex_classifier import TiRexClassifier
from offshore_dl.models.tirex_wrapper import TiRexWrapper
from offshore_dl.models.tirex_wrapper import is_available as tirex_available
from offshore_dl.training.experiment import ExperimentRunner


class _DummyChronosPipeline:
    def __init__(self) -> None:
        self.seen_devices: list[str] = []

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, **kwargs):
        context = [torch.as_tensor(item["target"]) for item in inputs]
        self.seen_devices.append(context[0].device.type)
        assert quantile_levels == [0.5]
        quantiles = [row[-1].expand(1, prediction_length, 1).clone() for row in context]
        return quantiles, [torch.zeros(1, prediction_length) for _ in context]


def _install_dummy_chronos(model: ChronosWrapper) -> _DummyChronosPipeline:
    pipeline = _DummyChronosPipeline()
    model._pipeline = pipeline
    return pipeline



# ═══════════════════════════════════════════════════════════════════
# Chronos
# ═══════════════════════════════════════════════════════════════════

class TestChronosWrapper:
    """Tests for ChronosWrapper zero-shot forecasting."""

    def test_classification_raises(self) -> None:
        with pytest.raises(ValueError, match="classification"):
            ChronosWrapper(task="classification", n_vars=10)

    def test_forecasting_forward_shape(self) -> None:
        model = ChronosWrapper(
            task="forecasting", n_vars=10, horizon=14, window_size=48,
            model_name="amazon/chronos-2",
        )
        _install_dummy_chronos(model)
        x = torch.ones(2, 48)  # raw histories, not feature tensors
        out = model(x)
        assert out.shape == (2, 14)

    def test_anomaly_forward_shape(self) -> None:
        model = ChronosWrapper(
            task="anomaly", n_vars=3, window_size=20,
            model_name="amazon/chronos-2",
        )
        _install_dummy_chronos(model)
        x = torch.randn(2, 20, 3)
        out = model(x)
        assert out.shape == (2, 20, 3)

    def test_training_step_warns(self) -> None:
        model = ChronosWrapper(task="forecasting", n_vars=5, horizon=10)
        batch = (torch.randn(2, 48, 5), torch.randn(2, 10), [{}] * 2)
        with pytest.warns(UserWarning, match="zero-shot"):
            loss = model.training_step(batch)
        assert loss.item() == 0.0

    def test_predict_returns_tensor(self) -> None:
        model = ChronosWrapper(
            task="forecasting", n_vars=5, horizon=10, window_size=30,
            model_name="amazon/chronos-2",
        )
        _install_dummy_chronos(model)
        batch = (torch.ones(2, 30), torch.ones(2, 10), [{}] * 2)
        preds = model.predict(batch)
        assert isinstance(preds, torch.Tensor)
        assert preds.shape == (2, 10)

    def test_configure_optimizers(self) -> None:
        model = ChronosWrapper(task="forecasting", n_vars=5, horizon=10)
        opt = model.configure_optimizers()
        assert isinstance(opt, torch.optim.SGD)

    def test_is_zero_shot_and_outputs_follow_input_device(self) -> None:
        model = ChronosWrapper(task="forecasting", n_vars=2, horizon=4, window_size=6)
        _install_dummy_chronos(model)
        x = torch.ones(3, 6)
        out = model(x)
        assert model.is_zero_shot is True
        assert out.device == x.device

    def test_forecasting_passes_cpu_context_to_pipeline(self) -> None:
        model = ChronosWrapper(task="forecasting", n_vars=2, horizon=4, window_size=6)
        pipeline = _install_dummy_chronos(model)
        x = torch.ones(3, 6)

        out = model(x)

        assert pipeline.seen_devices == ["cpu"]
        assert out.device == x.device

    def test_anomaly_passes_cpu_contexts_to_pipeline(self) -> None:
        model = ChronosWrapper(task="anomaly", n_vars=3, window_size=6)
        pipeline = _install_dummy_chronos(model)
        x = torch.randn(3, 6, 3)

        out = model(x)

        assert pipeline.seen_devices == ["cpu", "cpu", "cpu"]
        assert out.device == x.device

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_input_passes_cpu_context_and_returns_cuda_output(self) -> None:
        model = ChronosWrapper(task="forecasting", n_vars=2, horizon=4, window_size=6)
        pipeline = _install_dummy_chronos(model)
        x = torch.ones(3, 6, device="cuda")

        out = model(x)

        assert pipeline.seen_devices == ["cpu"]
        assert out.device == x.device

    def test_training_step_loss_follows_batch_device(self) -> None:
        model = ChronosWrapper(task="forecasting", n_vars=2, horizon=4, window_size=6)
        x = torch.randn(3, 6, 2)
        with pytest.warns(UserWarning, match="zero-shot"):
            loss = model.training_step((x, torch.randn(3, 4), [{}] * 3))
        assert loss.device == x.device


# ═══════════════════════════════════════════════════════════════════
# TimesFM
# ═══════════════════════════════════════════════════════════════════

class _DummyTimesFMBackend:
    def __init__(self, horizon: int) -> None:
        self.horizon = horizon

    def forecast(self, horizon, inputs):
        full = np.zeros((len(inputs), horizon, 10), dtype=np.float32)
        full[..., 5] = np.asarray([arr[-1] for arr in inputs])[:, None]
        return np.zeros((len(inputs), horizon), dtype=np.float32), full


def _install_dummy_timesfm(model: "TimesFMWrapper") -> None:
    horizon = model.window_size if model.task == "anomaly" else model.horizon
    model._model = _DummyTimesFMBackend(horizon)


class _StandaloneClassificationDataset(Dataset):
    def __init__(
        self,
        labels: tuple[int, ...],
        metadata: list[dict[str, str]],
    ) -> None:
        self.labels = labels
        self.metadata = metadata

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, dict[str, str]]:
        return torch.zeros(2, 1), self.labels[i], self.metadata[i]


StandaloneClassifierType = type[TiRexClassifier] | type[MantisClassifier]


def _synthetic_embeddings(
    dataset: _StandaloneClassificationDataset,
    indices: list[int] | NDArray[np.generic],
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    index_values = np.asarray(indices, dtype=np.int64).reshape(-1)
    labels = np.asarray(
        [
            dataset[int(index_values[offset])][1]
            for offset in range(index_values.size)
        ],
        dtype=np.int64,
    )
    return np.eye(3, dtype=np.float32)[labels], labels


class _SyntheticTiRexClassifier(TiRexClassifier):
    detect_one_repeated_event: bool = False

    @override
    def extract_all_embeddings(
        self,
        dataset: Dataset[ClassificationSample],
        indices: list[int] | NDArray[np.generic],
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        if not isinstance(dataset, _StandaloneClassificationDataset):
            raise TypeError("synthetic classifier requires the test dataset")
        embeddings, labels = _synthetic_embeddings(dataset, indices)
        if not self.detect_one_repeated_event:
            return embeddings, labels
        if len(indices) < len(dataset):
            return np.repeat(embeddings, 5, axis=0), np.repeat(labels, 5)
        embeddings[labels == 2] = np.eye(3, dtype=np.float32)[0]
        return embeddings, labels


class _SyntheticMantisClassifier(MantisClassifier):
    detect_one_repeated_event: bool = False

    @override
    def extract_all_embeddings(
        self,
        dataset: Dataset[ClassificationSample],
        indices: list[int] | NDArray[np.generic],
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        if not isinstance(dataset, _StandaloneClassificationDataset):
            raise TypeError("synthetic classifier requires the test dataset")
        embeddings, labels = _synthetic_embeddings(dataset, indices)
        if not self.detect_one_repeated_event:
            return embeddings, labels
        if len(indices) < len(dataset):
            return np.repeat(embeddings, 5, axis=0), np.repeat(labels, 5)
        embeddings[labels == 2] = np.eye(3, dtype=np.float32)[0]
        return embeddings, labels


def _standalone_classifier_with_predictions(
    classifier_class: StandaloneClassifierType,
    monkeypatch: pytest.MonkeyPatch,
) -> _SyntheticTiRexClassifier | _SyntheticMantisClassifier:
    if classifier_class is TiRexClassifier:
        monkeypatch.setattr(tirex_classifier, "_TIREX_AVAILABLE", True)
        return _SyntheticTiRexClassifier(n_classes=3, n_estimators=20, device="cpu")
    monkeypatch.setattr(mantis_wrapper, "_MANTIS_AVAILABLE", True)
    return _SyntheticMantisClassifier(n_classes=3, n_estimators=20, device="cpu")


@pytest.mark.parametrize("classifier_class", [TiRexClassifier, MantisClassifier])
def test_standalone_classification_edr_counts_repeated_event_windows_once(
    classifier_class: StandaloneClassifierType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = (0, 1, 1, 1, 2, 2)
    metadata = [
        {"instance_id": "normal-0"},
        {"instance_id": "event-a"},
        {"instance_id": "event-a"},
        {"instance_id": "event-a"},
        {"instance_id": "event-b"},
        {"instance_id": "event-b"},
    ]
    dataset = _StandaloneClassificationDataset(labels, metadata)
    classifier = _standalone_classifier_with_predictions(
        classifier_class,
        monkeypatch,
    )
    classifier.detect_one_repeated_event = True

    results = classifier.run(dataset, np.array([0, 1, 4]), np.arange(len(labels)))
    aggregate = results["aggregate"]

    edr_mean = aggregate["edr_mean"]
    assert isinstance(edr_mean, float)
    assert edr_mean == 0.5
    assert aggregate["edr_expected_count"] == 1
    class_detection_rate = aggregate["class_detection_rate_mean"]
    assert isinstance(class_detection_rate, float)
    assert np.isclose(class_detection_rate, 2 / 3)
    metrics = results["metrics"]
    assert metrics["edr_event_count"] == 2
    assert metrics["edr_detected_event_count"] == 1
    assert metrics["edr_valid"] is True


@pytest.mark.parametrize("classifier_class", [TiRexClassifier, MantisClassifier])
def test_standalone_classification_renames_class_detection_without_instance_ids(
    classifier_class: StandaloneClassifierType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = (0, 1, 1, 2, 2)
    metadata = [{} for _ in labels]
    dataset = _StandaloneClassificationDataset(labels, metadata)
    classifier = _standalone_classifier_with_predictions(
        classifier_class,
        monkeypatch,
    )

    results = classifier.run(dataset, np.array([0, 1, 3]), np.arange(len(labels)))
    aggregate = results["aggregate"]

    assert aggregate["class_detection_rate_mean"] == pytest.approx(1 / 3)
    assert aggregate["class_detection_rate_std"] is None
    assert aggregate["class_detection_rate_valid_count"] == 1
    assert aggregate["class_detection_rate_expected_count"] == 1
    assert aggregate["class_detection_rate_std_valid"] is False
    metrics = results["metrics"]
    assert metrics["edr"] is None
    assert metrics["edr_valid"] is False
    assert metrics["edr_unavailable_reason"] == "missing_instance_ids"
    assert "edr_mean" not in aggregate


@pytest.mark.parametrize("classifier_class", [TiRexClassifier, MantisClassifier])
def test_standalone_classification_metric_json_normalizes_nonfinite_values(
    classifier_class: StandaloneClassifierType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = (0, 1, 2)
    dataset = _StandaloneClassificationDataset(
        labels,
        [{"instance_id": f"event-{index}"} for index in range(len(labels))],
    )
    classifier = _standalone_classifier_with_predictions(
        classifier_class,
        monkeypatch,
    )

    def nonfinite_metrics(
        _predictions: NDArray[np.generic]
        | Sequence[int | np.integer]
        | str
        | bytes,
        _targets: NDArray[np.generic]
        | Sequence[int | np.integer]
        | str
        | bytes,
        *,
        class_labels: Sequence[int] | None = None,
        instance_ids: NDArray[np.generic]
        | Sequence[str | int | float | bool | None]
        | None = None,
    ) -> MetricPayload:
        del class_labels, instance_ids
        return {"f1_macro": float("nan")}

    monkeypatch.setattr(
        MetricRegistry,
        "compute_classification",
        nonfinite_metrics,
    )

    result = classifier.run(
        dataset,
        np.asarray([0, 1], dtype=np.int64),
        np.asarray([0, 1, 2], dtype=np.int64),
    )

    assert result["metrics"]["f1_macro"] is None



class TestTimesFMWrapper:
    """Tests for TimesFMWrapper zero-shot forecasting."""

    def test_is_zero_shot_marker(self) -> None:
        assert TimesFMWrapper.is_zero_shot is True

    def test_classification_raises(self) -> None:
        with pytest.raises((ValueError, ImportError)):
            TimesFMWrapper(task="classification", n_vars=10)

    @pytest.mark.skipif(not timesfm_available(), reason="TimesFM not installed")
    def test_forecasting_forward_shape(self) -> None:
        model = TimesFMWrapper(
            task="forecasting", n_vars=10, horizon=14, window_size=48,
        )
        _install_dummy_timesfm(model)
        x = torch.ones(2, 48)
        out = model(x)
        assert out.shape == (2, 14)

    @pytest.mark.skipif(not timesfm_available(), reason="TimesFM not installed")
    def test_anomaly_forward_shape(self) -> None:
        model = TimesFMWrapper(
            task="anomaly", n_vars=3, window_size=20,
        )
        _install_dummy_timesfm(model)
        x = torch.randn(2, 20, 3)
        out = model(x)
        assert out.shape == (2, 20, 3)

    def test_training_step_warns(self) -> None:
        if not timesfm_available():
            pytest.skip("TimesFM not installed")
        model = TimesFMWrapper(task="forecasting", n_vars=5, horizon=10)
        batch = (torch.randn(2, 48, 5), torch.randn(2, 10), [{}] * 2)
        with pytest.warns(UserWarning, match="zero-shot"):
            loss = model.training_step(batch)
        assert loss.item() == 0.0

    def test_configure_optimizers(self) -> None:
        if not timesfm_available():
            pytest.skip("TimesFM not installed")
        model = TimesFMWrapper(task="forecasting", n_vars=5, horizon=10)
        opt = model.configure_optimizers()
        assert isinstance(opt, torch.optim.SGD)


# ═══════════════════════════════════════════════════════════════════
# TiRex
# ═══════════════════════════════════════════════════════════════════

class _DummyTiRexBackend:
    class Config:
        quantiles = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

    config = Config()

    def forecast(self, context, prediction_length: int):
        quantiles = torch.zeros(len(context), prediction_length, 9)
        quantiles[..., 4] = torch.tensor([row[-1] for row in context])[:, None]
        return quantiles, torch.zeros(len(context), prediction_length)


def _install_dummy_tirex(model: "TiRexWrapper") -> None:
    model._model = _DummyTiRexBackend()



class TestTiRexWrapper:
    """Tests for TiRexWrapper zero-shot forecasting."""

    def test_is_zero_shot_marker(self) -> None:
        assert TiRexWrapper.is_zero_shot is True

    def test_classification_raises(self) -> None:
        with pytest.raises((ValueError, ImportError)):
            TiRexWrapper(task="classification", n_vars=10)

    @pytest.mark.skipif(not tirex_available(), reason="TiRex not installed")
    def test_forecasting_forward_shape(self) -> None:
        model = TiRexWrapper(
            task="forecasting", n_vars=10, horizon=14, window_size=48,
        )
        _install_dummy_tirex(model)
        x = torch.ones(2, 48)
        out = model(x)
        assert out.shape == (2, 14)

    @pytest.mark.skipif(not tirex_available(), reason="TiRex not installed")
    def test_anomaly_forward_shape(self) -> None:
        model = TiRexWrapper(
            task="anomaly", n_vars=3, window_size=20,
        )
        _install_dummy_tirex(model)
        x = torch.randn(2, 20, 3)
        out = model(x)
        assert out.shape == (2, 20, 3)

    def test_training_step_warns(self) -> None:
        if not tirex_available():
            pytest.skip("TiRex not installed")
        model = TiRexWrapper(task="forecasting", n_vars=5, horizon=10)
        batch = (torch.randn(2, 48, 5), torch.randn(2, 10), [{}] * 2)
        with pytest.warns(UserWarning, match="zero-shot"):
            loss = model.training_step(batch)
        assert loss.item() == 0.0

    def test_configure_optimizers(self) -> None:
        if not tirex_available():
            pytest.skip("TiRex not installed")
        model = TiRexWrapper(task="forecasting", n_vars=5, horizon=10)
        opt = model.configure_optimizers()
        assert isinstance(opt, torch.optim.SGD)


# ═══════════════════════════════════════════════════════════════════
# TimesFM / TiRex availability checks
# ═══════════════════════════════════════════════════════════════════

class TestFMAvailability:
    """Test that unavailable FMs raise clear errors."""

    def test_timesfm_unavailable_raises(self) -> None:
        if timesfm_available():
            pytest.skip("TimesFM is installed — can't test unavailability")

        with pytest.raises(ImportError, match="TimesFM is not installed"):
            TimesFMWrapper(task="forecasting", n_vars=10)

    def test_tirex_unavailable_raises(self) -> None:
        if tirex_available():
            pytest.skip("TiRex is installed — can't test unavailability")

        with pytest.raises(ImportError, match="TiRex is not installed"):
            TiRexWrapper(task="forecasting", n_vars=10)

    def test_timesfm_classification_raises(self) -> None:
        """Even if TimesFM were available, classification should be rejected."""
        with pytest.raises((ValueError, ImportError)):
            TimesFMWrapper(task="classification", n_vars=10)

    def test_tirex_classification_raises(self) -> None:
        with pytest.raises((ValueError, ImportError)):
            TiRexWrapper(task="classification", n_vars=10)


# ═══════════════════════════════════════════════════════════════════
# Integration: Chronos through ExperimentRunner
# ═══════════════════════════════════════════════════════════════════

class _TinyDataset(Dataset):
    def __init__(self, task="forecasting", n=20, n_vars=3, window=30, horizon=10):
        self.X = torch.zeros(n, window, n_vars)  # scaled feature path must not be used
        self.input_window = window
        self._samples = [(0, i) for i in range(n)]
        self._raw_targets = [np.arange(n + window + horizon, dtype=np.float32) + 1000]
        if task == "forecasting":
            self.y = torch.from_numpy(np.stack([
                self._raw_targets[0][i + window : i + window + horizon] for i in range(n)
            ]))
        elif task == "anomaly":
            self.y = self.X.clone()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i], {}


class _StatsFailingAnomalyDataset(Dataset):
    def __len__(self) -> int:
        return 20

    def __getitem__(self, i: int):
        raise AssertionError("feature stats should not be computed")


class _RawScaleForecastDataset(Dataset):
    def __init__(self) -> None:
        self.X = torch.full((24, 4, 1), 3.0)
        self.y = torch.arange(48, dtype=torch.float32).view(24, 2) + 100.0

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int):
        return self.X[i], self.y[i], {}


class _RawScaleMaseForecastDataset(Dataset):
    def __init__(self) -> None:
        self.X = torch.full((16, 4, 1), 3.0)
        self.y = torch.tensor(
            [
                [0.0],
                [1.0],
                [4.0],
                [9.0],
                [16.0],
                [25.0],
                [36.0],
                [49.0],
                [64.0],
                [81.0],
                [100.0],
                [121.0],
                [144.0],
                [169.0],
                [196.0],
                [225.0],
            ]
        )

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int):
        return self.X[i], self.y[i], {"well_id": "well-a", "target_start": i}


class _RawScaleZeroShotModel(BaseModel):
    is_zero_shot = True

    def __init__(self, task: str = "forecasting", n_vars: int = 1, horizon: int = 2):
        super().__init__(task=task, n_vars=n_vars)
        self.horizon = horizon
        self.dummy = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, -1, :1].repeat(1, self.horizon) + (self.dummy * 0.0)

    def configure_optimizers(self, cfg=None) -> torch.optim.Optimizer:
        return torch.optim.SGD([self.dummy], lr=0.0)


class _ZeroShotAnomalyModel(BaseModel):
    is_zero_shot = True

    def __init__(self, task: str = "anomaly", n_vars: int = 1, window_size: int = 4):
        super().__init__(task=task, n_vars=n_vars)
        self.window_size = window_size
        self.dummy = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (self.dummy * 0.0)

    def configure_optimizers(self, cfg=None) -> torch.optim.Optimizer:
        return torch.optim.SGD([self.dummy], lr=0.0)


class _ImportFailingZeroShotAnomalyModel(BaseModel):
    is_zero_shot = True

    def __init__(self, task: str = "anomaly", n_vars: int = 1) -> None:
        raise ImportError("zero-shot wrapper dependency unavailable")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _ConstructorCountingForecastModel(BaseModel):
    constructor_calls = 0

    def __init__(self, task: str = "forecasting", n_vars: int = 1, horizon: int = 2):
        type(self).constructor_calls += 1
        super().__init__(task=task, n_vars=n_vars)
        self.horizon = horizon
        self.dummy = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, -1, :1].repeat(1, self.horizon) + self.dummy


def _minimal_training_cfg():
    return OmegaConf.create(
        {
            "training": {
                "batch_size": 4,
                "max_epochs": 1,
                "early_stopping_patience": 5,
                "gradient_clip_val": 1.0,
            },
        }
    )


class TestChronosIntegration:
    """Chronos through the ExperimentRunner pipeline."""

    def test_forecasting_pipeline(self) -> None:
        """Chronos produces forecasting metrics through ExperimentRunner.

        Note: Chronos doesn't train — the Trainer.fit() calls
        training_step which returns 0 loss. The real value is
        in the predict() calls during validation.
        """
        ds = _TinyDataset("forecasting", n=20, n_vars=3, horizon=10, window=30)
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = _minimal_training_cfg()
        original_load = ChronosWrapper._load_pipeline
        def fake_load(self: ChronosWrapper):
            return _install_dummy_chronos(self)
        ChronosWrapper._load_pipeline = fake_load
        runner = ExperimentRunner(
            model_class=ChronosWrapper,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={
                "task": "forecasting", "n_vars": 3, "horizon": 10, "window_size": 30,
                "model_name": "amazon/chronos-2",
            },
        )
        try:
            results = runner.run(use_mlflow=False)
        finally:
            ChronosWrapper._load_pipeline = original_load
        assert "mae" in results["fold_results"][0]["metrics"]
        assert (np.asarray(results["fold_results"][0]["predictions"], dtype=np.float32) > 1000).all()


def test_generic_zero_shot_forecasting_uses_raw_scale_predictions() -> None:
    ds = _RawScaleForecastDataset()
    runner = ExperimentRunner(
        model_class=_RawScaleZeroShotModel,
        dataset=ds,
        cv_strategy=TemporalSplitCV(train_ratio=0.7),
        cfg=_minimal_training_cfg(),
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 2},
    )

    results = runner.run(use_mlflow=False)
    fold = results["fold_results"][0]

    torch.testing.assert_close(
        torch.as_tensor(fold["predictions"]),
        torch.full_like(torch.as_tensor(fold["predictions"]), 3.0),
    )
    expected_mae = torch.mean(
        torch.abs(torch.tensor(3.0) - torch.as_tensor(fold["targets"]))
    )
    assert fold["metrics"]["mae"] == pytest.approx(float(expected_mae))


def test_generic_zero_shot_forecasting_threads_raw_scale_mase_period() -> None:
    ds = _RawScaleMaseForecastDataset()
    runner = ExperimentRunner(
        model_class=_RawScaleZeroShotModel,
        dataset=ds,
        cv_strategy=TemporalSplitCV(train_ratio=0.7),
        cfg=OmegaConf.create(
            {
                "data": {
                    "task": "forecasting",
                    "forecasting": {"mase_seasonal_period": 2},
                },
                "training": {
                    "batch_size": 4,
                    "max_epochs": 1,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                },
            }
        ),
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 1},
    )

    results = runner.run(use_mlflow=False)
    fold = results["fold_results"][0]
    predictions = np.asarray(fold["predictions"], dtype=np.float64)
    targets = np.asarray(fold["targets"], dtype=np.float64)
    metrics = fold["metrics"]

    expected_predictions = np.array([3.0, 3.0, 3.0, 3.0, 3.0])
    expected_targets = np.array([121.0, 144.0, 169.0, 196.0, 225.0])

    np.testing.assert_allclose(predictions.reshape(-1), expected_predictions)
    np.testing.assert_allclose(targets.reshape(-1), expected_targets)
    assert metrics["mae"] == pytest.approx(168.0)
    assert metrics["mase_seasonal_period"] == 2
    assert fold["mase_seasonal_period"] == 2
    assert results["mase_seasonal_period"] == 2
    assert metrics["mase_denominator_source"] == "grouped_train"
    assert metrics["mase_aggregation"] == "group_weighted"
    assert metrics["mase_group_weighted_naive_mae"] == pytest.approx(20.0)
    assert metrics["mase"] == pytest.approx(168.0 / 20.0)
    assert metrics["mase"] != pytest.approx(168.0 / 10.0)


def test_generic_zero_shot_anomaly_fails_closed_with_exact_message() -> None:
    ds = _StatsFailingAnomalyDataset()
    runner = ExperimentRunner(
        model_class=_ZeroShotAnomalyModel,
        dataset=ds,
        cv_strategy=TemporalSplitCV(train_ratio=0.7),
        cfg=_minimal_training_cfg(),
        model_kwargs={"task": "anomaly", "n_vars": 1, "window_size": 4},
    )

    with pytest.raises(
        RuntimeError,
        match="^Zero-shot anomaly evaluation via ExperimentRunner is unsupported; use a raw-scale zero-shot sweep path$",
    ):
        _ = runner.run(use_mlflow=False)


def test_zero_shot_anomaly_fails_closed_before_constructor_import_failure() -> None:
    runner = ExperimentRunner(
        model_class=_ImportFailingZeroShotAnomalyModel,
        dataset=_StatsFailingAnomalyDataset(),
        cv_strategy=TemporalSplitCV(train_ratio=0.7),
        cfg=_minimal_training_cfg(),
        model_kwargs={"task": "anomaly", "n_vars": 1},
    )

    with pytest.raises(
        RuntimeError,
        match="^Zero-shot anomaly evaluation via ExperimentRunner is unsupported; use a raw-scale zero-shot sweep path$",
    ):
        _ = runner.run(use_mlflow=False)


def test_non_zero_shot_forecasting_constructor_runs_once_per_fold() -> None:
    _ConstructorCountingForecastModel.constructor_calls = 0
    runner = ExperimentRunner(
        model_class=_ConstructorCountingForecastModel,
        dataset=_RawScaleForecastDataset(),
        cv_strategy=TemporalSplitCV(train_ratio=0.7),
        cfg=_minimal_training_cfg(),
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 2},
    )

    _ = runner.run(use_mlflow=False)

    assert _ConstructorCountingForecastModel.constructor_calls == 1
