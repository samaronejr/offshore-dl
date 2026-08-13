from __future__ import annotations

import importlib.util
import sys
from types import ModuleType
from typing import ClassVar

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from offshore_dl.evaluation.classification_evaluation import (
    ClassificationObservations,
)
from offshore_dl.evaluation.classification_scores import (
    AucPrInputError,
    ClassificationScoreKind,
)
from offshore_dl.evaluation.event_detection import EventDetectionInputError
from offshore_dl.models import hydra_rocket
from tests.auc_pr_test_support import sklearn_metrics_module


class _InjectedClassifier:
    calls: ClassVar[int] = 0
    classes_: ClassVar[NDArray[np.int64]] = np.asarray([0, 1], dtype=np.int64)

    @classmethod
    def predict_proba(
        cls,
        features: NDArray[np.generic],
    ) -> NDArray[np.float64]:
        del features
        cls.calls += 1
        return np.asarray([[0.9, 0.1]], dtype=np.float64)


class _InvalidOutputHydraClassifier:
    score_dtype: ClassVar[np.dtype[np.generic]] = np.dtype(np.float64)

    def __init__(self, *, n_kernels: int, random_state: int) -> None:
        del n_kernels, random_state
        self.classes_: NDArray[np.int64] = np.asarray([2, 5], dtype=np.int64)

    def fit(
        self,
        features: NDArray[np.float32],
        targets: NDArray[np.int64],
    ) -> _InvalidOutputHydraClassifier:
        del features, targets
        return self

    def predict_proba(
        self,
        features: NDArray[np.float32],
    ) -> NDArray[np.generic]:
        del features
        return np.asarray(
            [
                [0.9, 0.1],
                [0.2, 0.8],
                [0.8, 0.2],
                [0.1, 0.9],
            ],
            dtype=self.score_dtype,
        )


class _RecordingHydraClassifier:
    fit_calls: ClassVar[int] = 0

    def __init__(self, *, n_kernels: int, random_state: int) -> None:
        del n_kernels, random_state
        self.classes_: NDArray[np.int64] = np.asarray([4, 7], dtype=np.int64)

    def fit(
        self,
        features: NDArray[np.float32],
        targets: NDArray[np.int64],
    ) -> _RecordingHydraClassifier:
        del features, targets
        type(self).fit_calls += 1
        return self

    def predict_proba(
        self,
        features: NDArray[np.float32],
    ) -> NDArray[np.float64]:
        del features
        raise AssertionError("malformed targets must fail before prediction")


def _install_invalid_output_aeon(monkeypatch: pytest.MonkeyPatch) -> None:
    aeon = ModuleType("aeon")
    classification = ModuleType("aeon.classification")
    convolution_based = ModuleType("aeon.classification.convolution_based")
    setattr(
        convolution_based,
        "MultiRocketHydraClassifier",
        _InvalidOutputHydraClassifier,
    )
    monkeypatch.setitem(sys.modules, "aeon", aeon)
    monkeypatch.setitem(sys.modules, "aeon.classification", classification)
    monkeypatch.setitem(
        sys.modules,
        "aeon.classification.convolution_based",
        convolution_based,
    )


def _install_recording_aeon(monkeypatch: pytest.MonkeyPatch) -> None:
    aeon = ModuleType("aeon")
    classification = ModuleType("aeon.classification")
    convolution_based = ModuleType("aeon.classification.convolution_based")
    setattr(
        convolution_based,
        "MultiRocketHydraClassifier",
        _RecordingHydraClassifier,
    )
    monkeypatch.setitem(sys.modules, "aeon", aeon)
    monkeypatch.setitem(sys.modules, "aeon.classification", classification)
    monkeypatch.setitem(
        sys.modules,
        "aeon.classification.convolution_based",
        convolution_based,
    )


@pytest.mark.parametrize(
    "malformed_targets",
    (
        np.asarray([4.5, 7.5], dtype=np.float64),
        np.asarray([True, False], dtype=np.bool_),
        np.asarray(["4", "7"], dtype=np.str_),
        np.asarray([4.0, np.nan], dtype=np.float64),
    ),
    ids=("fractional", "boolean", "string", "nonfinite"),
)
def test_fused_evaluation_rejects_malformed_targets_before_fit(
    monkeypatch: pytest.MonkeyPatch,
    malformed_targets: NDArray[np.generic],
) -> None:
    _install_recording_aeon(monkeypatch)
    _RecordingHydraClassifier.fit_calls = 0
    features = np.zeros((2, 1, 8), dtype=np.float32)
    observations = ClassificationObservations(
        np.asarray([4, 7], dtype=np.int64),
        (4, 7),
        None,
    )

    with pytest.raises(EventDetectionInputError, match="integer class labels required"):
        _ = hydra_rocket.fit_evaluate_hydra_classification(
            hydra_rocket.HydraRocketSpecification(n_kernels=32, random_state=17),
            features,
            malformed_targets,
            features,
            observations,
        )

    assert _RecordingHydraClassifier.fit_calls == 0


def test_wrapper_imports_without_aeon_and_rejects_state_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    model = hydra_rocket.HydraRocketModel(n_vars=3, n_classes=2)
    monkeypatch.setattr(model, "classifier", _InjectedClassifier(), raising=False)
    monkeypatch.setattr(model, "_is_fitted", True, raising=False)
    monkeypatch.setattr(model, "_fitted_class_labels", (0, 1), raising=False)
    _InjectedClassifier.calls = 0

    # When / Then
    with pytest.raises(NotImplementedError, match="fit_evaluate_hydra_classification"):
        _ = model.forward(torch.zeros((1, 3, 8), dtype=torch.float32))
    assert _InjectedClassifier.calls == 0


def test_fused_evaluation_reports_truthful_missing_aeon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    monkeypatch.setitem(sys.modules, "aeon", None)
    monkeypatch.setitem(sys.modules, "aeon.classification", None)
    monkeypatch.setitem(sys.modules, "aeon.classification.convolution_based", None)
    specification = hydra_rocket.HydraRocketSpecification(
        n_kernels=32,
        random_state=17,
    )
    features = np.zeros((4, 1, 8), dtype=np.float32)
    targets = np.asarray([0, 1, 0, 1], dtype=np.int64)

    # When / Then
    with pytest.raises(ImportError, match="aeon is required for HydraROCKET"):
        _ = hydra_rocket.fit_evaluate_hydra_classification(
            specification,
            features,
            targets,
            features,
            ClassificationObservations(targets, (0, 1), None),
        )


@pytest.mark.parametrize(
    "score_dtype",
    (np.dtype(np.bool_), np.dtype(np.int64)),
    ids=("boolean", "integer"),
)
def test_fused_evaluation_rejects_nonfloating_scores_before_publication(
    monkeypatch: pytest.MonkeyPatch,
    score_dtype: np.dtype[np.generic],
) -> None:
    _install_invalid_output_aeon(monkeypatch)
    _InvalidOutputHydraClassifier.score_dtype = score_dtype
    features = np.zeros((4, 1, 8), dtype=np.float32)
    targets = np.asarray([2, 5, 2, 5], dtype=np.int64)

    with pytest.raises(AucPrInputError, match="finite real scores required"):
        _ = hydra_rocket.fit_evaluate_hydra_classification(
            hydra_rocket.HydraRocketSpecification(n_kernels=32, random_state=17),
            features,
            targets,
            features,
            ClassificationObservations(targets, (2, 5), None),
        )


@pytest.mark.skipif(
    importlib.util.find_spec("aeon") is None,
    reason="aeon is not installed",
)
def test_real_aeon_fused_evaluation_returns_probabilities() -> None:
    # Given
    generator = np.random.default_rng(13)
    train_features = generator.normal(size=(8, 1, 32)).astype(np.float32)
    train_targets: NDArray[np.int64] = np.asarray(
        [0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64
    )
    evaluation_features = train_features[:4]
    observations = ClassificationObservations(
        train_targets[:4],
        (0, 1),
        None,
    )

    # When
    evaluation = hydra_rocket.fit_evaluate_hydra_classification(
        hydra_rocket.HydraRocketSpecification(n_kernels=32, random_state=7),
        train_features,
        train_targets,
        evaluation_features,
        observations,
    )

    # Then
    assert evaluation.inference.scores.source_kind is ClassificationScoreKind.PROBABILITIES
    assert evaluation.inference.scores.shape == (4, 2)
    columns = evaluation.inference.scores.column_labels
    column_by_label = {label: column for column, label in enumerate(columns)}
    expected_per_class = tuple(
        sklearn_metrics_module.average_precision_score(
            np.asarray(
                tuple(target == label for target in (0, 1, 0, 1)),
                dtype=np.bool_,
            ),
            evaluation.inference.scores.values[:, column_by_label[label]],
        )
        for label in (0, 1)
    )
    expected = float(sum(expected_per_class) / len(expected_per_class))
    assert evaluation.metrics["auc_pr"] == expected
    assert evaluation.metrics["auc_pr_valid"] is True
    assert evaluation.metrics["auc_pr_expected_class_count"] == 2
    assert evaluation.metrics["auc_pr_valid_class_count"] == 2
    assert evaluation.metrics["auc_pr_coverage"] == 1.0


class TestHydraRocketModel:
    @pytest.fixture
    def model(self) -> hydra_rocket.HydraRocketModel:
        return hydra_rocket.HydraRocketModel(
            task="classification",
            n_vars=27,
            n_classes=10,
        )

    def test_instantiation(self, model: hydra_rocket.HydraRocketModel) -> None:
        assert isinstance(model, hydra_rocket.HydraRocketModel)

    def test_fit_is_scoreless(self, model: hydra_rocket.HydraRocketModel) -> None:
        with pytest.raises(NotImplementedError, match="fit_evaluate_hydra_classification"):
            _ = model.fit(
                np.zeros((2, 1, 8), dtype=np.float32),
                np.asarray([0, 1], dtype=np.int64),
            )

    def test_training_step_raises_not_implemented(
        self,
        model: hydra_rocket.HydraRocketModel,
    ) -> None:
        with pytest.raises(NotImplementedError):
            _ = model.training_step(
                (
                    torch.empty(0),
                    torch.empty(0),
                    {},
                )
            )

    def test_configure_optimizers_raises_not_implemented(
        self,
        model: hydra_rocket.HydraRocketModel,
    ) -> None:
        with pytest.raises(NotImplementedError):
            _ = model.configure_optimizers()
