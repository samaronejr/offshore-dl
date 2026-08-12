"""Tests for Random Forest 3W classification pipeline."""

from __future__ import annotations

import json
import sys
from types import FrameType
import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from torch.utils.data import Dataset
from typing_extensions import Self, final, override

from offshore_dl.evaluation.classification_evaluation import (
    ClassificationObservations,
    ClassificationSample,
)
from offshore_dl.models.mantis_wrapper import MantisClassifier
from offshore_dl.models.tirex_classifier import (
    RandomForestModel,
    TiRexClassifier,
    fit_evaluate_random_forest_classification,
)
from offshore_dl.training.hpo_random_forest_schema import RandomForestKwargs


def _rf_kwargs() -> RandomForestKwargs:
    return {
        "n_estimators": 10,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": None,
        "n_jobs": 1,
        "random_state": 42,
    }


class _StatefulDataset(Dataset[ClassificationSample]):
    def __len__(self) -> int:
        return 6

    @override
    def __getitem__(self, index: int) -> ClassificationSample:
        return (
            torch.zeros((2, 2), dtype=torch.float32),
            index % 2,
            {"instance_id": f"event-{index}"},
        )


@final
class _StatefulTiRexProbe(TiRexClassifier):
    @classmethod
    def create(cls) -> Self:
        probe = object.__new__(cls)
        probe.n_estimators = 5
        probe._class_labels = (0, 1)
        probe._rf = None
        probe._emb_dim = 2
        return probe

    @property
    def fitted_model(self) -> RandomForestModel | None:
        return self._rf

    @override
    def extract_all_embeddings(
        self,
        dataset: Dataset[ClassificationSample],
        indices: list[int] | NDArray[np.generic],
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        del dataset
        labels = np.asarray([int(index) % 2 for index in indices], dtype=np.int64)
        features = np.column_stack((1 - labels, labels)).astype(np.float32)
        return features, labels


@final
class _StatefulMantisProbe(MantisClassifier):
    @classmethod
    def create(cls) -> Self:
        probe = object.__new__(cls)
        probe.n_estimators = 5
        probe._class_labels = (0, 1)
        probe._rf = None
        probe._emb_dim = 2
        return probe

    @property
    def fitted_model(self) -> RandomForestModel | None:
        return self._rf

    @override
    def extract_all_embeddings(
        self,
        dataset: Dataset[ClassificationSample],
        indices: list[int] | NDArray[np.generic],
    ) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        del dataset
        labels = np.asarray([int(index) % 2 for index in indices], dtype=np.int64)
        features = np.column_stack((1 - labels, labels)).astype(np.float32)
        return features, labels


def _stateful_tirex_probe() -> _StatefulTiRexProbe:
    return _StatefulTiRexProbe.create()


def _stateful_mantis_probe() -> _StatefulMantisProbe:
    return _StatefulMantisProbe.create()


class TestFlattenShape:
    """Verify (14, 27) → 378-dim flattening."""

    def test_flatten_14x27(self):
        x = np.random.randn(14, 27).astype(np.float32)
        flat = x.reshape(-1)
        assert flat.shape == (378,)

    def test_flatten_preserves_values(self):
        x = np.arange(14 * 27, dtype=np.float32).reshape(14, 27)
        flat = x.reshape(-1)
        assert flat[0] == 0.0
        assert flat[-1] == 14 * 27 - 1

    def test_batch_flatten(self):
        X = np.random.randn(32, 14, 27).astype(np.float32)
        X_flat = X.reshape(32, -1)
        assert X_flat.shape == (32, 378)


class TestFitPredictShape:
    """Verify RandomForestClassifier works on 378-dim features."""

    @pytest.fixture
    def data(self) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
        np.random.seed(42)
        X = np.random.randn(200, 378).astype(np.float32)
        y = np.random.randint(0, 10, size=200)
        return X, y

    def test_predict_shape_and_missing_eligible_score_column(
        self,
        data: tuple[NDArray[np.float32], NDArray[np.int64]],
    ) -> None:
        X, _y = data
        training_targets = np.full(150, 2, dtype=np.int64)
        evaluation_targets = np.resize(
            np.asarray([2, 5], dtype=np.int64),
            50,
        )
        evaluation = fit_evaluate_random_forest_classification(
            _rf_kwargs(),
            X[:150],
            training_targets,
            X[150:],
            ClassificationObservations(
                evaluation_targets,
                tuple(range(10)),
                None,
            ),
        )
        output = evaluation.inference
        metrics = evaluation.metrics
        assert output.predictions.shape == (50,)
        assert output.scores.column_labels == (2,)
        assert metrics["auc_pr_unavailable_reason"] == "eligible_score_columns_missing"

    def test_predict_proba_shape_and_truthful_subset_columns(
        self,
        data: tuple[NDArray[np.float32], NDArray[np.int64]],
    ) -> None:
        X, _y = data
        training_targets = np.resize(
            np.asarray([2, 5], dtype=np.int64),
            150,
        )
        evaluation_targets = np.resize(
            np.asarray([2, 5], dtype=np.int64),
            50,
        )
        evaluation = fit_evaluate_random_forest_classification(
            _rf_kwargs(),
            X[:150],
            training_targets,
            X[150:],
            ClassificationObservations(
                evaluation_targets,
                tuple(range(10)),
                None,
            ),
        )
        output = evaluation.inference
        probs = output.scores.values
        assert probs.shape[0] == 50
        assert probs.shape[1] == 2
        assert output.scores.column_labels == (2, 5)
        metrics = evaluation.metrics
        assert metrics["auc_pr_valid"] is True
        assert metrics["auc_pr_valid_class_count"] == 2

    def test_class_weight_balanced_accepts_truthful_zero_one_probabilities(
        self,
        data: tuple[NDArray[np.float32], NDArray[np.int64]],
    ) -> None:
        _X, _y = data
        X = np.asarray([[0.0], [1.0], [0.0], [1.0]], dtype=np.float64)
        y = np.asarray([0, 1, 0, 1], dtype=np.int64)
        evaluation = fit_evaluate_random_forest_classification(
            {
                **_rf_kwargs(),
                "n_estimators": 100,
                "class_weight": "balanced",
            },
            X,
            y,
            X,
            ClassificationObservations(y, (0, 1), None),
        )
        output = evaluation.inference
        np.testing.assert_array_equal(output.predictions, y)
        metrics = evaluation.metrics
        assert metrics["auc_pr"] == 1.0
        assert metrics["auc_pr_valid"] is True

    def test_exact_scores_use_one_inference_call(
        self,
    ) -> None:
        X = np.asarray([[0.0], [0.1], [0.9], [1.0]], dtype=np.float64)
        y = np.asarray([0, 0, 1, 1], dtype=np.int64)
        calls = 0

        def count_predict_proba_calls(
            frame: FrameType,
            event: str,
            _argument: None,
        ) -> None:
            nonlocal calls
            if (
                event == "call"
                and frame.f_code.co_name == "predict_proba"
                and type(frame.f_locals.get("self")) is RandomForestClassifier
            ):
                calls += 1

        sys.setprofile(count_predict_proba_calls)
        try:
            evaluation = fit_evaluate_random_forest_classification(
                {
                    **_rf_kwargs(),
                    "n_estimators": 100,
                    "random_state": 17,
                },
                X,
                y,
                X,
                ClassificationObservations(y, (0, 1), None),
            )
        finally:
            sys.setprofile(None)

        assert calls == 1
        assert evaluation.metrics["auc_pr"] == 1.0

    @pytest.mark.parametrize(
        "classifier",
        (_stateful_tirex_probe(), _stateful_mantis_probe()),
        ids=("tirex", "mantis"),
    )
    def test_run_preserves_exact_fitted_model_for_stateful_prediction(
        self,
        classifier: _StatefulTiRexProbe | _StatefulMantisProbe,
    ) -> None:
        seen_models: list[RandomForestModel] = []

        def track_predict_proba_calls(
            frame: FrameType,
            event: str,
            _argument: None,
        ) -> None:
            if event != "call" or frame.f_code.co_name != "predict_proba":
                return
            model = frame.f_locals.get("self")
            if isinstance(model, RandomForestModel):
                seen_models.append(model)
        dataset = _StatefulDataset()
        evaluation_features = np.asarray(
            [[1.0, 0.0], [0.0, 1.0]],
            dtype=np.float64,
        )

        sys.setprofile(track_predict_proba_calls)
        try:
            result = classifier.run(
                dataset,
                np.asarray([0, 1, 2, 3], dtype=np.int64),
                np.asarray([4, 5], dtype=np.int64),
            )

            assert result["metrics"]["auc_pr"] == 0.5
            assert len(seen_models) == 1
            fitted = classifier.fitted_model
            assert fitted is seen_models[0]
            predictions = classifier.predict(evaluation_features)
            probabilities = classifier.predict_proba(evaluation_features)
            assert fitted is not None
            classes = np.asarray(fitted.classes_, dtype=np.int64)
            np.testing.assert_array_equal(
                predictions,
                classes[np.argmax(probabilities, axis=1)],
            )
            assert probabilities.shape == (2, 2)
            assert len(seen_models) == 3
            assert all(model is fitted for model in seen_models)
        finally:
            sys.setprofile(None)

    def test_forged_random_forest_subclass_is_inert(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        X = np.asarray([[0.0], [0.1], [0.9], [1.0]], dtype=np.float64)
        y = np.asarray([0, 0, 1, 1], dtype=np.int64)

        class _ForgedRandomForest(RandomForestClassifier):
            constructed: int = 0

        def mark_forged_construction(_instance: _ForgedRandomForest) -> None:
            _ForgedRandomForest.constructed += 1

        monkeypatch.setattr(_ForgedRandomForest, "__init__", mark_forged_construction)

        monkeypatch.setattr(
            "sklearn.ensemble.RandomForestClassifier",
            _ForgedRandomForest,
        )

        evaluation = fit_evaluate_random_forest_classification(
            _rf_kwargs(),
            X,
            y,
            X,
            ClassificationObservations(y, (0, 1), None),
        )

        assert _ForgedRandomForest.constructed == 0
        assert evaluation.metrics["auc_pr"] == 1.0

    def test_predict_values_valid(
        self,
        data: tuple[NDArray[np.float32], NDArray[np.int64]],
    ) -> None:
        X, y = data
        clf = RandomForestClassifier(n_estimators=10, random_state=42)
        clf.fit(X[:150], y[:150])
        preds = np.asarray(clf.predict(X[150:]), dtype=np.int64)
        assert bool(np.logical_and(preds >= 0, preds <= 9).all())


class TestMetricComputation:
    """Verify MetricRegistry works with RF outputs."""

    def test_classification_keys(self):
        from offshore_dl.evaluation.metrics import MetricRegistry
        preds = np.array([0, 1, 2, 0, 1])
        targets = np.array([0, 1, 1, 0, 2])
        metrics = MetricRegistry.compute_classification(preds, targets)
        assert "accuracy" in metrics
        assert "f1_macro" in metrics

    def test_accuracy_nonnegative(self):
        from offshore_dl.evaluation.metrics import MetricRegistry
        preds = np.array([0, 1, 2, 0, 1])
        targets = np.array([0, 1, 1, 0, 2])
        metrics = MetricRegistry.compute_classification(preds, targets)
        accuracy = metrics["accuracy"]
        assert isinstance(accuracy, float)
        assert 0.0 <= accuracy <= 1.0


class TestJSONSchema:
    """Verify expected JSON output structure."""

    @pytest.fixture
    def sample_result(self):
        return {
            "test_metrics": {
                "accuracy": 0.85,
                "f1_macro": 0.82,
                "f1_weighted": 0.84,
                "auc_pr": 0.78,
                "edr": 1.0,
            },
            "cv_aggregate": {
                "accuracy_mean": 0.83,
                "accuracy_std": 0.02,
                "f1_macro_mean": 0.80,
                "f1_macro_std": 0.03,
            },
            "cv_fold_results": [
                {"fold_idx": 0, "metrics": {"accuracy": 0.85, "f1_macro": 0.83}},
                {"fold_idx": 1, "metrics": {"accuracy": 0.81, "f1_macro": 0.77}},
            ],
            "n_train": 100,
            "n_test": 25,
            "n_cv_folds": 5,
        }

    def test_required_top_level_keys(self, sample_result):
        required = {"test_metrics", "cv_aggregate", "cv_fold_results", "n_train", "n_test", "n_cv_folds"}
        assert required.issubset(sample_result.keys())

    def test_json_serializable(self, sample_result):
        s = json.dumps(sample_result)
        parsed = json.loads(s)
        assert parsed["test_metrics"]["accuracy"] == 0.85

    def test_cv_fold_results_structure(self, sample_result):
        for fold in sample_result["cv_fold_results"]:
            assert "fold_idx" in fold
            assert "metrics" in fold
            assert isinstance(fold["metrics"], dict)


class TestConfig:
    """Verify YAML config loads correctly."""

    def test_config_loads(self):
        from omegaconf import OmegaConf
        cfg = OmegaConf.load("configs/models/random_forest.yaml")
        assert cfg.model.name == "random_forest"
        assert cfg.model.architecture.n_estimators == 500
        assert cfg.model.architecture.class_weight == "balanced"

    def test_optuna_search_space(self):
        from omegaconf import OmegaConf
        cfg = OmegaConf.load("configs/models/random_forest.yaml")
        ss = cfg.model.optuna_search_space
        assert "n_estimators" in ss
        assert "max_depth" in ss
        assert ss.n_estimators.type == "int"
