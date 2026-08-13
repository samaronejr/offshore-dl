"""Tests for training engine: BaseModel, Trainer, ExperimentRunner."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import ClassVar, Never, TypedDict, final

import numpy as np
import pytest
import torch
import torch.nn as nn
from numpy.typing import NDArray
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from typing_extensions import override

from offshore_dl.evaluation.aggregation import FoldResult
from offshore_dl.evaluation.classification_evaluation import (
    ClassificationInference,
)
from offshore_dl.evaluation.classification_scores import AucPrInputError
from offshore_dl.evaluation.cv import ExpandingWindowCV, TemporalSplitCV
from offshore_dl.evaluation.event_detection import EventDetectionInputError
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.models.base import (
    BaseModel,
    FixedFitBatch,
    OptimizerConfiguration,
    model_summary,
)
from offshore_dl.models.dummy import DummyModel
from offshore_dl.training.experiment import ExperimentRunner, NormalizedSubset
from offshore_dl.training.optuna_utils import (
    OptunaObjective,
    aggregate_cv_fold_metrics,
    convergence_callback,
    create_study,
    run_hpo,
)
from offshore_dl.training.optuna_objective import ObjectiveTrial
from offshore_dl.training.optuna_trial_metrics import TrialAttributeValue
from offshore_dl.training.trainer import (
    CostTracker,
    EarlyStopping,
    Trainer,
)
from tests.auc_pr_test_support import sklearn_metrics_module

class _InspectableOptunaObjective(OptunaObjective):
    def fold_callback(
        self,
        trial: ObjectiveTrial,
        planned_fold_count: int | None = None,
    ) -> Callable[[int, list[FoldResult]], None]:
        return self._make_fold_callback(trial, planned_fold_count)


# ═══════════════════════════════════════════════════════════════════
# DummyModel Tests
# ═══════════════════════════════════════════════════════════════════


class TestDummyModelClassification:
    """DummyModel for classification task."""

    @pytest.fixture
    def model(self) -> DummyModel:
        return DummyModel(task="classification", n_vars=27, n_classes=10)

    def test_forward_shape(self, model: DummyModel) -> None:
        x = torch.randn(4, 100, 27)
        out = model(x)
        assert out.shape == (4, 10)

    def test_training_step_returns_scalar_loss(self, model: DummyModel) -> None:
        metadata: dict[str, torch.Tensor] = {}
        batch = (torch.randn(4, 100, 27), torch.randint(0, 10, (4,)), metadata)
        loss = model.training_step(batch)
        assert loss.dim() == 0  # scalar
        assert loss.requires_grad

    def test_validation_step_returns_dict(self, model: DummyModel) -> None:
        metadata: list[dict[str, str]] = [{} for _index in range(4)]
        batch = (torch.randn(4, 100, 27), torch.randint(0, 10, (4,)), metadata)
        result = model.validation_step(batch)
        assert "loss" in result
        assert "predictions" in result
        assert "targets" in result
        assert result["predictions"].shape == (4,)  # argmax class indices

    def test_predict_returns_class_indices(self, model: DummyModel) -> None:
        metadata: dict[str, torch.Tensor] = {}
        batch = (torch.randn(4, 100, 27), torch.randint(0, 10, (4,)), metadata)
        preds = model.predict(batch)
        assert preds.shape == (4,)
        assert preds.dtype == torch.int64

    def test_predict_scores_returns_probabilities(self, model: DummyModel) -> None:
        metadata: dict[str, torch.Tensor] = {}
        batch = (torch.randn(4, 100, 27), torch.randint(0, 10, (4,)), metadata)
        scores = model.predict_scores(batch)
        assert scores.shape == (4, 10)
        torch.testing.assert_close(
            scores.sum(dim=-1), torch.ones(4), atol=1e-6, rtol=0.0
        )

    def test_validation_auc_pr_payload_exposes_scores_and_columns(
        self,
        model: DummyModel,
    ) -> None:
        metadata: tuple[dict[str, int], ...] = ({"unused": 0},) * 4
        batch: tuple[
            torch.Tensor,
            torch.Tensor,
            tuple[dict[str, int], ...],
        ] = (
            torch.randn(4, 5, 27),
            torch.tensor([0, 1, 2, 0]),
            metadata,
        )
        result = model.validation_step(batch)

        inference = result.get("classification_inference")
        assert isinstance(inference, ClassificationInference)
        assert inference.scores.values.shape == (4, 10)
        assert inference.scores.column_labels == tuple(range(10))
        assert result["metadata"] == batch[2]


class TestDummyModelForecasting:
    """DummyModel for forecasting task."""

    @pytest.fixture
    def model(self) -> DummyModel:
        return DummyModel(task="forecasting", n_vars=63, horizon=30)

    def test_forward_shape(self, model: DummyModel) -> None:
        x = torch.randn(4, 90, 63)
        out = model(x)
        assert out.shape == (4, 30)

    def test_training_step_returns_scalar_loss(self, model: DummyModel) -> None:
        metadata: dict[str, torch.Tensor] = {}
        batch = (torch.randn(4, 90, 63), torch.randn(4, 30), metadata)
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_predict_returns_horizon(self, model: DummyModel) -> None:
        metadata: dict[str, torch.Tensor] = {}
        batch = (torch.randn(4, 90, 63), torch.randn(4, 30), metadata)
        preds = model.predict(batch)
        assert preds.shape == (4, 30)


class TestDummyModelAnomaly:
    """DummyModel for anomaly (reconstruction) task."""

    @pytest.fixture
    def model(self) -> DummyModel:
        return DummyModel(task="anomaly", n_vars=11, window_size=48)

    def test_forward_shape(self, model: DummyModel) -> None:
        x = torch.randn(4, 48, 11)
        out = model(x)
        assert out.shape == (4, 48, 11)

    def test_training_step_returns_scalar_loss(self, model: DummyModel) -> None:
        x = torch.randn(4, 48, 11)
        metadata: dict[str, torch.Tensor] = {}
        batch = (x, x.clone(), metadata)  # reconstruction target = input
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_predict_returns_reconstruction(self, model: DummyModel) -> None:
        x = torch.randn(4, 48, 11)
        metadata: dict[str, torch.Tensor] = {}
        batch = (x, x.clone(), metadata)
        preds = model.predict(batch)
        assert preds.shape == (4, 48, 11)


class TestModelSummary:
    """Test model_summary utility."""

    def test_returns_required_keys(self) -> None:
        model = DummyModel(task="classification", n_vars=27, n_classes=10)
        summary = model_summary(model)
        assert "param_count" in summary
        assert "trainable_params" in summary
        assert "model_size_mb" in summary

    def test_param_count_positive(self) -> None:
        model = DummyModel(task="classification", n_vars=27, n_classes=10)
        summary = model_summary(model)
        assert summary["param_count"] > 0
        assert summary["trainable_params"] > 0

    def test_model_size_reasonable(self) -> None:
        model = DummyModel(task="classification", n_vars=27, n_classes=10)
        summary = model_summary(model)
        assert summary["model_size_mb"] < 1.0  # tiny model


# ═══════════════════════════════════════════════════════════════════
# Trainer Tests
# ═══════════════════════════════════════════════════════════════════


def _make_classification_loaders(
    n_train=40, n_val=20, n_vars=27, window=50, n_classes=10, batch_size=8
):
    """Create tiny train/val DataLoaders for classification testing."""
    X_train = torch.randn(n_train, window, n_vars)
    y_train = torch.randint(0, n_classes, (n_train,))
    X_val = torch.randn(n_val, window, n_vars)
    y_val = torch.randint(0, n_classes, (n_val,))

    # Wrap in DataLoader with metadata (empty dicts)
    class SimpleDS(torch.utils.data.Dataset):
        def __init__(self, X, y):
            self.X, self.y = X, y

        def __len__(self):
            return len(self.X)

        def __getitem__(self, i):
            return self.X[i], self.y[i], {}

    train_loader = DataLoader(SimpleDS(X_train, y_train), batch_size=batch_size)
    val_loader = DataLoader(SimpleDS(X_val, y_val), batch_size=batch_size)
    return train_loader, val_loader


class _FixedEpochDataset(torch.utils.data.Dataset):
    def __len__(self) -> int:
        return 5

    def __getitem__(self, index: int):
        return torch.tensor([[float(index)]]), torch.tensor([0.0]), {"index": index}


@final
class _FixedEpochModel(BaseModel):
    def __init__(self) -> None:
        super().__init__(task="forecasting", n_vars=1)
        self.weight = nn.Parameter(torch.tensor(0.0))
        self.seen_indices: list[int] = []
        self.validation_calls = 0
        self.optimizer_calls = 0

    @override
    def configure_optimizers(
        self,
        cfg: OptimizerConfiguration | None = None,
    ) -> torch.optim.Optimizer:
        del cfg
        self.optimizer_calls += 1
        return torch.optim.SGD(self.parameters(), lr=1.0)

    @override
    def training_step(self, batch: FixedFitBatch) -> torch.Tensor:
        indices = batch[2]["index"]
        if not isinstance(indices, torch.Tensor):
            raise TypeError("collated index metadata must be a tensor")
        self.seen_indices.extend(int(index) for index in indices.unbind())
        return -self.weight

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


_MalformedBatch = tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]


@final
class _MalformedValidationDataset(torch.utils.data.Dataset[_MalformedBatch]):
    def __len__(self) -> int:
        return 2

    @override
    def __getitem__(self, index: int) -> _MalformedBatch:
        return (
            torch.tensor([[float(index)]]),
            torch.tensor(index % 2, dtype=torch.long),
            {"index": torch.tensor(index)},
        )


class _MalformedValidationResult(TypedDict):
    loss: torch.Tensor
    predictions: torch.Tensor
    targets: torch.Tensor
    metadata: dict[str, torch.Tensor]
    classification_inference: NDArray[np.float64]


@final
class _ExplicitScoreModel(BaseModel):
    def __init__(self) -> None:
        super().__init__(
            task="classification",
            n_vars=1,
        )
        self.weight: nn.Parameter = nn.Parameter(torch.tensor(0.0))

    @override
    def configure_optimizers(
        self,
        cfg: OptimizerConfiguration | None = None,
    ) -> torch.optim.Optimizer:
        del cfg
        return torch.optim.SGD(self.parameters(), lr=0.1)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        class_one = x[:, 0, 0]
        logits = torch.stack((1.0 - class_one, class_one), dim=1)
        return logits + self.weight


@final
class _MissingClassificationLabelsModel(BaseModel):
    def __init__(self) -> None:
        super().__init__(task="classification", n_vars=1)
        self.weight = nn.Parameter(torch.tensor(0.0))

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0], 2), dtype=x.dtype) + self.weight


class TestTrainer:
    """Tests for the Trainer class."""

    def test_fit_runs_without_error(self) -> None:
        model = DummyModel(task="classification", n_vars=27, n_classes=10)
        train_loader, val_loader = _make_classification_loaders()
        trainer = Trainer(device="cpu")
        history = trainer.fit(
            model, train_loader, val_loader, max_epochs=3, patience=10
        )
        assert "train_loss" in history
        assert "val_loss" in history
        assert len(history["train_loss"]) == 3

    @pytest.mark.parametrize("score_kind", ("boolean", "integer"))
    def test_fit_rejects_nonfloating_active_validation_scores(
        self,
        score_kind: str,
    ) -> None:
        loader = DataLoader(_ScoreAwareDataset(), batch_size=2, drop_last=False)
        cfg = OmegaConf.create(
            {
                "training": {
                    "checkpoint_metric": "auc_pr",
                    "checkpoint_mode": "max",
                }
            }
        )

        with pytest.raises(AucPrInputError, match="finite real scores required"):
            _ = Trainer(cfg=cfg, device="cpu").fit(
                _MalformedScoreModel(score_kind=score_kind),
                loader,
                loader,
                max_epochs=1,
                patience=1,
                gradient_clip_val=0.0,
                classification_class_labels=(0, 1, 2),
            )

    def test_history_has_cost(self) -> None:
        model = DummyModel(task="classification", n_vars=27, n_classes=10)
        train_loader, val_loader = _make_classification_loaders()
        trainer = Trainer(device="cpu")
        history = trainer.fit(model, train_loader, val_loader, max_epochs=2)
        assert "cost" in history
        assert history["cost"]["param_count"] > 0
        assert history["cost"]["wall_time_seconds"] >= 0  # tiny model may round to 0

    def test_fit_ignores_caller_supplied_validation_result(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        loader: DataLoader[_MalformedBatch] = DataLoader(
            _MalformedValidationDataset(),
            batch_size=2,
            drop_last=False,
        )
        cfg = OmegaConf.create(
            {
                "training": {
                    "checkpoint_metric": "f1_macro",
                    "checkpoint_mode": "max",
                }
            }
        )
        model = _ExplicitScoreModel()

        def malformed_validation_step(
            batch: _MalformedBatch,
        ) -> _MalformedValidationResult:
            targets = batch[1]
            return {
                "loss": torch.tensor(0.1),
                "predictions": torch.zeros_like(targets),
                "targets": targets,
                "metadata": batch[2],
                "classification_inference": np.ones((targets.shape[0], 2)),
            }

        monkeypatch.setattr(
            model,
            "validation_step",
            malformed_validation_step,
        )

        history = Trainer(cfg=cfg, device="cpu").fit(
            model,
            loader,
            loader,
            max_epochs=1,
            patience=1,
            gradient_clip_val=0.0,
            classification_class_labels=(0, 1),
        )
        assert history["val_metrics"][0]["auc_pr"] == 1.0

    def test_fit_publishes_nonperfect_active_scores_against_sklearn(self) -> None:
        dataset = _ScoreAwareDataset()
        loader = DataLoader(dataset, batch_size=2, drop_last=False)
        cfg = OmegaConf.create(
            {
                "training": {
                    "checkpoint_metric": "auc_pr",
                    "checkpoint_mode": "max",
                }
            }
        )

        model = _ScoreAwareModel()
        history = Trainer(cfg=cfg, device="cpu").fit(
            model,
            loader,
            loader,
            max_epochs=1,
            patience=1,
            gradient_clip_val=0.0,
            classification_class_labels=(0, 1, 2),
        )

        target_items = tuple(int(target) for target in dataset.targets)
        features = torch.stack([dataset[index][0] for index in range(len(dataset))])
        scores: NDArray[np.float64] = np.asarray(
            model.forward(features).detach().numpy(),
            dtype=np.float64,
        )
        column_by_label = {label: label for label in (0, 1, 2)}
        expected_per_class = tuple(
            sklearn_metrics_module.average_precision_score(
                np.asarray(
                    tuple(target == label for target in target_items),
                    dtype=np.bool_,
                ),
                scores[:, column_by_label[label]],
            )
            for label in (0, 1, 2)
        )
        expected = float(sum(expected_per_class) / len(expected_per_class))
        metrics = history["val_metrics"][0]
        assert expected != 1.0
        assert metrics["auc_pr"] == expected
        assert metrics["auc_pr_valid"] is True
        assert metrics["auc_pr_expected_class_count"] == 3
        assert metrics["auc_pr_valid_class_count"] == 3
        assert metrics["auc_pr_coverage"] == 1.0
        assert history["best_metric"] == expected

    def test_trainer_without_declared_labels_cannot_publish_auc(self) -> None:
        loader: DataLoader[_MalformedBatch] = DataLoader(
            _MalformedValidationDataset(),
            batch_size=2,
            drop_last=False,
        )
        cfg = OmegaConf.create(
            {"training": {"checkpoint_metric": "f1_macro", "checkpoint_mode": "max"}}
        )
        history = Trainer(cfg=cfg, device="cpu").fit(
            _MissingClassificationLabelsModel(),
            loader,
            loader,
            max_epochs=1,
            patience=1,
            gradient_clip_val=0.0,
        )
        assert history["val_metrics"][0]["auc_pr"] is None
        assert history["val_metrics"][0]["auc_pr_valid"] is False

    def test_fixed_epoch_fit_uses_tail_every_epoch_and_retains_last_state(self) -> None:
        # Given
        model = _FixedEpochModel()
        loader = DataLoader(
            _FixedEpochDataset(),
            batch_size=2,
            shuffle=False,
            drop_last=False,
        )
        cfg = OmegaConf.create(
            {
                "training": {
                    "gradient_clip_val": 0.0,
                    "scheduler": None,
                },
            }
        )

        # When
        history = Trainer(cfg=cfg, device="cpu").fit_fixed_epochs(
            model,
            loader,
            epoch_budget=3,
        )

        # Then
        assert history == {
            "train_loss": history["train_loss"],
            "epochs_run": 3,
            "scheduler_identity": "none",
            "scheduler_policy": "no_scheduler",
        }
        assert len(history["train_loss"]) == 3
        assert model.seen_indices == [0, 1, 2, 3, 4] * 3
        assert model.seen_indices.count(4) == 3
        assert model.validation_calls == 0
        torch.testing.assert_close(model.weight.detach(), torch.tensor(9.0))

    @pytest.mark.parametrize(
        "scheduler_name",
        ["reduce_on_plateau", "reduce_lr_on_plateau"],
    )
    def test_fixed_epoch_fit_rejects_validation_scheduler_before_mutation(
        self,
        scheduler_name: str,
    ) -> None:
        # Given
        model = _FixedEpochModel()
        initial_state = model.weight.detach().clone()
        loader = DataLoader(_FixedEpochDataset(), batch_size=2, drop_last=False)
        cfg = OmegaConf.create(
            {
                "training": {
                    "gradient_clip_val": 0.0,
                    "scheduler": scheduler_name,
                },
            }
        )

        # When / Then
        with pytest.raises(ValueError, match="validation-dependent"):
            Trainer(cfg=cfg, device="cpu").fit_fixed_epochs(
                model,
                loader,
                epoch_budget=2,
            )
        assert model.optimizer_calls == 0
        torch.testing.assert_close(model.weight.detach(), initial_state)

    @pytest.mark.parametrize("epoch_budget", [True, 0, -1, 1.5, np.nan])
    def test_fixed_epoch_fit_rejects_invalid_budget_before_mutation(
        self,
        epoch_budget: bool | int | float,
    ) -> None:
        # Given
        model = _FixedEpochModel()
        initial_state = model.weight.detach().clone()
        loader = DataLoader(_FixedEpochDataset(), batch_size=2, drop_last=False)

        # When / Then
        with pytest.raises(ValueError, match="epoch budget"):
            Trainer(device="cpu").fit_fixed_epochs(
                model,
                loader,
                epoch_budget=epoch_budget,
            )
        assert model.optimizer_calls == 0
        torch.testing.assert_close(model.weight.detach(), initial_state)

    def test_fixed_epoch_fit_rejects_dropped_tail_before_mutation(self) -> None:
        # Given
        model = _FixedEpochModel()
        initial_state = model.weight.detach().clone()
        loader = DataLoader(_FixedEpochDataset(), batch_size=2, drop_last=True)

        # When / Then
        with pytest.raises(ValueError, match="drop_last=False"):
            Trainer(device="cpu").fit_fixed_epochs(model, loader, epoch_budget=2)
        assert model.optimizer_calls == 0
        torch.testing.assert_close(model.weight.detach(), initial_state)

    def test_early_stopping_triggers(self) -> None:
        es = EarlyStopping(patience=3)
        # Simulate non-improving val_loss
        for i in range(10):
            stopped = es.step(1.0, i)
            if stopped:
                break
        assert stopped
        assert es.counter == 3

    def test_checkpoint_save_load(self, tmp_path) -> None:
        model = DummyModel(task="classification", n_vars=27, n_classes=10)
        optimizer = model.configure_optimizers()

        # Get predictions before save
        x = torch.randn(2, 50, 27)
        metadata: dict[str, torch.Tensor] = {}
        batch = (x, torch.zeros(2, dtype=torch.long), metadata)
        pred_before = model.predict(batch).clone()

        # Save
        ckpt_path = Trainer.save_checkpoint(model, optimizer, epoch=5, path=tmp_path)
        assert ckpt_path.exists()

        # Modify model weights (simulate continued training)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p))

        # Load
        epoch = Trainer.load_checkpoint(model, optimizer, tmp_path)
        assert epoch == 5

        # Predictions should match pre-save
        pred_after = model.predict(batch)
        torch.testing.assert_close(pred_before, pred_after)

    def test_forecasting_trainer(self) -> None:
        model = DummyModel(task="forecasting", n_vars=10, horizon=7)

        class ForecastDS(torch.utils.data.Dataset):
            def __init__(self, n):
                self.X = torch.randn(n, 30, 10)
                self.y = torch.randn(n, 7)

            def __len__(self):
                return len(self.X)

            def __getitem__(self, i):
                return self.X[i], self.y[i], {}

        train_loader = DataLoader(ForecastDS(20), batch_size=4)
        val_loader = DataLoader(ForecastDS(10), batch_size=4)
        trainer = Trainer(device="cpu")
        history = trainer.fit(model, train_loader, val_loader, max_epochs=2)
        assert len(history["train_loss"]) == 2

    def test_classification_checkpoint_metric_tracks_f1_macro(self) -> None:
        model = DummyModel(task="classification", n_vars=10, n_classes=3)
        train_loader, val_loader = _make_classification_loaders(
            n_vars=10, n_classes=3, batch_size=4
        )
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 4,
                    "max_epochs": 2,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                    "checkpoint_metric": "f1_macro",
                    "checkpoint_mode": "max",
                }
            }
        )
        trainer = Trainer(cfg=cfg, device="cpu")
        history = trainer.fit(model, train_loader, val_loader)

        assert history["best_metric_name"] == "f1_macro"
        assert history["best_metric_mode"] == "max"
        assert history["best_metric"] is not None
        assert "f1_macro" in history["val_metrics"][0]

    def test_explicit_zero_gradient_clip_patience_and_max_epochs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        train_loader, val_loader = _make_classification_loaders(
            n_train=8, n_val=4, n_vars=10, n_classes=3, batch_size=4
        )
        cfg = OmegaConf.create(
            {
                "training": {
                    "max_epochs": 1,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                }
            }
        )
        clip_values: list[float] = []

        def record_clip(parameters, max_norm, *args, **kwargs):
            clip_values.append(float(max_norm))
            return torch.tensor(0.0)

        monkeypatch.setattr(nn.utils, "clip_grad_norm_", record_clip)

        Trainer(cfg=cfg, device="cpu").fit(
            DummyModel(task="classification", n_vars=10, n_classes=3),
            train_loader,
            val_loader,
            gradient_clip_val=0.0,
        )
        assert clip_values == []

        history = Trainer(cfg=cfg, device="cpu").fit(
            DummyModel(task="classification", n_vars=10, n_classes=3),
            train_loader,
            val_loader,
            patience=0,
        )
        assert history["epochs_run"] == 1
        assert history["stopped_early"] is True

        with pytest.raises(ValueError, match="max_epochs must be >= 1"):
            Trainer(cfg=cfg, device="cpu").fit(
                DummyModel(task="classification", n_vars=10, n_classes=3),
                train_loader,
                val_loader,
                max_epochs=0,
            )


class TestCostTracker:
    """Tests for CostTracker."""

    def test_tracks_wall_time(self) -> None:
        model = DummyModel(task="classification", n_vars=27, n_classes=10)
        with CostTracker(model) as tracker:
            time.sleep(0.01)
        assert tracker.results["wall_time_seconds"] > 0

    def test_tracks_param_count(self) -> None:
        model = DummyModel(task="classification", n_vars=27, n_classes=10)
        with CostTracker(model) as tracker:
            pass
        assert tracker.results["param_count"] > 0


# ═══════════════════════════════════════════════════════════════════
# ExperimentRunner Tests
# ═══════════════════════════════════════════════════════════════════


def _make_tiny_dataset(
    task="classification", n=40, n_vars=10, window=20, n_classes=3, horizon=5
):
    """Create a tiny in-memory dataset for experiment testing."""

    class TinyDS(torch.utils.data.Dataset):
        def __init__(self):
            self.X = torch.randn(n, window, n_vars)
            if task == "classification":
                self.y = torch.randint(0, n_classes, (n,))
            elif task == "forecasting":
                self.y = torch.randn(n, horizon)
            elif task == "anomaly":
                self.y = self.X.clone()  # reconstruction target

        def __len__(self):
            return n

        def __getitem__(self, i):
            metadata = (
                {"instance_id": f"instance_{i // 2}"}
                if task == "classification"
                else {}
            )
            return self.X[i], self.y[i], metadata

    return TinyDS()


class _ScoreAwareDataset(
    torch.utils.data.Dataset[
        tuple[torch.Tensor, torch.Tensor, dict[str, str | int | bytes]]
    ]
):
    """Tiny classification dataset with deterministic per-sample logits."""

    def __init__(
        self,
        instance_ids: tuple[str | int | bytes | None, ...] = (
            "inst_a",
            "inst_b",
            "inst_c",
            "inst_d",
            "inst_e",
            "inst_f",
        ),
    ) -> None:
        self.codes: torch.Tensor = torch.tensor(
            [0, 1, 2, 3, 4, 5], dtype=torch.float32
        )
        self.targets: torch.Tensor = torch.tensor(
            [0, 1, 2, 0, 1, 2], dtype=torch.long
        )
        if len(instance_ids) != len(self.codes):
            raise AssertionError("score-aware identity fixture must align with samples")
        self.instance_ids: tuple[str | int | bytes | None, ...] = instance_ids

    def __len__(self) -> int:
        return len(self.codes)

    @override
    def __getitem__(
        self,
        i: int,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, str | int | bytes]]:
        x = self.codes[i].view(1, 1).repeat(2, 1)
        instance_id = self.instance_ids[i]
        metadata = {} if instance_id is None else {"instance_id": instance_id}
        return x, self.targets[i], metadata


class _HeldoutScoreAwareDataset(_ScoreAwareDataset):
    def __init__(self) -> None:
        super().__init__()
        self.codes = torch.tensor(
            [0, 1, 2, 3, 4, 5, 4, 5],
            dtype=torch.float32,
        )
        self.targets = torch.tensor(
            [0, 1, 2, 0, 1, 2, 2, 1],
            dtype=torch.long,
        )
        self.instance_ids = (
            "inst_a",
            "inst_b",
            "inst_c",
            "inst_d",
            "inst_e",
            "inst_f",
            "inst_g",
            "inst_h",
        )


class _ScoreAwareModel(BaseModel):
    """Classification model with fixed logits for metric-plumbing tests."""

    def __init__(self, n_classes: int = 3) -> None:
        super().__init__(task="classification", n_vars=1)
        self.n_classes = n_classes
        self.dummy = nn.Parameter(torch.tensor(0.0))
        self.logit_table = torch.tensor(
            [
                [4.0, 1.0, 0.5],
                [3.0, 2.9, 2.8],
                [0.5, 1.0, 4.0],
                [3.5, 1.0, 0.5],
                [1.0, 4.0, 0.5],
                [2.8, 2.9, 2.7],
            ],
            dtype=torch.float32,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        codes = x[:, 0, 0].long()
        return self.logit_table[codes] + (self.dummy * 0.0)

    def configure_optimizers(self, cfg=None) -> torch.optim.Optimizer:
        return torch.optim.SGD([self.dummy], lr=0.0)


class _MalformedScoreModel(_ScoreAwareModel):
    score_kind: str

    def __init__(self, n_classes: int = 3, score_kind: str = "integer") -> None:
        super().__init__(n_classes=n_classes)
        self.score_kind = score_kind

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = super().forward(x)
        return self._malformed_scores(logits)

    def _malformed_scores(self, logits: torch.Tensor) -> torch.Tensor:
        if self.score_kind == "boolean":
            return logits > 2.5
        return logits.to(dtype=torch.int64)

    @override
    def _compute_loss(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        del outputs, targets
        return self.dummy * 0.0


@final
class _FoldMalformedScoreModel(_MalformedScoreModel):
    forward_calls: int

    def __init__(self, n_classes: int = 3, score_kind: str = "integer") -> None:
        super().__init__(n_classes=n_classes, score_kind=score_kind)
        self.forward_calls = 0

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = _ScoreAwareModel.forward(self, x)
        self.forward_calls += 1
        if self.forward_calls > 4:
            return self._malformed_scores(logits)
        return logits


@final
class _HeldoutMalformedScoreModel(_MalformedScoreModel):
    instance_count: ClassVar[int] = 0
    emit_malformed_scores: bool

    def __init__(self, n_classes: int = 3, score_kind: str = "integer") -> None:
        super().__init__(n_classes=n_classes, score_kind=score_kind)
        self.emit_malformed_scores = self.instance_count > 0
        type(self).instance_count += 1

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.emit_malformed_scores:
            return self._malformed_scores(_ScoreAwareModel.forward(self, x))
        return _ScoreAwareModel.forward(self, x)


class _ScoreAwareCV:
    def get_splits(
        self,
        n_samples: int,
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        return [
            (
                np.asarray([0, 1, 2], dtype=np.int64),
                np.arange(3, n_samples, dtype=np.int64),
            )
        ]


class _MixedValidationCV:
    def get_splits(
        self,
        _n_samples: int,
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        return [
            (
                np.asarray([0, 1, 2], dtype=np.int64),
                np.asarray([3, 4], dtype=np.int64),
            )
        ]


def _score_aware_runner(
    dataset: _ScoreAwareDataset,
    *,
    batch_size: int = 1,
    cv_strategy: _ScoreAwareCV | _MixedValidationCV | None = None,
) -> ExperimentRunner:
    return ExperimentRunner(
        model_class=_ScoreAwareModel,
        dataset=dataset,
        cv_strategy=cv_strategy or _ScoreAwareCV(),
        cfg=OmegaConf.create(
            {
                "training": {
                    "batch_size": batch_size,
                    "max_epochs": 1,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                }
            }
        ),
        model_kwargs={"n_classes": 3},
    )


def _malformed_score_runner(
    score_kind: str,
    model_class: type[_MalformedScoreModel] = _MalformedScoreModel,
) -> ExperimentRunner:
    return ExperimentRunner(
        model_class=model_class,
        dataset=_ScoreAwareDataset(),
        cv_strategy=_ScoreAwareCV(),
        cfg=OmegaConf.create(
            {
                "training": {
                    "batch_size": 2,
                    "max_epochs": 1,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                }
            }
        ),
        model_kwargs={"n_classes": 3, "score_kind": score_kind},
    )


def _forbid_metric_emission(
    *_args: object,
    **_kwargs: object,
) -> Never:
    raise AssertionError("malformed identities reached MetricRegistry")


class _ZeroShotForecastModel(BaseModel):
    """Zero-shot model that must be moved to device but not fitted."""

    is_zero_shot = True
    fit_calls = 0
    to_calls = 0

    def __init__(self, task="forecasting", n_vars=10, horizon=5) -> None:
        super().__init__(task=task, n_vars=n_vars)
        self.horizon = horizon
        self.dummy = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], self.horizon, device=x.device) + self.dummy

    def to(self, *args, **kwargs):
        type(self).to_calls += 1
        return super().to(*args, **kwargs)

    def training_step(self, batch):
        type(self).fit_calls += 1
        return torch.tensor(0.0, requires_grad=True)

    def predict(self, batch):
        return self.forward(batch[0])

    def configure_optimizers(self, cfg=None) -> torch.optim.Optimizer:
        return torch.optim.SGD([self.dummy], lr=0.0)


class _GroupedForecastDataset(torch.utils.data.Dataset):
    """Forecasting dataset with group metadata for MASE plumbing tests."""

    def __init__(self, include_order: bool = True, order_key: str = "target_start") -> None:
        self.X = torch.randn(12, 4, 2)
        self.y = torch.arange(12, dtype=torch.float32).view(12, 1)
        self.groups = np.array(["a"] * 6 + ["b"] * 6)
        self.include_order = include_order
        self.order_key = order_key

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int):
        metadata = {"well_id": self.groups[i]}
        if self.include_order:
            metadata[self.order_key] = i
        return self.X[i], self.y[i], metadata


class _ShutdownTargetForecastDataset(torch.utils.data.Dataset):
    def __init__(self) -> None:
        self.X = torch.randn(5, 4, 2)
        self.y = torch.tensor(
            [
                [1.0, 2.0, 3.0, 4.0],
                [0.0, 5.0, 6.0, 7.0],
                [0.0, 0.0, 0.0, 0.0],
                [8.0, 9.0, 10.0, 0.0],
                [11.0, 12.0, 13.0, 14.0],
            ],
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int):
        return self.X[i], self.y[i], {"target_start": i}


class TestExperimentRunner:
    """Tests for the ExperimentRunner orchestration."""

    def test_trainer_validation_edr_preserves_instance_ids(self) -> None:
        dataset = _ScoreAwareDataset()
        train_loader = DataLoader(
            torch.utils.data.Subset(dataset, [0, 1, 2]),
            batch_size=3,
        )
        val_loader = DataLoader(
            torch.utils.data.Subset(dataset, [3, 4, 5]),
            batch_size=3,
        )
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 3,
                    "max_epochs": 1,
                    "early_stopping_patience": 2,
                    "gradient_clip_val": 0.0,
                    "checkpoint_metric": "f1_macro",
                    "checkpoint_mode": "max",
                }
            }
        )

        history = Trainer(cfg=cfg, device="cpu").fit(
            _ScoreAwareModel(),
            train_loader,
            val_loader,
        )

        metrics = history["val_metrics"][0]
        assert metrics["edr_valid"] is True
        assert metrics["edr_event_count"] == 2
        assert metrics["edr_detected_event_count"] == 1

    def test_trainer_rejects_mixed_identity_batch_before_metric_emission(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dataset = _ScoreAwareDataset(
            ("train-a", "train-b", "train-c", "event-a", 101, "event-c")
        )
        train_loader = DataLoader(
            torch.utils.data.Subset(dataset, [0, 1, 2]),
            batch_size=3,
        )
        val_loader = DataLoader(
            torch.utils.data.Subset(dataset, [3, 4, 5]),
            batch_size=3,
        )
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 3,
                    "max_epochs": 1,
                    "early_stopping_patience": 2,
                    "gradient_clip_val": 0.0,
                    "checkpoint_metric": "f1_macro",
                    "checkpoint_mode": "max",
                }
            }
        )
        monkeypatch.setattr(
            MetricRegistry,
            "compute",
            staticmethod(_forbid_metric_emission),
        )

        with pytest.raises(EventDetectionInputError) as raised:
            _ = Trainer(cfg=cfg, device="cpu").fit(
                _ScoreAwareModel(),
                train_loader,
                val_loader,
            )

        assert raised.value.field == "instance_ids"

    def test_experiment_runner_direct_rejects_mixed_identity_batch_before_emission(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dataset = _ScoreAwareDataset(
            ("train-a", "train-b", "train-c", "event-a", 101, "event-c")
        )
        monkeypatch.setattr(
            MetricRegistry,
            "compute",
            staticmethod(_forbid_metric_emission),
        )

        with pytest.raises(EventDetectionInputError) as raised:
            assert (
                _score_aware_runner(dataset, batch_size=3).run(use_mlflow=False)
                is not None
            )

        assert raised.value.field == "instance_ids"

    def test_experiment_runner_nested_rejects_mixed_fold_batch_before_emission(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dataset = _ScoreAwareDataset(
            ("train-a", "train-b", "train-c", "event-a", 101, "heldout-a")
        )
        monkeypatch.setattr(
            MetricRegistry,
            "compute",
            staticmethod(_forbid_metric_emission),
        )

        with pytest.raises(EventDetectionInputError) as raised:
            _ = _score_aware_runner(
                dataset,
                batch_size=2,
                cv_strategy=_MixedValidationCV(),
            ).run_nested(
                train_pool=np.arange(5, dtype=np.int64),
                test_indices=np.asarray([5], dtype=np.int64),
                use_mlflow=False,
            )

        assert raised.value.field == "instance_ids"

    @pytest.mark.parametrize(
        "validation_instance_ids",
        (
            (101, "inst_e", "inst_f"),
            (True, "inst_e", "inst_f"),
            (b"inst_d", "inst_e", "inst_f"),
            (" ", "inst_e", "inst_f"),
            ("inst_d", None, "inst_f"),
        ),
        ids=("numeric", "boolean", "bytes", "blank", "partial_batch"),
    )
    def test_experiment_runner_direct_rejects_malformed_present_instance_ids(
        self,
        validation_instance_ids: tuple[str | int | bytes | None, ...],
    ) -> None:
        dataset = _ScoreAwareDataset(
            ("inst_a", "inst_b", "inst_c", *validation_instance_ids)
        )

        with pytest.raises(EventDetectionInputError) as raised:
            assert _score_aware_runner(dataset).run(use_mlflow=False) is not None

        assert raised.value.field == "instance_ids"

    @pytest.mark.parametrize(
        "heldout_instance_ids",
        (
            (101, "heldout-f"),
            (" ", "heldout-f"),
            ("heldout-e", None),
        ),
        ids=("numeric", "blank", "partial_batch"),
    )
    def test_experiment_runner_nested_rejects_malformed_present_instance_ids(
        self,
        heldout_instance_ids: tuple[str | int | bytes | None, ...],
    ) -> None:
        dataset = _ScoreAwareDataset(
            ("train-a", "train-b", "train-c", "train-d", *heldout_instance_ids)
        )

        with pytest.raises(EventDetectionInputError) as raised:
            _ = _score_aware_runner(dataset).run_nested(
                train_pool=np.arange(4, dtype=np.int64),
                test_indices=np.arange(4, 6, dtype=np.int64),
                use_mlflow=False,
            )

        assert raised.value.field == "instance_ids"

    def test_experiment_runner_all_missing_instance_metadata_keeps_edr_unavailable(
        self,
    ) -> None:
        dataset = _ScoreAwareDataset((None, None, None, None, None, None))

        results = _score_aware_runner(dataset).run(use_mlflow=False)

        metrics = results["fold_results"][0]["metrics"]
        assert metrics["edr"] is None
        assert metrics["edr_valid"] is False
        assert metrics["edr_unavailable_reason"] == "missing_instance_ids"

    def test_normalized_subset_uses_train_stats(self) -> None:
        """Validation subset must use training mean/std, not its own."""
        data = [
            (torch.tensor([[float(i)]]), torch.tensor(float(i)), {}) for i in range(20)
        ]
        train_idx = list(range(10))
        val_idx = list(range(10, 20))

        train_vals = torch.stack([data[i][0] for i in train_idx])
        mean = train_vals.mean(dim=0)
        std = train_vals.std(dim=0)

        train_subset = NormalizedSubset(data, train_idx, mean, std)
        val_subset = NormalizedSubset(data, val_idx, mean, std)

        train_item = train_subset[0][0]
        val_item = val_subset[0][0]
        expected = (torch.tensor([[10.0]]) - mean) / std

        assert train_item.shape == torch.Size([1, 1])
        assert torch.allclose(val_item, expected, atol=1e-5)

    def test_normalized_subset_preserves_fully_zero_shutdown_targets(self) -> None:
        ds = _ShutdownTargetForecastDataset()
        indices = list(range(len(ds)))
        mean, std = NormalizedSubset.compute_stats(ds, indices)
        subset = NormalizedSubset(ds, indices, mean, std)

        for index in indices:
            _features, target, _metadata = subset[index]
            torch.testing.assert_close(target, ds.y[index])

    def test_normalized_subset_preserves_partial_zero_horizons(self) -> None:
        ds = _ShutdownTargetForecastDataset()
        filtered_indices = [0, 1, 3, 4]
        mean, std = NormalizedSubset.compute_stats(ds, filtered_indices)
        subset = NormalizedSubset(ds, filtered_indices, mean, std)

        for subset_index, dataset_index in enumerate(filtered_indices):
            _features, target, _metadata = subset[subset_index]
            torch.testing.assert_close(target, ds.y[dataset_index])

    def test_forecasting_fold_exposes_raw_target_scale_metadata(self) -> None:
        ds = _ShutdownTargetForecastDataset()
        runner = ExperimentRunner(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=TemporalSplitCV(train_ratio=0.8),
            cfg=OmegaConf.create(
                {
                    "data": {
                        "target_column": "physical_target",
                        "preprocessing_contract": {
                            "target": {
                                "identity": "physical_identity",
                                "unit": "unit/day",
                            }
                        },
                    },
                    "training": {
                        "batch_size": 2,
                        "max_epochs": 1,
                        "early_stopping_patience": 5,
                        "gradient_clip_val": 1.0,
                    },
                }
            ),
            model_kwargs={"task": "forecasting", "n_vars": 2, "horizon": 4},
        )

        results = runner.run(use_mlflow=False)
        metadata = results["fold_results"][0]["target_normalization_metadata"]

        assert metadata == {
            "policy": "raw_physical_target",
            "target_column": "physical_target",
            "target_identity": "physical_identity",
            "target_unit": "unit/day",
            "target_normalization_enabled": False,
            "inverse_transform": False,
        }

    def test_classification_experiment(self) -> None:
        ds = _make_tiny_dataset("classification", n_classes=3)
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 8,
                    "max_epochs": 2,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                },
                "mlflow": {"tracking_uri": "mlruns", "experiment_prefix": "test"},
            }
        )
        runner = ExperimentRunner(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={"task": "classification", "n_vars": 10, "n_classes": 3},
        )
        results = runner.run(use_mlflow=False)
        assert len(results["fold_results"]) == 1
        assert "metrics" in results["fold_results"][0]
        assert "f1_macro" in results["fold_results"][0]["metrics"]

    def test_runtime_adjustments_are_in_experiment_results(self) -> None:
        ds = _make_tiny_dataset("classification", n_classes=3)

        class EmptyCV:
            def get_splits(self, _n_samples):
                return []

        runner = ExperimentRunner(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=EmptyCV(),
            cfg=OmegaConf.create({"training": {"batch_size": 8, "max_epochs": 1}}),
            model_kwargs={"task": "classification", "n_vars": 10, "n_classes": 3},
            runtime_adjustments={"patchtst_short_window": {"patch_len": {"from": 16, "to": 14}}},
        )

        results = runner.run(use_mlflow=False)

        patchtst_adjustment = results["runtime_adjustments"][
            "patchtst_short_window"
        ]
        assert isinstance(patchtst_adjustment, dict)
        patch_len = patchtst_adjustment["patch_len"]
        assert isinstance(patch_len, dict)
        assert patch_len == {
            "from": 16,
            "to": 14,
        }

    def test_forecasting_experiment(self) -> None:
        ds = _make_tiny_dataset("forecasting", horizon=5)
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 8,
                    "max_epochs": 2,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                },
            }
        )
        runner = ExperimentRunner(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={"task": "forecasting", "n_vars": 10, "horizon": 5},
        )
        results = runner.run(use_mlflow=False)
        assert "mae" in results["fold_results"][0]["metrics"]

    def test_forecasting_experiment_threads_grouped_mase_metadata(self) -> None:
        ds = _GroupedForecastDataset()
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = OmegaConf.create(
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
        )
        runner = ExperimentRunner(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={"task": "forecasting", "n_vars": 2, "horizon": 1},
        )

        results = runner.run(use_mlflow=False)
        metrics = results["fold_results"][0]["metrics"]

        assert "mase_flat" in metrics
        assert "mase_group_macro" in metrics
        assert "mase_group_weighted" in metrics
        assert metrics["mase_aggregation"] == "group_weighted"
        assert metrics["mase_denominator_source"] == "grouped_train"
        assert metrics["mase_seasonal_period"] == 2
        assert results["mase_seasonal_period"] == 2
        assert results["fold_results"][0]["mase_seasonal_period"] == 2

    def test_forecasting_mase_context_uses_raw_dataset_targets(self) -> None:
        ds = _GroupedForecastDataset()
        runner = ExperimentRunner(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=TemporalSplitCV(train_ratio=0.7),
            cfg=OmegaConf.create({"training": {"batch_size": 4, "max_epochs": 1}}),
            model_kwargs={"task": "forecasting", "n_vars": 2, "horizon": 1},
        )

        y_train, y_train_groups, y_train_order = runner._collect_forecasting_mase_context(
            [0, 1, 2]
        )

        np.testing.assert_allclose(y_train.reshape(-1), np.array([0.0, 1.0, 2.0]))
        np.testing.assert_array_equal(y_train_groups, np.array(["a", "a", "a"], dtype=object))
        np.testing.assert_array_equal(y_train_order, np.array([0, 1, 2], dtype=object))

    def test_forecasting_experiment_marks_mase_unavailable_when_order_missing(self) -> None:
        ds = _GroupedForecastDataset(include_order=False)
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 4,
                    "max_epochs": 1,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                },
            }
        )
        runner = ExperimentRunner(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={"task": "forecasting", "n_vars": 2, "horizon": 1},
        )

        results = runner.run(use_mlflow=False)
        metrics = results["fold_results"][0]["metrics"]

        assert "mae" in metrics
        assert "rmse" in metrics
        mase = metrics["mase"]
        assert isinstance(mase, float)
        assert np.isnan(mase)
        assert metrics["mase_aggregation"] == "unavailable"

    def test_extract_temporal_order_prefers_target_start_over_start_idx(self) -> None:
        metadata = {"target_start": torch.tensor([10, 11]), "start_idx": torch.tensor([1, 2])}

        order = ExperimentRunner._extract_order_ids(metadata)

        np.testing.assert_array_equal(order, np.array([10, 11], dtype=object))

    def test_extract_temporal_order_accepts_start_idx_fallback(self) -> None:
        metadata = {"start_idx": torch.tensor([1, 2, 3])}

        order = ExperimentRunner._extract_order_ids(metadata)

        np.testing.assert_array_equal(order, np.array([1, 2, 3], dtype=object))

    def test_anomaly_experiment(self) -> None:
        ds = _make_tiny_dataset("anomaly")
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 8,
                    "max_epochs": 2,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                },
            }
        )
        runner = ExperimentRunner(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={"task": "anomaly", "n_vars": 10, "window_size": 20},
        )
        results = runner.run(use_mlflow=False)
        assert "error_mean" in results["fold_results"][0]["metrics"]

    def test_zero_shot_experiment_skips_fit_and_returns_zero_epoch_history(self) -> None:
        _ZeroShotForecastModel.fit_calls = 0
        _ZeroShotForecastModel.to_calls = 0
        ds = _make_tiny_dataset("forecasting", horizon=5)
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 8,
                    "max_epochs": 3,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                },
            }
        )
        runner = ExperimentRunner(
            model_class=_ZeroShotForecastModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={"task": "forecasting", "n_vars": 10, "horizon": 5},
        )

        results = runner.run(use_mlflow=False)
        history = results["fold_results"][0]["history"]

        assert _ZeroShotForecastModel.fit_calls == 0
        assert _ZeroShotForecastModel.to_calls >= 1
        assert history["epochs_run"] == 0
        assert history["best_epoch"] is None
        assert history["final_train_loss"] is None
        assert history["final_val_loss"] is None

    def test_aggregate_metrics(self) -> None:
        ds = _make_tiny_dataset("classification", n_classes=3, n=60)

        cv = ExpandingWindowCV(n_splits=2, min_train_ratio=0.4)
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 8,
                    "max_epochs": 2,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                },
            }
        )
        runner = ExperimentRunner(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={"task": "classification", "n_vars": 10, "n_classes": 3},
        )
        results = runner.run(use_mlflow=False)
        assert "f1_macro_mean" in results["aggregate"]
        assert "f1_macro_std" in results["aggregate"]

    def test_mlflow_logging(self, tmp_path) -> None:
        """MLflow runs are logged when enabled."""
        ds = _make_tiny_dataset("classification", n_classes=3)
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 8,
                    "max_epochs": 2,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                },
                "mlflow": {
                    "tracking_uri": str(tmp_path / "mlruns"),
                    "experiment_prefix": "test",
                },
            }
        )
        runner = ExperimentRunner(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={"task": "classification", "n_vars": 10, "n_classes": 3},
        )
        _ = runner.run(use_mlflow=True)
        # Check MLflow directory was created
        mlruns_dir = tmp_path / "mlruns"
        assert mlruns_dir.exists()

    def test_mlflow_metric_value_accepts_only_finite_real_numbers(self) -> None:
        assert ExperimentRunner._is_mlflow_metric_value(1)
        assert ExperimentRunner._is_mlflow_metric_value(1.5)
        assert ExperimentRunner._is_mlflow_metric_value(np.float64(2.0))

        for value in (True, False, np.nan, np.inf, "x", [1], {"a": 1}):
            assert not ExperimentRunner._is_mlflow_metric_value(value)

    def test_mlflow_metric_logging_sends_provenance_to_params(self) -> None:
        class FakeMLflow:
            def __init__(self) -> None:
                self.metrics: list[tuple[str, float]] = []
                self.params: list[tuple[str, str]] = []

            def log_metric(self, key: str, value: float) -> None:
                self.metrics.append((key, value))

            def log_param(self, key: str, value: str) -> None:
                self.params.append((key, value))

        fake = FakeMLflow()
        ExperimentRunner._log_mlflow_values(
            fake,
            "val",
            {
                "mae": 1.25,
                "mase": np.nan,
                "mase_aggregation": "unavailable",
                "mase_denominator_source": "missing_order",
                "stopped_early": True,
                "confusion_matrix": [[1, 0], [0, 1]],
            },
        )

        assert fake.metrics == [("val_mae", 1.25)]
        assert ("val_mase_aggregation", "unavailable") in fake.params
        assert ("val_mase_denominator_source", "missing_order") in fake.params
        assert ("val_stopped_early", "True") in fake.params
        assert not any(key == "val_mase" for key, _ in fake.metrics)
        assert not any(key == "val_confusion_matrix" for key, _ in fake.metrics)

    def test_mlflow_parent_and_nested_logging_helpers_skip_non_numeric(self) -> None:
        class FakeMLflow:
            def __init__(self) -> None:
                self.metrics: list[tuple[str, float]] = []
                self.params: list[tuple[str, str]] = []

            def log_metric(self, key: str, value: float) -> None:
                self.metrics.append((key, value))

            def log_param(self, key: str, value: str) -> None:
                self.params.append((key, value))

        fake = FakeMLflow()
        ExperimentRunner._log_mlflow_values(
            fake,
            "",
            {"mae_mean": 1.0, "mase_mean": np.nan, "mase_aggregation": "unavailable"},
        )
        ExperimentRunner._log_mlflow_values(
            fake,
            "test",
            {"rmse": np.float64(2.0), "mase_denominator_source": "missing_order"},
        )

        assert ("mae_mean", 1.0) in fake.metrics
        assert ("test_rmse", 2.0) in fake.metrics
        assert ("mase_aggregation", "unavailable") in fake.params
        assert ("test_mase_denominator_source", "missing_order") in fake.params
        assert not any(key == "mase_mean" for key, _ in fake.metrics)

    def test_nested_classification(self) -> None:
        """run_nested: inner CV + retrain + held-out test for classification."""
        ds = _make_tiny_dataset("classification", n=80, n_classes=3)
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 8,
                    "max_epochs": 2,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                },
            }
        )
        runner = ExperimentRunner(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={"task": "classification", "n_vars": 10, "n_classes": 3},
        )

        # Simulate 80/20 holdout
        train_pool = np.arange(0, 64)
        test_indices = np.arange(64, 80)

        results = runner.run_nested(
            train_pool=train_pool,
            test_indices=test_indices,
            use_mlflow=False,
        )

        # Structure checks
        assert "test_metrics" in results
        assert "cv_aggregate" in results
        assert "cv_fold_results" in results
        assert "retrain_history" in results
        assert results["n_train"] == 64
        assert results["n_test"] == 16

        # Test metrics are scalar classification metrics
        tm = results["test_metrics"]
        assert "accuracy" in tm
        assert "f1_macro" in tm
        accuracy = tm["accuracy"]
        assert isinstance(accuracy, (int, float))
        assert 0.0 <= accuracy <= 1.0

    def test_nested_forecasting(self) -> None:
        """run_nested: inner CV + retrain + held-out test for forecasting."""
        ds = _make_tiny_dataset("forecasting", n=80, horizon=5)
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 8,
                    "max_epochs": 2,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                },
            }
        )
        runner = ExperimentRunner(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={"task": "forecasting", "n_vars": 10, "horizon": 5},
        )

        train_pool = np.arange(0, 64)
        test_indices = np.arange(64, 80)

        results = runner.run_nested(
            train_pool=train_pool,
            test_indices=test_indices,
            use_mlflow=False,
        )

        assert "test_metrics" in results
        assert "mae" in results["test_metrics"]
        assert results["n_train"] == 64
        assert results["n_test"] == 16
        cv_folds = results["cv_fold_results"]
        assert isinstance(cv_folds, list)
        assert all(
            isinstance(fold, dict) and "instance_ids" in fold for fold in cv_folds
        )

    def test_active_fold_scores_publish_auc_and_preserve_instance_ids(
        self,
    ) -> None:
        ds = _ScoreAwareDataset()
        cv = TemporalSplitCV(train_ratio=0.5)
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 2,
                    "max_epochs": 1,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                },
            }
        )
        runner = ExperimentRunner(
            model_class=_ScoreAwareModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={"n_classes": 3},
        )

        results = runner.run(use_mlflow=False)
        metrics = results["fold_results"][0]["metrics"]

        val_target_items = (0, 1, 2)
        val_targets: NDArray[np.int64] = np.asarray(
            val_target_items,
            dtype=np.int64,
        )
        mean, std = NormalizedSubset.compute_stats(ds, [0, 1, 2])
        val_features = torch.stack([ds[i][0] for i in [3, 4, 5]])
        val_features = (val_features - mean) / std
        expected_model = _ScoreAwareModel()
        val_logits = expected_model.forward(val_features)
        val_scores: NDArray[np.float64] = val_logits.detach().cpu().numpy()
        val_instance_ids = np.array(["inst_d", "inst_e", "inst_f"])
        expected = MetricRegistry.compute_classification(
            val_logits.argmax(dim=1).numpy(),
            val_targets,
            class_labels=(0, 1, 2),
            instance_ids=val_instance_ids,
        )

        observed_auc_pr = metrics["auc_pr"]
        observed_edr = metrics["edr"]
        expected_edr = expected["edr"]
        assert isinstance(observed_auc_pr, float)
        expected_auc_pr = float(
            sum(
                sklearn_metrics_module.average_precision_score(
                    np.asarray(
                        tuple(target == label for target in val_target_items),
                        dtype=np.bool_,
                    ),
                    val_scores[:, label],
                )
                for label in (0, 1, 2)
            )
            / 3
        )
        assert observed_auc_pr == expected_auc_pr
        assert metrics["auc_pr_valid"] is True
        assert metrics["auc_pr_expected_class_count"] == 3
        assert metrics["auc_pr_valid_class_count"] == 3
        assert metrics["auc_pr_coverage"] == 1.0
        assert metrics["auc_pr_unavailable_reason"] is None
        assert isinstance(observed_edr, float)
        assert isinstance(expected_edr, float)
        assert np.isclose(observed_edr, expected_edr, rtol=1e-5)
        assert metrics["edr_event_count"] == expected["edr_event_count"] == 2
        assert metrics["edr_detected_event_count"] == expected[
            "edr_detected_event_count"
        ]
        observed_instance_ids = results["fold_results"][0]["instance_ids"]
        assert isinstance(observed_instance_ids, np.ndarray)
        assert observed_instance_ids.tolist() == [
            "inst_d",
            "inst_e",
            "inst_f",
        ]

    def test_active_heldout_scores_match_nonperfect_sklearn_oracle(self) -> None:
        dataset = _HeldoutScoreAwareDataset()
        train_index_items = [0, 1, 2, 3]
        test_index_items = [4, 5, 6, 7]
        train_pool = np.asarray(train_index_items, dtype=np.int64)
        test_indices = np.asarray(test_index_items, dtype=np.int64)
        results = _score_aware_runner(dataset).run_nested(
            train_pool=train_pool,
            test_indices=test_indices,
            use_mlflow=False,
        )

        metrics = results["test_metrics"]
        mean, std = NormalizedSubset.compute_stats(dataset, train_index_items)
        heldout_features = torch.stack(
            [dataset[index][0] for index in test_index_items]
        )
        heldout_features = (heldout_features - mean) / std
        scores: NDArray[np.float64] = np.asarray(
            _ScoreAwareModel().forward(heldout_features).detach().numpy(),
            dtype=np.float64,
        )
        target_items = tuple(int(dataset[index][1]) for index in test_index_items)
        column_by_label = {label: label for label in (0, 1, 2)}
        eligible_labels = (1, 2)
        expected_per_class = tuple(
            sklearn_metrics_module.average_precision_score(
                np.asarray(
                    tuple(target == label for target in target_items),
                    dtype=np.bool_,
                ),
                scores[:, column_by_label[label]],
            )
            for label in eligible_labels
        )
        expected = float(sum(expected_per_class) / len(expected_per_class))

        assert expected != 1.0
        assert metrics["auc_pr"] == expected
        assert metrics["auc_pr_valid"] is True
        assert metrics["auc_pr_expected_class_count"] == 3
        assert metrics["auc_pr_valid_class_count"] == 2
        assert metrics["auc_pr_coverage"] == 2 / 3

    @pytest.mark.parametrize("score_kind", ("boolean", "integer"))
    def test_active_fold_rejects_nonfloating_raw_scores(
        self,
        score_kind: str,
    ) -> None:
        with pytest.raises(AucPrInputError, match="finite real scores required"):
            _ = _malformed_score_runner(
                score_kind,
                _FoldMalformedScoreModel,
            ).run(use_mlflow=False)

    @pytest.mark.parametrize("score_kind", ("boolean", "integer"))
    def test_active_heldout_rejects_nonfloating_raw_scores(
        self,
        score_kind: str,
    ) -> None:
        _HeldoutMalformedScoreModel.instance_count = 0
        with pytest.raises(AucPrInputError, match="finite real scores required"):
            _ = _malformed_score_runner(
                score_kind,
                _HeldoutMalformedScoreModel,
            ).run_nested(
                train_pool=np.asarray([0, 1, 2, 3], dtype=np.int64),
                test_indices=np.asarray([4, 5], dtype=np.int64),
                use_mlflow=False,
            )


# ═══════════════════════════════════════════════════════════════════
# Optuna Tests
# ═══════════════════════════════════════════════════════════════════


class TestOptunaIntegration:
    """Tests for Optuna HPO integration."""

    def test_create_study(self, tmp_path) -> None:
        cfg = OmegaConf.create(
            {
                "optuna": {
                    "storage": f"sqlite:///{tmp_path}/test.db",
                    "pruner": "median",
                },
            }
        )
        study = create_study(cfg, "test_study")
        assert study.study_name == "test_study"

    def test_convergence_callback_stops(self, tmp_path) -> None:
        import optuna

        # Use optimize() so study.stop() works inside the callback context
        cb = convergence_callback(patience=3, threshold=0.001)
        counter = {"n": 0}

        def objective(trial):
            counter["n"] += 1
            return 1.0  # constant — no improvement

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=20, callbacks=[cb])

        # Should stop well before 20 trials due to convergence
        assert counter["n"] < 20

    def test_run_hpo(self, tmp_path) -> None:
        ds = _make_tiny_dataset("classification", n=40, n_classes=3)
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = OmegaConf.create(
            {
                "training": {
                    "batch_size": 8,
                    "max_epochs": 2,
                    "early_stopping_patience": 5,
                    "gradient_clip_val": 1.0,
                },
                "optuna": {
                    "storage": f"sqlite:///{tmp_path}/optuna.db",
                    "pruner": "median",
                    "n_trials_min": 2,
                    "convergence_patience": 20,
                    "convergence_threshold": 0.005,
                },
            }
        )
        result = run_hpo(
            model_class=DummyModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={"task": "classification", "n_vars": 10, "n_classes": 3},
            search_space={
                "lr": {"type": "float", "low": 0.001, "high": 0.1, "log": True}
            },
            n_trials=2,
            study_name="test_hpo",
        )
        assert result["n_trials"] == result["n_trials_total"] == 2
        assert result["n_trials_complete"] == 2
        assert result["n_trials_started_this_run"] == 2
        assert "best_value" in result
        assert "best_params" in result
        assert len(result["trials"]) == 2
        assert all("cv_aggregate" in trial for trial in result["trials"])
        assert all(
            any(key.endswith("_std") for key in trial["cv_aggregate"])
            for trial in result["trials"]
        )

    def test_aggregate_cv_fold_metrics_keeps_only_declared_trial_scores(
        self,
    ) -> None:
        folds = [
            {"metrics": {"mae": 1.0}},
            {"metrics": {"mae": 3.0, "late_metric": 2.0}},
        ]

        aggregate = aggregate_cv_fold_metrics(folds)

        dispersion = aggregate["cv_dispersion_definition"]
        assert isinstance(dispersion, dict)
        assert dispersion["ddof"] == 0
        assert aggregate["mae_mean"] == pytest.approx(2.0)
        assert aggregate["mae_std"] == pytest.approx(1.0)
        assert not any(key.startswith("late_metric_") for key in aggregate)

    def test_optuna_objective_reports_fold_intermediates(self) -> None:
        class FakeTrial:
            def __init__(self) -> None:
                self.reports: list[tuple[float, int]] = []
                self.user_attrs: dict[str, TrialAttributeValue] = {}

            def report(self, value: float, step: int) -> None:
                self.reports.append((value, step))

            def should_prune(self) -> bool:
                return False

            def set_user_attr(
                self,
                key: str,
                value: TrialAttributeValue,
            ) -> None:
                self.user_attrs[key] = value

        objective = OptunaObjective(
            model_class=DummyModel,
            dataset=_make_tiny_dataset("classification", n=10, n_classes=3),
            cv_strategy=TemporalSplitCV(train_ratio=0.7),
            base_cfg=OmegaConf.create({}),
            model_kwargs={"task": "classification", "n_vars": 10, "n_classes": 3},
            primary_metric="f1_macro",
        )
        trial = FakeTrial()
        callback = objective._make_fold_callback(trial, planned_fold_count=2)
        callback(
            1,
            [
                {"metrics": {"f1_macro": 0.25}, "history": {}},
                {
                    "metrics": {"f1_macro": 0.75, "late_metric": 2.0},
                    "history": {},
                },
            ],
        )

        assert trial.reports == [(0.5, 1)]
        aggregate = trial.user_attrs["cv_aggregate"]
        assert isinstance(aggregate, dict)
        assert aggregate["f1_macro_std"] == pytest.approx(0.25)
        assert not any(key.startswith("late_metric_") for key in aggregate)
        assert "cv_dispersion_definition" in aggregate

    def test_optuna_objective_does_not_report_substituted_intermediate(self) -> None:
        import optuna

        # Given: F1 is declared, but the fold exposes only finite validation loss.
        class SpyTrial:
            def __init__(self) -> None:
                self.reports: list[tuple[float, int]] = []
                self.should_prune_calls: int = 0
                self.user_attrs: dict[str, TrialAttributeValue] = {}

            def report(self, value: float, step: int) -> None:
                self.reports.append((value, step))

            def should_prune(self) -> bool:
                self.should_prune_calls += 1
                return False

            def set_user_attr(self, key: str, value: TrialAttributeValue) -> None:
                self.user_attrs[key] = value

        objective = _InspectableOptunaObjective(
            model_class=DummyModel,
            dataset=_make_tiny_dataset("classification", n=10, n_classes=3),
            cv_strategy=TemporalSplitCV(train_ratio=0.7),
            base_cfg=OmegaConf.create({}),
            model_kwargs={"task": "classification", "n_vars": 10, "n_classes": 3},
            primary_metric="f1_macro",
        )
        trial = SpyTrial()
        callback = objective.fold_callback(trial, planned_fold_count=2)

        # When: the unavailable declared intermediate is evaluated.
        with pytest.raises(optuna.TrialPruned) as raised:
            callback(
                0,
                [
                    {
                        "metrics": {"mae": 4.0},
                        "history": {"final_val_loss": 0.125},
                    }
                ],
            )

        # Then: no substituted value reaches either pruning API.
        assert "f1_macro" in str(raised.value)
        assert "1/2" in str(raised.value)
        assert "available aggregate keys" in str(raised.value)
        assert trial.reports == []
        assert trial.should_prune_calls == 0

    def test_optuna_objective_reports_valid_intermediate_before_pruning(self) -> None:
        import optuna

        # Given: the declared F1 intermediate is finite and fully valid so far.
        class PruningTrial:
            def __init__(self) -> None:
                self.reports: list[tuple[float, int]] = []
                self.should_prune_calls: int = 0
                self.user_attrs: dict[str, TrialAttributeValue] = {}

            def report(self, value: float, step: int) -> None:
                self.reports.append((value, step))

            def should_prune(self) -> bool:
                self.should_prune_calls += 1
                return True

            def set_user_attr(self, key: str, value: TrialAttributeValue) -> None:
                self.user_attrs[key] = value

        objective = _InspectableOptunaObjective(
            model_class=DummyModel,
            dataset=_make_tiny_dataset("classification", n=10, n_classes=3),
            cv_strategy=TemporalSplitCV(train_ratio=0.7),
            base_cfg=OmegaConf.create({}),
            model_kwargs={"task": "classification", "n_vars": 10, "n_classes": 3},
            primary_metric="f1_macro",
        )
        trial = PruningTrial()
        callback = objective.fold_callback(trial, planned_fold_count=3)

        # When: Optuna's pruner rejects the valid reported value.
        with pytest.raises(optuna.TrialPruned, match="f1_macro=0.750000"):
            callback(
                0,
                [
                    {
                        "metrics": {"f1_macro": 0.75},
                        "history": {"final_val_loss": 0.01},
                    }
                ],
            )

        # Then: reporting happens exactly once before should_prune.
        assert trial.reports == [(0.75, 0)]
        assert trial.should_prune_calls == 1
        assert trial.user_attrs["aggregate_stage"] == "pruned"

    def test_unknown_optuna_objective_metric_is_configuration_error(self) -> None:
        # Given/When/Then: an undeclared score name fails at configuration time.
        with pytest.raises(ValueError, match="Unknown primary metric"):
            _ = OptunaObjective(
                model_class=DummyModel,
                dataset=_make_tiny_dataset("classification", n=10, n_classes=3),
                cv_strategy=TemporalSplitCV(train_ratio=0.7),
                base_cfg=OmegaConf.create({}),
                model_kwargs={
                    "task": "classification",
                    "n_vars": 10,
                    "n_classes": 3,
                },
                primary_metric="future_score",
            )


# ═══════════════════════════════════════════════════════════════════
# LR Scheduler Tests
# ═══════════════════════════════════════════════════════════════════


class TestLRSchedulers:
    """Verify Trainer._build_scheduler creates all 3 scheduler types."""

    @pytest.fixture
    def trainer(self):
        return Trainer(device="cpu")

    @pytest.fixture
    def optimizer(self):
        model = DummyModel(task="classification", n_vars=10, n_classes=3)
        return torch.optim.Adam(model.parameters(), lr=0.01)

    def test_onecycle_scheduler(self, trainer, optimizer):
        sched = trainer._build_scheduler(
            optimizer, "onecycle", max_epochs=10, steps_per_epoch=5, cfg_t=None
        )
        assert isinstance(sched, torch.optim.lr_scheduler.OneCycleLR)

    def test_cosine_scheduler(self, trainer, optimizer):
        sched = trainer._build_scheduler(
            optimizer, "cosine", max_epochs=10, steps_per_epoch=5, cfg_t=None
        )
        assert isinstance(sched, torch.optim.lr_scheduler.CosineAnnealingLR)

    def test_reduce_on_plateau_scheduler(self, trainer, optimizer):
        sched = trainer._build_scheduler(
            optimizer, "reduce_on_plateau", max_epochs=10, steps_per_epoch=5, cfg_t=None
        )
        assert isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau)

    def test_none_scheduler(self, trainer, optimizer):
        sched = trainer._build_scheduler(
            optimizer, None, max_epochs=10, steps_per_epoch=5, cfg_t=None
        )
        assert sched is None

    def test_unknown_scheduler_returns_none(self, trainer, optimizer):
        sched = trainer._build_scheduler(
            optimizer, "nonexistent", max_epochs=10, steps_per_epoch=5, cfg_t=None
        )
        assert sched is None


class TestTrainerCheckpointMetrics:
    def test_mase_checkpoint_metric_uses_configured_seasonal_period(self) -> None:
        model = DummyModel(task="forecasting", n_vars=1, horizon=1)
        cfg = OmegaConf.create(
            {"data": {"forecasting": {"mase_seasonal_period": 2}}}
        )
        trainer = Trainer(cfg=cfg, device="cpu")

        metrics = trainer._compute_validation_metrics(
            model,
            "mase",
            [torch.tensor([12.0, 14.0])],
            [torch.tensor([10.0, 10.0])],
        )

        assert metrics["mase_seasonal_period"] == 2

    def test_mase_checkpoint_metric_rejects_invalid_seasonal_period(self) -> None:
        cfg = OmegaConf.create(
            {"data": {"forecasting": {"mase_seasonal_period": 0}}}
        )

        with pytest.raises(
            ValueError,
            match="data.forecasting.mase_seasonal_period must be >= 1",
        ):
            Trainer(cfg=cfg, device="cpu")


# ═══════════════════════════════════════════════════════════════════
# NaN Loss Handling Test
# ═══════════════════════════════════════════════════════════════════


class TestNaNLossHandling:
    """Verify Trainer skips batches with NaN/Inf loss without crashing."""

    def test_nan_loss_batch_is_skipped(self):
        class NaNModel(DummyModel):
            """DummyModel that returns NaN loss on the first batch."""
            def __init__(self):
                super().__init__(task="classification", n_vars=10, n_classes=3)
                self._call_count = 0

            def training_step(self, batch):
                self._call_count += 1
                if self._call_count == 1:
                    return torch.tensor(float("nan"), requires_grad=True)
                return super().training_step(batch)

        model = NaNModel()
        ds = torch.utils.data.TensorDataset(
            torch.randn(20, 50, 10),
            torch.randint(0, 3, (20,)),
        )
        # Wrap to add metadata tuple element
        class WrappedDS(torch.utils.data.Dataset):
            def __init__(self, tds):
                self.tds = tds
            def __len__(self):
                return len(self.tds)
            def __getitem__(self, idx):
                x, y = self.tds[idx]
                return x, y, {}

        wrapped = WrappedDS(ds)
        train_loader = DataLoader(wrapped, batch_size=4)
        val_loader = DataLoader(wrapped, batch_size=4)

        cfg = OmegaConf.create({"training": {
            "max_epochs": 2, "batch_size": 4,
            "early_stopping_patience": 10, "gradient_clip_val": 1.0,
        }})

        trainer = Trainer(cfg=cfg, device="cpu")
        history = trainer.fit(model, train_loader, val_loader)

        # Training should complete without crashing
        assert history["epochs_run"] == 2
        # At least some batches should have produced finite losses
        assert len(history["train_loss"]) == 2
        assert all(np.isfinite(loss_value) for loss_value in history["train_loss"])
