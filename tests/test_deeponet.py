"""Tests for DeepONetModel — all 3 task types."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from offshore_dl.models.deeponet import (  # noqa: E402
    CNNBranch,
    DeepONetModel,
    SensorAttentionBranch,
    SensorConv1dBranch,
)
from offshore_dl.models.base import model_summary  # noqa: E402


# ═══════════════════════════════════════════════════════════════════
# Classification (3W)
# ═══════════════════════════════════════════════════════════════════

class TestDeepONetClassification:
    """DeepONet for 3W 10-class classification."""

    @pytest.fixture
    def model(self):
        return DeepONetModel(
            task="classification", n_vars=27, n_classes=10,
            branch_hidden=[32, 32], rank=16, window_size=720,
        )

    @pytest.fixture
    def batch(self):
        x = torch.randn(4, 720, 27)
        y = torch.randint(0, 10, (4,))
        return x, y, [{}] * 4

    def test_forward_shape(self, model, batch) -> None:
        x, _, _ = batch
        out = model(x)
        assert out.shape == (4, 10)

    def test_training_step_returns_scalar_loss(self, model, batch) -> None:
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_validation_step_returns_dict(self, model, batch) -> None:
        result = model.validation_step(batch)
        assert "loss" in result
        assert "predictions" in result
        assert result["predictions"].shape == (4,)

    def test_predict_returns_class_indices(self, model, batch) -> None:
        preds = model.predict(batch)
        assert preds.shape == (4,)
        assert preds.dtype == torch.int64


# ═══════════════════════════════════════════════════════════════════
# Forecasting (Ganymede)
# ═══════════════════════════════════════════════════════════════════

class TestDeepONetForecasting:
    """DeepONet for Ganymede gas production forecasting."""

    @pytest.fixture
    def model(self):
        return DeepONetModel(
            task="forecasting", n_vars=63, horizon=30,
            branch_hidden=[32, 32], trunk_hidden=[32, 32],
            rank=16, window_size=90,
        )

    @pytest.fixture
    def batch(self):
        x = torch.randn(4, 90, 63)
        y = torch.randn(4, 30)
        return x, y, [{}] * 4

    def test_forward_shape(self, model, batch) -> None:
        x, _, _ = batch
        out = model(x)
        assert out.shape == (4, 30)

    def test_training_step_returns_scalar_loss(self, model, batch) -> None:
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_predict_returns_horizon(self, model, batch) -> None:
        preds = model.predict(batch)
        assert preds.shape == (4, 30)


# ═══════════════════════════════════════════════════════════════════
# Anomaly Detection (CDF)
# ═══════════════════════════════════════════════════════════════════

class TestDeepONetAnomaly:
    """DeepONet for CDF unsupervised anomaly detection."""

    @pytest.fixture
    def model(self):
        return DeepONetModel(
            task="anomaly", n_vars=11, window_size=48,
            branch_hidden=[32, 32], trunk_hidden=[32, 32], rank=16,
        )

    @pytest.fixture
    def batch(self):
        x = torch.randn(4, 48, 11)
        return x, x.clone(), [{}] * 4

    def test_forward_shape(self, model, batch) -> None:
        x, _, _ = batch
        out = model(x)
        assert out.shape == (4, 48, 11)

    def test_training_step_returns_scalar_loss(self, model, batch) -> None:
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_predict_returns_reconstruction(self, model, batch) -> None:
        preds = model.predict(batch)
        assert preds.shape == (4, 48, 11)


# ═══════════════════════════════════════════════════════════════════
# Model Summary + Convergence
# ═══════════════════════════════════════════════════════════════════

class TestDeepONetMisc:
    """Model summary and convergence sanity checks."""

    def test_param_count_reasonable(self) -> None:
        model = DeepONetModel(
            task="forecasting", n_vars=63, horizon=30,
            branch_hidden=[128, 128], trunk_hidden=[128, 128],
            rank=64, window_size=90,
        )
        summary = model_summary(model)
        # MLP-based — should have substantial params from branch input
        assert summary["param_count"] > 100_000

    def test_configure_optimizers(self) -> None:
        model = DeepONetModel(task="classification", n_vars=27, n_classes=10, lr=0.003, window_size=720)
        optimizer = model.configure_optimizers()
        assert isinstance(optimizer, torch.optim.AdamW)
        assert optimizer.param_groups[0]["lr"] == 0.003

    def test_convergence_sanity(self) -> None:
        """Loss should decrease over a few gradient steps."""
        model = DeepONetModel(
            task="forecasting", n_vars=10, horizon=5,
            branch_hidden=[16], trunk_hidden=[16], rank=8, window_size=20,
        )
        optimizer = model.configure_optimizers()

        x = torch.randn(8, 20, 10)
        y = torch.randn(8, 5)
        metadata: dict[str, torch.Tensor] = {}
        batch = (x, y, metadata)

        losses = []
        for _ in range(10):
            optimizer.zero_grad()
            loss = model.training_step(batch)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should decrease (at least final < initial)
        assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} → {losses[-1]:.4f}"


# ═══════════════════════════════════════════════════════════════════
# Integration: DeepONet through ExperimentRunner
# ═══════════════════════════════════════════════════════════════════

from omegaconf import OmegaConf
from torch.utils.data import Dataset

from offshore_dl.evaluation.cv import TemporalSplitCV
from offshore_dl.training.experiment import ExperimentRunner


class _TinyDataset(Dataset):
    def __init__(self, task="classification", n=40, n_vars=10, window=20, n_classes=3, horizon=5):
        self.X = torch.randn(n, window, n_vars)
        if task == "classification":
            self.y = torch.randint(0, n_classes, (n,))
        elif task == "forecasting":
            self.y = torch.randn(n, horizon)
        elif task == "anomaly":
            self.y = self.X.clone()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i], {}


class TestDeepONetIntegration:
    """Integration tests: DeepONet through the full pipeline."""

    def test_forecasting_pipeline(self) -> None:
        ds = _TinyDataset("forecasting", n=40, n_vars=10, horizon=5, window=20)
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = OmegaConf.create({
            "training": {"batch_size": 8, "max_epochs": 2, "early_stopping_patience": 5, "gradient_clip_val": 1.0},
        })
        runner = ExperimentRunner(
            model_class=DeepONetModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={
                "task": "forecasting", "n_vars": 10, "horizon": 5, "window_size": 20,
                "branch_hidden": [16], "trunk_hidden": [16], "rank": 8,
            },
        )
        results = runner.run(use_mlflow=False)
        assert "mae" in results["fold_results"][0]["metrics"]

    def test_anomaly_pipeline(self) -> None:
        ds = _TinyDataset("anomaly", n=40, n_vars=10, window=20)
        cv = TemporalSplitCV(train_ratio=0.7)
        cfg = OmegaConf.create({
            "training": {"batch_size": 8, "max_epochs": 2, "early_stopping_patience": 5, "gradient_clip_val": 1.0},
        })
        runner = ExperimentRunner(
            model_class=DeepONetModel,
            dataset=ds,
            cv_strategy=cv,
            cfg=cfg,
            model_kwargs={
                "task": "anomaly", "n_vars": 10, "window_size": 20,
                "branch_hidden": [16], "trunk_hidden": [16], "rank": 8,
            },
        )
        results = runner.run(use_mlflow=False)
        assert "error_mean" in results["fold_results"][0]["metrics"]


# ═══════════════════════════════════════════════════════════════════
# Conv1d Branch — Classification (3W, window_size=14)
# ═══════════════════════════════════════════════════════════════════

class TestDeepONetConv1dClassification:
    """DeepONet with SensorConv1dBranch for 3W 10-class classification."""

    @pytest.fixture
    def model(self):
        return DeepONetModel(
            task="classification", n_vars=27, n_classes=10,
            rank=16, window_size=14, branch_type="conv1d",
        )

    @pytest.fixture
    def batch(self):
        x = torch.randn(4, 14, 27)
        y = torch.randint(0, 10, (4,))
        return x, y, [{}] * 4

    def test_branch_is_conv1d(self, model) -> None:
        assert isinstance(model.branch, SensorConv1dBranch)

    def test_forward_shape(self, model, batch) -> None:
        x, _, _ = batch
        out = model(x)
        assert out.shape == (4, 10)

    def test_training_step_returns_scalar_loss(self, model, batch) -> None:
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_validation_step_returns_dict(self, model, batch) -> None:
        result = model.validation_step(batch)
        assert "loss" in result
        assert "predictions" in result
        assert result["predictions"].shape == (4,)

    def test_predict_returns_class_indices(self, model, batch) -> None:
        preds = model.predict(batch)
        assert preds.shape == (4,)
        assert preds.dtype == torch.int64


# ═══════════════════════════════════════════════════════════════════
# Attention Branch — Classification (3W, window_size=14)
# ═══════════════════════════════════════════════════════════════════

class TestDeepONetAttentionClassification:
    """DeepONet with SensorAttentionBranch for 3W 10-class classification."""

    @pytest.fixture
    def model(self):
        return DeepONetModel(
            task="classification", n_vars=27, n_classes=10,
            rank=16, window_size=14, branch_type="attention",
        )

    @pytest.fixture
    def batch(self):
        x = torch.randn(4, 14, 27)
        y = torch.randint(0, 10, (4,))
        return x, y, [{}] * 4

    def test_branch_is_attention(self, model) -> None:
        assert isinstance(model.branch, SensorAttentionBranch)

    def test_forward_shape(self, model, batch) -> None:
        x, _, _ = batch
        out = model(x)
        assert out.shape == (4, 10)

    def test_training_step_returns_scalar_loss(self, model, batch) -> None:
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_validation_step_returns_dict(self, model, batch) -> None:
        result = model.validation_step(batch)
        assert "loss" in result
        assert "predictions" in result
        assert result["predictions"].shape == (4,)

    def test_predict_returns_class_indices(self, model, batch) -> None:
        preds = model.predict(batch)
        assert preds.shape == (4,)
        assert preds.dtype == torch.int64


# ═══════════════════════════════════════════════════════════════════
# Branch Edge Cases
# ═══════════════════════════════════════════════════════════════════

class TestDeepONetBranchEdgeCases:
    """Edge cases: invalid branch_type, default, large-window fallback, backward compat."""

    def test_invalid_branch_type(self) -> None:
        with pytest.raises(ValueError, match="Unknown branch_type"):
            DeepONetModel(
                task="classification", n_vars=27, n_classes=10,
                window_size=14, branch_type="bogus",
            )

    def test_default_branch_type_is_mlp(self) -> None:
        model = DeepONetModel(
            task="classification", n_vars=27, n_classes=10, window_size=14,
        )
        assert model.branch_type == "mlp"

    def test_branch_type_ignored_for_large_window(self) -> None:
        """For window_size > 30, CNNBranch is always used regardless of branch_type."""
        model = DeepONetModel(
            task="forecasting", n_vars=63, horizon=30,
            branch_type="conv1d", window_size=90,
        )
        assert isinstance(model.branch, CNNBranch)

    def test_branch_type_attention_ignored_for_large_window(self) -> None:
        """Attention branch_type also falls back to CNNBranch for large windows."""
        model = DeepONetModel(
            task="forecasting", n_vars=63, horizon=30,
            branch_type="attention", window_size=90,
        )
        assert isinstance(model.branch, CNNBranch)

    def test_mlp_branch_backward_compat(self) -> None:
        """Model with window_size=14, no explicit branch_type → flat MLP as before."""
        model = DeepONetModel(
            task="classification", n_vars=27, n_classes=10, window_size=14,
        )
        assert model.branch_type == "mlp"
        # MLP branch should be an nn.Sequential starting with Flatten
        assert isinstance(model.branch, torch.nn.Sequential)
        assert isinstance(model.branch[0], torch.nn.Flatten)

    def test_conv1d_branch_all_tasks(self) -> None:
        """Conv1d branch works for all 3 tasks with short windows."""
        for task, kwargs in [
            ("classification", {"n_classes": 5}),
            ("forecasting", {"horizon": 5}),
            ("anomaly", {}),
        ]:
            model = DeepONetModel(
                task=task, n_vars=10, window_size=14, rank=8,
                branch_type="conv1d", **kwargs,
            )
            x = torch.randn(2, 14, 10)
            out = model(x)
            assert out.shape[0] == 2

    def test_attention_branch_all_tasks(self) -> None:
        """Attention branch works for all 3 tasks with short windows."""
        for task, kwargs in [
            ("classification", {"n_classes": 5}),
            ("forecasting", {"horizon": 5}),
            ("anomaly", {}),
        ]:
            model = DeepONetModel(
                task=task, n_vars=10, window_size=14, rank=8,
                branch_type="attention", **kwargs,
            )
            x = torch.randn(2, 14, 10)
            out = model(x)
            assert out.shape[0] == 2


# ═══════════════════════════════════════════════════════════════════
# Convergence — Conv1d Branch
# ═══════════════════════════════════════════════════════════════════

class TestDeepONetConv1dConvergence:
    """Loss should decrease over 10 gradient steps with conv1d branch."""

    def test_convergence_conv1d(self) -> None:
        model = DeepONetModel(
            task="classification", n_vars=10, n_classes=5,
            rank=8, window_size=14, branch_type="conv1d",
        )
        optimizer = model.configure_optimizers()

        x = torch.randn(8, 14, 10)
        y = torch.randint(0, 5, (8,))
        metadata: dict[str, torch.Tensor] = {}
        batch = (x, y, metadata)

        losses = []
        for _ in range(10):
            optimizer.zero_grad()
            loss = model.training_step(batch)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0], (
            f"Conv1d loss did not decrease: {losses[0]:.4f} → {losses[-1]:.4f}"
        )


# ═══════════════════════════════════════════════════════════════════
# Convergence — Attention Branch
# ═══════════════════════════════════════════════════════════════════

class TestDeepONetAttentionConvergence:
    """Loss should decrease over 10 gradient steps with attention branch."""

    def test_convergence_attention(self) -> None:
        model = DeepONetModel(
            task="classification", n_vars=10, n_classes=5,
            rank=8, window_size=14, branch_type="attention",
        )
        optimizer = model.configure_optimizers()

        x = torch.randn(8, 14, 10)
        y = torch.randint(0, 5, (8,))
        metadata: dict[str, torch.Tensor] = {}
        batch = (x, y, metadata)

        losses = []
        for _ in range(10):
            optimizer.zero_grad()
            loss = model.training_step(batch)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0], (
            f"Attention loss did not decrease: {losses[0]:.4f} → {losses[-1]:.4f}"
        )


# ═══════════════════════════════════════════════════════════════════
# FocalLoss Unit Tests
# ═══════════════════════════════════════════════════════════════════

from offshore_dl.models.base import FocalLoss


class TestFocalLoss:
    """Unit tests for the FocalLoss module."""

    def test_forward_shape(self) -> None:
        """FocalLoss returns a scalar loss from random logits/targets."""
        fl = FocalLoss(gamma=2.0)
        logits = torch.randn(8, 10)
        targets = torch.randint(0, 10, (8,))
        loss = fl(logits, targets)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_gradient_flow(self) -> None:
        """loss.backward() produces non-zero gradients through FocalLoss."""
        fl = FocalLoss(gamma=2.0)
        logits = torch.randn(8, 10, requires_grad=True)
        targets = torch.randint(0, 10, (8,))
        loss = fl(logits, targets)
        loss.backward()
        assert logits.grad is not None
        assert logits.grad.abs().sum() > 0

    def test_gamma_zero_equals_ce(self) -> None:
        """FocalLoss(gamma=0) matches nn.CrossEntropyLoss within atol=1e-5."""
        torch.manual_seed(42)
        logits = torch.randn(16, 5)
        targets = torch.randint(0, 5, (16,))

        focal_loss = FocalLoss(gamma=0.0)(logits, targets)
        ce_loss = nn.CrossEntropyLoss()(logits, targets)

        torch.testing.assert_close(focal_loss, ce_loss, atol=1e-5, rtol=0)

    def test_with_class_weights(self) -> None:
        """FocalLoss with per-class weights produces a valid scalar loss."""
        weights = torch.tensor([1.0, 2.0, 0.5, 1.5, 3.0])
        fl = FocalLoss(gamma=2.0, weight=weights)
        logits = torch.randn(8, 5)
        targets = torch.randint(0, 5, (8,))
        loss = fl(logits, targets)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_high_gamma_reduces_easy_loss(self) -> None:
        """Confident predictions get lower loss with high gamma (focal down-weighting)."""
        # Create a confident prediction: class 0 logit much higher than others
        logits = torch.tensor([[ 5.0, -2.0, -2.0, -2.0, -2.0]])
        targets = torch.tensor([0])

        loss_gamma0 = FocalLoss(gamma=0.0)(logits, targets)
        loss_gamma5 = FocalLoss(gamma=5.0)(logits, targets)

        assert loss_gamma5.item() < loss_gamma0.item(), (
            f"High gamma should reduce easy-example loss: γ=0 → {loss_gamma0.item():.6f}, γ=5 → {loss_gamma5.item():.6f}"
        )

    def test_sum_reduction(self) -> None:
        """FocalLoss with reduction='sum' returns sum instead of mean."""
        fl_mean = FocalLoss(gamma=2.0, reduction="mean")
        fl_sum = FocalLoss(gamma=2.0, reduction="sum")
        logits = torch.randn(8, 5)
        targets = torch.randint(0, 5, (8,))
        # Sum should be larger than mean for batch_size > 1
        assert fl_sum(logits, targets).item() > fl_mean(logits, targets).item()


# ═══════════════════════════════════════════════════════════════════
# DeepONet + Focal Loss Integration Tests
# ═══════════════════════════════════════════════════════════════════


class TestDeepONetFocalLossClassification:
    """Integration tests: DeepONet classification with focal loss."""

    @pytest.fixture
    def model(self):
        return DeepONetModel(
            task="classification", n_vars=27, n_classes=10,
            rank=16, window_size=14, loss_type="focal", focal_gamma=2.0,
        )

    @pytest.fixture
    def batch(self):
        x = torch.randn(4, 14, 27)
        y = torch.randint(0, 10, (4,))
        return x, y, [{}] * 4

    def test_forward_shape_focal(self, model, batch) -> None:
        """Output shape is (batch, n_classes) with focal loss."""
        x, _, _ = batch
        out = model(x)
        assert out.shape == (4, 10)

    def test_training_step_focal(self, model, batch) -> None:
        """training_step returns a scalar differentiable loss with focal loss."""
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_class_weights_with_focal(self, model, batch) -> None:
        """set_class_weights + focal loss training_step produces valid loss."""
        weights = torch.ones(10)
        weights[2] = 3.0
        model.set_class_weights(weights)
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad
        assert loss.item() > 0

    def test_default_is_ce(self) -> None:
        """DeepONet without loss_type kwarg uses CrossEntropyLoss."""
        model = DeepONetModel(
            task="classification", n_vars=27, n_classes=10, window_size=14,
        )
        assert isinstance(model._loss_fn, nn.CrossEntropyLoss)

    def test_invalid_loss_type_raises(self) -> None:
        """loss_type='unknown' raises ValueError during construction."""
        with pytest.raises(ValueError, match="Unknown loss_type"):
            DeepONetModel(
                task="classification", n_vars=27, n_classes=10,
                window_size=14, loss_type="unknown",
            )

    def test_focal_with_conv1d_branch(self) -> None:
        """Focal loss works with conv1d branch type."""
        model = DeepONetModel(
            task="classification", n_vars=27, n_classes=10,
            rank=16, window_size=14, branch_type="conv1d",
            loss_type="focal", focal_gamma=2.0,
        )
        x = torch.randn(4, 14, 27)
        y = torch.randint(0, 10, (4,))
        metadata: dict[str, torch.Tensor] = {}
        loss = model.training_step((x, y, metadata))
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_focal_with_attention_branch(self) -> None:
        """Focal loss works with attention branch type."""
        model = DeepONetModel(
            task="classification", n_vars=27, n_classes=10,
            rank=16, window_size=14, branch_type="attention",
            loss_type="focal", focal_gamma=2.0,
        )
        x = torch.randn(4, 14, 27)
        y = torch.randint(0, 10, (4,))
        metadata: dict[str, torch.Tensor] = {}
        loss = model.training_step((x, y, metadata))
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_focal_criterion_is_focal_loss(self, model) -> None:
        """Internal loss function is FocalLoss when loss_type='focal'."""
        assert isinstance(model._loss_fn, FocalLoss)
        assert model._loss_fn.gamma == 2.0
