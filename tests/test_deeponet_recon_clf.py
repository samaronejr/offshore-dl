"""Tests for per-class reconstruction DeepONet classifier."""

from __future__ import annotations

import json
from typing import final

import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from typing_extensions import override
from offshore_dl.models.deeponet_recon_clf import (
    FourierPositionalEncoding,
    LSTMBranch,
    LoRALinear,
    DeepONetReconClassifier,
)


@final
class _IdentityReconDataset(Dataset[tuple[torch.Tensor, int, dict[str, str]]]):
    _labels: tuple[int, ...]
    _instance_ids: tuple[str, ...]

    def __init__(self) -> None:
        self._labels = (0, 1, 0, 1, 1)
        self._instance_ids = ("train-normal", "train-event", "normal", "event-a", "event-a")

    def __len__(self) -> int:
        return len(self._labels)

    @override
    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict[str, str]]:
        return (
            torch.full((2, 1), float(index) / 10.0),
            self._labels[index],
            {"instance_id": self._instance_ids[index]},
        )


@final
class _PartialReconDataset(Dataset[tuple[torch.Tensor, int, dict[str, str]]]):
    _labels = (0, 0, 1, 0, 1)

    def __len__(self) -> int:
        return len(self._labels)

    @override
    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict[str, str]]:
        return (
            torch.full((2, 1), float(index) / 10.0),
            self._labels[index],
            {"instance_id": f"sample-{index}"},
        )


@final
class _BalancedReconDataset(Dataset[tuple[torch.Tensor, int, dict[str, str]]]):
    _labels = (0, 0, 1, 1, 0, 1)

    def __len__(self) -> int:
        return len(self._labels)

    @override
    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict[str, str]]:
        return (
            torch.full((2, 1), float(index) / 10.0),
            self._labels[index],
            {"instance_id": f"balanced-{index}"},
        )


@final
class _FiniteThenNonfiniteLoss(nn.Module):
    calls: int = 0

    @override
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        loss = ((prediction - target) ** 2).mean()
        return loss if self.calls == 1 else loss * torch.tensor(float("nan"))


class TestFourierPositionalEncoding:
    def test_output_shape(self):
        enc = FourierPositionalEncoding(n_frequencies=8)
        positions = torch.rand(100, 2)
        out = enc(positions)
        assert out.shape == (100, 2 + 4 * 8)

    def test_frequencies_learnable(self):
        enc = FourierPositionalEncoding(n_frequencies=8)
        assert enc.frequencies.requires_grad


class TestLSTMBranch:
    def test_output_shape(self):
        branch = LSTMBranch(n_vars=27, hidden_size=64, num_layers=2, rank=32)
        x = torch.randn(4, 100, 27)
        out = branch(x)
        assert out.shape == (4, 32)

    def test_gradient_flow(self):
        branch = LSTMBranch(n_vars=27, hidden_size=64, rank=32)
        x = torch.randn(2, 50, 27)
        out = branch(x)
        out.sum().backward()
        for p in branch.parameters():
            if p.requires_grad:
                assert p.grad is not None


class TestLoRALinear:
    def test_output_shape(self):
        base = nn.Linear(64, 128)
        lora = LoRALinear(base, lora_rank=4)
        x = torch.randn(8, 64)
        out = lora(x)
        assert out.shape == (8, 128)

    def test_base_frozen(self):
        base = nn.Linear(64, 128)
        lora = LoRALinear(base, lora_rank=4)
        assert not lora.base_layer.weight.requires_grad
        assert lora.lora_A.requires_grad
        assert lora.lora_B.requires_grad

    def test_lora_initial_output_matches_base(self):
        base = nn.Linear(64, 128)
        x = torch.randn(4, 64)
        base_out = base(x).detach()
        lora = LoRALinear(base, lora_rank=4)
        lora_out = lora(x).detach()
        # lora_B initialized to zeros, so output should match base
        torch.testing.assert_close(base_out, lora_out, atol=1e-6, rtol=1e-6)


class TestDeepONetReconClassifier:
    def test_build_base_model(self):
        clf = DeepONetReconClassifier(
            n_classes=3, n_vars=5, window_size=20,
            rank=16, branch_hidden=32, branch_layers=1,
            trunk_hidden=[32], n_frequencies=4,
        )
        branch, pos_enc, trunk, bias = clf._build_base_model()
        assert bias.shape == (20 * 5,)

    def test_forward_reconstructs(self):
        clf = DeepONetReconClassifier(
            n_classes=3, n_vars=5, window_size=20,
            rank=16, branch_hidden=32, branch_layers=1,
            trunk_hidden=[32], n_frequencies=4,
        )
        branch, pos_enc, trunk, bias = clf._build_base_model()
        x = torch.randn(2, 20, 5)
        recon = clf._forward(x, branch, pos_enc, trunk, bias)
        assert recon.shape == (2, 20, 5)

    def test_add_lora_increases_trainable_params(self):
        clf = DeepONetReconClassifier(
            n_classes=3, n_vars=5, window_size=20,
            rank=16, branch_hidden=32, branch_layers=1,
            trunk_hidden=[32], n_frequencies=4, lora_rank=4,
        )
        _, _, trunk, _ = clf._build_base_model()
        # Freeze base trunk
        for p in trunk.parameters():
            p.requires_grad = False
        lora_trunk = clf._add_lora(trunk)
        lora_trainable = sum(p.numel() for p in lora_trunk.parameters() if p.requires_grad)
        assert lora_trainable > 0

    def test_standalone_evaluation_preserves_event_instance_ids(self) -> None:
        classifier = DeepONetReconClassifier(
            n_classes=2,
            n_vars=1,
            window_size=2,
            rank=2,
            branch_hidden=2,
            branch_layers=1,
            trunk_hidden=[2],
            n_frequencies=1,
            pretrain_epochs=1,
            finetune_epochs=0,
            dropout=0.0,
        )

        result = classifier.run(
            _IdentityReconDataset(),
            (0, 1),
            (2, 3, 4),
            batch_size=2,
        )
        metrics = result["metrics"]

        assert metrics["edr_valid"] is True
        assert metrics["edr_event_count"] == 1
        assert metrics["edr_detected_event_count"] in {0, 1}
        assert result["prediction_scores"] is None
        assert metrics["auc_pr"] is None
        assert metrics["auc_pr_unavailable_reason"] == "prediction_scores_unavailable"
        _ = json.dumps(metrics, allow_nan=False)

    def test_standalone_scores_exclude_shared_fallback_class_columns(self) -> None:
        classifier = DeepONetReconClassifier(
            n_classes=2,
            n_vars=1,
            window_size=2,
            rank=2,
            branch_hidden=2,
            branch_layers=1,
            trunk_hidden=[2],
            n_frequencies=1,
            pretrain_epochs=1,
            finetune_epochs=1,
            dropout=0.0,
        )

        result = classifier.run(
            _PartialReconDataset(),
            (0, 1, 2),
            (3, 4),
            batch_size=2,
        )

        scores = result["prediction_scores"]
        assert scores is not None
        assert scores.column_labels == (0,)
        metrics = result["metrics"]
        assert metrics["auc_pr"] is None
        assert metrics["auc_pr_valid"] is False
        assert metrics["auc_pr_valid_class_count"] == 1
        assert metrics["auc_pr_unavailable_reason"] == "eligible_score_columns_missing"

    def test_standalone_run_publishes_auc_pr_from_trained_class_scores(self) -> None:
        # Given
        classifier = DeepONetReconClassifier(
            n_classes=2,
            n_vars=1,
            window_size=2,
            rank=2,
            branch_hidden=2,
            branch_layers=1,
            trunk_hidden=[2],
            n_frequencies=1,
            pretrain_epochs=1,
            finetune_epochs=1,
            dropout=0.0,
        )

        # When
        result = classifier.run(
            _BalancedReconDataset(),
            (0, 1, 2, 3),
            (4, 5),
            batch_size=4,
        )

        # Then
        scores = result["prediction_scores"]
        assert scores is not None
        assert scores.column_labels == (0, 1)
        metrics = result["metrics"]
        assert metrics["auc_pr_valid"] is True
        assert isinstance(metrics["auc_pr"], float)
        assert metrics["auc_pr_expected_class_count"] == 2
        assert metrics["auc_pr_valid_class_count"] == 2
        assert metrics["auc_pr_coverage"] == 1.0
        assert metrics["auc_pr_unavailable_reason"] is None

    def test_zero_finetune_steps_never_create_score_provenance(self) -> None:
        classifier = DeepONetReconClassifier(
            n_classes=2,
            n_vars=1,
            window_size=2,
            rank=2,
            branch_hidden=2,
            branch_layers=1,
            trunk_hidden=[2],
            n_frequencies=1,
            pretrain_epochs=1,
            finetune_epochs=0,
            dropout=0.0,
        )

        result = classifier.run(
            _BalancedReconDataset(),
            (0, 1, 2, 3),
            (4, 5),
            batch_size=4,
        )

        assert result["prediction_scores"] is None
        assert result["metrics"]["auc_pr_unavailable_reason"] == (
            "prediction_scores_unavailable"
        )

    def test_nonfinite_finetune_batches_never_create_score_provenance(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            nn,
            "MSELoss",
            _FiniteThenNonfiniteLoss,
        )
        classifier = DeepONetReconClassifier(
            n_classes=2,
            n_vars=1,
            window_size=2,
            rank=2,
            branch_hidden=2,
            branch_layers=1,
            trunk_hidden=[2],
            n_frequencies=1,
            pretrain_epochs=1,
            finetune_epochs=1,
            dropout=0.0,
        )

        result = classifier.run(
            _BalancedReconDataset(),
            (0, 1, 2, 3),
            (4, 5),
            batch_size=4,
        )

        assert result["prediction_scores"] is None
        assert result["metrics"]["auc_pr_unavailable_reason"] == (
            "prediction_scores_unavailable"
        )
