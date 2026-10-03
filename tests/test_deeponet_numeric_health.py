from __future__ import annotations

import torch
from torch import nn
from typing_extensions import override

from offshore_dl.models.deeponet import DeepONetModel, SensorAttentionBranch


class _BackendSensitiveEncoder(nn.Module):
    """Reproduce the observed memory-efficient attention backward corruption."""

    @override
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if torch.backends.cuda.mem_efficient_sdp_enabled():
            _ = inputs.register_hook(lambda gradient: gradient * float("nan"))
        return inputs


def test_attention_positional_gradient_is_finite_when_memory_efficient_backward_fails() -> (
    None
):
    # Given: the exact 81-sensor positional parameter and a backend-sensitive encoder.
    branch = SensorAttentionBranch(n_features=14, n_sensors=81, rank=256)
    branch._modules["encoder"] = _BackendSensitiveEncoder()
    features = torch.randn(128, 14, 81)

    # When: the real attention branch producer performs backward.
    branch(features).sum().backward()

    # Then: the positional-encoding gradient remains finite.
    assert branch.pos_enc.grad is not None
    assert torch.isfinite(branch.pos_enc.grad).all()


def test_exact_trial_three_attention_gradient_is_finite() -> None:
    # Given: Task 5's exact model/loss parameters and observed normalized range.
    _ = torch.manual_seed(42)
    model = DeepONetModel(
        task="classification",
        n_vars=81,
        n_classes=10,
        rank=256,
        dropout=0.2505492451885099,
        window_size=14,
        branch_type="attention",
        lr=0.000024007683448156354,
        loss_type="focal",
        focal_gamma=3.970716560086756,
    )
    features = torch.empty(128, 14, 81).uniform_(-21.295541763305664, 720.0)
    targets = torch.randint(0, 10, (128,))

    # When: the exact attention producer performs backward.
    _ = model.training_step((features, targets, {})).backward()

    # Then: the previously failing positional gradient is finite.
    assert isinstance(model.branch, SensorAttentionBranch)
    assert model.branch.pos_enc.grad is not None
    assert torch.isfinite(model.branch.pos_enc.grad).all()


def test_mlp_control_gradient_remains_finite() -> None:
    # Given: the known-good MLP control on the same runtime shape.
    model = DeepONetModel(
        task="classification",
        n_vars=81,
        n_classes=10,
        rank=256,
        window_size=14,
        branch_type="mlp",
    )
    features = torch.randn(128, 14, 81)
    targets = torch.randint(0, 10, (128,))

    # When: the control performs one backward pass.
    _ = model.training_step((features, targets, {})).backward()

    # Then: every produced gradient is finite.
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
