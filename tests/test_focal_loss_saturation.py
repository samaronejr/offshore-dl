"""Focal modulation must stay differentiable when a sample saturates."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from offshore_dl.models.base import FocalLoss

# DeepONet's HPO range for focal_gamma is [0.5, 5.0]; 0.0 is the reduce-to-CE case.
GAMMAS = (0.0, 0.5, 0.5625, 0.9, 1.0, 2.0, 4.26, 5.0)
# Any gamma below this has a negative pow exponent in backward.
UNSAFE_GAMMAS = (0.0, 0.5, 0.5625, 0.9)


def _unclamped_focal(
    logits: torch.Tensor, targets: torch.Tensor, gamma: float
) -> torch.Tensor:
    """The modulation as written before clamping, as a forward-value reference."""
    ce = F.cross_entropy(logits, targets, reduction="none")
    return ((1.0 - torch.exp(-ce)).pow(gamma) * ce).mean()


def _saturated_logits() -> torch.Tensor:
    """Confidently correct rows: CE underflows, so (1 - p_t) is exactly 0.0."""
    return torch.tensor([[40.0, -40.0], [-40.0, 40.0]], requires_grad=True)


def test_saturation_really_drives_the_modulation_base_to_zero() -> None:
    # Given: the exact condition the guard exists for, asserted rather than assumed.
    logits = _saturated_logits().detach()
    targets = torch.tensor([0, 1])

    p_t = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))

    assert torch.equal(p_t, torch.ones_like(p_t))
    assert torch.equal(1.0 - p_t, torch.zeros_like(p_t))


@pytest.mark.parametrize("gamma", GAMMAS)
def test_saturated_sample_keeps_input_gradients_finite(gamma: float) -> None:
    logits = _saturated_logits()
    targets = torch.tensor([0, 1])

    FocalLoss(gamma=gamma)(logits, targets).backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("gamma", UNSAFE_GAMMAS)
def test_saturated_sample_keeps_parameter_gradients_finite(gamma: float) -> None:
    # Given: a layer driven hard enough to saturate, the shape the trainer checks.
    torch.manual_seed(0)
    layer = torch.nn.Linear(8, 2)
    with torch.no_grad():
        _ = layer.weight.mul_(50.0)
        _ = layer.bias.zero_()

    FocalLoss(gamma=gamma)(
        layer(torch.ones(4, 8)), torch.zeros(4, dtype=torch.long)
    ).backward()

    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all()
    assert layer.bias.grad is not None
    assert torch.isfinite(layer.bias.grad).all()


@pytest.mark.parametrize("gamma", GAMMAS)
def test_forward_value_is_unchanged_on_ordinary_batches(gamma: float) -> None:
    torch.manual_seed(7)
    logits = torch.randn(32, 4)
    targets = torch.randint(0, 4, (32,))

    assert torch.equal(
        FocalLoss(gamma=gamma)(logits, targets),
        _unclamped_focal(logits, targets, gamma),
    )


@pytest.mark.parametrize("gamma", GAMMAS)
def test_forward_value_is_unchanged_on_saturated_batches(gamma: float) -> None:
    logits = _saturated_logits().detach()
    targets = torch.tensor([0, 1])

    assert torch.equal(
        FocalLoss(gamma=gamma)(logits, targets),
        _unclamped_focal(logits, targets, gamma),
    )


def test_a_saturated_row_does_not_suppress_learning_from_a_hard_row() -> None:
    # Given: the realistic mid-training batch — one settled sample, one still wrong.
    logits = torch.tensor([[40.0, -40.0], [0.5, 0.4]], requires_grad=True)
    targets = torch.tensor([0, 1])

    FocalLoss(gamma=0.5625)(logits, targets).backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad[0].abs().max()) < 1e-10
    assert float(logits.grad[1].abs().max()) > 0.0
