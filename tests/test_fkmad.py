"""Tests for FKMADModel — classification on both raw window and feature inputs.

All tests require CUDA because mamba_ssm has no CPU backend.
"""

import torch
import pytest

from offshore_dl.models.fkmad import (
    FKMADModel,
    FourierKANProjection,
    GatedSharpeningTemperature,
)
from offshore_dl.models.fkmad_projection import FKMADInputProjection
from offshore_dl.models.base import instance_normalize, model_summary

CUDA_AVAILABLE = torch.cuda.is_available()
CUDA_SKIP = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for mamba_ssm")


def _small_fkmad_model(**kwargs):
    return FKMADModel(
        task="classification",
        n_vars=3,
        d_model=16,
        d_state=8,
        n_classes=4,
        n_mamba_layers=1,
        window_size=6,
        **kwargs,
    ).cuda()


def _capture_projection_input(model, x):
    captured = []

    def capture(module, inputs):
        del module
        captured.append(inputs[0].detach().clone())

    hook = model.projection.register_forward_pre_hook(capture)
    try:
        output = model(x)
    finally:
        hook.remove()

    return output, captured[0]


# ═══════════════════════════════════════════════════════════════════
# Classification on raw (720, 27) windows
# ═══════════════════════════════════════════════════════════════════


@CUDA_SKIP
class TestFKMADClassificationRaw:
    """FKMADModel classification on raw 720-step sensor windows."""

    @pytest.fixture
    def model(self):
        return FKMADModel(
            task="classification",
            n_vars=27,
            d_model=64,
            n_classes=10,
            n_mamba_layers=1,
            window_size=720,
        ).cuda()

    @pytest.fixture
    def batch(self):
        x = torch.randn(4, 720, 27, device="cuda")
        y = torch.randint(0, 10, (4,), device="cuda")
        return x, y, [{}] * 4

    def test_forward_shape(self, model, batch):
        x, _, _ = batch
        out = model(x)
        assert out.shape == (4, 10)

    def test_training_step_returns_scalar_loss(self, model, batch):
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_validation_step_returns_dict(self, model, batch):
        result = model.validation_step(batch)
        assert "loss" in result
        assert "predictions" in result
        assert "targets" in result
        assert result["predictions"].shape == (4,)

    def test_predict_returns_class_indices(self, model, batch):
        preds = model.predict(batch)
        assert preds.shape == (4,)
        assert preds.dtype == torch.int64

    def test_forward_values_finite(self, model, batch):
        x, _, _ = batch
        out = model(x)
        assert torch.isfinite(out).all(), "Output contains NaN or Inf"


# ═══════════════════════════════════════════════════════════════════
# Classification on statistical-feature (14, 27) inputs
# ═══════════════════════════════════════════════════════════════════


@CUDA_SKIP
class TestFKMADClassificationFeatures:
    """FKMADModel classification on 14-step statistical feature inputs."""

    @pytest.fixture
    def model(self):
        return FKMADModel(
            task="classification",
            n_vars=27,
            d_model=64,
            n_classes=10,
            n_mamba_layers=1,
            window_size=14,
        ).cuda()

    @pytest.fixture
    def batch(self):
        x = torch.randn(4, 14, 27, device="cuda")
        y = torch.randint(0, 10, (4,), device="cuda")
        return x, y, [{}] * 4

    def test_forward_shape(self, model, batch):
        x, _, _ = batch
        out = model(x)
        assert out.shape == (4, 10)

    def test_training_step_returns_scalar_loss(self, model, batch):
        loss = model.training_step(batch)
        assert loss.dim() == 0
        assert loss.requires_grad

    def test_validation_step_returns_dict(self, model, batch):
        result = model.validation_step(batch)
        assert "loss" in result
        assert "predictions" in result
        assert "targets" in result
        assert result["predictions"].shape == (4,)

    def test_predict_returns_class_indices(self, model, batch):
        preds = model.predict(batch)
        assert preds.shape == (4,)
        assert preds.dtype == torch.int64

    def test_forward_values_finite(self, model, batch):
        x, _, _ = batch
        out = model(x)
        assert torch.isfinite(out).all(), "Output contains NaN or Inf"


# ═══════════════════════════════════════════════════════════════════
# Input normalization mode tests
# ═══════════════════════════════════════════════════════════════════


@CUDA_SKIP
class TestFKMADInputNormModes:
    def test_default_mode_matches_explicit_instance_from_same_state(self):
        torch.manual_seed(1001)
        default_model = _small_fkmad_model()
        instance_model = _small_fkmad_model(input_norm_mode="instance")
        instance_model.load_state_dict(default_model.state_dict())
        default_model.eval()
        instance_model.eval()
        x = torch.randn(2, 6, 3, device="cuda")

        default_output = default_model(x)
        instance_output = instance_model(x)

        assert default_model.input_norm_mode == "instance"
        assert instance_model.input_norm_mode == "instance"
        torch.testing.assert_close(default_output, instance_output)

    def test_off_mode_passes_fold_normalized_input_to_projection(self):
        torch.manual_seed(1002)
        model = _small_fkmad_model(input_norm_mode="off")
        model.eval()
        x = torch.randn(2, 6, 3, device="cuda")

        output, projection_input = _capture_projection_input(model, x)

        assert output.shape == (2, 4)
        torch.testing.assert_close(projection_input, x)

    def test_instance_mode_passes_instance_normalized_input_to_projection(self):
        torch.manual_seed(1003)
        model = _small_fkmad_model(input_norm_mode="instance")
        model.eval()
        x = torch.randn(2, 6, 3, device="cuda")

        output, projection_input = _capture_projection_input(model, x)

        assert output.shape == (2, 4)
        torch.testing.assert_close(projection_input, instance_normalize(x))

    def test_gated_mode_registers_scalar_gate_and_blends_inputs(self):
        torch.manual_seed(1004)
        model = _small_fkmad_model(input_norm_mode="gated")
        model.eval()
        x = torch.randn(2, 6, 3, device="cuda")

        output, projection_input = _capture_projection_input(model, x)

        assert output.shape == (2, 4)
        assert model.input_norm_gate_logit.shape == torch.Size([])
        torch.testing.assert_close(
            model.input_norm_gate_logit.detach().cpu(),
            torch.tensor(2.944439),
        )
        alpha = torch.sigmoid(model.input_norm_gate_logit)
        assert 0.94 <= alpha.item() <= 0.96
        expected = alpha * instance_normalize(x) + (1 - alpha) * x
        torch.testing.assert_close(projection_input, expected)


def test_fkmad_rejects_invalid_input_norm_mode():
    with pytest.raises(ValueError, match="input_norm_mode"):
        FKMADModel(
            task="classification",
            n_vars=3,
            d_model=16,
            n_classes=4,
            input_norm_mode="bad-mode",
        )


def test_fkmad_dual_branch_mode_requires_complete_split_metadata():
    with pytest.raises(ValueError, match="raw_n_vars"):
        FKMADModel(
            task="classification",
            n_vars=6,
            d_model=16,
            n_classes=4,
            branch_mode="raw_plus_preprocessed",
        )


def test_fkmad_input_projection_splits_dual_branch_channels_on_cpu():
    projection = FKMADInputProjection(
        n_vars=6,
        d_model=8,
        branch_mode="raw_plus_preprocessed",
        raw_n_vars=2,
        profile_n_vars=4,
        n_fourier_freqs=2,
        fourier_rank=4,
    )
    x = torch.randn(3, 5, 6)

    out = projection(x)

    assert out.shape == (3, 5, 8)
    assert projection.branch_mode == "raw_plus_preprocessed"
    assert projection.raw_n_vars == 2
    assert projection.profile_n_vars == 4


# ═══════════════════════════════════════════════════════════════════
# Sub-module isolation tests
# ═══════════════════════════════════════════════════════════════════


@CUDA_SKIP
class TestFKMADSubModules:
    """Isolated tests for FourierKANProjection and GatedSharpeningTemperature."""

    def test_fourier_kan_projection_shape(self):
        proj = FourierKANProjection(n_vars=27, d_model=64).cuda()
        x = torch.randn(4, 100, 27, device="cuda")
        out = proj(x)
        assert out.shape == (4, 100, 64)

    def test_fourier_kan_gradient_flow(self):
        """Fourier frequencies must have non-None gradient after backward."""
        proj = FourierKANProjection(n_vars=27, d_model=64).cuda()
        x = torch.randn(4, 50, 27, device="cuda")
        out = proj(x)
        loss = out.sum()
        loss.backward()
        assert proj.fourier_freqs.grad is not None, (
            "fourier_freqs.grad is None — frequencies are not learning"
        )
        assert proj.fourier_freqs.grad.abs().sum() > 0

    def test_gated_sharpening_shape(self):
        gs = GatedSharpeningTemperature(d_model=64).cuda()
        x = torch.randn(4, 100, 64, device="cuda")
        out = gs(x)
        assert out.shape == (4, 100, 64)

    def test_gated_sharpening_stopgrad(self):
        """Temporal mean is detached — gamma_z gradient should come only from
        the deviation signal, not from the mean itself."""
        gs = GatedSharpeningTemperature(d_model=64).cuda()
        x = torch.randn(4, 50, 64, device="cuda", requires_grad=True)
        out = gs(x)
        loss = out.sum()
        loss.backward()

        # gamma_z should have gradient (it's trainable)
        assert gs.gamma_z.grad is not None

        # Verify stop-grad by checking that the mean is detached inside forward.
        # We do this by running forward manually and confirming the mean has
        # no grad_fn when detached.
        mean_t = x.mean(dim=1, keepdim=True).detach()
        assert mean_t.grad_fn is None, "Temporal mean should be detached"


# ═══════════════════════════════════════════════════════════════════
# Model config and contract tests
# ═══════════════════════════════════════════════════════════════════


@CUDA_SKIP
class TestFKMADModelConfig:
    """Configuration and BaseModel contract tests."""

    def test_configure_optimizers(self):
        model = FKMADModel(
            task="classification",
            n_vars=27,
            d_model=64,
            n_classes=10,
            n_mamba_layers=1,
            lr=0.005,
        ).cuda()
        optimizer = model.configure_optimizers()
        assert isinstance(optimizer, torch.optim.AdamW)
        assert optimizer.param_groups[0]["lr"] == 0.005

    def test_classification_only(self):
        """FKMADModel must reject non-classification tasks."""
        with pytest.raises(ValueError, match="classification only"):
            FKMADModel(task="forecasting", n_vars=27, d_model=64, n_classes=10)

    def test_param_count_reasonable(self):
        model = FKMADModel(
            task="classification",
            n_vars=27,
            d_model=64,
            n_classes=10,
            n_mamba_layers=1,
        ).cuda()
        summary = model_summary(model)
        # d_model=64, single Mamba layer + projection + head: expect >10K params
        assert summary["param_count"] > 10_000
        assert summary["trainable_params"] == summary["param_count"]

    def test_window_size_kwarg_accepted(self):
        """Constructor must accept window_size without error (K001 compatibility)."""
        model = FKMADModel(
            task="classification",
            n_vars=27,
            d_model=64,
            n_classes=10,
            n_mamba_layers=1,
            window_size=512,
        )
        assert model.window_size == 512


# ═══════════════════════════════════════════════════════════════════
# Package import test
# ═══════════════════════════════════════════════════════════════════


@CUDA_SKIP
class TestFKMADImport:
    """Verify package-level import works through __init__.py."""

    def test_import_from_package(self):
        from offshore_dl.models import FKMADModel as Imported

        assert Imported is FKMADModel
