"""Constructor coverage for Todo19 classification-label metadata."""

from __future__ import annotations

import sys
from importlib import import_module
from types import ModuleType, SimpleNamespace
from typing import Protocol, runtime_checkable

import numpy as np
import pytest
import torch
from typing_extensions import override

from offshore_dl.evaluation._classification_score_math import (
    macro_average_precision_statistics,
)
from offshore_dl.evaluation.classification_evaluation import ClassificationObservations
from offshore_dl.models.base import BaseModel
from offshore_dl.models.convtimenet import ConvTimeNetModel
from offshore_dl.models.convtran import ConvTranModel
from offshore_dl.models.lstm import LSTMModel


def test_convtimenet_constructor_and_forward_preserve_inert_labels() -> None:
    model = ConvTimeNetModel(
        task="classification",
        n_vars=3,
        n_classes=2,
        window_size=14,
        patch_size=4,
        patch_stride=2,
        d_model=16,
        d_ff=32,
        dw_ks=[3],
    )

    output = model.forward(torch.randn(2, 14, 3))

    assert output.shape == (2, 2)


def test_convtran_constructor_and_forward_preserve_inert_labels() -> None:
    model = ConvTranModel(
        task="classification",
        n_vars=3,
        n_classes=2,
        window_size=8,
        d_model=8,
        n_heads=2,
        n_layers=1,
        dim_feedforward=16,
    )

    output = model.forward(torch.randn(2, 8, 3))

    assert output.shape == (2, 2)


def test_lstm_constructor_and_forward_preserve_inert_labels() -> None:
    model = LSTMModel(
        task="classification",
        n_vars=3,
        n_classes=2,
        window_size=8,
        hidden_size=8,
        num_layers=1,
        bidirectional=False,
    )

    output = model.forward(torch.randn(2, 8, 3))

    assert output.shape == (2, 2)


class _IdentityMamba(torch.nn.Module):
    def __init__(self, **_kwargs: object) -> None:
        super().__init__()

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _constructor_only_repeat(
    tensor: torch.Tensor,
    pattern: str,
    **axes_lengths: int,
) -> torch.Tensor:
    if pattern != "n -> d n" or set(axes_lengths) != {"d"}:
        raise AssertionError(f"unsupported constructor-only repeat pattern: {pattern}")
    return tensor.unsqueeze(0).repeat(axes_lengths["d"], 1)


def _gpu_mamba_lane_only(*_args: object, **_kwargs: object) -> torch.Tensor:
    raise RuntimeError("real MambaSL execution belongs in the GPU/Mamba test lane")


def _install_mambasl_constructor_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    einops_stub = ModuleType("einops")
    setattr(einops_stub, "rearrange", _gpu_mamba_lane_only)
    setattr(einops_stub, "repeat", _constructor_only_repeat)

    mamba_stub = ModuleType("mamba_ssm")
    mamba_ops_stub = ModuleType("mamba_ssm.ops")
    selective_scan_stub = ModuleType("mamba_ssm.ops.selective_scan_interface")
    setattr(selective_scan_stub, "selective_scan_fn", _gpu_mamba_lane_only)
    setattr(mamba_stub, "ops", mamba_ops_stub)
    setattr(mamba_ops_stub, "selective_scan_interface", selective_scan_stub)

    monkeypatch.setitem(sys.modules, "einops", einops_stub)
    monkeypatch.setitem(sys.modules, "mamba_ssm", mamba_stub)
    monkeypatch.setitem(sys.modules, "mamba_ssm.ops", mamba_ops_stub)
    monkeypatch.setitem(
        sys.modules,
        "mamba_ssm.ops.selective_scan_interface",
        selective_scan_stub,
    )
    monkeypatch.delitem(sys.modules, "offshore_dl.models.mambasl", raising=False)


def _classification_model_from_production_registry(
    model_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> BaseModel:
    if model_name == "mambasl":
        _install_mambasl_constructor_stubs(monkeypatch)

    run_experiment = import_module("offshore_dl.run_experiment")

    if model_name == "fkmad":
        mamba_stub = ModuleType("mamba_ssm")
        setattr(mamba_stub, "Mamba", _IdentityMamba)
        monkeypatch.setitem(sys.modules, "mamba_ssm", mamba_stub)
        monkeypatch.delitem(
            sys.modules,
            "offshore_dl.models.fkmad",
            raising=False,
        )
        fkmad_module = import_module("offshore_dl.models.fkmad")
        monkeypatch.setitem(
            run_experiment.MODEL_REGISTRY,
            "fkmad",
            fkmad_module.FKMADModel,
        )
    elif model_name == "mambasl":
        mambasl_module = import_module("offshore_dl.models.mambasl")
        monkeypatch.setitem(
            run_experiment.MODEL_REGISTRY,
            "mambasl",
            mambasl_module.MambaSLModel,
        )

    dataset = SimpleNamespace(n_vars=3)
    cfg = SimpleNamespace(
        data=SimpleNamespace(
            n_classes=3,
            preprocessing=SimpleNamespace(window_size=6),
        )
    )
    model_kwargs = run_experiment.DATASET_REGISTRY["3w"]["model_kwargs"](
        dataset,
        cfg,
    )
    model_kwargs.update(
        {
            "deeponet": {"rank": 8, "branch_hidden": [8], "trunk_hidden": [8]},
            "fkmad": {
                "d_model": 8,
                "d_state": 4,
                "n_fourier_freqs": 2,
                "fourier_rank": 4,
                "n_mamba_layers": 1,
            },
            "inception_time": {
                "n_filters": 2,
                "kernel_sizes": (2, 3),
                "depth": 1,
            },
            "mambasl": {
                "d_model": 8,
                "d_state": 4,
                "d_ff": 8,
                "n_heads": 1,
            },
        }[model_name]
    )
    model = run_experiment.MODEL_REGISTRY[model_name](**model_kwargs)
    assert isinstance(model, BaseModel)
    return model


@pytest.mark.parametrize(
    "model_name",
    ("deeponet", "fkmad", "inception_time", "mambasl"),
)
def test_declared_class_labels_bind_auc_pr_score_columns(
    model_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _classification_model_from_production_registry(model_name, monkeypatch)
    declared_labels = model.class_labels

    assert declared_labels == (0, 1, 2)
    assert declared_labels is not None

    logits = torch.tensor(
        [
            [6.0, 1.0, -4.0],
            [1.0, 6.0, -4.0],
            [5.0, 2.0, -4.0],
            [2.0, 5.0, -4.0],
        ]
    )
    inference = model._format_classification_inference(logits)
    targets = np.asarray([0, 1, 0, 1], dtype=np.int64)
    statistics = macro_average_precision_statistics(
        targets,
        declared_labels,
        inference.scores.values,
        inference.scores.column_labels,
    )

    assert inference.scores.column_labels == declared_labels
    assert statistics.value == 1.0
    assert statistics.expected_count == 3
    assert statistics.valid_count == 2
    assert statistics.coverage == pytest.approx(2 / 3)
    assert statistics.reason is None


class _PatchTSTForwardingContract(BaseModel):
    projection: torch.nn.Linear

    def __init__(self, class_labels: tuple[int, ...]) -> None:
        super().__init__(
            task="classification",
            n_vars=3,
            class_labels=class_labels,
        )
        self.projection = torch.nn.Linear(3, len(class_labels))

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection.forward(x[:, -1, :])


def test_base_model_declared_labels_flow_through_active_prediction_paths() -> None:
    model = _PatchTSTForwardingContract((4, 7))
    with torch.no_grad():
        _ = model.projection.weight.copy_(torch.eye(2, 3))
        _ = model.projection.bias.zero_()
    features = torch.tensor(
        [
            [[3.0, 1.0, 0.0]],
            [[1.0, 3.0, 0.0]],
        ],
    )
    batch: tuple[torch.Tensor, torch.Tensor, dict[str, int]] = (
        features,
        torch.tensor([0, 1]),
        {},
    )
    observations = ClassificationObservations(
        np.asarray([4, 7], dtype=np.int64),
        (4, 7),
        None,
    )

    validation = model.validation_step(batch)
    predictions = model.predict(batch)
    inference = model.infer_classification(features)
    evaluation = model.evaluate_classification(features, observations)

    assert torch.equal(validation["predictions"], torch.tensor([4, 7]))
    assert torch.equal(predictions, torch.tensor([4, 7]))
    assert inference.predictions.tolist() == [4, 7]
    assert inference.scores.column_labels == (4, 7)
    assert evaluation.inference.predictions.tolist() == [4, 7]
    assert evaluation.inference.scores.column_labels == (4, 7)


class _PatchTSTConstructor(Protocol):
    def __call__(
        self,
        *,
        task: str,
        n_vars: int,
        n_classes: int,
        window_size: int,
        patch_len: int,
        stride: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
    ) -> BaseModel: ...


@runtime_checkable
class _PatchTSTModule(Protocol):
    PatchTSTModel: _PatchTSTConstructor


def test_patchtst_constructor_and_forward_when_dependency_is_available() -> None:
    try:
        patchtst_module = import_module("offshore_dl.models.patchtst")
    except ImportError as error:
        pytest.skip(f"PatchTST dependency unavailable: {error}")
    if not isinstance(patchtst_module, _PatchTSTModule):
        raise AssertionError("PatchTSTModel constructor is unavailable")
    model = patchtst_module.PatchTSTModel(
        task="classification",
        n_vars=3,
        n_classes=2,
        window_size=16,
        patch_len=4,
        stride=2,
        d_model=8,
        n_heads=2,
        n_layers=1,
        d_ff=16,
    )

    output = model.forward(torch.randn(2, 16, 3))

    assert output.shape == (2, 2)
