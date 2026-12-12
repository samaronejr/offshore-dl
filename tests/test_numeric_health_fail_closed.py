from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import optuna
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader, Dataset
from typing_extensions import override

import scripts.run_optuna_hpo as producer
from offshore_dl.evaluation.cv import TemporalSplitCV
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.models.base import BaseModel
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.numeric_health import NumericBoundary, NumericHealthError
from offshore_dl.training.trainer import Trainer


def test_numeric_health_error_survives_nested_context_managers() -> None:
    @contextmanager
    def boundary():
        yield

    with pytest.raises(NumericHealthError) as raised, boundary(), boundary():
        raise NumericHealthError(NumericBoundary.GRADIENTS, "branch.pos_enc")

    assert raised.value.boundary is NumericBoundary.GRADIENTS
    assert raised.value.tensor_name == "branch.pos_enc"
    assert str(raised.value) == "non-finite tensor at gradients: branch.pos_enc"


class _NumericDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]]
):
    def __init__(self, features: torch.Tensor) -> None:
        self.features = features

    def __len__(self) -> int:
        return len(self.features)

    @override
    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        return self.features[index], torch.tensor(index % 2), {}


class _FaultInjectingModel(BaseModel):
    fail_closed_numeric_health = True

    def __init__(self, boundary: str) -> None:
        super().__init__(task="classification", n_vars=1, class_labels=(0, 1))
        self.boundary = boundary
        self.weight = nn.Parameter(torch.tensor(1.0))

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = x[:, 0, 0] * self.weight
        logits = torch.stack((-values, values), dim=1)
        if self.boundary == "initialized_logits" and self.training:
            return logits * float("nan")
        if self.boundary == "fold_logits" and not self.training:
            return logits * float("nan")
        if self.boundary == "gradients" and self.training:
            self.weight.register_hook(lambda gradient: gradient * float("nan"))
        return logits

    @override
    def _compute_loss(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        loss = super()._compute_loss(outputs, targets)
        if self.boundary == "initialized_loss" and self.training:
            return loss * float("nan")
        return loss

    @override
    def configure_optimizers(self, cfg=None) -> torch.optim.Optimizer:
        del cfg
        optimizer = torch.optim.SGD(self.parameters(), lr=0.1)
        original_step = optimizer.step

        def step(closure=None):
            result = original_step(closure)
            if self.boundary == "post_step_parameters":
                self.weight.data.fill_(float("nan"))
            if self.boundary == "optimizer_state":
                optimizer.state[self.weight]["injected"] = torch.tensor(float("nan"))
            return result

        optimizer.step = step
        return optimizer


@pytest.mark.parametrize(
    "boundary",
    (
        "normalized_input",
        "initialized_logits",
        "initialized_loss",
        "gradients",
        "post_step_parameters",
        "optimizer_state",
        "fold_logits",
    ),
)
def test_training_numeric_fault_fails_at_first_boundary_before_metrics(
    boundary: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one independently injected numeric fault and a metric publication spy.
    features = torch.ones(2, 1, 1)
    if boundary == "normalized_input":
        features[0, 0, 0] = float("nan")
    loader = DataLoader(_NumericDataset(features), batch_size=2, shuffle=False)
    metric_calls = 0

    def record_metric_call(*_args, **_kwargs):
        nonlocal metric_calls
        metric_calls += 1
        return {}

    monkeypatch.setattr(
        "offshore_dl.training.trainer.MetricRegistry.compute_classification",
        record_metric_call,
    )

    # When: the actual trainer consumes the faulty producer boundary.
    with pytest.raises(NumericHealthError) as raised:
        Trainer(device="cpu").fit(
            _FaultInjectingModel(boundary),
            loader,
            loader,
            max_epochs=1,
            gradient_clip_val=0.0,
            classification_class_labels=(0, 1),
        )

    # Then: typed evidence names the first boundary and no metric is published.
    assert raised.value.boundary.value == boundary
    assert raised.value.tensor_name
    assert metric_calls == 0


class _HeldoutFaultModel(_FaultInjectingModel):
    constructions = 0

    def __init__(self, **_kwargs) -> None:
        super().__init__("finite")
        self.construction = type(self).constructions
        type(self).constructions += 1

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = super().forward(x)
        if self.construction == 1 and not self.training:
            return logits * float("nan")
        return logits


def test_heldout_numeric_fault_fails_before_final_metrics_or_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: inner-fold execution is finite and only held-out logits are corrupted.
    _HeldoutFaultModel.constructions = 0
    features = torch.arange(1, 9, dtype=torch.float32).reshape(8, 1, 1)
    metric_calls = 0
    original_compute = MetricRegistry.compute_classification

    def record_metric_call(*args, **kwargs):
        nonlocal metric_calls
        metric_calls += 1
        return original_compute(*args, **kwargs)

    monkeypatch.setattr(
        "offshore_dl.training.experiment.MetricRegistry.compute_classification",
        record_metric_call,
    )
    runner = ExperimentRunner(
        model_class=_HeldoutFaultModel,
        dataset=_NumericDataset(features),
        cv_strategy=TemporalSplitCV(train_ratio=0.5),
        cfg=OmegaConf.create(
            {
                "device": "cpu",
                "model": {"task": "classification", "n_classes": 2},
                "training": {
                    "batch_size": 2,
                    "max_epochs": 1,
                    "early_stopping_patience": 2,
                    "gradient_clip_val": 0.0,
                    "checkpoint_metric": "f1_macro",
                    "checkpoint_mode": "max",
                    "scheduler": None,
                },
            }
        ),
        model_kwargs={"n_classes": 2},
    )

    # When: nested evaluation reaches the held-out producer.
    with pytest.raises(NumericHealthError) as raised:
        runner.run_nested(
            train_pool=np.arange(6, dtype=np.int64),
            test_indices=np.arange(6, 8, dtype=np.int64),
            use_mlflow=False,
        )

    # Then: typed held-out evidence stops final metric/prediction publication.
    assert raised.value.boundary.value == "heldout_logits"
    assert raised.value.tensor_name == "model_outputs"
    assert metric_calls == 2


def test_numeric_failure_is_an_explicit_optuna_fail() -> None:
    # Given: a real Optuna study whose objective reaches a typed numeric fault.
    study = optuna.create_study(direction="maximize")

    def objective(_trial: optuna.Trial) -> float:
        raise NumericHealthError(NumericBoundary.GRADIENTS, "branch.pos_enc")

    # When: Optuna consumes the failure through its supported trial-failure seam.
    study.optimize(objective, n_trials=1, catch=(NumericHealthError,))

    # Then: the trial is terminal FAIL with no rankable or partial value.
    assert study.trials[0].state is optuna.trial.TrialState.FAIL
    assert study.trials[0].value is None


def test_numeric_failure_publishes_only_explicit_error_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the actual Stage-1 producer fails numerically before returning a result.
    publications: list[str] = []
    error_payloads: list[JsonObject] = []

    def fail_numeric(*_args, **_kwargs):
        raise NumericHealthError(NumericBoundary.GRADIENTS, "branch.pos_enc")

    def record_error(_path, payload, **_kwargs):
        error_payloads.append(payload)

    monkeypatch.setattr(producer, "run_3w_hpo", fail_numeric)
    monkeypatch.setattr(producer, "atomic_write_json", record_error)
    monkeypatch.setattr(
        producer,
        "_publish_summary",
        lambda *_args, **_kwargs: publications.append("summary"),
    )
    monkeypatch.setattr(
        producer,
        "write_prediction_artifact",
        lambda *_args, **_kwargs: publications.append("prediction"),
    )
    monkeypatch.setattr(
        producer,
        "write_benchmark_witness",
        lambda *_args, **_kwargs: publications.append("claim"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "deeponet",
            "--n-trials",
            "30",
            "--trial-folds",
            "5",
            "--campaign-id",
            "task9-failure-qa",
            "--output-dir",
            str(tmp_path),
            "--no-summary",
        ],
    )

    # When: the real CLI boundary handles the typed trial failure.
    with pytest.raises(SystemExit) as raised:
        producer.main()

    # Then: claim publication is absent and only explicit error evidence is emitted.
    assert raised.value.code == 1
    assert publications == []
    assert len(error_payloads) == 1
    assert error_payloads[0]["status"] == "error"
    assert "result" not in error_payloads[0]
