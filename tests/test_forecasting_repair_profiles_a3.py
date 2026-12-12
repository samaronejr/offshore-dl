from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from typing_extensions import override

from offshore_dl.data import forecasting_transforms
from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_transforms import fit_forecasting_window_transform
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.models.base import BaseModel
from offshore_dl.training.experiment import ExperimentRunner

TRAIN = [0, 1, 2, 3]
HELDOUT = [4, 5]
TARGET_TRANSFORM_KEYS = {
    "formula",
    "inverse_formula",
    "negative_reconstruction_policy",
    "nonfinite_reconstruction_policy",
    "raw_negative_target_count",
    "fit_indices_count",
    "fit_indices_fingerprint",
    "transform_fit_scope",
}


class _Selection:
    selected_wells = ("well-a",)
    well_mode = "per_well"


class _A3Dataset(
    torch.utils.data.Dataset[
        tuple[torch.Tensor, torch.Tensor, dict[str, str | int | torch.Tensor]]
    ]
):
    selection = _Selection()
    horizon = 2
    input_window = 2
    gap = 0

    def __init__(self) -> None:
        self.feature_columns = ["rate"]
        self._samples = [(0, index) for index in (0, 1, 2, 3, 6, 7)]
        values = [5.0, 6.0, 0.0, 1.0, -1.0, 9.0, 77.0, 88.0, -3.0, 4.0, 8.0]
        self._raw_targets = [np.asarray(values, dtype=np.float32)]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, str | int | torch.Tensor]]:
        well_index, start = self._samples[index]
        target_start = start + self.input_window
        target = self._raw_targets[well_index][target_start : target_start + self.horizon]
        return (
            torch.tensor([[float(start)], [float(start + 1)]], dtype=torch.float32),
            torch.from_numpy(target.copy()),
            {
                "well_name": "well-a",
                "well_idx": well_index,
                "start_idx": start,
                "target_start": target_start,
            },
        )


class _A3Model(BaseModel):
    def __init__(self, task: str, n_vars: int, horizon: int) -> None:
        super().__init__(task=task, n_vars=n_vars)
        self.horizon = horizon
        self.weight = nn.Parameter(torch.tensor(0.1))

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, -1, :1].expand(-1, self.horizon) * self.weight

    @override
    def configure_optimizers(self, cfg=None) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.001)


def _runner(dataset: _A3Dataset, profile: str = "A3_log_target") -> ExperimentRunner:
    cfg = OmegaConf.create(
        {
            "data": {
                "target_column": "oil_rate",
                "preprocessing_contract": {
                    "target": {"identity": "oil_rate", "unit": "m3/day"}
                },
            },
            "training": {
                "batch_size": 1,
                "max_epochs": 1,
                "gradient_clip_val": 0.0,
                "early_stopping_patience": 2,
                "checkpoint_metric": "val_loss",
                "scheduler": None,
            },
        }
    )
    return ExperimentRunner(
        model_class=_A3Model,
        dataset=dataset,
        cv_strategy=object(),
        cfg=cfg,
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 2},
        forecasting_preprocessing_profile=profile,
    )


def _fit(dataset: _A3Dataset, indices: list[int] = TRAIN):
    fitted = fit_forecasting_window_transform(dataset, indices, profile="A3_log_target")
    assert fitted is not None
    assert fitted.target_transform is not None
    return fitted


def _stub_folds(monkeypatch: pytest.MonkeyPatch, runner: ExperimentRunner) -> None:
    monkeypatch.setattr(
        runner,
        "_run_fold",
        lambda fold_idx, *_args, **_kwargs: {
            "fold_idx": fold_idx,
            "metrics": {"mae": 0.0},
            "history": {"best_epoch": 0},
        },
    )
    runner.cv_strategy = type(
        "_CV", (), {"get_splits": staticmethod(lambda _size: [(np.asarray([0]), np.asarray([1]))])}
    )()


def _digest(payload: JsonObject) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _unit_transform():
    transform_type = forecasting_transforms.FittedLog1pTargetTransform
    return transform_type.fit(torch.tensor([0.0]), [0])


def test_a3_round_trip_when_values_are_nonnegative() -> None:
    transform = forecasting_transforms.FittedLog1pTargetTransform.fit(
        torch.tensor([0.0, 1.0, 9.0, 1.0e4]), [0, 1, 2, 3]
    )
    raw = torch.tensor([0.0, 1.0, 9.0, 1.0e4])

    reconstructed = transform.inverse_tensor(transform.forward_tensor(raw))

    torch.testing.assert_close(reconstructed.values, raw, rtol=1e-6, atol=1e-7)


def test_a3_zero_is_exact_fixed_point_in_both_directions() -> None:
    transform = _unit_transform()

    forward = transform.forward_tensor(torch.tensor([0.0]))
    inverse = transform.inverse_tensor(torch.tensor([0.0]))

    assert forward.item() == 0.0
    assert inverse.values.item() == 0.0


def test_a3_run_preserves_immutable_raw_and_stored_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _A3Dataset()
    runner = _runner(dataset)
    _stub_folds(monkeypatch, runner)
    raw_before = dataset._raw_targets[0].tobytes()
    expected = np.stack([dataset[index][1].numpy() for index in HELDOUT])

    result = runner.run_nested(np.asarray(TRAIN), np.asarray(HELDOUT))

    assert dataset._raw_targets[0].tobytes() == raw_before
    assert result["test_targets"].tobytes() == expected.tobytes()
    assert np.float32(-3.0).tobytes() in result["test_targets"].tobytes()


def test_a3_negative_reconstruction_clamps_and_counts() -> None:
    transform = _unit_transform()

    reconstructed = transform.inverse_tensor(torch.tensor([-1.0, 0.0, 1.0]))

    assert reconstructed.values[0].item() == 0.0
    assert reconstructed.negative_before_policy_count == 1
    assert reconstructed.prediction_governance == {"negative_before_policy_count": 1}


def test_a3_nonfinite_or_float32_overflow_reconstruction_is_rejected() -> None:
    transform = _unit_transform()
    probes = (
        torch.tensor([float("nan")]),
        torch.tensor([float("inf")]),
        torch.tensor([float("-inf")]),
        torch.tensor([100.0]),
    )

    for probe in probes:
        with pytest.raises(FeatureSchemaContractError) as caught:
            transform.inverse_tensor(probe)
        assert caught.value.code in {"nonfinite_reconstruction", "overflow_reconstruction"}


def test_a3_fit_metadata_records_raw_negative_target_count() -> None:
    transform = _fit(_A3Dataset()).target_transform
    assert transform is not None

    metadata = transform.metadata()

    assert metadata["raw_negative_target_count"] == 2


def test_a3_metrics_receive_inverse_predictions_and_raw_target_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _A3Dataset()
    runner = _runner(dataset)
    _stub_folds(monkeypatch, runner)
    inverse_batches: list[np.ndarray] = []
    metric_inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    original_inverse = forecasting_transforms.FittedLog1pTargetTransform.inverse_tensor
    original_metric = MetricRegistry.compute_forecasting

    def inverse_spy(self, predictions: torch.Tensor):
        result = original_inverse(self, predictions)
        inverse_batches.append(result.values.detach().cpu().numpy())
        return result

    def metric_spy(predictions: np.ndarray, targets: np.ndarray, **kwargs):
        metric_inputs.append((predictions.copy(), targets.copy(), kwargs["y_train"].copy()))
        return original_metric(predictions, targets, **kwargs)

    monkeypatch.setattr(
        forecasting_transforms.FittedLog1pTargetTransform,
        "inverse_tensor",
        inverse_spy,
    )
    monkeypatch.setattr(MetricRegistry, "compute_forecasting", staticmethod(metric_spy))

    _ = runner.run_nested(np.asarray(TRAIN), np.asarray(HELDOUT))

    predictions, targets, y_train = metric_inputs[-1]
    np.testing.assert_array_equal(predictions, np.concatenate(inverse_batches))
    np.testing.assert_array_equal(targets, np.stack([dataset[index][1].numpy() for index in HELDOUT]))
    np.testing.assert_array_equal(y_train, np.stack([dataset[index][1].numpy() for index in TRAIN]))
    assert len(inverse_batches) == len(HELDOUT)


def test_a3_target_scale_metadata_is_profile_aware() -> None:
    dataset = _A3Dataset()
    raw_payloads = [_runner(dataset, profile)._target_scale_metadata("forecasting") for profile in ("A0_current_baseline", "A1_missing_robust", "A2_per_well_robust")]

    metadata = _runner(dataset)._target_scale_metadata("forecasting")

    assert raw_payloads[0] == raw_payloads[1] == raw_payloads[2] == {
        "policy": "raw_physical_target",
        "target_column": "oil_rate",
        "target_identity": "oil_rate",
        "target_unit": "m3/day",
        "target_normalization_enabled": False,
        "inverse_transform": False,
    }
    assert metadata is not None
    assert metadata["policy"] != "raw_physical_target"
    assert metadata["evaluation_policy"] == "raw_physical_target"
    assert metadata["inverse_transform"] is True
    assert metadata["val_loss_space"] == "log1p_nonnegative"


def test_a3_heldout_mutation_cannot_change_fit_metadata_or_hash() -> None:
    dataset = _A3Dataset()
    before = _fit(dataset).metadata()

    dataset._raw_targets[0][8:11] = np.float32(1.0e9)
    after = _fit(dataset).metadata()

    assert after == before
    assert _digest(after) == _digest(before)


def test_a3_fold_result_persists_full_metadata_and_prediction_governance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = _A3Dataset()
    runner = _runner(dataset)
    inverse_calls = 0
    original_inverse = forecasting_transforms.FittedLog1pTargetTransform.inverse_tensor

    def inverse_spy(self, predictions: torch.Tensor):
        nonlocal inverse_calls
        inverse_calls += 1
        return original_inverse(self, predictions)

    monkeypatch.setattr(
        forecasting_transforms.FittedLog1pTargetTransform,
        "inverse_tensor",
        inverse_spy,
    )

    result = runner._run_fold(
        0, np.asarray(TRAIN), np.asarray(HELDOUT), "forecasting"
    )

    preprocessing = result["preprocessing_metadata"]
    assert preprocessing is not None
    target_transform = preprocessing["target_transform"]
    assert isinstance(target_transform, dict)
    assert set(target_transform) == TARGET_TRANSFORM_KEYS
    target_normalization = result["target_normalization_metadata"]
    assert target_normalization is not None
    assert target_normalization["val_loss_space"] == "log1p_nonnegative"
    assert "prediction_governance" in result
    assert result["prediction_governance"]["negative_before_policy_count"] >= 0
    assert inverse_calls == len(HELDOUT)
    expected = np.stack([dataset[index][1].numpy() for index in HELDOUT])
    assert result["targets"].tobytes() == expected.tobytes()
