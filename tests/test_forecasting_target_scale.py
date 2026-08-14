from __future__ import annotations

import json
from pathlib import Path
from typing import Final, final
from typing_extensions import override

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from offshore_dl.data.preprocessing_schema import (
    PreprocessingContractError,
    validate_preprocessing_config,
)
from offshore_dl.data.forecasting_target_scale import snapshot_raw_target
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.models.base import BaseModel
from offshore_dl.training.experiment import NormalizedSubset
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_preprocessing_support import (
    DATASETS,
    MODULE_NAMES,
    config,
    invoke_preprocessor,
    output_path,
)
from tests.forecasting_target_scale_support import (
    RAW_TARGET,
    SOURCE_COMMIT,
    dataset_sample,
    target_config,
)

LOG_ENABLED_DATASETS: Final = frozenset({"spe_berg", "volve", "inner_mongolia"})


@final
class _PhysicalTargetLossModel(BaseModel):
    def __init__(self) -> None:
        super().__init__(task="forecasting", n_vars=1)
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.bias = nn.Parameter(torch.tensor(-1.0))

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, -1, :1] * self.scale + self.bias


def test_base_model_training_step_uses_raw_physical_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: finite physical targets including positive, zero, and negative values.
    model = _PhysicalTargetLossModel()
    features = torch.tensor([[[2.0]], [[4.0]], [[-2.0]]])
    raw_targets = torch.tensor([[2.0], [0.0], [-4.0]])
    raw_targets_before = raw_targets.clone()

    def fail_target_transform(*_args: object, **_kwargs: object) -> torch.Tensor:
        raise AssertionError("raw physical targets must not use a log/inverse path")

    monkeypatch.setattr(torch, "log1p", fail_target_transform)
    monkeypatch.setattr(torch, "expm1", fail_target_transform)

    # When: the concrete model invokes the inherited BaseModel.training_step.
    loss = model.training_step((features, raw_targets, {}))
    loss.backward()

    # Then: MSE is the independently calculated raw-target value and remains differentiable.
    expected_mse = ((0.0 - 2.0) ** 2 + (1.0 - 0.0) ** 2 + (-2.0 - -4.0) ** 2) / 3.0
    assert loss.item() == pytest.approx(expected_mse)
    assert loss.requires_grad
    assert model.scale.grad is not None
    assert model.bias.grad is not None
    assert model.scale.grad.item() != 0.0
    assert model.bias.grad.item() != 0.0
    torch.testing.assert_close(raw_targets, raw_targets_before)


def test_raw_target_observation_count_requires_finite_values() -> None:
    # Given: raw physical values including valid sentinels and nonfinite gaps.
    raw = np.asarray([2.0, 0.0, -3.0, np.nan, np.inf, -np.inf])
    frame = pd.DataFrame({"physical_target": raw.copy()})

    # When: the immutable raw-target boundary captures the series.
    snapshot = snapshot_raw_target(frame, "physical_target")

    # Then: finite zero/negative values count, while NaN and infinities do not.
    np.testing.assert_array_equal(snapshot.values.to_numpy(), raw)
    assert snapshot.observation_count == 3


@pytest.mark.parametrize("dataset", DATASETS)
def test_checked_in_target_policy_proves_raw_and_log_feature_separation(
    configs_dir: Path,
    tmp_path: Path,
    dataset: DatasetName,
) -> None:
    # Given: the checked-in approved preprocessing policy.
    cfg = config(configs_dir, dataset, tmp_path)

    # When: the shared contract parses the target-scale decision.
    policy = validate_preprocessing_config(cfg).forecasting_policy
    assert policy is not None
    target = str(cfg.data.target_column)

    # Then: no raw target aliases a legacy or optional transformed feature.
    assert target not in policy.legacy_log_columns
    assert policy.separate_log1p_enabled is (dataset in LOG_ENABLED_DATASETS)
    if policy.separate_log1p_enabled:
        assert policy.separate_log1p_source == target
        assert policy.separate_log1p_output == f"{target}__log1p"


@pytest.mark.parametrize("dataset", DATASETS)
def test_preprocessors_preserve_raw_target_and_derive_nonaliasing_log_input(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
) -> None:
    # Given: positive, zero, and negative physical targets with log input enabled.
    cfg = target_config(configs_dir, dataset, tmp_path / dataset)
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", SOURCE_COMMIT)

    # When: the real dataset preprocessor writes a temporary parquet and manifest.
    _ = invoke_preprocessor(dataset, cfg)
    frame = pd.read_parquet(output_path(tmp_path / dataset, dataset))
    manifest = json.loads(
        (tmp_path / dataset / "processed" / "preprocessing_manifest.json").read_bytes()
    )

    # Then: target bytes are unchanged and clipping affects only the copied input.
    target = str(cfg.data.target_column)
    log_feature = f"{target}__log1p"
    assert frame[target].to_numpy(dtype=np.float64).tobytes() == RAW_TARGET.tobytes()
    np.testing.assert_array_equal(
        frame[log_feature].to_numpy(dtype=np.float64),
        np.log1p(np.maximum(RAW_TARGET.copy(), 0.0)),
    )
    raw_before = frame[target].to_numpy(copy=True)
    log_before = frame[log_feature].to_numpy(copy=True)
    log_probe = frame.copy()
    log_probe.iloc[0, log_probe.columns.get_loc(log_feature)] = -999.0
    np.testing.assert_array_equal(log_probe[target].to_numpy(), raw_before)
    raw_probe = frame.copy()
    raw_probe.iloc[0, raw_probe.columns.get_loc(target)] = -999.0
    np.testing.assert_array_equal(raw_probe[log_feature].to_numpy(), log_before)
    assert frame["is_shutdown"].tolist() == [False, False, True, False]
    shutdown_parameters = manifest["transform_parameters"]["shutdown"]
    assert shutdown_parameters["emitted_mask"] == "is_shutdown"
    assert shutdown_parameters["emitted_mask"] in frame.columns
    assert "shutdown_mask" not in frame.columns
    assert manifest["target_unit"] == cfg.data.preprocessing_contract.target.unit
    assert manifest["target_scale"]["raw_target_preserved"] is True
    assert manifest["target_scale"]["log1p_feature"]["formula"] == "log1p(max(raw,0))"
    assert manifest["target_scale"]["log1p_feature"]["clipping_count"] == 1
    assert manifest["target_observation_count"] == 4
    features, targets, columns = dataset_sample(dataset, cfg)
    np.testing.assert_array_equal(
        targets.numpy(),
        np.asarray([0.0, 0.0, -3.0], dtype=np.float32),
    )
    assert features[0, columns.index(log_feature)] == pytest.approx(np.log1p(2.0))


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize(
    ("mutation", "expected_field"),
    (
        ("legacy_target_alias", "legacy_in_place_log.columns"),
        ("source_not_target", "separate_log1p_feature.source_column"),
        ("raw_output_alias", "separate_log1p_feature.output_column"),
        ("non_exact_name", "separate_log1p_feature.output_column"),
    ),
)
def test_target_scale_aliases_fail_before_reader_or_output(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
    mutation: str,
    expected_field: str,
) -> None:
    # Given: a malformed target/log policy and instrumented raw readers.
    cfg = config(configs_dir, dataset, tmp_path)
    target = str(cfg.data.target_column)
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.legacy_in_place_log.columns",
        [target] if mutation == "legacy_target_alias" else [],
    )
    source = "different_source" if mutation == "source_not_target" else target
    output = {
        "raw_output_alias": target,
        "non_exact_name": f"{target}_log1p",
    }.get(mutation, f"{source}__log1p")
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.separate_log1p_feature",
        {
            "enabled": mutation != "legacy_target_alias",
            "source_column": None if mutation == "legacy_target_alias" else source,
            "output_column": None if mutation == "legacy_target_alias" else output,
            "epsilon": 1.0e-8,
        },
    )
    reader_calls: list[str] = []

    def tracked_reader(*_args: object, **_kwargs: object) -> None:
        reader_calls.append("called")
        raise AssertionError("reader must not run for malformed target policy")

    module_name = MODULE_NAMES[dataset]
    monkeypatch.setattr(f"{module_name}.pd.read_csv", tracked_reader)
    monkeypatch.setattr(f"{module_name}.pd.read_excel", tracked_reader)

    # When/Then: policy rejection precedes raw reads and output creation.
    with pytest.raises(PreprocessingContractError) as caught:
        _ = invoke_preprocessor(dataset, cfg)
    assert caught.value.field == expected_field
    assert reader_calls == []
    assert not (tmp_path / "processed").exists()


def test_forecasting_loss_and_metrics_stay_on_raw_scale() -> None:
    # Given: feature normalization statistics and raw physical targets.
    class RawDataset:
        def __len__(self) -> int:
            return 1

        def __getitem__(
            self,
            index: int,
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
            assert index == 0
            return (
                torch.tensor([[10.0], [20.0]]),
                torch.tensor([2.0, 0.0, -3.0]),
                {"target_start": 0},
            )

    subset = NormalizedSubset(
        RawDataset(),
        [0],
        torch.tensor([15.0]),
        torch.tensor([5.0]),
    )

    # When: the training subset and metric registry consume the targets.
    _features, loss_target, _metadata = subset[0]
    predictions = np.asarray([1.0, 0.0, -2.0])
    targets = loss_target.numpy()
    metrics = MetricRegistry.compute(
        "forecasting",
        predictions,
        targets,
        seasonal_period=1,
        order=np.arange(3),
    )

    # Then: loss/metrics use raw values and no target inverse route remains.
    np.testing.assert_array_equal(targets, np.asarray([2.0, 0.0, -3.0]))
    assert metrics["mae"] == pytest.approx(mean_absolute_error(targets, predictions))
    assert metrics["rmse"] == pytest.approx(
        np.sqrt(mean_squared_error(targets, predictions))
    )
    assert metrics["r2"] == pytest.approx(r2_score(targets, predictions))
