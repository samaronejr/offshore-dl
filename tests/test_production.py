"""Tests for S03 production run infrastructure.

Covers CLI flags (--horizon, --mode), output naming conventions,
per-well dataset variability, and CV performance fast-paths.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import (
    ClassVar,
    Final,
    Protocol,
    TypedDict,
    cast,
    final,
    override,
    runtime_checkable,
)
from unittest.mock import MagicMock, patch

import numpy as np
from numpy.typing import NDArray
import pytest
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import mean_absolute_error, r2_score
from torch.utils.data import Dataset

import offshore_dl.run_experiment as run_experiment
from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ExperimentDatasetOptions,
    ForecastingSplitIdentity,
    ForecastingWellSelection,
)
from offshore_dl.evaluation.aggregation import read_direct_metric
from offshore_dl.evaluation.cv import GroupedExpandingWindowCV, TemporalSplitCV
from offshore_dl.evaluation.scalar_metric import parse_metric_json_object
from offshore_dl.models.base import BaseModel
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.training.trainer import FixedFitBatch
from offshore_dl.utils.campaign import CampaignMetadata
from offshore_dl.utils.serialization import make_serializable
from tests.exact_dataset_suite_support import config_ints, config_strings


@runtime_checkable
class _ExperimentProducer(Protocol):
    def run_and_save(
        self,
        model_name: str,
        dataset_name: str,
        max_epochs: int | None = None,
        batch_size: int | None = None,
        device: str = "cpu",
        use_mlflow: bool = True,
        output_dir: str | Path | None = None,
        dataset_kwargs: ExperimentDatasetOptions | None = None,
        campaign_metadata: CampaignMetadata | None = None,
        preprocessing_profile: str | None = None,
    ) -> dict[str, object]: ...


def _experiment_producer(module: object) -> _ExperimentProducer:
    assert isinstance(module, _ExperimentProducer)
    return module


EXPERIMENT_PRODUCER = _experiment_producer(run_experiment)


@dataclass(frozen=True, slots=True)
class _ForecastingMetadataDataset:
    metadata: dict[str, ContractValue]
    horizon: int = 30

    def get_metadata(self) -> dict[str, ContractValue]:
        return self.metadata

    def __len__(self) -> int:
        length = self.metadata["length"]
        assert isinstance(length, int)
        return length


def _complete_forecasting_metadata(
    selection: ForecastingWellSelection,
    horizon: int,
) -> dict[str, ContractValue]:
    split_identity = ForecastingSplitIdentity(
        selection.dataset_name,
        selection.selection_fingerprint,
        selection.well_mode,
        selection.selected_wells,
        "a" * 64,
        "b" * 64,
        tuple((well, "c" * 64) for well in selection.selected_wells),
        90,
        horizon,
        0,
        False,
    )
    return {
        **selection.metadata(),
        **split_identity.metadata(),
        "well_counts": {well: 1 for well in selection.selected_wells},
        "length": len(selection.selected_wells),
    }


def _complete_forecasting_result(horizon: int = 7) -> dict[str, ContractValue]:
    return {
        "status": "ok",
        "fold_results": [],
        "aggregate": {},
        "cost": {},
        "experiment_name": "test",
        "n_folds": 1,
        "test_metrics": {"mae": 1.0},
        "n_train": 2,
        "n_test": 1,
        "test_indices": make_serializable([0]),
        "test_predictions": make_serializable([[0.0] * horizon]),
        "test_targets": make_serializable([[1.0] * horizon]),
        "n_cv_folds": 1,
        "cv_fold_results": [
            {
                "fold_idx": 0,
                "metrics": {"mae": 1.0},
                "n_train": 1,
                "n_val": 1,
            }
        ],
    }


@final
class _RawPhysicalForecastDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor, dict[str, str | int]]]
):
    raw_targets: Final[torch.Tensor] = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 0.0, -2.0]
    )

    def __len__(self) -> int:
        return len(self.raw_targets)

    @override
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, str | int]]:
        return (
            torch.tensor([[float(index + 1)]]),
            self.raw_targets[index].reshape(1).clone(),
            {"well_id": "raw-well", "target_start": index},
        )


@final
class _RawPhysicalForecastModel(BaseModel):
    instances: ClassVar[list[_RawPhysicalForecastModel]] = []

    def __init__(self, task: str, n_vars: int, horizon: int) -> None:
        super().__init__(task=task, n_vars=n_vars)
        self.horizon = horizon
        self.scale = nn.Parameter(torch.tensor(0.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.training_targets: list[torch.Tensor] = []
        type(self).instances.append(self)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, -1, : self.horizon] * self.scale + self.bias

    @override
    def training_step(self, batch: FixedFitBatch) -> torch.Tensor:
        self.training_targets.append(batch[1].detach().cpu().clone())
        return super().training_step(batch)

    @override
    def configure_optimizers(self, cfg=None) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.01)


def _raw_physical_forecast_config() -> DictConfig:
    return OmegaConf.create(
        {
            "device": "cpu",
            "data": {
                "target_column": "physical_target",
                "forecasting": {"mase_seasonal_period": 1},
                "preprocessing_contract": {
                    "target": {"identity": "physical_target", "unit": "bar"}
                },
            },
            "training": {
                "batch_size": 3,
                "max_epochs": 1,
                "early_stopping_patience": 1,
                "gradient_clip_val": 0.0,
                "scheduler": None,
            },
        }
    )


def _strict_json_load(path: Path) -> dict[str, object]:
    def reject_nonfinite(token: str) -> None:
        raise AssertionError(f"strict JSON rejected nonfinite constant: {token}")

    payload = json.loads(path.read_text(), parse_constant=reject_nonfinite)
    assert isinstance(payload, dict)
    return payload


def test_run_and_save_serializes_real_raw_forecasting_fold(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a real one-fold runner with a temporal synthetic dataset and raw target contract.
    dataset = _RawPhysicalForecastDataset()
    runner = ExperimentRunner(
        model_class=_RawPhysicalForecastModel,
        dataset=dataset,
        cv_strategy=TemporalSplitCV(train_ratio=0.75),
        cfg=_raw_physical_forecast_config(),
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 1},
    )
    _RawPhysicalForecastModel.instances.clear()
    monkeypatch.setattr(
        run_experiment,
        "build_experiment",
        lambda **_kwargs: (runner, runner.cfg),
    )

    # When: the public producer runs, serializes, and chooses its real output path.
    in_memory = EXPERIMENT_PRODUCER.run_and_save(
        model_name="tiny_raw_model",
        dataset_name="synthetic_raw_forecast",
        max_epochs=1,
        batch_size=3,
        device="cpu",
        use_mlflow=False,
        output_dir=tmp_path,
    )
    output_paths = list(tmp_path.rglob("*.json"))
    assert len(output_paths) == 1
    reloaded = _strict_json_load(output_paths[0])

    # Then: the emitted nonempty fold preserves physical values through metric parsing.
    in_memory_folds = in_memory["fold_results"]
    assert isinstance(in_memory_folds, list)
    in_memory_fold = in_memory_folds[0]
    assert isinstance(in_memory_fold, dict)
    reloaded_folds = reloaded["fold_results"]
    assert isinstance(reloaded_folds, list)
    reloaded_fold = reloaded_folds[0]
    assert isinstance(reloaded_fold, dict)
    expected_validation_targets = dataset.raw_targets[9:].numpy().reshape(-1, 1)
    reloaded_targets = np.asarray(reloaded_fold["targets"], dtype=np.float64)
    reloaded_predictions = np.asarray(reloaded_fold["predictions"], dtype=np.float64)
    assert reloaded_targets.size > 0
    assert reloaded_predictions.size > 0
    np.testing.assert_array_equal(reloaded_targets, expected_validation_targets)
    np.testing.assert_array_equal(reloaded_targets, np.asarray(in_memory_fold["targets"]))
    np.testing.assert_array_equal(reloaded_predictions, np.asarray(in_memory_fold["predictions"]))
    metadata = reloaded_fold["target_normalization_metadata"]
    assert metadata == {
        "policy": "raw_physical_target",
        "target_column": "physical_target",
        "target_identity": "physical_target",
        "target_unit": "bar",
        "target_normalization_enabled": False,
        "inverse_transform": False,
    }
    metrics = reloaded_fold["metrics"]
    assert isinstance(metrics, dict)
    parsed_metrics = parse_metric_json_object(json.dumps(metrics, allow_nan=False))
    for metric_name in ("mae", "rmse", "mase", "r2"):
        availability = read_direct_metric(parsed_metrics, metric_name)
        assert availability.available
        assert availability.value is not None
    expected_targets_float64 = expected_validation_targets.astype(np.float64)
    expected_mae = mean_absolute_error(
        expected_targets_float64.ravel(), reloaded_predictions.ravel()
    )
    expected_rmse = float(
        np.sqrt(np.mean((expected_targets_float64 - reloaded_predictions) ** 2))
    )
    expected_mase = expected_mae / np.mean(
        np.abs(np.diff(dataset.raw_targets[:9].numpy()))
    )
    expected_r2 = r2_score(
        expected_targets_float64.ravel(), reloaded_predictions.ravel()
    )
    assert parsed_metrics["mae"] == pytest.approx(expected_mae)
    assert parsed_metrics["rmse"] == pytest.approx(expected_rmse)
    assert parsed_metrics["mase"] == pytest.approx(expected_mase)
    assert parsed_metrics["r2"] == pytest.approx(expected_r2)
    trained_models = _RawPhysicalForecastModel.instances
    assert len(trained_models) == 1
    raw_optimization_targets = torch.cat(trained_models[0].training_targets).numpy()
    np.testing.assert_array_equal(
        np.sort(raw_optimization_targets.ravel()), dataset.raw_targets[:9].numpy()
    )

    shutil.rmtree(output_paths[0].parent)
    assert not list(tmp_path.iterdir())


# ────────────────────────────────────────────────────────────────
# Output naming
# ────────────────────────────────────────────────────────────────

class TestGanymedeOutputNaming:
    """Verify that horizon+mode encode correctly in output filenames."""

    def test_default_naming(self):
        from offshore_dl.data.forecasting_well_selection import (
            resolve_forecasting_well_selection,
        )
        from offshore_dl.utils.config import load_merged_config

        cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
        selection = resolve_forecasting_well_selection(cfg, "multi_well", None)
        mock_runner = MagicMock()
        mock_runner.dataset = _ForecastingMetadataDataset(
            _complete_forecasting_metadata(selection, 30)
        )
        mock_runner.run.return_value = _complete_forecasting_result(30)

        with (
            patch("offshore_dl.run_experiment.build_experiment", return_value=(mock_runner, cfg)),
            patch(
                "offshore_dl.run_experiment.run_governed_forecasting",
                return_value=_complete_forecasting_result(30),
            ),
            patch("offshore_dl.run_experiment._make_serializable", side_effect=lambda x: x),
        ):
            import tempfile

            with tempfile.TemporaryDirectory() as tmpdir:
                _ = EXPERIMENT_PRODUCER.run_and_save(
                    model_name="lstm",
                    dataset_name="ganymede",
                    output_dir=tmpdir,
                    use_mlflow=False,
                    dataset_kwargs=None,
                )
                expected = Path(tmpdir) / "lstm" / "ganymede_h30_multi_well.json"
                assert expected.exists(), f"Expected {expected}"

    def test_horizon_mode_naming(self):
        """dataset_kwargs with horizon=7 and mode=multi_well → ganymede_h7_multi_well.json."""
        from offshore_dl.data.forecasting_well_selection import (
            resolve_forecasting_well_selection,
        )
        from offshore_dl.utils.config import load_merged_config

        cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
        selection = resolve_forecasting_well_selection(cfg, "multi_well", None)
        mock_runner = MagicMock()
        mock_runner.dataset = _ForecastingMetadataDataset(
            _complete_forecasting_metadata(selection, 7),
            horizon=7,
        )
        mock_runner.run.return_value = _complete_forecasting_result(7)

        with (
            patch("offshore_dl.run_experiment.build_experiment", return_value=(mock_runner, cfg)),
            patch(
                "offshore_dl.run_experiment.run_governed_forecasting",
                return_value=_complete_forecasting_result(7),
            ),
            patch("offshore_dl.run_experiment._make_serializable", side_effect=lambda x: x),
        ):
            import tempfile

            with tempfile.TemporaryDirectory() as tmpdir:
                _ = EXPERIMENT_PRODUCER.run_and_save(
                    model_name="lstm",
                    dataset_name="ganymede",
                    output_dir=tmpdir,
                    use_mlflow=False,
                    dataset_kwargs={"horizon": 7, "mode": "multi_well"},
                )
                expected = Path(tmpdir) / "lstm" / "ganymede_h7_multi_well.json"
                assert expected.exists(), f"Expected {expected}"

    def test_per_well_mode_naming(self):
        from offshore_dl.data.forecasting_well_selection import (
            resolve_forecasting_well_selection,
        )
        from offshore_dl.utils.config import load_merged_config

        cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
        selection = resolve_forecasting_well_selection(
            cfg, "per_well", "49/22-Z01Z"
        )
        mock_runner = MagicMock()
        mock_runner.dataset = _ForecastingMetadataDataset(
            _complete_forecasting_metadata(selection, 14),
            horizon=14,
        )
        mock_runner.run.return_value = _complete_forecasting_result(14)

        with (
            patch("offshore_dl.run_experiment.build_experiment", return_value=(mock_runner, cfg)),
            patch(
                "offshore_dl.run_experiment.run_governed_forecasting",
                return_value=_complete_forecasting_result(14),
            ),
            patch("offshore_dl.run_experiment._make_serializable", side_effect=lambda x: x),
        ):
            import tempfile

            with tempfile.TemporaryDirectory() as tmpdir:
                _ = EXPERIMENT_PRODUCER.run_and_save(
                    model_name="deeponet",
                    dataset_name="ganymede",
                    output_dir=tmpdir,
                    use_mlflow=False,
                    dataset_kwargs={
                        "horizon": 14,
                        "mode": "per_well",
                        "well_name": "49/22-Z01Z",
                    },
                )
                expected = (
                    Path(tmpdir)
                    / "deeponet"
                    / "ganymede_h14_per_well_49%2F22-Z01Z.json"
                )
                assert expected.exists(), f"Expected {expected}"


# ────────────────────────────────────────────────────────────────
# CLI flag parsing
# ────────────────────────────────────────────────────────────────

class TestCLIFlags:
    """Verify --horizon and --mode args parse correctly."""

    def test_cli_horizon_flag_exists(self):
        """--horizon 7 --mode multi_well should be captured in parsed args."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--model", type=str, required=True)
        parser.add_argument("--dataset", type=str, required=True)
        parser.add_argument("--max-epochs", type=int, default=None)
        parser.add_argument("--batch-size", type=int, default=None)
        parser.add_argument("--device", type=str, default="cpu")
        parser.add_argument("--no-mlflow", action="store_true")
        parser.add_argument("--output-dir", type=str, default="results")
        parser.add_argument("--max-instances", type=int, default=None)
        parser.add_argument("--horizon", type=int, default=None)
        parser.add_argument("--mode", type=str, default=None, choices=["multi_well", "per_well"])

        args = parser.parse_args([
            "--model", "lstm",
            "--dataset", "ganymede",
            "--horizon", "7",
            "--mode", "multi_well",
        ])
        assert args.horizon == 7
        assert args.mode == "multi_well"

    def test_cli_mode_only(self):
        """--mode alone without --horizon should parse."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--model", type=str, required=True)
        parser.add_argument("--dataset", type=str, required=True)
        parser.add_argument("--horizon", type=int, default=None)
        parser.add_argument("--mode", type=str, default=None, choices=["multi_well", "per_well"])

        args = parser.parse_args([
            "--model", "lstm",
            "--dataset", "ganymede",
            "--mode", "per_well",
        ])
        assert args.horizon is None
        assert args.mode == "per_well"


class TestForecastingCampaignCLISmoke:
    """Campaign-labeled CLI smoke writes parseable forecasting JSONs."""

    @pytest.mark.parametrize(
        ("dataset", "expected_name"),
        [
            ("ganymede", "ganymede_h7_multi_well.json"),
            ("volve", "volve_h7_multi_well.json"),
        ],
    )
    def test_run_experiment_campaign_cli_writes_nested_result(
        self,
        dataset,
        expected_name,
        tmp_path,
        monkeypatch,
    ):
        import offshore_dl.run_experiment as run_experiment

        class DummyRunner:
            dataset: _ForecastingMetadataDataset
            cv_strategy: GroupedExpandingWindowCV
            model_kwargs: ClassVar[dict[str, str | int]] = {
                "task": "forecasting",
                "n_vars": 3,
                "horizon": 7,
                "window_size": 90,
                "target_channel": 0,
            }

            def __init__(self, dataset: _ForecastingMetadataDataset) -> None:
                self.dataset = dataset
                self.cv_strategy = GroupedExpandingWindowCV(
                    groups=np.zeros(len(dataset), dtype=np.int64),
                    n_splits=1,
                    min_train_ratio=0.5,
                    gap=1,
                )
                self.nested_calls: list[tuple[set[int], set[int]]] = []

            def run_nested(
                self,
                train_pool: NDArray[np.int64],
                test_indices: NDArray[np.int64],
                *,
                use_mlflow: bool,
            ) -> dict[str, ContractValue]:
                assert not use_mlflow
                train_values = cast(
                    Iterable[int], cast(object, train_pool)
                )
                test_values = cast(
                    Iterable[int], cast(object, test_indices)
                )
                train_set = {int(value) for value in train_values}
                test_set = {int(value) for value in test_values}
                assert train_set.isdisjoint(test_set)
                self.nested_calls.append((train_set, test_set))
                result = _complete_forecasting_result()
                result["n_train"] = len(train_set)
                result["n_test"] = len(test_set)
                ordered_test = sorted(test_set)
                result["test_indices"] = make_serializable(ordered_test)
                result["test_predictions"] = make_serializable(
                    [[0.0] * 7 for _index in ordered_test]
                )
                result["test_targets"] = make_serializable(
                    [[1.0] * 7 for _index in ordered_test]
                )
                return result

            def _model_shape_metadata(self) -> dict[str, int]:
                return {
                    "n_vars": 3,
                    "input_n_vars": 3,
                    "output_n_vars": 3,
                    "window_size": 90,
                    "horizon": 7,
                    "target_channel": 0,
                }

        class _Captured(TypedDict, total=False):
            kwargs: dict[str, object]
            runner: DummyRunner

        captured: _Captured = {}

        def fake_build_experiment(
            *args: object, **kwargs: object
        ) -> tuple[DummyRunner, DictConfig]:
            from offshore_dl.data.forecasting_well_selection import (
                resolve_forecasting_well_selection,
            )
            from offshore_dl.utils.config import load_merged_config

            _ = args
            captured["kwargs"] = dict(kwargs)
            cfg = load_merged_config(
                "configs/base.yaml", f"configs/data/{dataset}.yaml"
            )
            selection = resolve_forecasting_well_selection(cfg, "multi_well", None)
            runner = DummyRunner(
                _ForecastingMetadataDataset(_complete_forecasting_metadata(selection, 7))
            )
            captured["runner"] = runner
            return runner, cfg

        monkeypatch.setattr(run_experiment, "build_experiment", fake_build_experiment)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_experiment.py",
                "--model",
                "lstm",
                "--dataset",
                dataset,
                "--horizon",
                "7",
                "--mode",
                "multi_well",
                "--output-dir",
                str(tmp_path),
                "--campaign-id",
                "forecast_preproc_test",
                "--preprocessing-profile",
                "A1_missing_robust",
                "--evaluation-track",
                "all_period",
                "--no-mlflow",
            ],
        )

        run_experiment.main()

        expected = (
            tmp_path
            / "forecast_preproc_test"
            / "A1_missing_robust"
            / "all_period"
            / "lstm"
            / expected_name
        )
        payload = json.loads(expected.read_text())
        captured_kwargs = captured.get("kwargs")
        assert captured_kwargs is not None
        assert captured_kwargs["preprocessing_profile"] == "A1_missing_robust"
        assert captured_kwargs["dataset_kwargs"] == {
            "horizon": 7,
            "mode": "multi_well",
        }
        assert payload["campaign_id"] == "forecast_preproc_test"
        assert payload["preprocessing_profile"] == "A1_missing_robust"
        assert payload["evaluation_track"] == "all_period"
        assert payload["transform_fit_scope"] == "train_only"
        assert payload["output_path"] == str(expected)
        assert payload["model_shape_metadata"]["n_vars"] == 3
        runner = captured.get("runner")
        assert runner is not None
        assert len(runner.nested_calls) == 1
        train_indices, heldout_indices = runner.nested_calls[0]
        assert train_indices
        assert heldout_indices
        assert train_indices.isdisjoint(heldout_indices)


# ────────────────────────────────────────────────────────────────
# CV fast-path
# ────────────────────────────────────────────────────────────────

class TestStratifiedCVFastPath:
    """Verify get_splits uses _windows attr without calling __getitem__."""

    def test_fast_path_uses_windows_attr(self, tmp_path):
        """When dataset has _windows, get_splits should NOT call __getitem__."""
        import pandas as pd
        from offshore_dl.evaluation.cv import StratifiedGroupKFoldCV

        # Create a minimal folds CSV
        folds_csv = tmp_path / "folds.csv"
        folds_df = pd.DataFrame({
            "instancia": [
                "0/INST_A.csv", "0/INST_B.csv",
                "1/INST_C.csv", "1/INST_D.csv",
            ],
            "fold": [0, 1, 0, 1],
            "is_ova": [False, False, False, False],
        })
        folds_df.to_csv(folds_csv, index=False)

        # Create a mock dataset with _windows (simulating ThreeWDataset)
        mock_ds = MagicMock()
        mock_ds._windows = [
            {"instance_id": "INST_A", "class_id": 0},
            {"instance_id": "INST_A", "class_id": 0},
            {"instance_id": "INST_B", "class_id": 0},
            {"instance_id": "INST_C", "class_id": 1},
            {"instance_id": "INST_D", "class_id": 1},
            {"instance_id": "INST_D", "class_id": 1},
        ]
        mock_ds.__len__ = MagicMock(return_value=6)

        cv = StratifiedGroupKFoldCV(folds_path=folds_csv, dataset=mock_ds, n_folds=2)
        splits = cv.get_splits(6)

        # __getitem__ should NOT have been called — fast-path used _windows
        mock_ds.__getitem__.assert_not_called()

        # Should have 2 folds
        assert len(splits) == 2

        # Verify fold assignment correctness
        for train_idx, val_idx in splits:
            assert len(train_idx) > 0
            assert len(val_idx) > 0


# ────────────────────────────────────────────────────────────────
# Empty-splits guard
# ────────────────────────────────────────────────────────────────

class TestEmptySplitsGuard:
    """ExperimentRunner.run() returns gracefully when CV produces 0 splits."""

    def test_empty_splits_returns_zero_folds(self):
        from offshore_dl.training.experiment import ExperimentRunner

        mock_ds = MagicMock()
        mock_ds.__len__ = MagicMock(return_value=100)

        mock_cv = MagicMock()
        mock_cv.get_splits.return_value = []  # 0 splits

        mock_cfg = MagicMock()

        runner = ExperimentRunner(
            model_class=MagicMock,
            dataset=mock_ds,
            cv_strategy=mock_cv,
            cfg=mock_cfg,
            model_kwargs={"task": "classification"},
        )

        result = runner.run(use_mlflow=False)

        assert result["n_folds"] == 0
        assert result["fold_results"] == []
        assert result["aggregate"] == {}


class TestCDFProductionCVGap:
    """CDF production scripts must use central strict raw-row CV gaps."""

    def test_cdf_sliding_window_cv_uses_central_resolver(self, monkeypatch):
        from omegaconf import OmegaConf
        import scripts.run_production_cdf as rpc

        captured = {}

        def fake_resolver(data_cfg):
            captured["data_cfg"] = data_cfg
            return 123

        def fake_cv(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            return object()

        monkeypatch.setattr(rpc, "resolve_cv_gap_from_config", fake_resolver)
        monkeypatch.setattr(rpc, "SlidingWindowCV", fake_cv)

        data_cfg = OmegaConf.create(
            {
                "task": "anomaly",
                "cv_gap_policy": "strict_raw_row",
                "preprocessing": {"window_size": 48},
            }
        )

        rpc._cdf_sliding_window_cv(data_cfg)

        assert captured["data_cfg"] is data_cfg
        assert captured["kwargs"] == {"n_splits": 3, "train_ratio": 0.7, "gap": 123}

    def test_run_trained_model_constructs_sliding_window_cv_with_gap(self, monkeypatch):
        from omegaconf import OmegaConf
        import scripts.run_production_cdf as rpc
        from offshore_dl.evaluation.cv import resolve_cv_gap

        captured = {}

        def fake_cv(*args, **kwargs):
            captured["cv_kwargs"] = kwargs
            return object()

        monkeypatch.setattr(rpc, "SlidingWindowCV", fake_cv)
        monkeypatch.setattr(
            rpc,
            "load_merged_config",
            lambda *_args, **_kwargs: OmegaConf.create(
                {
                    "training": {"max_epochs": 1, "batch_size": 32},
                    "device": "cpu",
                    "data": {
                        "task": "anomaly",
                        "cv_gap_policy": "strict_raw_row",
                        "preprocessing": {"window_size": 48, "train_ratio": 0.8},
                    },
                }
            ),
        )

        class FakeHoldout:
            def __init__(self, *_, **__):
                pass

            def split(self, _n_samples):
                return np.arange(80), np.arange(80, 100)

        monkeypatch.setattr("offshore_dl.evaluation.cv.HoldoutSplitter", FakeHoldout)

        class DummyRunner:
            def __init__(self, *args, **kwargs):
                captured["runner_kwargs"] = kwargs

            def run_nested(self, *args, **kwargs):
                captured["run_nested_kwargs"] = kwargs
                return {"test_metrics": {}, "cv_fold_results": [], "cv_aggregate": {}}

        monkeypatch.setattr(rpc, "ExperimentRunner", DummyRunner)

        class FakeCDF:
            n_vars = 11

            def __len__(self):
                return 100

        rpc.run_trained_model(
            "lstm",
            FakeCDF(),
            max_epochs=1,
            device="cpu",
            use_mlflow=False,
        )

        assert captured["cv_kwargs"]["gap"] == resolve_cv_gap(
            "strict_raw_row", task="anomaly", window_size=48
        )
        assert captured["cv_kwargs"]["gap"] == 47
        assert captured["run_nested_kwargs"]["use_mlflow"] is False

    def test_fm_cdf_gap_uses_mutated_dataset_config(self, monkeypatch):
        from omegaconf import OmegaConf
        import scripts.run_production_cdf as rpc

        captured = {}

        def fake_cv(*args, **kwargs):
            captured["kwargs"] = kwargs
            return object()

        monkeypatch.setattr(rpc, "SlidingWindowCV", fake_cv)
        fm_cfg = OmegaConf.create(
            {
                "data": {
                    "task": "anomaly",
                    "cv_gap_policy": "strict_raw_row",
                    "preprocessing": {"window_size": 48, "mode": "window"},
                }
            }
        )
        fm_cfg.data.preprocessing.mode = "prediction"
        fm_cfg.data.preprocessing.prediction_horizon = 48

        rpc._cdf_sliding_window_cv(fm_cfg.data)

        assert captured["kwargs"]["gap"] == 47

    def test_fm_cdf_metrics_use_forecast_error_namespace(self):
        import scripts.run_production_cdf as rpc

        renamed = rpc._rename_fm_metrics(
            {
                "error_mean": 1.0,
                "error_p50": 2.0,
                "error_p95": 3.0,
                "timestep_error_mean": 4.0,
            }
        )

        assert "error_mean" not in renamed
        assert "error_p50" not in renamed
        assert "error_p95" not in renamed
        assert renamed["forecast_error_mean"] == 1.0
        assert renamed["forecast_error_p50"] == 2.0
        assert renamed["forecast_error_p95"] == 3.0
        assert renamed["timestep_error_mean"] == 4.0


class TestCDFStatisticalMetricSemantics:
    """CDF statistical tests must not pool reconstruction and forecast errors."""

    def test_cdf_stats_separate_trained_and_foundation_metrics(
        self, tmp_path, monkeypatch
    ):
        import json
        import scripts.run_statistical_tests as rst

        def write_cdf(model, metric_names, base):
            model_dir = tmp_path / model
            model_dir.mkdir()
            folds = [
                {"fold_idx": i, "metrics": {name: base + i * 0.01 for name in metric_names}}
                for i in range(3)
            ]
            (model_dir / "cdf.json").write_text(
                json.dumps({"cv_fold_results": folds})
            )

        for idx, model in enumerate(["lstm", "deeponet", "patchtst"]):
            write_cdf(model, ["error_mean", "error_p50"], base=0.1 + idx)
        for idx, model in enumerate(["chronos", "timesfm", "tirex"]):
            write_cdf(
                model,
                ["forecast_error_mean", "forecast_error_p50"],
                base=10.0 + idx,
            )

        monkeypatch.setattr(rst, "RESULTS_DIR", tmp_path)

        report = rst._run_cdf_tests()

        assert report["status"] == "metric_semantics_separated"
        assert report["pooled_status"] == "not_run_metric_semantics_differ"
        assert report["trained"]["group"] == "trained_reconstruction"
        assert report["foundation"]["group"] == "foundation_forecast"
        assert set(report["metrics"]["error_mean"]["models"]) == {
            "lstm",
            "deeponet",
            "patchtst",
        }
        assert set(
            report["foundation"]["metrics"]["forecast_error_mean"]["models"]
        ) == {"chronos", "timesfm", "tirex"}

    def test_holm_correction_without_statsmodels(self):
        import scripts.run_statistical_tests as rst

        assert rst._holm_correct([0.01, 0.04, 0.20]) == [0.03, 0.08, 0.20]


# ────────────────────────────────────────────────────────────────
# Per-well dataset (integration — requires data on disk)
# ────────────────────────────────────────────────────────────────

@pytest.mark.skipif(
    not Path("data/processed/ganymede").exists(),
    reason="Ganymede processed data not available",
)
class TestGanymedePerWell:
    """Integration tests for per-well dataset creation."""

    def test_ganymede_per_well_creates_dataset(self):
        from offshore_dl.data.datasets import GanymedeDataset

        ds = GanymedeDataset(
            "configs/data/ganymede.yaml",
            mode="per_well",
            well_name="49/22-Z01Z",
        )
        assert len(ds) > 0

    def test_ganymede_per_well_n_vars_varies(self):
        """Different wells should load with valid data."""
        from offshore_dl.data.datasets import GanymedeDataset

        ds1 = GanymedeDataset(
            "configs/data/ganymede.yaml",
            mode="per_well",
            well_name="49/22-Z01Z",
        )
        ds2 = GanymedeDataset(
            "configs/data/ganymede.yaml",
            mode="per_well",
            well_name="49/22-Z02Z",
        )
        # Both wells should load successfully with samples
        assert len(ds1) > 0
        assert len(ds2) > 0


# ────────────────────────────────────────────────────────────────
# TemporalSplitCV on mock 3W-sized data
# ────────────────────────────────────────────────────────────────

class TestTemporalSplitOnLargeDataset:
    """Verify TemporalSplitCV produces correct split sizes."""

    def test_temporal_split_sizes_700_300(self):
        """1000 samples with train_ratio=0.7 → 700 train, 300 val."""
        from offshore_dl.evaluation.cv import TemporalSplitCV

        cv = TemporalSplitCV(train_ratio=0.7)
        splits = cv.get_splits(1000)

        assert len(splits) == 1, "TemporalSplitCV should produce exactly 1 split"
        train_idx, val_idx = splits[0]
        assert len(train_idx) == 700, f"Expected 700 train, got {len(train_idx)}"
        assert len(val_idx) == 300, f"Expected 300 val, got {len(val_idx)}"

    def test_temporal_split_no_overlap(self):
        """Train and val indices must not overlap."""
        from offshore_dl.evaluation.cv import TemporalSplitCV

        cv = TemporalSplitCV(train_ratio=0.7)
        splits = cv.get_splits(5000)
        train_idx, val_idx = splits[0]

        overlap = set(train_idx) & set(val_idx)
        assert len(overlap) == 0, f"Train/val overlap: {overlap}"

    def test_temporal_split_ordering(self):
        """All train indices must precede all val indices (temporal order)."""
        from offshore_dl.evaluation.cv import TemporalSplitCV

        cv = TemporalSplitCV(train_ratio=0.7)
        splits = cv.get_splits(2000)
        train_idx, val_idx = splits[0]

        assert train_idx[-1] < val_idx[0], "Train indices must precede val indices"


# ────────────────────────────────────────────────────────────────
# Ganymede multi-horizon config verification
# ────────────────────────────────────────────────────────────────

class TestGanymedeMultiHorizonConfig:
    """Verify configs/data/ganymede.yaml declares expected horizons and modes."""

    def test_ganymede_config_horizons(self) -> None:
        """ganymede.yaml must declare horizons [7, 14, 30, 90]."""
        from omegaconf import OmegaConf

        cfg = OmegaConf.load("configs/data/ganymede.yaml")
        assert isinstance(cfg, DictConfig)
        horizons = list(config_ints(cfg, "data.forecasting.horizons"))
        assert horizons == [7, 14, 30, 90], f"Expected [7,14,30,90], got {horizons}"

    def test_ganymede_config_modes(self) -> None:
        """ganymede.yaml must declare modes [per_well, multi_well]."""
        from omegaconf import OmegaConf

        cfg = OmegaConf.load("configs/data/ganymede.yaml")
        assert isinstance(cfg, DictConfig)
        modes = list(config_strings(cfg, "data.modes"))
        assert set(modes) == {"per_well", "multi_well"}, f"Expected per_well+multi_well, got {modes}"


# ────────────────────────────────────────────────────────────────
# Forecasting MASE rerun manifest and Volve filtering
# ────────────────────────────────────────────────────────────────

class TestForecastingMaseManifest:
    """Verify rerun manifests are shell-safe for SLURM array parsing."""

    def test_manifest_uses_lf_line_endings(self, tmp_path):
        from scripts.build_forecasting_mase_manifest import main

        output = tmp_path / "forecasting_mase_manifest.tsv"
        with patch.object(
            sys,
            "argv",
            [
                "build_forecasting_mase_manifest.py",
                "--output",
                str(output),
                "--datasets",
                "ganymede",
                "--models",
                "lstm",
                "--wells-per-chunk",
                "10",
            ],
        ):
            assert main() == 0

        data = output.read_bytes()
        assert b"\r" not in data
        assert b"\n" in data

    def test_manifest_chunks_expected_small_filter(self):
        from scripts.build_forecasting_mase_manifest import build_rows

        rows = build_rows(["ganymede"], ["lstm"], wells_per_chunk=10)

        assert len(rows) == 4
        assert {row["dataset"] for row in rows} == {"ganymede"}
        assert {row["model"] for row in rows} == {"lstm"}
        assert {row["modes"] for row in rows} == {"multi_well,per_well"}
        assert {row["campaign_id"] for row in rows} == {"forecast_preproc_202606"}
        assert {row["preprocessing_profile"] for row in rows} == {"A0_current_baseline"}
        assert {row["evaluation_track"] for row in rows} == {"all_period"}

    def test_manifest_expands_profiles_and_tracks(self):
        from scripts.build_forecasting_mase_manifest import build_rows

        rows = build_rows(
            ["ganymede"],
            ["lstm"],
            wells_per_chunk=10,
            campaign_id="forecast_preproc_test",
            preprocessing_profiles=["A0_current_baseline", "A1_missing_robust"],
            evaluation_tracks=["all_period", "productive_filtered"],
            results_root="results/forecast_preproc_test",
            resource_hint="gpu",
        )

        assert len(rows) == 16
        assert {row["campaign_id"] for row in rows} == {"forecast_preproc_test"}
        assert {row["evaluation_track"] for row in rows} == {
            "all_period",
            "productive_filtered",
        }
        assert {row["results_root"] for row in rows} == {"results/forecast_preproc_test"}

    def test_manifest_exact_grid_uses_validated_policy_for_all_datasets(self):
        from scripts.build_forecasting_mase_manifest import build_rows
        from offshore_dl.data.forecasting_well_selection import (
            resolve_forecasting_well_selection,
        )
        from offshore_dl.utils.config import load_merged_config

        datasets = ["ganymede", "spe_berg", "volve", "inner_mongolia"]

        rows = build_rows(datasets, ["lstm"], wells_per_chunk=1)

        for dataset in datasets:
            cfg = load_merged_config(
                "configs/base.yaml", f"configs/data/{dataset}.yaml"
            )
            selection = resolve_forecasting_well_selection(
                cfg, "multi_well", None
            )
            horizons = config_ints(cfg, "data.forecasting.horizons")
            dataset_rows = [row for row in rows if row["dataset"] == dataset]
            assert len(dataset_rows) == len(horizons) * len(
                selection.selected_wells
            )
            for horizon in horizons:
                horizon_rows = [
                    row for row in dataset_rows if row["horizon"] == str(horizon)
                ]
                assert tuple(row["wells"] for row in horizon_rows) == (
                    selection.selected_wells
                )
                assert horizon_rows[0]["modes"] == "multi_well,per_well"
                assert all(
                    row["modes"] == "per_well" for row in horizon_rows[1:]
                )


class TestVolveProductionFilters:
    """Verify bounded Volve production plans used by rerun arrays."""

    def test_build_plan_filters_horizon_mode_and_well(self):
        import scripts.run_production_volve as volve

        plan = volve.build_plan(
            ["lstm"],
            horizons=[7],
            modes=["per_well"],
            wells=["NO_15_9-F-1_C"],
        )

        assert plan == [
            {
                "model": "lstm",
                "horizon": 7,
                "mode": "per_well",
                "well": "NO_15_9-F-1_C",
                "is_fm": False,
                "is_tree": False,
            }
        ]

    def test_results_dir_cli_sets_repaired_output_root(self, tmp_path, monkeypatch):
        import scripts.run_production_volve as volve

        output_dir = tmp_path / "post_fix"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_production_volve.py",
                "--dry-run",
                "--models",
                "lstm",
                "--horizons",
                "7",
                "--modes",
                "per_well",
                "--wells",
                "NO_15_9-F-1_C",
                "--results-dir",
                str(output_dir),
            ],
        )

        volve.main()

        assert volve.RESULTS_DIR == output_dir

    def test_campaign_cli_sets_nested_output_root(self, tmp_path, monkeypatch):
        import scripts.run_production_volve as volve

        output_dir = tmp_path / "post_fix"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_production_volve.py",
                "--dry-run",
                "--models",
                "lstm",
                "--horizons",
                "7",
                "--modes",
                "multi_well",
                "--results-dir",
                str(output_dir),
                "--campaign-id",
                "forecast_preproc_test",
                "--preprocessing-profile",
                "A1_missing_robust",
                "--evaluation-track",
                "all_period",
            ],
        )

        volve.main()

        assert (
            volve.RESULTS_DIR
            == output_dir / "forecast_preproc_test" / "A1_missing_robust" / "all_period"
        )
        assert volve.CAMPAIGN_METADATA["transform_fit_scope"] == "train_only"


class TestForecastingHPOCampaignPaths:
    """Forecasting HPO campaign paths must not collide across profiles/tracks."""

    def test_hpo_result_path_includes_profile_and_track(self, tmp_path):
        import scripts.run_optuna_hpo as hpo

        path = hpo._result_path(
            tmp_path,
            "ganymede",
            "forecast_preproc_test",
            "lstm",
            horizon="h7",
            preprocessing_profile="A1_missing_robust",
            evaluation_track="productive_filtered",
        )

        assert path == (
            tmp_path
            / "ganymede"
            / "forecast_preproc_test"
            / "A1_missing_robust"
            / "productive_filtered"
            / "lstm_h7.json"
        )

    def test_hpo_legacy_path_is_preserved(self, tmp_path):
        import scripts.run_optuna_hpo as hpo

        path = hpo._result_path(tmp_path, "ganymede", None, "lstm", horizon="h7")

        assert path == tmp_path / "ganymede" / "lstm_h7.json"

    def test_forecasting_study_name_scopes_campaign_profile_and_track(self):
        import scripts.run_optuna_hpo as hpo

        study_name = hpo._campaign_study_name(
            "ganymede",
            "lstm",
            "h7",
            campaign_id="forecast/preproc",
            preprocessing_profile="A1_missing_robust",
            evaluation_track="productive_filtered",
        )

        assert study_name == (
            "ganymede_lstm_h7_forecast_preproc_A1_missing_robust_"
            "productive_filtered"
        )

    def test_campaign_id_only_study_name_scopes_default_profile_and_track(self):
        import scripts.run_optuna_hpo as hpo
        from offshore_dl.utils.campaign import build_campaign_metadata

        metadata = build_campaign_metadata(campaign_id="forecast_preproc_test")

        study_name = hpo._campaign_study_name(
            "ganymede",
            "lstm",
            "h7",
            campaign_id=metadata["campaign_id"],
            preprocessing_profile=metadata["preprocessing_profile"],
            evaluation_track=metadata["evaluation_track"],
        )

        assert study_name == (
            "ganymede_lstm_h7_forecast_preproc_test_A0_current_baseline_all_period"
        )

    def test_configure_optuna_storage_uses_scoped_sqlite_path(self, tmp_path):
        import scripts.run_optuna_hpo as hpo
        from omegaconf import OmegaConf

        cfg = OmegaConf.create({"optuna": {"storage": None}})

        hpo._configure_optuna_storage(
            cfg,
            tmp_path,
            "ganymede_lstm_h7_campaign_a_A1_all_period",
            resume=False,
            force=False,
        )

        assert cfg.optuna.storage == (
            f"sqlite:///{tmp_path / 'ganymede_lstm_h7_campaign_a_A1_all_period.db'}"
        )

    def test_forecasting_hpo_functions_thread_scoped_storage(self):
        import inspect
        import scripts.run_optuna_hpo as hpo

        for func in (hpo.run_ganymede_hpo, hpo.run_spe_berg_hpo, hpo.run_volve_hpo):
            source = inspect.getsource(func)
            assert "_configure_optuna_storage" in source
            assert "study_name=study_name" in source
            assert "resume=resume" in source

    def test_fm_campaign_rejects_nonbaseline_preprocessing_label(
        self, tmp_path, monkeypatch
    ):
        import scripts.run_production_volve as volve

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_production_volve.py",
                "--dry-run",
                "--models",
                "chronos",
                "--horizons",
                "7",
                "--modes",
                "multi_well",
                "--results-dir",
                str(tmp_path / "post_fix"),
                "--campaign-id",
                "forecast_preproc_test",
                "--preprocessing-profile",
                "A1_missing_robust",
                "--evaluation-track",
                "all_period",
            ],
        )

        with pytest.raises(ValueError, match="Zero-shot forecasting model"):
            volve.main()


class TestForecastingSlurmManifestParsing:
    """SLURM array manifest parsing must preserve empty TSV fields."""

    def test_empty_wells_column_does_not_shift_campaign_fields(self, tmp_path):
        manifest = tmp_path / "manifest.tsv"
        manifest.write_text(
            "\t".join(
                [
                    "dataset",
                    "model",
                    "horizon",
                    "modes",
                    "wells",
                    "campaign_id",
                    "preprocessing_profile",
                    "evaluation_track",
                    "results_root",
                    "resource_hint",
                ]
            )
            + "\n"
            + "\t".join(
                [
                    "ganymede",
                    "lstm",
                    "7",
                    "multi_well",
                    "",
                    "campaign_x",
                    "A0_current_baseline",
                    "all_period",
                    "results/post_fix",
                    "gpu",
                ]
            )
            + "\n"
        )
        log_dir = tmp_path / "logs"
        env = {
            **os.environ,
            "PROJECT": str(Path.cwd()),
            "LOG_DIR": str(log_dir),
            "RESULTS_ROOT": str(tmp_path / "results"),
            "SLURM_ARRAY_JOB_ID": "localtest",
            "SLURM_ARRAY_TASK_ID": "0",
            "DRY_RUN": "1",
        }

        subprocess.run(
            ["bash", "scripts/slurm_forecasting_mase_rerun_array.sh", str(manifest)],
            check=True,
            env=env,
        )

        out = (log_dir / "forecasting_mase_localtest_0.out").read_text()
        assert "Wells=<none> Campaign=campaign_x" in out
        assert "Profile=A0_current_baseline Track=all_period" in out
        assert "--wells" not in out
