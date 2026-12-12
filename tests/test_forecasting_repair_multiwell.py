from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from offshore_dl.analysis.forecasting_repair_multiwell import (
    AuditInstrumentation,
    JsonObject,
    JsonValue,
    MultiwellSelection,
    SampleMetadata,
    audit_training_dataset,
)


class TinySelection:
    dataset_name: str = "tiny"
    selected_wells: tuple[str, ...] = ("well-a", "well-b")


class TinyMultiwellDataset:
    selection: MultiwellSelection = TinySelection()
    mode = "multi_well"
    input_window = 2
    horizon = 1
    gap = 0

    def __init__(self) -> None:
        self.feature_columns: list[str] = [
            "rate", "rate__was_missing", "rate__was_absent",
        ]
        self._samples = [(0, 0), (0, 1), (1, 0), (1, 1)]
        self._raw_targets = [
            np.array([1.0, 2.0, 3.0, 4.0]),
            np.array([100.0, 200.0, 300.0, 400.0]),
        ]
        self._arrays = [
            np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
            np.array([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]]),
        ]
        self.imputation_metadata: list[dict[str, str | int | float]] = []

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, str | int]]:
        well_idx, start = self._samples[index]
        features = torch.tensor(self._arrays[well_idx][start : start + 2]).float()
        target = torch.tensor([self._raw_targets[well_idx][start + 2]]).float()
        return features, target, {
            "well_name": self.selection.selected_wells[well_idx],
            "well_idx": well_idx,
            "start_idx": start,
        }

    def fit_input_imputer_for_samples(self, sample_indices: list[int]) -> None:
        self.imputation_metadata = [{
            "feature_name": "rate",
            "fill_value": 2.0,
            "training_observation_count": len(sample_indices),
            "reason": "median",
        }]


class PlainModel:
    def __init__(self, n_vars: int, window_size: int, horizon: int) -> None:
        del n_vars, window_size, horizon


class OneHotIdentityWrapper:
    def __init__(self, well_order: tuple[str, ...]) -> None:
        self._well_order = well_order

    def __call__(
        self,
        features: torch.Tensor,
        metadata: SampleMetadata,
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> torch.Tensor:
        normalized = (features - mean) / std
        well_name = str(metadata["well_name"])
        identity = torch.tensor(
            [float(well_name == name) for name in self._well_order],
            dtype=normalized.dtype,
        ).expand(normalized.shape[0], -1)
        return torch.cat((normalized, identity), dim=-1)


def _audit(*, identity_wrapper: OneHotIdentityWrapper | None = None) -> JsonObject:
    dataset = TinyMultiwellDataset()
    return audit_training_dataset(
        dataset,
        np.array([0, 2], dtype=np.int64),
        AuditInstrumentation(
            model_constructors={"plain": PlainModel},
            tensor_projector=identity_wrapper,
        ),
    )


def _object(value: JsonValue) -> JsonObject:
    assert isinstance(value, dict)
    return value


def test_audit_reports_all_required_determinations_and_schema() -> None:
    result = _audit()

    assert set(result) >= {
        "dataset",
        "status",
        "training_batch",
        "metadata_well_identity",
        "tensor_well_identity",
        "one_hot_identity",
        "embedding_identity",
        "model_constructor_support",
        "input_scaling_scope",
        "target_scaling_scope",
        "input_imputation_scope",
        "per_well_target_statistics",
        "cross_well_target_ratios",
        "positive_control",
        "MULTIWELL_IDENTITY_UNREPRESENTED",
        "MULTIWELL_GLOBAL_SCALE_MISMATCH",
    }
    assert result["status"] == "audited"
    assert _object(result["metadata_well_identity"])["present"] is True
    assert _object(result["metadata_well_identity"])["key_names"] == ["well_idx", "well_name"]
    assert _object(result["tensor_well_identity"])["present"] is False
    assert _object(result["one_hot_identity"])["present"] is False
    assert _object(result["embedding_identity"])["present"] is False
    assert _object(_object(result["model_constructor_support"])["plain"])["supports_well_identity"] is False
    assert _object(result["input_scaling_scope"])["scope"] == "global_across_training_wells"
    assert _object(result["target_scaling_scope"])["scope"] == "none_raw_physical_target"
    assert _object(result["input_imputation_scope"])["scope"] == "global_across_training_wells"


def test_identical_feature_window_control_proves_identity_is_unrepresented() -> None:
    result = _audit()

    assert result["positive_control"] == {
        "different_wells": ["well-a", "well-b"],
        "base_window_source": "measured_first_training_sample",
        "second_window_source": "synthetic_copy_of_first_window",
        "metadata_preserved_from_real_samples": True,
        "tensors_identical": True,
        "max_absolute_difference": 0.0,
    }
    assert result["MULTIWELL_IDENTITY_UNREPRESENTED"] is True


def test_target_statistics_and_cross_well_ratio_use_training_targets() -> None:
    result = _audit()

    stats = _object(result["per_well_target_statistics"])
    assert stats["well-a"] == {
        "count": 1,
        "median": 3.0,
        "median_absolute": 3.0,
        "iqr": 0.0,
        "minimum": 3.0,
        "maximum": 3.0,
    }
    assert _object(stats["well-b"])["median"] == 300.0
    assert _object(result["cross_well_target_ratios"])["median_absolute_max_min"] == 100.0
    assert result["MULTIWELL_GLOBAL_SCALE_MISMATCH"] is True


def test_one_hot_wrapper_flips_identity_verdict() -> None:
    result = _audit(identity_wrapper=OneHotIdentityWrapper(("well-a", "well-b")))

    assert _object(result["positive_control"])["tensors_identical"] is False
    assert _object(result["one_hot_identity"])["present"] is True
    assert _object(result["tensor_well_identity"])["present"] is True
    assert result["MULTIWELL_IDENTITY_UNREPRESENTED"] is False


def test_cli_emits_complete_determinations_for_all_configured_datasets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import forecasting_repair_multiwell as cli

    out_json, out_md = tmp_path / "audit.json", tmp_path / "audit.md"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["forecasting_repair_multiwell.py", "--out-json", str(out_json), "--out-md", str(out_md)],
    )

    assert cli.main() == 0
    document = json.loads(out_json.read_text())
    assert set(document["datasets"]) == set(cli.SUPPORTED_DATASETS)
    required = {
        "training_batch", "metadata_well_identity", "tensor_well_identity",
        "one_hot_identity", "embedding_identity", "model_constructor_support",
        "input_scaling_scope", "target_scaling_scope", "input_imputation_scope",
        "per_well_target_statistics", "cross_well_target_ratios",
        "positive_control", "MULTIWELL_IDENTITY_UNREPRESENTED",
        "MULTIWELL_GLOBAL_SCALE_MISMATCH",
    }
    for result in document["datasets"].values():
        assert required <= result.keys()
        if result["status"] == "unavailable":
            assert all(result[key]["status"] == "NOT_ASSESSABLE" for key in required)
            assert result["reason"]
            assert result["path"]


def test_model_signature_evidence_is_attached() -> None:
    result = _audit()

    evidence = _object(_object(result["model_constructor_support"])["plain"])
    assert evidence["constructor_parameters"] == list(
        inspect.signature(PlainModel.__init__).parameters
    )
    assert evidence["well_identity_parameters"] == []
