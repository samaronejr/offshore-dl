from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest

from offshore_dl.data.forecasting_well_selection import (
    build_forecasting_artifact_contract,
    resolve_forecasting_result_identity,
)
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from offshore_dl.evaluation.scalar_metric import parse_json_value
from scripts import (
    run_ganymede_chronos_finetune,
    run_ganymede_ensemble,
    run_production_ganymede,
)
from tests.forecasting_final_result_r15_support import (
    SyntheticForecastingDataset,
    synthetic_dataset,
)
from tests.forecasting_special_result_r17_support import (
    install_chronos_boundary,
    install_ensemble_boundary,
)


def _assert_special_writer_round_trip(
    dataset: SyntheticForecastingDataset,
    artifact_path: Path,
) -> None:
    parsed = parse_json_value(artifact_path.read_text())
    assert isinstance(parsed, dict)
    identity = resolve_forecasting_result_identity(
        run_production_ganymede.DATASET_CONFIG,
        parsed,
        artifact_path,
    )
    assert identity.selection == dataset.selection
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    assert contract.validate_existing(parsed, artifact_path) == contract.metadata()


def _chronos_args() -> argparse.Namespace:
    return argparse.Namespace(
        validation_ratio=0.0,
        model_name="chronos",
        device="cpu",
        finetune_mode="full",
        learning_rate=0.1,
        max_steps=1,
        train_batch_size=1,
        logging_steps=1,
        max_test_samples=None,
        eval_batch_size=1,
        quantile_level=0.5,
        cross_learning=False,
    )


@pytest.mark.parametrize(
    ("test_metrics", "expected_rejection"),
    (({"mae": 1.0}, False), ({}, True)),
)
def test_chronos_special_writer_enforces_complete_result_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    test_metrics: dict[str, float],
    expected_rejection: bool,
) -> None:
    dataset = synthetic_dataset(run_production_ganymede)
    output_root = (
        tmp_path / "absent-chronos-root" if expected_rejection else tmp_path
    )
    monkeypatch.setattr(run_ganymede_chronos_finetune, "RESULTS_DIR", output_root)
    install_chronos_boundary(monkeypatch, dataset, test_metrics)
    artifact_path = output_root / "ganymede_h7_multi_well.json"

    if expected_rejection:
        with pytest.raises(PreprocessingContractError) as raised:
            _ = run_ganymede_chronos_finetune.run_horizon(_chronos_args(), 7)
        assert raised.value.code == "well_selection_mismatch"
        assert not output_root.exists()
        return

    result = run_ganymede_chronos_finetune.run_horizon(_chronos_args(), 7)
    assert json.loads(artifact_path.read_text()) == result
    _assert_special_writer_round_trip(dataset, artifact_path)


def test_chronos_capped_payload_is_explicitly_nonclaim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset = synthetic_dataset(run_production_ganymede)
    monkeypatch.setattr(run_ganymede_chronos_finetune, "RESULTS_DIR", tmp_path)
    install_chronos_boundary(monkeypatch, dataset, {"mae": 1.0})
    args = _chronos_args()
    args.max_test_samples = 1

    result = run_ganymede_chronos_finetune.run_horizon(args, 7)

    assert result["status"] == "diagnostic"
    assert result["claim_grade"] is False
    assert result["nonclaim_reason"] == "max_samples"
    artifact = build_forecasting_artifact_contract(dataset.selection, 7)
    artifact_path = tmp_path / artifact.filename
    with pytest.raises(PreprocessingContractError):
        _ = artifact.validate_existing(result, artifact_path)


@pytest.mark.parametrize(
    ("test_metrics", "expected_rejection"),
    (({"mae": 1.0}, False), ({}, True)),
)
def test_ensemble_special_writer_enforces_complete_result_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    test_metrics: dict[str, float],
    expected_rejection: bool,
) -> None:
    dataset = synthetic_dataset(run_production_ganymede)
    output_root = tmp_path / "ensemble_stack"
    monkeypatch.setattr(run_ganymede_ensemble, "OUTPUT_DIR", output_root)
    install_ensemble_boundary(monkeypatch, dataset, test_metrics)
    artifact_path = output_root / "ganymede_h7_multi_well.json"

    if expected_rejection:
        with pytest.raises(PreprocessingContractError) as raised:
            _ = run_ganymede_ensemble.run_horizon(
                7, ["model_a", "model_b"], 1, "cpu", None, False
            )
        assert raised.value.code == "well_selection_mismatch"
        assert not output_root.exists()
        return

    result = run_ganymede_ensemble.run_horizon(
        7, ["model_a", "model_b"], 1, "cpu", None, False
    )
    assert json.loads(artifact_path.read_text()) == result
    _assert_special_writer_round_trip(dataset, artifact_path)


def test_chronos_replace_failure_rolls_back_absent_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    dataset = synthetic_dataset(run_production_ganymede)
    output_root = tmp_path / "interrupted-chronos-root"
    monkeypatch.setattr(run_ganymede_chronos_finetune, "RESULTS_DIR", output_root)
    install_chronos_boundary(monkeypatch, dataset, {"mae": 1.0})

    def interrupt_replace(
        _source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        _target: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        _ = (src_dir_fd, dst_dir_fd)
        raise OSError("synthetic Chronos replace interruption")

    monkeypatch.setattr(os, "replace", interrupt_replace)

    # When / Then
    with pytest.raises(OSError, match="synthetic Chronos replace interruption"):
        _ = run_ganymede_chronos_finetune.run_horizon(_chronos_args(), 7)
    assert not output_root.exists()


def test_ensemble_replace_failure_rolls_back_absent_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    dataset = synthetic_dataset(run_production_ganymede)
    output_root = tmp_path / "interrupted-ensemble-root"
    monkeypatch.setattr(run_ganymede_ensemble, "OUTPUT_DIR", output_root)
    install_ensemble_boundary(monkeypatch, dataset, {"mae": 1.0})

    def interrupt_replace(
        _source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        _target: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        _ = (src_dir_fd, dst_dir_fd)
        raise OSError("synthetic ensemble replace interruption")

    monkeypatch.setattr(os, "replace", interrupt_replace)

    # When / Then
    with pytest.raises(OSError, match="synthetic ensemble replace interruption"):
        _ = run_ganymede_ensemble.run_horizon(
            7, ["model_a", "model_b"], 1, "cpu", None, False
        )
    assert not output_root.exists()
