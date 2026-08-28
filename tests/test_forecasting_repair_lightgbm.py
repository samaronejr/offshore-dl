from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Never

import pytest
from omegaconf import DictConfig

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_well_selection import ForecastingWellSelection
from offshore_dl.evaluation.scalar_metric import JsonObject
from scripts import run_ganymede_lightgbm, run_production_ganymede
from tests.forecasting_lightgbm_r17_support import (
    install_valid_lightgbm_boundary,
    run_lightgbm_horizon,
)


class SelectionObserved(Exception):
    def __init__(self, selection: ForecastingWellSelection) -> None:
        super().__init__(selection.selected_wells)
        self.selection = selection


def test_cli_accepts_per_well_mode_and_one_well(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_ganymede_lightgbm.py",
            "--mode",
            "per_well",
            "--wells",
            "49/22-Z01Z",
        ],
    )

    # When
    args = run_ganymede_lightgbm.parse_args()

    # Then
    assert args.mode == "per_well"
    assert args.wells == ["49/22-Z01Z"]


def test_per_well_run_resolves_exact_selected_well(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    def load_config(_base: str, _dataset: str) -> DictConfig:
        return run_production_ganymede.DATASET_CONFIG

    def observe_selection(
        _processed_dir: Path,
        selection: ForecastingWellSelection,
    ) -> list[Never]:
        raise SelectionObserved(selection)

    monkeypatch.setattr(run_ganymede_lightgbm, "load_merged_config", load_config)
    monkeypatch.setattr(
        run_ganymede_lightgbm,
        "load_selected_well_frames",
        observe_selection,
    )

    # When
    with pytest.raises(SelectionObserved) as raised:
        _ = run_ganymede_lightgbm.run_horizon(
            "configs/data/ganymede.yaml",
            7,
            200,
            tmp_path,
            mode="per_well",
            wells=("49/22-Z01Z",),
        )

    # Then
    assert raised.value.selection.well_mode == "per_well"
    assert raised.value.selection.selected_wells == ("49/22-Z01Z",)


@pytest.mark.parametrize("well", ("does/not-exist", "excluded-well"))
def test_per_well_run_rejects_unknown_or_excluded_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    well: str,
) -> None:
    # Given
    def load_config(_base: str, _dataset: str) -> DictConfig:
        return run_production_ganymede.DATASET_CONFIG

    monkeypatch.setattr(run_ganymede_lightgbm, "load_merged_config", load_config)

    # When / Then
    with pytest.raises(FeatureSchemaContractError) as raised:
        _ = run_ganymede_lightgbm.run_horizon(
            "configs/data/ganymede.yaml",
            7,
            200,
            tmp_path,
            mode="per_well",
            wells=(well,),
        )
    assert raised.value.code == "well_selection"


def test_multi_well_run_rejects_explicit_wells(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    def load_config(_base: str, _dataset: str) -> DictConfig:
        return run_production_ganymede.DATASET_CONFIG

    monkeypatch.setattr(run_ganymede_lightgbm, "load_merged_config", load_config)

    # When / Then
    with pytest.raises(FeatureSchemaContractError) as raised:
        _ = run_ganymede_lightgbm.run_horizon(
            "configs/data/ganymede.yaml",
            7,
            200,
            tmp_path,
            mode="multi_well",
            wells=("49/22-Z01Z",),
        )
    assert raised.value.code == "well_selection"


def test_lightgbm_artifact_records_native_preprocessing_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    _dataset, _supervised = install_valid_lightgbm_boundary(monkeypatch)

    # When
    result = run_lightgbm_horizon(
        "configs/data/ganymede.yaml", 7, 1, tmp_path
    )

    # Then
    assert result["preprocessing_profile"] == "lightgbm_native"


def _identity_payload() -> JsonObject:
    split_contract = {
        "schema_version": 1,
        "dataset_name": "ganymede",
        "selection_fingerprint": "1" * 64,
        "well_mode": "per_well",
        "selected_wells": ["49/22-Z01Z"],
        "preprocessing_fingerprint": "2" * 64,
        "data_fingerprint": "3" * 64,
        "selected_inputs": [{"well": "49/22-Z01Z", "sha256": "4" * 64}],
        "input_window": 90,
        "horizon": 7,
        "gap": 0,
        "filter_shutdowns": False,
    }
    return {
        "split_contract": split_contract,
        "split_fingerprint": "5" * 64,
        "selection_fingerprint": "1" * 64,
        "data_fingerprint": "3" * 64,
        "input_window": 90,
        "horizon": 7,
        "test_indices": [11, 12, 13],
    }


def _run_checker(
    lightgbm_path: Path,
    neural_path: Path,
    report_path: Path,
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": "src"}
    return subprocess.run(
        [
            sys.executable,
            "scripts/forecasting_repair_lightgbm_check.py",
            "--lightgbm-artifact",
            str(lightgbm_path),
            "--neural-artifact",
            str(neural_path),
            "--out-json",
            str(report_path),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


def test_split_identity_checker_accepts_exact_match(tmp_path: Path) -> None:
    # Given
    lightgbm_path = tmp_path / "lightgbm.json"
    neural_path = tmp_path / "neural.json"
    report_path = tmp_path / "report.json"
    payload = _identity_payload()
    lightgbm_path.write_text(json.dumps(payload))
    neural_path.write_text(json.dumps(payload))

    # When
    completed = _run_checker(lightgbm_path, neural_path, report_path)

    # Then
    assert completed.returncode == 0, completed.stderr
    assert json.loads(report_path.read_text())["status"] == "pass"


def test_split_identity_checker_fails_on_fingerprint_mismatch(
    tmp_path: Path,
) -> None:
    # Given
    lightgbm_path = tmp_path / "lightgbm.json"
    neural_path = tmp_path / "neural.json"
    report_path = tmp_path / "report.json"
    lightgbm_payload = _identity_payload()
    neural_payload = _identity_payload()
    neural_payload["split_fingerprint"] = "f" * 64
    lightgbm_path.write_text(json.dumps(lightgbm_payload))
    neural_path.write_text(json.dumps(neural_payload))

    # When
    completed = _run_checker(lightgbm_path, neural_path, report_path)

    # Then
    assert completed.returncode != 0
    report = json.loads(report_path.read_text())
    assert report["status"] == "fail"
    assert report["mismatched_fields"] == ["split_fingerprint"]
