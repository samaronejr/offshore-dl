from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd  # noqa: PANDAS_OK - production contract returns pandas frames.
from omegaconf import OmegaConf

if TYPE_CHECKING:
    from src.offshore_dl.analysis.forecasting_repair_scenarios import (
        DIAGNOSTIC_COLUMNS,
        ScenarioDataset,
        build_diagnostic_rows,
        hydrate_historical_rows,
    )
else:
    from offshore_dl.analysis.forecasting_repair_scenarios import (
        DIAGNOSTIC_COLUMNS,
        ScenarioDataset,
        build_diagnostic_rows,
        hydrate_historical_rows,
    )

SPEC: Final = Path("reports/forecasting_repair/forecasting_audit_spec.json")
SCRIPT: Final = Path("scripts/forecasting_repair_scenarios.py")
JsonValue: TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


class SyntheticDataset:
    cfg = OmegaConf.create(
        {
            "data": {
                "cv_gap_policy": "causal_horizon",
                "cv_gap": None,
                "forecasting": {"default_horizon": 2, "gap": 0},
            }
        }
    )
    def __init__(self) -> None:
        self.input_window = 2
        self.horizon = 2
        self.gap = 0
        self.feature_columns = ("gas", "gas__was_missing", "gas__was_absent")
        self._samples = tuple(
            (well, start) for well in range(2) for start in range(21)
        )
        self._raw_targets = (
            np.arange(1.0, 25.0, dtype=np.float64),
            np.arange(10.0, 250.0, 10.0, dtype=np.float64),
        )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], dict[str, str | int]]:
        well, start = self._samples[index]
        target_start = start + self.input_window
        features = np.column_stack(
            (
                self._raw_targets[well][start:target_start],
                np.zeros(self.input_window),
                np.zeros(self.input_window),
            )
        )
        return (
            features.astype(np.float64),
            self._raw_targets[well][target_start : target_start + self.horizon].astype(np.float64),
            {"well_idx": well, "start_idx": start},
        )


def _payload(*, source: str = "grouped_train", nonfinite: bool = False) -> dict[str, JsonValue]:
    first_prediction: list[JsonValue] = [3.0, 4.0]
    second_prediction: list[JsonValue] = [30.0, 40.0]
    if nonfinite:
        first_prediction[0] = float("nan")
    predictions: list[JsonValue] = [first_prediction, second_prediction]
    metrics: dict[str, JsonValue] = {
        "mae": 5.5,
        "rmse": 8.0,
        "r2": 0.0,
        "r2_prod": 0.0,
        "mase": 0.5,
        "mase_valid": True,
        "mase_warning": "",
        "mase_denominator_source": source,
        "mase_naive_mae": 11.0,
        "mase_scale_n": 2,
    }
    folds: list[JsonValue] = [
        {
            "fold_idx": fold,
            "metrics": metrics,
            "sample_indices": [0],
            "predictions": [[3.0, 4.0]],
            "targets": [[3.0, 4.0]],
        }
        for fold in range(3)
    ]
    return {
        "status": "ok",
        "test_metrics": metrics,
        "test_indices": [0, 21],
        "test_predictions": predictions,
        "test_targets": [[3.0, 4.0], [30.0, 40.0]],
        "cv_fold_results": folds,
        "n_train": 2,
        "n_test": 2,
        "n_cv_folds": 3,
        "split_metadata": {
            "input_window": 2,
            "horizon": 2,
            "dataset_gap": 0,
            "cv_gap_policy": "causal_horizon",
        },
    }


def _result_row(payload: dict[str, JsonValue]) -> pd.DataFrame:
    metrics = payload["test_metrics"]
    assert isinstance(metrics, dict)
    return pd.DataFrame(
        [
            {
                "dataset": "ganymede",
                "horizon": 2,
                "mode": "multi_well",
                "well": "",
                "model": "lstm",
                "status": "ok",
                "file_path": "/evidence/lstm/ganymede_h2_multi_well.json",
                "evaluation_track": "historical",
                "preprocessing_profile": "A0_current_baseline",
                "source_commit": "abc123",
                "split_fingerprint": "split",
                "selection_fingerprint": "selection",
                "data_fingerprint": "data",
                "n_train": 2,
                "n_test": 2,
                "n_cv_folds": 3,
                "has_test_predictions": True,
                "has_test_targets": True,
                "_validated_payload": payload,
                **metrics,
            }
        ]
    )


def _provider(_dataset: str, _horizon: int, _mode: str, _well: str) -> ScenarioDataset:
    return SyntheticDataset()


def test_persistence_mae_matches_hand_computation_when_targets_align() -> None:
    # Given
    rows = _result_row(_payload())

    # When
    result = build_diagnostic_rows(rows, SPEC, _provider)

    # Then
    heldout = result.loc[result["fold_or_split"] == "test"].iloc[0]
    assert heldout["persistence_naive_mae"] == 8.25


def test_column_set_and_identity_cardinality_match_registered_contract() -> None:
    # Given
    rows = _result_row(_payload())
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    registered = {
        column
        for block in ("identity_block", "data_block", "metrics_block")
        for column in spec["diagnostic_table_columns"][block]
    }

    # When
    result = build_diagnostic_rows(rows, SPEC, _provider)

    # Then
    assert set(DIAGNOSTIC_COLUMNS) == registered
    assert set(result.columns) == registered
    assert len(result) == 4
    assert len(result[list(spec["scenario_identity_key"]["ordered_fields"])].drop_duplicates()) == 4


def test_nonfinite_prediction_is_retained_and_provenance_is_unavailable() -> None:
    # Given
    rows = _result_row(_payload(nonfinite=True))

    # When
    result = build_diagnostic_rows(rows, SPEC, _provider)

    # Then
    heldout = result.loc[result["fold_or_split"] == "test"].iloc[0]
    assert len(result) == 4
    assert heldout["effective_mase_provenance"] == "unavailable"
    assert "NONFINITE_PREDICTION" in heldout["labels"].split(";")
    assert heldout["not_assessable_reasons"]


def test_unknown_provenance_never_falls_back_to_stored_mase() -> None:
    # Given
    rows = _result_row(_payload(source="mystery_writer"))

    # When
    result = build_diagnostic_rows(rows, SPEC, _provider)

    # Then
    heldout = result.loc[result["fold_or_split"] == "test"].iloc[0]
    assert heldout["effective_mase_provenance"] != "stored_grouped_train"
    assert heldout["effective_mase_provenance"] != "stored_train_flat"
    assert heldout["effective_mase"] != 0.5
    assert heldout["not_assessable_reasons"]


def test_historical_nan_metric_payload_is_retained_at_parse_boundary(tmp_path: Path) -> None:
    # Given
    artifact = tmp_path / "ganymede_h2_multi_well.json"
    artifact.write_text('{"test_metrics":{"mase_flat":NaN}}', encoding="utf-8")
    rows = pd.DataFrame([{"file_path": str(artifact), "status": "malformed"}])

    # When
    result = hydrate_historical_rows(rows)

    # Then
    assert result.iloc[0]["status"] == "ok"
    assert result.iloc[0]["_validated_payload"]["test_metrics"]["mase_flat"] != result.iloc[0]["_validated_payload"]["test_metrics"]["mase_flat"]


def test_cli_help_contract_is_deterministic() -> None:
    # Given
    command = [sys.executable, str(SCRIPT), "--help"]

    # When
    first = subprocess.run(command, check=False, capture_output=True, text=True)
    second = subprocess.run(command, check=False, capture_output=True, text=True)

    # Then
    expected_options = {
        "--datasets",
        "--help",
        "--historical-root",
        "--limit",
        "--out-csv",
        "--out-json",
        "--spec",
    }
    observed_options = {
        token.rstrip(",")
        for token in first.stdout.split()
        if token.startswith("--")
    }
    assert first.returncode == 0
    assert second.returncode == 0
    assert first.stdout == second.stdout
    assert observed_options == expected_options
