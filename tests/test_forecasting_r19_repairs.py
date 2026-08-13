from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from offshore_dl.analysis import compare
from offshore_dl.analysis.forecasting_audit import collect_result_records
from offshore_dl.data.forecasting_artifact_contract import ForecastingSplitIdentity
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from offshore_dl.data.forecasting_well_selection import (
    build_forecasting_artifact_contract,
    resolve_forecasting_result_identity,
    resolve_forecasting_well_selection,
)
from scripts import aggregate_forecasting_results
from scripts import populate_spe_berg_tables
from scripts import run_ganymede_ensemble
from scripts import run_production_ganymede
from scripts import run_production_spe_berg
from scripts import run_statistical_tests
from scripts import validate_spe_berg_results
from offshore_dl.utils.serialization import JsonValue
from tests.forecasting_final_result_r15_support import (
    SyntheticForecastingDataset,
    SyntheticRunner,
    synthetic_ganymede_dataset,
)


def test_current_successful_multi_well_artifact_remains_reusable(
    tmp_path: Path,
) -> None:
    # Given
    dataset = synthetic_ganymede_dataset(run_production_ganymede)
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    artifact_path = tmp_path / contract.filename
    payload = contract.complete_result_payload(
        SyntheticRunner(dataset).result(),
        dataset.get_metadata(),
        artifact_path,
    )

    # When
    identity = resolve_forecasting_result_identity(
        run_production_ganymede.DATASET_CONFIG,
        payload,
        artifact_path,
    )

    # Then
    assert identity.selection == dataset.selection
    assert contract.validate_existing(payload, artifact_path) == contract.metadata()


def test_canonical_percent_encoded_per_well_filename_remains_exact() -> None:
    # Given
    selection = resolve_forecasting_well_selection(
        run_production_ganymede.DATASET_CONFIG,
        "per_well",
        "49/22-Z01Z",
    )
    contract = build_forecasting_artifact_contract(selection, 7)

    # When / Then
    assert contract.filename == "ganymede_h7_per_well_49%2F22-Z01Z.json"


@pytest.mark.parametrize(
    "invalid_kind",
    (
        "test_metrics",
        "fold_metrics",
        "fold_idx",
        "instance_ids",
        "row_count",
        "row_shape",
        "horizon_width",
        "fold_count",
    ),
)
def test_malformed_successful_artifact_emits_no_consumer_rows(
    tmp_path: Path,
    invalid_kind: str,
) -> None:
    # Given
    dataset = synthetic_ganymede_dataset(run_production_ganymede)
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    artifact_path = tmp_path / "lstm" / contract.filename
    payload = contract.complete_result_payload(
        SyntheticRunner(dataset).result(),
        dataset.get_metadata(),
        artifact_path,
    )
    folds = payload["cv_fold_results"]
    assert isinstance(folds, list)
    fold = folds[0]
    assert isinstance(fold, dict)
    if invalid_kind == "test_metrics":
        payload["test_metrics"] = {"mae": "invalid"}
    elif invalid_kind == "fold_metrics":
        del fold["metrics"]
    elif invalid_kind == "fold_idx":
        del fold["fold_idx"]
    elif invalid_kind == "instance_ids":
        fold["instance_ids"] = ["only-one"]
    elif invalid_kind == "row_count":
        target_row: list[JsonValue] = [1.0] * 7
        fold["targets"] = [target_row]
    elif invalid_kind == "row_shape":
        short_row: list[JsonValue] = [1.0, 2.0]
        long_row: list[JsonValue] = [3.0, 4.0, 5.0]
        fold["predictions"] = [short_row, long_row]
    elif invalid_kind == "horizon_width":
        first_short_row: list[JsonValue] = [1.0] * 6
        second_short_row: list[JsonValue] = [2.0] * 6
        fold["predictions"] = [first_short_row, second_short_row]
    else:
        payload["n_cv_folds"] = 2
    artifact_path.parent.mkdir(parents=True)
    _ = artifact_path.write_text(json.dumps(payload, allow_nan=False))

    # When
    aggregate_rows = aggregate_forecasting_results.collect_rows(tmp_path)
    audit_records = collect_result_records(tmp_path)

    # Then
    assert aggregate_rows.empty
    assert [record["status"] for record in audit_records] == ["malformed"]
    assert compare.load_multihorizon_results(tmp_path) == {}
    assert run_statistical_tests.read_fold_results(artifact_path, "ganymede") is None
    with pytest.raises(PreprocessingContractError):
        _ = run_ganymede_ensemble.load_result_artifact(artifact_path)


def test_malformed_spe_artifact_emits_no_table_or_validator_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    dataset = synthetic_ganymede_dataset(run_production_spe_berg)
    contract = build_forecasting_artifact_contract(dataset.selection, 7)
    artifact_path = tmp_path / "lstm" / contract.filename
    payload = contract.complete_result_payload(
        SyntheticRunner(dataset).result(),
        dataset.get_metadata(),
        artifact_path,
    )
    payload["n_test"] = 0
    artifact_path.parent.mkdir(parents=True)
    _ = artifact_path.write_text(json.dumps(payload, allow_nan=False))
    monkeypatch.setattr(populate_spe_berg_tables, "RESULTS_DIR", tmp_path)

    # When / Then
    assert populate_spe_berg_tables.load_result("lstm", 7) is None
    loaded, error = validate_spe_berg_results.load_result_json(artifact_path)
    assert loaded is None
    assert error is not None and "well_selection_mismatch" in error


def test_legacy_underscore_well_filename_is_not_claim_grade(
    tmp_path: Path,
) -> None:
    # Given
    selection = resolve_forecasting_well_selection(
        run_production_ganymede.DATASET_CONFIG,
        "per_well",
        "49/22-Z01Z",
    )
    split = ForecastingSplitIdentity(
        selection.dataset_name,
        selection.selection_fingerprint,
        selection.well_mode,
        selection.selected_wells,
        "a" * 64,
        "b" * 64,
        (("49/22-Z01Z", "c" * 64),),
        90,
        30,
        0,
        False,
    )
    dataset = SyntheticForecastingDataset(selection, 30, split)
    contract = build_forecasting_artifact_contract(selection, 30)
    canonical_path = tmp_path / "lstm" / contract.filename
    payload = contract.complete_result_payload(
        SyntheticRunner(dataset).result(),
        dataset.get_metadata(),
        canonical_path,
    )
    path = tmp_path / "lstm" / "ganymede_h30_per_well_49_22-Z01Z.json"
    path.parent.mkdir(parents=True)
    _ = path.write_text(json.dumps(payload, allow_nan=False))

    # When / Then
    with pytest.raises(PreprocessingContractError) as raised:
        _ = resolve_forecasting_result_identity(
            run_production_ganymede.DATASET_CONFIG,
            payload,
            path,
        )
    assert raised.value.field == "ganymede.existing_artifact"
    assert aggregate_forecasting_results.collect_rows(tmp_path).empty
    assert [record["status"] for record in collect_result_records(tmp_path)] == [
        "malformed"
    ]
    per_well, multi_well = compare.load_perwell_results(tmp_path)
    assert not any(per_well.values())
    assert multi_well == {}
    assert run_statistical_tests.read_fold_results(path, "ganymede") is None
    with pytest.raises(PreprocessingContractError):
        _ = run_ganymede_ensemble.load_result_artifact(path)


def test_todo15_support_imports_are_public() -> None:
    # Given
    path = Path("tests/test_forecasting_final_result_contract_r9.py")
    module = ast.parse(path.read_text())

    # When
    private_imports = [
        alias.name
        for node in ast.walk(module)
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.startswith("tests.")
        for alias in node.names
        if alias.name.startswith("_")
    ]

    # Then
    assert private_imports == []
