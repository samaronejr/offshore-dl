from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

from offshore_dl.data.forecasting_launcher_selection import (
    validate_existing_forecasting_artifact,
)
from offshore_dl.data.forecasting_well_selection import (
    ForecastingArtifactContract,
    build_forecasting_artifact_contract,
    resolve_forecasting_well_selection,
)
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from offshore_dl.data.forecasting_split_identity import ForecastingSplitIdentity
from offshore_dl.evaluation.scalar_metric import JsonValue, parse_json_value
from scripts.run_ganymede_ensemble import load_result_artifact
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_production_r6_support import (
    DUPLICATE_ARTIFACT_CASES,
    DuplicateArtifactCase,
    duplicate_artifact_bytes,
)
from tests.forecasting_well_selection_r2_support import (
    LAUNCHERS,
    config,
    well_policy,
)

NONFINITE_DOCUMENTS: Final[tuple[str, ...]] = (
    "NaN",
    "Infinity",
    "-Infinity",
    "1e999",
    '[0, {"nested": NaN}]',
    '{"nested": [Infinity]}',
)
ARTIFACT_NONFINITE_MEMBERS: Final[tuple[str, ...]] = (
    '"aggregate": NaN',
    '"aggregate": [Infinity]',
    '"aggregate": {"nested": -Infinity}',
    '"aggregate": {"nested": [1e999]}',
)
DUPLICATE_MEMBER_DOCUMENTS: Final[tuple[str, ...]] = (
    '{"member":1,"member":2}',
    '{"nested":{"member":1,"member":2}}',
    '[{"member":1,"member":2}]',
)


def _contract(
    dataset_name: DatasetName,
) -> tuple[ForecastingArtifactContract, str]:
    cfg = config(dataset_name)
    eligible, _excluded = well_policy(cfg)
    selection = resolve_forecasting_well_selection(cfg, "per_well", eligible[0])
    return build_forecasting_artifact_contract(selection, 7), eligible[0]


def _payload_bytes(
    contract: ForecastingArtifactContract,
    member: str,
) -> bytes:
    metadata = json.dumps(contract.metadata(), sort_keys=True)
    return f"{metadata[:-1]},{member}}}".encode()


def _unreachable_current_identity() -> ForecastingSplitIdentity:
    pytest.fail("malformed artifact must reject before current split discovery")


def _run_skip_existing(
    script: str,
    results_dir: Path,
    selected_well: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            script,
            "--models",
            "lstm",
            "--horizons",
            "7",
            "--modes",
            "per_well",
            "--wells",
            selected_well,
            "--results-dir",
            str(results_dir),
            "--skip-existing",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=False,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=30,
    )


@pytest.mark.parametrize("document", NONFINITE_DOCUMENTS)
def test_shared_json_parser_rejects_every_nonfinite_representation(
    document: str,
) -> None:
    with pytest.raises(json.JSONDecodeError):
        _ = parse_json_value(document)


def test_shared_json_parser_round_trips_strict_finite_json() -> None:
    expected: JsonValue = {
        "finite": [None, True, False, -2, 1.25, "text"],
        "nested": {"value": 4.5e12},
    }
    document = json.dumps(expected, allow_nan=False, sort_keys=True)

    assert parse_json_value(document) == expected


@pytest.mark.parametrize("document", DUPLICATE_MEMBER_DOCUMENTS)
def test_parse_json_value_rejects_duplicate_object_members_at_every_depth(
    document: str,
) -> None:
    with pytest.raises(json.JSONDecodeError, match="duplicate JSON object member"):
        _ = parse_json_value(document)


@pytest.mark.parametrize("document", NONFINITE_DOCUMENTS)
def test_ganymede_ensemble_artifact_loader_uses_strict_json_boundary(
    tmp_path: Path,
    document: str,
) -> None:
    artifact_path = tmp_path / "ensemble.json"
    original = f'{{"payload":{document}}}'.encode()
    _ = artifact_path.write_bytes(original)

    with pytest.raises(json.JSONDecodeError):
        _ = load_result_artifact(artifact_path)

    assert artifact_path.read_bytes() == original


@pytest.mark.parametrize("member", ARTIFACT_NONFINITE_MEMBERS)
def test_existing_artifact_validator_rejects_nonfinite_payload_without_mutation(
    tmp_path: Path,
    member: str,
) -> None:
    contract, _selected_well = _contract("ganymede")
    artifact_path = tmp_path / contract.filename
    original = _payload_bytes(contract, member)
    _ = artifact_path.write_bytes(original)

    with pytest.raises(PreprocessingContractError) as raised:
        _ = validate_existing_forecasting_artifact(
            artifact_path, contract, _unreachable_current_identity
        )

    assert raised.value.code == "well_selection_mismatch"
    assert artifact_path.read_bytes() == original


@pytest.mark.parametrize(("dataset_name", "script"), LAUNCHERS)
@pytest.mark.parametrize("member", ARTIFACT_NONFINITE_MEMBERS)
def test_all_launchers_reject_nonfinite_skip_existing_payloads_without_writes(
    tmp_path: Path,
    dataset_name: DatasetName,
    script: str,
    member: str,
) -> None:
    contract, selected_well = _contract(dataset_name)
    results_dir = (
        tmp_path / dataset_name / str(ARTIFACT_NONFINITE_MEMBERS.index(member))
    )
    artifact_path = results_dir / "lstm" / contract.filename
    artifact_path.parent.mkdir(parents=True)
    original = _payload_bytes(contract, member)
    _ = artifact_path.write_bytes(original)
    before = {
        path.relative_to(results_dir): path.read_bytes()
        for path in results_dir.rglob("*")
        if path.is_file()
    }

    completed = _run_skip_existing(script, results_dir, selected_well)

    after = {
        path.relative_to(results_dir): path.read_bytes()
        for path in results_dir.rglob("*")
        if path.is_file()
    }
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert "well_selection_mismatch:" in completed.stdout + completed.stderr
    assert after == before
    assert artifact_path.read_bytes() == original


def test_existing_artifact_validator_rejects_malformed_json_without_mutation(
    tmp_path: Path,
) -> None:
    contract, _selected_well = _contract("ganymede")
    artifact_path = tmp_path / contract.filename
    original = b'{"well_mode":"per_well"'
    _ = artifact_path.write_bytes(original)

    with pytest.raises(PreprocessingContractError) as raised:
        _ = validate_existing_forecasting_artifact(
            artifact_path, contract, _unreachable_current_identity
        )

    assert raised.value.code == "well_selection_mismatch"
    assert artifact_path.read_bytes() == original


@pytest.mark.parametrize("case_name", DUPLICATE_ARTIFACT_CASES)
def test_existing_forecasting_artifact_rejects_duplicate_selection_observables(
    tmp_path: Path,
    case_name: DuplicateArtifactCase,
) -> None:
    contract, _selected_well = _contract("ganymede")
    artifact_path = tmp_path / contract.filename
    original = duplicate_artifact_bytes(contract, artifact_path, case_name)
    _ = artifact_path.write_bytes(original)

    with pytest.raises(PreprocessingContractError) as raised:
        _ = validate_existing_forecasting_artifact(
            artifact_path, contract, _unreachable_current_identity
        )

    assert raised.value.code == "well_selection_mismatch"
    assert artifact_path.read_bytes() == original


@pytest.mark.parametrize(("dataset_name", "script"), LAUNCHERS)
@pytest.mark.parametrize("case_name", DUPLICATE_ARTIFACT_CASES)
def test_production_skip_existing_rejects_duplicate_json_without_side_effects(
    tmp_path: Path,
    dataset_name: DatasetName,
    script: str,
    case_name: DuplicateArtifactCase,
) -> None:
    contract, selected_well = _contract(dataset_name)
    results_dir = tmp_path / dataset_name / case_name
    artifact_path = results_dir / "lstm" / contract.filename
    artifact_path.parent.mkdir(parents=True)
    original = duplicate_artifact_bytes(contract, artifact_path, case_name)
    _ = artifact_path.write_bytes(original)
    before = {
        path.relative_to(results_dir): path.read_bytes()
        for path in results_dir.rglob("*")
        if path.is_file()
    }

    completed = _run_skip_existing(script, results_dir, selected_well)

    after = {
        path.relative_to(results_dir): path.read_bytes()
        for path in results_dir.rglob("*")
        if path.is_file()
    }
    assert completed.returncode != 0, completed.stdout + completed.stderr
    assert "well_selection_mismatch:" in completed.stdout + completed.stderr
    assert after == before
    assert artifact_path.read_bytes() == original
