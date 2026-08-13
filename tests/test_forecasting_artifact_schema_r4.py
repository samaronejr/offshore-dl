from __future__ import annotations

import json
from pathlib import Path

import pytest

from offshore_dl.data.forecasting_well_selection import (
    WellMode,
)
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_artifact_schema_cases_r15 import OBSERVABLE_CASES, ObservableCase
from tests.forecasting_artifact_launcher_support_r15 import (
    file_snapshot as _file_snapshot,
)
from tests.forecasting_artifact_launcher_support_r15 import (
    run_skip_existing as _run_skip_existing,
)
from tests.forecasting_artifact_schema_support_r15 import (
    expected_acceptance,
    mutated_payload,
    selection_and_contract,
)
from tests.forecasting_well_selection_r2_support import LAUNCHERS


@pytest.mark.parametrize("mode", ("per_well", "multi_well"))
@pytest.mark.parametrize(
    ("case_name", "per_well", "multi_well"),
    OBSERVABLE_CASES,
)
def test_existing_artifact_contract_exhaustively_validates_duplicate_observables(
    tmp_path: Path,
    mode: WellMode,
    case_name: ObservableCase,
    per_well: bool,
    multi_well: bool,
) -> None:
    # Given: one independently absent/null/current/stale/wrong-shape observable.
    _selection, contract, stale_well = selection_and_contract("ganymede", mode)
    output_path = tmp_path / contract.filename
    payload = mutated_payload(case_name, contract, output_path, stale_well)
    accepted = expected_acceptance(mode, per_well, multi_well)

    # When: the public existing-artifact contract validates the payload.
    if accepted:
        observed = contract.validate_existing(payload, output_path)
        assert observed == contract.metadata()
    else:
        with pytest.raises(PreprocessingContractError) as raised:
            _ = contract.validate_existing(payload, output_path)
        assert raised.value.code == "well_selection_mismatch"


@pytest.mark.parametrize(("dataset_name", "script"), LAUNCHERS)
@pytest.mark.parametrize("mode", ("per_well", "multi_well"))
@pytest.mark.parametrize(
    ("case_name", "per_well", "multi_well"),
    OBSERVABLE_CASES,
)
def test_all_launchers_skip_existing_obey_full_observable_schema(
    tmp_path: Path,
    dataset_name: DatasetName,
    script: str,
    mode: WellMode,
    case_name: ObservableCase,
    per_well: bool,
    multi_well: bool,
) -> None:
    # Given: an exact existing result with one independently controlled observer.
    selection, contract, stale_well = selection_and_contract(dataset_name, mode)
    results_dir = tmp_path / dataset_name / mode / case_name
    artifact_path = results_dir / "lstm" / contract.filename
    artifact_path.parent.mkdir(parents=True)
    payload = mutated_payload(case_name, contract, artifact_path, stale_well)
    _ = artifact_path.write_text(json.dumps(payload, sort_keys=True))
    before = _file_snapshot(results_dir)

    # When: the real launcher traverses its public --skip-existing path.
    completed = _run_skip_existing(
        script,
        results_dir,
        mode,
        selection.selected_wells[0],
    )

    # Then: valid schemas skip; contradictory schemas fail without any write.
    accepted = expected_acceptance(mode, per_well, multi_well)
    assert (completed.returncode == 0) is accepted, completed.stdout + completed.stderr
    after = _file_snapshot(results_dir)
    if accepted:
        summary_path = Path("lstm") / f"summary_production_{dataset_name}.json"
        assert set(after) == {*before, summary_path}
        assert (
            after[artifact_path.relative_to(results_dir)]
            == before[artifact_path.relative_to(results_dir)]
        )
        assert b'"status": "skipped"' in after[summary_path]
    else:
        assert "well_selection_mismatch:" in completed.stdout + completed.stderr
        assert after == before
