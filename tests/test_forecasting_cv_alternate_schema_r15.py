from __future__ import annotations

import json
from pathlib import Path

import pytest

from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    WellMode,
)
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_artifact_schema_cases_r15 import (
    MALFORMED_CV_CASES,
    VALID_ALTERNATE_EVIDENCE,
    ObservableCase,
)
from tests.forecasting_artifact_launcher_support_r15 import (
    file_snapshot as _file_snapshot,
)
from tests.forecasting_artifact_launcher_support_r15 import (
    run_skip_existing as _run_skip_existing,
)
from tests.forecasting_artifact_schema_support_r15 import (
    mutated_payload,
    selection_and_contract,
)
from tests.forecasting_well_selection_r2_support import LAUNCHERS


@pytest.mark.parametrize("mode", ("per_well", "multi_well"))
@pytest.mark.parametrize("cv_case", MALFORMED_CV_CASES)
@pytest.mark.parametrize(("alternate_name", "result_evidence"), VALID_ALTERNATE_EVIDENCE)
def test_cv_alternate_direct_rejects_malformed_cv_with_valid_alternate_evidence(
    tmp_path: Path,
    mode: WellMode,
    cv_case: ObservableCase,
    alternate_name: str,
    result_evidence: ContractValue,
) -> None:
    # Given: malformed declared CV evidence and one valid alternate receipt.
    _selection, contract, stale_well = selection_and_contract("ganymede", mode)
    output_path = tmp_path / alternate_name / contract.filename
    payload = mutated_payload(cv_case, contract, output_path, stale_well)
    payload["result_evidence"] = result_evidence

    # When: the typed existing-artifact boundary validates the payload.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = contract.validate_existing(payload, output_path)

    # Then: alternate evidence never masks malformed or nonempty CV evidence.
    assert raised.value.code == "well_selection_mismatch"


@pytest.mark.parametrize(("dataset_name", "script"), LAUNCHERS)
@pytest.mark.parametrize("mode", ("per_well", "multi_well"))
@pytest.mark.parametrize("cv_case", MALFORMED_CV_CASES)
@pytest.mark.parametrize(("alternate_name", "result_evidence"), VALID_ALTERNATE_EVIDENCE)
def test_cv_alternate_launchers_reject_malformed_cv_with_valid_alternate_evidence(
    tmp_path: Path,
    dataset_name: DatasetName,
    script: str,
    mode: WellMode,
    cv_case: ObservableCase,
    alternate_name: str,
    result_evidence: ContractValue,
) -> None:
    # Given: a launcher-visible malformed CV receipt plus valid alternate evidence.
    selection, contract, stale_well = selection_and_contract(dataset_name, mode)
    results_dir = tmp_path / dataset_name / mode / cv_case / alternate_name
    artifact_path = results_dir / "lstm" / contract.filename
    artifact_path.parent.mkdir(parents=True)
    payload = mutated_payload(cv_case, contract, artifact_path, stale_well)
    payload["result_evidence"] = result_evidence
    _ = artifact_path.write_text(json.dumps(payload, sort_keys=True))
    before = _file_snapshot(results_dir)

    # When: the real launcher encounters that receipt through --skip-existing.
    completed = _run_skip_existing(
        script,
        results_dir,
        mode,
        selection.selected_wells[0],
    )

    # Then: it fails, never reports SKIP, and does not mutate output.
    combined_output = completed.stdout + completed.stderr
    assert completed.returncode != 0, combined_output
    assert "SKIP (exists)" not in combined_output
    assert "well_selection_mismatch:" in combined_output
    assert _file_snapshot(results_dir) == before


@pytest.mark.parametrize("mode", ("per_well", "multi_well"))
@pytest.mark.parametrize(("alternate_name", "result_evidence"), VALID_ALTERNATE_EVIDENCE)
def test_cv_alternate_direct_rejects_complete_cv_with_alternate_evidence(
    tmp_path: Path,
    mode: WellMode,
    alternate_name: str,
    result_evidence: ContractValue,
) -> None:
    # Given: a complete CV receipt that also carries a valid alternate receipt.
    _selection, contract, stale_well = selection_and_contract("ganymede", mode)
    output_path = tmp_path / alternate_name / contract.filename
    payload = mutated_payload("baseline", contract, output_path, stale_well)
    payload["result_evidence"] = result_evidence

    # When: the typed existing-artifact boundary validates the ambiguous payload.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = contract.validate_existing(payload, output_path)

    # Then: CV and alternate evidence are mutually exclusive modes.
    assert raised.value.code == "well_selection_mismatch"


@pytest.mark.parametrize(("dataset_name", "script"), LAUNCHERS)
@pytest.mark.parametrize("mode", ("per_well", "multi_well"))
@pytest.mark.parametrize(("alternate_name", "result_evidence"), VALID_ALTERNATE_EVIDENCE)
def test_cv_alternate_launchers_reject_complete_cv_with_alternate_evidence(
    tmp_path: Path,
    dataset_name: DatasetName,
    script: str,
    mode: WellMode,
    alternate_name: str,
    result_evidence: ContractValue,
) -> None:
    # Given: a launcher-visible complete CV receipt plus alternate evidence.
    selection, contract, stale_well = selection_and_contract(dataset_name, mode)
    results_dir = tmp_path / dataset_name / mode / "complete" / alternate_name
    artifact_path = results_dir / "lstm" / contract.filename
    artifact_path.parent.mkdir(parents=True)
    payload = mutated_payload("baseline", contract, artifact_path, stale_well)
    payload["result_evidence"] = result_evidence
    _ = artifact_path.write_text(json.dumps(payload, sort_keys=True))
    before = _file_snapshot(results_dir)

    # When: the real launcher reaches its --skip-existing boundary.
    completed = _run_skip_existing(
        script,
        results_dir,
        mode,
        selection.selected_wells[0],
    )

    # Then: it rejects the ambiguity without SKIP or output mutation.
    combined_output = completed.stdout + completed.stderr
    assert completed.returncode != 0, combined_output
    assert "SKIP (exists)" not in combined_output
    assert "well_selection_mismatch:" in combined_output
    assert _file_snapshot(results_dir) == before
