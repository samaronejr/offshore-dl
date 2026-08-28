from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from offshore_dl.analysis.forecasting_repair_screening import (
    REQUIRED_CELL_FIELDS,
    ScreeningPlanError,
    ScreeningRequest,
    assert_collision_free,
    build_screening_plan,
    write_receipt,
    write_screening_outputs,
)
from offshore_dl.evaluation.scalar_metric import is_json_object, parse_json_value

ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "f7da5d232c41fcaf3c49e7d725498a9bb0304119"
SOURCE_TREE = "55de6ad59ad59b626e27a0f0a23fa43b7cecb543"
CAMPAIGN_ID = "rrv1-forecasting-20260827T120000Z"


def _plan(tmp_path: Path):
    return build_screening_plan(
        ScreeningRequest(
            ROOT,
            tmp_path / "external",
            SOURCE_COMMIT,
            CAMPAIGN_ID,
            include_optional_tcn=True,
            include_sd_confirmation=True,
        )
    )


def test_screening_plan_covers_the_bounded_nonclaim_matrix(tmp_path: Path) -> None:
    # Given: all bounded tiers are requested from the frozen commit-3 source.
    plan = _plan(tmp_path)

    # When: cells are grouped by their execution tier.
    cells = plan["cells"]
    mandatory = [cell for cell in cells if cell["tier"] == "mandatory_local"]
    confirmation = [cell for cell in cells if cell["tier"] == "sd_confirmation"]
    optional = [cell for cell in cells if cell["tier"] == "optional_sd_tcn"]

    # Then: cardinality, provenance, safety, identity, and isolation are exact.
    assert (len(mandatory), len(confirmation), len(optional)) == (40, 8, 20)
    assert all(REQUIRED_CELL_FIELDS <= cell.keys() for cell in cells)
    assert all(cell["seed"] == 42 for cell in cells)
    assert all(cell["source_commit"] == SOURCE_COMMIT for cell in cells)
    assert all(cell["repository_tree_hash"] == SOURCE_TREE for cell in cells)
    assert all("--screening-only" in cell["run_command"] for cell in cells)
    assert all("optuna" not in cell["run_command"].lower() for cell in cells)
    assert all(cell["checkpoint_path"] is None for cell in cells)
    assert all(cell["split_identity"]["status"] == "recorded_post_run" for cell in cells)
    assert {cell["preprocessing_profile"] for cell in confirmation} == {
        "A0_current_baseline",
        "${CANDIDATE_PROFILE}",
    }
    receipts_root = tmp_path / "external" / "receipts"
    assert all(
        Path(cell["receipt_path"]) == receipts_root / f"{cell['cell_id']}.receipt.json"
        for cell in cells
    )
    for key in ("cell_id", "result_root", "log_path", "receipt_path"):
        assert len({str(cell[key]) for cell in cells}) == len(cells)


def test_outputs_are_byte_deterministic_and_planning_mode_runs_nothing(
    tmp_path: Path,
) -> None:
    # Given: one immutable plan and an empty output directory.
    plan = _plan(tmp_path)
    first = tmp_path / "first"
    second = tmp_path / "second"

    # When: the four lightweight outputs are rendered twice.
    first_paths = write_screening_outputs(plan, first)
    second_paths = write_screening_outputs(plan, second)
    result = subprocess.run(
        ["bash", str(first_paths["commands"])],
        check=False,
        capture_output=True,
        text=True,
        env={key: value for key, value in os.environ.items() if key != "FORECASTING_SCREENING_EXECUTE"},
    )

    # Then: bytes match and the shell exits at its planning guard.
    assert all(
        first_paths[name].read_bytes() == second_paths[name].read_bytes()
        for name in first_paths
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "planning mode: not executing"
    assert not (tmp_path / "external" / "screening").exists()


def test_collision_and_receipt_contract_fail_closed(tmp_path: Path) -> None:
    # Given: a valid cell, a duplicate, and a synthetic validated artifact.
    plan = _plan(tmp_path)
    cell = plan["cells"][0]
    artifact = Path(str(cell["expected_artifact_path"]))
    artifact.parent.mkdir(parents=True)
    _ = artifact.write_text("{}\n", encoding="utf-8")
    payload = {
        "preprocessing_profile": cell["preprocessing_profile"],
        "split_fingerprint": "split-sha256",
        "screening_only": True,
        "claim_grade": False,
        "promotion_allowed": False,
    }

    # When/Then: duplicate paths are rejected and receipt fields are manifest-bound.
    with pytest.raises(ScreeningPlanError, match="collision"):
        assert_collision_free([cell, cell])
    receipt_path = write_receipt(cell, payload, "bounded command", 0, 1.25)
    receipt = parse_json_value(receipt_path.read_text(encoding="utf-8"))
    assert is_json_object(receipt)
    assert set(receipt) == {
        "artifact_path",
        "artifact_sha256",
        "cell_id",
        "claim_grade",
        "command",
        "duration_s",
        "exit_code",
        "preprocessing_profile",
        "promotion_allowed",
        "screening_only",
        "source_commit",
        "split_fingerprint",
    }
    assert receipt["source_commit"] == SOURCE_COMMIT
    assert (receipt["screening_only"], receipt["claim_grade"], receipt["promotion_allowed"]) == (True, False, False)
