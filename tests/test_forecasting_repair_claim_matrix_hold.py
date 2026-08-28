"""HOLD refusal, fail-closed input handling and the CLI surface."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.offshore_dl.analysis.forecasting_repair_claim_matrix import (
    ClaimMatrixError,
    generate_claim_package,
)
from tests.forecasting_repair_claim_matrix_fixtures import (
    ENV,
    SCRIPT,
    request,
    run_cli,
    write_diagnostics,
    write_inputs,
)


def test_hold_emits_stub_without_matrix(tmp_path: Path) -> None:
    diagnostic, exclusions, decision = write_inputs(tmp_path, "HOLD")
    reasons = [
        "cross_venue_confirmation_unavailable",
        "integrity_gate_failed",
        "insufficient_effect_size",
    ]
    _ = decision.write_text(json.dumps({"decision": "HOLD", "hold_reasons": reasons}))
    claim = request(tmp_path, decision, diagnostic, exclusions)
    generate_claim_package(claim)
    stub = claim.out_md.read_text()
    assert not claim.out_csv.exists()
    assert "FORECASTING_PROFILE_HOLD" in stub
    for reason in reasons:
        assert reason in stub
    assert not claim.pin_path.exists()


def test_hold_removes_a_stale_matrix_from_an_earlier_promote(tmp_path: Path) -> None:
    diagnostic, exclusions, decision = write_inputs(tmp_path)
    claim = request(tmp_path, decision, diagnostic, exclusions)
    generate_claim_package(claim)
    assert claim.out_csv.exists() and claim.pin_path.exists()

    _ = decision.write_text(json.dumps({"decision": "HOLD", "hold_reasons": ["integrity_gate_failed"]}))
    generate_claim_package(claim)
    assert not claim.out_csv.exists()
    assert not claim.pin_path.exists()
    assert "FORECASTING_PROFILE_HOLD" in claim.out_md.read_text()


def test_invalid_decision_is_rejected(tmp_path: Path) -> None:
    diagnostic, exclusions, decision = write_inputs(tmp_path)
    _ = decision.write_text('{"decision":"MAYBE"}')
    with pytest.raises(ClaimMatrixError, match="decision"):
        generate_claim_package(request(tmp_path, decision, diagnostic, exclusions))


def test_cli_rejects_malformed_diagnostic_without_outputs(tmp_path: Path) -> None:
    diagnostic, exclusions, decision = write_inputs(tmp_path)
    _ = diagnostic.write_text(
        "dataset,horizon,mode,well_or_group,n_train,n_test\nganymede,seven,multi_well,,1000,300\n"
    )
    outputs = (tmp_path / "bad.csv", tmp_path / "bad.md", tmp_path / "bad-pin.md")
    result = run_cli(decision, outputs, diagnostic, exclusions)
    assert result.returncode != 0
    assert "horizon" in result.stderr
    assert not any(path.exists() for path in outputs)


def test_cli_default_inputs_drive_promote_and_hold_surfaces(tmp_path: Path) -> None:
    diagnostic, exclusions, decision = write_inputs(tmp_path)
    outputs = (tmp_path / "matrix.csv", tmp_path / "matrix.md", tmp_path / "pin.md")
    promote = run_cli(decision, outputs, diagnostic, exclusions)
    assert promote.returncode == 0, promote.stderr
    assert outputs[0].exists() and outputs[2].exists()

    hold_decision = tmp_path / "hold.json"
    _ = hold_decision.write_text(json.dumps({"decision": "HOLD", "hold_reasons": ["integrity_gate_failed"]}))
    hold_outputs = (tmp_path / "hold.csv", tmp_path / "hold.md", tmp_path / "hold-pin.md")
    held = run_cli(hold_decision, hold_outputs, diagnostic, exclusions)
    assert held.returncode == 0, held.stderr
    assert not hold_outputs[0].exists()
    assert "integrity_gate_failed" in hold_outputs[1].read_text()


def test_cli_accepts_the_mandated_minimal_surface(tmp_path: Path) -> None:
    diagnostic, exclusions, decision = write_inputs(tmp_path)
    out_csv, out_md = tmp_path / "matrix.csv", tmp_path / "matrix.md"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--selected-profile",
            "A2_per_well_robust",
            "--decision-json",
            str(decision),
            "--out-csv",
            str(out_csv),
            "--out-md",
            str(out_md),
            "--source-commit",
            "deadbeef",
            "--source-tree",
            "feedface",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={
            **ENV,
            "FORECASTING_DIAGNOSTIC_CSV": str(diagnostic),
            "FORECASTING_SPARSE_EXCLUSIONS": str(exclusions),
        },
    )
    assert result.returncode == 0, result.stderr
    assert out_csv.exists()
    assert (tmp_path / "reports/forecasting_repair/forecasting_claim_grade_source_pin.md").exists()


def test_cli_refuses_a_matrix_when_coverage_counts_are_absent(tmp_path: Path) -> None:
    diagnostic, exclusions, decision = write_inputs(tmp_path)
    rows = list(csv.DictReader(diagnostic.open()))
    for row in rows:
        row["n_train"] = ""
    write_diagnostics(diagnostic, rows)
    outputs = (tmp_path / "matrix.csv", tmp_path / "matrix.md", tmp_path / "pin.md")
    result = run_cli(decision, outputs, diagnostic, exclusions)
    assert result.returncode != 0
    assert "representative" in result.stderr
    assert not outputs[0].exists()
