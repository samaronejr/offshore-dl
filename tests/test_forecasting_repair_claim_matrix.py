"""Priority partition, coverage, determinism and foundation separation."""

from __future__ import annotations

import csv
from pathlib import Path

from src.offshore_dl.analysis.forecasting_repair_claim_matrix import (
    generate_claim_package,
)
from tests.forecasting_repair_claim_matrix_fixtures import (
    MODELS,
    request,
    write_diagnostics,
    write_inputs,
)


def _generate(root: Path, decision: str = "PROMOTE") -> tuple[Path, Path]:
    diagnostic, exclusions, decision_path = write_inputs(root, decision)
    claim = request(root, decision_path, diagnostic, exclusions)
    generate_claim_package(claim)
    return claim.out_csv, claim.out_md


def test_promote_partitions_coverage_and_sparse_exclusions(tmp_path: Path) -> None:
    out_csv, out_md = _generate(tmp_path)
    rows = list(csv.DictReader(out_csv.open()))
    matrix = [row for row in rows if row["section"] == "matrix"]
    for model in MODELS:
        assert len([row for row in matrix if row["priority"] == "P0" and row["model"] == model]) == 16
    assert {row["priority"] for row in matrix} == {"P0", "P1", "P2"}
    assert not [
        row
        for row in matrix
        if row["horizon"] == "90" and row["well"] in {"57-14X", "57-15X", "well_11", "well_2", "NO_15_9-F-5_AH"}
    ]
    exclusions = [row for row in rows if row["section"] == "exclusions"]
    assert {(row["dataset"], row["well"]) for row in exclusions} >= {
        ("inner_mongolia", "57-14X"),
        ("spe_berg", "well_11"),
        ("volve", "NO_15_9-F-5_AH"),
    }
    assert "Foundation models (separate)" in out_md.read_text()
    assert "FORECASTING_CLAIM_GRADE_RERUN_READY" in out_md.read_text()


def test_representatives_are_deterministic_and_coverage_is_enforced(tmp_path: Path) -> None:
    diagnostic, exclusions, decision = write_inputs(tmp_path)
    rows = list(csv.DictReader(diagnostic.open()))
    for row in rows:
        if row["dataset"] == "volve" and row["well_or_group"] == "NO_15_9-F-11_H" and row["horizon"] == "7":
            row["n_train"] = "800"
        if row["dataset"] == "spe_berg" and row["well_or_group"] == "well_3" and row["horizon"] == "30":
            row["n_test"] = "10"
    write_diagnostics(diagnostic, rows)
    claim = request(tmp_path, decision, diagnostic, exclusions)
    generate_claim_package(claim)
    generated = list(csv.DictReader(claim.out_csv.open()))
    representatives = {row["dataset"]: row["well"] for row in generated if row["section"] == "representatives"}
    assert representatives == {
        "ganymede": "49/22-Z01Z",
        "volve": "NO_15_9-F-11_H",
        "spe_berg": "well_1",
        "inner_mongolia": "54-16X",
    }
    assert not [
        row
        for row in generated
        if row["section"] == "matrix"
        and row["dataset"] == "spe_berg"
        and row["well"] == "well_3"
        and row["horizon"] == "30"
    ]


def test_two_promote_runs_are_byte_identical(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    first_csv, first_md = _generate(first)
    second_csv, second_md = _generate(second)
    assert first_csv.read_bytes() == second_csv.read_bytes()
    assert first_md.read_bytes() == second_md.read_bytes()


def test_foundation_models_stay_separate_from_trained_rows(tmp_path: Path) -> None:
    out_csv, _ = _generate(tmp_path)
    rows = list(csv.DictReader(out_csv.open()))
    foundation = [row for row in rows if row["section"] == "foundation_models"]
    assert {row["model"] for row in foundation} == {"chronos", "timesfm", "tirex"}
    assert all(row["profile"] == "A0_current_baseline" for row in foundation)
    assert all(row["priority"] == "" for row in foundation)
    matrix = [row for row in rows if row["section"] == "matrix"]
    assert {row["model"] for row in matrix} == set(MODELS)


def test_promote_emits_source_pin_document(tmp_path: Path) -> None:
    diagnostic, exclusions, decision = write_inputs(tmp_path)
    claim = request(tmp_path, decision, diagnostic, exclusions)
    generate_claim_package(claim)
    pin = claim.pin_path.read_text()
    assert "a" * 40 in pin
    assert "b" * 40 in pin
    assert "A2_per_well_robust" in pin
    assert "rrv1-forecasting-20260827T120000Z" in pin
    assert "NOT_LAUNCHED" in pin
