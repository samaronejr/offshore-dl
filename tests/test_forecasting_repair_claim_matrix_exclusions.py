"""Excluded wells must never be selected, rerun, or pinned (AV-T21-001)."""

from __future__ import annotations

import csv
from pathlib import Path

from src.offshore_dl.analysis.forecasting_repair_claim_exclusions import (
    load_excluded_wells,
)
from src.offshore_dl.analysis.forecasting_repair_claim_matrix import (
    generate_claim_package,
)
from tests.forecasting_repair_claim_matrix_fixtures import (
    diagnostic_rows,
    dominant_row,
    request,
    run_cli,
    write_diagnostics,
    write_inputs,
)

CONFIG_EXCLUDED_VOLVE = "NO_15_9-F-4_AH"
CONFIG_EXCLUDED_INNER_MONGOLIA = "56-14X"
SPARSE_EXCLUDED_VOLVE = "NO_15_9-F-5_AH"


def _generate_with(root: Path, extra: list[dict[str, str | int]]) -> list[dict[str, str]]:
    diagnostic, exclusions, decision = write_inputs(root)
    write_diagnostics(diagnostic, [*diagnostic_rows(), *extra])
    claim = request(root, decision, diagnostic, exclusions)
    generate_claim_package(claim)
    return list(csv.DictReader(claim.out_csv.open()))


def _sections(rows: list[dict[str, str]]) -> tuple[dict[str, str], list[dict[str, str]]]:
    representatives = {row["dataset"]: row["well"] for row in rows if row["section"] == "representatives"}
    matrix = [row for row in rows if row["section"] == "matrix"]
    return representatives, matrix


def test_excluded_set_unions_sparse_rows_and_config_well_policy() -> None:
    excluded = load_excluded_wells(Path("reports/dissertation_sparse_exclusions_2026-05.csv"))
    assert SPARSE_EXCLUDED_VOLVE in excluded["volve"]
    assert CONFIG_EXCLUDED_VOLVE in excluded["volve"]
    assert CONFIG_EXCLUDED_INNER_MONGOLIA in excluded["inner_mongolia"]
    assert {"57-14X", "57-15X"} <= excluded["inner_mongolia"]
    assert {"well_11", "well_2"} <= excluded["spe_berg"]


def test_config_excluded_well_loses_selection_despite_top_coverage(tmp_path: Path) -> None:
    rows = _generate_with(tmp_path, [dominant_row("volve", CONFIG_EXCLUDED_VOLVE, horizon) for horizon in (7, 14, 30, 90)])
    representatives, matrix = _sections(rows)
    assert representatives["volve"] == "NO_15_9-F-1_C"
    assert not [row for row in matrix if row["well"] == CONFIG_EXCLUDED_VOLVE]


def test_sparse_excluded_well_loses_selection_despite_top_coverage(tmp_path: Path) -> None:
    rows = _generate_with(tmp_path, [dominant_row("volve", SPARSE_EXCLUDED_VOLVE, horizon) for horizon in (7, 14, 30, 90)])
    representatives, matrix = _sections(rows)
    assert representatives["volve"] == "NO_15_9-F-1_C"
    assert not [row for row in matrix if row["well"] == SPARSE_EXCLUDED_VOLVE]


def test_inner_mongolia_config_exclusion_is_enforced(tmp_path: Path) -> None:
    rows = _generate_with(tmp_path, [dominant_row("inner_mongolia", CONFIG_EXCLUDED_INNER_MONGOLIA, horizon) for horizon in (7, 90)])
    representatives, matrix = _sections(rows)
    assert representatives["inner_mongolia"] == "54-16X"
    assert not [row for row in matrix if row["well"] == CONFIG_EXCLUDED_INNER_MONGOLIA]


def test_sparse_excluded_well_with_adequate_h90_coverage_gets_zero_rerun_rows(tmp_path: Path) -> None:
    rows = _generate_with(tmp_path, [dominant_row("volve", SPARSE_EXCLUDED_VOLVE, 90)])
    _, matrix = _sections(rows)
    assert not [row for row in matrix if row["well"] == SPARSE_EXCLUDED_VOLVE]
    assert not [row for row in matrix if row["well"] == SPARSE_EXCLUDED_VOLVE and row["horizon"] == "90"]
    disposed = [row for row in rows if row["section"] == "exclusions" and row["well"] == SPARSE_EXCLUDED_VOLVE]
    assert disposed and all(row["disposition"] == "excluded_sparse_data_coverage" for row in disposed)


def test_excluded_wells_never_reach_the_source_pin(tmp_path: Path) -> None:
    diagnostic, exclusions, decision = write_inputs(tmp_path)
    extra = [
        dominant_row("volve", CONFIG_EXCLUDED_VOLVE, 7),
        dominant_row("volve", SPARSE_EXCLUDED_VOLVE, 7),
        dominant_row("inner_mongolia", CONFIG_EXCLUDED_INNER_MONGOLIA, 7),
    ]
    write_diagnostics(diagnostic, [*diagnostic_rows(), *extra])
    claim = request(tmp_path, decision, diagnostic, exclusions)
    generate_claim_package(claim)
    pin = claim.pin_path.read_text()
    for well in (CONFIG_EXCLUDED_VOLVE, SPARSE_EXCLUDED_VOLVE, CONFIG_EXCLUDED_INNER_MONGOLIA):
        assert well not in pin
    assert "NO_15_9-F-1_C" in pin
    assert "54-16X" in pin


def test_cli_enforces_exclusions_end_to_end(tmp_path: Path) -> None:
    diagnostic, exclusions, decision = write_inputs(tmp_path)
    write_diagnostics(diagnostic, [*diagnostic_rows(), dominant_row("volve", CONFIG_EXCLUDED_VOLVE, 7)])
    outputs = (tmp_path / "m.csv", tmp_path / "m.md", tmp_path / "pin.md")
    result = run_cli(decision, outputs, diagnostic, exclusions)
    assert result.returncode == 0, result.stderr
    rows = list(csv.DictReader(outputs[0].open()))
    representatives, matrix = _sections(rows)
    assert representatives["volve"] == "NO_15_9-F-1_C"
    assert not [row for row in matrix if row["well"] == CONFIG_EXCLUDED_VOLVE]
