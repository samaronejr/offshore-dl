"""Closure tooling coverage: scope-aware matrix, new dispositions,
cumulative cross-campaign budget reporting, multi-chunk resume evidence,
and the MANIFEST.sha256 bundle path.

Real read-only fixtures: the campaign-2 retrieved artifacts under
results/fhpo-20260916T193836Z/r7-preflight/ (8 cells, all killed_walltime,
3 completed volve trials, stale RUNNING rows) and the campaign-1 sealed
bundle under .omo/evidence/forecasting-hpo-sdumont2/fhpo-20260916T035856Z/.
Synthetic fixtures cover only states no real artifact exhibits:
finalize_blocked, NO_TRIAL_FITS, a successful artifact_ready + oracle
ACCEPT, and multi-chunk monotonic progression.
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/forecasting_hpo_sd2_launch"
REPORT = LAUNCH / "closure_report.py"

from tests.test_fhpo_tools import (
    CAMPAIGN_ID,
    REAL_CAMPAIGN,
    REAL_MANIFEST,
    load_json,
    place_cell,
    save_json,
    tools,
)
from tests.test_fhpo_tools import (
    run_cli as run_tools,
)

C1_BUNDLE = (
    ROOT / ".omo/evidence/forecasting-hpo-sdumont2/fhpo-20260916T035856Z"
)
C1_COLLECT = C1_BUNDLE / "final-collect"
C1_ACCOUNTING = C1_BUNDLE / "accounting" / "s0-chunk-01.json"
C2_ROOT = ROOT / "results/fhpo-20260916T193836Z"
C2_PREFLIGHT = C2_ROOT / "r7-preflight"
R8_BUDGET = ROOT / ".omo/evidence/forecasting-hpo-refly/task-r8-budget.json"
R7_SACCT = (
    ROOT / ".omo/evidence/forecasting-hpo-refly/task-r7-sacct-final.txt"
)


def run_report(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(REPORT), *args],
        capture_output=True, text=True, timeout=120, check=False,
    )


@pytest.fixture
def bundle(tmp_path: Path) -> Path:
    """A bound-campaign evidence root with the real scoped manifest and
    campaign (same construction as tests.test_fhpo_tools.bundle)."""
    evid = tmp_path / "evid"
    evid.mkdir()
    campaign = load_json(REAL_CAMPAIGN)
    campaign["campaign"] = CAMPAIGN_ID
    campaign["remote"]["root"] = (
        "/scratch/hubdigital_coppe/samarone.lima/" + CAMPAIGN_ID
    )
    manifest = load_json(REAL_MANIFEST)
    manifest["campaign"] = CAMPAIGN_ID
    manifest_path = save_json(evid / "manifest.json", manifest)
    campaign["manifest"]["sha256"] = tools.sha256_file(manifest_path)
    save_json(evid / "campaign.json", campaign)
    return evid


def make_receipt(
    index: int,
    chunk: int,
    attempt: int,
    *,
    disposition: str,
    total: int,
    complete: int,
    running: int = 0,
    pruned: int = 0,
    failed: int = 0,
    waiting: int = 0,
    distinct: int | None = None,
    exit_code: int = 0,
    chunk_role: str | None = None,
    plan_reason: str | None = None,
    final_eval: bool = False,
    stage: str = "s1",
) -> dict:
    """A synthetic fhpo-cell-receipt-v1-shaped row."""
    return {
        "schema": "fhpo-cell-receipt-v1",
        "array_index": index,
        "cell_id": "fhpo-v1/A1_missing_robust/S4/lstm",
        "campaign": CAMPAIGN_ID,
        "stage": stage,
        "chunk_index": chunk,
        "attempt": attempt,
        "disposition": disposition,
        "exit_code": exit_code,
        "chunk_role": chunk_role,
        "plan_reason": plan_reason,
        "final_eval": final_eval,
        "n_trials_total": total,
        "n_trials_complete": complete,
        "n_trials_pruned": pruned,
        "n_trials_failed": failed,
        "n_trials_running": running,
        "n_trials_waiting": waiting,
        "n_trials_distinct": total if distinct is None else distinct,
        "attempted_cumulative": total,
        "compute_commit": "e34dd06ff609bf883f0095c8f5964adeb356b8c3",
    }


def _receipt_path(evid: Path, index: int, chunk: int, attempt: int,
                  *, preflight: bool = False) -> Path:
    base = evid / "receipts" / "preflight" if preflight else evid / "receipts"
    # Keep receipt-path integer coercion/padding aligned with existing artifacts.
    return base / ("cell-%02d.chunk-%02d.attempt-%d.json"  # noqa: UP031
                   % (index, chunk, attempt))


def _read_matrix(path: Path) -> tuple:
    """Parse matrix.csv into (data_rows, outcome_rows) as dict lists."""
    rows = list(csv.reader(io.StringIO(path.read_text())))
    marker = rows.index(["cell_outcomes"])
    data_header, outcome_header = rows[0], rows[marker + 1]
    data = [dict(zip(data_header, row)) for row in rows[1:marker] if row]
    outcomes = [
        dict(zip(outcome_header, row))
        for row in rows[marker + 2:]
        if row
    ]
    return data, outcomes


def _c2_evid(tmp_path: Path) -> Path:
    """Synthetic evid root binding the REAL campaign-2 campaign/manifest to
    the REAL retrieved r7-preflight receipts and study DBs (read-only
    sources; copies land in tmp)."""
    evid = tmp_path / "c2-evid"
    evid.mkdir()
    shutil.copy(C2_ROOT / "campaign.json", evid / "campaign.json")
    shutil.copy(C2_ROOT / "manifest.json", evid / "manifest.json")
    receipts = evid / "receipts" / "preflight"
    receipts.mkdir(parents=True)
    for path in sorted(C2_PREFLIGHT.glob("receipts/preflight/*.json")):
        shutil.copy(path, receipts / path.name)
    optuna = evid / "preflight" / "optuna"
    optuna.mkdir(parents=True)
    for path in sorted(C2_PREFLIGHT.glob("preflight/optuna/*.db")):
        shutil.copy(path, optuna / path.name)
    return evid


# --------------------------------------------------------------- cumulative


def test_close_cumulative_budget_reporting(bundle: Path) -> None:
    """Gap 3: campaign-scoped spend is 0.0 h while 206.715556 GPU-h is
    already consumed cross-campaign; classification.json must show both,
    labelled, with per-source accounting provenance. The r8 budget audit
    embeds both prior campaigns' canonical rows under
    consumed.campaigns[].production_accounting_rows."""
    result = run_tools(
        "close", "--evid", str(bundle),
        "--prior-accounting", str(R8_BUDGET),
    )
    assert result.returncode == 0, result.stderr
    report = load_json(bundle / "classification.json")
    assert report["consumed_seconds"] == 0
    assert report["consumed_hours"] == 0.0
    assert report["prior_consumed_seconds"] == 175481 + 568695
    assert report["cumulative_consumed_seconds"] == 744176
    assert report["cumulative_consumed_hours"] == pytest.approx(
        206.715556, abs=1e-4
    )
    assert report["cumulative_consumed_hours"] > report["gate_hours"]
    sources = report["accounting_sources"]
    assert len(sources) == 1
    assert sources[0]["scope"] == "prior_campaign"
    assert len(sources[0]["sha256"]) == 64
    assert sources[0]["elapsed_seconds"] == 744176
    assert sources[0]["rows"] == 16


def test_close_cumulative_two_canonical_sources(bundle: Path) -> None:
    """Two canonical JSON sources sum independently: campaign-1's sealed
    accounting plus a canonical campaign-2 row file."""
    c2_rows = json.loads(R8_BUDGET.read_text())["consumed"]["campaigns"][1][
        "production_accounting_rows"
    ]
    c2_file = save_json(bundle / "c2-accounting.json", c2_rows)
    result = run_tools(
        "close", "--evid", str(bundle),
        "--prior-accounting", str(C1_ACCOUNTING),
        "--prior-accounting", str(c2_file),
    )
    assert result.returncode == 0, result.stderr
    report = load_json(bundle / "classification.json")
    assert report["prior_consumed_seconds"] == 175481 + 568695
    assert report["cumulative_consumed_seconds"] == 744176
    sources = report["accounting_sources"]
    assert len(sources) == 2
    assert sources[0]["elapsed_seconds"] == 175481
    assert sources[1]["elapsed_seconds"] == 568695


def test_close_cumulative_sacct_source(bundle: Path) -> None:
    """A canonical 11-field .sacct.txt is accepted as a prior source."""
    result = run_tools(
        "close", "--evid", str(bundle),
        "--prior-accounting",
        str(C1_BUNDLE / "accounting" / "s0-chunk-01.sacct.txt"),
    )
    assert result.returncode == 0, result.stderr
    report = load_json(bundle / "classification.json")
    assert report["prior_consumed_seconds"] == 175481
    assert report["cumulative_consumed_seconds"] == 175481


def test_close_prior_source_rejects_noncanonical_sacct(bundle: Path) -> None:
    """The r7 sacct dump is a different 10-field shape (HH:MM:SS elapsed);
    it must be rejected loudly, never silently summed as zero."""
    result = run_tools(
        "close", "--evid", str(bundle),
        "--prior-accounting", str(R7_SACCT),
    )
    assert result.returncode == tools.EXIT_EVIDENCE
    assert "MALFORMED_SACCT_ROW" in result.stderr


def test_close_prior_source_duplicate_rejected(bundle: Path) -> None:
    """The same file twice would double-count spend; refuse it."""
    result = run_tools(
        "close", "--evid", str(bundle),
        "--prior-accounting", str(C1_ACCOUNTING),
        "--prior-accounting", str(C1_ACCOUNTING),
    )
    assert result.returncode == tools.EXIT_EVIDENCE
    assert "ACCOUNTING_SOURCE_DUPLICATE" in result.stderr


def test_close_cumulative_defaults_to_campaign_scope(bundle: Path) -> None:
    """Without --prior-accounting the cumulative figure equals the
    campaign-scoped one (never silently invents prior spend)."""
    assert run_tools("close", "--evid", str(bundle)).returncode == 0
    report = load_json(bundle / "classification.json")
    assert report["prior_consumed_seconds"] == 0
    assert report["cumulative_consumed_seconds"] == report["consumed_seconds"]


# ------------------------------------------------------- scope-aware close


def test_close_scoped_campaign_closes_when_fully_accounted(
    bundle: Path,
) -> None:
    """Gap 5: a scoped campaign can close - validated cells plus cleanly
    excluded cells plus an observed declared refusal account for all 8."""
    place_cell(bundle, 1)
    place_cell(bundle, 2)
    place_cell(bundle, 3)
    assert run_tools("validate", "--evid", str(bundle)).returncode == 0
    # Cell 0's declared refusal, observed: NO_TRIAL_FITS receipts up to the
    # derived science ceiling (39).
    for chunk in (1, 38, 39):
        save_json(
            _receipt_path(bundle, 0, chunk, 1),
            make_receipt(
                0, chunk, 1,
                disposition="chunk_exhausted",
                total=0, complete=0,
                chunk_role="trial", plan_reason="NO_TRIAL_FITS",
            ),
        )
    assert run_tools("close", "--evid", str(bundle)).returncode == 0
    report = load_json(bundle / "classification.json")
    assert report["classification"] == "CLOSED"
    assert report["validated"] == 3
    assert report["excluded_cells"] == [4, 5, 6, 7]
    assert report["expected_refusal_cells"] == [0]
    assert report["unaccounted_cells"] == []
    assert report["missing_cells"] == [0, 4, 5, 6, 7]  # legacy semantics
    statuses = {
        row["array_index"]: row["status"] for row in report["cell_outcomes"]
    }
    assert statuses[0] == "expected_refusal"
    assert statuses[4] == "excluded_infeasible"
    assert statuses[1] == "accepted_with_artifact"


def test_close_expected_refusal_unresolved_is_unaccounted(
    bundle: Path,
) -> None:
    """A declared refusal with no refusal receipt yet is honestly
    unaccounted - NOT_CLOSED, never silently counted as refused."""
    place_cell(bundle, 1)
    place_cell(bundle, 2)
    place_cell(bundle, 3)
    assert run_tools("validate", "--evid", str(bundle)).returncode == 0
    assert run_tools("close", "--evid", str(bundle)).returncode == 0
    report = load_json(bundle / "classification.json")
    assert report["classification"] == "NOT_CLOSED"
    assert report["unaccounted_cells"] == [0]
    assert report["expected_refusal_cells"] == []
    outcome = {
        row["array_index"]: row for row in report["cell_outcomes"]
    }[0]
    assert outcome["status"] == "not_attempted"
    assert outcome["scope_consistent"] == "unresolved"


def test_close_excluded_cell_with_receipts_is_violation(bundle: Path) -> None:
    """An excluded cell that produced a receipt is reported by what it did
    and flagged scope_consistent=violated - never relabelled excluded."""
    save_json(
        _receipt_path(bundle, 4, 1, 1),
        make_receipt(4, 1, 1, disposition="killed_walltime",
                     total=1, complete=0, running=1, exit_code=138),
    )
    assert run_tools("close", "--evid", str(bundle)).returncode == 0
    report = load_json(bundle / "classification.json")
    assert report["scope_violations"] == [4]
    outcome = {
        row["array_index"]: row for row in report["cell_outcomes"]
    }[4]
    assert outcome["status"] == "attempted_open"
    assert outcome["scope_consistent"] == "violated"


# ------------------------------------------------------------- dispositions


def test_close_finalize_blocked_is_terminal_not_resubmittable(
    bundle: Path,
) -> None:
    """Gap 2: finalize_blocked (exit 74) is terminal, never collapsed into
    generic failure or resubmittable chunk_exhausted."""
    save_json(
        _receipt_path(bundle, 1, 30, 1),
        make_receipt(
            1, 30, 1,
            disposition="finalize_blocked", exit_code=74,
            total=30, complete=24, running=6,
            chunk_role="finalize",
            plan_reason="INSUFFICIENT_EVALUATED=24<25",
        ),
    )
    save_json(
        _receipt_path(bundle, 2, 5, 1),
        make_receipt(2, 5, 1, disposition="chunk_exhausted",
                     total=12, complete=12,
                     chunk_role="finalize",
                     plan_reason="FINALIZE_NO_WALLTIME"),
    )
    assert run_tools("close", "--evid", str(bundle)).returncode == 0
    report = load_json(bundle / "classification.json")
    outcomes = {
        row["array_index"]: row for row in report["cell_outcomes"]
    }
    assert outcomes[1]["status"] == "attempted_but_rejected"
    assert outcomes[1]["terminal"] is True
    assert "finalize_blocked" in outcomes[1]["reason"]
    assert outcomes[2]["status"] == "attempted_open"
    assert outcomes[2]["terminal"] is False
    # failed-indices agrees: finalize_blocked lands in exhausted labelled
    # terminal, while chunk_exhausted stays resubmittable.
    result = run_tools(
        "failed-indices", "--evid", str(bundle), "--stage", "s1",
        "--chunk", "30",
    )
    assert result.returncode == 0, result.stderr
    indices = json.loads(result.stdout)
    assert indices["exhausted"] == [1]
    assert indices["resubmit"] == []
    assert indices["reasons"]["1"] == "terminal:finalize_blocked"


def test_failed_indices_chunk_exhausted_stays_resubmittable(
    bundle: Path,
) -> None:
    save_json(
        _receipt_path(bundle, 2, 5, 1),
        make_receipt(2, 5, 1, disposition="chunk_exhausted",
                     total=12, complete=12, plan_reason="NO_TRIAL_FITS"),
    )
    result = run_tools(
        "failed-indices", "--evid", str(bundle), "--stage", "s1",
        "--chunk", "5",
    )
    assert result.returncode == 0, result.stderr
    indices = json.loads(result.stdout)
    assert indices["resubmit"] == [2]
    assert indices["exhausted"] == []


# ---------------------------------------------------------------- matrix


def test_matrix_scope_statuses_all_eight_cells(bundle: Path) -> None:
    """Gap 1: matrix.csv carries a row for ALL EIGHT cells; statuses
    distinguish accepted / rejected / expected-refusal / excluded, and the
    excluded rows carry the scope reason text."""
    # Cells 2 and 3 accepted; cell 1 attempted and terminally rejected
    # (finalize_blocked); cell 0 observed in its declared refusal; cells
    # 4-7 declared excluded.
    place_cell(bundle, 2)
    place_cell(bundle, 3)
    assert run_tools("validate", "--evid", str(bundle)).returncode == 0
    for chunk in (1, 39):
        save_json(
            _receipt_path(bundle, 0, chunk, 1),
            make_receipt(0, chunk, 1, disposition="chunk_exhausted",
                         total=0, complete=0, chunk_role="trial",
                         plan_reason="NO_TRIAL_FITS"),
        )
    save_json(
        _receipt_path(bundle, 1, 30, 1),
        make_receipt(1, 30, 1, disposition="finalize_blocked",
                     exit_code=74, total=30, complete=24, running=6,
                     chunk_role="finalize",
                     plan_reason="INSUFFICIENT_EVALUATED=24<25"),
    )
    out_dir = bundle / "report"
    result = run_report("--evid", str(bundle), "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stderr
    data, outcomes = _read_matrix(out_dir / "matrix.csv")
    assert len(outcomes) == 8
    by_index = {int(row["array_index"]): row for row in outcomes}
    assert by_index[0]["status"] == "expected_refusal"
    assert by_index[0]["declared_scope"] == "expected_refusal"
    assert by_index[0]["scope_consistent"] == "consistent"
    for index in (4, 5, 6, 7):
        assert by_index[index]["status"] == "excluded_infeasible"
        assert by_index[index]["declared_scope"] == "excluded_infeasible"
        assert "infeasible" in by_index[index]["reason"]
        assert by_index[index]["terminal"] == "true"
    assert by_index[1]["status"] == "attempted_but_rejected"
    assert by_index[1]["latest_disposition"] == "finalize_blocked"
    assert by_index[1]["latest_exit_code"] == "74"
    assert by_index[1]["latest_chunk_role"] == "finalize"
    assert by_index[1]["terminal"] == "true"
    assert by_index[2]["status"] == "accepted_with_artifact"
    assert by_index[3]["status"] == "accepted_with_artifact"
    # Data rows exist only for accepted cells and carry real metrics.
    assert {int(row["array_index"]) for row in data} == {2, 3}
    for row in data:
        assert row["status"] == "accepted_with_artifact"
        assert row["test_mae"] and row["best_params"]
        assert row["n_trials_attempted"] == "30"
        assert row["n_trials_complete"] == "30"


def test_matrix_chunk_progression_and_stale_running(bundle: Path) -> None:
    """Gap 4: per-chunk progression of n_trials_total and COMPLETE; a stale
    RUNNING row grows attempted but never reads as completed work."""
    save_json(
        _receipt_path(bundle, 3, 1, 1),
        make_receipt(3, 1, 1, disposition="killed_walltime",
                     exit_code=138, total=1, complete=0, running=1,
                     chunk_role="trial"),
    )
    save_json(
        _receipt_path(bundle, 3, 2, 1),
        make_receipt(3, 2, 1, disposition="killed_walltime",
                     exit_code=138, total=2, complete=0, running=2,
                     chunk_role="trial"),
    )
    out_dir = bundle / "report"
    result = run_report("--evid", str(bundle), "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stderr
    _data, outcomes = _read_matrix(out_dir / "matrix.csv")
    row = {int(r["array_index"]): r for r in outcomes}[3]
    assert row["n_trials_attempted"] == "2"
    assert row["n_trials_complete"] == "0"
    assert row["n_trials_running"] == "2"
    assert "science:01.1=1/0/1" in row["chunk_progression"]
    assert "science:02.1=2/0/2" in row["chunk_progression"]
    summary = (out_dir / "campaign-summary.md").read_text()
    assert "attempted_monotonic=True" in summary
    assert "complete_strictly_increasing=False" in summary


def test_matrix_multi_chunk_monotonic_progression(bundle: Path) -> None:
    """Synthetic multi-chunk resume: COMPLETE strictly increases per chunk
    (the pre-registered resume proof shape)."""
    for chunk, (total, complete, running) in enumerate(
        [(2, 1, 1), (3, 2, 1), (3, 3, 0)], start=1
    ):
        save_json(
            _receipt_path(bundle, 2, chunk, 1, preflight=True),
            make_receipt(
                2, chunk, 1, disposition="artifact_ready",
                total=total, complete=complete, running=running,
                chunk_role="trial" if chunk < 3 else "finalize",
                final_eval=chunk == 3, stage="s0",
            ),
        )
    out_dir = bundle / "report"
    result = run_report("--evid", str(bundle), "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stderr
    _data, outcomes = _read_matrix(out_dir / "matrix.csv")
    row = {int(r["array_index"]): r for r in outcomes}[2]
    assert "preflight:01.1=2/1/1" in row["chunk_progression"]
    assert "preflight:03.1=3/3/0" in row["chunk_progression"]
    summary = (out_dir / "campaign-summary.md").read_text()
    assert "complete_strictly_increasing=True" in summary


def test_matrix_expected_refusal_mismatch_is_violation(bundle: Path) -> None:
    """A declared refusal that produced an artifact instead is reported by
    what it did, flagged violated - the declaration never hides reality."""
    place_cell(bundle, 0)
    assert run_tools("validate", "--evid", str(bundle),
                     "--cell", "0").returncode == 0
    out_dir = bundle / "report"
    result = run_report("--evid", str(bundle), "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stderr
    _data, outcomes = _read_matrix(out_dir / "matrix.csv")
    row = {int(r["array_index"]): r for r in outcomes}[0]
    assert row["status"] == "accepted_with_artifact"
    assert row["scope_consistent"] == "violated"


@pytest.mark.parametrize("unreadable,expected", [
    (0, ""), (1, "unreadable_receipts:1"), (2, "unreadable_receipts:2"),
])
def test_matrix_unreadable_receipt_counts_preserve_inputs(
    bundle: Path, unreadable: int, expected: str,
) -> None:
    save_json(
        _receipt_path(bundle, 2, 2, 1),
        make_receipt(2, 2, 1, disposition="chunk_exhausted", total=1,
                     complete=1, chunk_role="trial"),
    )
    for namespace in range(unreadable):
        path = _receipt_path(bundle, 2, 1, 1, preflight=namespace == 1)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{" if namespace == 0 else "[]", encoding="utf-8")
    before = {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}

    outcome = tools.cell_closure_status(tools.load_bundle(bundle), 2)
    assert outcome["anomalies"] == ([expected] if expected else [])
    assert outcome["status"] == "attempted_open"
    assert outcome["terminal"] is False
    assert {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()} == before

    out_dir = bundle / "report"
    result = run_report("--evid", str(bundle), "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stderr
    _data, outcomes = _read_matrix(out_dir / "matrix.csv")
    row = {int(r["array_index"]): r for r in outcomes}[2]
    assert row["anomalies"] == expected
    assert row["status"] == "attempted_open"
    assert all((bundle / path).read_bytes() == content for path, content in before.items())


# --------------------------------------------------------- real fixtures


def test_matrix_real_c2_preflight_receipts(tmp_path: Path) -> None:
    """REAL campaign-2 fixture: 8 killed_walltime receipts, 3 completed
    volve trials, stale RUNNING rows - reported, never conflated."""
    evid = _c2_evid(tmp_path)
    out_dir = tmp_path / "report"
    result = run_report("--evid", str(evid), "--out-dir", str(out_dir))
    assert result.returncode == 0, result.stderr
    data, outcomes = _read_matrix(out_dir / "matrix.csv")
    assert data == []
    assert len(outcomes) == 8
    by_index = {int(row["array_index"]): row for row in outcomes}
    for index, expected in ((0, (1, 0, 1)), (1, (2, 1, 1)),
                            (2, (2, 1, 1)), (3, (2, 1, 1)),
                            (4, (1, 0, 1)), (5, (1, 0, 1)),
                            (6, (1, 0, 1)), (7, (1, 0, 1))):
        row = by_index[index]
        total, complete, running = expected
        assert row["latest_disposition"] == "killed_walltime"
        assert row["latest_exit_code"] == "138"
        assert row["status"] == "attempted_open"
        assert row["n_trials_attempted"] == str(total)
        assert row["n_trials_complete"] == str(complete)
        assert row["n_trials_running"] == str(running)
        assert row["db_consistent"] == "True"
    # Cells 1-3 hold one genuinely COMPLETE trial each; cells 0,4-7 hold
    # only a stale RUNNING row - the matrix must show that difference.
    assert by_index[1]["n_trials_complete"] == "1"
    assert by_index[0]["n_trials_complete"] == "0"


def test_matrix_real_c1_sealed_bundle(tmp_path: Path) -> None:
    """REAL campaign-1 sealed final-collect: 4 oracle rejects + 4
    killed_walltime, elapsed seconds matching the sealed sacct."""
    out_dir = tmp_path / "c1-report"
    result = run_report(
        "--evid", str(C1_COLLECT), "--out-dir", str(out_dir)
    )
    assert result.returncode == 0, result.stderr
    data, outcomes = _read_matrix(out_dir / "matrix.csv")
    assert data == []
    assert len(outcomes) == 8
    by_index = {int(row["array_index"]): row for row in outcomes}
    for index in range(4):
        assert by_index[index]["status"] == "attempted_but_rejected"
        assert by_index[index]["latest_disposition"] == "failed_execution"
        assert by_index[index]["latest_exit_code"] == "72"
        assert "error_payload" in by_index[index]["reason"]
    for index in range(4, 8):
        assert by_index[index]["status"] == "attempted_open"
        assert by_index[index]["latest_disposition"] == "killed_walltime"
        assert by_index[index]["n_trials_complete"] == "0"
        assert by_index[index]["n_trials_running"] == "1"
    assert by_index[0]["elapsed_s"] == "22586"
    assert by_index[7]["elapsed_s"] == "27883"
    summary = (out_dir / "campaign-summary.md").read_text()
    assert "619172" in summary  # the s0 array job in the sealed journal


# --------------------------------------------------------------- manifest


def test_manifest_sha256_verifies_end_to_end(bundle: Path) -> None:
    """The bundle hashing path: MANIFEST.sha256 over a fixture bundle
    verifies 100% on sha256sum -c, like the sealed 806/806."""
    save_json(bundle / "receipts" / "cell-00.chunk-01.attempt-1.json",
              make_receipt(0, 1, 1, disposition="chunk_exhausted",
                           total=0, complete=0, plan_reason="NO_TRIAL_FITS"))
    result = run_report("--evid", str(bundle), "--emit", "manifest")
    assert result.returncode == 0, result.stderr
    manifest = bundle / "MANIFEST.sha256"
    assert manifest.is_file()
    lines = [
        line for line in manifest.read_text().splitlines() if line.strip()
    ]
    assert "MANIFEST.sha256" not in manifest.read_text()
    check = subprocess.run(
        ["sha256sum", "-c", "MANIFEST.sha256"],
        cwd=str(bundle), capture_output=True, text=True, timeout=120,
        check=False,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    oks = [line for line in check.stdout.splitlines()
           if line.endswith(": OK")]
    assert len(oks) == len(lines) > 0
    # A byte-level change is caught by the same path.
    target = bundle / "campaign.json"
    target.write_text(target.read_text() + " ", encoding="utf-8")
    recheck = subprocess.run(
        ["sha256sum", "-c", "MANIFEST.sha256"],
        cwd=str(bundle), capture_output=True, text=True, timeout=120,
        check=False,
    )
    assert recheck.returncode != 0
    assert "campaign.json: FAILED" in recheck.stdout
