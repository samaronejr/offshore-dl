"""Independent advancement through the real driver and production submitter."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_fhpo_advance import LAUNCH, Bed, advance, parse, put, retire
from tests.test_fhpo_submitter import Bed as SubmitBed


@pytest.fixture
def bed(tmp_path: Path) -> Bed:
    return Bed(tmp_path)


@pytest.fixture
def legacy_live(bed: Bed) -> str:
    retire(bed, [0])
    job = bed.journal(3, 1, [1, 2, 3])
    bed.scheduler_state(job, queue={2: "RUNNING", 3: "RUNNING"}, acct={1: "COMPLETED"})
    bed.receipt(1, 3, 1, "artifact_ready", attempted=3, complete=3)
    bed.db(1, complete=3)
    return job


def submit(bed: Bed, *args: str) -> subprocess.CompletedProcess[str]:
    environment = {key: value for key, value in os.environ.items() if not key.startswith("SBATCH_")}
    environment.update(PATH=str(bed.fake) + os.pathsep + environment["PATH"],
                       USER="fixture-user", FAKE_SCHEDULER=str(bed.fake))
    return subprocess.run(["bash", str(LAUNCH / "submit_hpo_cells.sh"), str(bed.root), "s1", *args],
                          env=environment, capture_output=True, text=True, timeout=30, check=False)


def test_completed_model_advances_while_legacy_group_sibling_runs(bed: Bed, legacy_live: str) -> None:
    # Given the live campaign shape: grouped chunk 3, one completed model.
    # When the operator explicitly selects independent models.
    result = bed.run("s1", "--cell-mode")

    # Then only the completed model owns the next chunk/study writer.
    assert result.returncode == 0, result.stderr
    fields = parse(result)
    assert (fields["decision"], fields["chunk"], fields["array"]) == ("SUBMIT", "4", "1")
    assert len(bed.sbatch_calls()) == 1
    assert "--array=1%1" in bed.sbatch_calls()[0]
    assert "--job-name=" + bed.job_name(4) + "-cell-01" in bed.sbatch_calls()[0]
    assert set(bed.latest()["in_flight"]) == {"2", "3"}


def test_staggered_cells_can_use_same_chunk_without_overlapping_writers(bed: Bed, legacy_live: str) -> None:
    assert bed.run("s1", "--cell-mode").returncode == 0
    bed.scheduler_state(legacy_live, queue={3: "RUNNING"}, acct={1: "COMPLETED", 2: "COMPLETED"})
    bed.receipt(2, 3, 1, "artifact_ready", attempted=3, complete=3)
    bed.db(2, complete=3)

    result = bed.run("s1", "--cell-mode")

    assert result.returncode == 0, result.stderr
    assert parse(result)["array"] == "2" and parse(result)["chunk"] == "4"
    assert "--job-name=" + bed.job_name(4) + "-cell-02" in bed.sbatch_calls()[1]
    assert set(bed.latest()["in_flight"]) == {"1", "3"}
    again = bed.run("s1", "--cell-mode")
    assert parse(again)["decision"] == "WAIT"
    assert len(bed.sbatch_calls()) == 2


@pytest.mark.parametrize("state", ["RUNNING", "COMPLETING", "PENDING", "SUSPENDED"])
def test_receipt_does_not_release_a_still_active_writer(bed: Bed, legacy_live: str, state: str) -> None:
    bed.scheduler_state(legacy_live, queue={1: state, 2: "RUNNING", 3: "RUNNING"},
                        acct={1: "COMPLETED"})
    result = bed.run("s1", "--cell-mode")
    assert parse(result)["decision"] == "WAIT"
    assert bed.sbatch_calls() == []


@pytest.mark.parametrize("args", [
    ("--cell-mode", "--array", "1", "--chunk", "4"),  # exact duplicate
    ("--cell-mode", "--array", "1", "--chunk", "5"),  # a different chunk still writes the same DB
    ("--cell-mode", "--array", "1", "--chunk", "4", "--attempt", "2"),
    ("--array", "1-3", "--chunk", "5"),  # stale grouped controller after opt-in
])
def test_direct_submitter_cannot_bypass_writer_or_mode_guards(bed: Bed, legacy_live: str, args: tuple[str, ...]) -> None:
    assert bed.run("s1", "--cell-mode").returncode == 0
    result = submit(bed, *args)
    assert result.returncode == 80, result.stderr
    assert len(bed.sbatch_calls()) == 1


def test_driver_refuses_return_to_grouped_after_cell_opt_in(bed: Bed, legacy_live: str) -> None:
    assert bed.run("s1", "--cell-mode").returncode == 0
    result = bed.run("s1")
    assert result.returncode == 6 and parse(result)["reason"] == "CELL_MODE_REQUIRED"
    assert len(bed.sbatch_calls()) == 1


@pytest.mark.parametrize("same_chunk", [False, True])
def test_legacy_scheduler_job_without_intent_blocks_cell_submit(bed: Bed, same_chunk: bool) -> None:
    job = bed.job_name(4 if same_chunk else 3)
    # Even an excluded index reserves the legacy *same* grouped identity.
    bed.scheduler_state(job, queue={2 if same_chunk else 1: "RUNNING"})
    result = submit(bed, "--cell-mode", "--array", "1", "--chunk", "4")
    assert result.returncode == 80, result.stderr
    assert bed.sbatch_calls() == []


def test_legacy_intent_reserves_same_chunk_even_for_excluded_cell(bed: Bed) -> None:
    bed.journal(4, 1, [2])
    result = submit(bed, "--cell-mode", "--array", "1", "--chunk", "4")
    assert result.returncode == 80 and bed.sbatch_calls() == []


def test_file_only_intent_is_not_lost_at_journal_crash_seam(bed: Bed, legacy_live: str) -> None:
    job = bed.job_name(4) + "-cell-02"
    put(bed.root / "submissions" / (job + ".intent.json"), {
        "job_name": job, "kind": "intent", "dry_run": False,
        "argv": ["sbatch", "--array=2%1"],
    })
    result = bed.run("s1", "--cell-mode")
    assert result.returncode == 6
    assert parse(result)["reason"].startswith("SUBMISSION_UNRESOLVED:")
    assert bed.latest()["submitter"] is None
    assert bed.sbatch_calls() == []


def test_older_writer_cannot_hide_behind_a_newer_terminal_receipt(bed: Bed, legacy_live: str) -> None:
    bed.journal(2, 1, [1])
    bed.scheduler_state(bed.job_name(2), queue={1: "RUNNING"})
    bed.receipt(1, 2, 1, "artifact_ready", attempted=2, complete=2)
    result = bed.run("s1", "--cell-mode")
    assert result.returncode == 0 and parse(result)["decision"] == "WAIT"
    assert bed.latest()["in_flight"]["1"]["chunk"] == 2
    assert bed.latest()["submitter"] is None
    assert bed.sbatch_calls() == []


def test_retry_uses_same_cell_chunk_attempt_two_while_sibling_runs(bed: Bed, legacy_live: str) -> None:
    bed.receipt(1, 3, 1, "killed_walltime", attempted=3, complete=2)
    bed.db(1, complete=2, running=1)
    result = bed.run("s1", "--cell-mode")
    assert result.returncode == 0, result.stderr
    fields = parse(result)
    assert (fields["chunk"], fields["attempt"], fields["array"]) == ("3", "2", "1")
    retry_job = bed.job_name(3, 2) + "-cell-01"
    assert "--job-name=" + retry_job in bed.sbatch_calls()[0]
    bed.scheduler_state(retry_job, acct={1: "TIMEOUT"})
    bed.receipt(1, 3, 2, "killed_walltime", attempted=4, complete=2)
    bed.db(1, complete=2, running=2)
    again = bed.run("s1", "--cell-mode")
    assert parse(again)["decision"] == "WAIT"
    assert bed.latest()["cells"]["1"]["reason"] == "ATTEMPTS_EXHAUSTED:killed_walltime"
    assert len(bed.sbatch_calls()) == 1


def test_uncertain_response_stops_later_ticks_and_distinct_cells(bed: Bed, legacy_live: str) -> None:
    config = bed.config()
    config.update(stdout="connection lost", sbatch_rc=1, visible=False)
    bed.configure(**config)
    first = bed.run("s1", "--cell-mode")
    assert first.returncode == 7 and bed.latest()["submitter"]["rc"] == 80
    again = bed.run("s1", "--cell-mode")
    assert again.returncode == 6
    assert parse(again)["reason"].startswith("SUBMISSION_UNRESOLVED:")
    direct = submit(bed, "--cell-mode", "--array", "2", "--chunk", "4")
    assert direct.returncode == 80
    assert len(bed.sbatch_calls()) == 1


@pytest.mark.parametrize("config,code", [
    ({"stdout": "lost", "rc": 1, "squeue_after": "12346_1\n", "sacct_after": "12346_1|\n"}, 0),
    ({"stdout": "lost", "squeue_after": "12346_1\n", "sacct_after": "12347_1|\n"}, 80),
    ({"stdout": "lost", "squeue_after": "12346_1\n", "sacct_after_rc": 1}, 80),
    ({"queued": 30}, 79),
    ({"gres": "gres/gpu:8\n"}, 79),
    ({"gres": "gres/gpu:x\n"}, 76),
    ({"squeue_before_rc": 1}, 76),
])
def test_cell_mode_preserves_capacity_and_reconciliation(tmp_path: Path, config, code: int) -> None:
    fixture = SubmitBed(tmp_path)
    fixture.configure(**config)
    result = fixture.run("s1", "--cell-mode", "--array", "1")
    assert result.returncode == code, result.stderr
    assert len([call for call in fixture.calls() if call[0] == "sbatch"]) == (1 if "stdout" in config else 0)
    if code == 0:
        assert fixture.records("submitted")[0]["job_id"] == "12346"


@pytest.mark.parametrize("args", [(), ("--array", "1-3"), ("--array", "4"), ("--array", "1,1")])
def test_cell_mode_rejects_missing_multi_or_invalid_cell_before_queries(bed: Bed, args: tuple[str, ...]) -> None:
    result = submit(bed, "--cell-mode", *args)
    assert result.returncode in (64, 76)
    assert bed.calls() == []


def test_cell_mode_gate_still_precedes_all_scheduler_queries(bed: Bed) -> None:
    (bed.root / "GO-stage-1.json").unlink()
    result = submit(bed, "--cell-mode", "--array", "1")
    assert result.returncode == 81 and bed.calls() == []


def test_cell_dry_run_has_no_sbatch_or_mode_latch(bed: Bed, legacy_live: str) -> None:
    result = bed.run("s1", "--cell-mode", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert parse(result)["reason"] == "DRY_RUN"
    assert "--array=1%1" in bed.latest()["submitter"]["stdout"]
    assert not (bed.root / "submissions/.s1.cell-mode.json").exists()
    assert bed.sbatch_calls() == []
    real = bed.run("s1", "--cell-mode")
    assert real.returncode == 0 and len(bed.sbatch_calls()) == 1


def test_cell_mode_finalizes_on_total_attempts_including_stale_running(bed: Bed, legacy_live: str) -> None:
    bed.receipt(1, 3, 1, "artifact_ready", attempted=30, complete=26)
    bed.db(1, complete=26, running=4)
    result = bed.run("s1", "--cell-mode")
    assert result.returncode == 0, result.stderr
    cell = bed.latest()["cells"]["1"]
    assert cell["predicted_role"] == "finalize" and cell["counts"]["total"] == 30
    assert bed.latest()["target"] == 30


def test_preflight_cell_mode_keeps_separate_study_and_receipt_namespace(bed: Bed, legacy_live: str) -> None:
    result = bed.run("s0", "--cell-mode")
    assert result.returncode == 0, result.stderr
    assert parse(result)["array"] == "1" and parse(result)["chunk"] == "1"
    assert bed.latest("s0")["target"] == 3
    assert "--job-name=" + bed.job_name(1, stage="s0") + "-cell-01" in bed.sbatch_calls()[0]


def test_existing_accounting_and_receipt_consumers_accept_distinct_cell_jobs(bed: Bed) -> None:
    bundle = advance.tools.load_bundle(bed.root)
    path = bed.root / "accounting/s1-chunk-04-attempt-1.sacct.txt"
    path.parent.mkdir()
    path.write_text("\n".join(
        # The independent accounting oracle retains its original percent field coercions.
        "%d|%d_%d|%s-cell-%02d|COMPLETED|0:0|%d|2026-09-20T00:00:00|2026-09-20T02:00:00|node|100M|gres/gpu=1"  # noqa: UP031
        % (900 + index, 700 + index, index, bed.job_name(4), index, index * 3600)
        for index in (1, 2)) + "\n")
    result = subprocess.run([sys.executable, str(LAUNCH / "fhpo_tools.py"), "accounting",
                             "--evid", str(bed.root), "--stage", "s1", "--chunk", "4", "--attempt", "1"],
                            capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stderr
    assert advance.tools.consumed_seconds(bundle)[0] == 10800
    rows = json.loads(path.with_name("s1-chunk-04-attempt-1.json").read_text())
    assert [(row["array_job_id"], row["array_index"]) for row in rows] == [("701", 1), ("702", 2)]
    for index in (1, 2):
        receipt = bed.receipt(index, 4, 1, "artifact_ready", attempted=4, complete=4)
        assert bundle.receipts_for(index) == [(4, 1, receipt)]


def test_completion_refuses_file_only_unresolved_intent(bed: Bed) -> None:
    job = bed.journal(31, 1, [0, 1, 2, 3])
    bed.scheduler_state(job, acct={i: "COMPLETED" for i in range(4)})
    for index in range(4):
        bed.receipt(index, 31, 1, "artifact_ready", chunk_role="finalize",
                    final_eval=True, attempted=30, complete=30)
        bed.db(index, complete=30)
    orphan = bed.job_name(32) + "-cell-01"
    put(bed.root / "submissions" / (orphan + ".intent.json"), {
        "job_name": orphan, "kind": "intent", "dry_run": False,
        "argv": ["sbatch", "--array=1%1"],
    })
    result = bed.run("s1", "--cell-mode")
    assert result.returncode == 6
    assert parse(result)["reason"].startswith("SUBMISSION_UNRESOLVED:")
    assert bed.sbatch_calls() == []


def test_completion_waits_for_older_active_writer(bed: Bed) -> None:
    retire(bed, [0, 2, 3])
    older = bed.journal(2, 1, [1], job_id="12340")
    bed.scheduler_state(older, queue={1: "RUNNING"})
    bed.receipt(1, 2, 1, "artifact_ready", attempted=2, complete=2)
    newer = bed.journal(31, 1, [1])
    bed.scheduler_state(newer, acct={1: "COMPLETED"})
    bed.receipt(1, 31, 1, "artifact_ready", chunk_role="finalize",
                final_eval=True, attempted=30, complete=30)
    bed.db(1, complete=30)
    result = bed.run("s1", "--cell-mode")
    assert parse(result)["decision"] == "WAIT"
    assert bed.latest()["in_flight"]["1"]["job_name"] == older
    assert bed.sbatch_calls() == []


def test_direct_submission_refuses_invisible_sibling(bed: Bed) -> None:
    retire(bed, [0, 2, 3])
    own = bed.journal(3, 1, [1])
    bed.scheduler_state(own, acct={1: "COMPLETED"})
    bed.receipt(1, 3, 1, "artifact_ready", attempted=3, complete=3)
    bed.db(1, complete=3)
    sibling = bed.journal(2, 1, [2], job_id="12340")
    bed.scheduler_state(sibling, queue={}, acct={})
    result = submit(bed, "--cell-mode", "--array", "1", "--chunk", "4")
    assert result.returncode == 80
    assert "SUBMISSION_INVISIBLE" in result.stderr
    assert bed.sbatch_calls() == []


@pytest.mark.parametrize("all_visible", [False, True])
def test_direct_submission_checks_each_grouped_sibling(bed: Bed, all_visible: bool) -> None:
    retire(bed, [0])
    own = bed.journal(3, 1, [1])
    bed.scheduler_state(own, acct={1: "COMPLETED"})
    bed.receipt(1, 3, 1, "artifact_ready", attempted=3, complete=3)
    bed.db(1, complete=3)
    siblings = bed.journal(2, 1, [2, 3], job_id="12340")
    states = {2: "RUNNING", 3: "RUNNING"} if all_visible else {3: "RUNNING"}
    bed.scheduler_state(siblings, queue=states, acct={})
    result = submit(bed, "--cell-mode", "--array", "1", "--chunk", "4")
    if all_visible:
        assert result.returncode == 0, result.stderr
        assert len(bed.sbatch_calls()) == 1
    else:
        assert result.returncode == 80
        assert "SUBMISSION_INVISIBLE" in result.stderr
        assert bed.sbatch_calls() == []
