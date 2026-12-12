"""Offline coverage for the idempotent chunk-chain driver (advance_campaign.py).

The driver is exercised end to end against the REAL production submitter
(bin/submit_hpo_cells.sh, copied unmodified into the bed root) and a stateful
fake scheduler on PATH: `sbatch` records the submission and places the job in
the fake queue, so an immediate second `advance` sees it in flight exactly as
the login node would. No Slurm, GPU, network, or repository state is touched.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/forecasting_hpo_sd2_launch"
ADVANCE = LAUNCH / "advance_campaign.py"
SUBMIT = LAUNCH / "submit_hpo_cells.sh"
CAMPAIGN_ID = "fhpo-20260916T000000Z"

SPEC = importlib.util.spec_from_file_location("advance_campaign", ADVANCE)
assert SPEC is not None and SPEC.loader is not None
advance = importlib.util.module_from_spec(SPEC)
sys.modules["advance_campaign"] = advance
SPEC.loader.exec_module(advance)

SCHEDULER = r'''#!/usr/bin/env python3
"""Stateful fake scheduler: sbatch enqueues, squeue/sacct answer from config."""
import json, pathlib, sys
base = pathlib.Path(__import__("os").environ["FAKE_SCHEDULER"])
name = pathlib.Path(sys.argv[0]).name
config = json.loads((base / "config.json").read_text())
with (base / "calls.jsonl").open("a") as handle:
    handle.write(json.dumps([name, *sys.argv[1:]]) + "\n")
jobs_path = base / "jobs.json"
jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
job = next((arg.split("=", 1)[1] for arg in sys.argv
            if arg.startswith(("--name=", "--job-name="))), None)


def expand(spec):
    out = []
    for part in spec.split("%")[0].split(","):
        ends = [int(v) for v in part.split("-")]
        out.extend(range(ends[0], ends[-1] + 1))
    return out


if name == "sbatch":
    assert job not in jobs, "duplicate fixture submission"
    spec = next(arg.split("=", 1)[1] for arg in sys.argv if arg.startswith("--array="))
    jobs[job] = {"id": config.get("job_id", str(12345 + len(jobs))), "indices": expand(spec)}
    jobs_path.write_text(json.dumps(jobs))
    queue = config.setdefault("queue", {})
    if config.get("visible", True):
        queue[job] = {str(i): "PENDING" for i in expand(spec)}
    (base / "config.json").write_text(json.dumps(config))
    print(config.get("stdout", jobs[job]["id"]))
    sys.exit(config.get("sbatch_rc", 0))
if "%i|%j|%T" in sys.argv or "JobID,JobName%128,State" in sys.argv:
    for scoped_job in job.split(","):
        job_id = jobs.get(scoped_job, {}).get("id", config.get("seed_id", "777"))
        table = config.get("queue" if name == "squeue" else "acct", {}).get(scoped_job, {})
        for index, state in sorted(table.items(), key=lambda kv: int(kv[0])):
            print("%s_%s|%s|%s" % (job_id, index, scoped_job, state))
    sys.exit(config.get(name + "_rc", 0))
job_id = jobs.get(job, {}).get("id", config.get("seed_id", "777"))
if job is not None:
    table = config.get("queue" if name == "squeue" else "acct", {}).get(job, {})
    for index, state in sorted(table.items(), key=lambda kv: int(kv[0])):
        if name == "squeue":
            print("%s_%s|%s" % (job_id, index, state) if "%i|%T" in sys.argv
                  else "%s_%s" % (job_id, index))
        else:
            print("%s_%s|%s" % (job_id, index, state) if "JobID,State" in sys.argv
                  else "%s_%s|" % (job_id, index))
    sys.exit(config.get(name + "_rc", 0))
if "%q" in sys.argv:
    print("normal_h100\n" * config.get("queued", 0), end="")
elif "-O" in sys.argv and "tres-per-job" in sys.argv[sys.argv.index("-O") + 1]:
    rows = config.get("gpu_rows")
    if rows is None:
        rows = "".join("N/A|N/A|%s|N/A|1|1\n" % gres
                       for gres in config.get("gres", "").splitlines())
    print(rows, end="")
elif "%b" in sys.argv:
    print(config.get("gres", ""), end="")
else:
    raise AssertionError(sys.argv)
sys.exit(config.get(name + "_rc", 0))
'''


def put(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Bed:
    def __init__(self, base: Path) -> None:
        self.root = base / "root with spaces"
        self.fake = base / "scheduler"
        for directory in ("bin", "logs", "submissions"):
            (self.root / directory).mkdir(parents=True)
        self.fake.mkdir()
        self.campaign = json.loads((LAUNCH / "campaign.json").read_text())
        self.campaign["campaign"] = CAMPAIGN_ID
        self.campaign["remote"]["root"] = str(self.root)
        self.campaign["remote"]["user"] = "fixture-user"
        manifest = json.loads((LAUNCH / "manifest.json").read_text())
        manifest["campaign"] = CAMPAIGN_ID
        self.manifest = manifest
        put(self.root / "manifest.json", manifest)
        self.campaign["manifest"]["sha256"] = digest(self.root / "manifest.json")
        batch = self.root / "bin/slurm_hpo_cell.sh"
        batch.write_text("#!/usr/bin/env bash\nexit 0\n")
        shutil.copy(SUBMIT, self.root / "bin/submit_hpo_cells.sh")
        self.save()
        put(self.root / "inventory.json", {
            "gpus_in_use_by_user": 0, "qos": {"normal_h100": {"MaxSubmitPU": 30}}})
        put(self.root / "staging-receipt.json", {
            "schema": "fhpo-staging-v1", "root": str(self.root),
            "utc": "2026-09-16T00:00:00Z", "optuna_dir_writable": True,
            **{key: self.campaign["compute_source"][key]
               for key in ("commit", "tree", "bundle_sha256")},
            "sif_sha256": self.campaign["sif"]["sha256"],
            "data_hashes": {row["path"]: row["sha256"]
                            for row in self.campaign["data"]["files"]},
            "manifest_sha256": self.campaign["manifest"]["sha256"],
            "bin": {batch.name: digest(batch)},
        })
        for index in range(2):
            put(self.root / f"GO-stage-{index}.json", {
                "decision": "GO", "campaign": CAMPAIGN_ID, "stage": f"s{index}"})
        self.configure()
        for name in ("sbatch", "squeue", "sacct"):
            script = self.fake / name
            script.write_text(SCHEDULER)
            script.chmod(0o755)

    # ----------------------------------------------------------- fixtures
    def save(self) -> None:
        put(self.root / "campaign.json", self.campaign)

    def configure(self, **config) -> None:
        put(self.fake / "config.json", config)

    def config(self) -> dict:
        return json.loads((self.fake / "config.json").read_text())

    def job_name(self, chunk: int, attempt: int = 1, stage: str = "s1") -> str:
        # Preserve the campaign/job naming conversion contract used by this fixture.
        name = "%s-%s-chunk-%02d" % (CAMPAIGN_ID, stage, chunk)  # noqa: UP031
        return name + ("-attempt-2" if attempt == 2 else "")

    def receipt_path(self, index: int, chunk: int, attempt: int, stage: str = "s1") -> Path:
        base = self.root / "receipts" / ("preflight" if stage == "s0" else "")
        # Legacy receipt names retain percent integer coercion and zero padding.
        return base / ("cell-%02d.chunk-%02d.attempt-%d.json" % (index, chunk, attempt))  # noqa: UP031

    def receipt(self, index: int, chunk: int, attempt: int, disposition: str, *,
                stage: str = "s1", chunk_role: str | None = "trial",
                final_eval: bool | None = False, plan_reason: str | None = None,
                attempted: int | None = None, complete: int | None = None,
                pruned: int = 0) -> Path:
        path = self.receipt_path(index, chunk, attempt, stage)
        put(path, {
            "schema": "fhpo-cell-receipt-v1", "stage": stage, "chunk_index": chunk,
            "attempt": attempt, "array_index": index,
            "cell_id": self.manifest["cells"][index]["cell_id"],
            "disposition": disposition, "chunk_role": chunk_role,
            "final_eval": final_eval, "plan_reason": plan_reason,
            "attempted_cumulative": attempted, "n_trials_total": attempted,
            "n_trials_complete": complete, "n_trials_pruned": pruned,
            "n_trials_target": 3 if stage == "s0" else 30,
        })
        return path

    def db(self, index: int, *, complete: int, pruned: int = 0, running: int = 0,
           failed: int = 0, stage: str = "s1") -> Path:
        cell = self.manifest["cells"][index]
        key = "preflight_study_db_path" if stage == "s0" else "expected_study_db_path"
        path = Path(cell[key].replace("${ROOT}", str(self.root)))
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        connection = sqlite3.connect(str(path))
        try:
            connection.execute("CREATE TABLE studies (study_id INTEGER PRIMARY KEY, study_name TEXT)")
            connection.execute("CREATE TABLE trials (trial_id INTEGER PRIMARY KEY, "
                               "study_id INTEGER, state TEXT)")
            connection.execute("INSERT INTO studies VALUES (1, ?)", (cell["study_name"],))
            rows = ([("COMPLETE",)] * complete + [("PRUNED",)] * pruned
                    + [("RUNNING",)] * running + [("FAIL",)] * failed)
            connection.executemany("INSERT INTO trials (study_id, state) VALUES (1, ?)", rows)
            connection.commit()
        finally:
            connection.close()
        return path

    def journal(self, chunk: int, attempt: int, indices, *, stage: str = "s1",
                job_id: str | None = "12345", outcome: str = "submitted") -> str:
        """Append a non-dry-run intent (+ outcome row) exactly as the submitter would."""
        job = self.job_name(chunk, attempt, stage)
        spec = advance.array_spec(indices)
        argv = ["sbatch", "--parsable", "--job-name=" + job,
                # Keep the fixture's percent-escaped scheduler argument unchanged.
                "--array=%s%%8" % spec, str(self.root / "bin/slurm_hpo_cell.sh")]  # noqa: UP031
        rows = [{"schema": "fhpo-submission-v1", "kind": "intent", "campaign": CAMPAIGN_ID,
                 "stage": stage, "chunk_index": chunk, "attempt": attempt, "job_name": job,
                 "dry_run": False, "utc": "2026-09-16T01:00:00+00:00", "argv": argv,
                 "ntasks": len(indices)}]
        if outcome == "submitted":
            rows.append({"schema": "fhpo-submission-v1", "kind": "submitted",
                         "campaign": CAMPAIGN_ID, "stage": stage, "chunk_index": chunk,
                         "attempt": attempt, "job_name": job, "dry_run": False,
                         "utc": "2026-09-16T01:00:01+00:00", "job_id": job_id,
                         "reconciled": False})
        elif outcome in ("refused", "unknown"):
            rows.append({"schema": "fhpo-submission-v1", "kind": outcome,
                         "campaign": CAMPAIGN_ID, "stage": stage, "chunk_index": chunk,
                         "attempt": attempt, "job_name": job, "dry_run": False,
                         "utc": "2026-09-16T01:00:01+00:00", "label": "UNKNOWN_SBATCH_RESPONSE"})
        put(self.root / "submissions" / (job + ".intent.json"), rows[0])
        if outcome == "submitted":
            jobs_path = self.fake / "jobs.json"
            jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
            jobs[job] = {"id": job_id, "indices": list(indices)}
            put(jobs_path, jobs)
        with (self.root / "submissions.jsonl").open("a") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        return job

    def scheduler_state(self, job: str, *, queue=None, acct=None) -> None:
        config = self.config()
        config.setdefault("queue", {}).pop(job, None)
        config.setdefault("acct", {}).pop(job, None)
        if queue is not None:
            config["queue"][job] = {str(k): v for k, v in queue.items()}
        if acct is not None:
            config["acct"][job] = {str(k): v for k, v in acct.items()}
        put(self.fake / "config.json", config)

    # ------------------------------------------------------------- actions
    def run(self, stage: str = "s1", *args: str) -> subprocess.CompletedProcess:
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("SBATCH_")}
        environment.update(PATH=str(self.fake) + os.pathsep + environment["PATH"],
                           USER="fixture-user", FAKE_SCHEDULER=str(self.fake))
        return subprocess.run(
            [sys.executable, "-B", str(ADVANCE), "--evid", str(self.root), "--stage", stage, *args],
            env=environment, capture_output=True, text=True, timeout=60, check=False)

    def calls(self) -> list:
        path = self.fake / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def sbatch_calls(self) -> list:
        return [call for call in self.calls() if call[0] == "sbatch"]

    def decisions(self, stage: str = "s1") -> list:
        path = self.root / "advance" / (stage + ".decisions.jsonl")
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def latest(self, stage: str = "s1") -> dict:
        return json.loads((self.root / "advance" / (stage + ".latest.json")).read_text())

    def intents(self) -> list:
        return sorted(path.name for path in (self.root / "submissions").glob("*.intent.json"))


@pytest.fixture
def bed(tmp_path: Path) -> Bed:
    return Bed(tmp_path)


def parse(result: subprocess.CompletedProcess) -> dict:
    line = next(line for line in result.stdout.splitlines() if line.startswith("ADVANCE "))
    fields = {}
    for token in line.split()[1:]:
        if "=" in token:
            key, value = token.split("=", 1)
            fields.setdefault(key, value)
    return fields


def settle_chunk(bed: Bed, chunk: int, indices, *, attempt: int = 1, **receipt) -> str:
    """Journal + terminal accounting + receipts for one identity."""
    job = bed.journal(chunk, attempt, indices)
    bed.scheduler_state(job, acct={i: "COMPLETED" for i in indices})
    for index in indices:
        bed.receipt(index, chunk, attempt, **receipt)
    return job


def retire(bed: Bed, indices, chunk: int = 1) -> str:
    """Terminal STUDY_STATE_LOST receipts so the stage's other cells are out of
    the lockstep (a stage always starts all its cells together)."""
    return settle_chunk(bed, chunk, indices, disposition="STUDY_STATE_LOST",
                        plan_reason="STUDY_DB_MISSING", chunk_role=None, final_eval=None)


# ------------------------------------------------------------ idempotence


def test_fresh_stage_submits_chunk_one_exactly_once_then_waits(bed: Bed) -> None:
    first = bed.run("s1")
    assert first.returncode == 0, first.stderr
    fields = parse(first)
    assert (fields["decision"], fields["chunk"], fields["attempt"], fields["array"]) == \
        ("SUBMIT", "1", "1", "0-3")
    assert fields["reason"] == "SUBMITTED"
    assert len(bed.sbatch_calls()) == 1
    argv = bed.sbatch_calls()[0]
    assert "--array=0-3%4" in argv and "--job-name=" + bed.job_name(1) in argv
    assert "--no-requeue" in argv and not any("--dependency" in a or "--requeue" == a for a in argv)
    rows = bed.decisions()
    assert [row["phase"] for row in rows] == ["decided", "executed"]
    assert rows[-1]["submitter"]["rc"] == 0 and "SUBMITTED stage=s1 job=12345" in rows[-1]["submitter"]["stdout"]
    assert bed.latest()["decision"] == "SUBMIT"

    # Second and third runs: the intent is outstanding and the fake queue
    # shows the job PENDING -> WAIT, and the submitter is never invoked.
    for _ in range(2):
        again = bed.run("s1")
        assert again.returncode == 0, again.stderr
        assert parse(again)["decision"] == "WAIT"
        assert parse(again)["reason"] == "IN_FLIGHT:0,1,2,3"
    assert len(bed.sbatch_calls()) == 1
    assert bed.intents() == [bed.job_name(1) + ".intent.json"]
    assert bed.latest()["in_flight"]["2"]["state"] == "PENDING"


def test_running_task_without_receipt_is_in_flight(bed: Bed) -> None:
    job = bed.journal(1, 1, [0, 1, 2, 3])
    bed.scheduler_state(job, queue={0: "RUNNING", 1: "RUNNING", 2: "RUNNING", 3: "RUNNING"})
    result = bed.run("s1")
    assert result.returncode == 0, result.stderr
    assert parse(result)["decision"] == "WAIT"
    assert bed.sbatch_calls() == []
    # Receipts land for three cells while one is still running: still WAIT.
    bed.scheduler_state(job, queue={3: "RUNNING"}, acct={0: "COMPLETED", 1: "COMPLETED", 2: "COMPLETED"})
    for index in (0, 1, 2):
        bed.receipt(index, 1, 1, "artifact_ready", attempted=1, complete=1)
    result = bed.run("s1")
    assert parse(result)["decision"] == "WAIT"
    assert parse(result)["reason"] == "IN_FLIGHT:3"
    assert bed.sbatch_calls() == []


def test_next_chunk_is_submitted_once_after_all_receipts(bed: Bed) -> None:
    job = settle_chunk(bed, 1, [1, 2, 3], disposition="artifact_ready", attempted=1, complete=1)
    # Cell 0: NO_TRIAL_FITS at the measured lower bound is deterministic.
    bed.scheduler_state(job, acct={0: "COMPLETED", 1: "COMPLETED", 2: "COMPLETED", 3: "COMPLETED"})
    bed.receipt(0, 1, 1, "chunk_exhausted", plan_reason="NO_TRIAL_FITS", attempted=0, complete=0)
    for index in (1, 2, 3):
        bed.db(index, complete=1)
    result = bed.run("s1")
    assert result.returncode == 0, result.stderr
    fields = parse(result)
    assert (fields["decision"], fields["chunk"], fields["attempt"], fields["array"]) == \
        ("SUBMIT", "2", "1", "1-3")
    cells = bed.latest()["cells"]
    assert cells["0"]["action"] == "STOP:REFUSAL_DETERMINISTIC:NO_TRIAL_FITS"
    assert cells["1"]["action"] == "SUBMIT:chunk-02.attempt-1:run"
    assert cells["1"]["predicted_role"] == "trial" and cells["1"]["counts"]["complete"] == 1
    assert len(bed.sbatch_calls()) == 1 and "--array=1-3%3" in bed.sbatch_calls()[0]
    again = bed.run("s1")
    assert parse(again)["decision"] == "WAIT" and parse(again)["reason"] == "IN_FLIGHT:1,2,3"
    assert len(bed.sbatch_calls()) == 1


def test_finalize_chunk_when_target_met(bed: Bed) -> None:
    retire(bed, [0, 2, 3])
    settle_chunk(bed, 30, [1], disposition="artifact_ready", attempted=30, complete=26, pruned=1)
    bed.db(1, complete=26, pruned=1, running=3)
    result = bed.run("s1")
    assert result.returncode == 0, result.stderr
    fields = parse(result)
    assert (fields["decision"], fields["chunk"], fields["array"]) == ("SUBMIT", "31", "1")
    cell = bed.latest()["cells"]["1"]
    assert cell["predicted_role"] == "finalize" and cell["predicted_plan"] == "finalize"
    assert cell["action"] == "SUBMIT:chunk-31.attempt-1:finalize"


def test_target_met_under_floor_still_lets_the_planner_write_finalize_blocked(bed: Bed) -> None:
    # The driver never predicts a terminal verdict: attempted=30 with only 24
    # evaluated is submitted as the FINALIZE chunk and the cell runner writes
    # the canonical finalize_blocked receipt (~2 min of allocation).
    retire(bed, [0, 2, 3])
    settle_chunk(bed, 30, [1], disposition="artifact_ready", attempted=30, complete=24)
    bed.db(1, complete=24, running=6)
    result = bed.run("s1")
    assert parse(result)["decision"] == "SUBMIT"
    assert bed.latest()["cells"]["1"]["predicted_plan"] == "finalize_blocked"


# ------------------------------------------------------------ STOP branches


@pytest.mark.parametrize("disposition,plan_reason,expected", [
    ("finalize_blocked", "INSUFFICIENT_EVALUATED=24<25", "STOP:FINALIZE_BLOCKED:INSUFFICIENT_EVALUATED=24<25"),
    ("finalize_blocked", "NO_COMPLETE_TRIALS", "STOP:FINALIZE_BLOCKED:NO_COMPLETE_TRIALS"),
    ("STUDY_STATE_LOST", "ATTEMPTED_REGRESSED", "STOP:STUDY_STATE_LOST:ATTEMPTED_REGRESSED"),
    ("gate_failed:SIF_GATE", None, "STOP:UNEXPECTED_DISPOSITION:gate_failed:SIF_GATE"),
    ("failed_setup", None, "STOP:UNEXPECTED_DISPOSITION:failed_setup"),
    ("unknown_exit:1", None, "STOP:UNEXPECTED_DISPOSITION:unknown_exit:1"),
    ("dry_run", None, "STOP:UNEXPECTED_DISPOSITION:dry_run"),
])
def test_terminal_receipts_retire_the_cell(bed: Bed, disposition, plan_reason, expected) -> None:
    retire(bed, [0, 2, 3])
    settle_chunk(bed, 5, [1], disposition=disposition, plan_reason=plan_reason,
                 attempted=5, complete=4)
    bed.db(1, complete=4, running=1)
    result = bed.run("s1")
    assert result.returncode == 0, result.stderr
    fields = parse(result)
    assert fields["decision"] == "DONE" and fields["reason"] == "STAGE_TERMINAL:stopped=0,1,2,3"
    assert bed.latest()["cells"]["1"]["action"] == expected
    assert bed.latest()["cells"]["0"]["action"] == "STOP:STUDY_STATE_LOST:STUDY_DB_MISSING"
    assert bed.sbatch_calls() == []
    assert bed.intents() == sorted([bed.job_name(1) + ".intent.json", bed.job_name(5) + ".intent.json"])


def test_terminal_cell_does_not_block_the_others(bed: Bed) -> None:
    retire(bed, [0])
    job = settle_chunk(bed, 5, [2, 3], disposition="artifact_ready", attempted=5, complete=5)
    bed.scheduler_state(job, acct={1: "FAILED", 2: "COMPLETED", 3: "COMPLETED"})
    bed.receipt(1, 5, 1, "finalize_blocked", chunk_role="finalize",
                plan_reason="NO_COMPLETE_TRIALS", attempted=30, complete=0)
    bed.db(1, complete=0, running=30)
    for index in (2, 3):
        bed.db(index, complete=5)
    result = bed.run("s1")
    fields = parse(result)
    assert (fields["decision"], fields["chunk"], fields["array"]) == ("SUBMIT", "6", "2-3")
    assert bed.latest()["cells"]["1"]["action"].startswith("STOP:FINALIZE_BLOCKED")


def test_retry_then_attempts_exhausted(bed: Bed) -> None:
    retire(bed, [0])
    job = settle_chunk(bed, 4, [2, 3], disposition="artifact_ready", attempted=4, complete=4)
    bed.scheduler_state(job, acct={1: "FAILED", 2: "COMPLETED", 3: "COMPLETED"})
    bed.receipt(1, 4, 1, "killed_walltime", attempted=4, complete=3)
    bed.db(1, complete=3, running=1)
    for index in (2, 3):
        bed.db(index, complete=4)
    # Lockstep: the retry goes first and cells 2-3 wait for it.
    result = bed.run("s1")
    assert result.returncode == 0, result.stderr
    fields = parse(result)
    assert (fields["decision"], fields["chunk"], fields["attempt"], fields["array"]) == \
        ("SUBMIT", "4", "2", "1")
    cells = bed.latest()["cells"]
    assert cells["1"]["action"] == "RETRY:chunk-04.attempt-2:run"
    assert cells["2"]["action"] == "LOCKSTEP_WAIT:SUBMIT:chunk-05.attempt-1:run"
    retry_job = bed.job_name(4, 2)
    assert "--job-name=" + retry_job in bed.sbatch_calls()[0]
    assert parse(bed.run("s1"))["decision"] == "WAIT"
    # Attempt 2 dies at the wall too: the cell is exhausted, the others advance.
    bed.scheduler_state(retry_job, acct={1: "FAILED"})
    bed.receipt(1, 4, 2, "killed_walltime", attempted=5, complete=3)
    bed.db(1, complete=3, running=2)
    result = bed.run("s1")
    fields = parse(result)
    assert (fields["decision"], fields["chunk"], fields["attempt"], fields["array"]) == \
        ("SUBMIT", "5", "1", "2-3")
    assert bed.latest()["cells"]["1"]["action"] == "STOP:ATTEMPTS_EXHAUSTED:killed_walltime"
    assert len(bed.sbatch_calls()) == 2


@pytest.mark.parametrize("scenario", ["db_regressed", "receipt_regressed", "attempted_regressed"])
def test_non_monotonic_trial_counts_stop(bed: Bed, scenario) -> None:
    retire(bed, [0, 2, 3])
    if scenario == "receipt_regressed":
        bed.receipt(1, 1, 1, "artifact_ready", attempted=1, complete=1)
        settle_chunk(bed, 2, [1], disposition="artifact_ready", attempted=2, complete=0)
        bed.db(1, complete=2)
        expected = "STOP:NON_MONOTONIC_TRIALS:n_trials_complete:chunk-02.attempt-1:0<1"
    elif scenario == "attempted_regressed":
        settle_chunk(bed, 3, [1], disposition="artifact_ready", attempted=3, complete=3)
        bed.db(1, complete=2)
        expected = "STOP:NON_MONOTONIC_TRIALS:n_trials_complete:db:2<3"
    else:
        settle_chunk(bed, 3, [1], disposition="artifact_ready", attempted=3, complete=2)
        bed.db(1, complete=1, running=2)
        expected = "STOP:NON_MONOTONIC_TRIALS:n_trials_complete:db:1<2"
    result = bed.run("s1")
    assert result.returncode == 0, result.stderr
    assert parse(result)["decision"] == "DONE"
    assert bed.latest()["cells"]["1"]["action"] == expected
    assert bed.sbatch_calls() == []


def test_study_db_missing_after_progress_stops(bed: Bed) -> None:
    retire(bed, [0, 2, 3])
    settle_chunk(bed, 2, [1], disposition="artifact_ready", attempted=2, complete=2)
    result = bed.run("s1")
    assert parse(result)["decision"] == "DONE"
    assert bed.latest()["cells"]["1"]["action"] == "STOP:STUDY_DB_MISSING"
    assert bed.sbatch_calls() == []


def test_chunk_ceiling_stops(bed: Bed) -> None:
    ceiling = advance.tools.load_bundle(bed.root).campaign.max_chunk
    assert ceiling == 39
    retire(bed, [0, 2, 3])
    settle_chunk(bed, ceiling, [1], disposition="chunk_exhausted",
                 plan_reason="WALLTIME_BELOW_MARGIN", attempted=20, complete=20)
    bed.db(1, complete=20)
    result = bed.run("s1")
    assert parse(result)["decision"] == "DONE"
    assert bed.latest()["cells"]["1"]["action"] == "STOP:CHUNK_CEILING:40>39"
    assert bed.sbatch_calls() == []


def test_finalized_and_validated_cells_are_done(bed: Bed) -> None:
    job = settle_chunk(bed, 31, [1, 2], disposition="artifact_ready", chunk_role="finalize",
                       final_eval=True, attempted=30, complete=28)
    bed.scheduler_state(job, acct={1: "COMPLETED", 2: "COMPLETED", 3: "COMPLETED"})
    bed.receipt(3, 31, 1, "artifact_ready", chunk_role="finalize", final_eval=True,
                attempted=30, complete=27)
    put(bed.root / "receipts/cell-03.validated.json", {"status": "validated"})
    bed.receipt(0, 1, 1, "chunk_exhausted", plan_reason="NO_TRIAL_FITS", attempted=0, complete=0)
    for index in (1, 2, 3):
        bed.db(index, complete=28, running=2)
    result = bed.run("s1")
    assert result.returncode == 0, result.stderr
    fields = parse(result)
    assert fields["decision"] == "DONE" and fields["reason"] == "STAGE_TERMINAL:stopped=0"
    cells = bed.latest()["cells"]
    assert cells["1"]["action"] == "DONE:FINALIZED" and cells["3"]["action"] == "DONE:VALIDATED"
    assert cells["0"]["action"] == "STOP:REFUSAL_DETERMINISTIC:NO_TRIAL_FITS"
    assert bed.sbatch_calls() == []


def test_all_cells_finalized_is_stage_complete(bed: Bed) -> None:
    settle_chunk(bed, 31, [0, 1, 2, 3], disposition="artifact_ready", chunk_role="finalize",
                 final_eval=True, attempted=30, complete=30)
    for index in range(4):
        bed.db(index, complete=30)
    result = bed.run("s1")
    assert parse(result)["decision"] == "DONE" and parse(result)["reason"] == "STAGE_COMPLETE"


def test_gate_missing_stops_before_the_submitter(bed: Bed) -> None:
    (bed.root / "GO-stage-1.json").unlink()
    result = bed.run("s1")
    assert result.returncode == 6, result.stderr
    assert parse(result)["decision"] == "STOP" and parse(result)["reason"] == "GATE_MISSING:GO-stage-1.json"
    assert bed.calls() == [] and bed.intents() == []
    put(bed.root / "NO_GO-stage-1.json", {"decision": "NO_GO"})
    put(bed.root / "GO-stage-1.json", {"decision": "GO", "campaign": CAMPAIGN_ID, "stage": "s1"})
    result = bed.run("s1")
    assert result.returncode == 6 and parse(result)["reason"] == "GATE_CONFLICT:NO_GO-stage-1.json"
    assert bed.calls() == []


def test_receipt_missing_after_terminal_task_retires_the_cell(bed: Bed) -> None:
    retire(bed, [0, 3])
    job = bed.journal(2, 1, [1, 2])
    bed.scheduler_state(job, acct={1: "NODE_FAIL", 2: "COMPLETED"})
    bed.receipt(2, 2, 1, "artifact_ready", attempted=2, complete=2)
    bed.db(2, complete=2)
    result = bed.run("s1")
    assert result.returncode == 0, result.stderr
    fields = parse(result)
    assert (fields["decision"], fields["chunk"], fields["array"]) == ("SUBMIT", "3", "2")
    # Preserve the legacy conversion used by the negative diagnostic oracle.
    assert bed.latest()["cells"]["1"]["action"] == \
        "STOP:RECEIPT_MISSING:%s:chunk-02.attempt-1:NODE_FAIL" % job  # noqa: UP031


def test_unresolved_submission_stops_the_stage(bed: Bed) -> None:
    bed.journal(3, 1, [1, 2, 3], job_id=None, outcome="unknown")
    result = bed.run("s1")
    assert result.returncode == 6
    # Keep the established diagnostic oracle and its string conversion protocol.
    assert parse(result)["reason"] == "SUBMISSION_UNRESOLVED:%s:UNKNOWN_SBATCH_RESPONSE" % bed.job_name(3)  # noqa: UP031
    assert bed.sbatch_calls() == []


def test_submitted_but_invisible_waits_then_stops_after_grace(bed: Bed) -> None:
    bed.journal(3, 1, [1])
    # Neither squeue nor sacct knows the job; the intent is old -> anomaly.
    result = bed.run("s1")
    assert result.returncode == 6
    # Preserve the legacy job-name conversion in this refusal assertion.
    assert parse(result)["reason"].startswith("SUBMISSION_INVISIBLE:%s:job=12345" % bed.job_name(3))  # noqa: UP031
    assert bed.sbatch_calls() == []


def test_scheduler_query_failure_never_submits(bed: Bed) -> None:
    bed.journal(1, 1, [0, 1, 2, 3])
    bed.configure(squeue_rc=1)
    result = bed.run("s1")
    assert result.returncode == 6
    assert "SCHEDULER_QUERY_FAILED squeue" in result.stderr
    assert bed.sbatch_calls() == [] and bed.decisions() == []


def test_identity_taken_retires_the_excluded_cell(bed: Bed) -> None:
    job = settle_chunk(bed, 1, [1, 2, 3], disposition="artifact_ready", attempted=1, complete=1)
    bed.scheduler_state(job, acct={0: "COMPLETED", 1: "COMPLETED", 2: "COMPLETED", 3: "COMPLETED"})
    bed.receipt(0, 1, 1, "artifact_ready", attempted=1, complete=1)
    settle_chunk(bed, 2, [1, 2], disposition="artifact_ready", attempted=2, complete=2)
    for index in (1, 2):
        bed.db(index, complete=2)
    for index in (0, 3):
        bed.db(index, complete=1)
    result = bed.run("s1")
    fields = parse(result)
    assert (fields["decision"], fields["chunk"], fields["array"]) == ("SUBMIT", "3", "1-2")
    cells = bed.latest()["cells"]
    # Preserve the two exact identity-refusal oracles and their conversion protocol.
    assert cells["0"]["action"] == "STOP:IDENTITY_TAKEN:%s" % bed.job_name(2)  # noqa: UP031
    # This second cell must retain the same legacy diagnostic conversion.
    assert cells["3"]["action"] == "STOP:IDENTITY_TAKEN:%s" % bed.job_name(2)  # noqa: UP031


def test_submitter_refusal_is_recorded_not_retried(bed: Bed) -> None:
    bed.configure(queued=30)  # MaxSubmitPU exhausted -> QOS_SUBMIT_LIMIT (79)
    result = bed.run("s1")
    assert result.returncode == 7, result.stderr
    assert parse(result)["reason"] == "SUBMIT_FAILED:rc=79"
    assert bed.latest()["submitter"]["rc"] == 79 and bed.sbatch_calls() == []
    # A second run makes the same decision again; nothing was journalled.
    assert parse(bed.run("s1"))["reason"] == "SUBMIT_FAILED:rc=79"
    assert bed.intents() == []


def test_overlapping_driver_answers_wait_without_deciding(bed: Bed) -> None:
    import fcntl
    (bed.root / "advance").mkdir()
    with (bed.root / "advance/.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        result = bed.run("s1")
        assert result.returncode == 0, result.stderr
        assert parse(result)["decision"] == "WAIT" and parse(result)["reason"] == "ADVANCE_LOCKED"
        assert bed.calls() == [] and bed.decisions() == [] and bed.intents() == []
    released = bed.run("s1")
    assert parse(released)["reason"] == "SUBMITTED" and len(bed.sbatch_calls()) == 1


def test_stale_intent_race_is_caught_by_the_submitter_guard(bed: Bed) -> None:
    # A concurrent driver wrote the intent file but its journal line was not
    # yet visible: the production submitter's replay guard refuses (80) and
    # no sbatch happens.
    job = bed.job_name(1)
    put(bed.root / "submissions" / (job + ".intent.json"),
        {"job_name": job, "chunk_index": 1, "kind": "intent"})
    result = bed.run("s1")
    assert result.returncode == 7, result.stderr
    assert parse(result)["reason"] == "SUBMIT_FAILED:rc=80"
    assert "existing live intent" in bed.latest()["submitter"]["stderr"]
    assert bed.sbatch_calls() == []


def test_dry_run_proves_argv_without_sbatch_and_never_blocks(bed: Bed) -> None:
    result = bed.run("s1", "--dry-run")
    assert result.returncode == 0, result.stderr
    fields = parse(result)
    assert fields["decision"] == "SUBMIT" and fields["reason"] == "DRY_RUN"
    row = bed.latest()
    assert row["dry_run"] is True and row["submitter"]["argv"][-1] == "--dry-run"
    assert "DRY_RUN=1" in row["submitter"]["stdout"]
    assert "--array=0-3%4" in row["submitter"]["stdout"]
    assert bed.sbatch_calls() == []
    assert len(bed.intents()) == 1 and ".dry-run-" in bed.intents()[0]
    # The dry-run intent is neither in flight nor an identity: a real run submits.
    real = bed.run("s1")
    assert parse(real)["reason"] == "SUBMITTED" and len(bed.sbatch_calls()) == 1


def test_preflight_stage_uses_its_own_namespace_and_contract(bed: Bed) -> None:
    # s0 chunk 1 carries final_eval=true with role trial (2 trials + refit):
    # not a finalize. Chunk 3 (role finalize) completes the cell.
    job = bed.journal(1, 1, [1, 2, 3], stage="s0")
    bed.scheduler_state(job, acct={1: "COMPLETED", 2: "COMPLETED", 3: "COMPLETED"})
    for index in (1, 2, 3):
        bed.receipt(index, 1, 1, "artifact_ready", stage="s0", chunk_role="trial",
                    final_eval=True, attempted=2, complete=2)
        bed.db(index, complete=2, stage="s0")
    result = bed.run("s0")
    assert result.returncode == 0, result.stderr
    fields = parse(result)
    assert (fields["decision"], fields["chunk"], fields["array"]) == ("SUBMIT", "2", "1-3")
    assert "--job-name=" + bed.job_name(2, stage="s0") in bed.sbatch_calls()[0]
    assert bed.latest("s0")["target"] == 3 and bed.latest("s0")["chunk_ceiling"] == 12
    assert not (bed.root / "advance/s1.decisions.jsonl").exists()
    finished = bed.job_name(2, stage="s0")
    bed.scheduler_state(finished, acct={1: "COMPLETED", 2: "COMPLETED", 3: "COMPLETED"})
    for index in (1, 2, 3):
        bed.receipt(index, 2, 1, "artifact_ready", stage="s0", attempted=3, complete=3)
        bed.db(index, complete=3, stage="s0")
    result = bed.run("s0")
    fields = parse(result)
    assert (fields["decision"], fields["chunk"]) == ("SUBMIT", "3")
    assert bed.latest("s0")["cells"]["1"]["predicted_role"] == "finalize"
    final = bed.job_name(3, stage="s0")
    bed.scheduler_state(final, acct={1: "COMPLETED", 2: "COMPLETED", 3: "COMPLETED"})
    for index in (1, 2, 3):
        bed.receipt(index, 3, 1, "artifact_ready", stage="s0", chunk_role="finalize",
                    final_eval=True, attempted=3, complete=3)
    assert parse(bed.run("s0"))["reason"] == "STAGE_COMPLETE"
    assert len(bed.sbatch_calls()) == 2


@pytest.mark.parametrize("stage,field,pinned,mutated,attempted", [
    ("s0", "preflight", 3, 4, 3),
    ("s1", "science", 30, 31, 30),
])
def test_targets_are_campaign_sourced_not_hardcoded(bed: Bed, stage, field, pinned, mutated,
                                                    attempted) -> None:
    # The same driver serves s0 and s1; the trial target is read from
    # campaign.json (preflight.n_trials / science.n_trials). At the pinned
    # value a study with attempted == target is the FINALIZE chunk; with the
    # target raised by one the very same study is still a TRIAL chunk. The
    # production submitter pins both values, so the mutated campaign is
    # refused there (rc 76) - the classification is what this test pins.
    indices = [1, 2, 3] if stage == "s0" else [0, 1, 2, 3]
    others = [i for i in indices if i != 1]
    job = bed.journal(7, 1, indices, stage=stage)
    bed.scheduler_state(job, acct={i: "COMPLETED" for i in indices})
    for index in others:
        bed.receipt(index, 7, 1, "STUDY_STATE_LOST", stage=stage, chunk_role=None,
                    final_eval=None, plan_reason="STUDY_DB_MISSING")
    bed.receipt(1, 7, 1, "artifact_ready", stage=stage, attempted=attempted, complete=attempted)
    bed.db(1, complete=attempted, stage=stage)
    result = bed.run(stage, "--dry-run")
    assert result.returncode == 0, result.stderr
    latest = bed.latest(stage)
    assert latest["target"] == pinned
    assert latest["cells"]["1"]["predicted_role"] == "finalize"
    assert latest["cells"]["1"]["action"] == "SUBMIT:chunk-08.attempt-1:finalize"
    bed.campaign[field]["n_trials"] = mutated
    bed.save()
    result = bed.run(stage, "--dry-run")
    assert result.returncode == 7, result.stderr  # submitter refuses the mutated pin
    latest = bed.latest(stage)
    assert latest["target"] == mutated
    assert latest["cells"]["1"]["predicted_role"] == "trial"
    assert latest["cells"]["1"]["action"] == "SUBMIT:chunk-08.attempt-1:run"
    assert latest["submitter"]["rc"] == 76 and bed.sbatch_calls() == []


# ------------------------------------------------------------- pure logic


def _cost(per_trial: float, final_eval: float, overhead: float = 30.0) -> dict:
    return {"per_trial_s": per_trial, "final_eval_s": final_eval, "overhead_s": overhead}


def test_refusal_is_deterministic_arithmetic() -> None:
    walltime = 72000
    # Cell 0 (volve/lstm): 70966.070 + 30 + 1020 = 72016.07 > 72000 -> every chunk refuses.
    assert advance.refusal_is_deterministic("NO_TRIAL_FITS", _cost(70966.070, 82392.3), walltime)
    # Cell 1 (volve/deeponet): 50925.551 + 1050 fits -> a late-start refusal is retryable.
    assert not advance.refusal_is_deterministic("NO_TRIAL_FITS", _cost(50925.551, 52816.8), walltime)
    assert advance.refusal_is_deterministic("FINALIZE_NO_WALLTIME", _cost(70966.070, 82392.3), walltime)
    assert not advance.refusal_is_deterministic("FINALIZE_NO_WALLTIME", _cost(50925.551, 52816.8), walltime)
    assert not advance.refusal_is_deterministic("WALLTIME_BELOW_MARGIN", _cost(70966.070, 82392.3), walltime)
    assert not advance.refusal_is_deterministic("NO_TRIAL_FITS", None, walltime)
    boundary = 72000 - 30 - advance.MARGIN_S
    assert not advance.refusal_is_deterministic("NO_TRIAL_FITS", _cost(boundary, 1.0), walltime)
    assert advance.refusal_is_deterministic("NO_TRIAL_FITS", _cost(boundary + 1, 1.0), walltime)


def test_real_campaign_costs_make_only_cell_zero_deterministic() -> None:
    campaign = json.loads((LAUNCH / "campaign.json").read_text())
    manifest = json.loads((LAUNCH / "manifest.json").read_text())
    walltime = advance._parse_walltime(campaign["slurm"]["time"])
    verdicts = {}
    for cell in manifest["cells"]:
        cost = advance.measured_cost_entry(campaign["budget"]["measured_cost"], cell["cell_id"])
        assert cost is not None
        verdicts[cell["array_index"]] = (
            advance.refusal_is_deterministic("NO_TRIAL_FITS", cost, walltime),
            advance.refusal_is_deterministic("FINALIZE_NO_WALLTIME", cost, walltime))
    assert verdicts[0] == (True, True)
    assert all(verdicts[index] == (False, False) for index in (1, 2, 3))
    assert all(verdicts[index] == (False, True) for index in (4, 5, 6, 7))


def test_array_spec_round_trip() -> None:
    assert advance.array_spec([3, 1, 2]) == "1-3"
    assert advance.array_spec([0, 2, 3]) == "0,2-3"
    assert advance.array_spec([1]) == "1"
    assert advance.expand_array_spec("0-3%8") == [0, 1, 2, 3]
    assert advance.expand_array_spec("[1,3-4]") == [1, 3, 4]
    with pytest.raises(advance.ToolError):
        advance.array_spec([])


def test_parse_scheduler_rows_handles_arrays_and_pending_specs() -> None:
    rows = advance.parse_scheduler_rows("624861_1|RUNNING\n624861_[2-3]|PENDING\n700|COMPLETED+\n")
    assert rows == {1: "RUNNING", 2: "PENDING", 3: "PENDING", None: "COMPLETED"}
    with pytest.raises(advance.ToolError):
        advance.parse_scheduler_rows("garbage\n")


def test_choose_identity_prefers_retries_then_lowest_chunk() -> None:
    def entry(state, chunk, attempt):
        return {"state": state, "next_chunk": chunk, "next_attempt": attempt}
    classified = {1: entry("advance", 6, 1), 2: entry("retry", 5, 2), 3: entry("stop", None, None)}
    assert advance.choose_identity(classified) == ((5, 2), [2])
    classified = {1: entry("advance", 6, 1), 2: entry("advance", 6, 1), 0: entry("done", None, None)}
    assert advance.choose_identity(classified) == ((6, 1), [1, 2])
    assert advance.choose_identity({0: entry("stop", None, None)}) is None
