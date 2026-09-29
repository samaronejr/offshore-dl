"""Audited walltime/bin amendments of a staged campaign root (host, Python 3.9).

The real amend tool, production submitter, driver and planner run against
fixture roots; only the scheduler executables are fakes on PATH.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_fhpo_advance import CAMPAIGN_ID, LAUNCH, Bed, digest, parse, put
from tests.test_fhpo_cell_script import cost, planner_env, planner_fixture, run_planner

AMEND = LAUNCH / "amend_campaign.py"
SPEC = importlib.util.spec_from_file_location("fhpo_test_amend_campaign", AMEND)
assert SPEC is not None and SPEC.loader is not None
amend = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(amend)

COMMIT = "a" * 40
SQUEUE = r'''#!/usr/bin/env python3
import os, pathlib, sys
base = pathlib.Path(os.environ["FAKE_AMEND_SCHEDULER"])
with (base / "calls.txt").open("a") as handle:
    handle.write(" ".join(sys.argv[1:]) + "\n")
if (base / "fail").exists():
    sys.exit(1)
path = base / "jobs.txt"
print(path.read_text() if path.exists() else "", end="")
'''


def live_like(tmp_path: Path) -> Bed:
    """A staged batch root whose bin predates the amendment tool."""
    bed = Bed(tmp_path)
    bed.campaign["batch"] = {"schema": "fhpo-batch-v1", "fresh_studies": True,
                             "qualification": False, "n_trials_target": 15,
                             "max_gpus_per_job": 2}
    bed.campaign["science"]["n_trials"] = 15
    bed.save()
    for source in LAUNCH.iterdir():
        if source.suffix in (".py", ".sh") and source.name not in (
                "amend_campaign.py", "slurm_hpo_cell.sh"):
            shutil.copyfile(source, bed.root / "bin" / source.name)
    staging = json.loads((bed.root / "staging-receipt.json").read_text())
    staging["bin"] = {path.name: digest(path) for path in (bed.root / "bin").iterdir()}
    put(bed.root / "staging-receipt.json", staging)
    bed.receipt(0, 1, 1, "chunk_exhausted", attempted=0, complete=0, plan_reason="NO_TRIAL_FITS")
    for name in ("checkout", "optuna", "receipts", "sif", "data/processed"):
        put(bed.root / name / "sentinel.json", {"untouched": name})
    return bed


def upload(tmp_path: Path, **overrides: str) -> Path:
    directory = tmp_path / "upload"
    directory.mkdir(exist_ok=True)
    for source in LAUNCH.iterdir():
        if source.suffix in (".py", ".sh"):
            shutil.copyfile(source, directory / source.name)
    for name, suffix in overrides.items():
        path = directory / name.replace("__", ".")
        path.write_text(path.read_text() + suffix)
    return directory


def fake_scheduler(tmp_path: Path, jobs: str = "", fail: bool = False) -> Path:
    base = tmp_path / "amend-scheduler"
    base.mkdir(exist_ok=True)
    script = base / "squeue"
    script.write_text(SQUEUE)
    script.chmod(0o755)
    (base / "jobs.txt").write_text(jobs)
    if fail:
        (base / "fail").write_text("1")
    elif (base / "fail").exists():
        (base / "fail").unlink()
    return base


def run_amend(bed: Bed, *args: str, jobs: str = "", fail: bool = False) -> subprocess.CompletedProcess:
    base = fake_scheduler(bed.root.parent, jobs, fail)
    environment = dict(os.environ, PATH=str(base) + os.pathsep + os.environ["PATH"],
                       FAKE_AMEND_SCHEDULER=str(base), USER="fixture-user")
    return subprocess.run([sys.executable, "-B", str(AMEND), args[0], "--root", str(bed.root), *args[1:]],
                          env=environment, capture_output=True, text=True, timeout=60, check=False)


def amend_bin(bed: Bed, source: Path, **kwargs) -> subprocess.CompletedProcess:
    return run_amend(bed, "bin", "--from", str(source), "--commit", COMMIT,
                     "--reason", "install amendment-aware launcher", **kwargs)


def amend_walltime(bed: Bed, time: str, stage: str = "s1") -> subprocess.CompletedProcess:
    return run_amend(bed, "walltime", "--stage", stage, "--time", time,
                     "--reason", "DeepONet batch_size 16 needs 14-20+ h per trial")


def amended(tmp_path: Path) -> Bed:
    bed = live_like(tmp_path)
    assert amend_bin(bed, upload(tmp_path)).returncode == 0
    result = amend_walltime(bed, "30:00:00")
    assert result.returncode == 0, result.stderr
    return bed


def submit(bed: Bed, *args: str) -> subprocess.CompletedProcess:
    environment = {key: value for key, value in os.environ.items() if not key.startswith("SBATCH_")}
    environment.update(PATH=str(bed.fake) + os.pathsep + environment["PATH"],
                       USER="fixture-user", FAKE_SCHEDULER=str(bed.fake))
    return subprocess.run(["bash", str(bed.root / "bin/submit_hpo_cells.sh"), str(bed.root), "s1", *args],
                          env=environment, capture_output=True, text=True, timeout=60, check=False)


def dry_run_time(bed: Bed, index: int, chunk: int = 1) -> str:
    result = submit(bed, "--batch-mode", "--batch-gpus", "2", "--array", str(index),
                    "--chunk", str(chunk), "--dry-run")
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout.splitlines()[-1])
    return next(arg for arg in argv if arg.startswith("--time="))[len("--time="):]


def chain_files(bed: Bed) -> list:
    directory = bed.root / "amendments"
    return sorted(path.name for path in directory.iterdir()) if directory.exists() else []


# ------------------------------------------------------------ resolution


def test_effective_walltime_resolution(tmp_path: Path) -> None:
    bed = live_like(tmp_path)
    campaign = json.loads((bed.root / "campaign.json").read_text())
    chain, head = amend.load_chain(bed.root)
    assert (chain, head) == ([], None)
    assert amend.effective_walltime(campaign, chain, "s1", [1]) == ("20:00:00", None)
    assert amend_bin(bed, upload(tmp_path)).returncode == 0
    assert amend_walltime(bed, "30:00:00").returncode == 0
    chain, head = amend.load_chain(bed.root)
    assert head == {"sequence": 2, "sha256": digest(bed.root / "amendments/0002-walltime.json")}
    assert amend.effective_walltime(campaign, chain, "s1", [1]) == ("30:00:00", 2)
    assert amend.effective_walltime(campaign, chain, "s1", [3]) == ("30:00:00", 2)
    # A declared expected refusal keeps its documented refusal walltime.
    assert amend.effective_walltime(campaign, chain, "s1", [0]) == ("20:00:00", None)
    assert amend.effective_walltime(campaign, chain, "s1", [0, 1]) == ("20:00:00", None)
    assert amend.effective_walltime(campaign, chain, "s0", [1]) == ("20:00:00", None)
    assert amend_walltime(bed, "36:00:00").returncode == 0
    chain, _ = amend.load_chain(bed.root)
    assert amend.effective_walltime(campaign, chain, "s1", [2]) == ("36:00:00", 3)
    row = json.loads((bed.root / "amendments/0003-walltime.json").read_text())
    assert (row["previous_time"], row["time"], row["cells"]) == ("30:00:00", "36:00:00", [1, 2, 3])
    assert row["previous_sha256"] == digest(bed.root / "amendments/0002-walltime.json")
    assert row["campaign_sha256"] == digest(bed.root / "campaign.json")


# ------------------------------------------------------------- submitter


def test_submitter_time_follows_amendment_for_new_submissions(tmp_path: Path) -> None:
    bed = live_like(tmp_path)
    assert amend_bin(bed, upload(tmp_path)).returncode == 0
    assert dry_run_time(bed, 1) == "20:00:00"
    assert amend_walltime(bed, "30:00:00").returncode == 0
    assert dry_run_time(bed, 1) == "30:00:00"
    assert dry_run_time(bed, 0, chunk=2) == "20:00:00"  # cell 0: documented refusal
    intents = [json.loads(path.read_text()) for path in sorted((bed.root / "submissions").glob("*.intent.json"))]
    by_time = {(row["array_indices"][0], row["walltime"], row["walltime_amendment"]) for row in intents}
    assert by_time == {(1, "20:00:00", None), (1, "30:00:00", 2), (0, "20:00:00", None)}
    head = {"sequence": 2, "sha256": digest(bed.root / "amendments/0002-walltime.json")}
    assert [row["amendment_head"] for row in intents if row["walltime"] == "30:00:00"] == [head]


def test_driver_submits_amended_walltime_and_keeps_expected_refusal(tmp_path: Path) -> None:
    bed = amended(tmp_path)
    result = bed.run("s1", "--batch-mode")
    assert result.returncode == 0, result.stdout + result.stderr
    assert parse(result)["array"] == "1"
    cells = bed.latest()["cells"]
    assert cells["0"]["action"] == "STOP:REFUSAL_DETERMINISTIC:NO_TRIAL_FITS"
    assert cells["1"]["walltime_s"] == 30 * 3600 and cells["0"]["walltime_s"] == 20 * 3600
    call, = bed.sbatch_calls()
    assert "--time=30:00:00" in call and call[-1].endswith("slurm_hpo_batch.sh")


def test_legacy_campaign_without_amendments_is_unchanged(tmp_path: Path) -> None:
    bed = Bed(tmp_path)  # grouped legacy root; its bin has no amendment tool
    result = submit(bed, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "--time=20:00:00" in shlex.split(result.stdout.splitlines()[-1])
    intent, = [json.loads(path.read_text()) for path in (bed.root / "submissions").glob("*.intent.json")]
    assert (intent["walltime"], intent["walltime_amendment"], intent["amendment_head"]) == ("20:00:00", None, None)
    assert not (bed.root / "amendments").exists()
    assert parse(bed.run("s1", "--dry-run"))["decision"] == "SUBMIT"
    assert bed.latest()["walltime_s"] == 72000 and bed.latest()["chunk_ceiling"] == 39


# --------------------------------------------------------------- planner


@pytest.mark.parametrize("time,kind", [("30:00:00", "run"), ("20:00:00", "chunk_exhausted")])
def test_planner_uses_this_jobs_submitted_limit(tmp_path: Path, time: str, kind: str) -> None:
    manifest = json.loads((LAUNCH / "manifest.json").read_text())
    run = planner_fixture(tmp_path, index=1, measured_cost={
        "cells": {manifest["cells"][1]["cell_id"]: cost(70000, 60000, 30)}})
    (tmp_path / "bin").mkdir()
    shutil.copyfile(LAUNCH / "hpo_batch.py", tmp_path / "bin/hpo_batch.py")
    job = "fhpo-20260916T000000Z-s1-chunk-01-cell-01"
    put(tmp_path / "submissions" / (job + ".intent.json"), {
        "kind": "intent", "dry_run": False, "job_name": job, "stage": "s1",
        "chunk_index": 1, "attempt": 1, "argv": ["sbatch", "--time=" + time, "--array=1%1"]})
    # A later amendment of the campaign cannot extend an already submitted job.
    put(tmp_path / "amendments" / "0001-walltime.json", {"time": "48:00:00"})
    result = run_planner(tmp_path, planner_env(tmp_path, "s1", 1, 1, index=1,
                                               extra={"SLURM_JOB_NAME": job, "FHPO_BATCH_GPUS": "2"}))
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    limit = amend.walltime_seconds(time)
    assert plan["kind"] == kind and plan["walltime_s"] == limit
    assert plan["walltime_source"] == "intent:" + job + ".intent.json"
    assert limit - 5 <= plan["remaining_walltime_s"] <= limit
    if kind == "run":
        assert plan["training_budget_s"] == plan["remaining_walltime_s"] - (30 + 1020 + 1800)
    else:
        assert plan["reason"] == "NO_TRIAL_FITS"


@pytest.mark.parametrize("actual,expected,source", [
    ("1-00:00:00", 86400, "slurm:24:00:00<intent:"),  # lowered after submission
    ("1-12:00:00", 108000, "intent:"),                 # never extended beyond the intent
    (None, 108000, "intent:"),                          # scheduler unavailable: intent
])
def test_planner_caps_the_intent_by_the_actual_slurm_limit(
        tmp_path: Path, actual: str | None, expected: int, source: str) -> None:
    manifest = json.loads((LAUNCH / "manifest.json").read_text())
    run = planner_fixture(tmp_path, index=1, measured_cost={
        "cells": {manifest["cells"][1]["cell_id"]: cost(70000, 60000, 30)}})
    (tmp_path / "bin").mkdir()
    shutil.copyfile(LAUNCH / "hpo_batch.py", tmp_path / "bin/hpo_batch.py")
    job = "fhpo-20260916T000000Z-s1-chunk-01-cell-01"
    put(tmp_path / "submissions" / (job + ".intent.json"), {
        "kind": "intent", "dry_run": False, "job_name": job, "stage": "s1",
        "chunk_index": 1, "attempt": 1, "argv": ["sbatch", "--time=30:00:00", "--array=1%1"]})
    fake = tmp_path / "fake-slurm"
    fake.mkdir()
    squeue = fake / "squeue"
    squeue.write_text("#!/bin/sh\n" + ("printf '%s\\n' '" + actual + "'\n" if actual else "exit 1\n"))
    squeue.chmod(0o755)
    env = planner_env(tmp_path, "s1", 1, 1, index=1, extra={
        "SLURM_JOB_NAME": job, "SLURM_JOB_ID": "12345", "FHPO_BATCH_GPUS": "2",
        "PATH": str(fake) + os.pathsep + os.environ["PATH"]})
    result = run_planner(tmp_path, env)
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    assert plan["walltime_s"] == expected and plan["walltime_source"].startswith(source)
    assert expected - 5 <= plan["remaining_walltime_s"] <= expected


def test_planner_refuses_an_intent_of_another_identity(tmp_path: Path) -> None:
    run = planner_fixture(tmp_path, index=1)
    job = "fhpo-20260916T000000Z-s1-chunk-01-cell-01"
    put(tmp_path / "submissions" / (job + ".intent.json"), {
        "kind": "intent", "dry_run": False, "job_name": job, "stage": "s1",
        "chunk_index": 2, "attempt": 1, "argv": ["sbatch", "--time=30:00:00"]})
    result = run_planner(tmp_path, planner_env(tmp_path, "s1", 1, 1, index=1,
                                               extra={"SLURM_JOB_NAME": job}))
    assert result.returncode == 65 and "JOB_INTENT_INVALID" in result.stderr
    assert not (run / "plan.json").exists()


def test_planner_without_intent_uses_campaign_stage_time(tmp_path: Path) -> None:
    run = planner_fixture(tmp_path)
    result = run_planner(tmp_path, planner_env(tmp_path, "s1", 1, 1))
    assert result.returncode == 0, result.stderr
    plan = json.loads((run / "plan.json").read_text())
    assert (plan["walltime_s"], plan["walltime_source"]) == (72000, "campaign")


# ------------------------------------------------------------ chain guards


@pytest.mark.parametrize("damage", ["edit-earlier", "delete-earlier", "stray-file", "campaign-changed",
                                    "forged-decrease", "forged-over-cap", "forged-refusal-cell"])
def test_tampered_or_broken_chain_is_refused(tmp_path: Path, damage: str) -> None:
    bed = amended(tmp_path)
    directory = bed.root / "amendments"
    first = directory / "0001-bin.json"
    if damage == "edit-earlier":
        first.chmod(0o644)
        row = json.loads(first.read_text())
        row["reason"] = "edited later"
        first.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    elif damage == "delete-earlier":
        first.chmod(0o644)
        first.unlink()
    elif damage == "stray-file":
        (directory / "notes.txt").write_text("unaudited\n")
    elif damage == "campaign-changed":
        bed.campaign["budget"]["gate_hours"] = 170.0
        bed.save()
    else:
        row = json.loads((directory / "0002-walltime.json").read_text())
        row.update(sequence=3, previous_time="30:00:00",
                   previous_sha256=digest(directory / "0002-walltime.json"))
        row.update({"forged-decrease": {"time": "20:00:00"},
                    "forged-over-cap": {"time": "48:00:01"},
                    "forged-refusal-cell": {"time": "32:00:00", "cells": [0, 1, 2, 3]}}[damage])
        put(directory / "0003-walltime.json", row)
    with pytest.raises(amend.AmendmentError):
        amend.load_chain(bed.root)
    before = sorted(path.name for path in (bed.root / "submissions").iterdir())
    result = submit(bed, "--batch-mode", "--batch-gpus", "2", "--array", "1", "--dry-run")
    assert result.returncode == 76 and "AMENDMENT" in result.stderr
    assert sorted(path.name for path in (bed.root / "submissions").iterdir()) == before
    driver = bed.run("s1", "--batch-mode", "--dry-run")
    assert driver.returncode == 2 and "AMENDMENT" in driver.stderr
    assert bed.sbatch_calls() == []


@pytest.mark.parametrize("time,message", [
    ("20:00:00", "WALLTIME_NOT_ABOVE_STAGED"), ("19:59:59", "WALLTIME_NOT_ABOVE_STAGED"),
    ("48:00:01", "WALLTIME_ABOVE_CAP"), ("72:00:00", "WALLTIME_ABOVE_CAP"),
    ("30:60:00", "WALLTIME_INVALID"), ("30h", "WALLTIME_INVALID"),
])
def test_walltime_stays_above_staged_and_capped(tmp_path: Path, time: str, message: str) -> None:
    bed = live_like(tmp_path)
    assert amend_bin(bed, upload(tmp_path)).returncode == 0
    result = amend_walltime(bed, time)
    assert result.returncode == 65 and message in result.stderr
    assert chain_files(bed) == ["0001-bin.json"]
    assert amend_walltime(bed, "48:00:00").returncode == 0
    unchanged = amend_walltime(bed, "48:00:00")
    assert unchanged.returncode == 65 and "WALLTIME_UNCHANGED" in unchanged.stderr
    assert chain_files(bed) == ["0001-bin.json", "0002-walltime.json"]


def test_walltime_can_be_lowered_but_not_to_the_staged_time(tmp_path: Path) -> None:
    # The association MaxWall (24 h) was below the first amendment (30 h).
    bed = live_like(tmp_path)
    assert amend_bin(bed, upload(tmp_path)).returncode == 0
    assert amend_walltime(bed, "30:00:00").returncode == 0
    assert amend_walltime(bed, "24:00:00").returncode == 0
    floor = amend_walltime(bed, "20:00:00")
    assert floor.returncode == 65 and "WALLTIME_NOT_ABOVE_STAGED" in floor.stderr
    assert chain_files(bed) == ["0001-bin.json", "0002-walltime.json", "0003-walltime.json"]
    chain, _ = amend.load_chain(bed.root)
    assert amend.effective_walltime(bed.campaign, chain, "s1", [1]) == ("24:00:00", 3)
    assert amend.effective_walltime(bed.campaign, chain, "s1", [0])[1] is None


def test_walltime_requires_an_amendment_aware_bin(tmp_path: Path) -> None:
    bed = live_like(tmp_path)
    result = amend_walltime(bed, "30:00:00")
    assert result.returncode == 65 and "BIN_AMENDMENT_REQUIRED" in result.stderr
    assert chain_files(bed) == []


# ------------------------------------------------------------------- bin


def test_bin_amendment_installs_keeps_previous_and_touches_nothing_else(tmp_path: Path) -> None:
    bed = live_like(tmp_path)
    old = json.loads((bed.root / "staging-receipt.json").read_text())["bin"]
    protected = {path: path.read_bytes() for path in bed.root.rglob("*")
                 if path.is_file() and path.parts[len(bed.root.parts)] not in ("bin", "amendments")}
    source = upload(tmp_path)
    # Unchanged late-loaded coordinator files: running allocations are safe.
    result = amend_bin(bed, source, jobs=CAMPAIGN_ID + "-s1-chunk-03-cell-03\n")
    assert result.returncode == 0, result.stderr
    assert {path.name: digest(path) for path in (bed.root / "bin.prev-1").iterdir()} == old
    new = {path.name: digest(path) for path in source.iterdir()}
    assert {path.name: digest(path) for path in (bed.root / "bin").iterdir()} == new
    row = json.loads((bed.root / "amendments/0001-bin.json").read_text())
    assert (row["kind"], row["commit"], row["previous_dir"]) == ("bin", COMMIT, "bin.prev-1")
    assert (row["bin"], row["previous_bin"], row["previous_sha256"]) == (new, old, None)
    assert row["changed"] == sorted(name for name in new if new[name] != old.get(name))
    assert {path: path.read_bytes() for path in protected} == protected
    assert not [path for path in bed.root.rglob("*") if path.is_file() and path not in protected
                and path.parts[len(bed.root.parts)] not in ("bin", "bin.prev-1", "amendments")
                and path.name != ".submit.lock"]


def test_submitter_verifies_bin_against_latest_amendment(tmp_path: Path) -> None:
    bed = live_like(tmp_path)
    source = upload(tmp_path)
    before = submit(bed, "--batch-mode", "--batch-gpus", "2", "--array", "1", "--dry-run")
    assert before.returncode == 0, before.stderr  # staged bin matches the staging receipt
    assert amend_bin(bed, source).returncode == 0
    # The staging receipt no longer matches bin; the amendment's hashes do.
    assert dry_run_time(bed, 1) == "20:00:00"
    worker = bed.root / "bin/hpo_batch_worker.py"
    worker.write_text(worker.read_text() + "# drift\n")
    result = submit(bed, "--batch-mode", "--batch-gpus", "2", "--array", "1", "--dry-run")
    assert result.returncode == 76 and "mismatch: hpo_batch_worker.py" in result.stderr
    assert amend_walltime(bed, "30:00:00").returncode == 65


def test_bin_amendment_refuses_a_drifted_bin(tmp_path: Path) -> None:
    bed = live_like(tmp_path)
    cell = bed.root / "bin/slurm_hpo_cell.sh"
    cell.write_text(cell.read_text() + "# drift\n")
    result = amend_bin(bed, upload(tmp_path))
    assert result.returncode == 65 and "BIN_HASH_MISMATCH" in result.stderr
    assert chain_files(bed) == [] and not (bed.root / "bin.prev-1").exists()


@pytest.mark.parametrize("fail", [False, True])
def test_bin_amendment_refuses_late_loaded_change_while_campaign_jobs_are_queued(tmp_path: Path, fail: bool) -> None:
    bed = live_like(tmp_path)
    before = {path.name: digest(path) for path in (bed.root / "bin").iterdir()}
    source = upload(tmp_path, hpo_batch__py="# exit-hang change\n")
    result = amend_bin(bed, source, jobs="other-campaign-job\n" + CAMPAIGN_ID + "-s1-chunk-03-cell-03\n",
                       fail=fail)
    assert result.returncode == 65
    assert ("SCHEDULER_QUERY_FAILED" if fail else "CAMPAIGN_JOBS_ACTIVE") in result.stderr
    assert {path.name: digest(path) for path in (bed.root / "bin").iterdir()} == before
    assert chain_files(bed) == [] and not (bed.root / "bin.prev-1").exists()
    assert amend_bin(bed, source, jobs="other-campaign-job\n").returncode == 0


def test_bin_amendment_cannot_drop_files_or_skip_the_tool(tmp_path: Path) -> None:
    bed = live_like(tmp_path)
    source = upload(tmp_path)
    (source / "gpu_gate.py").unlink()
    result = amend_bin(bed, source)
    assert result.returncode == 65 and "BIN_FILE_REMOVED" in result.stderr
    source = upload(tmp_path)
    shutil.copyfile(LAUNCH / "gpu_gate.py", source / "gpu_gate.py")
    (source / "amend_campaign.py").unlink()
    result = amend_bin(bed, source)
    assert result.returncode == 65 and "amend_campaign.py" in result.stderr
    assert chain_files(bed) == []
