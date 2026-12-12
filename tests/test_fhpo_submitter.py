"""Offline integration of the real submitter with stateful scheduler executables."""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

LAUNCH = Path(__file__).resolve().parents[1] / "scripts/forecasting_hpo_sd2_launch"
SUBMIT = LAUNCH / "submit_hpo_cells.sh"

SCHEDULER = r'''#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys
base = pathlib.Path(os.environ["FAKE_SCHEDULER"])
root = pathlib.Path(os.environ["FAKE_ROOT"])
name = pathlib.Path(sys.argv[0]).name
config = json.loads((base / "config.json").read_text())
with (base / "calls.jsonl").open("a") as handle:
    handle.write(json.dumps([name, *sys.argv[1:]]) + "\n")
jobs_path = base / "jobs.json"
jobs = json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
job = next((arg.split("=", 1)[1] for arg in sys.argv
            if arg.startswith(("--name=", "--job-name="))), None)
if name == "sbatch":
    rows = [json.loads(line) for line in (root / "submissions.jsonl").read_text().splitlines()]
    intent = rows[-1]
    assert intent["kind"] == "intent" and not intent["dry_run"]
    assert intent["argv"] == ["sbatch", *sys.argv[1:]]
    assert json.loads((root / "submissions" / (intent["job_name"] + ".intent.json")).read_text()) == intent
    assert job not in jobs, "duplicate fixture submission"
    jobs[job] = {"id": config.get("job_id", config.get("stdout", "12345")), "state": "PENDING"}
    if config.get("execute_batch"):
        exported = next(arg.removeprefix("--export=ALL,") for arg in sys.argv
                        if arg.startswith("--export="))
        env = dict(os.environ, **dict(item.split("=", 1) for item in exported.split(",")))
        result = subprocess.run([sys.argv[-1]], env=env, capture_output=True, text=True, timeout=5)
        jobs[job].update(state="FAILED" if result.returncode else "COMPLETED",
                         exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
    jobs_path.write_text(json.dumps(jobs))
    (base / "submitted").write_text("yes")
    print(config.get("stdout", "12345"), end="")
    print(config.get("stderr", ""), end="", file=sys.stderr)
    sys.exit(config.get("rc", 0))
if any(arg.startswith("--name=") for arg in sys.argv):
    if job in jobs:
        default = jobs[job]["id"] + "|\n" if config.get("execute_batch") and name == "sacct" else ""
        print(config.get(name + "_after", default), end="")
        sys.exit(config.get(name + "_after_rc", 0))
    print(config.get(name + "_before", ""), end="")
    sys.exit(config.get(name + "_before_rc", 0))
if "%q" in sys.argv:
    print("normal_h100\n" * config.get("queued", 0), end="")
elif "%b" in sys.argv:
    print(config.get("gres", ""), end="")
else:
    raise AssertionError(sys.argv)
'''


def put(path, value):
    path.write_text(json.dumps(value))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Bed:
    def __init__(self, base):
        self.root = base / "root with spaces"
        self.fake = base / "scheduler"
        for directory in ("bin", "logs", "submissions"):
            (self.root / directory).mkdir(parents=True)
        self.fake.mkdir()
        self.campaign = json.loads((LAUNCH / "campaign.json").read_text())
        self.campaign["campaign"] = "fhpo-20260916T000000Z"
        self.campaign["remote"]["root"] = str(self.root)
        self.campaign["remote"]["user"] = "fixture-user"
        batch = self.root / "bin/slurm_hpo_cell.sh"
        batch.write_text("#!/usr/bin/env bash\nexit 0\n")
        put(self.root / "manifest.json", {"cells": []})
        self.campaign["manifest"]["sha256"] = digest(self.root / "manifest.json")
        self.save()
        self.inventory(0)
        put(self.root / "staging-receipt.json", {
            "schema": "fhpo-staging-v1", "root": str(self.root),
            "utc": "2026-09-16T00:00:00Z", "optuna_dir_writable": True,
            **{key: self.campaign["compute_source"][key] for key in ("commit", "tree", "bundle_sha256")},
            "sif_sha256": self.campaign["sif"]["sha256"],
            "data_hashes": {row["path"]: row["sha256"] for row in self.campaign["data"]["files"]},
            "manifest_sha256": self.campaign["manifest"]["sha256"],
            "bin": {batch.name: digest(batch)},
        })
        for index in range(2):
            put(self.root / f"GO-stage-{index}.json", {
                "decision": "GO", "campaign": self.campaign["campaign"], "stage": f"s{index}"})
        self.configure()
        for name in ("sbatch", "squeue", "sacct"):
            script = self.fake / name
            script.write_text(SCHEDULER)
            script.chmod(0o755)

    def save(self):
        put(self.root / "campaign.json", self.campaign)

    def configure(self, **config):
        put(self.fake / "config.json", config)

    def inventory(self, gpus):
        # Todo 17 records zero sibling GPU use and authorizes s0/s1 limit 8:
        # .omo/evidence/forecasting-hpo-sdumont2/task-17-forecasting-hpo-sdumont2.json
        # Nonzero inventory keeps the original limit 6, never widens it.
        put(self.root / "inventory.json", {
            "gpus_in_use_by_user": gpus,
            "qos": {"normal_h100": {"MaxSubmitPU": 30}},
        })
        for row in self.campaign["stages"][:2]:
            row["limit"] = 8 if gpus == 0 else 6
        self.save()

    def run(self, *args, **env):
        environment = {key: value for key, value in os.environ.items() if not key.startswith("SBATCH_")}
        environment.update(PATH=str(self.fake) + os.pathsep + environment["PATH"],
                           USER="fixture-user", FAKE_SCHEDULER=str(self.fake), FAKE_ROOT=str(self.root))
        environment.update(env)
        return subprocess.run([str(SUBMIT), str(self.root), *args], env=environment,
                              capture_output=True, text=True, timeout=15, check=False)

    def calls(self):
        path = self.fake / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def records(self, kind):
        return [json.loads(path.read_text()) for path in (self.root / "submissions").glob(f"*.{kind}.json")]


@pytest.fixture
def bed(tmp_path):
    return Bed(tmp_path)


def expected_argv(bed, stage, array, time, *, attempt=1, chunk=1):
    job = f"{bed.campaign['campaign']}-{stage}-chunk-{chunk:02d}"
    if attempt == 2:
        job += "-attempt-2"
    return [
        "sbatch", "--parsable", "--account=hubdigital_coppe",
        "--partition=lncc-h100_shared", "--qos=normal_h100", "--cpus-per-task=8",
        "--gres=gpu:1", "--mem=40G", f"--time={time}", "--exclude=sdumont2nd2038",
        "--signal=B:USR1@900", "--nodes=1", "--ntasks=1", "--no-requeue",
        "--open-mode=append", f"--job-name={job}", f"--comment={bed.campaign['campaign']}",
        f"--array={array}", f"--output={bed.root}/logs/%x-%A_%a.out",
        f"--error={bed.root}/logs/%x-%A_%a.err",
        f"--export=ALL,FHPO_ROOT={bed.root},FHPO_STAGE={stage},FHPO_CHUNK={chunk},FHPO_ATTEMPT={attempt}",
        str(bed.root / "bin/slurm_hpo_cell.sh"),
    ]


@pytest.mark.parametrize("stage,array,time", [
    ("s0", "1-3%8", "20:00:00"), ("s1", "0-3%8", "20:00:00"),
])
def test_dry_run_exact_array_and_resources_without_submission(bed, stage, array, time):
    result = bed.run(stage, "--dry-run")
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout.splitlines()[-1])
    assert command == expected_argv(bed, stage, array, time)
    intent, = bed.records("intent")
    assert intent["argv"] == command and intent["dry_run"] is True
    assert "job_id" not in intent
    assert not any(call[0] == "sbatch" for call in bed.calls())
    assert not (bed.fake / "submitted").exists()


@pytest.mark.parametrize("mutation", ["missing", "no-go", "malformed", "wrong-campaign", "conflict"])
def test_go_refusals_precede_all_side_effects(bed, mutation):
    path = bed.root / "GO-stage-1.json"
    if mutation == "missing":
        path.unlink()
    elif mutation == "no-go":
        put(path, {"decision": "NO_GO"})
    elif mutation == "malformed":
        path.write_text("{")
    elif mutation == "wrong-campaign":
        put(path, {"decision": "GO", "campaign": "other"})
    else:
        put(bed.root / "NO_GO-stage-1.json", {"decision": "NO_GO"})
    result = bed.run("s1", "--dry-run")
    assert result.returncode == 81 and "GATE_MISSING" in result.stderr
    assert bed.calls() == [] and bed.records("intent") == []
    assert not (bed.root / ".submit.lock").exists()


@pytest.mark.parametrize("config", [{"queued": 27}, {"gres": "gpu:h100:5\n"}])
def test_capacity_refuses_before_intent(bed, config):
    if "gres" in config:
        bed.inventory(4)
    bed.configure(**config)
    result = bed.run("s1", "--dry-run")
    assert result.returncode == 79 and "QOS_SUBMIT_LIMIT" in result.stderr
    assert not bed.records("intent")
    assert not any(call[0] == "sbatch" for call in bed.calls())


def test_typed_gpu_capacity_and_available_slots(bed):
    bed.inventory(3)
    bed.configure(queued=25, gres="gpu:h100:2\ngpu:1\nN/A\n")
    result = bed.run("s1", "--dry-run")
    assert result.returncode == 0, result.stderr
    intent, = bed.records("intent")
    assert intent["gpus_in_use_before"] == 3 and intent["free_before"] == 5
    assert intent["argv"] == expected_argv(bed, "s1", "0-3%6", "20:00:00")


@pytest.mark.parametrize("gres,gpus", [
    # D13: sdumont2 squeue %b emits the gres/ prefix; every real spelling must
    # still count GPUs, including typed names and (IDX:...) suffixes.
    ("gres/gpu:1\n", 1),
    ("gres/gpu:1\ngres/gpu:1\ngres/gpu:1\n", 3),
    ("gres/gpu:h100:2\n", 2),
    ("gres/gpu:1(IDX:0)\n", 1),
    ("gres/gpu:h100:1(IDX:0-3)\n", 1),
    ("gpu:h100:2\ngres/gpu:1\n", 3),          # mixed bare + prefixed rows
    ("gres/gpu:1,gres/shard:2\n", 1),         # multi-resource comma row
    ("gres/gpu:1,shard:2\ngres/gpu:1\n", 2),  # mixed row + prefixed row
])
def test_gres_prefixed_gpu_capacity_rows(bed, gres, gpus):
    bed.inventory(gpus)
    bed.configure(gres=gres)
    result = bed.run("s1", "--dry-run")
    assert result.returncode == 0, result.stderr
    intent, = bed.records("intent")
    assert intent["gpus_in_use_before"] == gpus


def test_gres_prefixed_rows_still_enforce_the_gpu_cap(bed):
    # The observed cluster state: three foreign gres/gpu:1 rows leave 5 free
    # GPUs, enough for a 3-task finalize chunk (8-3=5 >= 3) but not for more.
    bed.inventory(3)
    bed.configure(gres="gres/gpu:1\ngres/gpu:1\ngres/gpu:1\n")
    result = bed.run("s0", "--chunk", "2", "--dry-run")
    assert result.returncode == 0, result.stderr
    intent, = bed.records("intent")
    assert intent["gpus_in_use_before"] == 3 and intent["gpu_need"] == 3
    bed.configure(gres="gres/gpu:1\n" * 6)
    refused = bed.run("s0", "--chunk", "3", "--dry-run")
    assert refused.returncode == 79 and "QOS_SUBMIT_LIMIT" in refused.stderr


@pytest.mark.parametrize("gres", [
    "gres/gpu:x\n",            # non-numeric GPU count must not count as 0
    "gres/gpu\n",              # GPU resource with no count
    "gres/gpu:h100\n",         # typed GPU with no count
    "gres/gres/gpu:1\n",       # double prefix is not a real squeue spelling
    "gres/gpu:1,garbage!!\n",  # valid GPU row plus junk resource
])
def test_malformed_gres_rows_still_refuse(bed, gres):
    bed.configure(gres=gres)
    result = bed.run("s1", "--dry-run")
    assert result.returncode == 76, result.stderr
    assert "unrecognized resource allocation" in result.stderr
    assert not bed.records("intent")


def test_limit_eight_requires_inventory(bed):
    bed.campaign["stages"][1]["limit"] = 8
    bed.save()
    (bed.root / "inventory.json").unlink()
    assert bed.run("s1", "--dry-run").returncode == 76
    assert bed.calls() == [] and bed.records("intent") == []
    put(bed.root / "inventory.json", {"gpus_in_use_by_user": 0, "qos": {"normal_h100": {"MaxSubmitPU": 30}}})
    result = bed.run("s1", "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "--array=0-3%8" in result.stdout


@pytest.mark.parametrize("mutation", ["batch", "manifest", "receipt", "array", "ambient"])
def test_invalid_inputs_never_query_or_submit(bed, mutation):
    env = {}
    if mutation == "batch":
        (bed.root / "bin/slurm_hpo_cell.sh").write_text("changed")
    elif mutation == "manifest":
        put(bed.root / "manifest.json", {"changed": True})
    elif mutation == "receipt":
        (bed.root / "staging-receipt.json").unlink()
    elif mutation == "array":
        bed.campaign["stages"][1]["array"] = "0-4"
        bed.save()
    else:
        env["SBATCH_PARTITION"] = "other"
    result = bed.run("s1", "--dry-run", **env)
    assert result.returncode == 76, result.stderr
    assert bed.calls() == [] and not bed.records("intent")


def test_intent_is_durable_before_exactly_one_sbatch_and_blocks_replay(bed):
    dry = bed.run("s1", "--dry-run")
    assert dry.returncode == 0, dry.stderr
    result = bed.run("s1")
    assert result.returncode == 0, result.stderr
    submitted, = bed.records("submitted")
    assert submitted["job_id"] == "12345" and submitted["reconciled"] is False
    assert len([call for call in bed.calls() if call[0] == "sbatch"]) == 1
    replay = bed.run("s1")
    assert replay.returncode == 80
    assert len([call for call in bed.calls() if call[0] == "sbatch"]) == 1


@pytest.mark.parametrize("rc", [0, 1])
def test_ambiguous_and_nonzero_reconcile_real_parent_id(bed, rc):
    bed.configure(stdout="connection lost", rc=rc, squeue_after="98765_[0-3%8]\n",
                  sacct_after="98765_0|\n98765_1|\n")
    result = bed.run("s1", "--chunk", "2")
    assert result.returncode == 0, result.stderr
    row, = bed.records("submitted")
    assert row["job_id"] == "98765" and row["reconciled"] is True
    assert row["chunk_index"] == 2
    sbatch_index = next(i for i, call in enumerate(bed.calls()) if call[0] == "sbatch")
    assert [call[0] for call in bed.calls()[sbatch_index + 1:]] == ["squeue", "sacct"]


@pytest.mark.parametrize("config,code,label", [
    ({"rc": 1, "stderr": "QOSMaxSubmitJobPerUserLimit"}, 79, "QOS_SUBMIT_LIMIT"),
    ({"rc": 1, "stderr": "Invalid account"}, 76, "INFRA_DEFECT"),
    ({"rc": 1, "stderr": "network failure"}, 80, "UNKNOWN_SBATCH_RESPONSE"),
    ({"rc": 0}, 80, "UNKNOWN_SBATCH_RESPONSE"),
    ({"squeue_after": "111\n", "sacct_after": "222|\n"}, 80, "UNKNOWN_SBATCH_RESPONSE"),
    ({"squeue_after": "111\n", "sacct_after_rc": 1}, 80, "UNKNOWN_SBATCH_RESPONSE"),
    ({"squeue_after": "garbage\n"}, 80, "UNKNOWN_SBATCH_RESPONSE"),
])
def test_refusal_classification_never_invents_id(bed, config, code, label):
    bed.configure(stdout="", **config)
    result = bed.run("s1")
    assert result.returncode == code and label in result.stderr
    assert not bed.records("submitted")
    assert len([call for call in bed.calls() if call[0] == "sbatch"]) == 1
    assert bed.records("reconciliation")


def test_query_failure_is_closed(bed):
    bed.configure(squeue_before_rc=1)
    result = bed.run("s1", "--dry-run")
    assert result.returncode == 76 and not bed.records("intent")


def test_integer_gate_stage_and_malformed_capacity(bed):
    put(bed.root / "GO-stage-1.json", {"decision": "GO", "stage": 1})
    assert bed.run("s1", "--dry-run").returncode == 0
    bed.configure(gres="unparseable\n")
    assert bed.run("s1", "--dry-run").returncode == 76


def test_bad_cli(bed):
    # The derived science ceiling is 39 (30 + finalize + 8 slack), so chunk 40
    # is out of range; the derived preflight ceiling is 12, so s0 chunk 13 is
    # out of range. Chunk 0 and stages outside the volve-only campaign
    # (s2/s3 do not exist) remain usage errors.
    assert bed.run("s1", "--chunk", "40").returncode == 64
    assert bed.run("s0", "--chunk", "13").returncode == 64
    assert bed.run("s1", "--chunk", "0").returncode == 64
    assert bed.run("s2").returncode == 64
    assert bed.run("s4").returncode == 64
    assert bed.calls() == []


def test_chunk_13_is_within_the_derived_science_ceiling(bed):
    # D9: the derived science ceiling is 39 (30 one-trial chunks + finalize +
    # 8 slack), so chunk 13 - refused under the old MAX_CHUNK=12 - now reaches
    # the intent/dry-run path.
    result = bed.run("s1", "--chunk", "13", "--dry-run")
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout.splitlines()[-1])
    export, = [arg for arg in argv if arg.startswith("--export=")]
    assert "FHPO_CHUNK=13" in export.split(",")
    intent, = bed.records("intent")
    assert intent["chunk_index"] == 13
    assert not any(call[0] == "sbatch" for call in bed.calls())


def test_derived_ceiling_exceeding_hard_max_is_infra_defect(bed):
    # A campaign whose derived ceiling exceeds the hard bound fails loudly
    # instead of silently clamping back below the trial target.
    bed.campaign["budget"]["measured_cost"] = {
        "cells": {"fhpo-v1/A1_missing_robust/S4/lstm": {
            "per_trial_s": 200000.0, "final_eval_s": 300000.0,
            "overhead_s": 0.0}}}
    bed.save()
    result = bed.run("s1", "--chunk", "1", "--dry-run")
    assert result.returncode == 76, result.stderr
    assert "hard max" in result.stderr
    assert bed.calls() == [] and bed.records("intent") == []


def test_preflight_n_trials_is_required_and_pinned(bed):
    # D7: preflight.n_trials is the single source of truth for the pre-flight
    # target; the submitter refuses a campaign that drops or mutates it.
    bed.campaign.pop("preflight", None)
    bed.save()
    result = bed.run("s0", "--dry-run")
    assert result.returncode == 76 and "preflight.n_trials" in result.stderr
    bed.campaign["preflight"] = {"n_trials": 2}
    bed.save()
    result = bed.run("s0", "--dry-run")
    assert result.returncode == 76 and "preflight.n_trials" in result.stderr
    assert bed.calls() == [] and bed.records("intent") == []


@pytest.mark.parametrize("attempt,code", [("3", 82), ("4", 82), ("0", 64), ("-1", 64), ("x", 64)])
def test_invalid_attempt_precedes_all_side_effects(bed, attempt, code):
    result = bed.run("s1", "--attempt", attempt, "--dry-run")
    assert result.returncode == code, result.stderr
    if code == 82:
        assert "ATTEMPT_LIMIT" in result.stderr
    assert bed.calls() == [] and bed.records("intent") == []
    assert not (bed.root / ".submit.lock").exists()


@pytest.mark.parametrize("max_attempts", [1, 3, True])
def test_retry_contract_cannot_be_widened_or_disabled(bed, max_attempts):
    bed.campaign["retry"]["max_attempts"] = max_attempts
    bed.save()
    result = bed.run("s1", "--attempt", "2", "--dry-run")
    assert result.returncode == 76, result.stderr
    assert bed.calls() == [] and bed.records("intent") == []


@pytest.mark.parametrize("stage,array,time", [
    ("s0", "1-3%8", "20:00:00"), ("s1", "0-3%8", "20:00:00"),
])
def test_attempt_two_dry_run_exact_argv(bed, stage, array, time):
    result = bed.run(stage, "--attempt", "2", "--dry-run")
    assert result.returncode == 0, result.stderr
    argv = shlex.split(result.stdout.splitlines()[-1])
    assert argv == expected_argv(bed, stage, array, time, attempt=2)
    intent, = bed.records("intent")
    assert intent["attempt"] == 2 and intent["chunk_index"] == 1
    assert intent["argv"] == argv and intent["dry_run"] is True
    assert "job_id" not in intent
    assert not any(call[0] == "sbatch" for call in bed.calls())


@pytest.mark.parametrize("gpus", [1, 2, True, "0"])
def test_limit_eight_refuses_nonzero_or_untyped_inventory(bed, gpus):
    put(bed.root / "inventory.json", {
        "gpus_in_use_by_user": gpus, "qos": {"normal_h100": {"MaxSubmitPU": 30}},
    })
    result = bed.run("s0", "--dry-run")
    assert result.returncode == 76, result.stderr
    assert bed.calls() == [] and bed.records("intent") == []


def test_legacy_attempt_one_intent_still_blocks_default_and_explicit_replay(bed):
    job = f"{bed.campaign['campaign']}-s1-chunk-01"
    path = bed.root / "submissions" / (job + ".intent.json")
    put(path, {"job_name": job, "chunk_index": 1, "kind": "intent"})
    before = path.read_bytes()
    assert bed.run("s1").returncode == 80
    assert bed.run("s1", "--attempt", "1").returncode == 80
    assert bed.calls() == [] and path.read_bytes() == before
    retry = bed.run("s1", "--attempt", "2", "--dry-run")
    assert retry.returncode == 0, retry.stderr
    assert path.read_bytes() == before
    assert not any(call[0] == "sbatch" for call in bed.calls())


@pytest.mark.parametrize("authority", ["squeue", "sacct"])
def test_attempt_two_scheduler_identity_blocks_replay_without_local_intent(bed, authority):
    bed.configure(**{authority + "_before": "12346\n"})
    result = bed.run("s1", "--attempt", "2", "--dry-run")
    assert result.returncode == 80, result.stderr
    assert not bed.records("intent")
    job = f"{bed.campaign['campaign']}-s1-chunk-01-attempt-2"
    assert all(f"--name={job}" in call for call in bed.calls())


def stage_retry_cell(bed):
    batch = bed.root / "bin/slurm_hpo_cell.sh"
    batch.write_bytes((Path(__file__).parent / "fixtures/fhpo_submitter_cell.py").read_bytes())
    batch.chmod(0o755)
    receipt_path = bed.root / "staging-receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["bin"][batch.name] = digest(batch)
    put(receipt_path, receipt)


@pytest.mark.parametrize("ambiguous", [False, True])
def test_failed_chunk_one_retries_once_with_distinct_intents_and_receipts(bed, ambiguous):
    stage_retry_cell(bed)
    bed.configure(execute_batch=True)
    first = bed.run("s1")
    assert first.returncode == 0, first.stderr
    first_intent, = bed.records("intent")
    assert first_intent["attempt"] == first_intent["chunk_index"] == 1
    first_path = bed.root / "submissions" / (first_intent["job_name"] + ".intent.json")
    first_bytes = first_path.read_bytes()
    failed_path = bed.root / "receipts/cell-03.chunk-01.attempt-1.json"
    failed_bytes = failed_path.read_bytes()
    failed = json.loads(failed_bytes)
    assert failed == {"stage": "s1", "chunk_index": 1, "attempt": 1,
                      "disposition": "failed_execution", "exit_code": 72}
    jobs = json.loads((bed.fake / "jobs.json").read_text())
    assert jobs[first_intent["job_name"]]["state"] == "FAILED"
    assert jobs[first_intent["job_name"]]["exit_code"] == 72

    # Keep attempt 1 in accounting: only the new name may pass the identity guard.
    bed.configure(execute_batch=True, job_id="12346",
                  stdout="connection lost" if ambiguous else "12346", rc=1 if ambiguous else 0)
    second = bed.run("s1", "--chunk", "1", "--attempt", "2")
    assert second.returncode == 0, second.stderr
    intents = sorted(bed.records("intent"), key=lambda row: row["attempt"])
    assert len(intents) == 2 and intents[0] == first_intent
    assert intents[1]["job_name"] == first_intent["job_name"] + "-attempt-2"
    assert intents[1]["attempt"] == 2 and intents[1]["chunk_index"] == 1
    assert first_path.read_bytes() == first_bytes and failed_path.read_bytes() == failed_bytes
    success = json.loads((bed.root / "receipts/cell-03.chunk-01.attempt-2.json").read_text())
    assert success == {"stage": "s1", "chunk_index": 1, "attempt": 2,
                       "disposition": "artifact_ready", "exit_code": 0}
    jobs = json.loads((bed.fake / "jobs.json").read_text())
    assert len(jobs) == 2 and jobs[intents[1]["job_name"]]["state"] == "COMPLETED"
    submissions = sorted(bed.records("submitted"), key=lambda row: row["attempt"])
    assert [(row["attempt"], row["job_id"], row["reconciled"]) for row in submissions] == [
        (1, "12345", False), (2, "12346", ambiguous)]
    calls = bed.calls()
    assert [call for call in calls if call[0] == "sbatch"] == [
        expected_argv(bed, "s1", "0-3%8", "20:00:00", attempt=attempt) for attempt in (1, 2)]
    if ambiguous:
        reconciliation, = bed.records("reconciliation")
        assert reconciliation["attempt"] == 2 and reconciliation["job_ids"] == ["12346"]
        assert reconciliation["errors"] == []
        assert [call[0] for call in calls[-2:]] == ["squeue", "sacct"]
    assert bed.run("s1", "--attempt", "1").returncode == 80
    assert bed.run("s1", "--attempt", "2").returncode == 80
    third = bed.run("s1", "--attempt", "3")
    assert third.returncode == 82 and "ATTEMPT_LIMIT" in third.stderr
    assert bed.calls() == calls  # Refusals do not even probe, let alone resubmit.
    assert sorted(bed.records("intent"), key=lambda row: row["attempt"]) == intents
