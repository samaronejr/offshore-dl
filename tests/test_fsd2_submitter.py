"""Submitter integration: real Bash entry point, file-scripted Slurm fakes only."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
from datetime import datetime
from pathlib import Path
from typing import cast, final

import pytest

LAUNCH = Path(__file__).resolve().parents[1] / "scripts/forecasting_sd2_direct_launch"
SUBMITTER = LAUNCH / "submit_forecasting_cells.sh"
BATCH_SCRIPT = LAUNCH / "slurm_forecasting_cell.sh"
CAMPAIGN = "fsd2-20260914T121500Z"
STAGING_UTC = "2026-09-14T12:20:00Z"
SLURM = {
    "account": "hubdigital_coppe", "partition": "lncc-h100_shared", "qos": "normal_h100",
    "gres": "gpu:1", "cpus_per_task": 8, "mem": "40G", "time": "12:00:00",
    "exclude": "sdumont2nd2038", "signal": "B:USR1@900", "max_submit_pu": 30,
    "gpu_cap_pu": 8, "cpu_cap_pu": 192,
}
STAGES = [
    {"label": "s1", "array": "0-1", "limit": 2, "gate": None},
    {"label": "s2a", "array": "2-15", "limit": 6, "gate": "GO-stage-2.json"},
    {"label": "s2b", "array": "16-29", "limit": 6, "gate": "GO-stage-2.json"},
    {"label": "s3", "array": "30-39", "limit": 6, "gate": "GO-stage-3.json"},
]
RETRY_DISPOSITIONS = ["failed_execution", "killed_walltime", "killed_external"]

FAKE_SBATCH = """#!/usr/bin/env bash
set -euo pipefail
dir=${FSD2_FAKE_DIR:?}
# Check the durable intent at the submission boundary, not just after script exit.
python3 -B -c '
import json, os, pathlib, sys
root = pathlib.Path(os.environ["FAKE_ROOT"])
rows = (root / "submissions.jsonl").read_text().splitlines()
row = json.loads(rows[-1])
assert row["kind"] == "intent"
assert row["argv"] == ["sbatch", *sys.argv[1:]]
assert rows[-1] == json.dumps(row, sort_keys=True, separators=(",", ":"))
assert (root / "submissions" / (row["job_name"] + ".intent.json")).read_text() == rows[-1] + "\\n"
' "$@"
printf '%s\\n' "$@" > "$dir/sbatch.argv"
printf 'called\\n' >> "$dir/sbatch.calls"
if [[ -f $dir/sbatch.queued ]]; then
    name=
    for arg in "$@"; do
        case $arg in --job-name=*) name=${arg#--job-name=} ;; esac
    done
    printf '%s|%s\\n' "$(< "$dir/sbatch.queued")" "$name" >> "$dir/squeue.out"
fi
if [[ -f $dir/sbatch.stdout ]]; then cat "$dir/sbatch.stdout"; fi
if [[ -f $dir/sbatch.stderr ]]; then cat "$dir/sbatch.stderr" >&2; fi
rc=0
if [[ -f $dir/sbatch.rc ]]; then rc=$(< "$dir/sbatch.rc"); fi
exit "$rc"
"""

FAKE_QUERY = """#!/usr/bin/env bash
set -euo pipefail
dir=${FSD2_FAKE_DIR:?}
source=$dir/COMMAND.out
name=
for arg in "$@"; do
    case $arg in --name=*) name=${arg#--name=} ;; esac
done
printf '%s\\n' "$*" >> "$dir/COMMAND.calls"
rc=0
if [[ -f $dir/COMMAND.rc ]]; then rc=$(< "$dir/COMMAND.rc"); fi
if [[ -f $dir/sbatch.argv ]]; then
    if [[ -f $dir/COMMAND.after ]]; then source=$dir/COMMAND.after; fi
    if [[ -f $dir/COMMAND.after.rc ]]; then rc=$(< "$dir/COMMAND.after.rc"); fi
fi
if (( rc )); then printf 'COMMAND unavailable\\n' >&2; exit "$rc"; fi
[[ -f $source ]] || exit 0
while IFS='|' read -r id row_name; do
    [[ -n $id ]] || continue
    if [[ -n $name && $row_name != "$name" ]]; then continue; fi
    printf '%s\\n' "$id"
done < "$source"
"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, value: object) -> None:
    _ = path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def contract_argv(root: Path, stage_label: str, array_spec: str, attempt: int) -> list[str]:
    return [
        "sbatch", "--parsable", "--account=hubdigital_coppe", "--partition=lncc-h100_shared",
        "--qos=normal_h100", "--nodes=1", "--ntasks=1", "--cpus-per-task=8", "--gres=gpu:1",
        "--mem=40G", "--time=12:00:00", "--no-requeue", "--open-mode=append",
        "--signal=B:USR1@900", "--exclude=sdumont2nd2038",
        f"--job-name={CAMPAIGN}-{stage_label}", f"--comment={CAMPAIGN}", f"--array={array_spec}",
        f"--output={root}/logs/%x-%A_%a.out", f"--error={root}/logs/%x-%A_%a.err",
        f"--export=ALL,FSD2_ROOT={root},FSD2_STAGE={stage_label},FSD2_ATTEMPT={attempt}",
        f"{root}/bin/slurm_forecasting_cell.sh",
    ]


@final
class Bed:
    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "campaign-root"
        self.fake = tmp_path / "fake-bin"
        self.cwd = tmp_path / "login-cwd"
        for name in ("bin", "logs", "receipts", "submissions", "results"):
            (self.root / name).mkdir(parents=True)
        self.fake.mkdir()
        self.cwd.mkdir()
        batch = self.root / "bin/slurm_forecasting_cell.sh"
        _ = batch.write_bytes(BATCH_SCRIPT.read_bytes())
        batch.chmod(0o755)
        _json(self.root / "campaign.json", {
            "schema": "fsd2-campaign-v1", "campaign": CAMPAIGN,
            "created_utc": "2026-09-14T12:15:00Z",
            "remote": {"ssh_alias": "sdumont", "user": "samarone.lima", "root": str(self.root)},
            "slurm": SLURM, "stages": STAGES,
            "retry": {"max_attempts": 2, "retry_dispositions": RETRY_DISPOSITIONS},
        })
        _json(self.root / "staging-receipt.json", {
            "schema": "fsd2-staging-v1", "utc": STAGING_UTC, "root": str(self.root),
            "data_files_verified": 13, "bin": {"slurm_forecasting_cell.sh": _sha256(batch)},
        })
        _ = (self.root / "submissions.jsonl").write_text("", encoding="utf-8")
        for name in ("sbatch", "squeue", "sacct"):
            script = self.fake / name
            _ = script.write_text(
                FAKE_SBATCH if name == "sbatch" else FAKE_QUERY.replace("COMMAND", name),
                encoding="utf-8",
            )
            script.chmod(0o755)

    def queue(self, *rows: tuple[str, str]) -> None:
        _ = (self.fake / "squeue.out").write_text(
            "".join(f"{job_id}|{name}\n" for job_id, name in rows), encoding="utf-8"
        )

    def accounting(self, *rows: tuple[str, str]) -> None:
        _ = (self.fake / "sacct.out").write_text(
            "".join(f"{job_id}|{name}\n" for job_id, name in rows), encoding="utf-8"
        )

    def sbatch(self, stdout: str = "", rc: int = 0, stderr: str = "", queued: str | None = None) -> None:
        for suffix, value in (("stdout", stdout), ("stderr", stderr), ("rc", str(rc))):
            _ = (self.fake / f"sbatch.{suffix}").write_text(value, encoding="utf-8")
        if queued is not None:
            _ = (self.fake / "sbatch.queued").write_text(queued, encoding="utf-8")

    def go(self, name: str = "GO-stage-2.json") -> None:
        _json(self.root / name, {"decision": "GO", "total_hours": 28.041})

    def attempt_receipt(self, index: int, disposition: str, attempt: int = 1) -> None:
        _json(self.root / f"receipts/cell-{index:02d}.attempt-{attempt}.json", {
            "schema": "fsd2-cell-receipt-v1", "array_index": index,
            "attempt": attempt, "disposition": disposition,
        })

    def authorization(self, stage: str, indices: list[int], reasons: dict[str, str]) -> None:
        _json(self.root / f"submissions/{CAMPAIGN}-r{stage}.retry-authorization.json", {
            "schema": "fsd2-retry-authorization-v1", "campaign": CAMPAIGN, "stage": stage,
            "indices": indices, "reasons": reasons,
            "validated_sha256": {str(index): f"{index:064x}" for index in indices},
            "utc": "2026-09-14T18:00:00Z",
        })

    def run(self, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        environment = {key: value for key, value in os.environ.items() if not key.startswith("SBATCH_")}
        environment.update(
            PATH=f"{self.fake}{os.pathsep}{environment['PATH']}", USER="samarone.lima",
            FSD2_FAKE_DIR=str(self.fake), FAKE_ROOT=str(self.root), PYTHONDONTWRITEBYTECODE="1",
        )
        environment.update(env or {})
        return subprocess.run(
            ["bash", str(SUBMITTER), str(self.root), *args], cwd=self.cwd, env=environment,
            capture_output=True, text=True, timeout=10, check=False,
        )

    def journal(self) -> list[dict[str, object]]:
        text = (self.root / "submissions.jsonl").read_text(encoding="utf-8")
        return [cast(dict[str, object], json.loads(line)) for line in text.splitlines()]

    def record(self, stage_label: str, kind: str) -> dict[str, object]:
        path = self.root / f"submissions/{CAMPAIGN}-{stage_label}.{kind}.json"
        return cast(dict[str, object], json.loads(path.read_text(encoding="utf-8")))

    def sbatch_argv(self) -> list[str]:
        return (self.fake / "sbatch.argv").read_text(encoding="utf-8").splitlines()

    def sbatch_called(self) -> bool:
        return (self.fake / "sbatch.argv").exists()


@pytest.fixture
def bed(tmp_path: Path) -> Bed:
    return Bed(tmp_path)


class TestSubmitter:
    def test_dry_run_renders_the_contract_argv_for_s1(self, bed: Bed) -> None:
        result = bed.run("s1", "--dry-run")
        assert result.returncode == 0, result.stderr
        lines = result.stdout.splitlines()
        assert lines[:2] == ["GO_PRESENT=0", "DRY_RUN=1"]
        assert shlex.split(lines[-1]) == contract_argv(bed.root, "s1", "0-1%2", 1)
        assert bed.journal() == []
        assert not bed.sbatch_called()

    def test_happy_s1_journals_intent_then_submitted(self, bed: Bed) -> None:
        bed.sbatch(stdout="123456\n")
        result = bed.run("s1")
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "SUBMITTED stage=s1 job=123456"
        assert bed.sbatch_argv() == contract_argv(bed.root, "s1", "0-1%2", 1)[1:]
        intent, submitted = bed.record("s1", "intent"), bed.record("s1", "submitted")
        assert intent["argv"] == contract_argv(bed.root, "s1", "0-1%2", 1)
        assert (intent["ntasks"], intent["queued_before"], intent["free_before"]) == (2, 0, 30)
        assert intent["campaign_sha256"] == _sha256(bed.root / "campaign.json")
        assert intent["batch_sha256"] == _sha256(bed.root / "bin/slurm_forecasting_cell.sh")
        assert (submitted["job_id"], submitted["reconciled"]) == ("123456", False)
        assert bed.journal() == [intent, submitted]

    def test_s2a_without_go_is_go_required(self, bed: Bed) -> None:
        result = bed.run("s2a")
        assert result.returncode == 81
        assert "GO_REQUIRED" in result.stderr
        assert bed.journal() == []
        assert not bed.sbatch_called()

    def test_s2a_dry_run_without_go_still_renders_argv(self, bed: Bed) -> None:
        for stage, spec in (("s2a", "2-15%6"), ("s2b", "16-29%6"), ("s3", "30-39%6")):
            result = bed.run(stage, "--dry-run")
            assert result.returncode == 0, result.stderr
            lines = result.stdout.splitlines()
            assert lines[:2] == ["GO_PRESENT=0", "DRY_RUN=1"]
            assert shlex.split(lines[-1]) == contract_argv(bed.root, stage, spec, 1)
        assert bed.journal() == []
        assert not bed.sbatch_called()

    def test_s2a_refuses_when_free_slots_are_below_ntasks(self, bed: Bed) -> None:
        bed.go()
        bed.queue(*[(f"60{index:04d}", "s1seg-other") for index in range(20)])
        result = bed.run("s2a")
        assert result.returncode == 78
        assert "SLOTS_INSUFFICIENT free=10 need=14" in result.stderr
        assert bed.journal() == []
        assert not bed.sbatch_called()

    def test_s1_refuses_when_the_job_name_is_already_queued(self, bed: Bed) -> None:
        bed.sbatch(stdout="777001\n", queued="777001")
        assert bed.run("s1").returncode == 0
        journal = (bed.root / "submissions.jsonl").read_bytes()
        result = bed.run("s1")
        assert result.returncode == 77
        assert "ALREADY_QUEUED" in result.stderr
        assert (bed.root / "submissions.jsonl").read_bytes() == journal
        assert (bed.fake / "sbatch.calls").read_text() == "called\n"
        bed.queue()
        bed.accounting(("777001", f"{CAMPAIGN}-s1"))
        assert bed.run("s1").returncode == 77

    def test_qos_submit_limit_is_recorded_as_refused(self, bed: Bed) -> None:
        bed.sbatch(rc=1, stderr="sbatch: error: QOSMaxSubmitJobPerUserLimit\n")
        result = bed.run("s1")
        assert result.returncode == 79
        assert "QOSMaxSubmitJobPerUserLimit" in result.stderr
        refused = bed.record("s1", "refused")
        assert (refused["label"], refused["rc"]) == ("QOS_SUBMIT_LIMIT", 1)
        assert "QOSMaxSubmitJobPerUserLimit" in str(refused["stderr"])
        assert [row["kind"] for row in bed.journal()] == ["intent", "refused"]

    def test_empty_sbatch_response_reconciles_from_squeue(self, bed: Bed) -> None:
        bed.sbatch(stdout="", queued="999111")
        result = bed.run("s1")
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "SUBMITTED stage=s1 job=999111 reconciled=1"
        submitted = bed.record("s1", "submitted")
        assert (submitted["job_id"], submitted["reconciled"]) == ("999111", True)
        assert [row["kind"] for row in bed.journal()] == ["intent", "submitted"]

    def test_empty_sbatch_response_without_a_match_is_unknown(self, bed: Bed) -> None:
        bed.sbatch(stdout="")
        result = bed.run("s1")
        assert result.returncode == 80
        assert "UNKNOWN_SBATCH_RESPONSE" in result.stderr
        assert bed.record("s1", "unknown")["stdout"] == ""
        assert [row["kind"] for row in bed.journal()] == ["intent", "unknown"]
        assert not (bed.root / f"submissions/{CAMPAIGN}-s1.submitted.json").exists()

    def test_sacct_start_bounds_are_cluster_local_naive_timestamps(self, bed: Bed) -> None:
        # The reconcile path exercises both sacct call sites: the duplicate guard
        # and the reconcile query. Slurm sacct rejects a trailing Z and reads -S
        # in the cluster's local timezone, so every bound must be a naive local
        # timestamp. TZ=UTC makes the local conversion deterministic.
        bed.sbatch(stdout="")
        result = bed.run("s1", env={"TZ": "UTC"})
        assert result.returncode == 80
        calls = (bed.fake / "sacct.calls").read_text(encoding="utf-8").splitlines()
        assert len(calls) == 2
        bounds = []
        for call in calls:
            tokens = shlex.split(call)
            for position, token in enumerate(tokens):
                if token == "-S" and position + 1 < len(tokens):
                    bounds.append(tokens[position + 1])
                elif token.startswith("-S") and len(token) > 2:
                    bounds.append(token[2:].lstrip("="))
        assert len(bounds) == 2
        for bound in bounds:
            assert not bound.endswith("Z")
            parsed = datetime.fromisoformat(bound)
            assert parsed.tzinfo is None
        assert bounds[0] == STAGING_UTC.removesuffix("Z")

    def test_retry_submits_the_authorized_indices_as_attempt_two(self, bed: Bed) -> None:
        bed.go()
        for stage, indices, spec in (("s2a", [7, 13], "7,13%6"), ("s1", [0], "0%6")):
            for index in indices:
                bed.attempt_receipt(index, "failed_execution")
            bed.authorization(stage, indices, {str(i): "batch:failed_execution" for i in indices})
            bed.sbatch(stdout="222222\n")
            result = bed.run(stage, "--retry", ",".join(map(str, indices)))
            assert result.returncode == 0, result.stderr
            assert result.stdout.strip() == f"SUBMITTED stage=r{stage} job=222222"
            assert bed.sbatch_argv() == contract_argv(bed.root, f"r{stage}", spec, 2)[1:]

    def test_retry_accepts_an_oracle_rejected_artifact_ready_index(self, bed: Bed) -> None:
        bed.go()
        bed.attempt_receipt(9, "artifact_ready")
        bed.authorization("s2a", [9], {"9": "oracle_rejected"})
        bed.sbatch(stdout="333333\n")
        result = bed.run("s2a", "--retry", "9")
        assert result.returncode == 0, result.stderr
        assert "--array=9%6" in bed.sbatch_argv()

    def test_retry_without_an_authorization_file_refuses(self, bed: Bed) -> None:
        bed.go()
        for index in (7, 13):
            bed.attempt_receipt(index, "failed_execution")
        result = bed.run("s2a", "--retry", "7,13")
        assert result.returncode == 82
        assert "RETRY_AUTHORIZATION_REQUIRED" in result.stderr
        assert bed.journal() == []
        assert not bed.sbatch_called()

    def test_retry_list_narrower_than_the_authorization_refuses(self, bed: Bed) -> None:
        bed.go()
        for index in (7, 13):
            bed.attempt_receipt(index, "failed_execution")
        bed.authorization("s2a", [7, 13], {"7": "batch:failed_execution", "13": "batch:failed_execution"})
        result = bed.run("s2a", "--retry", "7")
        assert result.returncode == 83
        assert "RETRY_INELIGIBLE 13" in result.stderr
        assert not bed.sbatch_called()

    def test_retry_of_a_gate_failed_index_is_an_infra_defect(self, bed: Bed) -> None:
        bed.go()
        bed.attempt_receipt(7, "gate_failed:SIF_GATE")
        bed.attempt_receipt(13, "failed_execution")
        bed.authorization("s2a", [7, 13], {"7": "batch:failed_execution", "13": "batch:failed_execution"})
        result = bed.run("s2a", "--retry", "7,13")
        assert result.returncode == 76
        assert "INFRA_DEFECT 7 gate_failed:SIF_GATE" in result.stderr
        assert bed.journal() == []
        assert not bed.sbatch_called()

    def test_ambient_sbatch_environment_refuses(self, bed: Bed) -> None:
        result = bed.run("s1", env={"SBATCH_PARTITION": "x"})
        assert result.returncode == 74
        assert "AMBIENT_SBATCH_ENV=SBATCH_PARTITION" in result.stderr
        assert bed.journal() == []
        assert not bed.sbatch_called()
