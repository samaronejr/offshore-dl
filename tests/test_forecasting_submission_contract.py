"""Exercise the submission shell, replacing only external command boundaries."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import NotRequired, TypedDict

import pytest

from offshore_dl.evaluation.scalar_metric import is_json_object, parse_json_value


class Submission(TypedDict):
    local: Path
    remote: Path
    source: Path
    commands: Path
    environment: dict[str, str]


class CommandRecord(TypedDict):
    command: str
    args: list[str]
    environment: NotRequired[dict[str, str | None]]


def parse_command_record(document: str) -> CommandRecord:
    value = parse_json_value(document)
    assert is_json_object(value)
    command, arguments = value["command"], value["args"]
    assert isinstance(command, str)
    assert isinstance(arguments, list)
    args: list[str] = []
    for argument in arguments:
        assert isinstance(argument, str)
        args.append(argument)
    record: CommandRecord = {"command": command, "args": args}
    if "environment" in value:
        environment = value["environment"]
        assert is_json_object(environment)
        entries: dict[str, str | None] = {}
        for key, entry in environment.items():
            assert entry is None or isinstance(entry, str)
            entries[key] = entry
        record["environment"] = entries
    return record


WRAPPER = Path(__file__).resolve().parents[1] / "scripts/submit_forecasting_mase_reruns.sh"
APPROVED_BYTES = (
    b'{\r\n  "schema_version": 1,\r\n  "artifact_paths": [\r\n'
    b'    "owner-plan/not-discovered.json"\r\n  ]\r\n}\t\n'
)

# SSH executes the real command string in a synthetic remote HOME. No network,
# Slurm, deployment archive, or scientific manifest builder is executed.
ADAPTER = r'''
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

name, args = Path(sys.argv[0]).name, sys.argv[1:]
record = {"command": name, "args": args}
if name == "sbatch":
    record["environment"] = {
        key: os.environ.get(key) for key in ("PROJECT", "EXPECTED_ARTIFACTS", "REPORT_BUNDLE")
    }
with open(os.environ["COMMAND_LOG"], "a") as stream:
    stream.write(json.dumps(record) + "\n")
if name == "git":
    if args == ["rev-parse", "--is-inside-work-tree"]:
        print("true")
    elif args == ["rev-parse", "HEAD"]:
        print("fixture-commit")
    elif args != ["archive", "--format=tar", "HEAD"]:
        raise SystemExit("unexpected git command")
elif name == "python":
    assert args[0] == "scripts/build_forecasting_mase_manifest.py"
    target = Path(args[args.index("--output") + 1])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"dataset\tmodel\nfixture\tlstm\nfixture\ttcn\n")
elif name == "ssh":
    assert args[0] == "fixture-remote" and len(args) == 2
    environment = dict(os.environ, HOME=os.environ["REMOTE_HOME"])
    environment.pop("EXPECTED_ARTIFACTS", None)
    environment.pop("REPORT_BUNDLE", None)
    raise SystemExit(subprocess.run(
        ["/bin/bash", "-c", args[1]], env=environment,
        cwd=environment["HOME"], check=False,
    ).returncode)
elif name == "tar":
    assert args == ["xf", "-"]
    sys.stdin.buffer.read()
elif name == "rsync":
    assert args[0] == "-avz" and len(args) == 3
    host, remote = args[2].split(":", 1)
    assert host == "fixture-remote"
    remote = remote.replace("~/", os.environ["REMOTE_HOME"] + "/", 1)
    destination = Path(remote)
    if remote.endswith("/"):
        destination /= Path(args[1]).name
    shutil.copyfile(args[1], destination)
elif name == "sbatch":
    print("101" if "rerun_array.sh" in args[-2] else "102")
else:
    raise SystemExit("unexpected adapter command")
'''


@pytest.fixture
def submission(tmp_path: Path) -> Submission:
    local = tmp_path / "local"
    local.mkdir()
    remote_home = tmp_path / "remote"
    remote = remote_home / "offshore-dl"
    (remote / "logs").mkdir(parents=True)
    (remote / "reports").mkdir()
    source = local / "owner's approved, $(false) manifest.json"
    _ = source.write_bytes(APPROVED_BYTES)
    commands = tmp_path / "commands.jsonl"
    commands.touch()
    binary = tmp_path / "bin"
    binary.mkdir()
    for name in ("git", "python", "ssh", "rsync", "sbatch", "tar"):
        adapter = binary / name
        _ = adapter.write_text(f"#!{sys.executable}\n" + ADAPTER, encoding="utf-8")
        adapter.chmod(0o755)
    environment = {
        "PATH": f"{binary}:/usr/bin:/bin", "HOME": str(local),
        "REMOTE_HOME": str(remote_home), "COMMAND_LOG": str(commands),
        "REMOTE": "fixture-remote", "CAMPAIGN_ID": "owner-campaign",
        "PROJECT": str(local / "unrelated-checkout"),
        "EXPECTED_ARTIFACTS": str(source),
        "REPORT_BUNDLE": "reports/owner's bundle, $(false); v1.tar",
        "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    }
    return {"local": local, "remote": remote, "source": source,
            "commands": commands, "environment": environment}


def run_submission(
    submission: Submission, **overrides: str | None,
) -> tuple[subprocess.CompletedProcess[str], list[CommandRecord]]:
    merged = submission["environment"] | overrides
    environment = {key: value for key, value in merged.items() if value is not None}
    result = subprocess.run(
        [str(WRAPPER)], cwd=submission["local"], env=environment,
        capture_output=True, text=True, check=False, timeout=10,
    )
    records = [
        parse_command_record(line)
        for line in submission["commands"].read_text().splitlines()
    ]
    return result, records


@pytest.mark.parametrize("dry_run", ["0", "1"])
@pytest.mark.parametrize("invalid", ["missing", "empty", "absent", "directory", "unreadable"])
def test_invalid_expected_manifest_fails_before_external_work(
    submission: Submission, dry_run: str, invalid: str,
) -> None:
    source = submission["source"]
    value = str(source)
    if invalid == "missing":
        value = None
    elif invalid == "empty":
        value = ""
    elif invalid == "absent":
        value += ".absent"
    elif invalid == "directory":
        value = str(submission["local"])
    else:
        source.chmod(0)
    try:
        result, records = run_submission(submission, DRY_RUN=dry_run, EXPECTED_ARTIFACTS=value)
    finally:
        source.chmod(0o600)
    assert result.returncode != 0
    assert not records, records


@pytest.mark.parametrize("dry_run", ["0", "1"])
@pytest.mark.parametrize("value", [None, ""])
def test_report_destination_is_explicit_before_external_work(
    submission: Submission, dry_run: str, value: str | None,
) -> None:
    result, records = run_submission(submission, DRY_RUN=dry_run, REPORT_BUNDLE=value)
    assert result.returncode != 0
    assert not records, records


def assert_postprocess_handoff(
    record: CommandRecord, report_bundle: str, dependency: str, project: Path,
) -> None:
    assert record["command"] == "sbatch"
    assert record["args"] == [
        "--parsable", f"--dependency=afterok:{dependency}",
        "--export=ALL,RESULTS_ROOT=results/post_fix,CAMPAIGN_ID=owner-campaign",
        "scripts/slurm_forecasting_mase_postprocess.sh",
    ]
    assert record.get("environment") == {
        "PROJECT": str(project),
        "EXPECTED_ARTIFACTS": "logs/owner-campaign_expected_artifacts.json",
        "REPORT_BUNDLE": report_bundle,
    }


@pytest.mark.parametrize("absolute", [False, True])
def test_real_submission_transfers_exact_bytes_and_exports_quoted_paths(
    submission: Submission, absolute: bool,
) -> None:
    bundle = submission["environment"]["REPORT_BUNDLE"]
    if absolute:
        bundle = str(submission["remote"] / bundle)
    result, records = run_submission(submission, REPORT_BUNDLE=bundle)
    assert result.returncode == 0, result.stderr
    expected = submission["remote"] / "logs/owner-campaign_expected_artifacts.json"
    assert expected.read_bytes() == APPROVED_BYTES
    assert submission["source"].read_bytes() == APPROVED_BYTES
    jobs = [record for record in records if record["command"] == "sbatch"]
    assert len(jobs) == 2
    assert jobs[0]["args"] == [
        "--parsable", "--job-name=forecast-mase-rerun", "--array=0-1%6",
        "--export=ALL,RESULTS_ROOT=results/post_fix",
        "scripts/slurm_forecasting_mase_rerun_array.sh", "logs/owner-campaign_manifest.tsv",
    ]
    assert_postprocess_handoff(jobs[1], bundle, "101", submission["remote"])
    assert not (submission["remote"] / bundle).exists()


def test_dry_run_renders_executable_postprocess_handoff_without_remote_work(
    submission: Submission,
) -> None:
    result, records = run_submission(submission, DRY_RUN="1")
    assert result.returncode == 0, result.stderr
    assert not any(record["command"] in ("ssh", "rsync", "sbatch") for record in records)
    command = next(line.removeprefix("post command: ") for line in result.stdout.splitlines()
                   if line.startswith("post command: "))
    rendered = subprocess.run(
        ["/bin/bash", "-c", command], cwd=submission["local"],
        env=submission["environment"] | {"HOME": str(submission["remote"].parent)},
        capture_output=True, text=True,
        check=False, timeout=10,
    )
    assert rendered.returncode == 0, rendered.stderr
    record = parse_command_record(submission["commands"].read_text().splitlines()[-1])
    assert_postprocess_handoff(
        record, submission["environment"]["REPORT_BUNDLE"], "<ARRAY_JOB>", submission["remote"],
    )
    assert not (submission["remote"] / "logs/owner-campaign_expected_artifacts.json").exists()


@pytest.mark.parametrize("evidence", ["manifest", "bundle", "bundle-symlink", "manifest-symlink"])
def test_existing_remote_evidence_is_not_replaced_or_deployed_over(
    submission: Submission, evidence: str,
) -> None:
    path = submission["remote"] / (
        "logs/owner-campaign_expected_artifacts.json" if evidence.startswith("manifest")
        else submission["environment"]["REPORT_BUNDLE"]
    )
    if evidence.endswith("-symlink"):
        path.symlink_to("absent-target")
    else:
        _ = path.write_bytes(b"preserved evidence")
    result, records = run_submission(submission)
    assert result.returncode != 0
    assert not any(record["command"] in ("rsync", "sbatch", "tar") for record in records)
    assert not any(record["command"] == "git" and record["args"][0] == "archive"
                   for record in records)
    if evidence.endswith("-symlink"):
        assert path.is_symlink() and os.readlink(path) == "absent-target"
    else:
        assert path.read_bytes() == b"preserved evidence"


def test_missing_remote_bundle_parent_fails_before_deployment(
    submission: Submission,
) -> None:
    bundle = "reports/missing-parent/report.tar"
    parent = (submission["remote"] / bundle).parent
    assert not parent.exists()
    result, records = run_submission(submission, REPORT_BUNDLE=bundle)
    assert result.returncode != 0
    assert any(record["command"] == "ssh" for record in records)
    assert not any(record["command"] in ("rsync", "sbatch", "tar") for record in records)
    assert not any(record["command"] == "git" and record["args"][0] == "archive"
                   for record in records)
    assert not parent.exists()
    assert not (submission["remote"] / "logs/owner-campaign_expected_artifacts.json").exists()


@pytest.mark.parametrize("dry_run", ["0", "1"])
def test_non_default_remote_checkout_binds_both_jobs_to_resolved_project(
    submission: Submission, dry_run: str,
) -> None:
    remote_home = submission["remote"].parent
    checkout = remote_home / "owner's checkout, $(false)"
    _ = submission["remote"].rename(checkout)
    (remote_home / "campaign-checkout").symlink_to(checkout, target_is_directory=True)
    result, records = run_submission(
        submission, REMOTE_DIR="~/campaign-checkout", DRY_RUN=dry_run,
    )
    assert result.returncode == 0, result.stderr
    if dry_run == "1":
        assert not any(record["command"] in ("ssh", "rsync", "sbatch") for record in records)
        for prefix in ("array command: ", "post command: "):
            command = next(line.removeprefix(prefix) for line in result.stdout.splitlines()
                           if line.startswith(prefix))
            rendered = subprocess.run(
                ["/bin/bash", "-c", command], cwd=remote_home,
                env=submission["environment"] | {"HOME": str(remote_home)},
                capture_output=True, text=True, check=False, timeout=10,
            )
            assert rendered.returncode == 0, rendered.stderr
        records = [parse_command_record(line)
                   for line in submission["commands"].read_text().splitlines()]
    jobs = [record for record in records if record["command"] == "sbatch"]
    assert len(jobs) == 2
    for job in jobs:
        environment = job.get("environment")
        assert environment is not None
        assert environment["PROJECT"] == str(checkout)
    post_environment = jobs[1].get("environment")
    assert post_environment is not None
    project = post_environment["PROJECT"]
    expected = post_environment["EXPECTED_ARTIFACTS"]
    bundle = post_environment["REPORT_BUNDLE"]
    assert isinstance(project, str) and isinstance(expected, str) and isinstance(bundle, str)
    assert Path(project) / expected == checkout / "logs/owner-campaign_expected_artifacts.json"
    assert Path(project) / bundle == checkout / submission["environment"]["REPORT_BUNDLE"]
    if dry_run == "0":
        assert (Path(project) / expected).read_bytes() == APPROVED_BYTES
    else:
        assert not (Path(project) / expected).exists()
