"""Exercise the shell launcher without containers, models, or network access."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

import pytest


def test_mlflow_launcher_uses_supported_tracking_defaults(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command in ("bash", "dirname", "date", "tail"):
        executable = shutil.which(command)
        assert executable is not None
        (bin_dir / command).symlink_to(executable)
    for command, body in {
        "docker": 'printf "%s\\n" "$*" >> "$LAUNCHER_CALLS"\n',
        "curl": "exit 0\n",
        "sleep": "exit 0\n",
    }.items():
        executable = bin_dir / command
        executable.write_text("#!/bin/sh\n" + body)
        executable.chmod(0o755)

    calls_path = tmp_path / "calls.txt"
    env = os.environ.copy()
    env.pop("BASH_ENV", None)
    env.pop("ENV", None)
    env.update(PATH=str(bin_dir), LAUNCHER_CALLS=str(calls_path))
    result = subprocess.run(
        [str(root / "scripts/run_mlflow_tracked.sh")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    compose = ["compose", "-f", "docker/docker-compose.yml"]
    assert [shlex.split(line) for line in calls_path.read_text().splitlines()] == [
        [*compose, "up", "mlflow", "-d"],
        [
            *compose, "run", "--rm", "train", "python",
            "scripts/run_production_3w_features.py", "--device", "cuda",
        ],
        [
            *compose, "run", "--rm", "train", "python",
            "scripts/run_production_ganymede.py", "--device", "cuda",
        ],
    ]


class _RecordedLaunch(TypedDict):
    executable: str
    argv: list[str]
    environment: dict[str, str]


@pytest.fixture
def rf_launcher_env(tmp_path: Path) -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for command in ("bash", "date", "hostname", "mkdir"):
        executable = shutil.which(command)
        assert executable is not None
        (bin_dir / command).symlink_to(executable)
    recorder = bin_dir / "singularity"
    _ = recorder.write_text(
        "#!" + sys.executable + "\n"
        + """import json, os, sys
from pathlib import Path
record = {'executable': sys.executable, 'argv': sys.argv[1:],
          'environment': {key: os.environ[key] for key in
          ['CUDA_VISIBLE_DEVICES', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE',
           'PYTHONDONTWRITEBYTECODE']}}
Path(os.environ['LAUNCHER_CALLS']).write_text(json.dumps(record))
sys.exit(int(os.environ['FAKE_CONTAINER_EXIT']))
"""
    )
    recorder.chmod(0o700)
    project = tmp_path / "source with spaces"
    dataset = tmp_path / "data with spaces"
    project.mkdir()
    dataset.mkdir()
    sif = tmp_path / "fixture image.sif"
    _ = sif.write_bytes(b"synthetic container identity; never executed")
    env = os.environ.copy()
    for name in ("BASH_ENV", "ENV", "N_TRIALS", "SLURM_CPUS_PER_TASK"):
        _ = env.pop(name, None)
    env.update(
        PATH=str(bin_dir), PROJECT=str(project), DATASET=str(dataset), SIF=str(sif),
        CAMPAIGN_ID="synthetic-rf-campaign", RUN_DIR=str(tmp_path / "run with spaces"),
        LAUNCHER_CALLS=str(tmp_path / "calls.json"), FAKE_CONTAINER_EXIT="0",
        CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def _run_rf_launcher(env: dict[str, str], tmp_path: Path) -> subprocess.CompletedProcess[str]:
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [str(tmp_path / "bin/bash"), str(root / "scripts/slurm_3w_random_forest_cpu.sh")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20, check=False,
    )
    print(json.dumps({"parent_executable": sys.executable, "returncode": result.returncode,
                      "stdout": result.stdout, "stderr": result.stderr}))
    return result


@pytest.mark.parametrize("cpus", [None, "12"], ids=["default-allocation", "explicit-allocation"])
def test_rf_launcher_preserves_claim_argv_and_single_run_bind(
    rf_launcher_env: dict[str, str], tmp_path: Path, cpus: str | None,
) -> None:
    env = rf_launcher_env
    if cpus is not None:
        env["SLURM_CPUS_PER_TASK"] = cpus
    env["DEVICE"] = "cuda"
    result = _run_rf_launcher(env, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    recorded: _RecordedLaunch = json.loads(Path(env["LAUNCHER_CALLS"]).read_text())
    print(json.dumps(recorded))
    project = "/workspace/offshore-dl"
    run = "/run/offshore-dl-campaign"
    assert recorded == {
        "executable": sys.executable,
        "environment": {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
                        "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        "argv": [
            "exec", "--no-home", "--cleanenv", "--bind", env["PROJECT"] + ":" + project + ":ro",
            "--bind", env["DATASET"] + ":" + project + "/data/processed/3w:ro",
            "--bind", env["RUN_DIR"] + ":" + run, "--pwd", project, env["SIF"], "env",
            "GIT_DIR=" + project + "/.git", "GIT_WORK_TREE=" + project,
            "GIT_OPTIONAL_LOCKS=0", "PYTHONPATH=" + project + "/src",
            "PYTHONDONTWRITEBYTECODE=1", "PYTHONHASHSEED=42",
            "MLFLOW_TRACKING_URI=file:" + run + "/mlruns", "HPO_STORAGE_DIR=" + run + "/optuna",
            "XDG_CACHE_HOME=" + run + "/cache", "TMPDIR=" + run + "/tmp", "HOME=" + run + "/home",
            "OMP_NUM_THREADS=" + (cpus or "64"), "python", "-B", "scripts/run_optuna_hpo.py",
            "--dataset", "3w", "--models", "random_forest", "--stage1-claim", "--n-trials", "30",
            "--trial-folds", "5", "--final-eval", "--device", "cpu",
            "--campaign-id", env["CAMPAIGN_ID"], "--output-dir", run + "/results/hpo",
            "--storage-dir", run + "/optuna", "--no-summary",
        ],
    }
    assert list(Path(env["RUN_DIR"]).iterdir()) == []


@pytest.mark.parametrize("name", ["PROJECT", "DATASET", "SIF", "CAMPAIGN_ID", "RUN_DIR"])
@pytest.mark.parametrize("empty", [False, True], ids=["unset", "empty"])
def test_rf_launcher_refuses_required_input_before_recorder(
    rf_launcher_env: dict[str, str], tmp_path: Path, name: str, empty: bool,
) -> None:
    env = rf_launcher_env
    run_dir = Path(env["RUN_DIR"])
    if empty:
        env[name] = ""
    else:
        del env[name]
    result = _run_rf_launcher(env, tmp_path)
    assert result.returncode != 0
    assert name in result.stderr
    assert not Path(env["LAUNCHER_CALLS"]).exists()
    assert not run_dir.exists()


def test_rf_launcher_forwards_trial_override_for_producer_validation(
    rf_launcher_env: dict[str, str], tmp_path: Path,
) -> None:
    env = rf_launcher_env
    env["N_TRIALS"] = "17"
    result = _run_rf_launcher(env, tmp_path)
    assert result.returncode == 0
    recorded: _RecordedLaunch = json.loads(Path(env["LAUNCHER_CALLS"]).read_text())
    print(json.dumps(recorded))
    args = recorded["argv"]
    assert args[args.index("--n-trials") + 1] == "17"
    assert "--stage1-claim" in args
    assert list(Path(env["RUN_DIR"]).iterdir()) == []


def test_rf_launcher_propagates_container_status_without_executing_payload(
    rf_launcher_env: dict[str, str], tmp_path: Path,
) -> None:
    env = rf_launcher_env
    env["FAKE_CONTAINER_EXIT"] = "37"
    result = _run_rf_launcher(env, tmp_path)
    assert result.returncode == 37
    recorded: _RecordedLaunch = json.loads(Path(env["LAUNCHER_CALLS"]).read_text())
    print(json.dumps(recorded))
    assert recorded["executable"] == sys.executable
    assert list(Path(env["RUN_DIR"]).iterdir()) == []
