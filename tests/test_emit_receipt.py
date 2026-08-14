from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ci" / "emit_receipt.py"
REQUIRED_KEYS = {
    "receipt_schema_version",
    "campaign_id",
    "job_id",
    "attempt",
    "source_commit",
    "repository_tree_hash",
    "worktree_status_clean",
    "container_digest",
    "sif_sha256",
    "python_version",
    "pip_freeze_sha256",
    "torch_version",
    "torch_cuda_version",
    "cuda_runtime",
    "gpu_model",
    "driver_version",
    "hostname",
    "venue",
    "slurm_job_id",
    "slurm_partition",
    "slurm_array_task_id",
    "dataset_fingerprints",
    "config_hashes",
    "env_vars",
    "seed",
    "strict_determinism",
    "started_utc",
    "finished_utc",
    "exit_code",
}


def local_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for name in (
        "SLURM_JOB_ID",
        "SLURM_PARTITION",
        "SLURM_ARRAY_TASK_ID",
        "OFFSHORE_DL_RESULTS_DIR",
        "MLFLOW_TRACKING_URI",
        "HF_HOME",
        "OMP_NUM_THREADS",
    ):
        environment.pop(name, None)
    environment["PYTHONPATH"] = "src"
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return environment


def run_emit(*arguments: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


def canonical_text(payload: object) -> str:
    return (
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def load_emit_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("test_emit_receipt_module", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def valid_local_payload() -> dict[str, object]:
    return {
        "receipt_schema_version": 1,
        "campaign_id": "rrv1-canary-3w-20260814T120000Z",
        "job_id": "rrv1-canary-3w-20260814T120000Z/job/1",
        "attempt": 1,
        "source_commit": "a" * 40,
        "repository_tree_hash": "b" * 40,
        "worktree_status_clean": True,
        "container_digest": None,
        "sif_sha256": None,
        "python_version": "3.11.14",
        "pip_freeze_sha256": None,
        "torch_version": None,
        "torch_cuda_version": None,
        "cuda_runtime": None,
        "gpu_model": None,
        "driver_version": None,
        "hostname": "test-host",
        "venue": "local",
        "slurm_job_id": None,
        "slurm_partition": None,
        "slurm_array_task_id": None,
        "dataset_fingerprints": {},
        "config_hashes": {},
        "env_vars": {
            "PYTHONPATH": "src",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "OFFSHORE_DL_RESULTS_DIR": None,
            "MLFLOW_TRACKING_URI": None,
            "HF_HOME": None,
            "OMP_NUM_THREADS": None,
        },
        "seed": 42,
        "strict_determinism": True,
        "started_utc": "2026-08-14T12:00:00Z",
        "finished_utc": None,
        "exit_code": None,
    }


def test_start_finish_round_trip_preserves_required_nulls(tmp_path: Path) -> None:
    receipt_path = tmp_path / "receipt.json"
    start = run_emit(
        "--start",
        "--receipt",
        str(receipt_path),
        "--campaign-id",
        "rrv1-canary-3w-20260814T120000Z",
        "--job-id",
        "rrv1-canary-3w-20260814T120000Z/3w/random_forest/final_fit/na/na/na/42/1",
        env=local_environment(),
    )

    assert start.returncode == 0, start.stdout + start.stderr
    started = json.loads(receipt_path.read_text())
    assert set(started) == REQUIRED_KEYS
    assert started["receipt_schema_version"] == 1
    assert started["attempt"] == 1
    assert started["venue"] == "local"
    assert started["finished_utc"] is None
    assert started["exit_code"] is None
    assert started["container_digest"] is None
    assert started["sif_sha256"] is None
    assert started["slurm_job_id"] is None
    assert started["slurm_partition"] is None
    assert started["slurm_array_task_id"] is None
    assert started["env_vars"]["OFFSHORE_DL_RESULTS_DIR"] is None
    assert started["env_vars"]["MLFLOW_TRACKING_URI"] is None
    assert started["env_vars"]["HF_HOME"] is None
    assert started["env_vars"]["OMP_NUM_THREADS"] is None
    assert receipt_path.read_text() == canonical_text(started)

    finish = run_emit(
        "--finish",
        "--receipt",
        str(receipt_path),
        "--exit-code",
        "7",
        env=local_environment(),
    )

    assert finish.returncode == 0, finish.stdout + finish.stderr
    finished = json.loads(receipt_path.read_text())
    assert set(finished) == REQUIRED_KEYS
    assert finished["started_utc"] == started["started_utc"]
    assert finished["finished_utc"] is not None
    assert finished["exit_code"] == 7
    assert finished["container_digest"] is None
    assert finished["slurm_job_id"] is None
    assert receipt_path.read_text() == canonical_text(finished)

    validation = run_emit("--validate", str(receipt_path), env=local_environment())
    assert validation.returncode == 0, validation.stdout + validation.stderr
    assert f"valid receipt: {receipt_path}" in validation.stdout


def test_validate_rejects_a_missing_required_key(tmp_path: Path) -> None:
    receipt_path = tmp_path / "missing-key.json"
    payload = valid_local_payload()
    del payload["gpu_model"]
    receipt_path.write_text(canonical_text(payload))

    result = run_emit("--validate", str(receipt_path), env=local_environment())

    assert result.returncode != 0
    assert "receipt missing fields: gpu_model" in result.stderr


def test_validate_rejects_wrong_schema_version(tmp_path: Path) -> None:
    receipt_path = tmp_path / "wrong-version.json"
    payload = valid_local_payload()
    payload["receipt_schema_version"] = 2
    receipt_path.write_text(canonical_text(payload))

    result = run_emit("--validate", str(receipt_path), env=local_environment())

    assert result.returncode != 0
    assert "receipt_schema_version must be 1" in result.stderr


def test_validate_rejects_fabricated_slurm_identity_for_local_venue(
    tmp_path: Path,
) -> None:
    receipt_path = tmp_path / "fabricated-slurm.json"
    payload = valid_local_payload()
    payload["slurm_job_id"] = "12345"
    receipt_path.write_text(canonical_text(payload))

    result = run_emit("--validate", str(receipt_path), env=local_environment())

    assert result.returncode != 0
    assert "local venue requires all SLURM fields to be null" in result.stderr


def test_strict_json_rejects_nonfinite_input_without_creating_receipt(
    tmp_path: Path,
) -> None:
    receipt_path = tmp_path / "nan.json"

    result = run_emit(
        "--start",
        "--receipt",
        str(receipt_path),
        "--campaign-id",
        "rrv1-canary-3w-20260814T120000Z",
        "--job-id",
        "rrv1-canary-3w-20260814T120000Z/job/1",
        "--config-hashes",
        '{"merged_config":NaN}',
        env=local_environment(),
    )

    assert result.returncode != 0
    assert "non-finite JSON constant: NaN" in result.stderr
    assert not receipt_path.exists()


def test_finish_write_failure_preserves_the_start_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_emit_module()
    receipt_path = tmp_path / "atomic.json"
    payload = valid_local_payload()
    receipt_path.write_text(canonical_text(payload))
    original = receipt_path.read_bytes()

    def fail_partial_write(path: Path, text: str, *, encoding: str = "utf-8") -> None:
        _ = encoding
        (path.parent / f".{path.name}.partial.tmp").write_text(text[:17])
        raise OSError("simulated partial temporary write")

    monkeypatch.setattr(module, "atomic_write_text", fail_partial_write)

    with pytest.raises(OSError, match="simulated partial temporary write"):
        module.finish_receipt(receipt_path, exit_code=9)

    assert receipt_path.read_bytes() == original
    assert json.loads(receipt_path.read_text()) == payload


def test_nvidia_smi_unavailable_records_nulls_and_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = load_emit_module()
    monkeypatch.setenv("PATH", str(tmp_path))

    gpu_model, driver_version = module._probe_nvidia_smi()

    assert gpu_model is None
    assert driver_version is None
    warning = json.loads(capsys.readouterr().err)
    assert warning == {
        "event": "receipt-optional-probe-unavailable",
        "probe": "nvidia-smi",
        "reason": "command not found on PATH",
    }
