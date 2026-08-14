from __future__ import annotations

import importlib.util
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

import offshore_dl.campaigns.manifest as campaign_manifest_module
from offshore_dl.campaigns.manifest import CampaignManifest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ci" / "emit_receipt.py"
REQUIRED_KEYS = {
    "receipt_schema_version",
    "campaign_id",
    "manifest_hash",
    "cell_id",
    "attempt_id",
    "attempt_number",
    "results_root",
    "artifact_path",
    "artifact_sha256",
    "selected_well",
    "selected_well_token",
    "source_commit",
    "repository_tree_hash",
    "worktree_status_clean",
    "container_digest",
    "sif_sha256",
    "python_version",
    "pip_freeze_sha256",
    "environment_contract_sha256",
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


def valid_local_payload(
    *,
    campaign_id: str = "rrv1-canary_3w-20260814T120000Z",
    manifest_hash: str = f"sha256:{'f' * 64}",
    cell_id: str = "rrv1-canary_3w-20260814T120000Z/3w/random_forest/final_fit/na/na/na/42",
    results_root: str = "/tmp/rrv1/campaigns/test/artifacts",
    artifact_path: str = "/tmp/rrv1/campaigns/test/artifacts/attempts/cell/attempt-1/artifacts/result.json",
    source_commit: str = "a" * 40,
    repository_tree_hash: str = "b" * 40,
) -> dict[str, object]:
    environment_contract = {
        "container_digest": None,
        "sif_sha256": None,
        "pip_freeze_sha256": None,
    }
    return {
        "receipt_schema_version": 2,
        "campaign_id": campaign_id,
        "manifest_hash": manifest_hash,
        "cell_id": cell_id,
        "attempt_id": f"{cell_id}/attempt-1",
        "attempt_number": 1,
        "results_root": results_root,
        "artifact_path": artifact_path,
        "artifact_sha256": None,
        "selected_well": None,
        "selected_well_token": None,
        "source_commit": source_commit,
        "repository_tree_hash": repository_tree_hash,
        "worktree_status_clean": True,
        "container_digest": None,
        "sif_sha256": None,
        "python_version": "3.11.14",
        "pip_freeze_sha256": None,
        "environment_contract_sha256": "sha256:"
        + hashlib.sha256(canonical_text(environment_contract).strip().encode("utf-8")).hexdigest(),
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


def campaign_authority(tmp_path: Path) -> tuple[CampaignManifest, str]:
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    tree_hash = subprocess.run(
        ["git", "rev-parse", "HEAD^{tree}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout
    pip_hash = "sha256:" + hashlib.sha256(freeze).hexdigest()
    campaign_id = "rrv1-canary_3w-20260814T120000Z"
    results_root = tmp_path / "rrv1" / "campaigns" / campaign_id / "artifacts"
    contract = {
        "container_digest": None,
        "sif_sha256": None,
        "pip_freeze_sha256": pip_hash,
    }
    header = {
        "manifest_schema_version": 2,
        "campaign_id": campaign_id,
        "family": "canary_3w",
        "source_commit": source_commit,
        "repository_tree_hash": tree_hash,
        "created_utc": "2026-08-14T12:00:00Z",
        "created_by": "pytest",
        "results_root": str(results_root),
        "dataset_fingerprints": {"3w": "sha256:dataset"},
        "notes": "receipt fixture",
        "controller_id": "controller-a",
        "campaign_revision": 1,
        "supersedes_campaign_id": None,
        "revision_reason": None,
        "environment_contract": contract,
        "environment_contract_sha256": "sha256:"
        + hashlib.sha256(canonical_text(contract).strip().encode("utf-8")).hexdigest(),
    }
    authority = CampaignManifest.create(
        tmp_path / "campaign",
        header,
        [
            {
                "dataset": "3w",
                "dataset_fingerprint": "sha256:dataset",
                "model": "random_forest",
                "task": "final_fit",
                "horizon": None,
                "well_mode": "na",
                "selected_well": None,
                "selected_well_token": None,
                "seed": 42,
                "param_identity": "sha256:params",
                "preprocessing_profile": "rrv1",
                "config_hash": "sha256:config",
                "artifact_relpath": "result.json",
                "validator": "3w_v2",
            }
        ],
    )
    attempt_id = f"{campaign_id}/3w/random_forest/final_fit/na/na/na/42/attempt-1"
    return authority, attempt_id


def test_start_finish_round_trip_preserves_required_nulls(tmp_path: Path) -> None:
    authority, attempt_id = campaign_authority(tmp_path)
    receipt_path = authority.worker(
        attempt_id, results_root=authority.results_root
    ).execution_receipt_path
    start = run_emit(
        "--start",
        "--campaign-dir",
        str(authority.campaign_dir),
        "--attempt-id",
        attempt_id,
        "--results-root",
        str(authority.results_root),
        env=local_environment(),
    )

    assert start.returncode == 0, start.stdout + start.stderr
    started = json.loads(receipt_path.read_text())
    assert set(started) == REQUIRED_KEYS
    assert started["receipt_schema_version"] == 2
    assert started["attempt_number"] == 1
    assert started["attempt_id"] == attempt_id
    assert started["results_root"] == str(authority.results_root)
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
        "--campaign-dir",
        str(authority.campaign_dir),
        "--attempt-id",
        attempt_id,
        "--results-root",
        str(authority.results_root),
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
    payload["receipt_schema_version"] = 1
    receipt_path.write_text(canonical_text(payload))

    result = run_emit("--validate", str(receipt_path), env=local_environment())

    assert result.returncode != 0
    assert "receipt_schema_version must be 2" in result.stderr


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
    authority, attempt_id = campaign_authority(tmp_path)
    receipt_path = authority.worker(
        attempt_id, results_root=authority.results_root
    ).execution_receipt_path

    result = run_emit(
        "--start",
        "--campaign-dir",
        str(authority.campaign_dir),
        "--attempt-id",
        attempt_id,
        "--results-root",
        str(authority.results_root),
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
    authority, attempt_id = campaign_authority(tmp_path)
    attempt = authority.attempt(attempt_id)
    writer = authority.worker(attempt_id, results_root=authority.results_root)
    receipt_path = writer.execution_receipt_path
    receipt_path.parent.mkdir(parents=True)
    payload = valid_local_payload(
        campaign_id=str(authority.state()["campaign_id"]),
        manifest_hash=authority.content_hash,
        cell_id=str(attempt["cell_id"]),
        results_root=str(authority.results_root),
        artifact_path=str(writer.artifact_path),
        source_commit=str(attempt["source_commit"]),
        repository_tree_hash=str(attempt["repository_tree_hash"]),
    )
    receipt_path.write_text(canonical_text(payload))
    original = receipt_path.read_bytes()

    def fail_partial_write(path: Path, text: str, *, encoding: str = "utf-8") -> None:
        _ = encoding
        (path.parent / f".{path.name}.partial.tmp").write_text(text[:17])
        raise OSError("simulated partial temporary write")

    monkeypatch.setattr(campaign_manifest_module, "atomic_write_text", fail_partial_write)

    with pytest.raises(OSError, match="simulated partial temporary write"):
        module.finish_receipt(
            campaign_dir=authority.campaign_dir,
            attempt_id=attempt_id,
            results_root=authority.results_root,
            exit_code=9,
        )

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


def test_receipt_preserves_raw_well_and_canonical_filename_token() -> None:
    module = load_emit_module()
    payload = valid_local_payload()
    payload["selected_well"] = "49/22-Z01Z"
    payload["selected_well_token"] = "49%2F22-Z01Z"

    validated = module.validate_receipt_payload(payload)

    assert validated["selected_well"] == "49/22-Z01Z"
    assert validated["selected_well_token"] == "49%2F22-Z01Z"

    payload["selected_well_token"] = "49%2f22-Z01Z"
    with pytest.raises(module.ReceiptError, match="canonically encode"):
        module.validate_receipt_payload(payload)


def test_start_receipt_is_manifest_bound_and_attempt_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_emit_module()
    campaign_id = "rrv1-canary_3w-20260814T120000Z"
    pip_hash = f"sha256:{'c' * 64}"
    environment_contract = {
        "container_digest": None,
        "sif_sha256": None,
        "pip_freeze_sha256": pip_hash,
    }
    results_root = tmp_path / "rrv1" / "campaigns" / campaign_id / "artifacts"
    header = {
        "manifest_schema_version": 2,
        "campaign_id": campaign_id,
        "family": "canary_3w",
        "source_commit": "a" * 40,
        "repository_tree_hash": "b" * 40,
        "created_utc": "2026-08-14T12:00:00Z",
        "created_by": "pytest",
        "results_root": str(results_root),
        "dataset_fingerprints": {"3w": "sha256:dataset"},
        "notes": "receipt fixture",
        "controller_id": "controller-a",
        "campaign_revision": 1,
        "supersedes_campaign_id": None,
        "revision_reason": None,
        "environment_contract": environment_contract,
        "environment_contract_sha256": "sha256:"
        + hashlib.sha256(
            json.dumps(
                environment_contract,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    }
    authority = CampaignManifest.create(
        tmp_path / "campaign",
        header,
        [
            {
                "dataset": "3w",
                "dataset_fingerprint": "sha256:dataset",
                "model": "random_forest",
                "task": "final_fit",
                "horizon": None,
                "well_mode": "na",
                "selected_well": None,
                "selected_well_token": None,
                "seed": 42,
                "param_identity": "sha256:params",
                "preprocessing_profile": "rrv1",
                "config_hash": "sha256:config",
                "artifact_relpath": "result.json",
                "validator": "3w_v2",
            }
        ],
    )
    attempt_id = (
        f"{campaign_id}/3w/random_forest/final_fit/na/na/na/42/attempt-1"
    )
    monkeypatch.setattr(module, "_git_provenance", lambda: ("a" * 40, "b" * 40, True))
    monkeypatch.setattr(module, "_probe_pip_freeze", lambda: pip_hash)
    monkeypatch.setattr(module, "_probe_torch", lambda: (None, None))
    monkeypatch.setattr(module, "_probe_cuda_runtime", lambda: None)
    monkeypatch.setattr(module, "_probe_nvidia_smi", lambda: (None, None))
    monkeypatch.setattr(module, "_utc_now", lambda: "2026-08-14T12:01:00Z")

    payload = module.start_receipt(
        campaign_dir=authority.campaign_dir,
        attempt_id=attempt_id,
        results_root=results_root,
        container_digest=None,
        sif_sha256=None,
        dataset_fingerprints={"3w": "sha256:dataset"},
        config_hashes={"merged": "sha256:config"},
        seed=42,
        strict_determinism=True,
    )

    receipt_path = results_root / str(
        authority.attempt(attempt_id)["execution_receipt_path"]
    )
    assert json.loads(receipt_path.read_text(encoding="utf-8")) == payload
    assert payload["receipt_schema_version"] == 2
    assert payload["manifest_hash"] == authority.content_hash
    assert payload["cell_id"] == attempt_id.removesuffix("/attempt-1")
    assert payload["attempt_id"] == attempt_id
    assert payload["attempt_number"] == 1
    assert payload["results_root"] == str(results_root)
    assert payload["artifact_path"] == str(
        results_root / str(authority.attempt(attempt_id)["artifact_path"])
    )
