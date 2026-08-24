from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import joblib
import pytest
import torch

import offshore_dl.evaluation.m4_smoke_validation as smoke_validation
from offshore_dl.campaigns import CampaignManifest
from offshore_dl.campaigns.execution_identity import EXECUTION_IDENTITY_FIELDS
from offshore_dl.campaigns.manifest import (
    ValidationReceiptError,
    load_validator_receipt,
)
from offshore_dl.campaigns.receipt_v3 import (
    apply_finish_identity,
    build_v3_identity_sections,
    validate_v3_sections,
)
from offshore_dl.evaluation.m4_smoke_validation import validate_smoke_bundle
from tests.test_campaign_manifest_schema_dispatch import synthetic_v3_header
from tests.test_campaign_manifest_v2_golden import golden_v2_job

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "scripts" / "run_m4_smoke.py"
VALIDATOR_SOURCE = ROOT / "src" / "offshore_dl" / "evaluation" / "m4_smoke_validation.py"
DATASET_FINGERPRINT = "7" * 64
SLICE_FINGERPRINT = f"sha256:{'8' * 64}"


def _canonical_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _load_entrypoint() -> ModuleType:
    spec = importlib.util.spec_from_file_location("m4_smoke_bundle_fixture", ENTRYPOINT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _authority(
    tmp_path: Path, *, model: str = "lstm"
) -> tuple[CampaignManifest, dict[str, Any]]:
    results_root = (tmp_path / "rrv1-artifacts").resolve()
    header = synthetic_v3_header(
        campaign_id="rrv1-smoke_cdf-20260822T120000Z",
        family="smoke_cdf",
        source_commit="a" * 40,
        repository_tree_hash="b" * 40,
        results_root=str(results_root),
        dataset_fingerprints={"cdf": DATASET_FINGERPRINT},
        smoke_policy={
            "functional_smoke_test_only": True,
            "claim_grade": False,
            "timeout_seconds": 10,
            "max_attempts": 1,
        },
        effective=False,
        m4_authorized=False,
        promotion_allowed=False,
    )
    budget = {
        "sample_cap": 4,
        "slice_fingerprint": SLICE_FINGERPRINT,
        **(
            {
                "estimator_cap": 20,
                "estimator_max_depth": 8,
                "estimator_n_jobs": 1,
            }
            if model == "random_forest"
            else {"max_epochs": 2, "max_batches_per_epoch": 2}
        ),
    }
    authority = CampaignManifest.create(
        tmp_path / "campaign",
        header,
        [
            golden_v2_job(
                dataset="cdf",
                dataset_fingerprint=DATASET_FINGERPRINT,
                model=model,
                task="anomaly",
                horizon=None,
                well_mode="na",
                seed=42,
                artifact_relpath=f"{model}.json",
                smoke_budget=budget,
            )
        ],
    )
    attempts = authority.state()["attempts"]
    assert isinstance(attempts, list) and len(attempts) == 1
    attempt = attempts[0]
    assert isinstance(attempt, dict)
    return authority, attempt


def _write_final_execution_receipt(
    authority: CampaignManifest, attempt: dict[str, Any]
) -> None:
    header = authority.manifest()["header"]
    assert isinstance(header, dict)
    execution_contract = header["execution_contract"]
    environment_contract = header["environment_contract"]
    assert isinstance(execution_contract, dict)
    assert isinstance(environment_contract, dict)
    observed_identity = {
        field: execution_contract[field] for field in EXECUTION_IDENTITY_FIELDS
    }
    claims = {
        field: observed_identity[field]
        for field in ("project_id", "zone", "instance_id", "instance_name")
    }
    start_signed = {
        "identity_token_sha256": f"sha256:{'9' * 64}",
        "identity_token_audience": "synthetic-smoke-validation",
        "identity_token_verified_issuer": "https://accounts.google.com",
        "identity_token_verified_claims": claims,
        "identity_token_verification_utc": "2026-08-22T12:00:00Z",
        "identity_token_verification_status": "verified",
    }
    payload = {
        "receipt_schema_version": 3,
        "campaign_id": header["campaign_id"],
        "manifest_hash": authority.content_hash,
        "cell_id": attempt["cell_id"],
        "attempt_id": attempt["attempt_id"],
        "attempt_number": attempt["attempt_number"],
        "results_root": str(authority.results_root),
        "artifact_path": str(
            authority.worker(
                str(attempt["attempt_id"]), results_root=authority.results_root
            ).artifact_path
        ),
        "artifact_sha256": None,
        "selected_well": attempt.get("selected_well"),
        "selected_well_token": attempt.get("selected_well_token"),
        "source_commit": header["source_commit"],
        "repository_tree_hash": header["repository_tree_hash"],
        "worktree_status_clean": True,
        "venue": "gcp",
        "slurm_job_id": None,
        "slurm_partition": None,
        "slurm_array_task_id": None,
        **environment_contract,
        "python_version": "3.11.0",
        "environment_contract_sha256": header["environment_contract_sha256"],
        "finished_utc": None,
        "exit_code": None,
        "torch_version": "2.5.0",
        "torch_cuda_version": None,
        "cuda_runtime": None,
        "gpu_model": None,
        "driver_version": None,
        "hostname": "synthetic-host",
        "dataset_fingerprints": {"cdf": DATASET_FINGERPRINT},
        "config_hashes": {},
        "env_vars": {},
        "seed": 42,
        "strict_determinism": True,
        "started_utc": "2026-08-22T12:00:00Z",
        **build_v3_identity_sections(
            execution_contract=execution_contract,
            observed_identity=observed_identity,
            signed_identity=start_signed,
            expected_environment=environment_contract,
            observed_environment=environment_contract,
        ),
    }
    apply_finish_identity(
        payload,
        observed_identity=observed_identity,
        observed_environment=environment_contract,
        signed_identity={
            **start_signed,
            "identity_token_sha256": f"sha256:{'6' * 64}",
            "identity_token_verification_utc": "2026-08-22T12:05:00Z",
        },
    )
    payload["finished_utc"] = "2026-08-22T12:05:00Z"
    payload["exit_code"] = 0
    validate_v3_sections(payload)
    authority.worker(
        str(attempt["attempt_id"]), results_root=authority.results_root
    ).write_execution_receipt(payload)


def _rewrite_core_manifest(
    authority: CampaignManifest, attempt: dict[str, Any]
) -> Path:
    writer = authority.worker(
        str(attempt["attempt_id"]), results_root=authority.results_root
    )
    checkpoint_name = (
        "model.joblib" if attempt["model"] == "random_forest" else "model.pt"
    )
    return _load_entrypoint().write_core_hash_manifest(
        writer.attempt_root,
        [
            f"artifacts/{attempt['artifact_relpath']}",
            f"artifacts/{checkpoint_name}",
            "logs/execution.jsonl",
            "metadata/environment.json",
            "receipts/execution.json",
        ],
    )


def _write_bundle(authority: CampaignManifest, attempt: dict[str, Any]) -> None:
    writer = authority.worker(
        str(attempt["attempt_id"]), results_root=authority.results_root
    )
    attempt_root = writer.attempt_root
    result_path = writer.artifact_path
    result_path.parent.mkdir(parents=True, exist_ok=True)
    is_rf = attempt["model"] == "random_forest"
    result = {
        "artifact_purpose": "functional_smoke_test_only",
        "claim_eligible": False,
        "claim_grade": False,
        "cell_id": attempt["cell_id"],
        "model": attempt["model"],
        "dataset": attempt["dataset"],
        "slice_fingerprint": SLICE_FINGERPRINT,
        "dataset_fingerprint": DATASET_FINGERPRINT,
        "adapter_rule_id": "cdf-48-reconstruction-nonoverlap-v1",
        "rows_consumed": 2,
        "optimizer_steps": 0 if is_rf else 4,
        "epochs": 0 if is_rf else 2,
        "batches": 0 if is_rf else 4,
        **(
            {
                "rf_kwargs": {
                    "n_estimators": 20,
                    "max_depth": 8,
                    "n_jobs": 1,
                    "random_state": 42,
                },
                "predict_shape": [2],
                "predict_proba_shape": [2, 2],
            }
            if is_rf
            else {"constructor_kwargs": {"task": "anomaly", "input_dim": 12}}
        ),
    }
    result_path.write_bytes(_canonical_bytes(result))
    checkpoint_name = "model.joblib" if is_rf else "model.pt"
    checkpoint = attempt_root / "artifacts" / checkpoint_name
    if is_rf:
        joblib.dump(SimpleNamespace(n_estimators=3), checkpoint)
    else:
        torch.save({"weight": torch.tensor([1.0])}, checkpoint)
    (attempt_root / "logs").mkdir(parents=True, exist_ok=True)
    (attempt_root / "metadata").mkdir(parents=True, exist_ok=True)
    (attempt_root / "logs" / "execution.jsonl").write_bytes(
        _canonical_bytes(
            {
                "event": "entrypoint_outputs_complete",
                "artifact_purpose": "functional_smoke_test_only",
                "cell_id": attempt["cell_id"],
                "result_relpath": f"artifacts/{attempt['artifact_relpath']}",
                "checkpoint_relpath": f"artifacts/{checkpoint_name}",
            }
        )
    )
    (attempt_root / "metadata" / "environment.json").write_bytes(
        _canonical_bytes({"python_version": "3.11.0", "torch_version": "2.5.0"})
    )
    _write_final_execution_receipt(authority, attempt)
    _rewrite_core_manifest(authority, attempt)


def _advance_to_completed(
    authority: CampaignManifest, attempt: dict[str, Any]
) -> None:
    header = authority.manifest()["header"]
    assert isinstance(header, dict)
    contract = header["environment_contract"]
    assert isinstance(contract, dict)
    with authority.acquire_controller(str(header["controller_id"])) as lease:
        for target, ts in (
            ("submitted", "2026-08-22T12:01:00Z"),
            ("running", "2026-08-22T12:02:00Z"),
            ("completed_unvalidated", "2026-08-22T12:06:00Z"),
        ):
            authority.transition(
                str(attempt["attempt_id"]),
                target,
                lease=lease,
                reason={
                    "code": {
                        "submitted": "submitted",
                        "running": "started",
                        "completed_unvalidated": "artifact_written",
                    }[target],
                    "text": f"move to {target}",
                },
                environment_contract=(
                    contract if target in {"submitted", "running"} else None
                ),
                evidence_hash=(
                    "sha256:"
                    + hashlib.sha256(
                        (
                            authority.worker(
                                str(attempt["attempt_id"]),
                                results_root=authority.results_root,
                            ).attempt_root
                            / "core-hash-manifest.json"
                        ).read_bytes()
                    ).hexdigest()
                    if target == "completed_unvalidated"
                    else None
                ),
                ts=ts,
            )


def _completed_bundle(
    tmp_path: Path, *, model: str = "lstm"
) -> tuple[CampaignManifest, dict[str, Any]]:
    authority, attempt = _authority(tmp_path, model=model)
    _write_bundle(authority, attempt)
    _advance_to_completed(authority, attempt)
    return authority, attempt


def _attempt_root(authority: CampaignManifest, attempt: dict[str, Any]) -> Path:
    return authority.worker(
        str(attempt["attempt_id"]), results_root=authority.results_root
    ).attempt_root


def _core_manifest(
    authority: CampaignManifest, attempt: dict[str, Any]
) -> dict[str, Any]:
    return json.loads(
        (_attempt_root(authority, attempt) / "core-hash-manifest.json").read_text(
            encoding="utf-8"
        )
    )


def _write_core_manifest_payload(
    authority: CampaignManifest,
    attempt: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    (_attempt_root(authority, attempt) / "core-hash-manifest.json").write_bytes(
        _canonical_bytes(payload)
    )


def test_happy_neural_bundle_writes_detail_then_exact_validator_receipt(
    tmp_path: Path,
) -> None:
    authority, attempt = _authority(tmp_path)
    _write_bundle(authority, attempt)
    _advance_to_completed(authority, attempt)

    outcome = validate_smoke_bundle(
        authority,
        str(attempt["attempt_id"]),
        python_executable=sys.executable,
    )

    assert outcome.verdict == "complete"
    detail = json.loads(outcome.detail_path.read_text(encoding="utf-8"))
    assert detail["verdict"] == "complete"
    assert detail["checks"]["checkpoint_reopen"]["passed"] is True
    receipt = load_validator_receipt(outcome.validator_receipt_path)
    assert receipt == {
        "attempt_id": attempt["attempt_id"],
        "cell_id": attempt["cell_id"],
        "verdict": "complete",
        "results_root": str(authority.results_root),
    }
    current = authority.attempt(str(attempt["attempt_id"]))
    assert current["execution_state"] == "completed_unvalidated"
    assert current["validation_state"] == "incomplete"


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_execution_receipt_contract_rejects_missing_or_extra_fields(
    tmp_path: Path, mutation: str
) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    receipt_path = _attempt_root(authority, attempt) / "receipts" / "execution.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if mutation == "missing":
        receipt.pop("started_utc")
    else:
        receipt["unexpected_field"] = True
    receipt_path.write_bytes(_canonical_bytes(receipt))
    _rewrite_core_manifest(authority, attempt)
    outcome = validate_smoke_bundle(
        authority, str(attempt["attempt_id"]), python_executable=sys.executable
    )
    detail = json.loads(outcome.detail_path.read_text(encoding="utf-8"))
    assert detail["failure"] == {
        "code": "execution_schema",
        "text": "execution receipt field set is invalid",
    }


def test_neural_reopen_uses_injected_prefix_and_bounded_strict_subprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout='{"object_count":1}\n',
            stderr="",
        )

    monkeypatch.setattr(smoke_validation.subprocess, "run", fake_run)
    prefix = ["/usr/bin/apptainer", "exec", "/image.sif", "python"]

    outcome = validate_smoke_bundle(
        authority,
        str(attempt["attempt_id"]),
        neural_reopen_command_prefix=prefix,
    )

    assert outcome.verdict == "complete"
    assert len(calls) == 1
    args, kwargs = calls[0]
    command = args[0]
    assert command[: len(prefix)] == prefix
    assert command[len(prefix)] == "-c"
    assert command[-1].endswith("artifacts/model.pt")
    assert "torch.load" in command[len(prefix) + 1]
    assert "map_location='cpu'" in command[len(prefix) + 1]
    assert "weights_only=True" in command[len(prefix) + 1]
    assert kwargs["timeout"] == 60
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    assert kwargs["check"] is False


@pytest.mark.parametrize(
    "failure_kind",
    ["timeout", "nonzero", "malformed", "empty"],
)
def test_neural_reopen_rejects_subprocess_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    authority, attempt = _completed_bundle(tmp_path)

    def fake_run(*args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if failure_kind == "timeout":
            raise subprocess.TimeoutExpired(args[0], timeout=60)
        if failure_kind == "nonzero":
            return subprocess.CompletedProcess(args[0], 2, "", "failed")
        stdout = "not-json\n" if failure_kind == "malformed" else '{"object_count":0}\n'
        return subprocess.CompletedProcess(args[0], 0, stdout, "")

    monkeypatch.setattr(smoke_validation.subprocess, "run", fake_run)

    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))
    detail = json.loads(outcome.detail_path.read_text(encoding="utf-8"))

    assert outcome.verdict == "invalid"
    assert detail["failure"]["code"] == "checkpoint_reopen"


def test_happy_rf_bundle_uses_bounded_minimal_environment_subprocess(
    tmp_path: Path,
    monkeypatch,
) -> None:
    authority, attempt = _authority(tmp_path, model="random_forest")
    _write_bundle(authority, attempt)
    _advance_to_completed(authority, attempt)
    real_run = smoke_validation.subprocess.run
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def spy_run(*args, **kwargs):
        calls.append((args, kwargs))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(smoke_validation.subprocess, "run", spy_run)
    outcome = validate_smoke_bundle(
        authority,
        str(attempt["attempt_id"]),
        python_executable=sys.executable,
    )

    assert outcome.verdict == "complete"
    assert len(calls) == 1
    args, kwargs = calls[0]
    command = args[0]
    assert command[:2] == [sys.executable, "-c"]
    assert command[-1].endswith("artifacts/model.joblib")
    assert kwargs["timeout"] == 60
    assert kwargs["env"] == {
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    detail = json.loads(outcome.detail_path.read_text(encoding="utf-8"))
    assert detail["checks"]["checkpoint_reopen"] == {
        "attempted": True,
        "kind": "joblib_estimator",
        "passed": True,
        "object_count": None,
        "estimator_count": 3,
    }


def test_metric_magnitude_invariance_keeps_binary_verdict_unchanged(
    tmp_path: Path,
) -> None:
    authority, attempt = _authority(tmp_path)
    _write_bundle(authority, attempt)
    _advance_to_completed(authority, attempt)
    first = validate_smoke_bundle(authority, str(attempt["attempt_id"]))
    first_detail = json.loads(first.detail_path.read_text(encoding="utf-8"))
    first_receipt = first.validator_receipt_path.read_bytes()

    result_path = authority.worker(
        str(attempt["attempt_id"]), results_root=authority.results_root
    ).artifact_path
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["diagnostics"] = {
        "accuracy": -10**30,
        "f1": 10**30,
        "loss": 10**100,
        "performance_threshold": "deliberately-ignored",
    }
    result_path.write_bytes(_canonical_bytes(result))
    _rewrite_core_manifest(authority, attempt)
    second = validate_smoke_bundle(authority, str(attempt["attempt_id"]))
    second_detail = json.loads(second.detail_path.read_text(encoding="utf-8"))

    assert first.verdict == second.verdict == "complete"
    assert first_receipt == second.validator_receipt_path.read_bytes()
    first_detail["checks"]["core_files"] = {}
    second_detail["checks"]["core_files"] = {}
    assert first_detail == second_detail


@pytest.mark.parametrize("mutation", ["delete", "empty"])
@pytest.mark.parametrize(
    "relpath",
    [
        "core-hash-manifest.json",
        "artifacts/lstm.json",
        "artifacts/model.pt",
        "logs/execution.jsonl",
        "metadata/environment.json",
        "receipts/execution.json",
    ],
)
def test_each_core_file_delete_or_empty_is_rejected(
    tmp_path: Path,
    relpath: str,
    mutation: str,
) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    path = _attempt_root(authority, attempt) / relpath
    if mutation == "delete":
        path.unlink()
    else:
        path.write_bytes(b"")

    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))

    assert outcome.verdict == "invalid"
    assert authority.attempt(str(attempt["attempt_id"]))["validation_state"] == "incomplete"


def test_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    result_path = authority.worker(
        str(attempt["attempt_id"]), results_root=authority.results_root
    ).artifact_path
    result_path.write_bytes(result_path.read_bytes() + b" ")

    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))
    detail = json.loads(outcome.detail_path.read_text(encoding="utf-8"))

    assert outcome.verdict == "invalid"
    assert detail["failure"]["code"] == "hash_mismatch"


def test_byte_mismatch_is_rejected(tmp_path: Path) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    manifest = _core_manifest(authority, attempt)
    entry = manifest["files"]["artifacts/lstm.json"]
    entry["byte_count"] += 1
    _write_core_manifest_payload(authority, attempt, manifest)

    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))
    detail = json.loads(outcome.detail_path.read_text(encoding="utf-8"))

    assert outcome.verdict == "invalid"
    assert detail["failure"]["code"] == "byte_mismatch"


def test_order_checkpoint_mutation_is_rejected_before_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    checkpoint = _attempt_root(authority, attempt) / "artifacts" / "model.pt"
    checkpoint.write_bytes(b"post-manifest-truncation")
    reopened = False

    def forbidden_reopen(*args, **kwargs):
        nonlocal reopened
        reopened = True
        raise AssertionError("checkpoint reopen must follow core verification")

    monkeypatch.setattr(smoke_validation.subprocess, "run", forbidden_reopen)
    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))
    detail = json.loads(outcome.detail_path.read_text(encoding="utf-8"))

    assert outcome.verdict == "invalid"
    assert detail["failure"]["code"] == "hash_mismatch"
    assert reopened is False


def test_corrupt_checkpoint_is_rejected_after_verified_hash(tmp_path: Path) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    checkpoint = _attempt_root(authority, attempt) / "artifacts" / "model.pt"
    checkpoint.write_bytes(b"corrupt-but-rehashed")
    _rewrite_core_manifest(authority, attempt)

    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))
    detail = json.loads(outcome.detail_path.read_text(encoding="utf-8"))

    assert outcome.verdict == "invalid"
    assert detail["failure"]["code"] == "checkpoint_reopen"


@pytest.mark.parametrize(
    "case",
    ["wrong_purpose", "absent_purpose", "claim_grade", "claim_eligible"],
)
def test_wrong_or_absent_purpose_and_claim_flags_are_rejected(
    tmp_path: Path,
    case: str,
) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    if case == "wrong_purpose":
        manifest = _core_manifest(authority, attempt)
        manifest["artifact_purpose"] = "benchmark_result"
        _write_core_manifest_payload(authority, attempt, manifest)
    else:
        result_path = authority.worker(
            str(attempt["attempt_id"]), results_root=authority.results_root
        ).artifact_path
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if case == "absent_purpose":
            del result["artifact_purpose"]
        elif case == "claim_grade":
            result["claim_grade"] = True
        else:
            result["claim_eligible"] = True
        result_path.write_bytes(_canonical_bytes(result))
        _rewrite_core_manifest(authority, attempt)

    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))

    assert outcome.verdict == "invalid"


def test_exit_code_one_is_rejected(tmp_path: Path) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    receipt_path = _attempt_root(authority, attempt) / "receipts" / "execution.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["exit_code"] = 1
    receipt_path.write_bytes(_canonical_bytes(receipt))
    _rewrite_core_manifest(authority, attempt)

    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))
    detail = json.loads(outcome.detail_path.read_text(encoding="utf-8"))

    assert outcome.verdict == "invalid"
    assert detail["failure"]["code"] == "execution_exit"


def test_source_and_manifest_identity_mismatch_is_rejected(tmp_path: Path) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    receipt_path = _attempt_root(authority, attempt) / "receipts" / "execution.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["manifest_hash"] = f"sha256:{'0' * 64}"
    receipt["source_commit"] = "f" * 40
    receipt_path.write_bytes(_canonical_bytes(receipt))
    _rewrite_core_manifest(authority, attempt)

    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))
    detail = json.loads(outcome.detail_path.read_text(encoding="utf-8"))

    assert outcome.verdict == "invalid"
    assert detail["failure"]["code"] == "identity_mismatch"


def test_strict_json_rejects_duplicate_execution_receipt_key(tmp_path: Path) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    receipt_path = _attempt_root(authority, attempt) / "receipts" / "execution.json"
    original = receipt_path.read_text(encoding="utf-8")
    receipt_path.write_text(
        '{"manifest_hash":"duplicate",' + original[1:], encoding="utf-8"
    )
    _rewrite_core_manifest(authority, attempt)

    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))
    detail = json.loads(outcome.detail_path.read_text(encoding="utf-8"))

    assert outcome.verdict == "invalid"
    assert detail["failure"]["code"] == "strict_json"


def test_closed_environment_schema_rejects_extra_field(tmp_path: Path) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    environment_path = _attempt_root(authority, attempt) / "metadata" / "environment.json"
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    environment["unexpected"] = "forbidden"
    environment_path.write_bytes(_canonical_bytes(environment))
    _rewrite_core_manifest(authority, attempt)

    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))

    assert outcome.verdict == "invalid"


def test_execution_receipt_rejects_non_schema_purpose_fields(tmp_path: Path) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    receipt_path = _attempt_root(authority, attempt) / "receipts" / "execution.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["artifact_purpose"] = "functional_smoke_test_only"
    receipt_path.write_bytes(_canonical_bytes(receipt))
    _rewrite_core_manifest(authority, attempt)

    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))

    assert outcome.verdict == "invalid"


def test_ast_requires_subprocess_torch_load_and_forbids_in_process_ml_imports() -> None:
    tree = ast.parse(VALIDATOR_SOURCE.read_text(encoding="utf-8"))
    assert not any(
        isinstance(node, (ast.Import, ast.ImportFrom))
        and any(alias.name in {"joblib", "torch"} for alias in node.names)
        for node in ast.walk(tree)
    )

    reopen_tree = ast.parse(smoke_validation._NEURAL_REOPEN_CODE)
    torch_loads = [
        node
        for node in ast.walk(reopen_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "torch"
        and node.func.attr == "load"
    ]
    assert len(torch_loads) == 1
    keywords = {keyword.arg: keyword.value for keyword in torch_loads[0].keywords}
    assert isinstance(keywords["map_location"], ast.Constant)
    assert keywords["map_location"].value == "cpu"
    assert isinstance(keywords["weights_only"], ast.Constant)
    assert keywords["weights_only"].value is True
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "joblib"
        and node.func.attr == "load"
        for node in ast.walk(tree)
    )


def test_validator_source_never_reads_metric_magnitudes() -> None:
    tree = ast.parse(VALIDATOR_SOURCE.read_text(encoding="utf-8"))
    accessed_fields: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            accessed_fields.add(node.args[0].value)
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            accessed_fields.add(node.slice.value)
    assert accessed_fields.isdisjoint(
        {"accuracy", "f1", "macro_f1", "loss", "metric", "performance_threshold"}
    )


def test_docstring_and_detail_state_exact_narrowed_threat_model(
    tmp_path: Path,
) -> None:
    tree = ast.parse(VALIDATOR_SOURCE.read_text(encoding="utf-8"))
    module_doc = ast.get_docstring(tree)
    assert module_doc is not None
    required_phrases = (
        "artifacts produced by this same bundle",
        "only AFTER every core SHA-256 and byte count has been recomputed",
        "does NOT protect against a hostile third-party pickle",
        "No OS sandbox is used",
        "defense-in-depth for accidental side effects and hangs, not a security boundary",
    )
    normalized_doc = " ".join(module_doc.split())
    assert all(phrase in normalized_doc for phrase in required_phrases)

    authority, attempt = _completed_bundle(tmp_path)
    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))
    detail = json.loads(outcome.detail_path.read_text(encoding="utf-8"))
    normalized_threat = " ".join(detail["threat_model"].split()).lower()
    assert all(phrase.lower() in normalized_threat for phrase in required_phrases)
    assert set(detail) == {
        "schema",
        "schema_version",
        "artifact_purpose",
        "claim_eligible",
        "claim_grade",
        "threat_model",
        "attempt_id",
        "cell_id",
        "results_root",
        "manifest_hash",
        "source_commit",
        "repository_tree_hash",
        "checks",
        "verdict",
        "failure",
    }
    assert detail["artifact_purpose"] == "functional_smoke_test_only"
    assert detail["claim_eligible"] is False
    assert detail["claim_grade"] is False


def test_four_key_receipt_loads_and_drives_real_validated_transition(
    tmp_path: Path,
) -> None:
    authority, attempt = _completed_bundle(tmp_path)
    outcome = validate_smoke_bundle(authority, str(attempt["attempt_id"]))
    receipt = load_validator_receipt(outcome.validator_receipt_path)
    receipt_bytes = outcome.validator_receipt_path.read_bytes()
    receipt_hash = "sha256:" + hashlib.sha256(receipt_bytes).hexdigest()
    assert set(receipt) == {"attempt_id", "cell_id", "verdict", "results_root"}

    header = authority.manifest()["header"]
    assert isinstance(header, dict)
    with authority.acquire_controller(str(header["controller_id"])) as lease:
        authority.validator_verdict(
            str(attempt["attempt_id"]),
            verdict="complete",
            receipt_hash=receipt_hash,
            lease=lease,
            reason={"code": "validator_accept", "text": "offline closure accepted"},
            ts="2026-08-22T12:08:00Z",
        )

    terminal = authority.attempt(str(attempt["attempt_id"]))
    assert terminal["execution_state"] == "completed_unvalidated"
    assert terminal["validation_state"] == "complete"
    assert len(authority.validated_jobs()) == 1

    fifth_key_path = tmp_path / "validator-with-fifth-key.json"
    fifth_key_path.write_bytes(
        _canonical_bytes({**receipt, "threat_model": "must-not-be-here"})
    )
    with pytest.raises(ValidationReceiptError):
        load_validator_receipt(fifth_key_path)
