"""Binary, metric-blind validation for one mechanics-only M4 smoke bundle.

The deserialization threat model is intentionally narrow. Checkpoint reopening
applies only to artifacts produced by this same bundle, and reopening occurs
only AFTER every core SHA-256 and byte count has been recomputed successfully
against ``core-hash-manifest.json``. This validator does NOT protect against a
hostile third-party pickle. No OS sandbox is used. The Random Forest subprocess
and neural subprocess are defense-in-depth for accidental side effects and
hangs, not a security boundary.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, final

from offshore_dl.campaigns.execution_identity import EXECUTION_IDENTITY_FIELDS
from offshore_dl.campaigns.execution_provenance import (
    ProvenanceBindingError,
    strict_json_loads,
)
from offshore_dl.campaigns.manifest import CampaignManifest
from offshore_dl.campaigns.receipt_v3 import (
    RECEIPT_KEYS_V3,
    ReceiptV3Error,
    validate_v3_sections,
)

CORE_MANIFEST_SCHEMA: Final = "offshore_dl.functional_smoke_core_hash_manifest"
CORE_MANIFEST_SCHEMA_VERSION: Final = 1
DETAIL_SCHEMA: Final = "offshore_dl.functional_smoke_validator_detail"
DETAIL_SCHEMA_VERSION: Final = 1
PURPOSE: Final = "functional_smoke_test_only"
DETAIL_RELPATH: Final = "receipts/smoke-validator-detail.json"
THREAT_MODEL: Final = (
    "Checkpoint reopening applies only to artifacts produced by this same bundle "
    "and occurs only after every core SHA-256 and byte count has been recomputed "
    "successfully against core-hash-manifest.json. It does not protect against a "
    "hostile third-party pickle. No OS sandbox is used. The neural and Random "
    "Forest subprocesses are defense-in-depth for accidental side effects and "
    "hangs, not a security boundary."
)

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_CORE_MANIFEST_KEYS = {
    "schema",
    "schema_version",
    "artifact_purpose",
    "claim_eligible",
    "claim_grade",
    "files",
}
_CORE_ENTRY_KEYS = {"sha256", "byte_count"}
_RESULT_COMMON_KEYS = {
    "artifact_purpose",
    "claim_eligible",
    "claim_grade",
    "cell_id",
    "model",
    "dataset",
    "slice_fingerprint",
    "dataset_fingerprint",
    "adapter_rule_id",
    "rows_consumed",
    "optimizer_steps",
    "epochs",
    "batches",
}
_LOG_KEYS = {
    "event",
    "artifact_purpose",
    "cell_id",
    "result_relpath",
    "checkpoint_relpath",
}
_ENVIRONMENT_KEYS = {"python_version", "torch_version"}
_EXECUTION_KEYS = RECEIPT_KEYS_V3
_DETAIL_KEYS = {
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
_DETAIL_CHECK_KEYS = {
    "core_files",
    "purpose",
    "identity",
    "execution_exit",
    "checkpoint_reopen",
}
_RF_SUBPROCESS_ENV: Final = {
    "PYTHONNOUSERSITE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}
_NEURAL_REOPEN_CODE: Final = (
    "import json,sys\n"
    "from collections.abc import Mapping\n"
    "import torch\n"
    "state=torch.load(sys.argv[1],map_location='cpu',weights_only=True)\n"
    "valid=isinstance(state,Mapping) and bool(state)\n"
    "count=len(state) if valid else 0\n"
    "print(json.dumps({'object_count':count},sort_keys=True,separators=(',',':')))\n"
    "raise SystemExit(0 if valid else 2)\n"
)
_RF_REOPEN_CODE: Final = (
    "import json,sys\n"
    "import joblib\n"
    "estimator=joblib.load(sys.argv[1])\n"
    "count=getattr(estimator,'n_estimators',None)\n"
    "valid=isinstance(count,int) and not isinstance(count,bool) and count>0\n"
    "print(json.dumps({'estimator_count':count},sort_keys=True,separators=(',',':')))\n"
    "raise SystemExit(0 if valid else 2)\n"
)


@final
class SmokeValidationError(Exception):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


@final
@dataclass(frozen=True)
class SmokeValidationResult:
    verdict: str
    detail_path: Path
    validator_receipt_path: Path


def _canonical_json_bytes(value: object) -> bytes:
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


def _strict_document(content: bytes, *, label: str) -> dict[str, object]:
    try:
        text = content.decode("utf-8")
        payload = strict_json_loads(text)
    except (UnicodeDecodeError, ProvenanceBindingError) as error:
        raise SmokeValidationError("strict_json", f"{label} is not strict JSON: {error}") from error
    if not isinstance(payload, dict):
        raise SmokeValidationError("strict_json", f"{label} must be a JSON object")
    if content != _canonical_json_bytes(payload):
        raise SmokeValidationError("strict_json", f"{label} is not canonical JSON")
    return payload


def _read_required(path: Path, *, label: str) -> bytes:
    try:
        content = path.read_bytes()
    except OSError as error:
        raise SmokeValidationError("missing_file", f"{label} is missing") from error
    if not content:
        raise SmokeValidationError("empty_file", f"{label} is empty")
    return content


def _relative_to_attempt(path: Path, attempt_root: Path) -> str:
    try:
        return path.resolve(strict=False).relative_to(
            attempt_root.resolve(strict=False)
        ).as_posix()
    except ValueError as error:
        raise SmokeValidationError(
            "identity_mismatch", "authority path escapes the attempt root"
        ) from error


def _contained_core_path(attempt_root: Path, relpath: str) -> Path:
    relative = PurePosixPath(relpath)
    if (
        not relpath
        or relative.is_absolute()
        or relative.as_posix() != relpath
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise SmokeValidationError("core_schema", f"invalid core path: {relpath!r}")
    root = attempt_root.resolve(strict=False)
    path = (root / Path(*relative.parts)).resolve(strict=False)
    if not path.is_relative_to(root):
        raise SmokeValidationError("core_schema", f"core path escapes attempt root: {relpath}")
    return path


def _require_purpose(payload: Mapping[str, object], *, label: str) -> None:
    if (
        payload.get("artifact_purpose") != PURPOSE
        or payload.get("claim_eligible") is not False
        or payload.get("claim_grade") is not False
    ):
        raise SmokeValidationError("purpose_mismatch", f"{label} purpose is invalid")


def _expected_core_paths(
    authority: CampaignManifest,
    attempt: Mapping[str, object],
) -> tuple[set[str], str, str]:
    writer = authority.worker(str(attempt["attempt_id"]), results_root=authority.results_root)
    result_relpath = _relative_to_attempt(writer.artifact_path, writer.attempt_root)
    checkpoint_relpath = (
        "artifacts/model.joblib"
        if attempt.get("model") == "random_forest"
        else "artifacts/model.pt"
    )
    return (
        {
            result_relpath,
            checkpoint_relpath,
            "logs/execution.jsonl",
            "metadata/environment.json",
            "receipts/execution.json",
        },
        result_relpath,
        checkpoint_relpath,
    )


def _verify_core_closure(
    authority: CampaignManifest,
    attempt: Mapping[str, object],
    checks: dict[str, object],
) -> tuple[dict[str, bytes], str, str]:
    writer = authority.worker(str(attempt["attempt_id"]), results_root=authority.results_root)
    manifest_content = _read_required(
        writer.attempt_root / "core-hash-manifest.json",
        label="core-hash-manifest.json",
    )
    manifest = _strict_document(manifest_content, label="core-hash-manifest.json")
    if set(manifest) != _CORE_MANIFEST_KEYS:
        raise SmokeValidationError("core_schema", "core manifest field set is invalid")
    if (
        manifest.get("schema") != CORE_MANIFEST_SCHEMA
        or manifest.get("schema_version") != CORE_MANIFEST_SCHEMA_VERSION
    ):
        raise SmokeValidationError("core_schema", "core manifest schema is invalid")
    _require_purpose(manifest, label="core manifest")
    purpose = checks["purpose"]
    assert isinstance(purpose, dict)
    purpose["core_manifest"] = True

    files = manifest.get("files")
    if not isinstance(files, dict):
        raise SmokeValidationError("core_schema", "core manifest files must be an object")
    expected_paths, result_relpath, checkpoint_relpath = _expected_core_paths(
        authority, attempt
    )
    if set(files) != expected_paths:
        raise SmokeValidationError("core_schema", "core manifest file set is invalid")

    verified: dict[str, bytes] = {}
    file_outcomes = checks["core_files"]
    assert isinstance(file_outcomes, dict)
    for relpath in sorted(expected_paths):
        entry = files.get(relpath)
        if not isinstance(entry, dict) or set(entry) != _CORE_ENTRY_KEYS:
            raise SmokeValidationError("core_schema", f"core entry is invalid: {relpath}")
        expected_hash = entry.get("sha256")
        expected_bytes = entry.get("byte_count")
        if (
            not isinstance(expected_hash, str)
            or _SHA256.fullmatch(expected_hash) is None
            or not isinstance(expected_bytes, int)
            or isinstance(expected_bytes, bool)
            or expected_bytes <= 0
        ):
            raise SmokeValidationError("core_schema", f"core entry is invalid: {relpath}")
        content = _read_required(
            _contained_core_path(writer.attempt_root, relpath), label=relpath
        )
        actual_hash = "sha256:" + hashlib.sha256(content).hexdigest()
        actual_bytes = len(content)
        if actual_hash != expected_hash:
            raise SmokeValidationError("hash_mismatch", f"SHA-256 mismatch: {relpath}")
        if actual_bytes != expected_bytes:
            raise SmokeValidationError("byte_mismatch", f"byte count mismatch: {relpath}")
        verified[relpath] = content
        file_outcomes[relpath] = {
            "sha256": actual_hash,
            "byte_count": actual_bytes,
            "passed": True,
        }
    return verified, result_relpath, checkpoint_relpath


def _validate_result(
    payload: Mapping[str, object],
    attempt: Mapping[str, object],
) -> None:
    model = attempt.get("model")
    model_keys = (
        {"rf_kwargs", "predict_shape", "predict_proba_shape"}
        if model == "random_forest"
        else {"constructor_kwargs"}
    )
    allowed_keys = _RESULT_COMMON_KEYS | model_keys
    if "diagnostics" in payload:
        allowed_keys = allowed_keys | {"diagnostics"}
        if not isinstance(payload.get("diagnostics"), dict):
            raise SmokeValidationError("result_schema", "result diagnostics must be an object")
    if set(payload) != allowed_keys:
        raise SmokeValidationError("result_schema", "result field set is invalid")
    _require_purpose(payload, label="result")
    budget = attempt.get("smoke_budget")
    if not isinstance(budget, dict):
        raise SmokeValidationError("identity_mismatch", "attempt smoke budget is invalid")
    expected = {
        "cell_id": attempt.get("cell_id"),
        "model": model,
        "dataset": attempt.get("dataset"),
        "slice_fingerprint": budget.get("slice_fingerprint"),
        "dataset_fingerprint": attempt.get("dataset_fingerprint"),
    }
    if any(payload.get(field) != value for field, value in expected.items()):
        raise SmokeValidationError("identity_mismatch", "result identity is invalid")


def _validate_log(
    content: bytes,
    attempt: Mapping[str, object],
    result_relpath: str,
    checkpoint_relpath: str,
) -> None:
    lines = content.splitlines(keepends=True)
    if len(lines) != 1:
        raise SmokeValidationError("log_schema", "execution log must contain one event")
    event = _strict_document(lines[0], label="execution log event")
    if set(event) != _LOG_KEYS:
        raise SmokeValidationError("log_schema", "execution log field set is invalid")
    expected = {
        "event": "entrypoint_outputs_complete",
        "artifact_purpose": PURPOSE,
        "cell_id": attempt.get("cell_id"),
        "result_relpath": result_relpath,
        "checkpoint_relpath": checkpoint_relpath,
    }
    if event != expected:
        raise SmokeValidationError("log_schema", "execution log event is invalid")


def _validate_environment(payload: Mapping[str, object]) -> None:
    if set(payload) != _ENVIRONMENT_KEYS or any(
        not isinstance(payload.get(field), str) or not payload.get(field)
        for field in _ENVIRONMENT_KEYS
    ):
        raise SmokeValidationError("environment_schema", "environment record is invalid")


def _validate_execution_receipt(
    payload: Mapping[str, object],
    authority: CampaignManifest,
    attempt: Mapping[str, object],
) -> None:
    if set(payload) != _EXECUTION_KEYS:
        raise SmokeValidationError(
            "execution_schema", "execution receipt field set is invalid"
        )
    try:
        validate_v3_sections(payload)
    except ReceiptV3Error as error:
        raise SmokeValidationError(
            "execution_schema", f"execution receipt schema is invalid: {error}"
        ) from error
    header = authority.manifest().get("header")
    if not isinstance(header, dict):
        raise SmokeValidationError("identity_mismatch", "manifest header is invalid")
    expected = {
        "receipt_schema_version": 3,
        "manifest_hash": authority.content_hash,
        "cell_id": attempt.get("cell_id"),
        "attempt_id": attempt.get("attempt_id"),
        "attempt_number": attempt.get("attempt_number"),
        "results_root": str(authority.results_root),
        "source_commit": header.get("source_commit"),
        "repository_tree_hash": header.get("repository_tree_hash"),
    }
    if any(payload.get(field) != value for field, value in expected.items()):
        raise SmokeValidationError("identity_mismatch", "execution receipt identity is invalid")
    if payload.get("exit_code") != 0:
        raise SmokeValidationError("execution_exit", "execution exit code is not zero")
    if not isinstance(payload.get("finished_utc"), str) or not payload.get("finished_utc"):
        raise SmokeValidationError("execution_schema", "execution receipt is unfinished")
    contract = header.get("execution_contract")
    expected_identity = payload.get("expected_execution_identity")
    observed_identity = payload.get("observed_execution_identity")
    if (
        not isinstance(contract, dict)
        or not isinstance(expected_identity, dict)
        or not isinstance(observed_identity, dict)
        or any(
            expected_identity.get(field) != contract.get(field)
            or observed_identity.get(field) != contract.get(field)
            for field in EXECUTION_IDENTITY_FIELDS
        )
    ):
        raise SmokeValidationError("identity_mismatch", "execution identity is invalid")


def _reopen_neural(
    path: Path, *, command_prefix: Sequence[str | Path]
) -> dict[str, object]:
    if isinstance(command_prefix, (str, bytes)):
        raise SmokeValidationError(
            "checkpoint_reopen", "neural subprocess command prefix is invalid"
        )
    prefix = [str(part) for part in command_prefix]
    if not prefix or any(not part for part in prefix):
        raise SmokeValidationError(
            "checkpoint_reopen", "neural subprocess command prefix is invalid"
        )
    try:
        process = subprocess.run(
            [*prefix, "-c", _NEURAL_REOPEN_CODE, str(path)],
            timeout=60,
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SmokeValidationError(
            "checkpoint_reopen", f"neural subprocess failed: {error}"
        ) from error
    if process.returncode != 0:
        raise SmokeValidationError(
            "checkpoint_reopen",
            f"neural checkpoint did not reopen: exit {process.returncode}",
        )
    try:
        payload = strict_json_loads(process.stdout)
    except ProvenanceBindingError as error:
        raise SmokeValidationError(
            "checkpoint_reopen", "neural subprocess output is invalid"
        ) from error
    if not isinstance(payload, dict) or set(payload) != {"object_count"}:
        raise SmokeValidationError(
            "checkpoint_reopen", "neural subprocess output has invalid shape"
        )
    object_count = payload.get("object_count")
    if (
        not isinstance(object_count, int)
        or isinstance(object_count, bool)
        or object_count <= 0
    ):
        raise SmokeValidationError(
            "checkpoint_reopen", "neural state object count must be positive"
        )
    return {
        "attempted": True,
        "kind": "torch_state_dict",
        "passed": True,
        "object_count": object_count,
        "estimator_count": None,
    }


def _reopen_random_forest(
    path: Path, *, command_prefix: Sequence[str | Path]
) -> dict[str, object]:
    try:
        process = subprocess.run(
            [
                *(str(part) for part in command_prefix),
                "-c",
                _RF_REOPEN_CODE,
                str(path),
            ],
            timeout=60,
            env=dict(_RF_SUBPROCESS_ENV),
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SmokeValidationError(
            "checkpoint_reopen", f"Random Forest subprocess failed: {error}"
        ) from error
    if process.returncode != 0:
        raise SmokeValidationError(
            "checkpoint_reopen",
            f"Random Forest checkpoint did not reopen: exit {process.returncode}",
        )
    try:
        payload = strict_json_loads(process.stdout)
    except ProvenanceBindingError as error:
        raise SmokeValidationError(
            "checkpoint_reopen", "Random Forest subprocess output is invalid"
        ) from error
    if not isinstance(payload, dict) or set(payload) != {"estimator_count"}:
        raise SmokeValidationError(
            "checkpoint_reopen", "Random Forest subprocess output has invalid shape"
        )
    estimator_count = payload.get("estimator_count")
    if (
        not isinstance(estimator_count, int)
        or isinstance(estimator_count, bool)
        or estimator_count <= 0
    ):
        raise SmokeValidationError(
            "checkpoint_reopen", "Random Forest estimator count must be positive"
        )
    return {
        "attempted": True,
        "kind": "joblib_estimator",
        "passed": True,
        "object_count": None,
        "estimator_count": estimator_count,
    }


def _validate_documents_and_reopen(
    authority: CampaignManifest,
    attempt: Mapping[str, object],
    core_bytes: Mapping[str, bytes],
    result_relpath: str,
    checkpoint_relpath: str,
    checks: dict[str, object],
    *,
    python_executable: str | Path,
    neural_reopen_command_prefix: Sequence[str | Path] | None,
    random_forest_reopen_command_prefix: Sequence[str | Path] | None,
) -> None:
    result = _strict_document(core_bytes[result_relpath], label="result")
    _validate_result(result, attempt)
    purpose = checks["purpose"]
    assert isinstance(purpose, dict)
    purpose["result"] = True
    _validate_log(
        core_bytes["logs/execution.jsonl"],
        attempt,
        result_relpath,
        checkpoint_relpath,
    )
    environment = _strict_document(
        core_bytes["metadata/environment.json"], label="environment"
    )
    _validate_environment(environment)
    execution = _strict_document(
        core_bytes["receipts/execution.json"], label="execution receipt"
    )
    _validate_execution_receipt(execution, authority, attempt)
    checks["identity"] = {"passed": True}
    checks["execution_exit"] = {"recorded": 0, "passed": True}
    checkpoint_path = _contained_core_path(
        authority.worker(
            str(attempt["attempt_id"]), results_root=authority.results_root
        ).attempt_root,
        checkpoint_relpath,
    )
    if attempt.get("model") == "random_forest":
        checks["checkpoint_reopen"] = _reopen_random_forest(
            checkpoint_path,
            command_prefix=(
                (python_executable,)
                if random_forest_reopen_command_prefix is None
                else random_forest_reopen_command_prefix
            ),
        )
    else:
        checks["checkpoint_reopen"] = _reopen_neural(
            checkpoint_path,
            command_prefix=(
                (python_executable,)
                if neural_reopen_command_prefix is None
                else neural_reopen_command_prefix
            ),
        )


def _initial_checks() -> dict[str, object]:
    return {
        "core_files": {},
        "purpose": {"core_manifest": None, "result": None, "detail": True},
        "identity": {"passed": None},
        "execution_exit": {"recorded": None, "passed": None},
        "checkpoint_reopen": {
            "attempted": False,
            "kind": None,
            "passed": None,
            "object_count": None,
            "estimator_count": None,
        },
    }


def _detail_payload(
    authority: CampaignManifest,
    attempt: Mapping[str, object],
    *,
    checks: dict[str, object],
    verdict: str,
    failure: SmokeValidationError | None,
) -> dict[str, object]:
    header = authority.manifest().get("header")
    if not isinstance(header, dict):
        raise SmokeValidationError("identity_mismatch", "manifest header is invalid")
    return {
        "schema": DETAIL_SCHEMA,
        "schema_version": DETAIL_SCHEMA_VERSION,
        "artifact_purpose": PURPOSE,
        "claim_eligible": False,
        "claim_grade": False,
        "threat_model": THREAT_MODEL,
        "attempt_id": attempt["attempt_id"],
        "cell_id": attempt["cell_id"],
        "results_root": str(authority.results_root),
        "manifest_hash": authority.content_hash,
        "source_commit": header["source_commit"],
        "repository_tree_hash": header["repository_tree_hash"],
        "checks": checks,
        "verdict": verdict,
        "failure": (
            None
            if failure is None
            else {"code": failure.code, "text": str(failure)}
        ),
    }


def _validate_detail(payload: Mapping[str, object]) -> None:
    if set(payload) != _DETAIL_KEYS:
        raise SmokeValidationError("detail_schema", "validator detail field set is invalid")
    _require_purpose(payload, label="validator detail")
    if payload.get("threat_model") != THREAT_MODEL:
        raise SmokeValidationError("detail_schema", "validator detail threat model is invalid")
    checks = payload.get("checks")
    if not isinstance(checks, dict) or set(checks) != _DETAIL_CHECK_KEYS:
        raise SmokeValidationError("detail_schema", "validator detail checks are invalid")
    core_files = checks.get("core_files")
    purpose = checks.get("purpose")
    identity = checks.get("identity")
    execution_exit = checks.get("execution_exit")
    checkpoint_reopen = checks.get("checkpoint_reopen")
    if not isinstance(core_files, dict) or any(
        not isinstance(entry, dict)
        or set(entry) != {"sha256", "byte_count", "passed"}
        for entry in core_files.values()
    ):
        raise SmokeValidationError("detail_schema", "validator core-file checks are invalid")
    if not isinstance(purpose, dict) or set(purpose) != {
        "core_manifest",
        "result",
        "detail",
    }:
        raise SmokeValidationError("detail_schema", "validator purpose checks are invalid")
    if not isinstance(identity, dict) or set(identity) != {"passed"}:
        raise SmokeValidationError("detail_schema", "validator identity check is invalid")
    if not isinstance(execution_exit, dict) or set(execution_exit) != {
        "recorded",
        "passed",
    }:
        raise SmokeValidationError("detail_schema", "validator exit check is invalid")
    if not isinstance(checkpoint_reopen, dict) or set(checkpoint_reopen) != {
        "attempted",
        "kind",
        "passed",
        "object_count",
        "estimator_count",
    }:
        raise SmokeValidationError("detail_schema", "validator reopen check is invalid")
    if payload.get("verdict") not in {"complete", "invalid"}:
        raise SmokeValidationError("detail_schema", "validator detail verdict is invalid")
    failure = payload.get("failure")
    if failure is not None and (
        not isinstance(failure, dict) or set(failure) != {"code", "text"}
    ):
        raise SmokeValidationError("detail_schema", "validator detail failure is invalid")
    if (payload.get("verdict") == "complete") != (failure is None):
        raise SmokeValidationError("detail_schema", "validator verdict/failure is inconsistent")


def validate_smoke_bundle(
    authority: CampaignManifest,
    attempt_id: str,
    *,
    python_executable: str | Path = sys.executable,
    neural_reopen_command_prefix: Sequence[str | Path] | None = None,
    random_forest_reopen_command_prefix: Sequence[str | Path] | None = None,
) -> SmokeValidationResult:
    """Validate one completed smoke bundle and write detail then four-key receipt.

    This function never calls ``validator_verdict``. Both successful and failed
    offline checks leave campaign authority at ``completed_unvalidated``.
    """
    attempt = authority.attempt(attempt_id)
    if (
        attempt.get("execution_state") != "completed_unvalidated"
        or attempt.get("validation_state") != "incomplete"
    ):
        raise SmokeValidationError(
            "authority_state",
            "smoke validation requires completed_unvalidated/incomplete authority",
        )
    writer = authority.worker(attempt_id, results_root=authority.results_root)
    checks = _initial_checks()
    failure: SmokeValidationError | None = None
    try:
        core_bytes, result_relpath, checkpoint_relpath = _verify_core_closure(
            authority, attempt, checks
        )
        _validate_documents_and_reopen(
            authority,
            attempt,
            core_bytes,
            result_relpath,
            checkpoint_relpath,
            checks,
            python_executable=python_executable,
            neural_reopen_command_prefix=neural_reopen_command_prefix,
            random_forest_reopen_command_prefix=random_forest_reopen_command_prefix,
        )
    except SmokeValidationError as error:
        failure = error
    verdict = "complete" if failure is None else "invalid"
    detail = _detail_payload(
        authority,
        attempt,
        checks=checks,
        verdict=verdict,
        failure=failure,
    )
    _validate_detail(detail)
    detail_path = writer.write_attempt_text(
        DETAIL_RELPATH, _canonical_json_bytes(detail).decode("utf-8")
    )
    persisted_detail = _strict_document(
        _read_required(detail_path, label=DETAIL_RELPATH), label=DETAIL_RELPATH
    )
    _validate_detail(persisted_detail)
    validator_receipt_path = writer.write_validator_receipt(
        {
            "attempt_id": attempt["attempt_id"],
            "cell_id": attempt["cell_id"],
            "verdict": verdict,
            "results_root": str(authority.results_root),
        }
    )
    return SmokeValidationResult(
        verdict=verdict,
        detail_path=detail_path,
        validator_receipt_path=validator_receipt_path,
    )


__all__ = [
    "DETAIL_RELPATH",
    "THREAT_MODEL",
    "SmokeValidationError",
    "SmokeValidationResult",
    "validate_smoke_bundle",
]
