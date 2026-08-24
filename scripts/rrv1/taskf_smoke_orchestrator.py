#!/usr/bin/env python3
"""Run the remote half of the single-cell Task F functional smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from offshore_dl.campaigns.bundle_attestation import (
    BundleAttestationError,
    verify_bundle_attestation,
)
from offshore_dl.campaigns.execution_identity import (
    ExecutionIdentityError,
    HttpMetadataTransport,
    StrictMetadataClient,
)
from offshore_dl.campaigns.m4_smoke_bundle import (
    SmokeEntrypointError,
    finalize_smoke_bundle,
)
from offshore_dl.campaigns.manifest import CampaignManifest, CampaignManifestError
from offshore_dl.evaluation.m4_smoke_validation import (
    SmokeValidationError,
    validate_smoke_bundle,
)

ENVIRONMENT_CONTRACT_SHA256: Final = (
    "sha256:157525bb0b9dc8296ad348fa5c05fcf98f5d99598a8bf979957152cdd3d85f07"
)
EXECUTION_CONTRACT_SHA256: Final = (
    "sha256:da92e506959cb437d2159dfdf5c2632b01ba6f21c5bfa238e59bdfcaf07d1520"
)
CDF_FINGERPRINT: Final = (
    "7fa2433888051a6461421ccf9a8270d06fb86281033461b17c80d078d5343028"
)
CDF_CONFIG_SHA256: Final = (
    "sha256:879912f8185b2e9d9b0362a31081d9ec4a9c3ad934010291776588d9cb27b317"
)
SIF_PATH: Final = Path("/opt/rrv1/sif/offshore-dl_train.sif")
SIF_SHA256: Final = (
    "sha256:58725317720bdc94b9debadfcc3abddd81d1e231b9237ba87a2b38b693a1d42b"
)
RUNTIME_PATH: Final = Path("/usr/bin/apptainer")
DATASETS_ROOT: Final = Path("/home/samarone/rrv1/datasets")
CDF_DATASET_SUBPATH: Final = Path(
    "cdf/247cee06fd67543cbc1f35258409290b0ac7cf4ac7c09a2d73eabe6d5e941136"
)
ATTESTATION_SCHEMA: Final = "offshore_dl.bundle_attestation"
ATTESTATION_JWKS_URI: Final = "https://www.googleapis.com/oauth2/v3/certs"
ATTESTATION_AUDIENCE_PREFIX: Final = "urn:offshore-dl:rrv1:"
_CAMPAIGN_ID: Final = re.compile(r"^rrv1-smoke_cdf-\d{8}T\d{6}Z$")
_GIT_HASH: Final = re.compile(r"^[0-9a-f]{40}$")
_SHA256: Final = re.compile(r"^sha256:[0-9a-f]{64}$")
CANARY_CORRESPONDENCE_FIELDS: Final = (
    "dataset",
    "dataset_fingerprint",
    "model",
    "task",
    "horizon",
    "well_mode",
    "selected_well",
    "selected_well_token",
    "seed",
    "preprocessing_profile",
    "config_hash",
)


class TaskFOrchestrationError(Exception):
    pass


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass(frozen=True)
class TaskFConfig:
    campaign_id: str
    checkout: Path
    auth_root: Path
    expected_head: str
    python_executable: str | Path = sys.executable


@dataclass(frozen=True)
class OrchestratorDependencies:
    create_manifest: Callable[
        [Path, dict[str, object], list[dict[str, object]]], Any
    ]
    run_command: Callable[[list[str]], CommandResult]
    measure_slice_fingerprint: Callable[[Path], str]
    finalize_bundle: Callable[..., Path]
    validate_bundle: Callable[..., Any]
    write_attestation: Callable[[Path, str], Path]
    verify_attestation: Callable[[Path, Path], None]
    utc_now: Callable[[], str]
    emit: Callable[[str], None]


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _identity(value: object) -> str:
    digest = hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _require_object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TaskFOrchestrationError(f"{label} must be a JSON object")
    return dict(value)


def build_manifest_inputs(
    *,
    campaign_id: str,
    source_commit: str,
    repository_tree_hash: str,
    created_utc: str,
    results_root: str | Path,
    slice_fingerprint: str,
    closure: Mapping[str, object],
    canary: Mapping[str, object],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    environment_contract = _require_object(
        closure.get("environment_contract"), "closure environment_contract"
    )
    execution_contract = _require_object(
        closure.get("complete_execution_contract"),
        "closure complete_execution_contract",
    )
    if _identity(environment_contract) != ENVIRONMENT_CONTRACT_SHA256:
        raise TaskFOrchestrationError("environment contract digest differs from its pin")
    if _identity(execution_contract) != EXECUTION_CONTRACT_SHA256:
        raise TaskFOrchestrationError("execution contract digest differs from its pin")

    smoke_budget: dict[str, object] = {
        "sample_cap": 100,
        "slice_fingerprint": slice_fingerprint,
        "max_epochs": 3,
        "max_batches_per_epoch": 2,
    }
    job: dict[str, object] = {
        "dataset": "cdf",
        "dataset_fingerprint": CDF_FINGERPRINT,
        "model": "lstm",
        "task": "anomaly",
        "horizon": None,
        "well_mode": "na",
        "selected_well": None,
        "selected_well_token": None,
        "seed": 42,
        "param_identity": _identity(smoke_budget),
        "preprocessing_profile": "A0_current_baseline",
        "config_hash": CDF_CONFIG_SHA256,
        "artifact_relpath": "cdf_lstm.smoke.json",
        "validator": (
            "offshore_dl.evaluation.m4_smoke_validation:validate_smoke_artifact"
        ),
        "smoke_budget": smoke_budget,
    }
    canary_cells = canary.get("cells")
    if not isinstance(canary_cells, list) or len(canary_cells) != 1:
        raise TaskFOrchestrationError("CDF canary must contain exactly one cell")
    canary_cell = _require_object(canary_cells[0], "CDF canary cell")
    differences = [
        field
        for field in CANARY_CORRESPONDENCE_FIELDS
        if job[field] != canary_cell.get(field)
    ]
    if differences:
        raise TaskFOrchestrationError(
            "CDF smoke job differs from canary fields: " + ",".join(differences)
        )

    header: dict[str, object] = {
        "manifest_schema_version": 3,
        "campaign_id": campaign_id,
        "family": "smoke_cdf",
        "source_commit": source_commit,
        "repository_tree_hash": repository_tree_hash,
        "created_utc": created_utc,
        "created_by": "taskf-smoke",
        "results_root": str(Path(results_root).resolve(strict=False)),
        "dataset_fingerprints": {"cdf": CDF_FINGERPRINT},
        "notes": "task-f technical validation only",
        "controller_id": "taskf-smoke",
        "campaign_revision": 1,
        "supersedes_campaign_id": None,
        "revision_reason": None,
        "environment_contract": environment_contract,
        "environment_contract_sha256": ENVIRONMENT_CONTRACT_SHA256,
        "execution_contract": execution_contract,
        "execution_contract_sha256": EXECUTION_CONTRACT_SHA256,
        "smoke_policy": {
            "functional_smoke_test_only": True,
            "claim_grade": False,
            "timeout_seconds": 300,
            "max_attempts": 1,
        },
        "effective": False,
        "m4_authorized": False,
        "promotion_allowed": False,
    }
    return header, [job]


def _receipt_common_argv(
    *,
    python_executable: str | Path,
    checkout: Path,
    authority_dir: Path,
    attempt_id: str,
    results_root: Path,
) -> list[str]:
    return [
        str(python_executable),
        str(checkout / "scripts" / "ci" / "emit_receipt.py"),
        "--campaign-dir",
        str(authority_dir),
        "--attempt-id",
        attempt_id,
        "--results-root",
        str(results_root),
        "--sif-path",
        str(SIF_PATH),
        "--repository-root",
        str(checkout),
        "--verify-identity-token-in-sif",
    ]


def receipt_start_argv(
    *,
    python_executable: str | Path,
    checkout: Path,
    authority_dir: Path,
    attempt_id: str,
    results_root: Path,
) -> list[str]:
    return [
        *_receipt_common_argv(
            python_executable=python_executable,
            checkout=checkout,
            authority_dir=authority_dir,
            attempt_id=attempt_id,
            results_root=results_root,
        ),
        "--dataset-fingerprints",
        _canonical_json({"cdf": CDF_FINGERPRINT}),
        "--config-hashes",
        _canonical_json(
            {
                "environment": ENVIRONMENT_CONTRACT_SHA256,
                "execution": EXECUTION_CONTRACT_SHA256,
            }
        ),
        "--seed",
        "42",
        "--start",
    ]


def receipt_finish_argv(
    *,
    python_executable: str | Path,
    checkout: Path,
    authority_dir: Path,
    attempt_id: str,
    results_root: Path,
    run_rc: int,
) -> list[str]:
    return [
        *_receipt_common_argv(
            python_executable=python_executable,
            checkout=checkout,
            authority_dir=authority_dir,
            attempt_id=attempt_id,
            results_root=results_root,
        ),
        "--exit-code",
        str(run_rc),
        "--finish",
    ]


def receipt_validate_argv(
    *, python_executable: str | Path, checkout: Path, receipt_path: Path
) -> list[str]:
    return [
        str(python_executable),
        str(checkout / "scripts" / "ci" / "emit_receipt.py"),
        "--validate",
        str(receipt_path),
    ]


def launcher_argv(
    *,
    checkout: Path,
    authority_dir: Path,
    cell_id: str,
    attempt_id: str,
    results_root: Path,
    attempt_root: Path,
) -> list[str]:
    return [
        str(RUNTIME_PATH),
        "exec",
        "--bind",
        f"{DATASETS_ROOT}:/data:ro",
        "--bind",
        f"{attempt_root}:{attempt_root}",
        str(SIF_PATH),
        "python",
        str(checkout / "scripts" / "run_m4_smoke.py"),
        "--campaign-dir",
        str(authority_dir),
        "--cell-id",
        cell_id,
        "--attempt-id",
        attempt_id,
        "--results-root",
        str(results_root),
        "--dataset-root",
        f"/data/{CDF_DATASET_SUBPATH.as_posix()}",
        "--model-factory",
        "default",
    ]


def _run_subprocess(argv: list[str]) -> CommandResult:
    try:
        completed = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=900,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return CommandResult(127, "", type(error).__name__)
    return CommandResult(completed.returncode, completed.stdout, completed.stderr)


def _utc_now() -> str:
    return datetime.now(tz=timezone.utc).strftime(  # noqa: UP017 - Python 3.10 host compatibility
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _measure_slice_fingerprint(checkout: Path) -> str:
    if not SIF_PATH.is_file():
        raise TaskFOrchestrationError(f"measured SIF is missing: {SIF_PATH}")
    if _sha256_file(SIF_PATH) != SIF_SHA256:
        raise TaskFOrchestrationError("measured SIF digest differs from its pin")
    source = (
        "from pathlib import Path; "
        "from offshore_dl.data.smoke_slice import cdf_examples; "
        "print(cdf_examples(Path("
        "'/data/cdf/247cee06fd67543cbc1f35258409290b0ac7cf4ac7c09a2d73eabe6d5e941136'"
        "), 100).slice_fingerprint)"
    )
    result = _run_subprocess(
        [
            str(RUNTIME_PATH),
            "exec",
            "--bind",
            f"{DATASETS_ROOT}:/data:ro",
            "--env",
            f"PYTHONPATH={checkout / 'src'}",
            str(SIF_PATH),
            "python",
            "-c",
            source,
        ]
    )
    if result.returncode != 0:
        raise TaskFOrchestrationError(
            "slice fingerprint measurement failed: " + result.stderr.strip()
        )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 1 or _SHA256.fullmatch(lines[0]) is None:
        raise TaskFOrchestrationError("slice fingerprint output is invalid")
    return lines[0]


def _fetch_jwks() -> dict[str, object]:
    import urllib.request

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *_: object, **__: object) -> None:
            return None

    request = urllib.request.Request(ATTESTATION_JWKS_URI, method="GET")
    opener = urllib.request.build_opener(
        NoRedirect, urllib.request.ProxyHandler({})
    )
    with opener.open(request, timeout=10.0) as response:
        content = response.read(64 * 1024 + 1)
        if (
            response.status != 200
            or response.geturl() != ATTESTATION_JWKS_URI
            or len(content) > 64 * 1024
        ):
            raise TaskFOrchestrationError("attestation JWKS response is invalid")
    try:
        payload = json.loads(content.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TaskFOrchestrationError("attestation JWKS is not JSON") from error
    if not isinstance(payload, dict) or set(payload) != {"keys"}:
        raise TaskFOrchestrationError("attestation JWKS has an invalid shape")
    keys = payload.get("keys")
    if not isinstance(keys, list) or not keys:
        raise TaskFOrchestrationError("attestation JWKS contains no keys")
    return {"keys": keys}


def _attestation_audience_payload(
    attempt_root: Path, campaign_id: str
) -> dict[str, str]:
    execution_path = attempt_root / "receipts" / "execution.json"
    execution = _load_json_object(execution_path)
    attempt_id = execution.get("attempt_id")
    manifest_hash = execution.get("manifest_hash")
    if not isinstance(attempt_id, str) or not attempt_id:
        raise TaskFOrchestrationError("execution receipt attempt id is invalid")
    if not isinstance(manifest_hash, str) or _SHA256.fullmatch(manifest_hash) is None:
        raise TaskFOrchestrationError("execution receipt manifest hash is invalid")
    return {
        "campaign_id": campaign_id,
        "attempt_id": attempt_id,
        "manifest_sha256": manifest_hash,
        "core_hash_manifest_sha256": _sha256_file(
            attempt_root / "core-hash-manifest.json"
        ),
        "execution_receipt_sha256": _sha256_file(execution_path),
        "validator_receipt_sha256": _sha256_file(
            attempt_root / "receipts" / "validator.json"
        ),
        "smoke_validator_detail_sha256": _sha256_file(
            attempt_root / "receipts" / "smoke-validator-detail.json"
        ),
    }


def _write_bundle_attestation(attempt_root: Path, campaign_id: str) -> Path:
    audience_payload = _attestation_audience_payload(attempt_root, campaign_id)
    audience = ATTESTATION_AUDIENCE_PREFIX + hashlib.sha256(
        _canonical_json(audience_payload).encode("utf-8")
    ).hexdigest()
    token = StrictMetadataClient(HttpMetadataTransport()).identity_token(audience)
    jwks = _fetch_jwks()
    fetch_utc = _utc_now()
    payload = {
        "schema": ATTESTATION_SCHEMA,
        "schema_version": 1,
        "audience_payload": audience_payload,
        "audience": audience,
        "raw_token": token,
        "fetch_utc": fetch_utc,
        "bundled_jwks": jwks,
        "replay_disclosure": (
            "Token verification is replayed at retained fetch_utc against the pinned "
            "anchor; no current-time or network trust is introduced."
        ),
    }
    path = attempt_root / "receipts" / "attestation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_canonical_json(payload) + "\n", encoding="utf-8")
    return path


def _validate_bundle_in_measured_sif(
    authority: Any,
    attempt_id: str,
    *,
    python_executable: str | Path,
) -> Any:
    writer = authority.worker(attempt_id, results_root=authority.results_root)
    attempt_root = Path(writer.attempt_root).resolve(strict=False)
    checkpoint_path = attempt_root / "artifacts" / "model.pt"
    command_prefix = (
        str(RUNTIME_PATH),
        "exec",
        "--bind",
        f"{checkpoint_path}:{checkpoint_path}:ro",
        str(SIF_PATH),
        "python",
    )
    return validate_smoke_bundle(
        authority,
        attempt_id,
        python_executable=python_executable,
        neural_reopen_command_prefix=command_prefix,
    )


def production_dependencies() -> OrchestratorDependencies:
    return OrchestratorDependencies(
        create_manifest=CampaignManifest.create,
        run_command=_run_subprocess,
        measure_slice_fingerprint=_measure_slice_fingerprint,
        finalize_bundle=finalize_smoke_bundle,
        validate_bundle=_validate_bundle_in_measured_sif,
        write_attestation=_write_bundle_attestation,
        verify_attestation=verify_bundle_attestation,
        utc_now=_utc_now,
        emit=print,
    )


def _load_json_object(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise TaskFOrchestrationError(f"cannot read JSON object: {path}") from error
    if not isinstance(payload, dict):
        raise TaskFOrchestrationError(f"JSON root is not an object: {path}")
    return payload


def _emit_process_output(result: CommandResult, emit: Callable[[str], None]) -> None:
    for line in result.stdout.splitlines():
        emit(line)
    for line in result.stderr.splitlines():
        emit(line)


def _run_required(
    argv: list[str], dependencies: OrchestratorDependencies
) -> CommandResult:
    result = dependencies.run_command(argv)
    _emit_process_output(result, dependencies.emit)
    if result.returncode != 0:
        raise TaskFOrchestrationError(
            f"command failed with exit {result.returncode}: {argv[0]}"
        )
    return result


def _git_value(
    checkout: Path, arguments: Sequence[str], dependencies: OrchestratorDependencies
) -> str:
    result = _run_required(
        ["git", "-C", str(checkout), *arguments], dependencies
    )
    return result.stdout.strip()


def _validated_config(config: TaskFConfig) -> tuple[Path, Path, Path]:
    if _CAMPAIGN_ID.fullmatch(config.campaign_id) is None:
        raise TaskFOrchestrationError("campaign id is invalid")
    if _GIT_HASH.fullmatch(config.expected_head) is None:
        raise TaskFOrchestrationError("expected head is not a 40-hex commit")
    auth_root = config.auth_root.resolve(strict=False)
    authority_dir = auth_root / config.campaign_id
    checkout = config.checkout.resolve(strict=False)
    if checkout != authority_dir / "src":
        raise TaskFOrchestrationError("checkout must be the campaign source directory")
    return authority_dir, authority_dir / "results", checkout


def orchestrate(
    config: TaskFConfig, dependencies: OrchestratorDependencies | None = None
) -> int:
    deps = dependencies or production_dependencies()
    authority_dir, results_root, checkout = _validated_config(config)
    deps.emit(f"CAMPAIGN_ID={config.campaign_id}")
    deps.emit(f"AUTH_DIR={authority_dir}")
    deps.emit(f"RESULTS_ROOT={results_root}")
    deps.emit(f"CHECKOUT={checkout}")
    deps.emit("STEP=checkout_identity")
    source_commit = _git_value(checkout, ["rev-parse", "HEAD"], deps)
    if source_commit != config.expected_head:
        raise TaskFOrchestrationError("checkout HEAD differs from expected head")
    repository_tree_hash = _git_value(
        checkout, ["rev-parse", "HEAD^{tree}"], deps
    )
    if _GIT_HASH.fullmatch(repository_tree_hash) is None:
        raise TaskFOrchestrationError("checkout tree hash is invalid")
    if _git_value(checkout, ["status", "--porcelain=v1"], deps):
        raise TaskFOrchestrationError("checkout is not clean")
    os.environ["PYTHONPATH"] = os.pathsep.join(
        (str(checkout / "src"), str(checkout))
    )

    deps.emit("STEP=sif_precondition_and_slice")
    slice_fingerprint = deps.measure_slice_fingerprint(checkout)
    if _SHA256.fullmatch(slice_fingerprint) is None:
        raise TaskFOrchestrationError("slice fingerprint is invalid")
    deps.emit(f"SLICE_FP={slice_fingerprint}")
    closure = _load_json_object(
        checkout
        / "reports/rrv1/schema-v3-task-f-measurement-closure-20260820T235023Z.json"
    )
    canary = _load_json_object(
        checkout / "reports/rrv1/m4-final-manifest-canary-cdf-e4b03de0.json"
    )
    created_utc = deps.utc_now()
    header, jobs = build_manifest_inputs(
        campaign_id=config.campaign_id,
        source_commit=source_commit,
        repository_tree_hash=repository_tree_hash,
        created_utc=created_utc,
        results_root=results_root,
        slice_fingerprint=slice_fingerprint,
        closure=closure,
        canary=canary,
    )

    deps.emit("STEP=create_manifest")
    authority = deps.create_manifest(authority_dir, header, jobs)
    manifest = authority.manifest()
    cells = manifest.get("cells")
    if not isinstance(cells, list) or len(cells) != 1 or not isinstance(cells[0], dict):
        raise TaskFOrchestrationError("created manifest must contain one cell")
    cell = cells[0]
    cell_id = cell.get("cell_id")
    if not isinstance(cell_id, str) or not cell_id:
        raise TaskFOrchestrationError("created manifest cell id is invalid")
    attempt_id = f"{cell_id}/attempt-1"
    writer = authority.worker(attempt_id, results_root=results_root)
    attempt_root = Path(writer.attempt_root)
    receipt_path = Path(writer.execution_receipt_path)
    deps.emit(f"CELL_ID={cell_id}")
    deps.emit(f"ATTEMPT_ID={attempt_id}")
    deps.emit(f"ATTEMPT_ROOT={attempt_root}")
    deps.emit(f"RECEIPT_PATH={receipt_path}")

    deps.emit("STEP=receipt_start")
    _run_required(
        receipt_start_argv(
            python_executable=config.python_executable,
            checkout=checkout,
            authority_dir=authority_dir,
            attempt_id=attempt_id,
            results_root=results_root,
        ),
        deps,
    )

    environment_contract = _require_object(
        header["environment_contract"], "header environment contract"
    )
    with authority.acquire_controller("taskf-smoke") as lease:
        deps.emit("STEP=submitted")
        authority.transition(
            attempt_id,
            "submitted",
            lease=lease,
            reason={"code": "task_f_smoke", "text": "task-f smoke submit"},
            environment_contract=environment_contract,
            ts=deps.utc_now(),
        )
        deps.emit("STEP=running")
        authority.transition(
            attempt_id,
            "running",
            lease=lease,
            reason={"code": "task_f_smoke", "text": "task-f smoke start"},
            environment_contract=environment_contract,
            ts=deps.utc_now(),
        )
        deps.emit("STEP=launcher")
        launch_result = deps.run_command(
            launcher_argv(
                checkout=checkout,
                authority_dir=authority_dir,
                cell_id=cell_id,
                attempt_id=attempt_id,
                results_root=results_root,
                attempt_root=attempt_root,
            )
        )
        _emit_process_output(launch_result, deps.emit)
        run_rc = launch_result.returncode
        deps.emit(f"run_rc={run_rc}")

        def finish_and_validate_receipt() -> None:
            deps.emit("STEP=receipt_finish")
            _run_required(
                receipt_finish_argv(
                    python_executable=config.python_executable,
                    checkout=checkout,
                    authority_dir=authority_dir,
                    attempt_id=attempt_id,
                    results_root=results_root,
                    run_rc=run_rc,
                ),
                deps,
            )
            _run_required(
                receipt_validate_argv(
                    python_executable=config.python_executable,
                    checkout=checkout,
                    receipt_path=receipt_path,
                ),
                deps,
            )

        if run_rc != 0:
            finish_and_validate_receipt()
            authority.transition(
                attempt_id,
                "failed_execution",
                lease=lease,
                reason={
                    "code": f"execution_error(smoke_run_rc={run_rc})",
                    "text": "smoke launcher nonzero",
                },
                ts=deps.utc_now(),
            )
            deps.emit("M4_SMOKE_TASK_F_FAIL")
            return run_rc if run_rc > 0 else 1

        deps.emit("STEP=core_manifest")
        deps.finalize_bundle(
            attempt_root,
            artifact_relpath=str(cell["artifact_relpath"]),
            checkpoint_name="model.pt",
            finish_and_validate_receipt=finish_and_validate_receipt,
        )
        authority.transition(
            attempt_id,
            "completed_unvalidated",
            lease=lease,
            reason={"code": "execution_finished", "text": "smoke bundle closed"},
            evidence_hash=_sha256_file(Path(writer.artifact_path)),
            ts=deps.utc_now(),
        )
        deps.emit("STEP=smoke_validator")
        validation = deps.validate_bundle(
            authority,
            attempt_id,
            python_executable=config.python_executable,
        )
        if validation.verdict != "complete":
            deps.emit("M4_SMOKE_TASK_F_FAIL_VALIDATOR")
            return 1
        deps.emit("SMOKE_VALIDATOR=PASS")
        deps.emit("STEP=attestation")
        deps.write_attestation(attempt_root, config.campaign_id)
        anchor_path = checkout / "configs/trust/google_oidc_roots.json"
        try:
            deps.verify_attestation(attempt_root, anchor_path)
        except BundleAttestationError:
            deps.emit("M4_SMOKE_TASK_F_FAIL_ATTESTATION")
            return 1
        deps.emit("ATTESTATION=PASS")
        validator_receipt_path = Path(validation.validator_receipt_path)
        authority.validator_verdict(
            attempt_id,
            verdict="complete",
            receipt_hash=_sha256_file(validator_receipt_path),
            lease=lease,
            reason={
                "code": "validator_accept",
                "text": "smoke validator accept",
            },
            ts=deps.utc_now(),
        )
        deps.emit("M4_SMOKE_TASK_F_PASS")
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--auth-root", required=True, type=Path)
    parser.add_argument("--expected-head", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        return orchestrate(
            TaskFConfig(
                campaign_id=arguments.campaign_id,
                checkout=arguments.checkout,
                auth_root=arguments.auth_root,
                expected_head=arguments.expected_head,
            )
        )
    except (
        BundleAttestationError,
        CampaignManifestError,
        ExecutionIdentityError,
        KeyError,
        OSError,
        SmokeEntrypointError,
        SmokeValidationError,
        TaskFOrchestrationError,
        TypeError,
        ValueError,
    ) as error:
        print(f"M4_SMOKE_TASK_F_FAIL_ORCHESTRATOR={type(error).__name__}: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
