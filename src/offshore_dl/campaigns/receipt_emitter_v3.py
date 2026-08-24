"""Production schema-v3 receipt orchestration, owned by the package.

scripts/ci/emit_receipt.py is a thin CLI adapter over this module. Nothing here
imports scripts, so offshore_dl.campaigns.manifest can inspect the schema-v3
capability without depending on a standalone script location.

Host-specific behaviour is injected: the CLI adapter supplies git provenance,
the torch/cuda probes, the clock and the receipt envelope validator, while this
module owns the identity, provenance and environment measurement.
"""

from __future__ import annotations

import hashlib
import os
import socket
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, final

from offshore_dl.campaigns.execution_identity import (
    GoogleTokenVerifier,
    HttpMetadataTransport,
    SifGoogleTokenVerifier,
    StrictMetadataClient,
    SubprocessCommandRunner,
    SystemClock,
    TokenVerifier,
    canonical_audience,
    measure_execution_identity,
    resolve_runtime_executable,
)
from offshore_dl.campaigns.manifest import CampaignManifest
from offshore_dl.campaigns.receipt_v3 import (
    RECEIPT_SCHEMA_VERSION_V3,
    SCHEMA_V3_EXECUTION_CORE_VERSION,
    ReceiptV3Error,
    apply_finish_identity,
    build_v3_identity_sections,
    measure_environment_contract,
)
from offshore_dl.campaigns.sif_runtime_probe import (
    envelope_fields,
    probe_sif_runtime_surface,
)

__all__ = [
    "SCHEMA_V3_CAPABILITY",
    "SCHEMA_V3_EXECUTION_CORE_VERSION",
    "EmitterError",
    "SchemaV3Capability",
    "clock_factory",
    "command_runner_factory",
    "finish_receipt_v3",
    "metadata_transport_factory",
    "self_check",
    "sif_token_verifier_factory",
    "start_receipt_v3",
    "token_verifier_factory",
]


class EmitterError(Exception):
    """Fail-closed schema-v3 orchestration failure."""


@final
@dataclass(frozen=True)
class SchemaV3Capability:
    core_version: int
    start: str
    finish: str
    adapters: tuple[str, ...]


SCHEMA_V3_CAPABILITY: Final = SchemaV3Capability(
    core_version=SCHEMA_V3_EXECUTION_CORE_VERSION,
    start="start_receipt_v3",
    finish="finish_receipt_v3",
    adapters=(
        "metadata_transport_factory",
        "token_verifier_factory",
        "command_runner_factory",
        "clock_factory",
    ),
)


def metadata_transport_factory() -> object:
    return HttpMetadataTransport()


def token_verifier_factory() -> TokenVerifier:
    return GoogleTokenVerifier()


def sif_token_verifier_factory(runtime: Path, sif_path: Path) -> TokenVerifier:
    return SifGoogleTokenVerifier(runtime=runtime, sif_path=sif_path)


def command_runner_factory() -> object:
    return SubprocessCommandRunner()


def clock_factory() -> object:
    return SystemClock()


def self_check() -> dict[str, object]:
    """Read-only capability report. Performs no network or subprocess call."""
    return {
        "schema_v3_execution_core_version": SCHEMA_V3_CAPABILITY.core_version,
        "start_orchestration": SCHEMA_V3_CAPABILITY.start,
        "finish_orchestration": SCHEMA_V3_CAPABILITY.finish,
        "adapter_factories": list(SCHEMA_V3_CAPABILITY.adapters),
        "receipt_schema_version_v3": RECEIPT_SCHEMA_VERSION_V3,
        "reachable": True,
    }


def resolve_contract_runtime(contract: Mapping[str, object]) -> Path:
    """The one executable used for identity *and* in-SIF execution."""
    declared = Path(str(contract["container_runtime_binary_path"]))
    return resolve_runtime_executable(declared)


def assert_runtime_matches_contract(
    contract: Mapping[str, object], supplied: Path | None
) -> Path:
    """A supplied runtime path is accepted only if it resolves to the contract."""
    resolved = resolve_contract_runtime(contract)
    if supplied is not None:
        supplied_resolved = Path(supplied).resolve(strict=False)
        if supplied_resolved != resolved:
            raise EmitterError(
                "--container-runtime-path resolves to "
                f"{supplied_resolved}, which is not the immutable contract runtime "
                f"{resolved}"
            )
    return resolved


def _require_clean_provenance(
    git_provenance: Callable[[], tuple[str, str, bool]],
    attempt: Mapping[str, object],
) -> tuple[str, str, bool]:
    """Fail closed on a dirty or drifted orchestration worktree."""
    source_commit, repository_tree_hash, worktree_status_clean = git_provenance()
    if worktree_status_clean is not True:
        raise EmitterError(
            "schema 3 requires a clean orchestration worktree; refusing to measure"
        )
    if (
        source_commit != attempt["source_commit"]
        or repository_tree_hash != attempt["repository_tree_hash"]
    ):
        raise EmitterError("git provenance does not match the immutable campaign plan")
    return source_commit, repository_tree_hash, worktree_status_clean


def _audience(authority: CampaignManifest, attempt_id: str) -> str:
    header = authority.manifest()["header"]
    return canonical_audience(
        campaign_id=str(header["campaign_id"]),
        attempt_id=attempt_id,
        manifest_sha256=authority.content_hash,
    )


def _measure(
    authority: CampaignManifest,
    attempt_id: str,
    *,
    sif_path: Path,
    repository_root: Path,
    runtime_path: Path | None,
    token_verifier_builder: Callable[[Path, Path], TokenVerifier] | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Path, Any]:
    header_value = authority.manifest().get("header")
    if not isinstance(header_value, dict):
        raise EmitterError("schema-3 manifest header is not an object")
    header: dict[str, Any] = header_value
    contract = header.get("execution_contract")
    if not isinstance(contract, dict):
        raise EmitterError("schema-3 manifest is missing its execution contract")
    if contract.get("venue") != "gcp":
        raise EmitterError("receipt schema 3 supports venue gcp only")
    expected_environment = header.get("environment_contract")
    if not isinstance(expected_environment, dict):
        raise EmitterError("schema-3 manifest is missing its environment contract")
    runtime = assert_runtime_matches_contract(contract, runtime_path)
    runner = command_runner_factory()
    surface = probe_sif_runtime_surface(
        runner, runtime=runtime, sif_path=sif_path, expected_identity=contract
    )
    observed_environment = measure_environment_contract(
        sif_path=sif_path,
        repository_root=repository_root,
        technical_validator_path=str(contract["technical_validator_path"]),
        technical_validator_sha256=str(contract["technical_validator_sha256"]),
        pip_freeze_sha256=surface["pip_freeze_sha256"],
        execution_contract=contract,
    )
    if observed_environment != expected_environment:
        raise EmitterError(
            "measured SIF environment differs from the immutable contract"
        )
    client = StrictMetadataClient(metadata_transport_factory())
    verifier = (
        token_verifier_builder(runtime, sif_path)
        if token_verifier_builder is not None
        else token_verifier_factory()
    )
    observed_identity, signed = measure_execution_identity(
        contract=contract,
        metadata_client=client,
        runner=runner,
        verifier=verifier,
        clock=clock_factory(),
        repository_root=repository_root,
        audience=_audience(authority, attempt_id),
    )
    if observed_identity["container_runtime_binary_path"] != str(runtime):
        raise EmitterError(
            "identity runtime differs from the resolved contract runtime"
        )
    return observed_identity, signed, observed_environment, runtime, surface


def start_receipt_v3(
    *,
    campaign_dir: Path,
    attempt_id: str,
    results_root: str | Path,
    sif_path: Path,
    repository_root: Path,
    dataset_fingerprints: dict[str, Any],
    config_hashes: dict[str, Any],
    seed: int,
    strict_determinism: bool,
    env_var_names: tuple[str, ...],
    git_provenance: Callable[[], tuple[str, str, bool]],
    utc_now: Callable[[], str],
    validate_payload: Callable[[object], dict[str, Any]],
    container_runtime_path: Path | None = None,
    token_verifier_builder: Callable[[Path, Path], TokenVerifier] | None = None,
) -> dict[str, Any]:
    authority = CampaignManifest.load(campaign_dir)
    attempt = authority.attempt(attempt_id)
    writer = authority.worker(attempt_id, results_root=results_root)
    if writer.execution_receipt_path.exists():
        raise EmitterError(f"receipt already exists: {writer.execution_receipt_path}")
    header = authority.manifest()["header"]
    source_commit, repository_tree_hash, worktree_status_clean = _require_clean_provenance(
        git_provenance, attempt
    )

    observed_identity, signed, observed_environment, _runtime, surface = _measure(
        authority, attempt_id, sif_path=sif_path,
        repository_root=repository_root, runtime_path=container_runtime_path,
        token_verifier_builder=token_verifier_builder,
    )
    runtime_facts = envelope_fields(surface.as_dict())
    try:
        sections = build_v3_identity_sections(
            execution_contract=header["execution_contract"],
            observed_identity=observed_identity,
            signed_identity=signed,
            expected_environment=header["environment_contract"],
            observed_environment=observed_environment,
        )
    except ReceiptV3Error as error:
        raise EmitterError(f"schema-3 start measurement rejected: {error}") from error

    payload: dict[str, Any] = {
        "receipt_schema_version": RECEIPT_SCHEMA_VERSION_V3,
        "campaign_id": header["campaign_id"],
        "manifest_hash": authority.content_hash,
        "cell_id": attempt["cell_id"],
        "attempt_id": attempt["attempt_id"],
        "attempt_number": attempt["attempt_number"],
        "results_root": str(writer.results_root),
        "artifact_path": str(writer.artifact_path),
        "artifact_sha256": None,
        "selected_well": attempt["selected_well"],
        "selected_well_token": attempt["selected_well_token"],
        "source_commit": source_commit,
        "repository_tree_hash": repository_tree_hash,
        "worktree_status_clean": worktree_status_clean,
        "container_digest": observed_environment["container_digest"],
        "sif_sha256": observed_environment["sif_sha256"],
        "python_version": runtime_facts["python_version"],
        "pip_freeze_sha256": runtime_facts["pip_freeze_sha256"],
        "environment_contract_sha256": header["environment_contract_sha256"],
        "torch_version": runtime_facts["torch_version"],
        "torch_cuda_version": runtime_facts["torch_cuda_version"],
        "cuda_runtime": runtime_facts["cuda_runtime"],
        "gpu_model": runtime_facts["gpu_model"],
        "driver_version": observed_identity["driver_version"],
        "hostname": socket.gethostname(),
        "venue": "gcp",
        "slurm_job_id": None,
        "slurm_partition": None,
        "slurm_array_task_id": None,
        "dataset_fingerprints": dataset_fingerprints,
        "config_hashes": config_hashes,
        "env_vars": {name: os.environ.get(name) or None for name in env_var_names},
        "seed": seed,
        "strict_determinism": strict_determinism,
        "started_utc": utc_now(),
        "finished_utc": None,
        "exit_code": None,
        **sections,
    }
    writer.write_execution_receipt(validate_payload(payload))
    return payload


def finish_receipt_v3(
    *,
    campaign_dir: Path,
    attempt_id: str,
    results_root: str | Path,
    exit_code: int,
    sif_path: Path,
    repository_root: Path,
    load_receipt: Callable[[Path], dict[str, Any]],
    git_provenance: Callable[[], tuple[str, str, bool]],
    utc_now: Callable[[], str],
    validate_payload: Callable[[object], dict[str, Any]],
    container_runtime_path: Path | None = None,
    token_verifier_builder: Callable[[Path, Path], TokenVerifier] | None = None,
) -> dict[str, Any]:
    authority = CampaignManifest.load(campaign_dir)
    writer = authority.worker(attempt_id, results_root=results_root)
    payload = load_receipt(writer.execution_receipt_path)
    if payload["finished_utc"] is not None or payload["exit_code"] is not None:
        raise EmitterError("receipt is already finished")
    if payload["receipt_schema_version"] != RECEIPT_SCHEMA_VERSION_V3:
        raise EmitterError("finish schema mismatch: start receipt is not schema 3")
    if payload["manifest_hash"] != authority.content_hash:
        raise EmitterError("finish manifest hash differs from the start receipt")
    if payload["attempt_id"] != attempt_id:
        raise EmitterError("finish attempt differs from the start receipt")
    attempt = authority.attempt(attempt_id)
    source_commit, repository_tree_hash, _ = _require_clean_provenance(
        git_provenance, attempt
    )
    if source_commit != payload["source_commit"]:
        raise EmitterError("source commit drifted since the start receipt")
    if repository_tree_hash != payload["repository_tree_hash"]:
        raise EmitterError("repository tree drifted since the start receipt")

    observed_identity, signed, observed_environment, runtime, surface = _measure(
        authority, attempt_id, sif_path=sif_path,
        repository_root=repository_root, runtime_path=container_runtime_path,
        token_verifier_builder=token_verifier_builder,
    )
    start_signed = payload["signed_instance_identity"]
    if not isinstance(start_signed, dict):
        raise EmitterError("start receipt lost its signed identity")
    if signed["identity_token_audience"] != start_signed["identity_token_audience"]:
        raise EmitterError("finish audience differs from the start audience")
    start_runtime = payload["observed_execution_identity"]["container_runtime_binary_path"]
    if start_runtime != str(runtime):
        raise EmitterError("runtime executable changed between start and finish")
    facts = envelope_fields(surface.as_dict())
    drift = [
        field for field, value in facts.items() if payload.get(field) != value
    ]
    if drift:
        raise EmitterError(
            "in-SIF runtime surface drifted between start and finish: "
            + ",".join(sorted(drift))
        )
    try:
        apply_finish_identity(
            payload,
            observed_identity=observed_identity,
            observed_environment=observed_environment,
            signed_identity=signed,
        )
    except ReceiptV3Error as error:
        raise EmitterError(f"schema-3 finish rejected: {error}") from error

    payload["finished_utc"] = utc_now()
    payload["exit_code"] = exit_code
    if writer.artifact_path.is_file():
        payload["artifact_sha256"] = "sha256:" + hashlib.sha256(
            writer.artifact_path.read_bytes()
        ).hexdigest()
    writer.write_execution_receipt(validate_payload(payload))
    return payload


def manifest_schema_version(campaign_dir: Path) -> int:
    header = CampaignManifest.load(campaign_dir).manifest()["header"]
    return int(header.get("manifest_schema_version", 2))
