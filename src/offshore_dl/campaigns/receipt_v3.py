"""Execution receipt schema v3: measured GCP identity and environment.

Schema v2 semantics are frozen and live in scripts/ci/emit_receipt.py.

The validator here never trusts an assertion boolean. environment_contract_
matches and execution_identity_matches are recomputed from the recorded
expected and observed objects, and the signed token claims are cross-checked
against both. A forged "true" therefore cannot pass.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, final

from offshore_dl.campaigns.execution_identity import (
    EXECUTION_IDENTITY_FIELDS,
    MEASUREMENT_SOURCES,
    SIGNED_CLAIM_FIELDS,
    compare_execution_identity,
    execution_identity_sha256,
    sha256_file,
    sha256_text,
)

SCHEMA_V3_EXECUTION_CORE_VERSION: Final = 1
RECEIPT_SCHEMA_VERSION_V2: Final = 2
RECEIPT_SCHEMA_VERSION_V3: Final = 3
SUPPORTED_RECEIPT_SCHEMA_VERSIONS: Final = frozenset(
    {RECEIPT_SCHEMA_VERSION_V2, RECEIPT_SCHEMA_VERSION_V3}
)
V3_VENUES: Final = frozenset({"gcp"})
ENVIRONMENT_FIELDS: Final = ("container_digest", "sif_sha256", "pip_freeze_sha256")
SIGNED_IDENTITY_FIELDS: Final = frozenset(
    {
        "identity_token_sha256",
        "identity_token_audience",
        "identity_token_verified_issuer",
        "identity_token_verified_claims",
        "identity_token_verification_utc",
        "identity_token_verification_status",
    }
)
V3_EXTRA_KEYS: Final = frozenset(
    {
        "expected_environment_contract",
        "observed_environment_contract",
        "environment_contract_matches",
        "expected_execution_identity",
        "observed_execution_identity",
        "execution_identity_matches",
        "execution_identity_measurement_sources",
        "signed_instance_identity",
        "signed_instance_identity_at_finish",
        "execution_identity_sha256_at_start",
        "execution_identity_sha256_at_finish",
        "execution_identity_stable",
        "environment_identity_sha256_at_start",
        "environment_identity_sha256_at_finish",
        "environment_identity_stable",
    }
)
RECEIPT_KEYS_V3: Final = frozenset(
    {
        "receipt_schema_version", "campaign_id", "manifest_hash", "cell_id",
        "attempt_id", "attempt_number", "results_root", "artifact_path",
        "artifact_sha256", "selected_well", "selected_well_token", "source_commit",
        "repository_tree_hash", "worktree_status_clean", "container_digest",
        "sif_sha256", "python_version", "pip_freeze_sha256",
        "environment_contract_sha256", "torch_version", "torch_cuda_version",
        "cuda_runtime", "gpu_model", "driver_version", "hostname", "venue",
        "slurm_job_id", "slurm_partition", "slurm_array_task_id",
        "dataset_fingerprints", "config_hashes", "env_vars", "seed",
        "strict_determinism", "started_utc", "finished_utc", "exit_code",
    }
) | V3_EXTRA_KEYS
_SHA256: Final = re.compile(r"^sha256:[0-9a-f]{64}$")


class ReceiptV3Error(Exception):
    """Fail-closed schema-v3 receipt failure."""


@final
class EnvironmentDriftError(ReceiptV3Error):
    pass


@final
class IdentityDriftError(ReceiptV3Error):
    pass


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    )


def measure_environment_contract(
    *,
    sif_path: Path,
    repository_root: Path,
    technical_validator_path: str,
    technical_validator_sha256: str,
    pip_freeze_sha256: str,
    execution_contract: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build the observed environment contract from measured inputs only.

    container_digest comes from the reviewed technical validator, sif_sha256
    from the actual image file, and pip_freeze_sha256 from the single hermetic
    in-SIF runtime-surface probe. No caller may supply a digest directly: the
    pip_freeze_sha256 argument is only ever the probe's own return value, and
    it is re-checked against the canonical sha256 format here.
    """
    from offshore_dl.campaigns.execution_provenance import load_verified_provenance

    if not sif_path.is_file():
        raise ReceiptV3Error(f"SIF image is missing: {sif_path}")
    observed_sif = sha256_file(sif_path)
    provenance = load_verified_provenance(
        repository_root=repository_root,
        technical_validator_path=technical_validator_path,
        technical_validator_sha256=technical_validator_sha256,
        observed_sif_sha256=observed_sif,
        execution_contract=execution_contract,
    )
    if not _SHA256.fullmatch(str(pip_freeze_sha256)):
        raise ReceiptV3Error("pip_freeze_sha256 must be sha256:<64-hex>")
    return {
        "container_digest": provenance.container_digest,
        "sif_sha256": observed_sif,
        "pip_freeze_sha256": pip_freeze_sha256,
    }


def environment_contract_sha256(contract: Mapping[str, object]) -> str:
    return sha256_text(_canonical_json(dict(contract)))


def compare_environment_contract(
    expected: Mapping[str, object], observed: Mapping[str, object]
) -> list[str]:
    return sorted(
        field for field in ENVIRONMENT_FIELDS
        if expected.get(field) != observed.get(field)
    )


def build_v3_identity_sections(
    *,
    execution_contract: Mapping[str, object],
    observed_identity: Mapping[str, object],
    signed_identity: Mapping[str, object],
    expected_environment: Mapping[str, object],
    observed_environment: Mapping[str, object],
) -> dict[str, object]:
    """Assemble the v3 identity sections, failing closed on any difference."""
    expected_identity = {
        field: execution_contract[field] for field in EXECUTION_IDENTITY_FIELDS
    }
    environment_differences = compare_environment_contract(
        expected_environment, observed_environment
    )
    if environment_differences:
        raise EnvironmentDriftError(
            "observed environment contract differs from the immutable manifest: "
            + ",".join(environment_differences)
        )
    identity_differences = compare_execution_identity(expected_identity, observed_identity)
    if identity_differences:
        raise IdentityDriftError(
            "observed execution identity differs from the execution contract: "
            + ",".join(identity_differences)
        )
    if signed_identity.keys() != SIGNED_IDENTITY_FIELDS:
        raise ReceiptV3Error("signed_instance_identity has an invalid field set")
    return {
        "expected_environment_contract": dict(expected_environment),
        "observed_environment_contract": dict(observed_environment),
        "environment_contract_matches": True,
        "expected_execution_identity": expected_identity,
        "observed_execution_identity": dict(observed_identity),
        "execution_identity_matches": True,
        "execution_identity_measurement_sources": dict(MEASUREMENT_SOURCES),
        "signed_instance_identity": dict(signed_identity),
        "signed_instance_identity_at_finish": None,
        "execution_identity_sha256_at_start": execution_identity_sha256(observed_identity),
        "execution_identity_sha256_at_finish": None,
        "execution_identity_stable": None,
        "environment_identity_sha256_at_start": environment_contract_sha256(
            observed_environment
        ),
        "environment_identity_sha256_at_finish": None,
        "environment_identity_stable": None,
    }


def apply_finish_identity(
    payload: dict[str, object],
    *,
    observed_identity: Mapping[str, object],
    observed_environment: Mapping[str, object],
    signed_identity: Mapping[str, object],
) -> dict[str, object]:
    """Record a fresh finish measurement and require both phases to be equal."""
    if signed_identity.keys() != SIGNED_IDENTITY_FIELDS:
        raise ReceiptV3Error("finish signed_instance_identity has an invalid field set")
    start_signed = payload.get("signed_instance_identity")
    if isinstance(start_signed, Mapping) and signed_identity.get(
        "identity_token_sha256"
    ) == start_signed.get("identity_token_sha256"):
        raise ReceiptV3Error(
            "finish must present a freshly acquired identity token, not the start token"
        )
    payload["signed_instance_identity_at_finish"] = dict(signed_identity)
    finish_identity_hash = execution_identity_sha256(observed_identity)
    finish_environment_hash = environment_contract_sha256(observed_environment)
    payload["execution_identity_sha256_at_finish"] = finish_identity_hash
    payload["environment_identity_sha256_at_finish"] = finish_environment_hash
    identity_stable = finish_identity_hash == payload["execution_identity_sha256_at_start"]
    environment_stable = (
        finish_environment_hash == payload["environment_identity_sha256_at_start"]
    )
    payload["execution_identity_stable"] = identity_stable
    payload["environment_identity_stable"] = environment_stable
    if not identity_stable:
        raise IdentityDriftError(
            "execution identity drifted between attempt start and finish"
        )
    if not environment_stable:
        raise EnvironmentDriftError(
            "environment identity drifted between attempt start and finish"
        )
    return payload


def _require_object(payload: Mapping[str, object], name: str, fields) -> dict:
    value = payload.get(name)
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ReceiptV3Error(f"{name} must contain exactly the declared fields")
    return value


def _validate_signed_block(signed: object, name: str, audience: str | None) -> dict:
    if not isinstance(signed, dict) or signed.keys() != SIGNED_IDENTITY_FIELDS:
        raise ReceiptV3Error(f"{name} is required and must be exact")
    if signed.get("identity_token_verification_status") != "verified":
        raise ReceiptV3Error(f"{name} must be verified")
    if not _SHA256.fullmatch(str(signed.get("identity_token_sha256"))):
        raise ReceiptV3Error(f"{name}.identity_token_sha256 must be sha256")
    if audience is not None and signed.get("identity_token_audience") != audience:
        raise ReceiptV3Error(f"{name} audience differs from the start audience")
    claims = signed.get("identity_token_verified_claims")
    if not isinstance(claims, dict) or set(claims) != set(SIGNED_CLAIM_FIELDS):
        raise ReceiptV3Error(f"{name}.identity_token_verified_claims must be exact")
    return signed


def validate_v3_sections(payload: Mapping[str, object]) -> None:
    """Recompute every schema-v3 truth claim; never trust a recorded boolean."""
    venue = payload.get("venue")
    if venue not in V3_VENUES:
        raise ReceiptV3Error(
            f"receipt schema 3 currently supports venue gcp only; got {venue!r}"
        )
    for field in ("slurm_job_id", "slurm_partition", "slurm_array_task_id"):
        if payload.get(field) is not None:
            raise ReceiptV3Error("gcp venue requires all SLURM fields to be null")
    if payload.get("worktree_status_clean") is not True:
        raise ReceiptV3Error(
            "receipt schema 3 requires a clean orchestration worktree"
        )

    expected_env = _require_object(payload, "expected_environment_contract",
                                   ENVIRONMENT_FIELDS)
    observed_env = _require_object(payload, "observed_environment_contract",
                                   ENVIRONMENT_FIELDS)
    expected_identity = _require_object(payload, "expected_execution_identity",
                                        EXECUTION_IDENTITY_FIELDS)
    observed_identity = _require_object(payload, "observed_execution_identity",
                                        EXECUTION_IDENTITY_FIELDS)

    if compare_environment_contract(expected_env, observed_env):
        raise EnvironmentDriftError(
            "expected and observed environment contracts differ"
        )
    if payload.get("environment_contract_matches") is not True:
        raise ReceiptV3Error("environment_contract_matches must be true")
    if compare_execution_identity(expected_identity, observed_identity):
        raise IdentityDriftError("expected and observed execution identities differ")
    if payload.get("execution_identity_matches") is not True:
        raise ReceiptV3Error("execution_identity_matches must be true")

    for field in ENVIRONMENT_FIELDS:
        if payload.get(field) != observed_env.get(field):
            raise EnvironmentDriftError(
                f"top-level {field} differs from observed_environment_contract"
            )

    start_signed = _validate_signed_block(
        payload.get("signed_instance_identity"), "signed_instance_identity", None
    )
    claims = start_signed["identity_token_verified_claims"]
    for field in SIGNED_CLAIM_FIELDS:
        if str(claims.get(field)) != str(observed_identity.get(field)):
            raise IdentityDriftError(
                f"signed claim {field} differs from the observed identity"
            )
        if str(claims.get(field)) != str(expected_identity.get(field)):
            raise IdentityDriftError(
                f"signed claim {field} differs from the expected identity"
            )

    sources = payload.get("execution_identity_measurement_sources")
    if not isinstance(sources, dict) or sources != dict(MEASUREMENT_SOURCES):
        raise ReceiptV3Error(
            "execution_identity_measurement_sources must match the governing rules"
        )

    if payload.get("environment_contract_sha256") != environment_contract_sha256(
        observed_env
    ):
        raise ReceiptV3Error(
            "environment_contract_sha256 does not match the observed environment"
        )
    if payload.get("execution_identity_sha256_at_start") != execution_identity_sha256(
        observed_identity
    ):
        raise ReceiptV3Error(
            "execution_identity_sha256_at_start does not match observed identity"
        )
    if payload.get("environment_identity_sha256_at_start") != environment_contract_sha256(
        observed_env
    ):
        raise ReceiptV3Error(
            "environment_identity_sha256_at_start does not match observed environment"
        )
    _validate_finish_phase(payload, start_signed)


def _validate_finish_phase(payload: Mapping[str, object], start_signed: Mapping) -> None:
    finished = payload.get("finished_utc")
    finish_fields = (
        "execution_identity_sha256_at_finish",
        "environment_identity_sha256_at_finish",
        "execution_identity_stable",
        "environment_identity_stable",
        "signed_instance_identity_at_finish",
    )
    if finished is None:
        for field in finish_fields:
            if payload.get(field) is not None:
                raise ReceiptV3Error(
                    f"an unfinished receipt must not carry {field}"
                )
        return
    for field in finish_fields:
        if payload.get(field) is None:
            raise ReceiptV3Error(f"a finished receipt requires {field}")
    finish_signed = _validate_signed_block(
        payload.get("signed_instance_identity_at_finish"),
        "signed_instance_identity_at_finish",
        str(start_signed.get("identity_token_audience")),
    )
    if finish_signed.get("identity_token_sha256") == start_signed.get(
        "identity_token_sha256"
    ):
        raise ReceiptV3Error(
            "finish signed identity must come from a freshly acquired token"
        )
    start_claims = start_signed.get("identity_token_verified_claims")
    finish_claims = finish_signed.get("identity_token_verified_claims")
    expected_identity = payload.get("expected_execution_identity")
    observed_identity = payload.get("observed_execution_identity")
    assert isinstance(start_claims, dict) and isinstance(finish_claims, dict)
    assert isinstance(expected_identity, dict) and isinstance(observed_identity, dict)
    for field in SIGNED_CLAIM_FIELDS:
        values = {
            "finish": str(finish_claims.get(field)),
            "start": str(start_claims.get(field)),
            "expected": str(expected_identity.get(field)),
            "observed": str(observed_identity.get(field)),
        }
        if len(set(values.values())) != 1:
            raise IdentityDriftError(
                f"finish signed claim {field} does not bind to start, expected and "
                f"observed identity: {values}"
            )
    if payload.get("execution_identity_stable") is not True:
        raise ReceiptV3Error("a finished receipt requires execution_identity_stable")
    if payload.get("environment_identity_stable") is not True:
        raise ReceiptV3Error("a finished receipt requires environment_identity_stable")
    if payload.get("execution_identity_sha256_at_finish") != payload.get(
        "execution_identity_sha256_at_start"
    ):
        raise ReceiptV3Error(
            "execution_identity_stable is inconsistent with the recorded hashes"
        )
    if payload.get("environment_identity_sha256_at_finish") != payload.get(
        "environment_identity_sha256_at_start"
    ):
        raise ReceiptV3Error(
            "environment_identity_stable is inconsistent with the recorded hashes"
        )


def raw_token_absent(payload: object, token: str) -> bool:
    return token not in json.dumps(payload, sort_keys=True, default=str)


def promotion_acceptable(payload: Mapping[str, object]) -> bool:
    return (
        payload.get("worktree_status_clean") is True
        and payload.get("exit_code") == 0
        and payload.get("execution_identity_stable") is True
        and payload.get("environment_identity_stable") is True
        and payload.get("execution_identity_matches") is True
        and payload.get("environment_contract_matches") is True
    )


def measurement_sources_for(fields: Sequence[str]) -> dict[str, str]:
    return {field: MEASUREMENT_SOURCES[field] for field in fields}
