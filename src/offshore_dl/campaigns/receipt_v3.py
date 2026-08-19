"""Execution receipt schema v3: measured GCP identity and environment.

Schema v2 semantics are frozen and live in scripts/ci/emit_receipt.py. This
module owns only schema v3, which differs from v2 in three ways:

1. venue comes from the immutable manifest execution_contract, never from
   SLURM environment inference;
2. expected and observed identity are recorded separately, with an explicit
   match flag, and the receipt is only emitted when they match;
3. identity is measured twice, at start and at finish, and a successful finish
   requires both hashes to be equal.

Every probe is injected. Nothing here reaches a network, GPU or container
runtime by itself.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Protocol, final

from offshore_dl.campaigns.execution_identity import (
    EXECUTION_IDENTITY_FIELDS,
    MEASUREMENT_SOURCES,
    CommandRunner,
    compare_execution_identity,
    execution_identity_sha256,
    sha256_file,
    sha256_text,
)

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
        "execution_identity_sha256_at_start",
        "execution_identity_sha256_at_finish",
        "execution_identity_stable",
        "environment_identity_sha256_at_start",
        "environment_identity_sha256_at_finish",
        "environment_identity_stable",
    }
)
_SHA256: Final = re.compile(r"^sha256:[0-9a-f]{64}$")


class ReceiptV3Error(Exception):
    """Fail-closed schema-v3 receipt failure."""


@final
class EnvironmentDriftError(ReceiptV3Error):
    pass


@final
class IdentityDriftError(ReceiptV3Error):
    pass


class SifEnvironmentProbe(Protocol):
    def pip_freeze(
        self, *, runtime_binary: Path, sif_path: Path
    ) -> str: ...


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    )


@final
class RuntimeSifEnvironmentProbe:
    """Measure the Python environment *inside* the actual SIF via the runtime."""

    def __init__(self, runner: CommandRunner) -> None:
        self._runner = runner

    def pip_freeze(self, *, runtime_binary: Path, sif_path: Path) -> str:
        result = self._runner.run(
            [
                str(runtime_binary),
                "exec",
                str(sif_path),
                "python",
                "-m",
                "pip",
                "freeze",
            ]
        )
        if result.returncode != 0:
            raise ReceiptV3Error("in-SIF pip freeze failed")
        text = result.stdout
        if not text.strip():
            raise ReceiptV3Error("in-SIF pip freeze produced no output")
        return sha256_text(text)


def measure_environment_contract(
    *,
    sif_path: Path,
    runtime_binary: Path,
    probe: SifEnvironmentProbe,
    provenance: Mapping[str, object],
) -> dict[str, object]:
    """Measure the observed environment contract from the real SIF.

    container_digest is never taken from a CLI flag. It is bound through
    reviewed provenance whose recorded SIF sha256 must equal the actual
    observed SIF sha256.
    """
    if not sif_path.is_file():
        raise ReceiptV3Error(f"SIF image is missing: {sif_path}")
    observed_sif = sha256_file(sif_path)

    recorded_sif = provenance.get("sif_sha256")
    container_digest = provenance.get("container_digest")
    if not isinstance(recorded_sif, str) or not _SHA256.fullmatch(recorded_sif):
        raise ReceiptV3Error("provenance sif_sha256 must be sha256:<64-hex>")
    if not isinstance(container_digest, str) or not _SHA256.fullmatch(container_digest):
        raise ReceiptV3Error("provenance container_digest must be sha256:<64-hex>")
    if recorded_sif != observed_sif:
        raise EnvironmentDriftError(
            "container-to-SIF provenance does not describe the observed SIF"
        )
    return {
        "container_digest": container_digest,
        "sif_sha256": observed_sif,
        "pip_freeze_sha256": probe.pip_freeze(
            runtime_binary=runtime_binary, sif_path=sif_path
        ),
    }


def environment_contract_sha256(contract: Mapping[str, object]) -> str:
    return sha256_text(_canonical_json(dict(contract)))


def compare_environment_contract(
    expected: Mapping[str, object], observed: Mapping[str, object]
) -> list[str]:
    return sorted(
        field
        for field in ENVIRONMENT_FIELDS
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
    identity_differences = compare_execution_identity(
        expected_identity, observed_identity
    )
    environment_differences = compare_environment_contract(
        expected_environment, observed_environment
    )
    if environment_differences:
        raise EnvironmentDriftError(
            "observed environment contract differs from the immutable manifest: "
            + ",".join(environment_differences)
        )
    if identity_differences:
        raise IdentityDriftError(
            "observed execution identity differs from the execution contract: "
            + ",".join(identity_differences)
        )
    if signed_identity.keys() != SIGNED_IDENTITY_FIELDS:
        raise ReceiptV3Error("signed_instance_identity has an invalid field set")

    start_identity_hash = execution_identity_sha256(observed_identity)
    start_environment_hash = environment_contract_sha256(observed_environment)
    return {
        "expected_environment_contract": dict(expected_environment),
        "observed_environment_contract": dict(observed_environment),
        "environment_contract_matches": True,
        "expected_execution_identity": expected_identity,
        "observed_execution_identity": dict(observed_identity),
        "execution_identity_matches": True,
        "execution_identity_measurement_sources": dict(MEASUREMENT_SOURCES),
        "signed_instance_identity": dict(signed_identity),
        "execution_identity_sha256_at_start": start_identity_hash,
        "execution_identity_sha256_at_finish": None,
        "execution_identity_stable": None,
        "environment_identity_sha256_at_start": start_environment_hash,
        "environment_identity_sha256_at_finish": None,
        "environment_identity_stable": None,
    }


def apply_finish_identity(
    payload: dict[str, object],
    *,
    observed_identity: Mapping[str, object],
    observed_environment: Mapping[str, object],
) -> dict[str, object]:
    """Record the finish measurement and require both phases to be equal."""
    finish_identity_hash = execution_identity_sha256(observed_identity)
    finish_environment_hash = environment_contract_sha256(observed_environment)
    payload["execution_identity_sha256_at_finish"] = finish_identity_hash
    payload["environment_identity_sha256_at_finish"] = finish_environment_hash
    identity_stable = finish_identity_hash == payload[
        "execution_identity_sha256_at_start"
    ]
    environment_stable = finish_environment_hash == payload[
        "environment_identity_sha256_at_start"
    ]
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


def validate_v3_sections(payload: Mapping[str, object]) -> None:
    """Structural validation of the schema-v3 specific sections."""
    venue = payload.get("venue")
    if venue not in V3_VENUES:
        raise ReceiptV3Error(
            "receipt schema 3 currently supports venue gcp only; "
            f"got {venue!r}"
        )
    for field in ("slurm_job_id", "slurm_partition", "slurm_array_task_id"):
        if payload.get(field) is not None:
            raise ReceiptV3Error(
                "gcp venue requires all SLURM fields to be null"
            )
    for name in ("expected_environment_contract", "observed_environment_contract"):
        contract = payload.get(name)
        if not isinstance(contract, dict) or set(contract) != set(ENVIRONMENT_FIELDS):
            raise ReceiptV3Error(f"{name} must contain exactly the environment fields")
    for name in ("expected_execution_identity", "observed_execution_identity"):
        identity = payload.get(name)
        if not isinstance(identity, dict) or set(identity) != set(
            EXECUTION_IDENTITY_FIELDS
        ):
            raise ReceiptV3Error(f"{name} must contain exactly the identity fields")
    if payload.get("environment_contract_matches") is not True:
        raise ReceiptV3Error("environment_contract_matches must be true")
    if payload.get("execution_identity_matches") is not True:
        raise ReceiptV3Error("execution_identity_matches must be true")
    signed = payload.get("signed_instance_identity")
    if not isinstance(signed, dict) or signed.keys() != SIGNED_IDENTITY_FIELDS:
        raise ReceiptV3Error("signed_instance_identity is required and must be exact")
    if signed.get("identity_token_verification_status") != "verified":
        raise ReceiptV3Error("signed identity token must be verified")
    for field in ("identity_token_sha256",):
        if not _SHA256.fullmatch(str(signed.get(field))):
            raise ReceiptV3Error(f"signed_instance_identity.{field} must be sha256")
    sources = payload.get("execution_identity_measurement_sources")
    if not isinstance(sources, dict) or set(sources) != set(EXECUTION_IDENTITY_FIELDS):
        raise ReceiptV3Error(
            "execution_identity_measurement_sources must cover every identity field"
        )
    observed_env = payload["observed_environment_contract"]
    assert isinstance(observed_env, dict)
    if payload.get("environment_contract_sha256") != environment_contract_sha256(
        observed_env
    ):
        raise ReceiptV3Error(
            "environment_contract_sha256 does not match the observed environment"
        )
    start_hash = payload.get("execution_identity_sha256_at_start")
    if not _SHA256.fullmatch(str(start_hash)):
        raise ReceiptV3Error("execution_identity_sha256_at_start must be sha256")
    observed_identity = payload["observed_execution_identity"]
    assert isinstance(observed_identity, dict)
    if start_hash != execution_identity_sha256(observed_identity):
        raise ReceiptV3Error(
            "execution_identity_sha256_at_start does not match observed identity"
        )
    _validate_finish_phase(payload)


def _validate_finish_phase(payload: Mapping[str, object]) -> None:
    finished = payload.get("finished_utc")
    finish_hash = payload.get("execution_identity_sha256_at_finish")
    stable = payload.get("execution_identity_stable")
    if finished is None:
        if finish_hash is not None or stable is not None:
            raise ReceiptV3Error(
                "an unfinished receipt must not carry finish identity evidence"
            )
        return
    if not _SHA256.fullmatch(str(finish_hash)):
        raise ReceiptV3Error("execution_identity_sha256_at_finish must be sha256")
    if stable is not True:
        raise ReceiptV3Error("a finished receipt requires execution_identity_stable")
    if payload.get("environment_identity_stable") is not True:
        raise ReceiptV3Error("a finished receipt requires environment_identity_stable")
    if finish_hash != payload.get("execution_identity_sha256_at_start"):
        raise ReceiptV3Error(
            "execution_identity_stable is inconsistent with the recorded hashes"
        )


def raw_token_absent(payload: object, token: str) -> bool:
    """True when the raw token appears nowhere in the serialized receipt."""
    return token not in json.dumps(payload, sort_keys=True, default=str)


def promotion_acceptable(payload: Mapping[str, object]) -> bool:
    """Structurally complete is not the same as promotion acceptable."""
    return (
        payload.get("exit_code") == 0
        and payload.get("execution_identity_stable") is True
        and payload.get("environment_identity_stable") is True
        and payload.get("execution_identity_matches") is True
        and payload.get("environment_contract_matches") is True
    )


def measurement_sources_for(fields: Sequence[str]) -> dict[str, str]:
    return {field: MEASUREMENT_SOURCES[field] for field in fields}


def digest_of(value: object) -> str:
    return f"sha256:{hashlib.sha256(_canonical_json(value).encode('utf-8')).hexdigest()}"
