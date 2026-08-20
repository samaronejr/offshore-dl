"""Authoritative OCI-to-SIF provenance from the reviewed technical validator.

container_digest is never accepted from a CLI flag, an environment variable or
an arbitrary caller mapping. It is derived from the exact tracked validator
receipt named by execution_contract.technical_validator_path, whose file sha256
must equal execution_contract.technical_validator_sha256.

If the reviewed validator lacks a required binding this module fails closed and
names the missing field. It never invents one.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, final

VALIDATOR_GATE: Final = "gcp-sif-gpu-validation"
VALIDATOR_VERDICT: Final = "GCP_SIF_GPU_PASS"
VALIDATOR_SCHEMA_VERSION: Final = 1
REQUIRED_VALIDATOR_FIELDS: Final = (
    "gate",
    "schema_version",
    "verdict",
    "errors",
    "is_slurm_evidence",
    "promotion_allowed",
    "top_level_index_digest",
    "platform_manifest_digest",
    "config_digest",
    "sif_sha256_before",
    "sif_sha256_after",
    "sif_hash_stable",
    "runtime_name",
    "runtime_version",
    "runtime_package_sha256",
    "runtime_source_commit",
    "runtime_source_tree",
    "boot_disk_source_image",
    "acceptance_checks",
)
REQUIRED_LOCK_CHECKS: Final = (
    "in_image_verifier_lock_match",
    "source_bound_verifier_lock_match",
)
CONTRACT_CROSS_BINDINGS: Final = (
    ("container_runtime_package_sha256", "runtime_package_sha256"),
    ("container_runtime", "runtime_name"),
    ("container_runtime_version", "runtime_version"),
    ("boot_image", "boot_disk_source_image"),
)
_SHA256_PREFIXED: Final = re.compile(r"^sha256:[0-9a-f]{64}$")
_SHA256_BARE: Final = re.compile(r"^[0-9a-f]{64}$")


class ProvenanceError(Exception):
    """Fail-closed validator provenance failure."""


@final
class ProvenanceMissingFieldError(ProvenanceError):
    pass


@final
class ProvenanceBindingError(ProvenanceError):
    pass


@final
@dataclass(frozen=True)
class VerifiedProvenance:
    container_digest: str
    sif_sha256: str
    runtime_name: str
    runtime_version: str
    runtime_package_sha256: str
    runtime_source_commit: str
    runtime_source_tree: str
    boot_image: str
    validator_path: str
    validator_sha256: str


def _reject_nonfinite(value: str) -> None:
    raise ProvenanceBindingError(f"non-finite JSON constant: {value}")


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    payload: dict[str, object] = {}
    for key, value in pairs:
        if key in payload:
            raise ProvenanceBindingError(f"duplicate JSON key: {key}")
        payload[key] = value
    return payload


def strict_json_loads(text: str) -> object:
    """Reject duplicate keys, NaN/Infinity and non-object roots."""
    try:
        value = json.loads(
            text,
            parse_constant=_reject_nonfinite,
            object_pairs_hook=_object_without_duplicates,
        )
    except ProvenanceBindingError:
        raise
    except (json.JSONDecodeError, ValueError) as error:
        raise ProvenanceBindingError(
            f"technical validator is not strict JSON: {error}"
        ) from None
    if not isinstance(value, dict):
        raise ProvenanceBindingError("technical validator must be a JSON object")
    return value


def _normalize_runtime_version(value: str) -> str:
    text = value.strip().lower()
    return text.rsplit(" ", 1)[-1] if " " in text else text


def _validate_acceptance_checks(checks: object) -> dict[str, bool]:
    if not isinstance(checks, list) or not checks:
        raise ProvenanceBindingError("technical validator acceptance_checks must be a list")
    passed: dict[str, bool] = {}
    for row in checks:
        if not isinstance(row, dict):
            raise ProvenanceBindingError("each acceptance check must be an object")
        identifier = row.get("id")
        if not isinstance(identifier, str) or not identifier:
            raise ProvenanceBindingError("acceptance check id must be a non-empty string")
        if identifier in passed:
            raise ProvenanceBindingError(f"duplicate acceptance check id: {identifier}")
        outcome = row.get("passed")
        if not isinstance(outcome, bool):
            raise ProvenanceBindingError(
                f"acceptance check {identifier}.passed must be a boolean"
            )
        passed[identifier] = outcome
    return passed


def _normalize_digest(value: object, field: str) -> str:
    if isinstance(value, str):
        if _SHA256_PREFIXED.fullmatch(value):
            return value
        if _SHA256_BARE.fullmatch(value):
            return f"sha256:{value}"
    raise ProvenanceBindingError(f"{field} must be a lowercase sha256 digest")


def resolve_tracked_file(*, repository_root: Path, relative_path: str) -> Path:
    """Resolve a repository-relative path, refusing traversal and symlink escape."""
    posix = PurePosixPath(relative_path)
    segments = relative_path.split("/")
    if (
        posix.is_absolute()
        or any(part in {".", "..", ""} for part in segments)
        or "\\" in relative_path
        or "\x00" in relative_path
    ):
        raise ProvenanceBindingError(
            f"technical_validator_path must be repository relative: {relative_path}"
        )
    root = repository_root.resolve(strict=False)
    resolved = (root / relative_path).resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ProvenanceBindingError(
            "technical_validator_path escapes repository_root after resolution"
        )
    if not resolved.is_file():
        raise ProvenanceBindingError(f"technical validator file is missing: {relative_path}")
    return resolved


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def load_verified_provenance(
    *,
    repository_root: Path,
    technical_validator_path: str,
    technical_validator_sha256: str,
    observed_sif_sha256: str,
    execution_contract: Mapping[str, object] | None = None,
) -> VerifiedProvenance:
    """Load, hash-bind and semantically validate the reviewed validator receipt."""
    resolved = resolve_tracked_file(
        repository_root=repository_root, relative_path=technical_validator_path
    )
    actual = sha256_file(resolved)
    if actual != technical_validator_sha256:
        raise ProvenanceBindingError(
            "technical validator file sha256 does not match the execution contract"
        )
    try:
        text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ProvenanceBindingError(
            f"technical validator is not readable strict UTF-8: {type(error).__name__}"
        ) from None
    payload = strict_json_loads(text)
    assert isinstance(payload, Mapping)

    missing = [field for field in REQUIRED_VALIDATOR_FIELDS if field not in payload]
    if missing:
        raise ProvenanceMissingFieldError(
            "technical validator is missing required bindings: " + ",".join(sorted(missing))
        )
    if payload["gate"] != VALIDATOR_GATE:
        raise ProvenanceBindingError(
            f"technical validator gate must be {VALIDATOR_GATE}"
        )
    if payload["schema_version"] != VALIDATOR_SCHEMA_VERSION:
        raise ProvenanceBindingError("technical validator schema_version must be 1")
    if payload["verdict"] != VALIDATOR_VERDICT:
        raise ProvenanceBindingError(
            f"technical validator verdict must be {VALIDATOR_VERDICT}"
        )
    if payload["errors"] != []:
        raise ProvenanceBindingError("technical validator errors must be empty")
    if payload["is_slurm_evidence"] is not False:
        raise ProvenanceBindingError("technical validator must not be SLURM evidence")
    if payload["promotion_allowed"] is not False:
        raise ProvenanceBindingError("technical validator promotion_allowed must be false")
    if payload["sif_hash_stable"] is not True:
        raise ProvenanceBindingError("technical validator sif_hash_stable must be true")

    before = _normalize_digest(payload["sif_sha256_before"], "sif_sha256_before")
    after = _normalize_digest(payload["sif_sha256_after"], "sif_sha256_after")
    if before != after:
        raise ProvenanceBindingError("technical validator SIF hash is not stable")
    if after != observed_sif_sha256:
        raise ProvenanceBindingError(
            "observed SIF sha256 does not match the reviewed technical validator"
        )

    passed = _validate_acceptance_checks(payload["acceptance_checks"])
    for required in REQUIRED_LOCK_CHECKS:
        if required not in passed:
            raise ProvenanceMissingFieldError(
                f"technical validator is missing the GPU lock binding: {required}"
            )
        if not passed[required]:
            raise ProvenanceBindingError(
                f"technical validator GPU lock binding failed: {required}"
            )
    if not all(passed.values()):
        failed = sorted(name for name, ok in passed.items() if not ok)
        raise ProvenanceBindingError(
            "technical validator has failing acceptance checks: " + ",".join(failed)
        )

    if execution_contract is not None:
        for contract_field, validator_field in CONTRACT_CROSS_BINDINGS:
            expected = execution_contract.get(contract_field)
            actual = payload[validator_field]
            if contract_field == "container_runtime_package_sha256":
                if _normalize_digest(actual, validator_field) != str(expected):
                    raise ProvenanceBindingError(
                        "execution contract container_runtime_package_sha256 does not "
                        "match the technical validator runtime_package_sha256"
                    )
                continue
            if contract_field == "container_runtime_version":
                if _normalize_runtime_version(str(actual)) != str(expected).strip().lower():
                    raise ProvenanceBindingError(
                        "execution contract container_runtime_version does not match "
                        "the technical validator runtime_version"
                    )
                continue
            if str(actual).strip() != str(expected).strip():
                raise ProvenanceBindingError(
                    f"execution contract {contract_field} does not match the "
                    f"technical validator {validator_field}"
                )

    return VerifiedProvenance(
        container_digest=_normalize_digest(
            payload["top_level_index_digest"], "top_level_index_digest"
        ),
        sif_sha256=after,
        runtime_name=str(payload["runtime_name"]),
        runtime_version=str(payload["runtime_version"]),
        runtime_package_sha256=_normalize_digest(
            payload["runtime_package_sha256"], "runtime_package_sha256"
        ),
        runtime_source_commit=str(payload["runtime_source_commit"]),
        runtime_source_tree=str(payload["runtime_source_tree"]),
        boot_image=str(payload["boot_disk_source_image"]),
        validator_path=technical_validator_path,
        validator_sha256=actual,
    )
