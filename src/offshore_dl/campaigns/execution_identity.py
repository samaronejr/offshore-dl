"""Fail-closed GCP execution identity for campaign manifest schema v3.

Every external interaction is injected: metadata transport, token verifier,
subprocess runner, filesystem and clock. Nothing in this module reaches the
network, a GPU or a container runtime by itself, so tests never touch
metadata.google.internal, 169.254.169.254 or any Google endpoint.

The raw instance identity token is never returned, logged, stored or embedded
in an exception. Only its sha256 and verified claims leave this module.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final, Protocol, final

METADATA_ROOT: Final = "http://metadata.google.internal/computeMetadata/v1/"
METADATA_FLAVOR_HEADER: Final = "Metadata-Flavor"
METADATA_FLAVOR_VALUE: Final = "Google"
IDENTITY_TOKEN_FORMAT: Final = "full"
GOOGLE_ISSUERS: Final = frozenset(
    {"https://accounts.google.com", "accounts.google.com"}
)
IDENTITY_CLAIM_FIELDS: Final = ("project_id", "zone", "instance_id", "instance_name")
METADATA_IDENTITY_FIELDS: Final = ("machine_type", "boot_image")
RUNTIME_IDENTITY_FIELDS: Final = (
    "accelerator_type",
    "accelerator_count",
    "compute_capability",
    "driver_version",
    "container_runtime",
    "container_runtime_version",
    "container_runtime_binary_path",
    "container_runtime_binary_sha256",
)
EXECUTION_IDENTITY_FIELDS: Final = (
    *IDENTITY_CLAIM_FIELDS,
    *METADATA_IDENTITY_FIELDS,
    *RUNTIME_IDENTITY_FIELDS,
    "technical_validator_path",
    "technical_validator_sha256",
)
MEASUREMENT_SOURCES: Final = {
    "project_id": "verified_signed_identity_token_claim",
    "zone": "verified_signed_identity_token_claim",
    "instance_id": "verified_signed_identity_token_claim",
    "instance_name": "verified_signed_identity_token_claim",
    "machine_type": "compute_engine_metadata_after_signed_core_identity_verifies",
    "boot_image": "compute_engine_metadata_after_signed_core_identity_verifies",
    "accelerator_type": "live_nvidia_smi_inventory_normalized",
    "accelerator_count": "count_of_live_nvidia_smi_gpu_rows",
    "compute_capability": "live_cuda_runtime_device_capability_query",
    "driver_version": "live_nvidia_smi_inventory_normalized",
    "container_runtime": "resolved_runtime_executable",
    "container_runtime_version": "resolved_runtime_executable_version",
    "container_runtime_binary_path": "resolved_runtime_executable_path",
    "container_runtime_binary_sha256": "sha256_of_resolved_runtime_executable",
    "technical_validator_path": "tracked_repository_path",
    "technical_validator_sha256": "sha256_of_tracked_repository_file",
}

_SHA256: Final = re.compile(r"^sha256:[0-9a-f]{64}$")
_COMPUTE_CAPABILITY: Final = re.compile(r"^\d+\.\d+$")


class ExecutionIdentityError(Exception):
    """Base class for every fail-closed execution identity failure."""


@final
class MetadataUnavailableError(ExecutionIdentityError):
    pass


@final
class MetadataContractError(ExecutionIdentityError):
    pass


@final
class IdentityTokenError(ExecutionIdentityError):
    pass


@final
class IdentityMismatchError(ExecutionIdentityError):
    pass


@final
class RuntimeProbeError(ExecutionIdentityError):
    pass


class MetadataTransport(Protocol):
    def fetch(
        self, path: str, *, headers: Mapping[str, str], timeout: float
    ) -> MetadataResponse: ...


class CommandRunner(Protocol):
    def run(self, argv: Sequence[str]) -> CommandResult: ...


class Clock(Protocol):
    def utc_now(self) -> str: ...


class TokenVerifier(Protocol):
    def __call__(self, token: str, *, audience: str) -> Mapping[str, Any]: ...


@final
@dataclass(frozen=True)
class MetadataResponse:
    status: int
    headers: Mapping[str, str]
    body: str
    final_url: str


@final
@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    )


def sha256_text(text: str) -> str:
    return f"sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def canonical_audience(
    *, campaign_id: str, attempt_id: str, manifest_sha256: str
) -> str:
    """Deterministic audience: campaign_id + attempt_id + manifest_sha256."""
    for name, value in (
        ("campaign_id", campaign_id),
        ("attempt_id", attempt_id),
        ("manifest_sha256", manifest_sha256),
    ):
        if not isinstance(value, str) or not value:
            raise ExecutionIdentityError(f"{name} must be a non-empty string")
    if not _SHA256.fullmatch(manifest_sha256):
        raise ExecutionIdentityError("manifest_sha256 must be sha256:<64-hex>")
    return f"rrv1-campaign-execution:{campaign_id}:{attempt_id}:{manifest_sha256}"


@final
class StrictMetadataClient:
    """Compute Engine metadata client that fails closed on anything unusual."""

    def __init__(
        self, transport: MetadataTransport, *, timeout: float = 5.0
    ) -> None:
        self._transport = transport
        self._timeout = timeout

    def get(self, relative_path: str) -> str:
        head = relative_path.split("?", 1)[0]
        segments = head.split("/")
        if (
            PurePosixPath(head).is_absolute()
            or any(part in {".", ".."} for part in segments)
            or "\\" in relative_path
            or "\x00" in relative_path
        ):
            raise MetadataContractError(
                f"metadata path must be relative and traversal free: {relative_path}"
            )
        url = f"{METADATA_ROOT}{relative_path}"
        try:
            response = self._transport.fetch(
                url,
                headers={METADATA_FLAVOR_HEADER: METADATA_FLAVOR_VALUE},
                timeout=self._timeout,
            )
        except Exception as error:  # noqa: BLE001 - fail closed on any transport failure
            raise MetadataUnavailableError(
                f"metadata server unavailable for {relative_path}: {type(error).__name__}"
            ) from None
        if response.final_url != url:
            raise MetadataContractError(
                "metadata response was redirected; refusing to trust it"
            )
        if response.status != 200:
            raise MetadataUnavailableError(
                f"metadata server returned status {response.status} for {relative_path}"
            )
        flavor = {k.lower(): v for k, v in response.headers.items()}.get(
            METADATA_FLAVOR_HEADER.lower()
        )
        if flavor != METADATA_FLAVOR_VALUE:
            raise MetadataContractError(
                "metadata response is missing the Metadata-Flavor: Google header"
            )
        return response.body

    def identity_token(self, audience: str) -> str:
        return self.get(
            "instance/service-accounts/default/identity"
            f"?audience={audience}&format={IDENTITY_TOKEN_FORMAT}"
        )


def verify_instance_identity(
    *,
    token: str,
    audience: str,
    verifier: TokenVerifier,
    clock: Clock,
    expected: Mapping[str, object],
) -> dict[str, object]:
    """Verify a full-format instance identity token and return safe evidence.

    The raw token never leaves this function. Failures never quote it.
    """
    if not isinstance(token, str) or not token:
        raise IdentityTokenError("identity token unavailable")
    token_sha256 = sha256_text(token)
    try:
        claims = verifier(token, audience=audience)
    except Exception as error:  # noqa: BLE001 - fail closed; never surface token text
        raise IdentityTokenError(
            f"identity token verification failed: {type(error).__name__}"
        ) from None
    if not isinstance(claims, Mapping):
        raise IdentityTokenError("identity token claims must be a mapping")

    issuer = claims.get("iss")
    if issuer not in GOOGLE_ISSUERS:
        raise IdentityTokenError("identity token issuer is not a Google issuer")
    if claims.get("aud") != audience:
        raise IdentityTokenError("identity token audience mismatch")

    engine = claims.get("google", {})
    engine = engine.get("compute_engine", {}) if isinstance(engine, Mapping) else {}
    if not isinstance(engine, Mapping) or not engine:
        raise IdentityTokenError(
            "identity token is not full format: google.compute_engine is absent"
        )

    verified: dict[str, object] = {}
    for field in IDENTITY_CLAIM_FIELDS:
        value = engine.get(field)
        if value is None:
            raise IdentityTokenError(
                f"identity token is missing google.compute_engine.{field}"
            )
        verified[field] = str(value)
        if str(expected.get(field)) != str(value):
            raise IdentityMismatchError(
                f"signed identity {field} does not match the execution contract"
            )
    return {
        "identity_token_sha256": token_sha256,
        "identity_token_audience": audience,
        "identity_token_verified_issuer": str(issuer),
        "identity_token_verified_claims": verified,
        "identity_token_verification_utc": clock.utc_now(),
        "identity_token_verification_status": "verified",
    }


def observe_metadata_identity(client: StrictMetadataClient) -> dict[str, object]:
    """Machine-type and boot-image, read only after signed identity verified."""
    machine_type = client.get("instance/machine-type").strip()
    boot_image = client.get("instance/image").strip()
    if not machine_type or not boot_image:
        raise MetadataContractError("metadata machine-type or image is empty")
    return {
        "machine_type": machine_type.rsplit("/", 1)[-1],
        "boot_image": boot_image.rsplit("/", 1)[-1],
    }


def probe_gpu_inventory(runner: CommandRunner) -> dict[str, object]:
    result = runner.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ]
    )
    if result.returncode != 0:
        raise RuntimeProbeError("nvidia-smi inventory failed")
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not rows:
        raise RuntimeProbeError("nvidia-smi reported no GPU rows")
    names: list[str] = []
    drivers: set[str] = set()
    for row in rows:
        parts = [part.strip() for part in row.split(",")]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise RuntimeProbeError("nvidia-smi row is malformed")
        names.append(normalize_accelerator_type(parts[0]))
        drivers.add(parts[1])
    if len(set(names)) != 1:
        raise RuntimeProbeError("nvidia-smi reported heterogeneous accelerators")
    if len(drivers) != 1:
        raise RuntimeProbeError("nvidia-smi reported inconsistent driver versions")
    return {
        "accelerator_type": names[0],
        "accelerator_count": len(rows),
        "driver_version": drivers.pop(),
    }


def normalize_accelerator_type(value: str) -> str:
    text = value.strip().lower()
    text = text.removeprefix("nvidia ").strip()
    return "nvidia-" + text.replace(" ", "-")


def probe_compute_capability(runner: CommandRunner) -> str:
    result = runner.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    )
    if result.returncode != 0:
        raise RuntimeProbeError("compute capability query failed")
    values = {line.strip() for line in result.stdout.splitlines() if line.strip()}
    if len(values) != 1:
        raise RuntimeProbeError("inconsistent compute capability across devices")
    capability = values.pop()
    if _COMPUTE_CAPABILITY.fullmatch(capability) is None:
        raise RuntimeProbeError(f"malformed compute capability: {capability}")
    return capability


def probe_container_runtime(
    runner: CommandRunner, *, executable_path: Path
) -> dict[str, object]:
    """Measure the actual runtime executable: path, version and binary sha256."""
    if not executable_path.is_absolute():
        raise RuntimeProbeError("container runtime path must be absolute")
    if not executable_path.is_file():
        raise RuntimeProbeError("container runtime executable is missing")
    result = runner.run([str(executable_path), "--version"])
    if result.returncode != 0:
        raise RuntimeProbeError("container runtime version query failed")
    text = result.stdout.strip() or result.stderr.strip()
    if not text:
        raise RuntimeProbeError("container runtime reported no version")
    parts = text.split()
    runtime = parts[0].lower() if parts else ""
    version = parts[-1] if parts else ""
    if not runtime or not version:
        raise RuntimeProbeError("container runtime version output is malformed")
    return {
        "container_runtime": runtime,
        "container_runtime_version": version,
        "container_runtime_binary_path": str(executable_path),
        "container_runtime_binary_sha256": sha256_file(executable_path),
    }


def probe_technical_validator(
    *, repository_root: Path, relative_path: str
) -> dict[str, object]:
    path = PurePosixPath(relative_path)
    if path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise RuntimeProbeError("technical validator path must be repository relative")
    resolved = repository_root / relative_path
    if not resolved.is_file():
        raise RuntimeProbeError("technical validator file is missing")
    return {
        "technical_validator_path": relative_path,
        "technical_validator_sha256": sha256_file(resolved),
    }


def expected_execution_identity(contract: Mapping[str, object]) -> dict[str, object]:
    """Project the immutable execution contract onto the identity field set."""
    missing = [field for field in EXECUTION_IDENTITY_FIELDS if field not in contract]
    if missing:
        raise ExecutionIdentityError(
            "execution contract is missing identity fields: " + ",".join(sorted(missing))
        )
    return {field: contract[field] for field in EXECUTION_IDENTITY_FIELDS}


def execution_identity_sha256(identity: Mapping[str, object]) -> str:
    return sha256_text(_canonical_json(dict(identity)))


def compare_execution_identity(
    expected: Mapping[str, object], observed: Mapping[str, object]
) -> list[str]:
    """Return the sorted names of every field that differs."""
    differences: list[str] = []
    for field in EXECUTION_IDENTITY_FIELDS:
        if expected.get(field) != observed.get(field):
            differences.append(field)
    return sorted(differences)


def measure_execution_identity(
    *,
    contract: Mapping[str, object],
    metadata_client: StrictMetadataClient,
    runner: CommandRunner,
    verifier: TokenVerifier,
    clock: Clock,
    repository_root: Path,
    audience: str,
) -> tuple[dict[str, object], dict[str, object]]:
    """Measure observed identity, failing closed at the first inconsistency.

    Returns (observed_identity, signed_instance_identity_evidence).
    """
    expected = expected_execution_identity(contract)
    token = metadata_client.identity_token(audience)
    signed = verify_instance_identity(
        token=token,
        audience=audience,
        verifier=verifier,
        clock=clock,
        expected=expected,
    )
    del token

    observed: dict[str, object] = {}
    claims = signed["identity_token_verified_claims"]
    assert isinstance(claims, dict)
    observed.update(claims)
    observed.update(observe_metadata_identity(metadata_client))
    observed.update(probe_gpu_inventory(runner))
    observed["compute_capability"] = probe_compute_capability(runner)
    observed.update(
        probe_container_runtime(
            runner,
            executable_path=Path(str(contract["container_runtime_binary_path"])),
        )
    )
    observed.update(
        probe_technical_validator(
            repository_root=repository_root,
            relative_path=str(contract["technical_validator_path"]),
        )
    )
    return observed, signed
