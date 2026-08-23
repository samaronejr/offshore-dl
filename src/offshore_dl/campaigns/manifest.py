from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Final, TypeAlias, final
from urllib.parse import quote

from offshore_dl.training.validation_status import ValidationStatus
from offshore_dl.utils.atomic_output import atomic_write_text
from offshore_dl.utils.results import authoritative_rrv1_results_root
from offshore_dl.utils.serialization import JsonValue, make_serializable

JsonObject: TypeAlias = dict[str, JsonValue]

MANIFEST_SCHEMA_VERSION: Final = 2
MANIFEST_SCHEMA_VERSION_V2: Final = 2
MANIFEST_SCHEMA_VERSION_V3: Final = 3
SUPPORTED_MANIFEST_SCHEMA_VERSIONS: Final = frozenset(
    {MANIFEST_SCHEMA_VERSION_V2, MANIFEST_SCHEMA_VERSION_V3}
)
EXECUTION_CONTRACT_SCHEMA_VERSION: Final = 1
EXECUTION_CONTRACT_VENUE: Final = "gcp"
EXECUTION_CONTRACT_PROVIDER: Final = "google-cloud"
FAMILIES: Final = frozenset(
    {
        "3w_stage1",
        "fkmad_confirm",
        "3w_ensemble",
        "forecasting",
        "cdf",
        "canary_3w",
        "canary_fc",
        "canary_cdf",
        "smoke_3w",
        "smoke_fc",
        "smoke_cdf",
    }
)
_SMOKE_FAMILIES: Final = frozenset({"smoke_3w", "smoke_fc", "smoke_cdf"})
TASKS: Final = frozenset(
    {"classification", "forecasting", "anomaly", "hpo", "final_fit", "ensemble"}
)
WELL_MODES: Final = frozenset({"multi_well", "per_well", "na"})
EXECUTION_STATES: Final = frozenset(
    {
        "planned",
        "submitted",
        "running",
        "completed_unvalidated",
        "failed_environment",
        "failed_execution",
        "excluded_by_contract",
        "cancelled",
    }
)
VALIDATION_STATES: Final = frozenset(status.value for status in ValidationStatus)
LEGAL_EXECUTION_TRANSITIONS: Final = {
    "planned": frozenset({"submitted", "excluded_by_contract", "cancelled"}),
    "submitted": frozenset({"running", "cancelled", "failed_environment"}),
    "running": frozenset(
        {
            "completed_unvalidated",
            "failed_environment",
            "failed_execution",
            "cancelled",
        }
    ),
}
LEGAL_VALIDATION_TRANSITIONS: Final = {
    ValidationStatus.WAITING.value: frozenset({ValidationStatus.INCOMPLETE.value}),
    ValidationStatus.INCOMPLETE.value: frozenset(
        {ValidationStatus.COMPLETE.value, ValidationStatus.INVALID.value}
    ),
}
_EXECUTION_TERMINAL_FAILURES: Final = frozenset(
    {
        "failed_environment",
        "failed_execution",
        "excluded_by_contract",
        "cancelled",
    }
)
_RETRYABLE_EXECUTION_STATES: Final = frozenset(
    {"failed_environment", "failed_execution"}
)
_CAMPAIGN_ID = re.compile(
    r"^rrv1-(?:3w_stage1|fkmad_confirm|3w_ensemble|forecasting|cdf|"
    r"canary_3w|canary_fc|canary_cdf|smoke_3w|smoke_fc|smoke_cdf)-"
    r"\d{8}T\d{6}Z$"
)
_UTC_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_HEADER_FIELDS: Final = frozenset(
    {
        "manifest_schema_version",
        "campaign_id",
        "family",
        "source_commit",
        "repository_tree_hash",
        "created_utc",
        "created_by",
        "results_root",
        "dataset_fingerprints",
        "notes",
        "controller_id",
        "campaign_revision",
        "supersedes_campaign_id",
        "revision_reason",
        "environment_contract",
        "environment_contract_sha256",
    }
)
_ENVIRONMENT_FIELDS: Final = frozenset(
    {"container_digest", "sif_sha256", "pip_freeze_sha256"}
)
_V3_HEADER_EXTRA_FIELDS: Final = frozenset(
    {"execution_contract", "execution_contract_sha256"}
)
_SMOKE_HEADER_FIELDS: Final = frozenset(
    {"smoke_policy", "effective", "m4_authorized", "promotion_allowed"}
)
_SMOKE_POLICY_FIELDS: Final = frozenset(
    {
        "functional_smoke_test_only",
        "claim_grade",
        "timeout_seconds",
        "max_attempts",
    }
)
_SMOKE_BUDGET_COMMON_FIELDS: Final = frozenset(
    {"sample_cap", "slice_fingerprint"}
)
_SMOKE_BUDGET_ESTIMATOR_FIELDS: Final = frozenset(
    {"estimator_cap", "estimator_max_depth", "estimator_n_jobs"}
)
_SMOKE_BUDGET_NEURAL_FIELDS: Final = frozenset(
    {"max_epochs", "max_batches_per_epoch"}
)
_SMOKE_CELL_COUNTS: Final = {"smoke_fc": 3, "smoke_3w": 2, "smoke_cdf": 1}
_HEADER_FIELDS_V3: Final = (
    _HEADER_FIELDS | _V3_HEADER_EXTRA_FIELDS | _SMOKE_HEADER_FIELDS
)
_EXECUTION_CONTRACT_FIELDS: Final = frozenset(
    {
        "execution_contract_schema_version",
        "venue",
        "provider",
        "project_id",
        "zone",
        "instance_name",
        "instance_id",
        "machine_type",
        "accelerator_type",
        "accelerator_count",
        "compute_capability",
        "boot_image",
        "driver_version",
        "container_runtime",
        "container_runtime_version",
        "container_runtime_binary_path",
        "container_runtime_binary_sha256",
        "container_runtime_package_sha256",
        "environment_contract_sha256",
        "technical_validator_path",
        "technical_validator_sha256",
    }
)
_EXECUTION_CONTRACT_REQUIRED_STRINGS: Final = (
    "project_id",
    "zone",
    "instance_name",
    "instance_id",
    "machine_type",
    "accelerator_type",
    "compute_capability",
    "boot_image",
    "driver_version",
    "container_runtime",
    "container_runtime_version",
)
_EXECUTION_CONTRACT_SHA256_FIELDS: Final = (
    "container_runtime_binary_sha256",
    "container_runtime_package_sha256",
    "environment_contract_sha256",
    "technical_validator_sha256",
)
_CELL_INPUT_FIELDS: Final = frozenset(
    {
        "source_commit",
        "repository_tree_hash",
        "dataset",
        "dataset_fingerprint",
        "model",
        "task",
        "horizon",
        "well_mode",
        "selected_well",
        "selected_well_token",
        "seed",
        "param_identity",
        "preprocessing_profile",
        "config_hash",
        "artifact_relpath",
        "validator",
        "smoke_budget",
    }
)
_OPTIONAL_CELL_INPUT_FIELDS: Final = frozenset(
    {"source_commit", "repository_tree_hash"}
)
_SMOKE_CELL_INPUT_FIELDS: Final = frozenset({"smoke_budget"})
_PLAN_CELL_FIELDS: Final = frozenset({"cell_id", *_CELL_INPUT_FIELDS})
_SHARED_AUTHORITY_NAMES: Final = frozenset(
    {
        "manifest.json",
        "events.jsonl",
        "state.json",
        "controller.json",
        ".controller.lock",
    }
)


class CampaignManifestError(Exception):
    pass


class SchemaValidationError(CampaignManifestError):
    pass


@final
class UnsupportedManifestVenueError(SchemaValidationError):
    """A schema-v3 execution contract declared a venue other than gcp.

    Subclasses SchemaValidationError so existing load/create error boundaries,
    which wrap schema failures into ManifestIntegrityError, keep working.
    """


@final
class ManifestSchemaNotActiveError(CampaignManifestError):
    """A structurally valid manifest schema is not yet wired for execution.

    Schema 3 validates but cannot yield an execution authority until receipt
    schema v3, expected/observed identities, worker receipt rules, transition
    contract checks and two-phase execution stability are integrated.
    """


@final
class ManifestImmutableError(CampaignManifestError):
    pass


@final
class ManifestIntegrityError(CampaignManifestError):
    pass


@final
class LedgerIntegrityError(CampaignManifestError):
    pass


@final
class IllegalTransitionError(CampaignManifestError):
    pass


@final
class UnknownJobError(CampaignManifestError):
    pass


@final
class ValidationReceiptError(CampaignManifestError):
    pass


@final
class ControllerLeaseError(CampaignManifestError):
    pass


@final
class CampaignRevisionRequired(CampaignManifestError):
    pass


@final
class WorkerPathError(CampaignManifestError):
    pass


@final
class FreezeError(CampaignManifestError):
    __slots__ = ("offending_cells",)

    offending_cells: tuple[str, ...]

    def __init__(self, offending_cells: Sequence[str]) -> None:
        self.offending_cells = tuple(offending_cells)
        super().__init__(
            f"campaign has non-terminal cells: {','.join(self.offending_cells)}"
        )


@final
class CommittedTransitionError(CampaignManifestError):
    __slots__ = ("attempt_id", "target")

    attempt_id: str
    target: str

    def __init__(self, attempt_id: str, target: str) -> None:
        self.attempt_id = attempt_id
        self.target = target
        super().__init__(
            f"event committed for {attempt_id} -> {target}; derived state refresh failed"
        )


def _canonical_json(value: object) -> str:
    serializable = make_serializable(value)
    return json.dumps(
        serializable,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _object_without_duplicates(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
    payload: JsonObject = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"duplicate JSON key: {key}")
        payload[key] = value
    return payload


def _strict_json_loads(text: str, context: str) -> JsonValue:
    try:
        value: JsonValue = json.loads(
            text,
            parse_constant=_reject_nonfinite,
            object_pairs_hook=_object_without_duplicates,
        )
    except (json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{context} is not strict JSON: {error}") from error
    return value


def _is_canonical_document(text: str, value: object) -> bool:
    canonical = _canonical_json(value)
    return text == canonical or text == f"{canonical}\n"


def _sha256_text(text: str) -> str:
    return f"sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _is_smoke_family(value: object) -> bool:
    return isinstance(value, str) and value in _SMOKE_FAMILIES


def _as_object(value: object, field: str) -> JsonObject:
    serializable = make_serializable(value)
    if not isinstance(serializable, dict):
        raise SchemaValidationError(f"{field} must be a JSON object")
    return serializable


def _require_string(value: JsonValue, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise SchemaValidationError(f"{field} must be a non-empty string")
    return value


def _require_bounded_int(value: JsonValue, field: str, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise SchemaValidationError(
            f"{field} must be an integer from {minimum} through {maximum}"
        )
    return value


def _path_component(value: JsonValue, field: str) -> str:
    text = _require_string(value, field)
    if text in {".", ".."} or "/" in text or "\\" in text or "\x00" in text:
        raise SchemaValidationError(f"{field} is not a safe path component")
    return text


def _optional_component(value: JsonValue, field: str) -> str:
    return "na" if value is None else _path_component(str(value), field)


def _validate_relative_path(value: JsonValue, field: str) -> str:
    text = _require_string(value, field)
    path = PurePosixPath(text)
    if (
        path.is_absolute()
        or ".." in path.parts
        or "." in path.parts
        or text.startswith("~")
        or "\\" in text
        or "\x00" in text
    ):
        raise SchemaValidationError(f"{field} must be a traversal-free relative path")
    return text


def _validate_repository_relative_path(value: JsonValue, field: str) -> str:
    """Stricter relative-path rule used only by manifest schema v3.

    PurePosixPath silently collapses "." components, so "./x" and "a/./b" pass
    _validate_relative_path. Schema v3 requires literally no "." or ".." segment.
    The schema-v2 helper is deliberately left untouched so historical
    artifact_relpath normalization and error boundaries do not change.
    """
    text = _validate_relative_path(value, field)
    if any(part in {".", ""} or part == ".." for part in text.split("/")):
        raise SchemaValidationError(f"{field} must be a traversal-free relative path")
    return text


def _validate_absolute_posix_path(value: JsonValue, field: str) -> str:
    text = _require_string(value, field)
    if "\\" in text or "\x00" in text or text.startswith("~"):
        raise SchemaValidationError(f"{field} must be a safe absolute POSIX path")
    path = PurePosixPath(text)
    if not path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise SchemaValidationError(f"{field} must be a safe absolute POSIX path")
    if str(path) != text:
        raise SchemaValidationError(f"{field} must be a normalized absolute POSIX path")
    return text


def _taskf_smoke_campaign_id(header: Mapping[str, object]) -> str | None:
    campaign_id = header.get("campaign_id")
    if (
        header.get("manifest_schema_version") == MANIFEST_SCHEMA_VERSION_V3
        and _is_smoke_family(header.get("family"))
        and isinstance(campaign_id, str)
    ):
        return campaign_id
    return None


def _validate_results_root(
    value: JsonValue,
    *,
    taskf_smoke_campaign_id: str | None = None,
) -> str:
    text = _require_string(value, "results_root")
    try:
        return str(
            authoritative_rrv1_results_root(
                text,
                taskf_smoke_campaign_id=taskf_smoke_campaign_id,
            )
        )
    except ValueError as error:
        raise SchemaValidationError(f"results_root: {error}") from error


def _validate_environment_contract(value: object) -> JsonObject:
    contract = _as_object(value, "environment_contract")
    if contract.keys() != _ENVIRONMENT_FIELDS:
        missing = _ENVIRONMENT_FIELDS - contract.keys()
        additional = contract.keys() - _ENVIRONMENT_FIELDS
        if missing:
            raise SchemaValidationError(
                f"environment_contract missing fields: {','.join(sorted(missing))}"
            )
        raise SchemaValidationError(
            "environment_contract has additional fields: "
            + ",".join(sorted(additional))
        )
    for field, item in contract.items():
        if item is not None and (not isinstance(item, str) or not item):
            raise SchemaValidationError(
                f"environment_contract.{field} must be null or a non-empty string"
            )
    pip_freeze = contract["pip_freeze_sha256"]
    if pip_freeze is not None and not _is_sha256(pip_freeze):
        raise SchemaValidationError(
            "environment_contract.pip_freeze_sha256 must be null or sha256:<64-hex>"
        )
    return contract


def _environment_contract_hash(contract: Mapping[str, object]) -> str:
    return _sha256_text(_canonical_json(contract))


def _normalize_reason(reason: Mapping[str, object]) -> JsonObject:
    payload = _as_object(reason, "reason")
    additional = payload.keys() - {
        "code",
        "text",
        "slurm_job_id",
        "prior_attempt_id",
    }
    if additional:
        raise SchemaValidationError(
            f"reason has additional fields: {','.join(sorted(additional))}"
        )
    _require_string(payload.get("code"), "reason.code")
    if not isinstance(payload.get("text"), str):
        raise SchemaValidationError("reason.text must be a string")
    for field in ("slurm_job_id", "prior_attempt_id"):
        item = payload.get(field)
        if item is not None and (not isinstance(item, str) or not item):
            raise SchemaValidationError(f"reason.{field} must be null or a string")
    return payload


def _validate_reason_for_execution(target: str, reason: JsonObject) -> None:
    code = _require_string(reason.get("code"), "reason.code")
    valid = True
    if target == "failed_environment":
        valid = code.startswith("environment(") and code.endswith(")")
    elif target == "failed_execution":
        valid = code in {"oom", "timeout", "orphaned"} or (
            code.startswith("execution_error(") and code.endswith(")")
        )
    elif target == "excluded_by_contract":
        valid = code in {
            "model_unavailable",
            "insufficient_series",
            "preprocessing_contract",
        }
    elif target == "cancelled":
        valid = code == "cancelled"
    if not valid:
        raise SchemaValidationError(f"reason.code {code!r} is invalid for {target}")


def _validate_reason_for_validation(target: str, reason: JsonObject) -> None:
    code = _require_string(reason.get("code"), "reason.code")
    if target == ValidationStatus.COMPLETE.value:
        valid = code == "validator_accept"
    elif target == ValidationStatus.INVALID.value:
        valid = code.startswith("validator_reject(") and code.endswith(")")
    else:
        valid = code in {"execution_finished", "execution_terminated"}
    if not valid:
        raise SchemaValidationError(f"reason.code {code!r} is invalid for {target}")


def _write_immutable_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            _ = stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise ManifestImmutableError(f"manifest already exists: {path}") from error
        directory_descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _create_events_file(path: Path) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _validate_execution_contract(
    value: object,
    *,
    environment_contract: Mapping[str, object],
    environment_contract_sha256: object,
) -> JsonObject:
    contract = _as_object(value, "execution_contract")
    if contract.keys() != _EXECUTION_CONTRACT_FIELDS:
        missing = _EXECUTION_CONTRACT_FIELDS - contract.keys()
        additional = contract.keys() - _EXECUTION_CONTRACT_FIELDS
        if missing:
            raise SchemaValidationError(
                f"execution_contract missing fields: {','.join(sorted(missing))}"
            )
        raise SchemaValidationError(
            "execution_contract has additional fields: " + ",".join(sorted(additional))
        )
    schema_version = contract["execution_contract_schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != EXECUTION_CONTRACT_SCHEMA_VERSION
    ):
        raise SchemaValidationError("execution_contract_schema_version must be 1")
    venue = contract["venue"]
    if venue != EXECUTION_CONTRACT_VENUE:
        raise UnsupportedManifestVenueError(
            "execution_contract.venue must be gcp for manifest schema 3; "
            f"got {venue!r}"
        )
    if contract["provider"] != EXECUTION_CONTRACT_PROVIDER:
        raise SchemaValidationError("execution_contract.provider must be google-cloud")
    accelerator_count = contract["accelerator_count"]
    if (
        isinstance(accelerator_count, bool)
        or not isinstance(accelerator_count, int)
        or accelerator_count < 1
    ):
        raise SchemaValidationError(
            "execution_contract.accelerator_count must be a positive integer"
        )
    for field in _EXECUTION_CONTRACT_REQUIRED_STRINGS:
        _require_string(contract[field], f"execution_contract.{field}")
    for field in _EXECUTION_CONTRACT_SHA256_FIELDS:
        if not _is_sha256(contract[field]):
            raise SchemaValidationError(
                f"execution_contract.{field} must be sha256:<64-hex>"
            )
    _validate_absolute_posix_path(
        contract["container_runtime_binary_path"],
        "execution_contract.container_runtime_binary_path",
    )
    _validate_repository_relative_path(
        contract["technical_validator_path"],
        "execution_contract.technical_validator_path",
    )
    if contract["environment_contract_sha256"] != environment_contract_sha256:
        raise SchemaValidationError(
            "execution_contract.environment_contract_sha256 does not match the header"
        )
    if contract["environment_contract_sha256"] != _environment_contract_hash(
        environment_contract
    ):
        raise SchemaValidationError(
            "execution_contract.environment_contract_sha256 does not match contract"
        )
    return contract


def _validate_header(header: Mapping[str, object]) -> JsonObject:
    """Dispatch header validation on the declared manifest schema version.

    A header without manifest_schema_version falls through to the schema-v2
    validator so the historical missing-field error is preserved exactly.
    """
    payload = _as_object(header, "header")
    if "manifest_schema_version" in payload:
        version = payload["manifest_schema_version"]
        if isinstance(version, bool) or not isinstance(version, int):
            raise SchemaValidationError("manifest_schema_version must be an integer")
        if version not in SUPPORTED_MANIFEST_SCHEMA_VERSIONS:
            raise SchemaValidationError(
                "manifest_schema_version must be one of "
                + ",".join(str(item) for item in sorted(SUPPORTED_MANIFEST_SCHEMA_VERSIONS))
            )
        if version == MANIFEST_SCHEMA_VERSION_V3:
            return _validate_header_v3(payload)
    return _validate_header_v2(payload)


SUPPORTED_SCHEMA_V3_EXECUTION_CORE_VERSION: Final = 1


def _schema_v3_integration_available() -> bool:
    """Schema 3 activates only for an exact, complete production execution core.

    Only package modules under offshore_dl.campaigns are inspected, so the
    capability is reachable from an installed package and from a standalone
    script alike. scripts.ci is never imported here.
    """
    try:
        from offshore_dl.campaigns import execution_identity, execution_provenance
        from offshore_dl.campaigns import receipt_emitter_v3 as emitter
        from offshore_dl.campaigns.receipt_v3 import (
            SCHEMA_V3_EXECUTION_CORE_VERSION,
            validate_v3_sections,
        )
    except ImportError:
        return False
    if SCHEMA_V3_EXECUTION_CORE_VERSION != SUPPORTED_SCHEMA_V3_EXECUTION_CORE_VERSION:
        return False
    capability = getattr(emitter, "SCHEMA_V3_CAPABILITY", None)
    if capability is None or capability.core_version != (
        SUPPORTED_SCHEMA_V3_EXECUTION_CORE_VERSION
    ):
        return False
    if not callable(validate_v3_sections):
        return False
    for module, names in (
        (
            execution_identity,
            (
                "HttpMetadataTransport",
                "GoogleTokenVerifier",
                "SubprocessCommandRunner",
                "SystemClock",
                "StrictMetadataClient",
                "measure_execution_identity",
            ),
        ),
        (execution_provenance, ("load_verified_provenance", "strict_json_loads")),
        (
            emitter,
            (capability.start, capability.finish, *capability.adapters, "self_check"),
        ),
    ):
        if not all(callable(getattr(module, name, None)) for name in names):
            return False
    return True


def _assert_manifest_schema_active(header: Mapping[str, object]) -> None:
    """Fail closed when a structurally valid schema has no execution integration.

    Schema 3 validates but must not yield an execution authority until PR D2
    integrates receipt schema v3, expected/observed identities, worker receipt
    rules, transition contract checks and two-phase execution stability.
    """
    version = header.get("manifest_schema_version")
    if version == MANIFEST_SCHEMA_VERSION_V3 and not _schema_v3_integration_available():
        raise ManifestSchemaNotActiveError(
            "manifest schema 3 is structurally supported but execution "
            "integration is not active; campaign execution remains schema 2"
        )


def validate_manifest_header(header: Mapping[str, object]) -> JsonObject:
    """Validate a manifest header without constructing an execution authority.

    This is the pure validation entrypoint. It never creates, loads, writes or
    activates a campaign, so it cannot be used to bypass the schema-3
    activation block enforced by CampaignManifest.create and .load.
    """
    return _validate_header(header)


def _validate_header_field_set(payload: JsonObject, fields: frozenset[str]) -> None:
    missing = fields - payload.keys()
    additional = payload.keys() - fields
    if missing:
        raise SchemaValidationError(f"header missing fields: {','.join(sorted(missing))}")
    if additional:
        raise SchemaValidationError(
            f"header has additional fields: {','.join(sorted(additional))}"
        )


def _validate_smoke_policy(value: JsonValue) -> JsonObject:
    policy = _as_object(value, "smoke_policy")
    missing = _SMOKE_POLICY_FIELDS - policy.keys()
    additional = policy.keys() - _SMOKE_POLICY_FIELDS
    if missing:
        raise SchemaValidationError(
            f"smoke_policy missing fields: {','.join(sorted(missing))}"
        )
    if additional:
        raise SchemaValidationError(
            f"smoke_policy has additional fields: {','.join(sorted(additional))}"
        )
    if policy["functional_smoke_test_only"] is not True:
        raise SchemaValidationError("smoke_policy.functional_smoke_test_only must be true")
    if policy["claim_grade"] is not False:
        raise SchemaValidationError("smoke_policy.claim_grade must be false")
    _require_bounded_int(
        policy["timeout_seconds"], "smoke_policy.timeout_seconds", 1, 300
    )
    _require_bounded_int(policy["max_attempts"], "smoke_policy.max_attempts", 1, 1)
    return policy


def _validate_header_v2(payload: JsonObject) -> JsonObject:
    _validate_header_field_set(payload, _HEADER_FIELDS)
    if payload["manifest_schema_version"] != MANIFEST_SCHEMA_VERSION_V2:
        raise SchemaValidationError("manifest_schema_version must be 2")
    payload = _validate_common_header_fields(payload)
    if _is_smoke_family(payload["family"]):
        raise SchemaValidationError("smoke families require manifest schema 3")
    return payload


def _validate_header_v3(payload: JsonObject) -> JsonObject:
    if _is_smoke_family(payload.get("family")):
        header_fields = _HEADER_FIELDS_V3
    else:
        header_fields = _HEADER_FIELDS_V3 - _SMOKE_HEADER_FIELDS
    _validate_header_field_set(payload, header_fields)
    if payload["manifest_schema_version"] != MANIFEST_SCHEMA_VERSION_V3:
        raise SchemaValidationError("manifest_schema_version must be 3")
    payload = _validate_common_header_fields(payload)
    if _is_smoke_family(payload["family"]):
        payload["smoke_policy"] = _validate_smoke_policy(payload["smoke_policy"])
        for field in ("effective", "m4_authorized", "promotion_allowed"):
            if payload[field] is not False:
                raise SchemaValidationError(f"{field} must be false for smoke families")
    contract = _validate_execution_contract(
        payload["execution_contract"],
        environment_contract=_as_object(
            payload["environment_contract"], "environment_contract"
        ),
        environment_contract_sha256=payload["environment_contract_sha256"],
    )
    if payload["execution_contract_sha256"] != _sha256_text(_canonical_json(contract)):
        raise SchemaValidationError(
            "execution_contract_sha256 does not match execution_contract"
        )
    payload["execution_contract"] = contract
    return payload


def _validate_common_header_fields(payload: JsonObject) -> JsonObject:
    campaign_id = _require_string(payload["campaign_id"], "campaign_id")
    if not _CAMPAIGN_ID.fullmatch(campaign_id):
        raise SchemaValidationError("campaign_id must match rrv1-<family>-<UTCstamp>")
    family = _require_string(payload["family"], "family")
    if family not in FAMILIES or not campaign_id.startswith(f"rrv1-{family}-"):
        raise SchemaValidationError("campaign_id family must match family")
    for field in (
        "source_commit",
        "repository_tree_hash",
        "created_utc",
        "created_by",
        "controller_id",
    ):
        _require_string(payload[field], field)
    created_utc = str(payload["created_utc"])
    if _UTC_TIMESTAMP.fullmatch(created_utc) is None:
        raise SchemaValidationError("created_utc must be a second-precision UTC timestamp")
    payload["results_root"] = _validate_results_root(
        payload["results_root"],
        taskf_smoke_campaign_id=_taskf_smoke_campaign_id(payload),
    )
    fingerprints = payload["dataset_fingerprints"]
    if not isinstance(fingerprints, dict):
        raise SchemaValidationError("dataset_fingerprints must be a JSON object")
    for dataset, fingerprint in fingerprints.items():
        _path_component(dataset, "dataset_fingerprints key")
        _require_string(fingerprint, f"dataset_fingerprints.{dataset}")
    if not isinstance(payload["notes"], str):
        raise SchemaValidationError("notes must be a string")
    revision = payload["campaign_revision"]
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        raise SchemaValidationError("campaign_revision must be a positive integer")
    supersedes = payload["supersedes_campaign_id"]
    revision_reason = payload["revision_reason"]
    if revision == 1:
        if supersedes is not None or revision_reason is not None:
            raise SchemaValidationError(
                "campaign revision 1 cannot supersede another campaign"
            )
    else:
        if not isinstance(supersedes, str) or not _CAMPAIGN_ID.fullmatch(supersedes):
            raise SchemaValidationError(
                "campaign revisions after 1 require supersedes_campaign_id"
            )
        _require_string(revision_reason, "revision_reason")
    contract = _validate_environment_contract(payload["environment_contract"])
    contract_hash = payload["environment_contract_sha256"]
    if contract_hash != _environment_contract_hash(contract):
        raise SchemaValidationError("environment_contract_sha256 does not match contract")
    payload["environment_contract"] = contract
    return payload


def _cell_input_fields(header: Mapping[str, object]) -> frozenset[str]:
    if _is_smoke_family(header.get("family")):
        return _CELL_INPUT_FIELDS
    return _CELL_INPUT_FIELDS - _SMOKE_CELL_INPUT_FIELDS


def _validate_smoke_budget(value: JsonValue, model: str) -> JsonObject:
    budget = _as_object(value, "smoke_budget")
    branch_fields = (
        _SMOKE_BUDGET_ESTIMATOR_FIELDS
        if model == "random_forest"
        else _SMOKE_BUDGET_NEURAL_FIELDS
    )
    expected_fields = _SMOKE_BUDGET_COMMON_FIELDS | branch_fields
    missing = expected_fields - budget.keys()
    additional = budget.keys() - expected_fields
    if missing:
        raise SchemaValidationError(
            f"smoke_budget missing fields: {','.join(sorted(missing))}"
        )
    if additional:
        raise SchemaValidationError(
            f"smoke_budget has additional fields: {','.join(sorted(additional))}"
        )
    _require_bounded_int(budget["sample_cap"], "smoke_budget.sample_cap", 1, 100)
    if not _is_sha256(budget["slice_fingerprint"]):
        raise SchemaValidationError(
            "smoke_budget.slice_fingerprint must be sha256:<64-hex>"
        )
    if model == "random_forest":
        _require_bounded_int(
            budget["estimator_cap"], "smoke_budget.estimator_cap", 1, 20
        )
        _require_bounded_int(
            budget["estimator_max_depth"],
            "smoke_budget.estimator_max_depth",
            1,
            8,
        )
        _require_bounded_int(
            budget["estimator_n_jobs"], "smoke_budget.estimator_n_jobs", 1, 1
        )
    else:
        _require_bounded_int(
            budget["max_epochs"], "smoke_budget.max_epochs", 1, 3
        )
        _require_bounded_int(
            budget["max_batches_per_epoch"],
            "smoke_budget.max_batches_per_epoch",
            1,
            2,
        )
    return budget


def _validate_smoke_cell_count(
    header: Mapping[str, object], cells: Sequence[object]
) -> None:
    family = header.get("family")
    if not isinstance(family, str) or family not in _SMOKE_CELL_COUNTS:
        return
    expected = _SMOKE_CELL_COUNTS[family]
    if len(cells) != expected:
        raise SchemaValidationError(
            f"{family} must contain exactly {expected} manifest cells"
        )


def _build_cell(header: JsonObject, raw_cell: Mapping[str, object]) -> JsonObject:
    cell = _as_object(raw_cell, "cell")
    input_fields = _cell_input_fields(header)
    required_fields = input_fields - _OPTIONAL_CELL_INPUT_FIELDS
    missing = required_fields - cell.keys()
    additional = cell.keys() - input_fields
    if missing:
        raise SchemaValidationError(f"cell missing fields: {','.join(sorted(missing))}")
    if additional:
        raise SchemaValidationError(
            f"cell has additional fields: {','.join(sorted(additional))}"
        )
    dataset = _path_component(cell["dataset"], "dataset")
    model = _path_component(cell["model"], "model")
    task = _path_component(cell["task"], "task")
    if task not in TASKS:
        raise SchemaValidationError(f"unknown task: {task}")
    well_mode = _path_component(cell["well_mode"], "well_mode")
    if well_mode not in WELL_MODES:
        raise SchemaValidationError(f"unknown well_mode: {well_mode}")
    selected_well = cell["selected_well"]
    selected_well_token = cell["selected_well_token"]
    if well_mode == "per_well":
        raw_well = _require_string(selected_well, "selected_well")
        token = _path_component(selected_well_token, "selected_well_token")
        if token != quote(raw_well, safe=""):
            raise SchemaValidationError(
                "selected_well_token must be the canonical percent encoding of selected_well"
            )
    elif selected_well is not None or selected_well_token is not None:
        raise SchemaValidationError(
            "selected_well and selected_well_token are only valid for per_well cells"
        )
    dataset_fingerprint = _require_string(
        cell["dataset_fingerprint"], "dataset_fingerprint"
    )
    fingerprints = header["dataset_fingerprints"]
    if not isinstance(fingerprints, dict) or fingerprints.get(dataset) != dataset_fingerprint:
        raise SchemaValidationError("cell dataset_fingerprint must match campaign header")
    source_commit = cell.get("source_commit", header["source_commit"])
    tree_hash = cell.get("repository_tree_hash", header["repository_tree_hash"])
    if source_commit != header["source_commit"]:
        raise SchemaValidationError("cell source_commit must match campaign header")
    if tree_hash != header["repository_tree_hash"]:
        raise SchemaValidationError("cell repository_tree_hash must match campaign header")
    campaign_id = _require_string(header["campaign_id"], "campaign_id")
    cell_id = "/".join(
        (
            campaign_id,
            dataset,
            model,
            task,
            _optional_component(cell["horizon"], "horizon"),
            well_mode,
            _optional_component(selected_well_token, "selected_well_token"),
            _optional_component(cell["seed"], "seed"),
        )
    )
    built: JsonObject = {
        "cell_id": cell_id,
        "source_commit": _require_string(source_commit, "source_commit"),
        "repository_tree_hash": _require_string(
            tree_hash, "repository_tree_hash"
        ),
        "dataset": dataset,
        "dataset_fingerprint": dataset_fingerprint,
        "model": model,
        "task": task,
        "horizon": cell["horizon"],
        "well_mode": well_mode,
        "selected_well": selected_well,
        "selected_well_token": selected_well_token,
        "seed": cell["seed"],
        "param_identity": _require_string(cell["param_identity"], "param_identity"),
        "preprocessing_profile": _require_string(
            cell["preprocessing_profile"], "preprocessing_profile"
        ),
        "config_hash": _require_string(cell["config_hash"], "config_hash"),
        "artifact_relpath": _validate_relative_path(
            cell["artifact_relpath"], "artifact_relpath"
        ),
        "validator": _require_string(cell["validator"], "validator"),
    }
    if _is_smoke_family(header["family"]):
        built["smoke_budget"] = _validate_smoke_budget(cell["smoke_budget"], model)
    return built


def _validate_manifest_cells(header: JsonObject, cells: object) -> list[JsonObject]:
    if not isinstance(cells, list) or not cells:
        raise SchemaValidationError("manifest cells must be a non-empty list")
    plan_cell_fields = (
        _PLAN_CELL_FIELDS
        if _is_smoke_family(header["family"])
        else _PLAN_CELL_FIELDS - _SMOKE_CELL_INPUT_FIELDS
    )
    validated: list[JsonObject] = []
    for index, row in enumerate(cells):
        if not isinstance(row, dict) or row.keys() != plan_cell_fields:
            raise SchemaValidationError(f"manifest cell {index} has an invalid shape")
        rebuilt = _build_cell(
            header,
            {field: row.get(field) for field in _cell_input_fields(header)},
        )
        if row != rebuilt:
            raise SchemaValidationError(
                f"manifest cell {index} does not match its deterministic plan row"
            )
        validated.append(row)
    _validate_smoke_cell_count(header, validated)
    cell_ids = [str(row["cell_id"]) for row in validated]
    if cell_ids != sorted(cell_ids) or len(cell_ids) != len(set(cell_ids)):
        raise SchemaValidationError("manifest cells must be uniquely sorted by cell_id")
    return validated


def _attempt_layout(cell: Mapping[str, object], attempt_number: int) -> JsonObject:
    cell_id = _require_string(make_serializable(cell.get("cell_id")), "cell_id")
    parts = PurePosixPath(cell_id).parts
    if len(parts) != 8:
        raise SchemaValidationError("cell_id has an invalid shape")
    attempt_id = f"{cell_id}/attempt-{attempt_number}"
    attempt_root = PurePosixPath("attempts", *parts[1:], f"attempt-{attempt_number}")
    artifact_relpath = _validate_relative_path(
        make_serializable(cell.get("artifact_relpath")), "artifact_relpath"
    )
    artifact_path = attempt_root / "artifacts" / artifact_relpath
    return {
        "cell_id": cell_id,
        "attempt_id": attempt_id,
        "attempt_number": attempt_number,
        "attempt_root": str(attempt_root),
        "artifact_path": str(artifact_path),
        "execution_receipt_path": str(attempt_root / "receipts" / "execution.json"),
        "validator_receipt_path": str(attempt_root / "receipts" / "validator.json"),
    }


@final
class ControllerLease:
    __slots__ = ("_authority", "_descriptor", "active", "controller_id", "epoch")

    def __init__(
        self,
        authority: CampaignManifest,
        descriptor: int,
        controller_id: str,
        epoch: int,
    ) -> None:
        self._authority = authority
        self._descriptor = descriptor
        self.controller_id = controller_id
        self.epoch = epoch
        self.active = True

    def __enter__(self) -> ControllerLease:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()

    def release(self) -> None:
        if not self.active:
            return
        self.active = False
        fcntl.flock(self._descriptor, fcntl.LOCK_UN)
        os.close(self._descriptor)


@final
class AttemptWriter:
    __slots__ = (
        "_attempt",
        "_authority",
        "_manifest_hash",
        "artifact_path",
        "attempt_root",
        "execution_receipt_path",
        "results_root",
        "validator_receipt_path",
    )

    def __init__(
        self,
        authority: CampaignManifest,
        attempt: JsonObject,
        results_root: str | Path,
    ) -> None:
        configured_root = Path(results_root)
        manifest_text = str(authority.results_root)
        manifest = authority.manifest()
        header = manifest.get("header")
        if not isinstance(header, dict):
            raise ManifestIntegrityError("manifest header must be an object")
        try:
            configured_root = authoritative_rrv1_results_root(
                results_root,
                manifest_root=manifest_text,
                taskf_smoke_campaign_id=_taskf_smoke_campaign_id(header),
            )
        except ValueError as error:
            raise WorkerPathError(str(error)) from error
        self._authority = authority
        self._attempt = attempt
        self._manifest_hash = authority.content_hash
        self.results_root = configured_root
        self.attempt_root = configured_root / str(attempt["attempt_root"])
        self.artifact_path = configured_root / str(attempt["artifact_path"])
        self.execution_receipt_path = configured_root / str(
            attempt["execution_receipt_path"]
        )
        self.validator_receipt_path = configured_root / str(
            attempt["validator_receipt_path"]
        )
        for path in (
            self.artifact_path,
            self.execution_receipt_path,
            self.validator_receipt_path,
        ):
            self._require_contained(path)

    def _assert_manifest(self) -> None:
        if self._authority.content_hash != self._manifest_hash:
            raise ManifestIntegrityError("manifest changed after worker capability creation")

    def _require_contained(self, path: Path) -> Path:
        resolved = path.resolve(strict=False)
        attempt_root = self.attempt_root.resolve(strict=False)
        if not resolved.is_relative_to(attempt_root):
            raise WorkerPathError("worker target is outside its attempt root")
        if any(part in _SHARED_AUTHORITY_NAMES for part in resolved.parts):
            raise WorkerPathError("worker target uses a shared authority name")
        return resolved

    def _resolve_target(self, target: str | Path) -> Path:
        text = str(target)
        path = Path(target)
        if ".." in path.parts or "\x00" in text:
            raise WorkerPathError("worker target contains path traversal")
        candidate = path if path.is_absolute() else self.attempt_root / path
        return self._require_contained(candidate)

    def _verify_execution_receipt_environment(self) -> None:
        try:
            text = self.execution_receipt_path.read_text(encoding="utf-8")
            payload = _strict_json_loads(text, "execution receipt")
        except (OSError, ValueError) as error:
            raise ValidationReceiptError(
                f"cannot verify execution receipt before artifact publication: {error}"
            ) from error
        if not isinstance(payload, dict) or not _is_canonical_document(text, payload):
            raise ValidationReceiptError("execution receipt is not canonical JSON")
        expected_identity = {
            "manifest_hash": self._manifest_hash,
            "cell_id": self._attempt["cell_id"],
            "attempt_id": self._attempt["attempt_id"],
            "attempt_number": self._attempt["attempt_number"],
            "results_root": str(self.results_root),
        }
        if any(payload.get(field) != value for field, value in expected_identity.items()):
            raise ValidationReceiptError(
                "execution receipt identity does not match artifact authority"
            )
        header = self._authority.manifest().get("header")
        if not isinstance(header, dict):
            raise ManifestIntegrityError("manifest header must be an object")
        if header.get("manifest_schema_version") == MANIFEST_SCHEMA_VERSION_V3:
            self._verify_v3_execution_receipt(payload, header)
            return
        contract = {
            field: payload.get(field)
            for field in ("container_digest", "sif_sha256", "pip_freeze_sha256")
        }
        supplied_hash = payload.get("environment_contract_sha256")
        actual_hash = _environment_contract_hash(contract)
        if (
            supplied_hash != actual_hash
            or actual_hash != self._attempt["environment_contract_sha256"]
        ):
            raise CampaignRevisionRequired(
                "execution receipt environment changed; create a new campaign revision"
            )

    def _verify_v3_execution_receipt(
        self, payload: Mapping[str, object], header: Mapping[str, object]
    ) -> None:
        from offshore_dl.campaigns.receipt_v3 import (
            RECEIPT_SCHEMA_VERSION_V3,
            ReceiptV3Error,
            validate_v3_sections,
        )

        if payload.get("receipt_schema_version") != RECEIPT_SCHEMA_VERSION_V3:
            raise ValidationReceiptError(
                "a schema-3 campaign requires a schema-3 execution receipt"
            )
        try:
            validate_v3_sections(payload)
        except ReceiptV3Error as error:
            raise ValidationReceiptError(
                f"schema-3 execution receipt invalid: {error}"
            ) from error
        self._assert_v3_source_identity(payload)
        expected_environment = header.get("environment_contract")
        observed = payload.get("observed_environment_contract")
        if observed != expected_environment:
            raise CampaignRevisionRequired(
                "execution receipt environment changed; create a new campaign revision"
            )
        contract = header.get("execution_contract")
        if not isinstance(contract, dict):
            raise ManifestIntegrityError("schema-3 manifest lost its execution contract")
        expected_identity = payload.get("expected_execution_identity")
        if not isinstance(expected_identity, dict):
            raise ValidationReceiptError("expected_execution_identity must be an object")
        for field, value in expected_identity.items():
            if contract.get(field) != value:
                raise CampaignRevisionRequired(
                    "execution contract changed; create a new campaign revision"
                )
        if payload.get("finished_utc") is not None and (
            payload.get("execution_identity_stable") is not True
            or payload.get("environment_identity_stable") is not True
        ):
            raise ValidationReceiptError(
                "finished schema-3 receipt must prove stable start and finish identity"
            )

    def write_attempt_text(self, target: str | Path, text: str) -> Path:
        self._assert_manifest()
        path = self._resolve_target(target)
        atomic_write_text(path, text)
        return path

    def write_artifact_text(self, text: str) -> Path:
        self._assert_manifest()
        self._verify_execution_receipt_environment()
        path = self._require_contained(self.artifact_path)
        atomic_write_text(path, text)
        return path

    def write_artifact_payload(self, payload: Mapping[str, object]) -> Path:
        self._assert_manifest()
        expected = {
            "results_root": str(self.results_root),
            "cell_id": self._attempt["cell_id"],
            "attempt_id": self._attempt["attempt_id"],
            "selected_well": self._attempt["selected_well"],
            "selected_well_token": self._attempt["selected_well_token"],
        }
        for field, value in expected.items():
            if payload.get(field) != value:
                raise WorkerPathError(
                    f"producer payload {field} does not match attempt authority"
                )
        return self.write_artifact_text(f"{_canonical_json(payload)}\n")

    def write_execution_receipt(self, payload: Mapping[str, object]) -> Path:
        self._assert_manifest()
        expected = {
            "manifest_hash": self._manifest_hash,
            "cell_id": self._attempt["cell_id"],
            "attempt_id": self._attempt["attempt_id"],
            "attempt_number": self._attempt["attempt_number"],
            "results_root": str(self.results_root),
        }
        for field, value in expected.items():
            if payload.get(field) != value:
                raise WorkerPathError(
                    f"execution receipt {field} does not match attempt authority"
                )
        if payload.get("receipt_schema_version") == MANIFEST_SCHEMA_VERSION_V3:
            self._assert_v3_source_identity(payload)
        path = self._require_contained(self.execution_receipt_path)
        atomic_write_text(path, f"{_canonical_json(payload)}\n")
        return path

    def _assert_v3_source_identity(self, payload: Mapping[str, object]) -> None:
        """Schema-v3 receipts are bound to the immutable git source identity."""
        header = self._authority.manifest().get("header")
        if not isinstance(header, dict):
            raise ManifestIntegrityError("manifest header must be an object")
        for field in ("source_commit", "repository_tree_hash"):
            attempt_value = self._attempt.get(field)
            header_value = header.get(field)
            if payload.get(field) != attempt_value or attempt_value != header_value:
                raise ValidationReceiptError(
                    f"schema-3 receipt {field} does not match the immutable "
                    "campaign source identity"
                )
        if payload.get("worktree_status_clean") is not True:
            raise ValidationReceiptError(
                "schema-3 receipt requires a clean orchestration worktree"
            )

    def write_validator_receipt(self, payload: Mapping[str, object]) -> Path:
        self._assert_manifest()
        expected = {
            "cell_id": self._attempt["cell_id"],
            "attempt_id": self._attempt["attempt_id"],
            "results_root": str(self.results_root),
        }
        for field, value in expected.items():
            if payload.get(field) != value:
                raise WorkerPathError(
                    f"validator receipt {field} does not match attempt authority"
                )
        path = self._require_contained(self.validator_receipt_path)
        atomic_write_text(path, f"{_canonical_json(payload)}\n")
        return path


class CampaignManifest:
    def __init__(self, campaign_dir: str | Path) -> None:
        self.campaign_dir = Path(campaign_dir)
        self.manifest_path = self.campaign_dir / "manifest.json"
        self.events_path = self.campaign_dir / "events.jsonl"
        self.state_path = self.campaign_dir / "state.json"
        self.controller_state_path = self.campaign_dir / "controller.json"
        self.controller_lock_path = self.campaign_dir / ".controller.lock"

    @classmethod
    def create(
        cls,
        campaign_dir: str | Path,
        header: Mapping[str, object],
        jobs: Sequence[Mapping[str, object]],
    ) -> CampaignManifest:
        authority = cls(campaign_dir)
        if authority.manifest_path.exists():
            raise ManifestImmutableError(
                f"manifest already exists: {authority.manifest_path}"
            )
        header_payload = _validate_header(header)
        _assert_manifest_schema_active(header_payload)
        cell_table = sorted(
            (_build_cell(header_payload, cell) for cell in jobs),
            key=lambda row: str(row["cell_id"]),
        )
        _validate_smoke_cell_count(header_payload, cell_table)
        cell_ids = [str(row["cell_id"]) for row in cell_table]
        if not cell_ids:
            raise SchemaValidationError("cell table must contain at least one row")
        if len(set(cell_ids)) != len(cell_ids):
            raise SchemaValidationError("cell table contains duplicate cell_id values")
        plan: JsonObject = {"header": header_payload, "cells": cell_table}
        manifest_payload: JsonObject = {
            **plan,
            "content_hash": _sha256_text(_canonical_json(plan)),
        }
        _write_immutable_text(
            authority.manifest_path,
            f"{_canonical_json(manifest_payload)}\n",
        )
        try:
            _create_events_file(authority.events_path)
            atomic_write_text(
                authority.controller_state_path,
                f"{_canonical_json({'controller_id': None, 'controller_epoch': 0})}\n",
            )
            with authority.acquire_controller(
                _require_string(header_payload["controller_id"], "controller_id")
            ) as lease:
                for cell in cell_table:
                    authority._plan_attempt(
                        cell,
                        attempt_number=1,
                        lease=lease,
                        reason={"code": "initial_attempt", "text": "initial plan"},
                        ts=_require_string(header_payload["created_utc"], "created_utc"),
                    )
            authority.rebuild_state()
        except BaseException:
            for path in (
                authority.events_path,
                authority.state_path,
                authority.controller_state_path,
                authority.controller_lock_path,
                authority.manifest_path,
            ):
                path.unlink(missing_ok=True)
            raise
        return authority

    @classmethod
    def load(cls, campaign_dir: str | Path) -> CampaignManifest:
        authority = cls(campaign_dir)
        _ = authority.manifest()
        return authority

    def manifest(self) -> JsonObject:
        try:
            text = self.manifest_path.read_text(encoding="utf-8")
            payload = _strict_json_loads(text, "manifest")
        except (OSError, ValueError) as error:
            raise ManifestIntegrityError(f"cannot read manifest: {error}") from error
        if not isinstance(payload, dict) or payload.keys() != {
            "header",
            "cells",
            "content_hash",
        }:
            raise ManifestIntegrityError("manifest root must be an object")
        if not _is_canonical_document(text, payload):
            raise ManifestIntegrityError("manifest is not canonical JSON")
        content_hash = payload.get("content_hash")
        plan = {key: value for key, value in payload.items() if key != "content_hash"}
        expected = _sha256_text(_canonical_json(plan))
        if not _is_sha256(content_hash) or content_hash != expected:
            raise ManifestIntegrityError("manifest content hash mismatch")
        try:
            header = payload.get("header")
            if not isinstance(header, dict):
                raise SchemaValidationError("manifest header must be an object")
            validated_header = _validate_header(header)
            _validate_manifest_cells(validated_header, payload.get("cells"))
        except SchemaValidationError as error:
            raise ManifestIntegrityError(f"manifest schema invalid: {error}") from error
        _assert_manifest_schema_active(validated_header)
        return payload

    @property
    def content_hash(self) -> str:
        value = self.manifest()["content_hash"]
        if not isinstance(value, str):
            raise ManifestIntegrityError("manifest content_hash must be a string")
        return value

    @property
    def results_root(self) -> Path:
        header = self.manifest().get("header")
        if not isinstance(header, dict):
            raise ManifestIntegrityError("manifest header must be an object")
        value = header.get("results_root")
        if not isinstance(value, str):
            raise ManifestIntegrityError("manifest results_root must be a string")
        return Path(value)

    def _read_controller_state(self) -> tuple[str | None, int]:
        try:
            text = self.controller_state_path.read_text(encoding="utf-8")
            payload = _strict_json_loads(text, "controller state")
        except (OSError, ValueError) as error:
            raise ControllerLeaseError(f"cannot read controller state: {error}") from error
        if (
            not isinstance(payload, dict)
            or payload.keys() != {"controller_id", "controller_epoch"}
            or not _is_canonical_document(text, payload)
        ):
            raise ControllerLeaseError("controller state has an invalid shape")
        controller_id = payload.get("controller_id")
        epoch = payload.get("controller_epoch")
        if controller_id is not None and (not isinstance(controller_id, str) or not controller_id):
            raise ControllerLeaseError("controller state has an invalid controller_id")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ControllerLeaseError("controller state has an invalid epoch")
        return controller_id, epoch

    def acquire_controller(self, controller_id: str) -> ControllerLease:
        _require_string(controller_id, "controller_id")
        descriptor = os.open(
            self.controller_lock_path,
            os.O_RDWR | os.O_CREAT,
            0o600,
        )
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ControllerLeaseError("campaign controller lease is already held") from error
            _, previous_epoch = self._read_controller_state()
            epoch = previous_epoch + 1
            atomic_write_text(
                self.controller_state_path,
                f"{_canonical_json({'controller_id': controller_id, 'controller_epoch': epoch})}\n",
            )
            return ControllerLease(self, descriptor, controller_id, epoch)
        except BaseException:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)
            raise

    def _validate_lease(self, lease: ControllerLease) -> None:
        if not isinstance(lease, ControllerLease) or lease._authority is not self:
            raise ControllerLeaseError("controller lease belongs to another campaign")
        if not lease.active:
            raise ControllerLeaseError("controller lease is no longer active")
        controller_id, epoch = self._read_controller_state()
        if controller_id != lease.controller_id or epoch != lease.epoch:
            raise ControllerLeaseError("stale controller fencing epoch")

    def _cells_by_id(self) -> dict[str, JsonObject]:
        cells = self.manifest().get("cells")
        if not isinstance(cells, list):
            raise ManifestIntegrityError("manifest cells must be a list")
        result: dict[str, JsonObject] = {}
        for cell in cells:
            if not isinstance(cell, dict):
                raise ManifestIntegrityError("manifest cell must be an object")
            cell_id = cell.get("cell_id")
            if not isinstance(cell_id, str) or cell_id in result:
                raise ManifestIntegrityError("manifest cell ids are invalid")
            result[cell_id] = cell
        return result

    def _read_events(self) -> tuple[list[JsonObject], list[str], str]:
        try:
            events_text = self.events_path.read_text(encoding="utf-8")
        except OSError as error:
            raise LedgerIntegrityError(f"cannot read event ledger: {error}") from error
        if events_text and not events_text.endswith("\n"):
            raise LedgerIntegrityError("event ledger has an incomplete final line")
        events: list[JsonObject] = []
        event_hashes: list[str] = []
        for line_number, line in enumerate(events_text.splitlines(), start=1):
            try:
                event = _strict_json_loads(line, f"event ledger line {line_number}")
            except ValueError as error:
                raise LedgerIntegrityError(
                    f"event ledger line {line_number} is invalid JSON"
                ) from error
            if not isinstance(event, dict) or not _is_canonical_document(line, event):
                raise LedgerIntegrityError(
                    f"event ledger line {line_number} is not canonical JSON"
                )
            events.append(event)
            event_hashes.append(_sha256_text(line))
        return events, event_hashes, events_text

    def _check_ledger_history(self, event_hashes: list[str]) -> None:
        if not self.state_path.exists():
            return
        try:
            previous_text = self.state_path.read_text(encoding="utf-8")
            previous = _strict_json_loads(previous_text, "previous derived state")
        except (OSError, ValueError) as error:
            raise LedgerIntegrityError(f"cannot read previous derived state: {error}") from error
        if not isinstance(previous, dict) or not _is_canonical_document(
            previous_text, previous
        ):
            raise LedgerIntegrityError("previous derived state is not canonical JSON")
        previous_hashes = previous.get("event_hashes", [])
        if not isinstance(previous_hashes, list) or not all(
            isinstance(value, str) for value in previous_hashes
        ):
            raise LedgerIntegrityError("previous derived state event hashes are invalid")
        if len(event_hashes) < len(previous_hashes):
            raise LedgerIntegrityError("event ledger deletion detected")
        if event_hashes[: len(previous_hashes)] != previous_hashes:
            raise LedgerIntegrityError("event ledger mutation detected")

    def _validate_event_provenance(
        self, event: JsonObject, line_number: int
    ) -> tuple[str, str, int]:
        ts = event.get("ts")
        controller_id = event.get("controller_id")
        epoch = event.get("controller_epoch")
        if (
            not isinstance(ts, str)
            or _UTC_TIMESTAMP.fullmatch(ts) is None
            or not isinstance(controller_id, str)
            or not controller_id
            or isinstance(epoch, bool)
            or not isinstance(epoch, int)
            or epoch < 1
        ):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has invalid controller provenance"
            )
        return ts, controller_id, epoch

    def _apply_attempt_planned(
        self,
        attempts_by_id: dict[str, JsonObject],
        event: JsonObject,
        cells_by_id: dict[str, JsonObject],
        line_number: int,
        results_root: str,
        environment_contract_sha256: str,
    ) -> None:
        required = {
            "event_type",
            "ts",
            "cell_id",
            "attempt_id",
            "attempt_number",
            "controller_id",
            "controller_epoch",
            "reason",
            "evidence_hash",
            "attempt_root",
            "artifact_path",
            "execution_receipt_path",
            "validator_receipt_path",
        }
        if event.keys() != required:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid attempt_planned shape"
            )
        self._validate_event_provenance(event, line_number)
        cell_id = event.get("cell_id")
        attempt_id = event.get("attempt_id")
        attempt_number = event.get("attempt_number")
        if (
            not isinstance(cell_id, str)
            or cell_id not in cells_by_id
            or not isinstance(attempt_id, str)
            or attempt_id in attempts_by_id
            or isinstance(attempt_number, bool)
            or not isinstance(attempt_number, int)
            or attempt_number < 1
        ):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has invalid attempt identity"
            )
        expected_layout = _attempt_layout(cells_by_id[cell_id], attempt_number)
        for field, expected in expected_layout.items():
            if event.get(field) != expected:
                raise LedgerIntegrityError(
                    f"event ledger line {line_number} has invalid {field}"
                )
        reason = event.get("reason")
        if not isinstance(reason, dict) or event.get("evidence_hash") is not None:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has invalid attempt reason"
            )
        try:
            normalized_reason = _normalize_reason(reason)
        except SchemaValidationError as error:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has invalid attempt reason"
            ) from error
        prior_attempt_id = normalized_reason.get("prior_attempt_id")
        prior_attempts = [
            attempt
            for attempt in attempts_by_id.values()
            if attempt.get("cell_id") == cell_id
        ]
        if attempt_number == 1:
            if normalized_reason.get("code") != "initial_attempt" or prior_attempt_id is not None:
                raise LedgerIntegrityError(
                    f"event ledger line {line_number} has invalid initial attempt ancestry"
                )
        else:
            expected_prior_id = f"{cell_id}/attempt-{attempt_number - 1}"
            if prior_attempt_id != expected_prior_id or expected_prior_id not in attempts_by_id:
                raise LedgerIntegrityError(
                    f"event ledger line {line_number} has invalid retry ancestry"
                )
            prior = attempts_by_id[expected_prior_id]
            if not self._is_retryable(prior):
                raise LedgerIntegrityError(
                    f"event ledger line {line_number} retries a non-retryable attempt"
                )
        if len(prior_attempts) != attempt_number - 1:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has a non-sequential attempt"
            )
        ts = str(event["ts"])
        cell = json.loads(_canonical_json(cells_by_id[cell_id]))
        if not isinstance(cell, dict):
            raise LedgerIntegrityError("manifest cell copy is invalid")
        attempts_by_id[attempt_id] = {
            **cell,
            **expected_layout,
            "results_root": results_root,
            "environment_contract_sha256": environment_contract_sha256,
            "execution_state": "planned",
            "validation_state": ValidationStatus.WAITING.value,
            "slurm_job_id": None,
            "failure_reason": None,
            "timestamps": {
                "planned": ts,
                "submitted": None,
                "started": None,
                "finished": None,
                "validated": None,
            },
        }

    def _apply_execution_transition(
        self,
        attempts_by_id: dict[str, JsonObject],
        event: JsonObject,
        line_number: int,
    ) -> None:
        required = {
            "event_type",
            "ts",
            "cell_id",
            "attempt_id",
            "attempt_number",
            "controller_id",
            "controller_epoch",
            "from_state",
            "to_state",
            "reason",
            "evidence_hash",
        }
        if event.keys() != required:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid execution event shape"
            )
        ts, _, _ = self._validate_event_provenance(event, line_number)
        attempt_id = event.get("attempt_id")
        if not isinstance(attempt_id, str) or attempt_id not in attempts_by_id:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} references an unknown attempt"
            )
        attempt = attempts_by_id[attempt_id]
        if (
            event.get("cell_id") != attempt.get("cell_id")
            or event.get("attempt_number") != attempt.get("attempt_number")
        ):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has mismatched attempt identity"
            )
        source = event.get("from_state")
        target = event.get("to_state")
        current = attempt.get("execution_state")
        if source != current or target not in LEGAL_EXECUTION_TRANSITIONS.get(
            str(source), frozenset()
        ):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} contains an illegal execution transition"
            )
        reason = event.get("reason")
        if not isinstance(reason, dict):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid reason"
            )
        try:
            normalized_reason = _normalize_reason(reason)
            _validate_reason_for_execution(str(target), normalized_reason)
        except SchemaValidationError as error:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid reason: {error}"
            ) from error
        evidence_hash = event.get("evidence_hash")
        if evidence_hash is not None and not _is_sha256(evidence_hash):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid evidence hash"
            )
        attempt["execution_state"] = target
        attempt["failure_reason"] = (
            normalized_reason if target in _EXECUTION_TERMINAL_FAILURES else None
        )
        if "slurm_job_id" in normalized_reason:
            if target != "submitted":
                raise LedgerIntegrityError(
                    f"event ledger line {line_number} has misplaced slurm_job_id"
                )
            attempt["slurm_job_id"] = normalized_reason["slurm_job_id"]
        timestamps = attempt.get("timestamps")
        if not isinstance(timestamps, dict):
            raise LedgerIntegrityError("attempt timestamps are invalid")
        if target == "submitted":
            timestamps["submitted"] = ts
        elif target == "running":
            timestamps["started"] = ts
        elif target in _EXECUTION_TERMINAL_FAILURES | {"completed_unvalidated"}:
            timestamps["finished"] = ts

    def _apply_validation_transition(
        self,
        attempts_by_id: dict[str, JsonObject],
        event: JsonObject,
        line_number: int,
    ) -> None:
        required = {
            "event_type",
            "ts",
            "cell_id",
            "attempt_id",
            "attempt_number",
            "controller_id",
            "controller_epoch",
            "from_state",
            "to_state",
            "reason",
            "evidence_hash",
        }
        if event.keys() != required:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid validation event shape"
            )
        ts, _, _ = self._validate_event_provenance(event, line_number)
        attempt_id = event.get("attempt_id")
        if not isinstance(attempt_id, str) or attempt_id not in attempts_by_id:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} references an unknown attempt"
            )
        attempt = attempts_by_id[attempt_id]
        if (
            event.get("cell_id") != attempt.get("cell_id")
            or event.get("attempt_number") != attempt.get("attempt_number")
        ):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has mismatched attempt identity"
            )
        source = event.get("from_state")
        target = event.get("to_state")
        current = attempt.get("validation_state")
        if source != current or target not in LEGAL_VALIDATION_TRANSITIONS.get(
            str(source), frozenset()
        ):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} contains an illegal validation transition"
            )
        reason = event.get("reason")
        if not isinstance(reason, dict):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid validation reason"
            )
        try:
            normalized_reason = _normalize_reason(reason)
            _validate_reason_for_validation(str(target), normalized_reason)
        except SchemaValidationError as error:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid validation reason: {error}"
            ) from error
        evidence_hash = event.get("evidence_hash")
        if target in {
            ValidationStatus.COMPLETE.value,
            ValidationStatus.INVALID.value,
        } and not _is_sha256(evidence_hash):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} lacks validator receipt evidence"
            )
        if evidence_hash is not None and not _is_sha256(evidence_hash):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid evidence hash"
            )
        attempt["validation_state"] = target
        if target == ValidationStatus.INVALID.value:
            attempt["failure_reason"] = normalized_reason
        if target == ValidationStatus.COMPLETE.value:
            timestamps = attempt.get("timestamps")
            if not isinstance(timestamps, dict):
                raise LedgerIntegrityError("attempt timestamps are invalid")
            timestamps["validated"] = ts

    def _derive_state(self, *, check_history: bool) -> JsonObject:
        manifest = self.manifest()
        header = manifest.get("header")
        if not isinstance(header, dict):
            raise ManifestIntegrityError("manifest header must be an object")
        cells_by_id = self._cells_by_id()
        results_root = header.get("results_root")
        contract_hash = header.get("environment_contract_sha256")
        if not isinstance(results_root, str) or not isinstance(contract_hash, str):
            raise ManifestIntegrityError("manifest authority fields are invalid")
        events, event_hashes, events_text = self._read_events()
        if check_history:
            self._check_ledger_history(event_hashes)
        attempts_by_id: dict[str, JsonObject] = {}
        for line_number, event in enumerate(events, start=1):
            event_type = event.get("event_type")
            if event_type == "attempt_planned":
                self._apply_attempt_planned(
                    attempts_by_id,
                    event,
                    cells_by_id,
                    line_number,
                    results_root,
                    contract_hash,
                )
            elif event_type == "execution_transition":
                self._apply_execution_transition(attempts_by_id, event, line_number)
            elif event_type == "validation_transition":
                self._apply_validation_transition(attempts_by_id, event, line_number)
            else:
                raise LedgerIntegrityError(
                    f"event ledger line {line_number} has unknown event_type"
                )
        attempts = sorted(
            attempts_by_id.values(), key=lambda item: str(item["attempt_id"])
        )
        latest_by_cell: dict[str, JsonObject] = {}
        for attempt in attempts:
            cell_id = str(attempt["cell_id"])
            if (
                cell_id not in latest_by_cell
                or int(attempt["attempt_number"])
                > int(latest_by_cell[cell_id]["attempt_number"])
            ):
                latest_by_cell[cell_id] = attempt
        offending_cells = sorted(
            cell_id
            for cell_id in cells_by_id
            if cell_id not in latest_by_cell or not self._is_terminal(latest_by_cell[cell_id])
        )
        header_version = header.get("manifest_schema_version", MANIFEST_SCHEMA_VERSION)
        state: JsonObject = {
            "manifest_schema_version": header_version,
            "campaign_id": header["campaign_id"],
            "campaign_revision": header["campaign_revision"],
            "manifest_hash": manifest["content_hash"],
            "results_root": results_root,
            "environment_contract_sha256": contract_hash,
            "event_count": len(events),
            "event_hashes": event_hashes,
            "ledger_hash": _sha256_text(events_text),
            "attempts": attempts,
            "frozen": not offending_cells,
            "campaign_status": "complete" if not offending_cells else "active",
        }
        if header_version == MANIFEST_SCHEMA_VERSION_V3:
            state["execution_contract_sha256"] = header["execution_contract_sha256"]
        return state

    @staticmethod
    def _is_retryable(attempt: Mapping[str, object]) -> bool:
        return attempt.get("execution_state") in _RETRYABLE_EXECUTION_STATES or (
            attempt.get("execution_state") == "completed_unvalidated"
            and attempt.get("validation_state") == ValidationStatus.INVALID.value
        )

    @staticmethod
    def _is_terminal(attempt: Mapping[str, object]) -> bool:
        execution = attempt.get("execution_state")
        validation = attempt.get("validation_state")
        return execution in _EXECUTION_TERMINAL_FAILURES or (
            execution == "completed_unvalidated"
            and validation
            in {ValidationStatus.COMPLETE.value, ValidationStatus.INVALID.value}
        )

    def rebuild_state(self) -> JsonObject:
        state = self._derive_state(check_history=True)
        atomic_write_text(self.state_path, f"{_canonical_json(state)}\n")
        return state

    def state(self) -> JsonObject:
        return self.rebuild_state()

    def attempt(self, attempt_id: str) -> JsonObject:
        attempts = self.state().get("attempts")
        if isinstance(attempts, list):
            for row in attempts:
                if isinstance(row, dict) and row.get("attempt_id") == attempt_id:
                    return row
        raise UnknownJobError(attempt_id)

    def job(self, attempt_id: str) -> JsonObject:
        return self.attempt(attempt_id)

    def worker(
        self,
        attempt_id: str,
        *,
        results_root: str | Path,
    ) -> AttemptWriter:
        return AttemptWriter(self, self.attempt(attempt_id), results_root)

    def _append_event(
        self,
        event: JsonObject,
        *,
        lease: ControllerLease,
        target: str,
    ) -> JsonObject:
        self._validate_lease(lease)
        descriptor = os.open(self.events_path, os.O_WRONLY | os.O_APPEND)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            self._validate_lease(lease)
            _ = self._derive_state(check_history=True)
            encoded = f"{_canonical_json(event)}\n".encode()
            written = os.write(descriptor, encoded)
            if written != len(encoded):
                raise LedgerIntegrityError("event ledger append was partial")
            os.fsync(descriptor)
            try:
                return self.rebuild_state()
            except Exception as error:
                attempt_id = event.get("attempt_id")
                raise CommittedTransitionError(str(attempt_id), target) from error
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _event_identity(
        self, attempt: Mapping[str, object], lease: ControllerLease, ts: str
    ) -> JsonObject:
        if _UTC_TIMESTAMP.fullmatch(ts) is None:
            raise SchemaValidationError("ts must be a second-precision UTC timestamp")
        return {
            "ts": ts,
            "cell_id": make_serializable(attempt.get("cell_id")),
            "attempt_id": make_serializable(attempt.get("attempt_id")),
            "attempt_number": make_serializable(attempt.get("attempt_number")),
            "controller_id": lease.controller_id,
            "controller_epoch": lease.epoch,
        }

    def _plan_attempt(
        self,
        cell: Mapping[str, object],
        *,
        attempt_number: int,
        lease: ControllerLease,
        reason: Mapping[str, object],
        ts: str,
    ) -> JsonObject:
        self._validate_lease(lease)
        layout = _attempt_layout(cell, attempt_number)
        reason_payload = _normalize_reason(reason)
        event: JsonObject = {
            "event_type": "attempt_planned",
            "ts": ts,
            **layout,
            "controller_id": lease.controller_id,
            "controller_epoch": lease.epoch,
            "reason": reason_payload,
            "evidence_hash": None,
        }
        return self._append_event(event, lease=lease, target="planned")

    def transition(
        self,
        attempt_id: str,
        target: str,
        *,
        lease: ControllerLease,
        reason: Mapping[str, object],
        environment_contract: Mapping[str, object] | None = None,
        evidence_hash: str | None = None,
        ts: str,
    ) -> JsonObject:
        self._validate_lease(lease)
        if target not in EXECUTION_STATES:
            raise IllegalTransitionError(f"unknown execution state: {target}")
        if target in {"submitted", "running"}:
            if environment_contract is None:
                raise CampaignRevisionRequired(
                    "submitted/running transitions require the frozen environment contract"
                )
            self._assert_environment_contract(environment_contract)
        attempt = self.attempt(attempt_id)
        source = attempt.get("execution_state")
        if not isinstance(source, str) or target not in LEGAL_EXECUTION_TRANSITIONS.get(
            source, frozenset()
        ):
            raise IllegalTransitionError(f"illegal execution transition: {source} -> {target}")
        if target in {"submitted", "running"}:
            self.worker(
                attempt_id, results_root=self.results_root
            )._verify_execution_receipt_environment()
        reason_payload = _normalize_reason(reason)
        _validate_reason_for_execution(target, reason_payload)
        if "prior_attempt_id" in reason_payload:
            raise SchemaValidationError(
                "reason.prior_attempt_id is only valid for retry events"
            )
        if "slurm_job_id" in reason_payload and target != "submitted":
            raise SchemaValidationError(
                "reason.slurm_job_id is only valid for submitted events"
            )
        if evidence_hash is not None and not _is_sha256(evidence_hash):
            raise SchemaValidationError("evidence_hash must be a SHA-256 value")
        event: JsonObject = {
            "event_type": "execution_transition",
            **self._event_identity(attempt, lease, ts),
            "from_state": source,
            "to_state": target,
            "reason": reason_payload,
            "evidence_hash": evidence_hash,
        }
        state = self._append_event(event, lease=lease, target=target)
        if target in _EXECUTION_TERMINAL_FAILURES | {"completed_unvalidated"}:
            current = self.attempt(attempt_id)
            if current.get("validation_state") == ValidationStatus.WAITING.value:
                validation_reason = {
                    "code": (
                        "execution_finished"
                        if target == "completed_unvalidated"
                        else "execution_terminated"
                    ),
                    "text": "execution reached a terminal state",
                }
                state = self._append_validation_transition(
                    current,
                    ValidationStatus.INCOMPLETE.value,
                    lease=lease,
                    reason=validation_reason,
                    evidence_hash=None,
                    ts=ts,
                )
        return state

    def _append_validation_transition(
        self,
        attempt: Mapping[str, object],
        target: str,
        *,
        lease: ControllerLease,
        reason: Mapping[str, object],
        evidence_hash: str | None,
        ts: str,
    ) -> JsonObject:
        source = attempt.get("validation_state")
        if not isinstance(source, str) or target not in LEGAL_VALIDATION_TRANSITIONS.get(
            source, frozenset()
        ):
            raise IllegalTransitionError(
                f"illegal validation transition: {source} -> {target}"
            )
        reason_payload = _normalize_reason(reason)
        _validate_reason_for_validation(target, reason_payload)
        if evidence_hash is not None and not _is_sha256(evidence_hash):
            raise ValidationReceiptError("validator receipt hash must be SHA-256")
        event: JsonObject = {
            "event_type": "validation_transition",
            **self._event_identity(attempt, lease, ts),
            "from_state": source,
            "to_state": target,
            "reason": reason_payload,
            "evidence_hash": evidence_hash,
        }
        return self._append_event(event, lease=lease, target=target)

    def validator_verdict(
        self,
        attempt_id: str,
        *,
        verdict: str,
        receipt_hash: str,
        lease: ControllerLease,
        reason: Mapping[str, object],
        ts: str,
    ) -> JsonObject:
        if verdict not in {
            ValidationStatus.COMPLETE.value,
            ValidationStatus.INVALID.value,
        }:
            raise IllegalTransitionError(f"unknown validation verdict: {verdict}")
        if not _is_sha256(receipt_hash):
            raise ValidationReceiptError(
                "validator verdict requires a SHA-256 receipt evidence hash"
            )
        attempt = self.attempt(attempt_id)
        if attempt.get("execution_state") != "completed_unvalidated":
            raise IllegalTransitionError(
                "validation verdict requires completed_unvalidated execution"
            )
        return self._append_validation_transition(
            attempt,
            verdict,
            lease=lease,
            reason=reason,
            evidence_hash=receipt_hash,
            ts=ts,
        )

    def _assert_environment_contract(
        self, environment_contract: Mapping[str, object]
    ) -> None:
        supplied = _validate_environment_contract(environment_contract)
        header = self.manifest().get("header")
        if not isinstance(header, dict):
            raise ManifestIntegrityError("manifest header must be an object")
        expected = header.get("environment_contract")
        expected_hash = header.get("environment_contract_sha256")
        if supplied != expected or _environment_contract_hash(supplied) != expected_hash:
            raise CampaignRevisionRequired(
                "environment contract changed; create a new campaign revision"
            )

    def retry(
        self,
        attempt_id: str,
        *,
        lease: ControllerLease,
        reason: Mapping[str, object],
        environment_contract: Mapping[str, object],
        ts: str,
    ) -> JsonObject:
        self._validate_lease(lease)
        self._assert_environment_contract(environment_contract)
        prior = self.attempt(attempt_id)
        if not self._is_retryable(prior):
            raise IllegalTransitionError("attempt state is not retryable")
        cell_id = str(prior["cell_id"])
        state_attempts = self.state().get("attempts")
        if not isinstance(state_attempts, list):
            raise ManifestIntegrityError("state attempts must be a list")
        latest_number = max(
            int(item["attempt_number"])
            for item in state_attempts
            if isinstance(item, dict) and item.get("cell_id") == cell_id
        )
        if int(prior["attempt_number"]) != latest_number:
            raise IllegalTransitionError("only the latest attempt may be retried")
        reason_payload = _normalize_reason(reason)
        if "prior_attempt_id" in reason_payload or "slurm_job_id" in reason_payload:
            raise SchemaValidationError("retry reason may contain only code and text")
        cells = self._cells_by_id()
        attempt_number = latest_number + 1
        header = self.manifest()["header"]
        if _is_smoke_family(header["family"]):
            max_attempts = header["smoke_policy"]["max_attempts"]
            if attempt_number > max_attempts:
                raise IllegalTransitionError(
                    f"retry attempt {attempt_number} exceeds "
                    f"smoke_policy.max_attempts={max_attempts}"
                )
        self._plan_attempt(
            cells[cell_id],
            attempt_number=attempt_number,
            lease=lease,
            reason={**reason_payload, "prior_attempt_id": attempt_id},
            ts=ts,
        )
        return self.attempt(f"{cell_id}/attempt-{attempt_number}")

    def reconcile(
        self,
        *,
        live_attempt_ids: set[str],
        lease: ControllerLease,
        ts: str,
    ) -> JsonObject:
        self._validate_lease(lease)
        state = self.state()
        attempts = state.get("attempts")
        if not isinstance(attempts, list):
            raise ManifestIntegrityError("state attempts must be a list")
        transitions: list[JsonValue] = []
        for row in attempts:
            if not isinstance(row, dict) or row.get("execution_state") != "running":
                continue
            attempt_id = row.get("attempt_id")
            slurm_job_id = row.get("slurm_job_id")
            if not isinstance(attempt_id, str):
                raise ManifestIntegrityError("state attempt_id must be a string")
            if attempt_id in live_attempt_ids or (
                isinstance(slurm_job_id, str) and slurm_job_id in live_attempt_ids
            ):
                continue
            writer = self.worker(attempt_id, results_root=self.results_root)
            if writer.artifact_path.is_file():
                target = "completed_unvalidated"
                reason = {
                    "code": "artifact_written",
                    "text": "orphaned scheduler record reconciled from artifact",
                }
                evidence_hash = _sha256_file(writer.artifact_path)
            else:
                target = "failed_execution"
                reason = {
                    "code": "orphaned",
                    "text": "running attempt has no live scheduler record or artifact",
                }
                evidence_hash = None
            self.transition(
                attempt_id,
                target,
                lease=lease,
                reason=reason,
                evidence_hash=evidence_hash,
                ts=ts,
            )
            transitions.append({"attempt_id": attempt_id, "to_state": target})
        pending_receipts: list[JsonValue] = []
        refreshed = self.state().get("attempts")
        if not isinstance(refreshed, list):
            raise ManifestIntegrityError("state attempts must be a list")
        for row in refreshed:
            if (
                not isinstance(row, dict)
                or row.get("execution_state") != "completed_unvalidated"
                or row.get("validation_state") != ValidationStatus.INCOMPLETE.value
            ):
                continue
            attempt_id = row.get("attempt_id")
            if not isinstance(attempt_id, str):
                raise ManifestIntegrityError("state attempt_id must be a string")
            writer = self.worker(attempt_id, results_root=self.results_root)
            if not writer.validator_receipt_path.is_file():
                continue
            receipt = load_validator_receipt(writer.validator_receipt_path)
            if (
                receipt["attempt_id"] != attempt_id
                or receipt["cell_id"] != row["cell_id"]
                or receipt["results_root"] != str(self.results_root)
            ):
                raise ValidationReceiptError(
                    f"validator receipt does not match attempt: {writer.validator_receipt_path}"
                )
            pending_receipts.append(str(writer.validator_receipt_path))
        return {
            "results_root": str(self.results_root),
            "transitions": transitions,
            "pending_validator_receipts": pending_receipts,
            "state": self.state(),
        }

    def freeze(self) -> JsonObject:
        state = self.state()
        attempts = state.get("attempts")
        if not isinstance(attempts, list):
            raise ManifestIntegrityError("state attempts must be a list")
        cells = self._cells_by_id()
        latest_by_cell: dict[str, JsonObject] = {}
        for row in attempts:
            if not isinstance(row, dict):
                raise ManifestIntegrityError("state attempt must be an object")
            cell_id = str(row.get("cell_id"))
            if (
                cell_id not in latest_by_cell
                or int(row["attempt_number"])
                > int(latest_by_cell[cell_id]["attempt_number"])
            ):
                latest_by_cell[cell_id] = row
        offending = sorted(
            cell_id
            for cell_id in cells
            if cell_id not in latest_by_cell or not self._is_terminal(latest_by_cell[cell_id])
        )
        if offending:
            raise FreezeError(offending)
        return state

    def validated_jobs(self) -> list[JsonObject]:
        attempts = self.state().get("attempts")
        if not isinstance(attempts, list):
            raise ManifestIntegrityError("state attempts must be a list")
        return [
            row
            for row in attempts
            if isinstance(row, dict)
            and row.get("execution_state") == "completed_unvalidated"
            and row.get("validation_state") == ValidationStatus.COMPLETE.value
        ]

    def summary(self) -> JsonObject:
        state = self.state()
        attempts = state.get("attempts")
        if not isinstance(attempts, list):
            raise ManifestIntegrityError("state attempts must be a list")
        return {
            "campaign_id": state["campaign_id"],
            "campaign_revision": state["campaign_revision"],
            "manifest_hash": state["manifest_hash"],
            "results_root": state["results_root"],
            "campaign_status": state["campaign_status"],
            "frozen": state["frozen"],
            "attempt_count": len(attempts),
            "validated_attempt_count": len(self.validated_jobs()),
        }


def load_validator_receipt(path: str | Path) -> dict[str, str]:
    receipt_path = Path(path)
    try:
        text = receipt_path.read_text(encoding="utf-8")
        payload = _strict_json_loads(text, f"validator receipt {receipt_path}")
    except (OSError, ValueError) as error:
        raise ValidationReceiptError(str(error)) from error
    required = {"attempt_id", "cell_id", "verdict", "results_root"}
    if not isinstance(payload, dict) or payload.keys() != required:
        raise ValidationReceiptError(
            f"validator receipt has invalid shape: {receipt_path}"
        )
    if not _is_canonical_document(text, payload):
        raise ValidationReceiptError(
            f"validator receipt is not canonical JSON: {receipt_path}"
        )
    attempt_id = payload.get("attempt_id")
    cell_id = payload.get("cell_id")
    verdict = payload.get("verdict")
    results_root = payload.get("results_root")
    if (
        not isinstance(attempt_id, str)
        or not attempt_id
        or not isinstance(cell_id, str)
        or not cell_id
        or verdict
        not in {ValidationStatus.COMPLETE.value, ValidationStatus.INVALID.value}
        or not isinstance(results_root, str)
        or not results_root
    ):
        raise ValidationReceiptError(
            f"validator receipt has invalid identity/verdict: {receipt_path}"
        )
    return {
        "attempt_id": attempt_id,
        "cell_id": cell_id,
        "verdict": verdict,
        "results_root": results_root,
    }
