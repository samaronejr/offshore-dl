from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Final, TypeAlias, final

from offshore_dl.training.hpo_result_schema import ValidationStatus
from offshore_dl.utils.atomic_output import atomic_write_text
from offshore_dl.utils.results import resolve_results_dir
from offshore_dl.utils.serialization import JsonValue, make_serializable

JsonObject: TypeAlias = dict[str, JsonValue]

MANIFEST_SCHEMA_VERSION: Final = 1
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
    }
)
TASKS: Final = frozenset(
    {"classification", "forecasting", "anomaly", "hpo", "final_fit", "ensemble"}
)
WELL_MODES: Final = frozenset({"multi_well", "per_well", "na"})
_CAMPAIGN_ID = re.compile(
    r"^rrv1-(?:3w_stage1|fkmad_confirm|3w_ensemble|forecasting|cdf|"
    r"canary_3w|canary_fc|canary_cdf)-\d{8}T\d{6}Z$"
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
        "container_digest",
        "sif_sha256",
        "created_utc",
        "created_by",
        "results_root",
        "dataset_fingerprints",
        "notes",
    }
)
_JOB_INPUT_FIELDS: Final = frozenset(
    {
        "attempt",
        "source_commit",
        "repository_tree_hash",
        "dataset",
        "dataset_fingerprint",
        "model",
        "task",
        "horizon",
        "well_mode",
        "selected_well",
        "seed",
        "param_identity",
        "preprocessing_profile",
        "config_hash",
        "container_digest",
        "expected_artifact_path",
        "validator",
    }
)
_REQUIRED_JOB_INPUT_FIELDS: Final = _JOB_INPUT_FIELDS - {
    "attempt",
    "source_commit",
    "repository_tree_hash",
    "container_digest",
}
LEGAL_TRANSITIONS: Final = {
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
    "completed_unvalidated": frozenset({"validated", "invalid"}),
}
_VERDICT_STATES: Final = frozenset({"validated", "invalid"})
_FAILURE_STATES: Final = frozenset(
    {
        "invalid",
        "failed_environment",
        "failed_execution",
        "excluded_by_contract",
        "cancelled",
    }
)
_FINISHED_STATES: Final = _FAILURE_STATES | {"completed_unvalidated"}
_RETRYABLE_STATES: Final = frozenset(
    {"failed_environment", "failed_execution", "invalid"}
)
TERMINAL_STATES: Final = frozenset(
    {
        "validated",
        "invalid",
        "failed_environment",
        "failed_execution",
        "excluded_by_contract",
        "cancelled",
    }
)


class CampaignManifestError(Exception):
    pass


@final
class SchemaValidationError(CampaignManifestError):
    pass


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
    __slots__ = ("job_id", "target")

    job_id: str
    target: str

    def __init__(self, job_id: str, target: str) -> None:
        self.job_id = job_id
        self.target = target
        super().__init__(
            f"event committed for {job_id} -> {target}; derived state refresh failed"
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


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _as_object(value: object, field: str) -> JsonObject:
    serializable = make_serializable(value)
    if not isinstance(serializable, dict):
        raise SchemaValidationError(f"{field} must be a JSON object")
    return serializable


def _require_string(value: JsonValue, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise SchemaValidationError(f"{field} must be a non-empty string")
    return value


def _path_component(value: JsonValue, field: str) -> str:
    text = _require_string(value, field)
    if text in {".", ".."} or "/" in text or "\\" in text or "\x00" in text:
        raise SchemaValidationError(f"{field} is not a safe job-id component")
    return text


def _optional_component(value: JsonValue, field: str) -> str:
    return "na" if value is None else _path_component(str(value), field)


def _validate_artifact_path(value: JsonValue) -> str:
    text = _require_string(value, "expected_artifact_path")
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or text.startswith("~"):
        raise SchemaValidationError("expected_artifact_path must be campaign-relative")
    return text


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


def _attempt_from_job_id(job_id: str) -> int:
    try:
        attempt = int(job_id.rsplit("/", 1)[1])
    except (IndexError, ValueError) as error:
        raise LedgerIntegrityError(f"job_id has invalid attempt suffix: {job_id}") from error
    if attempt < 1:
        raise LedgerIntegrityError(f"job_id has invalid attempt suffix: {job_id}")
    return attempt


def _normalize_reason(reason: Mapping[str, object]) -> JsonObject:
    payload = _as_object(reason, "reason")
    additional = payload.keys() - {"code", "text", "slurm_job_id", "prior_job_id"}
    if additional:
        raise SchemaValidationError(
            f"reason has additional fields: {','.join(sorted(additional))}"
        )
    _require_string(payload.get("code"), "reason.code")
    if not isinstance(payload.get("text"), str):
        raise SchemaValidationError("reason.text must be a string")
    slurm_job_id = payload.get("slurm_job_id")
    if slurm_job_id is not None and (
        not isinstance(slurm_job_id, str) or not slurm_job_id
    ):
        raise SchemaValidationError("reason.slurm_job_id must be null or a string")
    return payload


def _validation_status(execution_status: str) -> str:
    if execution_status == "validated":
        return ValidationStatus.COMPLETE.value
    if execution_status == "invalid":
        return ValidationStatus.INVALID.value
    if execution_status == "completed_unvalidated":
        return ValidationStatus.INCOMPLETE.value
    if execution_status in _FAILURE_STATES:
        return ValidationStatus.INCOMPLETE.value
    return ValidationStatus.WAITING.value


def _validate_reason_for_target(target: str, reason: JsonObject) -> None:
    code = _require_string(reason.get("code"), "reason.code")
    valid = True
    if target == "failed_environment":
        valid = code.startswith("environment(") and code.endswith(")")
    elif target == "failed_execution":
        valid = code in {"oom", "timeout", "orphaned"} or (
            code.startswith("execution_error(") and code.endswith(")")
        )
    elif target == "invalid":
        valid = code.startswith("validator_reject(") and code.endswith(")")
    elif target == "excluded_by_contract":
        valid = code in {
            "model_unavailable",
            "insufficient_series",
            "preprocessing_contract",
        }
    elif target == "cancelled":
        valid = code == "cancelled"
    elif target == "validated":
        valid = code == "validator_accept"
    if not valid:
        raise SchemaValidationError(f"reason.code {code!r} is invalid for {target}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def load_validator_receipt(path: str | Path) -> dict[str, str]:
    receipt_path = Path(path)
    try:
        text = receipt_path.read_text(encoding="utf-8")
        payload = _strict_json_loads(text, f"validator receipt {receipt_path}")
    except (OSError, ValueError) as error:
        raise ValidationReceiptError(str(error)) from error
    if not isinstance(payload, dict) or payload.keys() != {"job_id", "verdict"}:
        raise ValidationReceiptError(
            f"validator receipt has invalid shape: {receipt_path}"
        )
    if not _is_canonical_document(text, payload):
        raise ValidationReceiptError(
            f"validator receipt is not canonical JSON: {receipt_path}"
        )
    job_id = payload.get("job_id")
    verdict = payload.get("verdict")
    if not isinstance(job_id, str) or not job_id or verdict not in _VERDICT_STATES:
        raise ValidationReceiptError(
            f"validator receipt has invalid job/verdict: {receipt_path}"
        )
    return {"job_id": job_id, "verdict": verdict}


def _validate_header(header: Mapping[str, object]) -> JsonObject:
    payload = _as_object(header, "header")
    missing = _HEADER_FIELDS - payload.keys()
    additional = payload.keys() - _HEADER_FIELDS
    if missing:
        raise SchemaValidationError(f"header missing fields: {','.join(sorted(missing))}")
    if additional:
        raise SchemaValidationError(
            f"header has additional fields: {','.join(sorted(additional))}"
        )
    if payload["manifest_schema_version"] != MANIFEST_SCHEMA_VERSION:
        raise SchemaValidationError("manifest_schema_version must be 1")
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
        "results_root",
    ):
        _require_string(payload[field], field)
    fingerprints = payload["dataset_fingerprints"]
    if not isinstance(fingerprints, dict):
        raise SchemaValidationError("dataset_fingerprints must be a JSON object")
    for dataset, fingerprint in fingerprints.items():
        _path_component(dataset, "dataset_fingerprints key")
        _require_string(fingerprint, f"dataset_fingerprints.{dataset}")
    for field in ("container_digest", "sif_sha256"):
        value = payload[field]
        if value is not None and (not isinstance(value, str) or not value):
            raise SchemaValidationError(f"{field} must be null or a non-empty string")
    if not isinstance(payload["notes"], str):
        raise SchemaValidationError("notes must be a string")
    return payload


def _build_job(header: JsonObject, raw_job: Mapping[str, object]) -> JsonObject:
    job = _as_object(raw_job, "job")
    missing = _REQUIRED_JOB_INPUT_FIELDS - job.keys()
    additional = job.keys() - _JOB_INPUT_FIELDS
    if missing:
        raise SchemaValidationError(f"job missing fields: {','.join(sorted(missing))}")
    if additional:
        raise SchemaValidationError(
            f"job has additional fields: {','.join(sorted(additional))}"
        )
    dataset = _path_component(job["dataset"], "dataset")
    model = _path_component(job["model"], "model")
    task = _path_component(job["task"], "task")
    if task not in TASKS:
        raise SchemaValidationError(f"unknown task: {task}")
    well_mode = _path_component(job["well_mode"], "well_mode")
    if well_mode not in WELL_MODES:
        raise SchemaValidationError(f"unknown well_mode: {well_mode}")
    selected_well = job["selected_well"]
    if well_mode == "per_well" and selected_well is None:
        raise SchemaValidationError("per_well jobs require selected_well")
    if well_mode != "per_well" and selected_well is not None:
        raise SchemaValidationError("selected_well is only valid for per_well jobs")
    attempt_value = job.get("attempt", 1)
    if isinstance(attempt_value, bool) or not isinstance(attempt_value, int) or attempt_value < 1:
        raise SchemaValidationError("attempt must be a positive integer")
    dataset_fingerprint = _require_string(
        job["dataset_fingerprint"], "dataset_fingerprint"
    )
    fingerprints = header["dataset_fingerprints"]
    if not isinstance(fingerprints, dict) or fingerprints.get(dataset) != dataset_fingerprint:
        raise SchemaValidationError("job dataset_fingerprint must match campaign header")
    source_commit = job.get("source_commit", header["source_commit"])
    tree_hash = job.get("repository_tree_hash", header["repository_tree_hash"])
    container_digest = job.get("container_digest", header["container_digest"])
    if source_commit != header["source_commit"]:
        raise SchemaValidationError("job source_commit must match campaign header")
    if tree_hash != header["repository_tree_hash"]:
        raise SchemaValidationError("job repository_tree_hash must match campaign header")
    if container_digest != header["container_digest"]:
        raise SchemaValidationError("job container_digest must match campaign header")
    campaign_id = _require_string(header["campaign_id"], "campaign_id")
    job_id = "/".join(
        (
            campaign_id,
            dataset,
            model,
            task,
            _optional_component(job["horizon"], "horizon"),
            well_mode,
            _optional_component(selected_well, "selected_well"),
            _optional_component(job["seed"], "seed"),
            str(attempt_value),
        )
    )
    created_utc = _require_string(header["created_utc"], "created_utc")
    return {
        "job_id": job_id,
        "source_commit": _require_string(source_commit, "source_commit"),
        "repository_tree_hash": _require_string(tree_hash, "repository_tree_hash"),
        "dataset": dataset,
        "dataset_fingerprint": dataset_fingerprint,
        "model": model,
        "task": task,
        "horizon": job["horizon"],
        "well_mode": well_mode,
        "selected_well": selected_well,
        "seed": job["seed"],
        "param_identity": _require_string(job["param_identity"], "param_identity"),
        "preprocessing_profile": _require_string(
            job["preprocessing_profile"], "preprocessing_profile"
        ),
        "config_hash": _require_string(job["config_hash"], "config_hash"),
        "container_digest": container_digest,
        "expected_artifact_path": _validate_artifact_path(
            job["expected_artifact_path"]
        ),
        "validator": _require_string(job["validator"], "validator"),
        "slurm_job_id": None,
        "execution_status": "planned",
        "validation_status": ValidationStatus.WAITING.value,
        "failure_reason": None,
        "timestamps": {
            "planned": created_utc,
            "submitted": None,
            "started": None,
            "finished": None,
            "validated": None,
        },
    }


def _validate_manifest_jobs(header: JsonObject, jobs: object) -> list[JsonObject]:
    if not isinstance(jobs, list) or not jobs:
        raise SchemaValidationError("manifest jobs must be a non-empty list")
    validated: list[JsonObject] = []
    for index, row in enumerate(jobs):
        if not isinstance(row, dict):
            raise SchemaValidationError(f"manifest job {index} must be an object")
        job_id = row.get("job_id")
        if not isinstance(job_id, str):
            raise SchemaValidationError(f"manifest job {index} has invalid job_id")
        attempt = _attempt_from_job_id(job_id)
        plan_input: dict[str, object] = {
            field: row.get(field)
            for field in _JOB_INPUT_FIELDS
            if field != "attempt"
        }
        plan_input["attempt"] = attempt
        rebuilt = _build_job(header, plan_input)
        if row != rebuilt:
            raise SchemaValidationError(
                f"manifest job {index} does not match its deterministic plan row"
            )
        validated.append(row)
    job_ids = [str(row["job_id"]) for row in validated]
    if job_ids != sorted(job_ids) or len(job_ids) != len(set(job_ids)):
        raise SchemaValidationError("manifest jobs must be uniquely sorted by job_id")
    return validated


class CampaignManifest:
    def __init__(self, campaign_dir: str | Path) -> None:
        self.campaign_dir = Path(campaign_dir)
        self.manifest_path = self.campaign_dir / "manifest.json"
        self.events_path = self.campaign_dir / "events.jsonl"
        self.state_path = self.campaign_dir / "state.json"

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
        normalized_header = dict(header)
        normalized_header.setdefault("results_root", str(resolve_results_dir()))
        header_payload = _validate_header(normalized_header)
        job_table = sorted(
            (_build_job(header_payload, job) for job in jobs),
            key=lambda row: str(row["job_id"]),
        )
        job_ids = [row["job_id"] for row in job_table]
        if not job_ids:
            raise SchemaValidationError("job table must contain at least one row")
        if len(set(job_ids)) != len(job_ids):
            raise SchemaValidationError("job table contains duplicate job_id values")
        plan: JsonObject = {"header": header_payload, "jobs": job_table}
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
            authority.rebuild_state()
        except BaseException:
            authority.events_path.unlink(missing_ok=True)
            authority.state_path.unlink(missing_ok=True)
            authority.manifest_path.unlink(missing_ok=True)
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
            "jobs",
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
            _validate_manifest_jobs(validated_header, payload.get("jobs"))
        except (SchemaValidationError, LedgerIntegrityError) as error:
            raise ManifestIntegrityError(f"manifest schema invalid: {error}") from error
        return payload

    @property
    def content_hash(self) -> str:
        value = self.manifest()["content_hash"]
        if not isinstance(value, str):
            raise ManifestIntegrityError("manifest content_hash must be a string")
        return value

    def _read_events(self) -> tuple[list[JsonObject], list[str], str]:
        try:
            events_text = self.events_path.read_text(encoding="utf-8")
        except OSError as error:
            raise LedgerIntegrityError(f"cannot read event ledger: {error}") from error
        if events_text and not events_text.endswith("\n"):
            raise LedgerIntegrityError("event ledger has an incomplete final line")
        events: list[JsonObject] = []
        event_hashes: list[str] = []
        required_keys = {
            "ts",
            "job_id",
            "attempt",
            "from",
            "to",
            "reason",
            "actor",
            "evidence_hash",
        }
        for line_number, line in enumerate(events_text.splitlines(), start=1):
            try:
                event = _strict_json_loads(line, f"event ledger line {line_number}")
            except ValueError as error:
                raise LedgerIntegrityError(
                    f"event ledger line {line_number} is invalid JSON"
                ) from error
            if not isinstance(event, dict) or event.keys() != required_keys:
                raise LedgerIntegrityError(
                    f"event ledger line {line_number} has an invalid shape"
                )
            if not _is_canonical_document(line, event):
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
        if not isinstance(previous, dict):
            raise LedgerIntegrityError("previous derived state root must be an object")
        if not _is_canonical_document(previous_text, previous):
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

    def _apply_event(
        self,
        jobs_by_id: dict[str, JsonObject],
        event: JsonObject,
        line_number: int,
    ) -> None:
        job_id = event.get("job_id")
        if not isinstance(job_id, str):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} references an unknown job"
            )
        if job_id not in jobs_by_id:
            self._apply_retry_event(jobs_by_id, event, line_number)
            return
        job = jobs_by_id[job_id]
        source = event.get("from")
        target = event.get("to")
        current = job.get("execution_status")
        if source != current:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has stale from state"
            )
        if not isinstance(target, str) or target not in LEGAL_TRANSITIONS.get(
            str(source), frozenset()
        ):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} contains an illegal transition"
            )
        attempt = event.get("attempt")
        if isinstance(attempt, bool) or attempt != _attempt_from_job_id(job_id):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has the wrong attempt"
            )
        ts = event.get("ts")
        actor = event.get("actor")
        reason = event.get("reason")
        evidence_hash = event.get("evidence_hash")
        if (
            not isinstance(ts, str)
            or _UTC_TIMESTAMP.fullmatch(ts) is None
            or not isinstance(actor, str)
            or not actor
        ):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has invalid provenance"
            )
        if not isinstance(reason, dict):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid reason"
            )
        try:
            normalized_reason = _normalize_reason(reason)
            if "prior_job_id" in normalized_reason:
                raise SchemaValidationError(
                    "reason.prior_job_id is only valid for retry events"
                )
            if "slurm_job_id" in normalized_reason and target != "submitted":
                raise SchemaValidationError(
                    "reason.slurm_job_id is only valid for submitted events"
                )
            _validate_reason_for_target(target, normalized_reason)
        except SchemaValidationError as error:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid reason: {error}"
            ) from error
        if evidence_hash is not None and not _is_sha256(evidence_hash):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid evidence hash"
            )
        if target in _VERDICT_STATES and not _is_sha256(evidence_hash):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} lacks a validator receipt hash"
            )
        job["execution_status"] = target
        job["validation_status"] = _validation_status(target)
        job["failure_reason"] = (
            normalized_reason if target in _FAILURE_STATES else None
        )
        if "slurm_job_id" in normalized_reason:
            job["slurm_job_id"] = normalized_reason["slurm_job_id"]
        timestamps = job.get("timestamps")
        if not isinstance(timestamps, dict):
            raise LedgerIntegrityError("job timestamps are invalid")
        if target == "submitted":
            timestamps["submitted"] = ts
        elif target == "running":
            timestamps["started"] = ts
        elif target in _FINISHED_STATES and timestamps.get("finished") is None:
            timestamps["finished"] = ts
        elif target == "validated":
            timestamps["validated"] = ts

    def _apply_retry_event(
        self,
        jobs_by_id: dict[str, JsonObject],
        event: JsonObject,
        line_number: int,
    ) -> None:
        job_id = event.get("job_id")
        source = event.get("from")
        target = event.get("to")
        reason = event.get("reason")
        ts = event.get("ts")
        actor = event.get("actor")
        attempt = event.get("attempt")
        evidence_hash = event.get("evidence_hash")
        if (
            not isinstance(job_id, str)
            or source not in _RETRYABLE_STATES
            or target != "planned"
            or not isinstance(reason, dict)
            or not isinstance(ts, str)
            or _UTC_TIMESTAMP.fullmatch(ts) is None
            or not isinstance(actor, str)
            or not actor
            or isinstance(attempt, bool)
            or evidence_hash is not None
        ):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} references an unknown job"
            )
        try:
            normalized_reason = _normalize_reason(reason)
        except SchemaValidationError as error:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid retry reason"
            ) from error
        if "slurm_job_id" in normalized_reason:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has an invalid retry reason"
            )
        prior_job_id = normalized_reason.get("prior_job_id")
        if not isinstance(prior_job_id, str) or prior_job_id not in jobs_by_id:
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has invalid retry ancestry"
            )
        prior = jobs_by_id[prior_job_id]
        prior_attempt = _attempt_from_job_id(prior_job_id)
        expected_job_id = f"{prior_job_id.rsplit('/', 1)[0]}/{prior_attempt + 1}"
        if (
            prior.get("execution_status") != source
            or job_id != expected_job_id
            or attempt != prior_attempt + 1
        ):
            raise LedgerIntegrityError(
                f"event ledger line {line_number} has invalid retry ancestry"
            )
        retried = json.loads(_canonical_json(prior))
        if not isinstance(retried, dict):
            raise LedgerIntegrityError("retry source row is invalid")
        retried["job_id"] = job_id
        retried["slurm_job_id"] = None
        retried["execution_status"] = "planned"
        retried["validation_status"] = ValidationStatus.WAITING.value
        retried["failure_reason"] = None
        retried["timestamps"] = {
            "planned": ts,
            "submitted": None,
            "started": None,
            "finished": None,
            "validated": None,
        }
        jobs_by_id[job_id] = retried

    def _derive_state(self, *, check_history: bool) -> JsonObject:
        manifest = self.manifest()
        header = manifest.get("header")
        jobs = manifest.get("jobs")
        if not isinstance(header, dict) or not isinstance(jobs, list):
            raise ManifestIntegrityError("manifest header/jobs shape is invalid")
        job_rows = json.loads(_canonical_json(jobs))
        if not isinstance(job_rows, list) or not all(
            isinstance(row, dict) for row in job_rows
        ):
            raise ManifestIntegrityError("manifest jobs are invalid")
        jobs_by_id: dict[str, JsonObject] = {}
        for row in job_rows:
            job_id = row.get("job_id")
            if not isinstance(job_id, str) or job_id in jobs_by_id:
                raise ManifestIntegrityError("manifest job ids are invalid")
            jobs_by_id[job_id] = row
        events, event_hashes, events_text = self._read_events()
        if check_history:
            self._check_ledger_history(event_hashes)
        for line_number, event in enumerate(events, start=1):
            self._apply_event(jobs_by_id, event, line_number)
        offending_cells = sorted(
            job_id
            for job_id, row in jobs_by_id.items()
            if row.get("execution_status") not in TERMINAL_STATES
        )
        state: JsonObject = {
            "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
            "campaign_id": header["campaign_id"],
            "manifest_hash": manifest["content_hash"],
            "event_count": len(events),
            "event_hashes": event_hashes,
            "ledger_hash": _sha256_text(events_text),
            "jobs": list(jobs_by_id.values()),
            "frozen": not offending_cells,
            "campaign_status": "complete" if not offending_cells else "active",
        }
        return state

    def rebuild_state(self) -> JsonObject:
        state = self._derive_state(check_history=True)
        atomic_write_text(self.state_path, f"{_canonical_json(state)}\n")
        return state

    def state(self) -> JsonObject:
        return self.rebuild_state()

    def job(self, job_id: str) -> JsonObject:
        jobs = self.state().get("jobs")
        if isinstance(jobs, list):
            for row in jobs:
                if isinstance(row, dict) and row.get("job_id") == job_id:
                    return row
        raise UnknownJobError(job_id)

    def _append_transition(
        self,
        job_id: str,
        target: str,
        *,
        actor: str,
        reason: Mapping[str, object],
        evidence_hash: str | None,
        ts: str,
        validator_verdict: bool,
    ) -> JsonObject:
        if (
            not isinstance(actor, str)
            or not actor
            or not isinstance(ts, str)
            or _UTC_TIMESTAMP.fullmatch(ts) is None
        ):
            raise SchemaValidationError("actor must be non-empty and ts must be UTC")
        if target in _VERDICT_STATES and not validator_verdict:
            raise IllegalTransitionError(
                "validated/invalid transitions require validator_verdict"
            )
        if validator_verdict and target not in _VERDICT_STATES:
            raise IllegalTransitionError("validator verdict target must be validated or invalid")
        reason_payload = _normalize_reason(reason)
        descriptor = os.open(
            self.events_path,
            os.O_WRONLY | os.O_APPEND | os.O_CREAT,
            0o600,
        )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            state = self._derive_state(check_history=True)
            jobs = state.get("jobs")
            row = None
            if isinstance(jobs, list):
                row = next(
                    (
                        item
                        for item in jobs
                        if isinstance(item, dict) and item.get("job_id") == job_id
                    ),
                    None,
                )
            if row is None:
                raise UnknownJobError(job_id)
            source = row.get("execution_status")
            if not isinstance(source, str) or target not in LEGAL_TRANSITIONS.get(
                source, frozenset()
            ):
                raise IllegalTransitionError(f"illegal transition: {source} -> {target}")
            if "prior_job_id" in reason_payload:
                raise SchemaValidationError(
                    "reason.prior_job_id is only valid for retry events"
                )
            if "slurm_job_id" in reason_payload and target != "submitted":
                raise SchemaValidationError(
                    "reason.slurm_job_id is only valid for submitted events"
                )
            _validate_reason_for_target(target, reason_payload)
            if target in _VERDICT_STATES and not _is_sha256(evidence_hash):
                raise ValidationReceiptError(
                    "validator verdict requires a SHA-256 receipt evidence hash"
                )
            if evidence_hash is not None and not _is_sha256(evidence_hash):
                raise SchemaValidationError("evidence_hash must be a SHA-256 value")
            event: JsonObject = {
                "ts": ts,
                "job_id": job_id,
                "attempt": _attempt_from_job_id(job_id),
                "from": source,
                "to": target,
                "reason": reason_payload,
                "actor": actor,
                "evidence_hash": evidence_hash,
            }
            encoded = f"{_canonical_json(event)}\n".encode("utf-8")
            written = os.write(descriptor, encoded)
            if written != len(encoded):
                raise LedgerIntegrityError("event ledger append was partial")
            os.fsync(descriptor)
            try:
                return self.rebuild_state()
            except Exception as error:
                raise CommittedTransitionError(job_id, target) from error
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def transition(
        self,
        job_id: str,
        target: str,
        *,
        actor: str,
        reason: Mapping[str, object],
        evidence_hash: str | None = None,
        ts: str,
    ) -> JsonObject:
        return self._append_transition(
            job_id,
            target,
            actor=actor,
            reason=reason,
            evidence_hash=evidence_hash,
            ts=ts,
            validator_verdict=False,
        )

    def validator_verdict(
        self,
        job_id: str,
        *,
        verdict: str,
        receipt_hash: str,
        actor: str,
        reason: Mapping[str, object],
        ts: str,
    ) -> JsonObject:
        return self._append_transition(
            job_id,
            verdict,
            actor=actor,
            reason=reason,
            evidence_hash=receipt_hash,
            ts=ts,
            validator_verdict=True,
        )

    def retry(
        self,
        job_id: str,
        *,
        actor: str,
        reason: Mapping[str, object],
        ts: str,
    ) -> JsonObject:
        if (
            not isinstance(actor, str)
            or not actor
            or not isinstance(ts, str)
            or _UTC_TIMESTAMP.fullmatch(ts) is None
        ):
            raise SchemaValidationError("actor must be non-empty and ts must be UTC")
        reason_payload = _normalize_reason(reason)
        if "prior_job_id" in reason_payload or "slurm_job_id" in reason_payload:
            raise SchemaValidationError("retry reason may contain only code and text")
        descriptor = os.open(
            self.events_path,
            os.O_WRONLY | os.O_APPEND | os.O_CREAT,
            0o600,
        )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            state = self._derive_state(check_history=True)
            jobs = state.get("jobs")
            row = None
            if isinstance(jobs, list):
                row = next(
                    (
                        item
                        for item in jobs
                        if isinstance(item, dict) and item.get("job_id") == job_id
                    ),
                    None,
                )
            if row is None:
                raise UnknownJobError(job_id)
            source = row.get("execution_status")
            if source not in _RETRYABLE_STATES:
                raise IllegalTransitionError(f"job state is not retryable: {source}")
            attempt = _attempt_from_job_id(job_id) + 1
            retried_job_id = f"{job_id.rsplit('/', 1)[0]}/{attempt}"
            if isinstance(jobs, list) and any(
                isinstance(item, dict) and item.get("job_id") == retried_job_id
                for item in jobs
            ):
                raise IllegalTransitionError(f"retry attempt already exists: {retried_job_id}")
            retry_reason = {**reason_payload, "prior_job_id": job_id}
            event: JsonObject = {
                "ts": ts,
                "job_id": retried_job_id,
                "attempt": attempt,
                "from": source,
                "to": "planned",
                "reason": retry_reason,
                "actor": actor,
                "evidence_hash": None,
            }
            encoded = f"{_canonical_json(event)}\n".encode("utf-8")
            written = os.write(descriptor, encoded)
            if written != len(encoded):
                raise LedgerIntegrityError("event ledger append was partial")
            os.fsync(descriptor)
            try:
                new_state = self.rebuild_state()
            except Exception as error:
                raise CommittedTransitionError(retried_job_id, "planned") from error
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)
        new_jobs = new_state.get("jobs")
        if isinstance(new_jobs, list):
            for item in new_jobs:
                if isinstance(item, dict) and item.get("job_id") == retried_job_id:
                    return item
        raise LedgerIntegrityError("new retry attempt was not derivable")

    def reconcile(
        self,
        *,
        live_job_ids: set[str],
        receipts_dir: str | Path | None,
        actor: str,
        ts: str,
    ) -> JsonObject:
        state = self.state()
        jobs = state.get("jobs")
        if not isinstance(jobs, list):
            raise ManifestIntegrityError("state jobs must be a list")
        manifest = self.manifest()
        header = manifest.get("header")
        if not isinstance(header, dict):
            raise ManifestIntegrityError("manifest header must be an object")
        results_root_value = header.get("results_root")
        if not isinstance(results_root_value, str):
            raise ManifestIntegrityError("results_root must be a string")
        results_root = Path(results_root_value)
        transitions: list[JsonValue] = []
        for row in jobs:
            if not isinstance(row, dict) or row.get("execution_status") != "running":
                continue
            job_id = row.get("job_id")
            slurm_job_id = row.get("slurm_job_id")
            if not isinstance(job_id, str):
                raise ManifestIntegrityError("state job_id must be a string")
            if job_id in live_job_ids or (
                isinstance(slurm_job_id, str) and slurm_job_id in live_job_ids
            ):
                continue
            artifact_value = row.get("expected_artifact_path")
            if not isinstance(artifact_value, str):
                raise ManifestIntegrityError("expected_artifact_path must be a string")
            artifact_path = results_root / artifact_value
            if artifact_path.is_file():
                target = "completed_unvalidated"
                reason = {
                    "code": "artifact_written",
                    "text": "orphaned scheduler record reconciled from artifact",
                }
                evidence_hash = _sha256_file(artifact_path)
            else:
                target = "failed_execution"
                reason = {
                    "code": "orphaned",
                    "text": "running job has no live scheduler record or artifact",
                }
                evidence_hash = None
            self.transition(
                job_id,
                target,
                actor=actor,
                reason=reason,
                evidence_hash=evidence_hash,
                ts=ts,
            )
            transitions.append({"job_id": job_id, "to": target})
        pending_receipts: list[JsonValue] = []
        if receipts_dir is not None:
            receipt_root = Path(receipts_dir)
            for receipt_path in sorted(receipt_root.glob("*.json")):
                receipt_payload = load_validator_receipt(receipt_path)
                receipt_job_id = receipt_payload.get("job_id")
                verdict = receipt_payload.get("verdict")
                if not isinstance(receipt_job_id, str) or verdict not in _VERDICT_STATES:
                    raise ValidationReceiptError(f"invalid receipt: {receipt_path}")
                try:
                    receipt_job = self.job(receipt_job_id)
                except UnknownJobError as error:
                    raise ValidationReceiptError(
                        f"validator receipt references unknown job: {receipt_path}"
                    ) from error
                if receipt_job.get("execution_status") == "completed_unvalidated":
                    pending_receipts.append(str(receipt_path))
        return {
            "transitions": transitions,
            "pending_validator_receipts": pending_receipts,
            "state": self.state(),
        }

    def freeze(self) -> JsonObject:
        state = self.state()
        jobs = state.get("jobs")
        if not isinstance(jobs, list):
            raise ManifestIntegrityError("state jobs must be a list")
        offending = sorted(
            str(row.get("job_id"))
            for row in jobs
            if isinstance(row, dict)
            and row.get("execution_status") not in TERMINAL_STATES
        )
        if offending:
            raise FreezeError(offending)
        return state

    def validated_jobs(self) -> list[JsonObject]:
        jobs = self.state()["jobs"]
        if not isinstance(jobs, list):
            raise ManifestIntegrityError("state jobs must be a list")
        return [
            row
            for row in jobs
            if isinstance(row, dict)
            and row.get("execution_status") == "validated"
            and row.get("validation_status") == ValidationStatus.COMPLETE.value
        ]
