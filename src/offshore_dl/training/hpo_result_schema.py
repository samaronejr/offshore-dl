"""Strict typed envelopes for claim-sensitive benchmark result artifacts."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum, unique
from typing import Final, Never, TypeAlias, assert_never, final

from offshore_dl.evaluation.aggregation import (
    CV_AGGREGATE_SCHEMA_VERSION as _CV_AGGREGATE_SCHEMA_VERSION,
)
from offshore_dl.evaluation.aggregation import (
    AggregationContractError,
    CvAggregate,
    JsonValue,
    parse_cv_aggregate,
)
from offshore_dl.evaluation.scalar_metric import is_json_object
from offshore_dl.training.hpo_claim_parser import (
    HpoClaimContractError,
    parse_hpo_claim_fields,
)
from offshore_dl.training.validation_status import ValidationStatus

HPO_SCHEMA_VERSION: Final = 2
TRIAL_METRIC_SCHEMA_VERSION: Final = 1
CV_AGGREGATE_SCHEMA_VERSION: Final = _CV_AGGREGATE_SCHEMA_VERSION


@unique
class ArtifactKind(StrEnum):
    HPO_MODEL_RESULT = "hpo_model_result"
    HPO_CAMPAIGN_SUMMARY = "hpo_campaign_summary"
    HPO_ERROR = "hpo_error"
    FIXED_PARAMETER_RESULT = "fixed_parameter_result"
    PREDICTION_MODEL_RESULT = "prediction_model_result"
    ENSEMBLE_RESULT = "ensemble_result"


@final
class ResultContractError(Exception):
    """Typed result-envelope boundary failure."""

    __slots__ = ("code", "field", "detail")

    code: str
    field: str
    detail: str

    def __init__(self, code: str, field: str, detail: str) -> None:
        super().__init__(f"{code}: {field}: {detail}")
        self.code = code
        self.field = field
        self.detail = detail


JsonObject: TypeAlias = dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class ParsedResultArtifact:
    artifact_kind: ArtifactKind
    validation_status: ValidationStatus
    claim_grade: bool
    cv_aggregate: CvAggregate | None
    hpo_schema_version: int | None = None
    trial_metric_schema_version: int | None = None

    def to_payload(self) -> JsonObject:
        payload: JsonObject = {
            "artifact_kind": self.artifact_kind.value,
            "validation_status": self.validation_status.value,
            "claim_grade": self.claim_grade,
        }
        if self.cv_aggregate is not None:
            payload["cv_aggregate"] = dict(self.cv_aggregate)
        match self.artifact_kind:
            case ArtifactKind.HPO_MODEL_RESULT:
                payload["hpo_schema_version"] = self.hpo_schema_version
                payload["trial_metric_schema_version"] = (
                    self.trial_metric_schema_version
                )
            case ArtifactKind.HPO_CAMPAIGN_SUMMARY | ArtifactKind.HPO_ERROR:
                payload["hpo_schema_version"] = self.hpo_schema_version
            case (
                ArtifactKind.FIXED_PARAMETER_RESULT
                | ArtifactKind.PREDICTION_MODEL_RESULT
                | ArtifactKind.ENSEMBLE_RESULT
            ):
                pass
            case unreachable:
                assert_never(unreachable)
        return payload


@dataclass(frozen=True, slots=True)
class HpoContractIssue:
    code: str
    field: str
    detail: str


@dataclass(frozen=True, slots=True)
class ClaimGradeHpoResult:
    payload: JsonObject
    primary_metric: str
    complete_trial_count: int
    cv_aggregate: CvAggregate
    best_params: JsonObject
    best_value: float
    trial_count: int


@dataclass(frozen=True, slots=True)
class IncompleteHpoResult:
    issues: tuple[HpoContractIssue, ...]


_BASE_FIELDS: Final = frozenset({"artifact_kind", "validation_status", "claim_grade"})
_OPTIONAL_FIELDS: Final = frozenset({"cv_aggregate"})


def _fail(code: str, field: str, detail: str) -> Never:
    raise ResultContractError(code=code, field=field, detail=detail)


def _required_fields(kind: ArtifactKind) -> frozenset[str]:
    match kind:
        case ArtifactKind.HPO_MODEL_RESULT:
            return _BASE_FIELDS | {
                "hpo_schema_version",
                "trial_metric_schema_version",
            }
        case ArtifactKind.HPO_CAMPAIGN_SUMMARY | ArtifactKind.HPO_ERROR:
            return _BASE_FIELDS | {"hpo_schema_version"}
        case (
            ArtifactKind.FIXED_PARAMETER_RESULT
            | ArtifactKind.PREDICTION_MODEL_RESULT
            | ArtifactKind.ENSEMBLE_RESULT
        ):
            return _BASE_FIELDS
        case unreachable:
            assert_never(unreachable)


def _parse_kind(value: JsonValue | None) -> ArtifactKind:
    match value:
        case str():
            try:
                return ArtifactKind(value)
            except ValueError:
                _fail("unknown_artifact_kind", "artifact_kind", value)
        case _:
            _fail("invalid_type", "artifact_kind", "expected string")


def _parse_status(value: JsonValue | None) -> ValidationStatus:
    match value:
        case str():
            try:
                return ValidationStatus(value)
            except ValueError:
                _fail("unknown_validation_status", "validation_status", value)
        case _:
            _fail("invalid_type", "validation_status", "expected string")


def _parse_bool(value: JsonValue | None, field: str) -> bool:
    match value:
        case bool():
            return value
        case _:
            _fail("invalid_type", field, "expected boolean")


def _parse_version(payload: Mapping[str, JsonValue], field: str, expected: int) -> int:
    value = payload.get(field)
    match value:
        case bool():
            _fail("invalid_type", field, "boolean is not a schema version")
        case int() if value == expected:
            return value
        case int():
            _fail("unsupported_schema_version", field, f"expected {expected}, got {value}")
        case _:
            _fail("invalid_type", field, "expected integer")


def parse_result_artifact(
    payload: Mapping[str, JsonValue],
    *,
    expected_kind: ArtifactKind,
) -> ParsedResultArtifact:
    """Parse an untrusted result envelope and fail closed on contract drift."""
    kind = _parse_kind(payload.get("artifact_kind"))
    if kind is not expected_kind:
        _fail("wrong_artifact_kind", "artifact_kind", f"expected {expected_kind.value}, got {kind.value}")
    required = _required_fields(kind)
    missing = required - payload.keys()
    if missing:
        _fail("missing_fields", "artifact", ",".join(sorted(missing)))
    additional = payload.keys() - (required | _OPTIONAL_FIELDS)
    if additional:
        _fail("additional_fields", "artifact", ",".join(sorted(additional)))
    status = _parse_status(payload.get("validation_status"))
    claim_grade = _parse_bool(payload.get("claim_grade"), "claim_grade")
    if claim_grade and status is not ValidationStatus.COMPLETE:
        _fail("inconsistent_claim_status", "claim_grade", status.value)
    hpo_version = None
    trial_version = None
    match kind:
        case ArtifactKind.HPO_MODEL_RESULT:
            hpo_version = _parse_version(payload, "hpo_schema_version", HPO_SCHEMA_VERSION)
            trial_version = _parse_version(
                payload,
                "trial_metric_schema_version",
                TRIAL_METRIC_SCHEMA_VERSION,
            )
        case ArtifactKind.HPO_CAMPAIGN_SUMMARY:
            hpo_version = _parse_version(payload, "hpo_schema_version", HPO_SCHEMA_VERSION)
        case ArtifactKind.HPO_ERROR:
            if status is ValidationStatus.COMPLETE or claim_grade:
                _fail("inconsistent_claim_status", "hpo_error", status.value)
            hpo_version = _parse_version(payload, "hpo_schema_version", HPO_SCHEMA_VERSION)
        case (
            ArtifactKind.FIXED_PARAMETER_RESULT
            | ArtifactKind.PREDICTION_MODEL_RESULT
            | ArtifactKind.ENSEMBLE_RESULT
        ):
            pass
        case unreachable:
            assert_never(unreachable)
    try:
        cv_aggregate = parse_cv_aggregate(payload.get("cv_aggregate"))
    except AggregationContractError as error:
        raise ResultContractError(
            code=error.code,
            field=error.field,
            detail=error.detail,
        ) from error
    return ParsedResultArtifact(
        artifact_kind=kind,
        validation_status=status,
        claim_grade=claim_grade,
        cv_aggregate=cv_aggregate,
        hpo_schema_version=hpo_version,
        trial_metric_schema_version=trial_version,
    )


def assess_hpo_model_result(
    value: JsonValue,
    *,
    dataset: str,
) -> ClaimGradeHpoResult | IncompleteHpoResult:
    if not is_json_object(value):
        return IncompleteHpoResult(
            (HpoContractIssue("invalid_json_root", "artifact", "expected object"),)
        )
    envelope_fields = _required_fields(ArtifactKind.HPO_MODEL_RESULT)
    envelope = {key: value[key] for key in envelope_fields if key in value}
    try:
        parsed = parse_result_artifact(
            envelope,
            expected_kind=ArtifactKind.HPO_MODEL_RESULT,
        )
        if parsed.validation_status is not ValidationStatus.COMPLETE:
            _fail("noncomplete_validation_status", "validation_status", parsed.validation_status.value)
        if not parsed.claim_grade:
            _fail("not_claim_grade", "claim_grade", "expected true")
        execution = value.get("effective_execution")
        if is_json_object(execution) and "segmentation" in execution:
            _ = parse_segmentation(
                execution["segmentation"],
                finalization_repair=execution.get("finalization_repair"),
            )
        fields = parse_hpo_claim_fields(value, dataset)
    except (ResultContractError, HpoClaimContractError) as error:
        return IncompleteHpoResult(
            (HpoContractIssue(error.code, error.field, error.detail),)
        )
    return ClaimGradeHpoResult(
        payload=value,
        primary_metric=fields.primary_metric,
        complete_trial_count=len(fields.complete_trials),
        cv_aggregate=fields.cv_aggregate,
        best_params=fields.best_params,
        best_value=fields.best_value,
        trial_count=fields.trial_count,
    )


def parse_segmentation(
    value: JsonValue, *, finalization_repair: JsonValue | None = None
) -> JsonObject:
    """Strict operational lineage, as of publication (not scientific identity).

    The current segment has no end time yet. Its checkpoint_after and the final
    sequence identify PREDICTED; the disk validator reconciles PUBLISHED later.
    The containing effective_execution object is intentionally not whitelisted.
    """
    def obj(raw: JsonValue, fields: set[str], field: str) -> JsonObject:
        if not is_json_object(raw):
            _fail("segmentation_type", field, "expected object")
        if raw.keys() != fields:
            _fail("segmentation_fields", field, "missing or unknown keys")
        return raw

    def integer(raw: JsonValue, field: str) -> int:
        if not isinstance(raw, int) or isinstance(raw, bool) or raw < 0:
            _fail("segmentation_type", field, "expected nonnegative integer")
        return raw

    def text(raw: JsonValue, field: str) -> str:
        if not isinstance(raw, str) or not raw:
            _fail("segmentation_type", field, "expected nonempty string")
        return raw

    def timestamp(raw: JsonValue, field: str) -> datetime:
        try:
            parsed = datetime.fromisoformat(text(raw, field))
        except ValueError:
            _fail("segmentation_time", field, "invalid timestamp")
        offset = parsed.utcoffset()
        if offset is None or offset.total_seconds() != 0:
            _fail("segmentation_time", field, "expected UTC timestamp")
        return parsed

    block = obj(value, {"execution_kind", "campaign_id", "segments", "checkpoints",
                        "final_checkpoint_sequence", "terminal_trial_count"}, "segmentation")
    if block["execution_kind"] != "segmented":
        _fail("segmentation_execution_kind", "segmentation", "expected segmented")
    _ = text(block["campaign_id"], "segmentation.campaign_id")
    repaired_segments: set[str] = set()
    if finalization_repair is not None:
        from offshore_dl.finalization_repair import (
            FinalizationRepairError,
            authenticate_repair_provenance,
        )

        if not is_json_object(finalization_repair):
            _fail("segmentation_repair", "finalization_repair", "expected authenticated repair metadata")
        try:
            authorization = authenticate_repair_provenance(
                finalization_repair, text(block["campaign_id"], "segmentation.campaign_id")
            )
        except FinalizationRepairError as error:
            _fail("segmentation_repair", "finalization_repair", str(error))
        repaired_segments = {authorization["failed_receipt"]["segment_id"]} | {
            prior["receipt"]["segment_id"] for prior in authorization.get("prior_failures", [])}
    if integer(block["terminal_trial_count"], "segmentation.terminal_trial_count") != 30:
        _fail("segmentation_terminal_trials", "segmentation", "expected 30 terminal trials")
    checkpoint_fields = {"sequence", "kind", "manifest_sha256"}
    segment_fields = {"sequence", "segment_id", "scheduler_job_id", "disposition",
                      "checkpoint_before", "checkpoint_after", "start_utc", "end_utc", "elapsed_seconds"}
    groups: dict[str, list[JsonObject]] = {}
    for name, fields in (("checkpoints", checkpoint_fields), ("segments", segment_fields)):
        raw = block[name]
        if not isinstance(raw, list) or not raw:
            _fail("segmentation_type", name, "expected nonempty array")
        rows = [obj(item, fields, name) for item in raw]
        previous = -1
        for index, row in enumerate(rows):
            sequence = integer(row["sequence"], name)
            if name == "segments" and sequence != index:
                _fail("segmentation_sequence", name, "segment sequences must be contiguous from 0")
            if name == "checkpoints" and sequence <= previous:
                _fail("segmentation_checkpoint_sequence", name, "checkpoint sequences must be strictly increasing (gaps permitted)")
            previous = sequence
        groups[name] = rows
    checkpoints, segments = groups["checkpoints"], groups["segments"]
    for row in checkpoints:
        if text(row["kind"], "kind") not in {"FOLD_DONE", "TRIAL_DONE", "HPO_DONE", "FINAL_CV_FOLD_DONE",
                               "FINAL_FIT_DONE", "PREDICTED", "PUBLISHED"}:
            _fail("segmentation_checkpoint_kind", "checkpoints", "unknown kind")
        if re.fullmatch(r"[0-9a-f]{64}", text(row["manifest_sha256"], "manifest_sha256")) is None:
            _fail("segmentation_manifest_sha", "checkpoints", "invalid SHA-256")
    final = integer(block["final_checkpoint_sequence"], "final_checkpoint_sequence")
    checkpoint_sequences = {integer(row["sequence"], "sequence") for row in checkpoints}
    if final != checkpoints[-1]["sequence"] or checkpoints[-1]["kind"] != "PREDICTED":
        _fail("segmentation_final_checkpoint", "segmentation", "expected final publication-input checkpoint PREDICTED")
    ids: set[str] = set()
    for index, row in enumerate(segments):
        segment_id = text(row["segment_id"], "segment_id")
        if segment_id in ids:
            _fail("segmentation_segment_id", "segments", "duplicate segment id")
        ids.add(segment_id)
        _ = text(row["scheduler_job_id"], "scheduler_job_id")
        disposition = text(row["disposition"], "disposition")
        repaired_failure = (
            disposition == "FAILED" and segment_id in repaired_segments
            and index < len(segments) - 1
        )
        if disposition not in {"PAUSED", "COMPLETE", "LOST", "KILLED_WALLTIME", "KILLED_EXTERNAL"} and not repaired_failure:
            _fail("segmentation_disposition", "segments", "invalid disposition")
        if index == len(segments) - 1 and row["disposition"] != "COMPLETE":
            _fail("segmentation_final_disposition", "segments", "last disposition must be COMPLETE")
        if index < len(segments) - 1 and row["disposition"] == "COMPLETE":
            _fail("segmentation_final_disposition", "segments", "only last segment can complete")
        for key in ("checkpoint_before", "checkpoint_after"):
            if row[key] is not None and integer(row[key], key) not in checkpoint_sequences:
                _fail("segmentation_checkpoint_reference", key, "unlisted checkpoint")
        start = timestamp(row["start_utc"], "start_utc")
        end, elapsed = row["end_utc"], row["elapsed_seconds"]
        if index == len(segments) - 1:
            if end is not None or elapsed is not None or row["checkpoint_after"] != final:
                _fail("segmentation_publication_time", "segments", "current segment must have null end fields and final checkpoint")
        elif disposition in {"LOST", "KILLED_WALLTIME", "KILLED_EXTERNAL"} and end is None and elapsed is None:
            # An abrupt death has no measured end; do not invent one at recovery.
            pass
        else:
            if timestamp(end, "end_utc") < start:
                _fail("segmentation_time", "segments", "end precedes start")
            if not isinstance(elapsed, (float, int)) or isinstance(elapsed, bool) or not math.isfinite(elapsed) or elapsed < 0:
                _fail("segmentation_time", "elapsed_seconds", "expected finite nonnegative duration")
    return block


def is_claim_grade_hpo_result(value: JsonValue, dataset: str = "3w") -> bool:
    return isinstance(assess_hpo_model_result(value, dataset=dataset), ClaimGradeHpoResult)
