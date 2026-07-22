"""Strict typed envelopes for claim-sensitive benchmark result artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum, unique
from typing import Final, Never, TypeAlias, assert_never, final

from offshore_dl.evaluation.aggregation import (
    AggregationContractError,
    CV_AGGREGATE_SCHEMA_VERSION as _CV_AGGREGATE_SCHEMA_VERSION,
    CvAggregate,
    JsonValue,
    parse_cv_aggregate,
)
from offshore_dl.evaluation.scalar_metric import is_json_object
from offshore_dl.training.hpo_claim_parser import (
    HpoClaimContractError,
    parse_hpo_claim_fields,
)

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


@unique
class ValidationStatus(StrEnum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    INVALID = "invalid"
    WAITING = "waiting"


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


def is_claim_grade_hpo_result(value: JsonValue, dataset: str = "3w") -> bool:
    return isinstance(assess_hpo_model_result(value, dataset=dataset), ClaimGradeHpoResult)
