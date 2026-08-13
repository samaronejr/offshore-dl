from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import final

from offshore_dl.evaluation.scalar_metric import JsonObject, parse_json_value
from offshore_dl.training.hpo_artifact_writer import (
    artifact_authority_exists,
    base_artifact_path,
    current_artifact_path,
)
from offshore_dl.training.hpo_result_schema import (
    HPO_SCHEMA_VERSION,
    TRIAL_METRIC_SCHEMA_VERSION,
    ClaimGradeHpoResult,
    ResultContractError,
    ValidationStatus,
    assess_hpo_model_result,
)


@final
@dataclass(frozen=True, slots=True)
class HpoSourceState:
    path: Path
    payload: JsonObject | None
    status: ValidationStatus
    reasons: tuple[str, ...]


def _canonical_incomplete(payload: JsonObject) -> bool:
    hpo_version = payload.get("hpo_schema_version")
    trial_version = payload.get("trial_metric_schema_version")
    return (
        payload.get("artifact_kind") == "hpo_model_result"
        and type(hpo_version) is int
        and hpo_version == HPO_SCHEMA_VERSION
        and type(trial_version) is int
        and trial_version == TRIAL_METRIC_SCHEMA_VERSION
        and payload.get("validation_status") == "incomplete"
        and payload.get("claim_grade") is False
    )


def assess_current_hpo_source(path: Path, dataset: str) -> HpoSourceState:
    base = base_artifact_path(path)
    try:
        current = current_artifact_path(base)
        known_authority = artifact_authority_exists(base)
    except ResultContractError as error:
        reason = f"{error.code}:{error.field}"
        return HpoSourceState(base, None, ValidationStatus.INVALID, (reason,))
    if not current.exists():
        if known_authority:
            reason = "authority_source_missing:artifact"
            return HpoSourceState(current, None, ValidationStatus.INVALID, (reason,))
        return HpoSourceState(
            current,
            None,
            ValidationStatus.WAITING,
            ("source_missing:artifact",),
        )
    try:
        value = parse_json_value(current.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        reason = f"invalid_source_json:artifact:{type(error).__name__}"
        return HpoSourceState(current, None, ValidationStatus.INVALID, (reason,))
    if not isinstance(value, dict):
        return HpoSourceState(
            current,
            None,
            ValidationStatus.INVALID,
            ("invalid_json_root:artifact",),
        )
    assessment = assess_hpo_model_result(value, dataset=dataset)
    if isinstance(assessment, ClaimGradeHpoResult):
        return HpoSourceState(current, value, ValidationStatus.COMPLETE, ())
    reasons = tuple(f"{issue.code}:{issue.field}" for issue in assessment.issues)
    status = ValidationStatus.INCOMPLETE if _canonical_incomplete(value) else ValidationStatus.INVALID
    return HpoSourceState(current, value, status, reasons)
