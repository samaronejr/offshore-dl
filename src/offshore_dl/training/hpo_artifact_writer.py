from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Final

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
)
from offshore_dl.training.hpo_result_schema import (
    ClaimGradeHpoResult,
    HPO_SCHEMA_VERSION,
    ResultContractError,
    TRIAL_METRIC_SCHEMA_VERSION,
    assess_hpo_model_result,
)
from offshore_dl.training.hpo_atomic_writer import (
    PendingJsonPublication as PendingJsonPublication,
    atomic_write_json as atomic_write_json,
)

logger = logging.getLogger(__name__)

_RESERVED_CLAIM_ENVELOPE: Final[tuple[tuple[str, str | int | bool], ...]] = (
    ("artifact_kind", "hpo_model_result"),
    ("hpo_schema_version", HPO_SCHEMA_VERSION),
    ("trial_metric_schema_version", TRIAL_METRIC_SCHEMA_VERSION),
    ("validation_status", "complete"),
    ("claim_grade", True),
)


def resolve_output_dir(output_dir: str | Path) -> Path:
    return Path(output_dir)


def result_dir(
    output_dir: Path,
    dataset: str,
    campaign_id: str | None,
    preprocessing_profile: str | None = None,
    evaluation_track: str | None = None,
) -> Path:
    base = output_dir / dataset
    if not campaign_id:
        return base
    path = base / campaign_id
    if dataset == "3w" and preprocessing_profile:
        return path / preprocessing_profile
    if preprocessing_profile and evaluation_track:
        path = path / preprocessing_profile / evaluation_track
    return path


def storage_safe(value: str | None) -> str:
    if value in (None, ""):
        return ""
    token = str(value)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in token)
    return safe.strip("_") or "empty"


def load_json(path: Path) -> JsonObject | None:
    try:
        value = parse_json_value(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return value if is_json_object(value) else None


def _reserved_value_matches(
    value: JsonValue,
    expected: str | int | bool,
) -> bool:
    if isinstance(expected, bool):
        return isinstance(value, bool) and value is expected
    if isinstance(expected, int):
        return isinstance(value, int) and not isinstance(value, bool) and value == expected
    return isinstance(value, str) and value == expected


def claim_grade_payload(value: JsonValue, dataset: str) -> JsonObject:
    if not is_json_object(value):
        raise ResultContractError("invalid_json_root", "artifact", "expected object")
    payload = dict(value)
    for field, expected in _RESERVED_CLAIM_ENVELOPE:
        if field in payload and not _reserved_value_matches(payload[field], expected):
            raise ResultContractError(
                "conflicting_reserved_metadata",
                field,
                f"expected {expected!r}, got {payload[field]!r}",
            )
    for field, expected in _RESERVED_CLAIM_ENVELOPE:
        if field not in payload:
            payload[field] = expected
    assessment = assess_hpo_model_result(payload, dataset=dataset)
    if isinstance(assessment, ClaimGradeHpoResult):
        return payload
    if assessment.issues:
        issue = assessment.issues[0]
        raise ResultContractError(issue.code, issue.field, issue.detail)
    raise ResultContractError(
        "incomplete_hpo_result",
        "artifact",
        "missing diagnostic issue",
    )


def _hpo_error_fields(
    error: Exception | KeyboardInterrupt,
) -> tuple[str, str, str]:
    if isinstance(error, ResultContractError):
        return error.code, error.field, error.detail
    if isinstance(error, KeyboardInterrupt):
        return "producer_interrupted", "artifact", "HPO producer interrupted"
    return "producer_failure", "artifact", str(error)


def hpo_error_payload(
    error: Exception | KeyboardInterrupt,
    *,
    elapsed: float,
    path: Path,
) -> JsonObject:
    code, field, detail = _hpo_error_fields(error)
    return {
        "artifact_kind": "hpo_error",
        "hpo_schema_version": HPO_SCHEMA_VERSION,
        "validation_status": "invalid",
        "claim_grade": False,
        "error": {
            "code": code,
            "field": field,
            "detail": detail,
            "exception_type": type(error).__name__,
        },
        "elapsed": round(elapsed, 1),
        "path": str(path),
    }


def diagnostic_error_path(path: Path) -> Path:
    return path.with_suffix(".error.json")


def _versioned_claim_path(path: Path, sequence: int) -> Path:
    sequence_suffix = "" if sequence == 1 else f"-{sequence}"
    return path.with_name(
        f"{path.stem}.hpo-v{HPO_SCHEMA_VERSION}{sequence_suffix}{path.suffix}"
    )


def existing_claim_grade_path(path: Path, dataset: str) -> Path | None:
    existing = None
    if path.exists():
        assessment = assess_hpo_model_result(load_json(path), dataset=dataset)
        if isinstance(assessment, ClaimGradeHpoResult):
            existing = path

    sequence = 1
    while True:
        candidate = _versioned_claim_path(path, sequence)
        if not candidate.exists():
            return existing
        assessment = assess_hpo_model_result(load_json(candidate), dataset=dataset)
        if isinstance(assessment, ClaimGradeHpoResult):
            existing = candidate
        sequence += 1


def claim_grade_output_path(path: Path) -> Path:
    if not path.exists():
        return path

    sequence = 1
    while True:
        candidate = _versioned_claim_path(path, sequence)
        if not candidate.exists():
            return candidate
        sequence += 1


def should_skip_existing(path: Path, dataset: str, skip_existing: bool) -> bool:
    if not skip_existing or not path.exists():
        return False
    assessment = assess_hpo_model_result(load_json(path), dataset=dataset)
    if isinstance(assessment, ClaimGradeHpoResult):
        logger.info("Skipping complete result: %s", path)
        return True
    diagnostic = ",".join(
        f"{issue.code}:{issue.field}" for issue in assessment.issues
    )
    if os.environ.get("ALLOW_INCOMPLETE") == "1":
        logger.warning(
            "ALLOW_INCOMPLETE=1 diagnostics only; not skipping %s: %s",
            path,
            diagnostic,
        )
    else:
        logger.warning(
            "Existing artifact is incomplete/invalid; rerunning %s: %s",
            path,
            diagnostic,
        )
    return False
