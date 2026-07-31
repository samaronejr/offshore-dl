from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal, TypedDict

from omegaconf import DictConfig

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_selection_identity import ForecastingResultIdentity
from offshore_dl.data.forecasting_split_identity import ContractValue
from offshore_dl.data.forecasting_well_selection import (
    build_forecasting_artifact_contract,
    resolve_forecasting_result_identity,
)
from offshore_dl.evaluation.scalar_metric import is_json_object, parse_json_value


class ForecastingArtifactStatus(StrEnum):
    OK = "ok"
    DIAGNOSTIC = "diagnostic"
    UNAVAILABLE = "unavailable"
    SKIPPED = "skipped"
    ERROR = "error"


class DirectEvaluationClaim(TypedDict):
    status: Literal["ok", "diagnostic"]
    claim_grade: bool
    nonclaim_reason: str | None
    max_samples: int | None


def direct_evaluation_claim(max_samples: int | None) -> DirectEvaluationClaim:
    if max_samples is not None and (
        isinstance(max_samples, bool) or max_samples < 1
    ):
        raise ValueError("max_samples must be a positive integer")
    if max_samples is None:
        return {
            "status": "ok",
            "claim_grade": True,
            "nonclaim_reason": None,
            "max_samples": None,
        }
    return {
        "status": "diagnostic",
        "claim_grade": False,
        "nonclaim_reason": "max_samples",
        "max_samples": max_samples,
    }


def parse_forecasting_artifact_status(
    value: object,
    boundary: str,
) -> ForecastingArtifactStatus:
    if not isinstance(value, str):
        raise FeatureSchemaContractError(
            "invalid_result_status", boundary, "expected an explicit status string"
        )
    try:
        return ForecastingArtifactStatus(value)
    except ValueError as exc:
        raise FeatureSchemaContractError(
            "invalid_result_status", boundary, f"unknown status {value!r}"
        ) from exc


def load_forecasting_artifact_for_consumer(
    cfg: DictConfig,
    path: Path,
) -> tuple[dict[str, ContractValue], ForecastingResultIdentity]:
    """Load exact-identity forecasting evidence and validate successful payloads."""
    value = parse_json_value(path.read_text(encoding="utf-8"))
    if not is_json_object(value):
        raise FeatureSchemaContractError(
            "invalid_result_payload",
            "result_payload",
            "forecasting result payload must be a JSON object",
        )
    identity = resolve_forecasting_result_identity(cfg, value, path)
    status = parse_forecasting_artifact_status(value.get("status"), str(path))
    if status is ForecastingArtifactStatus.OK:
        artifact = build_forecasting_artifact_contract(
            identity.selection,
            identity.horizon,
        )
        _ = artifact.validate_existing(value, path)
    return value, identity
