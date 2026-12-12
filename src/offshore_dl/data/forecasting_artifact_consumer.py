from __future__ import annotations

from collections.abc import Mapping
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
from offshore_dl.evaluation.artifact_purpose_guard import (
    ArtifactProvenance,
    ArtifactPurposeError,
)
from offshore_dl.evaluation.scalar_metric import is_json_object, parse_json_value
from offshore_dl.utils.campaign import infer_result_context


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


def forecasting_purpose_provenances(
    payload: Mapping[str, ContractValue], path: Path, results_root: Path,
) -> list[ArtifactProvenance]:
    """Keep path and declared campaigns independent for the canonical guard.

    Reporting metadata may override inferred labels, but cannot erase smoke
    provenance. Check resolved paths too, so aliases cannot grant legacy status.
    """
    campaigns = [payload.get("campaign_id")]
    nested = payload.get("campaign")
    if isinstance(nested, dict):
        campaigns.append(nested.get("campaign_id"))
    provenances: list[ArtifactProvenance] = []
    for source in dict.fromkeys((path, path.resolve())):
        root = results_root if source == path else results_root.resolve()
        inferred = infer_result_context(source, root)["campaign_id"]
        for campaign in [inferred, *campaigns]:
            if campaign is not None and not isinstance(campaign, str):
                raise ArtifactPurposeError("artifact provenance campaign_id must be a string or None")
            provenances.append({"source_path": source, "campaign_id": campaign})
    return provenances


def load_forecasting_artifact_for_consumer(
    cfg: DictConfig,
    path: Path,
    *,
    source_bytes: bytes | None = None,
) -> tuple[dict[str, ContractValue], ForecastingResultIdentity]:
    """Load exact-identity forecasting evidence and validate successful payloads."""
    value = parse_json_value(
        path.read_text(encoding="utf-8")
        if source_bytes is None
        else source_bytes.decode("utf-8")
    )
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
