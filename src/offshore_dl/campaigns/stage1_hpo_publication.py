"""Atomic derived receipt publication for validated Stage-1 federations."""

from __future__ import annotations

import hashlib
from pathlib import Path

from offshore_dl.campaigns.stage1_hpo_authority import (
    STAGE1_MODELS,
    ValidatedStage1Campaign,
    load_federated_campaign,
)
from offshore_dl.evaluation.prediction_artifact_io import create_or_compare
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.evaluation.three_w_identity import canonical_json_bytes


def publish_bundle(path: Path, content: bytes) -> str:
    return create_or_compare(path, content)


def publish_campaign_validation(campaign: ValidatedStage1Campaign) -> Path:
    current = load_federated_campaign(campaign.manifest_path)
    summary: JsonObject = {
        item.model: {
            "artifact_path": str(item.artifact.path),
            "artifact_sha256": item.artifact.sha256,
            "best_value": item.claim.best_value,
        }
        for item in current.artifacts
    }
    summary_sha256 = hashlib.sha256(canonical_json_bytes(summary)).hexdigest()
    bundle_path = current.campaign_root / "stage1_hpo_validation_bundle.json"
    receipt: JsonObject = {
        "schema_version": 1,
        "campaign_id": current.campaign_id,
        "manifest_path": str(current.manifest_path),
        "manifest_sha256": current.manifest_sha256,
        "bundle_path": str(bundle_path),
        "summary_sha256": summary_sha256,
        "models": list(STAGE1_MODELS),
        "promotion_allowed": False,
    }
    bundle: JsonObject = {"receipt": receipt, "summary": summary}
    _ = publish_bundle(bundle_path, canonical_json_bytes(bundle))
    return bundle_path
