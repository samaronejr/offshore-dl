"""Immutable multi-root authority for the seven-model 3W Stage-1 campaign."""

from __future__ import annotations

import hashlib
from pathlib import Path

from offshore_dl.campaigns.stage1_hpo_manifest import (
    canonical_path,
    parse_artifact_ref,
    parse_identities,
    parse_text,
)
from offshore_dl.campaigns.stage1_hpo_receipts import parse_protocol_evidence
from offshore_dl.campaigns.stage1_hpo_types import (
    ENSEMBLE_MODELS,
    STAGE1_MODELS,
    CampaignAuthority,
    FederatedArtifactRef,
    ImmutableFileRef,
    PredictionRefs,
    SourceIdentity,
    Stage1AuthorityError,
    ValidatedStage1Campaign,
    fail,
)
from offshore_dl.evaluation.prediction_artifact_io import (
    parse_strict_object,
    read_nofollow,
)

__all__ = [
    "ENSEMBLE_MODELS",
    "STAGE1_MODELS",
    "FederatedArtifactRef",
    "ImmutableFileRef",
    "PredictionRefs",
    "SourceIdentity",
    "Stage1AuthorityError",
    "ValidatedStage1Campaign",
    "load_federated_campaign",
]


def load_federated_campaign(manifest_path: Path) -> ValidatedStage1Campaign:
    path = canonical_path(str(manifest_path), "manifest", directory=False)
    content = read_nofollow(path)
    payload = parse_strict_object(content, str(path))
    expected_fields = {
        "schema_version",
        "campaign_id",
        "campaign_root",
        "campaign_status",
        "validation_status",
        "promotion_allowed",
        "protocol",
        "identities",
        "artifacts",
    }
    if set(payload) != expected_fields:
        fail("manifest_fields", "manifest", ",".join(sorted(payload)))
    if (
        payload.get("schema_version") != 1
        or payload.get("campaign_status") != "frozen"
        or payload.get("validation_status") != "valid"
    ):
        fail("campaign_state", "campaign", "expected frozen and valid schema v1")
    if payload.get("promotion_allowed") is not False:
        fail(
            "promotion_policy",
            "promotion_allowed",
            str(payload.get("promotion_allowed")),
        )
    protocol = parse_protocol_evidence(payload.get("protocol"), "protocol")
    common_identities = parse_identities(payload.get("identities"), "identities")
    campaign_id = parse_text(payload.get("campaign_id"), "campaign_id")
    authority = CampaignAuthority(campaign_id, common_identities, protocol)
    raw_artifacts = payload.get("artifacts")
    if not isinstance(raw_artifacts, list):
        fail("invalid_type", "artifacts", "expected array")
    artifacts = tuple(parse_artifact_ref(value, authority) for value in raw_artifacts)
    if tuple(item.model for item in artifacts) != STAGE1_MODELS:
        fail("model_set", "artifacts", str(tuple(item.model for item in artifacts)))
    paths = [item.artifact.path for item in artifacts]
    if len(set(paths)) != len(paths):
        fail("duplicate_ref", "artifacts", "artifact paths must be unique")
    by_model = {item.model: item for item in artifacts}
    if any(by_model[model].prediction is None for model in ENSEMBLE_MODELS) or any(
        by_model[model].prediction is not None
        for model in set(STAGE1_MODELS) - set(ENSEMBLE_MODELS)
    ):
        fail(
            "prediction_set",
            "artifacts",
            "exact ensemble members require prediction refs",
        )
    campaign_root = canonical_path(
        payload.get("campaign_root"),
        "campaign_root",
        directory=True,
    )
    return ValidatedStage1Campaign(
        path,
        hashlib.sha256(content).hexdigest(),
        campaign_id,
        campaign_root,
        artifacts,
    )
