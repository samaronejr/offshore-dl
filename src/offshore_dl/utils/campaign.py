"""Campaign metadata helpers for forecasting result artifacts.

The forecasting benchmark historically used a flat ``<model>/<result>.json``
layout. New campaign runs may nest results as
``<campaign>/<profile>/<track>/<model>/<result>.json`` or, when the supplied
root is already campaign-scoped, ``<profile>/<track>/<model>/<result>.json``.
These helpers keep path inference additive so legacy artifacts remain valid.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

LEGACY_ROOT_NAMES = {"results", "pre_fix", "post_fix"}
DEFAULT_FORECASTING_CAMPAIGN_ID = "forecast_preproc_202606"
DEFAULT_RESULT_SCHEMA_VERSION = "forecast_campaign_v1"
DEFAULT_EVALUATION_TRACK = "all_period"
DEFAULT_PREPROCESSING_PROFILE = "A0_current_baseline"
VALID_EVALUATION_TRACKS = ("all_period", "productive_filtered")
CAMPAIGN_METADATA_KEYS = (
    "campaign_id",
    "preprocessing_profile",
    "evaluation_track",
    "scaler_profile",
    "feature_bank_version",
    "transform_fit_scope",
    "result_schema_version",
)


def _clean(value: Any) -> str:
    return "" if value in (None, "") else str(value)


def build_campaign_metadata(
    *,
    campaign_id: str | None = None,
    preprocessing_profile: str | None = None,
    evaluation_track: str | None = None,
    scaler_profile: str | None = None,
    feature_bank_version: str | None = None,
    transform_fit_scope: str | None = None,
    result_schema_version: str | None = None,
) -> dict[str, str]:
    """Return normalized additive campaign metadata.

    With no campaign/profile/track inputs this returns empty fields, preserving
    legacy result semantics. Any explicit campaign/profile/track input enables
    campaign mode and fills defensible defaults for omitted campaign fields.
    """
    enabled = any(
        _clean(value)
        for value in (campaign_id, preprocessing_profile, evaluation_track)
    )
    if not enabled:
        return {key: "" for key in CAMPAIGN_METADATA_KEYS}

    track = evaluation_track or DEFAULT_EVALUATION_TRACK
    if track not in VALID_EVALUATION_TRACKS:
        msg = (
            f"evaluation_track must be one of {VALID_EVALUATION_TRACKS}, "
            f"got {track!r}"
        )
        raise ValueError(msg)

    profile = preprocessing_profile or DEFAULT_PREPROCESSING_PROFILE
    fit_scope = transform_fit_scope
    if fit_scope is None:
        fit_scope = "none" if profile == DEFAULT_PREPROCESSING_PROFILE else "train_only"

    return {
        "campaign_id": campaign_id or DEFAULT_FORECASTING_CAMPAIGN_ID,
        "preprocessing_profile": profile,
        "evaluation_track": track,
        "scaler_profile": scaler_profile or (
            "none" if profile == DEFAULT_PREPROCESSING_PROFILE else profile
        ),
        "feature_bank_version": feature_bank_version or "none",
        "transform_fit_scope": fit_scope,
        "result_schema_version": result_schema_version or DEFAULT_RESULT_SCHEMA_VERSION,
    }


def campaign_enabled(metadata: dict[str, str] | None) -> bool:
    """Return True when campaign metadata should affect paths/JSON."""
    if not metadata:
        return False
    return any(_clean(metadata.get(key)) for key in CAMPAIGN_METADATA_KEYS)


def preprocessing_profile_requires_transform(metadata: dict[str, str] | None) -> bool:
    """Return True when the profile represents an actual window transform."""
    if not metadata:
        return False
    profile = _clean(metadata.get("preprocessing_profile"))
    return bool(profile) and profile != DEFAULT_PREPROCESSING_PROFILE


def validate_zero_shot_preprocessing_metadata(
    metadata: dict[str, str] | None,
    *,
    model_name: str,
) -> None:
    """Reject zero-shot FM runs that would mislabel untransformed windows.

    The current preprocessing integration is split-fitted inside trained-model
    runners.  Zero-shot foundation-model paths evaluate raw dataset windows, so
    only the baseline/no-transform profile is valid until an explicit FM
    transform adapter is implemented.
    """
    if not preprocessing_profile_requires_transform(metadata):
        return
    profile = _clean(metadata.get("preprocessing_profile"))
    msg = (
        f"Zero-shot forecasting model {model_name!r} cannot use "
        f"preprocessing_profile={profile!r}: FM production paths evaluate raw "
        "dataset windows. Use A0_current_baseline for FM models or run a "
        "trained forecasting model with split-fitted preprocessing."
    )
    raise ValueError(msg)


def campaign_output_root(
    results_dir: str | Path,
    metadata: dict[str, str] | None,
) -> Path:
    """Return the non-destructive output root for campaign or legacy runs."""
    root = Path(results_dir)
    if not campaign_enabled(metadata):
        return root
    campaign_id = _clean(metadata.get("campaign_id"))
    profile = _clean(metadata.get("preprocessing_profile")) or DEFAULT_PREPROCESSING_PROFILE
    track = _clean(metadata.get("evaluation_track")) or DEFAULT_EVALUATION_TRACK
    return root / campaign_id / profile / track


def track_filter_shutdowns(evaluation_track: str | None) -> bool:
    """Return whether a campaign evaluation track should filter shutdown windows."""
    if not evaluation_track:
        return False
    if evaluation_track not in VALID_EVALUATION_TRACKS:
        msg = (
            f"evaluation_track must be one of {VALID_EVALUATION_TRACKS}, "
            f"got {evaluation_track!r}"
        )
        raise ValueError(msg)
    return evaluation_track == "productive_filtered"


def attach_campaign_metadata(
    result: dict[str, Any],
    metadata: dict[str, str] | None,
    *,
    output_path: str | Path | None = None,
    model_shape_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach additive campaign/schema fields to a result payload in-place."""
    if model_shape_metadata is not None:
        result["model_shape_metadata"] = model_shape_metadata

    if not campaign_enabled(metadata):
        return result

    campaign = {key: _clean(metadata.get(key)) for key in CAMPAIGN_METADATA_KEYS}
    for key, value in campaign.items():
        result[key] = value
    result["campaign"] = campaign.copy()
    if output_path is not None:
        result["output_path"] = str(output_path)
    return result


def _payload_value(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key, "")
    if value in (None, "") and isinstance(payload.get("campaign"), dict):
        value = payload["campaign"].get(key, "")
    return "" if value in (None, "") else str(value)


def infer_result_context(
    path: str | Path,
    results_root: str | Path,
    payload: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Infer model/campaign context for a forecasting result JSON path.

    Payload metadata wins over path inference. Path inference is intentionally
    conservative: legacy ``model/file.json`` remains campaign-empty, while
    nested campaign layouts populate profile/track/campaign fields when the
    directory depth makes that unambiguous.
    """
    path = Path(path)
    root = Path(results_root)
    payload = payload or {}
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        rel_parts = path.parts

    context = {key: _payload_value(payload, key) for key in CAMPAIGN_METADATA_KEYS}
    model = ""
    if len(rel_parts) >= 2:
        model = rel_parts[-2]

    # Layouts:
    #   model/file.json                                      -> legacy
    #   profile/track/model/file.json                       -> campaign root supplied
    #   campaign_id/profile/track/model/file.json           -> mixed root supplied
    if len(rel_parts) >= 4:
        context["preprocessing_profile"] = context["preprocessing_profile"] or rel_parts[-4]
        context["evaluation_track"] = context["evaluation_track"] or rel_parts[-3]
        if len(rel_parts) >= 5:
            context["campaign_id"] = context["campaign_id"] or rel_parts[-5]
        elif root.name not in LEGACY_ROOT_NAMES:
            context["campaign_id"] = context["campaign_id"] or root.name

    context["model"] = model
    return context
