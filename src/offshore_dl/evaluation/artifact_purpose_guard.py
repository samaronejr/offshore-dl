from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import NotRequired, TypedDict


SMOKE_PURPOSE = "functional_smoke_test_only"


class ArtifactProvenance(TypedDict):
    source_path: str | Path
    campaign_id: NotRequired[str | None]


class ArtifactPurposeError(ValueError):
    pass


_SMOKE_CAMPAIGN = re.compile(r"^rrv1-smoke_")
_APPROVED_ROOTS = frozenset(
    {
        ("results", "pre_fix"),
        ("results", "post_fix"),
        ("results", "hpo"),
        ("results", "stage2_3w"),
        ("hpo", "3w"),
    }
)
_SMOKE_MARKERS = frozenset(
    {
        "claim_eligible",
        "slice_fingerprint",
        "adapter_rule_id",
        "rows_consumed",
        "optimizer_steps",
        "epochs",
        "batches",
        "constructor_kwargs",
        "rf_kwargs",
    }
)

_HPO_FIELDS = frozenset(
    {
        "artifact_kind",
        "hpo_schema_version",
        "trial_metric_schema_version",
        "validation_status",
        "claim_grade",
        "hpo",
        "selection_metric",
        "test_metrics",
        "cv_aggregate",
        "split_metadata",
        "best_kwargs",
        "baseline_kwargs",
        "model_shape_metadata",
        "effective_execution",
        "source_commit",
        "repository_snapshot_sha256",
        "campaign_id",
        "preprocessing_profile",
    }
)
_FORECASTING_FIELDS = frozenset(
    {
        "well_mode",
        "selected_wells",
        "selection_fingerprint",
        "data_fingerprint",
        "preprocessing_fingerprint",
        "split_contract",
        "split_fingerprint",
        "dataset",
        "horizon",
        "status",
        "test_metrics",
        "cv_aggregate",
        "n_train",
        "n_test",
        "test_indices",
        "test_predictions",
        "test_targets",
        "n_cv_folds",
        "cv_fold_results",
        "campaign_id",
        "preprocessing_profile",
        "evaluation_track",
        "result_schema_version",
    }
)
_FKMAD_FIELDS = frozenset(
    {
        "hpo",
        "fixed_param_evaluation",
        "test_metrics",
        "cv_aggregate",
        "split_metadata",
        "baseline_kwargs",
        "best_kwargs",
        "status",
    }
)


def _parts(path: str | Path) -> tuple[str, ...]:
    normalized = str(path).replace("\\", "/")
    return tuple(part for part in PurePosixPath(normalized).parts if part not in {"/", ""})


def _contains_parts(parts: tuple[str, ...], expected: tuple[str, ...]) -> bool:
    size = len(expected)
    return any(parts[index : index + size] == expected for index in range(len(parts) - size + 1))


def _approved_legacy_path(path: str | Path) -> bool:
    parts = _parts(path)
    return any(_contains_parts(parts, root) for root in _APPROVED_ROOTS)


def _smoke_path(path: str | Path) -> bool:
    normalized = "/" + "/".join(_parts(path))
    return "/task-f-smoke/" in normalized + "/" or normalized.endswith(".smoke.json")


def _has_smoke_marker(value: object) -> bool:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in _SMOKE_MARKERS or (key == "claim_grade" and child is False):
                return True
            if _has_smoke_marker(child):
                return True
    elif isinstance(value, list):
        return any(_has_smoke_marker(child) for child in value)
    return False


def _closed_hpo(payload: Mapping[str, object]) -> bool:
    hpo = payload.get("hpo")
    return (
        set(payload) <= _HPO_FIELDS
        and isinstance(hpo, Mapping)
        and isinstance(hpo.get("trials"), list)
        and bool(hpo["trials"])
        and isinstance(hpo.get("best_params"), Mapping)
        and bool(hpo["best_params"])
        and isinstance(payload.get("test_metrics"), Mapping)
        and bool(payload["test_metrics"])
        and isinstance(payload.get("cv_aggregate"), Mapping)
        and bool(payload["cv_aggregate"])
    )


def _closed_forecasting(payload: Mapping[str, object]) -> bool:
    return (
        set(payload) <= _FORECASTING_FIELDS
        and isinstance(payload.get("horizon"), int)
        and not isinstance(payload.get("horizon"), bool)
        and payload.get("well_mode") in {"multi_well", "per_well"}
        and isinstance(payload.get("test_predictions"), list)
        and isinstance(payload.get("test_targets"), list)
        and isinstance(payload.get("test_metrics"), Mapping)
    )


def _closed_fkmad(payload: Mapping[str, object]) -> bool:
    fixed = payload.get("fixed_param_evaluation")
    split = payload.get("split_metadata")
    return (
        set(payload) <= _FKMAD_FIELDS
        and isinstance(fixed, Mapping)
        and isinstance(fixed.get("seed"), int)
        and not isinstance(fixed.get("seed"), bool)
        and isinstance(split, Mapping)
        and isinstance(split.get("n_cv_folds"), int)
        and not isinstance(split.get("n_cv_folds"), bool)
        and isinstance(payload.get("cv_aggregate"), Mapping)
        and bool(payload["cv_aggregate"])
    )


_CLOSED_SCHEMAS = {
    "hpo_summary": _closed_hpo,
    "forecasting_aggregation": _closed_forecasting,
    "fkmad_confirmatory": _closed_fkmad,
    "three_w_publication": _closed_hpo,
}


def reject_non_claim_artifact(
    payload: Mapping[str, object],
    consumer: str,
    provenance: ArtifactProvenance,
    legacy_pre_smoke: bool = False,
) -> None:
    """Reject smoke evidence and admit absent-purpose legacy evidence narrowly."""
    schema = _CLOSED_SCHEMAS.get(consumer)
    if schema is None:
        raise ArtifactPurposeError(f"unknown artifact consumer: {consumer}")
    source_path = provenance.get("source_path")
    campaign_id = provenance.get("campaign_id")
    if not isinstance(source_path, (str, Path)):
        raise ArtifactPurposeError("artifact provenance requires source_path")
    if campaign_id is not None and not isinstance(campaign_id, str):
        raise ArtifactPurposeError("artifact provenance campaign_id must be a string or None")
    if payload.get("artifact_purpose") == SMOKE_PURPOSE:
        raise ArtifactPurposeError("functional smoke artifacts are not claim eligible")
    if campaign_id is not None and _SMOKE_CAMPAIGN.match(campaign_id):
        raise ArtifactPurposeError("smoke campaign artifacts are not claim eligible")
    if _smoke_path(source_path):
        raise ArtifactPurposeError("smoke-path artifacts are not claim eligible")
    if _has_smoke_marker(payload):
        raise ArtifactPurposeError("smoke-shaped artifacts are not claim eligible")
    if "artifact_purpose" in payload:
        return
    if not legacy_pre_smoke:
        raise ArtifactPurposeError("artifact purpose is absent")
    if not _approved_legacy_path(source_path):
        raise ArtifactPurposeError("absent-purpose artifact is outside approved legacy roots")
    if not schema(payload):
        raise ArtifactPurposeError("absent-purpose artifact does not match the closed legacy schema")
