"""Artifact and receipt boundary parsing for forecasting repair selection."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..data.forecasting_profile_artifact import governed_profile_mismatches
from ..evaluation.scalar_metric import JsonObject, JsonValue
from .forecasting_repair_selection_types import (
    MODELS,
    PROFILE_LABEL,
    PROFILE_MAP,
    SELECTION_PROVENANCE,
    Cell,
    SelectionInputError,
    SelectionRow,
    finite,
    mapping,
    read_json,
)


def _finite_array(value: JsonValue | None) -> bool:
    return isinstance(value, list) and bool(value) and all(
        _finite_array(item) if isinstance(item, list) else finite(item) is not None
        for item in value
    )


def _profile(payload: JsonObject) -> str | None:
    preprocessing = mapping(payload.get("preprocessing_metadata")) or {}
    campaign = mapping(payload.get("campaign")) or {}
    names = {
        name
        for name in (
            payload.get("preprocessing_profile"),
            preprocessing.get("preprocessing_profile"),
            campaign.get("preprocessing_profile"),
        )
        if isinstance(name, str)
    }
    if len(names) != 1:
        return None
    name = next(iter(names))
    return PROFILE_LABEL.get(name) or (name if name in PROFILE_MAP else None)


def _parse_row(payload: JsonObject, path: Path) -> SelectionRow:
    profile = _profile(payload)
    metrics = mapping(payload.get("test_metrics"))
    dataset, model, mode, well = (
        payload.get(key) for key in ("dataset", "model", "mode", "well")
    )
    horizon = payload.get("horizon")
    mase_value = metrics.get("effective_mase", metrics.get("mase")) if metrics else None
    mae = finite(metrics.get("mae") if metrics else None)
    rmse = finite(metrics.get("rmse") if metrics else None)
    mase = finite(mase_value)
    if (
        profile is None
        or not isinstance(dataset, str)
        or not isinstance(model, str)
        or model not in MODELS
        or not isinstance(mode, str)
        or not isinstance(well, str)
        or not isinstance(horizon, int)
        or isinstance(horizon, bool)
        or metrics is None
        or mae is None
        or rmse is None
        or mase is None
    ):
        raise SelectionInputError(f"ineligible screening artifact: {path}")
    selected = payload.get("selected_wells")
    if not isinstance(selected, list) or not all(
        isinstance(item, str) for item in selected
    ):
        raise SelectionInputError(f"invalid selected_wells: {path}")
    selected_wells = tuple(item for item in selected if isinstance(item, str))
    profile_mismatches = governed_profile_mismatches(payload, selected_wells)
    if profile_mismatches:
        raise SelectionInputError(f"invalid profile metadata: {path}")
    if not (
        payload.get("status") == "ok"
        and metrics.get("mase_denominator_source") in {"grouped_train", "train_flat"}
        and metrics.get("mase_valid") is True
        and metrics.get("mase_uses_y_train") is True
        and metrics.get("effective_mase_provenance") in SELECTION_PROVENANCE
        and _finite_array(payload.get("test_predictions"))
        and payload.get("screening_only") is True
        and payload.get("claim_grade") is False
        and payload.get("promotion_allowed") is False
    ):
        raise SelectionInputError(f"ineligible screening artifact: {path}")
    if (mode == "multi_well" and well) or (
        mode == "per_well" and (not well or selected != [well])
    ):
        raise SelectionInputError(f"invalid atomic scenario identity: {path}")
    resolved = path.resolve()
    return SelectionRow(
        profile,
        model,
        (dataset, horizon, mode, well),
        mae,
        rmse,
        mase,
        payload,
        resolved,
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def _valid_receipt(payload: JsonObject, row: SelectionRow) -> bool:
    return (
        payload.get("exit_code") == 0
        and payload.get("artifact_sha256") == row.sha256
        and payload.get("preprocessing_profile") in {
            row.profile,
            PROFILE_MAP[row.profile],
        }
        and payload.get("split_fingerprint") == row.values.get("split_fingerprint")
        and payload.get("source_commit") == row.values.get("source_commit")
        and payload.get("screening_only") is True
        and payload.get("claim_grade") is False
        and payload.get("promotion_allowed") is False
    )


def load_selection_rows(
    root: Path,
    *,
    require_receipts: bool,
) -> tuple[dict[Cell, SelectionRow], list[str], list[JsonValue], list[JsonValue]]:
    """Load eligible artifacts and enforce one receipt per SD artifact identity."""
    rows: dict[Cell, SelectionRow] = {}
    errors: list[str] = []
    receipts: list[JsonValue] = []
    receipt_payloads: list[tuple[Path, JsonObject]] = []
    for path in sorted(root.rglob("*.json")) if root.exists() else ():
        try:
            payload = read_json(path)
        except SelectionInputError as exc:
            errors.append(str(exc))
            continue
        if "artifact_path" in payload and "exit_code" in payload:
            receipt_payloads.append((path, payload))
            continue
        if not (
            {"dataset", "model", "test_metrics", "preprocessing_profile"}
            & payload.keys()
        ):
            continue
        try:
            row = _parse_row(payload, path)
        except SelectionInputError as exc:
            errors.append(str(exc))
            continue
        key = (row.profile, row.model, row.scenario)
        if key in rows:
            errors.append(f"duplicate artifact: {key}")
        else:
            rows[key] = row
    if require_receipts:
        by_path = {row.path: (key, row) for key, row in rows.items()}
        validated: set[Cell] = set()
        for receipt_path, payload in receipt_payloads:
            artifact_path = payload.get("artifact_path")
            if not isinstance(artifact_path, str):
                errors.append(f"invalid SD receipt artifact_path: {receipt_path}")
                continue
            entry = by_path.get(Path(artifact_path).resolve())
            if entry is None or not _valid_receipt(payload, entry[1]):
                errors.append(f"invalid SD receipt: {receipt_path}")
                continue
            if entry[0] in validated:
                errors.append(f"duplicate SD receipt: {entry[0]}")
                continue
            validated.add(entry[0])
            receipts.append(
                {
                    "path": str(receipt_path.resolve()),
                    "sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
                }
            )
        rows = {key: row for key, row in rows.items() if key in validated}
    identities: list[JsonValue] = [
        {"path": str(row.path), "sha256": row.sha256}
        for row in sorted(rows.values(), key=lambda item: str(item.path))
    ]
    return rows, errors, identities, receipts
