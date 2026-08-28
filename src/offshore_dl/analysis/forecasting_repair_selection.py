"""Public evaluator for the preregistered forecasting repair selection rule."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..evaluation.scalar_metric import JsonObject
from ..utils.atomic_output import atomic_write_text
from .forecasting_repair_selection_gates import (
    compare_cross_venue,
    evaluate_local_gates,
)
from .forecasting_repair_selection_input import load_selection_rows
from .forecasting_repair_selection_reporting import (
    dataset_decisions,
    secondary_report,
)
from .forecasting_repair_selection_types import (
    MODELS,
    PROFILE_MAP,
    SelectionInputError,
    SelectionSpec,
    parse_selection_spec,
)

__all__ = ["SelectionInputError", "evaluate_selection", "write_selection"]


def _with_hash(payload: JsonObject) -> JsonObject:
    result = dict(payload)
    encoded = json.dumps(
        result,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    result["decision_hash"] = hashlib.sha256(encoded).hexdigest()
    return result


def _base_result(
    screening_root: Path,
    spec: SelectionSpec,
) -> tuple[JsonObject, str, list[str]]:
    rows, errors, identities, _receipts = load_selection_rows(
        screening_root,
        require_receipts=False,
    )
    candidates, winner, integrity, reasons = evaluate_local_gates(rows, spec)
    if errors:
        integrity["evidence_complete"] = False
        reasons, winner = ["evidence_incomplete"], "none"
    base: JsonObject = {
        "schema": "forecasting_repair_selection",
        "schema_version": 1,
        "profile_map": dict(PROFILE_MAP),
        "models": list(MODELS),
        "evaluation_track": "all_period",
        "thresholds": {
            "g50_min": spec.g50_min,
            "g90_min": spec.g90_min,
            "dataset_median_mae_regression_max": spec.mae_max,
            "finite_epsilon": spec.epsilon,
            "quantile_method": spec.quantile_method,
        },
        "input_identity": {
            "screening_root": str(screening_root.resolve()),
            "artifacts": identities,
        },
        "integrity": integrity,
        "candidates": candidates,
        "local_gate_table": candidates,
        "hold_reasons": list(reasons),
        "dataset_specific": dataset_decisions(rows, spec, winner),
        "secondary_report": secondary_report(rows),
        "statistical_caveats": {
            "single_seed": 42,
            "scenarios_per_model": 5,
            "linear_p90_over_five": (
                "0.4*x[3] + 0.6*x[4]; dominated by the largest observation"
            ),
            "training_stochasticity_replicates": 0,
        },
    }
    return base, winner, reasons


def evaluate_selection(
    screening_root: Path,
    spec_path: Path,
    *,
    sd_root: Path | None,
    preliminary: bool,
    distinct_keep_f0_status: bool = False,
) -> JsonObject:
    """Evaluate local evidence and optional receipt-backed venue confirmation."""
    spec = parse_selection_spec(spec_path)
    base, winner, reasons = _base_result(screening_root, spec)
    if preliminary:
        base.update({
            "mode": "preliminary_local_only",
            "preliminary": True,
            "preliminary_candidate": winner,
        })
        return _with_hash(base)
    base.update({"mode": "final", "preliminary": False})
    local_rows, _local_errors, identities, _local_receipts = load_selection_rows(
        screening_root,
        require_receipts=False,
    )
    sd_rows, sd_errors, sd_identities, sd_receipts = (
        load_selection_rows(sd_root, require_receipts=True)
        if sd_root is not None else ({}, [], [], [])
    )
    base["input_identity"] = {
        "screening_root": str(screening_root.resolve()),
        "artifacts": identities,
        "sd_root": str(sd_root.resolve()) if sd_root else None,
        "sd_artifacts": sd_identities,
        "sd_receipts": sd_receipts,
    }
    if not sd_receipts:
        decision, winner, reasons = (
            "HOLD", "none", ["cross_venue_confirmation_unavailable"]
        )
    elif winner in {"none", "F0"}:
        decision = "HOLD" if winner == "none" else "KEEP_F0"
    else:
        disagreement, comparison = compare_cross_venue(
            local_rows,
            sd_rows,
            winner,
            spec,
        )
        base["cross_venue"] = comparison
        if sd_errors or comparison["validated_pairs"] != 4:
            decision, winner, reasons = "HOLD", "none", ["evidence_incomplete"]
        elif disagreement:
            decision, winner, reasons = (
                "HOLD", "none", ["cross_venue_disagreement"]
            )
        else:
            decision, reasons = "PROMOTE", []
    selected = winner if winner != "none" else None
    if reasons == ["cross_venue_disagreement"]:
        status = "FORECASTING_PROFILE_HOLD_CROSS_VENUE_DISAGREEMENT"
    elif decision == "PROMOTE":
        status = "FORECASTING_PROFILE_SELECTED"
    elif decision == "KEEP_F0" and distinct_keep_f0_status:
        status = "FORECASTING_PROFILE_KEEP_F0"
    else:
        status = "FORECASTING_PROFILE_HOLD"
    base.update({
        "decision": decision,
        "status": status,
        "selected_label": selected,
        "selected_profile": PROFILE_MAP.get(selected) if selected else None,
        "hold_reasons": list(reasons),
        "hold_reason": reasons[0] if reasons else None,
        "evidence_complete_not_blocked": decision == "KEEP_F0",
    })
    return _with_hash(base)


def write_selection(
    screening_root: Path,
    spec_path: Path,
    out_json: Path,
    out_md: Path,
    *,
    sd_root: Path | None,
    preliminary: bool,
    distinct_keep_f0_status: bool = False,
) -> JsonObject:
    """Evaluate and atomically publish machine and human decision artifacts."""
    result = evaluate_selection(
        screening_root,
        spec_path,
        sd_root=sd_root,
        preliminary=preliminary,
        distinct_keep_f0_status=distinct_keep_f0_status,
    )
    headline = (
        f"Preliminary candidate: {result['preliminary_candidate']}"
        if preliminary else f"Decision: {result['decision']} ({result['status']})"
    )
    keep_note = (
        "A0_current_baseline remains in force; evidence is complete and this outcome is not blocked."
        if result.get("decision") == "KEEP_F0"
        else "Screening evidence only; not claim-grade."
    )
    caveat = (
        "Single seed (42), five scenarios per model, and no training-stochasticity replicates."
    )
    atomic_write_text(
        out_json,
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    atomic_write_text(
        out_md,
        f"# Forecasting repair selection\n\n{headline}\n\n{keep_note}\n\n{caveat}\n",
    )
    return result
