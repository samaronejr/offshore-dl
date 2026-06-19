"""Seed validation and promotion-gate logic for FK-MAD confirmation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from offshore_dl.analysis.fkmad_confirmatory_metrics import metric_stats


@dataclass(frozen=True, slots=True)
class PromotionGate:
    """Thresholds for A0 confirmation."""

    minimum_seeds: int = 5
    required_wins: int = 4
    allowed_negative_outlier: float = -0.005


def nonempty_mapping(value: Any) -> bool:
    return isinstance(value, dict) and bool(value)


def split_metadata(data: dict[str, Any]) -> dict[str, Any]:
    meta = data.get("split_metadata")
    if nonempty_mapping(meta):
        return dict(meta)
    return {
        key: data.get(key)
        for key in ("n_train", "n_test", "n_cv_folds")
        if data.get(key) is not None
    }


def validate_seed_result(
    data: dict[str, Any] | None,
    *,
    source_result: str | Path,
    source_best_params: dict[str, Any],
    expected_seed: int | None = None,
) -> tuple[bool, list[str]]:
    """Validate one fixed-parameter seed artifact."""
    if data is None:
        return False, ["missing_or_invalid_json"]
    reasons: list[str] = []

    hpo = data.get("hpo")
    if not nonempty_mapping(hpo):
        reasons.append("missing_hpo")
    else:
        best_params = hpo.get("best_params")
        if not nonempty_mapping(best_params):
            reasons.append("missing_hpo.best_params")
        else:
            if (
                source_best_params.get("input_norm_mode") is not None
                and best_params.get("input_norm_mode") is None
            ):
                reasons.append("missing_hpo.best_params.input_norm_mode")
            if best_params != source_best_params:
                reasons.append("hpo.best_params_mismatch")

    fixed = data.get("fixed_param_evaluation")
    if not nonempty_mapping(fixed):
        reasons.append("missing_fixed_param_evaluation")
    else:
        if fixed.get("source_result") != str(source_result):
            reasons.append("source_result_mismatch")
        if expected_seed is not None:
            try:
                actual_seed = int(fixed.get("seed", -1))
            except (TypeError, ValueError):
                actual_seed = -1
            if actual_seed != int(expected_seed):
                reasons.append("seed_mismatch")
        if fixed.get("mode") != "fixed_params_confirmatory":
            reasons.append("mode_not_fixed_params_confirmatory")

    test_metrics = data.get("test_metrics")
    if not nonempty_mapping(test_metrics):
        reasons.append("missing_test_metrics")
    elif test_metrics.get("f1_macro") is None:
        reasons.append("missing_test_metrics.f1_macro")

    if not nonempty_mapping(data.get("cv_aggregate")):
        reasons.append("missing_cv_aggregate")

    meta = split_metadata(data)
    for key in ("n_train", "n_test", "n_cv_folds"):
        if meta.get(key) is None:
            reasons.append(f"missing_split_metadata.{key}")

    if data.get("status") == "error":
        reasons.append("status_error")

    return not reasons, reasons


def promotion_decision(
    *,
    f1_values: list[float],
    baseline_f1: float,
    gate: PromotionGate,
) -> dict[str, Any]:
    if not f1_values:
        return {
            "decision": "unstable_candidate",
            "reason": "no_valid_seed_metrics",
            "passes_gate": False,
        }

    deltas = [value - baseline_f1 for value in f1_values]
    win_count = sum(value > baseline_f1 for value in f1_values)
    stats = metric_stats(f1_values)
    enough_seeds = len(f1_values) >= gate.minimum_seeds
    required_wins = gate.required_wins if enough_seeds else gate.minimum_seeds
    passes = (
        enough_seeds
        and stats["mean"] is not None
        and stats["median"] is not None
        and stats["mean"] > baseline_f1
        and stats["median"] > baseline_f1
        and win_count >= required_wins
        and min(deltas) >= gate.allowed_negative_outlier
    )
    if passes:
        decision = "promote_candidate"
        reason = "multi_seed_gate_passed"
    elif (
        stats["mean"] is not None
        and stats["median"] is not None
        and (stats["mean"] < baseline_f1 and stats["median"] < baseline_f1)
    ):
        decision = "reject_candidate"
        reason = "mean_and_median_below_baseline"
    else:
        decision = "unstable_candidate"
        reason = "multi_seed_gate_failed_or_insufficient_seeds"

    return {
        "decision": decision,
        "reason": reason,
        "passes_gate": passes,
        "baseline_f1_macro": baseline_f1,
        "win_count": int(win_count),
        "required_wins": int(required_wins),
        "minimum_seeds": gate.minimum_seeds,
        "allowed_negative_outlier": gate.allowed_negative_outlier,
        "deltas_vs_baseline": [float(delta) for delta in deltas],
    }
