"""Preregistered statistical gates and reports for forecasting repair selection."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from ..evaluation.scalar_metric import JsonObject, JsonValue, json_values_equal
from .forecasting_repair_selection_types import (
    CANDIDATES,
    DRIFT_FIELDS,
    MODELS,
    PROFILE_MAP,
    Cell,
    SelectionRow,
    SelectionSpec,
    integers,
)


def quantile_improvement(
    values: Sequence[float],
    baseline: Sequence[float],
    q: float,
    spec: SelectionSpec,
) -> float | None:
    denominator = float(
        np.quantile(baseline, q, method=spec.quantile_method)
    )
    if denominator <= spec.epsilon:
        return None
    numerator = float(np.quantile(values, q, method=spec.quantile_method))
    return 1.0 - numerator / denominator


def evaluate_local_gates(
    rows: Mapping[Cell, SelectionRow],
    spec: SelectionSpec,
) -> tuple[JsonObject, str, JsonObject, list[str]]:
    """Apply completeness, drift, leakage, improvement, and MAE gates."""
    expected = {
        (profile, model, scenario)
        for profile in PROFILE_MAP
        for model in MODELS
        for scenario in spec.scenarios
    }
    complete = set(rows) == expected
    drift = complete and all(
        all(
            json_values_equal(
                rows[profile, model, scenario].values.get(field),
                rows["F0", model, scenario].values.get(field),
            )
            for field in DRIFT_FIELDS
        )
        for profile in CANDIDATES
        for model in MODELS
        for scenario in spec.scenarios
    )
    leakage = complete and all(
        row.values.get("transform_fit_scope") == "train_only"
        and (fit := integers(row.values.get("transform_fit_indices"))) is not None
        and (train := integers(row.values.get("train_indices"))) is not None
        and set(fit) <= set(train)
        for key, row in rows.items()
        if key[0] != "F0"
    )
    integrity: JsonObject = {
        "evidence_complete": complete,
        "split_drift_absent": drift,
        "leakage_gate_passed": leakage,
        "atomic_s3_representative_well": (
            "ganymede", 7, "per_well", "49/22-Z01Z"
        ) in spec.scenarios,
    }
    candidates: JsonObject = {}
    qualified: list[str] = []
    scores: dict[str, float] = {}
    medians: dict[str, float] = {}
    degenerate = False
    for profile in CANDIDATES:
        model_gates: JsonObject = {}
        model_scores: list[float] = []
        pooled: list[float] = []
        profile_passed = complete
        for model in MODELS:
            baseline = [
                rows["F0", model, scenario].mase for scenario in spec.scenarios
            ] if complete else []
            values = [
                rows[profile, model, scenario].mase for scenario in spec.scenarios
            ] if complete else []
            g50 = quantile_improvement(values, baseline, 0.5, spec) if complete else None
            g90 = quantile_improvement(values, baseline, 0.9, spec) if complete else None
            degenerate |= complete and (g50 is None or g90 is None)
            mae_gates: JsonObject = {}
            for dataset in sorted({scenario[0] for scenario in spec.scenarios}):
                candidate_median = float(np.median([
                    rows[profile, model, scenario].mae
                    for scenario in spec.scenarios if scenario[0] == dataset
                ])) if complete else 0.0
                baseline_median = float(np.median([
                    rows["F0", model, scenario].mae
                    for scenario in spec.scenarios if scenario[0] == dataset
                ])) if complete else 0.0
                mae_gates[dataset] = (
                    candidate_median / baseline_median - 1.0
                    if baseline_median > spec.epsilon else None
                )
            passed = (
                complete
                and g50 is not None and g90 is not None
                and g50 >= spec.g50_min and g90 >= spec.g90_min
                and all(
                    isinstance(value, float) and value <= spec.mae_max
                    for value in mae_gates.values()
                )
            )
            model_gates[model] = {
                "g50": g50,
                "g90": g90,
                "dataset_mae_regression": mae_gates,
                "passed": passed,
            }
            profile_passed &= passed
            if g50 is not None and g90 is not None:
                model_scores.extend((g50, g90))
            pooled.extend(values)
        score = min(model_scores) if len(model_scores) == 4 else -math.inf
        pooled_median = float(np.median(pooled)) if pooled else math.inf
        candidates[profile] = {
            "models": model_gates,
            "qualified": profile_passed,
            "score": score if math.isfinite(score) else None,
            "pooled_median_effective_mase": (
                pooled_median if math.isfinite(pooled_median) else None
            ),
        }
        scores[profile], medians[profile] = score, pooled_median
        if profile_passed:
            qualified.append(profile)
    valid = complete and drift and leakage and not degenerate
    if qualified and valid:
        best = max(scores[profile] for profile in qualified)
        tied = [
            profile for profile in qualified
            if best - scores[profile] <= spec.epsilon
        ]
        winner = min(
            tied,
            key=lambda profile: (medians[profile], CANDIDATES.index(profile)),
        )
    else:
        winner = "F0" if valid else "none"
    reasons = (
        (["f0_quantile_denominator_degenerate"] if degenerate else [])
        + ([] if complete else ["evidence_incomplete"])
        + ([] if drift or not complete else ["split_drift_present"])
        + ([] if leakage or not complete else ["leakage_gate_failed"])
    )
    if winner == "F0":
        reasons.append("no_candidate_met_criteria_baseline_retained")
    return candidates, winner, integrity, reasons


def compare_cross_venue(
    local: Mapping[Cell, SelectionRow],
    sd: Mapping[Cell, SelectionRow],
    candidate: str,
    spec: SelectionSpec,
) -> tuple[bool, JsonObject]:
    """Compare four preregistered local/SD scenario-model pairs."""
    pairs = [
        (scenario, model)
        for scenario in (
            ("ganymede", 7, "multi_well", ""),
            ("volve", 30, "multi_well", ""),
        )
        for model in MODELS
    ]
    differences: list[JsonValue] = []
    local_improvements: list[float] = []
    sd_improvements: list[float] = []
    opposite = 0
    for scenario, model in pairs:
        required = (("F0", model, scenario), (candidate, model, scenario))
        if not all(key in local and key in sd for key in required):
            continue
        local_f0, local_k = local[required[0]], local[required[1]]
        sd_f0, sd_k = sd[required[0]], sd[required[1]]
        d_local = local_k.mase - local_f0.mase
        d_sd = sd_k.mase - sd_f0.mase
        significant = (
            abs(d_local) > spec.relative_difference_min
            * max(abs(local_f0.mase), spec.epsilon)
            and abs(d_sd) > spec.relative_difference_min
            * max(abs(sd_f0.mase), spec.epsilon)
        )
        disagrees = significant and d_local * d_sd < 0.0
        opposite += int(disagrees)
        local_improvements.append(
            (local_f0.mase - local_k.mase)
            / max(abs(local_f0.mase), spec.epsilon)
        )
        sd_improvements.append(
            (sd_f0.mase - sd_k.mase) / max(abs(sd_f0.mase), spec.epsilon)
        )
        differences.append({
            "scenario": list(scenario),
            "model": model,
            "d_local": d_local,
            "d_sd": d_sd,
            "opposite_sign_significant": disagrees,
        })
    local_median = (
        float(np.median(local_improvements)) if len(differences) == 4 else None
    )
    sd_median = float(np.median(sd_improvements)) if len(differences) == 4 else None
    sign_flip = (
        local_median is not None
        and sd_median is not None
        and local_median * sd_median < 0.0
    )
    disagreement = len(differences) == 4 and (
        opposite >= spec.opposite_pairs_min or sign_flip
    )
    return disagreement, {
        "validated_pairs": len(differences),
        "opposite_sign_pairs": opposite,
        "local_pooled_median_improvement": local_median,
        "sd_pooled_median_improvement": sd_median,
        "pooled_median_sign_flip": sign_flip,
        "pairs": differences,
    }
