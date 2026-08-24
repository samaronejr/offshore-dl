"""Seed validation and promotion-gate logic for FK-MAD confirmation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from offshore_dl.analysis.fkmad_confirmatory_metrics import metric_stats
from offshore_dl.evaluation.aggregation import read_cv_metric, read_direct_metric
from offshore_dl.evaluation.artifact_purpose_guard import (
    ArtifactPurposeError,
    reject_non_claim_artifact,
)
from offshore_dl.training.hpo_result_schema import (
    IncompleteHpoResult,
    assess_hpo_model_result,
)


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
    fixed_provenance = data.get("fixed_param_evaluation")
    campaign_id = (
        fixed_provenance.get("campaign_id")
        if isinstance(fixed_provenance, dict)
        else None
    )
    seed = fixed_provenance.get("seed") if isinstance(fixed_provenance, dict) else None
    source_path = Path(source_result)
    hpo_root = next((parent for parent in source_path.parents if parent.name == "hpo"), None)
    if hpo_root is None:
        hpo_root = source_path.parent / "hpo"
    artifact_path = (
        hpo_root / "3w" / campaign_id / f"seed_{seed}" / "fkmad.json"
        if isinstance(campaign_id, str) and isinstance(seed, int) and not isinstance(seed, bool)
        else source_path
    )
    try:
        reject_non_claim_artifact(
            data,
            "fkmad_confirmatory",
            {"source_path": artifact_path, "campaign_id": campaign_id},
            legacy_pre_smoke=True,
        )
    except ArtifactPurposeError as error:
        return False, [f"artifact_purpose:{error}"]
    artifact_kind = data.get("artifact_kind")
    is_hpo_candidate = artifact_kind in {"hpo_model_result", "hpo_error"} or (
        "hpo" in data and "fixed_param_evaluation" not in data
    )
    if is_hpo_candidate:
        assessment = assess_hpo_model_result(data, dataset="3w")
        if isinstance(assessment, IncompleteHpoResult):
            return False, [
                f"{issue.code}:{issue.field}" for issue in assessment.issues
            ]
        return False, ["unexpected_hpo_model_result"]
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
    else:
        f1 = read_direct_metric(test_metrics, "f1_macro")
        if not f1.available:
            reasons.append(f"unusable_test_metrics.f1_macro:{f1.unavailable_reason}")

    meta = split_metadata(data)
    cv_aggregate = data.get("cv_aggregate")
    if not nonempty_mapping(cv_aggregate):
        reasons.append("missing_cv_aggregate")
    else:
        n_cv_folds = meta.get("n_cv_folds")
        observed = (
            n_cv_folds
            if isinstance(n_cv_folds, int) and not isinstance(n_cv_folds, bool)
            else None
        )
        cv_f1 = read_cv_metric(
            cv_aggregate,
            "f1_macro",
            observed_fold_count=observed,
        )
        if not cv_f1.available:
            reasons.append(
                f"unusable_cv_aggregate.f1_macro_mean:{cv_f1.unavailable_reason}"
            )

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
    baseline = read_direct_metric({"f1_macro": baseline_f1}, "f1_macro")
    parsed_values = [
        read_direct_metric({"f1_macro": value}, "f1_macro") for value in f1_values
    ]
    if not baseline.available:
        return {
            "decision": "unstable_candidate",
            "reason": f"invalid_baseline_metric:{baseline.unavailable_reason}",
            "passes_gate": False,
        }
    if any(not value.available for value in parsed_values):
        return {
            "decision": "unstable_candidate",
            "reason": "invalid_seed_metrics",
            "passes_gate": False,
        }
    usable_values = [value.value for value in parsed_values if value.value is not None]
    if not usable_values:
        return {
            "decision": "unstable_candidate",
            "reason": "no_valid_seed_metrics",
            "passes_gate": False,
        }

    deltas = [value - baseline_f1 for value in usable_values]
    win_count = sum(value > baseline_f1 for value in usable_values)
    stats = metric_stats(usable_values)
    mean = read_direct_metric(stats, "mean").value
    median = read_direct_metric(stats, "median").value
    enough_seeds = len(usable_values) >= gate.minimum_seeds
    required_wins = gate.required_wins if enough_seeds else gate.minimum_seeds
    passes: bool = (
        enough_seeds
        and mean is not None
        and median is not None
        and mean > baseline_f1
        and median > baseline_f1
        and win_count >= required_wins
        and min(deltas) >= gate.allowed_negative_outlier
    )
    if passes:
        decision = "promote_candidate"
        reason = "multi_seed_gate_passed"
    elif (
        mean is not None
        and median is not None
        and mean < baseline_f1
        and median < baseline_f1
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
