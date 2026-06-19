from __future__ import annotations

from statistics import mean, median
from typing import Any

from offshore_dl.analysis.fkmad_a1_common import (
    A0Status,
    Mode,
    PREFERRED_NORMAL_HYDRATE_TARGET,
    is_missing_a1_best_param,
    metric,
    result_payload,
)
from offshore_dl.analysis.fkmad_confirmatory_evidence import normal_hydrate_errors
from offshore_dl.analysis.fkmad_confirmatory_gate import (
    PromotionGate,
    promotion_decision,
)


def _source_nh_errors(data: dict[str, Any]) -> float | None:
    direct = data.get("normal_hydrate_errors")
    if isinstance(direct, dict):
        value = direct.get("bidirectional_errors", direct.get("mean"))
        if isinstance(value, int | float):
            return float(value)
    metrics = data.get("test_metrics")
    if isinstance(metrics, dict):
        derived = normal_hydrate_errors(metrics).get("bidirectional_errors")
        if isinstance(derived, int | float):
            return float(derived)
    return None


def hpo_decision(source: dict[str, Any], a0: A0Status) -> dict[str, Any]:
    metrics = (
        source.get("test_metrics")
        if isinstance(source.get("test_metrics"), dict)
        else {}
    )
    f1 = metric(metrics, "f1_macro")
    auc = metric(metrics, "auc_pr")
    nh = _source_nh_errors(source)
    failed: list[str] = []
    if is_missing_a1_best_param(source):
        failed.append("missing_a1_candidate_param")
    if f1 is None or f1 < a0.a1_min_mean_f1_macro:
        failed.append("f1_macro_below_a1_confirmation_floor")
    if auc is None:
        failed.append("missing_required_auc_pr")
    elif auc < a0.auc_pr_mean:
        failed.append("auc_pr_below_a0_mean")
    if nh is None:
        failed.append("missing_required_normal_hydrate_errors")
    elif nh > a0.normal_hydrate_mean:
        failed.append("normal_hydrate_errors_above_a0_mean")
    return result_payload(
        mode=Mode.HPO_QUALIFICATION,
        decision="reject_after_hpo" if failed else "qualify_for_confirmation",
        failed=failed,
        observed={"f1_macro": f1, "auc_pr": auc, "normal_hydrate_errors": nh},
        a0=a0,
    )


def _seed_f1_values(report: dict[str, Any]) -> list[float]:
    values: list[float] = []
    seeds = report.get("seeds")
    if not isinstance(seeds, list):
        return values
    for row in seeds:
        if (
            isinstance(row, dict)
            and row.get("status") != "invalid"
            and isinstance(row.get("test_metrics"), dict)
        ):
            f1 = metric(row["test_metrics"], "f1_macro")
            if f1 is not None:
                values.append(f1)
    return values


def _existing_gate_failures(report: dict[str, Any]) -> list[str]:
    gate = report.get("gate")
    if not isinstance(gate, dict):
        return ["missing_existing_confirmatory_gate"]
    failures: list[str] = []
    if gate.get("passes_gate") is False:
        failures.append("existing_confirmatory_gate_failed")
    if gate.get("decision") != "promote_candidate":
        failures.append("existing_confirmatory_gate_not_promotable")
    return failures


def _invalid_seed_failures(report: dict[str, Any]) -> list[str]:
    seeds = report.get("seeds")
    if not isinstance(seeds, list):
        return ["missing_confirmatory_seed_rows"]
    return [
        "invalid_confirmatory_seed_present"
        for row in seeds
        if isinstance(row, dict)
        and (row.get("status") == "invalid" or bool(row.get("reasons")))
    ][:1]


def _aggregate_metric(report: dict[str, Any], metric_name: str) -> float | None:
    aggregate = report.get("aggregate")
    if not isinstance(aggregate, dict) or not isinstance(
        aggregate.get(metric_name), dict
    ):
        return None
    return metric(aggregate[metric_name], "mean")


def _report_nh_mean(report: dict[str, Any]) -> float | None:
    nh = report.get("normal_hydrate_errors")
    if isinstance(nh, dict) and isinstance(nh.get("mean"), int | float):
        return float(nh["mean"])
    seed_values = []
    for row in report.get("seeds", []):
        if isinstance(row, dict) and isinstance(row.get("normal_hydrate_errors"), dict):
            value = row["normal_hydrate_errors"].get("bidirectional_errors")
            if isinstance(value, int | float):
                seed_values.append(float(value))
    return mean(seed_values) if seed_values else None


def _prefixed_gate_passes(f1_values: list[float], a0: A0Status) -> bool:
    decision = promotion_decision(
        f1_values=f1_values, baseline_f1=a0.baseline_test_f1_macro, gate=PromotionGate()
    )
    return decision["passes_gate"] is True


def confirmatory_decision(report: dict[str, Any], a0: A0Status) -> dict[str, Any]:
    f1_values = _seed_f1_values(report)
    f1_mean = _aggregate_metric(report, "f1_macro")
    if f1_mean is None and f1_values:
        f1_mean = mean(f1_values)
    f1_median = median(f1_values) if f1_values else None
    auc = _aggregate_metric(report, "auc_pr")
    nh_mean = _report_nh_mean(report)
    wins = sum(value > a0.f1_mean for value in f1_values)
    failed = _existing_gate_failures(report) + _invalid_seed_failures(report)
    if len(f1_values) < 5:
        failed.append("fewer_than_five_confirmatory_seeds")
    if f1_mean is None or f1_mean < a0.a1_min_mean_f1_macro:
        failed.append("mean_f1_below_a1_floor")
    if wins < 4:
        failed.append("fewer_than_four_seeds_above_a0_mean")
    if f1_values and min(f1_values) < a0.f1_mean - 0.005:
        failed.append("seed_below_a0_mean_minus_0_005")
    if f1_values and not _prefixed_gate_passes(f1_values, a0):
        failed.append("prefixed_promotion_gate_failed")
    if auc is None:
        failed.append("missing_required_auc_pr")
    elif auc < a0.auc_pr_mean:
        failed.append("auc_pr_below_a0_mean")
    if nh_mean is None:
        failed.append("missing_required_normal_hydrate_errors")
    elif nh_mean > a0.normal_hydrate_mean:
        failed.append("normal_hydrate_errors_above_a0_mean")
    gate = report.get("gate")
    if isinstance(gate, dict) and gate.get("decision") == "reject_candidate":
        decision = "reject_candidate"
    elif (
        f1_mean is not None
        and f1_median is not None
        and f1_mean < a0.f1_mean
        and f1_median < a0.f1_median
    ):
        failed.append("mean_and_median_below_a0_confirmatory")
        decision = "reject_candidate"
    elif failed:
        decision = "unstable_candidate"
    else:
        decision = "promote_candidate"
    return result_payload(
        mode=Mode.CONFIRMATORY_PROMOTION,
        decision=decision,
        failed=failed,
        observed={
            "f1_macro_mean": f1_mean,
            "f1_macro_median": f1_median,
            "auc_pr_mean": auc,
            "normal_hydrate_mean": nh_mean,
        },
        a0=a0,
        checks={
            "seed_count": len(f1_values),
            "seeds_above_a0_mean": wins,
            "preferred_normal_hydrate_target": PREFERRED_NORMAL_HYDRATE_TARGET,
        },
    )
