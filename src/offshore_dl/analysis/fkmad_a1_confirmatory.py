from __future__ import annotations

from collections.abc import Mapping
from statistics import mean, median

from offshore_dl.analysis.fkmad_a1_common import (
    A1_MAX_CV_F1_MACRO_STD,
    A1_MIN_CV_F1_MACRO_MEAN,
    A0Status,
    JsonMapping,
    JsonObject,
    JsonValue,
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


def _as_mapping(value: JsonValue | None) -> JsonMapping | None:
    return value if isinstance(value, Mapping) else None


def _source_nh_errors(data: JsonMapping) -> float | None:
    direct = data.get("normal_hydrate_errors")
    if isinstance(direct, Mapping):
        value = direct.get("bidirectional_errors", direct.get("mean"))
        if isinstance(value, int | float):
            return float(value)
    metrics = _as_mapping(data.get("test_metrics"))
    if metrics is not None:
        derived = normal_hydrate_errors(dict(metrics)).get("bidirectional_errors")
        if isinstance(derived, int | float):
            return float(derived)
    return None


def hpo_decision(source: JsonMapping, a0: A0Status) -> JsonObject:
    metrics = _as_mapping(source.get("test_metrics")) or {}
    cv = _as_mapping(source.get("cv_aggregate")) or {}
    f1 = metric(metrics, "f1_macro")
    auc = metric(metrics, "auc_pr")
    cv_mean = metric(cv, "f1_macro_mean")
    cv_std = metric(cv, "f1_macro_std")
    nh = _source_nh_errors(source)
    failed: list[str] = []
    if is_missing_a1_best_param(source):
        failed.append("missing_a1_candidate_param")
    if f1 is None or f1 < a0.a1_min_mean_f1_macro:
        failed.append("f1_macro_below_a1_confirmation_floor")
    if cv_mean is None:
        failed.append("missing_required_cv_f1_macro_mean")
    elif cv_mean < A1_MIN_CV_F1_MACRO_MEAN:
        failed.append("cv_f1_macro_mean_below_a1_source_floor")
    if cv_std is None:
        failed.append("missing_required_cv_f1_macro_std")
    elif cv_std > A1_MAX_CV_F1_MACRO_STD:
        failed.append("cv_f1_macro_std_above_a1_stability_ceiling")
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
        observed={
            "f1_macro": f1,
            "auc_pr": auc,
            "cv_f1_macro_mean": cv_mean,
            "cv_f1_macro_std": cv_std,
            "normal_hydrate_errors": nh,
        },
        a0=a0,
    )


def _seed_f1_values(report: JsonMapping) -> list[float]:
    values: list[float] = []
    seeds = report.get("seeds")
    if not isinstance(seeds, list):
        return values
    for row in seeds:
        row_mapping = _as_mapping(row)
        if (
            row_mapping is not None
            and row_mapping.get("status") != "invalid"
            and (metrics := _as_mapping(row_mapping.get("test_metrics"))) is not None
        ):
            f1 = metric(metrics, "f1_macro")
            if f1 is not None:
                values.append(f1)
    return values


def _existing_gate_failures(report: JsonMapping) -> list[str]:
    gate = report.get("gate")
    if not isinstance(gate, Mapping):
        return ["missing_existing_confirmatory_gate"]
    failures: list[str] = []
    if gate.get("passes_gate") is False:
        failures.append("existing_confirmatory_gate_failed")
    if gate.get("decision") != "promote_candidate":
        failures.append("existing_confirmatory_gate_not_promotable")
    return failures


def _invalid_seed_failures(report: JsonMapping) -> list[str]:
    seeds = report.get("seeds")
    if not isinstance(seeds, list):
        return ["missing_confirmatory_seed_rows"]
    return [
        "invalid_confirmatory_seed_present"
        for row in seeds
        if (row_mapping := _as_mapping(row)) is not None
        and (row_mapping.get("status") == "invalid" or bool(row_mapping.get("reasons")))
    ][:1]


def _has_a1_input_norm_mode(hpo: JsonValue | None) -> bool:
    hpo_mapping = _as_mapping(hpo)
    if hpo_mapping is None:
        return False
    best_params = _as_mapping(hpo_mapping.get("best_params"))
    if best_params is None:
        return False
    return best_params.get("input_norm_mode") not in (None, "")


def _a1_metadata_failures(report: JsonMapping) -> list[str]:
    failures: list[str] = []
    if not _has_a1_input_norm_mode(report.get("source_hpo")):
        failures.append("missing_source_hpo.best_params.input_norm_mode")
    seeds = report.get("seeds")
    if not isinstance(seeds, list):
        failures.append("missing_seed_hpo.best_params.input_norm_mode")
        return failures
    if any(
        not _has_a1_input_norm_mode(row_mapping.get("hpo"))
        for row in seeds
        if (row_mapping := _as_mapping(row)) is not None
    ):
        failures.append("missing_seed_hpo.best_params.input_norm_mode")
    return failures


def _aggregate_metric(report: JsonMapping, metric_name: str) -> float | None:
    aggregate = _as_mapping(report.get("aggregate"))
    metric_values = (
        _as_mapping(aggregate.get(metric_name)) if aggregate is not None else None
    )
    if metric_values is None:
        return None
    return metric(metric_values, "mean")


def _report_nh_mean(report: JsonMapping) -> float | None:
    nh = report.get("normal_hydrate_errors")
    if isinstance(nh, Mapping) and isinstance(nh.get("mean"), int | float):
        return float(nh["mean"])
    seed_values = []
    seeds = report.get("seeds")
    for row in seeds if isinstance(seeds, list) else []:
        row_mapping = _as_mapping(row)
        if (
            row_mapping is not None
            and (nh_errors := _as_mapping(row_mapping.get("normal_hydrate_errors")))
            is not None
        ):
            value = nh_errors.get("bidirectional_errors")
            if isinstance(value, int | float):
                seed_values.append(float(value))
    return mean(seed_values) if seed_values else None


def _prefixed_gate_passes(f1_values: list[float], a0: A0Status) -> bool:
    decision = promotion_decision(
        f1_values=f1_values, baseline_f1=a0.baseline_test_f1_macro, gate=PromotionGate()
    )
    return decision["passes_gate"] is True


def confirmatory_decision(report: JsonMapping, a0: A0Status) -> JsonObject:
    f1_values = _seed_f1_values(report)
    f1_mean = _aggregate_metric(report, "f1_macro")
    if f1_mean is None and f1_values:
        f1_mean = mean(f1_values)
    f1_median = median(f1_values) if f1_values else None
    auc = _aggregate_metric(report, "auc_pr")
    nh_mean = _report_nh_mean(report)
    wins = sum(value > a0.f1_mean for value in f1_values)
    failed = (
        _existing_gate_failures(report)
        + _invalid_seed_failures(report)
        + _a1_metadata_failures(report)
    )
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
    if isinstance(gate, Mapping) and gate.get("decision") == "reject_candidate":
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
