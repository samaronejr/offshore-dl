from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from statistics import mean, median
from typing import Any, assert_never

from offshore_dl.analysis.fkmad_confirmatory_evidence import normal_hydrate_errors
from offshore_dl.analysis.fkmad_confirmatory_gate import PromotionGate, promotion_decision

PREFERRED_NORMAL_HYDRATE_TARGET = 407
CLAIM_BOUNDARY = {"scope": "3W FK-MAD A1 decision evidence only", "readme_dissertation_claims": "blocked", "training_or_submission": "not_performed"}
A1_BEST_PARAM_VALUE = str | int | float | bool | None
A1_HPO_VALUE = A1_BEST_PARAM_VALUE | Mapping[str, A1_BEST_PARAM_VALUE]


class Mode(StrEnum):
    SMOKE_REJECTION = "smoke-rejection"
    HPO_QUALIFICATION = "hpo-qualification"
    CONFIRMATORY_PROMOTION = "confirmatory-promotion"


@dataclass(frozen=True, slots=True)
class DecisionInputError(Exception):
    message: str

    def __str__(self) -> str:
        return self.message


@dataclass(frozen=True, slots=True)
class A0Status:
    f1_mean: float
    f1_std: float
    f1_median: float
    auc_pr_mean: float
    normal_hydrate_mean: float
    normal_hydrate_median: float
    baseline_test_f1_macro: float

    @property
    def a1_min_mean_f1_macro(self) -> float:
        return self.f1_mean + 2 * self.f1_std


def _load_json(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise DecisionInputError(f"expected JSON object: {path}")
    return data


def _number_at(data: dict[str, Any], keys: tuple[str, ...]) -> float:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            raise DecisionInputError(f"missing required A0 key: {'.'.join(keys)}")
        current = current[key]
    if not isinstance(current, int | float):
        raise DecisionInputError(f"required numeric A0 key is not numeric: {'.'.join(keys)}")
    return float(current)


def load_a0_status(path: str | Path) -> A0Status:
    data = _load_json(path)
    return A0Status(
        f1_mean=_number_at(data, ("aggregate", "f1_macro", "mean")),
        f1_std=_number_at(data, ("aggregate", "f1_macro", "std")),
        f1_median=_number_at(data, ("aggregate", "f1_macro", "median")),
        auc_pr_mean=_number_at(data, ("aggregate", "auc_pr", "mean")),
        normal_hydrate_mean=_number_at(data, ("normal_hydrate_errors", "mean")),
        normal_hydrate_median=_number_at(data, ("normal_hydrate_errors", "median")),
        baseline_test_f1_macro=_number_at(data, ("baseline", "test_f1_macro")),
    )


def _metric(data: dict[str, Any], key: str) -> float | None:
    value = data.get(key)
    return float(value) if isinstance(value, int | float) else None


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


def _is_missing_a1_best_param(source: Mapping[str, A1_HPO_VALUE]) -> bool:
    hpo = source.get("hpo")
    if not isinstance(hpo, Mapping):
        return True
    best_params = hpo.get("best_params")
    if not isinstance(best_params, Mapping):
        return True
    return best_params.get("input_norm_mode") in (None, "")


def _thresholds(a0: A0Status) -> dict[str, float | int]:
    return {"a1_min_mean_f1_macro": a0.a1_min_mean_f1_macro, "a0_f1_mean": a0.f1_mean, "a0_f1_std": a0.f1_std, "a0_f1_median": a0.f1_median, "a0_auc_pr_mean": a0.auc_pr_mean, "a0_normal_hydrate_mean": a0.normal_hydrate_mean, "preferred_normal_hydrate_target": PREFERRED_NORMAL_HYDRATE_TARGET}


def _result(*, mode: Mode, decision: str, failed: list[str], observed: dict[str, float | None], a0: A0Status, checks: dict[str, int] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"mode": mode.value, "decision": decision, "failed_thresholds": failed, "observed": observed, "thresholds": _thresholds(a0), "claim_boundary": CLAIM_BOUNDARY}
    if checks is not None:
        out["checks"] = checks
    return out


def _smoke_decision(source: dict[str, Any], a0: A0Status, validator_log: str | Path | None) -> dict[str, Any]:
    reasons = ["smoke_mode_never_submits_full_hpo_or_promotes"]
    if source.get("status") == "error":
        reasons.append("smoke_status_error")
    metrics = source.get("test_metrics") if isinstance(source.get("test_metrics"), dict) else {}
    f1 = _metric(metrics, "f1_macro")
    if f1 is not None and f1 < a0.f1_mean:
        reasons.append("smoke_f1_below_a0_mean")
    if validator_log is not None or source.get("validator_log") is not None:
        reasons.append("validator_failure_log_present")
    return _result(mode=Mode.SMOKE_REJECTION, decision="reject_after_smoke", failed=reasons, observed={"f1_macro": f1}, a0=a0)


def _hpo_decision(source: dict[str, Any], a0: A0Status) -> dict[str, Any]:
    metrics = source.get("test_metrics") if isinstance(source.get("test_metrics"), dict) else {}
    f1 = _metric(metrics, "f1_macro")
    auc = _metric(metrics, "auc_pr")
    nh = _source_nh_errors(source)
    failed: list[str] = []
    if _is_missing_a1_best_param(source):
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
    return _result(mode=Mode.HPO_QUALIFICATION, decision="reject_after_hpo" if failed else "qualify_for_confirmation", failed=failed, observed={"f1_macro": f1, "auc_pr": auc, "normal_hydrate_errors": nh}, a0=a0)


def _seed_f1_values(report: dict[str, Any]) -> list[float]:
    values: list[float] = []
    seeds = report.get("seeds")
    if not isinstance(seeds, list):
        return values
    for row in seeds:
        if isinstance(row, dict) and row.get("status") != "invalid" and isinstance(row.get("test_metrics"), dict):
            f1 = _metric(row["test_metrics"], "f1_macro")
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
        if isinstance(row, dict) and (row.get("status") == "invalid" or bool(row.get("reasons")))
    ][:1]


def _aggregate_metric(report: dict[str, Any], metric: str) -> float | None:
    aggregate = report.get("aggregate")
    if not isinstance(aggregate, dict) or not isinstance(aggregate.get(metric), dict):
        return None
    return _metric(aggregate[metric], "mean")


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
    decision = promotion_decision(f1_values=f1_values, baseline_f1=a0.baseline_test_f1_macro, gate=PromotionGate())
    return decision["passes_gate"] is True


def _confirmatory_decision(report: dict[str, Any], a0: A0Status) -> dict[str, Any]:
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
    elif f1_mean is not None and f1_median is not None and f1_mean < a0.f1_mean and f1_median < a0.f1_median:
        failed.append("mean_and_median_below_a0_confirmatory")
        decision = "reject_candidate"
    elif failed:
        decision = "unstable_candidate"
    else:
        decision = "promote_candidate"
    return _result(mode=Mode.CONFIRMATORY_PROMOTION, decision=decision, failed=failed, observed={"f1_macro_mean": f1_mean, "f1_macro_median": f1_median, "auc_pr_mean": auc, "normal_hydrate_mean": nh_mean}, a0=a0, checks={"seed_count": len(f1_values), "seeds_above_a0_mean": wins, "preferred_normal_hydrate_target": PREFERRED_NORMAL_HYDRATE_TARGET})


def _parse_mode(value: str | Mode) -> Mode:
    if isinstance(value, Mode):
        return value
    try:
        return Mode(value)
    except ValueError as exc:
        raise DecisionInputError(f"invalid mode: {value}") from exc


def decide(*, mode: str | Mode, source_result: str | Path, a0_final_status: str | Path, validator_log: str | Path | None = None) -> dict[str, Any]:
    a0 = load_a0_status(a0_final_status)
    source = _load_json(source_result)
    match _parse_mode(mode):
        case Mode.SMOKE_REJECTION:
            return _smoke_decision(source, a0, validator_log)
        case Mode.HPO_QUALIFICATION:
            return _hpo_decision(source, a0)
        case Mode.CONFIRMATORY_PROMOTION:
            return _confirmatory_decision(source, a0)
        case _ as unreachable:
            assert_never(unreachable)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FK-MAD A1 decision gate")
    parser.add_argument("--mode", required=True, choices=[mode.value for mode in Mode])
    parser.add_argument("--source-result", required=True, type=Path)
    parser.add_argument("--a0-final-status", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validator-log", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = decide(
        mode=args.mode,
        source_result=args.source_result,
        a0_final_status=args.a0_final_status,
        validator_log=args.validator_log,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps({"decision": result["decision"], "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
