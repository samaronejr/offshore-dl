from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, assert_never

from offshore_dl.analysis.fkmad_a1_common import (
    DecisionInputError,
    JsonMapping,
    JsonObject,
    load_json_object,
)
from offshore_dl.analysis.fkmad_a3_confirmatory import confirmatory_outcome
from offshore_dl.analysis.fkmad_a3_metrics import (
    A0Comparator,
    load_a0_comparator,
    normal_hydrate_value,
    source_cv_aggregate,
    source_cv_aggregate_state,
    source_metrics,
    source_normal_hydrate,
    source_per_class,
)
from offshore_dl.analysis.fkmad_a3_report import render_markdown
from offshore_dl.evaluation.aggregation import read_cv_metric
from offshore_dl.training.hpo_result_schema import (
    ClaimGradeHpoResult,
    assess_hpo_model_result,
)

SMOKE_MIN_F1_MACRO: Final = 0.94
SMOKE_MIN_AUC_PR: Final = 0.94
MAX_CV_F1_MACRO_STD: Final = 0.02


class Mode(StrEnum):
    SMOKE_REJECTION = "smoke-rejection"
    HPO_QUALIFICATION = "hpo-qualification"
    CONFIRMATORY_PROMOTION = "confirmatory-promotion"


@dataclass(frozen=True, slots=True)
class DecisionContext:
    mode: Mode
    source_result: Path
    source: JsonMapping
    a0_final_status: Path
    a0: A0Comparator


def _mode(value: str | Mode) -> Mode:
    if isinstance(value, Mode):
        return value
    try:
        return Mode(value)
    except ValueError as exc:
        raise DecisionInputError(f"invalid A3 mode: {value}") from exc


def _thresholds(a0: A0Comparator) -> JsonObject:
    return {
        "a0_auc_pr_mean": a0.auc_pr_mean,
        "a0_confirmatory_f1_macro_mean": a0.f1_mean,
        "a0_confirmatory_f1_macro_median": a0.f1_median,
        "a0_confirmatory_f1_macro_std": a0.f1_std,
        "a0_normal_hydrate_mean": a0.normal_hydrate_mean,
        "a0_promotion_floor_f1_macro": a0.promotion_floor_f1_macro,
        "a0_reference_cv_f1_macro_mean": a0.baseline_cv_f1_macro_mean,
        "a3_max_cv_f1_macro_std": MAX_CV_F1_MACRO_STD,
        "a3_smoke_min_auc_pr": SMOKE_MIN_AUC_PR,
        "a3_smoke_min_f1_macro": SMOKE_MIN_F1_MACRO,
    }


def _payload(ctx: DecisionContext, decision: str, failures: list[str]) -> JsonObject:
    if ctx.mode is Mode.CONFIRMATORY_PROMOTION:
        cv_aggregate, cv_reason = source_cv_aggregate_state(
            ctx.source, field="aggregate"
        )
    else:
        cv_aggregate, cv_reason = source_cv_aggregate_state(ctx.source)
    return {
        "mode": ctx.mode.value,
        "decision": decision,
        "failed_thresholds": failures,
        "metrics": source_metrics(ctx.source),
        "cv_aggregate": cv_aggregate,
        "cv_aggregate_reason": cv_reason,
        "normal_hydrate_errors": source_normal_hydrate(ctx.source),
        "per_class": source_per_class(ctx.source),
        "thresholds": _thresholds(ctx.a0),
        "source_paths": {
            "a0_final_status": str(ctx.a0_final_status),
            "source_result": str(ctx.source_result),
        },
        "full_hpo_submitted": ctx.mode is not Mode.SMOKE_REJECTION,
        "confirmation_submitted": ctx.mode is Mode.CONFIRMATORY_PROMOTION,
        "claim_boundary": {
            "scope": "3W FK-MAD A3 single-branch classification decision evidence",
            "readme_dissertation_claims": "blocked",
            "forecasting_or_anomaly_claims": "blocked",
        },
    }


def _smoke_decision(ctx: DecisionContext) -> JsonObject:
    metrics = source_metrics(ctx.source)
    cv = source_cv_aggregate(ctx.source)
    cv_mean = read_cv_metric(cv, "f1_macro").value
    cv_std = read_cv_metric(cv, "f1_macro", statistic="std").value
    failures: list[str] = []
    if metrics["f1_macro"] is None or metrics["f1_macro"] < SMOKE_MIN_F1_MACRO:
        failures.append("smoke_f1_below_full_hpo_floor")
    if metrics["auc_pr"] is None:
        failures.append("missing_required_auc_pr")
    elif metrics["auc_pr"] < SMOKE_MIN_AUC_PR:
        failures.append("smoke_auc_pr_below_full_hpo_floor")
    if (
        metrics["f1_macro"] is not None
        and metrics["f1_macro"] < ctx.a0.f1_mean
        and metrics["f1_macro"] < SMOKE_MIN_F1_MACRO
    ):
        failures.append("smoke_f1_below_a0_confirmatory_mean")
    if (
        metrics["auc_pr"] is not None
        and metrics["auc_pr"] < ctx.a0.auc_pr_mean
        and metrics["auc_pr"] < SMOKE_MIN_AUC_PR
    ):
        failures.append("smoke_auc_pr_below_a0_confirmatory_mean")
    if cv_mean is None or cv_std is None:
        failures.append("missing_required_cv_f1_macro_evidence")
    if source_normal_hydrate(ctx.source) is None:
        failures.append("missing_required_normal_hydrate_errors")
    decision = "reject_after_smoke" if failures else "qualify_for_full_hpo"
    return _payload(ctx, decision, failures)


def _hpo_decision(ctx: DecisionContext) -> JsonObject:
    assessment = assess_hpo_model_result(dict(ctx.source), dataset="3w")
    if not isinstance(assessment, ClaimGradeHpoResult):
        failures = [
            f"invalid_claim_grade_hpo:{issue.code}:{issue.field}"
            for issue in assessment.issues
        ]
        return _payload(ctx, "reject_after_hpo", failures)
    source = assessment.payload
    metrics = source_metrics(source)
    cv = source_cv_aggregate(source)
    nh_value = normal_hydrate_value(source_normal_hydrate(source))
    cv_mean = read_cv_metric(cv, "f1_macro").value
    cv_std = read_cv_metric(cv, "f1_macro", statistic="std").value
    failures: list[str] = []
    if metrics["f1_macro"] is None or (
        metrics["f1_macro"] < ctx.a0.promotion_floor_f1_macro
    ):
        failures.append("f1_macro_below_a0_promotion_floor")
    if metrics["auc_pr"] is None:
        failures.append("missing_required_auc_pr")
    elif metrics["auc_pr"] < ctx.a0.auc_pr_mean:
        failures.append("auc_pr_below_a0_confirmatory_mean")
    if cv_mean is None:
        failures.append("missing_required_cv_f1_macro_mean")
    elif cv_mean < ctx.a0.baseline_cv_f1_macro_mean:
        failures.append("cv_f1_macro_mean_below_a0_reference")
    if cv_std is None:
        failures.append("missing_required_cv_f1_macro_std")
    elif cv_std > MAX_CV_F1_MACRO_STD:
        failures.append("cv_f1_macro_std_above_a3_stability_ceiling")
    if nh_value is None:
        failures.append("missing_required_normal_hydrate_errors")
    elif nh_value > ctx.a0.normal_hydrate_mean:
        failures.append("normal_hydrate_errors_above_a0_mean")
    decision = "reject_after_hpo" if failures else "qualify_for_confirmation"
    return _payload(ctx, decision, failures)


def _confirmatory_decision(ctx: DecisionContext) -> JsonObject:
    outcome = confirmatory_outcome(ctx.source, ctx.a0)
    result = _payload(ctx, outcome.decision, outcome.failures)
    result["checks"] = {
        "seed_count": outcome.seed_count,
        "seeds_above_a0_mean": outcome.seeds_above_a0_mean,
    }
    return result


def decide(
    *,
    mode: str | Mode,
    source_result: str | Path,
    a0_final_status: str | Path,
) -> JsonObject:
    source_path = Path(source_result)
    a0_path = Path(a0_final_status)
    ctx = DecisionContext(
        mode=_mode(mode),
        source_result=source_path,
        source=load_json_object(source_path),
        a0_final_status=a0_path,
        a0=load_a0_comparator(a0_path),
    )
    match ctx.mode:
        case Mode.SMOKE_REJECTION:
            return _smoke_decision(ctx)
        case Mode.HPO_QUALIFICATION:
            return _hpo_decision(ctx)
        case Mode.CONFIRMATORY_PROMOTION:
            return _confirmatory_decision(ctx)
        case _ as unreachable:
            assert_never(unreachable)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FK-MAD A3 decision gate")
    parser.add_argument("--mode", required=True, choices=[mode.value for mode in Mode])
    parser.add_argument("--source-result", required=True, type=Path)
    parser.add_argument("--a0-final-status", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--write-report", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = decide(
        mode=args.mode,
        source_result=args.source_result,
        a0_final_status=args.a0_final_status,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    )
    report = None
    if args.write_report:
        report = args.output.with_suffix(".md")
        report.write_text(render_markdown(result))
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "output": str(args.output),
                "report": str(report) if report is not None else None,
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
