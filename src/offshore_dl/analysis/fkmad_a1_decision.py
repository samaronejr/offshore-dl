from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import assert_never

from offshore_dl.analysis.fkmad_a1_common import (
    A0Status,
    DecisionInputError,
    JsonObject,
    Mode,
    is_missing_a1_best_param,
    load_json_object,
    result_payload,
)
from offshore_dl.analysis.fkmad_a1_confirmatory import (
    confirmatory_decision,
    hpo_decision,
)
from offshore_dl.analysis.fkmad_a1_report import (
    enrich_smoke_result,
    smoke_metrics,
    write_markdown,
)
from offshore_dl.evaluation.aggregation import (
    MetricAvailability,
    read_cv_metric,
    read_direct_metric,
)


def _required(result: MetricAvailability, field: str) -> float:
    if not result.available or result.value is None:
        raise DecisionInputError(
            f"required A0 metric is unavailable: {field}:{result.unavailable_reason}"
        )
    return result.value


def load_a0_status(path: str | Path) -> A0Status:
    data = load_json_object(path)
    aggregate = data.get("aggregate")
    normal_hydrate = data.get("normal_hydrate_errors")
    baseline = data.get("baseline")
    nh = normal_hydrate if isinstance(normal_hydrate, Mapping) else None
    baseline_metrics = baseline if isinstance(baseline, Mapping) else None
    return A0Status(
        f1_mean=_required(read_cv_metric(aggregate, "f1_macro"), "f1_macro_mean"),
        f1_std=_required(
            read_cv_metric(aggregate, "f1_macro", statistic="std"),
            "f1_macro_std",
        ),
        f1_median=_required(
            read_direct_metric(data, "f1_macro_median"), "f1_macro_median"
        ),
        auc_pr_mean=_required(read_cv_metric(aggregate, "auc_pr"), "auc_pr_mean"),
        normal_hydrate_mean=_required(
            read_direct_metric(nh, "mean"), "normal_hydrate_errors.mean"
        ),
        normal_hydrate_median=_required(
            read_direct_metric(nh, "median"), "normal_hydrate_errors.median"
        ),
        baseline_test_f1_macro=_required(
            read_direct_metric(baseline_metrics, "test_f1_macro"),
            "baseline.test_f1_macro",
        ),
    )


def _validator_failed(validator_log: str | Path | None) -> bool:
    if validator_log is None:
        return False
    text = Path(validator_log).read_text()
    return "Traceback" in text or "failed" in text.lower() or "error" in text.lower()


def _smoke_decision(
    source: JsonObject,
    a0: A0Status,
    validator_log: str | Path | None,
    source_result: str | Path,
    a0_final_status: str | Path,
) -> JsonObject:
    reasons = ["smoke_mode_never_submits_full_hpo_or_promotes"]
    if is_missing_a1_best_param(source):
        reasons.append("missing hpo.best_params.input_norm_mode")
    if source.get("status") == "error":
        reasons.append("smoke_status_error")
    metrics = smoke_metrics(source)
    f1 = metrics["f1_macro"]
    if f1 is not None and f1 < a0.f1_mean:
        reasons.append("smoke_f1_below_a0_mean")
    if _validator_failed(validator_log) or source.get("validator_log") is not None:
        reasons.append("validator_failure_log_present")
    result = result_payload(
        mode=Mode.SMOKE_REJECTION,
        decision="reject_after_smoke",
        failed=reasons,
        observed={"f1_macro": f1},
        a0=a0,
    )
    return enrich_smoke_result(
        result, source, source_result, validator_log, a0_final_status
    )


def _parse_mode(value: str | Mode) -> Mode:
    if isinstance(value, Mode):
        return value
    try:
        return Mode(value)
    except ValueError as exc:
        raise DecisionInputError(f"invalid mode: {value}") from exc


def decide(
    *,
    mode: str | Mode,
    source_result: str | Path,
    a0_final_status: str | Path,
    validator_log: str | Path | None = None,
) -> JsonObject:
    a0 = load_a0_status(a0_final_status)
    source = load_json_object(source_result)
    match _parse_mode(mode):
        case Mode.SMOKE_REJECTION:
            return _smoke_decision(
                source, a0, validator_log, source_result, a0_final_status
            )
        case Mode.HPO_QUALIFICATION:
            return hpo_decision(source, a0)
        case Mode.CONFIRMATORY_PROMOTION:
            return confirmatory_decision(source, a0)
        case _ as unreachable:
            assert_never(unreachable)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FK-MAD A1 decision gate")
    parser.add_argument("--mode", required=True, choices=[mode.value for mode in Mode])
    parser.add_argument(
        "--source-result",
        "--smoke-result",
        "--confirmatory-report",
        dest="source_result",
        required=True,
        type=Path,
    )
    parser.add_argument("--a0-final-status", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--validator-log", "--smoke-validator-log", dest="validator_log", type=Path
    )
    parser.add_argument("--write-report", action="store_true")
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
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    )
    report = write_markdown(result, args.output) if args.write_report else None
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
