from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, assert_never

from offshore_dl.analysis.fkmad_a1_common import (
    A0Status,
    DecisionInputError,
    Mode,
    is_missing_a1_best_param,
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
        raise DecisionInputError(
            f"required numeric A0 key is not numeric: {'.'.join(keys)}"
        )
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


def _validator_failed(validator_log: str | Path | None) -> bool:
    if validator_log is None:
        return False
    text = Path(validator_log).read_text()
    return "Traceback" in text or "failed" in text.lower() or "error" in text.lower()


def _smoke_decision(
    source: dict[str, Any],
    a0: A0Status,
    validator_log: str | Path | None,
    source_result: str | Path,
    a0_final_status: str | Path,
) -> dict[str, Any]:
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
) -> dict[str, Any]:
    a0 = load_a0_status(a0_final_status)
    source = _load_json(source_result)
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
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True))
    report = write_markdown(result, args.output) if args.write_report else None
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "output": str(args.output),
                "report": str(report) if report is not None else None,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
