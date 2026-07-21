#!/usr/bin/env python3
"""Validate and summarize FK-MAD A0 fixed-parameter multi-seed results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from offshore_dl.analysis.fkmad_confirmatory_evidence import (  # noqa: E402
    DEFAULT_REPORT_STEM,
    PromotionGate,
    build_confirmatory_report,
    render_markdown,
    validate_report_stem,
    write_confirmatory_report,
)


DEFAULT_SEEDS = [41, 42, 73, 104, 137]


def _report_stem_arg(value: str) -> str:
    try:
        return validate_report_stem(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--output-dir", default="results/hpo")
    parser.add_argument("--source-result", required=True)
    parser.add_argument(
        "--baseline-report",
        default="reports/fkmad_improvement/baseline_inventory.json",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--report-dir", default="reports/fkmad_improvement")
    parser.add_argument(
        "--report-stem",
        default=DEFAULT_REPORT_STEM,
        type=_report_stem_arg,
        help=(
            "Report filename stem to write under --report-dir "
            f"(default: {DEFAULT_REPORT_STEM})."
        ),
    )
    parser.add_argument("--minimum-seeds", type=int, default=5)
    parser.add_argument("--required-wins", type=int, default=4)
    parser.add_argument("--allowed-negative-outlier", type=float, default=-0.005)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument(
        "--allow-unstable",
        action="store_true",
        help="Exit 0 for unstable/reject decisions as long as artifacts are parseable.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_confirmatory_report(
        campaign_id=args.campaign_id,
        output_dir=args.output_dir,
        source_result=args.source_result,
        baseline_report=args.baseline_report,
        seeds=args.seeds,
        gate=PromotionGate(
            minimum_seeds=args.minimum_seeds,
            required_wins=args.required_wins,
            allowed_negative_outlier=args.allowed_negative_outlier,
        ),
    )
    print(render_markdown(report))
    if args.write_report:
        paths = write_confirmatory_report(
            report,
            output_dir=args.report_dir,
            report_stem=args.report_stem,
        )
        print("\nReport written:")
        print(json.dumps(paths, indent=2, sort_keys=True, allow_nan=False))

    invalid = [row for row in report["seeds"] if row["status"] != "ok"]
    if invalid:
        print(
            f"\nValidation failed: {len(invalid)} invalid seed artifacts",
            file=sys.stderr,
        )
        return 1
    if report["gate"]["decision"] == "promote_candidate" or args.allow_unstable:
        return 0
    print(
        f"\nCandidate not promotion-ready: {report['gate']['decision']}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
