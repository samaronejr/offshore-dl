#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

# ─── How to run ───
# 1. Generate the bounded planning artifacts:
#      PYTHONPATH=src uv run scripts/forecasting_repair_screening.py --help
# 2. The generated shell remains inert unless FORECASTING_SCREENING_EXECUTE=1.
# ──────────────────

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import final

from offshore_dl.analysis.forecasting_repair_screening import (
    ScreeningPlanError,
    ScreeningRequest,
    build_screening_plan,
    load_manifest_cell,
    validate_and_write_receipt,
    write_screening_outputs,
)


@final
class Arguments(argparse.Namespace):
    def __init__(self) -> None:
        super().__init__()
        self.out_dir: Path = Path("reports/forecasting_repair")
        self.external_root: Path = Path()
        self.source_commit: str = ""
        self.campaign_id: str = ""
        self.include_optional_tcn: bool = False
        self.include_sd_confirmation: bool = False
        self.manifest: Path | None = None
        self.validate_cell: str | None = None
        self.command: str = ""
        self.exit_code: int = 0
        self.duration_s: float = 0.0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate or validate the bounded forecasting screening plan")
    _ = parser.add_argument("--out-dir", type=Path, default=Path("reports/forecasting_repair"))
    _ = parser.add_argument("--external-root", type=Path)
    _ = parser.add_argument("--source-commit")
    _ = parser.add_argument("--campaign-id")
    _ = parser.add_argument("--include-optional-tcn", action="store_true")
    _ = parser.add_argument("--include-sd-confirmation", action="store_true")
    _ = parser.add_argument("--manifest", type=Path)
    _ = parser.add_argument("--validate-cell")
    _ = parser.add_argument("--command", default="")
    _ = parser.add_argument("--exit-code", type=int, default=0)
    _ = parser.add_argument("--duration-s", type=float, default=0.0)
    return parser


def main() -> int:
    args = _parser().parse_args(namespace=Arguments())
    try:
        if args.validate_cell is not None:
            if args.manifest is None:
                raise ScreeningPlanError("--manifest is required with --validate-cell")
            cell = load_manifest_cell(args.manifest, args.validate_cell)
            _ = validate_and_write_receipt(cell, args.command, args.exit_code, args.duration_s)
            return 0
        if not args.source_commit or not args.campaign_id or args.external_root == Path():
            raise ScreeningPlanError("--external-root, --source-commit and --campaign-id are required")
        repo_root = Path(__file__).resolve().parents[1]
        plan = build_screening_plan(
            ScreeningRequest(
                repo_root,
                args.external_root,
                args.source_commit,
                args.campaign_id,
                include_optional_tcn=args.include_optional_tcn,
                include_sd_confirmation=args.include_sd_confirmation,
            )
        )
        _ = write_screening_outputs(plan, args.out_dir)
    except (OSError, ScreeningPlanError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
