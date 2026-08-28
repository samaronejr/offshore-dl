#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

# ─── How to run ───
# 1. Install uv (if not installed):
#      curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Parse a captured probe stream without contacting the cluster:
#      PYTHONPATH=src uv run scripts/forecasting_repair_sd_report.py --help
# 3. Or use the project-bound interpreter with PYTHONPATH=src.
# ──────────────────

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from offshore_dl.analysis.forecasting_repair_sd_report import (
    SDReportRequest,
    write_sd_report,
)


class Arguments(argparse.Namespace):
    def __init__(self) -> None:
        super().__init__()
        self.raw: Path = Path()
        self.out_json: Path = Path()
        self.out_md: Path = Path()
        self.source_label: str = "captured_probe_output"
        self.require_complete: bool = False
        self.require_environment_parity: bool = False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parse captured Santos Dumont inventory probe output"
    )
    _ = parser.add_argument("--raw", required=True, type=Path)
    _ = parser.add_argument("--out-json", required=True, type=Path)
    _ = parser.add_argument("--out-md", required=True, type=Path)
    _ = parser.add_argument("--source-label", default="captured_probe_output")
    _ = parser.add_argument("--require-complete", action="store_true")
    _ = parser.add_argument("--require-environment-parity", action="store_true")
    args = parser.parse_args(namespace=Arguments())
    try:
        _ = write_sd_report(
            SDReportRequest(
                raw_path=args.raw,
                out_json=args.out_json,
                out_md=args.out_md,
                source_label=args.source_label,
                require_complete=args.require_complete,
                require_environment_parity=args.require_environment_parity,
            )
        )
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
