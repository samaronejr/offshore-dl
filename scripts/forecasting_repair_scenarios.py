#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

# ─── How to run ───
# 1. Use the bound repository interpreter and source tree:
#      PYTHONPATH=src python scripts/forecasting_repair_scenarios.py --help
# 2. Build a bounded Ganymede diagnostic:
#      PYTHONPATH=src python scripts/forecasting_repair_scenarios.py --historical-root /path/to/archive --spec reports/forecasting_repair/forecasting_audit_spec.json --out-csv /tmp/scenarios.csv --out-json /tmp/summary.json --datasets ganymede --limit 50
# ──────────────────

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.offshore_dl.analysis.forecasting_repair_scenarios import (
        ScenarioDiagnosticError,
        write_diagnostics,
    )
else:
    from offshore_dl.analysis.forecasting_repair_scenarios import (
        ScenarioDiagnosticError,
        write_diagnostics,
    )


class Arguments(argparse.Namespace):
    def __init__(self) -> None:
        super().__init__()
        self.historical_root = Path()
        self.spec = Path()
        self.out_csv = Path()
        self.out_json = Path()
        self.datasets: list[str] = []
        self.limit: int | None = None


def main() -> int:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("--historical-root", required=True, type=Path)
    _ = parser.add_argument("--spec", required=True, type=Path)
    _ = parser.add_argument("--out-csv", required=True, type=Path)
    _ = parser.add_argument("--out-json", required=True, type=Path)
    _ = parser.add_argument("--datasets", nargs="+", required=True)
    _ = parser.add_argument("--limit", type=int)
    args = parser.parse_args(namespace=Arguments())
    if args.limit is not None and args.limit < 1:
        print("limit must be positive", file=sys.stderr)
        return 2
    try:
        _ = write_diagnostics(
            args.historical_root,
            args.spec,
            args.out_csv,
            args.out_json,
            args.datasets,
            args.limit,
        )
    except (OSError, ScenarioDiagnosticError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
