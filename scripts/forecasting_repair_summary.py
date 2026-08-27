#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

# ─── How to run ───
# PYTHONPATH=src python scripts/forecasting_repair_summary.py --scenarios-csv scenarios.csv --spec spec.json --out-json summary.json --out-md summary.md
# ──────────────────

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.offshore_dl.analysis.forecasting_repair_summary import (
        SummarySchemaError,
        write_summary,
    )
else:
    from offshore_dl.analysis.forecasting_repair_summary import (
        SummarySchemaError,
        write_summary,
    )


class Arguments(argparse.Namespace):
    def __init__(self) -> None:
        super().__init__()
        self.scenarios_csv: Path = Path()
        self.spec: Path = Path()
        self.out_json: Path = Path()
        self.out_md: Path = Path()


def main() -> int:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("--scenarios-csv", required=True, type=Path)
    _ = parser.add_argument("--spec", required=True, type=Path)
    _ = parser.add_argument("--out-json", required=True, type=Path)
    _ = parser.add_argument("--out-md", required=True, type=Path)
    args = parser.parse_args(namespace=Arguments())
    try:
        write_summary(args.scenarios_csv, args.spec, args.out_json, args.out_md)
    except (OSError, SummarySchemaError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
