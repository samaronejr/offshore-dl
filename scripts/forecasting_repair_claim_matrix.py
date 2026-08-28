#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

# ─── How to run ───
# 1. Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run: PYTHONPATH=src uv run scripts/forecasting_repair_claim_matrix.py --help
# ──────────────────

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, final

if TYPE_CHECKING:
    from src.offshore_dl.analysis.forecasting_repair_claim_matrix import (
        ClaimMatrixError,
        ClaimRequest,
        generate_claim_package,
    )
else:
    from offshore_dl.analysis.forecasting_repair_claim_matrix import (
        ClaimMatrixError,
        ClaimRequest,
        generate_claim_package,
    )


DEFAULT_DIAGNOSTIC = Path(
    os.environ.get(
        "FORECASTING_DIAGNOSTIC_CSV",
        "/home/samarone/forecasting_2026/diagnostic/forecasting_diagnostic_scenarios.csv",
    )
)
DEFAULT_EXCLUSIONS = Path(
    os.environ.get(
        "FORECASTING_SPARSE_EXCLUSIONS",
        "reports/dissertation_sparse_exclusions_2026-05.csv",
    )
)
DEFAULT_PIN = Path("reports/forecasting_repair/forecasting_claim_grade_source_pin.md")


@final
class Arguments(argparse.Namespace):
    def __init__(self) -> None:
        super().__init__()
        self.selected_profile: str = ""
        self.decision_json: Path = Path()
        self.diagnostic_csv: Path = DEFAULT_DIAGNOSTIC
        self.sparse_exclusions: Path = DEFAULT_EXCLUSIONS
        self.out_csv: Path = Path()
        self.out_md: Path = Path()
        self.out_pin: Path = DEFAULT_PIN
        self.source_commit: str = ""
        self.source_tree: str = ""


def main() -> int:
    """Parse CLI boundaries and generate a launch-free package."""
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--selected-profile", required=True)
    _ = parser.add_argument("--decision-json", required=True, type=Path)
    _ = parser.add_argument("--diagnostic-csv", type=Path, default=DEFAULT_DIAGNOSTIC)
    _ = parser.add_argument("--sparse-exclusions", type=Path, default=DEFAULT_EXCLUSIONS)
    _ = parser.add_argument("--out-csv", required=True, type=Path)
    _ = parser.add_argument("--out-md", required=True, type=Path)
    _ = parser.add_argument("--out-pin", type=Path, default=DEFAULT_PIN)
    _ = parser.add_argument("--source-commit", required=True)
    _ = parser.add_argument("--source-tree", required=True)
    args = parser.parse_args(namespace=Arguments())
    try:
        generate_claim_package(
            ClaimRequest(
                selected_profile=args.selected_profile,
                decision_path=args.decision_json,
                diagnostic_path=args.diagnostic_csv,
                exclusions_path=args.sparse_exclusions,
                out_csv=args.out_csv,
                out_md=args.out_md,
                pin_path=args.out_pin,
                source_commit=args.source_commit,
                source_tree=args.source_tree,
            )
        )
    except (ClaimMatrixError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
