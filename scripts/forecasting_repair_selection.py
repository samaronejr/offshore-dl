#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26"]
# ///

# ─── How to run ───
# 1. Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run: PYTHONPATH=src uv run scripts/forecasting_repair_selection.py --help
# 3. Or: chmod +x scripts/forecasting_repair_selection.py && PYTHONPATH=src ./scripts/forecasting_repair_selection.py --help
# ──────────────────

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, final

if TYPE_CHECKING:
    from src.offshore_dl.analysis.forecasting_repair_selection import (
        SelectionInputError,
        write_selection,
    )
else:
    from offshore_dl.analysis.forecasting_repair_selection import (
        SelectionInputError,
        write_selection,
    )


@final
class Arguments(argparse.Namespace):
    def __init__(self) -> None:
        super().__init__()
        self.screening_root: Path = Path()
        self.spec: Path = Path()
        self.sd_root: Path | None = None
        self.out_json: Path = Path()
        self.out_md: Path = Path()
        self.no_sd: bool = False
        self.keep_f0_status: bool = False


def main() -> int:
    parser = argparse.ArgumentParser()
    _ = parser.add_argument("--screening-root", required=True, type=Path)
    _ = parser.add_argument("--spec", required=True, type=Path)
    _ = parser.add_argument("--sd-root", type=Path)
    _ = parser.add_argument("--out-json", required=True, type=Path)
    _ = parser.add_argument("--out-md", required=True, type=Path)
    _ = parser.add_argument("--no-sd", action="store_true")
    _ = parser.add_argument("--keep-f0-status", action="store_true")
    args = parser.parse_args(namespace=Arguments())
    if args.no_sd and args.sd_root is not None:
        parser.error("--no-sd and --sd-root are mutually exclusive")
    try:
        _ = write_selection(
            args.screening_root,
            args.spec,
            args.out_json,
            args.out_md,
            sd_root=args.sd_root,
            preliminary=args.no_sd,
            distinct_keep_f0_status=args.keep_f0_status,
        )
    except (OSError, SelectionInputError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
